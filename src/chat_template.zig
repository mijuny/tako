const std = @import("std");
const tok_mod = @import("tokenizer.zig");

pub const Effort = enum {
    off,
    low,
    high,
    xhigh,

    pub fn str(self: Effort) []const u8 {
        return switch (self) {
            .off => "off",
            .low => "low",
            .high => "high",
            .xhigh => "xhigh",
        };
    }

    pub fn parse(s: []const u8) !Effort {
        if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "none")) return .off;
        if (std.mem.eql(u8, s, "low") or std.mem.eql(u8, s, "minimal")) return .low;
        if (std.mem.eql(u8, s, "high") or std.mem.eql(u8, s, "medium")) return .high;
        if (std.mem.eql(u8, s, "xhigh")) return .xhigh;
        return error.InvalidReasoningEffort;
    }
};

pub fn normalizeEffort(enable_thinking: ?bool, reasoning_effort: ?[]const u8) !Effort {
    const req_eff: ?Effort = if (reasoning_effort) |s| try Effort.parse(s) else null;
    if (enable_thinking) |et| {
        if (!et) {
            if (req_eff) |e| {
                if (e != .off) return error.ConflictingThinkingOptions;
            }
            return .off;
        } else {
            if (req_eff) |e| {
                if (e == .off) return error.ConflictingThinkingOptions;
                return e;
            }
            return .high;
        }
    } else {
        return req_eff orelse .high;
    }
}

/// Write a JSON string (with surrounding quotes and proper escaping) into `out`.
pub fn appendJsonString(out: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0C => try out.appendSlice(allocator, "\\f"),
            else => {
                if (ch < 0x20) {
                    var buf: [6]u8 = undefined;
                    const esc = try std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{ch});
                    try out.appendSlice(allocator, esc);
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

/// Serialize a `std.json.Value` compactly (matching `json.dumps(..., ensure_ascii=False)`).
pub fn appendJsonValue(out: *std.ArrayList(u8), allocator: std.mem.Allocator, val: std.json.Value) !void {
    switch (val) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |n| {
            var buf: [32]u8 = undefined;
            const s = try std.fmt.bufPrint(&buf, "{d}", .{n});
            try out.appendSlice(allocator, s);
        },
        .float => |f| {
            var buf: [64]u8 = undefined;
            const s = try std.fmt.bufPrint(&buf, "{d}", .{f});
            try out.appendSlice(allocator, s);
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .string => |s| try appendJsonString(out, allocator, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.appendSlice(allocator, ", ");
                try appendJsonValue(out, allocator, item);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            try out.append(allocator, '{');
            var it = obj.iterator();
            var i: usize = 0;
            while (it.next()) |entry| {
                if (i > 0) try out.appendSlice(allocator, ", ");
                try appendJsonString(out, allocator, entry.key_ptr.*);
                try out.appendSlice(allocator, ": ");
                try appendJsonValue(out, allocator, entry.value_ptr.*);
                i += 1;
            }
            try out.append(allocator, '}');
        },
    }
}

fn extractTextContent(allocator: std.mem.Allocator, content_opt: ?std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const content = content_opt orelse return out.toOwnedSlice(allocator);
    switch (content) {
        .null => {},
        .string => |s| try out.appendSlice(allocator, s),
        .array => |arr| {
            for (arr.items) |part| {
                switch (part) {
                    .string => |s| try out.appendSlice(allocator, s),
                    .object => |obj| {
                        const ty = if (obj.get("type")) |v| (if (v == .string) v.string else "") else "";
                        if (std.mem.eql(u8, ty, "text") or std.mem.eql(u8, ty, "input_text") or ty.len == 0) {
                            if (obj.get("text")) |tv| {
                                if (tv == .string) try out.appendSlice(allocator, tv.string);
                            }
                        }
                    },
                    else => {},
                }
            }
        },
        else => {},
    }
    return out.toOwnedSlice(allocator);
}

pub fn getObjString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

pub const RenderedPrompt = struct {
    ids: []u32,
    sys_end: usize,
    starts_in_reasoning: bool,
    effort: Effort,
};

const NormToolCall = struct {
    id: []const u8,
    name: []const u8,
    args_val: ?std.json.Value,
    args_str: ?[]const u8,
};

const NormMsg = struct {
    role: []const u8,
    content: []u8,
    reasoning: []const u8,
    tool_call_id: ?[]const u8,
    tool_calls: []NormToolCall,
};

/// Exact Qwen4ChatEncoder implementation (matching `encoding_qwen4.py` segment-for-segment).
pub fn renderChatPrompt(
    allocator: std.mem.Allocator,
    tok: *const tok_mod.Tokenizer,
    messages_val: std.json.Value,
    tools_val: ?std.json.Value,
    enable_thinking: ?bool,
    reasoning_effort: ?[]const u8,
    preserve_thinking: bool,
    add_generation_prompt: bool,
) !RenderedPrompt {
    if (messages_val != .array) return error.InvalidMessages;
    const effort = try normalizeEffort(enable_thinking, reasoning_effort);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const raw_msgs = messages_val.array.items;
    var msgs = try aa.alloc(NormMsg, raw_msgs.len);
    var last_user_idx: ?usize = null;

    for (raw_msgs, 0..) |mv, i| {
        if (mv != .object) return error.InvalidMessageObject;
        const obj = mv.object;
        const raw_role = getObjString(obj, "role") orelse return error.MissingRole;
        const role: []const u8 = if (std.mem.eql(u8, raw_role, "developer"))
            "system"
        else if (std.mem.eql(u8, raw_role, "system") or
            std.mem.eql(u8, raw_role, "user") or
            std.mem.eql(u8, raw_role, "assistant") or
            std.mem.eql(u8, raw_role, "tool"))
            raw_role
        else
            return error.InvalidRole;

        if (std.mem.eql(u8, role, "user")) last_user_idx = i;

        const content = try extractTextContent(aa, obj.get("content"));
        const reasoning = getObjString(obj, "reasoning_content") orelse
            getObjString(obj, "reasoning") orelse
            getObjString(obj, "reasoning_text") orelse "";
        const tc_id = getObjString(obj, "tool_call_id") orelse getObjString(obj, "id");

        var tcs: []NormToolCall = &.{};
        if (obj.get("tool_calls")) |tcv| {
            if (tcv == .array and tcv.array.items.len > 0) {
                var list = try aa.alloc(NormToolCall, tcv.array.items.len);
                var n_tc: usize = 0;
                for (tcv.array.items) |item| {
                    if (item != .object) continue;
                    const tobj = item.object;
                    const id_s = getObjString(tobj, "id") orelse "";
                    const fn_obj = if (tobj.get("function")) |fv| (if (fv == .object) fv.object else tobj) else tobj;
                    const name_s = getObjString(fn_obj, "name") orelse "";
                    const av = fn_obj.get("arguments");
                    var a_val: ?std.json.Value = null;
                    var a_str: ?[]const u8 = null;
                    if (av) |a| {
                        if (a == .string) {
                            a_str = a.string;
                        } else if (a == .object) {
                            a_val = a;
                        }
                    }
                    list[n_tc] = .{ .id = id_s, .name = name_s, .args_val = a_val, .args_str = a_str };
                    n_tc += 1;
                }
                tcs = list[0..n_tc];
            }
        }

        msgs[i] = .{
            .role = role,
            .content = content,
            .reasoning = reasoning,
            .tool_call_id = tc_id,
            .tool_calls = tcs,
        };
    }

    // Apply preserve_thinking = false
    if (!preserve_thinking) {
        if (last_user_idx) |lu| {
            for (0..lu) |i| {
                if (std.mem.eql(u8, msgs[i].role, "assistant")) {
                    msgs[i].reasoning = "";
                }
            }
        }
    }

    // Tool result reordering: align consecutive `tool` turns to preceding assistant `tool_calls` ID order
    {
        var idx: usize = 0;
        while (idx < msgs.len) {
            if (std.mem.eql(u8, msgs[idx].role, "assistant") and msgs[idx].tool_calls.len > 1) {
                const tcs = msgs[idx].tool_calls;
                const run_start = idx + 1;
                var run_end = run_start;
                while (run_end < msgs.len and std.mem.eql(u8, msgs[run_end].role, "tool")) : (run_end += 1) {}
                const run_len = run_end - run_start;
                if (run_len > 1) {
                    var all_resolved = true;
                    const order = try aa.alloc(usize, run_len);
                    for (msgs[run_start..run_end], 0..) |tm, j| {
                        const tid = tm.tool_call_id orelse {
                            all_resolved = false;
                            break;
                        };
                        var found: ?usize = null;
                        for (tcs, 0..) |tc, ti| {
                            if (tc.id.len > 0 and std.mem.eql(u8, tc.id, tid)) {
                                found = ti;
                                break;
                            }
                        }
                        if (found) |ti| {
                            order[j] = ti;
                        } else {
                            all_resolved = false;
                            break;
                        }
                    }
                    if (all_resolved) {
                        // Stable insertion sort on msgs[run_start..run_end] by order[j]
                        for (1..run_len) |a| {
                            const key_m = msgs[run_start + a];
                            const key_o = order[a];
                            var b: usize = a;
                            while (b > 0 and order[b - 1] > key_o) : (b -= 1) {
                                msgs[run_start + b] = msgs[run_start + b - 1];
                                order[b] = order[b - 1];
                            }
                            msgs[run_start + b] = key_m;
                            order[b] = key_o;
                        }
                    }
                }
                idx = run_end;
            } else {
                idx += 1;
            }
        }
    }

    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(allocator);

    // Always emit synthetic system turn 0: "Reasoning effort is set to {effort}." (+ # Tools if provided)
    try tok.encodeAppend("<|im_start|>system\n", true, &ids, allocator);
    var eff_buf: [64]u8 = undefined;
    const eff_line = try std.fmt.bufPrint(&eff_buf, "Reasoning effort is set to {s}.", .{effort.str()});
    try tok.encodeAppend(eff_line, false, &ids, allocator);

    if (tools_val) |tv| {
        if (tv == .array and tv.array.items.len > 0) {
            try tok.encodeAppend("\n\n", true, &ids, allocator);
            try tok.encodeAppend(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                true,
                &ids,
                allocator,
            );
            var tool_json: std.ArrayList(u8) = .empty;
            for (tv.array.items) |tool_item| {
                tool_json.clearRetainingCapacity();
                if (tool_item == .object and tool_item.object.get("function") == null and tool_item.object.get("name") != null) {
                    try tool_json.appendSlice(aa, "{\"type\": \"function\", \"function\": ");
                    try appendJsonValue(&tool_json, aa, tool_item);
                    try tool_json.append(aa, '}');
                } else {
                    try appendJsonValue(&tool_json, aa, tool_item);
                }
                try tok.encodeAppend(tool_json.items, false, &ids, allocator);
                try tok.encodeAppend("\n", true, &ids, allocator);
            }
            try tok.encodeAppend(
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
                true,
                &ids,
                allocator,
            );
            try tok.encodeAppend("<tool_call>\n", true, &ids, allocator);
            try tok.encodeAppend(
                "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
                false,
                &ids,
                allocator,
            );
            try tok.encodeAppend("</tool_call>", true, &ids, allocator);
        }
    }
    try tok.encodeAppend("<|im_end|>\n", true, &ids, allocator);
    var sys_end: usize = ids.items.len;
    var in_leading_sys = true;

    // Emit user-supplied conversation turns
    var fn_body: std.ArrayList(u8) = .empty;
    for (msgs) |m| {
        if (std.mem.eql(u8, m.role, "system")) {
            try tok.encodeAppend("<|im_start|>system\n", true, &ids, allocator);
            try tok.encodeAppend(m.content, false, &ids, allocator);
            try tok.encodeAppend("<|im_end|>\n", true, &ids, allocator);
            if (in_leading_sys) sys_end = ids.items.len;
        } else if (std.mem.eql(u8, m.role, "user")) {
            in_leading_sys = false;
            try tok.encodeAppend("<|im_start|>user\n", true, &ids, allocator);
            try tok.encodeAppend(m.content, false, &ids, allocator);
            try tok.encodeAppend("<|im_end|>\n", true, &ids, allocator);
        } else if (std.mem.eql(u8, m.role, "tool")) {
            in_leading_sys = false;
            try tok.encodeAppend("<|im_start|>tool\n", true, &ids, allocator);
            try tok.encodeAppend(m.content, false, &ids, allocator);
            try tok.encodeAppend("\n<|im_end|>\n", true, &ids, allocator);
        } else {
            in_leading_sys = false;
            // Historical assistant turn
            const r_trim = std.mem.trim(u8, m.reasoning, " \t\r\n");
            const c_trim = std.mem.trim(u8, m.content, " \t\r\n");
            try tok.encodeAppend("<|im_start|>assistant\n", true, &ids, allocator);
            try tok.encodeAppend("<think>", true, &ids, allocator);
            if (r_trim.len > 0) try tok.encodeAppend(r_trim, false, &ids, allocator);
            try tok.encodeAppend("</think>", true, &ids, allocator);
            if (c_trim.len > 0) try tok.encodeAppend(c_trim, false, &ids, allocator);
            for (m.tool_calls) |tc| {
                fn_body.clearRetainingCapacity();
                try fn_body.appendSlice(aa, "<function=");
                try fn_body.appendSlice(aa, tc.name);
                try fn_body.appendSlice(aa, ">\n");

                var parsed_opt: ?std.json.Parsed(std.json.Value) = null;
                defer if (parsed_opt) |p| p.deinit();

                var args_obj: ?std.json.ObjectMap = null;
                if (tc.args_val) |av| {
                    if (av == .object) args_obj = av.object;
                } else if (tc.args_str) |as| {
                    const trimmed = std.mem.trim(u8, as, " \t\r\n");
                    if (trimmed.len > 0) {
                        if (std.json.parseFromSlice(std.json.Value, aa, trimmed, .{})) |p| {
                            parsed_opt = p;
                            if (p.value == .object) args_obj = p.value.object;
                        } else |_| {}
                    }
                }
                if (args_obj) |obj| {
                    var it = obj.iterator();
                    while (it.next()) |entry| {
                        try fn_body.appendSlice(aa, "<parameter=");
                        try fn_body.appendSlice(aa, entry.key_ptr.*);
                        try fn_body.appendSlice(aa, ">\n");
                        if (entry.value_ptr.* == .string) {
                            try fn_body.appendSlice(aa, entry.value_ptr.string);
                        } else {
                            try appendJsonValue(&fn_body, aa, entry.value_ptr.*);
                        }
                        try fn_body.appendSlice(aa, "\n</parameter>\n");
                    }
                }
                try fn_body.appendSlice(aa, "</function>\n");

                try tok.encodeAppend("<tool_call>\n", true, &ids, allocator);
                try tok.encodeAppend(fn_body.items, false, &ids, allocator);
                try tok.encodeAppend("</tool_call>", true, &ids, allocator);
            }
            try tok.encodeAppend("<|im_end|>", true, &ids, allocator);
            try tok.encodeAppend("\n", true, &ids, allocator);
        }
    }

    var starts_in_reasoning = false;
    if (add_generation_prompt) {
        try tok.encodeAppend("<|im_start|>assistant\n", true, &ids, allocator);
        try tok.encodeAppend("<think>", true, &ids, allocator);
        if (effort == .off) {
            try tok.encodeAppend("</think>", true, &ids, allocator);
        } else {
            starts_in_reasoning = true;
        }
    }

    return RenderedPrompt{
        .ids = try ids.toOwnedSlice(allocator),
        .sys_end = sys_end,
        .starts_in_reasoning = starts_in_reasoning,
        .effort = effort,
    };
}

// ============================================================================
// Schema-Aware Qwen4 XML Tool-Call Parser + Token-ID Driven Stream State Machine
// ============================================================================

pub const ParsedToolCall = struct {
    name: []u8,
    arguments_json: []u8,

    pub fn deinit(self: *ParsedToolCall, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        allocator.free(self.arguments_json);
    }
};

const ParamKind = enum { unknown, string, integer, number, boolean, object, array, null_t };

fn inferSchemaKind(schema: std.json.Value) ParamKind {
    if (schema != .object) return .unknown;
    const obj = schema.object;
    if (obj.get("type")) |tv| {
        if (tv == .string) {
            return parseKindStr(tv.string);
        } else if (tv == .array) {
            for (tv.array.items) |it| {
                if (it == .string and !std.mem.eql(u8, it.string, "null")) {
                    return parseKindStr(it.string);
                }
            }
        }
    }
    if (obj.get("properties") != null) return .object;
    if (obj.get("items") != null) return .array;
    for ([_][]const u8{ "anyOf", "oneOf" }) |comb| {
        if (obj.get(comb)) |cv| {
            if (cv == .array) {
                for (cv.array.items) |sub| {
                    const k = inferSchemaKind(sub);
                    if (k != .unknown and k != .null_t) return k;
                }
            }
        }
    }
    return .unknown;
}

fn parseKindStr(s: []const u8) ParamKind {
    if (std.mem.eql(u8, s, "string")) return .string;
    if (std.mem.eql(u8, s, "integer")) return .integer;
    if (std.mem.eql(u8, s, "number")) return .number;
    if (std.mem.eql(u8, s, "boolean")) return .boolean;
    if (std.mem.eql(u8, s, "object")) return .object;
    if (std.mem.eql(u8, s, "array")) return .array;
    if (std.mem.eql(u8, s, "null")) return .null_t;
    return .unknown;
}

fn lookupParamKind(tools_val: ?std.json.Value, fn_name: []const u8, param_key: []const u8) ParamKind {
    const tv = tools_val orelse return .unknown;
    if (tv != .array) return .unknown;
    for (tv.array.items) |item| {
        if (item != .object) continue;
        const fn_obj = if (item.object.get("function")) |fv| (if (fv == .object) fv.object else item.object) else item.object;
        const name = getObjString(fn_obj, "name") orelse continue;
        if (!std.mem.eql(u8, name, fn_name)) continue;
        const params = fn_obj.get("parameters") orelse return .unknown;
        if (params != .object) return .unknown;
        const props = params.object.get("properties") orelse return .unknown;
        if (props != .object) return .unknown;
        const ps = props.object.get(param_key) orelse return .unknown;
        return inferSchemaKind(ps);
    }
    return .unknown;
}

fn jsonMatchesKind(v: std.json.Value, kind: ParamKind) bool {
    return switch (kind) {
        .unknown => true,
        .string => v == .string,
        .boolean => v == .bool,
        .object => v == .object,
        .array => v == .array,
        .null_t => v == .null,
        .integer => switch (v) {
            .integer => true,
            .float => |f| std.math.isFinite(f) and @trunc(f) == f,
            else => false,
        },
        .number => v == .integer or v == .float,
    };
}

/// Parse `<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>` into `{name, arguments_json}`.
pub fn parseXmlToolCall(
    allocator: std.mem.Allocator,
    raw_xml: []const u8,
    tools_val: ?std.json.Value,
) !?ParsedToolCall {
    // Normalize \r\n -> \n
    var norm: std.ArrayList(u8) = .empty;
    defer norm.deinit(allocator);
    for (raw_xml) |ch| {
        if (ch != '\r') try norm.append(allocator, ch);
    }
    const text = norm.items;

    const fn_tag = "<function=";
    const fn_start = std.mem.indexOf(u8, text, fn_tag) orelse return null;
    const name_start = fn_start + fn_tag.len;
    const name_end_rel = std.mem.indexOfScalar(u8, text[name_start..], '>') orelse return null;
    const fn_name = std.mem.trim(u8, text[name_start .. name_start + name_end_rel], " \t\n");
    if (fn_name.len == 0) return null;

    var body_start = name_start + name_end_rel + 1;
    if (body_start < text.len and text[body_start] == '\n') body_start += 1;
    const body_end = std.mem.indexOfPos(u8, text, body_start, "</function>") orelse text.len;
    const body = text[body_start..body_end];

    var args_out: std.ArrayList(u8) = .empty;
    errdefer args_out.deinit(allocator);
    try args_out.append(allocator, '{');

    var p_count: usize = 0;
    var cursor: usize = 0;
    const p_open = "<parameter=";
    const p_close = "</parameter>";

    while (cursor < body.len) {
        const ps = std.mem.indexOfPos(u8, body, cursor, p_open) orelse break;
        const k_start = ps + p_open.len;
        const k_end_rel = std.mem.indexOfScalar(u8, body[k_start..], '>') orelse break;
        const key = std.mem.trim(u8, body[k_start .. k_start + k_end_rel], " \t\n");
        const v_raw_start = k_start + k_end_rel + 1;
        const v_raw_end = std.mem.indexOfPos(u8, body, v_raw_start, p_close) orelse break;
        cursor = v_raw_end + p_close.len;

        var raw_val = body[v_raw_start..v_raw_end];
        if (raw_val.len > 0 and raw_val[0] == '\n') raw_val = raw_val[1..];
        if (raw_val.len > 0 and raw_val[raw_val.len - 1] == '\n') raw_val = raw_val[0 .. raw_val.len - 1];

        if (p_count > 0) try args_out.append(allocator, ',');
        try appendJsonString(&args_out, allocator, key);
        try args_out.append(allocator, ':');

        const kind = lookupParamKind(tools_val, fn_name, key);
        if (kind == .string) {
            try appendJsonString(&args_out, allocator, raw_val);
        } else {
            const val_trim = std.mem.trim(u8, raw_val, " \t\n");
            if (val_trim.len > 0) {
                if (std.json.parseFromSlice(std.json.Value, allocator, val_trim, .{})) |parsed| {
                    defer parsed.deinit();
                    if (jsonMatchesKind(parsed.value, kind)) {
                        try appendJsonValue(&args_out, allocator, parsed.value);
                    } else {
                        try appendJsonString(&args_out, allocator, raw_val);
                    }
                } else |_| {
                    try appendJsonString(&args_out, allocator, raw_val);
                }
            } else {
                try appendJsonString(&args_out, allocator, raw_val);
            }
        }
        p_count += 1;
    }

    try args_out.append(allocator, '}');
    return ParsedToolCall{
        .name = try allocator.dupe(u8, fn_name),
        .arguments_json = try args_out.toOwnedSlice(allocator),
    };
}

pub const StreamState = enum { reasoning, normal, tool_call };

pub const StreamEvent = union(enum) {
    none,
    reasoning_delta: []const u8,
    content_delta: []const u8,
    tool_call: ParsedToolCall,
    stop_eos,
};

/// Token-ID driven Qwen4 streaming parser: zero partial-tag holdback latency!
pub const Qwen4StreamParser = struct {
    allocator: std.mem.Allocator,
    tok: *const tok_mod.Tokenizer,
    tools_val: ?std.json.Value,
    state: StreamState,
    dec: tok_mod.StreamDecoder = .{},
    text_buf: std.ArrayList(u8) = .empty,
    tool_buf: std.ArrayList(u8) = .empty,
    emitted_tool_calls: usize = 0,

    pub fn init(allocator: std.mem.Allocator, tok: *const tok_mod.Tokenizer, tools_val: ?std.json.Value, starts_in_reasoning: bool) Qwen4StreamParser {
        return .{
            .allocator = allocator,
            .tok = tok,
            .tools_val = tools_val,
            .state = if (starts_in_reasoning) .reasoning else .normal,
        };
    }

    pub fn deinit(self: *Qwen4StreamParser) void {
        self.text_buf.deinit(self.allocator);
        self.tool_buf.deinit(self.allocator);
    }

    /// Feed one generated token ID. Returned text slices are valid until the next `feed` call.
    pub fn feed(self: *Qwen4StreamParser, id: u32) !StreamEvent {
        self.text_buf.clearRetainingCapacity();

        if (id == tok_mod.TOK_IM_END or id == tok_mod.TOK_ENDOFTEXT) {
            try self.dec.flush(&self.text_buf, self.allocator);
            return .stop_eos;
        }
        if (id == tok_mod.TOK_THINK) {
            try self.dec.flush(&self.text_buf, self.allocator);
            self.state = .reasoning;
            return .none;
        }
        if (id == tok_mod.TOK_THINK_END) {
            try self.dec.flush(&self.text_buf, self.allocator);
            self.state = .normal;
            if (self.text_buf.items.len > 0) return .{ .reasoning_delta = self.text_buf.items };
            return .none;
        }
        if (id == tok_mod.TOK_TOOL_CALL) {
            try self.dec.flush(&self.text_buf, self.allocator);
            self.tool_buf.clearRetainingCapacity();
            self.state = .tool_call;
            if (self.text_buf.items.len > 0) return .{ .content_delta = self.text_buf.items };
            return .none;
        }
        if (id == tok_mod.TOK_TOOL_CALL_END) {
            try self.dec.flush(&self.tool_buf, self.allocator);
            self.state = .normal;
            if (try parseXmlToolCall(self.allocator, self.tool_buf.items, self.tools_val)) |tc| {
                self.emitted_tool_calls += 1;
                return .{ .tool_call = tc };
            }
            return .none;
        }

        const bytes = self.tok.tokenBytes(id);
        switch (self.state) {
            .reasoning => {
                try self.dec.pushBytes(bytes, &self.text_buf, self.allocator);
                if (self.text_buf.items.len > 0) return .{ .reasoning_delta = self.text_buf.items };
                return .none;
            },
            .normal => {
                try self.dec.pushBytes(bytes, &self.text_buf, self.allocator);
                if (self.text_buf.items.len > 0) return .{ .content_delta = self.text_buf.items };
                return .none;
            },
            .tool_call => {
                try self.dec.pushBytes(bytes, &self.tool_buf, self.allocator);
                return .none;
            },
        }
    }
};

/// Verify exact golden Qwen4 chat template token IDs and XML tool-call parsing + schema coercion.
pub fn runSelfTest(allocator: std.mem.Allocator, tok: *const tok_mod.Tokenizer) !void {
    const req_json = "[{\"role\":\"user\",\"content\":\"Hello\"}]";
    const parsed_msgs = try std.json.parseFromSlice(std.json.Value, allocator, req_json, .{});
    defer parsed_msgs.deinit();

    // 1. enable_thinking = false ("off") -> exact 24 golden tokens
    const exp_off = [_]u32{ 248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198, 9419, 248046, 198, 248045, 74455, 198, 248068, 248069 };
    const r_off = try renderChatPrompt(allocator, tok, parsed_msgs.value, null, false, null, true, true);
    defer allocator.free(r_off.ids);
    if (!std.mem.eql(u32, r_off.ids, &exp_off) or r_off.starts_in_reasoning) {
        std.debug.print("FAIL chat_template off:\n  got: {any}\n  exp: {any}\n", .{ r_off.ids, exp_off });
        return error.ChatTemplateParityFailed;
    }

    // 2. default / high -> exact 23 golden tokens
    const exp_high = [_]u32{ 248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 9419, 248046, 198, 248045, 74455, 198, 248068 };
    const r_high = try renderChatPrompt(allocator, tok, parsed_msgs.value, null, true, "high", true, true);
    defer allocator.free(r_high.ids);
    if (!std.mem.eql(u32, r_high.ids, &exp_high) or !r_high.starts_in_reasoning) {
        std.debug.print("FAIL chat_template high:\n  got: {any}\n  exp: {any}\n", .{ r_high.ids, exp_high });
        return error.ChatTemplateParityFailed;
    }

    // 3. XML tool call + schema coercion (string stays string even if numeric, integer becomes JSON int)
    const tools_json =
        \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"},"recursive":{"type":"boolean"}}}}}]
    ;
    const parsed_tools = try std.json.parseFromSlice(std.json.Value, allocator, tools_json, .{});
    defer parsed_tools.deinit();

    const xml = "\n<function=read_file>\n<parameter=path>\n12345\n</parameter>\n<parameter=limit>\n50\n</parameter>\n<parameter=recursive>\ntrue\n</parameter>\n</function>\n";
    var tc = (try parseXmlToolCall(allocator, xml, parsed_tools.value)) orelse return error.ToolCallParseFailed;
    defer tc.deinit(allocator);
    const exp_args = "{\"path\":\"12345\",\"limit\":50,\"recursive\":true}";
    if (!std.mem.eql(u8, tc.name, "read_file") or !std.mem.eql(u8, tc.arguments_json, exp_args)) {
        std.debug.print("FAIL xml tool call: name='{s}', args='{s}' (exp '{s}')\n", .{ tc.name, tc.arguments_json, exp_args });
        return error.ToolCallParityFailed;
    }
    std.debug.print("ChatML + XML tool-call self-test: 3/3 exact (off=24 tok, high=23 tok, schema-coerced tool_call)!\n", .{});
}
