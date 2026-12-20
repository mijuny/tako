const std = @import("std");
const tok_mod = @import("tokenizer.zig");
const chat_mod = @import("chat_template.zig");

/// Mistral 5 Nano (`NemoChonk`) reasoning effort levels (`model_settings_builder`).
/// `.none` emits `reasoning_effort: "low"` in `[MODEL_SETTINGS]` and prefills an empty
/// `[THINK][/THINK]` block after `[/INST]` (mirroring Qwen4's `enable_thinking: false`!).
pub const MistralEffort = enum {
    none,
    low,
    high,
    max,

    pub fn str(self: MistralEffort) []const u8 {
        return switch (self) {
            .none, .low => "low",
            .high => "high",
            .max => "max",
        };
    }

    pub fn parse(s: []const u8) !MistralEffort {
        if (std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "off")) return .none;
        if (std.mem.eql(u8, s, "low") or std.mem.eql(u8, s, "minimal")) return .low;
        if (std.mem.eql(u8, s, "high") or std.mem.eql(u8, s, "medium")) return .high;
        if (std.mem.eql(u8, s, "max") or std.mem.eql(u8, s, "xhigh")) return .max;
        return error.InvalidReasoningEffort;
    }
};

pub const RenderedMistralPrompt = struct {
    ids: []u32,
    sys_end: usize,
    sys_msg_end: usize = 0, // End of [SYSTEM_PROMPT]...[/SYSTEM_PROMPT] BEFORE [AVAILABLE_TOOLS]/[MODEL_SETTINGS]
    effort: MistralEffort,
};

fn getObjString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn appendMessageContent(
    allocator: std.mem.Allocator,
    tok: *const tok_mod.Tokenizer,
    msg_obj: std.json.ObjectMap,
    role: []const u8,
    has_text: *bool,
    ids: *std.ArrayList(u32),
) !void {
    const cv = msg_obj.get("content") orelse return;
    switch (cv) {
        .string => |s| {
            if (s.len > 0) {
                if (has_text.*) try tok.encodeAppend("\n\n", false, ids, allocator);
                try tok.encodeAppend(s, false, ids, allocator);
                has_text.* = true;
            }
        },
        .array => |arr| {
            for (arr.items) |part| {
                if (part != .object) continue;
                const ptype = getObjString(part.object, "type") orelse "";
                if (std.mem.eql(u8, ptype, "text")) {
                    const txt = getObjString(part.object, "text") orelse "";
                    if (txt.len > 0) {
                        if (has_text.*) try tok.encodeAppend("\n\n", false, ids, allocator);
                        try tok.encodeAppend(txt, false, ids, allocator);
                        has_text.* = true;
                    }
                } else if (std.mem.eql(u8, ptype, "thinking") and std.mem.eql(u8, role, "assistant")) {
                    const th = getObjString(part.object, "thinking") orelse "";
                    try ids.append(allocator, tok_mod.TEKKEN_THINK);
                    try tok.encodeAppend(th, false, ids, allocator);
                    has_text.* = false;
                    const closed = if (part.object.get("closed")) |cl| (cl != .bool or cl.bool) else true;
                    if (closed) try ids.append(allocator, tok_mod.TEKKEN_THINK_END);
                }
            }
        },
        else => {},
    }
}

/// Render OpenAI-compatible `messages` + optional `tools` into exact Mistral 5 Nano Tekken v15 token IDs,
/// matching `models/templates/mistralai-NemoChonk.jinja` (`<s>`, `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`,
/// `[MODEL_SETTINGS]{"reasoning_effort":"..."}[/MODEL_SETTINGS]`, `[INST]...[/INST]`, `[THINK]...[/THINK]`,
/// `[TOOL_CALLS]name[ARGS]{...}`, `[TOOL_RESULTS]...[/TOOL_RESULTS]`, `</s>`).
pub fn renderMistral5Prompt(
    allocator: std.mem.Allocator,
    tok: *const tok_mod.Tokenizer,
    messages_val: std.json.Value,
    tools_val: ?std.json.Value,
    reasoning_effort: ?[]const u8,
) !RenderedMistralPrompt {
    if (messages_val != .array) return error.InvalidMessages;
    const msgs = messages_val.array.items;

    const effort: MistralEffort = if (reasoning_effort) |s| try MistralEffort.parse(s) else .high;

    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(allocator);

    try ids.append(allocator, tok_mod.TEKKEN_BOS);

    var preamble_emitted = false;
    var has_text = false;
    var sys_end: usize = 0;
    var sys_msg_end: usize = 0;

    // Collect consecutive assistant tool calls for matching subsequent tool results
    const CallSpec = struct { id: []const u8, name: []const u8, args: []const u8, args_owned: bool = false };
    var pending_calls: std.ArrayList(CallSpec) = .empty;
    defer {
        for (pending_calls.items) |c| {
            if (c.args_owned) allocator.free(c.args);
        }
        pending_calls.deinit(allocator);
    }

    const emitPreamble = struct {
        fn f(
            alloc: std.mem.Allocator,
            t: *const tok_mod.Tokenizer,
            tv_opt: ?std.json.Value,
            eff: MistralEffort,
            out_ids: *std.ArrayList(u32),
        ) !void {
            if (tv_opt) |tv| {
                if (tv == .array and tv.array.items.len > 0) {
                    var tools_json: std.ArrayList(u8) = .empty;
                    defer tools_json.deinit(alloc);
                    try tools_json.append(alloc, '[');
                    var emitted: usize = 0;
                    for (tv.array.items) |item| {
                        if (item != .object) continue;
                        const fn_obj = if (item.object.get("function")) |fv|
                            (if (fv == .object) fv.object else item.object)
                        else
                            item.object;
                        const name = getObjString(fn_obj, "name") orelse continue;
                        const desc = getObjString(fn_obj, "description") orelse "";
                        if (emitted > 0) try tools_json.appendSlice(alloc, ", ");
                        try tools_json.appendSlice(alloc, "{\"type\": \"function\", \"function\": {\"name\": ");
                        try chat_mod.appendJsonString(&tools_json, alloc, name);
                        try tools_json.appendSlice(alloc, ", \"description\": ");
                        try chat_mod.appendJsonString(&tools_json, alloc, desc);
                        try tools_json.appendSlice(alloc, ", \"parameters\": ");
                        if (fn_obj.get("parameters")) |pv| {
                            try chat_mod.appendJsonValue(&tools_json, alloc, pv);
                        } else {
                            try tools_json.appendSlice(alloc, "{}");
                        }
                        try tools_json.appendSlice(alloc, "}}");
                        emitted += 1;
                    }
                    try tools_json.append(alloc, ']');
                    if (emitted > 0) {
                        try out_ids.append(alloc, tok_mod.TEKKEN_AVAILABLE_TOOLS);
                        try t.encodeAppend(tools_json.items, false, out_ids, alloc);
                        try out_ids.append(alloc, tok_mod.TEKKEN_AVAILABLE_TOOLS_END);
                    }
                }
            }
            var settings_buf: [128]u8 = undefined;
            const settings_str = try std.fmt.bufPrint(&settings_buf, "{{\"reasoning_effort\": \"{s}\"}}", .{eff.str()});
            try out_ids.append(alloc, tok_mod.TEKKEN_MODEL_SETTINGS);
            try t.encodeAppend(settings_str, false, out_ids, alloc);
            try out_ids.append(alloc, tok_mod.TEKKEN_MODEL_SETTINGS_END);
        }
    }.f;

    var pending_results: std.ArrayList(std.json.ObjectMap) = .empty;
    defer pending_results.deinit(allocator);

    for (msgs, 0..) |m_val, idx| {
        if (m_val != .object) continue;
        const m = m_val.object;
        const role = getObjString(m, "role") orelse continue;

        const prev_role: ?[]const u8 = if (idx > 0 and msgs[idx - 1] == .object) getObjString(msgs[idx - 1].object, "role") else null;
        const next_role: ?[]const u8 = if (idx + 1 < msgs.len and msgs[idx + 1] == .object) getObjString(msgs[idx + 1].object, "role") else null;
        const is_first = (prev_role == null) or !std.mem.eql(u8, prev_role.?, role);
        const is_last = (next_role == null) or !std.mem.eql(u8, next_role.?, role);

        if (is_first or std.mem.eql(u8, role, "system")) {
            has_text = false;
        }

        if (std.mem.eql(u8, role, "system")) {
            try ids.append(allocator, tok_mod.TEKKEN_SYSTEM_PROMPT);
            try appendMessageContent(allocator, tok, m, role, &has_text, &ids);
            try ids.append(allocator, tok_mod.TEKKEN_SYSTEM_PROMPT_END);
            if (!preamble_emitted) {
                sys_end = ids.items.len;
                sys_msg_end = ids.items.len;
            }
        } else if (std.mem.eql(u8, role, "user")) {
            if (!preamble_emitted) {
                preamble_emitted = true;
                try emitPreamble(allocator, tok, tools_val, effort, &ids);
                sys_end = ids.items.len;
            }
            if (is_first) try ids.append(allocator, tok_mod.TEKKEN_INST);
            try appendMessageContent(allocator, tok, m, role, &has_text, &ids);
            if (is_last) try ids.append(allocator, tok_mod.TEKKEN_INST_END);
        } else if (std.mem.eql(u8, role, "assistant")) {
            if (!preamble_emitted) {
                preamble_emitted = true;
                try emitPreamble(allocator, tok, tools_val, effort, &ids);
                sys_end = ids.items.len;
            }
            if (getObjString(m, "reasoning_content")) |rc| {
                if (rc.len > 0) {
                    try ids.append(allocator, tok_mod.TEKKEN_THINK);
                    try tok.encodeAppend(rc, false, &ids, allocator);
                    try ids.append(allocator, tok_mod.TEKKEN_THINK_END);
                    has_text = false;
                }
            }
            try appendMessageContent(allocator, tok, m, role, &has_text, &ids);
            if (is_first) {
                for (pending_calls.items) |c| {
                    if (c.args_owned) allocator.free(c.args);
                }
                pending_calls.clearRetainingCapacity();
            }
            if (m.get("tool_calls")) |tcv| {
                if (tcv == .array) {
                    for (tcv.array.items) |tc| {
                        if (tc != .object) continue;
                        const fn_obj = if (tc.object.get("function")) |fv|
                            (if (fv == .object) fv.object else tc.object)
                        else
                            tc.object;
                        const name = getObjString(fn_obj, "name") orelse continue;
                        const call_id = getObjString(tc.object, "id") orelse "";
                        var args_s: []const u8 = "{}";
                        var args_owned = false;
                        if (fn_obj.get("arguments")) |av| {
                            switch (av) {
                                .string => |s| args_s = s,
                                .object => {
                                    var ab: std.ArrayList(u8) = .empty;
                                    errdefer ab.deinit(allocator);
                                    try chat_mod.appendJsonValue(&ab, allocator, av);
                                    args_s = try ab.toOwnedSlice(allocator);
                                    args_owned = true;
                                },
                                else => {},
                            }
                        }
                        try pending_calls.append(allocator, .{ .id = call_id, .name = name, .args = args_s, .args_owned = args_owned });
                    }
                }
            }
            if (is_last) {
                for (pending_calls.items) |call| {
                    try ids.append(allocator, tok_mod.TEKKEN_TOOL_CALLS);
                    try tok.encodeAppend(call.name, false, &ids, allocator);
                    try ids.append(allocator, tok_mod.TEKKEN_ARGS);
                    try tok.encodeAppend(call.args, false, &ids, allocator);
                }
                const is_prefix = if (m.get("prefix")) |pv| (pv == .bool and pv.bool) else false;
                if (!is_prefix) {
                    try ids.append(allocator, tok_mod.TEKKEN_EOS);
                }
            }
        } else if (std.mem.eql(u8, role, "tool")) {
            try pending_results.append(allocator, m);
            if (is_last) {
                // Emit results ordered by assistant call IDs first, then unmatched results
                for (pending_calls.items) |call| {
                    if (call.id.len == 0) continue;
                    for (pending_results.items) |res| {
                        const rid = getObjString(res, "tool_call_id") orelse "";
                        if (std.mem.eql(u8, rid, call.id)) {
                            var r_has = false;
                            try ids.append(allocator, tok_mod.TEKKEN_TOOL_RESULTS);
                            try appendMessageContent(allocator, tok, res, "tool", &r_has, &ids);
                            try ids.append(allocator, tok_mod.TEKKEN_TOOL_RESULTS_END);
                        }
                    }
                }
                for (pending_results.items) |res| {
                    const rid = getObjString(res, "tool_call_id") orelse "";
                    var matched = false;
                    if (rid.len > 0) {
                        for (pending_calls.items) |call| {
                            if (std.mem.eql(u8, rid, call.id)) {
                                matched = true;
                                break;
                            }
                        }
                    }
                    if (!matched) {
                        var r_has = false;
                        try ids.append(allocator, tok_mod.TEKKEN_TOOL_RESULTS);
                        try appendMessageContent(allocator, tok, res, "tool", &r_has, &ids);
                        try ids.append(allocator, tok_mod.TEKKEN_TOOL_RESULTS_END);
                    }
                }
                pending_results.clearRetainingCapacity();
                for (pending_calls.items) |c| {
                    if (c.args_owned) allocator.free(c.args);
                }
                pending_calls.clearRetainingCapacity();
            }
        }
    }

    // When reasoning is explicitly disabled (`.none` / `enable_thinking: false`), prefill an empty
    // `[THINK][/THINK]` block unless the prompt ends on an explicit assistant prefix message.
    if (effort == .none) {
        const ends_with_prefix = blk: {
            if (msgs.len == 0) break :blk false;
            const last = msgs[msgs.len - 1];
            if (last != .object) break :blk false;
            const r = getObjString(last.object, "role") orelse break :blk false;
            if (!std.mem.eql(u8, r, "assistant")) break :blk false;
            break :blk if (last.object.get("prefix")) |pv| (pv == .bool and pv.bool) else false;
        };
        if (!ends_with_prefix) {
            try ids.append(allocator, tok_mod.TEKKEN_THINK);
            try ids.append(allocator, tok_mod.TEKKEN_THINK_END);
        }
    }

    return .{
        .ids = try ids.toOwnedSlice(allocator),
        .sys_end = sys_end,
        .sys_msg_end = sys_msg_end,
        .effort = effort,
    };
}

/// Token-ID driven streaming parser for Mistral 5 Nano (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]name[ARGS]{json}`, `</s>`).
pub const Mistral5StreamParser = struct {
    pub const State = enum { normal, reasoning, tool_name, tool_call_id, tool_args };

    allocator: std.mem.Allocator,
    tok: *const tok_mod.Tokenizer,
    state: State = .normal,
    dec: tok_mod.StreamDecoder = .{},
    text_buf: std.ArrayList(u8) = .empty,
    tc_name_buf: std.ArrayList(u8) = .empty,
    tc_args_buf: std.ArrayList(u8) = .empty,
    emitted_tool_calls: usize = 0,

    pub fn init(allocator: std.mem.Allocator, tok: *const tok_mod.Tokenizer) Mistral5StreamParser {
        return .{ .allocator = allocator, .tok = tok };
    }

    pub fn deinit(self: *Mistral5StreamParser) void {
        self.text_buf.deinit(self.allocator);
        self.tc_name_buf.deinit(self.allocator);
        self.tc_args_buf.deinit(self.allocator);
    }

    fn flushPendingToolCall(self: *Mistral5StreamParser) !?chat_mod.ParsedToolCall {
        if (self.state != .tool_name and self.state != .tool_call_id and self.state != .tool_args) return null;
        if (self.state == .tool_name) {
            try self.dec.flush(&self.tc_name_buf, self.allocator);
        } else if (self.state == .tool_args) {
            try self.dec.flush(&self.tc_args_buf, self.allocator);
        } else {
            self.dec.pending_len = 0;
        }
        const name = std.mem.trim(u8, self.tc_name_buf.items, " \t\r\n");
        if (name.len == 0) {
            self.tc_name_buf.clearRetainingCapacity();
            self.tc_args_buf.clearRetainingCapacity();
            return null;
        }
        const args_trim = std.mem.trim(u8, self.tc_args_buf.items, " \t\r\n");
        const args_src = if (args_trim.len > 0) args_trim else "{}";
        const tc = chat_mod.ParsedToolCall{
            .name = try self.allocator.dupe(u8, name),
            .arguments_json = try self.allocator.dupe(u8, args_src),
        };
        self.tc_name_buf.clearRetainingCapacity();
        self.tc_args_buf.clearRetainingCapacity();
        self.emitted_tool_calls += 1;
        return tc;
    }

    /// Feed one generated Tekken token ID.
    pub fn feed(self: *Mistral5StreamParser, id: u32) !chat_mod.StreamEvent {
        self.text_buf.clearRetainingCapacity();

        if (id == tok_mod.TEKKEN_EOS) {
            if (try self.flushPendingToolCall()) |tc| {
                self.state = .normal;
                return .{ .tool_call = tc };
            }
            try self.dec.flush(&self.text_buf, self.allocator);
            return .stop_eos;
        }
        if (id == tok_mod.TEKKEN_THINK) {
            const prev_tc = try self.flushPendingToolCall();
            if (prev_tc == null) try self.dec.flush(&self.text_buf, self.allocator);
            self.state = .reasoning;
            if (prev_tc) |tc| return .{ .tool_call = tc };
            return .none;
        }
        if (id == tok_mod.TEKKEN_THINK_END) {
            try self.dec.flush(&self.text_buf, self.allocator);
            self.state = .normal;
            if (self.text_buf.items.len > 0) return .{ .reasoning_delta = self.text_buf.items };
            return .none;
        }
        if (id == tok_mod.TEKKEN_TOOL_CALLS) {
            const prev_tc = try self.flushPendingToolCall();
            if (prev_tc == null) try self.dec.flush(&self.text_buf, self.allocator);
            self.tc_name_buf.clearRetainingCapacity();
            self.tc_args_buf.clearRetainingCapacity();
            self.state = .tool_name;
            if (prev_tc) |tc| return .{ .tool_call = tc };
            if (self.text_buf.items.len > 0) return .{ .content_delta = self.text_buf.items };
            return .none;
        }
        if (id == tok_mod.TEKKEN_ARGS) {
            if (self.state == .tool_name) {
                try self.dec.flush(&self.tc_name_buf, self.allocator);
                self.state = .tool_args;
            } else if (self.state == .tool_call_id) {
                self.dec.pending_len = 0;
                self.state = .tool_args;
            }
            return .none;
        }
        if (id == tok_mod.TEKKEN_CALL_ID) {
            if (self.state == .tool_name) {
                try self.dec.flush(&self.tc_name_buf, self.allocator);
                self.state = .tool_call_id;
            }
            return .none;
        }
        if (self.tok.isSpecialId(id)) {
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
            .tool_name => {
                try self.dec.pushBytes(bytes, &self.tc_name_buf, self.allocator);
                return .none;
            },
            .tool_call_id => {
                // Consume optional call ID payload without polluting tool name or args
                return .none;
            },
            .tool_args => {
                try self.dec.pushBytes(bytes, &self.tc_args_buf, self.allocator);
                return .none;
            },
        }
    }
};

test "Mistral 5 Tekken v15 chat template and stream parser handle thinking and tool calls" {
    const alloc = std.testing.allocator;
    // Minimal synthetic Tekken JSON with control tokens + ASCII bytes
    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(alloc);
    try json_buf.appendSlice(alloc,
        \\{"config":{"default_vocab_size":1256,"default_num_special_tokens":1000},"special_tokens":[
        \\{"rank":1,"token_str":"<s>"},{"rank":2,"token_str":"</s>"},
        \\{"rank":3,"token_str":"[INST]"},{"rank":4,"token_str":"[/INST]"},
        \\{"rank":5,"token_str":"[AVAILABLE_TOOLS]"},{"rank":6,"token_str":"[/AVAILABLE_TOOLS]"},
        \\{"rank":7,"token_str":"[TOOL_RESULTS]"},{"rank":8,"token_str":"[/TOOL_RESULTS]"},
        \\{"rank":9,"token_str":"[TOOL_CALLS]"},
        \\{"rank":17,"token_str":"[SYSTEM_PROMPT]"},{"rank":18,"token_str":"[/SYSTEM_PROMPT]"},
        \\{"rank":32,"token_str":"[ARGS]"},{"rank":33,"token_str":"[CALL_ID]"},{"rank":34,"token_str":"[THINK]"},{"rank":35,"token_str":"[/THINK]"},
        \\{"rank":36,"token_str":"[MODEL_SETTINGS]"},{"rank":37,"token_str":"[/MODEL_SETTINGS]"}
        \\],"vocab":[
    );
    var b64_buf: [8]u8 = undefined;
    for (0..256) |b| {
        if (b > 0) try json_buf.append(alloc, ',');
        const one = [_]u8{@intCast(b)};
        const enc = std.base64.standard.Encoder.encode(&b64_buf, &one);
        try json_buf.print(alloc, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, enc });
    }
    try json_buf.appendSlice(alloc, "]}");

    var tok = try tok_mod.Tokenizer.initFromTekkenBytes(alloc, json_buf.items);
    defer tok.deinit();

    const msgs_json = "[{\"role\":\"system\",\"content\":\"Be concise.\"},{\"role\":\"user\",\"content\":\"Hi\"}]";
    const parsed_msgs = try std.json.parseFromSlice(std.json.Value, alloc, msgs_json, .{});
    defer parsed_msgs.deinit();

    const rendered = try renderMistral5Prompt(alloc, &tok, parsed_msgs.value, null, "max");
    defer alloc.free(rendered.ids);
    try std.testing.expectEqual(MistralEffort.max, rendered.effort);
    try std.testing.expectEqual(tok_mod.TEKKEN_BOS, rendered.ids[0]);
    try std.testing.expectEqual(tok_mod.TEKKEN_SYSTEM_PROMPT, rendered.ids[1]);
    try std.testing.expectEqual(tok_mod.TEKKEN_INST_END, rendered.ids[rendered.ids.len - 1]);

    // Verify stream parser transitions: [THINK] -> reasoning -> [/THINK] -> normal -> [TOOL_CALLS]fn[ARGS]{} -> </s>
    var sp = Mistral5StreamParser.init(alloc, &tok);
    defer sp.deinit();
    try std.testing.expect((try sp.feed(tok_mod.TEKKEN_THINK)) == .none);
    try std.testing.expectEqual(Mistral5StreamParser.State.reasoning, sp.state);
    const r_ev = try sp.feed(1000 + 'a');
    try std.testing.expectEqualStrings("a", r_ev.reasoning_delta);
    try std.testing.expect((try sp.feed(tok_mod.TEKKEN_THINK_END)) == .none);
    try std.testing.expectEqual(Mistral5StreamParser.State.normal, sp.state);
    const c_ev = try sp.feed(1000 + 'b');
    try std.testing.expectEqualStrings("b", c_ev.content_delta);
    try std.testing.expect((try sp.feed(tok_mod.TEKKEN_TOOL_CALLS)) == .none);
    _ = try sp.feed(1000 + 'f');
    _ = try sp.feed(tok_mod.TEKKEN_ARGS);
    _ = try sp.feed(1000 + '{');
    _ = try sp.feed(1000 + '}');
    const tc_ev = try sp.feed(tok_mod.TEKKEN_EOS);
    var tc = tc_ev.tool_call;
    defer tc.deinit(alloc);
    try std.testing.expectEqualStrings("f", tc.name);
    try std.testing.expectEqualStrings("{}", tc.arguments_json);

    // Verify [CALL_ID] payload does NOT pollute tool name!
    _ = try sp.feed(tok_mod.TEKKEN_TOOL_CALLS);
    _ = try sp.feed(1000 + 'g');
    _ = try sp.feed(tok_mod.TEKKEN_CALL_ID);
    _ = try sp.feed(1000 + 'x');
    _ = try sp.feed(1000 + '9');
    _ = try sp.feed(tok_mod.TEKKEN_ARGS);
    _ = try sp.feed(1000 + '{');
    _ = try sp.feed(1000 + '}');
    var tc2 = (try sp.feed(tok_mod.TEKKEN_EOS)).tool_call;
    defer tc2.deinit(alloc);
    try std.testing.expectEqualStrings("g", tc2.name);
    try std.testing.expectEqualStrings("{}", tc2.arguments_json);

    // Verify object-valued function.arguments (Ollama /api/chat) are serialized, not dropped to {}!
    const obj_msgs =
        \\[{"role":"user","content":"Weather?"},
        \\{"role":"assistant","tool_calls":[{"id":"c1","function":{"name":"get","arguments":{"city":"Oulu"}}}]}]
    ;
    const parsed_obj = try std.json.parseFromSlice(std.json.Value, alloc, obj_msgs, .{});
    defer parsed_obj.deinit();
    const r_obj = try renderMistral5Prompt(alloc, &tok, parsed_obj.value, null, "high");
    defer alloc.free(r_obj.ids);
    var dec_buf: std.ArrayList(u8) = .empty;
    defer dec_buf.deinit(alloc);
    for (r_obj.ids) |tid| try dec_buf.appendSlice(alloc, tok.tokenBytes(tid));
    try std.testing.expect(std.mem.indexOf(u8, dec_buf.items, "{\"city\": \"Oulu\"}") != null);

    // Verify reasoning_effort="none" prefills empty [THINK][/THINK] right after [/INST]!
    const r_none = try renderMistral5Prompt(alloc, &tok, parsed_msgs.value, null, "none");
    defer alloc.free(r_none.ids);
    try std.testing.expectEqual(MistralEffort.none, r_none.effort);
    try std.testing.expect(r_none.ids.len >= 3);
    try std.testing.expectEqual(tok_mod.TEKKEN_INST_END, r_none.ids[r_none.ids.len - 3]);
    try std.testing.expectEqual(tok_mod.TEKKEN_THINK, r_none.ids[r_none.ids.len - 2]);
    try std.testing.expectEqual(tok_mod.TEKKEN_THINK_END, r_none.ids[r_none.ids.len - 1]);
}
