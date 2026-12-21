//! OpenAI & Ollama JSON Response Builders (`GET /health`, `/v1/models`, `/api/tags`,
//! `/api/ps`, `/api/show`, plus streaming-final and non-streaming completion payloads).

const std = @import("std");
const chat_mod = @import("../chat_template.zig");
const http = @import("http.zig");
const cache = @import("cache.zig");

const ApiMode = http.ApiMode;
const EmittedTc = http.EmittedTc;
const ModelFamily = cache.ModelFamily;

pub const HealthInfo = struct {
    healthy: bool,
    backend_name: []const u8,
    dev_name: []const u8,
    dev_isa: []const u8,
    model_name: []const u8,
    family: ModelFamily,
    kv_q8: bool,
    mtp: bool,
    max_ctx: u32,
    last_tok_s: f64,
    last_prompt_tokens: usize,
    last_cached_tokens: usize,
    amd_layer_slice: bool,
    hybrid_moe: bool,
    ane_prefill_requested: bool,
    ane_prefill_active: bool,
    cors_origin: ?[]const u8,
};

pub fn sendHealthResponse(fd: i32, info: HealthInfo) void {
    var buf: [896]u8 = undefined;
    const body = std.fmt.bufPrint(
        &buf,
        "{{\"status\":\"{s}\",\"backend\":\"{s}\",\"device\":\"{s}\",\"isa\":\"{s}\",\"model\":\"{s}\",\"family\":\"{s}\",\"kv_cache\":\"{s}\",\"mtp\":{},\"max_ctx\":{d},\"last_tok_s\":{d:.1},\"last_prompt_tokens\":{d},\"last_cached_tokens\":{d}{s}{s}{s}}}",
        .{
            if (info.healthy) "ok" else "unhealthy",
            info.backend_name,
            info.dev_name,
            info.dev_isa,
            info.model_name,
            info.family.str(),
            if (info.kv_q8) "Q8_0" else "BF16",
            info.mtp,
            info.max_ctx,
            info.last_tok_s,
            info.last_prompt_tokens,
            info.last_cached_tokens,
            if (info.amd_layer_slice) ",\"layer_slice\":true" else "",
            if (info.hybrid_moe) ",\"hybrid_moe\":true" else "",
            if (info.ane_prefill_requested)
                (if (info.ane_prefill_active) ",\"ane_prefill\":true" else ",\"ane_prefill\":false")
            else
                "",
        },
    ) catch return;
    http.sendHttpResponse(fd, if (info.healthy) "200 OK" else "503 Service Unavailable", "application/json", body, info.cors_origin);
}

pub fn sendOpenAiModelsResponse(
    allocator: std.mem.Allocator,
    fd: i32,
    model_name: []const u8,
    model_aliases: []const []const u8,
    started_at: i64,
    fam: ModelFamily,
    cors_origin: ?[]const u8,
) void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    out.appendSlice(allocator, "{\"object\":\"list\",\"data\":[") catch return;
    const appendOne = struct {
        fn f(o: *std.ArrayList(u8), alloc: std.mem.Allocator, name: []const u8, created: i64, fm: ModelFamily, first: bool) !void {
            if (!first) try o.append(alloc, ',');
            try o.appendSlice(alloc, "{\"id\":");
            try chat_mod.appendJsonString(o, alloc, name);
            var b: [160]u8 = undefined;
            const s = try std.fmt.bufPrint(&b, ",\"object\":\"model\",\"created\":{d},\"owned_by\":\"tako\",\"family\":\"{s}\"}}", .{ created, fm.str() });
            try o.appendSlice(alloc, s);
        }
    }.f;
    appendOne(&out, allocator, model_name, started_at, fam, true) catch return;
    for (model_aliases) |al| {
        if (std.mem.eql(u8, al, model_name)) continue;
        appendOne(&out, allocator, al, started_at, fam, false) catch return;
    }
    out.appendSlice(allocator, "]}") catch return;
    http.sendHttpResponse(fd, "200 OK", "application/json", out.items, cors_origin);
}

pub fn sendOllamaModelsResponse(
    allocator: std.mem.Allocator,
    fd: i32,
    model_name: []const u8,
    model_aliases: []const []const u8,
    digest: []const u8,
    store_bytes: u64,
    vram_bytes: u64,
    started_at: i64,
    fam: ModelFamily,
    is_ps: bool,
    cors_origin: ?[]const u8,
) void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    var ts_b: [32]u8 = undefined;
    const mod_at = http.formatIso8601Utc(started_at, &ts_b);

    const appendOne = struct {
        fn f(o: *std.ArrayList(u8), alloc: std.mem.Allocator, name: []const u8, dig: []const u8, s_sz: u64, v_sz: u64, mod: []const u8, fm: ModelFamily, ps: bool, first: bool) !void {
            if (!first) try o.append(alloc, ',');
            try o.appendSlice(alloc, "{\"name\":");
            try chat_mod.appendJsonString(o, alloc, name);
            try o.appendSlice(alloc, ",\"model\":");
            try chat_mod.appendJsonString(o, alloc, name);
            var b: [512]u8 = undefined;
            const tail = if (ps)
                try std.fmt.bufPrint(
                    &b,
                    ",\"size\":{d},\"digest\":\"{s}\",\"size_vram\":{d},\"expires_at\":\"2099-01-01T00:00:00Z\",\"details\":{{\"format\":\"safetensors\",\"family\":\"{s}\",\"parameter_size\":\"{s}\",\"quantization_level\":\"{s}\"}}}}",
                    .{ s_sz, dig, v_sz, fm.str(), fm.parameterSize(), fm.quantizationLevel() },
                )
            else
                try std.fmt.bufPrint(
                    &b,
                    ",\"modified_at\":\"{s}\",\"size\":{d},\"digest\":\"{s}\",\"details\":{{\"format\":\"safetensors\",\"family\":\"{s}\",\"parameter_size\":\"{s}\",\"quantization_level\":\"{s}\"}}}}",
                    .{ mod, s_sz, dig, fm.str(), fm.parameterSize(), fm.quantizationLevel() },
                );
            try o.appendSlice(alloc, tail);
        }
    }.f;

    out.appendSlice(allocator, "{\"models\":[") catch return;
    appendOne(&out, allocator, model_name, digest, store_bytes, vram_bytes, mod_at, fam, is_ps, true) catch return;
    for (model_aliases) |al| {
        if (std.mem.eql(u8, al, model_name)) continue;
        appendOne(&out, allocator, al, digest, store_bytes, vram_bytes, mod_at, fam, is_ps, false) catch return;
    }
    out.appendSlice(allocator, "]}") catch return;
    http.sendHttpResponse(fd, "200 OK", "application/json", out.items, cors_origin);
}

pub fn sendOllamaShowResponse(fd: i32, fam: ModelFamily, cors_origin: ?[]const u8) void {
    var show_buf: [256]u8 = undefined;
    const show_body = std.fmt.bufPrint(
        &show_buf,
        "{{\"details\":{{\"format\":\"safetensors\",\"family\":\"{s}\",\"parameter_size\":\"{s}\",\"quantization_level\":\"{s}\"}},\"capabilities\":[\"completion\",\"tools\",\"thinking\"]}}",
        .{ fam.str(), fam.parameterSize(), fam.quantizationLevel() },
    ) catch return;
    http.sendHttpResponse(fd, "200 OK", "application/json", show_body, cors_origin);
}

pub const FinalPayload = struct {
    mode: ApiMode,
    stream: bool,
    cmpl_id: []const u8,
    created: i64,
    model_name: []const u8,
    content: []const u8,
    reasoning: []const u8,
    tool_calls: []const EmittedTc,
    finish_reason: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    prefill_ns: u64,
    gen_ns: u64,
    total_ns: u64,
    cors_origin: ?[]const u8,
};

fn appendOllamaHeader(out: *std.ArrayList(u8), allocator: std.mem.Allocator, model_name: []const u8) !void {
    var ts_b: [32]u8 = undefined;
    const ts = http.formatIso8601Utc(http.unixSec(), &ts_b);
    try out.appendSlice(allocator, "{\"model\":");
    try chat_mod.appendJsonString(out, allocator, model_name);
    try out.appendSlice(allocator, ",\"created_at\":\"");
    try out.appendSlice(allocator, ts);
}

fn appendOllamaDoneTail(out: *std.ArrayList(u8), allocator: std.mem.Allocator, p: FinalPayload, dur_ns: u64, newline: bool) !void {
    var tb: [320]u8 = undefined;
    const tail = try std.fmt.bufPrint(
        &tb,
        ",\"done\":true,\"done_reason\":\"{s}\",\"total_duration\":{d},\"load_duration\":0,\"prompt_eval_count\":{d},\"prompt_eval_duration\":{d},\"eval_count\":{d},\"eval_duration\":{d}}}{s}",
        .{ p.finish_reason, dur_ns, p.prompt_tokens, p.prefill_ns, p.completion_tokens, p.gen_ns, if (newline) "\n" else "" },
    );
    try out.appendSlice(allocator, tail);
}

fn appendOpenAiEnvelope(out: *std.ArrayList(u8), allocator: std.mem.Allocator, p: FinalPayload, prefix: []const u8, obj_str: []const u8) !void {
    try out.appendSlice(allocator, prefix);
    try out.appendSlice(allocator, "{\"id\":");
    try chat_mod.appendJsonString(out, allocator, p.cmpl_id);
    var b: [256]u8 = undefined;
    const mid = try std.fmt.bufPrint(&b, ",\"object\":\"{s}\",\"created\":{d},\"model\":", .{ obj_str, p.created });
    try out.appendSlice(allocator, mid);
    try chat_mod.appendJsonString(out, allocator, p.model_name);
}

pub fn sendFinalCompletionResponse(allocator: std.mem.Allocator, fd: i32, p: FinalPayload) void {
    const is_ollama = p.mode.isOllama();
    const is_raw = (p.mode == .openai_completions);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);

    if (p.stream) {
        if (is_ollama) {
            appendOllamaHeader(&out, allocator, p.model_name) catch return;
            out.appendSlice(allocator, if (p.mode == .ollama_generate)
                "\",\"response\":\"\""
            else
                "\",\"message\":{\"role\":\"assistant\",\"content\":\"\"}") catch return;
            appendOllamaDoneTail(&out, allocator, p, p.total_ns, true) catch return;
            http.writeAll(fd, out.items) catch {};
        } else {
            appendOpenAiEnvelope(&out, allocator, p, "data: ", if (is_raw) "text_completion" else "chat.completion.chunk") catch return;
            var b: [256]u8 = undefined;
            const fin = std.fmt.bufPrint(
                &b,
                ",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n",
                .{ p.finish_reason, p.prompt_tokens, p.completion_tokens, p.prompt_tokens + p.completion_tokens, p.cached_tokens },
            ) catch return;
            out.appendSlice(allocator, fin) catch return;
            http.writeAll(fd, out.items) catch {};
        }
        return;
    }

    if (is_ollama) {
        appendOllamaHeader(&out, allocator, p.model_name) catch return;
        if (p.mode == .ollama_generate) {
            out.appendSlice(allocator, "\",\"response\":") catch return;
            chat_mod.appendJsonString(&out, allocator, p.content) catch return;
            if (p.reasoning.len > 0) {
                out.appendSlice(allocator, ",\"thinking\":") catch return;
                chat_mod.appendJsonString(&out, allocator, p.reasoning) catch return;
            }
        } else {
            out.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":") catch return;
            chat_mod.appendJsonString(&out, allocator, p.content) catch return;
            if (p.reasoning.len > 0) {
                out.appendSlice(allocator, ",\"thinking\":") catch return;
                chat_mod.appendJsonString(&out, allocator, p.reasoning) catch return;
            }
            if (p.tool_calls.len > 0) {
                out.appendSlice(allocator, ",\"tool_calls\":[") catch return;
                for (p.tool_calls, 0..) |tc, ti| {
                    if (ti > 0) out.append(allocator, ',') catch return;
                    out.appendSlice(allocator, "{\"function\":{\"name\":") catch return;
                    chat_mod.appendJsonString(&out, allocator, tc.name) catch return;
                    out.appendSlice(allocator, ",\"arguments\":") catch return;
                    const trimmed = std.mem.trim(u8, tc.args, " \t\r\n");
                    if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
                        out.appendSlice(allocator, trimmed) catch return;
                    } else {
                        out.appendSlice(allocator, "{}") catch return;
                    }
                    out.appendSlice(allocator, "}}") catch return;
                }
                out.append(allocator, ']') catch return;
            }
            out.append(allocator, '}') catch return;
        }
        appendOllamaDoneTail(&out, allocator, p, p.prefill_ns + p.gen_ns, false) catch return;
        http.sendHttpResponse(fd, "200 OK", "application/json", out.items, p.cors_origin);
        return;
    }

    appendOpenAiEnvelope(&out, allocator, p, "", if (is_raw) "text_completion" else "chat.completion") catch return;
    out.appendSlice(allocator, ",\"system_fingerprint\":\"tako\",\"choices\":[{\"index\":0,") catch return;
    if (is_raw) {
        out.appendSlice(allocator, "\"text\":") catch return;
        chat_mod.appendJsonString(&out, allocator, p.content) catch return;
        out.appendSlice(allocator, ",\"finish_reason\":") catch return;
        chat_mod.appendJsonString(&out, allocator, p.finish_reason) catch return;
    } else {
        out.appendSlice(allocator, "\"message\":{\"role\":\"assistant\",\"content\":") catch return;
        if (p.content.len == 0 and p.tool_calls.len > 0) {
            out.appendSlice(allocator, "null") catch return;
        } else {
            chat_mod.appendJsonString(&out, allocator, p.content) catch return;
        }
        if (p.reasoning.len > 0) {
            out.appendSlice(allocator, ",\"reasoning_content\":") catch return;
            chat_mod.appendJsonString(&out, allocator, p.reasoning) catch return;
        }
        if (p.tool_calls.len > 0) {
            out.appendSlice(allocator, ",\"tool_calls\":[") catch return;
            for (p.tool_calls, 0..) |tc, ti| {
                if (ti > 0) out.append(allocator, ',') catch return;
                out.appendSlice(allocator, "{\"id\":") catch return;
                chat_mod.appendJsonString(&out, allocator, tc.id) catch return;
                out.appendSlice(allocator, ",\"type\":\"function\",\"function\":{\"name\":") catch return;
                chat_mod.appendJsonString(&out, allocator, tc.name) catch return;
                out.appendSlice(allocator, ",\"arguments\":") catch return;
                chat_mod.appendJsonString(&out, allocator, tc.args) catch return;
                out.appendSlice(allocator, "}}") catch return;
            }
            out.append(allocator, ']') catch return;
        }
        out.appendSlice(allocator, "},\"finish_reason\":") catch return;
        chat_mod.appendJsonString(&out, allocator, p.finish_reason) catch return;
    }
    var b: [256]u8 = undefined;
    const tail = std.fmt.bufPrint(
        &b,
        "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}",
        .{ p.prompt_tokens, p.completion_tokens, p.prompt_tokens + p.completion_tokens, p.cached_tokens },
    ) catch return;
    out.appendSlice(allocator, tail) catch return;
    http.sendHttpResponse(fd, "200 OK", "application/json", out.items, p.cors_origin);
}
