//! Staged Request Inference Pipeline for `tako serve`.
//!
//! Decomposes `handleInferenceRequest` into 6 clean, readable stages:
//!   1. `parseInferenceParams`  — validate JSON sampling/thinking/stop parameters
//!   2. `renderRequestPrompt`   — render Qwen4 / Mistral 5 / raw completion prompt IDs
//!   3. `resolvePrefixCache`    — multi-slot PrefixCache + KV archive lookup & restore
//!   4. `runPrefillWithCheckpoints` — system/LCP/penultimate chunked prefill + snapshots
//!   5. `runDecodeLoop`         — 1-submit fused MTP S=2 (greedy or lossless temp) or S=1
//!   6. `finishInferenceRequest` — fault/shutdown handling, holdback flush, turn-end save & reply

const std = @import("std");
const qwen4 = @import("../models/qwen4_nv.zig");
const qwen4_amd = @import("../models/qwen4_amd.zig");
const tok_mod = @import("../tokenizer.zig");
const chat_mod = @import("../chat_template.zig");
const m5_tpl = @import("../mistral_chat_template.zig");
const sampler = @import("../sampler.zig");
const http = @import("http.zig");
const cache = @import("cache.zig");
const engine_mod = @import("engine.zig");
const response = @import("response.zig");

const OwnerId = http.OwnerId;
const g_stop_requested = &http.g_stop_requested;
const nowNs = http.nowNs;
const unixSec = http.unixSec;
const writeAll = http.writeAll;
const ZeroingAllocator = http.ZeroingAllocator;
const sendJsonError = http.sendJsonError;
const exceedsEffectiveContext = http.exceedsEffectiveContext;
const isShutdownInterrupted = http.isShutdownInterrupted;
const sendContextLengthExceeded = http.sendContextLengthExceeded;
const clientSocketClosed = http.clientSocketClosed;
const sendStreamHeaders = http.sendStreamHeaders;
const longestStopPrefixSuffix = http.longestStopPrefixSuffix;
const getOptString = http.getOptString;
const getOptBool = http.getOptBool;
const getOptFloat = http.getOptFloat;
const getOptU32 = http.getOptU32;
const getOptU64 = http.getOptU64;
const cleanJsonContent = http.cleanJsonContent;
const ApiMode = http.ApiMode;
const EmittedTc = http.EmittedTc;
const sendOpenAiSseDelta = http.sendOpenAiSseDelta;
const sendOpenAiSseToolCall = http.sendOpenAiSseToolCall;
const sendOllamaStreamDelta = http.sendOllamaStreamDelta;
const sendOllamaStreamToolCall = http.sendOllamaStreamToolCall;

const hashSessionKey = cache.hashSessionKey;
const ThinkingBudget = cache.ThinkingBudget;
const defaultThinkingBudget = cache.defaultThinkingBudget;
const PrefixCache = cache.PrefixCache;
const planSystemCheckpoints = cache.planSystemCheckpoints;
const UnifiedStreamParser = engine_mod.UnifiedStreamParser;

fn reportEngineError(st: anytype, fd: i32, allocator: std.mem.Allocator, fault_msg: []const u8, err_msg: ?[]const u8) void {
    if (st.engine.isDeviceFaulted()) {
        st.unhealthy = true;
        sendJsonError(fd, allocator, "503 Service Unavailable", fault_msg, st.cfg.cors_origin);
        if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
    } else if (err_msg) |m| {
        sendJsonError(fd, allocator, "500 Internal Server Error", m, st.cfg.cors_origin);
    }
}

fn handlePreStreamFault(st: anytype, fd: i32, allocator: std.mem.Allocator, msg: []const u8) void {
    st.prefix_cache.clear();
    st.unhealthy = true;
    sendJsonError(fd, allocator, "503 Service Unavailable", msg, st.cfg.cors_origin);
    if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
}

const ParsedParams = struct {
    model_name: []const u8,
    stream: bool,
    max_tokens: u32,
    s_cfg: sampler.SampleConfig,
    seed: u64,
    want_json_format: bool,
    stop_strs: std.ArrayList([]const u8),
    enable_thinking: ?bool,
    reasoning_effort: ?[]const u8,
    preserve_thinking: bool,
    req_thinking_budget: ?u32,
    tools_val: ?std.json.Value,
    is_raw_completions: bool,
    session_tag: u64,

    fn deinit(self: *ParsedParams, allocator: std.mem.Allocator) void {
        self.stop_strs.deinit(allocator);
    }
};

fn parseInferenceParams(
    st: anytype,
    fd: i32,
    allocator: std.mem.Allocator,
    obj: std.json.ObjectMap,
    mode: ApiMode,
    hdr_session_key: ?[]const u8,
) ?ParsedParams {
    const cors = st.cfg.cors_origin;
    const is_ollama = mode.isOllama();
    const opts_map: ?std.json.ObjectMap = if (obj.get("options")) |ov| (if (ov == .object) ov.object else null) else null;

    var max_tokens: u32 = st.cfg.default_max_tokens;
    if (opts_map) |om| {
        if (getOptU32(om, "num_predict")) |np| {
            if (np > 0) max_tokens = np;
        }
    }
    if (getOptU32(obj, "max_completion_tokens")) |mt| {
        max_tokens = mt;
    } else if (getOptU32(obj, "max_tokens")) |mt| {
        max_tokens = mt;
    }

    const s_cfg = sampler.SampleConfig{
        .temperature = (if (opts_map) |om| getOptFloat(om, "temperature") else null) orelse getOptFloat(obj, "temperature") orelse st.cfg.default_temp,
        .top_p = (if (opts_map) |om| getOptFloat(om, "top_p") else null) orelse getOptFloat(obj, "top_p") orelse st.cfg.default_top_p,
        .top_k = (if (opts_map) |om| getOptU32(om, "top_k") else null) orelse getOptU32(obj, "top_k") orelse st.cfg.default_top_k,
        .min_p = (if (opts_map) |om| getOptFloat(om, "min_p") else null) orelse getOptFloat(obj, "min_p") orelse 0.0,
        .repetition_penalty = (if (opts_map) |om| getOptFloat(om, "repeat_penalty") else null) orelse getOptFloat(obj, "repetition_penalty") orelse 1.0,
        .presence_penalty = (if (opts_map) |om| getOptFloat(om, "presence_penalty") else null) orelse getOptFloat(obj, "presence_penalty") orelse 0.0,
        .frequency_penalty = (if (opts_map) |om| getOptFloat(om, "frequency_penalty") else null) orelse getOptFloat(obj, "frequency_penalty") orelse 0.0,
    };
    if (!std.math.isFinite(s_cfg.temperature) or s_cfg.temperature < 0.0 or
        !std.math.isFinite(s_cfg.top_p) or s_cfg.top_p <= 0.0 or s_cfg.top_p > 1.0 or
        !std.math.isFinite(s_cfg.min_p) or s_cfg.min_p < 0.0 or s_cfg.min_p > 1.0 or
        !std.math.isFinite(s_cfg.repetition_penalty) or s_cfg.repetition_penalty <= 0.0 or
        !std.math.isFinite(s_cfg.presence_penalty) or !std.math.isFinite(s_cfg.frequency_penalty) or
        (!s_cfg.isGreedy() and (s_cfg.top_k == 0 or s_cfg.top_k > sampler.FilteredDist.MAX_CANDS)))
    {
        sendJsonError(fd, allocator, "400 Bad Request", "Invalid sampling parameters (top_k must be in 1..256 when temperature > 0)", cors);
        return null;
    }

    var want_json_format = false;
    if (obj.get("format")) |fv| {
        if ((fv == .string and std.ascii.eqlIgnoreCase(fv.string, "json")) or fv == .object) want_json_format = true;
    }

    var stop_strs: std.ArrayList([]const u8) = .empty;
    const stop_sources = [_]?std.json.Value{
        obj.get("stop"),
        if (opts_map) |om| om.get("stop") else null,
    };
    for (stop_sources) |sv_opt| {
        if (sv_opt) |sv| {
            if (sv == .string and sv.string.len > 0) {
                stop_strs.append(allocator, sv.string) catch {};
            } else if (sv == .array) {
                for (sv.array.items) |it| {
                    if (it == .string and it.string.len > 0) stop_strs.append(allocator, it.string) catch {};
                }
            }
        }
    }

    var enable_thinking: ?bool = getOptBool(obj, "enable_thinking");
    var reasoning_effort: ?[]const u8 = getOptString(obj, "reasoning_effort");
    var preserve_thinking = true;
    var req_thinking_budget: ?u32 = st.cfg.default_thinking_budget;
    if (opts_map) |om| {
        if (getOptU32(om, "thinking_budget")) |tb| req_thinking_budget = tb;
    }
    if (getOptU32(obj, "thinking_budget")) |tb| req_thinking_budget = tb;
    if (obj.get("think")) |tv| {
        if (tv == .bool) {
            enable_thinking = tv.bool;
        } else if (tv == .string) {
            reasoning_effort = tv.string;
        }
    }
    if (obj.get("chat_template_kwargs")) |ctk| {
        if (ctk == .object) {
            if (getOptBool(ctk.object, "enable_thinking")) |b| enable_thinking = b;
            if (getOptString(ctk.object, "reasoning_effort")) |s| reasoning_effort = s;
            if (getOptBool(ctk.object, "preserve_thinking")) |b| preserve_thinking = b;
            if (getOptU32(ctk.object, "thinking_budget")) |tb| req_thinking_budget = tb;
        }
    }

    return .{
        .model_name = getOptString(obj, "model") orelse st.cfg.model_name,
        .stream = getOptBool(obj, "stream") orelse is_ollama,
        .max_tokens = max_tokens,
        .s_cfg = s_cfg,
        .seed = (if (opts_map) |om| getOptU64(om, "seed") else null) orelse getOptU64(obj, "seed") orelse nowNs(),
        .want_json_format = want_json_format,
        .stop_strs = stop_strs,
        .enable_thinking = enable_thinking,
        .reasoning_effort = reasoning_effort,
        .preserve_thinking = preserve_thinking,
        .req_thinking_budget = req_thinking_budget,
        .tools_val = obj.get("tools"),
        .is_raw_completions = (mode == .openai_completions) or (mode == .ollama_generate and (getOptBool(obj, "raw") orelse false)),
        .session_tag = hashSessionKey(hdr_session_key orelse getOptString(obj, "prompt_cache_key")),
    };
}

const RenderedPromptInfo = struct {
    ids: []u32,
    sys_end: usize = 0,
    sys_msg_end: usize = 0,
    starts_in_reasoning: bool = false,
    effective_effort: chat_mod.Effort = .off,
};

fn renderChatMessages(
    st: anytype,
    fd: i32,
    allocator: std.mem.Allocator,
    msgs_val: std.json.Value,
    tools_val: ?std.json.Value,
    p: *const ParsedParams,
) ?RenderedPromptInfo {
    const cors = st.cfg.cors_origin;
    if (st.engine.isMistral5()) {
        const m5_eff_str: ?[]const u8 = if (p.reasoning_effort) |re| re else if (p.enable_thinking == false) "none" else null;
        const rendered = m5_tpl.renderMistral5Prompt(allocator, st.tok, msgs_val, tools_val, m5_eff_str) catch {
            sendJsonError(fd, allocator, "400 Bad Request", "Mistral 5 chat template error", cors);
            return null;
        };
        return .{
            .ids = rendered.ids,
            .sys_end = rendered.sys_end,
            .sys_msg_end = rendered.sys_msg_end,
            .starts_in_reasoning = (rendered.effort != .none),
            .effective_effort = switch (rendered.effort) {
                .none => .off,
                .low => .low,
                .high => .high,
                .max => .xhigh,
            },
        };
    }
    const rendered = chat_mod.renderChatPrompt(
        allocator,
        st.tok,
        msgs_val,
        tools_val,
        p.enable_thinking,
        p.reasoning_effort,
        p.preserve_thinking,
        true,
    ) catch {
        sendJsonError(fd, allocator, "400 Bad Request", "Chat template error", cors);
        return null;
    };
    return .{
        .ids = rendered.ids,
        .sys_end = rendered.sys_end,
        .starts_in_reasoning = rendered.starts_in_reasoning,
        .effective_effort = rendered.effort,
    };
}

fn renderRequestPrompt(
    st: anytype,
    fd: i32,
    allocator: std.mem.Allocator,
    obj: std.json.ObjectMap,
    mode: ApiMode,
    p: *const ParsedParams,
) ?RenderedPromptInfo {
    const cors = st.cfg.cors_origin;
    if (p.is_raw_completions) {
        const pv = obj.get("prompt") orelse {
            sendJsonError(fd, allocator, "400 Bad Request", "Missing 'prompt'", cors);
            return null;
        };
        if (pv == .string) {
            const ids = st.tok.encode(allocator, pv.string, true) catch {
                sendJsonError(fd, allocator, "500 Internal Server Error", "Tokenization failed", cors);
                return null;
            };
            return .{ .ids = ids };
        }
        if (pv == .array) {
            var list: std.ArrayList(u32) = .empty;
            defer list.deinit(allocator);
            for (pv.array.items) |it| {
                if (it != .integer or it.integer < 0 or it.integer >= st.engine.vocabSize()) {
                    sendJsonError(fd, allocator, "400 Bad Request", "Invalid token ID in 'prompt' array", cors);
                    return null;
                }
                list.append(allocator, @intCast(it.integer)) catch return null;
            }
            return .{ .ids = list.toOwnedSlice(allocator) catch return null };
        }
        sendJsonError(fd, allocator, "400 Bad Request", "Invalid 'prompt' type", cors);
        return null;
    }

    if (mode == .ollama_generate) {
        const pv = getOptString(obj, "prompt") orelse {
            sendJsonError(fd, allocator, "400 Bad Request", "Missing 'prompt'", cors);
            return null;
        };
        var synth_arr = std.json.Array.init(allocator);
        defer synth_arr.deinit();
        var sys_obj: std.json.ObjectMap = .empty;
        defer sys_obj.deinit(allocator);
        if (getOptString(obj, "system")) |sys_str| {
            if (sys_str.len > 0) {
                sys_obj.put(allocator, "role", .{ .string = "system" }) catch return null;
                sys_obj.put(allocator, "content", .{ .string = sys_str }) catch return null;
                synth_arr.append(.{ .object = sys_obj }) catch return null;
            }
        }
        var usr_obj: std.json.ObjectMap = .empty;
        defer usr_obj.deinit(allocator);
        usr_obj.put(allocator, "role", .{ .string = "user" }) catch return null;
        usr_obj.put(allocator, "content", .{ .string = pv }) catch return null;
        synth_arr.append(.{ .object = usr_obj }) catch return null;
        return renderChatMessages(st, fd, allocator, .{ .array = synth_arr }, null, p);
    }

    const msgs_val = obj.get("messages") orelse {
        sendJsonError(fd, allocator, "400 Bad Request", "Missing 'messages'", cors);
        return null;
    };
    return renderChatMessages(st, fd, allocator, msgs_val, p.tools_val, p);
}

const CacheResolveResult = struct {
    cached_tokens: usize = 0,
    best_partial_lcp: PrefixCache.PartialLcpResult = .{},
    arch_restore: qwen4.kv_archive.RestoreInfo = .{ .cached_tokens = 0, .backend = .none, .elapsed_ns = 0 },
};

fn resolvePrefixCache(
    st: anytype,
    fd: i32,
    allocator: std.mem.Allocator,
    prompt_ids: []const u32,
    sys_end: usize,
    observe_mtp: bool,
    session_tag: u64,
) ?CacheResolveResult {
    var out: CacheResolveResult = .{};
    if (st.cfg.enable_prefix_cache) {
        if (st.engine.selfContainedSnapshots()) {
            const lcp_cap: usize = if (sys_end > 0) sys_end else 4096;
            out.best_partial_lcp = st.prefix_cache.findBestPartialLcp(prompt_ids, observe_mtp, lcp_cap);
        }
        const live_idx_opt = st.prefix_cache.findBestMatch(prompt_ids, observe_mtp, session_tag);
        const live_len: usize = if (live_idx_opt) |li| (if (st.prefix_cache.snaps[li]) |sp| sp.tokensSlice().len else 0) else 0;
        const arch_hit_opt = st.engine.findBestArchiveMatch(prompt_ids, observe_mtp, session_tag);
        const arch_len: usize = if (arch_hit_opt) |ah| ah.len else 0;
        const use_arch = (arch_hit_opt != null and arch_len > live_len);

        if (st.prefix_cache.findDeepest()) |deep_idx| {
            if (st.prefix_cache.snaps[deep_idx]) |*deep_sp| {
                const is_destructive = use_arch or live_len == 0 or live_len < deep_sp.tokensSlice().len;
                if (is_destructive) {
                    const pin: ?usize = if (use_arch) arch_hit_opt.?.slot else null;
                    _ = st.engine.archiveLiveSnapshot(deep_sp, st.prefix_cache.slot_session[deep_idx], pin) catch {
                        if (st.engine.isDeviceFaulted()) {
                            reportEngineError(st, fd, allocator, "GPU fault during KV archive", null);
                            return null;
                        }
                    };
                }
            }
        }

        if (use_arch) {
            const slot = arch_hit_opt.?.slot;
            st.prefix_cache.clear();
            if (st.engine.restoreFromKvArchive(slot)) |info| {
                out.arch_restore = info;
                out.cached_tokens = info.cached_tokens;
                if (st.engine.cloneArchiveSnapshotForLive(slot, st.allocator)) |cloned| {
                    st.prefix_cache.saveForSession(.{ .qwen4 = cloned.snap }, cloned.session_tag);
                } else |_| {}
            } else |_| {
                if (st.engine.isDeviceFaulted()) {
                    reportEngineError(st, fd, allocator, "GPU fault during KV archive restore", null);
                    return null;
                }
                out.cached_tokens = 0;
            }
        } else if (live_idx_opt) |snap_idx| {
            if (st.prefix_cache.snaps[snap_idx]) |*sp| {
                const snap_tok_len = sp.tokensSlice().len;
                if (st.engine.restorePrefixSnapshot(sp)) {
                    out.cached_tokens = snap_tok_len;
                } else |_| {
                    if (st.engine.isDeviceFaulted()) {
                        reportEngineError(st, fd, allocator, "GPU fault during prefix restore", null);
                        return null;
                    }
                    st.prefix_cache.clear();
                    out.cached_tokens = 0;
                }
            }
        }
    }

    if (out.cached_tokens == 0) {
        if (!st.engine.selfContainedSnapshots()) st.prefix_cache.clear();
        st.engine.resetCache() catch {
            st.unhealthy = true;
            sendJsonError(fd, allocator, "503 Service Unavailable", "Cache reset failed", st.cfg.cors_origin);
            if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
            return null;
        };
    } else if (out.arch_restore.backend == .none and !st.engine.selfContainedSnapshots()) {
        st.prefix_cache.invalidateBeyond(out.cached_tokens);
    }
    return out;
}

const PrefillResult = struct {
    first_res: qwen4.StepResult,
    is_nothink_tail: bool,
};

fn runPrefillWithCheckpoints(
    st: anytype,
    fd: i32,
    allocator: std.mem.Allocator,
    prompt_ids: []const u32,
    sys_end: usize,
    sys_msg_end: usize,
    observe_mtp: bool,
    session_tag: u64,
    cache_res: CacheResolveResult,
) ?PrefillResult {
    const cors = st.cfg.cors_origin;
    var cached_tokens = cache_res.cached_tokens;

    if (st.cfg.enable_prefix_cache) {
        const cp_plan = planSystemCheckpoints(
            cached_tokens,
            sys_end,
            sys_msg_end,
            cache_res.best_partial_lcp.lcp,
            cache_res.best_partial_lcp.diverged,
            prompt_ids.len,
            st.engine.selfContainedSnapshots(),
        );
        for (cp_plan.slice()) |cut| {
            if (cut <= cached_tokens or cut >= prompt_ids.len) continue;
            const seg = prompt_ids[cached_tokens..cut];
            var seg_off: usize = 0;
            const seg_step: usize = st.engine.maxBatch(seg.len);
            while (seg_off < seg.len) {
                if (g_stop_requested.load(.acquire)) {
                    sendJsonError(fd, allocator, "503 Service Unavailable", "Server shutting down", cors);
                    return null;
                }
                if (clientSocketClosed(fd)) return null;
                const take = @min(seg.len - seg_off, seg_step);
                const sub = seg[seg_off .. seg_off + take];
                const res = if (observe_mtp and st.engine.hasMtpChunkPrefill()) blk_sm: {
                    const hint: ?u32 = if (seg_off + take < seg.len) seg[seg_off + take] else null;
                    break :blk_sm st.engine.prefillForMtpChunk(sub, false, hint);
                } else if (st.engine == .m5_nv)
                    st.engine.prefillChunkPlain(sub, false)
                else if (observe_mtp)
                    st.engine.prefillForMtp(sub)
                else if (st.engine.selfContainedSnapshots())
                    st.engine.prefillChunkPlain(sub, false)
                else
                    st.engine.prefillPlain(sub);
                _ = res catch {
                    reportEngineError(st, fd, allocator, "GPU fault during prefill", "Prefill failed");
                    return null;
                };
                seg_off += take;
            }
            if (st.engine.capturePrefixSnapshot(st.allocator, prompt_ids[0..cut], observe_mtp)) |snap| {
                st.prefix_cache.saveSystemPrompt(snap);
            } else |_| {
                if (st.engine.isDeviceFaulted()) {
                    reportEngineError(st, fd, allocator, "GPU fault during prefix snapshot", null);
                    return null;
                }
            }
            cached_tokens = cut;
        }
    }

    const suffix = prompt_ids[cached_tokens..];
    const is_nothink_tail = st.engine.isMistral5() and prompt_ids.len >= 18 and
        prompt_ids[prompt_ids.len - 2] == tok_mod.TEKKEN_THINK and
        prompt_ids[prompt_ids.len - 1] == tok_mod.TEKKEN_THINK_END;
    const m5_tail_len: usize = if (is_nothink_tail) 2 else 1;
    var saved_m5_penultimate = false;

    const first_res: qwen4.StepResult = blk_pre: {
        if (st.engine.selfContainedSnapshots()) {
            const m5_batch: usize = st.engine.maxBatch(suffix.len);
            const min_penult_len: usize = if (is_nothink_tail) 18 else 32;
            const want_penult = st.cfg.enable_prefix_cache and prompt_ids.len >= min_penult_len and suffix.len > m5_tail_len;
            const main_len: usize = if (want_penult) suffix.len - m5_tail_len else suffix.len;
            var off: usize = 0;
            var last_r: qwen4.StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
            while (off < main_len) {
                if (g_stop_requested.load(.acquire)) {
                    sendJsonError(fd, allocator, "503 Service Unavailable", "Server shutting down", cors);
                    return null;
                }
                if (clientSocketClosed(fd)) return null;
                const take = @min(main_len - off, m5_batch);
                const compute_lg = !want_penult and (off + take == main_len);
                const chunk_res = if (observe_mtp and st.engine.hasMtpChunkPrefill()) blk_mc: {
                    const hint: ?u32 = if (off + take < main_len) suffix[off + take] else null;
                    break :blk_mc st.engine.prefillForMtpChunk(suffix[off .. off + take], compute_lg, hint);
                } else st.engine.prefillChunkPlain(suffix[off .. off + take], compute_lg);
                last_r = chunk_res catch {
                    reportEngineError(st, fd, allocator, "GPU fault during prefill", "Prefill failed");
                    return null;
                };
                off += take;
            }
            if (want_penult) {
                if (st.engine.capturePrefixSnapshot(st.allocator, prompt_ids[0 .. prompt_ids.len - m5_tail_len], observe_mtp)) |snap| {
                    st.prefix_cache.saveForSession(snap, session_tag);
                    saved_m5_penultimate = true;
                } else |_| {
                    if (st.engine.isDeviceFaulted()) {
                        reportEngineError(st, fd, allocator, "GPU fault during prefix snapshot", null);
                        return null;
                    }
                }
                const tail_res = if (observe_mtp and st.engine.hasMtpChunkPrefill())
                    st.engine.prefillForMtpChunk(suffix[suffix.len - m5_tail_len ..], true, null)
                else
                    st.engine.prefillChunkPlain(suffix[suffix.len - m5_tail_len ..], true);
                last_r = tail_res catch {
                    reportEngineError(st, fd, allocator, "GPU fault during prefill", "Prefill failed");
                    return null;
                };
            }
            break :blk_pre last_r;
        }
        if (st.engine == .amd and suffix.len > qwen4_amd.MAX_BATCH) {
            const batch_step: usize = qwen4_amd.MAX_BATCH;
            var off: usize = 0;
            var last_r: qwen4.StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
            while (off < suffix.len) {
                if (g_stop_requested.load(.acquire)) {
                    sendJsonError(fd, allocator, "503 Service Unavailable", "Server shutting down", cors);
                    return null;
                }
                if (clientSocketClosed(fd)) return null;
                const take = @min(suffix.len - off, batch_step);
                const chunk_r = if (observe_mtp)
                    st.engine.prefillForMtp(suffix[off .. off + take])
                else
                    st.engine.prefillPlain(suffix[off .. off + take]);
                last_r = chunk_r catch {
                    reportEngineError(st, fd, allocator, "GPU fault during prefill", "Prefill failed");
                    return null;
                };
                off += take;
            }
            break :blk_pre last_r;
        }
        const direct_r = if (observe_mtp) st.engine.prefillForMtp(suffix) else st.engine.prefillPlain(suffix);
        break :blk_pre direct_r catch {
            reportEngineError(st, fd, allocator, "GPU fault during prefill", "Prefill failed");
            return null;
        };
    };

    if (st.cfg.enable_prefix_cache and prompt_ids.len >= 16 and !saved_m5_penultimate and !(st.engine.selfContainedSnapshots() and suffix.len <= m5_tail_len)) {
        if (st.engine.capturePrefixSnapshot(st.allocator, prompt_ids, observe_mtp)) |snap| {
            st.prefix_cache.saveForSession(snap, session_tag);
        } else |_| {
            if (st.engine.isDeviceFaulted()) {
                reportEngineError(st, fd, allocator, "GPU fault during prefix snapshot", null);
                return null;
            }
        }
    }

    return .{ .first_res = first_res, .is_nothink_tail = is_nothink_tail };
}

/// Encapsulates token emission, stop-string holdback, streaming deltas, and thinking-budget tracking.
const TokenEmitter = struct {
    allocator: std.mem.Allocator,
    fd: i32,
    stream: bool,
    mode: ApiMode,
    cmpl_id: []const u8,
    created: i64,
    model_name: []const u8,
    tok: *const tok_mod.Tokenizer,
    parser: *UnifiedStreamParser,
    think_budget: *ThinkingBudget,
    all_tokens: *std.ArrayList(u32),
    seen_counts: *std.AutoHashMapUnmanaged(u32, u32),
    stops: []const []const u8,
    full_reasoning: std.ArrayList(u8) = .empty,
    full_content: std.ArrayList(u8) = .empty,
    full_tcs: std.ArrayList(EmittedTc) = .empty,
    streamed_content_len: usize = 0,
    completion_tokens: u32 = 0,
    finish_reason: []const u8 = "length",
    client_disconnected: bool = false,
    stop_hit: bool = false,

    fn deinit(self: *TokenEmitter) void {
        self.full_reasoning.deinit(self.allocator);
        self.full_content.deinit(self.allocator);
        for (self.full_tcs.items) |tc| {
            self.allocator.free(tc.id);
            self.allocator.free(tc.name);
            self.allocator.free(tc.args);
        }
        self.full_tcs.deinit(self.allocator);
    }

    fn sendContentChunk(self: *TokenEmitter, txt: []const u8) bool {
        if (self.mode.isOllama()) {
            sendOllamaStreamDelta(self.fd, self.allocator, self.model_name, self.mode == .ollama_generate, false, txt) catch {
                self.client_disconnected = true;
                return false;
            };
        } else {
            sendOpenAiSseDelta(self.fd, self.allocator, self.cmpl_id, self.created, self.model_name, self.mode == .openai_completions, "content", txt) catch {
                self.client_disconnected = true;
                return false;
            };
        }
        return true;
    }

    fn emit(self: *TokenEmitter, tok_id: u32, track_penalties: bool) bool {
        self.all_tokens.append(self.allocator, tok_id) catch {};
        if (track_penalties) {
            const gop = self.seen_counts.getOrPut(self.allocator, tok_id) catch null;
            if (gop) |g| g.value_ptr.* = if (g.found_existing) g.value_ptr.* + 1 else 1;
        }
        self.completion_tokens += 1;

        var hit_stop = false;
        const ev = self.parser.feed(tok_id) catch {
            self.stop_hit = true;
            return true;
        };
        switch (ev) {
            .none => {},
            .stop_eos => {
                self.finish_reason = if (self.full_tcs.items.len > 0) "tool_calls" else "stop";
                hit_stop = true;
            },
            .reasoning_delta => |txt| {
                self.full_reasoning.appendSlice(self.allocator, txt) catch {};
                if (self.stream) {
                    if (self.mode.isOllama()) {
                        sendOllamaStreamDelta(self.fd, self.allocator, self.model_name, self.mode == .ollama_generate, true, txt) catch {
                            self.client_disconnected = true;
                            hit_stop = true;
                        };
                    } else if (self.mode == .openai_chat) {
                        sendOpenAiSseDelta(self.fd, self.allocator, self.cmpl_id, self.created, self.model_name, false, "reasoning_content", txt) catch {
                            self.client_disconnected = true;
                            hit_stop = true;
                        };
                    }
                }
            },
            .content_delta => |txt| {
                const prev_len = self.full_content.items.len;
                self.full_content.appendSlice(self.allocator, txt) catch {};
                var matched_stop = false;
                var best_cut = self.full_content.items.len;
                for (self.stops) |sw| {
                    const search_from = if (prev_len >= sw.len) prev_len - sw.len else 0;
                    if (std.mem.indexOfPos(u8, self.full_content.items, search_from, sw)) |pos| {
                        if (pos < best_cut) {
                            best_cut = pos;
                            matched_stop = true;
                        }
                    }
                }
                if (matched_stop) {
                    self.full_content.shrinkRetainingCapacity(best_cut);
                    if (self.stream and best_cut > self.streamed_content_len) {
                        _ = self.sendContentChunk(self.full_content.items[self.streamed_content_len..best_cut]);
                        self.streamed_content_len = best_cut;
                    }
                    self.finish_reason = "stop";
                    hit_stop = true;
                } else if (self.stream) {
                    const hold = longestStopPrefixSuffix(self.full_content.items, self.stops);
                    const safe_end = self.full_content.items.len - hold;
                    if (safe_end > self.streamed_content_len) {
                        if (!self.sendContentChunk(self.full_content.items[self.streamed_content_len..safe_end])) {
                            hit_stop = true;
                        } else {
                            self.streamed_content_len = safe_end;
                        }
                    }
                }
            },
            .tool_call => |tc_raw| {
                var tc_id_b: [32]u8 = undefined;
                const tc_id_s = std.fmt.bufPrint(&tc_id_b, "call_tako_{d}", .{self.full_tcs.items.len}) catch "call_tako_0";
                if (self.allocator.dupe(u8, tc_id_s)) |tc_id| {
                    const tc = EmittedTc{ .id = tc_id, .name = tc_raw.name, .args = tc_raw.arguments_json };
                    const tc_idx = self.full_tcs.items.len;
                    if (self.full_tcs.append(self.allocator, tc)) |_| {
                        if (self.stream) {
                            if (self.mode == .openai_chat) {
                                sendOpenAiSseToolCall(self.fd, self.allocator, self.cmpl_id, self.created, self.model_name, tc_idx, tc) catch {
                                    self.client_disconnected = true;
                                    hit_stop = true;
                                };
                            } else if (self.mode == .ollama_chat) {
                                sendOllamaStreamToolCall(self.fd, self.allocator, self.model_name, tc) catch {
                                    self.client_disconnected = true;
                                    hit_stop = true;
                                };
                            }
                        }
                        if (!hit_stop and self.parser.* == .mistral5 and tok_id == tok_mod.TEKKEN_EOS) {
                            self.finish_reason = "tool_calls";
                            hit_stop = true;
                        }
                    } else |_| {}
                } else |_| {}
            },
        }
        self.think_budget.observeEmitted(tok_id, self.parser.curState(), self.tok.tokenBytes(tok_id));
        self.stop_hit = hit_stop;
        return hit_stop;
    }
};

const DecodeStats = struct {
    decode_failed: bool = false,
    mtp_verify_steps: u64 = 0,
    mtp_accepted_drafts: u64 = 0,
};

fn runDecodeLoop(
    st: anytype,
    fd: i32,
    p: *const ParsedParams,
    first_tok: u32,
    use_mtp: bool,
    think_end_tok: u32,
    em: *TokenEmitter,
    rng: *std.Random.Xoshiro256,
) DecodeStats {
    var stats: DecodeStats = .{};
    if (em.stop_hit or em.completion_tokens >= p.max_tokens) return stats;

    if (use_mtp and st.engine == .m5_nv and st.engine.m5_nv.canMtpDraft()) {
        const m5 = st.engine.m5_nv;
        const m5_samp: ?sampler.SampleConfig = if (p.s_cfg.isGreedy()) null else p.s_cfg;
        var anchor = first_tok;
        var cur_draft: u32 = m5.mtpDraftInitial(anchor) catch {
            stats.decode_failed = true;
            return stats;
        };
        var fallback_s1 = false;
        while (!stats.decode_failed and !em.stop_hit and !em.client_disconnected and em.completion_tokens < p.max_tokens and !g_stop_requested.load(.acquire)) {
            if (clientSocketClosed(fd)) {
                em.client_disconnected = true;
                break;
            }
            const force_think_end = em.think_budget.shouldForceClose(em.parser.curState());
            if (fallback_s1 or force_think_end or m5.pos + 2 > m5.max_ctx or m5.mtp_pos + 2 > m5.max_ctx) {
                if (m5.pos >= m5.max_ctx) break;
                const r = m5.decodeOne(anchor, if (force_think_end) null else m5_samp, if (force_think_end) null else rng, null) catch {
                    stats.decode_failed = true;
                    break;
                };
                const next_t: u32 = if (force_think_end) blk_ft: {
                    em.think_budget.forced_closed = true;
                    fallback_s1 = true;
                    break :blk_ft think_end_tok;
                } else r.token_id;
                anchor = next_t;
                _ = em.emit(next_t, false);
                continue;
            }
            const want_next = (em.completion_tokens + 1 < p.max_tokens);
            const vr = m5.stepVerifyAndDraft(anchor, cur_draft, m5_samp, rng, null, want_next) catch {
                stats.decode_failed = true;
                break;
            };
            _ = em.emit(vr.tok0, false);
            if (vr.accepted) {
                if (!em.stop_hit and em.completion_tokens < p.max_tokens) {
                    _ = em.emit(vr.tok1, false);
                }
                anchor = vr.tok1;
            } else {
                anchor = vr.tok0;
            }
            cur_draft = vr.next_draft;
        }
        return stats;
    }

    if (use_mtp and st.engine != .m5_nv) {
        var anchor = first_tok;
        var cur_draft: u32 = st.engine.mtpDraftInitial(anchor) catch {
            stats.decode_failed = true;
            return stats;
        };
        while (!stats.decode_failed and !em.stop_hit and !em.client_disconnected and em.completion_tokens < p.max_tokens and !g_stop_requested.load(.acquire)) {
            if (clientSocketClosed(fd)) {
                em.client_disconnected = true;
                break;
            }
            const force_think_end = em.think_budget.shouldForceClose(em.parser.curState());
            if (st.engine.curPos() + 2 > st.engine.maxCtx() or st.engine.curMtpPos() + 2 > st.engine.maxCtx()) {
                if (st.engine.curPos() >= st.engine.maxCtx()) break;
                const r = st.engine.stepOnePlain(anchor) catch {
                    stats.decode_failed = true;
                    break;
                };
                const next_t: u32 = if (force_think_end) blk_ft: {
                    em.think_budget.forced_closed = true;
                    break :blk_ft think_end_tok;
                } else if (p.s_cfg.isGreedy()) r.next_tok else blk: {
                    const d = st.engine.buildDistForSlot(0, p.s_cfg, null) catch {
                        stats.decode_failed = true;
                        break;
                    };
                    break :blk d.sample(rng);
                };
                _ = em.emit(next_t, false);
                break;
            }

            const pos0 = st.engine.curPos();
            const vr = st.engine.stepVerifyAndDraft(anchor, cur_draft) catch {
                stats.decode_failed = true;
                break;
            };
            stats.mtp_verify_steps += 1;

            var accepted = false;
            var bonus_tok: u32 = vr.tok0;
            if (force_think_end) {
                em.think_budget.forced_closed = true;
                accepted = (cur_draft == think_end_tok);
                bonus_tok = think_end_tok;
            } else if (p.s_cfg.isGreedy()) {
                accepted = (vr.tok0 == cur_draft);
                bonus_tok = vr.tok0;
            } else {
                const p0 = st.engine.buildDistForSlot(0, p.s_cfg, null) catch {
                    st.engine.markPoisoned();
                    stats.decode_failed = true;
                    break;
                };
                const p_acc = p0.probOf(cur_draft);
                accepted = (p_acc >= 1.0) or (p_acc > 0.0 and rng.random().float(f32) < p_acc);
                if (!accepted) bonus_tok = sampler.sampleExcluding(&p0, cur_draft, rng);
            }

            if (accepted) {
                stats.mtp_accepted_drafts += 1;
                st.engine.commitFastAccept(pos0);
                _ = em.emit(cur_draft, false);
                if (!em.stop_hit and em.completion_tokens < p.max_tokens) {
                    const tok1: u32 = if (p.s_cfg.isGreedy()) vr.tok1 else blk_t1: {
                        const p1 = st.engine.buildDistForSlot(1, p.s_cfg, null) catch {
                            stats.decode_failed = true;
                            break;
                        };
                        break :blk_t1 p1.sample(rng);
                    };
                    _ = em.emit(tok1, false);
                    anchor = tok1;
                    if (!em.stop_hit and em.completion_tokens < p.max_tokens) {
                        cur_draft = if (tok1 == vr.tok1)
                            vr.spec_next_draft
                        else
                            (st.engine.mtpRedraftSlot1(pos0 + 1, tok1) catch {
                                stats.decode_failed = true;
                                break;
                            });
                    }
                }
            } else {
                _ = em.emit(bonus_tok, false);
                const want_more = !em.stop_hit and em.completion_tokens < p.max_tokens;
                cur_draft = st.engine.mtpRollbackAndDraft(pos0, bonus_tok, want_more) catch {
                    stats.decode_failed = true;
                    break;
                };
                anchor = bonus_tok;
            }
        }
        return stats;
    }

    var cur_tok = first_tok;
    while (!stats.decode_failed and !em.stop_hit and !em.client_disconnected and em.completion_tokens < p.max_tokens and !g_stop_requested.load(.acquire)) {
        if (clientSocketClosed(fd)) {
            em.client_disconnected = true;
            break;
        }
        if (st.engine.curPos() >= st.engine.maxCtx()) break;
        const force_think_end = em.think_budget.shouldForceClose(em.parser.curState());
        const r = st.engine.stepOnePlain(cur_tok) catch {
            stats.decode_failed = true;
            break;
        };
        const next_t: u32 = if (force_think_end) blk_ft: {
            em.think_budget.forced_closed = true;
            break :blk_ft think_end_tok;
        } else if (p.s_cfg.isGreedy()) r.next_tok else blk: {
            const d = st.engine.buildDistForSlot(0, p.s_cfg, if (p.s_cfg.hasPenalties()) em.seen_counts else null) catch {
                stats.decode_failed = true;
                break;
            };
            break :blk d.sample(rng);
        };
        cur_tok = next_t;
        _ = em.emit(cur_tok, p.s_cfg.hasPenalties());
    }
    return stats;
}

fn sendStreamOrJsonError(fd: i32, allocator: std.mem.Allocator, stream: bool, is_ollama: bool, status: []const u8, msg: []const u8, cors: ?[]const u8) void {
    if (stream) {
        if (is_ollama) {
            var b: [192]u8 = undefined;
            if (std.fmt.bufPrint(&b, "{{\"error\":\"{s}\",\"done\":true}}\n", .{msg})) |s| writeAll(fd, s) catch {} else |_| {}
        } else {
            var b: [256]u8 = undefined;
            if (std.fmt.bufPrint(&b, "data: {{\"error\":{{\"message\":\"{s}\",\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n", .{msg})) |s| writeAll(fd, s) catch {} else |_| {}
        }
    } else {
        sendJsonError(fd, allocator, status, msg, cors);
    }
}

pub fn handleInferenceRequest(st: anytype, fd: i32, req_body: []const u8, mode: ApiMode, owner: OwnerId, hdr_session_key: ?[]const u8) void {
    var zero_alloc = ZeroingAllocator{ .child = st.allocator };
    const allocator = zero_alloc.allocator();
    const cors = st.cfg.cors_origin;
    const is_ollama = mode.isOllama();

    if (st.unhealthy or st.engine.isDeviceFaulted()) {
        handlePreStreamFault(st, fd, allocator, "GPU engine unhealthy; restart required");
        return;
    }

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, req_body, .{}) catch {
        sendJsonError(fd, allocator, "400 Bad Request", "Invalid JSON body", cors);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        sendJsonError(fd, allocator, "400 Bad Request", "Expected JSON object", cors);
        return;
    }
    const obj = parsed.value.object;

    var params = parseInferenceParams(st, fd, allocator, obj, mode, hdr_session_key) orelse return;
    defer params.deinit(allocator);
    var rng = std.Random.Xoshiro256.init(params.seed);

    const rendered = renderRequestPrompt(st, fd, allocator, obj, mode, &params) orelse return;
    const prompt_ids = rendered.ids;
    defer allocator.free(prompt_ids);

    if (prompt_ids.len == 0) {
        sendJsonError(fd, allocator, "400 Bad Request", "Empty prompt", cors);
        return;
    }
    if (exceedsEffectiveContext(prompt_ids.len, params.max_tokens, st.engine.maxCtx())) {
        sendContextLengthExceeded(fd, allocator, prompt_ids.len, st.engine.maxCtx(), cors);
        return;
    }

    st.req_counter += 1;
    const created = unixSec();
    var id_buf: [64]u8 = undefined;
    const cmpl_id = std.fmt.bufPrint(&id_buf, "chatcmpl-tako-{d}-{x}", .{ st.req_counter, @as(u32, @truncate(nowNs())) }) catch "chatcmpl-tako";

    // Multi-tenant isolation: if API key owner changed, clear prefix cache and scrub shared VRAM!
    if (st.last_owner) |prev_owner| {
        if (!std.crypto.timing_safe.eql(OwnerId, prev_owner, owner)) {
            st.prefix_cache.clear();
            st.engine.scrubSessionMemoryChecked() catch {
                st.unhealthy = true;
                sendJsonError(fd, allocator, "503 Service Unavailable", "Session scrub failed", cors);
                return;
            };
        }
    }
    st.last_owner = owner;

    defer if (!st.cfg.enable_prefix_cache) {
        st.prefix_cache.clear();
        st.engine.scrubRequestMemoryChecked() catch {
            st.unhealthy = true;
            if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
        };
    };

    var use_gpu_cands = !params.s_cfg.isGreedy() and !params.s_cfg.hasPenalties() and params.s_cfg.top_k >= 1 and params.s_cfg.top_k <= sampler.FilteredDist.MAX_CANDS;
    var req_cand_delta: f32 = 0.0;
    if (use_gpu_cands) {
        if (st.engine == .m5_agx or st.engine == .q4_agx) {
            req_cand_delta = @max(3.5, 11.5 * params.s_cfg.temperature);
            if (params.s_cfg.min_p > 0.0 and params.s_cfg.min_p < 1.0 and params.s_cfg.top_p >= 1.0) {
                req_cand_delta = @min(req_cand_delta, -@log(params.s_cfg.min_p) * params.s_cfg.temperature + 0.5);
            }
            if (req_cand_delta > 10.5) {
                use_gpu_cands = false;
                req_cand_delta = 0.0;
            }
        } else if (st.engine == .m5_nv) {
            req_cand_delta = @max(3.5, 11.5 * params.s_cfg.temperature);
        } else {
            req_cand_delta = @max(10.0, 14.0 * params.s_cfg.temperature);
        }
    }
    st.engine.setCandDelta(req_cand_delta);
    defer st.engine.setCandDelta(0.0);
    st.engine.setLmForceFull((st.engine == .m5_agx or st.engine == .q4_agx) and !params.s_cfg.isGreedy() and !use_gpu_cands);
    defer st.engine.setLmForceFull(false);

    const observe_mtp = st.cfg.use_mtp and st.engine.hasMtp();
    const use_mtp = observe_mtp and !params.s_cfg.hasPenalties();

    const t_req0 = nowNs();
    const evicts0 = st.prefix_cache.evictions;
    const cache_res = resolvePrefixCache(st, fd, allocator, prompt_ids, rendered.sys_end, observe_mtp, params.session_tag) orelse return;
    const reported_cached_tokens = cache_res.cached_tokens;
    const ane_chunks0 = st.engine.aneChunksExecuted();

    const pf = runPrefillWithCheckpoints(st, fd, allocator, prompt_ids, rendered.sys_end, rendered.sys_msg_end, observe_mtp, params.session_tag, cache_res) orelse return;
    const prefill_ns = nowNs() - t_req0;

    var seen_counts: std.AutoHashMapUnmanaged(u32, u32) = .{};
    defer seen_counts.deinit(allocator);
    if (params.s_cfg.hasPenalties()) {
        for (prompt_ids) |tid| {
            const gop = seen_counts.getOrPut(allocator, tid) catch {
                sendJsonError(fd, allocator, "500 Internal Server Error", "Out of memory building sampling penalties", cors);
                return;
            };
            gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        }
    }

    const first_tok: u32 = if (params.s_cfg.isGreedy())
        pf.first_res.next_tok
    else blk: {
        const d0 = st.engine.buildDistForSlot(0, params.s_cfg, if (params.s_cfg.hasPenalties()) &seen_counts else null) catch {
            if (st.engine.isDeviceFaulted()) {
                handlePreStreamFault(st, fd, allocator, "GPU fault during sampling");
            } else {
                sendJsonError(fd, allocator, "500 Internal Server Error", "Sampling failed", cors);
            }
            return;
        };
        break :blk d0.sample(&rng);
    };

    if (g_stop_requested.load(.acquire)) {
        sendJsonError(fd, allocator, "503 Service Unavailable", "Server shutting down", cors);
        return;
    }
    if (params.stream) {
        sendStreamHeaders(fd, if (is_ollama) "application/x-ndjson" else "text/event-stream", cors) catch return;
    }

    var all_tokens: std.ArrayList(u32) = .empty;
    defer all_tokens.deinit(allocator);
    all_tokens.appendSlice(allocator, prompt_ids) catch {};

    var parser: UnifiedStreamParser = if (st.engine.isMistral5())
        .{ .mistral5 = m5_tpl.Mistral5StreamParser.init(allocator, st.tok) }
    else
        .{ .qwen4 = chat_mod.Qwen4StreamParser.init(allocator, st.tok, params.tools_val, rendered.starts_in_reasoning) };
    defer parser.deinit();
    const think_end_tok: u32 = if (st.engine.isMistral5()) tok_mod.TEKKEN_THINK_END else tok_mod.TOK_THINK_END;

    const avail_ctx_tokens: u32 = if (prompt_ids.len < st.engine.maxCtx())
        @intCast(st.engine.maxCtx() - prompt_ids.len)
    else
        0;
    const think_cap = params.req_thinking_budget orelse defaultThinkingBudget(st.engine.family(), params.reasoning_effort, params.enable_thinking);
    var think_budget = ThinkingBudget.init(rendered.starts_in_reasoning, rendered.effective_effort, @min(params.max_tokens, avail_ctx_tokens), think_cap);
    think_budget.think_end_tok = think_end_tok;
    think_budget.think_start_tok = if (st.engine.isMistral5()) tok_mod.TEKKEN_THINK else tok_mod.TOK_THINK;

    var em = TokenEmitter{
        .allocator = allocator,
        .fd = fd,
        .stream = params.stream,
        .mode = mode,
        .cmpl_id = cmpl_id,
        .created = created,
        .model_name = params.model_name,
        .tok = st.tok,
        .parser = &parser,
        .think_budget = &think_budget,
        .all_tokens = &all_tokens,
        .seen_counts = &seen_counts,
        .stops = params.stop_strs.items,
    };
    defer em.deinit();

    const t_gen0 = nowNs();
    if (params.max_tokens > 0) {
        _ = em.emit(first_tok, params.s_cfg.hasPenalties());
    }
    const dec = runDecodeLoop(st, fd, &params, first_tok, use_mtp, think_end_tok, &em, &rng);
    const t_done = nowNs();
    const gen_ns = t_done - t_gen0;
    const total_ns = t_done - t_req0;

    if (dec.decode_failed) {
        st.prefix_cache.clear();
        if (st.engine.isDeviceFaulted()) {
            st.unhealthy = true;
            if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
        }
        std.debug.print("[req #{d}] {s} FAILED during decode (unhealthy={})\n", .{ st.req_counter, @tagName(mode), st.unhealthy });
        if (!em.client_disconnected) {
            sendStreamOrJsonError(fd, allocator, params.stream, is_ollama, if (st.unhealthy) "503 Service Unavailable" else "500 Internal Server Error", "Inference failed during decode", cors);
        }
        return;
    }
    if (em.client_disconnected) return;

    if (isShutdownInterrupted(em.stop_hit, em.completion_tokens, params.max_tokens, st.engine.curPos(), st.engine.maxCtx(), g_stop_requested.load(.acquire))) {
        std.debug.print("[req #{d}] {s} INTERRUPTED by server shutdown (prompt={d}, gen={d}tok)\n", .{ st.req_counter, @tagName(mode), prompt_ids.len, em.completion_tokens });
        sendStreamOrJsonError(fd, allocator, params.stream, is_ollama, "503 Service Unavailable", "Server shutting down", cors);
        return;
    }

    if (params.stream and em.streamed_content_len < em.full_content.items.len) {
        if (!em.sendContentChunk(em.full_content.items[em.streamed_content_len..])) return;
        em.streamed_content_len = em.full_content.items.len;
    }

    if (st.cfg.enable_prefix_cache and st.engine.selfContainedSnapshots() and !pf.is_nothink_tail) {
        const cur_p: usize = st.engine.curPos();
        if ((cur_p -| prompt_ids.len) >= 16 and cur_p <= all_tokens.items.len) {
            if (st.engine.capturePrefixSnapshot(st.allocator, all_tokens.items[0..cur_p], observe_mtp)) |snap_val| {
                var snap = snap_val;
                if (snap.matchesMtpReq(observe_mtp)) {
                    st.prefix_cache.saveTurnEnd(snap, params.session_tag);
                } else {
                    snap.deinit(st.allocator);
                }
            } else |_| {}
        }
    }

    const dec_tps = if (gen_ns > 0 and em.completion_tokens > 1)
        @as(f64, @floatFromInt(em.completion_tokens - 1)) * 1e9 / @as(f64, @floatFromInt(gen_ns))
    else
        0.0;
    st.last_tok_s = dec_tps;
    st.last_prompt_tokens = prompt_ids.len;
    st.last_cached_tokens = reported_cached_tokens;

    var tc_note_buf: [32]u8 = undefined;
    const tc_note: []const u8 = if (think_budget.forced_closed)
        (std.fmt.bufPrint(&tc_note_buf, " think_cap={d}", .{think_budget.reasoning_tokens}) catch "")
    else
        "";
    const req_ane_chunks = st.engine.aneChunksExecuted() -| ane_chunks0;
    var ane_note_buf: [64]u8 = undefined;
    const ane_note: []const u8 = blk_note: {
        if (req_ane_chunks > 0 and dec.mtp_verify_steps > 0) {
            const pct = (dec.mtp_accepted_drafts * 100 + dec.mtp_verify_steps / 2) / dec.mtp_verify_steps;
            break :blk_note std.fmt.bufPrint(&ane_note_buf, " ane_chunks={d} mtp_acc={d}%", .{ req_ane_chunks, pct }) catch "";
        } else if (req_ane_chunks > 0) {
            break :blk_note std.fmt.bufPrint(&ane_note_buf, " ane_chunks={d}", .{req_ane_chunks}) catch "";
        } else if (dec.mtp_verify_steps > 0) {
            const pct = (dec.mtp_accepted_drafts * 100 + dec.mtp_verify_steps / 2) / dec.mtp_verify_steps;
            break :blk_note std.fmt.bufPrint(&ane_note_buf, " mtp_acc={d}%", .{pct}) catch "";
        } else break :blk_note "";
    };
    const req_evicts = st.prefix_cache.evictions -| evicts0;
    var ev_note_buf: [64]u8 = undefined;
    const ev_note: []const u8 = if (req_evicts > 0)
        (std.fmt.bufPrint(&ev_note_buf, " cache_evicts={d} (cache={d}/{d}MiB)", .{
            req_evicts,
            st.prefix_cache.totalBytes() / (1024 * 1024),
            st.prefix_cache.max_cache_bytes / (1024 * 1024),
        }) catch "")
    else
        "";
    if (cache_res.arch_restore.backend != .none) {
        std.debug.print("[req #{d}] {s} prompt={d} (cached={d}, arch={s} {d:.1}ms) prefill={d:.1}ms gen={d}tok ({d:.1} tok/s) finish={s}{s}{s}{s}\n", .{
            st.req_counter,                           @tagName(mode),                                                   prompt_ids.len,                            reported_cached_tokens,
            @tagName(cache_res.arch_restore.backend), @as(f64, @floatFromInt(cache_res.arch_restore.elapsed_ns)) / 1e6, @as(f64, @floatFromInt(prefill_ns)) / 1e6, em.completion_tokens,
            dec_tps,                                  em.finish_reason,                                                 tc_note,                                   ane_note,
            ev_note,
        });
    } else {
        std.debug.print("[req #{d}] {s} prompt={d} (cached={d}) prefill={d:.1}ms gen={d}tok ({d:.1} tok/s) finish={s}{s}{s}{s}\n", .{
            st.req_counter,                            @tagName(mode),       prompt_ids.len, reported_cached_tokens,
            @as(f64, @floatFromInt(prefill_ns)) / 1e6, em.completion_tokens, dec_tps,        em.finish_reason,
            tc_note,                                   ane_note,             ev_note,
        });
    }

    const content_slice = if (params.want_json_format and !params.stream) cleanJsonContent(em.full_content.items) else em.full_content.items;
    response.sendFinalCompletionResponse(allocator, fd, .{
        .mode = mode,
        .stream = params.stream,
        .cmpl_id = cmpl_id,
        .created = created,
        .model_name = params.model_name,
        .content = content_slice,
        .reasoning = em.full_reasoning.items,
        .tool_calls = em.full_tcs.items,
        .finish_reason = em.finish_reason,
        .prompt_tokens = prompt_ids.len,
        .completion_tokens = em.completion_tokens,
        .cached_tokens = reported_cached_tokens,
        .prefill_ns = prefill_ns,
        .gen_ns = gen_ns,
        .total_ns = total_ns,
        .cors_origin = cors,
    });
}
