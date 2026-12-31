//! Lightweight Zero-Libc CLI Argument Cursor & Timing Helpers.
//!
//! Shared across `server.zig`, `qwen4_cli.zig`, `mistral5_cli.zig`, `amd/*.zig`,
//! and `moe_q4_simd.zig`.

const std = @import("std");
const linux = std.os.linux;
const hal = @import("hal/nv/device.zig");
const tokenizer = @import("tokenizer.zig");
const chat_template = @import("chat_template.zig");

/// Monotonic wall-clock timestamp in nanoseconds (zero libc).
pub fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Cursor over `[]const [:0]const u8` CLI arguments with strict value extraction.
pub const ArgCursor = struct {
    args: []const [:0]const u8,
    idx: usize = 0,

    pub fn next(self: *ArgCursor) ?[]const u8 {
        if (self.idx >= self.args.len) return null;
        const a = self.args[self.idx];
        self.idx += 1;
        return a;
    }

    pub fn requireStr(self: *ArgCursor) ![]const u8 {
        if (self.idx >= self.args.len) return error.MissingFlagValue;
        const v = self.args[self.idx];
        self.idx += 1;
        return v;
    }

    pub fn requireInt(self: *ArgCursor, comptime T: type) !T {
        const s = try self.requireStr();
        return try std.fmt.parseInt(T, s, 10);
    }

    pub fn requireFloat(self: *ArgCursor, comptime T: type) !T {
        const s = try self.requireStr();
        return try std.fmt.parseFloat(T, s);
    }
};

/// Render a single-turn user message through Qwen4's exact chat template.
pub fn buildQwen4UserPromptIds(
    allocator: std.mem.Allocator,
    tk: *const tokenizer.Tokenizer,
    user_msg: []const u8,
    no_think: bool,
) ![]u32 {
    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(allocator);
    try json_buf.appendSlice(allocator, "[{\"role\":\"user\",\"content\":");
    try chat_template.appendJsonString(&json_buf, allocator, user_msg);
    try json_buf.appendSlice(allocator, "}]");

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_buf.items, .{});
    defer parsed.deinit();

    const rendered = try chat_template.renderChatPrompt(
        allocator,
        tk,
        parsed.value,
        null,
        !no_think,
        if (no_think) "none" else null,
        false,
        true,
    );
    return rendered.ids;
}

/// Parse a comma-separated list of token IDs, validating each against `vocab_size`.
pub fn parseCsvIds(allocator: std.mem.Allocator, csv: []const u8, vocab_size: u32) ![]u32 {
    var out: std.ArrayListUnmanaged(u32) = .empty;
    errdefer out.deinit(allocator);
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |tok_s| {
        const trimmed = std.mem.trim(u8, tok_s, " \t\r\n");
        if (trimmed.len == 0) continue;
        const id = try std.fmt.parseInt(u32, trimmed, 10);
        if (id >= vocab_size) return error.InvalidTokenId;
        try out.append(allocator, id);
    }
    if (out.items.len == 0) return error.EmptyPrompt;
    return out.toOwnedSlice(allocator);
}

/// Decode and print generated token IDs up to EOS/IM_END with an optional prefix.
pub fn printDecodedTokens(
    allocator: std.mem.Allocator,
    tk: *const tokenizer.Tokenizer,
    toks: []const u32,
    eos_id: u32,
    im_end_id: u32,
    prefix: []const u8,
) void {
    var dec: tokenizer.StreamDecoder = .{};
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    for (toks) |t| {
        if (t == eos_id or t == im_end_id) break;
        dec.pushBytes(tk.tokenBytes(t), &out, allocator) catch continue;
    }
    std.debug.print("{s}{s}\n", .{ prefix, out.items });
}

/// Optional Qwen4 tokenizer + rendered/CSV prompt IDs bundle for CLI commands.
pub const Qwen4PromptBundle = struct {
    tk: tokenizer.Tokenizer = undefined,
    tok_loaded: bool = false,
    prompt_ids: []u32,

    pub fn load(
        allocator: std.mem.Allocator,
        model_dir: []const u8,
        ids_csv: ?[]const u8,
        prompt_text: ?[]const u8,
        default_prompt: []const u8,
        no_think: bool,
        vocab_size: u32,
    ) !Qwen4PromptBundle {
        var self = Qwen4PromptBundle{ .prompt_ids = &.{} };
        if (tokenizer.Tokenizer.initFromDir(allocator, model_dir)) |loaded_tk| {
            self.tk = loaded_tk;
            self.tok_loaded = true;
        } else |err| {
            if (prompt_text != null or ids_csv == null) return err;
        }
        errdefer if (self.tok_loaded) self.tk.deinit();

        self.prompt_ids = if (ids_csv) |csv|
            try parseCsvIds(allocator, csv, vocab_size)
        else
            try buildQwen4UserPromptIds(allocator, &self.tk, prompt_text orelse default_prompt, no_think);
        return self;
    }

    pub fn deinit(self: *Qwen4PromptBundle, allocator: std.mem.Allocator) void {
        allocator.free(self.prompt_ids);
        if (self.tok_loaded) self.tk.deinit();
    }
};

/// Bare-metal NVIDIA CLI device setup + VRAM accounting teardown helper.
pub const NvCliSession = struct {
    dev: hal.Device = .{},
    boosted: bool = false,
    free_before: u64 = 0,

    pub fn initInPlace(self: *NvCliSession, gpu_sel: ?[]const u8, ring_size: u32) !void {
        self.* = .{};
        try self.dev.initNvidiaInPlace(gpu_sel);
        errdefer self.dev.deinit();
        try self.dev.initComputeEngine(ring_size);
        self.boosted = self.dev.enablePerfBoost();
        self.free_before = try self.dev.queryFreeVram();
    }

    pub fn deinit(self: *NvCliSession) void {
        self.dev.deinit();
    }

    pub fn finishChecked(self: *NvCliSession, max_leak_mb: ?i64) !void {
        const free_after = try self.dev.queryFreeVram();
        const leak_mb: i64 = @divTrunc(@as(i64, @intCast(self.free_before)) - @as(i64, @intCast(free_after)), 1024 * 1024);
        if (max_leak_mb) |lim| {
            try self.dev.deinitChecked();
            const active = self.dev.nv.mem.active_allocations;
            std.debug.print("VRAM check: before={d} MiB after={d} MiB delta={d} MiB active_allocs={d}\n", .{
                self.free_before / (1024 * 1024),
                free_after / (1024 * 1024),
                leak_mb,
                active,
            });
            if (active != 0 or leak_mb > lim) return error.VramLeakDetected;
        } else {
            std.debug.print("  VRAM free before={d} MiB, after={d} MiB, active_allocs={d}\n", .{
                self.free_before / (1024 * 1024),
                free_after / (1024 * 1024),
                self.dev.nv.mem.active_allocations,
            });
            try self.dev.deinitChecked();
        }
    }
};

/// Detailed timing & acceptance statistics from a greedy Qwen4 MTP generation pass.
pub const Qwen4MtpStats = struct {
    toks: []u32,
    prefill_ms: f64,
    decode_ms: f64,
    decode_toks: usize,
    rounds: u32,
    accepted: u32,
    init_draft_ns: u64,
    verify_first_ns: u64,
    verify_warm_ns: u64,
    verify_warm_cnt: u32,
    verify_ms: f64,
    rollback_ms: f64,
    rollback_cnt: u32,
    dispatches: u32,
};

/// Shared greedy Qwen4 MTP generation loop across NVIDIA (`Qwen4Nv`) and AMD (`Qwen4Amd`).
pub fn runQwen4MtpLoop(
    allocator: std.mem.Allocator,
    model: anytype,
    prompt_ids: []const u32,
    max_tokens: u32,
    eos_id: u32,
    im_end_id: u32,
    reset_cache: bool,
    trace_imm: bool,
    stop_on_eos: bool,
) !Qwen4MtpStats {
    const M = @typeInfo(@TypeOf(model)).pointer.child;
    if (reset_cache) try model.resetCache();

    if (prompt_ids.len == 0) return error.EmptyPrompt;
    if (prompt_ids.len > model.max_ctx) return error.ContextFull;
    const rem_ctx: usize = @as(usize, model.max_ctx) - prompt_ids.len;
    const bounded_max: usize = @min(@as(usize, max_tokens), rem_ctx + 1);

    var gen_toks: std.ArrayListUnmanaged(u32) = .empty;
    errdefer gen_toks.deinit(allocator);
    try gen_toks.ensureTotalCapacity(allocator, bounded_max);

    const t_pre0 = nowNs();
    const first = try model.prefillForMtp(prompt_ids);
    const prefill_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;

    var anchor = first.next_tok;
    if (bounded_max > 0) gen_toks.appendAssumeCapacity(anchor);

    var rounds: u32 = 0;
    var accepted: u32 = 0;
    var init_draft_ns: u64 = 0;
    var verify_first_ns: u64 = 0;
    var verify_warm_ns: u64 = 0;
    var verify_warm_cnt: u32 = 0;
    var verify_ns: u64 = 0;
    var rollback_ns: u64 = 0;
    var rollback_cnt: u32 = 0;
    var dispatches = first.dispatches;

    const isStop = struct {
        fn check(t: u32, stop: bool, eos: u32, im_end: u32) bool {
            return stop and (t == eos or t == im_end);
        }
    }.check;

    const has_tracked_s1 = @hasDecl(M, "stepOneTrackedMtp");
    const t_dec0 = nowNs();
    if (gen_toks.items.len < bounded_max and !isStop(anchor, stop_on_eos, eos_id, im_end_id)) {
        var cur_draft: u32 = 0;
        var have_draft = false;
        if (!(has_tracked_s1 and model.pos + 1 < model.max_ctx and M.splitBucket(model.pos) != M.splitBucket(model.pos + 1))) {
            const td0 = nowNs();
            cur_draft = model.mtpDraftInitial(anchor) catch |e| {
                std.debug.print("  [MTP FAIL] mtpDraftInitial failed: {s}\n", .{@errorName(e)});
                return e;
            };
            init_draft_ns = nowNs() - td0;
            rollback_ns += init_draft_ns;
            have_draft = true;
        }

        while (gen_toks.items.len < bounded_max) {
            if (isStop(anchor, stop_on_eos, eos_id, im_end_id)) break;
            const at_ctx_tail = (model.pos + 2 > model.max_ctx or model.mtp_pos + 2 > model.max_ctx);
            const at_split_edge = !at_ctx_tail and has_tracked_s1 and (M.splitBucket(model.pos) != M.splitBucket(model.pos + 1));
            if (at_ctx_tail or at_split_edge) {
                if (model.pos >= model.max_ctx) break;
                const r = if (has_tracked_s1)
                    try model.stepOneTrackedMtp(anchor)
                else if (@hasDecl(M, "stepVerifyAndDraftMode"))
                    try model.stepOne(anchor, .flat)
                else
                    try model.stepOne(anchor);
                anchor = r.next_tok;
                gen_toks.appendAssumeCapacity(anchor);
                if (at_ctx_tail) break;
                have_draft = false;
                continue;
            }
            if (!have_draft) {
                const td0 = nowNs();
                cur_draft = model.mtpDraftInitial(anchor) catch |e| {
                    std.debug.print("  [MTP FAIL] mtpDraftInitial after edge S=1 failed: {s}\n", .{@errorName(e)});
                    return e;
                };
                rollback_ns += nowNs() - td0;
                have_draft = true;
            }

            const pos0 = model.pos;
            const tv0 = nowNs();
            const vr = (if (@hasDecl(M, "stepVerifyAndDraftMode"))
                model.stepVerifyAndDraftMode(anchor, cur_draft, trace_imm)
            else
                model.stepVerifyAndDraft(anchor, cur_draft)) catch |e| {
                std.debug.print("  [MTP FAIL] stepVerifyAndDraft(pos0={d}, anchor={d}, draft={d}) failed: {s}\n", .{ pos0, anchor, cur_draft, @errorName(e) });
                return e;
            };
            const tv_dt = nowNs() - tv0;
            verify_ns += tv_dt;
            if (rounds == 0) {
                verify_first_ns = tv_dt;
            } else {
                verify_warm_ns += tv_dt;
                verify_warm_cnt += 1;
            }
            dispatches = vr.dispatches;
            rounds += 1;

            if (vr.tok0 == cur_draft) {
                accepted += 1;
                model.commitFastAccept(pos0);
                gen_toks.appendAssumeCapacity(cur_draft);
                if (isStop(cur_draft, stop_on_eos, eos_id, im_end_id)) break;
                if (gen_toks.items.len < bounded_max) {
                    gen_toks.appendAssumeCapacity(vr.tok1);
                }
                anchor = vr.tok1;
                cur_draft = vr.spec_next_draft;
            } else {
                const bonus = vr.tok0;
                gen_toks.appendAssumeCapacity(bonus);
                anchor = bonus;
                const need_more = (gen_toks.items.len < bounded_max) and !isStop(bonus, stop_on_eos, eos_id, im_end_id);
                const tr0 = nowNs();
                cur_draft = try model.mtpRollbackAndDraft(pos0, bonus, need_more);
                rollback_ns += nowNs() - tr0;
                rollback_cnt += 1;
            }
        }
    }
    const decode_ms = @as(f64, @floatFromInt(nowNs() - t_dec0)) / 1e6;
    const decode_toks = if (gen_toks.items.len > 1) gen_toks.items.len - 1 else 0;

    return .{
        .toks = try gen_toks.toOwnedSlice(allocator),
        .prefill_ms = prefill_ms,
        .decode_ms = decode_ms,
        .decode_toks = decode_toks,
        .rounds = rounds,
        .accepted = accepted,
        .init_draft_ns = init_draft_ns,
        .verify_first_ns = verify_first_ns,
        .verify_warm_ns = verify_warm_ns,
        .verify_warm_cnt = verify_warm_cnt,
        .verify_ms = @as(f64, @floatFromInt(verify_ns)) / 1e6,
        .rollback_ms = @as(f64, @floatFromInt(rollback_ns)) / 1e6,
        .rollback_cnt = rollback_cnt,
        .dispatches = dispatches,
    };
}

test "parseCsvIds trims spaces and bounds-checks vocab" {
    const ids = try parseCsvIds(std.testing.allocator, " 12, 34 ,56 ", 100);
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 12, 34, 56 }, ids);
    try std.testing.expectError(error.InvalidTokenId, parseCsvIds(std.testing.allocator, "100", 100));
    try std.testing.expectError(error.EmptyPrompt, parseCsvIds(std.testing.allocator, " , ", 100));
}

test "ArgCursor parses string/int/float flags and rejects missing values" {
    const argv = [_][:0]const u8{ "--host", "127.0.0.1", "--port", "8098", "--temp", "0.7", "--dangling" };
    var cur = ArgCursor{ .args = &argv };
    try std.testing.expectEqualStrings("--host", cur.next().?);
    try std.testing.expectEqualStrings("127.0.0.1", try cur.requireStr());
    try std.testing.expectEqualStrings("--port", cur.next().?);
    try std.testing.expectEqual(@as(u16, 8098), try cur.requireInt(u16));
    try std.testing.expectEqualStrings("--temp", cur.next().?);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), try cur.requireFloat(f32), 1e-6);
    try std.testing.expectEqualStrings("--dangling", cur.next().?);
    try std.testing.expectError(error.MissingFlagValue, cur.requireStr());
}
