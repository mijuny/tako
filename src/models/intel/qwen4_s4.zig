//! Intel Xe3 Qwen4-35B-A3B S=4 Prompt-Lookup + Reflex speculative verification & commit engine.
//!
//! Extracted from `src/models/qwen4_xe.zig` to keep the top-level model façade slim and modular.

const std = @import("std");
const replay = @import("../../hal/intel/replay.zig");
const q4_glsl = @import("../../kernels/glsl/qwen4_abi.zig");
const capabilities = @import("../../hal/capabilities.zig");
const q4_sw = @import("../paged_kv/qwen4_weights.zig");
const q4_layout = @import("qwen4_layout.zig");
const xe_common = @import("xe_common.zig");
const q4_mod = @import("../qwen4_xe.zig");

const Qwen4Xe = q4_mod.Qwen4Xe;
const S4NextAction = q4_mod.S4NextAction;
const VerifyS4Result = q4_mod.VerifyS4Result;
const MtpWeights = q4_sw.MtpWeights;
const HC_DIM = q4_sw.HC_DIM;
const GDN_NV = q4_sw.GDN_NV;
const GDN_DV = q4_sw.GDN_DV;
const GDN_CONV_DIM = q4_sw.GDN_CONV_DIM;
const VOCAB = q4_sw.VOCAB;
const RMS_EPS = q4_sw.RMS_EPS;
const splitBucket = q4_layout.splitBucket;
const clflushRange = xe_common.clflushRange;

const STEP_TIMEOUT_NS: u64 = 7 * std.time.ns_per_s;
/// Minimum free UMA budget kept before running S=4 verification when a commit graph for
/// `(bank, bk)` is not yet cached (one S=4 commit graph uses ~40 KiB of push + batch BOs).
pub const S4_COMMIT_HEADROOM_BYTES: u64 = 256 * 1024;
/// Conservative UMA footprint estimate for an uncached S=4 verify plan so tight budgets
/// (~600 KiB free) decline S=4 before allocating plans that would crowd out S=2 fallback.
pub const S4_VERIFY_FULL_EST_BYTES: u64 = 256 * 1024;
pub const S4_VERIFY_HYBRID_BASE_BYTES: u64 = 160 * 1024;
pub const S4_VERIFY_HYBRID_PER_COLD_BYTES: u64 = 16 * 1024;

/// Only recoverable allocation / UMA-budget failures while the device is healthy may fall
/// back to S=2 via `S4UmaUnavailable`; driver/ioctl/validation/quarantine errors propagate.
pub fn isRecoverableUmaOom(dev_quarantined: bool, err: anyerror) bool {
    if (dev_quarantined) return false;
    return err == error.UmaBudgetExceeded or err == error.VaSpaceExhausted or err == error.OutOfMemory;
}

/// Permanently disable S=4 lookup and release all idle cached S=4 verify/commit plans
/// so their UMA budget is immediately reclaimed for the S=2 fallback path.
pub fn disableS4AndRelease(self: *Qwen4Xe) void {
    self.s4_uma_disabled = true;
    if (self.dev.quarantined) return;
    for (0..2) |bank| {
        for (0..q4_layout.SPLIT_BUCKETS) |bk| {
            if (self.s4_graphs[bank][bk]) |*g| {
                g.deinit(self.dev);
                self.s4_graphs[bank][bk] = null;
            }
            if (self.s4_hybrid[bank][bk]) |*hp| {
                hp.deinit(self.dev, self.allocator);
                self.s4_hybrid[bank][bk] = null;
            }
        }
        for (0..4) |ki| {
            if (self.s4_commit_finish_graphs[bank][ki]) |*g| {
                g.deinit(self.dev);
                self.s4_commit_finish_graphs[bank][ki] = null;
            }
            if (self.s4_commit_observe_graphs[bank][ki]) |*g| {
                g.deinit(self.dev);
                self.s4_commit_observe_graphs[bank][ki] = null;
            }
            for (0..q4_layout.SPLIT_BUCKETS) |bk| {
                if (self.s4_commit_draft1_graphs[bank][ki][bk]) |*g| {
                    g.deinit(self.dev);
                    self.s4_commit_draft1_graphs[bank][ki][bk] = null;
                }
            }
        }
    }
}

fn mapS4BuildError(self: *Qwen4Xe, err: anyerror) anyerror {
    if (isRecoverableUmaOom(self.dev.quarantined, err)) {
        disableS4AndRelease(self);
        return error.S4UmaUnavailable;
    }
    return err;
}

fn allCommitGraphsCached(self: *const Qwen4Xe, bank: u1, bk: usize) bool {
    for (0..4) |ki| {
        if (self.s4_commit_finish_graphs[bank][ki] == null or
            self.s4_commit_observe_graphs[bank][ki] == null or
            self.s4_commit_draft1_graphs[bank][ki][bk] == null)
        {
            return false;
        }
    }
    return true;
}

fn hasCommitGraphHeadroom(self: *const Qwen4Xe, bank: u1, bk: usize) bool {
    if (allCommitGraphsCached(self, bank, bk)) return true;
    return self.dev.allocated_bytes + S4_COMMIT_HEADROOM_BYTES <= self.dev.uma_budget_bytes;
}

fn hasVerifyAndCommitHeadroom(self: *const Qwen4Xe, bank: u1, bk: usize) bool {
    const verify_cached = if (self.wstore.isFullUma())
        (self.s4_graphs[bank][bk] != null)
    else
        (self.s4_hybrid[bank][bk] != null);
    const need_verify: u64 = if (verify_cached) 0 else if (self.wstore.isFullUma())
        S4_VERIFY_FULL_EST_BYTES
    else
        S4_VERIFY_HYBRID_BASE_BYTES + @as(u64, q4_sw.NUM_LAYERS - self.wstore.num_hot_layers) * S4_VERIFY_HYBRID_PER_COLD_BYTES;
    const need_commit: u64 = if (allCommitGraphsCached(self, bank, bk)) 0 else S4_COMMIT_HEADROOM_BYTES;
    const need = need_verify + need_commit;
    if (need == 0) return true;
    return self.dev.allocated_bytes + need <= self.dev.uma_budget_bytes;
}

/// Record the S=4 commit graph (offline-testable): preserves `mtp_prev_tail`, rolls back
/// PLE/GDN state when `accepted_k < 4`, and advances MTP according to `next_action`.
pub fn recordS4CommitGraph(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    mtp: MtpWeights,
    bank: u1,
    accepted_k: u32,
    next_action: S4NextAction,
    bk_sdpa: usize,
) !void {
    const obs_cnt: u32 = accepted_k - 1;
    // 1. Preserve main-model tail hidden state (`hyper[pos0 + accepted_k - 1]`) BEFORE MTP reuses scratch!
    try g.add(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, q4_glsl.MtpPrepArgs{
        .a_addr = self.dAddr(self.sl.mtp_hidden_in) + @as(u64, obs_cnt) * HC_DIM * 2,
        .c_addr = self.dAddr(self.sl.mtp_prev_tail),
        .dim = HC_DIM,
        .eps = 0.0,
        .mode = 2,
    }, .none);

    // 2. Roll back PLE + 30 GDN layers ONLY on partial acceptance (`accepted_k in 1..3`).
    //    When `accepted_k == 4`, `alt_bank` & conv states ALREADY hold exact post-4-token state!
    if (accepted_k < 4) {
        try g.add(self.kernels.mtp_prep, .{ (9 * HC_DIM) / 256, 1, 1 }, q4_glsl.MtpPrepArgs{
            .a_addr = self.dAddr(self.sl.ple_conv_hist) + @as(u64, accepted_k) * HC_DIM * 2,
            .c_addr = self.dAddr(self.sl.ple_conv_state),
            .dim = 9 * HC_DIM,
            .eps = 0.0,
            .mode = 2,
        }, .none);
        for (self.layers) |lw| {
            if (lw.is_full_attn) continue;
            const gc = self.gdn_caches[lw.gdn_slot];
            try g.add(self.kernels.mtp_prep, .{ (3 * GDN_CONV_DIM) / 256, 1, 1 }, q4_glsl.MtpPrepArgs{
                .a_addr = self.gdnAddr(gc.hist_off) + @as(u64, accepted_k) * GDN_CONV_DIM * 2,
                .c_addr = self.gdnAddr(gc.conv_off),
                .dim = 3 * GDN_CONV_DIM,
                .eps = 0.0,
                .mode = 2,
            }, .none);
            const cur_st = self.gdnStateAddr(gc, bank);
            try g.add(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, q4_glsl.GdnDeltaArgs{
                .qkv_addr = self.gdnAddr(gc.spec_qkv_off),
                .a_addr = self.gdnAddr(gc.spec_a_off),
                .b_addr = self.gdnAddr(gc.spec_b_off),
                .A_log_addr = lw.gdn_A_log,
                .dt_bias_addr = lw.gdn_dt_bias,
                .state_addr = cur_st,
                .state_out_addr = cur_st,
                .y_addr = 0,
                .S = accepted_k,
                .flags = 2,
                .eps = RMS_EPS,
            }, .none);
        }
    }

    // 3. Advance MTP KV cache / draft according to `next_action`.
    const pos_qk_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
    const pos_sdpa_addr = self.ioAddr(self.io_layout.step_ctrl) + 224;
    switch (next_action) {
        .finish => {
            if (obs_cnt > 0) {
                try self.recordMtpStep(g, mtp, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.mtp_hidden_in), obs_cnt, 0, 0, 0, false, pos_qk_addr, 0);
            }
        },
        .observe => {
            try self.recordMtpStep(g, mtp, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.mtp_hidden_in), accepted_k, 0, 0, 0, false, pos_qk_addr, 0);
        },
        .draft1 => {
            try self.recordMtpStep(g, mtp, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.mtp_hidden_in), accepted_k, 0, bk_sdpa, self.ioAddr(self.io_layout.mtp_draft_toks), true, pos_qk_addr, pos_sdpa_addr);
        },
    }
}

pub fn ensureS4CommitGraph(
    self: *Qwen4Xe,
    mtp: MtpWeights,
    bank: u1,
    accepted_k: u32,
    next_action: S4NextAction,
    bk_sdpa: usize,
) !*replay.XeReplayGraph {
    const ki: usize = @intCast(accepted_k - 1);
    const slot: *?replay.XeReplayGraph = switch (next_action) {
        .finish => &self.s4_commit_finish_graphs[bank][ki],
        .observe => &self.s4_commit_observe_graphs[bank][ki],
        .draft1 => &self.s4_commit_draft1_graphs[bank][ki][bk_sdpa],
    };
    if (slot.* == null) {
        var g = replay.XeReplayGraph.init(self.allocator);
        errdefer g.deinit(self.dev);
        try recordS4CommitGraph(self, &g, mtp, bank, accepted_k, next_action, bk_sdpa);
        try g.compile(self.dev);
        slot.* = g;
    }
    return &slot.*.?;
}

/// Rewind State P (`!mtp_ready, mtp_pos == pos`) back to State R (`mtp_ready, mtp_pos == pos - 1`)
/// so turn-end snapshots always capture MTP state and fresh anchors can be re-observed.
pub fn rewindToTail(self: *Qwen4Xe) void {
    if (self.mtp_pending_mode == .none and !self.mtp_ready and self.pos > 0 and self.mtp_pos == self.pos) {
        self.mtp_pos -= 1;
        self.live_mtp_blocks.truncateTo(self.mtp_pos);
        self.mtp_ready = true;
        self.mtp_redraft_ready = false;
        self.mtp_expect_tok = null;
    }
}

/// Ensure State P is primed with `anchor` before calling `stepVerifyS4`.
pub fn ensurePrimedForS4(self: *Qwen4Xe, anchor: u32) !void {
    if (self.dev.quarantined) return error.DeviceQuarantined;
    if (self.poisoned) return error.ModelPoisoned;
    const mtp = self.mtp orelse return error.MtpNotLoaded;
    if (self.mtp_pending_mode != .none) return error.MtpVerifyPending;
    if (anchor >= VOCAB) return error.InvalidTokenId;
    if (!self.mtp_ready and self.mtp_pos == self.pos) {
        if (self.mtp_expect_tok == anchor) return;
        rewindToTail(self);
    }
    if (!self.mtp_ready or self.pos == 0 or self.mtp_pos + 1 != self.pos) return error.MtpStateDesync;
    if (self.mtp_pos >= self.max_ctx) return error.ContextFull;
    errdefer self.poisoned = true;
    self.stageMtpSingle(anchor, self.mtp_pos);
    self.live_mtp_blocks.truncateTo(self.mtp_pos);
    const g = try self.ensureMtpPrimeGraph(mtp);
    try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
    self.mtp_pos += 1;
    self.mtp_ready = false;
    self.mtp_redraft_ready = false;
    self.mtp_expect_tok = anchor;
    self.valid_logit_slots = 0;
}

/// Execute S=4 Prompt-Lookup + Reflex speculative verification (`[anchor, d0, d1, d2]`).
/// Leaves `gdn_state_buf_idx` (`bank`) untouched so `commitS4` can either fast-flip (`k=4`)
/// or replay `k in 1..3` steps from `spec_qkv/a/b` + `hist_off` with zero full-layer recompute!
pub fn stepVerifyS4(self: *Qwen4Xe, anchor: u32, drafts: [3]u32) !VerifyS4Result {
    if (self.dev.quarantined) return error.DeviceQuarantined;
    if (self.poisoned) return error.ModelPoisoned;
    if (self.mtp == null) return error.MtpNotLoaded;
    if (self.s4_uma_disabled) return error.S4UmaUnavailable;
    if (self.mtp_pending_mode != .none) return error.MtpVerifyAlreadyPending;
    if (self.pos == 0 or self.mtp_ready or self.mtp_pos != self.pos) return error.MtpPositionDesync;
    if (self.mtp_expect_tok == null or self.mtp_expect_tok.? != anchor) return error.MtpTokenDesync;
    if (self.pos + 4 > self.max_ctx) return error.ContextFull;
    if (q4_layout.crossesSplitBucket(self.pos, 4)) return error.SplitBucketEdgeUnsupported;
    if (anchor >= VOCAB or drafts[0] >= VOCAB or drafts[1] >= VOCAB or drafts[2] >= VOCAB) return error.InvalidTokenId;

    const bk = splitBucket(self.pos);
    const bank = self.gdn_state_buf_idx;

    // Check combined verify+commit headroom BEFORE building S=4 plans; if insufficient (or if
    // building still leaves too little commit headroom), permanently disable S=4 and release all
    // idle S=4 plans so S=2 fallback keeps the full free UMA budget.
    if (!hasVerifyAndCommitHeadroom(self, bank, bk)) {
        disableS4AndRelease(self);
        return error.S4UmaUnavailable;
    }
    var full_g: ?*replay.XeReplayGraph = null;
    var hyb_p: ?*q4_mod.HybridPlan = null;

    if (self.wstore.isFullUma()) {
        full_g = self.ensureS4Full(bank, bk) catch |err| return mapS4BuildError(self, err);
    } else {
        hyb_p = self.ensureS4Hybrid(bank, bk) catch |err| return mapS4BuildError(self, err);
    }
    if (!hasCommitGraphHeadroom(self, bank, bk)) {
        disableS4AndRelease(self);
        return error.S4UmaUnavailable;
    }

    self.mtp_redraft_ready = false;
    self.logits_valid = false;
    self.valid_logit_slots = 0;
    const toks = [4]u32{ anchor, drafts[0], drafts[1], drafts[2] };
    _ = self.stageInputs(&toks, self.pos, self.mtp_pos);
    self.live_kv_blocks.truncateTo(self.pos);

    errdefer self.poisoned = true;
    var dispatches: u32 = 0;
    if (full_g) |g| {
        try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        dispatches = @intCast(g.numDispatches());
    } else {
        const hp = hyb_p.?;
        _ = try self.executeHybridPlan(hp, 4, STEP_TIMEOUT_NS);
        dispatches = hp.total_dispatches;
    }

    const io_base = self.io_buf.hostSlice().?.ptr;
    clflushRange(io_base + @as(usize, @intCast(self.io_layout.out_tok)), 64);
    clflushRange(io_base + @as(usize, @intCast(self.io_layout.out_val)), 64);
    const out_tok: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))));
    const out_val: [*]const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))));
    var out_t: [4]u32 = undefined;
    var out_v: [4]f32 = undefined;
    for (0..4) |i| {
        if (out_tok[i] >= VOCAB or !std.math.isFinite(out_val[i])) return error.InvalidModelOutput;
        out_t[i] = out_tok[i];
        out_v[i] = out_val[i];
    }

    self.logits_valid = true;
    self.valid_logit_slots = 4;
    self.mtp_verify_pending = true;
    self.mtp_pending_mode = .s4;
    self.mtp_pending_pos0 = self.pos;
    self.mtp_pending_bank = bank;
    self.mtp_pending_drafts = drafts;
    return .{ .toks = out_t, .logits = out_v, .dispatches = dispatches };
}

/// Commit an in-flight `stepVerifyS4` with `accepted_k in 1..4`:
///   - `.finish`  -> ends in State R (`mtp_ready=true`, snapshot-safe)
///   - `.observe` -> observes `obs_toks ++ {bonus_tok}`, ends in State P ready for immediate next S=4
///   - `.draft1`  -> observes `obs_toks` + drafts for `bonus_tok` in one fused MTP step, ends in State P
pub fn commitS4(
    self: *Qwen4Xe,
    pos0: u32,
    accepted_k: u32,
    obs_toks: []const u32,
    bonus_tok: u32,
    next_action: S4NextAction,
) !u32 {
    if (self.dev.quarantined) return error.DeviceQuarantined;
    if (self.poisoned) return error.ModelPoisoned;
    const mtp = self.mtp orelse return error.MtpNotLoaded;
    if (self.mtp_pending_mode != .s4 or pos0 != self.mtp_pending_pos0 or self.gdn_state_buf_idx != self.mtp_pending_bank) {
        self.poisoned = true;
        return error.MtpVerifyNotPending;
    }
    if (accepted_k < 1 or accepted_k > 4) return error.InvalidBatchSize;
    const obs_cnt: u32 = accepted_k - 1;
    if (obs_toks.len != obs_cnt) return error.InvalidBatchSize;
    for (obs_toks, 0..) |t, i| {
        if (t != self.mtp_pending_drafts[i]) {
            self.poisoned = true;
            return error.MtpDraftMismatch;
        }
    }
    if (next_action != .finish and bonus_tok >= VOCAB) return error.InvalidTokenId;
    if (pos0 + accepted_k > self.max_ctx) return error.ContextFull;

    errdefer self.poisoned = true;
    self.mtp_verify_pending = false;
    self.mtp_pending_mode = .none;
    self.mtp_redraft_ready = false;
    self.logits_valid = false;
    self.valid_logit_slots = 0;

    // Stage MTP observation/draft tokens and dynamic positions (`ctrl[48] = pos0`, `ctrl[56] = pos0 + obs_cnt`).
    const io_base = self.io_buf.hostSlice().?.ptr;
    const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
    const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
    for (obs_toks, 0..) |t, i| tok_dst[i] = t;
    if (next_action != .finish) tok_dst[obs_cnt] = bonus_tok;
    ctrl_dst[48] = pos0;
    ctrl_dst[56] = pos0 + obs_cnt;
    capabilities.cpuStoreFence();
    self.live_kv_blocks.truncateTo(pos0 + accepted_k);
    self.live_mtp_blocks.truncateTo(pos0);

    const bk_sdpa = splitBucket(pos0 + obs_cnt);
    const cg = try ensureS4CommitGraph(self, mtp, self.gdn_state_buf_idx, accepted_k, next_action, bk_sdpa);
    try cg.submitAndWait(self.dev, STEP_TIMEOUT_NS);

    if (accepted_k == 4) {
        self.gdn_state_buf_idx ^= 1;
    }
    self.ple_prev_toks = .{ self.ple_tok_hist[accepted_k], self.ple_tok_hist[accepted_k + 1] };
    self.pos = pos0 + accepted_k;

    switch (next_action) {
        .finish => {
            self.mtp_pos = pos0 + obs_cnt;
            self.mtp_ready = true;
            self.mtp_expect_tok = null;
            return 0;
        },
        .observe => {
            self.mtp_pos = pos0 + accepted_k;
            self.mtp_ready = false;
            self.mtp_expect_tok = bonus_tok;
            return 0;
        },
        .draft1 => {
            self.mtp_pos = pos0 + accepted_k;
            self.mtp_ready = false;
            self.mtp_expect_tok = bonus_tok;
            return try self.readMtpDraftTok();
        },
    }
}

test "S=4 UMA fallback only translates recoverable OOM while healthy" {
    try std.testing.expect(isRecoverableUmaOom(false, error.UmaBudgetExceeded));
    try std.testing.expect(isRecoverableUmaOom(false, error.VaSpaceExhausted));
    try std.testing.expect(isRecoverableUmaOom(false, error.OutOfMemory));
    // Quarantined device must never swallow an OOM as a safe S=2 retry.
    try std.testing.expect(!isRecoverableUmaOom(true, error.UmaBudgetExceeded));
    try std.testing.expect(!isRecoverableUmaOom(true, error.OutOfMemory));
    // Unrelated errors (ioctl/bind/validation/ban) must propagate untouched.
    try std.testing.expect(!isRecoverableUmaOom(false, error.IoctlFailed));
    try std.testing.expect(!isRecoverableUmaOom(false, error.InvalidArg));
    try std.testing.expect(!isRecoverableUmaOom(false, error.DeviceQuarantined));
    try std.testing.expect(!isRecoverableUmaOom(false, error.ExecQueueBanned));
}

test "S=4 tight UMA (~600 KiB free) declines before build and releases idle S=4 plans for S=2" {
    const xe_dev = @import("../../hal/intel/xe_device.zig");
    const alloc = std.testing.allocator;
    const initFake = struct {
        fn make(a: std.mem.Allocator, d: *xe_dev.XeDevice, hot: usize) Qwen4Xe {
            var m: Qwen4Xe = undefined;
            m.allocator = a;
            m.dev = d;
            m.wstore = .{ .allocator = a, .num_hot_layers = hot };
            m.max_ctx = 4096;
            m.pos = 10;
            m.mtp_pos = 10;
            m.mtp_ready = false;
            m.mtp_pending_mode = .none;
            m.mtp_expect_tok = 42;
            m.gdn_state_buf_idx = 0;
            m.poisoned = false;
            m.s4_uma_disabled = false;
            m.mtp = std.mem.zeroes(MtpWeights);
            m.s4_graphs = .{.{null} ** q4_layout.SPLIT_BUCKETS} ** 2;
            m.s4_hybrid = .{.{null} ** q4_layout.SPLIT_BUCKETS} ** 2;
            m.s4_commit_finish_graphs = .{.{null} ** 4} ** 2;
            m.s4_commit_observe_graphs = .{.{null} ** 4} ** 2;
            m.s4_commit_draft1_graphs = .{.{.{null} ** q4_layout.SPLIT_BUCKETS} ** 4} ** 2;
            return m;
        }
    }.make;

    // Case 1: Hybrid (23/40 hot -> 17 cold layers, est 432 KiB verify + 256 KiB commit = 688 KiB > 600 KiB free).
    // Pre-build headroom check must decline S=4 BEFORE allocating an S=4 plan, release any idle cached S=4 plan,
    // and leave the full 600 KiB free + model unpoisoned for S=2 fallback.
    var dev = xe_dev.XeDevice{
        .allocator = alloc,
        .fd = -1,
        .info = .{},
        .uma_budget_bytes = 1000 * 1024,
        .allocated_bytes = 400 * 1024, // 600 KiB free
    };
    var fake = initFake(alloc, &dev, 23);
    // Seed an idle cached S=4 graph on another bank to prove permanent disable reclaims all S=4 slots.
    var idle_g = replay.XeReplayGraph.init(alloc);
    try idle_g.push_staging.appendNTimes(alloc, 0x5A, 128);
    fake.s4_graphs[1][0] = idle_g;

    try std.testing.expectError(error.S4UmaUnavailable, stepVerifyS4(&fake, 42, .{ 1, 2, 3 }));
    try std.testing.expect(fake.s4_uma_disabled);
    try std.testing.expect(!fake.poisoned);
    try std.testing.expect(!dev.quarantined);
    try std.testing.expectEqual(@as(u64, 400 * 1024), dev.allocated_bytes); // 600 KiB still untouched for S=2
    try std.testing.expect(fake.s4_hybrid[0][0] == null);
    try std.testing.expect(fake.s4_graphs[1][0] == null); // idle S=4 plan released

    // Case 2: Already-cached S=4 verify plan + commit graph when remaining free UMA drops below 256 KiB:
    // headroom check must disable S=4 and release BOTH verify and commit plans cleanly with zero leaks.
    var dev2 = xe_dev.XeDevice{
        .allocator = alloc,
        .fd = -1,
        .info = .{},
        .uma_budget_bytes = 600 * 1024,
        .allocated_bytes = 400 * 1024, // only 200 KiB free < 256 KiB commit headroom
    };
    var fake2 = initFake(alloc, &dev2, q4_sw.NUM_LAYERS);
    var v_g = replay.XeReplayGraph.init(alloc);
    try v_g.push_staging.appendNTimes(alloc, 0x33, 256);
    fake2.s4_graphs[0][0] = v_g;
    var c_g = replay.XeReplayGraph.init(alloc);
    try c_g.push_staging.appendNTimes(alloc, 0x44, 128);
    fake2.s4_commit_finish_graphs[0][0] = c_g;

    try std.testing.expectError(error.S4UmaUnavailable, stepVerifyS4(&fake2, 42, .{ 1, 2, 3 }));
    try std.testing.expect(fake2.s4_uma_disabled);
    try std.testing.expect(!fake2.poisoned);
    try std.testing.expect(fake2.s4_graphs[0][0] == null);
    try std.testing.expect(fake2.s4_commit_finish_graphs[0][0] == null);
}
