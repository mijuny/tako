//! Unified 7-backend `ServeEngine` facade (NVIDIA Qwen4/Mistral5, AMD Qwen4,
//! Apple AGX Qwen4/Mistral5, Intel Xe3 Qwen4/Mistral5) and `UnifiedStreamParser`.

const std = @import("std");
const qwen4 = @import("../models/qwen4_nv.zig");
const q4_common = @import("../models/qwen4_common.zig");
const qwen4_amd = @import("../models/qwen4_amd.zig");
const mistral5 = @import("../models/mistral5_nv.zig");
const mistral5_agx = @import("../models/mistral5_agx.zig");
const mistral5_xe = @import("../models/mistral5_xe.zig");
const qwen4_agx = @import("../models/qwen4_agx.zig");
const qwen4_xe = @import("../models/qwen4_xe.zig");
const chat_mod = @import("../chat_template.zig");
const m5_tpl = @import("../mistral_chat_template.zig");
const sampler = @import("../sampler.zig");
const cache = @import("cache.zig");

pub const ModelFamily = cache.ModelFamily;
pub const AnyPrefixSnapshot = cache.AnyPrefixSnapshot;

pub const S4NextAction = q4_common.S4NextAction;
pub const VerifyS4Result = q4_common.VerifyS4Result;

pub const CandDeltaPlan = struct {
    use_gpu_cands: bool = false,
    delta: f32 = 0.0,
    force_full_lm: bool = false,
};

pub const SelfCommitMtpResult = struct {
    tok0: u32,
    tok1: u32,
    accepted: bool,
    next_draft: u32,
};

fn toStepResult(r: anytype) qwen4.StepResult {
    return .{ .next_tok = r.next_tok, .max_logit = r.max_logit, .dispatches = r.dispatches };
}

fn toVerifyResult(r: anytype) qwen4.VerifyDraftResult {
    return .{
        .tok0 = r.tok0,
        .tok1 = r.tok1,
        .logit0 = r.logit0,
        .logit1 = r.logit1,
        .spec_next_draft = r.spec_next_draft,
        .dispatches = r.dispatches,
    };
}

pub const ServeEngine = union(enum) {
    nv: *qwen4.Qwen4Nv,
    amd: *qwen4_amd.Qwen4Amd,
    m5_nv: *mistral5.Mistral5Nv,
    m5_agx: *mistral5_agx.Mistral5Agx,
    m5_xe: *mistral5_xe.Mistral5Xe,
    q4_agx: *qwen4_agx.Qwen4Agx,
    q4_xe: *qwen4_xe.Qwen4Xe,

    /// Model family: selects chat template, tokenizer, think tokens, stream parser and
    /// the reasoning-effort -> ThinkingBudget map. Independent of backend/cache semantics.
    pub fn family(self: ServeEngine) ModelFamily {
        return switch (self) {
            .nv, .amd, .q4_agx, .q4_xe => .qwen4,
            .m5_nv, .m5_agx, .m5_xe => .mistral5,
        };
    }

    pub fn isMistral5(self: ServeEngine) bool {
        return self.family() == .mistral5;
    }

    /// True when every PrefixSnapshot fully owns its recurrent + KV state (no live-slab aliasing).
    pub fn selfContainedSnapshots(self: ServeEngine) bool {
        return switch (self) {
            .m5_nv, .m5_agx, .m5_xe, .q4_agx, .q4_xe => true,
            .nv, .amd => false,
        };
    }

    pub fn maxBatch(self: ServeEngine, fallback: usize) usize {
        return switch (self) {
            .amd => qwen4_amd.MAX_BATCH,
            .m5_nv => mistral5.MAX_BATCH,
            .m5_agx => mistral5_agx.MAX_BATCH,
            .m5_xe => mistral5_xe.MAX_BATCH,
            .q4_agx => qwen4_agx.MAX_BATCH,
            .q4_xe => qwen4_xe.MAX_BATCH,
            .nv => fallback,
        };
    }

    pub fn hasMtpChunkPrefill(self: ServeEngine) bool {
        return self == .m5_agx or self == .m5_xe or self == .q4_agx or self == .q4_xe;
    }

    pub fn hasPlainChunkPrefill(self: ServeEngine) bool {
        return self == .m5_nv;
    }

    /// True when the backend samples/commits acceptance internally inside `stepVerifyAndDraft`
    /// (Mistral5Nv) rather than exposing provisional logits for server-managed commit/rollback.
    pub fn hasSelfCommitMtp(self: ServeEngine) bool {
        return self == .m5_nv;
    }

    pub fn canSelfCommitMtpDraft(self: ServeEngine) bool {
        return switch (self) {
            .m5_nv => |m| m.canMtpDraft(),
            else => false,
        };
    }

    pub fn supportsMultiVerifyS4(self: ServeEngine) bool {
        return switch (self) {
            inline .m5_agx, .m5_xe, .q4_xe => |m| m.canVerifyS4(),
            else => false,
        };
    }

    /// Context position where sparse-attention mode flips (0 if no transition).
    pub fn s4BoundaryPos(self: ServeEngine) u32 {
        return switch (self) {
            .m5_agx => mistral5_agx.DSA_TOPK,
            .m5_xe => mistral5_xe.DSA_TOPK,
            else => 0,
        };
    }

    /// True when an S-token batch starting at `pos` crosses a Qwen4 split-KV bucket edge
    /// (`splitBucket(pos) != splitBucket(pos + S - 1)`), so row 0 would otherwise use a
    /// different split-KV reduction count than `S=1`.
    pub fn crossesSplitBucketAt(self: ServeEngine, pos: u32, S: u32) bool {
        if (S <= 1) return false;
        const end_pos = pos +| (S - 1);
        return switch (self) {
            .nv, .amd => q4_common.splitBucket6(pos) != q4_common.splitBucket6(end_pos),
            .q4_agx, .q4_xe => q4_common.splitBucket8(pos) != q4_common.splitBucket8(end_pos),
            else => false,
        };
    }

    pub fn crossesSplitBucket(self: ServeEngine, S: u32) bool {
        return self.crossesSplitBucketAt(self.curPos(), S);
    }

    /// Compute backend-appropriate GPU candidate-compaction delta and full-LM fallback flag.
    pub fn planCandDelta(self: ServeEngine, s_cfg: sampler.SampleConfig) CandDeltaPlan {
        var use_gpu_cands = !s_cfg.isGreedy() and !s_cfg.hasPenalties() and s_cfg.top_k >= 1 and s_cfg.top_k <= sampler.FilteredDist.MAX_CANDS;
        var delta: f32 = 0.0;
        const is_uma_cand = (self == .m5_agx or self == .m5_xe or self == .q4_agx or self == .q4_xe);
        if (use_gpu_cands) {
            if (is_uma_cand) {
                delta = @max(3.5, 11.5 * s_cfg.temperature);
                if (s_cfg.min_p > 0.0 and s_cfg.min_p < 1.0 and s_cfg.top_p >= 1.0) {
                    delta = @min(delta, -@log(s_cfg.min_p) * s_cfg.temperature + 0.5);
                }
                if (delta > 10.5) {
                    use_gpu_cands = false;
                    delta = 0.0;
                }
            } else if (self == .m5_nv) {
                delta = @max(3.5, 11.5 * s_cfg.temperature);
            } else {
                delta = @max(10.0, 14.0 * s_cfg.temperature);
            }
        }
        return .{
            .use_gpu_cands = use_gpu_cands,
            .delta = delta,
            .force_full_lm = is_uma_cand and !s_cfg.isGreedy() and !use_gpu_cands,
        };
    }

    pub fn vocabSize(self: ServeEngine) u32 {
        return switch (self.family()) {
            .mistral5 => mistral5.VOCAB,
            .qwen4 => qwen4.VOCAB,
        };
    }

    pub fn isDeviceFaulted(self: ServeEngine) bool {
        return switch (self) {
            inline else => |m| m.isDeviceFaulted(),
        };
    }

    pub fn isPoisoned(self: ServeEngine) bool {
        return switch (self) {
            inline else => |m| m.poisoned,
        };
    }

    pub fn kvQ8(self: ServeEngine) bool {
        return switch (self) {
            .nv => |m| m.kv_q8,
            .amd, .q4_agx, .q4_xe => true,
            .m5_nv, .m5_agx, .m5_xe => false,
        };
    }

    pub fn hasMtp(self: ServeEngine) bool {
        return switch (self) {
            .m5_nv => |m| m.hasMtp(),
            inline else => |m| m.mtp != null,
        };
    }

    pub fn anePrefillActive(self: ServeEngine) bool {
        return switch (self) {
            inline .m5_agx, .q4_agx => |m| m.isAnePrefillActive(),
            .q4_xe => |m| m.isNpuPrefillActive(),
            else => false,
        };
    }

    pub fn aneChunksExecuted(self: ServeEngine) u64 {
        return switch (self) {
            inline .m5_agx, .q4_agx => |m| m.aneChunksExecuted(),
            .q4_xe => |m| m.npuChunksExecuted(),
            else => 0,
        };
    }

    pub fn maxCtx(self: ServeEngine) u32 {
        return switch (self) {
            inline else => |m| m.max_ctx,
        };
    }

    pub fn curPos(self: ServeEngine) u32 {
        return switch (self) {
            inline else => |m| m.pos,
        };
    }

    pub fn curMtpPos(self: ServeEngine) u32 {
        return switch (self) {
            inline else => |m| m.mtp_pos,
        };
    }

    pub fn markPoisoned(self: ServeEngine) void {
        switch (self) {
            inline else => |m| m.poisoned = true,
        }
    }

    pub fn storeTotalBytes(self: ServeEngine) u64 {
        return switch (self) {
            .nv => |m| m.store.total_bytes + (if (m.tier_mgr) |tm| tm.stats.vram_bytes + tm.stats.host_bytes else 0),
            .amd => |m| m.store.vram_bytes + m.store.gtt_bytes,
            .m5_nv => |m| m.ws.total_bytes + m.tier.stats.vram_bytes + m.tier.stats.host_bytes,
            inline .m5_agx, .m5_xe, .q4_agx, .q4_xe => |m| m.wstore.totalBytes(),
        };
    }

    pub fn storeVramBytes(self: ServeEngine) u64 {
        return switch (self) {
            .nv => |m| m.store.vram_bytes + (if (m.tier_mgr) |tm| tm.stats.vram_bytes else 0),
            .amd => |m| m.store.vram_bytes,
            .m5_nv => |m| m.ws.vram_bytes + m.lm_cs_buf.size + m.tier.stats.vram_bytes,
            inline .m5_agx, .m5_xe, .q4_agx, .q4_xe => |m| m.wstore.totalBytes(),
        };
    }

    pub fn scrubSessionMemoryChecked(self: ServeEngine) !void {
        return switch (self) {
            inline else => |m| m.scrubSessionMemoryChecked(),
        };
    }

    pub fn scrubRequestMemoryChecked(self: ServeEngine) !void {
        return switch (self) {
            .m5_nv => |m| m.scrubRequestMemoryChecked(),
            else => self.scrubSessionMemoryChecked(),
        };
    }

    pub fn setCandDelta(self: ServeEngine, delta: f32) void {
        switch (self) {
            inline else => |m| m.setCandDelta(delta),
        }
    }

    pub fn setLmForceFull(self: ServeEngine, force: bool) void {
        switch (self) {
            inline .m5_agx, .m5_xe, .q4_agx, .q4_xe => |m| m.setLmForceFull(force),
            else => {},
        }
    }

    pub fn resetCache(self: ServeEngine) !void {
        return switch (self) {
            inline else => |m| m.resetCache(),
        };
    }

    pub fn restorePrefixSnapshot(self: ServeEngine, snap: *const AnyPrefixSnapshot) !void {
        return switch (self) {
            inline .nv, .amd => |m| switch (snap.*) {
                .qwen4 => |*s| m.restorePrefixSnapshot(s),
                else => error.UnsupportedOperation,
            },
            .m5_nv => |m| switch (snap.*) {
                .mistral5 => |*s| m.restorePrefixSnapshot(s),
                else => error.UnsupportedOperation,
            },
            inline .m5_agx, .m5_xe => |m| switch (snap.*) {
                .mistral5_agx => |*s| m.restoreAgxPrefixSnapshot(s),
                else => error.UnsupportedOperation,
            },
            inline .q4_agx, .q4_xe => |m| switch (snap.*) {
                .qwen4_agx => |*s| m.restoreAgxPrefixSnapshot(s),
                else => error.UnsupportedOperation,
            },
        };
    }

    pub fn capturePrefixSnapshot(self: ServeEngine, allocator: std.mem.Allocator, toks: []const u32, observe_mtp: bool) !AnyPrefixSnapshot {
        return switch (self) {
            inline .nv, .amd => |m| .{ .qwen4 = try m.capturePrefixSnapshot(allocator, toks, observe_mtp) },
            .m5_nv => |m| .{ .mistral5 = try m.capturePrefixSnapshot(allocator, toks) },
            inline .m5_agx, .m5_xe => |m| .{ .mistral5_agx = try m.captureAgxPrefixSnapshot(allocator, toks, observe_mtp) },
            inline .q4_agx, .q4_xe => |m| .{ .qwen4_agx = try m.captureAgxPrefixSnapshot(allocator, toks, observe_mtp) },
        };
    }

    pub fn findBestArchiveMatch(self: ServeEngine, prompt_ids: []const u32, require_mtp: bool, session_tag: u64) ?qwen4.kv_archive.ArchiveMatch {
        return switch (self) {
            inline .nv, .amd => |m| m.findBestArchiveMatch(prompt_ids, require_mtp, session_tag),
            .m5_nv, .m5_agx, .m5_xe, .q4_agx, .q4_xe => null,
        };
    }

    pub fn archiveLiveSnapshot(self: ServeEngine, snap: *const AnyPrefixSnapshot, session_tag: u64, pinned_slot: ?usize) !bool {
        return switch (self) {
            inline .nv, .amd => |m| switch (snap.*) {
                .qwen4 => |*s| m.archiveLiveSnapshot(s, session_tag, pinned_slot),
                else => false,
            },
            .m5_nv, .m5_agx, .m5_xe, .q4_agx, .q4_xe => false,
        };
    }

    pub fn restoreFromKvArchive(self: ServeEngine, slot: usize) !qwen4.kv_archive.RestoreInfo {
        return switch (self) {
            inline .nv, .amd => |m| m.restoreFromKvArchive(slot),
            .m5_nv, .m5_agx, .m5_xe, .q4_agx, .q4_xe => error.UnsupportedOperation,
        };
    }

    pub fn cloneArchiveSnapshotForLive(self: ServeEngine, slot: usize, allocator: std.mem.Allocator) !qwen4.Qwen4Nv.ClonedLiveSnap {
        return switch (self) {
            inline .nv, .amd => |m| m.cloneArchiveSnapshotForLive(slot, allocator),
            .m5_nv, .m5_agx, .m5_xe, .q4_agx, .q4_xe => error.UnsupportedOperation,
        };
    }

    pub fn clearKvArchive(self: ServeEngine) !void {
        return switch (self) {
            .nv => |m| m.clearKvArchiveChecked(),
            .amd => |m| m.clearKvArchive(),
            .m5_nv, .m5_agx, .m5_xe, .q4_agx, .q4_xe => {},
        };
    }

    pub fn prefillForMtp(self: ServeEngine, toks: []const u32) !qwen4.StepResult {
        return switch (self) {
            inline .nv, .amd, .q4_agx, .q4_xe => |m| m.prefillForMtp(toks),
            inline .m5_agx, .m5_xe => |m| toStepResult(try m.prefillForMtp(toks)),
            .m5_nv => |m| blk: {
                const r = try m.prefillTokens(toks, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = m.lastMaxLogit(), .dispatches = 0 };
            },
        };
    }

    pub fn prefillForMtpChunk(self: ServeEngine, toks: []const u32, compute_logits: bool, next_tok_hint: ?u32) !qwen4.StepResult {
        return switch (self) {
            inline .m5_agx, .m5_xe => |m| toStepResult(try m.prefillForMtpChunk(toks, compute_logits, next_tok_hint)),
            inline .q4_agx, .q4_xe => |m| m.prefillForMtpChunk(toks, compute_logits, next_tok_hint),
            else => self.prefillForMtp(toks),
        };
    }

    pub fn mtpDraftInitial(self: ServeEngine, anchor: u32) !u32 {
        return switch (self) {
            inline else => |m| m.mtpDraftInitial(anchor),
        };
    }

    pub fn stepVerifyAndDraft(self: ServeEngine, anchor: u32, draft: u32) !qwen4.VerifyDraftResult {
        return switch (self) {
            inline .nv, .amd, .q4_agx, .q4_xe => |m| m.stepVerifyAndDraft(anchor, draft),
            inline .m5_agx, .m5_xe => |m| toVerifyResult(try m.stepVerifyAndDraft(anchor, draft)),
            .m5_nv => error.UnsupportedOperation,
        };
    }

    pub fn commitFastAccept(self: ServeEngine, pos0: u32) void {
        switch (self) {
            .m5_nv => {},
            inline else => |m| m.commitFastAccept(pos0),
        }
    }

    pub fn mtpRollbackAndDraft(self: ServeEngine, pos0: u32, bonus_tok: u32, draft_next: bool) !u32 {
        return switch (self) {
            .m5_nv => error.UnsupportedOperation,
            inline else => |m| m.mtpRollbackAndDraft(pos0, bonus_tok, draft_next),
        };
    }

    pub fn mtpRedraftSlot1(self: ServeEngine, mtp_pos_target: u32, sampled_tok1: u32) !u32 {
        return switch (self) {
            .m5_nv => error.UnsupportedOperation,
            inline else => |m| m.mtpRedraftSlot1(mtp_pos_target, sampled_tok1),
        };
    }

    pub fn ensurePrimedForS4(self: ServeEngine, anchor: u32) !void {
        return switch (self) {
            inline .m5_agx, .m5_xe, .q4_xe => |m| m.ensurePrimedForS4(anchor),
            else => error.UnsupportedOperation,
        };
    }

    pub fn stepVerifyS4(self: ServeEngine, anchor: u32, drafts: [3]u32) !VerifyS4Result {
        return switch (self) {
            inline .m5_agx, .m5_xe, .q4_xe => |m| m.stepVerifyS4(anchor, drafts),
            else => error.UnsupportedOperation,
        };
    }

    pub fn commitS4(self: ServeEngine, pos0: u32, accepted_k: u32, obs_toks: []const u32, bonus_tok: u32, next: S4NextAction) !u32 {
        return switch (self) {
            inline .m5_agx, .m5_xe, .q4_xe => |m| m.commitS4(pos0, accepted_k, obs_toks, bonus_tok, next),
            else => error.UnsupportedOperation,
        };
    }

    pub fn rewindMtpToTail(self: ServeEngine) void {
        switch (self) {
            inline .m5_agx, .m5_xe, .q4_agx, .q4_xe => |m| m.rewindToTail(),
            else => {},
        }
    }

    pub fn pruneUnsharedLiveBlocks(self: ServeEngine) void {
        switch (self) {
            inline .m5_agx, .q4_agx, .q4_xe => |m| m.pruneUnsharedLiveBlocks(),
            else => {},
        }
    }

    pub fn stepOneTrackedMtp(self: ServeEngine, anchor: u32) !qwen4.StepResult {
        return switch (self) {
            inline .nv, .amd => |m| m.stepOneTrackedMtp(anchor),
            inline .m5_agx, .m5_xe => |m| toStepResult(try m.prefillForMtpChunk(&.{anchor}, true, null)),
            inline .q4_agx, .q4_xe => |m| m.prefillForMtpChunk(&.{anchor}, true, null),
            else => self.stepOnePlain(anchor),
        };
    }

    pub fn stepSelfCommitS1(self: ServeEngine, anchor: u32, samp: ?sampler.SampleConfig, rng: ?*std.Random.Xoshiro256) !u32 {
        return switch (self) {
            .m5_nv => |m| (try m.decodeOne(anchor, samp, rng, null)).token_id,
            else => error.UnsupportedOperation,
        };
    }

    pub fn stepSelfCommitMtp(self: ServeEngine, anchor: u32, draft: u32, samp: ?sampler.SampleConfig, rng: ?*std.Random.Xoshiro256, want_next: bool) !SelfCommitMtpResult {
        return switch (self) {
            .m5_nv => |m| blk: {
                const vr = try m.stepVerifyAndDraft(anchor, draft, samp, rng, null, want_next);
                break :blk .{ .tok0 = vr.tok0, .tok1 = vr.tok1, .accepted = vr.accepted, .next_draft = vr.next_draft };
            },
            else => error.UnsupportedOperation,
        };
    }

    pub fn prefillChunkPlain(self: ServeEngine, toks: []const u32, compute_logits: bool) !qwen4.StepResult {
        return switch (self) {
            inline .m5_nv, .m5_agx, .m5_xe => |m| blk: {
                const r = try m.forwardBatch(toks, compute_logits, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = if (compute_logits) m.lastMaxLogit() else 0.0, .dispatches = 0 };
            },
            inline .q4_agx, .q4_xe => |m| m.prefillBatch(toks, compute_logits),
            else => self.prefillPlain(toks),
        };
    }

    pub fn prefillPlain(self: ServeEngine, toks: []const u32) !qwen4.StepResult {
        return switch (self) {
            .nv => |m| m.prefill(toks, .flat),
            .amd => |m| m.prefill(toks),
            inline .m5_nv, .m5_agx, .m5_xe => |m| blk: {
                const r = try m.prefillTokens(toks, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = m.lastMaxLogit(), .dispatches = 0 };
            },
            inline .q4_agx, .q4_xe => |m| m.prefillBatch(toks, true),
        };
    }

    pub fn stepOnePlain(self: ServeEngine, tok: u32) !qwen4.StepResult {
        return switch (self) {
            .nv => |m| m.stepOne(tok, .flat),
            inline .amd, .q4_agx, .q4_xe => |m| m.stepOne(tok),
            inline .m5_nv, .m5_agx, .m5_xe => |m| blk: {
                const r = try m.decodeOne(tok, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = m.lastMaxLogit(), .dispatches = 0 };
            },
        };
    }

    pub fn buildDistForSlot(self: ServeEngine, slot: usize, cfg: sampler.SampleConfig, seen: ?*const std.AutoHashMapUnmanaged(u32, u32)) !sampler.FilteredDist {
        return switch (self) {
            inline else => |m| m.buildDistForSlot(slot, cfg, seen),
        };
    }
};

pub const UnifiedStreamParser = union(enum) {
    qwen4: chat_mod.Qwen4StreamParser,
    mistral5: m5_tpl.Mistral5StreamParser,

    pub fn deinit(self: *UnifiedStreamParser) void {
        switch (self.*) {
            inline else => |*p| p.deinit(),
        }
    }

    pub fn feed(self: *UnifiedStreamParser, tok_id: u32) !chat_mod.StreamEvent {
        return switch (self.*) {
            inline else => |*p| p.feed(tok_id),
        };
    }

    pub fn curState(self: *const UnifiedStreamParser) chat_mod.StreamState {
        return switch (self.*) {
            .qwen4 => |*p| p.state,
            .mistral5 => |*p| switch (p.state) {
                .reasoning => .reasoning,
                .normal => .normal,
                .tool_name, .tool_call_id, .tool_args => .tool_call,
            },
        };
    }
};

test "ServeEngine family / selfContainedSnapshots split (AGX & Xe3 Qwen4 share UMA cache semantics)" {
    const q4a: ServeEngine = .{ .q4_agx = undefined };
    const q4x: ServeEngine = .{ .q4_xe = undefined };
    const m5a: ServeEngine = .{ .m5_agx = undefined };
    const q4n: ServeEngine = .{ .nv = undefined };
    const q4amd: ServeEngine = .{ .amd = undefined };
    try std.testing.expectEqual(ModelFamily.qwen4, q4a.family());
    try std.testing.expectEqual(ModelFamily.qwen4, q4x.family());
    try std.testing.expectEqual(ModelFamily.mistral5, m5a.family());
    try std.testing.expect(q4a.selfContainedSnapshots() and q4x.selfContainedSnapshots() and m5a.selfContainedSnapshots());
    try std.testing.expect(!q4n.selfContainedSnapshots() and !q4amd.selfContainedSnapshots());
    try std.testing.expect(q4a.hasMtpChunkPrefill() and q4x.hasMtpChunkPrefill() and m5a.hasMtpChunkPrefill() and !q4n.hasMtpChunkPrefill());
    try std.testing.expectEqual(@as(usize, qwen4_agx.MAX_BATCH), q4a.maxBatch(4096));
    try std.testing.expectEqual(@as(usize, qwen4_xe.MAX_BATCH), q4x.maxBatch(4096));
    try std.testing.expectEqual(@as(usize, 4096), q4n.maxBatch(4096));
    try std.testing.expectEqual(qwen4.VOCAB, q4a.vocabSize());
    try std.testing.expectEqual(qwen4.VOCAB, q4x.vocabSize());
    try std.testing.expect(q4x.kvQ8());
    try std.testing.expectEqualStrings("qwen4", q4a.family().str());
    try std.testing.expectEqualStrings("95B-A7B", m5a.family().parameterSize());

    // Real ServeEngine.crossesSplitBucketAt predicates for all four Qwen4 vendors + Mistral.
    const m5n: ServeEngine = .{ .m5_nv = undefined };
    const m5x: ServeEngine = .{ .m5_xe = undefined };
    for ([_]u32{ 255, 767, 2047, 8191, 32767 }) |p| {
        try std.testing.expect(q4n.crossesSplitBucketAt(p, 2));
        try std.testing.expect(q4amd.crossesSplitBucketAt(p, 2));
        try std.testing.expect(!q4n.crossesSplitBucketAt(p, 1));
        try std.testing.expect(!m5n.crossesSplitBucketAt(p, 2));
    }
    for ([_]u32{ 255, 1023, 4095, 8191, 16383, 32767, 65535 }) |p| {
        try std.testing.expect(q4a.crossesSplitBucketAt(p, 2));
        try std.testing.expect(q4x.crossesSplitBucketAt(p, 2));
        try std.testing.expect(!q4a.crossesSplitBucketAt(p, 1));
        try std.testing.expect(!m5a.crossesSplitBucketAt(p, 2));
        try std.testing.expect(!m5x.crossesSplitBucketAt(p, 2));
    }
    // 6-bucket vs 8-bucket differences and S=4 span checks
    try std.testing.expect(!q4n.crossesSplitBucketAt(1023, 2) and !q4amd.crossesSplitBucketAt(65535, 2));
    try std.testing.expect(!q4a.crossesSplitBucketAt(767, 2) and !q4x.crossesSplitBucketAt(2047, 2));
    try std.testing.expect(!q4x.crossesSplitBucketAt(252, 4));
    try std.testing.expect(q4x.crossesSplitBucketAt(253, 4) and q4x.crossesSplitBucketAt(254, 4) and q4x.crossesSplitBucketAt(255, 4));
}
