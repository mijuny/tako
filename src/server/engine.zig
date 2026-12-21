//! Unified 5-backend `ServeEngine` facade (NVIDIA Qwen4/Mistral5, AMD Qwen4,
//! Apple AGX Qwen4/Mistral5) and `UnifiedStreamParser`.

const std = @import("std");
const qwen4 = @import("../models/qwen4_nv.zig");
const qwen4_amd = @import("../models/qwen4_amd.zig");
const mistral5 = @import("../models/mistral5_nv.zig");
const mistral5_agx = @import("../models/mistral5_agx.zig");
const qwen4_agx = @import("../models/qwen4_agx.zig");
const chat_mod = @import("../chat_template.zig");
const m5_tpl = @import("../mistral_chat_template.zig");
const sampler = @import("../sampler.zig");
const cache = @import("cache.zig");

pub const ModelFamily = cache.ModelFamily;
pub const AnyPrefixSnapshot = cache.AnyPrefixSnapshot;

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
    q4_agx: *qwen4_agx.Qwen4Agx,

    /// Model family: selects chat template, tokenizer, think tokens, stream parser and
    /// the reasoning-effort -> ThinkingBudget map. Independent of backend/cache semantics.
    pub fn family(self: ServeEngine) ModelFamily {
        return switch (self) {
            .nv, .amd, .q4_agx => .qwen4,
            .m5_nv, .m5_agx => .mistral5,
        };
    }

    pub fn isMistral5(self: ServeEngine) bool {
        return self.family() == .mistral5;
    }

    /// True when every PrefixSnapshot fully owns its recurrent + KV state (no live-slab aliasing).
    pub fn selfContainedSnapshots(self: ServeEngine) bool {
        return switch (self) {
            .m5_nv, .m5_agx, .q4_agx => true,
            .nv, .amd => false,
        };
    }

    pub fn maxBatch(self: ServeEngine, fallback: usize) usize {
        return switch (self) {
            .amd => qwen4_amd.MAX_BATCH,
            .m5_nv => mistral5.MAX_BATCH,
            .m5_agx => mistral5_agx.MAX_BATCH,
            .q4_agx => qwen4_agx.MAX_BATCH,
            .nv => fallback,
        };
    }

    pub fn hasMtpChunkPrefill(self: ServeEngine) bool {
        return self == .m5_agx or self == .q4_agx;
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
            .amd, .q4_agx => true,
            .m5_nv, .m5_agx => false,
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
            else => false,
        };
    }

    pub fn aneChunksExecuted(self: ServeEngine) u64 {
        return switch (self) {
            inline .m5_agx, .q4_agx => |m| m.aneChunksExecuted(),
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
            inline .m5_agx, .q4_agx => |m| m.wstore.totalBytes(),
        };
    }

    pub fn storeVramBytes(self: ServeEngine) u64 {
        return switch (self) {
            .nv => |m| m.store.vram_bytes + (if (m.tier_mgr) |tm| tm.stats.vram_bytes else 0),
            .amd => |m| m.store.vram_bytes,
            .m5_nv => |m| m.ws.vram_bytes + m.lm_cs_buf.size + m.tier.stats.vram_bytes,
            inline .m5_agx, .q4_agx => |m| m.wstore.totalBytes(),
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
            inline .m5_agx, .q4_agx => |m| m.setLmForceFull(force),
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
            .m5_agx => |m| switch (snap.*) {
                .mistral5_agx => |*s| m.restoreAgxPrefixSnapshot(s),
                else => error.UnsupportedOperation,
            },
            .q4_agx => |m| switch (snap.*) {
                .qwen4_agx => |*s| m.restoreAgxPrefixSnapshot(s),
                else => error.UnsupportedOperation,
            },
        };
    }

    pub fn capturePrefixSnapshot(self: ServeEngine, allocator: std.mem.Allocator, toks: []const u32, observe_mtp: bool) !AnyPrefixSnapshot {
        return switch (self) {
            inline .nv, .amd => |m| .{ .qwen4 = try m.capturePrefixSnapshot(allocator, toks, observe_mtp) },
            .m5_nv => |m| .{ .mistral5 = try m.capturePrefixSnapshot(allocator, toks) },
            .m5_agx => |m| .{ .mistral5_agx = try m.captureAgxPrefixSnapshot(allocator, toks, observe_mtp) },
            .q4_agx => |m| .{ .qwen4_agx = try m.captureAgxPrefixSnapshot(allocator, toks, observe_mtp) },
        };
    }

    pub fn findBestArchiveMatch(self: ServeEngine, prompt_ids: []const u32, require_mtp: bool, session_tag: u64) ?qwen4.kv_archive.ArchiveMatch {
        return switch (self) {
            inline .nv, .amd => |m| m.findBestArchiveMatch(prompt_ids, require_mtp, session_tag),
            .m5_nv, .m5_agx, .q4_agx => null,
        };
    }

    pub fn archiveLiveSnapshot(self: ServeEngine, snap: *const AnyPrefixSnapshot, session_tag: u64, pinned_slot: ?usize) !bool {
        return switch (self) {
            inline .nv, .amd => |m| switch (snap.*) {
                .qwen4 => |*s| m.archiveLiveSnapshot(s, session_tag, pinned_slot),
                else => false,
            },
            .m5_nv, .m5_agx, .q4_agx => false,
        };
    }

    pub fn restoreFromKvArchive(self: ServeEngine, slot: usize) !qwen4.kv_archive.RestoreInfo {
        return switch (self) {
            inline .nv, .amd => |m| m.restoreFromKvArchive(slot),
            .m5_nv, .m5_agx, .q4_agx => error.UnsupportedOperation,
        };
    }

    pub fn cloneArchiveSnapshotForLive(self: ServeEngine, slot: usize, allocator: std.mem.Allocator) !qwen4.Qwen4Nv.ClonedLiveSnap {
        return switch (self) {
            inline .nv, .amd => |m| m.cloneArchiveSnapshotForLive(slot, allocator),
            .m5_nv, .m5_agx, .q4_agx => error.UnsupportedOperation,
        };
    }

    pub fn clearKvArchive(self: ServeEngine) !void {
        return switch (self) {
            .nv => |m| m.clearKvArchiveChecked(),
            .amd => |m| m.clearKvArchive(),
            .m5_nv, .m5_agx, .q4_agx => {},
        };
    }

    pub fn prefillForMtp(self: ServeEngine, toks: []const u32) !qwen4.StepResult {
        return switch (self) {
            inline .nv, .amd, .q4_agx => |m| m.prefillForMtp(toks),
            .m5_agx => |m| toStepResult(try m.prefillForMtp(toks)),
            .m5_nv => |m| blk: {
                const r = try m.prefillTokens(toks, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = m.lastMaxLogit(), .dispatches = 0 };
            },
        };
    }

    pub fn prefillForMtpChunk(self: ServeEngine, toks: []const u32, compute_logits: bool, next_tok_hint: ?u32) !qwen4.StepResult {
        return switch (self) {
            .m5_agx => |m| toStepResult(try m.prefillForMtpChunk(toks, compute_logits, next_tok_hint)),
            .q4_agx => |m| m.prefillForMtpChunk(toks, compute_logits, next_tok_hint),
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
            inline .nv, .amd, .q4_agx => |m| m.stepVerifyAndDraft(anchor, draft),
            .m5_agx => |m| toVerifyResult(try m.stepVerifyAndDraft(anchor, draft)),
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

    pub fn prefillChunkPlain(self: ServeEngine, toks: []const u32, compute_logits: bool) !qwen4.StepResult {
        return switch (self) {
            inline .m5_nv, .m5_agx => |m| blk: {
                const r = try m.forwardBatch(toks, compute_logits, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = if (compute_logits) m.lastMaxLogit() else 0.0, .dispatches = 0 };
            },
            .q4_agx => |m| m.prefillBatch(toks, compute_logits),
            else => self.prefillPlain(toks),
        };
    }

    pub fn prefillPlain(self: ServeEngine, toks: []const u32) !qwen4.StepResult {
        return switch (self) {
            .nv => |m| m.prefill(toks, .flat),
            .amd => |m| m.prefill(toks),
            inline .m5_nv, .m5_agx => |m| blk: {
                const r = try m.prefillTokens(toks, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = m.lastMaxLogit(), .dispatches = 0 };
            },
            .q4_agx => |m| m.prefillBatch(toks, true),
        };
    }

    pub fn stepOnePlain(self: ServeEngine, tok: u32) !qwen4.StepResult {
        return switch (self) {
            .nv => |m| m.stepOne(tok, .flat),
            inline .amd, .q4_agx => |m| m.stepOne(tok),
            inline .m5_nv, .m5_agx => |m| blk: {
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

test "ServeEngine family / selfContainedSnapshots split (AGX Qwen4 shares Mistral cache semantics)" {
    const q4a: ServeEngine = .{ .q4_agx = undefined };
    const m5a: ServeEngine = .{ .m5_agx = undefined };
    const q4n: ServeEngine = .{ .nv = undefined };
    const q4amd: ServeEngine = .{ .amd = undefined };
    try std.testing.expectEqual(ModelFamily.qwen4, q4a.family());
    try std.testing.expectEqual(ModelFamily.mistral5, m5a.family());
    try std.testing.expect(q4a.selfContainedSnapshots() and m5a.selfContainedSnapshots());
    try std.testing.expect(!q4n.selfContainedSnapshots() and !q4amd.selfContainedSnapshots());
    try std.testing.expect(q4a.hasMtpChunkPrefill() and m5a.hasMtpChunkPrefill() and !q4n.hasMtpChunkPrefill());
    try std.testing.expectEqual(@as(usize, qwen4_agx.MAX_BATCH), q4a.maxBatch(4096));
    try std.testing.expectEqual(@as(usize, 4096), q4n.maxBatch(4096));
    try std.testing.expectEqual(qwen4.VOCAB, q4a.vocabSize());
    try std.testing.expectEqualStrings("qwen4", q4a.family().str());
    try std.testing.expectEqualStrings("95B-A7B", m5a.family().parameterSize());
}
