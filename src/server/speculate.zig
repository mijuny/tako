//! Unified Speculative Decode Engine (`S=4` Zero-Weight Prompt-Lookup + `S=2` Native MTP
//! + Reflex Adaptive Controller + Plain `S=1`).
//!
//! Design credits & prior art:
//!   - Adaptive speculative depth control and zero-weight history/n-gram prompt-lookup
//!     drafting are inspired by Neural Reflex in `joshuaswarren/neuralsplice`
//!     (https://github.com/joshuaswarren/neuralsplice, Apache-2.0), adapted here into
//!     a standalone, zero-dependency Zig implementation wired directly to `tako`'s
//!     multi-token GPU verify graphs and lossless rejection sampler.
//!
//! 100% backend-agnostic: every backend plugs in exclusively through `ServeEngine` capability
//! methods so adding or removing a model or GPU vendor never requires editing this file.

const std = @import("std");
const sampler = @import("../sampler.zig");
const http = @import("http.zig");
const engine_mod = @import("engine.zig");

const g_stop_requested = &http.g_stop_requested;
const clientSocketClosed = http.clientSocketClosed;
const S4NextAction = engine_mod.S4NextAction;

pub const DecodeStats = struct {
    decode_failed: bool = false,
    mtp_verify_steps: u64 = 0,
    mtp_accepted_drafts: u64 = 0,
    s4_verify_steps: u64 = 0,
    s4_accepted_drafts: u64 = 0,
};

/// Zero-weight, zero-allocation N-gram Prompt-Lookup drafter.
///
/// Uses a `@Vector(8, u32)` reverse scan over `history` (ending with the current `anchor`
/// token) to find the longest suffix match (length >= 3, capped at 8, ties broken in favor
/// of the most recent occurrence) and returns 3 predicted continuation tokens.
pub const NgramLookup = struct {
    pub const MIN_MATCH: usize = 3;
    pub const EARLY_STOP_MATCH: usize = 8;
    /// Bound worst-case reverse scan to 65,536 tokens (~256 KiB, ~15-30 us on ARM64 NEON)
    /// so even 128K contexts stay negligible against a ~12-18 ms GPU step.
    pub const MAX_SCAN_WINDOW: usize = 65536;

    pub const Match = struct {
        match_len: u8,
        drafts: [3]u32,
    };

    pub fn lookup3(history: []const u32) ?Match {
        const len = history.len;
        if (len < MIN_MATCH + 1) return null;

        const tail_tok = history[len - 1];
        const min_pos: usize = if (len > MAX_SCAN_WINDOW + 1) len - 1 - MAX_SCAN_WINDOW else 0;
        const search_lo: usize = @max(min_pos, MIN_MATCH - 1);
        if (len - 2 < search_lo) return null;

        var best_len: usize = 0;
        var best_end: usize = 0; // exclusive index right after matched suffix in history

        const Vec = @Vector(8, u32);
        const needle: Vec = @splat(tail_tok);

        var idx: usize = len - 2;
        while (true) {
            if (idx >= search_lo + 7) {
                const base = idx - 7;
                const chunk: Vec = history[base..][0..8].*;
                const eq_mask: u8 = @bitCast(chunk == needle);
                if (eq_mask == 0) {
                    if (base == search_lo) break;
                    idx = base - 1;
                    continue;
                }
                // Check hits from highest index down to preserve most-recent tie-break.
                var lane: usize = 8;
                while (lane > 0) {
                    lane -= 1;
                    if (((eq_mask >> @intCast(lane)) & 1) != 0) {
                        const pos = base + lane;
                        const mlen = matchBackward(history, pos, len - 1);
                        if (mlen >= MIN_MATCH and mlen > best_len) {
                            best_len = mlen;
                            best_end = pos + 1;
                            if (best_len >= EARLY_STOP_MATCH) break;
                        }
                    }
                }
                if (best_len >= EARLY_STOP_MATCH or base == search_lo) break;
                idx = base - 1;
            } else {
                if (history[idx] == tail_tok) {
                    const mlen = matchBackward(history, idx, len - 1);
                    if (mlen >= MIN_MATCH and mlen > best_len) {
                        best_len = mlen;
                        best_end = idx + 1;
                        if (best_len >= EARLY_STOP_MATCH) break;
                    }
                }
                if (idx == search_lo) break;
                idx -= 1;
            }
        }

        if (best_len < MIN_MATCH) return null;
        // Available continuation tokens between best_end and len - 1 (inclusive of anchor at len - 1).
        const avail = len - best_end;
        if (avail == 0) return null;

        var drafts: [3]u32 = undefined;
        for (0..3) |j| {
            drafts[j] = history[best_end + (j % avail)];
        }
        return .{
            .match_len = @intCast(@min(best_len, 255)),
            .drafts = drafts,
        };
    }

    inline fn matchBackward(history: []const u32, cand_last: usize, tail_last: usize) usize {
        var mlen: usize = 1;
        while (mlen < EARLY_STOP_MATCH and cand_last >= mlen and history[cand_last - mlen] == history[tail_last - mlen]) {
            mlen += 1;
        }
        return mlen;
    }
};

/// Deterministic token-count-driven adaptive controller (inspired by Neural Reflex).
///
/// Chooses between `S=4` Prompt-Lookup and `S=2` native MTP using per-bucket acceptance
/// EMAs and fixed cost ratios (never wall-clock timing, preserving exact fixed-seed
/// determinism across runs), with exponential backoff on consecutive misses.
pub const ReflexController = struct {
    // Fixed relative round cost ratios (normalized to S=1 = 1.0; calibrated on AGX G13D).
    // c2_eff includes base S=2 verify + expected rollback/redraft overhead.
    pub const COST_S2_BASE: f32 = 1.24;
    pub const COST_DRAFT_EXTRA: f32 = 0.22;
    pub const COST_S4_LOOKUP: f32 = 1.88;
    pub const HYSTERESIS: f32 = 1.04;

    // Per-bucket acceptance EMAs: [0]=len 3, [1]=len 4..7, [2]=len >= 8
    pub const PRIOR_BUCKET_EMA: [3]f32 = .{ 0.55, 0.72, 0.85 };
    bucket_ema: [3]f32 = PRIOR_BUCKET_EMA,
    s2_ema: f32 = 0.72,
    consec_s4_misses: u8 = 0,
    backoff_tokens: u16 = 0,
    backoff_step: u16 = 16,

    fn bucketOf(match_len: u8) usize {
        if (match_len >= 8) return 2;
        if (match_len >= 4) return 1;
        return 0;
    }

    /// Returns true if an `S=4` Prompt-Lookup round has higher expected tokens/cost than `S=2` MTP.
    pub fn preferS4(self: *const ReflexController, match_len: u8, greedy: bool) bool {
        if (match_len < NgramLookup.MIN_MATCH) return false;
        if (self.backoff_tokens > 0) return false;
        const a = self.bucket_ema[bucketOf(match_len)];
        const a2 = a * a;
        const e4 = 1.0 + a + a2 + a2 * a;
        const rate4 = e4 / COST_S4_LOOKUP;

        // Under non-greedy sampling, S=2 incurs occasional slot-1 redraft overhead when tok1 != argmax.
        const redraft_pen: f32 = if (greedy) 0.0 else 0.18 * self.s2_ema * COST_DRAFT_EXTRA;
        const c2_eff = COST_S2_BASE + (1.0 - self.s2_ema) * COST_DRAFT_EXTRA + redraft_pen;
        const rate2 = (1.0 + self.s2_ema) / c2_eff;
        return rate4 > rate2 * HYSTERESIS;
    }

    pub fn observeS4(self: *ReflexController, match_len: u8, accepted_drafts: u32) void {
        const b = bucketOf(match_len);
        // Convert accepted_drafts (0..3) into an effective per-slot geometric acceptance sample.
        const sample: f32 = switch (accepted_drafts) {
            0 => 0.0,
            1 => 0.45,
            2 => 0.78,
            else => 1.0,
        };
        self.bucket_ema[b] = self.bucket_ema[b] * 0.80 + sample * 0.20;
        if (accepted_drafts == 0) {
            self.consec_s4_misses +|= 1;
            if (self.consec_s4_misses >= 2) {
                self.backoff_tokens = self.backoff_step;
                self.backoff_step = @min(@as(u16, 128), self.backoff_step * 2);
                self.consec_s4_misses = 0;
            }
        } else {
            self.consec_s4_misses = 0;
            if (accepted_drafts == 3) self.backoff_step = 16;
        }
    }

    pub fn observeS2(self: *ReflexController, accepted: bool, emitted_tokens: u32) void {
        const s: f32 = if (accepted) 1.0 else 0.0;
        self.s2_ema = self.s2_ema * 0.90 + s * 0.10;
        self.backoff_tokens -|= @intCast(@min(emitted_tokens, std.math.maxInt(u16)));
        // Gently mean-revert depressed bucket EMAs toward their priors once backoff expires so
        // a single unlucky S=4 miss earlier in a turn cannot permanently starve later verbatim spans.
        if (self.backoff_tokens == 0) {
            for (&self.bucket_ema, PRIOR_BUCKET_EMA) |*ema, prior| {
                if (ema.* < prior) {
                    ema.* = ema.* + (prior - ema.*) * 0.04;
                }
            }
        }
    }
};

fn canAttemptS4Lookup(st: anytype, p: anytype, em: anytype, anchor: u32) bool {
    if (!st.engine.supportsMultiVerifyS4()) return false;
    if (em.think_budget.shouldForceClose(em.parser.curState())) return false;
    // Skip S=4 when fewer than 3 output tokens remain or context cannot hold 4 slots.
    if (em.completion_tokens + 3 > p.max_tokens) return false;
    const pos0 = st.engine.curPos();
    if (pos0 + 4 > st.engine.maxCtx()) return false;
    if (st.engine.crossesSplitBucket(4)) return false;
    // Skip the 3-token boundary window crossing DSA_TOPK (sparse attention transition).
    const bound = st.engine.s4BoundaryPos();
    if (bound > 0 and pos0 < bound and pos0 + 4 > bound) return false;
    // Verify token history integrity (emit swallows append OOM).
    const hist = em.all_tokens.items;
    if (hist.len != @as(usize, pos0) + 1 or hist[hist.len - 1] != anchor) return false;
    return true;
}

/// Run the full decode loop for a request, dispatching cleanly across:
///   - Self-committing MTP backends (`Mistral5Nv`)
///   - Server-managed speculative backends (`Qwen4Nv`, `Qwen4Amd`, `Qwen4Agx`, `Mistral5Agx`)
///     with automatic `S=4` Prompt-Lookup + Reflex switching where supported
///   - Plain `S=1` decode (when MTP is disabled or sampling penalties are active)
pub fn runDecodeLoop(
    st: anytype,
    fd: i32,
    p: anytype,
    first_tok: u32,
    use_mtp: bool,
    think_end_tok: u32,
    em: anytype,
    rng: *std.Random.Xoshiro256,
) DecodeStats {
    if (em.stop_hit or em.completion_tokens >= p.max_tokens) return .{};

    // 1. Self-committing MTP adapter (Mistral5Nv handles acceptance/commit inside stepVerifyAndDraft).
    if (use_mtp and st.engine.hasSelfCommitMtp() and st.engine.canSelfCommitMtpDraft()) {
        return runSelfCommitMtpLoop(st, fd, p, first_tok, think_end_tok, em, rng);
    }

    // 2. Server-managed speculative loop (MTP S=2 + optional Zero-Weight Prompt-Lookup S=4 + Reflex).
    if (use_mtp and !st.engine.hasSelfCommitMtp()) {
        return runManagedSpecLoop(st, fd, p, first_tok, think_end_tok, em, rng);
    }

    // 3. Plain S=1 decode (no MTP or active sampling penalties).
    return runPlainS1Loop(st, fd, p, first_tok, think_end_tok, em, rng);
}

fn runSelfCommitMtpLoop(
    st: anytype,
    fd: i32,
    p: anytype,
    first_tok: u32,
    think_end_tok: u32,
    em: anytype,
    rng: *std.Random.Xoshiro256,
) DecodeStats {
    var stats: DecodeStats = .{};
    const m5_samp: ?sampler.SampleConfig = if (p.s_cfg.isGreedy()) null else p.s_cfg;
    var anchor = first_tok;
    var cur_draft: u32 = st.engine.mtpDraftInitial(anchor) catch {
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
        if (fallback_s1 or force_think_end or st.engine.curPos() + 2 > st.engine.maxCtx() or st.engine.curMtpPos() + 2 > st.engine.maxCtx()) {
            if (st.engine.curPos() >= st.engine.maxCtx()) break;
            const next_t = st.engine.stepSelfCommitS1(anchor, if (force_think_end) null else m5_samp, if (force_think_end) null else rng) catch {
                stats.decode_failed = true;
                break;
            };
            const emitted: u32 = if (force_think_end) blk_ft: {
                em.think_budget.forced_closed = true;
                fallback_s1 = true;
                break :blk_ft think_end_tok;
            } else next_t;
            anchor = emitted;
            _ = em.emit(emitted, false);
            continue;
        }
        const want_next = (em.completion_tokens + 1 < p.max_tokens);
        const vr = st.engine.stepSelfCommitMtp(anchor, cur_draft, m5_samp, rng, want_next) catch {
            stats.decode_failed = true;
            break;
        };
        stats.mtp_verify_steps += 1;
        _ = em.emit(vr.tok0, false);
        if (vr.accepted) {
            stats.mtp_accepted_drafts += 1;
            if (!em.stop_hit and em.completion_tokens < p.max_tokens) {
                const force_tok1 = em.think_budget.shouldForceClose(em.parser.curState());
                const tok1: u32 = if (force_tok1) blk_ft1: {
                    em.think_budget.forced_closed = true;
                    if (think_end_tok != vr.tok1) fallback_s1 = true;
                    break :blk_ft1 think_end_tok;
                } else vr.tok1;
                _ = em.emit(tok1, false);
                anchor = tok1;
            } else {
                anchor = vr.tok1;
            }
        } else {
            anchor = vr.tok0;
        }
        cur_draft = vr.next_draft;
    }
    return stats;
}

fn runManagedSpecLoop(
    st: anytype,
    fd: i32,
    p: anytype,
    first_tok: u32,
    think_end_tok: u32,
    em: anytype,
    rng: *std.Random.Xoshiro256,
) DecodeStats {
    var stats: DecodeStats = .{};
    var reflex: ReflexController = .{};
    var anchor = first_tok;
    var have_s2_draft = false;
    var cur_draft: u32 = 0;

    // Decide initial mode: if at a split-KV bucket edge, skip initial MTP draft so the loop
    // takes one S=1 step across the edge first; if S=4 Prompt-Lookup already matches, prime S=4.
    const init_match: ?NgramLookup.Match = if (canAttemptS4Lookup(st, p, em, anchor)) NgramLookup.lookup3(em.all_tokens.items) else null;
    if (init_match != null and reflex.preferS4(init_match.?.match_len, p.s_cfg.isGreedy())) {
        st.engine.ensurePrimedForS4(anchor) catch {
            stats.decode_failed = true;
            return stats;
        };
    } else if (!st.engine.crossesSplitBucket(2)) {
        cur_draft = st.engine.mtpDraftInitial(anchor) catch {
            stats.decode_failed = true;
            return stats;
        };
        have_s2_draft = true;
    }

    while (!stats.decode_failed and !em.stop_hit and !em.client_disconnected and em.completion_tokens < p.max_tokens and !g_stop_requested.load(.acquire)) {
        if (clientSocketClosed(fd)) {
            em.client_disconnected = true;
            break;
        }
        const force_think_end = em.think_budget.shouldForceClose(em.parser.curState());

        // Try S=4 Prompt-Lookup when not forced-closing, history matches, and Reflex prefers S=4.
        if (!force_think_end and canAttemptS4Lookup(st, p, em, anchor)) {
            if (NgramLookup.lookup3(em.all_tokens.items)) |m| {
                if (reflex.preferS4(m.match_len, p.s_cfg.isGreedy())) {
                    // Ensure State P is primed with exact `anchor` (handles any S=2 non-greedy mismatch).
                    st.engine.ensurePrimedForS4(anchor) catch {
                        stats.decode_failed = true;
                        break;
                    };
                    const pos0 = st.engine.curPos();
                    const s4_res = st.engine.stepVerifyS4(anchor, m.drafts) catch |err| switch (err) {
                        error.S4UmaUnavailable => null, // Clean UMA fallback to S=2 without poisoning!
                        else => {
                            stats.decode_failed = true;
                            break;
                        },
                    };
                    if (s4_res) |vr4| {
                        stats.s4_verify_steps += 1;
                        have_s2_draft = false;

                        // Interleaved exact verification & emission across slots 0..3.
                        // Build all needed distributions BEFORE commitS4 (commit zeroes valid_logit_slots).
                        var accepted: u32 = 0;
                        var bonus_tok: ?u32 = null;
                        for (0..4) |slot| {
                            if (em.stop_hit or em.client_disconnected or em.completion_tokens >= p.max_tokens) break;
                            const slot_force = em.think_budget.shouldForceClose(em.parser.curState());
                            if (slot_force) em.think_budget.forced_closed = true;

                            if (slot < 3) {
                                const d_tok = m.drafts[slot];
                                var slot_acc = false;
                                var rej_tok: u32 = vr4.toks[slot];
                                if (slot_force) {
                                    slot_acc = (d_tok == think_end_tok);
                                    rej_tok = think_end_tok;
                                } else if (p.s_cfg.isGreedy()) {
                                    slot_acc = (vr4.toks[slot] == d_tok);
                                    rej_tok = vr4.toks[slot];
                                } else {
                                    const dist = st.engine.buildDistForSlot(slot, p.s_cfg, null) catch {
                                        st.engine.markPoisoned();
                                        stats.decode_failed = true;
                                        break;
                                    };
                                    const p_acc = dist.probOf(d_tok);
                                    slot_acc = (p_acc >= 1.0) or (p_acc > 0.0 and rng.random().float(f32) < p_acc);
                                    if (!slot_acc) rej_tok = sampler.sampleExcluding(&dist, d_tok, rng);
                                }
                                if (slot_acc) {
                                    accepted += 1;
                                    _ = em.emit(d_tok, false);
                                    continue;
                                }
                                bonus_tok = rej_tok;
                                _ = em.emit(rej_tok, false);
                                break;
                            } else {
                                const b_tok: u32 = if (slot_force)
                                    think_end_tok
                                else if (p.s_cfg.isGreedy())
                                    vr4.toks[3]
                                else blk_s3: {
                                    const dist3 = st.engine.buildDistForSlot(3, p.s_cfg, null) catch {
                                        st.engine.markPoisoned();
                                        stats.decode_failed = true;
                                        break;
                                    };
                                    break :blk_s3 dist3.sample(rng);
                                };
                                bonus_tok = b_tok;
                                _ = em.emit(b_tok, false);
                                break;
                            }
                        }

                        if (stats.decode_failed) break;
                        stats.s4_accepted_drafts += accepted;
                        reflex.observeS4(m.match_len, accepted);

                        // NEVER abandon an in-flight S=4 verify: commit k = 1 + accepted (or k = accepted if stopped on draft).
                        const k: u32 = if (bonus_tok != null) (1 + accepted) else @max(@as(u32, 1), accepted);
                        const obs_cnt: u32 = k - 1;
                        const done_now = em.stop_hit or em.client_disconnected or em.completion_tokens >= p.max_tokens or g_stop_requested.load(.acquire);

                        // Pick next action BEFORE committing (CPU-only N-gram check!).
                        var next_action: S4NextAction = .finish;
                        if (!done_now) {
                            const next_anchor = bonus_tok.?;
                            const next_pos = pos0 + k;
                            const next_can_s4 = st.engine.supportsMultiVerifyS4() and
                                !em.think_budget.shouldForceClose(em.parser.curState()) and
                                (em.completion_tokens + 3 <= p.max_tokens) and
                                (next_pos + 4 <= st.engine.maxCtx()) and
                                !st.engine.crossesSplitBucketAt(next_pos, 4) and
                                (st.engine.s4BoundaryPos() == 0 or !(next_pos < st.engine.s4BoundaryPos() and next_pos + 4 > st.engine.s4BoundaryPos())) and
                                (em.all_tokens.items.len == @as(usize, next_pos) + 1 and em.all_tokens.items[em.all_tokens.items.len - 1] == next_anchor);
                            const next_match = if (next_can_s4) NgramLookup.lookup3(em.all_tokens.items) else null;
                            if (next_match != null and reflex.preferS4(next_match.?.match_len, p.s_cfg.isGreedy())) {
                                next_action = .observe;
                            } else if (next_pos + 2 <= st.engine.maxCtx() and !st.engine.crossesSplitBucketAt(next_pos, 2)) {
                                next_action = .draft1;
                            } else {
                                next_action = .finish;
                            }
                        }

                        const d_next = st.engine.commitS4(pos0, k, m.drafts[0..obs_cnt], bonus_tok orelse 0, next_action) catch {
                            stats.decode_failed = true;
                            break;
                        };
                        if (bonus_tok) |bt| anchor = bt;
                        if (next_action == .draft1) {
                            cur_draft = d_next;
                            have_s2_draft = true;
                        } else {
                            have_s2_draft = false;
                        }
                        continue;
                    }
                }
            }
        }

        // Context-edge S=1 tail step (fewer than 2 context slots left) or Qwen4 split-KV bucket edge
        // (row 0 and row 1 would otherwise use different split counts than S=1).
        const at_ctx_tail = (st.engine.curPos() + 2 > st.engine.maxCtx() or st.engine.curMtpPos() + 2 > st.engine.maxCtx());
        const at_split_edge = !at_ctx_tail and st.engine.crossesSplitBucket(2);
        if (at_ctx_tail or at_split_edge) {
            if (st.engine.curPos() >= st.engine.maxCtx()) break;
            st.engine.rewindMtpToTail();
            const r = st.engine.stepOneTrackedMtp(anchor) catch {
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
            if (at_ctx_tail) break;
            anchor = next_t;
            have_s2_draft = false;
            continue;
        }

        // Ensure we have a valid S=2 MTP draft for `anchor`.
        if (!have_s2_draft) {
            st.engine.rewindMtpToTail();
            cur_draft = st.engine.mtpDraftInitial(anchor) catch {
                stats.decode_failed = true;
                break;
            };
            have_s2_draft = true;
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
            var emitted_cnt: u32 = 1;
            if (!em.stop_hit and em.completion_tokens < p.max_tokens) {
                const force_tok1 = em.think_budget.shouldForceClose(em.parser.curState());
                const tok1: u32 = if (force_tok1) blk_ft1: {
                    em.think_budget.forced_closed = true;
                    break :blk_ft1 think_end_tok;
                } else if (p.s_cfg.isGreedy()) vr.tok1 else blk_t1: {
                    const p1 = st.engine.buildDistForSlot(1, p.s_cfg, null) catch {
                        stats.decode_failed = true;
                        break;
                    };
                    break :blk_t1 p1.sample(rng);
                };
                _ = em.emit(tok1, false);
                emitted_cnt = 2;
                anchor = tok1;
                if (!em.stop_hit and em.completion_tokens < p.max_tokens) {
                    cur_draft = if (tok1 == vr.tok1)
                        vr.spec_next_draft
                    else
                        (st.engine.mtpRedraftSlot1(pos0 + 1, tok1) catch {
                            stats.decode_failed = true;
                            break;
                        });
                    have_s2_draft = true;
                }
            }
            reflex.observeS2(true, emitted_cnt);
        } else {
            _ = em.emit(bonus_tok, false);
            reflex.observeS2(false, 1);
            const want_more = !em.stop_hit and em.completion_tokens < p.max_tokens;
            cur_draft = st.engine.mtpRollbackAndDraft(pos0, bonus_tok, want_more) catch {
                stats.decode_failed = true;
                break;
            };
            have_s2_draft = want_more;
            anchor = bonus_tok;
        }
    }

    // Rewind State P -> State R on clean completion so `saveTurnEnd` always captures an MTP-ready snapshot!
    if (!stats.decode_failed) {
        st.engine.rewindMtpToTail();
    }
    return stats;
}

fn runPlainS1Loop(
    st: anytype,
    fd: i32,
    p: anytype,
    first_tok: u32,
    think_end_tok: u32,
    em: anytype,
    rng: *std.Random.Xoshiro256,
) DecodeStats {
    var stats: DecodeStats = .{};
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

test "NgramLookup finds longest recent match, breaks ties by recency, and handles cyclic tails" {
    // No match on short or unique history
    try std.testing.expect(NgramLookup.lookup3(&.{ 1, 2, 3 }) == null);
    try std.testing.expect(NgramLookup.lookup3(&.{ 1, 2, 3, 4, 5, 6 }) == null);

    // Exact 3-gram match with two occurrences -> must prefer the MOST RECENT one!
    const h1 = [_]u32{ 10, 20, 30, 100, 101, 102, 99, 10, 20, 30, 200, 201, 202, 88, 10, 20, 30 };
    const m1 = NgramLookup.lookup3(&h1).?;
    try std.testing.expectEqual(@as(u8, 3), m1.match_len);
    try std.testing.expectEqual([3]u32{ 200, 201, 202 }, m1.drafts);

    // Longer 5-gram beats shorter 3-gram even if 3-gram is more recent
    const h2 = [_]u32{ 1, 2, 3, 4, 5, 500, 501, 502, 99, 3, 4, 5, 600, 601, 602, 77, 1, 2, 3, 4, 5 };
    const m2 = NgramLookup.lookup3(&h2).?;
    try std.testing.expectEqual(@as(u8, 5), m2.match_len);
    try std.testing.expectEqual([3]u32{ 500, 501, 502 }, m2.drafts);

    // Cyclic extension when match is right next to the tail (short repeating loop: A B C A B C)
    const h3 = [_]u32{ 7, 8, 9, 42, 7, 8, 9 };
    const m3 = NgramLookup.lookup3(&h3).?;
    try std.testing.expectEqual(@as(u8, 3), m3.match_len);
    try std.testing.expectEqual([3]u32{ 42, 7, 8 }, m3.drafts);

    // Early stop at >= 8 tokens across a large 10K history (exercises @Vector(8, u32) path)
    const alloc = std.testing.allocator;
    const big = try alloc.alloc(u32, 10020);
    defer alloc.free(big);
    for (big, 0..) |*t, i| t.* = @intCast(1000 + i);
    // Insert a 10-token pattern at index 4000 and repeat it at the end
    for (0..10) |k| big[4000 + k] = @intCast(50 + k);
    big[4010] = 9001;
    big[4011] = 9002;
    big[4012] = 9003;
    for (0..10) |k| big[big.len - 10 + k] = @intCast(50 + k);
    const mb = NgramLookup.lookup3(big).?;
    try std.testing.expectEqual(@as(u8, NgramLookup.EARLY_STOP_MATCH), mb.match_len);
    try std.testing.expectEqual([3]u32{ 9001, 9002, 9003 }, mb.drafts);
}

test "ReflexController prefers S=4 on strong matches, backs off on double miss, and resets on full accept" {
    var r: ReflexController = .{};
    // Initial EMAs: len=8 (0.85) should clearly beat S=2 (0.72), len=3 (0.55) should not under greedy!
    try std.testing.expect(r.preferS4(8, true));
    try std.testing.expect(r.preferS4(5, true));
    try std.testing.expect(!r.preferS4(3, true));
    try std.testing.expect(!r.preferS4(2, true));

    // Two consecutive zero-accept lookup rounds trigger 16-token backoff
    r.observeS4(8, 0);
    try std.testing.expectEqual(@as(u16, 0), r.backoff_tokens);
    r.observeS4(8, 0);
    try std.testing.expectEqual(@as(u16, 16), r.backoff_tokens);
    try std.testing.expectEqual(@as(u16, 32), r.backoff_step);
    try std.testing.expect(!r.preferS4(8, true));

    // Stepping S=2 drains the backoff window and gently mean-reverts depressed bucket EMAs
    // back toward their priors so a single miss never permanently starves later verbatim spans!
    for (0..40) |_| {
        r.observeS2(true, 2);
        r.observeS2(false, 2);
    }
    try std.testing.expectEqual(@as(u16, 0), r.backoff_tokens);
    // Automatic recovery without manually calling observeS4!
    try std.testing.expect(r.preferS4(8, true));

    // Full accepts (3 drafts) reset backoff step back to 16
    r.observeS4(8, 3);
    try std.testing.expectEqual(@as(u16, 16), r.backoff_step);
    try std.testing.expect(r.preferS4(8, true));
}

test "ThinkingBudget parity: S=2 MTP, S=4 lookup, and self-commit MTP match S=1 at hard & soft caps" {
    const cache_mod = @import("cache.zig");
    const chat_mod = @import("../chat_template.zig");
    const q4c = @import("../models/qwen4_common.zig");
    const alloc = std.testing.allocator;

    const THINK_END: u32 = 999;
    const SENT_END: u32 = 40; // decodes to "." (sentence boundary for soft limit)
    const Mode = enum { plain_s1, managed_s2, managed_s4, self_commit };

    const FakeEngine = struct {
        mode: Mode,
        pos: u32 = 0,
        mtp_pos: u32 = 0,
        max_ctx: u32 = 65536,
        redraft_calls: u32 = 0,
        s4_calls: u32 = 0,
        s1_tracked_calls: u32 = 0,
        in_answer: bool = false,
        pending_pos0: u32 = 0,
        pending_ans_after0: bool = false,
        pending_ans_after1: bool = false,
        sent_at_pos: u32 = 0, // if > 0, emit SENT_END at this pos to test soft-limit boundary
        enforce_split_edges: bool = false,
        use_8_buckets: bool = false,
        rewind_to_pos_minus_1: bool = false,
        force_bad_draft_at: u32 = 0, // if > 0, mtpDraftInitial returns a wrong draft at this pos
        diverge_at_pos: u32 = 0, // if > 0, predict returns a non-pattern token at this pos (forces S=4 reject)
        last_s4_k: u32 = 0,
        last_s4_action: S4NextAction = .finish,

        fn predict(self: *const @This(), p: u32, tok: u32, ans_state: bool) struct { next: u32, next_ans: bool } {
            const now_ans = ans_state or (tok == THINK_END);
            if (now_ans) return .{ .next = 500 + (p % 1000), .next_ans = true };
            if (self.sent_at_pos != 0 and p == self.sent_at_pos) return .{ .next = SENT_END, .next_ans = false };
            if (self.diverge_at_pos != 0) {
                if (p == self.diverge_at_pos) return .{ .next = 777, .next_ans = false };
                return .{ .next = 10 + ((p + 1) % 8), .next_ans = false };
            }
            // Repeating 8-token reasoning pattern so NgramLookup S=4 matches and fires!
            return .{ .next = 10 + (p % 8), .next_ans = false };
        }

        pub fn hasSelfCommitMtp(self: *const @This()) bool {
            return self.mode == .self_commit;
        }
        pub fn canSelfCommitMtpDraft(self: *const @This()) bool {
            return self.mode == .self_commit;
        }
        pub fn supportsMultiVerifyS4(self: *const @This()) bool {
            return self.mode == .managed_s4;
        }
        pub fn s4BoundaryPos(_: *const @This()) u32 {
            return 0;
        }
        pub fn crossesSplitBucketAt(self: *const @This(), p: u32, S: u32) bool {
            if (!self.enforce_split_edges or S <= 1) return false;
            if (self.use_8_buckets) return q4c.splitBucket8(p) != q4c.splitBucket8(p +| (S - 1));
            return q4c.splitBucket6(p) != q4c.splitBucket6(p +| (S - 1));
        }
        pub fn crossesSplitBucket(self: *const @This(), S: u32) bool {
            return self.crossesSplitBucketAt(self.pos, S);
        }
        pub fn curPos(self: *const @This()) u32 {
            return self.pos;
        }
        pub fn curMtpPos(self: *const @This()) u32 {
            return self.mtp_pos;
        }
        pub fn maxCtx(self: *const @This()) u32 {
            return self.max_ctx;
        }
        pub fn markPoisoned(_: *@This()) void {}
        pub fn rewindMtpToTail(self: *@This()) void {
            self.mtp_pos = if (self.rewind_to_pos_minus_1 and self.pos > 0) self.pos - 1 else self.pos;
        }
        pub fn ensurePrimedForS4(_: *@This(), _: u32) !void {}
        pub fn buildDistForSlot(_: *@This(), _: usize, _: sampler.SampleConfig, _: anytype) !sampler.FilteredDist {
            return error.UnexpectedNonGreedy;
        }

        pub fn stepOnePlain(self: *@This(), tok: u32) !struct { next_tok: u32 } {
            const r = self.predict(self.pos, tok, self.in_answer);
            self.pos += 1;
            self.in_answer = r.next_ans;
            return .{ .next_tok = r.next };
        }
        pub fn stepOneTrackedMtp(self: *@This(), tok: u32) !struct { next_tok: u32 } {
            if (self.rewind_to_pos_minus_1 and self.pos > 0 and self.mtp_pos != self.pos - 1) return error.MtpStateDesync;
            self.s1_tracked_calls += 1;
            const r = try self.stepOnePlain(tok);
            self.mtp_pos = if (self.rewind_to_pos_minus_1) self.pos - 1 else self.pos;
            return .{ .next_tok = r.next_tok };
        }
        pub fn mtpDraftInitial(self: *@This(), anchor: u32) !u32 {
            if (self.rewind_to_pos_minus_1 and self.pos > 0 and self.mtp_pos != self.pos - 1) return error.MtpStateDesync;
            self.mtp_pos = self.pos;
            if (self.force_bad_draft_at != 0 and self.pos == self.force_bad_draft_at) return 888;
            return self.predict(self.pos, anchor, self.in_answer).next;
        }
        pub fn stepVerifyAndDraft(self: *@This(), anchor: u32, draft: u32) !struct { tok0: u32, tok1: u32, spec_next_draft: u32 } {
            if (self.crossesSplitBucket(2)) return error.CrossesSplitBucket;
            const r0 = self.predict(self.pos, anchor, self.in_answer);
            const r1 = self.predict(self.pos + 1, draft, r0.next_ans);
            const d_next = self.predict(self.pos + 2, r1.next, r1.next_ans).next;
            self.pending_pos0 = self.pos;
            self.pending_ans_after0 = r0.next_ans;
            self.pending_ans_after1 = r1.next_ans;
            return .{ .tok0 = r0.next, .tok1 = r1.next, .spec_next_draft = d_next };
        }
        pub fn commitFastAccept(self: *@This(), pos0: u32) void {
            std.debug.assert(pos0 == self.pending_pos0);
            self.pos = pos0 + 2;
            self.mtp_pos = pos0 + 2;
            self.in_answer = self.pending_ans_after1;
        }
        pub fn mtpRollbackAndDraft(self: *@This(), pos0: u32, bonus_tok: u32, _: bool) !u32 {
            std.debug.assert(pos0 == self.pending_pos0);
            self.pos = pos0 + 1;
            self.mtp_pos = pos0 + 1;
            self.in_answer = self.pending_ans_after0;
            return self.predict(self.pos, bonus_tok, self.in_answer).next;
        }
        pub fn mtpRedraftSlot1(self: *@This(), target: u32, tok1: u32) !u32 {
            std.debug.assert(target == self.pos - 1);
            self.redraft_calls += 1;
            return self.predict(self.pos, tok1, self.in_answer).next;
        }
        pub fn stepVerifyS4(self: *@This(), anchor: u32, drafts: [3]u32) error{ S4UmaUnavailable, Failed }!struct { toks: [4]u32 } {
            if (self.crossesSplitBucket(4)) return error.Failed;
            self.s4_calls += 1;
            var toks: [4]u32 = undefined;
            var ans = self.in_answer;
            var cur = anchor;
            for (0..4) |s| {
                const r = self.predict(self.pos + @as(u32, @intCast(s)), cur, ans);
                toks[s] = r.next;
                ans = r.next_ans;
                if (s < 3) cur = drafts[s];
            }
            return .{ .toks = toks };
        }
        pub fn commitS4(self: *@This(), pos0: u32, k: u32, obs: []const u32, bonus_tok: u32, next_action: S4NextAction) !u32 {
            self.last_s4_k = k;
            self.last_s4_action = next_action;
            var ans = self.in_answer;
            for (obs, 0..) |t, i| {
                ans = self.predict(pos0 + 1 + @as(u32, @intCast(i)), t, ans).next_ans;
            }
            self.pos = pos0 + k;
            self.mtp_pos = if (self.rewind_to_pos_minus_1 and next_action != .draft1) self.pos - 1 else self.pos;
            self.in_answer = ans;
            return if (next_action == .draft1) self.predict(self.pos, bonus_tok, self.in_answer).next else 0;
        }
        pub fn stepSelfCommitS1(self: *@This(), anchor: u32, _: anytype, _: anytype) !u32 {
            const r = try self.stepOnePlain(anchor);
            self.mtp_pos = self.pos;
            return r.next_tok;
        }
        pub fn stepSelfCommitMtp(self: *@This(), anchor: u32, draft: u32, _: anytype, _: anytype, _: bool) !struct { accepted: bool, tok0: u32, tok1: u32, next_draft: u32 } {
            const r0 = self.predict(self.pos, anchor, self.in_answer);
            if (r0.next == draft) {
                const r1 = self.predict(self.pos + 1, draft, r0.next_ans);
                self.pos += 2;
                self.mtp_pos = self.pos;
                self.in_answer = r1.next_ans;
                const dn = self.predict(self.pos, r1.next, self.in_answer).next;
                return .{ .accepted = true, .tok0 = r0.next, .tok1 = r1.next, .next_draft = dn };
            }
            self.pos += 1;
            self.mtp_pos = self.pos;
            self.in_answer = r0.next_ans;
            const dn = self.predict(self.pos, r0.next, self.in_answer).next;
            return .{ .accepted = false, .tok0 = r0.next, .tok1 = 0, .next_draft = dn };
        }
    };

    const FakeParser = struct {
        state: chat_mod.StreamState = .reasoning,
        pub fn curState(self: *const @This()) chat_mod.StreamState {
            return self.state;
        }
    };
    const FakeEmitter = struct {
        alloc: std.mem.Allocator,
        parser: FakeParser = .{},
        think_budget: cache_mod.ThinkingBudget,
        all_tokens: std.ArrayListUnmanaged(u32) = .empty,
        emitted: std.ArrayListUnmanaged(u32) = .empty,
        completion_tokens: u32 = 0,
        stop_hit: bool = false,
        client_disconnected: bool = false,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32) = null,

        pub fn deinit(self: *@This()) void {
            self.all_tokens.deinit(self.alloc);
            self.emitted.deinit(self.alloc);
        }
        pub fn emit(self: *@This(), tok: u32, _: bool) bool {
            self.all_tokens.append(self.alloc, tok) catch unreachable;
            self.emitted.append(self.alloc, tok) catch unreachable;
            self.completion_tokens += 1;
            if (tok == THINK_END) self.parser.state = .normal;
            const bytes: []const u8 = if (tok == SENT_END) "." else "a";
            self.think_budget.observeEmitted(tok, self.parser.state, bytes);
            return true;
        }
    };

    const Case = struct { budget: u32, max_tokens: u32, sent_at: u32 };
    const cases = [_]Case{
        .{ .budget = 2, .max_tokens = 16, .sent_at = 0 },
        .{ .budget = 3, .max_tokens = 16, .sent_at = 0 },
        .{ .budget = 16, .max_tokens = 32, .sent_at = 0 },
        .{ .budget = 17, .max_tokens = 32, .sent_at = 0 },
        // Soft limit at sentence boundary on accepted draft (budget=16 -> soft_limit=12; prompt=16, first_tok at pos 16 is tok #1, pos 27 is tok #12)
        .{ .budget = 16, .max_tokens = 32, .sent_at = 26 },
    };

    var total_redrafts: u32 = 0;
    var total_s4: u32 = 0;

    for (cases) |c| {
        var ref_toks: ?[]u32 = null;
        defer if (ref_toks) |rt| alloc.free(rt);

        for ([_]Mode{ .plain_s1, .managed_s2, .managed_s4, .self_commit }) |mode| {
            var eng: FakeEngine = .{ .mode = mode, .pos = 16, .mtp_pos = 16, .sent_at_pos = c.sent_at };
            var tb = cache_mod.ThinkingBudget.init(true, .high, c.max_tokens, c.budget);
            tb.think_end_tok = THINK_END;
            var em: FakeEmitter = .{ .alloc = alloc, .think_budget = tb };
            defer em.deinit();

            // Seed 16-token prompt matching the repeating 8-token pattern so S=4 lookup fires immediately.
            for (0..16) |i| try em.all_tokens.append(alloc, 10 + @as(u32, @intCast(i % 8)));
            const first_tok: u32 = 10;
            _ = em.emit(first_tok, false);

            var st = .{ .engine = &eng };
            const params = .{ .max_tokens = c.max_tokens, .s_cfg = sampler.SampleConfig{ .temperature = 0.0 } };
            var rng = std.Random.Xoshiro256.init(0x12345678);
            const ds = runDecodeLoop(&st, -1, params, first_tok, mode != .plain_s1, THINK_END, &em, &rng);
            try std.testing.expect(!ds.decode_failed);
            try std.testing.expectEqual(c.max_tokens, em.completion_tokens);
            try std.testing.expect(em.think_budget.forced_closed);

            if (mode == .plain_s1) {
                ref_toks = try alloc.dupe(u32, em.emitted.items);
            } else {
                try std.testing.expectEqualSlices(u32, ref_toks.?, em.emitted.items);
            }
            total_redrafts += eng.redraft_calls;
            total_s4 += eng.s4_calls;
        }
    }
    try std.testing.expect(total_redrafts > 0);
    try std.testing.expect(total_s4 > 0);

    // Split-KV bucket-edge parity: every Qwen4 splitBucket6 edge (255, 767, 2047, 8191, 32767)
    // must take a tracked S=1 step (never calling stepVerifyAndDraft or stepVerifyS4 across an edge),
    // both when starting before the edge and when starting directly on the edge.
    const edges = [_]u32{ 255, 767, 2047, 8191, 32767 };
    for (edges) |edge| {
        // `edge - 2` lands directly on `edge` after one S=2 accept; `edge` starts directly on it;
        // `edge - 1` tests S=4 suppression across the edge (254..257) while S=2 (254..255) stays in bucket 0.
        for ([_]u32{ edge - 2, edge - 1, edge }) |start_pos| {
            var ref_toks: ?[]u32 = null;
            defer if (ref_toks) |rt| alloc.free(rt);
            for ([_]Mode{ .plain_s1, .managed_s2, .managed_s4 }) |mode| {
                var eng: FakeEngine = .{
                    .mode = mode,
                    .pos = start_pos,
                    .mtp_pos = start_pos,
                    .max_ctx = edge + 64,
                    .enforce_split_edges = true,
                };
                var em: FakeEmitter = .{ .alloc = alloc, .think_budget = .{} };
                defer em.deinit();
                // Populate history of length `start_pos` with repeating 8-grams so S=4 triggers around the edge.
                try em.all_tokens.ensureTotalCapacity(alloc, start_pos + 16);
                for (0..start_pos) |i| em.all_tokens.appendAssumeCapacity(10 + @as(u32, @intCast(i % 8)));
                const first_tok: u32 = 10 + (start_pos % 8);
                _ = em.emit(first_tok, false);

                var st = .{ .engine = &eng };
                const params = .{ .max_tokens = @as(u32, 12), .s_cfg = sampler.SampleConfig{ .temperature = 0.0 } };
                var rng = std.Random.Xoshiro256.init(0x5eed0001);
                const ds = runDecodeLoop(&st, -1, params, first_tok, mode != .plain_s1, THINK_END, &em, &rng);
                try std.testing.expect(!ds.decode_failed);
                try std.testing.expectEqual(@as(u32, 12), em.completion_tokens);
                if (mode == .plain_s1) {
                    ref_toks = try alloc.dupe(u32, em.emitted.items);
                } else {
                    const expect_s1: u32 = if (start_pos == edge - 1) 0 else 1;
                    try std.testing.expectEqual(expect_s1, eng.s1_tracked_calls);
                    try std.testing.expectEqualSlices(u32, ref_toks.?, em.emitted.items);
                }
            }
        }
    }

    // AGX/Xe rewind-to-(pos-1) edge transitions:
    // (a) Rejection at pos=254 advances to 255 with mtp_pos=255 -> must rewind to 254, run tracked S=1 at 255, then redraft.
    // (b) S=4 at pos=252 with mismatch at 254 commits k=3 rows (pos=255, next_action=.finish) -> tracked S=1 at 255.
    {
        var ref_254: ?[]u32 = null;
        defer if (ref_254) |rt| alloc.free(rt);
        for ([_]Mode{ .plain_s1, .managed_s2 }) |mode| {
            var eng: FakeEngine = .{
                .mode = mode,
                .pos = 254,
                .mtp_pos = 253,
                .max_ctx = 512,
                .enforce_split_edges = true,
                .use_8_buckets = true,
                .rewind_to_pos_minus_1 = true,
                .force_bad_draft_at = 254,
            };
            var em: FakeEmitter = .{ .alloc = alloc, .think_budget = .{} };
            defer em.deinit();
            try em.all_tokens.ensureTotalCapacity(alloc, 270);
            for (0..254) |i| em.all_tokens.appendAssumeCapacity(10 + @as(u32, @intCast(i % 8)));
            const first_tok: u32 = 10 + (254 % 8);
            _ = em.emit(first_tok, false);
            var st = .{ .engine = &eng };
            const params = .{ .max_tokens = @as(u32, 10), .s_cfg = sampler.SampleConfig{ .temperature = 0.0 } };
            var rng = std.Random.Xoshiro256.init(0x5eed0254);
            const ds = runDecodeLoop(&st, -1, params, first_tok, mode != .plain_s1, THINK_END, &em, &rng);
            try std.testing.expect(!ds.decode_failed);
            try std.testing.expectEqual(@as(u32, 10), em.completion_tokens);
            if (mode == .plain_s1) {
                ref_254 = try alloc.dupe(u32, em.emitted.items);
            } else {
                try std.testing.expectEqual(@as(u32, 1), eng.s1_tracked_calls);
                try std.testing.expectEqualSlices(u32, ref_254.?, em.emitted.items);
            }
        }

        var ref_252: ?[]u32 = null;
        defer if (ref_252) |rt| alloc.free(rt);
        for ([_]Mode{ .plain_s1, .managed_s4 }) |mode| {
            var eng: FakeEngine = .{
                .mode = mode,
                .pos = 252,
                .mtp_pos = 251,
                .max_ctx = 512,
                .enforce_split_edges = true,
                .use_8_buckets = true,
                .rewind_to_pos_minus_1 = true,
                .diverge_at_pos = 254,
            };
            var em: FakeEmitter = .{ .alloc = alloc, .think_budget = .{} };
            defer em.deinit();
            try em.all_tokens.ensureTotalCapacity(alloc, 270);
            for (0..252) |i| em.all_tokens.appendAssumeCapacity(10 + @as(u32, @intCast(i % 8)));
            const first_tok: u32 = 10 + (252 % 8);
            _ = em.emit(first_tok, false);
            var st = .{ .engine = &eng };
            const params = .{ .max_tokens = @as(u32, 10), .s_cfg = sampler.SampleConfig{ .temperature = 0.0 } };
            var rng = std.Random.Xoshiro256.init(0x5eed0252);
            const ds = runDecodeLoop(&st, -1, params, first_tok, mode != .plain_s1, THINK_END, &em, &rng);
            try std.testing.expect(!ds.decode_failed);
            try std.testing.expectEqual(@as(u32, 10), em.completion_tokens);
            if (mode == .plain_s1) {
                ref_252 = try alloc.dupe(u32, em.emitted.items);
            } else {
                try std.testing.expect(eng.s4_calls >= 1);
                try std.testing.expectEqual(@as(u32, 3), eng.last_s4_k);
                try std.testing.expectEqual(S4NextAction.finish, eng.last_s4_action);
                try std.testing.expectEqual(@as(u32, 1), eng.s1_tracked_calls);
                try std.testing.expectEqualSlices(u32, ref_252.?, em.emitted.items);
            }
        }
    }
}
