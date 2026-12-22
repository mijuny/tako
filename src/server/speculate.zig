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
    // Skip S=4 when fewer than 3 output tokens remain or context cannot hold 4 slots.
    if (em.completion_tokens + 3 > p.max_tokens) return false;
    const pos0 = st.engine.curPos();
    if (pos0 + 4 > st.engine.maxCtx()) return false;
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

    // Decide initial mode: if S=4 Prompt-Lookup already matches at turn start, skip initial MTP draft!
    const init_match: ?NgramLookup.Match = if (canAttemptS4Lookup(st, p, em, anchor)) NgramLookup.lookup3(em.all_tokens.items) else null;
    if (init_match != null and reflex.preferS4(init_match.?.match_len, p.s_cfg.isGreedy())) {
        st.engine.ensurePrimedForS4(anchor) catch {
            stats.decode_failed = true;
            return stats;
        };
    } else {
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
                                (st.engine.s4BoundaryPos() == 0 or !(next_pos < st.engine.s4BoundaryPos() and next_pos + 4 > st.engine.s4BoundaryPos())) and
                                (em.all_tokens.items.len == @as(usize, next_pos) + 1 and em.all_tokens.items[em.all_tokens.items.len - 1] == next_anchor);
                            const next_match = if (next_can_s4) NgramLookup.lookup3(em.all_tokens.items) else null;
                            if (next_match != null and reflex.preferS4(next_match.?.match_len, p.s_cfg.isGreedy())) {
                                next_action = .observe;
                            } else if (next_pos + 2 <= st.engine.maxCtx()) {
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

        // Context-edge S=1 tail step (fewer than 2 context slots left).
        if (st.engine.curPos() + 2 > st.engine.maxCtx() or st.engine.curMtpPos() + 2 > st.engine.maxCtx()) {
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
            break;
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
                const tok1: u32 = if (p.s_cfg.isGreedy()) vr.tok1 else blk_t1: {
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
