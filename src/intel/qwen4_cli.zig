//! Bare-Metal Intel Xe3 (`xe` DRM, Arc B390 / Panther Lake) Qwen4-35B-A3B CLI.
//!
//! Provides `xe-qwen4-gen`:
//!   - Greedy S=1 or S=2 MTP generation with prefill/decode tok/s telemetry
//!   - `--parity`: exact S=1 vs S=2 MTP greedy token-for-token parity verification
//!   - `--chat` / `--no-think`: Qwen4 ChatML formatting
//!   - Strict zero-leak checked teardown (`active_allocs=0 live_binds=0 active_syncobjs=0`)

const std = @import("std");
const xe_dev = @import("../hal/intel/xe_device.zig");
const qwen4_xe = @import("../models/qwen4_xe.zig");
const q4_sw = @import("../models/paged_kv/qwen4_weights.zig");
const xe_common = @import("../models/intel/xe_common.zig");
const tokenizer = @import("../tokenizer.zig");
const cli_args = @import("../cli_args.zig");

const nowNs = cli_args.nowNs;

fn printToken(allocator: std.mem.Allocator, tk: ?*const tokenizer.Tokenizer, tok: u32) void {
    const t = tk orelse return;
    const piece = t.decode(allocator, &.{tok}, false) catch return;
    defer allocator.free(piece);
    if (piece.len > 0) std.debug.print("{s}", .{piece});
}

fn runDecodeS1(
    allocator: std.mem.Allocator,
    model: *qwen4_xe.Qwen4Xe,
    prompt_ids: []const u32,
    max_tokens: u32,
    tk: ?*const tokenizer.Tokenizer,
    out_ids: *std.ArrayListUnmanaged(u32),
    out_logits: ?*std.ArrayListUnmanaged(f32),
) !struct { prefill_ns: i128, decode_ns: i128, dispatches: u32 } {
    try model.resetCache();
    const t_p0 = nowNs();
    const pre = try model.prefillBatch(prompt_ids, true);
    const t_p1 = nowNs();

    var cur_tok = pre.next_tok;
    var cur_logit = pre.max_logit;
    var last_disp = pre.dispatches;
    const t_d0 = nowNs();
    var emitted: u32 = 0;
    while (emitted < max_tokens) : (emitted += 1) {
        try out_ids.append(allocator, cur_tok);
        if (out_logits) |ol| try ol.append(allocator, cur_logit);
        printToken(allocator, tk, cur_tok);
        if (cur_tok == qwen4_xe.EOS_TOKEN_ID or cur_tok == 248046) break;
        if (emitted + 1 >= max_tokens or model.pos >= model.max_ctx) break;
        const r = try model.stepOne(cur_tok);
        cur_tok = r.next_tok;
        cur_logit = r.max_logit;
        last_disp = r.dispatches;
    }
    const t_d1 = nowNs();
    return .{
        .prefill_ns = t_p1 - t_p0,
        .decode_ns = t_d1 - t_d0,
        .dispatches = last_disp,
    };
}

fn runDecodeMtpS2(
    allocator: std.mem.Allocator,
    model: *qwen4_xe.Qwen4Xe,
    prompt_ids: []const u32,
    max_tokens: u32,
    tk: ?*const tokenizer.Tokenizer,
    out_ids: *std.ArrayListUnmanaged(u32),
    out_logits: ?*std.ArrayListUnmanaged(f32),
    trace_steps: bool,
) !struct { prefill_ns: i128, decode_ns: i128, accepts: u32, drafts: u32 } {
    try model.resetCache();
    const t_p0 = nowNs();
    const pre = try model.prefillForMtp(prompt_ids);
    const t_p1 = nowNs();

    var cur_tok = pre.next_tok;
    var accepts: u32 = 0;
    var drafts: u32 = 0;
    const t_d0 = nowNs();
    var emitted: u32 = 0;

    if (max_tokens > 0) {
        try out_ids.append(allocator, cur_tok);
        if (out_logits) |ol| try ol.append(allocator, pre.max_logit);
        printToken(allocator, tk, cur_tok);
        emitted += 1;
    }
    if (emitted < max_tokens and cur_tok != qwen4_xe.EOS_TOKEN_ID and cur_tok != 248046 and model.pos < model.max_ctx) {
        var have_draft = false;
        var draft_tok: u32 = 0;
        while (emitted < max_tokens and model.pos + 2 <= model.max_ctx) {
            // Split-KV bucket edge: take one cached tracked S=1 step across the edge (matching server/speculate.zig).
            if (qwen4_xe.Qwen4Xe.crossesSplitBucket(model.pos, 2)) {
                model.rewindToTail();
                const r = try model.prefillForMtpChunk(&.{cur_tok}, true, null);
                try out_ids.append(allocator, r.next_tok);
                if (out_logits) |ol| try ol.append(allocator, r.max_logit);
                printToken(allocator, tk, r.next_tok);
                emitted += 1;
                cur_tok = r.next_tok;
                have_draft = false;
                if (cur_tok == qwen4_xe.EOS_TOKEN_ID or cur_tok == 248046 or emitted >= max_tokens) break;
                continue;
            }
            if (!have_draft) {
                draft_tok = try model.mtpDraftInitial(cur_tok);
                have_draft = true;
            }
            const pos0 = model.pos;
            const vr = try model.stepVerifyAndDraft(cur_tok, draft_tok);
            drafts += 1;
            const tok0 = vr.tok0;
            if (trace_steps and drafts <= 6) {
                std.debug.print("\n  [mtp step {d}] pos0={d} anchor={d} draft={d} -> tok0={d}({d:.3}) tok1={d}({d:.3}) acc={}\n", .{
                    drafts, pos0, cur_tok, draft_tok, tok0, vr.logit0, vr.tok1, vr.logit1, tok0 == draft_tok,
                });
            }
            try out_ids.append(allocator, tok0);
            if (out_logits) |ol| try ol.append(allocator, vr.logit0);
            printToken(allocator, tk, tok0);
            emitted += 1;
            if (tok0 == qwen4_xe.EOS_TOKEN_ID or tok0 == 248046 or emitted >= max_tokens) {
                if (tok0 == draft_tok) {
                    model.commitFastAccept(pos0);
                } else {
                    _ = try model.mtpRollbackAndDraft(pos0, tok0, false);
                }
                cur_tok = tok0;
                break;
            }
            if (tok0 == draft_tok) {
                accepts += 1;
                model.commitFastAccept(pos0);
                const tok1 = vr.tok1;
                try out_ids.append(allocator, tok1);
                if (out_logits) |ol| try ol.append(allocator, vr.logit1);
                printToken(allocator, tk, tok1);
                emitted += 1;
                cur_tok = tok1;
                if (tok1 == qwen4_xe.EOS_TOKEN_ID or tok1 == 248046 or emitted >= max_tokens) break;
                draft_tok = vr.spec_next_draft;
                have_draft = true;
            } else {
                const next_pos = pos0 + 1;
                const need_next = (emitted < max_tokens and next_pos + 2 <= model.max_ctx and !qwen4_xe.Qwen4Xe.crossesSplitBucket(next_pos, 2));
                draft_tok = try model.mtpRollbackAndDraft(pos0, tok0, need_next);
                have_draft = need_next;
                cur_tok = tok0;
            }
        }
        // Final single step when still generating and exactly one slot remains at context end.
        if (emitted < max_tokens and cur_tok != qwen4_xe.EOS_TOKEN_ID and cur_tok != 248046 and model.pos < model.max_ctx) {
            const r = try model.stepOne(cur_tok);
            try out_ids.append(allocator, r.next_tok);
            if (out_logits) |ol| try ol.append(allocator, r.max_logit);
            printToken(allocator, tk, r.next_tok);
            emitted += 1;
        }
    }
    const t_d1 = nowNs();
    return .{
        .prefill_ns = t_p1 - t_p0,
        .decode_ns = t_d1 - t_d0,
        .accepts = accepts,
        .drafts = drafts,
    };
}

fn dumpScratchU16(model: *const qwen4_xe.Qwen4Xe, off: u64, dst: []u16) void {
    const p = model.scratch_buf.hostSlice().?.ptr + @as(usize, @intCast(off));
    xe_common.clflushRange(p, dst.len * 2);
    const src: [*]const u16 = @ptrCast(@alignCast(p));
    @memcpy(dst, src[0..dst.len]);
}

fn countU16Diffs(a: []const u16, b: []const u16) usize {
    var n: usize = 0;
    for (a, b) |va, vb| {
        if (va != vb) n += 1;
    }
    return n;
}

const MtpKvRow = struct {
    k: [q4_sw.ATTN_NKV * q4_sw.ATTN_HD]u8,
    v: [q4_sw.ATTN_NKV * q4_sw.ATTN_HD]u8,
    ks: [q4_sw.ATTN_NKV]u32,
    vs: [q4_sw.ATTN_NKV]u32,
};

fn readMtpKvRow(model: *const qwen4_xe.Qwen4Xe, pos: u32) MtpKvRow {
    const m_kv = model.mtp_kv_buf.?.hostSlice().?;
    const mc = model.mtp_kv_cache;
    var row: MtpKvRow = undefined;
    for (0..q4_sw.ATTN_NKV) |h| {
        const k_off = @as(usize, @intCast(mc.k_off)) + (h * model.max_ctx + pos) * q4_sw.ATTN_HD;
        const v_off = @as(usize, @intCast(mc.v_off)) + (h * model.max_ctx + pos) * q4_sw.ATTN_HD;
        const ks_off = @as(usize, @intCast(mc.ks_off)) + (h * model.max_ctx + pos) * 4;
        const vs_off = @as(usize, @intCast(mc.vs_off)) + (h * model.max_ctx + pos) * 4;
        xe_common.clflushRange(m_kv.ptr + k_off, q4_sw.ATTN_HD);
        xe_common.clflushRange(m_kv.ptr + v_off, q4_sw.ATTN_HD);
        xe_common.clflushRange(m_kv.ptr + ks_off, 4);
        xe_common.clflushRange(m_kv.ptr + vs_off, 4);
        @memcpy(row.k[h * q4_sw.ATTN_HD .. (h + 1) * q4_sw.ATTN_HD], m_kv[k_off .. k_off + q4_sw.ATTN_HD]);
        @memcpy(row.v[h * q4_sw.ATTN_HD .. (h + 1) * q4_sw.ATTN_HD], m_kv[v_off .. v_off + q4_sw.ATTN_HD]);
        row.ks[h] = std.mem.readInt(u32, m_kv[ks_off..][0..4], .little);
        row.vs[h] = std.mem.readInt(u32, m_kv[vs_off..][0..4], .little);
    }
    return row;
}

fn diffMtpKvRow(a: MtpKvRow, b: MtpKvRow) struct { k: usize, v: usize, s: usize } {
    var kd: usize = 0;
    var vd: usize = 0;
    var sd: usize = 0;
    for (a.k, b.k) |x, y| if (x != y) {
        kd += 1;
    };
    for (a.v, b.v) |x, y| if (x != y) {
        vd += 1;
    };
    for (a.ks, b.ks) |x, y| if (x != y) {
        sd += 1;
    };
    for (a.vs, b.vs) |x, y| if (x != y) {
        sd += 1;
    };
    return .{ .k = kd, .v = vd, .s = sd };
}

/// Regression check for non-argmax S=2 draft acceptance + changed bonus (temperature > 0):
/// runs on a fixed interior prefix (`len <= 32`, strictly inside bucket 0 so edge-length
/// user prompts like 255/1023/4095 never trip `SplitBucketEdgeUnsupported`) and verifies
/// BOTH MTP KV rows (`pos0` and `pos0+1`, including K/V scales) and drafts match the
/// exact reference both before and after `mtpRedraftSlot1`.
fn runNonArgmaxMtpSeedParity(
    allocator: std.mem.Allocator,
    model: *qwen4_xe.Qwen4Xe,
    prompt_ids: []const u32,
) !void {
    const prefix = prompt_ids[0..@min(prompt_ids.len, 32)];
    if (model.mtp_kv_buf == null or prefix.len == 0 or prefix.len + 4 > model.max_ctx) return;
    try model.resetCache();
    const pre = try model.prefillForMtp(prefix);
    const pos0: u32 = model.pos;
    const anchor = pre.next_tok;
    var snap = try model.captureAgxPrefixSnapshot(allocator, prefix, true);
    defer snap.deinit(allocator);

    // Find target argmax0, pick a distinct valid draft token `non_argmax != argmax0`, and get argmax1.
    const r0 = try model.stepOne(anchor);
    const non_argmax: u32 = if (r0.next_tok == 13) 11 else 13;
    const r1 = try model.stepOne(non_argmax);
    const argmax1 = r1.next_tok;
    const changed_bonus: u32 = if (argmax1 == 17) 19 else 17;

    // Reference 1 (unchanged bonus): prefill [anchor, non_argmax] with MTP observe + draft from argmax1.
    try model.restoreAgxPrefixSnapshot(&snap);
    _ = try model.prefillForMtpChunk(&.{ anchor, non_argmax }, false, null);
    const ref_draft = try model.mtpDraftInitial(argmax1);
    const ref_row0 = readMtpKvRow(model, pos0);
    const ref_row1 = readMtpKvRow(model, pos0 + 1);

    // Reference 2 (changed bonus != argmax1): prefill [anchor, non_argmax] + draft from changed_bonus.
    try model.restoreAgxPrefixSnapshot(&snap);
    _ = try model.prefillForMtpChunk(&.{ anchor, non_argmax }, false, null);
    const ref_redraft = try model.mtpDraftInitial(changed_bonus);
    const ref_cb_row0 = readMtpKvRow(model, pos0);
    const ref_cb_row1 = readMtpKvRow(model, pos0 + 1);

    // Actual: prime MTP with anchor, run stepVerifyAndDraft(anchor, non_argmax), commitFastAccept!
    try model.restoreAgxPrefixSnapshot(&snap);
    _ = try model.mtpDraftInitial(anchor);
    const vr = try model.stepVerifyAndDraft(anchor, non_argmax);
    model.commitFastAccept(pos0);
    const d0 = diffMtpKvRow(readMtpKvRow(model, pos0), ref_row0);
    const d1 = diffMtpKvRow(readMtpKvRow(model, pos0 + 1), ref_row1);
    const ok1 = (vr.tok0 == r0.next_tok and vr.tok1 == argmax1 and vr.spec_next_draft == ref_draft and
        d0.k == 0 and d0.v == 0 and d0.s == 0 and d1.k == 0 and d1.v == 0 and d1.s == 0);
    std.debug.print("  [{s}] non-argmax S=2 MTP seed (draft={d} != tok0={d}, tok1={d}): row0(k={d} v={d} s={d}) row1(k={d} v={d} s={d}) draft={d} (ref={d})\n", .{
        if (ok1) "PASS" else "FAIL", non_argmax, vr.tok0, vr.tok1, d0.k, d0.v, d0.s, d1.k, d1.v, d1.s, vr.spec_next_draft, ref_draft,
    });

    // Actual changed-bonus redraft on top of non-argmax commit!
    const act_redraft = try model.mtpRedraftSlot1(pos0 + 1, changed_bonus);
    const cb0 = diffMtpKvRow(readMtpKvRow(model, pos0), ref_cb_row0);
    const cb1 = diffMtpKvRow(readMtpKvRow(model, pos0 + 1), ref_cb_row1);
    const ok2 = (act_redraft == ref_redraft and cb0.k == 0 and cb0.v == 0 and cb0.s == 0 and cb1.k == 0 and cb1.v == 0 and cb1.s == 0);
    std.debug.print("  [{s}] non-argmax S=2 + changed bonus redraft (bonus={d}): row0(k={d} v={d} s={d}) row1(k={d} v={d} s={d}) draft={d} (ref={d})\n", .{
        if (ok2) "PASS" else "FAIL", changed_bonus, cb0.k, cb0.v, cb0.s, cb1.k, cb1.v, cb1.s, act_redraft, ref_redraft,
    });
    if (!ok1 or !ok2) return error.MtpParityMismatch;
}

/// Bitwise S=1 vs S=2 vs S=4 parity check on hidden state (`sl.hyper`) and full-vocab logits
/// (`sl.logits_bf16`) inside every split bucket (up to 64K+ as `max_ctx` allows), both GDN
/// banks, `k=1..4` S=4 commits (including `k=4` MTP KV+scales vs 2x S=2), and the cached S=1
/// tracked-MTP crossing + `SplitBucketEdgeUnsupported` guard at bucket edges.
fn runBitwiseEdgeParity(
    allocator: std.mem.Allocator,
    model: *qwen4_xe.Qwen4Xe,
    tk: *const tokenizer.Tokenizer,
) !void {
    // Interior checkpoints inside every split bucket (no bucket edge crossed within 4 tokens).
    const all_checkpoints = [_]u32{ 250, 258, 1018, 1024, 4090, 4096, 8186, 8300, 16384, 32768, 65536 };
    var max_cp: u32 = 0;
    for (all_checkpoints) |cp| {
        if (cp + 5 <= model.max_ctx) max_cp = cp;
    }
    if (max_cp == 0) return;

    // Build a deterministic token stream of length `max_cp + 5`.
    const filler = "The quick brown fox jumps over the lazy dog while kernels verify exact bit parity across buckets. ";
    const unit = try tk.encode(allocator, filler, false);
    defer allocator.free(unit);
    var stream = try allocator.alloc(u32, max_cp + 5);
    defer allocator.free(stream);
    for (0..stream.len) |i| stream[i] = unit[i % unit.len];

    const s1_hyps = try allocator.alloc(u16, 4 * q4_sw.HC_DIM);
    defer allocator.free(s1_hyps);
    const s1_logs = try allocator.alloc(u16, 4 * q4_sw.VOCAB);
    defer allocator.free(s1_logs);
    const cmp_hyps = try allocator.alloc(u16, 4 * q4_sw.HC_DIM);
    defer allocator.free(cmp_hyps);
    const cmp_logs = try allocator.alloc(u16, 4 * q4_sw.VOCAB);
    defer allocator.free(cmp_logs);

    std.debug.print("\n--- Bitwise S=1 vs S=2 vs S=4 Bucket-Interior, Edge-Guard & Multi-Bank Parity ---\n", .{});
    try model.resetCache();
    var cur_len: u32 = 0;
    var total_failures: usize = 0;

    // Verify bucket-edge guard (`SplitBucketEdgeUnsupported`) at pos=253 (S=4) & pos=255 (S=2),
    // and cached tracked S=1 stepping across pos=255 -> S=2 at pos=256 matches S=1 bitwise!
    var snap256: ?qwen4_xe.AgxQwen4PrefixSnapshot = null;
    defer if (snap256) |*s| s.deinit(allocator);
    if (model.max_ctx >= 263) {
        _ = try model.prefillForMtpChunk(stream[0..253], false, null);
        cur_len = 253;
        var snap253 = try model.captureAgxPrefixSnapshot(allocator, stream[0..253], true);
        defer snap253.deinit(allocator);
        try model.ensurePrimedForS4(stream[253]);
        const s4_edge_rejected = if (model.stepVerifyS4(stream[253], .{ stream[254], stream[255], stream[256] })) |_| false else |err| err == error.SplitBucketEdgeUnsupported;

        try model.restoreAgxPrefixSnapshot(&snap253);
        _ = try model.prefillForMtpChunk(stream[253..255], false, null);
        cur_len = 255;
        var snap255 = try model.captureAgxPrefixSnapshot(allocator, stream[0..255], true);
        defer snap255.deinit(allocator);
        _ = try model.mtpDraftInitial(stream[255]);
        const s2_edge_rejected = if (model.stepVerifyAndDraft(stream[255], stream[256])) |_| false else |err| err == error.SplitBucketEdgeUnsupported;

        // Reference S=1 across pos=255, 256, 257
        try model.restoreAgxPrefixSnapshot(&snap255);
        var e_toks: [3]u32 = undefined;
        for (0..3) |s| {
            const sr = try model.stepOne(stream[255 + s]);
            e_toks[s] = sr.next_tok;
            dumpScratchU16(model, model.sl.hyper, s1_hyps[s * q4_sw.HC_DIM .. (s + 1) * q4_sw.HC_DIM]);
            dumpScratchU16(model, model.sl.logits_bf16, s1_logs[s * q4_sw.VOCAB .. (s + 1) * q4_sw.VOCAB]);
        }

        // Actual: cached tracked S=1 across edge pos=255, then S=2 at pos=256..257!
        try model.restoreAgxPrefixSnapshot(&snap255);
        const r_edge = try model.prefillForMtpChunk(&.{stream[255]}, true, null);
        dumpScratchU16(model, model.sl.hyper, cmp_hyps[0..q4_sw.HC_DIM]);
        dumpScratchU16(model, model.sl.logits_bf16, cmp_logs[0..q4_sw.VOCAB]);
        const edge_h = countU16Diffs(s1_hyps[0..q4_sw.HC_DIM], cmp_hyps[0..q4_sw.HC_DIM]);
        const edge_l = countU16Diffs(s1_logs[0..q4_sw.VOCAB], cmp_logs[0..q4_sw.VOCAB]);
        _ = try model.mtpDraftInitial(stream[256]);
        const vr_after = try model.stepVerifyAndDraft(stream[256], stream[257]);
        dumpScratchU16(model, model.sl.mtp_hidden_in, cmp_hyps[0 .. 2 * q4_sw.HC_DIM]);
        dumpScratchU16(model, model.sl.logits_bf16, cmp_logs[0 .. 2 * q4_sw.VOCAB]);
        const post_h = countU16Diffs(s1_hyps[q4_sw.HC_DIM .. 3 * q4_sw.HC_DIM], cmp_hyps[0 .. 2 * q4_sw.HC_DIM]);
        const post_l = countU16Diffs(s1_logs[q4_sw.VOCAB .. 3 * q4_sw.VOCAB], cmp_logs[0 .. 2 * q4_sw.VOCAB]);

        const edge_ok = (s4_edge_rejected and s2_edge_rejected and r_edge.next_tok == e_toks[0] and
            vr_after.tok0 == e_toks[1] and vr_after.tok1 == e_toks[2] and
            edge_h == 0 and edge_l == 0 and post_h == 0 and post_l == 0);
        if (!edge_ok) total_failures += 1;
        std.debug.print("  [{s}] edge pos=255 guard (S=2:{}, S=4:{}) + tracked S=1->S=2: edge(h={d} l={d}) post(h={d} l={d})\n", .{
            if (edge_ok) "PASS" else "FAIL", s2_edge_rejected, s4_edge_rejected, edge_h, edge_l, post_h, post_l,
        });
        try model.resetCache();
        cur_len = 0;
    }

    for (all_checkpoints) |cp| {
        if (cp + 5 > model.max_ctx) break;
        if (cp == 258 and cur_len < 256) {
            _ = try model.prefillForMtpChunk(stream[cur_len..256], false, null);
            cur_len = 256;
            snap256 = try model.captureAgxPrefixSnapshot(allocator, stream[0..256], true);
        }
        if (cp > cur_len) {
            _ = try model.prefillForMtpChunk(stream[cur_len..cp], false, null);
            cur_len = cp;
        }
        var snap = try model.captureAgxPrefixSnapshot(allocator, stream[0..cp], true);
        defer snap.deinit(allocator);

        const probe = [4]u32{ stream[cp], stream[cp + 1], stream[cp + 2], stream[cp + 3] };

        // 1. Reference S=1 x4
        try model.restoreAgxPrefixSnapshot(&snap);
        var s1_toks: [4]u32 = undefined;
        for (0..4) |s| {
            const sr = try model.stepOne(probe[s]);
            s1_toks[s] = sr.next_tok;
            dumpScratchU16(model, model.sl.hyper, s1_hyps[s * q4_sw.HC_DIM .. (s + 1) * q4_sw.HC_DIM]);
            dumpScratchU16(model, model.sl.logits_bf16, s1_logs[s * q4_sw.VOCAB .. (s + 1) * q4_sw.VOCAB]);
        }

        // 2. S=2 MTP verify
        try model.restoreAgxPrefixSnapshot(&snap);
        _ = try model.mtpDraftInitial(probe[0]);
        const vr2 = try model.stepVerifyAndDraft(probe[0], probe[1]);
        dumpScratchU16(model, model.sl.mtp_hidden_in, cmp_hyps[0 .. 2 * q4_sw.HC_DIM]);
        dumpScratchU16(model, model.sl.logits_bf16, cmp_logs[0 .. 2 * q4_sw.VOCAB]);
        const s2_hyp_diff = countU16Diffs(s1_hyps[0 .. 2 * q4_sw.HC_DIM], cmp_hyps[0 .. 2 * q4_sw.HC_DIM]);
        const s2_log_diff = countU16Diffs(s1_logs[0 .. 2 * q4_sw.VOCAB], cmp_logs[0 .. 2 * q4_sw.VOCAB]);
        const s2_tok_ok = (vr2.tok0 == s1_toks[0] and vr2.tok1 == s1_toks[1]);

        // 3. S=4 verify
        try model.restoreAgxPrefixSnapshot(&snap);
        try model.ensurePrimedForS4(probe[0]);
        const vr4 = try model.stepVerifyS4(probe[0], .{ probe[1], probe[2], probe[3] });
        dumpScratchU16(model, model.sl.mtp_hidden_in, cmp_hyps[0 .. 4 * q4_sw.HC_DIM]);
        dumpScratchU16(model, model.sl.logits_bf16, cmp_logs[0 .. 4 * q4_sw.VOCAB]);
        const s4_hyp_diff = countU16Diffs(s1_hyps, cmp_hyps);
        const s4_log_diff = countU16Diffs(s1_logs, cmp_logs);
        const s4_tok_ok = (vr4.toks[0] == s1_toks[0] and vr4.toks[1] == s1_toks[1] and vr4.toks[2] == s1_toks[2] and vr4.toks[3] == s1_toks[3]);

        // 4. At interior pos=258 (bk=1) exercise S=4 k=1..4 commits on BOTH GDN banks (0 and 1):
        //    - k=1..3 rollback matches S=1 slot k bitwise on both banks
        //    - k=4 fast-flip matches S=1 at pos=262 bitwise AND all 4 MTP KV rows (+scales) + draft match 2x S=2!
        var rb_ok = true;
        if (cp == 258 and snap256 != null) {
            const bonus4 = s1_toks[3];
            const ref5_hyp = try allocator.alloc(u16, q4_sw.HC_DIM);
            defer allocator.free(ref5_hyp);
            const ref5_log = try allocator.alloc(u16, q4_sw.VOCAB);
            defer allocator.free(ref5_log);
            try model.restoreAgxPrefixSnapshot(&snap);
            for (0..4) |s| _ = try model.stepOne(probe[s]);
            const sr5_ref = try model.stepOne(bonus4);
            dumpScratchU16(model, model.sl.hyper, ref5_hyp);
            dumpScratchU16(model, model.sl.logits_bf16, ref5_log);

            // Reference 2x S=2 MTP rows (258..261) + draft for k=4 predictor parity
            try model.restoreAgxPrefixSnapshot(&snap);
            _ = try model.mtpDraftInitial(probe[0]);
            _ = try model.stepVerifyAndDraft(probe[0], probe[1]);
            model.commitFastAccept(258);
            _ = try model.mtpRedraftSlot1(259, probe[2]);
            _ = try model.stepVerifyAndDraft(probe[2], probe[3]);
            model.commitFastAccept(260);
            const ref_draft4 = try model.mtpRedraftSlot1(261, bonus4);
            var ref_mtp4: [4]MtpKvRow = undefined;
            for (0..4) |r| ref_mtp4[r] = readMtpKvRow(model, cp + @as(u32, @intCast(r)));

            for ([_]u1{ 0, 1 }) |want_bank| {
                for (1..5) |k_u| {
                    const k: u32 = @intCast(k_u);
                    if (want_bank == 0) {
                        try model.restoreAgxPrefixSnapshot(&snap);
                        try model.ensurePrimedForS4(probe[0]);
                    } else {
                        try model.restoreAgxPrefixSnapshot(&snap256.?);
                        _ = try model.mtpDraftInitial(stream[256]);
                        _ = try model.stepVerifyAndDraft(stream[256], stream[257]);
                        model.commitFastAccept(256);
                        _ = try model.mtpRedraftSlot1(257, probe[0]);
                    }
                    if (model.gdn_state_buf_idx != want_bank) {
                        rb_ok = false;
                        continue;
                    }
                    const vr_b = try model.stepVerifyS4(probe[0], .{ probe[1], probe[2], probe[3] });
                    if (vr_b.toks[0] != s1_toks[0] or vr_b.toks[3] != s1_toks[3]) rb_ok = false;
                    const bonus_k = if (k < 4) probe[k] else bonus4;
                    const s4_draft = try model.commitS4(cp, k, probe[1..k], bonus_k, .draft1);
                    const exp_bank: u1 = if (k == 4) (want_bank ^ 1) else want_bank;
                    if (model.gdn_state_buf_idx != exp_bank) rb_ok = false;

                    var mtp_diffs: usize = 0;
                    if (k == 4) {
                        if (s4_draft != ref_draft4) mtp_diffs += 1;
                        for (0..4) |r| {
                            const d = diffMtpKvRow(readMtpKvRow(model, cp + @as(u32, @intCast(r))), ref_mtp4[r]);
                            mtp_diffs += d.k + d.v + d.s;
                        }
                    }

                    const sr_next = try model.stepOne(bonus_k);
                    dumpScratchU16(model, model.sl.hyper, cmp_hyps[0..q4_sw.HC_DIM]);
                    dumpScratchU16(model, model.sl.logits_bf16, cmp_logs[0..q4_sw.VOCAB]);
                    const want_h = if (k < 4) s1_hyps[k * q4_sw.HC_DIM .. (k + 1) * q4_sw.HC_DIM] else ref5_hyp;
                    const want_l = if (k < 4) s1_logs[k * q4_sw.VOCAB .. (k + 1) * q4_sw.VOCAB] else ref5_log;
                    const want_t = if (k < 4) s1_toks[k] else sr5_ref.next_tok;
                    const rb_h = countU16Diffs(want_h, cmp_hyps[0..q4_sw.HC_DIM]);
                    const rb_l = countU16Diffs(want_l, cmp_logs[0..q4_sw.VOCAB]);
                    const step_ok = (sr_next.next_tok == want_t and rb_h == 0 and rb_l == 0 and mtp_diffs == 0);
                    if (!step_ok) {
                        rb_ok = false;
                        std.debug.print("  [FAIL] pos=258 bank={d} k={d}: hyp_diff={d} log_diff={d} mtp_diff={d}\n", .{
                            want_bank, k, rb_h, rb_l, mtp_diffs,
                        });
                    }
                }
            }
            std.debug.print("  [{s}] pos=258 S=4 commits k=1..4 x bank={{0,1}} + k=4 MTP KV/scales vs 2xS=2\n", .{
                if (rb_ok) "PASS" else "FAIL",
            });
        }

        const ok = (s2_hyp_diff == 0 and s2_log_diff == 0 and s2_tok_ok and s4_hyp_diff == 0 and s4_log_diff == 0 and s4_tok_ok and rb_ok);
        if (!ok) total_failures += 1;
        std.debug.print("  [{s}] pos={d:<5} bk={d} | S=2 hyp={d} log={d} | S=4 hyp={d} log={d}\n", .{
            if (ok) "PASS" else "FAIL",
            cp,
            qwen4_xe.Qwen4Xe.splitBucket(cp),
            s2_hyp_diff,
            s2_log_diff,
            s4_hyp_diff,
            s4_log_diff,
        });

        // Restore snapshot at `cp` so the next checkpoint continues progressively from exact MTP state.
        try model.restoreAgxPrefixSnapshot(&snap);
    }

    if (total_failures != 0) return error.MtpParityMismatch;
}

pub fn cmdXeQwen4Gen(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    if (args.len < 1) {
        std.debug.print(
            \\Usage: tako xe-qwen4-gen <model_dir> [--prompt <text>] [--max-tokens N] [--max-ctx N]
            \\                         [--uma-mb N | --vram-mb N] [--gpu <pci|idx>]
            \\                         [--mtp | --no-mtp] [--parity] [--chunk-parity] [--chat] [--no-think]
            \\
        , .{});
        return error.InvalidArguments;
    }

    var model_dir: ?[]const u8 = null;
    var prompt: []const u8 = "Explain in two sentences why unified memory helps Mixture-of-Experts inference.";
    var max_tokens: u32 = 64;
    var max_ctx: u32 = 4096;
    var explicit_max_ctx: bool = false;
    var uma_mb: u64 = 0;
    var gpu_sel: ?[]const u8 = null;
    var use_mtp: bool = false;
    var check_parity: bool = false;
    var check_chunk_parity: bool = false;
    var use_chat: bool = true;
    var no_think: bool = true;
    var trace_steps: bool = false;
    var pad_tokens: u32 = 0;
    var enable_npu: bool = false;
    var npu_z_layers: usize = 0;
    var npu_chunk_s: u32 = 512;

    var cur = cli_args.ArgCursor{ .args = args };
    while (cur.next()) |a| {
        if (std.mem.eql(u8, a, "--model")) {
            model_dir = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--prompt")) {
            prompt = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--max-tokens")) {
            max_tokens = try cur.requireInt(u32);
        } else if (std.mem.eql(u8, a, "--max-ctx")) {
            max_ctx = try cur.requireInt(u32);
            explicit_max_ctx = true;
        } else if (std.mem.eql(u8, a, "--uma-mb") or std.mem.eql(u8, a, "--vram-mb")) {
            uma_mb = try cur.requireInt(u64);
        } else if (std.mem.eql(u8, a, "--gpu")) {
            gpu_sel = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--mtp")) {
            use_mtp = true;
        } else if (std.mem.eql(u8, a, "--no-mtp")) {
            use_mtp = false;
        } else if (std.mem.eql(u8, a, "--parity")) {
            check_parity = true;
            use_mtp = true;
        } else if (std.mem.eql(u8, a, "--chunk-parity")) {
            check_chunk_parity = true;
            use_mtp = true;
        } else if (std.mem.eql(u8, a, "--trace")) {
            trace_steps = true;
        } else if (std.mem.eql(u8, a, "--pad-tokens")) {
            pad_tokens = try cur.requireInt(u32);
        } else if (std.mem.eql(u8, a, "--npu-prefill")) {
            enable_npu = true;
        } else if (std.mem.eql(u8, a, "--npu-z-layers")) {
            npu_z_layers = try cur.requireInt(usize);
            enable_npu = true;
        } else if (std.mem.eql(u8, a, "--npu-chunk-s")) {
            npu_chunk_s = try cur.requireInt(u32);
            enable_npu = true;
        } else if (std.mem.eql(u8, a, "--chat")) {
            use_chat = true;
        } else if (std.mem.eql(u8, a, "--raw")) {
            use_chat = false;
        } else if (std.mem.eql(u8, a, "--think")) {
            no_think = false;
        } else if (std.mem.eql(u8, a, "--no-think")) {
            no_think = true;
        } else if (!std.mem.startsWith(u8, a, "--") and model_dir == null) {
            model_dir = a;
        } else {
            std.debug.print("unexpected argument: {s}\n", .{a});
            return error.InvalidArguments;
        }
    }
    const mdir = model_dir orelse return error.InvalidArguments;
    if (check_parity and !explicit_max_ctx and max_ctx < 9216) max_ctx = 9216;

    var tk = try tokenizer.Tokenizer.initFromDir(allocator, mdir);
    defer tk.deinit();

    var prompt_ids: std.ArrayListUnmanaged(u32) = .empty;
    defer prompt_ids.deinit(allocator);
    if (pad_tokens > 0 and use_chat) {
        // Optional synthetic haystack padding before the user prompt for long-context prefill / NIAH testing.
        var padded: std.ArrayListUnmanaged(u8) = .empty;
        defer padded.deinit(allocator);
        try padded.appendSlice(allocator, "<|im_start|>user\n");
        const filler = "The quick brown fox jumps over the lazy dog while servers process steady telemetry logs. ";
        const filler_enc = try tk.encode(allocator, filler, false);
        defer allocator.free(filler_enc);
        const reps = @max(@as(usize, 1), @as(usize, pad_tokens) / @max(filler_enc.len, 1));
        for (0..reps) |_| try padded.appendSlice(allocator, filler);
        try padded.appendSlice(allocator, "\n\n");
        try padded.appendSlice(allocator, prompt);
        try padded.appendSlice(allocator, if (no_think) "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" else "<|im_end|>\n<|im_start|>assistant\n");
        const enc = try tk.encode(allocator, padded.items, true);
        defer allocator.free(enc);
        try prompt_ids.appendSlice(allocator, enc);
    } else if (use_chat) {
        const formatted = if (no_think)
            try std.fmt.allocPrint(allocator, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", .{prompt})
        else
            try std.fmt.allocPrint(allocator, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n", .{prompt});
        defer allocator.free(formatted);
        const enc = try tk.encode(allocator, formatted, true);
        defer allocator.free(enc);
        try prompt_ids.appendSlice(allocator, enc);
    } else {
        const enc = try tk.encode(allocator, prompt, false);
        defer allocator.free(enc);
        try prompt_ids.appendSlice(allocator, enc);
    }

    var dev = try xe_dev.XeDevice.open(allocator, gpu_sel, uma_mb);
    errdefer dev.deinit();

    const t_load0 = nowNs();
    var model = try qwen4_xe.Qwen4Xe.init(allocator, &dev, mdir, .{
        .max_ctx = max_ctx,
        .load_mtp = use_mtp or check_parity,
        .enable_npu_prefill = enable_npu,
        .npu_z_layers = npu_z_layers,
        .npu_chunk_s = npu_chunk_s,
    });
    var cleaned = false;
    errdefer if (!cleaned) model.deinit();
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;

    std.debug.print("tako xe-qwen4-gen | device={s} (IP {d}.{d:0>2}.{d}, {d} EUs) | mode={s} ({d}/{d} hot) | prompt_toks={d} | load={d:.2}s\n", .{
        dev.info.pciDbdf(),
        dev.info.ip_ver_major,
        dev.info.ip_ver_minor,
        dev.info.ip_ver_rev,
        dev.info.totalSimd16Eus(),
        if (model.wstore.isFullUma()) "Full-UMA" else "Hybrid-NVMe",
        model.wstore.num_hot_layers,
        qwen4_xe.NUM_LAYERS,
        prompt_ids.items.len,
        load_s,
    });

    if (check_chunk_parity) {
        const pids = prompt_ids.items;
        const n = pids.len;
        if (n < 20) return error.InvalidArguments;

        try model.resetCache();
        var r_s1_all: qwen4_xe.StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
        for (pids) |t| r_s1_all = try model.stepOne(t);
        std.debug.print("  [0] {d}x stepOne (CPU cold MoE):       tok={d:6} logit={d:.4}\n", .{ n, r_s1_all.next_tok, r_s1_all.max_logit });

        try model.resetCache();
        const r_full = try model.prefillBatch(pids, true);
        std.debug.print("  [1] full S={d} (GPU >=16 XMX):         tok={d:6} logit={d:.4}\n", .{ n, r_full.next_tok, r_full.max_logit });

        try model.resetCache();
        _ = try model.prefillBatch(pids[0 .. n / 2], false);
        const r_11_11 = try model.prefillBatch(pids[n / 2 .. n], true);
        std.debug.print("  [1b] split {d}+{d} (GPU <16, no CPU):  tok={d:6} logit={d:.4}\n", .{ n / 2, n - n / 2, r_11_11.next_tok, r_11_11.max_logit });

        try model.resetCache();
        _ = try model.prefillBatch(pids[0 .. n - 1], false);
        const r_split_s1 = try model.stepOne(pids[n - 1]);
        std.debug.print("  [2] split {d}+stepOne (CPU cold MoE):  tok={d:6} logit={d:.4}\n", .{ n - 1, r_split_s1.next_tok, r_split_s1.max_logit });

        // Temporarily disable cpu_moe_pool + rebuild s1_hybrid to test GPU cold MoE on S=1!
        const saved_pool = model.cpu_moe_pool;
        model.cpu_moe_pool = null;
        model.clearGraphs();
        try model.resetCache();
        var r_s1_gpu: qwen4_xe.StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
        for (pids) |t| r_s1_gpu = try model.stepOne(t);
        std.debug.print("  [0g] {d}x stepOne (GPU cold MoE):      tok={d:6} logit={d:.4}\n", .{ n, r_s1_gpu.next_tok, r_s1_gpu.max_logit });
        try model.resetCache();
        _ = try model.prefillBatch(pids[0 .. n - 1], false);
        const r_split_gpu = try model.stepOne(pids[n - 1]);
        std.debug.print("  [2g] split {d}+stepOne (GPU cold MoE): tok={d:6} logit={d:.4}\n", .{ n - 1, r_split_gpu.next_tok, r_split_gpu.max_logit });
        model.cpu_moe_pool = saved_pool;
        model.clearGraphs();

        try model.resetCache();
        _ = try model.prefillBatch(pids[0 .. n - 1], false);
        var snap1 = try model.captureAgxPrefixSnapshot(allocator, pids[0 .. n - 1], false);
        defer snap1.deinit(allocator);
        const r_split_cap = try model.stepOne(pids[n - 1]);
        std.debug.print("  [3] split {d}+cap+stepOne:             tok={d:6} logit={d:.4}\n", .{ n - 1, r_split_cap.next_tok, r_split_cap.max_logit });

        try model.resetCache();
        try model.restoreAgxPrefixSnapshot(&snap1);
        const r_split_rest = try model.stepOne(pids[n - 1]);
        std.debug.print("  [4] restore({d})+stepOne:              tok={d:6} logit={d:.4}\n", .{ n - 1, r_split_rest.next_tok, r_split_rest.max_logit });

        try model.resetCache();
        _ = try model.prefillBatch(pids[0 .. n - 16], false);
        const r_split_16 = try model.prefillBatch(pids[n - 16 .. n], true);
        std.debug.print("  [5] split {d}+16 (both GPU MoE):       tok={d:6} logit={d:.4}\n", .{ n - 16, r_split_16.next_tok, r_split_16.max_logit });

        try model.resetCache();
        _ = try model.prefillForMtpChunk(pids[0 .. n - 1], false, null);
        var snap2 = try model.captureAgxPrefixSnapshot(allocator, pids[0 .. n - 1], true);
        defer snap2.deinit(allocator);
        const r_split_mtp = try model.prefillForMtpChunk(pids[n - 1 .. n], true, null);
        std.debug.print("  [6] mtp split {d}+cap+S=1:             tok={d:6} logit={d:.4}\n", .{ n - 1, r_split_mtp.next_tok, r_split_mtp.max_logit });
        const ref_tok = r_s1_all.next_tok;
        const ref_logit = r_s1_all.max_logit;
        const cases = [_]qwen4_xe.StepResult{ r_full, r_11_11, r_split_s1, r_s1_gpu, r_split_gpu, r_split_cap, r_split_rest, r_split_16, r_split_mtp };
        var max_diff: f32 = 0.0;
        var all_match = true;
        for (cases) |c| {
            const d = @abs(c.max_logit - ref_logit);
            if (d > max_diff) max_diff = d;
            if (c.next_tok != ref_tok or !std.math.isFinite(c.max_logit) or d > 1.5) all_match = false;
        }
        std.debug.print("  Chunk parity summary: ref_tok={d} ref_logit={d:.4} max_logit_diff={d:.4} ({s})\n", .{
            ref_tok, ref_logit, max_diff, if (all_match) "PASS" else "FAIL",
        });
        if (!all_match) return error.ChunkParityMismatch;
    } else if (check_parity) {
        if (model.mtp == null) return error.MtpNotLoaded;
        var s1_ids: std.ArrayListUnmanaged(u32) = .empty;
        defer s1_ids.deinit(allocator);
        var s1_logits: std.ArrayListUnmanaged(f32) = .empty;
        defer s1_logits.deinit(allocator);
        var s2_ids: std.ArrayListUnmanaged(u32) = .empty;
        defer s2_ids.deinit(allocator);
        var s2_logits: std.ArrayListUnmanaged(f32) = .empty;
        defer s2_logits.deinit(allocator);

        const saved_chunk_s = model.adaptive_chunk_s;
        const saved_freeze_chunk = model.freeze_adaptive_chunk;
        model.freeze_adaptive_chunk = true;
        defer {
            model.adaptive_chunk_s = saved_chunk_s;
            model.freeze_adaptive_chunk = saved_freeze_chunk;
        }
        std.debug.print("--- S=1 Output ---\n", .{});
        const r1 = try runDecodeS1(allocator, &model, prompt_ids.items, max_tokens, &tk, &s1_ids, &s1_logits);
        model.adaptive_chunk_s = saved_chunk_s;
        std.debug.print("\n--- S=2 MTP Output ---\n", .{});
        const r2 = try runDecodeMtpS2(allocator, &model, prompt_ids.items, max_tokens, &tk, &s2_ids, &s2_logits, trace_steps);
        model.adaptive_chunk_s = saved_chunk_s;
        std.debug.print("\n", .{});

        var mismatches: usize = 0;
        const cmp_n = @min(s1_ids.items.len, s2_ids.items.len);
        for (0..@min(cmp_n, 10)) |i| {
            std.debug.print("  [tok {d:2}] s1={d:6}({d:.4}) s2={d:6}({d:.4}) diff={d:.5}\n", .{
                i, s1_ids.items[i], s1_logits.items[i], s2_ids.items[i], s2_logits.items[i], @abs(s1_logits.items[i] - s2_logits.items[i]),
            });
        }
        for (0..cmp_n) |i| {
            if (s1_ids.items[i] != s2_ids.items[i]) {
                mismatches += 1;
            }
        }
        if (s1_ids.items.len != s2_ids.items.len) mismatches += 1;

        const p1_tps = @as(f64, @floatFromInt(prompt_ids.items.len)) / (@as(f64, @floatFromInt(@max(r1.prefill_ns, 1))) / 1e9);
        const d1_tps = @as(f64, @floatFromInt(s1_ids.items.len)) / (@as(f64, @floatFromInt(@max(r1.decode_ns, 1))) / 1e9);
        const p2_tps = @as(f64, @floatFromInt(prompt_ids.items.len)) / (@as(f64, @floatFromInt(@max(r2.prefill_ns, 1))) / 1e9);
        const d2_tps = @as(f64, @floatFromInt(s2_ids.items.len)) / (@as(f64, @floatFromInt(@max(r2.decode_ns, 1))) / 1e9);
        const acc_pct = if (r2.drafts > 0) 100.0 * @as(f64, @floatFromInt(r2.accepts)) / @as(f64, @floatFromInt(r2.drafts)) else 0.0;

        std.debug.print("S=1     : {d} toks | prefill={d:.1} tok/s | decode={d:.2} tok/s\n", .{ s1_ids.items.len, p1_tps, d1_tps });
        std.debug.print("S=2 MTP : {d} toks | prefill={d:.1} tok/s | decode={d:.2} tok/s | accept={d}/{d} ({d:.1}%) | mismatches={d}\n", .{
            s2_ids.items.len, p2_tps, d2_tps, r2.accepts, r2.drafts, acc_pct, mismatches,
        });
        if (mismatches != 0) return error.MtpParityMismatch;
        try runNonArgmaxMtpSeedParity(allocator, &model, prompt_ids.items);
        try runBitwiseEdgeParity(allocator, &model, &tk);
    } else if (use_mtp and model.mtp != null) {
        var ids: std.ArrayListUnmanaged(u32) = .empty;
        defer ids.deinit(allocator);
        const r = try runDecodeMtpS2(allocator, &model, prompt_ids.items, max_tokens, &tk, &ids, null, false);
        const p_tps = @as(f64, @floatFromInt(prompt_ids.items.len)) / (@as(f64, @floatFromInt(@max(r.prefill_ns, 1))) / 1e9);
        const d_tps = @as(f64, @floatFromInt(ids.items.len)) / (@as(f64, @floatFromInt(@max(r.decode_ns, 1))) / 1e9);
        const acc_pct = if (r.drafts > 0) 100.0 * @as(f64, @floatFromInt(r.accepts)) / @as(f64, @floatFromInt(r.drafts)) else 0.0;
        std.debug.print("\n[S=2 MTP] {d} toks | prefill={d:.1} tok/s ({d:.1} ms) | decode={d:.2} tok/s | accept={d}/{d} ({d:.1}%)\n", .{
            ids.items.len,
            p_tps,
            @as(f64, @floatFromInt(r.prefill_ns)) / 1e6,
            d_tps,
            r.accepts,
            r.drafts,
            acc_pct,
        });
    } else {
        var ids: std.ArrayListUnmanaged(u32) = .empty;
        defer ids.deinit(allocator);
        const r = try runDecodeS1(allocator, &model, prompt_ids.items, max_tokens, &tk, &ids, null);
        const p_tps = @as(f64, @floatFromInt(prompt_ids.items.len)) / (@as(f64, @floatFromInt(@max(r.prefill_ns, 1))) / 1e9);
        const d_tps = @as(f64, @floatFromInt(ids.items.len)) / (@as(f64, @floatFromInt(@max(r.decode_ns, 1))) / 1e9);
        std.debug.print("\n[S=1] {d} toks | prefill={d:.1} tok/s ({d:.1} ms) | decode={d:.2} tok/s | dispatches={d}\n", .{
            ids.items.len,
            p_tps,
            @as(f64, @floatFromInt(r.prefill_ns)) / 1e6,
            d_tps,
            r.dispatches,
        });
    }

    const active_allocs_before = dev.active_allocs;
    const peak_chunk_ms = model.max_chunk_ms;
    const peak_submit_ms = model.max_submit_ms;
    const cpu_cold_disps = model.cpu_cold_moe_dispatches;
    const npu_chunks = model.npuChunksExecuted();
    const npu_disps = model.npuDispatchesExecuted();
    const npu_sat_fb = model.npuSatFallbacks();
    try model.scrubSessionMemoryChecked();
    cleaned = true;
    try model.deinitChecked();
    const allocs_after = dev.active_allocs;
    const binds_after = dev.live_binds.items.len;
    const syncs_after = dev.active_syncobjs;
    try dev.deinitChecked();
    std.debug.print("Teardown: peak_submit_ms={d:.1} peak_chunk_ms={d:.1} cpu_cold_disps={d} npu_chunks={d} npu_disps={d} npu_sat_fb={d} active_allocs={d} (from {d}) live_binds={d} active_syncobjs={d} (CLEAN)\n", .{
        peak_submit_ms, peak_chunk_ms, cpu_cold_disps, npu_chunks, npu_disps, npu_sat_fb, allocs_after, active_allocs_before, binds_after, syncs_after,
    });
}
