//! Bare-Metal AMD `gfx1200` Qwen4 layer-test & generation CLI commands.

const std = @import("std");
const amd_topo = @import("../hal/amd/topology.zig");
const amd_kfd = @import("../hal/amd/kfd.zig");
const capabilities = @import("../hal/capabilities.zig");
const qwen4_amd = @import("../models/qwen4_amd.zig");
const tokenizer = @import("../tokenizer.zig");
const sampler = @import("../sampler.zig");
const cli_args = @import("../cli_args.zig");

const nowNs = cli_args.nowNs;

fn assertStepsMatchRef(
    model: *qwen4_amd.Qwen4Amd,
    toks: []const u32,
    ref_toks: []const u32,
    ref_vals: []const f32,
    tol: f32,
    err_out: anyerror,
) !f32 {
    var max_diff: f32 = 0.0;
    for (toks, 0..) |tok, idx| {
        const r = try model.stepOne(tok);
        if (r.next_tok != ref_toks[idx]) return err_out;
        const d = @abs(r.max_logit - ref_vals[idx]);
        if (!(d <= tol)) return err_out;
        if (d > max_diff) max_diff = d;
    }
    return max_diff;
}

fn assertCandDistMatchesFull(
    model: *qwen4_amd.Qwen4Amd,
    slot: usize,
    scfg: sampler.SampleConfig,
    err_out: anyerror,
) !usize {
    const dist_fast = try model.buildDistForSlot(slot, scfg, null);
    model.setCandDelta(0.0);
    const dist_full = try model.buildDistForSlot(slot, scfg, null);
    if (dist_fast.len != dist_full.len or dist_fast.len == 0) return err_out;
    for (0..dist_fast.len) |ci| {
        if (dist_fast.cands[ci].id != dist_full.cands[ci].id or @abs(dist_fast.cands[ci].val - dist_full.cands[ci].val) > 1e-6) {
            return err_out;
        }
    }
    return dist_fast.len;
}

pub fn cmdAmdQwen4LayerTest(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    if (args.len < 1) {
        std.debug.print("Usage: tako amd-qwen4-layer-test <model_dir> [--gpu <idx|pci>] [--vram-mb N] [--cache <path.tako>]\n", .{});
        return error.InvalidArguments;
    }
    const model_dir: []const u8 = args[0];
    var gpu_sel: ?[]const u8 = null;
    var vram_mb: u64 = 128;
    var cache_path: ?[]const u8 = null;
    var cur = cli_args.ArgCursor{ .args = args[1..] };
    while (cur.next()) |a| {
        if (std.mem.eql(u8, a, "--gpu")) {
            gpu_sel = cur.requireStr() catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--vram-mb")) {
            vram_mb = cur.requireInt(u64) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--cache")) {
            cache_path = cur.requireStr() catch return error.InvalidArguments;
        } else {
            return error.InvalidArguments;
        }
    }

    var dev = try amd_kfd.KfdDevice.init(gpu_sel);
    errdefer dev.deinit();
    if (dev.node.isa != .amd_gfx1200) return error.UnsupportedAmdIsa;
    try dev.initAqlQueue();
    const avail_before = try dev.queryAvailableVram();
    const drm_before = amd_topo.readDrmMemInfo(dev.node.drm_render_minor);

    std.debug.print("tako amd-qwen4-layer-test on {s} (isa={s}, KFD={d}.{d})\n", .{
        dev.node.name(),
        @tagName(dev.node.isa),
        dev.kfd_major,
        dev.kfd_minor,
    });
    if (drm_before.valid) {
        std.debug.print("  DRM before      : VRAM used={d}/{d} MiB (free={d} MiB) | GTT free={d} MiB | budget={d} MiB\n", .{
            drm_before.vram_used / (1024 * 1024),
            drm_before.vram_total / (1024 * 1024),
            (drm_before.vram_total -| drm_before.vram_used) / (1024 * 1024),
            (drm_before.gtt_total -| drm_before.gtt_used) / (1024 * 1024),
            vram_mb,
        });
    }

    // Load real safetensors weights for Layer 0 (GDN + 256E MoE) + Layer 3 (FullAttn + 256E MoE) + embed + final_mixer + lm_head!
    const subset = [_]usize{ 0, 3 };
    const t_load0 = nowNs();
    var model = try qwen4_amd.Qwen4Amd.init(allocator, &dev, model_dir, .{
        .max_ctx = 512,
        .vram_budget_mb = vram_mb,
        .reloc_reserve_mb = 2, // 2 MiB inside budget: allows 1 live GTT->VRAM promotion, rejects 2nd with VramBudgetExceeded!
        .layer_subset = &subset,
        .load_mtp = true,
        .cache_path = cache_path,
    });
    var model_cleaned = false;
    errdefer if (!model_cleaned) {
        dev.destroyQueueChecked() catch {};
        model.deinit();
    };
    const load_ms = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e6;

    std.debug.print("  [OK] loaded 2 real Qwen4 layers (L0=GDN+MoE, L3=FullAttn+MoE) in {d:.1} ms\n", .{load_ms});
    std.debug.print("       weights: VRAM={d} MiB ({d} experts) | GTT={d} MiB ({d} experts)\n", .{
        model.store.vram_bytes / (1024 * 1024),
        model.store.vram_experts,
        model.store.gtt_bytes / (1024 * 1024),
        model.store.gtt_experts,
    });

    // Pass 1: Run 8 real tokens through Layer 0 (GDN) + Layer 3 (FullAttn) + LM Head via 1-doorbell AmdReplayGraph!
    const test_toks = [_]u32{ 9707, 11, 1879, 0, 785, 6722, 315, 9625 };
    var out_toks_1: [test_toks.len]u32 = undefined;
    var out_vals_1: [test_toks.len]f32 = undefined;
    var step_us_best: f64 = 1e18;
    var dispatches: u32 = 0;

    for (test_toks, 0..) |tok, idx| {
        const t0 = nowNs();
        const r = try model.stepOne(tok);
        const us = @as(f64, @floatFromInt(nowNs() - t0)) / 1e3;
        if (idx > 0 and us < step_us_best) step_us_best = us;
        out_toks_1[idx] = r.next_tok;
        out_vals_1[idx] = r.max_logit;
        dispatches = r.dispatches;
    }

    var top8: [qwen4_amd.TOP_K]u32 = undefined;
    try model.readLastTop8(&top8);
    std.debug.print("  [OK] 8-step 1-doorbell AmdReplayGraph ({d} AQL pkts): best={d:.1} us/step, last_tok={d} logit={d:.4}\n", .{
        dispatches,
        step_us_best,
        out_toks_1[test_toks.len - 1],
        out_vals_1[test_toks.len - 1],
    });
    std.debug.print("       L3 last top-8 routed experts: [{d}, {d}, {d}, {d}, {d}, {d}, {d}, {d}]\n", .{
        top8[0], top8[1], top8[2], top8[3], top8[4], top8[5], top8[6], top8[7],
    });

    // Pass 2: Determinism check (resetCache + re-run identical 8 tokens)
    try model.resetCache();
    const max_det_diff = try assertStepsMatchRef(&model, &test_toks, &out_toks_1, &out_vals_1, 1e-6, error.AmdQwen4DeterminismMismatch);
    std.debug.print("  [OK] resetCache determinism: 8/8 exact tokens, max_logit_diff={d:.6}\n", .{max_det_diff});

    // Pass 3: Live zero-recompile VRAM <-> GTT tier relocation on an ACTUAL routed expert of Layer 3!
    const target_exp = top8[0];
    const tbl3 = model.layers[1].expert_table_host.?;
    const was_vram = (tbl3[target_exp].flags & 1) != 0;
    try model.relocateExpertTier(1, target_exp, !was_vram);

    // Falsifiability proof (N2): perturb relocated buffer Y's down weights via its host mapping,
    // assert outputs CHANGE (proving the cached AmdReplayGraph read the live pointer-table target Y,
    // NOT a stale baked address X!), then restore Y's bytes and assert exact 8/8 parity!
    if (model.reloc_bufs.items.len > 0) {
        const rb_hp = model.reloc_bufs.items[model.reloc_bufs.items.len - 1].host_ptr.?;
        const dw_off: usize = @intCast(tbl3[target_exp].dw - model.reloc_bufs.items[model.reloc_bufs.items.len - 1].gpu_va);
        var saved_dw: [4096]u8 = undefined;
        @memcpy(&saved_dw, rb_hp[dw_off .. dw_off + saved_dw.len]);
        @memset(rb_hp[dw_off .. dw_off + saved_dw.len], 0);
        capabilities.cpuStoreFence();
        try model.resetCache();
        var perturbed_diff = false;
        for (test_toks, 0..) |tok, idx| {
            const r = try model.stepOne(tok);
            if (r.next_tok != out_toks_1[idx] or @abs(r.max_logit - out_vals_1[idx]) > 1e-4) {
                perturbed_diff = true;
            }
        }
        @memcpy(rb_hp[dw_off .. dw_off + saved_dw.len], &saved_dw);
        capabilities.cpuStoreFence();
        if (!perturbed_diff) return error.AmdTierSwitchNotFalsifiable;
        std.debug.print("  [OK] tier falsifiability proof: perturbing relocated BO changed outputs as expected\n", .{});
    }

    try model.resetCache();
    const max_tier_diff = try assertStepsMatchRef(&model, &test_toks, &out_toks_1, &out_vals_1, 1e-6, error.AmdQwen4TierParityMismatch);
    std.debug.print("  [OK] live zero-recompile tier switch (L3 expert {d}: {s} -> {s}): 8/8 exact, max_diff={d:.6}\n", .{
        target_exp,
        if (was_vram) "VRAM" else "GTT",
        if (was_vram) "GTT" else "VRAM",
        max_tier_diff,
    });
    // Verify strict VRAM budget enforcement: attempting a 2nd simultaneous promotion exceeding the 2 MiB reserve MUST fail closed!
    if (!was_vram) {
        const second_exp = top8[1];
        if ((tbl3[second_exp].flags & 1) == 0) {
            if (model.relocateExpertTier(1, second_exp, true)) |_| {
                return error.ExpectedVramBudgetExceeded;
            } else |err| {
                if (err != error.VramBudgetExceeded) return err;
            }
            std.debug.print("  [OK] strict VRAM budget guard: 2nd promotion rejected with VramBudgetExceeded\n", .{});
        }
    }
    // Round-trip relocate back: reuses the expert's original immutable weight slab AND frees temporary relocation BO!
    try model.relocateExpertTier(1, target_exp, was_vram);
    if (model.reloc_bufs.items.len != 0 or model.reloc_vram_bytes != 0) return error.AmdRelocLeak;
    try model.resetCache();
    _ = try assertStepsMatchRef(&model, &test_toks, &out_toks_1, &out_vals_1, 1e-6, error.AmdQwen4TierParityMismatch);
    std.debug.print("  [OK] round-trip tier switch back (original slab reused, reloc_bufs=0): 8/8 exact\n", .{});

    // Pass 4: Asserting coverage of no-head prefill, PrefixSnapshot, zero-retention scrub, candidate fast path, and ring wrap!
    try model.resetCache();
    const pf_res = try model.prefill(&test_toks);
    if (pf_res.next_tok != out_toks_1[test_toks.len - 1] or pf_res.max_logit != out_vals_1[test_toks.len - 1]) {
        return error.AmdPrefillParityMismatch;
    }
    std.debug.print("  [OK] no-head prefill parity: exact match (tok={d}, logit={d:.4})\n", .{ pf_res.next_tok, pf_res.max_logit });

    // PrefixSnapshot save at pos=4, advance 4, restore to pos=4, rerun last 4 -> exact!
    try model.resetCache();
    _ = try model.prefill(test_toks[0..4]);
    var snap = try model.capturePrefixSnapshot(allocator, test_toks[0..4], false);
    defer snap.deinit(allocator);
    _ = try model.prefill(test_toks[4..8]);
    try model.restorePrefixSnapshot(&snap);
    // Logits must be invalidated after restore until a head step runs!
    if (model.buildDistForSlot(0, .{ .temperature = 0.6, .top_k = 20 }, null)) |_| {
        return error.ExpectedLogitsInvalid;
    } else |err| {
        if (err != error.LogitsInvalid) return err;
    }
    _ = try assertStepsMatchRef(&model, test_toks[4..8], out_toks_1[4..8], out_vals_1[4..8], 0.0, error.AmdSnapshotParityMismatch);
    std.debug.print("  [OK] PrefixSnapshot capture/restore (pos=4 -> 8 -> 4 -> 8): 4/4 exact\n", .{});

    // resetCache MUST advance kv_gen and reject snapshots taken before reset!
    try model.resetCache();
    if (model.restorePrefixSnapshot(&snap)) |_| {
        return error.ExpectedInvalidSnapshotAfterReset;
    } else |err| {
        if (err != error.InvalidSnapshot) return err;
    }
    std.debug.print("  [OK] resetCache stale-snapshot guard: rejected with InvalidSnapshot\n", .{});

    // Zero-retention scrub invalidates old snapshot (kv_gen bumped) and cleanly replays all 8 tokens!
    try model.scrubSessionMemoryChecked();
    if (model.restorePrefixSnapshot(&snap)) |_| {
        return error.ExpectedInvalidSnapshotAfterScrub;
    } else |err| {
        if (err != error.InvalidSnapshot) return err;
    }
    _ = try assertStepsMatchRef(&model, &test_toks, &out_toks_1, &out_vals_1, 0.0, error.AmdScrubParityMismatch);
    std.debug.print("  [OK] scrubSessionMemoryChecked + stale-snapshot guard: 8/8 exact\n", .{});

    // Candidate compaction fast path vs full-vocab BF16 fallback: exact identical FilteredDist!
    const scfg = sampler.SampleConfig{ .temperature = 0.6, .top_k = 20, .top_p = 0.95 };
    model.setCandDelta(10.0);
    try model.resetCache();
    _ = try model.prefill(&test_toks);
    const dist_n = try assertCandDistMatchesFull(&model, 0, scfg, error.AmdCandDistMismatch);
    std.debug.print("  [OK] cand_compact fast path vs full-vocab fallback: {d}/{d} exact distribution\n", .{ dist_n, dist_n });

    // Pass 4b: RDNA 4 WMMA Batched Prefill (S=64) parity vs exact S=1 token-by-token prefill + real speedup!
    var batch64_toks: [64]u32 = undefined;
    for (0..64) |bi| batch64_toks[bi] = test_toks[bi % test_toks.len];
    try model.resetCache();
    const t_s1_64 = nowNs();
    var ref64: qwen4_amd.StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
    for (batch64_toks) |t| ref64 = try model.stepOne(t);
    const ms_s1_64 = @as(f64, @floatFromInt(nowNs() - t_s1_64)) / 1e6;

    try model.resetCache();
    _ = try model.prefill(&batch64_toks); // warmup & compile cached prefill_batch_graphs[1]
    try model.resetCache();
    const t_w64 = nowNs();
    const bat64 = try model.prefill(&batch64_toks);
    const ms_w64 = @as(f64, @floatFromInt(nowNs() - t_w64)) / 1e6;
    const diff64 = @abs(bat64.max_logit - ref64.max_logit);
    std.debug.print("  [OK] RDNA4 WMMA S=64 prefill: tok={d}/{d} |diff|={d:.4} | {d:.2} ms ({d:.1} tok/s, {d:.2}x vs S=1 {d:.1} ms)\n", .{
        bat64.next_tok,
        ref64.next_tok,
        diff64,
        ms_w64,
        64000.0 / ms_w64,
        ms_s1_64 / ms_w64,
        ms_s1_64,
    });
    if (bat64.next_tok != ref64.next_tok or !std.math.isFinite(bat64.max_logit)) return error.AmdWmmaPrefillParityMismatch;

    // Non-multiple-of-16 WMMA tail prefill test (S=17) vs exact S=1 reference!
    var batch17_toks: [17]u32 = undefined;
    for (0..17) |bi| batch17_toks[bi] = test_toks[bi % test_toks.len];
    try model.resetCache();
    var ref17: qwen4_amd.StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
    for (batch17_toks) |t| ref17 = try model.stepOne(t);
    try model.resetCache();
    const bat17 = try model.prefill(&batch17_toks);
    const diff17 = @abs(bat17.max_logit - ref17.max_logit);
    if (bat17.next_tok != ref17.next_tok or !(diff17 <= 0.05)) return error.AmdWmmaTail17ParityMismatch;
    std.debug.print("  [OK] RDNA4 WMMA non-16-aligned S=17 tail prefill: tok={d}/{d} |diff|={d:.4}\n", .{ bat17.next_tok, ref17.next_tok, diff17 });

    // Pass 5: Bare-metal AMD 1-submit fused MTP (S=2 verify+draft1, O(1) fast accept, single-submit GPU rollback, slot-1 dist, redraft, MTP snapshot)!
    const N_MTP_GEN: usize = 32;
    var plain_gen: [N_MTP_GEN]u32 = undefined;
    try model.resetCache();
    var p_cur = (try model.prefill(&test_toks)).next_tok;
    plain_gen[0] = p_cur;
    for (1..N_MTP_GEN) |gi| {
        p_cur = (try model.stepOne(p_cur)).next_tok;
        plain_gen[gi] = p_cur;
    }

    // 5a. Natural 1-submit fused MTP decode (32/32 exact greedy parity vs plain S=1!)
    const mtp_pass = try cli_args.runQwen4MtpLoop(
        allocator,
        &model,
        &test_toks,
        N_MTP_GEN,
        qwen4_amd.EOS_TOKEN_ID,
        tokenizer.TOK_IM_END,
        true,
        false,
        false,
    );
    defer allocator.free(mtp_pass.toks);
    if (mtp_pass.toks.len != N_MTP_GEN or mtp_pass.toks[0] != plain_gen[0]) return error.AmdMtpPrefillMismatch;
    for (0..N_MTP_GEN) |gi| {
        if (mtp_pass.toks[gi] != plain_gen[gi]) {
            std.debug.print("  [FAIL] AMD MTP mismatch at token {d}: mtp={d} vs plain={d}\n", .{ gi, mtp_pass.toks[gi], plain_gen[gi] });
            return error.AmdMtpParityMismatch;
        }
    }
    std.debug.print("  [OK] AMD 1-submit fused MTP vs S=1 plain: {d}/{d} exact parity ({d} rounds, {d} accept, {d} rollback)\n", .{
        N_MTP_GEN,
        N_MTP_GEN,
        mtp_pass.rounds,
        mtp_pass.accepted,
        mtp_pass.rollback_cnt,
    });

    // 5b. Forced ACCEPT + slot-1 buildDistForSlot + mtpRedraftSlot1 + forced REJECT rollback exercise!
    //     Guarantees BOTH GDN bank-flip accept path and rollback path are hardware-proven even on 2-layer slice!
    try model.resetCache();
    model.setCandDelta(10.0);
    _ = try model.prefillForMtp(&test_toks);
    const init_d = try model.mtpDraftInitial(plain_gen[0]);
    const pos_a = model.pos;
    // Feed the exact oracle next token as draft -> forces ACCEPT + bank flip + slot-1 compaction + redraft!
    const vr_acc = try model.stepVerifyAndDraft(plain_gen[0], plain_gen[1]);
    if (vr_acc.tok0 != plain_gen[1] or vr_acc.tok1 != plain_gen[2]) return error.AmdMtpAcceptParityMismatch;
    model.commitFastAccept(pos_a);
    const dist_s1_n = try assertCandDistMatchesFull(&model, 1, scfg, error.AmdMtpSlot1DistMismatch);
    const redrafted = try model.mtpRedraftSlot1(pos_a + 1, plain_gen[2]);
    if (redrafted != vr_acc.spec_next_draft) return error.AmdMtpRedraftMismatch;
    // Now force a REJECT from bank=1 (testing bank 1 rollback!) and verify next token matches plain_gen[3..5]!
    const wrong_draft: u32 = if (plain_gen[3] == 0) 1 else 0;
    const pos_r = model.pos;
    const vr_rej = try model.stepVerifyAndDraft(plain_gen[2], wrong_draft);
    if (vr_rej.tok0 != plain_gen[3]) return error.AmdMtpRejectParityMismatch;
    const post_rb_draft = try model.mtpRollbackAndDraft(pos_r, vr_rej.tok0, true);
    const after_rb = try model.stepOne(plain_gen[3]);
    if (after_rb.next_tok != plain_gen[4]) return error.AmdMtpAfterRollbackMismatch;

    // Fable T1: True independent cold-replay MTP draft parity!
    // Feed the exact same 11 tokens via pure `prefillForMtp` (zero accept/rollback/redraft)
    // and assert `mtpDraftInitial(plain_gen[3]) == post_rb_draft` (proves MTP KV rows & positions!).
    try model.resetCache();
    _ = try model.prefillForMtp(&test_toks);
    _ = try model.prefillForMtp(&[_]u32{plain_gen[0]});
    _ = try model.prefillForMtp(&[_]u32{plain_gen[1]});
    _ = try model.prefillForMtp(&[_]u32{plain_gen[2]});
    const cold_rb_draft = try model.mtpDraftInitial(plain_gen[3]);
    if (post_rb_draft != cold_rb_draft) {
        std.debug.print("  [FAIL] T1 cold draft mismatch: post_rb={d} vs cold={d}\n", .{ post_rb_draft, cold_rb_draft });
        return error.AmdMtpColdDraftParityMismatch;
    }
    std.debug.print("  [OK] AMD MTP accept+slot1-dist+redraft+bank1-rollback: exact parity (slot1={d}/{d} cands, redraft={d}=={d}, rb_draft={d}=={d})\n", .{
        dist_s1_n,
        dist_s1_n,
        redrafted,
        vr_acc.spec_next_draft,
        post_rb_draft,
        cold_rb_draft,
    });

    // 5c. MTP PrefixSnapshot capture/restore (pos=4 -> 8 -> 4 -> 8 -> exact bit-identical draft match!)
    try model.resetCache();
    _ = try model.prefillForMtp(test_toks[0..4]);
    var mtp_snap = try model.capturePrefixSnapshot(allocator, test_toks[0..4], true);
    defer mtp_snap.deinit(allocator);
    const direct_res = try model.prefillForMtp(test_toks[4..8]);
    if (direct_res.next_tok != plain_gen[0]) return error.AmdMtpSnapshotMismatch;
    const direct_d = try model.mtpDraftInitial(direct_res.next_tok);
    try model.restorePrefixSnapshot(&mtp_snap);
    const snap_res = try model.prefillForMtp(test_toks[4..8]);
    if (snap_res.next_tok != plain_gen[0]) return error.AmdMtpSnapshotMismatch;
    const snap_d = try model.mtpDraftInitial(snap_res.next_tok);
    if (snap_d != direct_d) {
        std.debug.print("  [FAIL] MTP snapshot draft mismatch: snap_d={d} vs direct_d={d} (8tok init_d={d})\n", .{ snap_d, direct_d, init_d });
        return error.AmdMtpSnapshotDraftMismatch;
    }
    std.debug.print("  [OK] AMD MTP PrefixSnapshot capture/restore: exact draft match ({d}=={d}, 8tok={d})\n", .{ snap_d, direct_d, init_d });

    // 5d. Split-bucket edge guard + cached S=1 edge step + MTP resume + in-bucket bitwise S=2 == S=1:
    //     Verifies (a) stepVerifyAndDraft refuses pos=255 with SplitBucketEdgeUnsupported (unpoisoned),
    //     (b) one cached stepOne at pos=255 syncs mtp_prev_tail so mtpDraftInitial matches cold replay,
    //     and (c) subsequent in-bucket stepVerifyAndDraft at pos=256 (bk=1) matches S=1 bit-for-bit on
    //     all 248,320 logits for bank=0 accept, bank=0 reject (row 0), bank=1 accept, and post-rollback!
    {
        const V: usize = qwen4_amd.VOCAB;
        const readLogitsSlot = struct {
            fn f(m: *const qwen4_amd.Qwen4Amd, slot: usize, dst: []u16) !void {
                const sc_base = m.scratch_buf.host_ptr orelse return error.HostMappingMissing;
                const src: [*]const u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(m.sl.logits_bf16)) + slot * V * 2));
                @memcpy(dst, src[0..V]);
            }
        }.f;
        const countDiffs = struct {
            fn f(a: []const u16, b: []const u16) usize {
                var d: usize = 0;
                for (a, b) |x, y| {
                    if (x != y) d += 1;
                }
                return d;
            }
        }.f;

        var prefix255: [255]u32 = undefined;
        for (0..255) |i| prefix255[i] = test_toks[i % test_toks.len] + @as(u32, @intCast((i * 17) % 1024));
        const tok_edge: u32 = 1234;
        const tok_a: u32 = 5678;
        const tok_b: u32 = 9012;
        const tok_wrong: u32 = 3456;

        const ref_r0 = try allocator.alloc(u16, V);
        defer allocator.free(ref_r0);
        const ref_r1 = try allocator.alloc(u16, V);
        defer allocator.free(ref_r1);
        const got_r0 = try allocator.alloc(u16, V);
        defer allocator.free(got_r0);
        const got_r1 = try allocator.alloc(u16, V);
        defer allocator.free(got_r1);

        try model.resetCache();
        _ = try model.prefillForMtp(&prefix255);
        var snap255 = try model.capturePrefixSnapshot(allocator, &prefix255, true);
        defer snap255.deinit(allocator);

        // Cold oracle: prefill 255 + tok_edge via prefillForMtp -> cold MTP draft at pos=256 + S=1 logits at 256, 257
        try model.restorePrefixSnapshot(&snap255);
        _ = try model.prefillForMtp(&[_]u32{tok_edge});
        const cold_draft_256 = try model.mtpDraftInitial(tok_a);
        try model.restorePrefixSnapshot(&snap255);
        _ = try model.stepOne(tok_edge);
        const r0_s1 = try model.stepOne(tok_a);
        try readLogitsSlot(&model, 0, ref_r0);
        const r1_s1 = try model.stepOne(tok_b);
        try readLogitsSlot(&model, 0, ref_r1);

        // Case A: Edge guard at pos=255 + one cached S=1 step + MTP resume + bank=0 ACCEPT at pos=256
        try model.restorePrefixSnapshot(&snap255);
        _ = try model.mtpDraftInitial(tok_edge);
        if (model.gdn_state_buf_idx != 0 or model.pos != 255 or model.mtp_pos != 255) return error.AmdEdgeSetupMismatch;
        if (model.stepVerifyAndDraft(tok_edge, tok_a)) |_| {
            return error.AmdEdgeGuardMissing;
        } else |err| {
            if (err != error.SplitBucketEdgeUnsupported or model.poisoned) return error.AmdEdgeGuardUnexpectedError;
        }
        _ = try model.stepOne(tok_edge);
        if (model.pos != 256 or model.mtp_pos != 255 or !model.mtp_ready) return error.AmdEdgeStepSyncMismatch;
        const resumed_draft_256 = try model.mtpDraftInitial(tok_a);
        if (resumed_draft_256 != cold_draft_256) return error.AmdEdgeResumedDraftMismatch;

        const vr_b0 = try model.stepVerifyAndDraft(tok_a, tok_b);
        try readLogitsSlot(&model, 0, got_r0);
        try readLogitsSlot(&model, 1, got_r1);
        if (countDiffs(got_r0, ref_r0) != 0 or countDiffs(got_r1, ref_r1) != 0 or vr_b0.tok0 != r0_s1.next_tok or vr_b0.tok1 != r1_s1.next_tok) {
            return error.AmdInBucketBank0AcceptBitMismatch;
        }
        model.commitFastAccept(256);

        // Case B: bank=0 REJECT at pos=256 (wrong draft -> row 0 logits must still be bit-exact!)
        try model.restorePrefixSnapshot(&snap255);
        _ = try model.mtpDraftInitial(tok_edge);
        _ = try model.stepOne(tok_edge);
        _ = try model.mtpDraftInitial(tok_a);
        const vr_rej_256 = try model.stepVerifyAndDraft(tok_a, tok_wrong);
        try readLogitsSlot(&model, 0, got_r0);
        if (countDiffs(got_r0, ref_r0) != 0 or vr_rej_256.tok0 != r0_s1.next_tok) {
            return error.AmdInBucketBank0RejectRow0BitMismatch;
        }
        _ = try model.mtpRollbackAndDraft(256, vr_rej_256.tok0, false);

        // Case E: prompt ends directly on edge pos=255 (mtp_ready=true, mtp_pos=254) -> stepOneTrackedMtp -> resume!
        try model.restorePrefixSnapshot(&snap255);
        if (!model.mtp_ready or model.pos != 255 or model.mtp_pos != 254) return error.AmdEdgeDirectSetupMismatch;
        _ = try model.stepOneTrackedMtp(tok_edge);
        const direct_draft_256 = try model.mtpDraftInitial(tok_a);
        if (direct_draft_256 != cold_draft_256) return error.AmdEdgeDirectDraftMismatch;

        // Case C: bank=1 edge step at pos=255 -> MTP resume -> bank=1 ACCEPT at pos=256
        // Compare against pure S=1 from the same 253-token prefix so WMMA prefill vs scalar decode does not confound!
        try model.resetCache();
        _ = try model.prefillForMtp(prefix255[0..253]);
        var snap253 = try model.capturePrefixSnapshot(allocator, prefix255[0..253], true);
        defer snap253.deinit(allocator);
        try model.restorePrefixSnapshot(&snap253);
        _ = try model.stepOne(prefix255[253]);
        _ = try model.stepOne(prefix255[254]);
        _ = try model.stepOne(tok_edge);
        const r0_c = try model.stepOne(tok_a);
        try readLogitsSlot(&model, 0, ref_r0);
        const r1_c = try model.stepOne(tok_b);
        try readLogitsSlot(&model, 0, ref_r1);

        try model.restorePrefixSnapshot(&snap253);
        _ = try model.mtpDraftInitial(prefix255[253]);
        _ = try model.stepVerifyAndDraft(prefix255[253], prefix255[254]);
        model.commitFastAccept(253);
        // Update mtp_kv[254] to pair hyper[254] with tok_edge (same redraft path as sampled tok1 != vr.tok1).
        _ = try model.mtpRedraftSlot1(254, tok_edge);
        if (model.gdn_state_buf_idx != 1 or model.pos != 255) return error.AmdEdgeBank1SetupMismatch;
        _ = try model.stepOneTrackedMtp(tok_edge);
        _ = try model.mtpDraftInitial(tok_a);
        const vr_b1 = try model.stepVerifyAndDraft(tok_a, tok_b);
        try readLogitsSlot(&model, 0, got_r0);
        try readLogitsSlot(&model, 1, got_r1);
        if (countDiffs(got_r0, ref_r0) != 0 or countDiffs(got_r1, ref_r1) != 0 or vr_b1.tok0 != r0_c.next_tok or vr_b1.tok1 != r1_c.next_tok) {
            return error.AmdInBucketBank1AcceptBitMismatch;
        }
        model.commitFastAccept(256);

        // Case D: rollback at pos=254 -> edge S=1 at pos=255 -> MTP resume -> ACCEPT at pos=256
        try model.resetCache();
        _ = try model.prefillForMtp(prefix255[0..254]);
        var snap254 = try model.capturePrefixSnapshot(allocator, prefix255[0..254], true);
        defer snap254.deinit(allocator);
        try model.restorePrefixSnapshot(&snap254);
        _ = try model.stepOne(prefix255[254]);
        _ = try model.stepOne(tok_edge);
        const r0_d = try model.stepOne(tok_a);
        try readLogitsSlot(&model, 0, ref_r0);
        const r1_d = try model.stepOne(tok_b);
        try readLogitsSlot(&model, 0, ref_r1);

        try model.restorePrefixSnapshot(&snap254);
        _ = try model.mtpDraftInitial(prefix255[254]);
        _ = try model.stepVerifyAndDraft(prefix255[254], tok_wrong);
        _ = try model.mtpRollbackAndDraft(254, tok_edge, true);
        if (model.pos != 255) return error.AmdEdgeRollbackSetupMismatch;
        _ = try model.stepOneTrackedMtp(tok_edge);
        _ = try model.mtpDraftInitial(tok_a);
        const vr_rb = try model.stepVerifyAndDraft(tok_a, tok_b);
        try readLogitsSlot(&model, 0, got_r0);
        try readLogitsSlot(&model, 1, got_r1);
        if (countDiffs(got_r0, ref_r0) != 0 or countDiffs(got_r1, ref_r1) != 0 or vr_rb.tok0 != r0_d.next_tok or vr_rb.tok1 != r1_d.next_tok) {
            return error.AmdInBucketPostRollbackBitMismatch;
        }
        model.commitFastAccept(256);

        std.debug.print("  [OK] AMD edge guard + S=1 tracked resume + in-bucket S=2==S=1 bitwise parity (bank0/bank1/reject/rollback/direct-edge): 0/{d} diffs, draft={d}=={d}\n", .{ V, resumed_draft_256, cold_draft_256 });
    }

    // Exercise AQL ring wrap (> 4096 packets) live on hardware to verify R1 lap-2+ INVALID header reset!
    var wraps: usize = 0;
    while (dev.queue.next_pkt_idx < amd_kfd.AqlQueue.RING_PACKETS + 128) : (wraps += 1) {
        try model.resetCache();
        const wr = try model.prefill(&test_toks);
        if (wr.next_tok != out_toks_1[test_toks.len - 1] or wr.max_logit != out_vals_1[test_toks.len - 1]) {
            return error.AmdRingWrapParityMismatch;
        }
    }
    std.debug.print("  [OK] live AQL ring wrap ({d} packets > {d} ring slots, {d} laps): exact parity\n", .{
        dev.queue.next_pkt_idx,
        amd_kfd.AqlQueue.RING_PACKETS,
        wraps,
    });

    try model.deinitChecked();
    model_cleaned = true;
    const avail_after = try dev.queryAvailableVram();
    try dev.deinitChecked();
    const allocs_left = dev.active_allocs;
    std.debug.print("  [OK] checked cleanup: active_allocs={d}, KFD VRAM before={d} MiB -> after={d} MiB\n", .{
        allocs_left,
        avail_before / (1024 * 1024),
        avail_after / (1024 * 1024),
    });
    if (allocs_left != 0) return error.AmdMemLeak;
    std.debug.print("PASS: AMD-3 bare-metal gfx1200 Qwen4 tiered VRAM+GTT inference verified!\n", .{});
}

pub fn cmdAmdQwen4Gen(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    if (args.len < 1) {
        std.debug.print("Usage: tako amd-qwen4-gen <model_dir> [--gpu <idx|pci>] [--prompt <text>] [--max-tokens N] [--max-ctx N] [--vram-mb N] [--mtp|--no-mtp] [--think]\n", .{});
        return error.InvalidArguments;
    }
    const model_dir: []const u8 = args[0];
    var gpu_sel: ?[]const u8 = null;
    var prompt_text: []const u8 = "What is the capital of Finland? Answer in one short sentence.";
    var max_tokens: u32 = 32;
    var max_ctx: u32 = 4096;
    var vram_mb: u64 = 0;
    var use_mtp = true;
    var no_think = true;

    var cur = cli_args.ArgCursor{ .args = args[1..] };
    while (cur.next()) |a| {
        if (std.mem.eql(u8, a, "--gpu")) {
            gpu_sel = cur.requireStr() catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--prompt")) {
            prompt_text = cur.requireStr() catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--max-tokens")) {
            max_tokens = try cur.requireInt(u32);
        } else if (std.mem.eql(u8, a, "--max-ctx")) {
            max_ctx = try cur.requireInt(u32);
        } else if (std.mem.eql(u8, a, "--vram-mb")) {
            vram_mb = try cur.requireInt(u64);
        } else if (std.mem.eql(u8, a, "--mtp")) {
            use_mtp = true;
        } else if (std.mem.eql(u8, a, "--no-mtp")) {
            use_mtp = false;
        } else if (std.mem.eql(u8, a, "--no-think")) {
            no_think = true;
        } else if (std.mem.eql(u8, a, "--think")) {
            no_think = false;
        } else {
            return error.InvalidArguments;
        }
    }

    var tk = try tokenizer.Tokenizer.initFromDir(allocator, model_dir);
    defer tk.deinit();

    const rendered_ids = try cli_args.buildQwen4UserPromptIds(allocator, &tk, prompt_text, no_think);
    defer allocator.free(rendered_ids);

    var dev = try amd_kfd.KfdDevice.init(gpu_sel);
    errdefer dev.deinit();
    if (dev.node.isa != .amd_gfx1200) return error.UnsupportedAmdIsa;
    try dev.initAqlQueue();
    std.debug.print("tako amd-qwen4-gen on {s} (isa={s}, KFD={d}.{d})\n", .{
        dev.node.name(),
        @tagName(dev.node.isa),
        dev.kfd_major,
        dev.kfd_minor,
    });

    const t_load0 = nowNs();
    var model = try qwen4_amd.Qwen4Amd.init(allocator, &dev, model_dir, .{
        .max_ctx = max_ctx,
        .vram_budget_mb = vram_mb,
        .load_mtp = use_mtp,
    });
    var model_cleaned = false;
    errdefer if (!model_cleaned) {
        dev.destroyQueueChecked() catch {};
        model.deinit();
    };
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;
    const lm_vram = if (model.store.map.get("language_model.lm_head.weight")) |t| t.is_vram else false;
    std.debug.print("  loaded 40 layers (MTP={}) in {d:.2}s | VRAM={d} MiB ({d} experts, lm_head_vram={}) | GTT={d} MiB ({d} experts)\n", .{
        use_mtp and model.mtp != null,
        load_s,
        model.store.vram_bytes / (1024 * 1024),
        model.store.vram_experts,
        lm_vram,
        model.store.gtt_bytes / (1024 * 1024),
        model.store.gtt_experts,
    });

    var pre_ms: f64 = 0;
    var dec_ms: f64 = 0;
    var dec_cnt: usize = 0;
    var mtp_st: ?cli_args.Qwen4MtpStats = null;
    var plain_toks: std.ArrayListUnmanaged(u32) = .empty;
    defer plain_toks.deinit(allocator);
    defer if (mtp_st) |s| allocator.free(s.toks);

    if (use_mtp and model.mtp != null) {
        const s = try cli_args.runQwen4MtpLoop(
            allocator,
            &model,
            rendered_ids,
            max_tokens,
            qwen4_amd.EOS_TOKEN_ID,
            tokenizer.TOK_IM_END,
            false,
            false,
            true,
        );
        pre_ms = s.prefill_ms;
        dec_ms = s.decode_ms;
        dec_cnt = s.decode_toks;
        mtp_st = s;
    } else {
        const t_pre0 = nowNs();
        const first = try model.prefill(rendered_ids);
        pre_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;
        try plain_toks.append(allocator, first.next_tok);
        var cur_tok = first.next_tok;
        const t_dec0 = nowNs();
        var step: u32 = 1;
        while (step < max_tokens) : (step += 1) {
            if (cur_tok == qwen4_amd.EOS_TOKEN_ID or cur_tok == tokenizer.TOK_IM_END) break;
            const r = try model.stepOne(cur_tok);
            cur_tok = r.next_tok;
            try plain_toks.append(allocator, cur_tok);
            dec_cnt += 1;
        }
        dec_ms = @as(f64, @floatFromInt(nowNs() - t_dec0)) / 1e6;
    }

    const out_slice: []const u32 = if (mtp_st) |s| s.toks else plain_toks.items;
    cli_args.printDecodedTokens(allocator, &tk, out_slice, qwen4_amd.EOS_TOKEN_ID, tokenizer.TOK_IM_END, "  output: ");
    std.debug.print("  prefill: {d} tok in {d:.1} ms ({d:.1} tok/s) | decode: {d} tok in {d:.1} ms ({d:.2} tok/s) | mtp_accept={d}/{d}\n", .{
        rendered_ids.len,
        pre_ms,
        @as(f64, @floatFromInt(rendered_ids.len)) * 1000.0 / @max(pre_ms, 0.001),
        dec_cnt,
        dec_ms,
        if (dec_cnt > 0) @as(f64, @floatFromInt(dec_cnt)) * 1000.0 / @max(dec_ms, 0.001) else 0.0,
        if (mtp_st) |s| s.accepted else 0,
        if (mtp_st) |s| s.rounds else 0,
    });
    if (model.store.hot_pool.enabled) {
        const tot_h = model.store.hot_pool.vram_hits + model.store.hot_pool.gtt_hits;
        const pct = if (tot_h > 0) @as(f64, @floatFromInt(model.store.hot_pool.vram_hits)) * 100.0 / @as(f64, @floatFromInt(tot_h)) else 0.0;
        std.debug.print("  hot_pool: slots={d} ({d}/layer) | decode vram_hits={d}/{d} ({d:.1}%) | promos={d} (prefill={d}, decode={d} in {d:.1}ms)\n", .{
            model.store.hot_pool.slots.len,
            model.store.hot_pool.layer_slot_count[0],
            model.store.hot_pool.vram_hits,
            tot_h,
            pct,
            model.store.hot_pool.promotions,
            model.store.hot_pool.prefill_promotions,
            model.store.hot_pool.promotions -| model.store.hot_pool.prefill_promotions,
            @as(f64, @floatFromInt(model.store.hot_pool.decode_promo_ns)) / 1e6,
        });
    }
    if (mtp_st) |s| {
        if (s.rounds > 0) {
            const rb_only_ms = s.rollback_ms - (@as(f64, @floatFromInt(s.init_draft_ns)) / 1e6);
            std.debug.print("  mtp breakdown: init_draft={d:.1}ms | verify_first={d:.1}ms | verify_warm={d:.1}ms/rd ({d} rds) | rollback={d:.1}ms/rb ({d} rbs)\n", .{
                @as(f64, @floatFromInt(s.init_draft_ns)) / 1e6,
                @as(f64, @floatFromInt(s.verify_first_ns)) / 1e6,
                if (s.verify_warm_cnt > 0) @as(f64, @floatFromInt(s.verify_warm_ns)) / (@as(f64, @floatFromInt(s.verify_warm_cnt)) * 1e6) else 0.0,
                s.verify_warm_cnt,
                if (s.rollback_cnt > 0) rb_only_ms / @as(f64, @floatFromInt(s.rollback_cnt)) else 0.0,
                s.rollback_cnt,
            });
        }
    }

    try model.deinitChecked();
    model_cleaned = true;
    try dev.deinitChecked();
}
