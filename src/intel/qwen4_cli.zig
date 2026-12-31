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
        var draft_tok = try model.mtpDraftInitial(cur_tok);
        while (emitted < max_tokens and model.pos + 2 <= model.max_ctx) {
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
                if (tok1 == qwen4_xe.EOS_TOKEN_ID or tok1 == 248046 or emitted >= max_tokens) break;
                cur_tok = tok1;
                draft_tok = vr.spec_next_draft;
            } else {
                const need_next = (emitted < max_tokens and model.pos + 1 < model.max_ctx);
                draft_tok = try model.mtpRollbackAndDraft(pos0, tok0, need_next);
                cur_tok = tok0;
            }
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

        std.debug.print("--- S=1 Output ---\n", .{});
        const r1 = try runDecodeS1(allocator, &model, prompt_ids.items, max_tokens, &tk, &s1_ids, &s1_logits);
        std.debug.print("\n--- S=2 MTP Output ---\n", .{});
        const r2 = try runDecodeMtpS2(allocator, &model, prompt_ids.items, max_tokens, &tk, &s2_ids, &s2_logits, trace_steps);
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
