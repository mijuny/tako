//! Bare-metal Qwen4 35B-A3B CLI (`tako qwen4-gen` & `tako qwen4-mtp`).
//!
//! Supports:
//!   - `--prompt <text>`: formatted via `chat_template.renderChatPrompt` (exact Qwen4 template)
//!   - `--ids <csv>`: exact token-ID list for reproducible 1:1 parity checks
//!   - `--kv-q8` (default) / `--kv-bf16`
//!   - `--mode flat|chained|immediate|compare` (`qwen4-gen`)
//!   - `--verify-parity` (`qwen4-mtp`: proves bit-exact `qwen4-mtp == qwen4-gen`!)

const std = @import("std");
const qwen4 = @import("models/qwen4_nv.zig");
const tokenizer = @import("tokenizer.zig");
const cli_args = @import("cli_args.zig");

const nowNs = cli_args.nowNs;
const buildPromptIds = cli_args.buildQwen4UserPromptIds;

const Qwen4CommonFlags = struct {
    gpu_sel: ?[]const u8 = null,
    ids_csv: ?[]const u8 = null,
    prompt_text: ?[]const u8 = null,
    max_tokens: u32 = 128,
    max_ctx: u32 = 4096,
    kv_q8: bool = true,
    no_think: bool = false,

    fn consume(self: *Qwen4CommonFlags, cur: *cli_args.ArgCursor, a: []const u8) !bool {
        if (std.mem.eql(u8, a, "--gpu")) {
            self.gpu_sel = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--ids")) {
            self.ids_csv = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--prompt")) {
            self.prompt_text = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--tokens")) {
            self.max_tokens = try cur.requireInt(u32);
        } else if (std.mem.eql(u8, a, "--max-ctx")) {
            self.max_ctx = try cur.requireInt(u32);
        } else if (std.mem.eql(u8, a, "--kv-q8")) {
            self.kv_q8 = true;
        } else if (std.mem.eql(u8, a, "--kv-bf16")) {
            self.kv_q8 = false;
        } else if (std.mem.eql(u8, a, "--no-think")) {
            self.no_think = true;
        } else {
            return false;
        }
        return true;
    }
};

fn printDecodedText(allocator: std.mem.Allocator, tk: *const tokenizer.Tokenizer, toks: []const u32) void {
    cli_args.printDecodedTokens(allocator, tk, toks, qwen4.EOS_TOKEN_ID, tokenizer.TOK_IM_END, "");
}

const RunStats = struct {
    toks: []u32,
    prefill_ms: f64,
    decode_ms: f64,
    decode_toks: usize,
    dispatches: u32,
};

fn runGeneration(
    allocator: std.mem.Allocator,
    model: *qwen4.Qwen4Nv,
    prompt_ids: []const u32,
    max_tokens: u32,
    mode: qwen4.ExecMode,
) !RunStats {
    try model.resetCache();

    if (prompt_ids.len == 0) return error.EmptyPrompt;
    if (prompt_ids.len > model.max_ctx) return error.ContextFull;
    const rem_ctx: usize = @as(usize, model.max_ctx) - prompt_ids.len;
    const bounded_max: usize = @min(@as(usize, max_tokens), rem_ctx + 1);

    var gen_toks: std.ArrayListUnmanaged(u32) = .empty;
    errdefer gen_toks.deinit(allocator);
    try gen_toks.ensureTotalCapacity(allocator, bounded_max);

    const t_pre0 = nowNs();
    const first = try model.prefill(prompt_ids, mode);
    const t_pre1 = nowNs();
    const prefill_ms = @as(f64, @floatFromInt(t_pre1 - t_pre0)) / 1e6;

    var cur_tok = first.next_tok;
    if (bounded_max > 0) gen_toks.appendAssumeCapacity(cur_tok);

    var dispatches = first.dispatches;
    var decode_toks: usize = 0;
    const t_dec0 = nowNs();
    var step: usize = 1;
    while (step < bounded_max) : (step += 1) {
        if (cur_tok == qwen4.EOS_TOKEN_ID or cur_tok == tokenizer.TOK_IM_END) break;
        if (model.pos >= model.max_ctx) break;
        const r = try model.stepOne(cur_tok, mode);
        cur_tok = r.next_tok;
        dispatches = r.dispatches;
        decode_toks += 1;
        gen_toks.appendAssumeCapacity(cur_tok);
    }
    const t_dec1 = nowNs();

    return .{
        .toks = try gen_toks.toOwnedSlice(allocator),
        .prefill_ms = prefill_ms,
        .decode_ms = @as(f64, @floatFromInt(t_dec1 - t_dec0)) / 1e6,
        .decode_toks = decode_toks,
        .dispatches = dispatches,
    };
}

fn runMtpGeneration(
    allocator: std.mem.Allocator,
    model: *qwen4.Qwen4Nv,
    prompt_ids: []const u32,
    max_tokens: u32,
    trace_imm: bool,
) !cli_args.Qwen4MtpStats {
    return cli_args.runQwen4MtpLoop(
        allocator,
        model,
        prompt_ids,
        max_tokens,
        qwen4.EOS_TOKEN_ID,
        tokenizer.TOK_IM_END,
        true,
        trace_imm,
        true,
    );
}

pub fn cmdQwen4Gen(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    if (args.len < 1) {
        std.debug.print(
            \\usage: tako qwen4-gen <model_dir> [--gpu <idx|dbdf>] [--ids <csv> | --prompt <text>]
            \\                      [--tokens N] [--max-ctx N] [--mode flat|chained|immediate|compare]
            \\                      [--kv-q8 | --kv-bf16] [--no-think]
            \\                      [--cache <path.tako>] [--vram-mb N] [--hybrid-moe] [--cpu-threads N] [--no-dma-promote]
            \\
        , .{});
        return error.MissingArgs;
    }

    const model_dir: []const u8 = args[0];
    var common: Qwen4CommonFlags = .{};
    var mode_str: []const u8 = "flat";
    var cache_path: ?[]const u8 = null;
    var vram_budget_mb: u64 = 0;
    var hybrid_moe = false;
    var cpu_threads: usize = 0;
    var enable_dma_promote = true;

    var cur = cli_args.ArgCursor{ .args = args[1..] };
    while (cur.next()) |a| {
        if (try common.consume(&cur, a)) {
            continue;
        } else if (std.mem.eql(u8, a, "--mode")) {
            mode_str = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--cache")) {
            cache_path = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--vram-mb")) {
            vram_budget_mb = try cur.requireInt(u64);
        } else if (std.mem.eql(u8, a, "--hybrid-moe")) {
            hybrid_moe = true;
        } else if (std.mem.eql(u8, a, "--cpu-threads")) {
            cpu_threads = try cur.requireInt(usize);
        } else if (std.mem.eql(u8, a, "--no-dma-promote")) {
            enable_dma_promote = false;
        } else {
            std.debug.print("unexpected argument: {s}\n", .{a});
            return error.UnexpectedArgument;
        }
    }
    if (common.ids_csv != null and common.prompt_text != null) return error.AmbiguousPromptArgs;

    const compare_all = std.mem.eql(u8, mode_str, "compare");
    const single_mode: qwen4.ExecMode = if (std.mem.eql(u8, mode_str, "chained"))
        .chained
    else if (std.mem.eql(u8, mode_str, "flat"))
        .flat
    else if (std.mem.eql(u8, mode_str, "immediate"))
        .immediate
    else if (compare_all)
        .flat
    else {
        std.debug.print("invalid --mode '{s}' (expected flat|chained|immediate|compare)\n", .{mode_str});
        return error.InvalidMode;
    };

    var prompt_bundle = try cli_args.Qwen4PromptBundle.load(
        allocator,
        model_dir,
        common.ids_csv,
        common.prompt_text,
        "Explain quantum entanglement in three sentences.",
        common.no_think,
        qwen4.VOCAB,
    );
    defer prompt_bundle.deinit(allocator);
    const prompt_ids = prompt_bundle.prompt_ids;

    var sess: cli_args.NvCliSession = .{};
    try sess.initInPlace(common.gpu_sel, 256);
    errdefer sess.deinit();

    std.debug.print("tako qwen4-gen on {s} (isa={s}, QMD=V0{d}.00, KV={s}, perf_boost={}, prompt_toks={d}, max_toks={d})\n", .{
        sess.dev.caps.name(),
        @tagName(sess.dev.caps.isa),
        sess.dev.nv.rm.classes.qmd_version,
        if (common.kv_q8) "Q8_0" else "BF16",
        sess.boosted,
        prompt_ids.len,
        common.max_tokens,
    });

    {
        const t_load0 = nowNs();
        var model = try qwen4.Qwen4Nv.initWithOptions(allocator, &sess.dev, model_dir, .{
            .max_ctx = common.max_ctx,
            .kv_q8 = common.kv_q8,
            .load_mtp = false,
            .skip_ple_madvise = true,
            .cache_path = cache_path,
            .vram_budget_mb = vram_budget_mb,
            .hybrid_moe = hybrid_moe,
            .cpu_threads = cpu_threads,
            .enable_dma_promote = enable_dma_promote,
        });
        var model_cleaned = false;
        errdefer if (!model_cleaned) model.deinit();
        const t_load1 = nowNs();
        std.debug.print("  Model init: {d:.2} s (VRAM free after load={d} MiB)\n", .{
            @as(f64, @floatFromInt(t_load1 - t_load0)) / 1e9,
            (try sess.dev.queryFreeVram()) / (1024 * 1024),
        });

        if (compare_all) {
            const ref = try runGeneration(allocator, &model, prompt_ids, common.max_tokens, .immediate);
            defer allocator.free(ref.toks);
            const fl = try runGeneration(allocator, &model, prompt_ids, common.max_tokens, .flat);
            defer allocator.free(fl.toks);
            const ch = try runGeneration(allocator, &model, prompt_ids, common.max_tokens, .chained);
            defer allocator.free(ch.toks);

            const flat_exact = std.mem.eql(u32, ref.toks, fl.toks);
            const chain_exact = std.mem.eql(u32, ref.toks, ch.toks);

            if (prompt_bundle.tok_loaded) printDecodedText(allocator, &prompt_bundle.tk, fl.toks);

            const imm_tps = if (ref.decode_ms > 0) @as(f64, @floatFromInt(ref.decode_toks)) * 1000.0 / ref.decode_ms else 0;
            const flat_tps = if (fl.decode_ms > 0) @as(f64, @floatFromInt(fl.decode_toks)) * 1000.0 / fl.decode_ms else 0;
            const ch_tps = if (ch.decode_ms > 0) @as(f64, @floatFromInt(ch.decode_toks)) * 1000.0 / ch.decode_ms else 0;

            std.debug.print("\nMode comparison ({d} generated tokens):\n", .{fl.toks.len});
            std.debug.print("  immediate : prefill={d:.2} ms | decode={d:.2} ms ({d:.2} tok/s) | reference\n", .{ ref.prefill_ms, ref.decode_ms, imm_tps });
            std.debug.print("  flat      : prefill={d:.2} ms | decode={d:.2} ms ({d:.2} tok/s) | parity={}\n", .{ fl.prefill_ms, fl.decode_ms, flat_tps, flat_exact });
            std.debug.print("  chained   : prefill={d:.2} ms | decode={d:.2} ms ({d:.2} tok/s) | parity={} ({d} QMDs)\n", .{ ch.prefill_ms, ch.decode_ms, ch_tps, chain_exact, ch.dispatches });

            if (!flat_exact or !chain_exact) return error.ModeParityMismatch;
        } else {
            const st = try runGeneration(allocator, &model, prompt_ids, common.max_tokens, single_mode);
            defer allocator.free(st.toks);
            if (prompt_bundle.tok_loaded) printDecodedText(allocator, &prompt_bundle.tk, st.toks);

            const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.decode_toks)) * 1000.0 / st.decode_ms else 0;
            const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(prompt_ids.len)) * 1000.0 / st.prefill_ms else 0;
            std.debug.print("\nSummary ({s}, {d} dispatches/step):\n", .{ @tagName(single_mode), st.dispatches });
            std.debug.print("  Prefill   : {d} toks in {d:.2} ms ({d:.1} tok/s)\n", .{ prompt_ids.len, st.prefill_ms, pre_tps });
            std.debug.print("  Decode    : {d} toks in {d:.2} ms ({d:.2} tok/s, {d:.2} ms/tok)\n", .{
                st.decode_toks,
                st.decode_ms,
                dec_tps,
                if (st.decode_toks > 0) st.decode_ms / @as(f64, @floatFromInt(st.decode_toks)) else 0,
            });
            if (model.tier_mgr) |tm| {
                const tot_hits = tm.stats.vram_hits + tm.stats.ram_hits;
                const hit_pct = if (tot_hits > 0) @as(f64, @floatFromInt(tm.stats.vram_hits)) * 100.0 / @as(f64, @floatFromInt(tot_hits)) else 0.0;
                std.debug.print("  TierStats : vram_hits={d}/{d} ({d:.1}%) | dma_promotions={d} | cpu_experts={d}\n", .{
                    tm.stats.vram_hits,
                    tot_hits,
                    hit_pct,
                    tm.stats.dma_promotions,
                    tm.stats.cpu_experts,
                });
            }
            std.debug.print("  Tokens    : ", .{});
            for (st.toks, 0..) |t, idx| {
                if (idx > 0) std.debug.print(",", .{});
                std.debug.print("{d}", .{t});
            }
            std.debug.print("\n", .{});
        }
        model_cleaned = true;
        try model.deinitChecked();
    }

    try sess.finishChecked(null);
}

fn makeRealPromptTokens(allocator: std.mem.Allocator, tk: *const tokenizer.Tokenizer, target_len: usize) ![]u32 {
    const seed_text =
        "Write a clean Zig function implementing binary search on a sorted slice and explain its O(log n) time complexity, " ++
        "overflow-safe midpoint calculation, and zero-allocation design. Include edge cases for empty slices, single-element slices, " ++
        "duplicate elements, and custom comparators. Then compare iterative versus recursive implementations in systems programming, " ++
        "discussing stack usage, branch prediction, cache locality, and static binary size. ";
    const base_ids = try buildPromptIds(allocator, tk, seed_text, true);
    defer allocator.free(base_ids);

    var out = try allocator.alloc(u32, target_len);
    if (base_ids.len == 0) {
        for (0..target_len) |i| out[i] = @intCast(1000 + (i * 37) % 20000);
        return out;
    }
    // Preserve chat prefix (first 4 tokens) and chat suffix (last 4 tokens), fill middle from seed body!
    const head_n = @min(4, @min(base_ids.len, target_len));
    @memcpy(out[0..head_n], base_ids[0..head_n]);
    const body = if (base_ids.len > 8) base_ids[4 .. base_ids.len - 4] else base_ids;
    var p: usize = head_n;
    var bi: usize = 0;
    const tail_n = if (target_len > head_n + 4 and base_ids.len >= 4) @as(usize, 4) else 0;
    const body_end = target_len - tail_n;
    while (p < body_end) : (p += 1) {
        out[p] = body[bi % body.len];
        bi += 1;
    }
    if (tail_n > 0) {
        @memcpy(out[body_end..target_len], base_ids[base_ids.len - tail_n ..]);
    }
    return out;
}

fn runS1RefPrefill(model: *qwen4.Qwen4Nv, ids: []const u32) !qwen4.StepResult {
    try model.resetCache();
    var last: qwen4.StepResult = .{ .next_tok = 0, .max_logit = 0, .dispatches = 0 };
    for (ids) |t| {
        last = try model.stepOne(t, .flat);
    }
    return last;
}

fn benchPrefillPass(
    model: *qwen4.Qwen4Nv,
    bench_ids: []const u32,
    iters: u32,
    use_mtp: bool,
) !void {
    const tag = if (use_mtp) "mtp  " else "plain";
    const best_tag = if (use_mtp) "MTP  " else "Plain";
    var best_ms: f64 = 1e18;
    for (0..iters) |it| {
        try model.resetCache();
        const t0 = nowNs();
        const r = if (use_mtp) try model.prefillForMtp(bench_ids) else try model.prefill(bench_ids, .flat);
        const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
        const tps = @as(f64, @floatFromInt(bench_ids.len)) * 1000.0 / ms;
        if (ms < best_ms) best_ms = ms;
        std.debug.print("  [{s} it={d}] S={d} in {d:.2} ms ({d:.1} tok/s) next_tok={d} max_logit={d:.4}\n", .{
            tag, it, bench_ids.len, ms, tps, r.next_tok, r.max_logit,
        });
    }
    std.debug.print("  => {s} BEST : S={d} in {d:.2} ms ({d:.1} tok/s)\n", .{
        best_tag,
        bench_ids.len,
        best_ms,
        @as(f64, @floatFromInt(bench_ids.len)) * 1000.0 / best_ms,
    });
}

pub fn cmdQwen4PrefillBench(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    if (args.len < 1) {
        std.debug.print(
            \\usage: tako qwen4-prefill-bench <model_dir> [--gpu <idx|dbdf>] [--tokens N]
            \\                                [--iters N] [--max-ctx N] [--kv-q8 | --kv-bf16]
            \\                                [--mtp] [--verify]
            \\
        , .{});
        return error.MissingArgs;
    }

    const model_dir: []const u8 = args[0];
    var gpu_sel: ?[]const u8 = null;
    var prompt_tokens: u32 = 512;
    var iters: u32 = 3;
    var max_ctx: u32 = 4096;
    var kv_q8 = true;
    var bench_mtp = false;
    var do_verify = false;

    var cur = cli_args.ArgCursor{ .args = args[1..] };
    while (cur.next()) |a| {
        if (std.mem.eql(u8, a, "--gpu")) {
            gpu_sel = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--tokens")) {
            prompt_tokens = try cur.requireInt(u32);
        } else if (std.mem.eql(u8, a, "--iters")) {
            iters = try cur.requireInt(u32);
        } else if (std.mem.eql(u8, a, "--max-ctx")) {
            max_ctx = try cur.requireInt(u32);
        } else if (std.mem.eql(u8, a, "--kv-q8")) {
            kv_q8 = true;
        } else if (std.mem.eql(u8, a, "--kv-bf16")) {
            kv_q8 = false;
        } else if (std.mem.eql(u8, a, "--mtp")) {
            bench_mtp = true;
        } else if (std.mem.eql(u8, a, "--verify")) {
            do_verify = true;
        } else {
            std.debug.print("unknown flag: {s}\n", .{a});
            return error.UnknownFlag;
        }
    }
    if (prompt_tokens == 0 or prompt_tokens > qwen4.MAX_SUPPORTED_CTX) return error.InvalidPromptLength;
    if (iters == 0) iters = 1;
    const min_bench_ctx = std.math.add(u32, prompt_tokens, 128) catch return error.ContextFull;
    const min_verify_ctx: u32 = if (do_verify) (if (bench_mtp) 1056 else 544) else 0;
    const required_ctx = @max(min_bench_ctx, min_verify_ctx);
    if (max_ctx < required_ctx) max_ctx = required_ctx;
    if (max_ctx > qwen4.MAX_SUPPORTED_CTX) return error.ContextFull;

    var tk = try tokenizer.Tokenizer.initFromDir(allocator, model_dir);
    defer tk.deinit();

    // Build benchmark and verification prompts separately so `--verify` preserves the timed chat suffix!
    const bench_ids = try makeRealPromptTokens(allocator, &tk, prompt_tokens);
    defer allocator.free(bench_ids);
    const verify_ids: ?[]u32 = if (do_verify) try makeRealPromptTokens(allocator, &tk, 525) else null;
    defer if (verify_ids) |v| allocator.free(v);
    const verify_512: ?[]u32 = if (do_verify and bench_mtp) try makeRealPromptTokens(allocator, &tk, 512) else null;
    defer if (verify_512) |v| allocator.free(v);
    const verify_1024: ?[]u32 = if (do_verify and bench_mtp) try makeRealPromptTokens(allocator, &tk, 1024) else null;
    defer if (verify_1024) |v| allocator.free(v);

    var sess: cli_args.NvCliSession = .{};
    try sess.initInPlace(gpu_sel, 256);
    errdefer sess.deinit();

    std.debug.print("tako qwen4-prefill-bench on {s} (isa={s}, KV={s}, perf_boost={}, S={d}, iters={d}, mtp={}, verify={})\n", .{
        sess.dev.caps.name(),
        @tagName(sess.dev.caps.isa),
        if (kv_q8) "Q8_0" else "BF16",
        sess.boosted,
        prompt_tokens,
        iters,
        bench_mtp,
        do_verify,
    });

    {
        var model = try qwen4.Qwen4Nv.initWithOptions(allocator, &sess.dev, model_dir, .{
            .max_ctx = max_ctx,
            .kv_q8 = kv_q8,
            .load_mtp = bench_mtp,
            .skip_ple_madvise = true,
        });
        var model_cleaned = false;
        errdefer if (!model_cleaned) model.deinit();

        try benchPrefillPass(&model, bench_ids, iters, false);
        if (bench_mtp) try benchPrefillPass(&model, bench_ids, iters, true);

        // 3. Numerical & boundary verification vs exact S=1 token-by-token prefill (FAIL-HARD!)
        if (do_verify) {
            const v_ids = verify_ids.?;
            std.debug.print("\n  [Verify] Boundary parity vs exact S=1 token-by-token prefill:\n", .{});
            const lens = [_]usize{ 15, 16, 17, 64, 511, 512, 513 };
            for (lens) |L| {
                const slice = v_ids[0..L];
                try model.resetCache();
                const bat = try model.prefill(slice, .flat);
                var bat_gen: [16]u32 = undefined;
                bat_gen[0] = bat.next_tok;
                for (1..16) |k| bat_gen[k] = (try model.stepOne(bat_gen[k - 1], .flat)).next_tok;

                const ref = try runS1RefPrefill(&model, slice);
                var ref_gen: [16]u32 = undefined;
                ref_gen[0] = ref.next_tok;
                for (1..16) |k| ref_gen[k] = (try model.stepOne(ref_gen[k - 1], .flat)).next_tok;

                var m16: usize = 0;
                while (m16 < 16 and bat_gen[m16] == ref_gen[m16]) : (m16 += 1) {}
                const finite_ok = std.math.isFinite(bat.max_logit) and std.math.isFinite(ref.max_logit);
                const diff = if (finite_ok) @abs(bat.max_logit - ref.max_logit) else std.math.nan(f32);
                std.debug.print("    S={d:>3}: tok_bat={d:>6} tok_s1={d:>6} match={} | logit_bat={d:.4} logit_s1={d:.4} |diff|={d:.4} | gen16={d}/16\n", .{
                    L, bat.next_tok, ref.next_tok, bat.next_tok == ref.next_tok, bat.max_logit, ref.max_logit, diff, m16,
                });
                if (!finite_ok or bat.next_tok != ref.next_tok) return error.PrefillParityMismatch;
            }

            // Resumed multi-chunk parity: 500 + 25 vs single 525!
            try model.resetCache();
            _ = try model.prefill(v_ids[0..500], .flat);
            const res_split = try model.prefill(v_ids[500..525], .flat);
            try model.resetCache();
            const res_full = try model.prefill(v_ids[0..525], .flat);
            const res_finite = std.math.isFinite(res_split.max_logit) and std.math.isFinite(res_full.max_logit);
            const res_diff = if (res_finite) @abs(res_split.max_logit - res_full.max_logit) else std.math.nan(f32);
            std.debug.print("    Resumed 500+25 vs 525: tok_split={d} tok_full={d} match={} | |diff|={d:.4}\n", .{
                res_split.next_tok,
                res_full.next_tok,
                res_split.next_tok == res_full.next_tok,
                res_diff,
            });
            if (!res_finite or res_split.next_tok != res_full.next_tok) return error.PrefillParityMismatch;

            if (bench_mtp) {
                // Real PrefixSnapshot save/restore at 500 + 25 with MTP vs no-snapshot 500+25 AND fresh 525 MTP!
                try model.resetCache();
                _ = try model.prefillForMtp(v_ids[0..500]);
                const nosnap_res = try model.prefillForMtp(v_ids[500..525]);
                const nosnap_draft = try model.mtpDraftInitial(nosnap_res.next_tok);

                try model.resetCache();
                _ = try model.prefillForMtp(v_ids[0..500]);
                var snap = try model.capturePrefixSnapshot(allocator, v_ids[0..500], true);
                defer snap.deinit(allocator);
                const archived = try model.archiveLiveSnapshot(&snap, 0x1234, null);
                if (!archived) return error.PrefillParityMismatch;
                try model.resetCache();
                // Stale live snapshot must be rejected after resetCache() advances kv_gen!
                if (model.restorePrefixSnapshot(&snap)) |_| {
                    return error.PrefillParityMismatch;
                } else |_| {}
                const arch_hit = model.findBestArchiveMatch(v_ids[0..525], true, 0x1234) orelse return error.PrefillParityMismatch;
                const arch_info = try model.restoreFromKvArchive(arch_hit.slot);
                std.debug.print("    KV Archive 500-tok restore: backend={s} time={d:.2}ms\n", .{
                    @tagName(arch_info.backend),
                    @as(f64, @floatFromInt(arch_info.elapsed_ns)) / 1e6,
                });
                const snap_res = try model.prefillForMtp(v_ids[500..525]);
                const snap_draft = try model.mtpDraftInitial(snap_res.next_tok);

                try model.resetCache();
                const fresh_res = try model.prefillForMtp(v_ids[0..525]);
                const fresh_draft = try model.mtpDraftInitial(fresh_res.next_tok);
                std.debug.print("    Snapshot 500+25 MTP vs nosnap/fresh 525: tok={d}/{d}/{d} draft={d}/{d}/{d}\n", .{
                    snap_res.next_tok, nosnap_res.next_tok, fresh_res.next_tok, snap_draft, nosnap_draft, fresh_draft,
                });
                if (snap_res.next_tok != nosnap_res.next_tok or snap_draft != nosnap_draft or snap_res.max_logit != nosnap_res.max_logit) return error.PrefillParityMismatch;
                if (snap_res.next_tok != fresh_res.next_tok or snap_draft != fresh_draft) return error.PrefillParityMismatch;

                // Cached final S=512 MTP graph parity (cold + warm): 512 vs 500+12, and 1024 vs 512+500+12!
                const v512 = verify_512.?;
                try model.resetCache();
                _ = try model.prefillForMtp(v512[0..500]);
                const ref512_res = try model.prefillForMtp(v512[500..512]);
                const ref512_draft = try model.mtpDraftInitial(ref512_res.next_tok);
                for (0..2) |rep| {
                    try model.resetCache();
                    const c512_res = try model.prefillForMtp(v512[0..512]);
                    const c512_draft = try model.mtpDraftInitial(c512_res.next_tok);
                    std.debug.print("    Cached final S=512 MTP (rep={d}) vs 500+12: tok={d}/{d} draft={d}/{d}\n", .{
                        rep, c512_res.next_tok, ref512_res.next_tok, c512_draft, ref512_draft,
                    });
                    if (!std.math.isFinite(c512_res.max_logit) or !std.math.isFinite(ref512_res.max_logit)) return error.PrefillParityMismatch;
                    if (c512_res.next_tok != ref512_res.next_tok or c512_draft != ref512_draft) return error.PrefillParityMismatch;
                }

                const v1024 = verify_1024.?;
                try model.resetCache();
                _ = try model.prefillForMtp(v1024[0..512]);
                _ = try model.prefillForMtp(v1024[512..1012]);
                const ref1024_res = try model.prefillForMtp(v1024[1012..1024]);
                const ref1024_draft = try model.mtpDraftInitial(ref1024_res.next_tok);
                // Assert cold miss -> warm hit on cached continued final S=512 MTP graph (`is_first=0, is_last=1`)!
                const had_cont_final_before = (model.prefill512_mtp_graphs[0][0][0][1] != null);
                for (0..2) |rep| {
                    if (rep == 0 and prompt_tokens < 1024 and had_cont_final_before) return error.UnexpectedWarmGraphCache;
                    if (rep == 1 and model.prefill512_mtp_graphs[0][0][0][1] == null) return error.ExpectedWarmGraphCache;
                    try model.resetCache();
                    const c1024_res = try model.prefillForMtp(v1024[0..1024]);
                    const c1024_draft = try model.mtpDraftInitial(c1024_res.next_tok);
                    std.debug.print("    Cached final S=1024 MTP (rep={d}) vs 512+500+12: tok={d}/{d} draft={d}/{d}\n", .{
                        rep, c1024_res.next_tok, ref1024_res.next_tok, c1024_draft, ref1024_draft,
                    });
                    if (!std.math.isFinite(c1024_res.max_logit) or !std.math.isFinite(ref1024_res.max_logit)) return error.PrefillParityMismatch;
                    if (c1024_res.next_tok != ref1024_res.next_tok or c1024_draft != ref1024_draft) return error.PrefillParityMismatch;
                }

                const mtp_st = try runMtpGeneration(allocator, &model, v_ids[0..525], 32, false);
                defer allocator.free(mtp_st.toks);
                const pl_st = try runGeneration(allocator, &model, v_ids[0..525], 32, .flat);
                defer allocator.free(pl_st.toks);
                var m32: usize = 0;
                const nc = @min(mtp_st.toks.len, pl_st.toks.len);
                while (m32 < nc and mtp_st.toks[m32] == pl_st.toks[m32]) : (m32 += 1) {}
                std.debug.print("    MTP S=525 32-tok parity vs plain: {d}/{d} exact (accept={d}/{d})\n", .{
                    m32, nc, mtp_st.accepted, mtp_st.rounds,
                });
                if (m32 != nc or mtp_st.toks.len != pl_st.toks.len or nc < 16) return error.MtpParityMismatch;
            }
        }

        model_cleaned = true;
        try model.deinitChecked();
    }

    try sess.finishChecked(null);
}

pub fn cmdQwen4Mtp(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    if (args.len < 1) {
        std.debug.print(
            \\usage: tako qwen4-mtp <model_dir> [--gpu <idx|dbdf>] [--ids <csv> | --prompt <text>]
            \\                      [--tokens N] [--max-ctx N] [--kv-q8 | --kv-bf16]
            \\                      [--no-think] [--verify-parity] [--trace-imm]
            \\
        , .{});
        return error.MissingArgs;
    }

    const model_dir: []const u8 = args[0];
    var common: Qwen4CommonFlags = .{};
    var verify_parity = false;
    var trace_imm = false;

    var cur = cli_args.ArgCursor{ .args = args[1..] };
    while (cur.next()) |a| {
        if (try common.consume(&cur, a)) {
            continue;
        } else if (std.mem.eql(u8, a, "--verify-parity")) {
            verify_parity = true;
        } else if (std.mem.eql(u8, a, "--trace-imm")) {
            trace_imm = true;
        } else {
            std.debug.print("unexpected argument: {s}\n", .{a});
            return error.UnexpectedArgument;
        }
    }
    if (common.ids_csv != null and common.prompt_text != null) return error.AmbiguousPromptArgs;

    var prompt_bundle = try cli_args.Qwen4PromptBundle.load(
        allocator,
        model_dir,
        common.ids_csv,
        common.prompt_text,
        "Write a clean Zig function implementing binary search and explain its complexity.",
        common.no_think,
        qwen4.VOCAB,
    );
    defer prompt_bundle.deinit(allocator);
    const prompt_ids = prompt_bundle.prompt_ids;

    var sess: cli_args.NvCliSession = .{};
    try sess.initInPlace(common.gpu_sel, 256);
    errdefer sess.deinit();

    std.debug.print("tako qwen4-mtp on {s} (isa={s}, QMD=V0{d}.00, KV={s}, perf_boost={}, prompt_toks={d}, max_toks={d})\n", .{
        sess.dev.caps.name(),
        @tagName(sess.dev.caps.isa),
        sess.dev.nv.rm.classes.qmd_version,
        if (common.kv_q8) "Q8_0" else "BF16",
        sess.boosted,
        prompt_ids.len,
        common.max_tokens,
    });

    {
        const t_load0 = nowNs();
        var model = try qwen4.Qwen4Nv.initWithOptions(allocator, &sess.dev, model_dir, .{
            .max_ctx = common.max_ctx,
            .kv_q8 = common.kv_q8,
            .load_mtp = true,
            .skip_ple_madvise = true,
        });
        var model_cleaned = false;
        errdefer if (!model_cleaned) model.deinit();
        const t_load1 = nowNs();
        std.debug.print("  Model init: {d:.2} s (VRAM free after load={d} MiB)\n", .{
            @as(f64, @floatFromInt(t_load1 - t_load0)) / 1e9,
            (try sess.dev.queryFreeVram()) / (1024 * 1024),
        });

        const mtp_st = try runMtpGeneration(allocator, &model, prompt_ids, common.max_tokens, trace_imm);
        defer allocator.free(mtp_st.toks);

        if (prompt_bundle.tok_loaded) printDecodedText(allocator, &prompt_bundle.tk, mtp_st.toks);

        const dec_tps = if (mtp_st.decode_ms > 0) @as(f64, @floatFromInt(mtp_st.decode_toks)) * 1000.0 / mtp_st.decode_ms else 0;
        const acc_pct = if (mtp_st.rounds > 0) 100.0 * @as(f64, @floatFromInt(mtp_st.accepted)) / @as(f64, @floatFromInt(mtp_st.rounds)) else 0;
        const tok_per_round = if (mtp_st.rounds > 0) @as(f64, @floatFromInt(mtp_st.decode_toks)) / @as(f64, @floatFromInt(mtp_st.rounds)) else 0;

        std.debug.print("\nMTP Summary (1-submit fused S=2 verify+draft1, {d} dispatches/round):\n", .{mtp_st.dispatches});
        std.debug.print("  Prefill   : {d} toks in {d:.2} ms\n", .{ prompt_ids.len, mtp_st.prefill_ms });
        std.debug.print("  Decode    : {d} toks in {d:.2} ms ({d:.2} tok/s, {d:.2} ms/tok)\n", .{
            mtp_st.decode_toks,
            mtp_st.decode_ms,
            dec_tps,
            if (mtp_st.decode_toks > 0) mtp_st.decode_ms / @as(f64, @floatFromInt(mtp_st.decode_toks)) else 0,
        });
        std.debug.print("  MTP Stats : {d}/{d} accepted ({d:.1}%, {d:.2} tok/round) | verify={d:.2} ms | rollback/draft={d:.2} ms\n", .{
            mtp_st.accepted,
            mtp_st.rounds,
            acc_pct,
            tok_per_round,
            mtp_st.verify_ms,
            mtp_st.rollback_ms,
        });

        if (verify_parity) {
            const plain_st = try runGeneration(allocator, &model, prompt_ids, common.max_tokens, .flat);
            defer allocator.free(plain_st.toks);
            const plain_tps = if (plain_st.decode_ms > 0) @as(f64, @floatFromInt(plain_st.decode_toks)) * 1000.0 / plain_st.decode_ms else 0;
            const n_cmp = @min(mtp_st.toks.len, plain_st.toks.len);
            var matched: usize = 0;
            while (matched < n_cmp and mtp_st.toks[matched] == plain_st.toks[matched]) : (matched += 1) {}
            const exact = (matched == n_cmp and mtp_st.toks.len == plain_st.toks.len);
            std.debug.print("  Parity    : {d}/{d} exact vs plain S=1 ({d:.2} tok/s -> {d:.2}x speedup) | exact={}\n", .{
                matched,
                n_cmp,
                plain_tps,
                if (plain_tps > 0) dec_tps / plain_tps else 0,
                exact,
            });
            if (!exact) {
                std.debug.print("  MISMATCH at idx {d}: mtp={d} vs plain={d}\n", .{
                    matched,
                    if (matched < mtp_st.toks.len) mtp_st.toks[matched] else 0,
                    if (matched < plain_st.toks.len) plain_st.toks[matched] else 0,
                });
                return error.MtpParityMismatch;
            }
        }
        model_cleaned = true;
        try model.deinitChecked();
    }

    try sess.finishChecked(null);
}
