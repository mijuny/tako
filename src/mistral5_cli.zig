//! CLI runner for bare-metal Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) on NVIDIA RTX GPUs.

const std = @import("std");
const hal = @import("hal/device.zig");
const mistral5 = @import("models/mistral5_nv.zig");
const tok_mod = @import("tokenizer.zig");
const m5_tpl = @import("mistral_chat_template.zig");
const sampler = @import("sampler.zig");

pub fn cmdMistral5Gen(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var gpu_sel: ?[]const u8 = null;
    var model_dir: []const u8 = "/data/models/mistral5-nano-95b-a7b";
    var prompt: []const u8 = "Kerro lyhyesti suomeksi, mikä on RTX 5090.";
    var max_tokens: usize = 64;
    var max_ctx: u32 = 4096;
    var vram_mb: u64 = 0;
    var hybrid_moe: bool = true;
    var fp8_dense: bool = true;
    var cpu_threads: usize = 0;
    var raw_mode: bool = false;
    var effort: m5_tpl.MistralEffort = .low;
    var temperature: f32 = 0.0;
    var profile_mode: bool = false;
    var use_mtp: bool = false;
    var prompt_repeat: usize = 1;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--gpu") and i + 1 < args.len) {
            i += 1;
            gpu_sel = args[i];
        } else if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, a, "--prompt") and i + 1 < args.len) {
            i += 1;
            prompt = args[i];
        } else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--max-ctx") and i + 1 < args.len) {
            i += 1;
            max_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--vram-mb") and i + 1 < args.len) {
            i += 1;
            vram_mb = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, a, "--no-hybrid")) {
            hybrid_moe = false;
        } else if (std.mem.eql(u8, a, "--no-fp8-dense")) {
            fp8_dense = false;
        } else if (std.mem.eql(u8, a, "--cpu-threads") and i + 1 < args.len) {
            i += 1;
            cpu_threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--raw")) {
            raw_mode = true;
        } else if (std.mem.eql(u8, a, "--effort") and i + 1 < args.len) {
            i += 1;
            effort = try m5_tpl.MistralEffort.parse(args[i]);
        } else if (std.mem.eql(u8, a, "--temp") and i + 1 < args.len) {
            i += 1;
            temperature = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--profile")) {
            profile_mode = true;
        } else if (std.mem.eql(u8, a, "--mtp")) {
            use_mtp = true;
        } else if (std.mem.eql(u8, a, "--prompt-repeat") and i + 1 < args.len) {
            i += 1;
            prompt_repeat = @max(1, try std.fmt.parseInt(usize, args[i], 10));
        } else {
            std.debug.print("unknown flag: {s}\n", .{a});
            return error.InvalidArgument;
        }
    }

    std.debug.print("Loading Tekken v15 tokenizer from {s}...\n", .{model_dir});
    var tokenizer = try tok_mod.Tokenizer.initFromDir(allocator, model_dir);
    defer tokenizer.deinit();
    if (tokenizer.vocab_size != mistral5.VOCAB) {
        std.debug.print("Mistral 5 tokenizer vocab_size mismatch: got {d}, expected {d}\n", .{ tokenizer.vocab_size, mistral5.VOCAB });
        return error.TokenizerVocabMismatch;
    }
    std.debug.print("Tokenizer ready: vocab={d} kind={s}\n", .{ tokenizer.id_to_bytes.len, @tagName(tokenizer.pretok) });

    const prompt_ids: []u32 = if (raw_mode)
        try tokenizer.encode(allocator, prompt, true)
    else blk: {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        try ids.append(allocator, tok_mod.TEKKEN_BOS);
        try ids.append(allocator, tok_mod.TEKKEN_MODEL_SETTINGS);
        var cfg_buf: [64]u8 = undefined;
        const cfg_str = try std.fmt.bufPrint(&cfg_buf, "{{\"reasoning_effort\": \"{s}\"}}", .{effort.str()});
        try tokenizer.encodeAppend(cfg_str, false, &ids, allocator);
        try ids.append(allocator, tok_mod.TEKKEN_MODEL_SETTINGS_END);
        try ids.append(allocator, tok_mod.TEKKEN_INST);
        for (0..prompt_repeat) |_| {
            try tokenizer.encodeAppend(prompt, false, &ids, allocator);
        }
        try ids.append(allocator, tok_mod.TEKKEN_INST_END);
        if (effort == .none) {
            try ids.append(allocator, tok_mod.TEKKEN_THINK);
            try ids.append(allocator, tok_mod.TEKKEN_THINK_END);
        }
        break :blk try ids.toOwnedSlice(allocator);
    };
    defer allocator.free(prompt_ids);
    std.debug.print("Prompt tokens ({d}): ", .{prompt_ids.len});
    for (prompt_ids[0..@min(prompt_ids.len, 24)]) |id| {
        std.debug.print("{d} ", .{id});
    }
    if (prompt_ids.len > 24) std.debug.print("...", .{});
    std.debug.print("\n", .{});

    var dev: hal.Device = .{};
    try dev.initNvidiaInPlace(gpu_sel);
    errdefer dev.deinit();
    try dev.initComputeEngine(512);
    const boosted = dev.enablePerfBoost();
    const free_before = try dev.queryFreeVram();
    std.debug.print("GPU ready: {s} (isa={s}, perf_boost={}, free_vram={d} MiB)\n", .{
        dev.caps.name(),
        @tagName(dev.caps.isa),
        boosted,
        free_before / (1024 * 1024),
    });

    {
        var model = try mistral5.Mistral5Nv.init(allocator, &dev, model_dir, .{
            .max_ctx = max_ctx,
            .vram_budget_mb = vram_mb,
            .hybrid_moe = hybrid_moe,
            .cpu_threads = cpu_threads,
            .fp8_dense = fp8_dense,
            .use_mtp = use_mtp,
        });
        model.profile_enabled = profile_mode;
        defer {
            model.deinitChecked() catch |e| {
                std.debug.print("Model teardown error: {}\n", .{e});
            };
        }

        const samp_cfg: ?sampler.SampleConfig = if (temperature > 0.0) .{
            .temperature = temperature,
            .top_p = 0.95,
            .top_k = 40,
        } else null;
        var rng = std.Random.Xoshiro256.init(0x5A17_0005);

        const pf = try model.prefillTokens(prompt_ids, samp_cfg, &rng, null);
        const pf_ms = @as(f64, @floatFromInt(pf.elapsed_ns)) / 1e6;
        const pf_tps = @as(f64, @floatFromInt(prompt_ids.len)) / (@as(f64, @floatFromInt(@max(pf.elapsed_ns, 1))) / 1e9);
        std.debug.print("\nPrefill: {d} tok in {d:.1} ms ({d:.1} tok/s), first_tok={d}\n", .{
            prompt_ids.len,
            pf_ms,
            pf_tps,
            pf.token_id,
        });

        std.debug.print("--- OUTPUT ---\n", .{});
        var cur = pf.token_id;
        var gen_count: usize = 0;
        var dec_steps: usize = 0;
        var decode_ns: u64 = 0;
        var mtp_verifies: usize = 0;
        var mtp_accepts: usize = 0;

        if (use_mtp and model.canMtpDraft() and max_tokens > 1 and cur != mistral5.EOS_TOKEN_ID) {
            const piece0 = tokenizer.tokenBytes(cur);
            if (piece0.len > 0) std.debug.print("{s}", .{piece0});
            gen_count += 1;

            var draft = try model.mtpDraftInitial(cur);
            while (gen_count < max_tokens) {
                if (model.pos + 2 > model.max_ctx) {
                    const st = try model.decodeOne(cur, samp_cfg, &rng, null);
                    dec_steps += 1;
                    decode_ns += st.elapsed_ns;
                    cur = st.token_id;
                    if (cur == mistral5.EOS_TOKEN_ID) break;
                    const p = tokenizer.tokenBytes(cur);
                    if (p.len > 0) std.debug.print("{s}", .{p});
                    gen_count += 1;
                    continue;
                }
                const want_next = (gen_count + 2 < max_tokens);
                const res = try model.stepVerifyAndDraft(cur, draft, samp_cfg, &rng, null, want_next);
                mtp_verifies += 1;
                decode_ns += res.elapsed_ns;

                if (res.accepted) {
                    mtp_accepts += 1;
                    dec_steps += 2;
                    if (res.tok0 == mistral5.EOS_TOKEN_ID) break;
                    const p0 = tokenizer.tokenBytes(res.tok0);
                    if (p0.len > 0) std.debug.print("{s}", .{p0});
                    gen_count += 1;
                    if (gen_count >= max_tokens or res.tok1 == mistral5.EOS_TOKEN_ID) break;
                    const p1 = tokenizer.tokenBytes(res.tok1);
                    if (p1.len > 0) std.debug.print("{s}", .{p1});
                    gen_count += 1;
                    cur = res.tok1;
                    draft = res.next_draft;
                } else {
                    dec_steps += 1;
                    if (res.tok0 == mistral5.EOS_TOKEN_ID) break;
                    const p0 = tokenizer.tokenBytes(res.tok0);
                    if (p0.len > 0) std.debug.print("{s}", .{p0});
                    gen_count += 1;
                    cur = res.tok0;
                    draft = res.next_draft;
                }
            }
        } else {
            while (gen_count < max_tokens) {
                if (cur == mistral5.EOS_TOKEN_ID) break;
                const piece = tokenizer.tokenBytes(cur);
                if (piece.len > 0) {
                    std.debug.print("{s}", .{piece});
                }
                gen_count += 1;
                if (gen_count >= max_tokens) break;

                const st = try model.decodeOne(cur, samp_cfg, &rng, null);
                dec_steps += 1;
                decode_ns += st.elapsed_ns;
                cur = st.token_id;
            }
        }
        std.debug.print("\n--- END ---\n", .{});

        const dec_ms = @as(f64, @floatFromInt(decode_ns)) / 1e6;
        const dec_tps = if (dec_steps > 0 and decode_ns > 0)
            @as(f64, @floatFromInt(dec_steps)) / (@as(f64, @floatFromInt(decode_ns)) / 1e9)
        else
            0.0;
        const total_hits = model.tier.stats.vram_hits + model.tier.stats.ram_hits;
        const hit_pct = if (total_hits > 0) 100.0 * @as(f64, @floatFromInt(model.tier.stats.vram_hits)) / @as(f64, @floatFromInt(total_hits)) else 0.0;
        if (profile_mode) model.profile.printReport();
        if (mtp_verifies > 0) {
            const acc_pct = 100.0 * @as(f64, @floatFromInt(mtp_accepts)) / @as(f64, @floatFromInt(mtp_verifies));
            std.debug.print(
                "Decode (MTP S=2): {d} tok in {d:.1} ms ({d:.2} tok/s) | accept={d}/{d} ({d:.1}%) | VRAM hit={d:.1}% ({d}/{d}) | cpu_exp={d} | dma_promos={d}\n",
                .{
                    dec_steps,
                    dec_ms,
                    dec_tps,
                    mtp_accepts,
                    mtp_verifies,
                    acc_pct,
                    hit_pct,
                    model.tier.stats.vram_hits,
                    total_hits,
                    model.tier.stats.cpu_experts,
                    model.tier.stats.dma_promotions,
                },
            );
        } else {
            std.debug.print(
                "Decode: {d} tok in {d:.1} ms ({d:.2} tok/s) | VRAM hit={d:.1}% ({d}/{d}) | cpu_exp={d} | dma_promos={d}\n",
                .{
                    dec_steps,
                    dec_ms,
                    dec_tps,
                    hit_pct,
                    model.tier.stats.vram_hits,
                    total_hits,
                    model.tier.stats.cpu_experts,
                    model.tier.stats.dma_promotions,
                },
            );
        }
    }

    const free_after = try dev.queryFreeVram();
    const leak_mb: i64 = @divTrunc(@as(i64, @intCast(free_before)) - @as(i64, @intCast(free_after)), 1024 * 1024);
    try dev.deinitChecked();
    const active = dev.nv.mem.active_allocations;
    std.debug.print("VRAM check: before={d} MiB after={d} MiB delta={d} MiB active_allocs={d}\n", .{
        free_before / (1024 * 1024),
        free_after / (1024 * 1024),
        leak_mb,
        active,
    });
    if (active != 0 or leak_mb > 4) return error.VramLeakDetected;
}
