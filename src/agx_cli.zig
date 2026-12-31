//! Bare-Metal Apple AGX CLI entrypoint façade (bring-up + Mistral 5 Nano + Qwen4).
//! Zero libc, zero libdrm, zero libvulkan.

const std = @import("std");
const agx_dev = @import("hal/apple/agx_device.zig");
const m5_kernel_test = @import("agx/m5_kernel_test.zig");
const m5_bench = @import("agx/m5_bench.zig");
const bringup = @import("agx/bringup_cli.zig");
const mistral5_agx = @import("models/mistral5_agx.zig");
const qwen4_agx = @import("models/qwen4_agx.zig");
const tok_mod = @import("tokenizer.zig");
const m5_tpl = @import("mistral_chat_template.zig");
const sampler = @import("sampler.zig");

pub const AgxCliError = bringup.AgxCliError;
pub const cmdAgxProbe = bringup.cmdAgxProbe;

fn openAgxDevice(allocator: std.mem.Allocator, render_node: ?[]const u8, uma_mb: u64) !agx_dev.AgxDevice {
    const dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = render_node, .uma_mb = uma_mb });
    std.debug.print("AGX ready: {s} (chip={s}, cores={d}, uma_budget={d} MiB)\n", .{
        dev.probe.path(),
        @tagName(dev.chip),
        dev.probe.params.activeCoreCount(),
        dev.uma_budget_bytes / (1024 * 1024),
    });
    return dev;
}

fn rateTokPerSec(tokens: usize, elapsed_ns: u64) f64 {
    if (tokens == 0 or elapsed_ns == 0) return 0.0;
    return @as(f64, @floatFromInt(tokens)) / (@as(f64, @floatFromInt(elapsed_ns)) / 1e9);
}

pub fn cmdAgxM5KernelTest(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    const common = try bringup.parseCommonArgs(args);
    try m5_kernel_test.cmdAgxM5KernelTest(allocator, common.render_node, common.uma_mb);
}

pub fn cmdAgxM5Bench(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    const common = try bringup.parseCommonArgs(args);
    try m5_bench.cmdAgxM5Bench(allocator, common.render_node, common.uma_mb);
}

pub fn cmdAgxM5MtpTest(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var render_node: ?[]const u8 = null;
    var model_dir: []const u8 = "";
    var uma_mb: u64 = 0;
    var n_gen: usize = 64;
    var swap_eh: bool = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--render") and i + 1 < args.len) {
            i += 1;
            render_node = args[i];
        } else if (std.mem.eql(u8, a, "--uma-mb") and i + 1 < args.len) {
            i += 1;
            uma_mb = try std.fmt.parseInt(u64, args[i], 10);
        } else if ((std.mem.eql(u8, a, "--tokens") or std.mem.eql(u8, a, "-n")) and i + 1 < args.len) {
            i += 1;
            n_gen = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--swap-eh")) {
            swap_eh = true;
        } else if (!std.mem.startsWith(u8, a, "--") and model_dir.len == 0) {
            model_dir = a;
        }
    }
    if (model_dir.len == 0) return error.MissingModelPath;
    try m5_bench.cmdAgxM5MtpTest(allocator, model_dir, render_node, uma_mb, n_gen, swap_eh);
}

pub fn cmdAgxMistral5Gen(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var render_node: ?[]const u8 = null;
    var model_dir: []const u8 = "/data/models/mistral5-nano-95b-a7b";
    var prompt: []const u8 = "Kerro lyhyesti suomeksi, mikä on Apple M1 Ultra.";
    var max_tokens: usize = 64;
    var max_ctx: u32 = 8192;
    var uma_mb: u64 = 0;
    var fp8_dense: bool = true;
    var all_barriers: bool = false;
    var ane_prefill: bool = false;
    var ane_fault_mi: ?usize = null;
    var ane_fault_stage: mistral5_agx.Mistral5Agx.AneFaultStage = .w1;
    var raw_mode: bool = false;
    var effort: m5_tpl.MistralEffort = .low;
    var temperature: f32 = 0.0;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a: []const u8 = args[i];
        if (std.mem.eql(u8, a, "--render-node") and i + 1 < args.len) {
            i += 1;
            render_node = args[i];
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
        } else if (std.mem.eql(u8, a, "--uma-mb") and i + 1 < args.len) {
            i += 1;
            uma_mb = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, a, "--no-fp8-dense")) {
            fp8_dense = false;
        } else if (std.mem.eql(u8, a, "--all-barriers")) {
            all_barriers = true;
        } else if (std.mem.eql(u8, a, "--ane-prefill")) {
            ane_prefill = true;
        } else if (std.mem.eql(u8, a, "--ane-fault-mi") and i + 1 < args.len) {
            i += 1;
            ane_fault_mi = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--ane-fault-stage") and i + 1 < args.len) {
            i += 1;
            ane_fault_stage = std.meta.stringToEnum(mistral5_agx.Mistral5Agx.AneFaultStage, args[i]) orelse {
                std.debug.print("unknown --ane-fault-stage: {s} (expected gdp|w1|wo|sh)\n", .{args[i]});
                return AgxCliError.InvalidCliArg;
            };
        } else if (std.mem.eql(u8, a, "--raw")) {
            raw_mode = true;
        } else if (std.mem.eql(u8, a, "--effort") and i + 1 < args.len) {
            i += 1;
            effort = try m5_tpl.MistralEffort.parse(args[i]);
        } else if (std.mem.eql(u8, a, "--temp") and i + 1 < args.len) {
            i += 1;
            temperature = try std.fmt.parseFloat(f32, args[i]);
        } else {
            std.debug.print("unknown flag: {s}\n", .{a});
            return AgxCliError.InvalidCliArg;
        }
    }

    std.debug.print("Loading Tekken v15 tokenizer from {s}...\n", .{model_dir});
    var tokenizer = try tok_mod.Tokenizer.initFromDir(allocator, model_dir);
    defer tokenizer.deinit();
    if (tokenizer.vocab_size != mistral5_agx.VOCAB) {
        std.debug.print("Mistral 5 tokenizer vocab_size mismatch: got {d}, expected {d}\n", .{ tokenizer.vocab_size, mistral5_agx.VOCAB });
        return error.TokenizerVocabMismatch;
    }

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
        try tokenizer.encodeAppend(prompt, false, &ids, allocator);
        try ids.append(allocator, tok_mod.TEKKEN_INST_END);
        break :blk try ids.toOwnedSlice(allocator);
    };
    defer allocator.free(prompt_ids);

    var dev = try openAgxDevice(allocator, render_node, uma_mb);
    errdefer dev.deinit();

    {
        var model = try mistral5_agx.Mistral5Agx.init(allocator, &dev, model_dir, .{
            .max_ctx = max_ctx,
            .fp8_dense = fp8_dense,
            .all_barriers = all_barriers,
            .ane_prefill = ane_prefill,
        });
        model.ane_inject_fault_mi = ane_fault_mi;
        model.ane_inject_fault_stage = ane_fault_stage;
        defer model.deinitChecked() catch |e| std.debug.print("Mistral5Agx teardown error: {}\n", .{e});

        const samp_cfg: ?sampler.SampleConfig = if (temperature > 0.0) .{ .temperature = temperature, .top_p = 0.95, .top_k = 40 } else null;
        var rng = std.Random.Xoshiro256.init(0x5A17_0005);

        const pf = try model.prefillTokens(prompt_ids, samp_cfg, &rng, null);
        std.debug.print("\nPrefill: {d} tok in {d:.1} ms ({d:.1} tok/s), first_tok={d}\n--- OUTPUT ---\n", .{
            prompt_ids.len, @as(f64, @floatFromInt(pf.elapsed_ns)) / 1e6, rateTokPerSec(prompt_ids.len, pf.elapsed_ns), pf.token_id,
        });

        var cur = pf.token_id;
        var gen_count: usize = 0;
        var dec_steps: usize = 0;
        var decode_ns: u64 = 0;
        while (gen_count < max_tokens) {
            if (cur == mistral5_agx.EOS_TOKEN_ID) break;
            const piece = tokenizer.tokenBytes(cur);
            if (piece.len > 0) std.debug.print("{s}", .{piece});
            gen_count += 1;
            if (gen_count >= max_tokens) break;
            const st = try model.decodeOne(cur, samp_cfg, &rng, null);
            dec_steps += 1;
            decode_ns += st.elapsed_ns;
            cur = st.token_id;
        }
        std.debug.print("\n--- END ---\nDecode: {d} tok in {d:.1} ms ({d:.2} tok/s) | UMA allocated={d} MiB\n", .{
            dec_steps, @as(f64, @floatFromInt(decode_ns)) / 1e6, rateTokPerSec(dec_steps, decode_ns), dev.uma_allocated_bytes / (1024 * 1024),
        });

        const ast = model.aneStats();
        if (ast.requested) {
            const c_f: f64 = @floatFromInt(@max(ast.chunks_executed, 1));
            std.debug.print(
                "ANE Prefill: active={} quarantined={} chunks={d} max|x|={d:.3} max|y|={d:.3} nf={d} ane_mib={d} active_bos={d}\n" ++
                    "ANE Phase ms/chunk: open={d:.1} gdp_split={d:.1} (ane={d:.1}) w1_tot={d:.1} (ane={d:.1}) mid={d:.1} w2_tot={d:.1} (ane={d:.1}) post={d:.1}\n",
                .{
                    ast.active,                                                 ast.quarantined,                                             ast.chunks_executed,                                       ast.max_abs_x,                                           ast.max_abs_y,
                    ast.total_non_finite,                                       ast.ane_bytes / (1024 * 1024),                               ast.active_bos,                                            @as(f64, @floatFromInt(ast.prof_open_ns)) / (1e6 * c_f), @as(f64, @floatFromInt(ast.prof_gdp_split_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_gdp_ane_ns)) / (1e6 * c_f), @as(f64, @floatFromInt(ast.prof_w1_total_ns)) / (1e6 * c_f), @as(f64, @floatFromInt(ast.prof_w1_ane_ns)) / (1e6 * c_f), @as(f64, @floatFromInt(ast.prof_mid_ns)) / (1e6 * c_f),  @as(f64, @floatFromInt(ast.prof_w2_total_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_w2_ane_ns)) / (1e6 * c_f),  @as(f64, @floatFromInt(ast.prof_post_ns)) / (1e6 * c_f),
                },
            );
        }
    }

    try dev.deinitChecked();
    std.debug.print("AGX teardown: active_allocs=0, active_syncobjs=0, live_binds=0 (CLEAN)\n", .{});
}

/// Bare-metal Qwen4-35B-A3B inference, S=2 MTP & snapshot parity verifier on Apple AGX.
pub fn cmdAgxQwen4Gen(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var model_dir: ?[]const u8 = null;
    var render_node: ?[]const u8 = null;
    var prompt: []const u8 = "What is 2 + 2? Answer in one short sentence.";
    var max_tokens: usize = 64;
    var max_ctx: u32 = 8192;
    var uma_mb: u64 = 48000;
    var use_mtp: bool = false;
    var check_parity: bool = false;
    var do_profile: bool = false;
    var enable_ane: bool = false;
    var ane_fault_at: u64 = 0;
    var repeat_prompt: usize = 1;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a: []const u8 = args[i];
        if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, a, "--render") and i + 1 < args.len) {
            i += 1;
            render_node = args[i];
        } else if (std.mem.eql(u8, a, "--prompt") and i + 1 < args.len) {
            i += 1;
            prompt = args[i];
        } else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--max-ctx") and i + 1 < args.len) {
            i += 1;
            max_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--uma-mb") and i + 1 < args.len) {
            i += 1;
            uma_mb = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, a, "--repeat") and i + 1 < args.len) {
            i += 1;
            repeat_prompt = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--mtp")) {
            use_mtp = true;
        } else if (std.mem.eql(u8, a, "--ane-prefill")) {
            enable_ane = true;
        } else if (std.mem.eql(u8, a, "--ane-fault-at") and i + 1 < args.len) {
            i += 1;
            ane_fault_at = try std.fmt.parseInt(u64, args[i], 10);
            enable_ane = true;
        } else if (std.mem.eql(u8, a, "--parity")) {
            check_parity = true;
            use_mtp = true;
        } else if (std.mem.eql(u8, a, "--profile")) {
            do_profile = true;
            use_mtp = true;
        } else if (model_dir == null and !std.mem.startsWith(u8, a, "--")) {
            model_dir = a;
        }
    }

    const dir = model_dir orelse {
        std.debug.print("Usage: tako agx-qwen4-gen --model <dir> [--render <node>] [--prompt <text>] [--max-tokens N] [--max-ctx N] [--uma-mb N] [--mtp] [--parity] [--profile] [--repeat N] [--ane-prefill] [--ane-fault-at N]\n", .{});
        return error.InvalidArg;
    };

    var tok = try tok_mod.Tokenizer.initFromDir(allocator, dir);
    defer tok.deinit();

    var prompt_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer prompt_buf.deinit(allocator);
    for (0..@max(repeat_prompt, 1)) |ri| {
        if (ri > 0) try prompt_buf.append(allocator, '\n');
        try prompt_buf.appendSlice(allocator, prompt);
    }
    const formatted = try std.fmt.allocPrint(
        allocator,
        "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        .{prompt_buf.items},
    );
    defer allocator.free(formatted);
    const prompt_ids = try tok.encode(allocator, formatted, true);
    defer allocator.free(prompt_ids);

    var dev = try openAgxDevice(allocator, render_node, uma_mb);
    errdefer dev.deinit();

    {
        const t_load0 = agx_dev.clockMonotonicNs();
        var model = try qwen4_agx.Qwen4Agx.init(allocator, &dev, dir, .{
            .max_ctx = max_ctx,
            .load_mtp = use_mtp or check_parity,
            .enable_ane_prefill = enable_ane,
        });
        defer model.deinitChecked() catch |e| std.debug.print("Qwen4Agx teardown error: {}\n", .{e});
        if (ane_fault_at != 0) model.setAneFaultInjectAt(ane_fault_at);
        std.debug.print("Qwen4Agx loaded in {d:.2} s | weights={d} MiB | UMA total={d} MiB | mtp={} | ane={}\n", .{
            @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t_load0)) / 1e9,
            model.wstore.totalBytes() / (1024 * 1024),
            dev.uma_allocated_bytes / (1024 * 1024),
            model.mtp != null,
            model.isAnePrefillActive(),
        });

        if (do_profile) {
            try model.profileBreakdown();
            return;
        }

        var s1_out: std.ArrayListUnmanaged(u32) = .empty;
        defer s1_out.deinit(allocator);

        if (!use_mtp or check_parity) {
            const t0 = agx_dev.clockMonotonicNs();
            const pf = try model.prefillBatch(prompt_ids, true);
            const pf_ns = agx_dev.clockMonotonicNs() - t0;
            std.debug.print("S=1 Prefill: {d} tok in {d:.1} ms ({d:.1} tok/s), first_tok={d} (max_logit={d:.3})\n--- S=1 OUTPUT ---\n", .{
                prompt_ids.len, @as(f64, @floatFromInt(pf_ns)) / 1e6, rateTokPerSec(prompt_ids.len, pf_ns), pf.next_tok, pf.max_logit,
            });

            var cur = pf.next_tok;
            const td0 = agx_dev.clockMonotonicNs();
            var steps: usize = 0;
            while (s1_out.items.len < max_tokens) {
                if (cur == qwen4_agx.EOS_TOKEN_ID) break;
                try s1_out.append(allocator, cur);
                const piece = tok.tokenBytes(cur);
                if (piece.len > 0) std.debug.print("{s}", .{piece});
                if (s1_out.items.len >= max_tokens or model.pos >= model.max_ctx) break;
                cur = (try model.stepOne(cur)).next_tok;
                steps += 1;
            }
            const td_ns = agx_dev.clockMonotonicNs() - td0;
            std.debug.print("\n--- END ---\nS=1 Decode: {d} tok in {d:.1} ms ({d:.2} tok/s)\n", .{
                steps, @as(f64, @floatFromInt(td_ns)) / 1e6, rateTokPerSec(steps, td_ns),
            });
        }

        if (use_mtp) {
            model.resetCache();
            const t0 = agx_dev.clockMonotonicNs();
            const pf = try model.prefillForMtp(prompt_ids);
            const pf_ns = agx_dev.clockMonotonicNs() - t0;
            std.debug.print("MTP Prefill: {d} tok in {d:.1} ms ({d:.1} tok/s), first_tok={d} (max_logit={d:.3})\n", .{
                prompt_ids.len, @as(f64, @floatFromInt(pf_ns)) / 1e6, rateTokPerSec(prompt_ids.len, pf_ns), pf.next_tok, pf.max_logit,
            });

            var snap_opt: ?qwen4_agx.AgxQwen4PrefixSnapshot = if (check_parity)
                try model.captureAgxPrefixSnapshot(allocator, prompt_ids, true)
            else
                null;
            defer if (snap_opt) |*s| s.deinit(allocator);

            var mtp_out: std.ArrayListUnmanaged(u32) = .empty;
            defer mtp_out.deinit(allocator);
            var cur = pf.next_tok;
            var draft: u32 = 0;
            var draft_primed = false;
            if (max_tokens > 1 and cur != qwen4_agx.EOS_TOKEN_ID and model.pos + 2 <= model.max_ctx and !qwen4_agx.Qwen4Agx.crossesSplitBucket(model.pos, 2)) {
                draft = try model.mtpDraftInitial(cur);
                draft_primed = true;
            }
            var accepts: usize = 0;
            var rounds: usize = 0;

            const td0 = agx_dev.clockMonotonicNs();
            if (!check_parity) std.debug.print("--- MTP OUTPUT ---\n", .{});
            while (mtp_out.items.len < max_tokens) {
                if (cur == qwen4_agx.EOS_TOKEN_ID) break;
                try mtp_out.append(allocator, cur);
                if (!check_parity) {
                    const piece = tok.tokenBytes(cur);
                    if (piece.len > 0) std.debug.print("{s}", .{piece});
                }
                if (mtp_out.items.len >= max_tokens) break;
                if (model.pos + 2 > model.max_ctx or model.mtp_pos + 2 > model.max_ctx) {
                    if (model.pos >= model.max_ctx) break;
                    model.rewindToTail();
                    cur = (try model.stepOne(cur)).next_tok;
                    draft_primed = false;
                    continue;
                }
                if (qwen4_agx.Qwen4Agx.crossesSplitBucket(model.pos, 2)) {
                    model.rewindToTail();
                    cur = (try model.prefillForMtpChunk(&.{cur}, true, null)).next_tok;
                    draft_primed = false;
                    continue;
                }
                if (!draft_primed) {
                    model.rewindToTail();
                    draft = try model.mtpDraftInitial(cur);
                    draft_primed = true;
                }

                const pos0 = model.pos;
                const vr = try model.stepVerifyAndDraft(cur, draft);
                rounds += 1;
                if (vr.tok0 == draft) {
                    accepts += 1;
                    model.commitFastAccept(pos0);
                    if (draft == qwen4_agx.EOS_TOKEN_ID) break;
                    try mtp_out.append(allocator, draft);
                    if (!check_parity) {
                        const piece = tok.tokenBytes(draft);
                        if (piece.len > 0) std.debug.print("{s}", .{piece});
                    }
                    cur = vr.tok1;
                    draft = vr.spec_next_draft;
                } else {
                    const next_pos = pos0 + 1;
                    const need_more = (mtp_out.items.len + 1 < max_tokens and vr.tok0 != qwen4_agx.EOS_TOKEN_ID and next_pos + 2 <= model.max_ctx and !qwen4_agx.Qwen4Agx.crossesSplitBucket(next_pos, 2));
                    draft = try model.mtpRollbackAndDraft(pos0, vr.tok0, need_more);
                    draft_primed = need_more;
                    cur = vr.tok0;
                }
            }
            const td_ns = agx_dev.clockMonotonicNs() - td0;
            const gen_n = if (mtp_out.items.len > 1) mtp_out.items.len - 1 else 0;
            std.debug.print("\nMTP Decode: {d} tok in {d:.1} ms ({d:.2} tok/s, acc={d}/{d} = {d:.1}%)\n", .{
                gen_n,                                                                                               @as(f64, @floatFromInt(td_ns)) / 1e6, rateTokPerSec(gen_n, td_ns), accepts, rounds,
                if (rounds > 0) 100.0 * @as(f64, @floatFromInt(accepts)) / @as(f64, @floatFromInt(rounds)) else 0.0,
            });

            if (check_parity) {
                var mismatches: usize = 0;
                const n_cmp = @min(s1_out.items.len, mtp_out.items.len);
                for (0..n_cmp) |idx| {
                    if (s1_out.items[idx] != mtp_out.items[idx]) {
                        std.debug.print("MTP PARITY MISMATCH at idx={d}: s1={d} mtp={d}\n", .{ idx, s1_out.items[idx], mtp_out.items[idx] });
                        mismatches += 1;
                    }
                }
                if (s1_out.items.len != mtp_out.items.len) {
                    std.debug.print("MTP LENGTH MISMATCH: s1={d} mtp={d}\n", .{ s1_out.items.len, mtp_out.items.len });
                    mismatches += 1;
                }

                model.resetCache();
                try model.restoreAgxPrefixSnapshot(&snap_opt.?);
                var r_tok = pf.next_tok;
                var snap_mismatches: usize = 0;
                const check_k = @min(@as(usize, 16), s1_out.items.len);
                for (0..check_k) |idx| {
                    if (r_tok != s1_out.items[idx]) {
                        std.debug.print("SNAPSHOT PARITY MISMATCH at idx={d}: s1={d} snap={d}\n", .{ idx, s1_out.items[idx], r_tok });
                        snap_mismatches += 1;
                    }
                    if (idx + 1 < check_k) r_tok = (try model.stepOne(r_tok)).next_tok;
                }
                std.debug.print("PARITY CHECK: mtp_mismatches={d}/{d} snap_mismatches={d}/{d} snap_mib={d:.1}\n", .{
                    mismatches,                                                         n_cmp, snap_mismatches, check_k,
                    @as(f64, @floatFromInt(snap_opt.?.byteSize())) / (1024.0 * 1024.0),
                });

                // Raw BF16 logit bitwise parity check across both S=2 rows inside buckets:
                // direct (bank 0), post-accept (bank 1), rejected wrong-draft step itself +
                // post-rollback, post-rollback from pos-1, and bank 1 directly at pos.
                var logit_mismatches: usize = 0;
                var skipped_probes: usize = 0;
                if (prompt_ids.len >= 2 and prompt_ids.len + 4 <= max_ctx and !qwen4_agx.Qwen4Agx.crossesSplitBucket(@intCast(prompt_ids.len), 4)) {
                    const bp_prompt = try model.verifyS2LogitBitwiseParity(allocator, prompt_ids);
                    logit_mismatches += reportBitwiseParity(bp_prompt);
                } else {
                    skipped_probes += 1;
                    std.debug.print("BITWISE LOGIT PARITY SKIPPED (prompt pos={d}, need >=2 tokens, 4-token non-edge window, and 4 spare slots in max_ctx={d})\n", .{ prompt_ids.len, max_ctx });
                }

                // In-bucket (pos+1) % num_splits == 0 / pv_dec split-chunk boundaries that fit max_ctx.
                const in_bucket_lens = [_]usize{ 263, 1039, 4127, 8447, 16639, 32770 };
                for (in_bucket_lens) |elen| {
                    if (elen + 4 > max_ctx) {
                        skipped_probes += 1;
                        std.debug.print("BITWISE LOGIT PARITY SKIPPED (pos={d}, need 4 spare slots in max_ctx={d})\n", .{ elen, max_ctx });
                        continue;
                    }
                    const etoks = try allocator.alloc(u32, elen);
                    defer allocator.free(etoks);
                    for (0..elen) |ei| etoks[ei] = @intCast(500 + (ei * 37) % 10000);
                    const bp_e = try model.verifyS2LogitBitwiseParity(allocator, etoks);
                    logit_mismatches += reportBitwiseParity(bp_e);
                }

                // All 7 splitBucket transition edges: verify stepVerifyAndDraft rejects them with
                // error.SplitBucketEdgeUnsupported and one cached tracked S=1 step + MTP resume
                // at pos+1 matches sequential S=1 bitwise.
                const edge_lens = [_]usize{ 255, 1023, 4095, 8191, 16383, 32767, 65535 };
                for (edge_lens) |elen| {
                    if (elen + 4 > max_ctx) {
                        skipped_probes += 1;
                        std.debug.print("SPLIT EDGE GUARD SKIPPED (pos={d}, need 4 spare slots in max_ctx={d})\n", .{ elen, max_ctx });
                        continue;
                    }
                    const etoks = try allocator.alloc(u32, elen);
                    defer allocator.free(etoks);
                    for (0..elen) |ei| etoks[ei] = @intCast(500 + (ei * 37) % 10000);
                    const ep = try model.verifySplitBucketEdgeFallback(allocator, etoks);
                    std.debug.print("SPLIT EDGE GUARD (pos={d}, s1={d:.2}ms): rejected={} edge_s1_diffs={d} post_edge_s2=({d},{d})/{d}\n", .{
                        ep.pos,           ep.edge_s1_ms,            ep.guard_rejected,
                        ep.edge_s1_diffs, ep.post_edge_slot0_diffs, ep.post_edge_slot1_diffs,
                        qwen4_agx.VOCAB,
                    });
                    logit_mismatches += ep.totalDiffs();
                }
                if (skipped_probes > 0) {
                    std.debug.print("BITWISE LOGIT PARITY SUMMARY: skipped={d} probes (exceed max_ctx={d})\n", .{ skipped_probes, max_ctx });
                }

                if (mismatches != 0 or snap_mismatches != 0 or logit_mismatches != 0) return error.ParityMismatch;
            }
        }
    }

    try dev.deinitChecked();
    std.debug.print("AGX teardown: active_allocs=0, active_syncobjs=0, live_binds=0 (CLEAN)\n", .{});
}

fn reportBitwiseParity(bp: qwen4_agx.Qwen4Agx.BitwiseLogitParity) usize {
    std.debug.print(
        "BITWISE LOGIT PARITY (pos={d}, {d:.2}ms): direct=({d},{d}) post_acc=({d},{d}) rej_cur=({d},{d}) post_rej=({d},{d}) prev_rej=({d},{d}) bank1=({d},{d})/{d} (tok0 {d}/{d}, tok1 {d}/{d})\n",
        .{
            bp.pos,                  bp.s2_ms,
            bp.slot0_diffs,          bp.slot1_diffs,
            bp.acc_slot0_diffs,      bp.acc_slot1_diffs,
            bp.rej_cur_slot0_diffs,  bp.rej_cur_slot1_diffs,
            bp.rej_slot0_diffs,      bp.rej_slot1_diffs,
            bp.prev_rej_slot0_diffs, bp.prev_rej_slot1_diffs,
            bp.bank1_slot0_diffs,    bp.bank1_slot1_diffs,
            qwen4_agx.VOCAB,         bp.s1_tok0,
            bp.s2_tok0,              bp.s1_tok1,
            bp.s2_tok1,
        },
    );
    return bp.totalDiffs();
}

test {
    _ = bringup;
}
