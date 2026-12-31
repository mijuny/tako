//! NV-4 Bare-Metal Replay Graph, Hardware QMD Chaining & Cross-Queue GPU Sync Test Suite (`tako replay-test`).

const std = @import("std");
const linux = std.os.linux;
const hal = @import("hal/nv/device.zig");
const nv_memory = hal.nv_memory;
const nv_replay = hal.nv_replay;
const kabi = @import("kernels/nv/abi.zig");
const sabi = @import("kernels/abi.zig");
const reg = @import("kernels/nv/registry.zig");

fn monotonicNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn splitmix32(seed: u32) u32 {
    var z = seed +% 0x9e3779b9;
    z = (z ^ (z >> 16)) *% 0x85ebca6b;
    z = (z ^ (z >> 13)) *% 0xc2b2ae35;
    return z ^ (z >> 16);
}

fn f32ToBf16Rne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

pub fn cmdReplayTest(allocator: std.mem.Allocator, gpu_selector: ?[]const u8) !void {
    var dev: hal.Device = .{};
    try dev.initNvidiaInPlace(gpu_selector);
    errdefer dev.deinit();
    try dev.initComputeEngine(128);
    const boosted = dev.enablePerfBoost();

    const free_before = try dev.queryFreeVram();
    std.debug.print("tako replay-test on {s} (isa={s}, QMD=V0{d}.00, perf_boost={})\n", .{
        dev.caps.name(),
        @tagName(dev.caps.isa),
        dev.nv.rm.classes.qmd_version,
        boosted,
    });

    // Scoped workload so all buffers/graphs/kernels release strictly BEFORE dev.deinitChecked().
    {
        const add_art = try reg.getKernel(dev.caps.isa, .add);
        var k_add = try dev.loadKernel(add_art.cubin, add_art.entry);
        defer dev.unloadKernel(&k_add);

        const rms_art = try reg.getKernel(dev.caps.isa, .rmsnorm);
        var k_rms = try dev.loadKernel(rms_art.cubin, rms_art.entry);
        defer dev.unloadKernel(&k_rms);

        const aff_art = try reg.getKernel(dev.caps.isa, .affine8);
        var k_aff = try dev.loadKernel(aff_art.cubin, aff_art.entry);
        defer dev.unloadKernel(&k_aff);

        // =========================================================================
        // Test 1: Cross-Queue GPU-Only Pipeline (CE upload -> Compute [rmsnorm -> affine8] -> CE readback)
        // CPU waits ONLY on final C2 completion! Tests BOTH .flat AND .chained modes with alternating inputs!
        // =========================================================================
        {
            const dim: u32 = 1024;
            const m: u32 = 512;
            const gs: u32 = 64;
            const gpr: u32 = dim / gs;
            const x_bytes: u64 = dim * 2;
            const w_bytes: u64 = @as(u64, m) * dim;
            const sb_bytes: u64 = @as(u64, m) * gpr * 2;
            const y_bytes: u64 = @as(u64, m) * 4;

            var h_x = try dev.allocBuffer(x_bytes, .host_upload_wc, .control_low40, true);
            defer dev.freeBuffer(&h_x);
            var h_rw = try dev.allocBuffer(x_bytes, .host_upload_wc, .control_low40, true);
            defer dev.freeBuffer(&h_rw);
            var h_w = try dev.allocBuffer(w_bytes, .host_upload_wc, .bulk, true);
            defer dev.freeBuffer(&h_w);
            var h_s = try dev.allocBuffer(sb_bytes, .host_upload_wc, .control_low40, true);
            defer dev.freeBuffer(&h_s);
            var h_b = try dev.allocBuffer(sb_bytes, .host_upload_wc, .control_low40, true);
            defer dev.freeBuffer(&h_b);
            var h_y = try dev.allocBuffer(y_bytes, .host_readback_cached, .control_low40, true);
            defer dev.freeBuffer(&h_y);

            var d_x = try dev.allocBuffer(x_bytes, .vram_local, .bulk, false);
            defer dev.freeBuffer(&d_x);
            var d_rw = try dev.allocBuffer(x_bytes, .vram_local, .bulk, false);
            defer dev.freeBuffer(&d_rw);
            var d_mid = try dev.allocBuffer(x_bytes, .vram_local, .bulk, false);
            defer dev.freeBuffer(&d_mid);
            var d_w = try dev.allocBuffer(w_bytes, .vram_local, .bulk, false);
            defer dev.freeBuffer(&d_w);
            var d_s = try dev.allocBuffer(sb_bytes, .vram_local, .bulk, false);
            defer dev.freeBuffer(&d_s);
            var d_b = try dev.allocBuffer(sb_bytes, .vram_local, .bulk, false);
            defer dev.freeBuffer(&d_b);
            var d_y = try dev.allocBuffer(y_bytes, .vram_local, .bulk, false);
            defer dev.freeBuffer(&d_y);

            // Initialize static weights once.
            const rws = h_rw.hostSliceAs(u16).?;
            for (0..dim) |i| rws[i] = f32ToBf16Rne(0.75 + @as(f32, @floatFromInt(splitmix32(@intCast(i + 1)) & 0xff)) / 512.0);
            const ws_u32 = h_w.hostSliceAs(u32).?;
            for (0..ws_u32.len) |i| ws_u32[i] = splitmix32(@intCast(i * 19 + 3));
            const ss = h_s.hostSliceAs(u16).?;
            const bs = h_b.hostSliceAs(u16).?;
            for (0..@as(usize, m) * gpr) |i| {
                const u = splitmix32(@intCast(i * 23 + 9));
                const sc: f32 = 0.002 + (@as(f32, @floatFromInt(u & 0xff)) / 255.0) * 0.003;
                ss[i] = f32ToBf16Rne(sc);
                bs[i] = f32ToBf16Rne(-sc * 128.0);
            }
            nv_memory.cpuStoreFence();
            try dev.copySync(&d_rw, 0, &h_rw, 0, x_bytes, 2_000_000_000);
            try dev.copySync(&d_w, 0, &h_w, 0, w_bytes, 2_000_000_000);
            try dev.copySync(&d_s, 0, &h_s, 0, sb_bytes, 2_000_000_000);
            try dev.copySync(&d_b, 0, &h_b, 0, sb_bytes, 2_000_000_000);

            const rms_args: sabi.RmsNormArgs = .{
                .x_addr = d_x.gpu_va,
                .w_addr = d_rw.gpu_va,
                .out_addr = d_mid.gpu_va,
                .dim = dim,
                .eps = 1e-6,
                .flags = 0, // bf16 -> bf16
            };
            const aff_args: kabi.Affine8Args = .{
                .x_addr = d_mid.gpu_va,
                .w_addr = d_w.gpu_va,
                .s_addr = d_s.gpu_va,
                .b_addr = d_b.gpu_va,
                .y_addr = d_y.gpu_va,
                .m = m,
                .k = dim,
                .group_size = gs,
                .out_f32 = 1,
            };

            const modes = [_]nv_replay.ReplayMode{ .flat, .chained };
            for (modes) |mode| {
                var g = nv_replay.NvReplayGraph.init(allocator);
                defer g.deinit(&dev.nv.rm, &dev.nv.uvm, &dev.nv.mem, &dev.nv.compute);

                _ = try g.addDispatch(&k_rms, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&rms_args), 0);
                g.addBarrier();
                _ = try g.addDispatch(&k_aff, .{ (m + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&aff_args), 0);
                try g.compile(&dev.nv.rm, &dev.nv.uvm, &dev.nv.mem, mode);

                // Run 4 alternating randomized inputs in the SAME VAs with ZERO CPU wait between CE -> Compute -> CE!
                for (0..4) |round| {
                    const xs = h_x.hostSliceAs(u16).?;
                    for (0..dim) |i| {
                        const u = splitmix32(@intCast(round * 10007 + i * 31 + 17));
                        xs[i] = f32ToBf16Rne((@as(f32, @floatFromInt(u & 0xffff)) / 16384.0) - 2.0);
                    }
                    // Poison output host buffer before GPU-only pipeline runs!
                    const ys = h_y.hostSliceAs(f32).?;
                    @memset(ys, -99999.0);
                    nv_memory.cpuStoreFence();

                    // Step 1: CE uploads x -> signals C1
                    const c1 = try dev.copyAsync(&d_x, 0, &h_x, 0, x_bytes);
                    // Step 2: Compute GPU-waits C1, runs rmsnorm -> affine8 -> signals G1
                    const g1 = try g.submitAsyncAfter(&dev.nv.rm, &dev.nv.compute, dev.nv.copy.chan.sem_buf.gpu_va, c1.value);
                    // Step 3: CE GPU-waits G1, reads back y -> signals C2
                    const c2 = try dev.nv.copy.copyAsyncAfter(&dev.nv.rm, &h_y, 0, &d_y, 0, y_bytes, dev.nv.compute.chan.sem_buf.gpu_va, g1.value);
                    // CPU waits ONLY on C2!
                    try dev.nv.copy.chan.wait(c2, 5_000_000_000);

                    if (!g.verifyTailSemGuards()) return error.TailSemGuardClobbered;

                    // Verify exact CPU reference for rmsnorm -> affine8
                    var norm_ref: [dim]u16 = undefined;
                    var sum_sq: f64 = 0.0;
                    for (0..dim) |i| {
                        const v = @as(f64, bf16ToF32(xs[i]));
                        sum_sq += v * v;
                    }
                    const inv_r = 1.0 / @sqrt(sum_sq / @as(f64, dim) + 1e-6);
                    for (0..dim) |i| {
                        const v = @as(f64, bf16ToF32(xs[i])) * inv_r * @as(f64, bf16ToF32(rws[i]));
                        norm_ref[i] = f32ToBf16Rne(@floatCast(v));
                    }

                    const w_u8 = h_w.hostSlice().?;
                    var max_abs: f64 = 0.0;
                    for (0..m) |row| {
                        var acc: f64 = 0.0;
                        for (0..gpr) |gi| {
                            const sc = @as(f64, bf16ToF32(ss[row * gpr + gi]));
                            const bi = @as(f64, bf16ToF32(bs[row * gpr + gi]));
                            for (0..gs) |j| {
                                const xv = @as(f64, bf16ToF32(norm_ref[gi * gs + j]));
                                const qv: f64 = @floatFromInt(w_u8[row * dim + gi * gs + j]);
                                acc += xv * (qv * sc + bi);
                            }
                        }
                        const got = @as(f64, ys[row]);
                        if (!std.math.isFinite(got)) return error.ReplayNonFinite;
                        max_abs = @max(max_abs, @abs(got - acc));
                    }
                    if (!std.math.isFinite(max_abs) or max_abs > 5e-3) {
                        std.debug.print("FAIL: cross-queue {s} round={d} max_abs={e:.3}\n", .{ @tagName(mode), round, max_abs });
                        return error.CrossQueueParityFailed;
                    }
                }
                try g.deinitChecked(&dev.nv.rm, &dev.nv.uvm, &dev.nv.mem, &dev.nv.compute);
                std.debug.print("  [OK] cross-queue GPU-only pipeline ({s}): CE(C1)->Comp[rmsnorm->affine8](G1)->CE(C2) x4 alternating rounds exact\n", .{
                    @tagName(mode),
                });
            }

            try dev.drainAll(2_000_000_000);
            try dev.freeBufferChecked(&d_y);
            try dev.freeBufferChecked(&d_b);
            try dev.freeBufferChecked(&d_s);
            try dev.freeBufferChecked(&d_w);
            try dev.freeBufferChecked(&d_mid);
            try dev.freeBufferChecked(&d_rw);
            try dev.freeBufferChecked(&d_x);
            try dev.freeBufferChecked(&h_y);
            try dev.freeBufferChecked(&h_b);
            try dev.freeBufferChecked(&h_s);
            try dev.freeBufferChecked(&h_w);
            try dev.freeBufferChecked(&h_rw);
            try dev.freeBufferChecked(&h_x);
        }

        // =========================================================================
        // Test 2: Chain length scaling & latency benchmark (N = 1, 2, 16, 65, 256)
        // Compares immediate (N kicks) vs flat replay (1 kick) vs hardware QMD chaining (1 kick, 10 dwords!)
        // PLUS 10x in-place CB0 patching without recompilation!
        // =========================================================================
        {
            const n_elems: u32 = 1024;
            const bytes: u64 = n_elems * 4;

            var h_in = try dev.allocBuffer(bytes, .host_upload_wc, .control_low40, true);
            defer dev.freeBuffer(&h_in);
            var h_zero = try dev.allocBuffer(bytes, .host_upload_wc, .control_low40, true);
            defer dev.freeBuffer(&h_zero);
            var h_out = try dev.allocBuffer(bytes, .host_readback_cached, .control_low40, true);
            defer dev.freeBuffer(&h_out);

            var d_a = try dev.allocBuffer(bytes, .vram_local, .bulk, false);
            defer dev.freeBuffer(&d_a);
            var d_b = try dev.allocBuffer(bytes, .vram_local, .bulk, false);
            defer dev.freeBuffer(&d_b);
            var d_zero = try dev.allocBuffer(bytes, .vram_local, .bulk, false);
            defer dev.freeBuffer(&d_zero);

            const in_s = h_in.hostSliceAs(u32).?;
            for (0..n_elems) |i| in_s[i] = splitmix32(@intCast(i + 123));
            @memset(h_zero.hostSlice().?, 0);
            nv_memory.cpuStoreFence();
            try dev.copySync(&d_zero, 0, &h_zero, 0, bytes, 2_000_000_000);

            const chain_lens = [_]usize{ 1, 2, 16, 65, 256 };
            for (chain_lens) |chain_n| {
                // Ping-pong: step i reads (i%2==0 ? d_a : d_b), adds d_zero + (i+1), writes (i%2==0 ? d_b : d_a).
                // Total added across chain_n sequential steps = sum_{i=1..chain_n} i = chain_n*(chain_n+1)/2!
                // If ANY step ran out of order or was skipped, final output will NOT match!
                const final_buf = if ((chain_n & 1) == 1) &d_b else &d_a;
                const expected_delta: u32 = @intCast((chain_n * (chain_n + 1)) / 2);

                // --- Immediate baseline (N separate kicks) ---
                try dev.copySync(&d_a, 0, &h_in, 0, bytes, 2_000_000_000);
                var imm_times: [7]u64 = undefined;
                for (0..7) |it| {
                    try dev.copySync(&d_a, 0, &h_in, 0, bytes, 2_000_000_000);
                    const t0 = monotonicNs();
                    var last_c = hal.completion.Completion.none;
                    for (0..chain_n) |step| {
                        const src_va = if ((step & 1) == 0) d_a.gpu_va else d_b.gpu_va;
                        const dst_va = if ((step & 1) == 0) d_b.gpu_va else d_a.gpu_va;
                        const a: kabi.AddArgs = .{
                            .a_addr = src_va,
                            .b_addr = d_zero.gpu_va,
                            .out_addr = dst_va,
                            .n = n_elems,
                            .bias = @intCast(step + 1),
                        };
                        last_c = try dev.dispatchAsync(&k_add, .{ 4, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&a), 0);
                    }
                    try dev.nv.compute.chan.wait(last_c, 5_000_000_000);
                    imm_times[it] = monotonicNs() - t0;
                }
                std.mem.sort(u64, &imm_times, {}, std.sort.asc(u64));

                // --- Flat replay & Chained QMD replay ---
                var flat_med_ns: u64 = 0;
                var chained_med_ns: u64 = 0;
                var chained_submit_ns: u64 = 0;

                for ([_]nv_replay.ReplayMode{ .flat, .chained }) |mode| {
                    var g = nv_replay.NvReplayGraph.init(allocator);
                    defer g.deinit(&dev.nv.rm, &dev.nv.uvm, &dev.nv.mem, &dev.nv.compute);

                    for (0..chain_n) |step| {
                        const src_va = if ((step & 1) == 0) d_a.gpu_va else d_b.gpu_va;
                        const dst_va = if ((step & 1) == 0) d_b.gpu_va else d_a.gpu_va;
                        const a: kabi.AddArgs = .{
                            .a_addr = src_va,
                            .b_addr = d_zero.gpu_va,
                            .out_addr = dst_va,
                            .n = n_elems,
                            .bias = @intCast(step + 1),
                        };
                        _ = try g.addDispatch(&k_add, .{ 4, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&a), 0);
                        if (step + 1 < chain_n) g.addBarrier();
                    }
                    try g.compile(&dev.nv.rm, &dev.nv.uvm, &dev.nv.mem, mode);

                    var times: [11]u64 = undefined;
                    var sub_times: [11]u64 = undefined;
                    for (0..11) |it| {
                        try dev.copySync(&d_a, 0, &h_in, 0, bytes, 2_000_000_000);
                        const t0 = monotonicNs();
                        const c = try g.submitAsync(&dev.nv.rm, &dev.nv.compute);
                        const t_sub = monotonicNs() - t0;
                        try dev.nv.compute.chan.wait(c, 5_000_000_000);
                        times[it] = monotonicNs() - t0;
                        sub_times[it] = t_sub;
                    }
                    std.mem.sort(u64, &times, {}, std.sort.asc(u64));
                    std.mem.sort(u64, &sub_times, {}, std.sort.asc(u64));

                    try dev.copySync(&h_out, 0, final_buf, 0, bytes, 2_000_000_000);
                    const out_s = h_out.hostSliceAs(u32).?;
                    for (0..n_elems) |i| {
                        if (out_s[i] != in_s[i] +% expected_delta) {
                            std.debug.print("FAIL: chain N={d} mode={s} mismatch at {d}: got=0x{x} exp=0x{x}\n", .{
                                chain_n, @tagName(mode), i, out_s[i], in_s[i] +% expected_delta,
                            });
                            return error.ChainReplayMismatch;
                        }
                    }
                    if (!g.verifyTailSemGuards()) return error.TailSemGuardClobbered;

                    // Extra check on N=256 chained: patch node 0's bias 10 times without recompiling!
                    if (chain_n == 256 and mode == .chained) {
                        for (1..11) |patch_it| {
                            const extra_bias: u32 = @intCast(patch_it * 100);
                            const new_bias: u32 = 1 + extra_bias;
                            try g.patchArgs(&dev.nv.compute, 0, @offsetOf(kabi.AddArgs, "bias"), std.mem.asBytes(&new_bias));
                            try dev.copySync(&d_a, 0, &h_in, 0, bytes, 2_000_000_000);
                            const c = try g.submitAsync(&dev.nv.rm, &dev.nv.compute);
                            try dev.nv.compute.chan.wait(c, 5_000_000_000);
                            try dev.copySync(&h_out, 0, final_buf, 0, bytes, 2_000_000_000);
                            for (0..n_elems) |i| {
                                if (out_s[i] != in_s[i] +% expected_delta +% extra_bias) {
                                    return error.PatchReplayMismatch;
                                }
                            }
                        }
                        std.debug.print("  [OK] 10x zero-recompile CB0 patch replays on 256-node chained QMD graph exact!\n", .{});
                    }

                    if (mode == .flat) {
                        flat_med_ns = times[5];
                    } else {
                        chained_med_ns = times[5];
                        chained_submit_ns = sub_times[5];
                    }
                    try g.deinitChecked(&dev.nv.rm, &dev.nv.uvm, &dev.nv.mem, &dev.nv.compute);
                }

                std.debug.print("  [OK] chain N={d:>3}: immediate={d:>6.1} us | flat={d:>6.1} us | chained={d:>6.1} us (CPU submit={d:.1} us)\n", .{
                    chain_n,
                    @as(f64, @floatFromInt(imm_times[3])) / 1000.0,
                    @as(f64, @floatFromInt(flat_med_ns)) / 1000.0,
                    @as(f64, @floatFromInt(chained_med_ns)) / 1000.0,
                    @as(f64, @floatFromInt(chained_submit_ns)) / 1000.0,
                });
            }

            try dev.drainAll(2_000_000_000);
            try dev.freeBufferChecked(&d_zero);
            try dev.freeBufferChecked(&d_b);
            try dev.freeBufferChecked(&d_a);
            try dev.freeBufferChecked(&h_out);
            try dev.freeBufferChecked(&h_zero);
            try dev.freeBufferChecked(&h_in);
        }

        // =========================================================================
        // Test 3: GPFIFO+PB ring wraparound (>2x 64 KiB PB wrap) & 64-bit timeline
        // semaphore rollover across 2^32 (proves torn-read filter in NvChannel).
        // =========================================================================
        {
            const wrap_iters: usize = 1100;
            const wrap_stride: usize = 256;
            const buf_bytes: u64 = 320 * 1024;
            var h_src = try dev.allocBuffer(buf_bytes, .host_upload_wc, .bulk, true);
            defer dev.freeBuffer(&h_src);
            var d_vram = try dev.allocBuffer(buf_bytes, .vram_local, .bulk, false);
            defer dev.freeBuffer(&d_vram);
            var h_dst = try dev.allocBuffer(buf_bytes, .host_readback_cached, .bulk, true);
            defer dev.freeBuffer(&h_dst);

            const src_s = h_src.hostSlice().?;
            const dst_s = h_dst.hostSlice().?;
            for (0..wrap_iters) |it| {
                @memset(src_s[it * wrap_stride .. (it + 1) * wrap_stride], @truncate((it *% 7) +% 3));
            }
            nv_memory.cpuStoreFence();
            for (0..wrap_iters) |it| {
                const off: u64 = @as(u64, it) * wrap_stride;
                _ = try dev.copyAsync(&d_vram, off, &h_src, off, wrap_stride);
                _ = try dev.copyAsync(&h_dst, off, &d_vram, off, wrap_stride);
            }
            try dev.nv.copy.chan.drain(5_000_000_000);
            for (0..wrap_iters) |it| {
                const expected_m: u8 = @truncate((it *% 7) +% 3);
                for (dst_s[it * wrap_stride .. (it + 1) * wrap_stride]) |b| {
                    if (b != expected_m) return error.WrapVerificationFailed;
                }
            }
            std.debug.print("  [OK] GPFIFO+PB wraparound ({d}x2={d} kicks, >2x PB wrap, seq={d})\n", .{
                wrap_iters, wrap_iters * 2, dev.nv.copy.chan.completed_seq,
            });

            try dev.nv.copy.chan.setSeqBaseline(0x0000_0000_ffff_fffe);
            for (0..5) |it| {
                const marker: u8 = @truncate(0x50 + it);
                @memset(src_s[0..256], marker);
                nv_memory.cpuStoreFence();
                try dev.copySync(&d_vram, 0, &h_src, 0, 256, 2_000_000_000);
                try dev.copySync(&h_dst, 0, &d_vram, 0, 256, 2_000_000_000);
                for (dst_s[0..256]) |b| {
                    if (b != marker) return error.RolloverVerificationFailed;
                }
            }
            const final_seq = dev.nv.copy.chan.readCompletedSeq();
            if (final_seq != 0x0000_0001_0000_0008) return error.RolloverSeqMismatch;
            std.debug.print("  [OK] 64-bit semaphore rollover across 2^32 (completed_seq=0x{x})\n", .{final_seq});

            try dev.freeBufferChecked(&h_dst);
            try dev.freeBufferChecked(&d_vram);
            try dev.freeBufferChecked(&h_src);
        }

        try dev.unloadKernelChecked(&k_aff);
        try dev.unloadKernelChecked(&k_rms);
        try dev.unloadKernelChecked(&k_add);
    }

    const free_after = try dev.queryFreeVram();
    std.debug.print("  VRAM free before={d} MiB, after={d} MiB, active_allocs={d}\n", .{
        free_before / (1024 * 1024),
        free_after / (1024 * 1024),
        dev.nv.mem.active_allocations,
    });
    try dev.deinitChecked();
    std.debug.print("PASS: NV-4 flat replay, hardware QMD chaining, CB0 patching & cross-queue GPU sync verified.\n", .{});
}
