//! NV-3 Bare-Metal Compute Verification & Benchmark Suite:
//! - `launch-test`: QMDv3/v5 launch (`nano_add` odd length + 80-kick ring wraparound, `nano_reduce_f32` multi-warp shared-mem)
//! - `membw`: Streaming DRAM bandwidth beyond L2 with verified non-zero XOR checksum
//! - `kernel-test rmsnorm`: Weighted & weightless BF16/F32 RMSNorm parity + latency
//! - `kernel-test affine8`: 8-bit affine quantized MatVec (`gs=64/128`, `S=1/4`, BF16/F32) parity + DRAM GB/s

const std = @import("std");
const linux = std.os.linux;
const hal = @import("hal/device.zig");
const nv_memory = hal.nv_memory;
const kabi = @import("kernels/abi.zig");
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
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040); // NaN
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn sortU64(slice: []u64) void {
    var i: usize = 1;
    while (i < slice.len) : (i += 1) {
        const key = slice[i];
        var j = i;
        while (j > 0 and slice[j - 1] > key) : (j -= 1) {
            slice[j] = slice[j - 1];
        }
        slice[j] = key;
    }
}

pub fn cmdLaunchTest(gpu_selector: ?[]const u8) !void {
    var dev: hal.Device = .{};
    try dev.initNvidiaInPlace(gpu_selector);
    errdefer dev.deinit();

    // Use gp_entries=128 so 80 back-to-back async kicks genuinely pressure the 64-slot QMD/CB0 ring!
    try dev.initComputeEngine(128);
    _ = dev.enablePerfBoost();

    const free_before = try dev.queryFreeVram();
    std.debug.print("tako launch-test on {s} (isa={s}, QMD=V0{d}.00, compute=0x{x}, token=0x{x})\n", .{
        dev.caps.name(),
        @tagName(dev.caps.isa),
        dev.nv.rm.classes.qmd_version,
        dev.nv.rm.classes.compute,
        dev.nv.compute.chan.work_submit_token,
    });

    // --- Test A: nano_add with odd n=10007, guard poison, and 80 disjoint-slice async kicks across QMD ring wraparound ---
    {
        const art = try reg.getKernel(dev.caps.isa, .add);
        var kern = try dev.loadKernel(art.cubin, art.entry);
        defer dev.unloadKernel(&kern);

        const n: u32 = 10007;
        const kicks: u32 = 80;
        const guard_elems: usize = 64;
        const stride_elems: usize = 10240; // >= n + 2*guard_elems
        const in_elems: usize = n + 2 * guard_elems;
        const in_bytes: u64 = in_elems * 4;
        const out_bytes: u64 = @as(u64, kicks) * stride_elems * 4;

        var h_a = try dev.allocBuffer(in_bytes, .host_upload_wc, .control_low40, true);
        defer dev.freeBuffer(&h_a);
        var h_b = try dev.allocBuffer(in_bytes, .host_upload_wc, .control_low40, true);
        defer dev.freeBuffer(&h_b);
        var h_out = try dev.allocBuffer(out_bytes, .host_readback_cached, .control_low40, true);
        defer dev.freeBuffer(&h_out);

        var d_a = try dev.allocBuffer(in_bytes, .vram_local, .bulk, false);
        defer dev.freeBuffer(&d_a);
        var d_b = try dev.allocBuffer(in_bytes, .vram_local, .bulk, false);
        defer dev.freeBuffer(&d_b);
        var d_out = try dev.allocBuffer(out_bytes, .vram_local, .bulk, false);
        defer dev.freeBuffer(&d_out);

        const a_s = h_a.hostSliceAs(u32).?;
        const b_s = h_b.hostSliceAs(u32).?;
        const out_s = h_out.hostSliceAs(u32).?;
        const poison: u32 = 0xdead_beef;
        @memset(a_s, poison);
        @memset(b_s, poison);
        @memset(out_s, poison);

        for (0..n) |i| {
            a_s[guard_elems + i] = splitmix32(@intCast(i * 3 + 1));
            b_s[guard_elems + i] = splitmix32(@intCast(i * 7 + 5));
        }
        nv_memory.cpuStoreFence();

        try dev.copySync(&d_a, 0, &h_a, 0, in_bytes, 2_000_000_000);
        try dev.copySync(&d_b, 0, &h_b, 0, in_bytes, 2_000_000_000);
        try dev.copySync(&d_out, 0, &h_out, 0, out_bytes, 2_000_000_000);

        const grid_x: u32 = (n + 255) / 256;
        const in_byte_off: u64 = guard_elems * 4;
        var last_c = hal.completion.Completion.none;

        var k: u32 = 0;
        while (k < kicks) : (k += 1) {
            const out_slice_off: u64 = (@as(u64, k) * stride_elems + guard_elems) * 4;
            const args: kabi.AddArgs = .{
                .a_addr = d_a.gpu_va + in_byte_off,
                .b_addr = d_b.gpu_va + in_byte_off,
                .out_addr = d_out.gpu_va + out_slice_off,
                .n = n,
                .bias = 0x1000 + k * 17,
            };
            last_c = try dev.dispatchAsync(&kern, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), 0);
        }
        try dev.nv.compute.chan.wait(last_c, 2_000_000_000);
        try dev.copySync(&h_out, 0, &d_out, 0, out_bytes, 2_000_000_000);

        // Verify ALL 80 distinct outputs and ALL poison guards!
        for (0..kicks) |ki| {
            const base = ki * stride_elems;
            const bias: u32 = 0x1000 + @as(u32, @intCast(ki)) * 17;
            for (0..guard_elems) |i| {
                if (out_s[base + i] != poison or out_s[base + guard_elems + n + i] != poison) {
                    std.debug.print("FAIL: nano_add guard clobber at kick={d} idx={d}\n", .{ ki, i });
                    return error.GuardClobbered;
                }
            }
            for (0..n) |i| {
                const exp = a_s[guard_elems + i] +% b_s[guard_elems + i] +% bias;
                const got = out_s[base + guard_elems + i];
                if (got != exp) {
                    std.debug.print("FAIL: nano_add mismatch at kick={d} idx={d}: got=0x{x} exp=0x{x}\n", .{ ki, i, got, exp });
                    return error.AddMismatch;
                }
            }
        }

        try dev.unloadKernelChecked(&kern);
        std.debug.print("  [OK] nano_add: n={d} ALL {d} distinct async outputs exact (64-slot QMD ring wraparound, 0 guard clobbers)\n", .{
            n, kicks,
        });
    }

    // --- Test B: nano_reduce_f32 multi-warp shared memory + warp shuffle reduction ---
    {
        const art = try reg.getKernel(dev.caps.isa, .reduce_f32);
        var kern = try dev.loadKernel(art.cubin, art.entry);
        defer dev.unloadKernel(&kern);

        const n: u32 = 131077;
        const num_blocks: u32 = 128;
        const in_bytes: u64 = @as(u64, n) * 4;
        const out_bytes: u64 = @as(u64, num_blocks) * 4;

        var h_in = try dev.allocBuffer(in_bytes, .host_upload_wc, .control_low40, true);
        defer dev.freeBuffer(&h_in);
        var h_out = try dev.allocBuffer(out_bytes, .host_readback_cached, .control_low40, true);
        defer dev.freeBuffer(&h_out);
        var d_in = try dev.allocBuffer(in_bytes, .vram_local, .bulk, false);
        defer dev.freeBuffer(&d_in);
        var d_out = try dev.allocBuffer(out_bytes, .vram_local, .bulk, false);
        defer dev.freeBuffer(&d_out);

        const in_s = h_in.hostSliceAs(f32).?;
        var cpu_sum: f64 = 0.0;
        for (0..n) |i| {
            const u = splitmix32(@intCast(i + 42));
            const v: f32 = (@as(f32, @floatFromInt(u & 0xffff)) / 65536.0) - 0.35;
            in_s[i] = v;
            cpu_sum += @as(f64, v);
        }
        nv_memory.cpuStoreFence();

        try dev.copySync(&d_in, 0, &h_in, 0, in_bytes, 2_000_000_000);
        const args: kabi.ReduceArgs = .{
            .in_addr = d_in.gpu_va,
            .out_addr = d_out.gpu_va,
            .n = n,
        };
        try dev.dispatchSync(&kern, .{ num_blocks, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), 0, 2_000_000_000);
        try dev.copySync(&h_out, 0, &d_out, 0, out_bytes, 2_000_000_000);

        const out_s = h_out.hostSliceAs(f32).?;
        var gpu_sum: f64 = 0.0;
        for (out_s[0..num_blocks]) |v| {
            if (!std.math.isFinite(v)) return error.ReduceNonFinite;
            gpu_sum += @as(f64, v);
        }

        const abs_err = @abs(gpu_sum - cpu_sum);
        const rel_err = abs_err / @max(@abs(cpu_sum), 1e-6);
        if (!std.math.isFinite(rel_err) or rel_err > 1e-4) return error.ReduceMismatch;
        std.debug.print("  [OK] nano_reduce_f32: n={d} blocks={d} gpu={d:.6} cpu={d:.6} rel_err={e:.2}\n", .{
            n, num_blocks, gpu_sum, cpu_sum, rel_err,
        });

        try dev.unloadKernelChecked(&kern);
    }

    const free_after = try dev.queryFreeVram();
    std.debug.print("  VRAM free before={d} MiB, after={d} MiB, active_allocs={d}\n", .{
        free_before / (1024 * 1024),
        free_after / (1024 * 1024),
        dev.nv.mem.active_allocations,
    });
    try dev.deinitChecked();
    std.debug.print("PASS: NV-3 bare-metal QMD launch, shared-memory reduction & checked teardown clean.\n", .{});
}

pub fn cmdMembw(gpu_selector: ?[]const u8) !void {
    var dev: hal.Device = .{};
    try dev.initNvidiaInPlace(gpu_selector);
    errdefer dev.deinit();
    try dev.initComputeEngine(64);
    const boosted = dev.enablePerfBoost();

    const free_before = try dev.queryFreeVram();
    const total_bytes: u64 = if (free_before >= 4 * 1024 * 1024 * 1024)
        512 * 1024 * 1024
    else if (free_before >= 512 * 1024 * 1024)
        256 * 1024 * 1024
    else
        128 * 1024 * 1024;

    const num_vec4: u32 = @intCast(total_bytes / 16);
    const num_blocks: u32 = 1024;

    std.debug.print("tako membw on {s} (isa={s}, buffer={d} MiB, grid={d}x256, perf_boost={})\n", .{
        dev.caps.name(),
        @tagName(dev.caps.isa),
        total_bytes / (1024 * 1024),
        num_blocks,
        boosted,
    });

    // Scoped workload lifetime so all defers finish strictly BEFORE dev.deinitChecked()!
    {
        const art = try reg.getKernel(dev.caps.isa, .membw);
        var kern = try dev.loadKernel(art.cubin, art.entry);
        defer dev.unloadKernel(&kern);

        var d_src = try dev.allocBuffer(total_bytes, .vram_local, .bulk, false);
        defer dev.freeBuffer(&d_src);
        var d_dst = try dev.allocBuffer(@as(u64, num_blocks) * 4, .vram_local, .bulk, false);
        defer dev.freeBuffer(&d_dst);
        var h_dst = try dev.allocBuffer(@as(u64, num_blocks) * 4, .host_readback_cached, .control_low40, true);
        defer dev.freeBuffer(&h_dst);

        const chunk_bytes: u64 = 32 * 1024 * 1024;
        var h_stage = try dev.allocBuffer(chunk_bytes, .host_upload_wc, .control_low40, true);
        defer dev.freeBuffer(&h_stage);
        const stage_u32 = h_stage.hostSliceAs(u32).?;

        var cpu_xor: u32 = 0;
        var off: u64 = 0;
        var word_idx: u32 = 0;
        while (off < total_bytes) : (off += chunk_bytes) {
            const cur = @min(chunk_bytes, total_bytes - off);
            const cur_words: usize = @intCast(cur / 4);
            for (0..cur_words) |i| {
                const v = splitmix32(word_idx +% 0x12345678);
                stage_u32[i] = v;
                cpu_xor ^= v;
                word_idx +%= 1;
            }
            nv_memory.cpuStoreFence();
            try dev.copySync(&d_src, off, &h_stage, 0, cur, 5_000_000_000);
        }

        const args: kabi.MembwArgs = .{
            .src_addr = d_src.gpu_va,
            .dst_addr = d_dst.gpu_va,
            .num_vec4 = num_vec4,
        };

        for (0..3) |_| {
            try dev.dispatchSync(&kern, .{ num_blocks, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), 0, 5_000_000_000);
        }

        const iters: usize = 20;
        var times_ns: [iters]u64 = undefined;
        for (0..iters) |it| {
            const t0 = monotonicNs();
            try dev.dispatchSync(&kern, .{ num_blocks, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), 0, 5_000_000_000);
            times_ns[it] = monotonicNs() - t0;
        }

        try dev.copySync(&h_dst, 0, &d_dst, 0, @as(u64, num_blocks) * 4, 2_000_000_000);
        const dst_u32 = h_dst.hostSliceAs(u32).?;
        var gpu_xor: u32 = 0;
        for (dst_u32[0..num_blocks]) |v| gpu_xor ^= v;

        if (gpu_xor != cpu_xor or cpu_xor == 0) {
            std.debug.print("FAIL: membw checksum mismatch gpu=0x{x:0>8} cpu=0x{x:0>8}\n", .{ gpu_xor, cpu_xor });
            return error.MembwChecksumMismatch;
        }
        std.debug.print("  checksum : gpu=0x{x:0>8} cpu=0x{x:0>8} (EXACT MATCH)\n", .{ gpu_xor, cpu_xor });

        sortU64(&times_ns);
        const min_ns = times_ns[0];
        const med_ns = (times_ns[iters / 2 - 1] + times_ns[iters / 2]) / 2;
        const p95_ns = times_ns[(iters * 95 + 99) / 100 - 1]; // index 18 for 20 samples
        const bytes_f: f64 = @floatFromInt(total_bytes);
        const med_gbs = bytes_f / @as(f64, @floatFromInt(med_ns));
        const peak_gbs = bytes_f / @as(f64, @floatFromInt(min_ns));

        std.debug.print("  host-e2e : min={d:.1} us, median={d:.1} us, p95={d:.1} us\n", .{
            @as(f64, @floatFromInt(min_ns)) / 1000.0,
            @as(f64, @floatFromInt(med_ns)) / 1000.0,
            @as(f64, @floatFromInt(p95_ns)) / 1000.0,
        });
        std.debug.print("  bandwidth: median={d:.1} GB/s, peak={d:.1} GB/s (bare-metal QMD + doorbell)\n", .{
            med_gbs,
            peak_gbs,
        });

        try dev.unloadKernelChecked(&kern);
        try dev.freeBufferChecked(&h_stage);
        try dev.freeBufferChecked(&h_dst);
        try dev.freeBufferChecked(&d_dst);
        try dev.freeBufferChecked(&d_src);
    }

    const free_after = try dev.queryFreeVram();
    std.debug.print("  VRAM free before={d} MiB, after={d} MiB, active_allocs={d}\n", .{
        free_before / (1024 * 1024),
        free_after / (1024 * 1024),
        dev.nv.mem.active_allocations,
    });
    try dev.deinitChecked();
    std.debug.print("PASS: NV-3 bare-metal membw verified.\n", .{});
}

fn runRmsNormCase(
    dev: *hal.Device,
    kern: *const hal.nv_compute.LoadedKernel,
    label: []const u8,
    rows: u32,
    dim: u32,
    in_f32: bool,
    out_f32: bool,
    weighted: bool,
) !void {
    const eps: f32 = 1e-6;
    const elems: usize = @as(usize, rows) * dim;
    const in_bytes: u64 = elems * (if (in_f32) @as(u64, 4) else 2);
    const out_bytes: u64 = elems * (if (out_f32) @as(u64, 4) else 2);
    const w_bytes: u64 = @as(u64, dim) * 2;

    var h_x = try dev.allocBuffer(in_bytes, .host_upload_wc, .control_low40, true);
    defer dev.freeBuffer(&h_x);
    var h_w = try dev.allocBuffer(w_bytes, .host_upload_wc, .control_low40, true);
    defer dev.freeBuffer(&h_w);
    var h_out = try dev.allocBuffer(out_bytes, .host_readback_cached, .control_low40, true);
    defer dev.freeBuffer(&h_out);

    var d_x = try dev.allocBuffer(in_bytes, .vram_local, .bulk, false);
    defer dev.freeBuffer(&d_x);
    var d_w = try dev.allocBuffer(w_bytes, .vram_local, .bulk, false);
    defer dev.freeBuffer(&d_w);
    var d_out = try dev.allocBuffer(out_bytes, .vram_local, .bulk, false);
    defer dev.freeBuffer(&d_out);

    // Deterministic inputs in [-2.0, 2.0] and weights in [0.5, 1.5]
    if (in_f32) {
        const xs = h_x.hostSliceAs(f32).?;
        for (0..elems) |i| {
            const u = splitmix32(@intCast(i * 11 + 3));
            xs[i] = (@as(f32, @floatFromInt(u & 0xffff)) / 16384.0) - 2.0;
        }
    } else {
        const xs = h_x.hostSliceAs(u16).?;
        for (0..elems) |i| {
            const u = splitmix32(@intCast(i * 11 + 3));
            const v: f32 = (@as(f32, @floatFromInt(u & 0xffff)) / 16384.0) - 2.0;
            xs[i] = f32ToBf16Rne(v);
        }
    }
    const ws = h_w.hostSliceAs(u16).?;
    for (0..dim) |j| {
        const u = splitmix32(@intCast(j * 19 + 7));
        ws[j] = f32ToBf16Rne(0.5 + (@as(f32, @floatFromInt(u & 0xffff)) / 65536.0));
    }
    nv_memory.cpuStoreFence();

    try dev.copySync(&d_x, 0, &h_x, 0, in_bytes, 2_000_000_000);
    try dev.copySync(&d_w, 0, &h_w, 0, w_bytes, 2_000_000_000);

    const flags: u32 = (if (in_f32) @as(u32, 1) else 0) | (if (out_f32) @as(u32, 2) else 0);
    const args: kabi.RmsNormArgs = .{
        .x_addr = d_x.gpu_va,
        .w_addr = if (weighted) d_w.gpu_va else 0,
        .out_addr = d_out.gpu_va,
        .dim = dim,
        .eps = eps,
        .flags = flags,
    };

    // Warmup + timed runs
    try dev.dispatchSync(kern, .{ rows, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), 0, 2_000_000_000);
    var times: [11]u64 = undefined;
    for (0..11) |it| {
        const t0 = monotonicNs();
        try dev.dispatchSync(kern, .{ rows, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), 0, 2_000_000_000);
        times[it] = monotonicNs() - t0;
    }
    sortU64(&times);
    try dev.copySync(&h_out, 0, &d_out, 0, out_bytes, 2_000_000_000);

    // Exact CPU reference comparison
    var max_abs: f64 = 0.0;
    var dot: f64 = 0.0;
    var n_gpu: f64 = 0.0;
    var n_cpu: f64 = 0.0;

    for (0..rows) |r| {
        const base = r * dim;
        var sum_sq: f64 = 0.0;
        for (0..dim) |c| {
            const x_val: f32 = if (in_f32) h_x.hostSliceAs(f32).?[base + c] else bf16ToF32(h_x.hostSliceAs(u16).?[base + c]);
            sum_sq += @as(f64, x_val) * @as(f64, x_val);
        }
        const inv_rms: f64 = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(dim)) + @as(f64, eps));
        for (0..dim) |c| {
            const x_val: f32 = if (in_f32) h_x.hostSliceAs(f32).?[base + c] else bf16ToF32(h_x.hostSliceAs(u16).?[base + c]);
            var ref: f64 = @as(f64, x_val) * inv_rms;
            if (weighted) ref *= @as(f64, bf16ToF32(ws[c]));
            const exp_val: f64 = if (out_f32) ref else @as(f64, bf16ToF32(f32ToBf16Rne(@floatCast(ref))));
            const got_val: f64 = if (out_f32)
                @as(f64, h_out.hostSliceAs(f32).?[base + c])
            else
                @as(f64, bf16ToF32(h_out.hostSliceAs(u16).?[base + c]));

            if (!std.math.isFinite(got_val) or !std.math.isFinite(exp_val)) return error.RmsNormNonFinite;
            const diff = @abs(got_val - exp_val);
            if (diff > max_abs) max_abs = diff;
            dot += got_val * exp_val;
            n_gpu += got_val * got_val;
            n_cpu += exp_val * exp_val;
        }
    }
    const cos = dot / (@sqrt(n_gpu) * @sqrt(n_cpu));
    const tol: f64 = if (out_f32) 1e-4 else 2e-2;
    if (!std.math.isFinite(cos) or !std.math.isFinite(max_abs) or max_abs > tol or cos < 0.9999) return error.RmsNormParityFailed;
    std.debug.print("  [OK] rmsnorm {s}: {d}x{d} max_abs={e:.2} cos={d:.7} med={d:.1} us\n", .{
        label,
        rows,
        dim,
        max_abs,
        cos,
        @as(f64, @floatFromInt(times[5])) / 1000.0,
    });
}

fn runAffine8Case(
    dev: *hal.Device,
    kern: *const hal.nv_compute.LoadedKernel,
    label: []const u8,
    m: u32,
    k: u32,
    s: u32,
    group_size: u32,
    out_f32: bool,
    verify_cpu: bool,
) !void {
    const groups_per_row: u32 = k / group_size;
    const x_bytes: u64 = @as(u64, s) * k * 2;
    const w_bytes: u64 = @as(u64, m) * k;
    const sb_bytes: u64 = @as(u64, m) * groups_per_row * 2;
    const y_bytes: u64 = @as(u64, s) * m * (if (out_f32) @as(u64, 4) else 2);

    var h_x = try dev.allocBuffer(x_bytes, .host_upload_wc, .control_low40, true);
    defer dev.freeBuffer(&h_x);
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
    var d_w = try dev.allocBuffer(w_bytes, .vram_local, .bulk, false);
    defer dev.freeBuffer(&d_w);
    var d_s = try dev.allocBuffer(sb_bytes, .vram_local, .bulk, false);
    defer dev.freeBuffer(&d_s);
    var d_b = try dev.allocBuffer(sb_bytes, .vram_local, .bulk, false);
    defer dev.freeBuffer(&d_b);
    var d_y = try dev.allocBuffer(y_bytes, .vram_local, .bulk, false);
    defer dev.freeBuffer(&d_y);

    const xs = h_x.hostSliceAs(u16).?;
    for (0..@as(usize, s) * k) |i| {
        const u = splitmix32(@intCast(i * 13 + 5));
        xs[i] = f32ToBf16Rne((@as(f32, @floatFromInt(u & 0xffff)) / 65536.0) - 0.5);
    }

    // Fill weights using u32 words (4x faster on host for large benchmark matrices!)
    const ws_u32 = h_w.hostSliceAs(u32).?;
    for (0..ws_u32.len) |i| {
        ws_u32[i] = splitmix32(@intCast(i * 29 + 11));
    }
    const ss = h_s.hostSliceAs(u16).?;
    const bs = h_b.hostSliceAs(u16).?;
    for (0..@as(usize, m) * groups_per_row) |i| {
        const u = splitmix32(@intCast(i * 37 + 17));
        const sc: f32 = 0.001 + (@as(f32, @floatFromInt(u & 0xff)) / 255.0) * 0.004;
        const bi: f32 = -sc * 128.0 + ((@as(f32, @floatFromInt((u >> 8) & 0xff)) / 255.0) - 0.5) * 0.02;
        ss[i] = f32ToBf16Rne(sc);
        bs[i] = f32ToBf16Rne(bi);
    }
    nv_memory.cpuStoreFence();

    try dev.copySync(&d_x, 0, &h_x, 0, x_bytes, 5_000_000_000);
    try dev.copySync(&d_w, 0, &h_w, 0, w_bytes, 5_000_000_000);
    try dev.copySync(&d_s, 0, &h_s, 0, sb_bytes, 5_000_000_000);
    try dev.copySync(&d_b, 0, &h_b, 0, sb_bytes, 5_000_000_000);

    const args: kabi.Affine8Args = .{
        .x_addr = d_x.gpu_va,
        .w_addr = d_w.gpu_va,
        .s_addr = d_s.gpu_va,
        .b_addr = d_b.gpu_va,
        .y_addr = d_y.gpu_va,
        .m = m,
        .k = k,
        .group_size = group_size,
        .out_f32 = if (out_f32) 1 else 0,
    };
    const grid_x: u32 = (m + 3) / 4;

    // Warmup + timed runs
    for (0..3) |_| {
        try dev.dispatchSync(kern, .{ grid_x, s, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args), 0, 5_000_000_000);
    }
    const iters: usize = 15;
    var times: [iters]u64 = undefined;
    for (0..iters) |it| {
        const t0 = monotonicNs();
        try dev.dispatchSync(kern, .{ grid_x, s, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args), 0, 5_000_000_000);
        times[it] = monotonicNs() - t0;
    }
    sortU64(&times);

    try dev.copySync(&h_y, 0, &d_y, 0, y_bytes, 5_000_000_000);

    const med_ns = times[iters / 2];
    const total_traffic: f64 = @floatFromInt(w_bytes + 2 * sb_bytes + x_bytes + y_bytes);
    const eff_gbs = total_traffic / @as(f64, @floatFromInt(med_ns));

    if (verify_cpu) {
        const w_u8 = h_w.hostSlice().?;
        var max_abs: f64 = 0.0;
        var dot: f64 = 0.0;
        var n_gpu: f64 = 0.0;
        var n_cpu: f64 = 0.0;

        for (0..s) |b| {
            for (0..m) |row| {
                var acc: f64 = 0.0;
                for (0..groups_per_row) |g| {
                    const sc = @as(f64, bf16ToF32(ss[row * groups_per_row + g]));
                    const bi = @as(f64, bf16ToF32(bs[row * groups_per_row + g]));
                    const k0 = g * group_size;
                    for (0..group_size) |j| {
                        const xv = @as(f64, bf16ToF32(xs[b * k + k0 + j]));
                        const qv: f64 = @floatFromInt(w_u8[row * k + k0 + j]);
                        acc += xv * (qv * sc + bi);
                    }
                }
                const exp_val: f64 = if (out_f32) acc else @as(f64, bf16ToF32(f32ToBf16Rne(@floatCast(acc))));
                const got_val: f64 = if (out_f32)
                    @as(f64, h_y.hostSliceAs(f32).?[b * m + row])
                else
                    @as(f64, bf16ToF32(h_y.hostSliceAs(u16).?[b * m + row]));

                if (!std.math.isFinite(got_val) or !std.math.isFinite(exp_val)) return error.Affine8NonFinite;
                const diff = @abs(got_val - exp_val);
                if (diff > max_abs) max_abs = diff;
                dot += got_val * exp_val;
                n_gpu += got_val * got_val;
                n_cpu += exp_val * exp_val;
            }
        }
        const cos = dot / (@sqrt(n_gpu) * @sqrt(n_cpu));
        const tol: f64 = if (out_f32) 1e-3 else 0.05;
        if (!std.math.isFinite(cos) or !std.math.isFinite(max_abs) or max_abs > tol or cos < 0.9999) return error.Affine8ParityFailed;
        std.debug.print("  [OK] affine8 {s}: M={d} K={d} S={d} gs={d} max_abs={e:.2} cos={d:.7} med={d:.1} us ({d:.1} GB/s)\n", .{
            label,
            m,
            k,
            s,
            group_size,
            max_abs,
            cos,
            @as(f64, @floatFromInt(med_ns)) / 1000.0,
            eff_gbs,
        });
    } else {
        // Spot-check first 8, middle 4, and last 4 rows on CPU (including boundary rows!).
        const w_u8 = h_w.hostSlice().?;
        const sample_rows = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, m / 2 - 2, m / 2 - 1, m / 2, m / 2 + 1, m - 4, m - 3, m - 2, m - 1 };
        var max_abs: f64 = 0.0;
        for (sample_rows) |row| {
            var acc: f64 = 0.0;
            for (0..groups_per_row) |g| {
                const sc = @as(f64, bf16ToF32(ss[row * groups_per_row + g]));
                const bi = @as(f64, bf16ToF32(bs[row * groups_per_row + g]));
                const k0 = g * group_size;
                for (0..group_size) |j| {
                    const xv = @as(f64, bf16ToF32(xs[k0 + j]));
                    const qv: f64 = @floatFromInt(w_u8[row * k + k0 + j]);
                    acc += xv * (qv * sc + bi);
                }
            }
            const exp_val: f64 = if (out_f32) acc else @as(f64, bf16ToF32(f32ToBf16Rne(@floatCast(acc))));
            const got_val: f64 = if (out_f32)
                @as(f64, h_y.hostSliceAs(f32).?[row])
            else
                @as(f64, bf16ToF32(h_y.hostSliceAs(u16).?[row]));
            if (!std.math.isFinite(got_val) or !std.math.isFinite(exp_val)) return error.Affine8NonFinite;
            max_abs = @max(max_abs, @abs(got_val - exp_val));
        }
        if (!std.math.isFinite(max_abs) or max_abs > 0.1) return error.Affine8ParityFailed;
        std.debug.print("  [OK] affine8 {s}: M={d} K={d} S={d} gs={d} spot16_max_abs={e:.2} med={d:.1} us ({d:.1} GB/s)\n", .{
            label,
            m,
            k,
            s,
            group_size,
            max_abs,
            @as(f64, @floatFromInt(med_ns)) / 1000.0,
            eff_gbs,
        });
    }
}

pub fn cmdKernelTest(gpu_selector: ?[]const u8, which: []const u8) !void {
    const run_rms = std.mem.eql(u8, which, "rmsnorm") or std.mem.eql(u8, which, "all");
    const run_aff = std.mem.eql(u8, which, "affine8") or std.mem.eql(u8, which, "all");
    if (!run_rms and !run_aff) {
        std.debug.print("unknown kernel-test target: {s} (expected: rmsnorm, affine8, or all)\n", .{which});
        return error.UnknownKernelTarget;
    }

    var dev: hal.Device = .{};
    try dev.initNvidiaInPlace(gpu_selector);
    errdefer dev.deinit();
    try dev.initComputeEngine(64);
    const boosted = dev.enablePerfBoost();

    const free_before = try dev.queryFreeVram();
    std.debug.print("tako kernel-test ({s}) on {s} (isa={s}, QMD=V0{d}.00, perf_boost={})\n", .{
        which,
        dev.caps.name(),
        @tagName(dev.caps.isa),
        dev.nv.rm.classes.qmd_version,
        boosted,
    });

    if (run_rms) {
        const art = try reg.getKernel(dev.caps.isa, .rmsnorm);
        var kern = try dev.loadKernel(art.cubin, art.entry);
        defer dev.unloadKernel(&kern);

        try runRmsNormCase(&dev, &kern, "bf16->bf16 weighted", 16, 3584, false, false, true);
        try runRmsNormCase(&dev, &kern, "bf16->f32 weightless", 8, 2048, false, true, false);
        try runRmsNormCase(&dev, &kern, "f32->bf16 weighted", 8, 2560, true, false, true);
        try dev.unloadKernelChecked(&kern);
    }

    if (run_aff) {
        const art = try reg.getKernel(dev.caps.isa, .affine8);
        var kern = try dev.loadKernel(art.cubin, art.entry);
        defer dev.unloadKernel(&kern);

        try runAffine8Case(&dev, &kern, "gs64 batch4 f32", 1024, 1024, 4, 64, true, true);
        try runAffine8Case(&dev, &kern, "gs128 decode bf16", 1024, 1024, 1, 128, false, true);
        // DRAM-scale realistic MatVec benchmark (fits safely on 8 GB cards too; scales to 136 MiB on >= 4 GiB free!)
        if (free_before >= 4 * 1024 * 1024 * 1024) {
            try runAffine8Case(&dev, &kern, "bench-136MiB", 16384, 8192, 1, 64, false, false);
        } else {
            try runAffine8Case(&dev, &kern, "bench-52MiB", 12288, 4096, 1, 64, false, false);
        }
        try dev.unloadKernelChecked(&kern);
    }

    const free_after = try dev.queryFreeVram();
    std.debug.print("  VRAM free before={d} MiB, after={d} MiB, active_allocs={d}\n", .{
        free_before / (1024 * 1024),
        free_after / (1024 * 1024),
        dev.nv.mem.active_allocations,
    });
    try dev.deinitChecked();
    std.debug.print("PASS: NV-3 kernel-test ({s}) verified & checked teardown clean.\n", .{which});
}
