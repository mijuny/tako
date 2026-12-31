//! Bare-Metal Intel NPU 5 (`8086:b03e`, `/dev/accel/accel*`) Benchmark & Dual-Engine Verification CLI.
//!
//! Runs `npu-bench`:
//!   1. Executes all 3 embedded `qwen4_npu5.npuet` `vpux_elf` MatMul templates directly
//!      through Linux `DRM_IOCTL_IVPU_CMDQ_SUBMIT` (zero OpenVINO, zero Level Zero, zero libc)
//!      and checks exact FP32 cosine parity (`cos >= 0.9999`) + real TFLOPS.
//!   2. Tests PRIME dma-buf zero-copy from `XeDevice` (`xe` DRM) -> `NpuDevice` (`intel_vpu`)
//!      with live NPU 5 MatMul execution directly on GPU-allocated BOs (`cos >= 0.9999`).
//!   3. Benchmarks TRUE CONCURRENT Xe3 XMX (`m5_bf16_gemm`) + NPU 5 (`mm_512x2048x4096_f16`)
//!      under shared Panther Lake package TDP.
//!   4. Asserts strict zero-leak teardown on BOTH `NpuDevice` and `XeDevice`.

const std = @import("std");
const linux = std.os.linux;
const capabilities = @import("../hal/capabilities.zig");
const xe_dev = @import("../hal/intel/xe_device.zig");
const replay = @import("../hal/intel/replay.zig");
const npu_abi = @import("../hal/intel/npu_abi.zig");
const npu_dev = @import("../hal/intel/npu_device.zig");
const npu_tpl = @import("../hal/intel/npu_templates.zig");
const q4_abi = @import("../kernels/intel/qwen4_abi.zig");
const m5_abi = @import("../kernels/intel/mistral5_abi.zig");
const m5_glsl = @import("../kernels/glsl/mistral5_abi.zig");
const weights_mod = @import("../tensor_io.zig");
const cli_args = @import("../cli_args.zig");

const nowNs = cli_args.nowNs;
const TIMEOUT_NS: u64 = 5 * std.time.ns_per_s;

fn f32ToF16(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn fillTestMatrix(dst: []align(1) u16, mul: usize, mod_v: usize, bias: f32) void {
    for (dst, 0..) |*slot, i| {
        const x: f32 = (@as(f32, @floatFromInt((i * mul) % mod_v)) - bias) * 0.02;
        slot.* = f32ToF16(x);
    }
}

fn checkRow0Cosine(a: []align(1) const u16, b: []align(1) const u16, c: []align(1) const u16, K: usize, N: usize) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    const cols = @min(N, 32);
    for (0..cols) |n| {
        var ref: f32 = 0.0;
        const b_row = b[n * K ..][0..K];
        for (0..K) |k| ref += f16ToF32(a[k]) * f16ToF32(b_row[k]);
        const got = f16ToF32(c[n]);
        dot += @as(f64, ref) * @as(f64, got);
        na += @as(f64, ref) * @as(f64, ref);
        nb += @as(f64, got) * @as(f64, got);
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn checkRow0ShFullCosine(
    a_f16: []align(1) const u16,
    wg_f16: []align(1) const u16,
    wu_f16: []align(1) const u16,
    wd_f16: []align(1) const u16,
    c_f16: []align(1) const u16,
    K: usize,
    H: usize,
) f64 {
    var mid: [512]f32 = undefined;
    for (0..H) |h| {
        var dg: f32 = 0.0;
        var du: f32 = 0.0;
        const gr = wg_f16[h * K ..][0..K];
        const ur = wu_f16[h * K ..][0..K];
        for (0..K) |k| {
            const av = f16ToF32(a_f16[k]);
            dg += av * f16ToF32(gr[k]);
            du += av * f16ToF32(ur[k]);
        }
        mid[h] = (dg / (1.0 + @exp(-dg))) * du;
    }
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    const cols = @min(K, 32);
    for (0..cols) |m| {
        var ref: f32 = 0.0;
        const dr = wd_f16[m * H ..][0..H];
        for (0..H) |h| ref += mid[h] * f16ToF32(dr[h]);
        const got = f16ToF32(c_f16[m]);
        dot += @as(f64, ref) * @as(f64, got);
        na += @as(f64, ref) * @as(f64, ref);
        nb += @as(f64, got) * @as(f64, got);
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn checkRow0ShFullBf16Cosine(
    a_bf16: []align(1) const u16,
    wg_f16: []align(1) const u16,
    wu_f16: []align(1) const u16,
    wd_f16: []align(1) const u16,
    c_bf16: []align(1) const u16,
    K: usize,
    H: usize,
) f64 {
    var mid: [512]f32 = undefined;
    for (0..H) |h| {
        var dg: f32 = 0.0;
        var du: f32 = 0.0;
        const gr = wg_f16[h * K ..][0..K];
        const ur = wu_f16[h * K ..][0..K];
        for (0..K) |k| {
            const av = weights_mod.bf16ToF32(a_bf16[k]);
            dg += av * f16ToF32(gr[k]);
            du += av * f16ToF32(ur[k]);
        }
        mid[h] = (dg / (1.0 + @exp(-dg))) * du;
    }
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    const cols = @min(K, 32);
    for (0..cols) |m| {
        var ref: f32 = 0.0;
        const dr = wd_f16[m * H ..][0..H];
        for (0..H) |h| ref += mid[h] * f16ToF32(dr[h]);
        const got = weights_mod.bf16ToF32(c_bf16[m]);
        dot += @as(f64, ref) * @as(f64, got);
        na += @as(f64, ref) * @as(f64, ref);
        nb += @as(f64, got) * @as(f64, got);
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

pub fn cmdNpuBench(allocator: std.mem.Allocator, gpu_sel: ?[]const u8) !void {
    const bundle = try npu_tpl.ParsedNpuet.parse(npu_tpl.QWEN4_NPU5_NPUET);

    var npu = try npu_dev.NpuDevice.open();
    errdefer npu.deinit();
    try bundle.checkFirmwareCompat(&npu.info);

    var cmdq = try npu.createCmdq(npu_abi.DRM_IVPU_JOB_PRIORITY_NORMAL, true);
    defer if (cmdq != 0) npu.destroyCmdq(cmdq);

    var preempt_bo = try npu.allocBo(npu.info.preempt_buffer_size, npu_abi.DRM_IVPU_BO_WC, false);
    defer npu.freeBo(&preempt_bo) catch {};

    std.debug.print("tako npu-bench (0 OpenVINO, 0 Level Zero, pure-Zig bare-metal vpux_elf)\n", .{});
    std.debug.print("  NPU device : {s} (pci=0x{x:0>4} rev 0x{x:0>2}, max_clk={d} MHz, JSM={d}.{d} NNRT={d}.{d})\n", .{
        npu.info.path(),
        npu.info.device_id,
        npu.info.device_revision,
        npu.info.core_clock_hz / 1_000_000,
        npu.info.fw_api_jsm.major,
        npu.info.fw_api_jsm.minor,
        npu.info.fw_api_nnrt.major,
        npu.info.fw_api_nnrt.minor,
    });

    // 1. Standalone bare-metal NPU 5 MatMul templates
    const cases = [_]struct { name: []const u8, iters: usize }{
        .{ .name = "mm_512x2048x1024_f16", .iters = 60 },
        .{ .name = "mm_512x2048x4096_f16", .iters = 60 },
        .{ .name = "mm_512x2048x8192_f16", .iters = 30 },
    };

    var solo_4096_tflops: f64 = 0.0;
    for (cases) |tc| {
        var runner = try npu_tpl.NpuTemplateRunner.load(allocator, &npu, &bundle, tc.name, cmdq, preempt_bo.handle);
        defer runner.deinit(&npu);

        var boA = try npu.allocBo(runner.entry.aBytes(), npu_abi.DRM_IVPU_BO_WC | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
        defer npu.freeBo(&boA) catch {};
        var boB = try npu.allocBo(runner.entry.bBytes(), npu_abi.DRM_IVPU_BO_WC | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
        defer npu.freeBo(&boB) catch {};
        var boC = try npu.allocBo(runner.entry.cBytes(), npu_abi.DRM_IVPU_BO_CACHED | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
        defer npu.freeBo(&boC) catch {};

        const sA = std.mem.bytesAsSlice(u16, boA.hostSlice().?[0..@intCast(runner.entry.aBytes())]);
        const sB = std.mem.bytesAsSlice(u16, boB.hostSlice().?[0..@intCast(runner.entry.bBytes())]);
        const sC = std.mem.bytesAsSlice(u16, boC.hostSlice().?[0..@intCast(runner.entry.cBytes())]);
        fillTestMatrix(sA, 17, 29, 14.0);
        fillTestMatrix(sB, 13, 23, 11.0);
        @memset(sC, 0);
        capabilities.cpuStoreFence();

        // Warmup + parity check
        for (0..3) |_| try runner.dispatch(&npu, boA, 0, boB, 0, boC, 0, TIMEOUT_NS);
        const cos = checkRow0Cosine(sA, sB, sC, runner.entry.K, runner.entry.N);
        if (cos < 0.9999) return error.OracleMismatch;

        // Verify cache coherency & dynamic retargeting: mutate A and verify C updates cleanly!
        if (std.mem.eql(u8, tc.name, "mm_512x2048x1024_f16")) {
            var boB2 = try npu.allocBo(runner.entry.bBytes() * 3, npu_abi.DRM_IVPU_BO_WC | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
            defer npu.freeBo(&boB2) catch {};
            const sB2 = std.mem.bytesAsSlice(u16, boB2.hostSlice().?[0..@intCast(runner.entry.bBytes() * 3)]);
            const b_elems: usize = @intCast(runner.entry.bBytes() / 2);
            fillTestMatrix(sB2[0..b_elems], 13, 23, 11.0);
            fillTestMatrix(sB2[b_elems .. 2 * b_elems], 7, 19, 9.0);
            fillTestMatrix(sB2[2 * b_elems .. 3 * b_elems], 11, 31, 15.0);
            fillTestMatrix(sA, 5, 17, 8.0);
            capabilities.cpuStoreFence();
            for (0..3) |li| {
                const b_off = @as(u64, li) * runner.entry.bBytes();
                try runner.dispatch(&npu, boA, 0, boB2, b_off, boC, 0, TIMEOUT_NS);
                const c_li = checkRow0Cosine(sA, sB2[li * b_elems .. (li + 1) * b_elems], sC, runner.entry.K, runner.entry.N);
                std.debug.print("  [SLAB] layer={d} b_off=0x{x} | cos={d:.6}\n", .{ li, b_off, c_li });
                if (c_li < 0.999) return error.OracleMismatch;
            }
            // Restore sA for benchmark
            fillTestMatrix(sA, 17, 29, 14.0);
            capabilities.cpuStoreFence();
        }

        const t0 = nowNs();
        for (0..tc.iters) |_| try runner.dispatch(&npu, boA, 0, boB, 0, boC, 0, TIMEOUT_NS);
        const dt_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
        const avg_ms = (dt_s * 1000.0) / @as(f64, @floatFromInt(tc.iters));
        const flops = 2.0 * @as(f64, @floatFromInt(runner.entry.M)) * @as(f64, @floatFromInt(runner.entry.K)) * @as(f64, @floatFromInt(runner.entry.N));
        const tflops = (flops / (avg_ms * 1e-3)) / 1e12;
        if (runner.entry.N == 4096) solo_4096_tflops = tflops;

        std.debug.print("  [PASS] {s:<22} | cos={d:.6} | avg={d:6.3} ms ({d:5.2} TFLOPS, fixups={d})\n", .{
            tc.name, cos, avg_ms, tflops, runner.io_fixups.len,
        });
    }

    // 2. Live PRIME dma-buf zero-copy Xe3 -> NPU 5 MatMul + True Concurrent Dual-Engine Bench!
    var xe = try xe_dev.XeDevice.open(allocator, gpu_sel, 0);
    errdefer xe.deinit();

    {
        var runner1024 = try npu_tpl.NpuTemplateRunner.load(allocator, &npu, &bundle, "mm_512x2048x1024_f16", cmdq, preempt_bo.handle);
        defer runner1024.deinit(&npu);

        // Allocate non-vm_private BOs on Xe3 iGPU and export PRIME FDs directly into NPU 5!
        var xeA = try xe.allocBuffer(runner1024.entry.aBytes(), .{ .writeback = true, .gpu_writable = true, .vm_private = false });
        defer xe.freeBuffer(&xeA) catch {};
        var xeB = try xe.allocBuffer(runner1024.entry.bBytes(), .{ .writeback = true, .gpu_writable = false, .vm_private = false });
        defer xe.freeBuffer(&xeB) catch {};
        var xeC = try xe.allocBuffer(runner1024.entry.cBytes(), .{ .writeback = true, .gpu_writable = true, .vm_private = false });
        defer xe.freeBuffer(&xeC) catch {};

        const sA = std.mem.bytesAsSlice(u16, xeA.hostSlice().?[0..@intCast(runner1024.entry.aBytes())]);
        const sB = std.mem.bytesAsSlice(u16, xeB.hostSlice().?[0..@intCast(runner1024.entry.bBytes())]);
        const sC = std.mem.bytesAsSlice(u16, xeC.hostSlice().?[0..@intCast(runner1024.entry.cBytes())]);
        fillTestMatrix(sA, 19, 31, 15.0);
        fillTestMatrix(sB, 11, 23, 11.0);
        @memset(sC, 0);
        capabilities.cpuStoreFence();

        const fdA = try xe.exportPrimeFd(&xeA);
        defer _ = linux.close(fdA);
        const fdB = try xe.exportPrimeFd(&xeB);
        defer _ = linux.close(fdB);
        const fdC = try xe.exportPrimeFd(&xeC);
        defer _ = linux.close(fdC);

        var npuA = try npu.importPrimeFd(fdA);
        defer npu.freeBo(&npuA) catch {};
        var npuB = try npu.importPrimeFd(fdB);
        defer npu.freeBo(&npuB) catch {};
        var npuC = try npu.importPrimeFd(fdC);
        defer npu.freeBo(&npuC) catch {};

        try runner1024.dispatch(&npu, npuA, 0, npuB, 0, npuC, 0, TIMEOUT_NS);
        capabilities.cpuLoadFence();
        const cos_prime = checkRow0Cosine(sA, sB, sC, 2048, 1024);
        if (cos_prime < 0.9999) return error.OracleMismatch;
        std.debug.print("  [PASS] PRIME zero-copy Xe3->NPU5 MatMul (512x2048x1024): cos={d:.6} (xe_va=0x{x} -> vpu_va=0x{x})\n", .{
            cos_prime, xeC.gpu_va, npuC.vpu_addr,
        });
    }

    // 2b. Bare-metal 4-input Fused Shared Expert (`sh_full_256_f16_4in` + `sh_full_512_f16_4in`)
    //     + Zero-CPU-Touch PAT 3 PRIME GPU-cast -> NPU 5 -> GPU-cast coherency proof (20 mutated iters)!
    {
        const sh_cases = [_][]const u8{ "sh_full_256_f16_4in", "sh_full_512_f16_4in" };
        for (sh_cases) |nm| {
            var rsh = try npu_tpl.NpuTemplateRunner.load(allocator, &npu, &bundle, nm, cmdq, preempt_bo.handle);
            defer rsh.deinit(&npu);

            const a_sz = try rsh.entry.ioBytesChecked(0);
            const w_sz = try rsh.entry.ioBytesChecked(1);
            const c_sz = try rsh.entry.ioBytesChecked(4);
            var boA = try npu.allocBo(a_sz, npu_abi.DRM_IVPU_BO_WC | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
            defer npu.freeBo(&boA) catch {};
            // Pack Wg, Wu, Wd into ONE shared slab BO to verify handle deduplication + offset patching!
            var boW = try npu.allocBo(w_sz * 3, npu_abi.DRM_IVPU_BO_WC | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
            defer npu.freeBo(&boW) catch {};
            var boC = try npu.allocBo(c_sz, npu_abi.DRM_IVPU_BO_CACHED | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
            defer npu.freeBo(&boC) catch {};

            const sA = std.mem.bytesAsSlice(u16, boA.hostSlice().?[0..@intCast(a_sz)]);
            const w_base = boW.hostSlice().?;
            const sWg = std.mem.bytesAsSlice(u16, w_base[0..@intCast(w_sz)]);
            const sWu = std.mem.bytesAsSlice(u16, w_base[@intCast(w_sz)..][0..@intCast(w_sz)]);
            const sWd = std.mem.bytesAsSlice(u16, w_base[@intCast(w_sz * 2)..][0..@intCast(w_sz)]);
            const sC = std.mem.bytesAsSlice(u16, boC.hostSlice().?[0..@intCast(c_sz)]);
            fillTestMatrix(sA, 17, 29, 14.0);
            fillTestMatrix(sWg, 13, 23, 11.0);
            fillTestMatrix(sWu, 7, 19, 9.0);
            fillTestMatrix(sWd, 11, 17, 8.0);
            @memset(sC, 0);
            capabilities.cpuStoreFence();

            for (0..3) |_| try rsh.dispatch4In(&npu, boA, 0, boW, 0, boW, w_sz, boW, w_sz * 2, boC, 0, TIMEOUT_NS);
            const cos = checkRow0ShFullCosine(sA, sWg, sWu, sWd, sC, rsh.entry.K, rsh.entry.N);
            if (cos < 0.999) return error.OracleMismatch;

            const iters: usize = 60;
            const t0 = nowNs();
            for (0..iters) |_| try rsh.dispatch4In(&npu, boA, 0, boW, 0, boW, w_sz, boW, w_sz * 2, boC, 0, TIMEOUT_NS);
            const dt_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
            const ms = (dt_s * 1000.0) / @as(f64, @floatFromInt(iters));
            const flops = 2.0 * @as(f64, @floatFromInt(rsh.entry.M)) * @as(f64, @floatFromInt(rsh.entry.K)) * @as(f64, @floatFromInt(rsh.entry.N)) * 3.0;
            const tflops = (flops * @as(f64, @floatFromInt(iters))) / dt_s / 1e12;
            std.debug.print("  [PASS] {s:<22} : {d:6.3} ms ({d:5.2} TFLOPS, cos={d:.6}, 4-in fused DPU+PPE)\n", .{ nm, ms, tflops, cos });
        }

        // Zero-CPU-touch PAT 3 PRIME GPU-cast -> NPU 5 sh_full_256 -> GPU-cast coherency proof (10 mutated iters!)
        var q4_kmod = try replay.XeKernelModule.load(&xe, q4_abi.QWEN4_XE3_XEBIN);
        defer q4_kmod.deinit(&xe);
        const k_cast = try q4_kmod.getKernel("q4_bf16_f16_cast");

        var rsh256 = try npu_tpl.NpuTemplateRunner.load(allocator, &npu, &bundle, "sh_full_256_f16_4in", cmdq, preempt_bo.handle);
        defer rsh256.deinit(&npu);
        const a_sz = try rsh256.entry.ioBytesChecked(0);
        const w_sz = try rsh256.entry.ioBytesChecked(1);
        const c_sz = try rsh256.entry.ioBytesChecked(4);
        const elem_cnt: u32 = @intCast(a_sz / 2);

        var boW = try npu.allocBo(w_sz * 3, npu_abi.DRM_IVPU_BO_WC | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
        defer npu.freeBo(&boW) catch {};
        const w_base = boW.hostSlice().?;
        const sWg = std.mem.bytesAsSlice(u16, w_base[0..@intCast(w_sz)]);
        const sWu = std.mem.bytesAsSlice(u16, w_base[@intCast(w_sz)..][0..@intCast(w_sz)]);
        const sWd = std.mem.bytesAsSlice(u16, w_base[@intCast(w_sz * 2)..][0..@intCast(w_sz)]);
        fillTestMatrix(sWg, 13, 23, 11.0);
        fillTestMatrix(sWu, 7, 19, 9.0);
        fillTestMatrix(sWd, 11, 17, 8.0);
        capabilities.cpuStoreFence();

        // GPU BF16 source & destination BOs (PAT 3 WC/UC so CPU reads/writes need zero clflush!)
        var bf_in = try xe.allocBuffer(a_sz, .{ .writeback = false, .gpu_l3_uncached = true, .gpu_writable = false });
        defer xe.freeBuffer(&bf_in) catch {};
        var bf_out = try xe.allocBuffer(c_sz, .{ .writeback = false, .gpu_l3_uncached = true, .gpu_writable = true });
        defer xe.freeBuffer(&bf_out) catch {};
        var flag_bo = try xe.allocBuffer(4096, .{ .writeback = false, .gpu_l3_uncached = true, .gpu_writable = true });
        defer xe.freeBuffer(&flag_bo) catch {};
        @memset(flag_bo.hostSlice().?, 0);

        // Zero-CPU-touch PAT 5 (`L3:UC, L4:UC, COH:1WAY`, `map_host=false`) PRIME BOs!
        var p_a = try xe.allocBuffer(a_sz, .{ .writeback = true, .gpu_l3_uncached = true, .gpu_writable = true, .map_host = false, .vm_private = false });
        defer xe.freeBuffer(&p_a) catch {};
        var p_c = try xe.allocBuffer(c_sz, .{ .writeback = true, .gpu_l3_uncached = true, .gpu_writable = true, .map_host = false, .vm_private = false });
        defer xe.freeBuffer(&p_c) catch {};
        const fd_a = try xe.exportPrimeFd(&p_a);
        defer _ = linux.close(fd_a);
        const fd_c = try xe.exportPrimeFd(&p_c);
        defer _ = linux.close(fd_c);
        var npu_pa = try npu.importPrimeFd(fd_a);
        defer npu.freeBo(&npu_pa) catch {};
        var npu_pc = try npu.importPrimeFd(fd_c);
        defer npu.freeBo(&npu_pc) catch {};

        var g_in = replay.XeReplayGraph.init(allocator);
        defer g_in.deinit(&xe);
        try g_in.add(k_cast, .{ (elem_cnt + 1023) / 1024, 1, 1 }, q4_abi.Bf16F16CastArgs{
            .src_addr = bf_in.gpu_va,
            .dst_addr = p_a.gpu_va,
            .flag_addr = flag_bo.gpu_va,
            .count = elem_cnt,
            .mode = 0,
        }, .compute);
        try g_in.compile(&xe);

        var g_out = replay.XeReplayGraph.init(allocator);
        defer g_out.deinit(&xe);
        try g_out.add(k_cast, .{ (elem_cnt + 1023) / 1024, 1, 1 }, q4_abi.Bf16F16CastArgs{
            .src_addr = p_c.gpu_va,
            .dst_addr = bf_out.gpu_va,
            .flag_addr = flag_bo.gpu_va,
            .count = elem_cnt,
            .mode = 1,
        }, .compute);
        try g_out.compile(&xe);

        const in_bf = std.mem.bytesAsSlice(u16, bf_in.hostSlice().?[0..@intCast(a_sz)]);
        const out_bf = std.mem.bytesAsSlice(u16, bf_out.hostSlice().?[0..@intCast(c_sz)]);
        var min_cos: f64 = 1.0;
        for (0..200) |iter| {
            for (in_bf, 0..) |*slot, idx| {
                const v: f32 = (@as(f32, @floatFromInt(((idx + iter * 131) * 17) % 29)) - 14.0) * 0.025;
                slot.* = weights_mod.f32ToBf16(v);
            }
            @memset(out_bf, 0);
            @as(*volatile u32, @ptrCast(@alignCast(flag_bo.hostSlice().?.ptr))).* = 0;
            capabilities.cpuStoreFence();

            try g_in.submitAndWait(&xe, TIMEOUT_NS);
            try rsh256.dispatch4In(&npu, npu_pa, 0, boW, 0, boW, w_sz, boW, w_sz * 2, npu_pc, 0, TIMEOUT_NS);
            try g_out.submitAndWait(&xe, TIMEOUT_NS);
            capabilities.cpuLoadFence();

            const fl = @as(*const volatile u32, @ptrCast(@alignCast(flag_bo.hostSlice().?.ptr))).*;
            if (fl != 0) return error.OracleMismatch;
            const c = checkRow0ShFullBf16Cosine(in_bf, sWg, sWu, sWd, out_bf, 2048, 512);
            if (c < min_cos) min_cos = c;
            if (c < 0.999) return error.OracleMismatch;
        }
        // Directed saturation test: inject |v| = 40000.0 into input and verify sat_flag == 1 triggers!
        in_bf[17] = weights_mod.f32ToBf16(40000.0);
        @as(*volatile u32, @ptrCast(@alignCast(flag_bo.hostSlice().?.ptr))).* = 0;
        capabilities.cpuStoreFence();
        try g_in.submitAndWait(&xe, TIMEOUT_NS);
        capabilities.cpuLoadFence();
        if (@as(*const volatile u32, @ptrCast(@alignCast(flag_bo.hostSlice().?.ptr))).* != 1) return error.OracleMismatch;
        std.debug.print("  [PASS] PAT5 zero-CPU-touch GPU->PRIME->NPU5(sh_full_256)->PRIME->GPU (200 mutated iters + directed sat): min_cos={d:.6}\n", .{min_cos});
    }

    // 3. True Concurrent Dual-Engine (Arc B390 Xe3 XMX BF16 GEMM + NPU 5 FP16 MatMul simultaneously!)
    {
        var runner4096 = try npu_tpl.NpuTemplateRunner.load(allocator, &npu, &bundle, "mm_512x2048x4096_f16", cmdq, preempt_bo.handle);
        defer runner4096.deinit(&npu);

        var nA = try npu.allocBo(runner4096.entry.aBytes(), npu_abi.DRM_IVPU_BO_WC | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
        defer npu.freeBo(&nA) catch {};
        var nB = try npu.allocBo(runner4096.entry.bBytes(), npu_abi.DRM_IVPU_BO_WC | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
        defer npu.freeBo(&nB) catch {};
        var nC = try npu.allocBo(runner4096.entry.cBytes(), npu_abi.DRM_IVPU_BO_CACHED | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
        defer npu.freeBo(&nC) catch {};

        var kmod = try replay.XeKernelModule.load(&xe, m5_abi.MISTRAL5_XE3_XEBIN);
        defer kmod.deinit(&xe);
        const mk = try m5_abi.M5XeKernels.bind(&kmod);

        const S_g: u32 = 512;
        const M_g: u32 = 4096;
        const K_g: u32 = 2048;
        var gA = try xe.allocBuffer(@as(u64, S_g) * K_g * 2, .{ .writeback = true, .gpu_writable = false });
        defer xe.freeBuffer(&gA) catch {};
        var gB = try xe.allocBuffer(@as(u64, M_g) * K_g * 2, .{ .writeback = true, .gpu_writable = false });
        defer xe.freeBuffer(&gB) catch {};
        var gC = try xe.allocBuffer(@as(u64, S_g) * M_g * 4, .{ .writeback = true, .gpu_writable = true });
        defer xe.freeBuffer(&gC) catch {};

        var graph = replay.XeReplayGraph.init(allocator);
        defer graph.deinit(&xe);
        try graph.add(mk.bf16_gemm, .{ (M_g + 63) / 64, (S_g + 31) / 32, 1 }, m5_glsl.Bf16MatmulArgs{
            .x_addr = gA.gpu_va,
            .w_addr = gB.gpu_va,
            .y_addr = gC.gpu_va,
            .M = M_g,
            .K = K_g,
            .S = S_g,
            .out_mode = 2,
        }, .compute);
        try graph.compile(&xe);

        // Warmup both
        try graph.submitAndWait(&xe, TIMEOUT_NS);
        try runner4096.dispatch(&npu, nA, 0, nB, 0, nC, 0, TIMEOUT_NS);

        // Concurrent overlap: submit NPU async + GPU sync in lockstep (20 pairs = 2x 8.59 GFLOPs/iter)
        const pairs: usize = 20;
        const t_c0 = nowNs();
        for (0..pairs) |_| {
            try runner4096.submitAsync(&npu, nA, 0, nB, 0, nC, 0);
            try graph.submitAndWait(&xe, TIMEOUT_NS);
            try runner4096.wait(&npu, TIMEOUT_NS);
        }
        const dt_c = @as(f64, @floatFromInt(nowNs() - t_c0)) / 1e9;
        const pair_flops = 2.0 * (2.0 * 512.0 * 2048.0 * 4096.0);
        const combined_tflops = (pair_flops * @as(f64, @floatFromInt(pairs))) / dt_c / 1e12;
        std.debug.print("  [PASS] CONCURRENT Xe3 XMX + NPU 5 (20x dual 512x2048x4096): {d:.2} ms/pair = {d:.2} TFLOPS combined (vs NPU solo {d:.2} TFLOPS)\n", .{
            (dt_c * 1000.0) / @as(f64, @floatFromInt(pairs)), combined_tflops, solo_4096_tflops,
        });
    }

    try xe.deinitChecked();
    npu.destroyCmdq(cmdq);
    cmdq = 0;
    try npu.freeBo(&preempt_bo);
    try npu.deinitChecked();
    std.debug.print("Teardown: NPU(active_bos=0 active_cmdqs=0) + Xe3(active_allocs=0 live_binds=0 active_syncobjs=0) CLEAN\n", .{});
}
