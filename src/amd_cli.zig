//! Bare-Metal AMD `/dev/kfd` (`gfx1200` RDNA4) verification & benchmark CLI.
//! Zero ROCm, zero libhsa-runtime64.so, zero libvulkan.so, zero libc.

const std = @import("std");
const linux = std.os.linux;
const amd_abi = @import("hal/amd/kfd_abi.zig");
const amd_topo = @import("hal/amd/topology.zig");
const amd_hsaco = @import("hal/amd/hsaco.zig");
const amd_kfd = @import("hal/amd/kfd.zig");
const amd_replay = @import("hal/amd/replay.zig");
const kabi = @import("kernels/abi.zig");
const qwen4_amd = @import("models/qwen4_amd.zig");
const tokenizer = @import("tokenizer.zig");
const chat_template = @import("chat_template.zig");
const sampler = @import("sampler.zig");

const TEST_HSACO_GFX1200 = @embedFile("kernels/amd/hsaco/test_gfx1200.hsaco");
const QWEN4_HSACO_GFX1200 = @embedFile("kernels/amd/hsaco/qwen4_gfx1200.hsaco");

const WmmaProbeArgs = extern struct {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    flags: u32 = 0,
    _pad0: u32 = 0,
};

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    const rb: u32 = 0x7fff + ((u >> 16) & 1);
    return @truncate((u +% rb) >> 16);
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn updateMaxErr(max_err: *f32, got: f32, ref: f32) !void {
    if (!std.math.isFinite(got) or !std.math.isFinite(ref)) return error.AmdNonFiniteOutput;
    const e = @abs(got - ref);
    if (!std.math.isFinite(e)) return error.AmdNonFiniteOutput;
    if (e > max_err.*) max_err.* = e;
}

const VecAddArgs = extern struct {
    a_addr: u64,
    b_addr: u64,
    out_addr: u64,
    n: u32,
    _pad: u32 = 0,
};

const MembwCopyArgs = extern struct {
    src_addr: u64,
    dst_addr: u64,
    n_vec4: u32,
    stride: u32,
};

const ChainStepArgs = extern struct {
    counter_addr: u64,
    expected: u32,
    _pad: u32 = 0,
};

fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub fn cmdAmdProbe(gpu_selector: ?[]const u8) !void {
    const disc = amd_topo.discover();
    std.debug.print("tako bare-metal AMD KFD probe (0 ROCm / 0 HSA / 0 Vulkan / 0 libc)\n", .{});
    std.debug.print("Detected AMD GPUs : {d}\n", .{disc.gpu_count});
    for (disc.gpuSlice(), 0..) |g, idx| {
        var pbuf: [32]u8 = undefined;
        std.debug.print("  [{d}] pci={s} node={d} gpu_id={d} render=/dev/dri/renderD{d} gfx={d} ({s}) CUs={d} wave={d} VRAM={d} MiB (ReBAR={})\n", .{
            idx,
            g.pci.formatBuf(&pbuf),
            g.node_idx,
            g.gpu_id,
            g.drm_render_minor,
            g.gfx_target_version,
            @tagName(g.isa),
            g.simd_count / 2,
            g.wave_front_size,
            g.vram_total_bytes / (1024 * 1024),
            g.vram_public,
        });
    }
    if (disc.gpu_count == 0) return;

    var dev = try amd_kfd.KfdDevice.init(gpu_selector);
    errdefer dev.deinit();
    const avail = try dev.queryAvailableVram();

    var pbuf: [32]u8 = undefined;
    std.debug.print("\nSelected AMD GPU details:\n", .{});
    std.debug.print("  Name            : {s}\n", .{dev.node.name()});
    std.debug.print("  PCI DBDF        : {s} (dev_id=0x{x:0>4})\n", .{ dev.node.pci.formatBuf(&pbuf), dev.node.device_id });
    std.debug.print("  KFD Version     : {d}.{d}\n", .{ dev.kfd_major, dev.kfd_minor });
    std.debug.print("  GPUVM Aperture  : [0x{x}, 0x{x}]\n", .{ dev.gpuvm_base, dev.gpuvm_limit });
    std.debug.print("  Compute         : isa={s} simds={d} waves/simd={d} lds={d}KiB sdma={d}\n", .{
        @tagName(dev.node.isa),
        dev.node.simd_count,
        dev.node.max_waves_per_simd,
        dev.node.lds_size_in_kb,
        dev.node.num_sdma_engines,
    });
    std.debug.print("  VRAM            : total={d} MiB, kfd_available={d} MiB, cwsr={d} KiB\n", .{
        dev.node.vram_total_bytes / (1024 * 1024),
        avail / (1024 * 1024),
        dev.node.cwsr_size / 1024,
    });
    const drm_mem = amd_topo.readDrmMemInfo(dev.node.drm_render_minor);
    if (drm_mem.valid) {
        std.debug.print("  DRM Residency   : VRAM used={d}/{d} MiB (free={d} MiB) | GTT used={d}/{d} MiB (free={d} MiB)\n", .{
            drm_mem.vram_used / (1024 * 1024),
            drm_mem.vram_total / (1024 * 1024),
            drm_mem.vramFree() / (1024 * 1024),
            drm_mem.gtt_used / (1024 * 1024),
            drm_mem.gtt_total / (1024 * 1024),
            drm_mem.gttFree() / (1024 * 1024),
        });
    }
    try dev.deinitChecked();
}

pub fn cmdAmdLaunchTest(gpu_selector: ?[]const u8) !void {
    var dev = try amd_kfd.KfdDevice.init(gpu_selector);
    errdefer dev.deinit();
    if (dev.node.isa != .amd_gfx1200) return error.UnsupportedAmdIsa;

    const avail_before = try dev.queryAvailableVram();

    // Allocate code and data buffers BEFORE queue teardown ordering: on any failure,
    // destroy hardware queue FIRST before freeing any BO that might still be referenced!
    var mod = try dev.loadHsaco(TEST_HSACO_GFX1200);
    errdefer dev.unloadHsaco(&mod);

    // Non-multiple-of-64 vector length to exercise partial-workgroup bounds checking!
    const N: u32 = (1 << 20) + 37;
    const bytes: u64 = @as(u64, N) * 4;
    var buf_a = try dev.allocVram(bytes, false, true);
    errdefer dev.freeMem(&buf_a);
    var buf_b = try dev.allocVram(bytes, false, true);
    errdefer dev.freeMem(&buf_b);
    var buf_out = try dev.allocVram(bytes, false, true);
    errdefer dev.freeMem(&buf_out);
    var cnt_buf = try dev.allocHostCoherent(4096);
    errdefer dev.freeMem(&cnt_buf);

    try dev.initAqlQueue();
    // LIFO errdefer: queue is destroyed FIRST on any error before any buffer above is freed!
    errdefer dev.destroyQueueChecked() catch {};

    const k_add = try dev.getKernel(&mod, TEST_HSACO_GFX1200, "nano_vec_add");
    const k_inc = try dev.getKernel(&mod, TEST_HSACO_GFX1200, "nano_chain_inc");
    std.debug.print("tako amd-launch-test on {s} (isa={s}, KFD={d}.{d}, queue_id={d})\n", .{
        dev.node.name(),
        @tagName(dev.node.isa),
        dev.kfd_major,
        dev.kfd_minor,
        dev.queue.queue_id,
    });
    std.debug.print("  [OK] loaded HSACO (code_va=0x{x}, nano_vec_add.kd=0x{x}, kernarg={d}B, private={d}B)\n", .{
        mod.code_mem.gpu_va,
        k_add.kernel_object,
        k_add.kernarg_size,
        k_add.private_segment_size,
    });

    // 1. Vector add in CPU-visible ReBAR VRAM with non-multiple-of-64 tail
    const sa = buf_a.sliceAs(f32).?;
    const sb = buf_b.sliceAs(f32).?;
    const so = buf_out.sliceAs(f32).?;
    for (0..N) |i| {
        sa[i] = @floatFromInt(i & 1023);
        sb[i] = @as(f32, @floatFromInt((i * 7) & 511)) * 0.25;
        so[i] = -999.0;
    }
    asm volatile ("sfence" ::: .{ .memory = true });

    const args = VecAddArgs{
        .a_addr = buf_a.gpu_va,
        .b_addr = buf_b.gpu_va,
        .out_addr = buf_out.gpu_va,
        .n = N,
    };
    try dev.queue.reserveBatch(1, 64, 0);
    const ka_va = try dev.queue.stageKernargsFor(k_add, std.mem.asBytes(&args));
    const sig_va = try dev.queue.prepareSignal(0, 1);

    const groups: u32 = (N + 63) / 64;
    const t0 = nowNs();
    const pkt_id = try dev.queue.enqueueKernel(
        k_add,
        .{ groups, 1, 1 },
        .{ 64, 1, 1 },
        ka_va,
        true,
        amd_abi.HSA_FENCE_SCOPE_SYSTEM,
        amd_abi.HSA_FENCE_SCOPE_SYSTEM,
        sig_va,
    );
    try dev.queue.ringDoorbell(pkt_id);
    try dev.queue.waitSignalZero(0, 2_000_000_000);
    const dt_us = @as(f64, @floatFromInt(nowNs() - t0)) / 1e3;

    asm volatile ("lfence" ::: .{ .memory = true });
    var mismatches: usize = 0;
    for (0..N) |i| {
        const exp = sa[i] + sb[i];
        if (so[i] != exp) mismatches += 1;
    }
    if (mismatches != 0) return error.VectorAddMismatch;
    std.debug.print("  [OK] nano_vec_add ({d} floats in ReBAR VRAM, tail={d}): 0 mismatches in {d:.1} us\n", .{ N, N % 64, dt_us });

    // 2. Strict barrier ordering across AQL ring wrap (5000 stages > 4096-slot ring, in 2 waves of 2500!)
    //    First packet uses SYSTEM acquire (reads CPU-initialized counter), middle AGENT, tail SYSTEM release!
    const cnt = cnt_buf.sliceAs(u32).?;
    cnt[0] = 0;
    cnt[1] = 0;
    asm volatile ("sfence" ::: .{ .memory = true });

    const wave_steps: u32 = 2500;
    const total_steps: u32 = wave_steps * 2;
    var total_gpu_ns: u64 = 0;
    for (0..2) |wave| {
        dev.queue.resetKernargPoolIfIdle();
        const sig_slot: usize = 1 + wave;
        try dev.queue.reserveBatch(wave_steps, @as(u64, wave_steps) * 64, sig_slot);
        const sig = try dev.queue.prepareSignal(sig_slot, 1);
        var last_pkt: u64 = 0;
        const base: u32 = @intCast(wave * wave_steps);
        for (0..wave_steps) |s| {
            const cargs = ChainStepArgs{ .counter_addr = cnt_buf.gpu_va, .expected = base + @as(u32, @intCast(s)) };
            const cka = try dev.queue.stageKernargsFor(k_inc, std.mem.asBytes(&cargs));
            const is_first = (s == 0);
            const is_last = (s + 1 == wave_steps);
            last_pkt = try dev.queue.enqueueKernel(
                k_inc,
                .{ 1, 1, 1 },
                .{ 32, 1, 1 },
                cka,
                true,
                if (is_first) amd_abi.HSA_FENCE_SCOPE_SYSTEM else amd_abi.HSA_FENCE_SCOPE_AGENT,
                if (is_last) amd_abi.HSA_FENCE_SCOPE_SYSTEM else amd_abi.HSA_FENCE_SCOPE_AGENT,
                if (is_last) sig else 0,
            );
        }
        const tc0 = nowNs();
        try dev.queue.ringDoorbell(last_pkt);
        try dev.queue.waitSignalZero(sig_slot, 2_000_000_000);
        total_gpu_ns += nowNs() - tc0;
    }

    asm volatile ("lfence" ::: .{ .memory = true });
    if (cnt[0] != total_steps or cnt[1] != 0) {
        std.debug.print("  [FAIL] chain ordering mismatch: cnt[0]={d} (expected {d}), err=0x{x}\n", .{ cnt[0], total_steps, cnt[1] });
        return error.BarrierOrderingFailed;
    }
    const dtc_us = @as(f64, @floatFromInt(total_gpu_ns)) / 1e3;
    std.debug.print("  [OK] {d}-stage AQL barrier chain across ring wrap (2x{d}): cnt={d}/{d} exact in {d:.1} us ({d:.2} us/stage)\n", .{
        total_steps,
        wave_steps,
        cnt[0],
        total_steps,
        dtc_us,
        dtc_us / @as(f64, total_steps),
    });

    // Checked cleanup BEFORE reporting PASS: destroy queue -> free buffers -> unload HSACO -> check VRAM & active_allocs!
    try dev.destroyQueueChecked();
    try dev.freeMemChecked(&cnt_buf);
    try dev.freeMemChecked(&buf_out);
    try dev.freeMemChecked(&buf_b);
    try dev.freeMemChecked(&buf_a);
    try dev.unloadHsacoChecked(&mod);
    const avail_after = try dev.queryAvailableVram();
    try dev.deinitChecked();

    std.debug.print("  [OK] checked cleanup: active_allocs=0, VRAM available before={d} MiB -> after={d} MiB\n", .{
        avail_before / (1024 * 1024),
        avail_after / (1024 * 1024),
    });
    std.debug.print("PASS: AMD-1 bare-metal /dev/kfd + AQL queue + gfx1200 HSACO verified!\n", .{});
}

pub fn cmdAmdChainBench(gpu_selector: ?[]const u8) !void {
    var dev = try amd_kfd.KfdDevice.init(gpu_selector);
    errdefer dev.deinit();
    if (dev.node.isa != .amd_gfx1200) return error.UnsupportedAmdIsa;

    var mod = try dev.loadHsaco(TEST_HSACO_GFX1200);
    errdefer dev.unloadHsaco(&mod);
    try dev.initAqlQueue();
    errdefer dev.destroyQueueChecked() catch {};

    const k_nop = try dev.getKernel(&mod, TEST_HSACO_GFX1200, "nano_nop");

    const dummy: u64 = 0;
    const ka_va = try dev.queue.stageKernargsFor(k_nop, std.mem.asBytes(&dummy));

    std.debug.print("tako amd-chain-bench on {s} (isa={s}, AQL barrier-bit null-kernel chains)\n", .{
        dev.node.name(),
        @tagName(dev.node.isa),
    });

    const ns = [_]usize{ 1, 16, 64, 256, 512 };
    for (ns) |n_stages| {
        const iters: usize = 30;
        var enq_times: [iters]f64 = undefined;
        var gpu_times: [iters]f64 = undefined;

        // Warmup
        for (0..5) |_| {
            try dev.queue.reserveBatch(n_stages, 0, 0);
            const sig = try dev.queue.prepareSignal(0, 1);
            var last: u64 = 0;
            for (0..n_stages) |i| {
                const is_last = (i + 1 == n_stages);
                last = try dev.queue.enqueueKernel(
                    k_nop,
                    .{ 1, 1, 1 },
                    .{ 32, 1, 1 },
                    ka_va,
                    true,
                    amd_abi.HSA_FENCE_SCOPE_AGENT,
                    if (is_last) amd_abi.HSA_FENCE_SCOPE_SYSTEM else amd_abi.HSA_FENCE_SCOPE_AGENT,
                    if (is_last) sig else 0,
                );
            }
            try dev.queue.ringDoorbell(last);
            try dev.queue.waitSignalZero(0, 2_000_000_000);
        }

        for (0..iters) |it| {
            try dev.queue.reserveBatch(n_stages, 0, 0);
            const sig = try dev.queue.prepareSignal(0, 1);
            const t_enq0 = nowNs();
            var last: u64 = 0;
            for (0..n_stages) |i| {
                const is_last = (i + 1 == n_stages);
                last = try dev.queue.enqueueKernel(
                    k_nop,
                    .{ 1, 1, 1 },
                    .{ 32, 1, 1 },
                    ka_va,
                    true,
                    amd_abi.HSA_FENCE_SCOPE_AGENT,
                    if (is_last) amd_abi.HSA_FENCE_SCOPE_SYSTEM else amd_abi.HSA_FENCE_SCOPE_AGENT,
                    if (is_last) sig else 0,
                );
            }
            const t_db = nowNs();
            try dev.queue.ringDoorbell(last);
            try dev.queue.waitSignalZero(0, 2_000_000_000);
            const t_done = nowNs();
            enq_times[it] = @as(f64, @floatFromInt(t_db - t_enq0)) / 1e3;
            gpu_times[it] = @as(f64, @floatFromInt(t_done - t_db)) / 1e3;
        }
        std.mem.sort(f64, &enq_times, {}, std.sort.asc(f64));
        std.mem.sort(f64, &gpu_times, {}, std.sort.asc(f64));
        const enq_p50 = enq_times[iters / 2];
        const gpu_p50 = gpu_times[iters / 2];
        const gpu_p95 = gpu_times[(iters * 95) / 100];
        std.debug.print("  N={d: >3} stages: enqueue p50={d: >5.1} us | doorbell->done p50={d: >7.1} us ({d:.2} us/stage) | p95={d: >7.1} us\n", .{
            n_stages,
            enq_p50,
            gpu_p50,
            gpu_p50 / @as(f64, @floatFromInt(n_stages)),
            gpu_p95,
        });
    }

    try dev.destroyQueueChecked();
    try dev.unloadHsacoChecked(&mod);
    try dev.deinitChecked();
}

pub fn cmdAmdMembw(gpu_selector: ?[]const u8) !void {
    var dev = try amd_kfd.KfdDevice.init(gpu_selector);
    errdefer dev.deinit();
    if (dev.node.isa != .amd_gfx1200) return error.UnsupportedAmdIsa;

    var mod = try dev.loadHsaco(TEST_HSACO_GFX1200);
    errdefer dev.unloadHsaco(&mod);

    // Keep total allocation modest (64MiB src + 64MiB dst = 128MiB) so co-resident desktop/Vulkan clients are never evicted!
    const bytes: u64 = 64 * 1024 * 1024; // 64 MiB src + 64 MiB dst = 128 MiB moved
    const n_vec4: u32 = @intCast(bytes / 16);
    var src = try dev.allocVram(bytes, false, true);
    errdefer dev.freeMem(&src);
    var dst = try dev.allocVram(bytes, false, true);
    errdefer dev.freeMem(&dst);
    // Also allocate a pinned cached GTT source to measure PCIe cold-expert read bandwidth!
    var gtt_src = try dev.allocMem(
        bytes,
        amd_abi.KFD_IOC_ALLOC_MEM_FLAGS_GTT |
            amd_abi.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            amd_abi.KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC,
        true,
    );
    errdefer dev.freeMem(&gtt_src);

    try dev.initAqlQueue();
    errdefer dev.destroyQueueChecked() catch {};

    const k_copy = try dev.getKernel(&mod, TEST_HSACO_GFX1200, "nano_membw_copy");

    const src_u32 = src.sliceAs(u32).?;
    const dst_u32 = dst.sliceAs(u32).?;
    const gtt_u32 = gtt_src.sliceAs(u32).?;
    for (0..src_u32.len) |idx| {
        const v: u32 = 0xA5A5_0001 ^ (@as(u32, @truncate(idx)) *% 0x9e37_79b9);
        src_u32[idx] = v;
        gtt_u32[idx] = v ^ 0x5555_AAAA;
        dst_u32[idx] = 0xDEAD_BEEF;
    }
    asm volatile ("sfence" ::: .{ .memory = true });

    const groups: u32 = 1024;
    const block: u16 = 256;
    const args = MembwCopyArgs{
        .src_addr = src.gpu_va,
        .dst_addr = dst.gpu_va,
        .n_vec4 = n_vec4,
        .stride = groups * @as(u32, block),
    };
    const ka_va = try dev.queue.stageKernargsFor(k_copy, std.mem.asBytes(&args));

    // Warmup + full-buffer verification
    for (0..5) |w| {
        try dev.queue.reserveBatch(1, 0, 0);
        const sig = try dev.queue.prepareSignal(0, 1);
        const pkt = try dev.queue.enqueueKernel(
            k_copy,
            .{ groups, 1, 1 },
            .{ block, 1, 1 },
            ka_va,
            true,
            if (w == 0) amd_abi.HSA_FENCE_SCOPE_SYSTEM else amd_abi.HSA_FENCE_SCOPE_AGENT,
            amd_abi.HSA_FENCE_SCOPE_SYSTEM,
            sig,
        );
        try dev.queue.ringDoorbell(pkt);
        try dev.queue.waitSignalZero(0, 2_000_000_000);
    }

    const iters: usize = 25;
    var times: [iters]f64 = undefined;
    for (0..iters) |it| {
        try dev.queue.reserveBatch(1, 0, 0);
        const sig = try dev.queue.prepareSignal(0, 1);
        const pkt = try dev.queue.enqueueKernel(k_copy, .{ groups, 1, 1 }, .{ block, 1, 1 }, ka_va, true, amd_abi.HSA_FENCE_SCOPE_AGENT, amd_abi.HSA_FENCE_SCOPE_SYSTEM, sig);
        const t0 = nowNs();
        try dev.queue.ringDoorbell(pkt);
        try dev.queue.waitSignalZero(0, 2_000_000_000);
        times[it] = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
    }
    std.mem.sort(f64, &times, {}, std.sort.asc(f64));
    const p50_ms = times[iters / 2];
    const p95_ms = times[(iters * 95) / 100];
    const gb_s = (@as(f64, @floatFromInt(bytes * 2)) / 1e9) / (p50_ms / 1e3);

    // Full changed-pattern checksum AFTER timing!
    src_u32[0] ^= 0x1234_5678;
    src_u32[src_u32.len - 1] ^= 0x8765_4321;
    asm volatile ("sfence" ::: .{ .memory = true });
    {
        try dev.queue.reserveBatch(1, 0, 0);
        const sig = try dev.queue.prepareSignal(0, 1);
        const pkt = try dev.queue.enqueueKernel(k_copy, .{ groups, 1, 1 }, .{ block, 1, 1 }, ka_va, true, amd_abi.HSA_FENCE_SCOPE_SYSTEM, amd_abi.HSA_FENCE_SCOPE_SYSTEM, sig);
        try dev.queue.ringDoorbell(pkt);
        try dev.queue.waitSignalZero(0, 2_000_000_000);
    }
    asm volatile ("lfence" ::: .{ .memory = true });
    var mismatches: usize = 0;
    for (0..src_u32.len) |idx| {
        if (dst_u32[idx] != src_u32[idx]) mismatches += 1;
    }
    if (mismatches != 0) return error.MembwVerifyMismatch;

    // Also measure GTT -> VRAM read bandwidth (exact PCIe cold-expert miss rate for AMD-2!)
    const gtt_args = MembwCopyArgs{
        .src_addr = gtt_src.gpu_va,
        .dst_addr = dst.gpu_va,
        .n_vec4 = n_vec4,
        .stride = groups * @as(u32, block),
    };
    const gtt_ka_va = try dev.queue.stageKernargsFor(k_copy, std.mem.asBytes(&gtt_args));
    var gtt_times: [iters]f64 = undefined;
    for (0..iters) |it| {
        try dev.queue.reserveBatch(1, 0, 0);
        const sig = try dev.queue.prepareSignal(0, 1);
        const pkt = try dev.queue.enqueueKernel(k_copy, .{ groups, 1, 1 }, .{ block, 1, 1 }, gtt_ka_va, true, amd_abi.HSA_FENCE_SCOPE_SYSTEM, amd_abi.HSA_FENCE_SCOPE_SYSTEM, sig);
        const t0 = nowNs();
        try dev.queue.ringDoorbell(pkt);
        try dev.queue.waitSignalZero(0, 2_000_000_000);
        gtt_times[it] = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
    }
    asm volatile ("lfence" ::: .{ .memory = true });
    for (0..gtt_u32.len) |idx| {
        if (dst_u32[idx] != gtt_u32[idx]) return error.MembwVerifyMismatch;
    }
    std.mem.sort(f64, &gtt_times, {}, std.sort.asc(f64));
    const gtt_p50_ms = gtt_times[iters / 2];
    const gtt_gb_s = (@as(f64, @floatFromInt(bytes)) / 1e9) / (gtt_p50_ms / 1e3);

    try dev.destroyQueueChecked();
    try dev.freeMemChecked(&gtt_src);
    try dev.freeMemChecked(&dst);
    try dev.freeMemChecked(&src);
    try dev.unloadHsacoChecked(&mod);
    try dev.deinitChecked();

    std.debug.print("tako amd-membw on {s} (isa={s}, 64MiB->64MiB, full-verified):\n", .{
        dev.node.name(),
        @tagName(dev.node.isa),
    });
    std.debug.print("  VRAM->VRAM (128 MiB R+W): p50={d:.3} ms ({d:.1} GB/s) | p95={d:.3} ms\n", .{ p50_ms, gb_s, p95_ms });
    std.debug.print("  GTT ->VRAM ( 64 MiB Rd ): p50={d:.3} ms ({d:.1} GB/s PCIe cold-expert read)\n", .{ gtt_p50_ms, gtt_gb_s });
}

fn runSingleAmdKernel(
    dev: *amd_kfd.KfdDevice,
    kern: amd_kfd.AmdKernel,
    grid: [3]u32,
    block: [3]u16,
    args_bytes: []const u8,
) !f64 {
    dev.queue.resetKernargPoolIfIdle();
    try dev.queue.reserveBatch(1, std.mem.alignForward(u64, @max(args_bytes.len, 16), 64), 0);
    const ka = try dev.queue.stageKernargsFor(kern, args_bytes);
    const sig = try dev.queue.prepareSignal(0, 1);
    const t0 = nowNs();
    const pkt = try dev.queue.enqueueKernel(
        kern,
        grid,
        block,
        ka,
        true,
        amd_abi.HSA_FENCE_SCOPE_SYSTEM,
        amd_abi.HSA_FENCE_SCOPE_SYSTEM,
        sig,
    );
    try dev.queue.ringDoorbell(pkt);
    try dev.queue.waitSignalZero(0, 5_000_000_000);
    return @as(f64, @floatFromInt(nowNs() - t0)) / 1e3;
}

pub fn cmdAmdKernelTest(gpu_selector: ?[]const u8) !void {
    var dev = try amd_kfd.KfdDevice.init(gpu_selector);
    errdefer dev.deinit();
    if (dev.node.isa != .amd_gfx1200) return error.UnsupportedAmdIsa;

    const avail_before = try dev.queryAvailableVram();
    var mod = try dev.loadHsaco(QWEN4_HSACO_GFX1200);
    errdefer dev.unloadHsaco(&mod);

    // Total VRAM footprint < 32 MiB (safe alongside co-resident desktop/Vulkan workloads!)
    var buf_x = try dev.allocVram(4 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_x);
    var buf_w = try dev.allocVram(16 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_w);
    var buf_w2 = try dev.allocVram(8 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_w2);
    var buf_sb = try dev.allocVram(4 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_sb);
    var buf_y = try dev.allocVram(4 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_y);
    var buf_aux = try dev.allocVram(4 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_aux);

    try dev.initAqlQueue();
    errdefer dev.destroyQueueChecked() catch {};

    const k_rms = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_rmsnorm");
    const k_emb = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_embed_affine8");
    const k_q8 = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_qmm_affine8");
    const k_q6 = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_qmm_affine6");
    const k_mgu = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_moe_gate_up");
    const k_mdn = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_moe_down_fused");
    const k_gdn = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_gdn_delta");
    const k_wmma = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_wmma_bf16_probe");

    std.debug.print("tako amd-kernel-test on {s} (isa={s}, KFD={d}.{d}, 20 bare-metal Qwen4 kernels + AQL replay)\n", .{
        dev.node.name(),
        @tagName(dev.node.isa),
        dev.kfd_major,
        dev.kfd_minor,
    });

    // 1. amd_rmsnorm (S=4, dim=2048) vs CPU FP32 oracle
    {
        const S: usize = 4;
        const D: usize = 2048;
        const eps: f32 = 1e-6;
        const x16 = buf_x.sliceAs(u16).?;
        const w16 = buf_sb.sliceAs(u16).?;
        const y16 = buf_y.sliceAs(u16).?;
        for (0..S * D) |i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17) % 101)) - 50)) * 0.05;
            x16[i] = f32ToBf16(v);
        }
        for (0..D) |i| {
            const w: f32 = 0.75 + @as(f32, @floatFromInt(i % 23)) * 0.02;
            w16[i] = f32ToBf16(w);
        }
        asm volatile ("sfence" ::: .{ .memory = true });

        const a = kabi.RmsNormArgs{
            .x_addr = buf_x.gpu_va,
            .w_addr = buf_sb.gpu_va,
            .out_addr = buf_y.gpu_va,
            .dim = D,
            .eps = eps,
            .flags = 0,
        };
        const us = try runSingleAmdKernel(&dev, k_rms, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&a));
        asm volatile ("lfence" ::: .{ .memory = true });
        var max_err: f32 = 0.0;
        for (0..S) |s| {
            var sq: f32 = 0.0;
            for (0..D) |d| {
                const v = bf16ToF32(x16[s * D + d]);
                sq += v * v;
            }
            const inv_r = 1.0 / @sqrt(sq / @as(f32, D) + eps);
            for (0..D) |d| {
                const ref = bf16ToF32(f32ToBf16((bf16ToF32(x16[s * D + d]) * inv_r) * bf16ToF32(w16[d])));
                const got = bf16ToF32(y16[s * D + d]);
                try updateMaxErr(&max_err, got, ref);
            }
        }
        if (!(max_err <= 0.02)) return error.AmdRmsNormMismatch;
        std.debug.print("  [OK] amd_rmsnorm       (S=4, D=2048): max_abs_diff={d:.5} in {d:.1} us\n", .{ max_err, us });
    }

    // 2. amd_embed_affine8 (S=4, dim=2048, g=64, tile=4) vs CPU oracle
    {
        const S: usize = 4;
        const D: usize = 2048;
        const G: usize = 64;
        const gpr: usize = D / G;
        const w8 = buf_w.slice().?;
        const s16 = buf_sb.sliceAs(u16).?;
        const b16 = buf_sb.sliceAs(u16).?[16384..];
        const tids = buf_aux.sliceAs(u32).?;
        const y16 = buf_y.sliceAs(u16).?;
        const ids = [_]u32{ 3, 17, 42, 7 };
        for (ids, 0..) |t, i| tids[i] = t;
        for (0..64) |v| {
            for (0..D) |d| w8[v * D + d] = @truncate((v * 31 + d * 7) & 0xff);
            for (0..gpr) |g| {
                s16[v * gpr + g] = f32ToBf16(0.004 + @as(f32, @floatFromInt((v + g) % 7)) * 0.001);
                b16[v * gpr + g] = f32ToBf16(-0.5 + @as(f32, @floatFromInt(g % 5)) * 0.1);
            }
        }
        asm volatile ("sfence" ::: .{ .memory = true });
        const a = kabi.Qwen4EmbedAffine8Args{
            .w_addr = buf_w.gpu_va,
            .s_addr = buf_sb.gpu_va,
            .b_addr = buf_sb.gpu_va + 16384 * 2,
            .out_bf16 = buf_y.gpu_va,
            .tok_ids_addr = buf_aux.gpu_va,
            .tok_id = 0,
            .dim = D,
            .group_size = G,
            .tile_count = 4,
        };
        const us = try runSingleAmdKernel(&dev, k_emb, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&a));
        asm volatile ("lfence" ::: .{ .memory = true });
        var mismatches: usize = 0;
        for (0..S) |s| {
            const tok: usize = ids[s];
            for (0..D) |d| {
                const grp = d / G;
                const ref = f32ToBf16(@mulAdd(f32, @floatFromInt(w8[tok * D + d]), bf16ToF32(s16[tok * gpr + grp]), bf16ToF32(b16[tok * gpr + grp])));
                for (0..4) |tc| {
                    if (y16[s * (4 * D) + tc * D + d] != ref) mismatches += 1;
                }
            }
        }
        if (mismatches != 0) return error.AmdEmbedMismatch;
        std.debug.print("  [OK] amd_embed_affine8 (S=4, D=2048, tile=4): 0 mismatches in {d:.1} us\n", .{us});
    }

    // 3. amd_qmm_affine8 (M=2048, K=2048, g=64, out_mode=0) vs CPU FP32 oracle + real GB/s!
    {
        const M: usize = 2048;
        const K: usize = 2048;
        const G: usize = 64;
        const gpr: usize = K / G;
        const x16 = buf_x.sliceAs(u16).?;
        const w8 = buf_w.slice().?;
        const s16 = buf_sb.sliceAs(u16).?;
        const b16 = buf_sb.sliceAs(u16).?[M * gpr ..];
        const y16 = buf_y.sliceAs(u16).?;
        for (0..K) |k| x16[k] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((k * 13) % 41)) - 20)) * 0.02);
        for (0..M) |m| {
            for (0..K) |k| w8[m * K + k] = @truncate((m * 19 + k * 7 + 3) & 0xff);
            for (0..gpr) |g| {
                s16[m * gpr + g] = f32ToBf16(0.002 + @as(f32, @floatFromInt((m + g) % 5)) * 0.0005);
                b16[m * gpr + g] = f32ToBf16(-0.25 + @as(f32, @floatFromInt((m * 3 + g) % 7)) * 0.04);
            }
        }
        asm volatile ("sfence" ::: .{ .memory = true });

        const a = kabi.Qwen4QmmAffine8Args{
            .x_addr = buf_x.gpu_va,
            .w_addr = buf_w.gpu_va,
            .s_addr = buf_sb.gpu_va,
            .b_addr = buf_sb.gpu_va + M * gpr * 2,
            .y_addr = buf_y.gpu_va,
            .M = M,
            .K = K,
            .group_size = G,
            .S = 1,
            .out_mode = 0,
        };
        // Warmup + timed run
        _ = try runSingleAmdKernel(&dev, k_q8, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a));
        var best_us: f64 = 1e18;
        for (0..10) |_| {
            const us = try runSingleAmdKernel(&dev, k_q8, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a));
            if (us < best_us) best_us = us;
        }
        asm volatile ("lfence" ::: .{ .memory = true });

        var max_err: f32 = 0.0;
        for (0..64) |m_idx| {
            const m = (m_idx * 31) % M;
            var acc: f32 = 0.0;
            for (0..gpr) |g| {
                const sc = bf16ToF32(s16[m * gpr + g]);
                const bi = bf16ToF32(b16[m * gpr + g]);
                var dot: f32 = 0.0;
                var xsum: f32 = 0.0;
                for (0..G) |j| {
                    const k = g * G + j;
                    const xv = bf16ToF32(x16[k]);
                    dot += xv * @as(f32, @floatFromInt(w8[m * K + k]));
                    xsum += xv;
                }
                acc += dot * sc + xsum * bi;
            }
            const ref = bf16ToF32(f32ToBf16(acc));
            const got = bf16ToF32(y16[m]);
            try updateMaxErr(&max_err, got, ref);
        }
        if (!(max_err <= 0.05)) return error.AmdQmm8Mismatch;
        const w_bytes: f64 = @floatFromInt(M * K + M * gpr * 4);
        const gb_s = (w_bytes / 1e9) / (best_us / 1e6);
        std.debug.print("  [OK] amd_qmm_affine8   (2048x2048 g=64): max_abs_diff={d:.5} | best={d:.1} us ({d:.1} GB/s)\n", .{ max_err, best_us, gb_s });

        // 3b. RDNA 4 WMMA exact integer-code MatMul (`amd_qmm_affine8_wmma`, S=64, 2048x2048 g=64) vs scalar `amd_qmm_affine8`!
        const k_q8w = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_qmm_affine8_wmma");
        const S_wmma: usize = 64;
        for (0..S_wmma * K) |i| {
            x16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + 7) % 41)) - 20)) * 0.02);
        }
        asm volatile ("sfence" ::: .{ .memory = true });

        var a_ref = a;
        a_ref.S = S_wmma;
        a_ref.y_addr = buf_y.gpu_va;
        var a_wmma = a_ref;
        a_wmma.y_addr = buf_aux.gpu_va;

        const us_scalar_s64 = try runSingleAmdKernel(&dev, k_q8, .{ (M + 3) / 4, S_wmma, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a_ref));
        _ = try runSingleAmdKernel(&dev, k_q8w, .{ (M + 63) / 64, (S_wmma + 15) / 16, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a_wmma));
        var best_wmma_us: f64 = 1e18;
        for (0..10) |_| {
            const us_w = try runSingleAmdKernel(&dev, k_q8w, .{ (M + 63) / 64, (S_wmma + 15) / 16, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a_wmma));
            if (us_w < best_wmma_us) best_wmma_us = us_w;
        }
        asm volatile ("lfence" ::: .{ .memory = true });

        const y_wmma = buf_aux.sliceAs(u16).?;
        var max_wmma_diff: f32 = 0.0;
        for (0..S_wmma * M) |i| {
            try updateMaxErr(&max_wmma_diff, bf16ToF32(y_wmma[i]), bf16ToF32(y16[i]));
        }
        if (!(max_wmma_diff <= 0.02)) return error.AmdQmm8WmmaMismatch;
        const flops: f64 = 2.0 * @as(f64, S_wmma) * @as(f64, M) * @as(f64, K);
        const tflops = (flops / 1e12) / (best_wmma_us / 1e6);
        std.debug.print("  [OK] amd_qmm_affine8_w (S=64 2048x2048): max_diff={d:.5} | {d:.1} us ({d:.1} TFLOPS, {d:.2}x vs scalar {d:.1} us)\n", .{
            max_wmma_diff, best_wmma_us, tflops, us_scalar_s64 / best_wmma_us, us_scalar_s64,
        });
    }

    // 4. amd_qmm_affine6 (M=2048, K=2048, g=64) vs CPU FP32 oracle!
    {
        const M: usize = 2048;
        const K: usize = 2048;
        const G: usize = 64;
        const gpr: usize = K / G;
        const blk16: usize = K / 16;
        const x16 = buf_x.sliceAs(u16).?;
        const w32 = buf_w.sliceAs(u32).?;
        const s16 = buf_sb.sliceAs(u16).?;
        const b16 = buf_sb.sliceAs(u16).?[M * gpr ..];
        const y16 = buf_y.sliceAs(u16).?;
        for (0..M * blk16 * 3) |i| w32[i] = @truncate((i *% 0x27d4_eb2d) ^ 0x1357_9bdf);
        asm volatile ("sfence" ::: .{ .memory = true });

        const a = kabi.Qwen4QmmAffine6Args{
            .x_addr = buf_x.gpu_va,
            .w_addr = buf_w.gpu_va,
            .s_addr = buf_sb.gpu_va,
            .b_addr = buf_sb.gpu_va + M * gpr * 2,
            .y_addr = buf_y.gpu_va,
            .M = M,
            .K = K,
            .group_size = G,
            .S = 1,
        };
        _ = try runSingleAmdKernel(&dev, k_q6, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a));
        var best_us: f64 = 1e18;
        for (0..10) |_| {
            const us = try runSingleAmdKernel(&dev, k_q6, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a));
            if (us < best_us) best_us = us;
        }
        asm volatile ("lfence" ::: .{ .memory = true });

        var max_err: f32 = 0.0;
        for (0..64) |m_idx| {
            const m = (m_idx * 29) % M;
            var acc: f32 = 0.0;
            for (0..blk16) |bi16| {
                const w0 = w32[(m * blk16 + bi16) * 3 + 0];
                const w1 = w32[(m * blk16 + bi16) * 3 + 1];
                const w2 = w32[(m * blk16 + bi16) * 3 + 2];
                const grp = bi16 >> 2;
                const sc = bf16ToF32(s16[m * gpr + grp]);
                const bi = bf16ToF32(b16[m * gpr + grp]);
                const qs = [16]u32{
                    (w0 >> 0) & 0x3f,               (w0 >> 6) & 0x3f,
                    (w0 >> 12) & 0x3f,              (w0 >> 18) & 0x3f,
                    (w0 >> 24) & 0x3f,              ((w0 >> 30) | (w1 << 2)) & 0x3f,
                    (w1 >> 4) & 0x3f,               (w1 >> 10) & 0x3f,
                    (w1 >> 16) & 0x3f,              (w1 >> 22) & 0x3f,
                    ((w1 >> 28) | (w2 << 4)) & 0x3f, (w2 >> 2) & 0x3f,
                    (w2 >> 8) & 0x3f,               (w2 >> 14) & 0x3f,
                    (w2 >> 20) & 0x3f,              (w2 >> 26) & 0x3f,
                };
                var dot: f32 = 0.0;
                var xsum: f32 = 0.0;
                for (0..16) |j| {
                    const xv = bf16ToF32(x16[bi16 * 16 + j]);
                    dot += xv * @as(f32, @floatFromInt(qs[j]));
                    xsum += xv;
                }
                acc += dot * sc + xsum * bi;
            }
            const ref = bf16ToF32(f32ToBf16(acc));
            const got = bf16ToF32(y16[m]);
            try updateMaxErr(&max_err, got, ref);
        }
        if (!(max_err <= 0.05)) return error.AmdQmm6Mismatch;
        const w_bytes: f64 = @floatFromInt(M * blk16 * 12 + M * gpr * 4);
        const gb_s = (w_bytes / 1e9) / (best_us / 1e6);
        std.debug.print("  [OK] amd_qmm_affine6   (2048x2048 g=64): max_abs_diff={d:.5} | best={d:.1} us ({d:.1} GB/s)\n", .{ max_err, best_us, gb_s });
    }

    // 5. amd_moe_gate_up + amd_moe_down_fused (H=512, K=2048, top_k=8, 4-bit g=64) vs CPU FP32 oracle!
    {
        const H: usize = 512;
        const K: usize = 2048;
        const E: usize = 8;
        const gpr_gu: usize = K / 64;
        const w32_g = buf_w.sliceAs(u32).?;
        const w32_u = buf_w2.sliceAs(u32).?;
        const x16 = buf_x.sliceAs(u16).?;
        const sb16 = buf_sb.sliceAs(u16).?;
        const mid16 = buf_y.sliceAs(u16).?;
        const idx32 = buf_aux.sliceAs(u32).?;
        for (0..E) |e| idx32[e] = @intCast((e * 3) % E);
        const gu_words = E * H * (K / 8);
        for (0..gu_words) |i| {
            w32_g[i] = @truncate((i *% 0x9e37_79b1) ^ 0x55aa_33cc);
            w32_u[i] = @truncate((i *% 0x85eb_ca6b) ^ 0xaa55_cc33);
        }
        const gs_off: usize = 0;
        const gb_off: usize = E * H * gpr_gu;
        const us_off: usize = 2 * E * H * gpr_gu;
        const ub_off: usize = 3 * E * H * gpr_gu;
        for (0..E * H * gpr_gu) |i| {
            sb16[gs_off + i] = f32ToBf16(0.02 + @as(f32, @floatFromInt(i % 5)) * 0.005);
            sb16[gb_off + i] = f32ToBf16(-0.15 + @as(f32, @floatFromInt(i % 7)) * 0.03);
            sb16[us_off + i] = f32ToBf16(0.015 + @as(f32, @floatFromInt((i + 1) % 5)) * 0.004);
            sb16[ub_off + i] = f32ToBf16(-0.12 + @as(f32, @floatFromInt((i + 2) % 7)) * 0.02);
        }
        asm volatile ("sfence" ::: .{ .memory = true });

        const gu = kabi.Qwen4MoeGateUpArgs{
            .x_addr = buf_x.gpu_va,
            .gw_addr = buf_w.gpu_va,
            .gs_addr = buf_sb.gpu_va + gs_off * 2,
            .gb_addr = buf_sb.gpu_va + gb_off * 2,
            .uw_addr = buf_w2.gpu_va,
            .us_addr = buf_sb.gpu_va + us_off * 2,
            .ub_addr = buf_sb.gpu_va + ub_off * 2,
            .idx_addr = buf_aux.gpu_va,
            .out_addr = buf_y.gpu_va,
            .H = H,
            .K = K,
            .top_k = 8,
            .group_size = 64,
        };
        const us_gu = try runSingleAmdKernel(&dev, k_mgu, .{ H / 4, 8, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&gu));
        asm volatile ("lfence" ::: .{ .memory = true });

        var max_err: f32 = 0.0;
        for (0..8) |ks| {
            const ex = idx32[ks];
            for (0..16) |hi| {
                const h = (hi * 31) % H;
                var gacc: f32 = 0.0;
                var uacc: f32 = 0.0;
                for (0..gpr_gu) |g| {
                    const gsc = bf16ToF32(sb16[gs_off + (ex * H + h) * gpr_gu + g]);
                    const gbi = bf16ToF32(sb16[gb_off + (ex * H + h) * gpr_gu + g]);
                    const usc = bf16ToF32(sb16[us_off + (ex * H + h) * gpr_gu + g]);
                    const ubi = bf16ToF32(sb16[ub_off + (ex * H + h) * gpr_gu + g]);
                    var gd: f32 = 0.0;
                    var ud: f32 = 0.0;
                    var xs: f32 = 0.0;
                    for (0..8) |wi| {
                        const gw = w32_g[((ex * H + h) * (K / 8)) + g * 8 + wi];
                        const uw = w32_u[((ex * H + h) * (K / 8)) + g * 8 + wi];
                        for (0..8) |ni| {
                            const xv = bf16ToF32(x16[g * 64 + wi * 8 + ni]);
                            gd += xv * @as(f32, @floatFromInt((gw >> @intCast(ni * 4)) & 0xf));
                            ud += xv * @as(f32, @floatFromInt((uw >> @intCast(ni * 4)) & 0xf));
                            xs += xv;
                        }
                    }
                    gacc += gd * gsc + xs * gbi;
                    uacc += ud * usc + xs * ubi;
                }
                const gf = bf16ToF32(f32ToBf16(gacc));
                const uf = bf16ToF32(f32ToBf16(uacc));
                const ref = bf16ToF32(f32ToBf16((gf / (1.0 + @exp(-gf))) * uf));
                const got = bf16ToF32(mid16[ks * H + h]);
                try updateMaxErr(&max_err, got, ref);
            }
        }
        if (!(max_err <= 0.05)) return error.AmdMoeGateUpMismatch;
        std.debug.print("  [OK] amd_moe_gate_up   (8x512x2048 4b): max_abs_diff={d:.5} in {d:.1} us\n", .{ max_err, us_gu });

        // Also test amd_moe_down_fused (M=2048, K=512, top_k=8, hc_inject_addr=0 -> direct write!)
        const rw_off_u32: usize = 64;
        const rw_f32: [*]f32 = @ptrCast(@alignCast(buf_aux.host_ptr.? + rw_off_u32 * 4));
        const sh_out_off: usize = 4096;
        const sh_eg_off: usize = 16384;
        const sh_out16: [*]u16 = @ptrCast(@alignCast(buf_aux.host_ptr.? + sh_out_off));
        const sh_eg16: [*]u16 = @ptrCast(@alignCast(buf_aux.host_ptr.? + sh_eg_off));
        for (0..8) |k| rw_f32[k] = 0.125;
        for (0..K) |m| sh_out16[m] = f32ToBf16(0.25);
        sh_eg16[0] = f32ToBf16(0.0); // sigmoid(0) = 0.5
        asm volatile ("sfence" ::: .{ .memory = true });

        const dn = kabi.Qwen4MoeDownFusedArgs{
            .mid_addr = buf_y.gpu_va,
            .w_addr = buf_w.gpu_va,
            .s_addr = buf_sb.gpu_va + gs_off * 2,
            .b_addr = buf_sb.gpu_va + gb_off * 2,
            .idx_addr = buf_aux.gpu_va,
            .rw_addr = buf_aux.gpu_va + rw_off_u32 * 4,
            .sh_out_addr = buf_aux.gpu_va + sh_out_off,
            .sh_egate_addr = buf_aux.gpu_va + sh_eg_off,
            .hc_inject_addr = 0,
            .hyper_addr = buf_x.gpu_va + 65536,
            .M = K,
            .K = H,
        };
        const us_dn = try runSingleAmdKernel(&dev, k_mdn, .{ K / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dn));
        asm volatile ("lfence" ::: .{ .memory = true });
        const out16: [*]u16 = @ptrCast(@alignCast(buf_x.host_ptr.? + 65536));
        const gpr_dn = H / 64;
        var max_err_dn: f32 = 0.0;
        for (0..32) |mi| {
            const m = (mi * 59) % K;
            var racc: f32 = 0.0;
            for (0..8) |ks| {
                const ex = idx32[ks];
                var dacc: f32 = 0.0;
                for (0..gpr_dn) |g| {
                    const sc = bf16ToF32(sb16[gs_off + (ex * K + m) * gpr_dn + g]);
                    const bi = bf16ToF32(sb16[gb_off + (ex * K + m) * gpr_dn + g]);
                    var dt: f32 = 0.0;
                    var xs: f32 = 0.0;
                    for (0..8) |wi| {
                        const w = w32_g[((ex * K + m) * (H / 8)) + g * 8 + wi];
                        for (0..8) |ni| {
                            const xv = bf16ToF32(mid16[ks * H + g * 64 + wi * 8 + ni]);
                            dt += xv * @as(f32, @floatFromInt((w >> @intCast(ni * 4)) & 0xf));
                            xs += xv;
                        }
                    }
                    dacc += dt * sc + xs * bi;
                }
                racc += 0.125 * bf16ToF32(f32ToBf16(dacc));
            }
            const ref = bf16ToF32(f32ToBf16(0.5 * 0.25 + bf16ToF32(f32ToBf16(racc))));
            const got = bf16ToF32(out16[m]);
            try updateMaxErr(&max_err_dn, got, ref);
        }
        if (!(max_err_dn <= 0.05)) return error.AmdMoeDownMismatch;
        std.debug.print("  [OK] amd_moe_down_fused(8x2048x512 4b): max_abs_diff={d:.5} in {d:.1} us\n", .{ max_err_dn, us_dn });

        // Bit-exact verification of tiered pointer-table MoE kernels (`amd_moe_gate_up_tier` + `amd_moe_down_fused_tier`)
        // against the contiguous MoE kernels on the exact same weights!
        const k_mgu_t = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_moe_gate_up_tier");
        const k_mdn_t = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_moe_down_fused_tier");
        const tbl_off: usize = 32768;
        const tbl_ptr: [*]kabi.AmdExpertTierEntry = @ptrCast(@alignCast(buf_aux.host_ptr.? + tbl_off));
        const exp_gu_w_bytes: u64 = H * (K / 2);
        const exp_gu_sb_bytes: u64 = H * gpr_gu * 2;
        const exp_dn_w_bytes: u64 = K * (H / 2);
        const exp_dn_sb_bytes: u64 = K * gpr_dn * 2;
        for (0..E) |ex| {
            tbl_ptr[ex] = .{
                .gw = buf_w.gpu_va + ex * exp_gu_w_bytes,
                .gs = buf_sb.gpu_va + gs_off * 2 + ex * exp_gu_sb_bytes,
                .gb = buf_sb.gpu_va + gb_off * 2 + ex * exp_gu_sb_bytes,
                .uw = buf_w2.gpu_va + ex * exp_gu_w_bytes,
                .us = buf_sb.gpu_va + us_off * 2 + ex * exp_gu_sb_bytes,
                .ub = buf_sb.gpu_va + ub_off * 2 + ex * exp_gu_sb_bytes,
                .flags = 1,
                .dw = buf_w.gpu_va + ex * exp_dn_w_bytes,
                .ds = buf_sb.gpu_va + gs_off * 2 + ex * exp_dn_sb_bytes,
                .db = buf_sb.gpu_va + gb_off * 2 + ex * exp_dn_sb_bytes,
            };
        }
        asm volatile ("sfence" ::: .{ .memory = true });

        const gu_t = kabi.AmdMoeGateUpTierArgs{
            .x_addr = buf_x.gpu_va,
            .table_addr = buf_aux.gpu_va + tbl_off,
            .idx_addr = buf_aux.gpu_va,
            .out_addr = buf_y.gpu_va + 65536,
            .H = H,
            .K = K,
            .top_k = 8,
            .group_size = 64,
            .num_experts = E,
        };
        const us_gut = try runSingleAmdKernel(&dev, k_mgu_t, .{ H / 4, 8, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&gu_t));
        const dn_t = kabi.AmdMoeDownFusedTierArgs{
            .mid_addr = buf_y.gpu_va + 65536,
            .table_addr = buf_aux.gpu_va + tbl_off,
            .idx_addr = buf_aux.gpu_va,
            .rw_addr = buf_aux.gpu_va + rw_off_u32 * 4,
            .sh_out_addr = buf_aux.gpu_va + sh_out_off,
            .sh_egate_addr = buf_aux.gpu_va + sh_eg_off,
            .hc_inject_addr = 0,
            .hyper_addr = buf_x.gpu_va + 131072,
            .M = K,
            .K = H,
            .num_experts = E,
        };
        const us_dnt = try runSingleAmdKernel(&dev, k_mdn_t, .{ K / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dn_t));
        asm volatile ("lfence" ::: .{ .memory = true });

        const mid16_t: [*]const u16 = @ptrCast(@alignCast(buf_y.host_ptr.? + 65536));
        for (0..8 * H) |ii| {
            if (mid16_t[ii] != mid16[ii]) return error.AmdMoeGateUpTierMismatch;
        }
        const out16_t: [*]const u16 = @ptrCast(@alignCast(buf_x.host_ptr.? + 131072));
        for (0..K) |ii| {
            if (out16_t[ii] != out16[ii]) return error.AmdMoeDownTierMismatch;
        }
        std.debug.print("  [OK] amd_moe_*_tier    (bit-exact vs dense): gate_up={d:.1} us, down={d:.1} us\n", .{ us_gut, us_dnt });
    }

    // 6. amd_gdn_delta (S=2, 32 heads x 128x128 FP32 state) vs CPU FP32 oracle!
    {
        const S: usize = 2;
        const st_f32 = buf_w.sliceAs(f32).?; // 32 * 128 * 128 * 4 = 2 MiB
        const st_out_f32 = buf_w2.sliceAs(f32).?;
        const qkv16 = buf_x.sliceAs(u16).?; // S * 8192 * 2
        const ab16 = buf_sb.sliceAs(u16).?;
        const y16 = buf_y.sliceAs(u16).?;
        @memset(st_f32[0 .. 32 * 128 * 128], 0.0);
        for (0..32 * 128 * 128) |i| st_f32[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.01;
        for (0..S * 8192) |i| qkv16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 29)) - 14)) * 0.02);
        // layout in buf_sb: a[S*32] @0, b[S*32] @256, A_log[32] @512, dt_bias[32] @768 (u16 offsets)
        for (0..S * 32) |i| {
            ab16[i] = f32ToBf16(-1.5 + @as(f32, @floatFromInt(i % 7)) * 0.2);
            ab16[256 + i] = f32ToBf16(-0.5 + @as(f32, @floatFromInt(i % 5)) * 0.25);
        }
        for (0..32) |h| {
            ab16[512 + h] = f32ToBf16(-2.0 + @as(f32, @floatFromInt(h % 4)) * 0.1);
            ab16[768 + h] = f32ToBf16(0.25);
        }
        asm volatile ("sfence" ::: .{ .memory = true });

        const gd = kabi.Qwen4GdnDeltaArgs{
            .qkv_addr = buf_x.gpu_va,
            .a_addr = buf_sb.gpu_va,
            .b_addr = buf_sb.gpu_va + 256 * 2,
            .A_log_addr = buf_sb.gpu_va + 512 * 2,
            .dt_bias_addr = buf_sb.gpu_va + 768 * 2,
            .state_addr = buf_w.gpu_va,
            .state_out_addr = buf_w2.gpu_va,
            .y_addr = buf_y.gpu_va,
            .S = S,
            .flags = 3,
        };
        const us_gd = try runSingleAmdKernel(&dev, k_gdn, .{ 8, 32, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&gd));
        asm volatile ("lfence" ::: .{ .memory = true });

        // Verify head hv=0, dv=0..3 across S=2 on CPU!
        var max_err_y: f32 = 0.0;
        var max_err_st: f32 = 0.0;
        for (0..4) |dv| {
            var srow: [128]f32 = undefined;
            for (0..128) |dk| srow[dk] = st_f32[dv * 128 + dk];
            const neg_exp_a = -@exp(bf16ToF32(ab16[512]));
            const dt_b = bf16ToF32(ab16[768]);
            for (0..S) |t| {
                const av = bf16ToF32(ab16[t * 32]) + dt_b;
                const sp = if (av > 20.0) av else @log(1.0 + @exp(av));
                const g_val = @exp(neg_exp_a * sp);
                const beta = 1.0 / (1.0 + @exp(-bf16ToF32(ab16[256 + t * 32])));
                var kdot: f32 = 0.0;
                for (0..128) |dk| {
                    srow[dk] *= g_val;
                    kdot += srow[dk] * bf16ToF32(qkv16[t * 8192 + 2048 + dk]);
                }
                const v_val = bf16ToF32(qkv16[t * 8192 + 4096 + dv]);
                const delta = (v_val - kdot) * beta;
                var yval: f32 = 0.0;
                for (0..128) |dk| {
                    srow[dk] += bf16ToF32(qkv16[t * 8192 + 2048 + dk]) * delta;
                    yval += srow[dk] * bf16ToF32(qkv16[t * 8192 + dk]);
                }
                const got_y = bf16ToF32(y16[t * 4096 + dv]);
                const ref_y = bf16ToF32(f32ToBf16(yval));
                try updateMaxErr(&max_err_y, got_y, ref_y);
            }
            for (0..128) |dk| {
                try updateMaxErr(&max_err_st, st_out_f32[dv * 128 + dk], srow[dk]);
            }
        }
        if (!(max_err_y <= 0.01) or !(max_err_st <= 1e-4)) return error.AmdGdnMismatch;
        std.debug.print("  [OK] amd_gdn_delta     (S=2, 32x128x128): y_diff={d:.5}, st_diff={d:.6} in {d:.1} us\n", .{ max_err_y, max_err_st, us_gd });
    }

    // 7. amd_wmma_bf16_probe: empirical one-hot hardware probe of RDNA4 v_wmma_f32_16x16x16_bf16!
    {
        const a16 = buf_x.sliceAs(u16).?;
        const b16 = buf_sb.sliceAs(u16).?;
        const c32 = buf_y.sliceAs(f32).?;
        // Probe 1: A = all 1.0, B = all 1.0 -> every output C[lane*8 + i] MUST equal 16.0!
        const one_bf = f32ToBf16(1.0);
        for (0..256) |i| {
            a16[i] = one_bf;
            b16[i] = one_bf;
            c32[i] = -1.0;
        }
        asm volatile ("sfence" ::: .{ .memory = true });
        const wp = WmmaProbeArgs{ .a_addr = buf_x.gpu_va, .b_addr = buf_sb.gpu_va, .c_addr = buf_y.gpu_va };
        const us_w = try runSingleAmdKernel(&dev, k_wmma, .{ 1, 1, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&wp));
        asm volatile ("lfence" ::: .{ .memory = true });
        var all_16 = true;
        for (0..256) |i| {
            if (c32[i] != 16.0) all_16 = false;
        }
        if (!all_16) return error.AmdWmmaAllOnesFailed;

        // Probe 2: One-hot A[lane=3, idx=5] = 2.0, B[lane=7, idx=5] = 3.0 -> find exact output (lane, idx) = 6.0!
        @memset(a16[0..256], 0);
        @memset(b16[0..256], 0);
        a16[3 * 8 + 5] = f32ToBf16(2.0);
        b16[7 * 8 + 5] = f32ToBf16(3.0);
        asm volatile ("sfence" ::: .{ .memory = true });
        _ = try runSingleAmdKernel(&dev, k_wmma, .{ 1, 1, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&wp));
        asm volatile ("lfence" ::: .{ .memory = true });
        var hit_lane: usize = 999;
        var hit_idx: usize = 999;
        var hit_count: usize = 0;
        var nonzero_other: usize = 0;
        for (0..32) |l| {
            for (0..8) |idx| {
                const v = c32[l * 8 + idx];
                if (v == 6.0) {
                    hit_lane = l;
                    hit_idx = idx;
                    hit_count += 1;
                } else if (v != 0.0) {
                    nonzero_other += 1;
                }
            }
        }
        if (hit_count != 1 or nonzero_other != 0 or hit_lane != 7 or hit_idx != 3) return error.AmdWmmaOneHotFailed;
        std.debug.print("  [OK] amd_wmma_bf16     (16x16x16 RDNA4): all-ones=16.0 EXACT | one-hot A(3,5)*B(7,5)->C(lane={d},i={d})=6.0 in {d:.1} us\n", .{
            hit_lane, hit_idx, us_w,
        });
    }

    // 8. amd_moe_router (phase 0 + phase 1 top-8 softmax over 256 experts) vs CPU FP32 oracle!
    {
        const k_rt = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_moe_router");
        const S: usize = 2;
        const D: usize = 2048;
        const NE: usize = 256;
        const x16 = buf_x.sliceAs(u16).?;
        const w16 = buf_w.sliceAs(u16).?;
        const lg32 = buf_y.sliceAs(f32).?;
        const idx32 = buf_aux.sliceAs(u32).?;
        const wt32: [*]f32 = @ptrCast(@alignCast(buf_aux.host_ptr.? + 4096));
        for (0..S * D) |i| x16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 11) % 31)) - 15)) * 0.03);
        for (0..NE * D) |i| w16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + 5) % 37)) - 18)) * 0.02);
        asm volatile ("sfence" ::: .{ .memory = true });

        const r0 = kabi.Qwen4MoeRouterArgs{
            .x_addr = buf_x.gpu_va,
            .w_addr = buf_w.gpu_va,
            .idx_out_addr = buf_y.gpu_va,
            .w_out_addr = 0,
            .dim = D,
            .num_experts = NE,
            .top_k = 8,
            .phase = 0,
        };
        const us_r0 = try runSingleAmdKernel(&dev, k_rt, .{ NE / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&r0));
        const r1 = kabi.Qwen4MoeRouterArgs{
            .x_addr = buf_y.gpu_va,
            .w_addr = 0,
            .idx_out_addr = buf_aux.gpu_va,
            .w_out_addr = buf_aux.gpu_va + 4096,
            .dim = S,
            .num_experts = NE,
            .top_k = 8,
            .phase = 1,
        };
        const us_r1 = try runSingleAmdKernel(&dev, k_rt, .{ (S + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&r1));
        asm volatile ("lfence" ::: .{ .memory = true });

        // Verify token 0 logits & top-8 against CPU oracle + large-gap & NaN-row regression!
        var cpu_lg: [NE]f32 = undefined;
        var max_lg_err: f32 = 0.0;
        for (0..NE) |e| {
            var acc: f32 = 0.0;
            for (0..D) |d| acc += bf16ToF32(x16[d]) * bf16ToF32(w16[e * D + d]);
            cpu_lg[e] = acc;
            try updateMaxErr(&max_lg_err, lg32[e], acc);
        }
        var sum_w: f32 = 0.0;
        for (0..8) |k| {
            if (idx32[k] >= NE or !std.math.isFinite(wt32[k])) return error.AmdRouterMismatch;
            sum_w += wt32[k];
        }
        if (!(max_lg_err <= 1e-3) or !(@abs(sum_w - 1.0) <= 1e-4)) return error.AmdRouterMismatch;

        // Edge-case regression: row 0 has logit[255]=100.0 & others i*0.01 (must pick 255..248!),
        // row 1 has a NaN logit (must fall back cleanly to IDs 0..7 with 0.0 weights!).
        for (0..NE) |e| {
            lg32[e] = if (e == 255) 100.0 else @as(f32, @floatFromInt(e)) * 0.01;
            lg32[NE + e] = if (e == 17) std.math.nan(f32) else @as(f32, @floatFromInt(e)) * 0.01;
        }
        asm volatile ("sfence" ::: .{ .memory = true });
        _ = try runSingleAmdKernel(&dev, k_rt, .{ 1, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&r1));
        asm volatile ("lfence" ::: .{ .memory = true });
        for (0..8) |k| {
            if (idx32[k] != @as(u32, @intCast(255 - k))) return error.AmdRouterMismatch;
            if (idx32[8 + k] != @as(u32, @intCast(k)) or wt32[8 + k] != 0.0) return error.AmdRouterMismatch;
        }
        std.debug.print("  [OK] amd_moe_router    (S=2, 256x2048 + gap/NaN): logit_diff={d:.6}, sum_w={d:.5} in {d:.1}+{d:.1} us\n", .{ max_lg_err, sum_w, us_r0, us_r1 });
    }

    // 9. amd_attn_qk_rope_q8 + amd_attn_sdpa_q8 (unsplit phase 0 vs split-KV phase 1+2!)
    {
        const k_qkr = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_attn_qk_rope_q8");
        const k_sdpa = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_attn_sdpa_q8");
        const S: usize = 16;
        const max_ctx: u32 = 64;
        const qg16 = buf_x.sliceAs(u16).?; // S * 8192
        const kv_in16 = buf_sb.sliceAs(u16).?; // k: S*512 @0, v: S*512 @32768, qn: 256 @65536, kn: 256 @65792
        for (0..S * 8192) |i| qg16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 23)) - 11)) * 0.04);
        for (0..S * 512) |i| {
            kv_in16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 13) % 29)) - 14)) * 0.03);
            kv_in16[32768 + i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 19) % 31)) - 15)) * 0.03);
        }
        for (0..256) |d| {
            kv_in16[65536 + d] = f32ToBf16(1.0);
            kv_in16[65792 + d] = f32ToBf16(1.0);
        }
        asm volatile ("sfence" ::: .{ .memory = true });

        // KV cache in buf_w: k_cache @0 (2*64*256), v_cache @65536, k_sc @131072, v_sc @196608, q_out @262144
        const qkr = kabi.Qwen4AttnQkRopeQ8Args{
            .qg_in_addr = buf_x.gpu_va,
            .k_in_addr = buf_sb.gpu_va,
            .v_in_addr = buf_sb.gpu_va + 32768 * 2,
            .q_norm_addr = buf_sb.gpu_va + 65536 * 2,
            .k_norm_addr = buf_sb.gpu_va + 65792 * 2,
            .q_out_addr = buf_w.gpu_va + 262144,
            .k_cache_addr = buf_w.gpu_va,
            .v_cache_addr = buf_w.gpu_va + 65536,
            .k_scale_addr = buf_w.gpu_va + 131072,
            .v_scale_addr = buf_w.gpu_va + 196608,
            .pos0 = 0,
            .max_ctx = max_ctx,
            .rope_theta = 10_000_000.0,
            .eps = 1e-6,
        };
        const us_qkr = try runSingleAmdKernel(&dev, k_qkr, .{ 20, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&qkr));

        // Unsplit SDPA (phase 0) -> buf_y @0
        const sd0 = kabi.Qwen4AttnSdpaQ8Args{
            .q_addr = buf_w.gpu_va + 262144,
            .qg_addr = buf_x.gpu_va,
            .k_cache_addr = buf_w.gpu_va,
            .v_cache_addr = buf_w.gpu_va + 65536,
            .k_scale_addr = buf_w.gpu_va + 131072,
            .v_scale_addr = buf_w.gpu_va + 196608,
            .out_addr = buf_y.gpu_va,
            .split_addr = buf_aux.gpu_va,
            .pos0 = 0,
            .max_ctx = max_ctx,
            .scale = 1.0 / 16.0,
            .num_splits = 1,
            .phase = 0,
        };
        const us_s0 = try runSingleAmdKernel(&dev, k_sdpa, .{ 16, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&sd0));

        // Split-KV SDPA (num_splits=4, phase 1 + phase 2) -> buf_y @1048576
        var sd1 = sd0;
        sd1.out_addr = buf_y.gpu_va + 1048576;
        sd1.num_splits = 4;
        sd1.phase = 1;
        _ = try runSingleAmdKernel(&dev, k_sdpa, .{ 2, S, 4 }, .{ 256, 1, 1 }, std.mem.asBytes(&sd1));
        sd1.phase = 2;
        const us_s2 = try runSingleAmdKernel(&dev, k_sdpa, .{ 16, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&sd1));
        asm volatile ("lfence" ::: .{ .memory = true });

        const o_unsplit = buf_y.sliceAs(u16).?;
        const o_split: [*]const u16 = @ptrCast(@alignCast(buf_y.host_ptr.? + 1048576));
        var max_sdpa_diff: f32 = 0.0;
        var first_bad: usize = 0;
        for (0..S * 4096) |i| {
            const u = bf16ToF32(o_unsplit[i]);
            const sp_v = bf16ToF32(o_split[i]);
            const d = @abs(u - sp_v);
            if (d > max_sdpa_diff or std.math.isNan(d)) {
                max_sdpa_diff = d;
                first_bad = i;
            }
        }
        if (max_sdpa_diff > 0.01 or std.math.isNan(max_sdpa_diff)) {
            const ks_p: [*]const f32 = @ptrCast(@alignCast(buf_w.host_ptr.? + 131072));
            const vs_p: [*]const f32 = @ptrCast(@alignCast(buf_w.host_ptr.? + 196608));
            const qo_p: [*]const u16 = @ptrCast(@alignCast(buf_w.host_ptr.? + 262144));
            std.debug.print("  [SDPA diag] idx={d} (s={d}, hq={d}, d={d}): unsplit={d:.5} split={d:.5} | ks0={d:.4} ks1={d:.4} vs0={d:.4} q0={d:.4} q1={d:.4}\n", .{
                first_bad,
                first_bad / 4096,
                (first_bad % 4096) / 256,
                first_bad % 256,
                bf16ToF32(o_unsplit[first_bad]),
                bf16ToF32(o_split[first_bad]),
                ks_p[0],
                ks_p[1],
                vs_p[0],
                bf16ToF32(qo_p[0]),
                bf16ToF32(qo_p[4096 + 14 * 256]),
            });
            return error.AmdSdpaSplitMismatch;
        }
        std.debug.print("  [OK] amd_attn_q8       (RoPE+SDPA S=16): unsplit vs 4-split max_diff={d:.5} in {d:.1}+{d:.1}/{d:.1} us\n", .{
            max_sdpa_diff, us_qkr, us_s0, us_s2,
        });
    }

    // 10. amd_argmax_fast + amd_cand_compact over full 248,320 Qwen4 vocab!
    {
        const k_am = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_argmax_fast");
        const k_cc = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_cand_compact");
        const V: u32 = 248320;
        const lb16 = buf_w.sliceAs(u16).?;
        for (0..V) |i| lb16[i] = f32ToBf16(-5.0 + @as(f32, @floatFromInt(i % 100)) * 0.05);
        // Plant exact winner + 3 runners-up within delta=2.0!
        lb16[123456] = f32ToBf16(12.5);
        lb16[77] = f32ToBf16(11.5);
        lb16[248319] = f32ToBf16(11.0);
        asm volatile ("sfence" ::: .{ .memory = true });

        var am = kabi.Qwen4ArgmaxFastArgs{
            .logits_bf16 = buf_w.gpu_va,
            .part_val_addr = buf_aux.gpu_va,
            .part_idx_addr = buf_aux.gpu_va + 4096,
            .out_tok_addr = buf_y.gpu_va,
            .out_val_addr = buf_y.gpu_va + 256,
            .cand_cnt_addr = buf_y.gpu_va + 512,
            .vocab_size = V,
            .phase = 0,
        };
        const us_a0 = try runSingleAmdKernel(&dev, k_am, .{ 64, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am));
        am.phase = 1;
        const us_a1 = try runSingleAmdKernel(&dev, k_am, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am));

        const cc = kabi.Qwen4CandCompactArgs{
            .logits_bf16 = buf_w.gpu_va,
            .out_val_addr = buf_y.gpu_va + 256,
            .cand_cnt_addr = buf_y.gpu_va + 512,
            .cand_ids_addr = buf_y.gpu_va + 4096,
            .cand_vals_addr = buf_y.gpu_va + 8192,
            .vocab_size = V,
            .max_cands = 512,
            .delta = 2.0,
        };
        const us_cc = try runSingleAmdKernel(&dev, k_cc, .{ 64, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cc));
        asm volatile ("lfence" ::: .{ .memory = true });

        const out_tok: *const u32 = @ptrCast(@alignCast(buf_y.host_ptr.?));
        const out_val: *const f32 = @ptrCast(@alignCast(buf_y.host_ptr.? + 256));
        const cand_cnt: *const u32 = @ptrCast(@alignCast(buf_y.host_ptr.? + 512));
        if (out_tok.* != 123456 or out_val.* != 12.5 or cand_cnt.* != 3) return error.AmdArgmaxMismatch;
        std.debug.print("  [OK] amd_argmax+compact(V=248320): tok={d} val={d:.1} cands={d}/3 EXACT in {d:.1}+{d:.1}+{d:.1} us\n", .{
            out_tok.*, out_val.*, cand_cnt.*, us_a0, us_a1, us_cc,
        });
    }

    // 11. AmdReplayGraph 1-doorbell multi-stage pipeline (rmsnorm -> qmm_affine8 -> argmax_p0 -> argmax_p1)!
    {
        const gpa = std.heap.page_allocator;
        const k_am = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_argmax_fast");
        const D: u32 = 2048;
        const M: u32 = 2048;
        const gpr: u32 = D / 64;
        const x16 = buf_x.sliceAs(u16).?;
        const sb16 = buf_sb.sliceAs(u16).?;
        const w8 = buf_w.slice().?;
        for (0..D) |i| {
            x16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 11) % 31)) - 15)) * 0.05);
            sb16[i] = f32ToBf16(1.0);
        }
        const sc_off: usize = 4096;
        const bi_off: usize = sc_off + M * gpr;
        for (0..M) |m| {
            for (0..D) |k| w8[m * D + k] = @truncate((m * 13 + k * 5) & 0xff);
            for (0..gpr) |g| {
                sb16[sc_off + m * gpr + g] = f32ToBf16(0.002);
                sb16[bi_off + m * gpr + g] = f32ToBf16(-0.2);
            }
        }
        asm volatile ("sfence" ::: .{ .memory = true });

        var g = amd_replay.AmdReplayGraph.init(gpa);
        errdefer {
            dev.destroyQueueChecked() catch {};
            g.deinit(&dev);
        }
        const rms_a = kabi.RmsNormArgs{
            .x_addr = buf_x.gpu_va,
            .w_addr = buf_sb.gpu_va,
            .out_addr = buf_x.gpu_va + 65536,
            .dim = D,
            .eps = 1e-6,
            .flags = 0,
        };
        try g.addDispatch(k_rms, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&rms_a));
        g.addBarrier();
        const q8_a = kabi.Qwen4QmmAffine8Args{
            .x_addr = buf_x.gpu_va + 65536,
            .w_addr = buf_w.gpu_va,
            .s_addr = buf_sb.gpu_va + sc_off * 2,
            .b_addr = buf_sb.gpu_va + bi_off * 2,
            .y_addr = buf_y.gpu_va,
            .M = M,
            .K = D,
            .group_size = 64,
            .S = 1,
            .out_mode = 0,
        };
        try g.addDispatch(k_q8, .{ M / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&q8_a));
        g.addBarrier();
        var am0 = kabi.Qwen4ArgmaxFastArgs{
            .logits_bf16 = buf_y.gpu_va,
            .part_val_addr = buf_aux.gpu_va,
            .part_idx_addr = buf_aux.gpu_va + 4096,
            .out_tok_addr = buf_aux.gpu_va + 8192,
            .out_val_addr = buf_aux.gpu_va + 8448,
            .cand_cnt_addr = 0,
            .vocab_size = M,
            .phase = 0,
        };
        try g.addDispatch(k_am, .{ 64, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am0));
        g.addBarrier();
        am0.phase = 1;
        try g.addDispatch(k_am, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am0));
        try g.compile(&dev);

        // Warmup + timed 1-doorbell replay (10 iterations!)
        try g.submitAndWait(&dev.queue, 0, 5_000_000_000);
        var best_us: f64 = 1e18;
        for (0..10) |_| {
            const t0 = nowNs();
            try g.submitAndWait(&dev.queue, 0, 5_000_000_000);
            const us = @as(f64, @floatFromInt(nowNs() - t0)) / 1e3;
            if (us < best_us) best_us = us;
        }
        asm volatile ("lfence" ::: .{ .memory = true });

        // Verify argmax winner matches actual max in buf_y!
        const y16 = buf_y.sliceAs(u16).?;
        var ref_best: f32 = -1e30;
        var ref_idx: u32 = 0;
        for (0..M) |m| {
            const v = bf16ToF32(y16[m]);
            if (v > ref_best) {
                ref_best = v;
                ref_idx = @intCast(m);
            }
        }
        const got_tok: *const u32 = @ptrCast(@alignCast(buf_aux.host_ptr.? + 8192));
        const got_val: *const f32 = @ptrCast(@alignCast(buf_aux.host_ptr.? + 8448));
        if (got_tok.* != ref_idx or got_val.* != ref_best) return error.AmdReplayMismatch;
        try g.deinitChecked(&dev);
        std.debug.print("  [OK] AmdReplayGraph    (4-stage 1-doorbell): tok={d} val={d:.4} EXACT | best={d:.1} us\n", .{
            got_tok.*, got_val.*, best_us,
        });
    }

    try dev.destroyQueueChecked();
    try dev.freeMemChecked(&buf_aux);
    try dev.freeMemChecked(&buf_y);
    try dev.freeMemChecked(&buf_sb);
    try dev.freeMemChecked(&buf_w2);
    try dev.freeMemChecked(&buf_w);
    try dev.freeMemChecked(&buf_x);
    try dev.unloadHsacoChecked(&mod);
    const avail_after = try dev.queryAvailableVram();
    try dev.deinitChecked();

    std.debug.print("  [OK] checked cleanup: active_allocs=0, VRAM available before={d} MiB -> after={d} MiB\n", .{
        avail_before / (1024 * 1024),
        avail_after / (1024 * 1024),
    });
    std.debug.print("PASS: AMD-2 bare-metal gfx1200 Qwen4 inference kernels + RDNA4 WMMA verified!\n", .{});
}

test "parse embedded gfx1200 HSACO descriptors offline and enforce ISA/stack guards" {
    const img = try amd_hsaco.inspectImage(TEST_HSACO_GFX1200);
    try std.testing.expect(img.load_span >= 4096);
    const buf = try std.testing.allocator.alloc(u8, @intCast(img.load_span));
    defer std.testing.allocator.free(buf);
    try amd_hsaco.loadSegments(TEST_HSACO_GFX1200, img, buf, 0x1_0000_0000);

    const k_nop = try amd_hsaco.findKernel(TEST_HSACO_GFX1200, img, buf, "nano_nop");
    try std.testing.expectEqual(@as(u32, 0), k_nop.desc.private_segment_fixed_size);
    try std.testing.expectEqual(@as(u32, 8), k_nop.desc.kernarg_size);

    const k_add = try amd_hsaco.findKernel(TEST_HSACO_GFX1200, img, buf, "nano_vec_add");
    try std.testing.expectEqual(@as(u32, 0), k_add.desc.private_segment_fixed_size);
    try std.testing.expectEqual(@as(u32, @sizeOf(VecAddArgs)), k_add.desc.kernarg_size);

    const k_inc = try amd_hsaco.findKernel(TEST_HSACO_GFX1200, img, buf, "nano_chain_inc");
    try std.testing.expectEqual(@as(u32, @sizeOf(ChainStepArgs)), k_inc.desc.kernarg_size);

    const k_bw = try amd_hsaco.findKernel(TEST_HSACO_GFX1200, img, buf, "nano_membw_copy");
    try std.testing.expectEqual(@as(u32, @sizeOf(MembwCopyArgs)), k_bw.desc.kernarg_size);

    // Mutate ELF e_flags to gfx1201 (0x4e) and confirm inspectImage rejects it!
    const bad_elf = try std.testing.allocator.dupe(u8, TEST_HSACO_GFX1200);
    defer std.testing.allocator.free(bad_elf);
    bad_elf[48] = 0x4e; // e_flags low byte
    try std.testing.expectError(amd_hsaco.HsacoError.UnsupportedTargetIsa, amd_hsaco.inspectImage(bad_elf));

    // Confirm usesDynamicStack() tests bit 11 (NOT bit 5)!
    var kd = k_nop.desc;
    kd.kernel_code_properties = (1 << 10) | (1 << 5);
    try std.testing.expect(!kd.usesDynamicStack());
    kd.kernel_code_properties = (1 << 10) | (1 << 11);
    try std.testing.expect(kd.usesDynamicStack());
    // Confirm unaligned kernel entry (not 256-byte aligned) is rejected!
    const bad_img = try std.testing.allocator.dupe(u8, buf);
    defer std.testing.allocator.free(bad_img);
    // Mutate kernel_code_entry_byte_offset (byte +16 of .kd) by +4 -> misaligned!
    bad_img[@intCast(k_nop.kd_rel_offset + 16)] +%= 4;
    try std.testing.expectError(amd_hsaco.HsacoError.InvalidKernelEntry, amd_hsaco.findKernel(TEST_HSACO_GFX1200, img, bad_img, "nano_nop"));
}

pub fn cmdAmdQwen4LayerTest(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    if (args.len < 1) {
        std.debug.print("Usage: tako amd-qwen4-layer-test <model_dir> [--gpu <idx|pci>] [--vram-mb N]\n", .{});
        return error.InvalidArguments;
    }
    const model_dir: []const u8 = args[0];
    var gpu_sel: ?[]const u8 = null;
    var vram_mb: u64 = 128;
    var cache_path: ?[]const u8 = null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--gpu")) {
            if (i + 1 >= args.len) return error.InvalidArguments;
            i += 1;
            gpu_sel = args[i];
        } else if (std.mem.eql(u8, args[i], "--vram-mb")) {
            if (i + 1 >= args.len) return error.InvalidArguments;
            i += 1;
            vram_mb = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--cache")) {
            if (i + 1 >= args.len) return error.InvalidArguments;
            i += 1;
            cache_path = args[i];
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
    var max_det_diff: f32 = 0.0;
    for (test_toks, 0..) |tok, idx| {
        const r = try model.stepOne(tok);
        if (r.next_tok != out_toks_1[idx]) return error.AmdQwen4DeterminismMismatch;
        const d = @abs(r.max_logit - out_vals_1[idx]);
        if (!(d <= 1e-6)) return error.AmdQwen4DeterminismMismatch;
        if (d > max_det_diff) max_det_diff = d;
    }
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
        asm volatile ("sfence" ::: .{ .memory = true });
        try model.resetCache();
        var perturbed_diff = false;
        for (test_toks, 0..) |tok, idx| {
            const r = try model.stepOne(tok);
            if (r.next_tok != out_toks_1[idx] or @abs(r.max_logit - out_vals_1[idx]) > 1e-4) {
                perturbed_diff = true;
            }
        }
        @memcpy(rb_hp[dw_off .. dw_off + saved_dw.len], &saved_dw);
        asm volatile ("sfence" ::: .{ .memory = true });
        if (!perturbed_diff) return error.AmdTierSwitchNotFalsifiable;
        std.debug.print("  [OK] tier falsifiability proof: perturbing relocated BO changed outputs as expected\n", .{});
    }

    try model.resetCache();
    var max_tier_diff: f32 = 0.0;
    for (test_toks, 0..) |tok, idx| {
        const r = try model.stepOne(tok);
        if (r.next_tok != out_toks_1[idx]) return error.AmdQwen4TierParityMismatch;
        const d = @abs(r.max_logit - out_vals_1[idx]);
        if (!(d <= 1e-6)) return error.AmdQwen4TierParityMismatch;
        if (d > max_tier_diff) max_tier_diff = d;
    }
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
    for (test_toks, 0..) |tok, idx| {
        const r = try model.stepOne(tok);
        if (r.next_tok != out_toks_1[idx] or !(@abs(r.max_logit - out_vals_1[idx]) <= 1e-6)) {
            return error.AmdQwen4TierParityMismatch;
        }
    }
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
    for (test_toks[4..8], 4..) |tok, idx| {
        const r = try model.stepOne(tok);
        if (r.next_tok != out_toks_1[idx] or r.max_logit != out_vals_1[idx]) return error.AmdSnapshotParityMismatch;
    }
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
    for (test_toks, 0..) |tok, idx| {
        const r = try model.stepOne(tok);
        if (r.next_tok != out_toks_1[idx] or r.max_logit != out_vals_1[idx]) return error.AmdScrubParityMismatch;
    }
    std.debug.print("  [OK] scrubSessionMemoryChecked + stale-snapshot guard: 8/8 exact\n", .{});

    // Candidate compaction fast path vs full-vocab BF16 fallback: exact identical FilteredDist!
    const scfg = sampler.SampleConfig{ .temperature = 0.6, .top_k = 20, .top_p = 0.95 };
    model.setCandDelta(10.0);
    try model.resetCache();
    _ = try model.prefill(&test_toks);
    const dist_fast = try model.buildDistForSlot(0, scfg, null);
    model.setCandDelta(0.0);
    const dist_full = try model.buildDistForSlot(0, scfg, null);
    if (dist_fast.len != dist_full.len or dist_fast.len == 0) return error.AmdCandDistMismatch;
    for (0..dist_fast.len) |ci| {
        if (dist_fast.cands[ci].id != dist_full.cands[ci].id or @abs(dist_fast.cands[ci].val - dist_full.cands[ci].val) > 1e-6) {
            return error.AmdCandDistMismatch;
        }
    }
    std.debug.print("  [OK] cand_compact fast path vs full-vocab fallback: {d}/{d} exact distribution\n", .{ dist_fast.len, dist_full.len });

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
    var mtp_gen: [N_MTP_GEN]u32 = undefined;
    try model.resetCache();
    const m_pre = try model.prefillForMtp(&test_toks);
    if (m_pre.next_tok != plain_gen[0]) return error.AmdMtpPrefillMismatch;
    mtp_gen[0] = m_pre.next_tok;
    var m_anchor = m_pre.next_tok;
    var m_draft = try model.mtpDraftInitial(m_anchor);
    var m_cnt: usize = 1;
    var m_accepts: usize = 0;
    var m_rejects: usize = 0;
    var m_rounds: usize = 0;
    while (m_cnt < N_MTP_GEN) {
        const pos0 = model.pos;
        const vr = try model.stepVerifyAndDraft(m_anchor, m_draft);
        m_rounds += 1;
        if (vr.tok0 == m_draft) {
            model.commitFastAccept(pos0);
            m_accepts += 1;
            mtp_gen[m_cnt] = m_draft;
            m_cnt += 1;
            if (m_cnt < N_MTP_GEN) {
                mtp_gen[m_cnt] = vr.tok1;
                m_cnt += 1;
            }
            m_anchor = vr.tok1;
            m_draft = vr.spec_next_draft;
        } else {
            m_rejects += 1;
            const bonus = vr.tok0;
            mtp_gen[m_cnt] = bonus;
            m_cnt += 1;
            m_draft = try model.mtpRollbackAndDraft(pos0, bonus, m_cnt < N_MTP_GEN);
            m_anchor = bonus;
        }
    }
    for (0..N_MTP_GEN) |gi| {
        if (mtp_gen[gi] != plain_gen[gi]) {
            std.debug.print("  [FAIL] AMD MTP mismatch at token {d}: mtp={d} vs plain={d}\n", .{ gi, mtp_gen[gi], plain_gen[gi] });
            return error.AmdMtpParityMismatch;
        }
    }
    std.debug.print("  [OK] AMD 1-submit fused MTP vs S=1 plain: {d}/{d} exact parity ({d} rounds, {d} accept, {d} rollback)\n", .{
        N_MTP_GEN,
        N_MTP_GEN,
        m_rounds,
        m_accepts,
        m_rejects,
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
    const dist_s1_fast = try model.buildDistForSlot(1, scfg, null);
    model.setCandDelta(0.0);
    const dist_s1_full = try model.buildDistForSlot(1, scfg, null);
    if (dist_s1_fast.len != dist_s1_full.len or dist_s1_fast.len == 0) return error.AmdMtpSlot1DistMismatch;
    for (0..dist_s1_fast.len) |ci| {
        if (dist_s1_fast.cands[ci].id != dist_s1_full.cands[ci].id or @abs(dist_s1_fast.cands[ci].val - dist_s1_full.cands[ci].val) > 1e-6) {
            return error.AmdMtpSlot1DistMismatch;
        }
    }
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
        dist_s1_fast.len,
        dist_s1_full.len,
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
        std.debug.print("Usage: tako amd-qwen4-gen <model_dir> [--gpu <idx|pci>] [--prompt <text>] [--max-tokens N] [--max-ctx N] [--vram-mb N] [--mtp|--no-mtp] [--no-think]\n", .{});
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

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--gpu")) {
            if (i + 1 >= args.len) return error.InvalidArguments;
            i += 1;
            gpu_sel = args[i];
        } else if (std.mem.eql(u8, args[i], "--prompt")) {
            if (i + 1 >= args.len) return error.InvalidArguments;
            i += 1;
            prompt_text = args[i];
        } else if (std.mem.eql(u8, args[i], "--max-tokens")) {
            if (i + 1 >= args.len) return error.InvalidArguments;
            i += 1;
            max_tokens = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--max-ctx")) {
            if (i + 1 >= args.len) return error.InvalidArguments;
            i += 1;
            max_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--vram-mb")) {
            if (i + 1 >= args.len) return error.InvalidArguments;
            i += 1;
            vram_mb = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--mtp")) {
            use_mtp = true;
        } else if (std.mem.eql(u8, args[i], "--no-mtp")) {
            use_mtp = false;
        } else if (std.mem.eql(u8, args[i], "--no-think")) {
            no_think = true;
        } else if (std.mem.eql(u8, args[i], "--think")) {
            no_think = false;
        } else {
            return error.InvalidArguments;
        }
    }

    var tk = try tokenizer.Tokenizer.initFromDir(allocator, model_dir);
    defer tk.deinit();

    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(allocator);
    try json_buf.appendSlice(allocator, "[{\"role\":\"user\",\"content\":");
    try chat_template.appendJsonString(&json_buf, allocator, prompt_text);
    try json_buf.appendSlice(allocator, "}]");
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_buf.items, .{});
    defer parsed.deinit();
    const rendered = try chat_template.renderChatPrompt(allocator, &tk, parsed.value, null, !no_think, if (no_think) "none" else null, false, true);
    defer allocator.free(rendered.ids);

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

    const t_pre0 = nowNs();
    const first = if (use_mtp and model.mtp != null) try model.prefillForMtp(rendered.ids) else try model.prefill(rendered.ids);
    const pre_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;

    var gen_toks: std.ArrayListUnmanaged(u32) = .empty;
    defer gen_toks.deinit(allocator);
    try gen_toks.append(allocator, first.next_tok);

    var cur_tok = first.next_tok;
    const t_dec0 = nowNs();
    var dec_cnt: usize = 0;
    var mtp_accepts: usize = 0;
    var mtp_rounds: usize = 0;
    var init_draft_ns: u64 = 0;
    var verify_first_ns: u64 = 0;
    var verify_warm_ns: u64 = 0;
    var verify_warm_cnt: usize = 0;
    var rollback_ns: u64 = 0;
    var rollback_cnt: usize = 0;
    if (use_mtp and model.mtp != null) {
        if (cur_tok != qwen4_amd.EOS_TOKEN_ID and cur_tok != tokenizer.TOK_IM_END and max_tokens > 1) {
            const td0 = nowNs();
            var cur_draft = try model.mtpDraftInitial(cur_tok);
            init_draft_ns = nowNs() - td0;
            while (gen_toks.items.len < max_tokens) {
                if (cur_tok == qwen4_amd.EOS_TOKEN_ID or cur_tok == tokenizer.TOK_IM_END) break;
                if (model.pos + 2 > model.max_ctx or model.mtp_pos + 2 > model.max_ctx) {
                    if (model.pos >= model.max_ctx) break;
                    const r = try model.stepOne(cur_tok);
                    cur_tok = r.next_tok;
                    try gen_toks.append(allocator, cur_tok);
                    dec_cnt += 1;
                    break;
                }
                const pos0 = model.pos;
                const tv0 = nowNs();
                const vr = try model.stepVerifyAndDraft(cur_tok, cur_draft);
                const tv_dt = nowNs() - tv0;
                if (mtp_rounds == 0) {
                    verify_first_ns = tv_dt;
                } else {
                    verify_warm_ns += tv_dt;
                    verify_warm_cnt += 1;
                }
                mtp_rounds += 1;
                if (vr.tok0 == cur_draft) {
                    model.commitFastAccept(pos0);
                    mtp_accepts += 1;
                    try gen_toks.append(allocator, cur_draft);
                    dec_cnt += 1;
                    if (cur_draft == qwen4_amd.EOS_TOKEN_ID or cur_draft == tokenizer.TOK_IM_END) break;
                    if (gen_toks.items.len < max_tokens) {
                        try gen_toks.append(allocator, vr.tok1);
                        dec_cnt += 1;
                    }
                    cur_tok = vr.tok1;
                    cur_draft = vr.spec_next_draft;
                } else {
                    const bonus = vr.tok0;
                    try gen_toks.append(allocator, bonus);
                    dec_cnt += 1;
                    const want_more = gen_toks.items.len < max_tokens and bonus != qwen4_amd.EOS_TOKEN_ID and bonus != tokenizer.TOK_IM_END;
                    const tr0 = nowNs();
                    cur_draft = try model.mtpRollbackAndDraft(pos0, bonus, want_more);
                    rollback_ns += nowNs() - tr0;
                    rollback_cnt += 1;
                    cur_tok = bonus;
                }
            }
        }
    } else {
        var step: u32 = 1;
        while (step < max_tokens) : (step += 1) {
            if (cur_tok == qwen4_amd.EOS_TOKEN_ID or cur_tok == tokenizer.TOK_IM_END) break;
            const r = try model.stepOne(cur_tok);
            cur_tok = r.next_tok;
            try gen_toks.append(allocator, cur_tok);
            dec_cnt += 1;
        }
    }
    const dec_ms = @as(f64, @floatFromInt(nowNs() - t_dec0)) / 1e6;

    var dec: tokenizer.StreamDecoder = .{};
    var out_txt: std.ArrayList(u8) = .empty;
    defer out_txt.deinit(allocator);
    for (gen_toks.items) |t| {
        if (t == qwen4_amd.EOS_TOKEN_ID or t == tokenizer.TOK_IM_END) break;
        dec.pushBytes(tk.tokenBytes(t), &out_txt, allocator) catch continue;
    }
    std.debug.print("  output: {s}\n", .{out_txt.items});
    std.debug.print("  prefill: {d} tok in {d:.1} ms ({d:.1} tok/s) | decode: {d} tok in {d:.1} ms ({d:.2} tok/s) | mtp_accept={d}/{d}\n", .{
        rendered.ids.len,
        pre_ms,
        @as(f64, @floatFromInt(rendered.ids.len)) * 1000.0 / @max(pre_ms, 0.001),
        dec_cnt,
        dec_ms,
        if (dec_cnt > 0) @as(f64, @floatFromInt(dec_cnt)) * 1000.0 / @max(dec_ms, 0.001) else 0.0,
        mtp_accepts,
        mtp_rounds,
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
    if (use_mtp and mtp_rounds > 0) {
        std.debug.print("  mtp breakdown: init_draft={d:.1}ms | verify_first={d:.1}ms | verify_warm={d:.1}ms/rd ({d} rds) | rollback={d:.1}ms/rb ({d} rbs)\n", .{
            @as(f64, @floatFromInt(init_draft_ns)) / 1e6,
            @as(f64, @floatFromInt(verify_first_ns)) / 1e6,
            if (verify_warm_cnt > 0) @as(f64, @floatFromInt(verify_warm_ns)) / (@as(f64, @floatFromInt(verify_warm_cnt)) * 1e6) else 0.0,
            verify_warm_cnt,
            if (rollback_cnt > 0) @as(f64, @floatFromInt(rollback_ns)) / (@as(f64, @floatFromInt(rollback_cnt)) * 1e6) else 0.0,
            rollback_cnt,
        });
    }

    try model.deinitChecked();
    model_cleaned = true;
    try dev.deinitChecked();
}

test "parse embedded qwen4_gfx1200.hsaco and verify all 24 inference kernel ABIs + zero stack" {
    const img = try amd_hsaco.inspectImage(QWEN4_HSACO_GFX1200);
    const buf = try std.testing.allocator.alloc(u8, @intCast(img.load_span));
    defer std.testing.allocator.free(buf);
    try amd_hsaco.loadSegments(QWEN4_HSACO_GFX1200, img, buf, 0x2_0000_0000);

    const expected = [_]struct { name: []const u8, sz: u32 }{
        .{ .name = "amd_rmsnorm", .sz = @sizeOf(kabi.RmsNormArgs) },
        .{ .name = "amd_embed_affine8", .sz = @sizeOf(kabi.Qwen4EmbedAffine8Args) },
        .{ .name = "amd_qmm_affine8", .sz = @sizeOf(kabi.Qwen4QmmAffine8Args) },
        .{ .name = "amd_qmm_affine8_wmma", .sz = @sizeOf(kabi.Qwen4QmmAffine8Args) },
        .{ .name = "amd_qmm_affine6", .sz = @sizeOf(kabi.Qwen4QmmAffine6Args) },
        .{ .name = "amd_moe_gate_up", .sz = @sizeOf(kabi.Qwen4MoeGateUpArgs) },
        .{ .name = "amd_moe_down_fused", .sz = @sizeOf(kabi.Qwen4MoeDownFusedArgs) },
        .{ .name = "amd_gdn_delta", .sz = @sizeOf(kabi.Qwen4GdnDeltaArgs) },
        .{ .name = "amd_wmma_bf16_probe", .sz = @sizeOf(WmmaProbeArgs) },
        .{ .name = "amd_hc_fuse", .sz = @sizeOf(kabi.Qwen4HcFuseArgs) },
        .{ .name = "amd_ple_gate", .sz = @sizeOf(kabi.Qwen4PlePostArgs) },
        .{ .name = "amd_ple_conv", .sz = @sizeOf(kabi.Qwen4PlePostArgs) },
        .{ .name = "amd_gdn_conv", .sz = @sizeOf(kabi.Qwen4GdnConvArgs) },
        .{ .name = "amd_rmsnorm_gated", .sz = @sizeOf(kabi.Qwen4RmsNormGatedArgs) },
        .{ .name = "amd_attn_qk_rope_q8", .sz = @sizeOf(kabi.Qwen4AttnQkRopeQ8Args) },
        .{ .name = "amd_attn_sdpa_q8", .sz = @sizeOf(kabi.Qwen4AttnSdpaQ8Args) },
        .{ .name = "amd_moe_router", .sz = @sizeOf(kabi.Qwen4MoeRouterArgs) },
        .{ .name = "amd_sh_gate_up", .sz = @sizeOf(kabi.Qwen4ShGateUpArgs) },
        .{ .name = "amd_sh_gate_up_wmma", .sz = @sizeOf(kabi.AmdShGateUpWmmaArgs) },
        .{ .name = "amd_argmax_fast", .sz = @sizeOf(kabi.Qwen4ArgmaxFastArgs) },
        .{ .name = "amd_cand_compact", .sz = @sizeOf(kabi.Qwen4CandCompactArgs) },
        .{ .name = "amd_mtp_prep", .sz = @sizeOf(kabi.Qwen4MtpPrepArgs) },
        .{ .name = "amd_moe_gate_up_tier", .sz = @sizeOf(kabi.AmdMoeGateUpTierArgs) },
        .{ .name = "amd_moe_down_fused_tier", .sz = @sizeOf(kabi.AmdMoeDownFusedTierArgs) },
    };
    for (expected) |e| {
        const k = try amd_hsaco.findKernel(QWEN4_HSACO_GFX1200, img, buf, e.name);
        try std.testing.expectEqual(@as(u32, 0), k.desc.private_segment_fixed_size);
        try std.testing.expect(!k.desc.usesDynamicStack());
        try std.testing.expect(k.desc.isWave32());
        try std.testing.expectEqual(e.sz, k.desc.kernarg_size);
    }
}

test {
    _ = amd_abi;
    _ = amd_topo;
    _ = amd_hsaco;
    _ = amd_kfd;
    _ = amd_replay;
    _ = qwen4_amd;
}
