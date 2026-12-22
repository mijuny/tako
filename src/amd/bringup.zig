//! Bare-Metal AMD `/dev/kfd` (`gfx1200` RDNA 4) hardware probe, launch, chain & membw CLI.
//! Zero ROCm, zero libhsa-runtime64.so, zero libvulkan.so, zero libc.

const std = @import("std");
const amd_abi = @import("../hal/amd/kfd_abi.zig");
const amd_topo = @import("../hal/amd/topology.zig");
const amd_hsaco = @import("../hal/amd/hsaco.zig");
const amd_kfd = @import("../hal/amd/kfd.zig");
const capabilities = @import("../hal/capabilities.zig");
const cli_args = @import("../cli_args.zig");

const TEST_HSACO_GFX1200 = @embedFile("../kernels/amd/hsaco/test_gfx1200.hsaco");
const nowNs = cli_args.nowNs;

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

fn dispatchNopChain(
    dev: *amd_kfd.KfdDevice,
    k_nop: amd_kfd.AmdKernel,
    ka_va: u64,
    n_stages: usize,
) !struct { enq_us: f64, gpu_us: f64 } {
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
    return .{
        .enq_us = @as(f64, @floatFromInt(t_db - t_enq0)) / 1e3,
        .gpu_us = @as(f64, @floatFromInt(t_done - t_db)) / 1e3,
    };
}

fn dispatchCopyTimedMs(
    dev: *amd_kfd.KfdDevice,
    k_copy: amd_kfd.AmdKernel,
    groups: u32,
    block: u16,
    ka_va: u64,
    acq_scope: u8,
) !f64 {
    try dev.queue.reserveBatch(1, 0, 0);
    const sig = try dev.queue.prepareSignal(0, 1);
    const pkt = try dev.queue.enqueueKernel(k_copy, .{ groups, 1, 1 }, .{ block, 1, 1 }, ka_va, true, acq_scope, amd_abi.HSA_FENCE_SCOPE_SYSTEM, sig);
    const t0 = nowNs();
    try dev.queue.ringDoorbell(pkt);
    try dev.queue.waitSignalZero(0, 2_000_000_000);
    return @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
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
    capabilities.cpuStoreFence();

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

    capabilities.cpuLoadFence();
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
    capabilities.cpuStoreFence();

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

    capabilities.cpuLoadFence();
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

        // Warmup + timed passes
        for (0..5) |_| _ = try dispatchNopChain(&dev, k_nop, ka_va, n_stages);
        for (0..iters) |it| {
            const t = try dispatchNopChain(&dev, k_nop, ka_va, n_stages);
            enq_times[it] = t.enq_us;
            gpu_times[it] = t.gpu_us;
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
    capabilities.cpuStoreFence();

    const groups: u32 = 1024;
    const block: u16 = 256;
    const args = MembwCopyArgs{
        .src_addr = src.gpu_va,
        .dst_addr = dst.gpu_va,
        .n_vec4 = n_vec4,
        .stride = groups * @as(u32, block),
    };
    const ka_va = try dev.queue.stageKernargsFor(k_copy, std.mem.asBytes(&args));

    // Warmup + timed passes + full-buffer verification
    for (0..5) |w| {
        const acq: u8 = if (w == 0) amd_abi.HSA_FENCE_SCOPE_SYSTEM else amd_abi.HSA_FENCE_SCOPE_AGENT;
        _ = try dispatchCopyTimedMs(&dev, k_copy, groups, block, ka_va, acq);
    }

    const iters: usize = 25;
    var times: [iters]f64 = undefined;
    for (0..iters) |it| {
        times[it] = try dispatchCopyTimedMs(&dev, k_copy, groups, block, ka_va, amd_abi.HSA_FENCE_SCOPE_AGENT);
    }
    std.mem.sort(f64, &times, {}, std.sort.asc(f64));
    const p50_ms = times[iters / 2];
    const p95_ms = times[(iters * 95) / 100];
    const gb_s = (@as(f64, @floatFromInt(bytes * 2)) / 1e9) / (p50_ms / 1e3);

    // Full changed-pattern checksum AFTER timing!
    src_u32[0] ^= 0x1234_5678;
    src_u32[src_u32.len - 1] ^= 0x8765_4321;
    capabilities.cpuStoreFence();
    _ = try dispatchCopyTimedMs(&dev, k_copy, groups, block, ka_va, amd_abi.HSA_FENCE_SCOPE_SYSTEM);
    capabilities.cpuLoadFence();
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
        gtt_times[it] = try dispatchCopyTimedMs(&dev, k_copy, groups, block, gtt_ka_va, amd_abi.HSA_FENCE_SCOPE_SYSTEM);
    }
    capabilities.cpuLoadFence();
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
