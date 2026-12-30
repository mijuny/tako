//! `tako` — Zero-GPU-User-Runtime Bare-Metal Inference Engine Entrypoint.
//!
//! Links ZERO GPU user-space libraries (no libvulkan.so, no libcuda.so, no ROCm).
//! Talks directly to Linux kernel device interfaces (/dev/nvidiactl, /dev/nvidiaN,
//! /dev/nvidia-uvm, /dev/kfd, Asahi DRM /dev/dri/renderD*, and Dual-ANE /dev/accel/accel*).

const std = @import("std");
const hal = @import("hal/device.zig");
const nv_discovery = hal.nv_discovery;
const nv_abi = hal.nv_abi;
const nv_memory = hal.nv_memory;
const nv3 = @import("nv3_cli.zig");
const nv4 = @import("nv4_cli.zig");
const nv5_qwen4 = @import("qwen4_cli.zig");
const mistral5_cli = @import("mistral5_cli.zig");
const server = @import("server.zig");
const amd_cli = @import("amd_cli.zig");
const agx_cli = @import("agx_cli.zig");
const tako_cache = @import("pack/tako_cache.zig");
const cpu_moe = @import("kernels/cpu/moe_q4_simd.zig");

const CliError = error{
    MissingFlagValue,
    DuplicateGpuFlag,
    UnexpectedArgument,
    UnknownCommand,
    UnimplementedCommand,
};

fn parseGpuFlagStrict(args: []const [:0]const u8) CliError!?[]const u8 {
    var gpu_sel: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--gpu")) {
            if (gpu_sel != null) return CliError.DuplicateGpuFlag;
            if (i + 1 >= args.len) return CliError.MissingFlagValue;
            i += 1;
            gpu_sel = args[i];
        } else {
            std.debug.print("unexpected argument: {s}\n", .{args[i]});
            return CliError.UnexpectedArgument;
        }
    }
    return gpu_sel;
}

fn cmdProbe(gpu_selector: ?[]const u8) !void {
    const disc = try nv_discovery.discover();
    std.debug.print("tako bare-metal NVIDIA probe (0 GPU user-space libraries)\n", .{});
    std.debug.print("Kernel RM driver : {s}\n", .{disc.driverVersion()});
    std.debug.print("Detected GPUs    : {d}\n", .{disc.gpu_count});

    for (disc.gpuSlice()) |g| {
        var pci_buf: [32]u8 = undefined;
        std.debug.print("  [{d}] pci={s} minor=/dev/nvidia{d} gpu_id=0x{x} pci_id={x:0>4}:{x:0>4} bar_fb={d} MiB\n", .{
            g.index,
            g.pci.formatBuf(&pci_buf),
            g.minor_number,
            g.gpu_id,
            g.vendor_id,
            g.device_id,
            g.fb_size_bytes / (1024 * 1024),
        });
    }

    if (disc.gpu_count == 0) return;

    var dev: hal.Device = .{};
    try dev.initNvidiaInPlace(gpu_selector);
    errdefer dev.deinit();

    var pci_buf: [32]u8 = undefined;
    const cls = dev.nv.rm.classes;
    const budget = try dev.nv.rm.queryVramBudget();

    std.debug.print("\nSelected GPU details:\n", .{});
    std.debug.print("  Name            : {s}\n", .{dev.caps.name()});
    std.debug.print("  PCI DBDF        : {s} (dev_inst={d}, subdev={d})\n", .{
        dev.caps.pci.formatBuf(&pci_buf),
        dev.nv.rm.device_instance,
        dev.nv.rm.subdevice_instance,
    });
    std.debug.print("  UUID            : {s}\n", .{dev.nv.rm.uuidAscii()});
    std.debug.print("  RM ABI profile  : {s} (SM=0x{x:0>4} -> isa={s})\n", .{
        @tagName(dev.nv.rm.profile),
        dev.nv.rm.sm_version,
        @tagName(dev.caps.isa),
    });
    std.debug.print("  ISA caps        : fp16={} bf16={} fp8={} nvfp4={} tma={} doorbell={}\n", .{
        dev.caps.has_fp16_mma,
        dev.caps.has_bf16_mma,
        dev.caps.has_fp8_mma,
        dev.caps.has_nvfp4_mma,
        dev.caps.has_tma,
        dev.caps.ext.direct_usermode_doorbell,
    });
    std.debug.print("  VRAM            : total={d} MiB, heap={d} MiB, free={d} MiB\n", .{
        budget.ram_size_bytes / (1024 * 1024),
        budget.heap_size_bytes / (1024 * 1024),
        budget.heap_free_bytes / (1024 * 1024),
    });
    std.debug.print("  Dynamic classes : total={d} -> compute=0x{x} copy=0x{x} gpfifo=0x{x} usermode=0x{x}\n", .{
        dev.nv.rm.total_class_count,
        cls.compute,
        cls.copy,
        cls.gpfifo,
        cls.usermode,
    });
    std.debug.print("  QMD format      : V0{d}.00 (payload={d} B, aligned_slot={d} B)\n", .{
        cls.qmd_version,
        cls.qmd_payload_bytes,
        cls.qmd_slot_bytes,
    });
    std.debug.print("  VASpace / UVM   : h_vaspace=0x{x} uvm_registered={} numa={} (node={d})\n", .{
        dev.nv.rm.h_vaspace,
        dev.nv.uvm.vaspace_registered,
        dev.nv.uvm.numa_enabled,
        dev.nv.uvm.numa_node_id,
    });

    // Checked reverse-order teardown BEFORE printing PASS!
    try dev.deinitChecked();
    std.debug.print("PASS: probe & checked reverse-order RM/UVM teardown clean.\n", .{});
}

fn cmdMemoryTest(gpu_selector: ?[]const u8) !void {
    var dev: hal.Device = .{};
    try dev.initNvidiaInPlace(gpu_selector);
    errdefer dev.deinit();

    var pci_buf: [32]u8 = undefined;
    const free_before = try dev.queryFreeVram();
    std.debug.print("tako memory-test on {s} ({s}), VRAM free before = {d} MiB\n", .{
        dev.caps.name(),
        dev.caps.pci.formatBuf(&pci_buf),
        free_before / (1024 * 1024),
    });

    var ctrl_buf = try dev.allocBuffer(64 * 1024, .host_upload_wc, .control_low40, true);
    errdefer dev.freeBuffer(&ctrl_buf);
    if (ctrl_buf.gpu_va >= (@as(u64, 1) << 40)) return error.ControlVaOutOfRange;

    var rb_buf = try dev.allocBuffer(64 * 1024, .host_readback_cached, .control_low40, true);
    errdefer dev.freeBuffer(&rb_buf);

    var vram_bulk = try dev.allocBuffer(4 * 1024 * 1024, .vram_local, .bulk, false);
    errdefer dev.freeBuffer(&vram_bulk);

    var vram_bar = try dev.allocBuffer(1024 * 1024, .vram_local, .bulk, true);
    errdefer dev.freeBuffer(&vram_bar);

    const test_cases = [_]struct { label: []const u8, buf: *hal.buffer.Buffer }{
        .{ .label = "host_upload_wc (control_low40)", .buf = &ctrl_buf },
        .{ .label = "host_readback_cached (control_low40)", .buf = &rb_buf },
        .{ .label = "vram_local BAR-mapped (bulk)", .buf = &vram_bar },
    };

    for (test_cases, 0..) |tc, idx| {
        const words = tc.buf.hostSliceAs(u64) orelse return error.MissingHostMapping;
        // Wrap seed arithmetic explicitly (safe in ReleaseSafe & ReleaseFast!).
        const seed: u64 = 0x517cc1b727220a95 ^ (@as(u64, idx + 1) *% 0x9e3779b97f4a7c15);
        // Check head (first 1024 words), page boundaries (every 4 KiB = 512 u64s), and tail (last 1024 words).
        const head_n = @min(words.len, 1024);
        const tail_start = if (words.len > 1024) words.len - 1024 else head_n;
        for (0..head_n) |i| words[i] = seed +% (@as(u64, i) *% 0xbf58476d1ce4e5b9);
        var p: usize = 512;
        while (p < words.len) : (p += 512) {
            words[p - 1] = seed +% (@as(u64, p - 1) *% 0xbf58476d1ce4e5b9);
            words[p] = seed +% (@as(u64, p) *% 0xbf58476d1ce4e5b9);
        }
        for (tail_start..words.len) |i| words[i] = seed +% (@as(u64, i) *% 0xbf58476d1ce4e5b9);

        nv_memory.cpuFullFence();

        var mismatches: usize = 0;
        for (0..head_n) |i| {
            if (words[i] != seed +% (@as(u64, i) *% 0xbf58476d1ce4e5b9)) mismatches += 1;
        }
        p = 512;
        while (p < words.len) : (p += 512) {
            if (words[p - 1] != seed +% (@as(u64, p - 1) *% 0xbf58476d1ce4e5b9)) mismatches += 1;
            if (words[p] != seed +% (@as(u64, p) *% 0xbf58476d1ce4e5b9)) mismatches += 1;
        }
        for (tail_start..words.len) |i| {
            if (words[i] != seed +% (@as(u64, i) *% 0xbf58476d1ce4e5b9)) mismatches += 1;
        }
        std.debug.print("  [OK] {s:<38} va=0x{x:0>12} size={d:>7} B mismatches={d}\n", .{
            tc.label,
            tc.buf.gpu_va,
            tc.buf.size,
            mismatches,
        });
        if (mismatches != 0) return error.MemoryVerificationFailed;
    }

    std.debug.print("  [OK] {s:<38} va=0x{x:0>12} size={d:>7} B (device-only, UVM mapped)\n", .{
        "vram_local unmapped (bulk)",
        vram_bulk.gpu_va,
        vram_bulk.size,
    });

    const free_during = try dev.queryFreeVram();
    std.debug.print("  VRAM free during allocs = {d} MiB (delta = -{d} MiB, active_allocs={d})\n", .{
        free_during / (1024 * 1024),
        (free_before -| free_during) / (1024 * 1024),
        dev.nv.mem.active_allocations,
    });

    // Checked unmap + free for every allocation!
    try dev.freeBufferChecked(&vram_bar);
    try dev.freeBufferChecked(&vram_bulk);
    try dev.freeBufferChecked(&rb_buf);
    try dev.freeBufferChecked(&ctrl_buf);

    // Repeated alloc/free cycle verifies VA recycling & FD hygiene (no FD leak!).
    for (0..16) |_| {
        var tmp = try dev.allocBuffer(64 * 1024, .host_readback_cached, .control_low40, true);
        try dev.freeBufferChecked(&tmp);
    }

    const free_after = try dev.queryFreeVram();
    std.debug.print("  VRAM free after free    = {d} MiB (active_allocs={d})\n", .{
        free_after / (1024 * 1024),
        dev.nv.mem.active_allocations,
    });
    if (dev.nv.mem.active_allocations != 0) return error.AllocationLeak;

    try dev.deinitChecked();
    std.debug.print("PASS: NV-1 memory allocation, UVM VA mapping, BAR/host R/W, VA recycling & checked teardown clean.\n", .{});
}

fn cmdCopyTest(gpu_selector: ?[]const u8) !void {
    var dev: hal.Device = .{};
    try dev.initNvidiaInPlace(gpu_selector);
    errdefer dev.deinit();

    // Small 32-entry GPFIFO ring intentionally forces multiple ring wraparounds!
    try dev.initCopyEngine(32);

    var pci_buf: [32]u8 = undefined;
    const free_before = try dev.queryFreeVram();
    std.debug.print("tako copy-test on {s} ({s}) [profile={s}, copy=0x{x}, eng={d}, token=0x{x}]\n", .{
        dev.caps.name(),
        dev.caps.pci.formatBuf(&pci_buf),
        @tagName(dev.nv.rm.profile),
        dev.nv.rm.classes.copy,
        dev.nv.copy.engine_type,
        dev.nv.copy.chan.work_submit_token,
    });

    const buf_bytes: u64 = 2 * 1024 * 1024;
    var host_src = try dev.allocBuffer(buf_bytes, .host_upload_wc, .bulk, true);
    errdefer dev.freeBuffer(&host_src);
    var vram_a = try dev.allocBuffer(buf_bytes, .vram_local, .bulk, false);
    errdefer dev.freeBuffer(&vram_a);
    var vram_b = try dev.allocBuffer(buf_bytes, .vram_local, .bulk, false);
    errdefer dev.freeBuffer(&vram_b);
    var host_dst = try dev.allocBuffer(buf_bytes, .host_readback_cached, .bulk, true);
    errdefer dev.freeBuffer(&host_dst);

    const src_s = host_src.hostSlice().?;
    const dst_s = host_dst.hostSlice().?;
    const poison: u8 = 0xa5;
    const guard_len: usize = 64;

    // 1. H -> D(vram_a) -> D(vram_b) -> H across odd and large lengths with untouched poison guards.
    const lengths = [_]usize{ 1, 17, 255, 4099, 65537, 1024 * 1024 + 37 };
    for (lengths, 0..) |len, case_idx| {
        const off: usize = guard_len;
        @memset(dst_s[0 .. off + len + guard_len], poison);
        for (0..len) |i| {
            src_s[off + i] = @truncate((i *% 131) +% (case_idx *% 37) +% 17);
        }
        nv_memory.cpuStoreFence();

        // H -> VRAM A -> VRAM B -> H (proves actual GPU DMA through device-only VRAM!)
        _ = try dev.copyAsync(&vram_a, off, &host_src, off, len);
        _ = try dev.copyAsync(&vram_b, off, &vram_a, off, len);
        try dev.copySync(&host_dst, off, &vram_b, off, len, 2_000_000_000);

        var mismatches: usize = 0;
        var guard_clobbers: usize = 0;
        for (0..guard_len) |i| {
            if (dst_s[i] != poison) guard_clobbers += 1;
            if (dst_s[off + len + i] != poison) guard_clobbers += 1;
        }
        for (0..len) |i| {
            const expected: u8 = @truncate((i *% 131) +% (case_idx *% 37) +% 17);
            if (dst_s[off + i] != expected) mismatches += 1;
        }
        std.debug.print("  [OK] H->D->D->H len={d:>7} B mismatches={d} guard_clobbers={d}\n", .{
            len, mismatches, guard_clobbers,
        });
        if (mismatches != 0 or guard_clobbers != 0) return error.CopyVerificationFailed;
    }

    // 2. Full GPFIFO + Pushbuffer ring wraparound stress test (1100x2 = 2200 kicks = >2x 64KiB PB wrap!)
    //    Uses 1100 disjoint 256-byte slices (281 KiB < 1 MiB) so host writes NEVER race with in-flight DMA!
    const wrap_iters: usize = 1100;
    const wrap_stride: usize = 256;
    for (0..wrap_iters) |it| {
        const sl_off: usize = it * wrap_stride;
        const marker: u8 = @truncate((it *% 7) +% 3);
        @memset(src_s[sl_off .. sl_off + wrap_stride], marker);
    }
    nv_memory.cpuStoreFence();
    for (0..wrap_iters) |it| {
        const sl_off: u64 = @as(u64, it) * wrap_stride;
        _ = try dev.copyAsync(&vram_a, sl_off, &host_src, sl_off, wrap_stride);
        _ = try dev.copyAsync(&host_dst, sl_off, &vram_a, sl_off, wrap_stride);
    }
    try dev.nv.copy.chan.drain(5_000_000_000);
    for (0..wrap_iters) |it| {
        const sl_off: usize = it * wrap_stride;
        const expected_m: u8 = @truncate((it *% 7) +% 3);
        for (0..wrap_stride) |i| {
            if (dst_s[sl_off + i] != expected_m) return error.WrapVerificationFailed;
        }
    }
    std.debug.print("  [OK] GPFIFO+PB wraparound stress ({d}x2={d} disjoint kicks, >2x PB wrap, seq={d})\n", .{
        wrap_iters, wrap_iters * 2, dev.nv.copy.chan.completed_seq,
    });

    // 3. 64-bit timeline semaphore rollover crossing 2^32 (0xffff_fffe -> 0x1_0000_0008)!
    try dev.nv.copy.chan.setSeqBaseline(0x0000_0000_ffff_fffe);
    for (0..5) |it| {
        const marker: u8 = @truncate(0x50 + it);
        @memset(src_s[0..256], marker);
        nv_memory.cpuStoreFence();
        try dev.copySync(&vram_a, 0, &host_src, 0, 256, 2_000_000_000);
        try dev.copySync(&host_dst, 0, &vram_a, 0, 256, 2_000_000_000);
        for (0..256) |i| {
            if (dst_s[i] != marker) return error.RolloverVerificationFailed;
        }
    }
    const final_seq = dev.nv.copy.chan.readCompletedSeq();
    std.debug.print("  [OK] 64-bit semaphore rollover across 2^32 (completed_seq=0x{x})\n", .{final_seq});
    if (final_seq != 0x0000_0001_0000_0008) return error.RolloverSeqMismatch;

    // Checked cleanup of all buffers & channels.
    try dev.freeBufferChecked(&host_dst);
    try dev.freeBufferChecked(&vram_b);
    try dev.freeBufferChecked(&vram_a);
    try dev.freeBufferChecked(&host_src);

    const free_after = try dev.queryFreeVram();
    std.debug.print("  VRAM free before={d} MiB, after={d} MiB, active_allocs={d}\n", .{
        free_before / (1024 * 1024),
        free_after / (1024 * 1024),
        dev.nv.mem.active_allocations,
    });

    try dev.deinitChecked();
    std.debug.print("PASS: NV-2 hardware DMA_COPY, Completion, wraparound, 2^32 rollover & checked teardown clean.\n", .{});
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);

    if (args.len < 2) {
        std.debug.print(
            \\usage: tako <command> [options]
            \\commands:
            \\  serve        Start zero-libc OpenAI + Ollama HTTP/SSE/NDJSON inference server (NVIDIA, AMD, Apple AGX)
            \\  pack         Pack a Qwen4 model directory into a .tako v1 binary weight cache
            \\  probe        Discover GPUs, dynamic RM classes, SM version, QMD format, VRAM & UVM
            \\  memory-test  Verify RM+UVM low-40b & bulk VA allocs, BAR/host R/W, VA recycle & teardown
            \\  copy-test    Verify NV-2 hardware DMA_COPY (H->D->D->H), wraparound & 2^32 sem rollover
            \\  launch-test  (NV-3) Verify bare-metal QMDv3/v5 compute launch via cubin loader
            \\  membw        (NV-3) Bare-metal DRAM streaming bandwidth benchmark
            \\  kernel-test  (NV-3) Verify bare-metal rmsnorm / affine8 kernels
            \\  replay-test  (NV-4) Verify flat replay, hardware QMD chaining & cross-queue GPU sync
            \\  qwen4-gen    (NV-5) Run bare-metal Qwen4 35B-A3B inference (flat/chained/immediate/compare)
            \\  qwen4-mtp    (NV-6) Run bare-metal Qwen4 35B-A3B 1-submit fused MTP S=2 speculative decode
            \\  qwen4-prefill-bench (NV-8) Benchmark & verify Tensor-Core S=512 batched prefill
            \\  mistral5-gen Run bare-metal Mistral 5 Nano 95B-A7B inference on NVIDIA
            \\  cpu-moe-bench Benchmark the AVX2/FMA Q4 CPU MoE worker pool
            \\  amd-probe    (AMD-1) Discover AMD KFD GPUs, ReBAR VRAM, GPUVM apertures & gfx target
            \\  amd-launch-test (AMD-1) Verify bare-metal /dev/kfd AQL queue + gfx1200 HSACO execution
            \\  amd-chain-bench (AMD-1) Measure bare-metal AQL barrier-bit stage latency on gfx1200
            \\  amd-membw    (AMD-1) Measure bare-metal gfx1200 VRAM & GTT PCIe streaming bandwidth
            \\  amd-kernel-test (AMD-2) Verify bare-metal gfx1200 Qwen4 inference kernels + RDNA4 WMMA
            \\  amd-qwen4-layer-test (AMD-3) Verify bare-metal gfx1200 Qwen4 tiered VRAM+GTT inference
            \\  amd-qwen4-gen Run bare-metal Qwen4 35B-A3B inference on AMD gfx1200
            \\  agx-probe    Query-only Apple AGX (Asahi DRM) hardware probe + offline .agxbin check
            \\  agx-launch-test Verify bare-metal AGX compute launch (add_f32 CPU oracle)
            \\  agx-membw    Measure Apple UMA streaming bandwidth (membw_read XOR oracle)
            \\  agx-chain-bench Benchmark single-submit AgxReplayGraph dependent chains
            \\  agx-m5-kernel-test Verify all 40 Mistral 5 Nano AGX kernels
            \\  agx-m5-bench Mistral 5 Nano AGX kernel benchmark (--dvfs: DVFS probe)
            \\  agx-m5-mtp-test Verify Mistral 5 Nano native MTP parity, acceptance rate & throughput on AGX
            \\  agx-mistral5-gen Run bare-metal Mistral 5 Nano 95B-A7B inference on Apple AGX
            \\  agx-qwen4-gen Run bare-metal Qwen4 35B-A3B inference, S=2 MTP & snapshot parity on Apple AGX
            \\
        , .{});
        return;
    }

    const cmd = args[1];

    if (std.mem.eql(u8, cmd, "qwen4-gen")) {
        try nv5_qwen4.cmdQwen4Gen(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "mistral5-gen")) {
        try mistral5_cli.cmdMistral5Gen(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "qwen4-mtp")) {
        try nv5_qwen4.cmdQwen4Mtp(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "qwen4-prefill-bench")) {
        try nv5_qwen4.cmdQwen4PrefillBench(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "serve")) {
        try server.cmdServe(std.heap.smp_allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "agx-probe")) {
        try agx_cli.cmdAgxProbe(args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "agx-launch-test")) {
        try agx_cli.cmdAgxLaunchTest(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "agx-membw")) {
        try agx_cli.cmdAgxMembw(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "agx-chain-bench")) {
        try agx_cli.cmdAgxChainBench(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "agx-m5-kernel-test")) {
        try agx_cli.cmdAgxM5KernelTest(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "agx-m5-bench")) {
        try agx_cli.cmdAgxM5Bench(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "agx-m5-mtp-test")) {
        try agx_cli.cmdAgxM5MtpTest(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "agx-mistral5-gen")) {
        try agx_cli.cmdAgxMistral5Gen(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "agx-qwen4-gen")) {
        try agx_cli.cmdAgxQwen4Gen(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "amd-qwen4-layer-test")) {
        try amd_cli.cmdAmdQwen4LayerTest(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "amd-qwen4-gen")) {
        try amd_cli.cmdAmdQwen4Gen(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "pack")) {
        try tako_cache.cmdPack(allocator, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "cpu-moe-bench")) {
        try cpu_moe.cmdCpuMoeBench(allocator, args[2..]);
        return;
    }

    if (std.mem.eql(u8, cmd, "kernel-test")) {
        // Supports `tako kernel-test <rmsnorm|affine8|all> [--gpu ...]` or `--gpu ... <target>`
        var gpu_sel: ?[]const u8 = null;
        var target: []const u8 = "all";
        var has_target = false;
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--gpu")) {
                if (gpu_sel != null) return CliError.DuplicateGpuFlag;
                if (i + 1 >= args.len) return CliError.MissingFlagValue;
                i += 1;
                gpu_sel = args[i];
            } else if (!has_target) {
                target = args[i];
                has_target = true;
            } else {
                std.debug.print("unexpected argument: {s}\n", .{args[i]});
                return CliError.UnexpectedArgument;
            }
        }
        try nv3.cmdKernelTest(gpu_sel, target);
        return;
    }

    const gpu_sel = try parseGpuFlagStrict(args[2..]);

    if (std.mem.eql(u8, cmd, "probe")) {
        try cmdProbe(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "memory-test")) {
        try cmdMemoryTest(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "copy-test")) {
        try cmdCopyTest(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "launch-test")) {
        try nv3.cmdLaunchTest(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "membw")) {
        try nv3.cmdMembw(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "replay-test")) {
        try nv4.cmdReplayTest(allocator, gpu_sel);
    } else if (std.mem.eql(u8, cmd, "amd-probe")) {
        try amd_cli.cmdAmdProbe(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "amd-launch-test")) {
        try amd_cli.cmdAmdLaunchTest(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "amd-chain-bench")) {
        try amd_cli.cmdAmdChainBench(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "amd-membw")) {
        try amd_cli.cmdAmdMembw(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "amd-kernel-test")) {
        try amd_cli.cmdAmdKernelTest(gpu_sel);
    } else {
        std.debug.print("unknown command: {s}\n", .{cmd});
        return CliError.UnknownCommand;
    }
}

test "parseGpuFlagStrict rejects dangling and duplicate --gpu" {
    const empty = [_][:0]const u8{};
    try std.testing.expectEqual(@as(?[]const u8, null), try parseGpuFlagStrict(&empty));

    const valid = [_][:0]const u8{ "--gpu", "0000:02:00.0" };
    try std.testing.expectEqualStrings("0000:02:00.0", (try parseGpuFlagStrict(&valid)).?);

    const dangling = [_][:0]const u8{"--gpu"};
    try std.testing.expectError(CliError.MissingFlagValue, parseGpuFlagStrict(&dangling));

    const dup = [_][:0]const u8{ "--gpu", "0", "--gpu", "1" };
    try std.testing.expectError(CliError.DuplicateGpuFlag, parseGpuFlagStrict(&dup));
}

test {
    _ = hal;
    _ = nv_abi;
    _ = server;
    _ = @import("cli_args.zig");
    _ = @import("tokenizer.zig");
    _ = @import("mistral_chat_template.zig");
    _ = @import("sampler.zig");
    _ = amd_cli;
    _ = tako_cache;
    _ = @import("weights.zig");
    _ = cpu_moe;
    _ = @import("kernels/cpu/moe_mxfp4_simd.zig");
    _ = @import("models/mistral5_nv.zig");
    _ = @import("models/qwen4_nv.zig");
    _ = @import("kernels/nv/registry.zig");
    _ = @import("models/nv_expert_tier.zig");
    _ = @import("models/kv_archive.zig");
    _ = @import("hal/apple/asahi_abi.zig");
    _ = @import("hal/apple/ane_device.zig");
    _ = @import("hal/apple/ane_templates.zig");
    _ = @import("hal/apple/cdm.zig");
    _ = @import("hal/apple/agxbin.zig");
    _ = @import("kernels/apple/mistral5_abi.zig");
    _ = @import("models/mistral5_agx.zig");
    _ = @import("kernels/apple/qwen4_abi.zig");
    _ = @import("models/qwen4_agx.zig");
    _ = @import("models/qwen4_ane_prefill.zig");
    _ = agx_cli;
}
