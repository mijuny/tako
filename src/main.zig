//! `tako` — Zero-GPU-User-Runtime Bare-Metal Inference Engine Entrypoint.
//!
//! Links ZERO GPU user-space libraries (no libvulkan.so, no libcuda.so, no ROCm).
//! Talks directly to Linux kernel device interfaces (/dev/nvidiactl, /dev/nvidiaN,
//! /dev/nvidia-uvm, /dev/kfd, Asahi DRM /dev/dri/renderD*, and Dual-ANE /dev/accel/accel*).

const std = @import("std");
const hal = @import("hal/nv/device.zig");
const nv_discovery = hal.nv_discovery;
const nv_abi = hal.nv_abi;
const nv4 = @import("nv4_cli.zig");
const nv5_qwen4 = @import("qwen4_cli.zig");
const mistral5_cli = @import("mistral5_cli.zig");
const server = @import("server.zig");
const amd_cli = @import("amd_cli.zig");
const agx_cli = @import("agx_cli.zig");
const intel_cli = @import("intel_cli.zig");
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
            \\  replay-test  (NV-4) Verify flat replay, hardware QMD chaining & cross-queue GPU sync
            \\  qwen4-gen    (NV-5) Run bare-metal Qwen4 35B-A3B inference (flat/chained/immediate/compare)
            \\  qwen4-mtp    (NV-6) Run bare-metal Qwen4 35B-A3B 1-submit fused MTP S=2 speculative decode
            \\  qwen4-prefill-bench (NV-8) Benchmark & verify Tensor-Core S=512 batched prefill
            \\  mistral5-gen Run bare-metal Mistral 5 Nano 95B-A7B inference on NVIDIA
            \\  cpu-moe-bench Benchmark the AVX2/FMA Q4 CPU MoE worker pool
            \\  amd-probe    (AMD-1) Discover AMD KFD GPUs, ReBAR VRAM, GPUVM apertures & gfx target
            \\  amd-kernel-test (AMD-2) Verify bare-metal gfx1200 Qwen4 inference kernels + RDNA4 WMMA
            \\  amd-qwen4-layer-test (AMD-3) Verify bare-metal gfx1200 Qwen4 tiered VRAM+GTT inference
            \\  amd-qwen4-gen Run bare-metal Qwen4 35B-A3B inference on AMD gfx1200
            \\  agx-probe    Query-only Apple AGX (Asahi DRM) hardware probe + offline .agxbin check
            \\  agx-m5-kernel-test Verify all 40 Mistral 5 Nano AGX kernels
            \\  agx-m5-bench Mistral 5 Nano AGX kernel benchmark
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
        try agx_cli.cmdAgxQwen4Gen(std.heap.smp_allocator, args[2..]);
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
    if (std.mem.eql(u8, cmd, "xe-qwen4-gen")) {
        try intel_cli.cmdXeQwen4Gen(std.heap.smp_allocator, args[2..]);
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

    const gpu_sel = try parseGpuFlagStrict(args[2..]);

    if (std.mem.eql(u8, cmd, "probe")) {
        try cmdProbe(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "replay-test")) {
        try nv4.cmdReplayTest(allocator, gpu_sel);
    } else if (std.mem.eql(u8, cmd, "amd-probe")) {
        try amd_cli.cmdAmdProbe(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "amd-kernel-test")) {
        try amd_cli.cmdAmdKernelTest(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "xe-probe")) {
        try intel_cli.cmdXeProbe(gpu_sel);
    } else if (std.mem.eql(u8, cmd, "npu-probe")) {
        try intel_cli.cmdNpuProbe();
    } else if (std.mem.eql(u8, cmd, "xe-ban-test")) {
        try intel_cli.cmdXeBanTest(allocator, gpu_sel);
    } else if (std.mem.eql(u8, cmd, "npu-bench")) {
        try intel_cli.cmdNpuBench(allocator, gpu_sel);
    } else if (std.mem.eql(u8, cmd, "xe-m5-kernel-test")) {
        try intel_cli.cmdXeM5KernelTest(allocator, gpu_sel);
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

fn vendorOfSrcPath(rel: []const u8) ?u8 {
    if (std.mem.startsWith(u8, rel, "hal/nv/") or std.mem.startsWith(u8, rel, "kernels/nv/") or
        std.mem.startsWith(u8, rel, "models/nv/") or std.mem.eql(u8, rel, "models/qwen4_nv.zig") or
        std.mem.eql(u8, rel, "models/mistral5_nv.zig") or std.mem.eql(u8, rel, "nv4_cli.zig"))
        return 'n';
    if (std.mem.startsWith(u8, rel, "hal/amd/") or std.mem.startsWith(u8, rel, "kernels/amd/") or
        std.mem.startsWith(u8, rel, "models/amd/") or std.mem.startsWith(u8, rel, "amd/") or
        std.mem.eql(u8, rel, "models/qwen4_amd.zig") or std.mem.eql(u8, rel, "amd_cli.zig"))
        return 'a';
    if (std.mem.startsWith(u8, rel, "hal/apple/") or std.mem.startsWith(u8, rel, "kernels/apple/") or
        std.mem.startsWith(u8, rel, "models/agx/") or std.mem.startsWith(u8, rel, "agx/") or
        std.mem.eql(u8, rel, "models/qwen4_agx.zig") or std.mem.eql(u8, rel, "models/mistral5_agx.zig") or
        std.mem.eql(u8, rel, "agx_cli.zig"))
        return 'p';
    if (std.mem.startsWith(u8, rel, "hal/intel/") or std.mem.startsWith(u8, rel, "kernels/intel/") or
        std.mem.startsWith(u8, rel, "models/intel/") or std.mem.startsWith(u8, rel, "intel/") or
        std.mem.eql(u8, rel, "models/qwen4_xe.zig") or std.mem.eql(u8, rel, "models/mistral5_xe.zig") or
        std.mem.eql(u8, rel, "intel_cli.zig"))
        return 'i';
    return null;
}

test "Vendor directories never import each other" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var src_dir = try std.Io.Dir.cwd().openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);
    var walker = try src_dir.walk(alloc);
    defer walker.deinit();

    var checked: usize = 0;
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
        const v_src = vendorOfSrcPath(entry.path) orelse continue;
        checked += 1;
        const content = try src_dir.readFileAlloc(io, entry.path, alloc, .limited(2 * 1024 * 1024));
        defer alloc.free(content);
        const dir_part = std.fs.path.dirname(entry.path) orelse "";
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, content, pos, "@import(\"")) |hit| {
            const start = hit + 9;
            const end = std.mem.indexOfScalarPos(u8, content, start, '"') orelse break;
            pos = end + 1;
            const imp = content[start..end];
            if (!std.mem.endsWith(u8, imp, ".zig")) continue;
            const joined = try std.fs.path.resolvePosix(alloc, &.{ dir_part, imp });
            defer alloc.free(joined);
            if (vendorOfSrcPath(joined)) |v_dst| {
                if (v_dst != v_src) {
                    std.debug.print("Cross-vendor import forbidden: src/{s} -> src/{s}\n", .{ entry.path, joined });
                    return error.CrossVendorImport;
                }
            }
        }
    }
    try std.testing.expect(checked >= 60);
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
    _ = @import("tensor_io.zig");
    _ = cpu_moe;
    _ = @import("kernels/cpu/moe_mxfp4_simd.zig");
    _ = @import("models/mistral5_nv.zig");
    _ = @import("models/qwen4_common.zig");
    _ = @import("models/qwen4_nv.zig");
    _ = @import("kernels/nv/registry.zig");
    _ = @import("models/nv/q4_expert_tier.zig");
    _ = @import("models/kv_archive.zig");
    _ = @import("hal/apple/asahi_abi.zig");
    _ = @import("hal/apple/agx_device.zig");
    _ = @import("hal/apple/ane_device.zig");
    _ = @import("hal/apple/ane_templates.zig");
    _ = @import("hal/apple/cdm.zig");
    _ = @import("hal/apple/agxbin.zig");
    _ = @import("kernels/apple/mistral5_abi.zig");
    _ = @import("models/mistral5_agx.zig");
    _ = @import("kernels/apple/qwen4_abi.zig");
    _ = @import("models/qwen4_agx.zig");
    _ = @import("models/agx/qwen4_ane_prefill.zig");
    _ = agx_cli;
    _ = @import("hal/intel/xe_abi.zig");
    _ = @import("hal/intel/xe_device.zig");
    _ = @import("hal/intel/xe_cmd.zig");
    _ = @import("hal/intel/xebin.zig");
    _ = @import("hal/intel/replay.zig");
    _ = @import("hal/intel/npu_abi.zig");
    _ = @import("hal/intel/npu_device.zig");
    _ = intel_cli;
}
