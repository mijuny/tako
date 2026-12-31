//! Bare-Metal AMD `/dev/kfd` (`gfx1200` RDNA 4) hardware probe & verification CLI façade.
//! Zero ROCm, zero libhsa-runtime64.so, zero libvulkan.so, zero libc.

const std = @import("std");
const amd_abi = @import("hal/amd/kfd_abi.zig");
const amd_topo = @import("hal/amd/topology.zig");
const amd_hsaco = @import("hal/amd/hsaco.zig");
const amd_kfd = @import("hal/amd/kfd.zig");
const amd_replay = @import("hal/amd/replay.zig");
const qwen4_amd = @import("models/qwen4_amd.zig");

const kernel_test = @import("amd/kernel_test.zig");
const qwen4_cli = @import("amd/qwen4_cli.zig");

pub const cmdAmdKernelTest = kernel_test.cmdAmdKernelTest;
pub const cmdAmdQwen4LayerTest = qwen4_cli.cmdAmdQwen4LayerTest;
pub const cmdAmdQwen4Gen = qwen4_cli.cmdAmdQwen4Gen;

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

test "parse embedded gfx1200 HSACO descriptors offline and enforce ISA/stack guards" {
    const qwen4_hsaco = @embedFile("kernels/amd/hsaco/qwen4_gfx1200.hsaco");
    const img = try amd_hsaco.inspectImage(qwen4_hsaco);
    try std.testing.expect(img.load_span >= 4096);
    const buf = try std.testing.allocator.alloc(u8, @intCast(img.load_span));
    defer std.testing.allocator.free(buf);
    try amd_hsaco.loadSegments(qwen4_hsaco, img, buf, 0x1_0000_0000);

    const k_emb = try amd_hsaco.findKernel(qwen4_hsaco, img, buf, "amd_embed_affine8");
    try std.testing.expectEqual(@as(u32, 0), k_emb.desc.private_segment_fixed_size);
    try std.testing.expect(k_emb.desc.isWave32());

    // Mutate ELF e_flags to gfx1201 (0x4e) and confirm inspectImage rejects it!
    const bad_elf = try std.testing.allocator.dupe(u8, qwen4_hsaco);
    defer std.testing.allocator.free(bad_elf);
    bad_elf[48] = 0x4e; // e_flags low byte
    try std.testing.expectError(amd_hsaco.HsacoError.UnsupportedTargetIsa, amd_hsaco.inspectImage(bad_elf));

    // Confirm usesDynamicStack() tests bit 11 (NOT bit 5)!
    var kd = k_emb.desc;
    kd.kernel_code_properties = (1 << 10) | (1 << 5);
    try std.testing.expect(!kd.usesDynamicStack());
    kd.kernel_code_properties = (1 << 10) | (1 << 11);
    try std.testing.expect(kd.usesDynamicStack());

    // Confirm unaligned kernel entry (not 256-byte aligned) is rejected!
    const bad_img = try std.testing.allocator.dupe(u8, buf);
    defer std.testing.allocator.free(bad_img);
    // Mutate kernel_code_entry_byte_offset (byte +16 of .kd) by +4 -> misaligned!
    bad_img[@intCast(k_emb.kd_rel_offset + 16)] +%= 4;
    try std.testing.expectError(amd_hsaco.HsacoError.InvalidKernelEntry, amd_hsaco.findKernel(qwen4_hsaco, img, bad_img, "amd_embed_affine8"));
}

test {
    _ = amd_abi;
    _ = amd_topo;
    _ = amd_hsaco;
    _ = amd_kfd;
    _ = amd_replay;
    _ = qwen4_amd;
    _ = kernel_test;
    _ = qwen4_cli;
}
