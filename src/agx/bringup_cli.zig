//! Bare-Metal Apple AGX hardware probe (`agx-probe`) and shared CLI argument helpers.

const std = @import("std");
const capabilities = @import("../hal/capabilities.zig");
const abi = @import("../hal/apple/asahi_abi.zig");
const agxbin = @import("../hal/apple/agxbin.zig");
const agx_dev = @import("../hal/apple/agx_device.zig");
const m5_abi = @import("../kernels/apple/mistral5_abi.zig");
const q4_abi = @import("../kernels/apple/qwen4_abi.zig");

pub const AgxCliError = error{
    InvalidCliArg,
};

pub const CommonArgs = struct {
    render_node: ?[]const u8 = null,
    uma_mb: u64 = 0,
};

pub fn parseCommonArgs(args: []const [:0]const u8) !CommonArgs {
    var out: CommonArgs = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a: []const u8 = args[i];
        if (std.mem.eql(u8, a, "--render-node") and i + 1 < args.len) {
            i += 1;
            out.render_node = args[i];
        } else if (std.mem.eql(u8, a, "--uma-mb") and i + 1 < args.len) {
            i += 1;
            out.uma_mb = std.fmt.parseInt(u64, args[i], 10) catch return AgxCliError.InvalidCliArg;
        }
    }
    return out;
}

/// Query-only probe (ZERO VM creation, ZERO BO allocations, ZERO GPU submits).
pub fn cmdAgxProbe(args: []const [:0]const u8) !void {
    const cfg = try parseCommonArgs(args);
    const info = try agx_dev.findAsahiNode(cfg.render_node);
    const p = info.params;
    const layout = try abi.planVaLayout(&p, abi.UAT_PAGE_SIZE);
    const mem_avail = agx_dev.readMemAvailableBytes() orelse 0;
    const variant_ch: u8 = @truncate(p.gpu_variant);

    std.debug.print(
        "tako Apple AGX Bare-Metal Probe (query-only, zero libvulkan/libdrm/libc)\n" ++
            "  render node    : {s} (driver={s} v{d}.{d}.{d})\n" ++
            "  GPU            : G{d}{c} rev 0x{x:0>2}, chip_id=0x{x:0>4}, dies={d}, clusters={d}, active_cores={d}\n" ++
            "  clock / ts_hz  : {d} kHz / {d} Hz | max_cmds={d}, max_attachments={d}\n" ++
            "  features       : 0x{x} (SOFT_FAULTS={})\n" ++
            "  host page size : {d} B (UAT={d} B) | MemAvailable={d:.2} GiB\n" ++
            "  VA layout      : vm=[0x{x}..0x{x}) usc=[0x{x}..0x{x}) data=[0x{x}..0x{x}) kernel=[0x{x}..0x{x})\n",
        .{
            info.path(),                                                     info.driverName(),   info.drm_major,      info.drm_minor,                   info.drm_patch,
            p.gpu_generation,                                                variant_ch,          p.gpu_revision,      p.chip_id,                        p.num_dies,
            p.num_clusters_total,                                            p.activeCoreCount(), p.max_frequency_khz, p.command_timestamp_frequency_hz, p.max_commands_per_submission,
            p.max_attachments,                                               p.features,          p.hasSoftFaults(),   capabilities.hostPageSize(),      abi.UAT_PAGE_SIZE,
            @as(f64, @floatFromInt(mem_avail)) / (1024.0 * 1024.0 * 1024.0), layout.vm.start,     layout.vm.end,       layout.usc.start,                 layout.usc.end,
            layout.data.start,                                               layout.data.end,     layout.kernel.start, layout.kernel.end,
        },
    );

    const chip: agxbin.AgxChip = if (p.gpu_generation == 13)
        (if (p.gpu_variant == 'G') .g13g else .g13x)
    else
        (if (p.gpu_variant == 'G') .g14g else .g14x);
    const m5_bundle = try agxbin.AgxBundle.parseAndValidate(m5_abi.MISTRAL5_G13X_AGXBIN, .{
        .chip = chip,
        .has_soft_faults = p.hasSoftFaults(),
    });
    const q4_bundle = try agxbin.AgxBundle.parseAndValidate(q4_abi.QWEN4_G13X_AGXBIN, .{
        .chip = chip,
        .has_soft_faults = p.hasSoftFaults(),
    });
    std.debug.print("  .agxbin bundles: M5 OK ({d} kernels, crc32=0x{x:0>8}), Q4 OK ({d} kernels, crc32=0x{x:0>8}, chip={s})\n", .{
        m5_bundle.kernelCount(),    m5_bundle.header.bundle_crc32,
        q4_bundle.kernelCount(),    q4_bundle.header.bundle_crc32,
        @tagName(m5_bundle.chip()),
    });
}

test "Embedded production .agxbin bundles pass agx-probe validation and metadata checks" {
    const m5_bundle = try agxbin.AgxBundle.parseAndValidate(m5_abi.MISTRAL5_G13X_AGXBIN, .{
        .chip = .g13x,
        .has_soft_faults = true,
    });
    try std.testing.expectEqual(@as(usize, 40), m5_bundle.kernelCount());
    const k_gemm = try m5_bundle.findKernel("m5_fp8_gemm_64");
    try std.testing.expect(k_gemm.entry.binary_size > 0 and (k_gemm.entry.binary_size & 1) == 0);
    try std.testing.expect(k_gemm.entry.local_size_bytes > 0);

    const q4_bundle = try agxbin.AgxBundle.parseAndValidate(q4_abi.QWEN4_G13X_AGXBIN, .{
        .chip = .g13x,
        .has_soft_faults = true,
    });
    try std.testing.expectEqual(@as(usize, 43), q4_bundle.kernelCount());
    const k_qmm = try q4_bundle.findKernel("q4_qmm_affine8_gemm");
    try std.testing.expect(k_qmm.entry.binary_size > 0 and (k_qmm.entry.binary_size & 1) == 0);
    try std.testing.expect(k_qmm.entry.local_size_bytes > 0);
}
