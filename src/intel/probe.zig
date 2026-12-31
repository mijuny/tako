//! Bare-metal Intel Panther Lake probes (`xe-probe`, `npu-probe`, 3-tier CPU topology).
//!
//! Zero libc, zero libdrm, zero Level Zero, zero OpenVINO.

const std = @import("std");
const xe_abi = @import("../hal/intel/xe_abi.zig");
const xe_dev = @import("../hal/intel/xe_device.zig");
const npu_abi = @import("../hal/intel/npu_abi.zig");
const npu_dev = @import("../hal/intel/npu_device.zig");
const futex_pool = @import("../kernels/cpu/futex_pool.zig");

pub fn cmdXeProbe(gpu_sel: ?[]const u8) !void {
    const info = try xe_dev.probe(gpu_sel);
    const mem_total = xe_dev.readMemTotalBytes();
    const mem_avail = xe_dev.readMemAvailableBytes();
    const auto_budget = xe_dev.computeAdmittedUmaBudget(0, mem_avail, mem_total) catch 0;
    const topo = futex_pool.detectCpuTopology();

    std.debug.print("Intel Xe GPU Probe (zero-libc xe DRM)\n", .{});
    std.debug.print("  Node:          {s} (PCI {s})\n", .{ info.path(), info.pciDbdf() });
    std.debug.print("  DRM driver:    {s} v{d}.{d}.{d}\n", .{ info.driverName(), info.drm_major, info.drm_minor, info.drm_patch });
    std.debug.print("  Device ID:     0x{x:0>4} (rev 0x{x:0>2})\n", .{ info.device_id, info.revision });
    std.debug.print("  Main GT IP:    {d}.{d:0>2}.{d} (gt_id={d}, ref_clk={d} Hz)\n", .{
        info.ip_ver_major,
        info.ip_ver_minor,
        info.ip_ver_rev,
        info.main_gt_id,
        info.reference_clock_hz,
    });
    const ip_ok = if (xe_abi.validateSupportedXeIp(info.ip_ver_major, info.ip_ver_minor)) |_| "SUPPORTED (40-dw COMPUTE_WALKER + CFE_STATE)" else |_| "UNSUPPORTED (refused)";
    std.debug.print("  Encoder gate:  {s}\n", .{ip_ok});
    std.debug.print("  Topology:      {d} compute DSS x {d} SIMD16 EUs = {d} SIMD16 EUs (geom_dss={d}, l3_banks={d})\n", .{
        info.compute_dss_count,
        info.simd16_eu_per_dss,
        info.totalSimd16Eus(),
        info.geom_dss_count,
        info.l3_bank_count,
    });
    std.debug.print("  VA / Align:    {d}-bit VA, min_align={d} B, max_queue_prio={d}\n", .{
        info.va_bits,
        info.min_alignment,
        info.max_exec_queue_priority,
    });
    std.debug.print("  Flags:         low_latency={} no_compression={} purging={}\n", .{
        info.hasLowLatency(),
        info.hasNoCompressionHint(),
        info.hasPurgingSupport(),
    });
    std.debug.print("  PAT policy:    IP {d}.xx built-in table -> WB=PAT{d} (1-way coh), WC=PAT{d} (non-coh)\n", .{
        info.ip_ver_major,
        xe_abi.XE3_PAT_WB_COH_1WAY,
        xe_abi.XE3_PAT_WC_NONCOH,
    });
    std.debug.print("  Engines:       total={d}, CCS={} (gt={d} inst={d}), BCS={} (gt={d} inst={d})\n", .{
        info.num_engines,
        info.has_ccs,
        info.ccs_engine.gt_id,
        info.ccs_engine.engine_instance,
        info.has_bcs,
        info.bcs_engine.gt_id,
        info.bcs_engine.engine_instance,
    });
    std.debug.print("  SYSMEM region: total={d} MiB, used={d} MiB, min_page={d} B\n", .{
        info.sysmem_total_bytes / (1024 * 1024),
        info.sysmem_used_bytes / (1024 * 1024),
        info.sysmem_min_page_size,
    });
    std.debug.print("  Host RAM:      MemTotal={d} MiB, MemAvailable={d} MiB, AutoAdmittedUMA={d} MiB\n", .{
        mem_total / (1024 * 1024),
        mem_avail / (1024 * 1024),
        auto_budget / (1024 * 1024),
    });
    std.debug.print("  CPU topology:  total={d} hybrid={} P={d} E(L3)={d} LP-E(noL3)={d} compute={d}\n", .{
        topo.total_cpus,
        topo.is_hybrid,
        topo.p_cores.count,
        topo.e_cores.count,
        topo.lpe_cores.count,
        topo.compute_cores.count,
    });
}

pub fn cmdNpuProbe() !void {
    const info = try npu_dev.probe();
    std.debug.print("Intel NPU Probe (zero-libc intel_vpu / ivpu_accel)\n", .{});
    std.debug.print("  Node:          {s}\n", .{info.path()});
    std.debug.print("  DRM driver:    {s} v{d}.{d}.{d} (verified == intel_vpu)\n", .{
        info.driverName(),
        info.drm_major,
        info.drm_minor,
        info.drm_patch,
    });
    std.debug.print("  Device ID:     0x{x:0>4} (rev 0x{x:0>2}, platform={d}, sku=0x{x})\n", .{
        info.device_id,
        info.device_revision,
        info.platform_type,
        info.sku,
    });
    std.debug.print("  Clock / Ctx:   max_clk={d} MHz, num_ctx={d}, ctx_base=0x{x}, tile_cfg=0x{x}\n", .{
        info.core_clock_hz / 1_000_000,
        info.num_contexts,
        info.context_base_addr,
        info.tile_config,
    });
    std.debug.print("  Preempt BO:    {d} bytes ({d:.2} MiB; kernel-managed via preempt_buffer_index=0)\n", .{
        info.preempt_buffer_size,
        @as(f64, @floatFromInt(info.preempt_buffer_size)) / (1024.0 * 1024.0),
    });
    std.debug.print("  Caps:          cmdq={} userptr={} dma_range={} metric_streamer={}\n", .{
        info.cap_manage_cmdq,
        info.cap_bo_from_userptr,
        info.cap_dma_memory_range,
        info.cap_metric_streamer,
    });
    std.debug.print("  FW API vers:   job_cmd(idx3)={d}.{d}  jsm(idx4)={d}.{d}  nnrt(idx7)={d}.{d}\n", .{
        info.fw_api_job_cmd.major,
        info.fw_api_job_cmd.minor,
        info.fw_api_jsm.major,
        info.fw_api_jsm.minor,
        info.fw_api_nnrt.major,
        info.fw_api_nnrt.minor,
    });
}

test "probe module compiles cross-arch" {
    _ = xe_abi;
    _ = npu_abi;
}
