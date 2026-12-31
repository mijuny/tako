//! Thin façade re-exporting Intel Xe3 & NPU 5 CLI subcommands (`src/intel/*`).
//! Symmetric with `src/amd_cli.zig` and `src/agx_cli.zig`.

pub const probe = @import("intel/probe.zig");
pub const bringup = @import("intel/bringup.zig");
pub const qwen4_cli = @import("intel/qwen4_cli.zig");
pub const npu_cli = @import("intel/npu_cli.zig");
pub const m5_cli = @import("intel/m5_cli.zig");
pub const cmdXeProbe = probe.cmdXeProbe;
pub const cmdNpuProbe = probe.cmdNpuProbe;
pub const cmdXeBanTest = bringup.cmdXeBanTest;
pub const cmdXeQwen4Gen = qwen4_cli.cmdXeQwen4Gen;
pub const cmdNpuBench = npu_cli.cmdNpuBench;
pub const cmdXeM5KernelTest = m5_cli.cmdXeM5KernelTest;

test {
    _ = probe;
    _ = bringup;
    _ = qwen4_cli;
    _ = npu_cli;
    _ = m5_cli;
    _ = @import("hal/intel/npu_templates.zig");
    _ = @import("models/intel/qwen4_layout.zig");
    _ = @import("models/intel/qwen4_s4.zig");
    _ = @import("models/intel/qwen4_npu.zig");
    _ = @import("kernels/intel/qwen4_abi.zig");
    _ = @import("models/qwen4_xe.zig");
    _ = @import("kernels/intel/mistral5_abi.zig");
    _ = @import("models/intel/nvme_expert_tier.zig");
    _ = @import("models/intel/m5_weights.zig");
    _ = @import("models/mistral5_xe.zig");
}
