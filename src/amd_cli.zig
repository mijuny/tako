//! Bare-Metal AMD `/dev/kfd` (`gfx1200` RDNA 4) verification & benchmark CLI façade.
//! Zero ROCm, zero libhsa-runtime64.so, zero libvulkan.so, zero libc.

const amd_abi = @import("hal/amd/kfd_abi.zig");
const amd_topo = @import("hal/amd/topology.zig");
const amd_hsaco = @import("hal/amd/hsaco.zig");
const amd_kfd = @import("hal/amd/kfd.zig");
const amd_replay = @import("hal/amd/replay.zig");
const qwen4_amd = @import("models/qwen4_amd.zig");

const bringup = @import("amd/bringup.zig");
const kernel_test = @import("amd/kernel_test.zig");
const qwen4_cli = @import("amd/qwen4_cli.zig");

pub const cmdAmdProbe = bringup.cmdAmdProbe;
pub const cmdAmdLaunchTest = bringup.cmdAmdLaunchTest;
pub const cmdAmdChainBench = bringup.cmdAmdChainBench;
pub const cmdAmdMembw = bringup.cmdAmdMembw;
pub const cmdAmdKernelTest = kernel_test.cmdAmdKernelTest;
pub const cmdAmdQwen4LayerTest = qwen4_cli.cmdAmdQwen4LayerTest;
pub const cmdAmdQwen4Gen = qwen4_cli.cmdAmdQwen4Gen;

test {
    _ = amd_abi;
    _ = amd_topo;
    _ = amd_hsaco;
    _ = amd_kfd;
    _ = amd_replay;
    _ = qwen4_amd;
    _ = bringup;
    _ = kernel_test;
    _ = qwen4_cli;
}
