//! Public entrypoint façade for Apple AGX Mistral 5 Nano kernel parity, micro-benchmarks,
//! DVFS probe, and live MTP parity verification.

const m5_kernel_test = @import("agx/m5_kernel_test.zig");
const m5_bench = @import("agx/m5_bench.zig");

pub const cmdAgxM5KernelTest = m5_kernel_test.cmdAgxM5KernelTest;
pub const cmdAgxDvfsProbe = m5_bench.cmdAgxDvfsProbe;
pub const cmdAgxM5Bench = m5_bench.cmdAgxM5Bench;
pub const cmdAgxM5MtpTest = m5_bench.cmdAgxM5MtpTest;
