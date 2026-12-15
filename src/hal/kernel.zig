const std = @import("std");

pub const LaunchDims = struct {
    grid: [3]u32,
    block: [3]u32,
    shared_mem_bytes: u32 = 0,
};

/// Normalized kernel execution metadata extracted from a code object (cubin/hsaco/etc.).
/// Separates logical kernel ABI from code-object ABI and hardware launch ABI.
pub const KernelMeta = struct {
    name: []const u8,
    entry_offset: u64 = 0,
    code_size: u64 = 0,
    reg_count: u32 = 0,
    barrier_count: u32 = 0,
    static_shared_bytes: u32 = 0,
    local_mem_bytes: u32 = 0,
    max_threads_per_block: u32 = 1024,
    param_base_offset: u32 = 0,
    param_total_size: u32 = 0,
    constant_bank_size: u32 = 0,
};

pub const KernelHandle = struct {
    id: u64 = 0,
    code_va: u64 = 0,
    meta: KernelMeta = .{ .name = "" },
};
