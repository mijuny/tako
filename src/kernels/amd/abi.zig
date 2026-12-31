//! AMD RDNA 4 (`gfx1200`) kernel argument ABI (`extern struct` layouts).
//! Re-exports the NV+AMD shared structs from `../abi.zig` alongside AMD-only structs.

const std = @import("std");
const shared = @import("../abi.zig");

pub const AmdMoeGateUpTierArgs = extern struct {
    x_addr: u64,
    table_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
    top_k: u32,
    group_size: u32,
    num_experts: u32,
    _pad0: u32 = 0,
};

pub const AmdMoeDownFusedTierArgs = extern struct {
    mid_addr: u64,
    table_addr: u64,
    idx_addr: u64,
    rw_addr: u64,
    sh_out_addr: u64,
    sh_egate_addr: u64,
    hc_inject_addr: u64,
    hyper_addr: u64,
    M: u32,
    K: u32,
    num_experts: u32,
    _pad0: u32 = 0,
};

pub const AmdShGateUpWmmaArgs = shared.Qwen4ShGateUpGemmArgs;

pub const AmdMoeGateUpWmmaTierArgs = extern struct {
    x_addr: u64,
    table_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
    num_experts: u32,
    _pad0: u32 = 0,
};

pub const AmdMoeDownWmmaTierArgs = extern struct {
    mid_addr: u64,
    table_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    M: u32,
    K: u32,
    num_experts: u32,
    _pad0: u32 = 0,
};

pub const AmdMoeRouterWmmaArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    out_addr: u64,
    dim: u32,
    num_experts: u32,
    S: u32,
    _pad0: u32 = 0,
};

pub const AmdMoeGroupArgs = extern struct {
    idx_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    total_pairs: u32,
    max_tiles: u32,
    hist_addr: u64 = 0,
};

test "AMD RDNA 4 kernel ABI struct layouts" {
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(AmdMoeGateUpTierArgs));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(AmdMoeDownFusedTierArgs));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(AmdMoeGateUpWmmaTierArgs));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(AmdMoeDownWmmaTierArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(AmdMoeRouterWmmaArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(AmdMoeGroupArgs));
}
