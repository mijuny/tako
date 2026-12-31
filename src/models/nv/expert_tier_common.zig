//! Shared Tiered VRAM + Pinned RAM Expert Cache Foundations (`NV-7B` & Mistral 5).
//!
//! Common residency state machine (`Cold -> Loading -> Resident -> Retiring -> Cold`),
//! VRAM slab carving, checked teardown, and LFU+LRU victim selection shared between
//! `nv_expert_tier.zig` (Qwen4 256E) and `m5_expert_tier.zig` (Mistral 5 512E).

const std = @import("std");
const hal = @import("../../hal/nv/device.zig");

pub const SlotState = enum(u8) {
    cold = 0,
    loading = 1,
    resident = 2,
    retiring = 3,
};

pub const CacheSlot = struct {
    slab_idx: u16 = 0,
    slab_off: u64 = 0,
    gpu_va: u64 = 0,
    state: SlotState = .cold,
    owner_layer: u16 = 0xFFFF,
    owner_expert: u16 = 0xFFFF,
};

pub const TierStats = struct {
    total_experts: u32 = 0,
    vram_slots: u32 = 0,
    vram_bytes: u64 = 0,
    host_bytes: u64 = 0,
    vram_hits: u64 = 0,
    ram_hits: u64 = 0,
    dma_promotions: u64 = 0,
    cpu_experts: u64 = 0,
};

pub const VictimChoice = struct {
    slot: u32,
    is_cold: bool,
    hits: u32,
    last_step: u32,
};

/// Carve up to `affordable_slots` contiguous `exp_total_bytes` VRAM cache slots in
/// `slab_experts`-sized slabs (GPU-only, populated via Copy Engine `DMA_COPY`).
pub fn allocVramSlots(
    allocator: std.mem.Allocator,
    dev: *hal.Device,
    vram_slabs: *std.ArrayListUnmanaged(hal.buffer.Buffer),
    stats: *TierStats,
    exp_total_bytes: u64,
    slab_experts: u32,
    affordable_slots: u32,
) ![]CacheSlot {
    if (affordable_slots == 0) return &.{};
    var slots = try allocator.alloc(CacheSlot, affordable_slots);
    errdefer allocator.free(slots);
    @memset(slots, CacheSlot{});

    var rem = affordable_slots;
    var s_idx: usize = 0;
    while (rem > 0) {
        const take: u32 = @min(rem, slab_experts);
        const slab_bytes = @as(u64, take) * exp_total_bytes;
        try vram_slabs.ensureUnusedCapacity(allocator, 1);
        const slab = dev.allocBuffer(slab_bytes, .vram_local, .bulk, false) catch break;
        const slab_id: u16 = @intCast(vram_slabs.items.len);
        vram_slabs.appendAssumeCapacity(slab);
        stats.vram_bytes += slab_bytes;
        for (0..take) |k| {
            const off = @as(u64, k) * exp_total_bytes;
            slots[s_idx] = .{
                .slab_idx = slab_id,
                .slab_off = off,
                .gpu_va = slab.gpu_va + off,
                .state = .cold,
            };
            s_idx += 1;
        }
        rem -= take;
    }
    if (s_idx < affordable_slots) {
        slots = try allocator.realloc(slots, s_idx);
    }
    stats.vram_slots = @intCast(slots.len);
    return slots;
}

/// Checked free of a slab list; retains any slabs whose unmap/free failed so handles are never leaked.
/// Returns `true` if any free returned an error.
pub fn freeSlabsChecked(
    allocator: std.mem.Allocator,
    dev: *hal.Device,
    slabs: *std.ArrayListUnmanaged(hal.buffer.Buffer),
) bool {
    var had_err = false;
    var keep: usize = 0;
    for (slabs.items) |*s| {
        dev.freeBufferChecked(s) catch {
            slabs.items[keep] = s.*;
            keep += 1;
            had_err = true;
        };
    }
    slabs.items.len = keep;
    if (keep == 0) slabs.clearAndFree(allocator);
    return had_err;
}

/// Populate one layer's initial `0..cnt` hot VRAM slots via synchronous Copy Engine `DMA_COPY`.
pub fn populateLayerSlots(
    comptime EntryT: type,
    comptime makeEntryFn: fn (u64, bool) EntryT,
    dev: *hal.Device,
    vram_slabs: []hal.buffer.Buffer,
    host_slab: *hal.buffer.Buffer,
    slots: []CacheSlot,
    layer_idx: usize,
    slot_start: u32,
    slot_count: u32,
    expert_slot_row: []i32,
    tbl: []EntryT,
    exp_total_bytes: u64,
    copy_timeout_ns: u64,
) !void {
    for (0..slot_count) |k| {
        const eid: u32 = @intCast(k);
        const slot_idx = slot_start + @as(u32, @intCast(k));
        const sl = &slots[slot_idx];
        sl.state = .loading;
        try dev.copySync(
            &vram_slabs[sl.slab_idx],
            sl.slab_off,
            host_slab,
            @as(u64, eid) * exp_total_bytes,
            exp_total_bytes,
            copy_timeout_ns,
        );
        sl.owner_layer = @intCast(layer_idx);
        sl.owner_expert = @intCast(eid);
        sl.state = .resident;
        expert_slot_row[eid] = @intCast(slot_idx);
        tbl[eid] = makeEntryFn(sl.gpu_va, true);
    }
}

/// Pick the lowest-priority LFU+LRU victim slot in `slots[slot_start .. slot_start + slot_count]`.
/// Never selects quarantined `.loading`/`.retiring` slots. When `exclude_step` is non-null,
/// skips resident experts touched on that step (preventing live-token eviction during async overlap).
pub fn pickVictimSlot(
    slots: []const CacheSlot,
    slot_start: u32,
    slot_count: u32,
    layer_idx: usize,
    num_experts: usize,
    hits_row: []const u32,
    last_step_row: []const u32,
    exclude_step: ?u32,
) ?VictimChoice {
    var best_slot: ?u32 = null;
    var best_hits: u32 = std.math.maxInt(u32);
    var best_last: u32 = std.math.maxInt(u32);

    for (slot_start..slot_start + slot_count) |si| {
        const sl = &slots[si];
        if (sl.state == .cold) {
            return .{ .slot = @intCast(si), .is_cold = true, .hits = 0, .last_step = 0 };
        }
        if (sl.state != .resident) continue;
        if (sl.owner_layer != layer_idx or sl.owner_expert >= num_experts) continue;
        const oe: usize = sl.owner_expert;
        if (exclude_step) |ex| {
            if (last_step_row[oe] == ex) continue;
        }
        const oh = hits_row[oe];
        const ol = last_step_row[oe];
        if (oh < best_hits or (oh == best_hits and ol < best_last)) {
            best_hits = oh;
            best_last = ol;
            best_slot = @intCast(si);
        }
    }
    const slot = best_slot orelse return null;
    return .{ .slot = slot, .is_cold = false, .hits = best_hits, .last_step = best_last };
}
