const std = @import("std");
const completion = @import("completion.zig");

/// Explicit placement and CPU caching semantics.
pub const MemClass = enum(u8) {
    vram_local,
    host_upload_wc,
    host_readback_cached,
    host_coherent,
    vram_exec,
    imported,
};

/// GPU virtual address domain.
/// NVIDIA SEND_PCAS_A and GPFIFO pushbuffers have 40-bit VA limits,
/// so control/QMD/pushbuffer/code allocations live in `control_low40`.
pub const VaDomain = enum(u8) {
    control_low40,
    bulk,
};

pub const BufferId = u64;

pub const BackendHandle = union(enum) {
    none: void,
    nv: struct {
        h_memory: u32,
        mmap_fd: i32 = -1,
        /// Preserved RM NVOS33 lookup key (distinct from Linux mmap VA).
        rm_linear_addr: u64 = 0,
        /// Preserved RM device/subdevice handle used for NVOS33 map (must match NVOS34 unmap).
        rm_map_device: u32 = 0,
        uvm_mapped: bool = false,
        rm_mapped: bool = false,
    },
};

/// Strongly-typed memory allocation separating resource ownership, logical size,
/// mapped size, and lifetime from the raw 64-bit GPU VA passed to kernels.
pub const Buffer = struct {
    id: BufferId = 0,
    owner_session_id: u64 = 0,
    generation: u32 = 1,
    gpu_va: u64 = 0,
    /// Logical byte size requested by caller (used for bounds checking).
    requested_size: u64 = 0,
    /// Physical/VM aligned size mapped into GPU VA and optionally CPU VA.
    size: u64 = 0,
    mem_class: MemClass = .vram_local,
    va_domain: VaDomain = .bulk,
    host_ptr: ?[*]u8 = null,
    /// Per-queue last use tracking (compute=0, copy=1, accelerator=2).
    last_use_per_queue: [3]u64 = .{ 0, 0, 0 },
    handle: BackendHandle = .none,

    pub fn hostSlice(self: *const Buffer) ?[]u8 {
        const ptr = self.host_ptr orelse return null;
        return ptr[0..@intCast(self.requested_size)];
    }

    pub fn hostSliceMapped(self: *const Buffer) ?[]u8 {
        const ptr = self.host_ptr orelse return null;
        return ptr[0..@intCast(self.size)];
    }

    pub fn hostSliceAs(self: *const Buffer, comptime T: type) ?[]T {
        const ptr = self.host_ptr orelse return null;
        const count: usize = @intCast(self.requested_size / @sizeOf(T));
        const typed: [*]T = @ptrCast(@alignCast(ptr));
        return typed[0..count];
    }

    pub fn noteUse(self: *Buffer, c: completion.Completion) void {
        const idx = @intFromEnum(c.queue.kind);
        if (c.value > self.last_use_per_queue[idx]) {
            self.last_use_per_queue[idx] = c.value;
        }
    }
};

/// Explicit server/runtime slot lifecycle preventing asynchronous work races.
pub const SlotState = enum(u8) {
    free,
    active,
    retiring,
    scrubbing,
    faulted,
};

test "Buffer host slice view respects requested_size" {
    var backing: [128]u8 align(8) = .{0} ** 128;
    const b: Buffer = .{
        .id = 1,
        .owner_session_id = 99,
        .gpu_va = 0x20_0000_0000,
        .requested_size = 64,
        .size = 128,
        .mem_class = .host_readback_cached,
        .va_domain = .control_low40,
        .host_ptr = &backing,
    };
    const s = b.hostSliceAs(u64).?;
    try std.testing.expectEqual(@as(usize, 8), s.len);
    try std.testing.expectEqual(@as(usize, 128), b.hostSliceMapped().?.len);
}
