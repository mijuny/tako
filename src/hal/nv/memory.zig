//! NVIDIA bare-metal memory allocation, dual GPU VA arenas with recycling,
//! CPU mmap mapping preserving exact RM NVOS33/NVOS34 unmap keys, and UVM binding.

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const abi = @import("abi.zig");
const discovery = @import("discovery.zig");
const rm = @import("rm.zig");
const uvm = @import("uvm.zig");
const buffer = @import("../buffer.zig");

pub const MemError = error{
    VaSpaceExhausted,
    MmapFailed,
    RmMapMemoryFailed,
    RmUnmapMemoryFailed,
    InvalidSize,
    UnsupportedMemClass,
    WrongOwnerSession,
    SizeOverflow,
    TeardownFailed,
};

/// Drain CPU write-combining / store buffers before publishing GPU doorbell/GPPut.
pub inline fn cpuStoreFence() void {
    switch (builtin.cpu.arch) {
        .x86_64 => asm volatile ("sfence" ::: .{ .memory = true }),
        .aarch64 => asm volatile ("dmb ishst" ::: .{ .memory = true }),
        else => {},
    }
}

/// Full CPU memory barrier (flushes stores + orders subsequent loads).
pub inline fn cpuFullFence() void {
    switch (builtin.cpu.arch) {
        .x86_64 => asm volatile ("mfence" ::: .{ .memory = true }),
        .aarch64 => asm volatile ("dmb ish" ::: .{ .memory = true }),
        else => {},
    }
}

pub const FreeVaSpan = struct {
    va: u64,
    size: u64,
    domain: buffer.VaDomain,
};

/// Deterministic dual-domain VA allocator with free-list recycling and rollback.
/// - `control_low40`: [0x0000_0020_0000_0000, 0x0000_0028_0000_0000) (< 40-bit for SEND_PCAS_A / GPFIFO)
/// - `bulk`:          [0x0000_0100_0000_0000, 0x0000_4000_0000_0000) (bulk weights, KV, activations)
pub const VaAllocator = struct {
    control_cursor: u64 = 0x0000_0020_0000_0000,
    control_limit: u64 = 0x0000_0028_0000_0000,
    bulk_cursor: u64 = 0x0000_0100_0000_0000,
    bulk_limit: u64 = 0x0000_4000_0000_0000,
    next_buf_id: u64 = 1,

    // Fixed-capacity free-list ring for recycling retired VA ranges (no heap needed).
    free_list: [256]FreeVaSpan = undefined,
    free_count: usize = 0,

    pub fn reserve(self: *VaAllocator, domain: buffer.VaDomain, size: u64, alignment: u64) MemError!u64 {
        const align_v = @max(alignment, @as(u64, 4096));
        if (!std.math.isPowerOfTwo(align_v)) return MemError.InvalidSize;

        // First try to recycle a matching free-list entry with sufficient alignment & size.
        for (0..self.free_count) |i| {
            const sp = self.free_list[i];
            if (sp.domain == domain and sp.size >= size and (sp.va & (align_v - 1)) == 0) {
                const va = sp.va;
                self.free_count -= 1;
                self.free_list[i] = self.free_list[self.free_count];
                return va;
            }
        }

        const guard: u64 = 64 * 1024;
        switch (domain) {
            .control_low40 => {
                const start = alignForwardChecked(self.control_cursor, align_v) orelse return MemError.SizeOverflow;
                const end_no_guard = std.math.add(u64, start, size) catch return MemError.SizeOverflow;
                const end = std.math.add(u64, end_no_guard, guard) catch return MemError.SizeOverflow;
                if (end > self.control_limit or end_no_guard >= (@as(u64, 1) << 40)) return MemError.VaSpaceExhausted;
                self.control_cursor = end;
                return start;
            },
            .bulk => {
                const start = alignForwardChecked(self.bulk_cursor, align_v) orelse return MemError.SizeOverflow;
                const end_no_guard = std.math.add(u64, start, size) catch return MemError.SizeOverflow;
                const end = std.math.add(u64, end_no_guard, guard) catch return MemError.SizeOverflow;
                if (end > self.bulk_limit) return MemError.VaSpaceExhausted;
                self.bulk_cursor = end;
                return start;
            },
        }
    }

    pub fn recycle(self: *VaAllocator, domain: buffer.VaDomain, va: u64, size: u64) void {
        if (va == 0 or size == 0) return;
        const guard: u64 = 64 * 1024;
        // Fast rollback if releasing the most recent bump reservation.
        switch (domain) {
            .control_low40 => {
                if (va + size + guard == self.control_cursor) {
                    self.control_cursor = va;
                    return;
                }
            },
            .bulk => {
                if (va + size + guard == self.bulk_cursor) {
                    self.bulk_cursor = va;
                    return;
                }
            },
        }
        if (self.free_count < self.free_list.len) {
            self.free_list[self.free_count] = .{ .va = va, .size = size, .domain = domain };
            self.free_count += 1;
        }
    }
};

fn alignForwardChecked(val: u64, alignment: u64) ?u64 {
    const mask = alignment - 1;
    const bumped = std.math.add(u64, val, mask) catch return null;
    return bumped & ~mask;
}

pub const NvMemoryManager = struct {
    session_id: u64 = 1,
    va: VaAllocator = .{},
    active_allocations: usize = 0,
    active_vram_bytes: u64 = 0,
    active_host_bytes: u64 = 0,

    pub fn allocBuffer(
        self: *NvMemoryManager,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        req_size: u64,
        mem_class: buffer.MemClass,
        va_domain: buffer.VaDomain,
        map_cpu: bool,
    ) !buffer.Buffer {
        if (req_size == 0) return MemError.InvalidSize;
        if (mem_class == .imported) return MemError.UnsupportedMemClass;

        const is_vram = (mem_class == .vram_local or mem_class == .vram_exec);
        const page_align: u64 = if (is_vram and req_size >= 2 * 1024 * 1024) 2 * 1024 * 1024 else 64 * 1024;
        const alloc_size = alignForwardChecked(req_size, page_align) orelse return MemError.SizeOverflow;

        // 1. Allocate physical backing via RM.
        var alloc_p: abi.NvMemoryAllocationParams = .{
            .owner = rm_sess.h_client,
            .type = abi.NVOS32_TYPE_IMAGE,
            .size = alloc_size,
            .alignment = page_align,
        };

        var h_class: u32 = abi.NV01_MEMORY_LOCAL_USER;
        if (is_vram) {
            h_class = abi.NV01_MEMORY_LOCAL_USER;
            alloc_p.flags = abi.NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE |
                abi.NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM |
                abi.NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED;
            alloc_p.attr = abi.NVOS32_ATTR_LOCATION_VIDMEM |
                abi.NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS |
                (if (page_align >= 2 * 1024 * 1024) abi.NVOS32_ATTR_PAGE_SIZE_HUGE else abi.NVOS32_ATTR_PAGE_SIZE_BIG);
            alloc_p.attr2 = abi.NVOS32_ATTR2_GPU_CACHEABLE_YES | abi.NVOS32_ATTR2_ZBC_PREFER_NO_ZBC;
        } else {
            h_class = abi.NV01_MEMORY_SYSTEM;
            const coherency: u32 = switch (mem_class) {
                .host_upload_wc => abi.NVOS32_ATTR_COHERENCY_WRITE_COMBINE,
                .host_readback_cached, .host_coherent => abi.NVOS32_ATTR_COHERENCY_CACHED,
                else => unreachable,
            };
            alloc_p.flags = abi.NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | abi.NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED;
            alloc_p.attr = abi.NVOS32_ATTR_LOCATION_PCI |
                coherency |
                abi.NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS |
                abi.NVOS32_ATTR_PAGE_SIZE_4KB;
            alloc_p.attr2 = abi.NVOS32_ATTR2_GPU_CACHEABLE_NO;
        }

        const h_mem = try rm_sess.rmAlloc(rm_sess.h_client, rm_sess.h_device, h_class, &alloc_p);
        errdefer rm_sess.rmFreeQuiet(rm_sess.h_device, h_mem);

        const mapped_size = @max(alloc_size, alloc_p.size);

        // 2. Reserve GPU VA in the requested domain and bind via UVM.
        const gpu_va = try self.va.reserve(va_domain, mapped_size, page_align);
        errdefer self.va.recycle(va_domain, gpu_va, mapped_size);

        const uvm_cache: u32 = if (is_vram) abi.UvmGpuCachingTypeDefault else abi.UvmGpuCachingTypeForceUncached;
        try uvm_sess.mapExternal(rm_sess, gpu_va, mapped_size, h_mem, uvm_cache);
        errdefer uvm_sess.freeRangeQuiet(gpu_va);

        // 3. Optionally map into CPU virtual address space, preserving RM NVOS33 unmap key.
        var host_ptr: ?[*]u8 = null;
        var mmap_fd: i32 = -1;
        var rm_linear_addr: u64 = 0;
        var rm_map_device: u32 = 0;
        var rm_mapped = false;
        errdefer {
            if (host_ptr) |p| {
                _ = linux.munmap(p, @intCast(mapped_size));
            }
            if (rm_mapped) {
                unmapCpuRmChecked(rm_sess, rm_map_device, h_mem, rm_linear_addr) catch {};
            }
            discovery.closeFd(mmap_fd);
        }

        if (map_cpu or !is_vram) {
            const mapped = try mapCpuRm(rm_sess, h_mem, mapped_size, is_vram);
            host_ptr = mapped.ptr;
            mmap_fd = mapped.fd;
            rm_linear_addr = mapped.rm_linear_addr;
            rm_map_device = mapped.rm_map_device;
            rm_mapped = true;
        }

        const id = self.va.next_buf_id;
        self.va.next_buf_id += 1;
        self.active_allocations += 1;
        if (is_vram) {
            self.active_vram_bytes += mapped_size;
        } else {
            self.active_host_bytes += mapped_size;
        }

        return .{
            .id = id,
            .owner_session_id = self.session_id,
            .generation = 1,
            .gpu_va = gpu_va,
            .requested_size = req_size,
            .size = mapped_size,
            .mem_class = mem_class,
            .va_domain = va_domain,
            .host_ptr = host_ptr,
            .handle = .{
                .nv = .{
                    .h_memory = h_mem,
                    .mmap_fd = mmap_fd,
                    .rm_linear_addr = rm_linear_addr,
                    .rm_map_device = rm_map_device,
                    .uvm_mapped = true,
                    .rm_mapped = rm_mapped,
                },
            },
        };
    }

    /// Checked teardown verifying Linux munmap, RM NVOS34 unmap, UVM_FREE, and RM_FREE statuses.
    pub fn freeBufferChecked(
        self: *NvMemoryManager,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        buf: *buffer.Buffer,
    ) !void {
        switch (buf.handle) {
            .none => return,
            .nv => |nv_h| {
                if (buf.owner_session_id != self.session_id) return MemError.WrongOwnerSession;
                const is_vram = (buf.mem_class == .vram_local or buf.mem_class == .vram_exec);
                var had_err = false;

                if (buf.host_ptr) |p| {
                    const rc = linux.munmap(p, @intCast(buf.size));
                    if (linux.errno(rc) != .SUCCESS) {
                        std.debug.print("munmap failed: errno={s}\n", .{@tagName(linux.errno(rc))});
                        had_err = true;
                    }
                    buf.host_ptr = null;
                }
                if (nv_h.rm_mapped) {
                    unmapCpuRmChecked(rm_sess, nv_h.rm_map_device, nv_h.h_memory, nv_h.rm_linear_addr) catch {
                        had_err = true;
                    };
                }
                discovery.closeFd(nv_h.mmap_fd);
                if (nv_h.uvm_mapped and buf.gpu_va != 0) {
                    uvm_sess.freeRange(buf.gpu_va) catch {
                        had_err = true;
                    };
                }
                if (nv_h.h_memory != 0) {
                    rm_sess.rmFree(rm_sess.h_device, nv_h.h_memory) catch {
                        had_err = true;
                    };
                }

                // Only recycle the VA range if kernel unmap succeeded cleanly!
                if (!had_err) {
                    self.va.recycle(buf.va_domain, buf.gpu_va, buf.size);
                    if (self.active_allocations > 0) self.active_allocations -= 1;
                    if (is_vram) {
                        self.active_vram_bytes -|= buf.size;
                    } else {
                        self.active_host_bytes -|= buf.size;
                    }
                }
                buf.gpu_va = 0;
                buf.requested_size = 0;
                buf.size = 0;
                buf.generation +%= 1;
                buf.handle = .none;

                if (had_err) return MemError.TeardownFailed;
            },
        }
    }

    pub fn freeBuffer(
        self: *NvMemoryManager,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        buf: *buffer.Buffer,
    ) void {
        self.freeBufferChecked(rm_sess, uvm_sess, buf) catch {};
    }
};

pub const MappedRegion = struct {
    ptr: [*]u8,
    fd: i32,
    rm_linear_addr: u64,
    rm_map_device: u32,
};

pub fn mapCpuRm(rm_sess: *const rm.RmSession, h_memory: u32, length: u64, is_device_mem: bool) !MappedRegion {
    var path_buf: [32]u8 = undefined;
    const path_z: [*:0]const u8 = if (is_device_mem)
        (std.fmt.bufPrintZ(&path_buf, "/dev/nvidia{d}", .{rm_sess.gpu.minor_number}) catch return MemError.MmapFailed)
    else
        "/dev/nvidiactl";

    const mmap_fd = try discovery.openDeviceRw(path_z);
    errdefer discovery.closeFd(mmap_fd);

    const map_dev = if (is_device_mem) rm_sess.h_subdevice else rm_sess.h_device;
    var api: abi.NvIoctlNvos33ParametersWithFd = .{
        .params = .{
            .h_client = rm_sess.h_client,
            .h_device = map_dev,
            .h_memory = h_memory,
            .offset = 0,
            .length = length,
            .flags = 0,
        },
        .fd = mmap_fd,
    };
    try discovery.ioctlRaw(rm_sess.ctl_fd, abi.nvIowr(abi.NV_ESC_RM_MAP_MEMORY, abi.NvIoctlNvos33ParametersWithFd), @intFromPtr(&api));
    if (api.params.status != abi.NV_OK) {
        std.debug.print("RM_MAP_MEMORY(h_mem=0x{x}, dev_mem={}) failed: 0x{x} ({s})\n", .{
            h_memory, is_device_mem, api.params.status, abi.statusName(api.params.status),
        });
        return MemError.RmMapMemoryFailed;
    }
    const rm_linear_addr = api.params.p_linear_address;
    errdefer unmapCpuRmChecked(rm_sess, map_dev, h_memory, rm_linear_addr) catch {};

    const rc = linux.mmap(null, @intCast(length), .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, mmap_fd, 0);
    switch (linux.errno(rc)) {
        .SUCCESS => return .{
            .ptr = @ptrFromInt(rc),
            .fd = mmap_fd,
            .rm_linear_addr = rm_linear_addr,
            .rm_map_device = map_dev,
        },
        else => |e| {
            std.debug.print("mmap(len={d}, dev_mem={}) failed: errno={s}\n", .{ length, is_device_mem, @tagName(e) });
            return MemError.MmapFailed;
        },
    }
}

pub fn unmapCpuRmChecked(rm_sess: *const rm.RmSession, map_dev: u32, h_memory: u32, rm_linear_addr: u64) !void {
    if (rm_sess.ctl_fd < 0 or rm_sess.h_client == 0 or h_memory == 0) return;
    var req: abi.Nvos34Parameters = .{
        .h_client = rm_sess.h_client,
        .h_device = map_dev,
        .h_memory = h_memory,
        .p_linear_address = rm_linear_addr,
    };
    try discovery.ioctlRaw(rm_sess.ctl_fd, abi.nvIowr(abi.NV_ESC_RM_UNMAP_MEMORY, abi.Nvos34Parameters), @intFromPtr(&req));
    if (req.status != abi.NV_OK) {
        std.debug.print("RM_UNMAP_MEMORY(h_mem=0x{x}, dev=0x{x}, addr=0x{x}) failed: 0x{x} ({s})\n", .{
            h_memory, map_dev, rm_linear_addr, req.status, abi.statusName(req.status),
        });
        return MemError.RmUnmapMemoryFailed;
    }
}

test "VaAllocator enforces 40-bit ceiling and recycles released spans" {
    var va: VaAllocator = .{};
    const a1 = try va.reserve(.control_low40, 4096, 4096);
    const a2 = try va.reserve(.control_low40, 65536, 65536);
    try std.testing.expect(a1 < (@as(u64, 1) << 40));
    try std.testing.expect(a2 < (@as(u64, 1) << 40));
    try std.testing.expect(a2 >= a1 + 4096 + 64 * 1024);

    // Recycle a2 (tail rollback) and a1 (free-list reuse).
    va.recycle(.control_low40, a2, 65536);
    va.recycle(.control_low40, a1, 4096);
    const a1_reused = try va.reserve(.control_low40, 4096, 4096);
    try std.testing.expectEqual(a1, a1_reused);
}
