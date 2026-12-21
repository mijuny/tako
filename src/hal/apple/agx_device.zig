//! Direct Zero-Libc Bare-Metal Apple AGX DRM HAL (`AgxDevice`).
//!
//! Talks directly to `/dev/dri/renderD*` via Linux `ioctl`/`mmap` using the
//! Asahi DRM UAPI (`asahi_abi.zig`). Zero libc, zero libdrm, zero libvulkan.
//!
//! Desktop Safety Invariants:
//!   - Verifies `DRM_IOCTL_VERSION` driver name == `"asahi"` before any private ioctl.
//!   - Asserts host OS page size == 16 KiB (`UAT_PAGE_SIZE`).
//!   - Creates a dedicated VM with disjoint, guard-gapped `kernel` / `usc` (4 GiB) / `data`
//!     windows and a `DRM_ASAHI_PRIORITY_LOW` queue.
//!   - Inserts a 16 KiB unmapped UAT guard page between every pair of BOs.
//!   - Tracks every live BO binding in `live_binds` for pre-submit VA verification.
//!   - Uses `GEM_WRITEBACK` only for CPU-read buffers (outputs, timestamps); WC + GPU-RO
//!     for CDM, USC, shader code, and arg pools. Timestamp BO is non-`VM_PRIVATE` and bound
//!     via `DRM_IOCTL_ASAHI_GEM_BIND_OBJECT(USAGE_TIMESTAMPS, vm_id=0)`.
//!   - Enforces `--uma-mb` admission cap against `/proc/meminfo` `MemAvailable`.
//!   - On any submit/wait timeout or ambiguous error, enters `quarantined` state: refuses
//!     all further submits and skips unbinding/freeing live hardware objects on teardown.

const std = @import("std");
const linux = std.os.linux;
const capabilities = @import("../capabilities.zig");
const abi = @import("asahi_abi.zig");
const agxbin = @import("agxbin.zig");
const cdm = @import("cdm.zig");

pub const AgxError = error{
    HostPageSizeMismatch,
    NoAsahiDeviceFound,
    OpenFailed,
    NotAsahiDriver,
    IoctlFailed,
    UnsupportedGpu,
    VaSpaceExhausted,
    UmaBudgetExceeded,
    MmapFailed,
    SyncWaitTimedOut,
    DeviceQuarantined,
    TeardownLeak,
    InvalidArg,
};

pub const AgxBuffer = struct {
    handle: u32 = 0,
    gpu_va: u64 = 0,
    size: u64 = 0, // 16 KiB aligned BO size
    host_ptr: ?[*]align(16384) u8 = null,
    is_writeback: bool = false,
    in_usc_window: bool = false,
    gpu_writable: bool = false,

    pub fn hostSlice(self: AgxBuffer) ?[]u8 {
        const p = self.host_ptr orelse return null;
        return p[0..@intCast(self.size)];
    }

    pub fn uscOffset(self: AgxBuffer, usc_exec_base: u64) AgxError!u32 {
        if (!self.in_usc_window or self.gpu_va < usc_exec_base) return AgxError.InvalidArg;
        const delta = self.gpu_va - usc_exec_base;
        if (delta + self.size > abi.USC_WINDOW_SIZE) return AgxError.InvalidArg;
        return @intCast(delta);
    }
};

pub const LiveBinding = struct {
    handle: u32,
    gpu_va: u64,
    size: u64,
    in_usc_window: bool,
    gpu_writable: bool,
};

pub const TimestampPool = struct {
    gem_handle: u32 = 0,
    object_handle: u32 = 0, // returned by GEM_BIND_OBJECT -> goes into ts.*.handle!
    size: u64 = 0,
    host_ptr: ?[*]align(16384) u8 = null,

    pub fn readU64(self: *const TimestampPool, byte_offset: u32) u64 {
        const p = self.host_ptr orelse return 0;
        if (@as(u64, byte_offset) + 8 > self.size) return 0;
        const slot: *const volatile u64 = @ptrCast(@alignCast(p + byte_offset));
        capabilities.cpuLoadFence();
        return slot.*;
    }

    pub fn writeU64(self: *const TimestampPool, byte_offset: u32, val: u64) void {
        const p = self.host_ptr orelse return;
        if (@as(u64, byte_offset) + 8 > self.size) return;
        const slot: *volatile u64 = @ptrCast(@alignCast(p + byte_offset));
        slot.* = val;
        capabilities.cpuStoreFence();
    }
};

pub const ProbeInfo = struct {
    path_buf: [64]u8 = .{0} ** 64,
    path_len: usize = 0,
    driver_buf: [32]u8 = .{0} ** 32,
    driver_len: usize = 0,
    drm_major: i32 = 0,
    drm_minor: i32 = 0,
    drm_patch: i32 = 0,
    params: abi.DrmAsahiParamsGlobal = .{},

    pub fn path(self: *const ProbeInfo) []const u8 {
        return self.path_buf[0..self.path_len];
    }

    pub fn driverName(self: *const ProbeInfo) []const u8 {
        return self.driver_buf[0..self.driver_len];
    }
};

fn rawIoctl(fd: i32, req: u32, arg: usize) isize {
    while (true) {
        const rc: isize = @bitCast(linux.syscall3(.ioctl, @intCast(fd), req, arg));
        if (rc == -@as(isize, @intFromEnum(linux.E.INTR)) or rc == -@as(isize, @intFromEnum(linux.E.AGAIN))) {
            continue;
        }
        return rc;
    }
}

pub fn clockMonotonicNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Read `MemAvailable` in bytes from `/proc/meminfo` (returns null if unreadable).
pub fn readMemAvailableBytes() ?u64 {
    const fd_rc: isize = @bitCast(linux.open("/proc/meminfo", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0));
    if (fd_rc < 0) return null;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var buf: [4096]u8 = undefined;
    const n_rc: isize = @bitCast(linux.read(fd, &buf, buf.len));
    if (n_rc <= 0) return null;
    const text = buf[0..@intCast(n_rc)];

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var it = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
            const num_s = it.next() orelse return null;
            const kb = std.fmt.parseInt(u64, num_s, 10) catch return null;
            return kb * 1024;
        }
    }
    return null;
}

/// Probe a single DRM render node (query-only: `DRM_IOCTL_VERSION` + `DRM_IOCTL_ASAHI_GET_PARAMS`).
pub fn probeNode(path_z: [*:0]const u8) AgxError!ProbeInfo {
    const fd_rc: isize = @bitCast(linux.open(path_z, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0));
    if (fd_rc < 0) return AgxError.OpenFailed;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var name_buf: [32]u8 = .{0} ** 32;
    var ver: abi.DrmVersion = .{
        .name_len = name_buf.len,
        .name = &name_buf,
    };
    if (rawIoctl(fd, abi.DRM_IOCTL_VERSION, @intFromPtr(&ver)) < 0) {
        return AgxError.IoctlFailed;
    }
    const nlen = @min(ver.name_len, name_buf.len);
    if (!std.mem.eql(u8, name_buf[0..nlen], "asahi")) {
        return AgxError.NotAsahiDriver;
    }

    var params: abi.DrmAsahiParamsGlobal = .{};
    var gp: abi.DrmAsahiGetParams = .{
        .param_group = 0,
        .pad = 0,
        .pointer = @intFromPtr(&params),
        .size = @sizeOf(abi.DrmAsahiParamsGlobal),
    };
    if (rawIoctl(fd, abi.DRM_IOCTL_ASAHI_GET_PARAMS, @intFromPtr(&gp)) < 0) {
        return AgxError.IoctlFailed;
    }

    var info: ProbeInfo = .{
        .drm_major = ver.version_major,
        .drm_minor = ver.version_minor,
        .drm_patch = ver.version_patchlevel,
        .params = params,
    };
    const pslice = std.mem.span(path_z);
    const plen = @min(pslice.len, info.path_buf.len);
    @memcpy(info.path_buf[0..plen], pslice[0..plen]);
    info.path_len = plen;
    @memcpy(info.driver_buf[0..nlen], name_buf[0..nlen]);
    info.driver_len = nlen;
    return info;
}

/// Find the first Asahi DRM render node (`/dev/dri/renderD128..143`) or probe an explicit path.
pub fn findAsahiNode(explicit_path: ?[]const u8) AgxError!ProbeInfo {
    if (explicit_path) |p| {
        var zbuf: [128]u8 = undefined;
        if (p.len >= zbuf.len) return AgxError.InvalidArg;
        @memcpy(zbuf[0..p.len], p);
        zbuf[p.len] = 0;
        return probeNode(@ptrCast(zbuf[0..p.len :0]));
    }
    for (128..144) |minor| {
        var pbuf: [64]u8 = undefined;
        const p = std.fmt.bufPrintZ(&pbuf, "/dev/dri/renderD{d}", .{minor}) catch continue;
        if (probeNode(p)) |info| {
            return info;
        } else |_| {}
    }
    return AgxError.NoAsahiDeviceFound;
}

pub const InitOptions = struct {
    render_node: ?[]const u8 = null,
    /// Optional explicit UMA budget cap in MiB (0 = auto: MemAvailable - 4 GiB desktop cushion).
    uma_mb: u64 = 0,
    /// Desktop cushion kept free when auto-sizing UMA cap (default 4 GiB).
    desktop_cushion_bytes: u64 = 4 * 1024 * 1024 * 1024,
};

pub const VaRange = struct {
    start: u64,
    len: u64,
};

/// 16 KiB-aligned GPU VA arena with mandatory trailing unmapped guard page per BO
/// and neighbor-coalescing recycling of explicitly unmapped ranges.
pub const VaArena = struct {
    cursor: u64 = 0,
    limit: u64 = 0,
    free_list: std.ArrayListUnmanaged(VaRange) = .empty,

    pub fn deinit(self: *VaArena, allocator: std.mem.Allocator) void {
        self.free_list.deinit(allocator);
    }

    pub fn alloc(self: *VaArena, aligned: u64) AgxError!u64 {
        const needed = std.math.add(u64, aligned, abi.UAT_PAGE_SIZE) catch return AgxError.VaSpaceExhausted;
        for (self.free_list.items, 0..) |*r, idx| {
            if (r.len >= needed) {
                const va = r.start;
                if (r.len == needed) {
                    _ = self.free_list.orderedRemove(idx);
                } else {
                    r.start += needed;
                    r.len -= needed;
                }
                return va;
            }
        }
        const va = self.cursor;
        const next_va = std.math.add(u64, va, needed) catch return AgxError.VaSpaceExhausted;
        if (va + aligned > self.limit) return AgxError.VaSpaceExhausted;
        self.cursor = next_va;
        return va;
    }

    pub fn release(self: *VaArena, allocator: std.mem.Allocator, va: u64, aligned: u64) void {
        const span = std.math.add(u64, aligned, abi.UAT_PAGE_SIZE) catch return;
        if (va + span == self.cursor) {
            self.cursor = va;
            while (self.free_list.items.len > 0) {
                const last = self.free_list.items[self.free_list.items.len - 1];
                if (last.start + last.len == self.cursor) {
                    self.cursor = last.start;
                    _ = self.free_list.pop();
                } else break;
            }
            return;
        }
        var pos: usize = 0;
        while (pos < self.free_list.items.len and self.free_list.items[pos].start < va) : (pos += 1) {}
        const merge_prev = (pos > 0 and self.free_list.items[pos - 1].start + self.free_list.items[pos - 1].len == va);
        const merge_next = (pos < self.free_list.items.len and va + span == self.free_list.items[pos].start);
        if (merge_prev and merge_next) {
            self.free_list.items[pos - 1].len += span + self.free_list.items[pos].len;
            _ = self.free_list.orderedRemove(pos);
        } else if (merge_prev) {
            self.free_list.items[pos - 1].len += span;
        } else if (merge_next) {
            self.free_list.items[pos].start = va;
            self.free_list.items[pos].len += span;
        } else {
            self.free_list.insert(allocator, pos, .{ .start = va, .len = span }) catch {};
        }
    }
};

pub const AgxDevice = struct {
    allocator: std.mem.Allocator,
    fd: i32 = -1,
    probe: ProbeInfo = .{},
    chip: agxbin.AgxChip = .g13x,
    layout: abi.AgxVaLayout = undefined,
    vm_id: u32 = 0,
    queue_id: u32 = 0,

    // 16 KiB-aligned VA arenas with mandatory 16 KiB unmapped guard page & free-list recycling.
    usc_arena: VaArena = .{},
    data_arena: VaArena = .{},

    // Memory accounting & live bind table
    uma_budget_bytes: u64 = 0,
    uma_allocated_bytes: u64 = 0,
    active_allocs: usize = 0,
    active_syncobjs: usize = 0,
    live_binds: std.ArrayListUnmanaged(LiveBinding) = .empty,

    // Shared timestamp pool (non-VM_PRIVATE, bound via GEM_BIND_OBJECT)
    ts_pool: TimestampPool = .{},

    // Quarantine flag: set on any timeout or ambiguous submit error.
    quarantined: bool = false,
    // Guards host-side arena/bind teardown so repeated deinit() after a failing deinitChecked() is idempotent.
    released: bool = false,

    pub fn init(allocator: std.mem.Allocator, opts: InitOptions) !AgxDevice {
        if (capabilities.hostPageSize() != abi.UAT_PAGE_SIZE) {
            return AgxError.HostPageSizeMismatch;
        }

        const pinfo = try findAsahiNode(opts.render_node);
        const chip: agxbin.AgxChip = blk: {
            if (pinfo.params.gpu_generation == 13) {
                break :blk if (pinfo.params.gpu_variant == 'G') .g13g else .g13x;
            } else if (pinfo.params.gpu_generation == 14) {
                break :blk if (pinfo.params.gpu_variant == 'G') .g14g else .g14x;
            }
            return AgxError.UnsupportedGpu;
        };

        const layout = try abi.planVaLayout(&pinfo.params, abi.UAT_PAGE_SIZE);

        var zpath: [65]u8 = undefined;
        @memcpy(zpath[0..pinfo.path_len], pinfo.path());
        zpath[pinfo.path_len] = 0;
        const fd_rc: isize = @bitCast(linux.open(@ptrCast(zpath[0..pinfo.path_len :0]), .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0));
        if (fd_rc < 0) return AgxError.OpenFailed;
        const fd: i32 = @intCast(fd_rc);
        errdefer _ = linux.close(fd);

        // Compute UMA admission budget (auto keeps desktop_cushion_bytes=4 GiB;
        // explicit --uma-mb still retains a 2 GiB OS safety floor against OOM).
        const mem_avail = readMemAvailableBytes() orelse (8 * 1024 * 1024 * 1024);
        const safe_auto = if (mem_avail > opts.desktop_cushion_bytes)
            mem_avail - opts.desktop_cushion_bytes
        else
            512 * 1024 * 1024;
        const explicit_floor: u64 = 2 * 1024 * 1024 * 1024;
        const safe_explicit = if (mem_avail > explicit_floor)
            mem_avail - explicit_floor
        else
            safe_auto;
        const budget = if (opts.uma_mb > 0)
            @min(opts.uma_mb * 1024 * 1024, safe_explicit)
        else
            safe_auto;

        // 1. Create dedicated VM
        var vm_req: abi.DrmAsahiVmCreate = .{
            .kernel_start = layout.kernel.start,
            .kernel_end = layout.kernel.end,
        };
        if (rawIoctl(fd, abi.DRM_IOCTL_ASAHI_VM_CREATE, @intFromPtr(&vm_req)) < 0) {
            return AgxError.IoctlFailed;
        }
        errdefer {
            var vm_del: abi.DrmAsahiVmDestroy = .{ .vm_id = vm_req.vm_id };
            _ = rawIoctl(fd, abi.DRM_IOCTL_ASAHI_VM_DESTROY, @intFromPtr(&vm_del));
        }

        // 2. Create PRIORITY_LOW compute queue pinned to layout.usc.start
        var q_req: abi.DrmAsahiQueueCreate = .{
            .flags = 0,
            .vm_id = vm_req.vm_id,
            .priority = abi.DRM_ASAHI_PRIORITY_LOW,
            .usc_exec_base = layout.usc.start,
        };
        if (rawIoctl(fd, abi.DRM_IOCTL_ASAHI_QUEUE_CREATE, @intFromPtr(&q_req)) < 0) {
            return AgxError.IoctlFailed;
        }
        errdefer {
            var q_del: abi.DrmAsahiQueueDestroy = .{ .queue_id = q_req.queue_id };
            _ = rawIoctl(fd, abi.DRM_IOCTL_ASAHI_QUEUE_DESTROY, @intFromPtr(&q_del));
        }

        var self: AgxDevice = .{
            .allocator = allocator,
            .fd = fd,
            .probe = pinfo,
            .chip = chip,
            .layout = layout,
            .vm_id = vm_req.vm_id,
            .queue_id = q_req.queue_id,
            .usc_arena = .{
                .cursor = layout.usc.start + abi.UAT_PAGE_SIZE, // leave page 0 of USC window unmapped (NULL trap)
                .limit = layout.usc.end,
            },
            .data_arena = .{
                .cursor = layout.data.start,
                .limit = layout.data.end,
            },
            .uma_budget_bytes = budget,
        };
        errdefer self.deinit();

        // 3. Allocate shared (non-VM_PRIVATE) 16 KiB timestamp BO & bind as USAGE_TIMESTAMPS
        try self.initTimestampPool(abi.UAT_PAGE_SIZE);
        return self;
    }

    fn initTimestampPool(self: *AgxDevice, size_bytes: u64) !void {
        const aligned = std.mem.alignForward(u64, @max(size_bytes, abi.UAT_PAGE_SIZE), abi.UAT_PAGE_SIZE);
        if (self.uma_allocated_bytes + aligned > self.uma_budget_bytes) return AgxError.UmaBudgetExceeded;

        // Asahi kernel requires timestamp BO to be shared (NOT DRM_ASAHI_GEM_VM_PRIVATE),
        // with GEM_WRITEBACK for fast CPU readback!
        var gc: abi.DrmAsahiGemCreate = .{
            .size = aligned,
            .flags = abi.DRM_ASAHI_GEM_WRITEBACK,
            .vm_id = 0,
        };
        if (rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_GEM_CREATE, @intFromPtr(&gc)) < 0) {
            return AgxError.IoctlFailed;
        }
        errdefer {
            var close_req: abi.DrmGemClose = .{ .handle = gc.handle };
            _ = rawIoctl(self.fd, abi.DRM_IOCTL_GEM_CLOSE, @intFromPtr(&close_req));
        }

        const ptr = try self.mmapGem(gc.handle, aligned);
        errdefer _ = linux.munmap(ptr, @intCast(aligned));
        @memset(ptr[0..@intCast(aligned)], 0);

        var bo_bind: abi.DrmAsahiGemBindObject = .{
            .op = abi.DRM_ASAHI_BIND_OBJECT_OP_BIND,
            .flags = abi.DRM_ASAHI_BIND_OBJECT_USAGE_TIMESTAMPS,
            .handle = gc.handle,
            .vm_id = 0,
            .offset = 0,
            .range = aligned,
        };
        if (rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_GEM_BIND_OBJECT, @intFromPtr(&bo_bind)) < 0) {
            return AgxError.IoctlFailed;
        }

        self.ts_pool = .{
            .gem_handle = gc.handle,
            .object_handle = bo_bind.object_handle,
            .size = aligned,
            .host_ptr = ptr,
        };
        self.uma_allocated_bytes += aligned;
        self.active_allocs += 1;
    }

    fn mmapGem(self: *AgxDevice, handle: u32, size: u64) AgxError![*]align(16384) u8 {
        var mm: abi.DrmAsahiGemMmapOffset = .{ .handle = handle };
        if (rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET, @intFromPtr(&mm)) < 0) {
            return AgxError.IoctlFailed;
        }
        const rc: isize = @bitCast(linux.mmap(
            null,
            @intCast(size),
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .SHARED },
            self.fd,
            @intCast(mm.offset),
        ));
        if (rc < 0 and rc > -4096) return AgxError.MmapFailed;
        const addr: usize = @bitCast(rc);
        if ((addr & (abi.UAT_PAGE_SIZE - 1)) != 0) return AgxError.MmapFailed;
        return @ptrFromInt(addr);
    }

    pub fn allocBuffer(
        self: *AgxDevice,
        raw_size: u64,
        in_usc_window: bool,
        gpu_writable: bool,
        writeback: bool,
    ) !AgxBuffer {
        if (self.quarantined) return AgxError.DeviceQuarantined;
        if (raw_size == 0) return AgxError.InvalidArg;
        const aligned = std.mem.alignForward(u64, raw_size, abi.UAT_PAGE_SIZE);
        if (self.uma_allocated_bytes + aligned > self.uma_budget_bytes) {
            return AgxError.UmaBudgetExceeded;
        }

        // Reserve VA with mandatory 16 KiB unmapped guard page after the BO (reuses freed ranges).
        const arena = if (in_usc_window) &self.usc_arena else &self.data_arena;
        const va = try arena.alloc(aligned);
        var va_quarantined = false;
        errdefer if (!va_quarantined) arena.release(self.allocator, va, aligned);

        var gem_flags: u32 = abi.DRM_ASAHI_GEM_VM_PRIVATE;
        if (writeback) gem_flags |= abi.DRM_ASAHI_GEM_WRITEBACK;

        var gc: abi.DrmAsahiGemCreate = .{
            .size = aligned,
            .flags = gem_flags,
            .vm_id = self.vm_id,
        };
        if (rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_GEM_CREATE, @intFromPtr(&gc)) < 0) {
            return AgxError.IoctlFailed;
        }
        errdefer {
            var close_req: abi.DrmGemClose = .{ .handle = gc.handle };
            _ = rawIoctl(self.fd, abi.DRM_IOCTL_GEM_CLOSE, @intFromPtr(&close_req));
        }

        const ptr = try self.mmapGem(gc.handle, aligned);
        errdefer _ = linux.munmap(ptr, @intCast(aligned));

        const bind_flags: u32 = abi.DRM_ASAHI_BIND_READ | (if (gpu_writable) abi.DRM_ASAHI_BIND_WRITE else 0);
        var bind_op: abi.DrmAsahiGemBindOp = .{
            .flags = bind_flags,
            .handle = gc.handle,
            .offset = 0,
            .range = aligned,
            .addr = va,
        };
        try abi.validateBindOp(&self.layout, &bind_op, aligned);

        var vm_bind: abi.DrmAsahiVmBind = .{
            .vm_id = self.vm_id,
            .num_binds = 1,
            .stride = @sizeOf(abi.DrmAsahiGemBindOp),
            .userptr = @intFromPtr(&bind_op),
        };
        if (rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_VM_BIND, @intFromPtr(&vm_bind)) < 0) {
            return AgxError.IoctlFailed;
        }
        errdefer {
            var unbind_op: abi.DrmAsahiGemBindOp = .{
                .flags = abi.DRM_ASAHI_BIND_UNBIND,
                .range = aligned,
                .addr = va,
            };
            var ub: abi.DrmAsahiVmBind = .{
                .vm_id = self.vm_id,
                .num_binds = 1,
                .stride = @sizeOf(abi.DrmAsahiGemBindOp),
                .userptr = @intFromPtr(&unbind_op),
            };
            if (rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_VM_BIND, @intFromPtr(&ub)) < 0) {
                self.quarantined = true;
                va_quarantined = true;
            }
        }

        try self.live_binds.append(self.allocator, .{
            .handle = gc.handle,
            .gpu_va = va,
            .size = aligned,
            .in_usc_window = in_usc_window,
            .gpu_writable = gpu_writable,
        });

        self.uma_allocated_bytes += aligned;
        self.active_allocs += 1;

        return .{
            .handle = gc.handle,
            .gpu_va = va,
            .size = aligned,
            .host_ptr = ptr,
            .is_writeback = writeback,
            .in_usc_window = in_usc_window,
            .gpu_writable = gpu_writable,
        };
    }

    /// Free a BO safely. Refuses to unbind/free if device is quarantined (in-flight uncertainty).
    pub fn freeBuffer(self: *AgxDevice, buf: *AgxBuffer) void {
        if (buf.handle == 0 or buf.size == 0) return;
        if (self.quarantined) {
            // Quarantine invariant: never unbind or free potentially in-flight objects!
            return;
        }

        var unbind_op: abi.DrmAsahiGemBindOp = .{
            .flags = abi.DRM_ASAHI_BIND_UNBIND,
            .range = buf.size,
            .addr = buf.gpu_va,
        };
        var ub: abi.DrmAsahiVmBind = .{
            .vm_id = self.vm_id,
            .num_binds = 1,
            .stride = @sizeOf(abi.DrmAsahiGemBindOp),
            .userptr = @intFromPtr(&unbind_op),
        };
        const unbind_rc = rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_VM_BIND, @intFromPtr(&ub));
        const unbind_ok = (unbind_rc >= 0);
        if (!unbind_ok) {
            // Quarantine on unexpected unbind failure; never recycle an uncertain VA!
            self.quarantined = true;
            return;
        }

        if (buf.host_ptr) |p| {
            _ = linux.munmap(p, @intCast(buf.size));
        }
        var close_req: abi.DrmGemClose = .{ .handle = buf.handle };
        _ = rawIoctl(self.fd, abi.DRM_IOCTL_GEM_CLOSE, @intFromPtr(&close_req));

        for (self.live_binds.items, 0..) |b, idx| {
            if (b.handle == buf.handle and b.gpu_va == buf.gpu_va) {
                _ = self.live_binds.swapRemove(idx);
                break;
            }
        }
        const arena = if (buf.in_usc_window) &self.usc_arena else &self.data_arena;
        arena.release(self.allocator, buf.gpu_va, buf.size);
        self.uma_allocated_bytes -= buf.size;
        self.active_allocs -= 1;
        buf.* = .{};
    }

    /// Return all live readable VA spans for offline pre-submit USC uniform validation.
    pub fn collectReadableSpans(self: *const AgxDevice, out: []cdm.ReadableVaSpan) []const cdm.ReadableVaSpan {
        const n = @min(self.live_binds.items.len, out.len);
        for (0..n) |i| {
            const b = self.live_binds.items[i];
            out[i] = .{ .start = b.gpu_va, .end = b.gpu_va + b.size };
        }
        return out[0..n];
    }

    /// Verify a GPU VA span `[va, va + len)` is completely covered by a single live binding
    /// (plus optional required slack bytes after the span).
    pub fn isBoundRange(self: *const AgxDevice, va: u64, len: u64, extra_slack: u64, require_writable: bool) bool {
        const total = std.math.add(u64, len, extra_slack) catch return false;
        const end = std.math.add(u64, va, total) catch return false;
        for (self.live_binds.items) |b| {
            if (va >= b.gpu_va and end <= b.gpu_va + b.size) {
                if (require_writable and !b.gpu_writable) return false;
                return true;
            }
        }
        return false;
    }

    pub fn createSyncobj(self: *AgxDevice) AgxError!u32 {
        if (self.quarantined) return AgxError.DeviceQuarantined;
        var req: abi.DrmSyncobjCreate = .{};
        if (rawIoctl(self.fd, abi.DRM_IOCTL_SYNCOBJ_CREATE, @intFromPtr(&req)) < 0) {
            return AgxError.IoctlFailed;
        }
        self.active_syncobjs += 1;
        return req.handle;
    }

    pub fn destroySyncobj(self: *AgxDevice, handle: *u32) void {
        if (handle.* == 0 or self.quarantined) return;
        var req: abi.DrmSyncobjDestroy = .{ .handle = handle.* };
        _ = rawIoctl(self.fd, abi.DRM_IOCTL_SYNCOBJ_DESTROY, @intFromPtr(&req));
        self.active_syncobjs -= 1;
        handle.* = 0;
    }

    pub fn resetSyncobj(self: *AgxDevice, handle: u32) AgxError!void {
        if (self.quarantined) return AgxError.DeviceQuarantined;
        var h = handle;
        var req: abi.DrmSyncobjArray = .{
            .handles = @intFromPtr(&h),
            .count_handles = 1,
        };
        if (rawIoctl(self.fd, abi.DRM_IOCTL_SYNCOBJ_RESET, @intFromPtr(&req)) < 0) {
            return AgxError.IoctlFailed;
        }
    }

    /// Wait on a binary syncobj with an absolute `CLOCK_MONOTONIC` deadline.
    /// On timeout or error, quarantines the device immediately!
    pub fn waitSyncobj(self: *AgxDevice, handle: u32, timeout_ns: u64) AgxError!void {
        if (self.quarantined) return AgxError.DeviceQuarantined;
        var h = handle;
        const abs_deadline: i64 = @intCast(clockMonotonicNs() + timeout_ns);
        var req: abi.DrmSyncobjWait = .{
            .handles = @intFromPtr(&h),
            .timeout_nsec = abs_deadline,
            .count_handles = 1,
            .flags = abi.DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | abi.DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
        };
        const rc = rawIoctl(self.fd, abi.DRM_IOCTL_SYNCOBJ_WAIT, @intFromPtr(&req));
        if (rc < 0) {
            self.quarantined = true;
            if (rc == -@as(isize, @intFromEnum(linux.E.TIME)) or rc == -@as(isize, @intFromEnum(linux.E.TIMEDOUT))) {
                return AgxError.SyncWaitTimedOut;
            }
            return AgxError.IoctlFailed;
        }
    }

    /// Submit a pre-validated compute command buffer asynchronously without waiting.
    /// Caller MUST wait on `out_syncobj` via `waitSyncobj` before reading GPU outputs or freeing BOs.
    pub fn submitComputeAsync(
        self: *AgxDevice,
        cmdbuf: []const u8,
        out_syncobj: u32,
    ) !void {
        if (self.quarantined) return AgxError.DeviceQuarantined;
        _ = try abi.validateComputeSubmitBuffer(
            &self.layout,
            cmdbuf,
            self.probe.params.max_commands_per_submission,
            self.probe.params.max_attachments,
            self.ts_pool.object_handle,
            self.ts_pool.size,
        );

        try self.resetSyncobj(out_syncobj);
        var out_sync: abi.DrmAsahiSync = .{
            .sync_type = abi.DRM_ASAHI_SYNC_SYNCOBJ,
            .handle = out_syncobj,
            .timeline_value = 0,
        };
        var sub: abi.DrmAsahiSubmit = .{
            .syncs = @intFromPtr(&out_sync),
            .cmdbuf = @intFromPtr(cmdbuf.ptr),
            .flags = 0,
            .queue_id = self.queue_id,
            .in_sync_count = 0,
            .out_sync_count = 1,
            .cmdbuf_size = @intCast(cmdbuf.len),
            .pad = 0,
        };

        capabilities.cpuStoreFence();
        const rc = rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_SUBMIT, @intFromPtr(&sub));
        if (rc < 0) {
            self.quarantined = true;
            return AgxError.IoctlFailed;
        }
    }

    /// Submit a pre-validated compute command buffer and wait with finite watchdog.
    pub fn submitComputeAndWait(
        self: *AgxDevice,
        cmdbuf: []const u8,
        out_syncobj: u32,
        timeout_ns: u64,
    ) !void {
        try self.submitComputeAsync(cmdbuf, out_syncobj);
        try self.waitSyncobj(out_syncobj, timeout_ns);
    }

    /// Query current 1 GHz GPU timestamp via `DRM_IOCTL_ASAHI_GET_TIME`.
    pub fn getGpuTimeNs(self: *AgxDevice) AgxError!u64 {
        var req: abi.DrmAsahiGetTime = .{};
        if (rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_GET_TIME, @intFromPtr(&req)) < 0) {
            return AgxError.IoctlFailed;
        }
        return req.gpu_timestamp;
    }

    pub fn ticksToNs(self: *const AgxDevice, ticks: u64) f64 {
        const hz = self.probe.params.command_timestamp_frequency_hz;
        if (hz == 0) return 0.0;
        return (@as(f64, @floatFromInt(ticks)) * 1e9) / @as(f64, @floatFromInt(hz));
    }

    pub fn deinitChecked(self: *AgxDevice) AgxError!void {
        if (self.released) return;
        self.released = true;
        defer {
            self.live_binds.deinit(self.allocator);
            self.live_binds = .empty;
            self.usc_arena.deinit(self.allocator);
            self.usc_arena = .{};
            self.data_arena.deinit(self.allocator);
            self.data_arena = .{};
        }
        if (self.fd < 0) return;

        if (self.quarantined) {
            // Quarantine rule: do NOT unbind, free, or destroy potentially in-flight objects;
            // closing process handles on exit lets the kernel clean up after GPU retirement.
            return AgxError.DeviceQuarantined;
        }

        if (self.ts_pool.object_handle != 0) {
            var ub: abi.DrmAsahiGemBindObject = .{
                .op = abi.DRM_ASAHI_BIND_OBJECT_OP_UNBIND,
                .object_handle = self.ts_pool.object_handle,
            };
            _ = rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_GEM_BIND_OBJECT, @intFromPtr(&ub));
            self.ts_pool.object_handle = 0;
        }
        if (self.ts_pool.gem_handle != 0) {
            if (self.ts_pool.host_ptr) |p| {
                _ = linux.munmap(p, @intCast(self.ts_pool.size));
            }
            var cl: abi.DrmGemClose = .{ .handle = self.ts_pool.gem_handle };
            _ = rawIoctl(self.fd, abi.DRM_IOCTL_GEM_CLOSE, @intFromPtr(&cl));
            self.uma_allocated_bytes -= self.ts_pool.size;
            self.active_allocs -= 1;
            self.ts_pool = .{};
        }

        if (self.queue_id != 0) {
            var q_del: abi.DrmAsahiQueueDestroy = .{ .queue_id = self.queue_id };
            _ = rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_QUEUE_DESTROY, @intFromPtr(&q_del));
            self.queue_id = 0;
        }
        if (self.vm_id != 0) {
            var vm_del: abi.DrmAsahiVmDestroy = .{ .vm_id = self.vm_id };
            _ = rawIoctl(self.fd, abi.DRM_IOCTL_ASAHI_VM_DESTROY, @intFromPtr(&vm_del));
            self.vm_id = 0;
        }
        _ = linux.close(self.fd);
        self.fd = -1;

        if (self.active_allocs != 0 or self.active_syncobjs != 0 or self.live_binds.items.len != 0) {
            return AgxError.TeardownLeak;
        }
    }

    pub fn deinit(self: *AgxDevice) void {
        self.deinitChecked() catch {};
    }
};

test "VaArena recycles unmapped USC spans without exhaustion" {
    const alloc = std.testing.allocator;
    const page = abi.UAT_PAGE_SIZE;
    var arena: VaArena = .{
        .cursor = 0x10000_0000 + page,
        .limit = 0x10000_0000 + 256 * page, // 4 MiB tiny window
    };
    defer arena.deinit(alloc);

    // 10,000 repeated scratch-graph alloc/free cycles must never exhaust a 4 MiB window.
    for (0..10_000) |_| {
        const va = try arena.alloc(16 * page);
        try std.testing.expectEqual(@as(u64, 0x10000_0000 + page), va);
        arena.release(alloc, va, 16 * page);
    }
    try std.testing.expectEqual(@as(usize, 0), arena.free_list.items.len);

    // Out-of-order release must coalesce adjacent spans and reclaim cursor cleanly.
    const a = try arena.alloc(4 * page);
    const b = try arena.alloc(8 * page);
    const c = try arena.alloc(4 * page);
    try std.testing.expectEqual(a + 5 * page, b); // 4 pages + 1 guard page
    try std.testing.expectEqual(b + 9 * page, c); // 8 pages + 1 guard page
    arena.release(alloc, a, 4 * page);
    arena.release(alloc, c, 4 * page);
    arena.release(alloc, b, 8 * page);
    try std.testing.expectEqual(@as(u64, 0x10000_0000 + page), arena.cursor);
    try std.testing.expectEqual(@as(usize, 0), arena.free_list.items.len);
}

test "AgxDevice.deinitChecked is idempotent on quarantine" {
    const alloc = std.testing.allocator;
    var dev: AgxDevice = .{ .allocator = alloc, .fd = 0, .quarantined = true };
    try dev.live_binds.append(alloc, .{ .handle = 1, .va = 0x10000, .size = abi.UAT_PAGE_SIZE });
    try std.testing.expectError(AgxError.DeviceQuarantined, dev.deinitChecked());
    // Second teardown (e.g. armed errdefer dev.deinit()) must be a safe no-op with zero double-free.
    dev.deinit();
    try dev.deinitChecked();
}
