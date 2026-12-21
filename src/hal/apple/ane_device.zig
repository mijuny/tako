//! Zero-libc, bare-metal Apple Neural Engine (H13 / M1-family ABI 1) HAL.
//!
//! Communicates directly with `/dev/accel/accel{0,1}` (`omarchy-ane` DRM accel driver)
//! via raw Linux syscalls (`openat`, `ioctl`, `mmap`, `munmap`, `close`).
//! Supports dual-die concurrent execution (`accel0` + `accel1`), `map_mode=3` CPU-coherent
//! in-place weight streaming (zero `BO_INIT`/`BO_FREE`/DART TLB flushes between projections),
//! strict BO teardown accounting, and fail-closed quarantine on submit error.

const std = @import("std");
const linux = std.os.linux;
const capabilities = @import("../capabilities.zig");

const DRM_IOCTL_BASE: u32 = 'd';
const DRM_COMMAND_BASE: u32 = 0x40;

fn ioc(dir: u32, typ: u32, nr: u32, size: u32) u32 {
    return (dir << 30) | (size << 16) | (typ << 8) | nr;
}
fn iowr(typ: u32, nr: u32, comptime T: type) u32 {
    return ioc(3, typ, nr, @sizeOf(T));
}

pub const ANE_TILE_COUNT: usize = 32;
pub const ANE_FIFO_NID: u32 = 0x40;
pub const ANE_PAGE_SIZE: usize = 16384;
pub const ANEC_HEADER_SIZE: usize = 0x1000;

pub const DrmAneBoInit = extern struct {
    handle: u32 = 0,
    pad: u32 = 0,
    size: u64 = 0,
    offset: u64 = 0,
};

pub const DrmAneBoFree = extern struct {
    handle: u32 = 0,
    pad: u32 = 0,
};

pub const DrmAneSubmit = extern struct {
    tsk_size: u64 = 0,
    td_count: u32 = 0,
    td_size: u32 = 0,
    handles: [ANE_TILE_COUNT]u32 = [_]u32{0} ** ANE_TILE_COUNT,
    btsp_handle: u32 = 0,
    pad: u32 = 0,
};

pub const IOCTL_ANE_BO_INIT: u32 = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 0x1, DrmAneBoInit);
pub const IOCTL_ANE_BO_FREE: u32 = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 0x2, DrmAneBoFree);
pub const IOCTL_ANE_SUBMIT: u32 = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 0x3, DrmAneSubmit);

pub const DrmVersion = extern struct {
    version_major: i32 = 0,
    version_minor: i32 = 0,
    version_patchlevel: i32 = 0,
    name_len: usize = 0,
    name: ?[*]u8 = null,
    date_len: usize = 0,
    date: ?[*]u8 = null,
    desc_len: usize = 0,
    desc: ?[*]u8 = null,
};
pub const IOCTL_DRM_VERSION: u32 = iowr(DRM_IOCTL_BASE, 0x00, DrmVersion);

const FUTEX_WAIT_PRIVATE: usize = 128; // FUTEX_WAIT (0) | FUTEX_PRIVATE_FLAG (128)
const FUTEX_WAKE_PRIVATE: usize = 129; // FUTEX_WAKE (1) | FUTEX_PRIVATE_FLAG (128)

pub fn futexWait(addr: *const u32, expected: u32) void {
    _ = linux.syscall4(.futex, @intFromPtr(addr), FUTEX_WAIT_PRIVATE, expected, 0);
}

pub fn futexWakeOne(addr: *const u32) void {
    _ = linux.syscall3(.futex, @intFromPtr(addr), FUTEX_WAKE_PRIVATE, 1);
}

pub fn futexWakeAll(addr: *const u32) void {
    _ = linux.syscall3(.futex, @intFromPtr(addr), FUTEX_WAKE_PRIVATE, @intCast(std.math.maxInt(i32)));
}

pub const AnecHeader = extern struct {
    size: u64,
    td_size: u32,
    td_count: u32,
    tsk_size: u64,
    krn_size: u64,
    n_inputs: u32,
    n_outputs: u32,
    tiles: [ANE_TILE_COUNT]u32,
};

comptime {
    if (@sizeOf(DrmAneBoInit) != 24) @compileError("DrmAneBoInit ABI mismatch");
    if (@sizeOf(DrmAneBoFree) != 8) @compileError("DrmAneBoFree ABI mismatch");
    if (@sizeOf(DrmAneSubmit) != 152) @compileError("DrmAneSubmit ABI mismatch");
    if (@sizeOf(AnecHeader) != 168) @compileError("AnecHeader ABI mismatch");
}

pub const AneError = error{
    OpenFailed,
    UnsupportedAneAbi,
    DeviceQuarantined,
    BoInitFailed,
    MmapFailed,
    SubmitFailed,
    InvalidAnec,
    FileReadFailed,
};

pub const AneBo = struct {
    handle: u32 = 0,
    size: usize = 0,
    ptr: ?[*]align(ANE_PAGE_SIZE) u8 = null,

    pub fn hostBytes(self: *const AneBo) []u8 {
        return self.ptr.?[0..self.size];
    }

    pub fn hostF16(self: *const AneBo) []f16 {
        const p: [*]f16 = @ptrCast(@alignCast(self.ptr.?));
        return p[0 .. self.size / 2];
    }
};

pub const AneDevice = struct {
    fd: i32 = -1,
    active_bos: usize = 0,
    total_bytes: usize = 0,
    quarantined: bool = false,

    pub fn open(path: [*:0]const u8) AneError!AneDevice {
        const rc = linux.openat(linux.AT.FDCWD, path, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return AneError.OpenFailed;
        const fd: i32 = @intCast(rc);

        // Verify out-of-tree driver identity & ABI 1 before touching any ANE ioctl.
        var name_buf: [32]u8 = undefined;
        var ver = DrmVersion{ .name_len = name_buf.len, .name = &name_buf };
        if (linux.errno(linux.ioctl(fd, IOCTL_DRM_VERSION, @intFromPtr(&ver))) != .SUCCESS) {
            _ = linux.close(fd);
            return AneError.UnsupportedAneAbi;
        }
        const nlen = @min(ver.name_len, name_buf.len);
        if (ver.version_major != 1 or !std.mem.eql(u8, name_buf[0..nlen], "ane")) {
            _ = linux.close(fd);
            return AneError.UnsupportedAneAbi;
        }
        return .{ .fd = fd };
    }

    pub fn close(self: *AneDevice) void {
        if (self.fd >= 0) {
            _ = linux.close(self.fd);
            self.fd = -1;
        }
    }

    pub fn allocBo(self: *AneDevice, size: usize) AneError!AneBo {
        if (self.quarantined) return AneError.DeviceQuarantined;
        const aligned = (size + ANE_PAGE_SIZE - 1) & ~@as(usize, ANE_PAGE_SIZE - 1);
        var args = DrmAneBoInit{ .size = aligned };
        if (linux.errno(linux.ioctl(self.fd, IOCTL_ANE_BO_INIT, @intFromPtr(&args))) != .SUCCESS) {
            return AneError.BoInitFailed;
        }
        const mrc = linux.mmap(null, aligned, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, self.fd, @intCast(args.offset));
        if (linux.errno(mrc) != .SUCCESS) {
            var fa = DrmAneBoFree{ .handle = args.handle };
            _ = linux.ioctl(self.fd, IOCTL_ANE_BO_FREE, @intFromPtr(&fa));
            return AneError.MmapFailed;
        }
        self.active_bos += 1;
        self.total_bytes += aligned;
        return .{ .handle = args.handle, .size = aligned, .ptr = @ptrFromInt(mrc) };
    }

    pub fn freeBo(self: *AneDevice, bo: *AneBo) void {
        if (bo.handle == 0 and bo.ptr == null) return;
        // Hardware safety: never unmap, free, or drop accounting while quarantined / uncertain!
        if (self.quarantined) return;
        if (bo.ptr) |p| {
            _ = linux.munmap(p, bo.size);
        }
        if (bo.handle != 0) {
            var fa = DrmAneBoFree{ .handle = bo.handle };
            if (linux.errno(linux.ioctl(self.fd, IOCTL_ANE_BO_FREE, @intFromPtr(&fa))) == .SUCCESS) {
                self.active_bos -|= 1;
                self.total_bytes -|= bo.size;
            } else {
                self.quarantined = true;
                return;
            }
        }
        bo.* = .{};
    }
};

/// A weightless H13 matmul program template loaded onto one ANE die.
/// Multiple `cmd_bos` can be bound (e.g. ping-pong weight slots) sharing the same input/output/scratch/btsp BOs!
pub const AneTemplate = struct {
    hdr: AnecHeader,
    btsp: AneBo = .{},
    chans: [ANE_TILE_COUNT]AneBo = [_]AneBo{.{}} ** ANE_TILE_COUNT,
    /// Optional second CMD+weight BO for ping-pong weight double-buffering (channel 0).
    cmd_bo_b: AneBo = .{},
    has_ping_pong: bool = false,

    /// Load a compact weightless `.anect` template (`[168-byte AnecHeader | tsk_size bytes]`).
    pub fn initFromCompactBytes(
        dev: *AneDevice,
        bytes: []const u8,
        ping_pong: bool,
    ) AneError!AneTemplate {
        if (bytes.len < @sizeOf(AnecHeader)) return AneError.InvalidAnec;
        var hdr: AnecHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(AnecHeader)]);
        if (hdr.tsk_size == 0 or hdr.td_count == 0 or hdr.td_size < 4 or (hdr.td_size & 3) != 0 or
            hdr.td_size > ANE_PAGE_SIZE or hdr.tiles[0] == 0 or hdr.tiles[4] == 0 or hdr.tiles[5] == 0)
        {
            return AneError.InvalidAnec;
        }
        const tsk_len: usize = @intCast(hdr.tsk_size);
        if (hdr.td_size > tsk_len or @sizeOf(AnecHeader) + tsk_len != bytes.len) {
            return AneError.InvalidAnec;
        }
        const ch0_bytes: u64 = @as(u64, hdr.tiles[0]) << 14;
        const w_off: u64 = (std.math.add(u64, hdr.tsk_size, 15) catch return AneError.InvalidAnec) & ~@as(u64, 15);
        const w_end: u64 = std.math.add(u64, w_off, hdr.krn_size) catch return AneError.InvalidAnec;
        if (w_end > ch0_bytes) return AneError.InvalidAnec;
        const tsk_bytes = bytes[@sizeOf(AnecHeader)..];

        var self = AneTemplate{ .hdr = hdr, .has_ping_pong = ping_pong };
        errdefer self.deinit(dev);

        for (0..ANE_TILE_COUNT) |bdx| {
            if (hdr.tiles[bdx] != 0) {
                const sz: usize = @as(usize, hdr.tiles[bdx]) << 14;
                self.chans[bdx] = try dev.allocBo(sz);
            }
        }
        if (self.chans[0].size < w_end) return AneError.InvalidAnec;
        self.btsp = try dev.allocBo(ANE_PAGE_SIZE);
        @memcpy(self.chans[0].ptr.?[0..tsk_len], tsk_bytes);
        @memcpy(self.btsp.ptr.?[0..hdr.td_size], tsk_bytes[0..hdr.td_size]);
        const hdr0_ptr: *align(1) u32 = @ptrCast(self.btsp.ptr.?);
        hdr0_ptr.* = (hdr0_ptr.* & 0x0f00ffff) | ((ANE_FIFO_NID & 0xff) << 16);

        if (ping_pong) {
            self.cmd_bo_b = try dev.allocBo(@intCast(ch0_bytes));
            @memcpy(self.cmd_bo_b.ptr.?[0..tsk_len], tsk_bytes);
        }
        return self;
    }

    pub fn initFromFile(
        dev: *AneDevice,
        alloc: std.mem.Allocator,
        anec_path: [*:0]const u8,
        ping_pong: bool,
    ) !AneTemplate {
        const fd_rc = linux.openat(linux.AT.FDCWD, anec_path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(fd_rc) != .SUCCESS) return AneError.FileReadFailed;
        const fd: i32 = @intCast(fd_rc);
        defer _ = linux.close(fd);

        var hdr_buf: [ANEC_HEADER_SIZE]u8 = undefined;
        var off: usize = 0;
        while (off < ANEC_HEADER_SIZE) {
            const n = linux.read(fd, hdr_buf[off..].ptr, ANEC_HEADER_SIZE - off);
            if (linux.errno(n) != .SUCCESS or n == 0) return AneError.InvalidAnec;
            off += n;
        }
        var hdr: AnecHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), hdr_buf[0..@sizeOf(AnecHeader)]);
        if (hdr.tsk_size == 0 or hdr.tsk_size > 1024 * 1024) return AneError.InvalidAnec;

        const tsk_len: usize = @intCast(hdr.tsk_size);
        const compact = try alloc.alloc(u8, @sizeOf(AnecHeader) + tsk_len);
        defer alloc.free(compact);
        @memcpy(compact[0..@sizeOf(AnecHeader)], hdr_buf[0..@sizeOf(AnecHeader)]);
        var toff: usize = 0;
        while (toff < tsk_len) {
            const n = linux.read(fd, compact[@sizeOf(AnecHeader) + toff ..].ptr, tsk_len - toff);
            if (linux.errno(n) != .SUCCESS or n == 0) return AneError.InvalidAnec;
            toff += n;
        }
        return try initFromCompactBytes(dev, compact, ping_pong);
    }

    pub fn deinit(self: *AneTemplate, dev: *AneDevice) void {
        dev.freeBo(&self.cmd_bo_b);
        dev.freeBo(&self.btsp);
        for (&self.chans) |*c| dev.freeBo(c);
    }

    /// Verify this template's weight, input, and output BOs are large enough for `(m, k, n)` FP16 GEMM.
    /// Must be called before any fixed-size weight packing or activation staging on external `.anec` files.
    pub fn validateGeometry(self: *const AneTemplate, m: usize, k: usize, n: usize) AneError!void {
        const w_elems = std.math.mul(usize, k, n) catch return AneError.InvalidAnec;
        const w_bytes = std.math.mul(u64, w_elems, 2) catch return AneError.InvalidAnec;
        const in_elems = std.math.mul(usize, m, k) catch return AneError.InvalidAnec;
        const out_elems = std.math.mul(usize, m, n) catch return AneError.InvalidAnec;
        const w_off: u64 = (std.math.add(u64, self.hdr.tsk_size, 15) catch return AneError.InvalidAnec) & ~@as(u64, 15);
        const w_end: u64 = std.math.add(u64, w_off, w_bytes) catch return AneError.InvalidAnec;
        if (self.chans[0].size < w_end) return AneError.InvalidAnec;
        if (self.has_ping_pong and self.cmd_bo_b.size < w_end) return AneError.InvalidAnec;
        if (self.weightSlice(0).len < w_elems) return AneError.InvalidAnec;
        if (self.has_ping_pong and self.weightSlice(1).len < w_elems) return AneError.InvalidAnec;
        if (self.chans[5].size / 2 < in_elems or self.inputF16().len < in_elems) return AneError.InvalidAnec;
        if (self.chans[4].size / 2 < out_elems or self.outputF16().len < out_elems) return AneError.InvalidAnec;
    }

    /// Zero all non-program data/activation channels (scratch, output, input) on a healthy die.
    pub fn scrubDataChannels(self: *const AneTemplate, dev: *const AneDevice) void {
        if (dev.quarantined) return;
        for (1..ANE_TILE_COUNT) |bdx| {
            if (self.chans[bdx].ptr) |p| {
                std.crypto.secureZero(u8, p[0..self.chans[bdx].size]);
            }
        }
    }

    pub fn weightSlice(self: *const AneTemplate, slot: u1) []u16 {
        const bo = if (slot == 1 and self.has_ping_pong) &self.cmd_bo_b else &self.chans[0];
        const off: usize = (@as(usize, @intCast(self.hdr.tsk_size)) + 15) & ~@as(usize, 15);
        const p: [*]u16 = @ptrCast(@alignCast(bo.ptr.? + off));
        return p[0..@intCast(self.hdr.krn_size / 2)];
    }

    pub fn inputF16(self: *const AneTemplate) []f16 {
        return self.chans[5].hostF16();
    }

    pub fn outputF16(self: *const AneTemplate) []f16 {
        return self.chans[4].hostF16();
    }

    pub fn submit(self: *const AneTemplate, dev: *AneDevice, slot: u1) AneError!void {
        const handle = if (slot == 1 and self.has_ping_pong) self.cmd_bo_b.handle else self.chans[0].handle;
        return self.submitWithCmdBo(dev, handle);
    }

    /// Typed owner-validated resident channel-0 command+weight BO for zero-copy dispatch.
    pub const ResidentCmdBo = struct {
        bo: AneBo = .{},
        owner_fd: linux.fd_t = -1,
        tsk_size: u64 = 0,
        krn_size: u64 = 0,
        td_count: u32 = 0,

        pub fn isValid(self: *const ResidentCmdBo) bool {
            return self.bo.handle != 0 and self.bo.ptr != null;
        }
    };

    /// Allocate a standalone channel-0 command+weight BO (`[tsk_bytes | FP16 weights]`)
    /// for zero-copy resident per-layer weight dispatch via `submitWithResidentCmdBo`.
    pub fn allocResidentCmdBo(self: *const AneTemplate, dev: *AneDevice) AneError!ResidentCmdBo {
        const ch0_bytes: usize = @as(usize, self.hdr.tiles[0]) << 14;
        const tsk_len: usize = @intCast(self.hdr.tsk_size);
        const w_off: usize = (tsk_len + 15) & ~@as(usize, 15);
        const krn_len: usize = @intCast(self.hdr.krn_size);
        if (w_off + krn_len > ch0_bytes or (krn_len & 1) != 0) return AneError.InvalidAnec;
        const bo = try dev.allocBo(ch0_bytes);
        @memcpy(bo.ptr.?[0..tsk_len], self.chans[0].ptr.?[0..tsk_len]);
        return .{
            .bo = bo,
            .owner_fd = dev.fd,
            .tsk_size = self.hdr.tsk_size,
            .krn_size = self.hdr.krn_size,
            .td_count = self.hdr.td_count,
        };
    }

    pub fn freeResidentCmdBo(dev: *AneDevice, rbo: *ResidentCmdBo) void {
        if (rbo.bo.handle != 0) {
            dev.freeBo(&rbo.bo);
        }
        rbo.* = .{};
    }

    pub fn residentWeightSlice(self: *const AneTemplate, dev: *const AneDevice, rbo: *const ResidentCmdBo) AneError![]u16 {
        if (!rbo.isValid()) return AneError.InvalidAnec;
        if (rbo.owner_fd != dev.fd or rbo.tsk_size != self.hdr.tsk_size or rbo.krn_size != self.hdr.krn_size or rbo.td_count != self.hdr.td_count) {
            return AneError.InvalidAnec;
        }
        const off: usize = (@as(usize, @intCast(self.hdr.tsk_size)) + 15) & ~@as(usize, 15);
        const krn_len: usize = @intCast(self.hdr.krn_size);
        if (off + krn_len > rbo.bo.size) return AneError.InvalidAnec;
        const p: [*]u16 = @ptrCast(@alignCast(rbo.bo.ptr.? + off));
        return p[0 .. krn_len / 2];
    }

    pub fn submitWithResidentCmdBo(self: *const AneTemplate, dev: *AneDevice, rbo: *const ResidentCmdBo) AneError!void {
        if (!rbo.isValid() or rbo.owner_fd != dev.fd or rbo.tsk_size != self.hdr.tsk_size or rbo.krn_size != self.hdr.krn_size or rbo.td_count != self.hdr.td_count) {
            return AneError.InvalidAnec;
        }
        const off: usize = (@as(usize, @intCast(self.hdr.tsk_size)) + 15) & ~@as(usize, 15);
        if (off + @as(usize, @intCast(self.hdr.krn_size)) > rbo.bo.size) return AneError.InvalidAnec;
        return self.submitWithCmdBo(dev, rbo.bo.handle);
    }

    pub fn submitWithCmdBo(self: *const AneTemplate, dev: *AneDevice, cmd_handle: u32) AneError!void {
        if (dev.quarantined) return AneError.DeviceQuarantined;
        var args = DrmAneSubmit{
            .tsk_size = self.hdr.tsk_size,
            .td_count = self.hdr.td_count,
            .td_size = self.hdr.td_size,
            .btsp_handle = self.btsp.handle,
        };
        for (0..ANE_TILE_COUNT) |bdx| {
            if (self.hdr.tiles[bdx] != 0) args.handles[bdx] = self.chans[bdx].handle;
        }
        args.handles[0] = cmd_handle;
        capabilities.cpuStoreFence();
        if (linux.errno(linux.ioctl(dev.fd, IOCTL_ANE_SUBMIT, @intFromPtr(&args))) != .SUCCESS) {
            dev.quarantined = true;
            return AneError.SubmitFailed;
        }
    }
};

const ane_neon = @import("ane_neon.zig");
pub const buildFp8Lut = ane_neon.buildFp8Lut;
pub const Fp8Slice = ane_neon.Fp8Slice;
pub const PackSpec = ane_neon.PackSpec;
pub const AneNeonPool = ane_neon.AneNeonPool;

/// Dual-ANE concurrent submit helper (1 futex-parked worker thread for die1 while caller drives die0).
pub const DualSubmitter = struct {
    const HOT_SPIN_ITERS: usize = 250_000;
    dev0: *AneDevice = undefined,
    dev1: *AneDevice = undefined,
    t0: *const AneTemplate = undefined,
    t1: *const AneTemplate = undefined,
    slot: u1 = 0,
    err1: ?AneError = null,
    gen: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
    hot: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    worker_sleeping: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
    done: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
    caller_sleeping: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    th: std.Thread = undefined,
    started: bool = false,

    pub fn init(self: *DualSubmitter, dev0: *AneDevice, dev1: *AneDevice) !void {
        self.dev0 = dev0;
        self.dev1 = dev1;
        self.gen.store(0, .release);
        self.done.store(0, .release);
        self.stop.store(0, .release);
        self.hot.store(0, .release);
        self.worker_sleeping.store(0, .release);
        self.caller_sleeping.store(0, .release);
        self.th = try std.Thread.spawn(.{}, DualSubmitter.worker, .{self});
        self.started = true;
    }

    pub fn setHot(self: *DualSubmitter, is_hot: bool) void {
        self.hot.store(if (is_hot) 1 else 0, .release);
    }

    pub fn deinit(self: *DualSubmitter) void {
        if (!self.started) return;
        self.hot.store(0, .release);
        self.stop.store(1, .release);
        _ = self.gen.fetchAdd(1, .acq_rel);
        futexWakeAll(&self.gen.raw);
        self.th.join();
        self.started = false;
    }

    fn worker(self: *DualSubmitter) void {
        var last_gen: u32 = 0;
        while (true) {
            var g = self.gen.load(.acquire);
            var spin: usize = 0;
            while (g == last_gen) {
                if (self.stop.load(.acquire) != 0) return;
                if (self.hot.load(.monotonic) != 0 and spin < HOT_SPIN_ITERS) {
                    std.atomic.spinLoopHint();
                    spin += 1;
                } else {
                    self.worker_sleeping.store(1, .seq_cst);
                    g = self.gen.load(.seq_cst);
                    if (g == last_gen and self.stop.load(.seq_cst) == 0) {
                        futexWait(&self.gen.raw, last_gen);
                    }
                    self.worker_sleeping.store(0, .release);
                    spin = 0;
                }
                g = self.gen.load(.acquire);
            }
            if (self.stop.load(.acquire) != 0) return;
            last_gen = g;
            self.err1 = if (self.t1.submit(self.dev1, self.slot)) |_| null else |e| e;
            self.done.store(1, .seq_cst);
            if (self.caller_sleeping.load(.seq_cst) != 0) {
                futexWakeAll(&self.done.raw);
            }
        }
    }

    /// Execute `t0` on accel0 and `t1` on accel1 concurrently and wait for both!
    pub fn execDual(self: *DualSubmitter, t0: *const AneTemplate, t1: *const AneTemplate, slot: u1) AneError!void {
        self.t0 = t0;
        self.t1 = t1;
        self.slot = slot;
        self.err1 = null;
        self.done.store(0, .release);
        _ = self.gen.fetchAdd(1, .seq_cst);
        if (self.worker_sleeping.load(.seq_cst) != 0) {
            futexWakeAll(&self.gen.raw);
        }
        const r0 = t0.submit(self.dev0, slot);
        var spin: usize = 0;
        while (self.done.load(.acquire) == 0) {
            if (self.hot.load(.monotonic) != 0 and spin < HOT_SPIN_ITERS) {
                std.atomic.spinLoopHint();
                spin += 1;
            } else {
                self.caller_sleeping.store(1, .seq_cst);
                if (self.done.load(.seq_cst) == 0) futexWait(&self.done.raw, 0);
                self.caller_sleeping.store(0, .release);
                spin = 0;
            }
        }
        try r0;
        if (self.err1) |e| return e;
    }
};

test "ANE ABI struct sizes" {
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(DrmAneBoInit));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(DrmAneBoFree));
    try std.testing.expectEqual(@as(usize, 152), @sizeOf(DrmAneSubmit));
    try std.testing.expectEqual(@as(usize, 168), @sizeOf(AnecHeader));
}

test {
    _ = ane_neon;
}
