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

fn futexWait(addr: *const u32, expected: u32) void {
    _ = linux.syscall4(.futex, @intFromPtr(addr), FUTEX_WAIT_PRIVATE, expected, 0);
}

fn futexWakeAll(addr: *const u32) void {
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

/// FP8 E4M3FN (OCP) -> f32 exact lookup table (256 entries).
pub fn buildFp8Lut() [256]f32 {
    var lut: [256]f32 = undefined;
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        const sign: f32 = if ((b & 0x80) != 0) -1.0 else 1.0;
        const exp: i32 = @intCast((b >> 3) & 0xF);
        const mant: f32 = @floatFromInt(b & 0x7);
        if (exp == 0) {
            lut[i] = sign * (mant / 8.0) * @as(f32, 1.0 / 64.0);
        } else if (exp == 15 and (b & 7) == 7) {
            lut[i] = 0.0;
        } else {
            lut[i] = sign * (1.0 + mant / 8.0) * std.math.scalbn(@as(f32, 1.0), exp - 7);
        }
    }
    return lut;
}

/// Source descriptor for packing a contiguous or concatenated N-slice of Block-32 FP8 weights.
pub const Fp8Slice = struct {
    fp8: [*]const u8,
    ue8m0: [*]const u8,
    row_start: usize, // First output row in this tensor
    row_count: usize, // Number of output rows contributed
    full_k: usize, // Full K stride of source tensor (e.g. 3072 or 4096)
};

pub const PackSpec = struct {
    slices: [2]Fp8Slice = undefined,
    num_slices: usize = 0,
    k_offset: usize = 0, // Starting K offset (e.g. 0 or 2048)
    k_len: usize = 2048, // Tile K (2048 or 1024)
    n_total: usize = 0, // Sum of row_count (must be multiple of 16, and of 512 when k_len=1024)
    dst0: []u16 = &.{},
    dst1: []u16 = &.{},
};

/// Persistent spin+futex worker pool for NEON weight packing & activation conversion.
/// Hot mode (`setHot(true)`): zero futex syscalls (`<0.3 us` wakeup), 128B cache-line separated atomics.
/// Idle mode (`setHot(false)`): workers park immediately in `futexWait` (`0.00%` idle CPU).
pub const AneNeonPool = struct {
    pub const MAX_THREADS: usize = 16;
    const HOT_SPIN_ITERS: usize = 250_000;

    const OpKind = enum { pack_fp8, stage_x, stage_wo, merge_bf16, merge_sqrelu, copy_sh_w2, wide_write_read_norm };

    const StageWoSpec = struct {
        src_bf16: [*]const u16, // [1024, full_k]
        tok_base: usize, // 0 or 512
        full_k: usize, // 1536 (padded -> 2048) or 4096 (2048 + 2048)
        dst0_k0: [*]f16, // [256, 2048]
        dst1_k0: [*]f16, // [256, 2048]
        dst0_k1: ?[*]f16 = null, // [256, 2048] when full_k == 4096
        dst1_k1: ?[*]f16 = null,
    };

    const WideWriteReadNormSpec = struct {
        streams: [*]u16, // [n_tokens, 3, 3072] BF16 (read + updated in place)
        attn_out: [*]const u16, // [n_tokens, 3072] BF16
        norm_w: [*]const u16, // [3072] BF16
        x_norm_out: [*]u16, // [n_tokens, 3072] BF16
        w: [3]f32,
        ret: [3]f32,
        r: [3]f32,
        eps: f32,
        n_tokens: usize,
    };

    const CopyShW2Spec = struct {
        out0: [*]const f16, // 256 * 3072
        out1: [*]const f16,
        part0_d0: [*]f16,
        part0_d1: [*]f16,
        tmp_k1_d0: [*]const f16, // 256 * 2048
        tmp_k1_d1: [*]const f16,
        in_d0: [*]f16,
        in_d1: [*]f16,
    };

    const StageXSpec = struct {
        src_bf16: [*]const u16, // [1024, full_k]
        tok_base: usize, // 0 or 512 (processes 512 tokens: 256 -> die0, 256 -> die1)
        full_k: usize, // 3072
        dst0_k2: [*]f16, // [256, 2048]
        dst1_k2: [*]f16, // [256, 2048]
        dst0_k1: [*]f16, // [256, 1024]
        dst1_k1: [*]f16, // [256, 1024]
    };

    const MergeOutTarget = struct {
        dst_bf16: [*]u16, // [1024, tensor_n]
        tensor_n: usize, // Full N stride of target tensor (e.g. 3072, 9216, 4608, 1536)
        col_dst_off: usize, // Column offset inside target tensor
        col_count: usize, // Number of columns from this chunk
    };

    const MergeBf16Spec = struct {
        src0_a: [*]const f16, // die0 partial A [256, n_total]
        src0_b: ?[*]const f16 = null, // optional die0 partial B [256, n_total]
        src1_a: [*]const f16, // die1 partial A [256, n_total]
        src1_b: ?[*]const f16 = null, // optional die1 partial B [256, n_total]
        tok_base: usize, // 0 or 512
        n_total: usize,
        targets: [2]MergeOutTarget = undefined,
        num_targets: usize = 0,
    };

    const MergeSqReluSpec = struct {
        src0_a: [*]const f16, // die0 sh_w1 K0..2047 [256, 4096]
        src0_b: [*]const f16, // die0 sh_w1 K2048..3071 [256, 4096]
        src1_a: [*]const f16,
        src1_b: [*]const f16,
        dst0_k0: [*]f16, // die0 sh_w2 input K0..2047 [256, 2048]
        dst0_k1: [*]f16, // die0 sh_w2 input K2048..4095 [256, 2048]
        dst1_k0: [*]f16,
        dst1_k1: [*]f16,
    };

    nt: usize = MAX_THREADS,
    lut: [256]f32 = undefined,
    op: OpKind = .pack_fp8,
    pack_spec: PackSpec = .{},
    stage_spec: StageXSpec = undefined,
    stage_wo_spec: StageWoSpec = undefined,
    merge_spec: MergeBf16Spec = undefined,
    sqrelu_spec: MergeSqReluSpec = undefined,
    copy_sh_spec: CopyShW2Spec = undefined,
    wwrn_spec: WideWriteReadNormSpec = undefined,
    max_abs_per_t: [MAX_THREADS]f32 = [_]f32{0} ** MAX_THREADS,
    nonfinite_per_t: [MAX_THREADS]u32 = [_]u32{0} ** MAX_THREADS,
    // Separate 128B cache lines (Apple Silicon L1D line size = 128B) to prevent false sharing!
    gen: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
    hot: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    workers_sleeping: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
    done: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
    caller_sleeping: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    threads: [MAX_THREADS]std.Thread = undefined,
    started: bool = false,

    pub fn init(self: *AneNeonPool, nt: usize) !void {
        self.nt = @min(nt, MAX_THREADS);
        self.lut = buildFp8Lut();
        self.gen.store(0, .release);
        self.done.store(0, .release);
        self.stop.store(0, .release);
        self.hot.store(0, .release);
        self.workers_sleeping.store(0, .release);
        self.caller_sleeping.store(0, .release);
        var spawned: usize = 0;
        errdefer {
            self.hot.store(0, .release);
            self.stop.store(1, .release);
            _ = self.gen.fetchAdd(1, .seq_cst);
            futexWakeAll(&self.gen.raw);
            for (0..spawned) |j| self.threads[j].join();
        }
        for (0..self.nt) |i| {
            self.threads[i] = try std.Thread.spawn(.{}, AneNeonPool.worker, .{ self, i });
            spawned += 1;
        }
        self.started = true;
    }

    pub fn setHot(self: *AneNeonPool, is_hot: bool) void {
        self.hot.store(if (is_hot) 1 else 0, .release);
    }

    pub fn deinit(self: *AneNeonPool) void {
        if (!self.started) return;
        self.hot.store(0, .release);
        self.stop.store(1, .release);
        _ = self.gen.fetchAdd(1, .acq_rel);
        futexWakeAll(&self.gen.raw);
        for (0..self.nt) |i| self.threads[i].join();
        self.started = false;
    }

    pub const OpResult = struct { max_abs: f32, non_finite: u32 };

    pub fn startOp(self: *AneNeonPool, op: OpKind) void {
        self.op = op;
        self.done.store(0, .release);
        _ = self.gen.fetchAdd(1, .seq_cst);
        if (self.workers_sleeping.load(.seq_cst) != 0) {
            futexWakeAll(&self.gen.raw);
        }
    }

    pub fn waitOp(self: *AneNeonPool) OpResult {
        var spin: usize = 0;
        while (self.done.load(.acquire) < self.nt) {
            if (self.hot.load(.monotonic) != 0 and spin < HOT_SPIN_ITERS) {
                std.atomic.spinLoopHint();
                spin += 1;
            } else {
                self.caller_sleeping.store(1, .seq_cst);
                const cur = self.done.load(.seq_cst);
                if (cur < self.nt) futexWait(&self.done.raw, cur);
                self.caller_sleeping.store(0, .release);
                spin = 0;
            }
        }
        var ma: f32 = 0;
        var nf: u32 = 0;
        for (0..self.nt) |i| {
            if (self.max_abs_per_t[i] > ma) ma = self.max_abs_per_t[i];
            nf += self.nonfinite_per_t[i];
        }
        return .{ .max_abs = ma, .non_finite = nf };
    }

    fn dispatch(self: *AneNeonPool, op: OpKind) OpResult {
        self.startOp(op);
        return self.waitOp();
    }

    pub fn startPackFp8(self: *AneNeonPool, spec: PackSpec) void {
        self.pack_spec = spec;
        self.startOp(.pack_fp8);
    }

    pub fn packFp8(self: *AneNeonPool, spec: PackSpec) void {
        self.startPackFp8(spec);
        _ = self.waitOp();
    }

    pub fn stageX(self: *AneNeonPool, spec: StageXSpec) f32 {
        self.stage_spec = spec;
        return self.dispatch(.stage_x).max_abs;
    }

    pub fn stageWo(self: *AneNeonPool, spec: StageWoSpec) f32 {
        self.stage_wo_spec = spec;
        return self.dispatch(.stage_wo).max_abs;
    }

    pub fn wideWriteReadNorm(self: *AneNeonPool, spec: WideWriteReadNormSpec) void {
        self.wwrn_spec = spec;
        _ = self.dispatch(.wide_write_read_norm);
    }

    pub fn mergeBf16(self: *AneNeonPool, spec: MergeBf16Spec) OpResult {
        self.merge_spec = spec;
        return self.dispatch(.merge_bf16);
    }

    pub fn mergeSqRelu(self: *AneNeonPool, spec: MergeSqReluSpec) OpResult {
        self.sqrelu_spec = spec;
        return self.dispatch(.merge_sqrelu);
    }

    pub fn copyShW2(self: *AneNeonPool, spec: CopyShW2Spec) void {
        self.copy_sh_spec = spec;
        _ = self.dispatch(.copy_sh_w2);
    }

    inline fn bf16ToF32(b: u16) f32 {
        return @bitCast(@as(u32, b) << 16);
    }

    inline fn f32ToBf16Rne(x: f32) u16 {
        const u: u32 = @bitCast(x);
        const lsb = (u >> 16) & 1;
        return @intCast((u +% (0x7fff + lsb)) >> 16);
    }

    /// Pure-SIMD `@Vector(8, f32)` fast exact `tanh(x)` for `x >= 0` (`max_err < 1.6e-6`, 600x better than FP16).
    pub inline fn fastTanhNonNegVec8(x: @Vector(8, f32)) @Vector(8, f32) {
        const ten: @Vector(8, f32) = @splat(10.0);
        const xc = @min(x, ten);
        const y = xc * @as(@Vector(8, f32), @splat(-2.0));
        const k = @floor(y * @as(@Vector(8, f32), @splat(1.4426950408889634)) + @as(@Vector(8, f32), @splat(0.5)));
        const r = y - k * @as(@Vector(8, f32), @splat(0.6931471805599453));
        const one: @Vector(8, f32) = @splat(1.0);
        var p: @Vector(8, f32) = @splat(1.0 / 120.0);
        p = p * r + @as(@Vector(8, f32), @splat(1.0 / 24.0));
        p = p * r + @as(@Vector(8, f32), @splat(1.0 / 6.0));
        p = p * r + @as(@Vector(8, f32), @splat(0.5));
        p = p * r + one;
        p = p * r + one;
        const ki: @Vector(8, i32) = @intFromFloat(k);
        const exp_bits: @Vector(8, u32) = @as(@Vector(8, u32), @intCast(ki + @as(@Vector(8, i32), @splat(127)))) << @splat(23);
        const exp2k: @Vector(8, f32) = @bitCast(exp_bits);
        const e = p * exp2k;
        return (one - e) / (one + e);
    }

    fn worker(self: *AneNeonPool, tid: usize) void {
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
                    _ = self.workers_sleeping.fetchAdd(1, .seq_cst);
                    g = self.gen.load(.seq_cst);
                    if (g == last_gen and self.stop.load(.seq_cst) == 0) {
                        futexWait(&self.gen.raw, last_gen);
                    }
                    _ = self.workers_sleeping.fetchSub(1, .release);
                    spin = 0;
                }
                g = self.gen.load(.acquire);
            }
            if (self.stop.load(.acquire) != 0) return;
            last_gen = g;
            var local_max: f32 = 0;
            var local_nf: u32 = 0;

            switch (self.op) {
                .pack_fp8 => {
                    const sp = self.pack_spec;
                    const planes = sp.n_total / 16;
                    const ps = (planes * tid) / self.nt;
                    const pe = (planes * (tid + 1)) / self.nt;
                    const k_len = sp.k_len;
                    const k_off = sp.k_offset;
                    const sub_planes: usize = 65536 / (k_len * 32); // 1 for K=2048, 2 for K=1024
                    const tile_planes: usize = 16 * sub_planes;
                    const bpr_tile = k_len / 32;
                    const lut = &self.lut;

                    for (ps..pe) |pl| {
                        const col_base = pl * 16;
                        // Determine which source Fp8Slice owns this 16-row plane (slice row counts are multiples of 16)
                        var src_s: Fp8Slice = sp.slices[0];
                        var local_row: usize = col_base;
                        if (sp.num_slices > 1 and col_base >= sp.slices[0].row_count) {
                            src_s = sp.slices[1];
                            local_row = col_base - sp.slices[0].row_count;
                        }
                        const r0 = src_s.row_start + local_row;
                        const full_k = src_s.full_k;
                        const full_bpr = full_k / 32;
                        const blk_off = k_off / 32;

                        const dst_pl: usize = if (sub_planes > 1) blk_dp: {
                            const loc = pl % tile_planes;
                            break :blk_dp (pl / tile_planes) * tile_planes + (loc % 16) * sub_planes + (loc / 16);
                        } else pl;
                        const dst_base = dst_pl * k_len * 16;

                        const bpr_valid = @min(bpr_tile, (full_k -| k_off) / 32);
                        for (0..bpr_valid) |blk| {
                            const k0 = k_off + blk * 32;
                            var scales: @Vector(16, f32) = undefined;
                            inline for (0..16) |r| {
                                const e: i32 = @as(i32, src_s.ue8m0[(r0 + r) * full_bpr + blk_off + blk]) - 127;
                                scales[r] = @bitCast(@as(u32, @intCast(@max(1, @min(254, e + 127)))) << 23);
                            }
                            for (0..32) |kk| {
                                const k_src = k0 + kk;
                                const k_dst = blk * 32 + kk;
                                var vf: @Vector(16, f32) = undefined;
                                inline for (0..16) |r| {
                                    vf[r] = lut[src_s.fp8[(r0 + r) * full_k + k_src]];
                                }
                                const vh: @Vector(16, f16) = @floatCast(vf * scales);
                                const vu: @Vector(16, u16) = @bitCast(vh);
                                const d0: *[16]u16 = @ptrCast(sp.dst0.ptr + dst_base + k_dst * 16);
                                const d1: *[16]u16 = @ptrCast(sp.dst1.ptr + dst_base + k_dst * 16);
                                d0.* = vu;
                                d1.* = vu;
                            }
                        }
                        if (bpr_valid < bpr_tile) {
                            const pad_off = dst_base + bpr_valid * 32 * 16;
                            const pad_len = (bpr_tile - bpr_valid) * 32 * 16;
                            @memset(sp.dst0[pad_off .. pad_off + pad_len], 0);
                            @memset(sp.dst1[pad_off .. pad_off + pad_len], 0);
                        }
                    }
                },
                .stage_wo => {
                    const sp = self.stage_wo_spec;
                    const rs = (256 * tid) / self.nt;
                    const re = (256 * (tid + 1)) / self.nt;
                    const k0_valid = @min(sp.full_k, 2048);
                    for (rs..re) |r| {
                        inline for (0..2) |die| {
                            const tok = sp.tok_base + die * 256 + r;
                            const src = sp.src_bf16 + tok * sp.full_k;
                            const d0 = (if (die == 0) sp.dst0_k0 else sp.dst1_k0) + r * 2048;
                            var k: usize = 0;
                            while (k < k0_valid) : (k += 8) {
                                const vb: @Vector(8, u16) = (src + k)[0..8].*;
                                const vf: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), vb) << @splat(16));
                                const ma = @reduce(.Max, @abs(vf));
                                if (ma > local_max) local_max = ma;
                                (d0 + k)[0..8].* = @as(@Vector(8, f16), @floatCast(vf));
                            }
                            if (k0_valid < 2048) {
                                @memset(d0[k0_valid..2048], @as(f16, 0.0));
                            }
                            if (sp.full_k > 2048) {
                                const d1 = (if (die == 0) sp.dst0_k1.? else sp.dst1_k1.?) + r * 2048;
                                const k1_valid = @min(sp.full_k - 2048, 2048);
                                k = 0;
                                while (k < k1_valid) : (k += 8) {
                                    const vb: @Vector(8, u16) = (src + 2048 + k)[0..8].*;
                                    const vf: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), vb) << @splat(16));
                                    const ma = @reduce(.Max, @abs(vf));
                                    if (ma > local_max) local_max = ma;
                                    (d1 + k)[0..8].* = @as(@Vector(8, f16), @floatCast(vf));
                                }
                                if (k1_valid < 2048) {
                                    @memset(d1[k1_valid..2048], @as(f16, 0.0));
                                }
                            }
                        }
                    }
                },
                .stage_x => {
                    const sp = self.stage_spec;
                    const rs = (256 * tid) / self.nt;
                    const re = (256 * (tid + 1)) / self.nt;
                    for (rs..re) |r| {
                        // Die 0 token = tok_base + r, Die 1 token = tok_base + 256 + r
                        inline for (0..2) |die| {
                            const tok = sp.tok_base + die * 256 + r;
                            const src = sp.src_bf16 + tok * sp.full_k;
                            const d2 = (if (die == 0) sp.dst0_k2 else sp.dst1_k2) + r * 2048;
                            const d1 = (if (die == 0) sp.dst0_k1 else sp.dst1_k1) + r * 1024;
                            var k: usize = 0;
                            while (k < 2048) : (k += 8) {
                                const vb: @Vector(8, u16) = (src + k)[0..8].*;
                                const vu32: @Vector(8, u32) = @as(@Vector(8, u32), vb) << @splat(16);
                                const vf: @Vector(8, f32) = @bitCast(vu32);
                                const ma = @reduce(.Max, @abs(vf));
                                if (ma > local_max) local_max = ma;
                                const vh: @Vector(8, f16) = @floatCast(vf);
                                (d2 + k)[0..8].* = vh;
                            }
                            k = 0;
                            while (k < 1024) : (k += 8) {
                                const vb: @Vector(8, u16) = (src + 2048 + k)[0..8].*;
                                const vu32: @Vector(8, u32) = @as(@Vector(8, u32), vb) << @splat(16);
                                const vf: @Vector(8, f32) = @bitCast(vu32);
                                const ma = @reduce(.Max, @abs(vf));
                                if (ma > local_max) local_max = ma;
                                const vh: @Vector(8, f16) = @floatCast(vf);
                                (d1 + k)[0..8].* = vh;
                            }
                        }
                    }
                },
                .merge_bf16 => {
                    const sp = self.merge_spec;
                    const rs = (256 * tid) / self.nt;
                    const re = (256 * (tid + 1)) / self.nt;
                    const has_b = (sp.src0_b != null and sp.src1_b != null);
                    for (rs..re) |r| {
                        inline for (0..2) |die| {
                            const tok = sp.tok_base + die * 256 + r;
                            const sa = (if (die == 0) sp.src0_a else sp.src1_a) + r * sp.n_total;
                            const sb: ?[*]const f16 = if (has_b) (if (die == 0) sp.src0_b.? else sp.src1_b.?) + r * sp.n_total else null;
                            var c_off: usize = 0;
                            for (0..sp.num_targets) |ti| {
                                const tgt = sp.targets[ti];
                                const dst = tgt.dst_bf16 + tok * tgt.tensor_n + tgt.col_dst_off;
                                var c: usize = 0;
                                const exp_mask: @Vector(8, u32) = @splat(0x7f800000);
                                const one_u32: @Vector(8, u32) = @splat(1);
                                const bias_u32: @Vector(8, u32) = @splat(0x7fff);
                                while (c < tgt.col_count) : (c += 8) {
                                    const ha: @Vector(8, f16) = (sa + c_off + c)[0..8].*;
                                    const va: @Vector(8, f32) = @floatCast(ha);
                                    var ma = @reduce(.Max, @abs(va));
                                    const vs = if (sb) |sbp| blk_add: {
                                        const hb: @Vector(8, f16) = (sbp + c_off + c)[0..8].*;
                                        const vb: @Vector(8, f32) = @floatCast(hb);
                                        ma = @max(ma, @reduce(.Max, @abs(vb)));
                                        break :blk_add va + vb;
                                    } else va;
                                    ma = @max(ma, @reduce(.Max, @abs(vs)));
                                    if (ma > local_max) local_max = ma;
                                    const vu: @Vector(8, u32) = @bitCast(vs);
                                    if (@reduce(.Or, (vu & exp_mask) == exp_mask)) local_nf += 1;
                                    const lsb = (vu >> @splat(16)) & one_u32;
                                    const rounded = vu +% (bias_u32 +% lsb);
                                    const vb16: @Vector(8, u16) = @truncate(rounded >> @splat(16));
                                    (dst + c)[0..8].* = vb16;
                                }
                                c_off += tgt.col_count;
                            }
                        }
                    }
                },
                .merge_sqrelu => {
                    const sp = self.sqrelu_spec;
                    const rs = (256 * tid) / self.nt;
                    const re = (256 * (tid + 1)) / self.nt;
                    const zero_v: @Vector(8, f32) = @splat(0.0);
                    const inv16: @Vector(8, f32) = @splat(1.0 / 16.0);
                    const c16: @Vector(8, f32) = @splat(16.0);
                    const exp_mask: @Vector(8, u32) = @splat(0x7f800000);
                    for (rs..re) |r| {
                        inline for (0..2) |die| {
                            const sa = (if (die == 0) sp.src0_a else sp.src1_a) + r * 4096;
                            const sb = (if (die == 0) sp.src0_b else sp.src1_b) + r * 4096;
                            const d0 = (if (die == 0) sp.dst0_k0 else sp.dst1_k0) + r * 2048;
                            const d1 = (if (die == 0) sp.dst0_k1 else sp.dst1_k1) + r * 2048;
                            inline for (0..2) |half_k| {
                                const src_off: usize = half_k * 2048;
                                const dst = if (half_k == 0) d0 else d1;
                                var c: usize = 0;
                                while (c < 2048) : (c += 8) {
                                    const ha: @Vector(8, f16) = (sa + src_off + c)[0..8].*;
                                    const hb: @Vector(8, f16) = (sb + src_off + c)[0..8].*;
                                    const va: @Vector(8, f32) = @floatCast(ha);
                                    const vb: @Vector(8, f32) = @floatCast(hb);
                                    const v: @Vector(8, f32) = va + vb;
                                    const ma = @max(@reduce(.Max, @abs(v)), @max(@reduce(.Max, @abs(va)), @reduce(.Max, @abs(vb))));
                                    if (ma > local_max) local_max = ma;
                                    const vu: @Vector(8, u32) = @bitCast(v);
                                    if (@reduce(.Or, (vu & exp_mask) == exp_mask)) local_nf += 1;
                                    const vp = @max(v, zero_v);
                                    const y = c16 * fastTanhNonNegVec8(vp * inv16);
                                    const sq = y * y;
                                    const vh: @Vector(8, f16) = @floatCast(sq);
                                    (dst + c)[0..8].* = vh;
                                }
                            }
                        }
                    }
                },
                .copy_sh_w2 => {
                    const sp = self.copy_sh_spec;
                    const rs = (256 * tid) / self.nt;
                    const re = (256 * (tid + 1)) / self.nt;
                    const n3 = (re - rs) * 3072;
                    const n2 = (re - rs) * 2048;
                    @memcpy(sp.part0_d0[rs * 3072 .. rs * 3072 + n3], sp.out0[rs * 3072 .. rs * 3072 + n3]);
                    @memcpy(sp.part0_d1[rs * 3072 .. rs * 3072 + n3], sp.out1[rs * 3072 .. rs * 3072 + n3]);
                    @memcpy(sp.in_d0[rs * 2048 .. rs * 2048 + n2], sp.tmp_k1_d0[rs * 2048 .. rs * 2048 + n2]);
                    @memcpy(sp.in_d1[rs * 2048 .. rs * 2048 + n2], sp.tmp_k1_d1[rs * 2048 .. rs * 2048 + n2]);
                },
                .wide_write_read_norm => {
                    // FP32 NEON mirror of m5_wide_write_read_norm.comp (0-ULP streams, <= 1 BF16 ULP x_norm).
                    const sp = self.wwrn_spec;
                    const ts = (sp.n_tokens * tid) / self.nt;
                    const te = (sp.n_tokens * (tid + 1)) / self.nt;
                    const w0_v: @Vector(8, f32) = @splat(sp.w[0]);
                    const w1_v: @Vector(8, f32) = @splat(sp.w[1]);
                    const w2_v: @Vector(8, f32) = @splat(sp.w[2]);
                    const ret0_v: @Vector(8, f32) = @splat(sp.ret[0]);
                    const ret1_v: @Vector(8, f32) = @splat(sp.ret[1]);
                    const ret2_v: @Vector(8, f32) = @splat(sp.ret[2]);
                    const r0_v: @Vector(8, f32) = @splat(sp.r[0]);
                    const r1_v: @Vector(8, f32) = @splat(sp.r[1]);
                    const r2_v: @Vector(8, f32) = @splat(sp.r[2]);
                    const one_u32: @Vector(8, u32) = @splat(1);
                    const bias_u32: @Vector(8, u32) = @splat(0x7fff);
                    const nw = sp.norm_w;

                    var v1_buf: [3072]f32 = undefined;
                    for (ts..te) |tok| {
                        const st0 = sp.streams + (tok * 3 + 0) * 3072;
                        const st1 = sp.streams + (tok * 3 + 1) * 3072;
                        const st2 = sp.streams + (tok * 3 + 2) * 3072;
                        const u_ptr = sp.attn_out + tok * 3072;
                        const out_ptr = sp.x_norm_out + tok * 3072;

                        var sq_acc: @Vector(8, f32) = @splat(0.0);
                        var c: usize = 0;
                        while (c < 3072) : (c += 8) {
                            const u: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), @as(@Vector(8, u16), (u_ptr + c)[0..8].*)) << @splat(16));
                            const s0: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), @as(@Vector(8, u16), (st0 + c)[0..8].*)) << @splat(16));
                            const s1: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), @as(@Vector(8, u16), (st1 + c)[0..8].*)) << @splat(16));
                            const s2: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), @as(@Vector(8, u16), (st2 + c)[0..8].*)) << @splat(16));

                            const f0 = @mulAdd(@Vector(8, f32), u, w0_v, s0 * ret0_v);
                            const f1 = @mulAdd(@Vector(8, f32), u, w1_v, s1 * ret1_v);
                            const f2 = @mulAdd(@Vector(8, f32), u, w2_v, s2 * ret2_v);

                            const bits0: @Vector(8, u32) = @bitCast(f0);
                            const bits1: @Vector(8, u32) = @bitCast(f1);
                            const bits2: @Vector(8, u32) = @bitCast(f2);
                            const b0: @Vector(8, u16) = @truncate((bits0 +% (bias_u32 +% ((bits0 >> @splat(16)) & one_u32))) >> @splat(16));
                            const b1: @Vector(8, u16) = @truncate((bits1 +% (bias_u32 +% ((bits1 >> @splat(16)) & one_u32))) >> @splat(16));
                            const b2: @Vector(8, u16) = @truncate((bits2 +% (bias_u32 +% ((bits2 >> @splat(16)) & one_u32))) >> @splat(16));
                            (st0 + c)[0..8].* = b0;
                            (st1 + c)[0..8].* = b1;
                            (st2 + c)[0..8].* = b2;

                            // Re-unpack rounded BF16 streams (0-ULP streams match with m5_wide_write_read_norm.comp!)
                            const x0: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), b0) << @splat(16));
                            const x1: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), b1) << @splat(16));
                            const x2: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), b2) << @splat(16));
                            const v1 = @mulAdd(@Vector(8, f32), r2_v, x2, @mulAdd(@Vector(8, f32), r1_v, x1, r0_v * x0));
                            v1_buf[c..][0..8].* = v1;
                            sq_acc = @mulAdd(@Vector(8, f32), v1, v1, sq_acc);
                        }

                        const sq_sum = @reduce(.Add, sq_acc);
                        const inv: @Vector(8, f32) = @splat(1.0 / @sqrt(sq_sum / 3072.0 + sp.eps));

                        c = 0;
                        while (c < 3072) : (c += 8) {
                            const nwv: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), @as(@Vector(8, u16), (nw + c)[0..8].*)) << @splat(16));
                            const o: @Vector(8, f32) = @as(@Vector(8, f32), v1_buf[c..][0..8].*) * inv * nwv;
                            const uo: @Vector(8, u32) = @bitCast(o);
                            const bo: @Vector(8, u16) = @truncate((uo +% (bias_u32 +% ((uo >> @splat(16)) & one_u32))) >> @splat(16));
                            (out_ptr + c)[0..8].* = bo;
                        }
                    }
                },
            }
            self.max_abs_per_t[tid] = local_max;
            self.nonfinite_per_t[tid] = local_nf;
            const prev = self.done.fetchAdd(1, .seq_cst);
            if (prev + 1 == self.nt and self.caller_sleeping.load(.seq_cst) != 0) {
                futexWakeAll(&self.done.raw);
            }
        }
    }
};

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

test "ANE ABI struct sizes, FP8 LUT, and NEON fastTanhNonNegVec8 parity" {
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(DrmAneBoInit));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(DrmAneBoFree));
    try std.testing.expectEqual(@as(usize, 152), @sizeOf(DrmAneSubmit));
    try std.testing.expectEqual(@as(usize, 168), @sizeOf(AnecHeader));
    const lut = buildFp8Lut();
    try std.testing.expectEqual(@as(f32, 0.0), lut[0]);
    try std.testing.expectEqual(@as(f32, 1.0), lut[0x38]);
    try std.testing.expectEqual(@as(f32, -1.0), lut[0xb8]);

    // Verify fastTanhNonNegVec8 across [0, 16] matches std.math.tanh within 2e-6!
    var max_err: f32 = 0.0;
    var i: usize = 0;
    while (i < 1600) : (i += 8) {
        var xv: @Vector(8, f32) = undefined;
        inline for (0..8) |lane| {
            xv[lane] = @as(f32, @floatFromInt(i + lane)) * 0.01;
        }
        const got = AneNeonPool.fastTanhNonNegVec8(xv);
        inline for (0..8) |lane| {
            const ref = std.math.tanh(xv[lane]);
            const err = @abs(got[lane] - ref);
            if (err > max_err) max_err = err;
        }
    }
    try std.testing.expect(max_err < 2.0e-6);
}

test "AneNeonPool wideWriteReadNorm 0-ULP parity vs scalar BF16/F32 reference" {
    const alloc = std.testing.allocator;
    const n_tok: usize = 8;
    const dim: usize = 3072;
    const streams_got = try alloc.alloc(u16, n_tok * 3 * dim);
    defer alloc.free(streams_got);
    const streams_ref = try alloc.alloc(u16, n_tok * 3 * dim);
    defer alloc.free(streams_ref);
    const attn_out = try alloc.alloc(u16, n_tok * dim);
    defer alloc.free(attn_out);
    const norm_w = try alloc.alloc(u16, dim);
    defer alloc.free(norm_w);
    const x_got = try alloc.alloc(u16, n_tok * dim);
    defer alloc.free(x_got);
    const x_ref = try alloc.alloc(u16, n_tok * dim);
    defer alloc.free(x_ref);

    const bf16Of = struct {
        fn f(v: f32) u16 {
            const u: u32 = @bitCast(v);
            return @truncate((u +% (0x7fff +% ((u >> 16) & 1))) >> 16);
        }
    }.f;
    const f32Of = struct {
        fn f(b: u16) f32 {
            return @bitCast(@as(u32, b) << 16);
        }
    }.f;

    var prng = std.Random.DefaultPrng.init(0x5A17_C0DE);
    const rnd = prng.random();
    for (streams_got, 0..) |*v, i| {
        const b = bf16Of((rnd.float(f32) - 0.5) * 4.0);
        v.* = b;
        streams_ref[i] = b;
    }
    for (attn_out) |*v| v.* = bf16Of((rnd.float(f32) - 0.5) * 6.0);
    for (norm_w) |*v| v.* = bf16Of(0.5 + rnd.float(f32) * 1.5);

    const w = [3]f32{ 0.35, -0.22, 0.71 };
    const ret = [3]f32{ 0.92, 0.85, 0.97 };
    const r = [3]f32{ 0.51, 0.29, 0.20 };
    const eps: f32 = 1.0e-5;

    var pool: AneNeonPool = .{};
    try pool.init(4);
    defer pool.deinit();

    pool.wideWriteReadNorm(.{
        .streams = streams_got.ptr,
        .attn_out = attn_out.ptr,
        .norm_w = norm_w.ptr,
        .x_norm_out = x_got.ptr,
        .w = w,
        .ret = ret,
        .r = r,
        .eps = eps,
        .n_tokens = n_tok,
    });

    // Exact scalar reference matching m5_wide_write_read_norm.comp
    var v1_tmp: [dim]f32 = undefined;
    for (0..n_tok) |tok| {
        var sq: f32 = 0.0;
        for (0..dim) |c| {
            const u = f32Of(attn_out[tok * dim + c]);
            var x_s: [3]f32 = undefined;
            for (0..3) |s| {
                const idx = (tok * 3 + s) * dim + c;
                const b = bf16Of(@mulAdd(f32, u, w[s], f32Of(streams_ref[idx]) * ret[s]));
                streams_ref[idx] = b;
                x_s[s] = f32Of(b);
            }
            const v1 = @mulAdd(f32, r[2], x_s[2], @mulAdd(f32, r[1], x_s[1], r[0] * x_s[0]));
            v1_tmp[c] = v1;
            sq = @mulAdd(f32, v1, v1, sq);
        }
        const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(dim)) + eps);
        for (0..dim) |c| {
            x_ref[tok * dim + c] = bf16Of(v1_tmp[c] * inv * f32Of(norm_w[c]));
        }
    }

    // Streams must be 0-ULP bit-identical!
    try std.testing.expectEqualSlices(u16, streams_ref, streams_got);
    // RMSNorm output matches within <= 1 BF16 ULP (exact except tiny FP32 horizontal reduction order)!
    var max_ulp: u32 = 0;
    for (x_ref, x_got) |a, b| {
        const d: u32 = if (a >= b) a - b else b - a;
        if (d > max_ulp) max_ulp = d;
    }
    try std.testing.expect(max_ulp <= 1);
}
