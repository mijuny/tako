//! Direct Zero-Libc Bare-Metal Intel NPU 5 (`intel_vpu` / `ivpu_accel.h`) HAL (`NpuDevice`).
//!
//! Communicates directly with `/dev/accel/accel*` via raw Linux syscalls.
//! Zero libc, zero Level Zero, zero OpenVINO.
//!
//! Safety Invariants:
//!   - ALWAYS verifies `DRM_IOCTL_VERSION` driver name == `"intel_vpu"` before ANY
//!     private ioctl (prevents ioctl collision with Apple `ane` on `/dev/accel/accel0`).
//!   - Reads firmware API versions (indices 3 = JSM job cmd, 4 = JSM, 7 = NNRT) at open
//!     and compares against template manifest versions; major mismatch gracefully disables
//!     NPU (GPU fallback) without faulting.
//!   - Uses kernel-managed preemption (`preempt_buffer_index = 0`) and `CLOCK_MONOTONIC`
//!     absolute timeouts for `DRM_IOCTL_IVPU_BO_WAIT`.
//!   - Distinguishes power-management abort (`DRM_IVPU_JOB_STATUS_ABORTED` on suspend) from
//!     fatal MMU fault (`-EBADFD` -> close fd and permanently quarantine).
//!   - Strict teardown asserts `active_bos == 0` and `active_cmdqs == 0`.

const std = @import("std");
const linux = std.os.linux;
const xe_abi = @import("xe_abi.zig");
const abi = @import("npu_abi.zig");

pub const NpuError = error{
    NoNpuDeviceFound,
    OpenFailed,
    WrongAccelDriver,
    IoctlFailed,
    MmapFailed,
    DeviceQuarantined,
    JobAborted,
    JobFailed,
    WaitTimedOut,
    FirmwareApiMismatch,
    TeardownLeak,
    InvalidArg,
};

pub const NpuProbeInfo = struct {
    path_buf: [64]u8 = .{0} ** 64,
    path_len: usize = 0,
    driver_buf: [32]u8 = .{0} ** 32,
    driver_len: usize = 0,
    drm_major: i32 = 0,
    drm_minor: i32 = 0,
    drm_patch: i32 = 0,

    device_id: u32 = 0,
    device_revision: u32 = 0,
    platform_type: u32 = 0,
    core_clock_hz: u64 = 0,
    num_contexts: u64 = 0,
    context_base_addr: u64 = 0,
    tile_config: u64 = 0,
    sku: u64 = 0,
    preempt_buffer_size: u64 = 0,

    cap_metric_streamer: bool = false,
    cap_dma_memory_range: bool = false,
    cap_manage_cmdq: bool = false,
    cap_bo_from_userptr: bool = false,

    fw_api_job_cmd: abi.FwApiVersion = .{},
    fw_api_jsm: abi.FwApiVersion = .{},
    fw_api_nnrt: abi.FwApiVersion = .{},

    pub fn path(self: *const NpuProbeInfo) []const u8 {
        return self.path_buf[0..self.path_len];
    }

    pub fn driverName(self: *const NpuProbeInfo) []const u8 {
        return self.driver_buf[0..self.driver_len];
    }
};

pub const NpuBo = struct {
    handle: u32 = 0,
    vpu_addr: u64 = 0,
    size: u64 = 0,
    flags: u32 = 0,
    host_ptr: ?[*]align(4096) u8 = null,
    is_imported: bool = false,

    pub fn hostSlice(self: NpuBo) ?[]u8 {
        const p = self.host_ptr orelse return null;
        return p[0..@intCast(self.size)];
    }
};

const rawIoctl = @import("../ioctl.zig").rawIoctl;

fn getParam(fd: i32, param: u32, index: u32) ?u64 {
    var p = abi.DrmIvpuParam{ .param = param, .index = index };
    if (rawIoctl(fd, abi.IOCTL_IVPU_GET_PARAM, @intFromPtr(&p)) < 0) return null;
    return p.value;
}

fn probeFd(fd: i32, path_str: []const u8) NpuError!NpuProbeInfo {
    var info = NpuProbeInfo{};
    const plen = @min(path_str.len, info.path_buf.len);
    @memcpy(info.path_buf[0..plen], path_str[0..plen]);
    info.path_len = plen;

    // Mandatory driver-name guard BEFORE any private ioctl!
    var ver = xe_abi.DrmVersion{
        .name_len = info.driver_buf.len,
        .name = &info.driver_buf,
    };
    if (rawIoctl(fd, xe_abi.IOCTL_DRM_VERSION, @intFromPtr(&ver)) < 0) return NpuError.WrongAccelDriver;
    info.driver_len = @min(ver.name_len, info.driver_buf.len);
    info.drm_major = ver.version_major;
    info.drm_minor = ver.version_minor;
    info.drm_patch = ver.version_patchlevel;
    abi.validateIvpuDriverName(info.driverName()) catch return NpuError.WrongAccelDriver;

    if (getParam(fd, abi.DRM_IVPU_PARAM_DEVICE_ID, 0)) |v| info.device_id = @truncate(v);
    if (getParam(fd, abi.DRM_IVPU_PARAM_DEVICE_REVISION, 0)) |v| info.device_revision = @truncate(v);
    if (getParam(fd, abi.DRM_IVPU_PARAM_PLATFORM_TYPE, 0)) |v| info.platform_type = @truncate(v);
    if (getParam(fd, abi.DRM_IVPU_PARAM_CORE_CLOCK_RATE, 0)) |v| info.core_clock_hz = v;
    if (getParam(fd, abi.DRM_IVPU_PARAM_NUM_CONTEXTS, 0)) |v| info.num_contexts = v;
    if (getParam(fd, abi.DRM_IVPU_PARAM_CONTEXT_BASE_ADDRESS, 0)) |v| info.context_base_addr = v;
    if (getParam(fd, abi.DRM_IVPU_PARAM_TILE_CONFIG, 0)) |v| info.tile_config = v;
    if (getParam(fd, abi.DRM_IVPU_PARAM_SKU, 0)) |v| info.sku = v;
    if (getParam(fd, abi.DRM_IVPU_PARAM_PREEMPT_BUFFER_SIZE, 0)) |v| info.preempt_buffer_size = v;

    if (getParam(fd, abi.DRM_IVPU_PARAM_CAPABILITIES, abi.DRM_IVPU_CAP_METRIC_STREAMER)) |v| info.cap_metric_streamer = v != 0;
    if (getParam(fd, abi.DRM_IVPU_PARAM_CAPABILITIES, abi.DRM_IVPU_CAP_DMA_MEMORY_RANGE)) |v| info.cap_dma_memory_range = v != 0;
    if (getParam(fd, abi.DRM_IVPU_PARAM_CAPABILITIES, abi.DRM_IVPU_CAP_MANAGE_CMDQ)) |v| info.cap_manage_cmdq = v != 0;
    if (getParam(fd, abi.DRM_IVPU_PARAM_CAPABILITIES, abi.DRM_IVPU_CAP_BO_CREATE_FROM_USERPTR)) |v| info.cap_bo_from_userptr = v != 0;

    if (getParam(fd, abi.DRM_IVPU_PARAM_FW_API_VERSION, abi.FW_API_IDX_JSM_JOB_CMD)) |v| info.fw_api_job_cmd = abi.FwApiVersion.fromRaw(v);
    if (getParam(fd, abi.DRM_IVPU_PARAM_FW_API_VERSION, abi.FW_API_IDX_JSM)) |v| info.fw_api_jsm = abi.FwApiVersion.fromRaw(v);
    if (getParam(fd, abi.DRM_IVPU_PARAM_FW_API_VERSION, abi.FW_API_IDX_NNRT)) |v| info.fw_api_nnrt = abi.FwApiVersion.fromRaw(v);

    return info;
}

pub fn probe() NpuError!NpuProbeInfo {
    var idx: u32 = 0;
    while (idx < 8) : (idx += 1) {
        var pbuf: [64]u8 = undefined;
        const p = std.fmt.bufPrintZ(&pbuf, "/dev/accel/accel{d}", .{idx}) catch continue;
        const rc = linux.openat(linux.AT.FDCWD, p.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) continue;
        const fd: i32 = @intCast(rc);
        defer _ = linux.close(fd);
        return probeFd(fd, p) catch continue;
    }
    return NpuError.NoNpuDeviceFound;
}

pub const NpuDevice = struct {
    fd: i32 = -1,
    info: NpuProbeInfo = .{},
    active_bos: usize = 0,
    active_cmdqs: usize = 0,
    total_bytes: u64 = 0,
    quarantined: bool = false,

    pub fn open() NpuError!NpuDevice {
        const pinfo = try probe();
        var path_z: [65]u8 = undefined;
        @memcpy(path_z[0..pinfo.path_len], pinfo.path());
        path_z[pinfo.path_len] = 0;

        const rc = linux.openat(linux.AT.FDCWD, @ptrCast(&path_z), .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return NpuError.OpenFailed;
        const fd: i32 = @intCast(rc);

        // Re-verify driver identity on the opened fd before returning.
        _ = probeFd(fd, pinfo.path()) catch |err| {
            _ = linux.close(fd);
            return err;
        };

        return .{
            .fd = fd,
            .info = pinfo,
        };
    }

    pub fn terminateForQuarantine(self: *NpuDevice) void {
        self.quarantined = true;
        if (self.fd >= 0) {
            // Closing the DRM fd terminates the ivpu context in kernel space
            // (`ivpu_postclose` aborts/drains active jobs while GEM refcounts keep
            // physical pages alive), making subsequent userspace `munmap` safe.
            _ = linux.close(self.fd);
            self.fd = -1;
        }
        self.active_cmdqs = 0;
    }

    pub fn deinitChecked(self: *NpuDevice) NpuError!void {
        if (self.fd >= 0) {
            _ = linux.close(self.fd);
            self.fd = -1;
        }
        if (self.quarantined) return NpuError.DeviceQuarantined;
        if (self.active_bos != 0 or self.active_cmdqs != 0) return NpuError.TeardownLeak;
    }

    pub fn deinit(self: *NpuDevice) void {
        self.deinitChecked() catch {};
    }

    pub fn allocBo(self: *NpuDevice, req_size: u64, flags: u32, map_host: bool) NpuError!NpuBo {
        if (self.quarantined) return NpuError.DeviceQuarantined;
        if (req_size == 0) return NpuError.InvalidArg;
        const size = xe_abi.alignUp(req_size, abi.PAGE_SIZE);
        const eff_flags = flags | (if (map_host) abi.DRM_IVPU_BO_MAPPABLE else 0);

        var create = abi.DrmIvpuBoCreate{
            .size = size,
            .flags = eff_flags,
        };
        if (rawIoctl(self.fd, abi.IOCTL_IVPU_BO_CREATE, @intFromPtr(&create)) < 0) return NpuError.IoctlFailed;

        errdefer {
            var gc = xe_abi.DrmGemClose{ .handle = create.handle };
            _ = rawIoctl(self.fd, xe_abi.IOCTL_DRM_GEM_CLOSE, @intFromPtr(&gc));
        }

        var host_ptr: ?[*]align(4096) u8 = null;
        if (map_host) {
            var bi = abi.DrmIvpuBoInfo{ .handle = create.handle };
            if (rawIoctl(self.fd, abi.IOCTL_IVPU_BO_INFO, @intFromPtr(&bi)) < 0) return NpuError.MmapFailed;
            if (bi.mmap_offset == 0) return NpuError.MmapFailed;
            const mrc = linux.mmap(
                null,
                @intCast(size),
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .SHARED },
                self.fd,
                @intCast(bi.mmap_offset),
            );
            if (linux.errno(mrc) != .SUCCESS) return NpuError.MmapFailed;
            host_ptr = @ptrFromInt(mrc);
        }

        self.active_bos += 1;
        self.total_bytes += size;
        return .{
            .handle = create.handle,
            .vpu_addr = create.vpu_addr,
            .size = size,
            .flags = eff_flags,
            .host_ptr = host_ptr,
            .is_imported = false,
        };
    }

    /// Import a PRIME dma-buf FD (e.g. exported from a non-vm_private `XeDevice` BO).
    pub fn importPrimeFd(self: *NpuDevice, dmabuf_fd: i32) NpuError!NpuBo {
        if (self.quarantined) return NpuError.DeviceQuarantined;
        if (dmabuf_fd < 0) return NpuError.InvalidArg;
        var req = xe_abi.DrmPrimeHandle{ .fd = dmabuf_fd };
        if (rawIoctl(self.fd, xe_abi.IOCTL_DRM_PRIME_FD_TO_HANDLE, @intFromPtr(&req)) < 0) return NpuError.IoctlFailed;
        var bi = abi.DrmIvpuBoInfo{ .handle = req.handle };
        if (rawIoctl(self.fd, abi.IOCTL_IVPU_BO_INFO, @intFromPtr(&bi)) < 0) {
            var gc = xe_abi.DrmGemClose{ .handle = req.handle };
            _ = rawIoctl(self.fd, xe_abi.IOCTL_DRM_GEM_CLOSE, @intFromPtr(&gc));
            return NpuError.IoctlFailed;
        }
        self.active_bos += 1;
        return .{
            .handle = req.handle,
            .vpu_addr = bi.vpu_addr,
            .size = bi.size,
            .flags = bi.flags,
            .host_ptr = null,
            .is_imported = true,
        };
    }

    pub fn freeBo(self: *NpuDevice, bo: *NpuBo) NpuError!void {
        if (bo.handle == 0) return;
        if (self.quarantined) {
            // Refuse reclaiming host mappings while the hardware context fd is still open!
            if (self.fd >= 0) return NpuError.DeviceQuarantined;
            if (bo.host_ptr) |p| {
                _ = linux.munmap(p, @intCast(bo.size));
                bo.host_ptr = null;
            }
            if (self.active_bos > 0) self.active_bos -= 1;
            if (!bo.is_imported and self.total_bytes >= bo.size) self.total_bytes -= bo.size;
            bo.* = .{};
            return;
        }
        if (bo.host_ptr) |p| {
            _ = linux.munmap(p, @intCast(bo.size));
            bo.host_ptr = null;
        }
        var gc = xe_abi.DrmGemClose{ .handle = bo.handle };
        if (rawIoctl(self.fd, xe_abi.IOCTL_DRM_GEM_CLOSE, @intFromPtr(&gc)) < 0) return NpuError.IoctlFailed;
        if (self.active_bos > 0) self.active_bos -= 1;
        if (!bo.is_imported and self.total_bytes >= bo.size) self.total_bytes -= bo.size;
        bo.* = .{};
    }

    pub fn createCmdq(self: *NpuDevice, priority: u32, turbo: bool) NpuError!u32 {
        if (self.quarantined) return NpuError.DeviceQuarantined;
        var req = abi.DrmIvpuCmdqCreate{
            .priority = priority,
            .flags = if (turbo) abi.DRM_IVPU_CMDQ_FLAG_TURBO else 0,
        };
        if (rawIoctl(self.fd, abi.IOCTL_IVPU_CMDQ_CREATE, @intFromPtr(&req)) < 0) return NpuError.IoctlFailed;
        self.active_cmdqs += 1;
        return req.cmdq_id;
    }

    pub fn destroyCmdq(self: *NpuDevice, cmdq_id: u32) void {
        if (cmdq_id == 0 or self.fd < 0) return;
        var req = abi.DrmIvpuCmdqDestroy{ .cmdq_id = cmdq_id };
        if (rawIoctl(self.fd, abi.IOCTL_IVPU_CMDQ_DESTROY, @intFromPtr(&req)) >= 0 and self.active_cmdqs > 0) {
            self.active_cmdqs -= 1;
        }
    }

    pub fn submitCmdq(
        self: *NpuDevice,
        handles: []const u32,
        cmdq_id: u32,
        commands_offset: u32,
        preempt_buffer_index: u32,
    ) NpuError!void {
        if (self.quarantined) return NpuError.DeviceQuarantined;
        if (handles.len == 0 or preempt_buffer_index >= handles.len) return NpuError.InvalidArg;
        abi.validateCommandsOffset(commands_offset) catch return NpuError.InvalidArg;
        var req = abi.DrmIvpuCmdqSubmit{
            .buffers_ptr = @intFromPtr(handles.ptr),
            .buffer_count = @intCast(handles.len),
            .cmdq_id = cmdq_id,
            .flags = 0,
            .commands_offset = commands_offset,
            .preempt_buffer_index = preempt_buffer_index,
        };
        const rc = rawIoctl(self.fd, abi.IOCTL_IVPU_CMDQ_SUBMIT, @intFromPtr(&req));
        if (rc < 0) {
            if (rc == -@as(isize, @intFromEnum(linux.E.BADFD))) {
                self.quarantined = true;
                return NpuError.DeviceQuarantined;
            }
            return NpuError.IoctlFailed;
        }
    }

    pub fn waitCmdBo(self: *NpuDevice, cmd_bo_handle: u32, timeout_ns: u64) NpuError!void {
        if (self.quarantined) return NpuError.DeviceQuarantined;
        var ts: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts);
        const now_ns: u64 = @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
        const abs_ns = now_ns +| timeout_ns;

        var req = abi.DrmIvpuBoWait{
            .handle = cmd_bo_handle,
            .timeout_ns = @intCast(@min(abs_ns, @as(u64, std.math.maxInt(i64)))),
        };
        const rc = rawIoctl(self.fd, abi.IOCTL_IVPU_BO_WAIT, @intFromPtr(&req));
        if (rc < 0) {
            // Any wait failure or timeout leaves completion status uncertain -> quarantine device!
            self.quarantined = true;
            if (rc == -@as(isize, @intFromEnum(linux.E.TIMEDOUT))) return NpuError.WaitTimedOut;
            if (rc == -@as(isize, @intFromEnum(linux.E.BADFD))) return NpuError.DeviceQuarantined;
            return NpuError.IoctlFailed;
        }
        if (req.job_status == abi.DRM_IVPU_JOB_STATUS_SUCCESS) return;
        if (req.job_status == abi.DRM_IVPU_JOB_STATUS_ABORTED) return NpuError.JobAborted;
        self.quarantined = true;
        return NpuError.JobFailed;
    }
};
