// Interface definitions from Linux ivpu_accel.h, Copyright (C) 2020-2026 Intel Corporation
// (GPL-2.0-only WITH Linux-syscall-note). See THIRD_PARTY_NOTICES.md.
//! Direct Linux Intel NPU (`intel_vpu` / `ivpu_accel.h`) UAPI ABI definitions
//! plus mandatory driver-name and firmware-API version validators.
//!
//! Verified against `/usr/include/drm/ivpu_accel.h` on Linux 7.3.
//! Zero libc, zero Level Zero, zero OpenVINO.
//!
//! Safety note: `/dev/accel/accel0` is shared across accelerator drivers (e.g.,
//! Apple `ane` uses DRM_COMMAND_BASE+1/2/3 which collide with ivpu `SET_PARAM`/
//! `BO_CREATE`/`BO_INFO`). ALWAYS verify `DRM_IOCTL_VERSION` name == `"intel_vpu"`
//! before issuing ANY private ioctl.

const std = @import("std");
const xe_abi = @import("xe_abi.zig");

pub const PAGE_SIZE: u64 = 4096;

pub const DRM_IVPU_GET_PARAM_NR: u32 = xe_abi.DRM_COMMAND_BASE + 0x00;
pub const DRM_IVPU_SET_PARAM_NR: u32 = xe_abi.DRM_COMMAND_BASE + 0x01;
pub const DRM_IVPU_BO_CREATE_NR: u32 = xe_abi.DRM_COMMAND_BASE + 0x02;
pub const DRM_IVPU_BO_INFO_NR: u32 = xe_abi.DRM_COMMAND_BASE + 0x03;
pub const DRM_IVPU_SUBMIT_NR: u32 = xe_abi.DRM_COMMAND_BASE + 0x05;
pub const DRM_IVPU_BO_WAIT_NR: u32 = xe_abi.DRM_COMMAND_BASE + 0x06;
pub const DRM_IVPU_CMDQ_CREATE_NR: u32 = xe_abi.DRM_COMMAND_BASE + 0x0b;
pub const DRM_IVPU_CMDQ_DESTROY_NR: u32 = xe_abi.DRM_COMMAND_BASE + 0x0c;
pub const DRM_IVPU_CMDQ_SUBMIT_NR: u32 = xe_abi.DRM_COMMAND_BASE + 0x0d;

pub const DRM_IVPU_PARAM_DEVICE_ID: u32 = 0;
pub const DRM_IVPU_PARAM_DEVICE_REVISION: u32 = 1;
pub const DRM_IVPU_PARAM_PLATFORM_TYPE: u32 = 2;
pub const DRM_IVPU_PARAM_CORE_CLOCK_RATE: u32 = 3;
pub const DRM_IVPU_PARAM_NUM_CONTEXTS: u32 = 4;
pub const DRM_IVPU_PARAM_CONTEXT_BASE_ADDRESS: u32 = 5;
pub const DRM_IVPU_PARAM_CONTEXT_ID: u32 = 7;
pub const DRM_IVPU_PARAM_FW_API_VERSION: u32 = 8;
pub const DRM_IVPU_PARAM_ENGINE_HEARTBEAT: u32 = 9;
pub const DRM_IVPU_PARAM_UNIQUE_INFERENCE_ID: u32 = 10;
pub const DRM_IVPU_PARAM_TILE_CONFIG: u32 = 11;
pub const DRM_IVPU_PARAM_SKU: u32 = 12;
pub const DRM_IVPU_PARAM_CAPABILITIES: u32 = 13;
pub const DRM_IVPU_PARAM_PREEMPT_BUFFER_SIZE: u32 = 14;

// Firmware API version indices queried via DRM_IVPU_PARAM_FW_API_VERSION
pub const FW_API_IDX_JSM_JOB_CMD: u32 = 3;
pub const FW_API_IDX_JSM: u32 = 4;
pub const FW_API_IDX_NNRT: u32 = 7;

pub const DRM_IVPU_CAP_METRIC_STREAMER: u32 = 1;
pub const DRM_IVPU_CAP_DMA_MEMORY_RANGE: u32 = 2;
pub const DRM_IVPU_CAP_MANAGE_CMDQ: u32 = 3;
pub const DRM_IVPU_CAP_BO_CREATE_FROM_USERPTR: u32 = 4;

pub const DRM_IVPU_JOB_PRIORITY_DEFAULT: u32 = 0;
pub const DRM_IVPU_JOB_PRIORITY_IDLE: u32 = 1;
pub const DRM_IVPU_JOB_PRIORITY_NORMAL: u32 = 2;
pub const DRM_IVPU_JOB_PRIORITY_FOCUS: u32 = 3;
pub const DRM_IVPU_JOB_PRIORITY_REALTIME: u32 = 4;

pub const DRM_IVPU_CMDQ_FLAG_TURBO: u32 = 0x0000_0001;

pub const DRM_IVPU_BO_SHAVE_MEM: u32 = 0x0000_0001;
pub const DRM_IVPU_BO_HIGH_MEM: u32 = DRM_IVPU_BO_SHAVE_MEM;
pub const DRM_IVPU_BO_MAPPABLE: u32 = 0x0000_0002;
pub const DRM_IVPU_BO_DMA_MEM: u32 = 0x0000_0004;
pub const DRM_IVPU_BO_READ_ONLY: u32 = 0x0000_0008;
pub const DRM_IVPU_BO_CACHED: u32 = 0x0000_0000;
pub const DRM_IVPU_BO_WC: u32 = 0x0002_0000;

pub const DRM_IVPU_ENGINE_COMPUTE: u32 = 0;
pub const DRM_IVPU_JOB_STATUS_SUCCESS: u32 = 0;
pub const DRM_IVPU_JOB_STATUS_ABORTED: u32 = 256;

// ---------------------------------------------------------------------------
// UAPI structs
// ---------------------------------------------------------------------------

pub const DrmIvpuParam = extern struct {
    param: u32 = 0,
    index: u32 = 0,
    value: u64 = 0,
};

pub const DrmIvpuBoCreate = extern struct {
    size: u64 = 0,
    flags: u32 = 0,
    handle: u32 = 0,
    vpu_addr: u64 = 0,
};

pub const DrmIvpuBoInfo = extern struct {
    handle: u32 = 0,
    flags: u32 = 0,
    vpu_addr: u64 = 0,
    mmap_offset: u64 = 0,
    size: u64 = 0,
};

pub const DrmIvpuSubmit = extern struct {
    buffers_ptr: u64 = 0,
    buffer_count: u32 = 0,
    engine: u32 = 0,
    flags: u32 = 0,
    commands_offset: u32 = 0,
    priority: u32 = 0,
    _pad: u32 = 0,
};

pub const DrmIvpuCmdqCreate = extern struct {
    cmdq_id: u32 = 0,
    priority: u32 = 0,
    flags: u32 = 0,
};

pub const DrmIvpuCmdqDestroy = extern struct {
    cmdq_id: u32 = 0,
};

pub const DrmIvpuCmdqSubmit = extern struct {
    buffers_ptr: u64 = 0,
    buffer_count: u32 = 0,
    cmdq_id: u32 = 0,
    flags: u32 = 0,
    commands_offset: u32 = 0,
    preempt_buffer_index: u32 = 0,
    reserved: u32 = 0,
};

pub const DrmIvpuBoWait = extern struct {
    handle: u32 = 0,
    flags: u32 = 0,
    timeout_ns: i64 = 0,
    job_status: u32 = 0,
    pad: u32 = 0,
};

pub const IOCTL_IVPU_GET_PARAM: u32 = xe_abi.drmIowr(DRM_IVPU_GET_PARAM_NR, DrmIvpuParam);
pub const IOCTL_IVPU_SET_PARAM: u32 = xe_abi.drmIow(DRM_IVPU_SET_PARAM_NR, DrmIvpuParam);
pub const IOCTL_IVPU_BO_CREATE: u32 = xe_abi.drmIowr(DRM_IVPU_BO_CREATE_NR, DrmIvpuBoCreate);
pub const IOCTL_IVPU_BO_INFO: u32 = xe_abi.drmIowr(DRM_IVPU_BO_INFO_NR, DrmIvpuBoInfo);
pub const IOCTL_IVPU_SUBMIT: u32 = xe_abi.drmIow(DRM_IVPU_SUBMIT_NR, DrmIvpuSubmit);
pub const IOCTL_IVPU_BO_WAIT: u32 = xe_abi.drmIowr(DRM_IVPU_BO_WAIT_NR, DrmIvpuBoWait);
pub const IOCTL_IVPU_CMDQ_CREATE: u32 = xe_abi.drmIowr(DRM_IVPU_CMDQ_CREATE_NR, DrmIvpuCmdqCreate);
pub const IOCTL_IVPU_CMDQ_DESTROY: u32 = xe_abi.drmIow(DRM_IVPU_CMDQ_DESTROY_NR, DrmIvpuCmdqDestroy);
pub const IOCTL_IVPU_CMDQ_SUBMIT: u32 = xe_abi.drmIow(DRM_IVPU_CMDQ_SUBMIT_NR, DrmIvpuCmdqSubmit);

comptime {
    std.debug.assert(@sizeOf(DrmIvpuParam) == 16);
    std.debug.assert(@sizeOf(DrmIvpuBoCreate) == 24);
    std.debug.assert(@sizeOf(DrmIvpuBoInfo) == 32);
    std.debug.assert(@sizeOf(DrmIvpuSubmit) == 32);
    std.debug.assert(@sizeOf(DrmIvpuCmdqCreate) == 12);
    std.debug.assert(@sizeOf(DrmIvpuCmdqDestroy) == 4);
    std.debug.assert(@sizeOf(DrmIvpuCmdqSubmit) == 32);
    std.debug.assert(@sizeOf(DrmIvpuBoWait) == 24);

    std.debug.assert(IOCTL_IVPU_GET_PARAM == 0xc0106440);
    std.debug.assert(IOCTL_IVPU_SET_PARAM == 0x40106441);
    std.debug.assert(IOCTL_IVPU_BO_CREATE == 0xc0186442);
    std.debug.assert(IOCTL_IVPU_BO_INFO == 0xc0206443);
    std.debug.assert(IOCTL_IVPU_SUBMIT == 0x40206445);
    std.debug.assert(IOCTL_IVPU_BO_WAIT == 0xc0186446);
    std.debug.assert(IOCTL_IVPU_CMDQ_CREATE == 0xc00c644b);
    std.debug.assert(IOCTL_IVPU_CMDQ_DESTROY == 0x4004644c);
    std.debug.assert(IOCTL_IVPU_CMDQ_SUBMIT == 0x4020644d);
}

// ---------------------------------------------------------------------------
// Firmware API version helpers & driver identity guard
// ---------------------------------------------------------------------------

pub const FwApiVersion = struct {
    major: u16 = 0,
    minor: u16 = 0,

    pub fn fromRaw(raw: u64) FwApiVersion {
        return .{
            .major = @truncate(raw >> 16),
            .minor = @truncate(raw & 0xFFFF),
        };
    }

    pub fn isCompatibleWith(live: FwApiVersion, template: FwApiVersion) bool {
        return live.major == template.major and live.minor >= template.minor;
    }
};

pub const NpuAbiError = error{
    WrongAccelDriver,
    MisalignedCommandOffset,
};

/// Mandatory guard before any private ioctl on `/dev/accel/*`.
pub fn validateIvpuDriverName(name: []const u8) NpuAbiError!void {
    if (!std.mem.eql(u8, name, "intel_vpu")) return NpuAbiError.WrongAccelDriver;
}

pub fn validateCommandsOffset(offset: u32) NpuAbiError!void {
    if ((offset & 7) != 0) return NpuAbiError.MisalignedCommandOffset;
}

test "npu_abi enforces intel_vpu driver guard, FW version compat, and alignment" {
    try validateIvpuDriverName("intel_vpu");
    try std.testing.expectError(NpuAbiError.WrongAccelDriver, validateIvpuDriverName("ane"));
    try std.testing.expectError(NpuAbiError.WrongAccelDriver, validateIvpuDriverName("amdxdna"));

    const live = FwApiVersion.fromRaw((@as(u64, 11) << 16) | 15);
    try std.testing.expectEqual(@as(u16, 11), live.major);
    try std.testing.expectEqual(@as(u16, 15), live.minor);
    try std.testing.expect(live.isCompatibleWith(.{ .major = 11, .minor = 15 }));
    try std.testing.expect(live.isCompatibleWith(.{ .major = 11, .minor = 12 }));
    try std.testing.expect(!live.isCompatibleWith(.{ .major = 12, .minor = 0 }));
    try std.testing.expect(!live.isCompatibleWith(.{ .major = 11, .minor = 16 }));

    try validateCommandsOffset(0);
    try std.testing.expectError(NpuAbiError.MisalignedCommandOffset, validateCommandsOffset(4));
}
