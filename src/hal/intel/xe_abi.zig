// Interface definitions from Linux xe_drm.h and xe_pat.c, Copyright (c) 2023 Intel Corporation, and drm.h,
// Copyright 1999 Precision Insight, Inc., 2000 VA Linux Systems, Inc. (MIT). See THIRD_PARTY_NOTICES.md.
//! Direct Linux Intel `xe` DRM UAPI & Core DRM GEM/PRIME/SYNCOBJ ABI definitions
//! plus offline Xe3 (`30.xx`) PAT, VA-layout, and IP-allowlist safety validators.
//!
//! Verified against `/usr/include/drm/xe_drm.h` and `/usr/include/drm/drm.h` on
//! Linux 7.3 (`x86_64` and `aarch64` static builds). Zero libc, zero libdrm, zero Vulkan.

const std = @import("std");

pub const PAGE_SIZE: u64 = 4096;
pub const INSTR_WINDOW_BASE: u64 = 0x0000_0002_0000_0000; // 8 GiB, 4 GiB aligned (matches ANV)
pub const INSTR_WINDOW_SIZE: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB (32-bit KSP offset)
pub const DATA_WINDOW_BASE: u64 = 0x0000_0004_0000_0000; // 16 GiB (disjoint from Instruction Base)
pub const GUARD_PAGE_SIZE: u64 = 64 * 1024; // 64 KiB unmapped guard between BOs

pub const DRM_IOCTL_BASE: u32 = 'd';
pub const DRM_COMMAND_BASE: u32 = 0x40;

pub const IOC_NONE: u32 = 0;
pub const IOC_WRITE: u32 = 1;
pub const IOC_READ: u32 = 2;

pub fn drmIoc(dir: u32, nr: u32, comptime T: type) u32 {
    const size: u32 = @intCast(@sizeOf(T));
    return (dir << 30) | (size << 16) | (DRM_IOCTL_BASE << 8) | nr;
}

pub fn drmIow(nr: u32, comptime T: type) u32 {
    return drmIoc(IOC_WRITE, nr, T);
}

pub fn drmIowr(nr: u32, comptime T: type) u32 {
    return drmIoc(IOC_READ | IOC_WRITE, nr, T);
}

// ---------------------------------------------------------------------------
// Core DRM UAPI structs & ioctls (zero-libc)
// ---------------------------------------------------------------------------

pub const DrmVersion = extern struct {
    version_major: i32 = 0,
    version_minor: i32 = 0,
    version_patchlevel: i32 = 0,
    _pad0: u32 = 0,
    name_len: usize = 0,
    name: ?[*]u8 = null,
    date_len: usize = 0,
    date: ?[*]u8 = null,
    desc_len: usize = 0,
    desc: ?[*]u8 = null,
};

pub const DrmGemClose = extern struct {
    handle: u32 = 0,
    pad: u32 = 0,
};

pub const DrmPrimeHandle = extern struct {
    handle: u32 = 0,
    flags: u32 = 0,
    fd: i32 = -1,
};

pub const DRM_CLOEXEC: u32 = 0o2000000;
pub const DRM_RDWR: u32 = 0o0000002;

pub const DrmSyncobjCreate = extern struct {
    handle: u32 = 0,
    flags: u32 = 0,
};

pub const DrmSyncobjDestroy = extern struct {
    handle: u32 = 0,
    pad: u32 = 0,
};

pub const DrmSyncobjWait = extern struct {
    handles: u64 = 0,
    timeout_nsec: i64 = 0,
    count_handles: u32 = 0,
    flags: u32 = 0,
    first_signaled: u32 = 0,
    pad: u32 = 0,
    deadline_nsec: u64 = 0,
};

pub const DrmSyncobjArray = extern struct {
    handles: u64 = 0,
    count_handles: u32 = 0,
    pad: u32 = 0,
};

pub const DRM_SYNCOBJ_CREATE_SIGNALED: u32 = 1 << 0;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL: u32 = 1 << 0;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: u32 = 1 << 1;

pub const IOCTL_DRM_VERSION: u32 = drmIowr(0x00, DrmVersion);
pub const IOCTL_DRM_GEM_CLOSE: u32 = drmIow(0x09, DrmGemClose);
pub const IOCTL_DRM_PRIME_HANDLE_TO_FD: u32 = drmIowr(0x2d, DrmPrimeHandle);
pub const IOCTL_DRM_PRIME_FD_TO_HANDLE: u32 = drmIowr(0x2e, DrmPrimeHandle);
pub const IOCTL_DRM_SYNCOBJ_CREATE: u32 = drmIowr(0xbf, DrmSyncobjCreate);
pub const IOCTL_DRM_SYNCOBJ_DESTROY: u32 = drmIowr(0xc0, DrmSyncobjDestroy);
pub const IOCTL_DRM_SYNCOBJ_WAIT: u32 = drmIowr(0xc3, DrmSyncobjWait);
pub const IOCTL_DRM_SYNCOBJ_RESET: u32 = drmIowr(0xc4, DrmSyncobjArray);

// ---------------------------------------------------------------------------
// Intel xe DRM UAPI constants
// ---------------------------------------------------------------------------

pub const DRM_XE_DEVICE_QUERY_NR: u32 = DRM_COMMAND_BASE + 0x00;
pub const DRM_XE_GEM_CREATE_NR: u32 = DRM_COMMAND_BASE + 0x01;
pub const DRM_XE_GEM_MMAP_OFFSET_NR: u32 = DRM_COMMAND_BASE + 0x02;
pub const DRM_XE_VM_CREATE_NR: u32 = DRM_COMMAND_BASE + 0x03;
pub const DRM_XE_VM_DESTROY_NR: u32 = DRM_COMMAND_BASE + 0x04;
pub const DRM_XE_VM_BIND_NR: u32 = DRM_COMMAND_BASE + 0x05;
pub const DRM_XE_EXEC_QUEUE_CREATE_NR: u32 = DRM_COMMAND_BASE + 0x06;
pub const DRM_XE_EXEC_QUEUE_DESTROY_NR: u32 = DRM_COMMAND_BASE + 0x07;
pub const DRM_XE_EXEC_QUEUE_GET_PROPERTY_NR: u32 = DRM_COMMAND_BASE + 0x08;
pub const DRM_XE_EXEC_NR: u32 = DRM_COMMAND_BASE + 0x09;
pub const DRM_XE_WAIT_USER_FENCE_NR: u32 = DRM_COMMAND_BASE + 0x0a;
pub const DRM_XE_MADVISE_NR: u32 = DRM_COMMAND_BASE + 0x0c;
pub const DRM_XE_EXEC_QUEUE_SET_PROPERTY_NR: u32 = DRM_COMMAND_BASE + 0x0e;
pub const DRM_XE_VM_GET_PROPERTY_NR: u32 = DRM_COMMAND_BASE + 0x0f;

pub const DRM_XE_DEVICE_QUERY_ENGINES: u32 = 0;
pub const DRM_XE_DEVICE_QUERY_MEM_REGIONS: u32 = 1;
pub const DRM_XE_DEVICE_QUERY_CONFIG: u32 = 2;
pub const DRM_XE_DEVICE_QUERY_GT_LIST: u32 = 3;
pub const DRM_XE_DEVICE_QUERY_HWCONFIG: u32 = 4;
pub const DRM_XE_DEVICE_QUERY_GT_TOPOLOGY: u32 = 5;
pub const DRM_XE_DEVICE_QUERY_ENGINE_CYCLES: u32 = 6;
pub const DRM_XE_DEVICE_QUERY_UC_FW_VERSION: u32 = 7;

pub const DRM_XE_QUERY_CONFIG_REV_AND_DEVICE_ID: usize = 0;
pub const DRM_XE_QUERY_CONFIG_FLAGS: usize = 1;
pub const DRM_XE_QUERY_CONFIG_MIN_ALIGNMENT: usize = 2;
pub const DRM_XE_QUERY_CONFIG_VA_BITS: usize = 3;
pub const DRM_XE_QUERY_CONFIG_MAX_EXEC_QUEUE_PRIORITY: usize = 4;

pub const DRM_XE_QUERY_CONFIG_FLAG_HAS_VRAM: u64 = 1 << 0;
pub const DRM_XE_QUERY_CONFIG_FLAG_HAS_LOW_LATENCY: u64 = 1 << 1;
pub const DRM_XE_QUERY_CONFIG_FLAG_HAS_CPU_ADDR_MIRROR: u64 = 1 << 2;
pub const DRM_XE_QUERY_CONFIG_FLAG_HAS_NO_COMPRESSION_HINT: u64 = 1 << 3;
pub const DRM_XE_QUERY_CONFIG_FLAG_HAS_DISABLE_STATE_CACHE_PERF_FIX: u64 = 1 << 4;
pub const DRM_XE_QUERY_CONFIG_FLAG_HAS_PURGING_SUPPORT: u64 = 1 << 5;

pub const DRM_XE_QUERY_GT_TYPE_MAIN: u16 = 0;
pub const DRM_XE_QUERY_GT_TYPE_MEDIA: u16 = 1;

pub const DRM_XE_MEM_REGION_CLASS_SYSMEM: u16 = 0;
pub const DRM_XE_MEM_REGION_CLASS_VRAM: u16 = 1;

pub const DRM_XE_ENGINE_CLASS_RENDER: u16 = 0;
pub const DRM_XE_ENGINE_CLASS_COPY: u16 = 1;
pub const DRM_XE_ENGINE_CLASS_VIDEO_DECODE: u16 = 2;
pub const DRM_XE_ENGINE_CLASS_VIDEO_ENHANCE: u16 = 3;
pub const DRM_XE_ENGINE_CLASS_COMPUTE: u16 = 4;
pub const DRM_XE_ENGINE_CLASS_VM_BIND: u16 = 5;

pub const DRM_XE_TOPO_DSS_GEOMETRY: u16 = 1;
pub const DRM_XE_TOPO_DSS_COMPUTE: u16 = 2;
pub const DRM_XE_TOPO_L3_BANK: u16 = 3;
pub const DRM_XE_TOPO_EU_PER_DSS: u16 = 4;
pub const DRM_XE_TOPO_SIMD16_EU_PER_DSS: u16 = 5;

pub const DRM_XE_GEM_CREATE_FLAG_DEFER_BACKING: u32 = 1 << 0;
pub const DRM_XE_GEM_CREATE_FLAG_SCANOUT: u32 = 1 << 1;
pub const DRM_XE_GEM_CREATE_FLAG_NEEDS_VISIBLE_VRAM: u32 = 1 << 2;
pub const DRM_XE_GEM_CREATE_FLAG_NO_COMPRESSION: u32 = 1 << 3;

pub const DRM_XE_GEM_CPU_CACHING_WB: u16 = 1;
pub const DRM_XE_GEM_CPU_CACHING_WC: u16 = 2;

pub const DRM_XE_VM_CREATE_FLAG_SCRATCH_PAGE: u32 = 1 << 0;
pub const DRM_XE_VM_CREATE_FLAG_LR_MODE: u32 = 1 << 1;
pub const DRM_XE_VM_CREATE_FLAG_FAULT_MODE: u32 = 1 << 2;
pub const DRM_XE_VM_CREATE_FLAG_NO_VM_OVERCOMMIT: u32 = 1 << 3;

pub const DRM_XE_VM_BIND_OP_MAP: u32 = 0x0;
pub const DRM_XE_VM_BIND_OP_UNMAP: u32 = 0x1;
pub const DRM_XE_VM_BIND_OP_MAP_USERPTR: u32 = 0x2;
pub const DRM_XE_VM_BIND_OP_UNMAP_ALL: u32 = 0x3;
pub const DRM_XE_VM_BIND_OP_PREFETCH: u32 = 0x4;

pub const DRM_XE_VM_BIND_FLAG_READONLY: u32 = 1 << 0;
pub const DRM_XE_VM_BIND_FLAG_IMMEDIATE: u32 = 1 << 1;
pub const DRM_XE_VM_BIND_FLAG_NULL: u32 = 1 << 2;
pub const DRM_XE_VM_BIND_FLAG_DUMPABLE: u32 = 1 << 3;

pub const DRM_XE_VM_GET_PROPERTY_FAULTS: u32 = 0;

pub const DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT: u32 = 1 << 0;
pub const DRM_XE_EXEC_QUEUE_EXTENSION_SET_PROPERTY: u32 = 0;
pub const DRM_XE_EXEC_QUEUE_SET_PROPERTY_PRIORITY: u32 = 0;
pub const DRM_XE_EXEC_QUEUE_SET_PROPERTY_TIMESLICE: u32 = 1;
pub const DRM_XE_EXEC_QUEUE_PRIORITY_LOW: u64 = 0;
pub const DRM_XE_EXEC_QUEUE_PRIORITY_NORMAL: u64 = 1;
pub const DRM_XE_EXEC_QUEUE_PRIORITY_HIGH: u64 = 2;
pub const DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN: u32 = 0;

pub const DRM_XE_SYNC_TYPE_SYNCOBJ: u32 = 0x0;
pub const DRM_XE_SYNC_TYPE_TIMELINE_SYNCOBJ: u32 = 0x1;
pub const DRM_XE_SYNC_TYPE_USER_FENCE: u32 = 0x2;
pub const DRM_XE_SYNC_FLAG_SIGNAL: u32 = 1 << 0;

pub const DRM_XE_UFENCE_WAIT_OP_EQ: u16 = 0x0;
pub const DRM_XE_UFENCE_WAIT_OP_GTE: u16 = 0x3;
pub const DRM_XE_UFENCE_WAIT_FLAG_ABSTIME: u16 = 1 << 0;

pub const DRM_XE_VMA_ATTR_PURGEABLE_STATE: u32 = 3;
pub const DRM_XE_VMA_PURGEABLE_STATE_WILLNEED: u32 = 0;
pub const DRM_XE_VMA_PURGEABLE_STATE_DONTNEED: u32 = 1;

// ---------------------------------------------------------------------------
// Intel Xe3 (IP 30.xx) PAT indices (Linux xe_pat.c / Mesa intel_device_info.c)
// ---------------------------------------------------------------------------
// Kernel enforces:
//   - WB BO / MAP_USERPTR -> requires >= 1-way coherent, non-compressed PAT (PAT 1 or 2)
//   - WC BO -> PAT 0 (L3 WB, non-coherent)
//   - Compression PAT indices (9, 11, 12, 14-16) MUST NEVER be used for compute data.
pub const XE3_PAT_WC_NONCOH: u16 = 0; // L3:WB, L4:UC, COH:NONE (WC BOs only)
pub const XE3_PAT_WB_COH_1WAY: u16 = 1; // L3:WB, L4:UC, COH:1WAY (WB BOs & USERPTR, Mesa cached_coherent)
pub const XE3_PAT_WB_COH_2WAY: u16 = 2; // L3:WB, L4:UC, COH:2WAY (kernel default for WB)
pub const XE3_PAT_UC_NONCOH: u16 = 3; // L3:UC, L4:UC, COH:NONE (WC BOs, bypasses GPU L3)
pub const XE3_PAT_UC_COH_1WAY: u16 = 5; // L3:UC, L4:UC, COH:1WAY (WB BOs, bypasses GPU L3 + coherent with CPU/NPU LLC!)

// ---------------------------------------------------------------------------
// Intel xe DRM UAPI structs (exact 64-bit Linux ABI)
// ---------------------------------------------------------------------------

pub const DrmXeDeviceQuery = extern struct {
    extensions: u64 = 0,
    query: u32 = 0,
    size: u32 = 0,
    data: u64 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const DrmXeQueryConfigHeader = extern struct {
    num_params: u32 = 0,
    pad: u32 = 0,
};

pub const DrmXeGt = extern struct {
    type: u16 = 0,
    tile_id: u16 = 0,
    gt_id: u16 = 0,
    pad: [3]u16 = .{ 0, 0, 0 },
    reference_clock: u32 = 0,
    near_mem_regions: u64 = 0,
    far_mem_regions: u64 = 0,
    ip_ver_major: u16 = 0,
    ip_ver_minor: u16 = 0,
    ip_ver_rev: u16 = 0,
    pad2: u16 = 0,
    reserved: [7]u64 = .{0} ** 7,
};

pub const DrmXeQueryGtListHeader = extern struct {
    num_gt: u32 = 0,
    pad: u32 = 0,
};

pub const DrmXeMemRegion = extern struct {
    mem_class: u16 = 0,
    instance: u16 = 0,
    min_page_size: u32 = 0,
    total_size: u64 = 0,
    used: u64 = 0,
    cpu_visible_size: u64 = 0,
    cpu_visible_used: u64 = 0,
    reserved: [6]u64 = .{0} ** 6,
};

pub const DrmXeQueryMemRegionsHeader = extern struct {
    num_mem_regions: u32 = 0,
    pad: u32 = 0,
};

pub const DrmXeEngineClassInstance = extern struct {
    engine_class: u16 = 0,
    engine_instance: u16 = 0,
    gt_id: u16 = 0,
    pad: u16 = 0,
};

pub const DrmXeEngine = extern struct {
    instance: DrmXeEngineClassInstance = .{},
    reserved: [3]u64 = .{ 0, 0, 0 },
};

pub const DrmXeQueryEnginesHeader = extern struct {
    num_engines: u32 = 0,
    pad: u32 = 0,
};

pub const DrmXeQueryTopologyMaskHeader = extern struct {
    gt_id: u16 = 0,
    type: u16 = 0,
    num_bytes: u32 = 0,
};

pub const DrmXeGemCreate = extern struct {
    extensions: u64 = 0,
    size: u64 = 0,
    placement: u32 = 0,
    flags: u32 = 0,
    vm_id: u32 = 0,
    handle: u32 = 0,
    cpu_caching: u16 = 0,
    pad: [3]u16 = .{ 0, 0, 0 },
    reserved: [2]u64 = .{ 0, 0 },
};

pub const DrmXeGemMmapOffset = extern struct {
    extensions: u64 = 0,
    handle: u32 = 0,
    flags: u32 = 0,
    offset: u64 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const DrmXeVmCreate = extern struct {
    extensions: u64 = 0,
    flags: u32 = 0,
    vm_id: u32 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const DrmXeVmDestroy = extern struct {
    vm_id: u32 = 0,
    pad: u32 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const DrmXeVmBindOp = extern struct {
    extensions: u64 = 0,
    obj: u32 = 0,
    pat_index: u16 = 0,
    pad: u16 = 0,
    obj_offset_or_userptr: u64 = 0,
    range: u64 = 0,
    addr: u64 = 0,
    op: u32 = 0,
    flags: u32 = 0,
    prefetch_mem_region_instance: u32 = 0,
    pad2: u32 = 0,
    reserved: [3]u64 = .{ 0, 0, 0 },
};

pub const DrmXeVmBind = extern struct {
    extensions: u64 = 0,
    vm_id: u32 = 0,
    exec_queue_id: u32 = 0,
    pad: u32 = 0,
    num_binds: u32 = 0,
    bind: DrmXeVmBindOp = .{},
    pad2: u32 = 0,
    num_syncs: u32 = 0,
    syncs: u64 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const XeVmFault = extern struct {
    address: u64 = 0,
    address_precision: u32 = 0,
    access_type: u8 = 0,
    fault_type: u8 = 0,
    fault_level: u8 = 0,
    pad: u8 = 0,
    reserved: [4]u64 = .{ 0, 0, 0, 0 },
};

pub const DrmXeVmGetProperty = extern struct {
    extensions: u64 = 0,
    vm_id: u32 = 0,
    property: u32 = 0,
    size: u32 = 0,
    pad: u32 = 0,
    data_or_value: u64 = 0,
    reserved: [3]u64 = .{ 0, 0, 0 },
};

pub const DrmXeUserExtension = extern struct {
    next_extension: u64 = 0,
    name: u32 = 0,
    pad: u32 = 0,
};

pub const DrmXeExtSetProperty = extern struct {
    base: DrmXeUserExtension = .{},
    property: u32 = 0,
    pad: u32 = 0,
    value: u64 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const DrmXeExecQueueCreate = extern struct {
    extensions: u64 = 0,
    width: u16 = 1,
    num_placements: u16 = 1,
    vm_id: u32 = 0,
    flags: u32 = 0,
    exec_queue_id: u32 = 0,
    instances: u64 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const DrmXeExecQueueDestroy = extern struct {
    exec_queue_id: u32 = 0,
    pad: u32 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const DrmXeExecQueueGetProperty = extern struct {
    extensions: u64 = 0,
    exec_queue_id: u32 = 0,
    property: u32 = 0,
    value: u64 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const DrmXeSync = extern struct {
    extensions: u64 = 0,
    type: u32 = 0,
    flags: u32 = 0,
    handle_or_addr: u64 = 0,
    timeline_value: u64 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const DrmXeExec = extern struct {
    extensions: u64 = 0,
    exec_queue_id: u32 = 0,
    num_syncs: u32 = 0,
    syncs: u64 = 0,
    address: u64 = 0,
    num_batch_buffer: u16 = 1,
    pad: [3]u16 = .{ 0, 0, 0 },
    reserved: [2]u64 = .{ 0, 0 },
};

pub const DrmXeWaitUserFence = extern struct {
    extensions: u64 = 0,
    addr: u64 = 0,
    op: u16 = 0,
    flags: u16 = 0,
    pad: u32 = 0,
    value: u64 = 0,
    mask: u64 = 0,
    timeout: i64 = 0,
    exec_queue_id: u32 = 0,
    pad2: u32 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const IOCTL_XE_DEVICE_QUERY: u32 = drmIowr(DRM_XE_DEVICE_QUERY_NR, DrmXeDeviceQuery);
pub const IOCTL_XE_GEM_CREATE: u32 = drmIowr(DRM_XE_GEM_CREATE_NR, DrmXeGemCreate);
pub const IOCTL_XE_GEM_MMAP_OFFSET: u32 = drmIowr(DRM_XE_GEM_MMAP_OFFSET_NR, DrmXeGemMmapOffset);
pub const IOCTL_XE_VM_CREATE: u32 = drmIowr(DRM_XE_VM_CREATE_NR, DrmXeVmCreate);
pub const IOCTL_XE_VM_DESTROY: u32 = drmIow(DRM_XE_VM_DESTROY_NR, DrmXeVmDestroy);
pub const IOCTL_XE_VM_BIND: u32 = drmIow(DRM_XE_VM_BIND_NR, DrmXeVmBind);
pub const IOCTL_XE_VM_GET_PROPERTY: u32 = drmIowr(DRM_XE_VM_GET_PROPERTY_NR, DrmXeVmGetProperty);
pub const IOCTL_XE_EXEC_QUEUE_CREATE: u32 = drmIowr(DRM_XE_EXEC_QUEUE_CREATE_NR, DrmXeExecQueueCreate);
pub const IOCTL_XE_EXEC_QUEUE_DESTROY: u32 = drmIow(DRM_XE_EXEC_QUEUE_DESTROY_NR, DrmXeExecQueueDestroy);
pub const IOCTL_XE_EXEC_QUEUE_GET_PROPERTY: u32 = drmIowr(DRM_XE_EXEC_QUEUE_GET_PROPERTY_NR, DrmXeExecQueueGetProperty);
pub const IOCTL_XE_EXEC: u32 = drmIow(DRM_XE_EXEC_NR, DrmXeExec);
pub const IOCTL_XE_WAIT_USER_FENCE: u32 = drmIowr(DRM_XE_WAIT_USER_FENCE_NR, DrmXeWaitUserFence);

// Compile-time ABI lock against Linux 7.3 `/usr/include/drm/xe_drm.h` & `drm.h`.
comptime {
    std.debug.assert(@sizeOf(DrmVersion) == 64);
    std.debug.assert(@sizeOf(DrmGemClose) == 8);
    std.debug.assert(@sizeOf(DrmPrimeHandle) == 12);
    std.debug.assert(@sizeOf(DrmSyncobjCreate) == 8);
    std.debug.assert(@sizeOf(DrmSyncobjDestroy) == 8);
    std.debug.assert(@sizeOf(DrmSyncobjWait) == 40);
    std.debug.assert(@sizeOf(DrmSyncobjArray) == 16);

    std.debug.assert(@sizeOf(DrmXeDeviceQuery) == 40);
    std.debug.assert(@sizeOf(DrmXeQueryConfigHeader) == 8);
    std.debug.assert(@sizeOf(DrmXeQueryGtListHeader) == 8);
    std.debug.assert(@sizeOf(DrmXeGt) == 96);
    std.debug.assert(@offsetOf(DrmXeGt, "reference_clock") == 12);
    std.debug.assert(@offsetOf(DrmXeGt, "near_mem_regions") == 16);
    std.debug.assert(@offsetOf(DrmXeGt, "ip_ver_major") == 32);
    std.debug.assert(@offsetOf(DrmXeGt, "ip_ver_minor") == 34);
    std.debug.assert(@offsetOf(DrmXeGt, "ip_ver_rev") == 36);
    std.debug.assert(@sizeOf(DrmXeMemRegion) == 88);
    std.debug.assert(@sizeOf(DrmXeEngine) == 32);
    std.debug.assert(@sizeOf(DrmXeEngineClassInstance) == 8);
    std.debug.assert(@sizeOf(DrmXeQueryTopologyMaskHeader) == 8);
    std.debug.assert(@sizeOf(DrmXeGemCreate) == 56);
    std.debug.assert(@sizeOf(DrmXeGemMmapOffset) == 40);
    std.debug.assert(@sizeOf(DrmXeVmCreate) == 32);
    std.debug.assert(@sizeOf(DrmXeVmDestroy) == 24);
    std.debug.assert(@sizeOf(DrmXeVmBindOp) == 80);
    std.debug.assert(@offsetOf(DrmXeVmBindOp, "obj") == 8);
    std.debug.assert(@offsetOf(DrmXeVmBindOp, "pat_index") == 12);
    std.debug.assert(@offsetOf(DrmXeVmBindOp, "obj_offset_or_userptr") == 16);
    std.debug.assert(@offsetOf(DrmXeVmBindOp, "range") == 24);
    std.debug.assert(@offsetOf(DrmXeVmBindOp, "addr") == 32);
    std.debug.assert(@offsetOf(DrmXeVmBindOp, "op") == 40);
    std.debug.assert(@offsetOf(DrmXeVmBindOp, "flags") == 44);
    std.debug.assert(@sizeOf(DrmXeVmBind) == 136);
    std.debug.assert(@sizeOf(DrmXeVmGetProperty) == 56);
    std.debug.assert(@sizeOf(XeVmFault) == 48);
    std.debug.assert(@sizeOf(DrmXeUserExtension) == 16);
    std.debug.assert(@sizeOf(DrmXeExtSetProperty) == 48);
    std.debug.assert(@offsetOf(DrmXeExtSetProperty, "property") == 16);
    std.debug.assert(@offsetOf(DrmXeExtSetProperty, "value") == 24);
    std.debug.assert(@sizeOf(DrmXeExecQueueCreate) == 48);
    std.debug.assert(@sizeOf(DrmXeExecQueueDestroy) == 24);
    std.debug.assert(@sizeOf(DrmXeExecQueueGetProperty) == 40);
    std.debug.assert(@sizeOf(DrmXeSync) == 48);
    std.debug.assert(@sizeOf(DrmXeExec) == 56);
    std.debug.assert(@sizeOf(DrmXeWaitUserFence) == 72);

    std.debug.assert(IOCTL_DRM_VERSION == 0xc0406400);
    std.debug.assert(IOCTL_DRM_GEM_CLOSE == 0x40086409);
    std.debug.assert(IOCTL_DRM_PRIME_HANDLE_TO_FD == 0xc00c642d);
    std.debug.assert(IOCTL_DRM_PRIME_FD_TO_HANDLE == 0xc00c642e);
    std.debug.assert(IOCTL_DRM_SYNCOBJ_CREATE == 0xc00864bf);
    std.debug.assert(IOCTL_DRM_SYNCOBJ_DESTROY == 0xc00864c0);
    std.debug.assert(IOCTL_DRM_SYNCOBJ_WAIT == 0xc02864c3);
    std.debug.assert(IOCTL_DRM_SYNCOBJ_RESET == 0xc01064c4);
    std.debug.assert(IOCTL_XE_DEVICE_QUERY == 0xc0286440);
    std.debug.assert(IOCTL_XE_GEM_CREATE == 0xc0386441);
    std.debug.assert(IOCTL_XE_GEM_MMAP_OFFSET == 0xc0286442);
    std.debug.assert(IOCTL_XE_VM_CREATE == 0xc0206443);
    std.debug.assert(IOCTL_XE_VM_DESTROY == 0x40186444);
    std.debug.assert(IOCTL_XE_VM_BIND == 0x40886445);
    std.debug.assert(IOCTL_XE_EXEC_QUEUE_CREATE == 0xc0306446);
    std.debug.assert(IOCTL_XE_EXEC_QUEUE_DESTROY == 0x40186447);
    std.debug.assert(IOCTL_XE_EXEC_QUEUE_GET_PROPERTY == 0xc0286448);
    std.debug.assert(IOCTL_XE_EXEC == 0x40386449);
    std.debug.assert(IOCTL_XE_WAIT_USER_FENCE == 0xc048644a);
    std.debug.assert(IOCTL_XE_VM_GET_PROPERTY == 0xc038644f);
}

// ---------------------------------------------------------------------------
// Offline safety validators (IP allowlist, PAT rules, VA bounds)
// ---------------------------------------------------------------------------

pub const XeAbiError = error{
    UnsupportedIpVersion,
    InvalidPatCachingPair,
    InvalidVaRange,
    MisalignedAddress,
    InvalidDriverName,
    VmFlagsForbidden,
    ForbiddenEngineClass,
    UnsafeDesktopQueueConfig,
};

/// Strict Intel Xe3 IP allowlist.
/// Gen 30 (`30.xx`, Panther Lake / Arc B390) uses 40-dword `COMPUTE_WALKER` + `CFE_STATE`.
/// Gen 35 (`Xe3P`, `COMPUTE_WALKER_2`) and older gens are explicitly rejected until encoded.
pub fn validateSupportedXeIp(ip_ver_major: u16, ip_ver_minor: u16) XeAbiError!void {
    _ = ip_ver_minor;
    if (ip_ver_major != 30) return XeAbiError.UnsupportedIpVersion;
}

pub fn validateXeDriverName(name: []const u8) XeAbiError!void {
    if (!std.mem.eql(u8, name, "xe")) return XeAbiError.InvalidDriverName;
}

/// Production VM flags must never silently swallow faults (`SCRATCH_PAGE`) or drop
/// kernel job-timeout protection (`LR_MODE`, `FAULT_MODE`).
pub fn validateProductionVmFlags(flags: u32) XeAbiError!void {
    const forbidden = DRM_XE_VM_CREATE_FLAG_SCRATCH_PAGE |
        DRM_XE_VM_CREATE_FLAG_LR_MODE |
        DRM_XE_VM_CREATE_FLAG_FAULT_MODE |
        DRM_XE_VM_CREATE_FLAG_NO_VM_OVERCOMMIT;
    if ((flags & forbidden) != 0) return XeAbiError.VmFlagsForbidden;
}

/// Desktop Xe3 compute queue safety guard:
///   - MUST target `DRM_XE_ENGINE_CLASS_COMPUTE` (CCS), NEVER `DRM_XE_ENGINE_CLASS_RENDER` (RCS)
///     which drives the live Wayland compositor (Hyprland) page flips.
///   - MUST use `DRM_XE_EXEC_QUEUE_PRIORITY_LOW` (0) and NEVER set `LOW_LATENCY_HINT` so GuC
///     always prioritizes compositor frame submission over background LLM compute.
pub fn validateDesktopComputeQueueCreate(inst: DrmXeEngineClassInstance, flags: u32, priority: u64) XeAbiError!void {
    if (inst.engine_class != DRM_XE_ENGINE_CLASS_COMPUTE) return XeAbiError.ForbiddenEngineClass;
    if ((flags & DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT) != 0) return XeAbiError.UnsafeDesktopQueueConfig;
    if (priority != DRM_XE_EXEC_QUEUE_PRIORITY_LOW) return XeAbiError.UnsafeDesktopQueueConfig;
}

/// Enforce Xe3 `30.xx` kernel `xe_vm.c` PAT + CPU caching rules offline.
pub fn validateXe3PatAndCaching(cpu_caching: u16, pat_index: u16, is_userptr: bool) XeAbiError!void {
    if (is_userptr) {
        if (pat_index != XE3_PAT_WB_COH_1WAY and pat_index != XE3_PAT_WB_COH_2WAY) {
            return XeAbiError.InvalidPatCachingPair;
        }
        return;
    }
    switch (cpu_caching) {
        DRM_XE_GEM_CPU_CACHING_WB => {
            if (pat_index != XE3_PAT_WB_COH_1WAY and pat_index != XE3_PAT_WB_COH_2WAY and pat_index != XE3_PAT_UC_COH_1WAY) {
                return XeAbiError.InvalidPatCachingPair;
            }
        },
        DRM_XE_GEM_CPU_CACHING_WC => {
            if (pat_index != XE3_PAT_WC_NONCOH and pat_index != XE3_PAT_UC_NONCOH and pat_index != XE3_PAT_WB_COH_1WAY and pat_index != XE3_PAT_WB_COH_2WAY and pat_index != XE3_PAT_UC_COH_1WAY) {
                return XeAbiError.InvalidPatCachingPair;
            }
        },
        else => return XeAbiError.InvalidPatCachingPair,
    }
}

pub fn alignUp(val: u64, align_bytes: u64) u64 {
    return (val + align_bytes - 1) & ~(align_bytes - 1);
}

pub fn validateVaSpan(gpu_va: u64, size: u64, min_align: u64, va_bits: u64) XeAbiError!void {
    if (size == 0 or min_align == 0 or (min_align & (min_align - 1)) != 0) {
        return XeAbiError.MisalignedAddress;
    }
    if ((gpu_va & (min_align - 1)) != 0 or (size & (min_align - 1)) != 0) {
        return XeAbiError.MisalignedAddress;
    }
    const end = std.math.add(u64, gpu_va, size) catch return XeAbiError.InvalidVaRange;
    const max_va: u64 = if (va_bits >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(va_bits));
    if (gpu_va == 0 or end > max_va) return XeAbiError.InvalidVaRange;
}

pub fn countMaskBits(mask: []const u8) u32 {
    var total: u32 = 0;
    for (mask) |b| total += @popCount(b);
    return total;
}

// ---------------------------------------------------------------------------
// Offline unit tests
// ---------------------------------------------------------------------------

test "xe_abi validates Xe3 IP allowlist, PAT rules, VM flags, and VA bounds" {
    try validateSupportedXeIp(30, 0);
    try std.testing.expectError(XeAbiError.UnsupportedIpVersion, validateSupportedXeIp(35, 11));
    try std.testing.expectError(XeAbiError.UnsupportedIpVersion, validateSupportedXeIp(20, 4));

    try validateXeDriverName("xe");
    try std.testing.expectError(XeAbiError.InvalidDriverName, validateXeDriverName("i915"));
    try std.testing.expectError(XeAbiError.InvalidDriverName, validateXeDriverName("amdgpu"));

    try validateProductionVmFlags(0);
    try std.testing.expectError(XeAbiError.VmFlagsForbidden, validateProductionVmFlags(DRM_XE_VM_CREATE_FLAG_SCRATCH_PAGE));
    try std.testing.expectError(XeAbiError.VmFlagsForbidden, validateProductionVmFlags(DRM_XE_VM_CREATE_FLAG_LR_MODE));

    // PAT 1, 2 & 5 valid for WB; PAT 0 & 3 rejected for WB; compressed PAT 9 rejected
    try validateXe3PatAndCaching(DRM_XE_GEM_CPU_CACHING_WB, XE3_PAT_WB_COH_1WAY, false);
    try validateXe3PatAndCaching(DRM_XE_GEM_CPU_CACHING_WB, XE3_PAT_WB_COH_2WAY, false);
    try validateXe3PatAndCaching(DRM_XE_GEM_CPU_CACHING_WB, XE3_PAT_UC_COH_1WAY, false);
    try validateXe3PatAndCaching(DRM_XE_GEM_CPU_CACHING_WC, XE3_PAT_WC_NONCOH, false);
    try validateXe3PatAndCaching(DRM_XE_GEM_CPU_CACHING_WC, XE3_PAT_UC_NONCOH, false);
    try validateXe3PatAndCaching(DRM_XE_GEM_CPU_CACHING_WC, XE3_PAT_UC_COH_1WAY, false);
    try validateXe3PatAndCaching(0, XE3_PAT_WB_COH_1WAY, true);
    try std.testing.expectError(XeAbiError.InvalidPatCachingPair, validateXe3PatAndCaching(DRM_XE_GEM_CPU_CACHING_WB, XE3_PAT_WC_NONCOH, false));
    try std.testing.expectError(XeAbiError.InvalidPatCachingPair, validateXe3PatAndCaching(DRM_XE_GEM_CPU_CACHING_WB, XE3_PAT_UC_NONCOH, false));
    try std.testing.expectError(XeAbiError.InvalidPatCachingPair, validateXe3PatAndCaching(0, XE3_PAT_WC_NONCOH, true));
    try std.testing.expectError(XeAbiError.InvalidPatCachingPair, validateXe3PatAndCaching(DRM_XE_GEM_CPU_CACHING_WC, 9, false));

    try validateVaSpan(INSTR_WINDOW_BASE, 4096, 4096, 48);
    try std.testing.expectError(XeAbiError.MisalignedAddress, validateVaSpan(INSTR_WINDOW_BASE + 16, 4096, 4096, 48));
    try std.testing.expectError(XeAbiError.InvalidVaRange, validateVaSpan(@as(u64, 1) << 48, 4096, 4096, 48));

    // Desktop compute queue guardrail: MUST be CCS (engine_class=4), PRIORITY_LOW (0), no LOW_LATENCY_HINT!
    const ccs = DrmXeEngineClassInstance{ .engine_class = DRM_XE_ENGINE_CLASS_COMPUTE, .engine_instance = 0, .gt_id = 0 };
    const rcs = DrmXeEngineClassInstance{ .engine_class = DRM_XE_ENGINE_CLASS_RENDER, .engine_instance = 0, .gt_id = 0 };
    try validateDesktopComputeQueueCreate(ccs, 0, DRM_XE_EXEC_QUEUE_PRIORITY_LOW);
    try std.testing.expectError(XeAbiError.ForbiddenEngineClass, validateDesktopComputeQueueCreate(rcs, 0, DRM_XE_EXEC_QUEUE_PRIORITY_LOW));
    try std.testing.expectError(XeAbiError.UnsafeDesktopQueueConfig, validateDesktopComputeQueueCreate(ccs, DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT, DRM_XE_EXEC_QUEUE_PRIORITY_LOW));
    try std.testing.expectError(XeAbiError.UnsafeDesktopQueueConfig, validateDesktopComputeQueueCreate(ccs, 0, DRM_XE_EXEC_QUEUE_PRIORITY_NORMAL));
    try std.testing.expectError(XeAbiError.UnsafeDesktopQueueConfig, validateDesktopComputeQueueCreate(ccs, 0, DRM_XE_EXEC_QUEUE_PRIORITY_HIGH));
}
