// Interface definitions from Linux asahi_drm.h, Copyright (C) The Asahi Linux Contributors, Collabora Ltd., Broadcom,
// and drm.h, Copyright 1999 Precision Insight, Inc., 2000 VA Linux Systems, Inc. (MIT). See THIRD_PARTY_NOTICES.md.
//! Direct Linux Asahi DRM UAPI & Core DRM GEM/PRIME/SYNCOBJ ABI definitions
//! plus offline 16 KiB UAT VA-layout and submit-payload safety validators.
//!
//! Matches `/usr/include/drm/asahi_drm.h` and `/usr/include/drm/drm.h` on
//! Linux aarch64 (Asahi 7.x). Zero libc, zero libdrm, zero libvulkan.

const std = @import("std");
const capabilities = @import("../capabilities.zig");

pub const UAT_PAGE_SIZE: u64 = capabilities.APPLE_UAT_PAGE_SIZE; // 16 KiB
pub const USC_WINDOW_ALIGN: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB
pub const USC_WINDOW_SIZE: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB
pub const MAX_AGX_VA_END: u64 = @as(u64, 1) << 40; // 40-bit GPU VA limit (1 TiB)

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
// Asahi DRM UAPI constants & enums
// ---------------------------------------------------------------------------

pub const DRM_ASAHI_MAX_CLUSTERS: usize = 64;
pub const DRM_ASAHI_BARRIER_NONE: u16 = 0xFFFF;

pub const DRM_ASAHI_FEATURE_SOFT_FAULTS: u64 = 1 << 0;

pub const DRM_ASAHI_GEM_WRITEBACK: u32 = 1 << 0;
pub const DRM_ASAHI_GEM_VM_PRIVATE: u32 = 1 << 1;

pub const DRM_ASAHI_BIND_UNBIND: u32 = 1 << 0;
pub const DRM_ASAHI_BIND_READ: u32 = 1 << 1;
pub const DRM_ASAHI_BIND_WRITE: u32 = 1 << 2;
pub const DRM_ASAHI_BIND_SINGLE_PAGE: u32 = 1 << 3;

pub const DRM_ASAHI_BIND_OBJECT_OP_BIND: u32 = 0;
pub const DRM_ASAHI_BIND_OBJECT_OP_UNBIND: u32 = 1;
pub const DRM_ASAHI_BIND_OBJECT_USAGE_TIMESTAMPS: u32 = 1 << 0;

pub const DRM_ASAHI_CMD_RENDER: u16 = 0;
pub const DRM_ASAHI_CMD_COMPUTE: u16 = 1;
pub const DRM_ASAHI_SET_VERTEX_ATTACHMENTS: u16 = 2;
pub const DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS: u16 = 3;
pub const DRM_ASAHI_SET_COMPUTE_ATTACHMENTS: u16 = 4;

pub const DRM_ASAHI_PRIORITY_LOW: u32 = 0;
pub const DRM_ASAHI_PRIORITY_MEDIUM: u32 = 1;
pub const DRM_ASAHI_PRIORITY_HIGH: u32 = 2;
pub const DRM_ASAHI_PRIORITY_REALTIME: u32 = 3;

pub const DRM_ASAHI_SYNC_SYNCOBJ: u32 = 0;
pub const DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ: u32 = 1;

pub const DRM_ASAHI_GET_PARAMS_NR: u32 = DRM_COMMAND_BASE + 0;
pub const DRM_ASAHI_GET_TIME_NR: u32 = DRM_COMMAND_BASE + 1;
pub const DRM_ASAHI_VM_CREATE_NR: u32 = DRM_COMMAND_BASE + 2;
pub const DRM_ASAHI_VM_DESTROY_NR: u32 = DRM_COMMAND_BASE + 3;
pub const DRM_ASAHI_VM_BIND_NR: u32 = DRM_COMMAND_BASE + 4;
pub const DRM_ASAHI_GEM_CREATE_NR: u32 = DRM_COMMAND_BASE + 5;
pub const DRM_ASAHI_GEM_MMAP_OFFSET_NR: u32 = DRM_COMMAND_BASE + 6;
pub const DRM_ASAHI_GEM_BIND_OBJECT_NR: u32 = DRM_COMMAND_BASE + 7;
pub const DRM_ASAHI_QUEUE_CREATE_NR: u32 = DRM_COMMAND_BASE + 8;
pub const DRM_ASAHI_QUEUE_DESTROY_NR: u32 = DRM_COMMAND_BASE + 9;
pub const DRM_ASAHI_SUBMIT_NR: u32 = DRM_COMMAND_BASE + 10;

// ---------------------------------------------------------------------------
// Asahi DRM UAPI structs
// ---------------------------------------------------------------------------

pub const DrmAsahiParamsGlobal = extern struct {
    features: u64 = 0,
    gpu_generation: u32 = 0,
    gpu_variant: u32 = 0,
    gpu_revision: u32 = 0,
    chip_id: u32 = 0,
    num_dies: u32 = 0,
    num_clusters_total: u32 = 0,
    num_cores_per_cluster: u32 = 0,
    max_frequency_khz: u32 = 0,
    core_masks: [DRM_ASAHI_MAX_CLUSTERS]u64 = .{0} ** DRM_ASAHI_MAX_CLUSTERS,
    vm_start: u64 = 0,
    vm_end: u64 = 0,
    vm_kernel_min_size: u64 = 0,
    max_commands_per_submission: u32 = 0,
    max_attachments: u32 = 0,
    command_timestamp_frequency_hz: u64 = 0,

    pub fn activeCoreCount(self: *const DrmAsahiParamsGlobal) u32 {
        const n = @min(@as(usize, self.num_clusters_total), DRM_ASAHI_MAX_CLUSTERS);
        var total: u32 = 0;
        for (0..n) |i| {
            total += @popCount(self.core_masks[i]);
        }
        return total;
    }

    pub fn hasSoftFaults(self: *const DrmAsahiParamsGlobal) bool {
        return (self.features & DRM_ASAHI_FEATURE_SOFT_FAULTS) != 0;
    }
};

pub const DrmAsahiGetParams = extern struct {
    param_group: u32 = 0,
    pad: u32 = 0,
    pointer: u64 = 0,
    size: u64 = 0,
};

pub const DrmAsahiGetTime = extern struct {
    flags: u64 = 0,
    gpu_timestamp: u64 = 0,
};

pub const DrmAsahiVmCreate = extern struct {
    kernel_start: u64 = 0,
    kernel_end: u64 = 0,
    vm_id: u32 = 0,
    pad: u32 = 0,
};

pub const DrmAsahiVmDestroy = extern struct {
    vm_id: u32 = 0,
    pad: u32 = 0,
};

pub const DrmAsahiGemCreate = extern struct {
    size: u64 = 0,
    flags: u32 = 0,
    vm_id: u32 = 0,
    handle: u32 = 0,
    pad: u32 = 0,
};

pub const DrmAsahiGemMmapOffset = extern struct {
    handle: u32 = 0,
    flags: u32 = 0,
    offset: u64 = 0,
};

pub const DrmAsahiGemBindOp = extern struct {
    flags: u32 = 0,
    handle: u32 = 0,
    offset: u64 = 0,
    range: u64 = 0,
    addr: u64 = 0,
};

pub const DrmAsahiVmBind = extern struct {
    vm_id: u32 = 0,
    num_binds: u32 = 0,
    stride: u32 = @sizeOf(DrmAsahiGemBindOp),
    pad: u32 = 0,
    userptr: u64 = 0,
};

pub const DrmAsahiGemBindObject = extern struct {
    op: u32 = 0,
    flags: u32 = 0,
    handle: u32 = 0,
    vm_id: u32 = 0,
    offset: u64 = 0,
    range: u64 = 0,
    object_handle: u32 = 0,
    pad: u32 = 0,
};

pub const DrmAsahiQueueCreate = extern struct {
    flags: u32 = 0,
    vm_id: u32 = 0,
    priority: u32 = DRM_ASAHI_PRIORITY_LOW,
    queue_id: u32 = 0,
    usc_exec_base: u64 = 0,
};

pub const DrmAsahiQueueDestroy = extern struct {
    queue_id: u32 = 0,
    pad: u32 = 0,
};

pub const DrmAsahiSync = extern struct {
    sync_type: u32 = DRM_ASAHI_SYNC_SYNCOBJ,
    handle: u32 = 0,
    timeline_value: u64 = 0,
};

pub const DrmAsahiCmdHeader = extern struct {
    cmd_type: u16 = DRM_ASAHI_CMD_COMPUTE,
    size: u16 = @sizeOf(DrmAsahiCmdCompute),
    vdm_barrier: u16 = DRM_ASAHI_BARRIER_NONE,
    /// Default 0 = wait on all prior submits in the compute subqueue (matches Mesa).
    cdm_barrier: u16 = 0,
};

pub const DrmAsahiTimestamp = extern struct {
    handle: u32 = 0,
    offset: u32 = 0,
};

pub const DrmAsahiTimestamps = extern struct {
    start: DrmAsahiTimestamp = .{},
    end: DrmAsahiTimestamp = .{},
};

pub const DrmAsahiHelperProgram = extern struct {
    binary: u32 = 0,
    cfg: u32 = 0,
    data: u64 = 0,
};

pub const DrmAsahiCmdCompute = extern struct {
    flags: u32 = 0,
    sampler_count: u32 = 0,
    cdm_ctrl_stream_base: u64 = 0,
    cdm_ctrl_stream_end: u64 = 0,
    sampler_heap: u64 = 0,
    helper: DrmAsahiHelperProgram = .{},
    ts: DrmAsahiTimestamps = .{},
};

pub const DrmAsahiSubmit = extern struct {
    syncs: u64 = 0,
    cmdbuf: u64 = 0,
    flags: u32 = 0,
    queue_id: u32 = 0,
    in_sync_count: u32 = 0,
    out_sync_count: u32 = 0,
    cmdbuf_size: u32 = 0,
    pad: u32 = 0,
};

pub const DrmAsahiAttachment = extern struct {
    pointer: u64 = 0,
    size: u64 = 0,
    pad: u32 = 0,
    flags: u32 = 0,
};

// Asahi ioctl numbers
pub const DRM_IOCTL_ASAHI_GET_PARAMS: u32 = drmIow(DRM_ASAHI_GET_PARAMS_NR, DrmAsahiGetParams);
pub const DRM_IOCTL_ASAHI_GET_TIME: u32 = drmIowr(DRM_ASAHI_GET_TIME_NR, DrmAsahiGetTime);
pub const DRM_IOCTL_ASAHI_VM_CREATE: u32 = drmIowr(DRM_ASAHI_VM_CREATE_NR, DrmAsahiVmCreate);
pub const DRM_IOCTL_ASAHI_VM_DESTROY: u32 = drmIow(DRM_ASAHI_VM_DESTROY_NR, DrmAsahiVmDestroy);
pub const DRM_IOCTL_ASAHI_VM_BIND: u32 = drmIow(DRM_ASAHI_VM_BIND_NR, DrmAsahiVmBind);
pub const DRM_IOCTL_ASAHI_GEM_CREATE: u32 = drmIowr(DRM_ASAHI_GEM_CREATE_NR, DrmAsahiGemCreate);
pub const DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET: u32 = drmIowr(DRM_ASAHI_GEM_MMAP_OFFSET_NR, DrmAsahiGemMmapOffset);
pub const DRM_IOCTL_ASAHI_GEM_BIND_OBJECT: u32 = drmIowr(DRM_ASAHI_GEM_BIND_OBJECT_NR, DrmAsahiGemBindObject);
pub const DRM_IOCTL_ASAHI_QUEUE_CREATE: u32 = drmIowr(DRM_ASAHI_QUEUE_CREATE_NR, DrmAsahiQueueCreate);
pub const DRM_IOCTL_ASAHI_QUEUE_DESTROY: u32 = drmIow(DRM_ASAHI_QUEUE_DESTROY_NR, DrmAsahiQueueDestroy);
pub const DRM_IOCTL_ASAHI_SUBMIT: u32 = drmIow(DRM_ASAHI_SUBMIT_NR, DrmAsahiSubmit);

// ---------------------------------------------------------------------------
// Core DRM GEM / PRIME / SYNCOBJ UAPI
// ---------------------------------------------------------------------------

pub const DRM_SYNCOBJ_CREATE_SIGNALED: u32 = 1 << 0;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL: u32 = 1 << 0;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: u32 = 1 << 1;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE: u32 = 1 << 2;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE: u32 = 1 << 3;
pub const DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED: u32 = 1 << 0;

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

pub const DrmSyncobjTimelineWait = extern struct {
    handles: u64 = 0,
    points: u64 = 0,
    timeout_nsec: i64 = 0,
    count_handles: u32 = 0,
    flags: u32 = 0,
    first_signaled: u32 = 0,
    pad: u32 = 0,
    deadline_nsec: u64 = 0,
};

pub const DrmSyncobjTimelineArray = extern struct {
    handles: u64 = 0,
    points: u64 = 0,
    count_handles: u32 = 0,
    flags: u32 = 0,
};

pub const DrmSyncobjTransfer = extern struct {
    src_handle: u32 = 0,
    dst_handle: u32 = 0,
    src_point: u64 = 0,
    dst_point: u64 = 0,
    flags: u32 = 0,
    pad: u32 = 0,
};

pub const DRM_IOCTL_VERSION: u32 = drmIowr(0x00, DrmVersion);
pub const DRM_IOCTL_GEM_CLOSE: u32 = drmIow(0x09, DrmGemClose);
pub const DRM_IOCTL_PRIME_HANDLE_TO_FD: u32 = drmIowr(0x2d, DrmPrimeHandle);
pub const DRM_IOCTL_PRIME_FD_TO_HANDLE: u32 = drmIowr(0x2e, DrmPrimeHandle);
pub const DRM_IOCTL_SYNCOBJ_CREATE: u32 = drmIowr(0xbf, DrmSyncobjCreate);
pub const DRM_IOCTL_SYNCOBJ_DESTROY: u32 = drmIowr(0xc0, DrmSyncobjDestroy);
pub const DRM_IOCTL_SYNCOBJ_WAIT: u32 = drmIowr(0xc3, DrmSyncobjWait);
pub const DRM_IOCTL_SYNCOBJ_RESET: u32 = drmIowr(0xc4, DrmSyncobjArray);
pub const DRM_IOCTL_SYNCOBJ_SIGNAL: u32 = drmIowr(0xc5, DrmSyncobjArray);
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT: u32 = drmIowr(0xca, DrmSyncobjTimelineWait);
pub const DRM_IOCTL_SYNCOBJ_QUERY: u32 = drmIowr(0xcb, DrmSyncobjTimelineArray);
pub const DRM_IOCTL_SYNCOBJ_TRANSFER: u32 = drmIowr(0xcc, DrmSyncobjTransfer);

// ---------------------------------------------------------------------------
// Offline 16 KiB UAT VA-Layout & Submit Safety Validators
// ---------------------------------------------------------------------------

pub const VaRange = struct {
    start: u64,
    end: u64,

    pub fn size(self: VaRange) u64 {
        return if (self.end >= self.start) self.end - self.start else 0;
    }

    pub fn contains(self: VaRange, addr: u64, len: u64) bool {
        if (len == 0) return false;
        const hi = std.math.add(u64, addr, len) catch return false;
        return addr >= self.start and hi <= self.end;
    }

    pub fn overlaps(a: VaRange, b: VaRange) bool {
        return a.start < b.end and b.start < a.end;
    }
};

pub const AgxVaLayout = struct {
    vm: VaRange,
    kernel: VaRange,
    usc: VaRange,
    data: VaRange,
    guard_gap_bytes: u64 = UAT_PAGE_SIZE,
};

pub const AbiValidationError = error{
    InvalidVmBounds,
    UnalignedUatPage,
    KernelRangeTooSmall,
    UscWindowMisaligned,
    UscWindowWrongSize,
    OverlappingVaRegions,
    InsufficientGuardGap,
    VaOutOfBounds,
    ZeroLengthRange,
    InvalidBindFlags,
    SinglePageNotAllowed,
    BindExceedsBoSize,
    InvalidSubmitPayload,
    TooManyCommands,
    TooManyAttachments,
    NonZeroPadding,
    InvalidBarrierIndex,
    InvalidCdmRange,
    InvalidTimestampSlot,
};

pub fn isUatPageAligned(v: u64) bool {
    return (v & (UAT_PAGE_SIZE - 1)) == 0;
}

fn checkedAlignForward(val: u64, alignment: u64) AbiValidationError!u64 {
    std.debug.assert(alignment > 0 and (alignment & (alignment - 1)) == 0);
    const mask = alignment - 1;
    const sum = std.math.add(u64, val, mask) catch return AbiValidationError.VaOutOfBounds;
    return sum & ~mask;
}

/// Partition `[vm_start, vm_end)` into disjoint, guard-gapped regions:
///   1. `kernel` at the top of the VA space (sized to `vm_kernel_min_size`, 16 KiB aligned)
///   2. `usc` at the first 4 GiB-aligned 4 GiB window after `vm_start`
///   3. `data` above `usc` with an explicit guard gap before `kernel`
pub fn planVaLayout(params: *const DrmAsahiParamsGlobal, guard_gap_bytes: u64) AbiValidationError!AgxVaLayout {
    if (params.vm_start == 0 or params.vm_end <= params.vm_start or params.vm_end > MAX_AGX_VA_END) {
        return AbiValidationError.InvalidVmBounds;
    }
    if (!isUatPageAligned(params.vm_start) or !isUatPageAligned(params.vm_end)) return AbiValidationError.UnalignedUatPage;
    if (guard_gap_bytes < UAT_PAGE_SIZE or !isUatPageAligned(guard_gap_bytes)) return AbiValidationError.InsufficientGuardGap;

    const kmin = try checkedAlignForward(@max(params.vm_kernel_min_size, UAT_PAGE_SIZE), UAT_PAGE_SIZE);
    if (kmin >= params.vm_end - params.vm_start) return AbiValidationError.KernelRangeTooSmall;

    const kernel_end = params.vm_end;
    const kernel_start = kernel_end - kmin;

    const usc_min = std.math.add(u64, params.vm_start, guard_gap_bytes) catch return AbiValidationError.VaOutOfBounds;
    const usc_start = try checkedAlignForward(usc_min, USC_WINDOW_ALIGN);
    const usc_end = std.math.add(u64, usc_start, USC_WINDOW_SIZE) catch return AbiValidationError.VaOutOfBounds;

    const data_start = std.math.add(u64, usc_end, guard_gap_bytes) catch return AbiValidationError.VaOutOfBounds;
    const min_kernel = std.math.add(u64, data_start, guard_gap_bytes) catch return AbiValidationError.VaOutOfBounds;
    if (kernel_start <= min_kernel) return AbiValidationError.VaOutOfBounds;
    const data_end = kernel_start - guard_gap_bytes;

    const layout: AgxVaLayout = .{
        .vm = .{ .start = params.vm_start, .end = params.vm_end },
        .kernel = .{ .start = kernel_start, .end = kernel_end },
        .usc = .{ .start = usc_start, .end = usc_end },
        .data = .{ .start = data_start, .end = data_end },
        .guard_gap_bytes = guard_gap_bytes,
    };
    try validateVaLayout(&layout, params.vm_kernel_min_size);
    return layout;
}

/// Strictly verify an `AgxVaLayout` offline before VM_CREATE / QUEUE_CREATE.
pub fn validateVaLayout(layout: *const AgxVaLayout, vm_kernel_min_size: u64) AbiValidationError!void {
    if (layout.vm.start == 0 or layout.vm.end <= layout.vm.start or layout.vm.end > MAX_AGX_VA_END) {
        return AbiValidationError.InvalidVmBounds;
    }
    if (layout.guard_gap_bytes < UAT_PAGE_SIZE or !isUatPageAligned(layout.guard_gap_bytes)) {
        return AbiValidationError.InsufficientGuardGap;
    }

    const regions = [_]VaRange{ layout.kernel, layout.usc, layout.data };
    for (regions) |r| {
        if (r.end <= r.start) return AbiValidationError.ZeroLengthRange;
        if (!isUatPageAligned(r.start) or !isUatPageAligned(r.end)) return AbiValidationError.UnalignedUatPage;
        if (r.start < layout.vm.start or r.end > layout.vm.end) return AbiValidationError.VaOutOfBounds;
    }

    if (layout.kernel.size() < vm_kernel_min_size) return AbiValidationError.KernelRangeTooSmall;
    if ((layout.usc.start & (USC_WINDOW_ALIGN - 1)) != 0) return AbiValidationError.UscWindowMisaligned;
    if (layout.usc.size() != USC_WINDOW_SIZE) return AbiValidationError.UscWindowWrongSize;

    // Pairwise disjointness + minimum guard gap between any two regions.
    for (0..regions.len) |i| {
        for (i + 1..regions.len) |j| {
            if (VaRange.overlaps(regions[i], regions[j])) return AbiValidationError.OverlappingVaRegions;
            const gap = if (regions[i].end <= regions[j].start)
                regions[j].start - regions[i].end
            else
                regions[i].start - regions[j].end;
            if (gap < layout.guard_gap_bytes) return AbiValidationError.InsufficientGuardGap;
        }
    }
}

/// Validate a single `DRM_IOCTL_ASAHI_VM_BIND` op against 16 KiB UAT alignment,
/// live BO size (`bo_size`, pass `0` for UNBIND), and VM layout.
pub fn validateBindOp(layout: *const AgxVaLayout, op: *const DrmAsahiGemBindOp, bo_size: u64) AbiValidationError!void {
    if (op.range == 0) return AbiValidationError.ZeroLengthRange;
    if (!isUatPageAligned(op.addr) or !isUatPageAligned(op.range) or !isUatPageAligned(op.offset)) {
        return AbiValidationError.UnalignedUatPage;
    }

    const allowed_mask = DRM_ASAHI_BIND_UNBIND | DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE | DRM_ASAHI_BIND_SINGLE_PAGE;
    if ((op.flags & ~allowed_mask) != 0) return AbiValidationError.InvalidBindFlags;
    // Reject SINGLE_PAGE in Gate 1/2 bare-metal compute bring-up.
    if ((op.flags & DRM_ASAHI_BIND_SINGLE_PAGE) != 0) return AbiValidationError.SinglePageNotAllowed;

    const is_unbind = (op.flags & DRM_ASAHI_BIND_UNBIND) != 0;
    if (is_unbind) {
        if (op.handle != 0 or op.offset != 0) return AbiValidationError.InvalidBindFlags;
        if ((op.flags & (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE)) != 0) {
            return AbiValidationError.InvalidBindFlags;
        }
    } else {
        if (op.handle == 0) return AbiValidationError.InvalidBindFlags;
        if ((op.flags & (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE)) == 0) return AbiValidationError.InvalidBindFlags;
        if (bo_size == 0 or !isUatPageAligned(bo_size)) return AbiValidationError.BindExceedsBoSize;
        const bo_end = std.math.add(u64, op.offset, op.range) catch return AbiValidationError.BindExceedsBoSize;
        if (bo_end > bo_size) return AbiValidationError.BindExceedsBoSize;
    }

    const target = VaRange{
        .start = op.addr,
        .end = std.math.add(u64, op.addr, op.range) catch return AbiValidationError.VaOutOfBounds,
    };
    if (VaRange.overlaps(target, layout.kernel)) return AbiValidationError.OverlappingVaRegions;
    if (!layout.usc.contains(op.addr, op.range) and !layout.data.contains(op.addr, op.range)) {
        return AbiValidationError.VaOutOfBounds;
    }
}

fn validateTimestampSlot(
    ts: DrmAsahiTimestamp,
    expected_ts_handle: ?u32,
    ts_bo_size: ?u64,
) AbiValidationError!void {
    if (ts.handle == 0) {
        if (ts.offset != 0) return AbiValidationError.InvalidTimestampSlot;
        return;
    }
    const exp = expected_ts_handle orelse return AbiValidationError.InvalidTimestampSlot;
    if (ts.handle != exp) return AbiValidationError.InvalidTimestampSlot;
    const sz = ts_bo_size orelse return AbiValidationError.InvalidTimestampSlot;
    if ((ts.offset & 7) != 0) return AbiValidationError.InvalidTimestampSlot;
    const end = std.math.add(u64, ts.offset, 8) catch return AbiValidationError.InvalidTimestampSlot;
    if (end > sz) return AbiValidationError.InvalidTimestampSlot;
}

/// Offline validation of a serialized `drm_asahi_submit` compute command buffer.
pub fn validateComputeSubmitBuffer(
    layout: *const AgxVaLayout,
    cmdbuf: []const u8,
    max_commands: u32,
    max_attachments: u32,
    expected_ts_handle: ?u32,
    ts_bo_size: ?u64,
) AbiValidationError!u32 {
    if (cmdbuf.len == 0) return AbiValidationError.InvalidSubmitPayload;
    var off: usize = 0;
    var nr_cdm: u32 = 0;
    var nr_hw: u32 = 0;

    while (off < cmdbuf.len) {
        if (off + @sizeOf(DrmAsahiCmdHeader) > cmdbuf.len) return AbiValidationError.InvalidSubmitPayload;
        const hdr = std.mem.bytesToValue(DrmAsahiCmdHeader, cmdbuf[off .. off + @sizeOf(DrmAsahiCmdHeader)]);
        off += @sizeOf(DrmAsahiCmdHeader);
        if (off + hdr.size > cmdbuf.len) return AbiValidationError.InvalidSubmitPayload;

        switch (hdr.cmd_type) {
            DRM_ASAHI_CMD_COMPUTE => {
                if (hdr.size != @sizeOf(DrmAsahiCmdCompute)) return AbiValidationError.InvalidSubmitPayload;
                if (hdr.vdm_barrier != DRM_ASAHI_BARRIER_NONE) return AbiValidationError.InvalidBarrierIndex;
                // Strictly require chained ordering across submits/commands (matches Mesa: cdm_barrier == nr_cdm).
                if (hdr.cdm_barrier != nr_cdm) return AbiValidationError.InvalidBarrierIndex;
                const cmd = std.mem.bytesToValue(DrmAsahiCmdCompute, cmdbuf[off .. off + @sizeOf(DrmAsahiCmdCompute)]);
                if (cmd.flags != 0) return AbiValidationError.NonZeroPadding;
                if (cmd.cdm_ctrl_stream_base == 0 or cmd.cdm_ctrl_stream_end <= cmd.cdm_ctrl_stream_base) {
                    return AbiValidationError.InvalidCdmRange;
                }
                if ((cmd.cdm_ctrl_stream_base & 3) != 0 or (cmd.cdm_ctrl_stream_end & 3) != 0) {
                    return AbiValidationError.InvalidCdmRange;
                }
                const cdm_len = cmd.cdm_ctrl_stream_end - cmd.cdm_ctrl_stream_base;
                if (!layout.data.contains(cmd.cdm_ctrl_stream_base, cdm_len)) {
                    return AbiValidationError.VaOutOfBounds;
                }
                // Phase 1/2 invariant: helper program and sampler heap must stay zeroed.
                if (cmd.sampler_count != 0 or cmd.sampler_heap != 0 or
                    cmd.helper.binary != 0 or cmd.helper.cfg != 0 or cmd.helper.data != 0)
                {
                    return AbiValidationError.InvalidSubmitPayload;
                }
                try validateTimestampSlot(cmd.ts.start, expected_ts_handle, ts_bo_size);
                try validateTimestampSlot(cmd.ts.end, expected_ts_handle, ts_bo_size);
                nr_cdm += 1;
                nr_hw += 1;
            },
            DRM_ASAHI_SET_COMPUTE_ATTACHMENTS => {
                if (hdr.vdm_barrier != DRM_ASAHI_BARRIER_NONE or hdr.cdm_barrier != DRM_ASAHI_BARRIER_NONE) {
                    return AbiValidationError.InvalidBarrierIndex;
                }
                if (hdr.size == 0 or (hdr.size % @sizeOf(DrmAsahiAttachment)) != 0) {
                    return AbiValidationError.InvalidSubmitPayload;
                }
                const count: u32 = hdr.size / @sizeOf(DrmAsahiAttachment);
                if (count > max_attachments) return AbiValidationError.TooManyAttachments;
                for (0..count) |ai| {
                    const aoff = off + ai * @sizeOf(DrmAsahiAttachment);
                    const att = std.mem.bytesToValue(DrmAsahiAttachment, cmdbuf[aoff .. aoff + @sizeOf(DrmAsahiAttachment)]);
                    if (att.pad != 0 or att.flags != 0) return AbiValidationError.NonZeroPadding;
                    if (att.size == 0 or !layout.data.contains(att.pointer, att.size)) {
                        return AbiValidationError.VaOutOfBounds;
                    }
                }
            },
            else => return AbiValidationError.InvalidSubmitPayload,
        }
        off += hdr.size;
    }

    if (nr_hw == 0) return AbiValidationError.InvalidSubmitPayload;
    if (nr_hw > max_commands) return AbiValidationError.TooManyCommands;
    return nr_cdm;
}

// ---------------------------------------------------------------------------
// Offline Unit Tests (verified against Linux aarch64 asahi_drm.h & drm.h)
// ---------------------------------------------------------------------------

test "Asahi DRM UAPI struct sizes, offsets, and ioctl numbers match kernel ABI" {
    try std.testing.expectEqual(@as(usize, 592), @sizeOf(DrmAsahiParamsGlobal));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(DrmAsahiParamsGlobal, "features"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(DrmAsahiParamsGlobal, "gpu_generation"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(DrmAsahiParamsGlobal, "core_masks"));
    try std.testing.expectEqual(@as(usize, 552), @offsetOf(DrmAsahiParamsGlobal, "vm_start"));
    try std.testing.expectEqual(@as(usize, 560), @offsetOf(DrmAsahiParamsGlobal, "vm_end"));
    try std.testing.expectEqual(@as(usize, 568), @offsetOf(DrmAsahiParamsGlobal, "vm_kernel_min_size"));
    try std.testing.expectEqual(@as(usize, 576), @offsetOf(DrmAsahiParamsGlobal, "max_commands_per_submission"));
    try std.testing.expectEqual(@as(usize, 584), @offsetOf(DrmAsahiParamsGlobal, "command_timestamp_frequency_hz"));

    try std.testing.expectEqual(@as(usize, 24), @sizeOf(DrmAsahiGetParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(DrmAsahiGetTime));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(DrmAsahiVmCreate));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(DrmAsahiVmDestroy));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(DrmAsahiGemCreate));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(DrmAsahiGemMmapOffset));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DrmAsahiGemBindOp));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(DrmAsahiVmBind));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(DrmAsahiGemBindObject));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(DrmAsahiQueueCreate));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(DrmAsahiQueueDestroy));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(DrmAsahiSync));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(DrmAsahiCmdHeader));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(DrmAsahiTimestamp));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(DrmAsahiTimestamps));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(DrmAsahiHelperProgram));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(DrmAsahiCmdCompute));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(DrmAsahiCmdCompute, "cdm_ctrl_stream_base"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(DrmAsahiCmdCompute, "cdm_ctrl_stream_end"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(DrmAsahiCmdCompute, "sampler_heap"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(DrmAsahiCmdCompute, "helper"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(DrmAsahiCmdCompute, "ts"));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(DrmAsahiSubmit));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(DrmAsahiAttachment));

    // Exact ioctl numbers verified against kernel headers
    try std.testing.expectEqual(@as(u32, 0x40186440), DRM_IOCTL_ASAHI_GET_PARAMS);
    try std.testing.expectEqual(@as(u32, 0xc0106441), DRM_IOCTL_ASAHI_GET_TIME);
    try std.testing.expectEqual(@as(u32, 0xc0186442), DRM_IOCTL_ASAHI_VM_CREATE);
    try std.testing.expectEqual(@as(u32, 0x40086443), DRM_IOCTL_ASAHI_VM_DESTROY);
    try std.testing.expectEqual(@as(u32, 0x40186444), DRM_IOCTL_ASAHI_VM_BIND);
    try std.testing.expectEqual(@as(u32, 0xc0186445), DRM_IOCTL_ASAHI_GEM_CREATE);
    try std.testing.expectEqual(@as(u32, 0xc0106446), DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET);
    try std.testing.expectEqual(@as(u32, 0xc0286447), DRM_IOCTL_ASAHI_GEM_BIND_OBJECT);
    try std.testing.expectEqual(@as(u32, 0xc0186448), DRM_IOCTL_ASAHI_QUEUE_CREATE);
    try std.testing.expectEqual(@as(u32, 0x40086449), DRM_IOCTL_ASAHI_QUEUE_DESTROY);
    try std.testing.expectEqual(@as(u32, 0x4028644a), DRM_IOCTL_ASAHI_SUBMIT);

    // Core DRM VERSION / GEM / PRIME / SYNCOBJ struct sizes and ioctls
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(DrmVersion));
    try std.testing.expectEqual(@as(u32, 0xc0406400), DRM_IOCTL_VERSION);
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(DrmGemClose));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(DrmPrimeHandle));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(DrmSyncobjCreate));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(DrmSyncobjDestroy));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(DrmSyncobjWait));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(DrmSyncobjArray));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(DrmSyncobjTimelineWait));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(DrmSyncobjTimelineArray));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DrmSyncobjTransfer));

    try std.testing.expectEqual(@as(u32, 0x40086409), DRM_IOCTL_GEM_CLOSE);
    try std.testing.expectEqual(@as(u32, 0xc00c642d), DRM_IOCTL_PRIME_HANDLE_TO_FD);
    try std.testing.expectEqual(@as(u32, 0xc00c642e), DRM_IOCTL_PRIME_FD_TO_HANDLE);
    try std.testing.expectEqual(@as(u32, 0xc00864bf), DRM_IOCTL_SYNCOBJ_CREATE);
    try std.testing.expectEqual(@as(u32, 0xc00864c0), DRM_IOCTL_SYNCOBJ_DESTROY);
    try std.testing.expectEqual(@as(u32, 0xc02864c3), DRM_IOCTL_SYNCOBJ_WAIT);
    try std.testing.expectEqual(@as(u32, 0xc01064c4), DRM_IOCTL_SYNCOBJ_RESET);
    try std.testing.expectEqual(@as(u32, 0xc01064c5), DRM_IOCTL_SYNCOBJ_SIGNAL);
    try std.testing.expectEqual(@as(u32, 0xc03064ca), DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT);
    try std.testing.expectEqual(@as(u32, 0xc01864cb), DRM_IOCTL_SYNCOBJ_QUERY);
    try std.testing.expectEqual(@as(u32, 0xc02064cc), DRM_IOCTL_SYNCOBJ_TRANSFER);
}

test "Asahi 16 KiB UAT VA layout planning, disjointness, guard gaps, and submit validation" {
    var params = DrmAsahiParamsGlobal{
        .features = DRM_ASAHI_FEATURE_SOFT_FAULTS,
        .gpu_generation = 13,
        .gpu_variant = 'D',
        .gpu_revision = 0x20,
        .chip_id = 0x6002,
        .num_dies = 2,
        .num_clusters_total = 8,
        .num_cores_per_cluster = 8,
        .max_frequency_khz = 1_296_000,
        .vm_start = 0x4000,
        .vm_end = 0x7fffff8000,
        .vm_kernel_min_size = 0x10000000, // 256 MiB
        .max_commands_per_submission = 64,
        .command_timestamp_frequency_hz = 1_000_000_000,
    };
    for (0..8) |i| params.core_masks[i] = 0xed;
    try std.testing.expect(params.hasSoftFaults());
    try std.testing.expectEqual(@as(u32, 48), params.activeCoreCount());

    const layout = try planVaLayout(&params, 64 * 1024);
    try std.testing.expectEqual(@as(u64, 0x1_0000_0000), layout.usc.start);
    try std.testing.expectEqual(@as(u64, 0x2_0000_0000), layout.usc.end);
    try std.testing.expect(layout.data.start >= layout.usc.end + 64 * 1024);
    try std.testing.expect(layout.kernel.start >= layout.data.end + 64 * 1024);

    // Valid 16 KiB-aligned bind in data window
    try validateBindOp(&layout, &.{
        .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
        .handle = 1,
        .offset = 0,
        .range = UAT_PAGE_SIZE * 4,
        .addr = layout.data.start,
    }, UAT_PAGE_SIZE * 4);

    // Reject bind exceeding BO size
    try std.testing.expectError(AbiValidationError.BindExceedsBoSize, validateBindOp(&layout, &.{
        .flags = DRM_ASAHI_BIND_READ,
        .handle = 1,
        .offset = UAT_PAGE_SIZE,
        .range = UAT_PAGE_SIZE * 4,
        .addr = layout.data.start,
    }, UAT_PAGE_SIZE * 4));

    // Reject SINGLE_PAGE in Gate 1/2
    try std.testing.expectError(AbiValidationError.SinglePageNotAllowed, validateBindOp(&layout, &.{
        .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_SINGLE_PAGE,
        .handle = 1,
        .offset = 0,
        .range = UAT_PAGE_SIZE,
        .addr = layout.data.start,
    }, UAT_PAGE_SIZE));

    // Reject 4 KiB (non-16 KiB) bind address
    try std.testing.expectError(AbiValidationError.UnalignedUatPage, validateBindOp(&layout, &.{
        .flags = DRM_ASAHI_BIND_READ,
        .handle = 1,
        .offset = 0,
        .range = UAT_PAGE_SIZE,
        .addr = layout.data.start + 4096,
    }, UAT_PAGE_SIZE));

    // Reject binding into kernel-reserved VA window
    try std.testing.expectError(AbiValidationError.OverlappingVaRegions, validateBindOp(&layout, &.{
        .flags = DRM_ASAHI_BIND_READ,
        .handle = 1,
        .offset = 0,
        .range = UAT_PAGE_SIZE,
        .addr = layout.kernel.start,
    }, UAT_PAGE_SIZE));

    // Reject binding into guard gap between USC and data windows
    try std.testing.expectError(AbiValidationError.VaOutOfBounds, validateBindOp(&layout, &.{
        .flags = DRM_ASAHI_BIND_READ,
        .handle = 1,
        .offset = 0,
        .range = UAT_PAGE_SIZE,
        .addr = layout.usc.end,
    }, UAT_PAGE_SIZE));

    // Validate a well-formed single compute command submit buffer with timestamps
    var payload: [@sizeOf(DrmAsahiCmdHeader) + @sizeOf(DrmAsahiCmdCompute)]u8 = undefined;
    const hdr = DrmAsahiCmdHeader{
        .cmd_type = DRM_ASAHI_CMD_COMPUTE,
        .size = @sizeOf(DrmAsahiCmdCompute),
        .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
        .cdm_barrier = 0,
    };
    const cmd = DrmAsahiCmdCompute{
        .cdm_ctrl_stream_base = layout.data.start,
        .cdm_ctrl_stream_end = layout.data.start + 40,
        .ts = .{
            .start = .{ .handle = 7, .offset = 0 },
            .end = .{ .handle = 7, .offset = 8 },
        },
    };
    @memcpy(payload[0..@sizeOf(DrmAsahiCmdHeader)], std.mem.asBytes(&hdr));
    @memcpy(payload[@sizeOf(DrmAsahiCmdHeader)..], std.mem.asBytes(&cmd));
    try std.testing.expectEqual(@as(u32, 1), try validateComputeSubmitBuffer(&layout, &payload, 64, 16, 7, UAT_PAGE_SIZE));

    // Reject unknown timestamp handle or missing ts_bo_size
    try std.testing.expectError(
        AbiValidationError.InvalidTimestampSlot,
        validateComputeSubmitBuffer(&layout, &payload, 64, 16, 99, UAT_PAGE_SIZE),
    );
    try std.testing.expectError(
        AbiValidationError.InvalidTimestampSlot,
        validateComputeSubmitBuffer(&layout, &payload, 64, 16, null, null),
    );

    // Reject misaligned timestamp slot
    var bad_ts_cmd = cmd;
    bad_ts_cmd.ts.end.offset = 4;
    @memcpy(payload[@sizeOf(DrmAsahiCmdHeader)..], std.mem.asBytes(&bad_ts_cmd));
    try std.testing.expectError(
        AbiValidationError.InvalidTimestampSlot,
        validateComputeSubmitBuffer(&layout, &payload, 64, 16, 7, UAT_PAGE_SIZE),
    );
    @memcpy(payload[@sizeOf(DrmAsahiCmdHeader)..], std.mem.asBytes(&cmd));

    // Reject BARRIER_NONE or out-of-order barrier index
    var bad_hdr = hdr;
    bad_hdr.cdm_barrier = DRM_ASAHI_BARRIER_NONE;
    @memcpy(payload[0..@sizeOf(DrmAsahiCmdHeader)], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(
        AbiValidationError.InvalidBarrierIndex,
        validateComputeSubmitBuffer(&layout, &payload, 64, 16, 7, UAT_PAGE_SIZE),
    );
    bad_hdr.cdm_barrier = 2;
    @memcpy(payload[0..@sizeOf(DrmAsahiCmdHeader)], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(
        AbiValidationError.InvalidBarrierIndex,
        validateComputeSubmitBuffer(&layout, &payload, 64, 16, 7, UAT_PAGE_SIZE),
    );
}
