//! Linux AMDKFD (KFD 1.23) kernel ioctl ABI & HSA AQL packet structures.
//! Zero ROCm / zero libhsa-runtime64 / zero libc.

const std = @import("std");
const linux = std.os.linux;

pub const AMDKFD_IOCTL_BASE: u32 = 'K';

fn ioc(dir: u32, nr: u32, size: usize) u32 {
    return (dir << 30) | (@as(u32, @intCast(size)) << 16) | (AMDKFD_IOCTL_BASE << 8) | nr;
}

const IOC_NONE: u32 = 0;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;
const IOC_RW: u32 = 3;

pub const KfdGetVersionArgs = extern struct {
    major_version: u32 = 0,
    minor_version: u32 = 0,
};

pub const KFD_IOC_QUEUE_TYPE_COMPUTE: u32 = 0x0;
pub const KFD_IOC_QUEUE_TYPE_SDMA: u32 = 0x1;
pub const KFD_IOC_QUEUE_TYPE_COMPUTE_AQL: u32 = 0x2;
pub const KFD_MAX_QUEUE_PERCENTAGE: u32 = 100;
pub const KFD_DEFAULT_QUEUE_PRIORITY: u32 = 7;

pub const KfdCreateQueueArgs = extern struct {
    ring_base_address: u64 = 0,
    write_pointer_address: u64 = 0,
    read_pointer_address: u64 = 0,
    doorbell_offset: u64 = 0,

    ring_size: u32 = 0,
    gpu_id: u32 = 0,
    queue_type: u32 = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
    queue_percentage: u32 = KFD_MAX_QUEUE_PERCENTAGE,
    queue_priority: u32 = KFD_DEFAULT_QUEUE_PRIORITY,
    queue_id: u32 = 0,

    eop_buffer_address: u64 = 0,
    eop_buffer_size: u64 = 0,
    ctx_save_restore_address: u64 = 0,
    ctx_save_restore_size: u32 = 0,
    ctl_stack_size: u32 = 0,
    sdma_engine_id: u32 = 0,
    metadata_ring_size: u32 = 0,
};

pub const KfdDestroyQueueArgs = extern struct {
    queue_id: u32 = 0,
    pad: u32 = 0,
};

pub const KfdAvailableMemoryArgs = extern struct {
    available: u64 = 0,
    gpu_id: u32 = 0,
    pad: u32 = 0,
};

pub const KfdProcessDeviceApertures = extern struct {
    lds_base: u64 = 0,
    lds_limit: u64 = 0,
    scratch_base: u64 = 0,
    scratch_limit: u64 = 0,
    gpuvm_base: u64 = 0,
    gpuvm_limit: u64 = 0,
    gpu_id: u32 = 0,
    pad: u32 = 0,
};

pub const KfdGetProcessAperturesNewArgs = extern struct {
    kfd_process_device_apertures_ptr: u64 = 0,
    num_of_nodes: u32 = 0,
    pad: u32 = 0,
};

pub const KfdAcquireVmArgs = extern struct {
    drm_fd: u32 = 0,
    gpu_id: u32 = 0,
};

pub const KFD_IOC_ALLOC_MEM_FLAGS_VRAM: u32 = 1 << 0;
pub const KFD_IOC_ALLOC_MEM_FLAGS_GTT: u32 = 1 << 1;
pub const KFD_IOC_ALLOC_MEM_FLAGS_USERPTR: u32 = 1 << 2;
pub const KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL: u32 = 1 << 3;
pub const KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP: u32 = 1 << 4;

pub const KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE: u32 = 1 << 31;
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE: u32 = 1 << 30;
pub const KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC: u32 = 1 << 29;
pub const KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE: u32 = 1 << 28;
pub const KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM: u32 = 1 << 27;
pub const KFD_IOC_ALLOC_MEM_FLAGS_COHERENT: u32 = 1 << 26;
pub const KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED: u32 = 1 << 25;
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT: u32 = 1 << 24;
pub const KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS: u32 = 1 << 23;

pub const KfdAllocMemoryOfGpuArgs = extern struct {
    va_addr: u64 = 0,
    size: u64 = 0,
    handle: u64 = 0,
    mmap_offset: u64 = 0,
    gpu_id: u32 = 0,
    flags: u32 = 0,
};

pub const KfdFreeMemoryOfGpuArgs = extern struct {
    handle: u64 = 0,
};

pub const KfdMapMemoryToGpuArgs = extern struct {
    handle: u64 = 0,
    device_ids_array_ptr: u64 = 0,
    n_devices: u32 = 0,
    n_success: u32 = 0,
};

pub const KfdUnmapMemoryFromGpuArgs = extern struct {
    handle: u64 = 0,
    device_ids_array_ptr: u64 = 0,
    n_devices: u32 = 0,
    n_success: u32 = 0,
};

pub const KfdGetClockCountersArgs = extern struct {
    gpu_clock_counter: u64 = 0,
    cpu_clock_counter: u64 = 0,
    system_clock_counter: u64 = 0,
    system_clock_freq: u64 = 0,
    gpu_id: u32 = 0,
    pad: u32 = 0,
};

pub const KfdSmiEventsArgs = extern struct {
    gpuid: u32 = 0,
    anon_fd: u32 = 0,
};

pub const KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK: u32 = 1;
pub const KFD_RUNTIME_ENABLE_MODE_TTMP_SAVE_MASK: u32 = 2;

pub const KFD_IOC_EVENT_SIGNAL: u32 = 0;
pub const KFD_IOC_EVENT_HW_EXCEPTION: u32 = 3;
pub const KFD_IOC_EVENT_MEMORY: u32 = 8;

pub const KfdCreateEventArgs = extern struct {
    event_page_offset: u64 = 0,
    event_trigger_data: u32 = 0,
    event_type: u32 = 0,
    auto_reset: u32 = 1,
    node_id: u32 = 0,
    event_id: u32 = 0,
    event_slot_index: u32 = 0,
};

pub const KfdDestroyEventArgs = extern struct {
    event_id: u32 = 0,
    pad: u32 = 0,
};

pub const KfdContextSaveAreaHeader = extern struct {
    control_stack_offset: u32 = 0,
    control_stack_size: u32 = 0,
    wave_state_offset: u32 = 0,
    wave_state_size: u32 = 0,
    debug_offset: u32 = 0,
    debug_size: u32 = 0,
    err_payload_addr: u64 = 0,
    err_event_id: u32 = 0,
    reserved1: u32 = 0,
};

pub const KfdRuntimeEnableArgs = extern struct {
    r_debug: u64 = 0,
    mode_mask: u32 = 0,
    capabilities_mask: u32 = 0,
};

pub const AMDKFD_IOC_GET_VERSION: u32 = ioc(IOC_READ, 0x01, @sizeOf(KfdGetVersionArgs));
pub const AMDKFD_IOC_CREATE_QUEUE: u32 = ioc(IOC_RW, 0x02, @sizeOf(KfdCreateQueueArgs));
pub const AMDKFD_IOC_DESTROY_QUEUE: u32 = ioc(IOC_RW, 0x03, @sizeOf(KfdDestroyQueueArgs));
pub const AMDKFD_IOC_GET_CLOCK_COUNTERS: u32 = ioc(IOC_RW, 0x05, @sizeOf(KfdGetClockCountersArgs));
pub const AMDKFD_IOC_CREATE_EVENT: u32 = ioc(IOC_RW, 0x08, @sizeOf(KfdCreateEventArgs));
pub const AMDKFD_IOC_DESTROY_EVENT: u32 = ioc(IOC_WRITE, 0x09, @sizeOf(KfdDestroyEventArgs));
pub const AMDKFD_IOC_GET_PROCESS_APERTURES_NEW: u32 = ioc(IOC_RW, 0x14, @sizeOf(KfdGetProcessAperturesNewArgs));
pub const AMDKFD_IOC_ACQUIRE_VM: u32 = ioc(IOC_WRITE, 0x15, @sizeOf(KfdAcquireVmArgs));
pub const AMDKFD_IOC_ALLOC_MEMORY_OF_GPU: u32 = ioc(IOC_RW, 0x16, @sizeOf(KfdAllocMemoryOfGpuArgs));
pub const AMDKFD_IOC_FREE_MEMORY_OF_GPU: u32 = ioc(IOC_WRITE, 0x17, @sizeOf(KfdFreeMemoryOfGpuArgs));
pub const AMDKFD_IOC_MAP_MEMORY_TO_GPU: u32 = ioc(IOC_RW, 0x18, @sizeOf(KfdMapMemoryToGpuArgs));
pub const AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: u32 = ioc(IOC_RW, 0x19, @sizeOf(KfdUnmapMemoryFromGpuArgs));
pub const AMDKFD_IOC_SMI_EVENTS: u32 = ioc(IOC_RW, 0x1F, @sizeOf(KfdSmiEventsArgs));
pub const AMDKFD_IOC_AVAILABLE_MEMORY: u32 = ioc(IOC_RW, 0x23, @sizeOf(KfdAvailableMemoryArgs));
pub const AMDKFD_IOC_RUNTIME_ENABLE: u32 = ioc(IOC_RW, 0x25, @sizeOf(KfdRuntimeEnableArgs));

// ============================================================================
// HSA AQL Packet & AMD User Signal & Kernel Descriptor ABI
// ============================================================================

pub const HSA_PACKET_TYPE_VENDOR_SPECIFIC: u16 = 0;
pub const HSA_PACKET_TYPE_INVALID: u16 = 1;
pub const HSA_PACKET_TYPE_KERNEL_DISPATCH: u16 = 2;
pub const HSA_PACKET_TYPE_BARRIER_AND: u16 = 3;
pub const HSA_PACKET_TYPE_AGENT_DISPATCH: u16 = 4;
pub const HSA_PACKET_TYPE_BARRIER_OR: u16 = 5;

pub const HSA_FENCE_SCOPE_NONE: u16 = 0;
pub const HSA_FENCE_SCOPE_AGENT: u16 = 1;
pub const HSA_FENCE_SCOPE_SYSTEM: u16 = 2;

pub fn aqlHeader(pkt_type: u16, barrier: bool, acquire_scope: u16, release_scope: u16) u16 {
    return (pkt_type & 0xff) |
        (if (barrier) @as(u16, 1) << 8 else 0) |
        ((acquire_scope & 3) << 9) |
        ((release_scope & 3) << 11);
}

pub fn aqlSetup(dimensions: u16) u16 {
    return dimensions & 3;
}

/// 64-byte HSA AQL Kernel Dispatch Packet.
/// NOTE: `grid_size_{x,y,z}` are in WORK-ITEMS (not workgroups)!
pub const HsaKernelDispatchPacket = extern struct {
    header: u16 = HSA_PACKET_TYPE_INVALID,
    setup: u16 = 0,
    workgroup_size_x: u16 = 1,
    workgroup_size_y: u16 = 1,
    workgroup_size_z: u16 = 1,
    reserved0: u16 = 0,
    grid_size_x: u32 = 1,
    grid_size_y: u32 = 1,
    grid_size_z: u32 = 1,
    private_segment_size: u32 = 0,
    group_segment_size: u32 = 0,
    kernel_object: u64 = 0,
    kernarg_address: u64 = 0,
    reserved2: u64 = 0,
    completion_signal: u64 = 0,
};

/// 64-byte HSA AQL Barrier-AND Packet.
pub const HsaBarrierAndPacket = extern struct {
    header: u16 = HSA_PACKET_TYPE_INVALID,
    reserved0: u16 = 0,
    reserved1: u32 = 0,
    dep_signal: [5]u64 = .{ 0, 0, 0, 0, 0 },
    reserved2: u64 = 0,
    completion_signal: u64 = 0,
};

pub const AMD_SIGNAL_KIND_INVALID: i64 = 0;
pub const AMD_SIGNAL_KIND_USER: i64 = 1;
pub const AMD_SIGNAL_KIND_DOORBELL: i64 = -1;

/// 64-byte AMD HSA user signal (must be 64-byte aligned in GPU-visible coherent memory).
/// AQL packet `completion_signal` holds the GPU VA of this struct; CP atomically decrements `value`.
pub const AmdHsaSignal = extern struct {
    kind: i64 = AMD_SIGNAL_KIND_USER,
    value: i64 = 0,
    event_mailbox_ptr: u64 = 0,
    event_id: u32 = 0,
    reserved1: u32 = 0,
    start_ts: u64 = 0,
    end_ts: u64 = 0,
    queue_ptr: u64 = 0,
    reserved3: [2]u32 = .{ 0, 0 },
};

pub const AMD_QUEUE_PROPERTIES_ENABLE_TRAP_HANDLER: u32 = 1 << 0;
pub const AMD_QUEUE_PROPERTIES_IS_PTR64: u32 = 1 << 1;
pub const AMD_QUEUE_PROPERTIES_ENABLE_PROFILING: u32 = 1 << 3;

/// 256-byte AMD HSA AQL Queue Descriptor (`amd_queue_t` from ROCr `amd_hsa_queue.h`).
/// CP locates this descriptor from `read_pointer_address - read_dispatch_id_field_base_byte_offset`.
pub const AmdQueue = extern struct {
    // [0..40): hsa_queue_t
    q_type: u32 = 0, // HSA_QUEUE_TYPE_MULTI
    features: u32 = 1, // HSA_QUEUE_FEATURE_KERNEL_DISPATCH
    base_address: u64 = 0,
    doorbell_signal: u64 = 0,
    size: u32 = 0,
    reserved1_0: u32 = 0,
    id: u64 = 0,
    // [40..56): caps + reserved1[3]
    caps: u32 = 0,
    reserved1: [3]u32 = .{ 0, 0, 0 },
    // [56..128): write_dispatch_id & apertures
    write_dispatch_id: u64 = 0,
    group_segment_aperture_base_hi: u32 = 0,
    private_segment_aperture_base_hi: u32 = 0,
    max_cu_id: u32 = 0,
    max_wave_id: u32 = 0,
    max_legacy_doorbell_dispatch_id_plus_1: u64 = 0,
    legacy_doorbell_lock: u32 = 0,
    reserved2: [9]u32 = .{0} ** 9,
    // [128..192): read_dispatch_id & scratch/properties
    read_dispatch_id: u64 = 0,
    read_dispatch_id_field_base_byte_offset: u32 = 128,
    compute_tmpring_size: u32 = 0,
    scratch_resource_descriptor: [4]u32 = .{ 0, 0, 0, 0 },
    scratch_backing_memory_location: u64 = 0,
    scratch_backing_memory_byte_size: u64 = 0,
    scratch_wave64_lane_byte_size: u32 = 0,
    queue_properties: u32 = AMD_QUEUE_PROPERTIES_IS_PTR64,
    reserved4: [2]u32 = .{ 0, 0 },
    // [192..256): inactive signal + trailing reserved5[14]
    queue_inactive_signal: u64 = 0,
    reserved5: [14]u32 = .{0} ** 14,
};

/// 64-byte AMDHSA Kernel Descriptor (`.kd` symbol in `.rodata` of HSACO ELF).
pub const AmdHsaKernelDescriptor = extern struct {
    group_segment_fixed_size: u32,
    private_segment_fixed_size: u32,
    kernarg_size: u32,
    reserved0: [4]u8,
    kernel_code_entry_byte_offset: i64,
    reserved1: [20]u8,
    compute_pgm_rsrc3: u32,
    compute_pgm_rsrc1: u32,
    compute_pgm_rsrc2: u32,
    kernel_code_properties: u16,
    kernarg_preload: u16,
    reserved2: [4]u8,

    pub fn usesDynamicStack(self: *const AmdHsaKernelDescriptor) bool {
        // AMDHSA code object V5/V6: bit 11 is USES_DYNAMIC_STACK; bit 5 is ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER / flat scratch init.
        return (self.kernel_code_properties & (1 << 11)) != 0;
    }

    pub fn isWave32(self: *const AmdHsaKernelDescriptor) bool {
        return (self.kernel_code_properties & (1 << 10)) != 0;
    }
};

pub fn kfdIoctl(fd: i32, req: u32, arg: anytype) !void {
    while (true) {
        const rc = linux.ioctl(fd, req, @intFromPtr(arg));
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err == .SUCCESS) return;
        return switch (err) {
            .NOMEM => error.OutOfDeviceMemory,
            .INVAL => error.KfdInvalidArg,
            .ACCES, .PERM => error.KfdPermissionDenied,
            .BUSY => error.KfdDeviceBusy,
            .FAULT => error.KfdFault,
            .NODEV, .NOENT => error.KfdNoDevice,
            else => error.KfdIoctlFailed,
        };
    }
}

comptime {
    if (@sizeOf(KfdGetVersionArgs) != 8) @compileError("KfdGetVersionArgs size mismatch");
    if (@sizeOf(KfdCreateQueueArgs) != 96) @compileError("KfdCreateQueueArgs size mismatch");
    if (@sizeOf(KfdDestroyQueueArgs) != 8) @compileError("KfdDestroyQueueArgs size mismatch");
    if (@sizeOf(KfdAvailableMemoryArgs) != 16) @compileError("KfdAvailableMemoryArgs size mismatch");
    if (@sizeOf(KfdProcessDeviceApertures) != 56) @compileError("KfdProcessDeviceApertures size mismatch");
    if (@sizeOf(KfdGetProcessAperturesNewArgs) != 16) @compileError("KfdGetProcessAperturesNewArgs size mismatch");
    if (@sizeOf(KfdAcquireVmArgs) != 8) @compileError("KfdAcquireVmArgs size mismatch");
    if (@sizeOf(KfdAllocMemoryOfGpuArgs) != 40) @compileError("KfdAllocMemoryOfGpuArgs size mismatch");
    if (@sizeOf(KfdFreeMemoryOfGpuArgs) != 8) @compileError("KfdFreeMemoryOfGpuArgs size mismatch");
    if (@sizeOf(KfdMapMemoryToGpuArgs) != 24) @compileError("KfdMapMemoryToGpuArgs size mismatch");
    if (@sizeOf(KfdUnmapMemoryFromGpuArgs) != 24) @compileError("KfdUnmapMemoryFromGpuArgs size mismatch");
    if (@sizeOf(HsaKernelDispatchPacket) != 64) @compileError("HsaKernelDispatchPacket size mismatch");
    if (@sizeOf(HsaBarrierAndPacket) != 64) @compileError("HsaBarrierAndPacket size mismatch");
    if (@sizeOf(AmdHsaSignal) != 64) @compileError("AmdHsaSignal size mismatch");
    if (@sizeOf(KfdRuntimeEnableArgs) != 16) @compileError("KfdRuntimeEnableArgs size mismatch");
    if (@sizeOf(KfdCreateEventArgs) != 32) @compileError("KfdCreateEventArgs size mismatch");
    if (@sizeOf(KfdDestroyEventArgs) != 8) @compileError("KfdDestroyEventArgs size mismatch");
    if (@sizeOf(KfdContextSaveAreaHeader) != 40) @compileError("KfdContextSaveAreaHeader size mismatch");
    if (@offsetOf(KfdContextSaveAreaHeader, "err_payload_addr") != 24) @compileError("KfdContextSaveAreaHeader err_payload_addr offset mismatch");
    if (@sizeOf(AmdQueue) != 256) @compileError("AmdQueue size mismatch");
    if (@offsetOf(AmdQueue, "write_dispatch_id") != 56) @compileError("AmdQueue write_dispatch_id offset mismatch");
    if (@offsetOf(AmdQueue, "group_segment_aperture_base_hi") != 64) @compileError("AmdQueue group aperture offset mismatch");
    if (@offsetOf(AmdQueue, "read_dispatch_id") != 128) @compileError("AmdQueue read_dispatch_id offset mismatch");
    if (@offsetOf(AmdQueue, "scratch_resource_descriptor") != 144) @compileError("AmdQueue scratch_resource_descriptor offset mismatch");
    if (@offsetOf(AmdQueue, "queue_properties") != 180) @compileError("AmdQueue queue_properties offset mismatch");
    if (@offsetOf(AmdQueue, "queue_inactive_signal") != 192) @compileError("AmdQueue queue_inactive_signal offset mismatch");
    if (@sizeOf(AmdHsaKernelDescriptor) != 64) @compileError("AmdHsaKernelDescriptor size mismatch");
}

test "KFD ABI struct sizes and AQL header encoding" {
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(KfdCreateQueueArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(KfdAllocMemoryOfGpuArgs));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(HsaKernelDispatchPacket));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(AmdHsaSignal));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(AmdHsaKernelDescriptor));
    const h = aqlHeader(HSA_PACKET_TYPE_KERNEL_DISPATCH, true, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_SYSTEM);
    try std.testing.expectEqual(@as(u16, 2 | (1 << 8) | (2 << 9) | (2 << 11)), h);
}
