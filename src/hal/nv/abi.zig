// Interface definitions from NVIDIA open-gpu-kernel-modules, Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES (MIT). See THIRD_PARTY_NOTICES.md.
//! Compiler-verified Linux NVIDIA Open Kernel Module RM & UVM ABI definitions.
//!
//! Supports explicit versioned RM driver ABI profiles (595.xx, 615.xx, and 620.xx) so
//! struct layout changes across kernel module branches (TSG 20/28/32 B, CtxShare
//! 12/16 B, channel alloc 368/376 B, GR info 496/528 B) are selected
//! explicitly from the queried kernel driver version and verified by unit tests.

const std = @import("std");

pub const NV_OK: u32 = 0x00000000;
pub const NV_WARN_NOTHING_TO_DO: u32 = 0x00010006;

pub const NV_MAX_DEVICES: usize = 32;
pub const NV_MAX_SUBDEVICES: usize = 8;
pub const UVM_PARENT_ID_MAX_SUB_PROCESSORS: usize = 8;
pub const UVM_MAX_GPUS: usize = NV_MAX_DEVICES * UVM_PARENT_ID_MAX_SUB_PROCESSORS; // 256

/// Explicit RM ABI profile selected from the running kernel module version.
/// Unverified driver branches are rejected before issuing version-sensitive RM ioctls.
pub const RmDriverProfile = enum {
    v595, // 595.xx series (TSG=20B, CtxShare=12B, Channel=368B, GR_INFO_V2=496B)
    v615, // 615.xx series (TSG=28B, CtxShare=12B, Channel=376B, GR_INFO_V2=528B)
    v620, // 620.xx series (TSG=32B, CtxShare=16B, Channel=376B, GR_INFO_V2=528B)

    pub fn fromVersionString(ver: []const u8) ?RmDriverProfile {
        const dot = std.mem.indexOfScalar(u8, ver, '.') orelse return null;
        const major = std.fmt.parseInt(u32, ver[0..dot], 10) catch return null;
        return switch (major) {
            595 => .v595,
            615 => .v615,
            620 => .v620,
            else => null,
        };
    }
};

// -----------------------------------------------------------------------------
// Linux ioctl encoding helpers
// -----------------------------------------------------------------------------

pub const NV_IOCTL_MAGIC: u32 = 'F'; // 0x46

pub fn nvIowr(comptime nr: u8, comptime T: type) u32 {
    const size: u32 = @sizeOf(T);
    comptime std.debug.assert(size < (1 << 14));
    return (@as(u32, 3) << 30) | (size << 16) | (NV_IOCTL_MAGIC << 8) | @as(u32, nr);
}

pub const NV_ESC_CARD_INFO: u8 = 200; // 0xc8
pub const NV_ESC_REGISTER_FD: u8 = 201; // 0xc9
pub const NV_ESC_CHECK_VERSION_STR: u8 = 210; // 0xd2
pub const NV_ESC_ATTACH_GPUS_TO_FD: u8 = 212; // 0xd4

pub const NV_ESC_RM_ALLOC_MEMORY: u8 = 0x27;
pub const NV_ESC_RM_FREE: u8 = 0x29;
pub const NV_ESC_RM_CONTROL: u8 = 0x2a;
pub const NV_ESC_RM_ALLOC: u8 = 0x2b;
pub const NV_ESC_RM_DUP_OBJECT: u8 = 0x34;
pub const NV_ESC_RM_MAP_MEMORY: u8 = 0x4e;
pub const NV_ESC_RM_UNMAP_MEMORY: u8 = 0x4f;
pub const NV_ESC_RM_MAP_MEMORY_DMA: u8 = 0x57;
pub const NV_ESC_RM_UNMAP_MEMORY_DMA: u8 = 0x58;

// -----------------------------------------------------------------------------
// RM Class IDs (discovered dynamically via NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2)
// -----------------------------------------------------------------------------

pub const NV01_ROOT_CLIENT: u32 = 0x00000041;
pub const NV01_DEVICE_0: u32 = 0x00000080;
pub const NV20_SUBDEVICE_0: u32 = 0x00002080;
pub const NV01_MEMORY_SYSTEM: u32 = 0x0000003e;
pub const NV01_MEMORY_LOCAL_USER: u32 = 0x00000040;
pub const NV50_MEMORY_VIRTUAL: u32 = 0x000050a0;
pub const FERMI_CONTEXT_SHARE_A: u32 = 0x00009067;
pub const FERMI_VASPACE_A: u32 = 0x000090f1;
pub const KEPLER_CHANNEL_GROUP_A: u32 = 0x0000a06c;

pub const TURING_USERMODE_A: u32 = 0x0000c461;
pub const HOPPER_USERMODE_A: u32 = 0x0000c661;

pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0x0000c56f;
pub const HOPPER_CHANNEL_GPFIFO_A: u32 = 0x0000c86f;
pub const BLACKWELL_CHANNEL_GPFIFO_A: u32 = 0x0000c96f;

pub const AMPERE_COMPUTE_A: u32 = 0x0000c6c0;
pub const AMPERE_COMPUTE_B: u32 = 0x0000c7c0;
pub const ADA_COMPUTE_A: u32 = 0x0000c9c0;
pub const HOPPER_COMPUTE_A: u32 = 0x0000cbc0;
pub const BLACKWELL_COMPUTE_A: u32 = 0x0000cdc0;
pub const BLACKWELL_COMPUTE_B: u32 = 0x0000cec0;

pub const AMPERE_DMA_COPY_A: u32 = 0x0000c6b5;
pub const AMPERE_DMA_COPY_B: u32 = 0x0000c7b5;
pub const HOPPER_DMA_COPY_A: u32 = 0x0000c8b5;
pub const BLACKWELL_DMA_COPY_A: u32 = 0x0000c9b5;
pub const BLACKWELL_DMA_COPY_B: u32 = 0x0000cab5;

// -----------------------------------------------------------------------------
// RM Control Commands & Engine Types
// -----------------------------------------------------------------------------

pub const NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS: u32 = 0x00000201;
pub const NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2: u32 = 0x00000205;
pub const NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID: u32 = 0x00000275;
pub const NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2: u32 = 0x00800292;
pub const NV2080_CTRL_CMD_GPU_GET_NAME_STRING: u32 = 0x20800110;
pub const NV2080_CTRL_CMD_GPU_GET_INFO_V2: u32 = 0x20800102;
pub const NV2080_CTRL_CMD_GR_GET_INFO_V2: u32 = 0x20801228;
pub const NV2080_CTRL_CMD_FB_GET_INFO_V2: u32 = 0x20801303;
pub const NV2080_CTRL_CMD_PERF_BOOST: u32 = 0x2080200a;
pub const NVA06C_CTRL_CMD_GPFIFO_SCHEDULE: u32 = 0xa06c0101;
pub const NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 0xc36f0108;

pub const NV2080_CTRL_PERF_BOOST_FLAGS_CMD_CLEAR: u32 = 0x0;
pub const NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_TO_MAX: u32 = 0x2;
pub const NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_YES: u32 = 1 << 4;
pub const NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_PRIORITY_HIGH: u32 = 1 << 6;
pub const NV2080_CTRL_PERF_BOOST_DURATION_INFINITE: u32 = 0xffffffff;

pub const Nv2080CtrlPerfBoostParams = extern struct {
    flags: u32 = 0,
    duration: u32 = 0,
};

pub const NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID_FLAGS_FORMAT_ASCII: u32 = 0x0;
pub const NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID_FLAGS_FORMAT_BINARY: u32 = 0x2;
pub const NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID_FLAGS_TYPE_SHA1: u32 = 0x0;

pub const NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE: u32 = 0x7;
pub const NV2080_CTRL_FB_INFO_INDEX_HEAP_SIZE: u32 = 0x9;
pub const NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE: u32 = 0x16;

pub const NV2080_CTRL_GR_INFO_INDEX_SM_VERSION: u32 = 0x0c;
pub const NV2080_CTRL_GR_INFO_INDEX_SHADER_PIPE_COUNT: u32 = 0x7;
pub const NV2080_CTRL_GR_INFO_INDEX_SHADER_PIPE_SUB_COUNT: u32 = 0x9;

pub const NV2080_ENGINE_TYPE_GR0: u32 = 0x1;
pub const NV2080_ENGINE_TYPE_COPY0: u32 = 0x9;
pub const NV2080_ENGINE_TYPE_COPY1: u32 = 0xa;
pub const NV2080_ENGINE_TYPE_COPY2: u32 = 0xb;
pub const NV2080_ENGINE_TYPE_COPY3: u32 = 0xc;
pub const NV2080_ENGINE_TYPE_COPY4: u32 = 0xd;

pub const NVC0B5_ALLOCATION_PARAMETERS_VERSION_1: u32 = 0x1;

// NV_RM_API_VERSION_CMD values
pub const NV_RM_API_VERSION_CMD_STRICT: u32 = 0;
pub const NV_RM_API_VERSION_CMD_RELAXED: u32 = '1';
pub const NV_RM_API_VERSION_CMD_QUERY: u32 = '2';

pub const NV_RM_API_VERSION_REPLY_UNRECOGNIZED: u32 = 0;
pub const NV_RM_API_VERSION_REPLY_RECOGNIZED: u32 = 1;

// NVOS32 memory allocation attribute flags (DRF-shifted)
pub const NVOS32_TYPE_IMAGE: u32 = 0x0;
pub const NVOS32_ATTR_LOCATION_VIDMEM: u32 = 0x00000000;
pub const NVOS32_ATTR_LOCATION_PCI: u32 = 0x02000000;
pub const NVOS32_ATTR_COHERENCY_UNCACHED: u32 = 0x00000000;
pub const NVOS32_ATTR_COHERENCY_CACHED: u32 = 0x20000000;
pub const NVOS32_ATTR_COHERENCY_WRITE_COMBINE: u32 = 0x40000000;
pub const NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS: u32 = 0x08000000;
pub const NVOS32_ATTR_PHYSICALITY_CONTIGUOUS: u32 = 0x10000000;
pub const NVOS32_ATTR_PAGE_SIZE_4KB: u32 = 0x00800000;
pub const NVOS32_ATTR_PAGE_SIZE_BIG: u32 = 0x01000000;
pub const NVOS32_ATTR_PAGE_SIZE_HUGE: u32 = 0x01800000;

pub const NVOS32_ATTR2_ZBC_PREFER_NO_ZBC: u32 = 0x1;
pub const NVOS32_ATTR2_GPU_CACHEABLE_YES: u32 = 0x4;
pub const NVOS32_ATTR2_GPU_CACHEABLE_NO: u32 = 0x8;

pub const NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE: u32 = 0x00000100;
pub const NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED: u32 = 0x00004000;
pub const NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED: u32 = 0x00008000;
pub const NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM: u32 = 0x00010000;
pub const NVOS32_ALLOC_FLAGS_VIRTUAL: u32 = 0x00080000;
pub const NVOS32_ALLOC_FLAGS_EXTERNALLY_MANAGED: u32 = 0x00400000;

// VASpace flags
pub const NV_VASPACE_ALLOCATION_INDEX_GPU_NEW: u32 = 0x0;
pub const NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED: u32 = 0x8;
pub const NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING: u32 = 0x40;
pub const NV_VASPACE_ALLOCATION_FLAGS_ALLOW_ZERO_ADDRESS: u32 = 0x100;

// -----------------------------------------------------------------------------
// Hardware Pushbuffer, GPFIFO, USERD, Doorbell, Semaphore & DMA_COPY Encodings
// -----------------------------------------------------------------------------

pub const NVC361_NOTIFY_CHANNEL_PENDING: usize = 0x90;
pub const USERD_GP_GET_OFFSET: usize = 0x88; // valid on C56F; ignored on C96F
pub const USERD_GP_PUT_OFFSET: usize = 0x8c; // valid on both C56F & C96F

pub const NVC56F_DMA_SEC_OP_INC_METHOD: u32 = 0x20000000;
pub const NVC56F_DMA_SEC_OP_NON_INC_METHOD: u32 = 0x60000000;
pub const NVC56F_DMA_SEC_OP_ONE_INC: u32 = 0xa0000000;

pub fn methodHeaderInc(subchannel: u32, method_byte_offset: u32, count: u32) u32 {
    std.debug.assert((method_byte_offset & 3) == 0);
    std.debug.assert(subchannel < 8);
    std.debug.assert(count > 0 and count < 0x1fff);
    return NVC56F_DMA_SEC_OP_INC_METHOD | (count << 16) | (subchannel << 13) | (method_byte_offset >> 2);
}

pub const NVC56F_SET_OBJECT: u32 = 0x0000;
pub const NVC56F_SEM_ADDR_LO: u32 = 0x005c;
pub const NVC56F_SEM_ADDR_HI: u32 = 0x0060;
pub const NVC56F_SEM_PAYLOAD_LO: u32 = 0x0064;
pub const NVC56F_SEM_PAYLOAD_HI: u32 = 0x0068;
pub const NVC56F_SEM_EXECUTE: u32 = 0x006c;

pub const NVC56F_SEM_EXECUTE_OPERATION_ACQUIRE: u32 = 0x0;
pub const NVC56F_SEM_EXECUTE_OPERATION_RELEASE: u32 = 0x1;
pub const NVC56F_SEM_EXECUTE_OPERATION_ACQ_STRICT_GEQ: u32 = 0x2;
pub const NVC56F_SEM_EXECUTE_OPERATION_ACQ_CIRC_GEQ: u32 = 0x3;
pub const NVC56F_SEM_EXECUTE_ACQUIRE_SWITCH_TSG_EN: u32 = 1 << 12;
pub const NVC56F_SEM_EXECUTE_RELEASE_WFI_EN: u32 = 1 << 20;
pub const NVC56F_SEM_EXECUTE_PAYLOAD_SIZE_64BIT: u32 = 1 << 24;
pub const NVC56F_WFI: u32 = 0x0078;

// DMA Copy engine methods (identical addresses on C7B5 and CAB5)
pub const NVC7B5_SET_SEMAPHORE_A: u32 = 0x0240;
pub const NVC7B5_SET_SEMAPHORE_B: u32 = 0x0244;
pub const NVC7B5_SET_SEMAPHORE_PAYLOAD: u32 = 0x0248;
pub const NVC7B5_LAUNCH_DMA: u32 = 0x0300;
pub const NVC7B5_OFFSET_IN_UPPER: u32 = 0x0400;
pub const NVC7B5_OFFSET_IN_LOWER: u32 = 0x0404;
pub const NVC7B5_OFFSET_OUT_UPPER: u32 = 0x0408;
pub const NVC7B5_OFFSET_OUT_LOWER: u32 = 0x040c;
pub const NVC7B5_PITCH_IN: u32 = 0x0410;
pub const NVC7B5_PITCH_OUT: u32 = 0x0414;
pub const NVC7B5_LINE_LENGTH_IN: u32 = 0x0418;
pub const NVC7B5_LINE_COUNT: u32 = 0x041c;

pub const NVC7B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED: u32 = 0x2;
pub const NVC7B5_LAUNCH_DMA_FLUSH_ENABLE_TRUE: u32 = 0x4;
pub const NVC7B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH: u32 = 0x80;
pub const NVC7B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH: u32 = 0x100;

// Compute class methods (identical offsets on AMPERE_COMPUTE_B 0xC7C0 and BLACKWELL_COMPUTE_B 0xCEC0)
pub const NV_COMP_WAIT_FOR_IDLE: u32 = 0x0110;
pub const NV_COMP_INVALIDATE_SHADER_CACHES: u32 = 0x021c;
pub const NV_COMP_SET_SHADER_SHARED_MEMORY_WINDOW_A: u32 = 0x02a0;
pub const NV_COMP_SET_SHADER_SHARED_MEMORY_WINDOW_B: u32 = 0x02a4;
pub const NV_COMP_SEND_PCAS_A: u32 = 0x02b4;
pub const NV_COMP_SEND_PCAS_B: u32 = 0x02b8;
pub const NV_COMP_SEND_SIGNALING_PCAS_B: u32 = 0x02bc;
pub const NV_COMP_SEND_SIGNALING_PCAS2_B: u32 = 0x02c0;
pub const NV_COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A: u32 = 0x02e4;
pub const NV_COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B: u32 = 0x02e8;
pub const NV_COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C: u32 = 0x02ec;
pub const NV_COMP_SET_SPA_VERSION: u32 = 0x0310;
pub const NV_COMP_SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
pub const NV_COMP_SET_SHADER_LOCAL_MEMORY_B: u32 = 0x0794;
pub const NV_COMP_SET_SHADER_LOCAL_MEMORY_WINDOW_A: u32 = 0x07b0;
pub const NV_COMP_SET_SHADER_LOCAL_MEMORY_WINDOW_B: u32 = 0x07b4;
pub const NV_COMP_INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x1698;

pub const NV_COMP_PCAS2_ACTION_SCHEDULE: u32 = 0x2;
pub const NV_COMP_PCAS2_ACTION_PREFETCH_SCHEDULE: u32 = 0x9;
// Instruction (bit 0) | GlobalData (bit 4) | Constant (bit 12)
pub const NV_COMP_INVALIDATE_ALL_CACHES: u32 = (1 << 0) | (1 << 4) | (1 << 12);

// Disjoint 47-bit virtual windows for generic shared/local addressing (outside control_low40 & bulk arenas)
pub const NV_LOCAL_MEM_WINDOW_VA: u64 = 0x0000_7293_0000_0000;
pub const NV_SHARED_MEM_WINDOW_VA: u64 = 0x0000_7294_0000_0000;

/// Encode a 64-bit GPFIFO entry pointing to a pushbuffer slice below 2^40.
/// `pb_va` must be 4-byte aligned and `< 2^40`; `dwords` fits 21 bits.
pub fn encodeGpEntry(pb_va: u64, dwords: u32) u64 {
    std.debug.assert((pb_va & 3) == 0);
    std.debug.assert(pb_va < (@as(u64, 1) << 40));
    std.debug.assert(dwords > 0 and dwords < (@as(u32, 1) << 21));
    const entry0: u32 = @truncate(pb_va & 0xffff_fffc);
    const entry1: u32 = @as(u32, @truncate((pb_va >> 32) & 0xff)) | (dwords << 10);
    return @as(u64, entry0) | (@as(u64, entry1) << 32);
}

// -----------------------------------------------------------------------------
// RM ioctl parameter structs
// -----------------------------------------------------------------------------

pub const NvPciInfo = extern struct {
    domain: u32 = 0,
    bus: u8 = 0,
    slot: u8 = 0,
    function: u8 = 0,
    _pad0: u8 = 0,
    vendor_id: u16 = 0,
    device_id: u16 = 0,
};

pub const NvIoctlCardInfo = extern struct {
    valid: u8 = 0,
    _pad0: [3]u8 = .{0} ** 3,
    pci_info: NvPciInfo = .{},
    gpu_id: u32 = 0,
    interrupt_line: u16 = 0,
    _pad1: [2]u8 = .{0} ** 2,
    reg_address: u64 = 0,
    reg_size: u64 = 0,
    fb_address: u64 = 0,
    fb_size: u64 = 0,
    minor_number: u32 = 0,
    dev_name: [10]u8 = .{0} ** 10,
    _pad2: [2]u8 = .{0} ** 2,
};

pub const NvIoctlRmApiVersion = extern struct {
    cmd: u32 = 0,
    reply: u32 = 0,
    version_string: [64]u8 = .{0} ** 64,
};

pub const Nvos21Parameters = extern struct {
    h_root: u32 = 0,
    h_object_parent: u32 = 0,
    h_object_new: u32 = 0,
    h_class: u32 = 0,
    p_alloc_parms: u64 = 0,
    params_size: u32 = 0,
    status: u32 = 0,
};

pub const Nvos00Parameters = extern struct {
    h_root: u32 = 0,
    h_object_parent: u32 = 0,
    h_object_old: u32 = 0,
    status: u32 = 0,
};

pub const Nvos54Parameters = extern struct {
    h_client: u32 = 0,
    h_object: u32 = 0,
    cmd: u32 = 0,
    flags: u32 = 0,
    params: u64 = 0,
    params_size: u32 = 0,
    status: u32 = 0,
};

pub const Nvos33Parameters = extern struct {
    h_client: u32 = 0,
    h_device: u32 = 0,
    h_memory: u32 = 0,
    _pad0: u32 = 0,
    offset: u64 = 0,
    length: u64 = 0,
    p_linear_address: u64 = 0,
    status: u32 = 0,
    flags: u32 = 0,
};

pub const NvIoctlNvos33ParametersWithFd = extern struct {
    params: Nvos33Parameters = .{},
    fd: i32 = -1,
    _pad0: u32 = 0,
};

pub const Nvos34Parameters = extern struct {
    h_client: u32 = 0,
    h_device: u32 = 0,
    h_memory: u32 = 0,
    _pad0: u32 = 0,
    p_linear_address: u64 = 0,
    status: u32 = 0,
    flags: u32 = 0,
};

pub const NvMemoryAllocationParams = extern struct {
    owner: u32 = 0,
    type: u32 = 0,
    flags: u32 = 0,
    width: u32 = 0,
    height: u32 = 0,
    pitch: i32 = 0,
    attr: u32 = 0,
    attr2: u32 = 0,
    format: u32 = 0,
    compr_covg: u32 = 0,
    zcull_covg: u32 = 0,
    _pad0: u32 = 0,
    range_lo: u64 = 0,
    range_hi: u64 = 0,
    size: u64 = 0,
    alignment: u64 = 0,
    offset: u64 = 0,
    limit: u64 = 0,
    address: u64 = 0,
    ctag_offset: u32 = 0,
    h_va_space: u32 = 0,
    internal_flags: u32 = 0,
    tag: u32 = 0,
    numa_node: i32 = 0,
    _pad1: u32 = 0,
};

pub const Nv0080AllocParameters = extern struct {
    device_id: u32 = 0,
    h_client_share: u32 = 0,
    h_target_client: u32 = 0,
    h_target_device: u32 = 0,
    flags: u32 = 0,
    _pad0: u32 = 0,
    va_space_size: u64 = 0,
    va_start_internal: u64 = 0,
    va_limit_internal: u64 = 0,
    va_mode: u32 = 0,
    _pad1: u32 = 0,
};

pub const Nv2080AllocParameters = extern struct {
    sub_device_id: u32 = 0,
};

pub const NvVaspaceAllocationParameters = extern struct {
    index: u32 = NV_VASPACE_ALLOCATION_INDEX_GPU_NEW,
    flags: u32 = 0,
    va_size: u64 = 0,
    va_start_internal: u64 = 0,
    va_limit_internal: u64 = 0,
    big_page_size: u32 = 0,
    _pad0: u32 = 0,
    va_base: u64 = 0,
    pasid: u32 = 0,
    _pad1: u32 = 0,
};

// Versioned CtxShare allocation structs: 12 B on 595/615 vs 16 B on 620 (trailing NvHandle reserved).
pub const NvCtxshareAllocationParameters = extern struct {
    h_va_space: u32 = 0,
    flags: u32 = 0,
    subctx_id: u32 = 0,
};

pub const NvCtxshareAllocationParameters620 = extern struct {
    h_va_space: u32 = 0,
    flags: u32 = 0,
    subctx_id: u32 = 0,
    reserved: u32 = 0,
};

pub const NvMemoryDescParams = extern struct {
    base: u64 = 0,
    size: u64 = 0,
    address_space: u32 = 0,
    cache_attrib: u32 = 0,
};

// Versioned TSG allocation structs: 20 B on 595, 28 B on 615, 32 B on 620 (NvHandle reserved2 before internalFlags).
pub const NvChannelGroupAllocParams595 = extern struct {
    h_object_error: u32 = 0,
    h_object_ecc_error: u32 = 0,
    h_va_space: u32 = 0,
    engine_type: u32 = 0,
    is_vgpu_plugin: u8 = 0,
    _pad0: [3]u8 = .{0} ** 3,
};

pub const NvChannelGroupAllocParams615 = extern struct {
    h_object_error: u32 = 0,
    h_object_ecc_error: u32 = 0,
    h_va_space: u32 = 0,
    engine_type: u32 = 0,
    is_vgpu_plugin: u8 = 0,
    _pad0: [3]u8 = .{0} ** 3,
    extra_reserved: [2]u32 = .{ 0, 0 },
};

pub const NvChannelGroupAllocParams620 = extern struct {
    h_object_error: u32 = 0,
    h_object_ecc_error: u32 = 0,
    h_va_space: u32 = 0,
    engine_type: u32 = 0,
    is_vgpu_plugin: u8 = 0,
    _pad0: [3]u8 = .{0} ** 3,
    reserved: u32 = 0,
    reserved2: u32 = 0,
    internal_flags: u32 = 0,
};

// Versioned GPFIFO Channel allocation structs: 368 B on 595 vs 376 B on 615!
// 615 inserted `h_handle_va_space` at offset 32, shifting h_userd_memory (32->36),
// userd_offset (64->72), engine_type (128->136), and tpc_config_id (360->368).
pub const NvChannelAllocParams595 = extern struct {
    h_object_error: u32 = 0,
    h_object_buffer: u32 = 0,
    gp_fifo_offset: u64 = 0,
    gp_fifo_entries: u32 = 0,
    flags: u32 = 0,
    h_context_share: u32 = 0,
    h_va_space: u32 = 0,
    h_userd_memory: [NV_MAX_SUBDEVICES]u32 = .{0} ** NV_MAX_SUBDEVICES,
    userd_offset: [NV_MAX_SUBDEVICES]u64 = .{0} ** NV_MAX_SUBDEVICES,
    engine_type: u32 = 0,
    cid: u32 = 0,
    sub_device_id: u32 = 0,
    h_object_ecc_error: u32 = 0,
    instance_mem: NvMemoryDescParams = .{},
    userd_mem: NvMemoryDescParams = .{},
    ramfc_mem: NvMemoryDescParams = .{},
    mthdbuf_mem: NvMemoryDescParams = .{},
    h_phys_channel_group: u32 = 0,
    internal_flags: u32 = 0,
    error_notifier_mem: NvMemoryDescParams = .{},
    ecc_error_notifier_mem: NvMemoryDescParams = .{},
    process_id: u32 = 0,
    sub_process_id: u32 = 0,
    encrypt_iv: [3]u32 = .{0} ** 3,
    decrypt_iv: [3]u32 = .{0} ** 3,
    hmac_nonce: [8]u32 = .{0} ** 8,
    tpc_config_id: u32 = 0,
    _pad_end: u32 = 0,
};

pub const NvChannelAllocParams615 = extern struct {
    h_object_error: u32 = 0,
    h_object_buffer: u32 = 0,
    gp_fifo_offset: u64 = 0,
    gp_fifo_entries: u32 = 0,
    flags: u32 = 0,
    h_context_share: u32 = 0,
    h_va_space: u32 = 0,
    h_handle_va_space: u32 = 0,
    h_userd_memory: [NV_MAX_SUBDEVICES]u32 = .{0} ** NV_MAX_SUBDEVICES,
    _pad_userd: u32 = 0,
    userd_offset: [NV_MAX_SUBDEVICES]u64 = .{0} ** NV_MAX_SUBDEVICES,
    engine_type: u32 = 0,
    cid: u32 = 0,
    sub_device_id: u32 = 0,
    h_object_ecc_error: u32 = 0,
    instance_mem: NvMemoryDescParams = .{},
    userd_mem: NvMemoryDescParams = .{},
    ramfc_mem: NvMemoryDescParams = .{},
    mthdbuf_mem: NvMemoryDescParams = .{},
    h_phys_channel_group: u32 = 0,
    internal_flags: u32 = 0,
    error_notifier_mem: NvMemoryDescParams = .{},
    ecc_error_notifier_mem: NvMemoryDescParams = .{},
    process_id: u32 = 0,
    sub_process_id: u32 = 0,
    encrypt_iv: [3]u32 = .{0} ** 3,
    decrypt_iv: [3]u32 = .{0} ** 3,
    hmac_nonce: [8]u32 = .{0} ** 8,
    tpc_config_id: u32 = 0,
    _pad_end: u32 = 0,
};

pub const Nva06cCtrlGpfifoScheduleParams = extern struct {
    enable: u8 = 1,
    skip_submit: u8 = 0,
    skip_enable: u8 = 0,
};

pub const Nvc36fCtrlCmdGpfifoGetWorkSubmitTokenParams = extern struct {
    work_submit_token: u32 = 0,
};

pub const Nvc0b5AllocationParameters = extern struct {
    version: u32 = NVC0B5_ALLOCATION_PARAMETERS_VERSION_1,
    engine_type: u32 = NV2080_ENGINE_TYPE_COPY0,
};

pub const Nv0000CtrlGpuGetIdInfoV2Params = extern struct {
    gpu_id: u32 = 0,
    gpu_flags: u32 = 0,
    device_instance: u32 = 0,
    sub_device_instance: u32 = 0,
    sli_status: u32 = 0,
    board_id: u32 = 0,
    gpu_instance: u32 = 0,
    numa_id: i32 = 0,
};

pub const Nv0000CtrlGpuGetUuidFromGpuIdParams = extern struct {
    gpu_id: u32 = 0,
    flags: u32 = 0,
    gpu_uuid: [256]u8 = .{0} ** 256,
    uuid_str_len: u32 = 0,
};

pub const Nv0080CtrlGpuGetClasslistV2Params = extern struct {
    num_classes: u32 = 0,
    class_list: [200]u32 = .{0} ** 200,
};

pub const Nv2080CtrlGpuGetNameStringParams = extern struct {
    gpu_name_string_flags: u32 = 0,
    gpu_name_string: [64]u8 = .{0} ** 64,
};

pub const Nv2080CtrlFbInfo = extern struct {
    index: u32 = 0,
    data: u32 = 0,
};

pub const Nv2080CtrlFbGetInfoV2Params = extern struct {
    fb_info_list_size: u32 = 0,
    fb_info_list: [128]Nv2080CtrlFbInfo = .{Nv2080CtrlFbInfo{}} ** 128,
};

pub const Nv2080CtrlGrInfo = extern struct {
    index: u32 = 0,
    data: u32 = 0,
};

pub const Nv2080CtrlGrRouteInfo = extern struct {
    flags: u32 = 0,
    _pad0: u32 = 0,
    route: u64 = 0,
};

// Versioned GR_GET_INFO_V2: 496 B on 595 (59 entries, grRouteInfo @ 480) vs 528 B on 615 (63 entries, grRouteInfo @ 512).
pub const Nv2080CtrlGrGetInfoV2Params595 = extern struct {
    gr_info_list_size: u32 = 0,
    gr_info_list: [59]Nv2080CtrlGrInfo = .{Nv2080CtrlGrInfo{}} ** 59,
    _pad0: u32 = 0,
    gr_route_info: Nv2080CtrlGrRouteInfo = .{},
};

pub const Nv2080CtrlGrGetInfoV2Params615 = extern struct {
    gr_info_list_size: u32 = 0,
    gr_info_list: [63]Nv2080CtrlGrInfo = .{Nv2080CtrlGrInfo{}} ** 63,
    _pad0: u32 = 0,
    gr_route_info: Nv2080CtrlGrRouteInfo = .{},
};

// -----------------------------------------------------------------------------
// Linux /dev/nvidia-uvm ioctl commands and structs (raw command numbers)
// -----------------------------------------------------------------------------

pub const UVM_INITIALIZE: u32 = 0x30000001;
pub const UVM_REGISTER_GPU_VASPACE: u32 = 25;
pub const UVM_UNREGISTER_GPU_VASPACE: u32 = 26;
pub const UVM_REGISTER_CHANNEL: u32 = 27;
pub const UVM_UNREGISTER_CHANNEL: u32 = 28;
pub const UVM_MAP_EXTERNAL_ALLOCATION: u32 = 33;
pub const UVM_FREE: u32 = 34;
pub const UVM_REGISTER_GPU: u32 = 37;
pub const UVM_UNREGISTER_GPU: u32 = 38;
pub const UVM_CREATE_EXTERNAL_RANGE: u32 = 73;
pub const UVM_MM_INITIALIZE: u32 = 75;

pub const UvmGpuMappingTypeDefault: u32 = 0;
pub const UvmGpuMappingTypeReadWriteAtomic: u32 = 1;
pub const UvmGpuMappingTypeReadWrite: u32 = 2;

pub const UvmGpuCachingTypeDefault: u32 = 0;
pub const UvmGpuCachingTypeForceUncached: u32 = 1;
pub const UvmGpuCachingTypeForceCached: u32 = 2;

pub const UvmGpuFormatTypeDefault: u32 = 0;
pub const UvmGpuFormatElementBitsDefault: u32 = 0;
pub const UvmGpuCompressionTypeDefault: u32 = 0;

pub const UvmInitializeParams = extern struct {
    flags: u64 = 0,
    rm_status: u32 = 0,
    _pad0: u32 = 0,
};

pub const UvmMmInitializeParams = extern struct {
    uvm_fd: i32 = -1,
    rm_status: u32 = 0,
};

pub const UvmRegisterGpuParams = extern struct {
    gpu_uuid: [16]u8 = .{0} ** 16,
    numa_enabled: u8 = 0,
    _pad0: [3]u8 = .{0} ** 3,
    numa_node_id: i32 = 0,
    rm_ctrl_fd: i32 = -1,
    h_client: u32 = 0,
    h_smc_part_ref: u32 = 0,
    rm_status: u32 = 0,
};

pub const UvmUnregisterGpuParams = extern struct {
    gpu_uuid: [16]u8 = .{0} ** 16,
    rm_status: u32 = 0,
};

pub const UvmRegisterGpuVaspaceParams = extern struct {
    gpu_uuid: [16]u8 = .{0} ** 16,
    rm_ctrl_fd: i32 = -1,
    h_client: u32 = 0,
    h_va_space: u32 = 0,
    rm_status: u32 = 0,
};

pub const UvmUnregisterGpuVaspaceParams = extern struct {
    gpu_uuid: [16]u8 = .{0} ** 16,
    rm_status: u32 = 0,
};

pub const UvmRegisterChannelParams = extern struct {
    gpu_uuid: [16]u8 = .{0} ** 16,
    rm_ctrl_fd: i32 = -1,
    h_client: u32 = 0,
    h_channel: u32 = 0,
    _pad0: u32 = 0,
    base: u64 = 0,
    length: u64 = 0,
    rm_status: u32 = 0,
    _pad1: u32 = 0,
};

pub const UvmUnregisterChannelParams = extern struct {
    h_client: u32 = 0,
    h_channel: u32 = 0,
    rm_status: u32 = 0,
};

pub const UvmCreateExternalRangeParams = extern struct {
    base: u64 = 0,
    length: u64 = 0,
    rm_status: u32 = 0,
    _pad0: u32 = 0,
};

pub const UvmGpuMappingAttributes = extern struct {
    gpu_uuid: [16]u8 = .{0} ** 16,
    gpu_mapping_type: u32 = UvmGpuMappingTypeDefault,
    gpu_caching_type: u32 = UvmGpuCachingTypeDefault,
    gpu_format_type: u32 = UvmGpuFormatTypeDefault,
    gpu_element_bits: u32 = UvmGpuFormatElementBitsDefault,
    gpu_compression_type: u32 = UvmGpuCompressionTypeDefault,
};

pub const UvmMapExternalAllocationParams = extern struct {
    base: u64 = 0,
    length: u64 = 0,
    offset: u64 = 0,
    per_gpu_attributes: [UVM_MAX_GPUS]UvmGpuMappingAttributes = .{UvmGpuMappingAttributes{}} ** UVM_MAX_GPUS,
    gpu_attributes_count: u64 = 0,
    rm_ctrl_fd: i32 = -1,
    h_client: u32 = 0,
    h_memory: u32 = 0,
    rm_status: u32 = 0,
};

pub const UvmFreeParams = extern struct {
    base: u64 = 0,
    rm_status: u32 = 0,
    _pad0: u32 = 0,
};

/// Status names aligned to NVIDIA nvstatuscodes.h.
pub fn statusName(status: u32) []const u8 {
    return switch (status) {
        0x00000000 => "NV_OK",
        0x0000001c => "NV_ERR_GENERIC",
        0x0000001e => "NV_ERR_INSUFFICIENT_RESOURCES",
        0x0000001f => "NV_ERR_INVALID_ARGUMENT",
        0x00000020 => "NV_ERR_INVALID_BASE",
        0x00000022 => "NV_ERR_INVALID_CLASS",
        0x00000023 => "NV_ERR_INVALID_CLIENT",
        0x00000024 => "NV_ERR_INVALID_COMMAND",
        0x00000025 => "NV_ERR_INVALID_DATA",
        0x00000026 => "NV_ERR_INVALID_DEVICE",
        0x0000002a => "NV_ERR_INVALID_FLAGS",
        0x0000002e => "NV_ERR_INVALID_LIMIT",
        0x00000033 => "NV_ERR_INVALID_OBJECT_HANDLE",
        0x00000034 => "NV_ERR_INVALID_OBJECT_NEW",
        0x00000035 => "NV_ERR_INVALID_OBJECT_OLD",
        0x00000036 => "NV_ERR_INVALID_OBJECT_PARENT",
        0x00000037 => "NV_ERR_INVALID_OFFSET",
        0x00000039 => "NV_ERR_INVALID_PARAMETER",
        0x0000003a => "NV_ERR_INVALID_POINTER",
        0x00000040 => "NV_ERR_INVALID_STATE",
        0x00000051 => "NV_ERR_NO_MEMORY",
        0x00000056 => "NV_ERR_NOT_SUPPORTED",
        0x00000057 => "NV_ERR_OBJECT_NOT_FOUND",
        0x00000059 => "NV_ERR_OPERATING_SYSTEM",
        0x0000005d => "NV_ERR_PAGE_TABLE_NOT_AVAIL",
        0x00000065 => "NV_ERR_TIMEOUT",
        0x00010006 => "NV_WARN_NOTHING_TO_DO",
        else => "NV_ERR_UNKNOWN",
    };
}

// -----------------------------------------------------------------------------
// Compile-time & unit-test ABI assertions matching 595.112.07, 615.78.08 & 620.85.02 headers
// -----------------------------------------------------------------------------

test "NVIDIA RM & UVM ABI struct sizes and offsets (595, 615 & 620 profiles)" {
    try std.testing.expectEqual(@as(?RmDriverProfile, .v595), RmDriverProfile.fromVersionString("595.112.07"));
    try std.testing.expectEqual(@as(?RmDriverProfile, .v615), RmDriverProfile.fromVersionString("615.78.08"));
    try std.testing.expectEqual(@as(?RmDriverProfile, .v620), RmDriverProfile.fromVersionString("620.85.02"));
    try std.testing.expectEqual(@as(?RmDriverProfile, null), RmDriverProfile.fromVersionString("550.90.07"));
    try std.testing.expectEqual(@as(?RmDriverProfile, null), RmDriverProfile.fromVersionString("625.00.00"));

    // Core RM structs
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(NvIoctlCardInfo));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(NvIoctlRmApiVersion));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Nvos21Parameters));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(Nvos00Parameters));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Nvos54Parameters));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(Nvos33Parameters));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(NvIoctlNvos33ParametersWithFd));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Nvos34Parameters));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(NvMemoryAllocationParams));
    try std.testing.expectEqual(@as(usize, 120), @offsetOf(NvMemoryAllocationParams, "numa_node"));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(NvVaspaceAllocationParameters));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(NvVaspaceAllocationParameters, "pasid"));

    // Versioned TSG & CtxShare structs (TSG: 20/28/32 B; CtxShare: 12/16 B)
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(NvChannelGroupAllocParams595));
    try std.testing.expectEqual(@as(usize, 28), @sizeOf(NvChannelGroupAllocParams615));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(NvChannelGroupAllocParams620));
    try std.testing.expectEqual(@as(usize, 20), @offsetOf(NvChannelGroupAllocParams620, "reserved"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(NvChannelGroupAllocParams620, "reserved2"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(NvChannelGroupAllocParams620, "internal_flags"));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(NvCtxshareAllocationParameters));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(NvCtxshareAllocationParameters620));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(NvCtxshareAllocationParameters620, "subctx_id"));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(NvCtxshareAllocationParameters620, "reserved"));

    // Versioned Channel structs (368 B on 595 vs 376 B on 615)
    try std.testing.expectEqual(@as(usize, 368), @sizeOf(NvChannelAllocParams595));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(NvChannelAllocParams595, "h_context_share"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(NvChannelAllocParams595, "h_va_space"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(NvChannelAllocParams595, "h_userd_memory"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(NvChannelAllocParams595, "userd_offset"));
    try std.testing.expectEqual(@as(usize, 128), @offsetOf(NvChannelAllocParams595, "engine_type"));
    try std.testing.expectEqual(@as(usize, 360), @offsetOf(NvChannelAllocParams595, "tpc_config_id"));

    try std.testing.expectEqual(@as(usize, 376), @sizeOf(NvChannelAllocParams615));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(NvChannelAllocParams615, "h_context_share"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(NvChannelAllocParams615, "h_va_space"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(NvChannelAllocParams615, "h_handle_va_space"));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(NvChannelAllocParams615, "h_userd_memory"));
    try std.testing.expectEqual(@as(usize, 72), @offsetOf(NvChannelAllocParams615, "userd_offset"));
    try std.testing.expectEqual(@as(usize, 136), @offsetOf(NvChannelAllocParams615, "engine_type"));
    try std.testing.expectEqual(@as(usize, 368), @offsetOf(NvChannelAllocParams615, "tpc_config_id"));

    // Versioned GR_GET_INFO_V2 structs (496 B on 595 vs 528 B on 615)
    try std.testing.expectEqual(@as(usize, 496), @sizeOf(Nv2080CtrlGrGetInfoV2Params595));
    try std.testing.expectEqual(@as(usize, 480), @offsetOf(Nv2080CtrlGrGetInfoV2Params595, "gr_route_info"));
    try std.testing.expectEqual(@as(usize, 528), @sizeOf(Nv2080CtrlGrGetInfoV2Params615));
    try std.testing.expectEqual(@as(usize, 512), @offsetOf(Nv2080CtrlGrGetInfoV2Params615, "gr_route_info"));

    // Schedule / token / copy alloc / UVM channel registration
    try std.testing.expectEqual(@as(usize, 3), @sizeOf(Nva06cCtrlGpfifoScheduleParams));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(Nvc36fCtrlCmdGpfifoGetWorkSubmitTokenParams));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(Nvc0b5AllocationParameters));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(UvmRegisterChannelParams));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(UvmRegisterChannelParams, "base"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(UvmRegisterChannelParams, "length"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(UvmRegisterChannelParams, "rm_status"));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(UvmUnregisterChannelParams));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(UvmMmInitializeParams));
    try std.testing.expectEqual(@as(usize, 9264), @sizeOf(UvmMapExternalAllocationParams));
}
