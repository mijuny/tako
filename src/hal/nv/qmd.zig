// Bit positions from NVIDIA open-gpu-doc, Copyright (c) 2020, 2025 NVIDIA CORPORATION (MIT). See THIRD_PARTY_NOTICES.md.
//! NVIDIA QMDv3 (Ampere `0xC7C0`, 256 B) and QMDv5 (Blackwell `0xCEC0`, 384 B)
//! descriptor builders and Constant Buffer 0 (CB0) driver header builders.
//!
//! Bit offsets are pinned directly against the NVIDIA open-gpu-doc (MIT)
//! class headers `clc7c0qmd.h` (NVC7C0_QMDV03_00_*) and `clcec0qmd.h` (NVCEC0_QMDV05_00_*).

const std = @import("std");
const abi = @import("abi.zig");

pub const QmdError = error{
    FieldOverflow,
    InvalidAlignment,
    InvalidDimensions,
    SharedMemoryTooLarge,
    Cb0Overflow,
};

pub const MembarType = enum(u2) {
    l1_none = 0,
    l1_sysmembar = 1,
    l1_membar = 3,
};

pub const QmdDesc = struct {
    /// 256-byte aligned GPU VA of kernel `.text` instructions.
    program_va: u64,
    /// Size of kernel `.text` instructions in bytes (used for prefetch size).
    program_size: u32,
    /// 256-byte aligned GPU VA of Constant Buffer 0 (driver header + kernel args).
    cb0_va: u64,
    /// Size of Constant Buffer 0 in bytes (rounded up to 16 B, max 64 KiB).
    cb0_size: u32,
    /// CTA grid dimensions (x, y, z), each >= 1.
    grid: [3]u32,
    /// CTA thread block dimensions (x, y, z), each >= 1.
    block: [3]u32,
    /// Register count per thread (1..255).
    reg_count: u16,
    /// Hardware barrier count (0..16).
    barrier_count: u8 = 1,
    /// Effective shared memory size in bytes (128-byte aligned, >= 1024).
    shared_mem_bytes: u32,
    /// Local memory high size per thread in bytes (0 when stack/local == 0).
    local_mem_high_bytes: u32 = 0,
    /// Raw RM SM version (`0x0806` for Ampere sm_86, `0x0a04` for Blackwell sm_120).
    sm_version: u32,
    /// Completion memory barrier scope (defaults to full sysmembar for standalone dispatches).
    membar_type: MembarType = .l1_sysmembar,
    /// Invalidate texture header/sampler/data caches on launch (false keeps __ldg weight cache hot).
    invalidate_tex_caches: bool = true,
    /// Invalidate L1 shader data cache on launch (needed on graph entry / after producer barrier).
    invalidate_shader_data_cache: bool = true,
    /// Invalidate CB0 constant cache on launch (false when CB0 is immutable in VRAM).
    invalidate_cb0: bool = true,
    /// Enable CB0 pre-prefetch on QMDv5 (`CONSTANT_BUFFER_PREFETCH = PREFETCH_PRE`).
    prefetch_cb0: bool = false,
    /// Enable `CWD_MEMBAR_TASK_CHASING_ENABLE` on QMDv5 chained dispatches.
    task_chasing: bool = false,
};

/// Set inclusive bit range `[lo..hi]` inside a little-endian `u32` word slice.
/// Validates that `val` fits in `(hi - lo + 1)` bits before writing.
pub fn setBits(words: []u32, comptime lo: u32, comptime hi: u32, val: u64) QmdError!void {
    comptime std.debug.assert(hi >= lo);
    const width: u32 = hi - lo + 1;
    comptime std.debug.assert(width <= 64);

    if (width < 64) {
        const max_val: u64 = (@as(u64, 1) << @intCast(width)) - 1;
        if (val > max_val) return QmdError.FieldOverflow;
    }

    var bit_pos: u32 = lo;
    var remaining: u32 = width;
    var v: u64 = val;

    while (remaining > 0) {
        const word_idx: usize = bit_pos / 32;
        const bit_in_word: u5 = @intCast(bit_pos % 32);
        const avail: u32 = 32 - @as(u32, bit_in_word);
        const take: u32 = @min(remaining, avail);

        const chunk_mask: u32 = if (take == 32) 0xffff_ffff else ((@as(u32, 1) << @intCast(take)) - 1);
        const chunk_val: u32 = @as(u32, @truncate(v)) & chunk_mask;

        words[word_idx] = (words[word_idx] & ~(chunk_mask << bit_in_word)) | (chunk_val << bit_in_word);

        bit_pos += take;
        remaining -= take;
        if (take == 64) {
            v = 0;
        } else {
            v >>= @intCast(take);
        }
    }
}

/// Extract inclusive bit range `[lo..hi]` (helper for unit tests & verification).
fn getBits(words: []const u32, comptime lo: u32, comptime hi: u32) u64 {
    comptime std.debug.assert(hi >= lo);
    const width: u32 = hi - lo + 1;
    comptime std.debug.assert(width <= 64);
    var bit_pos: u32 = lo;
    var remaining: u32 = width;
    var shift_out: u7 = 0;
    var acc: u64 = 0;

    while (remaining > 0) {
        const word_idx: usize = bit_pos / 32;
        const bit_in_word: u5 = @intCast(bit_pos % 32);
        const avail: u32 = 32 - @as(u32, bit_in_word);
        const take: u32 = @min(remaining, avail);
        const chunk_mask: u32 = if (take == 32) 0xffff_ffff else ((@as(u32, 1) << @intCast(take)) - 1);
        const chunk: u64 = (words[word_idx] >> bit_in_word) & chunk_mask;
        acc |= chunk << @intCast(shift_out);
        bit_pos += take;
        remaining -= take;
        shift_out += @intCast(take);
    }
    return acc;
}

fn smConfigSharedMemCode(shared_bytes: u32) QmdError!u32 {
    if (shared_bytes <= 32 * 1024) return (32 * 1024) / 4096 + 1; // 9 (32 KiB)
    if (shared_bytes <= 64 * 1024) return (64 * 1024) / 4096 + 1; // 17 (64 KiB)
    if (shared_bytes <= 100 * 1024) return (100 * 1024) / 4096 + 1; // 26 (0x1a, 100 KiB)
    return QmdError.SharedMemoryTooLarge;
}

fn sassVersionByte(sm_version: u32) u32 {
    return ((sm_version & 0xf00) >> 4) | (sm_version & 0xf);
}

fn validateCommon(d: QmdDesc) QmdError!void {
    if ((d.program_va & 0xff) != 0) return QmdError.InvalidAlignment;
    if ((d.cb0_va & 0xff) != 0) return QmdError.InvalidAlignment;
    if (d.grid[0] == 0 or d.grid[1] == 0 or d.grid[2] == 0) return QmdError.InvalidDimensions;
    if (d.block[0] == 0 or d.block[1] == 0 or d.block[2] == 0) return QmdError.InvalidDimensions;
    if (d.block[0] > 1024 or d.block[1] > 1024 or d.block[2] > 64) return QmdError.InvalidDimensions;
    if (d.block[0] * d.block[1] * d.block[2] > 1024) return QmdError.InvalidDimensions;
    if ((d.shared_mem_bytes & 0x7f) != 0) return QmdError.InvalidAlignment;
    if (d.cb0_size == 0 or d.cb0_size > 65536) return QmdError.Cb0Overflow;
}

/// Build a 256-byte QMD V03.00 descriptor (`AMPERE_COMPUTE_B` `0xC7C0`).
pub fn buildQmdV3(d: QmdDesc) QmdError![64]u32 {
    try validateCommon(d);
    var q: [64]u32 = .{0} ** 64;

    const smem_cfg = try smConfigSharedMemCode(d.shared_mem_bytes);
    const target_smem_cfg: u32 = if (d.shared_mem_bytes > 32 * 1024) 0x1a else smem_cfg;
    const cb0_aligned = std.mem.alignForward(u32, d.cb0_size, 16);
    const prefetch_blocks: u32 = @min((d.program_size + 255) >> 8, 0x1ff);
    const prefetch_va = d.program_va >> 8;

    try setBits(&q, 128, 133, 0x3f); // QMD_GROUP_ID
    try setBits(&q, 134, 134, 1); // SM_GLOBAL_CACHING_ENABLE
    if (d.invalidate_tex_caches) {
        try setBits(&q, 186, 186, 1); // INVALIDATE_TEXTURE_HEADER_CACHE
        try setBits(&q, 187, 187, 1); // INVALIDATE_TEXTURE_SAMPLER_CACHE
        try setBits(&q, 188, 188, 1); // INVALIDATE_TEXTURE_DATA_CACHE
    }
    if (d.invalidate_shader_data_cache) {
        try setBits(&q, 189, 189, 1); // INVALIDATE_SHADER_DATA_CACHE
    }
    try setBits(&q, 256, 287, prefetch_va & 0xffff_ffff); // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
    try setBits(&q, 368, 369, @intFromEnum(d.membar_type)); // CWD_MEMBAR_TYPE
    try setBits(&q, 378, 378, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
    try setBits(&q, 382, 382, 1); // SAMPLER_INDEX = VIA_HEADER_INDEX
    try setBits(&q, 384, 415, d.grid[0]); // CTA_RASTER_WIDTH
    try setBits(&q, 416, 431, d.grid[1]); // CTA_RASTER_HEIGHT
    try setBits(&q, 448, 463, d.grid[2]); // CTA_RASTER_DEPTH
    try setBits(&q, 544, 561, d.shared_mem_bytes); // SHARED_MEMORY_SIZE
    try setBits(&q, 562, 567, smem_cfg); // MIN_SM_CONFIG_SHARED_MEM_SIZE
    try setBits(&q, 569, 574, 0x1a); // MAX_SM_CONFIG_SHARED_MEM_SIZE (100 KiB)
    try setBits(&q, 576, 579, 0); // QMD_VERSION = 0
    try setBits(&q, 580, 583, 3); // QMD_MAJOR_VERSION = 3
    try setBits(&q, 592, 607, d.block[0]); // CTA_THREAD_DIMENSION0
    try setBits(&q, 608, 623, d.block[1]); // CTA_THREAD_DIMENSION1
    try setBits(&q, 624, 639, d.block[2]); // CTA_THREAD_DIMENSION2
    try setBits(&q, 640, 640, 1); // CONSTANT_BUFFER_VALID(0)
    try setBits(&q, 648, 656, d.reg_count); // REGISTER_COUNT_V
    try setBits(&q, 657, 662, target_smem_cfg); // TARGET_SM_CONFIG_SHARED_MEM_SIZE
    try setBits(&q, 763, 767, d.barrier_count); // BARRIER_COUNT
    try setBits(&q, 1024, 1055, d.cb0_va & 0xffff_ffff); // CONSTANT_BUFFER_ADDR_LOWER(0)
    try setBits(&q, 1056, 1072, d.cb0_va >> 32); // CONSTANT_BUFFER_ADDR_UPPER(0)
    if (d.invalidate_cb0) {
        try setBits(&q, 1074, 1074, 1); // CONSTANT_BUFFER_INVALIDATE(0)
    }
    try setBits(&q, 1075, 1087, cb0_aligned >> 4); // CONSTANT_BUFFER_SIZE_SHIFTED4(0)
    try setBits(&q, 1536, 1567, d.program_va & 0xffff_ffff); // PROGRAM_ADDRESS_LOWER
    try setBits(&q, 1568, 1584, d.program_va >> 32); // PROGRAM_ADDRESS_UPPER
    try setBits(&q, 1600, 1623, d.local_mem_high_bytes); // SHADER_LOCAL_MEMORY_HIGH_SIZE
    try setBits(&q, 1632, 1640, prefetch_va >> 32); // PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED
    try setBits(&q, 1641, 1649, prefetch_blocks); // PROGRAM_PREFETCH_SIZE
    try setBits(&q, 1656, 1663, sassVersionByte(d.sm_version)); // SASS_VERSION

    return q;
}

/// Build a 384-byte QMD V05.00 descriptor (`BLACKWELL_COMPUTE_B` `0xCEC0`, placed in 512 B aligned slot).
pub fn buildQmdV5(d: QmdDesc) QmdError![96]u32 {
    try validateCommon(d);
    var q: [96]u32 = .{0} ** 96;

    const smem_cfg = try smConfigSharedMemCode(d.shared_mem_bytes);
    const target_smem_cfg: u32 = if (d.shared_mem_bytes > 32 * 1024) 0x1a else smem_cfg;
    const cb0_aligned = std.mem.alignForward(u32, d.cb0_size, 16);
    const prefetch_blocks: u32 = @min((d.program_size + 255) >> 8, 0x1ff);
    const prog_shifted4 = d.program_va >> 4;
    const cb0_shifted6 = d.cb0_va >> 6;
    const prefetch_va = d.program_va >> 8;

    try setBits(&q, 144, 149, 0x3f); // QMD_GROUP_ID
    try setBits(&q, 151, 153, 2); // QMD_TYPE = GRID_CTA (0x2)
    if (d.task_chasing) {
        try setBits(&q, 350, 350, 1); // CWD_MEMBAR_TASK_CHASING_ENABLE = TRUE
    }
    try setBits(&q, 448, 455, sassVersionByte(d.sm_version)); // SASS_VERSION
    try setBits(&q, 456, 456, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
    try setBits(&q, 457, 457, 1); // SAMPLER_INDEX = VIA_HEADER_INDEX
    try setBits(&q, 464, 467, 0); // QMD_MINOR_VERSION = 0
    try setBits(&q, 468, 471, 5); // QMD_MAJOR_VERSION = 5
    if (d.invalidate_tex_caches) {
        try setBits(&q, 472, 472, 1); // INVALIDATE_TEXTURE_HEADER_CACHE
        try setBits(&q, 473, 473, 1); // INVALIDATE_TEXTURE_SAMPLER_CACHE
        try setBits(&q, 474, 474, 1); // INVALIDATE_TEXTURE_DATA_CACHE
    }
    if (d.invalidate_shader_data_cache) {
        try setBits(&q, 475, 475, 1); // INVALIDATE_SHADER_DATA_CACHE
    }
    try setBits(&q, 624, 625, @intFromEnum(d.membar_type)); // CWD_MEMBAR_TYPE
    try setBits(&q, 1024, 1055, prog_shifted4 & 0xffff_ffff); // PROGRAM_ADDRESS_LOWER_SHIFTED4
    try setBits(&q, 1056, 1076, prog_shifted4 >> 32); // PROGRAM_ADDRESS_UPPER_SHIFTED4
    try setBits(&q, 1077, 1085, prefetch_blocks); // PROGRAM_PREFETCH_SIZE
    try setBits(&q, 1088, 1103, d.block[0]); // CTA_THREAD_DIMENSION0
    try setBits(&q, 1104, 1119, d.block[1]); // CTA_THREAD_DIMENSION1
    try setBits(&q, 1120, 1127, d.block[2]); // CTA_THREAD_DIMENSION2
    try setBits(&q, 1128, 1136, d.reg_count); // REGISTER_COUNT
    try setBits(&q, 1137, 1141, d.barrier_count); // BARRIER_COUNT
    try setBits(&q, 1152, 1162, d.shared_mem_bytes >> 7); // SHARED_MEMORY_SIZE_SHIFTED7
    try setBits(&q, 1163, 1168, smem_cfg); // MIN_SM_CONFIG_SHARED_MEM_SIZE
    try setBits(&q, 1169, 1174, 0x1a); // MAX_SM_CONFIG_SHARED_MEM_SIZE (100 KiB)
    try setBits(&q, 1175, 1180, target_smem_cfg); // TARGET_SM_CONFIG_SHARED_MEM_SIZE
    try setBits(&q, 1200, 1215, (d.local_mem_high_bytes + 15) >> 4); // SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4
    try setBits(&q, 1248, 1279, d.grid[0]); // GRID_WIDTH
    try setBits(&q, 1280, 1295, d.grid[1]); // GRID_HEIGHT
    try setBits(&q, 1312, 1327, d.grid[2]); // GRID_DEPTH
    try setBits(&q, 1344, 1375, cb0_shifted6 & 0xffff_ffff); // CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6(0)
    try setBits(&q, 1376, 1394, cb0_shifted6 >> 32); // CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6(0)
    try setBits(&q, 1395, 1407, cb0_aligned >> 4); // CONSTANT_BUFFER_SIZE_SHIFTED4(0)
    try setBits(&q, 1856, 1856, 1); // CONSTANT_BUFFER_VALID(0)
    if (d.prefetch_cb0) {
        try setBits(&q, 1857, 1858, 1); // CONSTANT_BUFFER_PREFETCH(0) = PREFETCH_PRE
    }
    if (d.invalidate_cb0) {
        try setBits(&q, 1859, 1859, 1); // CONSTANT_BUFFER_INVALIDATE(0)
    }
    try setBits(&q, 1888, 1919, prefetch_va & 0xffff_ffff); // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
    try setBits(&q, 1920, 1936, prefetch_va >> 32); // PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED

    return q;
}

/// Link `parent` QMDv3 to execute `child_qmd_va` automatically on completion (`DEPENDENT_QMD0`).
pub fn chainQmdV3(parent: *[64]u32, child_qmd_va: u64, prefetch: bool) QmdError!void {
    if ((child_qmd_va & 0xff) != 0 or child_qmd_va >= (@as(u64, 1) << 40)) return QmdError.InvalidAlignment;
    try setBits(parent, 480, 511, child_qmd_va >> 8); // DEPENDENT_QMD0_POINTER
    try setBits(parent, 512, 512, 1); // DEPENDENT_QMD0_ENABLE = TRUE
    try setBits(parent, 513, 515, 1); // DEPENDENT_QMD0_ACTION = QMD_SCHEDULE
    try setBits(parent, 516, 516, if (prefetch) 1 else 0); // DEPENDENT_QMD0_PREFETCH
}

/// Link `parent` QMDv5 to execute `child_qmd_va` automatically on completion (`DEPENDENT_QMD0`).
pub fn chainQmdV5(parent: *[96]u32, child_qmd_va: u64, prefetch: bool) QmdError!void {
    if ((child_qmd_va & 0xff) != 0 or child_qmd_va >= (@as(u64, 1) << 40)) return QmdError.InvalidAlignment;
    try setBits(parent, 336, 336, 1); // DEPENDENT_QMD0_ENABLE = TRUE
    try setBits(parent, 337, 339, 1); // DEPENDENT_QMD0_ACTION = QMD_SCHEDULE
    try setBits(parent, 340, 340, if (prefetch) 1 else 0); // DEPENDENT_QMD0_PREFETCH
    try setBits(parent, 384, 415, child_qmd_va >> 8); // DEPENDENT_QMD0_POINTER
}

/// Configure 64-bit system-visible `FE_SYSMEMBAR` semaphore release on QMDv3 completion (`RELEASE0`).
/// Requires `sem_va < 2^40` and 8-byte aligned.
pub fn setRelease0V3(q: *[64]u32, sem_va: u64, payload: u64) QmdError!void {
    if ((sem_va & 7) != 0 or sem_va >= (@as(u64, 1) << 40)) return QmdError.InvalidAlignment;
    try setBits(q, 768, 799, sem_va & 0xffff_ffff); // RELEASE0_ADDRESS_LOWER
    try setBits(q, 800, 807, sem_va >> 32); // RELEASE0_ADDRESS_UPPER
    try setBits(q, 819, 819, 1); // RELEASE0_MEMBAR_TYPE = FE_SYSMEMBAR
    try setBits(q, 823, 823, 1); // RELEASE0_ENABLE = TRUE
    try setBits(q, 829, 829, 1); // RELEASE0_PAYLOAD64B = TRUE
    try setBits(q, 830, 831, 2); // RELEASE0_STRUCTURE_SIZE = TWO_WORDS (64b payload)
    try setBits(q, 832, 863, payload & 0xffff_ffff); // RELEASE0_PAYLOAD_LOWER
    try setBits(q, 864, 895, payload >> 32); // RELEASE0_PAYLOAD_UPPER
}

/// Configure 64-bit system-visible `FE_SYSMEMBAR` semaphore release on QMDv5 completion (`RELEASE0`).
pub fn setRelease0V5(q: *[96]u32, sem_va: u64, payload: u64) QmdError!void {
    if ((sem_va & 7) != 0) return QmdError.InvalidAlignment;
    try setBits(q, 288, 288, 1); // RELEASE_ENABLE(0) = TRUE
    try setBits(q, 289, 290, 2); // RELEASE_STRUCTURE_SIZE(0) = TWO_WORDS (64b payload)
    try setBits(q, 291, 291, 1); // RELEASE_MEMBAR_TYPE(0) = FE_SYSMEMBAR
    try setBits(q, 300, 300, 1); // RELEASE_PAYLOAD64B(0) = TRUE
    try setBits(q, 480, 511, sem_va & 0xffff_ffff); // RELEASE_SEMAPHORE0_ADDR_LOWER
    try setBits(q, 512, 536, sem_va >> 32); // RELEASE_SEMAPHORE0_ADDR_UPPER
    try setBits(q, 544, 575, payload & 0xffff_ffff); // RELEASE_SEMAPHORE0_PAYLOAD_LOWER
    try setBits(q, 576, 607, payload >> 32); // RELEASE_SEMAPHORE0_PAYLOAD_UPPER
}

pub const Cb0Arch = enum {
    sm_86, // Ampere (param_base = 0x160)
    sm_120, // Blackwell (param_base = 0x380)
};

fn writeLe32(buf: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], v, .little);
}

fn writeLe64(buf: []u8, off: usize, v: u64) void {
    std.mem.writeInt(u64, buf[off..][0..8], v, .little);
}

/// Populate Constant Buffer 0 (`c[0x0]`) driver header and user parameter block.
/// Offsets verified directly against `cuobjdump --dump-sass` on both `sm_86` and `sm_120`.
pub fn populateCb0(
    buf: []u8,
    arch: Cb0Arch,
    cb0_template: []const u8,
    grid: [3]u32,
    block: [3]u32,
    param_base: u16,
    args: []const u8,
) QmdError!void {
    const param_end = @as(usize, param_base) + args.len;
    if (param_end > buf.len or cb0_template.len > buf.len) return QmdError.Cb0Overflow;

    @memset(buf, 0);
    if (cb0_template.len > 0) {
        @memcpy(buf[0..cb0_template.len], cb0_template);
    }

    switch (arch) {
        .sm_86 => {
            if (param_base < 0x160 or buf.len < 0x160) return QmdError.Cb0Overflow;
            writeLe32(buf, 0x00, block[0]); // %ntid.x
            writeLe32(buf, 0x04, block[1]); // %ntid.y
            writeLe32(buf, 0x08, block[2]); // %ntid.z
            writeLe32(buf, 0x0c, grid[0]); // %nctaid.x
            writeLe32(buf, 0x10, grid[1]); // %nctaid.y
            writeLe32(buf, 0x14, grid[2]); // %nctaid.z
            writeLe64(buf, 0x18, abi.NV_SHARED_MEM_WINDOW_VA);
            writeLe64(buf, 0x20, abi.NV_LOCAL_MEM_WINDOW_VA);
            writeLe64(buf, 0x28, 0x00ff_fdc0); // stack pointer init
        },
        .sm_120 => {
            if (param_base < 0x380 or buf.len < 0x380) return QmdError.Cb0Overflow;
            writeLe64(buf, 0x2f0, abi.NV_SHARED_MEM_WINDOW_VA);
            writeLe64(buf, 0x2f8, abi.NV_LOCAL_MEM_WINDOW_VA);
            writeLe32(buf, 0x360, block[0]); // %ntid.x
            writeLe32(buf, 0x364, block[1]); // %ntid.y
            writeLe32(buf, 0x368, block[2]); // %ntid.z
            writeLe32(buf, 0x370, grid[0]); // %nctaid.x
            writeLe32(buf, 0x374, grid[1]); // %nctaid.y
            writeLe32(buf, 0x378, grid[2]); // %nctaid.z
            writeLe32(buf, 0x37c, 0x00ff_fdc0); // stack pointer init
        },
    }

    if (args.len > 0) {
        @memcpy(buf[param_base..param_end], args);
    }
}

test "QMDv3 packed dword fixture" {
    const d: QmdDesc = .{
        .program_va = 0x0000_0100_0001_0000,
        .program_size = 0x600,
        .cb0_va = 0x0000_0020_0010_0400,
        .cb0_size = 0x1a0,
        .grid = .{ 40, 2, 1 },
        .block = .{ 256, 1, 1 },
        .reg_count = 32,
        .barrier_count = 1,
        .shared_mem_bytes = 0x480,
        .sm_version = 0x0806,
    };
    const q = try buildQmdV3(d);

    try std.testing.expectEqual(@as(u64, 3), getBits(&q, 580, 583)); // QMD_MAJOR_VERSION
    try std.testing.expectEqual(@as(u64, 0), getBits(&q, 576, 579)); // QMD_VERSION
    try std.testing.expectEqual(@as(u64, 0x3f), getBits(&q, 128, 133)); // QMD_GROUP_ID
    try std.testing.expectEqual(@as(u64, 40), getBits(&q, 384, 415)); // CTA_RASTER_WIDTH
    try std.testing.expectEqual(@as(u64, 2), getBits(&q, 416, 431)); // CTA_RASTER_HEIGHT
    try std.testing.expectEqual(@as(u64, 256), getBits(&q, 592, 607)); // CTA_THREAD_DIMENSION0
    try std.testing.expectEqual(@as(u64, 32), getBits(&q, 648, 656)); // REGISTER_COUNT_V
    try std.testing.expectEqual(@as(u64, 0x480), getBits(&q, 544, 561)); // SHARED_MEMORY_SIZE
    try std.testing.expectEqual(@as(u64, 1), getBits(&q, 640, 640)); // CB0 valid
    try std.testing.expectEqual(@as(u64, 0x1a), getBits(&q, 1075, 1087)); // CB0 size >> 4
    try std.testing.expectEqual(d.cb0_va & 0xffff_ffff, getBits(&q, 1024, 1055));
    try std.testing.expectEqual(d.cb0_va >> 32, getBits(&q, 1056, 1072));
    try std.testing.expectEqual(d.program_va & 0xffff_ffff, getBits(&q, 1536, 1567));
    try std.testing.expectEqual(d.program_va >> 32, getBits(&q, 1568, 1584));
    try std.testing.expectEqual(@as(u64, 6), getBits(&q, 1641, 1649)); // prefetch_blocks = 0x600 >> 8
    try std.testing.expectEqual(@as(u64, 0x86), getBits(&q, 1656, 1663)); // SASS_VERSION
}

test "QMDv5 packed dword fixture" {
    const d: QmdDesc = .{
        .program_va = 0x0000_0100_0002_0000,
        .program_size = 0x1b00,
        .cb0_va = 0x0000_0020_0020_0800,
        .cb0_size = 0x3b8,
        .grid = .{ 128, 4, 1 },
        .block = .{ 256, 1, 1 },
        .reg_count = 40,
        .barrier_count = 1,
        .shared_mem_bytes = 0x480,
        .sm_version = 0x0a04,
    };
    const q = try buildQmdV5(d);

    try std.testing.expectEqual(@as(u64, 5), getBits(&q, 468, 471)); // QMD_MAJOR_VERSION
    try std.testing.expectEqual(@as(u64, 0), getBits(&q, 464, 467)); // QMD_MINOR_VERSION
    try std.testing.expectEqual(@as(u64, 2), getBits(&q, 151, 153)); // QMD_TYPE = GRID_CTA
    try std.testing.expectEqual(@as(u64, 0xa4), getBits(&q, 448, 455)); // SASS_VERSION
    try std.testing.expectEqual(@as(u64, 128), getBits(&q, 1248, 1279)); // GRID_WIDTH
    try std.testing.expectEqual(@as(u64, 4), getBits(&q, 1280, 1295)); // GRID_HEIGHT
    try std.testing.expectEqual(@as(u64, 256), getBits(&q, 1088, 1103)); // CTA_THREAD_DIMENSION0
    try std.testing.expectEqual(@as(u64, 40), getBits(&q, 1128, 1136)); // REGISTER_COUNT
    try std.testing.expectEqual(@as(u64, 0x480 >> 7), getBits(&q, 1152, 1162)); // SHARED_MEMORY_SIZE_SHIFTED7
    try std.testing.expectEqual((d.program_va >> 4) & 0xffff_ffff, getBits(&q, 1024, 1055));
    try std.testing.expectEqual((d.program_va >> 4) >> 32, getBits(&q, 1056, 1076));
    try std.testing.expectEqual((d.cb0_va >> 6) & 0xffff_ffff, getBits(&q, 1344, 1375));
    try std.testing.expectEqual((d.cb0_va >> 6) >> 32, getBits(&q, 1376, 1394));
    try std.testing.expectEqual(@as(u64, 0x3c), getBits(&q, 1395, 1407)); // align(0x3b8,16) >> 4 = 0x3c0 >> 4
    try std.testing.expectEqual(@as(u64, 1), getBits(&q, 1856, 1856)); // CB0 valid
    try std.testing.expectEqual(@as(u64, 1), getBits(&q, 1859, 1859)); // CB0 invalidate
}

test "CB0 header layouts for sm_86 and sm_120" {
    var buf: [1024]u8 = undefined;
    const args = [_]u8{ 0x11, 0x22, 0x33, 0x44 };

    try populateCb0(&buf, .sm_86, &.{}, .{ 10, 2, 1 }, .{ 256, 1, 1 }, 0x160, &args);
    try std.testing.expectEqual(@as(u32, 256), std.mem.readInt(u32, buf[0x00..0x04], .little));
    try std.testing.expectEqual(@as(u32, 10), std.mem.readInt(u32, buf[0x0c..0x10], .little));
    try std.testing.expectEqual(abi.NV_SHARED_MEM_WINDOW_VA, std.mem.readInt(u64, buf[0x18..0x20], .little));
    try std.testing.expectEqualSlices(u8, &args, buf[0x160..0x164]);

    try populateCb0(&buf, .sm_120, &.{}, .{ 10, 2, 1 }, .{ 256, 1, 1 }, 0x380, &args);
    try std.testing.expectEqual(abi.NV_SHARED_MEM_WINDOW_VA, std.mem.readInt(u64, buf[0x2f0..0x2f8], .little));
    try std.testing.expectEqual(@as(u32, 256), std.mem.readInt(u32, buf[0x360..0x364], .little));
    try std.testing.expectEqual(@as(u32, 10), std.mem.readInt(u32, buf[0x370..0x374], .little));
    try std.testing.expectEqual(@as(u32, 0x00ff_fdc0), std.mem.readInt(u32, buf[0x37c..0x380], .little));
    try std.testing.expectEqualSlices(u8, &args, buf[0x380..0x384]);

    // Reject parameter offsets that would overwrite the driver header
    try std.testing.expectError(QmdError.Cb0Overflow, populateCb0(&buf, .sm_86, &.{}, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args));
    try std.testing.expectError(QmdError.Cb0Overflow, populateCb0(&buf, .sm_120, &.{}, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0x160, &args));

    // Full 64-bit getBits/setBits round-trip (regression test for u6 shift_out overflow)
    var w2: [2]u32 = .{ 0, 0 };
    try setBits(&w2, 0, 63, 0xfedc_ba98_7654_3210);
    try std.testing.expectEqual(@as(u64, 0xfedc_ba98_7654_3210), getBits(&w2, 0, 63));
}

test "QMDv3 and QMDv5 dependent chaining and 64-bit release0 encodings" {
    var q3: [64]u32 = .{0} ** 64;
    const child_va: u64 = 0x0000_0020_0040_0800;
    const sem_va: u64 = 0x0000_0020_0050_0008;
    const payload: u64 = 0x0000_0001_2345_6789;

    try chainQmdV3(&q3, child_va, true);
    try std.testing.expectEqual(child_va >> 8, getBits(&q3, 480, 511));
    try std.testing.expectEqual(@as(u64, 1), getBits(&q3, 512, 512));
    try std.testing.expectEqual(@as(u64, 1), getBits(&q3, 513, 515));
    try std.testing.expectEqual(@as(u64, 1), getBits(&q3, 516, 516));

    try setRelease0V3(&q3, sem_va, payload);
    try std.testing.expectEqual(sem_va & 0xffff_ffff, getBits(&q3, 768, 799));
    try std.testing.expectEqual(sem_va >> 32, getBits(&q3, 800, 807));
    try std.testing.expectEqual(@as(u64, 1), getBits(&q3, 819, 819));
    try std.testing.expectEqual(@as(u64, 1), getBits(&q3, 823, 823));
    try std.testing.expectEqual(@as(u64, 1), getBits(&q3, 829, 829));
    try std.testing.expectEqual(@as(u64, 2), getBits(&q3, 830, 831));
    try std.testing.expectEqual(payload, getBits(&q3, 832, 895));

    var q5: [96]u32 = .{0} ** 96;
    try chainQmdV5(&q5, child_va, true);
    try std.testing.expectEqual(@as(u64, 1), getBits(&q5, 336, 336));
    try std.testing.expectEqual(@as(u64, 1), getBits(&q5, 337, 339));
    try std.testing.expectEqual(@as(u64, 1), getBits(&q5, 340, 340));
    try std.testing.expectEqual(child_va >> 8, getBits(&q5, 384, 415));

    try setRelease0V5(&q5, sem_va, payload);
    try std.testing.expectEqual(@as(u64, 1), getBits(&q5, 288, 288));
    try std.testing.expectEqual(@as(u64, 2), getBits(&q5, 289, 290));
    try std.testing.expectEqual(@as(u64, 1), getBits(&q5, 291, 291));
    try std.testing.expectEqual(@as(u64, 1), getBits(&q5, 300, 300));
    try std.testing.expectEqual(sem_va & 0xffff_ffff, getBits(&q5, 480, 511));
    try std.testing.expectEqual(sem_va >> 32, getBits(&q5, 512, 536));
    try std.testing.expectEqual(payload, getBits(&q5, 544, 607));
}
