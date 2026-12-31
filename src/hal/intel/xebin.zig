//! Embedded Intel Xe3 (`XE00`) Compute Shader Bundle Format & Strict Validator.
//!
//! Host-only AOT compilation (`tools/xe_aot_compile` / `scripts/build_xe_bins.sh`)
//! compiles GLSL 460 + BDA + CoopMat shaders through Mesa's `brw` compiler for Xe3
//! (`ip_ver_major == 30`) and packs them into an `.xebin` bundle embedded directly
//! via `@embedFile` (zero runtime compiler, zero Vulkan, zero libc).
//!
//! Enforces the Intel Xe3 zero-spill invariant offline:
//!   - `total_scratch == 0`
//!   - `prog_spilled == 0` for the dispatched SIMD width
//!   - `simd_size` matches expected width (`16` or `32`)
//!   - `grf_used` & `registers_per_thread` encoded strictly for Xe3 variable GRF
//!   - `slm_bytes <= 131072` (48 KiB preferred for 2-WG/Xe-core occupancy)
//!   - `kernel_offset` 64-byte aligned and strictly within code payload bounds
//!   - Exact SHA-256 / platform-hash & Mesa-version metadata recorded in header.

const std = @import("std");

pub const MAGIC = "XE00BIN\x00".*;
pub const FORMAT_VERSION: u32 = 1;
pub const XE3_IP_MAJOR: u16 = 30;
pub const MAX_SLM_BYTES: u32 = 131072; // 128 KiB architectural ceiling
pub const MAX_KERNELS: u32 = 256;

pub const XebinError = error{
    TruncatedHeader,
    InvalidMagic,
    UnsupportedVersion,
    UnsupportedIpVersion,
    TruncatedTable,
    TruncatedPayload,
    InvalidKernelCount,
    InvalidAlignment,
    KernelOutOfBounds,
    KernelSpillsForbidden,
    InvalidSimdSize,
    InvalidRegisterAllocation,
    InvalidSlmSize,
    InvalidWorkgroupSize,
    InvalidName,
    KernelNotFound,
};

pub const XebinHeader = extern struct {
    magic: [8]u8 = MAGIC,
    version: u32 = FORMAT_VERSION,
    ip_ver_major: u16 = XE3_IP_MAJOR,
    ip_ver_minor: u16 = 0,
    num_kernels: u32 = 0,
    mesa_hash_prefix: u32 = 0, // First 4 bytes of pinned Mesa commit
    device_hash: u64 = 0, // Platform/compiler compatibility digest
    code_offset: u32 = 0, // 64-byte aligned start of raw EU ISA payload
    code_bytes: u32 = 0,
    strtab_offset: u32 = 0,
    strtab_bytes: u32 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

pub const XebinKernelEntry = extern struct {
    name_off: u32 = 0,
    name_len: u32 = 0,
    code_off: u32 = 0, // Offset within code payload (64-byte aligned)
    code_len: u32 = 0,
    prog_offset: u32 = 0, // SIMD entry offset relative to code_off (64-byte aligned)
    simd_size: u8 = 16, // 16 (SIMT16) or 32 (SIMT32)
    prog_mask: u8 = 0, // Bitmask of compiled widths (bit 1 = SIMD16, bit 2 = SIMD32)
    prog_spilled: u8 = 0, // Bitmask of spilled widths (MUST have dispatched bit == 0!)
    uses_barrier: u8 = 0,
    generate_local_id: u8 = 1, // Emit X/XY/XYZ mask (1=X, 3=XY, 7=XYZ)
    walk_order: u8 = 0, // 0 = Walk 012
    registers_per_thread: u8 = 0, // Encoded Xe3 IDD RegistersPerThread block code (0..15)
    inline_dwords: u8 = 8, // Dwords delivered via InlineData (default 8; DW0..1 = push VA)
    grf_used: u16 = 0, // Exact brw prog_data->base.grf_used
    reserved0: u16 = 0,
    total_scratch: u32 = 0, // MUST be 0 (zero-spill invariant)
    total_shared: u32 = 0, // SLM bytes
    push_bytes: u32 = 0, // Expected push-constant struct size in bytes
    local_size: [3]u32 = .{ 1, 1, 1 },
    reserved1: [2]u32 = .{ 0, 0 },
};

comptime {
    std.debug.assert(@sizeOf(XebinHeader) == 64);
    std.debug.assert(@sizeOf(XebinKernelEntry) == 64);
}

/// Encode Xe3 (`ip_ver_major == 30`) `INTERFACE_DESCRIPTOR_DATA.RegistersPerThread`
/// matching Mesa 26.3.1 `intel_register_blocks(devinfo, grf_used)`:
///   32 -> 0, 64 -> 1, 96 -> 2, 128 -> 3, 160 -> 4, 192 -> 5, 224 unsupported -> 7 (256), 256 -> 7.
pub fn encodeXe3RegistersPerThread(grf_used: u16) XebinError!u8 {
    if (grf_used == 0 or grf_used > 256) return XebinError.InvalidRegisterAllocation;
    const blocks: u16 = (grf_used + 31) / 32; // 1..8
    const enc: u8 = @intCast(blocks - 1);
    return if (enc == 6) 7 else enc; // 224 GRFs unsupported on Xe3 -> round up to 256 (7)
}

pub fn simdWidthBit(simd_size: u8) XebinError!u8 {
    return switch (simd_size) {
        16 => 1 << 1,
        32 => 1 << 2,
        else => XebinError.InvalidSimdSize,
    };
}

pub const ParsedXebin = struct {
    raw: []const u8,
    header: XebinHeader,
    entries: []align(1) const XebinKernelEntry,
    code: []const u8,
    strtab: []const u8,

    pub fn parse(raw: []const u8) XebinError!ParsedXebin {
        if (raw.len < @sizeOf(XebinHeader)) return XebinError.TruncatedHeader;
        const hdr = std.mem.bytesToValue(XebinHeader, raw[0..@sizeOf(XebinHeader)]);
        if (!std.mem.eql(u8, &hdr.magic, &MAGIC)) return XebinError.InvalidMagic;
        if (hdr.version != FORMAT_VERSION) return XebinError.UnsupportedVersion;
        if (hdr.ip_ver_major != XE3_IP_MAJOR) return XebinError.UnsupportedIpVersion;
        if (hdr.num_kernels == 0 or hdr.num_kernels > MAX_KERNELS) return XebinError.InvalidKernelCount;

        const tbl_start: usize = @sizeOf(XebinHeader);
        const tbl_bytes: usize = @as(usize, hdr.num_kernels) * @sizeOf(XebinKernelEntry);
        const tbl_end = std.math.add(usize, tbl_start, tbl_bytes) catch return XebinError.TruncatedTable;
        if (tbl_end > raw.len) return XebinError.TruncatedTable;

        const str_start: usize = hdr.strtab_offset;
        const str_end = std.math.add(usize, str_start, hdr.strtab_bytes) catch return XebinError.TruncatedPayload;
        if (str_start < tbl_end or str_end > raw.len) return XebinError.TruncatedPayload;

        const code_start: usize = hdr.code_offset;
        const code_end = std.math.add(usize, code_start, hdr.code_bytes) catch return XebinError.TruncatedPayload;
        if ((code_start & 63) != 0) return XebinError.InvalidAlignment;
        if (code_start < str_end or code_end > raw.len) return XebinError.TruncatedPayload;

        const entries_ptr: [*]align(1) const XebinKernelEntry = @ptrCast(raw[tbl_start..tbl_end].ptr);
        const entries = entries_ptr[0..hdr.num_kernels];
        const strtab = raw[str_start..str_end];
        const code = raw[code_start..code_end];

        for (entries) |k| {
            try validateKernelEntry(k, code.len, strtab.len);
        }

        return .{
            .raw = raw,
            .header = hdr,
            .entries = entries,
            .code = code,
            .strtab = strtab,
        };
    }

    pub fn kernelName(self: *const ParsedXebin, k: XebinKernelEntry) []const u8 {
        return self.strtab[k.name_off .. k.name_off + k.name_len];
    }

    pub fn find(self: *const ParsedXebin, name: []const u8) XebinError!XebinKernelEntry {
        for (self.entries) |k| {
            if (std.mem.eql(u8, self.kernelName(k), name)) return k;
        }
        return XebinError.KernelNotFound;
    }
};

pub fn validateKernelEntry(k: XebinKernelEntry, code_len: usize, strtab_len: usize) XebinError!void {
    if (k.name_len == 0) return XebinError.InvalidName;
    const nend = std.math.add(usize, k.name_off, k.name_len) catch return XebinError.InvalidName;
    if (nend > strtab_len) return XebinError.InvalidName;

    if ((k.code_off & 63) != 0 or (k.prog_offset & 63) != 0) return XebinError.InvalidAlignment;
    if (k.code_len == 0 or k.prog_offset >= k.code_len) return XebinError.KernelOutOfBounds;
    const cend = std.math.add(usize, k.code_off, k.code_len) catch return XebinError.KernelOutOfBounds;
    if (cend > code_len) return XebinError.KernelOutOfBounds;

    // Strict Intel Xe3 zero-spill & ABI invariant:
    //   1) total_scratch == 0
    //   2) dispatched SIMD width must exist in prog_mask and NOT be spilled
    //   3) registers_per_thread must be a valid Xe3 block code (0..5, 7) and >= encode(grf_used)
    //   4) walk_order == 0 and inline_dwords == 8
    //   5) each local_size axis in 1..1024 and total threads <= 1024 (checked without u64 overflow)
    if (k.total_scratch != 0) return XebinError.KernelSpillsForbidden;
    const width_bit = try simdWidthBit(k.simd_size);
    if ((k.prog_mask & width_bit) == 0) return XebinError.InvalidSimdSize;
    if ((k.prog_spilled & width_bit) != 0) return XebinError.KernelSpillsForbidden;

    const exp_rpt = try encodeXe3RegistersPerThread(k.grf_used);
    if (k.registers_per_thread < exp_rpt or k.registers_per_thread > 7 or k.registers_per_thread == 6) {
        return XebinError.InvalidRegisterAllocation;
    }

    if (k.walk_order != 0 or k.inline_dwords != 8) return XebinError.InvalidAlignment;
    if (k.total_shared > MAX_SLM_BYTES) return XebinError.InvalidSlmSize;
    if (k.local_size[0] == 0 or k.local_size[1] == 0 or k.local_size[2] == 0) return XebinError.InvalidWorkgroupSize;
    if (k.local_size[0] > 1024 or k.local_size[1] > 1024 or k.local_size[2] > 1024) return XebinError.InvalidWorkgroupSize;
    const wg_threads: u64 = @as(u64, k.local_size[0]) * @as(u64, k.local_size[1]) * @as(u64, k.local_size[2]);
    if (wg_threads > 1024) return XebinError.InvalidWorkgroupSize;
}

// ---------------------------------------------------------------------------
// Offline unit tests (including negative loader tests)
// ---------------------------------------------------------------------------

test "xebin validates zero-spill, register blocks, alignment, and rejects malformed inputs" {
    try std.testing.expectEqual(@as(u8, 0), try encodeXe3RegistersPerThread(32));
    try std.testing.expectEqual(@as(u8, 1), try encodeXe3RegistersPerThread(64));
    try std.testing.expectEqual(@as(u8, 2), try encodeXe3RegistersPerThread(96));
    try std.testing.expectEqual(@as(u8, 3), try encodeXe3RegistersPerThread(128));
    try std.testing.expectEqual(@as(u8, 7), try encodeXe3RegistersPerThread(256));
    try std.testing.expectError(XebinError.InvalidRegisterAllocation, encodeXe3RegistersPerThread(0));
    try std.testing.expectError(XebinError.InvalidRegisterAllocation, encodeXe3RegistersPerThread(257));

    // Build a valid synthetic 1-kernel .xebin in memory
    var buf: [256]u8 align(64) = .{0} ** 256;
    const hdr = XebinHeader{
        .num_kernels = 1,
        .mesa_hash_prefix = 0xfec8830e,
        .device_hash = 0x3000_b080,
        .strtab_offset = 128,
        .strtab_bytes = 8,
        .code_offset = 192,
        .code_bytes = 64,
    };
    const ent = XebinKernelEntry{
        .name_off = 0,
        .name_len = 7,
        .code_off = 0,
        .code_len = 64,
        .prog_offset = 0,
        .simd_size = 16,
        .prog_mask = 1 << 1,
        .prog_spilled = 0,
        .grf_used = 96,
        .registers_per_thread = 2,
        .total_scratch = 0,
        .total_shared = 0,
        .push_bytes = 32,
        .local_size = .{ 128, 1, 1 },
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[64..128], std.mem.asBytes(&ent));
    @memcpy(buf[128..135], "add_f32");

    const parsed = try ParsedXebin.parse(&buf);
    const k = try parsed.find("add_f32");
    try std.testing.expectEqual(@as(u8, 16), k.simd_size);
    try std.testing.expectError(XebinError.KernelNotFound, parsed.find("missing"));

    // Negative: truncated
    try std.testing.expectError(XebinError.TruncatedHeader, ParsedXebin.parse(buf[0..32]));
    try std.testing.expectError(XebinError.TruncatedPayload, ParsedXebin.parse(buf[0..200]));

    // Negative: spilled width bit set
    var bad_spill = buf;
    var bad_ent = ent;
    bad_ent.prog_spilled = 1 << 1;
    @memcpy(bad_spill[64..128], std.mem.asBytes(&bad_ent));
    try std.testing.expectError(XebinError.KernelSpillsForbidden, ParsedXebin.parse(&bad_spill));

    // Negative: non-zero scratch
    var bad_scratch = buf;
    bad_ent = ent;
    bad_ent.total_scratch = 64;
    @memcpy(bad_scratch[64..128], std.mem.asBytes(&bad_ent));
    try std.testing.expectError(XebinError.KernelSpillsForbidden, ParsedXebin.parse(&bad_scratch));

    // Negative: under-advertised RegistersPerThread (silent corruption guard!)
    var bad_rpt = buf;
    bad_ent = ent;
    bad_ent.registers_per_thread = 1; // grf_used=96 requires >= 2!
    @memcpy(bad_rpt[64..128], std.mem.asBytes(&bad_ent));
    try std.testing.expectError(XebinError.InvalidRegisterAllocation, ParsedXebin.parse(&bad_rpt));

    // Negative: wrong IP version (Xe3P gen 35)
    var bad_ip = buf;
    var bad_hdr = hdr;
    bad_hdr.ip_ver_major = 35;
    @memcpy(bad_ip[0..64], std.mem.asBytes(&bad_hdr));
    try std.testing.expectError(XebinError.UnsupportedIpVersion, ParsedXebin.parse(&bad_ip));
}
