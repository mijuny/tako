//! `.agxbin` (`AGX0`) AOT Apple AGX shader bundle format, parser, encoder, and
//! hard safety validator.
//!
//! Matches the single-blob layout emitted by Mesa Borealis `libasahi_compiler.a`:
//!   `binary` (uploaded 128-byte aligned) containing `[rodata?][preamble?][main]`
//!   with `main_offset`, `preamble_offset`, and `rodata_offset` relative to the
//!   kernel's binary base. AGX instructions are 2–10 bytes, so `binary_size` is
//!   2-byte aligned (even) rather than 4-byte aligned.
//!
//! Hard build-time / load-time invariants (proving `drm_asahi_cmd_compute.helper`
//! and `sampler_heap` can stay strictly zeroed):
//!   - `scratch_size == 0`
//!   - `preamble_scratch_size == 0`
//!   - `spills == 0`
//!   - `texture_count == 0`
//!   - `sampler_count == 0`
//!   - `uses_txf == false`, `uses_sampler_heap == false`, `imageblock_stride == 0`
//!   - `local_size_bytes <= 32768`
//!   - `nr_gprs in 1..256`, `nr_preamble_gprs <= 256` (nonzero iff `has_preamble`)
//!   - `arg_halfs <= push_count <= 512`, `rodata_base_uniform + rodata_size_16 <= rounded(push_count)`
//!   - Explicit compile-key flags (`FLAG_G13X_COHERENCY`, `FLAG_SOFT_FAULT`)
//!   - CRC32 integrity over directory + payload.

const std = @import("std");
const cdm = @import("cdm.zig");

pub const MAGIC: [4]u8 = .{ 'A', 'G', 'X', '0' };
pub const VERSION: u16 = 1;
pub const MAX_KERNEL_NAME_LEN: usize = 64;

pub const AgxChip = enum(u16) {
    g13g = 1,
    g13x = 2, // M1 Pro / Max / Ultra (G13C / G13D)
    g14g = 3,
    g14x = 4,
};

pub const AgxBinError = error{
    TruncatedFile,
    InvalidMagic,
    UnsupportedVersion,
    UnsupportedChip,
    InvalidKernelCount,
    HeaderPayloadOverlap,
    ChecksumMismatch,
    InvalidHeaderFlags,
    CoherencyFlagMismatch,
    SoftFaultRequirementMismatch,
    EmptyKernelName,
    InvalidKernelName,
    DuplicateKernelName,
    KernelNotFound,
    EmptyCode,
    MisalignedOffset,
    PayloadOutOfBounds,
    NonZeroScratch,
    NonZeroPreambleScratch,
    NonZeroSpills,
    NonZeroTextures,
    NonZeroSamplers,
    UsesTxfNotAllowed,
    UsesSamplerHeapNotAllowed,
    NonZeroImageblockStride,
    InvalidRegisterCount,
    InvalidUniformCount,
    InvalidRodataRange,
    SharedMemTooLarge,
    InvalidWorkgroupSize,
    MissingPreambleRegs,
    UnexpectedPreambleRegs,
    NonZeroReserved,
};

pub const FLAG_G13X_COHERENCY: u32 = 1 << 0;
pub const FLAG_SOFT_FAULT: u32 = 1 << 1;
pub const ALLOWED_HEADER_FLAGS: u32 = FLAG_G13X_COHERENCY | FLAG_SOFT_FAULT;

pub const FileHeader = extern struct {
    magic: [4]u8 = MAGIC,
    version: u16 = VERSION,
    chip: u16 = @intFromEnum(AgxChip.g13x),
    kernel_count: u32 = 0,
    payload_offset: u32 = 0,
    payload_size: u32 = 0,
    /// CRC32 over `[sizeof(FileHeader) .. payload_offset + payload_size)` (directory + padding + payload).
    bundle_crc32: u32 = 0,
    /// Explicit compiler key flags (`FLAG_G13X_COHERENCY`, `FLAG_SOFT_FAULT`).
    flags: u32 = 0,
    reserved: u32 = 0,
};

pub const KernelEntry = extern struct {
    name: [MAX_KERNEL_NAME_LEN]u8 = .{0} ** MAX_KERNEL_NAME_LEN,
    /// Unified compiler binary blob offset (128-byte aligned relative to payload_offset) & byte length (even).
    binary_offset: u32 = 0,
    binary_size: u32 = 0,
    /// Entry offsets relative to `binary_offset`.
    main_offset: u32 = 0,
    preamble_offset: u32 = 0,
    rodata_offset: u32 = 0,
    rodata_size_16: u16 = 0, // count of 16-bit halfwords
    rodata_base_uniform: u16 = 0, // starting 16-bit uniform slot
    workgroup_size: [3]u32 = .{ 32, 1, 1 },
    local_size_bytes: u32 = 0,
    nr_gprs: u16 = 0,
    nr_preamble_gprs: u16 = 0,
    push_count: u16 = 0, // total uniform halfword count (CDM_LAUNCH_WORD_0::uniform_register_count)
    arg_halfs: u16 = 0, // reserved_preamble = arg_bytes / 2 mapped at u0
    flags: u16 = 0, // bit 0: uses_txf, bit 1: has_preamble, bit 2: uses_sampler_heap
    imageblock_stride: u16 = 0,
    scratch_size: u32 = 0,
    preamble_scratch_size: u32 = 0,
    spills: u32 = 0,
    texture_count: u16 = 0,
    sampler_count: u16 = 0,
    reserved0: u32 = 0,

    pub const FLAG_USES_TXF: u16 = 1 << 0;
    pub const FLAG_HAS_PREAMBLE: u16 = 1 << 1;
    pub const FLAG_USES_SAMPLER_HEAP: u16 = 1 << 2;
    pub const ALLOWED_FLAGS: u16 = FLAG_USES_TXF | FLAG_HAS_PREAMBLE | FLAG_USES_SAMPLER_HEAP;

    pub fn nameSlice(self: *const KernelEntry) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }

    pub fn setName(self: *KernelEntry, s: []const u8) AgxBinError!void {
        if (s.len == 0 or s.len > MAX_KERNEL_NAME_LEN) return AgxBinError.InvalidKernelName;
        for (s) |ch| {
            if (ch == 0) return AgxBinError.InvalidKernelName;
        }
        @memset(&self.name, 0);
        @memcpy(self.name[0..s.len], s);
    }

    pub fn usesTxf(self: *const KernelEntry) bool {
        return (self.flags & FLAG_USES_TXF) != 0;
    }

    pub fn hasPreamble(self: *const KernelEntry) bool {
        return (self.flags & FLAG_HAS_PREAMBLE) != 0;
    }

    pub fn usesSamplerHeap(self: *const KernelEntry) bool {
        return (self.flags & FLAG_USES_SAMPLER_HEAP) != 0;
    }

    pub fn hasRodata(self: *const KernelEntry) bool {
        return self.rodata_size_16 > 0;
    }
};

pub const KernelView = struct {
    entry: KernelEntry,
    binary: []const u8,

    pub fn name(self: *const KernelView) []const u8 {
        return self.entry.nameSlice();
    }

    pub fn rodataSlice(self: *const KernelView) []const u8 {
        const ro_bytes: usize = @as(usize, self.entry.rodata_size_16) * 2;
        if (ro_bytes == 0) return &.{};
        return self.binary[self.entry.rodata_offset .. self.entry.rodata_offset + ro_bytes];
    }
};

pub const DeviceMatch = struct {
    chip: AgxChip,
    has_soft_faults: bool,
};

pub const AgxBundle = struct {
    header: FileHeader,
    raw: []const u8,

    /// Parse and strictly validate an embedded or loaded `.agxbin` buffer offline.
    pub fn parseAndValidate(raw: []const u8, expected: ?DeviceMatch) AgxBinError!AgxBundle {
        if (raw.len < @sizeOf(FileHeader)) return AgxBinError.TruncatedFile;
        const hdr = std.mem.bytesToValue(FileHeader, raw[0..@sizeOf(FileHeader)]);

        if (!std.mem.eql(u8, &hdr.magic, &MAGIC)) return AgxBinError.InvalidMagic;
        if (hdr.version != VERSION) return AgxBinError.UnsupportedVersion;
        if (hdr.reserved != 0) return AgxBinError.NonZeroReserved;

        const parsed_chip = std.enums.fromInt(AgxChip, hdr.chip) orelse return AgxBinError.UnsupportedChip;
        if ((hdr.flags & ~ALLOWED_HEADER_FLAGS) != 0) return AgxBinError.InvalidHeaderFlags;
        const has_g13x_coh = (hdr.flags & FLAG_G13X_COHERENCY) != 0;
        const built_with_soft_fault = (hdr.flags & FLAG_SOFT_FAULT) != 0;
        if ((parsed_chip == .g13x) != has_g13x_coh) return AgxBinError.CoherencyFlagMismatch;

        if (expected) |dev| {
            if (parsed_chip != dev.chip) return AgxBinError.UnsupportedChip;
            // A bundle compiled with soft_fault=true marks loads speculatable and MUST NOT
            // run on a GPU/kernel without DRM_ASAHI_FEATURE_SOFT_FAULTS.
            if (built_with_soft_fault and !dev.has_soft_faults) {
                return AgxBinError.SoftFaultRequirementMismatch;
            }
        }

        if (hdr.kernel_count == 0 or hdr.kernel_count > 4096) return AgxBinError.InvalidKernelCount;

        const entries_bytes = std.math.mul(usize, hdr.kernel_count, @sizeOf(KernelEntry)) catch {
            return AgxBinError.InvalidKernelCount;
        };
        const dir_end = std.math.add(usize, @sizeOf(FileHeader), entries_bytes) catch {
            return AgxBinError.HeaderPayloadOverlap;
        };
        if (hdr.payload_offset < dir_end or (hdr.payload_offset & (cdm.USC_BINARY_ALIGN - 1)) != 0) {
            return AgxBinError.HeaderPayloadOverlap;
        }
        const payload_end = std.math.add(usize, hdr.payload_offset, hdr.payload_size) catch {
            return AgxBinError.TruncatedFile;
        };
        if (payload_end > raw.len) return AgxBinError.TruncatedFile;

        const calc_crc = std.hash.Crc32.hash(raw[@sizeOf(FileHeader)..payload_end]);
        if (calc_crc != hdr.bundle_crc32) return AgxBinError.ChecksumMismatch;

        const bundle: AgxBundle = .{ .header = hdr, .raw = raw };
        for (0..hdr.kernel_count) |i| {
            const entry = bundle.entryAt(i);
            try validateKernelEntry(&entry, hdr.payload_size);
            const name_i = entry.nameSlice();
            for (0..i) |j| {
                const prev = bundle.entryAt(j);
                if (std.mem.eql(u8, name_i, prev.nameSlice())) {
                    return AgxBinError.DuplicateKernelName;
                }
            }
        }

        return bundle;
    }

    pub fn chip(self: *const AgxBundle) AgxChip {
        return @enumFromInt(self.header.chip);
    }

    pub fn kernelCount(self: *const AgxBundle) usize {
        return self.header.kernel_count;
    }

    pub fn entryAt(self: *const AgxBundle, idx: usize) KernelEntry {
        const off = @sizeOf(FileHeader) + idx * @sizeOf(KernelEntry);
        return std.mem.bytesToValue(KernelEntry, self.raw[off .. off + @sizeOf(KernelEntry)]);
    }

    pub fn kernelAt(self: *const AgxBundle, idx: usize) AgxBinError!KernelView {
        if (idx >= self.header.kernel_count) return AgxBinError.KernelNotFound;
        const entry = self.entryAt(idx);
        const pbase: usize = self.header.payload_offset;
        return .{
            .entry = entry,
            .binary = self.raw[pbase + entry.binary_offset .. pbase + entry.binary_offset + entry.binary_size],
        };
    }

    pub fn findKernel(self: *const AgxBundle, name: []const u8) AgxBinError!KernelView {
        for (0..self.header.kernel_count) |i| {
            const e = self.entryAt(i);
            if (std.mem.eql(u8, e.nameSlice(), name)) {
                return self.kernelAt(i);
            }
        }
        return AgxBinError.KernelNotFound;
    }
};

/// Enforce all `.agxbin` hard build/load assertions on a single `KernelEntry`.
pub fn validateKernelEntry(e: *const KernelEntry, payload_size: u32) AgxBinError!void {
    const nm = e.nameSlice();
    if (nm.len == 0) return AgxBinError.EmptyKernelName;
    if (e.reserved0 != 0) return AgxBinError.NonZeroReserved;

    // Hard zero-helper / zero-spill invariants
    if (e.scratch_size != 0) return AgxBinError.NonZeroScratch;
    if (e.preamble_scratch_size != 0) return AgxBinError.NonZeroPreambleScratch;
    if (e.spills != 0) return AgxBinError.NonZeroSpills;
    if (e.texture_count != 0) return AgxBinError.NonZeroTextures;
    if (e.sampler_count != 0) return AgxBinError.NonZeroSamplers;
    if (e.imageblock_stride != 0) return AgxBinError.NonZeroImageblockStride;
    if ((e.flags & ~KernelEntry.ALLOWED_FLAGS) != 0) return AgxBinError.NonZeroReserved;
    if (e.usesTxf()) return AgxBinError.UsesTxfNotAllowed;
    if (e.usesSamplerHeap()) return AgxBinError.UsesSamplerHeapNotAllowed;

    // Register, uniform, SMEM, and workgroup bounds
    if (e.nr_gprs == 0 or e.nr_gprs > cdm.MAX_GPRS) return AgxBinError.InvalidRegisterCount;
    if (e.nr_preamble_gprs > cdm.MAX_GPRS) return AgxBinError.InvalidRegisterCount;
    if (e.push_count > cdm.MAX_UNIFORM_HALFS) return AgxBinError.InvalidUniformCount;
    if (e.arg_halfs > e.push_count) return AgxBinError.InvalidUniformCount;
    if (e.local_size_bytes > cdm.MAX_COMPUTE_SHARED_MEM) return AgxBinError.SharedMemTooLarge;

    if (e.workgroup_size[0] == 0 or e.workgroup_size[1] == 0 or e.workgroup_size[2] == 0) {
        return AgxBinError.InvalidWorkgroupSize;
    }
    const wg_xy = std.math.mul(u32, e.workgroup_size[0], e.workgroup_size[1]) catch return AgxBinError.InvalidWorkgroupSize;
    const wg_tot = std.math.mul(u32, wg_xy, e.workgroup_size[2]) catch return AgxBinError.InvalidWorkgroupSize;
    if (wg_tot > cdm.MAX_WORKGROUP_THREADS) return AgxBinError.InvalidWorkgroupSize;

    // Unified binary blob bounds (128B aligned offset, even byte length)
    if (e.binary_size == 0) return AgxBinError.EmptyCode;
    if ((e.binary_offset & (cdm.USC_BINARY_ALIGN - 1)) != 0) return AgxBinError.MisalignedOffset;
    if ((e.binary_size & 1) != 0) return AgxBinError.MisalignedOffset;
    const bin_end = std.math.add(u32, e.binary_offset, e.binary_size) catch return AgxBinError.PayloadOutOfBounds;
    if (bin_end > payload_size) return AgxBinError.PayloadOutOfBounds;

    // Main entry offset within binary blob (4-byte aligned)
    if ((e.main_offset & 3) != 0) return AgxBinError.MisalignedOffset;
    if (e.main_offset >= e.binary_size) return AgxBinError.PayloadOutOfBounds;

    // Preamble consistency & bounds
    if (e.hasPreamble()) {
        if (e.nr_preamble_gprs == 0) return AgxBinError.MissingPreambleRegs;
        if ((e.preamble_offset & 3) != 0) return AgxBinError.MisalignedOffset;
        if (e.preamble_offset >= e.binary_size) return AgxBinError.PayloadOutOfBounds;
    } else {
        if (e.nr_preamble_gprs != 0) return AgxBinError.UnexpectedPreambleRegs;
        if (e.preamble_offset != 0) return AgxBinError.NonZeroReserved;
    }

    // Promoted-constant rodata bounds (within binary blob AND within rounded launch uniform allocation)
    if (e.rodata_size_16 > 0) {
        if ((e.rodata_offset & 3) != 0) return AgxBinError.MisalignedOffset;
        const ro_bytes: u32 = @as(u32, e.rodata_size_16) * 2;
        const ro_end = std.math.add(u32, e.rodata_offset, ro_bytes) catch return AgxBinError.PayloadOutOfBounds;
        if (ro_end > e.binary_size) return AgxBinError.PayloadOutOfBounds;
        const ro_u_end = @as(u32, e.rodata_base_uniform) + @as(u32, e.rodata_size_16);
        if (ro_u_end > cdm.MAX_UNIFORM_HALFS) return AgxBinError.InvalidRodataRange;
        const push_enc = cdm.encodeToGroups(e.push_count, 64, 3) catch return AgxBinError.InvalidUniformCount;
        const alloc_uniforms = cdm.decodeFromGroups(push_enc, 64, 3);
        if (ro_u_end > alloc_uniforms) return AgxBinError.InvalidRodataRange;
    }
}

pub const CompileKeyMeta = struct {
    chip: AgxChip,
    needs_g13x_coherency: bool,
    soft_fault: bool,
};

pub const KernelBuildSpec = struct {
    name: []const u8,
    binary: []const u8,
    main_offset: u32 = 0,
    has_preamble: bool = false,
    preamble_offset: u32 = 0,
    rodata_offset: u32 = 0,
    rodata_size_16: u16 = 0,
    rodata_base_uniform: u16 = 0,
    workgroup_size: [3]u32 = .{ 32, 1, 1 },
    local_size_bytes: u32 = 0,
    nr_gprs: u16 = 32,
    nr_preamble_gprs: u16 = 0,
    push_count: u16 = 16,
    arg_halfs: u16 = 0,
    imageblock_stride: u16 = 0,
    scratch_size: u32 = 0,
    preamble_scratch_size: u32 = 0,
    spills: u32 = 0,
    texture_count: u16 = 0,
    sampler_count: u16 = 0,
    uses_txf: bool = false,
    uses_sampler_heap: bool = false,
};

/// Serialize a validated `.agxbin` bundle into a caller-owned byte buffer.
pub fn encodeBundle(
    allocator: std.mem.Allocator,
    key: CompileKeyMeta,
    specs: []const KernelBuildSpec,
) (AgxBinError || std.mem.Allocator.Error)![]u8 {
    if (specs.len == 0 or specs.len > 4096) return AgxBinError.InvalidKernelCount;
    if ((key.chip == .g13x) != key.needs_g13x_coherency) return AgxBinError.CoherencyFlagMismatch;

    var entries = try allocator.alloc(KernelEntry, specs.len);
    defer allocator.free(entries);

    var payload: std.ArrayListUnmanaged(u8) = .empty;
    defer payload.deinit(allocator);

    for (specs, 0..) |s, i| {
        var kflags: u16 = 0;
        if (s.uses_txf) kflags |= KernelEntry.FLAG_USES_TXF;
        if (s.has_preamble) kflags |= KernelEntry.FLAG_HAS_PREAMBLE;
        if (s.uses_sampler_heap) kflags |= KernelEntry.FLAG_USES_SAMPLER_HEAP;

        var e: KernelEntry = .{
            .main_offset = s.main_offset,
            .preamble_offset = s.preamble_offset,
            .rodata_offset = s.rodata_offset,
            .rodata_size_16 = s.rodata_size_16,
            .rodata_base_uniform = s.rodata_base_uniform,
            .workgroup_size = s.workgroup_size,
            .local_size_bytes = s.local_size_bytes,
            .nr_gprs = s.nr_gprs,
            .nr_preamble_gprs = s.nr_preamble_gprs,
            .push_count = s.push_count,
            .arg_halfs = s.arg_halfs,
            .flags = kflags,
            .imageblock_stride = s.imageblock_stride,
            .scratch_size = s.scratch_size,
            .preamble_scratch_size = s.preamble_scratch_size,
            .spills = s.spills,
            .texture_count = s.texture_count,
            .sampler_count = s.sampler_count,
        };
        try e.setName(s.name);

        // Append 128B-aligned unified binary blob (matches Mesa USC upload alignment)
        while ((payload.items.len & (cdm.USC_BINARY_ALIGN - 1)) != 0) try payload.append(allocator, 0);
        e.binary_offset = @intCast(payload.items.len);
        e.binary_size = @intCast(s.binary.len);
        try payload.appendSlice(allocator, s.binary);

        try validateKernelEntry(&e, @intCast(payload.items.len));
        entries[i] = e;
    }

    const dir_end = @sizeOf(FileHeader) + specs.len * @sizeOf(KernelEntry);
    const payload_offset = std.mem.alignForward(usize, dir_end, cdm.USC_BINARY_ALIGN);
    const total_size = payload_offset + payload.items.len;

    const out = try allocator.alloc(u8, total_size);
    errdefer allocator.free(out);
    @memset(out[0..payload_offset], 0);
    @memcpy(out[@sizeOf(FileHeader)..dir_end], std.mem.sliceAsBytes(entries));
    @memcpy(out[payload_offset..], payload.items);

    var hdr_flags: u32 = 0;
    if (key.needs_g13x_coherency) hdr_flags |= FLAG_G13X_COHERENCY;
    if (key.soft_fault) hdr_flags |= FLAG_SOFT_FAULT;

    const hdr: FileHeader = .{
        .magic = MAGIC,
        .version = VERSION,
        .chip = @intFromEnum(key.chip),
        .kernel_count = @intCast(specs.len),
        .payload_offset = @intCast(payload_offset),
        .payload_size = @intCast(payload.items.len),
        .bundle_crc32 = std.hash.Crc32.hash(out[@sizeOf(FileHeader)..]),
        .flags = hdr_flags,
    };
    @memcpy(out[0..@sizeOf(FileHeader)], std.mem.asBytes(&hdr));

    _ = try AgxBundle.parseAndValidate(out, .{ .chip = key.chip, .has_soft_faults = key.soft_fault });
    return out;
}

// ---------------------------------------------------------------------------
// Offline Unit Tests
// ---------------------------------------------------------------------------

test "agxbin unified-blob encode, parse, compile-key matching, and hard assertions" {
    const allocator = std.testing.allocator;
    // Simulate a realistic compiler blob: [4B rodata][4B preamble @ 4][6B main @ 8] = 14 bytes (even, not 4B mult!)
    const blob0 = [_]u8{
        0x00, 0x3c, 0x00, 0x40, // rodata (2 halfwords @ 0)
        0x88, 0x00, 0x00, 0x00, // preamble (@ 4)
        0x88, 0x00, 0x00, 0x00, 0x88, 0x00, // main (@ 8, 6 bytes!)
    };
    const blob1 = [_]u8{ 0x88, 0x00, 0x00, 0x00, 0x88, 0x00 }; // 6-byte AGX shader

    const key = CompileKeyMeta{
        .chip = .g13x,
        .needs_g13x_coherency = true,
        .soft_fault = true,
    };
    const specs = [_]KernelBuildSpec{
        .{
            .name = "add_f32",
            .binary = &blob0,
            .main_offset = 8,
            .has_preamble = true,
            .preamble_offset = 4,
            .rodata_offset = 0,
            .rodata_size_16 = 2,
            .rodata_base_uniform = 32,
            .workgroup_size = .{ 32, 1, 1 },
            .local_size_bytes = 0,
            .nr_gprs = 24,
            .nr_preamble_gprs = 8,
            .push_count = 34,
            .arg_halfs = 16,
        },
        .{
            .name = "membw_read",
            .binary = &blob1,
            .main_offset = 0,
            .workgroup_size = .{ 256, 1, 1 },
            .local_size_bytes = 1024,
            .nr_gprs = 32,
            .push_count = 16,
            .arg_halfs = 16,
        },
    };

    const raw = try encodeBundle(allocator, key, &specs);
    defer allocator.free(raw);

    const bundle = try AgxBundle.parseAndValidate(raw, .{ .chip = .g13x, .has_soft_faults = true });
    try std.testing.expectEqual(@as(usize, 2), bundle.kernelCount());
    try std.testing.expectEqual(AgxChip.g13x, bundle.chip());

    const k0 = try bundle.findKernel("add_f32");
    try std.testing.expectEqualSlices(u8, &blob0, k0.binary);
    try std.testing.expectEqualSlices(u8, blob0[0..4], k0.rodataSlice());
    try std.testing.expectEqual(@as(u32, 8), k0.entry.main_offset);
    try std.testing.expectEqual(@as(u32, 4), k0.entry.preamble_offset);
    try std.testing.expectEqual(@as(u16, 16), k0.entry.arg_halfs);

    // Reject running soft-fault-compiled bundle on a device without SOFT_FAULTS
    try std.testing.expectError(
        AgxBinError.SoftFaultRequirementMismatch,
        AgxBundle.parseAndValidate(raw, .{ .chip = .g13x, .has_soft_faults = false }),
    );
    // Reject wrong target chip
    try std.testing.expectError(
        AgxBinError.UnsupportedChip,
        AgxBundle.parseAndValidate(raw, .{ .chip = .g14x, .has_soft_faults = true }),
    );

    // Reject payload corruption AND directory tampering (CRC32 covers both!)
    raw[raw.len - 1] ^= 0x01;
    try std.testing.expectError(AgxBinError.ChecksumMismatch, AgxBundle.parseAndValidate(raw, null));
    raw[raw.len - 1] ^= 0x01;

    raw[@sizeOf(FileHeader) + MAX_KERNEL_NAME_LEN] ^= 0x80;
    try std.testing.expectError(AgxBinError.ChecksumMismatch, AgxBundle.parseAndValidate(raw, null));
    raw[@sizeOf(FileHeader) + MAX_KERNEL_NAME_LEN] ^= 0x80;

    // Reject duplicate kernel name with zero memory leak (verified by testing.allocator)
    try std.testing.expectError(
        AgxBinError.DuplicateKernelName,
        encodeBundle(allocator, key, &.{ specs[0], specs[0] }),
    );

    // Reject preamble with nr_preamble_gprs == 0
    var bad = specs[0];
    bad.nr_preamble_gprs = 0;
    try std.testing.expectError(AgxBinError.MissingPreambleRegs, encodeBundle(allocator, key, &.{bad}));

    // Hard assertions: scratch, preamble scratch, spills, textures, samplers, uses_txf, sampler_heap, imageblock
    bad = specs[0];
    bad.scratch_size = 16;
    try std.testing.expectError(AgxBinError.NonZeroScratch, encodeBundle(allocator, key, &.{bad}));

    bad = specs[0];
    bad.preamble_scratch_size = 8;
    try std.testing.expectError(AgxBinError.NonZeroPreambleScratch, encodeBundle(allocator, key, &.{bad}));

    bad = specs[0];
    bad.spills = 1;
    try std.testing.expectError(AgxBinError.NonZeroSpills, encodeBundle(allocator, key, &.{bad}));

    bad = specs[0];
    bad.texture_count = 1;
    try std.testing.expectError(AgxBinError.NonZeroTextures, encodeBundle(allocator, key, &.{bad}));

    bad = specs[0];
    bad.sampler_count = 1;
    try std.testing.expectError(AgxBinError.NonZeroSamplers, encodeBundle(allocator, key, &.{bad}));

    bad = specs[0];
    bad.uses_txf = true;
    try std.testing.expectError(AgxBinError.UsesTxfNotAllowed, encodeBundle(allocator, key, &.{bad}));

    bad = specs[0];
    bad.uses_sampler_heap = true;
    try std.testing.expectError(AgxBinError.UsesSamplerHeapNotAllowed, encodeBundle(allocator, key, &.{bad}));

    bad = specs[0];
    bad.imageblock_stride = 8;
    try std.testing.expectError(AgxBinError.NonZeroImageblockStride, encodeBundle(allocator, key, &.{bad}));

    // Reject rodata exceeding rounded launch uniform allocation
    bad = specs[0];
    bad.push_count = 16;
    bad.rodata_base_uniform = 64;
    try std.testing.expectError(AgxBinError.InvalidRodataRange, encodeBundle(allocator, key, &.{bad}));
}
