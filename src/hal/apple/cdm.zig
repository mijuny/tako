//! Apple AGX (G13X / G13D) Compute Data Master (CDM) & Unified Shader Core (USC)
//! hardware packet encoders and strict offline safety validators.
//!
//! All bitfield layouts and golden byte vectors are verified against Mesa
//! Borealis `agx_pack.h` (`AGX_CDM_*`, `AGX_USC_*`) before any hardware submit.
//! Zero libc, zero libvulkan.

const std = @import("std");

// ---------------------------------------------------------------------------
// Hardware constants & enums (from Mesa agx_pack.h)
// ---------------------------------------------------------------------------

pub const CdmBlockType = enum(u3) {
    launch = 0,
    stream_link = 1,
    stream_terminate = 2,
    barrier = 3,
    stream_return = 4,
};

pub const CdmMode = enum(u2) {
    direct = 0,
    indirect_global = 1,
    indirect_local = 2,
};

pub const SamplerStates = enum(u3) {
    none = 0,
    compact_4 = 1,
    compact_8 = 2,
    compact_12 = 3,
    compact_16 = 4,
    extended_8 = 6,
    extended_16 = 7,
};

pub const UscControl = enum(u8) {
    shader = 13,
    uniform = 29,
    preshader = 56,
    uniform_high = 61,
    shared = 77,
    fragment_properties = 88,
    no_preshader = 136,
    registers = 141,
    sampler = 157,
    texture = 221,
};

pub const SharedLayout = enum(u6) {
    vertex_compute = 36,
    tile_32x32 = 47,
    tile_16x16 = 54,
    tile_32x16 = 63,
};

pub const USC_PIPELINE_ALIGN: u32 = 64;
pub const USC_BINARY_ALIGN: u32 = 128; // Mesa 0x80-byte binary upload alignment
pub const CDM_SLACK_BYTES: u32 = 0x800; // Mapped zero slack after CDM terminate (hardware prefetch overread guard)
pub const MAX_COMPUTE_SHARED_MEM: u32 = 32 * 1024;
pub const MAX_WORKGROUP_THREADS: u32 = 1024;
pub const DEFAULT_MAX_LAUNCH_THREADS: u64 = 64 * 1024 * 1024; // Desktop safety cap per launch
pub const MAX_GPRS: u32 = 256;
pub const MAX_UNIFORM_HALFS: u32 = 512;
pub const MAX_UNIFORM_RECORD_HALFS: u32 = 64;
pub const MAX_GPU_VA_BITS: u6 = 40;
pub const MAX_GPU_VA_MASK: u64 = (@as(u64, 1) << MAX_GPU_VA_BITS) - 1;

// Conservative G13X CDM barrier bitmasks (from Mesa Borealis libagx_dgc.h)
// G13X golden barrier: unk_{0,1,2,4,5,6,8} | usc_cache_inval (bit 3) = 0x17f
pub const CDM_BARRIER_MASK_G13X: u32 = 0x0000_017f;
// Full sink barrier: bits 0..19 = 0xfffff (used on non-G13X or sparse fallback)
pub const CDM_BARRIER_MASK_FULL: u32 = 0x000f_ffff;
// Minimal USC cache invalidate only: bit 3 = 0x008
pub const CDM_BARRIER_MASK_USC: u32 = 0x0000_0008;

pub const CdmError = error{
    BufferTooSmall,
    OutOfBounds,
    MisalignedAddress,
    InvalidUniformRange,
    InvalidRegisterCount,
    NonZeroSpillSize,
    SharedMemTooLarge,
    InvalidWorkgroupSize,
    InvalidGridSize,
    GridOverflow,
    GridExceedsBufferBounds,
    InvalidBlockType,
    InvalidCdmMode,
    MissingTerminate,
    TrailingBytesAfterTerminate,
    TruncatedStream,
    MisalignedStream,
    InvalidUscOpcode,
    MissingPreshaderTerminator,
    TrailingBytesInUsc,
    MissingShaderRecord,
    MissingRegistersRecord,
    MissingSharedRecord,
    DuplicateUscRecord,
    EmptyCdmStream,
    UnverifiedBarrierMask,
    IndirectOrLinkNotAllowed,
    UnknownPipelineOffset,
    KernelContractMismatch,
    LaunchExceedsThreadCap,
    CodeOutOfBounds,
    PreambleOutOfBounds,
    NonZeroReservedBits,
    InvalidSharedLayout,
    SamplerOrTextureNotAllowed,
};

/// Exact equivalent of Mesa's `__gen_to_groups(value, group_size, bits)`:
///   - `value == 0` clamps to `1`
///   - rounds up `ceil(value / group_size)` (overflow-safe)
///   - `groups == (1 << bits)` encodes as `0` ("all")
pub fn encodeToGroups(value: u32, group_size: u32, comptime bits: u5) CdmError!u32 {
    if (group_size == 0) return CdmError.OutOfBounds;
    if (value == 0) return 1;
    const max_groups: u32 = @as(u32, 1) << bits;
    const max_val: u64 = @as(u64, max_groups) * @as(u64, group_size);
    if (@as(u64, value) > max_val) return CdmError.OutOfBounds;
    const groups: u32 = ((value - 1) / group_size) + 1;
    if (groups == max_groups) return 0;
    return groups;
}

pub fn decodeFromGroups(encoded: u32, group_size: u32, comptime bits: u5) u32 {
    const groups: u32 = if (encoded == 0) (@as(u32, 1) << bits) else encoded;
    return groups * group_size;
}

// ---------------------------------------------------------------------------
// CDM Packet Packers (G13X)
// ---------------------------------------------------------------------------

pub const CdmLaunchWord0 = struct {
    uniform_register_count: u32 = 0, // 0..512 (groups of 64)
    texture_state_register_count: u32 = 0, // 0..256 (groups of 8)
    sampler_state_register_count: SamplerStates = .none,
    preshader_register_count: u32 = 0, // 0..256 (groups of 16)
    mode: CdmMode = .direct,
};

pub fn packCdmLaunchWord0(cfg: CdmLaunchWord0) CdmError!u32 {
    const u_grp = try encodeToGroups(cfg.uniform_register_count, 64, 3);
    const t_grp = try encodeToGroups(cfg.texture_state_register_count, 8, 5);
    const p_grp = try encodeToGroups(cfg.preshader_register_count, 16, 4);
    return (u_grp << 1) |
        (t_grp << 4) |
        (@as(u32, @intFromEnum(cfg.sampler_state_register_count)) << 9) |
        (p_grp << 12) |
        (@as(u32, @intFromEnum(cfg.mode)) << 27) |
        (@as(u32, @intFromEnum(CdmBlockType.launch)) << 29);
}

pub fn packCdmLaunchWord1(usc_pipeline_offset: u32) CdmError!u32 {
    if ((usc_pipeline_offset & (USC_PIPELINE_ALIGN - 1)) != 0) return CdmError.MisalignedAddress;
    return usc_pipeline_offset;
}

pub fn packCdmBarrier(mask: u32) CdmError!u32 {
    if (mask != CDM_BARRIER_MASK_G13X and mask != CDM_BARRIER_MASK_FULL and mask != CDM_BARRIER_MASK_USC) {
        return CdmError.UnverifiedBarrierMask;
    }
    return mask | (@as(u32, @intFromEnum(CdmBlockType.barrier)) << 29);
}

pub fn packCdmBarrierG13X() u32 {
    return CDM_BARRIER_MASK_G13X | (@as(u32, @intFromEnum(CdmBlockType.barrier)) << 29);
}

pub fn packCdmBarrierFull() u32 {
    return CDM_BARRIER_MASK_FULL | (@as(u32, @intFromEnum(CdmBlockType.barrier)) << 29);
}

pub fn packCdmBarrierUsc() u32 {
    return CDM_BARRIER_MASK_USC | (@as(u32, @intFromEnum(CdmBlockType.barrier)) << 29);
}

pub fn packCdmStreamTerminate() [2]u32 {
    return .{
        @as(u32, @intFromEnum(CdmBlockType.stream_terminate)) << 29,
        0,
    };
}

pub fn packCdmStreamLink(target_va: u64, with_return: bool) CdmError![2]u32 {
    if (target_va > MAX_GPU_VA_MASK) return CdmError.OutOfBounds;
    if ((target_va & 3) != 0) return CdmError.MisalignedAddress;
    const hi: u32 = @intCast((target_va >> 32) & 0xff);
    const lo: u32 = @truncate(target_va);
    const w0: u32 = hi |
        (@as(u32, @intFromBool(with_return)) << 28) |
        (@as(u32, @intFromEnum(CdmBlockType.stream_link)) << 29);
    return .{ w0, lo };
}

pub fn packCdmIndirect(gpu_va: u64) CdmError![2]u32 {
    if (gpu_va > MAX_GPU_VA_MASK) return CdmError.OutOfBounds;
    if ((gpu_va & 3) != 0) return CdmError.MisalignedAddress;
    const hi: u32 = @intCast((gpu_va >> 32) & 0xff);
    const lo: u32 = @truncate(gpu_va);
    return .{ hi, lo };
}

// ---------------------------------------------------------------------------
// USC Pipeline Record Packers (2-byte packed stream matching Mesa agx_pack.h)
// ---------------------------------------------------------------------------

/// Pack a single `USC_UNIFORM` (start_halfs 0..255) or `USC_UNIFORM_HIGH` (start_halfs 256..511)
/// record (8 bytes). `size_halfs` must be in `1..64`, `buffer_va` 4-byte aligned 40-bit VA.
pub fn packUscUniform(start_halfs: u32, size_halfs: u32, buffer_va: u64) CdmError![8]u8 {
    if (start_halfs >= MAX_UNIFORM_HALFS) return CdmError.InvalidUniformRange;
    if (size_halfs == 0 or size_halfs > MAX_UNIFORM_RECORD_HALFS) return CdmError.InvalidUniformRange;
    if (start_halfs + size_halfs > MAX_UNIFORM_HALFS) return CdmError.InvalidUniformRange;
    if (buffer_va > MAX_GPU_VA_MASK) return CdmError.OutOfBounds;
    if ((buffer_va & 3) != 0) return CdmError.MisalignedAddress;

    const is_high = start_halfs >= 256;
    const opcode: u8 = if (is_high) @intFromEnum(UscControl.uniform_high) else @intFromEnum(UscControl.uniform);
    const local_start: u32 = start_halfs & 0xff;
    const size_enc = try encodeToGroups(size_halfs, 1, 6);

    // Note: size_enc occupies bits 20..25 while buffer_va (bits 0..1 == 0) is shifted << 24,
    // so bits 24..25 carry the top 2 bits of size_enc without colliding with buffer_va!
    const w0: u32 = @as(u32, opcode) |
        (local_start << 8) |
        (size_enc << 20) |
        @as(u32, @truncate(buffer_va << 24));
    const w1: u32 = @truncate((buffer_va << 24) >> 32);

    var out: [8]u8 = undefined;
    std.mem.writeInt(u32, out[0..4], w0, .little);
    std.mem.writeInt(u32, out[4..8], w1, .little);
    return out;
}

/// Pack `USC_SHARED` (4 bytes) for compute (`AGX_SHARED_LAYOUT_VERTEX_COMPUTE = 36`).
/// When `shared_bytes == 0`, matches Mesa `agx_usc_shared_none` (`bytes_per_threadgroup = 65536`, `uses_shared_memory = false`).
pub fn packUscSharedCompute(shared_bytes: u32) CdmError![4]u8 {
    if (shared_bytes > MAX_COMPUTE_SHARED_MEM) return CdmError.SharedMemTooLarge;
    const uses_smem: u32 = if (shared_bytes > 0) 1 else 0;
    const bpt: u32 = if (shared_bytes > 0) shared_bytes else 65536;
    const bpt_enc = try encodeToGroups(bpt, 256, 8);
    // sample_count defaults to 1 -> log2(1) == 0
    const w0: u32 = @as(u32, @intFromEnum(UscControl.shared)) |
        (uses_smem << 8) |
        (@as(u32, @intFromEnum(SharedLayout.vertex_compute)) << 10) |
        (bpt_enc << 24);
    var out: [4]u8 = undefined;
    std.mem.writeInt(u32, out[0..4], w0, .little);
    return out;
}

/// Pack `USC_SHADER` (6 bytes) for compute (`unk_2 = 3`, `loads_varyings = false`).
pub fn packUscShaderCompute(code_offset: u32) CdmError![6]u8 {
    if ((code_offset & 3) != 0) return CdmError.MisalignedAddress;
    const w0: u32 = @as(u32, @intFromEnum(UscControl.shader)) |
        (@as(u32, 3) << 10) |
        (code_offset << 16);
    const w1_lo16: u16 = @truncate(code_offset >> 16);
    var out: [6]u8 = undefined;
    std.mem.writeInt(u32, out[0..4], w0, .little);
    std.mem.writeInt(u16, out[4..6], w1_lo16, .little);
    return out;
}

/// Pack `USC_REGISTERS` (4 bytes) for compute (`unk_1 = false`, `unk_4 = 1`, `spill_size == 0` enforced!).
pub fn packUscRegistersCompute(register_count: u32, spill_size: u32) CdmError![4]u8 {
    if (register_count == 0 or register_count > MAX_GPRS) return CdmError.InvalidRegisterCount;
    if (spill_size != 0) return CdmError.NonZeroSpillSize;
    const reg_enc = try encodeToGroups(register_count, 8, 5);
    const w0: u32 = @as(u32, @intFromEnum(UscControl.registers)) |
        (reg_enc << 8) |
        (@as(u32, 1) << 24);
    var out: [4]u8 = undefined;
    std.mem.writeInt(u32, out[0..4], w0, .little);
    return out;
}

/// Pack `USC_PRESHADER` (8 bytes).
pub fn packUscPreshader(preamble_code_offset: u32) CdmError![8]u8 {
    if ((preamble_code_offset & 3) != 0) return CdmError.MisalignedAddress;
    const w0: u32 = @as(u32, @intFromEnum(UscControl.preshader)) | (@as(u32, 0xc08000) << 8);
    var out: [8]u8 = undefined;
    std.mem.writeInt(u32, out[0..4], w0, .little);
    std.mem.writeInt(u32, out[4..8], preamble_code_offset, .little);
    return out;
}

/// Pack `USC_NO_PRESHADER` (2 bytes).
pub fn packUscNoPreshader() [2]u8 {
    return .{ @intFromEnum(UscControl.no_preshader), 0 };
}

// ---------------------------------------------------------------------------
// Builders for Complete USC Pipelines & CDM Streams
// ---------------------------------------------------------------------------

pub const UscBuilder = struct {
    buf: []u8,
    pos: usize = 0,

    pub fn init(buf: []u8) UscBuilder {
        return .{ .buf = buf };
    }

    pub fn written(self: *const UscBuilder) []const u8 {
        return self.buf[0..self.pos];
    }

    fn append(self: *UscBuilder, bytes: []const u8) CdmError!void {
        if (self.pos + bytes.len > self.buf.len) return CdmError.BufferTooSmall;
        @memcpy(self.buf[self.pos .. self.pos + bytes.len], bytes);
        self.pos += bytes.len;
    }

    /// Emit 1 or more `USC_UNIFORM` / `USC_UNIFORM_HIGH` records, splitting across
    /// the 64-halfword hardware record limit and the 256-halfword low/high boundary.
    /// Atomic: restores `self.pos` on any error.
    pub fn emitUniformRange(self: *UscBuilder, start_halfs: u32, total_halfs: u32, base_va: u64) CdmError!void {
        if (total_halfs == 0) return;
        const end_halfs = std.math.add(u32, start_halfs, total_halfs) catch return CdmError.InvalidUniformRange;
        if (end_halfs > MAX_UNIFORM_HALFS) return CdmError.InvalidUniformRange;
        const saved_pos = self.pos;
        errdefer self.pos = saved_pos;

        var cur = start_halfs;
        var rem = total_halfs;
        var cur_va = base_va;
        while (rem > 0) {
            const to_256 = if (cur < 256) (256 - cur) else (MAX_UNIFORM_HALFS - cur);
            const chunk = @min(rem, @min(MAX_UNIFORM_RECORD_HALFS, to_256));
            const rec = try packUscUniform(cur, chunk, cur_va);
            try self.append(&rec);
            cur += chunk;
            rem -= chunk;
            cur_va = std.math.add(u64, cur_va, @as(u64, chunk) * 2) catch return CdmError.OutOfBounds;
        }
    }

    pub fn emitSharedCompute(self: *UscBuilder, shared_bytes: u32) CdmError!void {
        const rec = try packUscSharedCompute(shared_bytes);
        try self.append(&rec);
    }

    pub fn emitShaderCompute(self: *UscBuilder, code_offset: u32) CdmError!void {
        const rec = try packUscShaderCompute(code_offset);
        try self.append(&rec);
    }

    pub fn emitRegistersCompute(self: *UscBuilder, register_count: u32) CdmError!void {
        const rec = try packUscRegistersCompute(register_count, 0);
        try self.append(&rec);
    }

    pub fn emitPreshader(self: *UscBuilder, preamble_offset: u32) CdmError!void {
        const rec = try packUscPreshader(preamble_offset);
        try self.append(&rec);
    }

    pub fn emitNoPreshader(self: *UscBuilder) CdmError!void {
        const rec = packUscNoPreshader();
        try self.append(&rec);
    }
};

pub const CdmBuilder = struct {
    words: []u32,
    pos: usize = 0,

    pub fn init(words: []u32) CdmBuilder {
        return .{ .words = words };
    }

    pub fn writtenWords(self: *const CdmBuilder) []const u32 {
        return self.words[0..self.pos];
    }

    pub fn writtenBytes(self: *const CdmBuilder) []const u8 {
        return std.mem.sliceAsBytes(self.words[0..self.pos]);
    }

    fn pushWord(self: *CdmBuilder, w: u32) CdmError!void {
        if (self.pos >= self.words.len) return CdmError.BufferTooSmall;
        self.words[self.pos] = w;
        self.pos += 1;
    }

    /// Emit a direct G13X compute launch (32 bytes = 8 dwords).
    /// Takes `grid_groups` (workgroup counts) and `wg` (local threads per workgroup),
    /// multiplying to total thread counts for `CDM_GLOBAL_SIZE` with overflow checks.
    pub fn emitDirectLaunch(
        self: *CdmBuilder,
        launch: CdmLaunchWord0,
        usc_pipeline_offset: u32,
        grid_groups: [3]u32,
        wg: [3]u32,
    ) CdmError!void {
        if (launch.mode != .direct) return CdmError.InvalidCdmMode;
        const global_threads = try computeDirectGlobalThreads(grid_groups, wg);
        const w0 = try packCdmLaunchWord0(launch);
        const w1 = try packCdmLaunchWord1(usc_pipeline_offset);
        if (self.pos + 8 > self.words.len) return CdmError.BufferTooSmall;
        try self.pushWord(w0);
        try self.pushWord(w1);
        try self.pushWord(global_threads[0]);
        try self.pushWord(global_threads[1]);
        try self.pushWord(global_threads[2]);
        try self.pushWord(wg[0]);
        try self.pushWord(wg[1]);
        try self.pushWord(wg[2]);
    }

    pub fn emitBarrierG13X(self: *CdmBuilder) CdmError!void {
        try self.pushWord(packCdmBarrierG13X());
    }

    pub fn emitBarrierFull(self: *CdmBuilder) CdmError!void {
        try self.pushWord(packCdmBarrierFull());
    }

    pub fn emitBarrierUsc(self: *CdmBuilder) CdmError!void {
        try self.pushWord(packCdmBarrierUsc());
    }

    pub fn emitTerminate(self: *CdmBuilder) CdmError!void {
        const t = packCdmStreamTerminate();
        if (self.pos + 2 > self.words.len) return CdmError.BufferTooSmall;
        try self.pushWord(t[0]);
        try self.pushWord(t[1]);
    }
};

// ---------------------------------------------------------------------------
// Offline Safety Validators (MANDATORY before first hardware submit!)
// ---------------------------------------------------------------------------

pub const UscBounds = struct {
    /// Valid range of executable shader offsets relative to `usc_exec_base`.
    code_start: u32,
    code_end: u32,
    /// Valid range of USC pipeline descriptor offsets relative to `usc_exec_base`.
    pipeline_start: u32,
    pipeline_end: u32,
};

pub const ReadableVaSpan = struct {
    start: u64,
    end: u64,

    pub fn contains(self: ReadableVaSpan, addr: u64, len: u64) bool {
        if (len == 0) return false;
        const hi = std.math.add(u64, addr, len) catch return false;
        return addr >= self.start and hi <= self.end;
    }
};

pub const UscValidationSummary = struct {
    uniform_records: u32 = 0,
    max_uniform_end_half: u32 = 0,
    has_shared: bool = false,
    shared_bytes: u32 = 0,
    shader_code_offset: u32 = 0,
    register_count: u32 = 0,
    has_preshader: bool = false,
    preshader_code_offset: u32 = 0,
};

pub const UscKernelContract = struct {
    code_offset: u32,
    preamble_offset: ?u32 = null,
    nr_gprs: u32,
    shared_bytes: u32,
    push_count: u32,
    readable_spans: []const ReadableVaSpan = &.{},
};

/// Validate a packed USC compute pipeline byte slice offline.
/// Enforces:
///   - zero-spill (`spill_size == 0`)
///   - no texture/sampler records (helper program stays zeroed)
///   - no duplicate `SHARED` / `SHADER` / `REGISTERS` records, all three required
///   - valid 40-bit 4B-aligned uniform VAs (entire `2 * size_halfs` span checked)
///   - `USC_SHADER` and optional `USC_PRESHADER` offsets strictly inside `bounds.code_start..code_end`
///   - exact termination with `USC_PRESHADER` or `USC_NO_PRESHADER` (no trailing garbage)
pub fn validateUscPipeline(usc_bytes: []const u8, bounds: UscBounds) CdmError!UscValidationSummary {
    return validateUscPipelineWithSpans(usc_bytes, bounds, &.{});
}

pub fn validateUscPipelineWithSpans(
    usc_bytes: []const u8,
    bounds: UscBounds,
    readable_spans: []const ReadableVaSpan,
) CdmError!UscValidationSummary {
    if (usc_bytes.len < 2 or (usc_bytes.len & 1) != 0) return CdmError.TruncatedStream;

    var summary: UscValidationSummary = .{};
    var has_shader = false;
    var has_regs = false;
    var terminated = false;
    var off: usize = 0;

    while (off < usc_bytes.len) {
        if (terminated) return CdmError.TrailingBytesInUsc;
        const op_raw = usc_bytes[off];
        const op = std.enums.fromInt(UscControl, op_raw) orelse return CdmError.InvalidUscOpcode;

        switch (op) {
            .uniform, .uniform_high => {
                if (off + 8 > usc_bytes.len) return CdmError.TruncatedStream;
                const w0 = std.mem.readInt(u32, usc_bytes[off..][0..4], .little);
                const w1 = std.mem.readInt(u32, usc_bytes[off + 4 ..][0..4], .little);
                if ((w0 & 0x000f_0000) != 0) return CdmError.NonZeroReservedBits;
                const start_local = (w0 >> 8) & 0xff;
                const start_full = start_local + (if (op == .uniform_high) @as(u32, 256) else 0);
                const size_enc = (w0 >> 20) & 0x3f;
                const size_halfs = decodeFromGroups(size_enc, 1, 6);
                if (size_halfs == 0 or size_halfs > MAX_UNIFORM_RECORD_HALFS) return CdmError.InvalidUniformRange;
                if (start_full + size_halfs > MAX_UNIFORM_HALFS) return CdmError.InvalidUniformRange;
                // Reconstruct 40-bit 4-byte-aligned buffer VA from bits 26..63 (bits 0..1 are 0)
                const raw64: u64 = @as(u64, w0) | (@as(u64, w1) << 32);
                const va: u64 = (raw64 >> 24) & ~@as(u64, 3);
                const byte_len: u64 = @as(u64, size_halfs) * 2;
                const va_end = std.math.add(u64, va, byte_len) catch return CdmError.OutOfBounds;
                if (va == 0 or va_end - 1 > MAX_GPU_VA_MASK) return CdmError.OutOfBounds;
                if (readable_spans.len > 0) {
                    var covered = false;
                    for (readable_spans) |sp| {
                        if (sp.contains(va, byte_len)) {
                            covered = true;
                            break;
                        }
                    }
                    if (!covered) return CdmError.OutOfBounds;
                }
                summary.uniform_records += 1;
                summary.max_uniform_end_half = @max(summary.max_uniform_end_half, start_full + size_halfs);
                off += 8;
            },
            .shared => {
                if (summary.has_shared) return CdmError.DuplicateUscRecord;
                if (off + 4 > usc_bytes.len) return CdmError.TruncatedStream;
                const w0 = std.mem.readInt(u32, usc_bytes[off..][0..4], .little);
                // Bits 9 (reserved) and 16..23 (sample_count/sample_stride for tilebuffer) must be 0 in compute.
                if ((w0 & 0x00ff_0200) != 0) return CdmError.NonZeroReservedBits;
                const uses_smem = ((w0 >> 8) & 1) != 0;
                const layout_raw: u6 = @truncate((w0 >> 10) & 0x3f);
                if (layout_raw != @intFromEnum(SharedLayout.vertex_compute)) return CdmError.InvalidSharedLayout;
                const bpt_enc = (w0 >> 24) & 0xff;
                const bpt = decodeFromGroups(bpt_enc, 256, 8);
                if (uses_smem and bpt > MAX_COMPUTE_SHARED_MEM) return CdmError.SharedMemTooLarge;
                summary.has_shared = true;
                summary.shared_bytes = if (uses_smem) bpt else 0;
                off += 4;
            },
            .shader => {
                if (has_shader) return CdmError.DuplicateUscRecord;
                if (off + 6 > usc_bytes.len) return CdmError.TruncatedStream;
                const w0 = std.mem.readInt(u32, usc_bytes[off..][0..4], .little);
                const w1_lo = std.mem.readInt(u16, usc_bytes[off + 4 ..][0..2], .little);
                // Compute shader invariant: loads_varyings=0 (bit 8), unk_1=0 (bit 9), unk_2=3 (bits 10..15).
                if (((w0 >> 8) & 0xff) != (3 << 2)) return CdmError.NonZeroReservedBits;
                const code_off: u32 = (w0 >> 16) | (@as(u32, w1_lo) << 16);
                if ((code_off & 3) != 0) return CdmError.MisalignedAddress;
                if (code_off < bounds.code_start or code_off >= bounds.code_end) return CdmError.CodeOutOfBounds;
                has_shader = true;
                summary.shader_code_offset = code_off;
                off += 6;
            },
            .registers => {
                if (has_regs) return CdmError.DuplicateUscRecord;
                if (off + 4 > usc_bytes.len) return CdmError.TruncatedStream;
                const w0 = std.mem.readInt(u32, usc_bytes[off..][0..4], .little);
                // Compute registers invariant: unk_1=0 (bit 13), bits 14..17=0, bits 22..23=0, unk_4=1 (bits 24..31).
                if ((w0 & 0x00c3_e000) != 0 or (w0 >> 24) != 1) return CdmError.NonZeroReservedBits;
                const reg_enc = (w0 >> 8) & 0x1f;
                const reg_count = decodeFromGroups(reg_enc, 8, 5);
                const spill_size = (w0 >> 18) & 0xf;
                if (reg_count == 0 or reg_count > MAX_GPRS) return CdmError.InvalidRegisterCount;
                if (spill_size != 0) return CdmError.NonZeroSpillSize;
                has_regs = true;
                summary.register_count = reg_count;
                off += 4;
            },
            .preshader => {
                if (off + 8 > usc_bytes.len) return CdmError.TruncatedStream;
                const w0 = std.mem.readInt(u32, usc_bytes[off..][0..4], .little);
                const pre_off = std.mem.readInt(u32, usc_bytes[off + 4 ..][0..4], .little);
                if ((w0 >> 8) != 0xc08000) return CdmError.NonZeroReservedBits;
                if ((pre_off & 3) != 0) return CdmError.MisalignedAddress;
                if (pre_off < bounds.code_start or pre_off >= bounds.code_end) return CdmError.PreambleOutOfBounds;
                summary.has_preshader = true;
                summary.preshader_code_offset = pre_off;
                terminated = true;
                off += 8;
            },
            .no_preshader => {
                if (off + 2 > usc_bytes.len) return CdmError.TruncatedStream;
                if (usc_bytes[off + 1] != 0) return CdmError.NonZeroReservedBits;
                summary.has_preshader = false;
                terminated = true;
                off += 2;
            },
            .sampler, .texture => return CdmError.SamplerOrTextureNotAllowed,
            .fragment_properties => return CdmError.InvalidUscOpcode,
        }
    }

    if (!summary.has_shared) return CdmError.MissingSharedRecord;
    if (!has_shader) return CdmError.MissingShaderRecord;
    if (!has_regs) return CdmError.MissingRegistersRecord;
    if (!terminated) return CdmError.MissingPreshaderTerminator;
    return summary;
}

/// Verify a packed USC pipeline against the exact AOT kernel metadata and live readable BO spans.
pub fn validateUscAgainstKernel(
    usc_bytes: []const u8,
    bounds: UscBounds,
    contract: UscKernelContract,
) CdmError!UscValidationSummary {
    const s = try validateUscPipelineWithSpans(usc_bytes, bounds, contract.readable_spans);
    if (s.shader_code_offset != contract.code_offset) return CdmError.KernelContractMismatch;
    if (contract.preamble_offset) |poff| {
        if (!s.has_preshader or s.preshader_code_offset != poff) return CdmError.KernelContractMismatch;
    } else {
        if (s.has_preshader) return CdmError.KernelContractMismatch;
    }
    const rounded_gprs = decodeFromGroups(try encodeToGroups(contract.nr_gprs, 8, 5), 8, 5);
    if (s.register_count != rounded_gprs) return CdmError.KernelContractMismatch;
    const expected_smem: u32 = if (contract.shared_bytes == 0)
        0
    else
        decodeFromGroups(try encodeToGroups(contract.shared_bytes, 256, 8), 256, 8);
    if (s.shared_bytes != expected_smem) return CdmError.KernelContractMismatch;
    const rounded_uniforms = decodeFromGroups(try encodeToGroups(contract.push_count, 64, 3), 64, 3);
    if (s.max_uniform_end_half > rounded_uniforms) return CdmError.InvalidUniformRange;
    return s;
}

/// Compute G13X direct global thread counts (`grid_groups * wg`) with strict overflow & WG checks.
pub fn computeDirectGlobalThreads(grid_groups: [3]u32, wg: [3]u32) CdmError![3]u32 {
    if (wg[0] == 0 or wg[1] == 0 or wg[2] == 0) return CdmError.InvalidWorkgroupSize;
    if (grid_groups[0] == 0 or grid_groups[1] == 0 or grid_groups[2] == 0) return CdmError.InvalidGridSize;
    const wg_xy = std.math.mul(u32, wg[0], wg[1]) catch return CdmError.InvalidWorkgroupSize;
    const wg_tot = std.math.mul(u32, wg_xy, wg[2]) catch return CdmError.InvalidWorkgroupSize;
    if (wg_tot > MAX_WORKGROUP_THREADS) return CdmError.InvalidWorkgroupSize;

    const gx = std.math.mul(u32, grid_groups[0], wg[0]) catch return CdmError.GridOverflow;
    const gy = std.math.mul(u32, grid_groups[1], wg[1]) catch return CdmError.GridOverflow;
    const gz = std.math.mul(u32, grid_groups[2], wg[2]) catch return CdmError.GridOverflow;
    return .{ gx, gy, gz };
}

/// Static grid-bounds check to prevent `DRM_ASAHI_FEATURE_SOFT_FAULTS` from silently hiding OOB
/// shader loads/stores. Verifies that a 1D/3D dispatch of `grid_groups * wg` threads accessing
/// `elems_per_thread` elements of size `elem_bytes` never exceeds `buffer_bytes` (or that the
/// kernel's explicit `n_elems` bound fits within `buffer_bytes`).
pub fn validateGridBounds(
    grid_groups: [3]u32,
    wg: [3]u32,
    elems_per_thread: u32,
    elem_bytes: u64,
    buffer_bytes: u64,
    kernel_bounds_checked_elems: ?u64,
) CdmError!void {
    const g = try computeDirectGlobalThreads(grid_groups, wg);
    if (elems_per_thread == 0 or elem_bytes == 0) return CdmError.OutOfBounds;
    if (kernel_bounds_checked_elems) |n_elems| {
        const req = std.math.mul(u64, n_elems, elem_bytes) catch return CdmError.GridOverflow;
        if (req > buffer_bytes) return CdmError.GridExceedsBufferBounds;
        return;
    }
    const xy = std.math.mul(u64, g[0], g[1]) catch return CdmError.GridOverflow;
    const threads = std.math.mul(u64, xy, g[2]) catch return CdmError.GridOverflow;
    const total_elems = std.math.mul(u64, threads, elems_per_thread) catch return CdmError.GridOverflow;
    const total_bytes = std.math.mul(u64, total_elems, elem_bytes) catch return CdmError.GridOverflow;
    if (total_bytes > buffer_bytes) return CdmError.GridExceedsBufferBounds;
}

pub const CdmValidationSummary = struct {
    launches: u32 = 0,
    barriers: u32 = 0,
    stream_links: u32 = 0,
};

pub const CdmValidateOpts = struct {
    allow_indirect: bool = false,
    allow_links: bool = false,
    require_launch: bool = true,
    max_threads_per_launch: u64 = DEFAULT_MAX_LAUNCH_THREADS,
    /// Optional allow-list of validated USC pipeline start offsets.
    valid_pipeline_offsets: ?[]const u32 = null,
};

/// Offline CDM stream validator (Gate 1 strict defaults): walks every block in `cdm_bytes`
/// and verifies alignment, valid block opcodes, direct launches, verified G13X/full/USC
/// barrier masks, 64B USC pipeline alignment & exact pipeline allow-list membership, and
/// clean final `CDM_STREAM_TERMINATE` at exact end-of-stream.
pub fn validateCdmStream(cdm_bytes: []const u8, usc_bounds: UscBounds) CdmError!CdmValidationSummary {
    return validateCdmStreamOpts(cdm_bytes, usc_bounds, .{});
}

pub fn validateCdmStreamOpts(
    cdm_bytes: []const u8,
    usc_bounds: UscBounds,
    opts: CdmValidateOpts,
) CdmError!CdmValidationSummary {
    if (cdm_bytes.len < 8 or (cdm_bytes.len & 3) != 0) return CdmError.MisalignedStream;

    var summary: CdmValidationSummary = .{};
    var terminated = false;
    var off: usize = 0;

    while (off < cdm_bytes.len) {
        if (terminated) return CdmError.TrailingBytesAfterTerminate;
        const w0 = std.mem.readInt(u32, cdm_bytes[off..][0..4], .little);
        const bt_raw: u3 = @truncate(w0 >> 29);
        const bt = std.enums.fromInt(CdmBlockType, bt_raw) orelse return CdmError.InvalidBlockType;

        switch (bt) {
            .launch => {
                // Reserved bits in CDM_LAUNCH_WORD_0: bit 0 and bits 16..26 must be 0.
                if ((w0 & 0x07ff_0001) != 0) return CdmError.NonZeroReservedBits;
                // Phase 1/2 zero-texture & zero-sampler invariant:
                // texture_state_register_count = encodeToGroups(0, 8, 5) == 1 (bits 4..8), sampler == 0 (bits 9..11).
                if (((w0 >> 4) & 0x1f) != 1 or ((w0 >> 9) & 7) != 0) return CdmError.SamplerOrTextureNotAllowed;
                const mode_raw: u2 = @truncate((w0 >> 27) & 3);
                const mode = std.enums.fromInt(CdmMode, mode_raw) orelse return CdmError.InvalidCdmMode;
                if (mode != .direct and !opts.allow_indirect) return CdmError.IndirectOrLinkNotAllowed;
                if (off + 8 > cdm_bytes.len) return CdmError.TruncatedStream;
                const w1 = std.mem.readInt(u32, cdm_bytes[off + 4 ..][0..4], .little);
                if ((w1 & (USC_PIPELINE_ALIGN - 1)) != 0) return CdmError.MisalignedAddress;
                if (w1 < usc_bounds.pipeline_start or w1 >= usc_bounds.pipeline_end) return CdmError.OutOfBounds;
                if (opts.valid_pipeline_offsets) |allowed| {
                    var found = false;
                    for (allowed) |po| {
                        if (po == w1) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) return CdmError.UnknownPipelineOffset;
                }

                switch (mode) {
                    .direct => {
                        if (off + 32 > cdm_bytes.len) return CdmError.TruncatedStream;
                        const gx = std.mem.readInt(u32, cdm_bytes[off + 8 ..][0..4], .little);
                        const gy = std.mem.readInt(u32, cdm_bytes[off + 12 ..][0..4], .little);
                        const gz = std.mem.readInt(u32, cdm_bytes[off + 16 ..][0..4], .little);
                        const lx = std.mem.readInt(u32, cdm_bytes[off + 20 ..][0..4], .little);
                        const ly = std.mem.readInt(u32, cdm_bytes[off + 24 ..][0..4], .little);
                        const lz = std.mem.readInt(u32, cdm_bytes[off + 28 ..][0..4], .little);
                        if (lx == 0 or ly == 0 or lz == 0) return CdmError.InvalidWorkgroupSize;
                        const wg_xy = std.math.mul(u32, lx, ly) catch return CdmError.InvalidWorkgroupSize;
                        const wg_tot = std.math.mul(u32, wg_xy, lz) catch return CdmError.InvalidWorkgroupSize;
                        if (wg_tot > MAX_WORKGROUP_THREADS) return CdmError.InvalidWorkgroupSize;
                        if (gx == 0 or gy == 0 or gz == 0) return CdmError.InvalidGridSize;
                        if ((gx % lx) != 0 or (gy % ly) != 0 or (gz % lz) != 0) return CdmError.InvalidGridSize;
                        const g_xy = std.math.mul(u64, gx, gy) catch return CdmError.LaunchExceedsThreadCap;
                        const g_tot = std.math.mul(u64, g_xy, gz) catch return CdmError.LaunchExceedsThreadCap;
                        if (g_tot > opts.max_threads_per_launch) return CdmError.LaunchExceedsThreadCap;
                        off += 32;
                    },
                    .indirect_global => {
                        if (off + 28 > cdm_bytes.len) return CdmError.TruncatedStream;
                        const ind_hi = std.mem.readInt(u32, cdm_bytes[off + 8 ..][0..4], .little);
                        const ind_lo = std.mem.readInt(u32, cdm_bytes[off + 12 ..][0..4], .little);
                        if ((ind_hi & ~@as(u32, 0xff)) != 0) return CdmError.NonZeroReservedBits;
                        if ((ind_lo & 3) != 0) return CdmError.MisalignedAddress;
                        const lx = std.mem.readInt(u32, cdm_bytes[off + 16 ..][0..4], .little);
                        const ly = std.mem.readInt(u32, cdm_bytes[off + 20 ..][0..4], .little);
                        const lz = std.mem.readInt(u32, cdm_bytes[off + 24 ..][0..4], .little);
                        if (lx == 0 or ly == 0 or lz == 0) return CdmError.InvalidWorkgroupSize;
                        const wg_xy = std.math.mul(u32, lx, ly) catch return CdmError.InvalidWorkgroupSize;
                        const wg_tot = std.math.mul(u32, wg_xy, lz) catch return CdmError.InvalidWorkgroupSize;
                        if (wg_tot > MAX_WORKGROUP_THREADS) return CdmError.InvalidWorkgroupSize;
                        off += 28;
                    },
                    .indirect_local => {
                        if (off + 16 > cdm_bytes.len) return CdmError.TruncatedStream;
                        const ind_hi = std.mem.readInt(u32, cdm_bytes[off + 8 ..][0..4], .little);
                        const ind_lo = std.mem.readInt(u32, cdm_bytes[off + 12 ..][0..4], .little);
                        if ((ind_hi & ~@as(u32, 0xff)) != 0) return CdmError.NonZeroReservedBits;
                        if ((ind_lo & 3) != 0) return CdmError.MisalignedAddress;
                        off += 16;
                    },
                }
                summary.launches += 1;
            },
            .barrier => {
                const mask = w0 & 0x1fff_ffff;
                if (mask != CDM_BARRIER_MASK_G13X and mask != CDM_BARRIER_MASK_FULL and mask != CDM_BARRIER_MASK_USC) {
                    return CdmError.UnverifiedBarrierMask;
                }
                summary.barriers += 1;
                off += 4;
            },
            .stream_link => {
                if (!opts.allow_links) return CdmError.IndirectOrLinkNotAllowed;
                if (off + 8 > cdm_bytes.len) return CdmError.TruncatedStream;
                if ((w0 & 0x0fff_ff00) != 0) return CdmError.NonZeroReservedBits;
                const lo = std.mem.readInt(u32, cdm_bytes[off + 4 ..][0..4], .little);
                if ((lo & 3) != 0) return CdmError.MisalignedAddress;
                const with_ret = ((w0 >> 28) & 1) != 0;
                summary.stream_links += 1;
                off += 8;
                if (!with_ret) terminated = true;
            },
            .stream_terminate => {
                if (off + 8 > cdm_bytes.len) return CdmError.TruncatedStream;
                if ((w0 & 0x1fff_ffff) != 0) return CdmError.NonZeroReservedBits;
                const w1 = std.mem.readInt(u32, cdm_bytes[off + 4 ..][0..4], .little);
                if (w1 != 0) return CdmError.NonZeroReservedBits;
                terminated = true;
                off += 8;
            },
            .stream_return => {
                if (!opts.allow_links) return CdmError.IndirectOrLinkNotAllowed;
                if (off + 8 > cdm_bytes.len) return CdmError.TruncatedStream;
                if ((w0 & 0x1fff_ffff) != 0) return CdmError.NonZeroReservedBits;
                const w1 = std.mem.readInt(u32, cdm_bytes[off + 4 ..][0..4], .little);
                if (w1 != 0) return CdmError.NonZeroReservedBits;
                off += 8;
                terminated = true;
            },
        }
    }

    if (!terminated) return CdmError.MissingTerminate;
    if (opts.require_launch and summary.launches == 0) return CdmError.EmptyCdmStream;
    return summary;
}

// ---------------------------------------------------------------------------
// Offline Unit Tests (bit-for-bit verified against Mesa Borealis agx_pack.h)
// ---------------------------------------------------------------------------

test "CDM and USC encoders match Mesa Borealis agx_pack.h golden bytes bit-for-bit" {
    // CDM_LAUNCH_WORD_0(u=16, t=0, s=0, p=0, direct): 0x12 0x10 0x00 0x00
    const w0_a = try packCdmLaunchWord0(.{
        .uniform_register_count = 16,
        .texture_state_register_count = 0,
        .sampler_state_register_count = .none,
        .preshader_register_count = 0,
        .mode = .direct,
    });
    try std.testing.expectEqualSlices(u8, &.{ 0x12, 0x10, 0x00, 0x00 }, std.mem.asBytes(&w0_a));

    // CDM_LAUNCH_WORD_0(u=512, t=0, s=0, p=32, indirect_global): 0x10 0x20 0x00 0x08
    const w0_b = try packCdmLaunchWord0(.{
        .uniform_register_count = 512,
        .texture_state_register_count = 0,
        .sampler_state_register_count = .none,
        .preshader_register_count = 32,
        .mode = .indirect_global,
    });
    try std.testing.expectEqualSlices(u8, &.{ 0x10, 0x20, 0x00, 0x08 }, std.mem.asBytes(&w0_b));

    // CDM_LAUNCH_WORD_1(0x123400): 0x00 0x34 0x12 0x00
    const w1 = try packCdmLaunchWord1(0x123400);
    try std.testing.expectEqualSlices(u8, &.{ 0x00, 0x34, 0x12, 0x00 }, std.mem.asBytes(&w1));

    // CDM barriers
    const b_g13x = packCdmBarrierG13X();
    try std.testing.expectEqualSlices(u8, &.{ 0x7f, 0x01, 0x00, 0x60 }, std.mem.asBytes(&b_g13x));
    const b_full = packCdmBarrierFull();
    try std.testing.expectEqualSlices(u8, &.{ 0xff, 0xff, 0x0f, 0x60 }, std.mem.asBytes(&b_full));
    const b_usc = packCdmBarrierUsc();
    try std.testing.expectEqualSlices(u8, &.{ 0x08, 0x00, 0x00, 0x60 }, std.mem.asBytes(&b_usc));

    // CDM_STREAM_TERMINATE
    const term = packCdmStreamTerminate();
    try std.testing.expectEqualSlices(u8, &.{ 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00 }, std.mem.asBytes(&term));

    // CDM_STREAM_LINK(0x1234567890, ret=0)
    const lnk = try packCdmStreamLink(0x12_3456_7890, false);
    try std.testing.expectEqualSlices(u8, &.{ 0x12, 0x00, 0x00, 0x20, 0x90, 0x78, 0x56, 0x34 }, std.mem.asBytes(&lnk));

    // USC_UNIFORM(start=4, size=16, buf=0x1234567890): verifies bit 24..25 overlap with 4B-aligned VA!
    try std.testing.expectEqualSlices(
        u8,
        &.{ 0x1d, 0x04, 0x00, 0x91, 0x78, 0x56, 0x34, 0x12 },
        &(try packUscUniform(4, 16, 0x12_3456_7890)),
    );
    // USC_UNIFORM(start=0, size=64, buf=0x100004000)
    try std.testing.expectEqualSlices(
        u8,
        &.{ 0x1d, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x01 },
        &(try packUscUniform(0, 64, 0x1_0000_4000)),
    );
    // USC_UNIFORM_HIGH(start=256+12, size=8, buf=0x200008000)
    try std.testing.expectEqualSlices(
        u8,
        &.{ 0x3d, 0x0c, 0x80, 0x00, 0x80, 0x00, 0x00, 0x02 },
        &(try packUscUniform(256 + 12, 8, 0x2_0000_8000)),
    );

    // USC_SHARED_NONE & USC_SHARED_16K
    try std.testing.expectEqualSlices(u8, &.{ 0x4d, 0x90, 0x00, 0x00 }, &(try packUscSharedCompute(0)));
    try std.testing.expectEqualSlices(u8, &.{ 0x4d, 0x91, 0x00, 0x40 }, &(try packUscSharedCompute(16384)));

    // USC_SHADER(code=0x4000, compute)
    try std.testing.expectEqualSlices(u8, &.{ 0x0d, 0x0c, 0x00, 0x40, 0x00, 0x00 }, &(try packUscShaderCompute(0x4000)));

    // USC_REGISTERS(gprs=48, spill=0)
    try std.testing.expectEqualSlices(u8, &.{ 0x8d, 0x06, 0x00, 0x01 }, &(try packUscRegistersCompute(48, 0)));

    // USC_PRESHADER(code=0x4200) & USC_NO_PRESHADER
    try std.testing.expectEqualSlices(u8, &.{ 0x38, 0x00, 0x80, 0xc0, 0x00, 0x42, 0x00, 0x00 }, &(try packUscPreshader(0x4200)));
    try std.testing.expectEqualSlices(u8, &.{ 0x88, 0x00 }, &packUscNoPreshader());
}

test "Offline CDM and USC validators accept valid replay chains and reject unsafe streams" {
    const usc_bounds = UscBounds{
        .code_start = 0x4000,
        .code_end = 0x10000,
        .pipeline_start = 0x20000,
        .pipeline_end = 0x40000,
    };

    // Build a complete valid USC pipeline with 80 uniform halfwords (splits 64 + 16),
    // 16 KiB SMEM, shader at 0x4000, 48 GPRs, preamble at 0x4200.
    var usc_mem: [128]u8 = undefined;
    var ub = UscBuilder.init(&usc_mem);
    try ub.emitUniformRange(0, 80, 0x2_0001_0000);
    try ub.emitSharedCompute(16384);
    try ub.emitShaderCompute(0x4000);
    try ub.emitRegistersCompute(48);
    try ub.emitPreshader(0x4200);

    const usum = try validateUscAgainstKernel(ub.written(), usc_bounds, .{
        .code_offset = 0x4000,
        .preamble_offset = 0x4200,
        .nr_gprs = 48,
        .shared_bytes = 16384,
        .push_count = 80,
        .readable_spans = &.{.{ .start = 0x2_0001_0000, .end = 0x2_0001_0000 + 256 }},
    });
    try std.testing.expectEqual(@as(u32, 2), usum.uniform_records);
    try std.testing.expectEqual(@as(u32, 80), usum.max_uniform_end_half);
    try std.testing.expect(usum.has_shared);
    try std.testing.expectEqual(@as(u32, 16384), usum.shared_bytes);
    try std.testing.expectEqual(@as(u32, 0x4000), usum.shader_code_offset);
    try std.testing.expectEqual(@as(u32, 48), usum.register_count);
    try std.testing.expect(usum.has_preshader);
    try std.testing.expectEqual(@as(u32, 0x4200), usum.preshader_code_offset);

    // Reject uniform source VA outside readable span
    try std.testing.expectError(CdmError.OutOfBounds, validateUscAgainstKernel(ub.written(), usc_bounds, .{
        .code_offset = 0x4000,
        .preamble_offset = 0x4200,
        .nr_gprs = 48,
        .shared_bytes = 16384,
        .push_count = 80,
        .readable_spans = &.{.{ .start = 0x2_0001_0000, .end = 0x2_0001_0000 + 100 }},
    }));

    // Reject mismatched entry point / kernel contract
    try std.testing.expectError(CdmError.KernelContractMismatch, validateUscAgainstKernel(ub.written(), usc_bounds, .{
        .code_offset = 0x4040,
        .preamble_offset = 0x4200,
        .nr_gprs = 48,
        .shared_bytes = 16384,
        .push_count = 80,
    }));

    // Reject missing USC_SHARED record
    var nosh_mem: [32]u8 = undefined;
    var ub_nosh = UscBuilder.init(&nosh_mem);
    try ub_nosh.emitShaderCompute(0x4000);
    try ub_nosh.emitRegistersCompute(32);
    try ub_nosh.emitNoPreshader();
    try std.testing.expectError(CdmError.MissingSharedRecord, validateUscPipeline(ub_nosh.written(), usc_bounds));

    // Verify encodeToGroups overflow safety
    try std.testing.expectError(CdmError.OutOfBounds, encodeToGroups(std.math.maxInt(u32), 64, 3));

    // Verify strict CDM allow-list rejects unknown pipeline offset and rejects bare STREAM_LINK
    const allow = [_]u32{ 0x20000, 0x20040 };
    var cdm_words_strict: [32]u32 = undefined;
    var cb_s = CdmBuilder.init(&cdm_words_strict);
    try cb_s.emitDirectLaunch(.{ .uniform_register_count = 80, .preshader_register_count = 16 }, 0x20000, .{ 16, 1, 1 }, .{ 32, 1, 1 });
    try cb_s.emitBarrierG13X();
    try cb_s.emitDirectLaunch(.{ .uniform_register_count = 16 }, 0x20040, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    try cb_s.emitTerminate();
    _ = try validateCdmStreamOpts(cb_s.writtenBytes(), usc_bounds, .{ .valid_pipeline_offsets = &allow });
    const bad_allow = [_]u32{0x20000};
    try std.testing.expectError(
        CdmError.UnknownPipelineOffset,
        validateCdmStreamOpts(cb_s.writtenBytes(), usc_bounds, .{ .valid_pipeline_offsets = &bad_allow }),
    );
    const link_only = try packCdmStreamLink(0x2_0000_0000, false);
    try std.testing.expectError(CdmError.IndirectOrLinkNotAllowed, validateCdmStream(std.mem.asBytes(&link_only), usc_bounds));

    // Reject nonzero spill_size at pack time AND at raw validation time
    try std.testing.expectError(CdmError.NonZeroSpillSize, packUscRegistersCompute(48, 1));
    var bad_usc: [128]u8 = undefined;
    @memcpy(bad_usc[0..ub.pos], ub.written());
    // Set spill_size bit (bit 18) in USC_REGISTERS word (offset 2*8 + 4 + 6 = 26)
    const reg_off: usize = 26;
    const reg_w = std.mem.readInt(u32, bad_usc[reg_off..][0..4], .little) | (1 << 18);
    std.mem.writeInt(u32, bad_usc[reg_off..][0..4], reg_w, .little);
    try std.testing.expectError(CdmError.NonZeroSpillSize, validateUscPipeline(bad_usc[0..ub.pos], usc_bounds));

    // Reject shader code outside mapped USC executable bounds
    var oob_usc_mem: [64]u8 = undefined;
    var ub_oob = UscBuilder.init(&oob_usc_mem);
    try ub_oob.emitSharedCompute(0);
    try ub_oob.emitShaderCompute(0x99000); // > code_end
    try ub_oob.emitRegistersCompute(32);
    try ub_oob.emitNoPreshader();
    try std.testing.expectError(CdmError.CodeOutOfBounds, validateUscPipeline(ub_oob.written(), usc_bounds));

    // Build a valid 2-dispatch + 1-barrier CDM stream
    var cdm_words: [32]u32 = undefined;
    var cb = CdmBuilder.init(&cdm_words);
    try cb.emitDirectLaunch(.{ .uniform_register_count = 80, .preshader_register_count = 16 }, 0x20000, .{ 16, 1, 1 }, .{ 32, 1, 1 });
    try cb.emitBarrierG13X();
    try cb.emitDirectLaunch(.{ .uniform_register_count = 16 }, 0x20040, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    try cb.emitTerminate();

    const csum = try validateCdmStream(cb.writtenBytes(), usc_bounds);
    try std.testing.expectEqual(@as(u32, 2), csum.launches);
    try std.testing.expectEqual(@as(u32, 1), csum.barriers);

    // Reject missing terminate (drop last 2 words)
    try std.testing.expectError(
        CdmError.MissingTerminate,
        validateCdmStream(std.mem.sliceAsBytes(cdm_words[0 .. cb.pos - 2]), usc_bounds),
    );

    // Reject misaligned USC pipeline pointer
    try std.testing.expectError(CdmError.MisalignedAddress, packCdmLaunchWord1(0x20004));

    // Static grid-bounds check (SOFT_FAULTS silent-OOB guard)
    try validateGridBounds(.{ 16, 1, 1 }, .{ 32, 1, 1 }, 1, 4, 16 * 32 * 4, null);
    try std.testing.expectError(
        CdmError.GridExceedsBufferBounds,
        validateGridBounds(.{ 16, 1, 1 }, .{ 32, 1, 1 }, 1, 4, 16 * 32 * 4 - 4, null),
    );
    // Bounds-checked kernel with explicit n_elems passes even when grid rounds up
    try validateGridBounds(.{ 16, 1, 1 }, .{ 32, 1, 1 }, 1, 4, 500 * 4, 500);
    // Reject >1024 threads/workgroup
    try std.testing.expectError(
        CdmError.InvalidWorkgroupSize,
        validateGridBounds(.{ 1, 1, 1 }, .{ 64, 32, 1 }, 1, 4, 1 << 20, null),
    );
}
