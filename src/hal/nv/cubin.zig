//! Strict NVIDIA 64-bit ELF cubin code-object loader & metadata extractor.
//!
//! Validates ELF64 header, CUDA machine ID, target SM architecture, section bounds,
//! absence of unsupported `.rela.text.<entry>` relocations, and parses `.nv.info`
//! / `.nv.info.<entry>` attributes (`EIATTR_REGCOUNT`, `EIATTR_FRAME_SIZE`,
//! `EIATTR_MIN_STACK_SIZE`, `EIATTR_PARAM_CBANK`, `EIATTR_KPARAM_INFO`).

const std = @import("std");

pub const CubinError = error{
    InvalidElfHeader,
    UnsupportedElfClassOrEndian,
    UnsupportedMachine,
    TruncatedSectionTable,
    InvalidStringTable,
    SectionOutOfBounds,
    EntryNotFound,
    UnsupportedRelocations,
    UnsupportedConstantBank,
    UnsupportedStackOrLocalMemory,
    MissingParamCbank,
    InvalidNvInfo,
    TooManyParams,
};

pub const EM_CUDA: u16 = 190;
const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_REL: u32 = 9;

// NVIDIA .nv.info attribute formats (EIFMT_*)
const EIFMT_NVAL: u8 = 0x01;
const EIFMT_BVAL: u8 = 0x02;
const EIFMT_HVAL: u8 = 0x03;
const EIFMT_SVAL: u8 = 0x04;

// NVIDIA .nv.info attribute codes (EIATTR_*)
const EIATTR_PARAM_CBANK: u8 = 0x0a;
const EIATTR_FRAME_SIZE: u8 = 0x11;
const EIATTR_MIN_STACK_SIZE: u8 = 0x12;
const EIATTR_KPARAM_INFO: u8 = 0x17;
const EIATTR_REGCOUNT: u8 = 0x2f;

const Elf64Ehdr = extern struct {
    e_ident: [16]u8,
    e_type: u16,
    e_machine: u16,
    e_version: u32,
    e_entry: u64,
    e_phoff: u64,
    e_shoff: u64,
    e_flags: u32,
    e_ehsize: u16,
    e_phentsize: u16,
    e_phnum: u16,
    e_shentsize: u16,
    e_shnum: u16,
    e_shstrndx: u16,
};

const Elf64Shdr = extern struct {
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
};

const Elf64Sym = extern struct {
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
};

pub const ParamInfo = struct {
    ordinal: u16 = 0,
    offset: u16 = 0,
    size: u16 = 0,
};

pub const ParsedCubin = struct {
    /// Target SM number extracted from `e_flags` (e.g. 86 for sm_86, 120 for sm_120).
    sm_arch: u16,
    /// Slice into the original cubin bytes containing `.text.<entry>` SASS code.
    text: []const u8,
    /// Optional initial `.nv.constant0.<entry>` template bytes (usually zeroed).
    cb0_template: []const u8,
    /// Required CB0 size reported by `.nv.constant0.<entry>` (or param_base + param_total_size).
    cb0_size: u32,
    /// Byte offset inside CB0 where user kernel parameters begin (`0x160` on sm_86, `0x380` on sm_120).
    param_base_offset: u16,
    /// Total byte size of packed user kernel parameters.
    param_total_size: u16,
    /// Static shared memory section size (`.nv.shared.<entry>`), 0 if absent.
    static_shared_bytes: u32,
    /// Register count per thread (from `EIATTR_REGCOUNT` or fallback `sh_info >> 24`).
    reg_count: u16,
    /// Frame size reported by `EIATTR_FRAME_SIZE`.
    frame_size: u32,
    /// Minimum stack size reported by `EIATTR_MIN_STACK_SIZE`.
    min_stack_size: u32,
    /// Number of hardware barriers needed (at least 1 when shared memory or sync is used).
    barrier_count: u8,
    /// Parsed `EIATTR_KPARAM_INFO` parameter descriptors.
    params: [32]ParamInfo = .{ParamInfo{}} ** 32,
    param_count: u8 = 0,

    pub fn effectiveSharedBytes(self: *const ParsedCubin, dynamic_shared_bytes: u32) u32 {
        // Reserve 0x400 driver shared scratch baseline when static shared is small/absent.
        const base: u32 = if (self.sm_arch >= 100)
            @max(self.static_shared_bytes, 0x400) + dynamic_shared_bytes
        else
            0x400 + self.static_shared_bytes + dynamic_shared_bytes;
        return std.mem.alignForward(u32, base, 128);
    }
};

fn readU16(bytes: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, bytes[off..][0..2], .little);
}

fn readU32(bytes: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, bytes[off..][0..4], .little);
}

fn readStructAt(comptime T: type, bytes: []const u8, off: usize) CubinError!T {
    const end = std.math.add(usize, off, @sizeOf(T)) catch return CubinError.SectionOutOfBounds;
    if (end > bytes.len) return CubinError.SectionOutOfBounds;
    return std.mem.bytesToValue(T, bytes[off..end]);
}

fn readCString(table: []const u8, off: u32) CubinError![]const u8 {
    if (off >= table.len) return CubinError.InvalidStringTable;
    const rest = table[off..];
    const nul = std.mem.indexOfScalar(u8, rest, 0) orelse return CubinError.InvalidStringTable;
    return rest[0..nul];
}

fn sectionBytes(bytes: []const u8, sh: Elf64Shdr) CubinError![]const u8 {
    if (sh.sh_type == SHT_NOBITS) return &.{};
    const off: usize = std.math.cast(usize, sh.sh_offset) orelse return CubinError.SectionOutOfBounds;
    const sz: usize = std.math.cast(usize, sh.sh_size) orelse return CubinError.SectionOutOfBounds;
    const end = std.math.add(usize, off, sz) catch return CubinError.SectionOutOfBounds;
    if (end > bytes.len) return CubinError.SectionOutOfBounds;
    return bytes[off..end];
}

fn matchesPrefixed(name: []const u8, prefix: []const u8, entry: []const u8) bool {
    if (name.len != prefix.len + entry.len) return false;
    return std.mem.eql(u8, name[0..prefix.len], prefix) and std.mem.eql(u8, name[prefix.len..], entry);
}

pub const ParseOptions = struct {
    allow_local_mem: bool = false,
};

pub fn parse(cubin_bytes: []const u8, entry_name: []const u8, opts: ParseOptions) CubinError!ParsedCubin {
    if (cubin_bytes.len < @sizeOf(Elf64Ehdr)) return CubinError.InvalidElfHeader;
    const ehdr = try readStructAt(Elf64Ehdr, cubin_bytes, 0);

    if (!std.mem.eql(u8, ehdr.e_ident[0..4], "\x7fELF")) return CubinError.InvalidElfHeader;
    if (ehdr.e_ident[4] != 2 or ehdr.e_ident[5] != 1) return CubinError.UnsupportedElfClassOrEndian; // ELF64 LE
    if (ehdr.e_machine != EM_CUDA) return CubinError.UnsupportedMachine;
    if (ehdr.e_shentsize < @sizeOf(Elf64Shdr) or ehdr.e_shnum == 0 or ehdr.e_shstrndx >= ehdr.e_shnum) {
        return CubinError.TruncatedSectionTable;
    }

    const sh_table_off: usize = std.math.cast(usize, ehdr.e_shoff) orelse return CubinError.TruncatedSectionTable;
    const sh_ent_sz: usize = ehdr.e_shentsize;
    const sh_table_len = std.math.mul(usize, sh_ent_sz, ehdr.e_shnum) catch return CubinError.TruncatedSectionTable;
    const sh_table_end = std.math.add(usize, sh_table_off, sh_table_len) catch return CubinError.TruncatedSectionTable;
    if (sh_table_end > cubin_bytes.len) return CubinError.TruncatedSectionTable;

    const shstr_sh = try readStructAt(Elf64Shdr, cubin_bytes, sh_table_off + @as(usize, ehdr.e_shstrndx) * sh_ent_sz);
    const shstrtab = try sectionBytes(cubin_bytes, shstr_sh);

    const sm_arch: u16 = @intCast((ehdr.e_flags >> 8) & 0xff);

    var text_sh: ?Elf64Shdr = null;
    var text_sh_idx: u16 = 0;
    var cb0_sh: ?Elf64Shdr = null;
    var cb0_sh_idx: ?u16 = null;
    var shared_sh: ?Elf64Shdr = null;
    var global_info_sh: ?Elf64Shdr = null;
    var kernel_info_sh: ?Elf64Shdr = null;
    var symtab_sh: ?Elf64Shdr = null;

    var idx: u16 = 0;
    while (idx < ehdr.e_shnum) : (idx += 1) {
        const sh = try readStructAt(Elf64Shdr, cubin_bytes, sh_table_off + @as(usize, idx) * sh_ent_sz);
        const name = try readCString(shstrtab, sh.sh_name);

        if (matchesPrefixed(name, ".text.", entry_name)) {
            text_sh = sh;
            text_sh_idx = idx;
        } else if (matchesPrefixed(name, ".nv.constant0.", entry_name)) {
            cb0_sh = sh;
            cb0_sh_idx = idx;
        } else if (std.mem.startsWith(u8, name, ".nv.constant") and
            !std.mem.startsWith(u8, name, ".nv.constant0.") and
            sh.sh_size > 0)
        {
            // Reject unsupported non-CB0 constant banks targeting this entry (e.g. .nv.constant2.<entry> jump tables).
            if (std.mem.endsWith(u8, name, entry_name)) {
                return CubinError.UnsupportedConstantBank;
            }
        } else if (matchesPrefixed(name, ".nv.shared.", entry_name)) {
            shared_sh = sh;
        } else if (std.mem.eql(u8, name, ".nv.info")) {
            global_info_sh = sh;
        } else if (matchesPrefixed(name, ".nv.info.", entry_name)) {
            kernel_info_sh = sh;
        } else if (sh.sh_type == SHT_SYMTAB) {
            symtab_sh = sh;
        }
    }

    const text_hdr = text_sh orelse return CubinError.EntryNotFound;
    const text_slice = try sectionBytes(cubin_bytes, text_hdr);
    if (text_slice.len == 0) return CubinError.EntryNotFound;

    // Second pass: strictly reject any non-empty REL/RELA section targeting .text.<entry> or .nv.constant0.<entry>.
    idx = 0;
    while (idx < ehdr.e_shnum) : (idx += 1) {
        const sh = try readStructAt(Elf64Shdr, cubin_bytes, sh_table_off + @as(usize, idx) * sh_ent_sz);
        if ((sh.sh_type == SHT_RELA or sh.sh_type == SHT_REL) and sh.sh_size > 0) {
            if (sh.sh_info == text_sh_idx) return CubinError.UnsupportedRelocations;
            if (cb0_sh_idx) |c0_i| {
                if (sh.sh_info == c0_i) return CubinError.UnsupportedRelocations;
            }
        }
    }

    // Require an exact matching entry symbol at offset 0 inside `.text.<entry>`.
    var entry_sym_idx: ?u32 = null;
    if (symtab_sh) |st| {
        if (st.sh_entsize >= @sizeOf(Elf64Sym) and st.sh_link < ehdr.e_shnum) {
            const str_sh = try readStructAt(Elf64Shdr, cubin_bytes, sh_table_off + @as(usize, @intCast(st.sh_link)) * sh_ent_sz);
            const strtab = try sectionBytes(cubin_bytes, str_sh);
            const sym_bytes = try sectionBytes(cubin_bytes, st);
            const count = sym_bytes.len / @as(usize, @intCast(st.sh_entsize));
            var s_i: usize = 0;
            while (s_i < count) : (s_i += 1) {
                const sym = try readStructAt(Elf64Sym, sym_bytes, s_i * @as(usize, @intCast(st.sh_entsize)));
                const sname = readCString(strtab, sym.st_name) catch continue;
                if (std.mem.eql(u8, sname, entry_name) and sym.st_shndx == text_sh_idx) {
                    if (sym.st_value != 0) return CubinError.EntryNotFound;
                    entry_sym_idx = @intCast(s_i);
                    break;
                }
            }
        }
    }
    const sym_idx_required = entry_sym_idx orelse return CubinError.EntryNotFound;

    var out: ParsedCubin = .{
        .sm_arch = sm_arch,
        .text = text_slice,
        .cb0_template = &.{},
        .cb0_size = 0,
        .param_base_offset = 0,
        .param_total_size = 0,
        .static_shared_bytes = if (shared_sh) |s| @intCast(s.sh_size) else 0,
        .reg_count = @intCast((text_hdr.sh_info >> 24) & 0xff),
        .frame_size = 0,
        .min_stack_size = 0,
        .barrier_count = 1,
    };

    if (cb0_sh) |c0| {
        out.cb0_template = try sectionBytes(cubin_bytes, c0);
        out.cb0_size = @intCast(c0.sh_size);
    }

    // Parse global `.nv.info` for EIATTR_REGCOUNT / EIATTR_FRAME_SIZE / EIATTR_MIN_STACK_SIZE.
    // Note: when `allow_local_mem == false`, also track max frame/stack across any helper/callee symbols!
    if (global_info_sh) |ginfo| {
        const data = try sectionBytes(cubin_bytes, ginfo);
        try parseNvInfo(data, sym_idx_required, !opts.allow_local_mem, &out);
    }

    // Parse per-kernel `.nv.info.<entry>` for EIATTR_PARAM_CBANK & EIATTR_KPARAM_INFO.
    var has_param_cbank = false;
    if (kernel_info_sh) |kinfo| {
        const data = try sectionBytes(cubin_bytes, kinfo);
        has_param_cbank = try parseKernelNvInfo(data, &out);
    }

    if (!has_param_cbank) return CubinError.MissingParamCbank;
    if (!opts.allow_local_mem and (out.frame_size > 0 or out.min_stack_size > 0)) {
        return CubinError.UnsupportedStackOrLocalMemory;
    }

    const min_cb0 = @as(u32, out.param_base_offset) + @as(u32, out.param_total_size);
    if (out.cb0_size < min_cb0) out.cb0_size = min_cb0;

    return out;
}

fn parseNvInfo(data: []const u8, entry_sym_idx: u32, check_all_frames: bool, out: *ParsedCubin) CubinError!void {
    var off: usize = 0;
    while (off < data.len) {
        if (off + 4 > data.len) return CubinError.InvalidNvInfo;
        const fmt = data[off];
        const attr = data[off + 1];
        const val = readU16(data, off + 2);
        off += 4;
        switch (fmt) {
            EIFMT_NVAL, EIFMT_BVAL, EIFMT_HVAL => {},
            EIFMT_SVAL => {
                if (off + val > data.len) return CubinError.InvalidNvInfo;
                const payload = data[off .. off + val];
                off += val;
                if (payload.len >= 8) {
                    const sym_idx = readU32(payload, 0);
                    const attr_val = readU32(payload, 4);
                    if (sym_idx == entry_sym_idx) {
                        switch (attr) {
                            EIATTR_REGCOUNT => out.reg_count = @intCast(attr_val),
                            EIATTR_FRAME_SIZE => out.frame_size = @max(out.frame_size, attr_val),
                            EIATTR_MIN_STACK_SIZE => out.min_stack_size = @max(out.min_stack_size, attr_val),
                            else => {},
                        }
                    } else if (check_all_frames) {
                        // Guard against non-zero stack/frame in any callee/helper function in the cubin!
                        switch (attr) {
                            EIATTR_FRAME_SIZE => out.frame_size = @max(out.frame_size, attr_val),
                            EIATTR_MIN_STACK_SIZE => out.min_stack_size = @max(out.min_stack_size, attr_val),
                            else => {},
                        }
                    }
                }
            },
            else => return CubinError.InvalidNvInfo,
        }
    }
}

fn parseKernelNvInfo(data: []const u8, out: *ParsedCubin) CubinError!bool {
    var has_param_cbank = false;
    var off: usize = 0;
    while (off < data.len) {
        if (off + 4 > data.len) return CubinError.InvalidNvInfo;
        const fmt = data[off];
        const attr = data[off + 1];
        const val = readU16(data, off + 2);
        off += 4;
        switch (fmt) {
            EIFMT_NVAL, EIFMT_BVAL, EIFMT_HVAL => {},
            EIFMT_SVAL => {
                if (off + val > data.len) return CubinError.InvalidNvInfo;
                const payload = data[off .. off + val];
                off += val;
                if (attr == EIATTR_PARAM_CBANK and payload.len >= 8) {
                    out.param_base_offset = readU16(payload, 4);
                    out.param_total_size = readU16(payload, 6);
                    has_param_cbank = true;
                } else if (attr == EIATTR_KPARAM_INFO and payload.len >= 12) {
                    if (out.param_count >= out.params.len) return CubinError.TooManyParams;
                    const ordinal = readU16(payload, 4);
                    const param_off = readU16(payload, 6);
                    const flags_size = readU32(payload, 8);
                    const param_sz: u16 = @intCast((flags_size >> 18) & 0x3fff);
                    out.params[out.param_count] = .{
                        .ordinal = ordinal,
                        .offset = param_off,
                        .size = param_sz,
                    };
                    out.param_count += 1;
                }
            },
            else => return CubinError.InvalidNvInfo,
        }
    }
    return has_param_cbank;
}

test "Parse real embedded sm_86 and sm_120 cubins" {
    const kabi = @import("../../kernels/abi.zig");

    const add86 = try parse(@embedFile("../../kernels/nv/cubin/add_sm_86.cubin"), "nano_add", .{});
    try std.testing.expectEqual(@as(u16, 86), add86.sm_arch);
    try std.testing.expectEqual(@as(u16, 0x160), add86.param_base_offset);
    try std.testing.expectEqual(@as(u16, @sizeOf(kabi.AddArgs)), add86.param_total_size);
    try std.testing.expect(add86.reg_count >= 8 and add86.reg_count <= 64);
    try std.testing.expectEqual(@as(u32, 0), add86.frame_size);

    const add120 = try parse(@embedFile("../../kernels/nv/cubin/add_sm_120.cubin"), "nano_add", .{});
    try std.testing.expectEqual(@as(u16, 120), add120.sm_arch);
    try std.testing.expectEqual(@as(u16, 0x380), add120.param_base_offset);
    try std.testing.expectEqual(@as(u16, @sizeOf(kabi.AddArgs)), add120.param_total_size);
    try std.testing.expect(add120.reg_count >= 8 and add120.reg_count <= 64);

    const red86 = try parse(@embedFile("../../kernels/nv/cubin/reduce_sm_86.cubin"), "nano_reduce_f32", .{});
    try std.testing.expectEqual(@as(u32, 32), red86.static_shared_bytes);
    const red120 = try parse(@embedFile("../../kernels/nv/cubin/reduce_sm_120.cubin"), "nano_reduce_f32", .{});
    try std.testing.expectEqual(@as(u32, 0x420), red120.static_shared_bytes);

    const rms86 = try parse(@embedFile("../../kernels/nv/cubin/rmsnorm_sm_86.cubin"), "nano_rmsnorm", .{});
    try std.testing.expectEqual(@as(u32, 36), rms86.static_shared_bytes);
    try std.testing.expectEqual(@as(u16, @sizeOf(kabi.RmsNormArgs)), rms86.param_total_size);
    const rms120 = try parse(@embedFile("../../kernels/nv/cubin/rmsnorm_sm_120.cubin"), "nano_rmsnorm", .{});
    try std.testing.expectEqual(@as(u32, 0x424), rms120.static_shared_bytes);
    try std.testing.expectEqual(@as(u16, @sizeOf(kabi.RmsNormArgs)), rms120.param_total_size);

    const aff86 = try parse(@embedFile("../../kernels/nv/cubin/affine8_sm_86.cubin"), "nano_affine8", .{});
    try std.testing.expectEqual(@as(u16, @sizeOf(kabi.Affine8Args)), aff86.param_total_size);
    const aff120 = try parse(@embedFile("../../kernels/nv/cubin/affine8_sm_120.cubin"), "nano_affine8", .{});
    try std.testing.expectEqual(@as(u16, @sizeOf(kabi.Affine8Args)), aff120.param_total_size);

    const mbw86 = try parse(@embedFile("../../kernels/nv/cubin/membw_sm_86.cubin"), "nano_membw", .{});
    try std.testing.expectEqual(@as(u16, @sizeOf(kabi.MembwArgs)), mbw86.param_total_size);
    const mbw120 = try parse(@embedFile("../../kernels/nv/cubin/membw_sm_120.cubin"), "nano_membw", .{});
    try std.testing.expectEqual(@as(u16, @sizeOf(kabi.MembwArgs)), mbw120.param_total_size);

    // Malformed ELF rejected cleanly
    try std.testing.expectError(CubinError.InvalidElfHeader, parse("not an elf", "nano_add", .{}));

    // Validate ALL 17 Qwen4 kernels in BOTH sm_86 and sm_120 cubins match Zig ABI structs byte-for-byte!
    const q4_86 = @embedFile("../../kernels/nv/cubin/qwen4_sm_86.cubin");
    const q4_120 = @embedFile("../../kernels/nv/cubin/qwen4_sm_120.cubin");
    const checks = .{
        .{ "qwen4_embed_affine8", @sizeOf(kabi.Qwen4EmbedAffine8Args) },
        .{ "qwen4_qmm_affine8", @sizeOf(kabi.Qwen4QmmAffine8Args) },
        .{ "qwen4_ple_gate", @sizeOf(kabi.Qwen4PlePostArgs) },
        .{ "qwen4_ple_conv", @sizeOf(kabi.Qwen4PlePostArgs) },
        .{ "qwen4_hc_norm_down", @sizeOf(kabi.Qwen4HcNormDownArgs) },
        .{ "qwen4_hc_fuse", @sizeOf(kabi.Qwen4HcFuseArgs) },
        .{ "qwen4_gdn_conv", @sizeOf(kabi.Qwen4GdnConvArgs) },
        .{ "qwen4_gdn_delta", @sizeOf(kabi.Qwen4GdnDeltaArgs) },
        .{ "qwen4_rmsnorm_gated", @sizeOf(kabi.Qwen4RmsNormGatedArgs) },
        .{ "qwen4_attn_qk_rope", @sizeOf(kabi.Qwen4AttnQkRopeArgs) },
        .{ "qwen4_attn_sdpa", @sizeOf(kabi.Qwen4AttnSdpaArgs) },
        .{ "qwen4_moe_router", @sizeOf(kabi.Qwen4MoeRouterArgs) },
        .{ "qwen4_sh_gate_up", @sizeOf(kabi.Qwen4ShGateUpArgs) },
        .{ "qwen4_hc_norm_down_d", @sizeOf(kabi.Qwen4HcNormDownArgs) },
        .{ "qwen4_moe_gate_up", @sizeOf(kabi.Qwen4MoeGateUpArgs) },
        .{ "qwen4_moe_down_fused", @sizeOf(kabi.Qwen4MoeDownFusedArgs) },
        .{ "qwen4_qmm_affine6", @sizeOf(kabi.Qwen4QmmAffine6Args) },
        .{ "qwen4_qmm_affine6_s1", @sizeOf(kabi.Qwen4QmmAffine6Args) },
        .{ "qwen4_argmax_fast", @sizeOf(kabi.Qwen4ArgmaxFastArgs) },
        .{ "qwen4_mtp_prep", @sizeOf(kabi.Qwen4MtpPrepArgs) },
        .{ "qwen4_attn_qk_rope_q8", @sizeOf(kabi.Qwen4AttnQkRopeQ8Args) },
        .{ "qwen4_attn_sdpa_q8", @sizeOf(kabi.Qwen4AttnSdpaQ8Args) },
        .{ "qwen4_qmm_affine8_s2", @sizeOf(kabi.Qwen4QmmAffine8Args) },
        .{ "qwen4_hc_norm_down_s2_d", @sizeOf(kabi.Qwen4HcNormDownArgs) },
        .{ "qwen4_hc_up_s2", @sizeOf(kabi.Qwen4HcFuseArgs) },
        .{ "qwen4_sh_gate_up_s2", @sizeOf(kabi.Qwen4ShGateUpArgs) },
        .{ "qwen4_moe_gate_up_s2", @sizeOf(kabi.Qwen4MoeGateUpArgs) },
        .{ "qwen4_moe_down_fused_s2", @sizeOf(kabi.Qwen4MoeDownFusedS2Args) },
        .{ "qwen4_qmm_affine6_s2", @sizeOf(kabi.Qwen4QmmAffine6Args) },
        .{ "qwen4_cand_compact", @sizeOf(kabi.Qwen4CandCompactArgs) },
        .{ "qwen4_qmm_affine8_gemm", @sizeOf(kabi.Qwen4QmmAffine8Args) },
        .{ "qwen4_sh_gate_up_gemm", @sizeOf(kabi.Qwen4ShGateUpGemmArgs) },
        .{ "qwen4_moe_router_gemm", @sizeOf(kabi.Qwen4MoeRouterArgs) },
        .{ "qwen4_moe_group", @sizeOf(kabi.Qwen4MoeGroupArgs) },
        .{ "qwen4_moe_gate_up_gemm", @sizeOf(kabi.Qwen4MoeGateUpGemmArgs) },
        .{ "qwen4_moe_down_gemm", @sizeOf(kabi.Qwen4MoeDownGemmArgs) },
        .{ "qwen4_moe_combine_s", @sizeOf(kabi.Qwen4MoeCombineArgs) },
    };
    inline for (checks) |c| {
        const m86 = try parse(q4_86, c[0], .{});
        try std.testing.expectEqual(@as(u16, 86), m86.sm_arch);
        try std.testing.expectEqual(@as(u16, c[1]), m86.param_total_size);
        try std.testing.expectEqual(@as(u32, 0), m86.frame_size);

        const m120 = try parse(q4_120, c[0], .{});
        try std.testing.expectEqual(@as(u16, 120), m120.sm_arch);
        try std.testing.expectEqual(@as(u16, c[1]), m120.param_total_size);
        try std.testing.expectEqual(@as(u32, 0), m120.frame_size);
    }
}
