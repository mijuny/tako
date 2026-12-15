//! Zero-ROCm AMDHSA ELF64 (Code Object V4/V5/V6) parser & validator.
//! Extracts PT_LOAD segments and 64-byte `.kd` kernel descriptors with strict zero-stack checks.

const std = @import("std");
const abi = @import("kfd_abi.zig");

pub const HsacoError = error{
    InvalidElf,
    UnsupportedElfClass,
    UnsupportedMachine,
    UnsupportedTargetIsa,
    UnsupportedIsaFeatures,
    UnsupportedOsAbi,
    UnsupportedCodeObjectVersion,
    UnsupportedRelocation,
    UndefinedExternalSymbol,
    NoLoadSegments,
    KernelNotFound,
    InvalidKernelDescriptor,
    InvalidKernelEntry,
    StackMemoryNotAllowed,
    DynamicStackNotAllowed,
    NotWave32,
};

const ELF_MAGIC = "\x7fELF";
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ELFOSABI_AMDGPU_HSA: u8 = 64;
const EM_AMDGPU: u16 = 224;
const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_DYNSYM: u32 = 11;
const R_AMDGPU_NONE: u32 = 0;
const R_AMDGPU_RELATIVE64: u32 = 13;

pub const EF_AMDGPU_MACH_MASK: u32 = 0x00ff;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1200: u32 = 0x48;
pub const EF_AMDGPU_FEATURE_XNACK_MASK: u32 = 0x0300;
pub const EF_AMDGPU_FEATURE_XNACK_ON: u32 = 0x0300;
pub const EF_AMDGPU_FEATURE_SRAMECC_MASK: u32 = 0x0c00;
pub const EF_AMDGPU_FEATURE_SRAMECC_ON: u32 = 0x0c00;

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

const Elf64Phdr = extern struct {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_paddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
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

const Elf64Rela = extern struct {
    r_offset: u64,
    r_info: u64,
    r_addend: i64,
};

pub const ParsedImage = struct {
    min_vaddr: u64,
    load_span: u64,
    abi_version: u8,
    e_flags: u32,
};

pub const KernelInfo = struct {
    kd_rel_offset: u64,
    desc: abi.AmdHsaKernelDescriptor,
};

fn readStruct(comptime T: type, bytes: []const u8, off: usize) !T {
    if (off > bytes.len or bytes.len - off < @sizeOf(T)) return HsacoError.InvalidElf;
    var out: T = undefined;
    @memcpy(std.mem.asBytes(&out), bytes[off .. off + @sizeOf(T)]);
    return out;
}

fn vaRangeInLoadSegment(elf: []const u8, ehdr: Elf64Ehdr, va: u64, len: u64) bool {
    const phoff_u = std.math.cast(usize, ehdr.e_phoff) orelse return false;
    for (0..ehdr.e_phnum) |i| {
        const ph_stride = std.math.mul(usize, i, @as(usize, ehdr.e_phentsize)) catch return false;
        const off = std.math.add(usize, phoff_u, ph_stride) catch return false;
        const ph = readStruct(Elf64Phdr, elf, off) catch return false;
        if (ph.p_type != PT_LOAD or ph.p_memsz == 0) continue;
        if (va >= ph.p_vaddr) {
            const rel = va - ph.p_vaddr;
            if (rel <= ph.p_memsz and ph.p_memsz - rel >= len) return true;
        }
    }
    return false;
}

fn vaRangeInFileBackedLoadSegment(elf: []const u8, ehdr: Elf64Ehdr, va: u64, len: u64) bool {
    const phoff_u = std.math.cast(usize, ehdr.e_phoff) orelse return false;
    for (0..ehdr.e_phnum) |i| {
        const ph_stride = std.math.mul(usize, i, @as(usize, ehdr.e_phentsize)) catch return false;
        const off = std.math.add(usize, phoff_u, ph_stride) catch return false;
        const ph = readStruct(Elf64Phdr, elf, off) catch return false;
        if (ph.p_type != PT_LOAD or ph.p_filesz == 0) continue;
        if (va >= ph.p_vaddr) {
            const rel = va - ph.p_vaddr;
            if (rel <= ph.p_filesz and ph.p_filesz - rel >= len) return true;
        }
    }
    return false;
}

pub fn inspectImage(elf: []const u8) !ParsedImage {
    const ehdr = try readStruct(Elf64Ehdr, elf, 0);
    if (!std.mem.eql(u8, ehdr.e_ident[0..4], ELF_MAGIC)) return HsacoError.InvalidElf;
    if (ehdr.e_ident[4] != ELFCLASS64 or ehdr.e_ident[5] != ELFDATA2LSB) return HsacoError.UnsupportedElfClass;
    if (ehdr.e_ident[7] != ELFOSABI_AMDGPU_HSA) return HsacoError.UnsupportedOsAbi;
    // ABI version 2=V4, 3=V5, 4=V6
    if (ehdr.e_ident[8] < 2 or ehdr.e_ident[8] > 4) return HsacoError.UnsupportedCodeObjectVersion;
    if (ehdr.e_machine != EM_AMDGPU) return HsacoError.UnsupportedMachine;
    if ((ehdr.e_flags & EF_AMDGPU_MACH_MASK) != EF_AMDGPU_MACH_AMDGCN_GFX1200) return HsacoError.UnsupportedTargetIsa;
    if ((ehdr.e_flags & ~@as(u32, 0x0fff)) != 0) return HsacoError.UnsupportedIsaFeatures;
    if ((ehdr.e_flags & EF_AMDGPU_FEATURE_XNACK_MASK) == EF_AMDGPU_FEATURE_XNACK_ON) return HsacoError.UnsupportedIsaFeatures;
    if ((ehdr.e_flags & EF_AMDGPU_FEATURE_SRAMECC_MASK) == EF_AMDGPU_FEATURE_SRAMECC_ON) return HsacoError.UnsupportedIsaFeatures;
    if (ehdr.e_phentsize < @sizeOf(Elf64Phdr) or ehdr.e_phnum == 0) return HsacoError.NoLoadSegments;

    var min_va: u64 = std.math.maxInt(u64);
    var max_va: u64 = 0;
    var found = false;

    for (0..ehdr.e_phnum) |i| {
        const ph_stride = std.math.mul(usize, i, @as(usize, ehdr.e_phentsize)) catch return HsacoError.InvalidElf;
        const phoff_u = std.math.cast(usize, ehdr.e_phoff) orelse return HsacoError.InvalidElf;
        const off = std.math.add(usize, phoff_u, ph_stride) catch return HsacoError.InvalidElf;
        const ph = try readStruct(Elf64Phdr, elf, off);
        if (ph.p_type != PT_LOAD) continue;
        if (ph.p_filesz > ph.p_memsz) return HsacoError.InvalidElf;
        if (ph.p_memsz == 0) continue;
        if (ph.p_offset > elf.len or ph.p_filesz > elf.len - ph.p_offset) return HsacoError.InvalidElf;
        const end_va = std.math.add(u64, ph.p_vaddr, ph.p_memsz) catch return HsacoError.InvalidElf;
        if (ph.p_vaddr < min_va) min_va = ph.p_vaddr;
        if (end_va > max_va) max_va = end_va;
        found = true;
    }
    if (!found) return HsacoError.NoLoadSegments;

    // Validate relocations (only NONE or RELATIVE64 allowed) and reject undefined external dynamic symbols!
    if (ehdr.e_shoff != 0 and ehdr.e_shnum > 0 and ehdr.e_shentsize >= @sizeOf(Elf64Shdr)) {
        const shoff_u = std.math.cast(usize, ehdr.e_shoff) orelse return HsacoError.InvalidElf;
        for (0..ehdr.e_shnum) |si| {
            const sh_stride = std.math.mul(usize, si, @as(usize, ehdr.e_shentsize)) catch return HsacoError.InvalidElf;
            const soff = std.math.add(usize, shoff_u, sh_stride) catch return HsacoError.InvalidElf;
            const sh = try readStruct(Elf64Shdr, elf, soff);
            if (sh.sh_type == SHT_DYNSYM) {
                if (sh.sh_entsize < @sizeOf(Elf64Sym) or sh.sh_offset > elf.len or sh.sh_size > elf.len - sh.sh_offset) return HsacoError.InvalidElf;
                const nsym = sh.sh_size / sh.sh_entsize;
                const base_off = std.math.cast(usize, sh.sh_offset) orelse return HsacoError.InvalidElf;
                const ent_sz = std.math.cast(usize, sh.sh_entsize) orelse return HsacoError.InvalidElf;
                for (1..std.math.cast(usize, nsym) orelse return HsacoError.InvalidElf) |yi| {
                    const y_stride = std.math.mul(usize, yi, ent_sz) catch return HsacoError.InvalidElf;
                    const yoff = std.math.add(usize, base_off, y_stride) catch return HsacoError.InvalidElf;
                    const sym = try readStruct(Elf64Sym, elf, yoff);
                    if (sym.st_shndx == 0 and sym.st_name != 0) return HsacoError.UndefinedExternalSymbol;
                }
                continue;
            }
            if (sh.sh_type != SHT_RELA) continue;
            if (sh.sh_entsize < @sizeOf(Elf64Rela) or sh.sh_offset > elf.len or sh.sh_size > elf.len - sh.sh_offset) return HsacoError.InvalidElf;
            const nrel = sh.sh_size / sh.sh_entsize;
            const base_off = std.math.cast(usize, sh.sh_offset) orelse return HsacoError.InvalidElf;
            const ent_sz = std.math.cast(usize, sh.sh_entsize) orelse return HsacoError.InvalidElf;
            for (0..std.math.cast(usize, nrel) orelse return HsacoError.InvalidElf) |ri| {
                const r_stride = std.math.mul(usize, ri, ent_sz) catch return HsacoError.InvalidElf;
                const roff = std.math.add(usize, base_off, r_stride) catch return HsacoError.InvalidElf;
                const rela = try readStruct(Elf64Rela, elf, roff);
                const rtype: u32 = @truncate(rela.r_info);
                if (rtype != R_AMDGPU_NONE and rtype != R_AMDGPU_RELATIVE64) return HsacoError.UnsupportedRelocation;
                if (rtype == R_AMDGPU_RELATIVE64) {
                    if (!vaRangeInLoadSegment(elf, ehdr, rela.r_offset, 8)) return HsacoError.InvalidElf;
                }
            }
        }
    }

    const aligned_min = min_va & ~@as(u64, 4095);
    const max_plus = std.math.add(u64, max_va, 4095) catch return HsacoError.InvalidElf;
    const aligned_max = max_plus & ~@as(u64, 4095);
    const span = std.math.add(u64, aligned_max - aligned_min, 4096) catch return HsacoError.InvalidElf;
    // Add 4 KiB trailing zero guard for instruction prefetch safety
    return .{
        .min_vaddr = aligned_min,
        .load_span = span,
        .abi_version = ehdr.e_ident[8],
        .e_flags = ehdr.e_flags,
    };
}

/// Copy all PT_LOAD segments into `dst` (which must be >= `img.load_span` bytes, mapped at `load_bias`),
/// zeroing BSS and applying any R_AMDGPU_RELATIVE64 relocations.
pub fn loadSegments(elf: []const u8, img: ParsedImage, dst: []u8, load_bias: u64) !void {
    if (dst.len < img.load_span) return HsacoError.InvalidElf;
    @memset(dst[0..@intCast(img.load_span)], 0);

    const ehdr = try readStruct(Elf64Ehdr, elf, 0);
    for (0..ehdr.e_phnum) |i| {
        const off = @as(usize, @intCast(ehdr.e_phoff)) + i * @as(usize, ehdr.e_phentsize);
        const ph = try readStruct(Elf64Phdr, elf, off);
        if (ph.p_type != PT_LOAD) continue;
        if (ph.p_filesz > ph.p_memsz) return HsacoError.InvalidElf;
        if (ph.p_filesz == 0) continue;
        if (ph.p_vaddr < img.min_vaddr) return HsacoError.InvalidElf;
        const rel_u64 = ph.p_vaddr - img.min_vaddr;
        if (rel_u64 > img.load_span or img.load_span - rel_u64 < ph.p_filesz) return HsacoError.InvalidElf;
        if (ph.p_offset > elf.len or elf.len - ph.p_offset < ph.p_filesz) return HsacoError.InvalidElf;
        const rel: usize = @intCast(rel_u64);
        const foff: usize = @intCast(ph.p_offset);
        const flen: usize = @intCast(ph.p_filesz);
        @memcpy(dst[rel .. rel + flen], elf[foff .. foff + flen]);
    }

    // Apply R_AMDGPU_RELATIVE64 relocations if present
    if (ehdr.e_shoff != 0 and ehdr.e_shnum > 0 and ehdr.e_shentsize >= @sizeOf(Elf64Shdr)) {
        for (0..ehdr.e_shnum) |si| {
            const soff = @as(usize, @intCast(ehdr.e_shoff)) + si * @as(usize, ehdr.e_shentsize);
            const sh = try readStruct(Elf64Shdr, elf, soff);
            if (sh.sh_type != SHT_RELA) continue;
            const nrel = sh.sh_size / sh.sh_entsize;
            for (0..@intCast(nrel)) |ri| {
                const roff = @as(usize, @intCast(sh.sh_offset)) + ri * @as(usize, @intCast(sh.sh_entsize));
                const rela = try readStruct(Elf64Rela, elf, roff);
                const rtype: u32 = @truncate(rela.r_info);
                if (rtype == R_AMDGPU_RELATIVE64) {
                    if (!vaRangeInLoadSegment(elf, ehdr, rela.r_offset, 8)) return HsacoError.InvalidElf;
                    if (rela.r_offset < img.min_vaddr) return HsacoError.InvalidElf;
                    const dst_off_u64 = rela.r_offset - img.min_vaddr;
                    if (dst_off_u64 > img.load_span or img.load_span - dst_off_u64 < 8) return HsacoError.InvalidElf;
                    const dst_off: usize = @intCast(dst_off_u64);
                    const delta_i128: i128 = @as(i128, @intCast(load_bias)) - @as(i128, @intCast(img.min_vaddr)) + @as(i128, rela.r_addend);
                    if (delta_i128 < 0 or delta_i128 > std.math.maxInt(u64)) return HsacoError.InvalidElf;
                    const val: u64 = @intCast(delta_i128);
                    @memcpy(dst[dst_off .. dst_off + 8], std.mem.asBytes(&val));
                }
            }
        }
    }
}

pub fn findKernel(elf: []const u8, img: ParsedImage, loaded_image: []const u8, name: []const u8) !KernelInfo {
    const ehdr = try readStruct(Elf64Ehdr, elf, 0);
    if (ehdr.e_shoff == 0 or ehdr.e_shnum == 0 or ehdr.e_shentsize < @sizeOf(Elf64Shdr)) return HsacoError.InvalidElf;

    var kd_name_buf: [256]u8 = undefined;
    const kd_name = std.fmt.bufPrint(&kd_name_buf, "{s}.kd", .{name}) catch return HsacoError.KernelNotFound;

    const sym_types = [_]u32{ SHT_DYNSYM, SHT_SYMTAB };
    for (sym_types) |want_type| {
        for (0..ehdr.e_shnum) |si| {
            const soff = @as(usize, @intCast(ehdr.e_shoff)) + si * @as(usize, ehdr.e_shentsize);
            const sh = try readStruct(Elf64Shdr, elf, soff);
            if (sh.sh_type != want_type) continue;
            if (sh.sh_link >= ehdr.e_shnum or sh.sh_entsize < @sizeOf(Elf64Sym)) continue;
            const str_soff = @as(usize, @intCast(ehdr.e_shoff)) + @as(usize, sh.sh_link) * @as(usize, ehdr.e_shentsize);
            const str_sh = try readStruct(Elf64Shdr, elf, str_soff);
            if (str_sh.sh_offset > elf.len or str_sh.sh_size > elf.len - str_sh.sh_offset) continue;
            const strtab = elf[@intCast(str_sh.sh_offset) .. @intCast(str_sh.sh_offset + str_sh.sh_size)];

            if (sh.sh_offset > elf.len or sh.sh_size > elf.len - sh.sh_offset) continue;
            const nsym = sh.sh_size / sh.sh_entsize;
            for (0..@intCast(nsym)) |k| {
                const yoff = @as(usize, @intCast(sh.sh_offset)) + k * @as(usize, @intCast(sh.sh_entsize));
                const sym = try readStruct(Elf64Sym, elf, yoff);
                if (sym.st_name >= strtab.len) continue;
                const sname = std.mem.sliceTo(strtab[sym.st_name..], 0);
                if (!std.mem.eql(u8, sname, kd_name)) continue;

                if (sym.st_size != 64) return HsacoError.InvalidKernelDescriptor;
                if (sym.st_value < img.min_vaddr) return HsacoError.InvalidKernelDescriptor;
                const rel = sym.st_value - img.min_vaddr;
                if ((rel & 63) != 0) return HsacoError.InvalidKernelDescriptor;
                if (rel > loaded_image.len or loaded_image.len - rel < 64) return HsacoError.InvalidKernelDescriptor;
                if (!vaRangeInFileBackedLoadSegment(elf, ehdr, sym.st_value, 64)) return HsacoError.InvalidKernelDescriptor;
                var desc: abi.AmdHsaKernelDescriptor = undefined;
                @memcpy(std.mem.asBytes(&desc), loaded_image[@intCast(rel) .. @intCast(rel + 64)]);

                // Validate signed descriptor-relative entry address is 256-byte aligned and falls
                // inside file-backed bytes of an executable PT_LOAD segment (AMDGPU ISA requirement)!
                const kd_va_i: i128 = @intCast(sym.st_value);
                const entry_va_i: i128 = kd_va_i + @as(i128, desc.kernel_code_entry_byte_offset);
                if (entry_va_i < 0 or entry_va_i > std.math.maxInt(u64)) return HsacoError.InvalidKernelEntry;
                const entry_va: u64 = @intCast(entry_va_i);
                if ((entry_va & 255) != 0) return HsacoError.InvalidKernelEntry;
                var entry_ok = false;
                const phoff_u = std.math.cast(usize, ehdr.e_phoff) orelse return HsacoError.InvalidElf;
                for (0..ehdr.e_phnum) |pi| {
                    const ph_stride = std.math.mul(usize, pi, @as(usize, ehdr.e_phentsize)) catch return HsacoError.InvalidElf;
                    const poff = std.math.add(usize, phoff_u, ph_stride) catch return HsacoError.InvalidElf;
                    const ph = try readStruct(Elf64Phdr, elf, poff);
                    if (ph.p_type != PT_LOAD or (ph.p_flags & PF_X) == 0 or ph.p_filesz == 0) continue;
                    if (entry_va >= ph.p_vaddr and (entry_va - ph.p_vaddr) < ph.p_filesz) {
                        entry_ok = true;
                        break;
                    }
                }
                if (!entry_ok) return HsacoError.InvalidKernelEntry;

                if (desc.private_segment_fixed_size != 0) return HsacoError.StackMemoryNotAllowed;
                if (desc.usesDynamicStack()) return HsacoError.DynamicStackNotAllowed;
                if (!desc.isWave32()) return HsacoError.NotWave32;

                return .{
                    .kd_rel_offset = rel,
                    .desc = desc,
                };
            }
        }
    }
    return HsacoError.KernelNotFound;
}
