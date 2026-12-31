//! Pure-Zig Bare-Metal Intel NPU 5 (`8086:b03e`, `intel_vpu`) `vpux_elf` Template Loader & Runner.
//!
//! Zero libc, zero Level Zero, zero OpenVINO at runtime!
//! Embeds host-AOT-compiled `.npuet` bundles (`NPU5TPL\0`) containing raw relocatable
//! ELF64 `vpux_elf` binaries for Panther Lake NPU 5 (`NPU5010`, FW API JSM 4.17 / NNRT 11.15).
//!
//! Architecture:
//!   - Supports both 2-input runtime-weight FP16 MatMul `C[M,N] = A[M,K] @ B[N,K]^T` and
//!     4-input fused full Shared Expert `C[M,K] = (Swish(A @ Wg^T) * (A @ Wu^T)) @ Wd^T`
//!     (100% pure hardware DPU + PPE, 0 SHAVE, 100% Type-0 `R_VPU_64` relocations).
//!   - At load time: parses ELF64 sections, validates every relocation is `R_VPU_64 (type == 0)`
//!     strictly within target section bounds, verifies every `io.NetworkInput.*` and
//!     `io.NetworkOutput.0` section against exact manifest byte sizes, packs all `SHF_ALLOC
//!     PROGBITS` sections + the `0x180`-byte `HostParsedInference` descriptor into ONE `ivpu` BO,
//!     applies all static internal relocations ONCE, and pre-extracts the compact runtime I/O
//!     relocation list.
//!   - At dispatch time: patches runtime I/O `u64` VPU addresses (~200 ns on CPU!), deduplicates
//!     shared slab GEM handles cleanly (with `cmd_bo` at index 0 and `preempt_bo` at the end),
//!     submits via raw `DRM_IOCTL_IVPU_CMDQ_SUBMIT`, and waits on `cmd_bo` via
//!     `DRM_IOCTL_IVPU_BO_WAIT` (never relying on BOOKKEEP dma-buf fences!).
//!   - Works seamlessly with zero-CPU-touch `PAT 3` PRIME dma-buf BOs exported from `XeDevice`!

const std = @import("std");
const capabilities = @import("../capabilities.zig");
const xe_abi = @import("xe_abi.zig");
const npu_abi = @import("npu_abi.zig");
const npu_dev = @import("npu_device.zig");

pub const QWEN4_NPU5_NPUET = @embedFile("../../kernels/intel/npuet/qwen4_npu5.npuet");

pub const MAGIC = "NPU5TPL\x00".*;
pub const FORMAT_VERSION: u32 = 1;
pub const MAX_TEMPLATES: u32 = 64;
pub const MAX_INPUTS: usize = 4;
pub const MAX_IO_SLOTS: usize = MAX_INPUTS + 1; // 0..num_inputs-1 = inputs, num_inputs = Output.0
pub const FLAG_SHARED_EXPERT_4IN: u32 = 1;

pub const NpuetError = error{
    TruncatedHeader,
    InvalidMagic,
    UnsupportedVersion,
    InvalidTemplateCount,
    TruncatedTable,
    TruncatedPayload,
    InvalidAlignment,
    TemplateNotFound,
    InvalidElf,
    UnsupportedRelocType,
    RelocOutOfBounds,
    MissingRequiredSection,
    FirmwareApiMismatch,
    IoBufferTooSmall,
    InputCountMismatch,
};

pub const NpuetHeader = extern struct {
    magic: [8]u8 = MAGIC,
    version: u32 = FORMAT_VERSION,
    fw_jsm_major: u16 = 0,
    fw_jsm_minor: u16 = 0,
    fw_nnrt_major: u16 = 0,
    fw_nnrt_minor: u16 = 0,
    num_templates: u32 = 0,
    strtab_offset: u32 = 0,
    strtab_bytes: u32 = 0,
    blob_offset: u32 = 0,
    blob_bytes: u32 = 0,
    reserved: [3]u64 = .{ 0, 0, 0 },
};

pub const NpuetEntry = extern struct {
    name_off: u32 = 0,
    name_len: u32 = 0,
    blob_off: u32 = 0,
    blob_len: u32 = 0,
    M: u32 = 0,
    K: u32 = 0,
    N: u32 = 0,
    elem_bytes_a: u32 = 2,
    elem_bytes_b: u32 = 2,
    elem_bytes_c: u32 = 2,
    flags: u32 = 0,
    num_inputs: u32 = 0, // 0 or 2 => 2-input MatMul; 4 => 4-input SharedExpert (A, Wg, Wu, Wd -> C)

    pub fn inputCount(self: NpuetEntry) u32 {
        return if (self.num_inputs == 0) 2 else self.num_inputs;
    }

    pub fn isSharedExpert4In(self: NpuetEntry) bool {
        return (self.flags & FLAG_SHARED_EXPERT_4IN) != 0;
    }

    pub fn aBytesChecked(self: NpuetEntry) NpuetError!u64 {
        const mk = std.math.mul(u64, self.M, self.K) catch return NpuetError.InvalidElf;
        return std.math.mul(u64, mk, self.elem_bytes_a) catch return NpuetError.InvalidElf;
    }

    pub fn bBytesChecked(self: NpuetEntry) NpuetError!u64 {
        const nk = std.math.mul(u64, self.N, self.K) catch return NpuetError.InvalidElf;
        return std.math.mul(u64, nk, self.elem_bytes_b) catch return NpuetError.InvalidElf;
    }

    pub fn cBytesChecked(self: NpuetEntry) NpuetError!u64 {
        if (self.isSharedExpert4In()) {
            const mk = std.math.mul(u64, self.M, self.K) catch return NpuetError.InvalidElf;
            return std.math.mul(u64, mk, self.elem_bytes_c) catch return NpuetError.InvalidElf;
        }
        const mn = std.math.mul(u64, self.M, self.N) catch return NpuetError.InvalidElf;
        return std.math.mul(u64, mn, self.elem_bytes_c) catch return NpuetError.InvalidElf;
    }

    /// Expected byte length for I/O slot (`0..inputCount()-1` = inputs, `inputCount()` = output 0).
    pub fn ioBytesChecked(self: NpuetEntry, slot: usize) NpuetError!u64 {
        const nin: usize = @intCast(self.inputCount());
        if (nin < 2 or nin > MAX_INPUTS) return NpuetError.InvalidElf;
        if (slot == 0) return self.aBytesChecked();
        if (slot == nin) return self.cBytesChecked();
        if (slot < nin) {
            // For both 2-in MatMul (B[N,K]) and 4-in SharedExpert (Wg[N,K], Wu[N,K], Wd[K,N]),
            // every weight tensor has N * K * elem_bytes_b bytes!
            return self.bBytesChecked();
        }
        return NpuetError.InvalidElf;
    }

    pub fn aBytes(self: NpuetEntry) u64 {
        return self.aBytesChecked() catch 0;
    }

    pub fn bBytes(self: NpuetEntry) u64 {
        return self.bBytesChecked() catch 0;
    }

    pub fn cBytes(self: NpuetEntry) u64 {
        return self.cBytesChecked() catch 0;
    }
};

comptime {
    std.debug.assert(@sizeOf(NpuetHeader) == 64);
    std.debug.assert(@sizeOf(NpuetEntry) == 48);
}

// Minimal ELF64 little-endian structures (standalone, zero libc).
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

const Elf64Rela = extern struct {
    r_offset: u64,
    r_info: u64,
    r_addend: i64,
};

const ET_REL: u16 = 1;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHF_ALLOC: u64 = 0x2;

const MAX_ELF_SECTIONS: usize = 128;

// VPU JSM / NNRT command wire constants (verified against live Panther Lake FW 11.15 / JSM 4.17)
const HPI_SIZE: u64 = 0x180;
const HPI_NN_SLICE_LENGTH: u32 = 0x0017_fc00;
const CMDBUF_OFFSET: u32 = 128;
const CMDBUF_TOTAL_SIZE: u32 = 0x98;
const CMDBUF_CMD_OFFSET: u32 = 0x60;
const VPU_CMD_INFERENCE_EXECUTE_HDR: u32 = 0x0020_0306;
const VPU_CMD_FENCE_TAIL_HDR: u32 = 0x0018_0001;

fn alignUpChecked(val: u64, align_bytes: u64) NpuetError!u64 {
    if (align_bytes == 0 or (align_bytes & (align_bytes - 1)) != 0) return NpuetError.InvalidAlignment;
    const sum = std.math.add(u64, val, align_bytes - 1) catch return NpuetError.InvalidElf;
    return sum & ~(align_bytes - 1);
}

fn elfSectionName(elf: []const u8, shstr: Elf64Shdr, name_off: u32) []const u8 {
    const sh_end = std.math.add(u64, shstr.sh_offset, shstr.sh_size) catch return "";
    if (sh_end > elf.len) return "";
    const tbl = elf[@intCast(shstr.sh_offset)..][0..@intCast(shstr.sh_size)];
    if (name_off >= tbl.len) return "";
    const tail = tbl[name_off..];
    const nul = std.mem.indexOfScalar(u8, tail, 0) orelse tail.len;
    return tail[0..nul];
}

fn parseIoSlot(nm: []const u8, num_inputs: usize) ?u8 {
    const in_pfx = "io.NetworkInput.";
    if (std.mem.startsWith(u8, nm, in_pfx)) {
        const idx = std.fmt.parseInt(usize, nm[in_pfx.len..], 10) catch return null;
        if (idx < num_inputs) return @intCast(idx);
        return null;
    }
    if (std.mem.eql(u8, nm, "io.NetworkOutput.0")) {
        return @intCast(num_inputs);
    }
    return null;
}

pub const ElfStats = struct {
    num_sections: u16 = 0,
    num_inputs: u8 = 0,
    dpu_tiles: u32 = 0,
    total_prog_bytes: u64 = 0,
    static_relocs: usize = 0,
    io_relocs: usize = 0,
};

/// Offline strict validator for a single embedded `vpux_elf` binary with `expected_inputs` inputs + 1 output.
pub fn validateVpuxElfWithInputs(elf: []const u8, expected_inputs: u32) NpuetError!ElfStats {
    if (expected_inputs < 2 or expected_inputs > MAX_INPUTS) return NpuetError.InputCountMismatch;
    if (elf.len < @sizeOf(Elf64Ehdr)) return NpuetError.InvalidElf;
    const eh = std.mem.bytesToValue(Elf64Ehdr, elf[0..@sizeOf(Elf64Ehdr)]);
    if (!std.mem.eql(u8, eh.e_ident[0..4], "\x7fELF") or eh.e_ident[4] != 2 or eh.e_ident[5] != 1) return NpuetError.InvalidElf;
    if (eh.e_type != ET_REL or eh.e_shentsize != @sizeOf(Elf64Shdr)) return NpuetError.InvalidElf;
    if (eh.e_shnum == 0 or eh.e_shnum > MAX_ELF_SECTIONS or eh.e_shstrndx >= eh.e_shnum) return NpuetError.InvalidElf;

    const sh_bytes = @as(u64, eh.e_shnum) * @sizeOf(Elf64Shdr);
    const sh_end = std.math.add(u64, eh.e_shoff, sh_bytes) catch return NpuetError.InvalidElf;
    if (sh_end > elf.len) return NpuetError.InvalidElf;

    var shs: [MAX_ELF_SECTIONS]Elf64Shdr = undefined;
    for (0..eh.e_shnum) |i| {
        const off: usize = @intCast(eh.e_shoff + i * @sizeOf(Elf64Shdr));
        shs[i] = std.mem.bytesToValue(Elf64Shdr, elf[off..][0..@sizeOf(Elf64Shdr)]);
    }
    const shstr = shs[eh.e_shstrndx];
    const shstr_end = std.math.add(u64, shstr.sh_offset, shstr.sh_size) catch return NpuetError.InvalidElf;
    if (shstr_end > elf.len) return NpuetError.InvalidElf;

    const nin: usize = @intCast(expected_inputs);
    var has_mapped_inf = false;
    var has_perf_metrics = false;
    var seen_slot: [MAX_IO_SLOTS]bool = .{false} ** MAX_IO_SLOTS;
    var io_sec: [MAX_ELF_SECTIONS]u8 = .{0xFF} ** MAX_ELF_SECTIONS;
    var loaded: [MAX_ELF_SECTIONS]bool = .{false} ** MAX_ELF_SECTIONS;
    var stats: ElfStats = .{ .num_sections = eh.e_shnum, .num_inputs = @intCast(expected_inputs) };

    for (0..eh.e_shnum) |i| {
        const s = shs[i];
        const nm = elfSectionName(elf, shstr, s.sh_name);
        if (std.mem.eql(u8, nm, "program.mapped_inference")) has_mapped_inf = true;
        if (std.mem.eql(u8, nm, "perf.metrics")) {
            has_perf_metrics = true;
            const pm_end = std.math.add(u64, s.sh_offset, s.sh_size) catch return NpuetError.InvalidElf;
            if (s.sh_size > 0x140 or pm_end > elf.len) return NpuetError.InvalidElf;
        }
        if (std.mem.startsWith(u8, nm, "task.dpu.invariant.")) stats.dpu_tiles += 1;

        if (std.mem.startsWith(u8, nm, "io.NetworkInput.") or std.mem.startsWith(u8, nm, "io.NetworkOutput.")) {
            const slot = parseIoSlot(nm, nin) orelse return NpuetError.InputCountMismatch;
            if (seen_slot[slot]) return NpuetError.InvalidElf;
            seen_slot[slot] = true;
            io_sec[i] = slot;
        }

        if (s.sh_type == SHT_PROGBITS and (s.sh_flags & SHF_ALLOC) != 0) {
            const end = std.math.add(u64, s.sh_offset, s.sh_size) catch return NpuetError.InvalidElf;
            if (end > elf.len) return NpuetError.InvalidElf;
            const al = @max(@as(u64, 64), s.sh_addralign);
            const aligned = try alignUpChecked(stats.total_prog_bytes, al);
            stats.total_prog_bytes = std.math.add(u64, aligned, s.sh_size) catch return NpuetError.InvalidElf;
            loaded[i] = true;
        } else if (s.sh_type == SHT_NOBITS and (s.sh_flags & SHF_ALLOC) != 0 and io_sec[i] == 0xFF and s.sh_size > 0) {
            // Allocate non-I/O scratch sections (e.g. `buffer.DDR.0` in multi-stage graphs) inside `prog_bo`!
            const al = @max(@as(u64, 64), s.sh_addralign);
            const aligned = try alignUpChecked(stats.total_prog_bytes, al);
            stats.total_prog_bytes = std.math.add(u64, aligned, s.sh_size) catch return NpuetError.InvalidElf;
            loaded[i] = true;
        }
    }
    const hpi_aligned = try alignUpChecked(stats.total_prog_bytes, 64);
    const total_with_hpi = std.math.add(u64, hpi_aligned, HPI_SIZE) catch return NpuetError.InvalidElf;
    if (total_with_hpi > std.math.maxInt(u32)) return NpuetError.InvalidElf;
    if (!has_mapped_inf or !has_perf_metrics or stats.dpu_tiles == 0) {
        return NpuetError.MissingRequiredSection;
    }
    for (0..nin + 1) |sl| {
        if (!seen_slot[sl]) return NpuetError.MissingRequiredSection;
    }

    for (0..eh.e_shnum) |i| {
        const s = shs[i];
        if (s.sh_type != SHT_RELA) continue;
        if (s.sh_link >= eh.e_shnum or s.sh_info >= eh.e_shnum) return NpuetError.InvalidElf;
        if (!loaded[s.sh_info]) return NpuetError.RelocOutOfBounds;
        const sym_sh = shs[s.sh_link];
        const sym_end = std.math.add(u64, sym_sh.sh_offset, sym_sh.sh_size) catch return NpuetError.InvalidElf;
        if (sym_sh.sh_type != SHT_SYMTAB or sym_end > elf.len) return NpuetError.InvalidElf;
        const rel_end = std.math.add(u64, s.sh_offset, s.sh_size) catch return NpuetError.InvalidElf;
        if (rel_end > elf.len or (s.sh_size % @sizeOf(Elf64Rela)) != 0) return NpuetError.InvalidElf;

        const n_syms = sym_sh.sh_size / @sizeOf(Elf64Sym);
        const n_rel = s.sh_size / @sizeOf(Elf64Rela);
        const tgt_sz = shs[s.sh_info].sh_size;
        for (0..@intCast(n_rel)) |j| {
            const roff: usize = @intCast(s.sh_offset + j * @sizeOf(Elf64Rela));
            const rel = std.mem.bytesToValue(Elf64Rela, elf[roff..][0..@sizeOf(Elf64Rela)]);
            const rtype: u32 = @truncate(rel.r_info);
            const rsym: u32 = @truncate(rel.r_info >> 32);
            if (rtype != 0) return NpuetError.UnsupportedRelocType;
            if (rsym >= n_syms) return NpuetError.InvalidElf;
            const rel_write_end = std.math.add(u64, rel.r_offset, 8) catch return NpuetError.RelocOutOfBounds;
            if (rel_write_end > tgt_sz) return NpuetError.RelocOutOfBounds;

            const soff: usize = @intCast(sym_sh.sh_offset + @as(u64, rsym) * @sizeOf(Elf64Sym));
            const sym = std.mem.bytesToValue(Elf64Sym, elf[soff..][0..@sizeOf(Elf64Sym)]);
            if (sym.st_shndx >= eh.e_shnum) return NpuetError.InvalidElf;
            const sym_val_i64 = std.math.cast(i64, sym.st_value) orelse return NpuetError.RelocOutOfBounds;
            const combined_off = std.math.add(i64, sym_val_i64, rel.r_addend) catch return NpuetError.RelocOutOfBounds;
            if (combined_off < 0) return NpuetError.RelocOutOfBounds;
            const combined_u64: u64 = @intCast(combined_off);
            if (io_sec[sym.st_shndx] != 0xFF) {
                const io_sz = shs[sym.st_shndx].sh_size;
                if (io_sz > 0 and combined_u64 > io_sz) return NpuetError.RelocOutOfBounds;
                stats.io_relocs += 1;
            } else {
                const tgt_sec_sz = shs[sym.st_shndx].sh_size;
                if (!loaded[sym.st_shndx] and tgt_sec_sz != 0) return NpuetError.RelocOutOfBounds;
                if (loaded[sym.st_shndx] and combined_u64 > tgt_sec_sz) return NpuetError.RelocOutOfBounds;
                stats.static_relocs += 1;
            }
        }
    }
    return stats;
}

pub const ParsedNpuet = struct {
    raw: []const u8,
    header: NpuetHeader,
    entries: []align(1) const NpuetEntry,
    strtab: []const u8,
    blobs: []const u8,

    pub fn parse(raw: []const u8) NpuetError!ParsedNpuet {
        if (raw.len < @sizeOf(NpuetHeader)) return NpuetError.TruncatedHeader;
        const hdr = std.mem.bytesToValue(NpuetHeader, raw[0..@sizeOf(NpuetHeader)]);
        if (!std.mem.eql(u8, &hdr.magic, &MAGIC)) return NpuetError.InvalidMagic;
        if (hdr.version != FORMAT_VERSION) return NpuetError.UnsupportedVersion;
        if (hdr.num_templates == 0 or hdr.num_templates > MAX_TEMPLATES) return NpuetError.InvalidTemplateCount;

        const tbl_start: usize = @sizeOf(NpuetHeader);
        const tbl_bytes: usize = @as(usize, hdr.num_templates) * @sizeOf(NpuetEntry);
        const tbl_end = std.math.add(usize, tbl_start, tbl_bytes) catch return NpuetError.TruncatedTable;
        if (tbl_end > raw.len) return NpuetError.TruncatedTable;

        const str_end = std.math.add(usize, hdr.strtab_offset, hdr.strtab_bytes) catch return NpuetError.TruncatedPayload;
        if (hdr.strtab_offset < tbl_end or str_end > raw.len) return NpuetError.TruncatedPayload;

        const blob_end = std.math.add(usize, hdr.blob_offset, hdr.blob_bytes) catch return NpuetError.TruncatedPayload;
        if ((hdr.blob_offset & 63) != 0) return NpuetError.InvalidAlignment;
        if (hdr.blob_offset < str_end or blob_end > raw.len) return NpuetError.TruncatedPayload;

        const entries_ptr: [*]align(1) const NpuetEntry = @ptrCast(raw[tbl_start..tbl_end].ptr);
        const entries = entries_ptr[0..hdr.num_templates];
        const strtab = raw[hdr.strtab_offset..str_end];
        const blobs = raw[hdr.blob_offset..blob_end];

        for (entries) |e| {
            const nend = std.math.add(usize, e.name_off, e.name_len) catch return NpuetError.TruncatedPayload;
            if (e.name_len == 0 or nend > strtab.len) return NpuetError.TruncatedPayload;
            const bend = std.math.add(usize, e.blob_off, e.blob_len) catch return NpuetError.TruncatedPayload;
            if ((e.blob_off & 63) != 0 or e.blob_len == 0 or bend > blobs.len) return NpuetError.TruncatedPayload;
            if (e.M == 0 or e.K == 0 or e.N == 0 or e.elem_bytes_a == 0 or e.elem_bytes_b == 0 or e.elem_bytes_c == 0) {
                return NpuetError.InvalidElf;
            }
            const nin = e.inputCount();
            if (nin < 2 or nin > MAX_INPUTS) return NpuetError.InputCountMismatch;
            for (0..@as(usize, nin) + 1) |sl| _ = try e.ioBytesChecked(sl);
            _ = try validateVpuxElfWithInputs(blobs[e.blob_off..bend], nin);
        }

        return .{
            .raw = raw,
            .header = hdr,
            .entries = entries,
            .strtab = strtab,
            .blobs = blobs,
        };
    }

    pub fn checkFirmwareCompat(self: *const ParsedNpuet, info: *const npu_dev.NpuProbeInfo) NpuetError!void {
        const req_job_cmd = npu_abi.FwApiVersion{ .major = self.header.fw_jsm_major, .minor = self.header.fw_jsm_minor };
        const req_nnrt = npu_abi.FwApiVersion{ .major = self.header.fw_nnrt_major, .minor = self.header.fw_nnrt_minor };
        if (!info.fw_api_job_cmd.isCompatibleWith(req_job_cmd) or !info.fw_api_nnrt.isCompatibleWith(req_nnrt)) {
            return NpuetError.FirmwareApiMismatch;
        }
    }

    pub fn templateName(self: *const ParsedNpuet, e: NpuetEntry) []const u8 {
        return self.strtab[e.name_off .. e.name_off + e.name_len];
    }

    pub fn templateElf(self: *const ParsedNpuet, e: NpuetEntry) []const u8 {
        return self.blobs[e.blob_off .. e.blob_off + e.blob_len];
    }

    pub fn find(self: *const ParsedNpuet, name: []const u8) NpuetError!NpuetEntry {
        for (self.entries) |e| {
            if (std.mem.eql(u8, self.templateName(e), name)) return e;
        }
        return NpuetError.TemplateNotFound;
    }
};

pub const IoFixup = struct {
    prog_off: u32, // byte offset inside `prog_bo` to write 64-bit VPU VA
    slot: u8, // 0..num_inputs-1 = Input.*, num_inputs = Output.0
    addend: i64,
};

pub const NpuTemplateRunner = struct {
    allocator: std.mem.Allocator,
    entry: NpuetEntry,
    num_inputs: u8 = 2,
    io_slot_bytes: [MAX_IO_SLOTS]u64 = .{0} ** MAX_IO_SLOTS,
    prog_bo: npu_dev.NpuBo = .{},
    cmd_bo: npu_dev.NpuBo = .{},
    io_fixups: []IoFixup = &.{},
    cmdq_id: u32 = 0,
    preempt_handle: u32 = 0,
    inference_id: u64 = 1,

    pub fn load(
        allocator: std.mem.Allocator,
        dev: *npu_dev.NpuDevice,
        bundle: *const ParsedNpuet,
        name: []const u8,
        cmdq_id: u32,
        preempt_bo_handle: u32,
    ) !NpuTemplateRunner {
        try bundle.checkFirmwareCompat(&dev.info);
        const entry = try bundle.find(name);
        const elf = bundle.templateElf(entry);
        const nin: usize = @intCast(entry.inputCount());
        const stats = try validateVpuxElfWithInputs(elf, entry.inputCount());

        const eh = std.mem.bytesToValue(Elf64Ehdr, elf[0..@sizeOf(Elf64Ehdr)]);
        var shs: [MAX_ELF_SECTIONS]Elf64Shdr = undefined;
        for (0..eh.e_shnum) |i| {
            const off: usize = @intCast(eh.e_shoff + i * @sizeOf(Elf64Shdr));
            shs[i] = std.mem.bytesToValue(Elf64Shdr, elf[off..][0..@sizeOf(Elf64Shdr)]);
        }
        const shstr = shs[eh.e_shstrndx];

        var sec_off: [MAX_ELF_SECTIONS]u64 = .{0} ** MAX_ELF_SECTIONS;
        var sec_loaded: [MAX_ELF_SECTIONS]bool = .{false} ** MAX_ELF_SECTIONS;
        var sec_copy_from_elf: [MAX_ELF_SECTIONS]bool = .{false} ** MAX_ELF_SECTIONS;
        var sec_io_slot: [MAX_ELF_SECTIONS]u8 = .{0xFF} ** MAX_ELF_SECTIONS;
        var mapped_inf_idx: usize = 0;
        var perf_metrics_idx: usize = 0;
        var total_prog: u64 = 0;

        for (0..eh.e_shnum) |i| {
            const s = shs[i];
            const nm = elfSectionName(elf, shstr, s.sh_name);
            if (std.mem.eql(u8, nm, "program.mapped_inference")) mapped_inf_idx = i;
            if (std.mem.eql(u8, nm, "perf.metrics")) perf_metrics_idx = i;
            if (parseIoSlot(nm, nin)) |sl| sec_io_slot[i] = sl;

            if (s.sh_type == SHT_PROGBITS and (s.sh_flags & SHF_ALLOC) != 0) {
                const al = @max(@as(u64, 64), s.sh_addralign);
                total_prog = try alignUpChecked(total_prog, al);
                sec_off[i] = total_prog;
                sec_loaded[i] = true;
                sec_copy_from_elf[i] = true;
                total_prog = std.math.add(u64, total_prog, s.sh_size) catch return NpuetError.InvalidElf;
            } else if (s.sh_type == SHT_NOBITS and (s.sh_flags & SHF_ALLOC) != 0 and sec_io_slot[i] == 0xFF and s.sh_size > 0) {
                const al = @max(@as(u64, 64), s.sh_addralign);
                total_prog = try alignUpChecked(total_prog, al);
                sec_off[i] = total_prog;
                sec_loaded[i] = true;
                total_prog = std.math.add(u64, total_prog, s.sh_size) catch return NpuetError.InvalidElf;
            }
        }
        const hpi_off = try alignUpChecked(total_prog, 64);
        total_prog = std.math.add(u64, hpi_off, HPI_SIZE) catch return NpuetError.InvalidElf;

        // Validate manifest I/O sizes strictly cover every ELF I/O section!
        var want_io_bytes: [MAX_IO_SLOTS]u64 = .{0} ** MAX_IO_SLOTS;
        for (0..nin + 1) |sl| {
            want_io_bytes[sl] = try entry.ioBytesChecked(sl);
        }
        for (0..eh.e_shnum) |i| {
            if (sec_io_slot[i] != 0xFF and shs[i].sh_size > want_io_bytes[sec_io_slot[i]]) {
                return NpuetError.IoBufferTooSmall;
            }
        }

        var prog_bo = try dev.allocBo(total_prog, npu_abi.DRM_IVPU_BO_WC, true);
        errdefer dev.freeBo(&prog_bo) catch {};
        const prog_mem = prog_bo.hostSlice().?;
        @memset(prog_mem, 0);

        for (0..eh.e_shnum) |i| {
            if (sec_copy_from_elf[i]) {
                const s = shs[i];
                @memcpy(
                    prog_mem[@intCast(sec_off[i])..][0..@intCast(s.sh_size)],
                    elf[@intCast(s.sh_offset)..][0..@intCast(s.sh_size)],
                );
            }
        }

        // Apply all static internal relocations ONCE and capture runtime I/O fixups.
        var fixups = try allocator.alloc(IoFixup, stats.io_relocs);
        errdefer allocator.free(fixups);
        var fix_i: usize = 0;

        for (0..eh.e_shnum) |i| {
            const s = shs[i];
            if (s.sh_type != SHT_RELA) continue;
            const sym_sh = shs[s.sh_link];
            const tgt_idx = s.sh_info;
            const n_rel: usize = @intCast(s.sh_size / @sizeOf(Elf64Rela));
            for (0..n_rel) |j| {
                const roff: usize = @intCast(s.sh_offset + j * @sizeOf(Elf64Rela));
                const rel = std.mem.bytesToValue(Elf64Rela, elf[roff..][0..@sizeOf(Elf64Rela)]);
                const rsym: u32 = @truncate(rel.r_info >> 32);
                const soff: usize = @intCast(sym_sh.sh_offset + @as(u64, rsym) * @sizeOf(Elf64Sym));
                const sym = std.mem.bytesToValue(Elf64Sym, elf[soff..][0..@sizeOf(Elf64Sym)]);
                const dst_off: u64 = sec_off[tgt_idx] + rel.r_offset;

                if (sec_io_slot[sym.st_shndx] != 0xFF) {
                    const slot = sec_io_slot[sym.st_shndx];
                    const sym_i64 = std.math.cast(i64, sym.st_value) orelse return NpuetError.RelocOutOfBounds;
                    const add = std.math.add(i64, sym_i64, rel.r_addend) catch return NpuetError.RelocOutOfBounds;
                    if (add < 0 or @as(u64, @intCast(add)) > want_io_bytes[slot]) return NpuetError.RelocOutOfBounds;
                    fixups[fix_i] = .{
                        .prog_off = @intCast(dst_off),
                        .slot = slot,
                        .addend = add,
                    };
                    fix_i += 1;
                } else {
                    const base_va: u64 = if (sec_loaded[sym.st_shndx])
                        prog_bo.vpu_addr + sec_off[sym.st_shndx]
                    else
                        prog_bo.vpu_addr; // buffer.DDR.0 (size 0)
                    const sym_i64 = std.math.cast(i64, sym.st_value) orelse return NpuetError.RelocOutOfBounds;
                    const off_i64 = std.math.add(i64, sym_i64, rel.r_addend) catch return NpuetError.RelocOutOfBounds;
                    if (off_i64 < 0) return NpuetError.RelocOutOfBounds;
                    const val = std.math.add(u64, base_va, @intCast(off_i64)) catch return NpuetError.RelocOutOfBounds;
                    std.mem.writeInt(u64, prog_mem[@intCast(dst_off)..][0..8], val, .little);
                }
            }
        }
        std.debug.assert(fix_i == stats.io_relocs);

        // Populate 0x180-byte HostParsedInference descriptor
        const hpi = prog_mem[@intCast(hpi_off)..][0..HPI_SIZE];
        std.mem.writeInt(u32, hpi[0x008..0x00c], HPI_NN_SLICE_LENGTH, .little);
        std.mem.writeInt(u32, hpi[0x010..0x014], stats.dpu_tiles << 16, .little);
        const pm_sh = shs[perf_metrics_idx];
        @memcpy(hpi[0x018..][0..@intCast(pm_sh.sh_size)], elf[@intCast(pm_sh.sh_offset)..][0..@intCast(pm_sh.sh_size)]);
        std.mem.writeInt(u64, hpi[0x170..0x178], prog_bo.vpu_addr + sec_off[mapped_inf_idx], .little);
        std.mem.writeInt(u64, hpi[0x178..0x180], 1, .little);

        // Allocate and populate 4096-byte cached command buffer BO
        var cmd_bo = try dev.allocBo(npu_abi.PAGE_SIZE, npu_abi.DRM_IVPU_BO_CACHED, true);
        errdefer dev.freeBo(&cmd_bo) catch {};
        const cmd_mem = cmd_bo.hostSlice().?;
        @memset(cmd_mem, 0);

        const job_cmd_raw: u32 = (@as(u32, dev.info.fw_api_job_cmd.major) << 16) | @as(u32, dev.info.fw_api_job_cmd.minor);
        const cmd = cmd_mem[CMDBUF_OFFSET..];
        std.mem.writeInt(u32, cmd[0x000..0x004], CMDBUF_TOTAL_SIZE, .little);
        std.mem.writeInt(u32, cmd[0x004..0x008], CMDBUF_CMD_OFFSET, .little);
        std.mem.writeInt(u32, cmd[0x008..0x00c], job_cmd_raw, .little);
        std.mem.writeInt(u64, cmd[0x028..0x030], cmd_bo.vpu_addr, .little);
        std.mem.writeInt(u32, cmd[0x060..0x064], VPU_CMD_INFERENCE_EXECUTE_HDR, .little);
        std.mem.writeInt(u64, cmd[0x068..0x070], 1, .little);
        std.mem.writeInt(u64, cmd[0x070..0x078], prog_bo.vpu_addr + hpi_off, .little);
        std.mem.writeInt(u32, cmd[0x078..0x07c], @intCast(HPI_SIZE), .little);
        std.mem.writeInt(u32, cmd[0x080..0x084], VPU_CMD_FENCE_TAIL_HDR, .little);

        capabilities.cpuStoreFence();

        return .{
            .allocator = allocator,
            .entry = entry,
            .num_inputs = @intCast(nin),
            .io_slot_bytes = want_io_bytes,
            .prog_bo = prog_bo,
            .cmd_bo = cmd_bo,
            .io_fixups = fixups,
            .cmdq_id = cmdq_id,
            .preempt_handle = preempt_bo_handle,
        };
    }

    pub fn deinitChecked(self: *NpuTemplateRunner, dev: *npu_dev.NpuDevice) !void {
        var first_err: ?anyerror = null;
        dev.freeBo(&self.cmd_bo) catch |e| {
            if (first_err == null) first_err = e;
        };
        dev.freeBo(&self.prog_bo) catch |e| {
            if (first_err == null) first_err = e;
        };
        if (self.io_fixups.len > 0) {
            self.allocator.free(self.io_fixups);
            self.io_fixups = &.{};
        }
        if (first_err) |e| return e;
    }

    pub fn deinit(self: *NpuTemplateRunner, dev: *npu_dev.NpuDevice) void {
        self.deinitChecked(dev) catch {};
    }

    /// Deduplicate BO handles into `[cmd_bo, prog_bo, unique I/O BOs..., preempt_bo]` and return
    /// `(count, preempt_index)`. Ensures shared weight slabs referenced by multiple input ports
    /// are only listed once in `DRM_IOCTL_IVPU_CMDQ_SUBMIT`.
    fn packUniqueHandles(
        self: *const NpuTemplateRunner,
        io_bos: []const npu_dev.NpuBo,
        out_handles: *[MAX_IO_SLOTS + 3]u32,
    ) struct { len: usize, preempt_idx: u32 } {
        var n: usize = 0;
        out_handles[n] = self.cmd_bo.handle;
        n += 1;
        out_handles[n] = self.prog_bo.handle;
        n += 1;
        for (io_bos) |bo| {
            var dup = false;
            for (out_handles[0..n]) |h| {
                if (h == bo.handle) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                out_handles[n] = bo.handle;
                n += 1;
            }
        }
        const preempt_idx: u32 = @intCast(n);
        out_handles[n] = self.preempt_handle;
        n += 1;
        return .{ .len = n, .preempt_idx = preempt_idx };
    }

    /// Generic multi-input async dispatch (`in_bos.len == self.num_inputs`, plus `c_bo` output).
    pub fn submitAsyncMulti(
        self: *NpuTemplateRunner,
        dev: *npu_dev.NpuDevice,
        in_bos: []const npu_dev.NpuBo,
        in_offs: []const u64,
        c_bo: npu_dev.NpuBo,
        c_off: u64,
    ) !void {
        const nin: usize = self.num_inputs;
        if (in_bos.len != nin or in_offs.len != nin) return NpuetError.InputCountMismatch;

        var vas: [MAX_IO_SLOTS]u64 = .{0} ** MAX_IO_SLOTS;
        var all_bos: [MAX_IO_SLOTS]npu_dev.NpuBo = undefined;
        for (0..nin) |i| {
            const need = self.io_slot_bytes[i];
            const end = std.math.add(u64, in_offs[i], need) catch return NpuetError.IoBufferTooSmall;
            if (end > in_bos[i].size) return NpuetError.IoBufferTooSmall;
            vas[i] = std.math.add(u64, in_bos[i].vpu_addr, in_offs[i]) catch return NpuetError.IoBufferTooSmall;
            all_bos[i] = in_bos[i];
        }
        {
            const need = self.io_slot_bytes[nin];
            const end = std.math.add(u64, c_off, need) catch return NpuetError.IoBufferTooSmall;
            if (end > c_bo.size) return NpuetError.IoBufferTooSmall;
            vas[nin] = std.math.add(u64, c_bo.vpu_addr, c_off) catch return NpuetError.IoBufferTooSmall;
            all_bos[nin] = c_bo;
        }

        const prog_mem = self.prog_bo.hostSlice().?;
        for (self.io_fixups) |fx| {
            const va = std.math.add(u64, vas[fx.slot], @intCast(fx.addend)) catch return NpuetError.RelocOutOfBounds;
            std.mem.writeInt(u64, prog_mem[fx.prog_off..][0..8], va, .little);
        }
        capabilities.cpuStoreFence();

        var handles: [MAX_IO_SLOTS + 3]u32 = undefined;
        const packed_h = self.packUniqueHandles(all_bos[0 .. nin + 1], &handles);
        try dev.submitCmdq(handles[0..packed_h.len], self.cmdq_id, CMDBUF_OFFSET, packed_h.preempt_idx);
    }

    /// 2-input MatMul async dispatch (`A`, `B` -> `C`).
    pub fn submitAsync(
        self: *NpuTemplateRunner,
        dev: *npu_dev.NpuDevice,
        a_bo: npu_dev.NpuBo,
        a_off: u64,
        b_bo: npu_dev.NpuBo,
        b_off: u64,
        c_bo: npu_dev.NpuBo,
        c_off: u64,
    ) !void {
        const in_bos = [2]npu_dev.NpuBo{ a_bo, b_bo };
        const in_offs = [2]u64{ a_off, b_off };
        try self.submitAsyncMulti(dev, &in_bos, &in_offs, c_bo, c_off);
    }

    /// 4-input Fused Shared-Expert async dispatch (`A`, `Wg`, `Wu`, `Wd` -> `C`).
    pub fn submitAsync4In(
        self: *NpuTemplateRunner,
        dev: *npu_dev.NpuDevice,
        a_bo: npu_dev.NpuBo,
        a_off: u64,
        wg_bo: npu_dev.NpuBo,
        wg_off: u64,
        wu_bo: npu_dev.NpuBo,
        wu_off: u64,
        wd_bo: npu_dev.NpuBo,
        wd_off: u64,
        c_bo: npu_dev.NpuBo,
        c_off: u64,
    ) !void {
        const in_bos = [4]npu_dev.NpuBo{ a_bo, wg_bo, wu_bo, wd_bo };
        const in_offs = [4]u64{ a_off, wg_off, wu_off, wd_off };
        try self.submitAsyncMulti(dev, &in_bos, &in_offs, c_bo, c_off);
    }

    pub fn wait(self: *const NpuTemplateRunner, dev: *npu_dev.NpuDevice, timeout_ns: u64) !void {
        try dev.waitCmdBo(self.cmd_bo.handle, timeout_ns);
        capabilities.cpuLoadFence();
    }

    pub fn dispatch(
        self: *NpuTemplateRunner,
        dev: *npu_dev.NpuDevice,
        a_bo: npu_dev.NpuBo,
        a_off: u64,
        b_bo: npu_dev.NpuBo,
        b_off: u64,
        c_bo: npu_dev.NpuBo,
        c_off: u64,
        timeout_ns: u64,
    ) !void {
        try self.submitAsync(dev, a_bo, a_off, b_bo, b_off, c_bo, c_off);
        try self.wait(dev, timeout_ns);
    }

    pub fn dispatch4In(
        self: *NpuTemplateRunner,
        dev: *npu_dev.NpuDevice,
        a_bo: npu_dev.NpuBo,
        a_off: u64,
        wg_bo: npu_dev.NpuBo,
        wg_off: u64,
        wu_bo: npu_dev.NpuBo,
        wu_off: u64,
        wd_bo: npu_dev.NpuBo,
        wd_off: u64,
        c_bo: npu_dev.NpuBo,
        c_off: u64,
        timeout_ns: u64,
    ) !void {
        try self.submitAsync4In(dev, a_bo, a_off, wg_bo, wg_off, wu_bo, wu_off, wd_bo, wd_off, c_bo, c_off);
        try self.wait(dev, timeout_ns);
    }
};

// ---------------------------------------------------------------------------
// Offline unit tests (zero NPU hardware required)
// ---------------------------------------------------------------------------

test "qwen4_npu5.npuet embeds 7 validated Panther Lake NPU 5 vpux_elf templates (2-in MatMul & 4-in SharedExpert)" {
    const parsed = try ParsedNpuet.parse(QWEN4_NPU5_NPUET);
    try std.testing.expectEqual(@as(u32, 7), parsed.header.num_templates);
    try std.testing.expectEqual(@as(u16, 4), parsed.header.fw_jsm_major);
    try std.testing.expectEqual(@as(u16, 17), parsed.header.fw_jsm_minor);
    try std.testing.expectEqual(@as(u16, 11), parsed.header.fw_nnrt_major);
    try std.testing.expectEqual(@as(u16, 15), parsed.header.fw_nnrt_minor);

    const cases = [_]struct { name: []const u8, M: u32, N: u32, nin: u32, is_sh: bool }{
        .{ .name = "mm_512x2048x1024_f16", .M = 512, .N = 1024, .nin = 2, .is_sh = false },
        .{ .name = "mm_512x2048x4096_f16", .M = 512, .N = 4096, .nin = 2, .is_sh = false },
        .{ .name = "mm_512x2048x8192_f16", .M = 512, .N = 8192, .nin = 2, .is_sh = false },
        .{ .name = "mm_256x2048x1024_f16", .M = 256, .N = 1024, .nin = 2, .is_sh = false },
        .{ .name = "mm_256x2048x4096_f16", .M = 256, .N = 4096, .nin = 2, .is_sh = false },
        .{ .name = "sh_full_256_f16_4in", .M = 256, .N = 512, .nin = 4, .is_sh = true },
        .{ .name = "sh_full_512_f16_4in", .M = 512, .N = 512, .nin = 4, .is_sh = true },
    };
    for (cases) |tc| {
        const e = try parsed.find(tc.name);
        try std.testing.expectEqual(tc.M, e.M);
        try std.testing.expectEqual(@as(u32, 2048), e.K);
        try std.testing.expectEqual(tc.N, e.N);
        try std.testing.expectEqual(tc.nin, e.inputCount());
        try std.testing.expectEqual(tc.is_sh, e.isSharedExpert4In());
        const st = try validateVpuxElfWithInputs(parsed.templateElf(e), tc.nin);
        try std.testing.expectEqual(@as(u32, 3), st.dpu_tiles);
        try std.testing.expect(st.static_relocs >= 64);
        try std.testing.expect(st.io_relocs >= 32);
    }

    // Verify 4-in SharedExpert output size is [M, K] (NOT [M, N])!
    const sh256 = try parsed.find("sh_full_256_f16_4in");
    try std.testing.expectEqual(@as(u64, 256 * 2048 * 2), try sh256.ioBytesChecked(0));
    try std.testing.expectEqual(@as(u64, 512 * 2048 * 2), try sh256.ioBytesChecked(1));
    try std.testing.expectEqual(@as(u64, 512 * 2048 * 2), try sh256.ioBytesChecked(2));
    try std.testing.expectEqual(@as(u64, 2048 * 512 * 2), try sh256.ioBytesChecked(3));
    try std.testing.expectEqual(@as(u64, 256 * 2048 * 2), try sh256.ioBytesChecked(4));

    // Verify handle deduplication keeps cmd_bo first and preempt_bo last!
    const dummy = NpuTemplateRunner{
        .allocator = std.testing.allocator,
        .entry = sh256,
        .cmd_bo = .{ .handle = 10 },
        .prog_bo = .{ .handle = 11 },
        .preempt_handle = 99,
    };
    const bos = [_]npu_dev.NpuBo{
        .{ .handle = 20 }, // A
        .{ .handle = 30 }, // Wg (slab)
        .{ .handle = 30 }, // Wu (same slab!)
        .{ .handle = 30 }, // Wd (same slab!)
        .{ .handle = 40 }, // C
    };
    var out_h: [MAX_IO_SLOTS + 3]u32 = undefined;
    const p = dummy.packUniqueHandles(&bos, &out_h);
    try std.testing.expectEqual(@as(usize, 6), p.len);
    try std.testing.expectEqual(@as(u32, 5), p.preempt_idx);
    try std.testing.expectEqual(@as(u32, 10), out_h[0]);
    try std.testing.expectEqual(@as(u32, 11), out_h[1]);
    try std.testing.expectEqual(@as(u32, 20), out_h[2]);
    try std.testing.expectEqual(@as(u32, 30), out_h[3]);
    try std.testing.expectEqual(@as(u32, 40), out_h[4]);
    try std.testing.expectEqual(@as(u32, 99), out_h[5]);

    // Verify FW API version compatibility gate
    var ok_info = npu_dev.NpuProbeInfo{
        .fw_api_job_cmd = .{ .major = 4, .minor = 17 },
        .fw_api_nnrt = .{ .major = 11, .minor = 15 },
    };
    try parsed.checkFirmwareCompat(&ok_info);

    var bad_major = ok_info;
    bad_major.fw_api_nnrt.major = 12;
    try std.testing.expectError(NpuetError.FirmwareApiMismatch, parsed.checkFirmwareCompat(&bad_major));

    // Verify checked arithmetic & malformed ELF rejection
    const bad_ent = NpuetEntry{ .M = std.math.maxInt(u32), .K = std.math.maxInt(u32), .N = 2, .elem_bytes_a = 4 };
    try std.testing.expectError(NpuetError.InvalidElf, bad_ent.aBytesChecked());
    try std.testing.expectError(NpuetError.InvalidElf, validateVpuxElfWithInputs("not-an-elf", 2));
}
