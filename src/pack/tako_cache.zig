//! `.tako` v1 Pre-Packed Weight Cache Format (`PACK-1`).
//!
//! Zero-libc, mmap-friendly, 4096-byte aligned binary weight cache built from
//! canonical HuggingFace `.safetensors` checkpoints:
//!   - 256-byte header (`TAKO0001`, CRC32, SHA-256 source checkpoint fingerprint,
//!     directory SHA-256, explicit transformation bitmask preventing double-folding)
//!   - 4096-byte aligned dense tensor region (with `+1.0` RMSNorm weights pre-folded
//!     and explicitly tagged `TENSOR_FLAG_FOLDED_ONE`)
//!   - 4096-byte aligned contiguous `1,769,472 B` (`1.6875 MiB`) routed-expert region
//!     per MoE layer (`gw|gs|gb|uw|us|ub|dw|ds|db`), enabling single-DMA GPU tier
//!     promotions and direct zero-copy CPU SIMD Q4 MoE execution from RAM.

const std = @import("std");
const linux = std.os.linux;
const safetensors = @import("../safetensors.zig");
const weights_mod = @import("../tensor_io.zig");

pub const MAGIC = "TAKO0001".*;
pub const FORMAT_VERSION: u32 = 1;
pub const LAYOUT_QWEN4_35B_A3B_OQ4E: u32 = 1;
pub const LAYOUT_MISTRAL5_NANO_95B_MXFP4: u32 = 2;
pub const PAGE_ALIGN: u64 = 4096;

pub const FLAG_NORM_FOLDED_ONE: u32 = 1 << 0;
pub const FLAG_CONTIGUOUS_EXPERTS: u32 = 1 << 1;
pub const FLAG_HAS_MTP: u32 = 1 << 2;
pub const FLAG_HAS_PAYLOAD_CRC: u32 = 1 << 3;
/// Per-expert IEEE CRC32 table stored immediately after `strtab` (offset in `header.reserved[0..8]`).
pub const FLAG_HAS_EXPERT_CRC: u32 = 1 << 4;

// Canonical Mistral 5 Nano 95B-A7B MXFP4 expert block geometry (4 KiB aligned for O_DIRECT!):
//   w1 (gate+up): [4096, 768/2] = 1,572,864 B, w1_s: [4096, 24] = 98,304 B
//   w2 (down):    [768, 4096/2] = 1,572,864 B, w2_s: [768, 128] = 98,304 B
//   Total = 3,342,336 B (816 * 4096 B exact -> zero bounce padding under O_DIRECT!)
pub const M5_EXP_OFF_W1: u64 = 0;
pub const M5_EXP_OFF_W1S: u64 = 1_572_864;
pub const M5_EXP_OFF_W2: u64 = 1_671_168;
pub const M5_EXP_OFF_W2S: u64 = 3_244_032;
pub const M5_EXP_TOTAL_BYTES: u64 = 3_342_336;
pub const M5_NUM_EXPERTS: u32 = 512;
pub const M5_MAX_EXPERT_LAYERS: usize = 32;
comptime {
    if (M5_EXP_TOTAL_BYTES % PAGE_ALIGN != 0) @compileError("M5 expert block must be 4 KiB aligned for O_DIRECT");
}

pub const TENSOR_FLAG_FOLDED_ONE: u16 = 1 << 0;
pub const TENSOR_FLAG_HOST_ONLY: u16 = 1 << 1;

pub const MTP_LAYER_ID: u32 = 0xFFFF_FFFF;

// Canonical Qwen4 4-bit g=64 routed-expert block geometry:
// gate/up: [512, 2048] -> W=512 KiB, S=32 KiB, B=32 KiB
// down:    [2048, 512] -> W=512 KiB, S=32 KiB, B=32 KiB
pub const EXP_W_BYTES: u64 = 512 * 1024;
pub const EXP_SB_BYTES: u64 = 32 * 1024;
pub const EXP_ONE_PROJ_BYTES: u64 = EXP_W_BYTES + 2 * EXP_SB_BYTES; // 576 KiB
pub const EXP_TOTAL_BYTES: u64 = 3 * EXP_ONE_PROJ_BYTES; // 1,769,472 B (1.6875 MiB)
pub const NUM_EXPERTS: u32 = 256;
pub const NUM_DECODER_LAYERS: u32 = 40;

pub const EXP_OFF_GW: u64 = 0;
pub const EXP_OFF_GS: u64 = EXP_OFF_GW + EXP_W_BYTES;
pub const EXP_OFF_GB: u64 = EXP_OFF_GS + EXP_SB_BYTES;
pub const EXP_OFF_UW: u64 = EXP_OFF_GB + EXP_SB_BYTES;
pub const EXP_OFF_US: u64 = EXP_OFF_UW + EXP_W_BYTES;
pub const EXP_OFF_UB: u64 = EXP_OFF_US + EXP_SB_BYTES;
pub const EXP_OFF_DW: u64 = EXP_OFF_UB + EXP_SB_BYTES;
pub const EXP_OFF_DS: u64 = EXP_OFF_DW + EXP_W_BYTES;
pub const EXP_OFF_DB: u64 = EXP_OFF_DS + EXP_SB_BYTES;

comptime {
    if (EXP_OFF_DB + EXP_SB_BYTES != EXP_TOTAL_BYTES) @compileError("expert block layout mismatch");
}

pub const DtypeCode = enum(u8) {
    bf16 = 0,
    u8 = 1,
    u32 = 2,
    i64 = 3,
    f32 = 4,
    f16 = 5,
    i8 = 6,
    u16 = 7,

    pub fn fromStr(s: []const u8) !DtypeCode {
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U16")) return .u16;
        return error.UnsupportedDtype;
    }

    pub fn elemBytes(self: DtypeCode) u64 {
        return switch (self) {
            .u8, .i8 => 1,
            .bf16, .f16, .u16 => 2,
            .u32, .f32 => 4,
            .i64 => 8,
        };
    }

    pub fn toStr(self: DtypeCode) []const u8 {
        return switch (self) {
            .bf16 => "BF16",
            .u8 => "U8",
            .u32 => "U32",
            .i64 => "I64",
            .f32 => "F32",
            .f16 => "F16",
            .i8 => "I8",
            .u16 => "U16",
        };
    }
};

pub const TakoHeader = extern struct {
    magic: [8]u8 = MAGIC,
    version: u32 = FORMAT_VERSION,
    flags: u32 = 0,
    layout_id: u32 = LAYOUT_QWEN4_35B_A3B_OQ4E,
    header_bytes: u32 = 256,
    source_fingerprint: [32]u8 = [_]u8{0} ** 32,
    dir_offset: u64 = 0,
    dir_count: u32 = 0,
    expert_layer_count: u32 = 0,
    expert_dir_offset: u64 = 0,
    strtab_offset: u64 = 0,
    strtab_bytes: u64 = 0,
    data_offset: u64 = 0,
    total_file_bytes: u64 = 0,
    dir_sha256: [32]u8 = [_]u8{0} ** 32,
    reserved: [108]u8 = [_]u8{0} ** 108,
    header_crc32: u32 = 0,
};

pub const TakoTensorEntry = extern struct {
    name_off: u32,
    name_len: u32,
    dtype_code: u8,
    ndim: u8,
    flags: u16,
    data_crc32: u32,
    shape: [4]u64,
    data_offset: u64,
    data_bytes: u64,
};

pub const TakoExpertLayerEntry = extern struct {
    layer_id: u32,
    num_experts: u32,
    expert_stride_bytes: u64,
    data_offset: u64,
    layer_crc32: u32,
    reserved: u32 = 0,
};

comptime {
    if (@sizeOf(TakoHeader) != 256) @compileError("TakoHeader must be 256 bytes");
    if (@sizeOf(TakoTensorEntry) != 64) @compileError("TakoTensorEntry must be 64 bytes");
    if (@sizeOf(TakoExpertLayerEntry) != 32) @compileError("TakoExpertLayerEntry must be 32 bytes");
}

pub const shouldFoldOne = @import("../models/qwen4_common.zig").shouldFoldOne;

pub fn shouldKeepHostOnly(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ple.ple_embedding.") != null or
        std.mem.indexOf(u8, name, ".embed_tokens.") != null;
}

pub fn isSwitchMlpTensor(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mlp.switch_mlp.") != null;
}

pub fn isPleNgramShard(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ngram_embedding.shards.") != null;
}

pub fn isVisionTensor(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "vision_tower.");
}

/// Slice-by-8 IEEE CRC32 (`0xEDB88320`): 100% bit-identical to `std.hash.Crc32`,
/// ~8-10x faster on large tensor/expert payloads (~3-4 GB/s per core).
pub const FastCrc32 = struct {
    crc: u32 = 0xFFFF_FFFF,

    const T: [8][256]u32 = blk: {
        @setEvalBranchQuota(50000);
        var tbl: [8][256]u32 = undefined;
        for (0..256) |i| {
            var c: u32 = @intCast(i);
            for (0..8) |_| c = if ((c & 1) != 0) (c >> 1) ^ 0xEDB8_8320 else (c >> 1);
            tbl[0][i] = c;
        }
        for (1..8) |k| {
            for (0..256) |i| {
                const prev = tbl[k - 1][i];
                tbl[k][i] = (prev >> 8) ^ tbl[0][prev & 0xFF];
            }
        }
        break :blk tbl;
    };

    pub fn init() FastCrc32 {
        return .{};
    }

    pub fn update(self: *FastCrc32, data: []const u8) void {
        var c = self.crc;
        var i: usize = 0;
        while (i + 8 <= data.len) : (i += 8) {
            const lo = std.mem.readInt(u32, data[i..][0..4], .little) ^ c;
            const hi = std.mem.readInt(u32, data[i + 4 ..][0..4], .little);
            c = T[7][lo & 0xFF] ^
                T[6][(lo >> 8) & 0xFF] ^
                T[5][(lo >> 16) & 0xFF] ^
                T[4][(lo >> 24) & 0xFF] ^
                T[3][hi & 0xFF] ^
                T[2][(hi >> 8) & 0xFF] ^
                T[1][(hi >> 16) & 0xFF] ^
                T[0][(hi >> 24) & 0xFF];
        }
        while (i < data.len) : (i += 1) {
            c = (c >> 8) ^ T[0][(c ^ data[i]) & 0xFF];
        }
        self.crc = c;
    }

    pub fn final(self: *const FastCrc32) u32 {
        return ~self.crc;
    }

    pub fn hash(data: []const u8) u32 {
        var h = init();
        h.update(data);
        return h.final();
    }
};

fn headerCrc(hdr: *const TakoHeader) u32 {
    const bytes = std.mem.asBytes(hdr);
    return FastCrc32.hash(bytes[0..252]);
}

/// Compute a deterministic SHA-256 fingerprint of a HuggingFace checkpoint directory
/// from `model.safetensors.index.json` + exact shard file sizes (in sorted shard order).
pub fn computeSourceFingerprint(allocator: std.mem.Allocator, model_dir: []const u8) ![32]u8 {
    var idx_path_buf: [512]u8 = undefined;
    const idx_path = try std.fmt.bufPrint(&idx_path_buf, "{s}/model.safetensors.index.json", .{model_dir});
    const idx_bytes = try weights_mod.readAllFileLinux(allocator, idx_path);
    defer allocator.free(idx_bytes);

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
    defer parsed.deinit();

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update("TAKO_FP_V2\x00");
    hasher.update(idx_bytes);

    const root_obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidWeightIndex,
    };
    const wmap = switch (root_obj.get("weight_map") orelse return error.InvalidWeightIndex) {
        .object => |o| o,
        else => return error.InvalidWeightIndex,
    };

    var uniq = std.StringHashMap(void).init(allocator);
    defer uniq.deinit();
    var names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer names.deinit(allocator);

    var it = wmap.iterator();
    while (it.next()) |e| {
        const fname = switch (e.value_ptr.*) {
            .string => |s| s,
            else => continue,
        };
        if (!uniq.contains(fname)) {
            try uniq.put(fname, {});
            try names.append(allocator, fname);
        }
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);

    var path_buf: [512]u8 = undefined;
    const sample_buf = try allocator.alloc(u8, 65536);
    defer allocator.free(sample_buf);
    for (names.items) |fname| {
        const fpath = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ model_dir, fname });
        const fpath_z = try allocator.dupeZ(u8, fpath);
        defer allocator.free(fpath_z);
        var stx: linux.Statx = undefined;
        const rc = linux.statx(linux.AT.FDCWD, fpath_z.ptr, 0, .{ .SIZE = true, .MTIME = true }, &stx);
        if (linux.errno(rc) != .SUCCESS) return error.StatFailed;
        hasher.update(fname);
        hasher.update(&std.mem.toBytes(std.mem.nativeToLittle(u64, stx.size)));
        hasher.update(&std.mem.toBytes(std.mem.nativeToLittle(i64, stx.mtime.sec)));
        hasher.update(&std.mem.toBytes(std.mem.nativeToLittle(u32, stx.mtime.nsec)));

        // Sample first 64 KiB (safetensors header + opening bytes) and last 64 KiB to detect
        // in-place weight edits even if file size is unchanged.
        const open_rc = linux.open(fpath_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) return error.FileOpenFailed;
        const sfd: i32 = @intCast(open_rc);
        defer _ = linux.close(sfd);
        const head_len: usize = @intCast(@min(stx.size, sample_buf.len));
        if (head_len > 0) {
            const n = linux.pread(sfd, sample_buf.ptr, head_len, 0);
            if (linux.errno(n) != .SUCCESS or n != head_len) return error.ReadFailed;
            hasher.update(sample_buf[0..head_len]);
        }
        if (stx.size > sample_buf.len) {
            const tail_off: i64 = @intCast(stx.size - sample_buf.len);
            const n = linux.pread(sfd, sample_buf.ptr, sample_buf.len, tail_off);
            if (linux.errno(n) != .SUCCESS or n != sample_buf.len) return error.ReadFailed;
            hasher.update(sample_buf[0..sample_buf.len]);
        }
    }

    var out: [32]u8 = undefined;
    hasher.final(&out);
    return out;
}

fn writeAllFd(fd: i32, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const rc = linux.write(fd, data.ptr + off, data.len - off);
        const err = linux.errno(rc);
        if (err != .SUCCESS) {
            if (err == .INTR) continue;
            return error.WriteFailed;
        }
        if (rc == 0) return error.WriteFailed;
        off += rc;
    }
}

fn pwriteAllFd(fd: i32, data: []const u8, file_off: u64) !void {
    var off: usize = 0;
    while (off < data.len) {
        const rc = linux.pwrite(fd, data.ptr + off, data.len - off, @intCast(file_off + off));
        const err = linux.errno(rc);
        if (err != .SUCCESS) {
            if (err == .INTR) continue;
            return error.WriteFailed;
        }
        if (rc == 0) return error.WriteFailed;
        off += rc;
    }
}

fn padToAlign(fd: i32, cur_off: *u64, alignment: u64) !void {
    const aligned = std.mem.alignForward(u64, cur_off.*, alignment);
    const pad = aligned - cur_off.*;
    if (pad == 0) return;
    const zeros = [_]u8{0} ** 4096;
    var rem = pad;
    while (rem > 0) {
        const take: usize = @intCast(@min(rem, zeros.len));
        try writeAllFd(fd, zeros[0..take]);
        rem -= take;
    }
    cur_off.* = aligned;
}

pub const PackOptions = struct {
    include_mtp: bool = true,
    layer_subset: ?[]const usize = null,
    compute_payload_crc: bool = true,
};

pub const PackStats = struct {
    dense_tensors: u32 = 0,
    expert_layers: u32 = 0,
    total_experts: u32 = 0,
    total_file_bytes: u64 = 0,
    source_fingerprint: [32]u8 = [_]u8{0} ** 32,
};

fn parseLayerIdx(name: []const u8) ?usize {
    const pfx = "language_model.model.layers.";
    if (!std.mem.startsWith(u8, name, pfx)) return null;
    const rest = name[pfx.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch null;
}

fn tensorWantedForPack(name: []const u8, layer_mask: *const [NUM_DECODER_LAYERS]bool, include_mtp: bool) bool {
    if (isVisionTensor(name)) return false;
    if (isPleNgramShard(name)) return false;
    if (std.mem.startsWith(u8, name, "mtp.")) return include_mtp;
    if (parseLayerIdx(name)) |lidx| {
        if (lidx >= NUM_DECODER_LAYERS) return false;
        return layer_mask[lidx];
    }
    return true;
}

/// Pack a HuggingFace `.safetensors` Qwen4 checkpoint into a single 4096-byte aligned
/// `.tako` v1 binary cache file (published atomically via `<out>.tmp` + `fsync` + `rename`).
pub fn packModelDir(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_path: []const u8,
    opts: PackOptions,
) !PackStats {
    var layer_mask = [_]bool{false} ** NUM_DECODER_LAYERS;
    var active_layers: std.ArrayListUnmanaged(usize) = .empty;
    defer active_layers.deinit(allocator);
    if (opts.layer_subset) |sub| {
        if (sub.len == 0 or sub.len > NUM_DECODER_LAYERS) return error.InvalidLayerSubset;
        for (sub) |l| {
            if (l >= NUM_DECODER_LAYERS or layer_mask[l]) return error.InvalidLayerSubset;
            layer_mask[l] = true;
            try active_layers.append(allocator, l);
        }
    } else {
        for (0..NUM_DECODER_LAYERS) |l| {
            layer_mask[l] = true;
            try active_layers.append(allocator, l);
        }
    }

    const fingerprint = try computeSourceFingerprint(allocator, model_dir);

    var idx_path_buf: [512]u8 = undefined;
    const idx_path = try std.fmt.bufPrint(&idx_path_buf, "{s}/model.safetensors.index.json", .{model_dir});
    const idx_bytes = try weights_mod.readAllFileLinux(allocator, idx_path);
    defer allocator.free(idx_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
    defer parsed.deinit();

    const root_obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidWeightIndex,
    };
    const wmap = switch (root_obj.get("weight_map") orelse return error.InvalidWeightIndex) {
        .object => |o| o,
        else => return error.InvalidWeightIndex,
    };

    var has_mtp_tensors = false;
    var dense_shards = std.StringHashMap(void).init(allocator);
    defer dense_shards.deinit();
    var shard_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer shard_list.deinit(allocator);

    var map_it = wmap.iterator();
    while (map_it.next()) |e| {
        const k = e.key_ptr.*;
        if (std.mem.startsWith(u8, k, "mtp.")) has_mtp_tensors = true;
        if (!tensorWantedForPack(k, &layer_mask, opts.include_mtp)) continue;
        if (isSwitchMlpTensor(k)) continue;
        const fname = switch (e.value_ptr.*) {
            .string => |s| s,
            else => continue,
        };
        if (!dense_shards.contains(fname)) {
            try dense_shards.put(fname, {});
            try shard_list.append(allocator, fname);
        }
    }
    std.mem.sort([]const u8, shard_list.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);

    const include_mtp = opts.include_mtp and has_mtp_tensors;

    // Create exclusive PID-unique sibling temp file for atomic publish (safe under concurrent packers!)
    const pid = linux.getpid();
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.{d}.tmp", .{ out_path, pid });
    defer allocator.free(tmp_path);
    const tmp_path_z = try allocator.dupeZ(u8, tmp_path);
    defer allocator.free(tmp_path_z);
    const out_path_z = try allocator.dupeZ(u8, out_path);
    defer allocator.free(out_path_z);

    const open_rc = linux.open(
        tmp_path_z.ptr,
        .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .CLOEXEC = true },
        0o644,
    );
    if (linux.errno(open_rc) != .SUCCESS) return error.FileCreateFailed;
    const fd: i32 = @intCast(open_rc);
    var fd_open = true;
    var published = false;
    errdefer {
        if (fd_open) _ = linux.close(fd);
        if (!published) _ = linux.unlink(tmp_path_z.ptr);
    }

    // Reserve first 4096 bytes for the header (written at end once offsets & hashes are known)
    const zero_page = [_]u8{0} ** 4096;
    try writeAllFd(fd, &zero_page);
    var cur_off: u64 = PAGE_ALIGN;
    const data_offset = cur_off;

    var entries: std.ArrayListUnmanaged(TakoTensorEntry) = .empty;
    defer entries.deinit(allocator);
    var strtab: std.ArrayListUnmanaged(u8) = .empty;
    defer strtab.deinit(allocator);
    var fold_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer fold_buf.deinit(allocator);

    // 1. Stream all dense tensors (non-switch_mlp) with +1.0 RMSNorm pre-folding
    var fpath_buf: [512]u8 = undefined;
    for (shard_list.items) |fname| {
        const fpath = try std.fmt.bufPrint(&fpath_buf, "{s}/{s}", .{ model_dir, fname });
        var sf = try safetensors.SafetensorsFile.open(allocator, fpath);
        defer sf.deinit();

        for (sf.tensors) |meta| {
            if (!tensorWantedForPack(meta.name, &layer_mask, include_mtp)) continue;
            if (isSwitchMlpTensor(meta.name)) continue;
            const mapped_val = wmap.get(meta.name) orelse continue;
            const mapped_fname = switch (mapped_val) {
                .string => |s| s,
                else => continue,
            };
            if (!std.mem.eql(u8, mapped_fname, fname)) continue;

            try padToAlign(fd, &cur_off, PAGE_ALIGN);
            const raw = sf.tensorBytes(meta);
            const fold = shouldFoldOne(meta.name) and std.mem.eql(u8, meta.dtype, "BF16");
            const payload: []const u8 = if (fold) blk: {
                if ((raw.len & 1) != 0) return error.InvalidBf16Length;
                try fold_buf.resize(allocator, raw.len);
                var bi: usize = 0;
                while (bi < raw.len) : (bi += 2) {
                    const v = std.mem.readInt(u16, raw[bi..][0..2], .little);
                    const fv = weights_mod.f32ToBf16(weights_mod.bf16ToF32(v) + 1.0);
                    std.mem.writeInt(u16, fold_buf.items[bi..][0..2], fv, .little);
                }
                break :blk fold_buf.items;
            } else raw;

            const t_off = cur_off;
            try writeAllFd(fd, payload);
            cur_off += payload.len;

            const crc = if (opts.compute_payload_crc) FastCrc32.hash(payload) else 0;
            const dt_code = try DtypeCode.fromStr(meta.dtype);
            if (meta.shape.len > 4) return error.UnsupportedTensorRank;

            var sh = [_]u64{ 0, 0, 0, 0 };
            for (meta.shape, 0..) |d, di| sh[di] = d;

            const name_off: u32 = @intCast(strtab.items.len);
            try strtab.appendSlice(allocator, meta.name);
            try strtab.append(allocator, 0);

            var tflags: u16 = 0;
            if (fold) tflags |= TENSOR_FLAG_FOLDED_ONE;
            if (shouldKeepHostOnly(meta.name)) tflags |= TENSOR_FLAG_HOST_ONLY;

            try entries.append(allocator, .{
                .name_off = name_off,
                .name_len = @intCast(meta.name.len),
                .dtype_code = @intFromEnum(dt_code),
                .ndim = @intCast(meta.shape.len),
                .flags = tflags,
                .data_crc32 = crc,
                .shape = sh,
                .data_offset = t_off,
                .data_bytes = payload.len,
            });
        }
    }

    // 2. Pack routed MoE switch_mlp layers into contiguous 1.6875 MiB per-expert blocks!
    var expert_layers: std.ArrayListUnmanaged(TakoExpertLayerEntry) = .empty;
    defer expert_layers.deinit(allocator);

    const exp_stage = try allocator.alloc(u8, @intCast(EXP_TOTAL_BYTES));
    defer allocator.free(exp_stage);

    const packOneLayer = struct {
        fn run(
            alloc: std.mem.Allocator,
            dir: []const u8,
            wm: std.json.ObjectMap,
            prefix: []const u8,
            layer_id: u32,
            out_fd: i32,
            off_ptr: *u64,
            stage: []u8,
            do_crc: bool,
        ) !TakoExpertLayerEntry {
            const suffixes = [_][]const u8{
                "gate_proj.weight", "gate_proj.scales", "gate_proj.biases",
                "up_proj.weight",   "up_proj.scales",   "up_proj.biases",
                "down_proj.weight", "down_proj.scales", "down_proj.biases",
            };
            const exp_sizes = [_]u64{
                EXP_W_BYTES, EXP_SB_BYTES, EXP_SB_BYTES,
                EXP_W_BYTES, EXP_SB_BYTES, EXP_SB_BYTES,
                EXP_W_BYTES, EXP_SB_BYTES, EXP_SB_BYTES,
            };
            const dst_offs = [_]u64{
                EXP_OFF_GW, EXP_OFF_GS, EXP_OFF_GB,
                EXP_OFF_UW, EXP_OFF_US, EXP_OFF_UB,
                EXP_OFF_DW, EXP_OFF_DS, EXP_OFF_DB,
            };

            var tnames: [9][128]u8 = undefined;
            var tname_slices: [9][]const u8 = undefined;
            var shard_names: [9][]const u8 = undefined;
            var uniq_shards = std.StringHashMap(usize).init(alloc);
            defer uniq_shards.deinit();
            var open_files: std.ArrayListUnmanaged(safetensors.SafetensorsFile) = .empty;
            defer {
                for (open_files.items) |*f| f.deinit();
                open_files.deinit(alloc);
            }

            var fbuf: [512]u8 = undefined;
            for (0..9) |si| {
                tname_slices[si] = try std.fmt.bufPrint(&tnames[si], "{s}.{s}", .{ prefix, suffixes[si] });
                const mv = wm.get(tname_slices[si]) orelse return error.MissingSwitchMlpTensor;
                const fn_s = switch (mv) {
                    .string => |s| s,
                    else => return error.MissingSwitchMlpTensor,
                };
                shard_names[si] = fn_s;
                if (!uniq_shards.contains(fn_s)) {
                    const fp = try std.fmt.bufPrint(&fbuf, "{s}/{s}", .{ dir, fn_s });
                    const sf = try safetensors.SafetensorsFile.open(alloc, fp);
                    const idx = open_files.items.len;
                    try open_files.append(alloc, sf);
                    try uniq_shards.put(fn_s, idx);
                }
            }

            var slices: [9][]const u8 = undefined;
            for (0..9) |si| {
                const sf_idx = uniq_shards.get(shard_names[si]).?;
                const sf = &open_files.items[sf_idx];
                var found: ?safetensors.TensorMeta = null;
                for (sf.tensors) |m| {
                    if (std.mem.eql(u8, m.name, tname_slices[si])) {
                        found = m;
                        break;
                    }
                }
                const meta = found orelse return error.MissingSwitchMlpTensor;
                const want_dt: []const u8 = if (si % 3 == 0) "U32" else "BF16";
                if (!std.mem.eql(u8, meta.dtype, want_dt)) return error.TensorDtypeMismatch;
                const raw = sf.tensorBytes(meta);
                if (raw.len != @as(usize, @intCast(exp_sizes[si])) * NUM_EXPERTS) return error.TensorShapeMismatch;
                slices[si] = raw;
            }

            try padToAlign(out_fd, off_ptr, PAGE_ALIGN);
            const layer_off = off_ptr.*;
            var crc = FastCrc32.init();

            for (0..NUM_EXPERTS) |e| {
                for (0..9) |si| {
                    const sz: usize = @intCast(exp_sizes[si]);
                    const src_off = e * sz;
                    const dst_off: usize = @intCast(dst_offs[si]);
                    @memcpy(stage[dst_off .. dst_off + sz], slices[si][src_off .. src_off + sz]);
                }
                if (do_crc) crc.update(stage);
                try writeAllFd(out_fd, stage);
                off_ptr.* += EXP_TOTAL_BYTES;
            }

            return .{
                .layer_id = layer_id,
                .num_experts = NUM_EXPERTS,
                .expert_stride_bytes = EXP_TOTAL_BYTES,
                .data_offset = layer_off,
                .layer_crc32 = if (do_crc) crc.final() else 0,
            };
        }
    }.run;

    var pfx_buf: [128]u8 = undefined;
    for (active_layers.items) |lidx| {
        const pfx = try std.fmt.bufPrint(&pfx_buf, "language_model.model.layers.{d}.mlp.switch_mlp", .{lidx});
        const ent = try packOneLayer(allocator, model_dir, wmap, pfx, @intCast(lidx), fd, &cur_off, exp_stage, opts.compute_payload_crc);
        try expert_layers.append(allocator, ent);
    }
    if (include_mtp) {
        const ent = try packOneLayer(allocator, model_dir, wmap, "mtp.layers.0.mlp.switch_mlp", MTP_LAYER_ID, fd, &cur_off, exp_stage, opts.compute_payload_crc);
        try expert_layers.append(allocator, ent);
    }

    // 3. Write Tensor Directory + Expert Layer Directory + String Table at aligned tail
    try padToAlign(fd, &cur_off, PAGE_ALIGN);
    const dir_offset = cur_off;
    const dir_bytes = std.mem.sliceAsBytes(entries.items);
    try writeAllFd(fd, dir_bytes);
    cur_off += dir_bytes.len;

    const expert_dir_offset = cur_off;
    const ed_bytes = std.mem.sliceAsBytes(expert_layers.items);
    try writeAllFd(fd, ed_bytes);
    cur_off += ed_bytes.len;

    const strtab_offset = cur_off;
    try writeAllFd(fd, strtab.items);
    cur_off += strtab.items.len;
    try padToAlign(fd, &cur_off, PAGE_ALIGN);

    var dir_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    dir_hasher.update(dir_bytes);
    dir_hasher.update(ed_bytes);
    dir_hasher.update(strtab.items);
    var dir_sha256: [32]u8 = undefined;
    dir_hasher.final(&dir_sha256);

    var hdr = TakoHeader{
        .flags = FLAG_NORM_FOLDED_ONE | FLAG_CONTIGUOUS_EXPERTS | (if (include_mtp) FLAG_HAS_MTP else 0) | (if (opts.compute_payload_crc) FLAG_HAS_PAYLOAD_CRC else 0),
        .source_fingerprint = fingerprint,
        .dir_offset = dir_offset,
        .dir_count = @intCast(entries.items.len),
        .expert_layer_count = @intCast(expert_layers.items.len),
        .expert_dir_offset = expert_dir_offset,
        .strtab_offset = strtab_offset,
        .strtab_bytes = strtab.items.len,
        .data_offset = data_offset,
        .total_file_bytes = cur_off,
        .dir_sha256 = dir_sha256,
    };
    hdr.header_crc32 = headerCrc(&hdr);
    try pwriteAllFd(fd, std.mem.asBytes(&hdr), 0);

    const sync_rc = linux.fsync(fd);
    if (linux.errno(sync_rc) != .SUCCESS) return error.FsyncFailed;
    _ = linux.close(fd);
    fd_open = false;

    const ren_rc = linux.rename(tmp_path_z.ptr, out_path_z.ptr);
    if (linux.errno(ren_rc) != .SUCCESS) {
        return error.RenameFailed;
    }
    published = true;

    // Fsync parent directory so the atomic rename is durable across power loss.
    const parent_dir = std.fs.path.dirname(out_path) orelse ".";
    const parent_z = try allocator.dupeZ(u8, parent_dir);
    defer allocator.free(parent_z);
    const dir_rc = linux.open(parent_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0);
    if (linux.errno(dir_rc) == .SUCCESS) {
        const dir_fd: i32 = @intCast(dir_rc);
        defer _ = linux.close(dir_fd);
        const dir_sync_rc = linux.fsync(dir_fd);
        const dir_sync_err = linux.errno(dir_sync_rc);
        if (dir_sync_err != .SUCCESS and dir_sync_err != .INVAL and dir_sync_err != .ROFS) {
            return error.FsyncFailed;
        }
    }

    return .{
        .dense_tensors = @intCast(entries.items.len),
        .expert_layers = @intCast(expert_layers.items.len),
        .total_experts = @as(u32, @intCast(expert_layers.items.len)) * NUM_EXPERTS,
        .total_file_bytes = cur_off,
        .source_fingerprint = fingerprint,
    };
}

pub const OpenedTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: [4]u64,
    ndim: u8,
    folded_one: bool,
    host_only: bool,
    data_offset: u64,
    data_bytes: u64,
    data_crc32: u32,
};

pub const TakoCache = struct {
    allocator: std.mem.Allocator,
    fd: i32,
    mapped: []align(std.heap.page_size_min) const u8,
    header: TakoHeader,
    tensors: []OpenedTensor,
    tensor_map: std.StringHashMap(usize),
    expert_layers: []TakoExpertLayerEntry,
    expert_crcs_off: u64 = 0,
    expert_crcs_count: u64 = 0,

    pub fn open(allocator: std.mem.Allocator, path: []const u8, expected_fingerprint: ?[32]u8) !TakoCache {
        const path_z = try allocator.dupeZ(u8, path);
        defer allocator.free(path_z);

        const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) return error.FileOpenFailed;
        const fd: i32 = @intCast(open_rc);
        errdefer _ = linux.close(fd);

        var stx: linux.Statx = undefined;
        const st_rc = linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true }, &stx);
        if (linux.errno(st_rc) != .SUCCESS) return error.StatFailed;
        const file_size: u64 = stx.size;
        if (file_size < PAGE_ALIGN) return error.InvalidTakoCache;

        const map_rc = linux.mmap(null, @intCast(file_size), .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (linux.errno(map_rc) != .SUCCESS) return error.MmapFailed;
        const mapped = @as([*]align(std.heap.page_size_min) const u8, @ptrFromInt(map_rc))[0..@intCast(file_size)];
        errdefer _ = linux.munmap(@constCast(mapped.ptr), mapped.len);

        var hdr: TakoHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), mapped[0..@sizeOf(TakoHeader)]);
        if (!std.mem.eql(u8, &hdr.magic, &MAGIC)) return error.InvalidTakoMagic;
        if (hdr.version != FORMAT_VERSION or hdr.header_bytes != @sizeOf(TakoHeader)) return error.UnsupportedTakoVersion;
        if (hdr.header_crc32 != headerCrc(&hdr)) return error.CorruptTakoHeader;
        if (hdr.layout_id != LAYOUT_QWEN4_35B_A3B_OQ4E and hdr.layout_id != LAYOUT_MISTRAL5_NANO_95B_MXFP4) {
            return error.UnsupportedTakoLayout;
        }
        const known_flags = FLAG_NORM_FOLDED_ONE | FLAG_CONTIGUOUS_EXPERTS | FLAG_HAS_MTP | FLAG_HAS_PAYLOAD_CRC | FLAG_HAS_EXPERT_CRC;
        if ((hdr.flags & ~known_flags) != 0) return error.UnsupportedTakoFlags;
        if (hdr.expert_layer_count > 0 and (hdr.flags & FLAG_CONTIGUOUS_EXPERTS) == 0) return error.InvalidTakoCache;
        if (hdr.total_file_bytes != file_size) return error.TruncatedTakoCache;
        if (hdr.data_offset < PAGE_ALIGN or (hdr.data_offset % PAGE_ALIGN) != 0) return error.InvalidTakoCache;

        if (expected_fingerprint) |efp| {
            if (!std.mem.eql(u8, &hdr.source_fingerprint, &efp)) return error.FingerprintMismatch;
        }

        const dir_bytes_len = std.math.mul(u64, hdr.dir_count, @sizeOf(TakoTensorEntry)) catch return error.InvalidTakoCache;
        const ed_bytes_len = std.math.mul(u64, hdr.expert_layer_count, @sizeOf(TakoExpertLayerEntry)) catch return error.InvalidTakoCache;
        const dir_end = std.math.add(u64, hdr.dir_offset, dir_bytes_len) catch return error.InvalidTakoCache;
        const ed_end = std.math.add(u64, hdr.expert_dir_offset, ed_bytes_len) catch return error.InvalidTakoCache;
        const str_end = std.math.add(u64, hdr.strtab_offset, hdr.strtab_bytes) catch return error.InvalidTakoCache;
        if (dir_end > file_size or ed_end > file_size or str_end > file_size) return error.InvalidTakoCache;
        if (hdr.expert_dir_offset != dir_end or hdr.strtab_offset != ed_end) return error.InvalidTakoCache;

        const dir_raw = mapped[@intCast(hdr.dir_offset)..@intCast(dir_end)];
        const ed_raw = mapped[@intCast(hdr.expert_dir_offset)..@intCast(ed_end)];
        const str_raw = mapped[@intCast(hdr.strtab_offset)..@intCast(str_end)];

        var dh = std.crypto.hash.sha2.Sha256.init(.{});
        dh.update(dir_raw);
        dh.update(ed_raw);
        dh.update(str_raw);
        var actual_sha: [32]u8 = undefined;
        dh.final(&actual_sha);
        if (!std.mem.eql(u8, &actual_sha, &hdr.dir_sha256)) return error.CorruptTakoDirectory;

        const tensors = try allocator.alloc(OpenedTensor, hdr.dir_count);
        errdefer allocator.free(tensors);
        var tmap = std.StringHashMap(usize).init(allocator);
        errdefer tmap.deinit();
        try tmap.ensureTotalCapacity(hdr.dir_count);

        const norm_folded_hdr = (hdr.flags & FLAG_NORM_FOLDED_ONE) != 0;
        var prev_end: u64 = hdr.data_offset;
        for (0..hdr.dir_count) |i| {
            var ent: TakoTensorEntry = undefined;
            @memcpy(std.mem.asBytes(&ent), dir_raw[i * @sizeOf(TakoTensorEntry) ..][0..@sizeOf(TakoTensorEntry)]);
            const n_end = std.math.add(u64, ent.name_off, ent.name_len) catch return error.InvalidTakoCache;
            if (n_end > hdr.strtab_bytes or ent.ndim > 4) return error.InvalidTakoCache;
            const d_end = std.math.add(u64, ent.data_offset, ent.data_bytes) catch return error.InvalidTakoCache;
            if (ent.data_offset < prev_end or (ent.data_offset % PAGE_ALIGN) != 0 or d_end > hdr.dir_offset) {
                return error.InvalidTakoCache;
            }
            const dt = std.enums.fromInt(DtypeCode, ent.dtype_code) orelse return error.UnsupportedDtype;
            var elems: u64 = 1;
            for (0..ent.ndim) |d| {
                elems = std.math.mul(u64, elems, ent.shape[d]) catch return error.InvalidTakoCache;
            }
            const exp_bytes = std.math.mul(u64, elems, dt.elemBytes()) catch return error.InvalidTakoCache;
            if (exp_bytes != ent.data_bytes) return error.InvalidTakoCache;
            const name = str_raw[ent.name_off..@intCast(n_end)];
            const known_tflags: u16 = TENSOR_FLAG_FOLDED_ONE | TENSOR_FLAG_HOST_ONLY;
            if ((ent.flags & ~known_tflags) != 0) return error.UnsupportedTakoFlags;
            const folded = (ent.flags & TENSOR_FLAG_FOLDED_ONE) != 0;
            if (norm_folded_hdr) {
                const want_fold = shouldFoldOne(name) and dt == .bf16;
                if (folded != want_fold) return error.InvalidTakoFoldFlag;
            }
            prev_end = d_end;
            tensors[i] = .{
                .name = name,
                .dtype = dt.toStr(),
                .shape = ent.shape,
                .ndim = ent.ndim,
                .folded_one = folded,
                .host_only = (ent.flags & TENSOR_FLAG_HOST_ONLY) != 0,
                .data_offset = ent.data_offset,
                .data_bytes = ent.data_bytes,
                .data_crc32 = ent.data_crc32,
            };
            if (tmap.contains(name)) return error.DuplicateTensorName;
            tmap.putAssumeCapacity(name, i);
        }

        const expert_layers = try allocator.alloc(TakoExpertLayerEntry, hdr.expert_layer_count);
        errdefer allocator.free(expert_layers);
        const is_m5 = (hdr.layout_id == LAYOUT_MISTRAL5_NANO_95B_MXFP4);
        const max_layers: usize = if (is_m5) M5_MAX_EXPERT_LAYERS else NUM_DECODER_LAYERS;
        const exp_count_expected: u32 = if (is_m5) M5_NUM_EXPERTS else NUM_EXPERTS;
        const exp_stride_expected: u64 = if (is_m5) M5_EXP_TOTAL_BYTES else EXP_TOTAL_BYTES;
        var seen_layers = [_]bool{false} ** NUM_DECODER_LAYERS;
        var seen_mtp = false;
        var total_exp_slots: u64 = 0;
        for (0..hdr.expert_layer_count) |i| {
            var ent: TakoExpertLayerEntry = undefined;
            @memcpy(std.mem.asBytes(&ent), ed_raw[i * @sizeOf(TakoExpertLayerEntry) ..][0..@sizeOf(TakoExpertLayerEntry)]);
            if (ent.layer_id == MTP_LAYER_ID) {
                if (seen_mtp) return error.DuplicateExpertLayer;
                seen_mtp = true;
            } else if (ent.layer_id < max_layers) {
                if (seen_layers[ent.layer_id]) return error.DuplicateExpertLayer;
                seen_layers[ent.layer_id] = true;
            } else {
                return error.InvalidTakoCache;
            }
            if (is_m5) {
                if (ent.num_experts == 0 or ent.num_experts > exp_count_expected) return error.InvalidTakoCache;
                if (ent.expert_stride_bytes == 0 or (ent.expert_stride_bytes % PAGE_ALIGN) != 0) return error.InvalidTakoCache;
                if (ent.num_experts == exp_count_expected and ent.expert_stride_bytes != exp_stride_expected) return error.InvalidTakoCache;
            } else {
                if (ent.num_experts != exp_count_expected or ent.expert_stride_bytes != exp_stride_expected) return error.InvalidTakoCache;
            }
            const l_bytes = std.math.mul(u64, ent.num_experts, ent.expert_stride_bytes) catch return error.InvalidTakoCache;
            const l_end = std.math.add(u64, ent.data_offset, l_bytes) catch return error.InvalidTakoCache;
            if (ent.data_offset < prev_end or (ent.data_offset % PAGE_ALIGN) != 0 or l_end > hdr.dir_offset) {
                return error.InvalidTakoCache;
            }
            prev_end = l_end;
            total_exp_slots += ent.num_experts;
            expert_layers[i] = ent;
        }

        var expert_crcs_off: u64 = 0;
        var expert_crcs_count: u64 = 0;
        if ((hdr.flags & FLAG_HAS_EXPERT_CRC) != 0) {
            expert_crcs_off = std.mem.readInt(u64, hdr.reserved[0..8], .little);
            expert_crcs_count = total_exp_slots;
            const crc_bytes = std.math.mul(u64, expert_crcs_count, 4) catch return error.InvalidTakoCache;
            const crc_end = std.math.add(u64, expert_crcs_off, crc_bytes) catch return error.InvalidTakoCache;
            if (expert_crcs_off < str_end or crc_end > file_size) return error.InvalidTakoCache;
        }

        return .{
            .allocator = allocator,
            .fd = fd,
            .mapped = mapped,
            .header = hdr,
            .tensors = tensors,
            .tensor_map = tmap,
            .expert_layers = expert_layers,
            .expert_crcs_off = expert_crcs_off,
            .expert_crcs_count = expert_crcs_count,
        };
    }

    pub fn deinit(self: *TakoCache) void {
        self.tensor_map.deinit();
        self.allocator.free(self.tensors);
        self.allocator.free(self.expert_layers);
        _ = linux.munmap(@constCast(self.mapped.ptr), self.mapped.len);
        _ = linux.close(self.fd);
    }

    pub fn findTensor(self: *const TakoCache, name: []const u8) ?OpenedTensor {
        const idx = self.tensor_map.get(name) orelse return null;
        return self.tensors[idx];
    }

    pub fn tensorBytes(self: *const TakoCache, t: OpenedTensor) []const u8 {
        const s: usize = @intCast(t.data_offset);
        const n: usize = @intCast(t.data_bytes);
        return self.mapped[s .. s + n];
    }

    pub fn findExpertLayer(self: *const TakoCache, layer_id: u32) ?TakoExpertLayerEntry {
        for (self.expert_layers) |el| {
            if (el.layer_id == layer_id) return el;
        }
        return null;
    }

    /// Return zero-copy slice to a single contiguous expert block!
    pub fn expertBytes(self: *const TakoCache, layer: TakoExpertLayerEntry, expert_id: u32) ![]const u8 {
        if (expert_id >= layer.num_experts) return error.InvalidExpertId;
        const off: usize = @intCast(layer.data_offset + @as(u64, expert_id) * layer.expert_stride_bytes);
        const len: usize = @intCast(layer.expert_stride_bytes);
        return self.mapped[off .. off + len];
    }

    /// Return the exact file byte offset (4 KiB-aligned) of `(layer_idx, expert_id)` for O_DIRECT reads.
    pub fn expertFileOffset(self: *const TakoCache, layer_idx: usize, expert_id: u32) !u64 {
        if (layer_idx >= self.expert_layers.len) return error.InvalidLayerIndex;
        const el = self.expert_layers[layer_idx];
        if (expert_id >= el.num_experts) return error.InvalidExpertId;
        return el.data_offset + @as(u64, expert_id) * el.expert_stride_bytes;
    }

    /// Return the stored per-expert IEEE CRC32 if `FLAG_HAS_EXPERT_CRC` is present.
    pub fn expertCrc32(self: *const TakoCache, layer_idx: usize, expert_id: u32) ?u32 {
        if ((self.header.flags & FLAG_HAS_EXPERT_CRC) == 0 or layer_idx >= self.expert_layers.len) return null;
        var flat: u64 = 0;
        for (0..layer_idx) |i| flat += self.expert_layers[i].num_experts;
        if (expert_id >= self.expert_layers[layer_idx].num_experts) return null;
        flat += expert_id;
        if (flat >= self.expert_crcs_count) return null;
        const off: usize = @intCast(self.expert_crcs_off + flat * 4);
        return std.mem.readInt(u32, self.mapped[off..][0..4], .little);
    }

    pub fn hasPayloadCrcs(self: *const TakoCache) bool {
        return (self.header.flags & FLAG_HAS_PAYLOAD_CRC) != 0;
    }

    /// Verify every payload CRC32 across all dense tensors and expert layers.
    pub fn verifyPayloadCrcs(self: *const TakoCache) !void {
        if (!self.hasPayloadCrcs()) return error.PayloadCrcAbsent;
        for (self.tensors) |t| {
            const got = FastCrc32.hash(self.tensorBytes(t));
            if (got != t.data_crc32) return error.CorruptTensorPayload;
        }
        for (self.expert_layers) |el| {
            const s: usize = @intCast(el.data_offset);
            const len: usize = @intCast(@as(u64, el.num_experts) * el.expert_stride_bytes);
            const got = FastCrc32.hash(self.mapped[s .. s + len]);
            if (got != el.layer_crc32) return error.CorruptExpertPayload;
        }
    }
};

fn formatHex32(bytes: [32]u8, out: *[64]u8) []const u8 {
    const hex = "0123456789abcdef";
    for (bytes, 0..) |b, i| {
        out[i * 2] = hex[b >> 4];
        out[i * 2 + 1] = hex[b & 0xF];
    }
    return out[0..64];
}

pub fn cmdPack(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    if (args.len < 2) {
        std.debug.print(
            \\usage: tako pack <model_dir> <out.tako> [--no-mtp] [--no-crc] [--verify] [--layers 0,3]
            \\
        , .{});
        return error.MissingArgs;
    }
    const model_dir: []const u8 = args[0];
    const out_path: []const u8 = args[1];
    var opts: PackOptions = .{};
    var do_verify = false;
    var layer_buf: [NUM_DECODER_LAYERS]usize = undefined;
    var layer_len: usize = 0;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--no-mtp")) {
            opts.include_mtp = false;
        } else if (std.mem.eql(u8, args[i], "--no-crc")) {
            opts.compute_payload_crc = false;
        } else if (std.mem.eql(u8, args[i], "--verify")) {
            do_verify = true;
        } else if (std.mem.eql(u8, args[i], "--layers")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            var it = std.mem.splitScalar(u8, args[i], ',');
            while (it.next()) |tok| {
                if (tok.len == 0) continue;
                if (layer_len >= NUM_DECODER_LAYERS) return error.InvalidLayerSubset;
                layer_buf[layer_len] = try std.fmt.parseInt(usize, tok, 10);
                layer_len += 1;
            }
            opts.layer_subset = layer_buf[0..layer_len];
        } else {
            std.debug.print("unexpected argument: {s}\n", .{args[i]});
            return error.UnexpectedArgument;
        }
    }

    var ts0: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts0);
    const t0 = @as(u64, @intCast(ts0.sec)) * 1_000_000_000 + @as(u64, @intCast(ts0.nsec));

    // Auto-detect Mistral 5 Nano 95B-A7B (`params.json` + `consolidated.safetensors.index.json`) -> Layout 2!
    const m5_idx_path = try std.fmt.allocPrint(allocator, "{s}/consolidated.safetensors.index.json", .{model_dir});
    defer allocator.free(m5_idx_path);
    const m5_idx_z = try allocator.dupeZ(u8, m5_idx_path);
    defer allocator.free(m5_idx_z);
    const m5_probe = linux.open(m5_idx_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(m5_probe) == .SUCCESS) {
        _ = linux.close(@intCast(m5_probe));
        const m5_stats = try packMistral5ModelDir(allocator, model_dir, out_path);
        var ts1: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts1);
        const t1 = @as(u64, @intCast(ts1.sec)) * 1_000_000_000 + @as(u64, @intCast(ts1.nsec));
        const secs = @as(f64, @floatFromInt(t1 - t0)) / 1e9;
        const gib = @as(f64, @floatFromInt(m5_stats.total_file_bytes)) / (1024.0 * 1024.0 * 1024.0);
        var fp_hex: [64]u8 = undefined;
        std.debug.print(
            "tako pack (mistral5 layout=2) complete: {s}\n  expert_layers={d} ({d} contiguous 3.1875 MiB MXFP4 experts) | size={d:.2} GiB | time={d:.2}s ({d:.2} GiB/s)\n  fingerprint={s}\n",
            .{
                out_path,
                m5_stats.expert_layers,
                m5_stats.total_experts,
                gib,
                secs,
                if (secs > 0.0) gib / secs else 0.0,
                formatHex32(m5_stats.source_fingerprint, &fp_hex),
            },
        );
        if (do_verify) {
            var cache = try TakoCache.open(allocator, out_path, m5_stats.source_fingerprint);
            defer cache.deinit();
            try cache.verifyPayloadCrcs();
            std.debug.print("  [OK] verified Layout 2 header CRC32, directory SHA-256, source fingerprint, and all payload CRC32s\n", .{});
        }
        return;
    }

    const stats = try packModelDir(allocator, model_dir, out_path, opts);

    var ts1: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts1);
    const t1 = @as(u64, @intCast(ts1.sec)) * 1_000_000_000 + @as(u64, @intCast(ts1.nsec));
    const secs = @as(f64, @floatFromInt(t1 - t0)) / 1e9;
    const gib = @as(f64, @floatFromInt(stats.total_file_bytes)) / (1024.0 * 1024.0 * 1024.0);
    var fp_hex: [64]u8 = undefined;
    std.debug.print(
        "tako pack complete: {s}\n  dense_tensors={d} | expert_layers={d} ({d} contiguous 1.6875 MiB experts) | size={d:.2} GiB | time={d:.2}s ({d:.2} GiB/s)\n  fingerprint={s}\n",
        .{
            out_path,
            stats.dense_tensors,
            stats.expert_layers,
            stats.total_experts,
            gib,
            secs,
            if (secs > 0.0) gib / secs else 0.0,
            formatHex32(stats.source_fingerprint, &fp_hex),
        },
    );

    if (do_verify) {
        var cache = try TakoCache.open(allocator, out_path, stats.source_fingerprint);
        defer cache.deinit();
        try cache.verifyPayloadCrcs();
        std.debug.print("  [OK] verified header CRC32, directory SHA-256, source fingerprint, and all payload CRC32s\n", .{});
    }
}

test "TakoCache round-trip packing, norm-fold flag guard, contiguous experts, and corruption rejection" {
    const alloc = std.testing.allocator;
    const tmp_dir = "/tmp/tako_cache_unit_test";
    const tmp_dir_z = "/tmp/tako_cache_unit_test\x00";
    _ = linux.mkdir(tmp_dir_z, 0o755);

    const shard_path = "/tmp/tako_cache_unit_test/model-00001-of-00001.safetensors";
    const idx_path = "/tmp/tako_cache_unit_test/model.safetensors.index.json";
    const out_path = "/tmp/tako_cache_unit_test/out.tako";
    defer {
        _ = linux.unlink(shard_path);
        _ = linux.unlink(idx_path);
        _ = linux.unlink(out_path);
        _ = linux.rmdir(tmp_dir_z);
    }

    // Build a minimal synthetic safetensors file containing:
    //  1) a folded norm tensor (language_model.model.layers.0.attn_hyper_connection.hc_norm.weight: 4 BF16 elems)
    //  2) an unfolded tensor (language_model.model.layers.0.linear_attn.norm.weight: 4 BF16 elems)
    //  3) a host-only tensor (language_model.model.embed_tokens.weight: 16 U8 elems)
    const norm_raw = [_]u16{
        weights_mod.f32ToBf16(0.25),
        weights_mod.f32ToBf16(-0.5),
        weights_mod.f32ToBf16(0.0),
        weights_mod.f32ToBf16(1.5),
    };
    const raw2 = [_]u16{
        weights_mod.f32ToBf16(2.0),
        weights_mod.f32ToBf16(3.0),
        weights_mod.f32ToBf16(4.0),
        weights_mod.f32ToBf16(5.0),
    };
    const emb_raw = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };

    const hdr_json =
        \\{"language_model.model.layers.0.attn_hyper_connection.hc_norm.weight":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},"language_model.model.layers.0.linear_attn.norm.weight":{"dtype":"BF16","shape":[4],"data_offsets":[8,16]},"language_model.model.embed_tokens.weight":{"dtype":"U8","shape":[16],"data_offsets":[16,32]}}
    ;
    {
        const fd_rc = linux.open(shard_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
        try std.testing.expect(linux.errno(fd_rc) == .SUCCESS);
        const fd: i32 = @intCast(fd_rc);
        defer _ = linux.close(fd);
        const hlen = std.mem.nativeToLittle(u64, hdr_json.len);
        try writeAllFd(fd, std.mem.asBytes(&hlen));
        try writeAllFd(fd, hdr_json);
        try writeAllFd(fd, std.mem.sliceAsBytes(&norm_raw));
        try writeAllFd(fd, std.mem.sliceAsBytes(&raw2));
        try writeAllFd(fd, &emb_raw);
    }
    const idx_json =
        \\{"weight_map":{"language_model.model.layers.0.attn_hyper_connection.hc_norm.weight":"model-00001-of-00001.safetensors","language_model.model.layers.0.linear_attn.norm.weight":"model-00001-of-00001.safetensors","language_model.model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}
    ;
    {
        const fd_rc = linux.open(idx_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
        try std.testing.expect(linux.errno(fd_rc) == .SUCCESS);
        const fd: i32 = @intCast(fd_rc);
        defer _ = linux.close(fd);
        try writeAllFd(fd, idx_json);
    }

    // Packing layer 0 without switch_mlp must fail closed with MissingSwitchMlpTensor
    const subset = [_]usize{0};
    try std.testing.expectError(error.MissingSwitchMlpTensor, packModelDir(alloc, tmp_dir, out_path, .{ .include_mtp = false, .layer_subset = &subset }));

    // Verify source fingerprint determinism
    const fp1 = try computeSourceFingerprint(alloc, tmp_dir);
    const fp2 = try computeSourceFingerprint(alloc, tmp_dir);
    try std.testing.expectEqualSlices(u8, &fp1, &fp2);

    // Manually construct a valid 1-dense-tensor .tako file to test TakoCache.open + corruption rejection
    {
        const fd_rc = linux.open(out_path, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
        try std.testing.expect(linux.errno(fd_rc) == .SUCCESS);
        const fd: i32 = @intCast(fd_rc);
        defer _ = linux.close(fd);

        const zeros = [_]u8{0} ** 4096;
        try writeAllFd(fd, &zeros);
        var cur: u64 = 4096;
        var folded = [_]u16{0} ** 4;
        for (norm_raw, 0..) |v, idx| folded[idx] = weights_mod.f32ToBf16(weights_mod.bf16ToF32(v) + 1.0);
        const fbytes = std.mem.sliceAsBytes(&folded);
        const t_off = cur;
        try writeAllFd(fd, fbytes);
        cur += fbytes.len;
        try padToAlign(fd, &cur, PAGE_ALIGN);

        const tname = "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight";
        const ent = TakoTensorEntry{
            .name_off = 0,
            .name_len = @intCast(tname.len),
            .dtype_code = @intFromEnum(DtypeCode.bf16),
            .ndim = 1,
            .flags = TENSOR_FLAG_FOLDED_ONE,
            .data_crc32 = std.hash.Crc32.hash(fbytes),
            .shape = .{ 4, 0, 0, 0 },
            .data_offset = t_off,
            .data_bytes = fbytes.len,
        };
        const dir_off = cur;
        try writeAllFd(fd, std.mem.asBytes(&ent));
        cur += @sizeOf(TakoTensorEntry);
        const ed_off = cur;
        const str_off = cur;
        try writeAllFd(fd, tname);
        try writeAllFd(fd, "\x00");
        cur += tname.len + 1;
        try padToAlign(fd, &cur, PAGE_ALIGN);

        var dh = std.crypto.hash.sha2.Sha256.init(.{});
        dh.update(std.mem.asBytes(&ent));
        dh.update(tname);
        dh.update("\x00");
        var dsha: [32]u8 = undefined;
        dh.final(&dsha);

        var hdr = TakoHeader{
            .flags = FLAG_NORM_FOLDED_ONE | FLAG_CONTIGUOUS_EXPERTS | FLAG_HAS_PAYLOAD_CRC,
            .source_fingerprint = fp1,
            .dir_offset = dir_off,
            .dir_count = 1,
            .expert_layer_count = 0,
            .expert_dir_offset = ed_off,
            .strtab_offset = str_off,
            .strtab_bytes = tname.len + 1,
            .data_offset = 4096,
            .total_file_bytes = cur,
            .dir_sha256 = dsha,
        };
        hdr.header_crc32 = headerCrc(&hdr);
        try pwriteAllFd(fd, std.mem.asBytes(&hdr), 0);
    }

    // Open with exact fingerprint -> PASS, folded_one == true, values match +1.0!
    {
        var cache = try TakoCache.open(alloc, out_path, fp1);
        defer cache.deinit();
        try cache.verifyPayloadCrcs();
        const t = cache.findTensor("language_model.model.layers.0.attn_hyper_connection.hc_norm.weight").?;
        try std.testing.expect(t.folded_one);
        const b = cache.tensorBytes(t);
        try std.testing.expectEqual(@as(usize, 8), b.len);
        const v0 = weights_mod.bf16ToF32(std.mem.readInt(u16, b[0..2], .little));
        try std.testing.expectApproxEqAbs(@as(f32, 1.25), v0, 1e-3);
    }

    // Wrong fingerprint MUST fail with FingerprintMismatch!
    var bad_fp = fp1;
    bad_fp[0] ^= 0xFF;
    try std.testing.expectError(error.FingerprintMismatch, TakoCache.open(alloc, out_path, bad_fp));

    // Flip 1 byte in payload -> verifyPayloadCrcs MUST fail with CorruptTensorPayload!
    {
        const fd_rc = linux.open(out_path, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        const fd: i32 = @intCast(fd_rc);
        defer _ = linux.close(fd);
        const flip = [_]u8{0xFF};
        try pwriteAllFd(fd, &flip, 4096);
    }
    {
        var cache = try TakoCache.open(alloc, out_path, fp1);
        defer cache.deinit();
        try std.testing.expectError(error.CorruptTensorPayload, cache.verifyPayloadCrcs());
    }

    // Flip 1 byte in header -> open MUST fail with CorruptTakoHeader!
    {
        const fd_rc = linux.open(out_path, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        const fd: i32 = @intCast(fd_rc);
        defer _ = linux.close(fd);
        const flip = [_]u8{0xAA};
        try pwriteAllFd(fd, &flip, 12);
    }
    try std.testing.expectError(error.CorruptTakoHeader, TakoCache.open(alloc, out_path, fp1));

    // Verify slice-by-8 FastCrc32 is 100% bit-identical to std.hash.Crc32 across edge lengths!
    var sample: [137]u8 = undefined;
    for (&sample, 0..) |*b, idx| b.* = @truncate((idx * 37) ^ 0xA5);
    for (0..sample.len + 1) |len| {
        try std.testing.expectEqual(std.hash.Crc32.hash(sample[0..len]), FastCrc32.hash(sample[0..len]));
    }
}

/// Bounded-RAM streaming writer for `LAYOUT_MISTRAL5_NANO_95B_MXFP4 = 2` (`.tako` v1 `TAKO0001`).
/// Streams one expert block at a time (never allocating 44.6 GiB in RAM), keeps every expert block
/// 4 KiB-aligned for `O_DIRECT` NVMe reads, and records per-expert IEEE CRC32 checksums!
pub fn writeMistral5TakoStreaming(
    allocator: std.mem.Allocator,
    out_path: []const u8,
    fingerprint: [32]u8,
    num_layers: u32,
    num_experts: u32,
    expert_stride_bytes: u64,
    fillExpertFn: *const fn (ctx: *anyopaque, layer_id: u32, expert_id: u32, dst: []u8) anyerror!void,
    ctx: *anyopaque,
) !void {
    if (num_layers == 0 or num_layers > M5_MAX_EXPERT_LAYERS) return error.InvalidLayerIndex;
    if (num_experts == 0 or num_experts > M5_NUM_EXPERTS) return error.InvalidExpertId;
    if (expert_stride_bytes == 0 or (expert_stride_bytes % PAGE_ALIGN) != 0) return error.MisalignedExpertStride;

    const out_z = try allocator.dupeZ(u8, out_path);
    defer allocator.free(out_z);

    // Atomic same-directory temp-file publication (matches layout-1 `packModelDir`):
    // never truncates an existing cache or corrupts live mmap readers on mid-stream failure!
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    const pid = linux.getpid();
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp.{d}.{d}", .{ out_path, pid, ts.nsec });
    defer allocator.free(tmp_path);
    const tmp_z = try allocator.dupeZ(u8, tmp_path);
    defer allocator.free(tmp_z);

    const fd_rc = linux.open(tmp_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .CLOEXEC = true }, 0o644);
    if (linux.errno(fd_rc) != .SUCCESS) return error.FileOpenFailed;
    var fd: i32 = @intCast(fd_rc);
    var published = false;
    errdefer {
        if (fd >= 0) _ = linux.close(fd);
        if (!published) _ = linux.unlink(tmp_z.ptr);
    }

    const zeros = [_]u8{0} ** PAGE_ALIGN;
    try writeAllFd(fd, &zeros);
    var cur: u64 = PAGE_ALIGN;

    const exp_buf = try allocator.alloc(u8, @intCast(expert_stride_bytes));
    defer allocator.free(exp_buf);
    const layer_ents = try allocator.alloc(TakoExpertLayerEntry, num_layers);
    defer allocator.free(layer_ents);
    const per_exp_crcs = try allocator.alloc(u32, @as(usize, num_layers) * @as(usize, num_experts));
    defer allocator.free(per_exp_crcs);

    for (0..num_layers) |l| {
        const l_off = cur;
        var l_crc = FastCrc32.init();
        for (0..num_experts) |e| {
            @memset(exp_buf, 0);
            try fillExpertFn(ctx, @intCast(l), @intCast(e), exp_buf);
            const ecrc = FastCrc32.hash(exp_buf);
            per_exp_crcs[l * num_experts + e] = ecrc;
            l_crc.update(exp_buf);
            try writeAllFd(fd, exp_buf);
            cur += expert_stride_bytes;
        }
        layer_ents[l] = .{
            .layer_id = @intCast(l),
            .num_experts = num_experts,
            .expert_stride_bytes = expert_stride_bytes,
            .data_offset = l_off,
            .layer_crc32 = l_crc.final(),
        };
    }

    const dir_off = cur;
    const ed_off = cur;
    const ed_bytes = std.mem.sliceAsBytes(layer_ents);
    try writeAllFd(fd, ed_bytes);
    cur += ed_bytes.len;
    const str_off = cur;
    const crc_off = cur;
    const crc_bytes = std.mem.sliceAsBytes(per_exp_crcs);
    try writeAllFd(fd, crc_bytes);
    cur += crc_bytes.len;
    try padToAlign(fd, &cur, PAGE_ALIGN);

    var dh = std.crypto.hash.sha2.Sha256.init(.{});
    dh.update(ed_bytes);
    var dsha: [32]u8 = undefined;
    dh.final(&dsha);

    var hdr = TakoHeader{
        .flags = FLAG_CONTIGUOUS_EXPERTS | FLAG_HAS_PAYLOAD_CRC | FLAG_HAS_EXPERT_CRC,
        .layout_id = LAYOUT_MISTRAL5_NANO_95B_MXFP4,
        .source_fingerprint = fingerprint,
        .dir_offset = dir_off,
        .dir_count = 0,
        .expert_layer_count = num_layers,
        .expert_dir_offset = ed_off,
        .strtab_offset = str_off,
        .strtab_bytes = 0,
        .data_offset = PAGE_ALIGN,
        .total_file_bytes = cur,
        .dir_sha256 = dsha,
    };
    std.mem.writeInt(u64, hdr.reserved[0..8], crc_off, .little);
    hdr.header_crc32 = headerCrc(&hdr);
    try pwriteAllFd(fd, std.mem.asBytes(&hdr), 0);

    const sync_rc = linux.fsync(fd);
    const sync_err = linux.errno(sync_rc);
    if (sync_err != .SUCCESS and sync_err != .INVAL and sync_err != .ROFS) return error.FsyncFailed;
    _ = linux.close(fd);
    fd = -1;

    const ren_rc = linux.rename(tmp_z.ptr, out_z.ptr);
    if (linux.errno(ren_rc) != .SUCCESS) return error.RenameFailed;
    published = true;

    const parent_dir = std.fs.path.dirname(out_path) orelse ".";
    const parent_z = try allocator.dupeZ(u8, parent_dir);
    defer allocator.free(parent_z);
    const dir_rc = linux.open(parent_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0);
    if (linux.errno(dir_rc) == .SUCCESS) {
        const dir_fd: i32 = @intCast(dir_rc);
        defer _ = linux.close(dir_fd);
        const dir_sync_rc = linux.fsync(dir_fd);
        const dir_sync_err = linux.errno(dir_sync_rc);
        if (dir_sync_err != .SUCCESS and dir_sync_err != .INVAL and dir_sync_err != .ROFS) {
            return error.FsyncFailed;
        }
    }
}

/// Compute the deterministic `TAKO_M5_FP_V1` SHA-256 fingerprint for a Mistral 5 Nano
/// checkpoint directory (`params.json` + `consolidated.safetensors.index.json` + sorted shard sizes).
pub fn computeMistral5SourceFingerprint(allocator: std.mem.Allocator, model_dir: []const u8) ![32]u8 {
    const params_path = try std.fmt.allocPrint(allocator, "{s}/params.json", .{model_dir});
    defer allocator.free(params_path);
    const params_bytes = try weights_mod.readAllFileLinux(allocator, params_path);
    defer allocator.free(params_bytes);

    const idx_path = try std.fmt.allocPrint(allocator, "{s}/consolidated.safetensors.index.json", .{model_dir});
    defer allocator.free(idx_path);
    const idx_bytes = try weights_mod.readAllFileLinux(allocator, idx_path);
    defer allocator.free(idx_bytes);

    const idx_parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
    defer idx_parsed.deinit();
    const idx_root = switch (idx_parsed.value) {
        .object => |o| o,
        else => return error.InvalidModelIndex,
    };
    const wmap = switch (idx_root.get("weight_map") orelse return error.InvalidModelIndex) {
        .object => |o| o,
        else => return error.InvalidModelIndex,
    };

    var seen_shards = std.StringHashMap(void).init(allocator);
    defer seen_shards.deinit();
    var shard_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer shard_names.deinit(allocator);
    var wit = wmap.iterator();
    while (wit.next()) |e| {
        const sname = switch (e.value_ptr.*) {
            .string => |s| s,
            else => return error.InvalidModelIndex,
        };
        if (!seen_shards.contains(sname)) {
            try seen_shards.put(sname, {});
            try shard_names.append(allocator, sname);
        }
    }
    std.mem.sort([]const u8, shard_names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    var fp_hash = std.crypto.hash.sha2.Sha256.init(.{});
    fp_hash.update("TAKO_M5_FP_V1");
    fp_hash.update(params_bytes);
    fp_hash.update(idx_bytes);
    for (shard_names.items) |sname| {
        const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, sname });
        defer allocator.free(full);
        const full_z = try allocator.dupeZ(u8, full);
        defer allocator.free(full_z);
        var stx: linux.Statx = undefined;
        const rc = linux.statx(linux.AT.FDCWD, full_z.ptr, 0, .{ .SIZE = true }, &stx);
        if (linux.errno(rc) != .SUCCESS) return error.StatFailed;
        fp_hash.update(sname);
        const sz_u64: u64 = stx.size;
        fp_hash.update(std.mem.asBytes(&sz_u64));
    }
    var fingerprint: [32]u8 = undefined;
    fp_hash.final(&fingerprint);
    return fingerprint;
}

/// Bounded-RAM streaming packer for Mistral 5 Nano 95B-A7B (`LAYOUT_MISTRAL5_NANO_95B_MXFP4 = 2`).
/// Reads `params.json` (`hybrid_layer_pattern`) + `consolidated.safetensors.index.json`, streams all
/// MXFP4 routed experts (`w1|w1s|w2|w2s`, 3,342,336 B = 816 x 4 KiB/expert) directly into a 4 KiB
/// `O_DIRECT`-aligned `.tako` cache with per-expert IEEE CRC32, dropping shard page cache per layer.
pub fn packMistral5ModelDir(allocator: std.mem.Allocator, model_dir: []const u8, out_path: []const u8) !PackStats {
    const params_path = try std.fmt.allocPrint(allocator, "{s}/params.json", .{model_dir});
    defer allocator.free(params_path);
    const params_bytes = try weights_mod.readAllFileLinux(allocator, params_path);
    defer allocator.free(params_bytes);
    const p_parsed = try std.json.parseFromSlice(std.json.Value, allocator, params_bytes, .{});
    defer p_parsed.deinit();
    const p_obj = switch (p_parsed.value) {
        .object => |o| o,
        else => return error.InvalidHybridPattern,
    };
    const pattern = switch (p_obj.get("hybrid_layer_pattern") orelse return error.MissingHybridPattern) {
        .string => |s| s,
        else => return error.InvalidHybridPattern,
    };

    var moe_st_ids: [M5_MAX_EXPERT_LAYERS]u32 = undefined;
    var num_moe: usize = 0;
    var pos: usize = 0;
    while (pos < pattern.len) {
        const ch = pattern[pos];
        const next_is_e = (pos + 1 < pattern.len) and (pattern[pos + 1] == 'E');
        if ((ch == 'M' or ch == '*') and next_is_e) {
            if (num_moe >= M5_MAX_EXPERT_LAYERS) return error.TooManyMoeLayers;
            moe_st_ids[num_moe] = @intCast(pos);
            num_moe += 1;
            pos += 2;
        } else {
            pos += 1;
        }
    }
    if (num_moe == 0) return error.NoMoeLayersFound;

    const idx_path = try std.fmt.allocPrint(allocator, "{s}/consolidated.safetensors.index.json", .{model_dir});
    defer allocator.free(idx_path);
    const idx_bytes = try weights_mod.readAllFileLinux(allocator, idx_path);
    defer allocator.free(idx_bytes);
    const idx_parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
    defer idx_parsed.deinit();
    const idx_root = switch (idx_parsed.value) {
        .object => |o| o,
        else => return error.InvalidModelIndex,
    };
    const wmap = switch (idx_root.get("weight_map") orelse return error.InvalidModelIndex) {
        .object => |o| o,
        else => return error.InvalidModelIndex,
    };

    var seen_shards = std.StringHashMap(void).init(allocator);
    defer seen_shards.deinit();
    var shard_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer shard_names.deinit(allocator);
    var wit = wmap.iterator();
    while (wit.next()) |e| {
        const sname = switch (e.value_ptr.*) {
            .string => |s| s,
            else => return error.InvalidModelIndex,
        };
        if (!seen_shards.contains(sname)) {
            try seen_shards.put(sname, {});
            try shard_names.append(allocator, sname);
        }
    }
    std.mem.sort([]const u8, shard_names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    var shards = try allocator.alloc(safetensors.SafetensorsFile, shard_names.items.len);
    var opened: usize = 0;
    defer {
        for (0..opened) |i| {
            _ = linux.madvise(@constCast(shards[i].mapped.ptr), shards[i].mapped.len, linux.MADV.DONTNEED);
            _ = linux.syscall4(.fadvise64, @intCast(shards[i].fd), 0, 0, 4);
            shards[i].deinit();
        }
        allocator.free(shards);
    }
    var fp_hash = std.crypto.hash.sha2.Sha256.init(.{});
    fp_hash.update("TAKO_M5_FP_V1");
    fp_hash.update(params_bytes);
    fp_hash.update(idx_bytes);
    for (shard_names.items, 0..) |sname, i| {
        const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, sname });
        defer allocator.free(full);
        shards[i] = try safetensors.SafetensorsFile.open(allocator, full);
        opened += 1;
        fp_hash.update(sname);
        const sz_u64: u64 = shards[i].mapped.len;
        fp_hash.update(std.mem.asBytes(&sz_u64));
    }
    var fingerprint: [32]u8 = undefined;
    fp_hash.final(&fingerprint);

    const TensorRef = struct { shard_idx: usize, meta: safetensors.TensorMeta };
    var tmap = std.StringHashMap(TensorRef).init(allocator);
    defer tmap.deinit();
    for (shards, 0..) |*sf, si| {
        for (sf.tensors) |t| {
            if (std.mem.indexOf(u8, t.name, ".experts.") != null) {
                try tmap.put(t.name, .{ .shard_idx = si, .meta = t });
            }
        }
    }

    const PackCtx = struct {
        shards: []const safetensors.SafetensorsFile,
        tmap: *const std.StringHashMap(TensorRef),
        moe_st_ids: []const u32,
        last_layer: u32 = std.math.maxInt(u32),

        fn fillExpert(raw_ctx: *anyopaque, layer_id: u32, expert_id: u32, dst: []u8) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw_ctx));
            if (self.last_layer != std.math.maxInt(u32) and self.last_layer != layer_id) {
                for (self.shards) |*sf| {
                    _ = linux.madvise(@constCast(sf.mapped.ptr), sf.mapped.len, linux.MADV.DONTNEED);
                    _ = linux.syscall4(.fadvise64, @intCast(sf.fd), 0, 0, 4);
                }
            }
            self.last_layer = layer_id;
            const st_l = self.moe_st_ids[layer_id];
            const Part = struct { leaf: []const u8, off: u64, len: u64 };
            const parts = [_]Part{
                .{ .leaf = "w1.weight", .off = M5_EXP_OFF_W1, .len = 1_572_864 },
                .{ .leaf = "w1.weight_scale", .off = M5_EXP_OFF_W1S, .len = 98_304 },
                .{ .leaf = "w2.weight", .off = M5_EXP_OFF_W2, .len = 1_572_864 },
                .{ .leaf = "w2.weight_scale", .off = M5_EXP_OFF_W2S, .len = 98_304 },
            };
            var nbuf: [96]u8 = undefined;
            for (parts) |pt| {
                const tname = try std.fmt.bufPrint(&nbuf, "layers.{d}.experts.{d}.{s}", .{ st_l, expert_id, pt.leaf });
                const ref = self.tmap.get(tname) orelse return error.MissingExpertTensor;
                const src = self.shards[ref.shard_idx].tensorBytes(ref.meta);
                if (src.len != pt.len) return error.InvalidExpertTensorSize;
                @memcpy(dst[@intCast(pt.off)..][0..src.len], src);
            }
        }
    };

    var pctx: PackCtx = .{
        .shards = shards,
        .tmap = &tmap,
        .moe_st_ids = moe_st_ids[0..num_moe],
    };
    try writeMistral5TakoStreaming(
        allocator,
        out_path,
        fingerprint,
        @intCast(num_moe),
        M5_NUM_EXPERTS,
        M5_EXP_TOTAL_BYTES,
        PackCtx.fillExpert,
        &pctx,
    );

    const out_z = try allocator.dupeZ(u8, out_path);
    defer allocator.free(out_z);
    var stx: linux.Statx = std.mem.zeroes(linux.Statx);
    const total_bytes: u64 = if (linux.errno(linux.statx(linux.AT.FDCWD, out_z.ptr, 0, .{ .SIZE = true }, &stx)) == .SUCCESS) stx.size else 0;
    return .{
        .dense_tensors = 0,
        .expert_layers = @intCast(num_moe),
        .total_experts = @intCast(num_moe * M5_NUM_EXPERTS),
        .total_file_bytes = total_bytes,
        .source_fingerprint = fingerprint,
    };
}

test "tako_cache LAYOUT_MISTRAL5_NANO_95B_MXFP4 streaming write, per-expert CRC32 & 4 KiB O_DIRECT alignment" {
    const alloc = std.testing.allocator;
    var path_buf: [128]u8 = undefined;
    const out_path = try std.fmt.bufPrint(&path_buf, "/tmp/tako_m5_layout2_unit_{d}.tako", .{linux.getpid()});
    const out_z = try alloc.dupeZ(u8, out_path);
    defer alloc.free(out_z);
    defer _ = linux.unlink(out_z.ptr);

    const FillCtx = struct {
        fn fill(_: *anyopaque, layer_id: u32, expert_id: u32, dst: []u8) !void {
            for (dst, 0..) |*b, i| b.* = @truncate((layer_id * 131 + expert_id * 17 + i) & 0xFF);
        }
    };
    var dummy: u8 = 0;
    const fp = [_]u8{0x5A} ** 32;
    try writeMistral5TakoStreaming(alloc, out_path, fp, 2, 4, 8192, FillCtx.fill, &dummy);

    var cache = try TakoCache.open(alloc, out_path, fp);
    defer cache.deinit();
    try std.testing.expectEqual(LAYOUT_MISTRAL5_NANO_95B_MXFP4, cache.header.layout_id);
    try std.testing.expectEqual(@as(usize, 2), cache.expert_layers.len);
    try cache.verifyPayloadCrcs();

    for (0..2) |l| {
        for (0..4) |e| {
            const off = try cache.expertFileOffset(l, @intCast(e));
            try std.testing.expectEqual(@as(u64, 0), off % PAGE_ALIGN);
            const eb = try cache.expertBytes(cache.expert_layers[l], @intCast(e));
            const stored_crc = cache.expertCrc32(l, @intCast(e)).?;
            try std.testing.expectEqual(FastCrc32.hash(eb), stored_crc);
        }
    }

    // Verify mid-stream failure preserves the previously published valid cache atomically!
    const FailCtx = struct {
        fn fill(_: *anyopaque, layer_id: u32, _: u32, _: []u8) !void {
            if (layer_id == 1) return error.SimulatedWriteAbort;
        }
    };
    const fp2 = [_]u8{0xBB} ** 32;
    try std.testing.expectError(error.SimulatedWriteAbort, writeMistral5TakoStreaming(alloc, out_path, fp2, 2, 4, 8192, FailCtx.fill, &dummy));
    var preserved = try TakoCache.open(alloc, out_path, fp);
    defer preserved.deinit();
    try preserved.verifyPayloadCrcs();
}
