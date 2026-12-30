//! Embedded Weightless Apple H13 ANE Matmul Templates (`.anect`) & Offline Validator.
//!
//! Regenerated via `./scripts/build_ane_templates.sh` (MIT-licensed `mil-hwxc`, host-only,
//! never linked into `tako`). Each `.anect` file stores `[168-byte AnecHeader | tsk_size task stream]`
//! with zero weight bytes (`84.3 KiB` total across 11 Mistral 5 Nano & Qwen4-35B-A3B geometries; `76.2 KiB` for the 7 Mistral 5 templates).

const std = @import("std");
const ane = @import("ane_device.zig");

pub const TemplateEntry = struct {
    name: []const u8,
    M: u32,
    K: u32,
    N: u32,
    ping_pong: bool,
    sha256_prefix: [8]u8,
    bytes: []const u8,
};

pub const M256_K2048_N8192 = TemplateEntry{
    .name = "m256_k2048_n8192",
    .M = 256,
    .K = 2048,
    .N = 8192,
    .ping_pong = true,
    .sha256_prefix = .{ 0x26, 0x0b, 0x95, 0x28, 0x47, 0xc7, 0x2a, 0xe5 },
    .bytes = @embedFile("../../kernels/apple/anec/m256_k2048_n8192.anect"),
};
pub const M256_K1024_N8192 = TemplateEntry{
    .name = "m256_k1024_n8192",
    .M = 256,
    .K = 1024,
    .N = 8192,
    .ping_pong = true,
    .sha256_prefix = .{ 0x03, 0xa1, 0xad, 0xe0, 0x40, 0x54, 0x00, 0xf0 },
    .bytes = @embedFile("../../kernels/apple/anec/m256_k1024_n8192.anect"),
};
pub const M256_K2048_N4096 = TemplateEntry{
    .name = "m256_k2048_n4096",
    .M = 256,
    .K = 2048,
    .N = 4096,
    .ping_pong = false,
    .sha256_prefix = .{ 0x19, 0xf8, 0x65, 0xaa, 0x79, 0x3d, 0x7f, 0xef },
    .bytes = @embedFile("../../kernels/apple/anec/m256_k2048_n4096.anect"),
};
pub const M256_K1024_N4096 = TemplateEntry{
    .name = "m256_k1024_n4096",
    .M = 256,
    .K = 1024,
    .N = 4096,
    .ping_pong = false,
    .sha256_prefix = .{ 0xbd, 0x8f, 0x5b, 0xff, 0xba, 0xc6, 0xff, 0x93 },
    .bytes = @embedFile("../../kernels/apple/anec/m256_k1024_n4096.anect"),
};
pub const M256_K2048_N3072 = TemplateEntry{
    .name = "m256_k2048_n3072",
    .M = 256,
    .K = 2048,
    .N = 3072,
    .ping_pong = true,
    .sha256_prefix = .{ 0x14, 0x61, 0x60, 0x0c, 0xf8, 0x7d, 0xf4, 0x6b },
    .bytes = @embedFile("../../kernels/apple/anec/m256_k2048_n3072.anect"),
};
pub const M256_K2048_N2048 = TemplateEntry{
    .name = "m256_k2048_n2048",
    .M = 256,
    .K = 2048,
    .N = 2048,
    .ping_pong = false,
    .sha256_prefix = .{ 0x58, 0x1c, 0xe9, 0xc0, 0xd4, 0x4d, 0xd3, 0x0d },
    .bytes = @embedFile("../../kernels/apple/anec/m256_k2048_n2048.anect"),
};
pub const M256_K1024_N2048 = TemplateEntry{
    .name = "m256_k1024_n2048",
    .M = 256,
    .K = 1024,
    .N = 2048,
    .ping_pong = false,
    .sha256_prefix = .{ 0xa1, 0xb2, 0xda, 0x82, 0x7a, 0x0a, 0x11, 0x5f },
    .bytes = @embedFile("../../kernels/apple/anec/m256_k1024_n2048.anect"),
};
pub const M256_K2048_N1024 = TemplateEntry{
    .name = "m256_k2048_n1024",
    .M = 256,
    .K = 2048,
    .N = 1024,
    .ping_pong = false,
    .sha256_prefix = .{ 0x81, 0xa1, 0xd2, 0x6d, 0xf1, 0x7b, 0xd4, 0x6e },
    .bytes = @embedFile("../../kernels/apple/anec/m256_k2048_n1024.anect"),
};
pub const M256_K512_N2048 = TemplateEntry{
    .name = "m256_k512_n2048",
    .M = 256,
    .K = 512,
    .N = 2048,
    .ping_pong = false,
    .sha256_prefix = .{ 0x8a, 0xdd, 0xe9, 0x3c, 0xa3, 0x1f, 0x4f, 0xd3 },
    .bytes = @embedFile("../../kernels/apple/anec/m256_k512_n2048.anect"),
};
pub const M128_K2048_N8192 = TemplateEntry{
    .name = "m128_k2048_n8192",
    .M = 128,
    .K = 2048,
    .N = 8192,
    .ping_pong = false,
    .sha256_prefix = .{ 0x90, 0xff, 0xac, 0x1c, 0xd5, 0x3b, 0xfc, 0xa6 },
    .bytes = @embedFile("../../kernels/apple/anec/m128_k2048_n8192.anect"),
};
pub const M128_K4096_N2048 = TemplateEntry{
    .name = "m128_k4096_n2048",
    .M = 128,
    .K = 4096,
    .N = 2048,
    .ping_pong = false,
    .sha256_prefix = .{ 0x1e, 0x6a, 0xaf, 0xe5, 0x6d, 0xad, 0x24, 0x55 },
    .bytes = @embedFile("../../kernels/apple/anec/m128_k4096_n2048.anect"),
};

pub const ALL_TEMPLATES = [_]TemplateEntry{
    M256_K2048_N8192,
    M256_K1024_N8192,
    M256_K2048_N4096,
    M256_K1024_N4096,
    M256_K2048_N3072,
    M256_K2048_N2048,
    M256_K1024_N2048,
};

pub const QWEN4_TEMPLATES = [_]TemplateEntry{
    M256_K2048_N1024,
    M256_K512_N2048,
    M256_K2048_N4096,
    M128_K2048_N8192,
    M128_K4096_N2048,
};

pub fn validateEntry(entry: TemplateEntry) !struct { hdr: ane.AnecHeader, per_die_bytes: u64 } {
    if (entry.bytes.len < @sizeOf(ane.AnecHeader)) return error.InvalidAnec;
    var hdr: ane.AnecHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), entry.bytes[0..@sizeOf(ane.AnecHeader)]);

    if (hdr.tsk_size == 0 or hdr.td_count == 0 or hdr.td_size < 4 or (hdr.td_size & 3) != 0) return error.InvalidAnec;
    if (hdr.td_size > hdr.tsk_size or hdr.td_size > ane.ANE_PAGE_SIZE) return error.InvalidAnec;
    if (@sizeOf(ane.AnecHeader) + @as(usize, @intCast(hdr.tsk_size)) != entry.bytes.len) return error.InvalidAnec;

    const expected_krn: u64 = @as(u64, entry.K) * @as(u64, entry.N) * 2;
    if (hdr.krn_size != expected_krn) return error.InvalidAnec;
    if (hdr.n_inputs != 1 or hdr.n_outputs != 1) return error.InvalidAnec;
    if (hdr.tiles[0] == 0 or hdr.tiles[4] == 0 or hdr.tiles[5] == 0) return error.InvalidAnec;

    // Verify weight span fits inside channel 0 BO and is 16-byte aligned for BAR[1]
    const ch0_bytes: u64 = @as(u64, hdr.tiles[0]) << 14;
    const w_off: u64 = (hdr.tsk_size + 15) & ~@as(u64, 15);
    if (w_off + hdr.krn_size > ch0_bytes) return error.InvalidAnec;

    // Verify input/output channels cover M*K*2 and M*N*2
    const in_bytes: u64 = @as(u64, hdr.tiles[5]) << 14;
    const out_bytes: u64 = @as(u64, hdr.tiles[4]) << 14;
    if (in_bytes < @as(u64, entry.M) * @as(u64, entry.K) * 2) return error.InvalidAnec;
    if (out_bytes < @as(u64, entry.M) * @as(u64, entry.N) * 2) return error.InvalidAnec;

    // Verify pinned SHA-256 prefix
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(entry.bytes, &digest, .{});
    if (!std.mem.eql(u8, digest[0..8], &entry.sha256_prefix)) return error.InvalidAnec;

    var die_bytes: u64 = ane.ANE_PAGE_SIZE; // btsp BO
    for (0..ane.ANE_TILE_COUNT) |bdx| {
        if (hdr.tiles[bdx] != 0) die_bytes += @as(u64, hdr.tiles[bdx]) << 14;
    }
    if (entry.ping_pong) die_bytes += ch0_bytes;
    return .{ .hdr = hdr, .per_die_bytes = die_bytes };
}

/// Exact total UMA footprint (both dies combined) required by the 7-template Dual-ANE rig.
pub fn totalDualDieBytes() u64 {
    var per_die: u64 = 0;
    for (ALL_TEMPLATES) |e| {
        const v = validateEntry(e) catch unreachable;
        per_die += v.per_die_bytes;
    }
    return per_die * 2;
}

test "Embedded weightless H13 ANE templates pass offline header, bounds, SHA-256 & budget checks" {
    var per_die: u64 = 0;
    for (ALL_TEMPLATES) |e| {
        const v = try validateEntry(e);
        per_die += v.per_die_bytes;
    }
    // Per-die BO total must stay well below 200 MiB (actual: 184.3 MiB, << 4 GiB 32-bit DART IOVA)
    try std.testing.expect(per_die <= 190 * 1024 * 1024);
    try std.testing.expect(per_die >= 180 * 1024 * 1024);

    for (QWEN4_TEMPLATES) |e| {
        _ = try validateEntry(e);
    }
}
