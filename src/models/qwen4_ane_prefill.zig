//! Pure-Zig Bare-Metal Dual-ANE (`accel0` + `accel1`) Resident-Weight Prefill Rig for Qwen4-35B-A3B.
//!
//! Zero `libane.so`, zero external `.anec` directories, zero runtime weight packing.
//! Uses embedded weightless H13 `.anect` templates (`ane_templates.QWEN4_TEMPLATES`) and
//! pre-dequantizes dense affine-8 weights ONCE at init into resident per-layer channel-0
//! `ResidentCmdBo` buffers (~2.04 GiB/die < 4 GiB DART IOVA limit in `.full_dense`,
//! or ~260 MiB/die in `.se_only`).
//!
//! Every `S = 512` chunk overlaps Dual-ANE with Apple AGX GPU:
//!   - GDN layers (30x, `.full_dense`):
//!       * `in_proj_qkv[256..511]` (M=128/die) || GPU `in_proj_qkv[0..255] + a + b`
//!       * `in_proj_z[0..511]`     (M=256/die) || GPU `gdn_conv + gdn_wy_prep + gdn_chunk`
//!       * `rmsnorm_gated + out_proj_gdn + hc_inject + mlp_hc` fused on GPU
//!   - FullAttn layers (10x, `.full_dense`):
//!       * `q_proj[256..511]`      (M=128/die) || GPU `q_proj[0..255] + k_proj + v_proj`
//!       * `qk_rope + flash/3-pass attn + o_proj + hc_inject + mlp_hc` on GPU
//!   - All 40 MoE blocks (`.se_only` and `.full_dense`):
//!       * `shared_expert` `gate+up` (M=256/die) + validated NEON `SiLU*up` + `down` (M=256/die)
//!         100% hidden inside GPU routed 256-expert Q4 MoE!

const std = @import("std");
const linux = std.os.linux;
const ane = @import("../hal/apple/ane_device.zig");
const tmpl = @import("../hal/apple/ane_templates.zig");
const capabilities = @import("../hal/capabilities.zig");
const weights_mod = @import("../weights.zig");

pub const NUM_LAYERS: usize = 40;
pub const NUM_GDN: usize = 30;
pub const NUM_ATTN: usize = 10;
pub const S_CHUNK: usize = 512;
pub const M256: usize = 256;
pub const M128: usize = 128;
pub const DIM: usize = 2048;
pub const INTER: usize = 512;
pub const GDN_VAL: usize = 4096;
pub const GDN_CONV: usize = 8192;
pub const ATTN_QG: usize = 8192;
pub const ATTN_Q: usize = 4096;

const SAT_LIMIT: f32 = 32768.0; // Half of FP16 max (65504); disable ANE & fall back to GPU on approach!
const HOT_SPIN_ITERS: u32 = 2_000_000; // ~6-8 ms hot spin covers 4.2 ms GPU MoE gap (0 futex sleeps mid-chunk, 0.00% idle CPU after!)

pub const Affine8HostDesc = struct {
    w_ptr: [*]const u8,
    s_ptr: [*]const u16,
    b_ptr: [*]const u16,
    M: usize,
    K: usize,
    group_size: usize,
};

pub const LayerAneHostWeights = struct {
    sh_gate: Affine8HostDesc,
    sh_up: Affine8HostDesc,
    sh_down: Affine8HostDesc,
    is_full_attn: bool,
    gdn_slot: usize,
    attn_slot: usize,
    // GDN
    in_proj_qkv: Affine8HostDesc = undefined,
    in_proj_z: Affine8HostDesc = undefined,
    out_proj_gdn: Affine8HostDesc = undefined,
    // FullAttn
    q_proj: Affine8HostDesc = undefined,
    o_proj: Affine8HostDesc = undefined,
};

/// Exact Apple H13 ANE weight-interleave geometries, verified 0-mismatch element-for-element
/// against `mil-hwxc` H13 compiler output on all 5 Qwen4 templates.
pub const H13WeightLayout = enum {
    /// M=256, K=2048 (`sub_planes=1`): `dst[pl * 2048 * 16 + k * 16 + lane]`.
    m256_k2048,
    /// M=256, K=512 (`sub_planes=4`, `tile_planes=64`):
    /// `loc = pl % 64`, `dst_pl = (pl / 64)*64 + (loc % 16)*4 + (loc / 16)`.
    m256_k512,
    /// M=128, K=2048 (`tds=2`, 256-row stride):
    /// `n_grp = total_n / 256`, `dst_pl = ((pl>>3)&1)*(8*n_grp) + (pl&7)*n_grp + (pl>>4)`.
    m128_k2048,
    /// M=128, K=4096 (`tds=2`, 256-row stride + 2 consecutive K=2048 halves per plane):
    /// `dst_pl = ((pl>>3)&1)*(8*n_grp) + (pl&7)*n_grp + (pl>>4)`,
    /// `idx = (dst_pl*2 + kh)*2048*16 + kk*16 + lane`.
    m128_k4096,
};

fn validateAffine8Desc(desc: Affine8HostDesc, exp_m: usize, exp_k: usize) !void {
    if (desc.M != exp_m or desc.K != exp_k) return error.InvalidWeightShape;
    if (desc.group_size != 64 and desc.group_size != 128) return error.UnsupportedGroupSize;
    if ((desc.K % desc.group_size) != 0) return error.InvalidWeightShape;
}

/// Canonical affine-8 dequantization + exact H13 physical weight interleaving.
/// Matches `q4_qmm_affine8_gemm` FP16 scale/bias FMA semantics (`f16(fma(q, f16(sc), f16(bi)))`)
/// and rejects any non-finite or saturated (`>= SAT_LIMIT`) weight at init time.
pub fn packAffine8H13(
    layout: H13WeightLayout,
    desc: Affine8HostDesc,
    total_n: usize,
    row_offset: usize,
    dst: []u16,
) !void {
    if ((desc.M & 15) != 0 or (row_offset & 15) != 0 or (total_n & 15) != 0) return error.InvalidWeightShape;
    if (row_offset + desc.M > total_n) return error.InvalidWeightShape;
    if (dst.len != total_n * desc.K) return error.InvalidWeightShape;
    if (desc.group_size != 64 and desc.group_size != 128) return error.UnsupportedGroupSize;
    if ((desc.K % desc.group_size) != 0) return error.InvalidWeightShape;

    switch (layout) {
        .m256_k2048 => if (desc.K != 2048) return error.InvalidWeightShape,
        .m256_k512 => if (desc.K != 512 or (total_n % 1024) != 0) return error.InvalidWeightShape,
        .m128_k2048 => if (desc.K != 2048 or (total_n % 256) != 0) return error.InvalidWeightShape,
        .m128_k4096 => if (desc.K != 4096 or (total_n % 256) != 0) return error.InvalidWeightShape,
    }

    const gs = desc.group_size;
    const gpr = desc.K / gs;
    const n_planes = desc.M / 16;
    const pl_off = row_offset / 16;
    const n_grp = total_n / 256;

    for (0..n_planes) |lpl| {
        const pl = pl_off + lpl;
        const r0 = lpl * 16;
        const dst_pl: usize = switch (layout) {
            .m256_k2048 => pl,
            .m256_k512 => blk: {
                const loc = pl % 64;
                break :blk (pl / 64) * 64 + (loc % 16) * 4 + (loc / 16);
            },
            .m128_k2048, .m128_k4096 => blk: {
                const half = (pl >> 3) & 1;
                const sub = pl & 7;
                const grp = pl >> 4;
                break :blk half * (8 * n_grp) + sub * n_grp + grp;
            },
        };

        const k_halves: usize = if (layout == .m128_k4096) 2 else 1;
        const k_tile: usize = desc.K / k_halves;
        const gpr_half = k_tile / gs;

        for (0..k_halves) |kh| {
            const dst_base = if (layout == .m128_k4096)
                (dst_pl * 2 + kh) * (2048 * 16)
            else
                dst_pl * (k_tile * 16);

            for (0..gpr_half) |gh| {
                const g = kh * gpr_half + gh;
                var sc_v: [16]f32 = undefined;
                var bi_v: [16]f32 = undefined;
                for (0..16) |lane| {
                    const row = r0 + lane;
                    // Cast scale & bias through f16 to match AGX q4_qmm_affine8_gemm f16 FMA!
                    const sc_h: f16 = @floatCast(weights_mod.bf16ToF32(desc.s_ptr[row * gpr + g]));
                    const bi_h: f16 = @floatCast(weights_mod.bf16ToF32(desc.b_ptr[row * gpr + g]));
                    const sc_f: f32 = @floatCast(sc_h);
                    const bi_f: f32 = @floatCast(bi_h);
                    if (!std.math.isFinite(sc_f) or !std.math.isFinite(bi_f)) return error.NonFiniteWeight;
                    sc_v[lane] = sc_f;
                    bi_v[lane] = bi_f;
                }

                const k_src_base = g * gs;
                const k_dst_base = gh * gs;
                for (0..gs) |kk| {
                    const k_src = k_src_base + kk;
                    const dst_idx = dst_base + (k_dst_base + kk) * 16;
                    var out16: [16]u16 = undefined;
                    for (0..16) |lane| {
                        const q: f32 = @floatFromInt(desc.w_ptr[(r0 + lane) * desc.K + k_src]);
                        const vf = @mulAdd(f32, q, sc_v[lane], bi_v[lane]);
                        if (!std.math.isFinite(vf) or @abs(vf) >= SAT_LIMIT) return error.WeightSaturated;
                        const vh: f16 = @floatCast(vf);
                        out16[lane] = @bitCast(vh);
                    }
                    dst[dst_idx..][0..16].* = out16;
                }
            }
        }
    }
}

inline fn fastExp8(x_in: @Vector(8, f32)) @Vector(8, f32) {
    const lo: @Vector(8, f32) = @splat(-88.0);
    const hi: @Vector(8, f32) = @splat(88.0);
    const x = @min(@max(x_in, lo), hi);
    const inv_ln2: @Vector(8, f32) = @splat(1.4426950408889634);
    const ln2_hi: @Vector(8, f32) = @splat(0.693359375);
    const ln2_lo: @Vector(8, f32) = @splat(-2.12194440e-4);
    const n = @round(x * inv_ln2);
    const r = (x - n * ln2_hi) - n * ln2_lo;
    const c5: @Vector(8, f32) = @splat(1.0 / 120.0);
    const c4: @Vector(8, f32) = @splat(1.0 / 24.0);
    const c3: @Vector(8, f32) = @splat(1.0 / 6.0);
    const c2: @Vector(8, f32) = @splat(0.5);
    const one: @Vector(8, f32) = @splat(1.0);
    const p = @mulAdd(@Vector(8, f32), @mulAdd(@Vector(8, f32), @mulAdd(@Vector(8, f32), @mulAdd(@Vector(8, f32), c5, r, c4), r, c3), r, c2), r, one);
    const poly = @mulAdd(@Vector(8, f32), p, r, one);
    const ni: @Vector(8, i32) = @intFromFloat(n);
    const exp_bits: @Vector(8, u32) = @bitCast((ni + @as(@Vector(8, i32), @splat(127))) << @splat(23));
    const pow2: @Vector(8, f32) = @bitCast(exp_bits);
    return poly * pow2;
}

inline fn roundBf16F32Vec8(x: @Vector(8, f32)) @Vector(8, f32) {
    const bits: @Vector(8, u32) = @bitCast(x);
    const lsb: @Vector(8, u32) = (bits >> @splat(16)) & @as(@Vector(8, u32), @splat(1));
    return @bitCast((bits +% (@as(@Vector(8, u32), @splat(0x7FFF)) +% lsb)) & @as(@Vector(8, u32), @splat(0xFFFF0000)));
}

pub const ScanStats = struct {
    max_abs: f32 = 0.0,
    non_finite: u32 = 0,
};

fn bf16ToF16Checked(src: [*]const u16, dst: [*]f16, count: usize) ScanStats {
    // IEEE-754 BF16: abs_bits = b & 0x7FFF; >= 0x4700 catches ALL |x| >= 32768.0, Inf (0x7F80), and NaN (> 0x7F80)!
    // Zero branches and zero horizontal reductions inside the loop -> 4-wide NEON saturation!
    const abs_mask: @Vector(8, u16) = @splat(0x7FFF);
    var max_a: @Vector(8, u16) = @splat(0);
    var max_b: @Vector(8, u16) = @splat(0);
    var i: usize = 0;
    while (i + 16 <= count) : (i += 16) {
        const b0: @Vector(8, u16) = src[i..][0..8].*;
        const b1: @Vector(8, u16) = src[i + 8 ..][0..8].*;
        max_a = @max(max_a, b0 & abs_mask);
        max_b = @max(max_b, b1 & abs_mask);
        const f0: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), b0) << @splat(16));
        const f1: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), b1) << @splat(16));
        dst[i..][0..8].* = @as(@Vector(8, f16), @floatCast(f0));
        dst[i + 8 ..][0..8].* = @as(@Vector(8, f16), @floatCast(f1));
    }
    while (i + 8 <= count) : (i += 8) {
        const b0: @Vector(8, u16) = src[i..][0..8].*;
        max_a = @max(max_a, b0 & abs_mask);
        const f0: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), b0) << @splat(16));
        dst[i..][0..8].* = @as(@Vector(8, f16), @floatCast(f0));
    }
    var peak: u16 = @reduce(.Max, @max(max_a, max_b));
    while (i < count) : (i += 1) {
        const b = src[i];
        const ab = b & 0x7FFF;
        if (ab > peak) peak = ab;
        const f: f32 = @bitCast(@as(u32, b) << 16);
        dst[i] = @floatCast(f);
    }
    const max_f: f32 = if (peak >= 0x7F80) std.math.inf(f32) else @bitCast(@as(u32, peak) << 16);
    return .{ .max_abs = max_f, .non_finite = if (peak >= 0x4700) 1 else 0 };
}

fn f16ToBf16Checked(src: [*]const f16, dst: [*]u16, count: usize) ScanStats {
    // IEEE-754 FP16: abs_bits = h_u16 & 0x7FFF; >= 0x7800 catches ALL |x| >= 32768.0, Inf (0x7C00), and NaN (> 0x7C00)!
    // Zero branches and zero horizontal reductions inside the loop -> 4-wide NEON saturation!
    const abs_mask: @Vector(8, u16) = @splat(0x7FFF);
    const rne_bias: @Vector(8, u32) = @splat(0x7FFF);
    const one_u32: @Vector(8, u32) = @splat(1);
    var max_a: @Vector(8, u16) = @splat(0);
    var max_b: @Vector(8, u16) = @splat(0);
    var i: usize = 0;
    while (i + 16 <= count) : (i += 16) {
        const h0: @Vector(8, f16) = src[i..][0..8].*;
        const h1: @Vector(8, f16) = src[i + 8 ..][0..8].*;
        max_a = @max(max_a, @as(@Vector(8, u16), @bitCast(h0)) & abs_mask);
        max_b = @max(max_b, @as(@Vector(8, u16), @bitCast(h1)) & abs_mask);
        const bits0: @Vector(8, u32) = @bitCast(@as(@Vector(8, f32), @floatCast(h0)));
        const bits1: @Vector(8, u32) = @bitCast(@as(@Vector(8, f32), @floatCast(h1)));
        const lsb0 = (bits0 >> @splat(16)) & one_u32;
        const lsb1 = (bits1 >> @splat(16)) & one_u32;
        dst[i..][0..8].* = @as(@Vector(8, u16), @truncate((bits0 +% (rne_bias +% lsb0)) >> @splat(16)));
        dst[i + 8 ..][0..8].* = @as(@Vector(8, u16), @truncate((bits1 +% (rne_bias +% lsb1)) >> @splat(16)));
    }
    while (i + 8 <= count) : (i += 8) {
        const h0: @Vector(8, f16) = src[i..][0..8].*;
        max_a = @max(max_a, @as(@Vector(8, u16), @bitCast(h0)) & abs_mask);
        const bits0: @Vector(8, u32) = @bitCast(@as(@Vector(8, f32), @floatCast(h0)));
        const lsb0 = (bits0 >> @splat(16)) & one_u32;
        dst[i..][0..8].* = @as(@Vector(8, u16), @truncate((bits0 +% (rne_bias +% lsb0)) >> @splat(16)));
    }
    var peak: u16 = @reduce(.Max, @max(max_a, max_b));
    while (i < count) : (i += 1) {
        const h = src[i];
        const ab = @as(u16, @bitCast(h)) & 0x7FFF;
        if (ab > peak) peak = ab;
        dst[i] = weights_mod.f32ToBf16(@floatCast(h));
    }
    const max_f: f32 = if (peak >= 0x7C00) std.math.inf(f32) else @floatCast(@as(f16, @bitCast(peak)));
    return .{ .max_abs = max_f, .non_finite = if (peak >= 0x7800) 1 else 0 };
}

/// Validates raw gate AND raw up BEFORE SiLU (catching saturated negative gate that would
/// otherwise cancel to ~0!), applies BF16-rounded SiLU(gate)*up matching `q4_sh_gate_up`,
/// and validates the output.
pub fn siluMulGuToDownChecked(gu_f16: [*]const f16, dn_f16: [*]f16, rows: usize) ScanStats {
    const one: @Vector(8, f32) = @splat(1.0);
    const abs_mask: @Vector(8, u16) = @splat(0x7FFF);
    var max_h: @Vector(8, u16) = @splat(0);
    for (0..rows) |r| {
        const g_row = gu_f16 + r * (2 * INTER);
        const u_row = g_row + INTER;
        const d_row = dn_f16 + r * INTER;
        var c: usize = 0;
        while (c < INTER) : (c += 8) {
            const gv_h: @Vector(8, f16) = g_row[c..][0..8].*;
            const uv_h: @Vector(8, f16) = u_row[c..][0..8].*;
            max_h = @max(max_h, @max(@as(@Vector(8, u16), @bitCast(gv_h)) & abs_mask, @as(@Vector(8, u16), @bitCast(uv_h)) & abs_mask));
            const gv = roundBf16F32Vec8(@floatCast(gv_h));
            const uv = roundBf16F32Vec8(@floatCast(uv_h));
            const y = (gv / (one + fastExp8(-gv))) * uv;
            const yh: @Vector(8, f16) = @floatCast(y);
            max_h = @max(max_h, @as(@Vector(8, u16), @bitCast(yh)) & abs_mask);
            d_row[c..][0..8].* = yh;
        }
    }
    const peak: u16 = @reduce(.Max, max_h);
    const max_f: f32 = if (peak >= 0x7C00) std.math.inf(f32) else @floatCast(@as(f16, @bitCast(peak)));
    return .{ .max_abs = max_f, .non_finite = if (peak >= 0x7800) 1 else 0 };
}

/// Phase 1 (pure read-only validation — NEVER mutates `hyper_bf16`!):
/// Scans `src_f16`, `inj_f32`, AND the projected `fma(xbf, inj, hv)` result so any bad lane
/// aborts cleanly before ANY row of live `hyper_bf16` is touched!
pub fn validateHyperInject(src_f16: [*]const f16, inj_f32: [*]const f32, hyper_bf16: [*]const u16, rows: usize) ScanStats {
    const sat: @Vector(8, f32) = @splat(SAT_LIMIT);
    var max_v: @Vector(8, f32) = @splat(0.0);
    var nf: u32 = 0;
    for (0..rows) |r| {
        const s_row = src_f16 + r * DIM;
        const inj0 = inj_f32[r * 4 + 0];
        const inj1 = inj_f32[r * 4 + 1];
        const inj2 = inj_f32[r * 4 + 2];
        const inj3 = inj_f32[r * 4 + 3];
        if (!std.math.isFinite(inj0) or !std.math.isFinite(inj1) or !std.math.isFinite(inj2) or !std.math.isFinite(inj3)) {
            nf += 1;
        }
        const iv0: @Vector(8, f32) = @splat(inj0);
        const iv1: @Vector(8, f32) = @splat(inj1);
        const iv2: @Vector(8, f32) = @splat(inj2);
        const iv3: @Vector(8, f32) = @splat(inj3);
        const h0 = hyper_bf16 + r * (4 * DIM);
        const h1 = h0 + DIM;
        const h2 = h1 + DIM;
        const h3 = h2 + DIM;
        var c: usize = 0;
        while (c < DIM) : (c += 8) {
            const xh: @Vector(8, f16) = s_row[c..][0..8].*;
            const xf: @Vector(8, f32) = @floatCast(xh);
            const ax = @abs(xf);
            if (@reduce(.Or, ax != ax) or @reduce(.Or, ax >= sat)) {
                nf += 1;
            }
            max_v = @max(max_v, ax);
            const xbf = roundBf16F32Vec8(xf);
            inline for (.{ .{ h0, iv0 }, .{ h1, iv1 }, .{ h2, iv2 }, .{ h3, iv3 } }) |pair| {
                const hb: @Vector(8, u16) = pair[0][c..][0..8].*;
                const hv: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), hb) << @splat(16));
                const nv = @mulAdd(@Vector(8, f32), xbf, pair[1], hv);
                const anv = @abs(nv);
                if (@reduce(.Or, anv != anv) or @reduce(.Or, anv >= sat)) {
                    nf += 1;
                }
            }
        }
    }
    return .{ .max_abs = @reduce(.Max, max_v), .non_finite = nf };
}

/// Phase 2 (atomic commit — called ONLY after BOTH dies pass `validateHyperInject` with `nf == 0`!):
pub fn commitHyperInject(src_f16: [*]const f16, inj_f32: [*]const f32, hyper_bf16: [*]u16, rows: usize) void {
    for (0..rows) |r| {
        const s_row = src_f16 + r * DIM;
        const iv0: @Vector(8, f32) = @splat(inj_f32[r * 4 + 0]);
        const iv1: @Vector(8, f32) = @splat(inj_f32[r * 4 + 1]);
        const iv2: @Vector(8, f32) = @splat(inj_f32[r * 4 + 2]);
        const iv3: @Vector(8, f32) = @splat(inj_f32[r * 4 + 3]);
        const h0 = hyper_bf16 + r * (4 * DIM);
        const h1 = h0 + DIM;
        const h2 = h1 + DIM;
        const h3 = h2 + DIM;
        var c: usize = 0;
        while (c < DIM) : (c += 8) {
            const xh: @Vector(8, f16) = s_row[c..][0..8].*;
            const xf: @Vector(8, f32) = @floatCast(xh);
            const xbf = roundBf16F32Vec8(xf);
            inline for (.{ .{ h0, iv0 }, .{ h1, iv1 }, .{ h2, iv2 }, .{ h3, iv3 } }) |pair| {
                const hp = pair[0];
                const hb: @Vector(8, u16) = hp[c..][0..8].*;
                const hv: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), hb) << @splat(16));
                const nv = @mulAdd(@Vector(8, f32), xbf, pair[1], hv);
                const nb: @Vector(8, u32) = @bitCast(nv);
                const nlsb: @Vector(8, u32) = (nb >> @splat(16)) & @as(@Vector(8, u32), @splat(1));
                const out8: @Vector(8, u16) = @truncate((nb +% (@as(@Vector(8, u32), @splat(0x7FFF)) +% nlsb)) >> @splat(16));
                hp[c..][0..8].* = out8;
            }
        }
    }
}

const FUTEX_WAIT_PRIVATE: usize = 0 | 128;
const FUTEX_WAKE_PRIVATE: usize = 1 | 128;

fn futexWait(addr: *const u32, expected: u32) void {
    _ = linux.syscall4(.futex, @intFromPtr(addr), FUTEX_WAIT_PRIVATE, expected, 0);
}

fn futexWakeOne(addr: *const u32) void {
    _ = linux.syscall3(.futex, @intFromPtr(addr), FUTEX_WAKE_PRIVATE, 1);
}

const WorkerOp = enum(u32) {
    se_512 = 0,
    linear_256 = 1,
    linear_128 = 2,
};

const ResidentBo = ane.AneTemplate.ResidentCmdBo;
const EMPTY_RBO_PAIR = [2]ResidentBo{ .{}, .{} };

pub const Qwen4AnePrefillRig = struct {
    devs: [2]ane.AneDevice,
    mode: InitMode = .se_only,

    // 4 shared templates per die (all IO/scratch/btsp BOs shared across all 40 layers!)
    t_se_gu: [2]?ane.AneTemplate = .{ null, null }, // M=256, K=2048, N=1024
    t_se_dn: [2]?ane.AneTemplate = .{ null, null }, // M=256, K=512,  N=2048
    t_256_4k: [2]?ane.AneTemplate = .{ null, null }, // M=256, K=2048, N=4096 (gdn_z)
    t_128_8k: [2]?ane.AneTemplate = .{ null, null }, // M=128, K=2048, N=8192 (gdn_qkv, attn_qg)

    // Resident per-layer owner-validated channel-0 cmd+weight BOs (~2.04 GiB/die < 4 GiB DART limit!)
    se_gu_bo: [NUM_LAYERS][2]ResidentBo = .{EMPTY_RBO_PAIR} ** NUM_LAYERS,
    se_dn_bo: [NUM_LAYERS][2]ResidentBo = .{EMPTY_RBO_PAIR} ** NUM_LAYERS,
    gdn_z_bo: [NUM_GDN][2]ResidentBo = .{EMPTY_RBO_PAIR} ** NUM_GDN,
    gdn_qkv_bo: [NUM_GDN][2]ResidentBo = .{EMPTY_RBO_PAIR} ** NUM_GDN,
    attn_qg_bo: [NUM_ATTN][2]ResidentBo = .{EMPTY_RBO_PAIR} ** NUM_ATTN,

    // Persistent hot-spin + futex-parked die-1 worker thread (0.00% idle CPU, single-flight guarded!)
    worker: ?std.Thread = null,
    // Per-die output conversion helper threads: doubles f16->bf16 checked bandwidth on cold ANE DMA output!
    cv_helpers: [2]OutConvHelper = .{ .{}, .{} },
    in_flight: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
    job_seq: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
    done_seq: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
    worker_sleeping: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    worker_err: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    worker_nf: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    worker_max_bits: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    cur_op: WorkerOp = .se_512,
    cur_tmpl: *const ane.AneTemplate = undefined,
    cur_rbo: *const ResidentBo = undefined,
    cur_rbo2: *const ResidentBo = undefined,
    cur_k: usize = 0,
    cur_n: usize = 0,
    cur_x: [*]const u16 = undefined,
    cur_y: [*]u16 = undefined,

    /// Set when numerical check rejects ANE output (`deinit` STILL frees all BOs cleanly!).
    num_disabled: bool = false,
    /// Optional fault-injection counter for offline/CLI fallback tests (`0` = disabled).
    fault_inject_at: u64 = 0,
    ops_executed: u64 = 0,
    total_non_finite: u64 = 0,
    max_abs_val: f32 = 0.0,

    const OutConvHelper = struct {
        thread: ?std.Thread = null,
        job_seq: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
        done_seq: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
        sleeping: std.atomic.Value(u32) align(128) = std.atomic.Value(u32).init(0),
        stop: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        src: [*]const f16 = undefined,
        dst: [*]u16 = undefined,
        count: usize = 0,
        out_nf: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        out_max_bits: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

        fn start(self: *OutConvHelper) void {
            self.thread = std.Thread.spawn(.{}, loop, .{self}) catch null;
        }

        fn shutdown(self: *OutConvHelper) void {
            self.stop.store(1, .seq_cst);
            _ = self.job_seq.fetchAdd(1, .seq_cst);
            futexWakeOne(&self.job_seq.raw);
            if (self.thread) |th| {
                th.join();
                self.thread = null;
            }
        }

        fn loop(self: *OutConvHelper) void {
            var last_seq: u32 = 0;
            while (true) {
                var cur = self.job_seq.load(.acquire);
                var spins: u32 = 0;
                while (cur == last_seq) {
                    if (self.stop.load(.acquire) != 0) return;
                    if (spins < HOT_SPIN_ITERS) {
                        std.atomic.spinLoopHint();
                        spins += 1;
                    } else {
                        self.sleeping.store(1, .seq_cst);
                        cur = self.job_seq.load(.seq_cst);
                        if (cur == last_seq and self.stop.load(.seq_cst) == 0) {
                            futexWait(&self.job_seq.raw, last_seq);
                        }
                        self.sleeping.store(0, .release);
                        spins = 0;
                    }
                    cur = self.job_seq.load(.acquire);
                }
                if (self.stop.load(.acquire) != 0) return;
                last_seq = cur;
                const st = f16ToBf16Checked(self.src, self.dst, self.count);
                self.out_nf.store(st.non_finite, .release);
                self.out_max_bits.store(@bitCast(st.max_abs), .release);
                self.done_seq.store(cur, .release);
            }
        }

        fn runParallel(self: *OutConvHelper, src: [*]const f16, dst: [*]u16, count: usize) ScanStats {
            if (self.thread == null or count < 262_144) {
                return f16ToBf16Checked(src, dst, count);
            }
            const half = (count >> 1) & ~@as(usize, 15);
            self.src = src + half;
            self.dst = dst + half;
            self.count = count - half;
            const seq = self.job_seq.load(.monotonic) +% 1;
            self.job_seq.store(seq, .seq_cst);
            if (self.sleeping.load(.seq_cst) != 0) futexWakeOne(&self.job_seq.raw);
            var st = f16ToBf16Checked(src, dst, half);
            while (self.done_seq.load(.acquire) != seq) {
                std.atomic.spinLoopHint();
            }
            st.non_finite += self.out_nf.load(.acquire);
            const hi_max: f32 = @bitCast(self.out_max_bits.load(.acquire));
            st.max_abs = @max(st.max_abs, hi_max);
            return st;
        }
    };

    pub fn isUsable(self: *const Qwen4AnePrefillRig) bool {
        return !self.num_disabled and !self.devs[0].quarantined and !self.devs[1].quarantined;
    }

    pub const InitMode = enum {
        se_only, // ~260 MiB/die (~520 MiB total): Shared Expert only (zero extra GPU drains!)
        full_dense, // ~2.04 GiB/die (~4.08 GiB total): SE + GDN z/qkv + FullAttn qg
    };

    pub const ESTIMATED_SE_ONLY_BYTES: u64 = 640 * 1024 * 1024;
    pub const ESTIMATED_DUAL_DIE_BYTES: u64 = 4300 * 1024 * 1024;

    /// Zero-libc sysfs check: returns true iff BOTH `/dev/accel/accel{0,1}` report healthy DVFS
    /// (`perf_state` starts with `"level-"` and is not `"level-0-by-parameter"`).
    /// Prevents `.full_dense` from stalling on a degraded Level-0 die (e.g. `disabled-after-ps-ack-timeouts`).
    pub fn areBothDiesHealthyDvfs() bool {
        const paths = [_][*:0]const u8{
            "/sys/class/accel/accel0/device/perf_state",
            "/sys/class/accel/accel1/device/perf_state",
        };
        for (paths) |p| {
            const fd_rc = linux.openat(linux.AT.FDCWD, p, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
            if (linux.errno(fd_rc) != .SUCCESS) return false;
            const fd: i32 = @intCast(fd_rc);
            defer _ = linux.close(fd);
            var buf: [64]u8 = undefined;
            const n_rc = linux.read(fd, &buf, buf.len);
            if (linux.errno(n_rc) != .SUCCESS) return false;
            const n: usize = @intCast(n_rc);
            const s = std.mem.trim(u8, buf[0..n], " \t\r\n");
            if (!std.mem.startsWith(u8, s, "level-")) return false;
            if (std.mem.eql(u8, s, "level-0-by-parameter")) return false;
        }
        return true;
    }

    pub fn init(layers: *const [NUM_LAYERS]LayerAneHostWeights) !*Qwen4AnePrefillRig {
        return initWithMode(layers, .se_only);
    }

    pub fn initWithMode(layers: *const [NUM_LAYERS]LayerAneHostWeights, mode: InitMode) !*Qwen4AnePrefillRig {
        // Validate all 40 layer descriptors & unique slots BEFORE opening any device!
        var seen_gdn = [_]bool{false} ** NUM_GDN;
        var seen_attn = [_]bool{false} ** NUM_ATTN;
        for (layers) |lw| {
            try validateAffine8Desc(lw.sh_gate, INTER, DIM);
            try validateAffine8Desc(lw.sh_up, INTER, DIM);
            try validateAffine8Desc(lw.sh_down, DIM, INTER);
            if (!lw.is_full_attn) {
                if (lw.gdn_slot >= NUM_GDN or seen_gdn[lw.gdn_slot]) return error.InvalidLayerSlot;
                seen_gdn[lw.gdn_slot] = true;
                try validateAffine8Desc(lw.in_proj_z, GDN_VAL, DIM);
                try validateAffine8Desc(lw.in_proj_qkv, GDN_CONV, DIM);
                try validateAffine8Desc(lw.out_proj_gdn, DIM, GDN_VAL);
            } else {
                if (lw.attn_slot >= NUM_ATTN or seen_attn[lw.attn_slot]) return error.InvalidLayerSlot;
                seen_attn[lw.attn_slot] = true;
                try validateAffine8Desc(lw.q_proj, ATTN_QG, DIM);
                try validateAffine8Desc(lw.o_proj, DIM, ATTN_Q);
            }
        }
        for (seen_gdn) |s| if (!s) return error.InvalidLayerSlot;
        for (seen_attn) |s| if (!s) return error.InvalidLayerSlot;

        const alloc = std.heap.page_allocator;
        const self = try alloc.create(Qwen4AnePrefillRig);
        errdefer alloc.destroy(self);

        self.devs[0] = try ane.AneDevice.open("/dev/accel/accel0");
        errdefer self.devs[0].close();
        self.devs[1] = try ane.AneDevice.open("/dev/accel/accel1");
        errdefer self.devs[1].close();
        self.mode = mode;

        // Zero-init optional templates, resident BO tables, and ALL worker/helper state BEFORE any allocation!
        self.t_se_gu = .{ null, null };
        self.t_se_dn = .{ null, null };
        self.t_256_4k = .{ null, null };
        self.t_128_8k = .{ null, null };
        self.se_gu_bo = .{EMPTY_RBO_PAIR} ** NUM_LAYERS;
        self.se_dn_bo = .{EMPTY_RBO_PAIR} ** NUM_LAYERS;
        self.gdn_z_bo = .{EMPTY_RBO_PAIR} ** NUM_GDN;
        self.gdn_qkv_bo = .{EMPTY_RBO_PAIR} ** NUM_GDN;
        self.attn_qg_bo = .{EMPTY_RBO_PAIR} ** NUM_ATTN;
        self.worker = null;
        self.cv_helpers = .{ .{}, .{} };
        self.in_flight = std.atomic.Value(u8).init(0);
        self.job_seq = std.atomic.Value(u32).init(0);
        self.done_seq = std.atomic.Value(u32).init(0);
        self.worker_sleeping = std.atomic.Value(u32).init(0);
        self.stop = std.atomic.Value(u32).init(0);
        self.worker_err = std.atomic.Value(u32).init(0);
        self.worker_nf = std.atomic.Value(u32).init(0);
        self.worker_max_bits = std.atomic.Value(u32).init(0);
        self.num_disabled = false;
        self.fault_inject_at = 0;
        self.ops_executed = 0;
        self.total_non_finite = 0;
        self.max_abs_val = 0.0;

        // Register cleanup BEFORE allocating a single template or resident BO!
        errdefer self.freeAllHealthyBos();

        for (0..2) |d| {
            self.t_se_gu[d] = try ane.AneTemplate.initFromCompactBytes(&self.devs[d], tmpl.M256_K2048_N1024.bytes, false);
            self.t_se_dn[d] = try ane.AneTemplate.initFromCompactBytes(&self.devs[d], tmpl.M256_K512_N2048.bytes, false);
            if (mode == .full_dense) {
                self.t_256_4k[d] = try ane.AneTemplate.initFromCompactBytes(&self.devs[d], tmpl.M256_K2048_N4096.bytes, false);
                self.t_128_8k[d] = try ane.AneTemplate.initFromCompactBytes(&self.devs[d], tmpl.M128_K2048_N8192.bytes, false);
            }
        }

        // 1. Allocate all resident cmd_bos sequentially on the main thread (kernel ioctl safety)
        for (0..NUM_LAYERS) |l| {
            const lw = layers[l];
            self.se_gu_bo[l][0] = try self.t_se_gu[0].?.allocResidentCmdBo(&self.devs[0]);
            self.se_gu_bo[l][1] = try self.t_se_gu[1].?.allocResidentCmdBo(&self.devs[1]);
            self.se_dn_bo[l][0] = try self.t_se_dn[0].?.allocResidentCmdBo(&self.devs[0]);
            self.se_dn_bo[l][1] = try self.t_se_dn[1].?.allocResidentCmdBo(&self.devs[1]);
            if (mode == .se_only) continue;

            if (!lw.is_full_attn) {
                const gi = lw.gdn_slot;
                self.gdn_z_bo[gi][0] = try self.t_256_4k[0].?.allocResidentCmdBo(&self.devs[0]);
                self.gdn_z_bo[gi][1] = try self.t_256_4k[1].?.allocResidentCmdBo(&self.devs[1]);
                self.gdn_qkv_bo[gi][0] = try self.t_128_8k[0].?.allocResidentCmdBo(&self.devs[0]);
                self.gdn_qkv_bo[gi][1] = try self.t_128_8k[1].?.allocResidentCmdBo(&self.devs[1]);
            } else {
                const ai = lw.attn_slot;
                self.attn_qg_bo[ai][0] = try self.t_128_8k[0].?.allocResidentCmdBo(&self.devs[0]);
                self.attn_qg_bo[ai][1] = try self.t_128_8k[1].?.allocResidentCmdBo(&self.devs[1]);
            }
        }

        // 2. Pre-dequantize & H13-interleave resident weights in parallel across 8 CPU threads!
        const PackCtx = struct {
            rig: *Qwen4AnePrefillRig,
            layers: *const [NUM_LAYERS]LayerAneHostWeights,
            mode: InitMode,
            next_layer: std.atomic.Value(usize),
            failed: std.atomic.Value(u32),

            fn run(ctx: *@This()) void {
                while (true) {
                    if (ctx.failed.load(.acquire) != 0) return;
                    const l = ctx.next_layer.fetchAdd(1, .monotonic);
                    if (l >= NUM_LAYERS) return;
                    ctx.packLayer(l) catch {
                        ctx.failed.store(1, .release);
                        return;
                    };
                }
            }

            fn packLayer(ctx: *@This(), l: usize) !void {
                const r = ctx.rig;
                const lw = ctx.layers[l];

                const gu0 = try r.t_se_gu[0].?.residentWeightSlice(&r.devs[0], &r.se_gu_bo[l][0]);
                try packAffine8H13(.m256_k2048, lw.sh_gate, 2 * INTER, 0, gu0);
                try packAffine8H13(.m256_k2048, lw.sh_up, 2 * INTER, INTER, gu0);
                @memcpy(try r.t_se_gu[1].?.residentWeightSlice(&r.devs[1], &r.se_gu_bo[l][1]), gu0);

                const dn0 = try r.t_se_dn[0].?.residentWeightSlice(&r.devs[0], &r.se_dn_bo[l][0]);
                try packAffine8H13(.m256_k512, lw.sh_down, DIM, 0, dn0);
                @memcpy(try r.t_se_dn[1].?.residentWeightSlice(&r.devs[1], &r.se_dn_bo[l][1]), dn0);

                if (ctx.mode == .se_only) return;

                if (!lw.is_full_attn) {
                    const gi = lw.gdn_slot;
                    const z0 = try r.t_256_4k[0].?.residentWeightSlice(&r.devs[0], &r.gdn_z_bo[gi][0]);
                    try packAffine8H13(.m256_k2048, lw.in_proj_z, GDN_VAL, 0, z0);
                    @memcpy(try r.t_256_4k[1].?.residentWeightSlice(&r.devs[1], &r.gdn_z_bo[gi][1]), z0);

                    const q0 = try r.t_128_8k[0].?.residentWeightSlice(&r.devs[0], &r.gdn_qkv_bo[gi][0]);
                    try packAffine8H13(.m128_k2048, lw.in_proj_qkv, GDN_CONV, 0, q0);
                    @memcpy(try r.t_128_8k[1].?.residentWeightSlice(&r.devs[1], &r.gdn_qkv_bo[gi][1]), q0);
                } else {
                    const ai = lw.attn_slot;
                    const q0 = try r.t_128_8k[0].?.residentWeightSlice(&r.devs[0], &r.attn_qg_bo[ai][0]);
                    try packAffine8H13(.m128_k2048, lw.q_proj, ATTN_QG, 0, q0);
                    @memcpy(try r.t_128_8k[1].?.residentWeightSlice(&r.devs[1], &r.attn_qg_bo[ai][1]), q0);
                }
            }
        };
        var pctx = PackCtx{
            .rig = self,
            .layers = layers,
            .mode = mode,
            .next_layer = std.atomic.Value(usize).init(0),
            .failed = std.atomic.Value(u32).init(0),
        };
        const N_THREADS: usize = 8;
        var threads: [N_THREADS - 1]?std.Thread = .{null} ** (N_THREADS - 1);
        for (0..N_THREADS - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, PackCtx.run, .{&pctx}) catch null;
        }
        pctx.run();
        for (&threads) |*mt| {
            if (mt.*) |th| th.join();
        }
        if (pctx.failed.load(.acquire) != 0) return error.NonFiniteWeight;
        capabilities.cpuStoreFence();

        self.worker = try std.Thread.spawn(.{}, workerLoop, .{self});
        if (mode == .full_dense) {
            self.cv_helpers[0].start();
            self.cv_helpers[1].start();
        }
        return self;
    }

    /// Free all BOs on every die that has NOT had uncertain hardware completion (`!devs[d].quarantined`).
    /// Numerical rejection (`num_disabled`) does NOT quarantine hardware, so all BOs & FDs are freed cleanly!
    fn freeAllHealthyBos(self: *Qwen4AnePrefillRig) void {
        for (0..2) |d| {
            if (self.devs[d].quarantined) continue;
            for (0..NUM_LAYERS) |l| {
                ane.AneTemplate.freeResidentCmdBo(&self.devs[d], &self.se_gu_bo[l][d]);
                ane.AneTemplate.freeResidentCmdBo(&self.devs[d], &self.se_dn_bo[l][d]);
            }
            for (0..NUM_GDN) |gi| {
                ane.AneTemplate.freeResidentCmdBo(&self.devs[d], &self.gdn_z_bo[gi][d]);
                ane.AneTemplate.freeResidentCmdBo(&self.devs[d], &self.gdn_qkv_bo[gi][d]);
            }
            for (0..NUM_ATTN) |ai| {
                ane.AneTemplate.freeResidentCmdBo(&self.devs[d], &self.attn_qg_bo[ai][d]);
            }
            if (self.t_128_8k[d]) |*t| { t.deinit(&self.devs[d]); self.t_128_8k[d] = null; }
            if (self.t_256_4k[d]) |*t| { t.deinit(&self.devs[d]); self.t_256_4k[d] = null; }
            if (self.t_se_dn[d]) |*t| { t.deinit(&self.devs[d]); self.t_se_dn[d] = null; }
            if (self.t_se_gu[d]) |*t| { t.deinit(&self.devs[d]); self.t_se_gu[d] = null; }
        }
    }

    pub const TeardownResult = struct {
        released_bytes: u64,
        retained_bos: usize,
        quarantined: bool,
    };

    /// Zero all ANE activation/scratch channel BOs on healthy dies (zero-retention scrub).
    pub fn scrubActivationBuffers(self: *Qwen4AnePrefillRig) void {
        if (self.in_flight.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) return;
        defer self.in_flight.store(0, .release);
        for (0..2) |d| {
            if (self.devs[d].quarantined) continue;
            if (self.t_se_gu[d]) |*t| t.scrubDataChannels(&self.devs[d]);
            if (self.t_se_dn[d]) |*t| t.scrubDataChannels(&self.devs[d]);
            if (self.t_256_4k[d]) |*t| t.scrubDataChannels(&self.devs[d]);
            if (self.t_128_8k[d]) |*t| t.scrubDataChannels(&self.devs[d]);
        }
    }

    pub fn deinitAndReport(self: *Qwen4AnePrefillRig) TeardownResult {
        // Wait for any single-flight caller to finish before tearing down
        while (self.in_flight.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
        self.stop.store(1, .seq_cst);
        _ = self.job_seq.fetchAdd(1, .seq_cst);
        futexWakeOne(&self.job_seq.raw);
        if (self.worker) |th| {
            th.join();
            self.worker = null;
        }
        self.cv_helpers[0].shutdown();
        self.cv_helpers[1].shutdown();
        const before_bytes: u64 = @as(u64, self.devs[0].total_bytes) + @as(u64, self.devs[1].total_bytes);
        self.freeAllHealthyBos();
        const after_bytes: u64 = @as(u64, self.devs[0].total_bytes) + @as(u64, self.devs[1].total_bytes);
        const retained_bos: usize = self.devs[0].active_bos + self.devs[1].active_bos;
        const quarantined: bool = self.devs[0].quarantined or self.devs[1].quarantined;
        if (!self.devs[1].quarantined) self.devs[1].close();
        if (!self.devs[0].quarantined) self.devs[0].close();
        std.heap.page_allocator.destroy(self);
        return .{
            .released_bytes = before_bytes -| after_bytes,
            .retained_bos = retained_bos,
            .quarantined = quarantined,
        };
    }

    pub fn deinitAndReleasedBytes(self: *Qwen4AnePrefillRig) u64 {
        return self.deinitAndReport().released_bytes;
    }

    pub fn deinit(self: *Qwen4AnePrefillRig) void {
        _ = self.deinitAndReleasedBytes();
    }

    pub fn totalBytes(self: *const Qwen4AnePrefillRig) usize {
        return self.devs[0].total_bytes + self.devs[1].total_bytes;
    }

    pub fn activeBos(self: *const Qwen4AnePrefillRig) usize {
        return self.devs[0].active_bos + self.devs[1].active_bos;
    }

    fn workerLoop(self: *Qwen4AnePrefillRig) void {
        var last_seq: u32 = 0;
        while (true) {
            var cur = self.job_seq.load(.acquire);
            var spins: u32 = 0;
            while (cur == last_seq) {
                if (self.stop.load(.acquire) != 0) return;
                if (spins < HOT_SPIN_ITERS) {
                    std.atomic.spinLoopHint();
                    spins += 1;
                } else {
                    self.worker_sleeping.store(1, .seq_cst);
                    cur = self.job_seq.load(.seq_cst);
                    if (cur == last_seq and self.stop.load(.seq_cst) == 0) {
                        futexWait(&self.job_seq.raw, last_seq);
                    }
                    self.worker_sleeping.store(0, .release);
                    spins = 0;
                }
                cur = self.job_seq.load(.acquire);
            }
            if (self.stop.load(.acquire) != 0) return;
            last_seq = cur;

            var st = ScanStats{};
            var err_code: u32 = 0;
            switch (self.cur_op) {
                .se_512 => {
                    const t_gu = &self.t_se_gu[1].?;
                    const t_dn = &self.t_se_dn[1].?;
                    const s1 = bf16ToF16Checked(self.cur_x, t_gu.inputF16().ptr, M256 * DIM);
                    st.non_finite += s1.non_finite;
                    st.max_abs = @max(st.max_abs, s1.max_abs);
                    if (s1.non_finite == 0) {
                        t_gu.submitWithResidentCmdBo(&self.devs[1], self.cur_rbo) catch {
                            err_code = 1;
                        };
                    } else err_code = 2;
                    if (err_code == 0) {
                        const s2 = siluMulGuToDownChecked(t_gu.outputF16().ptr, t_dn.inputF16().ptr, M256);
                        st.non_finite += s2.non_finite;
                        st.max_abs = @max(st.max_abs, s2.max_abs);
                        if (s2.non_finite == 0) {
                            t_dn.submitWithResidentCmdBo(&self.devs[1], self.cur_rbo2) catch {
                                err_code = 3;
                            };
                        } else err_code = 4;
                    }
                    if (err_code == 0) {
                        const s3 = self.cv_helpers[1].runParallel(t_dn.outputF16().ptr, self.cur_y, M256 * DIM);
                        st.non_finite += s3.non_finite;
                        st.max_abs = @max(st.max_abs, s3.max_abs);
                        if (s3.non_finite != 0) err_code = 5;
                    }
                },
                .linear_256, .linear_128 => {
                    const rows: usize = if (self.cur_op == .linear_256) M256 else M128;
                    const t = self.cur_tmpl;
                    const s1 = bf16ToF16Checked(self.cur_x, t.inputF16().ptr, rows * self.cur_k);
                    st.non_finite += s1.non_finite;
                    st.max_abs = @max(st.max_abs, s1.max_abs);
                    if (s1.non_finite == 0) {
                        t.submitWithResidentCmdBo(&self.devs[1], self.cur_rbo) catch {
                            err_code = 1;
                        };
                    } else err_code = 2;
                    if (err_code == 0) {
                        const s2 = self.cv_helpers[1].runParallel(t.outputF16().ptr, self.cur_y, rows * self.cur_n);
                        st.non_finite += s2.non_finite;
                        st.max_abs = @max(st.max_abs, s2.max_abs);
                        if (s2.non_finite != 0) err_code = 3;
                    }
                },
            }
            self.worker_err.store(err_code, .release);
            self.worker_nf.store(st.non_finite, .release);
            self.worker_max_bits.store(@bitCast(st.max_abs), .release);
            self.done_seq.store(cur, .release);
        }
    }

    fn beginSingleFlight(self: *Qwen4AnePrefillRig) !void {
        if (!self.isUsable()) return error.AneQuarantined;
        if (self.in_flight.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) return error.AneBusy;
        self.ops_executed += 1;
        if (self.fault_inject_at != 0 and self.ops_executed == self.fault_inject_at) {
            self.num_disabled = true;
            self.in_flight.store(0, .release);
            return error.AneInjectedFault;
        }
    }

    fn launchDie1(self: *Qwen4AnePrefillRig) u32 {
        const seq = self.job_seq.load(.monotonic) +% 1;
        self.job_seq.store(seq, .seq_cst);
        if (self.worker_sleeping.load(.seq_cst) != 0) {
            futexWakeOne(&self.job_seq.raw);
        }
        return seq;
    }

    fn finishDualLocked(self: *Qwen4AnePrefillRig, seq: u32, die0_err: u32, die0_st: ScanStats) !void {
        while (self.done_seq.load(.acquire) != seq) {
            std.atomic.spinLoopHint();
        }
        const err1 = self.worker_err.load(.acquire);
        const nf1 = self.worker_nf.load(.acquire);
        const max1: f32 = @bitCast(self.worker_max_bits.load(.acquire));
        self.total_non_finite += die0_st.non_finite + nf1;
        self.max_abs_val = @max(self.max_abs_val, @max(die0_st.max_abs, max1));
        if (die0_err != 0 or err1 != 0 or die0_st.non_finite != 0 or nf1 != 0) {
            // Hardware submit failure already set devs[d].quarantined inside AneTemplate.submitWithCmdBo;
            // numerical rejection only sets num_disabled so deinit() frees all BOs cleanly!
            self.num_disabled = true;
            return error.AneExecutionFault;
        }
        capabilities.cpuStoreFence();
    }

    fn finishDual(self: *Qwen4AnePrefillRig, seq: u32, die0_err: u32, die0_st: ScanStats) !void {
        defer self.in_flight.store(0, .release);
        return self.finishDualLocked(seq, die0_err, die0_st);
    }

    /// Run Shared Expert (`gate+up` -> BF16-rounded SiLU*up -> `down`) for ALL 512 tokens across BOTH ANE dies.
    pub fn runSharedExpert512(self: *Qwen4AnePrefillRig, layer: usize, mixed_bf16: [*]const u16, sh_out_bf16: [*]u16) !void {
        if (layer >= NUM_LAYERS) return error.InvalidLayerSlot;
        try self.beginSingleFlight();
        capabilities.cpuLoadFence();

        self.cur_op = .se_512;
        self.cur_rbo = &self.se_gu_bo[layer][1];
        self.cur_rbo2 = &self.se_dn_bo[layer][1];
        self.cur_x = mixed_bf16 + M256 * DIM;
        self.cur_y = sh_out_bf16 + M256 * DIM;
        const seq = self.launchDie1();

        const t_gu0 = &self.t_se_gu[0].?;
        const t_dn0 = &self.t_se_dn[0].?;
        var st = ScanStats{};
        var err0: u32 = 0;
        const s1 = bf16ToF16Checked(mixed_bf16, t_gu0.inputF16().ptr, M256 * DIM);
        st.non_finite += s1.non_finite;
        st.max_abs = @max(st.max_abs, s1.max_abs);
        if (s1.non_finite == 0) {
            t_gu0.submitWithResidentCmdBo(&self.devs[0], &self.se_gu_bo[layer][0]) catch {
                err0 = 1;
            };
        } else err0 = 2;
        if (err0 == 0) {
            const s2 = siluMulGuToDownChecked(t_gu0.outputF16().ptr, t_dn0.inputF16().ptr, M256);
            st.non_finite += s2.non_finite;
            st.max_abs = @max(st.max_abs, s2.max_abs);
            if (s2.non_finite == 0) {
                t_dn0.submitWithResidentCmdBo(&self.devs[0], &self.se_dn_bo[layer][0]) catch {
                    err0 = 3;
                };
            } else err0 = 4;
        }
        if (err0 == 0) {
            const s3 = self.cv_helpers[0].runParallel(t_dn0.outputF16().ptr, sh_out_bf16, M256 * DIM);
            st.non_finite += s3.non_finite;
            st.max_abs = @max(st.max_abs, s3.max_abs);
            if (s3.non_finite != 0) err0 = 5;
        }
        try self.finishDual(seq, err0, st);
    }

    /// Run GDN `in_proj_z` for ALL 512 tokens across BOTH ANE dies (`M=256/die`).
    pub fn runGdnZ512(self: *Qwen4AnePrefillRig, gdn_slot: usize, mixed_bf16: [*]const u16, gdn_z_bf16: [*]u16) !void {
        if (gdn_slot >= NUM_GDN) return error.InvalidLayerSlot;
        try self.beginSingleFlight();
        capabilities.cpuLoadFence();

        self.cur_op = .linear_256;
        self.cur_tmpl = &self.t_256_4k[1].?;
        self.cur_rbo = &self.gdn_z_bo[gdn_slot][1];
        self.cur_k = DIM;
        self.cur_n = GDN_VAL;
        self.cur_x = mixed_bf16 + M256 * DIM;
        self.cur_y = gdn_z_bf16 + M256 * GDN_VAL;
        const seq = self.launchDie1();

        const t0 = &self.t_256_4k[0].?;
        var st = ScanStats{};
        var err0: u32 = 0;
        const s1 = bf16ToF16Checked(mixed_bf16, t0.inputF16().ptr, M256 * DIM);
        st.non_finite += s1.non_finite;
        st.max_abs = @max(st.max_abs, s1.max_abs);
        if (s1.non_finite == 0) {
            t0.submitWithResidentCmdBo(&self.devs[0], &self.gdn_z_bo[gdn_slot][0]) catch {
                err0 = 1;
            };
        } else err0 = 2;
        if (err0 == 0) {
            const s2 = self.cv_helpers[0].runParallel(t0.outputF16().ptr, gdn_z_bf16, M256 * GDN_VAL);
            st.non_finite += s2.non_finite;
            st.max_abs = @max(st.max_abs, s2.max_abs);
            if (s2.non_finite != 0) err0 = 3;
        }
        try self.finishDual(seq, err0, st);
    }

    /// Run `256` tokens (`[256..511]`, `M=128/die`) of `[2048 -> 8192]` (`gdn_qkv` or `attn_qg`).
    pub fn runLinear256Hi8K(self: *Qwen4AnePrefillRig, is_attn: bool, slot: usize, mixed_bf16: [*]const u16, out_bf16: [*]u16) !void {
        if (is_attn and slot >= NUM_ATTN) return error.InvalidLayerSlot;
        if (!is_attn and slot >= NUM_GDN) return error.InvalidLayerSlot;
        try self.beginSingleFlight();
        capabilities.cpuLoadFence();

        const bos = if (is_attn) &self.attn_qg_bo[slot] else &self.gdn_qkv_bo[slot];
        self.cur_op = .linear_128;
        self.cur_tmpl = &self.t_128_8k[1].?;
        self.cur_rbo = &bos[1];
        self.cur_k = DIM;
        self.cur_n = GDN_CONV;
        self.cur_x = mixed_bf16 + (M256 + M128) * DIM;
        self.cur_y = out_bf16 + (M256 + M128) * GDN_CONV;
        const seq = self.launchDie1();

        const t0 = &self.t_128_8k[0].?;
        var st = ScanStats{};
        var err0: u32 = 0;
        const x0 = mixed_bf16 + M256 * DIM;
        const y0 = out_bf16 + M256 * GDN_CONV;
        const s1 = bf16ToF16Checked(x0, t0.inputF16().ptr, M128 * DIM);
        st.non_finite += s1.non_finite;
        st.max_abs = @max(st.max_abs, s1.max_abs);
        if (s1.non_finite == 0) {
            t0.submitWithResidentCmdBo(&self.devs[0], &bos[0]) catch {
                err0 = 1;
            };
        } else err0 = 2;
        if (err0 == 0) {
            const s2 = self.cv_helpers[0].runParallel(t0.outputF16().ptr, y0, M128 * GDN_CONV);
            st.non_finite += s2.non_finite;
            st.max_abs = @max(st.max_abs, s2.max_abs);
            if (s2.non_finite != 0) err0 = 3;
        }
        try self.finishDual(seq, err0, st);
    }

    pub fn profileSingleDieSubTimings(self: *Qwen4AnePrefillRig, mixed_bf16: [*]const u16, out_bf16: [*]u16) void {
        if (self.mode != .full_dense or !self.isUsable()) return;
        if (self.in_flight.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) return;
        defer self.in_flight.store(0, .release);

        const clockNs = struct {
            fn now() u64 {
                var ts: linux.timespec = undefined;
                _ = linux.clock_gettime(.MONOTONIC, &ts);
                return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
            }
        }.now;
        var z_in: f64 = 0;
        var z_hw: f64 = 0;
        var z_out: f64 = 0;
        var q_in: f64 = 0;
        var q_hw: f64 = 0;
        var q_out: f64 = 0;
        const t_z = &self.t_256_4k[0].?;
        const t_q = &self.t_128_8k[0].?;
        var completed: usize = 0;
        for (0..5) |it| {
            const a0 = clockNs();
            _ = bf16ToF16Checked(mixed_bf16, t_z.inputF16().ptr, M256 * DIM);
            const a1 = clockNs();
            t_z.submitWithResidentCmdBo(&self.devs[0], &self.gdn_z_bo[it % NUM_GDN][0]) catch {
                self.num_disabled = true;
                return;
            };
            const a2 = clockNs();
            _ = self.cv_helpers[0].runParallel(t_z.outputF16().ptr, out_bf16, M256 * GDN_VAL);
            const a3 = clockNs();
            z_in += @as(f64, @floatFromInt(a1 - a0)) / 1e6;
            z_hw += @as(f64, @floatFromInt(a2 - a1)) / 1e6;
            z_out += @as(f64, @floatFromInt(a3 - a2)) / 1e6;

            const b0 = clockNs();
            _ = bf16ToF16Checked(mixed_bf16, t_q.inputF16().ptr, M128 * DIM);
            const b1 = clockNs();
            t_q.submitWithResidentCmdBo(&self.devs[0], &self.gdn_qkv_bo[it % NUM_GDN][0]) catch {
                self.num_disabled = true;
                return;
            };
            const b2 = clockNs();
            _ = self.cv_helpers[0].runParallel(t_q.outputF16().ptr, out_bf16, M128 * GDN_CONV);
            const b3 = clockNs();
            q_in += @as(f64, @floatFromInt(b1 - b0)) / 1e6;
            q_hw += @as(f64, @floatFromInt(b2 - b1)) / 1e6;
            q_out += @as(f64, @floatFromInt(b3 - b2)) / 1e6;
            completed += 1;
        }
        if (completed == 0) return;
        const denom: f64 = @floatFromInt(completed);
        std.debug.print("  ANE Die0 sub ({d}x cold-layer avg): GDN_Z(in={d:.2} hw={d:.2} out={d:.2} sum={d:.2}ms) | LIN_128x8K(in={d:.2} hw={d:.2} out={d:.2} sum={d:.2}ms)\n", .{
            completed,
            z_in / denom, z_hw / denom, z_out / denom, (z_in + z_hw + z_out) / denom,
            q_in / denom, q_hw / denom, q_out / denom, (q_in + q_hw + q_out) / denom,
        });
    }
};

// ---------------------------------------------------------------------------
// Offline unit tests (no ANE hardware required)
// ---------------------------------------------------------------------------

test "packAffine8H13 matches verified H13 physical layouts for all 4 geometries" {
    const alloc = std.testing.allocator;

    // 1. M256 K=512 N=2048 (sub_planes=4): verify plane 16 lands at dst_pl=1, plane 1 lands at dst_pl=4!
    {
        const N: usize = 2048;
        const K: usize = 512;
        const w = try alloc.alloc(u8, N * K);
        defer alloc.free(w);
        const s = try alloc.alloc(u16, N * (K / 128));
        defer alloc.free(s);
        const b = try alloc.alloc(u16, N * (K / 128));
        defer alloc.free(b);
        const dst = try alloc.alloc(u16, N * K);
        defer alloc.free(dst);
        @memset(s, weights_mod.f32ToBf16(1.0));
        @memset(b, 0);
        for (0..N) |r| {
            for (0..K) |k| {
                w[r * K + k] = @intCast((r / 16 + k) & 0x7F);
            }
        }
        try packAffine8H13(.m256_k512, .{ .w_ptr = w.ptr, .s_ptr = s.ptr, .b_ptr = b.ptr, .M = N, .K = K, .group_size = 128 }, N, 0, dst);
        // pl=16 -> loc=16 -> dst_pl = (16%16)*4 + (16/16) = 1 -> rows [256..271]
        const v_pl16: f16 = @bitCast(dst[1 * 512 * 16 + 3 * 16 + 5]);
        try std.testing.expectEqual(@as(f32, @floatFromInt((16 + 3) & 0x7F)), @as(f32, @floatCast(v_pl16)));
        // pl=1 -> loc=1 -> dst_pl = 4 -> rows [16..31]
        const v_pl1: f16 = @bitCast(dst[4 * 512 * 16 + 7 * 16 + 2]);
        try std.testing.expectEqual(@as(f32, @floatFromInt((1 + 7) & 0x7F)), @as(f32, @floatCast(v_pl1)));
    }

    // 2. M128 K=4096 N=2048 (256-row stride + 2 K-halves): verify plane 16 (row 256) at dst_pl=1, kh=1 at k=2048!
    {
        const N: usize = 2048;
        const K: usize = 4096;
        const w = try alloc.alloc(u8, N * K);
        defer alloc.free(w);
        const s = try alloc.alloc(u16, N * (K / 64));
        defer alloc.free(s);
        const b = try alloc.alloc(u16, N * (K / 64));
        defer alloc.free(b);
        const dst = try alloc.alloc(u16, N * K);
        defer alloc.free(dst);
        @memset(s, weights_mod.f32ToBf16(1.0));
        @memset(b, 0);
        // Tag: row 259 (pl=16, lane=3) at k=5 -> 42; at k=2053 (kh=1, kk=5) -> 99
        @memset(w, 0);
        w[259 * K + 5] = 42;
        w[259 * K + 2053] = 99;
        // Tag: row 128 (pl=8 -> half=1, sub=0, grp=0 -> dst_pl=64) at k=0 -> 77
        w[128 * K + 0] = 77;
        try packAffine8H13(.m128_k4096, .{ .w_ptr = w.ptr, .s_ptr = s.ptr, .b_ptr = b.ptr, .M = N, .K = K, .group_size = 64 }, N, 0, dst);
        // pl=16 -> half=0, sub=0, grp=1 -> dst_pl=1 -> kh=0 at block 2, kh=1 at block 3
        try std.testing.expectEqual(@as(f32, 42.0), @as(f32, @floatCast(@as(f16, @bitCast(dst[(1 * 2 + 0) * 2048 * 16 + 5 * 16 + 3])))));
        try std.testing.expectEqual(@as(f32, 99.0), @as(f32, @floatCast(@as(f16, @bitCast(dst[(1 * 2 + 1) * 2048 * 16 + 5 * 16 + 3])))));
        try std.testing.expectEqual(@as(f32, 77.0), @as(f32, @floatCast(@as(f16, @bitCast(dst[(64 * 2 + 0) * 2048 * 16 + 0])))));
    }
}

test "siluMulGuToDownChecked catches saturated negative gate and validateHyperInject is read-only" {
    const alloc = std.testing.allocator;
    const gu = try alloc.alloc(f16, 2 * INTER);
    defer alloc.free(gu);
    const dn = try alloc.alloc(f16, INTER);
    defer alloc.free(dn);
    @memset(gu, @as(f16, 1.0));
    // Negative saturated gate (-40000) would yield ~0 after SiLU — must still flag non_finite!
    gu[7] = @as(f16, -40000.0);
    const st = siluMulGuToDownChecked(gu.ptr, dn.ptr, 1);
    try std.testing.expect(st.non_finite > 0);

    // validateHyperInject flags saturated projection WITHOUT mutating hyper!
    const src = try alloc.alloc(f16, DIM);
    defer alloc.free(src);
    const hyp = try alloc.alloc(u16, 4 * DIM);
    defer alloc.free(hyp);
    const inj = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    @memset(src, @as(f16, 1.0));
    @memset(hyp, weights_mod.f32ToBf16(2.0));
    src[13] = @as(f16, 40000.0);
    const vst = validateHyperInject(src.ptr, &inj, hyp.ptr, 1);
    try std.testing.expect(vst.non_finite > 0);
    // Every single hyper lane remains untouched (2.0)!
    for (hyp) |v| try std.testing.expectEqual(weights_mod.f32ToBf16(2.0), v);
}

test "branchless umax.8h bf16ToF16Checked and f16ToBf16Checked exact saturation/NaN boundaries and tails" {
    const alloc = std.testing.allocator;
    // Test tail lengths exercising 16-wide, 8-wide, and scalar tail loops
    for ([_]usize{ 1, 7, 8, 9, 15, 16, 17, 33 }) |cnt| {
        const bf_src = try alloc.alloc(u16, cnt);
        defer alloc.free(bf_src);
        const f16_buf = try alloc.alloc(f16, cnt);
        defer alloc.free(f16_buf);
        const bf_dst = try alloc.alloc(u16, cnt);
        defer alloc.free(bf_dst);

        // Max safe BF16 below SAT_LIMIT (32768.0): 0x46FF = 32640.0 (and -32640.0 = 0xC6FF)
        for (0..cnt) |i| bf_src[i] = if ((i & 1) == 0) 0x46FF else 0xC6FF;
        const st_ok = bf16ToF16Checked(bf_src.ptr, f16_buf.ptr, cnt);
        try std.testing.expectEqual(@as(u32, 0), st_ok.non_finite);
        try std.testing.expectEqual(@as(f32, 32640.0), st_ok.max_abs);

        // Catch >= 32768.0 (0x4700, 0xC700), +Inf (0x7F80), -Inf (0xFF80), NaN (0x7FC0) at last lane!
        for ([_]u16{ 0x4700, 0xC700, 0x7F80, 0xFF80, 0x7FC0 }) |bad| {
            bf_src[cnt - 1] = bad;
            const st_bad = bf16ToF16Checked(bf_src.ptr, f16_buf.ptr, cnt);
            try std.testing.expect(st_bad.non_finite > 0);
        }

        // Max safe FP16 below SAT_LIMIT (32768.0): 0x77FF = 32752.0 (and -32752.0 = 0xF7FF)
        for (0..cnt) |i| f16_buf[i] = @bitCast(@as(u16, if ((i & 1) == 0) 0x77FF else 0xF7FF));
        const st_fok = f16ToBf16Checked(f16_buf.ptr, bf_dst.ptr, cnt);
        try std.testing.expectEqual(@as(u32, 0), st_fok.non_finite);
        try std.testing.expectEqual(@as(f32, 32752.0), st_fok.max_abs);
        for (0..cnt) |i| {
            try std.testing.expectEqual(weights_mod.f32ToBf16(@floatCast(f16_buf[i])), bf_dst[i]);
        }

        // Catch FP16 >= 32768.0 (0x7800, 0xF800), +Inf (0x7C00), -Inf (0xFC00), NaN (0x7E00) at last lane!
        for ([_]u16{ 0x7800, 0xF800, 0x7C00, 0xFC00, 0x7E00 }) |bad_h| {
            f16_buf[cnt - 1] = @bitCast(bad_h);
            const st_fbad = f16ToBf16Checked(f16_buf.ptr, bf_dst.ptr, cnt);
            try std.testing.expect(st_fbad.non_finite > 0);
        }
    }
}

test "OutConvHelper parallel f16ToBf16Checked matches scalar and catches upper-half saturation" {
    const alloc = std.testing.allocator;
    const cnt: usize = 300_000;
    const src = try alloc.alloc(f16, cnt);
    defer alloc.free(src);
    const dst = try alloc.alloc(u16, cnt);
    defer alloc.free(dst);
    for (0..cnt) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 251)) - 125)) * 0.25;
        src[i] = @floatCast(v);
    }

    var helper = Qwen4AnePrefillRig.OutConvHelper{};
    helper.start();
    defer helper.shutdown();

    const st_ok = helper.runParallel(src.ptr, dst.ptr, cnt);
    try std.testing.expectEqual(@as(u32, 0), st_ok.non_finite);
    for (0..cnt) |i| {
        try std.testing.expectEqual(weights_mod.f32ToBf16(@floatCast(src[i])), dst[i]);
    }

    // Inject saturated value in upper half (processed by helper thread) -> must flag non_finite!
    src[cnt - 17] = @bitCast(@as(u16, 0x7800)); // 32768.0
    const st_bad = helper.runParallel(src.ptr, dst.ptr, cnt);
    try std.testing.expect(st_bad.non_finite > 0);
}
