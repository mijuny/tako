//! Shared Mistral 5 Nano 95B-A7B model geometry, hybrid pattern parser,
//! wide-stream coefficient math, and step/verify result types.
//!
//! Imported by NVIDIA, Apple AGX, and Intel Xe3 backends so no vendor module
//! needs to import another vendor's engine or layout file.

const std = @import("std");
const q4c = @import("qwen4_common.zig");

pub const DIM: u32 = 3072;
pub const NUM_STREAMS: u32 = 3;
pub const DENSE_FFN_INTER: u32 = 12288;

pub const GDP_NH: u32 = 24;
pub const GDP_DK: u32 = 128;
pub const GDP_DV: u32 = 64;
pub const GDP_R: u32 = 3;
pub const GDP_Q_DIM: u32 = GDP_NH * GDP_DK; // 3072
pub const GDP_K_DIM: u32 = GDP_NH * GDP_R * GDP_DK; // 9216
pub const GDP_V_DIM: u32 = GDP_NH * GDP_R * GDP_DV; // 4608
pub const GDP_O_DIM: u32 = GDP_NH * GDP_DV; // 1536
pub const GDP_BETA_DIM: u32 = GDP_NH * GDP_R; // 72

pub const MQA_NH: u32 = 16;
pub const MQA_NKV: u32 = 1;
pub const MQA_HD: u32 = 256;
pub const MQA_Q_DIM: u32 = MQA_NH * MQA_HD; // 4096
pub const MQA_KV_DIM: u32 = MQA_NKV * MQA_HD; // 256

pub const DSA_NH: u32 = 4;
pub const DSA_HD: u32 = 128;
pub const DSA_Q_DIM: u32 = DSA_NH * DSA_HD; // 512
pub const DSA_TOPK: u32 = 2048;
pub const DSA_NORM_EPS: f32 = 1e-6;

pub const MOE_NUM_EXPERTS: u32 = 512;
pub const MOE_TOP_K: u32 = 10;
pub const MOE_LATENT: u32 = 768;
pub const MOE_INTER: u32 = 4096;
pub const MOE_SHARED_INTER: u32 = 4096;
pub const MOE_ROUTED_SCALE: f32 = 3.16;

pub const VOCAB: u32 = 262144;
pub const EOS_TOKEN_ID: u32 = 2; // Tekken v15 </s>
pub const NORM_EPS: f32 = 1e-5;
pub const MAX_FORGET: f32 = 0.1;

pub const MAX_LAYER_ENTRIES: usize = 48; // Exact for NemoChonk-Nano-95B: 44
pub const MAX_GDP_LAYERS: usize = 36; // Exact: 32
pub const MAX_MQA_LAYERS: usize = 12; // Exact: 8
pub const MAX_MOE_LAYERS: usize = 28; // Exact: 28

pub const StepTiming = struct {
    token_id: u32,
    elapsed_ns: u64,
    pos_after: u32,
};

pub const VerifyDraftResult = q4c.VerifyDraftResult;
pub const VerifyS4Result = q4c.VerifyS4Result;
pub const MtpPrefillResult = struct { next_tok: u32, max_logit: f32, dispatches: u32 };

pub const LayerKind = enum {
    gdp_only,
    dense_ffn_only,
    gdp_moe,
    mqa_moe,
};

pub const LayerDesc = struct {
    st_layer: u32,
    kind: LayerKind,
    gdp_idx: i16 = -1,
    mqa_idx: i16 = -1,
    moe_idx: i16 = -1,
};

pub fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub fn readCoeffFromLogits(v: [3]f32) [3]f32 {
    return .{ sigmoidF32(v[0]), sigmoidF32(v[1]), sigmoidF32(v[2]) };
}

pub fn writeCoeffFromLogits(wv: [3]f32, rv: [3]f32) struct { w: [3]f32, ret: [3]f32 } {
    return .{
        .w = .{ 2.0 * sigmoidF32(wv[0]), 2.0 * sigmoidF32(wv[1]), 2.0 * sigmoidF32(wv[2]) },
        .ret = .{
            1.0 - MAX_FORGET * sigmoidF32(-rv[0]),
            1.0 - MAX_FORGET * sigmoidF32(-rv[1]),
            1.0 - MAX_FORGET * sigmoidF32(-rv[2]),
        },
    };
}

pub fn parseHybridPattern(pattern: []const u8, out_descs: []LayerDesc, out_moe_st_ids: []u32) !struct {
    num_layers: usize,
    num_gdp: usize,
    num_mqa: usize,
    num_moe: usize,
} {
    var nl: usize = 0;
    var ng: usize = 0;
    var na: usize = 0;
    var ne: usize = 0;
    var pos: usize = 0;
    while (pos < pattern.len) {
        if (nl >= out_descs.len) return error.TooManyLayers;
        const ch = pattern[pos];
        const next_is_e = (pos + 1 < pattern.len) and (pattern[pos + 1] == 'E');
        if (ch == 'M') {
            if (next_is_e) {
                if (ne >= out_moe_st_ids.len) return error.TooManyMoeLayers;
                out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .gdp_moe, .gdp_idx = @intCast(ng), .moe_idx = @intCast(ne) };
                out_moe_st_ids[ne] = @intCast(pos);
                ng += 1;
                ne += 1;
                pos += 2;
            } else {
                out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .gdp_only, .gdp_idx = @intCast(ng) };
                ng += 1;
                pos += 1;
            }
            nl += 1;
        } else if (ch == '*') {
            if (!next_is_e) return error.UnsupportedLayerPattern;
            if (ne >= out_moe_st_ids.len) return error.TooManyMoeLayers;
            out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .mqa_moe, .mqa_idx = @intCast(na), .moe_idx = @intCast(ne) };
            out_moe_st_ids[ne] = @intCast(pos);
            na += 1;
            ne += 1;
            pos += 2;
            nl += 1;
        } else if (ch == '-') {
            out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .dense_ffn_only };
            pos += 1;
            nl += 1;
        } else {
            return error.UnsupportedLayerPattern;
        }
    }
    return .{ .num_layers = nl, .num_gdp = ng, .num_mqa = na, .num_moe = ne };
}
