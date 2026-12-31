// Bare-Metal Apple AGX (G13D/G13X) Mistral 5 Nano Common GLSL 460 Helpers
// Pure BDA (GL_EXT_buffer_reference) + Subgroup primitives.
// Exact scalar & dequantization parity with src/kernels/nv/mistral5_kernels.cu.

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Uvec4BufRO {
    uvec4 v[];
};

layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer Uvec4BufWO {
    uvec4 v[];
};

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Uvec2BufRO {
    uvec2 v[];
};

layout(buffer_reference, std430, buffer_reference_align = 8) writeonly buffer Vec2BufWO {
    vec2 v[];
};

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer UintBufRO {
    uint v[];
};

layout(buffer_reference, std430, buffer_reference_align = 4) buffer UintBufRW {
    uint v[];
};

layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer UintBufWO {
    uint v[];
};

layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer U16BufRO {
    uint16_t v[];
};

layout(buffer_reference, std430, buffer_reference_align = 2) buffer U16BufRW {
    uint16_t v[];
};

layout(buffer_reference, std430, buffer_reference_align = 2) writeonly buffer U16BufWO {
    uint16_t v[];
};

layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer U8BufRO {
    uint8_t v[];
};

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer F32BufRO {
    float v[];
};

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32BufRW {
    float v[];
};

layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer F32BufWO {
    float v[];
};

float bf16_to_f32(uint16_t h) {
    return uintBitsToFloat(uint(h) << 16u);
}

// IEEE-754 Round-to-Nearest-Even f32 -> bf16 (matches cvt.rn.bf16.f32)
uint16_t f32_to_bf16(float val) {
    uint bits = floatBitsToUint(val);
    if (isnan(val)) {
        return uint16_t((bits >> 16u) | 0x40u);
    }
    return uint16_t((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

float silu_f32(float x) {
    if (x < -88.0) return 0.0;
    return x / (1.0 + exp(-x));
}

float softplus_f32(float x) {
    if (x > 20.0) return x;
    if (x < -20.0) return exp(x);
    return log(1.0 + exp(x));
}

// Exact Mistral 5 SquaredReLU(clamp=16):
//   x <= 0 => 0.0
//   x >  0 => (16 * tanh(x / 16))^2
// Uses exact Taylor series for small z (no cancellation near 0) and exp(-2*z)
// form for larger z (no exp(+2*z) overflow -> NaN for large x).
float squared_relu_clamp16(float x) {
    if (x <= 0.0) return 0.0;
    float z = x * 0.0625;
    float th;
    if (z < 0.05) {
        float z2 = z * z;
        th = z * (1.0 - z2 * (0.333333343 - z2 * 0.13333334));
    } else {
        float e = exp(-2.0 * z);
        th = (1.0 - e) / (1.0 + e);
    }
    float y = 16.0 * th;
    return y * y;
}

// Branchless register-only OCP FP4 E2M1 nibble (0..15) -> bit-exact IEEE-754 f32
float e2m1_to_f32(uint nib) {
    uint mag = nib & 7u;
    uint bits = (mag >= 2u) ? ((mag + 0xfcu) << 22u) : ((mag != 0u) ? 0x3f000000u : 0u);
    return uintBitsToFloat(bits | ((nib & 8u) << 28u));
}

// OCP UE8M0 scale byte -> IEEE-754 f32 power-of-two (2^(s - 127))
// Matches CUDA reference: s == 0 -> 2^-127 (0x00400000), s == 255 -> 0.0
float ue8m0_to_f32(uint s) {
    uint bits = (s == 0u) ? 0x00400000u : ((s < 255u) ? (s << 23u) : 0u);
    return uintBitsToFloat(bits);
}

// OCP FP8 E4M3FN byte -> bit-exact IEEE-754 f32 (zero LUT memory)
float fp8_e4m3_to_f32(uint b) {
    uint sign = (b & 0x80u) << 24u;
    uint exp_v = (b >> 3u) & 0xfu;
    uint mant = b & 7u;
    if (exp_v != 0u) {
        return uintBitsToFloat(sign | ((exp_v + 120u) << 23u) | (mant << 20u));
    }
    return uintBitsToFloat(sign | floatBitsToUint(float(mant) * 0.001953125));
}

// Fast zero-branch, zero-SMEM OCP FP4 E2M1 x BF16 dot-8 via HW unpackHalf2x16!
// Decodes 8 E2M1 nibbles as exact IEEE FP16 * 2^-14 (bit-exact for ALL 16 values,
// including subnormal +-0.5!). Caller scales block dot by 16384.0 (2^14).
float dot8_bf16_e2m1_scaled(uvec4 x_bf16, uint w_u32) {
    float x0 = uintBitsToFloat(x_bf16.x << 16u);
    float x1 = uintBitsToFloat(x_bf16.x & 0xffff0000u);
    float x2 = uintBitsToFloat(x_bf16.y << 16u);
    float x3 = uintBitsToFloat(x_bf16.y & 0xffff0000u);
    float x4 = uintBitsToFloat(x_bf16.z << 16u);
    float x5 = uintBitsToFloat(x_bf16.z & 0xffff0000u);
    float x6 = uintBitsToFloat(x_bf16.w << 16u);
    float x7 = uintBitsToFloat(x_bf16.w & 0xffff0000u);

    vec2 p37 = unpackHalf2x16((w_u32 & 0x80008000u) + ((w_u32 & 0x70007000u) >> 3u));
    vec2 p26 = unpackHalf2x16(((w_u32 & 0x08000800u) << 4u) + ((w_u32 & 0x07000700u) << 1u));
    float dr = fma(x6, p26.y, x7 * p37.y);
    vec2 p15 = unpackHalf2x16(((w_u32 & 0x00800080u) << 8u) + ((w_u32 & 0x00700070u) << 5u));
    vec2 p04 = unpackHalf2x16(((w_u32 & 0x00080008u) << 12u) + ((w_u32 & 0x00070007u) << 9u));
    dr = fma(x4, p04.y, fma(x5, p15.y, dr));
    dr = fma(x2, p26.x, fma(x3, p37.x, dr));
    return fma(x0, p04.x, fma(x1, p15.x, dr));
}

// Fast zero-branch, zero-SMEM OCP FP4 E2M1 x unpacked BF16 dot-8 (for multi-row X reuse!)
float dot8_f32_e2m1_scaled(float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7, uint w_u32) {
    vec2 p37 = unpackHalf2x16((w_u32 & 0x80008000u) + ((w_u32 & 0x70007000u) >> 3u));
    vec2 p26 = unpackHalf2x16(((w_u32 & 0x08000800u) << 4u) + ((w_u32 & 0x07000700u) << 1u));
    float dr = fma(x6, p26.y, x7 * p37.y);
    vec2 p15 = unpackHalf2x16(((w_u32 & 0x00800080u) << 8u) + ((w_u32 & 0x00700070u) << 5u));
    vec2 p04 = unpackHalf2x16(((w_u32 & 0x00080008u) << 12u) + ((w_u32 & 0x00070007u) << 9u));
    dr = fma(x4, p04.y, fma(x5, p15.y, dr));
    dr = fma(x2, p26.x, fma(x3, p37.x, dr));
    return fma(x0, p04.x, fma(x1, p15.x, dr));
}

// Fast zero-branch, zero-SMEM OCP FP8 E4M3FN x unpacked BF16 dot-8 (2 u32 words = 8 FP8 weights)
// Decodes 2 FP8 bytes per unpackHalf2x16 as exact FP16 * 2^-8 (exact for ALL 254 finite values,
// including subnormals!). Caller scales block dot by 256.0 (2^8).
float dot8_f32_fp8_scaled(float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7, uint w0, uint w1) {
    vec2 a02 = unpackHalf2x16(((w0 & 0x00800080u) << 8u) + ((w0 & 0x007f007fu) << 7u));
    vec2 a13 = unpackHalf2x16((w0 & 0x80008000u) + ((w0 & 0x7f007f00u) >> 1u));
    vec2 b02 = unpackHalf2x16(((w1 & 0x00800080u) << 8u) + ((w1 & 0x007f007fu) << 7u));
    vec2 b13 = unpackHalf2x16((w1 & 0x80008000u) + ((w1 & 0x7f007f00u) >> 1u));
    float d0 = fma(x0, a02.x, fma(x1, a13.x, fma(x2, a02.y, x3 * a13.y)));
    return fma(x4, b02.x, fma(x5, b13.x, fma(x6, b02.y, fma(x7, b13.y, d0))));
}

float dot4_bf16u2_fp8u32(uvec2 x_bf16, uint w_fp8x4) {
    vec2 p02 = unpackHalf2x16(((w_fp8x4 & 0x00800080u) << 8u) + ((w_fp8x4 & 0x007f007fu) << 7u));
    vec2 p13 = unpackHalf2x16((w_fp8x4 & 0x80008000u) + ((w_fp8x4 & 0x7f007f00u) >> 1u));
    float d = fma(uintBitsToFloat((x_bf16.x & 0xffffu) << 16u), p02.x,
              fma(uintBitsToFloat(x_bf16.x & 0xffff0000u),      p13.x,
              fma(uintBitsToFloat((x_bf16.y & 0xffffu) << 16u), p02.y,
                  uintBitsToFloat(x_bf16.y & 0xffff0000u) *     p13.y)));
    return d * 256.0;
}

float dot8_bf16_preunpacked(uvec4 x_bf16, vec2 p04, vec2 p15, vec2 p26, vec2 p37) {
    float x0 = uintBitsToFloat(x_bf16.x << 16u);
    float x1 = uintBitsToFloat(x_bf16.x & 0xffff0000u);
    float x2 = uintBitsToFloat(x_bf16.y << 16u);
    float x3 = uintBitsToFloat(x_bf16.y & 0xffff0000u);
    float x4 = uintBitsToFloat(x_bf16.z << 16u);
    float x5 = uintBitsToFloat(x_bf16.z & 0xffff0000u);
    float x6 = uintBitsToFloat(x_bf16.w << 16u);
    float x7 = uintBitsToFloat(x_bf16.w & 0xffff0000u);
    float dr = fma(x6, p26.y, x7 * p37.y);
    dr = fma(x4, p04.y, fma(x5, p15.y, dr));
    dr = fma(x2, p26.x, fma(x3, p37.x, dr));
    return fma(x0, p04.x, fma(x1, p15.x, dr));
}

float dot8_bf16_e2m1(uvec4 x_bf16, uint w_u32) {
    return dot8_bf16_e2m1_scaled(x_bf16, w_u32) * 16384.0;
}

float dot8_bf16_bf16(uvec4 a, uvec4 b) {
    float acc = 0.0;
    acc = fma(uintBitsToFloat((a.x & 0xffffu) << 16u), uintBitsToFloat((b.x & 0xffffu) << 16u), acc);
    acc = fma(uintBitsToFloat(a.x & 0xffff0000u),      uintBitsToFloat(b.x & 0xffff0000u),      acc);
    acc = fma(uintBitsToFloat((a.y & 0xffffu) << 16u), uintBitsToFloat((b.y & 0xffffu) << 16u), acc);
    acc = fma(uintBitsToFloat(a.y & 0xffff0000u),      uintBitsToFloat(b.y & 0xffff0000u),      acc);
    acc = fma(uintBitsToFloat((a.z & 0xffffu) << 16u), uintBitsToFloat((b.z & 0xffffu) << 16u), acc);
    acc = fma(uintBitsToFloat(a.z & 0xffff0000u),      uintBitsToFloat(b.z & 0xffff0000u),      acc);
    acc = fma(uintBitsToFloat((a.w & 0xffffu) << 16u), uintBitsToFloat((b.w & 0xffffu) << 16u), acc);
    acc = fma(uintBitsToFloat(a.w & 0xffff0000u),      uintBitsToFloat(b.w & 0xffff0000u),      acc);
    return acc;
}

float sg_sum(float v) {
    v += subgroupShuffleXor(v, 16u);
    v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}

const uint64_t M5_EXP_TOTAL_BYTES = 3342336UL;
const uint64_t M5_OFF_W1  = 0UL;
const uint64_t M5_OFF_W1S = 1572864UL;
const uint64_t M5_OFF_W2  = 1671168UL;
const uint64_t M5_OFF_W2S = 3244032UL;
