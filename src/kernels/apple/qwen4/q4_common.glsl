// tako (AGX G13X): Common GLSL 460 + VK_KHR_buffer_device_address helpers for Apple Silicon (G13D/G15+)
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Uvec4BufRO {
    uvec4 v[];
};

layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer Uvec4BufWO {
    uvec4 v[];
};

layout(buffer_reference, std430, buffer_reference_align = 16) buffer Vec4BufRW {
    vec4 v[];
};

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer U64BufRO {
    uint64_t v[];
};

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Uvec2BufRO {
    uvec2 v[];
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

layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer I8BufRO {
    int8_t v[];
};

layout(buffer_reference, std430, buffer_reference_align = 1) writeonly buffer I8BufWO {
    int8_t v[];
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

float bf16_to_f32(uint16_t bits) {
    return uintBitsToFloat(uint(bits) << 16u);
}

// Round-to-nearest-even f32 -> bf16 (matches omarchy-mlx & IEEE-754 RNE)
uint16_t f32_to_bf16(float val) {
    uint bits = floatBitsToUint(val);
    if (isnan(val)) {
        return uint16_t((bits >> 16u) | 0x40u);
    }
    return uint16_t((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

// FP8 E4M3 (OCP, bias=7) -> f32 (matches mlx nvfp4 scale & mxfp8 weight bit-for-bit)
float e4m3_to_f32(uint b) {
    float sign = ((b & 0x80u) != 0u) ? -1.0 : 1.0;
    uint exp = (b >> 3u) & 0xFu;
    uint man = b & 0x7u;
    if (exp == 0u) {
        return sign * float(man) * (1.0 / 512.0);
    }
    uint f32_exp = (exp + 120u) << 23u;
    uint f32_man = man << 20u;
    float mag = uintBitsToFloat(f32_exp | f32_man);
    return sign * mag;
}

// FP8 E8M0 (OCP MX scale, pure power-of-two 2^(b - 127)) -> f32 (matches mlx mxfp8 bit-for-bit)
float e8m0_to_f32(uint b) {
    if (b == 0u) return uintBitsToFloat(0x00400000u); // 2^-127
    if (b == 255u) return uintBitsToFloat(0x7fc00000u); // NaN
    return uintBitsToFloat(b << 23u);
}

// Branchless register-only FP4 E2M1 -> f32 (zero LUT scratch spill on Apple AGX!)
// Matches FP4_E2M1_LUT[0..15] bit-for-bit: 0, 0.5, 1, 1.5, 2, 3, 4, 6 (signed)
float fp4_e2m1(uint n) {
    uint sgn = (n & 8u) << 28u;
    uint e = (n >> 1u) & 3u;
    uint m = n & 1u;
    uint mag = (e == 0u) ? (m * 0x3f000000u) : (((e + 126u) << 23u) | (m << 22u));
    return uintBitsToFloat(sgn | mag);
}

const float FP4_E2M1_LUT[16] = float[16](
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
);
