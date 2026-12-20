#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MESA_DIR="${MESA_BOREALIS_DIR:-$HOME/src/mesa-borealis-icd}"
MESA_SRC="$MESA_DIR/src"
MESA_BUILD="$MESA_DIR/build"

if [[ ! -f "$MESA_BUILD/src/asahi/compiler/libasahi_compiler.a" ]]; then
    echo "ERROR: libasahi_compiler.a not found under $MESA_BUILD (set MESA_BOREALIS_DIR)" >&2
    exit 1
fi

TOOL_DIR="$ROOT/tools/agx_aot_compile"
TOOL_BIN="$TOOL_DIR/agx_aot_compile"
OUT_DIR="$ROOT/src/kernels/apple/agxbin"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

mkdir -p "$OUT_DIR"

echo "=== Building host-only tools/agx_aot_compile ==="
cc -O2 -std=c11 \
    -D_GNU_SOURCE -D_FILE_OFFSET_BITS=64 -DNDEBUG -DMESA_DEBUG=0 \
    -DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0 \
    -DHAVE_PTHREAD=1 -DHAVE_STRUCT_TIMESPEC=1 \
    -DHAVE_FUNC_ATTRIBUTE_PACKED=1 -DHAVE_FUNC_ATTRIBUTE_FLATTEN=1 \
    -DHAVE_FUNC_ATTRIBUTE_CONST=1 -DHAVE_FUNC_ATTRIBUTE_PURE=1 \
    -DHAVE_FUNC_ATTRIBUTE_UNUSED=1 -DHAVE_FUNC_ATTRIBUTE_MALLOC=1 \
    -DHAVE_FUNC_ATTRIBUTE_RETURNS_NONNULL=1 -DHAVE_FUNC_ATTRIBUTE_NORETURN=1 \
    -DHAVE_UINT128=1 -DUSE_GCC_ATOMIC_BUILTINS=1 \
    -I"$MESA_BUILD/src" \
    -I"$MESA_BUILD/src/compiler" \
    -I"$MESA_BUILD/src/compiler/nir" \
    -I"$MESA_BUILD/src/asahi/genxml" \
    -I"$MESA_BUILD/src/util" \
    -I"$MESA_SRC/src" \
    -I"$MESA_SRC/src/compiler" \
    -I"$MESA_SRC/src/compiler/nir" \
    -I"$MESA_SRC/src/asahi" \
    -I"$MESA_SRC/include" \
    "$TOOL_DIR/agx_aot_compile.c" \
    -Wl,--start-group \
    "$MESA_BUILD/src/asahi/compiler/libasahi_compiler.a" \
    "$MESA_BUILD/src/asahi/isa/libagx2_disasm.a" \
    "$MESA_BUILD/src/compiler/nir/libnir.a" \
    "$MESA_BUILD/src/compiler/libcompiler.a" \
    "$MESA_BUILD/src/util/libmesa_util.a" \
    "$MESA_BUILD/src/util/libmesa_util_simd.a" \
    "$MESA_BUILD/src/util/blake3/libblake3.a" \
    "$MESA_BUILD/src/c11/impl/libmesa_util_c11.a" \
    "$MESA_BUILD/src/compiler/spirv/libvtn.a" \
    -lSPIRV-Tools-opt -lSPIRV-Tools -lSPIRV-Tools-link -lz -lzstd -ldrm -pthread -lm \
    -Wl,--end-group \
    -o "$TOOL_BIN"

echo "=== Compiling Gate 1 GLSL -> SPIR-V -> gate1_g13x.agxbin ==="
for k in add_f32 chain_step membw_read; do
    glslangValidator -V --target-env vulkan1.3 \
        "$ROOT/src/kernels/apple/gate1/${k}.comp" \
        -o "$TMP_DIR/${k}.spv"
done

"$TOOL_BIN" --chip g13x --soft-fault 1 ${AGX_DISASM:+--disasm} \
    -o "$OUT_DIR/gate1_g13x.agxbin" \
    "add_f32:$TMP_DIR/add_f32.spv" \
    "chain_step:$TMP_DIR/chain_step.spv" \
    "membw_read:$TMP_DIR/membw_read.spv"

echo "=== Compiling Gate 2 Mistral 5 Nano GLSL -> SPIR-V -> mistral5_g13x.agxbin ==="
M5_KERNELS=(
    m5_embed_wide
    m5_wide_read_norm
    m5_wide_write
    m5_bf16_gemv
    m5_bf16_gemm
    m5_fp8_gemv
    m5_fp8_gemm
    m5_gdp_conv
    m5_gdp_delta_h3
    m5_layernorm
    m5_kv_store
    m5_dsa_score
    m5_dsa_topk
    m5_sparse_mqa_sdpa
    m5_moe_router
    m5_mxfp4_moe_w1
    m5_mxfp4_moe_w2
    m5_moe_group
    m5_mxfp4_moe_w1_grouped
    m5_mxfp4_moe_w2_grouped
    m5_moe_combine_s
    m5_argmax_f32
    m5_cand_compact_f32
    m5_fp8_gemv_s2
    m5_fp8_gemv_s4
    m5_bf16_gemv_s4
    m5_mtp_mix
    m5_fp8_gemm_64
    m5_lm_cs_filter
    m5_lm_bf16_rescore
    m5_gdp_delta_h3_split
    m5_gdp_norm_out
    m5_wide_write_read_norm
    m5_dsa_score_cm
    m5_moe_combine_norm
    m5_gdp_conv_delta_h3
    m5_sparse_mqa_sdpa_cm
    m5_fp8_gemm_64x128
    m5_mxfp4_moe_w1_grouped_t32
    m5_mxfp4_moe_w2_grouped_t32
)
M5_ARGS=()
for k in "${M5_KERNELS[@]}"; do
    glslangValidator -V --target-env vulkan1.3 \
        -I"$ROOT/src/kernels/apple/mistral5" \
        "$ROOT/src/kernels/apple/mistral5/${k}.comp" \
        -o "$TMP_DIR/${k}.spv" >/dev/null
    M5_ARGS+=("${k}:$TMP_DIR/${k}.spv")
done

"$TOOL_BIN" --chip g13x --soft-fault 1 ${AGX_DISASM:+--disasm} \
    -o "$OUT_DIR/mistral5_g13x.agxbin" \
    "${M5_ARGS[@]}"

echo "=== Compiling Gate 2 Qwen4-35B-A3B GLSL -> SPIR-V -> qwen4_g13x.agxbin ==="
Q4_KERNELS=(
    q4_embed_affine8
    q4_qmm_affine8
    q4_qmm_affine8_s2
    q4_qmm_affine8_gemm
    q4_qmm_affine8_gemm_m32
    q4_qmm_affine8_small_m
    q4_qmm_affine6
    q4_qmm_affine6_s2
    q4_ple_post
    q4_hc_fuse
    q4_hc_norm_down
    q4_hc_norm_down_s2
    q4_hc_up_s2
    q4_hc_up_gemm
    q4_gdn_conv
    q4_gdn_delta
    q4_rmsnorm_gated
    q4_gdn_wy_prep
    q4_gdn_chunk
    q4_attn_qk_rope_q8
    q4_attn_sdpa_q8
    q4_attn_sdpa_q8_cm
    q4_attn_flash_q8
    q4_attn_qk_gemm
    q4_attn_softmax
    q4_attn_pv_gemm
    q4_attn_qk_dec
    q4_attn_softmax_dec
    q4_attn_pv_dec
    q4_moe_router
    q4_moe_router_gemm
    q4_moe_group
    q4_sh_gate_up
    q4_sh_gate_up_s2
    q4_moe_gate_up
    q4_moe_gate_up_s2
    q4_moe_gate_up_gemm
    q4_moe_down_fused
    q4_moe_down_fused_s2
    q4_moe_down_gemm
    q4_moe_down_combine
    q4_argmax_fast
    q4_cand_compact
    q4_mtp_prep
)
Q4_ARGS=()
for k in "${Q4_KERNELS[@]}"; do
    glslangValidator -V --target-env vulkan1.3 \
        -I"$ROOT/src/kernels/apple/qwen4" \
        "$ROOT/src/kernels/apple/qwen4/${k}.comp" \
        -o "$TMP_DIR/${k}.spv" >/dev/null
    Q4_ARGS+=("${k}:$TMP_DIR/${k}.spv")
done

"$TOOL_BIN" --chip g13x --soft-fault 1 ${AGX_DISASM:+--disasm} \
    -o "$OUT_DIR/qwen4_g13x.agxbin" \
    "${Q4_ARGS[@]}"
