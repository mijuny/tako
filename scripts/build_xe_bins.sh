#!/usr/bin/env bash
# Host-only AOT Intel Xe3 (IP 30.xx, Panther Lake / Arc B390) shader bundle builder.
# Never linked into `tako` (which embeds only the output `.xebin` blobs via @embedFile).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MESA_DIR="${MESA_XE_DIR:-$HOME/.cache/tako-mesa-26.3.1}"
MESA_SRC="$MESA_DIR/src"
MESA_BUILD="$MESA_DIR/build"

if [[ ! -f "$MESA_BUILD/src/intel/compiler/brw/libintel_compiler.a" ]]; then
    echo "ERROR: libintel_compiler.a not found under $MESA_BUILD (set MESA_XE_DIR)" >&2
    exit 1
fi

TOOL_DIR="$ROOT/tools/xe_aot_compile"
TOOL_BIN="$TOOL_DIR/xe_aot_compile"
OUT_DIR="$ROOT/src/kernels/intel/xebin"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

mkdir -p "$OUT_DIR"

echo "=== Building host-only tools/xe_aot_compile ==="
(cd "$MESA_BUILD" && g++ -O2 -x c \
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
    -I"$MESA_BUILD/src/intel" \
    -I"$MESA_BUILD/src/intel/compiler/brw" \
    -I"$MESA_BUILD/src/intel/compiler/gen" \
    -I"$MESA_BUILD/src/util" \
    -I"$MESA_SRC" \
    -I"$MESA_SRC/compiler" \
    -I"$MESA_SRC/compiler/nir" \
    -I"$MESA_SRC/intel" \
    -I"$MESA_SRC/intel/compiler/gen" \
    -I"$MESA_DIR/include" \
    "$TOOL_DIR/xe_aot_compile.c" -x none \
    -Wl,--start-group \
    src/intel/compiler/brw/libintel_compiler.a \
    src/intel/compiler/libintel_compiler_nir.a \
    src/intel/compiler/gen/libintel_compiler_gen.a \
    src/intel/dev/libintel_dev.a \
    src/intel/common/libintel_common.a \
    src/intel/isl/libisl*.a \
    src/intel/mda/libmda.a \
    src/compiler/nir/libnir.a \
    src/compiler/libcompiler.a \
    src/compiler/spirv/libvtn.a \
    src/util/libmesa_util.a \
    src/util/libxmlconfig.a \
    src/util/libmesa_util_simd.a \
    src/util/libmesa_util_clflush.a \
    src/util/libmesa_util_clflushopt.a \
    src/util/blake3/libblake3.a \
    src/c11/impl/libmesa_util_c11.a \
    -lSPIRV-Tools-opt -lSPIRV-Tools -lSPIRV-Tools-link -lz -lzstd -ldrm -lexpat -pthread -lm \
    -Wl,--end-group \
    -o "$TOOL_BIN")

echo "=== Compiling Qwen4-35B-A3B GLSL -> SPIR-V -> qwen4_xe3.xebin ==="
Q4_SHARED_DIR="$ROOT/src/kernels/glsl/qwen4"
Q4_INTEL_DIR="$ROOT/src/kernels/intel/qwen4"

Q4_SHARED_SHADERS=(
    q4_argmax_fast
    q4_attn_qk_rope_q8
    q4_attn_sdpa_q8
    q4_cand_compact
    q4_embed_affine8
    q4_gdn_conv
    q4_gdn_delta
    q4_hc_fuse
    q4_moe_down_combine
    q4_moe_router
    q4_mtp_prep
    q4_ple_post
    q4_qmm_affine6
    q4_qmm_affine6_s2
    q4_qmm_affine8
    q4_qmm_affine8_s2
    q4_qmm_affine8_small_m
    q4_rmsnorm_gated
    q4_sh_gate_up
    q4_sh_gate_up_s2
)

Q4_XMX32_SHADERS=(
    q4_qmm_affine8_gemm_xmx
    q4_hc_up_gemm_xmx
    q4_moe_router_gemm_xmx
    q4_moe_group_xmx
    q4_moe_down_gemm_xmx
    q4_attn_flash_xmx
    q4_gdn_wy_prep_xmx
    q4_gdn_chunk_xmx
    q4_bf16_f16_cast
)

Q4_XMX16_SHADERS=(
    q4_moe_gate_up_gemm_xmx
    q4_hc_up_xmx16
    q4_hc_up_s2_xmx16
    q4_hc_norm_down_xmx16
    q4_moe_gate_up_xmx16
    q4_moe_gate_up_s2_xmx16
    q4_moe_down_fused_xmx16
)

Q4_SPECS=()
for k in "${Q4_SHARED_SHADERS[@]}"; do
    glslangValidator -V --target-env vulkan1.3 -I"$Q4_SHARED_DIR" \
        "$Q4_SHARED_DIR/${k}.comp" -o "$TMP_DIR/${k}.spv" >/dev/null
    Q4_SPECS+=("${k}:$TMP_DIR/${k}.spv:32")
done
for k in "${Q4_XMX32_SHADERS[@]}"; do
    glslangValidator -V --target-env vulkan1.3 -I"$Q4_INTEL_DIR" -I"$Q4_SHARED_DIR" \
        "$Q4_INTEL_DIR/${k}.comp" -o "$TMP_DIR/${k}.spv" >/dev/null
    Q4_SPECS+=("${k}:$TMP_DIR/${k}.spv:32")
done
for k in "${Q4_XMX16_SHADERS[@]}"; do
    glslangValidator -V --target-env vulkan1.3 -I"$Q4_INTEL_DIR" -I"$Q4_SHARED_DIR" \
        "$Q4_INTEL_DIR/${k}.comp" -o "$TMP_DIR/${k}.spv" >/dev/null
    Q4_SPECS+=("${k}:$TMP_DIR/${k}.spv:16")
done

"$TOOL_BIN" -o "$OUT_DIR/qwen4_xe3.xebin" "${Q4_SPECS[@]}"

echo "=== Compiling Mistral 5 Nano 95B-A7B GLSL -> SPIR-V -> mistral5_xe3.xebin ==="
M5_SHARED_DIR="$ROOT/src/kernels/glsl/mistral5"
M5_INTEL_DIR="$ROOT/src/kernels/intel/mistral5"
M5_SHADERS=(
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
    m5_argmax_f32
    m5_cand_compact_f32
    m5_fp8_gemv_s2
    m5_fp8_gemv_s4
    m5_bf16_gemv_s4
    m5_fp8_gemm_64
    m5_moe_combine_norm
    m5_gdp_conv_delta_h3
    m5_fp8_gemm_64x128
    m5_mxfp4_moe_w1_grouped_t32
    m5_mxfp4_moe_w2_grouped_t32
)

M5_SPECS=()
for k in "${M5_SHADERS[@]}"; do
    if [[ -f "$M5_INTEL_DIR/${k}.comp" ]]; then
        glslangValidator -V --target-env vulkan1.3 -I"$M5_INTEL_DIR" -I"$M5_SHARED_DIR" \
            "$M5_INTEL_DIR/${k}.comp" -o "$TMP_DIR/${k}.spv" >/dev/null
    else
        glslangValidator -V --target-env vulkan1.3 -I"$M5_SHARED_DIR" \
            "$M5_SHARED_DIR/${k}.comp" -o "$TMP_DIR/${k}.spv" >/dev/null
    fi
    M5_SPECS+=("${k}:$TMP_DIR/${k}.spv:32")
done

"$TOOL_BIN" -o "$OUT_DIR/mistral5_xe3.xebin" "${M5_SPECS[@]}"
