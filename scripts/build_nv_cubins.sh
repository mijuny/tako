#!/usr/bin/env bash
set -euo pipefail

# Pinned zero-CUDA-runtime NVCC build recipe for NVIDIA SM86 (Ampere) and SM120 (Blackwell) CUBINs.
# Default math mode is standard IEEE/CUDA FP32 (set USE_FAST_MATH=1 to opt into --use_fast_math).
NVCC="${NVCC:-/opt/cuda/bin/nvcc}"
USE_FAST_MATH="${USE_FAST_MATH:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

EXTRA_FLAGS=()
if [[ "${USE_FAST_MATH}" == "1" ]]; then
  EXTRA_FLAGS+=(--use_fast_math)
fi

mkdir -p "${ROOT_DIR}/src/kernels/nv/cubin"

for arch in sm_86 sm_120; do
  out="${ROOT_DIR}/src/kernels/nv/cubin/qwen4_${arch}.cubin"
  "${NVCC}" --cubin -O3 -arch="${arch}" "${EXTRA_FLAGS[@]}" \
    -o "${out}" \
    "${ROOT_DIR}/src/kernels/nv/qwen4_kernels.cu"
  echo "Built ${out} ($(stat -c%s "${out}") bytes, fast_math=${USE_FAST_MATH})"
done
