#!/usr/bin/env bash
set -euo pipefail

# Pinned zero-CUDA-runtime NVCC build recipe for NVIDIA SM86 (Ampere) and SM120 (Blackwell) CUBINs.
# Exact IEEE FP32 is mandatory for production cubins (--use_fast_math is forbidden).
NVCC="${NVCC:-/opt/cuda/bin/nvcc}"
if [[ "${USE_FAST_MATH:-0}" != "0" ]]; then
  echo "ERROR: USE_FAST_MATH is forbidden for production cubins (exact-IEEE parity invariant)." >&2
  exit 1
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

mkdir -p "${ROOT_DIR}/src/kernels/nv/cubin"

for arch in sm_86 sm_120; do
  out="${ROOT_DIR}/src/kernels/nv/cubin/qwen4_${arch}.cubin"
  "${NVCC}" --cubin -O3 -arch="${arch}" \
    -o "${out}" \
    "${ROOT_DIR}/src/kernels/nv/qwen4_kernels.cu"
  echo "Built ${out} ($(stat -c%s "${out}") bytes, exact-IEEE)"

  out_m5="${ROOT_DIR}/src/kernels/nv/cubin/mistral5_${arch}.cubin"
  "${NVCC}" --cubin -O3 -arch="${arch}" \
    -o "${out_m5}" \
    "${ROOT_DIR}/src/kernels/nv/mistral5_kernels.cu"
  echo "Built ${out_m5} ($(stat -c%s "${out_m5}") bytes, exact-IEEE)"
done
