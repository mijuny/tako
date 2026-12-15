#!/usr/bin/env bash
set -euo pipefail

# Pinned zero-ROCm Clang build recipe for AMDGPU GFX1200 (RDNA4) HSACO code objects.
# Requires only standard LLVM Clang with AMDGPU target support (no ROCm / HIP / device-libs).
CLANG="${CLANG:-clang}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

mkdir -p "${ROOT_DIR}/src/kernels/amd/hsaco"

"${CLANG}" \
  -target amdgcn-amd-amdhsa \
  -mcpu=gfx1200 \
  -O3 \
  -nogpulib \
  -Xclang -fvisibility=default \
  -o "${ROOT_DIR}/src/kernels/amd/hsaco/test_gfx1200.hsaco" \
  "${ROOT_DIR}/src/kernels/amd/test_kernels.c"

echo "Built ${ROOT_DIR}/src/kernels/amd/hsaco/test_gfx1200.hsaco ($(stat -c%s "${ROOT_DIR}/src/kernels/amd/hsaco/test_gfx1200.hsaco") bytes)"

"${CLANG}" \
  -target amdgcn-amd-amdhsa \
  -mcpu=gfx1200 \
  -O3 \
  -nogpulib \
  -ffp-contract=off \
  -fno-math-errno \
  -Xclang -fvisibility=default \
  -o "${ROOT_DIR}/src/kernels/amd/hsaco/qwen4_gfx1200.hsaco" \
  "${ROOT_DIR}/src/kernels/amd/qwen4_gfx1200.c"

echo "Built ${ROOT_DIR}/src/kernels/amd/hsaco/qwen4_gfx1200.hsaco ($(stat -c%s "${ROOT_DIR}/src/kernels/amd/hsaco/qwen4_gfx1200.hsaco") bytes)"
