#!/usr/bin/env bash
# Offline host-only AOT compiler for Intel Panther Lake NPU 5 (`8086:b03e`) `.npuet` templates.
# Uses a userspace OpenVINO + intel-npu-compiler SDK cache (default: $HOME/.cache/tako-npu-sdk/usr)
# or system `/usr`. The `tako` runtime binary itself NEVER links OpenVINO or Level Zero.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${NPU_SDK_DIR:-$HOME/.cache/tako-npu-sdk/usr}"
if [[ ! -f "$SDK/lib/libopenvino_c.so" && -f "/usr/lib/libopenvino_c.so" ]]; then
    SDK="/usr"
fi

if [[ ! -f "$SDK/lib/libopenvino_c.so" ]]; then
    echo "ERROR: OpenVINO C library not found under $SDK/lib (set NPU_SDK_DIR or populate ~/.cache/tako-npu-sdk)" >&2
    exit 1
fi

OV_PLUGIN_DIR="$(dirname "$(find "$SDK/lib" -maxdepth 2 -name 'libopenvino_intel_npu_plugin.so' | head -n1)")"
TOOL_DIR="$ROOT/tools/npu_aot_compile"
TOOL="$TOOL_DIR/npu_aot_compile"
OUT_DIR="$ROOT/src/kernels/intel/npuet"
mkdir -p "$OUT_DIR"

echo "=== Building host-only tools/npu_aot_compile ==="
gcc -O2 -Wall -Wextra \
    -I"$SDK/include" \
    "$TOOL_DIR/npu_aot_compile.c" \
    -L"$SDK/lib" -lopenvino_c \
    -Wl,-rpath,"$SDK/lib:$OV_PLUGIN_DIR" \
    -o "$TOOL"

echo "=== Compiling Panther Lake NPU 5 runtime-weight MatMul templates -> qwen4_npu5.npuet ==="
LD_LIBRARY_PATH="$SDK/lib:$OV_PLUGIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
ZE_ENABLE_ALT_DRIVERS="$SDK/lib/libze_intel_npu.so.1" \
    "$TOOL" -o "$OUT_DIR/qwen4_npu5.npuet" --jsm 4.17 --nnrt 11.15
