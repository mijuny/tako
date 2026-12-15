#!/usr/bin/env python3
"""Milestone 0 parity verification: nanovk BDA Vulkan kernels vs omarchy-mlx."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np


def bf16_bytes(arr: mx.array) -> bytes:
    arr = arr.astype(mx.bfloat16)
    mx.eval(arr)
    return np.asarray(arr.view(mx.uint16)).tobytes()


def load_bf16(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(path.read_bytes(), dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def main() -> int:
    exe = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/mikko/src/nanovk/zig-out/bin/nanovk")
    mx.random.seed(42)

    with tempfile.TemporaryDirectory(prefix="nanovk_parity_") as tmp:
        d = Path(tmp)

        # 1. RMSNorm: rows=4, dim=2304, eps=1e-6
        rms_x = mx.random.normal((4, 2304)).astype(mx.bfloat16)
        rms_w = (1.0 + 0.1 * mx.random.normal((2304,))).astype(mx.bfloat16)
        rms_ref = mx.fast.rms_norm(rms_x, rms_w, eps=1e-6)
        mx.eval(rms_x, rms_w, rms_ref)
        (d / "rms_x.bin").write_bytes(bf16_bytes(rms_x))
        (d / "rms_w.bin").write_bytes(bf16_bytes(rms_w))

        # 2. QMM Affine4 g=32 & g=64: S=2, M=1024, K=2048
        aff_refs = {}
        for gs, tag in ((32, "aff32"), (64, "aff64")):
            x = (0.25 * mx.random.normal((2, 2048))).astype(mx.bfloat16)
            w_fp = (0.1 * mx.random.normal((1024, 2048))).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w_fp, group_size=gs, bits=4, mode="affine")
            y_ref = mx.quantized_matmul(x, wq, scales=sc, biases=bi, transpose=True, group_size=gs, bits=4, mode="affine")
            mx.eval(x, wq, sc, bi, y_ref)
            (d / f"{tag}_x.bin").write_bytes(bf16_bytes(x))
            (d / f"{tag}_w.bin").write_bytes(np.asarray(wq).tobytes())
            (d / f"{tag}_s.bin").write_bytes(bf16_bytes(sc))
            (d / f"{tag}_b.bin").write_bytes(bf16_bytes(bi))
            aff_refs[tag] = np.asarray(y_ref.astype(mx.float32))

        # 3. QMM NVFP4 g=16 with global_scale=0.375: S=2, M=2304, K=2304
        nx = (0.25 * mx.random.normal((2, 2304))).astype(mx.bfloat16)
        nw_fp = (0.1 * mx.random.normal((2304, 2304))).astype(mx.bfloat16)
        nwq, nsc = mx.quantize(nw_fp, group_size=16, bits=4, mode="nvfp4")
        ny_ref = mx.quantized_matmul(nx, nwq, scales=nsc, transpose=True, group_size=16, bits=4, mode="nvfp4")
        ny_ref = (ny_ref.astype(mx.float32) * 0.375).astype(mx.bfloat16)
        mx.eval(nx, nwq, nsc, ny_ref)
        (d / "nvfp4_x.bin").write_bytes(bf16_bytes(nx))
        (d / "nvfp4_w.bin").write_bytes(np.asarray(nwq).tobytes())
        (d / "nvfp4_s.bin").write_bytes(np.asarray(nsc).tobytes())
        nv_ref_np = np.asarray(ny_ref.astype(mx.float32))

        # Run nanovk on Borealis Vulkan
        env = os.environ.copy()
        env["VK_ICD_FILENAMES"] = "/home/mikko/src/mesa-borealis-icd/install/share/vulkan/icd.d/asahi_icd.aarch64.json"
        env["AGX_HOIST_ADDR"] = "1"
        env["AGX_SMART_WAITS"] = "1"
        subprocess.run([str(exe), "parity", str(d)], check=True, env=env)

        checks = [
            ("rms_norm (4x2304)", np.asarray(rms_ref.astype(mx.float32)), load_bf16(d / "rms_out_vk.bin", (4, 2304)), 1e-2),
            ("qmm_affine4 g=32 (2x1024x2048)", aff_refs["aff32"], load_bf16(d / "aff32_y_vk.bin", (2, 1024)), 2e-2),
            ("qmm_affine4 g=64 (2x1024x2048)", aff_refs["aff64"], load_bf16(d / "aff64_y_vk.bin", (2, 1024)), 2e-2),
            ("qmm_nvfp4 g=16 (2x2304x2304)", nv_ref_np, load_bf16(d / "nvfp4_y_vk.bin", (2, 2304)), 2e-2),
        ]

        all_ok = True
        for name, ref, got, tol in checks:
            diff = np.abs(ref - got)
            max_abs = float(np.max(diff))
            mean_abs = float(np.mean(diff))
            cos = float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
            ok = max_abs <= tol and cos >= 0.99999
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] {name:34s} | max_abs={max_abs:.6f} | mean_abs={mean_abs:.6f} | cos={cos:.8f}")
            if not ok:
                all_ok = False
        return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
