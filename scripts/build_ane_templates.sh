#!/usr/bin/env bash
# Host-only reproducible generator for weightless Apple H13 ANE matmul templates (.anect).
#
# Uses MIT-licensed `mil-hwxc` (never linked into `tako`) to emit H13 `.anec` task streams
# for the 11 Mistral 5 Nano & Qwen4-35B-A3B (M=256/die & M=128/die) FP16 matmul geometries,
# then strips the zero constant payload to store only `[168-byte AnecHeader | tsk_size bytes task stream]`
# (~84.3 KiB total across all 11 templates). At runtime, `tako` streams Block-32 FP8 (Mistral 5)
# or pre-dequantized affine-8 (Qwen4) weights into pre-mapped `map_mode=3` ANE BOs.
#
# Usage:
#   MIL_HWXC=/path/to/mil-hwxc ./scripts/build_ane_templates.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT/src/kernels/apple/anec"
MIL_HWXC="${MIL_HWXC:-$HOME/src/mil-hwx-compiler/build/mil-hwxc}"

if [[ ! -x "$MIL_HWXC" ]]; then
  echo "ERROR: mil-hwxc binary not found at $MIL_HWXC (set MIL_HWXC=/path/to/mil-hwxc)" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

python3 - "$MIL_HWXC" "$OUT_DIR" "$TMP_DIR" <<'PY'
import hashlib, os, struct, subprocess, sys

hwxc, out_dir, tmp_dir = sys.argv[1], sys.argv[2], sys.argv[3]

SHAPES = [
    (256, 2048, 8192),
    (256, 1024, 8192),
    (256, 2048, 4096),
    (256, 1024, 4096),
    (256, 2048, 3072),
    (256, 2048, 2048),
    (256, 1024, 2048),
    (256, 2048, 1024),
    (256, 512, 2048),
    (128, 2048, 8192),
    (128, 4096, 2048),
]

MIL_TMPL = """program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, [{M}, {K}]> x) {{
    bool f = const()[name = string("f"), val = bool(false)];
    bool ty = const()[name = string("ty"), val = bool(true)];
    tensor<fp16, [{N}, {K}]> w = const()[name = string("w"), val = tensor<fp16, [{N}, {K}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, [{M}, {N}]> product = matmul(transpose_x = f, transpose_y = ty, x = x, y = w)[name = string("product")];
  }} -> (product);
}}
"""

manifest = []
total_bytes = 0
for M, K, N in SHAPES:
    name = f"m{M}_k{K}_n{N}"
    wdir = os.path.join(tmp_dir, name)
    os.makedirs(os.path.join(wdir, "model"), exist_ok=True)
    os.makedirs(os.path.join(wdir, "out"), exist_ok=True)
    # Zero dummy weights (never stored in .anect; runtime overwrites weights in-place)
    w_len = N * K * 2
    hdr = b"\0" * 64 + struct.pack("<IIQQ", 0xDEADBEEF, 0, w_len, 88)
    with open(os.path.join(wdir, "model", "weights.bin"), "wb") as f:
        f.write(hdr)
        f.truncate(len(hdr) + w_len)
    mil_path = os.path.join(wdir, "prog.mil")
    with open(mil_path, "w") as f:
        f.write(MIL_TMPL.format(M=M, K=K, N=N))
    r = subprocess.run(
        [hwxc, "--mil", mil_path, "--model-root", os.path.join(wdir, "model") + "/",
         "--target", "H13", "--output", os.path.join(wdir, "out") + "/"],
        capture_output=True, text=True
    )
    if r.returncode != 0:
        raise RuntimeError(f"mil-hwxc failed on {name}: {r.stdout}{r.stderr}")
    raw = open(os.path.join(wdir, "out", "program-0.anec"), "rb").read()
    size, td_size, td_count, tsk_size, krn_size, n_in, n_out = struct.unpack_from("<QIIQQII", raw, 0)
    assert krn_size == w_len, f"{name}: krn_size {krn_size} != {w_len}"
    assert n_in == 1 and n_out == 1, f"{name}: unexpected io {n_in}/{n_out}"
    anect = raw[:168] + raw[0x1000 : 0x1000 + tsk_size]
    dst = os.path.join(out_dir, f"{name}.anect")
    with open(dst, "wb") as f:
        f.write(anect)
    h = hashlib.sha256(anect).hexdigest()
    total_bytes += len(anect)
    manifest.append((name, len(anect), td_count, tsk_size, krn_size, h))
    print(f"  wrote {name}.anect ({len(anect):6d} B, tds={td_count:2d}, tsk={tsk_size:5d}, krn={krn_size:8d}, sha256={h[:16]}...)")

print(f"Total weightless H13 templates: {total_bytes} bytes ({total_bytes/1024:.1f} KiB)")
PY
