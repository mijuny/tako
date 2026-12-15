#!/usr/bin/env python3
"""Verify nanovk Qwen4-35B-A3B end-to-end logits & 64-token greedy parity vs mlx-lm."""
import os, subprocess, tempfile, time
import numpy as np
import mlx.core as mx
from mlx_lm import load

MODEL_DIR = "/home/mikko/models/qwen4-35b-a3b-oq4e-mtp"
NANO_BIN = "/home/mikko/src/nanovk/zig-out/bin/nanovk"
BOREALIS_ICD = "/home/mikko/src/mesa-borealis-icd/build/src/asahi/vulkan/asahi_icd.aarch64.json"
MAX_TOK = 64

# Chat-formatted test prompt
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
prompt_text = "<|im_start|>user\nExplain why unified memory matters for LLM inference in 2 sentences.<|im_end|>\n<|im_start|>assistant\n"
prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
ids_csv = ",".join(str(x) for x in prompt_ids)
print(f"Prompt ({len(prompt_ids)} tok): {ids_csv}")

# 1. Run nanovk FIRST (so we never hold two 20-35 GB models in RAM at once!)
with tempfile.TemporaryDirectory() as td:
    logits_path = os.path.join(td, "q4_logits.bin")
    env = os.environ.copy()
    env["VK_DRIVER_FILES"] = BOREALIS_ICD
    env["AGX_HOIST_ADDR"] = "1"
    env["AGX_SMART_WAITS"] = "1"
    cmd = [NANO_BIN, "qwen4-gen", MODEL_DIR, ids_csv, str(MAX_TOK), logits_path]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    print("=== nanovk output ===")
    print(p.stderr.strip())
    nano_logits = np.fromfile(logits_path, dtype=np.float32)
    nano_ids = []
    for line in p.stderr.splitlines():
        if line.startswith("Generated IDs:"):
            nano_ids = [int(x) for x in line.split(":", 1)[1].strip().split()]

# 2. Run mlx-lm Qwen4-35B-A3B
print("\n=== Running mlx-lm Qwen4-35B-A3B reference ===")
model, _ = load(MODEL_DIR)
cache = model.make_cache()
x = mx.array([prompt_ids], mx.uint32)
logits = model(x, cache=cache)
mx.eval(logits)
mlx_logits = np.asarray(logits[0, -1].astype(mx.float32))

# Compare logits
cos = float(np.dot(nano_logits, mlx_logits) / (np.linalg.norm(nano_logits) * np.linalg.norm(mlx_logits) + 1e-12))
max_abs = float(np.max(np.abs(nano_logits - mlx_logits)))
nano_top5 = np.argsort(-nano_logits)[:5].tolist()
mlx_top5 = np.argsort(-mlx_logits)[:5].tolist()
print(f"Logits cosine : {cos:.8f}")
print(f"Logits max_abs: {max_abs:.6f}")
print(f"nano top-5    : {nano_top5}")
print(f"mlx  top-5    : {mlx_top5}")

# Generate 64 greedy tokens in mlx-lm
cur = int(mlx_top5[0])
mlx_ids = [cur]
t0 = time.perf_counter()
for _ in range(MAX_TOK - 1):
    out = model(mx.array([[cur]], mx.uint32), cache=cache)
    cur = int(mx.argmax(out[0, -1], axis=-1).item())
    mlx_ids.append(cur)
t1 = time.perf_counter()
print(f"mlx-lm decode ({MAX_TOK-1} tok): {(MAX_TOK-1)/(t1-t0):.2f} tok/s ({(t1-t0)*1e3/(MAX_TOK-1):.2f} ms/tok)")

matches = sum(a == b for a, b in zip(nano_ids, mlx_ids))
first_diff = next((i for i, (a, b) in enumerate(zip(nano_ids, mlx_ids)) if a != b), None)
print(f"Greedy token parity: {matches}/{MAX_TOK} exact matches (first_diff={first_diff})")
print("Decoded nano:", repr(tok.decode(nano_ids)))
if first_diff is not None:
    print("Decoded mlx :", repr(tok.decode(mlx_ids)))
