# Apple M1 Ultra Dual-ANE Hybrid A+ Prefill (`--ane-prefill`)

Pure-Zig, zero-libc heterogeneous prefill acceleration for Mistral 5 Nano (`95B-A7B`) on Apple M1 Ultra (`48-core AGX G13D` + Dual H13J ANE `/dev/accel/accel{0,1}`), opt-in via `--ane-prefill` (default OFF).

## 1. Architecture Overview

Mistral 5 Nano has 44 layer entries (28 MoE layers: 20 `gdp_moe` + 8 `mqa_moe`; 12 `gdp_only` layers; 4 `dense_ffn_only` layers) with a **Shortcut-MoE** topology: routed MXFP4 experts read an independent `shortcut` stream and have **zero data dependency** on the Mixer projections (`wq/wk/wv/wo_gate/wo`), the post-mixer `wide_write_read_norm`, or the Shared Expert (`sh_w1/sh_w2`).

On `S=1024` bulk prefill chunks, Dual-ANE Hybrid A+ (`v2`) uses a single bank-0 `AneS1024Plan` (normalizing `gdp_bank_idx != 0` to bank 0 on entry) and accelerates both MoE and `gdp_only` layers:

```text
12 gdp_only layers (50/50 Token-Split):
  GPU gdp_proj_lo_g: tok 0..511 (wq/wk/wv/wo_gate) + full S=1024 (w_beta/w_decay)
  || Dual-ANE:       tok 512..1023 (wq/wk/wv/wo_gate, 1 half = 256/die)
  -> GPU gdp_body_g: conv1d + GDP delta + norm_out + wo + wide_write_read_norm

28 MoE layers (2-Window Shortcut-MoE + Window 2 wo/norm Offload):
  Window 1: GPU routed MoE W1 (gate_w + down_proj + router + group + mxfp4_moe_w1_grouped_t32)
         || Dual-ANE Mixer Projs (gdp_moe: wq+wk+wv+wo_gate; mqa_moe: wq)

  Mid:      GPU Mixer body ONLY (conv1d + GDP delta + norm_out OR kv_store + DSA + sparse MQA SDPA)
         || CPU NEON pre-pack BOTH wo (t3k_k2) and sh_w1 (t4k_k2/t4k_k1) into ANE template BOs

  Window 2: GPU routed MoE W2 (mxfp4_moe_w2_grouped_t32 + combine_norm + up_proj)
         || Dual-ANE wo -> NEON wide_write_read_norm (attn_out -> streams, ffn_norm -> x_norm)
            -> Dual-ANE Shared Expert (sh_w1 -> NEON (16 × tanh(max(x, 0) / 16))² -> sh_w2)

  Join:     GPU wide_write_read_norm(sh_out + routed_out -> streams + next_layer_norm)

4 dense_ffn_only layers:
  GPU dense_ffn_g (w1 + w2 + wide_write_read_norm)
```

### Key Hardware Findings (H13J ANE on Linux `ane.ko` ABI 1)
- **32 MiB H13 SRAM Sweet Spot:** `M=256/die` (`S=1024 = 2 x 256/die`) with `K <= 2048` sustains `12.3-13.4 TFLOPS` FP16 dual-die using only `~53 GB/s` (~7% of M1 Ultra UMA), avoiding the `M=512`/`K=4096` SRAM spill cliff (`4.4-5.4 TFLOPS`). `K=3072` is split into `2048 + 1024`, `K=4096` into `2048 + 2048`, and `gdp_moe.wo` (`K=1536`) is zero-padded to `2048` on `t3k_k2`, accumulated in FP32 by NEON.
- **Weightless Embedded Templates (`.anect`):** 7 Mistral 5 Nano task-descriptor templates (`76.2 KiB`; 11 embedded templates / `84.3 KiB` total in `src/kernels/apple/anec/` including the 4 Qwen4 templates, all validated by bounds checks and an 8-byte SHA-256 prefix comparison in `src/hal/apple/ane_templates.zig`). Weights are streamed in-place into pre-mapped `map_mode=3` CPU+DART cacheable BOs (`184.3 MiB/die = 368.6 MiB` total, 76 BOs) with zero `BO_INIT`/`BO_FREE` or DART TLB flushes per layer.
- **Pure NEON Post-Processing & Zero-Futex Hot Spin:**
  - `AneNeonPool` (12 threads on >=16-core hosts, 128 B cache-line separated atomics) performs Block-32 FP8 -> H13-interleaved FP16 weight packing, BF16->FP16 activation staging (`stage_x`, `stage_wo`), vectorized BF16 RNE merge (`merge_bf16` with per-partial saturation checks), vectorized `16 * tanh(x / 16)` (`fastTanhNonNegVec8`, `< 1.6e-6` max error vs `std.math.tanh`), and FP32 NEON `wide_write_read_norm` (`0-ULP` bit-exact on `streams`, `<= 1 BF16 ULP` on `x_norm`).
  - Dekker-ordered `.seq_cst` spin+futex wakeup (`HOT_SPIN_ITERS=250_000`, `~1.2 ms`) avoids futex waits when work completes within the hot spin window and falls back to futex waits after the spin limit (`setHot(true)`) and parks immediately to `0.00%` idle CPU between requests (`setHot(false)`).
- **Disjoint Scratch, `GEM_WRITEBACK` & First-Fit Dense Slabs:** When `--ane-prefill` is enabled, packed hidden-layer FP8 dense slabs + small BF16 norms (`ffn_norm.weight`) and the disjoint-MoE scratch buffer use `DRM_ASAHI_GEM_WRITEBACK` so CPU/ANE and AGX GPU share cache-coherent UMA without copying. First-fit packing across `256 MiB` dense slabs eliminates internal fragmentation (`-256 MiB` UMA, `56,261 MiB` total resident at `max_ctx=65536` with `mtp=true` + `--ane-prefill`). Dedicated `>= 256 MiB` BOs (`tok_embeddings`, `output.weight`) remain WC.

## 2. Verified Live 95B Silicon Results

Measured end-to-end over HTTP on Apple M1 Ultra (`64 GiB` UMA, `48-core AGX G13D`, Dual H13J ANE, Linux `ane.ko` ABI 1) running `tako serve /path/to/mistral5-nano-95b-a7b --backend agx --max-ctx 65536 --uma-mb 58500` with `--ane-prefill` added for the Dual-ANE runs (`mtp=true`, `temp=0.0`, `reasoning_effort=low`):

| Workload | GPU-Only (`v17`) | Dual-ANE v1 (`v19`) | Dual-ANE v2 (`v20`) | Gain vs GPU-Only |
|---|---:|---:|---:|---:|
| **20K Cold** (`19,824` tok, 19 ANE chunks) | `38.0 s` (`521 tok/s`) | `28.4 s` (`700 tok/s`) | **`26.3 s` (`754 tok/s`)** | **+44.7%** (`-11.7 s`) |
| **31K Cold** (`31,188` tok, 30 ANE chunks) | `60.5 s` (`515 tok/s`) | `45.4 s` (`687 tok/s`) | **`42.7 s` (`731 tok/s`)** | **+41.9%** (`-17.8 s`) |
| **51K Cold** (`51,468` tok, 50 ANE chunks) | `101.5 s` (`507 tok/s`) | `75.7 s` (`680 tok/s`) | **`71.4 s` (`721 tok/s`)** | **+42.2%** (`-30.1 s`) |
| **20K / 31K / 51K Decode** (`temp=0`) | `66.8 / 66.1 / 60.5` | `71.5 / 66.0 / 68.0` | **`74.0 / 73.8 / 69.7 tok/s`** | **+10–15%** |
| **Pi Fresh Session** (cross-dir `<cwd>` fix) | `3.93 / 2.09 / 1.69 s` | `3.45 / 2.20 / 1.67 s` | **`0.22 s`** (`98.8%` cached) | **15.1× faster** |
| **Pi Multi-Turn Calc** (`--thinking low`, 15/15) | `23 s` | `24 s` | **`18–22 s`** | **15/15 pass** |

Standalone `agx-mistral5-gen` (`mtp=off`, `5,108` tok cold prefill including cold graph compile & `1,012`-tok GPU tail): `567.8 tok/s` (GPU-only) -> **`771.9 tok/s`** (`+35.9%`, `16x16x16` coopmat + pure FP16 E2M1 dequant + coalesced epilogue across all 4 grouped MoE shaders `T=32`/`T=16`, `0` spills, `0-ULP` bit-exact across all `4,096` `(eb, nib)` pairs).

### Per-Chunk Timing Breakdown (`105` chunks average across 20K-51K on `tako serve`, `mtp=true`)
- `open` (`embed_wide + wide_read_norm(0)`): `0.4 ms`
- `gdp_split` (12 `gdp_only` layers, 50/50 split + GDP body): `169.7 ms` (ANE `88.9 ms`)
- `Window 1` (28 MoE layers): `433.1 ms` total (ANE `274.5 ms` — **158.6 ms slack**, 100% hidden inside GPU MoE W1)
- `Mid` (28 MoE Mixer bodies WITHOUT `wo`/`wide_write_read_norm`): `277.5 ms` (down from `330.1 ms` in v1; `wo` + `sh_w1` pre-pack hidden inside Mid)
- `Window 2` (28 MoE layers): `399.5 ms` total (ANE `wo` + NEON `wide_write_read_norm` + ANE `sh_w1/sh_w2` = `221.8 ms` — **177.7 ms slack**, 100% hidden inside GPU MoE W2)
- `post` (28 MoE joins + 4 `dense_ffn_only` layers): `91.4 ms`
- **Main chunk total:** `1,371.6 ms/chunk` (down from `1,467.1 ms/chunk` in v1, `-95.5 ms/chunk`; `v21` `16x16x16` + FP16-dequant MoE saves another `~10 ms/chunk` on `S=1024` and `~14 ms` on `S=558` Pi turns).

### Safety, Numerics & Fault Recovery
- **105 full `S=1024` chunks (`107,520` tokens):** `nf=0` non-finite outputs, `max|x|=111.000`, `max|y|=983.000` (66x below FP16 max `65504`), `quarantined=false`.
- **Saturation Quarantine Policy:** Any ANE submit error, non-finite output, or activation/partial magnitude `>= 32768` (approximately half the maximum finite FP16 value) permanently quarantines the ANE rig until process restart, routing all subsequent work to GPU.
- **Zero-Alloc, Zero-Double-Update Mid-Chunk Recovery:** All fallback graphs (`fb_gdp_hi_g`, `fb_w1_g`, `fb_wo_g`, `fb_w2_g`) are precompiled at plan creation. Every recovery branch waits all in-flight GPU work first:
  - `gdp_only` fault -> `fb_gdp_hi_g` (tok `512..1023` only)
  - Window 1 fault -> `fb_w1_g`
  - Window 2 `runWo` fault (before `streams` is touched) -> `fb_wo_g` + `fb_w2_g`
  - Window 2 `runSharedExpert` fault (after NEON updated `streams` + `x_norm` once) -> `cpuStoreFence()` + `fb_w2_g` ONLY (zero double-update!)
  - All 4 fault stages (`gdp`, `w1`, `wo`, `sh`) are CLI-injectable (`--ane-fault-stage <stage> --ane-fault-mi <idx>` on the first ANE chunk, using the zero-based layer-entry index of a `gdp_only` layer for `gdp` and the zero-based MoE index for `w1`, `wo` or `sh`) and verified on 95B silicon to match no-fault greedy output and tear down cleanly.
- **Idle CPU & Teardown:** `0.00%` idle CPU between requests; `active_allocs=0`, `live_binds=0`, `wedged=0/0`, zero kernel warnings.

## 3. Usage & Build

```bash
# Run server with opt-in Dual-ANE Hybrid A+ prefill
tako serve <model_dir> --backend agx --max-ctx 65536 --uma-mb 58500 --ane-prefill

# Standalone CLI generation with ANE phase telemetry
tako agx-mistral5-gen --model /path/to/mistral5-nano-95b-a7b --max-ctx 8192 --ane-prefill --prompt "$(cat /path/to/long-prompt.txt)"  # Use 1,025–8,000 encoded tokens.

# Use more than 1,024 encoded tokens so a full non-final ANE chunk reaches the injection point.
tako agx-mistral5-gen --model /path/to/mistral5-nano-95b-a7b --ane-prefill --ane-fault-stage sh --ane-fault-mi 0 --prompt "$(cat /path/to/long-prompt.txt)"

# Regenerate embedded weightless H13 .anect templates (requires mil-hwxc)
./scripts/build_ane_templates.sh
```

Both `aarch64-linux-none` and `x86_64-linux-none -Dcpu=x86_64_v3` builds remain 100% static zero-libc ELFs (`readelf -d zig-out/bin/tako` -> `There is no dynamic section in this file.`).

## 4. Roadmap — Next Steps When Returning to Mistral 5 Nano

Empirical profiling across `v19`–`v21` pinned down the exact remaining bottlenecks (1,372 ms/chunk + ~52 ms outside-chunk overhead):

1. **Decode throughput on Pi reasoning turns (highest real-world agent ROI):**
   - Mistral 5 Nano on AGX already switches between `S=2` MTP and `S=4` Prompt-Lookup in `src/server/speculate.zig`. Reflex selects when to verify three history drafts. Compare `mtp_acc` and `lookup_s4` by reasoning and tool-call phase. Native three-token MTP drafting remains a separate experiment.
   - Optional default `reasoning_effort: "low"` toggle in `integrations/pi/tako-provider.ts` (cuts Pi multi-turn wall time from ~64–81 s to ~18–22 s on coding tasks).
2. **`4 dense_ffn_only` 50/50 GPU+ANE split (~`-35 to -40 ms/chunk`, `-2.0 s` at 51K):**
   - Currently `~83 ms/chunk` inside `post=91.4 ms`. Can split tok `0..511` (GPU) || tok `512..1023` (Dual-ANE using existing `t8k` + `t3k` templates, 6 K-splits on `w2` accumulated in FP32, zero new ANE BOs).
3. **Breaking the 512-expert MXFP4 tile-count floor (`~735 ms/chunk` = 54% of chunk time):**
   - `v21` proved `mxfp4_moe_w1/w2_grouped_t32` is floored by 512-expert MXFP4 dequant+stream work per tile (`~20` tokens/expert at `S=1024`), not epilogue or scale loads; and G13X has a hard occupancy cliff above `88` GPRs.
   - Next structural lever: **`S=2048` (`TILE_T=64` two-pass or double-tile)** halves MXFP4 weight reads/dequants per token across all 512 experts (watch UMA headroom ~+300 MiB and abort latency), OR **cross-chunk wavefront pipelining** (overlapping layer `L` of chunk `c+1` with layer `L` of chunk `c` to hide non-MoE dense layers behind adjacent chunk MoE).
4. **Pi `512..1023`-token turn deltas & `mtp_observe` profiling:**
   - Measure exact `mtp_observe(S=1024)` dispatch time (verify why ~52 ms/chunk sits outside `m5_ane_plan.executeS1024Chunk`).
   - Only add an ANE path for `512..1023` deltas if implemented as **1 exact-S GPU sweep + padded ANE wave** (never `512 + remainder`, which double-sweeps all 512 experts).
