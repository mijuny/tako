# Bare-Metal Apple AGX G13D + Dual-ANE Backend (`tako` — Qwen4-35B-A3B)

Standalone, pure-Zig, zero-libc bare-metal inference backend for **Apple Silicon AGX G13D + Dual-ANE** (tested on Apple M1 Ultra, 48 GPU cores @ `1.296 GHz`, Dual-ANE `/dev/accel/accel0` + `/dev/accel/accel1`, `62 GiB` UMA, Asahi Linux DRM `/dev/dri/renderD128`) running **Qwen4-35B-A3B** (`oQ4e-mtp`) with a server limit of **131,072 tokens** subject to available UMA, benchmarked at **98,304 tokens** in unified memory with zero external `.anec` bundles, zero `libane.so`, zero `libvulkan`, and zero `libc`.

---

## 1. Architecture Overview

### Zero-Libc Bare-Metal AGX + Dual-ANE HAL (`src/hal/apple/`)
- **Direct Linux Asahi DRM (`asahi_abi.zig`, `agx_device.zig`, `cdm.zig`, `replay.zig`):** Talks directly to `/dev/dri/renderD*` with `16 KiB` UAT pages, 40-bit GPU VA space, hardcoded `DRM_ASAHI_PRIORITY_LOW` for desktop compositor safety, `--uma-mb` admission guard, `1 GHz` GPU timestamps, fault quarantine, and strict teardown (`active_allocs=0, active_syncobjs=0, live_binds=0`). Full 40-layer S=1 and fused S=2 MTP decode passes execute in **one** `DRM_IOCTL_ASAHI_SUBMIT`.
- **Weightless Resident-BO Dual-ANE Prefill (`src/hal/apple/ane_*.zig`, `src/models/qwen4_ane_prefill.zig`):** Zero-libc Linux `IOCTL_ANE_*` interface (`omarchy-ane`, driver name `ane`, ABI major 1, with `areBothDiesHealthyDvfs()` checking both dies at initialization) with embedded weightless H13 `.anect` templates and 8-thread parallel init-time `packAffine8H13` dequantization (`~6.5 s` cold server load). In `.full_dense` mode (`~2.04 GiB/die` resident BOs), Dual-ANE overlaps `shared_expert` (40L), GDN `in_proj_z` (30L), 50/50 GDN `in_proj_qkv` (30L), and 50/50 FullAttn `q_proj` (10L) with GPU stages, guarded by branchless `umax.8h` NEON saturation/NaN checks (`|x| >= 32768`, `Inf`, `NaN`), 2-thread-per-die `OutConvHelper` output conversion, and startup selection of `.full_dense`, `.se_only` or GPU-only according to DVFS health, memory and initialization success, plus lazy GPU fallback on runtime ANE failure. Zero external `.anec` files or `libane.so` dependencies.
- **44 Zero-Spill Native G13X Shaders (`src/kernels/apple/qwen4/`, `qwen4_g13x.agxbin`):** Host-only AOT GLSL → SPIR-V → G13X compilation (`scripts/build_agx_bins.sh`) with offline unit-test verification (`src/kernels/apple/qwen4_abi.zig`): **`spills == 0`, `scratch_size == 0`, `preamble_scratch_size == 0`**, and explicit std430 push-constant offset assertions.

### Qwen4-35B-A3B Engine (`src/models/qwen4_agx.zig`)
- **Weights & UMA Footprint (`--max-ctx 98304`, MTP on, `.full_dense` Dual-ANE on):**
  - `20,560 MiB` quantized `oQ4e-mtp` weights (first-fit 256 MiB UMA slabs, zero-copy mmap PLE 128-shard n-gram table)
  - Measured AGX and ANE allocations of **`26,118 MiB` (`25.5 GiB`)** at `--max-ctx 98304` (`22,475 MiB` in `.se_only`), leaving ~36 GiB nominally before resident PLE pages, host allocations and OS use
  - Cold startup + 8-thread ANE pack + full `warmupGraphs()` time: **`6.49 s`**
- **Prefill Architecture (`S = 512` chunks, `.full_dense` Dual-ANE overlap):**
  - **SLC-Tiled 3-Pass Exact-FP32 Prefill Attention (`K_SUPER = 1024`, 32 MiB SLC resident) + Fused `pos0 == 0` Tail:** For `pos0 > 0`, splits `q4_attn_qk_gemm` (12 KiB SMEM, 104 GPRs) + `q4_attn_softmax` (exact FP32 online max/sum → FP16 `P * v_scale * 64`, 48 GPRs) + `q4_attn_pv_gemm` (12 KiB SMEM, 104 GPRs), cutting 51K attention across 10 layers **2.21×** (`1,296 ms → 589 ms`). For `pos0 == 0`, pre-compiled `attn_pos0_tail_gpu` fuses `qk_rope + attn_flash_q8 + o_proj + hc_inject + mlp_hc` into a single GPU submit (`0 ms` compile).
  - **Core-Filling Small-M, Tiny-M & Wide Affine-8 GEMMs:**
    - `q4_qmm_affine8_gemm` (`BM=64, BS=128, BK=32`, 96 GPRs, bank-padded `13,056 B` SMEM, direct-register `frag_rc` epilogue with zero `sOut` barriers).
    - `q4_qmm_affine8_gemm_m32` (`BM=32, BS=32, BK=64`, 92 GPRs, `8,960 B` bank-padded SMEM, `128-bit uvec4` weight loads, half K-loop barriers, `144 WGs = 3.00` exact waves on 48 cores).
    - `q4_qmm_affine8_small_m` (`M <= 32, S >= 16`, 0 B SMEM, 72 GPRs, pure `subgroupAdd` with exact FP16 weight dequant parity for `hc.inject`, `in_proj_a/b`, and `sh_expert_gate` — cutting `hc.inject` 2.9×).
    - Raises the fixed `S=512` 40-layer trunk ceiling from `960 tok/s` (`533 ms`) to **`1,176.3 tok/s` (`435.3 ms`)** and real end-to-end `S=512` `pos=0` MTP prefill to **`1,121.5 tok/s` (`456.5 ms`)**!
  - **Dual-ANE `.full_dense` Overlap:** `SE512` (`0.63 ms`), `GDN_Z512` (`0.83 ms`), and `LIN_256x8K` (`1.32 ms`) overlap concurrently with GPU routed MoE, GDN core, and lower-half QKV/Q projections, with automatic `.se_only` / lazy GPU fallback.
- **Decode & Native MTP Architecture (`S = 1`, `S = 2` fused verify+draft):**
  - **3-Pass High-Occupancy Long-Context Decode Attention (`pos ≥ 8192`, `bk ≥ 4`, zero extra UMA bytes):**
    - `q4_attn_qk_dec` (`BM_Q=16, BN_K=128, BK_D=32`, 10 KiB SMEM, 80 GPRs, 3 WGs/core, padded stride `136`, fused 2-shuffle `subgroupShuffleXor(1,8)` per-WG exact row max → `attn_o_acc`).
    - `q4_attn_softmax_dec` (1-pass Split-K `sm_splits=16` → 256/512 WGs saturating all 48 cores, 48 GPRs, dedicated `s_max_wg` publication → `attn_ml` `l_part`).
    - `q4_attn_pv_dec` (full-256-dim `BK_K=16` tile, 8.75 KiB SMEM, 92 GPRs, padded stride `264`, 100% coalesced 256B/key V loads, 48-core wave-aligned `48`/`72` splits → `attn_split` + reduce & sigmoid gate).
    - Cuts `SDPA@51K` (S=2, 10 layers) from **`26.5 ms` (scalar) / `6.14 ms` (208-GPR coopmat) → `4.57 ms`**, reducing `21K → 56K` decode drop to just **-13%**.
  - **High-Occupancy Decode Kernels:** 48-GPR S=1 `q4_qmm_affine6`, single-unpack `q4_qmm_affine6_s2`, 50-GPR 0-SMEM `q4_moe_down_fused`, 64-GPR `q4_sh_gate_up` with `sh_down` overlapped alongside `moe_router(phase=1)`, 16 KiB 2-WG/core `q4_hc_norm_down`, and `cand_compact` overlapped concurrently with MTP draft.
  - **Startup `warmupGraphs()`:** Pre-compiles ANE chunk graphs (both GDN banks), S=1 decode graphs (even without MTP), S=2 MTP graphs, `mtp_init`/`mtp_redraft`, and both `rollback_graphs[bank][bk][0..1]` (`draft_next=false/true`) with graceful UMA-budget fallback — eliminating cold ANE compile stalls (`+2.3 s`) and mid-decode `think_cap` graph-compile dips.
- **Server & Multi-Slot Prefix Cache (`src/server/cache.zig`, `src/server/inference.zig`):**
  - Self-contained `AgxQwen4PrefixSnapshot` (Q8_0 KV + GDN recurrent states + PLE conv state + MTP tail/KV) under the multi-tier LRU `PrefixCache` (system/LCP + prompt-end + turn-end slots) — `21K + 34K + 56K` prompts coexist simultaneously with **`0.07–0.12 s`** repeat TTFT.
  - Dual-stack HTTP/1.1 + SSE (`--host ::`), `ThinkingBudget` answer protection (positive caps reserve `max(3, min(512, effective_max / 4))` when possible, while uncapped reasoning uses effort-specific limits), and `min_p` sampling aligned across GPU candidate compaction and CPU fallback.

---

## 2. Verified Head-to-Head Benchmarks: `tako` vs `nanovk` (Apple M1 Ultra, 48 Cores, 62 GiB UMA)

Measured end-to-end over LAN HTTP/SSE using the identical benchmark suite (same model weights `qwen4-35b-a3b-oq4e-mtp`, same prompts, same client harness). `tako` ran `--backend agx --max-ctx 98304 --uma-mb 54000 --ane-prefill` (`mtp=true`); `nanovk` ran with Vulkan + external `.anec` SE offload.

### Head-to-Head Scorecard (`tako v5` vs `nanovk`)

| Workload | `nanovk` (Round 0) | `tako v4` (`e8ca518`) | `tako v5` (Gate 5 `.full_dense`, Round 5) | Result (`tako v5` vs `nanovk`) |
|---|---:|---:|---:|---|
| **Exact `S=512` `pos=0` Prefill (CLI)** | `1,088–1,092 tok/s` (`468.9–472.3 ms`) | `~938 tok/s` (`545 ms`) | **`1,121.5 tok/s` (`456.5 ms`, incl. MTP observe!)** | **`tako` +30 tok/s faster (zero `.anec`!)** |
| **4.8K–9.4K Cold Prefill (LAN)** | — | — | **`950–959 tok/s`** (`4.97 s` / `9.91 s`) | **Peak LAN prefill sweet spot** |
| **21K Cold Prefill** (`21,435` tok) | `662 tok/s` (`32.4 s`) | `723 tok/s` (`29.6 s`) | **`809 tok/s` (`26.5 s`)** | **`tako` +22% faster (-5.9 s)** |
| **34K Cold Prefill** (`33,793` tok) | `566 tok/s` (`59.7 s`) | `664 tok/s` (`50.9 s`) | **`768 tok/s` (`44.0 s`)** | **`tako` +36% faster (-15.7 s)** |
| **56K Cold Prefill** (`55,794` tok) | `431 tok/s` (`129.4 s`) | `571 tok/s` (`97.7 s`) | **`642 tok/s` (`87.0 s`; CLI `666.6 tok/s`)** | **`tako` +49% faster (-42.4 s)** |
| **Repeat 56K Total Wall** | `136 s` (no cache) | `5.8 s` (`0.11 s` TTFT) | **`5.7 s`** (`0.11 s` TTFT) | **`tako` 23.9× faster** |
| **21K + 34K + 56K Coexistence** | None (cold every time) | 3/3 HIT (`0.07–0.12 s`) | **3/3 HIT (`0.07–0.14 s` TTFT)** | **`tako` >1,000× TTFT** |
| **21K Decode** (`temp 0.0`, 600 tok) | `73.4 tok/s` | `80.4 tok/s` (`81.4` srv) | **`85.8 tok/s`** (`87.0` server) | **`tako` +16.9% faster (+18.5% srv)** |
| **34K Decode** (`temp 0.0`, 400 tok) | `64.1 tok/s` | **`75.9 tok/s`** (`77.7` srv) | `70.3–75.9 tok/s` | **`tako` +18% faster** |
| **56K Decode** (`temp 0.0`, 400 tok) | `58.4 tok/s` | `69.8 tok/s` (`71.8` srv) | **`71.7 tok/s`** (`74.0` server) | **`tako` +22.8% faster (+26.7% srv)** |
| **Needle Retrieval @ 400/600 tok** | `0/3` FAIL (CoT loop) | **`3/3` PASS** | **`3/3` PASS** (`ThinkingBudget`) | **`tako` 3/3 vs 0/3** |
| **Short Decode, Fib (`T=0.0`)** | `~95 tok/s` | `107.0 tok/s` | **`112.4 tok/s`** (server) | **`tako` +18% faster** |
| **Short Decode (`T=0.0` / `0.2` / `0.8`)** | `87.6 / 84.0 / 82.1` | `86.4 / 84.4 / 81.5` | **`89.4 / 86.4 / 84.9`** (warm server) | **`tako` faster** |
| **Concurrency (`3×400`, FIFO wall)** | `14.2 s` (`85–93.5 tok/s`) | **`13.5 s`** (`86–94.5`) | `14.1–14.3 s` (`83–89.4 tok/s`) | **Parity** |
| **Fresh Agent Turn-1 (`2,130` tok, S2/S3)** | `3.13 / 3.02 s` | `0.37 / 0.34 s` | **`0.36 / 0.37 s`** prefill | **`tako` 8.5× faster on S2+** |
| **Multi-File Agent Coding (15/15 tests)** | `21 s` def / `34 s` low | `28 s` def / `18–28 s` low | **`23 s` low** (`80–102 tok/s`) | **`tako` fastest low-thinking** |
| **Binary & Runtime Dependencies** | Dynamic Vulkan + `libane.so` + `.anec` | 100% static ELF | **100% static zero-libc ELF** | **Zero external runtime deps** |

### Optimization Progression (`v1 → v2 → v3 → v4 → v5`)

| Metric | `v1` (`5f25c5b`) | `v2` (`526481e`) | `v3` (`6430b38`) | `v4` (`e8ca518`) | `v5` (Gate 5) |
|---|---:|---:|---:|---:|---:|
| **Exact `S=512` `pos=0` Prefill** | `~660 tok/s` | `~740 tok/s` | `~938 tok/s` | `~938 tok/s` | **`1,121.5 tok/s`** |
| **21K Cold Prefill** | `478 tok/s` | `545 tok/s` | `724 tok/s` | `723 tok/s` | **`809 tok/s`** |
| **34K Cold Prefill** | `434 tok/s` | `471 tok/s` | `664 tok/s` | `664 tok/s` | **`768 tok/s`** |
| **56K Cold Prefill** | `346 tok/s` | `374 tok/s` | `570 tok/s` | `571 tok/s` | **`642 tok/s`** (`666.6` CLI) |
| **21K Decode (`T=0.0`)** | `66.2 tok/s` | `66.7 tok/s` | `75.9 tok/s` | `80.4 tok/s` | **`85.8 tok/s`** (`87.0` srv) |
| **56K Decode (`T=0.0`)** | `61.5 tok/s` | `62.2 tok/s` | `59.6 tok/s` | `69.8 tok/s` | **`71.7 tok/s`** (`74.0` srv) |
| **2.2K Cold Agent Prefix** | `3.65 s` | `5.86 s` | `3.07 s` | `3.08 s` | **`2.65 s`** (warm) |

### Determinism, Fault-Injection & Parity Verification
- **CLI parity (`agx-qwen4-gen --ane-prefill --parity --mtp`):**
  - Exact `S=512` `pos=0`: **`456.5 ms` (`1,121.5 tok/s` MTP prefill)**, **`mtp_mismatches=0/8, snap_mismatches=0/8`**.
  - Short `1,931`-tok (`3×512 + 395`): GPU-only vs `.full_dense` ANE match `first_tok=17, max_logit=25.125` identically to 3 decimal places (`1,040.1 tok/s`), **`mtp_mismatches=0/10, snap_mismatches=0/10`**.
  - Long-context `28,044`-tok needle (`4821-KORPPI`): prefill **`848.4 tok/s`**, `MTP` decode **`82.1 tok/s`**, **`mtp_mismatches=0/10, snap_mismatches=0/10`**.
  - Long-context `56,044`-tok cold needle (`9157-LAAKSO`): prefill **`666.6 tok/s`** (`84.07 s`), exact needle across 109 consecutive `S=512` Dual-ANE chunks, `0` kernel errors.
  - **ANE fault-injection fallback (`--ane-fault-at 1/2/3/10`):** Verified clean lazy GPU recovery across every ANE op type (`gdn_qkv`, `gdn_z`, `se`, `attn_q`) with `0/10` parity mismatches and `active_allocs=0, active_syncobjs=0, live_binds=0`.
- **HTTP 400-token `MTP` vs pure `S=1` (`presence_penalty=1e-6`) check:** Identical reasoning MD5 (`39fb39b7`, 829 chars) and content MD5 (`126b1de2`, 513 chars) across all 400 tokens — confirming zero `S=2` speculative verify divergence.
- **Quality & Safety:** Morphology, logic, arithmetic, translation, and multi-file agent debugging (15/15 tests, tests untouched) all passed cleanly with zero GPU/ANE kernel errors and `active_allocs=0, live_binds=0` on shutdown.

---

## 3. Silicon Profile Breakdown (`--profile --max-ctx 65536 --ane-prefill`)

- **Decode (`S=1` / `S=2`, 40 layers):**
  - `S=1`: `HC=3.02 GDN_in=1.80 GDN_cd=0.92 GDN_out=0.93 ATTN_qkv=0.97 SDPA@64=0.40 MOE_sh=1.27 MOE_gu=1.62 MOE_dn=1.29 LM_head=1.26` → **`13.48 ms`** (measured Fib `S=1`: **`83.1 tok/s`**).
  - `S=2` (fused verify+draft): `SDPA@51K` **`4.49 ms`** (v4 3-pass: `QK=1.96 SM=0.59 PV0=2.37 PV1=0.60`, down from `26.02 ms` scalar); measured Fib `MTP`: **`106.7–112.4 tok/s`**.
- **Prefill (`S=512`, 40 layers, `.full_dense` Dual-ANE active):**
  - Fixed trunk: `GDN_30L=211.7 ms` (`pre=45.8`, `qkv50=49.1`, `core||z=36.0`, `post=80.7`), `ATTN_pre_10L=29.7 ms`, `ATTN_post_10L=25.9 ms`, `MOE_40L=167.9 ms` → **`435.3 ms` (`1,176.3 tok/s` ceiling)** (`SE512=0.63 ms`, `GDN_Z512=0.83 ms`, `LIN_256x8K=1.32 ms`).
  - Attention (10 layers): `@0` fused `attn_pos0_tail_gpu`: `10.3 ms` (`0 ms` compile); `@20K` SLC-tiled `QK+SM+PV`: `246.2 ms` (old FlashQ8: `519.0 ms`); `@51K`: `588.8 ms` (`QK=265.8 SM=42.7 PV=280.3`, old FlashQ8: `1,277.6 ms`).

---

## 4. Build, Verification & Serving Commands

```bash
# 1. Run the offline suite, including 44 zero-spill Qwen4 shaders, std430 ABI and branchless umax.8h checks
zig build test -Doptimize=ReleaseSafe

# 2. Verify 100% static zero-libc ELFs on both x86-64 and ARM64
#    (readelf -d must print: "There is no dynamic section in this file.")
zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-none -Dcpu=x86_64_v3 -p zig-out-x86_64
readelf -d zig-out-x86_64/bin/tako
zig build -Doptimize=ReleaseFast -Dtarget=aarch64-linux-none
readelf -d zig-out/bin/tako

# 3. Optional shader regeneration. After running this script, repeat steps 1 and 2 before testing.
./scripts/build_agx_bins.sh

# 4. Direct silicon profile, MTP parity & ANE fault-injection checks (stop any resident server first!)
./zig-out/bin/tako agx-qwen4-gen /path/to/qwen4-35b-a3b-oq4e-mtp \
  --max-ctx 65536 --profile --ane-prefill
./zig-out/bin/tako agx-qwen4-gen /path/to/qwen4-35b-a3b-oq4e-mtp \
  --max-ctx 4096 --max-tokens 64 --parity --mtp
./zig-out/bin/tako agx-qwen4-gen /path/to/qwen4-35b-a3b-oq4e-mtp --max-ctx 4096 --max-tokens 64 --parity --ane-fault-at 1 --prompt "Test the fallback path." --repeat 128

# 5. Serve Qwen4-35B-A3B on Apple AGX + Dual-ANE (non-loopback bind requires --api-key / --api-keys-file)
./zig-out/bin/tako serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --backend agx --host :: --port 8098 --api-key "$TAKO_API_KEY" \
  --max-ctx 98304 --uma-mb 54000 --ane-prefill \
  --model-name qwen4-35b-a3b
```

---

## 5. Next Steps Roadmap

### Qwen4-35B-A3B (Future Polish Levers)
1. **High-temperature sampling.** Measure how often `ServeEngine.planCandDelta` disables AGX compaction above 10.5 versus how often `q4_cand_compact.comp` overflows. Evaluate changes in `src/server/engine.zig` and `src/kernels/apple/qwen4/q4_cand_compact.comp`.
2. **Optional Startup Request Pre-Warm (`--warmup-request <file.json>`):** Replay a single recorded agent prompt through the normal request path at server startup so even Session 1 after a service restart gets instant system-prompt prefix cache hits (`~0.35 s` instead of `3.08 s`), with zero on-disk KV persistence.
3. **Sub-16 ms `S=2` Short Decode:** Fuse `q4_gdn_conv` into `q4_gdn_delta` (`-30` barriers ≈ `-0.4–0.5 ms`), evaluate a hot-vocab MTP draft head (`~32K` frequent tokens, `-0.8–1.0 ms` per draft with zero quality impact since every draft is verified against the full 248K head), and explore `S=4` speculative depth (`depth=3`) for high-acceptance coding/tool-call turns.
4. **Long-Context Decode Roofline (`SDPA@51K` `4.57 → ~2.6 ms`):** Evaluate a dim-blocked K layout (`[head][32-dim block][key]`) written by `q4_attn_qk_rope_q8` to eliminate the 4× cache-line stride in `q4_attn_qk_dec` (also benefits prefill QK!).
5. **Concurrent Request Batching:** Multi-slot `S=2..4` interleaved decode graphs for parallel multi-agent workloads (single-user FIFO streams already sustain `86–95 tok/s`).

### Mistral 5 Nano 95B-A7B
- Mistral 5 Nano on Apple AGX + Dual-ANE (`v21`, `722 tok/s` cold prefill, `78–98 tok/s` decode) has shipped alongside Qwen4 since `v0.5.0`. See [`docs/APPLE_AGX_MISTRAL5.md`](APPLE_AGX_MISTRAL5.md) and [`docs/APPLE_ANE_HYBRID_PREFILL.md`](APPLE_ANE_HYBRID_PREFILL.md).
