# Bare-Metal Apple AGX G13D Backend (`tako` — Mistral 5 Nano 95B-A7B)

Standalone, pure-Zig, zero-libc bare-metal inference backend for **Apple Silicon AGX G13D** (tested on Apple M1 Ultra, 48 GPU cores, `1.296 GHz`, `62 GiB` UMA, Asahi Linux DRM `/dev/dri/renderD128`) running **Mistral 5 Nano 95B-A7B** (`NemoChonk-Nano-95B-A7B-Preview`) with a server limit of **131,072 tokens** subject to available UMA. The measurements below used a 65,536-token context with the full model in unified memory.

---

## 1. Architecture Overview

### Zero-Libc Bare-Metal AGX HAL (`src/hal/apple/`)
- **`asahi_abi.zig`**: Direct Linux `DRM_IOCTL_ASAHI_*` + GEM/SYNCOBJ ABI structs matching upstream Asahi DRM (`16 KiB` UAT page size, 40-bit GPU VA space, `1 GHz` hardware timestamps).
- **`agx_device.zig`**: Asahi render-node discovery and `GET_PARAMS` chip-family selection (`G13D` / `T6002` maps to `g13x`), disjoint 4 GiB USC VA window, `DRM_ASAHI_PRIORITY_LOW` hardcoded for desktop compositor safety, `--uma-mb` admission guard against `MemAvailable`, strict teardown (`active_allocs=0, active_syncobjs=0, live_binds=0`) and fault quarantine.
- **`cdm.zig` & `replay.zig` (`AgxReplayGraph`)**: Offline-validated G13X CDM control streams + USC pipelines (`USC_UNIFORM`, `rodata` promoted constants, `USC_SHARED`, `USC_SHADER`, `USC_REGISTERS`, preshaders, explicit G13X coherency barriers). A GPU-only 44-layer forward graph uses one `DRM_IOCTL_ASAHI_SUBMIT`. [Dual-ANE prefill](APPLE_ANE_HYBRID_PREFILL.md) uses multiple GPU submissions to overlap work.
- **`agxbin.zig` & `scripts/build_agx_bins.sh`**: Host-only AOT GLSL → SPIR-V → G13X shader compiler (`tools/agx_aot_compile`, never linked into `tako`) producing embedded `.agxbin` (`AGX0`) bundles with hard build-time assertions: **`spills == 0`, `scratch_size == 0`, `preamble_scratch_size == 0`**.

### Mistral 5 Nano 95B-A7B Engine (`src/models/mistral5_agx.zig`)
- **Weights & UMA Footprint (`--max-ctx 65536`, MTP on):**
  - 772 dense tensors in the measured run, with selected projections quantized on load to Block-32 OCP FP8-E4M3 and BF16 retained for embeddings, norms and the full output head (`7,680 MiB`)
  - 14,848 MXFP4 E2M1 + UE8M0 experts (`47,328 MiB`, main + `mtp_layers.0`, 100% UMA resident, 0 PCIe/CPU spill)
  - Total resident UMA footprint: **`56,057 MiB` (`54.74 GiB`)** (63 BOs, loads in ~60 s; ~`7.3 GiB` nominal remaining on `62 GiB` UMA, with ~`4.5–6 GiB` measured available headroom after kernel/compositor)
- **40 Zero-Spill G13X Compute Shaders (`src/kernels/apple/mistral5/`, `mistral5_g13x.agxbin`):**
  - **Prefill (`S ∈ [8..1024]`):**
    - Exact-`S` prefill replay graphs via a bounded 4-slot LRU (`exact_graphs[4]` + `exact_mtp_graphs[4]`, exact powers of two routed to permanent arrays) with fused terminal `mtp_h_tail` save — eliminates 4–9× power-of-2 fragmentation on arbitrary agentic turns and long-context remainders.
    - Grouped MXFP4 MoE (`m5_moe_group` + `m5_mxfp4_moe_w1/w2_grouped` `TILE_T=16` for `S ≤ 512`, `TILE_T=32` for `S > 512` with provable tile bound `≤ 816 ≤ 1024`).
    - Hardware 8×8 cooperative-matrix dense FP8 GEMM (`m5_fp8_gemm`, `m5_fp8_gemm_64`, `m5_fp8_gemm_64x128`).
    - 96-WG (`24×4`) 4-token SMEM-prefetched split Gated Delta Product recurrence (`m5_gdp_delta_h3_split` + `m5_gdp_norm_out`).
    - Direct-K HW coopmat DSA Lightning Indexer (`m5_dsa_score_cm`), 128-bit `vec4` + `subgroupAny` + 1-pass `s_rem==1` deterministic radix Top-K (`m5_dsa_topk`, `topk=2048`), and HW 8×8 coopmat 16-head shared-KV FlashAttention (`m5_sparse_mqa_sdpa_cm`).
  - **Decode (`S=1`), native MTP (`S=2`) and adaptive server Prompt-Lookup (`S=4`, three history drafts proposed by `NgramLookup` when Reflex selects lookup):**
    - Shortcut-MoE / mixer stage interleaving + fused `m5_wide_write_read_norm`, `m5_gdp_conv_delta_h3`, and `m5_moe_combine_norm`.
    - 5-dispatch 32-WG `vec4` bin-major transposed radix Top-K (`m5_dsa_topk` phases 1 & 4) + 8 KiB SMEM 4-WG/core scalar Split-K SDPA (`SDPA_SPLITS=32`, avoiding SMEM occupancy contention with sibling `mxfp4_moe_w1`).
    - Lossless 2-stage Cauchy-Schwarz Block-32 FP8 → bit-exact BF16 rescore LM head (`m5_lm_cs_filter` + `m5_lm_bf16_rescore`) with host-side overflow recovery (`0` fallbacks in greedy decode) and fused candidate compaction for sampling (`T > 0`).

### Server & Agentic Prefix Caching (`src/server/`, `src/mistral_chat_template.zig`)
- **Dual-Stack Zero-Libc HTTP/1.1 + SSE (`--host ::`):** OpenAI (`/v1/chat/completions`, `/v1/models`) + Ollama APIs, Tekken v15 tokenizer (`262,144` vocab), Mistral 5 `[THINK]` / `[TOOL_CALLS]` / `[CALL_ID]` / `[ARGS]` streaming parser, and `reasoning_effort` with `ThinkingBudget`. Low, medium and high default to 512, 1,536 and 2,048 thinking tokens. A positive cap reserves `max(3, min(512, effective_max / 4))` tokens when possible. `max` and `xhigh` use a separate reserve policy.
- **Multi-Tier `PrefixCache` (`--prefix-cache-mb` defaults to 2,048 MiB):**
  - `SYS_SLOTS = 4` (`0..3`, capped at the smaller of `384 MiB` and one quarter of the cache budget): persistent cross-session system-prompt and dynamic LCP checkpoints anchored on `RenderedMistralPrompt.sys_msg_end` (end of `[SYSTEM_PROMPT]`, before `[AVAILABLE_TOOLS]`) so fresh agent sessions with dynamic working directory / timestamps hit immediately on Session 2 (~52%) and refine on Session 3+ (~59%).
  - `PROMPT_SLOTS = 8` (`4..7`, 4 prompt-end slots): longest-prefix lineage match + true LRU eviction, allowing `20K + 31K + 51K` long-context prompts to coexist simultaneously under the 2 GiB cap (`0.08–0.13 s` repeat TTFT).
  - `MAX_SNAPS = 10` (`8..9`, 2 turn-end slots): `EvictLimit.turn_only` ensures turn-end admissions evict older turn-ends first and yield before displacing any prompt-end or system checkpoint.

---

## 2. Verified End-to-End Benchmarks (Apple M1 Ultra, 48 Cores, 62 GiB UMA)

Measured end-to-end over HTTP/SSE (`tako serve /path/to/mistral5-nano-95b-a7b --backend agx --max-ctx 65536 --uma-mb 58000`, `mtp=true`):

| Workload | Baseline (`v1`–`v3`) | Final (`v17`/`v18`) | Improvement |
|---|---:|---:|---:|
| **51K Cold Prefill** (`51,468` tok, needle OK) | `215.6 s` (`239 tok/s`) | **`101.5 s` (`507 tok/s`)** | **2.13× faster** |
| **31K Cold Prefill** (`31,188` tok, needle OK) | `128.5 s` (`243 tok/s`) | **`60.5 s` (`515 tok/s`)** | **2.12× faster** |
| **20K Cold Prefill** (`19,824` tok, needle OK) | `70.8 s` (`280 tok/s`, v7) | **`38.0 s` (`521 tok/s`)** | **1.86× faster** |
| **20K + 31K + 51K Coexisting Repeats** | Evicted / cold (`101–215 s`) | **`0.08–0.13 s` (all 3 hit)** | **>1,000× TTFT** |
| **Fresh Agent Turn-1** (`1,957` tok, new cwd) | `5.5–9.5 s` (`cached=0`) | **S2 `2.09 s` (`52%`), S3 `1.69 s` (`59%`)** | **-62% to -82% TTFT** |
| **Agent Turn Deltas** (`245–1,485` new tok) | `~240–300 tok/s` | **`365–478 tok/s`** | **+40% to +60%** |
| **Multi-File Agent Debugging** (`--thinking low`, 15/15 tests) | `95 s` (v3) / `292 s` (v2) | **`23 s`** (`tool_calls` **93–98 tok/s**) | **4.1× faster** |
| **Short Decode** (`T=0.0` / `T=0.2` / `T=0.8`, 700 tok) | `~56 tok/s` | **`79–82 tok/s`** (`82.5–84.8` e2e), **`70`** @ `T=0.8` | **1.5× faster** |
| **Long-Context Decode** (`20K–31K`, 400–600 tok) | `47.6 tok/s` | **`66–72.6 tok/s`** | **+40%** |

### Hardware Saturation Analysis
- **Prefill roofline:** `S=1024` sustains **~7.5 TFLOPS** end-to-end across the full 44-layer hybrid GDP + Sparse-MQA + 512-expert MXFP4 MoE model (~**86%** of isolated `m5_fp8_gemm_64x128` peak). Direct silicon micro-benchmarks confirm cold `1.65 GiB` MoE W2 `TILE_T=32` (`12.41 ms`) and `dsa_score_cm` (`137 ms` / 8 layers at 51K) are matrix-unit saturated.
- **Decode roofline:** `S=1` plain decode reaches **`73.4 tok/s`** (~**89%** of M1 Ultra's `741 GB/s` measured UMA streaming bandwidth), while native `S=2` MTP speculative verification boosts effective throughput to **80–98 tok/s**.

---

## 3. Build, Verification & Serving Commands

```bash
# 1. Offline unit tests (no GPU required)
zig build test -Doptimize=ReleaseSafe

# 2. 100% static ELFs (verify: "There is no dynamic section in this file.")
#    Build x86-64 into a separate prefix (or before ARM64) so zig-out/bin/tako holds the ARM64 binary.
zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-none -Dcpu=x86_64_v3 -p zig-out-x86_64
readelf -d zig-out-x86_64/bin/tako
zig build -Doptimize=ReleaseFast -Dtarget=aarch64-linux-none
readelf -d zig-out/bin/tako

# 3. Optional shader regeneration. After running this script, repeat steps 1 and 2 before testing.
./scripts/build_agx_bins.sh

# 4. Live AGX silicon tests (stop any resident full-model server first!)
./zig-out/bin/tako agx-probe
./zig-out/bin/tako agx-m5-kernel-test --uma-mb 512
./zig-out/bin/tako agx-m5-mtp-test /path/to/mistral5-nano-95b-a7b --uma-mb 58000

# 5. Serve Mistral 5 Nano 95B-A7B on Apple AGX (dual-stack IPv4/IPv6 with API-key auth)
./zig-out/bin/tako serve /path/to/mistral5-nano-95b-a7b \
  --backend agx --host :: --port 8098 \
  --max-ctx 65536 --uma-mb 58000 \
  --api-keys-file ~/.config/tako/api-keys \
  --model-name mistral5-nano-95b-a7b \
  --model-alias NemoChonk-Nano-95B-A7B-Preview
```
