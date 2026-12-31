# Technical Reference, Benchmarks & Verification Gates

This page contains the full hardware benchmark tables, verification gates, low-level backend architecture notes, and complete CLI flag reference for `tako`. For a high-level plain-English overview, see [README.md](../README.md).

---

## 1. Detailed Performance Tables

### Qwen4-35B-A3B Across 3 GPU Vendors

| Hardware Target | `S=512` Prefill | Long-Context Cold Prefill | Plain `S=1` Decode | Fused `S=2` MTP Decode | Long-Context Decode (`Q8_0` KV) |
|---|---:|---:|---:|---:|---:|
| **NVIDIA RTX 5090 32 GB** (`sm_120`, Full VRAM) | **8,622 tok/s** (`+10.4%` vs Vulkan) | **5,753 tok/s** (`45K`, `7.83 s` FA2) | **316 tok/s** (`+35.6%` vs Vulkan) | **405–425 tok/s** (`+17.5%` vs Vulkan) | **232.7 tok/s** @ `64.6K` ctx (`128K` server) |
| **Apple M1 Ultra 64 GB** (`G13D` + Dual-ANE) | **1,121.5 tok/s** (`456.5 ms`, 0 `.anec`) | **809 / 768 / 642 tok/s** (`21K / 34K / 56K`) | **83.1 tok/s** (`12.0 ms/tok`) | **112.4 tok/s** Fib / **89.4** `T=0` | **85.8 / 75.9 / 71.7 tok/s** (`21K / 34K / 56K`) |
| **AMD RX 9060 XT 16 GB** (`gfx1200`, `10.5 GiB` cap) | **447.7 tok/s** (`800` tok, `6.9×` vs v0.1) | **559.5 tok/s** (`7.8K`, `8.6×` vs v0.1) | **50.2 tok/s** (balanced LFU) | **57.4 tok/s** (`2.80×` MTP speedup) | **39.6 tok/s** live `64K` desktop server |
| **RTX 5090 Hybrid MoE** (`5.7 GiB` VRAM cap + 16t AVX2) | `.tako` mmap + async `DMA_COPY` | — | **88.2 tok/s** (`2.89×` vs PCIe) | Supported (`48/48` exact) | Fits full `20.05 GiB` 40L model in `5.7 GiB` VRAM |

### Apple M1 Ultra Head-to-Head: `tako` Bare-Metal vs `nanovk` (Vulkan + `libane.so`)

Measured end-to-end on identical hardware (**Apple M1 Ultra, 48 GPU cores @ 1.296 GHz, Dual-ANE, 62 GiB UMA, Asahi Linux**), identical weights (`qwen4-35b-a3b-oq4e-mtp`), and identical LAN HTTP/SSE harness (`max_ctx=98304`, `Q8_0` KV, `mtp=true`).

| Workload (`Qwen4-35B-A3B` on M1 Ultra) | `nanovk` (Vulkan + 370 `.anec`) | `tako` (Static Bare-Metal + Dual-ANE) | Gain |
|---|---:|---:|---|
| **Exact `S=512` `pos=0` Prefill (CLI)** | `1,088–1,092 tok/s` (`468.9 ms`) | **`1,121.5 tok/s`** (`456.5 ms`, incl. MTP observe) | **+3% faster (0 `.anec` files)** |
| **4.8K–9.4K Cold Prefill (LAN)** | — | **`950–959 tok/s`** (`4.97 s` / `9.91 s`) | Peak LAN prefill sweet spot |
| **21K Cold Prefill (`21,435` tok)** | `662 tok/s` (`32.4 s`) | **`809 tok/s`** (`26.5 s`) | **+22% faster (`-5.9 s`)** |
| **34K Cold Prefill (`33,793` tok)** | `566 tok/s` (`59.7 s`) | **`768 tok/s`** (`44.0 s`) | **+36% faster (`-15.7 s`)** |
| **56K Cold Prefill (`55,794` tok)** | `431 tok/s` (`129.4 s`) | **`642 tok/s`** (`87.0 s`; CLI `666.6 tok/s`) | **+49% faster (`-42.4 s`)** |
| **Repeat 56K Total Wall** | `136 s` (no cache) | **`5.7 s`** (`0.11 s` TTFT; `21K+34K+56K` coexist) | **23.9× faster** |
| **21K / 34K / 56K Decode (`T=0.0`)** | `73.4 / 64.1 / 58.4 tok/s` | **`85.8 / 75.9 / 71.7 tok/s`** (`87.0 / 77.7 / 74.0` srv) | **+17% / +18% / +23% faster** |
| **Long-Ctx Needle Retrieval (400/600 tok)** | `0/3` FAIL (CoT loop) | **`3/3` PASS** (`ThinkingBudget` answer reserve) | **100% pass rate** |
| **Short Decode (`Fib T=0` / Warm `T=0.0, 0.2, 0.8`)** | `~95` / `87.6, 84.0, 82.1` | **`112.4`** / **`89.4, 86.4, 84.9 tok/s`** | **+2–18% faster** |
| **Fresh Agent Session S2+ Prefill (`2,130` tok)** | `3.13 / 3.02 s` | **`0.36 / 0.37 s`** (Dynamic LCP PrefixCache) | **8.5× faster** |
| **Runtime Dependencies & Cold Load** | Vulkan + `libane.so` + 370 `.anec` | **100% static zero-libc ELF (`6.49 s`, `25.5 GiB` UMA)** | **Zero runtime deps** |

### Mistral 5 Nano 95B-A7B (NVIDIA RTX 5090 & Apple M1 Ultra)

36-layer hybrid GDP-H3 + Sparse MQA/DSA + 512-expert MXFP4 MoE + Block-32 FP8 dense projections + Tekken v15 (`262,144` vocab) + lossless 2-stage Cauchy-Schwarz FP8 LM head + native `S=2` MTP (`mtp_layers.0`), supporting up to `131,072` context (`98,304` with Dual-ANE on 64 GB M1 Ultra):

| Target (`Mistral 5 Nano 95B-A7B`) | Cold Prefill | `S=2` MTP Decode | Cache & Agent Telemetry |
|---|---:|---:|---|
| **NVIDIA RTX 5090 32 GB** (`sm_120`, Hybrid VRAM + 16t AVX2 CPU) | **629.4 tok/s** (`4K` Tensor-Core) | **147–161.8 tok/s** live Pi (`158.8` cold) | `8,136/14,848` hot VRAM experts, `99.6%` cache hit (`218 ms` TTFT), `83.2%` MTP accept |
| **Apple M1 Ultra 64 GB** (`G13D` + Dual-ANE Hybrid A+ `--ane-prefill`) | **754 / 731 / 721 / 743 tok/s** (`20K / 31K / 51K / 84K`, **+42–45%** vs GPU) | **124 tok/s** peak · **81.2 tok/s** avg over 1,082 live agent reqs (`77.1` @ `84K`) | `56.6 GiB` UMA (`96K` + Dual-ANE), `86.6%` cache hit across `38.4M` live tokens, `167 ms` `84K` repeat |

---

## 2. Quality, Parity & Hardware Safety Metrics

Every release is gated by offline unit tests, bit-exact greedy parity checks, long-context needle retrieval, real-world agent coding tasks, and strict zero-leak hardware teardown:

| Verification Gate | Verified Result | Scope & Invariant |
|---|---|---|
| **Offline Unit Test Suite** | **120/120 PASS** (`ReleaseSafe`, native + `x86_64_v3`) | `asahi_abi`, `cdm`, `agxbin`, `hsaco`, `qmd`, `xe_abi`, `xe_cmd`, `xebin`, `npu_abi`, `npu_templates`, `ane_templates` SHA-256, `packAffine8H13`, `umax.8h` bounds, `PrefixCache`, `ThinkingBudget`, `NgramLookup` & `ReflexController`, offline dispatch-stream digest locks (`Qwen4Amd`, `Qwen4Nv`, `Qwen4Xe`, `Mistral5Nv`, `Mistral5Xe`), vendor-isolation guard, Tekken/Tiktoken, AVX2/MXFP4 SIMD parity, CLI parsers |
| **Static ELF Invariant** | **`0` dynamic libraries** (`x86_64_v3` & `aarch64-linux-none`) | `readelf -d zig-out/bin/tako` prints `There is no dynamic section in this file.` |
| **Zero-Spill Kernel Invariant** | **`0` stack spills** across all NVIDIA, AMD, Apple & Intel kernels | Exact IEEE CUDA (`-O3`, no `--use_fast_math`, `local_mem_high_bytes=0`), RDNA 4 `.hsaco`, all **43** Qwen4 + **40** Mistral 5 G13X `.agxbin` shaders, and all **67** Intel Xe3 `.xebin` shaders (`36` Qwen4 + `31` Mistral 5) |
| **Greedy `S=1 == S=2` MTP Parity** | **0 mismatches** on all 4 vendors | RTX 5090: `128/128` Qwen4 & `0-ULP` Mistral 5; RX 9060 XT: `32/32`; M1 Ultra: `0/64` short, `0/10` @ `28K`, identical 400-tok HTTP MD5 (`MTP == S=1`); Intel Panther Lake: `64/64` Qwen4 |
| **Long-Context Needle Retrieval** | **100% exact** up to `56K` (`Qwen4`) & `84K` (`Mistral 5`) | Exact secret codes (`2468-SAMMAL`, `4821-KORPPI`, `9157-LAAKSO`, `8429-KUUSI`) with decoy codes present; verified at `84.1K` tokens on M1 Ultra (`742.6 tok/s` Dual-ANE cold prefill, `167 ms` `N-1` cache repeat, `77.1 tok/s` MTP decode) |
| **ANE Numerical & Fault Safety** | **`nf=0`** across `4,324` production `S=1024` M5 chunks + `109` `S=512` Qwen4 chunks | Branchless `umax.8h` catches `|x| >= 32768`, `Inf`, `NaN`; CLI `--ane-fault-at` / `--ane-fault-stage` verified `0`-mismatch lazy GPU recovery across every stage (`gdn_qkv`, `gdn_z`, `se`, `attn_q`, `gdp`, `w1`, `wo`, `sh`) |
| **Real-World Agent Coding (`Pi`)** | **15/15 unit tests PASS** (tests untouched) + **1,082 continuous reqs (`0` errors)** | Multi-file debugging, refactoring, and 6h+ document-ingestion workloads over LAN SSE with OpenAI tool calls, `cached == prev_prompt - 1`, and multilingual quality checks |
| **Hardware Teardown & Desktop Safety** | **`active_allocs=0, live_binds=0, 0 MiB leak, 0 dmesg faults`** | `DRM_ASAHI_PRIORITY_LOW` on Apple desktop, hard `2 GiB` VRAM cushion on RDNA 4 desktop, `--gpu <pci_dbdf>` multi-GPU isolation, `0.00%` idle worker CPU (`futex_do_wait`) |

---

## 3. Low-Level Backend & Server Architecture

### Shared Core (`src/server/`, `src/kernels/cpu/`, `src/pack/`, `src/models/`)
- **Unified Zero-Libc HTTP/SSE Server (`src/server.zig` & `src/server/`):** Direct Linux syscalls serving OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/completions`) and Ollama (`/api/tags`, `/api/ps`, `/api/chat`, `/api/generate`, `/api/show`, `/api/version`) APIs. Dual-stack IPv4/IPv6 (`--host ::`), per-key owner isolation (`AuthStore`), `ZeroingAllocator` + GPU session scrub on tenant switch and shutdown, backend-agnostic speculative decode engine (`speculate.zig`: native `S=2` MTP, plus zero-weight SIMD N-gram Prompt-Lookup `S=4` + deterministic `ReflexController` inspired by `joshuaswarren/neuralsplice`, wired for Mistral 5 Nano on Apple AGX and Qwen4 on Intel Xe3), 10-slot tiered `PrefixCache` (Dynamic LCP + `sys_msg_end` + `EvictLimit` coexistence + eviction telemetry), `X-Tako-Session` pinning, `ThinkingBudget` soft-close with answer-token reserve, fast client-abort, and clean `SIGTERM` handling.
- **CPU Helper & Tiering (`src/kernels/cpu/`, `src/models/kv_archive.zig`, `src/models/paged_kv/`):** Zero-libc persistent `TwoPhasePool` (`futex_do_wait`, `0.00%` idle CPU), bit-exact AVX2/FMA Q4 & MXFP4 SIMD MoE kernels, shared paged KV snapshots (Apple+Intel), and 4-slot VRAM/host `KV+GDN Archive` (NVIDIA+AMD).
- **Tokenization & Weight Storage (`src/tokenizer.zig`, `src/chat_template.zig`, `src/mistral_chat_template.zig`, `src/safetensors.zig`, `src/pack/tako_cache.zig`):** Zero-allocation-tail tokenization, Qwen4 & Tekken v15 chat/tool templates, and `.tako` v1 binary weight cache (`TAKO0001`, `FastCrc32`, `TAKO_FP_V2`).

### Hardware-Specific Backends (`src/hal/`, `src/kernels/`, `src/models/{nv,amd,agx,intel}/`)
- **NVIDIA RTX (`sm_86`, `sm_120`, `src/hal/nv/`, `src/kernels/nv/`, `src/models/nv/`):** Direct RM/UVM ioctls (`/dev/nvidiactl`, `/dev/nvidiaN`, `/dev/nvidia-uvm`; checked RM driver branches `595.xx`, `615.xx`, `620.xx`), TSG/GPFIFO/USERD, QMDv3/QMDv5, `DMA_COPY`, VRAM-resident replay graphs, FlashAttention-2 BF16 Tensor-Core prefill SDPA (`mma.sync.aligned.m16n8k16`), exact-IEEE embedded cubins (`local_mem_high_bytes=0`), batch-scaled prefill wait deadlines (`10s + S * 100ms`), and AVX2/FMA CPU+GPU Hybrid MoE.
- **AMD RDNA 4 (`gfx1200`, `src/hal/amd/`, `src/kernels/amd/`, `src/models/amd/`, `src/amd/`):** Direct `/dev/kfd` + `/dev/dri/renderD*`, HSA 1.2 AQL user-mode queues, `v_wmma_f32_16x16x16_bf16` dense & `TILE_T=32` grouped MoE prefill, `S=2` weight-sharing MTP verify, 1-doorbell `AmdReplayGraph`, balanced per-layer ReBAR VRAM hot-slot pool with LFU hysteresis promotion, and hard `2 GiB` desktop VRAM cushion.
- **Apple Silicon (`G13X` + Dual-ANE, `src/hal/apple/`, `src/kernels/apple/`, `src/models/agx/`, `src/agx/`):** Direct `drm_asahi` compute command queues (`16 KiB` UAT pages, `DRM_ASAHI_PRIORITY_LOW`, `AgxReplayGraph`), 43 Qwen4 + 40 Mistral 5 zero-spill G13X shaders (SLC-tiled 3-pass prefill attention, 3-pass long-ctx decode attention, direct-register `frag_rc` CoopMat GEMMs, 0-SMEM `small_m`), and weightless resident-BO Dual-ANE (`omarchy-ane` ABI 1.1.0, sysfs DVFS health guard, 8-thread init pack, 4-thread `OutConvHelper` output conversion).
- **Intel Arc Xe3 + NPU 5 (`8086:b080` + `8086:b03e`, `src/hal/intel/`, `src/kernels/intel/`, `src/models/intel/`, `src/intel/`):** Direct Linux `xe` DRM low-priority CCS queues (`40-dw COMPUTE_WALKER`, `CS_CHICKEN1` preemption, `<= 62%` `MemTotal` / `>= 6 GiB` desktop RAM headroom) + direct `/dev/accel/*` (`intel_vpu`) `vpux_elf` NPU 5 co-processing (7 `.npuet` templates, zero-CPU-touch `PAT 5` PRIME dma-buf sharing, 67 zero-spill `.xebin` shaders), plus `O_DIRECT` LP-E NVMe expert tiering (`experts_m5.tako`) and P+E AVX2/FMA cold MoE.

---

## 4. CLI Flags & Server Reference

### `tako serve` Flags

| Flag | Default | Description |
|---|---|---|
| `--backend auto\|nv\|amd\|agx\|xe` | `auto` | Force NVIDIA RM/UVM, AMD KFD, Apple AGX (`drm_asahi`), or Intel Xe3 (`xe` DRM + NPU 5) backend |
| `--gpu <pci\|index\|render-node>` | auto | Select GPU by PCI DBDF (e.g. `0000:02:00.0`) or index; on Apple AGX pass the DRM render node (e.g. `/dev/dri/renderD128`) |
| `--host`, `--port` | `127.0.0.1`, `8098` | Bind address (IPv4 or IPv6 dual-stack `::`) and port |
| `--max-ctx <N>` | `32768` | Maximum context window (e.g. `65536`, `98304`, `131072`) |
| `--kv-q8` / `--kv-bf16` | `--kv-q8` | Qwen4 KV cache precision on NVIDIA (`Q8_0` uses ~715 MiB @ 64K, ~1.4 GiB @ 128K). AMD and Apple Qwen4 are always `Q8_0` (AMD rejects `--kv-bf16`); Mistral 5 Nano always uses BF16 KV and ignores the flag |
| `--kv-archive-slots <N>` | `4` | Qwen4 on NVIDIA/AMD: multi-slot KV+GDN archive slots (`0` disables, max `8`). Not used by Mistral 5 Nano or Apple AGX, where `PrefixCache` holds the session snapshots |
| `--prefix-cache-mb <N>` | `2048` | Host RAM cap (MiB, `>= 64`) for self-contained multi-slot `PrefixCache` snapshots |
| `--vram-mb <N>` / `--uma-mb <N>` | `0` (auto) | Explicit VRAM/UMA cap in MiB (tiered MoE on NV, GTT spill on AMD, UMA guard on AGX) |
| `--ane-prefill` | off | Enable weightless resident-BO Dual-ANE prefill acceleration on Apple Silicon |
| `--cache <path.tako>` | none | Load a pre-packed `.tako` v1 binary weight cache (Qwen4 on NVIDIA and AMD; build it with `tako pack`) |
| `--hybrid-moe`, `--cpu-threads <N>` | off, auto | NVIDIA only: AVX2/FMA CPU+GPU Hybrid MoE (Qwen4 runs `S=1` decode with MTP disabled; Mistral 5 Nano keeps `S=2` MTP and enables hybrid automatically when free VRAM is below 56 GiB) |
| `--no-mtp`, `--no-prefix-cache` | off | Disable MTP speculation or prefix caching (enables per-request zero-retention scrub) |
| `--thinking-budget <N>` | auto | Explicit reasoning token cap before the automatic end-of-thinking close (`</think>` on Qwen4, `[/THINK]` on Mistral 5) |
| `--model-name <name>`, `--model-alias <alias>` | auto | Primary served model ID and optional extra alias(es) |
| `--api-keys-file <path>` / `--api-key <k>` | none (loopback is open) | Bearer / `X-API-Key` authentication. Required when `--host` is not loopback (`127.0.0.1`, `localhost`, `::1`) unless `--allow-unauthenticated` is passed |
| `--cors-origin <origin>` | none | Explicit allowed CORS origin (never wildcard unless explicitly set) |
| `--temp <T>` | `0.6` | Default sampling temperature when a request does not set one |
| `--no-dma-promote` | off | NVIDIA only: disable live promotion of hot MoE experts from host RAM into VRAM |
| `--no-fp8-dense` | off | Mistral 5 Nano: use BF16 dense projections instead of FP8-E4M3 |
| `--no-exit-on-fault` | off | Keep the process alive after a GPU fault (default: the server stops and exits non-zero); `/health` then reports `unhealthy` |
| `--amd-layer-slice` | off | AMD debug: load only decoder layers 0 and 3 (rejected on NVIDIA) |

### Additional Deep-Dive Reports

- [tako-architecture.md](tako-architecture.md) — Bare-metal HAL architecture, NVIDIA/AMD ISA details, and RDNA 4 desktop safety rules.
- [APPLE_AGX_QWEN4.md](APPLE_AGX_QWEN4.md) — Apple M1 Ultra (`G13D` + `.full_dense` Dual-ANE) Qwen4-35B-A3B design & Gate 1–5 progression.
- [APPLE_AGX_MISTRAL5.md](APPLE_AGX_MISTRAL5.md) — Apple M1 Ultra bare-metal AGX backend and Mistral 5 Nano 95B-A7B benchmarks.
- [APPLE_ANE_HYBRID_PREFILL.md](APPLE_ANE_HYBRID_PREFILL.md) — Weightless Dual-ANE Hybrid A+ prefill architecture, H13 SRAM findings, and fault-recovery design.
