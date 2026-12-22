# tako

**Bare-metal Qwen4 & Mistral 5 Nano inference engine in pure Zig — one 100% static zero-libc Linux ELF binary talking directly to NVIDIA, AMD, Apple AGX, and Apple Neural Engine hardware.**

`tako` (*takoa*, Finnish for *to forge*) eliminates the entire user-space GPU stack: **no `libvulkan.so`, no `libcuda.so`, no `libcudart.so`, no `libhsa-runtime64.so`, no `libane.so`, no external `.anec` bundles, no Python, and no `libc.so.6`** (`readelf -d zig-out/bin/tako` → `There is no dynamic section in this file.`).

---

## Why `tako`?

| Design Pillar | What It Means in Practice |
|---|---|
| **Zero User-Space GPU Stack** | Single static Linux ELF (`x86_64` or `aarch64`) issuing raw Linux syscalls directly to `/dev/nvidia*` + `/dev/nvidia-uvm`, `/dev/kfd` + `/dev/dri/renderD*`, `/dev/dri/renderD*` (`drm_asahi`), and `/dev/accel/accel{0,1}` (`ane.ko`). Zero driver-library version drift, zero runtime shader compilation, zero external weight/ANE files. |
| **Faster Than Vulkan & Framework Stacks** | Eliminates command-buffer/descriptor/API overhead via hardware-native replay graphs (`QMDv3/QMDv5`, `HSA AQL`, `AGX CDM`), 1-submit fused speculative MTP (`S=2`), weightless resident-BO Dual-ANE overlap, and persistent zero-libc AVX2/NEON thread pools — beating Vulkan (`nanovk`) by **+10–36%** on RTX 5090 and **+22–49%** long-ctx prefill / **+17–23%** long-ctx decode on Apple M1 Ultra. |
| **Built for Real Coding Agents** | Native OpenAI + Ollama HTTP/SSE server (`--host ::` dual-stack), multi-tier LRU `PrefixCache` + VRAM/RAM `KV+GDN Archive` (**23.9×** faster repeat 56K wall, **8.5×** faster cross-session agent startup), automatic `ThinkingBudget` soft-close with answer-token reserve, fast client-abort, and first-class Pi 1.10+ integration. |
| **Verified Numerics & Desktop Safety** | Exact IEEE CUDA compilation (never `--use_fast_math`), **0 stack spills** across all embedded kernels, bit-exact `S=1 == S=2` MTP greedy parity, `DRM_ASAHI_PRIORITY_LOW` + hard RDNA 4 VRAM cushions, ANE saturation/NaN guards with lazy GPU fallback, and strict `active_allocs=0 / 0 MiB` teardown verification. |

---

## Performance (`v0.5.0`)

### 1. Qwen4-35B-A3B Across 3 GPU Vendors (NVIDIA · Apple Silicon · AMD RDNA 4)

![tako v0.5.0 Qwen4-35B-A3B Multi-Vendor Performance](docs/images/qwen4_throughput.svg)

| Hardware Target | `S=512` Prefill | Long-Context Cold Prefill | Plain `S=1` Decode | Fused `S=2` MTP Decode | Long-Context Decode (`Q8_0` KV) |
|---|---:|---:|---:|---:|---:|
| **NVIDIA RTX 5090 32 GB** (`sm_120`, Full VRAM) | **8,622 tok/s** (`+10.4%` vs Vulkan) | **5,753 tok/s** (`45K`, `7.83 s` FA2) | **316 tok/s** (`+35.6%` vs Vulkan) | **405–425 tok/s** (`+17.5%` vs Vulkan) | **232.7 tok/s** @ `64.6K` ctx (`128K` server) |
| **Apple M1 Ultra 64 GB** (`G13D` + Dual-ANE) | **1,121.5 tok/s** (`456.5 ms`, 0 `.anec`) | **809 / 768 / 642 tok/s** (`21K / 34K / 56K`) | **83.1 tok/s** (`12.0 ms/tok`) | **112.4 tok/s** Fib / **89.4** `T=0` | **85.8 / 75.9 / 71.7 tok/s** (`21K / 34K / 56K`) |
| **AMD RX 9060 XT 16 GB** (`gfx1200`, `10.5 GiB` cap) | **447.7 tok/s** (`800` tok, `6.9×` vs v0.1) | **559.5 tok/s** (`7.8K`, `8.6×` vs v0.1) | **50.2 tok/s** (balanced LFU) | **57.4 tok/s** (`2.80×` MTP speedup) | **39.6 tok/s** live `64K` desktop server |
| **RTX 5090 Hybrid MoE** (`5.7 GiB` VRAM cap + 16t AVX2) | `.tako` mmap + async `DMA_COPY` | — | **88.2 tok/s** (`2.89×` vs PCIe) | Supported (`48/48` exact) | Fits full `20.05 GiB` 40L model in `5.7 GiB` VRAM |

---

### 2. Apple M1 Ultra Head-to-Head: `tako v0.5.0` Bare-Metal vs `nanovk` (Vulkan + `libane.so`)

Measured end-to-end on identical hardware (**Apple M1 Ultra, 48 GPU cores @ 1.296 GHz, Dual-ANE, 62 GiB UMA, Asahi Linux**), identical weights (`qwen4-35b-a3b-oq4e-mtp`), and identical LAN HTTP/SSE harness (`max_ctx=98304`, `Q8_0` KV, `mtp=true`).

![Apple M1 Ultra Qwen4-35B-A3B: tako v0.5.0 vs nanovk](docs/images/m1_ultra_vs_nanovk.svg)

| Workload (`Qwen4-35B-A3B` on M1 Ultra) | `nanovk` (Vulkan + 370 `.anec`) | `tako v0.5.0` (Static Bare-Metal + Dual-ANE) | Gain |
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

Full Apple AGX + Dual-ANE Qwen4 architecture & progression (`v1 → v5`): [docs/APPLE_AGX_QWEN4.md](docs/APPLE_AGX_QWEN4.md).

---

### 3. Mistral 5 Nano 95B-A7B (NVIDIA RTX 5090 & Apple M1 Ultra)

Full 36-layer hybrid GDP-H3 + Sparse MQA/DSA + 512-expert MXFP4 MoE + Block-32 FP8 dense projections + Tekken v15 (`262,144` vocab) + lossless 2-stage Cauchy-Schwarz FP8 LM head + native `S=2` MTP (`mtp_layers.0`) at **64K context**:

![Mistral 5 Nano 95B-A7B Performance on RTX 5090 & Apple M1 Ultra](docs/images/mistral5_throughput.svg)

| Target (`Mistral 5 Nano 95B-A7B`, `64K` ctx) | Cold Prefill | `S=2` MTP Decode | Cache & Agent Telemetry |
|---|---:|---:|---|
| **NVIDIA RTX 5090 32 GB** (`sm_120`, Hybrid VRAM + 16t AVX2 CPU) | **629.4 tok/s** (`4K` Tensor-Core) | **147–161.8 tok/s** live Pi (`158.8` cold) | `8,136/14,848` hot VRAM experts, `99.6%` cache hit (`218 ms` TTFT), `83.2%` MTP accept |
| **Apple M1 Ultra 64 GB** (`G13D` + Dual-ANE Hybrid A+ `--ane-prefill`) | **754 / 731 / 721 tok/s** (`20K / 31K / 51K`, **+42–45%** vs GPU) | **124 tok/s** peak · **74.0 / 73.8 / 69.7** (`20K / 31K / 51K`) | `56.3 GiB` UMA (100% resident), `0.22 s` fresh Pi (`98.8%` cached), `18–22 s` multi-file refactor |

Full Mistral 5 Nano Apple AGX & Dual-ANE Hybrid A+ reports: [docs/APPLE_AGX_MISTRAL5.md](docs/APPLE_AGX_MISTRAL5.md) and [docs/APPLE_ANE_HYBRID_PREFILL.md](docs/APPLE_ANE_HYBRID_PREFILL.md).

---

## Quality, Parity & Hardware Safety Metrics

Every release is gated by offline unit tests, bit-exact greedy parity checks, long-context needle retrieval, real-world agent coding tasks, and strict zero-leak hardware teardown:

| Verification Gate | Verified Result (`v0.6.1`) | Scope & Invariant |
|---|---|---|
| **Offline Unit Test Suite** | **74/74 PASS** (`ReleaseSafe`, native + `x86_64_v3`) | `asahi_abi`, `cdm`, `agxbin`, `hsaco`, `qmd`, `ane_templates` SHA-256, `packAffine8H13` layouts, `umax.8h` saturation/NaN bounds, `OutConvHelper`, `PrefixCache` (coexistence + eviction telemetry), `ThinkingBudget`, `Qwen4Nv` prefill deadline scaling, Tekken/Tiktoken, AVX2/MXFP4 SIMD parity, CLI parsers |
| **Static ELF Invariant** | **`0` dynamic libraries** (`x86_64_v3` & `aarch64-linux-none`) | `readelf -d zig-out/bin/tako` prints `There is no dynamic section in this file.` |
| **Zero-Spill Kernel Invariant** | **`0` stack spills** across all NVIDIA, AMD & Apple kernels | Exact IEEE CUDA (`-O3`, no `--use_fast_math`, `local_mem_high_bytes=0`), RDNA 4 `.hsaco`, and all **44** Qwen4 + **40** Mistral 5 G13X `.agxbin` shaders |
| **Greedy `S=1 == S=2` MTP Parity** | **0 mismatches** on all 3 vendors | RTX 5090: `128/128` Qwen4 & `0-ULP` Mistral 5; RX 9060 XT: `32/32`; M1 Ultra: `0/64` short, `0/10` @ `28K`, identical 400-tok HTTP MD5 (`MTP == S=1`) |
| **Long-Context Needle Retrieval** | **100% exact** up to `56K` (`Qwen4`) & `84K` (`Mistral 5`) | Exact secret codes (`2468-SAMMAL`, `4821-KORPPI`, `9157-LAAKSO`, `8429-KUUSI`) with decoy codes present; verified at `84.1K` tokens on M1 Ultra (`742.6 tok/s` Dual-ANE cold prefill, `167 ms` `N-1` cache repeat, `77.1 tok/s` MTP decode) |
| **ANE Numerical & Fault Safety** | **`nf=0`** across `109` consecutive `S=512` chunks (`56K`) + `105` `S=1024` M5 chunks | Branchless `umax.8h` catches `|x| >= 32768`, `Inf`, `NaN`; CLI `--ane-fault-at` / `--ane-fault-stage` verified `0`-mismatch lazy GPU recovery across every stage (`gdn_qkv`, `gdn_z`, `se`, `attn_q`, `gdp`, `w1`, `wo`, `sh`) |
| **Real-World Agent Coding (`Pi`)** | **15/15 unit tests PASS** (tests untouched) | Multi-file debugging & refactoring over LAN SSE with XML/OpenAI tool calls, multi-turn prefix reuse (`cached == prev_prompt - 1`), and Finnish/English morphology, logic, arithmetic & medical translation checks |
| **Hardware Teardown & Desktop Safety** | **`active_allocs=0, live_binds=0, 0 MiB leak, 0 dmesg faults`** | `DRM_ASAHI_PRIORITY_LOW` on Apple desktop, hard `2 GiB` VRAM cushion on RDNA 4 desktop, `--gpu <pci_dbdf>` multi-GPU isolation, `0.00%` idle worker CPU (`futex_do_wait`) |

---

## Architecture Highlights

- **NVIDIA RTX (`sm_86`, `sm_120`, `src/hal/nv/`):** Direct RM/UVM ioctls, TSG/GPFIFO/USERD, QMDv3/QMDv5, `DMA_COPY`, VRAM-resident replay graphs, FlashAttention-2 BF16 Tensor-Core prefill SDPA (`mma.sync.aligned.m16n8k16`), `.tako` v1 binary weight cache (`TAKO0001` + `FastCrc32`), 4-slot VRAM `KV+GDN Archive` (`15.8 ms` 24K restore), and AVX2/FMA persistent futex CPU Hybrid MoE for 8 GB GPUs & 95B Mistral 5.
- **AMD RDNA 4 (`gfx1200`, `src/hal/amd/`):** Direct `/dev/kfd` + `/dev/dri/renderD*`, HSA 1.2 AQL user-mode queues, `v_wmma_f32_16x16x16_bf16` dense & `TILE_T=32` grouped MoE prefill, `S=2` weight-sharing MTP verify, 1-doorbell `AmdReplayGraph`, and balanced per-layer ReBAR VRAM hot-slot pool with LFU hysteresis promotion.
- **Apple Silicon (`G13X` + Dual-ANE, `src/hal/apple/`):** Direct `drm_asahi` compute command queues (`16 KiB` UAT pages, `AgxReplayGraph`), 44 Qwen4 + 40 Mistral 5 zero-spill G13X shaders (SLC-tiled 3-pass prefill attention, 3-pass long-ctx decode attention, direct-register `frag_rc` CoopMat GEMMs, 0-SMEM `small_m`), and weightless resident-BO Dual-ANE (`omarchy-ane` ABI 1.1.0, sysfs DVFS health guard, 8-thread init pack, 4-thread `OutConvHelper` output conversion).
- **Unified Zero-Libc HTTP/SSE Server (`src/server.zig` & `src/server/`):** OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/completions`) + Ollama (`/api/tags`, `/api/ps`, `/api/chat`, `/api/generate`, `/api/show`, `/api/version`) APIs, dual-stack IPv4/IPv6 (`--host ::`), API-key auth with per-owner isolation, 10-slot tiered `PrefixCache` (Dynamic LCP + `sys_msg_end` + `EvictLimit` coexistence), `X-Tako-Session` pinning, `ThinkingBudget` soft-close, fast client-abort, clean `SIGTERM` handling, and zero-retention session scrub.

---

## Build & Test

Requires **Zig 0.16.0** on Linux (`x86_64` or `aarch64`):

```bash
# Run full offline unit test suite (74/74, no GPU required)
zig build test -Doptimize=ReleaseSafe

# Build 100% static x86_64_v3 (AVX2/FMA) ReleaseFast binary
zig build -Doptimize=ReleaseFast -Dcpu=x86_64_v3

# Build 100% static aarch64 (Apple Silicon / Asahi Linux) ReleaseFast binary
zig build -Doptimize=ReleaseFast -Dtarget=aarch64-linux-none

# Verify zero dynamic library dependencies
readelf -d zig-out/bin/tako
# -> There is no dynamic section in this file.
```

---

## Quick Start

```bash
# Probe available hardware
./zig-out/bin/tako probe       # NVIDIA RM/UVM
./zig-out/bin/tako amd-probe   # AMD KFD/RDNA 4
./zig-out/bin/tako agx-probe   # Apple AGX G13X (drm_asahi)

# Generate an API key
mkdir -p ~/.config/tako && chmod 700 ~/.config/tako
openssl rand -hex 32 > ~/.config/tako/api-keys && chmod 600 ~/.config/tako/api-keys

# Serve Qwen4-35B-A3B on Apple M1 Ultra (AGX + full_dense Dual-ANE, 96K ctx, dual-stack)
./zig-out/bin/tako serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --backend agx --host :: --port 8098 \
  --max-ctx 98304 --uma-mb 54000 --ane-prefill \
  --api-keys-file ~/.config/tako/api-keys

# Serve Mistral 5 Nano 95B-A7B on Apple M1 Ultra (AGX + Dual-ANE Hybrid A+, 96K ctx)
./zig-out/bin/tako serve /path/to/mistral5-nano-95b-a7b \
  --backend agx --host :: --port 8098 \
  --max-ctx 98304 --prefix-cache-mb 3072 --uma-mb 58500 --ane-prefill \
  --api-keys-file ~/.config/tako/api-keys

# Serve Qwen4-35B-A3B on NVIDIA RTX 5090 (128K ctx, 4-slot VRAM KV archive, MTP)
./zig-out/bin/tako serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --backend nv --gpu 0000:02:00.0 --host 127.0.0.1 --port 8109 \
  --max-ctx 131072 --kv-q8 --kv-archive-slots 4 \
  --api-keys-file ~/.config/tako/api-keys

# Serve Qwen4-35B-A3B on AMD RDNA 4 (16 GB desktop GPU with 2 GiB compositor cushion)
./zig-out/bin/tako serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --backend amd --host 127.0.0.1 --port 8108 \
  --vram-mb 10752 --max-ctx 65536 --kv-archive-slots 4 \
  --api-keys-file ~/.config/tako/api-keys

# Optional: pack Qwen4 safetensors into a contiguous .tako binary cache for 8 GB Hybrid MoE
./zig-out/bin/tako pack /path/to/qwen4-35b-a3b-oq4e-mtp /path/to/qwen4.tako
./zig-out/bin/tako serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --cache /path/to/qwen4.tako --vram-mb 6144 --hybrid-moe --cpu-threads 16 \
  --port 8098 --api-keys-file ~/.config/tako/api-keys
```

### Common `tako serve` Flags

| Flag | Default | Description |
|---|---|---|
| `--backend auto\|nv\|amd\|agx` | `auto` | Force NVIDIA RM/UVM, AMD KFD, or Apple AGX (`drm_asahi`) backend |
| `--gpu <pci\|index>` | auto | Select GPU by PCI DBDF (e.g. `0000:02:00.0`) or index |
| `--host`, `--port` | `127.0.0.1`, `8098` | Bind address (IPv4 or IPv6 dual-stack `::`) and port |
| `--max-ctx <N>` | `32768` | Maximum context window (e.g. `65536`, `98304`, `131072`) |
| `--kv-q8` / `--kv-bf16` | `--kv-q8` | KV cache precision (`Q8_0` uses ~715 MiB @ 64K, ~1.4 GiB @ 128K) |
| `--kv-archive-slots <N>` | `4` | Multi-slot KV+GDN archive slots (`0` disables, max `8`) |
| `--prefix-cache-mb <N>` | `2048` | Host RAM cap (MiB, `>= 64`) for self-contained multi-slot `PrefixCache` snapshots |
| `--vram-mb <N>` / `--uma-mb <N>` | `0` (auto) | Explicit VRAM/UMA cap in MiB (tiered MoE on NV, GTT spill on AMD, UMA guard on AGX) |
| `--ane-prefill` | off | Enable weightless resident-BO Dual-ANE prefill acceleration on Apple Silicon |
| `--cache <path.tako>` | none | Load pre-packed `.tako` v1 binary weight cache |
| `--hybrid-moe`, `--cpu-threads <N>` | off, auto | Enable AVX2/FMA CPU+GPU Hybrid MoE on NVIDIA (Qwen4 runs `S=1` decode with MTP disabled; Mistral 5 Nano keeps `S=2` MTP) |
| `--no-mtp`, `--no-prefix-cache` | off | Disable MTP speculation or prefix caching (enables per-request zero-retention scrub) |
| `--api-keys-file <path>` / `--api-key <k>` | required | Bearer / `X-API-Key` authentication (use `--allow-unauthenticated` for open loopback) |

---

## Pi 1.10+ Integration

Copy [integrations/pi/tako-provider.ts](integrations/pi/tako-provider.ts) into `~/.pi/agent/extensions/tako-provider.ts` and configure one or more endpoints in `~/.pi/agent/tako.json` (`chmod 600`):

```json
{
  "endpoints": [
    {
      "tag": "nv",
      "name": "Qwen4 35B-A3B (tako RTX 5090)",
      "url": "http://127.0.0.1:8109",
      "apiKey": "your-api-key-here",
      "contextWindow": 131072
    },
    {
      "tag": "agx",
      "name": "Qwen4 35B-A3B (tako Apple M1 Ultra)",
      "url": "http://127.0.0.1:8098",
      "apiKey": "your-agx-key-here",
      "contextWindow": 98304
    }
  ]
}
```

Run `pi --list-models` to confirm discovery, switch endpoints with `/model`, or inspect live health and prefix-cache telemetry with `/tako`.

---

## Documentation & License

- [docs/tako-architecture.md](docs/tako-architecture.md) — Bare-metal HAL architecture, NVIDIA/AMD ISA details, verified benchmark matrix, and RDNA 4 desktop safety rules.
- [docs/APPLE_AGX_QWEN4.md](docs/APPLE_AGX_QWEN4.md) — Apple Silicon M1 Ultra (`G13D` + `.full_dense` Dual-ANE) Qwen4-35B-A3B architecture, Gate 1–5 optimization progression, and `nanovk` comparison.
- [docs/APPLE_AGX_MISTRAL5.md](docs/APPLE_AGX_MISTRAL5.md) — Apple Silicon M1 Ultra bare-metal AGX backend and Mistral 5 Nano 95B-A7B benchmarks.
- [docs/APPLE_ANE_HYBRID_PREFILL.md](docs/APPLE_ANE_HYBRID_PREFILL.md) — Weightless Dual-ANE Hybrid A+ prefill architecture, H13 SRAM findings, and fault-recovery design.
- [AGENTS.md](AGENTS.md) — Contributor build/test commands, static-binary invariants, and hardware safety rules.
- [LICENSE](LICENSE) — MIT License.
