# tako

**Bare-metal Qwen4 & Mistral 5 Nano inference engine in pure Zig.**

`tako` (*takoa*, Finnish for *to forge*) compiles into a **single 100% static Linux ELF binary** (`x86_64` or `aarch64`, `readelf -d`: `There is no dynamic section in this file.`) with **zero** user-space GPU libraries and **zero** libc dependencies: no `libvulkan.so`, no `libcuda.so`, no `libcudart.so`, no `libhsa-runtime64.so`, and no `libc.so.6`.

One static binary talks directly via Linux syscalls to:
- **NVIDIA RTX (`sm_86`, `sm_120`)** via `/dev/nvidiactl`, `/dev/nvidiaN`, and `/dev/nvidia-uvm` (RM + UVM, TSG/GPFIFO/USERD, QMDv3/QMDv5, `DMA_COPY`, VRAM-resident replay graphs, AOT `cubin` kernels).
- **AMD RDNA 4 (`gfx1200`)** via `/dev/kfd` and `/dev/dri/renderDN` (KFD VM, balanced ReBAR VRAM hot-slot pool + GPU-cached GTT, HSA 1.2 AQL user-mode queues, RDNA 4 `v_wmma_f32_16x16x16_bf16` Tensor-Core dense + grouped MoE prefill, `S=2` weight-sharing MTP verify, 1-doorbell `AmdReplayGraph`, AOT `.hsaco` kernels).
- **Apple Silicon M1 Ultra (`G13X` / Asahi Linux `aarch64`)** via `/dev/dri/renderDN` (`drm_asahi` ioctls, zero-libc AGX compute command queues, `AgxReplayGraph`, 40 embedded AOT `.agxbin` shaders, 8×8×8 HW `simdmat` coopmat GEMM/MoE/SDPA, `S=2` native MTP).
- **CPU SIMD Hybrid MoE (x86_64 AVX2/FMA)** via a zero-libc persistent Linux futex thread pool executing RAM-resident cold experts concurrently with GPU VRAM-resident hot experts.

## Highlights (`v0.4.0`)

- **Mistral 5 Nano 95B-A7B bare-metal engine (NVIDIA RTX 5090 + Apple M1 Ultra AGX)**: Full 36-layer hybrid GDP-H3 + Sparse MQA/DSA + 512-expert MXFP4 MoE + Tekken v15 (`262,144` vocab) + native `S=2` MTP speculative decoding (`mtp_layers.0`), Block-32 FP8-E4M3 dense projections, lossless 2-stage Cauchy-Schwarz FP8 LM head, and true `enable_thinking: false` support:
  - **1× RTX 5090 (`sm_120`, 32 GB VRAM + host RAM):** Hybrid GPU+CPU MXFP4 MoE (`8,136/14,848` hot experts in VRAM + 16-thread AVX2 `vpermps` CPU pool + overlapped `DMA_COPY` promotion), `TILE_M=32` Tensor-Core prefill (`629 tok/s` 4K cold prefill), and native `S=2` MTP decode (**`140–158 tok/s`** live/cold decode, 64K context).
  - **Apple M1 Ultra (`G13X`, 64 GB UMA):** Direct `drm_asahi` bare-metal backend (`--backend agx`, `aarch64-linux-none` static ELF), exact-`S` replay graphs, HW coopmat FP8/MXFP4/SDPA, and native `S=2` MTP (**`124 tok/s`** decode, **`485+ tok/s`** prefill, 64K context). See [docs/APPLE_AGX_MISTRAL5.md](docs/APPLE_AGX_MISTRAL5.md).
- **Dual-Stack Server, 4-Slot LRU `PrefixCache` & `ThinkingBudget`**: IPv4/IPv6 (`--host ::` with mandatory API-key auth), 10-slot tiered `PrefixCache` (4 system/LCP + 4 prompt-end + 2 turn-end with `EvictLimit` coexistence up to 51K+31K+20K), Dynamic LCP + `sys_msg_end` cross-session prefix hits, and automatic `ThinkingBudget` soft-close with answer-token reserve.

- **Full Qwen4-35B-A3B inference (up to 128K+ context)**: Gated DeltaNet (GDN) + Full Attention + Routed MoE + Shared Expert + Hyper-Connections + 6-bit LM head, `Q8_0` (default) and `BF16` KV cache.
- **AMD RDNA 4 (`gfx1200`) High-Throughput Prefill & Balanced LFU MoE (`v0.2.0`)**: `MAX_BATCH=512` prefill with `TILE_T=32` grouped WMMA MoE (128-byte coalesced wave-private LDS Q4 panels eliminating PCIe stride amplification, 0 stack spills), WMMA HC up-mix & router, `S=2` weight-sharing MTP verify kernels, cached dynamic-position MTP draft graphs, ReBAR VRAM expert pointer tables, and a fixed per-layer balanced ReBAR VRAM hot-slot pool with prefill-seeded + hysteresis LFU promotion (**`448-560 tok/s` cold prefill** up to 8K ctx, **6.9x-8.6x** vs `v0.1.1`; **`57.4 tok/s` MTP / `50.2 tok/s` plain decode**, **2.80x** MTP speedup; hard 2 GiB desktop VRAM cushion; 0 kernel faults).
- **FlashAttention-2 BF16 Tensor-Core prefill SDPA (`sm_86` + `sm_120`)**: Tiled `mma.sync.aligned.m16n8k16` (`Br=64` = 8 tokens x 8 GQA heads, `Bc=32`, 48 KiB static SMEM, zero stack spills, convex-corrected `Q8_0` scale folding, 4-way KV split for `pos >= 2048`) delivering **`5,753 tok/s` (`7.83 s`) cold prefill at 45K context** and **`7,007 tok/s` (`3.44 s`) at 24K context** on RTX 5090.
- **1-submit fused speculative MTP (`gamma=1`)** on both NVIDIA and AMD (`S=2` verify + draft1, O(1) fast accept, single-submit GPU rollback, MTP `PrefixSnapshot`).
- **Multi-slot compact KV+GDN session archive (`--kv-archive-slots`, default 4)**: Keeps active GPU KV slab addresses fixed (zero replay-graph re-recording), archives divergent sessions into spare VRAM via batched `copyAsync` on NVIDIA (with automatic Host-RAM fallback) and Host RAM on AMD, uses lineage-aware prefix matching + cost-weighted LRU so side/compaction requests never evict deep coding sessions (**`15.8 ms`** 24K VRAM archive restore), validates monotonic `kv_gen`, and cryptographically scrubs all slots on owner switch or shutdown.
- **`.tako` pre-packed binary weight cache (`TAKO0001`)**: 4096 B aligned, SHA-256 content-sampled source fingerprint (`TAKO_FP_V2`), header CRC32 + directory SHA-256 + slice-by-8 IEEE `FastCrc32` payload verification, contiguous `1.6875 MiB` per-expert blocks, and explicit norm-fold tagging.
- **8 GB Hybrid MoE**: Runs the full 40-layer 20.05 GiB Qwen4-35B-A3B inside ~5.7 GiB VRAM with live hardware `DMA_COPY` hot-expert promotion and overlapped AVX2/FMA CPU SIMD cold-expert execution (**`88.24 tok/s`**, 2.89x vs direct UVM PCIe).
- **Unified HTTP/SSE server (`tako serve`)**: OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/completions`) and Ollama (`/api/tags`, `/api/ps`, `/api/chat`, `/api/generate`, `/api/show`, `/api/version`) APIs, reasoning & tool-call streaming, API-key auth with per-owner prefix isolation, `X-Tako-Session` prefix pinning, fast client-abort detection, tail-only prefix tokenization fast path, dead-zone-safe `context_length_exceeded` overflow responses, clean `SIGTERM` interruption without bogus `finish_reason: "length"`, and zero-retention session memory scrub.
- **First-class Pi 1.10+ integration**: Drop-in [integrations/pi/tako-provider.ts](integrations/pi/tako-provider.ts) supporting `~/.pi/agent/tako.json` multi-endpoint routing, live `/health` `max_ctx` discovery/sync, footer tok/s + cache % telemetry, and `/tako` inspection.

## Build & Test

Requires **Zig 0.16.0** on Linux x86_64:

```bash
# Run all unit tests (offline, no GPU required)
zig build test -Doptimize=ReleaseSafe

# Build 100% static x86_64_v3 (AVX2/FMA) ReleaseFast binary
zig build -Doptimize=ReleaseFast -Dcpu=x86_64_v3

# Or build 100% static aarch64 (Apple Silicon / Asahi Linux) ReleaseFast binary
zig build -Doptimize=ReleaseFast -Dtarget=aarch64-linux-none

# Verify zero dynamic library dependencies
readelf -d zig-out/bin/tako
# -> There is no dynamic section in this file.
```

## Quick Start

```bash
# Probe available GPUs
./zig-out/bin/tako probe
./zig-out/bin/tako amd-probe

# Optional: pack a Qwen4 safetensors directory into a single .tako binary cache
./zig-out/bin/tako pack /path/to/qwen4-35b-a3b-oq4e-mtp /path/to/qwen4.tako

# Generate an API key
mkdir -p ~/.config/tako && chmod 700 ~/.config/tako
openssl rand -hex 32 > ~/.config/tako/api-keys && chmod 600 ~/.config/tako/api-keys

# Serve on NVIDIA (e.g. 128K context, 4-slot VRAM KV archive, MTP enabled)
./zig-out/bin/tako serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --backend nv --gpu 0000:02:00.0 --host 127.0.0.1 --port 8109 \
  --max-ctx 131072 --kv-q8 --kv-archive-slots 4 \
  --api-keys-file ~/.config/tako/api-keys

# Serve on AMD RDNA 4 (16 GB desktop GPU with compositor VRAM headroom)
./zig-out/bin/tako serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --backend amd --host 127.0.0.1 --port 8108 \
  --vram-mb 10752 --max-ctx 65536 --kv-archive-slots 4 \
  --api-keys-file ~/.config/tako/api-keys

# Serve full 40L Qwen4 inside an 8 GB VRAM budget with CPU+GPU Hybrid MoE
./zig-out/bin/tako serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --cache /path/to/qwen4.tako --vram-mb 6144 --hybrid-moe --cpu-threads 16 \
  --port 8098 --api-keys-file ~/.config/tako/api-keys
```

### Common `tako serve` Flags

| Flag | Default | Description |
|---|---|---|
| `--backend auto\|nv\|amd\|agx` | `auto` | Force NVIDIA RM/UVM, AMD KFD, or Apple AGX (`drm_asahi`) backend |
| `--gpu <pci\|index>` | auto | Select GPU by PCI DBDF (e.g. `0000:02:00.0`) or index |
| `--host`, `--port` | `127.0.0.1`, `8098` | Bind address (IPv4 or IPv6 `::`) and port |
| `--max-ctx <N>` | `32768` | Maximum context window (e.g. `65536`, `131072`) |
| `--kv-q8` / `--kv-bf16` | `--kv-q8` | KV cache precision (`Q8_0` uses ~715 MiB @ 64K, ~1.4 GiB @ 128K) |
| `--kv-archive-slots <N>` | `4` | Multi-slot KV+GDN archive slots (`0` disables, max `8`) |
| `--vram-mb <N>` / `--uma-mb <N>` | `0` (auto) | Explicit VRAM/UMA cap in MiB (triggers tiered MoE on NVIDIA, GTT spill on AMD, UMA cap on AGX) |
| `--cache <path.tako>` | none | Load pre-packed `.tako` v1 binary weight cache |
| `--hybrid-moe`, `--cpu-threads <N>` | off, auto | Enable AVX2/FMA CPU+GPU Hybrid MoE (NVIDIA tiered mode) |
| `--no-mtp`, `--no-prefix-cache` | off | Disable MTP speculation or prefix caching (enables per-request zero-retention scrub) |
| `--api-keys-file <path>` / `--api-key <k>` | required | Bearer / `X-API-Key` authentication (use `--allow-unauthenticated` for open loopback) |

## Pi 1.10+ Integration

Copy [integrations/pi/tako-provider.ts](integrations/pi/tako-provider.ts) into `~/.pi/agent/extensions/tako-provider.ts` and configure one or more endpoints in `~/.pi/agent/tako.json` (`chmod 600`):

```json
{
  "endpoints": [
    {
      "tag": "gpu",
      "name": "Qwen4 35B-A3B (tako RTX 5090)",
      "url": "http://127.0.0.1:8109",
      "apiKey": "your-api-key-here",
      "contextWindow": 131072
    },
    {
      "tag": "local",
      "name": "Qwen4 35B-A3B (tako local)",
      "url": "http://127.0.0.1:8108",
      "apiKey": "your-local-key-here",
      "contextWindow": 65536
    }
  ]
}
```

Then run `pi --list-models` to confirm discovery, switch endpoints with `/model`, or inspect live health/cache telemetry with `/tako`.

## Verified Hardware Benchmarks

| Target | Workload | `tako` Bare-Metal | Notes |
|---|---|---|---|
| **RTX 5090 (`sm_120`)** | Mistral 5 Nano 95B-A7B hybrid `S=2` MTP (64K ctx) | **`140–158 tok/s`** | `629 tok/s` 4K cold prefill, FP8 dense + 8K hot MXFP4 experts + AVX2 CPU pool |
| **Apple M1 Ultra (`G13X`)** | Mistral 5 Nano 95B-A7B UMA `S=2` MTP (`--uma-mb 58000`) | **`124 tok/s`** | `485+ tok/s` prefill, 40 embedded `.agxbin` shaders, `drm_asahi`, `0 MiB` leak |
| **RTX 5090 (`sm_120`)** | Qwen4-35B-A3B `S=1` / `S=2` fused MTP | `316` / `405-425 tok/s` | `128/128` exact parity, `0 MiB` leak |
| **RTX 5090 (`sm_120`)** | Qwen4-35B-A3B `S=512` prefill (`Q8_0` / `BF16`) | `8,622` / `8,607 tok/s` | BF16 Tensor-Core GEMM + FlashAttention-2 |
| **RTX 5090 (`sm_120`)** | Qwen4-35B-A3B **45,056-tok** cold prefill (`Q8_0`) | **`5,753 tok/s` (`7.83 s`)** | 4-way split FlashAttention-2 (2.75x vs scalar `21.84 s`) |
| **RTX 5090 (`sm_120`)** | Live 24K prompt resume after divergent side requests | **`15.8 ms` archive restore** | `105.3 ms` total prefill, `296.6 tok/s` decode, needle 100% exact |
| **RTX 5090 + 5.7 GiB VRAM cap** | Full 40L Qwen4 (`20.05 GiB`) Hybrid MoE | **`88.24 tok/s`** | 2.89x vs direct PCIe (`30.53 tok/s`), `0 MiB` leak |
| **RX 9060 XT (`gfx1200`)** | Full 40L Qwen4 (`--vram-mb 10752`) 800-tok cold prefill (`S=512`) | **`447.7 tok/s` (`1.79 s`)** | **6.89x** vs `v0.1.1` (`12.32 s`), `0` kernel faults |
| **RX 9060 XT (`gfx1200`)** | Full 40L Qwen4 (`--vram-mb 10752`) **7,775-tok** cold prefill | **`559.5 tok/s` (`13.90 s`)** | **~8.6x** vs `v0.1.1`, `TILE_T=32` coalesced LDS WMMA MoE |
| **RX 9060 XT (`gfx1200`)** | Full 40L Qwen4 (`--vram-mb 10752`) `S=1` / `S=2` fused MTP decode | **`50.2` / `57.4 tok/s`** | **2.80x** MTP speedup (`20.5 -> 57.4 tok/s`), 69-75% VRAM hit, exact parity |
| **RX 9060 XT (`gfx1200`)** | Live 64K desktop server (`--vram-mb 10752`, `archive=4`) | **`4.55 s` cold 1.4K, `39.6 tok/s` warm** | **5.56x** cold prefill (`25.3 s -> 4.55 s`), hard `2 GiB` desktop cushion, `0` faults |
| **RTX 3070 Ti (`sm_86`)** | `membw` / `affine8` (`QMDv3`) | `541.3` / `544.4 GB/s` | Direct RM/UVM, `0 MiB` leak |
| **x86_64 AVX2/FMA CPU** | `cpu-moe-bench` (108 MiB cold DRAM pool) | `46-68 GB/s` RAM | 1.9x-2.8x faster than PCIe Gen4 |

## Architecture & Docs

- [docs/tako-architecture.md](docs/tako-architecture.md) — Bare-metal HAL architecture, NVIDIA/AMD ISA details, verified benchmark matrix, and RDNA 4 desktop safety guidelines.
- [docs/APPLE_AGX_MISTRAL5.md](docs/APPLE_AGX_MISTRAL5.md) — Apple Silicon M1 Ultra (`G13X` / Asahi Linux) bare-metal AGX backend and Mistral 5 Nano benchmarks.
- [AGENTS.md](AGENTS.md) — Contributor build/test commands, static-binary invariants, and hardware safety rules.
- [LICENSE](LICENSE) — MIT License.
