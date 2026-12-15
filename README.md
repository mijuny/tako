# tako

**Bare-metal Qwen4 inference engine in pure Zig.**

`tako` (*takoa*, Finnish for *to forge*) builds into a **single 100% static Linux x86_64 ELF binary** (`readelf -d`: `There is no dynamic section in this file.`) with **zero** user-space GPU libraries and **zero** libc dependencies: no `libvulkan.so`, no `libcuda.so`, no `libcudart.so`, no `libhsa-runtime64.so`, and no `libc.so.6`.

One static binary talks directly via Linux syscalls to:
- **NVIDIA RTX (`sm_86`, `sm_120`)** via `/dev/nvidiactl`, `/dev/nvidiaN`, `/dev/nvidia-uvm` (RM + UVM, TSG/GPFIFO/USERD, QMDv3/QMDv5, `DMA_COPY`, VRAM-resident replay graphs, AOT `cubin` kernels).
- **AMD RDNA 4 (`gfx1200`)** via `/dev/kfd` + `/dev/dri/renderDN` (KFD VM, ReBAR VRAM + GPU-cached GTT, HSA 1.2 AQL user-mode queues, RDNA 4 `v_wmma_f32_16x16x16_bf16` Tensor-Core prefill, 1-doorbell `AmdReplayGraph`, AOT `.hsaco` kernels).
- **CPU SIMD Hybrid MoE (x86_64 AVX2/FMA)** via a zero-libc persistent Linux futex thread pool executing RAM-resident cold experts concurrently with GPU VRAM-resident hot experts.

## Features

- **Full Qwen4-35B-A3B inference**: Gated DeltaNet (GDN) + Full Attention + Routed MoE + Shared Expert + Hyper-Connections + 6-bit LM head, Q8_0 and BF16 KV cache.
- **1-submit fused speculative MTP (`gamma=1`)** on both NVIDIA and AMD (`S=2` verify + draft1, O(1) fast accept, single-submit GPU rollback, MTP `PrefixSnapshot`).
- **`.tako` pre-packed binary weight cache (`TAKO0001`)**: 4096 B aligned, SHA-256 content-sampled source fingerprint, header CRC32 + directory SHA-256 + slice-by-8 IEEE `FastCrc32` payload verification, contiguous `1.6875 MiB` per-expert blocks, explicit norm-fold tag preventing double folding.
- **8 GB Hybrid MoE**: Runs the full 40-layer 20.05 GiB Qwen4-35B-A3B inside ~5.7 GiB VRAM with live hardware `DMA_COPY` hot-expert promotion and overlapped CPU SIMD cold-expert execution (`88.24 tok/s`, 2.89x vs direct UVM PCIe).
- **Unified HTTP/SSE server (`tako serve`)**: OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/completions`) and Ollama (`/api/tags`, `/api/ps`, `/api/chat`, `/api/generate`, `/api/show`, `/api/version`) APIs, reasoning & tool-call streaming, API-key auth with per-owner prefix isolation, session-keyed prefix cache (`X-Tako-Session`), fast client-abort detection, tail-only prefix tokenization fast path, standard `context_length_exceeded` responses, and zero-retention session memory scrub.
- **First-class Pi integration**: Ready-to-use `integrations/pi/tako-provider.ts` extension for Pi 1.10+ (auto-discovery from `/health`, session-pinned prefix caching, live footer telemetry, automatic context-overflow normalization).

## Build & Test

Requires Zig 0.16.0:

```bash
# Run all unit tests (no GPU required)
zig build test -Doptimize=ReleaseSafe

# Build 100% static x86_64_v3 (AVX2/FMA) ReleaseFast binary
zig build -Doptimize=ReleaseFast -Dcpu=x86_64_v3

# Verify zero dynamic library dependencies
readelf -d zig-out/bin/tako
```

## Quick Start

```bash
# Probe GPUs
./zig-out/bin/tako probe
./zig-out/bin/tako amd-probe

# Pack a Qwen4 checkpoint into a single .tako binary cache
./zig-out/bin/tako pack /path/to/qwen4-35b-a3b-oq4e-mtp /path/to/qwen4.tako

# Serve on full-VRAM NVIDIA GPU (auto-selects backend, MTP enabled)
./zig-out/bin/tako serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --cache /path/to/qwen4.tako --port 8098 --allow-unauthenticated

# Serve full 40L Qwen4 inside an 8 GB VRAM budget with CPU+GPU Hybrid MoE
./zig-out/bin/tako serve /path/to/qwen4-35b-a3b-oq4e-mtp \
  --cache /path/to/qwen4.tako --vram-mb 6144 --hybrid-moe --cpu-threads 16 \
  --port 8098 --allow-unauthenticated

# Benchmark AVX2/FMA CPU SIMD cold-expert throughput
./zig-out/bin/tako cpu-moe-bench --threads 16
```

## Verified Live Benchmarks

| Target | Workload | `tako` Bare-Metal | Notes |
|---|---|---|---|
| **RTX 5090 (`sm_120`)** | Qwen4-35B-A3B `S=1` / `S=2` fused MTP | `316` / `405-425 tok/s` | `128/128` exact parity, `0 MiB` leak |
| **RTX 5090 (`sm_120`)** | Qwen4-35B-A3B `S=512` prefill | `8,567.8 tok/s` | Exact integer-code BF16 Tensor-Core MMA |
| **RTX 5090 + 5.7 GiB VRAM cap** | Full 40L Qwen4 (`20.05 GiB`) Hybrid MoE | **`88.24 tok/s`** | 2.89x vs direct PCIe (`30.53 tok/s`), `0 MiB` leak |
| **RX 9060 XT (`gfx1200`)** | RDNA 4 WMMA `S=64` prefill + 1-submit MTP | `812.0 tok/s` (`12.24x` vs `S=1`) | `0.0000` diff, `32/32` MTP parity, `active_allocs=0` |
| **RTX 3070 Ti (`sm_86`)** | `membw` / `affine8` (`QMDv3`) | `541.3` / `544.4 GB/s` | Direct RM/UVM, `0 MiB` leak |
| **x86_64 AVX2/FMA CPU** | `cpu-moe-bench` (108 MiB cold DRAM pool) | `46-68 GB/s` RAM | 1.9x-2.8x faster than PCIe Gen4 |

## Architecture & Docs

See [docs/tako-architecture.md](docs/tako-architecture.md) for the full bare-metal design, HAL architecture, milestone status, and hardware safety guidelines.
