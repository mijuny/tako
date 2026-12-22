# tako

**A fast, completely self-contained local AI engine — one single Linux program with zero external libraries that talks directly to NVIDIA, AMD, and Apple Silicon hardware.**

`tako` (*takoa*, Finnish for *to forge*) runs large open-weight AI models (**Qwen4-35B-A3B** and **Mistral 5 Nano 95B-A7B**) directly on your own computer. There is nothing to install alongside it: **no Python, no Docker, no CUDA toolkit, no ROCm, no Vulkan, and not even the system C library**. Download or compile one standalone file (`~22–30 MB`), point it at a model folder, and start serving OpenAI- and Ollama-compatible requests locally.

---

## Why `tako` Exists

Running AI locally usually means installing gigabytes of drivers, runtimes, containers, and software packages that sit between your prompt and your graphics card. Every extra layer slows things down, breaks on system updates, and adds millions of lines of third-party code you have to trust.

`tako` takes the opposite approach: **remove every middleman and speak directly to the Linux kernel and hardware.**

![Why tako Exists: Traditional AI Stack vs tako](docs/images/why_tako_stack.svg)

- **Built for Speed & Efficiency:** By cutting out translation layers and pre-packaging every GPU calculation right inside the program, `tako` runs **10–49% faster** than Vulkan-based engines on the exact same hardware. On Apple Silicon, it runs the GPU and both built-in Neural Engines side by side. It also remembers earlier parts of long conversations so follow-up turns start in a fraction of a second instead of re-reading tens of thousands of words.
- **Zero External Dependencies:** `tako` is written in pure Zig and compiles into a single self-contained file. There are no shared libraries to clash, no runtime shader compilers to stall startup, and no driver toolkit versions to keep in sync. If your Linux kernel sees your GPU, `tako` runs.
- **Stronger Security & Privacy by Design:** Independence from external libraries is also a security feature. With zero third-party packages, zero telemetry, and a compact, readable codebase (~60,000 lines total), the attack surface is tiny and auditable. Everything runs 100% offline, supports per-user API keys on local networks, and **automatically wipes GPU and system memory** when switching users or shutting down.
- **Safe on Shared Desktop Machines:** `tako` is designed to run on real daily workstations without freezing your screen or leaking memory — using low-priority desktop scheduling on Apple Silicon, reserving display memory on AMD desktops, and verifying zero memory leaks on every exit.

---

## How `tako` Is Built (Shared Core vs. Hardware-Specific Modules)

Following the `v0.6.0` modular rewrite, `tako` is organized into three clean layers so improvements to the server, caching, or security automatically work on every GPU vendor — while low-level hardware code stays strictly separated.

![How tako Is Built: Shared Core vs Hardware and Model Modules](docs/images/tako_architecture_map.svg)

### What Is Shared Everywhere
- **Built-in Web Server (`src/server.zig`, `src/server/`):** Speaks both the OpenAI and Ollama APIs over IPv4 and IPv6, enforces API keys, isolates users, cancels abandoned requests immediately, and scrubs memory on shutdown.
- **Smart Conversation Memory (`src/server/cache.zig`, `src/models/kv_archive.zig`):** Automatically caches shared system instructions and previous turns across sessions (so coding agents do not pay to re-read their prompt on every turn), and gently closes runaway reasoning loops while reserving space for the final answer.
- **Text, Weights & CPU Helper Pool (`src/tokenizer.zig`, `src/sampler.zig`, `src/pack/`, `src/kernels/cpu/`):** Handles text tokenization, chat formatting, tool calls, model file loading, fast packed weight caches, and a zero-idle-CPU worker pool that lets smaller GPUs overflow large models into system RAM.

### What Is Model-Specific
- **Qwen4-35B-A3B (`src/models/qwen4_*`):** Runs across **NVIDIA, AMD, and Apple Silicon**, with speculative multi-token generation built in.
- **Mistral 5 Nano 95B-A7B (`src/models/mistral5_*`):** Runs on **NVIDIA** and **Apple Silicon** up to **128K context**, with sparse long-context attention and speculative generation.

### What Is Hardware-Specific
- **NVIDIA RTX (`src/hal/nv/`, `src/kernels/nv/`):** Talks straight to the Linux NVIDIA kernel driver using embedded exact-precision GPU programs, fast replay graphs, and optional CPU+GPU hybrid mode so large models even fit on 8 GB cards.
- **AMD RDNA 4 (`src/hal/amd/`, `src/kernels/amd/`):** Talks straight to the Linux KFD kernel interface using embedded RDNA 4 compute programs, single-doorbell replay queues, and a hard desktop VRAM safety buffer.
- **Apple Silicon (`src/hal/apple/`, `src/kernels/apple/`):** Talks straight to the Asahi Linux GPU driver **and** both Apple Neural Engines simultaneously, with 84 embedded Apple GPU programs and automatic fallback to GPU if a Neural Engine ever reports an anomaly.

> Looking for exact ioctls, memory layouts, shader counts, and kernel details? See the [Technical Reference](docs/TECHNICAL_REFERENCE.md) and [Low-Level HAL Architecture](docs/tako-architecture.md).

---

## How a Request Works (Step-by-Step)

When your app or coding agent sends a message to `tako`, everything happens inside that single local process — from checking your API key and reusing cached conversation memory to running straight on the hardware and cleaning up afterward:

![How a Request Flows Through tako](docs/images/tako_request_flow.svg)

---

## Performance at a Glance

All results below are measured end-to-end on real hardware with identical model weights and exact-answer verification. For complete numbers, latency breakdowns, and hardware configurations, see the [Full Benchmark Tables](docs/TECHNICAL_REFERENCE.md#1-detailed-performance-tables).

### Qwen4-35B-A3B Across NVIDIA, Apple Silicon & AMD

![Qwen4-35B-A3B Multi-Vendor Performance](docs/images/qwen4_throughput.svg)

- **NVIDIA RTX 5090 (32 GB):** Reads prompts at up to **8,622 tokens/s** and writes replies at **405–425 tokens/s** — **10–36% faster** than Vulkan on the same card (still **233 tokens/s** deep into a 64K conversation).
- **Apple M1 Ultra (64 GB, Asahi Linux):** Reads prompts at **1,121 tokens/s** using both Neural Engines alongside the GPU, and writes at **89–112 tokens/s** (`72–86 tokens/s` at 21K–56K context).
- **AMD RX 9060 XT (16 GB desktop):** Runs comfortably while driving a live desktop monitor at **448–560 tokens/s** prompt reading and **57 tokens/s** generation.
- **8 GB GPU Hybrid Mode:** Splits large models automatically between GPU memory and fast CPU worker threads (**88 tokens/s** with a 5.7 GB VRAM cap).

### Head-to-Head on Apple M1 Ultra: `tako` vs. Vulkan (`nanovk`)

![Apple M1 Ultra Qwen4-35B-A3B: tako vs nanovk](docs/images/m1_ultra_vs_nanovk.svg)

- **22–49% faster long-document reading:** A 56,000-token document drops from `129.4 s` to **`87.0 s`** cold — and repeating it drops from `136 s` to **`5.7 s`** (**23.9× faster**) thanks to built-in multi-session caching.
- **17–23% faster long-context writing** (`71.7–85.8 tokens/s` vs `58.4–73.4 tokens/s`).
- **8.5× faster fresh coding-agent startup** (`0.36 s` vs `3.13 s`) with **zero** external Vulkan or Neural Engine runtime files.

### Mistral 5 Nano 95B-A7B (NVIDIA RTX 5090 & Apple M1 Ultra)

![Mistral 5 Nano 95B-A7B Performance](docs/images/mistral5_throughput.svg)

- **NVIDIA RTX 5090 (32 GB, Hybrid):** **629 tokens/s** prompt reading and **147–162 tokens/s** live coding-agent generation.
- **Apple M1 Ultra (64 GB, 100% in unified memory):** **721–754 tokens/s** prompt reading with Dual-ANE acceleration (**+42–45%** over GPU alone) and **81 tokens/s** sustained average across **1,082 continuous real-world agent requests** (`38.4M` tokens processed, up to **84K context**, zero errors).

---

## Reliability & Verification

Every release of `tako` is checked before shipping — not just for speed, but for accuracy and system safety:

- **74 automated offline tests** pass without needing a GPU (checking hardware command formats, memory bounds, caching, text parsing, and math accuracy).
- **Zero dynamic library check:** Every `x86_64` and `aarch64` build is verified to contain zero external library links.
- **Exact long-context accuracy:** Verified 100% exact needle-in-a-haystack recall up to **56K tokens** (Qwen4) and **84K tokens** (Mistral 5), plus bit-exact parity between normal and speculative decoding.
- **Real coding-agent & hardware-safety checks:** Verified on multi-file debugging/refactoring tasks and strict zero-memory-leak, zero-kernel-error teardown across all three GPU vendors.

Read the complete pass/fail matrix in [Verification Gates & Safety Metrics](docs/TECHNICAL_REFERENCE.md#2-quality-parity--hardware-safety-metrics-v061).

---

## Quick Start

### 1. Get `tako`

Download a pre-built static Linux binary from [GitHub Releases](https://github.com/mijuny/tako/releases), or build from source with **Zig 0.16.0**:

```bash
# Run offline unit tests (74/74, no GPU required)
zig build test -Doptimize=ReleaseSafe

# Build a 100% static binary (choose your CPU architecture)
zig build -Doptimize=ReleaseFast -Dcpu=x86_64_v3           # x86_64 Linux
zig build -Doptimize=ReleaseFast -Dtarget=aarch64-linux-none  # ARM64 / Asahi Linux
```

### 2. Check Your Hardware & Start Serving

```bash
# Check detected hardware (choose your GPU)
./zig-out/bin/tako probe       # NVIDIA
./zig-out/bin/tako amd-probe   # AMD
./zig-out/bin/tako agx-probe   # Apple Silicon (Asahi Linux)

# Create a local API key
mkdir -p ~/.config/tako && chmod 700 ~/.config/tako
openssl rand -hex 32 > ~/.config/tako/api-keys && chmod 600 ~/.config/tako/api-keys

# Start the server (auto-detects your GPU and model)
./zig-out/bin/tako serve /path/to/model-directory \
  --host 127.0.0.1 --port 8098 --max-ctx 65536 \
  --api-keys-file ~/.config/tako/api-keys
```

- **Apple M1 Ultra (Mistral 5 Nano, 96K context + Dual-ANE):** add `--backend agx --max-ctx 98304 --prefix-cache-mb 3072 --uma-mb 58500 --ane-prefill`
- **Apple M1 Ultra (Qwen4, 96K context + Dual-ANE):** add `--backend agx --max-ctx 98304 --uma-mb 54000 --ane-prefill`
- **NVIDIA 8 GB GPU (Hybrid CPU+GPU mode):** pack once with `tako pack <model_dir> qwen4.tako`, then serve with `--cache qwen4.tako --vram-mb 6144 --hybrid-moe`
- **AMD 16 GB desktop GPU:** add `--backend amd --vram-mb 10752` to preserve a safe desktop display margin

See [All CLI Flags & Server Options](docs/TECHNICAL_REFERENCE.md#4-cli-flags--server-reference) for the complete flag reference.

### 3. Connect Your Tools or Coding Agent (`Pi 1.10+`)

Any OpenAI-compatible (`/v1/chat/completions`) or Ollama-compatible (`/api/chat`) client works out of the box. For **Pi 1.10+**, copy [integrations/pi/tako-provider.ts](integrations/pi/tako-provider.ts) to `~/.pi/agent/extensions/` and add your server to `~/.pi/agent/tako.json` (`chmod 600`):

```json
{
  "endpoints": [
    {
      "tag": "local",
      "name": "Local tako Server",
      "url": "http://127.0.0.1:8098",
      "apiKey": "your-api-key-here",
      "contextWindow": 98304
    }
  ]
}
```

Use `/model` to switch models or `/tako` to view live speed, context size, and cache hit rate.

---

## Acknowledgements & Prior Art

`tako` is a standalone, pure-Zig, zero-dependency engine that builds upon ideas and Linux kernel interfaces pioneered by open-source projects:

- **[neuralsplice](https://github.com/joshuaswarren/neuralsplice)** (Apache-2.0, Joshua Warren) — Inspiration for `tako`'s adaptive speculative depth controller (`ReflexController`) and zero-weight history/n-gram prompt-lookup drafting (`NgramLookup`, `S=4`) in [`src/server/speculate.zig`](src/server/speculate.zig).
- **[omarchy-ane](https://github.com/joshuaswarren/omarchy-ane)** (Joshua Warren) — Linux Dual-ANE kernel driver (`ane.ko`, ABI 1.1) and Apple H13 Neural Engine hardware/template interface targeted by [`src/hal/apple/ane_device.zig`](src/hal/apple/ane_device.zig) and [`src/hal/apple/ane_templates.zig`](src/hal/apple/ane_templates.zig).
- **Asahi Linux (`drm_asahi`)**, **NVIDIA `open-gpu-kernel-modules`**, and **Linux AMD KFD (`amdkfd`)** — Direct kernel UAPI interfaces spoken via raw Linux `ioctl`/`mmap` syscalls with zero user-space runtime libraries.

---

## Documentation

| Guide | What You Will Find There |
|---|---|
| [Technical Reference & Benchmarks](docs/TECHNICAL_REFERENCE.md) | Full multi-vendor benchmark tables, `v0.6.1` verification gates, low-level backend notes, and complete CLI flag reference |
| [Bare-Metal HAL Architecture](docs/tako-architecture.md) | Direct NVIDIA RM/UVM and AMD KFD/AQL internals, ISA details, and RDNA 4 desktop safety design |
| [Apple AGX — Qwen4-35B-A3B](docs/APPLE_AGX_QWEN4.md) | M1 Ultra `drm_asahi` GPU + Dual-ANE architecture, optimization progression, and `nanovk` comparison |
| [Apple AGX — Mistral 5 Nano](docs/APPLE_AGX_MISTRAL5.md) | Bare-metal Apple Silicon Mistral 5 Nano 95B-A7B design and long-context benchmarks |
| [Apple Dual-ANE Hybrid Prefill](docs/APPLE_ANE_HYBRID_PREFILL.md) | Weightless Dual-ANE execution, SRAM constraints, and zero-mismatch GPU fault recovery |
| [Contributor Guide](AGENTS.md) | Build commands, static-binary checks, and hardware safety rules |
| [License](LICENSE) | MIT License |
