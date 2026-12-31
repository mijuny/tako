# tako

**Run large AI models on your own Linux computer with one small program: no extra software to install, and your conversations stay on your machine.**

---

## Why `tako` Exists

Running an AI model on your own computer, instead of using an online service, keeps your conversations on your machine. But it usually means first installing gigabytes of supporting software (graphics-card toolkits, Python packages, packaging tools) that sits between your message and the graphics card (GPU) doing the work. Each extra layer can slow things down, can break when your system updates, and adds millions of lines of third-party code you have to trust.

`tako` (*takoa*, Finnish for *to forge*) takes the opposite approach: **remove every middleman and let one program talk to the hardware directly.**

![Why tako Exists: Traditional AI Stack vs tako](docs/images/why_tako_stack.svg)

Why that matters to you:

- **Private:** Everything runs on your own computer and works fully offline, and `tako` collects no usage data. If several people share it over a local network, each can have their own access key, and `tako` wipes conversation data from graphics and system memory when it switches between users and when it shuts down.
- **Little to break:** There are no add-on libraries or toolkit versions to keep in sync. On NVIDIA cards, `tako` works with the driver versions it has been checked against (595, 615 and 620). With any other version it stops with a clear message instead of guessing.
- **Fast:** With fewer layers in the way, `tako` ran **10–49% faster** in most of our measurements than an engine built on Vulkan (a common graphics layer) on the same hardware. It also remembers the conversation so far, so a follow-up starts in a fraction of a second instead of re-reading tens of thousands of words.
- **Small enough to check:** The entire program across all four hardware vendors is **76,595 lines of pure Zig** with zero third-party packages, so its security can be checked by reading it.
- **Safe on the computer you work on:** It is designed not to freeze your screen or leave memory behind: it runs at low priority on Apple Silicon and Intel Xe3 compute queues, keeps display memory free on AMD desktops and at least 6 GiB of RAM unpinned on Intel laptops, and checks on every exit that all memory was released.

## What `tako` Does

`tako` runs two openly available AI models, **Qwen4-35B-A3B** and **Mistral 5 Nano 95B-A7B**. Both run on **NVIDIA graphics cards**, **Apple Silicon (under Asahi Linux)**, and **Intel Core Ultra (Panther Lake Arc Xe3 + NPU 5)**; Qwen4 also runs on **AMD RDNA 4**. Any chat app or coding assistant that works with the OpenAI or Ollama interfaces can connect to it.

It is a single file of about `30–37 MB`. Apart from the normal Linux kernel drivers for your hardware there is nothing to install alongside it: **no Python, no Docker, no CUDA toolkit, no ROCm, no OpenVINO, no Level Zero, no Vulkan, and not even the system C library (`libc`)**. Download or build that one file, point it at a model folder, and start.

How it manages that: everything `tako` needs — including every small GPU and NPU program — is prepared in advance, checked offline, and packed right inside the file, so nothing has to be compiled when it starts, and `tako` talks to Linux's own hardware drivers directly. On an **Apple M1 Ultra** it runs the GPU alongside both built-in **Neural Engines (ANE)**; on an **Intel Panther Lake** laptop it coordinates the **Arc Xe3 GPU**, the built-in **Intel NPU 5**, and the **Hybrid CPU** cores at the same time.

---

## How `tako` Is Built (Shared Core vs. Hardware-Specific Modules)

`tako` has a shared core, a few parts shared only by the hardware that needs them, and one separate module per hardware vendor. An improvement to the server, caching, or security therefore works everywhere, while a change for one vendor cannot break another: an automated test stops vendor modules from using each other's code.

![How tako is built: a question passes through the shared core, the parts shared by some hardware, and one of four hardware modules](docs/images/tako_architecture_map.svg)

### What Is Shared Everywhere
- **Built-in Web Server (`src/server.zig`, `src/server/`):** Speaks both the OpenAI and Ollama APIs over IPv4 and IPv6, enforces API keys, isolates users, cancels abandoned requests immediately, and scrubs memory on shutdown.
- **Smart Conversation Memory (`src/server/cache.zig`, `src/models/kv_archive.zig`):** Automatically saves shared system instructions and previous turns across sessions, so coding agents do not have to re-read their whole prompt on every turn. It also stops the model's step-by-step "thinking" from running on forever, so there is always room left for the actual answer.
- **Text, Weights & CPU Helper Pool (`src/tokenizer.zig`, `src/sampler.zig`, `src/pack/`, `src/kernels/cpu/`):** Turns text into the small pieces a model works with (tokens) and back, formats chats and tool calls, loads model files (optionally from a faster pre-packed copy), and runs a pool of CPU worker threads that lets a model too big for the graphics card's memory spill over into system RAM. The workers use no CPU while idle.

### What Is Model-Specific
- **Qwen4-35B-A3B (`src/models/qwen4_*`):** Runs on **NVIDIA, AMD, Apple Silicon, and Intel Arc Xe3 + NPU 5**. It writes more than one token per step by drafting ahead (both from recent text and from a tiny built-in predictor) and checking the draft.
- **Mistral 5 Nano 95B-A7B (`src/models/mistral5_*`):** Runs on **NVIDIA**, **Apple Silicon** (up to **128K tokens of context**), and **Intel Arc Xe3** (fitting the full 95B model into just **8.5 GiB** of unified memory on a 32 GB laptop by streaming cold experts from NVMe). On long texts it focuses on the most relevant earlier parts, and it uses the same draft-ahead generation.

### What Is Hardware-Specific
- **NVIDIA RTX (`src/hal/nv/`, `src/kernels/nv/`, `src/models/nv/`):** Talks straight to the Linux NVIDIA driver using GPU programs built in advance and shipped inside `tako`, replays pre-recorded command sequences for speed, and has an optional CPU+GPU hybrid mode so Qwen4 fits even within 8 GB of video memory.
- **AMD RDNA 4 (`src/hal/amd/`, `src/kernels/amd/`, `src/models/amd/`):** Talks straight to the Linux AMD compute driver (KFD) using RDNA 4 GPU programs shipped inside `tako`, starts each step's whole command sequence with a single signal to the card, and always keeps 2 GiB of video memory free for your desktop.
- **Apple Silicon (`src/hal/apple/`, `src/kernels/apple/`, `src/models/agx/`):** Talks straight to the Asahi Linux GPU driver **and** both Apple Neural Engines at the same time, using 83 GPU programs shipped inside `tako` and paged conversation memory. If a Neural Engine returns a faulty result, `tako` automatically redoes that work on the GPU.
- **Intel Arc Xe3 + NPU 5 (`src/hal/intel/`, `src/kernels/intel/`, `src/models/intel/`):** Talks straight to the Linux `xe` graphics driver **and** the Linux `intel_vpu` NPU 5 driver at the same time, using 67 GPU programs and 7 NPU programs shipped inside `tako`. It pairs the GPU with NPU 5 for faster prompt reading, runs overflow experts on fast CPU cores while streaming SSD weights on background efficiency cores, and enforces strict desktop memory and low-priority queue guardrails.

> Looking for exact driver calls, memory layouts, and hardware details? See the [Technical Reference](docs/TECHNICAL_REFERENCE.md), [Low-Level HAL Architecture](docs/tako-architecture.md), and [Intel Panther Lake Tri-Engine](docs/INTEL_PTL_TRI_ENGINE.md).

---

## How a Request Works (Step-by-Step)

When your app or coding agent sends a message to `tako`, everything happens inside that single local process — from checking your API key and reusing cached conversation memory to running straight on the hardware and cleaning up afterward:

![How a Request Flows Through tako](docs/images/tako_request_flow.svg)

---

## Performance at a Glance

All results below were measured end to end on real hardware, using the same model files for every comparison and checking that the answers came out exactly right. A token is a word or part of a word; tokens per second is how fast the model reads or writes, and "context" is how much text is already in the conversation. For complete numbers, latency breakdowns, and hardware configurations, see the [Full Benchmark Tables](docs/TECHNICAL_REFERENCE.md#1-detailed-performance-tables).

### Qwen4-35B-A3B Across NVIDIA, Apple Silicon, AMD & Intel Xe3 + NPU 5

![Qwen4-35B-A3B Multi-Vendor Performance](docs/images/qwen4_throughput.svg)

- **NVIDIA RTX 5090 (32 GB):** Reads prompts at up to **8,622 tokens/s** and writes replies at **405–425 tokens/s**, which is **10–36% faster** than a Vulkan-based engine on the same card. It still writes **233 tokens/s** when the conversation is already about 64,000 tokens long.
- **Apple M1 Ultra (64 GB, Asahi Linux):** Reads prompts at **1,121 tokens/s** using both Neural Engines alongside the GPU, and writes at **89–112 tokens/s** (`72–86 tokens/s` at 21K–56K context).
- **AMD RX 9060 XT (16 GB desktop):** Reads prompts at **448–560 tokens/s** and writes at **57 tokens/s** while the same card also drives the desktop display.
- **Intel Core Ultra X7 358H (Arc B390 Xe3 + NPU 5, 32 GB laptop desktop):** Reads prompts at **270–464 tokens/s** using NPU 5 alongside the Xe3 GPU (`+36%` faster than GPU alone) and writes ordinary text at about **15–18 tokens/s** and code edits at **20–26 tokens/s**, where drafting ahead guesses right most often (fast multi-core CPU math handles the experts the GPU has no room for) while keeping the desktop smooth and leaving at least `6 GiB` of RAM free.
- **Hybrid mode for small video memory:** Splits a large model automatically between GPU memory and fast CPU worker threads. With an RTX 5090 limited to 5.7 GiB of video memory, Qwen4 still writes at **88 tokens/s**.

### Head-to-Head on Apple M1 Ultra: `tako` vs. Vulkan (`nanovk`)

![Apple M1 Ultra Qwen4-35B-A3B: tako vs nanovk](docs/images/m1_ultra_vs_nanovk.svg)

- **22–49% faster long-document reading:** A 56,000-token document takes **`87.0 s`** instead of `129.4 s` the first time, and **`5.7 s`** instead of `136 s` when repeated (**23.9× faster**), thanks to built-in multi-session caching.
- **17–23% faster long-context writing** (`71.7–85.8 tokens/s` vs `58.4–73.4 tokens/s`).
- **8.5× faster fresh coding-agent startup** (`0.36 s` vs `3.13 s`) with **zero** external Vulkan or Neural Engine runtime files.

### Bare-Metal Intel NPU 5 + Arc Xe3 Co-Processing (Panther Lake)

Just as `tako` pairs Apple Silicon's GPU with both Apple Neural Engines, on **Intel Core Ultra Series 3 (Panther Lake)** it drives the built-in **Intel NPU 5** directly alongside the **Arc B390 Xe3 GPU** and **Hybrid CPU** — with no OpenVINO, no Level Zero, and no CPU data copies:

- **What NPU 5 is used for:** Runs every layer's full 3-step Shared Expert (`W_gate` + `W_up` + hardware activation + `W_down`, all 40 Qwen4 layers) on `256`- and `512`-token prompt chunks **at the exact same time** the Xe3 GPU runs the routed experts.
- **How it works bare-metal:** Ships 7 pre-compiled relocatable NPU programs inside the binary, submits them straight to Linux's `intel_vpu` driver (`/dev/accel/accel*`), and shares activation memory directly between the GPU and NPU with zero CPU copies — checking firmware versions on startup and automatically falling back to the GPU if the NPU ever saturates or is unavailable.
- **What it achieves:** **8.83–9.64 TFLOPS** raw NPU throughput (`0.365 ms` per 512-token fused Shared Expert), **+31.6% to +36.1% faster end-to-end prompt reading** (**`463.9 tokens/s`** vs `340.8 tokens/s` on GPU alone at equal hot layers), **3.0× shorter peak GPU bursts** (`49.7 ms` vs `149.2 ms` so the laptop desktop stays responsive), and **303.8 tokens/s** sustained prompt reading across an 11-request `10.5K`-token session with zero errors and zero memory leaks. Enabled automatically with `--backend xe` (disable with `--no-npu-prefill`).

### Mistral 5 Nano 95B-A7B (NVIDIA RTX 5090, Apple M1 Ultra & Intel Arc Xe3)

![Mistral 5 Nano 95B-A7B Performance](docs/images/mistral5_throughput.svg)

- **NVIDIA RTX 5090 (32 GB, CPU+GPU hybrid mode):** Reads prompts at **629 tokens/s** and writes at **147–162 tokens/s** during live coding-agent use.
- **Apple M1 Ultra (64 GB, 100% in unified memory):** Reads prompts at **721–754 tokens/s** with both Neural Engines helping (**+42–45%** over GPU alone), and writes at **81 tokens/s** on average over **1,082 back-to-back real coding-agent requests** (`38.4M` tokens, up to **84K context**, zero errors).
- **Intel Core Ultra X7 358H (Arc B390 Xe3, 32 GB laptop desktop):** Runs the full **95B-A7B** model in just **8.5 GiB** of unified memory (leaving `14.9 GiB` of RAM free for the desktop) by streaming overflow experts directly from SSD on efficiency cores (auto-discovering `experts_m5.tako` with fingerprint verification) at **2.6–3.1 tokens/s** with multi-turn prefix caching and zero kernel warnings.

---

## What It Takes — And What It Does *Not* Take

Here is the entire lean bare-metal footprint behind one standalone static Linux binary (`30 MB` on `x86_64` / `37 MB` on `aarch64`, zero dynamic libraries):

| Layer | Pure Zig Lines (`src/**/*.zig` + `build.zig`) | Embedded Hardware Programs | Talks Directly To |
|---|---:|---|---|
| **Shared Core** (`src/server/`, `src/kernels/{cpu,glsl}/`, `src/models/paged_kv/`, `src/pack/`, `src/tensor_io.zig`, tokenizer, sampler, shared model/HAL helpers) | `19,680` | — (topology-aware CPU worker pool + shared GLSL/SPIR-V shaders) | Linux kernel syscalls (`epoll`, `futex`, `mmap`, `O_DIRECT`) |
| **NVIDIA RTX** | `17,557` | Embedded `sm_86`/`sm_120` GPU programs | `/dev/nvidiactl`, `/dev/nvidia*`, `/dev/nvidia-uvm` |
| **AMD RDNA 4** | `8,222` | Embedded `gfx1200` GPU programs | `/dev/kfd` + `/dev/dri/renderD*` |
| **Apple Silicon (GPU + Dual-ANE)** | `16,778` | `441 KB` GPU programs (83) + Dual-ANE templates | `drm_asahi` + `/dev/ane*` (`omarchy-ane`) |
| **Intel Panther Lake (Xe3 + NPU 5)** | `14,358` | `998 KB` GPU programs (67) + `1.9 MB` NPU 5 templates (7) | `xe` DRM (low-priority compute queue) + `/dev/accel/accel*` (`intel_vpu`) |
| **Total** | **`76,595`** | **100% embedded ahead of time** | **Linux kernel drivers only** |

**What `tako` does *not* take:**
- **No system C library (`libc` / `glibc` / `musl`)** — `readelf -d` reports `There is no dynamic section in this file.`
- **No GPU or NPU runtime stacks** — no CUDA toolkit, no ROCm/HIP/HSA, no Vulkan, no `libdrm`/Mesa runtime, no Level Zero/oneAPI, and no OpenVINO runtime.
- **No startup shader compilation** — every GPU and NPU program is compiled ahead of time, checked offline, and embedded in the binary.
- **No Python, containers, or background daemons** — just one binary and a model folder.

---

## Reliability & Verification

Every release of `tako` is checked before shipping — not just for speed, but for accuracy and system safety:

- **120 automated offline tests** pass without needing a GPU (checking hardware command formats, kernel register budgets, memory bounds, paged caching, vendor isolation, text parsing, and math accuracy).
- **No external libraries:** Every `x86_64` and `aarch64` build is checked to link to zero external libraries, not even the system C library.
- **Long-context accuracy:** In our tests the model found a secret code hidden in a long document every time, up to **56K tokens** (Qwen4) and **84K tokens** (Mistral 5). The faster draft-ahead mode also produced exactly the same text as normal one-token-at-a-time generation. When only part of the model is in GPU memory, the GPU also produces exactly the same text as with the whole model there. In hybrid CPU+GPU mode a reply can use other words, because the CPU and the GPU round numbers slightly differently.
- **Real coding-agent and hardware-safety checks:** Tested on multi-file debugging and refactoring tasks, and on clean shutdown (no leaked memory, no kernel errors) across all four hardware vendors.

Read the complete pass/fail matrix in [Verification Gates & Safety Metrics](docs/TECHNICAL_REFERENCE.md#2-quality-parity--hardware-safety-metrics).

---

## Quick Start

### 1. Get `tako`

Download a pre-built static Linux binary from [GitHub Releases](https://github.com/mijuny/tako/releases), or build from source with **Zig 0.16.0**:

```bash
# Run offline unit tests (120/120, no GPU required)
zig build test -Doptimize=ReleaseSafe

# Build a 100% static binary (choose your CPU architecture)
zig build -Doptimize=ReleaseFast -Dcpu=x86_64_v3           # x86_64 Linux
zig build -Doptimize=ReleaseFast -Dtarget=aarch64-linux-none  # ARM64 / Asahi Linux
```

### 2. Check Your Hardware & Start Serving

```bash
# Check detected hardware (choose your GPU / NPU)
./zig-out/bin/tako probe       # NVIDIA
./zig-out/bin/tako amd-probe   # AMD
./zig-out/bin/tako agx-probe   # Apple Silicon (Asahi Linux)
./zig-out/bin/tako xe-probe    # Intel Arc Xe3 (Panther Lake)
./zig-out/bin/tako npu-probe   # Intel NPU 5 (intel_vpu)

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
- **NVIDIA GPU with 8 GB of memory (Qwen4, hybrid CPU+GPU mode):** convert the model once with `tako pack <model_dir> qwen4.tako`, then serve with `--cache qwen4.tako --vram-mb 6144 --hybrid-moe`
- **AMD 16 GB desktop GPU:** add `--backend amd --vram-mb 10752` to leave video memory for your desktop
- **Intel Panther Lake laptop (Arc Xe3 + NPU 5):** add `--backend xe` (automatically enforces desktop RAM headroom, low-priority compute scheduling, NPU 5 prompt acceleration, and fingerprint-verified `experts_m5.tako` streaming for Mistral 5 Nano 95B)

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

- **[neuralsplice](https://github.com/joshuaswarren/neuralsplice)** (Apache-2.0, Joshua Warren) — Inspiration for two parts of [`src/server/speculate.zig`](src/server/speculate.zig): guessing upcoming text from text that already appeared in the conversation (`NgramLookup`, `S=4`), and deciding when such guesses are worth trying (`ReflexController`).
- **[omarchy-ane](https://github.com/joshuaswarren/omarchy-ane)** (Joshua Warren) — Linux Dual-ANE kernel driver (`ane.ko`, ABI 1.1) and Apple H13 Neural Engine hardware/template interface targeted by [`src/hal/apple/ane_device.zig`](src/hal/apple/ane_device.zig) and [`src/hal/apple/ane_templates.zig`](src/hal/apple/ane_templates.zig).
- **Asahi Linux (`drm_asahi`)**, **NVIDIA `open-gpu-kernel-modules`**, **Linux AMD KFD (`amdkfd`)**, and **Linux Intel `xe` DRM & `intel_vpu`** — The Linux kernel drivers that `tako` talks to directly, with no helper libraries in between.

---

## Documentation

| Guide | What You Will Find There |
|---|---|
| [Technical Reference & Benchmarks](docs/TECHNICAL_REFERENCE.md) | Full multi-vendor benchmark tables, verification gates, low-level backend notes, and complete CLI flag reference |
| [Bare-Metal HAL Architecture](docs/tako-architecture.md) | Direct NVIDIA RM/UVM and AMD KFD/AQL internals, ISA details, and RDNA 4 desktop safety design |
| [Apple AGX — Qwen4-35B-A3B](docs/APPLE_AGX_QWEN4.md) | M1 Ultra `drm_asahi` GPU + Dual-ANE architecture, optimization progression, and `nanovk` comparison |
| [Apple AGX — Mistral 5 Nano](docs/APPLE_AGX_MISTRAL5.md) | Bare-metal Apple Silicon Mistral 5 Nano 95B-A7B design and long-context benchmarks |
| [Apple Dual-ANE Hybrid Prefill](docs/APPLE_ANE_HYBRID_PREFILL.md) | Weightless Dual-ANE execution, SRAM constraints, and zero-mismatch GPU fault recovery |
| [Intel Panther Lake Tri-Engine (Xe3 + NPU 5 + Hybrid CPU)](docs/INTEL_PTL_TRI_ENGINE.md) | Direct `xe` DRM + `intel_vpu` NPU 5 bare-metal architecture, desktop safety guardrails, and benchmarks |
| [Contributor Guide](AGENTS.md) | Build commands, static-binary checks, and hardware safety rules |
| [License](LICENSE) | MIT License |
