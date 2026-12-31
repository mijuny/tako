# tako

**Run large AI models on your own Linux computer with one small program: no toolkits or libraries to install, and it works without an internet connection.**

*By **Mikko Nyman**, working with the AI models Gemini 4 Neon, Claude (Opus 5.6, Fable 5.2, Sonnet 5.5, Haiku 5.5) and GPT Astra (6, 6.2, 6.3). [Who did what](#authors)*

---

## Why `tako` Exists

Running an AI model on your own computer, instead of using an online service, keeps your conversations on your machine. But it usually means first installing gigabytes of supporting software (graphics-card toolkits, Python packages, packaging tools) that sits between your message and the graphics card (GPU) doing the work. Each extra layer can slow things down, can break when your system updates, and adds millions of lines of third-party code you have to trust.

`tako` (*takoa*, Finnish for *to forge*) takes the opposite approach: **remove every middleman and let one program talk to the hardware directly.**

![Why tako Exists: Traditional AI Stack vs tako](docs/images/why_tako_stack.svg)

Why that matters to you:

- **Private:** Everything runs on your own computer and works fully offline, and `tako` collects no usage data. If several people share it over a local network, give each their own access key: `tako` then clears one person's conversations from graphics and system memory before it serves the next, and again when it is shut down normally. Without keys, it treats everyone as the same user.
- **Little to break:** There are no add-on libraries or toolkit versions to keep in sync. On NVIDIA cards, `tako` works with the driver versions it has been checked against (595, 615 and 620). With any other version it stops with a clear message instead of guessing.
- **Fast:** On an Apple M1 Ultra, `tako` read long texts (22,000–58,000 tokens) **26–46% faster** than [`nanovk`](https://github.com/mijuny/nanovk), our own earlier engine built on Vulkan, a common graphics layer, and wrote replies after them **18–28% faster**. On short texts the two are close ([measurements](#tako-compared-with-nanovk)). `tako` also remembers the conversation so far, so a follow-up does not re-read tens of thousands of words.
- **Small enough to check:** Version 0.8.0, for all four hardware vendors, is **76,595 lines of Zig** (tests included), plus about 30,000 lines of source for the small programs that run on the GPUs. It uses no third-party packages, so its security can be checked by reading it.
- **Safe on the computer you work on:** It is designed not to freeze your screen or leave memory behind: it runs at low priority on Apple Silicon and Intel Xe3 compute queues, plans its memory use at startup so that about 2 GiB of video memory on AMD desktops and 6 GiB of RAM on Intel laptops is left for other programs, and checks on every normal exit that all memory was released.

## What `tako` Does

`tako` runs two open-weight AI models, **Qwen4-35B-A3B** and **Mistral 5 Nano 95B-A7B**. You download them separately, and each has its maker's own licence. Both run on **NVIDIA graphics cards**, **Apple Silicon (under Asahi Linux)**, and **Intel Core Ultra (Panther Lake Arc Xe3 + NPU 5)**; Qwen4 also runs on **AMD RDNA 4**. Any chat app or coding assistant that works with the OpenAI or Ollama interfaces can connect to it.

It is a single file of about `30–37 MB`. Apart from the Linux kernel drivers for your hardware (the Apple Neural Engine driver, [omarchy-ane](https://github.com/joshuaswarren/omarchy-ane), is a separate and optional install) there is nothing to install alongside it: **no Python, no Docker, no CUDA toolkit, no ROCm, no OpenVINO, no Level Zero, no Vulkan, and not even the system C library (`libc`)**. Download or build that one file, point it at a [compatible model folder](#model-files), and start.

How it manages that: everything `tako` needs — including every small GPU and NPU program — is prepared in advance, checked offline, and packed right inside the file, so nothing has to be compiled when it starts, and `tako` talks to Linux's own hardware drivers directly. On an **Apple M1 Ultra** both built-in **Neural Engines (ANE)** can help the GPU read prompts (`--ane-prefill`). On an **Intel Panther Lake** laptop the GPU works together with the CPU, and with Qwen4 also with the built-in **NPU 5**.

---

## How `tako` Is Built (Shared Core vs. Hardware-Specific Modules)

`tako` has a shared core, a few parts shared only by the hardware that needs them, and one separate module per hardware vendor. An improvement to the server, caching, or security therefore works everywhere, while a change for one vendor cannot break another: an automated test stops vendor modules from using each other's code.

![How tako is built: a question passes through the shared core, the parts shared by some hardware, and one of four hardware modules](docs/images/tako_architecture_map.svg)

### What Is Shared Everywhere
- **Built-in Web Server (`src/server.zig`, `src/server/`):** Speaks both the OpenAI and Ollama APIs over IPv4 and IPv6, supports API keys and keeps the conversations of different keys apart, cancels abandoned requests immediately, and scrubs memory on shutdown.
- **Smart Conversation Memory (`src/server/cache.zig`, `src/models/kv_archive.zig`):** Automatically saves shared system instructions and previous turns across sessions, so coding agents do not have to re-read their whole prompt on every turn. It also stops the model's step-by-step "thinking" from running on forever, which leaves more room for the actual answer.
- **Text, Weights & CPU Helper Pool (`src/tokenizer.zig`, `src/sampler.zig`, `src/pack/`, `src/kernels/cpu/`):** Turns text into the small pieces a model works with (tokens) and back, formats chats and tool calls, loads model files (optionally from a faster pre-packed copy), and runs a pool of CPU worker threads that lets a model too big for the graphics card's memory spill over into system RAM. The workers use no CPU while idle.

### What Is Model-Specific
- **Qwen4-35B-A3B (`src/models/qwen4_*`):** Runs on **NVIDIA, AMD, Apple Silicon, and Intel Arc Xe3 + NPU 5**. It writes more than one token per step by drafting ahead (both from recent text and from a tiny built-in predictor) and checking the draft.
- **Mistral 5 Nano 95B-A7B (`src/models/mistral5_*`):** Runs on **NVIDIA**, **Apple Silicon** (up to **128K tokens of context**), and **Intel Arc Xe3** (fitting the full 95B model into about **8.4 GiB** of memory on a 32 GB laptop by reading the rarely used parts of the model from the SSD when they are needed). On long texts it focuses on the most relevant earlier parts. It also drafts ahead, but not on a 32 GB Intel laptop, where part of the model is on the SSD and it writes one token per step.

### What Is Hardware-Specific
- **NVIDIA RTX (`src/hal/nv/`, `src/kernels/nv/`, `src/models/nv/`):** Talks straight to the Linux NVIDIA driver using GPU programs built in advance and shipped inside `tako`, replays pre-recorded command sequences for speed, and has an optional CPU+GPU hybrid mode so Qwen4 fits even within 8 GB of video memory.
- **AMD RDNA 4 (`src/hal/amd/`, `src/kernels/amd/`, `src/models/amd/`):** Talks straight to the Linux AMD compute driver (KFD) using RDNA 4 GPU programs shipped inside `tako`, starts each step's whole command sequence with a single signal to the card, and plans at startup to leave 2 GiB of video memory for your desktop.
- **Apple Silicon (`src/hal/apple/`, `src/kernels/apple/`, `src/models/agx/`):** Talks straight to the Asahi Linux GPU driver and, if you turn them on, both Apple Neural Engines, using 83 GPU programs shipped inside `tako` and paged conversation memory. If a Neural Engine returns a faulty result, `tako` automatically redoes that work on the GPU.
- **Intel Arc Xe3 + NPU 5 (`src/hal/intel/`, `src/kernels/intel/`, `src/models/intel/`):** Talks straight to the Linux `xe` graphics driver **and** the Linux `intel_vpu` NPU 5 driver at the same time, using 67 GPU programs and 7 NPU programs shipped inside `tako`. With Qwen4 the NPU speeds up prompt reading. Parts of the model that do not fit in graphics memory run on the fast CPU cores, rarely used parts are read from the SSD in the background, and `tako` limits its memory use and runs at low priority so that the desktop stays responsive.

> Looking for exact driver calls, memory layouts, and hardware details? See the [Technical Reference](docs/TECHNICAL_REFERENCE.md), [Low-Level HAL Architecture](docs/tako-architecture.md), and [Intel Panther Lake Tri-Engine](docs/INTEL_PTL_TRI_ENGINE.md).

---

## How a Request Works (Step-by-Step)

When your app or coding agent sends a message to `tako`, everything happens inside that single local process — from checking your API key and reusing cached conversation memory to running straight on the hardware and cleaning up afterward:

![How a Request Flows Through tako](docs/images/tako_request_flow.svg)

---

## Performance

**How we measured.** The numbers below are from `tako` v0.8.0 in December 2026, on real computers with no other heavy work running. In the two model charts, each bar is the middle result (median) of three or four runs. The thin lines show the slowest and fastest run; where there is no line, the two were too close together to draw. A token is a word or part of a word. "Reading" is the first pass through a text `tako` has not seen before, and "writing" is the reply. The [Technical Reference](docs/TECHNICAL_REFERENCE.md#1-measurements) has every value with its range and the commands we used. The exact test texts are not published yet.

These are our own measurements; as far as we know, nobody outside the project has repeated them yet. If your results differ, please open an issue.

### Qwen4-35B-A3B

![Qwen4 writing and reading speed on an RTX 5090, an M1 Ultra, an RX 9060 XT and an Intel laptop](docs/images/qwen4_throughput.svg)

*Speed depends on the text. Replies that repeat something already in the conversation, such as code edits, are the fastest, because `tako` can draft several tokens ahead. The texts were not the same on every computer, so use the chart to see what to expect from each one, not as an exact race between them.*

- **NVIDIA RTX 5090:** writes 434 tokens/s on a short coding question (387 on our standard test prompt) and 223 tokens/s after a 65,000-token text. When only 5.7 GiB of its memory is used and the CPU does the rest, it writes 97 tokens/s right after a start and 114–134 after a few requests.
- **Apple M1 Ultra:** writes 75–109 tokens/s and reads 633–1,108 tokens/s, with both Neural Engines helping the GPU.
- **AMD RX 9060 XT:** writes 81 tokens/s and reads 468 tokens/s, using at most 10.5 GiB of its 16 GB so that the desktop keeps working.
- **Intel laptop (Core Ultra X7 358H):** writes about 15–20 tokens/s of ordinary text and 23 tokens/s in code edits. With the NPU, reading was 19–45% faster in the middle run of three, depending on the length of the text. The results vary: with a 1,900-token text, one of the three NPU runs was no faster than the GPU alone.

### Mistral 5 Nano 95B-A7B

![Mistral 5 Nano writing and reading speed on an RTX 5090, an M1 Ultra and an Intel laptop](docs/images/mistral5_throughput.svg)

*This model needs about 55 GiB of memory, so on the RTX 5090 the CPU helps, and on the laptop parts of the model are read from the SSD all the time.*

- **NVIDIA RTX 5090:** writes 107–149 tokens/s. The first 4,000-token text varied from 562 to 740 tokens/s, because the most used parts of the model move to the graphics card while it runs.
- **Apple M1 Ultra:** writes 78–100 tokens/s. The Neural Engines make reading 39–40% faster.
- **Intel laptop:** the model runs, using 8.4 GiB of memory, but slowly: 2.7 tokens/s when writing and 15 tokens/s when reading, so a 1,000-token question takes over a minute.

### `tako` Compared with `nanovk`

![Writing and reading speed of tako v0.8.0 and nanovk on an Apple M1 Ultra](docs/images/m1_ultra_vs_nanovk.svg)

*Same computer and same model files, but not the same day or the same texts. The `nanovk` numbers are from December 20 and were not repeated. Its long texts were 4–5% shorter, which slightly favours `nanovk`, and it was reached over the local network, which slightly favours `tako`. For long texts, reading was timed by the client for both engines, so `tako`'s values are up to 1% lower here than in the Qwen4 chart above.*

- **Reading long texts** was 26–46% faster, and the difference grew with length. On a short 512-token text the two are about equal: 1,065–1,108 tokens/s for `tako` and 1,088–1,092 for `nanovk`.
- **Writing after long texts** was 18–28% faster. In short replies the two are closer: 89 against 88 tokens/s for ordinary text, and 98–109 against about 95 for code. `nanovk`'s own README reports 110–112 tokens/s for short code on this computer, measured with other prompts.
- **Asking again about the same long text** took `tako` 5.2 seconds in total (58,000 tokens), because it remembers what it has read. In our December test `nanovk` read its 56,000-token text again from the start and took 136 seconds. Both times include a 400-token reply. But `nanovk` has a memory of its own, and we have not found out why it was not used in that test, so we do not count this as a difference between the two.

We have not compared `tako` v0.8.0 with other engines, such as llama.cpp or vLLM.

### Known Limits

- **Two models only.** `tako` does not run other models, and AMD cards run only Qwen4.
- **Checked hardware only.** We tested the RTX 5090, RTX 3070 Ti, RX 9060 XT, M1 Ultra and Core Ultra X7 358H. Similar hardware may work, but we have not tried it.
- **CPU + GPU mode can choose other words.** With `--hybrid-moe` the CPU and the GPU round numbers slightly differently, so a reply can be worded differently later in the same session.
- **The first reply after a start is slower** until the model is in memory.
- **Some numbers are lower than in our earlier charts,** for example 296 instead of 316 tokens/s for plain writing on the RTX 5090, and 468 instead of 560 for reading on the RX 9060 XT. In a direct test v0.8.0 was as fast as v0.7.1. We did not test older versions again, so we do not know how much of the difference comes from the way of measuring.
- **A reply can end unfinished** if the model thinks for a long time and the reply limit is short.

---

## What It Takes — And What It Does *Not* Take

The table counts the lines of v0.8.0, tests included. They make one standalone static Linux binary (`30 MB` on `x86_64` / `37 MB` on `aarch64`, zero dynamic libraries):

| Layer | Pure Zig Lines (`src/**/*.zig` + `build.zig`) | Embedded Hardware Programs | Talks Directly To |
|---|---:|---|---|
| **Shared Core** (`src/server/`, `src/kernels/{cpu,glsl}/`, `src/models/paged_kv/`, `src/pack/`, `src/tensor_io.zig`, tokenizer, sampler, shared model/HAL helpers) | `19,680` | — (topology-aware CPU worker pool + shared GLSL/SPIR-V shaders) | Linux kernel syscalls (`epoll`, `futex`, `mmap`, `O_DIRECT`) |
| **NVIDIA RTX** | `17,557` | Embedded `sm_86`/`sm_120` GPU programs | `/dev/nvidiactl`, `/dev/nvidia*`, `/dev/nvidia-uvm` |
| **AMD RDNA 4** | `8,222` | Embedded `gfx1200` GPU programs | `/dev/kfd` + `/dev/dri/renderD*` |
| **Apple Silicon (GPU + Dual-ANE)** | `16,778` | `452 KB` GPU programs (83) + Dual-ANE templates | `drm_asahi` + `/dev/accel/accel*` (`omarchy-ane`) |
| **Intel Panther Lake (Xe3 + NPU 5)** | `14,358` | `1.0 MB` GPU programs (67) + `1.9 MB` NPU 5 templates (7) | `xe` DRM (low-priority compute queue) + `/dev/accel/accel*` (`intel_vpu`) |
| **Total** | **`76,595`** | **100% embedded ahead of time** | **Linux kernel drivers only** |

**What `tako` does *not* take:**
- **No system C library (`libc` / `glibc` / `musl`)** — `readelf -d` reports `There is no dynamic section in this file.`
- **No GPU or NPU runtime stacks** — no CUDA toolkit, no ROCm/HIP/HSA, no Vulkan, no `libdrm`/Mesa runtime, no Level Zero/oneAPI, and no OpenVINO runtime.
- **No startup shader compilation** — every GPU and NPU program is compiled ahead of time, checked offline, and embedded in the binary.
- **No Python, containers, or background daemons** — just one binary and a model folder.

---

## Reliability & Verification

Every release of `tako` is checked for speed, accuracy and system safety before it is published:

- **125 automated offline tests** pass without needing a GPU (checking hardware command formats, kernel register budgets, memory bounds, paged caching, vendor isolation, text parsing, and math accuracy).
- **No external libraries:** Every `x86_64` and `aarch64` build is checked to link to zero external libraries, not even the system C library.
- **Finding details in long texts:** We hide a secret code in a long document and ask for it. With v0.8.0 on the M1 Ultra, Mistral 5 found it in 6 of 6 runs (21,000 and 55,000 tokens). Qwen4 found it in 3 of 3 runs at 22,000 tokens and in 2 of 3 at both 35,000 and 58,000; in the two misses it was still thinking when it reached our 400-token limit for the reply.
- **Same answer in fast mode:** In our Qwen4 tests with the temperature set to 0, drafting ahead gave the same text as generating one token at a time on each tested device (with the default setting, replies vary by design). Version 0.8.1 fixes rounding differences that could change a word in v0.8.0 on all four hardware vendors ([details](docs/TECHNICAL_REFERENCE.md#2-quality-parity--hardware-safety-metrics)). When only part of the model is in GPU memory, the GPU also produces exactly the same text as with the whole model there. In hybrid CPU+GPU mode a reply can use other words, because the CPU and the GPU round numbers slightly differently.
- **Real coding-agent and hardware-safety checks:** Tested on multi-file debugging and refactoring tasks, and on clean shutdown (no leaked memory, no kernel errors) across all four hardware vendors.

Read the complete pass/fail matrix in [Verification Gates & Safety Metrics](docs/TECHNICAL_REFERENCE.md#2-quality-parity--hardware-safety-metrics).

---

## Quick Start

### 1. Get `tako`

Download a pre-built static Linux binary from [GitHub Releases](https://github.com/mijuny/tako/releases) (if you pass it on, include [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)), or build from source with **Zig 0.16.0**:

```bash
# Run offline unit tests (125/125, no GPU required)
zig build test -Doptimize=ReleaseSafe

# Build a 100% static binary (choose your CPU architecture)
zig build -Doptimize=ReleaseFast -Dcpu=x86_64_v3           # x86_64 Linux
zig build -Doptimize=ReleaseFast -Dtarget=aarch64-linux-none  # ARM64 / Asahi Linux
```

### 2. Get the Model Files

<a id="model-files"></a>`tako` reads the model from a folder of `.safetensors` files. For Qwen4, use [Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) (35 GB), a compressed copy published by the MLX community and made with [oQ](https://github.com/jundot/omlx). Its versions from December 4 and 7, 2026 both work and gave the same text in our comparisons at temperature 0. We recommend December 4 (revision `1818a053e7a7`), because it was slightly faster on some prompts ([details](docs/TECHNICAL_REFERENCE.md#1-measurements)). **The original Qwen4 download from Alibaba has a different layout and does not work as it is**, and `tako pack` does not convert it. For Mistral 5 Nano, use the [files published by Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

### 3. Check Your Hardware & Start Serving

```bash
# Check detected hardware (choose your GPU / NPU)
./zig-out/bin/tako probe       # NVIDIA
./zig-out/bin/tako amd-probe   # AMD
./zig-out/bin/tako agx-probe   # Apple Silicon (Asahi Linux)
./zig-out/bin/tako xe-probe    # Intel Arc Xe3 (Panther Lake)
./zig-out/bin/tako npu-probe   # Intel NPU 5 (intel_vpu)

# Create an API key (optional if only this computer connects; without a key,
# also leave out the --api-keys-file line and the backslash before it)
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
- **Intel Panther Lake laptop (Arc Xe3 + NPU 5):** add `--backend xe`. It leaves memory for the desktop and uses the NPU for Qwen4 by itself. For Mistral 5, first make the faster SSD copy with `tako pack <model_dir> <model_dir>/experts_m5.tako`; `tako` finds it there by itself

See [All CLI Flags & Server Options](docs/TECHNICAL_REFERENCE.md#4-cli-flags--server-reference) for the complete flag reference.

### 4. Connect Your Tools or Coding Agent (`Pi 1.10+`)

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

## Authors

**Mikko Nyman** started and leads the project, decides what goes into it, provides the hardware, and has signed every release since v0.3.0. Most of the code was written by AI models under that direction. The roles below come from session logs and commit history, which do not show who wrote each line:

| Model | What it did |
|---|---|
| **Gemini 4 Neon** (Google) | Main programmer: wrote and measured code for all four kinds of hardware |
| **Claude Opus 5.6** (Anthropic) | Coordinated v0.7 and v0.8, worked on the CPU and NVIDIA code, checked results, edited the documentation |
| **Claude Fable 5.2** (Anthropic) | Reviewed the design, the numerics and the code, and the sources listed below |
| **GPT Astra 6, 6.2 and 6.3** (OpenAI) | Reviewed memory safety, hardware safety and the sources listed below |
| **Claude Sonnet 5.5** (Anthropic) | Named as co-author of v0.4.0, v0.5.0 and v0.6.0; the records do not show which parts |
| **Claude Haiku 5.5** (Anthropic) | Small helper tasks during the reviews |

AI models make mistakes, and so do we. That is why each release has to pass the checks described under [Reliability & Verification](#reliability--verification).

---

## Acknowledgements & Prior Art

`tako` uses no outside libraries when it runs, but it is built on other people's work, and we are grateful for it. This list says what we used from each project. Exact files, copyright holders and licence texts are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

**Drivers and hardware knowledge.** `tako` talks to these drivers directly and takes its interface definitions from them.

- **[Asahi Linux](https://asahilinux.org/)** and **[Mesa](https://mesa3d.org/)** (MIT): the Apple GPU driver, and the command formats worked out by Alyssa Rosenzweig and the Asahi and Mesa contributors. Our Apple and Intel command encoders take layouts, constants and test data from Mesa, and our build tools adapt a few short passages from it.
- **[ane](https://github.com/eiln/ane)** by Eileen Yoon and its continuation **[omarchy-ane](https://github.com/joshuaswarren/omarchy-ane)** by Joshua Warren (MIT): the Linux driver for the Apple Neural Engine. Joshua Warren also showed prompt reading on the Neural Engine before we did. We helped bring up the second Neural Engine of the M1 Ultra ([#460](https://github.com/joshuaswarren/omarchy-ane/pull/460), [#668](https://github.com/joshuaswarren/omarchy-ane/pull/668)); to our knowledge, this was the first time two of them computed at the same time on Linux.
- **NVIDIA [open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)** and **[open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc)** (MIT): the driver interface and the format of GPU jobs.
- **Linux `amdkfd`** (MIT) and AMD's **[ROCr and libhsakmt](https://github.com/ROCm/rocm-systems)** (NCSA, MIT): the AMD compute interface and queue layout.
- **Linux `xe`** (MIT) and **`intel_vpu`** (GPL-2.0 with the Linux system-call exception): the Intel GPU and NPU interfaces. We checked the NPU program format against Intel's **[linux-npu-driver](https://github.com/intel/linux-npu-driver)** (MIT). **[kvark/npu](https://github.com/kvark/npu)** ran a language model on an Intel NPU directly through `intel_vpu` before we published our version.
- **[tinygrad](https://github.com/tinygrad/tinygrad)** (MIT): showed that an NVIDIA card can be driven on Linux without CUDA. We followed the same path with our own code.

**Compilers.** These made the GPU and NPU programs inside `tako`. They are needed only when those programs are rebuilt.

- Mesa's Intel compiler; for Apple, the Mesa fork **[mesa-1](https://github.com/joshuaswarren/mesa-1)** by Joshua Warren and contributors, whose additions to the Asahi compiler we use; **[glslang](https://github.com/KhronosGroup/glslang)** and **[SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools)** (Khronos), **[LLVM/Clang](https://llvm.org/)**, NVIDIA's `nvcc`, **[mil-hwx-compiler](https://github.com/joshuaswarren/mil-hwx-compiler)** by maderix and Joshua Warren (MIT), and **[OpenVINO](https://github.com/openvinotoolkit/openvino)** with Intel's **[NPU compiler](https://github.com/openvinotoolkit/npu_compiler)** (Apache-2.0).
- `tako` itself is written in **[Zig](https://ziglang.org/)** (MIT).

**Ideas and methods.** We wrote our own versions of these.

- **[neuralsplice](https://github.com/joshuaswarren/neuralsplice)** by Joshua Warren (Apache-2.0): inspiration for drafting text from what already appeared in the conversation and for deciding when a draft is worth trying ([`src/server/speculate.zig`](src/server/speculate.zig)).
- **[Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding)** (Apoorv Saxena) and **speculative decoding** ([Leviathan et al.](https://arxiv.org/abs/2211.17192), [Chen et al.](https://arxiv.org/abs/2302.01318)): writing several tokens per step without changing the result.
- **[FlashAttention-2](https://arxiv.org/abs/2307.08691)** (Tri Dao): reading long texts with less memory.
- **[Rapid-MLX](https://github.com/raullenchai/Rapid-MLX/pull/6031)** (Apache-2.0): the idea of combining several steps of Qwen4 into one GPU program.
- **[MLX](https://github.com/ml-explore/mlx)** (Apple, MIT) and **[omarchy-mlx](https://github.com/joshuaswarren/omarchy-mlx)** (Joshua Warren, MIT): the references we compared our number formats with.

**Models, formats and data.**

- **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** by the Qwen team at Alibaba Cloud (Apache-2.0), whose prompt format we follow word for word, and **[Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** by Mistral AI, trained together with NVIDIA ([Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)). Our tokenizer follows the text-splitting pattern in its `tekken.json`. The methods inside the models have their own authors, among them [Gated Delta Networks](https://arxiv.org/abs/2412.06464), [DeltaProduct](https://arxiv.org/abs/2502.10297), [Hyper-Connections](https://arxiv.org/abs/2409.19606) and [multi-token prediction](https://arxiv.org/abs/2404.19737).
- **[tiktoken](https://github.com/openai/tiktoken)** (OpenAI) and **[Tekken](https://github.com/mistralai/mistral-common)** (Mistral AI) text splitting, the **[safetensors](https://github.com/safetensors/safetensors)** file format (Hugging Face), the **[OCP Microscaling](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)** number formats, and character tables from the **[Unicode](https://www.unicode.org/ucd/)** Character Database.
- The **OpenAI** and **[Ollama](https://github.com/ollama/ollama)** interfaces, and the **[Pi](https://github.com/earendil-works/pi)** coding agent.

**Our own earlier work.** The tokenizer, chat formatting, sampler, model file reader and most of the Qwen4 GPU programs for Apple and Intel started in **[nanovk](https://github.com/mijuny/nanovk)** (MIT), by the same author. It is also the engine we compare speeds with.

Did we miss you, or describe your work wrongly? Please open an issue and we will correct it.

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
| [Third-Party Notices](THIRD_PARTY_NOTICES.md) | What comes from other projects, with their copyright and licence texts |
