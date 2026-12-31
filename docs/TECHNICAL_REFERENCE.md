# Technical Reference, Benchmarks & Verification Gates

This page contains the full hardware benchmark tables, verification gates, low-level backend architecture notes, and complete CLI flag reference for `tako`. For a high-level plain-English overview, see [README.md](../README.md).

---

## 1. Measurements

**Version:** `tako` v0.8.0 (`70c6121`), static release builds, December 31, 2026. The Intel runs used commit `4b3c3b5`, whose machine code is identical to the release. The tables were not measured again for v0.8.1; the [changelog](../CHANGELOG.md#v081) compares its writing speed with v0.8.0.

**Method:**

- Each value is the median of at least three runs (`n`), followed by the slowest and fastest run. Warm-up and cache conditions differ between rows and are named in the row where they matter.
- The computers had no other heavy work running. Temperature was 0. The prompt cache was off or empty for "cold" reading.
- Speeds are the ones `tako` reports itself. On the M1 Ultra we also timed the replies from the client: reading long texts was 0.2–1% slower that way. For very short waits the difference is larger: about 0.25 seconds is added to each request.
- After the runs we checked that all GPU memory was released and that the kernel log had no GPU errors.
- The prompts were not the same on every computer. Compare rows from the same computer; between computers the numbers only show the order of magnitude.
- These are our own measurements. We know of no independent repetition.

**Terms:** *S=1* writes one token per step. *MTP* drafts one extra token with the model's own small predictor and checks it. *Lookup* drafts up to three tokens from text that already appeared. *Prefill* means reading the prompt.

| Computer | Details |
|---|---|
| NVIDIA RTX 5090 32 GB | driver `595.112.07`, Linux 6.8, Intel Core i9-14900K |
| AMD RX 9060 XT 16 GB | Linux 7.3.6, `--vram-mb 10752`, Threadripper PRO 3995WX |
| Apple M1 Ultra 64 GB | 48 GPU cores, two Neural Engines, Asahi Linux 7.3.7, `omarchy-ane` 0.5.14 |
| Intel Core Ultra X7 358H 32 GB | Arc B390 GPU, NPU 5, Linux 7.3.6, mains power, `performance` profile |

**Model files used for the tables below:** Qwen4 is [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp). The Intel laptop used revision `b2ba2a33a33b` (December 7, 2026, updated MTP weights) and the other computers revision `1818a053e7a7` (December 4). Mistral 5 Nano is the original from [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

**Which Qwen4 revision:** We recommend December 4 for now. Only the 76 tensors of the small predictor (MTP) changed on December 7. In a separate CPU test, the December 7 predictor did better on second and third drafts, but `tako` asks the predictor for one token. On the M1 Ultra we replayed the same greedy answers to 50 prompts. The first draft matched the target at 10,447 of 11,833 positions (88.3%) with December 4 and at 10,264 (86.7%) with December 7. On the RTX 5090, the December 7 median writing speed was 2.1% lower on one prose prompt, 3.8% lower after a long prompt and within 0.1% on both code prompts.

**Difference from the reference implementation:** From 2,052 tokens on, the Transformers reference code can skip blocks of earlier text in ten Qwen4 layers. `tako` reads all of them. In a CPU comparison of both settings on one sequence of 6,144 tokens, the most likely next token differed at 5.66% of the 4,042 positions checked (from position 2,100 on). We have not measured which gives better answers.

### Qwen4-35B-A3B (`oQ4e-mtp`, `Q8_0` conversation memory)

| Computer | What | Median tokens/s | Range | n |
|---|---|---:|---:|---:|
| **RTX 5090** | Writing, S=1, default prompt (CLI) | 296.2 | 296.2–296.3 | 3 |
| | Writing, MTP, default prompt (CLI) | 387.2 | 387.0–387.5 | 3 |
| | Writing, MTP, code prompt (CLI) | 413.7 | 413.5–413.8 | 3 |
| | Writing, MTP, short code prompt (server) | **433.6** | 424.8–433.6 | 3 |
| | Writing after a cold 65,199-token prompt (server) | **222.6** | 213.4–224.0 | 3 |
| | Writing with 5.7 GiB of GPU memory + CPU, S=1 (server) | **129.1** | 113.8–133.8 | 3 |
| | Same, CLI, fresh process | 97.1 | 97.1–97.4 | 3 |
| | Reading 512 tokens | **8,525.7** | 8,425.8–8,595.2 | 4 |
| | Reading 45,056 tokens | **5,766.9** | 5,754.4–5,851.2 | 3 |
| | Reading 65,199 tokens (server) | 4,824.8 | 4,790.7–4,831.6 | 3 |
| **RX 9060 XT** | Writing, S=1 (server) | 63.0 | 53.4–63.5 | 3 |
| | Writing, MTP (server) | **81.2** | 75.1–82.2 | 3 |
| | Writing, MTP, 756-token prompt (CLI, fresh process) | 73.4 | 68.9–73.4 | 3 |
| | Reading 7,754 tokens | **468.3** | 467.2–478.3 | 3 |
| **M1 Ultra** | Writing, S=1, code | 82.6 | 82.5–82.6 | 3 |
| | Writing, MTP, code, prompt already read | **108.8** | 107.1–108.9 | 3 |
| | Writing, MTP, code, new prompt | 97.5 | 96.9–97.9 | 3 |
| | Writing, MTP, ordinary text | 89.4 | 84.9–90.7 | 3 |
| | Writing after 22,420 / 35,331 / 58,359 tokens | 86.5 / 78.5 / **74.7** | 81.5–86.9 / 78.4–83.3 / 73.3–78.4 | 3 |
| | Reading 512 tokens (CLI, warm) | **1,107.8** | 1,103.8–1,109.3 | 3 |
| | Reading 512 tokens (CLI, first job after idle) | 1,065.3 | 1,059.2–1,070.0 | 3 |
| | Reading 22,420 / 35,331 / 58,359 tokens | **844.2** / 758.8 / **633.2** | 843.3–846.0 / 756.6–760.7 / 631.9–633.5 | 3 |
| **Core Ultra X7 358H** | Writing, ordinary text (server, 27 of 40 layers on the GPU) | **19.5** | 19.3–20.5 | 3 |
| | Writing, ordinary text (CLI, fresh process) | 15.3 | 11.6–17.1 | 3 |
| | Writing, code edit, MTP + lookup (server) | **23.1** | 22.9–24.9 | 3 |
| | Reading 519 tokens, with NPU / GPU only (24 / 24 layers on the GPU) | 358.4 / 247.9 | 318.0–365.9 / 232.3–254.6 | 3 |
| | Reading 1,917 tokens, with NPU / GPU only (24 / 25 layers) | 389.3 / 328.3 | 325.2–447.0 / 326.3–329.8 | 3 |
| | Reading 10,029 tokens, with NPU / GPU only (24 / 25 layers) | **495.6** / 367.4 | 419.6–518.4 / 346.5–368.4 | 3 |

### Mistral 5 Nano 95B-A7B

| Computer | What | Median tokens/s | Range | n |
|---|---|---:|---:|---:|
| **RTX 5090** + CPU | Writing, short code prompt (server) | **149.0** | 142.4–153.6 | 3 |
| | Writing after a cold 63,979-token prompt | **106.8** | 106.0–109.9 | 3 |
| | Reading 4,087 tokens | **656.5** | 561.5–740.0 | 3 |
| | Reading 63,979 tokens | **1,360.5** | 1,241.0–1,376.2 | 3 |
| **M1 Ultra** | Writing, code edit, MTP + lookup | 109.9 | 109.4–113.2 | 3 |
| | Writing, short code prompt | **100.0** | 99.4–100.9 | 3 |
| | Writing after 21,181 / 54,851 tokens | **79.9** / **78.4** | 79.5–83.5 / 78.3–81.0 | 3 |
| | Reading about 21,000 tokens, with Neural Engines / GPU only | **763.1** / 546.0 | 746.5–768.3 / 542.5–546.1 | 3 |
| | Reading about 33,000 tokens, with Neural Engines / GPU only | 756.8 / 540.0 | 754.9–757.4 / 539.9–541.3 | 3 |
| | Reading about 54,500 tokens, with Neural Engines / GPU only | **736.0** / 530.5 | 735.8–737.5 / 529.9–531.4 | 3 |
| **Core Ultra X7 358H** + SSD | Writing, short prompt | **2.7** | 2.4–2.7 | 3 |
| | Reading 999 tokens | **15.0** | 14.6–15.1 | 3 |

On the RTX 5090 both speeds depend on which parts of the model are already on the graphics card. In a series of similar coding requests the third one reached 177 tokens/s.

### Apple M1 Ultra: `tako` v0.8.0 and `nanovk`

[`nanovk`](https://github.com/mijuny/nanovk) (commit `45d8e44`) was measured on December 20, 2026 on the same computer with the same model files, over the local network. It was not measured again. `tako` was measured on December 31 on the computer itself.

This is `nanovk` v0.9.0, and its long-text values were timed by the client. For reading long texts and for new sessions, the `tako` column therefore also shows the client's timing. For writing it shows `tako`'s own figures, which are 3–6% lower than the client's, because the client's way of timing has changed since December 20. `nanovk`'s own README reports higher values with other prompts: 110–112 tokens/s for short code and 64–88 tokens/s after 17,000–41,000 tokens.

| What (Qwen4-35B-A3B) | `nanovk` | `tako` v0.8.0 | Difference |
|---|---:|---:|---:|
| Reading 512 tokens (CLI) | 1,088–1,092 | 1,107.8 warm / 1,065.3 first job after idle | −2% to +2% |
| Reading 21,435 / 22,420 tokens | 662 | 836.0 | +26% |
| Reading 33,793 / 35,331 tokens | 566 | 754.4 | +33% |
| Reading 55,794 / 58,359 tokens | 431 | 631.3 | +46% |
| Writing, short ordinary text | 87.6 | 89.4 new prompt / 97.0 prompt already read | +2% / +11% |
| Writing, short code prompt | about 95 | 97.5 new prompt / 108.8 prompt already read | +3% / +15% |
| Writing after 21,435 / 22,420 tokens | 73.4 | 86.5 | +18% |
| Writing after 33,793 / 35,331 tokens | 64.1 | 78.5 | +22% |
| Writing after 55,794 / 58,359 tokens | 58.4 | 74.7 | +28% |
| Same long text again, whole reply (400 tokens) | 136 s (its own prompt memory was not used; reason not known) | 5.2 s | not comparable |
| New coding-agent session, reading 2,130 / 2,443 tokens: second / third session | 3.13 / 3.02 s | 1.14 / 0.68 s | 2.7× / 4.4× |

Where two prompt lengths are given, the first is `nanovk`'s and the second `tako`'s.

On the RTX 5090, `tako` v0.5.0 was 10–36% faster than `nanovk` on Qwen4. That comparison has not been repeated with v0.8.0.

### v0.8.0 and v0.7.1 on the same computer

Same prompts, the two versions in turns, three runs each. The texts they produced were identical. This was a separate series of runs, so its v0.8.0 values differ by up to about 2% from the tables above.

| What | v0.7.1 | v0.8.0 |
|---|---:|---:|
| RTX 5090, Qwen4, writing S=1 | 296.0 | 296.2 |
| RTX 5090, Qwen4, writing after 65,199 tokens | 218.1 | 217.9 |
| RTX 5090, Mistral 5, writing, first request after warm-up | 150.7 | 150.8 |
| RX 9060 XT, Qwen4, reading 7,754 tokens | 477.3 | 476.6 |

Charts published with earlier versions showed higher values for some rows, for example 316 instead of 296 tokens/s for S=1 on the RTX 5090 (first published with v0.5.0) and 560 instead of 468 for reading on the RX 9060 XT (first published with v0.2.0). The table shows that v0.8.0 is as fast as v0.7.1 in these tests. We did not run older versions again, so we do not know how much of the difference comes from other prompts and another way of measuring, and how much from changes to the program before v0.7.1. One old value was labelled wrongly: 158.8 tokens/s for Mistral 5 on the RTX 5090 was a short chat on a server set up for 64K, not the speed after a 64,000-token text.

### Commands

These are the launch settings. The exact prompts and the request scripts are not published yet. Set `QWEN4` and `MISTRAL5` to the model folders, and run one server at a time.

```bash
# RTX 5090, Qwen4
tako qwen4-prefill-bench "$QWEN4" --tokens 512 --iters 5 --kv-q8 --mtp
tako qwen4-prefill-bench "$QWEN4" --tokens 45056 --iters 4 --max-ctx 65536 --kv-q8 --mtp
tako qwen4-gen "$QWEN4" --tokens 128 --kv-q8 --no-think
tako qwen4-mtp "$QWEN4" --tokens 256 --kv-q8 --no-think --prompt "<code prompt>"
tako serve "$QWEN4" --max-ctx 131072 --kv-q8 --no-prefix-cache
tako serve "$QWEN4" --max-ctx 4096 --kv-q8 --no-prefix-cache --vram-mb 6144 --hybrid-moe

# RTX 5090, Mistral 5 Nano
tako serve "$MISTRAL5" --max-ctx 65536 --no-prefix-cache

# RX 9060 XT, Qwen4
tako amd-qwen4-gen "$QWEN4" --vram-mb 10752 --max-ctx 16384 --mtp --no-think --max-tokens 64 --prompt "<prompt>"
tako serve "$QWEN4" --backend amd --vram-mb 10752 --max-ctx 65536 --no-prefix-cache   # S=1: add --no-mtp

# M1 Ultra
tako serve "$QWEN4" --backend agx --max-ctx 98304 --uma-mb 54000 --ane-prefill --prefix-cache-mb 2048   # S=1: add --no-mtp
tako agx-qwen4-gen --model "$QWEN4" --max-ctx 4096 --max-tokens 8 --mtp --parity --ane-prefill --prompt "<512 tokens>" --repeat 1
tako serve "$MISTRAL5" --backend agx --max-ctx 65536 --prefix-cache-mb 3072 --uma-mb 58500   # with Neural Engines: add --ane-prefill

# Core Ultra X7 358H
tako serve "$QWEN4" --backend xe --max-ctx 8192
# 519 tokens, with NPU / GPU only
tako serve "$QWEN4" --backend xe --max-ctx 8192 --uma-mb 15500 --no-prefix-cache --npu-prefill
tako serve "$QWEN4" --backend xe --max-ctx 8192 --uma-mb 15100 --no-prefix-cache --no-npu-prefill
# 1,917 and 10,029 tokens; GPU only: --no-npu-prefill instead of --npu-prefill
tako serve "$QWEN4" --backend xe --max-ctx 16384 --uma-mb 15500 --no-prefix-cache --npu-prefill
tako xe-qwen4-gen "$QWEN4" --chat --no-think --mtp --npu-prefill --max-ctx 8192 --max-tokens 256 --prompt "<prompt>"
tako serve "$MISTRAL5" --backend xe --max-ctx 8192 --no-prefix-cache
```

---

## 2. Quality, Parity & Hardware Safety Metrics

Every release is gated by offline unit tests, bit-exact greedy parity checks, long-context needle retrieval, real-world agent coding tasks, and strict zero-leak hardware teardown:

| Verification Gate | Verified Result | Scope & Invariant |
|---|---|---|
| **Offline Unit Test Suite** | **125/125 PASS** (`ReleaseSafe`, native + `x86_64_v3`) | `asahi_abi`, `cdm`, `agxbin`, `hsaco`, `qmd`, `xe_abi`, `xe_cmd`, `xebin`, `npu_abi`, `npu_templates`, `ane_templates` SHA-256, `packAffine8H13`, `umax.8h` bounds, `PrefixCache`, `ThinkingBudget`, `NgramLookup` & `ReflexController`, offline dispatch-stream digest checks (`Qwen4Amd`, `Qwen4Nv`, `Qwen4Xe`, `Mistral5Nv`, `Mistral5Xe`), vendor-isolation guard, Tekken/Tiktoken, AVX2/MXFP4 SIMD parity, CLI parsers |
| **Static ELF Invariant** | **`0` dynamic libraries** (`x86_64_v3` & `aarch64-linux-none`) | `readelf -d zig-out/bin/tako` prints `There is no dynamic section in this file.` |
| **Zero-Spill Kernel Invariant** | **`0` stack spills** across all NVIDIA, AMD, Apple & Intel kernels | Exact IEEE CUDA (`-O3`, no `--use_fast_math`, `local_mem_high_bytes=0`), RDNA 4 `.hsaco`, all **43** Qwen4 + **40** Mistral 5 G13X `.agxbin` shaders, and all **67** Intel Xe3 `.xebin` shaders (`36` Qwen4 + `31` Mistral 5) |
| **Greedy `S=1 == MTP` Parity (Qwen4)** | v0.8.1: **same text in every tested prompt** on all 4 vendors | Temperature 0, up to 256 tokens per prompt, prompts from about 40 to 34,000 tokens: RTX 5090 `14/14`, RTX 3070 Ti `6/6`, RX 9060 XT `14/14`, M1 Ultra `13/13`, Intel Panther Lake `14/14` (there also with lookup, and with 23 of 40 layers on the GPU in both modes). All with the December 4 model files. **v0.8.0 did not meet this:** its row here said 0 mismatches, but the tests were too few to show the fault. Verifying two or more tokens at once could sum numbers in another order than writing one at a time, and so sometimes change a word. In hybrid CPU+GPU mode texts can still differ |
| **Long-Context Needle Retrieval** | v0.8.0 on M1 Ultra: Mistral 5 `6/6` (`21K`, `55K`); Qwen4 `3/3` at `22K`, `2/3` at `35K` and `58K` (both misses reached the 400-token reply cap while still thinking) | Earlier versions, exact secret codes (`2468-SAMMAL`, `4821-KORPPI`, `9157-LAAKSO`, `8429-KUUSI`) with decoy codes present; verified at `84.1K` tokens on M1 Ultra (`742.6 tok/s` Dual-ANE cold prefill, `167 ms` `N-1` cache repeat, `77.1 tok/s` MTP decode) |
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
