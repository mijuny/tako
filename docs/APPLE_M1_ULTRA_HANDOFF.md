# Handoff: Bare-Metal `tako` Backend for Apple M1 Ultra (AGX G13D + Dual-ANE)

**Target:** Pure-Zig, 100% static `aarch64-linux-none` ELF (`readelf -d`: `There is no dynamic section in this file.`; zero `libc`, zero `libvulkan`/`libvulkan_asahi`, zero `libane.so`) targeting Apple M1 Ultra (`T6002`, Asahi Linux `7.x`) for **Qwen4-35B-A3B** and **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`)**.

**Historical handoff.** The original Apple branch has merged. For current work start from `main`. Apple code lives in `src/hal/apple/`, `src/kernels/apple/`, `src/agx/`, `src/agx_cli.zig`, `src/models/{qwen4,mistral5}_agx.zig` and `src/models/agx/`. Server integration spans `src/server.zig`, `src/server/engine.zig` and `src/server/cache.zig`.
- **Public repo hygiene (`AGENTS.md`):** Never place internal hostnames, private LAN IPs, or secrets into tracked files, comments, or commit messages.

---

## 1. Verified Hardware & Driver Baseline (Apple M1 Ultra / Asahi Linux)

| Subsystem | Verified Hardware Fact | Design Implication |
|---|---|---|
| **AGX GPU (`/dev/dri/renderD128`)** | `G13D` rev `0x20` (`C0`), `T6002`, 2 dies, 8 clusters, `core_masks=['0xed'×8]` = **48 active cores**, `1.296 GHz` (`15.93 TFLOP/s` FP32 FMA peak), `features=0x1` (`SOFT_FAULTS`), VA `0x4000..0x7fffff8000` (512 GiB), `max_cmds=64`, `ts_hz=1 GHz` | Compile for **`g13x`** (`needs_g13x_coherency=true`). Logical `16³` cooperative matrix lowers to eight `8³` hardware ops (FP16 in -> FP32 acc; BF16 widens to FP32). Unlimited dispatches per `drm_asahi_cmd_compute`. |
| **Unified Memory** | `62 GiB` UMA (`709–719 GB/s` measured streaming read, `800 GB/s` nominal; two 48 MiB die caches) | 16 KiB OS/UAT page size (`capabilities.zig` + `madvise`). Do **not** assume undocumented SLC residency. |
| **Dual-ANE (`/dev/accel/accel*`)** | Stock `ane 1.0.0` binds Die 0 only; Die-1 DT node `/soc@2200000000/ane@284000000` requires patched DKMS + DT alias `/aliases/pmp` for Level-5 DVFS / `agx_vote` (+32.5% GPU perf) and ABI 1.1 for PRIME/fenced submit | Both Apple engines support opt-in prefill via `--ane-prefill`. Decode stays on AGX. |

---

## 2. Two Target Models on 62 GiB UMA — Memory & Roofline Comparison

Both models share server infrastructure. NVIDIA and AGX reuse the following Mistral 5 Nano components.
  - Tekken v15 tokenizer (`src/tokenizer.zig`, vocab `262,144`, right-to-left 3-digit grouping, special-ID validation)
  - Mistral 5 chat template & streaming parser (`src/mistral_chat_template.zig`: `[THINK]`, `[TOOL_CALLS]`, `[CALL_ID]`, `[ARGS]`, object/string arguments)
  - On-load Block-32 OCP FP8 E4M3FN + UE8M0 quantizer (`src/weights.zig`: `quantizeBf16ToFp8Block32`)
  - Exact reference architecture, layer pattern (`72` sublayers / `44` blocks: `32` GDP + `8` Sparse MQA + `4` Dense FFN + `28` MoE), MXFP4 E2M1 + UE8M0 offsets (`3.1875 MiB/expert`), and layer parsing in `src/models/nv/m5_layout.zig`, with graph builders in `src/models/{nv,agx}/m5_graphs.zig`
  - Shared HTTP/SSE server in `src/server/` with a 10-slot `PrefixCache` in `cache.zig` (four system/LCP, four prompt-end and two turn-end slots). The default 2,048 MiB budget is configurable via `--prefix-cache-mb`.

### Historical pre-port memory estimates and throughput targets

These estimates predate the current Apple engines. AGX uses self-contained snapshots. Mistral has 14,336 main experts and 14,848 with MTP. See [Qwen4](APPLE_AGX_QWEN4.md) and [Mistral](APPLE_AGX_MISTRAL5.md) for measured configurations. Stop any other full-model server before testing.

| Model (32K–128K ctx) | Weights | KV / Recurrent State | Total Footprint | Notes |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B** (128K `Q8_0` KV) | `20.03 GiB` (+`0–11.9 GiB` mmap PLE) | `1.75 GiB` (+optional archive) | **`~31.6–43.5 GiB`** | Fits comfortably with Dual-ANE (`+4.22 GiB` FP16 banks, `≤4 GiB/die` DART IOVA) |
| **Mistral 5 Nano** (32K BF16 MQA KV, **FP8-E4M3 dense + MXFP4 experts**) | `44.63 GiB` MXFP4 + `6.30 GiB` dense (`4.80 GiB` if head/emb quantized) | `0.50 GiB` (`30 MiB` GDP + `320 MiB` MQA KV/idx + scratch) | **`~50.0–51.4 GiB`** | **100% resident in 719 GB/s UMA!** Run **GPU-only** first (no Dual-ANE weight duplicates) with strict `--uma-mb` guard leaving `~10–12 GiB` for Linux + Hyprland |

### Calibrated Roofline Targets (`719 GB/s` UMA)

- **Qwen4-35B-A3B (`2.89 GiB/tok`):**
  - `S=1` GPU-only decode: **`95–125 tok/s`** (attacking `L ≈ 5.0 ms` launch/barrier overhead & fusing 81 HC blocks)
  - `S=2` MTP (`gamma=1`): **`120–150 tok/s`**
  - `S=512` GPU-only prefill: **`900–950+ tok/s`**; Dual-ANE prefill: **`1,180–1,320 tok/s`**
- **Mistral 5 Nano (`~4.9–5.6 GiB/tok`, `0.87 GiB` active MXFP4 + `3.18 GiB` FP8 dense + `0.77–1.50 GiB` LM head):**
  - `S=1` GPU-only decode: **`~70–90 tok/s`** (much lower launch latency `L` than Qwen4: only 44 blocks, zero PLE layers, zero CPU/PCIe spill!)
  - `S=512` GPU-only prefill: **`~600–900 tok/s`** (zero PCIe bottleneck because all `14,336` MXFP4 experts sit in UMA!)
  - **Note on implementation simplicity:** Mistral 5 Nano is significantly simpler to bring up on AGX than Qwen4 (no PLE n-gram shards, no 81 HC blocks, no MTP needed initially, only 8 MQA layers, and MXFP4 E2M1 + UE8M0 decodes via a tiny 16-entry LUT + exponent shift).

> **Dual-ANE scope.** `--ane-prefill` enables eligible full chunks of `S=512` for Qwen4 and `S=1024` for Mistral 5 Nano. AGX handles decode and verification, including Mistral’s optional `S=4` Prompt-Lookup.

---

## 3. Core Bare-Metal Architecture Contracts

### A. Direct Asahi AGX DRM HAL (`src/hal/apple/`)
1. **`asahi_abi.zig`**: Exact Linux ioctl structs matching `/usr/include/drm/asahi_drm.h` + DRM GEM/PRIME/SYNCOBJ ioctls (`drm_asahi_get_params` 24 B, `params_global` 592 B, `vm_bind` 24 B, `queue_create` 24 B, `submit` 40 B, `cmd_header` 8 B + `cmd_compute` 64 B, `sync` 16 B), verified via layout unit tests on AArch64.
2. **`agx_device.zig`**:
   - Explicit render-node matching via `GET_PARAMS` (verify `G13D` / `T6002`; never hard-code ordinals).
   - 16 KiB UAT page alignment.
   - Disjoint 4 GiB-aligned 4 GiB USC VA window (`usc_exec_base`) separate from `vm_kernel_min_size`.
   - Use **`DRM_ASAHI_PRIORITY_LOW`** for desktop Hyprland safety.
   - Wire `drm_asahi_timestamps` (`1 GHz`) from day one for direct GPU bubble measurement.
3. **`cdm.zig` & `replay.zig` (`AgxReplayGraph`)**:
   - Encodes G13X `CDM_LAUNCH_WORD_0/1` (direct thread-count global dims, 64 B aligned 26-bit-shifted USC pipeline ptr), complete USC sequence (`USC_UNIFORM` in 16-bit slots `≤64` halfwords/record, **`rodata` promoted-constant uniform record**, `USC_SHADER`, `USC_REGISTERS`, `USC_SHARED`/no-shared, `PRESHADER` or `NO_PRESHADER`), conservative golden `agx_cdm_barrier` bytes from Mesa/Borealis, and `CDM_STREAM_TERMINATE`.
   - **No in-place USC patching:** Read dynamic `pos` / `tok_id` from a coherent UMA control struct (avoids USC cache-invalidation hazards).
   - Each `AgxReplayGraph` submits one compute command containing the recorded dispatches. Hybrid prefill uses multiple graphs to synchronize GPU and ANE phases.

### B. Pinned AOT AGX Shader Pipeline (`scripts/build_agx_bins.sh`)
- `scripts/build_agx_bins.sh` builds the host-only `tools/agx_aot_compile` tool with Mesa libraries, compiles GLSL to SPIR-V, then emits G13X bundles. The tool sets `needs_g13x_coherency`, `hoist_load_addrs` and `smart_waits` directly.
- **`.agxbin` (`AGX0`) hard build-time assertions:** `scratch_size == 0`, `preamble_scratch_size == 0`, `spills == 0`, `texture_count == 0`, `sampler_count == 0`, `uses_txf == false` (proving `helper` program can stay zeroed).

### C. Direct Dual-ANE HAL (`src/hal/apple/ane_device.zig`, `ane_templates.zig`, `ane_neon.zig`)
- **Never** pre-submit a dependent GPU phase `J` waiting on an unsignaled userspace `DRM_SYNCOBJ` (Asahi resolves fences at submit time).
- The caller submits to die 0 and a persistent worker submits to die 1. The model overlaps independent AGX work, waits for completion and submits dependent GPU phases.
- **PRIME DMA-BUF zero-copy** (ANE `DRM_IOCTL_ANE_BO_INIT` -> `PRIME_HANDLE_TO_FD` -> Asahi `PRIME_FD_TO_HANDLE` -> `ASAHI_VM_BIND`) requires passing a 100,000-iteration no-CPU-touch `AGX -> ANE -> AGX` coherency stress test on both dies before enabling; fall back to CPU-staged pooled BOs otherwise.

---

## 4. Desktop Safety Invariants (Display GPU!)

Because AGX drives the desktop compositor and the `asahi` kernel driver does not validate CDM streams:
1. **Offline validators mandatory BEFORE first hardware submit:**
   - CDM block/alignment/terminate validator
   - USC code-bounds / `rodata` / preshader / zero-spill validator
   - Static grid-bounds check (`SOFT_FAULTS` hides shader OOB silently!)
   - 16 KiB VA disjointness + guard-gap test
2. **Runtime guardrails:**
   - Explicit `--uma-mb` admission cap (check `MemAvailable` minus desktop cushion; stop any existing full-model server before full-model tests)
   - `DRM_ASAHI_PRIORITY_LOW` + finite watchdog on every syncobj wait
   - Fail test immediately on any new `asahi`/`ane`/`dart`/`pmp` `dmesg` line
   - Bring up every kernel progressively: 1 workgroup -> full grid -> chained replay
3. **Teardown & Quarantine:**
   - Clean shutdown: drain GPU/ANE -> scrub sensitive memory while mapped -> unbind VAs -> close imported handles & DMA-BUF FDs -> free BOs/syncobjs/VM -> assert `active_allocs == 0`.
   - Uncertain/timed-out completion: **quarantine** (never scrub, unbind, free, or reuse in-flight objects) and exit non-zero.

---

## 5. Historical bring-up checklist

These were development gates for the original port. For current build, test and serving commands see the [Qwen4](APPLE_AGX_QWEN4.md) and [Mistral](APPLE_AGX_MISTRAL5.md) guides.

1. **Gate 0a — Existing-Stack Profiling (Zero New Code, Production Safe):**
   - Measure `DRM_IOCTL_ASAHI_SUBMIT` calls/commands per token, empty 1,000-dispatch chain (`HK_PERF=nobarrier` vs barriers) to split `L` into hardware vs driver cost, and UMA `membw` sweep (`8..512 MiB`).
2. **Gate 0b — Offline ARM64 Portability & Validators:**
   - Guard x86 fences (`src/amd_cli.zig`, `src/models/qwen4_amd.zig`, `src/hal/amd/kfd.zig`, `src/hal/nv/replay.zig`); fix 16 KiB page size in `src/hal/capabilities.zig`; exclude x86-only SIMD/backends at comptime on ARM64.
   - Verify `zig build -Doptimize=ReleaseFast -Dtarget=aarch64-linux-none` produces a 100% static ARM64 ELF (`readelf -d`: no dynamic section) AND `zig build test -Doptimize=ReleaseSafe` stays green.
   - Ship offline `asahi_abi`, `cdm`, and `agxbin` validators verified against Mesa `agx_pack.h` golden bytes.
3. **Gate 1 — Minimal AGX Compute Bring-Up (`agx-probe`; bring-up microbenches retired after v0.7.1):**
   - Query `G13D` (`agx-probe` validates the production `.agxbin` bundles offline), and verify single-submit `AgxReplayGraph` execution with `1 GHz` GPU timestamps, `0` `dmesg` warnings, and `active_allocs == 0`.
4. **Gate 2 — GPU-Only Bare-Metal Model Bring-Up (Qwen4 and/or Mistral 5 Nano):**
   - Start with single-layer numerical parity tests against reference tensors, then full `S=1` `AgxReplayGraph` decode and `S=128..512` grouped MoE prefill, then wire into `tako serve`.
5. **Gate 3 — Dual-ANE Prefill Acceleration (Optional, After GPU-Only Cutover):**
   - The shipped path uses both accelerator devices, ABI major 1 and CPU-staged buffers. The proposed 100,000-iteration coherency test applies only to the separate PRIME zero-copy experiment.

---

## 6. Completion status on `main`

- **Both GPU engines are implemented.** See [Qwen4](APPLE_AGX_QWEN4.md) for its 44 shaders and [Mistral 5 Nano](APPLE_AGX_MISTRAL5.md) for its 40 shaders, build commands and original GPU-only benchmarks (`507–521 tok/s` prefill, `79–98 tok/s` MTP decode, `23 s` multi-file agent debugging, `20K+31K+51K` coexisting prefixes under 2 GiB).
- **Gate 3 is complete and opt-in.** Use `--ane-prefill` for [Qwen4](APPLE_AGX_QWEN4.md) or [Mistral 5 Nano](APPLE_ANE_HYBRID_PREFILL.md). The original GPU-only Mistral run sustained ~7.5 TFLOPS at `S=1024` and used `54.74 GiB` (`56,057 MiB`), with ~`7.3 GiB` nominal and ~`4.5–6 GiB` measured headroom on `62 GiB` UMA.
