# `tako` Architecture & Status for Qwen4-35B-A3B and Mistral 5 Nano 95B-A7B

> **Repository:** `tako` (evolved from the bare-metal `feat/nano` worktree)
> **v0.8.0** includes modular NVIDIA, AMD, Apple Silicon (AGX + Dual-ANE), and Intel Panther Lake (Arc Xe3 + NPU 5 + Hybrid CPU) backends, unified speculative decoding, and a lean 79.3K-line zero-libc codebase.
> **Scope** covers Qwen4-35B-A3B on NVIDIA RTX (`sm_86`, `sm_120`), AMD RDNA 4 (`gfx1200`) and Apple AGX (`G13X`), plus Mistral 5 Nano 95B-A7B on NVIDIA and Apple. Both Apple engines support optional Dual-ANE prefill.

---

## 1. Historical `nanovk` baselines and early `nano` proposals

The paths, shader counts, measurements and proposed features below describe the predecessor and the initial design. Section 9 describes the shipping implementation.

`nanovk` already uses only the thinnest compute slice of Vulkan:
- `src/backend/vk_ctx.zig` is ~1,460 lines with zero descriptor sets and zero graphics pipeline state; all kernels already operate on 64-bit `VK_KHR_buffer_device_address` (BDA) device pointers.
- Outside `vk_ctx.zig`, the model and server modules contain only one direct Vulkan type (`vk.VkCommandBuffer` in `src/models/qwen4.zig:2045`), though semantic coupling exists around mapped scratch buffers, capability checks, replay state, and `ServerState` context ownership.
- Meanwhile, the shader suite has grown to **121 GLSL sources (126 variants)** with per-architecture forks (`*_d.comp`, `*_g13d.comp`, `*_xmx.comp`, `*_xmx16.comp`), and Apple Silicon already bypasses Vulkan for Dual-ANE (`src/backend/ane_ctx.zig`).

### Separating Measured Baselines, Theoretical Roofs, and Speculative Targets

Streaming `membw 512 20` microbenchmarks (`src/backend/shaders/membw.comp`) show our BDA memory kernels can saturate DRAM bandwidth (`1,722.4 / 1,792 GB/s` = `96.1%` on RTX 5090; `316.3 / 320 GB/s` = `98.8%` on RX 9060 XT; `719.1 / 800 GB/s` = `89.9%` on M1 Ultra; `~92%` LPDDR5x on Arc B390). **That streaming benchmark does not prove full end-to-end Qwen4 decode saturates DRAM.** On RTX 5090, plain Qwen4 decode is `233.12 tok/s` (`4.29 ms/tok`), built-in MTP `gamma=1` is `361.92 tok/s` (`5.47 ms/round` at `99.2%` accept), and `S=512` prefill is `7,811 tok/s` (`65.55 ms`).

A real bare-metal engine (`nano`) opens direct control over **code generation, memory placement, asynchronous scheduling, kernel specialization, and CPU/GPU/NPU cooperation** that Vulkan/SPIR-V structurally restricts:

| Opportunity | What Vulkan/SPIR-V Restricts | What Bare-Metal (`nano`) Unlocks | Priority / Risk |
|---|---|---|---|
| **Native Tensor Core ISA & Async Copy** | `VK_KHR_cooperative_matrix` hides SM 120 warp block-scaled NVFP4/MXFP8 MMA, TMA (`cp.async.bulk.tensor`), RDNA 4 native WMMA/FP8, and fine register/shared-memory scheduling | `sm_120a` `mma.sync.aligned` (BF16/FP16 + `kind::mxf4nvf4.block_scale` / `kind::f8f6f4`), `cp.async` & TMA (with independent tensor-map generation), LLVM/AMDGCN GFX1200 WMMA | **High ROI** / Medium risk |
| **Native Replay & Zero-Syscall Submission** | `VkCommandBuffer` + driver submission layer | Hardware GPFIFO/QMD replay (NVIDIA) and AQL queues (AMD), explicit submission sequences, GPU-local vs host-visible QMD placement benchmarks | **Foundational** / Medium risk |
| **Async DMA & Hybrid Expert Co-Execution** | Single-queue `submitAndWait()` 9-slice expert copies (`qwen4.zig:1948-1970`); PCIe cold-expert stalls (~9 ms/tok at 40% miss on 8 GB cards) | Contiguous packed expert storage + dedicated async Copy Engine (`DMA_COPY` / `SDMA`) + **CPU+GPU hybrid MoE** (host SIMD computes cold experts in RAM, transferring activations + metadata instead of 1.69 MiB weights) | **Very High ROI on 8-16 GB** / Medium-high risk |
| **Unified Virtual Memory Arena** | Fixed 128 MiB weight slabs + 256 MiB elastic expert slabs | Virtual address arena with backend-native physical page granularity (`VirtualArena`), decoupling physical page size, eviction granularity, and KV block size | **High stability & capacity** / Medium-high risk |
| **Pre-Packed Weight Cache (`.nano`)** | Runtime `safetensors` loading + in-place norm folding (`qwen4.zig:1047-1054`) | Canonical `safetensors` input + optional architecture-aware `.nano` cache (contiguous experts, pre-folded norm flags, checksums, aligned regions) | **High ROI** / Low-medium risk |
| **Build-Time Zero-Dep Code Objects** | 126 GLSL shaders, runtime driver JIT, Zig/GLSL ABI drift (`v0.11.1` `ArgmaxPush`) | Build profiles `nano` (zero GPU user-space libs) and `nano-ref` (Vulkan reference), shared `src/kernels/abi.zig`, proper ELF/code-object loader | **Foundational** / Medium risk |
| **Advanced Speculation (Adaptive -> Tree-MTP)** | Linear `gamma=1` CPU-driven loop + CPU mmap PLE lookup (`qwen4.zig:4735-4741`) | GPU-side linear acceptance -> `gamma=2..3` adaptive depth -> layer-by-layer recurrent-state branching prototype (solving 60 MiB/branch GDN state cleanly) | **High potential** / Very high risk |
| **Persistent Execution** | Dispatch boundaries & scheduling overhead | Staged fusion -> persistent grouped-MoE/attention workers -> bounded persistent layer -> full persistence **only** after proving cooperative forward progress & measured gain | **Deferred** / Extreme risk |

---

## 2. Static Linux builds

`zig build` produces `tako` for the selected target. Both x86_64 and aarch64 Linux builds are static and use direct kernel interfaces. Verify each with `readelf -d zig-out/bin/tako` and expect `There is no dynamic section in this file.` Apple ANE access uses DRM accelerator ioctls.

---

## 3. Core Architecture & Hardened HAL (`src/hal/`)

### 3.1 Module Layout (No Monoliths)

```text
src/
  hal/
    device.zig          # Stable, uniquely owned Device facade (static dispatch, never copied by value)
    buffer.zig          # Allocation identity, GPU VA, memory class, host mapping, generation, retirement
    command.zig         # CommandList, typed barriers, ReplayPlan / ReplayInstance / ReplayArguments
    completion.zig      # First-class Completion { queue, value }, submit/poll/wait with bounded timeouts
    kernel.zig          # LaunchDims, KernelMeta and KernelHandle
    capabilities.zig    # Required core vs optional backend extensions (separate caps from tuning policy)

    nv/                 # Phase 1: Bare-Metal NVIDIA RTX (SM 86 + SM 120)
      abi.zig           # Linux RM/UVM ABI definitions for 595.xx, 615.xx and 620.xx
      discovery.zig     # NVIDIA device enumeration and GPU selection
      rm.zig            # RM session, class discovery, GPU identity and VRAM budget
      uvm.zig           # /dev/nvidia-uvm GPU/VASpace/channel/external-allocation registration
      memory.zig        # VaAllocator with control_low40 and bulk VA domains
      channel.zig       # GPFIFO, USERD, pushbuffer ring, monotonic sequence tracking, error notifier
      compute.zig       # NvComputeEngine kernel loading and QMD dispatch
      qmd.zig           # QMDv3 (256 B, SM 86) & QMDv5 (384 B payload / 512 B slot, SM 120) + CB0 layout
      copy.zig          # Dedicated DMA_COPY channel & hardware timeline semaphore chaining
      cubin.zig         # ELF cubin validation, entry selection, CB0 and launch metadata
      replay.zig        # Flat and chained NvReplayGraph submissions

    amd/                # KFD, DRM topology, AQL replay and HSACO loading
    apple/              # Asahi DRM, CDM/USC replay, AGX bundles, ANE and NEON

  kernels/
    abi.zig             # Logical kernel argument structs shared by host & device
    nv/                 # PTX tests, CUDA C model kernels and embedded cubins
    amd/                # Clang AMDGPU C kernels and embedded gfx1200 HSACO files
    apple/              # GLSL, G13X AGX bundles, ABI checks and H13 ANE templates
    cpu/                # Persistent workers and AVX2/FMA Q4 and MXFP4 kernels
  models/               # qwen4_{nv,amd,agx}.zig and mistral5_{nv,agx}.zig
    nv/                 # Layouts, graphs, archive and snapshots
    amd/                # Qwen4 weights, graphs and cache
    agx/                # Weights, graphs, snapshots and ANE scheduling
  pack/                 # Qwen4 .tako v1 weight cache
  server.zig            # Startup, routing and backend selection
  server/               # HTTP, engine, cache, inference, speculation and responses
  amd/                  # AMD CLI and tests, re-exported by amd_cli.zig
  agx/                  # Apple bring-up, tests and benchmarks
```

### 3.2 Mandatory HAL Contracts (Learned from Codebase Audit)

1. **Device lifetime.** NVIDIA startup calls `Device.initNvidiaInPlace` at the final address. The model borrows the device and `ServerState` holds a `ServeEngine` pointing to the model. AMD and AGX use `KfdDevice` and `AgxDevice`.

2. **Execution completion.** NVIDIA uses `Completion` with `NvChannel.poll` and `wait`, AMD uses AQL completion signals, and Apple uses DRM sync objects. Command consumption alone cannot establish that a buffer is safe to reuse. Wait for execution to finish before overwriting arguments or freeing resources.

3. **Explicit memory classes & safe host access:**
   - Distinguish `vram_local`, `host_upload_wc` (write-combined, CPU-write-only!), `host_readback_cached` (CPU-cached for fast readbacks like logits/counters/MTP state), `host_coherent`, and `imported`.
   - Never assume mapped pinned host memory supports universal CPU/GPU atomic RMW across all platforms; model CPU-GPU handoffs as explicit single-producer/single-consumer publication with visibility barriers and a completion fallback.

4. **Replay.** `src/hal/{nv,amd,apple}/replay.zig` implements `NvReplayGraph`, `AmdReplayGraph` and `AgxReplayGraph`, respectively. The model graph builders live under `src/models/{nv,amd,agx}/`.

5. **Placement and kernel selection.** Each model selects storage and kernels for its backend. NVIDIA uses the cubin registry, AMD binds kernels from HSACO, and Apple binds typed kernels from AGX bundles.

6. **Session isolation.** The server handles one client at a time. On an API-key owner change it clears the prefix cache and checks the session scrub before continuing.

7. **Backend boundary.** `ServeEngine` dispatches model operations across five engines. Each vendor HAL owns device discovery, allocation, submission and retirement.

---

## 4. Kernel Compilation & Code-Object Strategy

### 4.1 Three-Layer Kernel ABI Separation

Do **not** treat a raw `.text` byte slice as a loadable GPU kernel, and do **not** assume a Zig `extern struct` pointer automatically matches compiler-generated constant-bank parameter layouts (e.g., CUDA CB0 reserves architectural/driver header fields before user parameters, and Blackwell's layout differs from Ampere's). Separate three explicit layers:

1. **Arguments.** See `src/kernels/abi.zig` and `src/kernels/apple/{qwen4,mistral5}_abi.zig`.
2. **Code objects.** `src/hal/nv/cubin.zig`, `src/hal/amd/hsaco.zig` and `src/hal/apple/agxbin.zig` validate the embedded artifacts.
3. **Launch.** NVIDIA encodes QMDv3/v5 in `nv/qmd.zig`, AMD builds AQL packets in `amd/kfd.zig` using `amd/kfd_abi.zig`, and Apple builds CDM/USC streams in `apple/cdm.zig`.

### 4.2 Ahead-of-time kernel builds

`scripts/build_nv_cubins.sh` compiles both model suites with NVCC `--cubin -O3` for `sm_86` and `sm_120` without fast math. `scripts/build_amd_hsaco.sh` uses Clang for `gfx1200`. `scripts/build_agx_bins.sh` uses glslang and the host-only Mesa compiler tool for `g13x`. Rebuild `tako` after regenerating embedded artifacts.

---

## 5. Phase 1 Deep Dive: Full Bare-Metal NVIDIA RTX (SM 86 & SM 120)

### 5.1 Accurate Consumer Blackwell (`sm_120`) vs Ampere (`sm_86`) ISA Matrix

**Critical correction:** Consumer Blackwell (`sm_120`, GeForce RTX 5090 / GB202) **does not support `tcgen05` (UMMA) or TMEM** — those exist only on datacenter `sm_100` (B200). Consumer Blackwell (`sm_120a`) uses an extended register-backed warp MMA ISA closely aligned with Ampere/Ada, plus standard (non-multicast) TMA, with 48 warps/SM and 128 KiB shared memory/SM (vs 64 warps and 228 KiB on `sm_100`):

| Capability | RTX 3070 Ti (`sm_86`) | RTX 5090 (`sm_120` / `sm_120a`) | Datacenter B200 (`sm_100`, future) |
|---|---|---|---|
| Compute MMA ISA | `mma.sync.aligned` (FP16/BF16) | `mma.sync.aligned` (FP16/BF16 + `kind::f8f6f4` + `kind::mxf4nvf4.block_scale` e.g. `m16n8k64` UE4M3 scales) | `tcgen05.mma` (UMMA) |
| Tensor Memory (TMEM) | No | **No** (register accumulators + SMEM staging) | Yes (512 KiB/SM) |
| Async Bulk Transfer | `cp.async` | `cp.async` + TMA (`cp.async.bulk.tensor`, local/non-multicast) | TMA + Cluster Multicast |
| Candidate Compute Class | `AMPERE_COMPUTE_B` (`0xC7C0`) | `BLACKWELL_COMPUTE_B` (`0xCEC0`) | `0xCDC0` / `0xCEC0` |
| Candidate Copy Class | `AMPERE_DMA_COPY_B` (`0xC7B5`) | `BLACKWELL_DMA_COPY_B` (`0xCAB5`) | `0xCAB5` |
| QMD Format & Payload | QMD V03.00 (`256 B`, `clc7c0qmd.h`) | QMD V05.00 (**`384 B` payload** / `512 B` aligned slot, `clcec0qmd.h`) | QMD V05.00 |

**Prefill today.** Qwen4 uses BF16 `mma.sync.aligned.m16n8k16` on both targets. The tensor-map experiment was an early proposal.

### 5.2 Kernel Interfaces, Class Discovery & Bring-Up Checklist

- **Kernel device nodes (100% Option 1, zero user-space CUDA libraries):**
  - Open `/dev/nvidiactl`, `/dev/nvidia<N>`, and **`/dev/nvidia-uvm`** initially (matching `tinygrad`'s proven Linux `NV=1` path for GPU, VASpace, channel, and external allocation registration!). Pure-RM-only mapping without UVM stays an optional later experiment, never a bring-up blocker.
- **Dynamic discovery (never hardcode GPU model -> class ID):**
  - Query `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` and resolve compute, copy, GPFIFO and usermode classes independently. Select the RM ABI profile in `src/hal/nv/abi.zig` and the `sm_86` or `sm_120` cubin in `src/kernels/nv/registry.zig`.
- **Explicit RM bring-up requirements:**
  - Device-file registration against control FD; full PCI DBDF + GPU UUID + RM device instance matching.
  - `FERMI_VASPACE_A` + `FERMI_CONTEXT_SHARE_A` ownership; **separate low-VA control arena (< 40-bit VA)** because `SEND_PCAS_A` packs a 32-bit address shifted by 8 bits!
  - GPFIFO + USERD allocation & mapping, channel engine selection & binding, error notifier & fault reporting, work-submit token retrieval, zero-byte kernel stack frames (`local_mem_high_bytes = 0`), instruction & CB0 alignment/invalidation/prefetch.
  - Strict CPU memory ordering & write-combining fences before updating `USERD.GP_PUT` and writing the doorbell token; benchmark pinned-RAM QMD/CB0 storage vs GPU-local QMD storage with small host-visible dynamic control blocks.
- **Desktop & multi-GPU coexistence invariants:**
  - Kernel-scheduled RM channels only; no exclusive ownership, no PCI unbind/reset, no initializing unrelated GPUs, no automatic P2P, no global clock/power changes, bounded waits with device-lost propagation.
  - Query live free VRAM via `NV2080_CTRL_CMD_FB_GET_INFO_V2` (KB heap-free counter) and enforce desktop compositor headroom in the **budget policy** outside the allocator's usable pool. Test both dual-GPU isolation (`tako` on the device selected by `--gpu <pci_dbdf>`, unrelated workload on the other GPU) and single-GPU desktop sharing (8 GB RTX 3070 Ti + Wayland compositor + another compute app).

---

## 6. Model Execution Breakthroughs (Prioritized by Measured ROI & Risk)

### 6.1 Quantization and prefill

Qwen4 uses affine Q8 dense projections, Q4 routed experts and a Q6 LM head. Mistral 5 Nano uses MXFP4 routed experts and defaults to Block-32 FP8 for selected dense projections, retaining BF16 weights for the full LM head.

### 6.2 Async Expert Promotion & CPU+GPU Hybrid MoE (Top Priority for 8-16 GB GPUs)
- Each Qwen4 affine Q4 routed expert is `1.6875 MiB` (`src/pack/tako_cache.zig`, `EXP_TOTAL_BYTES`). On an 8 GB GPU (e.g., RTX 3070 Ti, `20.6 ms` plain decode), a 40% cold miss rate across 40 layers x 8 experts = ~128 cold selections/token = **~216 MiB/token (~9 ms of PCIe traffic at 25 GB/s)**!
- **NVIDIA Qwen4 promotion.** Once compute is idle, the tier manager uses one synchronous `DMA_COPY` transfer per contiguous expert, then publishes the new pointer.
- **Hybrid decode.** `CpuMoePool` computes cold experts in RAM while the GPU runs hot experts. Qwen4 uses `S=1` in this mode.

### 6.3 NVIDIA virtual addresses and expert storage

`VaAllocator` manages low-40-bit control addresses and bulk addresses. The tier manager packs experts into slabs and changes residency through pointer-table updates. Retire all users before recycling an allocation.

### 6.4 Qwen4 `.tako` v1 weight cache

`tako pack <model_dir> <out.tako>` builds a 4096-byte-aligned cache with a source fingerprint, norm-folding flags, dense tensors and contiguous experts. Use `--cache <out.tako>` on NVIDIA or AMD. PLE shards remain memory-mapped from the checkpoint.
- Keep cold-start claims grounded in storage physics: loading 20 GiB from a 7 GB/s NVMe has a `~3.0 s` I/O lower bound (`~0.86 s` at 25 GB/s warm cache). Always report cold storage load, warm page-cache load, GPU upload, kernel init, TTFT, and background PLE warmup separately.

### 6.5 Speculation Roadmap: Linear GPU-MTP -> Adaptive Depth -> Recurrent-Aware Tree-MTP
- Qwen4 has 30 GDN layers out of 40. A full FP32 state occupies `30 × 32 × 128 × 128 × 4 B = 60 MiB`. Eight copies would require `480 MiB` before convolution histories and KV. See `src/models/qwen4_common.zig` for the geometry and CPU PLE lookup.
- **Disciplined progression:**
  1. Preserve linear `gamma=1` parity.
  2. Move acceptance & next-token selection onto GPU (with a PLE strategy for GPU-resident steps).
  3. Optimize linear `gamma=2..3` and adaptive draft depth based on measured accept rate & verify cost.
  4. Prototype a **2-branch greedy tree** using layer-by-layer transient recurrent state + compact accepted-path reconstruction; expand only if accepted tokens/ms actually improves.

### 6.6 Persistent Execution (Explicitly Deferred)
- Launching `<= SM_count` CTAs does **not** guarantee forward progress across ordinary thread blocks under preemption or desktop contention; grid-wide software barriers require explicit cooperative-launch guarantees. Moreover, streaming gigabytes of weights evicts L2 regardless of kernel boundaries.
- **Progression:** Native replay -> adjacent elementwise fusion -> projection+epilogue fusion -> persistent workers inside single grouped-MoE/attention kernels -> bounded persistent single-layer experiment -> full-model persistence **only** if a safe cooperative progress contract and measured speedup over native replay are proven.

---

## 7. Historical NVIDIA proposal

The table below records early working names, commands and proposed gates. Current commands use `tako`. The implemented NV-8 is Qwen4 batched prefill and NV-9 is FlashAttention-2 prefill SDPA. See section 9 for shipped milestones.

| Milestone | Deliverable | Exit Gate |
|---|---|---|
| **NV-0** | Baselines & dual build profiles (`nano` vs `nano-ref`) | Reproducible Vulkan baselines (`membw`, `qwen4-gen`, `qwen4-mtp`, `qwen4-prefill-bench`); `nano` binary has zero GPU user-space ELF deps (`readelf -d`) |
| **NV-1** | RM + UVM discovery & memory (`discovery.zig`, `rm.zig`, `uvm.zig`, `memory.zig`) | Explicit `--gpu` DBDF selection, dynamic `GET_CLASSLIST`, low-VA control + bulk VA arenas, host upload/readback, clean reverse-order teardown (`nano probe`, `nano memory-test`) |
| **NV-2** | Compute & DMA channels (`channel.zig`, `copy.zig`, `completion.zig`) | Verified copy transfers, monotonic `Completion` polling/waits, GPFIFO ring wraparound stress test, zero leaks/Xids (`nano copy-test`) |
| **NV-3** | Full `cubin` loader & PTX kernel bring-up (`cubin.zig`, `qmd.zig`) | Vector add, reduction, shared-mem transpose, `membw`, BF16 RMSNorm, and **one fast affine Q8 projection** verified bit/numerically exact on both SM 86 & SM 120 (`nano launch-test`, `nano membw`, `nano kernel-test rmsnorm`, `nano kernel-test affine8`) |
| **NV-4** | HAL & replay (`device.zig`, `command.zig`, `vulkan.zig`) | Fix `ServerState` `Device` lifetime & `scrubSlot()` error handling; Vulkan wrapper 100% parity; native replay (`ReplayPlan`/`Instance`/`Args`) + typed dependency tests (`nano replay-test`) |
| **NV-5** | Qwen4 vertical slice | One GDN layer, one full-attention layer, routed MoE (incl. indirect/bounded dispatch), and Q6 LM head matching Vulkan & `tests/verify_qwen4_mlx.py` per-layer |
| **NV-6** | Full Qwen4 decode & server parity | Plain `S=1`, linear `gamma=1` MTP, prefix cache/archive, long-context split boundaries, multi-user slot lifecycle & isolation |
| **NV-7A** | RTX 5090 prefill track (parallel) | `sm_120a` BF16 `mma.sync` prefill, grouped MoE, then independent TMA descriptor validation milestone (`cp.async` fallback preserved) |
| **NV-7B** | RTX 3070 Ti 8 GB hybrid track (parallel) | Contiguous `.nano` expert cache, async `DMA_COPY` promotion, CPU+GPU hybrid MoE crossover benchmarks, live desktop VRAM pressure test |
| **NV-8** | Inkling-2-Mini | Full recurrent/sliding-window execution (`tests/verify_inkling2_mlx.py`), `reference-compatible` parity + optional `native-lowp` SM 120 FP4/MXFP8 mode |
| **NV-9** | Advanced speculation | GPU-side linear acceptance, `gamma=2..3` adaptive depth, 2-branch recurrent-state tree prototype |
| **NV-10** | Experimental persistence | Bounded persistent kernel experiments only after profiling native replay bottlenecks and proving forward-progress safety |

### Correctness & Performance Verification Policy
- Run `zig build test -Doptimize=ReleaseSafe` for offline ABI, dispatch, cache and speculation checks. Verify token parity and rollback with the relevant hardware tests.
- Compare performance on the same hardware under matched conditions. Identify any external Vulkan baseline by engine and revision.

---

## 8. AMD and Apple backends

AMD runs Qwen4 with KFD/AQL, Clang-built HSACO kernels and a ReBAR VRAM hot pool backed by GTT. Apple runs Qwen4 and Mistral 5 Nano on Asahi DRM with optional direct Dual-ANE prefill.

---

## 9. Implementation Status & Verified Live Results (`tako`)

`tako` builds as a static Linux ELF for x86_64 or aarch64. `readelf -d zig-out/bin/tako` should report `There is no dynamic section in this file.` Without an explicit selector, `--backend auto` checks NVIDIA, then AMD, then Apple AGX.

### 9.1 Completed Milestones

- **NVIDIA RTX.** Qwen4 includes hybrid MoE, batched prefill and FlashAttention-2. Mistral 5 Nano uses 38 AOT kernels per target, MXFP4 experts, optional CPU offload and `S=2` MTP (`src/models/mistral5_nv.zig`, `src/models/nv/m5_*.zig`).
  - Direct Linux RM + UVM discovery, low-VA control + bulk VA arenas, TSG/GPFIFO/USERD compute and `DMA_COPY` channels, monotonic completion tracking, and reverse-order checked teardown (`src/hal/nv/`).
  - Full ELF `cubin` loader + QMDv3 (`sm_86`) and QMDv5 (`sm_120`) encoding (with 100 KiB SMEM carveout target for >32 KiB kernels), VRAM-resident flat and chained `NvReplayGraph` compilation, and cross-queue hardware semaphore chaining.
  - Complete 41-kernel AOT `sm_86`/`sm_120` Qwen4-35B-A3B inference engine (`src/models/qwen4_nv.zig`, `src/kernels/nv/qwen4_kernels.cu`): Q8_0 and BF16 KV cache, 1-submit fused speculative MTP (`S=2` verify+draft1, O(1) fast accept, single-submit GPU rollback with device-side seed guard), BF16 Tensor-Core exact integer-code MMA `S=512` batched prefill with cached VRAM graphs and `in_proj_z || gdn_delta` overlap, **FlashAttention-2 BF16 Tensor-Core prefill SDPA (`NV-9`: `qwen4_attn_prefill_q8` & `qwen4_attn_prefill_bf16`, `Br=64` [8 tokens x 8 GQA heads], `Bc=32`, 48 KiB static SMEM, zero stack spills on both `sm_86` and `sm_120`, convex-corrected Q8 scale folding, 4-way KV split for `S=512` when `pos0 + S - 1 >= 2048`, with up to 16 splits for smaller batches)**, GPU candidate compaction (`cand_compact`), monotonic `kv_gen`-validated `PrefixSnapshot` + **multi-slot compact VRAM-first KV+GDN archive (`src/models/kv_archive.zig`)**, and zero-retention session memory scrub.
  - **8 GB Hybrid MoE (`NV-7B` + `NV-7B.1`, `src/models/nv_expert_tier.zig`, `src/kernels/cpu/moe_q4_simd.zig`):** Tiered VRAM + UVM pinned RAM expert pointer tables (`qwen4_moe_gate_up_tier` + `qwen4_moe_down_fused_tier`), live hardware `DMA_COPY` hot-expert promotion (`Cold -> Loading -> Resident -> Retiring -> Cold`) with zero graph recompilation and periodic hit decay, and zero-libc persistent AVX2/FMA `CpuMoePool` (with spin-then-futex oversubscription safety and FMA feature gating) executing RAM-resident cold experts concurrently with GPU VRAM-resident hot experts.
- **Pre-Packed Weight Cache (`PACK-1`, `src/pack/tako_cache.zig`)**
  - Zero-libc `.tako` v1 binary weight cache (`TAKO0001`, 4096 B aligned, `TAKO_FP_V2` content-sampled SHA-256 checkpoint fingerprint, header CRC32 + directory SHA-256 + slice-by-8 IEEE `FastCrc32` payload verification, atomic exclusive PID-unique sibling publish + parent-dir `fsync`, explicit `TENSOR_FLAG_FOLDED_ONE` guard preventing double norm-folding, contiguous `1,769,472 B` = `1.6875 MiB` per-expert blocks), `tako pack` CLI, classic full-VRAM `--cache` de-interleaving (`loadClassicExpertsFromTakoCache`), and tiered `--cache` support in both `Qwen4Nv` and `Qwen4Amd`.
- **Phase 2: AMD RDNA 4 Bare-Metal (`AMD-1` through `AMD-6`, `v0.2.0`)**
  - Direct Linux `/dev/kfd` + DRM render node discovery, KFD VM allocation (`allocVram` ReBAR, `allocHostCoherent`, and `allocHostCached` GPU-cached GTT for immutable weights & kernargs), HSA 1.2 user-mode AQL queue with hardware completion signals, GFX12-hardened CWSR (`COHERENT | UNCACHED`) and `EXECUTABLE` queue descriptor/signal buffers, a hard `2048 MiB` desktop VRAM safety reserve above live compositor usage, and GPU fault event detection (`src/hal/amd/`).
  - Full `.hsaco` ELF code-object loader + **32-kernel** bare-metal `gfx1200` Qwen4 pack (`src/kernels/amd/qwen4_gfx1200.c`, all `private_segment_fixed_size: 0` = zero stack spills):
    - RDNA 4 `v_wmma_f32_16x16x16_bf16` Tensor-Core dense projections (`amd_qmm_affine8_wmma`, `amd_sh_gate_up_wmma`, `amd_moe_router_wmma`, `amd_hc_fuse` `mode=2` WMMA HC up-mix).
    - **Grouped WMMA MoE prefill (`TILE_T=32`, `MAX_BATCH=512`):** `amd_moe_group` (building sorted tiles + per-expert prefill hit histogram), `amd_moe_gate_up_wmma_tier` & `amd_moe_down_wmma_tier` (128-byte coalesced wave-private LDS `[4][16][32]` Q4 weight panels eliminating uncoalesced GTT PCIe stride amplification with zero intra-K workgroup barriers), and `amd_moe_combine_s`.
    - **`S=2` weight-sharing MTP verify kernels:** `amd_qmm_affine8_s2`, `amd_qmm_affine6_s2`, `amd_sh_gate_up_s2`, and `amd_hc_fuse` `mode=3` cutting dense + LM-head weight traffic in half during speculative verification.
  - `AmdReplayGraph` (1-doorbell static AQL packet replay with ring-wrap `INVALID` header reset, cached dynamic-position `mtp_draft_init_graphs[6]` and `mtp_redraft_graphs[6]` eliminating transient decode/sampling scratch BO alloc/free) and `Qwen4Amd` (`src/models/qwen4_amd.zig`):
    - **`AmdHotPool` balanced ReBAR VRAM hot-slot pool:** Fixed preallocated ReBAR VRAM slots partitioned evenly across all 40 layers + MTP (~93-106 slots/layer under `--vram-mb 10752`), backed by immutable GTT slabs (zero BO alloc/free/unmap after init), with ReBAR VRAM expert pointer tables (GPU L2-cached at 274 GB/s), prefill-histogram seeded promotion (`hist >= 2`, up to 2400 experts), and hysteresis LFU decode promotion (`score >= 4`, `margin >= 4`, `MAX_PROMOS_PER_STEP = 2`, periodic `>>= 1` decay every 64 steps).
    - `MAX_BATCH=512` interruptible server prefill chunking, 1-submit fused speculative MTP, Host-RAM multi-slot compact KV+GDN archive, `amd_cand_compact` + burst-copy fallback sampling, and zero-retention session scrub.
- **Unified Bare-Metal HTTP/SSE Server (`src/server.zig`, `src/server/`) + Pi Integration (`integrations/pi/tako-provider.ts`)**
  - Zero-libc HTTP/1.1 + SSE + chunked transfer server exposing OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/completions`) and Ollama (`/api/tags`, `/api/ps`, `/api/chat`, `/api/generate`, `/api/show`, `/api/version`) endpoints, streaming tool-call and reasoning parser, API-key auth with per-owner prefix isolation, lineage-aware multi-slot KV+GDN archive (`--kv-archive-slots`, safe when compaction shares `X-Tako-Session`, cost-weighted LRU), fast client-abort detection preserving warm prompt snapshots, tail-only prefix tokenization cache, dead-zone-safe `context_length_exceeded` overflow responses, centralized pre-stream fault policy, and unified `ServeEngine` in `src/server/engine.zig`. `--backend` accepts `auto`, `nv`, `amd` and `agx`. Qwen4 on NVIDIA and AMD supports `--cache` and `--kv-archive-slots`. Apple supports `--uma-mb` and `--ane-prefill`. All five engines support `S=2` MTP, with NVIDIA Qwen4 hybrid decode using `S=1`. Only Mistral on AGX can switch to `S=4` Prompt-Lookup via Reflex.
  - Pi 1.10+ provider extension (`integrations/pi/tako-provider.ts`) supporting `~/.pi/agent/tako.json` multi-endpoint routing, live `/health` `max_ctx` discovery and in-session sync, `X-Tako-Session` pinning, footer tok/s + cache % status bar, and `/tako` command.

### 9.2 Verified Hardware Benchmarks (Live Runs)

| GPU / CPU Target | Benchmark / Workload | Bare-Metal `tako` | Notes |
|---|---|---|---|
| **RTX 5090 (`sm_120`)** | `membw` streaming bandwidth | `1,662 GB/s` | Direct RM/UVM + QMDv5 |
| **RTX 5090 (`sm_120`)** | Qwen4-35B-A3B `S=1` plain decode | `316 tok/s` | vs `233.12 tok/s` Vulkan (+35.6%) |
| **RTX 5090 (`sm_120`)** | Qwen4-35B-A3B `S=2` fused MTP (`gamma=1`) | `405 - 425 tok/s` | `128/128` exact parity vs plain, vs `361.92 tok/s` Vulkan |
| **RTX 5090 (`sm_120`)** | Qwen4-35B-A3B `S=512` plain / MTP prefill | `8,622.3` / `8,504.5 tok/s` | FlashAttention-2 + Tensor-Core MMA, `0 MiB` leak |
| **RTX 5090 (`sm_120`)** | Qwen4-35B-A3B **45,056-tok** cold prefill (`Q8_0`, plain / MTP) | **`5,752.7` / `5,717.1 tok/s` (`7.83 s`)** | 4-way split FlashAttention-2 (**2.75x** vs scalar `21.84 s`), `0 MiB` leak |
| **RTX 5090 (`sm_120`)** | Live 24,079-tok resume after 2 divergent same-session requests | **`arch=vram 15.8 ms`** (`105.3 ms` prefill) | `296.6 tok/s` decode, needle retrieval 100% exact |
| **RTX 5090 (`sm_120`)** | Live 128K server (`--max-ctx 131072`, `archive=4`) | `3.13 s` load, `9,684 MiB` free VRAM | `232.7 tok/s` at 64.6K ctx, `425.4 tok/s` short ctx |
| **RTX 5090 (`sm_120`) + i9-14900K** | Full 40L Qwen4 (`20.05 GiB`) in **5.7 GiB VRAM** (`--vram-mb 6144`): Direct UVM PCIe | `30.53 tok/s` (`32.75 ms/tok`) | 1,883 VRAM hot + 8,357 RAM experts, `0 MiB` leak |
| **RTX 5090 (`sm_120`) + i9-14900K** | Full 40L Qwen4 in **5.7 GiB VRAM**: Live `DMA_COPY` promotion | `37.18 tok/s` (`26.90 ms/tok`, `1.22x`) | 368 live promotions, VRAM hits `17.2% -> 28.1%`, `48/48` bit-exact |
| **RTX 5090 (`sm_120`) + i9-14900K** | Full 40L Qwen4 in **5.7 GiB VRAM**: **CPU+GPU Hybrid MoE** (`--hybrid-moe --cache`) | **`88.24 tok/s`** (`11.33 ms/tok`, **`2.89x`**) | `87.9 tok/s` live HTTP `/v1/chat/completions`, `48/48` `.tako` parity, `0 MiB` leak |
| **Core i9-14900K / i7-12700K / Threadripper PRO** | `tako cpu-moe-bench` (108 MiB cold DRAM pool, AVX2/FMA SIMD) | `67.8` / `46.8` / `46.0 GB/s` (`209` / `307` / `313 us` at `K=8`) | `1.88x - 2.82x` faster than PCIe Gen4, `max_diff=0.000977` |
| **NVMe + `.tako` pack (`PACK-1`)** | `tako pack` full 40L Qwen4 + MTP (2,174 dense + 10,496 experts) | `20.05 GiB` in `10.41 s` (`1.92 GiB/s`) | Verified header CRC32, dir SHA-256, `TAKO_FP_V2` fingerprint, `FastCrc32` payloads |
| **RTX 3070 Ti (`sm_86`)** | `probe`, `launch-test`, `kernel-test`, `replay-test` | `544.4 GB/s` `affine8`, `541.3 GB/s` `membw` | QMDv3 verified live, `0 MiB` leak |
| **RX 9060 XT (`gfx1200`)** | `amd-kernel-test` (all 32 kernels + RDNA4 WMMA `S=64`) | `0` stack spills, `0.00195` diff | `active_allocs=0`, `0 MiB` leak, `0` kernel faults |
| **RX 9060 XT (`gfx1200`)** | `amd-qwen4-layer-test` (WMMA `S=64`/`S=17` + 1-submit fused MTP + ring wrap 13,794 pkts) | `8,368.6 tok/s` 1L `S=64` (`0.0000` diff), `32/32` MTP parity | `active_allocs=0`, `0 MiB` leak, `0` kernel faults |
| **RX 9060 XT (`gfx1200`)** | Full 40L Qwen4 (`--vram-mb 10752`) 800-tok cold prefill + 128 gen (`--no-mtp` / `--mtp`) | **`441.3` / `447.7 tok/s`** prefill (`1.79 s`), **`50.17` / `57.42 tok/s`** decode | **6.89x** MTP prefill (`12.32 s -> 1.79 s`), **2.80x** MTP decode (`20.52 -> 57.42 tok/s`), 69-75% VRAM hits, `16.2 ms` decode promo across 127 tok, 100% exact parity |
| **RX 9060 XT (`gfx1200`)** | Full 40L Qwen4 (`--vram-mb 10752`) **7,775-tok** cold prefill (`--max-ctx 16384 --mtp`) | **`559.5 tok/s` (`13.90 s`)**, `28.47 tok/s` decode | **~8.6x** vs `v0.1.1`, `TILE_T=32` coalesced LDS WMMA MoE, `0` kernel faults |
| **RX 9060 XT (`gfx1200`)** | Live 64K desktop server (`--vram-mb 10752`, `archive=4`) | **`4.55 s`** cold 1,420-tok prefill (**5.56x** vs `25.3 s`), **`39.6 tok/s`** warm decode | `436.5 ms` warm delta prefill, hard `2 GiB` desktop cushion, `0` kernel faults |
| **RX 9060 XT + RTX 5090** | Unified `tako serve --backend auto` (NVIDIA + AMD, MTP=true, Hybrid MoE) | Live HTTP/SSE green on both | Prefix cache, temp/top_k sampling, clean `SIGTERM` interruption & zero-retention scrub |

### 9.3 Desktop RDNA 4 (`gfx1200` / DCN 4.01) Hardware Safety Note
On display-driving RDNA 4 desktop GPUs, a `CPF` page fault (`PERMISSION_FAULTS`) or illegal command-stream opcode (`gfx_v12_0_bad_op_irq`) can cause an unrecoverable MES hang and trigger a `MODE1` GPU reset, which wipes VRAM and can wedge DCN 4.01 HPO DisplayPort link training until a cold reboot. All low-level KFD/AQL packet, permission, and BO lifetime changes must pass offline unit tests before execution on a display-driving `gfx1200` GPU, and any `dmesg` `gfxhub`/`CPF`/`bad_op` warning is a hard stop.

### 9.4 Apple implementation and remaining NVIDIA work

Apple AGX and Dual-ANE prefill ship for [Qwen4](APPLE_AGX_QWEN4.md) and [Mistral 5 Nano](APPLE_ANE_HYBRID_PREFILL.md). Remaining NVIDIA Qwen4 hybrid experiments include mirroring expert pointers in VRAM, fusing operations across layer boundaries and validating the full model on an 8 GB RTX 3070 Ti.
