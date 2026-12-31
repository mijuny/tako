# Intel Panther Lake Tri-Engine Bare-Metal Architecture (`xe` DRM + NPU 5 + Hybrid P/E/LP-E)

`tako` targets **Intel Core Ultra Series 3 (Panther Lake)** as a 100% pure-Zig, zero-libc, static-ELF bare-metal inference engine across all three on-package compute engines:

1. **Intel Arc B390 iGPU (Xe3 IP `30.00.4`, PCI `8086:b080`, 12 Xe3 cores / 96 SIMD16 EUs):**
   Direct Linux `xe` DRM ioctls (`DRM_IOCTL_XE_*`), hardware `COMPUTE_WALKER` (40 dwords) + `CFE_STATE` command encoding, and AOT-compiled `.xebin` native EU/XMX ISA blobs (`@embedFile`, zero `libvulkan`, zero `libdrm`, zero Level Zero).
2. **Intel NPU 5 (`8086:b03e`, `/dev/accel/accel*`, `intel_vpu`):**
   Direct Linux `DRM_IOCTL_IVPU_CMDQ_SUBMIT` execution of embedded relocatable `vpux_elf` MatMul templates (`.npuet` bundle, zero OpenVINO runtime, zero Level Zero, zero libc) with PRIME dma-buf zero-copy sharing from `xe` DRM and per-layer FP16 saturation fallback.
3. **Hybrid 3-Tier CPU (`4P + 8E + 4LP-E`):**
   Topology-aware `CpuTopology` (`src/kernels/cpu/futex_pool.zig`) separating P-cores + E-cores (`compute_cores` sharing L3 for AVX2/FMA MoE kernels) from L3-less LP-E cores (`lpe_cores` dedicated to background NVMe `O_DIRECT`/`pread` expert staging so active L3 working sets are never polluted).

---

## 1. Symmetric Code Layout

```text
src/
├── hal/intel/
│   ├── xe_abi.zig            # Direct Linux xe DRM + core DRM/PRIME/syncobj UAPI & PAT/IP validators
│   ├── xe_device.zig         # Safe render-node selection, VM/queue/BO/syncobj lifecycle & fail-closed quarantine
│   ├── xe_cmd.zig            # Xe3 30.xx BatchBuilder (STATE_BASE_ADDRESS, CS_CHICKEN1, COMPUTE_WALKER, PIPE_CONTROL)
│   ├── xebin.zig             # .xebin AOT EU ISA container & zero-spill offline validator
│   ├── replay.zig            # XeReplayGraph + compile-time TypedKernel(Args) & zero-padded struct packing
│   ├── npu_abi.zig           # Direct Linux intel_vpu ioctl ABI & FW API version gates
│   ├── npu_device.zig        # Verified "intel_vpu" device open, BO/CMDQ/PRIME import & submitCmdq
│   └── npu_templates.zig     # Embedded .npuet parser + pure-Zig ELF64 vpux_elf loader (100% Type-0 R_VPU_64)
├── kernels/intel/
│   ├── qwen4/                # 9 Xe3 8x16x16 XMX prefill + 6 SIMD16 decode + 1 PAT5 PRIME cast kernel
│   ├── mistral5/             # 8 native Xe3 8x16x16 FP16->FP32 XMX GEMM & MXFP4 MoE kernels
│   ├── qwen4_abi.zig         # 36 strictly typed Qwen4 Xe3 kernels + offline 0-spill/push-size ABI lock
│   ├── mistral5_abi.zig      # 31 strictly typed Mistral 5 Xe3 kernels + offline 0-spill/push-size ABI lock
│   ├── xebin/                # Embedded AOT blobs: qwen4_xe3.xebin, mistral5_xe3.xebin
│   └── npuet/                # Embedded AOT NPU 5 bundle: qwen4_npu5.npuet (7 templates: 5 MatMul + 2 fused 4-in SharedExpert)
├── models/intel/
│   ├── xe_common.zig         # Shared Xe3 PAT1 clflushRange, bump256, and monotonicNs helpers
│   ├── qwen4_layout.zig      # Qwen4 scratch/IO buffer layouts, KV/GDN descriptors & CPU cold-MoE combine
│   ├── qwen4_weights.zig     # Adaptive Full-UMA vs Desktop-Safe Hybrid UMA+NVMe Qwen4 weight store
│   ├── qwen4_graphs.zig      # Composable Qwen4 XeReplayGraph emitters (full, hybrid, NPU-split)
│   ├── qwen4_s4.zig          # S=4 Prompt-Lookup + Reflex verify, commit & rewind graphs
│   ├── qwen4_npu.zig         # NPU 5 S=256/512 zero-CPU-touch PAT5 PRIME fused Shared-Expert co-processor
│   ├── nvme_expert_tier.zig  # O_DIRECT + STATX_DIOALIGN + LP-E pool + LFU/LRU slot state machine
│   ├── m5_weights.zig        # Mistral 5 residency planner & adaptive UMA/NVMe weight store
│   ├── m5_graphs.zig         # Composable Mistral 5 XeReplayGraph emitters (S=1/S=2/S=4/S=64..512)
│   └── m5_snapshot.zig       # Mistral 5 scratch/IO layouts & AgxPrefixSnapshot capture/restore
├── models/
│   ├── qwen4_xe.zig          # Qwen4-35B-A3B Xe3 engine facade + paged KvLineage + offline Wyhash digest lock
│   └── mistral5_xe.zig       # Mistral 5 Nano 95B-A7B Xe3 engine facade + experts_m5.tako auto-discovery + digest lock
└── intel/ + intel_cli.zig    # xe-probe, npu-probe, xe-ban-test, npu-bench, xe-qwen4-gen, xe-m5-kernel-test
```

Host-only offline AOT compilers live under `tools/xe_aot_compile/` (Mesa 26.3.1 BRW static libraries) and `tools/npu_aot_compile/` (OpenVINO + `intel-npu-compiler`) and are **never linked into `tako`**.

---

## 2. Panther Lake Silicon Discoveries & Safety Invariants

1. **Xe3 EU Instruction & Command Prefetcher Over-Fetch (`+4 KiB` Tail Pad):**
   Both `code_bo` (instruction window) and `batch_bo` (command buffer) require 4 KiB of zero-padded tail space inside the BO (matching Mesa ANV's 16 KiB/4 KiB padding) so the Xe3 prefetcher never faults on the adjacent 64 KiB unmapped guard page.
2. **Xe3 Native XMX `dpas` Shape (`8 × 16 × 16`, NOT `16 × 16 × 16` or `8 × 8 × 8`):**
   Mesa 26.3.1's `brw_lower_cmat` silently compiles `coopmat<..., 16, 16, ...>` to a single `8×16` `dpas` (truncating half of the M rows, giving `cos ≈ 0.705` on live silicon!). Porting all Xe3 XMX kernels to explicit `8 × 16 × 16` (`2× 8×16` accumulators along M) immediately restores exact `cos = 1.000000` with `0 spills / 0 scratch`.
3. **Xe3 PAT 1 (`WB_COH_1WAY`) & PAT 5 (`UC_COH_1WAY`) Zero-CPU-Touch GPU↔NPU Coherency:**
   Mesa 26.3.1 / `xe_pat.c` uses PAT 1 (`L3:WB, L4:UC, COH:1WAY`) for cached WB buffers and **PAT 5 (`L3:UC, L4:UC, COH:1WAY`)** for cross-engine PRIME activation BOs (`xe_a_bo`, `xe_c_bo`, `map_host=false`) and patchable `push_bo`s. PAT 5 bypasses GT L3 completely while staying inside the CPU/NPU snooped LLC coherence domain matching `ivpu_gem_prime_import`. Xe3's `q4_bf16_f16_cast` kernel performs BF16↔FP16 conversion + saturation detection directly on GPU (~15–20 µs), eliminating 100% of CPU payload copies, CPU `clflush`, and CPU `@exp` loops.
4. **Live Desktop Safety (`AGENTS.md` Rule 4):**
   - **Strict Desktop Pinned-Memory Cap:** Auto admission leaves `>= 6 GiB` of `MemAvailable` unpinned AND caps pinned Xe BOs at `<= 62%` of `MemTotal` (`<= 19.0 GiB` on a 30.6 GiB host — keeping ~30–35/40 Qwen4 layers hot while forcing Hybrid cold-expert tiering instead of pinning 20.4+ GiB in unswappable TTM pages). NPU 5 weight/template/PRIME reservations (`256 MiB` for 40-layer fused Shared Expert) are accounted in `dyn_reserve` BEFORE weight loading. Explicit `--vram-mb`/`--uma-mb` still enforces `>= 5 GiB` unpinned headroom and `<= 65%` of `MemTotal`, plus a `>= 4 GiB` live `MemAvailable` floor before pinning any BO `>= 16 MiB`, and drops duplicate shard page cache (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED`) immediately after weight copy.
   - **Low-Priority CCS-Only Queue:** Compute queues strictly target `DRM_XE_ENGINE_CLASS_COMPUTE` (never `RENDER`), set `DRM_XE_EXEC_QUEUE_SET_PROPERTY_PRIORITY = LOW (0)`, omit `LOW_LATENCY_HINT`, and require `CS_CHICKEN1 = 0x00060002` (Thread-Group Preemption) before the first `COMPUTE_WALKER` so Wayland/Hyprland `rcs` page flips can never starve.
   - Production VM uses `flags = 0` (no `SCRATCH_PAGE`, no `LR_MODE`, no `FAULT_MODE`), failing loud via `DRM_XE_VM_GET_PROPERTY_FAULTS` + `DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN` and quarantining the device.
   - Prefill chunks split hot layers across `<= 6`-layer CCS submits (`S=128..256` GPU-only; per-layer `peak_submit_ms <= 50 ms` with NPU 5 `S=512/256`) with a `7 s` host watchdog and per-submit adaptive sizing so every CCS batch stays short and preemptible.
   - Zero-spill invariant enforced offline on all 67 embedded Xe3 production kernels (`36` Qwen4 + `31` Mistral 5): `total_scratch == 0`, `prog_spilled == 0`.
5. **Bare-Metal Intel NPU 5 (`8086:b03e`) Protocol:**
   - Verified `DRM_IOCTL_VERSION` driver name == `"intel_vpu"` before any private ioctl (private ioctl numbers collide with Apple `ane`).
   - Compiled 2-input FP16 MatMul and **4-input fused full Shared-Expert (`sh_full_{256,512}_f16_4in`: `W_gate` + `W_up` + hardware DPU PPE `Swish*Up` + `W_down`, `dpu=3, shave=0`)** `vpux_elf` blobs (`intel-npu-compiler`) are standard ELF64 `ET_REL` objects where **100% of relocations are Type `0` (`R_VPU_64`)** and intermediate `SHT_NOBITS` (`buffer.DDR.0`) scratch is allocated inside `prog_bo`.
   - Command buffer header `+0x008` requires `DRM_IVPU_PARAM_FW_API_VERSION` index `3` (`fw_api_job_cmd`, e.g. `4.17`), not index `4` (`fw_api_jsm`, `3.43`).
   - Runtime I/O retargeting patches only the 58–324 I/O fixups in ~200 ns, deduplicates shared weight-slab GEM handles, supports `S=512` (primary) + `S=256` (remainder) chunks via pre-compiled reusable `NpuChunkPlan` graphs, and explicitly waits on `cmd_bo` (`DRM_IOCTL_IVPU_BO_WAIT`).

---

## 3. Live Panther Lake Silicon Benchmark Results (Core Ultra X7 358H / Arc B390 / NPU 5)

| Benchmark / Gate | Configuration (Mode / Prompt / Cache) | Measured Live Result | Parity / Safety |
| :--- | :--- | :--- | :--- |
| **Fault / Ban Recovery (`xe-ban-test`)** | Deliberate unmapped VA `0xfdead0000` (`q4_bf16_f16_cast`) | Caught `ExecQueueBanned`, clean quarantine & recovery | `0` desktop glitches, `0` leaks |
| **Gate 2a: Qwen4 S=1 vs S=2 MTP** | Hybrid `35–38/40` hot, `max_ctx=4096`, real text | S=1 **16.68–16.83 tok/s**, S=2 MTP **17.01–22.66 tok/s** (`50–75%` accept) | **64/64 exact token parity**, `0` leaks |
| **Gate 2a: Qwen4 Real-Text NIAH (Default Hybrid)** | Hybrid `36/40` hot (auto UMA), `2,383`-tok README needle, 8-layer split | **144.8 tok/s** prefill (`peak_submit_ms = 687.8 ms`); **20.31 tok/s** MTP (`91.7%` accept) | **Exact `7391-KESTREL-42` recall**, `0` leaks |
| **Gate 2a: Qwen4 29K Context NIAH (Full-UMA)** | Full-UMA `40/40` hot (`--uma-mb`, `max_ctx=32768`, synthetic haystack, warm) | **29,065 tok prefill in `63.14 s` = 460.3 tok/s**; 18.0 tok/s MTP | **Exact `XE3-849201` recall**, `0` leaks |
| **Gate 2a: Qwen4 CPU+GPU Hybrid Decode (`dot4RowsQ4` + `S=4`)** | Desktop-safe `24–34/40` hot + 12-thread P+E exact-FP32 4-row AVX2/FMA zero-copy `mmap` (`61.7 GB/s` K=8) + `S=4` Prompt-Lookup + Reflex | Warm S=1 **19.9 tok/s**, S=4 **21.9 tok/s** (`93–98%` S=4 accept, `+58–63%`), S=2 MTP **25.6 tok/s** | **10/10 `--chunk-parity` PASS**, `0` leaks, `min_MemAvail >= 6.6 GiB` |
| **Gate 2c: `npu-bench` (Bare-Metal NPU 5 HAL)** | `mm_512x2048x{1024,4096,8192}_f16` + 4-in fused `sh_full_{256,512}_f16_4in` + `PAT 5` 200-iter zero-CPU-touch PRIME | **9.11 / 8.62 / 9.64 TFLOPS** MatMul; **`sh_full_512` 0.365 ms (8.83 TFLOPS)**, **`sh_full_256` 0.277 ms (5.81 TFLOPS)** | `cos=1.000000`, `PAT 5` 200-iter `min_cos=0.999998`, directed sat PASS, `0` leaks |
| **Gate 2c: Zero-CPU-Touch PAT 5 NPU 5 Prefill (1.5K)** | 40L fused `sh_full` (`S=512`, reused `NpuChunkPlan`) vs GPU-only (`1,583`-tok early-needle) | **335.8 tok/s (`4,713.8 ms`)** vs GPU-only **255.2 tok/s (`6,203.5 ms`)** (**+31.6% faster**, `peak_submit = 48.2 ms`) | **Exact `7391-KESTREL-42` recall PASS**, `0` sat fallbacks, `0` leaks |
| **Gate 2c: Zero-CPU-Touch PAT 5 NPU 5 Prefill (3.5K, Equal Hot Layers)** | Equal `30/40` hot (`max_ctx=8192`), `3,423`-tok early-needle (`6×512 + 1×256` = `280` NPU dispatches) | **463.9 tok/s (`7,378.7 ms`)** vs GPU-only **340.8 tok/s (`10,044.0 ms`)** (**+36.1% faster, -2.67 s**, `peak_submit = 49.7 ms`) | **Exact `7391-KESTREL-42` recall PASS**, `90.0%` MTP accept, `0` leaks |
| **Gate 2c: Live NPU 5 Multi-Turn Soak (10.5K ctx)** | 11 live requests up to `10,478` ctx, 46 `PAT 5` NPU chunks, PrefixCache + MTP + S=4 | **303.8 tok/s** prefill, **18.5–20.1 tok/s** decode | `0` sat fallbacks, `0` dmesg warnings, `0` leaks |
| **Gate 3a–3b: Mistral 5 Nano 95B-A7B Live Silicon** | NVMe-tiered `O_DIRECT` + LP-E (`experts_m5.tako` auto-discovered), `8.5 GiB` UMA, `14.9 GiB` `MemAvailable`, PrefixCache ON | **2.9–3.1 tok/s** live decode (`"42"`, GPU explanation, `"84"` with `29`-tok PrefixCache hit) | 31/31 zero-spill (`mistral5_xe3.xebin`), `0` dmesg warnings, `0` leaks |
| **Gate 4: `tako serve --backend xe` + Pi Agent Soak** | Live desktop-safe serve (`24–34/40` hot, `CCS prio=LOW`, paged `KvLineage`) + coding-agent tool-call & PrefixCache session | Turn 1: **20.6 tok/s** (`91%` MTP, `read` tool call); Turn 2 (`1,445/1,446` cached): **23.0 tok/s** (`98%` MTP) | `min_MemAvail = 6,537 MiB`, `0` dmesg warnings, `0` leaks |

> **Status of NPU 5 Qwen4 Prefill (`--npu-prefill`) & Gate 3b Mistral 5:**
> - **NPU 5 HAL (`npu-probe`, `npu-bench`, `npu_device.zig`, `npu_templates.zig`):** Production-ready bare-metal `vpux_elf` runner hitting **9.64 TFLOPS** MatMul and **8.83 TFLOPS (`0.365 ms`)** on 4-input hardware-fused Shared Expert (`sh_full_512_f16_4in`, `dpu=3, shave=0`) with `PAT 5` zero-CPU-touch PRIME dma-buf (`min_cos=0.999998` across 200 mutated iterations).
> - **Qwen4 NPU 5 Prefill (Enabled by Default in `tako serve --backend xe`, opt-out via `--no-npu-prefill`):** Zero-CPU-touch `PAT 5` PRIME co-processing of all 40 layers' fused 3-MatMul Shared Expert overlapped with Xe3 Routed MoE + pre-compiled reusable `NpuChunkPlan` (`S=512` + `S=256` remainders) delivers **+31.6% to +36.1% end-to-end prefill speedup** (**`463.9 tok/s` vs `340.8 tok/s` GPU-only** at equal `30/40` hot layers on 3,423-tok early-needle prompt), **3.0× shorter peak CCS submits** (`49.7 ms` vs `149.2 ms`), exact `7391-KESTREL-42` recall, fail-closed saturation quarantine, and automatic graceful fallback to Xe3 GPU if NPU 5 is absent or firmware-mismatched.
> - **Mistral 5 Nano 95B-A7B (`Gate 3a–3b`, Live Silicon Verified):** All 31 Xe3 SIMD32 kernels (`8x16x16` XMX `dpas`), `.tako` Layout 2 atomic streaming format (`experts_m5.tako` auto-discovered in `<model_dir>` with `TAKO_M5_FP_V1` fingerprint verification), `NvmeExpertTier`, `Mistral5Xe`, `AgxPrefixSnapshot` capture/restore, and `ServeEngine` (`.m5_xe`) are live-verified on Panther Lake at **`8.5 GiB` UMA** (`14.9 GiB` `MemAvailable` untouched), **2.7–3.1 tok/s**, multi-chunk >64-tok prefill + PrefixCache hits, and `0` dmesg warnings.

---

## 4. Static ELF & CLI Usage

Both release targets produce 100% static ELFs (`readelf -d zig-out/bin/tako` prints `There is no dynamic section in this file.`):

```bash
# Unit tests (113/113 offline tests)
zig build test -Doptimize=ReleaseSafe

# Static x86_64_v3 binary (Intel Panther Lake / NVIDIA / AMD)
zig build -Doptimize=ReleaseFast -Dcpu=x86_64_v3

# Static aarch64 binary (Apple Silicon Asahi Linux)
zig build -Doptimize=ReleaseFast -Dtarget=aarch64-linux-none

# Hardware probes, safety & benchmarks
./zig-out/bin/tako xe-probe
./zig-out/bin/tako npu-probe
./zig-out/bin/tako xe-ban-test
./zig-out/bin/tako npu-bench
./zig-out/bin/tako xe-m5-kernel-test

# Qwen4-35B-A3B CLI & OpenAI/Ollama server (bare-metal Xe3 GPU)
./zig-out/bin/tako xe-qwen4-gen /path/to/qwen4-35b-a3b-oq4e-mtp --mtp
./zig-out/bin/tako serve /path/to/qwen4-35b-a3b-oq4e-mtp --backend xe --port 8080
```
