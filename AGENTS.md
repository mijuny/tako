# AGENTS.md — Working on `tako`

`tako` is a standalone, pure-Zig, zero-libc bare-metal Qwen4 and Mistral 5 Nano inference engine targeting NVIDIA RTX (`sm_86`, `sm_120`), AMD RDNA 4 (`gfx1200`), and Apple Silicon (`G13X` / `aarch64` Asahi `drm_asahi`).

## Scope & Focus
- **Model focus:** Qwen4-35B-A3B and Mistral 5 Nano 95B-A7B (Inkling-2-Mini is intentionally out of scope / deferred).
- **Static binary invariant:** Both `zig build -Doptimize=ReleaseFast -Dcpu=x86_64_v3` and `zig build -Doptimize=ReleaseFast -Dtarget=aarch64-linux-none` must always produce a 100% static ELF (`readelf -d zig-out/bin/tako` prints `There is no dynamic section in this file.`). Never link `libc`, `libvulkan`, `libcuda`, or `libhsa-runtime64`.
- **Public repo hygiene:** Never put internal hostnames, private LAN IPs, or secrets into tracked files, comments, or commit messages.

## Build & Test Commands
- Unit tests (no GPU): `zig build test -Doptimize=ReleaseSafe`
- Release binary (x86_64): `zig build -Doptimize=ReleaseFast -Dcpu=x86_64_v3`
- Release binary (aarch64 / Apple AGX): `zig build -Doptimize=ReleaseFast -Dtarget=aarch64-linux-none`
- NVIDIA cubins (exact IEEE, never `--use_fast_math`): `./scripts/build_nv_cubins.sh`
- AMD gfx1200 hsaco: `./scripts/build_amd_hsaco.sh`
- Apple AGX `.agxbin` bundles: `./scripts/build_agx_bins.sh`

## Critical Hardware Safety Rules
1. **Desktop RDNA 4 (`gfx1200` / DCN 4.01) safety:**
   - A `CPF` page fault (`PERMISSION_FAULTS`) or illegal command-stream opcode (`gfx_v12_0_bad_op_irq`) can trigger an unrecoverable MES hang -> `MODE1` GPU reset, which wipes VRAM and can wedge DCN 4.01 DisplayPort link training until a cold reboot.
   - Always validate AQL packet headers, alignment, `kernel_object` execute permissions, `kernarg_address`, and completion signal lifetimes in offline unit tests before running on a display-driving RDNA 4 GPU.
   - Never free or unmap AQL ring, EOP, CWSR, scratch, code-object, or kernarg BOs while any dispatch is in flight or uncertain.
   - When a live production server is sharing a desktop GPU, stay strictly within free VRAM (`--vram-mb`) and always verify `active_allocs=0` and `0 MiB` VRAM leak on teardown.
2. **Multi-GPU safety:**
   - Always pass explicit `--gpu <pci_dbdf>` when testing on multi-GPU systems so production GPUs are never disturbed.
3. **CUDA exact-IEEE parity & zero-spill QMD invariant:**
   - Compile `src/kernels/nv/qwen4_kernels.cu` with `-cubin -arch=sm_86 -O3` and `-arch=sm_120 -O3` WITHOUT `--use_fast_math`.
   - Every kernel dispatched through `NvComputeEngine` MUST have `0 bytes stack frame` (`local_mem_high_bytes = 0`). Kernels using >32 KiB SMEM automatically receive the 100 KiB SMEM carveout target in `src/hal/nv/qmd.zig`.

## Key Source Layout
- `src/main.zig`: CLI entrypoint (`serve`, `pack`, `probe`, `amd-probe`, `qwen4-gen`, `qwen4-mtp`, `amd-qwen4-layer-test`, `cpu-moe-bench`, kernel/HAL tests).
- `src/server.zig`: Zero-libc HTTP/1.1 + SSE server (OpenAI + Ollama APIs, lineage-aware KV+GDN archive, fast client-abort, tail-only tokenization cache, dead-zone-safe overflow protection).
- `src/hal/nv/`, `src/hal/amd/`, & `src/hal/apple/`: Direct Linux RM/UVM, KFD/AQL, `drm_asahi` AGX, and `omarchy-ane` Dual-ANE (`ane_device.zig`, `ane_templates.zig`) bare-metal HALs.
- `src/models/qwen4_nv.zig`, `src/models/qwen4_amd.zig`, `src/models/qwen4_agx.zig`, `src/models/qwen4_ane_prefill.zig`, `src/models/mistral5_nv.zig`, `src/models/mistral5_agx.zig`, `src/models/m5_ane_prefill.zig`, `src/models/kv_archive.zig`, `src/models/nv_expert_tier.zig`, `src/models/m5_expert_tier.zig`: Bare-metal Qwen4 & Mistral 5 engines, Dual-ANE prefill rigs, multi-slot KV+GDN archive, and tiered VRAM+RAM expert managers.
- `src/kernels/cpu/moe_q4_simd.zig` & `src/kernels/cpu/moe_mxfp4_simd.zig`: Zero-libc persistent futex thread pool + AVX2/FMA Q4 & MXFP4 MoE kernels.
- `src/pack/tako_cache.zig`: `.tako` v1 binary weight cache (`TAKO0001`, `FastCrc32`, `TAKO_FP_V2`).
- `integrations/pi/tako-provider.ts`: Pi 1.10+ provider extension for `tako serve`.
