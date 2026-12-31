# AGENTS.md — Working on `tako`

`tako` is a standalone, pure-Zig, zero-libc bare-metal Qwen4 and Mistral 5 Nano inference engine targeting NVIDIA RTX (`sm_86`, `sm_120`), AMD RDNA 4 (`gfx1200`), Apple Silicon (`G13X` / `aarch64` Asahi `drm_asahi`), and Intel Arc Xe3 (`8086:b080` Panther Lake `xe` DRM + `intel_vpu` NPU 5).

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
- Intel Xe3 `.xebin` bundles: `./scripts/build_xe_bins.sh`
- Intel NPU 5 `.npuet` templates: `./scripts/build_npu_templates.sh`

## Critical Hardware Safety Rules
1. **Desktop RDNA 4 (`gfx1200` / DCN 4.01) safety:**
   - A `CPF` page fault (`PERMISSION_FAULTS`) or illegal command-stream opcode (`gfx_v12_0_bad_op_irq`) can trigger an unrecoverable MES hang -> `MODE1` GPU reset, which wipes VRAM and can wedge DCN 4.01 DisplayPort link training until a cold reboot.
   - Always validate AQL packet headers, alignment, `kernel_object` execute permissions, `kernarg_address`, and completion signal lifetimes in offline unit tests before running on a display-driving RDNA 4 GPU.
   - Never free or unmap AQL ring, EOP, CWSR, scratch, code-object, or kernarg BOs while any dispatch is in flight or uncertain.
   - When a live production server is sharing a desktop GPU, stay strictly within free VRAM (`--vram-mb`) and always verify `active_allocs=0` and `0 MiB` VRAM leak on teardown.
2. **Multi-GPU safety:**
   - Always pass explicit `--gpu <pci_dbdf>` when testing on multi-GPU systems so production GPUs are never disturbed.
3. **CUDA exact-IEEE parity & zero-spill QMD invariant:**
   - Compile `src/kernels/nv/qwen4_kernels.cu` and `src/kernels/nv/mistral5_kernels.cu` with `--cubin -O3 -arch=sm_86` and `-arch=sm_120` WITHOUT `--use_fast_math`.
   - Every kernel dispatched through `NvComputeEngine` MUST have `0 bytes stack frame` (`local_mem_high_bytes = 0`). Kernels using >32 KiB SMEM automatically receive the 100 KiB SMEM carveout target in `src/hal/nv/qmd.zig`.
4. **Intel Xe3 (`xe` DRM) & NPU 5 (`intel_vpu`) desktop laptop safety:**
   - The Xe3 iGPU is always the live display GPU. Never hardcode `/dev/dri/renderD128` — select by PCI DBDF and verified `DRM_IOCTL_VERSION` driver name (`"xe"`). Select command encoder strictly by `ip_ver_major` from `DRM_XE_DEVICE_QUERY_GT_LIST` and refuse unknown IP versions (`30.xx` uses 40-dword `COMPUTE_WALKER` + `CFE_STATE`, never Xe3P `COMPUTE_WALKER_2`).
   - **Desktop UMA pinned-memory headroom:** Auto admission MUST leave `>= 6 GiB` of `MemAvailable` unpinned AND cap pinned Xe BOs at `<= 62%` of `MemTotal` (e.g., `<= 18.6–19.0 GiB` on a 30.6 GiB laptop; never pin 20.4+ GiB Full-UMA in TTM BOs). Explicit `--vram-mb`/`--uma-mb` MUST still leave `>= 5 GiB` of `MemAvailable` unpinned and `<= 65%` of `MemTotal`, plus a `>= 4 GiB` live `MemAvailable` floor before pinning large BOs (`>= 16 MiB`). Always drop shard page cache (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED`) after loading weights into Xe BOs, and tier cold experts out of pinned Xe BOs.
   - **Low-priority CCS-only compute queue:** Compute exec queues MUST target `DRM_XE_ENGINE_CLASS_COMPUTE` (CCS, never `RENDER`), set `DRM_XE_EXEC_QUEUE_SET_PROPERTY_PRIORITY = DRM_XE_EXEC_QUEUE_PRIORITY_LOW (0)`, NEVER set `DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT`, emit `CS_CHICKEN1` Thread-Group Preemption (`0x00060002`) before the first `COMPUTE_WALKER`, and keep prefill batches tightly layer-split (`<= 6` layers/submit) so Wayland/Hyprland `rcs` page flips can never starve or time out.
   - Do NOT enable `DRM_XE_VM_CREATE_FLAG_SCRATCH_PAGE` in production (fail loud on bad VA via `DRM_XE_VM_GET_PROPERTY_FAULTS` + `DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN`). Never use `LR_MODE` or `FAULT_MODE` in the serving path.
   - Enforce offline batch invariants before submission: `CS_CHICKEN1` preemption before first walker, bounded walker count (`<= 2048`), `MI_BATCH_BUFFER_END` inside BO bounds, all referenced VAs within live bindings, CS-stall on every CCS `PIPE_CONTROL`, mandatory end-of-batch `HDC + Untyped Dataport Flush`, `RegistersPerThread` matching `grf_used`, and bounded expected exec time (`< 1 s` target vs `5 s` kernel job timeout; `7 s` host wait watchdog).
   - Intel Xe3 zero-spill invariant: `base.total_scratch == 0`, `prog_spilled == 0` for the dispatched SIMD width, and dispatched SIMD width == expected width (`16` or `32`).
   - Verify `DRM_IOCTL_VERSION` driver name == `"intel_vpu"` before issuing ANY private ioctl on `/dev/accel/*` (ioctl numbers collide with Apple `ane`). Gate `.npuet` templates against live firmware API versions (`DRM_IVPU_PARAM_FW_API_VERSION` indices `3, 4, 7`) and fall back gracefully to GPU on major mismatch.
   - Always verify `active_allocs == 0`, `live_binds == 0`, `active_syncobjs == 0` on teardown (cross-checked against DRM fdinfo when available).

## Key Source Layout
- `src/main.zig`: CLI entrypoint (`serve`, `pack`, `probe`, `amd-probe`, `agx-probe`, `xe-probe`, `npu-probe`, `qwen4-gen`, `qwen4-mtp`, `qwen4-prefill-bench`, `mistral5-gen`, `amd-qwen4-gen`, `amd-qwen4-layer-test`, `agx-qwen4-gen`, `agx-mistral5-gen`, `xe-qwen4-gen`, `cpu-moe-bench`, kernel/HAL tests) with shared helpers in `src/cli_args.zig`, Apple AGX CLI/test modules in `src/agx/`, AMD RDNA 4 CLI/test modules in `src/amd/` (re-exported via thin `src/amd_cli.zig`), and Intel Xe3/NPU 5 CLI/test modules in `src/intel/` (re-exported via thin `src/intel_cli.zig`).
- `src/server.zig` & `src/server/`: Modular zero-libc HTTP/1.1 + SSE server (`http.zig`, `cache.zig`, `engine.zig`, `speculate.zig`, `response.zig`, `inference.zig`; OpenAI + Ollama APIs, unified backend-agnostic speculative decode loop (`S=4` N-gram Prompt-Lookup + Reflex [inspired by `joshuaswarren/neuralsplice`, see `README.md` Acknowledgements] + `S=2` MTP), lineage-aware paged KV+GDN archive with `unionBytesEx`, fast client-abort, tail-only tokenization cache, dead-zone-safe overflow protection).
- `src/hal/nv/`, `src/hal/amd/`, `src/hal/apple/`, & `src/hal/intel/`: Direct Linux RM/UVM, KFD/AQL, `drm_asahi` AGX, `omarchy-ane` Dual-ANE (`ane_device.zig`, `ane_templates.zig`, `ane_neon.zig`), and Intel `xe` DRM + `intel_vpu` NPU 5 (`xe_*.zig`, `xebin.zig`, `replay.zig`, `npu_*.zig`) bare-metal HALs.
- `src/models/`: Strictly isolated vendor model engines + mechanism-named shared modules (zero cross-vendor imports, enforced by unit test in `src/main.zig`):
  - Thin façades (`qwen4_nv.zig`, `qwen4_amd.zig`, `qwen4_agx.zig`, `qwen4_xe.zig`, `mistral5_nv.zig`, `mistral5_agx.zig`, `mistral5_xe.zig`) owning `init`, `deinitChecked`, decode/MTP loops, and offline dispatch-stream digest locks.
  - Per-vendor submodules: `src/models/nv/` (`weight_store.zig`, `expert_tier_common.zig`, `{q4,m5}_expert_tier.zig`, `qwen4_{layout,graphs,archive}.zig`, `m5_{layout,graphs,snapshot}.zig`), `src/models/amd/` (`qwen4_{weights,graphs,cache}.zig`), `src/models/agx/` (`qwen4_{weights,graphs,ane,ane_pack,ane_prefill,profile}.zig`, `m5_{weights,graphs,ane_plan,ane_prefill}.zig`), and `src/models/intel/` (`xe_common.zig`, `qwen4_{layout,weights,graphs,s4,npu}.zig`, `m5_{weights,graphs,snapshot}.zig`, `nvme_expert_tier.zig`).
  - Mechanism-named shared modules: `src/tensor_io.zig`, `src/hal/{capabilities,ioctl}.zig`, `src/kernels/abi.zig` (NV+AMD shared), `src/kernels/glsl/` (Apple+Intel shared GLSL shaders & push-constant ABIs), `src/models/{qwen4,mistral5}_common.zig`, `src/models/kv_archive.zig` (NV+AMD discrete KV archive + Qwen4 snapshot), and `src/models/paged_kv/` (Apple+Intel refcounted paged KV snapshots, UMA weight descriptors, and shared graph emitters).
- `src/kernels/cpu/`: Shared zero-libc persistent `TwoPhasePool` (`futex_pool.zig` with unified Intel P/E/LP-E, ARM64 `cpu_capacity`, `sched_getaffinity`, L3/CCX spread, and `autoUnpinnedThreads`) + bit-exact AVX2/FMA Q4 (`moe_q4_simd.zig` with `dotRowQ4`, `CHUNK=16`, zero-copy `DirectExpertJob`) & MXFP4 (`moe_mxfp4_simd.zig`) MoE kernels.
- `src/pack/tako_cache.zig`: `.tako` v1 binary weight cache (`TAKO0001`, `FastCrc32`, `TAKO_FP_V2`).
- `integrations/pi/tako-provider.ts`: Pi 1.10+ provider extension for `tako serve`.

## Adding or Removing a Model or Hardware Backend
- **Add/remove a backend for an existing model family:** Add or remove `src/models/<model>_<vendor>.zig` + `src/models/<vendor>/<model>_*.zig`, wire one union arm in `src/server/engine.zig` (`ServeEngine`) and `src/server/cache.zig` (`AnyPrefixSnapshot`), and register startup dispatch in `src/server.zig`. No edits are needed in `http.zig`, `response.zig`, `inference.zig`, or `speculate.zig`. Adding a brand-new model family also registers its chat template / stream parser in `engine.zig` & `inference.zig`.
- **Add/remove a hardware backend:** Add or remove `src/hal/<vendor>/`, `src/kernels/<vendor>/`, `src/<vendor>/` CLI module, and `src/models/<vendor>/`. Always include offline kernel-ABI & dispatch-stream digest unit tests before running on live silicon.
