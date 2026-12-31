# Changelog

## v0.8.1

This version corrects a fault in v0.8.0: at temperature 0, drafting ahead (MTP, and prompt lookup on Intel) could sometimes give another text than writing one token at a time. It affected Qwen4 on all four hardware vendors. The documentation of v0.8.0 said the texts were the same; our tests had been too few to show the fault.

### Fixed
- **Same text with and without drafting (Qwen4):** Checking two or more tokens at once could add numbers in another order than checking one, and the last digits then differed. The order is now the same. Where the way of splitting the conversation memory changes (for example after 255 tokens), `tako` writes one token without drafting. In all our test prompts the texts are now identical ([results](docs/TECHNICAL_REFERENCE.md#2-quality-parity--hardware-safety-metrics)).
- **Thinking limit:** With drafting on, the model could think a little longer than `thinking_budget` allowed. In one test Mistral 5 stopped at 79 tokens instead of 73. It now stops at the same token as without drafting. This concerns Qwen4 and Mistral 5.
- **Intel:** One GPU work buffer was too small for prompt pieces of 8 to 15 tokens, so data was written past its end into the next buffer. Drafts also started from the wrong token when the temperature was above 0, which only made them less often useful.

### Speed compared with v0.8.0
Measured in turns with v0.8.0, Qwen4 with drafting on, 3 to 5 runs each:

| Computer | Difference in writing speed |
|---|---|
| RTX 5090 | −0.1% to 0% |
| RTX 3070 Ti | −0.5% to −0.3% |
| RX 9060 XT | −0.2% to +1.5% |
| M1 Ultra | −1.6% to +3.1% |
| Intel Core Ultra X7 358H | +1.5% (one prompt) |

On the M1 Ultra most of these texts were not the same as in v0.8.0, so drafts were accepted more or less often. With the same tokens forced in both versions, one step was about 0.5% faster than in v0.8.0 (at 10,000 to 30,000 tokens).

### Notes
- **Parity check commands:** `agx-qwen4-gen --parity` needs less memory (9.4 instead of 13.9 GiB in our test at a context of 65,552 tokens).
- **Texts can differ from v0.8.0** where v0.8.0 drafted ahead. Without drafting, all test prompts gave the same text as v0.8.0, but we do not promise this for every prompt, because very short pieces of a prompt can now be rounded differently.
- **Which Qwen4 files:** We recommend the version from December 4, 2026 (revision `1818a053e7a7`); see [why](docs/TECHNICAL_REFERENCE.md#1-measurements).

## Documentation update after v0.8.0

No change to the program: only documentation, comments, licence notices and images.

- **Measurements:** All speeds of v0.8.0 were measured again, three or four runs each, and the charts were redrawn with ranges. Some figures are lower than those published earlier, and one earlier figure was labelled wrongly; the [Technical Reference](docs/TECHNICAL_REFERENCE.md#1-measurements) says what we know about the differences. With NPU 5, reading was 19–45% faster depending on the length of the text (the v0.8.0 notes below say 32–36%).
- **Credits:** Added the authors, a full list of sources, `THIRD_PARTY_NOTICES.md` and source notes in the files that use other projects' definitions. The origin of the NVIDIA job-descriptor headers was corrected.
- **Licence:** Corrected the copyright holder's name to Mikko Nyman.
- **Known limits:** Added to the README.

## v0.8.0

### In short
- **New hardware:** `tako` now also runs on Intel Panther Lake laptops, using the GPU, the NPU and the CPU together.
- **Much faster first answer after a start.** Small lookups are read from disk in parallel until everything is in memory. Compared with `v0.7.1`, Qwen4, model files not yet in memory:

  | | Reading the prompt | Writing the reply |
  |---|---|---|
  | RTX 5090 (3,710 tokens) | 9.9 s → **3.2 s** | 160 → **203 tokens/s** |
  | RX 9060 XT (3,710 tokens) | 12.3 s → **9.7 s** | 45 → **55 tokens/s** |
  | Apple M1 Ultra (1,579 tokens) | 5.5 s → **1.9 s** | 49 → **75 tokens/s** |

- **Faster when the model does not fit in GPU memory:** on an RTX 5090 limited to 6 GiB, a 3,710-token prompt is read in 31 s instead of 157 s. On an 8 GB RTX 3070 Ti replies are about 3% faster and short prompts are read twice as fast.
- **More exact:** with only part of the model in NVIDIA GPU memory, the GPU now gives exactly the same text as with the whole model in GPU memory. In `v0.7.1` the two could differ.
- **Easier to check:** less code, and each vendor's code is in its own directories.

### Highlights
- **Bare-Metal Intel Panther Lake Support (Arc Xe3 + NPU 5 + Hybrid CPU):**
  - Direct Linux `xe` DRM compute driver (`40-dw COMPUTE_WALKER`, low-priority CCS queue, Thread-Group Preemption, `<= 62%` `MemTotal` / `>= 6 GiB` desktop RAM headroom) and direct `/dev/accel/*` (`intel_vpu`) bare-metal NPU 5 co-processing (7 embedded `.npuet` templates, zero-CPU-copy PRIME sharing, automatic GPU fallback).
  - **Qwen4-35B-A3B:** `+31.6%` to `+36.1%` faster prompt reading with NPU 5 (`463.9 tok/s` vs `340.8 tok/s` GPU-only), `3.0×` shorter peak GPU bursts, `15–18 tok/s` hybrid decode for ordinary text and `20–26 tok/s` for code edits (`S=4` prompt-lookup + MTP).
  - **Mistral 5 Nano 95B-A7B:** Runs the full 95B model inside `8.5 GiB` of unified memory on a 32 GB laptop by streaming overflow experts directly from SSD (`experts_m5.tako` auto-discovery + `TAKO_M5_FP_V1` fingerprint verification) at `2.6–3.1 tok/s`, on mains power.
- **Leanest Cross-Vendor Bare-Metal Footprint (`76,595` Pure-Zig Lines):**
  - Cut **`-4,444` lines** across all four hardware vendors and shared core since the initial Intel integration (`81,039` lines), removing bring-up-only CLI tools, test-only shaders, and mechanical re-export shims while keeping every production math oracle, speed meter, hardware safety check, fault handler, memory scrub, and teardown verification intact. The total is larger than `v0.7.1` (`62,431` lines) because of full bare-metal Intel Arc Xe3 + NPU 5 support (`14,358` Intel-specific lines plus shared GLSL/paged-KV modules).
  - Enforced strict vendor isolation (`0` cross-vendor imports, gated by an offline unit test): moved shared Apple+Intel GLSL shaders & push-constant ABIs to `src/kernels/glsl/`, shared paged KV & UMA descriptors/emitters to `src/models/paged_kv/`, shared model geometry to `src/models/{qwen4,mistral5}_common.zig`, shared CPU tensor helpers to `src/tensor_io.zig`, and vendor-only HAL/ABI/tier/ANE files strictly inside `nv/`, `amd/`, `apple/`+`agx/`, and `intel/`.
  - Embedded hardware programs are pruned down to production kernels only (`83` Apple AGX shaders = `441 KB`; `67` Intel Xe3 shaders = `998 KB` + `7` NPU 5 templates = `1.9 MB`; `1` AMD RDNA 4 `.hsaco` = `147 KB`; NVIDIA `sm_86`/`sm_120` cubins where 7 undispatched kernels remain inside the production cubins because `nvcc` does not reproduce those cubins byte-for-byte).
  - Deduplicated cross-vendor helpers (`hal/ioctl.zig` `rawIoctl`, shared `PleMmapTable` + `lookupBatchStaged`, `loadHcWeights`, `kv_archive` slot views/lookup, split-bucket schedules, `VerifyS4Result`/`S4NextAction`/`VerifyDraftResult`, and Mistral 5 coefficient/dense-binder helpers).
- **CPU Helper Pool, NVIDIA Grouped Prefill & Apple Paged KV:**
  - Hybrid CPU+GPU mode picks a better number of CPU threads by itself and splits the work more evenly (`CHUNK=16`, automatic `3/4` logical CPUs rounded to a multiple of `4`, capped at `24`); on an RTX 3070 Ti with a 12700K, Qwen4 replies are about **3% faster** than `v0.7.1` (`78.4` vs `75.8 tok/s`, default settings) and reading a short 32-token prompt takes `0.33 s` instead of `0.69 s`.
  - Unified CPU topology detection across Intel P/E/LP-E, ARM64 `cpu_capacity`, `sched_getaffinity`, and L3/CCX spread (`src/kernels/cpu/futex_pool.zig`).
  - NVIDIA grouped Tensor Core prefill now also when only part of the experts is in GPU memory (same kernels as the full-VRAM path), and Apple AGX paged `KvLineage` + `PrefixCache.unionBytesEx`.
  - Moved NVIDIA GPFIFO ring wraparound and `2^32` semaphore rollover checks into `replay-test`.

### Removed
Retired pure bring-up CLI commands and test-only kernel binaries (still available in git history and the `v0.7.1` binary; all production math/parity tests and speed meters stay):
- **NVIDIA:** `memory-test`, `copy-test`, `launch-test`, `membw`, `kernel-test`, plus `membw`/`reduce` PTX sources and cubins.
- **AMD:** `amd-launch-test`, `amd-chain-bench`, `amd-membw`, plus `test_kernels.c` and `test_gfx1200.hsaco`.
- **Apple Silicon:** `agx-launch-test`, `agx-membw`, `agx-chain-bench`, `agx-m5-bench --dvfs`, unused `Draft3` (depth-3 `S=4`) path, plus Gate 1 shaders and `gate1_g13x.agxbin`.
- **Intel:** `xe-launch-test`, `xe-membw`, plus Gate 1 shaders and `gate1_xe3.xebin` (`xe-ban-test` stays on a production kernel as the live fault/ban recovery check).

### Behavioral & Compatibility Notes
- **Hybrid CPU worker pool & bit-exact parity:** In hybrid CPU+GPU mode, the worker pool no longer pins threads or busy-spins between layers. The CPU calculation itself is **bit-identical to `v0.7.1`** (`dotRowQ4` with `CHUNK=16`, pinned by an offline output-hash unit test).
- **Texts that can differ from `v0.7.1`:** Qwen4 on NVIDIA with only part of the model in GPU memory (`--vram-mb`, with or without `--hybrid-moe`), because prompts are now read with the more exact full-VRAM kernels. As before, `--hybrid-moe` can choose other words than full-VRAM mode, since the CPU and the GPU round differently. Which parts the CPU calculates depends on earlier requests, so the same question can be worded differently later in a session; the same requests from a fresh start always give the same text. All other modes tested against `v0.7.1` on NVIDIA, AMD and Apple gave identical text.
- **Verification status:** `120/120` offline unit tests pass; both `x86_64` (`30 MB`) and `aarch64` (`37 MB`) binaries are 100% static ELFs (`no dynamic section`); `zig fmt --check` passes across the entire tree. Live silicon verification passed across all four hardware vendors:
  - **NVIDIA:** RTX 3070 Ti (driver `620.85.02`, Qwen4 hybrid) and RTX 5090 (Qwen4 in full GPU memory, Mistral 5 hybrid) match `v0.7.1` output bit-for-bit; Qwen4 with 6 GiB on the RTX 5090 matches full GPU memory bit-for-bit. `active_allocs=0`, `0` Xid.
  - **AMD:** RX 9060 XT (16 GB desktop) full 40-layer Qwen4 through `tako serve`: all answers identical to `v0.7.1`, warm speed within 0.3%, VRAM returned to start value.
  - **Apple Silicon:** M1 Ultra (G13D + Dual-ANE) Qwen4 + Mistral 5 Nano answers identical to `v0.7.1`, all 83 GPU programs rebuilt byte-identical, `active_allocs=0`, `live_binds=0`.
  - **Intel Panther Lake:** Core Ultra X7 358H (Arc B390 Xe3 + NPU 5) Qwen4 + NPU 5 + `S=4` and Mistral 5 Nano 95B NVMe streaming verified, `active_allocs=0`, `live_binds=0`, `active_syncobjs=0`.

## v0.7.1
- Added NVIDIA driver `620.xx` RM support alongside checked branches `595.xx` and `615.xx`.
- Refreshed `README.md` and documentation in plain English.

## v0.7.0
- Modularized NVIDIA, AMD, and Apple Silicon backends behind a symmetric layout (`src/hal/`, `src/kernels/`, `src/models/`).
- Added backend-agnostic speculative decoding (`src/server/speculate.zig`: `S=4` N-gram Prompt-Lookup + `ReflexController` + `S=2` MTP).
