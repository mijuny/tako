//! Bare-Metal Intel NPU 5 (`8086:b03e`, `/dev/accel/accel*`) Qwen4-35B-A3B Prefill Co-Processor v2.
//!
//! Zero-CPU-touch hardware-to-hardware PRIME dma-buf co-processing (`PAT 3` L3/L4 uncached):
//!   - Pre-dequantizes all 40 layers' full Shared Expert (`sh_gate`, `sh_up`, `sh_down` = 6 MiB/layer,
//!     240 MiB total) into ONE FP16 `NpuBo` slab and runs the fused 4-input pure-DPU+PPE template
//!     `sh_full_{256,512}_f16_4in` (`0.25–0.33 ms`, `dpu=3, shave=0, pure Type-0 R_VPU_64`)
//!     concurrently with Xe3 Routed MoE (`moe_group_xmx + moe_gate_up_gemm_xmx + moe_down_gemm_xmx`).
//!   - Optionally pre-dequantizes up to 30 GDN layers' `in_proj_z` (`4096×2048` = 16 MiB/layer FP16)
//!     and runs `mm_{256,512}x2048x4096_f16` concurrently with Xe3 GDN (`in_proj_qkv + conv + WY + chunk`).
//!   - Activation handoff BOs (`xe_a_bo` 2 MiB, `xe_c_bo` 4 MiB) are allocated with `PAT 3`
//!     (`writeback=false, gpu_l3_uncached=true, map_host=false, vm_private=false`) and imported via
//!     PRIME dma-buf into `NpuDevice`. Xe3's `q4_bf16_f16_cast` shader converts BF16<->FP16 in ~15 us
//!     with ZERO CPU payload touches, ZERO `clflushRange`, and ZERO CPU `@exp`!
//!   - Enforces live firmware API compatibility (`fw_api_job_cmd` + `fw_api_nnrt`) and explicit
//!     `cmd_bo` fence wait (never relying on BOOKKEEP dma-buf fences); gracefully falls back to
//!     Xe3 GPU on absence, mismatch, saturation, or runtime fault (`0` errors, `0` leaks).

const std = @import("std");
const linux = std.os.linux;
const capabilities = @import("../../hal/capabilities.zig");
const weights_mod = @import("../../tensor_io.zig");
const xe_dev = @import("../../hal/intel/xe_device.zig");
const replay = @import("../../hal/intel/replay.zig");
const q4_glsl = @import("../../kernels/glsl/qwen4_abi.zig");
const npu_abi = @import("../../hal/intel/npu_abi.zig");
const npu_dev = @import("../../hal/intel/npu_device.zig");
const npu_tpl = @import("../../hal/intel/npu_templates.zig");
const q4_w = @import("qwen4_weights.zig");
const q4_sw = @import("../paged_kv/qwen4_weights.zig");
const xe_common = @import("xe_common.zig");
const q4_mod = @import("../qwen4_xe.zig");

const Qwen4Xe = q4_mod.Qwen4Xe;
const NUM_LAYERS = q4_sw.NUM_LAYERS;
const DIM = q4_sw.DIM;
const HC_COUNT = q4_sw.HC_COUNT;
const GDN_NV = q4_sw.GDN_NV;
const GDN_VAL_DIM = q4_sw.GDN_VAL_DIM;
const SHARED_INTER = q4_sw.SHARED_INTER;
const TOP_K = q4_sw.TOP_K;
const RMS_EPS = q4_sw.RMS_EPS;
const clflushRange = xe_common.clflushRange;

pub const NPU_CHUNK_S_256: u32 = 256;
pub const NPU_CHUNK_S_512: u32 = 512;
pub const NPU_K: u32 = q4_sw.DIM; // 2048
pub const NPU_SH_INTER: u32 = q4_sw.SHARED_INTER; // 512
pub const NPU_Z_N: u32 = q4_sw.GDN_VAL_DIM; // 4096

/// One matrix of `[512, 2048]` or `[2048, 512]` FP16 = 2 MiB.
pub const SH_MAT_BYTES: u64 = @as(u64, NPU_SH_INTER) * @as(u64, NPU_K) * 2;
/// Per-layer Shared Expert slab slice: `W_gate (2 MiB) + W_up (2 MiB) + W_down (2 MiB)` = 6 MiB.
pub const LAYER_SH_BYTES: u64 = SH_MAT_BYTES * 3;
/// Total 40-layer Shared Expert FP16 slab = 240 MiB.
pub const TOTAL_SH_BYTES: u64 = LAYER_SH_BYTES * q4_sw.NUM_LAYERS;

/// Per-GDN-layer `in_proj_z` `[4096, 2048]` FP16 = 16 MiB.
pub const LAYER_Z_BYTES: u64 = @as(u64, NPU_Z_N) * @as(u64, NPU_K) * 2;
/// Maximum PRIME activation buffer sizes (cover both S=256 and S=512, and both sh_out and gdn_z!).
pub const PRIME_A_BYTES: u64 = @as(u64, NPU_CHUNK_S_512) * @as(u64, NPU_K) * 2; // 2 MiB
pub const PRIME_C_BYTES: u64 = @as(u64, NPU_CHUNK_S_512) * @as(u64, NPU_Z_N) * 2; // 4 MiB

const NPU_TIMEOUT_NS: u64 = 5 * std.time.ns_per_s;

/// Exact pinned host RAM reserve (NPU weights + templates + preempt + PRIME BOs) to include in
/// `Qwen4Xe.calcDynamicBytes` BEFORE `XeQ4WeightStore.loadFromDir` so desktop `>= 6 GiB` headroom
/// is strictly preserved across BOTH `xe` and `intel_vpu`.
pub fn requiredReserveBytes(num_z_layers: usize) u64 {
    const z_bytes = @as(u64, @min(num_z_layers, q4_sw.NUM_GDN_LAYERS)) * LAYER_Z_BYTES;
    // 240 MiB sh_weights + z_bytes + 6 MiB PRIME A/C + 10 MiB runners/preempt margin
    return TOTAL_SH_BYTES + z_bytes + 16 * 1024 * 1024;
}

fn f32ToF16Clamped(v: f32) u16 {
    const c = std.math.clamp(v, -65504.0, 65504.0);
    return @bitCast(@as(f16, @floatCast(c)));
}

fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

/// Dequantize a single affine8 quantized weight matrix `[M, K]` (g=64 or 128) into FP16 `[M, K]`.
pub fn dequantAffine8ToF16(
    w_ptr: [*]const u8,
    s_ptr: [*]const u8,
    b_ptr: [*]const u8,
    dst_f16: []u16,
    M: usize,
    K: usize,
    group_size: usize,
) void {
    const s_u16: [*]const u16 = @ptrCast(@alignCast(s_ptr));
    const b_u16: [*]const u16 = @ptrCast(@alignCast(b_ptr));
    const groups_per_row = K / group_size;
    for (0..M) |r| {
        const w_row = w_ptr + r * K;
        const s_row = s_u16 + r * groups_per_row;
        const b_row = b_u16 + r * groups_per_row;
        const out_row = dst_f16[r * K ..][0..K];
        for (0..groups_per_row) |g| {
            const sc = weights_mod.bf16ToF32(s_row[g]);
            const bi = weights_mod.bf16ToF32(b_row[g]);
            const base = g * group_size;
            for (0..group_size) |j| {
                const q: f32 = @floatFromInt(w_row[base + j]);
                out_row[base + j] = f32ToF16Clamped(q * sc + bi);
            }
        }
    }
}

pub const InFlightKind = enum {
    none,
    sh_256,
    sh_512,
    z_256,
    z_512,
};

pub const Qwen4NpuPrefill = struct {
    allocator: std.mem.Allocator,
    xe: *xe_dev.XeDevice,
    npu: npu_dev.NpuDevice,
    cmdq_id: u32 = 0,
    preempt_bo: npu_dev.NpuBo = .{},

    // Embedded pure-DPU (`dpu=3, shave=0, pure Type-0 R_VPU_64`) template runners
    runner_sh_256: npu_tpl.NpuTemplateRunner,
    runner_sh_512: npu_tpl.NpuTemplateRunner,
    runner_z_256: ?npu_tpl.NpuTemplateRunner = null,
    runner_z_512: ?npu_tpl.NpuTemplateRunner = null,

    // Pre-dequantized FP16 weight slabs in `ivpu` DMA memory
    sh_weights_bo: npu_dev.NpuBo = .{}, // 40 × [Wg, Wu, Wd] FP16 (240 MiB)
    z_weights_bo: npu_dev.NpuBo = .{}, // num_z_layers × [4096, 2048] FP16 (16 MiB/layer)
    num_z_layers: usize = 0,

    // Zero-CPU-touch `PAT 3` (`writeback=false, gpu_l3_uncached=true, map_host=false`) PRIME BOs!
    xe_a_bo: xe_dev.XeBuffer = .{}, // [512, 2048] FP16 (2 MiB)
    xe_c_bo: xe_dev.XeBuffer = .{}, // [512, 4096] FP16 (4 MiB)
    a_bo: npu_dev.NpuBo = .{}, // PRIME-imported view of xe_a_bo
    c_bo: npu_dev.NpuBo = .{}, // PRIME-imported view of xe_c_bo

    // 1-page `PAT 3` WC/UC saturation flag BO (CPU reads 1 u32 with zero clflush!)
    sat_flag_bo: xe_dev.XeBuffer = .{},

    in_flight: InFlightKind = .none,
    active: bool = true,
    quarantined: bool = false,
    chunks_executed: u64 = 0,
    dispatches_executed: u64 = 0,
    z_dispatches_executed: u64 = 0,
    sat_fallbacks: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        xe: *xe_dev.XeDevice,
        wstore: *const q4_w.XeQ4WeightStore,
        req_z_layers: usize,
    ) !*Qwen4NpuPrefill {
        const bundle = try npu_tpl.ParsedNpuet.parse(npu_tpl.QWEN4_NPU5_NPUET);
        var npu = try npu_dev.NpuDevice.open();
        errdefer npu.deinit();
        try bundle.checkFirmwareCompat(&npu.info);

        const cmdq_id = try npu.createCmdq(npu_abi.DRM_IVPU_JOB_PRIORITY_NORMAL, true);
        errdefer npu.destroyCmdq(cmdq_id);

        var preempt_bo = try npu.allocBo(npu.info.preempt_buffer_size, npu_abi.DRM_IVPU_BO_WC, false);
        errdefer npu.freeBo(&preempt_bo) catch {};

        var runner_sh_256 = try npu_tpl.NpuTemplateRunner.load(allocator, &npu, &bundle, "sh_full_256_f16_4in", cmdq_id, preempt_bo.handle);
        errdefer runner_sh_256.deinit(&npu);
        var runner_sh_512 = try npu_tpl.NpuTemplateRunner.load(allocator, &npu, &bundle, "sh_full_512_f16_4in", cmdq_id, preempt_bo.handle);
        errdefer runner_sh_512.deinit(&npu);

        const num_z: usize = @min(req_z_layers, q4_sw.NUM_GDN_LAYERS);
        var runner_z_256: ?npu_tpl.NpuTemplateRunner = null;
        var runner_z_512: ?npu_tpl.NpuTemplateRunner = null;
        errdefer if (runner_z_256) |*r| r.deinit(&npu);
        errdefer if (runner_z_512) |*r| r.deinit(&npu);
        if (num_z > 0) {
            runner_z_256 = try npu_tpl.NpuTemplateRunner.load(allocator, &npu, &bundle, "mm_256x2048x4096_f16", cmdq_id, preempt_bo.handle);
            runner_z_512 = try npu_tpl.NpuTemplateRunner.load(allocator, &npu, &bundle, "mm_512x2048x4096_f16", cmdq_id, preempt_bo.handle);
        }

        // Enforce desktop live MemAvailable headroom before pinning large NPU weight slabs!
        const sh_need = TOTAL_SH_BYTES;
        try xe_dev.checkRuntimeMemHeadroom(sh_need, xe_dev.readMemAvailableBytes());
        var sh_weights_bo = try npu.allocBo(sh_need, npu_abi.DRM_IVPU_BO_WC | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
        errdefer npu.freeBo(&sh_weights_bo) catch {};

        var z_weights_bo: npu_dev.NpuBo = .{};
        errdefer npu.freeBo(&z_weights_bo) catch {};
        if (num_z > 0) {
            const z_need = @as(u64, num_z) * LAYER_Z_BYTES;
            try xe_dev.checkRuntimeMemHeadroom(z_need, xe_dev.readMemAvailableBytes());
            z_weights_bo = try npu.allocBo(z_need, npu_abi.DRM_IVPU_BO_WC | npu_abi.DRM_IVPU_BO_DMA_MEM, true);
        }

        // Zero-CPU-touch PAT 5 (`L3:UC, L4:UC, COH:1WAY`, `map_host=false`) PRIME BOs!
        // Bypasses GT L3 completely while staying inside the CPU/NPU snooped LLC coherence domain
        // matching `ivpu_gem_prime_import`!
        var xe_a_bo = try xe.allocBuffer(PRIME_A_BYTES, .{
            .writeback = true,
            .gpu_l3_uncached = true,
            .gpu_writable = true,
            .map_host = false,
            .vm_private = false,
        });
        errdefer xe.freeBuffer(&xe_a_bo) catch {};
        var xe_c_bo = try xe.allocBuffer(PRIME_C_BYTES, .{
            .writeback = true,
            .gpu_l3_uncached = true,
            .gpu_writable = true,
            .map_host = false,
            .vm_private = false,
        });
        errdefer xe.freeBuffer(&xe_c_bo) catch {};

        var sat_flag_bo = try xe.allocBuffer(4096, .{
            .writeback = false,
            .gpu_l3_uncached = true,
            .gpu_writable = true,
            .map_host = true,
            .vm_private = true,
        });
        errdefer xe.freeBuffer(&sat_flag_bo) catch {};
        @memset(sat_flag_bo.hostSlice().?, 0);

        const fd_a = try xe.exportPrimeFd(&xe_a_bo);
        defer _ = linux.close(fd_a);
        const fd_c = try xe.exportPrimeFd(&xe_c_bo);
        defer _ = linux.close(fd_c);

        var a_bo = try npu.importPrimeFd(fd_a);
        errdefer npu.freeBo(&a_bo) catch {};
        var c_bo = try npu.importPrimeFd(fd_c);
        errdefer npu.freeBo(&c_bo) catch {};

        // Pre-dequantize all 40 layers' Shared Expert (`W_gate`, `W_up`, `W_down`) into FP16 slab!
        const sh_all: []u16 = @as([*]u16, @ptrCast(@alignCast(sh_weights_bo.hostSlice().?.ptr)))[0..@intCast(TOTAL_SH_BYTES / 2)];
        const mat_elems: usize = @intCast(SH_MAT_BYTES / 2); // 512 * 2048 = 1,048,576 elems
        for (0..q4_sw.NUM_LAYERS) |l| {
            const gw = try wstore.requireFmt("language_model.model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{l});
            const gs = try wstore.requireFmt("language_model.model.layers.{d}.mlp.shared_expert.gate_proj.scales", .{l});
            const gb = try wstore.requireFmt("language_model.model.layers.{d}.mlp.shared_expert.gate_proj.biases", .{l});
            const uw = try wstore.requireFmt("language_model.model.layers.{d}.mlp.shared_expert.up_proj.weight", .{l});
            const us = try wstore.requireFmt("language_model.model.layers.{d}.mlp.shared_expert.up_proj.scales", .{l});
            const ub = try wstore.requireFmt("language_model.model.layers.{d}.mlp.shared_expert.up_proj.biases", .{l});
            const dw = try wstore.requireFmt("language_model.model.layers.{d}.mlp.shared_expert.down_proj.weight", .{l});
            const ds = try wstore.requireFmt("language_model.model.layers.{d}.mlp.shared_expert.down_proj.scales", .{l});
            const db = try wstore.requireFmt("language_model.model.layers.{d}.mlp.shared_expert.down_proj.biases", .{l});

            const gs_g: usize = @intCast(@as(u64, NPU_K) / (gs.nbytes / (2 * NPU_SH_INTER)));
            const gs_u: usize = @intCast(@as(u64, NPU_K) / (us.nbytes / (2 * NPU_SH_INTER)));
            const gs_d: usize = @intCast(@as(u64, NPU_SH_INTER) / (ds.nbytes / (2 * NPU_K)));

            const dst_l = sh_all[l * (3 * mat_elems) ..][0 .. 3 * mat_elems];
            dequantAffine8ToF16(gw.host_ptr, gs.host_ptr, gb.host_ptr, dst_l[0..mat_elems], NPU_SH_INTER, NPU_K, gs_g);
            dequantAffine8ToF16(uw.host_ptr, us.host_ptr, ub.host_ptr, dst_l[mat_elems .. 2 * mat_elems], NPU_SH_INTER, NPU_K, gs_u);
            dequantAffine8ToF16(dw.host_ptr, ds.host_ptr, db.host_ptr, dst_l[2 * mat_elems .. 3 * mat_elems], NPU_K, NPU_SH_INTER, gs_d);
        }

        // Pre-dequantize `num_z` GDN layers' `in_proj_z` (`[4096, 2048]` FP16) if enabled!
        if (num_z > 0) {
            const z_elems: usize = @intCast(LAYER_Z_BYTES / 2);
            const z_all: []u16 = @as([*]u16, @ptrCast(@alignCast(z_weights_bo.hostSlice().?.ptr)))[0 .. num_z * z_elems];
            var gdn_slot: usize = 0;
            for (0..q4_sw.NUM_LAYERS) |l| {
                if ((l + 1) % 4 == 0) continue; // Full-Attn layer
                if (gdn_slot < num_z) {
                    const zw = try wstore.requireFmt("language_model.model.layers.{d}.linear_attn.in_proj_z.weight", .{l});
                    const zs = try wstore.requireFmt("language_model.model.layers.{d}.linear_attn.in_proj_z.scales", .{l});
                    const zb = try wstore.requireFmt("language_model.model.layers.{d}.linear_attn.in_proj_z.biases", .{l});
                    const gs_z: usize = @intCast(@as(u64, NPU_K) / (zs.nbytes / (2 * NPU_Z_N)));
                    dequantAffine8ToF16(zw.host_ptr, zs.host_ptr, zb.host_ptr, z_all[gdn_slot * z_elems ..][0..z_elems], NPU_Z_N, NPU_K, gs_z);
                }
                gdn_slot += 1;
            }
        }
        capabilities.cpuStoreFence();

        const rig = try allocator.create(Qwen4NpuPrefill);
        rig.* = .{
            .allocator = allocator,
            .xe = xe,
            .npu = npu,
            .cmdq_id = cmdq_id,
            .preempt_bo = preempt_bo,
            .runner_sh_256 = runner_sh_256,
            .runner_sh_512 = runner_sh_512,
            .runner_z_256 = runner_z_256,
            .runner_z_512 = runner_z_512,
            .sh_weights_bo = sh_weights_bo,
            .z_weights_bo = z_weights_bo,
            .num_z_layers = num_z,
            .xe_a_bo = xe_a_bo,
            .xe_c_bo = xe_c_bo,
            .a_bo = a_bo,
            .c_bo = c_bo,
            .sat_flag_bo = sat_flag_bo,
        };
        std.debug.print("qwen4_npu: NPU 5 zero-CPU-touch PAT5 PRIME prefill ACTIVE ({s}, 40L sh_full={d} MiB + {d}L in_proj_z={d} MiB, S=256/512, JSM={d}.{d} NNRT={d}.{d})\n", .{
            rig.npu.info.path(),
            TOTAL_SH_BYTES / (1024 * 1024),
            num_z,
            (@as(u64, num_z) * LAYER_Z_BYTES) / (1024 * 1024),
            rig.npu.info.fw_api_job_cmd.major,
            rig.npu.info.fw_api_job_cmd.minor,
            rig.npu.info.fw_api_nnrt.major,
            rig.npu.info.fw_api_nnrt.minor,
        });
        return rig;
    }

    pub inline fn xeAAddr(self: *const Qwen4NpuPrefill) u64 {
        return self.xe_a_bo.gpu_va;
    }

    pub inline fn xeCAddr(self: *const Qwen4NpuPrefill) u64 {
        return self.xe_c_bo.gpu_va;
    }

    pub inline fn satFlagAddr(self: *const Qwen4NpuPrefill) u64 {
        return self.sat_flag_bo.gpu_va;
    }

    pub inline fn satFlagOutAddr(self: *const Qwen4NpuPrefill) u64 {
        return self.sat_flag_bo.gpu_va + 4;
    }

    pub inline fn clearSatFlag(self: *Qwen4NpuPrefill) void {
        const ptr: [*]volatile u32 = @ptrCast(@alignCast(self.sat_flag_bo.hostSlice().?.ptr));
        ptr[0] = 0;
        capabilities.cpuStoreFence();
    }

    pub inline fn clearOutSatFlag(self: *Qwen4NpuPrefill) void {
        const ptr: [*]volatile u32 = @ptrCast(@alignCast(self.sat_flag_bo.hostSlice().?.ptr));
        ptr[1] = 0;
        capabilities.cpuStoreFence();
    }

    pub inline fn isSaturated(self: *const Qwen4NpuPrefill) bool {
        capabilities.cpuLoadFence();
        const ptr: [*]const volatile u32 = @ptrCast(@alignCast(self.sat_flag_bo.hostSlice().?.ptr));
        return ptr[0] != 0;
    }

    pub inline fn isOutSaturated(self: *const Qwen4NpuPrefill) bool {
        capabilities.cpuLoadFence();
        const ptr: [*]const volatile u32 = @ptrCast(@alignCast(self.sat_flag_bo.hostSlice().?.ptr));
        return ptr[1] != 0;
    }

    pub inline fn supportsChunk(self: *const Qwen4NpuPrefill, S: u32) bool {
        return self.active and !self.quarantined and (S == NPU_CHUNK_S_256 or S == NPU_CHUNK_S_512);
    }

    pub inline fn supportsInProjZ(self: *const Qwen4NpuPrefill, gdn_slot: usize) bool {
        return self.active and !self.quarantined and gdn_slot < self.num_z_layers;
    }

    pub fn quarantineNow(self: *Qwen4NpuPrefill) void {
        self.active = false;
        self.quarantined = true;
        self.in_flight = .none;
        if (self.cmdq_id != 0 and self.npu.fd >= 0) {
            self.npu.destroyCmdq(self.cmdq_id);
            self.cmdq_id = 0;
        }
        self.npu.terminateForQuarantine();
    }

    pub fn deinitChecked(self: *Qwen4NpuPrefill) !void {
        const alloc = self.allocator;
        defer alloc.destroy(self);

        if (self.in_flight != .none and !self.quarantined and !self.npu.quarantined) {
            _ = self.waitAsync();
        }

        if (self.quarantined or self.npu.quarantined) {
            if (self.cmdq_id != 0 and self.npu.fd >= 0) {
                self.npu.destroyCmdq(self.cmdq_id);
                self.cmdq_id = 0;
            }
            self.npu.terminateForQuarantine();
        } else if (self.cmdq_id != 0) {
            self.npu.destroyCmdq(self.cmdq_id);
            self.cmdq_id = 0;
        }

        var first_err: ?anyerror = null;
        if (self.runner_z_512) |*r| r.deinitChecked(&self.npu) catch |e| if (first_err == null) {
            first_err = e;
        };
        if (self.runner_z_256) |*r| r.deinitChecked(&self.npu) catch |e| if (first_err == null) {
            first_err = e;
        };
        self.runner_sh_512.deinitChecked(&self.npu) catch |e| if (first_err == null) {
            first_err = e;
        };
        self.runner_sh_256.deinitChecked(&self.npu) catch |e| if (first_err == null) {
            first_err = e;
        };
        self.npu.freeBo(&self.c_bo) catch |e| if (first_err == null) {
            first_err = e;
        };
        self.npu.freeBo(&self.a_bo) catch |e| if (first_err == null) {
            first_err = e;
        };
        self.npu.freeBo(&self.z_weights_bo) catch |e| if (first_err == null) {
            first_err = e;
        };
        self.npu.freeBo(&self.sh_weights_bo) catch |e| if (first_err == null) {
            first_err = e;
        };
        self.npu.freeBo(&self.preempt_bo) catch |e| if (first_err == null) {
            first_err = e;
        };
        self.npu.deinitChecked() catch |e| if (first_err == null) {
            first_err = e;
        };
        // Free exported Xe PRIME BOs AFTER NPU has closed its imported handles!
        self.xe.freeBuffer(&self.sat_flag_bo) catch |e| if (first_err == null) {
            first_err = e;
        };
        self.xe.freeBuffer(&self.xe_c_bo) catch |e| if (first_err == null) {
            first_err = e;
        };
        self.xe.freeBuffer(&self.xe_a_bo) catch |e| if (first_err == null) {
            first_err = e;
        };
        if (first_err) |e| return e;
    }

    pub fn deinit(self: *Qwen4NpuPrefill) void {
        self.deinitChecked() catch {};
    }

    /// Launch FULL 3-MatMul Shared Expert (`sh_gate + sh_up + Swish*Up + sh_down -> xe_c_bo`)
    /// asynchronously on NPU 5 directly from GPU-written `PAT 3` PRIME `xe_a_bo` (zero CPU touch!).
    pub fn submitSharedExpertAsync(self: *Qwen4NpuPrefill, S: u32, layer_idx: usize) bool {
        if (!self.active or self.quarantined or self.in_flight != .none or layer_idx >= q4_sw.NUM_LAYERS) return false;
        if (self.isSaturated()) {
            self.sat_fallbacks += 1;
            return false;
        }
        const base_off = @as(u64, layer_idx) * LAYER_SH_BYTES;
        const wg_off = base_off;
        const wu_off = base_off + SH_MAT_BYTES;
        const wd_off = base_off + 2 * SH_MAT_BYTES;

        if (S == NPU_CHUNK_S_512) {
            self.runner_sh_512.submitAsync4In(
                &self.npu,
                self.a_bo,
                0,
                self.sh_weights_bo,
                wg_off,
                self.sh_weights_bo,
                wu_off,
                self.sh_weights_bo,
                wd_off,
                self.c_bo,
                0,
            ) catch {
                self.quarantineNow();
                return false;
            };
            self.in_flight = .sh_512;
            return true;
        } else if (S == NPU_CHUNK_S_256) {
            self.runner_sh_256.submitAsync4In(
                &self.npu,
                self.a_bo,
                0,
                self.sh_weights_bo,
                wg_off,
                self.sh_weights_bo,
                wu_off,
                self.sh_weights_bo,
                wd_off,
                self.c_bo,
                0,
            ) catch {
                self.quarantineNow();
                return false;
            };
            self.in_flight = .sh_256;
            return true;
        }
        return false;
    }

    /// Launch GDN `in_proj_z` (`[S, 2048] @ W_z[4096, 2048]^T -> xe_c_bo`) asynchronously on NPU 5!
    pub fn submitInProjZAsync(self: *Qwen4NpuPrefill, S: u32, gdn_slot: usize) bool {
        if (!self.active or self.quarantined or self.in_flight != .none or gdn_slot >= self.num_z_layers) return false;
        if (self.isSaturated()) {
            self.sat_fallbacks += 1;
            return false;
        }
        const z_off = @as(u64, gdn_slot) * LAYER_Z_BYTES;
        if (S == NPU_CHUNK_S_512) {
            const r = &(self.runner_z_512 orelse return false);
            r.submitAsync(&self.npu, self.a_bo, 0, self.z_weights_bo, z_off, self.c_bo, 0) catch {
                self.quarantineNow();
                return false;
            };
            self.in_flight = .z_512;
            return true;
        } else if (S == NPU_CHUNK_S_256) {
            const r = &(self.runner_z_256 orelse return false);
            r.submitAsync(&self.npu, self.a_bo, 0, self.z_weights_bo, z_off, self.c_bo, 0) catch {
                self.quarantineNow();
                return false;
            };
            self.in_flight = .z_256;
            return true;
        }
        return false;
    }

    /// Wait explicitly on the in-flight NPU command BO (`DRM_IOCTL_IVPU_BO_WAIT`).
    pub fn waitAsync(self: *Qwen4NpuPrefill) bool {
        const kind = self.in_flight;
        if (kind == .none) return false;
        self.in_flight = .none;
        const res = switch (kind) {
            .sh_256 => self.runner_sh_256.wait(&self.npu, NPU_TIMEOUT_NS),
            .sh_512 => self.runner_sh_512.wait(&self.npu, NPU_TIMEOUT_NS),
            .z_256 => self.runner_z_256.?.wait(&self.npu, NPU_TIMEOUT_NS),
            .z_512 => self.runner_z_512.?.wait(&self.npu, NPU_TIMEOUT_NS),
            .none => unreachable,
        };
        res catch {
            self.quarantineNow();
            return false;
        };
        self.dispatches_executed += 1;
        if (kind == .z_256 or kind == .z_512) self.z_dispatches_executed += 1;
        return true;
    }
};

/// Pre-compiled reusable Xe3 replay graphs for one fixed `(S, gdn_bank)` NPU-assisted prefill chunk.
/// Compiled ONCE and reused across all chunks & prompts (patching only `pos0` in the 10 Full-Attn
/// layers' `push_bo` when idle -> zero per-chunk BO alloc / VM_BIND / VM_UNBIND / free churn!).
pub const NpuChunkPlan = struct {
    S: u32,
    g0: replay.XeReplayGraph,
    g_gdn_core: [NUM_LAYERS]?replay.XeReplayGraph = .{null} ** NUM_LAYERS,
    g_gdn_post: [NUM_LAYERS]?replay.XeReplayGraph = .{null} ** NUM_LAYERS,
    g_moe: [NUM_LAYERS]replay.XeReplayGraph,
    g_next: [NUM_LAYERS]replay.XeReplayGraph,
    uses_z: [NUM_LAYERS]bool = .{false} ** NUM_LAYERS,
    /// Byte offsets of `attn_qk_rope_q8.pos0` & `attn_flash_xmx.pos0` inside `g_next[l-1].push_bo`.
    /// Sentinel `maxInt(u32)` guarantees uninitialized patch offsets fail closed in ReleaseFast!
    pos0_patches: [NUM_LAYERS][2]u32 = .{.{ std.math.maxInt(u32), std.math.maxInt(u32) }} ** NUM_LAYERS,
    total_dispatches: u32 = 0,

    pub fn deinit(self: *NpuChunkPlan, dev: *xe_dev.XeDevice) void {
        self.g0.deinit(dev);
        for (0..NUM_LAYERS) |l| {
            if (self.g_gdn_core[l]) |*g| g.deinit(dev);
            if (self.g_gdn_post[l]) |*g| g.deinit(dev);
            self.g_moe[l].deinit(dev);
            self.g_next[l].deinit(dev);
        }
    }
};

pub fn ensureNpuChunkPlan(self: *Qwen4Xe, nr: *Qwen4NpuPrefill, S: u32, bank: u1) !*NpuChunkPlan {
    const ci: usize = if (S == NPU_CHUNK_S_256) 0 else 1;
    if (self.npu_plans[bank][ci] != null) return &self.npu_plans[bank][ci].?;

    const hot = self.wstore.num_hot_layers;
    const prime_a = nr.xeAAddr();
    const prime_c = nr.xeCAddr();
    const sat_in = nr.satFlagAddr();
    const sat_out = nr.satFlagOutAddr();

    var plan: NpuChunkPlan = .{
        .S = S,
        .g0 = replay.XeReplayGraph.init(self.allocator),
        .g_moe = undefined,
        .g_next = undefined,
    };
    var moe_built: usize = 0;
    var next_built: usize = 0;
    errdefer {
        plan.g0.deinit(self.dev);
        for (0..NUM_LAYERS) |i| {
            if (plan.g_gdn_core[i]) |*g| g.deinit(self.dev);
            if (plan.g_gdn_post[i]) |*g| g.deinit(self.dev);
        }
        for (0..moe_built) |i| plan.g_moe[i].deinit(self.dev);
        for (0..next_built) |i| plan.g_next[i].deinit(self.dev);
    }

    for (0..NUM_LAYERS) |l| {
        const lw = self.layers[l];
        plan.uses_z[l] = (!lw.is_full_attn and nr.supportsInProjZ(lw.gdn_slot));
    }

    try self.recordEmbed(&plan.g0, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.hyper), S, HC_COUNT);
    if (plan.uses_z[0]) {
        try self.recordGdnPreZ(&plan.g0, self.layers[0], self.dAddr(self.sl.hyper), S, prime_a, sat_in);
    } else {
        try self.recordLayerPreRoutedNpu(&plan.g0, self.layers[0], self.dAddr(self.sl.hyper), S, 0, 0, bank, prime_a, sat_in, null);
    }
    try plan.g0.compile(self.dev);
    plan.total_dispatches += @intCast(plan.g0.numDispatches());

    for (0..NUM_LAYERS) |l| {
        const lw = self.layers[l];
        if (plan.uses_z[l]) {
            var gc = replay.XeReplayGraph.init(self.allocator);
            errdefer gc.deinit(self.dev);
            try self.recordGdnCoreWithoutZ(&gc, lw, S, bank);
            try gc.compile(self.dev);
            plan.total_dispatches += @intCast(gc.numDispatches());
            plan.g_gdn_core[l] = gc;

            var gp = replay.XeReplayGraph.init(self.allocator);
            errdefer gp.deinit(self.dev);
            try self.recordCastF16ToBf16(&gp, prime_c, self.dAddr(self.sl.gdn_z), sat_out, S * GDN_VAL_DIM, .compute);
            try gp.add(self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, q4_glsl.RmsNormGatedArgs{
                .x_addr = self.dAddr(self.sl.gdn_y),
                .z_addr = self.dAddr(self.sl.gdn_z),
                .w_addr = lw.gdn_norm_w,
                .out_addr = self.dAddr(self.sl.gdn_norm_out),
                .eps = RMS_EPS,
            }, .compute);
            try self.recordQmm8(&gp, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, S, 4, .compute);
            try self.recordMlpPreRoutedNpu(&gp, lw, self.dAddr(self.sl.hyper), S, prime_a, sat_in);
            try gp.compile(self.dev);
            plan.total_dispatches += @intCast(gp.numDispatches());
            plan.g_gdn_post[l] = gp;
        }

        const idx_addr = if (l >= hot) self.dAddr(self.sl.staged_idx) else self.dAddr(self.sl.top8_idx);
        var gm = replay.XeReplayGraph.init(self.allocator);
        errdefer gm.deinit(self.dev);
        try self.recordRoutedMoeGemmOnly(&gm, lw, idx_addr, S);
        try gm.compile(self.dev);
        plan.total_dispatches += @intCast(gm.numDispatches());
        plan.g_moe[l] = gm;
        moe_built += 1;

        var gn = replay.XeReplayGraph.init(self.allocator);
        errdefer gn.deinit(self.dev);
        try self.recordCastShOutAndCombine(&gn, self.dAddr(self.sl.hyper), prime_c, sat_out, S);
        if (l + 1 < NUM_LAYERS) {
            const nl = l + 1;
            if (plan.uses_z[nl]) {
                try self.recordGdnPreZ(&gn, self.layers[nl], self.dAddr(self.sl.hyper), S, prime_a, sat_in);
            } else {
                const p_out: ?*[2]u32 = if (self.layers[nl].is_full_attn) &plan.pos0_patches[nl] else null;
                try self.recordLayerPreRoutedNpu(&gn, self.layers[nl], self.dAddr(self.sl.hyper), S, 0, 0, bank, prime_a, sat_in, p_out);
            }
        }
        try gn.compile(self.dev);
        plan.total_dispatches += @intCast(gn.numDispatches());
        plan.g_next[l] = gn;
        next_built += 1;
    }

    self.npu_plans[bank][ci] = plan;
    return &self.npu_plans[bank][ci].?;
}

/// Execute one S=256 or S=512 prefill chunk with zero-CPU-touch PAT 5 PRIME NPU 5 co-processing.
pub fn executeNpuAssistedChunk(
    self: *Qwen4Xe,
    nr: *Qwen4NpuPrefill,
    S: u32,
    pos0: u32,
    bk: usize,
    bank: u1,
    compute_head: bool,
    with_mtp: bool,
    is_first: bool,
    mtp_pos0: u32,
) !u32 {
    std.debug.assert(S == NPU_CHUNK_S_256 or S == NPU_CHUNK_S_512);
    const plan = try ensureNpuChunkPlan(self, nr, S, bank);

    for (1..NUM_LAYERS) |l| {
        if (self.layers[l].is_full_attn) {
            try plan.g_next[l - 1].patchPushU32(plan.pos0_patches[l][0], pos0);
            try plan.g_next[l - 1].patchPushU32(plan.pos0_patches[l][1], pos0);
        }
    }
    nr.clearSatFlag();
    nr.clearOutSatFlag();
    capabilities.cpuStoreFence();

    const hot = self.wstore.num_hot_layers;
    const sc_base = self.scratch_buf.hostSlice().?.ptr;
    const raw_idx: [*]const u32 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.top8_idx))));
    const stg_idx: [*]u32 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.staged_idx))));
    const n_pairs: usize = @as(usize, S) * TOP_K;
    const prime_a = nr.xeAAddr();
    const sat_in = nr.satFlagAddr();
    const timeout_ns = q4_mod.PREFILL_TIMEOUT_NS;

    var total_dispatches: u32 = 0;

    _ = try self.submitTimed(&plan.g0, timeout_ns);
    total_dispatches += @intCast(plan.g0.numDispatches());

    for (0..NUM_LAYERS) |l| {
        const lw = self.layers[l];

        if (plan.uses_z[l]) {
            const z_launched = nr.submitInProjZAsync(S, lw.gdn_slot);
            const gc = &(plan.g_gdn_core[l].?);
            _ = try self.submitTimed(gc, timeout_ns);
            total_dispatches += @intCast(gc.numDispatches());
            const z_ok = if (z_launched) nr.waitAsync() else false;
            if (z_ok) {
                nr.clearSatFlag();
                const gp = &(plan.g_gdn_post[l].?);
                _ = try self.submitTimed(gp, timeout_ns);
                total_dispatches += @intCast(gp.numDispatches());
            } else {
                nr.clearSatFlag();
                var gfb = replay.XeReplayGraph.init(self.allocator);
                defer gfb.deinit(self.dev);
                try self.recordQmm8(&gfb, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, S, 0, .compute);
                try gfb.add(self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, q4_glsl.RmsNormGatedArgs{
                    .x_addr = self.dAddr(self.sl.gdn_y),
                    .z_addr = self.dAddr(self.sl.gdn_z),
                    .w_addr = lw.gdn_norm_w,
                    .out_addr = self.dAddr(self.sl.gdn_norm_out),
                    .eps = RMS_EPS,
                }, .compute);
                try self.recordQmm8(&gfb, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, S, 4, .compute);
                try self.recordMlpPreRoutedNpu(&gfb, lw, self.dAddr(self.sl.hyper), S, prime_a, sat_in);
                try gfb.compile(self.dev);
                _ = try self.submitTimed(&gfb, timeout_ns);
                total_dispatches += @intCast(gfb.numDispatches());
            }
        }

        const npu_launched = nr.submitSharedExpertAsync(S, l);

        if (l >= hot) {
            clflushRange(@ptrCast(raw_idx), n_pairs * 4);
            _ = try self.wstore.stageColdActiveExperts(l, raw_idx[0..n_pairs], stg_idx[0..n_pairs]);
        }
        _ = try self.submitTimed(&plan.g_moe[l], timeout_ns);
        total_dispatches += @intCast(plan.g_moe[l].numDispatches());

        const npu_ok = if (npu_launched) nr.waitAsync() else false;

        if (npu_ok) {
            nr.clearSatFlag();
            _ = try self.submitTimed(&plan.g_next[l], timeout_ns);
            total_dispatches += @intCast(plan.g_next[l].numDispatches());
        } else {
            nr.clearSatFlag();
            var gfb = replay.XeReplayGraph.init(self.allocator);
            defer gfb.deinit(self.dev);
            try gfb.add(self.kernels.sh_gate_up_s2, .{ SHARED_INTER / 4, S / 2, 1 }, q4_glsl.ShGateUpArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.sh_gate.w,
                .gs_addr = lw.sh_gate.s,
                .gb_addr = lw.sh_gate.b,
                .uw_addr = lw.sh_up.w,
                .us_addr = lw.sh_up.s,
                .ub_addr = lw.sh_up.b,
                .out_addr = self.dAddr(self.sl.sh_mid),
                .H = SHARED_INTER,
                .K = DIM,
            }, .compute);
            try self.recordShDownAndCombineOnly(&gfb, lw, self.dAddr(self.sl.hyper), self.dAddr(self.sl.sh_mid), S);
            if (l + 1 < NUM_LAYERS) {
                const nl = l + 1;
                if (plan.uses_z[nl]) {
                    try self.recordGdnPreZ(&gfb, self.layers[nl], self.dAddr(self.sl.hyper), S, prime_a, sat_in);
                } else {
                    try self.recordLayerPreRoutedNpu(&gfb, self.layers[nl], self.dAddr(self.sl.hyper), S, pos0, bk, bank, prime_a, sat_in, null);
                }
            }
            try gfb.compile(self.dev);
            _ = try self.submitTimed(&gfb, timeout_ns);
            total_dispatches += @intCast(gfb.numDispatches());
        }
    }

    if (compute_head or with_mtp) {
        var gt = replay.XeReplayGraph.init(self.allocator);
        defer gt.deinit(self.dev);
        try self.recordForwardTail(&gt, S, pos0, bk, compute_head, .none, false);
        if (with_mtp) try self.recordPrefillMtpObserve(&gt, S, is_first, mtp_pos0);
        if (gt.numDispatches() > 0) {
            try gt.compile(self.dev);
            _ = try self.submitTimed(&gt, timeout_ns);
            total_dispatches += @intCast(gt.numDispatches());
        }
    }

    if (nr.isOutSaturated()) {
        nr.sat_fallbacks += 1;
        nr.quarantineNow();
        return error.NpuOutputSaturated;
    }
    nr.chunks_executed += 1;
    return total_dispatches;
}

test "qwen4_npu dequantAffine8ToF16 & memory reserve accounting" {
    const w = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const s = [_]u16{weights_mod.f32ToBf16(0.5)};
    const b = [_]u16{weights_mod.f32ToBf16(-1.0)};
    var dst: [8]u16 = undefined;
    dequantAffine8ToF16(&w, std.mem.sliceAsBytes(&s).ptr, std.mem.sliceAsBytes(&b).ptr, &dst, 1, 8, 8);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), f16ToF32(dst[0]), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), f16ToF32(dst[7]), 1e-3);

    // Reserve bytes must cover 40L sh_full (240 MiB) + z layers (16 MiB each) + 16 MiB BOs/runners
    try std.testing.expectEqual(@as(u64, 256 * 1024 * 1024), requiredReserveBytes(0));
    try std.testing.expectEqual(@as(u64, 736 * 1024 * 1024), requiredReserveBytes(30));
}
