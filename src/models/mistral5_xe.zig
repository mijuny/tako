//! Pure-Zig Bare-Metal Intel Xe3 (`xe` DRM, Arc B390 / Panther Lake) Mistral 5 Nano 95B-A7B Engine.
//!
//! 100% zero-libc, zero-Vulkan, zero-libdrm bare-metal `XeReplayGraph` + NVMe-tiered MXFP4 MoE architecture:
//!   - 44-entry / 72-sublayer hybrid GDP + Sparse-MQA + 512-expert MXFP4 MoE (`mistral5_xe3.xebin`,
//!     31 SIMD32 zero-spill kernels including 8 hardware XMX `8x16x16` FP16->FP32 `dpas` kernels)
//!   - Adaptive residency:
//!       * Full-UMA mode (when admitted UMA >= ~54 GiB): single-submit `XeReplayGraph`
//!       * NVMe-Tiered Desktop-Safe mode (32 GiB laptops): `NvmeExpertTier` (`O_DIRECT` + 4-thread
//!         `LP-E` pool + LFU/LRU Hot-UMA cache on `.tako` `LAYOUT_MISTRAL5_NANO_95B_MXFP4 = 2`)
//!         + Layer-Major Superchunk Prefill (`4K-8K` tokens/superchunk, 16x NVMe I/O amortization)
//!   - Gate 3a scaffolding: native `S=1`, `S=2` MTP, and `S=4` Verify (`stepVerifyS4` / `commitS4`)
//!     graph & state-machine facade ready to wire into `ServeEngine` + `speculate.zig` once live
//!     Mistral 5 Nano 95B checkpoint weights are loaded via `init`.

const std = @import("std");
const capabilities = @import("../hal/capabilities.zig");
const xe_dev = @import("../hal/intel/xe_device.zig");
const replay = @import("../hal/intel/replay.zig");
const m5_abi = @import("../kernels/intel/mistral5_abi.zig");
const m5_glsl = @import("../kernels/glsl/mistral5_abi.zig");
const m5_common = @import("mistral5_common.zig");
const q4c = @import("qwen4_common.zig");
const weights_mod = @import("../tensor_io.zig");
const sampler = @import("../sampler.zig");
const mw = @import("intel/m5_weights.zig");
const m5_sw = @import("paged_kv/m5_weights.zig");
const m5_graphs = @import("intel/m5_graphs.zig");
const m5_snap_xe = @import("intel/m5_snapshot.zig");
const xe_common = @import("intel/xe_common.zig");
const m5_snap = @import("paged_kv/m5_snapshot.zig");
const nvme_tier = @import("intel/nvme_expert_tier.zig");

pub const DIM = m5_sw.DIM;
pub const NUM_STREAMS = m5_sw.NUM_STREAMS;
pub const VOCAB = m5_sw.VOCAB;
pub const GDP_NH = m5_sw.GDP_NH;
pub const GDP_DK = m5_sw.GDP_DK;
pub const GDP_DV = m5_sw.GDP_DV;
pub const GDP_Q_DIM = m5_sw.GDP_Q_DIM;
pub const GDP_K_DIM = m5_sw.GDP_K_DIM;
pub const GDP_V_DIM = m5_sw.GDP_V_DIM;
pub const MQA_KV_DIM = m5_sw.MQA_KV_DIM;
pub const DSA_HD = m5_sw.DSA_HD;
pub const DSA_TOPK = m5_sw.DSA_TOPK;
pub const MOE_NUM_EXPERTS = m5_sw.MOE_NUM_EXPERTS;
pub const MOE_TOP_K = m5_sw.MOE_TOP_K;
pub const MAX_LAYER_ENTRIES = m5_sw.MAX_LAYER_ENTRIES;
pub const MAX_GDP_LAYERS = m5_sw.MAX_GDP_LAYERS;
pub const MAX_MQA_LAYERS = m5_sw.MAX_MQA_LAYERS;
pub const MAX_MOE_LAYERS = m5_sw.MAX_MOE_LAYERS;
pub const MAX_BATCH = mw.MAX_BATCH;
pub const MAX_SUPPORTED_CTX = mw.MAX_SUPPORTED_CTX;

pub const VerifyDraftResult = m5_common.VerifyDraftResult;
pub const VerifyS4Result = q4c.VerifyS4Result;
pub const MtpPrefillResult = m5_common.MtpPrefillResult;
pub const StepTiming = m5_common.StepTiming;
pub const S4NextAction = q4c.S4NextAction;
pub const AgxPrefixSnapshot = m5_snap.AgxPrefixSnapshot;

const monotonicNs = xe_common.monotonicNs;
const clflushRange = xe_common.clflushRange;
pub const ScratchLayout = m5_snap_xe.ScratchLayout;
pub const IoLayout = m5_snap_xe.IoLayout;

const STEP_TIMEOUT_NS: u64 = 7 * std.time.ns_per_s;
const PREFILL_TIMEOUT_NS: u64 = 7 * std.time.ns_per_s;
const SAFE_PREFILL_CHUNK: usize = 64; // Bounded per-submit CCS window (< 1 s target vs 5 s kernel timeout)

pub const InitOptions = struct {
    max_ctx: u32 = 8192,
    fp8_dense: bool = true,
    use_mtp: bool = false,
    tako_cache_path: ?[]const u8 = null,
    verify_crc: bool = false,
};

pub const Mistral5Xe = struct {
    allocator: std.mem.Allocator,
    dev: *xe_dev.XeDevice,
    kmod: replay.XeKernelModule,
    kernels: m5_abi.M5XeKernels,
    wstore: mw.XeM5WeightStore,

    embed_tokens: u64 = 0,
    output_norm: u64 = 0,
    readout_read: m5_sw.WideReadCoeff = .{},
    lm_head: m5_sw.DenseLinear = .{},
    layers: [MAX_LAYER_ENTRIES]m5_sw.LayerWeights = undefined,
    num_entries: usize = 0,
    num_gdp: usize = 0,
    num_mqa: usize = 0,
    num_moe: usize = 0,
    mtp: ?mw.XeMtpWeights = null,

    sl: ScratchLayout,
    scratch_buf: xe_dev.XeBuffer,
    io_layout: IoLayout,
    io_buf: xe_dev.XeBuffer,

    gdp_param_buf: xe_dev.XeBuffer = .{},
    gdp_state_buf: xe_dev.XeBuffer = .{},
    gdp_state_bytes: u64 = 0,
    gdp_conv_bytes: u64 = 0,
    gdp_caches: [MAX_GDP_LAYERS]m5_sw.GdpCachePtrs = undefined,
    gdp_alt_caches: [MAX_GDP_LAYERS]m5_sw.GdpCachePtrs = undefined,
    mqa_kv_buf: xe_dev.XeBuffer = .{},
    mqa_caches: [MAX_MQA_LAYERS]m5_sw.MqaCachePtrs = undefined,

    max_ctx: u32 = 8192,
    pos: u32 = 0,
    mtp_pos: u32 = 0,
    mtp_ready: bool = false,
    mtp_verify_pending: bool = false,
    mtp_pending_pos0: u32 = 0,
    s4_verify_pending: bool = false,
    s4_pending_pos0: u32 = 0,
    s4_pending_toks: [4]u32 = .{0} ** 4,
    gdp_state_bank: u1 = 0,
    cand_delta: f32 = 0.0,
    last_max_logit: f32 = 0.0,
    logits_valid: bool = false,
    poisoned: bool = false,

    s1_graphs: [2][2]?replay.XeReplayGraph = .{.{ null, null }} ** 2,
    s2_graphs: [2][2]?replay.XeReplayGraph = .{.{ null, null }} ** 2,
    s4_graphs: [2][2]?replay.XeReplayGraph = .{.{ null, null }} ** 2,

    /// Load Mistral 5 Nano 95B-A7B checkpoint into Xe3 UMA (Full-UMA when >= 54 GiB admitted,
    /// or Desktop-Safe NVMe-tiered via `NvmeExpertTier` on 32 GiB laptops).
    pub fn init(allocator: std.mem.Allocator, dev: *xe_dev.XeDevice, model_dir: []const u8, opts: InitOptions) !Mistral5Xe {
        const params_path = try std.fmt.allocPrint(allocator, "{s}/params.json", .{model_dir});
        defer allocator.free(params_path);
        const params_bytes = try weights_mod.readAllFileLinux(allocator, params_path);
        defer allocator.free(params_bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, params_bytes, .{});
        defer parsed.deinit();
        const root_obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidHybridPattern,
        };
        const pattern = switch (root_obj.get("hybrid_layer_pattern") orelse return error.MissingHybridPattern) {
            .string => |s| s,
            else => return error.InvalidHybridPattern,
        };

        var descs: [MAX_LAYER_ENTRIES]m5_common.LayerDesc = undefined;
        var moe_st_ids: [MAX_MOE_LAYERS]u32 = undefined;
        const counts = try m5_common.parseHybridPattern(pattern, &descs, &moe_st_ids);
        if (counts.num_gdp > MAX_GDP_LAYERS or counts.num_mqa > MAX_MQA_LAYERS or counts.num_moe > MAX_MOE_LAYERS) {
            return error.UnsupportedLayerCounts;
        }

        const idx_path = try std.fmt.allocPrint(allocator, "{s}/consolidated.safetensors.index.json", .{model_dir});
        defer allocator.free(idx_path);
        const idx_bytes = try weights_mod.readAllFileLinux(allocator, idx_path);
        defer allocator.free(idx_bytes);
        const idx_parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
        defer idx_parsed.deinit();
        const idx_root = switch (idx_parsed.value) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };
        const wmap = switch (idx_root.get("weight_map") orelse return error.InvalidModelIndex) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };
        const load_mtp = opts.use_mtp and wmap.contains("mtp_linear.weight") and wmap.contains("mtp_layers.0.experts.0.w1.weight");

        var kmod = try replay.XeKernelModule.load(dev, m5_abi.MISTRAL5_XE3_XEBIN);
        errdefer kmod.deinit(dev);
        const kernels = try m5_abi.M5XeKernels.bind(&kmod);

        const max_ctx = @min(opts.max_ctx, MAX_SUPPORTED_CTX);
        const sl = ScratchLayout.build(max_ctx);
        const io_layout = IoLayout.build();

        const gdp_state_per_layer: u64 = @as(u64, GDP_NH) * GDP_DV * GDP_DK * 4;
        const gdp_conv_per_layer: u64 = @as(u64, GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM) * 3 * 4;
        const gdp_state_bytes: u64 = @as(u64, counts.num_gdp) * gdp_state_per_layer;
        const gdp_conv_bytes: u64 = @as(u64, counts.num_gdp) * gdp_conv_per_layer;
        const gdp_total_bytes: u64 = std.mem.alignForward(u64, 2 * (gdp_state_bytes + gdp_conv_bytes), 4096);
        const mqa_kv_bytes: u64 = std.mem.alignForward(u64, @as(u64, counts.num_mqa) * @as(u64, max_ctx) * (MQA_KV_DIM * 4 + DSA_HD * 2), 4096);
        const gdp_param_bytes: u64 = std.mem.alignForward(u64, @max(@as(u64, 4096), @as(u64, counts.num_gdp) * 48 * 4), 4096);

        const dyn_reserve = sl.total_bytes + io_layout.total_bytes + gdp_total_bytes + mqa_kv_bytes + gdp_param_bytes + 64 * 1024 * 1024;

        var scratch_buf = try dev.allocBuffer(sl.total_bytes, .{ .writeback = true, .gpu_writable = true });
        errdefer dev.freeBuffer(&scratch_buf) catch {};
        @memset(scratch_buf.hostSlice().?, 0);

        var io_buf = try dev.allocBuffer(io_layout.total_bytes, .{ .writeback = true, .gpu_writable = true });
        errdefer dev.freeBuffer(&io_buf) catch {};
        @memset(io_buf.hostSlice().?, 0);

        var gdp_param_buf = try dev.allocBuffer(gdp_param_bytes, .{ .writeback = true, .gpu_writable = false });
        errdefer dev.freeBuffer(&gdp_param_buf) catch {};
        @memset(gdp_param_buf.hostSlice().?, 0);

        var gdp_state_buf = try dev.allocBuffer(@max(@as(u64, 4096), gdp_total_bytes), .{ .writeback = true, .gpu_writable = true });
        errdefer dev.freeBuffer(&gdp_state_buf) catch {};
        @memset(gdp_state_buf.hostSlice().?, 0);

        var mqa_kv_buf = try dev.allocBuffer(@max(@as(u64, 4096), mqa_kv_bytes), .{ .writeback = true, .gpu_writable = true });
        errdefer dev.freeBuffer(&mqa_kv_buf) catch {};
        @memset(mqa_kv_buf.hostSlice().?, 0);

        clflushRange(scratch_buf.hostSlice().?.ptr, @intCast(scratch_buf.size));
        clflushRange(io_buf.hostSlice().?.ptr, @intCast(io_buf.size));
        clflushRange(gdp_state_buf.hostSlice().?.ptr, @intCast(gdp_state_buf.size));
        clflushRange(mqa_kv_buf.hostSlice().?.ptr, @intCast(mqa_kv_buf.size));
        capabilities.cpuStoreFence();

        var auto_cache_buf: ?[]u8 = null;
        defer if (auto_cache_buf) |b| allocator.free(b);
        var effective_cache_path = opts.tako_cache_path;
        if (effective_cache_path == null) {
            const candidate = try std.fmt.allocPrint(allocator, "{s}/experts_m5.tako", .{model_dir});
            var path_z_buf: [std.fs.max_path_bytes]u8 = undefined;
            if (candidate.len < path_z_buf.len) {
                @memcpy(path_z_buf[0..candidate.len], candidate);
                path_z_buf[candidate.len] = 0;
                const fd_rc = std.os.linux.open(@ptrCast(path_z_buf[0..candidate.len :0].ptr), .{ .ACCMODE = .RDONLY }, 0);
                if (std.os.linux.errno(fd_rc) == .SUCCESS) {
                    _ = std.os.linux.close(@intCast(fd_rc));
                    auto_cache_buf = candidate;
                    effective_cache_path = candidate;
                } else {
                    allocator.free(candidate);
                }
            } else {
                allocator.free(candidate);
            }
        }

        var loaded = try mw.loadAllWeights(
            allocator,
            dev,
            model_dir,
            wmap,
            &descs,
            &moe_st_ids,
            counts,
            max_ctx,
            opts.fp8_dense,
            load_mtp,
            effective_cache_path,
            opts.verify_crc,
            dyn_reserve,
            &gdp_param_buf,
            &gdp_state_buf,
            &mqa_kv_buf,
        );
        errdefer {
            if (loaded.mtp) |*m| {
                if (m.kv_slab.handle != 0) dev.freeBuffer(&m.kv_slab) catch {};
                if (m.expert_slab.handle != 0) dev.freeBuffer(&m.expert_slab) catch {};
                if (m.logits_buf.handle != 0) dev.freeBuffer(&m.logits_buf) catch {};
            }
            loaded.wstore.deinit();
        }

        std.debug.print("mistral5_xe: loaded ({s}, entries={d}, gdp={d}, mqa={d}, moe={d}, weights={d} MiB, hot_slots={d}, max_ctx={d}, mtp={})\n", .{
            if (loaded.wstore.isFullUma()) "Full-UMA" else "NVMe-Tiered",
            counts.num_layers,
            counts.num_gdp,
            counts.num_mqa,
            counts.num_moe,
            loaded.wstore.totalBytes() / (1024 * 1024),
            loaded.wstore.residency.hot_expert_slots,
            max_ctx,
            loaded.mtp != null,
        });

        return .{
            .allocator = allocator,
            .dev = dev,
            .kmod = kmod,
            .kernels = kernels,
            .wstore = loaded.wstore,
            .embed_tokens = loaded.tok_embeddings,
            .output_norm = loaded.output_norm,
            .readout_read = loaded.readout_read,
            .lm_head = loaded.lm_head,
            .layers = loaded.layers,
            .num_entries = counts.num_layers,
            .num_gdp = counts.num_gdp,
            .num_mqa = counts.num_mqa,
            .num_moe = counts.num_moe,
            .mtp = loaded.mtp,
            .sl = sl,
            .scratch_buf = scratch_buf,
            .io_layout = io_layout,
            .io_buf = io_buf,
            .gdp_param_buf = gdp_param_buf,
            .gdp_state_buf = gdp_state_buf,
            .gdp_state_bytes = gdp_state_bytes,
            .gdp_conv_bytes = gdp_conv_bytes,
            .gdp_caches = loaded.gdp_caches,
            .gdp_alt_caches = loaded.gdp_alt_caches,
            .mqa_kv_buf = mqa_kv_buf,
            .mqa_caches = loaded.mqa_caches,
            .max_ctx = max_ctx,
        };
    }

    pub inline fn dAddr(self: *const Mistral5Xe, off: u64) u64 {
        return self.scratch_buf.gpu_va + off;
    }
    pub inline fn ioAddr(self: *const Mistral5Xe, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }

    pub const recordForwardFull = m5_graphs.recordForwardFull;
    pub const emitLayerPreMoe = m5_graphs.emitLayerPreMoe;
    pub const emitRoutedMoe = m5_graphs.emitRoutedMoe;
    pub const emitForwardHead = m5_graphs.emitForwardHead;

    pub fn deinitChecked(self: *Mistral5Xe) !void {
        if (self.dev.quarantined) return error.DeviceQuarantined;
        for (0..2) |b| {
            for (0..2) |sp| {
                if (self.s1_graphs[b][sp]) |*g| {
                    g.deinit(self.dev);
                    self.s1_graphs[b][sp] = null;
                }
                if (self.s2_graphs[b][sp]) |*g| {
                    g.deinit(self.dev);
                    self.s2_graphs[b][sp] = null;
                }
                if (self.s4_graphs[b][sp]) |*g| {
                    g.deinit(self.dev);
                    self.s4_graphs[b][sp] = null;
                }
            }
        }
        if (self.mtp) |*m| {
            if (m.kv_slab.handle != 0) try self.dev.freeBuffer(&m.kv_slab);
            if (m.expert_slab.handle != 0) try self.dev.freeBuffer(&m.expert_slab);
            if (m.logits_buf.handle != 0) try self.dev.freeBuffer(&m.logits_buf);
            self.mtp = null;
        }
        if (self.mqa_kv_buf.handle != 0) try self.dev.freeBuffer(&self.mqa_kv_buf);
        if (self.gdp_state_buf.handle != 0) try self.dev.freeBuffer(&self.gdp_state_buf);
        if (self.gdp_param_buf.handle != 0) try self.dev.freeBuffer(&self.gdp_param_buf);
        if (self.io_buf.handle != 0) try self.dev.freeBuffer(&self.io_buf);
        if (self.scratch_buf.handle != 0) try self.dev.freeBuffer(&self.scratch_buf);
        self.wstore.deinit();
        self.kmod.deinit(self.dev);
    }

    pub fn deinit(self: *Mistral5Xe) void {
        self.deinitChecked() catch {};
    }

    pub fn isDeviceFaulted(self: *const Mistral5Xe) bool {
        return self.dev.quarantined;
    }

    pub fn canVerifyS4(self: *const Mistral5Xe) bool {
        return !self.poisoned and !self.dev.quarantined and self.wstore.isFullUma();
    }

    pub fn setCandDelta(self: *Mistral5Xe, delta: f32) void {
        if (self.dev.quarantined or self.poisoned) return;
        self.cand_delta = delta;
        if (self.io_buf.hostSlice()) |s| {
            @as(*f32, @ptrCast(@alignCast(s.ptr + @as(usize, @intCast(self.io_layout.cand_delta))))).* = delta;
            capabilities.cpuStoreFence();
        }
    }

    pub fn setLmForceFull(self: *Mistral5Xe, force: bool) void {
        _ = self;
        _ = force;
    }

    pub fn resetCache(self: *Mistral5Xe) !void {
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.gdp_state_buf.hostSlice()) |s| {
            @memset(s, 0);
            clflushRange(s.ptr, s.len);
        }
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.mtp_verify_pending = false;
        self.s4_verify_pending = false;
        self.gdp_state_bank = 0;
        self.logits_valid = false;
        self.poisoned = false;
        capabilities.cpuStoreFence();
    }

    pub fn scrubSessionMemoryChecked(self: *Mistral5Xe) !void {
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.scratch_buf.hostSlice()) |s| {
            std.crypto.secureZero(u8, s);
            clflushRange(s.ptr, s.len);
        }
        if (self.io_buf.hostSlice()) |s| {
            std.crypto.secureZero(u8, s);
            clflushRange(s.ptr, s.len);
        }
        if (self.gdp_state_buf.hostSlice()) |s| {
            std.crypto.secureZero(u8, s);
            clflushRange(s.ptr, s.len);
        }
        if (self.mqa_kv_buf.hostSlice()) |s| {
            std.crypto.secureZero(u8, s);
            clflushRange(s.ptr, s.len);
        }
        try self.resetCache();
        self.setCandDelta(self.cand_delta);
        if (self.io_buf.hostSlice()) |s| clflushRange(s.ptr, s.len);
        capabilities.cpuStoreFence();
    }

    pub fn stageTokensAndPos(self: *Mistral5Xe, tokens: []const u32, pos0: u32) void {
        const io = self.io_buf.hostSlice().?.ptr;
        const dst: [*]u32 = @ptrCast(@alignCast(io + @as(usize, @intCast(self.io_layout.tok_ids))));
        for (tokens, 0..) |t, i| dst[i] = t;
        @as(*u32, @ptrCast(@alignCast(io + @as(usize, @intCast(self.io_layout.pos_ctrl))))).* = pos0;
        clflushRange(io + @as(usize, @intCast(self.io_layout.tok_ids)), tokens.len * 4);
        clflushRange(io + @as(usize, @intCast(self.io_layout.pos_ctrl)), 64);
        capabilities.cpuStoreFence();
    }

    /// Execute a layer-segmented forward pass when running in NVMe-Tiered Desktop-Safe mode
    /// (stages only active MXFP4 experts per MoE layer via `NvmeExpertTier.acquireBatch` into `hot_cache_bo`).
    fn executeTieredForward(
        self: *Mistral5Xe,
        S: u32,
        num_logits: u32,
        need_sparse: bool,
        bank: u1,
        spec_s4: bool,
        timeout_ns: u64,
    ) !u32 {
        const nv = &(self.wstore.nvme orelse return error.MissingNvmeTier);
        const pos_va = self.ioAddr(self.io_layout.pos_ctrl);
        const sc_base = self.scratch_buf.hostSlice().?.ptr;
        const idx_ptr: [*]const u32 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.moe_idx))));
        const stg_ptr: [*]u32 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.moe_staged_idx))));
        const n_pairs: usize = @as(usize, S) * MOE_TOP_K;

        var total_disp: u32 = 0;
        var g = replay.XeReplayGraph.init(self.allocator);
        defer g.deinit(self.dev);

        try g.add(self.kernels.embed_wide, .{ S, 1, 1 }, m5_glsl.EmbedWideArgs{
            .w_addr = self.embed_tokens,
            .out_bf16 = self.dAddr(self.sl.streams),
            .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
            .tok_id = 0,
            .dim = DIM,
            .vocab_size = VOCAB,
            .tile_count = NUM_STREAMS,
        }, .compute);

        for (0..self.num_entries) |ei| {
            const lw = &self.layers[ei];
            try self.emitLayerPreMoe(&g, lw, S, pos_va, need_sparse, 32, bank, spec_s4);
            if (lw.desc.kind != .gdp_moe and lw.desc.kind != .mqa_moe) continue;

            // Flush accumulated pre-MoE dispatches so router `moe_idx` is ready on host
            try g.compile(self.dev);
            try g.submitAndWait(self.dev, timeout_ns);
            total_disp += @intCast(g.numDispatches());
            g.deinit(self.dev);
            g = replay.XeReplayGraph.init(self.allocator);

            clflushRange(@ptrCast(idx_ptr), n_pairs * 4);
            var uniq_exps: [MOE_NUM_EXPERTS]u32 = undefined;
            var uniq_slots: [MOE_NUM_EXPERTS]u32 = undefined;
            var exp_pos = [_]i16{-1} ** MOE_NUM_EXPERTS;
            var uniq_cnt: usize = 0;
            for (0..n_pairs) |pi| {
                const e = idx_ptr[pi];
                if (e >= MOE_NUM_EXPERTS) return error.InvalidModelOutput;
                if (exp_pos[e] < 0) {
                    exp_pos[e] = @intCast(uniq_cnt);
                    uniq_exps[uniq_cnt] = e;
                    uniq_cnt += 1;
                }
            }
            try nv.acquireBatch(@intCast(lw.desc.moe_idx), uniq_exps[0..uniq_cnt], uniq_slots[0..uniq_cnt]);
            defer nv.releaseSlots(uniq_slots[0..uniq_cnt]);

            for (0..n_pairs) |pi| {
                const u_idx: usize = @intCast(exp_pos[idx_ptr[pi]]);
                stg_ptr[pi] = uniq_slots[u_idx];
            }
            clflushRange(@ptrCast(stg_ptr), n_pairs * 4);
            capabilities.cpuStoreFence();

            try self.emitRoutedMoe(&g, self.wstore.hot_cache_bo.gpu_va, self.dAddr(self.sl.moe_staged_idx), self.dAddr(self.sl.moe_w), lw.moe.routed_norm, lw.moe.up_proj, S);
            try m5_graphs.emitWideWrite(self, &g, S, self.dAddr(self.sl.sh_out), self.dAddr(self.sl.routed_out), lw.ffn_write, true);
            try g.compile(self.dev);
            try g.submitAndWait(self.dev, timeout_ns);
            total_disp += @intCast(g.numDispatches());
            g.deinit(self.dev);
            g = replay.XeReplayGraph.init(self.allocator);
        }

        if (num_logits > 0) {
            try self.emitForwardHead(&g, S, num_logits);
        }
        if (g.numDispatches() > 0) {
            try g.compile(self.dev);
            try g.submitAndWait(self.dev, timeout_ns);
            total_disp += @intCast(g.numDispatches());
        }
        return total_disp;
    }

    /// Execute one token step (Full-UMA single-submit or NVMe-tiered layer-segmented!).
    pub fn stepOne(self: *Mistral5Xe, tok: u32) !MtpPrefillResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (tok >= VOCAB) return error.InvalidTokenId;
        if (self.pos >= self.max_ctx) return error.ContextFull;

        errdefer self.poisoned = true;
        self.stageTokensAndPos(&.{tok}, self.pos);
        const sp: usize = if (self.pos >= DSA_TOPK) 1 else 0;
        const bank = self.gdp_state_bank;
        var disp: u32 = 0;
        if (self.wstore.isFullUma()) {
            if (self.s1_graphs[bank][sp] == null) {
                var g = replay.XeReplayGraph.init(self.allocator);
                errdefer g.deinit(self.dev);
                try self.recordForwardFull(&g, 1, 1, sp == 1, 32, bank, false);
                try g.compile(self.dev);
                self.s1_graphs[bank][sp] = g;
            }
            var g = &self.s1_graphs[bank][sp].?;
            try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            disp = @intCast(g.numDispatches());
        } else {
            disp = try self.executeTieredForward(1, 1, sp == 1, bank, false, STEP_TIMEOUT_NS);
        }

        const io = self.io_buf.hostSlice().?.ptr;
        clflushRange(io + @as(usize, @intCast(self.io_layout.out_tok)), 64);
        clflushRange(io + @as(usize, @intCast(self.io_layout.out_val)), 64);
        const next_tok = @as(*const u32, @ptrCast(@alignCast(io + @as(usize, @intCast(self.io_layout.out_tok))))).*;
        const max_logit = @as(*const f32, @ptrCast(@alignCast(io + @as(usize, @intCast(self.io_layout.out_val))))).*;
        if (next_tok >= VOCAB or !std.math.isFinite(max_logit)) return error.InvalidModelOutput;
        self.pos += 1;
        self.last_max_logit = max_logit;
        self.logits_valid = true;
        return .{ .next_tok = next_tok, .max_logit = max_logit, .dispatches = disp };
    }

    pub fn prefillBatch(self: *Mistral5Xe, tokens: []const u32, compute_head: bool) !MtpPrefillResult {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextFull;
        for (tokens) |t| if (t >= VOCAB) return error.InvalidTokenId;

        errdefer self.poisoned = true;
        var res: MtpPrefillResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
        var off: usize = 0;
        while (off < tokens.len) {
            var seg_rem = tokens.len - off;
            if (self.pos < DSA_TOPK and self.pos + seg_rem > DSA_TOPK) seg_rem = DSA_TOPK - self.pos;
            const chunk_len = @min(seg_rem, SAFE_PREFILL_CHUNK);
            const is_last = (off + chunk_len == tokens.len);
            const S: u32 = @intCast(chunk_len);
            self.stageTokensAndPos(tokens[off .. off + chunk_len], self.pos);
            const need_sparse = (self.pos + S > DSA_TOPK);
            if (self.wstore.isFullUma()) {
                var g = replay.XeReplayGraph.init(self.allocator);
                defer g.deinit(self.dev);
                try self.recordForwardFull(&g, S, if (is_last and compute_head) 1 else 0, need_sparse, 32, self.gdp_state_bank, false);
                try g.compile(self.dev);
                try g.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                res.dispatches = @intCast(g.numDispatches());
            } else {
                res.dispatches = try self.executeTieredForward(S, if (is_last and compute_head) 1 else 0, need_sparse, self.gdp_state_bank, false, PREFILL_TIMEOUT_NS);
            }
            self.pos += S;
            off += chunk_len;
        }
        if (compute_head) {
            const io = self.io_buf.hostSlice().?.ptr;
            clflushRange(io + @as(usize, @intCast(self.io_layout.out_tok)), 64);
            clflushRange(io + @as(usize, @intCast(self.io_layout.out_val)), 64);
            res.next_tok = @as(*const u32, @ptrCast(@alignCast(io + @as(usize, @intCast(self.io_layout.out_tok))))).*;
            res.max_logit = @as(*const f32, @ptrCast(@alignCast(io + @as(usize, @intCast(self.io_layout.out_val))))).*;
            if (res.next_tok >= VOCAB or !std.math.isFinite(res.max_logit)) return error.InvalidModelOutput;
            self.last_max_logit = res.max_logit;
            self.logits_valid = true;
        }
        return res;
    }

    pub fn lastMaxLogit(self: *const Mistral5Xe) f32 {
        return self.last_max_logit;
    }

    pub fn forwardBatch(
        self: *Mistral5Xe,
        tokens: []const u32,
        compute_logits: bool,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        const t0 = monotonicNs();
        const r = if (tokens.len == 1 and compute_logits)
            try self.stepOne(tokens[0])
        else
            try self.prefillBatch(tokens, compute_logits);
        var tok = r.next_tok;
        if (compute_logits) {
            if (samp_cfg) |sc| {
                if (!sc.isGreedy()) {
                    const dist = try self.buildDistForSlot(0, sc, seen_counts);
                    if (rng) |rr| tok = dist.sample(rr);
                }
            }
        }
        return .{ .token_id = tok, .elapsed_ns = monotonicNs() -| t0, .pos_after = self.pos };
    }

    pub fn prefillTokens(
        self: *Mistral5Xe,
        tokens: []const u32,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        return self.forwardBatch(tokens, true, samp_cfg, rng, seen_counts);
    }

    pub fn decodeOne(
        self: *Mistral5Xe,
        token: u32,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        return self.forwardBatch(&.{token}, true, samp_cfg, rng, seen_counts);
    }

    pub fn prefillForMtp(self: *Mistral5Xe, tokens: []const u32) !MtpPrefillResult {
        return self.prefillBatch(tokens, true);
    }

    pub fn prefillForMtpChunk(self: *Mistral5Xe, tokens: []const u32, compute_logits: bool, next_tok_hint: ?u32) !MtpPrefillResult {
        _ = next_tok_hint;
        return self.prefillBatch(tokens, compute_logits);
    }

    pub fn mtpDraftInitial(self: *Mistral5Xe, anchor: u32) !u32 {
        _ = self;
        _ = anchor;
        return error.MtpNotLoaded;
    }

    pub fn stepVerifyAndDraft(self: *Mistral5Xe, anchor: u32, draft: u32) !VerifyDraftResult {
        _ = self;
        _ = anchor;
        _ = draft;
        return error.MtpNotLoaded;
    }

    pub fn commitFastAccept(self: *Mistral5Xe, pos0: u32) void {
        _ = self;
        _ = pos0;
    }

    pub fn mtpRollbackAndDraft(self: *Mistral5Xe, pos0: u32, bonus_tok: u32, draft_next: bool) !u32 {
        _ = self;
        _ = pos0;
        _ = bonus_tok;
        _ = draft_next;
        return error.MtpNotLoaded;
    }

    pub fn mtpRedraftSlot1(self: *Mistral5Xe, mtp_pos_target: u32, sampled_tok1: u32) !u32 {
        _ = self;
        _ = mtp_pos_target;
        _ = sampled_tok1;
        return error.MtpNotLoaded;
    }

    pub fn rewindToTail(self: *Mistral5Xe) void {
        _ = self;
    }

    pub fn ensurePrimedForS4(self: *Mistral5Xe, anchor: u32) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (anchor >= VOCAB) return error.InvalidTokenId;
        if (!self.canVerifyS4()) return error.UnsupportedOperation;
    }

    pub fn stepVerifyS4(self: *Mistral5Xe, anchor: u32, drafts: [3]u32) !VerifyS4Result {
        const toks = [4]u32{ anchor, drafts[0], drafts[1], drafts[2] };
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.pos + 4 > self.max_ctx) return error.ContextFull;
        for (toks) |t| if (t >= VOCAB) return error.InvalidTokenId;

        errdefer self.poisoned = true;
        self.stageTokensAndPos(&toks, self.pos);
        const sp: usize = if (self.pos + 4 > DSA_TOPK) 1 else 0;
        const bank = self.gdp_state_bank;
        var disp: u32 = 0;
        if (self.wstore.isFullUma()) {
            if (self.s4_graphs[bank][sp] == null) {
                var g = replay.XeReplayGraph.init(self.allocator);
                errdefer g.deinit(self.dev);
                try self.recordForwardFull(&g, 4, 4, sp == 1, 32, bank, true);
                try g.compile(self.dev);
                self.s4_graphs[bank][sp] = g;
            }
            var g = &self.s4_graphs[bank][sp].?;
            try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            disp = @intCast(g.numDispatches());
        } else {
            disp = try self.executeTieredForward(4, 4, sp == 1, bank, true, STEP_TIMEOUT_NS);
        }
        const io = self.io_buf.hostSlice().?.ptr;
        clflushRange(io + @as(usize, @intCast(self.io_layout.out_tok)), 64);
        clflushRange(io + @as(usize, @intCast(self.io_layout.out_val)), 64);
        const out_tok: [*]const u32 = @ptrCast(@alignCast(io + @as(usize, @intCast(self.io_layout.out_tok))));
        const out_val: [*]const f32 = @ptrCast(@alignCast(io + @as(usize, @intCast(self.io_layout.out_val))));
        var out_t: [4]u32 = undefined;
        var out_v: [4]f32 = undefined;
        for (0..4) |i| {
            if (out_tok[i] >= VOCAB or !std.math.isFinite(out_val[i])) return error.InvalidModelOutput;
            out_t[i] = out_tok[i];
            out_v[i] = out_val[i];
        }
        self.s4_verify_pending = true;
        self.s4_pending_pos0 = self.pos;
        self.s4_pending_toks = toks;
        self.last_max_logit = out_v[0];
        self.logits_valid = true;
        return .{ .toks = out_t, .logits = out_v, .dispatches = disp };
    }

    pub fn commitS4(
        self: *Mistral5Xe,
        pos0: u32,
        accepted_k: u32,
        obs_toks: []const u32,
        bonus_tok: u32,
        next_action: S4NextAction,
    ) !u32 {
        _ = bonus_tok;
        if (next_action == .draft1) return error.MtpNotLoaded;
        if (!self.s4_verify_pending or pos0 != self.s4_pending_pos0 or accepted_k < 1 or accepted_k > 4) {
            self.poisoned = true;
            return error.InvalidS4Commit;
        }
        const obs_cnt: u32 = accepted_k - 1;
        if (obs_toks.len != obs_cnt) {
            self.poisoned = true;
            return error.InvalidS4Commit;
        }
        self.s4_verify_pending = false;
        if (accepted_k == 4) {
            self.gdp_state_bank ^= 1;
            self.pos = pos0 + 4;
        } else {
            // Alternate bank holds post-4-token recurrent state; current bank still holds exact
            // pre-verification state at `pos0`. Replay the `accepted_k` committed tokens (`1..3`)
            // into the current bank so GDP/conv recurrent state matches `pos0 + accepted_k`!
            const accepted = self.s4_pending_toks[0..@as(usize, accepted_k)];
            _ = try self.prefillBatch(accepted, false);
        }
        return 0;
    }

    pub const captureAgxPrefixSnapshot = m5_snap_xe.captureAgxPrefixSnapshot;
    pub const restoreAgxPrefixSnapshot = m5_snap_xe.restoreAgxPrefixSnapshot;

    pub fn buildDistForSlot(
        self: *Mistral5Xe,
        slot: usize,
        cfg: sampler.SampleConfig,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !sampler.FilteredDist {
        if (slot >= 4) return error.InvalidLogitSlot;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        const sc_base = self.scratch_buf.hostSlice().?.ptr;
        const off: usize = @as(usize, @intCast(self.sl.logits_f32)) + slot * @as(usize, VOCAB) * 4;
        clflushRange(sc_base + off, @as(usize, VOCAB) * 4);
        const logits: [*]const f32 = @ptrCast(@alignCast(sc_base + off));
        return sampler.buildFilteredDistF32(logits[0..VOCAB], cfg, seen_counts);
    }
};

// ---------------------------------------------------------------------------
// Offline ScratchLayout & Wyhash dispatch-stream digest lock (S=1, S=2, S=4, S=64)
// ---------------------------------------------------------------------------

test "Mistral5Xe offline ScratchLayout, IoLayout & Wyhash dispatch-stream digest lock (S=1, S=2, S=4, S=64)" {
    const alloc = std.testing.allocator;
    const xebin = @import("../hal/intel/xebin.zig");
    const sl = ScratchLayout.build(8192);
    const io = IoLayout.build();
    try std.testing.expect(sl.total_bytes > 64 * 1024 * 1024 and sl.total_bytes < 512 * 1024 * 1024);
    try std.testing.expect(io.total_bytes >= 64 * 1024 and io.total_bytes < 256 * 1024);

    const parsed = try xebin.ParsedXebin.parse(m5_abi.MISTRAL5_XE3_XEBIN);
    const fake_mod = replay.XeKernelModule{ .parsed = parsed, .base_ksp = 0x1000 };
    const kernels = try m5_abi.M5XeKernels.bind(&fake_mod);

    var fake: Mistral5Xe = undefined;
    fake.allocator = alloc;
    fake.kernels = kernels;
    fake.sl = sl;
    fake.io_layout = io;
    fake.scratch_buf = .{ .gpu_va = 0x4_1000_0000, .size = sl.total_bytes };
    fake.io_buf = .{ .gpu_va = 0x4_3000_0000, .size = io.total_bytes };
    fake.max_ctx = 8192;
    fake.embed_tokens = 0x4_4000_0000;
    fake.output_norm = 0x4_4100_0000;
    fake.readout_read = .{ .r = .{ 1.0, 0.0, 0.0 } };
    fake.lm_head = .{ .addr = 0x4_4200_0000, .scale_addr = 0 };

    // Construct a representative 4-entry hybrid schedule: dense_ffn, gdp_moe, mqa_moe, gdp_moe
    fake.num_entries = 4;
    fake.num_gdp = 2;
    fake.num_mqa = 1;
    fake.num_moe = 3;
    for (0..2) |gi| {
        const gb: u64 = 0x4_5000_0000 + @as(u64, gi) * 0x100_0000;
        fake.gdp_caches[gi] = .{ .state_va = gb, .q_conv_va = gb + 0x400000, .k_conv_va = gb + 0x500000, .v_conv_va = gb + 0x600000 };
        fake.gdp_alt_caches[gi] = .{ .state_va = gb + 0x800000, .q_conv_va = gb + 0xC00000, .k_conv_va = gb + 0xD00000, .v_conv_va = gb + 0xE00000 };
    }
    fake.mqa_caches[0] = .{ .k_va = 0x4_6000_0000, .v_va = 0x4_6200_0000, .k_idx_va = 0x4_6400_0000 };

    const kinds = [_]m5_common.LayerKind{ .dense_ffn_only, .gdp_moe, .mqa_moe, .gdp_moe };
    var gi: usize = 0;
    var mi: usize = 0;
    var ei_moe: usize = 0;
    for (0..4) |i| {
        const lb: u64 = 0x4_7000_0000 + @as(u64, i) * 0x100_0000;
        const lw: m5_sw.LayerWeights = .{
            .desc = .{
                .st_layer = @intCast(i),
                .kind = kinds[i],
                .gdp_idx = if (kinds[i] == .gdp_moe) @intCast(gi) else -1,
                .mqa_idx = if (kinds[i] == .mqa_moe) @intCast(mi) else -1,
                .moe_idx = if (kinds[i] != .dense_ffn_only) @intCast(ei_moe) else -1,
            },
            .attn_norm = lb + 0x1000,
            .attn_read = .{ .r = .{ 1, 0, 0 } },
            .attn_write = .{ .w = .{ 1, 0, 0 }, .ret = .{ 1, 1, 1 } },
            .ffn_norm = lb + 0x2000,
            .ffn_read = .{ .r = .{ 1, 0, 0 } },
            .ffn_write = .{ .w = .{ 1, 0, 0 }, .ret = .{ 1, 1, 1 } },
            .dense_ffn = .{
                .w1 = .{ .addr = lb + 0x3000, .scale_addr = lb + 0x4000 },
                .w2 = .{ .addr = lb + 0x5000, .scale_addr = lb + 0x6000 },
            },
            .gdp = .{
                .wq = .{ .addr = lb + 0x10000, .scale_addr = lb + 0x11000 },
                .wk = .{ .addr = lb + 0x12000, .scale_addr = lb + 0x13000 },
                .wv = .{ .addr = lb + 0x14000, .scale_addr = lb + 0x15000 },
                .wo = .{ .addr = lb + 0x16000, .scale_addr = lb + 0x17000 },
                .wo_gate = .{ .addr = lb + 0x18000, .scale_addr = lb + 0x19000 },
                .w_beta = .{ .addr = lb + 0x1A000, .scale_addr = 0 },
                .w_decay = .{ .addr = lb + 0x1B000, .scale_addr = 0 },
                .q_conv1d = lb + 0x1C000,
                .k_conv1d = lb + 0x1D000,
                .v_conv1d = lb + 0x1E000,
                .neg_exp_a_va = lb + 0x1F000,
                .dt_bias_va = lb + 0x20000,
                .o_norm = lb + 0x21000,
            },
            .mqa = .{
                .wq = .{ .addr = lb + 0x30000, .scale_addr = lb + 0x31000 },
                .wk = .{ .addr = lb + 0x32000, .scale_addr = lb + 0x33000 },
                .wv = .{ .addr = lb + 0x34000, .scale_addr = lb + 0x35000 },
                .wo = .{ .addr = lb + 0x36000, .scale_addr = lb + 0x37000 },
                .idx_wq_b = .{ .addr = lb + 0x38000, .scale_addr = 0 },
                .idx_wk = .{ .addr = lb + 0x39000, .scale_addr = 0 },
                .idx_weights_proj = .{ .addr = lb + 0x3A000, .scale_addr = 0 },
                .idx_k_norm_w = lb + 0x3B000,
                .idx_k_norm_b = lb + 0x3C000,
            },
            .moe = .{
                .gate_w = .{ .addr = lb + 0x40000, .scale_addr = 0 },
                .router_biases = lb + 0x41000,
                .down_proj = .{ .addr = lb + 0x42000, .scale_addr = lb + 0x43000 },
                .up_proj = .{ .addr = lb + 0x44000, .scale_addr = lb + 0x45000 },
                .routed_norm = lb + 0x46000,
                .sh_w1 = .{ .addr = lb + 0x47000, .scale_addr = lb + 0x48000 },
                .sh_w2 = .{ .addr = lb + 0x49000, .scale_addr = lb + 0x4A000 },
                .experts_base_va = 0x5_0000_0000 + @as(u64, ei_moe) * 0x8000_0000,
            },
        };
        fake.layers[i] = lw;
        if (kinds[i] == .gdp_moe) gi += 1;
        if (kinds[i] == .mqa_moe) mi += 1;
        if (kinds[i] != .dense_ffn_only) ei_moe += 1;
    }

    const cases = [_]struct { S: u32, nl: u32, sp: bool, bank: u1, s4: bool }{
        .{ .S = 1, .nl = 1, .sp = false, .bank = 0, .s4 = false },
        .{ .S = 2, .nl = 2, .sp = false, .bank = 0, .s4 = true },
        .{ .S = 4, .nl = 4, .sp = true, .bank = 0, .s4 = true },
        .{ .S = 64, .nl = 1, .sp = true, .bank = 0, .s4 = false },
        .{ .S = 64, .nl = 1, .sp = true, .bank = 1, .s4 = false },
    };
    var digests: [cases.len]u64 = undefined;
    for (cases, 0..) |c, ci| {
        var g1 = replay.XeReplayGraph.init(alloc);
        defer g1.dispatches.deinit(alloc);
        defer g1.push_staging.deinit(alloc);
        try fake.recordForwardFull(&g1, c.S, c.nl, c.sp, 32, c.bank, c.s4);

        var g2 = replay.XeReplayGraph.init(alloc);
        defer g2.dispatches.deinit(alloc);
        defer g2.push_staging.deinit(alloc);
        try fake.recordForwardFull(&g2, c.S, c.nl, c.sp, 32, c.bank, c.s4);

        try std.testing.expect(g1.numDispatches() >= 50);
        try std.testing.expectEqual(g1.numDispatches(), g2.numDispatches());

        var h1 = std.hash.Wyhash.init(0x5441_4B4F_4D35_5845);
        for (g1.dispatches.items) |d| {
            h1.update(std.mem.asBytes(&d.kernel.ksp));
            h1.update(std.mem.asBytes(&d.grid));
            h1.update(std.mem.asBytes(&d.push_off));
            h1.update(std.mem.asBytes(&d.push_len));
            h1.update(&[_]u8{@intFromEnum(d.barrier_after)});
        }
        h1.update(g1.push_staging.items);

        var h2 = std.hash.Wyhash.init(0x5441_4B4F_4D35_5845);
        for (g2.dispatches.items) |d| {
            h2.update(std.mem.asBytes(&d.kernel.ksp));
            h2.update(std.mem.asBytes(&d.grid));
            h2.update(std.mem.asBytes(&d.push_off));
            h2.update(std.mem.asBytes(&d.push_len));
            h2.update(&[_]u8{@intFromEnum(d.barrier_after)});
        }
        h2.update(g2.push_staging.items);

        digests[ci] = h1.final();
        try std.testing.expectEqual(digests[ci], h2.final());
    }
    try std.testing.expect(digests[0] != digests[1]);
    try std.testing.expect(digests[1] != digests[2]);
    try std.testing.expect(digests[2] != digests[3]);
    // Bank 1 MUST produce a distinct dispatch digest (Q, K, V conv & state address alt bank)!
    try std.testing.expect(digests[3] != digests[4]);
}

test "Mistral5Xe offline AgxPrefixSnapshot capture/restore & S4 state machine" {
    const alloc = std.testing.allocator;

    var fake_dev: xe_dev.XeDevice = .{ .allocator = alloc };
    var fake: Mistral5Xe = undefined;
    fake.allocator = alloc;
    fake.dev = &fake_dev;
    fake.wstore = mw.XeM5WeightStore.initEmpty(alloc, &fake_dev);
    fake.wstore.residency = .{ .full_uma = true, .hot_expert_slots = 512, .hot_uma_bytes = 0 };
    fake.max_ctx = 64;
    fake.pos = 3;
    fake.mtp = null;
    fake.mtp_pos = 0;
    fake.mtp_ready = false;
    fake.mtp_verify_pending = false;
    fake.s4_verify_pending = false;
    fake.gdp_state_bank = 0;
    fake.poisoned = false;
    fake.num_mqa = 1;
    fake.gdp_state_bytes = 128;
    fake.gdp_conv_bytes = 64;

    const gdp_raw = try alloc.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(4096), 4096);
    defer alloc.free(gdp_raw);
    for (gdp_raw[0..192], 0..) |*b, i| b.* = @truncate((i * 7 + 3) & 0xFF);
    fake.gdp_state_buf = .{ .host_ptr = gdp_raw.ptr, .size = gdp_raw.len };

    const k_b: usize = 64 * MQA_KV_DIM * 2;
    const ki_b: usize = 64 * DSA_HD * 2;
    const mqa_raw = try alloc.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(4096), std.mem.alignForward(usize, k_b * 2 + ki_b, 4096));
    defer alloc.free(mqa_raw);
    for (mqa_raw[0..1024], 0..) |*b, i| b.* = @truncate((i * 13 + 5) & 0xFF);
    fake.mqa_kv_buf = .{ .host_ptr = mqa_raw.ptr, .size = mqa_raw.len };
    fake.mqa_caches[0] = .{ .k_off = 0, .v_off = k_b, .k_idx_off = k_b * 2 };

    try std.testing.expect(fake.canVerifyS4());
    try fake.ensurePrimedForS4(42);

    // Capture -> mutate -> restore -> verify bit-exact state restoration!
    const toks = [_]u32{ 11, 22, 33 };
    var snap = try fake.captureAgxPrefixSnapshot(alloc, &toks, false);
    defer snap.deinit(alloc);

    @memset(gdp_raw[0..192], 0);
    @memset(mqa_raw[0..1024], 0);
    fake.pos = 0;

    try fake.restoreAgxPrefixSnapshot(&snap);
    try std.testing.expectEqual(@as(u32, 3), fake.pos);
    for (gdp_raw[0..192], 0..) |b, i| {
        try std.testing.expectEqual(@as(u8, @truncate((i * 7 + 3) & 0xFF)), b);
    }
    for (mqa_raw[0..1024], 0..) |b, i| {
        try std.testing.expectEqual(@as(u8, @truncate((i * 13 + 5) & 0xFF)), b);
    }
}
