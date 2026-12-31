//! Intel Xe3 (`xe` DRM, Arc B390 / Panther Lake) Mistral 5 Nano 95B-A7B Weight Store
//! & Layer-Major Superchunk Prefill Planner.
//!
//! Reuses all shared Mistral 5 Nano geometry, layer descriptors, and weight structs from
//! `../paged_kv/m5_weights.zig` while adding Panther Lake 32 GiB UMA + NVMe-tiered residency:
//!   - Dense + FP8 + BF16 + Embedding + LM head + MTP (~6.8 GiB) resident in GPU WB slabs.
//!   - Adaptive MXFP4 MoE residency (`26 layers x 512 experts x 3.1875 MiB = 44.6 GiB`):
//!       * Full-UMA mode (when admitted UMA >= ~54 GiB): all 26 MoE layers resident in GPU WB slabs.
//!       * NVMe-Tiered Desktop-Safe mode (default on 32 GiB Panther Lake laptops):
//!         allocates one Hot-UMA expert cache BO (sized to remaining admitted UMA, e.g. 6-12 GiB)
//!         backed by `NvmeExpertTier` (`O_DIRECT` + 4-thread `LP-E` pool + LFU/LRU) on `.tako`
//!         `LAYOUT_MISTRAL5_NANO_95B_MXFP4 = 2`, plus `CpuMxfp4MoePool` on P+E cores for cold decode!
//!   - Layer-Major Superchunk Prefill (`4096-8192` tokens/superchunk, 3-stream BF16 activations =
//!     72 MiB at S=4096): executes each cold MoE layer across all sub-chunks in one pass so each
//!     cold layer's experts are read from NVMe once per superchunk (16x I/O reduction).

const std = @import("std");
const linux = std.os.linux;
const xe_dev = @import("../../hal/intel/xe_device.zig");
const capabilities = @import("../../hal/capabilities.zig");
const safetensors = @import("../../safetensors.zig");
const weights_mod = @import("../../tensor_io.zig");
const m5_common = @import("../mistral5_common.zig");
const m5_glsl = @import("../../kernels/glsl/mistral5_abi.zig");
const shared_w = @import("../paged_kv/m5_weights.zig");
const nvme_tier = @import("nvme_expert_tier.zig");
const tako_cache = @import("../../pack/tako_cache.zig");

// Re-export shared Mistral 5 Nano geometry & structs
const DIM = shared_w.DIM;
const VOCAB = shared_w.VOCAB;
const GDP_Q_DIM = shared_w.GDP_Q_DIM;
const GDP_K_DIM = shared_w.GDP_K_DIM;
const MOE_NUM_EXPERTS = shared_w.MOE_NUM_EXPERTS;
const MAX_GDP_LAYERS = shared_w.MAX_GDP_LAYERS;
pub const MAX_BATCH: u32 = 512; // Bounded per-submit prefill batch for <1s CCS budget on Xe3
pub const MAX_SUPPORTED_CTX: u32 = 131_072;

const GdpCachePtrs = shared_w.GdpCachePtrs;
const MqaCachePtrs = shared_w.MqaCachePtrs;

pub const LAYER_EXPERTS_BYTES: u64 = @as(u64, MOE_NUM_EXPERTS) * m5_glsl.EXP_TOTAL_BYTES; // 1.632 GiB / layer
pub const DENSE_ESTIMATE_BYTES: u64 = 7 * 1024 * 1024 * 1024; // ~6.8 GiB dense + FP8 + LM head + embed

const EXP_W1_BYTES: u64 = 1_572_864;
const EXP_W1S_BYTES: u64 = 98_304;
const EXP_W2_BYTES: u64 = 1_572_864;
const EXP_W2S_BYTES: u64 = 98_304;

pub const XeMtpWeights = struct {
    norm_e: u64 = 0,
    norm_h: u64 = 0,
    eh_linear: shared_w.DenseLinear = .{},
    attn_norm: u64 = 0,
    mqa: shared_w.MqaWeights = .{},
    ffn_norm: u64 = 0,
    moe: shared_w.MoeWeights = .{},
    final_norm: u64 = 0,
    draft_output_weight: shared_w.DenseLinear = .{},
    kv_slab: xe_dev.XeBuffer = .{},
    kv_cache: MqaCachePtrs = .{},
    expert_slab: xe_dev.XeBuffer = .{},
    logits_buf: xe_dev.XeBuffer = .{},
    kv_bytes: u64 = 0,
};

/// Compute how many MXFP4 expert slots fit into the Hot-UMA cache given the admitted budget.
/// Returns `total_experts` (Full-UMA) when all MoE layers fit directly, or the bounded slot
/// count for NVMe-tiered mode on 32 GiB laptops.
pub const ResidencyPlan = struct {
    full_uma: bool,
    hot_expert_slots: u32,
    hot_uma_bytes: u64,
};

pub fn computeResidencyPlan(uma_budget_bytes: u64, dyn_reserve_bytes: u64, num_moe_layers: usize) ResidencyPlan {
    const fixed = DENSE_ESTIMATE_BYTES + dyn_reserve_bytes;
    const total_exp_slots: u32 = @intCast(num_moe_layers * MOE_NUM_EXPERTS);
    const total_exp_bytes: u64 = @as(u64, total_exp_slots) * m5_glsl.EXP_TOTAL_BYTES;
    if (uma_budget_bytes >= fixed + total_exp_bytes) {
        return .{
            .full_uma = true,
            .hot_expert_slots = total_exp_slots,
            .hot_uma_bytes = total_exp_bytes,
        };
    }
    if (uma_budget_bytes <= fixed + 64 * m5_glsl.EXP_TOTAL_BYTES) {
        // Minimal staging window (64 active experts = 204 MiB) for tight memory budgets
        return .{
            .full_uma = false,
            .hot_expert_slots = 64,
            .hot_uma_bytes = 64 * m5_glsl.EXP_TOTAL_BYTES,
        };
    }
    const avail = uma_budget_bytes - fixed;
    const slots: u32 = @intCast(@min(@as(u64, total_exp_slots), avail / m5_glsl.EXP_TOTAL_BYTES));
    return .{
        .full_uma = false,
        .hot_expert_slots = slots,
        .hot_uma_bytes = @as(u64, slots) * m5_glsl.EXP_TOTAL_BYTES,
    };
}

pub const XeM5WeightStore = struct {
    allocator: std.mem.Allocator,
    dev: *xe_dev.XeDevice,
    dense_slabs: std.ArrayListUnmanaged(xe_dev.XeBuffer) = .empty,
    slab_used: std.ArrayListUnmanaged(u64) = .empty,
    expert_slabs: [shared_w.MAX_MOE_LAYERS]xe_dev.XeBuffer = .{xe_dev.XeBuffer{}} ** shared_w.MAX_MOE_LAYERS,
    hot_cache_bo: xe_dev.XeBuffer = .{},
    nvme: ?nvme_tier.NvmeExpertTier = null,
    residency: ResidencyPlan = .{ .full_uma = false, .hot_expert_slots = 0, .hot_uma_bytes = 0 },
    num_moe: usize = 0,
    dense_bytes: u64 = 0,
    expert_bytes: u64 = 0,

    pub const DENSE_SLAB_SIZE: u64 = 256 * 1024 * 1024;

    pub fn initEmpty(allocator: std.mem.Allocator, dev: *xe_dev.XeDevice) XeM5WeightStore {
        return .{ .allocator = allocator, .dev = dev };
    }

    pub fn allocDenseSlice(self: *XeM5WeightStore, byte_len: u64) !struct { va: u64, dst: []u8 } {
        const aligned = std.mem.alignForward(u64, byte_len, 256);
        for (self.dense_slabs.items, self.slab_used.items) |*bo, *used| {
            if (used.* + aligned <= bo.size) {
                const off = used.*;
                used.* += aligned;
                return .{
                    .va = bo.gpu_va + off,
                    .dst = bo.hostSlice().?[@intCast(off)..][0..@intCast(byte_len)],
                };
            }
        }
        const rem = if (self.dev.uma_budget_bytes > self.dev.allocated_bytes) self.dev.uma_budget_bytes - self.dev.allocated_bytes else 0;
        const sz = if (rem >= DENSE_SLAB_SIZE) @max(DENSE_SLAB_SIZE, aligned) else aligned;
        try self.dense_slabs.ensureUnusedCapacity(self.allocator, 1);
        try self.slab_used.ensureUnusedCapacity(self.allocator, 1);
        var bo = try self.dev.allocBuffer(sz, .{ .writeback = true, .gpu_writable = false });
        errdefer self.dev.freeBuffer(&bo) catch {};
        self.dense_slabs.appendAssumeCapacity(bo);
        self.slab_used.appendAssumeCapacity(aligned);
        self.dense_bytes += bo.size;
        return .{
            .va = bo.gpu_va,
            .dst = bo.hostSlice().?[0..@intCast(byte_len)],
        };
    }

    /// Attach a `.tako` (`LAYOUT_MISTRAL5_NANO_95B_MXFP4 = 2`) NVMe-backed expert tier
    /// backed directly by a GPU-mapped WB `hot_cache_bo` (zero extra copy between NVMe and Xe3!),
    /// enforcing exact checkpoint fingerprint and shader expert geometry match.
    pub fn attachNvmeTier(
        self: *XeM5WeightStore,
        tako_path: []const u8,
        num_slots: u32,
        verify_crc: bool,
        expected_fingerprint: ?[32]u8,
        expected_moe_layers: usize,
    ) !void {
        const bytes: u64 = @as(u64, num_slots) * m5_glsl.EXP_TOTAL_BYTES;
        var bo = try self.dev.allocBuffer(bytes, .{ .writeback = true, .gpu_writable = false });
        errdefer self.dev.freeBuffer(&bo) catch {};
        const host = bo.hostSlice().?;
        const aligned_slice: []align(4096) u8 = @alignCast(host[0..@intCast(bytes)]);
        var tier = try nvme_tier.NvmeExpertTier.init(self.allocator, tako_path, .{
            .num_slots = num_slots,
            .external_slab = aligned_slice,
            .prefer_dio = true,
            .verify_crc = verify_crc,
            .expected_fingerprint = expected_fingerprint,
        });
        errdefer tier.deinit();
        if (tier.expert_stride != m5_glsl.EXP_TOTAL_BYTES or tier.tako.expert_layers.len != expected_moe_layers) {
            return error.InvalidTakoCache;
        }
        for (tier.tako.expert_layers) |el| {
            if (el.num_experts != MOE_NUM_EXPERTS) return error.InvalidTakoCache;
        }
        self.hot_cache_bo = bo;
        self.nvme = tier;
        self.expert_bytes += bo.size;
        self.residency = .{ .full_uma = false, .hot_expert_slots = num_slots, .hot_uma_bytes = bo.size };
    }

    pub fn deinit(self: *XeM5WeightStore) void {
        if (self.nvme) |*n| {
            n.deinit();
            self.nvme = null;
        }
        if (self.hot_cache_bo.handle != 0) self.dev.freeBuffer(&self.hot_cache_bo) catch {};
        for (&self.expert_slabs) |*es| {
            if (es.handle != 0) self.dev.freeBuffer(es) catch {};
        }
        for (self.dense_slabs.items) |*bo| self.dev.freeBuffer(bo) catch {};
        self.dense_slabs.deinit(self.allocator);
        self.slab_used.deinit(self.allocator);
    }

    pub fn totalBytes(self: *const XeM5WeightStore) u64 {
        return self.dense_bytes + self.expert_bytes;
    }

    pub fn isFullUma(self: *const XeM5WeightStore) bool {
        return self.residency.full_uma;
    }
};

const readReadCoeff = shared_w.readReadCoeff;
const readWriteCoeff = shared_w.readWriteCoeff;
const reqDense = shared_w.reqDense;
const toLinChecked = shared_w.toLinChecked;
const reqBf16Addr = shared_w.reqBf16Addr;
const reqBf16ConvAddr = shared_w.reqBf16ConvAddr;

pub const LoadedXeModel = struct {
    wstore: XeM5WeightStore,
    layers: [shared_w.MAX_LAYER_ENTRIES]shared_w.LayerWeights,
    gdp_caches: [MAX_GDP_LAYERS]GdpCachePtrs,
    gdp_alt_caches: [MAX_GDP_LAYERS]GdpCachePtrs,
    mqa_caches: [shared_w.MAX_MQA_LAYERS]MqaCachePtrs,
    mtp: ?XeMtpWeights,
    tok_embeddings: u64,
    output_norm: u64,
    lm_head: shared_w.DenseLinear,
    readout_read: shared_w.WideReadCoeff,
};

/// Load Mistral 5 Nano 95B-A7B checkpoint into Xe3 UMA (Full-UMA when >= 54 GiB admitted,
/// or Desktop-Safe NVMe-tiered via `NvmeExpertTier` on 32 GiB laptops). Drops duplicate shard
/// page cache (`MADV_DONTNEED + POSIX_FADV_DONTNEED`) after every shard to protect Wayland RAM.
pub fn loadAllWeights(
    allocator: std.mem.Allocator,
    dev: *xe_dev.XeDevice,
    model_dir: []const u8,
    wmap: std.json.ObjectMap,
    descs: *const [shared_w.MAX_LAYER_ENTRIES]m5_common.LayerDesc,
    moe_st_ids: *const [shared_w.MAX_MOE_LAYERS]u32,
    counts: anytype,
    max_ctx: u32,
    fp8_dense: bool,
    load_mtp: bool,
    tako_cache_path: ?[]const u8,
    verify_crc: bool,
    dyn_reserve_bytes: u64,
    gdp_param_buf: *xe_dev.XeBuffer,
    gdp_state_buf: *const xe_dev.XeBuffer,
    mqa_kv_buf: *const xe_dev.XeBuffer,
) !LoadedXeModel {
    const plan = computeResidencyPlan(dev.uma_budget_bytes, dyn_reserve_bytes, counts.num_moe);
    if (!plan.full_uma and tako_cache_path == null) {
        std.debug.print("Mistral5Xe: admitted UMA ({d} MiB) requires NVMe-tiered .tako Layout 2 cache (pass --cache <path> after `tako pack`)\n", .{
            dev.uma_budget_bytes / (1024 * 1024),
        });
        return error.TakoCacheRequiredForNvmeTier;
    }

    var wstore = XeM5WeightStore.initEmpty(allocator, dev);
    wstore.num_moe = counts.num_moe;
    wstore.residency = plan;
    errdefer wstore.deinit();

    const layer_exp_bytes: u64 = @as(u64, MOE_NUM_EXPERTS) * m5_glsl.EXP_TOTAL_BYTES;
    if (plan.full_uma) {
        for (0..counts.num_moe) |mi| {
            wstore.expert_slabs[mi] = try dev.allocBuffer(layer_exp_bytes, .{ .writeback = true, .gpu_writable = false });
            wstore.expert_bytes += wstore.expert_slabs[mi].size;
        }
    } else {
        // Bound hot_cache_bo slots to 512 so slot indices stay within `m5_moe_*` shaders' `< 512u` guard
        // (holds an entire 512-expert layer in 1.632 GiB UMA while leaving 14+ GiB desktop headroom!).
        const shader_slots: u32 = @min(plan.hot_expert_slots, MOE_NUM_EXPERTS);
        const expected_fp = try tako_cache.computeMistral5SourceFingerprint(allocator, model_dir);
        try wstore.attachNvmeTier(tako_cache_path.?, shader_slots, verify_crc, expected_fp, counts.num_moe);
    }

    const mqa_k_bytes: u64 = @as(u64, max_ctx) * shared_w.MQA_KV_DIM * 2;
    const mqa_kidx_bytes: u64 = @as(u64, max_ctx) * shared_w.DSA_HD * 2;
    const mqa_per_layer: u64 = mqa_k_bytes * 2 + mqa_kidx_bytes;

    var mtp_expert_slab: xe_dev.XeBuffer = .{};
    var mtp_kv_slab: xe_dev.XeBuffer = .{};
    var mtp_logits_buf: xe_dev.XeBuffer = .{};
    errdefer {
        if (mtp_expert_slab.handle != 0) dev.freeBuffer(&mtp_expert_slab) catch {};
        if (mtp_kv_slab.handle != 0) dev.freeBuffer(&mtp_kv_slab) catch {};
        if (mtp_logits_buf.handle != 0) dev.freeBuffer(&mtp_logits_buf) catch {};
    }
    const load_mtp_eff = load_mtp and plan.full_uma;
    if (load_mtp_eff) {
        mtp_expert_slab = try dev.allocBuffer(layer_exp_bytes, .{ .writeback = true, .gpu_writable = false });
        mtp_kv_slab = try dev.allocBuffer(mqa_per_layer, .{ .writeback = true, .gpu_writable = true });
        mtp_logits_buf = try dev.allocBuffer(@as(u64, VOCAB) * 4, .{ .writeback = true, .gpu_writable = true });
    }

    var st_to_moe: [80]i8 = [_]i8{-1} ** 80;
    for (moe_st_ids[0..counts.num_moe], 0..) |st_id, mi| {
        if (st_id < st_to_moe.len) st_to_moe[st_id] = @intCast(mi);
    }

    var dense_map = std.StringHashMap(shared_w.LoadedDenseTensor).init(allocator);
    defer dense_map.deinit();
    var host_map = std.StringHashMap([]u8).init(allocator);
    defer {
        var hit = host_map.valueIterator();
        while (hit.next()) |v| allocator.free(v.*);
        host_map.deinit();
    }
    var owned_keys: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_keys.items) |k| allocator.free(k);
        owned_keys.deinit(allocator);
    }

    var seen_shards = std.StringHashMap(void).init(allocator);
    defer seen_shards.deinit();
    var shard_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer shard_names.deinit(allocator);
    var wit = wmap.iterator();
    while (wit.next()) |e| {
        const sname = switch (e.value_ptr.*) {
            .string => |s| s,
            else => return error.InvalidModelIndex,
        };
        if (!seen_shards.contains(sname)) {
            try seen_shards.put(sname, {});
            try shard_names.append(allocator, sname);
        }
    }
    std.mem.sort([]const u8, shard_names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    const total_moe_slabs: usize = if (plan.full_uma) (counts.num_moe + @as(usize, @intFromBool(load_mtp_eff))) else 0;
    const part_masks = try allocator.alloc(u8, total_moe_slabs * MOE_NUM_EXPERTS);
    defer allocator.free(part_masks);
    @memset(part_masks, 0);
    var loaded_exp_parts: usize = 0;

    var fp8_w_tmp: []u8 = &.{};
    defer if (fp8_w_tmp.len > 0) allocator.free(fp8_w_tmp);
    var fp8_s_tmp: []u8 = &.{};
    defer if (fp8_s_tmp.len > 0) allocator.free(fp8_s_tmp);

    for (shard_names.items) |sname| {
        const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, sname });
        defer allocator.free(full);
        var sf = try safetensors.SafetensorsFile.open(allocator, full);
        defer {
            _ = linux.madvise(@constCast(sf.mapped.ptr), sf.mapped.len, linux.MADV.DONTNEED);
            _ = linux.syscall4(.fadvise64, @intCast(sf.fd), 0, 0, 4); // POSIX_FADV_DONTNEED
            sf.deinit();
        }

        for (sf.tensors) |t| {
            if (shared_w.shouldSkipTensor(t.name, load_mtp_eff)) continue;

            if (std.mem.indexOf(u8, t.name, ".experts.") != null) {
                if (!plan.full_uma) continue; // Served via NvmeExpertTier (.tako Layout 2)
                var moe_l: usize = 0;
                var is_mtp_exp = false;
                var rest: []const u8 = "";
                if (std.mem.startsWith(u8, t.name, "layers.")) {
                    const after_l = t.name["layers.".len..];
                    const dot1 = std.mem.indexOfScalar(u8, after_l, '.') orelse continue;
                    const st_l = std.fmt.parseInt(u32, after_l[0..dot1], 10) catch continue;
                    if (st_l >= st_to_moe.len or st_to_moe[st_l] < 0) continue;
                    moe_l = @intCast(st_to_moe[st_l]);
                    rest = after_l[dot1 + 1 ..];
                } else if (load_mtp_eff and std.mem.startsWith(u8, t.name, "mtp_layers.0.")) {
                    moe_l = counts.num_moe;
                    is_mtp_exp = true;
                    rest = t.name["mtp_layers.0.".len..];
                } else continue;
                if (!std.mem.startsWith(u8, rest, "experts.")) continue;
                const after_e = rest["experts.".len..];
                const dot2 = std.mem.indexOfScalar(u8, after_e, '.') orelse continue;
                const eid = std.fmt.parseInt(usize, after_e[0..dot2], 10) catch continue;
                if (eid >= MOE_NUM_EXPERTS) continue;
                const leaf = after_e[dot2 + 1 ..];

                const PartSpec = struct { off: u64, len: u64, bit: u8 };
                const ps: PartSpec = if (std.mem.eql(u8, leaf, "w1.weight"))
                    .{ .off = m5_glsl.EXP_OFF_W1, .len = EXP_W1_BYTES, .bit = 1 }
                else if (std.mem.eql(u8, leaf, "w1.weight_scale"))
                    .{ .off = m5_glsl.EXP_OFF_W1S, .len = EXP_W1S_BYTES, .bit = 2 }
                else if (std.mem.eql(u8, leaf, "w2.weight"))
                    .{ .off = m5_glsl.EXP_OFF_W2, .len = EXP_W2_BYTES, .bit = 4 }
                else if (std.mem.eql(u8, leaf, "w2.weight_scale"))
                    .{ .off = m5_glsl.EXP_OFF_W2S, .len = EXP_W2S_BYTES, .bit = 8 }
                else
                    continue;

                const mask_idx = moe_l * MOE_NUM_EXPERTS + eid;
                if ((part_masks[mask_idx] & ps.bit) != 0) return error.DuplicateExpertTensor;
                part_masks[mask_idx] |= ps.bit;

                const src = sf.tensorBytes(t);
                if (src.len != ps.len) return error.InvalidExpertTensorSize;
                const dst_base = if (is_mtp_exp) mtp_expert_slab.hostSlice().? else wstore.expert_slabs[moe_l].hostSlice().?;
                const dst_off: usize = @intCast(@as(u64, eid) * m5_glsl.EXP_TOTAL_BYTES + ps.off);
                @memcpy(dst_base[dst_off .. dst_off + src.len], src);
                loaded_exp_parts += 1;
                continue;
            }

            const src = sf.tensorBytes(t);
            const key_copy = try allocator.dupe(u8, t.name);
            try owned_keys.append(allocator, key_copy);

            if (shared_w.isHostScalarTensor(t.name)) {
                try host_map.put(key_copy, try allocator.dupe(u8, src));
                continue;
            }

            var t_shape: [4]u64 = .{ 0, 0, 0, 0 };
            const t_ndim: u8 = @intCast(@min(t.shape.len, 4));
            for (0..t_ndim) |di| t_shape[di] = t.shape[di];
            const t_is_bf16 = std.mem.eql(u8, t.dtype, "BF16");

            if (fp8_dense and shared_w.shouldQuantizeFp8(t.name) and t_is_bf16 and (src.len & 63) == 0) {
                const n_elems = src.len >> 1;
                const n_blocks = n_elems >> 5;
                if (fp8_w_tmp.len < n_elems) {
                    const nb = try allocator.alloc(u8, n_elems);
                    if (fp8_w_tmp.len > 0) allocator.free(fp8_w_tmp);
                    fp8_w_tmp = nb;
                }
                if (fp8_s_tmp.len < n_blocks) {
                    const nb = try allocator.alloc(u8, n_blocks);
                    if (fp8_s_tmp.len > 0) allocator.free(fp8_s_tmp);
                    fp8_s_tmp = nb;
                }
                try weights_mod.quantizeBf16ToFp8Block32(src, fp8_w_tmp[0..n_elems], fp8_s_tmp[0..n_blocks]);
                const w_slot = try wstore.allocDenseSlice(n_elems);
                @memcpy(w_slot.dst, fp8_w_tmp[0..n_elems]);
                const s_slot = try wstore.allocDenseSlice(n_blocks);
                @memcpy(s_slot.dst, fp8_s_tmp[0..n_blocks]);
                try dense_map.put(key_copy, .{
                    .addr = w_slot.va,
                    .scale_addr = s_slot.va,
                    .bytes = n_elems,
                    .is_bf16 = true,
                    .ndim = t_ndim,
                    .shape = t_shape,
                });
            } else {
                const slot = try wstore.allocDenseSlice(src.len);
                @memcpy(slot.dst, src);
                try dense_map.put(key_copy, .{
                    .addr = slot.va,
                    .bytes = src.len,
                    .is_f32 = std.mem.eql(u8, t.dtype, "F32"),
                    .is_bf16 = t_is_bf16,
                    .ndim = t_ndim,
                    .shape = t_shape,
                });
            }
        }
    }

    if (plan.full_uma and loaded_exp_parts != total_moe_slabs * MOE_NUM_EXPERTS * 4) {
        return error.IncompleteMxfp4Experts;
    }

    const gdp_state_per_layer: u64 = @as(u64, shared_w.GDP_NH) * shared_w.GDP_DV * shared_w.GDP_DK * 4;
    const gdp_conv_per_layer: u64 = @as(u64, GDP_Q_DIM + GDP_K_DIM + shared_w.GDP_V_DIM) * 3 * 4;
    const gdp_state_bank_bytes: u64 = @as(u64, counts.num_gdp) * gdp_state_per_layer;
    const gdp_conv_bank_bytes: u64 = @as(u64, counts.num_gdp) * gdp_conv_per_layer;
    const bank1_off: u64 = gdp_state_bank_bytes + gdp_conv_bank_bytes;

    var layers: [shared_w.MAX_LAYER_ENTRIES]shared_w.LayerWeights = undefined;
    var gdp_caches: [MAX_GDP_LAYERS]GdpCachePtrs = .{GdpCachePtrs{}} ** MAX_GDP_LAYERS;
    var gdp_alt_caches: [MAX_GDP_LAYERS]GdpCachePtrs = .{GdpCachePtrs{}} ** MAX_GDP_LAYERS;
    var mqa_caches: [shared_w.MAX_MQA_LAYERS]MqaCachePtrs = .{MqaCachePtrs{}} ** shared_w.MAX_MQA_LAYERS;
    const gdp_param_f32: [*]f32 = @ptrCast(@alignCast(gdp_param_buf.hostSlice().?.ptr));

    for (0..counts.num_layers) |li| {
        const d = descs[li];
        const st = d.st_layer;
        var lw: shared_w.LayerWeights = .{ .desc = d };

        if (d.kind == .gdp_only or d.kind == .gdp_moe) {
            const gi: usize = @intCast(d.gdp_idx);
            lw.attn_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention_norm.weight", .{st}), DIM);
            lw.attn_read = try readReadCoeff(&host_map, "layers.{d}.attention_connection.reader.read_logit", .{st});
            lw.attn_write = try readWriteCoeff(&host_map, "layers.{d}.attention_connection", .{st});
            lw.gdp = .{
                .wq = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wq.weight", .{st}), GDP_Q_DIM, DIM),
                .wk = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wk.weight", .{st}), GDP_K_DIM, DIM),
                .wv = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wv.weight", .{st}), shared_w.GDP_V_DIM, DIM),
                .wo = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wo.weight", .{st}), DIM, shared_w.GDP_O_DIM),
                .wo_gate = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wo_gate.weight", .{st}), shared_w.GDP_O_DIM, DIM),
                .w_beta = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.w_beta.weight", .{st}), shared_w.GDP_NH * 3, DIM),
                .w_decay = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.w_decay.weight", .{st}), shared_w.GDP_NH, DIM),
                .q_conv1d = try reqBf16ConvAddr(try reqDense(&dense_map, "layers.{d}.attention.q_conv1d.weight", .{st}), GDP_Q_DIM, 4),
                .k_conv1d = try reqBf16ConvAddr(try reqDense(&dense_map, "layers.{d}.attention.k_conv1d.weight", .{st}), GDP_K_DIM, 4),
                .v_conv1d = try reqBf16ConvAddr(try reqDense(&dense_map, "layers.{d}.attention.v_conv1d.weight", .{st}), shared_w.GDP_V_DIM, 4),
                .o_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention.o_norm.weight", .{st}), shared_w.GDP_O_DIM),
            };
            var abuf: [128]u8 = undefined;
            var bbuf: [128]u8 = undefined;
            const a_log = try shared_w.readHostBf16Vec(24, &host_map, try std.fmt.bufPrint(&abuf, "layers.{d}.attention.decay.A_log", .{st}));
            const dt_b = try shared_w.readHostBf16Vec(24, &host_map, try std.fmt.bufPrint(&bbuf, "layers.{d}.attention.decay.dt_bias", .{st}));
            const base_f = gi * 48;
            for (0..24) |h| {
                gdp_param_f32[base_f + h] = -@exp(a_log[h]);
                gdp_param_f32[base_f + 24 + h] = dt_b[h];
            }
            lw.gdp.neg_exp_a_va = gdp_param_buf.gpu_va + @as(u64, base_f) * 4;
            lw.gdp.dt_bias_va = gdp_param_buf.gpu_va + @as(u64, base_f + 24) * 4;

            const c0 = gdp_state_buf.gpu_va + gdp_state_bank_bytes + @as(u64, gi) * gdp_conv_per_layer;
            gdp_caches[gi] = .{
                .state_va = gdp_state_buf.gpu_va + @as(u64, gi) * gdp_state_per_layer,
                .q_conv_va = c0,
                .k_conv_va = c0 + @as(u64, GDP_Q_DIM) * 3 * 4,
                .v_conv_va = c0 + @as(u64, GDP_Q_DIM + GDP_K_DIM) * 3 * 4,
            };
            const c1 = gdp_state_buf.gpu_va + bank1_off + gdp_state_bank_bytes + @as(u64, gi) * gdp_conv_per_layer;
            gdp_alt_caches[gi] = .{
                .state_va = gdp_state_buf.gpu_va + bank1_off + @as(u64, gi) * gdp_state_per_layer,
                .q_conv_va = c1,
                .k_conv_va = c1 + @as(u64, GDP_Q_DIM) * 3 * 4,
                .v_conv_va = c1 + @as(u64, GDP_Q_DIM + GDP_K_DIM) * 3 * 4,
            };
        } else if (d.kind == .mqa_moe) {
            const ai: usize = @intCast(d.mqa_idx);
            lw.attn_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention_norm.weight", .{st}), DIM);
            lw.attn_read = try readReadCoeff(&host_map, "layers.{d}.attention_connection.reader.read_logit", .{st});
            lw.attn_write = try readWriteCoeff(&host_map, "layers.{d}.attention_connection", .{st});
            lw.mqa = try shared_w.bindMqaWeights(&dense_map, "layers.{d}", .{st});
            const layer_off = @as(u64, ai) * mqa_per_layer;
            const kv_base = mqa_kv_buf.gpu_va + layer_off;
            mqa_caches[ai] = .{
                .k_va = kv_base,
                .v_va = kv_base + mqa_k_bytes,
                .k_idx_va = kv_base + mqa_k_bytes * 2,
                .k_off = layer_off,
                .v_off = layer_off + mqa_k_bytes,
                .k_idx_off = layer_off + mqa_k_bytes * 2,
            };
        }

        if (d.kind == .dense_ffn_only) {
            lw.ffn_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.ffn_norm.weight", .{st}), DIM);
            lw.ffn_read = try readReadCoeff(&host_map, "layers.{d}.ffn_connection.reader.read_logit", .{st});
            lw.ffn_write = try readWriteCoeff(&host_map, "layers.{d}.ffn_connection", .{st});
            lw.dense_ffn = .{
                .w1 = try toLinChecked(try reqDense(&dense_map, "layers.{d}.ffn.ffn.w1.weight", .{st}), shared_w.DENSE_FFN_INTER, DIM),
                .w2 = try toLinChecked(try reqDense(&dense_map, "layers.{d}.ffn.ffn.w2.weight", .{st}), DIM, shared_w.DENSE_FFN_INTER),
            };
        } else if (d.kind == .gdp_moe or d.kind == .mqa_moe) {
            const mi: usize = @intCast(d.moe_idx);
            lw.ffn_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.ffn_norm.weight", .{st}), DIM);
            lw.ffn_read = try readReadCoeff(&host_map, "layers.{d}.ffn_connection.reader.read_logit", .{st});
            lw.ffn_write = try readWriteCoeff(&host_map, "layers.{d}.ffn_connection", .{st});
            const sc_read = try readReadCoeff(&host_map, "layers.{d}.shortcut_moe_reader.read_logit", .{st});
            const exp_base = if (plan.full_uma) wstore.expert_slabs[mi].gpu_va else wstore.hot_cache_bo.gpu_va;
            lw.moe = try shared_w.bindMoeWeights(&dense_map, "layers.{d}", .{st}, exp_base, sc_read);
        }
        layers[li] = lw;
    }

    const tok_emb_t = try reqDense(&dense_map, "tok_embeddings.weight", .{});
    if (tok_emb_t.scale_addr != 0) return error.InvalidTensorDtypeOrSize;
    _ = try toLinChecked(tok_emb_t, VOCAB, DIM);
    const output_norm = try reqBf16Addr(try reqDense(&dense_map, "norm.weight", .{}), DIM);
    const out_w_t = try reqDense(&dense_map, "output.weight", .{});
    if (out_w_t.scale_addr != 0) return error.InvalidTensorDtypeOrSize;
    _ = try toLinChecked(out_w_t, VOCAB, DIM);
    const readout_read = try readReadCoeff(&host_map, "wide_residual_readout.read_logit", .{});

    var mtp_opt: ?XeMtpWeights = null;
    if (load_mtp_eff) {
        const kv_base = mtp_kv_slab.gpu_va;
        mtp_opt = .{
            .norm_e = try reqBf16Addr(try reqDense(&dense_map, "mtp_norm_e.weight", .{}), DIM),
            .norm_h = try reqBf16Addr(try reqDense(&dense_map, "mtp_norm_h.weight", .{}), DIM),
            .eh_linear = try toLinChecked(try reqDense(&dense_map, "mtp_linear.weight", .{}), DIM, DIM * 2),
            .attn_norm = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.attention_norm.weight", .{}), DIM),
            .mqa = try shared_w.bindMqaWeights(&dense_map, "mtp_layers.0", .{}),
            .ffn_norm = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.ffn_norm.weight", .{}), DIM),
            .moe = try shared_w.bindMoeWeights(&dense_map, "mtp_layers.0", .{}, mtp_expert_slab.gpu_va, .{}),
            .final_norm = try reqBf16Addr(try reqDense(&dense_map, "mtp_norm.weight", .{}), DIM),
            .draft_output_weight = try toLinChecked(out_w_t, VOCAB, DIM),
            .kv_slab = mtp_kv_slab,
            .kv_cache = .{ .k_va = kv_base, .v_va = kv_base + mqa_k_bytes, .k_idx_va = kv_base + mqa_k_bytes * 2, .k_off = 0, .v_off = mqa_k_bytes, .k_idx_off = mqa_k_bytes * 2 },
            .expert_slab = mtp_expert_slab,
            .logits_buf = mtp_logits_buf,
            .kv_bytes = mqa_per_layer,
        };
    }

    capabilities.cpuStoreFence();
    return .{
        .wstore = wstore,
        .layers = layers,
        .gdp_caches = gdp_caches,
        .gdp_alt_caches = gdp_alt_caches,
        .mqa_caches = mqa_caches,
        .mtp = mtp_opt,
        .tok_embeddings = tok_emb_t.addr,
        .output_norm = output_norm,
        .lm_head = shared_w.toLin(out_w_t),
        .readout_read = readout_read,
    };
}

test "m5_weights Panther Lake residency budget" {
    const GiB: u64 = 1024 * 1024 * 1024;
    // 32 GiB laptop with 20 GiB admitted UMA -> NVMe-tiered mode with ~3,800 hot expert slots!
    const p20 = computeResidencyPlan(20 * GiB, 1 * GiB, 26);
    try std.testing.expect(!p20.full_uma);
    try std.testing.expect(p20.hot_expert_slots >= 3500 and p20.hot_expert_slots <= 4200);

    // 64 GiB workstation with 56 GiB admitted UMA -> Full-UMA mode (all 13,312 experts resident!)
    const p56 = computeResidencyPlan(56 * GiB, 1 * GiB, 26);
    try std.testing.expect(p56.full_uma);
    try std.testing.expectEqual(@as(u32, 26 * MOE_NUM_EXPERTS), p56.hot_expert_slots);
}
