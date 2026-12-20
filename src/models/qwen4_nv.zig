//! Bare-metal Qwen4 35B-A3B inference engine over `hal.Device` + `NvReplayGraph`.
//!
//! Zero Vulkan, zero libcuda.so/libcudart.so, zero libc.
//! Executes the full 40-layer Qwen4 Hybrid (30 GDN + 10 FullAttn + PLE + 256E MoE +
//! 4-stream Hyper-Connections + 6-bit LM Head + 2-stage Argmax) with:
//!   - Symmetric Q8_0 KV cache (default, 2x smaller & faster long-context) or BF16 KV cache
//!   - 1-submit fused Built-in MTP S=2 speculative decoding (zero-copy ping-pong GDN states!)
//!   - Dedicated S=2 weight-sharing & expert-dedup kernels across dense, HC, MoE, and LM head
//!   - VRAM-resident `.flat` / `.chained` QMDv3/QMDv5 replay graphs + `.immediate` oracle

const std = @import("std");
const linux = std.os.linux;
const hal = @import("../hal/device.zig");
const kabi = @import("../kernels/abi.zig");
const nv_reg = @import("../kernels/nv/registry.zig");
const safetensors = @import("../safetensors.zig");
const weights_mod = @import("../weights.zig");
const tako_cache = @import("../pack/tako_cache.zig");
const nv_tier = @import("nv_expert_tier.zig");
const cpu_moe = @import("../kernels/cpu/moe_q4_simd.zig");
const sampler = @import("../sampler.zig");
pub const kv_archive = @import("kv_archive.zig");

pub const DIM: u32 = 2048;
pub const HC_COUNT: u32 = 4;
pub const HC_DIM: u32 = DIM * HC_COUNT; // 8192
pub const HC_LOWRANK: u32 = 256;
pub const NUM_LAYERS: usize = 40;
pub const NUM_GDN_LAYERS: usize = 30;
pub const NUM_ATTN_LAYERS: usize = 10;

pub const GDN_NK: u32 = 16;
pub const GDN_NV: u32 = 32;
pub const GDN_DK: u32 = 128;
pub const GDN_DV: u32 = 128;
pub const GDN_KEY_DIM: u32 = GDN_NK * GDN_DK; // 2048
pub const GDN_VAL_DIM: u32 = GDN_NV * GDN_DV; // 4096
pub const GDN_CONV_DIM: u32 = GDN_KEY_DIM * 2 + GDN_VAL_DIM; // 8192

pub const ATTN_NH: u32 = 16;
pub const ATTN_NKV: u32 = 2;
pub const ATTN_HD: u32 = 256;
pub const ATTN_Q_DIM: u32 = ATTN_NH * ATTN_HD; // 4096
pub const ATTN_QG_DIM: u32 = ATTN_Q_DIM * 2; // 8192
pub const ATTN_KV_DIM: u32 = ATTN_NKV * ATTN_HD; // 512

pub const NUM_EXPERTS: u32 = 256;
pub const TOP_K: u32 = 8;
pub const MOE_INTER: u32 = 512;
pub const SHARED_INTER: u32 = 512;
pub const VOCAB: u32 = 248320;
pub const EOS_TOKEN_ID: u32 = 248044;
pub const RMS_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 10_000_000.0;
pub const MAX_BATCH: u32 = 512;
pub const MTP_SPEC_BATCH: u32 = 2;
pub const MAX_MOE_TILES: u32 = 512; // Provable upper bound for S=512, TILE_T=16: (4096 + 15*256)/16 = 496 <= 512
comptime {
    if (NUM_EXPERTS != 256) @compileError("qwen4_moe_group assumes NUM_EXPERTS == 256");
    if (MAX_MOE_TILES < (MAX_BATCH * TOP_K + 15 * NUM_EXPERTS) / 16) {
        @compileError("MAX_MOE_TILES is below worst-case tile bound for MAX_BATCH");
    }
}
pub const GEMM_S_MIN: u32 = 16;
pub const MAX_CANDS: u32 = 512;
pub const MAX_SPLIT_SLOTS: u32 = 2048;
pub const MAX_SUPPORTED_CTX: u32 = 1_048_576;

pub const PLE_SHARDS: usize = 128;
pub const PLE_ROWS_PER_SHARD: u64 = 1250028;
pub const PLE_HEADS: usize = 16;
pub const PLE_HEAD_DIM: usize = 128;

pub const ExecMode = enum {
    chained,
    flat,
    immediate,
};

pub const InitOptions = struct {
    max_ctx: u32 = 4096,
    kv_q8: bool = true,
    load_mtp: bool = false,
    skip_ple_madvise: bool = false,
    /// Optional pre-packed `.tako` v1 binary cache (verified against `model_dir` fingerprint).
    cache_path: ?[]const u8 = null,
    /// Optional VRAM cap in MiB (`0` = auto; triggers NV-7B tiered MoE when `< 21.5 GiB`).
    vram_budget_mb: u64 = 0,
    /// Enable CPU+GPU Hybrid MoE (VRAM hot experts on GPU || RAM cold experts on AVX2/FMA CPU pool).
    hybrid_moe: bool = false,
    /// Worker thread count for `CpuMoePool` (`0` = auto).
    cpu_threads: usize = 0,
    /// Enable live hardware `DMA_COPY` hot-expert promotion (`Cold -> Loading -> Resident -> Retiring -> Cold`).
    enable_dma_promote: bool = true,
    /// Number of multi-slot compact KV+GDN archive slots (`0` disables archiving).
    kv_archive_slots: usize = kv_archive.DEFAULT_SLOTS,
};

pub const QuantLinear = struct {
    w: u64,
    s: u64,
    b: u64,
};

const HcWeights = struct {
    hc_norm: u64,
    down: QuantLinear,
    up: QuantLinear,
    inject: QuantLinear,
};

const PleWeights = struct {
    key_proj: QuantLinear,
    value_proj: QuantLinear,
    norm_key: u64,
    norm_query: u64,
    norm_conv: u64,
    conv1d_w: u64,
};

const LayerWeights = struct {
    is_full_attn: bool,
    has_ple: bool,
    gdn_idx: usize,
    attn_idx: usize,

    attn_hc: HcWeights,
    mlp_hc: HcWeights,

    in_proj_qkv: QuantLinear,
    in_proj_z: QuantLinear,
    in_proj_a: QuantLinear,
    in_proj_b: QuantLinear,
    out_proj_gdn: QuantLinear,
    gdn_conv_w: u64,
    gdn_A_log: u64,
    gdn_dt_bias: u64,
    gdn_norm_w: u64,

    q_proj: QuantLinear,
    k_proj: QuantLinear,
    v_proj: QuantLinear,
    o_proj: QuantLinear,
    q_norm: u64,
    k_norm: u64,

    router_w: u64,
    sw_gate: QuantLinear,
    sw_up: QuantLinear,
    sw_down: QuantLinear,
    expert_table_va: u64 = 0,
    tier_layer_idx: u16 = 0,
    sh_gate: QuantLinear,
    sh_up: QuantLinear,
    sh_down: QuantLinear,
    sh_expert_gate: QuantLinear,
};

const MtpWeights = struct {
    pre_fc_norm_embedding: u64,
    pre_fc_norm_hidden: u64,
    fc_embedding: QuantLinear,
    fc_hidden: QuantLinear,
    layer: LayerWeights,
    final_mixer: HcWeights,
};

const Qwen4Kernels = struct {
    embed_affine8: hal.nv_compute.LoadedKernel = .{},
    qmm_affine8: hal.nv_compute.LoadedKernel = .{},
    qmm_affine8_s2: hal.nv_compute.LoadedKernel = .{},
    ple_gate: hal.nv_compute.LoadedKernel = .{},
    ple_conv: hal.nv_compute.LoadedKernel = .{},
    hc_norm_down: hal.nv_compute.LoadedKernel = .{},
    hc_norm_down_d: hal.nv_compute.LoadedKernel = .{},
    hc_norm_down_s2_d: hal.nv_compute.LoadedKernel = .{},
    hc_fuse: hal.nv_compute.LoadedKernel = .{},
    hc_up_s2: hal.nv_compute.LoadedKernel = .{},
    gdn_conv: hal.nv_compute.LoadedKernel = .{},
    gdn_delta: hal.nv_compute.LoadedKernel = .{},
    rmsnorm_gated: hal.nv_compute.LoadedKernel = .{},
    attn_qk_rope: hal.nv_compute.LoadedKernel = .{},
    attn_sdpa: hal.nv_compute.LoadedKernel = .{},
    attn_qk_rope_q8: hal.nv_compute.LoadedKernel = .{},
    attn_sdpa_q8: hal.nv_compute.LoadedKernel = .{},
    moe_router: hal.nv_compute.LoadedKernel = .{},
    sh_gate_up: hal.nv_compute.LoadedKernel = .{},
    sh_gate_up_s2: hal.nv_compute.LoadedKernel = .{},
    moe_gate_up: hal.nv_compute.LoadedKernel = .{},
    moe_gate_up_s2: hal.nv_compute.LoadedKernel = .{},
    moe_down_fused: hal.nv_compute.LoadedKernel = .{},
    moe_down_fused_s2: hal.nv_compute.LoadedKernel = .{},
    qmm_affine6: hal.nv_compute.LoadedKernel = .{},
    qmm_affine6_s1: hal.nv_compute.LoadedKernel = .{},
    qmm_affine6_s2: hal.nv_compute.LoadedKernel = .{},
    argmax_fast: hal.nv_compute.LoadedKernel = .{},
    mtp_prep: hal.nv_compute.LoadedKernel = .{},
    cand_compact: hal.nv_compute.LoadedKernel = .{},
    qmm_affine8_gemm: hal.nv_compute.LoadedKernel = .{},
    sh_gate_up_gemm: hal.nv_compute.LoadedKernel = .{},
    moe_router_gemm: hal.nv_compute.LoadedKernel = .{},
    moe_group: hal.nv_compute.LoadedKernel = .{},
    moe_gate_up_gemm: hal.nv_compute.LoadedKernel = .{},
    moe_down_gemm: hal.nv_compute.LoadedKernel = .{},
    moe_combine_s: hal.nv_compute.LoadedKernel = .{},
    moe_gate_up_tier: hal.nv_compute.LoadedKernel = .{},
    moe_down_fused_tier: hal.nv_compute.LoadedKernel = .{},
    attn_prefill_q8: hal.nv_compute.LoadedKernel = .{},
    attn_prefill_bf16: hal.nv_compute.LoadedKernel = .{},

    fn loadAll(dev: *hal.Device) !Qwen4Kernels {
        var k: Qwen4Kernels = .{};
        errdefer k.unloadAll(dev);
        const isa = dev.caps.isa;
        inline for (std.meta.fields(Qwen4Kernels)) |f| {
            const kid: nv_reg.KernelId = @field(nv_reg.KernelId, "qwen4_" ++ f.name);
            const art = try nv_reg.getKernel(isa, kid);
            @field(k, f.name) = try dev.loadKernel(art.cubin, art.entry);
        }
        return k;
    }

    fn unloadAllChecked(self: *Qwen4Kernels, dev: *hal.Device) !void {
        var had_err = false;
        inline for (std.meta.fields(Qwen4Kernels)) |f| {
            const kp = &@field(self, f.name);
            if (kp.loaded) {
                dev.unloadKernelChecked(kp) catch {
                    had_err = true;
                };
            }
        }
        if (had_err) return error.KernelUnloadFailed;
    }

    fn unloadAll(self: *Qwen4Kernels, dev: *hal.Device) void {
        self.unloadAllChecked(dev) catch {};
    }
};

const PleShardMmap = struct {
    // Safetensors payloads are NOT guaranteed 4-byte or 2-byte aligned inside the mmap!
    w_ptr: [*]align(1) const u32,
    s_ptr: [*]align(1) const u16,
    b_ptr: [*]align(1) const u16,
};

const PleMmapTable = struct {
    allocator: std.mem.Allocator,
    mapped_files: std.ArrayListUnmanaged(safetensors.SafetensorsFile) = .empty,
    shards: [PLE_SHARDS]PleShardMmap = undefined,
    mults: [3]i64 = undefined,
    sizes: [PLE_HEADS]i64 = undefined,
    offsets: [PLE_HEADS]i64 = undefined,
    weight_scale: f32 = 1.0,
    skip_madvise: bool = false,

    const MADV_RANDOM: u32 = 1;
    const MADV_WILLNEED: u32 = 3;
    const MADV_HUGEPAGE: u32 = 14;

    const EXPECTED_W_BYTES: usize = PLE_ROWS_PER_SHARD * 16 * 4;
    const EXPECTED_SB_BYTES: usize = PLE_ROWS_PER_SHARD * 4 * 2;

    fn init(allocator: std.mem.Allocator, model_dir: []const u8, store: *const weights_mod.WeightStore, skip_madvise: bool) !PleMmapTable {
        const idx_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{model_dir});
        defer allocator.free(idx_path);
        const idx_bytes = try weights_mod.readAllFileLinux(allocator, idx_path);
        defer allocator.free(idx_bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
        defer parsed.deinit();
        const root_obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };
        const wmap_val = root_obj.get("weight_map") orelse return error.InvalidModelIndex;
        const wmap = switch (wmap_val) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };

        var ple_files_set = std.StringHashMap(void).init(allocator);
        defer ple_files_set.deinit();
        var it = wmap.iterator();
        while (it.next()) |e| {
            if (std.mem.indexOf(u8, e.key_ptr.*, ".ngram_embedding.shards.") != null) {
                const sname = switch (e.value_ptr.*) {
                    .string => |s| s,
                    else => return error.InvalidModelIndex,
                };
                try ple_files_set.put(sname, {});
            }
        }

        var self: PleMmapTable = .{ .allocator = allocator, .skip_madvise = skip_madvise };
        errdefer self.deinit();

        var seen_w = [_]bool{false} ** PLE_SHARDS;
        var seen_s = [_]bool{false} ** PLE_SHARDS;
        var seen_b = [_]bool{false} ** PLE_SHARDS;

        var fit = ple_files_set.keyIterator();
        while (fit.next()) |sname_ptr| {
            const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, sname_ptr.* });
            defer allocator.free(full);
            try self.mapped_files.ensureUnusedCapacity(allocator, 1);
            const sf = try safetensors.SafetensorsFile.open(allocator, full);
            _ = linux.madvise(@constCast(sf.mapped.ptr), sf.mapped.len, MADV_RANDOM);
            _ = linux.madvise(@constCast(sf.mapped.ptr), sf.mapped.len, MADV_HUGEPAGE);
            self.mapped_files.appendAssumeCapacity(sf);
            const sf_ref = &self.mapped_files.items[self.mapped_files.items.len - 1];

            for (sf_ref.tensors) |t| {
                const needle = ".ngram_embedding.shards.";
                const pos = std.mem.indexOf(u8, t.name, needle) orelse continue;
                const rest = t.name[pos + needle.len ..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
                const sid = try std.fmt.parseInt(usize, rest[0..dot], 10);
                if (sid >= PLE_SHARDS) return error.InvalidPleShard;
                const field = rest[dot + 1 ..];
                const bytes = sf_ref.tensorBytes(t);
                if (std.mem.eql(u8, field, "weight")) {
                    if (bytes.len != EXPECTED_W_BYTES or seen_w[sid]) return error.InvalidPleShard;
                    self.shards[sid].w_ptr = @ptrCast(bytes.ptr);
                    seen_w[sid] = true;
                } else if (std.mem.eql(u8, field, "scales")) {
                    if (bytes.len != EXPECTED_SB_BYTES or seen_s[sid]) return error.InvalidPleShard;
                    self.shards[sid].s_ptr = @ptrCast(bytes.ptr);
                    seen_s[sid] = true;
                } else if (std.mem.eql(u8, field, "biases")) {
                    if (bytes.len != EXPECTED_SB_BYTES or seen_b[sid]) return error.InvalidPleShard;
                    self.shards[sid].b_ptr = @ptrCast(bytes.ptr);
                    seen_b[sid] = true;
                }
            }
        }
        for (0..PLE_SHARDS) |i| {
            if (!seen_w[i] or !seen_s[i] or !seen_b[i]) return error.MissingPleShard;
        }

        const mult_t = try store.require("language_model.model.layers.1.ple.ple_embedding.layer_multipliers");
        const size_t = try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes");
        const off_t = try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets");
        const ws_t = try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale");

        const mult_b = try store.hostPtr(mult_t);
        const size_b = try store.hostPtr(size_t);
        const off_b = try store.hostPtr(off_t);
        const ws_b = try store.hostPtr(ws_t);
        if (mult_b.len < 3 * 8 or size_b.len < PLE_HEADS * 8 or off_b.len < PLE_HEADS * 8 or ws_b.len < 2) {
            return error.InvalidPleMetadata;
        }

        const total_rows: u64 = @as(u64, PLE_SHARDS) * PLE_ROWS_PER_SHARD;
        for (0..3) |i| self.mults[i] = std.mem.readInt(i64, mult_b[i * 8 ..][0..8], .little);
        for (0..PLE_HEADS) |i| {
            self.sizes[i] = std.mem.readInt(i64, size_b[i * 8 ..][0..8], .little);
            self.offsets[i] = std.mem.readInt(i64, off_b[i * 8 ..][0..8], .little);
            if (self.sizes[i] <= 0 or self.offsets[i] < 0) return error.InvalidPleMetadata;
            const end_row = std.math.add(u64, @intCast(self.offsets[i]), @intCast(self.sizes[i])) catch return error.InvalidPleMetadata;
            if (end_row > total_rows) return error.InvalidPleMetadata;
        }
        const ws_raw: u16 = std.mem.readInt(u16, ws_b[0..2], .little);
        self.weight_scale = weights_mod.bf16ToF32(ws_raw);
        if (!std.math.isFinite(self.weight_scale)) return error.InvalidPleMetadata;
        return self;
    }

    fn deinit(self: *PleMmapTable) void {
        for (self.mapped_files.items) |*f| f.deinit();
        self.mapped_files.clearAndFree(self.allocator);
    }

    /// Computes PLE embeddings for `tokens[0..S]` without mutating caller's committed `prev`!
    /// Writes full `[prev0, prev1, tokens...]` into `out_hist` and returns the next `[prev0, prev1]`.
    fn lookupBatchStaged(
        self: *const PleMmapTable,
        tokens: []const u32,
        prev: [2]u32,
        out_hist: *[2 + MAX_BATCH]u32,
        dst_bf16: [*]u16,
    ) [2]u32 {
        const S = tokens.len;
        std.debug.assert(S >= 1 and S <= MAX_BATCH);
        out_hist[0] = prev[0];
        out_hist[1] = prev[1];
        for (tokens, 0..) |t, i| out_hist[2 + i] = t;
        const next_prev: [2]u32 = .{ out_hist[S], out_hist[S + 1] };

        const eos = EOS_TOKEN_ID;
        const ws = self.weight_scale;
        const page_sz: usize = std.heap.pageSize();
        const page_mask: usize = ~(page_sz - 1);

        var coords_sid: [MAX_BATCH][PLE_HEADS]u16 = undefined;
        var coords_rin: [MAX_BATCH][PLE_HEADS]u32 = undefined;

        for (0..S) |t| {
            const t0: i64 = @intCast(out_hist[2 + t]);
            const t1: i64 = @intCast(out_hist[1 + t]);
            const t2_raw = out_hist[0 + t];
            const t2: i64 = @intCast(if (out_hist[1 + t] == eos) eos else t2_raw);

            const m0 = t0 *% self.mults[0];
            const m1 = t1 *% self.mults[1];
            const h2: u64 = @bitCast(m0 ^ m1);
            const h3: u64 = @bitCast((m0 ^ m1) ^ (t2 *% self.mults[2]));

            for (0..PLE_HEADS) |h| {
                const hval = if (h < 8) h2 else h3;
                const local_row = hval % @as(u64, @intCast(self.sizes[h]));
                const global_row = @as(u64, @intCast(self.offsets[h])) + local_row;
                const sid: usize = @intCast(global_row / PLE_ROWS_PER_SHARD);
                const r_in: usize = @intCast(global_row % PLE_ROWS_PER_SHARD);
                coords_sid[t][h] = @intCast(sid);
                coords_rin[t][h] = @intCast(r_in);

                if (!self.skip_madvise and S > 1) {
                    const sh = self.shards[sid];
                    const w_start = @intFromPtr(sh.w_ptr + r_in * 16);
                    const w_end = w_start + 63;
                    const wa = w_start & page_mask;
                    const wa_len = ((w_end & page_mask) - wa) + page_sz;
                    const s_start = @intFromPtr(sh.s_ptr + r_in * 4);
                    const sa = s_start & page_mask;
                    const sa_len = (((s_start + 7) & page_mask) - sa) + page_sz;
                    const b_start = @intFromPtr(sh.b_ptr + r_in * 4);
                    const ba = b_start & page_mask;
                    const ba_len = (((b_start + 7) & page_mask) - ba) + page_sz;
                    _ = linux.madvise(@ptrFromInt(wa), wa_len, MADV_WILLNEED);
                    _ = linux.madvise(@ptrFromInt(sa), sa_len, MADV_WILLNEED);
                    _ = linux.madvise(@ptrFromInt(ba), ba_len, MADV_WILLNEED);
                }
            }
        }

        for (0..S) |t| {
            const out_row = dst_bf16 + t * DIM;
            for (0..PLE_HEADS) |h| {
                const sid: usize = coords_sid[t][h];
                const r_in: usize = coords_rin[t][h];
                const sh = self.shards[sid];
                const w_row = sh.w_ptr + r_in * 16;
                const s_row = sh.s_ptr + r_in * 4;
                const b_row = sh.b_ptr + r_in * 4;
                const dst_h = out_row + h * PLE_HEAD_DIM;

                for (0..4) |g| {
                    const sc = weights_mod.bf16ToF32(s_row[g]) * ws;
                    const bi = weights_mod.bf16ToF32(b_row[g]) * ws;
                    for (0..4) |wi| {
                        const packed_w = w_row[g * 4 + wi];
                        const base_d = g * 32 + wi * 8;
                        inline for (0..8) |ni| {
                            const nib: f32 = @floatFromInt((packed_w >> @intCast(ni * 4)) & 0xF);
                            dst_h[base_d + ni] = weights_mod.f32ToBf16(nib * sc + bi);
                        }
                    }
                }
            }
        }
        return next_prev;
    }
};

const IoLayout = struct {
    tok_ids: u64, // u32 [MAX_BATCH]
    step_ctrl: u64, // u32 [64]: +0=trunk_pos, +64B(u32[16])=mtp_pos_qk, +128B(u32[32])=mtp_pos_sdpa
    ple_emb: u64, // bf16 [MAX_BATCH, 2048]
    out_tok: u64, // u32 [MAX_BATCH]
    out_val: u64, // f32 [MAX_BATCH]
    mtp_draft_toks: u64, // u32 [MAX_BATCH]
    cand_delta: u64, // f32 [1]: dynamic delta (<=0 skips cand_compact)
    cand_cnt: u64, // u32 [2]
    cand_ids: u64, // u32 [2 * MAX_CANDS]
    cand_vals: u64, // f32 [2 * MAX_CANDS]
    tier_top8_all: u64, // u32 [NUM_LAYERS * TOP_K] (1280 B routing telemetry for DMA_COPY promotion)
    hybrid_mixed: u64, // bf16 [DIM] (4 KiB activation for CPU SIMD cold experts)
    hybrid_idx: u64, // u32 [TOP_K] (32 B)
    hybrid_w: u64, // f32 [TOP_K] (32 B)
    hybrid_cpu_out: u64, // f32 [DIM] (8 KiB CPU cold-expert weighted sum)
    total_size: u64,

    fn compute() IoLayout {
        var off: u64 = 0;
        const alloc = struct {
            fn next(cur: *u64, bytes: u64) u64 {
                const start = cur.*;
                cur.* = (start + bytes + 255) & ~@as(u64, 255);
                return start;
            }
        }.next;
        var l: IoLayout = undefined;
        l.tok_ids = alloc(&off, MAX_BATCH * 4);
        l.step_ctrl = alloc(&off, 256);
        l.ple_emb = alloc(&off, MAX_BATCH * DIM * 2);
        l.out_tok = alloc(&off, MAX_BATCH * 4);
        l.out_val = alloc(&off, MAX_BATCH * 4);
        l.mtp_draft_toks = alloc(&off, MAX_BATCH * 4);
        l.cand_delta = alloc(&off, 64);
        l.cand_cnt = alloc(&off, 2 * 4);
        l.cand_ids = alloc(&off, 2 * MAX_CANDS * 4);
        l.cand_vals = alloc(&off, 2 * MAX_CANDS * 4);
        l.tier_top8_all = alloc(&off, NUM_LAYERS * TOP_K * 4);
        l.hybrid_mixed = alloc(&off, DIM * 2);
        l.hybrid_idx = alloc(&off, TOP_K * 4);
        l.hybrid_w = alloc(&off, TOP_K * 4);
        l.hybrid_cpu_out = alloc(&off, DIM * 4);
        l.total_size = off;
        return l;
    }
};

const VramScratchLayout = struct {
    hyper: u64,
    hc_normed: u64,
    hc_down_act: u64,
    hc_inject: u64,
    mixed: u64,
    block_out: u64,

    ple_emb_vram: u64,
    ple_key: u64,
    ple_val: u64,
    ple_gated: u64,
    ple_conv_in: u64,
    ple_conv_state: u64,
    ple_conv_hist: u64,

    gdn_qkv: u64,
    gdn_qkv_silu: u64,
    gdn_z: u64,
    gdn_a: u64,
    gdn_b: u64,
    gdn_y: u64,
    gdn_norm_out: u64,
    gdn_sync: u64,

    attn_qg: u64,
    attn_q: u64,
    attn_k: u64,
    attn_v: u64,
    attn_out: u64,
    attn_split: u64,

    router_logits: u64,
    router_sync: u64,
    top8_idx: u64,
    top8_w: u64,
    moe_mid: u64,
    moe_out: u64,
    moe_tile_expert: u64,
    moe_tile_count: u64,
    moe_tile_sk: u64,
    moe_num_tiles: u64,
    sh_mid: u64,
    sh_out: u64,
    sh_egate: u64,

    mtp_hidden_in: u64,
    mtp_prev_tail: u64,
    mtp_own_hidden: u64,
    mtp_spec_toks: u64,

    logits_bf16: u64, // 2 * VOCAB * 2 (trunk S=1 or S=2 logits; preserved intact across MTP!)
    mtp_logits_bf16: u64, // 1 * VOCAB * 2 (dedicated MTP draft logits)
    argmax_part_val: u64, // 2 * 64 * 4
    argmax_part_idx: u64, // 2 * 64 * 4
    total_size: u64,

    fn compute() VramScratchLayout {
        const B: u64 = MAX_BATCH;
        var off: u64 = 0;
        const alloc = struct {
            fn next(cur: *u64, bytes: u64) u64 {
                const start = cur.*;
                cur.* = (start + bytes + 255) & ~@as(u64, 255);
                return start;
            }
        }.next;
        var l: VramScratchLayout = undefined;
        l.hyper = alloc(&off, B * HC_DIM * 2);
        l.hc_normed = alloc(&off, B * HC_DIM * 2);
        l.hc_down_act = alloc(&off, B * HC_LOWRANK * 2);
        l.hc_inject = alloc(&off, B * HC_COUNT * 4);
        l.mixed = alloc(&off, B * DIM * 2);
        l.block_out = alloc(&off, B * DIM * 2);

        l.ple_emb_vram = alloc(&off, B * DIM * 2);
        l.ple_key = alloc(&off, B * HC_DIM * 2);
        l.ple_val = alloc(&off, B * DIM * 2);
        l.ple_gated = alloc(&off, B * HC_DIM * 2);
        l.ple_conv_in = alloc(&off, B * HC_DIM * 2);
        l.ple_conv_state = alloc(&off, 9 * HC_DIM * 2);
        l.ple_conv_hist = alloc(&off, (9 + B) * HC_DIM * 2);

        l.gdn_qkv = alloc(&off, B * GDN_CONV_DIM * 2);
        l.gdn_qkv_silu = alloc(&off, B * GDN_CONV_DIM * 2);
        l.gdn_z = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_a = alloc(&off, B * GDN_NV * 2);
        l.gdn_b = alloc(&off, B * GDN_NV * 2);
        l.gdn_y = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_norm_out = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_sync = alloc(&off, 1024 + B * GDN_NV * 8 * 4);

        l.attn_qg = alloc(&off, B * ATTN_QG_DIM * 2);
        l.attn_q = alloc(&off, B * ATTN_Q_DIM * 2);
        l.attn_k = alloc(&off, B * ATTN_KV_DIM * 2);
        l.attn_v = alloc(&off, B * ATTN_KV_DIM * 2);
        l.attn_out = alloc(&off, B * ATTN_Q_DIM * 2);
        l.attn_split = alloc(&off, @as(u64, MAX_SPLIT_SLOTS) * ATTN_NH * 260 * 4);

        l.router_logits = alloc(&off, B * NUM_EXPERTS * 4);
        l.router_sync = alloc(&off, B * 128);
        l.top8_idx = alloc(&off, B * TOP_K * 4);
        l.top8_w = alloc(&off, B * TOP_K * 4);
        l.moe_mid = alloc(&off, B * TOP_K * MOE_INTER * 2);
        l.moe_out = alloc(&off, B * TOP_K * DIM * 2);
        l.moe_tile_expert = alloc(&off, @as(u64, MAX_MOE_TILES) * 4);
        l.moe_tile_count = alloc(&off, @as(u64, MAX_MOE_TILES) * 4);
        l.moe_tile_sk = alloc(&off, @as(u64, MAX_MOE_TILES) * 16 * 4);
        l.moe_num_tiles = alloc(&off, 32);
        l.sh_mid = alloc(&off, B * SHARED_INTER * 2);
        l.sh_out = alloc(&off, B * DIM * 2);
        l.sh_egate = alloc(&off, B * 2);

        l.mtp_hidden_in = alloc(&off, B * HC_DIM * 2);
        l.mtp_prev_tail = alloc(&off, HC_DIM * 2);
        l.mtp_own_hidden = alloc(&off, HC_DIM * 2);
        l.mtp_spec_toks = alloc(&off, B * 4);

        l.logits_bf16 = alloc(&off, 2 * VOCAB * 2);
        l.mtp_logits_bf16 = alloc(&off, VOCAB * 2);
        l.argmax_part_val = alloc(&off, 2 * 64 * 4);
        l.argmax_part_idx = alloc(&off, 2 * 64 * 4);
        l.total_size = off;
        return l;
    }
};

const GdnCacheEntry = struct {
    conv_addr: u64,
    hist_addr: u64,
    spec_qkv_addr: u64,
    spec_a_addr: u64,
    spec_b_addr: u64,
    state_off: u64, // offset inside one bank of gdn_state_slab
};

const AttnCacheEntry = struct {
    k_addr: u64,
    v_addr: u64,
    k_scale_addr: u64,
    v_scale_addr: u64,
    kv_stride: u32,
};

fn shouldFoldOne(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".hc_norm.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_key.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_query.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_conv.weight") or
        std.mem.endsWith(u8, name, ".self_attn.q_norm.weight") or
        std.mem.endsWith(u8, name, ".self_attn.k_norm.weight") or
        std.mem.endsWith(u8, name, "pre_fc_norm_embedding.weight") or
        std.mem.endsWith(u8, name, "pre_fc_norm_hidden.weight");
}

fn shouldKeepHostOnly(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ple.ple_embedding.") != null;
}

fn shouldKeepHostOnlyTiered(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ple.ple_embedding.") != null or
        std.mem.indexOf(u8, name, ".embed_tokens.") != null;
}

fn zeroVramBuf(dev: *hal.Device, dst: *hal.buffer.Buffer, zero_stg: *hal.buffer.Buffer, off: u64, len: u64) !void {
    const chunk = zero_stg.requested_size;
    var pos: u64 = 0;
    while (pos < len) {
        const take = @min(len - pos, chunk);
        try dev.copySync(dst, off + pos, zero_stg, 0, take, 10_000_000_000);
        pos += take;
    }
}

pub const StepResult = struct {
    next_tok: u32,
    max_logit: f32,
    dispatches: u32,
};

pub const VerifyDraftResult = struct {
    tok0: u32,
    tok1: u32,
    logit0: f32,
    logit1: f32,
    spec_next_draft: u32,
    dispatches: u32,
};

const DispatchSink = struct {
    target: union(enum) {
        graph: *hal.nv_replay.NvReplayGraph,
        immediate: *hal.Device,
    },
    count: u32 = 0,

    fn dispatch(self: *DispatchSink, kern: *const hal.nv_compute.LoadedKernel, grid: [3]u32, block: [3]u32, args_ptr: anytype) !void {
        const args_bytes = std.mem.asBytes(args_ptr);
        switch (self.target) {
            .graph => |g| {
                _ = try g.addDispatch(kern, grid, block, args_bytes, 0);
            },
            .immediate => |dev| {
                dev.dispatchSync(kern, grid, block, args_bytes, 0, 10_000_000_000) catch |e| {
                    std.debug.print("  [IMMEDIATE FAULT] dispatch #{d} grid=({d},{d},{d}) block=({d},{d},{d}) err={s}\n", .{
                        self.count, grid[0], grid[1], grid[2], block[0], block[1], block[2], @errorName(e),
                    });
                    return e;
                };
            },
        }
        self.count += 1;
    }

    fn barrier(self: *DispatchSink) void {
        switch (self.target) {
            .graph => |g| g.addBarrier(),
            .immediate => {},
        }
    }

    fn sysBarrier(self: *DispatchSink) void {
        switch (self.target) {
            .graph => |g| g.addSysBarrier(),
            .immediate => {},
        }
    }
};

pub const Qwen4Nv = struct {
    allocator: std.mem.Allocator,
    dev: *hal.Device,
    store: weights_mod.WeightStore,
    tier_mgr: ?nv_tier.NvExpertTierManager = null,
    cpu_pool: ?cpu_moe.CpuMoePool = null,
    hybrid_moe: bool = false,
    enable_dma_promote: bool = true,
    ple_table: PleMmapTable,
    kernels: Qwen4Kernels,

    io_layout: IoLayout,
    io_buf: hal.buffer.Buffer,
    zero_stg: hal.buffer.Buffer,
    logits_host_stg: hal.buffer.Buffer,
    snap_stg: hal.buffer.Buffer,
    cand_delta: f32 = 0.0,

    sl: VramScratchLayout,
    vram_scratch: hal.buffer.Buffer,
    gdn_state_slab: hal.buffer.Buffer,
    gdn_state_bank_stride: u64,
    gdn_conv_slab: hal.buffer.Buffer,
    attn_kv_slab: hal.buffer.Buffer,
    mtp_kv_slab: ?hal.buffer.Buffer = null,
    gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry,
    attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry,
    mtp_kv_cache: AttnCacheEntry = .{ .k_addr = 0, .v_addr = 0, .k_scale_addr = 0, .v_scale_addr = 0, .kv_stride = 0 },

    embed_tokens: QuantLinear,
    final_mixer: HcWeights,
    lm_head: QuantLinear,
    ple: PleWeights,
    layers: [NUM_LAYERS]LayerWeights,
    mtp: ?MtpWeights = null,

    kv_q8: bool,
    max_ctx: u32,
    pos: u32 = 0,
    mtp_pos: u32 = 0,
    gdn_state_buf_idx: u1 = 0,
    kv_gen: u64 = 1,
    ple_prev_toks: [2]u32 = .{ EOS_TOKEN_ID, EOS_TOKEN_ID },
    ple_tok_hist: [2 + MAX_BATCH]u32 = [_]u32{EOS_TOKEN_ID} ** (2 + MAX_BATCH),
    mtp_verify_pending: bool = false,
    mtp_ready: bool = false,
    mtp_redraft_ready: bool = false,
    mtp_pending_pos0: u32 = 0,
    mtp_pending_bank: u1 = 0,
    poisoned: bool = false,

    // Multi-slot compact KV+GDN archive (VRAM-first when spare VRAM permits, Host-RAM fallback)
    kv_archive_slots: usize = 0,
    kv_archive_vram_budget: u64 = 0,
    kv_archive_vram_used: u64 = 0,
    kv_archive_host_used: u64 = 0,
    kv_archive_seq: u64 = 0,
    kv_archive: [kv_archive.MAX_SLOTS]?KvArchiveEntry = .{null} ** kv_archive.MAX_SLOTS,

    // Compiled VRAM-resident S=1 decode graphs: [mode_idx: 0=chained, 1=flat][gdn_buf_idx: 0..1][split_bucket: 0..5]
    s1_graphs: [2][2][6]?hal.nv_replay.NvReplayGraph = .{
        .{ .{ null, null, null, null, null, null }, .{ null, null, null, null, null, null } },
        .{ .{ null, null, null, null, null, null }, .{ null, null, null, null, null, null } },
    },

    // Compiled VRAM-resident S=2 fused verify+draft1 graphs: [gdn_buf_idx: 0..1][split_bucket: 0..5]
    s2_mtp_graphs: [2][6]?hal.nv_replay.NvReplayGraph = .{
        .{ null, null, null, null, null, null },
        .{ null, null, null, null, null, null },
    },

    // Compiled VRAM-resident S=MAX_BATCH prefill graphs:
    // [gdn_buf_idx: 0..1][split_idx: 0=(bk<3,1split), 1=(bk>=3,4splits)][is_last: 0=mid, 1=last]
    prefill512_graphs: [2][2][2]?hal.nv_replay.NvReplayGraph = .{
        .{ .{ null, null }, .{ null, null } },
        .{ .{ null, null }, .{ null, null } },
    },

    // Compiled VRAM-resident S=MAX_BATCH MTP-observe prefill graphs:
    // [gdn_buf_idx: 0..1][split_idx: 0..1][is_first: 0=cont, 1=first][is_last: 0=mid, 1=last]
    prefill512_mtp_graphs: [2][2][2][2]?hal.nv_replay.NvReplayGraph = .{
        .{ .{ .{ null, null }, .{ null, null } }, .{ .{ null, null }, .{ null, null } } },
        .{ .{ .{ null, null }, .{ null, null } }, .{ .{ null, null }, .{ null, null } } },
    },

    // Compiled VRAM-resident MTP rollback+draft graphs: [gdn_buf_idx][bucket][draft_next: 0=obs_only, 1=draft]
    rollback_graphs: [2][6][2]?hal.nv_replay.NvReplayGraph = .{
        .{ .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null } },
        .{ .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null } },
    },

    // Compiled per-layer pre-MoE graphs for CPU+GPU Hybrid MoE (`NV-7B`): [gdn_buf_idx][bucket][layer]
    hybrid_pre_graphs: [2][6][NUM_LAYERS]?hal.nv_replay.NvReplayGraph = .{
        .{.{null} ** NUM_LAYERS} ** 6,
        .{.{null} ** NUM_LAYERS} ** 6,
    },
    hybrid_head_graph: ?hal.nv_replay.NvReplayGraph = null,

    const STEP_TIMEOUT_NS: u64 = 10_000_000_000;

    fn loadQuantChecked(store: *const weights_mod.WeightStore, comptime fmt: []const u8, args: anytype, M: u64, K: u64, bits: u64, group_size: u64) !QuantLinear {
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        const p = try std.fmt.bufPrint(&b1, fmt, args);
        const wk = try std.fmt.bufPrint(&b2, "{s}.weight", .{p});
        const wt = try store.require(wk);
        const sk = try std.fmt.bufPrint(&b2, "{s}.scales", .{p});
        const st = try store.require(sk);
        const bk = try std.fmt.bufPrint(&b2, "{s}.biases", .{p});
        const bt = try store.require(bk);

        const exp_w = M * (K * bits / 8);
        const exp_sb = M * (K / group_size) * 2;
        if (wt.bytes != exp_w or st.bytes != exp_sb or bt.bytes != exp_sb) {
            return error.TensorShapeMismatch;
        }
        return .{ .w = wt.addr, .s = st.addr, .b = bt.addr };
    }

    fn loadFoldedNormChecked(store: *const weights_mod.WeightStore, comptime fmt: []const u8, args: anytype, elems: u64) !u64 {
        const t = try store.requireFmt(fmt, args);
        if (!t.folded_one) return error.ExpectedFoldedNorm;
        if (!std.mem.eql(u8, t.dtype, "BF16")) return error.TensorDtypeMismatch;
        if (t.bytes != elems * 2) return error.TensorShapeMismatch;
        return t.addr;
    }

    fn requireBf16Checked(
        store: *const weights_mod.WeightStore,
        comptime fmt: []const u8,
        args: anytype,
        expected_shape: []const u64,
    ) !u64 {
        const t = try store.requireFmt(fmt, args);
        if (!std.mem.eql(u8, t.dtype, "BF16")) return error.TensorDtypeMismatch;
        if (t.ndim != expected_shape.len) return error.TensorShapeMismatch;
        var elems: u64 = 1;
        for (expected_shape, 0..) |dim, d| {
            if (t.shape[d] != dim) return error.TensorShapeMismatch;
            elems *= dim;
        }
        if (t.bytes != elems * 2) return error.TensorShapeMismatch;
        return t.addr;
    }

    fn loadHc(store: *const weights_mod.WeightStore, comptime prefix_fmt: []const u8, args: anytype, has_inject: bool) !HcWeights {
        var b1: [256]u8 = undefined;
        const p = try std.fmt.bufPrint(&b1, prefix_fmt, args);
        return .{
            .hc_norm = try loadFoldedNormChecked(store, "{s}.hc_norm.weight", .{p}, HC_DIM),
            .down = try loadQuantChecked(store, "{s}.input_mix_weight_down", .{p}, HC_LOWRANK, HC_DIM, 8, 64),
            .up = try loadQuantChecked(store, "{s}.input_mix_weight_up", .{p}, HC_DIM, HC_LOWRANK, 8, 64),
            .inject = if (has_inject) try loadQuantChecked(store, "{s}.block_inject_weight", .{p}, HC_COUNT, HC_DIM, 8, 64) else .{ .w = 0, .s = 0, .b = 0 },
        };
    }

    fn loadFullAttnMoELayer(store: *const weights_mod.WeightStore, comptime prefix_fmt: []const u8, args: anytype, tiered: bool, tier_table_va: u64, tier_layer_idx: u16) !LayerWeights {
        var b1: [256]u8 = undefined;
        const p = try std.fmt.bufPrint(&b1, prefix_fmt, args);
        var lw: LayerWeights = std.mem.zeroes(LayerWeights);
        lw.is_full_attn = true;
        lw.attn_hc = try loadHc(store, "{s}.attn_hyper_connection", .{p}, true);
        lw.mlp_hc = try loadHc(store, "{s}.mlp_hyper_connection", .{p}, true);
        lw.q_proj = try loadQuantChecked(store, "{s}.self_attn.q_proj", .{p}, ATTN_QG_DIM, DIM, 8, 64);
        lw.k_proj = try loadQuantChecked(store, "{s}.self_attn.k_proj", .{p}, ATTN_KV_DIM, DIM, 8, 64);
        lw.v_proj = try loadQuantChecked(store, "{s}.self_attn.v_proj", .{p}, ATTN_KV_DIM, DIM, 8, 64);
        lw.o_proj = try loadQuantChecked(store, "{s}.self_attn.o_proj", .{p}, DIM, ATTN_Q_DIM, 8, 64);
        lw.q_norm = try loadFoldedNormChecked(store, "{s}.self_attn.q_norm.weight", .{p}, ATTN_HD);
        lw.k_norm = try loadFoldedNormChecked(store, "{s}.self_attn.k_norm.weight", .{p}, ATTN_HD);

        lw.router_w = try requireBf16Checked(store, "{s}.mlp.gate.weight", .{p}, &.{ NUM_EXPERTS, DIM });
        if (tiered) {
            lw.expert_table_va = tier_table_va;
            lw.tier_layer_idx = tier_layer_idx;
        } else {
            lw.sw_gate = try loadQuantChecked(store, "{s}.mlp.switch_mlp.gate_proj", .{p}, @as(u64, NUM_EXPERTS) * MOE_INTER, DIM, 4, 64);
            lw.sw_up = try loadQuantChecked(store, "{s}.mlp.switch_mlp.up_proj", .{p}, @as(u64, NUM_EXPERTS) * MOE_INTER, DIM, 4, 64);
            lw.sw_down = try loadQuantChecked(store, "{s}.mlp.switch_mlp.down_proj", .{p}, @as(u64, NUM_EXPERTS) * DIM, MOE_INTER, 4, 64);
        }
        lw.sh_gate = try loadQuantChecked(store, "{s}.mlp.shared_expert.gate_proj", .{p}, SHARED_INTER, DIM, 8, 128);
        lw.sh_up = try loadQuantChecked(store, "{s}.mlp.shared_expert.up_proj", .{p}, SHARED_INTER, DIM, 8, 128);
        lw.sh_down = try loadQuantChecked(store, "{s}.mlp.shared_expert.down_proj", .{p}, DIM, SHARED_INTER, 8, 128);
        lw.sh_expert_gate = try loadQuantChecked(store, "{s}.mlp.shared_expert_gate", .{p}, 1, DIM, 8, 64);
        return lw;
    }

    pub fn init(allocator: std.mem.Allocator, dev: *hal.Device, model_dir: []const u8, max_ctx: u32) !Qwen4Nv {
        return initWithOptions(allocator, dev, model_dir, .{ .max_ctx = max_ctx });
    }

    pub fn initWithOptions(allocator: std.mem.Allocator, dev: *hal.Device, model_dir: []const u8, opts: InitOptions) !Qwen4Nv {
        if (opts.max_ctx == 0 or opts.max_ctx > MAX_SUPPORTED_CTX) return error.InvalidMaxCtx;
        const max_ctx = opts.max_ctx;
        const kv_q8 = opts.kv_q8;

        const elem_bytes: u64 = if (kv_q8) 1 else 2;
        const one_kv_data_sz: u64 = (@as(u64, ATTN_NKV) * max_ctx * ATTN_HD * elem_bytes + 255) & ~@as(u64, 255);
        const one_kv_sc_sz: u64 = if (kv_q8) ((@as(u64, ATTN_NKV) * max_ctx * 4 + 255) & ~@as(u64, 255)) else 0;
        const per_layer_kv_sz: u64 = 2 * one_kv_data_sz + 2 * one_kv_sc_sz;
        const kv_total_sz: u64 = NUM_ATTN_LAYERS * per_layer_kv_sz;
        const mtp_kv_sz: u64 = if (opts.load_mtp) per_layer_kv_sz else 0;
        const sl_est = VramScratchLayout.compute();
        const io_est = IoLayout.compute();
        const gdn_est: u64 = NUM_GDN_LAYERS * (if (opts.load_mtp) @as(u64, 2) else @as(u64, 1)) * (2 * 1024 * 1024) + 8 * 1024 * 1024;
        const graph_headroom: u64 = (if (opts.load_mtp) @as(u64, 448) else @as(u64, 320)) * 1024 * 1024;
        const vram_reserve: u64 = kv_total_sz + mtp_kv_sz + sl_est.total_size + io_est.total_size + gdn_est + graph_headroom;

        const free_vram = try dev.queryFreeVram();
        const req_vram_cap: ?u64 = if (opts.vram_budget_mb > 0)
            std.math.mul(u64, opts.vram_budget_mb, 1024 * 1024) catch return error.VramBudgetOverflow
        else
            null;
        const effective_vram_cap: u64 = if (req_vram_cap) |rc| @min(rc, free_vram) else free_vram;
        if (req_vram_cap != null and effective_vram_cap <= vram_reserve) return error.VramBudgetTooSmall;
        const full_model_vram_need: u64 = (if (opts.load_mtp) @as(u64, 21500) else @as(u64, 21000)) * 1024 * 1024;
        const use_tiered = (effective_vram_cap < full_model_vram_need) or opts.hybrid_moe;
        const total_weight_budget: u64 = effective_vram_cap -| vram_reserve;

        var opened_cache: ?tako_cache.TakoCache = null;
        defer if (opened_cache) |*c| c.deinit();
        if (opts.cache_path) |cp| {
            const expected_fp = try tako_cache.computeSourceFingerprint(allocator, model_dir);
            opened_cache = try tako_cache.TakoCache.open(allocator, cp, expected_fp);
        }

        var store = try weights_mod.WeightStore.initWithBudget(allocator, dev, if (req_vram_cap != null) total_weight_budget else null, vram_reserve);
        errdefer store.deinit();

        const skip_prefixes_no_mtp = [_][]const u8{
            "visual.",
            "vision_tower.",
            "model.visual.",
            "mtp.",
            "model.mtp.",
            "language_model.mtp.",
        };
        const skip_prefixes_with_mtp = [_][]const u8{
            "visual.",
            "vision_tower.",
            "model.visual.",
        };
        const skip_substrs_full = [_][]const u8{
            ".ngram_embedding.shards.",
            ".indexer.",
        };
        const skip_substrs_tiered = [_][]const u8{
            ".ngram_embedding.shards.",
            ".indexer.",
            ".switch_mlp.",
        };
        const loaded = if (opened_cache) |*c| blk: {
            const n_dense = try store.loadDenseFromTakoCache(
                c,
                if (opts.load_mtp) &skip_prefixes_with_mtp else &skip_prefixes_no_mtp,
                &skip_substrs_tiered,
                shouldFoldOne,
                if (use_tiered) shouldKeepHostOnlyTiered else shouldKeepHostOnly,
            );
            if (!use_tiered) {
                const n_exp = try store.loadClassicExpertsFromTakoCache(c, opts.load_mtp);
                break :blk n_dense + n_exp;
            }
            break :blk n_dense;
        } else try store.loadShardedDir(
            model_dir,
            if (opts.load_mtp) &skip_prefixes_with_mtp else &skip_prefixes_no_mtp,
            if (use_tiered) &skip_substrs_tiered else &skip_substrs_full,
            shouldFoldOne,
            if (use_tiered) shouldKeepHostOnlyTiered else shouldKeepHostOnly,
        );

        var tier_mgr: ?nv_tier.NvExpertTierManager = null;
        errdefer if (tier_mgr) |*tm| tm.deinit();
        if (use_tiered) {
            const rem_vram_for_experts = total_weight_budget -| store.vram_alloc_bytes;
            tier_mgr = try nv_tier.NvExpertTierManager.init(
                allocator,
                dev,
                model_dir,
                if (opened_cache) |*c| c else null,
                opts.load_mtp,
                rem_vram_for_experts,
            );
        }

        var cpu_pool: ?cpu_moe.CpuMoePool = null;
        errdefer if (cpu_pool) |*cp| cp.deinit();
        if (use_tiered and opts.hybrid_moe) {
            cpu_pool = try cpu_moe.CpuMoePool.init(allocator, opts.cpu_threads);
        }

        if (tier_mgr) |tm| {
            std.debug.print("Qwen4-tako NV-7B loaded {d} dense + {d} tiered experts ({d} VRAM hot [{d:.2} GiB] / {d} RAM [{d:.2} GiB]; dense VRAM={d:.2} GiB; KV={s}; MTP={s}; hybrid={}; dma_promote={}; cache={})\n", .{
                loaded,
                tm.stats.total_experts,
                tm.stats.vram_slots,
                @as(f64, @floatFromInt(tm.stats.vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                tm.stats.total_experts -| tm.stats.vram_slots,
                @as(f64, @floatFromInt(tm.stats.host_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(store.vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                if (kv_q8) "Q8_0" else "BF16",
                if (opts.load_mtp) "ON" else "OFF",
                opts.hybrid_moe,
                opts.enable_dma_promote,
                opts.cache_path != null,
            });
        } else {
            std.debug.print("Qwen4-tako loaded {d} tensors ({d:.2} GiB total: {d:.2} GiB VRAM/{d} slabs + {d:.2} GiB RAM/{d} slabs; KV={s}; MTP={s})\n", .{
                loaded,
                @as(f64, @floatFromInt(store.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(store.vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                store.vram_slabs.items.len,
                @as(f64, @floatFromInt(store.host_bytes)) / (1024.0 * 1024.0 * 1024.0),
                store.host_slabs.items.len,
                if (kv_q8) "Q8_0" else "BF16",
                if (opts.load_mtp) "ON" else "OFF",
            });
        }

        var ple_table = try PleMmapTable.init(allocator, model_dir, &store, opts.skip_ple_madvise);
        errdefer ple_table.deinit();

        var kernels = try Qwen4Kernels.loadAll(dev);
        errdefer kernels.unloadAll(dev);

        const io_layout = IoLayout.compute();
        var io_buf = try dev.allocBuffer(io_layout.total_size, .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&io_buf);
        @memset(io_buf.hostSlice().?, 0);

        var zero_stg = try dev.allocBuffer(4 * 1024 * 1024, .host_upload_wc, .bulk, true);
        errdefer dev.freeBuffer(&zero_stg);
        @memset(zero_stg.hostSlice().?, 0);
        hal.nv_memory.cpuStoreFence();

        var logits_host_stg = try dev.allocBuffer(@as(u64, VOCAB) * 2, .host_readback_cached, .bulk, true);
        errdefer dev.freeBuffer(&logits_host_stg);

        var snap_stg = try dev.allocBuffer(4 * 1024 * 1024, .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&snap_stg);
        @memset(snap_stg.hostSlice().?, 0);
        @memset(logits_host_stg.hostSlice().?, 0);

        const sl = VramScratchLayout.compute();
        var vram_scratch = try dev.allocBuffer(sl.total_size, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&vram_scratch);
        try zeroVramBuf(dev, &vram_scratch, &zero_stg, 0, sl.total_size);

        const one_state_sz: u64 = (@as(u64, GDN_NV) * GDN_DV * GDN_DK * 4 + 255) & ~@as(u64, 255);
        const gdn_state_bank_stride: u64 = NUM_GDN_LAYERS * one_state_sz;
        const gdn_banks: u64 = if (opts.load_mtp) 2 else 1;
        const gdn_state_total: u64 = gdn_banks * gdn_state_bank_stride;
        var gdn_state_slab = try dev.allocBuffer(gdn_state_total, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&gdn_state_slab);
        try zeroVramBuf(dev, &gdn_state_slab, &zero_stg, 0, gdn_state_total);

        const conv_sz: u64 = (3 * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255);
        const hist_sz: u64 = ((3 + MTP_SPEC_BATCH) * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255);
        const spec_qkv_sz: u64 = (MTP_SPEC_BATCH * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255);
        const spec_ab_sz: u64 = (MTP_SPEC_BATCH * GDN_NV * 2 + 255) & ~@as(u64, 255);
        const per_layer_conv_sz: u64 = if (opts.load_mtp) (conv_sz + hist_sz + spec_qkv_sz + 2 * spec_ab_sz) else conv_sz;
        const gdn_conv_total: u64 = NUM_GDN_LAYERS * per_layer_conv_sz;
        var gdn_conv_slab = try dev.allocBuffer(gdn_conv_total, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&gdn_conv_slab);
        try zeroVramBuf(dev, &gdn_conv_slab, &zero_stg, 0, gdn_conv_total);

        var gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry = undefined;
        for (0..NUM_GDN_LAYERS) |idx| {
            const cb = gdn_conv_slab.gpu_va + idx * per_layer_conv_sz;
            gdn_caches[idx] = .{
                .conv_addr = cb,
                .hist_addr = if (opts.load_mtp) (cb + conv_sz) else 0,
                .spec_qkv_addr = if (opts.load_mtp) (cb + conv_sz + hist_sz) else 0,
                .spec_a_addr = if (opts.load_mtp) (cb + conv_sz + hist_sz + spec_qkv_sz) else 0,
                .spec_b_addr = if (opts.load_mtp) (cb + conv_sz + hist_sz + spec_qkv_sz + spec_ab_sz) else 0,
                .state_off = idx * one_state_sz,
            };
        }

        var attn_kv_slab = try dev.allocBuffer(kv_total_sz, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&attn_kv_slab);

        var attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry = undefined;
        for (0..NUM_ATTN_LAYERS) |idx| {
            const lb = attn_kv_slab.gpu_va + idx * per_layer_kv_sz;
            attn_caches[idx] = .{
                .k_addr = lb,
                .v_addr = lb + one_kv_data_sz,
                .k_scale_addr = if (kv_q8) (lb + 2 * one_kv_data_sz) else 0,
                .v_scale_addr = if (kv_q8) (lb + 2 * one_kv_data_sz + one_kv_sc_sz) else 0,
                .kv_stride = max_ctx * ATTN_HD,
            };
        }

        var mtp_kv_slab: ?hal.buffer.Buffer = null;
        var mtp_kv_cache: AttnCacheEntry = .{ .k_addr = 0, .v_addr = 0, .k_scale_addr = 0, .v_scale_addr = 0, .kv_stride = 0 };
        errdefer if (mtp_kv_slab) |*b| dev.freeBuffer(b);
        if (opts.load_mtp) {
            const mb = try dev.allocBuffer(per_layer_kv_sz, .vram_local, .bulk, false);
            mtp_kv_slab = mb;
            mtp_kv_cache = .{
                .k_addr = mb.gpu_va,
                .v_addr = mb.gpu_va + one_kv_data_sz,
                .k_scale_addr = if (kv_q8) (mb.gpu_va + 2 * one_kv_data_sz) else 0,
                .v_scale_addr = if (kv_q8) (mb.gpu_va + 2 * one_kv_data_sz + one_kv_sc_sz) else 0,
                .kv_stride = max_ctx * ATTN_HD,
            };
        }

        const embed_tokens = try loadQuantChecked(&store, "language_model.model.embed_tokens", .{}, VOCAB, DIM, 8, 64);
        const final_mixer = try loadHc(&store, "language_model.model.hyper_connection_mixer", .{}, false);
        const lm_head = try loadQuantChecked(&store, "language_model.lm_head", .{}, VOCAB, DIM, 6, 64);

        const ple_cw_t = try store.require("language_model.model.layers.1.ple.conv1d.weight");
        if (ple_cw_t.bytes != @as(u64, HC_DIM) * 4 * 2) return error.TensorShapeMismatch;
        const ple = PleWeights{
            .key_proj = try loadQuantChecked(&store, "language_model.model.layers.1.ple.key_proj", .{}, HC_DIM, DIM, 8, 64),
            .value_proj = try loadQuantChecked(&store, "language_model.model.layers.1.ple.value_proj", .{}, DIM, DIM, 8, 64),
            .norm_key = try loadFoldedNormChecked(&store, "language_model.model.layers.1.ple.norm_key.weight", .{}, HC_DIM),
            .norm_query = try loadFoldedNormChecked(&store, "language_model.model.layers.1.ple.norm_query.weight", .{}, HC_DIM),
            .norm_conv = try loadFoldedNormChecked(&store, "language_model.model.layers.1.ple.norm_conv.weight", .{}, HC_DIM),
            .conv1d_w = ple_cw_t.addr,
        };

        var layers: [NUM_LAYERS]LayerWeights = undefined;
        var gdn_i: usize = 0;
        var attn_i: usize = 0;
        for (0..NUM_LAYERS) |i| {
            const is_full = (i % 4 == 3);
            const t_va: u64 = if (tier_mgr) |*tm| tm.tableGpuVa(i) else 0;
            if (is_full) {
                var lw = try loadFullAttnMoELayer(&store, "language_model.model.layers.{d}", .{i}, use_tiered, t_va, @intCast(i));
                lw.attn_idx = attn_i;
                attn_i += 1;
                layers[i] = lw;
            } else {
                var lw: LayerWeights = std.mem.zeroes(LayerWeights);
                lw.is_full_attn = false;
                lw.has_ple = (i == 1);
                lw.gdn_idx = gdn_i;
                gdn_i += 1;

                lw.attn_hc = try loadHc(&store, "language_model.model.layers.{d}.attn_hyper_connection", .{i}, true);
                lw.mlp_hc = try loadHc(&store, "language_model.model.layers.{d}.mlp_hyper_connection", .{i}, true);
                lw.in_proj_qkv = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_qkv", .{i}, GDN_CONV_DIM, DIM, 8, 64);
                lw.in_proj_z = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_z", .{i}, GDN_VAL_DIM, DIM, 8, 64);
                lw.in_proj_a = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_a", .{i}, GDN_NV, DIM, 8, 64);
                lw.in_proj_b = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_b", .{i}, GDN_NV, DIM, 8, 64);
                lw.out_proj_gdn = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.out_proj", .{i}, DIM, GDN_VAL_DIM, 8, 64);
                const gdn_cw_t = try store.requireFmt("language_model.model.layers.{d}.linear_attn.conv1d.weight", .{i});
                if (!std.mem.eql(u8, gdn_cw_t.dtype, "BF16") or gdn_cw_t.bytes != @as(u64, GDN_CONV_DIM) * 4 * 2) return error.TensorShapeMismatch;
                lw.gdn_conv_w = gdn_cw_t.addr;
                lw.gdn_A_log = try requireBf16Checked(&store, "language_model.model.layers.{d}.linear_attn.A_log", .{i}, &.{GDN_NV});
                lw.gdn_dt_bias = try requireBf16Checked(&store, "language_model.model.layers.{d}.linear_attn.dt_bias", .{i}, &.{GDN_NV});
                const gdn_norm_t = try store.requireFmt("language_model.model.layers.{d}.linear_attn.norm.weight", .{i});
                if (gdn_norm_t.folded_one) return error.UnexpectedFoldedGdnNorm;
                if (!std.mem.eql(u8, gdn_norm_t.dtype, "BF16") or gdn_norm_t.ndim != 1 or gdn_norm_t.shape[0] != GDN_DV or gdn_norm_t.bytes != @as(u64, GDN_DV) * 2) return error.TensorShapeMismatch;
                lw.gdn_norm_w = gdn_norm_t.addr;

                lw.router_w = try requireBf16Checked(&store, "language_model.model.layers.{d}.mlp.gate.weight", .{i}, &.{ NUM_EXPERTS, DIM });
                if (use_tiered) {
                    lw.expert_table_va = t_va;
                    lw.tier_layer_idx = @intCast(i);
                } else {
                    lw.sw_gate = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.switch_mlp.gate_proj", .{i}, @as(u64, NUM_EXPERTS) * MOE_INTER, DIM, 4, 64);
                    lw.sw_up = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.switch_mlp.up_proj", .{i}, @as(u64, NUM_EXPERTS) * MOE_INTER, DIM, 4, 64);
                    lw.sw_down = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.switch_mlp.down_proj", .{i}, @as(u64, NUM_EXPERTS) * DIM, MOE_INTER, 4, 64);
                }
                lw.sh_gate = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert.gate_proj", .{i}, SHARED_INTER, DIM, 8, 128);
                lw.sh_up = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert.up_proj", .{i}, SHARED_INTER, DIM, 8, 128);
                lw.sh_down = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert.down_proj", .{i}, DIM, SHARED_INTER, 8, 128);
                lw.sh_expert_gate = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert_gate", .{i}, 1, DIM, 8, 64);
                layers[i] = lw;
            }
        }

        var mtp: ?MtpWeights = null;
        if (opts.load_mtp) {
            const mtp_t_va: u64 = if (tier_mgr) |*tm| tm.tableGpuVa(nv_tier.MTP_SLOT_IDX) else 0;
            mtp = .{
                .pre_fc_norm_embedding = try loadFoldedNormChecked(&store, "mtp.pre_fc_norm_embedding.weight", .{}, DIM),
                .pre_fc_norm_hidden = try loadFoldedNormChecked(&store, "mtp.pre_fc_norm_hidden.weight", .{}, HC_DIM),
                .fc_embedding = try loadQuantChecked(&store, "mtp.fc_embedding", .{}, DIM, DIM, 8, 64),
                .fc_hidden = try loadQuantChecked(&store, "mtp.fc_hidden", .{}, DIM, DIM, 8, 64),
                .layer = try loadFullAttnMoELayer(&store, "mtp.layers.0", .{}, use_tiered, mtp_t_va, nv_tier.MTP_SLOT_IDX),
                .final_mixer = try loadHc(&store, "mtp.hyper_connection_mixer", .{}, false),
            };
        }

        const post_free_vram = dev.queryFreeVram() catch 0;
        const arch_slots = @min(opts.kv_archive_slots, kv_archive.MAX_SLOTS);
        const arch_vram_headroom: u64 = 2048 * 1024 * 1024;
        const arch_vram_budget: u64 = if (arch_slots > 0 and !use_tiered and post_free_vram > arch_vram_headroom)
            @min(post_free_vram - arch_vram_headroom, 4096 * 1024 * 1024)
        else
            0;

        return .{
            .allocator = allocator,
            .dev = dev,
            .store = store,
            .tier_mgr = tier_mgr,
            .cpu_pool = cpu_pool,
            .hybrid_moe = use_tiered and opts.hybrid_moe,
            .enable_dma_promote = opts.enable_dma_promote,
            .ple_table = ple_table,
            .kernels = kernels,
            .io_layout = io_layout,
            .io_buf = io_buf,
            .zero_stg = zero_stg,
            .logits_host_stg = logits_host_stg,
            .snap_stg = snap_stg,
            .sl = sl,
            .vram_scratch = vram_scratch,
            .gdn_state_slab = gdn_state_slab,
            .gdn_state_bank_stride = gdn_state_bank_stride,
            .gdn_conv_slab = gdn_conv_slab,
            .attn_kv_slab = attn_kv_slab,
            .mtp_kv_slab = mtp_kv_slab,
            .gdn_caches = gdn_caches,
            .attn_caches = attn_caches,
            .mtp_kv_cache = mtp_kv_cache,
            .embed_tokens = embed_tokens,
            .final_mixer = final_mixer,
            .lm_head = lm_head,
            .ple = ple,
            .layers = layers,
            .mtp = mtp,
            .kv_q8 = kv_q8,
            .max_ctx = max_ctx,
            .kv_archive_slots = arch_slots,
            .kv_archive_vram_budget = arch_vram_budget,
        };
    }

    pub fn deinitChecked(self: *Qwen4Nv) !void {
        // Always stop & join host CPU worker threads independently of GPU fault state!
        if (self.cpu_pool) |*cp| {
            cp.deinit();
            self.cpu_pool = null;
        }
        // Require proven GPU quiescence BEFORE releasing ANY graph, slab, or weight buffer!
        if (self.isDeviceFaulted()) return error.ModelTeardownFailed;
        self.dev.drainAll(STEP_TIMEOUT_NS) catch {
            return error.ModelTeardownFailed;
        };
        var had_err = false;
        const freeGraphSlot = struct {
            fn f(dev: *hal.Device, g_opt: *?hal.nv_replay.NvReplayGraph, err_flag: *bool) void {
                if (g_opt.*) |*g| {
                    g.deinitChecked(&dev.nv.rm, &dev.nv.uvm, &dev.nv.mem, &dev.nv.compute) catch {
                        err_flag.* = true;
                        return;
                    };
                    g_opt.* = null;
                }
            }
        }.f;
        for (&self.s1_graphs) |*mode_arr| {
            for (mode_arr) |*bank_arr| {
                for (bank_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
            }
        }
        for (&self.s2_mtp_graphs) |*bank_arr| {
            for (bank_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
        }
        for (&self.prefill512_graphs) |*bank_arr| {
            for (bank_arr) |*sp_arr| {
                for (sp_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
            }
        }
        for (&self.prefill512_mtp_graphs) |*bank_arr| {
            for (bank_arr) |*sp_arr| {
                for (sp_arr) |*f_arr| {
                    for (f_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
                }
            }
        }
        for (&self.rollback_graphs) |*bank_arr| {
            for (bank_arr) |*bk_arr| {
                for (bk_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
            }
        }
        for (&self.hybrid_pre_graphs) |*bank_arr| {
            for (bank_arr) |*bk_arr| {
                for (bk_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
            }
        }
        freeGraphSlot(self.dev, &self.hybrid_head_graph, &had_err);
        if (had_err) return error.ModelTeardownFailed;

        self.clearKvArchiveChecked() catch {
            had_err = true;
        };
        if (self.mtp_kv_slab) |*b| {
            self.dev.freeBufferChecked(b) catch {
                had_err = true;
            };
            self.mtp_kv_slab = null;
        }
        self.dev.freeBufferChecked(&self.attn_kv_slab) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.gdn_conv_slab) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.gdn_state_slab) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.vram_scratch) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.snap_stg) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.logits_host_stg) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.zero_stg) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.io_buf) catch {
            had_err = true;
        };
        self.kernels.unloadAllChecked(self.dev) catch {
            had_err = true;
        };
        self.ple_table.deinit();
        if (self.cpu_pool) |*cp| {
            cp.deinit();
            self.cpu_pool = null;
        }
        if (self.tier_mgr) |*tm| {
            tm.deinitChecked() catch {
                had_err = true;
            };
            self.tier_mgr = null;
        }
        self.store.deinitChecked() catch {
            had_err = true;
        };
        if (had_err) return error.ModelTeardownFailed;
    }

    pub fn deinit(self: *Qwen4Nv) void {
        self.deinitChecked() catch {};
    }

    pub fn isDeviceFaulted(self: *const Qwen4Nv) bool {
        return self.dev.isDeviceFaulted();
    }

    pub fn resetCache(self: *Qwen4Nv) !void {
        self.poisoned = true;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        try self.dev.drainAll(STEP_TIMEOUT_NS);
        self.mtp_verify_pending = false;
        try zeroVramBuf(self.dev, &self.gdn_state_slab, &self.zero_stg, 0, self.gdn_state_slab.requested_size);
        try zeroVramBuf(self.dev, &self.gdn_conv_slab, &self.zero_stg, 0, self.gdn_conv_slab.requested_size);
        try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.ple_conv_state, 9 * HC_DIM * 2);
        try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.gdn_sync, 1024);
        try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.router_sync, MAX_BATCH * 128);
        self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        self.ple_tok_hist = [_]u32{EOS_TOKEN_ID} ** (2 + MAX_BATCH);
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        self.gdn_state_buf_idx = 0;
        self.bumpKvGen();
        self.poisoned = false;
    }

    inline fn bumpKvGen(self: *Qwen4Nv) void {
        self.kv_gen +%= 1;
        if (self.kv_gen == 0) self.kv_gen = 1;
    }

    inline fn ioAddr(self: *const Qwen4Nv, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }

    inline fn dAddr(self: *const Qwen4Nv, off: u64) u64 {
        return self.vram_scratch.gpu_va + off;
    }

    inline fn gdnStateAddrFor(self: *const Qwen4Nv, gc: GdnCacheEntry, bank: u1) u64 {
        return self.gdn_state_slab.gpu_va + @as(u64, bank) * self.gdn_state_bank_stride + gc.state_off;
    }

    fn splitBucket(p: u32) usize {
        if (p >= 32768) return 5;
        if (p >= 8192) return 4;
        if (p >= 2048) return 3;
        if (p >= 768) return 2;
        if (p >= 256) return 1;
        return 0;
    }

    fn bucketNumSplits(bk: usize, S: u32) u32 {
        if (bk == 0 or S > MAX_SPLIT_SLOTS / 2) return 1;
        const want: u32 = switch (bk) {
            1 => 8,
            2 => 16,
            3 => 32,
            4 => 64,
            else => 128,
        };
        const cap: u32 = @min(@as(u32, 128), MAX_SPLIT_SLOTS / @max(S, 1));
        return @max(@as(u32, 1), @min(want, cap));
    }

    fn prefillNumSplits(bk: usize, S: u32) u32 {
        if (bk < 3) return 1;
        const cap: u32 = @min(@as(u32, 16), MAX_SPLIT_SLOTS / @max(S, 1));
        return @max(@as(u32, 1), cap);
    }

    fn validateTokens(tokens: []const u32) !void {
        for (tokens) |t| {
            if (t >= VOCAB) return error.InvalidTokenId;
        }
    }

    fn recordHcMix(self: *const Qwen4Nv, sink: *DispatchSink, hc: HcWeights, hyper_addr: u64, S: u32) !void {
        const has_inj = (hc.inject.w != 0);
        if (S >= GEMM_S_MIN) {
            // NV-8 Tensor Core batched HC Mix: RMSNorm -> GEMM down (+ tiny inject) -> GEMM up -> sigmoid*normed mean4
            const norm_args = kabi.Qwen4HcFuseArgs{
                .a_addr = hyper_addr,
                .b_addr = hc.hc_norm,
                .c_addr = self.dAddr(self.sl.hc_normed),
                .d_addr = 0,
                .e_addr = 0,
                .f_addr = 0,
                .dim = DIM,
                .lowrank = HC_LOWRANK,
                .eps = RMS_EPS,
                .mode = 0,
            };
            try sink.dispatch(&self.kernels.hc_fuse, .{ HC_COUNT, S, 1 }, .{ 128, 1, 1 }, &norm_args);
            sink.barrier();

            try self.recordQmm8(sink, hc.down, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_down_act), 0, HC_LOWRANK, HC_DIM, 64, S, 2);
            if (has_inj) {
                try self.recordQmm8(sink, hc.inject, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_inject), 0, HC_COUNT, HC_DIM, 64, S, 3);
            }
            sink.barrier();

            // Reuse gdn_qkv [S, 8192] (dead during recordHcMix!) as temporary hc_up output!
            try self.recordQmm8(sink, hc.up, self.dAddr(self.sl.hc_down_act), self.dAddr(self.sl.gdn_qkv), 0, HC_DIM, HC_LOWRANK, 64, S, 0);
            sink.barrier();

            const comb_args = kabi.Qwen4HcFuseArgs{
                .a_addr = self.dAddr(self.sl.gdn_qkv),
                .b_addr = 0,
                .c_addr = 0,
                .d_addr = 0,
                .e_addr = self.dAddr(self.sl.hc_normed),
                .f_addr = self.dAddr(self.sl.mixed),
                .dim = DIM,
                .lowrank = HC_LOWRANK,
                .eps = RMS_EPS,
                .mode = 2,
            };
            try sink.dispatch(&self.kernels.hc_fuse, .{ (DIM + 127) / 128, S, 1 }, .{ 128, 1, 1 }, &comb_args);
            sink.barrier();
            return;
        }
        // Zero-atomic fused HC RMSNorm + Down-Proj + Inject-Proj:
        // hc_norm_down_d / hc_norm_down_s2_d compute RMSNorm in-register in the GDDR7 weight-load
        // latency shadow and wg==0 writes hc_normed for hc_up (eliminates 80+ barriers/token!).
        const nd = kabi.Qwen4HcNormDownArgs{
            .hyper_addr = hyper_addr,
            .hc_norm_addr = hc.hc_norm,
            .hc_normed_addr = self.dAddr(self.sl.hc_normed),
            .down_w_addr = hc.down.w,
            .down_s_addr = hc.down.s,
            .down_b_addr = hc.down.b,
            .down_out_addr = self.dAddr(self.sl.hc_down_act),
            .inj_w_addr = hc.inject.w,
            .inj_s_addr = hc.inject.s,
            .inj_b_addr = hc.inject.b,
            .inj_out_addr = self.dAddr(self.sl.hc_inject),
            .eps = RMS_EPS,
        };
        const even_s = (S >= 2 and (S & 1) == 0);
        if (even_s) {
            try sink.dispatch(&self.kernels.hc_norm_down_s2_d, .{ if (has_inj) 260 else 256, S / 2, 1 }, .{ 256, 1, 1 }, &nd);
        } else {
            try sink.dispatch(&self.kernels.hc_norm_down_d, .{ if (has_inj) 260 else 256, S, 1 }, .{ 256, 1, 1 }, &nd);
        }
        sink.barrier();

        const up = kabi.Qwen4HcFuseArgs{
            .a_addr = self.dAddr(self.sl.hc_down_act),
            .b_addr = hc.up.w,
            .c_addr = hc.up.s,
            .d_addr = hc.up.b,
            .e_addr = self.dAddr(self.sl.hc_normed),
            .f_addr = self.dAddr(self.sl.mixed),
            .dim = DIM,
            .lowrank = HC_LOWRANK,
            .eps = RMS_EPS,
            .mode = 1,
        };
        if (even_s) {
            try sink.dispatch(&self.kernels.hc_up_s2, .{ (DIM + 3) / 4, S / 2, 1 }, .{ 128, 1, 1 }, &up);
        } else {
            try sink.dispatch(&self.kernels.hc_fuse, .{ (DIM + 3) / 4, S, 1 }, .{ 128, 1, 1 }, &up);
        }
        sink.barrier();
    }

    fn recordQmm8(
        self: *const Qwen4Nv,
        sink: *DispatchSink,
        q: QuantLinear,
        x_addr: u64,
        y_addr: u64,
        extra_addr: u64,
        M: u32,
        K: u32,
        group_size: u32,
        S: u32,
        out_mode: u32,
    ) !void {
        const args = kabi.Qwen4QmmAffine8Args{
            .x_addr = x_addr,
            .w_addr = q.w,
            .s_addr = q.s,
            .b_addr = q.b,
            .y_addr = y_addr,
            .extra_addr = extra_addr,
            .M = M,
            .K = K,
            .group_size = group_size,
            .S = S,
            .out_mode = out_mode,
        };
        if (S >= GEMM_S_MIN and M >= 32 and K >= 64 and (K % 64) == 0 and (group_size == 64 or group_size == 128) and (out_mode == 0 or out_mode == 2 or out_mode == 4)) {
            try sink.dispatch(&self.kernels.qmm_affine8_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &args);
        } else if (S == 2 and (out_mode == 0 or out_mode == 1 or out_mode == 4)) {
            try sink.dispatch(&self.kernels.qmm_affine8_s2, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &args);
        } else {
            try sink.dispatch(&self.kernels.qmm_affine8, .{ (M + 3) / 4, S, 1 }, .{ 128, 1, 1 }, &args);
        }
    }

    fn recordAttnQkRope(
        self: *const Qwen4Nv,
        sink: *DispatchSink,
        ac: AttnCacheEntry,
        qg_in_addr: u64,
        k_in_addr: u64,
        v_in_addr: u64,
        q_norm: u64,
        k_norm: u64,
        q_out_addr: u64,
        pos0: u32,
        S: u32,
        pos_addr: u64,
    ) !void {
        if (self.kv_q8) {
            const qkr = kabi.Qwen4AttnQkRopeQ8Args{
                .qg_in_addr = qg_in_addr,
                .k_in_addr = k_in_addr,
                .v_in_addr = v_in_addr,
                .q_norm_addr = q_norm,
                .k_norm_addr = k_norm,
                .q_out_addr = q_out_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .k_scale_addr = ac.k_scale_addr,
                .v_scale_addr = ac.v_scale_addr,
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .rope_theta = ROPE_THETA,
                .eps = RMS_EPS,
                .pos_addr = pos_addr,
            };
            try sink.dispatch(&self.kernels.attn_qk_rope_q8, .{ 20, S, 1 }, .{ 256, 1, 1 }, &qkr);
        } else {
            const qkr = kabi.Qwen4AttnQkRopeArgs{
                .qg_in_addr = qg_in_addr,
                .k_in_addr = k_in_addr,
                .v_in_addr = v_in_addr,
                .q_norm_addr = q_norm,
                .k_norm_addr = k_norm,
                .q_out_addr = q_out_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .pos0 = pos0,
                .kv_stride = ac.kv_stride,
                .rope_theta = ROPE_THETA,
                .eps = RMS_EPS,
                .pos_addr = pos_addr,
            };
            try sink.dispatch(&self.kernels.attn_qk_rope, .{ 20, S, 1 }, .{ 256, 1, 1 }, &qkr);
        }
    }

    fn recordAttnSdpa(
        self: *const Qwen4Nv,
        sink: *DispatchSink,
        ac: AttnCacheEntry,
        q_addr: u64,
        qg_addr: u64,
        out_addr: u64,
        pos0: u32,
        S: u32,
        bk: usize,
        pos_addr: u64,
    ) !void {
        const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
        if (S >= GEMM_S_MIN) {
            // NV-9 FlashAttention-2 BF16 Tensor-Core Prefill SDPA (64 query rows x 32 KV tile, 4-way split at bk>=3)
            const num_splits = prefillNumSplits(bk, S);
            const use_split = (num_splits > 1);
            const grid_y = (S + 7) / 8;
            if (self.kv_q8) {
                var sdpa = kabi.Qwen4AttnSdpaQ8Args{
                    .q_addr = q_addr,
                    .qg_addr = qg_addr,
                    .k_cache_addr = ac.k_addr,
                    .v_cache_addr = ac.v_addr,
                    .k_scale_addr = ac.k_scale_addr,
                    .v_scale_addr = ac.v_scale_addr,
                    .out_addr = out_addr,
                    .split_addr = self.dAddr(self.sl.attn_split),
                    .pos0 = pos0,
                    .max_ctx = self.max_ctx,
                    .scale = sdpa_scale,
                    .num_splits = num_splits,
                    .phase = if (use_split) 1 else 0,
                    .seq_len = S,
                    .pos_addr = pos_addr,
                };
                try sink.dispatch(&self.kernels.attn_prefill_q8, .{ ATTN_NKV, grid_y, num_splits }, .{ 128, 1, 1 }, &sdpa);
                if (use_split) {
                    sink.barrier();
                    sdpa.phase = 2;
                    try sink.dispatch(&self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
                }
            } else {
                var sdpa = kabi.Qwen4AttnSdpaArgs{
                    .q_addr = q_addr,
                    .qg_addr = qg_addr,
                    .k_cache_addr = ac.k_addr,
                    .v_cache_addr = ac.v_addr,
                    .out_addr = out_addr,
                    .split_addr = self.dAddr(self.sl.attn_split),
                    .pos0 = pos0,
                    .kv_stride = ac.kv_stride,
                    .scale = sdpa_scale,
                    .num_splits = num_splits,
                    .phase = if (use_split) 1 else 0,
                    .seq_len = S,
                    .pos_addr = pos_addr,
                };
                try sink.dispatch(&self.kernels.attn_prefill_bf16, .{ ATTN_NKV, grid_y, num_splits }, .{ 128, 1, 1 }, &sdpa);
                if (use_split) {
                    sink.barrier();
                    sdpa.phase = 2;
                    try sink.dispatch(&self.kernels.attn_sdpa, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
                }
            }
            return;
        }

        const num_splits = bucketNumSplits(bk, S);
        const use_split = (num_splits > 1);
        if (self.kv_q8) {
            var sdpa = kabi.Qwen4AttnSdpaQ8Args{
                .q_addr = q_addr,
                .qg_addr = qg_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .k_scale_addr = ac.k_scale_addr,
                .v_scale_addr = ac.v_scale_addr,
                .out_addr = out_addr,
                .split_addr = self.dAddr(self.sl.attn_split),
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .scale = sdpa_scale,
                .num_splits = num_splits,
                .phase = if (use_split) 1 else 0,
                .pos_addr = pos_addr,
            };
            if (use_split) {
                try sink.dispatch(&self.kernels.attn_sdpa_q8, .{ ATTN_NKV, S, num_splits }, .{ 256, 1, 1 }, &sdpa);
                sink.barrier();
                sdpa.phase = 2;
                try sink.dispatch(&self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
            } else {
                try sink.dispatch(&self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
            }
        } else {
            var sdpa = kabi.Qwen4AttnSdpaArgs{
                .q_addr = q_addr,
                .qg_addr = qg_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .out_addr = out_addr,
                .split_addr = self.dAddr(self.sl.attn_split),
                .pos0 = pos0,
                .kv_stride = ac.kv_stride,
                .scale = sdpa_scale,
                .num_splits = num_splits,
                .phase = if (use_split) 1 else 0,
                .pos_addr = pos_addr,
            };
            if (use_split) {
                try sink.dispatch(&self.kernels.attn_sdpa, .{ ATTN_NKV, S, num_splits }, .{ 256, 1, 1 }, &sdpa);
                sink.barrier();
                sdpa.phase = 2;
                try sink.dispatch(&self.kernels.attn_sdpa, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
            } else {
                try sink.dispatch(&self.kernels.attn_sdpa, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
            }
        }
    }

    fn recordMoeBlock(self: *const Qwen4Nv, sink: *DispatchSink, lw: LayerWeights, hyper_addr: u64, S: u32) !void {
        if (lw.expert_table_va != 0) {
            // NV-7B Tiered VRAM+RAM Pointer-Table MoE (zero host roundtrip; supports live DMA_COPY promotions!)
            const record_telemetry = (S == 1 and lw.tier_layer_idx < NUM_LAYERS);
            const idx_dst = if (record_telemetry)
                self.ioAddr(self.io_layout.tier_top8_all) + @as(u64, lw.tier_layer_idx) * TOP_K * 4
            else
                self.dAddr(self.sl.top8_idx);

            if (S >= GEMM_S_MIN) {
                const rg = kabi.Qwen4MoeRouterArgs{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .w_addr = lw.router_w,
                    .idx_out_addr = self.dAddr(self.sl.router_logits),
                    .w_out_addr = 0,
                    .dim = DIM,
                    .num_experts = NUM_EXPERTS,
                    .top_k = TOP_K,
                    .phase = S,
                    .logits_addr = 0,
                    .sync_addr = 0,
                };
                try sink.dispatch(&self.kernels.moe_router_gemm, .{ (NUM_EXPERTS + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &rg);

                const sh_gu = kabi.Qwen4ShGateUpGemmArgs{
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
                    .S = S,
                };
                try sink.dispatch(&self.kernels.sh_gate_up_gemm, .{ (SHARED_INTER + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &sh_gu);
                try self.recordQmm8(sink, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, 64, S, 0);
                sink.barrier();

                const rp1 = kabi.Qwen4MoeRouterArgs{
                    .x_addr = self.dAddr(self.sl.router_logits),
                    .w_addr = 0,
                    .idx_out_addr = idx_dst,
                    .w_out_addr = self.dAddr(self.sl.top8_w),
                    .dim = S,
                    .num_experts = NUM_EXPERTS,
                    .top_k = TOP_K,
                    .phase = 1,
                    .logits_addr = 0,
                    .sync_addr = 0,
                };
                try sink.dispatch(&self.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &rp1);
                try self.recordQmm8(sink, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 128, S, 0);
                sink.barrier();
            } else {
                const pair_s = (S >= 2 and (S & 1) == 0);
                const rp0 = kabi.Qwen4MoeRouterArgs{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .w_addr = lw.router_w,
                    .idx_out_addr = idx_dst,
                    .w_out_addr = self.dAddr(self.sl.top8_w),
                    .dim = DIM,
                    .num_experts = NUM_EXPERTS,
                    .top_k = TOP_K,
                    .phase = if (pair_s) 2 else 0,
                    .logits_addr = self.dAddr(self.sl.router_logits),
                    .sync_addr = self.dAddr(self.sl.router_sync),
                };
                try sink.dispatch(&self.kernels.moe_router, .{ NUM_EXPERTS / 4, if (pair_s) (S / 2) else S, 1 }, .{ 128, 1, 1 }, &rp0);

                const sh_gu = kabi.Qwen4ShGateUpArgs{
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
                };
                if (pair_s) {
                    try sink.dispatch(&self.kernels.sh_gate_up_s2, .{ SHARED_INTER / 4, S / 2, 1 }, .{ 128, 1, 1 }, &sh_gu);
                } else {
                    try sink.dispatch(&self.kernels.sh_gate_up, .{ SHARED_INTER / 4, S, 1 }, .{ 128, 1, 1 }, &sh_gu);
                }
                try self.recordQmm8(sink, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, 64, S, 0);
                sink.barrier();
                try self.recordQmm8(sink, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 128, S, 0);
            }

            const gu_t = kabi.NvMoeGateUpTierArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .table_addr = lw.expert_table_va,
                .idx_addr = idx_dst,
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = DIM,
                .top_k = TOP_K,
                .group_size = 64,
                .num_experts = NUM_EXPERTS,
                .skip_cold = 0,
            };
            try sink.dispatch(&self.kernels.moe_gate_up_tier, .{ MOE_INTER / 4, TOP_K, S }, .{ 128, 1, 1 }, &gu_t);
            sink.barrier();

            const dn_t = kabi.NvMoeDownFusedTierArgs{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .table_addr = lw.expert_table_va,
                .idx_addr = idx_dst,
                .rw_addr = self.dAddr(self.sl.top8_w),
                .sh_out_addr = self.dAddr(self.sl.sh_out),
                .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                .hyper_addr = hyper_addr,
                .M = DIM,
                .K = MOE_INTER,
                .num_experts = NUM_EXPERTS,
                .cpu_out_addr = 0,
            };
            try sink.dispatch(&self.kernels.moe_down_fused_tier, .{ DIM / 4, S, 1 }, .{ 128, 1, 1 }, &dn_t);
            sink.barrier();
            return;
        }
        if (S >= GEMM_S_MIN) {
            // NV-8 Tensor Core Grouped MoE Prefill (BF16 mma.sync, TILE_T=16, exact fixed tile upper bound!)
            const rg = kabi.Qwen4MoeRouterArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = lw.router_w,
                .idx_out_addr = self.dAddr(self.sl.router_logits),
                .w_out_addr = 0,
                .dim = DIM,
                .num_experts = NUM_EXPERTS,
                .top_k = TOP_K,
                .phase = S, // router_gemm reads total S from phase
                .logits_addr = 0,
                .sync_addr = 0,
            };
            try sink.dispatch(&self.kernels.moe_router_gemm, .{ (NUM_EXPERTS + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &rg);

            const sh_gu = kabi.Qwen4ShGateUpGemmArgs{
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
                .S = S,
            };
            try sink.dispatch(&self.kernels.sh_gate_up_gemm, .{ (SHARED_INTER + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &sh_gu);
            try self.recordQmm8(sink, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, 64, S, 0);
            sink.barrier();

            const rp1 = kabi.Qwen4MoeRouterArgs{
                .x_addr = self.dAddr(self.sl.router_logits),
                .w_addr = 0,
                .idx_out_addr = self.dAddr(self.sl.top8_idx),
                .w_out_addr = self.dAddr(self.sl.top8_w),
                .dim = S,
                .num_experts = NUM_EXPERTS,
                .top_k = TOP_K,
                .phase = 1,
                .logits_addr = 0,
                .sync_addr = 0,
            };
            try sink.dispatch(&self.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &rp1);
            try self.recordQmm8(sink, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 128, S, 0);
            sink.barrier();

            const total_pairs: u32 = S * TOP_K;
            const max_tiles: u32 = @min(MAX_MOE_TILES, @min(total_pairs, (total_pairs + 15 * NUM_EXPERTS) / 16));
            const grp = kabi.Qwen4MoeGroupArgs{
                .idx_addr = self.dAddr(self.sl.top8_idx),
                .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
                .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
                .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
                .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
                .total_pairs = total_pairs,
                .max_tiles = max_tiles,
            };
            try sink.dispatch(&self.kernels.moe_group, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &grp);
            sink.barrier();

            const gu_g = kabi.Qwen4MoeGateUpGemmArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.sw_gate.w,
                .gs_addr = lw.sw_gate.s,
                .gb_addr = lw.sw_gate.b,
                .uw_addr = lw.sw_up.w,
                .us_addr = lw.sw_up.s,
                .ub_addr = lw.sw_up.b,
                .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
                .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
                .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
                .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = DIM,
            };
            try sink.dispatch(&self.kernels.moe_gate_up_gemm, .{ (MOE_INTER + 63) / 64, max_tiles, 1 }, .{ 128, 1, 1 }, &gu_g);
            sink.barrier();

            const dn_g = kabi.Qwen4MoeDownGemmArgs{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .w_addr = lw.sw_down.w,
                .s_addr = lw.sw_down.s,
                .b_addr = lw.sw_down.b,
                .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
                .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
                .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
                .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
                .out_addr = self.dAddr(self.sl.moe_out),
                .M = DIM,
                .K = MOE_INTER,
            };
            try sink.dispatch(&self.kernels.moe_down_gemm, .{ (DIM + 127) / 128, max_tiles, 1 }, .{ 256, 1, 1 }, &dn_g);
            sink.barrier();

            const comb = kabi.Qwen4MoeCombineArgs{
                .moe_out_addr = self.dAddr(self.sl.moe_out),
                .rw_addr = self.dAddr(self.sl.top8_w),
                .sh_out_addr = self.dAddr(self.sl.sh_out),
                .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                .hyper_addr = hyper_addr,
                .M = DIM,
            };
            try sink.dispatch(&self.kernels.moe_combine_s, .{ (DIM + 255) / 256, S, 1 }, .{ 256, 1, 1 }, &comb);
            sink.barrier();
            return;
        }
        const pair_s = (S >= 2 and (S & 1) == 0);
        // Stage 1: Fused 64-CTA Router logits + last-CTA top-8 softmax (hidden behind sh_gate_up!)
        //          concurrent with Shared Gate/Up + Shared Expert Gate.
        const rp0 = kabi.Qwen4MoeRouterArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = lw.router_w,
            .idx_out_addr = self.dAddr(self.sl.top8_idx),
            .w_out_addr = self.dAddr(self.sl.top8_w),
            .dim = DIM,
            .num_experts = NUM_EXPERTS,
            .top_k = TOP_K,
            .phase = if (pair_s) 2 else 0,
            .logits_addr = self.dAddr(self.sl.router_logits),
            .sync_addr = self.dAddr(self.sl.router_sync),
        };
        try sink.dispatch(&self.kernels.moe_router, .{ NUM_EXPERTS / 4, if (pair_s) (S / 2) else S, 1 }, .{ 128, 1, 1 }, &rp0);

        const sh_gu = kabi.Qwen4ShGateUpArgs{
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
        };
        if (pair_s) {
            try sink.dispatch(&self.kernels.sh_gate_up_s2, .{ SHARED_INTER / 4, S / 2, 1 }, .{ 128, 1, 1 }, &sh_gu);
        } else {
            try sink.dispatch(&self.kernels.sh_gate_up, .{ SHARED_INTER / 4, S, 1 }, .{ 128, 1, 1 }, &sh_gu);
        }
        try self.recordQmm8(sink, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, 64, S, 0);
        sink.barrier();

        // Stage 2 (4->3 stage fusion!): MoE Gate/Up + Shared Down run concurrently!
        const gu = kabi.Qwen4MoeGateUpArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .gw_addr = lw.sw_gate.w,
            .gs_addr = lw.sw_gate.s,
            .gb_addr = lw.sw_gate.b,
            .uw_addr = lw.sw_up.w,
            .us_addr = lw.sw_up.s,
            .ub_addr = lw.sw_up.b,
            .idx_addr = self.dAddr(self.sl.top8_idx),
            .out_addr = self.dAddr(self.sl.moe_mid),
            .H = MOE_INTER,
            .K = DIM,
            .top_k = TOP_K,
            .group_size = 64,
        };
        if (S >= 2 and S <= 8) {
            try sink.dispatch(&self.kernels.moe_gate_up_s2, .{ MOE_INTER / 4, S * TOP_K, 1 }, .{ 128, 1, 1 }, &gu);
        } else {
            try sink.dispatch(&self.kernels.moe_gate_up, .{ MOE_INTER / 4, TOP_K, S }, .{ 128, 1, 1 }, &gu);
        }
        try self.recordQmm8(sink, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 128, S, 0);
        sink.barrier();

        if (S >= 2 and S <= 8) {
            const dnf2 = kabi.Qwen4MoeDownFusedS2Args{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .w_addr = lw.sw_down.w,
                .s_addr = lw.sw_down.s,
                .b_addr = lw.sw_down.b,
                .idx_addr = self.dAddr(self.sl.top8_idx),
                .rw_addr = self.dAddr(self.sl.top8_w),
                .sh_out_addr = self.dAddr(self.sl.sh_out),
                .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                .hyper_addr = hyper_addr,
                .M = DIM,
                .K = MOE_INTER,
                .S = S,
            };
            try sink.dispatch(&self.kernels.moe_down_fused_s2, .{ DIM / 4, 1, 1 }, .{ 128, 1, 1 }, &dnf2);
        } else {
            const dnf = kabi.Qwen4MoeDownFusedArgs{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .w_addr = lw.sw_down.w,
                .s_addr = lw.sw_down.s,
                .b_addr = lw.sw_down.b,
                .idx_addr = self.dAddr(self.sl.top8_idx),
                .rw_addr = self.dAddr(self.sl.top8_w),
                .sh_out_addr = self.dAddr(self.sl.sh_out),
                .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                .hyper_addr = hyper_addr,
                .M = DIM,
                .K = MOE_INTER,
            };
            try sink.dispatch(&self.kernels.moe_down_fused, .{ DIM / 4, S, 1 }, .{ 128, 1, 1 }, &dnf);
        }
        sink.barrier();
    }

    fn recordMtpStep(
        self: *const Qwen4Nv,
        sink: *DispatchSink,
        mtp: MtpWeights,
        tok_ids_addr: u64,
        hidden_in_addr: u64,
        S: u32,
        pos0: u32,
        bk: usize,
        out_tok_addr: u64,
        compute_logits: bool,
        pos_addr_qk: u64,
        pos_addr_sdpa: u64,
    ) !void {
        // 1. Embed affine8 (tile_count=1) -> ple_emb_vram[S, 2048]
        const emb = kabi.Qwen4EmbedAffine8Args{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .out_bf16 = self.dAddr(self.sl.ple_emb_vram),
            .tok_ids_addr = tok_ids_addr,
            .tok_id = 0,
            .dim = DIM,
            .group_size = 64,
            .tile_count = 1,
        };
        try sink.dispatch(&self.kernels.embed_affine8, .{ S, 1, 1 }, .{ 256, 1, 1 }, &emb);
        sink.barrier();

        // 2. Concurrent pre_fc_norm_embedding & pre_fc_norm_hidden
        const ne = kabi.Qwen4MtpPrepArgs{ .a_addr = self.dAddr(self.sl.ple_emb_vram), .b_addr = mtp.pre_fc_norm_embedding, .c_addr = self.dAddr(self.sl.ple_val), .dim = DIM, .eps = RMS_EPS, .mode = 0 };
        const nh = kabi.Qwen4MtpPrepArgs{ .a_addr = hidden_in_addr, .b_addr = mtp.pre_fc_norm_hidden, .c_addr = self.dAddr(self.sl.hc_normed), .dim = HC_DIM, .eps = RMS_EPS, .mode = 0 };
        try sink.dispatch(&self.kernels.mtp_prep, .{ S, 1, 1 }, .{ 256, 1, 1 }, &ne);
        try sink.dispatch(&self.kernels.mtp_prep, .{ S, 1, 1 }, .{ 256, 1, 1 }, &nh);
        sink.barrier();

        // 3. Concurrent fc_embedding (S rows) & fc_hidden (S * 4 stream rows)
        try self.recordQmm8(sink, mtp.fc_embedding, self.dAddr(self.sl.ple_val), self.dAddr(self.sl.block_out), 0, DIM, DIM, 64, S, 0);
        try self.recordQmm8(sink, mtp.fc_hidden, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.ple_key), 0, DIM, DIM, 64, S * HC_COUNT, 0);
        sink.barrier();

        // 4. Unit-weight combine into 4 HC streams -> sl.hyper[S, 8192]
        const cb = kabi.Qwen4MtpPrepArgs{ .a_addr = self.dAddr(self.sl.ple_key), .b_addr = self.dAddr(self.sl.block_out), .c_addr = self.dAddr(self.sl.hyper), .dim = DIM, .eps = RMS_EPS, .mode = 1 };
        try sink.dispatch(&self.kernels.mtp_prep, .{ DIM / 256, S, 1 }, .{ 256, 1, 1 }, &cb);
        sink.barrier();

        // 5. MTP Full-Attention layer (mtp.layers.0)
        const lw = mtp.layer;
        const ac = self.mtp_kv_cache;
        try self.recordHcMix(sink, lw.attn_hc, self.dAddr(self.sl.hyper), S);
        if (compute_logits) {
            try self.recordQmm8(sink, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, 64, S, 0);
        }
        try self.recordQmm8(sink, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, 64, S, 0);
        try self.recordQmm8(sink, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, 64, S, 0);
        sink.barrier();

        try self.recordAttnQkRope(
            sink,
            ac,
            self.dAddr(self.sl.attn_qg),
            self.dAddr(self.sl.attn_k),
            self.dAddr(self.sl.attn_v),
            lw.q_norm,
            lw.k_norm,
            if (compute_logits) self.dAddr(self.sl.attn_q) else 0,
            pos0,
            S,
            pos_addr_qk,
        );
        sink.barrier();

        if (!compute_logits) return;

        // Only the LAST token (S - 1) needs SDPA, o_proj, MoE, final_mixer, LM Head, and Argmax!
        const last_s: u64 = @as(u64, S - 1);
        const last_h_addr = self.dAddr(self.sl.hyper) + last_s * HC_DIM * 2;

        try self.recordAttnSdpa(
            sink,
            ac,
            self.dAddr(self.sl.attn_q) + last_s * ATTN_Q_DIM * 2,
            self.dAddr(self.sl.attn_qg) + last_s * ATTN_QG_DIM * 2,
            self.dAddr(self.sl.attn_out),
            pos0 + (S - 1),
            1,
            bk,
            pos_addr_sdpa,
        );
        sink.barrier();

        try self.recordQmm8(sink, lw.o_proj, self.dAddr(self.sl.attn_out), last_h_addr, self.dAddr(self.sl.hc_inject) + last_s * HC_COUNT * 4, DIM, ATTN_Q_DIM, 64, 1, 4);
        sink.barrier();

        try self.recordHcMix(sink, lw.mlp_hc, last_h_addr, 1);
        try self.recordMoeBlock(sink, lw, last_h_addr, 1);

        // 6. Final HC mixer + 6-bit LM head + 2-stage Argmax -> out_tok_addr
        try self.recordHcMix(sink, mtp.final_mixer, last_h_addr, 1);
        const lm = kabi.Qwen4QmmAffine6Args{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = self.lm_head.w,
            .s_addr = self.lm_head.s,
            .b_addr = self.lm_head.b,
            .y_addr = self.dAddr(self.sl.mtp_logits_bf16),
            .M = VOCAB,
            .K = DIM,
            .group_size = 64,
            .S = 1,
        };
        try sink.dispatch(&self.kernels.qmm_affine6_s1, .{ (VOCAB + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &lm);
        sink.barrier();

        const am0 = kabi.Qwen4ArgmaxFastArgs{
            .logits_bf16 = self.dAddr(self.sl.mtp_logits_bf16),
            .part_val_addr = self.dAddr(self.sl.argmax_part_val),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
            .out_tok_addr = out_tok_addr,
            .out_val_addr = 0,
            .cand_cnt_addr = 0,
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try sink.dispatch(&self.kernels.argmax_fast, .{ 64, 1, 1 }, .{ 256, 1, 1 }, &am0);
        sink.barrier();
        var am1 = am0;
        am1.phase = 1;
        try sink.dispatch(&self.kernels.argmax_fast, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &am1);
    }

    fn recordForward(
        self: *const Qwen4Nv,
        sink: *DispatchSink,
        S: u32,
        bk: usize,
        gdn_bank: u1,
        compute_logits: bool,
        spec_verify_mtp: bool,
    ) !void {
        const pos_ctrl_addr = self.ioAddr(self.io_layout.step_ctrl);
        const mtp_pos_qk_addr = pos_ctrl_addr + 64;
        const mtp_pos_sdpa_addr = pos_ctrl_addr + 128;

        // 1. Embed affine8 (g=64) + 4x HC tile -> hyper[S, 8192] AND stage ple_emb into VRAM!
        const emb = kabi.Qwen4EmbedAffine8Args{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .out_bf16 = self.dAddr(self.sl.hyper),
            .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
            .tok_id = 0,
            .dim = DIM,
            .group_size = 64,
            .tile_count = HC_COUNT,
            .ple_src_addr = self.ioAddr(self.io_layout.ple_emb),
            .ple_dst_addr = self.dAddr(self.sl.ple_emb_vram),
        };
        try sink.dispatch(&self.kernels.embed_affine8, .{ S, 1, 1 }, .{ 256, 1, 1 }, &emb);
        sink.barrier();

        const alt_bank: u1 = gdn_bank ^ 1;

        // 2. All 40 decoder layers
        for (0..NUM_LAYERS) |l| {
            const lw = self.layers[l];

            if (lw.has_ple) {
                try self.recordQmm8(sink, self.ple.key_proj, self.dAddr(self.sl.ple_emb_vram), self.dAddr(self.sl.ple_key), 0, HC_DIM, DIM, 64, S, 0);
                try self.recordQmm8(sink, self.ple.value_proj, self.dAddr(self.sl.ple_emb_vram), self.dAddr(self.sl.ple_val), 0, DIM, DIM, 64, S, 0);
                sink.barrier();

                const pg = kabi.Qwen4PlePostArgs{
                    .a_addr = self.dAddr(self.sl.ple_key),
                    .b_addr = self.dAddr(self.sl.hyper),
                    .c_addr = self.dAddr(self.sl.ple_val),
                    .d_addr = self.ple.norm_key,
                    .e_addr = self.ple.norm_query,
                    .f_addr = self.ple.norm_conv,
                    .g_addr = self.dAddr(self.sl.ple_gated),
                    .h_addr = self.dAddr(self.sl.ple_conv_in),
                    .dim = DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 0,
                };
                try sink.dispatch(&self.kernels.ple_gate, .{ HC_COUNT, S, 1 }, .{ 256, 1, 1 }, &pg);
                sink.barrier();

                const pc = kabi.Qwen4PlePostArgs{
                    .a_addr = self.dAddr(self.sl.ple_conv_in),
                    .b_addr = self.dAddr(self.sl.ple_gated),
                    .c_addr = self.dAddr(self.sl.hyper),
                    .d_addr = self.ple.conv1d_w,
                    .e_addr = self.dAddr(self.sl.ple_conv_state),
                    .f_addr = if (spec_verify_mtp) self.dAddr(self.sl.ple_conv_hist) else 0,
                    .g_addr = 0,
                    .h_addr = 0,
                    .dim = HC_DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 1,
                };
                try sink.dispatch(&self.kernels.ple_conv, .{ (HC_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &pc);
                sink.barrier();
            }

            // A. Attention / GDN Hyper-Connection Mix
            try self.recordHcMix(sink, lw.attn_hc, self.dAddr(self.sl.hyper), S);

            // B. Token Mixer (GDN or FullAttention)
            if (!lw.is_full_attn) {
                const gc = self.gdn_caches[lw.gdn_idx];
                const qkv_silu_addr = if (spec_verify_mtp) gc.spec_qkv_addr else self.dAddr(self.sl.gdn_qkv_silu);
                const a_addr = if (spec_verify_mtp) gc.spec_a_addr else self.dAddr(self.sl.gdn_a);
                const b_addr = if (spec_verify_mtp) gc.spec_b_addr else self.dAddr(self.sl.gdn_b);

                const fuse_gdn_norm = (S <= 16);
                try self.recordQmm8(sink, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, 64, S, 0);
                // Schedule-only overlap (Fable NV-8 Sec 5.4): for S > 16, `gdn_delta` does not read `gdn_z`,
                // so launch `in_proj_z` concurrently with latency-bound `gdn_delta` instead of here!
                if (fuse_gdn_norm) {
                    try self.recordQmm8(sink, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, 64, S, 0);
                }
                try self.recordQmm8(sink, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, 0, GDN_NV, DIM, 64, S, 0);
                try self.recordQmm8(sink, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, 64, S, 0);
                sink.barrier();

                const cv = kabi.Qwen4GdnConvArgs{
                    .x_addr = self.dAddr(self.sl.gdn_qkv),
                    .state_addr = gc.conv_addr,
                    .w_addr = lw.gdn_conv_w,
                    .out_addr = qkv_silu_addr,
                    .hist_addr = if (spec_verify_mtp) gc.hist_addr else 0,
                    .C = GDN_CONV_DIM,
                    .key_dim = GDN_KEY_DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 2,
                };
                try sink.dispatch(&self.kernels.gdn_conv, .{ 64, 1, 1 }, .{ 128, 1, 1 }, &cv);
                sink.barrier();

                const cur_st = self.gdnStateAddrFor(gc, gdn_bank);
                const out_st = if (spec_verify_mtp) self.gdnStateAddrFor(gc, alt_bank) else cur_st;
                const dl = kabi.Qwen4GdnDeltaArgs{
                    .qkv_addr = qkv_silu_addr,
                    .a_addr = a_addr,
                    .b_addr = b_addr,
                    .A_log_addr = lw.gdn_A_log,
                    .dt_bias_addr = lw.gdn_dt_bias,
                    .state_addr = cur_st,
                    .state_out_addr = out_st,
                    .y_addr = self.dAddr(self.sl.gdn_y),
                    .z_addr = self.dAddr(self.sl.gdn_z),
                    .norm_w_addr = lw.gdn_norm_w,
                    .norm_out_addr = self.dAddr(self.sl.gdn_norm_out),
                    .sync_addr = self.dAddr(self.sl.gdn_sync),
                    .S = S,
                    .flags = if (fuse_gdn_norm) 7 else 3,
                    .eps = RMS_EPS,
                };
                try sink.dispatch(&self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, .{ 128, 1, 1 }, &dl);
                if (!fuse_gdn_norm) {
                    try self.recordQmm8(sink, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, 64, S, 0);
                }
                sink.barrier();

                if (!fuse_gdn_norm) {
                    const rn = kabi.Qwen4RmsNormGatedArgs{
                        .x_addr = self.dAddr(self.sl.gdn_y),
                        .z_addr = self.dAddr(self.sl.gdn_z),
                        .w_addr = lw.gdn_norm_w,
                        .out_addr = self.dAddr(self.sl.gdn_norm_out),
                        .eps = RMS_EPS,
                    };
                    try sink.dispatch(&self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, .{ 32, 1, 1 }, &rn);
                    sink.barrier();
                }

                try self.recordQmm8(sink, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, 64, S, 4);
                sink.barrier();
            } else {
                const ac = self.attn_caches[lw.attn_idx];
                try self.recordQmm8(sink, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, 64, S, 0);
                try self.recordQmm8(sink, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, 64, S, 0);
                try self.recordQmm8(sink, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, 64, S, 0);
                sink.barrier();

                try self.recordAttnQkRope(sink, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), 0, S, pos_ctrl_addr);
                sink.barrier();

                try self.recordAttnSdpa(sink, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), 0, S, bk, pos_ctrl_addr);
                sink.barrier();

                try self.recordQmm8(sink, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, 64, S, 4);
                sink.barrier();
            }

            // C. MLP Hyper-Connection Mix
            try self.recordHcMix(sink, lw.mlp_hc, self.dAddr(self.sl.hyper), S);

            // D. Sparse MoE + Shared Expert
            try self.recordMoeBlock(sink, lw, self.dAddr(self.sl.hyper), S);
        }

        if (!compute_logits) return;

        if (spec_verify_mtp and S == 2) {
            // 3a. Fused S=2 Verify + Speculative MTP Draft 1 (ONE SINGLE SUBMIT!)
            try self.recordHcMix(sink, self.final_mixer, self.dAddr(self.sl.hyper), 2);

            const lm2 = kabi.Qwen4QmmAffine6Args{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = self.lm_head.w,
                .s_addr = self.lm_head.s,
                .b_addr = self.lm_head.b,
                .y_addr = self.dAddr(self.sl.logits_bf16),
                .M = VOCAB,
                .K = DIM,
                .group_size = 64,
                .S = 2,
            };
            try sink.dispatch(&self.kernels.qmm_affine6_s2, .{ (VOCAB + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &lm2);

            // Concurrently with LM Head, snapshot trunk hyper[0..2] -> mtp_hidden_in[0..2] (0.000 ms extra!)
            const cp_h = kabi.Qwen4MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.hyper),
                .b_addr = 0,
                .c_addr = self.dAddr(self.sl.mtp_hidden_in),
                .dim = HC_DIM * 2,
                .eps = 0.0,
                .mode = 2,
            };
            try sink.dispatch(&self.kernels.mtp_prep, .{ (HC_DIM * 2) / 256, 1, 1 }, .{ 256, 1, 1 }, &cp_h);
            sink.barrier();

            const am0 = kabi.Qwen4ArgmaxFastArgs{
                .logits_bf16 = self.dAddr(self.sl.logits_bf16),
                .part_val_addr = self.dAddr(self.sl.argmax_part_val),
                .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
                .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
                .vocab_size = VOCAB,
                .phase = 0,
            };
            try sink.dispatch(&self.kernels.argmax_fast, .{ 64, 2, 1 }, .{ 256, 1, 1 }, &am0);
            sink.barrier();
            var am1 = am0;
            am1.phase = 1;
            try sink.dispatch(&self.kernels.argmax_fast, .{ 1, 2, 1 }, .{ 256, 1, 1 }, &am1);
            sink.sysBarrier(); // Flush out_tok/out_val/cand_cnt to host_coherent before mk_toks & cand_compact!

            // Build speculative seed tokens [tok_ids[1], out_tok[1]] AND compact temperature candidates concurrently!
            const mk_toks = kabi.Qwen4MtpPrepArgs{
                .a_addr = self.ioAddr(self.io_layout.tok_ids),
                .b_addr = self.ioAddr(self.io_layout.out_tok),
                .c_addr = self.dAddr(self.sl.mtp_spec_toks),
                .dim = 2,
                .eps = 0.0,
                .mode = 3,
            };
            try sink.dispatch(&self.kernels.mtp_prep, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &mk_toks);

            const cc = kabi.Qwen4CandCompactArgs{
                .logits_bf16 = self.dAddr(self.sl.logits_bf16),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
                .vocab_size = VOCAB,
                .max_cands = MAX_CANDS,
                .delta = 0.0,
                .delta_addr = self.ioAddr(self.io_layout.cand_delta),
            };
            try sink.dispatch(&self.kernels.cand_compact, .{ 64, 2, 1 }, .{ 256, 1, 1 }, &cc);
            sink.sysBarrier();

            if (self.mtp) |mtp| {
                try self.recordMtpStep(
                    sink,
                    mtp,
                    self.dAddr(self.sl.mtp_spec_toks),
                    self.dAddr(self.sl.mtp_hidden_in),
                    2,
                    0,
                    bk,
                    self.ioAddr(self.io_layout.mtp_draft_toks),
                    true,
                    mtp_pos_qk_addr,
                    mtp_pos_sdpa_addr,
                );
            }
            return;
        }

        // 3b. Plain S=1 (or last-token prefill) Final HC Mixer + 6-bit LM Head + 2-stage Argmax
        const last_hyper_addr = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2;
        try self.recordHcMix(sink, self.final_mixer, last_hyper_addr, 1);

        const lm = kabi.Qwen4QmmAffine6Args{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = self.lm_head.w,
            .s_addr = self.lm_head.s,
            .b_addr = self.lm_head.b,
            .y_addr = self.dAddr(self.sl.logits_bf16),
            .M = VOCAB,
            .K = DIM,
            .group_size = 64,
            .S = 1,
        };
        try sink.dispatch(&self.kernels.qmm_affine6_s1, .{ (VOCAB + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &lm);
        sink.barrier();

        const am0 = kabi.Qwen4ArgmaxFastArgs{
            .logits_bf16 = self.dAddr(self.sl.logits_bf16),
            .part_val_addr = self.dAddr(self.sl.argmax_part_val),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
            .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try sink.dispatch(&self.kernels.argmax_fast, .{ 64, 1, 1 }, .{ 256, 1, 1 }, &am0);
        sink.barrier();

        var am1 = am0;
        am1.phase = 1;
        try sink.dispatch(&self.kernels.argmax_fast, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &am1);
        sink.sysBarrier();

        const cc = kabi.Qwen4CandCompactArgs{
            .logits_bf16 = self.dAddr(self.sl.logits_bf16),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
            .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
            .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
            .vocab_size = VOCAB,
            .max_cands = MAX_CANDS,
            .delta = 0.0,
            .delta_addr = self.ioAddr(self.io_layout.cand_delta),
        };
        try sink.dispatch(&self.kernels.cand_compact, .{ 64, 1, 1 }, .{ 256, 1, 1 }, &cc);
    }

    fn prepareHostInputsStaged(self: *Qwen4Nv, tokens: []const u32, pos0: u32, mtp_pos0: u32) [2]u32 {
        const base = self.io_buf.hostSlice().?;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.step_ctrl))));
        const ple_dst: [*]u16 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.ple_emb))));

        for (tokens, 0..) |t, i| tok_dst[i] = t;
        ctrl_dst[0] = pos0;
        ctrl_dst[16] = mtp_pos0;
        ctrl_dst[32] = mtp_pos0 + 1;
        const next_prev = self.ple_table.lookupBatchStaged(tokens, self.ple_prev_toks, &self.ple_tok_hist, ple_dst);
        hal.nv_memory.cpuStoreFence();
        return next_prev;
    }

    fn readHostOutput(self: *const Qwen4Nv) !struct { tok: u32, val: f32 } {
        hal.nv_memory.cpuFullFence();
        const base = self.io_buf.hostSlice().?;
        const out_tok: *const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.out_tok))));
        const out_val: *const f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.out_val))));
        if (out_tok.* >= VOCAB) return error.InvalidModelOutput;
        return .{ .tok = out_tok.*, .val = out_val.* };
    }

    fn recordLayerPreMoe(
        self: *const Qwen4Nv,
        sink: *DispatchSink,
        l: usize,
        S: u32,
        bk: usize,
        gdn_bank: u1,
        spec_verify_mtp: bool,
    ) !void {
        const pos_ctrl_addr = self.ioAddr(self.io_layout.step_ctrl);
        const alt_bank: u1 = gdn_bank ^ 1;
        const lw = self.layers[l];

        if (lw.has_ple) {
            try self.recordQmm8(sink, self.ple.key_proj, self.dAddr(self.sl.ple_emb_vram), self.dAddr(self.sl.ple_key), 0, HC_DIM, DIM, 64, S, 0);
            try self.recordQmm8(sink, self.ple.value_proj, self.dAddr(self.sl.ple_emb_vram), self.dAddr(self.sl.ple_val), 0, DIM, DIM, 64, S, 0);
            sink.barrier();

            const pg = kabi.Qwen4PlePostArgs{
                .a_addr = self.dAddr(self.sl.ple_key),
                .b_addr = self.dAddr(self.sl.hyper),
                .c_addr = self.dAddr(self.sl.ple_val),
                .d_addr = self.ple.norm_key,
                .e_addr = self.ple.norm_query,
                .f_addr = self.ple.norm_conv,
                .g_addr = self.dAddr(self.sl.ple_gated),
                .h_addr = self.dAddr(self.sl.ple_conv_in),
                .dim = DIM,
                .S = S,
                .eps = RMS_EPS,
                .mode = 0,
            };
            try sink.dispatch(&self.kernels.ple_gate, .{ HC_COUNT, S, 1 }, .{ 256, 1, 1 }, &pg);
            sink.barrier();

            const pc = kabi.Qwen4PlePostArgs{
                .a_addr = self.dAddr(self.sl.ple_conv_in),
                .b_addr = self.dAddr(self.sl.ple_gated),
                .c_addr = self.dAddr(self.sl.hyper),
                .d_addr = self.ple.conv1d_w,
                .e_addr = self.dAddr(self.sl.ple_conv_state),
                .f_addr = if (spec_verify_mtp) self.dAddr(self.sl.ple_conv_hist) else 0,
                .g_addr = 0,
                .h_addr = 0,
                .dim = HC_DIM,
                .S = S,
                .eps = RMS_EPS,
                .mode = 1,
            };
            try sink.dispatch(&self.kernels.ple_conv, .{ (HC_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &pc);
            sink.barrier();
        }

        // A. Attention / GDN Hyper-Connection Mix
        try self.recordHcMix(sink, lw.attn_hc, self.dAddr(self.sl.hyper), S);

        // B. Token Mixer (GDN or FullAttention)
        if (!lw.is_full_attn) {
            const gc = self.gdn_caches[lw.gdn_idx];
            const qkv_silu_addr = if (spec_verify_mtp) gc.spec_qkv_addr else self.dAddr(self.sl.gdn_qkv_silu);
            const a_addr = if (spec_verify_mtp) gc.spec_a_addr else self.dAddr(self.sl.gdn_a);
            const b_addr = if (spec_verify_mtp) gc.spec_b_addr else self.dAddr(self.sl.gdn_b);

            const fuse_gdn_norm = (S <= 16);
            try self.recordQmm8(sink, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, 64, S, 0);
            if (fuse_gdn_norm) {
                try self.recordQmm8(sink, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, 64, S, 0);
            }
            try self.recordQmm8(sink, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, 0, GDN_NV, DIM, 64, S, 0);
            try self.recordQmm8(sink, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, 64, S, 0);
            sink.barrier();

            const cv = kabi.Qwen4GdnConvArgs{
                .x_addr = self.dAddr(self.sl.gdn_qkv),
                .state_addr = gc.conv_addr,
                .w_addr = lw.gdn_conv_w,
                .out_addr = qkv_silu_addr,
                .hist_addr = if (spec_verify_mtp) gc.hist_addr else 0,
                .C = GDN_CONV_DIM,
                .key_dim = GDN_KEY_DIM,
                .S = S,
                .eps = RMS_EPS,
                .mode = 2,
            };
            try sink.dispatch(&self.kernels.gdn_conv, .{ 64, 1, 1 }, .{ 128, 1, 1 }, &cv);
            sink.barrier();

            const cur_st = self.gdnStateAddrFor(gc, gdn_bank);
            const out_st = if (spec_verify_mtp) self.gdnStateAddrFor(gc, alt_bank) else cur_st;
            const dl = kabi.Qwen4GdnDeltaArgs{
                .qkv_addr = qkv_silu_addr,
                .a_addr = a_addr,
                .b_addr = b_addr,
                .A_log_addr = lw.gdn_A_log,
                .dt_bias_addr = lw.gdn_dt_bias,
                .state_addr = cur_st,
                .state_out_addr = out_st,
                .y_addr = self.dAddr(self.sl.gdn_y),
                .z_addr = self.dAddr(self.sl.gdn_z),
                .norm_w_addr = lw.gdn_norm_w,
                .norm_out_addr = self.dAddr(self.sl.gdn_norm_out),
                .sync_addr = self.dAddr(self.sl.gdn_sync),
                .S = S,
                .flags = if (fuse_gdn_norm) 7 else 3,
                .eps = RMS_EPS,
            };
            try sink.dispatch(&self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, .{ 128, 1, 1 }, &dl);
            if (!fuse_gdn_norm) {
                try self.recordQmm8(sink, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, 64, S, 0);
            }
            sink.barrier();

            if (!fuse_gdn_norm) {
                const rn = kabi.Qwen4RmsNormGatedArgs{
                    .x_addr = self.dAddr(self.sl.gdn_y),
                    .z_addr = self.dAddr(self.sl.gdn_z),
                    .w_addr = lw.gdn_norm_w,
                    .out_addr = self.dAddr(self.sl.gdn_norm_out),
                    .eps = RMS_EPS,
                };
                try sink.dispatch(&self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, .{ 32, 1, 1 }, &rn);
                sink.barrier();
            }

            try self.recordQmm8(sink, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, 64, S, 4);
            sink.barrier();
        } else {
            const ac = self.attn_caches[lw.attn_idx];
            try self.recordQmm8(sink, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, 64, S, 0);
            try self.recordQmm8(sink, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, 64, S, 0);
            try self.recordQmm8(sink, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, 64, S, 0);
            sink.barrier();

            try self.recordAttnQkRope(sink, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), 0, S, pos_ctrl_addr);
            sink.barrier();

            try self.recordAttnSdpa(sink, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), 0, S, bk, pos_ctrl_addr);
            sink.barrier();

            try self.recordQmm8(sink, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, 64, S, 4);
            sink.barrier();
        }

        // C. MLP Hyper-Connection Mix
        try self.recordHcMix(sink, lw.mlp_hc, self.dAddr(self.sl.hyper), S);
    }

    fn recordAndPromoteTieredRouting(self: *Qwen4Nv) !void {
        if (self.tier_mgr) |*tm| {
            hal.nv_memory.cpuFullFence();
            const base = self.io_buf.hostSlice().?;
            const all_idx: [*]const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.tier_top8_all))));
            var promos_this_step: u32 = 0;
            for (0..NUM_LAYERS) |l| {
                const before = tm.stats.dma_promotions;
                const allow = self.enable_dma_promote and promos_this_step < 8;
                const ids_ptr: *const [TOP_K]u32 = @ptrCast(all_idx + l * TOP_K);
                try tm.recordLayerRouting(l, ids_ptr, allow);
                if (tm.stats.dma_promotions > before) promos_this_step += 1;
            }
        }
    }

    /// Execute one S=1 decode step in CPU+GPU Hybrid MoE mode (`NV-7B`):
    ///   - GPU executes dense layers + router + shared expert + VRAM-resident hot experts
    ///   - Persistent AVX2/FMA `CpuMoePool` concurrently executes RAM-resident cold experts
    ///     directly from pinned RAM (transferring only 4 KiB activation + 8 KiB output!)
    fn stepOneHybrid(self: *Qwen4Nv, tok_id: u32) !StepResult {
        const tm = &(self.tier_mgr orelse return error.TierManagerNotLoaded);
        const pool = &(self.cpu_pool orelse return error.CpuPoolNotLoaded);
        const toks = [_]u32{tok_id};
        const next_prev = self.prepareHostInputsStaged(&toks, self.pos, self.mtp_pos);
        const bk = splitBucket(self.pos);
        const bank = self.gdn_state_buf_idx;

        errdefer self.poisoned = true;
        const base = self.io_buf.hostSlice().?;
        const hyb_mixed: *const [DIM]u16 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.hybrid_mixed))));
        const hyb_idx: *const [TOP_K]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.hybrid_idx))));
        const hyb_w: *const [TOP_K]f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.hybrid_w))));
        const hyb_cpu_out: *[DIM]f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.hybrid_cpu_out))));

        var total_dispatches: u32 = 0;
        var promos_this_step: u32 = 0;

        for (0..NUM_LAYERS) |l| {
            const lw = self.layers[l];
            if (self.hybrid_pre_graphs[bank][bk][l] == null) {
                var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var sink = DispatchSink{ .target = .{ .graph = &g } };

                if (l == 0) {
                    const emb = kabi.Qwen4EmbedAffine8Args{
                        .w_addr = self.embed_tokens.w,
                        .s_addr = self.embed_tokens.s,
                        .b_addr = self.embed_tokens.b,
                        .out_bf16 = self.dAddr(self.sl.hyper),
                        .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
                        .tok_id = 0,
                        .dim = DIM,
                        .group_size = 64,
                        .tile_count = HC_COUNT,
                        .ple_src_addr = self.ioAddr(self.io_layout.ple_emb),
                        .ple_dst_addr = self.dAddr(self.sl.ple_emb_vram),
                    };
                    try sink.dispatch(&self.kernels.embed_affine8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &emb);
                    sink.barrier();
                }

                try self.recordLayerPreMoe(&sink, l, 1, bk, bank, false);

                // Router (writing top8_idx & top8_w directly to coherent io_buf) + Shared Expert + 4 KiB mixed copy!
                const rp0 = kabi.Qwen4MoeRouterArgs{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .w_addr = lw.router_w,
                    .idx_out_addr = self.ioAddr(self.io_layout.hybrid_idx),
                    .w_out_addr = self.ioAddr(self.io_layout.hybrid_w),
                    .dim = DIM,
                    .num_experts = NUM_EXPERTS,
                    .top_k = TOP_K,
                    .phase = 0,
                    .logits_addr = self.dAddr(self.sl.router_logits),
                    .sync_addr = self.dAddr(self.sl.router_sync),
                };
                try sink.dispatch(&self.kernels.moe_router, .{ NUM_EXPERTS / 4, 1, 1 }, .{ 128, 1, 1 }, &rp0);

                const sh_gu = kabi.Qwen4ShGateUpArgs{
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
                };
                try sink.dispatch(&self.kernels.sh_gate_up, .{ SHARED_INTER / 4, 1, 1 }, .{ 128, 1, 1 }, &sh_gu);
                try self.recordQmm8(&sink, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, 64, 1, 0);

                // Copy 4 KiB BF16 activation `mixed` -> `io_buf.hybrid_mixed` concurrently with router/shared!
                const cp_m = kabi.Qwen4MtpPrepArgs{
                    .a_addr = self.dAddr(self.sl.mixed),
                    .b_addr = 0,
                    .c_addr = self.ioAddr(self.io_layout.hybrid_mixed),
                    .dim = DIM,
                    .eps = 0.0,
                    .mode = 2,
                };
                try sink.dispatch(&self.kernels.mtp_prep, .{ DIM / 256, 1, 1 }, .{ 256, 1, 1 }, &cp_m);
                sink.barrier();
                try self.recordQmm8(&sink, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 128, 1, 0);
                sink.sysBarrier();

                try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.hybrid_pre_graphs[bank][bk][l] = g;
            }

            const pre_g = &self.hybrid_pre_graphs[bank][bk][l].?;
            total_dispatches += @intCast(pre_g.nodes.items.len);
            const pre_comp = try pre_g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
            try self.dev.nv.compute.chan.wait(pre_comp, STEP_TIMEOUT_NS);
            pre_g.in_flight = hal.completion.Completion.none;

            hal.nv_memory.cpuFullFence();
            const ids = hyb_idx.*;
            const ws = hyb_w.*;

            var hot_cnt: usize = 0;
            var cold_jobs: [TOP_K]cpu_moe.ExpertJob = undefined;
            var cold_cnt: usize = 0;
            for (0..TOP_K) |k| {
                const eid = ids[k];
                if (eid >= NUM_EXPERTS) return error.InvalidModelOutput;
                if (tm.isResident(l, eid)) {
                    hot_cnt += 1;
                } else {
                    cold_jobs[cold_cnt] = .{
                        .block_ptr = tm.expertHostPtr(l, eid),
                        .weight = ws[k],
                    };
                    cold_cnt += 1;
                }
            }

            // Overlap GPU hot-expert gate_up (VRAM) with CPU SIMD cold-expert execution (RAM)!
            var hot_comp: ?hal.completion.Completion = null;
            if (hot_cnt > 0) {
                const gu_t = kabi.NvMoeGateUpTierArgs{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .table_addr = lw.expert_table_va,
                    .idx_addr = self.ioAddr(self.io_layout.hybrid_idx),
                    .out_addr = self.dAddr(self.sl.moe_mid),
                    .H = MOE_INTER,
                    .K = DIM,
                    .top_k = TOP_K,
                    .group_size = 64,
                    .num_experts = NUM_EXPERTS,
                    .skip_cold = if (cold_cnt > 0) 1 else 0,
                };
                hot_comp = try self.dev.dispatchAsync(&self.kernels.moe_gate_up_tier, .{ MOE_INTER / 4, TOP_K, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&gu_t), 0);
                total_dispatches += 1;
            }
            if (cold_cnt > 0) {
                pool.executeBatch(hyb_mixed, cold_jobs[0..cold_cnt], hyb_cpu_out);
                tm.stats.cpu_experts += cold_cnt;
                hal.nv_memory.cpuStoreFence();
            }
            if (hot_comp) |hc| {
                try self.dev.nv.compute.chan.wait(hc, STEP_TIMEOUT_NS);
            }

            const dn_t = kabi.NvMoeDownFusedTierArgs{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .table_addr = lw.expert_table_va,
                .idx_addr = self.ioAddr(self.io_layout.hybrid_idx),
                .rw_addr = self.ioAddr(self.io_layout.hybrid_w),
                .sh_out_addr = self.dAddr(self.sl.sh_out),
                .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                .hyper_addr = self.dAddr(self.sl.hyper),
                .M = DIM,
                .K = MOE_INTER,
                .num_experts = NUM_EXPERTS,
                .cpu_out_addr = if (cold_cnt > 0) self.ioAddr(self.io_layout.hybrid_cpu_out) else 0,
            };
            const dn_comp = try self.dev.dispatchAsync(&self.kernels.moe_down_fused_tier, .{ DIM / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dn_t), 0);
            total_dispatches += 1;

            // Record routing & optionally promote hot expert via DMA_COPY once `down` retires!
            if (self.enable_dma_promote and promos_this_step < 8 and cold_cnt > 0) {
                try self.dev.nv.compute.chan.wait(dn_comp, STEP_TIMEOUT_NS);
                const before = tm.stats.dma_promotions;
                try tm.recordLayerRouting(l, &ids, true);
                if (tm.stats.dma_promotions > before) promos_this_step += 1;
            } else {
                try tm.recordLayerRouting(l, &ids, false);
            }
        }

        // Final HC Mixer + 6-bit LM Head + 2-stage Argmax + CandCompact
        if (self.hybrid_head_graph == null) {
            var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
            errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
            var sink = DispatchSink{ .target = .{ .graph = &g } };
            try self.recordHcMix(&sink, self.final_mixer, self.dAddr(self.sl.hyper), 1);
            const lm = kabi.Qwen4QmmAffine6Args{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = self.lm_head.w,
                .s_addr = self.lm_head.s,
                .b_addr = self.lm_head.b,
                .y_addr = self.dAddr(self.sl.logits_bf16),
                .M = VOCAB,
                .K = DIM,
                .group_size = 64,
                .S = 1,
            };
            try sink.dispatch(&self.kernels.qmm_affine6_s1, .{ (VOCAB + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &lm);
            sink.barrier();
            const am0 = kabi.Qwen4ArgmaxFastArgs{
                .logits_bf16 = self.dAddr(self.sl.logits_bf16),
                .part_val_addr = self.dAddr(self.sl.argmax_part_val),
                .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
                .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
                .vocab_size = VOCAB,
                .phase = 0,
            };
            try sink.dispatch(&self.kernels.argmax_fast, .{ 64, 1, 1 }, .{ 256, 1, 1 }, &am0);
            sink.barrier();
            var am1 = am0;
            am1.phase = 1;
            try sink.dispatch(&self.kernels.argmax_fast, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &am1);
            sink.sysBarrier();
            const cc = kabi.Qwen4CandCompactArgs{
                .logits_bf16 = self.dAddr(self.sl.logits_bf16),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
                .vocab_size = VOCAB,
                .max_cands = MAX_CANDS,
                .delta = 0.0,
                .delta_addr = self.ioAddr(self.io_layout.cand_delta),
            };
            try sink.dispatch(&self.kernels.cand_compact, .{ 64, 1, 1 }, .{ 256, 1, 1 }, &cc);
            try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
            self.hybrid_head_graph = g;
        }
        const hg = &self.hybrid_head_graph.?;
        total_dispatches += @intCast(hg.nodes.items.len);
        const h_comp = try hg.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
        try self.dev.nv.compute.chan.wait(h_comp, STEP_TIMEOUT_NS);
        hg.in_flight = hal.completion.Completion.none;

        const out = try self.readHostOutput();
        self.ple_prev_toks = next_prev;
        self.pos += 1;
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        return .{ .next_tok = out.tok, .max_logit = out.val, .dispatches = total_dispatches };
    }

    /// Execute a single S=1 decode step using `.chained`, `.flat`, or `.immediate` mode.
    pub fn stepOne(self: *Qwen4Nv, tok_id: u32, mode: ExecMode) !StepResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (self.pos >= self.max_ctx) return error.ContextFull;
        const toks = [_]u32{tok_id};
        try validateTokens(&toks);

        if (self.hybrid_moe and self.tier_mgr != null and self.cpu_pool != null and mode != .immediate) {
            return self.stepOneHybrid(tok_id);
        }

        const next_prev = self.prepareHostInputsStaged(&toks, self.pos, self.mtp_pos);
        const bk = splitBucket(self.pos);
        const bank = self.gdn_state_buf_idx;
        var dispatches: u32 = 0;

        errdefer self.poisoned = true;
        switch (mode) {
            .chained, .flat => {
                const mode_idx: usize = if (mode == .chained) 0 else 1;
                if (self.s1_graphs[mode_idx][bank][bk] == null) {
                    var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                    errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                    var sink = DispatchSink{ .target = .{ .graph = &g } };
                    try self.recordForward(&sink, 1, bk, bank, true, false);
                    if (mode == .chained) {
                        try g.compileChainedVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                    } else {
                        try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                    }
                    self.s1_graphs[mode_idx][bank][bk] = g;
                }
                const g = &self.s1_graphs[mode_idx][bank][bk].?;
                dispatches = @intCast(g.nodes.items.len);
                const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
                try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
                g.in_flight = hal.completion.Completion.none;
            },
            .immediate => {
                var sink = DispatchSink{ .target = .{ .immediate = self.dev } };
                try self.recordForward(&sink, 1, bk, bank, true, false);
                dispatches = sink.count;
            },
        }

        if (self.tier_mgr != null) {
            try self.recordAndPromoteTieredRouting();
        }

        const out = try self.readHostOutput();
        self.ple_prev_toks = next_prev;
        self.pos += 1;
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        return .{ .next_tok = out.tok, .max_logit = out.val, .dispatches = dispatches };
    }

    /// Prefill a prompt of arbitrary length. When `observe_mtp == true` and MTP is loaded,
    /// also populates `mtp_kv_cache` for `tokens[1..]` paired with `hyper[0..N-2]` and saves
    /// `hyper[N-1]` -> `mtp_prev_tail` so `mtpDraftInitial(first_pred)` is immediately ready!
    pub fn prefill(self: *Qwen4Nv, tokens: []const u32, mode: ExecMode) !StepResult {
        return self.prefillInner(tokens, mode, false);
    }

    fn recordPrefillMtpObserve(
        self: *const Qwen4Nv,
        sink: *DispatchSink,
        S: u32,
        is_first: bool,
        bk: usize,
        is_last: bool,
        mtp_pos_addr: u64,
    ) !void {
        if (is_last) {
            sink.sysBarrier(); // Ensure argmax/cand_compact host-visible writes flush before MTP observe!
        } else {
            sink.barrier();
        }
        if (!is_first) {
            const cp_tail = kabi.Qwen4MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.mtp_prev_tail),
                .b_addr = 0,
                .c_addr = self.dAddr(self.sl.mtp_hidden_in),
                .dim = HC_DIM,
                .eps = 0.0,
                .mode = 2,
            };
            try sink.dispatch(&self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 }, &cp_tail);
        }
        if (S > 1) {
            const shift: u64 = if (!is_first) 1 else 0;
            const cp_mid = kabi.Qwen4MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.hyper),
                .b_addr = 0,
                .c_addr = self.dAddr(self.sl.mtp_hidden_in) + shift * HC_DIM * 2,
                .dim = HC_DIM * (S - 1),
                .eps = 0.0,
                .mode = 2,
            };
            try sink.dispatch(&self.kernels.mtp_prep, .{ (HC_DIM * (S - 1)) / 256, 1, 1 }, .{ 256, 1, 1 }, &cp_mid);
        }
        sink.barrier();
        const cp_save = kabi.Qwen4MtpPrepArgs{
            .a_addr = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2,
            .b_addr = 0,
            .c_addr = self.dAddr(self.sl.mtp_prev_tail),
            .dim = HC_DIM,
            .eps = 0.0,
            .mode = 2,
        };
        try sink.dispatch(&self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 }, &cp_save);

        const obs_count: u32 = if (is_first) (S - 1) else S;
        if (obs_count > 0) {
            const obs_tok_addr = self.ioAddr(self.io_layout.tok_ids) + (if (is_first) @as(u64, 4) else @as(u64, 0));
            try self.recordMtpStep(
                sink,
                self.mtp.?,
                obs_tok_addr,
                self.dAddr(self.sl.mtp_hidden_in),
                obs_count,
                0,
                bk,
                0,
                false,
                mtp_pos_addr,
                0,
            );
        }
    }

    pub fn prefillForMtp(self: *Qwen4Nv, tokens: []const u32) !StepResult {
        if (self.mtp == null) return error.MtpNotLoaded;
        return self.prefillInner(tokens, .flat, true);
    }

    fn prefillInner(self: *Qwen4Nv, tokens: []const u32, mode: ExecMode, observe_mtp: bool) !StepResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextFull;
        if (observe_mtp) {
            if (self.pos == 0) {
                if (self.mtp_pos != 0) return error.MtpStateDesync;
                if (tokens.len - 1 > self.max_ctx) return error.ContextFull;
            } else {
                if (!self.mtp_ready or self.mtp_pos + 1 != self.pos) return error.MtpStateDesync;
                if (self.mtp_pos + tokens.len > self.max_ctx) return error.ContextFull;
            }
        }
        try validateTokens(tokens);

        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        if (mode == .immediate and !observe_mtp) {
            errdefer self.poisoned = true;
            var res: StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
            for (tokens, 0..) |tok, i| {
                const is_last = (i + 1 == tokens.len);
                const toks = [_]u32{tok};
                const next_prev = self.prepareHostInputsStaged(&toks, self.pos, self.mtp_pos);
                var sink = DispatchSink{ .target = .{ .immediate = self.dev } };
                try self.recordForward(&sink, 1, splitBucket(self.pos), self.gdn_state_buf_idx, is_last, false);
                self.ple_prev_toks = next_prev;
                self.pos += 1;
                if (is_last) {
                    const out = try self.readHostOutput();
                    res = .{ .next_tok = out.tok, .max_logit = out.val, .dispatches = sink.count };
                }
            }
            return res;
        }

        errdefer self.poisoned = true;
        var off: usize = 0;
        var res: StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
        while (off < tokens.len) {
            const rem = tokens.len - off;
            const take: usize = @min(rem, MAX_BATCH);
            const is_first = (self.pos == 0 and off == 0);
            const is_last = (off + take == tokens.len);
            const chunk = tokens[off .. off + take];
            const S: u32 = @intCast(take);
            const bk = splitBucket(self.pos + S - 1);
            const bank = self.gdn_state_buf_idx;

            if (S == 1 and is_last and !observe_mtp) {
                return try self.stepOne(chunk[0], mode);
            }

            const next_prev = self.prepareHostInputsStaged(chunk, self.pos, self.mtp_pos);

            if (S == MAX_BATCH) {
                const lidx: usize = if (is_last) 1 else 0;
                const sp_idx: usize = if (bk >= 3) 1 else 0;
                const rec_bk: usize = if (sp_idx == 1) 3 else 0;
                if (!observe_mtp) {
                    if (self.prefill512_graphs[bank][sp_idx][lidx] == null) {
                        var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                        errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                        var sink = DispatchSink{ .target = .{ .graph = &g } };
                        try self.recordForward(&sink, MAX_BATCH, rec_bk, bank, is_last, false);
                        try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                        self.prefill512_graphs[bank][sp_idx][lidx] = g;
                    }
                    const g = &self.prefill512_graphs[bank][sp_idx][lidx].?;
                    const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
                    try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
                    g.in_flight = hal.completion.Completion.none;
                    if (is_last) res.dispatches = @intCast(g.nodes.items.len);
                } else {
                    const fidx: usize = if (is_first) 1 else 0;
                    if (self.prefill512_mtp_graphs[bank][sp_idx][fidx][lidx] == null) {
                        var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                        errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                        var sink = DispatchSink{ .target = .{ .graph = &g } };
                        try self.recordForward(&sink, MAX_BATCH, rec_bk, bank, is_last, false);
                        try self.recordPrefillMtpObserve(&sink, MAX_BATCH, is_first, rec_bk, is_last, self.ioAddr(self.io_layout.step_ctrl) + 64);
                        try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                        self.prefill512_mtp_graphs[bank][sp_idx][fidx][lidx] = g;
                    }
                    const g = &self.prefill512_mtp_graphs[bank][sp_idx][fidx][lidx].?;
                    const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
                    try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
                    g.in_flight = hal.completion.Completion.none;
                    if (is_last) res.dispatches = @intCast(g.nodes.items.len);
                }
            } else {
                var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                defer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var sink = DispatchSink{ .target = .{ .graph = &g } };
                try self.recordForward(&sink, S, bk, bank, is_last, false);
                if (observe_mtp) {
                    try self.recordPrefillMtpObserve(&sink, S, is_first, bk, is_last, self.ioAddr(self.io_layout.step_ctrl) + 64);
                }
                try g.compile(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, .flat);
                const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
                try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
                g.in_flight = hal.completion.Completion.none;
                if (is_last) res.dispatches = @intCast(g.nodes.items.len);
            }

            self.ple_prev_toks = next_prev;
            self.pos += S;
            if (observe_mtp) {
                self.mtp_pos += if (is_first) (S - 1) else S;
            }
            if (is_last) {
                const out = try self.readHostOutput();
                res.next_tok = out.tok;
                res.max_logit = out.val;
            }
            off += take;
        }
        if (observe_mtp) self.mtp_ready = true;
        return res;
    }

    /// Generate the initial MTP draft token after `prefillForMtp` using `(mtp_prev_tail, anchor)`!
    pub fn mtpDraftInitial(self: *Qwen4Nv, anchor: u32) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (!self.mtp_ready or self.pos == 0 or self.mtp_pos + 1 != self.pos) return error.MtpStateDesync;
        if (anchor >= VOCAB) return error.InvalidTokenId;
        if (self.mtp_pos >= self.max_ctx) return error.ContextFull;

        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        errdefer self.poisoned = true;
        const base = self.io_buf.hostSlice().?;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.tok_ids))));
        tok_dst[0] = anchor;
        hal.nv_memory.cpuStoreFence();

        var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
        defer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
        var sink = DispatchSink{ .target = .{ .graph = &g } };
        try self.recordMtpStep(
            &sink,
            mtp,
            self.ioAddr(self.io_layout.tok_ids),
            self.dAddr(self.sl.mtp_prev_tail),
            1,
            self.mtp_pos,
            splitBucket(self.mtp_pos),
            self.ioAddr(self.io_layout.mtp_draft_toks),
            true,
            0,
            0,
        );
        try g.compile(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, .flat);
        const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
        try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
        g.in_flight = hal.completion.Completion.none;

        hal.nv_memory.cpuFullFence();
        const draft_ptr: *const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        self.mtp_pos += 1;
        return draft_ptr.*;
    }

    /// 1-Submit Fused Speculative Verify (`[anchor, draft]`) + Next-Round MTP Draft 1!
    /// Uses cached VRAM-resident `.flat` replay graphs (`s2_mtp_graphs[gdn_buf_idx][bk]`)!
    /// Caller MUST call either `commitFastAccept(pos0)` (when `tok0 == draft`) OR `mtpRollbackAndDraft(pos0, tok0)`!
    pub fn stepVerifyAndDraft(self: *Qwen4Nv, anchor: u32, draft: u32) !VerifyDraftResult {
        return self.stepVerifyAndDraftMode(anchor, draft, false);
    }

    pub fn stepVerifyAndDraftMode(self: *Qwen4Nv, anchor: u32, draft: u32, immediate: bool) !VerifyDraftResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_verify_pending) return error.MtpVerifyAlreadyPending;
        if (self.mtp_pos != self.pos) return error.MtpPositionDesync;
        if (self.pos + 2 > self.max_ctx or self.mtp_pos + 2 > self.max_ctx) return error.ContextFull;
        const toks = [_]u32{ anchor, draft };
        try validateTokens(&toks);

        self.mtp_redraft_ready = false;
        const next_prev = self.prepareHostInputsStaged(&toks, self.pos, self.mtp_pos);
        const bk = splitBucket(self.pos + 1);
        const bank = self.gdn_state_buf_idx;

        errdefer self.poisoned = true;
        var dispatches: u32 = 0;
        if (immediate) {
            var sink = DispatchSink{ .target = .{ .immediate = self.dev } };
            try self.recordForward(&sink, 2, bk, bank, true, true);
            dispatches = sink.count;
        } else {
            if (self.s2_mtp_graphs[bank][bk] == null) {
                var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var sink = DispatchSink{ .target = .{ .graph = &g } };
                try self.recordForward(&sink, 2, bk, bank, true, true);
                try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.s2_mtp_graphs[bank][bk] = g;
            }
            const g = &self.s2_mtp_graphs[bank][bk].?;
            dispatches = @intCast(g.nodes.items.len);
            const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
            try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
            g.in_flight = hal.completion.Completion.none;
        }

        hal.nv_memory.cpuFullFence();
        const base = self.io_buf.hostSlice().?;
        const out_tok: [*]const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.out_tok))));
        const out_val: [*]const f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.out_val))));
        const draft_ptr: *const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (out_tok[0] >= VOCAB or out_tok[1] >= VOCAB or draft_ptr.* >= VOCAB) return error.InvalidModelOutput;

        self.ple_prev_toks = next_prev;
        self.mtp_verify_pending = true;
        self.mtp_pending_pos0 = self.pos;
        self.mtp_pending_bank = bank;
        return .{
            .tok0 = out_tok[0],
            .tok1 = out_tok[1],
            .logit0 = out_val[0],
            .logit1 = out_val[1],
            .spec_next_draft = draft_ptr.*,
            .dispatches = dispatches,
        };
    }

    /// O(1) zero-GPU-cost commit on speculative ACCEPT (`tok0 == draft`)!
    pub fn commitFastAccept(self: *Qwen4Nv, pos0: u32) void {
        if (self.mtp == null or !self.mtp_verify_pending or pos0 != self.mtp_pending_pos0 or self.gdn_state_buf_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return;
        }
        self.mtp_verify_pending = false;
        self.gdn_state_buf_idx ^= 1;
        self.pos = pos0 + 2;
        self.mtp_pos = pos0 + 2;
        self.mtp_redraft_ready = true;
    }

    /// Single-submit GPU rollback + keep=1 GDN commit + fresh MTP draft on speculative REJECT (`tok0 != draft`)!
    pub fn mtpRollbackAndDraft(self: *Qwen4Nv, pos0: u32, bonus_tok: u32, draft_next: bool) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (!self.mtp_verify_pending or pos0 != self.mtp_pending_pos0 or self.gdn_state_buf_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return error.MtpVerifyNotPending;
        }
        if (bonus_tok >= VOCAB) return error.InvalidTokenId;
        if (pos0 >= self.max_ctx) return error.ContextFull;

        errdefer self.poisoned = true;
        self.mtp_verify_pending = false;
        self.mtp_redraft_ready = false;
        // 1. Rewind host PLE prev tokens to keep = 1
        self.ple_prev_toks[0] = self.ple_tok_hist[1];
        self.ple_prev_toks[1] = self.ple_tok_hist[2];

        const base = self.io_buf.hostSlice().?;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.step_ctrl))));
        tok_dst[0] = bonus_tok;
        ctrl_dst[48] = pos0; // dynamic rollback MTP position (+192B into step_ctrl)
        hal.nv_memory.cpuStoreFence();

        const bank = self.gdn_state_buf_idx;
        const bk = splitBucket(pos0);
        const d_idx: usize = if (draft_next) 1 else 0;
        const rb_pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;

        if (self.rollback_graphs[bank][bk][d_idx] == null) {
            var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
            errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
            var sink = DispatchSink{ .target = .{ .graph = &g } };

            // 2. Rewind PLE conv state (9 rows starting at hist[1]) & all 30 GDN conv states (3 rows starting at hist[1])
            const ple_rw = kabi.Qwen4MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.ple_conv_hist) + @as(u64, HC_DIM) * 2,
                .b_addr = 0,
                .c_addr = self.dAddr(self.sl.ple_conv_state),
                .dim = 9 * HC_DIM,
                .eps = 0.0,
                .mode = 2,
            };
            try sink.dispatch(&self.kernels.mtp_prep, .{ (9 * HC_DIM) / 256, 1, 1 }, .{ 256, 1, 1 }, &ple_rw);

            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (lw.is_full_attn) continue;
                const gc = self.gdn_caches[lw.gdn_idx];
                const gdn_rw = kabi.Qwen4MtpPrepArgs{
                    .a_addr = gc.hist_addr + @as(u64, GDN_CONV_DIM) * 2,
                    .b_addr = 0,
                    .c_addr = gc.conv_addr,
                    .dim = 3 * GDN_CONV_DIM,
                    .eps = 0.0,
                    .mode = 2,
                };
                try sink.dispatch(&self.kernels.mtp_prep, .{ (3 * GDN_CONV_DIM) / 256, 1, 1 }, .{ 256, 1, 1 }, &gdn_rw);

                // Advance the original GDN bank in-place by keep=1 (flags=2: write_state ONLY!)
                const cur_st = self.gdnStateAddrFor(gc, bank);
                const dl = kabi.Qwen4GdnDeltaArgs{
                    .qkv_addr = gc.spec_qkv_addr,
                    .a_addr = gc.spec_a_addr,
                    .b_addr = gc.spec_b_addr,
                    .A_log_addr = lw.gdn_A_log,
                    .dt_bias_addr = lw.gdn_dt_bias,
                    .state_addr = cur_st,
                    .state_out_addr = cur_st,
                    .y_addr = 0,
                    .S = 1,
                    .flags = 2,
                    .eps = RMS_EPS,
                };
                try sink.dispatch(&self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, .{ 128, 1, 1 }, &dl);
            }

            // 3. Concurrently run 1-layer MTP step on (bonus_tok, mtp_hidden_in[0]) at dynamic pos0!
            //    Even when draft_next==false, run compute_logits=false so MTP KV row pos0 stays aligned (mtp_pos==pos)!
            try self.recordMtpStep(
                &sink,
                mtp,
                self.ioAddr(self.io_layout.tok_ids),
                self.dAddr(self.sl.mtp_hidden_in),
                1,
                0,
                bk,
                if (draft_next) self.ioAddr(self.io_layout.mtp_draft_toks) else 0,
                draft_next,
                rb_pos_addr,
                rb_pos_addr,
            );

            try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
            self.rollback_graphs[bank][bk][d_idx] = g;
        }
        const g = &self.rollback_graphs[bank][bk][d_idx].?;
        const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
        try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
        g.in_flight = hal.completion.Completion.none;

        self.pos = pos0 + 1;
        self.mtp_pos = pos0 + 1;
        if (!draft_next) return 0;

        hal.nv_memory.cpuFullFence();
        const draft_ptr: *const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        return draft_ptr.*;
    }

    /// Re-run 1-layer MTP draft at `mtp_pos_target` using `mtp_hidden_in[1]` when temperature
    /// sampling picked `sampled_tok1 != vr.tok1` on an accepted speculative round!
    pub fn mtpRedraftSlot1(self: *Qwen4Nv, mtp_pos_target: u32, sampled_tok1: u32) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (!self.mtp_redraft_ready or self.mtp_pos == 0 or mtp_pos_target != self.mtp_pos - 1) return error.MtpStateDesync;
        if (sampled_tok1 >= VOCAB) return error.InvalidTokenId;
        if (mtp_pos_target >= self.max_ctx) return error.ContextFull;

        self.mtp_redraft_ready = false;
        errdefer self.poisoned = true;
        const base = self.io_buf.hostSlice().?;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.tok_ids))));
        tok_dst[0] = sampled_tok1;
        hal.nv_memory.cpuStoreFence();

        var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
        defer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
        var sink = DispatchSink{ .target = .{ .graph = &g } };
        try self.recordMtpStep(
            &sink,
            mtp,
            self.ioAddr(self.io_layout.tok_ids),
            self.dAddr(self.sl.mtp_hidden_in) + @as(u64, HC_DIM) * 2,
            1,
            mtp_pos_target,
            splitBucket(mtp_pos_target),
            self.ioAddr(self.io_layout.mtp_draft_toks),
            true,
            0,
            0,
        );
        try g.compile(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, .flat);
        const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
        try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
        g.in_flight = hal.completion.Completion.none;

        hal.nv_memory.cpuFullFence();
        const draft_ptr: *const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        return draft_ptr.*;
    }

    /// Set dynamic GPU candidate compaction threshold (`<= 0` skips compaction on cycle 1).
    /// Skips host-buffer mutation if device is faulted/poisoned so live in-flight GPU work cannot observe tearing.
    pub fn setCandDelta(self: *Qwen4Nv, delta: f32) void {
        if (self.isDeviceFaulted() or self.poisoned) return;
        self.cand_delta = delta;
        const base = self.io_buf.hostSlice().?;
        const ptr: *f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.cand_delta))));
        ptr.* = delta;
        hal.nv_memory.cpuStoreFence();
    }

    /// Build the exact filtered sampling distribution for logits `slot` (`0` or `1`).
    /// Fast path: reads GPU-compacted `{id, val}` candidates from `io_buf` (~200 bytes!)
    /// when `1 <= top_k <= MAX_CANDS` and `top_k <= cnt <= MAX_CANDS` (guaranteeing exact top-K parity!).
    /// Exact fallback: DMA-copies full `VOCAB` bf16 logits to `logits_host_stg`.
    pub fn buildDistForSlot(
        self: *Qwen4Nv,
        slot: usize,
        cfg: sampler.SampleConfig,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !sampler.FilteredDist {
        if (slot >= 2) return error.InvalidLogitSlot;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        hal.nv_memory.cpuFullFence();
        const base = self.io_buf.hostSlice().?;

        if (self.cand_delta > 0.0 and !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS) {
            const cnts: [*]const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.cand_cnt))));
            const cnt = cnts[slot];
            if (cnt >= cfg.top_k and cnt <= MAX_CANDS) {
                const ids_all: [*]const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.cand_ids))));
                const vals_all: [*]const f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.cand_vals))));
                const off = slot * MAX_CANDS;
                return sampler.buildFilteredDistFromCands(ids_all[off .. off + cnt], vals_all[off .. off + cnt], cfg);
            }
        }

        // Full-vocab exact fallback via CE DMA copy (496 KiB -> ~0.04 ms on PCIe Gen5)
        const src_off = self.sl.logits_bf16 + @as(u64, slot) * @as(u64, VOCAB) * 2;
        try self.dev.copySync(&self.logits_host_stg, 0, &self.vram_scratch, src_off, @as(u64, VOCAB) * 2, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
        const bf16_ptr: [*]const u16 = @ptrCast(@alignCast(self.logits_host_stg.hostSlice().?.ptr));
        return sampler.buildFilteredDist(bf16_ptr[0..VOCAB], cfg, seen_counts);
    }

    /// Zero-retention cryptographic scrub of ALL session VRAM & host I/O buffers.
    /// Fails closed (keeps `poisoned = true` and skips overwriting live buffers) if GPU drain fails!
    pub fn scrubSessionMemoryChecked(self: *Qwen4Nv) !void {
        self.poisoned = true;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        try self.dev.drainAll(STEP_TIMEOUT_NS);
        try zeroVramBuf(self.dev, &self.gdn_state_slab, &self.zero_stg, 0, self.gdn_state_slab.requested_size);
        try zeroVramBuf(self.dev, &self.gdn_conv_slab, &self.zero_stg, 0, self.gdn_conv_slab.requested_size);
        try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, 0, self.sl.total_size);
        try zeroVramBuf(self.dev, &self.attn_kv_slab, &self.zero_stg, 0, self.attn_kv_slab.requested_size);
        if (self.mtp_kv_slab) |*b| {
            try zeroVramBuf(self.dev, b, &self.zero_stg, 0, b.requested_size);
        }
        try self.clearKvArchiveChecked();
        if (self.io_buf.hostSlice()) |s| std.crypto.secureZero(u8, s);
        if (self.logits_host_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
        if (self.cpu_pool) |*cp| cp.scrubSensitiveState();
        if (self.tier_mgr) |*tm| tm.resetRoutingHistory();
        hal.nv_memory.cpuStoreFence();
        self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        self.ple_tok_hist = [_]u32{EOS_TOKEN_ID} ** (2 + MAX_BATCH);
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        self.gdn_state_buf_idx = 0;
        self.mtp_verify_pending = false;
        self.bumpKvGen();
        self.poisoned = false;
    }

    const KvArchiveEntry = struct {
        snap: PrefixSnapshot,
        session_tag: u64,
        last_used_seq: u64,
        trunk_pos: u32,
        mtp_pos: u32,
        kv_q8: bool,
        storage: union(enum) {
            vram: hal.buffer.Buffer,
            host: []u8,
        },
    };

    const KV_ARCHIVE_HOST_BUDGET: u64 = 4096 * 1024 * 1024;
    const KV_ARCHIVE_VRAM_RESERVE: u64 = 2048 * 1024 * 1024;
    const KV_ARCHIVE_DMA_BATCH: usize = 16;

    pub const ClonedLiveSnap = struct {
        snap: PrefixSnapshot,
        session_tag: u64,
    };

    /// Recurrent state checkpoint for instant multi-turn prefix reuse (FullAttn KV stays in VRAM!).
    pub const PrefixSnapshot = struct {
        tokens: []u32,
        pos: u32,
        mtp_pos: u32,
        mtp_ready: bool,
        gdn_state_buf_idx: u1,
        ple_prev_toks: [2]u32,
        ple_conv_state: []u8,
        gdn_conv_slab: []u8,
        gdn_state_bank: []u8,
        mtp_prev_tail: []u8,
        kv_gen: u64 = 0,
        model_tag: usize = 0,

        pub fn clone(self: *const PrefixSnapshot, allocator: std.mem.Allocator) !PrefixSnapshot {
            const toks = try allocator.dupe(u32, self.tokens);
            errdefer {
                std.crypto.secureZero(u8, std.mem.sliceAsBytes(toks));
                allocator.free(toks);
            }
            const ple_b = try allocator.dupe(u8, self.ple_conv_state);
            errdefer {
                std.crypto.secureZero(u8, ple_b);
                allocator.free(ple_b);
            }
            const conv_b = try allocator.dupe(u8, self.gdn_conv_slab);
            errdefer {
                std.crypto.secureZero(u8, conv_b);
                allocator.free(conv_b);
            }
            const st_b = try allocator.dupe(u8, self.gdn_state_bank);
            errdefer {
                std.crypto.secureZero(u8, st_b);
                allocator.free(st_b);
            }
            const tail_b = try allocator.dupe(u8, self.mtp_prev_tail);
            return .{
                .tokens = toks,
                .pos = self.pos,
                .mtp_pos = self.mtp_pos,
                .mtp_ready = self.mtp_ready,
                .gdn_state_buf_idx = self.gdn_state_buf_idx,
                .ple_prev_toks = self.ple_prev_toks,
                .ple_conv_state = ple_b,
                .gdn_conv_slab = conv_b,
                .gdn_state_bank = st_b,
                .mtp_prev_tail = tail_b,
                .kv_gen = self.kv_gen,
                .model_tag = self.model_tag,
            };
        }

        pub fn deinit(self: *PrefixSnapshot, allocator: std.mem.Allocator) void {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.tokens));
            std.crypto.secureZero(u8, self.ple_conv_state);
            std.crypto.secureZero(u8, self.gdn_conv_slab);
            std.crypto.secureZero(u8, self.gdn_state_bank);
            std.crypto.secureZero(u8, self.mtp_prev_tail);
            allocator.free(self.tokens);
            allocator.free(self.ple_conv_state);
            allocator.free(self.gdn_conv_slab);
            allocator.free(self.gdn_state_bank);
            allocator.free(self.mtp_prev_tail);
        }
    };

    fn copyVramToHost(self: *Qwen4Nv, src: *hal.buffer.Buffer, src_off: u64, dst: []u8) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        const chunk = self.snap_stg.requested_size;
        var off: usize = 0;
        while (off < dst.len) {
            const take: usize = @min(dst.len - off, @as(usize, @intCast(chunk)));
            self.dev.copySync(&self.snap_stg, 0, src, src_off + off, take, STEP_TIMEOUT_NS) catch |e| {
                // Do NOT wipe or free snap_stg if DMA retirement is uncertain!
                self.poisoned = true;
                return e;
            };
            hal.nv_memory.cpuFullFence();
            const stg_slice = self.snap_stg.hostSlice().?[0..take];
            @memcpy(dst[off .. off + take], stg_slice);
            // Safe to wipe ONLY after proven DMA completion!
            std.crypto.secureZero(u8, stg_slice);
            off += take;
        }
    }

    fn copyHostToVram(self: *Qwen4Nv, dst: *hal.buffer.Buffer, dst_off: u64, src: []const u8) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        const chunk = self.snap_stg.requested_size;
        var off: usize = 0;
        while (off < src.len) {
            const take: usize = @min(src.len - off, @as(usize, @intCast(chunk)));
            const stg_slice = self.snap_stg.hostSlice().?[0..take];
            @memcpy(stg_slice, src[off .. off + take]);
            hal.nv_memory.cpuStoreFence();
            self.dev.copySync(dst, dst_off + off, &self.snap_stg, 0, take, STEP_TIMEOUT_NS) catch |e| {
                // Do NOT wipe or free snap_stg while DMA may still be reading from it!
                self.poisoned = true;
                return e;
            };
            // Safe to wipe ONLY after proven DMA completion!
            std.crypto.secureZero(u8, stg_slice);
            off += take;
        }
    }

    pub fn capturePrefixSnapshot(self: *Qwen4Nv, allocator: std.mem.Allocator, prefix_tokens: []const u32, mtp_observed: bool) !PrefixSnapshot {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        try self.dev.drainAll(STEP_TIMEOUT_NS);

        if (prefix_tokens.len != self.pos or self.pos > self.max_ctx) return error.InvalidSnapshot;
        const toks = try allocator.dupe(u32, prefix_tokens);
        errdefer {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(toks));
            allocator.free(toks);
        }

        const ple_len: usize = 9 * HC_DIM * 2;
        const gdn_conv_len: usize = @intCast(self.gdn_conv_slab.requested_size);
        const gdn_st_len: usize = @intCast(self.gdn_state_bank_stride);
        const tail_len: usize = HC_DIM * 2;

        const ple_buf = try allocator.alloc(u8, ple_len);
        errdefer {
            std.crypto.secureZero(u8, ple_buf);
            allocator.free(ple_buf);
        }
        const conv_buf = try allocator.alloc(u8, gdn_conv_len);
        errdefer {
            std.crypto.secureZero(u8, conv_buf);
            allocator.free(conv_buf);
        }
        const st_buf = try allocator.alloc(u8, gdn_st_len);
        errdefer {
            std.crypto.secureZero(u8, st_buf);
            allocator.free(st_buf);
        }
        const tail_buf = try allocator.alloc(u8, tail_len);
        errdefer {
            std.crypto.secureZero(u8, tail_buf);
            allocator.free(tail_buf);
        }

        try self.copyVramToHost(&self.vram_scratch, self.sl.ple_conv_state, ple_buf);
        try self.copyVramToHost(&self.gdn_conv_slab, 0, conv_buf);
        const bank_off = @as(u64, self.gdn_state_buf_idx) * self.gdn_state_bank_stride;
        try self.copyVramToHost(&self.gdn_state_slab, bank_off, st_buf);
        try self.copyVramToHost(&self.vram_scratch, self.sl.mtp_prev_tail, tail_buf);

        const mtp_ok = mtp_observed and self.mtp_ready and self.mtp != null and self.pos > 0 and self.mtp_pos + 1 == self.pos and self.pos == prefix_tokens.len;
        return .{
            .tokens = toks,
            .pos = self.pos,
            .mtp_pos = self.mtp_pos,
            .mtp_ready = mtp_ok,
            .gdn_state_buf_idx = self.gdn_state_buf_idx,
            .ple_prev_toks = self.ple_prev_toks,
            .ple_conv_state = ple_buf,
            .gdn_conv_slab = conv_buf,
            .gdn_state_bank = st_buf,
            .mtp_prev_tail = tail_buf,
            .kv_gen = self.kv_gen,
            .model_tag = @intFromPtr(self),
        };
    }

    pub fn restorePrefixSnapshot(self: *Qwen4Nv, snap: *const PrefixSnapshot) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        const ple_len: usize = 9 * HC_DIM * 2;
        const tail_len: usize = HC_DIM * 2;
        const gdn_st_len: usize = @intCast(self.gdn_state_bank_stride);
        const max_bank_idx: u1 = if (self.mtp != null) 1 else 0;
        if (snap.model_tag != @intFromPtr(self) or
            snap.kv_gen != self.kv_gen or
            snap.tokens.len != snap.pos or
            snap.pos > self.max_ctx or
            snap.mtp_pos > self.max_ctx or
            (snap.mtp_ready and (snap.pos == 0 or snap.mtp_pos + 1 != snap.pos)) or
            snap.gdn_state_buf_idx > max_bank_idx or
            snap.ple_conv_state.len != ple_len or
            snap.gdn_conv_slab.len != self.gdn_conv_slab.requested_size or
            snap.gdn_state_bank.len != gdn_st_len or
            snap.mtp_prev_tail.len != tail_len)
        {
            return error.InvalidSnapshot;
        }
        self.poisoned = true;
        try self.dev.drainAll(STEP_TIMEOUT_NS);
        try self.copyHostToVram(&self.vram_scratch, self.sl.ple_conv_state, snap.ple_conv_state);
        try self.copyHostToVram(&self.gdn_conv_slab, 0, snap.gdn_conv_slab);
        const bank_off = @as(u64, snap.gdn_state_buf_idx) * self.gdn_state_bank_stride;
        try self.copyHostToVram(&self.gdn_state_slab, bank_off, snap.gdn_state_bank);
        try self.copyHostToVram(&self.vram_scratch, self.sl.mtp_prev_tail, snap.mtp_prev_tail);
        try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.gdn_sync, 1024);
        try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.router_sync, MAX_BATCH * 128);
        self.pos = snap.pos;
        self.mtp_pos = snap.mtp_pos;
        self.mtp_ready = snap.mtp_ready and self.mtp != null;
        self.mtp_redraft_ready = false;
        self.gdn_state_buf_idx = snap.gdn_state_buf_idx;
        self.ple_prev_toks = snap.ple_prev_toks;
        self.mtp_verify_pending = false;
        self.poisoned = false;
    }

    fn copySpansVramBatch(self: *Qwen4Nv, arch_buf: *hal.buffer.Buffer, spans: []const kv_archive.SpanCopy, to_archive: bool) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        var batch_cnt: usize = 0;
        var last_c = hal.completion.Completion.none;
        for (spans) |sp| {
            const live_buf: *hal.buffer.Buffer = if (sp.is_mtp)
                &(self.mtp_kv_slab orelse return error.InvalidArchiveBounds)
            else
                &self.attn_kv_slab;
            const c = if (to_archive)
                self.dev.copyAsync(arch_buf, sp.arch_off, live_buf, sp.slab_off, sp.len)
            else
                self.dev.copyAsync(live_buf, sp.slab_off, arch_buf, sp.arch_off, sp.len);
            last_c = c catch |e| {
                self.poisoned = true;
                return e;
            };
            batch_cnt += 1;
            if (batch_cnt >= KV_ARCHIVE_DMA_BATCH) {
                self.dev.nv.copy.chan.wait(last_c, STEP_TIMEOUT_NS) catch |e| {
                    self.poisoned = true;
                    return e;
                };
                batch_cnt = 0;
            }
        }
        if (batch_cnt > 0) {
            self.dev.nv.copy.chan.wait(last_c, STEP_TIMEOUT_NS) catch |e| {
                self.poisoned = true;
                return e;
            };
        }
    }

    fn freeArchiveEntryChecked(self: *Qwen4Nv, entry: *KvArchiveEntry) !void {
        switch (entry.storage) {
            .vram => |*buf| {
                const sz = buf.requested_size;
                if (!self.isDeviceFaulted()) {
                    zeroVramBuf(self.dev, buf, &self.zero_stg, 0, sz) catch {};
                }
                try self.dev.freeBufferChecked(buf);
                self.kv_archive_vram_used -|= sz;
            },
            .host => |slice| {
                const sz: u64 = slice.len;
                std.crypto.secureZero(u8, slice);
                self.allocator.free(slice);
                self.kv_archive_host_used -|= sz;
            },
        }
        entry.snap.deinit(self.allocator);
    }

    pub fn clearKvArchiveChecked(self: *Qwen4Nv) !void {
        var had_err = false;
        for (&self.kv_archive) |*slot_opt| {
            if (slot_opt.*) |*entry| {
                self.freeArchiveEntryChecked(entry) catch {
                    had_err = true;
                    continue;
                };
                slot_opt.* = null;
            }
        }
        if (had_err) return error.ArchiveClearFailed;
    }

    fn archiveSlotViews(self: *const Qwen4Nv) [kv_archive.MAX_SLOTS]?kv_archive.SlotView {
        var views: [kv_archive.MAX_SLOTS]?kv_archive.SlotView = .{null} ** kv_archive.MAX_SLOTS;
        for (self.kv_archive, 0..) |opt, i| {
            if (opt) |e| {
                views[i] = .{
                    .tokens = e.snap.tokens,
                    .session_tag = e.session_tag,
                    .last_used_seq = e.last_used_seq,
                    .mtp_ready = e.snap.mtp_ready,
                    .pos = e.snap.pos,
                    .mtp_pos = e.snap.mtp_pos,
                };
            }
        }
        return views;
    }

    pub fn findBestArchiveMatch(
        self: *const Qwen4Nv,
        prompt_ids: []const u32,
        require_mtp: bool,
        session_tag: u64,
    ) ?kv_archive.ArchiveMatch {
        if (self.kv_archive_slots == 0) return null;
        const views = self.archiveSlotViews();
        const idx = kv_archive.findBestMatch(views[0..self.kv_archive_slots], prompt_ids, require_mtp, session_tag) orelse return null;
        const e = self.kv_archive[idx] orelse return null;
        return .{ .slot = idx, .len = e.snap.tokens.len };
    }

    /// Archive the live KV rows `[0..snap.pos)` (+ MTP `[0..snap.mtp_pos)`) paired with an already-captured
    /// prompt-end `PrefixSnapshot` BEFORE destructive `resetCache()` / `invalidateBeyond()` / archive swap.
    pub fn archiveLiveSnapshot(
        self: *Qwen4Nv,
        snap: *const PrefixSnapshot,
        session_tag: u64,
        pinned_slot: ?usize,
    ) !bool {
        if (self.kv_archive_slots == 0) return false;
        if (self.poisoned or self.isDeviceFaulted()) return false;
        if (snap.model_tag != @intFromPtr(self) or snap.kv_gen != self.kv_gen) return false;
        if (snap.tokens.len < kv_archive.MIN_ARCHIVE_TOKENS or snap.tokens.len != snap.pos or snap.pos > self.max_ctx) return false;

        const views = self.archiveSlotViews();
        const target = kv_archive.chooseArchiveSlot(views[0..self.kv_archive_slots], self.kv_archive_slots, snap.tokens, pinned_slot) orelse return false;

        const mtp_rows: u32 = if (self.mtp_kv_slab != null and snap.mtp_ready and snap.mtp_pos > 0 and snap.mtp_pos <= self.max_ctx)
            snap.mtp_pos
        else
            0;
        var spans: [kv_archive.MAX_SPANS]kv_archive.SpanCopy = undefined;
        const layout = try kv_archive.buildCompactSpans(&spans, NUM_ATTN_LAYERS, ATTN_NKV, ATTN_HD, self.max_ctx, snap.pos, mtp_rows, self.kv_q8);

        try self.dev.drainAll(STEP_TIMEOUT_NS);

        var reclaim_vram: u64 = 0;
        var reclaim_host: u64 = 0;
        if (self.kv_archive[target]) |*old| {
            switch (old.storage) {
                .vram => |b| reclaim_vram = b.requested_size,
                .host => |h| reclaim_host = h.len,
            }
        }

        const free_vram = self.dev.queryFreeVram() catch 0;
        const proj_vram = (self.kv_archive_vram_used -| reclaim_vram) + layout.total_bytes;
        const want_vram = self.kv_archive_vram_budget > 0 and
            proj_vram <= self.kv_archive_vram_budget and
            free_vram + reclaim_vram >= layout.total_bytes + KV_ARCHIVE_VRAM_RESERVE;
        const proj_host = (self.kv_archive_host_used -| reclaim_host) + layout.total_bytes;
        if (!want_vram and proj_host > KV_ARCHIVE_HOST_BUDGET) return false;

        var cloned_snap = try snap.clone(self.allocator);
        errdefer cloned_snap.deinit(self.allocator);

        if (self.kv_archive[target]) |*old| {
            try self.freeArchiveEntryChecked(old);
            self.kv_archive[target] = null;
        }

        var storage: @FieldType(KvArchiveEntry, "storage") = undefined;
        if (want_vram) {
            var vbuf = self.dev.allocBuffer(layout.total_bytes, .vram_local, .bulk, false) catch blk_fb: {
                if (proj_host > KV_ARCHIVE_HOST_BUDGET) return false;
                const hbuf = try self.allocator.alloc(u8, @intCast(layout.total_bytes));
                errdefer {
                    std.crypto.secureZero(u8, hbuf);
                    self.allocator.free(hbuf);
                }
                for (spans[0..layout.count]) |sp| {
                    const live_buf: *hal.buffer.Buffer = if (sp.is_mtp) &(self.mtp_kv_slab.?) else &self.attn_kv_slab;
                    try self.copyVramToHost(live_buf, sp.slab_off, hbuf[@intCast(sp.arch_off)..][0..@intCast(sp.len)]);
                }
                self.kv_archive_host_used += layout.total_bytes;
                storage = .{ .host = hbuf };
                break :blk_fb null;
            };
            if (vbuf) |*vb| {
                self.copySpansVramBatch(vb, spans[0..layout.count], true) catch |e| {
                    if (!self.isDeviceFaulted()) {
                        self.dev.freeBuffer(vb);
                    }
                    return e;
                };
                self.kv_archive_vram_used += vb.requested_size;
                storage = .{ .vram = vb.* };
            }
        } else {
            const hbuf = try self.allocator.alloc(u8, @intCast(layout.total_bytes));
            errdefer {
                std.crypto.secureZero(u8, hbuf);
                self.allocator.free(hbuf);
            }
            for (spans[0..layout.count]) |sp| {
                const live_buf: *hal.buffer.Buffer = if (sp.is_mtp) &(self.mtp_kv_slab.?) else &self.attn_kv_slab;
                try self.copyVramToHost(live_buf, sp.slab_off, hbuf[@intCast(sp.arch_off)..][0..@intCast(sp.len)]);
            }
            self.kv_archive_host_used += layout.total_bytes;
            storage = .{ .host = hbuf };
        }

        self.kv_archive_seq +%= 1;
        self.kv_archive[target] = .{
            .snap = cloned_snap,
            .session_tag = session_tag,
            .last_used_seq = self.kv_archive_seq,
            .trunk_pos = snap.pos,
            .mtp_pos = mtp_rows,
            .kv_q8 = self.kv_q8,
            .storage = storage,
        };
        return true;
    }

    /// Restore full KV + MTP KV + recurrent state from archive `slot`, assigning a fresh monotonic `kv_gen`.
    pub fn restoreFromKvArchive(self: *Qwen4Nv, slot: usize) !kv_archive.RestoreInfo {
        if (slot >= self.kv_archive_slots) return error.InvalidSnapshot;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        const entry = &(self.kv_archive[slot] orelse return error.InvalidSnapshot);
        if (entry.kv_q8 != self.kv_q8 or entry.trunk_pos != entry.snap.pos or entry.trunk_pos > self.max_ctx) {
            return error.InvalidSnapshot;
        }
        var ts0: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts0);
        const t0_ns: u64 = @as(u64, @intCast(ts0.sec)) * 1_000_000_000 + @as(u64, @intCast(ts0.nsec));

        var spans: [kv_archive.MAX_SPANS]kv_archive.SpanCopy = undefined;
        const layout = try kv_archive.buildCompactSpans(&spans, NUM_ATTN_LAYERS, ATTN_NKV, ATTN_HD, self.max_ctx, entry.trunk_pos, entry.mtp_pos, self.kv_q8);

        self.poisoned = true;
        try self.dev.drainAll(STEP_TIMEOUT_NS);

        var backend: kv_archive.ArchiveBackend = .none;
        switch (entry.storage) {
            .vram => |*vb| {
                try self.copySpansVramBatch(vb, spans[0..layout.count], false);
                backend = .vram;
            },
            .host => |hbuf| {
                if (hbuf.len < layout.total_bytes) return error.InvalidSnapshot;
                for (spans[0..layout.count]) |sp| {
                    const live_buf: *hal.buffer.Buffer = if (sp.is_mtp) &(self.mtp_kv_slab orelse return error.InvalidSnapshot) else &self.attn_kv_slab;
                    try self.copyHostToVram(live_buf, sp.slab_off, hbuf[@intCast(sp.arch_off)..][0..@intCast(sp.len)]);
                }
                backend = .host;
            },
        }

        const snap = &entry.snap;
        try self.copyHostToVram(&self.vram_scratch, self.sl.ple_conv_state, snap.ple_conv_state);
        try self.copyHostToVram(&self.gdn_conv_slab, 0, snap.gdn_conv_slab);
        const bank_off = @as(u64, snap.gdn_state_buf_idx) * self.gdn_state_bank_stride;
        try self.copyHostToVram(&self.gdn_state_slab, bank_off, snap.gdn_state_bank);
        try self.copyHostToVram(&self.vram_scratch, self.sl.mtp_prev_tail, snap.mtp_prev_tail);
        try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.gdn_sync, 1024);
        try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.router_sync, MAX_BATCH * 128);

        self.pos = snap.pos;
        self.mtp_pos = snap.mtp_pos;
        self.mtp_ready = snap.mtp_ready and self.mtp != null and entry.mtp_pos == snap.mtp_pos;
        self.mtp_redraft_ready = false;
        self.gdn_state_buf_idx = snap.gdn_state_buf_idx;
        self.ple_prev_toks = snap.ple_prev_toks;
        self.mtp_verify_pending = false;
        self.bumpKvGen();
        self.kv_archive_seq +%= 1;
        entry.last_used_seq = self.kv_archive_seq;
        self.poisoned = false;

        var ts1: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts1);
        const t1_ns: u64 = @as(u64, @intCast(ts1.sec)) * 1_000_000_000 + @as(u64, @intCast(ts1.nsec));
        return .{
            .cached_tokens = snap.tokens.len,
            .backend = backend,
            .elapsed_ns = t1_ns -| t0_ns,
        };
    }

    pub fn cloneArchiveSnapshotForLive(self: *const Qwen4Nv, slot: usize, allocator: std.mem.Allocator) !ClonedLiveSnap {
        if (slot >= self.kv_archive_slots) return error.InvalidSnapshot;
        const entry = &(self.kv_archive[slot] orelse return error.InvalidSnapshot);
        var c = try entry.snap.clone(allocator);
        c.kv_gen = self.kv_gen;
        c.model_tag = @intFromPtr(self);
        return .{ .snap = c, .session_tag = entry.session_tag };
    }
};
