//! Qwen4-35B-A3B Apple AGX model geometry, UMA weight slab store, mmap'd PLE table,
//! and strict tensor shape/dtype validators.

const std = @import("std");
const agx_dev = @import("../../hal/apple/agx_device.zig");
const capabilities = @import("../../hal/capabilities.zig");
const safetensors = @import("../../safetensors.zig");
const weights_mod = @import("../../tensor_io.zig");
const q4_ane = @import("qwen4_ane_prefill.zig");
const ane_pack = @import("qwen4_ane_pack.zig");
const q4c = @import("../qwen4_common.zig");

const shared_w = @import("../paged_kv/qwen4_weights.zig");

const DIM = shared_w.DIM;
const GDN_NV = shared_w.GDN_NV;
const GDN_VAL_DIM = shared_w.GDN_VAL_DIM;
const NUM_EXPERTS = shared_w.NUM_EXPERTS;
const SHARED_INTER = shared_w.SHARED_INTER;
const TensorEntry = shared_w.TensorEntry;

const WEIGHT_SLAB_SIZE: u64 = 256 * 1024 * 1024;

const SlabEntry = struct {
    buf: agx_dev.AgxBuffer,
    used: u64 = 0,
};

pub const AgxQ4WeightStore = struct {
    allocator: std.mem.Allocator,
    slabs: std.ArrayListUnmanaged(SlabEntry) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorEntry) = .empty,
    names: std.ArrayListUnmanaged([]u8) = .empty,
    total_bytes: u64 = 0,

    pub fn deinit(self: *AgxQ4WeightStore, dev: *agx_dev.AgxDevice) void {
        for (self.slabs.items) |*s| dev.freeBuffer(&s.buf);
        self.slabs.deinit(self.allocator);
        for (self.names.items) |n| self.allocator.free(n);
        self.names.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        self.total_bytes = 0;
    }

    pub fn totalBytes(self: *const AgxQ4WeightStore) u64 {
        return self.total_bytes;
    }

    fn allocInSlab(self: *AgxQ4WeightStore, dev: *agx_dev.AgxDevice, nbytes: u64) !struct { va: u64, ptr: [*]u8 } {
        const aligned = std.mem.alignForward(u64, nbytes, 256);
        for (self.slabs.items) |*s| {
            if (s.used + aligned <= s.buf.size) {
                const off = s.used;
                s.used += aligned;
                return .{
                    .va = s.buf.gpu_va + off,
                    .ptr = s.buf.hostSlice().?.ptr + @as(usize, @intCast(off)),
                };
            }
        }
        const buf = try dev.allocBuffer(@max(WEIGHT_SLAB_SIZE, aligned), false, false, true);
        errdefer {
            var tmp = buf;
            dev.freeBuffer(&tmp);
        }
        try self.slabs.append(self.allocator, .{ .buf = buf, .used = aligned });
        self.total_bytes += buf.size;
        return .{ .va = buf.gpu_va, .ptr = buf.hostSlice().?.ptr };
    }

    pub fn loadFromDir(
        allocator: std.mem.Allocator,
        dev: *agx_dev.AgxDevice,
        model_dir: []const u8,
        load_mtp: bool,
    ) !AgxQ4WeightStore {
        const parsed = try shared_w.loadWeightMap(allocator, model_dir);
        defer parsed.deinit();
        const wmap = try shared_w.extractWeightMap(parsed.value);

        var files_set = std.StringHashMap(void).init(allocator);
        defer files_set.deinit();
        var it = wmap.iterator();
        while (it.next()) |e| {
            if (!shared_w.tensorWanted(e.key_ptr.*, load_mtp)) continue;
            if (e.value_ptr.* == .string) try files_set.put(e.value_ptr.string, {});
        }

        var store: AgxQ4WeightStore = .{ .allocator = allocator };
        errdefer store.deinit(dev);

        var fit = files_set.keyIterator();
        while (fit.next()) |fname_ptr| {
            const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, fname_ptr.* });
            defer allocator.free(full_path);
            var sf = try safetensors.SafetensorsFile.open(allocator, full_path);
            defer sf.deinit();

            for (sf.tensors) |meta| {
                const tname = meta.name;
                if (!shared_w.tensorWanted(tname, load_mtp)) continue;
                const mapped = wmap.get(tname) orelse continue;
                if (mapped != .string or !std.mem.eql(u8, mapped.string, fname_ptr.*)) continue;

                const raw = sf.tensorBytes(meta);
                const loc = try store.allocInSlab(dev, raw.len);
                @memcpy(loc.ptr[0..raw.len], raw);

                if (shared_w.isFoldedOneNormTensor(tname)) {
                    const dst_u16: [*]u16 = @ptrCast(@alignCast(loc.ptr));
                    for (0..raw.len / 2) |i| {
                        dst_u16[i] = weights_mod.f32ToBf16(1.0 + weights_mod.bf16ToF32(dst_u16[i]));
                    }
                }

                const owned = try allocator.dupe(u8, tname);
                var owned_in_list = false;
                errdefer if (!owned_in_list) allocator.free(owned);
                try store.names.append(allocator, owned);
                owned_in_list = true;

                var entry: TensorEntry = .{
                    .va = loc.va,
                    .host_ptr = loc.ptr,
                    .nbytes = raw.len,
                    .ndim = @intCast(@min(meta.shape.len, 4)),
                    .dtype = shared_w.TensorDtype.fromSafetensors(meta.dtype),
                };
                for (0..entry.ndim) |d| entry.shape[d] = meta.shape[d];
                try store.tensors.put(allocator, owned, entry);
            }
        }
        capabilities.cpuStoreFence();
        return store;
    }

    pub fn require(self: *const AgxQ4WeightStore, name: []const u8) !TensorEntry {
        return self.tensors.get(name) orelse {
            std.debug.print("qwen4_agx: missing tensor '{s}'\n", .{name});
            return error.MissingTensor;
        };
    }

    pub fn requireFmt(self: *const AgxQ4WeightStore, comptime fmt: []const u8, args: anytype) !TensorEntry {
        var buf: [256]u8 = undefined;
        return self.require(try std.fmt.bufPrint(&buf, fmt, args));
    }

    pub fn hostSlice(entry: TensorEntry) []const u8 {
        return entry.host_ptr[0..@intCast(entry.nbytes)];
    }

    pub fn hostPtr(_: *const AgxQ4WeightStore, entry: TensorEntry) ![]const u8 {
        return hostSlice(entry);
    }
};

fn loadAneHostDesc(
    store: *const AgxQ4WeightStore,
    comptime fmt: []const u8,
    args: anytype,
    M: usize,
    K: usize,
    gs: u32,
) !ane_pack.Affine8HostDesc {
    var name_buf: [256]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&name_buf, fmt, args);
    const w = try store.requireFmt("{s}.weight", .{prefix});
    const s = try store.requireFmt("{s}.scales", .{prefix});
    const b = try store.requireFmt("{s}.biases", .{prefix});
    return .{
        .w_ptr = w.host_ptr,
        .s_ptr = @ptrCast(@alignCast(s.host_ptr)),
        .b_ptr = @ptrCast(@alignCast(b.host_ptr)),
        .M = M,
        .K = K,
        .group_size = @intCast(gs),
    };
}

pub fn buildAneLayerHostWeights(
    store: *const AgxQ4WeightStore,
    layers: *const [shared_w.NUM_LAYERS]shared_w.LayerWeights,
) ![shared_w.NUM_LAYERS]q4_ane.LayerAneHostWeights {
    var out: [shared_w.NUM_LAYERS]q4_ane.LayerAneHostWeights = undefined;
    var pbuf: [64]u8 = undefined;
    for (0..shared_w.NUM_LAYERS) |l| {
        const lw = layers[l];
        const prefix = try std.fmt.bufPrint(&pbuf, "language_model.model.layers.{d}", .{l});
        var entry: q4_ane.LayerAneHostWeights = .{
            .sh_gate = try loadAneHostDesc(store, "{s}.mlp.shared_expert.gate_proj", .{prefix}, SHARED_INTER, DIM, lw.sh_gate.group_size),
            .sh_up = try loadAneHostDesc(store, "{s}.mlp.shared_expert.up_proj", .{prefix}, SHARED_INTER, DIM, lw.sh_up.group_size),
            .sh_down = try loadAneHostDesc(store, "{s}.mlp.shared_expert.down_proj", .{prefix}, DIM, SHARED_INTER, lw.sh_down.group_size),
            .is_full_attn = lw.is_full_attn,
            .gdn_slot = lw.gdn_slot,
            .attn_slot = lw.attn_slot,
        };
        if (!lw.is_full_attn) {
            entry.in_proj_z = try loadAneHostDesc(store, "{s}.linear_attn.in_proj_z", .{prefix}, GDN_VAL_DIM, DIM, lw.in_proj_z.group_size);
            entry.in_proj_qkv = try loadAneHostDesc(store, "{s}.linear_attn.in_proj_qkv", .{prefix}, shared_w.GDN_CONV_DIM, DIM, lw.in_proj_qkv.group_size);
            entry.out_proj_gdn = try loadAneHostDesc(store, "{s}.linear_attn.out_proj", .{prefix}, DIM, GDN_VAL_DIM, lw.out_proj_gdn.group_size);
        } else {
            entry.q_proj = try loadAneHostDesc(store, "{s}.self_attn.q_proj", .{prefix}, shared_w.ATTN_QG_DIM, DIM, lw.q_proj.group_size);
            entry.o_proj = try loadAneHostDesc(store, "{s}.self_attn.o_proj", .{prefix}, DIM, shared_w.ATTN_Q_DIM, lw.o_proj.group_size);
        }
        out[l] = entry;
    }
    return out;
}

const loadQuantChecked = shared_w.loadQuantChecked;
const loadNormChecked = shared_w.loadNormChecked;

pub fn loadHcWeights(store: *const AgxQ4WeightStore, comptime fmt: []const u8, args: anytype, has_inject: bool) !shared_w.HcWeights {
    return q4c.loadHcWeights(shared_w, store, fmt, args, has_inject);
}

pub fn loadLayerWeights(
    store: *const AgxQ4WeightStore,
    prefix: []const u8,
    orig_idx: usize,
    is_full_attn: bool,
    gdn_slot: usize,
    attn_slot: usize,
) !shared_w.LayerWeights {
    var lw: shared_w.LayerWeights = .{
        .orig_idx = orig_idx,
        .is_full_attn = is_full_attn,
        .has_ple = (orig_idx == 1),
        .gdn_slot = gdn_slot,
        .attn_slot = attn_slot,
        .attn_hc = try loadHcWeights(store, "{s}.attn_hyper_connection", .{prefix}, true),
        .mlp_hc = try loadHcWeights(store, "{s}.mlp_hyper_connection", .{prefix}, true),
    };

    if (is_full_attn) {
        lw.q_proj = try loadQuantChecked(store, "{s}.self_attn.q_proj", .{prefix}, shared_w.ATTN_QG_DIM, DIM, 8, 0);
        lw.k_proj = try loadQuantChecked(store, "{s}.self_attn.k_proj", .{prefix}, shared_w.ATTN_KV_DIM, DIM, 8, 0);
        lw.v_proj = try loadQuantChecked(store, "{s}.self_attn.v_proj", .{prefix}, shared_w.ATTN_KV_DIM, DIM, 8, 0);
        lw.o_proj = try loadQuantChecked(store, "{s}.self_attn.o_proj", .{prefix}, DIM, shared_w.ATTN_Q_DIM, 8, 0);
        lw.q_norm = try loadNormChecked(store, "{s}.self_attn.q_norm.weight", .{prefix}, shared_w.ATTN_HD);
        lw.k_norm = try loadNormChecked(store, "{s}.self_attn.k_norm.weight", .{prefix}, shared_w.ATTN_HD);
    } else {
        lw.in_proj_qkv = try loadQuantChecked(store, "{s}.linear_attn.in_proj_qkv", .{prefix}, shared_w.GDN_CONV_DIM, DIM, 8, 0);
        lw.in_proj_z = try loadQuantChecked(store, "{s}.linear_attn.in_proj_z", .{prefix}, GDN_VAL_DIM, DIM, 8, 0);
        lw.in_proj_a = try loadQuantChecked(store, "{s}.linear_attn.in_proj_a", .{prefix}, GDN_NV, DIM, 8, 0);
        lw.in_proj_b = try loadQuantChecked(store, "{s}.linear_attn.in_proj_b", .{prefix}, GDN_NV, DIM, 8, 0);
        lw.out_proj_gdn = try loadQuantChecked(store, "{s}.linear_attn.out_proj", .{prefix}, DIM, GDN_VAL_DIM, 8, 0);
        lw.gdn_conv_w = try shared_w.loadConv1dChecked(store, "{s}.linear_attn.conv1d.weight", .{prefix}, shared_w.GDN_CONV_DIM, 4);
        lw.gdn_A_log = try loadNormChecked(store, "{s}.linear_attn.A_log", .{prefix}, GDN_NV);
        lw.gdn_dt_bias = try loadNormChecked(store, "{s}.linear_attn.dt_bias", .{prefix}, GDN_NV);
        lw.gdn_norm_w = try loadNormChecked(store, "{s}.linear_attn.norm.weight", .{prefix}, shared_w.GDN_DV);
    }

    const rw = try store.requireFmt("{s}.mlp.gate.weight", .{prefix});
    if (rw.dtype != .bf16) return error.InvalidTensorDtype;
    if (rw.nbytes != @as(u64, NUM_EXPERTS) * DIM * 2) return error.InvalidTensorSize;
    if (rw.ndim != 2 or rw.shape[0] != NUM_EXPERTS or rw.shape[1] != DIM) return error.InvalidTensorShape;
    lw.router_w = rw.va;

    lw.exp_gate = try loadQuantChecked(store, "{s}.mlp.switch_mlp.gate_proj", .{prefix}, @as(u64, NUM_EXPERTS) * shared_w.MOE_INTER, DIM, 4, 64);
    lw.exp_up = try loadQuantChecked(store, "{s}.mlp.switch_mlp.up_proj", .{prefix}, @as(u64, NUM_EXPERTS) * shared_w.MOE_INTER, DIM, 4, 64);
    lw.exp_down = try loadQuantChecked(store, "{s}.mlp.switch_mlp.down_proj", .{prefix}, @as(u64, NUM_EXPERTS) * DIM, shared_w.MOE_INTER, 4, 64);

    lw.sh_gate = try loadQuantChecked(store, "{s}.mlp.shared_expert.gate_proj", .{prefix}, SHARED_INTER, DIM, 8, 128);
    lw.sh_up = try loadQuantChecked(store, "{s}.mlp.shared_expert.up_proj", .{prefix}, SHARED_INTER, DIM, 8, 128);
    lw.sh_down = try loadQuantChecked(store, "{s}.mlp.shared_expert.down_proj", .{prefix}, DIM, SHARED_INTER, 8, 0);
    lw.sh_expert_gate = try loadQuantChecked(store, "{s}.mlp.shared_expert_gate", .{prefix}, 1, DIM, 8, 0);
    return lw;
}
