//! Bare-metal NVIDIA GPU weight store over `hal.Device`.
//!
//! Streams sharded `.safetensors` checkpoints directly into `vram_local` slabs
//! via a reusable `64 MiB` `host_upload_wc` staging buffer and hardware Copy Engine,
//! with graceful spillover to UVM-mapped pinned system RAM (`host_coherent`) when
//! VRAM budget is exceeded. Zero Vulkan, zero CUDA runtime, zero libc.

const std = @import("std");
const hal = @import("../../hal/nv/device.zig");
const safetensors = @import("../../safetensors.zig");
const tako_cache = @import("../../pack/tako_cache.zig");
const tensor_io = @import("../../tensor_io.zig");

const bf16ToF32 = tensor_io.bf16ToF32;
const f32ToBf16 = tensor_io.f32ToBf16;
const quantizeBf16ToFp8Block32Parallel = tensor_io.quantizeBf16ToFp8Block32Parallel;
const readAllFileLinux = tensor_io.readAllFileLinux;

pub const FoldPredicate = *const fn (name: []const u8) bool;
pub const HostOnlyPredicate = *const fn (name: []const u8) bool;

pub const TensorGpu = struct {
    addr: u64,
    bytes: u64,
    dtype: []const u8,
    shape: [4]u64,
    ndim: u8,
    slab_idx: u16 = 0,
    is_vram: bool = false,
    folded_one: bool = false,
    slab_off: u64 = 0,
    scale_addr: u64 = 0, // Non-zero when quantized on-load to block-32 FP8 E4M3FN + UE8M0
};

pub const WeightStore = struct {
    allocator: std.mem.Allocator,
    dev: *hal.Device,

    vram_slabs: std.ArrayListUnmanaged(hal.buffer.Buffer) = .empty,
    vram_pack_slab: ?usize = null,
    vram_cur_offset: u64 = 0,
    vram_slab_size: u64 = 128 * 1024 * 1024,
    vram_budget_bytes: u64 = 0,
    vram_alloc_bytes: u64 = 0,
    vram_bytes: u64 = 0,

    host_slabs: std.ArrayListUnmanaged(hal.buffer.Buffer) = .empty,
    host_pack_slab: ?usize = null,
    host_cur_offset: u64 = 0,
    host_slab_size: u64 = 128 * 1024 * 1024,
    host_bytes: u64 = 0,

    total_bytes: u64 = 0,
    map: std.StringHashMap(TensorGpu),
    owned_keys: std.ArrayListUnmanaged([]u8) = .empty,

    const STAGING_BYTES: u64 = 64 * 1024 * 1024;
    const COPY_TIMEOUT_NS: u64 = 15_000_000_000;

    pub fn initWithBudget(allocator: std.mem.Allocator, dev: *hal.Device, vram_budget_bytes: ?u64, vram_reserve_bytes: u64) !WeightStore {
        const free_vram = try dev.queryFreeVram();
        const max_avail: u64 = if (free_vram > vram_reserve_bytes) free_vram - vram_reserve_bytes else 0;
        const budget: u64 = if (vram_budget_bytes) |cap| @min(cap, max_avail) else max_avail;
        return .{
            .allocator = allocator,
            .dev = dev,
            .vram_budget_bytes = budget,
            .map = std.StringHashMap(TensorGpu).init(allocator),
        };
    }

    pub fn deinitChecked(self: *WeightStore) !void {
        var had_err = false;
        for (self.vram_slabs.items) |*s| {
            self.dev.freeBufferChecked(s) catch {
                had_err = true;
            };
        }
        self.vram_slabs.clearAndFree(self.allocator);
        for (self.host_slabs.items) |*s| {
            self.dev.freeBufferChecked(s) catch {
                had_err = true;
            };
        }
        self.host_slabs.clearAndFree(self.allocator);
        for (self.owned_keys.items) |k| self.allocator.free(k);
        self.owned_keys.clearAndFree(self.allocator);
        self.map.deinit();
        self.map = std.StringHashMap(TensorGpu).init(self.allocator);
        if (had_err) return error.WeightStoreTeardownFailed;
    }

    pub fn deinit(self: *WeightStore) void {
        self.deinitChecked() catch {};
    }

    pub fn require(self: *const WeightStore, name: []const u8) !TensorGpu {
        return self.map.get(name) orelse {
            std.debug.print("Missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
    }

    pub fn requireFmt(self: *const WeightStore, comptime fmt: []const u8, args: anytype) !TensorGpu {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        return self.require(name);
    }

    pub fn hostPtr(self: *const WeightStore, t: TensorGpu) ![]const u8 {
        if (t.is_vram) return error.TensorNotHostVisible;
        const slab = self.host_slabs.items[t.slab_idx];
        const base = slab.hostSlice() orelse return error.TensorNotHostVisible;
        const off: usize = @intCast(t.slab_off);
        const len: usize = @intCast(t.bytes);
        return base[off .. off + len];
    }

    fn uploadChunks(
        self: *WeightStore,
        staging: *hal.buffer.Buffer,
        dst: *hal.buffer.Buffer,
        dst_off: u64,
        src: []const u8,
        fold_one: bool,
    ) !void {
        const stg_slice = staging.hostSlice().?;
        var pos: usize = 0;
        while (pos < src.len) {
            const take = @min(src.len - pos, stg_slice.len);
            if (fold_one) {
                if ((take & 1) != 0) return error.InvalidBf16Length;
                const dst_u16: [*]u16 = @ptrCast(@alignCast(stg_slice.ptr));
                var i: usize = 0;
                while (i < take) : (i += 2) {
                    const raw = std.mem.readInt(u16, src[pos + i ..][0..2], .little);
                    dst_u16[i >> 1] = f32ToBf16(bf16ToF32(raw) + 1.0);
                }
            } else {
                @memcpy(stg_slice[0..take], src[pos .. pos + take]);
            }
            hal.nv_memory.cpuStoreFence();
            try self.dev.copySync(dst, dst_off + pos, staging, 0, take, COPY_TIMEOUT_NS);
            pos += take;
        }
    }

    fn allocVramAndUpload(
        self: *WeightStore,
        staging: *hal.buffer.Buffer,
        src: []const u8,
        fold_one: bool,
    ) !?struct { addr: u64, slab_idx: u16, slab_off: u64 } {
        const aligned = (src.len + 255) & ~@as(u64, 255);
        if (aligned >= 64 * 1024 * 1024) {
            if (self.vram_alloc_bytes + aligned > self.vram_budget_bytes) return null;
            try self.vram_slabs.ensureUnusedCapacity(self.allocator, 1);
            var slab = self.dev.allocBuffer(aligned, .vram_local, .bulk, false) catch {
                self.vram_budget_bytes = self.vram_alloc_bytes;
                return null;
            };
            errdefer self.dev.freeBuffer(&slab);
            try self.uploadChunks(staging, &slab, 0, src, fold_one);
            self.vram_slabs.appendAssumeCapacity(slab);
            const sidx = self.vram_slabs.items.len - 1;
            self.vram_alloc_bytes += slab.size;
            self.vram_bytes += aligned;
            self.total_bytes += aligned;
            return .{ .addr = slab.gpu_va, .slab_idx = @intCast(sidx), .slab_off = 0 };
        }

        const need_new = if (self.vram_pack_slab) |idx|
            self.vram_cur_offset + aligned > self.vram_slabs.items[idx].requested_size
        else
            true;
        if (need_new) {
            if (self.vram_alloc_bytes + aligned > self.vram_budget_bytes) return null;
            try self.vram_slabs.ensureUnusedCapacity(self.allocator, 1);
            const remaining = self.vram_budget_bytes - self.vram_alloc_bytes;
            const sz = @max(@min(self.vram_slab_size, remaining), aligned);
            var slab = self.dev.allocBuffer(sz, .vram_local, .bulk, false) catch {
                self.vram_budget_bytes = self.vram_alloc_bytes;
                return null;
            };
            self.vram_slabs.appendAssumeCapacity(slab);
            self.vram_pack_slab = self.vram_slabs.items.len - 1;
            self.vram_cur_offset = 0;
            self.vram_alloc_bytes += slab.size;
            _ = &slab;
        }
        const sidx = self.vram_pack_slab.?;
        const off = self.vram_cur_offset;
        try self.uploadChunks(staging, &self.vram_slabs.items[sidx], off, src, fold_one);
        self.vram_cur_offset += aligned;
        self.vram_bytes += aligned;
        self.total_bytes += aligned;
        return .{ .addr = self.vram_slabs.items[sidx].gpu_va + off, .slab_idx = @intCast(sidx), .slab_off = off };
    }

    fn allocHostAndCopy(
        self: *WeightStore,
        src: []const u8,
        fold_one: bool,
    ) !struct { addr: u64, slab_idx: u16, slab_off: u64 } {
        const aligned = (src.len + 255) & ~@as(u64, 255);
        var sidx: usize = 0;
        var off: u64 = 0;
        if (aligned >= 64 * 1024 * 1024) {
            try self.host_slabs.ensureUnusedCapacity(self.allocator, 1);
            var slab = try self.dev.allocBuffer(aligned, .host_coherent, .bulk, true);
            self.host_slabs.appendAssumeCapacity(slab);
            sidx = self.host_slabs.items.len - 1;
            off = 0;
            _ = &slab;
        } else {
            const need_new = if (self.host_pack_slab) |idx|
                self.host_cur_offset + aligned > self.host_slabs.items[idx].requested_size
            else
                true;
            if (need_new) {
                try self.host_slabs.ensureUnusedCapacity(self.allocator, 1);
                const sz = @max(self.host_slab_size, aligned);
                var slab = try self.dev.allocBuffer(sz, .host_coherent, .bulk, true);
                self.host_slabs.appendAssumeCapacity(slab);
                self.host_pack_slab = self.host_slabs.items.len - 1;
                self.host_cur_offset = 0;
                _ = &slab;
            }
            sidx = self.host_pack_slab.?;
            off = self.host_cur_offset;
            self.host_cur_offset += aligned;
        }

        const slab = &self.host_slabs.items[sidx];
        const dst_slice = slab.hostSlice().?[@intCast(off)..@intCast(off + src.len)];
        if (fold_one) {
            if ((src.len & 1) != 0) return error.InvalidBf16Length;
            const dst_u16: [*]u16 = @ptrCast(@alignCast(dst_slice.ptr));
            var i: usize = 0;
            while (i < src.len) : (i += 2) {
                const raw = std.mem.readInt(u16, src[i..][0..2], .little);
                dst_u16[i >> 1] = f32ToBf16(bf16ToF32(raw) + 1.0);
            }
        } else {
            @memcpy(dst_slice, src);
        }
        hal.nv_memory.cpuStoreFence();
        self.host_bytes += aligned;
        self.total_bytes += aligned;
        return .{ .addr = slab.gpu_va + off, .slab_idx = @intCast(sidx), .slab_off = off };
    }

    /// Loads all shards listed in `<model_dir>/model.safetensors.index.json` with 3-pass VRAM priority:
    ///   Pass 0: hot non-MoE trunk (LM head, attention, GDN, HC, shared experts, norms)
    ///   Pass 1: MTP routed MoE
    ///   Pass 2: trunk routed MoE + embed_tokens (spills gracefully to UVM pinned RAM if VRAM fills)
    pub fn loadShardedDir(
        self: *WeightStore,
        model_dir: []const u8,
        skip_prefixes: []const []const u8,
        skip_substrs: []const []const u8,
        fold_one_pred: ?FoldPredicate,
        host_only_pred: ?HostOnlyPredicate,
    ) !usize {
        return self.loadShardedDirEx(model_dir, skip_prefixes, skip_substrs, fold_one_pred, host_only_pred, null);
    }

    pub fn loadShardedDirEx(
        self: *WeightStore,
        model_dir: []const u8,
        skip_prefixes: []const []const u8,
        skip_substrs: []const []const u8,
        fold_one_pred: ?FoldPredicate,
        host_only_pred: ?HostOnlyPredicate,
        fp8_quant_pred: ?HostOnlyPredicate,
    ) !usize {
        const idx_path_model = try std.fmt.allocPrint(self.allocator, "{s}/model.safetensors.index.json", .{model_dir});
        defer self.allocator.free(idx_path_model);

        const idx_bytes = readAllFileLinux(self.allocator, idx_path_model) catch blk: {
            const idx_path_cons = try std.fmt.allocPrint(self.allocator, "{s}/consolidated.safetensors.index.json", .{model_dir});
            defer self.allocator.free(idx_path_cons);
            break :blk try readAllFileLinux(self.allocator, idx_path_cons);
        };
        defer self.allocator.free(idx_bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, idx_bytes, .{});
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
        var seen = std.StringHashMap(void).init(self.allocator);
        defer seen.deinit();

        var shard_names: std.ArrayListUnmanaged([]const u8) = .empty;
        defer shard_names.deinit(self.allocator);

        var it = wmap.iterator();
        while (it.next()) |e| {
            const sname = switch (e.value_ptr.*) {
                .string => |s| s,
                else => return error.InvalidModelIndex,
            };
            if (sname.len == 0 or std.mem.indexOfScalar(u8, sname, '/') != null or std.mem.indexOf(u8, sname, "..") != null) {
                return error.InvalidModelIndex;
            }
            if (!seen.contains(sname)) {
                try seen.put(sname, {});
                try shard_names.append(self.allocator, sname);
            }
        }
        std.mem.sort([]const u8, shard_names.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);

        var staging = try self.dev.allocBuffer(STAGING_BYTES, .host_upload_wc, .bulk, true);
        defer self.dev.freeBuffer(&staging);

        var total: usize = 0;
        const num_passes: usize = if (self.vram_budget_bytes > 0) 3 else 1;
        for (0..num_passes) |pass| {
            for (shard_names.items) |sname| {
                const full = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ model_dir, sname });
                defer self.allocator.free(full);

                var sf = try safetensors.SafetensorsFile.open(self.allocator, full);
                defer sf.deinit();

                for (sf.tensors) |t| {
                    var skip = false;
                    for (skip_prefixes) |pref| {
                        if (std.mem.startsWith(u8, t.name, pref)) {
                            skip = true;
                            break;
                        }
                    }
                    if (skip) continue;
                    for (skip_substrs) |sub| {
                        if (std.mem.indexOf(u8, t.name, sub) != null) {
                            skip = true;
                            break;
                        }
                    }
                    if (skip) continue;

                    const is_switch_moe = std.mem.indexOf(u8, t.name, ".switch_mlp.") != null;
                    const is_embed = std.mem.indexOf(u8, t.name, "embed_tokens") != null;
                    const is_mtp_moe = is_switch_moe and (std.mem.startsWith(u8, t.name, "mtp.") or std.mem.indexOf(u8, t.name, ".mtp.") != null);

                    if (num_passes == 3) {
                        const target_pass: usize = if (!is_switch_moe and !is_embed) 0 else if (is_mtp_moe) 1 else 2;
                        if (pass != target_pass) continue;
                    }

                    const src = sf.tensorBytes(t);
                    const fold_one = if (fold_one_pred) |pred| pred(t.name) else false;
                    const host_only = if (host_only_pred) |pred| pred(t.name) else false;
                    const do_fp8 = !fold_one and !host_only and
                        (if (fp8_quant_pred) |pred| pred(t.name) else false) and
                        std.mem.eql(u8, t.dtype, "BF16") and t.shape.len == 2 and (t.shape[1] % 32) == 0;

                    var gpu_addr: u64 = 0;
                    var scale_addr: u64 = 0;
                    var t_slab_idx: u16 = 0;
                    var t_slab_off: u64 = 0;
                    var t_is_vram: bool = false;
                    var stored_bytes: u64 = src.len;

                    if (do_fp8) {
                        const n_elems: usize = src.len >> 1;
                        const n_blocks: usize = n_elems >> 5;
                        const s_off: usize = std.mem.alignForward(usize, n_elems, 256);
                        const packed_len: usize = s_off + n_blocks;
                        const tmp = try self.allocator.alloc(u8, packed_len);
                        defer self.allocator.free(tmp);
                        @memset(tmp[n_elems..s_off], 0);
                        try quantizeBf16ToFp8Block32Parallel(src, tmp[0..n_elems], tmp[s_off .. s_off + n_blocks]);
                        if (self.vram_budget_bytes > 0) {
                            if (try self.allocVramAndUpload(&staging, tmp, false)) |vs| {
                                gpu_addr = vs.addr;
                                scale_addr = vs.addr + s_off;
                                t_slab_idx = vs.slab_idx;
                                t_slab_off = vs.slab_off;
                                t_is_vram = true;
                            }
                        }
                        if (gpu_addr == 0) {
                            const hs = try self.allocHostAndCopy(tmp, false);
                            gpu_addr = hs.addr;
                            scale_addr = hs.addr + s_off;
                            t_slab_idx = hs.slab_idx;
                            t_slab_off = hs.slab_off;
                        }
                        stored_bytes = packed_len;
                    } else {
                        if (self.vram_budget_bytes > 0 and !host_only) {
                            if (try self.allocVramAndUpload(&staging, src, fold_one)) |vs| {
                                gpu_addr = vs.addr;
                                t_slab_idx = vs.slab_idx;
                                t_slab_off = vs.slab_off;
                                t_is_vram = true;
                            }
                        }
                        if (gpu_addr == 0) {
                            const hs = try self.allocHostAndCopy(src, fold_one);
                            gpu_addr = hs.addr;
                            t_slab_idx = hs.slab_idx;
                            t_slab_off = hs.slab_off;
                        }
                    }
                    sf.releaseTensorPages(t);

                    try self.owned_keys.ensureUnusedCapacity(self.allocator, 2);
                    const key_copy = try self.allocator.dupe(u8, t.name);
                    self.owned_keys.appendAssumeCapacity(key_copy);
                    const dt_copy = try self.allocator.dupe(u8, if (do_fp8) "F8_E4M3" else t.dtype);
                    self.owned_keys.appendAssumeCapacity(dt_copy);

                    var shape: [4]u64 = .{ 0, 0, 0, 0 };
                    const nd: usize = @min(t.shape.len, 4);
                    for (0..nd) |i| shape[i] = t.shape[i];

                    try self.map.put(key_copy, .{
                        .addr = gpu_addr,
                        .bytes = stored_bytes,
                        .dtype = dt_copy,
                        .shape = shape,
                        .ndim = @intCast(nd),
                        .slab_idx = t_slab_idx,
                        .is_vram = t_is_vram,
                        .folded_one = fold_one,
                        .slab_off = t_slab_off,
                        .scale_addr = scale_addr,
                    });
                    total += 1;
                }
            }
        }

        // Wait for staging copies to be completely retired before freeing staging buffer.
        try self.dev.drainAll(COPY_TIMEOUT_NS);
        return total;
    }

    /// Load dense tensors directly from a verified `.tako` v1 binary cache.
    /// Preserves `t.folded_one` verbatim so pre-folded norms are NEVER double-folded!
    pub fn loadDenseFromTakoCache(
        self: *WeightStore,
        cache: *const tako_cache.TakoCache,
        skip_prefixes: []const []const u8,
        skip_substrs: []const []const u8,
        fold_one_pred: ?FoldPredicate,
        host_only_pred: ?HostOnlyPredicate,
    ) !usize {
        var staging = try self.dev.allocBuffer(STAGING_BYTES, .host_upload_wc, .bulk, true);
        defer self.dev.freeBuffer(&staging);

        var total: usize = 0;
        for (cache.tensors) |t| {
            var skip = false;
            for (skip_prefixes) |pref| {
                if (std.mem.startsWith(u8, t.name, pref)) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;
            for (skip_substrs) |sub| {
                if (std.mem.indexOf(u8, t.name, sub) != null) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;

            const src = cache.tensorBytes(t);
            if (cache.hasPayloadCrcs()) {
                if (tako_cache.FastCrc32.hash(src) != t.data_crc32) return error.CorruptTensorPayload;
            }
            const want_fold = if (fold_one_pred) |pred| pred(t.name) else false;
            const need_fold = want_fold and !t.folded_one;
            const host_only = t.host_only or (if (host_only_pred) |pred| pred(t.name) else false);

            var gpu_addr: u64 = 0;
            var t_slab_idx: u16 = 0;
            var t_slab_off: u64 = 0;
            var t_is_vram: bool = false;

            if (self.vram_budget_bytes > 0 and !host_only) {
                if (try self.allocVramAndUpload(&staging, src, need_fold)) |vs| {
                    gpu_addr = vs.addr;
                    t_slab_idx = vs.slab_idx;
                    t_slab_off = vs.slab_off;
                    t_is_vram = true;
                }
            }
            if (gpu_addr == 0) {
                const hs = try self.allocHostAndCopy(src, need_fold);
                gpu_addr = hs.addr;
                t_slab_idx = hs.slab_idx;
                t_slab_off = hs.slab_off;
            }

            try self.owned_keys.ensureUnusedCapacity(self.allocator, 2);
            const key_copy = try self.allocator.dupe(u8, t.name);
            self.owned_keys.appendAssumeCapacity(key_copy);
            const dt_copy = try self.allocator.dupe(u8, t.dtype);
            self.owned_keys.appendAssumeCapacity(dt_copy);

            try self.map.put(key_copy, .{
                .addr = gpu_addr,
                .bytes = src.len,
                .dtype = dt_copy,
                .shape = t.shape,
                .ndim = t.ndim,
                .slab_idx = t_slab_idx,
                .is_vram = t_is_vram,
                .folded_one = t.folded_one or need_fold,
                .slab_off = t_slab_off,
            });
            total += 1;
        }
        try self.dev.drainAll(COPY_TIMEOUT_NS);
        return total;
    }

    /// De-interleave `.tako` contiguous expert blocks directly into classic per-tensor VRAM
    /// buffers (`gate_proj.{weight,scales,biases}`, `up_proj.*`, `down_proj.*`) so full-VRAM
    /// cards using `--cache` keep zero host-slab waste AND full grouped Tensor-Core prefill!
    pub fn loadClassicExpertsFromTakoCache(
        self: *WeightStore,
        cache: *const tako_cache.TakoCache,
        include_mtp: bool,
    ) !usize {
        var staging = try self.dev.allocBuffer(STAGING_BYTES, .host_upload_wc, .bulk, true);
        defer self.dev.freeBuffer(&staging);

        const NUM_E: usize = tako_cache.NUM_EXPERTS;
        const max_comp_bytes: usize = NUM_E * @as(usize, @intCast(tako_cache.EXP_W_BYTES));
        const scratch = try self.allocator.alloc(u8, max_comp_bytes);
        defer self.allocator.free(scratch);

        const CompDesc = struct {
            suffix: []const u8,
            dtype: []const u8,
            off: u64,
            exp_bytes: u64,
            shape: [4]u64,
        };
        const comps = [_]CompDesc{
            .{ .suffix = "gate_proj.weight", .dtype = "U32", .off = tako_cache.EXP_OFF_GW, .exp_bytes = tako_cache.EXP_W_BYTES, .shape = .{ NUM_E, 512, 256, 0 } },
            .{ .suffix = "gate_proj.scales", .dtype = "BF16", .off = tako_cache.EXP_OFF_GS, .exp_bytes = tako_cache.EXP_SB_BYTES, .shape = .{ NUM_E, 512, 32, 0 } },
            .{ .suffix = "gate_proj.biases", .dtype = "BF16", .off = tako_cache.EXP_OFF_GB, .exp_bytes = tako_cache.EXP_SB_BYTES, .shape = .{ NUM_E, 512, 32, 0 } },
            .{ .suffix = "up_proj.weight", .dtype = "U32", .off = tako_cache.EXP_OFF_UW, .exp_bytes = tako_cache.EXP_W_BYTES, .shape = .{ NUM_E, 512, 256, 0 } },
            .{ .suffix = "up_proj.scales", .dtype = "BF16", .off = tako_cache.EXP_OFF_US, .exp_bytes = tako_cache.EXP_SB_BYTES, .shape = .{ NUM_E, 512, 32, 0 } },
            .{ .suffix = "up_proj.biases", .dtype = "BF16", .off = tako_cache.EXP_OFF_UB, .exp_bytes = tako_cache.EXP_SB_BYTES, .shape = .{ NUM_E, 512, 32, 0 } },
            .{ .suffix = "down_proj.weight", .dtype = "U32", .off = tako_cache.EXP_OFF_DW, .exp_bytes = tako_cache.EXP_W_BYTES, .shape = .{ NUM_E, 2048, 64, 0 } },
            .{ .suffix = "down_proj.scales", .dtype = "BF16", .off = tako_cache.EXP_OFF_DS, .exp_bytes = tako_cache.EXP_SB_BYTES, .shape = .{ NUM_E, 2048, 8, 0 } },
            .{ .suffix = "down_proj.biases", .dtype = "BF16", .off = tako_cache.EXP_OFF_DB, .exp_bytes = tako_cache.EXP_SB_BYTES, .shape = .{ NUM_E, 2048, 8, 0 } },
        };

        const n_layers: usize = if (include_mtp) tako_cache.NUM_DECODER_LAYERS + 1 else tako_cache.NUM_DECODER_LAYERS;
        const check_crc = cache.hasPayloadCrcs();
        var name_buf: [160]u8 = undefined;
        var total: usize = 0;

        for (0..n_layers) |l| {
            const is_mtp = (l == tako_cache.NUM_DECODER_LAYERS);
            const lid: u32 = if (is_mtp) tako_cache.MTP_LAYER_ID else @intCast(l);
            const el = cache.findExpertLayer(lid) orelse return error.MissingCachedExpertLayer;

            if (check_crc) {
                const s: usize = @intCast(el.data_offset);
                const len: usize = @intCast(@as(u64, el.num_experts) * el.expert_stride_bytes);
                if (tako_cache.FastCrc32.hash(cache.mapped[s .. s + len]) != el.layer_crc32) {
                    return error.CorruptExpertPayload;
                }
            }

            for (comps) |cd| {
                const comp_eb: usize = @intCast(cd.exp_bytes);
                const comp_off: usize = @intCast(cd.off);
                const total_sz: usize = NUM_E * comp_eb;
                for (0..NUM_E) |e| {
                    const eb = try cache.expertBytes(el, @intCast(e));
                    @memcpy(scratch[e * comp_eb .. (e + 1) * comp_eb], eb[comp_off .. comp_off + comp_eb]);
                }

                const src = scratch[0..total_sz];
                var gpu_addr: u64 = 0;
                var t_slab_idx: u16 = 0;
                var t_slab_off: u64 = 0;
                var t_is_vram: bool = false;
                if (self.vram_budget_bytes > 0) {
                    if (try self.allocVramAndUpload(&staging, src, false)) |vs| {
                        gpu_addr = vs.addr;
                        t_slab_idx = vs.slab_idx;
                        t_slab_off = vs.slab_off;
                        t_is_vram = true;
                    }
                }
                if (gpu_addr == 0) {
                    const hs = try self.allocHostAndCopy(src, false);
                    gpu_addr = hs.addr;
                    t_slab_idx = hs.slab_idx;
                    t_slab_off = hs.slab_off;
                }

                const tname = if (is_mtp)
                    try std.fmt.bufPrint(&name_buf, "mtp.layers.0.mlp.switch_mlp.{s}", .{cd.suffix})
                else
                    try std.fmt.bufPrint(&name_buf, "language_model.model.layers.{d}.mlp.switch_mlp.{s}", .{ l, cd.suffix });

                try self.owned_keys.ensureUnusedCapacity(self.allocator, 2);
                const key_copy = try self.allocator.dupe(u8, tname);
                self.owned_keys.appendAssumeCapacity(key_copy);
                const dt_copy = try self.allocator.dupe(u8, cd.dtype);
                self.owned_keys.appendAssumeCapacity(dt_copy);

                try self.map.put(key_copy, .{
                    .addr = gpu_addr,
                    .bytes = total_sz,
                    .dtype = dt_copy,
                    .shape = cd.shape,
                    .ndim = 3,
                    .slab_idx = t_slab_idx,
                    .is_vram = t_is_vram,
                    .folded_one = false,
                    .slab_off = t_slab_off,
                });
                total += 1;
            }
        }
        try self.dev.drainAll(COPY_TIMEOUT_NS);
        return total;
    }
};
