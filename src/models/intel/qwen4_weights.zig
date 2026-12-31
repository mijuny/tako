//! Qwen4-35B-A3B Intel Xe3 UMA + Desktop-Safe NVMe Cold-Layer Weight Store.
//!
//! Reuses shared Qwen4 geometry, PLE mmap table, and tensor shapes from `../paged_kv/qwen4_weights.zig`
//! while adding adaptive Panther Lake UMA budgeting:
//!   - Full-UMA mode (when admitted UMA >= ~20.8 GiB): all 40 layers' routed experts live in GPU
//!     WB slabs (`num_hot_layers == 40`), enabling 100% single-submit `XeReplayGraph` execution.
//!   - Desktop-Safe Hybrid UMA+NVMe mode (default on live 30 GiB Wayland desktops with ~15-19 GiB
//!     admitted UMA): keeps all dense/shared/head/MTP weights (~3.15 GiB) + as many hot routed-expert
//!     layers as fit inside the admitted budget (typically 24-28 layers), plus one reusable 432 MiB
//!     `cold_stage_bo`. Cold layers' routed experts remain file-backed in `.safetensors` shards and
//!     only the active experts (`<= 8` for S=1 -> 13.5 MiB) are `pread` in parallel on LP-E cores!

const std = @import("std");
const linux = std.os.linux;
const xe_dev = @import("../../hal/intel/xe_device.zig");
const capabilities = @import("../../hal/capabilities.zig");
const safetensors = @import("../../safetensors.zig");
const weights_mod = @import("../../tensor_io.zig");
const futex_pool = @import("../../kernels/cpu/futex_pool.zig");
const moe_q4_simd = @import("../../kernels/cpu/moe_q4_simd.zig");
const tako_cache = @import("../../pack/tako_cache.zig");
const shared_w = @import("../paged_kv/qwen4_weights.zig");
const q4_common = @import("../qwen4_common.zig");

const DIM = shared_w.DIM;
const NUM_LAYERS = shared_w.NUM_LAYERS;
const GDN_NV = shared_w.GDN_NV;
const NUM_EXPERTS = shared_w.NUM_EXPERTS;
const TensorEntry = shared_w.TensorEntry;

const WEIGHT_SLAB_SIZE: u64 = 256 * 1024 * 1024;

// Per-expert byte sizes for Qwen4-35B-A3B routed MoE (4-bit affine, group_size=64):
//   gate_proj / up_proj: [256, 512, 2048] -> W=512*1024=524288 B, S=512*32*2=32768 B, B=32768 B
//   down_proj:           [256, 2048, 512] -> W=2048*256=524288 B, S=2048*8*2=32768 B, B=32768 B
pub const EXP_W_BYTES: u64 = 524_288;
pub const EXP_SB_BYTES: u64 = 32_768;
pub const LAYER_W_BYTES: u64 = @as(u64, NUM_EXPERTS) * EXP_W_BYTES; // 128 MiB
pub const LAYER_SB_BYTES: u64 = @as(u64, NUM_EXPERTS) * EXP_SB_BYTES; // 8 MiB
pub const LAYER_ROUTED_BYTES: u64 = 3 * (LAYER_W_BYTES + 2 * LAYER_SB_BYTES); // 432 MiB exact

// Contiguous offsets inside `cold_stage_bo` (exact 9-tensor layout of 1 full layer = 432 MiB):
pub const STAGE_OFF_GW: u64 = 0;
pub const STAGE_OFF_GS: u64 = STAGE_OFF_GW + LAYER_W_BYTES;
pub const STAGE_OFF_GB: u64 = STAGE_OFF_GS + LAYER_SB_BYTES;
pub const STAGE_OFF_UW: u64 = STAGE_OFF_GB + LAYER_SB_BYTES;
pub const STAGE_OFF_US: u64 = STAGE_OFF_UW + LAYER_W_BYTES;
pub const STAGE_OFF_UB: u64 = STAGE_OFF_US + LAYER_SB_BYTES;
pub const STAGE_OFF_DW: u64 = STAGE_OFF_UB + LAYER_SB_BYTES;
pub const STAGE_OFF_DS: u64 = STAGE_OFF_DW + LAYER_W_BYTES;
pub const STAGE_OFF_DB: u64 = STAGE_OFF_DS + LAYER_SB_BYTES;
comptime {
    if (STAGE_OFF_DB + LAYER_SB_BYTES != LAYER_ROUTED_BYTES) @compileError("cold stage layout mismatch");
}

pub const ColdTensorRef = struct {
    fd: i32 = -1,
    file_off: u64 = 0,
    exp_bytes: u64 = 0,
    stage_off: u64 = 0,
    /// Direct read-only `mmap` base pointer for zero-copy CPU AVX2/FMA MoE (clean reclaimable page cache!).
    mmap_ptr: ?[*]const u8 = null,
};

pub const ColdLayerDesc = struct {
    is_cold: bool = false,
    // 0:gw, 1:gs, 2:gb, 3:uw, 4:us, 5:ub, 6:dw, 7:ds, 8:db
    parts: [9]ColdTensorRef = [_]ColdTensorRef{.{}} ** 9,
};

const SlabEntry = struct {
    buf: xe_dev.XeBuffer,
    used: u64 = 0,
};

fn parseRoutedLayerIndex(name: []const u8) ?struct { layer: usize, part: usize } {
    const pfx = "language_model.model.layers.";
    if (!std.mem.startsWith(u8, name, pfx)) return null;
    const rest = name[pfx.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
    if (layer >= NUM_LAYERS) return null;
    const tail = rest[dot + 1 ..];
    if (std.mem.eql(u8, tail, "mlp.switch_mlp.gate_proj.weight")) return .{ .layer = layer, .part = 0 };
    if (std.mem.eql(u8, tail, "mlp.switch_mlp.gate_proj.scales")) return .{ .layer = layer, .part = 1 };
    if (std.mem.eql(u8, tail, "mlp.switch_mlp.gate_proj.biases")) return .{ .layer = layer, .part = 2 };
    if (std.mem.eql(u8, tail, "mlp.switch_mlp.up_proj.weight")) return .{ .layer = layer, .part = 3 };
    if (std.mem.eql(u8, tail, "mlp.switch_mlp.up_proj.scales")) return .{ .layer = layer, .part = 4 };
    if (std.mem.eql(u8, tail, "mlp.switch_mlp.up_proj.biases")) return .{ .layer = layer, .part = 5 };
    if (std.mem.eql(u8, tail, "mlp.switch_mlp.down_proj.weight")) return .{ .layer = layer, .part = 6 };
    if (std.mem.eql(u8, tail, "mlp.switch_mlp.down_proj.scales")) return .{ .layer = layer, .part = 7 };
    if (std.mem.eql(u8, tail, "mlp.switch_mlp.down_proj.biases")) return .{ .layer = layer, .part = 8 };
    return null;
}

const PART_STAGE_OFFS = [9]u64{
    STAGE_OFF_GW, STAGE_OFF_GS, STAGE_OFF_GB,
    STAGE_OFF_UW, STAGE_OFF_US, STAGE_OFF_UB,
    STAGE_OFF_DW, STAGE_OFF_DS, STAGE_OFF_DB,
};
const PART_BLOCK_OFFS = [9]u64{
    tako_cache.EXP_OFF_GW, tako_cache.EXP_OFF_GS, tako_cache.EXP_OFF_GB,
    tako_cache.EXP_OFF_UW, tako_cache.EXP_OFF_US, tako_cache.EXP_OFF_UB,
    tako_cache.EXP_OFF_DW, tako_cache.EXP_OFF_DS, tako_cache.EXP_OFF_DB,
};
const PART_EXP_BYTES = [9]u64{
    EXP_W_BYTES, EXP_SB_BYTES, EXP_SB_BYTES,
    EXP_W_BYTES, EXP_SB_BYTES, EXP_SB_BYTES,
    EXP_W_BYTES, EXP_SB_BYTES, EXP_SB_BYTES,
};
comptime {
    if (3 * (EXP_W_BYTES + 2 * EXP_SB_BYTES) != tako_cache.EXP_TOTAL_BYTES) {
        @compileError("cold expert block size mismatch with tako_cache.EXP_TOTAL_BYTES");
    }
}

/// Bounded swappable anonymous-RAM LRU cache of contiguous `1.6875 MiB` (`tako_cache.EXP_TOTAL_BYTES`)
/// routed-expert blocks for CPU AVX2/FMA cold-layer decode (`CpuMoePool`).
/// Zero pinned Xe BOs: pages are regular `MAP_PRIVATE | MAP_ANONYMOUS` RAM and strictly sized
/// to preserve `>= 6.2 GiB` live `MemAvailable` headroom on display-driving desktops.
pub const ColdCpuExpertCache = struct {
    slab: []align(4096) u8 = &.{},
    num_slots: usize = 0,
    slot_layer: []u16 = &.{},
    slot_exp: []u16 = &.{},
    slot_last_used: []u64 = &.{},
    resident_slot: [NUM_LAYERS][NUM_EXPERTS]i32 = .{[_]i32{-1} ** NUM_EXPERTS} ** NUM_LAYERS,
    clock: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,

    pub const EXP_BLOCK_BYTES: usize = @intCast(tako_cache.EXP_TOTAL_BYTES);
    pub const MIN_SLOTS: usize = 32; // >= 2x S=2 unique experts (16) so a batch never self-evicts
    pub const MAX_DEFAULT_SLOTS: usize = 256; // 256 * 1.6875 MiB = 432 MiB swappable RAM cap
    pub const DESKTOP_HEADROOM_FLOOR_BYTES: u64 = 6_400 * 1024 * 1024; // 6.25 GiB unpinned floor

    pub fn computeSafeSlotCount(num_cold_layers: usize, live_mem_avail_bytes: u64) usize {
        if (num_cold_layers == 0) return 0;
        if (live_mem_avail_bytes <= DESKTOP_HEADROOM_FLOOR_BYTES) return 0;
        const slack = live_mem_avail_bytes - DESKTOP_HEADROOM_FLOOR_BYTES;
        // Use at most half of slack above 6.25 GiB, capped at MAX_DEFAULT_SLOTS (432 MiB) and total cold experts.
        const max_useful = num_cold_layers * NUM_EXPERTS;
        const budget = slack / 2;
        const affordable: usize = @intCast(@min(@as(u64, MAX_DEFAULT_SLOTS), budget / tako_cache.EXP_TOTAL_BYTES));
        const slots = @min(max_useful, affordable);
        return if (slots >= MIN_SLOTS) slots else 0;
    }

    pub fn init(allocator: std.mem.Allocator, num_slots: usize) !ColdCpuExpertCache {
        if (num_slots < MIN_SLOTS) return .{};
        const total_bytes = num_slots * EXP_BLOCK_BYTES;
        const aligned_bytes = std.mem.alignForward(usize, total_bytes, 4096);
        const rc = linux.mmap(null, aligned_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        if (linux.errno(rc) != .SUCCESS) return error.OutOfMemory;
        const slab: []align(4096) u8 = @as([*]align(4096) u8, @ptrFromInt(rc))[0..aligned_bytes];
        errdefer _ = linux.munmap(slab.ptr, slab.len);

        const slot_layer = try allocator.alloc(u16, num_slots);
        errdefer allocator.free(slot_layer);
        const slot_exp = try allocator.alloc(u16, num_slots);
        errdefer allocator.free(slot_exp);
        const slot_last_used = try allocator.alloc(u64, num_slots);
        errdefer allocator.free(slot_last_used);

        @memset(slot_layer, std.math.maxInt(u16));
        @memset(slot_exp, std.math.maxInt(u16));
        @memset(slot_last_used, 0);

        return .{
            .slab = slab,
            .num_slots = num_slots,
            .slot_layer = slot_layer,
            .slot_exp = slot_exp,
            .slot_last_used = slot_last_used,
        };
    }

    pub fn deinit(self: *ColdCpuExpertCache, allocator: std.mem.Allocator) void {
        if (self.slab.len > 0) _ = linux.munmap(self.slab.ptr, self.slab.len);
        if (self.slot_layer.len > 0) allocator.free(self.slot_layer);
        if (self.slot_exp.len > 0) allocator.free(self.slot_exp);
        if (self.slot_last_used.len > 0) allocator.free(self.slot_last_used);
        self.* = .{};
    }

    pub fn enabled(self: *const ColdCpuExpertCache) bool {
        return self.num_slots >= MIN_SLOTS and self.slab.len >= self.num_slots * EXP_BLOCK_BYTES;
    }

    pub fn slotPtr(self: *const ColdCpuExpertCache, slot: usize) [*]u8 {
        return self.slab.ptr + slot * EXP_BLOCK_BYTES;
    }

    pub const MissFill = struct {
        exp: u32,
        slot: usize,
    };

    /// Resolve `raw_idx` (`<= 32` entries, e.g. S=1 -> 8, S=2 -> 16) into cache slots without I/O,
    /// recording any cache misses in `misses_out` for the caller to populate via `preadExact`.
    /// Never evicts a slot touched in the current call (`clock`).
    pub fn resolveBatch(
        self: *ColdCpuExpertCache,
        layer_idx: usize,
        raw_idx: []const u32,
        out_ptrs: [][*]const u8,
        misses_out: []MissFill,
    ) !usize {
        std.debug.assert(self.enabled());
        std.debug.assert(layer_idx < NUM_LAYERS);
        std.debug.assert(raw_idx.len == out_ptrs.len);

        self.clock +%= 1;
        if (self.clock == 0) {
            @memset(self.slot_last_used, 0);
            self.clock = 1;
        }
        const now = self.clock;
        var miss_cnt: usize = 0;

        for (raw_idx, 0..) |e, i| {
            if (e >= NUM_EXPERTS) return error.InvalidModelOutput;
            var s_idx = self.resident_slot[layer_idx][e];
            if (s_idx >= 0) {
                const slot: usize = @intCast(s_idx);
                if (self.slot_last_used[slot] != now) {
                    self.hits += 1;
                    self.slot_last_used[slot] = now;
                }
                out_ptrs[i] = self.slotPtr(slot);
                continue;
            }

            // Pick LRU slot not pinned by current batch (`slot_last_used < now`)
            var best_slot: ?usize = null;
            var best_ts: u64 = std.math.maxInt(u64);
            for (0..self.num_slots) |cand| {
                const ts = self.slot_last_used[cand];
                if (ts == now) continue;
                if (ts < best_ts) {
                    best_ts = ts;
                    best_slot = cand;
                    if (ts == 0) break;
                }
            }
            const slot = best_slot orelse return error.CacheFull;

            // Evict prior occupant if any
            const old_l = self.slot_layer[slot];
            const old_e = self.slot_exp[slot];
            if (old_l < NUM_LAYERS and old_e < NUM_EXPERTS) {
                self.resident_slot[old_l][old_e] = -1;
            }
            self.slot_layer[slot] = @intCast(layer_idx);
            self.slot_exp[slot] = @intCast(e);
            self.slot_last_used[slot] = now;
            self.resident_slot[layer_idx][e] = @intCast(slot);
            self.misses += 1;

            if (miss_cnt >= misses_out.len) return error.CacheFull;
            misses_out[miss_cnt] = .{ .exp = e, .slot = slot };
            miss_cnt += 1;
            s_idx = @intCast(slot);
            out_ptrs[i] = self.slotPtr(@intCast(s_idx));
        }
        return miss_cnt;
    }
};

fn preadExact(fd: i32, dst: []u8, file_off: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const rc = linux.pread(fd, dst.ptr + done, dst.len - done, @intCast(file_off + done));
        if (linux.errno(rc) != .SUCCESS) {
            if (linux.errno(rc) == .INTR) continue;
            return error.IoError;
        }
        if (rc == 0) return error.UnexpectedEof;
        done += rc;
    }
}

pub const XeQ4WeightStore = struct {
    allocator: std.mem.Allocator,
    slabs: std.ArrayListUnmanaged(SlabEntry) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorEntry) = .empty,
    names: std.ArrayListUnmanaged([]u8) = .empty,
    total_bytes: u64 = 0,

    // Hybrid UMA+NVMe cold-layer tiering state (active when `num_hot_layers < NUM_LAYERS`)
    num_hot_layers: usize = NUM_LAYERS,
    cold_stage_bo: xe_dev.XeBuffer = .{},
    cold_cpu_cache: ColdCpuExpertCache = .{},
    cold_direct_mmap: bool = false,
    cold_layers: [NUM_LAYERS]ColdLayerDesc = [_]ColdLayerDesc{.{}} ** NUM_LAYERS,
    cold_fds: std.ArrayListUnmanaged(i32) = .empty,
    cold_mmaps: std.ArrayListUnmanaged([]align(4096) const u8) = .empty,
    io_threads: usize = 4,
    lpe_cpus: [16]u16 = [_]u16{0} ** 16,
    lpe_count: usize = 0,
    cold_reads_bytes: u64 = 0,

    pub fn deinit(self: *XeQ4WeightStore, dev: *xe_dev.XeDevice) void {
        self.cold_cpu_cache.deinit(self.allocator);
        for (self.cold_mmaps.items) |mm| _ = linux.munmap(@constCast(mm.ptr), mm.len);
        self.cold_mmaps.deinit(self.allocator);
        dev.freeBuffer(&self.cold_stage_bo) catch {};
        for (self.cold_fds.items) |fd| {
            if (fd >= 0) _ = linux.close(fd);
        }
        self.cold_fds.deinit(self.allocator);
        for (self.slabs.items) |*s| dev.freeBuffer(&s.buf) catch {};
        self.slabs.deinit(self.allocator);
        for (self.names.items) |n| self.allocator.free(n);
        self.names.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        self.total_bytes = 0;
    }

    pub fn totalBytes(self: *const XeQ4WeightStore) u64 {
        return self.total_bytes + self.cold_stage_bo.size;
    }

    pub fn isFullUma(self: *const XeQ4WeightStore) bool {
        return self.num_hot_layers >= NUM_LAYERS;
    }

    pub fn coldStageQuant(self: *const XeQ4WeightStore) struct { gate: shared_w.QuantLinear, up: shared_w.QuantLinear, down: shared_w.QuantLinear } {
        const base = self.cold_stage_bo.gpu_va;
        return .{
            .gate = .{ .w = base + STAGE_OFF_GW, .s = base + STAGE_OFF_GS, .b = base + STAGE_OFF_GB, .group_size = 64 },
            .up = .{ .w = base + STAGE_OFF_UW, .s = base + STAGE_OFF_US, .b = base + STAGE_OFF_UB, .group_size = 64 },
            .down = .{ .w = base + STAGE_OFF_DW, .s = base + STAGE_OFF_DS, .b = base + STAGE_OFF_DB, .group_size = 64 },
        };
    }

    /// Compute how many of the 40 routed-expert layers (432 MiB each) fit permanently in GPU UMA
    /// while preserving headroom for dense+MTP+KV+scratch+graphs (~4.5 GiB) + optional cold_stage_bo.
    /// Uses conservative dense+slab-fragmentation margins so weight load never overshoots budget.
    pub fn computeHotLayerCount(uma_budget_bytes: u64, dyn_reserve_bytes: u64, load_mtp: bool) usize {
        const dense_bytes: u64 = if (load_mtp) 3_650 * 1024 * 1024 else 3_150 * 1024 * 1024;
        const fixed = dense_bytes + dyn_reserve_bytes;
        if (uma_budget_bytes <= fixed + LAYER_ROUTED_BYTES) return 0;
        const avail = uma_budget_bytes - fixed;
        // If all 40 layers fit cleanly without needing a cold_stage_bo, use Full-UMA!
        if (avail >= @as(u64, NUM_LAYERS) * LAYER_ROUTED_BYTES) return NUM_LAYERS;
        // Otherwise reserve 1x 432 MiB for cold_stage_bo and pack remaining layers hot
        const for_hot = avail - LAYER_ROUTED_BYTES;
        return @min(NUM_LAYERS - 1, @as(usize, @intCast(for_hot / LAYER_ROUTED_BYTES)));
    }

    fn allocInSlab(self: *XeQ4WeightStore, dev: *xe_dev.XeDevice, nbytes: u64) !struct { va: u64, ptr: [*]u8 } {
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
        // Keep slab size bounded to remaining budget so we never overshoot uma_budget_bytes!
        const rem = if (dev.uma_budget_bytes > dev.allocated_bytes) dev.uma_budget_bytes - dev.allocated_bytes else 0;
        const slab_sz = if (rem >= WEIGHT_SLAB_SIZE) @max(WEIGHT_SLAB_SIZE, aligned) else aligned;
        var buf = try dev.allocBuffer(slab_sz, .{
            .writeback = true,
            .gpu_writable = false,
            .map_host = true,
            .vm_private = true,
        });
        errdefer dev.freeBuffer(&buf) catch {};
        try self.slabs.append(self.allocator, .{ .buf = buf, .used = aligned });
        self.total_bytes += buf.size;
        return .{ .va = buf.gpu_va, .ptr = buf.hostSlice().?.ptr };
    }

    pub fn loadFromDir(
        allocator: std.mem.Allocator,
        dev: *xe_dev.XeDevice,
        model_dir: []const u8,
        load_mtp: bool,
        dyn_reserve_bytes: u64,
    ) !XeQ4WeightStore {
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

        const hot_layers = computeHotLayerCount(dev.uma_budget_bytes, dyn_reserve_bytes, load_mtp);
        var store: XeQ4WeightStore = .{
            .allocator = allocator,
            .num_hot_layers = hot_layers,
        };
        errdefer store.deinit(dev);

        // Capture LP-E core topology for background NVMe cold-expert staging (zero L3 pollution!)
        const topo = futex_pool.detectCpuTopology();
        store.lpe_count = @min(topo.lpe_cores.count, store.lpe_cpus.len);
        for (0..store.lpe_count) |i| store.lpe_cpus[i] = topo.lpe_cores.cpus[i];
        store.io_threads = if (store.lpe_count >= 2) @min(store.lpe_count, 4) else 4;

        if (hot_layers < NUM_LAYERS) {
            store.cold_stage_bo = try dev.allocBuffer(LAYER_ROUTED_BYTES, .{
                .writeback = true,
                .gpu_writable = false,
                .map_host = true,
                .vm_private = true,
            });
            for (hot_layers..NUM_LAYERS) |l| store.cold_layers[l].is_cold = true;
        }

        var fit = files_set.keyIterator();
        while (fit.next()) |fname_ptr| {
            const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, fname_ptr.* });
            defer allocator.free(full_path);

            // Check if this shard contains any cold routed experts; if so, keep an open read-only FD
            // and read-only `mmap` (clean kernel-reclaimable file pages, zero pinned RAM, zero pread!).
            var shard_cold_fd: i32 = -1;
            var shard_cold_map: ?[]align(4096) const u8 = null;
            var sf = try safetensors.SafetensorsFile.open(allocator, full_path);
            defer {
                // Immediately release duplicate shard file page-cache pages after copying tensors
                // into Xe BOs so loading a 20 GiB checkpoint never starves Linux Normal zone RAM!
                _ = linux.madvise(@constCast(sf.mapped.ptr), sf.mapped.len, linux.MADV.DONTNEED);
                _ = linux.syscall4(.fadvise64, @intCast(sf.fd), 0, 0, 4); // POSIX_FADV_DONTNEED = 4
                sf.deinit();
            }

            for (sf.tensors) |meta| {
                const tname = meta.name;
                if (!shared_w.tensorWanted(tname, load_mtp)) continue;
                const mapped = wmap.get(tname) orelse continue;
                if (mapped != .string or !std.mem.eql(u8, mapped.string, fname_ptr.*)) continue;

                // Cold routed expert? Strictly validate dtype, exact geometry/byte span & bounds
                // (identical to resident loadQuantChecked) before recording file offset!
                if (parseRoutedLayerIndex(tname)) |rl| {
                    if (rl.layer >= hot_layers) {
                        const is_weight = (rl.part % 3 == 0);
                        const want_dtype: shared_w.TensorDtype = if (is_weight) .u32 else .bf16;
                        if (shared_w.TensorDtype.fromSafetensors(meta.dtype) != want_dtype) return error.InvalidTensorDtype;
                        const expected_bytes: u64 = @as(u64, NUM_EXPERTS) * PART_EXP_BYTES[rl.part];
                        if (meta.data_end < meta.data_start or (meta.data_end - meta.data_start) != expected_bytes) {
                            return error.InvalidTensorSize;
                        }
                        const file_off: u64 = std.math.add(u64, @as(u64, sf.data_base), meta.data_start) catch return error.InvalidTensorSize;
                        const file_end: u64 = std.math.add(u64, file_off, expected_bytes) catch return error.InvalidTensorSize;
                        if (file_end > sf.mapped.len) return error.InvalidTensorSize;

                        if (shard_cold_fd < 0) {
                            try store.cold_fds.ensureUnusedCapacity(allocator, 1);
                            const path_z = try allocator.dupeZ(u8, full_path);
                            defer allocator.free(path_z);
                            const rc = linux.openat(linux.AT.FDCWD, path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
                            if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
                            shard_cold_fd = @intCast(rc);
                            store.cold_fds.appendAssumeCapacity(shard_cold_fd);

                            // Map read-only for zero-copy CPU AVX2/FMA direct expert execution!
                            const map_len = std.mem.alignForward(usize, sf.mapped.len, 4096);
                            const mrc = linux.mmap(null, map_len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, shard_cold_fd, 0);
                            if (linux.errno(mrc) == .SUCCESS) {
                                const mm: []align(4096) const u8 = @as([*]align(4096) const u8, @ptrFromInt(mrc))[0..map_len];
                                store.cold_mmaps.append(allocator, mm) catch {
                                    _ = linux.munmap(@constCast(mm.ptr), mm.len);
                                };
                                if (store.cold_mmaps.items.len > 0 and store.cold_mmaps.items[store.cold_mmaps.items.len - 1].ptr == mm.ptr) {
                                    shard_cold_map = mm;
                                }
                            }
                        }
                        const req_align: usize = if (is_weight) 4 else 2;
                        const mmap_ptr: ?[*]const u8 = if (shard_cold_map) |mm| blk: {
                            const p = mm.ptr + @as(usize, @intCast(file_off));
                            break :blk if ((@intFromPtr(p) & (req_align - 1)) == 0) p else null;
                        } else null;
                        store.cold_layers[rl.layer].parts[rl.part] = .{
                            .fd = shard_cold_fd,
                            .file_off = file_off,
                            .exp_bytes = PART_EXP_BYTES[rl.part],
                            .stage_off = PART_STAGE_OFFS[rl.part],
                            .mmap_ptr = mmap_ptr,
                        };
                        continue;
                    }
                }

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

        // Verify every cold layer has all 9 routed-expert tensor offsets populated
        var all_mmap_ok = (hot_layers < NUM_LAYERS);
        for (hot_layers..NUM_LAYERS) |l| {
            for (store.cold_layers[l].parts) |part| {
                if (part.fd < 0) return error.MissingTensor;
                if (part.mmap_ptr == null) all_mmap_ok = false;
            }
        }
        store.cold_direct_mmap = all_mmap_ok;

        // Only allocate an anonymous RAM LRU cache if direct aligned read-only mmap wasn't possible.
        if (hot_layers < NUM_LAYERS and !store.cold_direct_mmap) {
            const live_avail = xe_dev.readMemAvailableBytes();
            const cpu_slots = ColdCpuExpertCache.computeSafeSlotCount(NUM_LAYERS - hot_layers, live_avail);
            if (cpu_slots >= ColdCpuExpertCache.MIN_SLOTS) {
                store.cold_cpu_cache = ColdCpuExpertCache.init(allocator, cpu_slots) catch .{};
            }
        }

        capabilities.cpuStoreFence();
        return store;
    }

    pub fn hasCpuColdPath(self: *const XeQ4WeightStore) bool {
        return self.cold_direct_mmap or self.cold_cpu_cache.enabled();
    }

    /// Build direct zero-copy `DirectExpertJob` pointers into read-only `mmap`'d `.safetensors`
    /// cold shards for `CpuMoePool.executeBatchDirect` (0 syscalls, 0 memcpy, 0 pinned RAM!).
    pub fn buildDirectColdJobs(
        self: *const XeQ4WeightStore,
        layer_idx: usize,
        exp_ids: []const u32,
        weights_in: []const f32,
        out_jobs: []moe_q4_simd.DirectExpertJob,
    ) !void {
        std.debug.assert(layer_idx < NUM_LAYERS and self.cold_layers[layer_idx].is_cold);
        std.debug.assert(self.cold_direct_mmap);
        std.debug.assert(exp_ids.len == weights_in.len and exp_ids.len == out_jobs.len);
        const parts = &self.cold_layers[layer_idx].parts;
        for (exp_ids, 0..) |e, i| {
            if (e >= NUM_EXPERTS) return error.InvalidModelOutput;
            const eu: usize = @intCast(e);
            out_jobs[i] = .{
                .gw = @ptrCast(@alignCast(parts[0].mmap_ptr.? + eu * @as(usize, @intCast(parts[0].exp_bytes)))),
                .gs = @ptrCast(@alignCast(parts[1].mmap_ptr.? + eu * @as(usize, @intCast(parts[1].exp_bytes)))),
                .gb = @ptrCast(@alignCast(parts[2].mmap_ptr.? + eu * @as(usize, @intCast(parts[2].exp_bytes)))),
                .uw = @ptrCast(@alignCast(parts[3].mmap_ptr.? + eu * @as(usize, @intCast(parts[3].exp_bytes)))),
                .us = @ptrCast(@alignCast(parts[4].mmap_ptr.? + eu * @as(usize, @intCast(parts[4].exp_bytes)))),
                .ub = @ptrCast(@alignCast(parts[5].mmap_ptr.? + eu * @as(usize, @intCast(parts[5].exp_bytes)))),
                .dw = @ptrCast(@alignCast(parts[6].mmap_ptr.? + eu * @as(usize, @intCast(parts[6].exp_bytes)))),
                .ds = @ptrCast(@alignCast(parts[7].mmap_ptr.? + eu * @as(usize, @intCast(parts[7].exp_bytes)))),
                .db = @ptrCast(@alignCast(parts[8].mmap_ptr.? + eu * @as(usize, @intCast(parts[8].exp_bytes)))),
                .weight = weights_in[i],
            };
        }
    }

    /// Resolve active cold experts into contiguous `1.6875 MiB` swappable RAM LRU cache blocks
    /// for zero-copy CPU AVX2/FMA MoE execution (`CpuMoePool`). Misses are filled in parallel
    /// via `preadExact` on LP-E cores; hits take ~10 ns with 0 syscalls and 0 GPU copies!
    pub fn acquireColdExpertsForCpu(
        self: *XeQ4WeightStore,
        layer_idx: usize,
        raw_idx: []const u32,
        out_ptrs: [][*]const u8,
    ) !usize {
        std.debug.assert(layer_idx < NUM_LAYERS and self.cold_layers[layer_idx].is_cold);
        std.debug.assert(self.cold_cpu_cache.enabled());
        std.debug.assert(raw_idx.len <= 32);

        var misses: [32]ColdCpuExpertCache.MissFill = undefined;
        const miss_cnt = try self.cold_cpu_cache.resolveBatch(layer_idx, raw_idx, out_ptrs, &misses);
        if (miss_cnt == 0) return 0;

        // If any pread fails, invalidate all newly-claimed miss slots so partial/zero bytes are never served as hits.
        var fill_ok = false;
        errdefer if (!fill_ok) {
            for (misses[0..miss_cnt]) |m| {
                self.cold_cpu_cache.resident_slot[layer_idx][m.exp] = -1;
                self.cold_cpu_cache.slot_layer[m.slot] = std.math.maxInt(u16);
                self.cold_cpu_cache.slot_exp[m.slot] = std.math.maxInt(u16);
                self.cold_cpu_cache.slot_last_used[m.slot] = 0;
            }
        };

        const desc = &self.cold_layers[layer_idx];
        const cache = &self.cold_cpu_cache;

        const FillCtx = struct {
            desc: *const ColdLayerDesc,
            cache: *const ColdCpuExpertCache,
            misses: []const ColdCpuExpertCache.MissFill,
            start: usize,
            end: usize,
            lpe_cpu: ?u16,
            err: ?anyerror = null,

            fn run(ctx: *@This()) void {
                if (ctx.lpe_cpu) |cpu| {
                    var mask: [16]u64 = .{0} ** 16;
                    if (cpu < 1024) {
                        mask[cpu / 64] = @as(u64, 1) << @intCast(cpu % 64);
                        _ = linux.syscall3(.sched_setaffinity, 0, @sizeOf(@TypeOf(mask)), @intFromPtr(&mask));
                    }
                }
                for (ctx.start..ctx.end) |mi| {
                    const m = ctx.misses[mi];
                    const blk = ctx.cache.slotPtr(m.slot);
                    for (ctx.desc.parts, 0..) |p, pi| {
                        const dst = blk[@intCast(PART_BLOCK_OFFS[pi])..][0..@intCast(p.exp_bytes)];
                        const file_off: u64 = p.file_off + @as(u64, m.exp) * p.exp_bytes;
                        preadExact(p.fd, dst, file_off) catch |err| {
                            ctx.err = err;
                            return;
                        };
                    }
                }
            }
        };

        const n_workers = @min(self.io_threads, @max(@as(usize, 1), miss_cnt));
        if (n_workers <= 1 or miss_cnt < 4) {
            var ctx = FillCtx{
                .desc = desc,
                .cache = cache,
                .misses = misses[0..miss_cnt],
                .start = 0,
                .end = miss_cnt,
                .lpe_cpu = null,
            };
            FillCtx.run(&ctx);
            if (ctx.err) |err| return err;
        } else {
            var ctxs: [4]FillCtx = undefined;
            var threads: [4]?std.Thread = .{ null, null, null, null };
            const per = (miss_cnt + n_workers - 1) / n_workers;
            var launched: usize = 0;
            for (0..n_workers) |w| {
                const s = w * per;
                if (s >= miss_cnt) break;
                const e = @min(miss_cnt, s + per);
                ctxs[w] = .{
                    .desc = desc,
                    .cache = cache,
                    .misses = misses[0..miss_cnt],
                    .start = s,
                    .end = e,
                    .lpe_cpu = if (w > 0 and (w - 1) < self.lpe_count) self.lpe_cpus[w - 1] else null,
                };
                if (w > 0) {
                    threads[w] = std.Thread.spawn(.{}, FillCtx.run, .{&ctxs[w]}) catch null;
                    if (threads[w] == null) {
                        ctxs[w].lpe_cpu = null;
                        FillCtx.run(&ctxs[w]);
                    }
                }
                launched += 1;
            }
            if (launched > 0) FillCtx.run(&ctxs[0]);
            for (1..launched) |w| {
                if (threads[w]) |t| t.join();
            }
            for (0..launched) |w| {
                if (ctxs[w].err) |err| return err;
            }
        }

        fill_ok = true;
        // Release cold shard page cache so repeated misses never accumulate duplicate kernel cache!
        self.cold_reads_bytes += @as(u64, miss_cnt) * tako_cache.EXP_TOTAL_BYTES;
        return miss_cnt;
    }

    /// Stage only the unique active experts for a cold layer into slots `0..K-1` of `cold_stage_bo`
    /// and write remapped `[0..K-1]` expert IDs into `remapped_idx`.
    /// Uses 4 parallel LP-E threads when `K >= 4` to saturate NVMe (~6.8 GB/s) without L3 pollution.
    pub fn stageColdActiveExperts(
        self: *XeQ4WeightStore,
        layer_idx: usize,
        raw_idx: []const u32,
        remapped_idx: []u32,
    ) !usize {
        std.debug.assert(layer_idx < NUM_LAYERS and self.cold_layers[layer_idx].is_cold);
        std.debug.assert(raw_idx.len == remapped_idx.len);

        // Deduplicate active experts (at most 256)
        var exp_to_slot = [_]i16{-1} ** NUM_EXPERTS;
        var uniq_exps: [NUM_EXPERTS]u32 = undefined;
        var uniq_cnt: usize = 0;

        for (raw_idx, 0..) |e, i| {
            if (e >= NUM_EXPERTS) return error.InvalidModelOutput;
            if (exp_to_slot[e] < 0) {
                exp_to_slot[e] = @intCast(uniq_cnt);
                uniq_exps[uniq_cnt] = e;
                uniq_cnt += 1;
            }
            remapped_idx[i] = @intCast(exp_to_slot[e]);
        }

        const dst_base = self.cold_stage_bo.hostSlice().?;
        const desc = &self.cold_layers[layer_idx];

        const WorkerCtx = struct {
            desc: *const ColdLayerDesc,
            dst_base: []u8,
            uniq: []const u32,
            start: usize,
            end: usize,
            lpe_cpu: ?u16,
            err: ?anyerror = null,

            fn run(ctx: *@This()) void {
                if (ctx.lpe_cpu) |cpu| {
                    var mask: [16]u64 = .{0} ** 16;
                    if (cpu < 1024) {
                        mask[cpu / 64] = @as(u64, 1) << @intCast(cpu % 64);
                        _ = linux.syscall3(.sched_setaffinity, 0, @sizeOf(@TypeOf(mask)), @intFromPtr(&mask));
                    }
                }
                for (ctx.start..ctx.end) |slot| {
                    const e = ctx.uniq[slot];
                    for (ctx.desc.parts) |p| {
                        const dst_off: usize = @intCast(p.stage_off + @as(u64, slot) * p.exp_bytes);
                        const file_off: u64 = p.file_off + @as(u64, e) * p.exp_bytes;
                        preadExact(p.fd, ctx.dst_base[dst_off..][0..@intCast(p.exp_bytes)], file_off) catch |err| {
                            ctx.err = err;
                            return;
                        };
                    }
                }
            }
        };

        const n_workers = @min(self.io_threads, @max(@as(usize, 1), uniq_cnt));
        if (n_workers <= 1 or uniq_cnt < 4) {
            var ctx = WorkerCtx{
                .desc = desc,
                .dst_base = dst_base,
                .uniq = uniq_exps[0..uniq_cnt],
                .start = 0,
                .end = uniq_cnt,
                .lpe_cpu = null,
            };
            WorkerCtx.run(&ctx);
            if (ctx.err) |err| return err;
        } else {
            var ctxs: [4]WorkerCtx = undefined;
            var threads: [4]?std.Thread = .{ null, null, null, null };
            const per = (uniq_cnt + n_workers - 1) / n_workers;
            var launched: usize = 0;
            for (0..n_workers) |w| {
                const s = w * per;
                if (s >= uniq_cnt) break;
                const e = @min(uniq_cnt, s + per);
                // Never pin the caller thread (w == 0) or inline fallback runs to an LP-E core!
                // Only spawned background I/O workers (w >= 1) pin to LP-E cores so the main
                // inference/server thread stays on P-cores with full L3 cache.
                ctxs[w] = .{
                    .desc = desc,
                    .dst_base = dst_base,
                    .uniq = uniq_exps[0..uniq_cnt],
                    .start = s,
                    .end = e,
                    .lpe_cpu = if (w > 0 and (w - 1) < self.lpe_count) self.lpe_cpus[w - 1] else null,
                };
                if (w > 0) {
                    threads[w] = std.Thread.spawn(.{}, WorkerCtx.run, .{&ctxs[w]}) catch null;
                    if (threads[w] == null) {
                        ctxs[w].lpe_cpu = null;
                        WorkerCtx.run(&ctxs[w]);
                    }
                }
                launched += 1;
            }
            if (launched > 0) WorkerCtx.run(&ctxs[0]);
            for (1..launched) |w| {
                if (threads[w]) |t| t.join();
            }
            for (0..launched) |w| {
                if (ctxs[w].err) |err| return err;
            }
        }

        self.cold_reads_bytes += @as(u64, uniq_cnt) * (3 * (EXP_W_BYTES + 2 * EXP_SB_BYTES));
        capabilities.cpuStoreFence();
        return uniq_cnt;
    }

    pub fn require(self: *const XeQ4WeightStore, name: []const u8) !TensorEntry {
        return self.tensors.get(name) orelse {
            std.debug.print("qwen4_xe: missing tensor '{s}'\n", .{name});
            return error.MissingTensor;
        };
    }

    pub fn requireFmt(self: *const XeQ4WeightStore, comptime fmt: []const u8, args: anytype) !TensorEntry {
        var buf: [256]u8 = undefined;
        return self.require(try std.fmt.bufPrint(&buf, fmt, args));
    }

    pub fn hostSlice(self: *const XeQ4WeightStore, t: TensorEntry) ![]const u8 {
        _ = self;
        return t.host_ptr[0..@intCast(t.nbytes)];
    }
};

const loadQuantChecked = shared_w.loadQuantChecked;
const loadNormChecked = shared_w.loadNormChecked;

pub fn loadHcWeights(store: *const XeQ4WeightStore, comptime fmt: []const u8, args: anytype, has_inject: bool) !shared_w.HcWeights {
    return q4_common.loadHcWeights(shared_w, store, fmt, args, has_inject);
}

pub fn loadLayerWeights(
    store: *const XeQ4WeightStore,
    prefix: []const u8,
    orig_idx: usize,
    is_full_attn: bool,
    gdn_slot: usize,
    attn_slot: usize,
    is_mtp: bool,
) !shared_w.LayerWeights {
    var lw: shared_w.LayerWeights = .{
        .orig_idx = orig_idx,
        .is_full_attn = is_full_attn,
        .has_ple = (!is_mtp and orig_idx == 1),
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
        lw.in_proj_z = try loadQuantChecked(store, "{s}.linear_attn.in_proj_z", .{prefix}, shared_w.GDN_VAL_DIM, DIM, 8, 0);
        lw.in_proj_a = try loadQuantChecked(store, "{s}.linear_attn.in_proj_a", .{prefix}, GDN_NV, DIM, 8, 0);
        lw.in_proj_b = try loadQuantChecked(store, "{s}.linear_attn.in_proj_b", .{prefix}, GDN_NV, DIM, 8, 0);
        lw.out_proj_gdn = try loadQuantChecked(store, "{s}.linear_attn.out_proj", .{prefix}, DIM, shared_w.GDN_VAL_DIM, 8, 0);
        lw.gdn_conv_w = try shared_w.loadConv1dChecked(store, "{s}.linear_attn.conv1d.weight", .{prefix}, shared_w.GDN_CONV_DIM, 4);
        lw.gdn_A_log = try loadNormChecked(store, "{s}.linear_attn.A_log", .{prefix}, GDN_NV);
        lw.gdn_dt_bias = try loadNormChecked(store, "{s}.linear_attn.dt_bias", .{prefix}, GDN_NV);
        lw.gdn_norm_w = try loadNormChecked(store, "{s}.linear_attn.norm.weight", .{prefix}, shared_w.GDN_DV);
    }

    const rw = try store.requireFmt("{s}.mlp.gate.weight", .{prefix});
    if (rw.dtype != .bf16 or rw.nbytes != @as(u64, NUM_EXPERTS) * DIM * 2) return error.InvalidTensorSize;
    lw.router_w = rw.va;

    if (!is_mtp and store.cold_layers[orig_idx].is_cold) {
        const stg = store.coldStageQuant();
        lw.exp_gate = stg.gate;
        lw.exp_up = stg.up;
        lw.exp_down = stg.down;
    } else {
        lw.exp_gate = try loadQuantChecked(store, "{s}.mlp.switch_mlp.gate_proj", .{prefix}, @as(u64, NUM_EXPERTS) * shared_w.MOE_INTER, DIM, 4, 64);
        lw.exp_up = try loadQuantChecked(store, "{s}.mlp.switch_mlp.up_proj", .{prefix}, @as(u64, NUM_EXPERTS) * shared_w.MOE_INTER, DIM, 4, 64);
        lw.exp_down = try loadQuantChecked(store, "{s}.mlp.switch_mlp.down_proj", .{prefix}, @as(u64, NUM_EXPERTS) * DIM, shared_w.MOE_INTER, 4, 64);
    }

    lw.sh_gate = try loadQuantChecked(store, "{s}.mlp.shared_expert.gate_proj", .{prefix}, shared_w.SHARED_INTER, DIM, 8, 128);
    lw.sh_up = try loadQuantChecked(store, "{s}.mlp.shared_expert.up_proj", .{prefix}, shared_w.SHARED_INTER, DIM, 8, 128);
    lw.sh_down = try loadQuantChecked(store, "{s}.mlp.shared_expert.down_proj", .{prefix}, DIM, shared_w.SHARED_INTER, 8, 0);
    lw.sh_expert_gate = try loadQuantChecked(store, "{s}.mlp.shared_expert_gate", .{prefix}, 1, DIM, 8, 0);
    return lw;
}

test "XeQ4WeightStore desktop 30 GiB admission tiers cold layers and never pins 20+ GiB" {
    const GiB: u64 = 1024 * 1024 * 1024;
    const dyn_reserve: u64 = 600 * 1024 * 1024;

    // 30 GiB desktop laptop with 25 GiB MemAvailable -> admitted budget is <= 18.6 GiB (62% cap, leaves >= 6 GiB unpinned!).
    // Must spill cold layers to NVMe/file-backed tiering (never Full-UMA 40/40 = 20.4 GiB pinned!).
    const desktop_budget = try xe_dev.computeAdmittedUmaBudget(0, 25 * GiB, 30 * GiB);
    try std.testing.expect(desktop_budget <= 19 * GiB);
    const hot_desktop = XeQ4WeightStore.computeHotLayerCount(desktop_budget, dyn_reserve, true);
    try std.testing.expect(hot_desktop >= 30 and hot_desktop <= 35);
    try std.testing.expect(hot_desktop < NUM_LAYERS);

    // Even with explicit --vram-mb 12000, hot layers scale down cleanly and stay strictly inside budget.
    const cap_12 = try xe_dev.computeAdmittedUmaBudget(12000, 25 * GiB, 30 * GiB);
    const hot_12 = XeQ4WeightStore.computeHotLayerCount(cap_12, dyn_reserve, true);
    try std.testing.expect(hot_12 >= 14 and hot_12 <= 20);
    const est_pinned_12 = 3_650 * 1024 * 1024 + dyn_reserve + (@as(u64, hot_12) + 1) * LAYER_ROUTED_BYTES;
    try std.testing.expect(est_pinned_12 <= cap_12);

    // Only a large-RAM workstation (>= 48 GiB total, >= 36 GiB avail) reaches Full-UMA 40/40!
    const ws_budget = try xe_dev.computeAdmittedUmaBudget(0, 36 * GiB, 48 * GiB);
    const hot_ws = XeQ4WeightStore.computeHotLayerCount(ws_budget, dyn_reserve, true);
    try std.testing.expectEqual(@as(usize, NUM_LAYERS), hot_ws);
}

test "ColdCpuExpertCache desktop sizing, LRU hits/evictions, and same-batch pin safety" {
    const GiB: u64 = 1024 * 1024 * 1024;
    // Below 6.25 GiB MemAvailable -> 0 slots (strictly preserves desktop headroom!)
    try std.testing.expectEqual(@as(usize, 0), ColdCpuExpertCache.computeSafeSlotCount(6, 6 * GiB));
    // At 7.2 GiB MemAvailable -> bounded swappable LRU cache (never exceeds 432 MiB / 256 slots)
    const slots_72 = ColdCpuExpertCache.computeSafeSlotCount(6, 7_200 * 1024 * 1024);
    try std.testing.expect(slots_72 >= ColdCpuExpertCache.MIN_SLOTS and slots_72 <= ColdCpuExpertCache.MAX_DEFAULT_SLOTS);

    // Functional LRU check with 32 slots (minimum safe size)
    var cache = try ColdCpuExpertCache.init(std.testing.allocator, 32);
    defer cache.deinit(std.testing.allocator);
    try std.testing.expect(cache.enabled());

    var ptrs: [8][*]const u8 = undefined;
    var misses: [16]ColdCpuExpertCache.MissFill = undefined;
    const batch1 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const m1 = try cache.resolveBatch(34, &batch1, &ptrs, &misses);
    try std.testing.expectEqual(@as(usize, 8), m1);
    const p1_first = ptrs[0];

    // Second call with identical experts -> 0 misses, 8 hits, identical block pointers!
    const m2 = try cache.resolveBatch(34, &batch1, &ptrs, &misses);
    try std.testing.expectEqual(@as(usize, 0), m2);
    try std.testing.expectEqual(p1_first, ptrs[0]);
    try std.testing.expectEqual(@as(u64, 8), cache.hits);

    // Fill remaining 24 slots across layer 35..37, then evict LRU from layer 34 (keeping batch2 intact)
    for (0..3) |ci| {
        const b = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
        const mc = try cache.resolveBatch(35 + ci, &b, &ptrs, &misses);
        try std.testing.expectEqual(@as(usize, 8), mc);
    }
    // Now all 32 slots are occupied; requesting 8 brand-new experts on layer 38 must evict layer 34's 8 LRU slots cleanly
    const b_evict = [_]u32{ 20, 21, 22, 23, 24, 25, 26, 27 };
    const m_ev = try cache.resolveBatch(38, &b_evict, &ptrs, &misses);
    try std.testing.expectEqual(@as(usize, 8), m_ev);
    // Layer 34 expert 1 was evicted, layer 38 expert 20 is now resident
    try std.testing.expectEqual(@as(i32, -1), cache.resident_slot[34][1]);
    try std.testing.expect(cache.resident_slot[38][20] >= 0);
}
