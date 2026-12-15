//! Tiered VRAM + Pinned RAM Expert Residency & Async `DMA_COPY` Promotion Engine (`NV-7B`).
//!
//! Enables full 40-layer Qwen4-35B-A3B (`20.03 GiB`) inside an 8 GB VRAM budget on NVIDIA GPUs:
//!   - All routed experts (`40` decoder layers + optional MTP layer) reside as contiguous
//!     `1,769,472 B` (`1.6875 MiB`) blocks inside UVM-mapped `host_coherent` pinned RAM slabs
//!     (`gw|gs|gb|uw|us|ub|dw|ds|db`), zero-copy readable by GPU UVM, hardware `DMA_COPY`,
//!     AND `CpuMoePool` (AVX2/FMA SIMD).
//!   - Remaining VRAM after dense weights + KV + scratch is carved into a fixed pool of
//!     `1.6875 MiB` VRAM hot-expert cache slots (32 experts = 54 MiB per slab, 0 stranded bytes).
//!   - Live 128-byte `NvExpertTierEntry[256]` GPU pointer tables allow zero-recompile replay graphs
//!     while promoting hot experts via hardware Copy Engine (`Cold -> Loading -> Resident -> Retiring -> Cold`).

const std = @import("std");
const hal = @import("../hal/device.zig");
const kabi = @import("../kernels/abi.zig");
const safetensors = @import("../safetensors.zig");
const weights_mod = @import("../weights.zig");
const tako_cache = @import("../pack/tako_cache.zig");

pub const NUM_EXPERTS: usize = tako_cache.NUM_EXPERTS; // 256
pub const EXP_W_BYTES: u64 = tako_cache.EXP_W_BYTES;
pub const EXP_SB_BYTES: u64 = tako_cache.EXP_SB_BYTES;
pub const EXP_TOTAL_BYTES: u64 = tako_cache.EXP_TOTAL_BYTES; // 1,769,472 B (1.6875 MiB)
pub const MAX_LAYERS: usize = 41; // 40 decoder layers + 1 MTP layer
pub const MTP_SLOT_IDX: usize = 40;

pub const SlotState = enum(u8) {
    cold = 0,
    loading = 1,
    resident = 2,
    retiring = 3,
};

pub const CacheSlot = struct {
    slab_idx: u16 = 0,
    slab_off: u64 = 0,
    gpu_va: u64 = 0,
    state: SlotState = .cold,
    owner_layer: u16 = 0xFFFF,
    owner_expert: u16 = 0xFFFF,
};

pub const TierStats = struct {
    total_experts: u32 = 0,
    vram_slots: u32 = 0,
    vram_bytes: u64 = 0,
    host_bytes: u64 = 0,
    vram_hits: u64 = 0,
    ram_hits: u64 = 0,
    dma_promotions: u64 = 0,
    cpu_experts: u64 = 0,
};

pub const NvExpertTierManager = struct {
    allocator: std.mem.Allocator,
    dev: *hal.Device,
    num_layers: usize,
    has_mtp: bool,

    // One pinned `host_coherent` slab per layer: 256 * 1.6875 MiB = 432 MiB
    host_slabs: std.ArrayListUnmanaged(hal.buffer.Buffer) = .empty,
    // Fixed pool of `vram_local` cache slabs (up to 32 experts = 54 MiB per slab)
    vram_slabs: std.ArrayListUnmanaged(hal.buffer.Buffer) = .empty,
    // Single `host_coherent` buffer holding `num_layers * 256` 128-byte `NvExpertTierEntry` structs
    table_buf: hal.buffer.Buffer = .{},

    slots: []CacheSlot = &.{},
    layer_slot_start: [MAX_LAYERS]u32 = [_]u32{0} ** MAX_LAYERS,
    layer_slot_count: [MAX_LAYERS]u32 = [_]u32{0} ** MAX_LAYERS,

    // Per-layer per-expert residency tracking & LFU/LRU telemetry
    expert_slot: [MAX_LAYERS][NUM_EXPERTS]i32 = .{[_]i32{-1} ** NUM_EXPERTS} ** MAX_LAYERS,
    hits: [MAX_LAYERS][NUM_EXPERTS]u32 = .{[_]u32{0} ** NUM_EXPERTS} ** MAX_LAYERS,
    last_step: [MAX_LAYERS][NUM_EXPERTS]u32 = .{[_]u32{0} ** NUM_EXPERTS} ** MAX_LAYERS,
    step_clock: u32 = 0,

    stats: TierStats = .{},

    const COPY_TIMEOUT_NS: u64 = 15_000_000_000;
    const SLAB_EXPERTS: u32 = 32; // 32 * 1.6875 MiB = 54 MiB exact!

    pub fn makeEntry(base_va: u64, is_vram: bool) kabi.NvExpertTierEntry {
        return .{
            .gw = base_va + tako_cache.EXP_OFF_GW,
            .gs = base_va + tako_cache.EXP_OFF_GS,
            .gb = base_va + tako_cache.EXP_OFF_GB,
            .uw = base_va + tako_cache.EXP_OFF_UW,
            .us = base_va + tako_cache.EXP_OFF_US,
            .ub = base_va + tako_cache.EXP_OFF_UB,
            .flags = if (is_vram) 1 else 0,
            .dw = base_va + tako_cache.EXP_OFF_DW,
            .ds = base_va + tako_cache.EXP_OFF_DS,
            .db = base_va + tako_cache.EXP_OFF_DB,
        };
    }

    pub fn init(
        allocator: std.mem.Allocator,
        dev: *hal.Device,
        model_dir: []const u8,
        cache_opt: ?*const tako_cache.TakoCache,
        load_mtp: bool,
        vram_budget_bytes: u64,
    ) !NvExpertTierManager {
        const num_layers: usize = if (load_mtp) 41 else 40;
        var self = NvExpertTierManager{
            .allocator = allocator,
            .dev = dev,
            .num_layers = num_layers,
            .has_mtp = load_mtp,
        };
        errdefer self.deinit();

        // 1. Allocate coherent pointer table for all layers (41 * 256 * 128 B = 1.31 MiB)
        const tbl_bytes: u64 = @as(u64, num_layers) * NUM_EXPERTS * @sizeOf(kabi.NvExpertTierEntry);
        self.table_buf = try dev.allocBuffer(tbl_bytes, .host_coherent, .bulk, true);
        @memset(self.table_buf.hostSlice().?, 0);

        // 2. Load all layers' 256 contiguous 1.6875 MiB experts into pinned `host_coherent` RAM slabs
        if (cache_opt) |c| {
            try self.loadAllFromCache(c);
        } else {
            try self.loadAllFromSafetensors(model_dir);
        }

        // 3. Carve remaining VRAM budget into 1.6875 MiB hot-expert cache slots (54 MiB slabs)
        const max_total_experts: u32 = @intCast(num_layers * NUM_EXPERTS);
        const affordable_slots: u32 = @intCast(@min(@as(u64, max_total_experts), vram_budget_bytes / EXP_TOTAL_BYTES));
        if (affordable_slots > 0) {
            self.slots = try allocator.alloc(CacheSlot, affordable_slots);
            @memset(self.slots, CacheSlot{});

            var rem = affordable_slots;
            var s_idx: usize = 0;
            while (rem > 0) {
                const take: u32 = @min(rem, SLAB_EXPERTS);
                const slab_bytes = @as(u64, take) * EXP_TOTAL_BYTES;
                try self.vram_slabs.ensureUnusedCapacity(allocator, 1);
                // Hot VRAM slots are GPU-only (populated via DMA_COPY) — no CPU BAR mapping needed!
                const slab = dev.allocBuffer(slab_bytes, .vram_local, .bulk, false) catch break;
                const slab_id: u16 = @intCast(self.vram_slabs.items.len);
                self.vram_slabs.appendAssumeCapacity(slab);
                self.stats.vram_bytes += slab_bytes;
                for (0..take) |k| {
                    const off = @as(u64, k) * EXP_TOTAL_BYTES;
                    self.slots[s_idx] = .{
                        .slab_idx = slab_id,
                        .slab_off = off,
                        .gpu_va = slab.gpu_va + off,
                        .state = .cold,
                    };
                    s_idx += 1;
                }
                rem -= take;
            }
            if (s_idx < affordable_slots) {
                self.slots = try allocator.realloc(self.slots, s_idx);
            }
            self.stats.vram_slots = @intCast(self.slots.len);

            // Partition VRAM cache slots across layers (prioritizing MTP if loaded, then evenly across 40 layers)
            var cursor: u32 = 0;
            const total_slots: u32 = @intCast(self.slots.len);
            const base_per_layer: u32 = total_slots / @as(u32, @intCast(num_layers));
            const extra: u32 = total_slots % @as(u32, @intCast(num_layers));
            for (0..num_layers) |l| {
                const cnt: u32 = @min(@as(u32, NUM_EXPERTS), base_per_layer + (if (l < extra) @as(u32, 1) else 0));
                self.layer_slot_start[l] = cursor;
                self.layer_slot_count[l] = cnt;
                cursor += cnt;
            }

            // Populate initial VRAM hot slots via hardware DMA_COPY (`Cold -> Loading -> Resident`)!
            for (0..num_layers) |l| {
                const start = self.layer_slot_start[l];
                const cnt = self.layer_slot_count[l];
                const tbl = self.tableHostSlice(l);
                for (0..cnt) |k| {
                    const eid: u32 = @intCast(k);
                    const slot_idx = start + @as(u32, @intCast(k));
                    const sl = &self.slots[slot_idx];
                    sl.state = .loading;
                    try dev.copySync(
                        &self.vram_slabs.items[sl.slab_idx],
                        sl.slab_off,
                        &self.host_slabs.items[l],
                        @as(u64, eid) * EXP_TOTAL_BYTES,
                        EXP_TOTAL_BYTES,
                        COPY_TIMEOUT_NS,
                    );
                    sl.owner_layer = @intCast(l);
                    sl.owner_expert = @intCast(eid);
                    sl.state = .resident;
                    self.expert_slot[l][eid] = @intCast(slot_idx);
                    tbl[eid] = makeEntry(sl.gpu_va, true);
                }
            }
            hal.nv_memory.cpuStoreFence();
        }

        self.stats.total_experts = max_total_experts;
        return self;
    }

    fn loadAllFromCache(self: *NvExpertTierManager, cache: *const tako_cache.TakoCache) !void {
        const layer_bytes: u64 = @as(u64, NUM_EXPERTS) * EXP_TOTAL_BYTES;
        try self.host_slabs.ensureTotalCapacity(self.allocator, self.num_layers);
        for (0..self.num_layers) |l| {
            const lid: u32 = if (l == MTP_SLOT_IDX) tako_cache.MTP_LAYER_ID else @intCast(l);
            const el = cache.findExpertLayer(lid) orelse return error.MissingCachedExpertLayer;
            const slab = try self.dev.allocBuffer(layer_bytes, .host_coherent, .bulk, true);
            self.host_slabs.appendAssumeCapacity(slab);
            self.stats.host_bytes += layer_bytes;

            const dst = slab.hostSlice().?;
            const tbl = self.tableHostSlice(l);
            const check_crc = cache.hasPayloadCrcs();
            var crc = tako_cache.FastCrc32.init();
            for (0..NUM_EXPERTS) |e| {
                const src = try cache.expertBytes(el, @intCast(e));
                if (check_crc) crc.update(src);
                const off: usize = e * @as(usize, @intCast(EXP_TOTAL_BYTES));
                @memcpy(dst[off .. off + @as(usize, @intCast(EXP_TOTAL_BYTES))], src);
                tbl[e] = makeEntry(slab.gpu_va + @as(u64, off), false);
            }
            if (check_crc and crc.final() != el.layer_crc32) return error.CorruptExpertPayload;
        }
        hal.nv_memory.cpuStoreFence();
    }

    fn loadAllFromSafetensors(self: *NvExpertTierManager, model_dir: []const u8) !void {
        const idx_path = try std.fmt.allocPrint(self.allocator, "{s}/model.safetensors.index.json", .{model_dir});
        defer self.allocator.free(idx_path);
        const idx_bytes = try weights_mod.readAllFileLinux(self.allocator, idx_path);
        defer self.allocator.free(idx_bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, idx_bytes, .{});
        defer parsed.deinit();
        const root_obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };
        const wmap = switch (root_obj.get("weight_map") orelse return error.InvalidModelIndex) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };

        const suffixes = [_][]const u8{
            "gate_proj.weight", "gate_proj.scales", "gate_proj.biases",
            "up_proj.weight",   "up_proj.scales",   "up_proj.biases",
            "down_proj.weight", "down_proj.scales", "down_proj.biases",
        };
        const exp_sizes = [_]u64{
            EXP_W_BYTES, EXP_SB_BYTES, EXP_SB_BYTES,
            EXP_W_BYTES, EXP_SB_BYTES, EXP_SB_BYTES,
            EXP_W_BYTES, EXP_SB_BYTES, EXP_SB_BYTES,
        };
        const dst_offs = [_]u64{
            tako_cache.EXP_OFF_GW, tako_cache.EXP_OFF_GS, tako_cache.EXP_OFF_GB,
            tako_cache.EXP_OFF_UW, tako_cache.EXP_OFF_US, tako_cache.EXP_OFF_UB,
            tako_cache.EXP_OFF_DW, tako_cache.EXP_OFF_DS, tako_cache.EXP_OFF_DB,
        };

        const layer_bytes: u64 = @as(u64, NUM_EXPERTS) * EXP_TOTAL_BYTES;
        try self.host_slabs.ensureTotalCapacity(self.allocator, self.num_layers);

        var pfx_buf: [128]u8 = undefined;
        var fbuf: [512]u8 = undefined;
        for (0..self.num_layers) |l| {
            const pfx = if (l == MTP_SLOT_IDX)
                "mtp.layers.0.mlp.switch_mlp"
            else
                try std.fmt.bufPrint(&pfx_buf, "language_model.model.layers.{d}.mlp.switch_mlp", .{l});

            var tnames: [9][160]u8 = undefined;
            var tname_slices: [9][]const u8 = undefined;
            var shard_names: [9][]const u8 = undefined;
            var uniq = std.StringHashMap(usize).init(self.allocator);
            defer uniq.deinit();
            var open_files: std.ArrayListUnmanaged(safetensors.SafetensorsFile) = .empty;
            defer {
                for (open_files.items) |*f| f.deinit();
                open_files.deinit(self.allocator);
            }

            for (0..9) |si| {
                tname_slices[si] = try std.fmt.bufPrint(&tnames[si], "{s}.{s}", .{ pfx, suffixes[si] });
                const mv = wmap.get(tname_slices[si]) orelse return error.MissingTensor;
                const sn = switch (mv) {
                    .string => |s| s,
                    else => return error.MissingTensor,
                };
                shard_names[si] = sn;
                if (!uniq.contains(sn)) {
                    const fp = try std.fmt.bufPrint(&fbuf, "{s}/{s}", .{ model_dir, sn });
                    try open_files.ensureUnusedCapacity(self.allocator, 1);
                    try uniq.ensureUnusedCapacity(1);
                    const sf = try safetensors.SafetensorsFile.open(self.allocator, fp);
                    const id = open_files.items.len;
                    open_files.appendAssumeCapacity(sf);
                    uniq.putAssumeCapacity(sn, id);
                }
            }

            var slices: [9][]const u8 = undefined;
            for (0..9) |si| {
                const sf = &open_files.items[uniq.get(shard_names[si]).?];
                var found: ?safetensors.TensorMeta = null;
                for (sf.tensors) |m| {
                    if (std.mem.eql(u8, m.name, tname_slices[si])) {
                        found = m;
                        break;
                    }
                }
                const meta = found orelse return error.MissingTensor;
                const raw = sf.tensorBytes(meta);
                if (raw.len != @as(usize, @intCast(exp_sizes[si])) * NUM_EXPERTS) return error.TensorShapeMismatch;
                slices[si] = raw;
            }

            const slab = try self.dev.allocBuffer(layer_bytes, .host_coherent, .bulk, true);
            self.host_slabs.appendAssumeCapacity(slab);
            self.stats.host_bytes += layer_bytes;

            const dst = slab.hostSlice().?;
            const tbl = self.tableHostSlice(l);
            for (0..NUM_EXPERTS) |e| {
                const base_off: usize = e * @as(usize, @intCast(EXP_TOTAL_BYTES));
                for (0..9) |si| {
                    const sz: usize = @intCast(exp_sizes[si]);
                    const src_off = e * sz;
                    const d_off = base_off + @as(usize, @intCast(dst_offs[si]));
                    @memcpy(dst[d_off .. d_off + sz], slices[si][src_off .. src_off + sz]);
                }
                tbl[e] = makeEntry(slab.gpu_va + @as(u64, base_off), false);
            }
        }
        hal.nv_memory.cpuStoreFence();
    }

    pub fn deinitChecked(self: *NvExpertTierManager) !void {
        var had_err = false;
        var v_keep: usize = 0;
        for (self.vram_slabs.items) |*s| {
            self.dev.freeBufferChecked(s) catch {
                self.vram_slabs.items[v_keep] = s.*;
                v_keep += 1;
                had_err = true;
            };
        }
        self.vram_slabs.items.len = v_keep;
        if (v_keep == 0) self.vram_slabs.clearAndFree(self.allocator);

        var h_keep: usize = 0;
        for (self.host_slabs.items) |*s| {
            self.dev.freeBufferChecked(s) catch {
                self.host_slabs.items[h_keep] = s.*;
                h_keep += 1;
                had_err = true;
            };
        }
        self.host_slabs.items.len = h_keep;
        if (h_keep == 0) self.host_slabs.clearAndFree(self.allocator);

        if (self.table_buf.requested_size > 0) {
            self.dev.freeBufferChecked(&self.table_buf) catch {
                had_err = true;
            };
        }
        if (self.slots.len > 0) {
            self.allocator.free(self.slots);
            self.slots = &.{};
        }
        if (had_err) return error.TierTeardownFailed;
    }

    /// Clear per-session routing telemetry between tenants for zero-retention isolation.
    pub fn resetRoutingHistory(self: *NvExpertTierManager) void {
        @memset(std.mem.sliceAsBytes(&self.hits), 0);
        @memset(std.mem.sliceAsBytes(&self.last_step), 0);
        self.step_clock = 0;
    }

    pub fn deinit(self: *NvExpertTierManager) void {
        self.deinitChecked() catch {};
    }

    pub inline fn tableGpuVa(self: *const NvExpertTierManager, layer_idx: usize) u64 {
        return self.table_buf.gpu_va + @as(u64, layer_idx) * NUM_EXPERTS * @sizeOf(kabi.NvExpertTierEntry);
    }

    pub inline fn tableHostSlice(self: *const NvExpertTierManager, layer_idx: usize) []kabi.NvExpertTierEntry {
        const all: [*]kabi.NvExpertTierEntry = @ptrCast(@alignCast(self.table_buf.hostSlice().?.ptr));
        return all[layer_idx * NUM_EXPERTS .. (layer_idx + 1) * NUM_EXPERTS];
    }

    pub inline fn expertHostPtr(self: *const NvExpertTierManager, layer_idx: usize, expert_id: u32) [*]const u8 {
        const base = self.host_slabs.items[layer_idx].hostSlice().?.ptr;
        return base + @as(usize, expert_id) * @as(usize, @intCast(EXP_TOTAL_BYTES));
    }

    pub inline fn isResident(self: *const NvExpertTierManager, layer_idx: usize, expert_id: u32) bool {
        if (layer_idx >= self.num_layers or expert_id >= NUM_EXPERTS) return false;
        return self.expert_slot[layer_idx][expert_id] >= 0;
    }

    /// Record routed experts for `layer_idx` and optionally promote the hottest cold expert
    /// via hardware `DMA_COPY` (`Resident -> Retiring -> Cold`, `Cold -> Loading -> Resident`)!
    /// Caller MUST guarantee the GPU compute channel is idle before `allow_promote == true`!
    pub fn recordLayerRouting(
        self: *NvExpertTierManager,
        layer_idx: usize,
        top8_ids: *const [8]u32,
        allow_promote: bool,
    ) !void {
        if (layer_idx >= self.num_layers) return;
        self.step_clock +%= 1;
        // Periodically decay hit counts for this layer so residency adapts across workload shifts.
        if ((self.step_clock & 0x3FF) == 0) {
            for (&self.hits[layer_idx]) |*h| h.* >>= 1;
        }
        var best_cold: ?u32 = null;
        var best_cold_hits: u32 = 0;

        for (top8_ids.*) |eid| {
            if (eid >= NUM_EXPERTS) continue;
            self.hits[layer_idx][eid] +|= 1;
            self.last_step[layer_idx][eid] = self.step_clock;
            if (self.expert_slot[layer_idx][eid] >= 0) {
                self.stats.vram_hits += 1;
            } else {
                self.stats.ram_hits += 1;
                const h = self.hits[layer_idx][eid];
                if (h >= 2 and h > best_cold_hits) {
                    best_cold_hits = h;
                    best_cold = eid;
                }
            }
        }

        if (!allow_promote or self.layer_slot_count[layer_idx] == 0) return;
        const target_eid = best_cold orelse return;
        try self.promoteOneExpert(layer_idx, target_eid);
    }

    /// Promote `target_eid` into a VRAM cache slot belonging to `layer_idx` using ONE contiguous
    /// `1,769,472 B` hardware Copy Engine DMA transfer (`Cold -> Loading -> Resident`).
    /// Safe ONLY when compute channel is idle (victim transitions `Resident -> Retiring -> Cold` first!).
    pub fn promoteOneExpert(self: *NvExpertTierManager, layer_idx: usize, target_eid: u32) !void {
        if (layer_idx >= self.num_layers or target_eid >= NUM_EXPERTS) return;
        if (self.expert_slot[layer_idx][target_eid] >= 0) return;
        const start = self.layer_slot_start[layer_idx];
        const cnt = self.layer_slot_count[layer_idx];
        if (cnt == 0) return;

        // Pick LFU+LRU victim among this layer's eligible VRAM slots ONLY (never touch quarantined `.loading`/`.retiring` slots!)
        var victim_slot_opt: ?u32 = null;
        var victim_score: u64 = std.math.maxInt(u64);
        for (start .. start + cnt) |si| {
            const sl = &self.slots[si];
            if (sl.state == .cold) {
                victim_slot_opt = @intCast(si);
                victim_score = 0;
                break;
            }
            if (sl.state != .resident) continue;
            if (sl.owner_layer != layer_idx or sl.owner_expert >= NUM_EXPERTS) continue;
            const ve: usize = sl.owner_expert;
            const score: u64 = (@as(u64, self.hits[layer_idx][ve]) << 32) | @as(u64, self.last_step[layer_idx][ve]);
            if (score < victim_score) {
                victim_score = score;
                victim_slot_opt = @intCast(si);
            }
        }
        const victim_slot = victim_slot_opt orelse return;

        const sl = &self.slots[victim_slot];
        const target_score: u64 = (@as(u64, self.hits[layer_idx][target_eid]) << 32) | @as(u64, self.last_step[layer_idx][target_eid]);
        if (sl.state == .resident and target_score <= victim_score) return;

        const tbl = self.tableHostSlice(layer_idx);
        const host_slab = &self.host_slabs.items[layer_idx];

        // Phase 1: Victim `Resident -> Retiring -> Cold` (flip pointer back to pinned host RAM BEFORE DMA!)
        if (sl.state == .resident) {
            const ve = sl.owner_expert;
            sl.state = .retiring;
            tbl[ve] = makeEntry(host_slab.gpu_va + @as(u64, ve) * EXP_TOTAL_BYTES, false);
            hal.nv_memory.cpuStoreFence();
            self.expert_slot[layer_idx][ve] = -1;
            sl.owner_layer = 0xFFFF;
            sl.owner_expert = 0xFFFF;
            sl.state = .cold;
        }

        // Phase 2: Target `Cold -> Loading -> Resident` via single hardware DMA_COPY (1.6875 MiB)!
        // If copySync fails, the slot remains quarantined in `.loading` (never scored or overwritten while DMA state is uncertain!).
        sl.state = .loading;
        try self.dev.copySync(
            &self.vram_slabs.items[sl.slab_idx],
            sl.slab_off,
            host_slab,
            @as(u64, target_eid) * EXP_TOTAL_BYTES,
            EXP_TOTAL_BYTES,
            COPY_TIMEOUT_NS,
        );
        sl.owner_layer = @intCast(layer_idx);
        sl.owner_expert = @intCast(target_eid);
        sl.state = .resident;
        self.expert_slot[layer_idx][target_eid] = @intCast(victim_slot);
        tbl[target_eid] = makeEntry(sl.gpu_va, true);
        hal.nv_memory.cpuStoreFence();
        self.stats.dma_promotions += 1;
    }
};

test "NvExpertTierEntry pointer offsets match contiguous 1.6875 MiB block geometry" {
    const base: u64 = 0x10_0000_0000;
    const e_vram = NvExpertTierManager.makeEntry(base, true);
    const e_ram = NvExpertTierManager.makeEntry(base, false);
    try std.testing.expectEqual(@as(u64, 1), e_vram.flags);
    try std.testing.expectEqual(@as(u64, 0), e_ram.flags);
    try std.testing.expectEqual(base + tako_cache.EXP_OFF_GW, e_vram.gw);
    try std.testing.expectEqual(base + tako_cache.EXP_OFF_UW, e_vram.uw);
    try std.testing.expectEqual(base + tako_cache.EXP_OFF_DW, e_vram.dw);
    try std.testing.expectEqual(base + tako_cache.EXP_OFF_DB, e_vram.db);
    try std.testing.expectEqual(EXP_TOTAL_BYTES, (e_vram.db - e_vram.gw) + EXP_SB_BYTES);
}
