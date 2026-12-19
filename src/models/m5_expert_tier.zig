//! Tiered VRAM + Pinned RAM OCP-MXFP4 Expert Residency & Async `DMA_COPY` Promotion Manager
//! for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`).
//!
//! Layout per routed expert (`3,342,336 B` = `3.1875 MiB`, 32 KiB-aligned sub-tensors):
//!   +0          : w1       U8 [4096, 384]  (1,572,864 B)
//!   +1,572,864  : w1_scale U8 [4096, 24]   (   98,304 B)
//!   +1,671,168  : w2       U8 [768, 2048]  (1,572,864 B)
//!   +3,244,032  : w2_scale U8 [768, 128]   (   98,304 B)
//!
//! All 28 trunk MoE layers (44.625 GiB, + optional MTP layer 1.594 GiB) reside in UVM-mapped
//! `host_coherent` pinned RAM slabs, zero-copy readable by GPU UVM, hardware `DMA_COPY`, and
//! `CpuMxfp4MoePool` (AVX2/FMA). Remaining RTX 5090 VRAM (~22 GiB on 32 GiB GPU) is carved
//! into `3.1875 MiB` hot-expert cache slots (`~250/512` experts per layer resident in VRAM!).

const std = @import("std");
const hal = @import("../hal/device.zig");
const kabi = @import("../kernels/abi.zig");
const safetensors = @import("../safetensors.zig");
const weights_mod = @import("../weights.zig");

pub const NUM_EXPERTS: usize = 512;
pub const MAX_MOE_LAYERS: usize = 29; // 28 trunk MoE layers + 1 optional MTP layer
pub const EXP_TOTAL_BYTES: u64 = kabi.M5_EXP_TOTAL_BYTES; // 3,342,336 B (3.1875 MiB)
pub const EXP_W1_BYTES: u64 = 1_572_864;
pub const EXP_W1S_BYTES: u64 = 98_304;
pub const EXP_W2_BYTES: u64 = 1_572_864;
pub const EXP_W2S_BYTES: u64 = 98_304;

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

pub const M5ExpertTierManager = struct {
    allocator: std.mem.Allocator,
    dev: *hal.Device,
    num_layers: usize,
    has_mtp: bool,

    // One pinned `host_coherent` slab per MoE layer: 512 * 3.1875 MiB = 1,632 MiB
    host_slabs: std.ArrayListUnmanaged(hal.buffer.Buffer) = .empty,
    // Fixed pool of `vram_local` cache slabs (up to 32 experts = 102 MiB per slab)
    vram_slabs: std.ArrayListUnmanaged(hal.buffer.Buffer) = .empty,
    // Single `host_coherent` buffer holding `num_layers * 512` 16-byte `M5ExpertTierEntry` structs (232 KiB)
    table_buf: hal.buffer.Buffer = .{},

    slots: []CacheSlot = &.{},
    layer_slot_start: [MAX_MOE_LAYERS]u32 = [_]u32{0} ** MAX_MOE_LAYERS,
    layer_slot_count: [MAX_MOE_LAYERS]u32 = [_]u32{0} ** MAX_MOE_LAYERS,

    expert_slot: [MAX_MOE_LAYERS][NUM_EXPERTS]i32 = .{[_]i32{-1} ** NUM_EXPERTS} ** MAX_MOE_LAYERS,
    hits: [MAX_MOE_LAYERS][NUM_EXPERTS]u32 = .{[_]u32{0} ** NUM_EXPERTS} ** MAX_MOE_LAYERS,
    last_step: [MAX_MOE_LAYERS][NUM_EXPERTS]u32 = .{[_]u32{0} ** NUM_EXPERTS} ** MAX_MOE_LAYERS,
    step_clock: u32 = 0,

    stats: TierStats = .{},

    const COPY_TIMEOUT_NS: u64 = 15_000_000_000;
    const SLAB_EXPERTS: u32 = 32; // 32 * 3.1875 MiB = 102 MiB exact!

    pub fn makeEntry(base_va: u64, is_vram: bool) kabi.M5ExpertTierEntry {
        return .{
            .base_va = base_va,
            .flags = if (is_vram) 1 else 0,
        };
    }

    /// Initialize tiered MXFP4 manager.
    /// `st_layer_ids`: safetensors layer numbers for each trunk MoE layer (len = 28).
    /// When `load_mtp == true`, layer index `st_layer_ids.len` loads `mtp_layers.0.experts.*`.
    pub fn init(
        allocator: std.mem.Allocator,
        dev: *hal.Device,
        model_dir: []const u8,
        st_layer_ids: []const u32,
        load_mtp: bool,
        vram_budget_bytes: u64,
    ) !M5ExpertTierManager {
        const num_layers: usize = st_layer_ids.len + (if (load_mtp) @as(usize, 1) else 0);
        if (num_layers > MAX_MOE_LAYERS) return error.TooManyMoeLayers;

        var self = M5ExpertTierManager{
            .allocator = allocator,
            .dev = dev,
            .num_layers = num_layers,
            .has_mtp = load_mtp,
        };
        errdefer self.deinit();

        const tbl_bytes: u64 = @as(u64, num_layers) * NUM_EXPERTS * @sizeOf(kabi.M5ExpertTierEntry);
        self.table_buf = try dev.allocBuffer(tbl_bytes, .host_coherent, .bulk, true);
        @memset(self.table_buf.hostSlice().?, 0);

        // 1. Allocate pinned host RAM slabs & stream all MXFP4 experts in one sequential pass over shards
        try self.loadAllFromSafetensors(model_dir, st_layer_ids, load_mtp);

        // 2. Carve remaining VRAM budget into 3.1875 MiB hot-expert cache slots (102 MiB slabs)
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

            // Partition hot VRAM slots evenly across all MoE layers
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

            // Bulk-populate initial VRAM hot slots via hardware DMA_COPY (batching per layer!)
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

    pub fn deinitChecked(self: *M5ExpertTierManager) !void {
        var had_err = false;
        if (self.slots.len > 0) {
            self.allocator.free(self.slots);
            self.slots = &.{};
        }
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
        if (self.table_buf.size > 0) {
            self.dev.freeBufferChecked(&self.table_buf) catch {
                had_err = true;
            };
        }
        if (had_err) return error.ExpertTierTeardownFailed;
    }

    pub fn deinit(self: *M5ExpertTierManager) void {
        self.deinitChecked() catch {};
    }

    pub fn tableGpuVa(self: *const M5ExpertTierManager, moe_layer: usize) u64 {
        return self.table_buf.gpu_va + @as(u64, moe_layer) * NUM_EXPERTS * @sizeOf(kabi.M5ExpertTierEntry);
    }

    pub fn tableHostSlice(self: *M5ExpertTierManager, moe_layer: usize) []kabi.M5ExpertTierEntry {
        const raw = self.table_buf.hostSlice().?;
        const all: [*]kabi.M5ExpertTierEntry = @ptrCast(@alignCast(raw.ptr));
        return all[moe_layer * NUM_EXPERTS .. (moe_layer + 1) * NUM_EXPERTS];
    }

    pub fn isResident(self: *const M5ExpertTierManager, moe_layer: usize, eid: u32) bool {
        if (eid >= NUM_EXPERTS) return false;
        return self.expert_slot[moe_layer][eid] >= 0;
    }

    pub fn hostExpertPtr(self: *const M5ExpertTierManager, moe_layer: usize, eid: u32) [*]const u8 {
        const slab_slice = self.host_slabs.items[moe_layer].hostSlice().?;
        return slab_slice.ptr + @as(usize, @intCast(@as(u64, eid) * EXP_TOTAL_BYTES));
    }

    pub fn resetRoutingHistory(self: *M5ExpertTierManager) void {
        self.step_clock = 0;
        for (0..self.num_layers) |l| {
            @memset(&self.hits[l], 0);
            @memset(&self.last_step[l], 0);
        }
    }

    /// Two-pass routing recorder + admission-gated hardware `DMA_COPY` promotion.
    /// Pass 1 stamps all selected experts (`hits`, `last_step`, `vram_hits`/`ram_hits`) BEFORE
    /// victim selection so a just-used hot expert in the same layer can NEVER be evicted.
    /// Pass 2 promotes cold candidates only when `cand_hits > victim_hits` (or an empty `.cold` slot exists),
    /// rolling the slot cleanly back to `.cold` if `copySync` fails.
    pub fn recordAndPromote(
        self: *M5ExpertTierManager,
        moe_layer: usize,
        chosen_experts: []const u32,
        max_promotes: u32,
    ) !u32 {
        self.step_clock +%= 1;
        if (self.step_clock == 0) self.step_clock = 1;
        const now = self.step_clock;
        const slot_count = self.layer_slot_count[moe_layer];
        const slot_start = self.layer_slot_start[moe_layer];

        var promoted: u32 = 0;
        const tbl = self.tableHostSlice(moe_layer);

        // Pass 1: record all selected experts BEFORE any eviction
        var cold_cands: [16]u32 = undefined;
        var cold_cnt: usize = 0;
        for (chosen_experts) |eid| {
            if (eid >= NUM_EXPERTS) continue;
            self.hits[moe_layer][eid] +|= 1;
            self.last_step[moe_layer][eid] = now;
            if (self.expert_slot[moe_layer][eid] >= 0) {
                self.stats.vram_hits += 1;
            } else {
                self.stats.ram_hits += 1;
                if (cold_cnt < cold_cands.len) {
                    cold_cands[cold_cnt] = eid;
                    cold_cnt += 1;
                }
            }
        }
        if (slot_count == 0 or max_promotes == 0 or cold_cnt == 0) return 0;

        // Pass 2: admission-gated promotion into empty `.cold` slot or strictly colder `.resident` victim
        for (cold_cands[0..cold_cnt]) |eid| {
            if (promoted >= max_promotes) break;
            if (self.expert_slot[moe_layer][eid] >= 0) continue; // duplicate in chosen_experts
            const cand_hits = self.hits[moe_layer][eid];
            if (cand_hits < 2) continue;

            var victim_idx: ?u32 = null;
            var best_hits: u32 = std.math.maxInt(u32);
            var best_last: u64 = std.math.maxInt(u64);
            for (slot_start .. slot_start + slot_count) |si| {
                const sl = &self.slots[si];
                if (sl.state == .cold) {
                    victim_idx = @intCast(si);
                    best_hits = 0;
                    break;
                }
                if (sl.state != .resident) continue;
                const oe = sl.owner_expert;
                if (oe < NUM_EXPERTS and self.last_step[moe_layer][oe] == now) continue;
                const oh = if (oe < NUM_EXPERTS) self.hits[moe_layer][oe] else 0;
                const ol = if (oe < NUM_EXPERTS) self.last_step[moe_layer][oe] else 0;
                if (oh < best_hits or (oh == best_hits and ol < best_last)) {
                    best_hits = oh;
                    best_last = ol;
                    victim_idx = @intCast(si);
                }
            }
            const vsi = victim_idx orelse continue;
            const sl = &self.slots[vsi];
            // Admission gate: never churn a resident expert with >= hits than candidate!
            if (sl.state == .resident and cand_hits <= best_hits) continue;

            const old_eid = sl.owner_expert;
            if (sl.state == .resident and old_eid < NUM_EXPERTS) {
                sl.state = .retiring;
                const host_va = self.host_slabs.items[moe_layer].gpu_va + @as(u64, old_eid) * EXP_TOTAL_BYTES;
                tbl[old_eid] = makeEntry(host_va, false);
                self.expert_slot[moe_layer][old_eid] = -1;
                self.hits[moe_layer][old_eid] >>= 1;
                sl.owner_expert = 0xFFFF;
                sl.owner_layer = 0xFFFF;
                hal.nv_memory.cpuStoreFence();
            }

            // Cold -> Loading -> Resident via hardware Copy Engine DMA_COPY
            sl.state = .loading;
            self.dev.copySync(
                &self.vram_slabs.items[sl.slab_idx],
                sl.slab_off,
                &self.host_slabs.items[moe_layer],
                @as(u64, eid) * EXP_TOTAL_BYTES,
                EXP_TOTAL_BYTES,
                COPY_TIMEOUT_NS,
            ) catch |err| {
                // Keep slot quarantined if DMA retirement is uncertain; otherwise return to `.cold`
                if (!self.dev.isDeviceFaulted()) {
                    sl.state = .cold;
                    sl.owner_expert = 0xFFFF;
                    sl.owner_layer = 0xFFFF;
                }
                return err;
            };
            sl.owner_layer = @intCast(moe_layer);
            sl.owner_expert = @intCast(eid);
            sl.state = .resident;
            self.expert_slot[moe_layer][eid] = @intCast(vsi);
            tbl[eid] = makeEntry(sl.gpu_va, true);
            hal.nv_memory.cpuStoreFence();

            self.stats.dma_promotions += 1;
            promoted += 1;
        }
        return promoted;
    }

    fn loadAllFromSafetensors(
        self: *M5ExpertTierManager,
        model_dir: []const u8,
        st_layer_ids: []const u32,
        load_mtp: bool,
    ) !void {
        const layer_slab_bytes: u64 = @as(u64, NUM_EXPERTS) * EXP_TOTAL_BYTES; // 1,632 MiB
        try self.host_slabs.ensureTotalCapacity(self.allocator, self.num_layers);

        for (0..self.num_layers) |l| {
            const slab = try self.dev.allocBuffer(layer_slab_bytes, .host_coherent, .bulk, true);
            self.host_slabs.appendAssumeCapacity(slab);
            self.stats.host_bytes += layer_slab_bytes;

            // Default all 512 entries to host RAM pointers
            const tbl = self.tableHostSlice(l);
            for (0..NUM_EXPERTS) |e| {
                tbl[e] = makeEntry(slab.gpu_va + @as(u64, e) * EXP_TOTAL_BYTES, false);
            }
        }

        // Build fast lookup table: safetensors layer id (0..71) -> moe_layer_idx (0..27)
        var st_to_moe: [80]i8 = [_]i8{-1} ** 80;
        for (st_layer_ids, 0..) |st_id, moe_idx| {
            if (st_id < st_to_moe.len) st_to_moe[st_id] = @intCast(moe_idx);
        }

        // Discover shards from consolidated.safetensors.index.json
        const idx_path = try std.fmt.allocPrint(self.allocator, "{s}/consolidated.safetensors.index.json", .{model_dir});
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

        // Track exact 4-part bitmask per (moe_layer, expert) to catch duplicates and missing parts!
        const part_masks = try self.allocator.alloc(u8, self.num_layers * NUM_EXPERTS);
        defer self.allocator.free(part_masks);
        @memset(part_masks, 0);
        var loaded_parts: usize = 0;
        const expected_parts: usize = self.num_layers * NUM_EXPERTS * 4;

        for (shard_names.items) |sname| {
            const full = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ model_dir, sname });
            defer self.allocator.free(full);

            var sf = try safetensors.SafetensorsFile.open(self.allocator, full);
            defer sf.deinit();

            for (sf.tensors) |t| {
                // Match: "layers.<L>.experts.<E>.w{1,2}.weight{_scale}"
                // or (if load_mtp): "mtp_layers.0.experts.<E>.w{1,2}.weight{_scale}"
                var moe_l: usize = 0;
                var rest: []const u8 = "";
                if (std.mem.startsWith(u8, t.name, "layers.")) {
                    const after_layers = t.name["layers.".len..];
                    const dot1 = std.mem.indexOfScalar(u8, after_layers, '.') orelse continue;
                    const st_l = std.fmt.parseInt(u32, after_layers[0..dot1], 10) catch continue;
                    if (st_l >= st_to_moe.len or st_to_moe[st_l] < 0) continue;
                    moe_l = @intCast(st_to_moe[st_l]);
                    rest = after_layers[dot1 + 1 ..];
                } else if (load_mtp and std.mem.startsWith(u8, t.name, "mtp_layers.0.")) {
                    moe_l = st_layer_ids.len;
                    rest = t.name["mtp_layers.0.".len..];
                } else {
                    continue;
                }

                if (!std.mem.startsWith(u8, rest, "experts.")) continue;
                const after_exp = rest["experts.".len..];
                const dot2 = std.mem.indexOfScalar(u8, after_exp, '.') orelse continue;
                const eid = std.fmt.parseInt(usize, after_exp[0..dot2], 10) catch continue;
                if (eid >= NUM_EXPERTS) continue;
                const leaf = after_exp[dot2 + 1 ..];

                var sub_off: u64 = 0;
                var exp_len: u64 = 0;
                var part_bit: u8 = 0;
                if (std.mem.eql(u8, leaf, "w1.weight")) {
                    sub_off = kabi.M5_EXP_OFF_W1;
                    exp_len = EXP_W1_BYTES;
                    part_bit = 1;
                } else if (std.mem.eql(u8, leaf, "w1.weight_scale")) {
                    sub_off = kabi.M5_EXP_OFF_W1S;
                    exp_len = EXP_W1S_BYTES;
                    part_bit = 2;
                } else if (std.mem.eql(u8, leaf, "w2.weight")) {
                    sub_off = kabi.M5_EXP_OFF_W2;
                    exp_len = EXP_W2_BYTES;
                    part_bit = 4;
                } else if (std.mem.eql(u8, leaf, "w2.weight_scale")) {
                    sub_off = kabi.M5_EXP_OFF_W2S;
                    exp_len = EXP_W2S_BYTES;
                    part_bit = 8;
                } else {
                    continue;
                }

                const mask_idx = moe_l * NUM_EXPERTS + eid;
                if ((part_masks[mask_idx] & part_bit) != 0) return error.DuplicateExpertTensor;
                part_masks[mask_idx] |= part_bit;

                const src = sf.tensorBytes(t);
                if (src.len != exp_len) return error.InvalidExpertTensorSize;

                const dst_base = self.host_slabs.items[moe_l].hostSlice().?;
                const dst_off: usize = @intCast(@as(u64, eid) * EXP_TOTAL_BYTES + sub_off);
                @memcpy(dst_base[dst_off .. dst_off + src.len], src);
                sf.releaseTensorPages(t);
                loaded_parts += 1;
            }
        }

        hal.nv_memory.cpuStoreFence();
        if (loaded_parts != expected_parts) {
            std.debug.print("M5ExpertTierManager: loaded {d}/{d} MXFP4 expert parts\n", .{ loaded_parts, expected_parts });
            return error.IncompleteMxfp4Experts;
        }
    }
};
