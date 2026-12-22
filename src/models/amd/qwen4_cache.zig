//! Bare-Metal AMD RDNA 4 (`gfx1200`) Qwen4-35B-A3B Hot-Pool Promotions, Prefix Snapshots & KV Archive.

const std = @import("std");
const linux = std.os.linux;
const kfd = @import("../../hal/amd/kfd.zig");
const capabilities = @import("../../hal/capabilities.zig");
const kabi = @import("../../kernels/abi.zig");
const kv_archive = @import("../kv_archive.zig");
const qwen4_nv = @import("../qwen4_nv.zig");
const qw = @import("qwen4_weights.zig");
const q4_mod = @import("../qwen4_amd.zig");

const Qwen4Amd = q4_mod.Qwen4Amd;
const makeExpertTierEntry = qw.makeExpertTierEntry;

const HC_DIM = qw.HC_DIM;
const GDN_NV = qw.GDN_NV;
const GDN_DK = qw.GDN_DK;
const GDN_DV = qw.GDN_DV;
const ATTN_NKV = qw.ATTN_NKV;
const ATTN_HD = qw.ATTN_HD;
const NUM_EXPERTS = qw.NUM_EXPERTS;
const MAX_TIER_LAYERS = qw.MAX_TIER_LAYERS;
const TOP_K = qw.TOP_K;
const EOS_TOKEN_ID = qw.EOS_TOKEN_ID;
const MAX_BATCH = qw.MAX_BATCH;
const EXP_W_BYTES = qw.EXP_W_BYTES;
const EXP_SB_BYTES = qw.EXP_SB_BYTES;
const EXP_ONE_PROJ_BYTES = qw.EXP_ONE_PROJ_BYTES;
const EXP_TOTAL_BYTES = qw.EXP_TOTAL_BYTES;

pub fn hotPoolTableHost(self: *Qwen4Amd, layer_slot: usize) ?[*]kabi.AmdExpertTierEntry {
    if (layer_slot < self.layers.len) return self.layers[layer_slot].expert_table_host;
    if (layer_slot == self.layers.len) {
        if (self.mtp) |mtp| return mtp.layer.expert_table_host;
    }
    return null;
}

pub fn zeroPrefillHist(self: *Qwen4Amd) void {
    if (!self.store.hot_pool.enabled) return;
    const io_base = self.io_buf.host_ptr orelse return;
    const hist_bytes: usize = MAX_TIER_LAYERS * NUM_EXPERTS * 4;
    @memset(io_base[@intCast(self.io_layout.layer_exp_hist)..][0..hist_bytes], 0);
    capabilities.cpuStoreFence();
}

/// Promote cold expert `eid` into `layer_slot`'s lowest-score resident ReBAR VRAM hot slot.
/// Caller MUST ensure GPU queue is idle and issue `sfence` after a batch of promotions!
pub fn promoteInLayerIdle(self: *Qwen4Amd, layer_slot: usize, eid: u32, min_margin: u32) bool {
    var hp = &self.store.hot_pool;
    if (!hp.enabled or layer_slot >= hp.num_layers or eid >= NUM_EXPERTS) return false;
    if (hp.expert_slot[layer_slot][eid] >= 0) return false;
    const cnt = hp.layer_slot_count[layer_slot];
    if (cnt == 0) return false;
    const tbl = hotPoolTableHost(self, layer_slot) orelse return false;
    const src_gtt = hp.gtt_host[layer_slot][eid] orelse return false;

    const start = hp.layer_slot_start[layer_slot];
    const cand_score = hp.scores[layer_slot][eid];
    var best_slot: u32 = start;
    var best_score: u32 = std.math.maxInt(u32);
    var best_step: u32 = std.math.maxInt(u32);
    var victim_eid: u16 = 0xFFFF;
    for (start..start + cnt) |s_idx_u| {
        const s_idx: u32 = @intCast(s_idx_u);
        const oe = hp.slots[s_idx].owner_expert;
        if (oe >= NUM_EXPERTS) {
            best_slot = s_idx;
            best_score = 0;
            victim_eid = 0xFFFF;
            break;
        }
        const sc = hp.scores[layer_slot][oe];
        const ls = hp.last_step[layer_slot][oe];
        if (sc < best_score or (sc == best_score and ls < best_step)) {
            best_score = sc;
            best_step = ls;
            best_slot = s_idx;
            victim_eid = oe;
        }
    }
    if (victim_eid < NUM_EXPERTS and cand_score < best_score +| min_margin) return false;

    // 1. Evict victim back to its immutable GTT backing (O(1) pointer flip, zero copy!)
    if (victim_eid < NUM_EXPERTS) {
        const gtt_va = hp.gtt_va[layer_slot][victim_eid];
        if (gtt_va == 0) return false;
        tbl[victim_eid] = makeExpertTierEntry(gtt_va, false);
        hp.expert_slot[layer_slot][victim_eid] = -1;
    }
    // 2. Copy promoted expert into fixed ReBAR VRAM slot & publish VRAM entry
    const dst_sl = &hp.slots[best_slot];
    const dst_ptr = dst_sl.host_ptr orelse return false;
    @memcpy(dst_ptr[0..EXP_TOTAL_BYTES], src_gtt[0..EXP_TOTAL_BYTES]);
    dst_sl.owner_expert = @intCast(eid);
    hp.expert_slot[layer_slot][eid] = @intCast(best_slot);
    tbl[eid] = makeExpertTierEntry(dst_sl.gpu_va, true);
    hp.promotions += 1;
    return true;
}

pub fn applyPrefillHistPromotions(self: *Qwen4Amd, max_promos: u32) void {
    var hp = &self.store.hot_pool;
    if (!hp.enabled) return;
    const io_base = self.io_buf.host_ptr orelse return;
    capabilities.cpuLoadFence();
    const hist: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.layer_exp_hist))));

    hp.step_clock +%= 1;
    const n_layers = @min(self.layers.len, hp.num_layers);
    for (0..n_layers) |l| {
        const row = hist + l * NUM_EXPERTS;
        for (0..NUM_EXPERTS) |e| {
            const c = row[e];
            if (c > 0) {
                hp.scores[l][e] = @min(hp.scores[l][e] +| (c *| 4), 1_000_000);
                hp.last_step[l][e] = hp.step_clock;
            }
        }
    }

    // Round-robin top-scoring cold promotions across all layers so every layer warms evenly!
    // Only promote experts seen >= 2 times in prefill (`score >= 8`) to avoid copying 1-hit noise.
    var total_promos: u32 = 0;
    const per_layer_cap: u32 = @max(1, max_promos / @as(u32, @intCast(@max(1, n_layers))));
    for (0..n_layers) |l| {
        var lp: u32 = 0;
        while (lp < per_layer_cap and total_promos < max_promos) : (lp += 1) {
            var best_e: ?u32 = null;
            var best_sc: u32 = 7; // require score >= 8 (seen >= 2 times in prefill)
            for (0..NUM_EXPERTS) |e| {
                if (hp.expert_slot[l][e] >= 0) continue;
                const sc = hp.scores[l][e];
                if (sc > best_sc) {
                    best_sc = sc;
                    best_e = @intCast(e);
                }
            }
            const cand = best_e orelse break;
            if (!promoteInLayerIdle(self, l, cand, 4)) break;
            total_promos += 1;
        }
    }
    hp.prefill_promotions += total_promos;
    if (total_promos > 0) capabilities.cpuStoreFence();
}

pub fn updateDecodeHotPool(self: *Qwen4Amd, S: u32, include_mtp: bool) void {
    var hp = &self.store.hot_pool;
    if (!hp.enabled) return;
    const io_base = self.io_buf.host_ptr orelse return;
    const top8_base: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.layer_top8_idx))));

    hp.step_clock +%= 1;
    // Exponential decay every 64 steps so residency adapts cleanly across topic shifts!
    if ((hp.step_clock & 63) == 0) {
        for (0..hp.num_layers) |l| {
            for (0..NUM_EXPERTS) |e| hp.scores[l][e] >>= 1;
        }
    }

    const n_layers = @min(self.layers.len + (if (include_mtp and self.mtp != null) @as(usize, 1) else 0), hp.num_layers);
    const MAX_PROMOS_PER_STEP: u32 = 2;
    var promos: u32 = 0;
    var ts0: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts0);
    const t0_ns: u64 = @as(u64, @intCast(ts0.sec)) * 1_000_000_000 + @as(u64, @intCast(ts0.nsec));

    for (0..n_layers) |l| {
        const is_mtp_layer = (l == self.layers.len);
        const n_ids: usize = if (is_mtp_layer) TOP_K else @as(usize, S) * TOP_K;
        const row = top8_base + l * (2 * TOP_K);
        for (0..n_ids) |k| {
            const e = row[k];
            if (e >= NUM_EXPERTS) continue;
            const resident = hp.expert_slot[l][e] >= 0;
            if (resident) {
                hp.vram_hits += 1;
            } else {
                hp.gtt_hits += 1;
            }
            hp.scores[l][e] = @min(hp.scores[l][e] +| 2, 1_000_000);
            hp.last_step[l][e] = hp.step_clock;
            // Hysteresis: require at least 2 observations (score >= 4) and margin >= 4 over victim!
            if (!resident and promos < MAX_PROMOS_PER_STEP and hp.scores[l][e] >= 4) {
                if (promoteInLayerIdle(self, l, e, 4)) {
                    promos += 1;
                }
            }
        }
    }
    if (promos > 0) {
        capabilities.cpuStoreFence();
        var ts1: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts1);
        const t1_ns: u64 = @as(u64, @intCast(ts1.sec)) * 1_000_000_000 + @as(u64, @intCast(ts1.nsec));
        hp.decode_promo_ns += t1_ns -| t0_ns;
    }
}

/// Read the last layer's top-8 routed expert indices (from coherent io_buf for S<=2 decode).
pub fn readLastTop8(self: *const Qwen4Amd, out: *[TOP_K]u32) !void {
    const io_base = self.io_buf.host_ptr orelse return error.HostMappingMissing;
    capabilities.cpuLoadFence();
    const last_slot: usize = if (self.layers.len > 0) self.layers.len - 1 else 0;
    const src: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.layer_top8_idx)) + last_slot * 2 * TOP_K * 4));
    for (0..TOP_K) |k| out[k] = src[k];
}

/// Live zero-recompile tier relocation of a single expert (`GTT <-> VRAM`).
/// Updates the 128-byte `AmdExpertTierEntry` in-place while reusing the SAME compiled `AmdReplayGraph`!
pub fn relocateExpertTier(self: *Qwen4Amd, layer_slot: usize, expert_id: u32, to_vram: bool) !void {
    if (layer_slot >= self.layers.len or expert_id >= NUM_EXPERTS) return error.InvalidArgument;
    if (!self.dev.queue.isIdle()) return error.QueueNotIdle;
    const tbl = self.layers[layer_slot].expert_table_host orelse return error.HostMappingMissing;
    const old = tbl[expert_id];
    if ((old.flags & 1) == (if (to_vram) @as(u64, 1) else @as(u64, 0))) return;

    // Locate old host slice (and check if it came from a previous reloc_buf we can reclaim!)
    var old_reloc_idx: ?usize = null;
    const old_host: [*]const u8 = blk: {
        const slabs = if ((old.flags & 1) != 0) self.store.vram_slabs.items else self.store.gtt_slabs.items;
        for (slabs) |slab| {
            if (old.gw >= slab.gpu_va and old.gw + EXP_TOTAL_BYTES <= slab.gpu_va + slab.size) {
                const off: usize = @intCast(old.gw - slab.gpu_va);
                break :blk slab.host_ptr.? + off;
            }
        }
        for (self.reloc_bufs.items, 0..) |rb, ri| {
            if (old.gw >= rb.gpu_va and old.gw + EXP_TOTAL_BYTES <= rb.gpu_va + rb.size) {
                old_reloc_idx = ri;
                const off: usize = @intCast(old.gw - rb.gpu_va);
                break :blk rb.host_ptr.? + off;
            }
        }
        return error.ExpertBufferNotFound;
    };

    // Fast zero-alloc return: if moving back to the expert's original immutable weight slab, reuse it!
    if (self.layers[layer_slot].orig_expert_table) |orig_tbl| {
        const orig = orig_tbl[expert_id];
        if ((orig.flags & 1) == (if (to_vram) @as(u64, 1) else @as(u64, 0))) {
            capabilities.cpuStoreFence();
            tbl[expert_id] = orig;
            capabilities.cpuStoreFence();
            if (old_reloc_idx) |ri| {
                const was_vram = self.reloc_bufs.items[ri].is_vram;
                const old_sz = self.reloc_bufs.items[ri].size;
                if (self.dev.freeMemChecked(&self.reloc_bufs.items[ri])) |_| {
                    if (was_vram) self.reloc_vram_bytes -|= old_sz;
                    _ = self.reloc_bufs.swapRemove(ri);
                } else |_| {}
            }
            if (to_vram) {
                self.store.vram_experts += 1;
                self.store.gtt_experts -|= 1;
            } else {
                self.store.gtt_experts += 1;
                self.store.vram_experts -|= 1;
            }
            return;
        }
    }

    // Enforce VRAM budget strictly BEFORE allocating a promoted expert buffer!
    if (to_vram) {
        const need_sz = std.mem.alignForward(u64, EXP_TOTAL_BYTES, 4096);
        const used_vram = std.math.add(u64, self.store.vram_alloc_bytes, self.reloc_vram_bytes) catch return error.VramBudgetExceeded;
        const next_vram = std.math.add(u64, used_vram, need_sz) catch return error.VramBudgetExceeded;
        if (!self.dev.node.vram_public or next_vram > self.store.vram_budget_bytes) {
            return error.VramBudgetExceeded;
        }
    }

    // Reserve tracking slot BEFORE allocating GPU memory so post-publish OOM is impossible!
    try self.reloc_bufs.ensureUnusedCapacity(self.allocator, 1);

    var new_mem = if (to_vram)
        try self.dev.allocVram(EXP_TOTAL_BYTES, false, true)
    else
        try self.dev.allocHostCached(EXP_TOTAL_BYTES);
    var new_published = false;
    errdefer if (!new_published) self.dev.freeMem(&new_mem);
    const new_hp = new_mem.host_ptr orelse return error.HostMappingMissing;
    @memcpy(new_hp[0..EXP_TOTAL_BYTES], old_host[0..EXP_TOTAL_BYTES]);

    const va = new_mem.gpu_va;
    const gw_va = va;
    const gs_va = gw_va + EXP_W_BYTES;
    const gb_va = gs_va + EXP_SB_BYTES;
    const uw_va = gb_va + EXP_SB_BYTES;
    const us_va = uw_va + EXP_W_BYTES;
    const ub_va = us_va + EXP_SB_BYTES;
    const dw_va = ub_va + EXP_SB_BYTES;
    const ds_va = dw_va + EXP_W_BYTES;
    const db_va = ds_va + EXP_SB_BYTES;

    capabilities.cpuStoreFence();
    tbl[expert_id] = .{
        .gw = gw_va,
        .gs = gs_va,
        .gb = gb_va,
        .uw = uw_va,
        .us = us_va,
        .ub = ub_va,
        .flags = if (to_vram) 1 else 0,
        .dw = dw_va,
        .ds = ds_va,
        .db = db_va,
    };
    capabilities.cpuStoreFence();
    new_published = true;

    if (new_mem.is_vram) self.reloc_vram_bytes += new_mem.size;

    // Reclaim previous relocated buffer (queue is idle!) — mutate in-place so partial UNMAP progress is retained on FREE failure!
    if (old_reloc_idx) |ri| {
        const was_vram = self.reloc_bufs.items[ri].is_vram;
        const old_sz = self.reloc_bufs.items[ri].size;
        if (self.dev.freeMemChecked(&self.reloc_bufs.items[ri])) |_| {
            if (was_vram) self.reloc_vram_bytes -|= old_sz;
            self.reloc_bufs.items[ri] = new_mem;
        } else |_| {
            self.reloc_bufs.appendAssumeCapacity(new_mem);
        }
    } else {
        self.reloc_bufs.appendAssumeCapacity(new_mem);
    }
    if (to_vram) {
        self.store.vram_experts += 1;
        self.store.gtt_experts -|= 1;
    } else {
        self.store.gtt_experts += 1;
        self.store.vram_experts -|= 1;
    }
}

pub fn scrubSessionMemoryChecked(self: *Qwen4Amd) !void {
    self.poisoned = true;
    if (self.dev.queue.hasStickyFault() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
    const gdn_s = self.gdn_state_buf.slice() orelse return error.HostMappingMissing;
    const gdn_c = self.gdn_conv_buf.slice() orelse return error.HostMappingMissing;
    const kv_s = self.attn_kv_buf.slice() orelse return error.HostMappingMissing;
    const sc_s = self.scratch_buf.slice() orelse return error.HostMappingMissing;
    const io_s = self.io_buf.slice() orelse return error.HostMappingMissing;
    @memset(gdn_s, 0);
    @memset(gdn_c, 0);
    @memset(kv_s, 0);
    @memset(sc_s, 0);
    if (self.gdn_conv_hist_buf.slice()) |s| @memset(s, 0);
    if (self.gdn_spec_buf.slice()) |s| @memset(s, 0);
    if (self.mtp_kv_buf.slice()) |s| @memset(s, 0);
    clearKvArchive(self);
    std.crypto.secureZero(u8, io_s);
    if (self.logits_host_stg.len > 0) std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.logits_host_stg));
    capabilities.cpuStoreFence();
    self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
    self.ple_tok_hist = [_]u32{EOS_TOKEN_ID} ** (2 + MAX_BATCH);
    self.pos = 0;
    self.mtp_pos = 0;
    self.gdn_state_buf_idx = 0;
    self.mtp_verify_pending = false;
    self.mtp_ready = false;
    self.mtp_redraft_ready = false;
    bumpKvGen(self);
    self.logits_valid = false;
    self.cand_delta = 0.0;
    self.poisoned = false;
}

pub inline fn bumpKvGen(self: *Qwen4Amd) void {
    self.kv_gen +%= 1;
    if (self.kv_gen == 0) self.kv_gen = 1;
}

pub const AmdKvArchiveEntry = struct {
    snap: qwen4_nv.Qwen4Nv.PrefixSnapshot,
    session_tag: u64,
    last_used_seq: u64,
    trunk_pos: u32,
    mtp_pos: u32,
    host_kv: []u8,
};

const KV_ARCHIVE_HOST_BUDGET: u64 = 4096 * 1024 * 1024;

pub fn capturePrefixSnapshot(self: *Qwen4Amd, allocator: std.mem.Allocator, prefix_tokens: []const u32, mtp_observed: bool) !qwen4_nv.Qwen4Nv.PrefixSnapshot {
    if (self.poisoned) return error.ModelPoisoned;
    if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
    if (self.mtp_verify_pending) return error.MtpVerifyPending;
    if (prefix_tokens.len != self.pos or self.pos > self.max_ctx) return error.InvalidSnapshot;
    capabilities.cpuLoadFence();

    const toks = try allocator.dupe(u32, prefix_tokens);
    errdefer {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(toks));
        allocator.free(toks);
    }

    const ple_len: usize = 9 * HC_DIM * 2;
    const gdn_conv_len: usize = @intCast(self.gdn_conv_buf.size);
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

    const sc_hp = self.scratch_buf.host_ptr orelse return error.HostMappingMissing;
    const ple_off: usize = @intCast(self.sl.ple_conv_state);
    const tail_off: usize = @intCast(self.sl.mtp_prev_tail);
    const bank_off: usize = @intCast(@as(u64, self.gdn_state_buf_idx) * self.gdn_state_bank_stride);
    @memcpy(ple_buf, sc_hp[ple_off .. ple_off + ple_len]);
    @memcpy(conv_buf, self.gdn_conv_buf.slice().?[0..gdn_conv_len]);
    @memcpy(st_buf, self.gdn_state_buf.slice().?[bank_off .. bank_off + gdn_st_len]);
    @memcpy(tail_buf, sc_hp[tail_off .. tail_off + tail_len]);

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

pub fn restorePrefixSnapshot(self: *Qwen4Amd, snap: *const qwen4_nv.Qwen4Nv.PrefixSnapshot) !void {
    if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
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
        snap.gdn_conv_slab.len != self.gdn_conv_buf.size or
        snap.gdn_state_bank.len != gdn_st_len or
        snap.mtp_prev_tail.len != tail_len)
    {
        return error.InvalidSnapshot;
    }
    const sc_hp = self.scratch_buf.host_ptr orelse return error.HostMappingMissing;
    self.poisoned = true;
    const ple_off: usize = @intCast(self.sl.ple_conv_state);
    const tail_off: usize = @intCast(self.sl.mtp_prev_tail);
    const bank_off: usize = @intCast(@as(u64, snap.gdn_state_buf_idx) * self.gdn_state_bank_stride);
    @memcpy(sc_hp[ple_off .. ple_off + ple_len], snap.ple_conv_state);
    @memcpy(self.gdn_conv_buf.slice().?, snap.gdn_conv_slab);
    @memcpy(self.gdn_state_buf.slice().?[bank_off .. bank_off + gdn_st_len], snap.gdn_state_bank);
    @memcpy(sc_hp[tail_off .. tail_off + tail_len], snap.mtp_prev_tail);
    capabilities.cpuStoreFence();
    self.pos = snap.pos;
    self.mtp_pos = snap.mtp_pos;
    self.mtp_ready = snap.mtp_ready and self.mtp != null;
    self.mtp_redraft_ready = false;
    self.gdn_state_buf_idx = snap.gdn_state_buf_idx;
    self.ple_prev_toks = snap.ple_prev_toks;
    self.mtp_verify_pending = false;
    self.logits_valid = false;
    self.poisoned = false;
}

pub fn freeArchiveEntry(self: *Qwen4Amd, entry: *AmdKvArchiveEntry) void {
    const sz: u64 = entry.host_kv.len;
    std.crypto.secureZero(u8, entry.host_kv);
    self.allocator.free(entry.host_kv);
    self.kv_archive_host_used -|= sz;
    entry.snap.deinit(self.allocator);
}

pub fn clearKvArchive(self: *Qwen4Amd) void {
    for (&self.kv_archive) |*slot_opt| {
        if (slot_opt.*) |*entry| {
            freeArchiveEntry(self, entry);
            slot_opt.* = null;
        }
    }
}

pub fn archiveSlotViews(self: *const Qwen4Amd) [kv_archive.MAX_SLOTS]?kv_archive.SlotView {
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
    self: *const Qwen4Amd,
    prompt_ids: []const u32,
    require_mtp: bool,
    session_tag: u64,
) ?kv_archive.ArchiveMatch {
    if (self.kv_archive_slots == 0) return null;
    const views = archiveSlotViews(
        self,
    );
    const idx = kv_archive.findBestMatch(views[0..self.kv_archive_slots], prompt_ids, require_mtp, session_tag) orelse return null;
    const e = self.kv_archive[idx] orelse return null;
    return .{ .slot = idx, .len = e.snap.tokens.len };
}

pub fn archiveLiveSnapshot(
    self: *Qwen4Amd,
    snap: *const qwen4_nv.Qwen4Nv.PrefixSnapshot,
    session_tag: u64,
    pinned_slot: ?usize,
) !bool {
    if (self.kv_archive_slots == 0) return false;
    if (self.poisoned or self.isDeviceFaulted() or !self.dev.queue.isIdle()) return false;
    if (snap.model_tag != @intFromPtr(self) or snap.kv_gen != self.kv_gen) return false;
    if (snap.tokens.len < kv_archive.MIN_ARCHIVE_TOKENS or snap.tokens.len != snap.pos or snap.pos > self.max_ctx) return false;

    const views = archiveSlotViews(
        self,
    );
    const target = kv_archive.chooseArchiveSlot(views[0..self.kv_archive_slots], self.kv_archive_slots, snap.tokens, pinned_slot) orelse return false;

    const mtp_rows: u32 = if (self.mtp_kv_buf.allocated and snap.mtp_ready and snap.mtp_pos > 0 and snap.mtp_pos <= self.max_ctx)
        snap.mtp_pos
    else
        0;
    var spans: [kv_archive.MAX_SPANS]kv_archive.SpanCopy = undefined;
    const layout = try kv_archive.buildCompactSpans(&spans, self.attn_caches.len, ATTN_NKV, ATTN_HD, self.max_ctx, snap.pos, mtp_rows, true);

    const kv_src = self.attn_kv_buf.slice() orelse return error.HostMappingMissing;
    const mtp_src = if (mtp_rows > 0) (self.mtp_kv_buf.slice() orelse return error.HostMappingMissing) else &[_]u8{};

    var reclaim_host: u64 = 0;
    if (self.kv_archive[target]) |*old| reclaim_host = old.host_kv.len;
    if ((self.kv_archive_host_used -| reclaim_host) + layout.total_bytes > KV_ARCHIVE_HOST_BUDGET) return false;

    var cloned_snap = try snap.clone(self.allocator);
    errdefer cloned_snap.deinit(self.allocator);

    if (self.kv_archive[target]) |*old| {
        freeArchiveEntry(self, old);
        self.kv_archive[target] = null;
    }

    const hbuf = try self.allocator.alloc(u8, @intCast(layout.total_bytes));
    errdefer {
        std.crypto.secureZero(u8, hbuf);
        self.allocator.free(hbuf);
    }

    capabilities.cpuLoadFence();
    for (spans[0..layout.count]) |sp| {
        const src = if (sp.is_mtp) mtp_src else kv_src;
        const s_off: usize = @intCast(sp.slab_off);
        const a_off: usize = @intCast(sp.arch_off);
        const len: usize = @intCast(sp.len);
        if (s_off + len > src.len or a_off + len > hbuf.len) return error.InvalidArchiveBounds;
        @memcpy(hbuf[a_off .. a_off + len], src[s_off .. s_off + len]);
    }

    self.kv_archive_host_used += layout.total_bytes;
    self.kv_archive_seq +%= 1;
    self.kv_archive[target] = .{
        .snap = cloned_snap,
        .session_tag = session_tag,
        .last_used_seq = self.kv_archive_seq,
        .trunk_pos = snap.pos,
        .mtp_pos = mtp_rows,
        .host_kv = hbuf,
    };
    return true;
}

pub fn restoreFromKvArchive(self: *Qwen4Amd, slot: usize) !kv_archive.RestoreInfo {
    if (slot >= self.kv_archive_slots) return error.InvalidSnapshot;
    if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
    const entry = &(self.kv_archive[slot] orelse return error.InvalidSnapshot);
    if (entry.trunk_pos != entry.snap.pos or entry.trunk_pos > self.max_ctx) return error.InvalidSnapshot;

    var ts0: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts0);
    const t0_ns: u64 = @as(u64, @intCast(ts0.sec)) * 1_000_000_000 + @as(u64, @intCast(ts0.nsec));

    var spans: [kv_archive.MAX_SPANS]kv_archive.SpanCopy = undefined;
    const layout = try kv_archive.buildCompactSpans(&spans, self.attn_caches.len, ATTN_NKV, ATTN_HD, self.max_ctx, entry.trunk_pos, entry.mtp_pos, true);
    if (entry.host_kv.len < layout.total_bytes) return error.InvalidSnapshot;

    const kv_dst = self.attn_kv_buf.slice() orelse return error.HostMappingMissing;
    var empty_dst = [_]u8{};
    const mtp_dst: []u8 = if (entry.mtp_pos > 0) (self.mtp_kv_buf.slice() orelse return error.HostMappingMissing) else &empty_dst;
    const sc_hp = self.scratch_buf.host_ptr orelse return error.HostMappingMissing;

    self.poisoned = true;
    for (spans[0..layout.count]) |sp| {
        const dst = if (sp.is_mtp) mtp_dst else kv_dst;
        const s_off: usize = @intCast(sp.slab_off);
        const a_off: usize = @intCast(sp.arch_off);
        const len: usize = @intCast(sp.len);
        if (s_off + len > dst.len or a_off + len > entry.host_kv.len) return error.InvalidSnapshot;
        @memcpy(dst[s_off .. s_off + len], entry.host_kv[a_off .. a_off + len]);
    }

    const snap = &entry.snap;
    const ple_len: usize = 9 * HC_DIM * 2;
    const tail_len: usize = HC_DIM * 2;
    const ple_off: usize = @intCast(self.sl.ple_conv_state);
    const tail_off: usize = @intCast(self.sl.mtp_prev_tail);
    const bank_off: usize = @intCast(@as(u64, snap.gdn_state_buf_idx) * self.gdn_state_bank_stride);
    const gdn_st_len: usize = @intCast(self.gdn_state_bank_stride);
    @memcpy(sc_hp[ple_off .. ple_off + ple_len], snap.ple_conv_state);
    @memcpy(self.gdn_conv_buf.slice().?, snap.gdn_conv_slab);
    @memcpy(self.gdn_state_buf.slice().?[bank_off .. bank_off + gdn_st_len], snap.gdn_state_bank);
    @memcpy(sc_hp[tail_off .. tail_off + tail_len], snap.mtp_prev_tail);
    capabilities.cpuStoreFence();

    self.pos = snap.pos;
    self.mtp_pos = snap.mtp_pos;
    self.mtp_ready = snap.mtp_ready and self.mtp != null and entry.mtp_pos == snap.mtp_pos;
    self.mtp_redraft_ready = false;
    self.gdn_state_buf_idx = snap.gdn_state_buf_idx;
    self.ple_prev_toks = snap.ple_prev_toks;
    self.mtp_verify_pending = false;
    self.logits_valid = false;
    bumpKvGen(self);
    self.kv_archive_seq +%= 1;
    entry.last_used_seq = self.kv_archive_seq;
    self.poisoned = false;

    var ts1: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts1);
    const t1_ns: u64 = @as(u64, @intCast(ts1.sec)) * 1_000_000_000 + @as(u64, @intCast(ts1.nsec));
    return .{
        .cached_tokens = snap.tokens.len,
        .backend = .host,
        .elapsed_ns = t1_ns -| t0_ns,
    };
}

pub fn cloneArchiveSnapshotForLive(self: *const Qwen4Amd, slot: usize, allocator: std.mem.Allocator) !qwen4_nv.Qwen4Nv.ClonedLiveSnap {
    if (slot >= self.kv_archive_slots) return error.InvalidSnapshot;
    const entry = &(self.kv_archive[slot] orelse return error.InvalidSnapshot);
    var c = try entry.snap.clone(allocator);
    c.kv_gen = self.kv_gen;
    c.model_tag = @intFromPtr(self);
    return .{ .snap = c, .session_tag = entry.session_tag };
}
