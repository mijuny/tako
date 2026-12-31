//! PrefixCache (10-slot tiered LRU + Dynamic LCP + EvictLimit coexistence),
//! ThinkingBudget (soft-close with answer-token reserve), and system checkpoint planning.

const std = @import("std");
const qwen4 = @import("../models/qwen4_nv.zig");
const mistral5 = @import("../models/mistral5_nv.zig");
const mistral5_agx = @import("../models/mistral5_agx.zig");
const qwen4_agx = @import("../models/qwen4_agx.zig");
const tok_mod = @import("../tokenizer.zig");
const chat_mod = @import("../chat_template.zig");

pub const ModelFamily = enum {
    qwen4,
    mistral5,

    pub fn str(self: ModelFamily) []const u8 {
        return @tagName(self);
    }

    pub fn parameterSize(self: ModelFamily) []const u8 {
        return switch (self) {
            .qwen4 => "35B-A3B",
            .mistral5 => "95B-A7B",
        };
    }

    pub fn quantizationLevel(self: ModelFamily) []const u8 {
        return switch (self) {
            .qwen4 => "oQ4e",
            .mistral5 => "MXFP4",
        };
    }
};

pub fn hashSessionKey(key: ?[]const u8) u64 {
    const s = key orelse return 0;
    if (s.len == 0) return 0;
    const h = std.hash.Wyhash.hash(0x7A4B_0123_55AA_9911, s);
    return if (h == 0) 1 else h;
}

fn endsAtSentenceOrNewline(tok_bytes: []const u8) bool {
    var end = tok_bytes.len;
    while (end > 0 and (tok_bytes[end - 1] == ' ' or tok_bytes[end - 1] == '\t' or tok_bytes[end - 1] == '\r')) {
        end -= 1;
    }
    if (end == 0) return false;
    return switch (tok_bytes[end - 1]) {
        '\n', '.', '?', '!' => true,
        else => false,
    };
}

pub const ThinkingBudget = struct {
    soft_limit: u32 = 0,
    hard_limit: u32 = 0,
    reasoning_tokens: u32 = 0,
    last_was_boundary: bool = false,
    forced_closed: bool = false,
    think_end_tok: u32 = tok_mod.TOK_THINK_END,
    think_start_tok: u32 = tok_mod.TOK_THINK,

    /// Compute automatic soft/hard thinking-budget limits so runaway `<think>` loops always
    /// close cleanly with `</think>` while reserving enough tokens for the visible answer or tool call.
    pub fn init(
        starts_in_reasoning: bool,
        effort: chat_mod.Effort,
        effective_max: u32,
        explicit_budget: ?u32,
    ) ThinkingBudget {
        if (!starts_in_reasoning or effort == .off or effective_max < 2) return .{};
        var hard: u32 = 0;
        if (explicit_budget) |eb| {
            if (eb == 0) return .{};
            // Always reserve at least min(512, effective_max / 4) (floor 3: up to 1 token for S=2 MTP
            // step overshoot + 1 for [/THINK] + 1 for a visible answer token) so small max_tokens +
            // explicit effort (e.g. max_tokens=400, low=512) never emits zero visible content.
            const min_reserve: u32 = @max(@as(u32, 3), @min(@as(u32, 512), effective_max / 4));
            hard = @min(eb, effective_max -| min_reserve);
            if (hard == 0) return .{};
        } else {
            if (effective_max < 512) return .{};
            const reserve: u32 = switch (effort) {
                .off => return .{},
                .low, .high => @min(@as(u32, 4096), effective_max / 4),
                .xhigh => @min(@as(u32, 2048), @max(@as(u32, 256), effective_max / 8)),
            };
            hard = effective_max -| reserve;
            if (effort == .low) hard = @min(hard, 4096);
            if (hard == 0) return .{};
        }
        const grace: u32 = if (hard > 128) 64 else hard / 4;
        return .{
            .soft_limit = hard - grace,
            .hard_limit = hard,
        };
    }

    pub fn observeEmitted(self: *ThinkingBudget, tok_id: u32, state_after: chat_mod.StreamState, tok_bytes: []const u8) void {
        if (tok_id == self.think_end_tok or tok_id == self.think_start_tok or state_after != .reasoning) {
            self.last_was_boundary = false;
            return;
        }
        self.reasoning_tokens += 1;
        self.last_was_boundary = endsAtSentenceOrNewline(tok_bytes);
    }

    pub fn shouldForceClose(self: *const ThinkingBudget, parser_state: chat_mod.StreamState) bool {
        if (self.hard_limit == 0 or self.forced_closed) return false;
        if (parser_state != .reasoning) return false;
        if (self.reasoning_tokens >= self.hard_limit) return true;
        if (self.reasoning_tokens >= self.soft_limit and self.last_was_boundary) return true;
        return false;
    }
};

/// Default ThinkingBudget per model family when the request and server give none.
pub fn defaultThinkingBudget(family: ModelFamily, reasoning_effort: ?[]const u8, enable_thinking: ?bool) ?u32 {
    const eq = std.mem.eql;
    switch (family) {
        .mistral5 => {
            if (reasoning_effort) |re| {
                if (eq(u8, re, "low") or eq(u8, re, "minimal") or eq(u8, re, "none") or eq(u8, re, "off")) return 512;
                if (eq(u8, re, "medium")) return 1536;
                if (eq(u8, re, "high")) return 2048;
                return null; // "max" / "xhigh" -> full reserve-based runway
            }
            if (enable_thinking == false) return 256;
            return 1536;
        },
        .qwen4 => {
            const re = reasoning_effort orelse return null;
            if (eq(u8, re, "low") or eq(u8, re, "minimal")) return 1024;
            if (eq(u8, re, "medium")) return 2048;
            return null;
        },
    }
}

pub const AnyPrefixSnapshot = union(enum) {
    qwen4: qwen4.Qwen4Nv.PrefixSnapshot,
    mistral5: mistral5.PrefixSnapshot,
    mistral5_agx: mistral5_agx.AgxPrefixSnapshot,
    qwen4_agx: qwen4_agx.AgxQwen4PrefixSnapshot,

    pub fn deinit(self: *AnyPrefixSnapshot, allocator: std.mem.Allocator) void {
        switch (self.*) {
            inline else => |*s| s.deinit(allocator),
        }
    }

    pub fn tokensSlice(self: *const AnyPrefixSnapshot) []const u32 {
        return switch (self.*) {
            inline else => |*s| s.tokens,
        };
    }

    pub fn matchesMtpReq(self: *const AnyPrefixSnapshot, require_mtp: bool) bool {
        if (!require_mtp) return true;
        return switch (self.*) {
            inline else => |*s| s.mtp_ready and s.pos == s.tokens.len and s.mtp_pos + 1 == s.pos,
        };
    }

    pub fn privateBytes(self: *const AnyPrefixSnapshot) usize {
        return switch (self.*) {
            .qwen4 => |*s| s.tokens.len * @sizeOf(u32) + s.ple_conv_state.len + s.gdn_conv_slab.len + s.gdn_state_bank.len + s.mtp_prev_tail.len,
            .mistral5 => |*s| s.tokens.len * @sizeOf(u32) + s.gdp_state.len + s.gdp_conv.len + s.mqa_kv.len + s.mtp_kv.len + s.mtp_prev_tail.len,
            .mistral5_agx => |*s| s.privateBytes(),
            .qwen4_agx => |*s| s.privateBytes(),
        };
    }

    pub fn byteSize(self: *const AnyPrefixSnapshot) usize {
        return switch (self.*) {
            .qwen4, .mistral5 => self.privateBytes(),
            .mistral5_agx => |*s| s.byteSize(),
            .qwen4_agx => |*s| s.byteSize(),
        };
    }

    pub fn visitKvBlocks(self: *const AnyPrefixSnapshot, ctx: anytype, comptime cb: fn (@TypeOf(ctx), u64, usize) void) void {
        switch (self.*) {
            .mistral5_agx => |*s| s.visitKvBlocks(ctx, cb),
            .qwen4_agx => |*s| s.visitKvBlocks(ctx, cb),
            .qwen4, .mistral5 => {},
        }
    }
};

pub const PrefixCache = struct {
    pub const SYS_SLOTS: usize = 4; // Slots 0..3: persistent cross-session system-prompt & LCP checkpoints
    pub const PROMPT_SLOTS: usize = 8; // Slots 4..7: 4 prompt-end checkpoints (prompt[0..N-1] for repeat & multi-turn!)
    pub const MAX_SNAPS: usize = 10; // Slots 8..9: end-of-turn checkpoints (prompt + gen, never evicts prompt-end!)
    pub const MAX_CACHE_BYTES: usize = 2048 * 1024 * 1024;
    pub const SYS_BUDGET_BYTES: usize = 384 * 1024 * 1024;
    allocator: std.mem.Allocator,
    max_cache_bytes: usize = MAX_CACHE_BYTES,
    sys_budget_bytes: usize = SYS_BUDGET_BYTES,
    snaps: [MAX_SNAPS]?AnyPrefixSnapshot = .{null} ** MAX_SNAPS,
    slot_session: [MAX_SNAPS]u64 = .{0} ** MAX_SNAPS,
    slot_lru: [MAX_SNAPS]u64 = .{0} ** MAX_SNAPS,
    lru_clock: u64 = 0,
    evictions: u64 = 0,

    pub fn init(allocator: std.mem.Allocator) PrefixCache {
        return .{ .allocator = allocator };
    }

    pub fn initWithBudget(allocator: std.mem.Allocator, max_bytes: usize) PrefixCache {
        return .{
            .allocator = allocator,
            .max_cache_bytes = max_bytes,
            .sys_budget_bytes = @min(SYS_BUDGET_BYTES, max_bytes / 4),
        };
    }

    pub fn deinit(self: *PrefixCache) void {
        self.clear();
    }

    pub fn clear(self: *PrefixCache) void {
        for (&self.snaps, 0..) |*s, i| {
            if (s.*) |*sp| {
                sp.deinit(self.allocator);
                s.* = null;
            }
            self.slot_session[i] = 0;
            self.slot_lru[i] = 0;
        }
    }

    const BlockDedupAcc = struct {
        const STACK_CAP: usize = 4096;
        const STACK_MASK: usize = STACK_CAP - 1;
        stack_keys: [STACK_CAP]u64 = .{0} ** STACK_CAP,
        stack_used: usize = 0,
        overflow: std.AutoHashMapUnmanaged(u64, void) = .{},
        allocator: std.mem.Allocator,
        total_bytes: usize = 0,

        fn deinit(self: *@This()) void {
            self.overflow.deinit(self.allocator);
        }

        fn addBlock(self: *@This(), block_id: u64, byte_len: usize) void {
            if (block_id == 0) {
                self.total_bytes += byte_len;
                return;
            }
            if (self.overflow.count() == 0 and self.stack_used < (STACK_CAP * 3) / 4) {
                var idx: usize = @truncate((block_id *% 0x9E37_79B9_7F4A_7C15) >> 52);
                while (true) {
                    const k = self.stack_keys[idx];
                    if (k == block_id) return;
                    if (k == 0) {
                        self.stack_keys[idx] = block_id;
                        self.stack_used += 1;
                        self.total_bytes += byte_len;
                        return;
                    }
                    idx = (idx + 1) & STACK_MASK;
                }
            }
            // Spill stack keys into overflow map once if > 3072 unique blocks.
            if (self.overflow.count() == 0) {
                self.overflow.ensureTotalCapacity(self.allocator, @intCast(self.stack_used + 64)) catch {
                    self.total_bytes += byte_len; // Conservative fallback on OOM
                    return;
                };
                for (self.stack_keys) |k| {
                    if (k != 0) self.overflow.putAssumeCapacity(k, {});
                }
            }
            const gop = self.overflow.getOrPut(self.allocator, block_id) catch {
                self.total_bytes += byte_len;
                return;
            };
            if (!gop.found_existing) self.total_bytes += byte_len;
        }
    };

    /// Compute exact deduplicated physical byte footprint of `slots[lo..hi] \ {exclude_a, exclude_b}`
    /// union optional `incoming` snapshot.
    fn unionBytesEx(
        self: *const PrefixCache,
        lo: usize,
        hi: usize,
        exclude_a: ?usize,
        exclude_b: ?usize,
        incoming: ?*const AnyPrefixSnapshot,
    ) usize {
        var acc = BlockDedupAcc{ .allocator = self.allocator };
        defer acc.deinit();
        const cb = struct {
            fn visit(a: *BlockDedupAcc, id: u64, len: usize) void {
                a.addBlock(id, len);
            }
        }.visit;

        for (lo..hi) |i| {
            if (exclude_a != null and i == exclude_a.?) continue;
            if (exclude_b != null and i == exclude_b.?) continue;
            if (self.snaps[i]) |*sp| {
                acc.total_bytes += sp.privateBytes();
                sp.visitKvBlocks(&acc, cb);
            }
        }
        if (incoming) |inc| {
            acc.total_bytes += inc.privateBytes();
            inc.visitKvBlocks(&acc, cb);
        }
        return acc.total_bytes;
    }

    pub fn totalBytes(self: *const PrefixCache) usize {
        return self.unionBytesEx(0, MAX_SNAPS, null, null, null);
    }

    pub fn sysBytes(self: *const PrefixCache) usize {
        return self.unionBytesEx(0, SYS_SLOTS, null, null, null);
    }

    const EvictLimit = enum {
        all,
        anon_turn_only, // Anonymous turn-end may only evict other anonymous turn-ends (Tier 1a)
        turn_only, // Tagged turn-end may evict any turn-end (Tier 1a + 1b), NEVER prompt-end or system!
    };

    fn findOldestInRange(self: *const PrefixCache, lo: usize, hi: usize, protect_slot: ?usize, anon_only: bool) ?usize {
        var victim: ?usize = null;
        var oldest_lru: u64 = std.math.maxInt(u64);
        for (lo..hi) |i| {
            if (protect_slot != null and i == protect_slot.?) continue;
            if (self.snaps[i] == null) continue;
            if (anon_only and self.slot_session[i] != 0) continue;
            if (self.slot_lru[i] < oldest_lru) {
                oldest_lru = self.slot_lru[i];
                victim = i;
            }
        }
        return victim;
    }

    /// Pick the oldest LRU victim in `[lo..hi]` whose eviction actually reduces the post-replacement
    /// union footprint (`budget_lo..budget_hi`), skipping slots with zero exclusive bytes.
    fn findEffectiveVictim(
        self: *const PrefixCache,
        lo: usize,
        hi: usize,
        budget_lo: usize,
        budget_hi: usize,
        protect_slot: ?usize,
        anon_only: bool,
        incoming: ?*const AnyPrefixSnapshot,
        cur_union: usize,
    ) ?usize {
        var best_with_blk: ?usize = null;
        var oldest_with_blk: u64 = std.math.maxInt(u64);
        var best_any: ?usize = null;
        var oldest_any: u64 = std.math.maxInt(u64);
        for (lo..hi) |i| {
            if (protect_slot != null and i == protect_slot.?) continue;
            const sp = &(self.snaps[i] orelse continue);
            if (anon_only and self.slot_session[i] != 0) continue;
            const after = self.unionBytesEx(budget_lo, budget_hi, protect_slot, i, incoming);
            if (after >= cur_union) continue; // Zero bytes freed -> skip!
            const freed = cur_union - after;
            const lru = self.slot_lru[i];
            if (freed > sp.privateBytes() and lru < oldest_with_blk) {
                oldest_with_blk = lru;
                best_with_blk = i;
            }
            if (lru < oldest_any) {
                oldest_any = lru;
                best_any = i;
            }
        }
        return best_with_blk orelse best_any;
    }

    fn evictSlot(self: *PrefixCache, v: usize) void {
        if (self.snaps[v]) |*old| {
            old.deinit(self.allocator);
            self.snaps[v] = null;
            self.evictions += 1;
        }
        self.slot_session[v] = 0;
        self.slot_lru[v] = 0;
    }

    fn enforceBudget(self: *PrefixCache, incoming: *const AnyPrefixSnapshot, target_slot: usize, limit: EvictLimit) bool {
        while (true) {
            const cur_union = self.unionBytesEx(0, MAX_SNAPS, target_slot, null, incoming);
            if (cur_union <= self.max_cache_bytes) return true;
            // Tier 1a: Evict oldest ANONYMOUS turn-end slot that frees bytes
            var victim = self.findEffectiveVictim(PROMPT_SLOTS, MAX_SNAPS, 0, MAX_SNAPS, target_slot, true, incoming, cur_union);
            if (victim == null and limit == .anon_turn_only) return false;
            // Tier 1b: Evict oldest remaining turn-end slot before any prompt-end slot
            if (victim == null) victim = self.findEffectiveVictim(PROMPT_SLOTS, MAX_SNAPS, 0, MAX_SNAPS, target_slot, false, incoming, cur_union);
            if (victim == null and limit == .turn_only) return false;
            // Tier 2: Evict oldest prompt-end slot that frees bytes
            if (victim == null) victim = self.findEffectiveVictim(SYS_SLOTS, PROMPT_SLOTS, 0, MAX_SNAPS, target_slot, false, incoming, cur_union);
            // Tier 3: Evict oldest system/LCP slot that frees bytes
            if (victim == null) victim = self.findEffectiveVictim(0, SYS_SLOTS, 0, MAX_SNAPS, target_slot, false, incoming, cur_union);
            const v = victim orelse return false;
            self.evictSlot(v);
        }
    }

    fn enforceSysBudget(self: *PrefixCache, incoming: *const AnyPrefixSnapshot, target_slot: usize) void {
        while (true) {
            const cur_sys = self.unionBytesEx(0, SYS_SLOTS, target_slot, null, incoming);
            if (cur_sys <= self.sys_budget_bytes) break;
            const v = self.findEffectiveVictim(0, SYS_SLOTS, 0, SYS_SLOTS, target_slot, false, incoming, cur_sys) orelse break;
            self.evictSlot(v);
        }
    }

    pub fn findBestMatch(self: *PrefixCache, prompt_ids: []const u32, require_mtp: bool, session_tag: u64) ?usize {
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        var best_same_session: bool = false;
        for (self.snaps, 0..) |s_opt, i| {
            const sp = s_opt orelse continue;
            const toks = sp.tokensSlice();
            // Must leave at least 1 suffix token to compute next-token logits!
            if (toks.len == 0 or toks.len >= prompt_ids.len) continue;
            if (!sp.matchesMtpReq(require_mtp)) continue;
            if (std.mem.eql(u32, toks, prompt_ids[0..toks.len])) {
                const same_sess = (session_tag != 0 and self.slot_session[i] == session_tag);
                if (toks.len > best_len or (toks.len == best_len and same_sess and !best_same_session)) {
                    best_len = toks.len;
                    best_idx = i;
                    best_same_session = same_sess;
                }
            }
        }
        if (best_idx) |bi| {
            self.lru_clock +%= 1;
            self.slot_lru[bi] = self.lru_clock;
            // Refresh any system-slot prefix of the hit so pre-tail fallback checkpoints stay warm.
            for (0..SYS_SLOTS) |si| {
                if (si == bi) continue;
                if (self.snaps[si]) |sp| {
                    const stoks = sp.tokensSlice();
                    if (stoks.len > 0 and stoks.len < best_len and std.mem.eql(u32, stoks, prompt_ids[0..stoks.len])) {
                        self.slot_lru[si] = self.lru_clock;
                    }
                }
            }
        }
        return best_idx;
    }

    pub const PartialLcpResult = struct {
        lcp: usize = 0,
        diverged: bool = false,
    };

    pub fn findBestPartialLcp(self: *const PrefixCache, prompt_ids: []const u32, require_mtp: bool, cap_len: usize) PartialLcpResult {
        if (prompt_ids.len <= 1 or cap_len == 0) return .{};
        const limit = @min(cap_len, prompt_ids.len - 1);
        var best_lcp: usize = 0;
        var best_diverged = false;
        for (self.snaps) |s_opt| {
            const sp = s_opt orelse continue;
            if (!sp.matchesMtpReq(require_mtp)) continue;
            const toks = sp.tokensSlice();
            const n = @min(toks.len, limit);
            if (n < best_lcp) continue;
            var k: usize = 0;
            while (k < n and toks[k] == prompt_ids[k]) : (k += 1) {}
            const div = (k < n);
            if (k > best_lcp or (k == best_lcp and div and !best_diverged)) {
                best_lcp = k;
                best_diverged = div;
            }
        }
        return .{ .lcp = best_lcp, .diverged = best_diverged };
    }

    fn saveSlot(self: *PrefixCache, slot: usize, snap: AnyPrefixSnapshot, session_tag: u64, count_replace_as_evict: bool) void {
        var owned = snap;
        if (slot >= MAX_SNAPS) {
            owned.deinit(self.allocator);
            return;
        }
        const logical_bytes = owned.byteSize();
        if (logical_bytes > self.max_cache_bytes or (slot < SYS_SLOTS and logical_bytes > self.sys_budget_bytes)) {
            owned.deinit(self.allocator);
            return;
        }
        const evict_limit: EvictLimit = if (slot >= PROMPT_SLOTS)
            (if (session_tag == 0) .anon_turn_only else .turn_only)
        else
            .all;
        // Validate post-replacement union budget BEFORE replacing `self.snaps[slot]` so a
        // rejected turn-end save never destroys the existing slot!
        if (evict_limit != .all) {
            if (!self.enforceBudget(&owned, slot, evict_limit)) {
                owned.deinit(self.allocator);
                return;
            }
        }
        if (slot < SYS_SLOTS) self.enforceSysBudget(&owned, slot);
        if (evict_limit == .all) {
            if (!self.enforceBudget(&owned, slot, .all)) {
                owned.deinit(self.allocator);
                return;
            }
        }
        if (self.snaps[slot]) |*old| {
            old.deinit(self.allocator);
            self.snaps[slot] = null;
            if (count_replace_as_evict) self.evictions += 1;
        }
        self.lru_clock +%= 1;
        self.snaps[slot] = owned;
        self.slot_session[slot] = session_tag;
        self.slot_lru[slot] = self.lru_clock;
    }

    pub fn saveSystemPrompt(self: *PrefixCache, snap: AnyPrefixSnapshot) void {
        const snap_toks = snap.tokensSlice();
        const snap_mtp = snap.matchesMtpReq(true);
        for (0..SYS_SLOTS) |i| {
            if (self.snaps[i]) |old| {
                if (std.mem.eql(u32, old.tokensSlice(), snap_toks)) {
                    if (old.matchesMtpReq(true) and !snap_mtp) {
                        var tmp = snap;
                        tmp.deinit(self.allocator);
                        self.lru_clock +%= 1;
                        self.slot_lru[i] = self.lru_clock;
                        return;
                    }
                    self.saveSlot(i, snap, 0, false);
                    return;
                }
            }
        }
        for (0..SYS_SLOTS) |i| {
            if (self.snaps[i]) |old| {
                const old_toks = old.tokensSlice();
                if (snap_toks.len >= 256 and snap_toks.len <= old_toks.len and old_toks.len - snap_toks.len <= 64 and
                    std.mem.eql(u32, old_toks[0..snap_toks.len], snap_toks))
                {
                    if (old.matchesMtpReq(true) and !snap_mtp) continue;
                    self.saveSlot(i, snap, 0, false);
                    return;
                }
            }
        }
        for (0..SYS_SLOTS) |i| {
            if (self.snaps[i] == null) {
                self.saveSlot(i, snap, 0, false);
                return;
            }
        }
        const victim = self.findOldestInRange(0, SYS_SLOTS, null, false) orelse 0;
        self.saveSlot(victim, snap, 0, true);
    }

    fn saveRangeLineage(self: *PrefixCache, lo: usize, hi: usize, snap: AnyPrefixSnapshot, session_tag: u64) void {
        const snap_toks = snap.tokensSlice();
        const snap_mtp = snap.matchesMtpReq(true);
        var best_lin: ?usize = null;
        var best_lin_len: usize = 0;
        for (lo..hi) |i| {
            if (self.snaps[i]) |old| {
                const old_toks = old.tokensSlice();
                if (old_toks.len <= snap_toks.len and old_toks.len >= best_lin_len and
                    std.mem.eql(u32, old_toks, snap_toks[0..old_toks.len]))
                {
                    best_lin = i;
                    best_lin_len = old_toks.len;
                }
            }
        }
        if (best_lin) |bi| {
            const old = self.snaps[bi].?;
            if (best_lin_len == snap_toks.len and old.matchesMtpReq(true) and !snap_mtp) {
                var tmp = snap;
                tmp.deinit(self.allocator);
                self.lru_clock +%= 1;
                self.slot_lru[bi] = self.lru_clock;
                return;
            }
            self.saveSlot(bi, snap, session_tag, false);
            return;
        }
        for (lo..hi) |i| {
            if (self.snaps[i] == null) {
                self.saveSlot(i, snap, session_tag, false);
                return;
            }
        }
        var victim: ?usize = null;
        if (lo == PROMPT_SLOTS and session_tag == 0) {
            victim = self.findOldestInRange(lo, hi, null, true);
        }
        if (victim == null) victim = self.findOldestInRange(lo, hi, null, false);
        self.saveSlot(victim orelse lo, snap, session_tag, true);
    }

    pub fn saveForSession(self: *PrefixCache, snap: AnyPrefixSnapshot, session_tag: u64) void {
        self.saveRangeLineage(SYS_SLOTS, PROMPT_SLOTS, snap, session_tag);
    }

    pub fn saveTurnEnd(self: *PrefixCache, snap: AnyPrefixSnapshot, session_tag: u64) void {
        self.saveRangeLineage(PROMPT_SLOTS, MAX_SNAPS, snap, session_tag);
    }

    pub fn findDeepest(self: *const PrefixCache) ?usize {
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.snaps, 0..) |s_opt, i| {
            const sp = s_opt orelse continue;
            const len = sp.tokensSlice().len;
            if (len > best_len) {
                best_len = len;
                best_idx = i;
            }
        }
        return best_idx;
    }

    pub fn invalidateBeyond(self: *PrefixCache, keep_pos: usize) void {
        for (&self.snaps, 0..) |*s, i| {
            if (s.*) |*sp| {
                if (sp.tokensSlice().len > keep_pos) {
                    sp.deinit(self.allocator);
                    s.* = null;
                    self.slot_session[i] = 0;
                }
            }
        }
    }
};

pub const SystemCheckpointPlan = struct {
    cuts: [3]usize = .{ 0, 0, 0 },
    len: usize = 0,

    pub fn slice(self: *const SystemCheckpointPlan) []const usize {
        return self.cuts[0..self.len];
    }

    pub fn push(self: *SystemCheckpointPlan, pos: usize) void {
        if (self.len > 0 and pos <= self.cuts[self.len - 1]) return;
        if (self.len < self.cuts.len) {
            self.cuts[self.len] = pos;
            self.len += 1;
        }
    }
};

pub fn planSystemCheckpoints(
    cached_tokens: usize,
    sys_end: usize,
    sys_msg_end: usize,
    best_lcp: usize,
    lcp_diverged: bool,
    prompt_len: usize,
    multi_checkpoint: bool,
) SystemCheckpointPlan {
    var plan: SystemCheckpointPlan = .{};
    if (prompt_len <= 1) return plan;
    const max_cut = prompt_len - 1;

    if (!multi_checkpoint) {
        if (sys_end > cached_tokens and sys_end <= max_cut and sys_end >= 16) {
            plan.push(sys_end);
        }
        return plan;
    }

    var cands: [2]usize = .{ 0, 0 };
    var n_cands: usize = 0;

    const pre_anchor: usize = if (sys_msg_end >= 512) sys_msg_end else sys_end;
    if (pre_anchor >= 1024) {
        const pre_tail = ((pre_anchor - 128) / 512) * 512 + 1;
        if (pre_tail > cached_tokens + 128 and pre_tail + 128 <= pre_anchor and pre_tail <= max_cut) {
            cands[n_cands] = pre_tail;
            n_cands += 1;
        }
    }
    if (best_lcp >= 256 and best_lcp > cached_tokens + 64) {
        const raw = best_lcp -| 24;
        const aligned = (raw / 64) * 64;
        if (aligned >= cached_tokens + 64 and aligned <= max_cut) {
            cands[n_cands] = aligned;
            n_cands += 1;
        }
    }
    if (n_cands == 2 and cands[0] > cands[1]) {
        std.mem.swap(usize, &cands[0], &cands[1]);
    }

    var cursor = cached_tokens;
    for (cands[0..n_cands]) |c| {
        if (c >= cursor + 64) {
            plan.push(c);
            cursor = c;
        }
    }

    const sys_tail_volatile = (lcp_diverged and best_lcp >= 256 and best_lcp + 32 < sys_end);
    if (!sys_tail_volatile and sys_end >= 16 and sys_end <= max_cut and sys_end > cursor) {
        if (cursor == 0 or sys_end > cursor + 160) {
            plan.push(sys_end);
        }
    }

    return plan;
}

test "ThinkingBudget reserves answer runway and closes cleanly at sentence/newline or hard limit" {
    var tb_hi = ThinkingBudget.init(true, .high, 16384, null);
    try std.testing.expectEqual(@as(u32, 12288), tb_hi.hard_limit);
    try std.testing.expectEqual(@as(u32, 12224), tb_hi.soft_limit);
    try std.testing.expect(!tb_hi.shouldForceClose(.reasoning));

    const tb_lo = ThinkingBudget.init(true, .low, 16384, null);
    try std.testing.expectEqual(@as(u32, 4096), tb_lo.hard_limit);

    const tb_xhi = ThinkingBudget.init(true, .xhigh, 16384, null);
    try std.testing.expectEqual(@as(u32, 14336), tb_xhi.hard_limit);

    try std.testing.expectEqual(@as(u32, 0), ThinkingBudget.init(true, .high, 128, null).hard_limit);
    try std.testing.expectEqual(@as(u32, 0), ThinkingBudget.init(false, .high, 16384, null).hard_limit);
    try std.testing.expectEqual(@as(u32, 0), ThinkingBudget.init(true, .off, 16384, null).hard_limit);
    try std.testing.expectEqual(@as(u32, 0), ThinkingBudget.init(true, .high, 16384, 0).hard_limit);

    var tb_exp = ThinkingBudget.init(true, .high, 200, 16);
    try std.testing.expectEqual(@as(u32, 16), tb_exp.hard_limit);
    try std.testing.expectEqual(@as(u32, 12), tb_exp.soft_limit);
    for (0..11) |_| tb_exp.observeEmitted(100, .reasoning, "word ");
    try std.testing.expect(!tb_exp.shouldForceClose(.reasoning));
    tb_exp.observeEmitted(101, .reasoning, "done. ");
    try std.testing.expect(tb_exp.shouldForceClose(.reasoning));
    try std.testing.expect(!tb_exp.shouldForceClose(.normal));
    tb_exp.forced_closed = true;
    try std.testing.expect(!tb_exp.shouldForceClose(.reasoning));

    var tb_hard = ThinkingBudget.init(true, .high, 200, 16);
    for (0..15) |_| tb_hard.observeEmitted(100, .reasoning, "abc");
    try std.testing.expect(!tb_hard.shouldForceClose(.reasoning));
    tb_hard.observeEmitted(100, .reasoning, "abc");
    try std.testing.expect(tb_hard.shouldForceClose(.reasoning));

    const tb_small_cap = ThinkingBudget.init(true, .low, 400, 512);
    try std.testing.expectEqual(@as(u32, 300), tb_small_cap.hard_limit);
    try std.testing.expectEqual(@as(u32, 236), tb_small_cap.soft_limit);

    const tb_large_cap = ThinkingBudget.init(true, .high, 8192, 1536);
    try std.testing.expectEqual(@as(u32, 1536), tb_large_cap.hard_limit);
    const tb_large_extreme = ThinkingBudget.init(true, .high, 8192, 8000);
    try std.testing.expectEqual(@as(u32, 7680), tb_large_extreme.hard_limit);

    const tb_tiny = ThinkingBudget.init(true, .low, 4, 512);
    try std.testing.expectEqual(@as(u32, 1), tb_tiny.hard_limit);
    try std.testing.expectEqual(@as(u32, 0), ThinkingBudget.init(true, .low, 3, 512).hard_limit);
}

test "planSystemCheckpoints plans aligned pre-tail, backed-off LCP, and volatile tail skip" {
    const p_pi1 = planSystemCheckpoints(0, 1940, 1200, 0, false, 1957, true);
    try std.testing.expectEqual(@as(usize, 2), p_pi1.len);
    try std.testing.expectEqual(@as(usize, 1025), p_pi1.cuts[0]);
    try std.testing.expectEqual(@as(usize, 1940), p_pi1.cuts[1]);

    const p_pi2 = planSystemCheckpoints(1025, 1940, 1200, 1180, true, 1957, true);
    try std.testing.expectEqual(@as(usize, 1), p_pi2.len);
    try std.testing.expectEqual(@as(usize, 1152), p_pi2.cuts[0]);

    const p_pi3 = planSystemCheckpoints(1152, 1940, 1200, 1180, true, 1957, true);
    try std.testing.expectEqual(@as(usize, 0), p_pi3.len);

    const p_stable = planSystemCheckpoints(1025, 1940, 1200, 1025, false, 1957, true);
    try std.testing.expectEqual(@as(usize, 1), p_stable.len);
    try std.testing.expectEqual(@as(usize, 1940), p_stable.cuts[0]);

    const p1 = planSystemCheckpoints(0, 2050, 2050, 0, false, 2107, true);
    try std.testing.expectEqual(@as(usize, 2), p1.len);
    try std.testing.expectEqual(@as(usize, 1537), p1.cuts[0]);
    try std.testing.expectEqual(@as(usize, 2050), p1.cuts[1]);

    const p2 = planSystemCheckpoints(1537, 2050, 2050, 1980, true, 2107, true);
    try std.testing.expectEqual(@as(usize, 1), p2.len);
    try std.testing.expectEqual(@as(usize, 1920), p2.cuts[0]);
    try std.testing.expectEqual(@as(usize, 0), p2.cuts[0] % 64);

    const p3 = planSystemCheckpoints(1920, 2050, 2050, 1980, true, 2107, true);
    try std.testing.expectEqual(@as(usize, 0), p3.len);

    const p_early = planSystemCheckpoints(0, 2050, 2050, 1200, true, 2107, true);
    try std.testing.expectEqual(@as(usize, 2), p_early.len);
    try std.testing.expectEqual(@as(usize, 1152), p_early.cuts[0]);
    try std.testing.expectEqual(@as(usize, 1537), p_early.cuts[1]);

    const p_small = planSystemCheckpoints(0, 400, 400, 0, false, 500, true);
    try std.testing.expectEqual(@as(usize, 1), p_small.len);
    try std.testing.expectEqual(@as(usize, 400), p_small.cuts[0]);

    const p_q4 = planSystemCheckpoints(0, 2050, 0, 1980, true, 2107, false);
    try std.testing.expectEqual(@as(usize, 1), p_q4.len);
    try std.testing.expectEqual(@as(usize, 2050), p_q4.cuts[0]);

    try std.testing.expectEqual(@as(usize, 4), PrefixCache.SYS_SLOTS);
    try std.testing.expectEqual(@as(usize, 8), PrefixCache.PROMPT_SLOTS);
    try std.testing.expectEqual(@as(usize, 10), PrefixCache.MAX_SNAPS);
    try std.testing.expectEqual(@as(usize, 2048 * 1024 * 1024), PrefixCache.MAX_CACHE_BYTES);
    try std.testing.expectEqual(@as(usize, 384 * 1024 * 1024), PrefixCache.SYS_BUDGET_BYTES);
}

test "defaultThinkingBudget per model family" {
    try std.testing.expectEqual(@as(?u32, 512), defaultThinkingBudget(.mistral5, "low", null));
    try std.testing.expectEqual(@as(?u32, 512), defaultThinkingBudget(.mistral5, "none", null));
    try std.testing.expectEqual(@as(?u32, 1536), defaultThinkingBudget(.mistral5, "medium", null));
    try std.testing.expectEqual(@as(?u32, 2048), defaultThinkingBudget(.mistral5, "high", null));
    try std.testing.expectEqual(@as(?u32, null), defaultThinkingBudget(.mistral5, "max", null));
    try std.testing.expectEqual(@as(?u32, 256), defaultThinkingBudget(.mistral5, null, false));
    try std.testing.expectEqual(@as(?u32, 1536), defaultThinkingBudget(.mistral5, null, null));

    try std.testing.expectEqual(@as(?u32, 1024), defaultThinkingBudget(.qwen4, "low", null));
    try std.testing.expectEqual(@as(?u32, 1024), defaultThinkingBudget(.qwen4, "minimal", null));
    try std.testing.expectEqual(@as(?u32, 2048), defaultThinkingBudget(.qwen4, "medium", null));
    try std.testing.expectEqual(@as(?u32, null), defaultThinkingBudget(.qwen4, "high", null));
    try std.testing.expectEqual(@as(?u32, null), defaultThinkingBudget(.qwen4, "none", null));
    try std.testing.expectEqual(@as(?u32, null), defaultThinkingBudget(.qwen4, null, null));
    try std.testing.expectEqual(@as(?u32, null), defaultThinkingBudget(.qwen4, null, false));
}

fn makeSyntheticM5AgxSnap(allocator: std.mem.Allocator, doc_id: u32, tok_len: usize, payload_bytes: usize, mtp_ready: bool) !AnyPrefixSnapshot {
    const toks = try allocator.alloc(u32, tok_len);
    errdefer allocator.free(toks);
    for (toks, 0..) |*t, i| t.* = doc_id * 100000 + @as(u32, @intCast(i));
    const kv = try allocator.alloc(u8, payload_bytes);
    errdefer allocator.free(kv);
    @memset(kv, 0);
    const tail: []u8 = if (mtp_ready) try allocator.alloc(u8, 16) else &.{};
    return .{ .mistral5_agx = .{
        .tokens = toks,
        .pos = @intCast(tok_len),
        .gdp_state = &.{},
        .gdp_conv = &.{},
        .mqa_tail = kv,
        .mtp_h_tail = tail,
        .mtp_pos = if (mtp_ready and tok_len > 0) @intCast(tok_len - 1) else 0,
        .mtp_ready = mtp_ready,
    } };
}

fn makeSyntheticQ4AgxSnap(allocator: std.mem.Allocator, doc_id: u32, tok_len: usize, payload_bytes: usize, mtp_ready: bool) !AnyPrefixSnapshot {
    const toks = try allocator.alloc(u32, tok_len);
    errdefer allocator.free(toks);
    for (toks, 0..) |*t, i| t.* = doc_id * 100000 + @as(u32, @intCast(i));
    const kv = try allocator.alloc(u8, payload_bytes);
    errdefer allocator.free(kv);
    @memset(kv, 0);
    const empty = [_]u8{};
    return .{ .qwen4_agx = .{
        .tokens = toks,
        .pos = @intCast(tok_len),
        .mtp_pos = if (mtp_ready and tok_len > 0) @intCast(tok_len - 1) else 0,
        .mtp_ready = mtp_ready,
        .ple_prev_toks = .{ 0, 0 },
        .ple_conv_state = try allocator.dupe(u8, &empty),
        .gdn_conv = try allocator.dupe(u8, &empty),
        .gdn_state = try allocator.dupe(u8, &empty),
        .attn_tail = kv,
        .mtp_tail = try allocator.dupe(u8, &empty),
        .mtp_prev_tail = try allocator.dupe(u8, &empty),
    } };
}

test "PrefixCache 4-slot LRU & 20K/51K/31K coexistence under 2 GiB cap" {
    const alloc = std.testing.allocator;
    const K: usize = 1024;
    var cache = PrefixCache.init(alloc);
    cache.max_cache_bytes = 2048 * K;
    cache.sys_budget_bytes = 384 * K;
    defer cache.deinit();

    for (0..4) |si| {
        cache.saveSystemPrompt(try makeSyntheticM5AgxSnap(alloc, @intCast(10 + si), 64, 64 * K, true));
    }

    var q20: [200]u32 = undefined;
    var q51: [200]u32 = undefined;
    var q31: [200]u32 = undefined;
    for (0..200) |i| {
        q20[i] = 1 * 100000 + @as(u32, @intCast(i));
        q51[i] = 2 * 100000 + @as(u32, @intCast(i));
        q31[i] = 3 * 100000 + @as(u32, @intCast(i));
    }

    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 1, 199, 270 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 1, 200, 272 * K, true), 0);
    try std.testing.expect(cache.findBestMatch(&q20, true, 0) != null);

    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 2, 199, 617 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 2, 200, 620 * K, true), 0);
    try std.testing.expect(cache.findBestMatch(&q51, true, 0) != null);

    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 3, 199, 395 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 3, 200, 398 * K, true), 0);
    try std.testing.expect(cache.findBestMatch(&q31, true, 0) != null);

    const hit51 = cache.findBestMatch(&q51, true, 0);
    try std.testing.expect(hit51 != null);
    try std.testing.expectEqual(@as(usize, 199), cache.snaps[hit51.?].?.tokensSlice().len);
    try std.testing.expect(cache.findBestMatch(&q31, true, 0) != null);
    try std.testing.expect(cache.findBestMatch(&q20, true, 0) != null);
    try std.testing.expect(cache.totalBytes() <= cache.max_cache_bytes);

    cache.clear();
    var docs: [5][32]u32 = undefined;
    for (0..5) |d| {
        for (0..32) |i| docs[d][i] = @as(u32, @intCast(d + 1)) * 100000 + @as(u32, @intCast(i));
    }
    for (0..4) |d| {
        cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, @intCast(d + 1), 31, 16 * K, true), 0);
    }
    try std.testing.expect(cache.findBestMatch(&docs[0], true, 0) != null);
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 5, 31, 16 * K, true), 0);
    try std.testing.expect(cache.findBestMatch(&docs[0], true, 0) != null);
    try std.testing.expect(cache.findBestMatch(&docs[1], true, 0) == null);
    try std.testing.expect(cache.findBestMatch(&docs[4], true, 0) != null);

    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 1, 31, 16 * K, false), 0);
    try std.testing.expect(cache.findBestMatch(&docs[0], true, 0) != null);

    cache.clear();
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 1, 31, 16 * K, true), 0xCAFE);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 2, 31, 16 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 3, 31, 16 * K, true), 0);
    try std.testing.expect(cache.findBestMatch(&docs[0], true, 0xCAFE) != null);
    try std.testing.expect(cache.findBestMatch(&docs[1], true, 0) == null);
    try std.testing.expect(cache.findBestMatch(&docs[2], true, 0) != null);

    cache.clear();
    for (0..4) |si| {
        cache.saveSystemPrompt(try makeSyntheticM5AgxSnap(alloc, @intCast(20 + si), 64, 64 * K, true));
    }
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 1, 199, 270 * K, true), 0xA001);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 1, 200, 272 * K, true), 0xA001);
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 2, 199, 617 * K, true), 0xA002);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 2, 200, 620 * K, true), 0xA002);
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 3, 199, 395 * K, true), 0xA003);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 3, 200, 398 * K, true), 0xA003);
    try std.testing.expect(cache.findBestMatch(&q51, true, 0xA002) != null);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 2, 200, 620 * K, true), 0xA002);
    try std.testing.expect(cache.findBestMatch(&q51, true, 0xA002) != null);
    try std.testing.expect(cache.findBestMatch(&q31, true, 0xA003) != null);
    try std.testing.expect(cache.findBestMatch(&q20, true, 0xA001) != null);
    try std.testing.expect(cache.totalBytes() <= cache.max_cache_bytes);
}

test "PrefixCache AGX Qwen4 20K/51K/31K coexistence under 2 GiB cap" {
    const alloc = std.testing.allocator;
    const K: usize = 1024;
    var cache = PrefixCache.init(alloc);
    cache.max_cache_bytes = 2048 * K;
    cache.sys_budget_bytes = 384 * K;
    defer cache.deinit();

    for (0..4) |si| {
        cache.saveSystemPrompt(try makeSyntheticQ4AgxSnap(alloc, @intCast(10 + si), 64, 83 * K, true));
    }

    var q20: [200]u32 = undefined;
    var q51: [200]u32 = undefined;
    var q31: [200]u32 = undefined;
    for (0..200) |i| {
        q20[i] = 1 * 100000 + @as(u32, @intCast(i));
        q51[i] = 2 * 100000 + @as(u32, @intCast(i));
        q31[i] = 3 * 100000 + @as(u32, @intCast(i));
    }

    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 1, 199, 296 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 1, 200, 298 * K, true), 0);
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 2, 199, 671 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 2, 200, 674 * K, true), 0);
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 3, 199, 431 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 3, 200, 434 * K, true), 0);

    const hit51 = cache.findBestMatch(&q51, true, 0);
    try std.testing.expect(hit51 != null);
    try std.testing.expect(cache.snaps[hit51.?].?.tokensSlice().len >= 199);
    try std.testing.expect(cache.findBestMatch(&q31, true, 0) != null);
    try std.testing.expect(cache.findBestMatch(&q20, true, 0) != null);
    try std.testing.expect(cache.totalBytes() <= cache.max_cache_bytes);

    cache.clear();
    for (0..4) |si| {
        cache.saveSystemPrompt(try makeSyntheticQ4AgxSnap(alloc, @intCast(20 + si), 64, 83 * K, true));
    }
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 1, 199, 296 * K, true), 0xB001);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 1, 200, 298 * K, true), 0xB001);
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 2, 199, 671 * K, true), 0xB002);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 2, 200, 674 * K, true), 0xB002);
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 3, 199, 431 * K, true), 0xB003);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 3, 200, 434 * K, true), 0xB003);
    try std.testing.expect(cache.findBestMatch(&q51, true, 0xB002) != null);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 2, 200, 674 * K, true), 0xB002);
    try std.testing.expect(cache.findBestMatch(&q51, true, 0xB002) != null);
    try std.testing.expect(cache.findBestMatch(&q31, true, 0xB003) != null);
    try std.testing.expect(cache.findBestMatch(&q20, true, 0xB001) != null);
    try std.testing.expect(cache.totalBytes() <= cache.max_cache_bytes);

    cache.clear();
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 7, 31, 16 * K, false), 0);
    var q7: [32]u32 = undefined;
    for (0..32) |i| q7[i] = 7 * 100000 + @as(u32, @intCast(i));
    try std.testing.expect(cache.findBestMatch(&q7, true, 0) == null);
    try std.testing.expect(cache.findBestMatch(&q7, false, 0) != null);
}

test "PrefixCache initWithBudget and eviction telemetry" {
    const alloc = std.testing.allocator;
    const K: usize = 1024;

    // Small custom budget clamps sys_budget_bytes to 1/4 of max_cache_bytes; large keeps SYS_BUDGET_BYTES.
    var small = PrefixCache.initWithBudget(alloc, 512 * K);
    defer small.deinit();
    try std.testing.expectEqual(@as(usize, 512 * K), small.max_cache_bytes);
    try std.testing.expectEqual(@as(usize, 128 * K), small.sys_budget_bytes);

    var large = PrefixCache.initWithBudget(alloc, 4096 * 1024 * 1024);
    defer large.deinit();
    try std.testing.expectEqual(@as(usize, 4096 * 1024 * 1024), large.max_cache_bytes);
    try std.testing.expectEqual(PrefixCache.SYS_BUDGET_BYTES, large.sys_budget_bytes);

    // Same-lineage growth must NOT count as an eviction.
    small.saveForSession(try makeSyntheticM5AgxSnap(alloc, 1, 32, 200 * K, true), 0x1111);
    small.saveForSession(try makeSyntheticM5AgxSnap(alloc, 1, 64, 220 * K, true), 0x1111);
    try std.testing.expectEqual(@as(u64, 0), small.evictions);

    // Second unrelated session fits within 512K (220 + 220 = 440K) -> still 0 evictions.
    small.saveForSession(try makeSyntheticM5AgxSnap(alloc, 2, 32, 220 * K, true), 0x2222);
    try std.testing.expectEqual(@as(u64, 0), small.evictions);

    // Third unrelated session (220K) forces a byte-budget eviction of session 1 -> evictions == 1.
    small.saveForSession(try makeSyntheticM5AgxSnap(alloc, 3, 32, 220 * K, true), 0x3333);
    try std.testing.expectEqual(@as(u64, 1), small.evictions);

    // Slot-overflow eviction (5 distinct small sessions across 4 prompt slots) increments evictions.
    small.clear();
    const ev0 = small.evictions;
    for (0..4) |d| {
        small.saveForSession(try makeSyntheticM5AgxSnap(alloc, @intCast(10 + d), 16, 16 * K, true), @intCast(100 + d));
    }
    try std.testing.expectEqual(ev0, small.evictions);
    small.saveForSession(try makeSyntheticM5AgxSnap(alloc, 14, 16, 16 * K, true), 104);
    try std.testing.expectEqual(ev0 + 1, small.evictions);
}

test "PrefixCache deduplicated shared KvBlock accounting, multi-51K coexistence & shared-victim eviction" {
    const alloc = std.testing.allocator;
    const kv_blocks = @import("../models/paged_kv/kv_blocks.zig");
    const K: usize = 1024;

    const makeShared = struct {
        fn build(a: std.mem.Allocator, doc_id: u32, tok_len: usize, shared: []const *kv_blocks.KvBlock, tail_bytes: usize) !AnyPrefixSnapshot {
            const toks = try a.alloc(u32, tok_len);
            for (toks, 0..) |*t, i| t.* = doc_id * 100000 + @as(u32, @intCast(i));
            const blks = try a.alloc(*kv_blocks.KvBlock, shared.len);
            for (shared, 0..) |b, i| {
                b.retain();
                blks[i] = b;
            }
            const tail = if (tail_bytes > 0) try a.alloc(u8, tail_bytes) else @as([]u8, &.{});
            if (tail.len > 0) @memset(tail, 0);
            const h_tail = try a.alloc(u8, 16);
            @memset(h_tail, 0);
            return .{ .mistral5_agx = .{
                .tokens = toks,
                .pos = @intCast(tok_len),
                .gdp_state = &.{},
                .gdp_conv = &.{},
                .mqa_blocks = blks,
                .mqa_tail = tail,
                .mtp_h_tail = h_tail,
                .mtp_pos = @intCast(tok_len - 1),
                .mtp_ready = true,
            } };
        }
    }.build;

    var cache = PrefixCache.initWithBudget(alloc, 2048 * K);
    defer cache.deinit();

    // 3 distinct 51K sessions (600K each = 1800K total), EACH with both prompt-end AND turn-end
    // sharing the same 600K blocks! Without dedup this would be 3600K > 2048K; WITH dedup it is ~1830K <= 2048K!
    var b1 = try kv_blocks.KvBlock.create(alloc, 600 * K);
    defer b1.release();
    var b2 = try kv_blocks.KvBlock.create(alloc, 600 * K);
    defer b2.release();
    var b3 = try kv_blocks.KvBlock.create(alloc, 600 * K);
    defer b3.release();

    cache.saveForSession(try makeShared(alloc, 1, 199, &.{b1}, 4 * K), 0x1);
    cache.saveTurnEnd(try makeShared(alloc, 1, 200, &.{b1}, 6 * K), 0x1);
    cache.saveForSession(try makeShared(alloc, 2, 199, &.{b2}, 4 * K), 0x2);
    cache.saveTurnEnd(try makeShared(alloc, 2, 200, &.{b2}, 6 * K), 0x2);
    cache.saveForSession(try makeShared(alloc, 3, 199, &.{b3}, 4 * K), 0x3);
    cache.saveTurnEnd(try makeShared(alloc, 3, 200, &.{b3}, 6 * K), 0x3);

    // All 3 prompt-end slots + 2 turn-end slots coexist cleanly under 2048K with zero budget evictions
    // (1 slot-tier eviction occurs when the 3rd turn-end rotates into the 2-slot turn-end tier).
    try std.testing.expect(cache.totalBytes() <= 1900 * K);
    try std.testing.expect(cache.totalBytes() >= 1800 * K);
    try std.testing.expectEqual(@as(u64, 1), cache.evictions);
    var q1: [200]u32 = undefined;
    var q2: [200]u32 = undefined;
    var q3: [200]u32 = undefined;
    for (0..200) |i| {
        q1[i] = 1 * 100000 + @as(u32, @intCast(i));
        q2[i] = 2 * 100000 + @as(u32, @intCast(i));
        q3[i] = 3 * 100000 + @as(u32, @intCast(i));
    }
    try std.testing.expect(cache.findBestMatch(&q1, true, 0x1) != null);
    try std.testing.expect(cache.findBestMatch(&q2, true, 0x2) != null);
    try std.testing.expect(cache.findBestMatch(&q3, true, 0x3) != null);

    // Adding a 4th 600K session must evict cleanly even though turn-end slots share blocks with prompt-end!
    var b4 = try kv_blocks.KvBlock.create(alloc, 600 * K);
    defer b4.release();
    cache.saveForSession(try makeShared(alloc, 4, 199, &.{b4}, 4 * K), 0x4);
    try std.testing.expect(cache.totalBytes() <= cache.max_cache_bytes);

    var q4: [200]u32 = undefined;
    for (0..200) |i| q4[i] = 4 * 100000 + @as(u32, @intCast(i));
    try std.testing.expect(cache.findBestMatch(&q4, true, 0x4) != null);

    // System budget charges a shared block if ANY system slot holds it.
    cache.clear();
    var bsys = try kv_blocks.KvBlock.create(alloc, 300 * K);
    defer bsys.release();
    cache.saveForSession(try makeShared(alloc, 5, 199, &.{bsys}, 4 * K), 0x5);
    cache.saveSystemPrompt(try makeShared(alloc, 5, 128, &.{bsys}, 4 * K));
    try std.testing.expect(cache.sysBytes() >= 300 * K);
}
