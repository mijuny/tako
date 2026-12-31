//! Compact Multi-Slot Full KV + Recurrent State Archive helpers.
//!
//! Shared across NVIDIA (`Qwen4Nv`, VRAM-first with Host-RAM fallback) and AMD
//! (`Qwen4Amd`, Host-RAM compact prefix archive). Keeps active GPU KV slab VAs
//! constant so pre-recorded replay graphs need zero re-recording.

const std = @import("std");

pub const MAX_SLOTS: usize = 8;
pub const DEFAULT_SLOTS: usize = 4;
pub const MIN_ARCHIVE_TOKENS: usize = 256;
pub const MAX_SPANS: usize = 96; // 10 trunk layers * 2 heads * 4 + 1 MTP * 2 heads * 4 = 88 <= 96

pub const ArchiveBackend = enum {
    none,
    vram,
    host,
};

pub const ArchiveMatch = struct {
    slot: usize,
    len: usize,
};

pub const RestoreInfo = struct {
    cached_tokens: usize,
    backend: ArchiveBackend,
    elapsed_ns: u64,
};

pub const SpanCopy = struct {
    is_mtp: bool,
    slab_off: u64,
    arch_off: u64,
    len: u64,
};

pub const SlotView = struct {
    tokens: []const u32,
    session_tag: u64,
    last_used_seq: u64,
    mtp_ready: bool,
    pos: u32,
    mtp_pos: u32,
};

pub const Qwen4ClonedLiveSnap = struct {
    snap: Qwen4PrefixSnapshot,
    session_tag: u64,
};

/// Recurrent state checkpoint for instant multi-turn prefix reuse (FullAttn KV stays in VRAM).
pub const Qwen4PrefixSnapshot = struct {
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

    pub fn clone(self: *const Qwen4PrefixSnapshot, allocator: std.mem.Allocator) !Qwen4PrefixSnapshot {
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

    pub fn deinit(self: *Qwen4PrefixSnapshot, allocator: std.mem.Allocator) void {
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

pub fn buildSlotViews(entries: anytype) [MAX_SLOTS]?SlotView {
    var views: [MAX_SLOTS]?SlotView = .{null} ** MAX_SLOTS;
    for (entries, 0..) |opt, i| {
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
    entries: anytype,
    max_slots: usize,
    prompt_ids: []const u32,
    require_mtp: bool,
    session_tag: u64,
) ?ArchiveMatch {
    if (max_slots == 0) return null;
    const views = buildSlotViews(entries);
    const idx = findBestMatch(views[0..max_slots], prompt_ids, require_mtp, session_tag) orelse return null;
    const e = entries[idx] orelse return null;
    return .{ .slot = idx, .len = e.snap.tokens.len };
}

inline fn align256(v: u64) u64 {
    return (v + 255) & ~@as(u64, 255);
}

/// Build the exact list of contiguous `(slab_off, arch_off, len)` spans to copy
/// for `pos` trunk KV rows across `num_attn_layers` and optional `mtp_pos` MTP KV rows.
/// Returns `{ span_count, total_arch_bytes }`.
pub fn buildCompactSpans(
    out_spans: *[MAX_SPANS]SpanCopy,
    num_attn_layers: usize,
    nkv: u32,
    hd: u32,
    max_ctx: u32,
    pos: u32,
    mtp_pos: u32,
    kv_q8: bool,
) !struct { count: usize, total_bytes: u64 } {
    if (pos == 0 or pos > max_ctx or mtp_pos > max_ctx) return error.InvalidArchiveBounds;
    const elem_bytes: u64 = if (kv_q8) 1 else 2;
    const head_data_stride: u64 = @as(u64, max_ctx) * @as(u64, hd) * elem_bytes;
    const one_kv_data_sz: u64 = align256(@as(u64, nkv) * head_data_stride);
    const head_sc_stride: u64 = if (kv_q8) @as(u64, max_ctx) * 4 else 0;
    const one_kv_sc_sz: u64 = if (kv_q8) align256(@as(u64, nkv) * head_sc_stride) else 0;
    const per_layer_kv_sz: u64 = 2 * one_kv_data_sz + 2 * one_kv_sc_sz;

    var count: usize = 0;
    var arch_off: u64 = 0;

    const appendLayer = struct {
        fn run(
            spans: *[MAX_SPANS]SpanCopy,
            cnt: *usize,
            a_off: *u64,
            is_mtp: bool,
            layer_base: u64,
            n_heads: u32,
            head_dim: u32,
            rows: u32,
            eb: u64,
            h_data_stride: u64,
            kv_data_sz: u64,
            h_sc_stride: u64,
            kv_sc_sz: u64,
            q8: bool,
        ) !void {
            const data_len: u64 = @as(u64, rows) * @as(u64, head_dim) * eb;
            const sc_len: u64 = if (q8) @as(u64, rows) * 4 else 0;
            for (0..n_heads) |h| {
                const hu: u64 = @intCast(h);
                if (cnt.* + (if (q8) @as(usize, 4) else @as(usize, 2)) > MAX_SPANS) return error.TooManyArchiveSpans;
                // K data
                spans[cnt.*] = .{
                    .is_mtp = is_mtp,
                    .slab_off = layer_base + hu * h_data_stride,
                    .arch_off = a_off.*,
                    .len = data_len,
                };
                cnt.* += 1;
                a_off.* = align256(a_off.* + data_len);

                // V data
                spans[cnt.*] = .{
                    .is_mtp = is_mtp,
                    .slab_off = layer_base + kv_data_sz + hu * h_data_stride,
                    .arch_off = a_off.*,
                    .len = data_len,
                };
                cnt.* += 1;
                a_off.* = align256(a_off.* + data_len);

                if (q8) {
                    // K scales
                    spans[cnt.*] = .{
                        .is_mtp = is_mtp,
                        .slab_off = layer_base + 2 * kv_data_sz + hu * h_sc_stride,
                        .arch_off = a_off.*,
                        .len = sc_len,
                    };
                    cnt.* += 1;
                    a_off.* = align256(a_off.* + sc_len);

                    // V scales
                    spans[cnt.*] = .{
                        .is_mtp = is_mtp,
                        .slab_off = layer_base + 2 * kv_data_sz + kv_sc_sz + hu * h_sc_stride,
                        .arch_off = a_off.*,
                        .len = sc_len,
                    };
                    cnt.* += 1;
                    a_off.* = align256(a_off.* + sc_len);
                }
            }
        }
    }.run;

    for (0..num_attn_layers) |l| {
        try appendLayer(
            out_spans,
            &count,
            &arch_off,
            false,
            @as(u64, @intCast(l)) * per_layer_kv_sz,
            nkv,
            hd,
            pos,
            elem_bytes,
            head_data_stride,
            one_kv_data_sz,
            head_sc_stride,
            one_kv_sc_sz,
            kv_q8,
        );
    }

    if (mtp_pos > 0) {
        try appendLayer(
            out_spans,
            &count,
            &arch_off,
            true,
            0,
            nkv,
            hd,
            mtp_pos,
            elem_bytes,
            head_data_stride,
            one_kv_data_sz,
            head_sc_stride,
            one_kv_sc_sz,
            kv_q8,
        );
    }

    return .{ .count = count, .total_bytes = arch_off };
}

/// Find the longest strict-prefix match across archive slots (`session_tag` tiebreaker only).
pub fn findBestMatch(
    slots: []const ?SlotView,
    prompt_ids: []const u32,
    require_mtp: bool,
    session_tag: u64,
) ?usize {
    var best_idx: ?usize = null;
    var best_len: usize = 0;
    var best_same_session: bool = false;
    for (slots, 0..) |opt, i| {
        const s = opt orelse continue;
        if (s.tokens.len == 0 or s.tokens.len >= prompt_ids.len) continue;
        if (require_mtp and (!s.mtp_ready or s.pos != s.tokens.len or s.mtp_pos + 1 != s.pos)) continue;
        if (std.mem.eql(u32, s.tokens, prompt_ids[0..s.tokens.len])) {
            const same_sess = (session_tag != 0 and s.session_tag == session_tag);
            if (s.tokens.len > best_len or (s.tokens.len == best_len and same_sess and !best_same_session)) {
                best_len = s.tokens.len;
                best_idx = i;
                best_same_session = same_sess;
            }
        }
    }
    return best_idx;
}

/// Choose a target slot to store `incoming_tokens`, or `null` to skip archiving.
/// Rules:
///   1. Never touch `pinned_slot`.
///   2. If an identical token sequence is already archived, return `null` (already cached).
///   3. If an unpinned slot holds a strict prefix ancestor of `incoming_tokens`, supersede it in place!
///   4. Otherwise use the first empty slot `< max_slots`.
///   5. When full, pick the unpinned slot minimizing `tokens.len / (1 + age_rank)` (cost-weighted LRU),
///      skipping archival if `incoming_tokens * 2 < victim_score` so tiny side prompts never evict deep sessions.
pub fn chooseArchiveSlot(
    slots: []const ?SlotView,
    max_slots: usize,
    incoming_tokens: []const u32,
    pinned_slot: ?usize,
) ?usize {
    const cap = @min(max_slots, slots.len);
    if (cap == 0 or incoming_tokens.len < MIN_ARCHIVE_TOKENS) return null;

    // 1. Check duplicate (exact match) or strict-prefix ancestor (same growing lineage)
    var best_ancestor: ?usize = null;
    var best_ancestor_len: usize = 0;
    var first_empty: ?usize = null;

    for (0..cap) |i| {
        const opt = slots[i];
        if (opt == null) {
            if (first_empty == null and (pinned_slot == null or pinned_slot.? != i)) {
                first_empty = i;
            }
            continue;
        }
        const s = opt.?;
        if (s.tokens.len == incoming_tokens.len and std.mem.eql(u32, s.tokens, incoming_tokens)) {
            return null; // Already archived verbatim!
        }
        if (pinned_slot != null and pinned_slot.? == i) continue;
        if (s.tokens.len < incoming_tokens.len and std.mem.eql(u32, s.tokens, incoming_tokens[0..s.tokens.len])) {
            if (s.tokens.len > best_ancestor_len) {
                best_ancestor_len = s.tokens.len;
                best_ancestor = i;
            }
        }
    }

    if (best_ancestor) |anc| return anc;
    if (first_empty) |emp| return emp;

    // Full: compute cost-weighted LRU retention score among unpinned slots.
    var victim_idx: ?usize = null;
    var victim_score: u64 = std.math.maxInt(u64);
    var victim_seq: u64 = std.math.maxInt(u64);

    for (0..cap) |i| {
        if (pinned_slot != null and pinned_slot.? == i) continue;
        const s = slots[i] orelse continue;
        // age_rank = number of other unpinned occupied slots with strictly newer last_used_seq
        var age_rank: u64 = 0;
        for (0..cap) |j| {
            if (j == i or (pinned_slot != null and pinned_slot.? == j)) continue;
            const sj = slots[j] orelse continue;
            if (sj.last_used_seq > s.last_used_seq) age_rank += 1;
        }
        const score: u64 = @as(u64, s.tokens.len) / (1 + age_rank);
        if (score < victim_score or (score == victim_score and s.last_used_seq < victim_seq)) {
            victim_score = score;
            victim_seq = s.last_used_seq;
            victim_idx = i;
        }
    }

    const v = victim_idx orelse return null;
    if (@as(u64, incoming_tokens.len) * 2 < victim_score) {
        return null;
    }
    return v;
}

test "buildCompactSpans Q8_0 48K + MTP exact layout and bounds" {
    var spans: [MAX_SPANS]SpanCopy = undefined;
    const res = try buildCompactSpans(&spans, 10, 2, 256, 65536, 48000, 47999, true);
    try std.testing.expectEqual(@as(usize, 88), res.count);
    // ~523.7 MiB for 10 trunk + 1 MTP layers at 48K Q8_0
    try std.testing.expect(res.total_bytes > 520 * 1024 * 1024 and res.total_bytes < 530 * 1024 * 1024);
    // Verify monotonic non-overlapping arch_off and 256-byte alignment
    var prev_end: u64 = 0;
    for (spans[0..res.count]) |sp| {
        try std.testing.expectEqual(@as(u64, 0), sp.arch_off & 255);
        try std.testing.expect(sp.arch_off >= prev_end);
        try std.testing.expect(sp.arch_off + sp.len <= res.total_bytes);
        prev_end = sp.arch_off + sp.len;
    }
}

test "buildCompactSpans BF16 no MTP" {
    var spans: [MAX_SPANS]SpanCopy = undefined;
    const res = try buildCompactSpans(&spans, 10, 2, 256, 65536, 1000, 0, false);
    try std.testing.expectEqual(@as(usize, 40), res.count);
    try std.testing.expectEqual(@as(u64, 10 * 2 * 2 * 1000 * 256 * 2), res.total_bytes);
}

test "chooseArchiveSlot protects 48K sessions from tiny side prompts and updates ancestors in place" {
    var tok_a: [48000]u32 = undefined;
    for (&tok_a, 0..) |*t, i| t.* = @intCast(i + 1);
    var tok_a_ext: [49000]u32 = undefined;
    @memcpy(tok_a_ext[0..48000], &tok_a);
    for (tok_a_ext[48000..], 0..) |*t, i| t.* = @intCast(50000 + i);
    var tok_b: [48000]u32 = undefined;
    for (&tok_b, 0..) |*t, i| t.* = @intCast(100000 + i);
    var tok_tiny: [2000]u32 = undefined;
    for (&tok_tiny, 0..) |*t, i| t.* = @intCast(200000 + i);
    var tok_mid: [11000]u32 = undefined;
    for (&tok_mid, 0..) |*t, i| t.* = @intCast(300000 + i);

    // 1. Ancestor update in place: tok_a_ext supersedes tok_a at slot 0 even with empty slots available
    var slots: [4]?SlotView = .{
        .{ .tokens = &tok_a, .session_tag = 42, .last_used_seq = 1, .mtp_ready = true, .pos = 48000, .mtp_pos = 47999 },
        null,
        null,
        null,
    };
    try std.testing.expectEqual(@as(?usize, 0), chooseArchiveSlot(&slots, 4, &tok_a_ext, null));
    // 2. Duplicate returns null
    try std.testing.expectEqual(@as(?usize, null), chooseArchiveSlot(&slots, 4, &tok_a, null));
    // 3. Pinned slot is never evicted
    try std.testing.expectEqual(@as(?usize, 1), chooseArchiveSlot(&slots, 4, &tok_a_ext, 0));

    // 4. Full archive with two 48K slots: tiny 2K prompt must NOT evict a 48K session!
    var slots2: [2]?SlotView = .{
        .{ .tokens = &tok_a, .session_tag = 42, .last_used_seq = 1, .mtp_ready = true, .pos = 48000, .mtp_pos = 47999 },
        .{ .tokens = &tok_b, .session_tag = 42, .last_used_seq = 2, .mtp_ready = true, .pos = 48000, .mtp_pos = 47999 },
    };
    // Oldest 48K score = 48000 / 2 = 24000; 2000 * 2 = 4000 < 24000 -> skip!
    try std.testing.expectEqual(@as(?usize, null), chooseArchiveSlot(&slots2, 2, &tok_tiny, null));
    // 11K compaction prompt vs 24000: 11000 * 2 = 22000 < 24000 -> still protects two 48K sessions!
    try std.testing.expectEqual(@as(?usize, null), chooseArchiveSlot(&slots2, 2, &tok_mid, null));
    // Another 48K session replaces the oldest 48K slot (slot 0)
    try std.testing.expectEqual(@as(?usize, 0), chooseArchiveSlot(&slots2, 2, &tok_a_ext, null));
    // Same-session divergent checkpoints both match by longest exact token prefix
    try std.testing.expectEqual(@as(?usize, 0), findBestMatch(&slots2, &tok_a_ext, true, 42));
}
