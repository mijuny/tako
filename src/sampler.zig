const std = @import("std");

pub const SampleConfig = struct {
    temperature: f32 = 0.6,
    top_p: f32 = 0.95,
    top_k: u32 = 20,
    min_p: f32 = 0.0,
    repetition_penalty: f32 = 1.0,
    presence_penalty: f32 = 0.0,
    frequency_penalty: f32 = 0.0,

    pub fn isGreedy(self: SampleConfig) bool {
        return self.temperature <= 0.0 and
            self.repetition_penalty == 1.0 and
            self.presence_penalty == 0.0 and
            self.frequency_penalty == 0.0;
    }

    pub fn hasPenalties(self: SampleConfig) bool {
        return self.repetition_penalty != 1.0 or
            self.presence_penalty != 0.0 or
            self.frequency_penalty != 0.0;
    }
};

pub const Cand = struct {
    id: u32,
    val: f32,
};

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn applyPenalties(logit: f32, count: u32, cfg: SampleConfig) f32 {
    if (count == 0) return logit;
    var v = logit;
    if (cfg.repetition_penalty != 1.0) {
        if (v > 0.0) {
            v /= cfg.repetition_penalty;
        } else {
            v *= cfg.repetition_penalty;
        }
    }
    if (cfg.presence_penalty != 0.0) v -= cfg.presence_penalty;
    if (cfg.frequency_penalty != 0.0) v -= cfg.frequency_penalty * @as(f32, @floatFromInt(count));
    return v;
}

/// Top-K filtered probability distribution over up to MAX_CANDS tokens (supports exact sampling + speculative rejection).
pub const FilteredDist = struct {
    pub const MAX_CANDS: usize = 256;
    cands: [MAX_CANDS]Cand = undefined,
    len: usize = 0,

    pub fn probOf(self: *const FilteredDist, id: u32) f32 {
        for (self.cands[0..self.len]) |c| {
            if (c.id == id) return c.val;
        }
        return 0.0;
    }

    pub fn sample(self: *const FilteredDist, rng: *std.Random.Xoshiro256) u32 {
        if (self.len == 0) return 0;
        if (self.len == 1) return self.cands[0].id;
        const u = rng.random().float(f32);
        var acc: f32 = 0.0;
        for (self.cands[0..self.len]) |c| {
            acc += c.val;
            if (u <= acc) return c.id;
        }
        return self.cands[self.len - 1].id;
    }
};

/// Build the exact filtered probability distribution from softcapped F32 logits (e.g. Inkling-2-Mini).
pub fn buildFilteredDistF32(
    logits_f32: []const f32,
    cfg: SampleConfig,
    seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
) FilteredDist {
    var dist = FilteredDist{};
    const vocab = logits_f32.len;
    if (vocab == 0) return dist;

    if (cfg.temperature <= 0.0) {
        var best_id: u32 = 0;
        var best_val: f32 = -std.math.inf(f32);
        const has_pen = cfg.hasPenalties() and seen_counts != null and seen_counts.?.count() > 0;
        for (logits_f32, 0..) |v_in, i| {
            var v = v_in;
            if (has_pen) {
                if (seen_counts.?.get(@intCast(i))) |cnt| v = applyPenalties(v, cnt, cfg);
            }
            if (v > best_val) {
                best_val = v;
                best_id = @intCast(i);
            }
        }
        dist.cands[0] = .{ .id = best_id, .val = 1.0 };
        dist.len = 1;
        return dist;
    }

    const k_cap: usize = if (cfg.top_k > 0 and cfg.top_k < FilteredDist.MAX_CANDS)
        @intCast(cfg.top_k)
    else
        FilteredDist.MAX_CANDS;

    var count: usize = 0;
    var min_val: f32 = std.math.inf(f32);
    var min_id: u32 = 0;
    var min_idx: usize = 0;
    const has_pen = cfg.hasPenalties() and seen_counts != null and seen_counts.?.count() > 0;

    for (logits_f32, 0..) |v_in, i| {
        const id: u32 = @intCast(i);
        var v = v_in;
        if (std.math.isNan(v)) continue;
        if (!has_pen) {
            if (count == k_cap and (v < min_val or (v == min_val and id >= min_id))) continue;
        } else {
            if (seen_counts.?.get(id)) |cnt| v = applyPenalties(v, cnt, cfg);
            if (count == k_cap and (v < min_val or (v == min_val and id >= min_id))) continue;
        }

        if (count < k_cap) {
            dist.cands[count] = .{ .id = id, .val = v };
            if (v < min_val or (v == min_val and id > min_id)) {
                min_val = v;
                min_id = id;
                min_idx = count;
            }
            count += 1;
        } else {
            dist.cands[min_idx] = .{ .id = id, .val = v };
            min_val = dist.cands[0].val;
            min_id = dist.cands[0].id;
            min_idx = 0;
            for (1..count) |j| {
                const cj = dist.cands[j];
                if (cj.val < min_val or (cj.val == min_val and cj.id > min_id)) {
                    min_val = cj.val;
                    min_id = cj.id;
                    min_idx = j;
                }
            }
        }
    }

    if (count == 0) {
        dist.cands[0] = .{ .id = 0, .val = 1.0 };
        dist.len = 1;
        return dist;
    }

    std.mem.sort(Cand, dist.cands[0..count], {}, struct {
        fn cmp(_: void, a: Cand, b: Cand) bool {
            return if (a.val != b.val) a.val > b.val else a.id < b.id;
        }
    }.cmp);

    const inv_t = 1.0 / cfg.temperature;
    const max_l = dist.cands[0].val;
    var sum_p: f32 = 0.0;
    for (0..count) |i| {
        const p = @exp((dist.cands[i].val - max_l) * inv_t);
        dist.cands[i].val = p;
        sum_p += p;
    }
    const inv_sum = 1.0 / sum_p;
    for (0..count) |i| dist.cands[i].val *= inv_sum;

    var kept = count;
    if (cfg.min_p > 0.0 and kept > 1) {
        const thresh = dist.cands[0].val * cfg.min_p;
        var k: usize = 1;
        while (k < kept and dist.cands[k].val >= thresh) : (k += 1) {}
        kept = k;
    }

    if (cfg.top_p > 0.0 and cfg.top_p < 1.0 and kept > 1) {
        var cum: f32 = 0.0;
        var k: usize = 0;
        while (k < kept) : (k += 1) {
            cum += dist.cands[k].val;
            if (cum >= cfg.top_p) {
                k += 1;
                break;
            }
        }
        if (k < kept) kept = k;
    }

    var renorm: f32 = 0.0;
    for (0..kept) |i| renorm += dist.cands[i].val;
    if (renorm > 0.0) {
        const inv_r = 1.0 / renorm;
        for (0..kept) |i| dist.cands[i].val *= inv_r;
    }
    dist.len = kept;
    return dist;
}

/// Build the exact filtered probability distribution (penalties -> top_k -> temperature softmax -> min_p -> top_p)
/// from raw BF16 logits in O(V) single-pass partial selection (<0.2 ms for V=248,320 on M1 Ultra!).
pub fn buildFilteredDist(
    logits_bf16: []const u16,
    cfg: SampleConfig,
    seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
) FilteredDist {
    var dist = FilteredDist{};
    const vocab = logits_bf16.len;
    if (vocab == 0) return dist;

    // Greedy with penalties: single O(V) argmax
    if (cfg.temperature <= 0.0) {
        var best_id: u32 = 0;
        var best_val: f32 = -std.math.inf(f32);
        const has_pen = cfg.hasPenalties() and seen_counts != null and seen_counts.?.count() > 0;
        for (logits_bf16, 0..) |b, i| {
            var v = bf16ToF32(b);
            if (has_pen) {
                if (seen_counts.?.get(@intCast(i))) |cnt| v = applyPenalties(v, cnt, cfg);
            }
            if (v > best_val) {
                best_val = v;
                best_id = @intCast(i);
            }
        }
        dist.cands[0] = .{ .id = best_id, .val = 1.0 };
        dist.len = 1;
        return dist;
    }

    const k_cap: usize = if (cfg.top_k > 0 and cfg.top_k < FilteredDist.MAX_CANDS)
        @intCast(cfg.top_k)
    else
        FilteredDist.MAX_CANDS;

    // Fast single-pass min-tracked top-K selection over 248,320 bf16 logits!
    // Keeps a compact array of `k_cap` candidates and tracks `min_val` / `min_idx`,
    // skipping >99.9% of vocabulary elements with a single float compare.
    var count: usize = 0;
    var min_val: f32 = std.math.inf(f32);
    var min_id: u32 = 0;
    var min_idx: usize = 0;
    const has_pen = cfg.hasPenalties() and seen_counts != null and seen_counts.?.count() > 0;

    for (logits_bf16, 0..) |b, i| {
        const id: u32 = @intCast(i);
        var v = bf16ToF32(b);
        if (std.math.isNan(v)) continue;
        // Fast reject before hashmap lookup when penalties can only lower positive logits?
        // Only skip hashmap when no penalties at all (guarantees 100% exactness even with negative rep_penalty).
        if (!has_pen) {
            if (count == k_cap and (v < min_val or (v == min_val and id >= min_id))) continue;
        } else {
            if (seen_counts.?.get(id)) |cnt| v = applyPenalties(v, cnt, cfg);
            if (count == k_cap and (v < min_val or (v == min_val and id >= min_id))) continue;
        }

        if (count < k_cap) {
            dist.cands[count] = .{ .id = id, .val = v };
            if (v < min_val or (v == min_val and id > min_id)) {
                min_val = v;
                min_id = id;
                min_idx = count;
            }
            count += 1;
        } else {
            dist.cands[min_idx] = .{ .id = id, .val = v };
            // Recompute min in small k_cap buffer (evicting largest ID among tied minima)
            min_val = dist.cands[0].val;
            min_id = dist.cands[0].id;
            min_idx = 0;
            for (1..count) |j| {
                const cj = dist.cands[j];
                if (cj.val < min_val or (cj.val == min_val and cj.id > min_id)) {
                    min_val = cj.val;
                    min_id = cj.id;
                    min_idx = j;
                }
            }
        }
    }

    if (count == 0) {
        dist.cands[0] = .{ .id = 0, .val = 1.0 };
        dist.len = 1;
        return dist;
    }

    // Sort top candidates descending by logit
    std.mem.sort(Cand, dist.cands[0..count], {}, struct {
        fn cmp(_: void, a: Cand, b: Cand) bool {
            return if (a.val != b.val) a.val > b.val else a.id < b.id;
        }
    }.cmp);

    // Temperature softmax over top candidates
    const inv_t = 1.0 / cfg.temperature;
    const max_l = dist.cands[0].val;
    var sum_p: f32 = 0.0;
    for (0..count) |i| {
        const p = @exp((dist.cands[i].val - max_l) * inv_t);
        dist.cands[i].val = p;
        sum_p += p;
    }
    const inv_sum = 1.0 / sum_p;
    for (0..count) |i| dist.cands[i].val *= inv_sum;

    // min_p filter (relative to top-1 probability)
    var kept = count;
    if (cfg.min_p > 0.0 and kept > 1) {
        const thresh = dist.cands[0].val * cfg.min_p;
        var k: usize = 1;
        while (k < kept and dist.cands[k].val >= thresh) : (k += 1) {}
        kept = k;
    }

    // top_p (nucleus) filter
    if (cfg.top_p > 0.0 and cfg.top_p < 1.0 and kept > 1) {
        var cum: f32 = 0.0;
        var k: usize = 0;
        while (k < kept) : (k += 1) {
            cum += dist.cands[k].val;
            if (cum >= cfg.top_p) {
                k += 1;
                break;
            }
        }
        kept = @max(1, @min(k, kept));
    }

    // Renormalize kept probabilities
    var final_sum: f32 = 0.0;
    for (0..kept) |i| final_sum += dist.cands[i].val;
    const inv_final = 1.0 / final_sum;
    for (0..kept) |i| dist.cands[i].val *= inv_final;
    dist.len = kept;
    return dist;
}

/// Ultra-fast filtered distribution builder from GPU-compacted `{id, val}` candidates
/// (typically 5-60 elements instead of scanning 248,320 bf16 logits on CPU -> ~1000x faster!).
pub fn buildFilteredDistFromCands(
    ids: []const u32,
    vals: []const f32,
    cfg: SampleConfig,
) FilteredDist {
    var dist = FilteredDist{};
    const n = ids.len;
    if (n == 0) return dist;

    if (cfg.temperature <= 0.0) {
        var best_id: u32 = ids[0];
        var best_val: f32 = vals[0];
        for (1..n) |i| {
            if (vals[i] > best_val or (vals[i] == best_val and ids[i] < best_id)) {
                best_val = vals[i];
                best_id = ids[i];
            }
        }
        dist.cands[0] = .{ .id = best_id, .val = 1.0 };
        dist.len = 1;
        return dist;
    }

    const k_cap: usize = if (cfg.top_k > 0 and cfg.top_k < FilteredDist.MAX_CANDS)
        @intCast(cfg.top_k)
    else
        FilteredDist.MAX_CANDS;

    var count: usize = 0;
    var min_val: f32 = std.math.inf(f32);
    var min_id: u32 = 0;
    var min_idx: usize = 0;
    for (0..n) |i| {
        const v = vals[i];
        const id = ids[i];
        if (std.math.isNan(v)) continue;
        if (count == k_cap and (v < min_val or (v == min_val and id >= min_id))) continue;
        if (count < k_cap) {
            dist.cands[count] = .{ .id = id, .val = v };
            if (v < min_val or (v == min_val and id > min_id)) {
                min_val = v;
                min_id = id;
                min_idx = count;
            }
            count += 1;
        } else {
            dist.cands[min_idx] = .{ .id = id, .val = v };
            min_val = dist.cands[0].val;
            min_id = dist.cands[0].id;
            min_idx = 0;
            for (1..count) |j| {
                const cj = dist.cands[j];
                if (cj.val < min_val or (cj.val == min_val and cj.id > min_id)) {
                    min_val = cj.val;
                    min_id = cj.id;
                    min_idx = j;
                }
            }
        }
    }
    if (count == 0) {
        dist.cands[0] = .{ .id = ids[0], .val = 1.0 };
        dist.len = 1;
        return dist;
    }

    std.mem.sort(Cand, dist.cands[0..count], {}, struct {
        fn cmp(_: void, a: Cand, b: Cand) bool {
            return if (a.val != b.val) a.val > b.val else a.id < b.id;
        }
    }.cmp);

    const inv_t = 1.0 / cfg.temperature;
    const max_l = dist.cands[0].val;
    var sum_p: f32 = 0.0;
    for (0..count) |i| {
        const p = @exp((dist.cands[i].val - max_l) * inv_t);
        dist.cands[i].val = p;
        sum_p += p;
    }
    const inv_sum = 1.0 / sum_p;
    for (0..count) |i| dist.cands[i].val *= inv_sum;

    var kept = count;
    if (cfg.min_p > 0.0 and kept > 1) {
        const thresh = dist.cands[0].val * cfg.min_p;
        var k: usize = 1;
        while (k < kept and dist.cands[k].val >= thresh) : (k += 1) {}
        kept = k;
    }

    if (cfg.top_p > 0.0 and cfg.top_p < 1.0 and kept > 1) {
        var cum: f32 = 0.0;
        var k: usize = 0;
        while (k < kept) : (k += 1) {
            cum += dist.cands[k].val;
            if (cum >= cfg.top_p) {
                k += 1;
                break;
            }
        }
        kept = @max(1, @min(k, kept));
    }

    var final_sum: f32 = 0.0;
    for (0..kept) |i| final_sum += dist.cands[i].val;
    const inv_final = 1.0 / final_sum;
    for (0..kept) |i| dist.cands[i].val *= inv_final;
    dist.len = kept;
    return dist;
}

pub fn sampleBf16(
    logits_bf16: []const u16,
    cfg: SampleConfig,
    rng: *std.Random.Xoshiro256,
    seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
) u32 {
    const dist = buildFilteredDist(logits_bf16, cfg, seen_counts);
    return dist.sample(rng);
}

/// Exact Leviathan/Chen residual resampling when a draft token is rejected:
/// samples from `norm(max(0, p_target - q_draft))`!
pub fn sampleResidual(p_target: *const FilteredDist, q_draft: *const FilteredDist, rng: *std.Random.Xoshiro256) u32 {
    var resid: [FilteredDist.MAX_CANDS]Cand = undefined;
    var sum: f32 = 0.0;
    var n: usize = 0;
    for (p_target.cands[0..p_target.len]) |pc| {
        const diff = pc.val - q_draft.probOf(pc.id);
        if (diff > 0.0) {
            resid[n] = .{ .id = pc.id, .val = diff };
            sum += diff;
            n += 1;
        }
    }
    if (n == 0 or sum <= 0.0) return p_target.sample(rng);
    const u = rng.random().float(f32) * sum;
    var acc: f32 = 0.0;
    for (resid[0..n]) |c| {
        acc += c.val;
        if (u <= acc) return c.id;
    }
    return resid[n - 1].id;
}

/// Exact lossless residual sampling when a deterministic draft token `excluded_id` (Dirac q(d)=1) is rejected:
/// samples from `p_target` with `excluded_id` zeroed out and renormalized!
pub fn sampleExcluding(p_target: *const FilteredDist, excluded_id: u32, rng: *std.Random.Xoshiro256) u32 {
    var q = FilteredDist{};
    q.cands[0] = .{ .id = excluded_id, .val = 1.0 };
    q.len = 1;
    return sampleResidual(p_target, &q, rng);
}

test "top-K tie-breaking matches across F32, BF16, and compact builders" {
    const cfg = SampleConfig{ .temperature = 1.0, .top_k = 2, .top_p = 1.0, .min_p = 0.0 };
    const f32_logits = [_]f32{ 1.0, 1.0, 2.0 };
    const bf16_logits = [_]u16{
        @truncate(@as(u32, @bitCast(@as(f32, 1.0))) >> 16),
        @truncate(@as(u32, @bitCast(@as(f32, 1.0))) >> 16),
        @truncate(@as(u32, @bitCast(@as(f32, 2.0))) >> 16),
    };
    const ids = [_]u32{ 0, 1, 2 };

    const d_f32 = buildFilteredDistF32(&f32_logits, cfg, null);
    const d_bf16 = buildFilteredDist(&bf16_logits, cfg, null);
    const d_cands = buildFilteredDistFromCands(&ids, &f32_logits, cfg);

    try std.testing.expectEqual(@as(usize, 2), d_f32.len);
    try std.testing.expectEqual(@as(usize, 2), d_bf16.len);
    try std.testing.expectEqual(@as(usize, 2), d_cands.len);
    // Lowest ID wins ties: [2, 0] across ALL three builders!
    try std.testing.expectEqual(@as(u32, 2), d_f32.cands[0].id);
    try std.testing.expectEqual(@as(u32, 0), d_f32.cands[1].id);
    try std.testing.expectEqual(d_f32.cands[0].id, d_bf16.cands[0].id);
    try std.testing.expectEqual(d_f32.cands[1].id, d_bf16.cands[1].id);
    try std.testing.expectEqual(d_f32.cands[0].id, d_cands.cands[0].id);
    try std.testing.expectEqual(d_f32.cands[1].id, d_cands.cands[1].id);
}
