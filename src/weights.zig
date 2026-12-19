//! Bare-metal GPU weight store over `hal.Device`.
//!
//! Streams sharded `.safetensors` checkpoints directly into `vram_local` slabs
//! via a reusable `64 MiB` `host_upload_wc` staging buffer and hardware Copy Engine,
//! with graceful spillover to UVM-mapped pinned system RAM (`host_coherent`) when
//! VRAM budget is exceeded. Zero Vulkan, zero CUDA runtime, zero libc.

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const hal = @import("hal/device.zig");
const safetensors = @import("safetensors.zig");
const tako_cache = @import("pack/tako_cache.zig");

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

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF +% lsb);
    return @truncate(rounded >> 16);
}

/// Exact OCP FP8 E4M3FN -> IEEE-754 float32 (mirrors GPU `fp8_e4m3_to_f32`).
pub fn fp8E4m3ToF32(b: u8) f32 {
    const u: u32 = b;
    const sign = (u & 0x80) << 24;
    const exp = (u >> 3) & 0xF;
    const mant = u & 7;
    if (exp != 0) {
        return @bitCast(sign | ((exp + 120) << 23) | (mant << 20));
    }
    const sub: f32 = @as(f32, @floatFromInt(mant)) * 0.001953125;
    return @bitCast(sign | @as(u32, @bitCast(sub)));
}

/// Exact IEEE-754 float32 -> OCP FP8 E4M3FN (round-to-nearest-even, never emits NaN 0x7F/0xFF).
pub inline fn f32ToFp8E4m3Fn(v: f32) u8 {
    const bits: u32 = @bitCast(v);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const abs_bits: u32 = bits & 0x7FFF_FFFF;
    const abs_v: f32 = @bitCast(abs_bits);
    if (abs_v == 0.0 or std.math.isNan(abs_v)) return sign;
    if (abs_v >= 448.0) return sign | 0x7E;
    if (abs_v < 0.015625) {
        // Subnormal: multiples of 2^-9 with round-to-nearest-even
        const scaled = abs_v * 512.0;
        const fl = @floor(scaled);
        const frac = scaled - fl;
        var qi: u32 = @intFromFloat(fl);
        if (frac > 0.5 or (frac == 0.5 and (qi & 1) == 1)) qi += 1;
        if (qi >= 8) return sign | 0x08;
        return sign | @as(u8, @intCast(qi));
    }
    const f_exp: i32 = @intCast((abs_bits >> 23) & 0xFF);
    const f_mant: u32 = abs_bits & 0x7F_FFFF;
    const lsb: u32 = (f_mant >> 20) & 1;
    const rounded: u32 = f_mant + (0x7_FFFF + lsb);
    var e4: u32 = @intCast(f_exp - 120);
    var m3: u32 = rounded >> 20;
    if (m3 == 8) {
        m3 = 0;
        e4 += 1;
    }
    if (e4 > 15 or (e4 == 15 and m3 > 6)) return sign | 0x7E;
    return sign | @as(u8, @intCast((e4 << 3) | m3));
}

/// Quantize a row-major BF16 `[M, K]` matrix (`K % 32 == 0`) into contiguous block-32 OCP FP8 E4M3FN
/// weights (`dst_fp8[M * K]`) and `UE8M0` scales (`dst_scales[M * (K/32)]`).
/// Rejects non-finite (NaN/Inf) source weights and reads BF16 bytes safely without alignment assumptions.
pub fn quantizeBf16ToFp8Block32(src_bf16_bytes: []const u8, dst_fp8: []u8, dst_scales: []u8) !void {
    if ((src_bf16_bytes.len & 63) != 0) return error.InvalidBlockSize;
    const n_elems = src_bf16_bytes.len >> 1;
    const n_blocks = n_elems >> 5;
    if (dst_fp8.len != n_elems or dst_scales.len != n_blocks) return error.BufferLengthMismatch;

    for (0..n_blocks) |blk| {
        const base = blk << 5;
        var vals: [32]f32 = undefined;
        var amax: f32 = 0.0;
        for (0..32) |i| {
            const byte_off = (base + i) << 1;
            const raw_u16 = std.mem.readInt(u16, src_bf16_bytes[byte_off..][0..2], .little);
            const v = bf16ToF32(raw_u16);
            if (!std.math.isFinite(v)) return error.NonFiniteWeight;
            vals[i] = v;
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        if (amax == 0.0) {
            dst_scales[blk] = 0;
            @memset(dst_fp8[base .. base + 32], 0);
            continue;
        }
        const need: f32 = amax * (1.0 / 448.0);
        const nbits: u32 = @bitCast(need);
        var s_exp: u32 = (nbits >> 23) & 0xFF;
        if ((nbits & 0x7F_FFFF) != 0) s_exp += 1;
        if (s_exp < 1) s_exp = 1;
        if (s_exp > 254) s_exp = 254;
        dst_scales[blk] = @intCast(s_exp);
        const inv_scale: f32 = @bitCast((254 - s_exp) << 23);
        for (0..32) |i| {
            dst_fp8[base + i] = f32ToFp8E4m3Fn(vals[i] * inv_scale);
        }
    }
}

pub fn readAllFileLinux(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    comptime std.debug.assert(builtin.os.tag == .linux);
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);

    const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(open_rc) != .SUCCESS) return error.FileOpenFailed;
    const fd: i32 = @intCast(open_rc);
    defer _ = linux.close(fd);

    var stx: linux.Statx = undefined;
    const st_rc = linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true }, &stx);
    if (linux.errno(st_rc) != .SUCCESS) return error.StatFailed;

    const len: usize = @intCast(stx.size);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);

    var off: usize = 0;
    while (off < len) {
        const rc = linux.read(fd, buf.ptr + off, len - off);
        const err = linux.errno(rc);
        if (err != .SUCCESS) {
            if (err == .INTR) continue;
            return error.ReadFailed;
        }
        if (rc == 0) return error.ReadFailed;
        off += rc;
    }
    return buf;
}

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

    pub fn initWithReserve(allocator: std.mem.Allocator, dev: *hal.Device, vram_reserve_bytes: u64) !WeightStore {
        const free_vram = try dev.queryFreeVram();
        const budget: u64 = if (free_vram > vram_reserve_bytes)
            free_vram - vram_reserve_bytes
        else
            0;
        return .{
            .allocator = allocator,
            .dev = dev,
            .vram_budget_bytes = budget,
            .map = std.StringHashMap(TensorGpu).init(allocator),
        };
    }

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
        const dst_slice = slab.hostSlice().?[@intCast(off) .. @intCast(off + src.len)];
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
                        try quantizeBf16ToFp8Block32(src, tmp[0..n_elems], tmp[s_off .. s_off + n_blocks]);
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

test "OCP FP8 E4M3FN + UE8M0 block-32 quantization exactness" {
    try std.testing.expectEqual(@as(u8, 0x38), f32ToFp8E4m3Fn(1.0));
    try std.testing.expectEqual(@as(f32, 1.0), fp8E4m3ToF32(0x38));
    try std.testing.expectEqual(@as(u8, 0x7E), f32ToFp8E4m3Fn(448.0));
    try std.testing.expectEqual(@as(f32, 448.0), fp8E4m3ToF32(0x7E));
    try std.testing.expectEqual(@as(u8, 0xBE), f32ToFp8E4m3Fn(-1.75));
    try std.testing.expectEqual(@as(f32, -1.75), fp8E4m3ToF32(0xBE));
    try std.testing.expectEqual(@as(u8, 0x08), f32ToFp8E4m3Fn(0.015625));
    try std.testing.expectEqual(@as(f32, 0.015625), fp8E4m3ToF32(0x08));
    try std.testing.expectEqual(@as(u8, 0x01), f32ToFp8E4m3Fn(0.001953125));
    try std.testing.expectEqual(@as(f32, 0.001953125), fp8E4m3ToF32(0x01));

    var bf16_row: [32]u16 = undefined;
    for (0..32) |i| {
        const v: f32 = (@as(f32, @floatFromInt(i)) - 15.5) * 0.03125;
        bf16_row[i] = f32ToBf16(v);
    }
    var fp8_out: [32]u8 = undefined;
    var sc_out: [1]u8 = undefined;
    try quantizeBf16ToFp8Block32(std.mem.sliceAsBytes(&bf16_row), &fp8_out, &sc_out);
    const sc: f32 = @bitCast(@as(u32, sc_out[0]) << 23);
    for (0..32) |i| {
        const orig = bf16ToF32(bf16_row[i]);
        const dec = fp8E4m3ToF32(fp8_out[i]) * sc;
        try std.testing.expect(@abs(dec - orig) <= @max(@abs(orig) * 0.07, 1e-4));
    }

    // Odd-byte unaligned slice must work safely without UB, and NaN must be rejected
    var odd_buf: [65]u8 = undefined;
    @memcpy(odd_buf[1..65], std.mem.sliceAsBytes(&bf16_row));
    try quantizeBf16ToFp8Block32(odd_buf[1..65], &fp8_out, &sc_out);
    odd_buf[1] = 0xC0;
    odd_buf[2] = 0x7F; // BF16 quiet NaN (0x7FC0 LE)
    try std.testing.expectError(error.NonFiniteWeight, quantizeBf16ToFp8Block32(odd_buf[1..65], &fp8_out, &sc_out));
}
