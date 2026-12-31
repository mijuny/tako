//! Dual-ANE Hybrid A+ Prefill Executor for Mistral 5 Nano (`S=1024`).
//!
//! Pure-Zig, zero-libc, statically embedded weightless H13 templates (`76.2 KiB`).
//! Streams real Block-32 FP8 weights from `GEM_WRITEBACK` dense slabs directly into
//! pre-mapped `map_mode=3` ANE BOs (`184.3 MiB/die = 368.6 MiB` total) with futex-parked
//! NEON worker threads (`0%` idle CPU) and automatic quarantine on error or non-finite output.

const std = @import("std");
const ane = @import("../../hal/apple/ane_device.zig");
const tmpls = @import("../../hal/apple/ane_templates.zig");
const m5_common = @import("../mistral5_common.zig");

const DIM: usize = m5_common.DIM; // 3072
const GDP_Q_DIM: usize = m5_common.GDP_Q_DIM; // 3072
const GDP_K_DIM: usize = m5_common.GDP_K_DIM; // 9216
const GDP_V_DIM: usize = m5_common.GDP_V_DIM; // 4608
const GDP_O_DIM: usize = m5_common.GDP_O_DIM; // 1536
const MQA_Q_DIM: usize = m5_common.MQA_Q_DIM; // 4096
const MOE_SHARED_INTER: usize = m5_common.MOE_SHARED_INTER; // 4096

pub const Fp8HostMat = struct {
    w: [*]const u8,
    s: [*]const u8,
};

pub const WindowStats = struct {
    max_abs_x: f32 = 0,
    max_abs_y: f32 = 0,
    non_finite: u32 = 0,

    inline fn addMerge(self: *WindowStats, r: ane.AneNeonPool.OpResult) void {
        self.max_abs_y = @max(self.max_abs_y, r.max_abs);
        self.non_finite += r.non_finite;
    }
};

const TmplPair = [2]ane.AneTemplate;
const MergeTarget = ane.AneNeonPool.MergeOutTarget;

pub const M5AnePrefillRig = struct {
    dev0: ane.AneDevice = .{},
    dev1: ane.AneDevice = .{},
    sub: ane.DualSubmitter = .{},
    pool: ane.AneNeonPool = .{},

    t8k_k2: TmplPair = undefined,
    t8k_k1: TmplPair = undefined,
    t2k_k2: TmplPair = undefined,
    t2k_k1: TmplPair = undefined,
    t4k_k2: TmplPair = undefined,
    t4k_k1: TmplPair = undefined,
    t3k_k2: TmplPair = undefined,

    sh_w2_part0_d0: []f16 = &.{},
    sh_w2_part0_d1: []f16 = &.{},

    quarantined: bool = false,
    sh_w1_prepack_inflight: bool = false,
    sh_w1_prepacked: bool = false,
    wo_prepacked: bool = false,
    total_bytes: u64 = 0,

    // Cumulative telemetry across requests
    max_abs_x: f32 = 0,
    max_abs_y: f32 = 0,
    total_non_finite: u64 = 0,
    chunks_executed: u64 = 0,
    prof_open_ns: u64 = 0,
    prof_gdp_split_ns: u64 = 0,
    prof_gdp_ane_ns: u64 = 0,
    prof_w1_ane_ns: u64 = 0,
    prof_w1_total_ns: u64 = 0,
    prof_mid_ns: u64 = 0,
    prof_w2_ane_ns: u64 = 0,
    prof_w2_total_ns: u64 = 0,
    prof_post_ns: u64 = 0,

    const TMPL_SPECS = .{
        .{ "t8k_k2", tmpls.M256_K2048_N8192 },
        .{ "t8k_k1", tmpls.M256_K1024_N8192 },
        .{ "t2k_k2", tmpls.M256_K2048_N2048 },
        .{ "t2k_k1", tmpls.M256_K1024_N2048 },
        .{ "t4k_k2", tmpls.M256_K2048_N4096 },
        .{ "t4k_k1", tmpls.M256_K1024_N4096 },
        .{ "t3k_k2", tmpls.M256_K2048_N3072 },
    };

    pub fn init(self: *M5AnePrefillRig, alloc: std.mem.Allocator) !void {
        self.* = .{};
        self.dev0 = try ane.AneDevice.open("/dev/accel/accel0");
        errdefer self.dev0.close();
        self.dev1 = try ane.AneDevice.open("/dev/accel/accel1");
        errdefer self.dev1.close();

        var loaded: usize = 0;
        errdefer {
            inline for (TMPL_SPECS, 0..) |sp, idx| {
                if (idx < loaded) {
                    const pair = &@field(self, sp[0]);
                    pair[0].deinit(&self.dev0);
                    pair[1].deinit(&self.dev1);
                }
            }
        }
        inline for (TMPL_SPECS) |sp| {
            _ = try tmpls.validateEntry(sp[1]);
            var t0 = try ane.AneTemplate.initFromCompactBytes(&self.dev0, sp[1].bytes, sp[1].ping_pong);
            errdefer t0.deinit(&self.dev0);
            const t1 = try ane.AneTemplate.initFromCompactBytes(&self.dev1, sp[1].bytes, sp[1].ping_pong);
            @field(self, sp[0]) = .{ t0, t1 };
            loaded += 1;
        }

        self.sh_w2_part0_d0 = try alloc.alloc(f16, 256 * DIM);
        errdefer alloc.free(self.sh_w2_part0_d0);
        self.sh_w2_part0_d1 = try alloc.alloc(f16, 256 * DIM);
        errdefer alloc.free(self.sh_w2_part0_d1);

        try self.sub.init(&self.dev0, &self.dev1);
        errdefer self.sub.deinit();
        const cpus = std.Thread.getCpuCount() catch 8;
        try self.pool.init(if (cpus >= 16) 12 else @min(cpus, 8));
        self.total_bytes = @as(u64, self.dev0.total_bytes) + @as(u64, self.dev1.total_bytes);
    }

    /// Tear down ANE threads and BOs; returns bytes intentionally retained if either die was quarantined.
    pub const TeardownResult = struct {
        retained_bytes: u64,
        retained_bos: usize,
        quarantined: bool,
    };

    /// Zero all ANE activation/scratch channel BOs and host staging slices on healthy dies.
    pub fn scrubActivationBuffers(self: *M5AnePrefillRig) void {
        self.finishPrepackSharedW1();
        if (self.sh_w2_part0_d0.len > 0) std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.sh_w2_part0_d0));
        if (self.sh_w2_part0_d1.len > 0) std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.sh_w2_part0_d1));
        inline for (TMPL_SPECS) |sp| {
            const pair = &@field(self, sp[0]);
            pair[0].scrubDataChannels(&self.dev0);
            pair[1].scrubDataChannels(&self.dev1);
        }
    }

    pub fn deinitAndReport(self: *M5AnePrefillRig, alloc: std.mem.Allocator) TeardownResult {
        self.finishPrepackSharedW1();
        self.pool.deinit();
        self.sub.deinit();
        if (self.sh_w2_part0_d0.len > 0) alloc.free(self.sh_w2_part0_d0);
        if (self.sh_w2_part0_d1.len > 0) alloc.free(self.sh_w2_part0_d1);
        comptime var rev = TMPL_SPECS.len;
        inline while (rev > 0) {
            rev -= 1;
            const pair = &@field(self, TMPL_SPECS[rev][0]);
            pair[0].deinit(&self.dev0);
            pair[1].deinit(&self.dev1);
        }
        const res: TeardownResult = .{
            .retained_bytes = @as(u64, self.dev0.total_bytes) + @as(u64, self.dev1.total_bytes),
            .retained_bos = self.dev0.active_bos + self.dev1.active_bos,
            .quarantined = self.dev0.quarantined or self.dev1.quarantined,
        };
        if (!self.dev0.quarantined) self.dev0.close();
        if (!self.dev1.quarantined) self.dev1.close();
        self.* = .{};
        return res;
    }

    pub fn deinit(self: *M5AnePrefillRig, alloc: std.mem.Allocator) u64 {
        return self.deinitAndReport(alloc).retained_bytes;
    }

    pub fn setHot(self: *M5AnePrefillRig, is_hot: bool) void {
        self.pool.setHot(is_hot);
        self.sub.setHot(is_hot);
    }

    pub fn activeBos(self: *const M5AnePrefillRig) usize {
        return self.dev0.active_bos + self.dev1.active_bos;
    }

    // -------------------------------------------------------------------------
    // Shared low-level ANE pack / stage / dual-submit / merge helpers
    // -------------------------------------------------------------------------

    fn finishWindow(self: *M5AnePrefillRig, st: WindowStats) !WindowStats {
        if (st.max_abs_x > self.max_abs_x) self.max_abs_x = st.max_abs_x;
        if (st.max_abs_y > self.max_abs_y) self.max_abs_y = st.max_abs_y;
        self.total_non_finite += st.non_finite;
        if (st.non_finite > 0 or st.max_abs_x >= 32768.0 or st.max_abs_y >= 32768.0) {
            self.quarantined = true;
            return error.AneNonFinite;
        }
        return st;
    }

    inline fn execDualChecked(self: *M5AnePrefillRig, pair: *const TmplPair, slot: u1) !void {
        self.sub.execDual(&pair[0], &pair[1], slot) catch |err| {
            self.quarantined = true;
            return err;
        };
    }

    inline fn execDualWithPack(self: *M5AnePrefillRig, pair: *const TmplPair, slot: u1, pack: ane.PackSpec) !void {
        self.pool.startPackFp8(pack);
        const res = self.sub.execDual(&pair[0], &pair[1], slot);
        _ = self.pool.waitOp();
        res catch |err| {
            self.quarantined = true;
            return err;
        };
    }

    fn makePack1(mat: Fp8HostMat, n_rows: usize, full_k: usize, k_off: usize, k_len: usize, pair: *const TmplPair, slot: u1) ane.PackSpec {
        return .{
            .slices = .{ .{ .fp8 = mat.w, .ue8m0 = mat.s, .row_start = 0, .row_count = n_rows, .full_k = full_k }, undefined },
            .num_slices = 1,
            .k_offset = k_off,
            .k_len = k_len,
            .n_total = n_rows,
            .dst0 = pair[0].weightSlice(slot),
            .dst1 = pair[1].weightSlice(slot),
        };
    }

    fn makePack2(s0: ane.Fp8Slice, s1: ane.Fp8Slice, k_off: usize, k_len: usize, pair: *const TmplPair, slot: u1) ane.PackSpec {
        return .{
            .slices = .{ s0, s1 },
            .num_slices = 2,
            .k_offset = k_off,
            .k_len = k_len,
            .n_total = s0.row_count + s1.row_count,
            .dst0 = pair[0].weightSlice(slot),
            .dst1 = pair[1].weightSlice(slot),
        };
    }

    inline fn stageXSpec(x_bf16: [*]const u16, tok_base: usize, tk2: *const TmplPair, tk1: *const TmplPair) ane.AneNeonPool.StageXSpec {
        return .{
            .src_bf16 = x_bf16,
            .tok_base = tok_base,
            .full_k = DIM,
            .dst0_k2 = tk2[0].inputF16().ptr,
            .dst1_k2 = tk2[1].inputF16().ptr,
            .dst0_k1 = tk1[0].inputF16().ptr,
            .dst1_k1 = tk1[1].inputF16().ptr,
        };
    }

    inline fn mergeSpec2(
        tk2: *const TmplPair,
        tk1: *const TmplPair,
        tok_base: usize,
        n_total: usize,
        targets: [2]MergeTarget,
        num_targets: usize,
    ) ane.AneNeonPool.MergeBf16Spec {
        return .{
            .src0_a = tk2[0].outputF16().ptr,
            .src0_b = tk1[0].outputF16().ptr,
            .src1_a = tk2[1].outputF16().ptr,
            .src1_b = tk1[1].outputF16().ptr,
            .tok_base = tok_base,
            .n_total = n_total,
            .targets = targets,
            .num_targets = num_targets,
        };
    }

    fn copyShW2Buffers(self: *M5AnePrefillRig) void {
        self.pool.copyShW2(.{
            .out0 = self.t3k_k2[0].outputF16().ptr,
            .out1 = self.t3k_k2[1].outputF16().ptr,
            .part0_d0 = self.sh_w2_part0_d0.ptr,
            .part0_d1 = self.sh_w2_part0_d1.ptr,
            .tmp_k1_d0 = self.t4k_k2[0].inputF16().ptr,
            .tmp_k1_d1 = self.t4k_k2[1].inputF16().ptr,
            .in_d0 = self.t3k_k2[0].inputF16().ptr,
            .in_d1 = self.t3k_k2[1].inputF16().ptr,
        });
    }

    const GdpPlan = struct {
        c0_k2: ane.PackSpec,
        c0_k1: ane.PackSpec,
        c1_k2: ane.PackSpec,
        c1_k1: ane.PackSpec,
        c2_k2: ane.PackSpec,
        c2_k1: ane.PackSpec,
        t0: [2]MergeTarget,
        t1: [2]MergeTarget,
        t2: [2]MergeTarget,
    };

    fn buildGdpPlan(
        self: *const M5AnePrefillRig,
        wq: Fp8HostMat,
        wk: Fp8HostMat,
        wv: Fp8HostMat,
        wo_gate: Fp8HostMat,
        q_bf16: [*]u16,
        k_bf16: [*]u16,
        v_bf16: [*]u16,
        z_bf16: [*]u16,
    ) GdpPlan {
        const s0a: ane.Fp8Slice = .{ .fp8 = wq.w, .ue8m0 = wq.s, .row_start = 0, .row_count = 3072, .full_k = DIM };
        const s0b: ane.Fp8Slice = .{ .fp8 = wk.w, .ue8m0 = wk.s, .row_start = 0, .row_count = 5120, .full_k = DIM };
        const s1a: ane.Fp8Slice = .{ .fp8 = wk.w, .ue8m0 = wk.s, .row_start = 5120, .row_count = 4096, .full_k = DIM };
        const s1b: ane.Fp8Slice = .{ .fp8 = wv.w, .ue8m0 = wv.s, .row_start = 0, .row_count = 4096, .full_k = DIM };
        const s2a: ane.Fp8Slice = .{ .fp8 = wv.w, .ue8m0 = wv.s, .row_start = 4096, .row_count = 512, .full_k = DIM };
        const s2b: ane.Fp8Slice = .{ .fp8 = wo_gate.w, .ue8m0 = wo_gate.s, .row_start = 0, .row_count = 1536, .full_k = DIM };
        return .{
            .c0_k2 = makePack2(s0a, s0b, 0, 2048, &self.t8k_k2, 0),
            .c0_k1 = makePack2(s0a, s0b, 2048, 1024, &self.t8k_k1, 0),
            .c1_k2 = makePack2(s1a, s1b, 0, 2048, &self.t8k_k2, 1),
            .c1_k1 = makePack2(s1a, s1b, 2048, 1024, &self.t8k_k1, 1),
            .c2_k2 = makePack2(s2a, s2b, 0, 2048, &self.t2k_k2, 0),
            .c2_k1 = makePack2(s2a, s2b, 2048, 1024, &self.t2k_k1, 0),
            .t0 = .{
                .{ .dst_bf16 = q_bf16, .tensor_n = GDP_Q_DIM, .col_dst_off = 0, .col_count = 3072 },
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 0, .col_count = 5120 },
            },
            .t1 = .{
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 5120, .col_count = 4096 },
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 0, .col_count = 4096 },
            },
            .t2 = .{
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 4096, .col_count = 512 },
                .{ .dst_bf16 = z_bf16, .tensor_n = GDP_O_DIM, .col_dst_off = 0, .col_count = 1536 },
            },
        };
    }

    // -------------------------------------------------------------------------
    // Window 1 & Window 2 Dual-ANE Execution Schedules
    // -------------------------------------------------------------------------

    /// Window 1 (`gdp_moe`): wq(3072) + wk(9216) + wv(4608) + wo_gate(1536) for S=1024.
    pub fn runGdpMixerProjs(
        self: *M5AnePrefillRig,
        x_bf16: [*]const u16,
        wq: Fp8HostMat,
        wk: Fp8HostMat,
        wv: Fp8HostMat,
        wo_gate: Fp8HostMat,
        q_bf16: [*]u16,
        k_bf16: [*]u16,
        v_bf16: [*]u16,
        z_bf16: [*]u16,
    ) !WindowStats {
        if (self.quarantined) return error.AneQuarantined;
        var st = WindowStats{};
        const p = self.buildGdpPlan(wq, wk, wv, wo_gate, q_bf16, k_bf16, v_bf16, z_bf16);

        self.pool.packFp8(p.c0_k2);
        self.pool.packFp8(p.c0_k1);

        // Chunk 0 Half 0 (tok 0..511) || pack Chunk 1
        st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(stageXSpec(x_bf16, 0, &self.t8k_k2, &self.t8k_k1)));
        try self.execDualWithPack(&self.t8k_k2, 0, p.c1_k2);
        try self.execDualWithPack(&self.t8k_k1, 0, p.c1_k1);
        st.addMerge(self.pool.mergeBf16(mergeSpec2(&self.t8k_k2, &self.t8k_k1, 0, 8192, p.t0, 2)));

        // Chunk 0 Half 1 (tok 512..1023) || pack Chunk 2
        st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(stageXSpec(x_bf16, 512, &self.t8k_k2, &self.t8k_k1)));
        try self.execDualWithPack(&self.t8k_k2, 0, p.c2_k2);
        try self.execDualWithPack(&self.t8k_k1, 0, p.c2_k1);
        st.addMerge(self.pool.mergeBf16(mergeSpec2(&self.t8k_k2, &self.t8k_k1, 512, 8192, p.t0, 2)));

        // Chunk 1 Half 1 (already staged in t8k inputs!)
        try self.execDualChecked(&self.t8k_k2, 1);
        try self.execDualChecked(&self.t8k_k1, 1);
        st.addMerge(self.pool.mergeBf16(mergeSpec2(&self.t8k_k2, &self.t8k_k1, 512, 8192, p.t1, 2)));

        // Stage Half 0 into t8k inputs; then run Chunk 1 Half 0 || stage Chunk 2 Half 0
        _ = self.pool.stageX(stageXSpec(x_bf16, 0, &self.t8k_k2, &self.t8k_k1));
        self.pool.stage_spec = stageXSpec(x_bf16, 0, &self.t2k_k2, &self.t2k_k1);
        self.pool.startOp(.stage_x);
        const e4 = self.sub.execDual(&self.t8k_k2[0], &self.t8k_k2[1], 1);
        _ = self.pool.waitOp();
        e4 catch |err| {
            self.quarantined = true;
            return err;
        };
        try self.execDualChecked(&self.t8k_k1, 1);

        // Merge Chunk 1 Half 0 || run Chunk 2 Half 0
        self.pool.merge_spec = mergeSpec2(&self.t8k_k2, &self.t8k_k1, 0, 8192, p.t1, 2);
        self.pool.startOp(.merge_bf16);
        const e5 = self.sub.execDual(&self.t2k_k2[0], &self.t2k_k2[1], 0);
        const e6 = if (e5) |_| self.sub.execDual(&self.t2k_k1[0], &self.t2k_k1[1], 0) else |err| err;
        const r1a = self.pool.waitOp();
        e6 catch |err| {
            self.quarantined = true;
            return err;
        };
        st.addMerge(r1a);

        // Merge Chunk 2 Half 0 + stage & run Chunk 2 Half 1
        st.addMerge(self.pool.mergeBf16(mergeSpec2(&self.t2k_k2, &self.t2k_k1, 0, 2048, p.t2, 2)));
        _ = self.pool.stageX(stageXSpec(x_bf16, 512, &self.t2k_k2, &self.t2k_k1));
        try self.execDualChecked(&self.t2k_k2, 0);
        try self.execDualChecked(&self.t2k_k1, 0);
        st.addMerge(self.pool.mergeBf16(mergeSpec2(&self.t2k_k2, &self.t2k_k1, 512, 2048, p.t2, 2)));

        return self.finishWindow(st);
    }

    /// 50/50 Token-Split (`gdp_only`): runs wq(3072)+wk(9216)+wv(4608)+wo_gate(1536) for 512 tokens
    /// starting at `tok_base` (512..1023, 1 half = 256/die, ~5.8 ms overlapped with GPU tok 0..511!).
    pub fn runGdpMixerProjsHalf(
        self: *M5AnePrefillRig,
        x_bf16: [*]const u16,
        wq: Fp8HostMat,
        wk: Fp8HostMat,
        wv: Fp8HostMat,
        wo_gate: Fp8HostMat,
        q_bf16: [*]u16,
        k_bf16: [*]u16,
        v_bf16: [*]u16,
        z_bf16: [*]u16,
        tok_base: usize,
    ) !WindowStats {
        if (self.quarantined) return error.AneQuarantined;
        var st = WindowStats{};
        const p = self.buildGdpPlan(wq, wk, wv, wo_gate, q_bf16, k_bf16, v_bf16, z_bf16);

        self.pool.packFp8(p.c0_k2);
        self.pool.packFp8(p.c0_k1);

        // Stage 512 tokens once into t8k inputs (reused by both Chunk 0 & Chunk 1!)
        st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(stageXSpec(x_bf16, tok_base, &self.t8k_k2, &self.t8k_k1)));

        // Chunk 0 (slot 0) || pack Chunk 1 (slot 1)
        try self.execDualWithPack(&self.t8k_k2, 0, p.c1_k2);
        try self.execDualWithPack(&self.t8k_k1, 0, p.c1_k1);
        st.addMerge(self.pool.mergeBf16(mergeSpec2(&self.t8k_k2, &self.t8k_k1, tok_base, 8192, p.t0, 2)));

        // Chunk 1 (slot 1, inputs already staged!) || pack Chunk 2
        try self.execDualWithPack(&self.t8k_k2, 1, p.c2_k2);
        try self.execDualWithPack(&self.t8k_k1, 1, p.c2_k1);

        // Stage Chunk 2 inputs, then overlap merge Chunk 1 || run Chunk 2
        _ = self.pool.stageX(stageXSpec(x_bf16, tok_base, &self.t2k_k2, &self.t2k_k1));
        self.pool.merge_spec = mergeSpec2(&self.t8k_k2, &self.t8k_k1, tok_base, 8192, p.t1, 2);
        self.pool.startOp(.merge_bf16);
        const e4 = self.sub.execDual(&self.t2k_k2[0], &self.t2k_k2[1], 0);
        const e5 = if (e4) |_| self.sub.execDual(&self.t2k_k1[0], &self.t2k_k1[1], 0) else |err| err;
        const r1 = self.pool.waitOp();
        e5 catch |err| {
            self.quarantined = true;
            return err;
        };
        st.addMerge(r1);
        st.addMerge(self.pool.mergeBf16(mergeSpec2(&self.t2k_k2, &self.t2k_k1, tok_base, 2048, p.t2, 2)));

        return self.finishWindow(st);
    }

    /// Window 1 (`mqa_moe`): wq(4096x3072) for S=1024 (~2.8 ms inside ~13-16 ms GPU MoE W1!).
    pub fn runMqaQProj(self: *M5AnePrefillRig, x_bf16: [*]const u16, wq: Fp8HostMat, q_bf16: [*]u16) !WindowStats {
        if (self.quarantined) return error.AneQuarantined;
        var st = WindowStats{};
        self.pool.packFp8(makePack1(wq, MQA_Q_DIM, DIM, 0, 2048, &self.t4k_k2, 0));
        self.pool.packFp8(makePack1(wq, MQA_Q_DIM, DIM, 2048, 1024, &self.t4k_k1, 0));

        const q_tgt = [2]MergeTarget{ .{ .dst_bf16 = q_bf16, .tensor_n = MQA_Q_DIM, .col_dst_off = 0, .col_count = MQA_Q_DIM }, undefined };
        for (0..2) |half| {
            const tok_base = half * 512;
            st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(stageXSpec(x_bf16, tok_base, &self.t4k_k2, &self.t4k_k1)));
            try self.execDualChecked(&self.t4k_k2, 0);
            try self.execDualChecked(&self.t4k_k1, 0);
            st.addMerge(self.pool.mergeBf16(mergeSpec2(&self.t4k_k2, &self.t4k_k1, tok_base, MQA_Q_DIM, q_tgt, 1)));
        }
        return self.finishWindow(st);
    }

    fn packWoWeights(self: *M5AnePrefillRig, wo: Fp8HostMat, is_mqa: bool) void {
        const wo_k: usize = if (is_mqa) MQA_Q_DIM else GDP_O_DIM;
        self.pool.packFp8(makePack1(wo, DIM, wo_k, 0, 2048, &self.t3k_k2, 0));
        if (is_mqa) self.pool.packFp8(makePack1(wo, DIM, wo_k, 2048, 2048, &self.t3k_k2, 1));
    }

    /// Pre-pack BOTH `wo` (into `t3k_k2`) AND `sh_w1` (into `t4k_k2`/`t4k_k1`) while GPU runs `Mid`!
    pub fn prepackWindow2DuringMid(self: *M5AnePrefillRig, sh_w1: Fp8HostMat, wo: Fp8HostMat, is_mqa: bool) void {
        if (self.quarantined) return;
        self.packWoWeights(wo, is_mqa);
        self.wo_prepacked = true;
        self.pool.packFp8(makePack1(sh_w1, MOE_SHARED_INTER, DIM, 0, 2048, &self.t4k_k2, 0));
        self.pool.startPackFp8(makePack1(sh_w1, MOE_SHARED_INTER, DIM, 2048, 1024, &self.t4k_k1, 0));
        self.sh_w1_prepack_inflight = true;
        self.sh_w1_prepacked = true;
    }

    pub fn finishPrepackSharedW1(self: *M5AnePrefillRig) void {
        if (self.sh_w1_prepack_inflight) {
            _ = self.pool.waitOp();
            self.sh_w1_prepack_inflight = false;
        }
    }

    /// Window 2 Stage A (`gdp_moe` & `mqa_moe`): Mixer `wo` projection on Dual-ANE (`t3k_k2`) -> `attn_out_bf16`.
    /// NEVER mutates `streams`; if this returns an error, GPU fallback `fb_wo_g` replays cleanly with zero double-update!
    pub fn runWo(self: *M5AnePrefillRig, attn_mid_bf16: [*]const u16, wo: Fp8HostMat, is_mqa: bool, attn_out_bf16: [*]u16) !WindowStats {
        self.finishPrepackSharedW1();
        if (self.quarantined) return error.AneQuarantined;
        const wo_k: usize = if (is_mqa) MQA_Q_DIM else GDP_O_DIM;
        if (!self.wo_prepacked) self.packWoWeights(wo, is_mqa);
        self.wo_prepacked = false;
        var st = WindowStats{};

        const out_tgt = [2]MergeTarget{ .{ .dst_bf16 = attn_out_bf16, .tensor_n = DIM, .col_dst_off = 0, .col_count = DIM }, undefined };
        for (0..2) |half| {
            const tok_base = half * 512;
            st.max_abs_x = @max(st.max_abs_x, self.pool.stageWo(.{
                .src_bf16 = attn_mid_bf16,
                .tok_base = tok_base,
                .full_k = wo_k,
                .dst0_k0 = self.t3k_k2[0].inputF16().ptr,
                .dst1_k0 = self.t3k_k2[1].inputF16().ptr,
                .dst0_k1 = if (is_mqa) self.t4k_k2[0].inputF16().ptr else null,
                .dst1_k1 = if (is_mqa) self.t4k_k2[1].inputF16().ptr else null,
            }));
            try self.execDualChecked(&self.t3k_k2, 0);
            if (is_mqa) {
                self.copyShW2Buffers();
                try self.execDualChecked(&self.t3k_k2, 1);
                st.addMerge(self.pool.mergeBf16(.{
                    .src0_a = self.sh_w2_part0_d0.ptr,
                    .src0_b = self.t3k_k2[0].outputF16().ptr,
                    .src1_a = self.sh_w2_part0_d1.ptr,
                    .src1_b = self.t3k_k2[1].outputF16().ptr,
                    .tok_base = tok_base,
                    .n_total = DIM,
                    .targets = out_tgt,
                    .num_targets = 1,
                }));
            } else {
                st.addMerge(self.pool.mergeBf16(.{
                    .src0_a = self.t3k_k2[0].outputF16().ptr,
                    .src0_b = null,
                    .src1_a = self.t3k_k2[1].outputF16().ptr,
                    .src1_b = null,
                    .tok_base = tok_base,
                    .n_total = DIM,
                    .targets = out_tgt,
                    .num_targets = 1,
                }));
            }
        }
        return self.finishWindow(st);
    }

    /// Window 2 Stage B: FP32 NEON `wide_write_read_norm` (0-ULP streams, <= 1 BF16 ULP x_norm).
    pub fn runWideWriteReadNorm(
        self: *M5AnePrefillRig,
        streams: [*]u16,
        attn_out: [*]const u16,
        ffn_norm_w: [*]const u16,
        x_norm_out: [*]u16,
        w: [3]f32,
        ret: [3]f32,
        r: [3]f32,
        eps: f32,
    ) void {
        self.pool.wideWriteReadNorm(.{
            .streams = streams,
            .attn_out = attn_out,
            .norm_w = ffn_norm_w,
            .x_norm_out = x_norm_out,
            .w = w,
            .ret = ret,
            .r = r,
            .eps = eps,
            .n_tokens = 1024,
        });
    }

    /// Window 2 Stage C (`gdp_moe` & `mqa_moe`): sh_w1(4096x3072) -> SquaredReLU(clamp=16) -> sh_w2(3072x4096).
    pub fn runSharedExpert(self: *M5AnePrefillRig, x_bf16: [*]const u16, sh_w1: Fp8HostMat, sh_w2: Fp8HostMat, sh_out_bf16: [*]u16) !WindowStats {
        self.finishPrepackSharedW1();
        if (!self.sh_w1_prepacked and !self.quarantined) {
            self.pool.packFp8(makePack1(sh_w1, MOE_SHARED_INTER, DIM, 0, 2048, &self.t4k_k2, 0));
            self.pool.packFp8(makePack1(sh_w1, MOE_SHARED_INTER, DIM, 2048, 1024, &self.t4k_k1, 0));
        }
        self.sh_w1_prepacked = false;
        if (self.quarantined) return error.AneQuarantined;
        var st = WindowStats{};

        const w2_k0 = makePack1(sh_w2, DIM, MOE_SHARED_INTER, 0, 2048, &self.t3k_k2, 0);
        const w2_k1 = makePack1(sh_w2, DIM, MOE_SHARED_INTER, 2048, 2048, &self.t3k_k2, 1);
        const sh_tgt = [2]MergeTarget{ .{ .dst_bf16 = sh_out_bf16, .tensor_n = DIM, .col_dst_off = 0, .col_count = DIM }, undefined };

        for (0..2) |half| {
            const tok_base = half * 512;
            st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(stageXSpec(x_bf16, tok_base, &self.t4k_k2, &self.t4k_k1)));
            if (half == 0) {
                try self.execDualWithPack(&self.t4k_k2, 0, w2_k0);
                try self.execDualWithPack(&self.t4k_k1, 0, w2_k1);
            } else {
                try self.execDualChecked(&self.t4k_k2, 0);
                try self.execDualChecked(&self.t4k_k1, 0);
            }
            st.addMerge(self.pool.mergeSqRelu(.{
                .src0_a = self.t4k_k2[0].outputF16().ptr,
                .src0_b = self.t4k_k1[0].outputF16().ptr,
                .src1_a = self.t4k_k2[1].outputF16().ptr,
                .src1_b = self.t4k_k1[1].outputF16().ptr,
                .dst0_k0 = self.t3k_k2[0].inputF16().ptr,
                .dst0_k1 = self.t4k_k2[0].inputF16().ptr,
                .dst1_k0 = self.t3k_k2[1].inputF16().ptr,
                .dst1_k1 = self.t4k_k2[1].inputF16().ptr,
            }));
            try self.execDualChecked(&self.t3k_k2, 0);
            self.copyShW2Buffers();
            try self.execDualChecked(&self.t3k_k2, 1);
            st.addMerge(self.pool.mergeBf16(.{
                .src0_a = self.sh_w2_part0_d0.ptr,
                .src0_b = self.t3k_k2[0].outputF16().ptr,
                .src1_a = self.sh_w2_part0_d1.ptr,
                .src1_b = self.t3k_k2[1].outputF16().ptr,
                .tok_base = tok_base,
                .n_total = DIM,
                .targets = sh_tgt,
                .num_targets = 1,
            }));
        }
        return self.finishWindow(st);
    }
};
