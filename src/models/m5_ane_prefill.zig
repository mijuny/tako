//! Dual-ANE Hybrid A+ Prefill Executor for Mistral 5 Nano (`S=1024`).
//!
//! Pure-Zig, zero-libc, statically embedded weightless H13 templates (`76.2 KiB`).
//! Streams real Block-32 FP8 weights from `GEM_WRITEBACK` dense slabs directly into
//! pre-mapped `map_mode=3` ANE BOs (`184.3 MiB/die = 368.6 MiB` total) with futex-parked
//! NEON worker threads (`0%` idle CPU) and automatic quarantine on error or non-finite output.

const std = @import("std");
const ane = @import("../hal/apple/ane_device.zig");
const tmpls = @import("../hal/apple/ane_templates.zig");
const m5_nv = @import("mistral5_nv.zig");

const DIM: usize = m5_nv.DIM; // 3072
const GDP_Q_DIM: usize = m5_nv.GDP_Q_DIM; // 3072
const GDP_K_DIM: usize = m5_nv.GDP_K_DIM; // 9216
const GDP_V_DIM: usize = m5_nv.GDP_V_DIM; // 4608
const GDP_O_DIM: usize = m5_nv.GDP_O_DIM; // 1536
const MQA_Q_DIM: usize = m5_nv.MQA_Q_DIM; // 4096
const MOE_SHARED_INTER: usize = m5_nv.MOE_SHARED_INTER; // 4096

pub const Fp8HostMat = struct {
    w: [*]const u8,
    s: [*]const u8,
};

pub const WindowStats = struct {
    max_abs_x: f32 = 0,
    max_abs_y: f32 = 0,
    non_finite: u32 = 0,
};

pub const M5AnePrefillRig = struct {
    dev0: ane.AneDevice = .{},
    dev1: ane.AneDevice = .{},
    sub: ane.DualSubmitter = .{},
    pool: ane.AneNeonPool = .{},

    t8k_k2: [2]ane.AneTemplate = undefined,
    t8k_k1: [2]ane.AneTemplate = undefined,
    t2k_k2: [2]ane.AneTemplate = undefined,
    t2k_k1: [2]ane.AneTemplate = undefined,
    t4k_k2: [2]ane.AneTemplate = undefined,
    t4k_k1: [2]ane.AneTemplate = undefined,
    t3k_k2: [2]ane.AneTemplate = undefined,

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

    pub fn init(self: *M5AnePrefillRig, alloc: std.mem.Allocator) !void {
        self.* = .{};
        self.dev0 = try ane.AneDevice.open("/dev/accel/accel0");
        errdefer self.dev0.close();
        self.dev1 = try ane.AneDevice.open("/dev/accel/accel1");
        errdefer self.dev1.close();

        const loadEntry = struct {
            fn call(d0: *ane.AneDevice, d1: *ane.AneDevice, e: tmpls.TemplateEntry) ![2]ane.AneTemplate {
                _ = try tmpls.validateEntry(e);
                var t0 = try ane.AneTemplate.initFromCompactBytes(d0, e.bytes, e.ping_pong);
                errdefer t0.deinit(d0);
                const t1 = try ane.AneTemplate.initFromCompactBytes(d1, e.bytes, e.ping_pong);
                return .{ t0, t1 };
            }
        }.call;

        self.t8k_k2 = try loadEntry(&self.dev0, &self.dev1, tmpls.M256_K2048_N8192);
        errdefer {
            self.t8k_k2[0].deinit(&self.dev0);
            self.t8k_k2[1].deinit(&self.dev1);
        }
        self.t8k_k1 = try loadEntry(&self.dev0, &self.dev1, tmpls.M256_K1024_N8192);
        errdefer {
            self.t8k_k1[0].deinit(&self.dev0);
            self.t8k_k1[1].deinit(&self.dev1);
        }
        self.t2k_k2 = try loadEntry(&self.dev0, &self.dev1, tmpls.M256_K2048_N2048);
        errdefer {
            self.t2k_k2[0].deinit(&self.dev0);
            self.t2k_k2[1].deinit(&self.dev1);
        }
        self.t2k_k1 = try loadEntry(&self.dev0, &self.dev1, tmpls.M256_K1024_N2048);
        errdefer {
            self.t2k_k1[0].deinit(&self.dev0);
            self.t2k_k1[1].deinit(&self.dev1);
        }
        self.t4k_k2 = try loadEntry(&self.dev0, &self.dev1, tmpls.M256_K2048_N4096);
        errdefer {
            self.t4k_k2[0].deinit(&self.dev0);
            self.t4k_k2[1].deinit(&self.dev1);
        }
        self.t4k_k1 = try loadEntry(&self.dev0, &self.dev1, tmpls.M256_K1024_N4096);
        errdefer {
            self.t4k_k1[0].deinit(&self.dev0);
            self.t4k_k1[1].deinit(&self.dev1);
        }
        self.t3k_k2 = try loadEntry(&self.dev0, &self.dev1, tmpls.M256_K2048_N3072);
        errdefer {
            self.t3k_k2[0].deinit(&self.dev0);
            self.t3k_k2[1].deinit(&self.dev1);
        }

        self.sh_w2_part0_d0 = try alloc.alloc(f16, 256 * DIM);
        errdefer alloc.free(self.sh_w2_part0_d0);
        self.sh_w2_part0_d1 = try alloc.alloc(f16, 256 * DIM);
        errdefer alloc.free(self.sh_w2_part0_d1);

        try self.sub.init(&self.dev0, &self.dev1);
        errdefer self.sub.deinit();
        const cpus = std.Thread.getCpuCount() catch 8;
        const pool_nt: usize = if (cpus >= 16) 12 else @min(cpus, 8);
        try self.pool.init(pool_nt);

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
        if (self.sh_w1_prepack_inflight) {
            _ = self.pool.waitOp();
            self.sh_w1_prepack_inflight = false;
        }
        if (self.sh_w2_part0_d0.len > 0) std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.sh_w2_part0_d0));
        if (self.sh_w2_part0_d1.len > 0) std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.sh_w2_part0_d1));
        const pairs = .{
            &self.t8k_k2, &self.t8k_k1, &self.t2k_k2, &self.t2k_k1,
            &self.t4k_k2, &self.t4k_k1, &self.t3k_k2,
        };
        inline for (pairs) |pair| {
            pair[0].scrubDataChannels(&self.dev0);
            pair[1].scrubDataChannels(&self.dev1);
        }
    }

    pub fn deinitAndReport(self: *M5AnePrefillRig, alloc: std.mem.Allocator) TeardownResult {
        if (self.sh_w1_prepack_inflight) {
            _ = self.pool.waitOp();
            self.sh_w1_prepack_inflight = false;
        }
        self.pool.deinit();
        self.sub.deinit();
        if (self.sh_w2_part0_d0.len > 0) alloc.free(self.sh_w2_part0_d0);
        if (self.sh_w2_part0_d1.len > 0) alloc.free(self.sh_w2_part0_d1);
        self.t3k_k2[0].deinit(&self.dev0);
        self.t3k_k2[1].deinit(&self.dev1);
        self.t4k_k1[0].deinit(&self.dev0);
        self.t4k_k1[1].deinit(&self.dev1);
        self.t4k_k2[0].deinit(&self.dev0);
        self.t4k_k2[1].deinit(&self.dev1);
        self.t2k_k1[0].deinit(&self.dev0);
        self.t2k_k1[1].deinit(&self.dev1);
        self.t2k_k2[0].deinit(&self.dev0);
        self.t2k_k2[1].deinit(&self.dev1);
        self.t8k_k1[0].deinit(&self.dev0);
        self.t8k_k1[1].deinit(&self.dev1);
        self.t8k_k2[0].deinit(&self.dev0);
        self.t8k_k2[1].deinit(&self.dev1);
        const retained_bytes: u64 = @as(u64, self.dev0.total_bytes) + @as(u64, self.dev1.total_bytes);
        const retained_bos: usize = self.dev0.active_bos + self.dev1.active_bos;
        const quarantined: bool = self.dev0.quarantined or self.dev1.quarantined;
        if (!self.dev0.quarantined) self.dev0.close();
        if (!self.dev1.quarantined) self.dev1.close();
        self.* = .{};
        return .{
            .retained_bytes = retained_bytes,
            .retained_bos = retained_bos,
            .quarantined = quarantined,
        };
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

    fn recordStats(self: *M5AnePrefillRig, st: WindowStats) void {
        if (st.max_abs_x > self.max_abs_x) self.max_abs_x = st.max_abs_x;
        if (st.max_abs_y > self.max_abs_y) self.max_abs_y = st.max_abs_y;
        self.total_non_finite += st.non_finite;
    }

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

        const c0_k2 = ane.PackSpec{
            .slices = .{
                .{ .fp8 = wq.w, .ue8m0 = wq.s, .row_start = 0, .row_count = 3072, .full_k = DIM },
                .{ .fp8 = wk.w, .ue8m0 = wk.s, .row_start = 0, .row_count = 5120, .full_k = DIM },
            },
            .num_slices = 2,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = 8192,
            .dst0 = self.t8k_k2[0].weightSlice(0),
            .dst1 = self.t8k_k2[1].weightSlice(0),
        };
        const c0_k1 = ane.PackSpec{
            .slices = c0_k2.slices,
            .num_slices = 2,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = 8192,
            .dst0 = self.t8k_k1[0].weightSlice(0),
            .dst1 = self.t8k_k1[1].weightSlice(0),
        };
        const c1_k2 = ane.PackSpec{
            .slices = .{
                .{ .fp8 = wk.w, .ue8m0 = wk.s, .row_start = 5120, .row_count = 4096, .full_k = DIM },
                .{ .fp8 = wv.w, .ue8m0 = wv.s, .row_start = 0, .row_count = 4096, .full_k = DIM },
            },
            .num_slices = 2,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = 8192,
            .dst0 = self.t8k_k2[0].weightSlice(1),
            .dst1 = self.t8k_k2[1].weightSlice(1),
        };
        const c1_k1 = ane.PackSpec{
            .slices = c1_k2.slices,
            .num_slices = 2,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = 8192,
            .dst0 = self.t8k_k1[0].weightSlice(1),
            .dst1 = self.t8k_k1[1].weightSlice(1),
        };
        const c2_k2 = ane.PackSpec{
            .slices = .{
                .{ .fp8 = wv.w, .ue8m0 = wv.s, .row_start = 4096, .row_count = 512, .full_k = DIM },
                .{ .fp8 = wo_gate.w, .ue8m0 = wo_gate.s, .row_start = 0, .row_count = 1536, .full_k = DIM },
            },
            .num_slices = 2,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = 2048,
            .dst0 = self.t2k_k2[0].weightSlice(0),
            .dst1 = self.t2k_k2[1].weightSlice(0),
        };
        const c2_k1 = ane.PackSpec{
            .slices = c2_k2.slices,
            .num_slices = 2,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = 2048,
            .dst0 = self.t2k_k1[0].weightSlice(0),
            .dst1 = self.t2k_k1[1].weightSlice(0),
        };

        self.pool.packFp8(c0_k2);
        self.pool.packFp8(c0_k1);

        // Chunk 0 Half 0 (tok 0..511) || pack Chunk 1
        st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(.{
            .src_bf16 = x_bf16,
            .tok_base = 0,
            .full_k = DIM,
            .dst0_k2 = self.t8k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t8k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t8k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t8k_k1[1].inputF16().ptr,
        }));
        self.pool.startPackFp8(c1_k2);
        const e0 = self.sub.execDual(&self.t8k_k2[0], &self.t8k_k2[1], 0);
        _ = self.pool.waitOp();
        e0 catch |err| {
            self.quarantined = true;
            return err;
        };
        self.pool.startPackFp8(c1_k1);
        const e1 = self.sub.execDual(&self.t8k_k1[0], &self.t8k_k1[1], 0);
        _ = self.pool.waitOp();
        e1 catch |err| {
            self.quarantined = true;
            return err;
        };

        const r0a = self.pool.mergeBf16(.{
            .src0_a = self.t8k_k2[0].outputF16().ptr,
            .src0_b = self.t8k_k1[0].outputF16().ptr,
            .src1_a = self.t8k_k2[1].outputF16().ptr,
            .src1_b = self.t8k_k1[1].outputF16().ptr,
            .tok_base = 0,
            .n_total = 8192,
            .targets = .{
                .{ .dst_bf16 = q_bf16, .tensor_n = GDP_Q_DIM, .col_dst_off = 0, .col_count = 3072 },
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 0, .col_count = 5120 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r0a.max_abs);
        st.non_finite += r0a.non_finite;

        // Chunk 0 Half 1 (tok 512..1023) || pack Chunk 2
        st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(.{
            .src_bf16 = x_bf16,
            .tok_base = 512,
            .full_k = DIM,
            .dst0_k2 = self.t8k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t8k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t8k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t8k_k1[1].inputF16().ptr,
        }));
        self.pool.startPackFp8(c2_k2);
        const e2 = self.sub.execDual(&self.t8k_k2[0], &self.t8k_k2[1], 0);
        _ = self.pool.waitOp();
        e2 catch |err| {
            self.quarantined = true;
            return err;
        };
        self.pool.startPackFp8(c2_k1);
        const e3 = self.sub.execDual(&self.t8k_k1[0], &self.t8k_k1[1], 0);
        _ = self.pool.waitOp();
        e3 catch |err| {
            self.quarantined = true;
            return err;
        };

        const r0b = self.pool.mergeBf16(.{
            .src0_a = self.t8k_k2[0].outputF16().ptr,
            .src0_b = self.t8k_k1[0].outputF16().ptr,
            .src1_a = self.t8k_k2[1].outputF16().ptr,
            .src1_b = self.t8k_k1[1].outputF16().ptr,
            .tok_base = 512,
            .n_total = 8192,
            .targets = .{
                .{ .dst_bf16 = q_bf16, .tensor_n = GDP_Q_DIM, .col_dst_off = 0, .col_count = 3072 },
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 0, .col_count = 5120 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r0b.max_abs);
        st.non_finite += r0b.non_finite;

        // Chunk 1 Half 1 (already staged in t8k inputs!)
        self.sub.execDual(&self.t8k_k2[0], &self.t8k_k2[1], 1) catch |err| {
            self.quarantined = true;
            return err;
        };
        self.sub.execDual(&self.t8k_k1[0], &self.t8k_k1[1], 1) catch |err| {
            self.quarantined = true;
            return err;
        };

        const r1b = self.pool.mergeBf16(.{
            .src0_a = self.t8k_k2[0].outputF16().ptr,
            .src0_b = self.t8k_k1[0].outputF16().ptr,
            .src1_a = self.t8k_k2[1].outputF16().ptr,
            .src1_b = self.t8k_k1[1].outputF16().ptr,
            .tok_base = 512,
            .n_total = 8192,
            .targets = .{
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 5120, .col_count = 4096 },
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 0, .col_count = 4096 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r1b.max_abs);
        st.non_finite += r1b.non_finite;

        // Stage Half 0 into t8k inputs; then run Chunk 1 Half 0 || stage Chunk 2 Half 0
        _ = self.pool.stageX(.{
            .src_bf16 = x_bf16,
            .tok_base = 0,
            .full_k = DIM,
            .dst0_k2 = self.t8k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t8k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t8k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t8k_k1[1].inputF16().ptr,
        });
        self.pool.stage_spec = .{
            .src_bf16 = x_bf16,
            .tok_base = 0,
            .full_k = DIM,
            .dst0_k2 = self.t2k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t2k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t2k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t2k_k1[1].inputF16().ptr,
        };
        self.pool.startOp(.stage_x);
        const e4 = self.sub.execDual(&self.t8k_k2[0], &self.t8k_k2[1], 1);
        _ = self.pool.waitOp();
        e4 catch |err| {
            self.quarantined = true;
            return err;
        };
        self.sub.execDual(&self.t8k_k1[0], &self.t8k_k1[1], 1) catch |err| {
            self.quarantined = true;
            return err;
        };

        // Merge Chunk 1 Half 0 || run Chunk 2 Half 0
        self.pool.merge_spec = .{
            .src0_a = self.t8k_k2[0].outputF16().ptr,
            .src0_b = self.t8k_k1[0].outputF16().ptr,
            .src1_a = self.t8k_k2[1].outputF16().ptr,
            .src1_b = self.t8k_k1[1].outputF16().ptr,
            .tok_base = 0,
            .n_total = 8192,
            .targets = .{
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 5120, .col_count = 4096 },
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 0, .col_count = 4096 },
            },
            .num_targets = 2,
        };
        self.pool.startOp(.merge_bf16);
        const e5 = self.sub.execDual(&self.t2k_k2[0], &self.t2k_k2[1], 0);
        const e6 = if (e5) |_| self.sub.execDual(&self.t2k_k1[0], &self.t2k_k1[1], 0) else |err| err;
        const r1a = self.pool.waitOp();
        e6 catch |err| {
            self.quarantined = true;
            return err;
        };
        st.max_abs_y = @max(st.max_abs_y, r1a.max_abs);
        st.non_finite += r1a.non_finite;

        // Merge Chunk 2 Half 0 + stage Chunk 2 Half 1
        const r2a = self.pool.mergeBf16(.{
            .src0_a = self.t2k_k2[0].outputF16().ptr,
            .src0_b = self.t2k_k1[0].outputF16().ptr,
            .src1_a = self.t2k_k2[1].outputF16().ptr,
            .src1_b = self.t2k_k1[1].outputF16().ptr,
            .tok_base = 0,
            .n_total = 2048,
            .targets = .{
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 4096, .col_count = 512 },
                .{ .dst_bf16 = z_bf16, .tensor_n = GDP_O_DIM, .col_dst_off = 0, .col_count = 1536 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r2a.max_abs);
        st.non_finite += r2a.non_finite;

        _ = self.pool.stageX(.{
            .src_bf16 = x_bf16,
            .tok_base = 512,
            .full_k = DIM,
            .dst0_k2 = self.t2k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t2k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t2k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t2k_k1[1].inputF16().ptr,
        });
        self.sub.execDual(&self.t2k_k2[0], &self.t2k_k2[1], 0) catch |err| {
            self.quarantined = true;
            return err;
        };
        self.sub.execDual(&self.t2k_k1[0], &self.t2k_k1[1], 0) catch |err| {
            self.quarantined = true;
            return err;
        };

        const r2b = self.pool.mergeBf16(.{
            .src0_a = self.t2k_k2[0].outputF16().ptr,
            .src0_b = self.t2k_k1[0].outputF16().ptr,
            .src1_a = self.t2k_k2[1].outputF16().ptr,
            .src1_b = self.t2k_k1[1].outputF16().ptr,
            .tok_base = 512,
            .n_total = 2048,
            .targets = .{
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 4096, .col_count = 512 },
                .{ .dst_bf16 = z_bf16, .tensor_n = GDP_O_DIM, .col_dst_off = 0, .col_count = 1536 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r2b.max_abs);
        st.non_finite += r2b.non_finite;

        self.recordStats(st);
        if (st.non_finite > 0 or st.max_abs_x >= 32768.0 or st.max_abs_y >= 32768.0) {
            self.quarantined = true;
            return error.AneNonFinite;
        }
        return st;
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

        const c0_k2 = ane.PackSpec{
            .slices = .{
                .{ .fp8 = wq.w, .ue8m0 = wq.s, .row_start = 0, .row_count = 3072, .full_k = DIM },
                .{ .fp8 = wk.w, .ue8m0 = wk.s, .row_start = 0, .row_count = 5120, .full_k = DIM },
            },
            .num_slices = 2,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = 8192,
            .dst0 = self.t8k_k2[0].weightSlice(0),
            .dst1 = self.t8k_k2[1].weightSlice(0),
        };
        const c0_k1 = ane.PackSpec{
            .slices = c0_k2.slices,
            .num_slices = 2,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = 8192,
            .dst0 = self.t8k_k1[0].weightSlice(0),
            .dst1 = self.t8k_k1[1].weightSlice(0),
        };
        const c1_k2 = ane.PackSpec{
            .slices = .{
                .{ .fp8 = wk.w, .ue8m0 = wk.s, .row_start = 5120, .row_count = 4096, .full_k = DIM },
                .{ .fp8 = wv.w, .ue8m0 = wv.s, .row_start = 0, .row_count = 4096, .full_k = DIM },
            },
            .num_slices = 2,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = 8192,
            .dst0 = self.t8k_k2[0].weightSlice(1),
            .dst1 = self.t8k_k2[1].weightSlice(1),
        };
        const c1_k1 = ane.PackSpec{
            .slices = c1_k2.slices,
            .num_slices = 2,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = 8192,
            .dst0 = self.t8k_k1[0].weightSlice(1),
            .dst1 = self.t8k_k1[1].weightSlice(1),
        };
        const c2_k2 = ane.PackSpec{
            .slices = .{
                .{ .fp8 = wv.w, .ue8m0 = wv.s, .row_start = 4096, .row_count = 512, .full_k = DIM },
                .{ .fp8 = wo_gate.w, .ue8m0 = wo_gate.s, .row_start = 0, .row_count = 1536, .full_k = DIM },
            },
            .num_slices = 2,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = 2048,
            .dst0 = self.t2k_k2[0].weightSlice(0),
            .dst1 = self.t2k_k2[1].weightSlice(0),
        };
        const c2_k1 = ane.PackSpec{
            .slices = c2_k2.slices,
            .num_slices = 2,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = 2048,
            .dst0 = self.t2k_k1[0].weightSlice(0),
            .dst1 = self.t2k_k1[1].weightSlice(0),
        };

        self.pool.packFp8(c0_k2);
        self.pool.packFp8(c0_k1);

        // Stage 512 tokens once into t8k inputs (reused by both Chunk 0 & Chunk 1!)
        st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(.{
            .src_bf16 = x_bf16,
            .tok_base = tok_base,
            .full_k = DIM,
            .dst0_k2 = self.t8k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t8k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t8k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t8k_k1[1].inputF16().ptr,
        }));

        // Chunk 0 (slot 0) || pack Chunk 1 (slot 1)
        self.pool.startPackFp8(c1_k2);
        const e0 = self.sub.execDual(&self.t8k_k2[0], &self.t8k_k2[1], 0);
        _ = self.pool.waitOp();
        e0 catch |err| {
            self.quarantined = true;
            return err;
        };
        self.pool.startPackFp8(c1_k1);
        const e1 = self.sub.execDual(&self.t8k_k1[0], &self.t8k_k1[1], 0);
        _ = self.pool.waitOp();
        e1 catch |err| {
            self.quarantined = true;
            return err;
        };
        const r0 = self.pool.mergeBf16(.{
            .src0_a = self.t8k_k2[0].outputF16().ptr,
            .src0_b = self.t8k_k1[0].outputF16().ptr,
            .src1_a = self.t8k_k2[1].outputF16().ptr,
            .src1_b = self.t8k_k1[1].outputF16().ptr,
            .tok_base = tok_base,
            .n_total = 8192,
            .targets = .{
                .{ .dst_bf16 = q_bf16, .tensor_n = GDP_Q_DIM, .col_dst_off = 0, .col_count = 3072 },
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 0, .col_count = 5120 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r0.max_abs);
        st.non_finite += r0.non_finite;

        // Chunk 1 (slot 1, inputs already staged!) || pack Chunk 2
        self.pool.startPackFp8(c2_k2);
        const e2 = self.sub.execDual(&self.t8k_k2[0], &self.t8k_k2[1], 1);
        _ = self.pool.waitOp();
        e2 catch |err| {
            self.quarantined = true;
            return err;
        };
        self.pool.startPackFp8(c2_k1);
        const e3 = self.sub.execDual(&self.t8k_k1[0], &self.t8k_k1[1], 1);
        _ = self.pool.waitOp();
        e3 catch |err| {
            self.quarantined = true;
            return err;
        };

        // Stage Chunk 2 inputs, then overlap merge Chunk 1 || run Chunk 2
        _ = self.pool.stageX(.{
            .src_bf16 = x_bf16,
            .tok_base = tok_base,
            .full_k = DIM,
            .dst0_k2 = self.t2k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t2k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t2k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t2k_k1[1].inputF16().ptr,
        });
        self.pool.merge_spec = .{
            .src0_a = self.t8k_k2[0].outputF16().ptr,
            .src0_b = self.t8k_k1[0].outputF16().ptr,
            .src1_a = self.t8k_k2[1].outputF16().ptr,
            .src1_b = self.t8k_k1[1].outputF16().ptr,
            .tok_base = tok_base,
            .n_total = 8192,
            .targets = .{
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 5120, .col_count = 4096 },
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 0, .col_count = 4096 },
            },
            .num_targets = 2,
        };
        self.pool.startOp(.merge_bf16);
        const e4 = self.sub.execDual(&self.t2k_k2[0], &self.t2k_k2[1], 0);
        const e5 = if (e4) |_| self.sub.execDual(&self.t2k_k1[0], &self.t2k_k1[1], 0) else |err| err;
        const r1 = self.pool.waitOp();
        e5 catch |err| {
            self.quarantined = true;
            return err;
        };
        st.max_abs_y = @max(st.max_abs_y, r1.max_abs);
        st.non_finite += r1.non_finite;

        const r2 = self.pool.mergeBf16(.{
            .src0_a = self.t2k_k2[0].outputF16().ptr,
            .src0_b = self.t2k_k1[0].outputF16().ptr,
            .src1_a = self.t2k_k2[1].outputF16().ptr,
            .src1_b = self.t2k_k1[1].outputF16().ptr,
            .tok_base = tok_base,
            .n_total = 2048,
            .targets = .{
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 4096, .col_count = 512 },
                .{ .dst_bf16 = z_bf16, .tensor_n = GDP_O_DIM, .col_dst_off = 0, .col_count = 1536 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r2.max_abs);
        st.non_finite += r2.non_finite;

        self.recordStats(st);
        if (st.non_finite > 0 or st.max_abs_x >= 32768.0 or st.max_abs_y >= 32768.0) {
            self.quarantined = true;
            return error.AneNonFinite;
        }
        return st;
    }

    /// Window 1 (`mqa_moe`): wq(4096x3072) for S=1024 (~2.8 ms inside ~13-16 ms GPU MoE W1!).
    pub fn runMqaQProj(
        self: *M5AnePrefillRig,
        x_bf16: [*]const u16,
        wq: Fp8HostMat,
        q_bf16: [*]u16,
    ) !WindowStats {
        if (self.quarantined) return error.AneQuarantined;
        var st = WindowStats{};

        self.pool.packFp8(.{
            .slices = .{ .{ .fp8 = wq.w, .ue8m0 = wq.s, .row_start = 0, .row_count = MQA_Q_DIM, .full_k = DIM }, undefined },
            .num_slices = 1,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = MQA_Q_DIM,
            .dst0 = self.t4k_k2[0].weightSlice(0),
            .dst1 = self.t4k_k2[1].weightSlice(0),
        });
        self.pool.packFp8(.{
            .slices = .{ .{ .fp8 = wq.w, .ue8m0 = wq.s, .row_start = 0, .row_count = MQA_Q_DIM, .full_k = DIM }, undefined },
            .num_slices = 1,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = MQA_Q_DIM,
            .dst0 = self.t4k_k1[0].weightSlice(0),
            .dst1 = self.t4k_k1[1].weightSlice(0),
        });

        for (0..2) |half| {
            const tok_base = half * 512;
            st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(.{
                .src_bf16 = x_bf16,
                .tok_base = tok_base,
                .full_k = DIM,
                .dst0_k2 = self.t4k_k2[0].inputF16().ptr,
                .dst1_k2 = self.t4k_k2[1].inputF16().ptr,
                .dst0_k1 = self.t4k_k1[0].inputF16().ptr,
                .dst1_k1 = self.t4k_k1[1].inputF16().ptr,
            }));
            self.sub.execDual(&self.t4k_k2[0], &self.t4k_k2[1], 0) catch |err| {
                self.quarantined = true;
                return err;
            };
            self.sub.execDual(&self.t4k_k1[0], &self.t4k_k1[1], 0) catch |err| {
                self.quarantined = true;
                return err;
            };
            const r = self.pool.mergeBf16(.{
                .src0_a = self.t4k_k2[0].outputF16().ptr,
                .src0_b = self.t4k_k1[0].outputF16().ptr,
                .src1_a = self.t4k_k2[1].outputF16().ptr,
                .src1_b = self.t4k_k1[1].outputF16().ptr,
                .tok_base = tok_base,
                .n_total = MQA_Q_DIM,
                .targets = .{
                    .{ .dst_bf16 = q_bf16, .tensor_n = MQA_Q_DIM, .col_dst_off = 0, .col_count = MQA_Q_DIM },
                    undefined,
                },
                .num_targets = 1,
            });
            st.max_abs_y = @max(st.max_abs_y, r.max_abs);
            st.non_finite += r.non_finite;
        }
        self.recordStats(st);
        if (st.non_finite > 0 or st.max_abs_x >= 32768.0 or st.max_abs_y >= 32768.0) {
            self.quarantined = true;
            return error.AneNonFinite;
        }
        return st;
    }

    /// Pre-pack BOTH `wo` (into `t3k_k2`) AND `sh_w1` (into `t4k_k2`/`t4k_k1`) while GPU runs `Mid`!
    /// Total CPU time ~0.85 ms, 100% hidden inside GPU Mid (4-18 ms)!
    pub fn prepackWindow2DuringMid(self: *M5AnePrefillRig, sh_w1: Fp8HostMat, wo: Fp8HostMat, is_mqa: bool) void {
        if (self.quarantined) return;
        const wo_k: usize = if (is_mqa) MQA_Q_DIM else GDP_O_DIM;
        self.pool.packFp8(.{
            .slices = .{ .{ .fp8 = wo.w, .ue8m0 = wo.s, .row_start = 0, .row_count = DIM, .full_k = wo_k }, undefined },
            .num_slices = 1,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = DIM,
            .dst0 = self.t3k_k2[0].weightSlice(0),
            .dst1 = self.t3k_k2[1].weightSlice(0),
        });
        if (is_mqa) {
            self.pool.packFp8(.{
                .slices = .{ .{ .fp8 = wo.w, .ue8m0 = wo.s, .row_start = 0, .row_count = DIM, .full_k = wo_k }, undefined },
                .num_slices = 1,
                .k_offset = 2048,
                .k_len = 2048,
                .n_total = DIM,
                .dst0 = self.t3k_k2[0].weightSlice(1),
                .dst1 = self.t3k_k2[1].weightSlice(1),
            });
        }
        self.wo_prepacked = true;

        self.pool.packFp8(.{
            .slices = .{ .{ .fp8 = sh_w1.w, .ue8m0 = sh_w1.s, .row_start = 0, .row_count = MOE_SHARED_INTER, .full_k = DIM }, undefined },
            .num_slices = 1,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = MOE_SHARED_INTER,
            .dst0 = self.t4k_k2[0].weightSlice(0),
            .dst1 = self.t4k_k2[1].weightSlice(0),
        });
        self.pool.startPackFp8(.{
            .slices = .{ .{ .fp8 = sh_w1.w, .ue8m0 = sh_w1.s, .row_start = 0, .row_count = MOE_SHARED_INTER, .full_k = DIM }, undefined },
            .num_slices = 1,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = MOE_SHARED_INTER,
            .dst0 = self.t4k_k1[0].weightSlice(0),
            .dst1 = self.t4k_k1[1].weightSlice(0),
        });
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
    pub fn runWo(
        self: *M5AnePrefillRig,
        attn_mid_bf16: [*]const u16,
        wo: Fp8HostMat,
        is_mqa: bool,
        attn_out_bf16: [*]u16,
    ) !WindowStats {
        self.finishPrepackSharedW1();
        if (self.quarantined) return error.AneQuarantined;
        const wo_k: usize = if (is_mqa) MQA_Q_DIM else GDP_O_DIM;
        if (!self.wo_prepacked) {
            self.pool.packFp8(.{
                .slices = .{ .{ .fp8 = wo.w, .ue8m0 = wo.s, .row_start = 0, .row_count = DIM, .full_k = wo_k }, undefined },
                .num_slices = 1,
                .k_offset = 0,
                .k_len = 2048,
                .n_total = DIM,
                .dst0 = self.t3k_k2[0].weightSlice(0),
                .dst1 = self.t3k_k2[1].weightSlice(0),
            });
            if (is_mqa) {
                self.pool.packFp8(.{
                    .slices = .{ .{ .fp8 = wo.w, .ue8m0 = wo.s, .row_start = 0, .row_count = DIM, .full_k = wo_k }, undefined },
                    .num_slices = 1,
                    .k_offset = 2048,
                    .k_len = 2048,
                    .n_total = DIM,
                    .dst0 = self.t3k_k2[0].weightSlice(1),
                    .dst1 = self.t3k_k2[1].weightSlice(1),
                });
            }
        }
        self.wo_prepacked = false;
        var st = WindowStats{};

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
            self.sub.execDual(&self.t3k_k2[0], &self.t3k_k2[1], 0) catch |err| {
                self.quarantined = true;
                return err;
            };
            if (is_mqa) {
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
                self.sub.execDual(&self.t3k_k2[0], &self.t3k_k2[1], 1) catch |err| {
                    self.quarantined = true;
                    return err;
                };
                const r = self.pool.mergeBf16(.{
                    .src0_a = self.sh_w2_part0_d0.ptr,
                    .src0_b = self.t3k_k2[0].outputF16().ptr,
                    .src1_a = self.sh_w2_part0_d1.ptr,
                    .src1_b = self.t3k_k2[1].outputF16().ptr,
                    .tok_base = tok_base,
                    .n_total = DIM,
                    .targets = .{
                        .{ .dst_bf16 = attn_out_bf16, .tensor_n = DIM, .col_dst_off = 0, .col_count = DIM },
                        undefined,
                    },
                    .num_targets = 1,
                });
                st.max_abs_y = @max(st.max_abs_y, r.max_abs);
                st.non_finite += r.non_finite;
            } else {
                const r = self.pool.mergeBf16(.{
                    .src0_a = self.t3k_k2[0].outputF16().ptr,
                    .src0_b = null,
                    .src1_a = self.t3k_k2[1].outputF16().ptr,
                    .src1_b = null,
                    .tok_base = tok_base,
                    .n_total = DIM,
                    .targets = .{
                        .{ .dst_bf16 = attn_out_bf16, .tensor_n = DIM, .col_dst_off = 0, .col_count = DIM },
                        undefined,
                    },
                    .num_targets = 1,
                });
                st.max_abs_y = @max(st.max_abs_y, r.max_abs);
                st.non_finite += r.non_finite;
            }
        }
        self.recordStats(st);
        if (st.non_finite > 0 or st.max_abs_x >= 32768.0 or st.max_abs_y >= 32768.0) {
            self.quarantined = true;
            return error.AneNonFinite;
        }
        return st;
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
    pub fn runSharedExpert(
        self: *M5AnePrefillRig,
        x_bf16: [*]const u16,
        sh_w1: Fp8HostMat,
        sh_w2: Fp8HostMat,
        sh_out_bf16: [*]u16,
    ) !WindowStats {
        self.finishPrepackSharedW1();
        if (!self.sh_w1_prepacked and !self.quarantined) {
            self.pool.packFp8(.{
                .slices = .{ .{ .fp8 = sh_w1.w, .ue8m0 = sh_w1.s, .row_start = 0, .row_count = MOE_SHARED_INTER, .full_k = DIM }, undefined },
                .num_slices = 1,
                .k_offset = 0,
                .k_len = 2048,
                .n_total = MOE_SHARED_INTER,
                .dst0 = self.t4k_k2[0].weightSlice(0),
                .dst1 = self.t4k_k2[1].weightSlice(0),
            });
            self.pool.packFp8(.{
                .slices = .{ .{ .fp8 = sh_w1.w, .ue8m0 = sh_w1.s, .row_start = 0, .row_count = MOE_SHARED_INTER, .full_k = DIM }, undefined },
                .num_slices = 1,
                .k_offset = 2048,
                .k_len = 1024,
                .n_total = MOE_SHARED_INTER,
                .dst0 = self.t4k_k1[0].weightSlice(0),
                .dst1 = self.t4k_k1[1].weightSlice(0),
            });
        }
        self.sh_w1_prepacked = false;
        if (self.quarantined) return error.AneQuarantined;
        var st = WindowStats{};

        const w2_k0 = ane.PackSpec{
            .slices = .{ .{ .fp8 = sh_w2.w, .ue8m0 = sh_w2.s, .row_start = 0, .row_count = DIM, .full_k = MOE_SHARED_INTER }, undefined },
            .num_slices = 1,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = DIM,
            .dst0 = self.t3k_k2[0].weightSlice(0),
            .dst1 = self.t3k_k2[1].weightSlice(0),
        };
        const w2_k1 = ane.PackSpec{
            .slices = w2_k0.slices,
            .num_slices = 1,
            .k_offset = 2048,
            .k_len = 2048,
            .n_total = DIM,
            .dst0 = self.t3k_k2[0].weightSlice(1),
            .dst1 = self.t3k_k2[1].weightSlice(1),
        };

        for (0..2) |half| {
            const tok_base = half * 512;
            st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(.{
                .src_bf16 = x_bf16,
                .tok_base = tok_base,
                .full_k = DIM,
                .dst0_k2 = self.t4k_k2[0].inputF16().ptr,
                .dst1_k2 = self.t4k_k2[1].inputF16().ptr,
                .dst0_k1 = self.t4k_k1[0].inputF16().ptr,
                .dst1_k1 = self.t4k_k1[1].inputF16().ptr,
            }));

            if (half == 0) self.pool.startPackFp8(w2_k0);
            const e0 = self.sub.execDual(&self.t4k_k2[0], &self.t4k_k2[1], 0);
            if (half == 0) _ = self.pool.waitOp();
            e0 catch |err| {
                self.quarantined = true;
                return err;
            };
            if (half == 0) self.pool.startPackFp8(w2_k1);
            const e1 = self.sub.execDual(&self.t4k_k1[0], &self.t4k_k1[1], 0);
            if (half == 0) _ = self.pool.waitOp();
            e1 catch |err| {
                self.quarantined = true;
                return err;
            };

            const r_sq = self.pool.mergeSqRelu(.{
                .src0_a = self.t4k_k2[0].outputF16().ptr,
                .src0_b = self.t4k_k1[0].outputF16().ptr,
                .src1_a = self.t4k_k2[1].outputF16().ptr,
                .src1_b = self.t4k_k1[1].outputF16().ptr,
                .dst0_k0 = self.t3k_k2[0].inputF16().ptr,
                .dst0_k1 = self.t4k_k2[0].inputF16().ptr,
                .dst1_k0 = self.t3k_k2[1].inputF16().ptr,
                .dst1_k1 = self.t4k_k2[1].inputF16().ptr,
            });
            st.max_abs_y = @max(st.max_abs_y, r_sq.max_abs);
            st.non_finite += r_sq.non_finite;

            self.sub.execDual(&self.t3k_k2[0], &self.t3k_k2[1], 0) catch |err| {
                self.quarantined = true;
                return err;
            };

            // Parallel 8-thread copy (replaces 1.5ms single-threaded memcpy with ~0.12ms!)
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

            self.sub.execDual(&self.t3k_k2[0], &self.t3k_k2[1], 1) catch |err| {
                self.quarantined = true;
                return err;
            };

            const r_sh = self.pool.mergeBf16(.{
                .src0_a = self.sh_w2_part0_d0.ptr,
                .src0_b = self.t3k_k2[0].outputF16().ptr,
                .src1_a = self.sh_w2_part0_d1.ptr,
                .src1_b = self.t3k_k2[1].outputF16().ptr,
                .tok_base = tok_base,
                .n_total = DIM,
                .targets = .{
                    .{ .dst_bf16 = sh_out_bf16, .tensor_n = DIM, .col_dst_off = 0, .col_count = DIM },
                    undefined,
                },
                .num_targets = 1,
            });
            st.max_abs_y = @max(st.max_abs_y, r_sh.max_abs);
            st.non_finite += r_sh.non_finite;
        }

        self.recordStats(st);
        if (st.non_finite > 0 or st.max_abs_x >= 32768.0 or st.max_abs_y >= 32768.0) {
            self.quarantined = true;
            return error.AneNonFinite;
        }
        return st;
    }
};
