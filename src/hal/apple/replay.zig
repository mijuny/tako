//! Bare-Metal Apple AGX Kernel Module Loader (`AgxKernelModule`) and Static
//! Single-Submit Replay Graph (`AgxReplayGraph`).
//!
//! Analogous to NVIDIA `NvReplayGraph` and AMD `AmdReplayGraph`:
//!   - Loads a validated `.agxbin` (`AGX0`) shader bundle into a GPU read-only
//!     BO inside the 4 GiB USC VA window (128-byte aligned).
//!   - Compiles an arbitrary sequence of compute dispatches + explicit G13X CDM
//!     barriers into:
//!       1. Immutable GPU-RO uniform argument BO (4B aligned, staged in host RAM first)
//!       2. Immutable GPU-RO USC pipeline BO (64B aligned per dispatch, offline-validated
//!          against exact kernel metadata and live readable BO spans)
//!       3. Immutable GPU-RO CDM control stream BO (with `>= 0x800` B zeroed mapped slack
//!          after `CDM_STREAM_TERMINATE`, offline-validated against pipeline allow-list)
//!   - Executes the entire graph in ONE `DRM_IOCTL_ASAHI_SUBMIT` (1 `drm_asahi_cmd_compute`)
//!     with 1 GHz firmware timestamps and finite `CLOCK_MONOTONIC` watchdog.

const std = @import("std");
const abi = @import("asahi_abi.zig");
const agxbin = @import("agxbin.zig");
const cdm = @import("cdm.zig");
const agx_dev = @import("agx_device.zig");

pub const ReplayError = error{
    GraphAlreadyCompiled,
    GraphNotCompiled,
    EmptyGraph,
    ArgSizeMismatch,
    KernelNotFound,
    CdmStreamNotBound,
};

pub const LoadedKernel = struct {
    entry: agxbin.KernelEntry,
    /// Offset of this kernel's unified binary blob relative to `usc_exec_base`.
    binary_usc_offset: u32,
    /// Full 40-bit GPU VA of `binary_offset` (for rodata `USC_UNIFORM` address!).
    binary_gpu_va: u64,

    pub fn mainUscOffset(self: LoadedKernel) u32 {
        return self.binary_usc_offset + self.entry.main_offset;
    }

    pub fn preambleUscOffset(self: LoadedKernel) ?u32 {
        if (!self.entry.hasPreamble()) return null;
        return self.binary_usc_offset + self.entry.preamble_offset;
    }

    pub fn rodataGpuVa(self: LoadedKernel) ?u64 {
        if (self.entry.rodata_size_16 == 0) return null;
        return self.binary_gpu_va + self.entry.rodata_offset;
    }
};

pub fn TypedKernel(comptime Args: type) type {
    return struct {
        pub const ArgsType = Args;
        raw: LoadedKernel,
    };
}

pub const AgxKernelModule = struct {
    allocator: std.mem.Allocator,
    bundle: agxbin.AgxBundle,
    code_buf: agx_dev.AgxBuffer = .{},
    base_usc_offset: u32 = 0,
    kernels: []LoadedKernel = &.{},

    pub fn load(allocator: std.mem.Allocator, dev: *agx_dev.AgxDevice, raw_agxbin: []const u8) !AgxKernelModule {
        const bundle = try agxbin.AgxBundle.parseAndValidate(raw_agxbin, .{
            .chip = dev.chip,
            .has_soft_faults = dev.probe.params.hasSoftFaults(),
        });

        const payload = raw_agxbin[bundle.header.payload_offset .. bundle.header.payload_offset + bundle.header.payload_size];
        // Upload unified payload into GPU-RO USC-window BO (16 KiB aligned, which satisfies 128B alignment!).
        var code_buf = try dev.allocBuffer(@max(payload.len, abi.UAT_PAGE_SIZE), true, false, false);
        errdefer dev.freeBuffer(&code_buf);

        const host = code_buf.hostSlice().?;
        @memcpy(host[0..payload.len], payload);
        if (payload.len < host.len) @memset(host[payload.len..], 0);

        const base_usc_offset = try code_buf.uscOffset(dev.layout.usc.start);
        const kernels = try allocator.alloc(LoadedKernel, bundle.kernelCount());
        errdefer allocator.free(kernels);

        for (0..bundle.kernelCount()) |i| {
            const e = bundle.entryAt(i);
            kernels[i] = .{
                .entry = e,
                .binary_usc_offset = base_usc_offset + e.binary_offset,
                .binary_gpu_va = code_buf.gpu_va + e.binary_offset,
            };
        }

        return .{
            .allocator = allocator,
            .bundle = bundle,
            .code_buf = code_buf,
            .base_usc_offset = base_usc_offset,
            .kernels = kernels,
        };
    }

    pub fn deinit(self: *AgxKernelModule, dev: *agx_dev.AgxDevice) void {
        dev.freeBuffer(&self.code_buf);
        if (self.kernels.len > 0) self.allocator.free(self.kernels);
        self.kernels = &.{};
    }

    pub fn findKernel(self: *const AgxKernelModule, name: []const u8) ReplayError!LoadedKernel {
        for (self.kernels) |k| {
            if (std.mem.eql(u8, k.entry.nameSlice(), name)) return k;
        }
        return ReplayError.KernelNotFound;
    }

    /// Bind every `LoadedKernel` or `TypedKernel(Args)` field of `T` to `prefix ++ field.name` at comptime.
    pub fn bindPrefixed(self: *const AgxKernelModule, comptime T: type, comptime prefix: []const u8) ReplayError!T {
        var out: T = undefined;
        inline for (@typeInfo(T).@"struct".fields) |f| {
            const lk = try self.findKernel(prefix ++ f.name);
            @field(out, f.name) = if (f.type == LoadedKernel) lk else .{ .raw = lk };
        }
        return out;
    }

    pub fn codeUscBounds(self: *const AgxKernelModule) struct { start: u32, end: u32 } {
        return .{
            .start = self.base_usc_offset,
            .end = self.base_usc_offset + @as(u32, @intCast(self.code_buf.size)),
        };
    }
};

pub const BarrierKind = enum {
    none,
    g13x,
    full,
    usc_only,
};

const PendingOp = struct {
    kern: LoadedKernel,
    grid_groups: [3]u32,
    args_offset: u32,
    args_len: u32,
    barrier_after: BarrierKind = .none,
};

pub const RunTiming = struct {
    wall_ns: u64 = 0,
    ts_start_ticks: u64 = 0,
    ts_end_ticks: u64 = 0,
    gpu_ns: f64 = 0.0,
};

pub const AgxReplayGraph = struct {
    allocator: std.mem.Allocator,
    ops: std.ArrayListUnmanaged(PendingOp) = .empty,
    staged_args: std.ArrayListUnmanaged(u8) = .empty,

    compiled: bool = false,
    leading_barrier: BarrierKind = .none,
    args_buf: agx_dev.AgxBuffer = .{},
    usc_buf: agx_dev.AgxBuffer = .{},
    cdm_buf: agx_dev.AgxBuffer = .{},
    cdm_len_bytes: u32 = 0,
    syncobj: u32 = 0,

    // Pre-built immutable submit command buffer (header + DrmAsahiCmdCompute)
    submit_payload: [@sizeOf(abi.DrmAsahiCmdHeader) + @sizeOf(abi.DrmAsahiCmdCompute)]u8 = undefined,
    ts_start_offset: u32 = 0,
    ts_end_offset: u32 = 8,
    use_ts_start: bool = false,

    pub fn init(allocator: std.mem.Allocator) AgxReplayGraph {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *AgxReplayGraph, dev: *agx_dev.AgxDevice) void {
        dev.destroySyncobj(&self.syncobj);
        dev.freeBuffer(&self.cdm_buf);
        dev.freeBuffer(&self.usc_buf);
        dev.freeBuffer(&self.args_buf);
        self.ops.deinit(self.allocator);
        self.staged_args.deinit(self.allocator);
        self.compiled = false;
    }

    /// Recursively deinit & null `AgxReplayGraph`, `?AgxReplayGraph`, optional structs containing
    /// `.graph: AgxReplayGraph`, or nested fixed-size arrays thereof.
    pub fn clearCache(dev: *agx_dev.AgxDevice, ptr: anytype) void {
        const T = @TypeOf(ptr.*);
        if (T == AgxReplayGraph) {
            ptr.deinit(dev);
        } else if (T == ?AgxReplayGraph) {
            if (ptr.*) |*g| {
                g.deinit(dev);
                ptr.* = null;
            }
        } else switch (@typeInfo(T)) {
            .array => {
                for (ptr) |*elem| clearCache(dev, elem);
            },
            .optional => |opt| {
                if (@typeInfo(opt.child) == .@"struct" and @hasField(opt.child, "graph")) {
                    if (ptr.*) |*e| {
                        e.graph.deinit(dev);
                        ptr.* = null;
                    }
                } else @compileError("clearCache: unsupported optional " ++ @typeName(T));
            },
            else => @compileError("clearCache: unsupported type " ++ @typeName(T)),
        }
    }

    /// Compile-time type-safe dispatch for `TypedKernel(Args)` allowing anonymous `.{ ... }` args.
    pub fn add(
        self: *AgxReplayGraph,
        kern: anytype,
        grid_groups: [3]u32,
        args: @TypeOf(kern).ArgsType,
        barrier_after: BarrierKind,
    ) !void {
        try self.addDispatch(kern.raw, grid_groups, std.mem.asBytes(&args), barrier_after);
    }

    /// Convenience typed wrapper around `addDispatch` accepting an `extern struct` value directly.
    pub fn dispatch(
        self: *AgxReplayGraph,
        kern: LoadedKernel,
        grid_groups: [3]u32,
        args: anytype,
        barrier_after: BarrierKind,
    ) !void {
        comptime {
            const ti = @typeInfo(@TypeOf(args));
            if (ti != .@"struct" or ti.@"struct".layout != .@"extern") {
                @compileError("AgxReplayGraph.dispatch requires an extern struct args value");
            }
        }
        try self.addDispatch(kern, grid_groups, std.mem.asBytes(&args), barrier_after);
    }

    /// Record a direct compute dispatch with an immutable argument struct copy.
    pub fn addDispatch(
        self: *AgxReplayGraph,
        kern: LoadedKernel,
        grid_groups: [3]u32,
        args_bytes: []const u8,
        barrier_after: BarrierKind,
    ) !void {
        if (self.compiled) return ReplayError.GraphAlreadyCompiled;
        const required_bytes: usize = @as(usize, kern.entry.arg_halfs) * 2;
        if (args_bytes.len < required_bytes or (args_bytes.len & 3) != 0) {
            return ReplayError.ArgSizeMismatch;
        }
        _ = try cdm.computeDirectGlobalThreads(grid_groups, kern.entry.workgroup_size);

        // Align every arg block to 16 bytes (satisfies 4B USC_UNIFORM alignment cleanly).
        while ((self.staged_args.items.len & 15) != 0) {
            try self.staged_args.append(self.allocator, 0);
        }
        const off: u32 = @intCast(self.staged_args.items.len);
        try self.staged_args.appendSlice(self.allocator, args_bytes);

        try self.ops.append(self.allocator, .{
            .kern = kern,
            .grid_groups = grid_groups,
            .args_offset = off,
            .args_len = @intCast(args_bytes.len),
            .barrier_after = barrier_after,
        });
    }

    /// Compile all recorded dispatches into GPU-RO BOs and run full offline
    /// USC + CDM + live-bind + submit-payload safety validation BEFORE any submit!
    pub fn compile(
        self: *AgxReplayGraph,
        dev: *agx_dev.AgxDevice,
        mod: *const AgxKernelModule,
        enable_ts_start: bool,
    ) !void {
        if (self.compiled) return ReplayError.GraphAlreadyCompiled;
        if (self.ops.items.len == 0) return ReplayError.EmptyGraph;

        // 1. Allocate & upload GPU-RO args BO (WC)
        const args_sz = @max(self.staged_args.items.len, abi.UAT_PAGE_SIZE);
        self.args_buf = try dev.allocBuffer(args_sz, false, false, false);
        errdefer dev.freeBuffer(&self.args_buf);
        {
            const dst = self.args_buf.hostSlice().?;
            if (self.staged_args.items.len > 0) {
                @memcpy(dst[0..self.staged_args.items.len], self.staged_args.items);
            }
            if (self.staged_args.items.len < dst.len) {
                @memset(dst[self.staged_args.items.len..], 0);
            }
        }

        // 2. Build all USC pipelines in ordinary host RAM first (128 B stride per op, 64B aligned)
        const usc_slot_stride: usize = 128;
        const usc_total = self.ops.items.len * usc_slot_stride;
        const usc_staging = try self.allocator.alloc(u8, usc_total);
        defer self.allocator.free(usc_staging);
        @memset(usc_staging, 0);

        self.usc_buf = try dev.allocBuffer(@max(usc_total, abi.UAT_PAGE_SIZE), true, false, false);
        errdefer dev.freeBuffer(&self.usc_buf);
        const usc_base_off = try self.usc_buf.uscOffset(dev.layout.usc.start);

        const span_buf = try self.allocator.alloc(cdm.ReadableVaSpan, @max(dev.live_binds.items.len, 1));
        defer self.allocator.free(span_buf);
        const readable_spans = dev.collectReadableSpans(span_buf);
        const code_bounds = mod.codeUscBounds();
        const usc_bounds = cdm.UscBounds{
            .code_start = code_bounds.start,
            .code_end = code_bounds.end,
            .pipeline_start = usc_base_off,
            .pipeline_end = usc_base_off + @as(u32, @intCast(self.usc_buf.size)),
        };

        const valid_pipes = try self.allocator.alloc(u32, self.ops.items.len);
        defer self.allocator.free(valid_pipes);

        // 3. Build CDM stream in ordinary host RAM (optional leading barrier + max 9 dwords/op + 2 dwords terminate)
        const max_cdm_words = self.ops.items.len * 9 + 3;
        const cdm_staging = try self.allocator.alloc(u32, max_cdm_words);
        defer self.allocator.free(cdm_staging);
        var cb = cdm.CdmBuilder.init(cdm_staging);

        // Optional leading barrier before launch 0 (ensures coherency & USC cache invalidation
        // after CPU writes to io_buf / snapshot restore before submit).
        switch (self.leading_barrier) {
            .none => {},
            .g13x => try cb.emitBarrierG13X(),
            .full => try cb.emitBarrierFull(),
            .usc_only => try cb.emitBarrierUsc(),
        }

        for (self.ops.items, 0..) |op, idx| {
            const slot_off = idx * usc_slot_stride;
            const pipe_usc_off: u32 = usc_base_off + @as(u32, @intCast(slot_off));
            valid_pipes[idx] = pipe_usc_off;

            var ub = cdm.UscBuilder.init(usc_staging[slot_off .. slot_off + usc_slot_stride]);
            // Exact Mesa USC order:
            //   1) arg uniforms at u0
            //   2) rodata promoted-constant uniforms at rodata_base_uniform
            //   3) USC_SHARED
            //   4) USC_SHADER (main)
            //   5) USC_REGISTERS (zero-spill)
            //   6) USC_PRESHADER or USC_NO_PRESHADER
            if (op.kern.entry.arg_halfs > 0) {
                try ub.emitUniformRange(0, op.kern.entry.arg_halfs, self.args_buf.gpu_va + op.args_offset);
            }
            if (op.kern.rodataGpuVa()) |ro_va| {
                try ub.emitUniformRange(op.kern.entry.rodata_base_uniform, op.kern.entry.rodata_size_16, ro_va);
            }
            try ub.emitSharedCompute(op.kern.entry.local_size_bytes);
            try ub.emitShaderCompute(op.kern.mainUscOffset());
            try ub.emitRegistersCompute(op.kern.entry.nr_gprs);
            if (op.kern.preambleUscOffset()) |pre_off| {
                try ub.emitPreshader(pre_off);
            } else {
                try ub.emitNoPreshader();
            }

            // Strict offline verification of this USC pipeline against kernel contract + live BOs!
            _ = try cdm.validateUscAgainstKernel(ub.written(), usc_bounds, .{
                .code_offset = op.kern.mainUscOffset(),
                .preamble_offset = op.kern.preambleUscOffset(),
                .nr_gprs = op.kern.entry.nr_gprs,
                .shared_bytes = op.kern.entry.local_size_bytes,
                .push_count = op.kern.entry.push_count,
                .readable_spans = readable_spans,
            });

            // Emit CDM launch + optional barrier
            try cb.emitDirectLaunch(.{
                .uniform_register_count = op.kern.entry.push_count,
                .texture_state_register_count = 0,
                .sampler_state_register_count = .none,
                .preshader_register_count = op.kern.entry.nr_preamble_gprs,
                .mode = .direct,
            }, pipe_usc_off, op.grid_groups, op.kern.entry.workgroup_size);

            switch (op.barrier_after) {
                .none => {},
                .g13x => try cb.emitBarrierG13X(),
                .full => try cb.emitBarrierFull(),
                .usc_only => try cb.emitBarrierUsc(),
            }
        }
        try cb.emitTerminate();

        // Strict offline validation of the complete CDM stream against exact pipeline allow-list!
        const cdm_bytes = cb.writtenBytes();
        _ = try cdm.validateCdmStreamOpts(cdm_bytes, usc_bounds, .{
            .allow_indirect = false,
            .allow_links = false,
            .require_launch = true,
            .valid_pipeline_offsets = valid_pipes,
        });

        // Copy validated USC pipelines to GPU-RO USC BO
        {
            const dst = self.usc_buf.hostSlice().?;
            @memcpy(dst[0..usc_staging.len], usc_staging);
            if (usc_staging.len < dst.len) @memset(dst[usc_staging.len..], 0);
        }

        // Allocate GPU-RO CDM BO with mandatory >= 0x800 B zeroed mapped slack after terminate!
        const cdm_alloc_sz = cdm_bytes.len + cdm.CDM_SLACK_BYTES;
        self.cdm_buf = try dev.allocBuffer(cdm_alloc_sz, false, false, false);
        errdefer dev.freeBuffer(&self.cdm_buf);
        {
            const dst = self.cdm_buf.hostSlice().?;
            @memcpy(dst[0..cdm_bytes.len], cdm_bytes);
            @memset(dst[cdm_bytes.len..], 0);
        }
        self.cdm_len_bytes = @intCast(cdm_bytes.len);

        // Verify CDM stream + slack is covered by live bind table
        if (!dev.isBoundRange(self.cdm_buf.gpu_va, self.cdm_len_bytes, cdm.CDM_SLACK_BYTES, false)) {
            return ReplayError.CdmStreamNotBound;
        }

        self.syncobj = try dev.createSyncobj();
        errdefer dev.destroySyncobj(&self.syncobj);

        self.use_ts_start = enable_ts_start;
        const hdr: abi.DrmAsahiCmdHeader = .{
            .cmd_type = abi.DRM_ASAHI_CMD_COMPUTE,
            .size = @sizeOf(abi.DrmAsahiCmdCompute),
            .vdm_barrier = abi.DRM_ASAHI_BARRIER_NONE,
            .cdm_barrier = 0, // Wait on prior submits
        };
        const cmd: abi.DrmAsahiCmdCompute = .{
            .flags = 0,
            .sampler_count = 0,
            .cdm_ctrl_stream_base = self.cdm_buf.gpu_va,
            .cdm_ctrl_stream_end = self.cdm_buf.gpu_va + self.cdm_len_bytes,
            .sampler_heap = 0,
            .helper = .{},
            .ts = .{
                .start = if (enable_ts_start) .{ .handle = dev.ts_pool.object_handle, .offset = self.ts_start_offset } else .{},
                .end = .{ .handle = dev.ts_pool.object_handle, .offset = self.ts_end_offset },
            },
        };
        @memcpy(self.submit_payload[0..@sizeOf(abi.DrmAsahiCmdHeader)], std.mem.asBytes(&hdr));
        @memcpy(self.submit_payload[@sizeOf(abi.DrmAsahiCmdHeader)..], std.mem.asBytes(&cmd));

        _ = try abi.validateComputeSubmitBuffer(
            &dev.layout,
            &self.submit_payload,
            dev.probe.params.max_commands_per_submission,
            dev.probe.params.max_attachments,
            dev.ts_pool.object_handle,
            dev.ts_pool.size,
        );

        self.compiled = true;
    }

    pub fn submitAsync(self: *AgxReplayGraph, dev: *agx_dev.AgxDevice) !u64 {
        if (!self.compiled) return ReplayError.GraphNotCompiled;
        dev.ts_pool.writeU64(self.ts_start_offset, 0);
        dev.ts_pool.writeU64(self.ts_end_offset, 0);
        const t0 = agx_dev.clockMonotonicNs();
        try dev.submitComputeAsync(&self.submit_payload, self.syncobj);
        return t0;
    }

    pub fn wait(self: *AgxReplayGraph, dev: *agx_dev.AgxDevice, t0: u64, timeout_ns: u64) !RunTiming {
        try dev.waitSyncobj(self.syncobj, timeout_ns);
        const t1 = agx_dev.clockMonotonicNs();
        const ts_s = dev.ts_pool.readU64(self.ts_start_offset);
        const ts_e = dev.ts_pool.readU64(self.ts_end_offset);
        const gpu_ns: f64 = if (self.use_ts_start and ts_e >= ts_s and ts_s != 0)
            dev.ticksToNs(ts_e - ts_s)
        else
            0.0;
        return .{
            .wall_ns = t1 - t0,
            .ts_start_ticks = ts_s,
            .ts_end_ticks = ts_e,
            .gpu_ns = gpu_ns,
        };
    }

    pub fn submitAndWait(self: *AgxReplayGraph, dev: *agx_dev.AgxDevice, timeout_ns: u64) !RunTiming {
        const t0 = try self.submitAsync(dev);
        return try self.wait(dev, t0, timeout_ns);
    }
};
