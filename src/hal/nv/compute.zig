//! Bare-metal NVIDIA Compute Engine (`AMPERE_COMPUTE_B` `0xC7C0` / `BLACKWELL_COMPUTE_B` `0xCEC0`).
//!
//! Launches real compiled SASS cubins directly through QMDv3/QMDv5 + CB0 + SEND_PCAS_A
//! + SEND_SIGNALING_PCAS2_B + MMIO doorbell with zero libcuda.so and zero syscalls in hot path.

const std = @import("std");
const abi = @import("abi.zig");
const rm = @import("rm.zig");
const uvm = @import("uvm.zig");
const memory = @import("memory.zig");
const channel = @import("channel.zig");
const copy = @import("copy.zig");
const cubin = @import("cubin.zig");
const qmd = @import("qmd.zig");
const buffer = @import("../buffer.zig");
const capabilities = @import("../capabilities.zig");
const completion = @import("../completion.zig");

pub const ComputeError = error{
    ArchitectureMismatch,
    UnsupportedQmdVersion,
    ArgSizeMismatch,
    ComputeNotInitialized,
    ComputeTeardownFailed,
};

pub const COMPUTE_SUBCHANNEL: u32 = 1;
pub const QMD_RING_SLOTS: usize = 64;
pub const QMD_SLOT_STRIDE: usize = 2048; // [0..512) QMD (512B aligned), [512..2048) CB0 (512B aligned, 1536B cap)
pub const QMD_CB0_OFFSET: usize = 512;
pub const QMD_CB0_CAP: usize = QMD_SLOT_STRIDE - QMD_CB0_OFFSET;
const LMEM_SCRATCH_BYTES: u64 = 1024 * 1024; // 1 MiB safety scratch backing for SET_SHADER_LOCAL_MEMORY

pub const LoadedKernel = struct {
    meta: cubin.ParsedCubin = undefined,
    code_buf: buffer.Buffer = .{},
    loaded: bool = false,
};

pub const NvComputeEngine = struct {
    chan: channel.NvChannel = .{},
    lmem_buf: buffer.Buffer = .{},
    qmd_ring_buf: buffer.Buffer = .{},
    slot_seq: [QMD_RING_SLOTS]u64 = .{0} ** QMD_RING_SLOTS,
    next_slot: usize = 0,
    initialized: bool = false,

    pub fn init(
        self: *NvComputeEngine,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        gp_entries: u32,
    ) !void {
        self.* = .{};
        errdefer self.deinit(rm_sess, uvm_sess, mem);

        // 1. Create GR0 TSG + GPFIFO channel & bind hardware compute class on subchannel 1.
        try self.chan.init(rm_sess, uvm_sess, mem, .{
            .queue_id = .{ .kind = .compute, .index = 0 },
            .engine_type = abi.NV2080_ENGINE_TYPE_GR0,
            .gp_entries = gp_entries,
            .pb_bytes = 64 * 1024,
        });
        try self.chan.bindEngineObject(rm_sess, uvm_sess, mem, rm_sess.classes.compute, null, COMPUTE_SUBCHANNEL);

        // 2. Allocate 1 MiB VRAM scratch for local memory base + 128 KiB low-40-bit QMD/CB0 ring.
        self.lmem_buf = try mem.allocBuffer(rm_sess, uvm_sess, LMEM_SCRATCH_BYTES, .vram_local, .bulk, false);
        const ring_bytes: u64 = @as(u64, QMD_RING_SLOTS) * QMD_SLOT_STRIDE;
        self.qmd_ring_buf = try mem.allocBuffer(rm_sess, uvm_sess, ring_bytes, .host_upload_wc, .control_low40, true);
        @memset(self.qmd_ring_buf.hostSlice().?, 0);

        // 3. Configure shared/local generic windows and local memory base on the compute channel.
        var pb = try self.chan.reservePush(15);
        pb.methodN(COMPUTE_SUBCHANNEL, abi.NV_COMP_SET_SHADER_LOCAL_MEMORY_WINDOW_A, &.{
            @truncate(abi.NV_LOCAL_MEM_WINDOW_VA >> 32),
            @truncate(abi.NV_LOCAL_MEM_WINDOW_VA),
        });
        pb.methodN(COMPUTE_SUBCHANNEL, abi.NV_COMP_SET_SHADER_SHARED_MEMORY_WINDOW_A, &.{
            @truncate(abi.NV_SHARED_MEM_WINDOW_VA >> 32),
            @truncate(abi.NV_SHARED_MEM_WINDOW_VA),
        });
        pb.methodN(COMPUTE_SUBCHANNEL, abi.NV_COMP_SET_SHADER_LOCAL_MEMORY_A, &.{
            @truncate(self.lmem_buf.gpu_va >> 32),
            @truncate(self.lmem_buf.gpu_va),
        });
        pb.methodN(COMPUTE_SUBCHANNEL, abi.NV_COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, &.{
            0,
            0x1000, // 4 KiB per TPC safety window
            0xff, // max SM count
        });
        pb.method1(COMPUTE_SUBCHANNEL, abi.NV_COMP_INVALIDATE_SHADER_CACHES_NO_WFI, abi.NV_COMP_INVALIDATE_ALL_CACHES);

        const c = try self.chan.finishPushAndKick(rm_sess, &pb);
        try self.chan.wait(c, 2_000_000_000);

        self.initialized = true;
    }

    pub fn loadKernel(
        self: *NvComputeEngine,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        copy_eng: *copy.NvCopyEngine,
        isa: capabilities.ComputeIsa,
        cubin_bytes: []const u8,
        entry_name: []const u8,
    ) !LoadedKernel {
        if (!self.initialized) return ComputeError.ComputeNotInitialized;

        const meta = try cubin.parse(cubin_bytes, entry_name, .{ .allow_local_mem = false });
        const expected_sm: u16 = switch (isa) {
            .nv_sm86 => 86,
            .nv_sm89 => 89,
            .nv_sm120 => 120,
            else => return ComputeError.ArchitectureMismatch,
        };
        if (meta.sm_arch != expected_sm) return ComputeError.ArchitectureMismatch;

        // Pad program VRAM allocation by >= 4 KiB trailing zeroes so instruction prefetch never faults.
        const padded_size: u64 = std.mem.alignForward(u64, meta.text.len, 4096) + 4096;

        var copy_pending = false;
        var code_buf = try mem.allocBuffer(rm_sess, uvm_sess, padded_size, .vram_local, .bulk, false);
        errdefer if (!copy_pending and !copy_eng.chan.faulted) mem.freeBuffer(rm_sess, uvm_sess, &code_buf);

        var stage = try mem.allocBuffer(rm_sess, uvm_sess, padded_size, .host_upload_wc, .control_low40, true);
        defer if (!copy_pending and !copy_eng.chan.faulted) mem.freeBuffer(rm_sess, uvm_sess, &stage);

        const stage_slice = stage.hostSlice().?;
        @memset(stage_slice, 0);
        @memcpy(stage_slice[0..meta.text.len], meta.text);
        memory.cpuStoreFence();

        // Split kick vs wait so a timed-out DMA upload NEVER unmaps or VA-recycles live buffers!
        const copy_c = try copy_eng.copyAsync(rm_sess, &code_buf, 0, &stage, 0, padded_size);
        copy_pending = true;
        copy_eng.chan.wait(copy_c, 2_000_000_000) catch |e| {
            copy_eng.chan.uncertain_retirement = true;
            return e;
        };
        copy_pending = false;

        var pb = try self.chan.reservePush(2);
        pb.method1(COMPUTE_SUBCHANNEL, abi.NV_COMP_INVALIDATE_SHADER_CACHES_NO_WFI, abi.NV_COMP_INVALIDATE_ALL_CACHES);
        const c = try self.chan.finishPushAndKick(rm_sess, &pb);
        self.chan.wait(c, 2_000_000_000) catch |e| {
            self.chan.uncertain_retirement = true;
            return e;
        };

        return .{
            .meta = meta,
            .code_buf = code_buf,
            .loaded = true,
        };
    }

    pub fn unloadKernel(
        self: *NvComputeEngine,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        kern: *LoadedKernel,
    ) !void {
        if (!kern.loaded) return;
        if (self.initialized and !self.chan.faulted) {
            try self.chan.drain(2_000_000_000);
        }
        if (!self.chan.faulted) {
            try mem.freeBufferChecked(rm_sess, uvm_sess, &kern.code_buf);
        }
        kern.loaded = false;
    }

    pub fn dispatchAsync(
        self: *NvComputeEngine,
        rm_sess: *const rm.RmSession,
        kern: *const LoadedKernel,
        grid: [3]u32,
        block: [3]u32,
        args_bytes: []const u8,
        dynamic_shared_bytes: u32,
    ) !completion.Completion {
        if (!self.initialized or !kern.loaded) return ComputeError.ComputeNotInitialized;

        // Validate arg block matches kernel EIATTR_PARAM_CBANK exact size.
        const param_sz: usize = kern.meta.param_total_size;
        if (args_bytes.len != param_sz) {
            return ComputeError.ArgSizeMismatch;
        }

        // Reserve GP + PB space BEFORE mutating ring state so failures remain reversible!
        var pb = try self.chan.reservePush(4);
        errdefer self.chan.abortPush();

        const slot_idx = self.next_slot;
        // Credit check: ensure prior submission using this QMD/CB0 ring slot has retired before overwriting!
        const prev_seq = self.slot_seq[slot_idx];
        if (prev_seq > self.chan.completed_seq) {
            try self.chan.wait(.{ .queue = self.chan.cfg.queue_id, .value = prev_seq }, 2_000_000_000);
        }

        const ring_base_ptr = self.qmd_ring_buf.hostSlice().?;
        const slot_off = slot_idx * QMD_SLOT_STRIDE;
        const qmd_slice = ring_base_ptr[slot_off .. slot_off + QMD_CB0_OFFSET];
        const cb0_slice = ring_base_ptr[slot_off + QMD_CB0_OFFSET .. slot_off + QMD_SLOT_STRIDE];

        const qmd_va = self.qmd_ring_buf.gpu_va + slot_off;
        const cb0_va = qmd_va + QMD_CB0_OFFSET;
        std.debug.assert(qmd_va < (@as(u64, 1) << 40));
        std.debug.assert((qmd_va & 0xff) == 0);
        std.debug.assert((cb0_va & 0xff) == 0);

        const qmd_ver = rm_sess.classes.qmd_version;
        const cb0_arch: qmd.Cb0Arch = switch (qmd_ver) {
            3 => .sm_86,
            5 => .sm_120,
            else => return ComputeError.UnsupportedQmdVersion,
        };

        const cb0_used = std.mem.alignForward(u32, @max(kern.meta.cb0_size, @as(u32, kern.meta.param_base_offset) + @as(u32, kern.meta.param_total_size)), 16);
        if (cb0_used > QMD_CB0_CAP) return qmd.QmdError.Cb0Overflow;

        try qmd.populateCb0(
            cb0_slice[0..cb0_used],
            cb0_arch,
            kern.meta.cb0_template,
            grid,
            block,
            kern.meta.param_base_offset,
            args_bytes[0..param_sz],
        );

        const desc: qmd.QmdDesc = .{
            .program_va = kern.code_buf.gpu_va,
            .program_size = @intCast(kern.meta.text.len),
            .cb0_va = cb0_va,
            .cb0_size = cb0_used,
            .grid = grid,
            .block = block,
            .reg_count = kern.meta.reg_count,
            .barrier_count = kern.meta.barrier_count,
            .shared_mem_bytes = kern.meta.effectiveSharedBytes(dynamic_shared_bytes),
            .local_mem_high_bytes = 0,
            .sm_version = rm_sess.sm_version,
        };

        switch (qmd_ver) {
            3 => {
                const words = try qmd.buildQmdV3(desc);
                @memcpy(qmd_slice[0..256], std.mem.asBytes(&words));
            },
            5 => {
                const words = try qmd.buildQmdV5(desc);
                @memcpy(qmd_slice[0..384], std.mem.asBytes(&words));
            },
            else => return ComputeError.UnsupportedQmdVersion,
        }

        // Flush QMD + CB0 WC stores before writing pushbuffer SEND_PCAS_A!
        memory.cpuStoreFence();

        pb.method1(COMPUTE_SUBCHANNEL, abi.NV_COMP_SEND_PCAS_A, @intCast(qmd_va >> 8));
        pb.method1(COMPUTE_SUBCHANNEL, abi.NV_COMP_SEND_SIGNALING_PCAS2_B, abi.NV_COMP_PCAS2_ACTION_PREFETCH_SCHEDULE);

        const c = try self.chan.finishPushAndKick(rm_sess, &pb);
        self.slot_seq[slot_idx] = c.value;
        self.next_slot = (slot_idx + 1) % QMD_RING_SLOTS;
        return c;
    }

    pub fn dispatchSync(
        self: *NvComputeEngine,
        rm_sess: *const rm.RmSession,
        kern: *const LoadedKernel,
        grid: [3]u32,
        block: [3]u32,
        args_bytes: []const u8,
        dynamic_shared_bytes: u32,
        timeout_ns: u64,
    ) !void {
        const c = try self.dispatchAsync(rm_sess, kern, grid, block, args_bytes, dynamic_shared_bytes);
        try self.chan.wait(c, timeout_ns);
    }

    pub fn deinitChecked(
        self: *NvComputeEngine,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
    ) !void {
        var had_err = false;
        self.chan.deinitChecked(rm_sess, uvm_sess, mem) catch {
            had_err = true;
        };
        if (!self.chan.faulted) {
            if (self.qmd_ring_buf.size > 0) {
                mem.freeBufferChecked(rm_sess, uvm_sess, &self.qmd_ring_buf) catch {
                    had_err = true;
                };
            }
            if (self.lmem_buf.size > 0) {
                mem.freeBufferChecked(rm_sess, uvm_sess, &self.lmem_buf) catch {
                    had_err = true;
                };
            }
        }
        self.initialized = false;
        if (had_err) return ComputeError.ComputeTeardownFailed;
    }

    pub fn deinit(
        self: *NvComputeEngine,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
    ) void {
        self.deinitChecked(rm_sess, uvm_sess, mem) catch {};
    }
};
