//! Bare-metal NVIDIA Replayable Command Graph (`NvReplayGraph`).
//!
//! Pre-builds QMDv3/QMDv5 + CB0 descriptors once inside a private `control_low40` arena,
//! supports zero-allocation per-step CB0 patching, and executes via:
//!   - `.flat`:    One bounded pushbuffer kick emitting `SEND_PCAS_A/PCAS2_B` + `WAIT_FOR_IDLE`
//!                 at explicit barriers (allowing concurrent SM overlap between barriers).
//!   - `.chained`: Hardware `DEPENDENT_QMD0` chaining (`QMD[0] -> ... -> QMD[N-1]`) with a
//!                 dedicated 64-bit `FE_SYSMEMBAR` `RELEASE0` on the tail QMD + channel-side
//!                 tail-semaphore wait before public timeline release (10 dwords total regardless of N!).
//!
//! Supports zero-CPU-stall cross-queue GPU semaphore synchronization (`wait_on: Completion`).

const std = @import("std");
const abi = @import("abi.zig");
const rm = @import("rm.zig");
const uvm = @import("uvm.zig");
const memory = @import("memory.zig");
const channel = @import("channel.zig");
const copy = @import("copy.zig");
const compute = @import("compute.zig");
const qmd = @import("qmd.zig");
const buffer = @import("../buffer.zig");
const completion = @import("../completion.zig");

pub const ReplayError = error{
    GraphEmpty,
    GraphAlreadyCompiled,
    GraphNotCompiled,
    GraphBusy,
    InvalidNodeIndex,
    PatchOutOfBounds,
    ArgSizeMismatch,
    UnsupportedQmdVersion,
    FlatPushbufferOverflow,
    GraphImmutable,
};

pub const ReplayMode = enum {
    flat,
    chained,
};

pub const SLOT_STRIDE: usize = compute.QMD_SLOT_STRIDE; // 2048 B: [0..512) QMD, [512..2048) CB0
pub const CB0_OFFSET: usize = compute.QMD_CB0_OFFSET; // 512 B
pub const CB0_CAP: usize = compute.QMD_CB0_CAP; // 1536 B

pub const RecordedNode = struct {
    kern: *const compute.LoadedKernel,
    grid: [3]u32,
    block: [3]u32,
    dynamic_shared_bytes: u32,
    args_off: u32,
    args_len: u16,
    barrier_after: bool = false,
    sysmembar_after: bool = false,
};

pub const NvReplayGraph = struct {
    allocator: std.mem.Allocator,
    nodes: std.ArrayListUnmanaged(RecordedNode) = .empty,
    args_blob: std.ArrayListUnmanaged(u8) = .empty,

    // Compiled GPU-resident resources (private to this graph instance, < 2^40 VA!)
    compiled: bool = false,
    vram_resident: bool = false,
    mode: ReplayMode = .flat,
    qmd_ver: u8 = 0,
    arena_buf: buffer.Buffer = .{}, // N * 2048 B (host_upload_wc or vram_local in control_low40)
    tail_node_buf: buffer.Buffer = .{}, // 4096 B host_upload_wc in control_low40 (for vram_resident .chained tail QMD)
    tail_sem_buf: buffer.Buffer = .{}, // 4096 B in control_low40 (host_coherent), with guard words
    tail_seq: u64 = 0,
    in_flight: completion.Completion = completion.Completion.none,
    dma_timed_out: bool = false,

    // Clean host shadow copy of compiled QMDs (restored before each replay for preemption safety)
    qmd_shadow: std.ArrayListUnmanaged(u8) = .empty,

    pub fn init(allocator: std.mem.Allocator) NvReplayGraph {
        return .{ .allocator = allocator };
    }

    pub fn deinit(
        self: *NvReplayGraph,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        comp: *compute.NvComputeEngine,
    ) void {
        self.deinitChecked(rm_sess, uvm_sess, mem, comp) catch {};
    }

    pub fn deinitChecked(
        self: *NvReplayGraph,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        comp: *compute.NvComputeEngine,
    ) !void {
        if (!self.in_flight.isNone() and comp.initialized and !comp.chan.faulted) {
            try comp.chan.wait(self.in_flight, 5_000_000_000);
            self.in_flight = completion.Completion.none;
        }
        var had_err = false;
        if (!comp.chan.faulted and !self.dma_timed_out) {
            if (self.tail_sem_buf.size > 0) {
                mem.freeBufferChecked(rm_sess, uvm_sess, &self.tail_sem_buf) catch {
                    had_err = true;
                };
            }
            if (self.tail_node_buf.size > 0) {
                mem.freeBufferChecked(rm_sess, uvm_sess, &self.tail_node_buf) catch {
                    had_err = true;
                };
            }
            if (self.arena_buf.size > 0) {
                mem.freeBufferChecked(rm_sess, uvm_sess, &self.arena_buf) catch {
                    had_err = true;
                };
            }
        }
        self.qmd_shadow.clearAndFree(self.allocator);
        self.args_blob.clearAndFree(self.allocator);
        self.nodes.clearAndFree(self.allocator);
        self.compiled = false;
        if (had_err) return error.ReplayTeardownFailed;
    }

    /// Record a compute dispatch into the graph. Returns its node index for later `patchArgs`.
    pub fn addDispatch(
        self: *NvReplayGraph,
        kern: *const compute.LoadedKernel,
        grid: [3]u32,
        block: [3]u32,
        args_bytes: []const u8,
        dynamic_shared_bytes: u32,
    ) !u32 {
        if (self.compiled) return ReplayError.GraphAlreadyCompiled;
        if (!kern.loaded) return compute.ComputeError.ComputeNotInitialized;
        if (args_bytes.len != kern.meta.param_total_size) return ReplayError.ArgSizeMismatch;

        const off: u32 = @intCast(self.args_blob.items.len);
        try self.args_blob.appendSlice(self.allocator, args_bytes);
        const idx: u32 = @intCast(self.nodes.items.len);
        try self.nodes.append(self.allocator, .{
            .kern = kern,
            .grid = grid,
            .block = block,
            .dynamic_shared_bytes = dynamic_shared_bytes,
            .args_off = off,
            .args_len = @intCast(args_bytes.len),
            .barrier_after = false,
        });
        return idx;
    }

    /// Insert a compute-to-compute memory barrier after the most recently recorded dispatch.
    pub fn addBarrier(self: *NvReplayGraph) void {
        if (self.nodes.items.len > 0) {
            self.nodes.items[self.nodes.items.len - 1].barrier_after = true;
        }
    }

    /// Insert a system-memory-visible barrier (L1_SYSMEMBAR + WAIT_FOR_IDLE) after the last dispatch.
    pub fn addSysBarrier(self: *NvReplayGraph) void {
        if (self.nodes.items.len > 0) {
            self.nodes.items[self.nodes.items.len - 1].barrier_after = true;
            self.nodes.items[self.nodes.items.len - 1].sysmembar_after = true;
        }
    }

    /// Compile all recorded nodes into a private GPU-resident `control_low40` descriptor arena.
    pub fn compile(
        self: *NvReplayGraph,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        mode: ReplayMode,
    ) !void {
        return self.compileInternal(rm_sess, uvm_sess, mem, null, mode, false);
    }

    /// Compile an immutable `.flat` graph with its QMD+CB0 arena resident in `vram_local`
    /// (`control_low40`, < 2^40 VA) for zero PCIe descriptor fetches and zero per-step host copies.
    pub fn compileFlatVram(
        self: *NvReplayGraph,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        copy_eng: *copy.NvCopyEngine,
    ) !void {
        return self.compileInternal(rm_sess, uvm_sess, mem, copy_eng, .flat, true);
    }

    /// Compile an immutable `.chained` graph with nodes `0..N-2` resident in `vram_local`
    /// (`control_low40`) and only the single tail QMD (`N-1`) in `host_upload_wc` (`control_low40`)
    /// so every replay writes only 384 B (tail RELEASE0) and executes all QMDs from GDDR7!
    pub fn compileChainedVram(
        self: *NvReplayGraph,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        copy_eng: *copy.NvCopyEngine,
    ) !void {
        return self.compileInternal(rm_sess, uvm_sess, mem, copy_eng, .chained, true);
    }

    fn compileInternal(
        self: *NvReplayGraph,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        copy_eng: ?*copy.NvCopyEngine,
        mode: ReplayMode,
        vram_resident: bool,
    ) !void {
        if (self.compiled) return ReplayError.GraphAlreadyCompiled;
        if (self.nodes.items.len == 0) return ReplayError.GraphEmpty;

        const n = self.nodes.items.len;
        const qmd_ver = rm_sess.classes.qmd_version;
        const cb0_arch: qmd.Cb0Arch = switch (qmd_ver) {
            3 => .sm_86,
            5 => .sm_120,
            else => return ReplayError.UnsupportedQmdVersion,
        };
        const qmd_bytes: usize = if (qmd_ver == 3) 256 else 384;

        // Allocate private low-40-bit QMD+CB0 arena and private tail semaphore with poison guards.
        const vram_chained_tail = vram_resident and mode == .chained;
        const arena_bytes: u64 = @as(u64, n) * SLOT_STRIDE;
        var staging_buf: buffer.Buffer = .{};
        var copy_pending = false;
        if (vram_resident) {
            self.arena_buf = try mem.allocBuffer(rm_sess, uvm_sess, arena_bytes, .vram_local, .control_low40, false);
        } else {
            self.arena_buf = try mem.allocBuffer(rm_sess, uvm_sess, arena_bytes, .host_upload_wc, .control_low40, true);
        }
        errdefer if (!copy_pending) mem.freeBuffer(rm_sess, uvm_sess, &self.arena_buf);

        if (vram_resident) {
            staging_buf = try mem.allocBuffer(rm_sess, uvm_sess, arena_bytes, .host_upload_wc, .bulk, true);
        }
        defer if (vram_resident and !copy_pending) mem.freeBuffer(rm_sess, uvm_sess, &staging_buf);

        if (vram_chained_tail) {
            self.tail_node_buf = try mem.allocBuffer(rm_sess, uvm_sess, 4096, .host_upload_wc, .control_low40, true);
        }
        errdefer if (vram_chained_tail) mem.freeBuffer(rm_sess, uvm_sess, &self.tail_node_buf);

        self.tail_sem_buf = try mem.allocBuffer(rm_sess, uvm_sess, 4096, .host_coherent, .control_low40, true);
        errdefer mem.freeBuffer(rm_sess, uvm_sess, &self.tail_sem_buf);

        // Layout inside tail_sem_buf:
        //   [0..8):   guard0 = 0xcafe_babe_dead_beef
        //   [8..16):  64-bit tail completion semaphore (8-byte aligned!)
        //   [16..24): guard1 = 0xfeed_face_1234_5678
        const sem_u64 = self.tail_sem_buf.hostSliceAs(u64).?;
        @memset(sem_u64, 0);
        sem_u64[0] = 0xcafe_babe_dead_beef;
        sem_u64[1] = 0;
        sem_u64[2] = 0xfeed_face_1234_5678;

        const arena_slice = if (vram_resident) staging_buf.hostSlice().? else self.arena_buf.hostSlice().?;
        @memset(arena_slice, 0);
        if (vram_chained_tail) {
            @memset(self.tail_node_buf.hostSlice().?, 0);
            try self.qmd_shadow.resize(self.allocator, qmd_bytes); // Only need 1 tail QMD shadow!
        } else if (!vram_resident) {
            try self.qmd_shadow.resize(self.allocator, n * qmd_bytes);
        }

        // Populate every node's CB0 and QMD template (building tail-to-head for chaining).
        var rev: usize = n;
        while (rev > 0) {
            rev -= 1;
            const node = self.nodes.items[rev];
            const is_tail = (rev == n - 1);
            const use_tail_buf = vram_chained_tail and is_tail;
            const slot_off = rev * SLOT_STRIDE;
            const qmd_va = if (use_tail_buf) self.tail_node_buf.gpu_va else (self.arena_buf.gpu_va + slot_off);
            const cb0_va = qmd_va + CB0_OFFSET;
            std.debug.assert(qmd_va < (@as(u64, 1) << 40));

            const cb0_used = std.mem.alignForward(
                u32,
                @max(node.kern.meta.cb0_size, @as(u32, node.kern.meta.param_base_offset) + @as(u32, node.kern.meta.param_total_size)),
                16,
            );
            if (cb0_used > CB0_CAP) return qmd.QmdError.Cb0Overflow;

            const dst_slot = if (use_tail_buf) self.tail_node_buf.hostSlice().?[0..SLOT_STRIDE] else arena_slice[slot_off .. slot_off + SLOT_STRIDE];

            const args_slice = self.args_blob.items[node.args_off .. node.args_off + node.args_len];
            try qmd.populateCb0(
                dst_slot[CB0_OFFSET .. CB0_OFFSET + cb0_used],
                cb0_arch,
                node.kern.meta.cb0_template,
                node.grid,
                node.block,
                node.kern.meta.param_base_offset,
                args_slice,
            );

            // Every interior QMD flushes its own SM's L1 -> L2 (.l1_membar) so concurrent sibling
            // groups (e.g. Q/K/V, GDN projections, LM head + MTP snapshot) are 100% L2-visible
            // after WAIT_FOR_IDLE; tail or explicit sysmembar nodes flush to system memory.
            const membar_type: qmd.MembarType = if (is_tail or node.sysmembar_after)
                .l1_sysmembar
            else
                .l1_membar;

            const desc: qmd.QmdDesc = .{
                .program_va = node.kern.code_buf.gpu_va,
                .program_size = @intCast(node.kern.meta.text.len),
                .cb0_va = cb0_va,
                .cb0_size = cb0_used,
                .grid = node.grid,
                .block = node.block,
                .reg_count = node.kern.meta.reg_count,
                .barrier_count = node.kern.meta.barrier_count,
                .shared_mem_bytes = node.kern.meta.effectiveSharedBytes(node.dynamic_shared_bytes),
                .local_mem_high_bytes = 0,
                .sm_version = rm_sess.sm_version,
                .membar_type = membar_type,
                .invalidate_tex_caches = true,
                .invalidate_shader_data_cache = true,
                .invalidate_cb0 = true,
                .prefetch_cb0 = vram_resident and !use_tail_buf,
                .task_chasing = false,
            };

            const next_is_tail = (rev + 1 == n - 1);
            const next_qmd_va = if (vram_chained_tail and next_is_tail)
                self.tail_node_buf.gpu_va
            else
                self.arena_buf.gpu_va + (rev + 1) * SLOT_STRIDE;

            switch (qmd_ver) {
                3 => {
                    var words = try qmd.buildQmdV3(desc);
                    if (mode == .chained and !is_tail) {
                        try qmd.chainQmdV3(&words, next_qmd_va, true);
                    }
                    const bytes = std.mem.asBytes(&words);
                    if (use_tail_buf) {
                        @memcpy(self.qmd_shadow.items[0..256], bytes);
                    } else if (!vram_resident) {
                        @memcpy(self.qmd_shadow.items[rev * 256 .. (rev + 1) * 256], bytes);
                    }
                    @memcpy(dst_slot[0..256], bytes);
                },
                5 => {
                    var words = try qmd.buildQmdV5(desc);
                    if (mode == .chained and !is_tail) {
                        try qmd.chainQmdV5(&words, next_qmd_va, true);
                    }
                    const bytes = std.mem.asBytes(&words);
                    if (use_tail_buf) {
                        @memcpy(self.qmd_shadow.items[0..384], bytes);
                    } else if (!vram_resident) {
                        @memcpy(self.qmd_shadow.items[rev * 384 .. (rev + 1) * 384], bytes);
                    }
                    @memcpy(dst_slot[0..384], bytes);
                },
                else => return ReplayError.UnsupportedQmdVersion,
            }
        }

        memory.cpuStoreFence();
        if (vram_resident) {
            const ce = copy_eng.?;
            // Split kick vs wait: pre-kick errors free both buffers cleanly; post-kick timeout
            // latches dma_timed_out so live-DMA buffers are NEVER unmapped or VA-recycled early!
            const copy_c = try ce.copyAsync(rm_sess, &self.arena_buf, 0, &staging_buf, 0, arena_bytes);
            copy_pending = true;
            ce.chan.wait(copy_c, 5_000_000_000) catch |e| {
                self.dma_timed_out = true;
                ce.chan.uncertain_retirement = true;
                return e;
            };
            copy_pending = false;
        }
        self.mode = mode;
        self.vram_resident = vram_resident;
        self.qmd_ver = qmd_ver;
        self.tail_seq = 0;
        self.compiled = true;
    }

    /// Wait until the previous replay of this graph instance has completely retired.
    pub fn waitIdle(self: *NvReplayGraph, comp: *compute.NvComputeEngine, timeout_ns: u64) !void {
        if (self.in_flight.isNone()) return;
        try comp.chan.wait(self.in_flight, timeout_ns);
        self.in_flight = completion.Completion.none;
    }

    /// Patch `bytes` into node `node_idx`'s kernel argument struct at `arg_byte_off`.
    /// Requires the graph instance to be idle (never races with an in-flight replay!).
    pub fn patchArgs(
        self: *NvReplayGraph,
        comp: *compute.NvComputeEngine,
        node_idx: u32,
        arg_byte_off: u16,
        bytes: []const u8,
    ) !void {
        if (!self.compiled) return ReplayError.GraphNotCompiled;
        if (self.vram_resident) return ReplayError.GraphImmutable;
        if (!self.in_flight.isNone()) {
            if (!(try comp.chan.poll(self.in_flight))) return ReplayError.GraphBusy;
            self.in_flight = completion.Completion.none;
        }
        if (node_idx >= self.nodes.items.len) return ReplayError.InvalidNodeIndex;
        const node = self.nodes.items[node_idx];
        if (@as(usize, arg_byte_off) + bytes.len > node.args_len) return ReplayError.PatchOutOfBounds;

        const arena_slice = self.arena_buf.hostSlice().?;
        const dst_off = @as(usize, node_idx) * SLOT_STRIDE + CB0_OFFSET + node.kern.meta.param_base_offset + arg_byte_off;
        @memcpy(arena_slice[dst_off .. dst_off + bytes.len], bytes);
    }

    /// Verify private tail semaphore guard words were never clobbered by hardware release!
    pub fn verifyTailSemGuards(self: *const NvReplayGraph) bool {
        if (!self.compiled) return true;
        const sem_u64 = self.tail_sem_buf.hostSliceAs(u64).?;
        return sem_u64[0] == 0xcafe_babe_dead_beef and sem_u64[2] == 0xfeed_face_1234_5678;
    }

    /// Submit the compiled graph asynchronously, optionally preceded by a GPU-side cross-queue
    /// 64-bit semaphore wait (`wait_sem_va >= wait_seq`, zero CPU stall!).
    pub fn submitAsyncAfter(
        self: *NvReplayGraph,
        rm_sess: *const rm.RmSession,
        comp: *compute.NvComputeEngine,
        wait_sem_va: ?u64,
        wait_seq: u64,
    ) !completion.Completion {
        if (!self.compiled) return ReplayError.GraphNotCompiled;
        try self.waitIdle(comp, 5_000_000_000);

        const n = self.nodes.items.len;
        const wait_dwords: u32 = if (wait_sem_va != null and wait_seq > 0) 6 else 0;

        switch (self.mode) {
            .flat => {
                // Count exact pushbuffer dwords needed: 4 dwords per dispatch + 2 per barrier.
                var pb_dwords: u32 = wait_dwords;
                for (self.nodes.items) |node| {
                    pb_dwords += 4;
                    if (node.barrier_after) pb_dwords += 2;
                }
                if (pb_dwords + channel.EPILOGUE_DWORDS > comp.chan.pb_dwords_total) {
                    return ReplayError.FlatPushbufferOverflow;
                }

                if (!self.vram_resident) {
                    const arena_slice = self.arena_buf.hostSlice().?;
                    // Restore clean QMD templates in host-mapped flat mode (protects against HW preemption state).
                    const qmd_bytes: usize = if (self.qmd_ver == 3) 256 else 384;
                    for (0..n) |i| {
                        @memcpy(
                            arena_slice[i * SLOT_STRIDE .. i * SLOT_STRIDE + qmd_bytes],
                            self.qmd_shadow.items[i * qmd_bytes .. (i + 1) * qmd_bytes],
                        );
                    }
                    memory.cpuStoreFence();
                }

                var pb = try comp.chan.reservePush(pb_dwords);
                errdefer comp.chan.abortPush();
                if (wait_sem_va) |wva| {
                    if (wait_seq > 0) channel.NvChannel.emitSemWait64(&pb, wva, wait_seq, true);
                }

                for (self.nodes.items, 0..) |node, i| {
                    const qmd_va = self.arena_buf.gpu_va + @as(u64, i) * SLOT_STRIDE;
                    pb.method1(compute.COMPUTE_SUBCHANNEL, abi.NV_COMP_SEND_PCAS_A, @intCast(qmd_va >> 8));
                    pb.method1(compute.COMPUTE_SUBCHANNEL, abi.NV_COMP_SEND_SIGNALING_PCAS2_B, abi.NV_COMP_PCAS2_ACTION_PREFETCH_SCHEDULE);
                    if (node.barrier_after) {
                        pb.method1(compute.COMPUTE_SUBCHANNEL, abi.NV_COMP_WAIT_FOR_IDLE, 0);
                    }
                }

                const c = try comp.chan.finishPushAndKick(rm_sess, &pb);
                self.in_flight = c;
                return c;
            },
            .chained => {
                // Update tail QMD's 64-bit FE_SYSMEMBAR RELEASE0 payload to the next monotonic tail_seq.
                const next_tail_seq = self.tail_seq + 1;
                const tail_idx = n - 1;
                const tail_sem_va = self.tail_sem_buf.gpu_va + 8; // 8-byte aligned payload slot between guards!

                if (self.vram_resident) {
                    const tail_slice = self.tail_node_buf.hostSlice().?;
                    switch (self.qmd_ver) {
                        3 => {
                            var tail_words: [64]u32 = undefined;
                            @memcpy(std.mem.asBytes(&tail_words), self.qmd_shadow.items[0..256]);
                            try qmd.setRelease0V3(&tail_words, tail_sem_va, next_tail_seq);
                            @memcpy(tail_slice[0..256], std.mem.asBytes(&tail_words));
                        },
                        5 => {
                            var tail_words: [96]u32 = undefined;
                            @memcpy(std.mem.asBytes(&tail_words), self.qmd_shadow.items[0..384]);
                            try qmd.setRelease0V5(&tail_words, tail_sem_va, next_tail_seq);
                            @memcpy(tail_slice[0..384], std.mem.asBytes(&tail_words));
                        },
                        else => return ReplayError.UnsupportedQmdVersion,
                    }
                } else {
                    const arena_slice = self.arena_buf.hostSlice().?;
                    const tail_slot_off = tail_idx * SLOT_STRIDE;
                    switch (self.qmd_ver) {
                        3 => {
                            for (0..tail_idx) |i| {
                                @memcpy(
                                    arena_slice[i * SLOT_STRIDE .. i * SLOT_STRIDE + 256],
                                    self.qmd_shadow.items[i * 256 .. (i + 1) * 256],
                                );
                            }
                            var tail_words: [64]u32 = undefined;
                            @memcpy(std.mem.asBytes(&tail_words), self.qmd_shadow.items[tail_idx * 256 .. (tail_idx + 1) * 256]);
                            try qmd.setRelease0V3(&tail_words, tail_sem_va, next_tail_seq);
                            @memcpy(arena_slice[tail_slot_off .. tail_slot_off + 256], std.mem.asBytes(&tail_words));
                        },
                        5 => {
                            for (0..tail_idx) |i| {
                                @memcpy(
                                    arena_slice[i * SLOT_STRIDE .. i * SLOT_STRIDE + 384],
                                    self.qmd_shadow.items[i * 384 .. (i + 1) * 384],
                                );
                            }
                            var tail_words: [96]u32 = undefined;
                            @memcpy(std.mem.asBytes(&tail_words), self.qmd_shadow.items[tail_idx * 384 .. (tail_idx + 1) * 384]);
                            try qmd.setRelease0V5(&tail_words, tail_sem_va, next_tail_seq);
                            @memcpy(arena_slice[tail_slot_off .. tail_slot_off + 384], std.mem.asBytes(&tail_words));
                        },
                        else => return ReplayError.UnsupportedQmdVersion,
                    }
                }

                // Flush QMD + CB0 WC writes before publishing root SEND_PCAS_A!
                memory.cpuStoreFence();

                // Emit ONLY: [optional cross-queue wait (6)] + root PCAS (4) + tail sem wait (6) = 10..16 dwords!
                var pb = try comp.chan.reservePush(wait_dwords + 10);
                errdefer comp.chan.abortPush();
                if (wait_sem_va) |wva| {
                    if (wait_seq > 0) channel.NvChannel.emitSemWait64(&pb, wva, wait_seq, true);
                }

                const root_qmd_va = if (self.vram_resident and n == 1) self.tail_node_buf.gpu_va else self.arena_buf.gpu_va;
                pb.method1(compute.COMPUTE_SUBCHANNEL, abi.NV_COMP_SEND_PCAS_A, @intCast(root_qmd_va >> 8));
                pb.method1(compute.COMPUTE_SUBCHANNEL, abi.NV_COMP_SEND_SIGNALING_PCAS2_B, abi.NV_COMP_PCAS2_ACTION_PREFETCH_SCHEDULE);

                // Self-wait on TAIL QMD's 64-bit FE_SYSMEMBAR release with switch_tsg=false so a shared
                // GR runlist does NOT context-switch out the very TSG executing our tail QMD!
                channel.NvChannel.emitSemWait64(&pb, tail_sem_va, next_tail_seq, false);

                const c = try comp.chan.finishPushAndKick(rm_sess, &pb);
                self.tail_seq = next_tail_seq;
                self.in_flight = c;
                return c;
            },
        }
    }

    pub fn submitAsync(
        self: *NvReplayGraph,
        rm_sess: *const rm.RmSession,
        comp: *compute.NvComputeEngine,
    ) !completion.Completion {
        return self.submitAsyncAfter(rm_sess, comp, null, 0);
    }
};
