//! Bare-metal NVIDIA TSG + GPFIFO hardware channel, USERD, pushbuffer ring,
//! 64-bit coherent timeline semaphore, completion-based GP+PB credit tracking,
//! and MMIO doorbell submission (zero libcuda.so, zero syscalls in hot path).

const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi.zig");
const rm = @import("rm.zig");
const uvm = @import("uvm.zig");
const memory = @import("memory.zig");
const buffer = @import("../buffer.zig");
const completion = @import("../completion.zig");

pub const ChannelError = error{
    InvalidChannelConfig,
    ChannelFaulted,
    SubmissionTimedOut,
    PushbufferFull,
    GpfifoFull,
    PacketTooLarge,
    ReservationAlreadyOpen,
    InvalidCompletionQueue,
    ChannelTeardownFailed,
};

pub const EPILOGUE_DWORDS: u32 = 6; // NVC56F_SEM_ADDR_LO (5 data + 1 header)

fn monotonicNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const ChannelConfig = struct {
    queue_id: completion.QueueId,
    engine_type: u32,
    gp_entries: u32 = 64, // power of 2 in [8..1024]
    pb_bytes: u64 = 64 * 1024, // power of 2 >= 64 KiB in control_low40 (< 40-bit VA)
};

pub const NvChannel = struct {
    cfg: ChannelConfig = undefined,
    initialized: bool = false,
    faulted: bool = false,
    uncertain_retirement: bool = false,

    // RM handles (owned strictly by this channel)
    h_tsg: u32 = 0,
    h_ctxshare: u32 = 0,
    h_channel: u32 = 0,
    h_engine_obj: u32 = 0,
    uvm_channel_registered: bool = false,
    work_submit_token: u32 = 0,

    // Reserved VA span registered with UVM for internal channel resources
    uvm_chan_res_va: u64 = 0,
    uvm_chan_res_len: u64 = 0,

    // Backing buffers (all allocated in control_low40 < 40-bit VA!)
    notifier_buf: buffer.Buffer = .{},
    userd_buf: buffer.Buffer = .{},
    gpfifo_buf: buffer.Buffer = .{},
    pushbuf: buffer.Buffer = .{},
    sem_buf: buffer.Buffer = .{},

    // Ring & monotonic completion state (tracks BOTH GPFIFO slots AND pushbuffer bytes!)
    gp_put: u32 = 0,
    gp_tail: u32 = 0,
    pb_produced: u64 = 0, // monotonic dwords produced (including wrap padding)
    pb_retired: u64 = 0, // monotonic dwords retired by completed GPFIFO slots
    pb_dwords_total: u32 = 0,
    next_seq: u64 = 1,
    completed_seq: u64 = 0,
    reservation_open: bool = false,

    // Per-slot completion sequence & monotonic PB end position for safe credit reclamation
    slot_seq: [1024]u64 = .{0} ** 1024,
    slot_pb_end: [1024]u64 = .{0} ** 1024,

    pub fn isFaultedOrUncertain(self: *const NvChannel) bool {
        return self.faulted or self.uncertain_retirement;
    }

    pub fn isIdle(self: *const NvChannel) bool {
        if (!self.initialized) return true;
        if (self.isFaultedOrUncertain()) return false;
        return self.gp_put == self.gp_tail;
    }

    pub fn init(
        self: *NvChannel,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        cfg: ChannelConfig,
    ) !void {
        if (!std.math.isPowerOfTwo(cfg.gp_entries) or cfg.gp_entries < 8 or cfg.gp_entries > 1024) {
            return ChannelError.InvalidChannelConfig;
        }
        if (!std.math.isPowerOfTwo(cfg.pb_bytes) or cfg.pb_bytes < 64 * 1024 or cfg.pb_bytes > 64 * 1024 * 1024) {
            return ChannelError.InvalidChannelConfig;
        }

        self.* = .{
            .cfg = cfg,
            .pb_dwords_total = @intCast(cfg.pb_bytes / 4),
        };
        errdefer self.deinit(rm_sess, uvm_sess, mem);

        // 1. Allocate low-40-bit control buffers:
        self.notifier_buf = try mem.allocBuffer(rm_sess, uvm_sess, 4096, .host_readback_cached, .control_low40, true);
        @memset(self.notifier_buf.hostSlice().?, 0);

        self.userd_buf = try mem.allocBuffer(rm_sess, uvm_sess, 4096, .host_upload_wc, .control_low40, true);
        @memset(self.userd_buf.hostSlice().?, 0);

        const gp_bytes: u64 = @as(u64, cfg.gp_entries) * 8;
        self.gpfifo_buf = try mem.allocBuffer(rm_sess, uvm_sess, gp_bytes, .host_upload_wc, .control_low40, true);
        @memset(self.gpfifo_buf.hostSlice().?, 0);

        self.pushbuf = try mem.allocBuffer(rm_sess, uvm_sess, cfg.pb_bytes, .host_upload_wc, .control_low40, true);
        @memset(self.pushbuf.hostSlice().?, 0);

        self.sem_buf = try mem.allocBuffer(rm_sess, uvm_sess, 4096, .host_coherent, .control_low40, true);
        @memset(self.sem_buf.hostSlice().?, 0);

        // 2. Allocate KEPLER_CHANNEL_GROUP_A (TSG) using the exact driver ABI profile (595=20B, 615=28B, 620=32B).
        self.h_tsg = switch (rm_sess.profile) {
            .v595 => blk: {
                var p: abi.NvChannelGroupAllocParams595 = .{
                    .h_va_space = rm_sess.h_vaspace,
                    .engine_type = cfg.engine_type,
                };
                break :blk try rm_sess.rmAlloc(rm_sess.h_client, rm_sess.h_device, abi.KEPLER_CHANNEL_GROUP_A, &p);
            },
            .v615 => blk: {
                var p: abi.NvChannelGroupAllocParams615 = .{
                    .h_va_space = rm_sess.h_vaspace,
                    .engine_type = cfg.engine_type,
                };
                break :blk try rm_sess.rmAlloc(rm_sess.h_client, rm_sess.h_device, abi.KEPLER_CHANNEL_GROUP_A, &p);
            },
            .v620 => blk: {
                var p: abi.NvChannelGroupAllocParams620 = .{
                    .h_va_space = rm_sess.h_vaspace,
                    .engine_type = cfg.engine_type,
                };
                break :blk try rm_sess.rmAlloc(rm_sess.h_client, rm_sess.h_device, abi.KEPLER_CHANNEL_GROUP_A, &p);
            },
        };

        // 3. Allocate FERMI_CONTEXT_SHARE_A as a child of the TSG (595/615=12B, 620=16B).
        self.h_ctxshare = switch (rm_sess.profile) {
            .v595, .v615 => blk: {
                var ctx_p: abi.NvCtxshareAllocationParameters = .{
                    .h_va_space = rm_sess.h_vaspace,
                    .flags = 0,
                };
                break :blk try rm_sess.rmAlloc(rm_sess.h_client, self.h_tsg, abi.FERMI_CONTEXT_SHARE_A, &ctx_p);
            },
            .v620 => blk: {
                var ctx_p: abi.NvCtxshareAllocationParameters620 = .{
                    .h_va_space = rm_sess.h_vaspace,
                    .flags = 0,
                };
                break :blk try rm_sess.rmAlloc(rm_sess.h_client, self.h_tsg, abi.FERMI_CONTEXT_SHARE_A, &ctx_p);
            },
        };

        // 4. Allocate GPFIFO channel under the TSG using the exact driver ABI profile (595=368B, 615/620=376B).
        const h_notifier = self.notifier_buf.handle.nv.h_memory;
        const h_userd = self.userd_buf.handle.nv.h_memory;
        const gp_va = self.gpfifo_buf.gpu_va;

        self.h_channel = switch (rm_sess.profile) {
            .v595 => blk: {
                var p: abi.NvChannelAllocParams595 = .{
                    .h_object_error = h_notifier,
                    .h_object_buffer = 0,
                    .gp_fifo_offset = gp_va,
                    .gp_fifo_entries = cfg.gp_entries,
                    .h_context_share = self.h_ctxshare,
                    .h_va_space = 0,
                    .engine_type = cfg.engine_type,
                };
                p.h_userd_memory[0] = h_userd;
                p.userd_offset[0] = 0;
                break :blk try rm_sess.rmAlloc(rm_sess.h_client, self.h_tsg, rm_sess.classes.gpfifo, &p);
            },
            .v615, .v620 => blk: {
                var p: abi.NvChannelAllocParams615 = .{
                    .h_object_error = h_notifier,
                    .h_object_buffer = 0,
                    .gp_fifo_offset = gp_va,
                    .gp_fifo_entries = cfg.gp_entries,
                    .h_context_share = self.h_ctxshare,
                    .h_va_space = 0,
                    .engine_type = cfg.engine_type,
                };
                p.h_userd_memory[0] = h_userd;
                p.userd_offset[0] = 0;
                break :blk try rm_sess.rmAlloc(rm_sess.h_client, self.h_tsg, rm_sess.classes.gpfifo, &p);
            },
        };

        self.initialized = true;
    }

    pub fn bindEngineObject(
        self: *NvChannel,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        h_class: u32,
        alloc_params: anytype,
        subchannel: u32,
    ) !void {
        // 1. Allocate the hardware engine object (CE or Compute) on the GPFIFO channel BEFORE
        //    UVM_REGISTER_CHANNEL, so RM creates the GR0/CE channel resources UVM needs to bind.
        self.h_engine_obj = try rm_sess.rmAllocQuiet(rm_sess.h_client, self.h_channel, h_class, alloc_params);

        // 2. Reserve a 64 MiB VA span inside control_low40 (< 40-bit max_channel_va) and register with UVM.
        const chan_res_len: u64 = 64 * 1024 * 1024;
        self.uvm_chan_res_va = try mem.va.reserve(.control_low40, chan_res_len, 2 * 1024 * 1024);
        self.uvm_chan_res_len = chan_res_len;
        try uvm_sess.registerChannelQuiet(rm_sess, self.h_channel, self.uvm_chan_res_va, self.uvm_chan_res_len);
        self.uvm_channel_registered = true;

        // 3. Schedule TSG and retrieve hardware work-submit token.
        var sched: abi.Nva06cCtrlGpfifoScheduleParams = .{
            .enable = 1,
            .skip_submit = 0,
            .skip_enable = 0,
        };
        try rm_sess.rmControl(self.h_tsg, abi.NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &sched);

        var tok: abi.Nvc36fCtrlCmdGpfifoGetWorkSubmitTokenParams = .{};
        try rm_sess.rmControl(self.h_channel, abi.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &tok);
        self.work_submit_token = tok.work_submit_token;

        // 4. Emit SET_OBJECT (method 0x0000) with the 16-bit hardware class ID on the chosen subchannel.
        var pb = try self.reservePush(2);
        errdefer self.abortPush();
        pb.method1(subchannel, abi.NVC56F_SET_OBJECT, h_class & 0xffff);
        const c = try self.finishPushAndKick(rm_sess, &pb);
        try self.wait(c, 2_000_000_000);
    }

    /// Read the hardware-updated 64-bit timeline semaphore with acquire semantics.
    pub fn readCompletedSeq(self: *const NvChannel) u64 {
        const ptr: *const std.atomic.Value(u64) = @ptrCast(@alignCast(self.sem_buf.host_ptr.?));
        return ptr.load(.acquire);
    }

    /// Set the initial sequence baseline (test-only; requires channel to be completely drained).
    pub fn setSeqBaseline(self: *NvChannel, base_seq: u64) !void {
        if (self.gp_put != self.gp_tail) return ChannelError.ChannelFaulted;
        const ptr: *std.atomic.Value(u64) = @ptrCast(@alignCast(self.sem_buf.host_ptr.?));
        ptr.store(base_seq, .release);
        self.completed_seq = base_seq;
        self.next_seq = base_seq + 1;
    }

    /// Observe channel error notifier using acquire loads so async GPU/RM writes are always seen.
    pub fn checkErrorNotifier(self: *const NvChannel) bool {
        const raw = self.notifier_buf.host_ptr orelse return false;
        const words: [*]const std.atomic.Value(u32) = @ptrCast(@alignCast(raw));
        const info32 = words[2].load(.acquire);
        const info16_status = words[3].load(.acquire);
        return info32 != 0 or (info16_status & 0xffff0000) != 0;
    }

    /// Refresh completion watermark, validate channel health, and reclaim retired GPFIFO+PB credits.
    pub fn refreshAndReclaim(self: *NvChannel) !void {
        if (self.faulted) return ChannelError.ChannelFaulted;
        if (self.checkErrorNotifier()) {
            if (!@import("builtin").is_test) {
                if (self.notifier_buf.host_ptr) |raw| {
                    const words: [*]const std.atomic.Value(u32) = @ptrCast(@alignCast(raw));
                    std.debug.print("  [NV CHANNEL FAULT] queue={s} info32={d} info16_status=0x{x} completed={d} next={d}\n", .{
                        @tagName(self.cfg.queue_id.kind),
                        words[2].load(.acquire),
                        words[3].load(.acquire),
                        self.completed_seq,
                        self.next_seq,
                    });
                }
            }
            self.faulted = true;
            return ChannelError.ChannelFaulted;
        }
        var done = self.readCompletedSeq();
        const max_published = self.next_seq - 1;
        if (done > max_published) {
            // Re-read up to 3 times to filter out any transient torn 64-bit DMA write across 2^32.
            for (0..3) |_| {
                std.atomic.spinLoopHint();
                done = self.readCompletedSeq();
                if (done <= max_published) break;
            }
            if (done > max_published) {
                self.faulted = true;
                return ChannelError.ChannelFaulted;
            }
        }
        if (done > self.completed_seq) {
            self.completed_seq = done;
        }
        const mask = self.cfg.gp_entries - 1;
        while (self.gp_tail != self.gp_put) {
            if (self.slot_seq[self.gp_tail] <= self.completed_seq) {
                self.pb_retired = self.slot_pb_end[self.gp_tail];
                self.gp_tail = (self.gp_tail + 1) & mask;
            } else {
                break;
            }
        }
    }

    pub fn poll(self: *NvChannel, c: completion.Completion) !bool {
        if (c.isNone()) {
            try self.refreshAndReclaim();
            return true;
        }
        if (!c.queue.eql(self.cfg.queue_id)) return ChannelError.InvalidCompletionQueue;
        try self.refreshAndReclaim();
        return self.completed_seq >= c.value;
    }

    pub fn wait(self: *NvChannel, c: completion.Completion, timeout_ns: u64) !void {
        if (self.faulted) return ChannelError.ChannelFaulted;
        if (!c.isNone() and !c.queue.eql(self.cfg.queue_id)) return ChannelError.InvalidCompletionQueue;
        const start = monotonicNs();
        var spins: u32 = 0;
        while (true) {
            if (try self.poll(c)) return;
            spins +%= 1;
            if ((spins & 63) == 0) {
                const elapsed = monotonicNs() -| start;
                if (elapsed >= timeout_ns) {
                    // Timeout after kick leaves GPU retirement uncertain; callers must not reuse/free live buffers!
                    self.uncertain_retirement = true;
                    return ChannelError.SubmissionTimedOut;
                }
                if (elapsed >= 12_000_000) {
                    var req: linux.timespec = .{ .sec = 0, .nsec = 10_000 };
                    _ = linux.nanosleep(&req, null);
                    continue;
                }
            }
            std.atomic.spinLoopHint();
        }
    }

    pub fn drain(self: *NvChannel, timeout_ns: u64) !void {
        if (self.faulted) return ChannelError.ChannelFaulted;
        if (self.gp_put == self.gp_tail) {
            try self.refreshAndReclaim();
            self.uncertain_retirement = false;
            return;
        }
        const last: completion.Completion = .{ .queue = self.cfg.queue_id, .value = self.next_seq - 1 };
        try self.wait(last, timeout_ns);
        self.uncertain_retirement = false;
    }

    pub const PushBuilder = struct {
        start_dword: u32,
        cur_dword: u32,
        limit_dword: u32, // hard upper bound of THIS reservation (payload + epilogue)
        wrap_pad: u64,
        buf: [*]u32,
        overflow: bool = false,

        pub fn emit(self: *PushBuilder, word: u32) void {
            if (self.cur_dword >= self.limit_dword) {
                self.overflow = true;
                return;
            }
            self.buf[self.cur_dword] = word;
            self.cur_dword += 1;
        }

        pub fn method1(self: *PushBuilder, subch: u32, method_off: u32, v0: u32) void {
            self.emit(abi.methodHeaderInc(subch, method_off, 1));
            self.emit(v0);
        }

        pub fn methodN(self: *PushBuilder, subch: u32, method_off: u32, vals: []const u32) void {
            self.emit(abi.methodHeaderInc(subch, method_off, @intCast(vals.len)));
            for (vals) |v| self.emit(v);
        }

        pub fn dwordsWritten(self: *const PushBuilder) u32 {
            return self.cur_dword - self.start_dword;
        }
    };

    /// Reserve BOTH 1 GPFIFO slot AND `max_payload_dwords + EPILOGUE_DWORDS` contiguous retired
    /// pushbuffer dwords BEFORE writing a single word. Fully reversible if caller aborts before kick.
    pub fn reservePush(self: *NvChannel, max_payload_dwords: u32) !PushBuilder {
        return self.reservePushInternal(max_payload_dwords, EPILOGUE_DWORDS, true);
    }

    /// Non-blocking reservation variant (used by unit tests & caller-controlled backpressure).
    pub fn tryReservePush(self: *NvChannel, max_payload_dwords: u32) !PushBuilder {
        return self.reservePushInternal(max_payload_dwords, EPILOGUE_DWORDS, false);
    }

    pub fn abortPush(self: *NvChannel) void {
        self.reservation_open = false;
    }

    fn reservePushInternal(self: *NvChannel, max_payload_dwords: u32, epilogue_dwords: u32, allow_wait: bool) !PushBuilder {
        if (self.faulted) return ChannelError.ChannelFaulted;
        if (self.reservation_open) return ChannelError.ReservationAlreadyOpen;
        const total_dwords = std.math.add(u32, max_payload_dwords, epilogue_dwords) catch return ChannelError.PacketTooLarge;
        if (total_dwords == 0 or total_dwords > self.pb_dwords_total) return ChannelError.PacketTooLarge;

        const gp_mask = self.cfg.gp_entries - 1;
        const pb_mask: u64 = self.pb_dwords_total - 1;

        while (true) {
            try self.refreshAndReclaim();

            // When completely idle, rebase cursor to ring offset 0 so any large packet <= pb_dwords_total always fits!
            if (self.gp_put == self.gp_tail) {
                const aligned = std.mem.alignForward(u64, self.pb_produced, self.pb_dwords_total);
                self.pb_produced = aligned;
                self.pb_retired = aligned;
            }

            const ring_off: u32 = @intCast(self.pb_produced & pb_mask);
            const wrap_pad: u64 = if (ring_off + total_dwords > self.pb_dwords_total)
                @as(u64, self.pb_dwords_total - ring_off)
            else
                0;
            const start_dword: u32 = if (wrap_pad > 0) 0 else ring_off;
            const needed_end: u64 = self.pb_produced + wrap_pad + total_dwords;

            const gp_has_room = ((self.gp_put + 1) & gp_mask) != self.gp_tail;
            const pb_has_room = (needed_end - self.pb_retired) <= self.pb_dwords_total;

            if (gp_has_room and pb_has_room) {
                self.reservation_open = true;
                const ptr: [*]u32 = @ptrCast(@alignCast(self.pushbuf.host_ptr.?));
                return .{
                    .start_dword = start_dword,
                    .cur_dword = start_dword,
                    .limit_dword = start_dword + total_dwords,
                    .wrap_pad = wrap_pad,
                    .buf = ptr,
                };
            }

            if (!allow_wait) {
                return if (!gp_has_room) ChannelError.GpfifoFull else ChannelError.PushbufferFull;
            }
            if (self.gp_tail == self.gp_put) {
                return ChannelError.PushbufferFull;
            }
            // Wait for oldest unretired GPFIFO slot to free GP and PB credits (generous 30s watchdog).
            const oldest_seq = self.slot_seq[self.gp_tail];
            try self.wait(.{ .queue = self.cfg.queue_id, .value = oldest_seq }, 30_000_000_000);
        }
    }

    /// Emit a host 64-bit GPU semaphore acquire wait (`ACQ_CIRC_GEQ`).
    /// Set `switch_tsg = true` for cross-queue waits (yield TSG while waiting on another engine),
    /// and `switch_tsg = false` for self-waits on this channel's own tail QMD release!
    pub fn emitSemWait64(pb: *PushBuilder, sem_va: u64, target_seq: u64, switch_tsg: bool) void {
        const sem_exec: u32 = abi.NVC56F_SEM_EXECUTE_OPERATION_ACQ_CIRC_GEQ |
            (if (switch_tsg) abi.NVC56F_SEM_EXECUTE_ACQUIRE_SWITCH_TSG_EN else 0) |
            abi.NVC56F_SEM_EXECUTE_PAYLOAD_SIZE_64BIT;
        pb.methodN(0, abi.NVC56F_SEM_ADDR_LO, &.{
            @truncate(sem_va),
            @truncate(sem_va >> 32),
            @truncate(target_seq),
            @truncate(target_seq >> 32),
            sem_exec,
        });
    }

    /// Append a 64-bit system-visible WFI timeline semaphore release, publish the GPFIFO entry
    /// with proper WC ordering, update USERD.GPPut, and ring the hardware MMIO doorbell!
    pub fn finishPushAndKick(self: *NvChannel, rm_sess: *const rm.RmSession, pb: *PushBuilder) !completion.Completion {
        defer self.reservation_open = false;
        if (self.faulted) return ChannelError.ChannelFaulted;
        if (pb.overflow or pb.cur_dword + EPILOGUE_DWORDS > pb.limit_dword) return ChannelError.PacketTooLarge;

        const seq = self.next_seq;
        self.next_seq += 1;

        // Emit host 64-bit semaphore release (WFI enabled).
        const sem_va = self.sem_buf.gpu_va;
        const sem_exec: u32 = abi.NVC56F_SEM_EXECUTE_OPERATION_RELEASE |
            abi.NVC56F_SEM_EXECUTE_RELEASE_WFI_EN |
            abi.NVC56F_SEM_EXECUTE_PAYLOAD_SIZE_64BIT;
        pb.methodN(0, abi.NVC56F_SEM_ADDR_LO, &.{
            @truncate(sem_va),
            @truncate(sem_va >> 32),
            @truncate(seq),
            @truncate(seq >> 32),
            sem_exec,
        });

        const dwords = pb.dwordsWritten();
        const pb_va = self.pushbuf.gpu_va + @as(u64, pb.start_dword) * 4;
        const new_pb_end = self.pb_produced + pb.wrap_pad + dwords;
        self.pb_produced = new_pb_end;

        // 1. Drain WC stores for pushbuffer payload before publishing GPFIFO entry.
        memory.cpuStoreFence();

        // 2. Write GPFIFO entry & record completion + PB credit metadata.
        const gp_mask = self.cfg.gp_entries - 1;
        const gp_entries_ptr: [*]volatile u64 = @ptrCast(@alignCast(self.gpfifo_buf.host_ptr.?));
        gp_entries_ptr[self.gp_put] = abi.encodeGpEntry(pb_va, dwords);
        self.slot_seq[self.gp_put] = seq;
        self.slot_pb_end[self.gp_put] = new_pb_end;
        self.gp_put = (self.gp_put + 1) & gp_mask;

        // 3. Drain WC stores for GPFIFO entry before updating USERD.GPPut.
        memory.cpuStoreFence();

        // 4. Publish USERD.GPPut (offset 0x8c on both C56F and C96F).
        const userd_u32: [*]volatile u32 = @ptrCast(@alignCast(self.userd_buf.host_ptr.?));
        userd_u32[abi.USERD_GP_PUT_OFFSET / 4] = self.gp_put;

        // 5. Order USERD write before MMIO doorbell!
        memory.cpuFullFence();

        // 6. Ring hardware MMIO doorbell with this channel's work_submit_token (0 syscalls!).
        rm_sess.ringDoorbell(self.work_submit_token);

        return .{ .queue = self.cfg.queue_id, .value = seq };
    }

    pub fn deinitChecked(
        self: *NvChannel,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
    ) !void {
        var had_err = false;
        // Drain channel BEFORE UVM_UNREGISTER_CHANNEL because unregister resets the channel!
        if (self.initialized and !self.faulted) {
            self.drain(2_000_000_000) catch {
                self.faulted = true;
                had_err = true;
            };
        }

        if (self.uvm_channel_registered and self.h_channel != 0) {
            if (uvm_sess.unregisterChannel(rm_sess, self.h_channel)) |_| {
                self.uvm_channel_registered = false;
            } else |_| {
                self.faulted = true;
                had_err = true;
            }
        }
        // Only recycle channel resource VA if unregister succeeded and channel is not faulted!
        if (self.uvm_chan_res_va != 0 and !self.uvm_channel_registered and !self.faulted) {
            mem.va.recycle(.control_low40, self.uvm_chan_res_va, self.uvm_chan_res_len);
            self.uvm_chan_res_va = 0;
            self.uvm_chan_res_len = 0;
        }
        if (self.h_engine_obj != 0) {
            if (rm_sess.rmFree(self.h_channel, self.h_engine_obj)) |_| {
                self.h_engine_obj = 0;
            } else |_| {
                had_err = true;
            }
        }
        if (self.h_channel != 0) {
            if (rm_sess.rmFree(self.h_tsg, self.h_channel)) |_| {
                self.h_channel = 0;
            } else |_| {
                had_err = true;
            }
        }
        if (self.h_ctxshare != 0) {
            if (rm_sess.rmFree(self.h_tsg, self.h_ctxshare)) |_| {
                self.h_ctxshare = 0;
            } else |_| {
                had_err = true;
            }
        }
        if (self.h_tsg != 0) {
            if (rm_sess.rmFree(rm_sess.h_device, self.h_tsg)) |_| {
                self.h_tsg = 0;
            } else |_| {
                had_err = true;
            }
        }

        // Only free backing channel buffers if channel was cleanly drained & unregistered!
        if (!self.faulted and !self.uvm_channel_registered) {
            if (self.sem_buf.size > 0) mem.freeBufferChecked(rm_sess, uvm_sess, &self.sem_buf) catch {
                had_err = true;
            };
            if (self.pushbuf.size > 0) mem.freeBufferChecked(rm_sess, uvm_sess, &self.pushbuf) catch {
                had_err = true;
            };
            if (self.gpfifo_buf.size > 0) mem.freeBufferChecked(rm_sess, uvm_sess, &self.gpfifo_buf) catch {
                had_err = true;
            };
            if (self.userd_buf.size > 0) mem.freeBufferChecked(rm_sess, uvm_sess, &self.userd_buf) catch {
                had_err = true;
            };
            if (self.notifier_buf.size > 0) mem.freeBufferChecked(rm_sess, uvm_sess, &self.notifier_buf) catch {
                had_err = true;
            };
        }
        self.initialized = false;
        if (had_err) return ChannelError.ChannelTeardownFailed;
    }

    pub fn deinit(
        self: *NvChannel,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
    ) void {
        self.deinitChecked(rm_sess, uvm_sess, mem) catch {};
    }
};

test "GPFIFO entry and method header encoding" {
    const hdr = abi.methodHeaderInc(4, abi.NVC7B5_OFFSET_IN_UPPER, 4);
    try std.testing.expectEqual(@as(u32, 0x2004_8100), hdr);

    const gpe = abi.encodeGpEntry(0x0020_0000_0100, 12);
    const e0: u32 = @truncate(gpe);
    const e1: u32 = @truncate(gpe >> 32);
    try std.testing.expectEqual(@as(u32, 0x0000_0100), e0);
    try std.testing.expectEqual(@as(u32, 0x20 | (12 << 10)), e1);
}

test "Stalled consumer cannot overwrite unretired pushbuffer bytes and completion enforces queue+notifier" {
    var notifier_mem: [1024]u32 align(64) = .{0} ** 1024;
    var userd_mem: [1024]u32 align(64) = .{0} ** 1024;
    var gpfifo_mem: [1024]u64 align(64) = .{0} ** 1024;
    var pb_mem: [16384]u32 align(64) = .{0} ** 16384;
    var sem_mem: [512]u64 align(64) = .{0} ** 512;
    var doorbell_mem: [64]u32 align(64) = .{0} ** 64;

    var fake_rm: rm.RmSession = .{};
    fake_rm.usermode_mmio = @ptrCast(&doorbell_mem);

    var ch: NvChannel = .{
        .cfg = .{
            .queue_id = .{ .kind = .copy, .index = 0 },
            .engine_type = abi.NV2080_ENGINE_TYPE_COPY0,
            .gp_entries = 1024,
            .pb_bytes = 64 * 1024,
        },
        .initialized = true,
        .pb_dwords_total = 16384,
        .notifier_buf = .{ .gpu_va = 0x20_0000_0000, .requested_size = 4096, .size = 4096, .host_ptr = @ptrCast(&notifier_mem) },
        .userd_buf = .{ .gpu_va = 0x20_0001_0000, .requested_size = 4096, .size = 4096, .host_ptr = @ptrCast(&userd_mem) },
        .gpfifo_buf = .{ .gpu_va = 0x20_0002_0000, .requested_size = 8192, .size = 8192, .host_ptr = @ptrCast(&gpfifo_mem) },
        .pushbuf = .{ .gpu_va = 0x20_0003_0000, .requested_size = 65536, .size = 65536, .host_ptr = @ptrCast(&pb_mem) },
        .sem_buf = .{ .gpu_va = 0x20_0005_0000, .requested_size = 4096, .size = 4096, .host_ptr = @ptrCast(&sem_mem) },
    };

    // 1. Wrong queue completion must be rejected!
    try std.testing.expectError(
        ChannelError.InvalidCompletionQueue,
        ch.poll(.{ .queue = .{ .kind = .compute, .index = 0 }, .value = 1 }),
    );

    // 2. Stalled consumer: submit 26-dword packets until PB fills BEFORE GP ring fills!
    //    Must return PushbufferFull BEFORE overwriting pb_mem[0]!
    var submitted: u32 = 0;
    while (true) {
        var pb = ch.tryReservePush(20) catch |err| {
            try std.testing.expectEqual(ChannelError.PushbufferFull, err);
            break;
        };
        for (0..20) |w| pb.emit(0x1000_0000 + submitted * 32 + @as(u32, @intCast(w)));
        _ = try ch.finishPushAndKick(&fake_rm, &pb);
        submitted += 1;
    }
    try std.testing.expectEqual(@as(u32, 16384 / 26), submitted); // PB fills at 630 packets while GP still has 393 slots!
    try std.testing.expectEqual(@as(u32, 0x1000_0000), pb_mem[0]); // First packet UNTOUCHED!

    // 3. Advance hardware semaphore by 10 -> credits reclaim -> new submissions succeed!
    const sem_atom: *std.atomic.Value(u64) = @ptrCast(&sem_mem[0]);
    sem_atom.store(10, .release);
    try std.testing.expect(try ch.poll(.{ .queue = .{ .kind = .copy, .index = 0 }, .value = 10 }));
    var pb_after = try ch.tryReservePush(10);
    pb_after.emit(0xaaaa_bbbb);
    _ = try ch.finishPushAndKick(&fake_rm, &pb_after);

    // 3b. Idle channel rebase: drain completely at non-zero cursor offset, then reserve S = T - 6!
    sem_atom.store(ch.next_seq - 1, .release);
    try ch.refreshAndReclaim();
    try std.testing.expectEqual(ch.gp_put, ch.gp_tail);
    const pb_large = try ch.tryReservePush(16384 - EPILOGUE_DWORDS);
    try std.testing.expectEqual(@as(u32, 0), pb_large.start_dword);
    ch.abortPush();

    // 4. Synthetic error notifier must fail poll even when semaphore reached target!
    notifier_mem[2] = 0x1f;
    try std.testing.expectError(
        ChannelError.ChannelFaulted,
        ch.poll(.{ .queue = .{ .kind = .copy, .index = 0 }, .value = 1 }),
    );
}
