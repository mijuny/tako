//! Bare-metal NVIDIA hardware Copy Engine (DMA_COPY: AMPERE_DMA_COPY_B / BLACKWELL_DMA_COPY_B)
//! performing pitch-linear byte copies asynchronously with 64-bit Completion tracking.

const std = @import("std");
const abi = @import("abi.zig");
const rm = @import("rm.zig");
const uvm = @import("uvm.zig");
const memory = @import("memory.zig");
const channel = @import("channel.zig");
const buffer = @import("../buffer.zig");
const completion = @import("../completion.zig");

pub const CopyError = error{
    CopyOutOfBounds,
    CopyOverlapUnsupported,
    WrongOwnerSession,
    ZeroCopySize,
    NoWorkingCopyEngine,
};

pub const COPY_SUBCHANNEL: u32 = 4;
/// Maximum bytes per single pitch-linear LINE_LENGTH_IN command (keep comfortably < 2^31).
const MAX_CHUNK_BYTES: u64 = 256 * 1024 * 1024;

pub const NvCopyEngine = struct {
    chan: channel.NvChannel = .{},
    engine_type: u32 = 0,

    pub fn init(
        self: *NvCopyEngine,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
        gp_entries: u32,
    ) !void {
        self.* = .{};
        // Probe candidate async copy engines (COPY0..COPY4) until one binds cleanly.
        const candidates = [_]u32{
            abi.NV2080_ENGINE_TYPE_COPY0,
            abi.NV2080_ENGINE_TYPE_COPY1,
            abi.NV2080_ENGINE_TYPE_COPY2,
            abi.NV2080_ENGINE_TYPE_COPY3,
            abi.NV2080_ENGINE_TYPE_COPY4,
        };
        for (candidates) |eng| {
            self.chan.init(rm_sess, uvm_sess, mem, .{
                .queue_id = .{ .kind = .copy, .index = 0 },
                .engine_type = eng,
                .gp_entries = gp_entries,
                .pb_bytes = 64 * 1024,
            }) catch continue;

            var ce_p: abi.Nvc0b5AllocationParameters = .{
                .version = abi.NVC0B5_ALLOCATION_PARAMETERS_VERSION_1,
                .engine_type = eng,
            };
            self.chan.bindEngineObject(rm_sess, uvm_sess, mem, rm_sess.classes.copy, &ce_p, COPY_SUBCHANNEL) catch {
                self.chan.deinit(rm_sess, uvm_sess, mem);
                continue;
            };
            self.engine_type = eng;
            return;
        }
        return CopyError.NoWorkingCopyEngine;
    }

    pub fn deinitChecked(
        self: *NvCopyEngine,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
    ) !void {
        try self.chan.deinitChecked(rm_sess, uvm_sess, mem);
    }

    pub fn deinit(
        self: *NvCopyEngine,
        rm_sess: *rm.RmSession,
        uvm_sess: *const uvm.UvmSession,
        mem: *memory.NvMemoryManager,
    ) void {
        self.chan.deinit(rm_sess, uvm_sess, mem);
    }

    /// Submit a pitch-linear hardware DMA copy, optionally preceded by a GPU-side 64-bit semaphore wait
    /// (zero CPU stall between compute completion and DMA readback!).
    pub fn copyAsyncAfter(
        self: *NvCopyEngine,
        rm_sess: *const rm.RmSession,
        dst: *buffer.Buffer,
        dst_off: u64,
        src: *buffer.Buffer,
        src_off: u64,
        size: u64,
        wait_sem_va: ?u64,
        wait_seq: u64,
    ) !completion.Completion {
        if (size == 0) return CopyError.ZeroCopySize;
        if (dst.owner_session_id == 0 or dst.owner_session_id != src.owner_session_id) return CopyError.WrongOwnerSession;
        if (dst_off > dst.requested_size or size > dst.requested_size - dst_off) return CopyError.CopyOutOfBounds;
        if (src_off > src.requested_size or size > src.requested_size - src_off) return CopyError.CopyOutOfBounds;
        if (dst.id == src.id) {
            const dst_end = dst_off + size;
            const src_end = src_off + size;
            if (dst_off < src_end and src_off < dst_end) return CopyError.CopyOverlapUnsupported;
        }

        var remaining = size;
        var cur_src = src.gpu_va + src_off;
        var cur_dst = dst.gpu_va + dst_off;
        var last_c = completion.Completion.none;
        var pending_wait_va = wait_sem_va;

        const launch_flags: u32 = abi.NVC7B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED |
            abi.NVC7B5_LAUNCH_DMA_FLUSH_ENABLE_TRUE |
            abi.NVC7B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH |
            abi.NVC7B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH;

        while (remaining > 0) {
            const chunk: u32 = @intCast(@min(remaining, MAX_CHUNK_BYTES));
            const wait_dwords: u32 = if (pending_wait_va != null and wait_seq > 0) 6 else 0;
            var pb = try self.chan.reservePush(10 + wait_dwords);
            errdefer self.chan.abortPush();

            if (pending_wait_va) |wva| {
                if (wait_seq > 0) {
                    channel.NvChannel.emitSemWait64(&pb, wva, wait_seq, true);
                }
                pending_wait_va = null;
            }

            // OFFSET_IN_UPPER (0x400), OFFSET_IN_LOWER (0x404), OFFSET_OUT_UPPER (0x408), OFFSET_OUT_LOWER (0x40c)
            pb.methodN(COPY_SUBCHANNEL, abi.NVC7B5_OFFSET_IN_UPPER, &.{
                @truncate(cur_src >> 32),
                @truncate(cur_src),
                @truncate(cur_dst >> 32),
                @truncate(cur_dst),
            });
            // LINE_LENGTH_IN (0x418), LINE_COUNT (0x41c)
            pb.methodN(COPY_SUBCHANNEL, abi.NVC7B5_LINE_LENGTH_IN, &.{ chunk, 1 });
            // LAUNCH_DMA (0x300)
            pb.method1(COPY_SUBCHANNEL, abi.NVC7B5_LAUNCH_DMA, launch_flags);

            last_c = try self.chan.finishPushAndKick(rm_sess, &pb);
            dst.noteUse(last_c);
            src.noteUse(last_c);
            cur_src += chunk;
            cur_dst += chunk;
            remaining -= chunk;
        }

        return last_c;
    }

    pub fn copyAsync(
        self: *NvCopyEngine,
        rm_sess: *const rm.RmSession,
        dst: *buffer.Buffer,
        dst_off: u64,
        src: *buffer.Buffer,
        src_off: u64,
        size: u64,
    ) !completion.Completion {
        return self.copyAsyncAfter(rm_sess, dst, dst_off, src, src_off, size, null, 0);
    }

    pub fn copySync(
        self: *NvCopyEngine,
        rm_sess: *const rm.RmSession,
        dst: *buffer.Buffer,
        dst_off: u64,
        src: *buffer.Buffer,
        src_off: u64,
        size: u64,
        timeout_ns: u64,
    ) !void {
        const c = try self.copyAsync(rm_sess, dst, dst_off, src, src_off, size);
        try self.chan.wait(c, timeout_ns);
    }
};
