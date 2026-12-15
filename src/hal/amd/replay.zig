//! Bare-Metal AMD AQL Static Replay Graph (`AmdReplayGraph`).
//!
//! Compiles an arbitrary sequence of AQL compute dispatches + stage barriers into:
//!   1. One immutable GPU-visible kernarg block (zero per-step kernarg pool wrap/copy!).
//!   2. One immutable array of 64-byte `HsaKernelDispatchPacket` templates.
//!
//! Replay (`submitAsync` / `submitAndWait`) validates ring headroom + signal ownership
//! up front, writes packets [1..N) and packet [0] payload while packet [0] header stays
//! INVALID, updates `write_dispatch_id`, sfences, release-publishes packet [0] header LAST,
//! and rings the hardware doorbell ONCE!

const std = @import("std");
const abi = @import("kfd_abi.zig");
const kfd = @import("kfd.zig");

pub const AmdReplayError = error{
    GraphAlreadyCompiled,
    GraphNotCompiled,
    EmptyGraph,
    GraphTooLargeForRing,
    KernargSizeMismatch,
    GridOverflow,
};

const PendingNode = struct {
    kern: kfd.AmdKernel,
    grid_groups: [3]u32,
    block_threads: [3]u16,
    kernarg_off: u64,
    barrier_before: bool,
};

pub const AmdReplayGraph = struct {
    allocator: std.mem.Allocator,
    nodes: std.ArrayListUnmanaged(PendingNode) = .empty,
    staged_args: std.ArrayListUnmanaged(u8) = .empty,
    pending_barrier: bool = true,

    // Compiled immutable state
    templates: []abi.HsaKernelDispatchPacket = &.{},
    kernarg_mem: kfd.KfdMem = .{},
    compiled: bool = false,

    pub fn init(allocator: std.mem.Allocator) AmdReplayGraph {
        return .{ .allocator = allocator };
    }

    pub fn addBarrier(self: *AmdReplayGraph) void {
        self.pending_barrier = true;
    }

    pub fn addDispatch(
        self: *AmdReplayGraph,
        kern: kfd.AmdKernel,
        grid_groups: [3]u32,
        block_threads: [3]u16,
        args_bytes: []const u8,
    ) !void {
        if (self.compiled) return AmdReplayError.GraphAlreadyCompiled;
        if (args_bytes.len != kern.kernarg_size) return AmdReplayError.KernargSizeMismatch;
        if (grid_groups[0] == 0 or grid_groups[1] == 0 or grid_groups[2] == 0) return AmdReplayError.GridOverflow;
        if (block_threads[0] == 0 or block_threads[1] == 0 or block_threads[2] == 0) return AmdReplayError.GridOverflow;
        _ = std.math.mul(u32, grid_groups[0], @as(u32, block_threads[0])) catch return AmdReplayError.GridOverflow;
        _ = std.math.mul(u32, grid_groups[1], @as(u32, block_threads[1])) catch return AmdReplayError.GridOverflow;
        _ = std.math.mul(u32, grid_groups[2], @as(u32, block_threads[2])) catch return AmdReplayError.GridOverflow;

        // 64-byte align every kernarg slot inside the immutable block
        const off: u64 = self.staged_args.items.len;
        const aligned: usize = @intCast(std.mem.alignForward(u64, @max(args_bytes.len, 16), 64));
        try self.staged_args.ensureUnusedCapacity(self.allocator, aligned);
        self.staged_args.appendSliceAssumeCapacity(args_bytes);
        if (aligned > args_bytes.len) {
            self.staged_args.appendNTimesAssumeCapacity(0, aligned - args_bytes.len);
        }

        try self.nodes.append(self.allocator, .{
            .kern = kern,
            .grid_groups = grid_groups,
            .block_threads = block_threads,
            .kernarg_off = off,
            .barrier_before = self.pending_barrier,
        });
        self.pending_barrier = false;
    }

    pub fn compile(self: *AmdReplayGraph, dev: *kfd.KfdDevice) !void {
        if (self.compiled) return AmdReplayError.GraphAlreadyCompiled;
        const n = self.nodes.items.len;
        if (n == 0) return AmdReplayError.EmptyGraph;
        if (n >= kfd.AqlQueue.RING_PACKETS) return AmdReplayError.GraphTooLargeForRing;

        // Allocate CPU templates FIRST so OOM can never leak an allocated GPU BO!
        const tmpls = try self.allocator.alloc(abi.HsaKernelDispatchPacket, n);
        errdefer self.allocator.free(tmpls);

        const ka_bytes: u64 = @max(@as(u64, self.staged_args.items.len), 4096);
        var ka_mem = try dev.allocHostCached(ka_bytes);
        errdefer dev.freeMem(&ka_mem);
        @memset(ka_mem.slice().?, 0);
        if (self.staged_args.items.len > 0) {
            @memcpy(ka_mem.host_ptr.?[0..self.staged_args.items.len], self.staged_args.items);
        }
        asm volatile ("sfence" ::: .{ .memory = true });

        for (self.nodes.items, 0..) |node, i| {
            const is_first = (i == 0);
            const is_last = (i + 1 == n);
            const barrier = is_first or is_last or node.barrier_before;
            const acq: u16 = if (is_first) abi.HSA_FENCE_SCOPE_SYSTEM else abi.HSA_FENCE_SCOPE_AGENT;
            const rel: u16 = if (is_last) abi.HSA_FENCE_SCOPE_SYSTEM else abi.HSA_FENCE_SCOPE_AGENT;
            tmpls[i] = .{
                .header = abi.aqlHeader(abi.HSA_PACKET_TYPE_KERNEL_DISPATCH, barrier, acq, rel),
                .setup = abi.aqlSetup(3),
                .workgroup_size_x = node.block_threads[0],
                .workgroup_size_y = node.block_threads[1],
                .workgroup_size_z = node.block_threads[2],
                .reserved0 = 0,
                .grid_size_x = node.grid_groups[0] * @as(u32, node.block_threads[0]),
                .grid_size_y = node.grid_groups[1] * @as(u32, node.block_threads[1]),
                .grid_size_z = node.grid_groups[2] * @as(u32, node.block_threads[2]),
                .private_segment_size = node.kern.private_segment_size,
                .group_segment_size = node.kern.group_segment_size,
                .kernel_object = node.kern.kernel_object,
                .kernarg_address = ka_mem.gpu_va + node.kernarg_off,
                .reserved2 = 0,
                .completion_signal = 0,
            };
        }

        self.kernarg_mem = ka_mem;
        self.templates = tmpls;
        self.compiled = true;
    }

    /// Replay the compiled graph into `q` with a single doorbell ring!
    /// HSA 1.2 compliant: writes payloads [4..64) for ALL packets [0..N) while leaving every
    /// header dword INVALID, release-stores 32-bit header dwords for [1..N), publishes
    /// write_dispatch_id, release-stores packet [0] header dword LAST, then rings doorbell ONCE!
    pub fn submitAsync(self: *const AmdReplayGraph, q: *kfd.AqlQueue, sig_slot: usize) !void {
        if (!self.compiled) return AmdReplayError.GraphNotCompiled;
        if (!q.ready) return kfd.KfdError.QueueNotReady;
        if (q.hasStickyFault()) return kfd.KfdError.GpuException;
        if (q.next_pkt_idx != q.last_doorbell_pkt_end) return kfd.KfdError.QueueNotReady;
        const n = self.templates.len;
        try q.reserveBatch(n, 0, sig_slot);
        const sig_va = try q.prepareSignal(sig_slot, 1);

        const base_idx = q.next_pkt_idx;
        const ring = q.ringPackets();
        const mask: u64 = kfd.AqlQueue.RING_PACKETS - 1;
        const first_slot_idx: usize = @intCast(base_idx & mask);

        // 0. Explicitly reset packet [0] header dword to INVALID so ring wraps after lap 1
        //    never expose a stale valid header from a prior lap while payloads are written!
        const inv_dw0: u32 = abi.HSA_PACKET_TYPE_INVALID;
        const slot0_dw0: *u32 = @ptrCast(@alignCast(&ring[first_slot_idx]));
        @atomicStore(u32, slot0_dw0, inv_dw0, .release);
        asm volatile ("sfence" ::: .{ .memory = true });

        // 1. Write payload bytes [4..64) for ALL packets [0..n) while packet [0] header stays INVALID!
        for (0..n) |i| {
            const slot_idx: usize = @intCast((base_idx + i) & mask);
            var pkt = self.templates[i];
            if (i + 1 == n) pkt.completion_signal = sig_va;
            const dst: [*]u8 = @ptrCast(&ring[slot_idx]);
            const src: [*]const u8 = @ptrCast(&pkt);
            @memcpy(dst[4..64], src[4..64]);
        }
        asm volatile ("sfence" ::: .{ .memory = true });

        // 2. Release-publish aligned 32-bit header+setup dwords for packets [1..n)
        for (1..n) |i| {
            const slot_idx: usize = @intCast((base_idx + i) & mask);
            const pkt = self.templates[i];
            const dw0: u32 = @as(u32, pkt.header) | (@as(u32, pkt.setup) << 16);
            const slot_dw0: *u32 = @ptrCast(@alignCast(&ring[slot_idx]));
            @atomicStore(u32, slot_dw0, dw0, .release);
        }

        // 3. Publish write_dispatch_id for all N packets
        const new_next = base_idx + n;
        q.next_pkt_idx = new_next;
        @atomicStore(u64, @as(*u64, @ptrCast(@volatileCast(q.write_ptr.?))), new_next, .release);

        // 4. Flush all writes, release-publish packet [0] header dword LAST, then ring doorbell ONCE!
        asm volatile ("sfence" ::: .{ .memory = true });
        const pkt0 = self.templates[0];
        const dw0_first: u32 = @as(u32, pkt0.header) | (@as(u32, pkt0.setup) << 16);
        @atomicStore(u32, slot0_dw0, dw0_first, .release);
        asm volatile ("sfence" ::: .{ .memory = true });
        if (q.hasStickyFault()) return kfd.KfdError.GpuException;
        q.markPendingSignalAttached(new_next - 1, true);
        try q.ringDoorbellGraph(new_next - 1);
    }

    pub fn submitAndWait(self: *const AmdReplayGraph, q: *kfd.AqlQueue, sig_slot: usize, timeout_ns: u64) !void {
        try self.submitAsync(q, sig_slot);
        try q.waitSignalZero(sig_slot, timeout_ns);
    }

    pub fn deinitChecked(self: *AmdReplayGraph, dev: *kfd.KfdDevice) !void {
        if (self.compiled) {
            try dev.freeMemChecked(&self.kernarg_mem);
            self.allocator.free(self.templates);
            self.templates = &.{};
            self.compiled = false;
        }
        self.nodes.deinit(self.allocator);
        self.staged_args.deinit(self.allocator);
    }

    pub fn deinit(self: *AmdReplayGraph, dev: *kfd.KfdDevice) void {
        self.deinitChecked(dev) catch {};
    }
};
