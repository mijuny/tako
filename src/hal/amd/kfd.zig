//! Zero-ROCm Bare-Metal AMD KFD Session, GPU Memory Manager & AQL Compute Queue.
//! Talks directly to `/dev/kfd` and `/dev/dri/renderD<minor>` via Linux ioctl/mmap.
//! Zero libhsa-runtime64.so, zero libamdhip64.so, zero libvulkan.so, zero libc.

const std = @import("std");
const linux = std.os.linux;
const abi = @import("kfd_abi.zig");
const topo = @import("topology.zig");
const hsaco = @import("hsaco.zig");

pub const KfdError = error{
    KfdOpenFailed,
    RenderNodeOpenFailed,
    UnsupportedKfdVersion,
    UnsupportedAmdIsa,
    UnsupportedTopology,
    NoAmdGpuFound,
    ApertureNotFound,
    VaReserveFailed,
    VaOutOfAperture,
    CpuMapFailed,
    DoorbellMapFailed,
    MapToGpuIncomplete,
    UnmapFromGpuIncomplete,
    QueueRingFull,
    QueueNotReady,
    QueueFaulted,
    QueueStillActive,
    KernargPoolExhausted,
    KernargSizeMismatch,
    GridOverflow,
    InvalidSignalSlot,
    GpuException,
    GpuTimeout,
    BufferTooSmall,
    InvalidAlignment,
    DeviceTeardownFailed,
};

pub const KfdMem = struct {
    handle: u64 = 0,
    gpu_va: u64 = 0,
    size: u64 = 0,
    va_reserve_size: u64 = 0,
    host_ptr: ?[*]u8 = null,
    cpu_mapped: bool = false,
    gpu_mapped: bool = false,
    is_vram: bool = false,
    allocated: bool = false,

    pub fn slice(self: *const KfdMem) ?[]u8 {
        const p = self.host_ptr orelse return null;
        return p[0..@intCast(self.size)];
    }

    pub fn sliceAs(self: *const KfdMem, comptime T: type) ?[]T {
        const p = self.host_ptr orelse return null;
        const typed: [*]T = @ptrCast(@alignCast(p));
        return typed[0..@intCast(self.size / @sizeOf(T))];
    }
};

pub const LoadedHsaco = struct {
    code_mem: KfdMem = .{},
    img: hsaco.ParsedImage = undefined,
    loaded: bool = false,

    pub fn kernelVa(self: *const LoadedHsaco, kinfo: hsaco.KernelInfo) u64 {
        return self.code_mem.gpu_va + kinfo.kd_rel_offset;
    }
};

pub const AmdKernel = struct {
    kernel_object: u64,
    group_segment_size: u32,
    private_segment_size: u32,
    kernarg_size: u32,
};

pub const AqlQueue = struct {
    pub const RING_PACKETS: usize = 4096;
    pub const RING_BYTES: u64 = RING_PACKETS * 64;
    pub const DOORBELL_MMAP_BYTES: usize = 8192;
    pub const MAX_SIGNALS: usize = 64;
    pub const ERR_WORD_OFFSET: usize = 512;

    queue_id: u32 = 0,
    ring_mem: KfdMem = .{},
    rw_mem: KfdMem = .{},
    eop_mem: KfdMem = .{},
    cwsr_mem: KfdMem = .{},
    sig_mem: KfdMem = .{},
    kernarg_mem: KfdMem = .{},

    doorbell_map: ?[*]u8 = null,
    doorbell_ptr: ?*volatile u64 = null,
    write_ptr: ?*volatile u64 = null,
    read_ptr: ?*volatile u64 = null,
    err_word: ?*volatile u64 = null,

    next_pkt_idx: u64 = 0,
    last_doorbell_pkt_end: u64 = 0,
    submitted_seq: u64 = 0,
    retired_seq: u64 = 0,
    active_signals: u64 = 0,
    slot_end_seq: [MAX_SIGNALS]u64 = .{0} ** MAX_SIGNALS,
    pending_sig_slot: ?usize = null,
    pending_sig_va: u64 = 0,
    pending_sig_pkt: ?u64 = null,
    pending_sig_barrier: bool = false,
    untracked_submitted: bool = false,
    staged_unsubmitted: bool = false,
    staged_after_last_enqueue: bool = false,
    kernarg_cursor: u64 = 0,
    faulted: bool = false,
    created: bool = false,
    ready: bool = false,

    pub fn hasStickyFault(self: *AqlQueue) bool {
        if (self.faulted) return true;
        if (self.err_word) |ew| {
            const err_bits = @atomicLoad(u64, @as(*const u64, @ptrCast(@volatileCast(ew))), .acquire);
            if (err_bits != 0) {
                self.faulted = true;
                return true;
            }
        }
        return false;
    }

    /// True ONLY when every submitted batch has retired via an acquire completion signal,
    /// no untracked doorbell submission exists, and no kernargs are staged awaiting submission!
    /// NEVER inferred from `read_dispatch_id` (CP advances read_ptr on fetch, before wave completion).
    pub fn isIdle(self: *const AqlQueue) bool {
        if (!self.created and !self.ready) return true;
        if (self.faulted) return false;
        if (self.err_word) |ew| {
            if (@atomicLoad(u64, @as(*const u64, @ptrCast(@volatileCast(ew))), .acquire) != 0) return false;
        }
        return !self.untracked_submitted and !self.staged_unsubmitted and
            self.next_pkt_idx == self.last_doorbell_pkt_end and
            self.submitted_seq == self.retired_seq and self.active_signals == 0;
    }

    pub fn resetKernargPoolIfIdle(self: *AqlQueue) void {
        if (self.isIdle()) self.kernarg_cursor = 0;
    }

    /// Pre-flight check for a whole batch BEFORE publishing any AQL packet header!
    pub fn reserveBatch(self: *AqlQueue, num_packets: usize, kernarg_bytes_aligned: u64, sig_slot: usize) !void {
        if (self.hasStickyFault()) return KfdError.QueueFaulted;
        if (!self.ready) return KfdError.QueueFaulted;
        if (sig_slot >= MAX_SIGNALS) return KfdError.InvalidSignalSlot;
        if ((self.active_signals & (@as(u64, 1) << @intCast(sig_slot))) != 0) return KfdError.InvalidSignalSlot;
        if (num_packets == 0 or num_packets >= RING_PACKETS) return KfdError.QueueRingFull;
        const read_idx = @atomicLoad(u64, @as(*const u64, @ptrCast(@volatileCast(self.read_ptr.?))), .acquire);
        const in_ring = self.next_pkt_idx - read_idx;
        if (in_ring + @as(u64, @intCast(num_packets)) >= RING_PACKETS) return KfdError.QueueRingFull;
        if (kernarg_bytes_aligned > self.kernarg_mem.size) return KfdError.KernargPoolExhausted;
        if (self.kernarg_cursor + kernarg_bytes_aligned > self.kernarg_mem.size) {
            if (!self.isIdle()) return KfdError.KernargPoolExhausted;
            self.kernarg_cursor = 0;
        }
    }

    pub fn ringPackets(self: *const AqlQueue) [*]abi.HsaKernelDispatchPacket {
        return @ptrCast(@alignCast(self.ring_mem.host_ptr.?));
    }

    pub fn signalPtr(self: *const AqlQueue, slot: usize) *volatile abi.AmdHsaSignal {
        const base: [*]volatile abi.AmdHsaSignal = @ptrCast(@alignCast(self.sig_mem.host_ptr.?));
        return &base[slot];
    }

    pub fn signalVa(self: *const AqlQueue, slot: usize) u64 {
        return self.sig_mem.gpu_va + @as(u64, slot) * 64;
    }

    /// Stage kernel args into coherent GPU-visible kernarg pool (64-byte aligned).
    /// Validates descriptor kernarg_size and refuses to overwrite in-flight or staged args!
    pub fn stageKernargsFor(self: *AqlQueue, kern: AmdKernel, args_bytes: []const u8) !u64 {
        if (self.hasStickyFault()) return KfdError.QueueFaulted;
        if (args_bytes.len != kern.kernarg_size) return KfdError.KernargSizeMismatch;
        const aligned = std.mem.alignForward(u64, @max(args_bytes.len, 16), 64);
        if (aligned > self.kernarg_mem.size) return KfdError.KernargPoolExhausted;
        if (self.kernarg_cursor + aligned > self.kernarg_mem.size) {
            if (!self.isIdle()) return KfdError.KernargPoolExhausted;
            self.kernarg_cursor = 0;
        }
        const off = self.kernarg_cursor;
        self.kernarg_cursor += aligned;
        self.staged_unsubmitted = true;
        self.staged_after_last_enqueue = true;
        const dst = self.kernarg_mem.host_ptr.? + @as(usize, @intCast(off));
        @memcpy(dst[0..args_bytes.len], args_bytes);
        return self.kernarg_mem.gpu_va + off;
    }

    /// Push a single AQL Kernel Dispatch packet (payload first, sfence, release-publish header dword).
    /// NOTE: `grid_groups` is in WORKGROUPS; converted to HSA WORK-ITEMS internally with overflow checks!
    pub fn enqueueKernel(
        self: *AqlQueue,
        kern: AmdKernel,
        grid_groups: [3]u32,
        block_threads: [3]u16,
        kernarg_va: u64,
        barrier: bool,
        acquire_scope: u16,
        release_scope: u16,
        completion_sig_va: u64,
    ) !u64 {
        if (!self.ready) return KfdError.QueueNotReady;
        if (self.hasStickyFault()) return KfdError.QueueFaulted;
        if (grid_groups[0] == 0 or grid_groups[1] == 0 or grid_groups[2] == 0) return KfdError.GridOverflow;
        if (block_threads[0] == 0 or block_threads[1] == 0 or block_threads[2] == 0) return KfdError.GridOverflow;
        const gx = std.math.mul(u32, grid_groups[0], @as(u32, block_threads[0])) catch return KfdError.GridOverflow;
        const gy = std.math.mul(u32, grid_groups[1], @as(u32, block_threads[1])) catch return KfdError.GridOverflow;
        const gz = std.math.mul(u32, grid_groups[2], @as(u32, block_threads[2])) catch return KfdError.GridOverflow;

        const read_idx = @atomicLoad(u64, @as(*const u64, @ptrCast(@volatileCast(self.read_ptr.?))), .acquire);
        if (self.next_pkt_idx - read_idx >= RING_PACKETS - 1) return KfdError.QueueRingFull;
        // Reject duplicate attachment of a single pending completion signal to a second packet BEFORE touching the ring!
        if (completion_sig_va != 0 and self.pending_sig_slot != null and completion_sig_va == self.pending_sig_va and self.pending_sig_pkt != null) {
            return KfdError.InvalidSignalSlot;
        }

        const pkt_idx = self.next_pkt_idx;
        const slot_idx: usize = @intCast(pkt_idx & (RING_PACKETS - 1));
        const slot = &self.ringPackets()[slot_idx];

        const pkt = abi.HsaKernelDispatchPacket{
            .header = abi.aqlHeader(abi.HSA_PACKET_TYPE_KERNEL_DISPATCH, barrier, acquire_scope, release_scope),
            .setup = abi.aqlSetup(3),
            .workgroup_size_x = block_threads[0],
            .workgroup_size_y = block_threads[1],
            .workgroup_size_z = block_threads[2],
            .reserved0 = 0,
            .grid_size_x = gx,
            .grid_size_y = gy,
            .grid_size_z = gz,
            .private_segment_size = kern.private_segment_size,
            .group_segment_size = kern.group_segment_size,
            .kernel_object = kern.kernel_object,
            .kernarg_address = kernarg_va,
            .reserved2 = 0,
            .completion_signal = completion_sig_va,
        };

        // 0. Reset slot header to INVALID before payload write (safe across ring wrap laps!).
        const slot_dw0: *u32 = @ptrCast(@alignCast(slot));
        @atomicStore(u32, slot_dw0, @as(u32, abi.HSA_PACKET_TYPE_INVALID), .release);
        asm volatile ("sfence" ::: .{ .memory = true });

        // 1. Write payload bytes [4..64) FIRST while header is INVALID!
        const dst_bytes: [*]u8 = @ptrCast(slot);
        const src_bytes: [*]const u8 = @ptrCast(&pkt);
        @memcpy(dst_bytes[4..64], src_bytes[4..64]);

        // 2. Advance write_dispatch_id BEFORE publishing packet header & ringing doorbell.
        self.next_pkt_idx = pkt_idx + 1;
        @atomicStore(u64, @as(*u64, @ptrCast(@volatileCast(self.write_ptr.?))), self.next_pkt_idx, .release);

        // 3. Flush payload + kernarg writes (important on WC/uncached mappings) before header publication.
        asm volatile ("sfence" ::: .{ .memory = true });
        const first_dw: u32 = @as(u32, pkt.header) | (@as(u32, pkt.setup) << 16);
        @atomicStore(u32, slot_dw0, first_dw, .release);

        if (completion_sig_va != 0 and self.pending_sig_slot != null and completion_sig_va == self.pending_sig_va) {
            self.pending_sig_pkt = pkt_idx;
            self.pending_sig_barrier = barrier;
        }
        self.staged_after_last_enqueue = false;
        return pkt_idx;
    }

    pub fn markPendingSignalAttached(self: *AqlQueue, pkt_idx: u64, barrier: bool) void {
        if (self.pending_sig_slot != null) {
            self.pending_sig_pkt = pkt_idx;
            self.pending_sig_barrier = barrier;
        }
    }

    fn ringDoorbellInternal(self: *AqlQueue, last_pkt_idx: u64, consume_raw_staged: bool) KfdError!void {
        if (!self.ready) return KfdError.QueueNotReady;
        if (self.hasStickyFault()) return KfdError.GpuException;
        self.submitted_seq += 1;
        const batch_len = self.next_pkt_idx -| self.last_doorbell_pkt_end;
        const tail_matches = (self.next_pkt_idx > 0 and last_pkt_idx + 1 == self.next_pkt_idx);
        const sig_covers_tail = if (self.pending_sig_slot != null and self.pending_sig_pkt != null)
            (self.pending_sig_pkt.? == last_pkt_idx and tail_matches and (self.pending_sig_barrier or batch_len == 1))
        else
            false;
        if (self.pending_sig_slot) |slot| {
            if (sig_covers_tail) {
                self.slot_end_seq[slot] = self.submitted_seq;
            } else {
                self.slot_end_seq[slot] = 0;
                self.untracked_submitted = true;
            }
            self.pending_sig_slot = null;
            self.pending_sig_va = 0;
            self.pending_sig_pkt = null;
            self.pending_sig_barrier = false;
        } else {
            self.untracked_submitted = true;
        }
        if (consume_raw_staged and !self.staged_after_last_enqueue) {
            self.staged_unsubmitted = false;
        }
        self.last_doorbell_pkt_end = self.next_pkt_idx;
        asm volatile ("sfence" ::: .{ .memory = true });
        self.doorbell_ptr.?.* = last_pkt_idx;
    }

    pub fn ringDoorbell(self: *AqlQueue, last_pkt_idx: u64) KfdError!void {
        return self.ringDoorbellInternal(last_pkt_idx, true);
    }

    pub fn ringDoorbellGraph(self: *AqlQueue, last_pkt_idx: u64) KfdError!void {
        return self.ringDoorbellInternal(last_pkt_idx, false);
    }

    pub fn prepareSignal(self: *AqlQueue, slot: usize, initial_val: i64) !u64 {
        if (!self.ready) return KfdError.QueueNotReady;
        if (self.hasStickyFault()) return KfdError.QueueFaulted;
        if (initial_val <= 0) return KfdError.InvalidSignalSlot;
        if (self.pending_sig_slot != null) return KfdError.InvalidSignalSlot;
        if (slot >= MAX_SIGNALS) return KfdError.InvalidSignalSlot;
        const bit: u64 = @as(u64, 1) << @intCast(slot);
        if ((self.active_signals & bit) != 0) return KfdError.InvalidSignalSlot;
        const sig = self.signalPtr(slot);
        sig.kind = abi.AMD_SIGNAL_KIND_USER;
        sig.event_mailbox_ptr = 0;
        sig.event_id = 0;
        sig.reserved1 = 0;
        sig.start_ts = 0;
        sig.end_ts = 0;
        sig.queue_ptr = 0;
        sig.reserved3 = .{ 0, 0 };
        @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(&sig.value))), initial_val, .release);
        const va = self.signalVa(slot);
        self.active_signals |= bit;
        self.slot_end_seq[slot] = 0;
        self.pending_sig_slot = slot;
        self.pending_sig_va = va;
        self.pending_sig_pkt = null;
        self.pending_sig_barrier = false;
        return va;
    }

    pub fn waitSignalZero(self: *AqlQueue, slot: usize, timeout_ns: u64) !void {
        if (self.hasStickyFault()) return KfdError.GpuException;
        if (slot >= MAX_SIGNALS) return KfdError.InvalidSignalSlot;
        const bit: u64 = @as(u64, 1) << @intCast(slot);
        if ((self.active_signals & bit) == 0) return KfdError.InvalidSignalSlot;
        const sig = self.signalPtr(slot);
        const val_ptr: *const i64 = @ptrCast(@volatileCast(&sig.value));
        const t0 = nowNs();
        var spins: u32 = 0;
        while (true) {
            if (self.hasStickyFault()) {
                std.debug.print("  [AQL GPU EXCEPTION] cwsr err_payload=0x{x}\n", .{
                    if (self.err_word) |ew| @atomicLoad(u64, @as(*const u64, @ptrCast(@volatileCast(ew))), .acquire) else 0,
                });
                return KfdError.GpuException;
            }
            if (@atomicLoad(i64, val_ptr, .acquire) == 0) {
                // Re-check sticky error word AFTER acquire zero so completion can never mask a fault!
                if (self.hasStickyFault()) {
                    return KfdError.GpuException;
                }
                self.active_signals &= ~bit;
                const covered = self.slot_end_seq[slot];
                self.slot_end_seq[slot] = 0;
                if (covered > self.retired_seq) self.retired_seq = covered;
                return;
            }
            spins +%= 1;
            if ((spins & 63) == 0) {
                const elapsed = nowNs() -| t0;
                if (elapsed >= timeout_ns) {
                    self.faulted = true;
                    const r = @atomicLoad(u64, @as(*const u64, @ptrCast(@volatileCast(self.read_ptr.?))), .acquire);
                    const w = @atomicLoad(u64, @as(*const u64, @ptrCast(@volatileCast(self.write_ptr.?))), .acquire);
                    const s = @atomicLoad(i64, val_ptr, .acquire);
                    const r_slot: usize = @intCast(r & (RING_PACKETS - 1));
                    const rpkt = &self.ringPackets()[r_slot];
                    const dw0_ptr: *const u32 = @ptrCast(@alignCast(rpkt));
                    const hr: u16 = @truncate(@atomicLoad(u32, dw0_ptr, .acquire));
                    std.debug.print("  [AQL timeout diag] read_ptr={d} (slot={d} hdr=0x{x} kobj=0x{x}) write_ptr={d} sig_val={d}\n", .{
                        r, r_slot, hr, rpkt.kernel_object, w, s,
                    });
                    return KfdError.GpuTimeout;
                }
                // Pure low-latency spin for first 50 ms so timed benchmarks never incur 50 us nanosleep jitter.
                if (elapsed >= 50_000_000) {
                    var ts = linux.timespec{ .sec = 0, .nsec = 50_000 };
                    _ = linux.nanosleep(&ts, null);
                    continue;
                }
            }
            std.atomic.spinLoopHint();
        }
    }
};

fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const KfdDevice = struct {
    kfd_fd: i32 = -1,
    render_fd: i32 = -1,
    kfd_major: u32 = 0,
    kfd_minor: u32 = 0,
    node: topo.AmdGpuNode = .{},
    lds_base: u64 = 0,
    scratch_base: u64 = 0,
    gpuvm_base: u64 = 0,
    gpuvm_limit: u64 = 0,
    mem_event_id: u32 = 0,
    has_mem_event: bool = false,
    hw_event_id: u32 = 0,
    has_hw_event: bool = false,
    queue: AqlQueue = .{},
    active_allocs: usize = 0,
    initialized: bool = false,

    pub fn init(gpu_selector: ?[]const u8) !KfdDevice {
        const disc = topo.discover();
        if (disc.gpu_count == 0) return KfdError.NoAmdGpuFound;

        var chosen: ?topo.AmdGpuNode = null;
        if (gpu_selector) |sel| {
            if (std.fmt.parseInt(usize, sel, 10)) |idx| {
                if (idx < disc.gpu_count) chosen = disc.gpus[idx];
            } else |_| {
                for (disc.gpuSlice()) |g| {
                    if (g.pci.matchesStr(sel)) {
                        chosen = g;
                        break;
                    }
                }
            }
        } else {
            chosen = disc.gpus[0];
        }
        const node = chosen orelse return KfdError.NoAmdGpuFound;

        const kfd_rc = linux.openat(linux.AT.FDCWD, "/dev/kfd", .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(kfd_rc) != .SUCCESS) return KfdError.KfdOpenFailed;
        const kfd_fd: i32 = @intCast(kfd_rc);
        errdefer _ = linux.close(kfd_fd);

        var ver = abi.KfdGetVersionArgs{};
        try abi.kfdIoctl(kfd_fd, abi.AMDKFD_IOC_GET_VERSION, &ver);
        if (ver.major_version != 1) return KfdError.UnsupportedKfdVersion;

        var rpath_buf: [64]u8 = undefined;
        const rpath = std.fmt.bufPrintZ(&rpath_buf, "/dev/dri/renderD{d}", .{node.drm_render_minor}) catch return KfdError.RenderNodeOpenFailed;
        const render_rc = linux.openat(linux.AT.FDCWD, rpath.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(render_rc) != .SUCCESS) return KfdError.RenderNodeOpenFailed;
        const render_fd: i32 = @intCast(render_rc);
        errdefer _ = linux.close(render_fd);

        var acq = abi.KfdAcquireVmArgs{
            .drm_fd = @intCast(render_fd),
            .gpu_id = node.gpu_id,
        };
        try abi.kfdIoctl(kfd_fd, abi.AMDKFD_IOC_ACQUIRE_VM, &acq);

        if (ver.major_version > 1 or ver.minor_version >= 14) {
            var rt = abi.KfdRuntimeEnableArgs{
                .r_debug = 0,
                .mode_mask = abi.KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK,
                .capabilities_mask = 0,
            };
            abi.kfdIoctl(kfd_fd, abi.AMDKFD_IOC_RUNTIME_ENABLE, &rt) catch {};
        }

        var mem_ev_id: u32 = 0;
        var has_mem_ev = false;
        {
            var cev = abi.KfdCreateEventArgs{
                .event_type = abi.KFD_IOC_EVENT_MEMORY,
                .auto_reset = 1,
                .node_id = node.gpu_id,
            };
            if (abi.kfdIoctl(kfd_fd, abi.AMDKFD_IOC_CREATE_EVENT, &cev)) |_| {
                mem_ev_id = cev.event_id;
                has_mem_ev = true;
            } else |_| {}
        }
        errdefer if (has_mem_ev) {
            var dev_ev = abi.KfdDestroyEventArgs{ .event_id = mem_ev_id };
            abi.kfdIoctl(kfd_fd, abi.AMDKFD_IOC_DESTROY_EVENT, &dev_ev) catch {};
        };

        var hw_ev_id: u32 = 0;
        var has_hw_ev = false;
        {
            var cev = abi.KfdCreateEventArgs{
                .event_type = abi.KFD_IOC_EVENT_HW_EXCEPTION,
                .auto_reset = 1,
                .node_id = node.gpu_id,
            };
            if (abi.kfdIoctl(kfd_fd, abi.AMDKFD_IOC_CREATE_EVENT, &cev)) |_| {
                hw_ev_id = cev.event_id;
                has_hw_ev = true;
            } else |_| {}
        }
        errdefer if (has_hw_ev) {
            var dev_ev = abi.KfdDestroyEventArgs{ .event_id = hw_ev_id };
            abi.kfdIoctl(kfd_fd, abi.AMDKFD_IOC_DESTROY_EVENT, &dev_ev) catch {};
        };

        var aps: [16]abi.KfdProcessDeviceApertures = undefined;
        var ap_args = abi.KfdGetProcessAperturesNewArgs{
            .kfd_process_device_apertures_ptr = 0,
            .num_of_nodes = 0,
        };
        try abi.kfdIoctl(kfd_fd, abi.AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args);
        if (ap_args.num_of_nodes == 0) return KfdError.ApertureNotFound;
        ap_args.num_of_nodes = @min(ap_args.num_of_nodes, 16);
        ap_args.kfd_process_device_apertures_ptr = @intFromPtr(&aps[0]);
        try abi.kfdIoctl(kfd_fd, abi.AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args);

        var lds_base: u64 = 0;
        var scratch_base: u64 = 0;
        var vm_base: u64 = 0;
        var vm_limit: u64 = 0;
        var found_ap = false;
        for (aps[0..@min(ap_args.num_of_nodes, 16)]) |ap| {
            if (ap.gpu_id == node.gpu_id) {
                lds_base = ap.lds_base;
                scratch_base = ap.scratch_base;
                vm_base = ap.gpuvm_base;
                vm_limit = ap.gpuvm_limit;
                found_ap = true;
                break;
            }
        }
        if (!found_ap or vm_limit <= vm_base) return KfdError.ApertureNotFound;

        return .{
            .kfd_fd = kfd_fd,
            .render_fd = render_fd,
            .kfd_major = ver.major_version,
            .kfd_minor = ver.minor_version,
            .node = node,
            .lds_base = lds_base,
            .scratch_base = scratch_base,
            .gpuvm_base = vm_base,
            .gpuvm_limit = vm_limit,
            .mem_event_id = mem_ev_id,
            .has_mem_event = has_mem_ev,
            .hw_event_id = hw_ev_id,
            .has_hw_event = has_hw_ev,
            .initialized = true,
        };
    }

    pub fn queryAvailableVram(self: *const KfdDevice) !u64 {
        var args = abi.KfdAvailableMemoryArgs{ .gpu_id = self.node.gpu_id };
        try abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_AVAILABLE_MEMORY, &args);
        return args.available;
    }

    pub fn allocMem(self: *KfdDevice, raw_size: u64, flags: u32, cpu_map: bool) !KfdMem {
        const size = std.mem.alignForward(u64, @max(raw_size, 4096), 4096);
        const is_aql = (flags & abi.KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM) != 0;
        // KFD maps AQL_QUEUE_MEM twice back-to-back in GPU VA!
        const reserve_size: u64 = if (is_aql) size * 2 else size;

        // Reserve a collision-free virtual address range in CPU/GPU address space
        const r_rc = linux.mmap(
            null,
            @intCast(reserve_size),
            .{ .READ = false, .WRITE = false },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        if (linux.errno(r_rc) != .SUCCESS) return KfdError.VaReserveFailed;
        const va: u64 = r_rc;
        errdefer _ = linux.munmap(@ptrFromInt(va), @intCast(reserve_size));
        if (va < self.gpuvm_base or reserve_size > self.gpuvm_limit -| va) return KfdError.VaOutOfAperture;

        var alloc = abi.KfdAllocMemoryOfGpuArgs{
            .va_addr = va,
            .size = reserve_size, // KFD halves `size` for physical BO when AQL_QUEUE_MEM is set
            .gpu_id = self.node.gpu_id,
            .flags = flags,
        };
        try abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc);
        errdefer {
            var fa = abi.KfdFreeMemoryOfGpuArgs{ .handle = alloc.handle };
            abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fa) catch {};
        }

        var host_ptr: ?[*]u8 = null;
        if (cpu_map) {
            const m_rc = linux.mmap(
                @ptrFromInt(va),
                @intCast(size),
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .SHARED, .FIXED = true },
                self.render_fd,
                @bitCast(alloc.mmap_offset),
            );
            if (linux.errno(m_rc) != .SUCCESS) return KfdError.CpuMapFailed;
            host_ptr = @ptrFromInt(m_rc);
        }

        var gpu_ids = [_]u32{self.node.gpu_id};
        var map_args = abi.KfdMapMemoryToGpuArgs{
            .handle = alloc.handle,
            .device_ids_array_ptr = @intFromPtr(&gpu_ids[0]),
            .n_devices = 1,
            .n_success = 0,
        };
        abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map_args) catch |err| {
            // Linux increments n_success before sync; unmap any confirmed GPU mapping before freeing!
            if (map_args.n_success > 0) {
                var uargs = abi.KfdUnmapMemoryFromGpuArgs{
                    .handle = alloc.handle,
                    .device_ids_array_ptr = @intFromPtr(&gpu_ids[0]),
                    .n_devices = 1,
                    .n_success = 0,
                };
                abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &uargs) catch {};
            }
            return err;
        };
        if (map_args.n_success != 1) {
            if (map_args.n_success > 0) {
                var uargs = abi.KfdUnmapMemoryFromGpuArgs{
                    .handle = alloc.handle,
                    .device_ids_array_ptr = @intFromPtr(&gpu_ids[0]),
                    .n_devices = 1,
                    .n_success = 0,
                };
                abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &uargs) catch {};
            }
            return KfdError.MapToGpuIncomplete;
        }

        self.active_allocs += 1;
        return .{
            .handle = alloc.handle,
            .gpu_va = va,
            .size = size,
            .va_reserve_size = reserve_size,
            .host_ptr = host_ptr,
            .cpu_mapped = cpu_map,
            .gpu_mapped = true,
            .is_vram = (flags & abi.KFD_IOC_ALLOC_MEM_FLAGS_VRAM) != 0,
            .allocated = true,
        };
    }

    pub fn allocVram(self: *KfdDevice, size: u64, executable: bool, cpu_map: bool) !KfdMem {
        var flags: u32 = abi.KFD_IOC_ALLOC_MEM_FLAGS_VRAM |
            abi.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            abi.KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        if (cpu_map or self.node.vram_public) flags |= abi.KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
        if (executable) flags |= abi.KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
        return self.allocMem(size, flags, cpu_map);
    }

    pub fn allocHostCoherent(self: *KfdDevice, size: u64) !KfdMem {
        const flags: u32 = abi.KFD_IOC_ALLOC_MEM_FLAGS_GTT |
            abi.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            abi.KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
            abi.KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
            abi.KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        return self.allocMem(size, flags, true);
    }

    /// GPU-cached GTT allocation (no COHERENT|UNCACHED) for immutable read-only weights & compiled kernarg blocks.
    /// Safe when written by CPU + sfence before GPU submission carrying HSA_FENCE_SCOPE_SYSTEM acquire.
    pub fn allocHostCached(self: *KfdDevice, size: u64) !KfdMem {
        const flags: u32 = abi.KFD_IOC_ALLOC_MEM_FLAGS_GTT |
            abi.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            abi.KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
        return self.allocMem(size, flags, true);
    }

    pub fn freeMemChecked(self: *KfdDevice, mem: *KfdMem) !void {
        if (!mem.allocated) return;
        // Refuse to unmap/free user buffers while the hardware queue has unretired work or is faulted!
        if ((self.queue.created or self.queue.ready) and !self.queue.isIdle()) return KfdError.QueueStillActive;
        return self.freeMemUncheckedInternal(mem);
    }

    fn freeMemUncheckedInternal(self: *KfdDevice, mem: *KfdMem) !void {
        if (!mem.allocated) return;
        if (mem.gpu_mapped) {
            var gpu_ids = [_]u32{self.node.gpu_id};
            var uargs = abi.KfdUnmapMemoryFromGpuArgs{
                .handle = mem.handle,
                .device_ids_array_ptr = @intFromPtr(&gpu_ids[0]),
                .n_devices = 1,
                .n_success = 0,
            };
            try abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &uargs);
            if (uargs.n_success != 1) return KfdError.UnmapFromGpuIncomplete;
            mem.gpu_mapped = false;
        }
        var fa = abi.KfdFreeMemoryOfGpuArgs{ .handle = mem.handle };
        try abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fa);
        if (mem.va_reserve_size > 0) {
            _ = linux.munmap(@ptrFromInt(mem.gpu_va), @intCast(mem.va_reserve_size));
        }
        mem.allocated = false;
        mem.cpu_mapped = false;
        mem.host_ptr = null;
        if (self.active_allocs > 0) self.active_allocs -= 1;
    }

    pub fn freeMem(self: *KfdDevice, mem: *KfdMem) void {
        self.freeMemChecked(mem) catch {};
    }

    pub fn initAqlQueue(self: *KfdDevice) !void {
        if (self.queue.ready) return;
        if (self.queue.created or self.queue.ring_mem.allocated or self.queue.rw_mem.allocated or
            self.queue.eop_mem.allocated or self.queue.cwsr_mem.allocated or
            self.queue.sig_mem.allocated or self.queue.kernarg_mem.allocated)
        {
            return KfdError.QueueStillActive;
        }
        if (self.node.num_xcc > 1) return KfdError.UnsupportedTopology;

        const q = &self.queue;
        q.* = .{};
        errdefer self.deinitAqlQueueChecked(q) catch {};

        // 1. AQL ring buffer (256 KiB = 4096 packets, KFD double-mapped in GPU VA)
        //    NOTE: GFX12 CPF fetches command ring packets with execute permission (PERMISSION_FAULTS=0x8 without EXECUTABLE)!
        q.ring_mem = try self.allocMem(
            AqlQueue.RING_BYTES,
            abi.KFD_IOC_ALLOC_MEM_FLAGS_GTT |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM,
            true,
        );
        // Initialize every 64-byte slot to HSA_PACKET_TYPE_INVALID (1)
        @memset(q.ring_mem.slice().?, 0);
        const pkts = q.ringPackets();
        for (0..AqlQueue.RING_PACKETS) |i| {
            pkts[i].header = abi.HSA_PACKET_TYPE_INVALID;
        }

        // 2. Full 256-byte `amd_queue_t` descriptor + 64-bit CWSR error payload word at +512 (host-coherent uncached GTT, EXECUTABLE for GFX12 CPF)
        q.rw_mem = try self.allocMem(
            4096,
            abi.KFD_IOC_ALLOC_MEM_FLAGS_GTT |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED,
            true,
        );
        @memset(q.rw_mem.slice().?, 0);
        const aq: *abi.AmdQueue = @ptrCast(@alignCast(q.rw_mem.host_ptr.?));
        const cu_count = self.node.cuCount();
        aq.* = .{
            .q_type = 0, // HSA_QUEUE_TYPE_MULTI
            .features = 1, // HSA_QUEUE_FEATURE_KERNEL_DISPATCH
            .base_address = q.ring_mem.gpu_va,
            .doorbell_signal = 0,
            .size = AqlQueue.RING_PACKETS,
            .id = 0,
            .write_dispatch_id = 0,
            .group_segment_aperture_base_hi = @truncate(self.lds_base >> 32),
            .private_segment_aperture_base_hi = @truncate(self.scratch_base >> 32),
            .max_cu_id = if (cu_count > 0) (cu_count - 1) else 0,
            .max_wave_id = self.node.max_waves_per_simd * @max(self.node.simd_per_cu, 1) - 1,
            .read_dispatch_id = 0,
            .read_dispatch_id_field_base_byte_offset = @offsetOf(abi.AmdQueue, "read_dispatch_id"),
            .queue_properties = abi.AMD_QUEUE_PROPERTIES_IS_PTR64,
        };
        q.write_ptr = @ptrCast(&aq.write_dispatch_id);
        q.read_ptr = @ptrCast(&aq.read_dispatch_id);
        q.err_word = @ptrCast(@alignCast(q.rw_mem.host_ptr.? + AqlQueue.ERR_WORD_OFFSET));
        q.err_word.?.* = 0;

        // 3. EOP buffer (4 KiB, MUST be EXECUTABLE on GFX12 for CPF and zero-initialized!)
        q.eop_mem = try self.allocVram(4096, true, true);
        @memset(q.eop_mem.slice().?, 0);

        // 4. Context Save/Restore (CWSR) + debug memory backing in CPU-visible GTT (matches libhsakmt!)
        //    Exact kernel sizing: cu_num = simd_count / simd_per_cu / num_xcc; debug = align64(cu_num * 32 * 32).
        const ctl_sz: u32 = if (self.node.ctl_stack_size > 0) self.node.ctl_stack_size else 16384;
        const cu_per_xcc: u64 = @max(@as(u64, cu_count) / @max(@as(u64, self.node.num_xcc), 1), 1);
        const debug_sz: u64 = std.mem.alignForward(u64, cu_per_xcc * 32 * 32, 64);
        const cwsr_total: u64 = if (self.node.cwsr_size > 0)
            std.mem.alignForward(u64, @as(u64, self.node.cwsr_size) + debug_sz, 4096)
        else
            0;
        if (cwsr_total > 0) {
            q.cwsr_mem = try self.allocMem(
                cwsr_total,
                abi.KFD_IOC_ALLOC_MEM_FLAGS_GTT |
                    abi.KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                    abi.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                    abi.KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
                    abi.KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                    abi.KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED,
                true,
            );
            @memset(q.cwsr_mem.slice().?, 0);
            const hdr: *abi.KfdContextSaveAreaHeader = @ptrCast(@alignCast(q.cwsr_mem.host_ptr.?));
            // Match libhsakmt: leave control_stack/wave_state fields 0 until a save; poll err_payload directly (err_event_id=0).
            hdr.* = .{
                .control_stack_offset = 0,
                .control_stack_size = 0,
                .wave_state_offset = 0,
                .wave_state_size = 0,
                .debug_offset = self.node.cwsr_size,
                .debug_size = @intCast(debug_sz),
                .err_payload_addr = q.rw_mem.gpu_va + AqlQueue.ERR_WORD_OFFSET,
                .err_event_id = 0,
                .reserved1 = 0,
            };
        }

        // 5. User completion signals (64 signals x 64 B = 4 KiB, EXECUTABLE for GFX12 CPF) + kernarg pool (256 KiB)
        q.sig_mem = try self.allocMem(
            4096,
            abi.KFD_IOC_ALLOC_MEM_FLAGS_GTT |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                abi.KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED,
            true,
        );
        @memset(q.sig_mem.slice().?, 0);
        q.kernarg_mem = try self.allocHostCoherent(256 * 1024);
        @memset(q.kernarg_mem.slice().?, 0);

        // 6. Create hardware AQL queue via KFD ioctl (mark q.created IMMEDIATELY for fail-closed ownership!)
        var cq = abi.KfdCreateQueueArgs{
            .ring_base_address = q.ring_mem.gpu_va,
            .write_pointer_address = q.rw_mem.gpu_va + @offsetOf(abi.AmdQueue, "write_dispatch_id"),
            .read_pointer_address = q.rw_mem.gpu_va + @offsetOf(abi.AmdQueue, "read_dispatch_id"),
            .ring_size = @intCast(AqlQueue.RING_BYTES),
            .gpu_id = self.node.gpu_id,
            .queue_type = abi.KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
            .queue_percentage = abi.KFD_MAX_QUEUE_PERCENTAGE,
            .queue_priority = abi.KFD_DEFAULT_QUEUE_PRIORITY,
            .eop_buffer_address = q.eop_mem.gpu_va,
            .eop_buffer_size = q.eop_mem.size,
            .ctx_save_restore_address = if (q.cwsr_mem.allocated) q.cwsr_mem.gpu_va else 0,
            .ctx_save_restore_size = self.node.cwsr_size,
            .ctl_stack_size = ctl_sz,
        };
        try abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_CREATE_QUEUE, &cq);
        q.queue_id = cq.queue_id;
        q.created = true;

        // 7. Map 64-bit usermode hardware doorbell (SOC15 / GFX12: 8192-byte doorbell page)
        const db_mask: u64 = AqlQueue.DOORBELL_MMAP_BYTES - 1;
        const db_mmap_off = cq.doorbell_offset & ~db_mask;
        const db_in_page: usize = @intCast(cq.doorbell_offset & db_mask);
        const db_rc = linux.mmap(
            null,
            AqlQueue.DOORBELL_MMAP_BYTES,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .SHARED },
            self.kfd_fd,
            @bitCast(db_mmap_off),
        );
        if (linux.errno(db_rc) != .SUCCESS) return KfdError.DoorbellMapFailed;
        const db_base: [*]u8 = @ptrFromInt(db_rc);
        q.doorbell_map = db_base;
        q.doorbell_ptr = @ptrCast(@alignCast(db_base + db_in_page));
        aq.id = cq.queue_id;
        aq.doorbell_signal = 0;
        asm volatile ("sfence" ::: .{ .memory = true });
        q.ready = true;
    }

    pub fn loadHsaco(self: *KfdDevice, elf_bytes: []const u8) !LoadedHsaco {
        if (self.node.isa != .amd_gfx1200) return KfdError.UnsupportedAmdIsa;
        const img = try hsaco.inspectImage(elf_bytes);
        var code_mem = try self.allocVram(img.load_span, true, true);
        errdefer self.freeMem(&code_mem);
        try hsaco.loadSegments(elf_bytes, img, code_mem.slice().?, code_mem.gpu_va);
        asm volatile ("sfence" ::: .{ .memory = true });
        return .{
            .code_mem = code_mem,
            .img = img,
            .loaded = true,
        };
    }

    pub fn getKernel(self: *const KfdDevice, mod: *const LoadedHsaco, elf_bytes: []const u8, name: []const u8) !AmdKernel {
        _ = self;
        const kinfo = try hsaco.findKernel(elf_bytes, mod.img, mod.code_mem.slice().?, name);
        return .{
            .kernel_object = mod.kernelVa(kinfo),
            .group_segment_size = kinfo.desc.group_segment_fixed_size,
            .private_segment_size = kinfo.desc.private_segment_fixed_size,
            .kernarg_size = kinfo.desc.kernarg_size,
        };
    }

    pub fn unloadHsacoChecked(self: *KfdDevice, mod: *LoadedHsaco) !void {
        if (!mod.loaded) return;
        try self.freeMemChecked(&mod.code_mem);
        mod.loaded = false;
    }

    pub fn unloadHsaco(self: *KfdDevice, mod: *LoadedHsaco) void {
        self.unloadHsacoChecked(mod) catch {};
    }

    pub fn destroyQueueChecked(self: *KfdDevice) !void {
        try self.deinitAqlQueueChecked(&self.queue);
    }

    fn deinitAqlQueueChecked(self: *KfdDevice, q: *AqlQueue) !void {
        // Disable submissions FIRST so a failed DESTROY can never leave ready=true!
        q.ready = false;
        if (q.created) {
            var dq = abi.KfdDestroyQueueArgs{ .queue_id = q.queue_id };
            // Fail closed: if the kernel cannot destroy/evict the queue, retain ALL queue BOs & VAs!
            try abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_DESTROY_QUEUE, &dq);
            q.created = false;
            q.faulted = false;
            q.active_signals = 0;
            q.pending_sig_slot = null;
            q.pending_sig_va = 0;
            q.pending_sig_pkt = null;
            q.pending_sig_barrier = false;
            q.untracked_submitted = false;
            q.staged_unsubmitted = false;
            q.staged_after_last_enqueue = false;
            q.last_doorbell_pkt_end = q.next_pkt_idx;
            q.retired_seq = q.submitted_seq;
        }
        if (q.doorbell_map) |p| {
            _ = linux.munmap(p, AqlQueue.DOORBELL_MMAP_BYTES);
            q.doorbell_map = null;
            q.doorbell_ptr = null;
        }
        q.write_ptr = null;
        q.read_ptr = null;
        q.err_word = null;
        var had_err = false;
        self.freeMemUncheckedInternal(&q.kernarg_mem) catch {
            had_err = true;
        };
        self.freeMemUncheckedInternal(&q.sig_mem) catch {
            had_err = true;
        };
        self.freeMemUncheckedInternal(&q.cwsr_mem) catch {
            had_err = true;
        };
        self.freeMemUncheckedInternal(&q.eop_mem) catch {
            had_err = true;
        };
        self.freeMemUncheckedInternal(&q.rw_mem) catch {
            had_err = true;
        };
        self.freeMemUncheckedInternal(&q.ring_mem) catch {
            had_err = true;
        };
        if (had_err) return KfdError.DeviceTeardownFailed;
    }

    fn deinitAqlQueue(self: *KfdDevice, q: *AqlQueue) void {
        self.deinitAqlQueueChecked(q) catch {};
    }

    pub fn deinitChecked(self: *KfdDevice) !void {
        if (!self.initialized) return;
        // Fail closed: if the AQL queue cannot be destroyed, retain device fds & handles for retry!
        self.deinitAqlQueueChecked(&self.queue) catch return KfdError.DeviceTeardownFailed;
        // Retain kfd_fd/render_fd while user allocations remain live so retained handles can still be freed!
        if (self.active_allocs != 0) {
            std.debug.print("KfdDevice teardown warning: {d} active allocations leaked (retaining fds)\n", .{self.active_allocs});
            return KfdError.DeviceTeardownFailed;
        }
        var had_err = false;
        if (self.has_hw_event) {
            var dev_ev = abi.KfdDestroyEventArgs{ .event_id = self.hw_event_id };
            abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_DESTROY_EVENT, &dev_ev) catch {
                had_err = true;
            };
            self.has_hw_event = false;
        }
        if (self.has_mem_event) {
            var dev_ev = abi.KfdDestroyEventArgs{ .event_id = self.mem_event_id };
            abi.kfdIoctl(self.kfd_fd, abi.AMDKFD_IOC_DESTROY_EVENT, &dev_ev) catch {
                had_err = true;
            };
            self.has_mem_event = false;
        }
        if (self.render_fd >= 0) {
            _ = linux.close(self.render_fd);
            self.render_fd = -1;
        }
        if (self.kfd_fd >= 0) {
            _ = linux.close(self.kfd_fd);
            self.kfd_fd = -1;
        }
        self.initialized = false;
        if (had_err) return KfdError.DeviceTeardownFailed;
    }

    pub fn deinit(self: *KfdDevice) void {
        self.deinitChecked() catch {};
    }
};

test "AqlQueue refuses kernarg reuse and buffer free while completion signal is still live even if read_ptr advanced" {
    var ring_buf: [AqlQueue.RING_BYTES]u8 align(64) = .{0} ** AqlQueue.RING_BYTES;
    var ka_buf: [128]u8 align(64) = .{0} ** 128;
    var sig_buf: [64]abi.AmdHsaSignal align(64) = @splat(abi.AmdHsaSignal{});
    var rptr: u64 = 0;
    var wptr: u64 = 0;
    var db: u64 = 0;
    var err_w: u64 = 0;

    var dev = KfdDevice{
        .queue = .{
            .ring_mem = .{ .host_ptr = &ring_buf, .size = ring_buf.len },
            .kernarg_mem = .{ .host_ptr = &ka_buf, .gpu_va = 0x10000, .size = ka_buf.len },
            .sig_mem = .{ .host_ptr = @ptrCast(&sig_buf), .gpu_va = 0x20000, .size = @sizeOf(@TypeOf(sig_buf)) },
            .doorbell_ptr = &db,
            .write_ptr = &wptr,
            .read_ptr = &rptr,
            .err_word = &err_w,
            .created = true,
            .ready = true,
        },
    };
    const k = AmdKernel{ .kernel_object = 0x30000, .group_segment_size = 0, .private_segment_size = 0, .kernarg_size = 64 };
    const args: [64]u8 = .{0x5a} ** 64;

    // Fill 128-byte kernarg pool with 2x64B args, prepare signal, submit!
    _ = try dev.queue.stageKernargsFor(k, &args);
    _ = try dev.queue.stageKernargsFor(k, &args);
    const sig_va = try dev.queue.prepareSignal(0, 1);
    const pkt = try dev.queue.enqueueKernel(k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0x10000, true, 1, 2, sig_va);
    try dev.queue.ringDoorbell(pkt);

    // Simulate CP fetching packet (read_ptr == next_pkt_idx) BEFORE wave finishes (sig.value still == 1)!
    rptr = dev.queue.next_pkt_idx;
    try std.testing.expect(!dev.queue.isIdle());
    try std.testing.expectError(KfdError.KernargPoolExhausted, dev.queue.stageKernargsFor(k, &args));

    var fake_bo = KfdMem{ .allocated = true };
    try std.testing.expectError(KfdError.QueueStillActive, dev.freeMemChecked(&fake_bo));

    // Now simulate GPU completion (signal reaches 0): waitSignalZero retires the batch!
    sig_buf[0].value = 0;
    try dev.queue.waitSignalZero(0, 1_000_000);
    try std.testing.expect(dev.queue.isIdle());
    _ = try dev.queue.stageKernargsFor(k, &args);

    // Grid overflow must be rejected!
    try std.testing.expectError(KfdError.GridOverflow, dev.queue.enqueueKernel(k, .{ 0x1000_0000, 1, 1 }, .{ 64, 1, 1 }, 0x10000, true, 1, 2, 0));

    // Non-zero CWSR error word must surface immediately as GpuException EVEN IF sig.value == 0!
    try std.testing.expectError(KfdError.InvalidSignalSlot, dev.queue.prepareSignal(1, 0));
    _ = try dev.queue.prepareSignal(1, 1);
    sig_buf[1].value = 0;
    err_w = 0xdead_beef;
    try std.testing.expectError(KfdError.GpuException, dev.queue.waitSignalZero(1, 1_000_000));
    try std.testing.expect(dev.queue.faulted);
    try std.testing.expect(!dev.queue.isIdle());
}

test "AqlQueue blocks kernarg rewind after staging and untracked doorbell prevents premature idle" {
    var ring_buf: [AqlQueue.RING_BYTES]u8 align(64) = .{0} ** AqlQueue.RING_BYTES;
    var ka_buf: [128]u8 align(64) = .{0} ** 128;
    var sig_buf: [64]abi.AmdHsaSignal align(64) = @splat(abi.AmdHsaSignal{});
    var rptr: u64 = 0;
    var wptr: u64 = 0;
    var db: u64 = 0;
    var err_w: u64 = 0;

    var q = AqlQueue{
        .ring_mem = .{ .host_ptr = &ring_buf, .size = ring_buf.len },
        .kernarg_mem = .{ .host_ptr = &ka_buf, .gpu_va = 0x10000, .size = ka_buf.len },
        .sig_mem = .{ .host_ptr = @ptrCast(&sig_buf), .gpu_va = 0x20000, .size = @sizeOf(@TypeOf(sig_buf)) },
        .doorbell_ptr = &db,
        .write_ptr = &wptr,
        .read_ptr = &rptr,
        .err_word = &err_w,
        .created = true,
        .ready = true,
    };
    const k = AmdKernel{ .kernel_object = 0x30000, .group_segment_size = 0, .private_segment_size = 0, .kernarg_size = 64 };
    const args: [64]u8 = .{0xaa} ** 64;

    // Stage 64B -> second reserveBatch(128B) must NOT rewind cursor and overwrite staged args!
    _ = try q.stageKernargsFor(k, &args);
    try std.testing.expectError(KfdError.KernargPoolExhausted, q.reserveBatch(1, 128, 0));

    // Submit tracked batch A (slot 0), then stage raw B BEFORE waiting for A:
    // waiting for A must NOT clear B's staged state!
    const sig_a = try q.prepareSignal(0, 1);
    const p0 = try q.enqueueKernel(k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0x10000, true, 1, 2, sig_a);
    try q.ringDoorbell(p0);
    _ = try q.stageKernargsFor(k, &args);
    sig_buf[0].value = 0;
    try q.waitSignalZero(0, 1_000_000);
    try std.testing.expect(!q.isIdle());
    try std.testing.expectError(KfdError.KernargPoolExhausted, q.stageKernargsFor(k, &args));

    // Signalling packet 1 of 2 must NOT retire unsignalled tail packet 2!
    const sig_b = try q.prepareSignal(1, 1);
    _ = try q.enqueueKernel(k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0x10000, true, 1, 2, sig_b);
    // Reusing the SAME pending signal on a second packet MUST be rejected before publishing!
    try std.testing.expectError(KfdError.InvalidSignalSlot, q.enqueueKernel(k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0x10000, true, 1, 2, sig_b));
    const p2 = try q.enqueueKernel(k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0x10000, true, 1, 2, 0);
    try q.ringDoorbell(p2);
    sig_buf[1].value = 0;
    try q.waitSignalZero(1, 1_000_000);
    try std.testing.expect(!q.isIdle());

    // Enqueue A, stage B BEFORE ringing A: ringing A must NOT clear B's staged state!
    var q2 = AqlQueue{
        .ring_mem = .{ .host_ptr = &ring_buf, .size = ring_buf.len },
        .kernarg_mem = .{ .host_ptr = &ka_buf, .gpu_va = 0x10000, .size = ka_buf.len },
        .sig_mem = .{ .host_ptr = @ptrCast(&sig_buf), .gpu_va = 0x20000, .size = @sizeOf(@TypeOf(sig_buf)) },
        .doorbell_ptr = &db,
        .write_ptr = &wptr,
        .read_ptr = &rptr,
        .err_word = &err_w,
        .created = true,
        .ready = true,
    };
    _ = try q2.stageKernargsFor(k, &args);
    const sig_c = try q2.prepareSignal(2, 1);
    const pa = try q2.enqueueKernel(k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0x10000, true, 1, 2, sig_c);
    _ = try q2.stageKernargsFor(k, &args);
    try q2.ringDoorbell(pa);
    sig_buf[2].value = 0;
    try q2.waitSignalZero(2, 1_000_000);
    try std.testing.expect(!q2.isIdle());
    try std.testing.expectError(KfdError.KernargPoolExhausted, q2.stageKernargsFor(k, &args));
}
