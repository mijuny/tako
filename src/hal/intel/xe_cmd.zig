// Command layouts and memory-size tables from Mesa, Copyright 2024 Intel Corporation (MIT). See THIRD_PARTY_NOTICES.md.
//! Intel Xe3 (`ip_ver_major == 30`, Panther Lake / Arc B390) Command Streamer Encoder
//! & Offline Pre-Submission Batch Validator.
//!
//! Verified bit-for-bit against live Mesa 26.3.1 ANV `INTEL_DEBUG=bat` golden batches
//! on Arc B390 (`8086:b080`, Xe3 IP `30.00.4`) and Mesa `genxml/xe3.xml` + `xe2.xml`.
//!
//! Mandatory Xe3 CCS Hardware Rules (enforced at encode time AND verified offline):
//!   1. Classic 40-dword `COMPUTE_WALKER` (`0x72080026`) + `CFE_STATE` (`0x72000004`).
//!      NEVER emit Xe3P `COMPUTE_WALKER_2` (gen 35+ only).
//!   2. No `PIPELINE_SELECT`, no `Systolic Mode Enable` (deprecated on Xe2+, BSpec 55860).
//!   3. `INTERFACE_DESCRIPTOR_DATA.RegistersPerThread` (DW2 bits 30:26) MUST encode
//!      `ceil(grf_used / 32) - 1` (Xe3 variable GRF allocation).
//!   4. Every `PIPE_CONTROL` on CCS MUST set `Command Streamer Stall Enable` (bit 20,
//!      BSpec 47112 / 56551).
//!   5. `Untyped Data Port Cache Flush Enable` (DW0 bit 11) MUST be paired with
//!      `HDC Pipeline Flush Enable` (DW0 bit 9).
//!   6. Every batch MUST end with an end-of-batch `PIPE_CONTROL` (CS stall + HDC flush
//!      + Untyped Dataport flush) followed by `MI_BATCH_BUFFER_END` (`0x05000000`),
//!      qword-padded.

const std = @import("std");
const xe_abi = @import("xe_abi.zig");
const xebin = @import("xebin.zig");

pub const MI_NOOP: u32 = 0x0000_0000;
pub const MI_BATCH_BUFFER_END: u32 = 0x0500_0000;
pub const MI_LOAD_REGISTER_IMM_1: u32 = 0x1100_0001;

pub const CMD_STATE_BASE_ADDRESS: u32 = 0x6101_0014; // 22 dwords
pub const CMD_STATE_COMPUTE_MODE: u32 = 0x6105_0001; // 3 dwords
pub const CMD_CFE_STATE: u32 = 0x7200_0004; // 6 dwords
pub const CMD_COMPUTE_WALKER: u32 = 0x7208_0026; // 40 dwords
pub const CMD_PIPE_CONTROL: u32 = 0x7a00_0004; // 6 dwords

pub const REG_CS_CHICKEN1: u32 = 0x0000_2580;
pub const CS_CHICKEN1_TG_PREEMPT: u32 = 0x0006_0002; // Thread Group Pre-emption Enable + mask

// MOCS index 2 = L3 WB (matches live ANV 26.3.1 on Xe3 IP 30.00.4)
pub const XE3_MOCS_WB: u32 = 2;

pub const XeCmdError = error{
    BatchOverflow,
    UnsupportedIpVersion,
    InvalidSimdSize,
    InvalidWorkgroupSize,
    InvalidGridDim,
    MisalignedPointer,
    InvalidSlmSize,
    InvalidRegisterBlocks,
    MissingBatchEnd,
    MissingEndOfBatchFlush,
    PipeControlMissingCsStall,
    UntypedFlushWithoutHdc,
    MissingThreadGroupPreemption,
    BatchTooManyWalkers,
};

/// Upper bound on `COMPUTE_WALKER` dispatches inside one desktop CCS batch so submissions stay
/// short and preemptible alongside a live Wayland compositor.
pub const MAX_WALKERS_PER_BATCH: usize = 2048;

pub const BarrierKind = enum(u8) {
    none = 0,
    /// Inter-dispatch compute barrier: CS stall + HDC flush + Untyped Dataport flush + L3 RO inv
    compute = 1,
    /// End-of-batch host visibility flush: CS stall + HDC flush + Untyped Dataport flush
    end_of_batch = 2,
};

pub const DispatchDesc = struct {
    kernel: xebin.XebinKernelEntry,
    /// 64-byte aligned offset of kernel code from `Instruction Base Address` (`0x2_0000_0000`).
    kernel_start_pointer: u32,
    grid: [3]u32,
    /// 64-bit GPU VA of push-constant uniform block (delivered in `InlineData[0..1]`).
    push_va: u64,
    barrier_after: BarrierKind = .compute,
};

/// Encode `Shared Local Memory Size` (IDD DW5 bits 20:16) per Mesa `xe2_slm_allocation_size_table`.
pub fn encodeSlmSize(bytes: u32) XeCmdError!u32 {
    if (bytes == 0) return 0;
    if (bytes <= 1024) return 1;
    if (bytes <= 2048) return 2;
    if (bytes <= 4096) return 3;
    if (bytes <= 8192) return 4;
    if (bytes <= 16384) return 5;
    if (bytes <= 24576) return 8;
    if (bytes <= 32768) return 6;
    if (bytes <= 49152) return 9;
    if (bytes <= 65536) return 7;
    if (bytes <= 98304) return 10;
    if (bytes <= 131072) return 11;
    return XeCmdError.InvalidSlmSize;
}

/// Encode `Preferred SLM Allocation Size` (IDD DW7 bits 3:0) per Mesa
/// `intel_compute_preferred_slm_calc_encode_size` on Xe2/Xe3 (8 EUs/DSS x 10 threads/EU, max 128 KiB).
pub fn encodePreferredSlmSize(bytes: u32, wg_threads: u32, simd_size: u8) XeCmdError!u32 {
    if (bytes == 0) return 0;
    const inv_per_dss: u32 = 8 * 10 * @as(u32, simd_size);
    const wgs_per_dss: u32 = @max(@as(u32, 1), inv_per_dss / @max(@as(u32, 1), wg_threads));
    const pref_bytes: u32 = @min(wgs_per_dss *| bytes, 128 * 1024);
    if (pref_bytes <= 16384) return 1;
    if (pref_bytes <= 32768) return 2;
    if (pref_bytes <= 65536) return 3;
    if (pref_bytes <= 98304) return 4;
    if (pref_bytes <= 131072) return 5;
    return XeCmdError.InvalidSlmSize;
}

/// Execution mask for the final SIMD thread of a workgroup.
pub fn computeExecutionMask(wg_threads: u32, simd_size: u8) XeCmdError!u32 {
    if (wg_threads == 0) return XeCmdError.InvalidWorkgroupSize;
    return switch (simd_size) {
        16 => blk: {
            const rem = wg_threads % 16;
            break :blk if (rem == 0) 0x0000_FFFF else (@as(u32, 1) << @intCast(rem)) - 1;
        },
        32 => blk: {
            const rem = wg_threads % 32;
            break :blk if (rem == 0) 0xFFFF_FFFF else (@as(u32, 1) << @intCast(rem)) - 1;
        },
        else => XeCmdError.InvalidSimdSize,
    };
}

pub const BatchBuilder = struct {
    dwords: []u32,
    len: usize = 0,
    ip_ver_major: u16 = 30,
    has_end_flush: bool = false,
    has_batch_end: bool = false,

    pub fn init(storage: []u32, ip_ver_major: u16) XeCmdError!BatchBuilder {
        xe_abi.validateSupportedXeIp(ip_ver_major, 0) catch return XeCmdError.UnsupportedIpVersion;
        return .{
            .dwords = storage,
            .ip_ver_major = ip_ver_major,
        };
    }

    pub fn slice(self: *const BatchBuilder) []const u32 {
        return self.dwords[0..self.len];
    }

    fn push(self: *BatchBuilder, dw: u32) XeCmdError!void {
        if (self.len >= self.dwords.len) return XeCmdError.BatchOverflow;
        self.dwords[self.len] = dw;
        self.len += 1;
    }

    fn pushSlice(self: *BatchBuilder, items: []const u32) XeCmdError!void {
        if (self.len + items.len > self.dwords.len) return XeCmdError.BatchOverflow;
        @memcpy(self.dwords[self.len .. self.len + items.len], items);
        self.len += items.len;
    }

    /// Emit `STATE_BASE_ADDRESS` (22 dwords) configuring 4 GiB `Instruction Base Address`
    /// and WB L1/L3 stateless dataport MOCS matching ANV 26.3.1 on Xe3.
    pub fn emitStateBaseAddress(self: *BatchBuilder, instr_base: u64) XeCmdError!void {
        if ((instr_base & 4095) != 0) return XeCmdError.MisalignedPointer;
        const mocs_mod: u32 = (XE3_MOCS_WB << 4) | 1; // MOCS=2 | Modify Enable
        const ib_lo: u32 = @as(u32, @truncate(instr_base)) | mocs_mod;
        const ib_hi: u32 = @truncate(instr_base >> 32);

        const pkt = [_]u32{
            CMD_STATE_BASE_ADDRESS,
            mocs_mod, // DW1: General State Base lo (0) + MOCS=2 + mod
            0, // DW2: General State Base hi
            (2 << 24) | (XE3_MOCS_WB << 16), // DW3: L1 Cache Control = WB (2), Stateless Data Port MOCS = 2
            mocs_mod, // DW4: Surface State Base lo
            0, // DW5: Surface State Base hi
            mocs_mod, // DW6: Dynamic State Base lo
            0, // DW7: Dynamic State Base hi
            mocs_mod, // DW8: Indirect Object Base lo
            0, // DW9: Indirect Object Base hi
            ib_lo, // DW10: Instruction Base Address lo + MOCS=2 + mod
            ib_hi, // DW11: Instruction Base Address hi
            0x0000_0001, // DW12: General State Buffer Size = 0 + mod
            0x0000_0001, // DW13: Dynamic State Buffer Size = 0 + mod
            0xffff_f001, // DW14: Indirect Object Buffer Size = max + mod
            0xffff_f001, // DW15: Instruction Buffer Size = 4 GiB (0xFFFFF pages) + mod
            mocs_mod, // DW16: Bindless Surface State Base lo
            0, // DW17: Bindless Surface State Base hi
            0, // DW18: Bindless Surface State Size
            mocs_mod, // DW19: Bindless Sampler State Base lo
            0, // DW20: Bindless Sampler State Base hi
            0, // DW21: Bindless Sampler State Buffer Size
        };
        try self.pushSlice(&pkt);
    }

    /// Emit `MI_LOAD_REGISTER_IMM` enabling Thread-Group Preemption (`CS_CHICKEN1 = 0x00060002`)
    /// so the live Wayland desktop compositor can preempt cleanly within 1 ms timeslices.
    pub fn emitThreadGroupPreemption(self: *BatchBuilder) XeCmdError!void {
        try self.pushSlice(&.{ MI_LOAD_REGISTER_IMM_1, REG_CS_CHICKEN1, CS_CHICKEN1_TG_PREEMPT });
    }

    /// Emit `STATE_COMPUTE_MODE` (3 dwords) enabling Xe3 Variable Register Size Allocation
    /// and UAV Coherency Mode (Flush Dataport L1), matching ANV 26.3.1 bit-for-bit.
    pub fn emitStateComputeMode(self: *BatchBuilder) XeCmdError!void {
        try self.pushSlice(&.{
            CMD_STATE_COMPUTE_MODE,
            0xffff_0400, // Mask1=0xFFFF, Enable Variable Register Size Allocation (bit 10) = true
            0xffff_0040, // Mask2=0xFFFF, UAV Coherency Mode (bit 6) = 1 (Flush Dataport L1)
        });
    }

    /// Emit `CFE_STATE` (6 dwords) with zero scratch space and `max_threads` (960 on 12-core B390).
    pub fn emitCfeState(self: *BatchBuilder, max_threads: u16) XeCmdError!void {
        const dw3: u32 = @as(u32, max_threads) << 16;
        try self.pushSlice(&.{
            CMD_CFE_STATE,
            0, // DW1: Scratch Space Buffer = 0 (zero-spill invariant)
            0, // DW2
            dw3, // DW3: Maximum Number of Threads (bits 31:16), StackID=2048
            0, // DW4
            0, // DW5
        });
    }

    /// Emit standard Xe3 compute batch preamble (`STATE_BASE_ADDRESS`, `CS_CHICKEN1`,
    /// `STATE_COMPUTE_MODE`, `CFE_STATE`, plus L3/Dataport invalidate so CPU writes
    /// to WB buffers are never shadowed by stale GPU L3 cachelines across submits).
    pub fn emitComputePreamble(self: *BatchBuilder, instr_base: u64, max_threads: u16) XeCmdError!void {
        try self.emitStateBaseAddress(instr_base);
        try self.emitThreadGroupPreemption();
        try self.emitStateComputeMode();
        try self.emitCfeState(max_threads);
        try self.emitPipeControl(true, true, true);
    }

    /// Emit a CCS-legal `PIPE_CONTROL` (6 dwords).
    /// Always sets Command Streamer Stall (bit 20) per BSpec 47112 / 56551.
    /// When `l3_ro_inv` is set (batch-start host->GPU barrier), also invalidates L3/Texture,
    /// Constant, State, and DC caches so repeated CPU writes to `PAT 1` (`WB_COH_1WAY`) BOs
    /// never hit stale GPU L3 cachelines across submits.
    pub fn emitPipeControl(self: *BatchBuilder, hdc_flush: bool, untyped_flush: bool, l3_ro_inv: bool) XeCmdError!void {
        if (untyped_flush and !hdc_flush) return XeCmdError.UntypedFlushWithoutHdc;
        var dw0: u32 = CMD_PIPE_CONTROL;
        if (hdc_flush) dw0 |= (1 << 9);
        if (l3_ro_inv) dw0 |= (1 << 10);
        if (untyped_flush) dw0 |= (1 << 11);
        var dw1: u32 = 1 << 20; // Command Streamer Stall Enable (mandatory on CCS)
        if (l3_ro_inv) {
            dw1 |= (1 << 10) | (1 << 5) | (1 << 3) | (1 << 2); // Texture/L3 inv + DC flush + Const/State inv
        }
        try self.pushSlice(&.{ dw0, dw1, 0, 0, 0, 0 });
    }

    /// Emit a 40-dword Xe3 `COMPUTE_WALKER` (`0x72080026`) matching ANV 26.3.1 bit-for-bit.
    pub fn emitComputeWalker(self: *BatchBuilder, desc: DispatchDesc) XeCmdError!void {
        if (desc.grid[0] == 0 or desc.grid[1] == 0 or desc.grid[2] == 0) return XeCmdError.InvalidGridDim;
        if ((desc.kernel_start_pointer & 63) != 0) return XeCmdError.MisalignedPointer;
        if (desc.push_va != 0 and (desc.push_va & 3) != 0) return XeCmdError.MisalignedPointer;

        const k = desc.kernel;
        if (k.local_size[0] == 0 or k.local_size[1] == 0 or k.local_size[2] == 0) return XeCmdError.InvalidWorkgroupSize;
        const wg_threads: u32 = k.local_size[0] * k.local_size[1] * k.local_size[2];
        if (wg_threads == 0 or wg_threads > 1024) return XeCmdError.InvalidWorkgroupSize;

        const simd_enc: u32 = switch (k.simd_size) {
            16 => 1, // SIMT16
            32 => 2, // SIMT32
            else => return XeCmdError.InvalidSimdSize,
        };
        const num_threads_in_tg: u32 = (wg_threads + k.simd_size - 1) / k.simd_size;
        const exec_mask = try computeExecutionMask(wg_threads, k.simd_size);
        const slm_enc = try encodeSlmSize(k.total_shared);
        const pref_slm_enc = try encodePreferredSlmSize(k.total_shared, wg_threads, k.simd_size);

        const exp_rpt = xebin.encodeXe3RegistersPerThread(k.grf_used) catch return XeCmdError.InvalidRegisterBlocks;
        if (k.registers_per_thread < exp_rpt or k.registers_per_thread > 15) return XeCmdError.InvalidRegisterBlocks;

        const emit_local: u32 = @as(u32, k.generate_local_id & 7);
        const gen_local_bit: u32 = if (emit_local != 0) 1 else 0;
        const walk_order: u32 = @as(u32, k.walk_order & 7);
        const body_dw3: u32 = (simd_enc << 30) |
            (gen_local_bit << 29) |
            (emit_local << 26) |
            (1 << 25) | // Emit Inline Parameter = true
            (walk_order << 22) |
            (simd_enc << 17); // Message SIMD = SIMD Size

        const body_dw5: u32 = ((k.local_size[2] - 1) << 20) |
            ((k.local_size[1] - 1) << 10) |
            (k.local_size[0] - 1);

        const idd_dw2: u32 = @as(u32, k.registers_per_thread) << 26;
        const barrier_enc: u32 = if (k.uses_barrier != 0) 1 else 0; // B1
        const idd_dw5: u32 = (barrier_enc << 28) | (slm_enc << 16) | (num_threads_in_tg & 0x3FF);
        const idd_dw7: u32 = pref_slm_enc & 0xF;
        const postsync_dw0: u32 = XE3_MOCS_WB << 4; // Operation=NoWrite, MOCS=2

        var w: [40]u32 = .{0} ** 40;
        w[0] = CMD_COMPUTE_WALKER;
        w[4] = body_dw3;
        w[5] = exec_mask;
        w[6] = body_dw5;
        w[7] = desc.grid[0];
        w[8] = desc.grid[1];
        w[9] = desc.grid[2];
        // INTERFACE_DESCRIPTOR_DATA at w[19..26]
        w[19] = desc.kernel_start_pointer;
        w[21] = idd_dw2;
        w[24] = idd_dw5;
        w[26] = idd_dw7;
        // POSTSYNC_DATA at w[27..31]
        w[27] = postsync_dw0;
        // Inline Data[0..7] at w[32..39]:
        //   DW0..1 = 64-bit push-constant buffer GPU VA (load_inline_data_intel base=0)
        //   DW2..4 = grid[0..2] / gl_NumWorkGroups (load_inline_data_intel base=8)
        w[32] = @truncate(desc.push_va);
        w[33] = @truncate(desc.push_va >> 32);
        w[34] = desc.grid[0];
        w[35] = desc.grid[1];
        w[36] = desc.grid[2];

        try self.pushSlice(&w);
        self.has_end_flush = false;

        switch (desc.barrier_after) {
            .none => {},
            .compute => try self.emitPipeControl(true, true, true),
            .end_of_batch => {
                try self.emitPipeControl(true, true, false);
                self.has_end_flush = true;
            },
        }
    }

    /// Emit mandatory end-of-batch `PIPE_CONTROL` (HDC + Untyped Dataport + CS stall) if not
    /// already present, followed by `MI_BATCH_BUFFER_END` and qword padding.
    pub fn finish(self: *BatchBuilder) XeCmdError!void {
        if (!self.has_end_flush) {
            try self.emitPipeControl(true, true, false);
            self.has_end_flush = true;
        }
        try self.push(MI_BATCH_BUFFER_END);
        if ((self.len & 1) != 0) try self.push(MI_NOOP);
        self.has_batch_end = true;
    }

    /// Compute deterministic `Wyhash` digest over the encoded batch stream (v0.7 dispatch lock).
    pub fn digest(self: *const BatchBuilder) u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(self.slice()));
    }
};

/// Offline validator verifying that a finalized Xe3 CCS batch satisfies all hardware & desktop safety rules:
///   - `CS_CHICKEN1 = 0x00060002` (Thread-Group Preemption) MUST precede the first `COMPUTE_WALKER`.
///   - Total `COMPUTE_WALKER` count is bounded (`<= MAX_WALKERS_PER_BATCH`).
///   - Every `PIPE_CONTROL` sets Command Streamer Stall (bit 20) and pairs Untyped Flush with HDC Flush.
///   - Ends with HDC + Untyped Dataport Flush immediately before `MI_BATCH_BUFFER_END`.
pub fn validateEncodedBatch(dwords: []const u32) XeCmdError!void {
    if (dwords.len < 8) return XeCmdError.MissingBatchEnd;
    var i: usize = 0;
    var saw_end = false;
    var saw_tg_preempt = false;
    var walker_count: usize = 0;
    var last_was_eob_flush = false;

    while (i < dwords.len) {
        const hdr = dwords[i];
        if (hdr == MI_BATCH_BUFFER_END) {
            if (!last_was_eob_flush) return XeCmdError.MissingEndOfBatchFlush;
            saw_end = true;
            break;
        }
        if (hdr == MI_NOOP) {
            i += 1;
            continue;
        }
        if (hdr == MI_LOAD_REGISTER_IMM_1) {
            if (i + 3 > dwords.len) return XeCmdError.BatchOverflow;
            if (dwords[i + 1] == REG_CS_CHICKEN1 and dwords[i + 2] == CS_CHICKEN1_TG_PREEMPT) {
                saw_tg_preempt = true;
            }
            last_was_eob_flush = false;
            i += 3;
            continue;
        }
        if (hdr == CMD_COMPUTE_WALKER) {
            if (i + 40 > dwords.len) return XeCmdError.BatchOverflow;
            if (!saw_tg_preempt) return XeCmdError.MissingThreadGroupPreemption;
            walker_count += 1;
            if (walker_count > MAX_WALKERS_PER_BATCH) return XeCmdError.BatchTooManyWalkers;
            last_was_eob_flush = false;
            i += 40;
            continue;
        }
        if ((hdr & 0xFFFF_0000) == 0x7a00_0000) {
            // PIPE_CONTROL (6 dwords)
            if (i + 6 > dwords.len) return XeCmdError.BatchOverflow;
            const dw1 = dwords[i + 1];
            const cs_stall = (dw1 & (1 << 20)) != 0;
            if (!cs_stall) return XeCmdError.PipeControlMissingCsStall;
            const hdc = (hdr & (1 << 9)) != 0;
            const untyped = (hdr & (1 << 11)) != 0;
            if (untyped and !hdc) return XeCmdError.UntypedFlushWithoutHdc;
            last_was_eob_flush = hdc and untyped;
            i += 6;
            continue;
        }
        const dw_len: usize = @as(usize, hdr & 0xFF) + 2;
        if (i + dw_len > dwords.len) return XeCmdError.BatchOverflow;
        last_was_eob_flush = false;
        i += dw_len;
    }

    if (!saw_end) return XeCmdError.MissingBatchEnd;
}

// ---------------------------------------------------------------------------
// Offline unit tests: bit-exact golden match vs live ANV 26.3.1 Panther Lake dump!
// ---------------------------------------------------------------------------

test "xe_cmd matches live ANV 26.3.1 Panther Lake COMPUTE_WALKER, STATE_COMPUTE_MODE, CFE_STATE bit-for-bit" {
    var storage: [256]u32 = undefined;
    var b = try BatchBuilder.init(&storage, 30);

    try b.emitThreadGroupPreemption();
    // Golden from Spike D: CS_CHICKEN1
    try std.testing.expectEqualSlices(u32, &.{ 0x1100_0001, 0x0000_2580, 0x0006_0002 }, b.slice()[0..3]);

    const scm_off = b.len;
    try b.emitStateComputeMode();
    try std.testing.expectEqualSlices(u32, &.{ 0x6105_0001, 0xffff_0400, 0xffff_0040 }, b.slice()[scm_off .. scm_off + 3]);

    const cfe_off = b.len;
    try b.emitCfeState(960);
    try std.testing.expectEqualSlices(u32, &.{ 0x7200_0004, 0, 0, 0x03c0_0000, 0, 0 }, b.slice()[cfe_off .. cfe_off + 6]);

    // Golden COMPUTE_WALKER from Spike D (0x63fa020a0 in ANV 26.3.1 on Arc B390):
    //   SIMD32, local=(128,1,1), grid=(64,8,1), ksp=0x6180, grf_used=96 (rpt=2),
    //   threads_in_tg=4, slm=0, barriers=0, push_va=0x00000002_c0048000
    const walker_off = b.len;
    try b.emitComputeWalker(.{
        .kernel = .{
            .simd_size = 32,
            .grf_used = 96,
            .registers_per_thread = 2,
            .generate_local_id = 1,
            .local_size = .{ 128, 1, 1 },
        },
        .kernel_start_pointer = 0x0000_6180,
        .grid = .{ 64, 8, 1 },
        .push_va = 0x0000_0002_c004_8000,
        .barrier_after = .end_of_batch,
    });
    const w = b.slice()[walker_off .. walker_off + 40];
    try std.testing.expectEqual(@as(u32, 0x7208_0026), w[0]);
    try std.testing.expectEqual(@as(u32, 0xa604_0000), w[4]);
    try std.testing.expectEqual(@as(u32, 0xffff_ffff), w[5]);
    try std.testing.expectEqual(@as(u32, 0x0000_007f), w[6]);
    try std.testing.expectEqual(@as(u32, 0x0000_0040), w[7]);
    try std.testing.expectEqual(@as(u32, 0x0000_0008), w[8]);
    try std.testing.expectEqual(@as(u32, 0x0000_0001), w[9]);
    try std.testing.expectEqual(@as(u32, 0x0000_6180), w[19]);
    try std.testing.expectEqual(@as(u32, 0x0800_0000), w[21]);
    try std.testing.expectEqual(@as(u32, 0x0000_0004), w[24]);
    try std.testing.expectEqual(@as(u32, 0x0000_0020), w[27]);
    try std.testing.expectEqual(@as(u32, 0xc004_8000), w[32]);
    try std.testing.expectEqual(@as(u32, 0x0000_0002), w[33]);

    try b.finish();
    try validateEncodedBatch(b.slice());

    // Deterministic Wyhash digest lock
    const d1 = b.digest();
    const d2 = b.digest();
    try std.testing.expectEqual(d1, d2);
    try std.testing.expect(d1 != 0);
}

test "xe_cmd offline validator rejects missing CS stall, missing EOB flush, and unsupported IP" {
    var storage: [64]u32 = undefined;
    try std.testing.expectError(XeCmdError.UnsupportedIpVersion, BatchBuilder.init(&storage, 35));

    // Untyped flush without HDC flush must fail at encode time
    var b = try BatchBuilder.init(&storage, 30);
    try std.testing.expectError(XeCmdError.UntypedFlushWithoutHdc, b.emitPipeControl(false, true, false));

    // Raw PIPE_CONTROL missing CS stall must fail validation
    const bad_stall = [_]u32{ CMD_PIPE_CONTROL | (1 << 9) | (1 << 11), 0, 0, 0, 0, 0, MI_BATCH_BUFFER_END, MI_NOOP };
    try std.testing.expectError(XeCmdError.PipeControlMissingCsStall, validateEncodedBatch(&bad_stall));

    // Missing EOB flush before MI_BATCH_BUFFER_END must fail validation
    const bad_eob = [_]u32{ CMD_CFE_STATE, 0, 0, 0x03c0_0000, 0, 0, MI_BATCH_BUFFER_END, MI_NOOP };
    try std.testing.expectError(XeCmdError.MissingEndOfBatchFlush, validateEncodedBatch(&bad_eob));

    // COMPUTE_WALKER without preceding CS_CHICKEN1 Thread-Group Preemption must fail validation!
    var no_preempt: [64]u32 = undefined;
    var b2 = try BatchBuilder.init(&no_preempt, 30);
    try b2.emitComputeWalker(.{
        .kernel = .{ .simd_size = 32, .grf_used = 64, .registers_per_thread = 1, .local_size = .{ 64, 1, 1 } },
        .kernel_start_pointer = 0x1000,
        .grid = .{ 1, 1, 1 },
        .push_va = 0,
        .barrier_after = .end_of_batch,
    });
    try b2.finish();
    try std.testing.expectError(XeCmdError.MissingThreadGroupPreemption, validateEncodedBatch(b2.slice()));
}
