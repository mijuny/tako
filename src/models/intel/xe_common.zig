//! Shared Intel Xe3 bare-metal utility helpers (`clflushRange`, monotonic clock, 256B alignment).

const std = @import("std");
const builtin = @import("builtin");
const capabilities = @import("../../hal/capabilities.zig");

pub fn monotonicNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Evict/flush a host buffer range from CPU caches (explicit 1-way PAT 1 GPU<->CPU handoff).
pub fn clflushRange(ptr: [*]const u8, len: usize) void {
    if (comptime builtin.cpu.arch == .x86_64) {
        var off: usize = 0;
        while (off < len) : (off += 64) {
            const p = ptr + off;
            asm volatile ("clflush (%[p])"
                :
                : [p] "r" (p),
                : .{ .memory = true });
        }
        asm volatile ("mfence" ::: .{ .memory = true });
    } else {
        capabilities.cpuLoadFence();
    }
}

pub fn bump256(cur: *u64, sz: u64) u64 {
    const a = std.mem.alignForward(u64, cur.*, 256);
    cur.* = a + sz;
    return a;
}
