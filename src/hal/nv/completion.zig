const std = @import("std");

pub const QueueKind = enum(u8) {
    compute = 0,
    copy = 1,
    accelerator = 2,
};

pub const QueueId = struct {
    kind: QueueKind,
    index: u8 = 0,

    pub fn eql(a: QueueId, b: QueueId) bool {
        return a.kind == b.kind and a.index == b.index;
    }
};

/// Monotonically increasing execution completion token.
/// Separates execution completion (safe to reuse/free referenced buffers)
/// from command consumption (queue read pointer advancement).
pub const Completion = struct {
    queue: QueueId,
    value: u64,

    pub const none: Completion = .{
        .queue = .{ .kind = .compute, .index = 0 },
        .value = 0,
    };

    pub fn isNone(self: Completion) bool {
        return self.value == 0;
    }
};

/// Explicit typed memory dependency between operations.
/// Backends lower each dependency into the narrowest safe hardware barrier.
pub const MemoryDep = enum(u8) {
    compute_to_compute,
    compute_to_indirect,
    compute_to_transfer,
    transfer_to_compute,
    gpu_to_cpu,
    cpu_to_gpu,
};

pub const WaitError = error{
    TimedOut,
    DeviceLost,
    InvalidCompletion,
};

test "Completion none sentinel" {
    try std.testing.expect(Completion.none.isNone());
    const c: Completion = .{ .queue = .{ .kind = .copy, .index = 0 }, .value = 42 };
    try std.testing.expect(!c.isNone());
    try std.testing.expectEqual(@as(u64, 42), c.value);
}
