const std = @import("std");
const buffer = @import("buffer.zig");
const completion = @import("completion.zig");
const kernel = @import("kernel.zig");

pub const CommandError = error{
    CopyOutOfBounds,
    CopyOverlapUnsupported,
    ZeroCopySize,
    InvalidArgSize,
    ArgBufferOverflow,
};

pub const ReplayPlan = struct {
    id: u64 = 0,
    op_count: u32 = 0,
};

pub const ReplayInstance = struct {
    plan_id: u64 = 0,
    generation: u32 = 0,
    in_flight: completion.Completion = completion.Completion.none,
};

pub const ReplayArguments = struct {
    slot_index: u32 = 0,
    bytes: []const u8 = &.{},
};

pub const CommandOp = union(enum) {
    dispatch: struct {
        kernel: kernel.KernelHandle,
        dims: kernel.LaunchDims,
        args_offset: u32,
        args_len: u32,
    },
    copy: struct {
        dst_id: buffer.BufferId,
        dst_gen: u32,
        dst_va: u64,
        src_id: buffer.BufferId,
        src_gen: u32,
        src_va: u64,
        size: u64,
    },
    fill_u32: struct {
        dst_id: buffer.BufferId,
        dst_gen: u32,
        dst_va: u64,
        size: u64,
        value: u32,
    },
    barrier: completion.MemoryDep,
};

/// Host-recorded command list whose argument payload is copied by value at record time.
/// Pointer arguments are rejected at compile time (or dereference explicitly before calling).
pub const CommandList = struct {
    allocator: std.mem.Allocator,
    ops: std.ArrayListUnmanaged(CommandOp) = .empty,
    arg_bytes: std.ArrayListUnmanaged(u8) = .empty,

    pub fn init(allocator: std.mem.Allocator) CommandList {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *CommandList) void {
        self.ops.deinit(self.allocator);
        self.arg_bytes.deinit(self.allocator);
    }

    pub fn reset(self: *CommandList) void {
        self.ops.clearRetainingCapacity();
        self.arg_bytes.clearRetainingCapacity();
    }

    /// Copy `args` by value (or automatically dereference a single-item `*const T` / `*T` to `extern struct`).
    pub fn pushDispatch(self: *CommandList, k: kernel.KernelHandle, dims: kernel.LaunchDims, args: anytype) !void {
        const InputT = @TypeOf(args);
        const raw: []const u8 = switch (@typeInfo(InputT)) {
            .pointer => |p| blk: {
                if (p.size != .one) @compileError("pushDispatch requires an extern struct value or single-item pointer to one");
                if (@typeInfo(p.child) != .@"struct" or @typeInfo(p.child).@"struct".layout != .@"extern") {
                    @compileError("pushDispatch pointer target must be an extern struct");
                }
                break :blk std.mem.asBytes(args);
            },
            .@"struct" => |s| blk: {
                if (s.layout != .@"extern") @compileError("pushDispatch args must be an extern struct");
                break :blk std.mem.asBytes(&args);
            },
            else => @compileError("pushDispatch args must be an extern struct value or *const extern struct"),
        };

        if (raw.len == 0 or raw.len > 4096) return CommandError.InvalidArgSize;
        const aligned_off = std.mem.alignForward(usize, self.arg_bytes.items.len, 16);
        if (aligned_off + raw.len > std.math.maxInt(u32)) return CommandError.ArgBufferOverflow;
        try self.arg_bytes.resize(self.allocator, aligned_off + raw.len);
        @memcpy(self.arg_bytes.items[aligned_off .. aligned_off + raw.len], raw);

        try self.ops.append(self.allocator, .{
            .dispatch = .{
                .kernel = k,
                .dims = dims,
                .args_offset = @intCast(aligned_off),
                .args_len = @intCast(raw.len),
            },
        });
    }

    pub fn pushCopy(
        self: *CommandList,
        dst: *const buffer.Buffer,
        dst_off: u64,
        src: *const buffer.Buffer,
        src_off: u64,
        size: u64,
    ) !void {
        if (size == 0) return CommandError.ZeroCopySize;
        if (dst_off > dst.requested_size or size > dst.requested_size - dst_off) {
            return CommandError.CopyOutOfBounds;
        }
        if (src_off > src.requested_size or size > src.requested_size - src_off) {
            return CommandError.CopyOutOfBounds;
        }
        // Reject overlapping spans within the same buffer.
        if (dst.id != 0 and dst.id == src.id) {
            const d_end = dst_off + size;
            const s_end = src_off + size;
            if (dst_off < s_end and src_off < d_end) {
                return CommandError.CopyOverlapUnsupported;
            }
        }
        try self.ops.append(self.allocator, .{
            .copy = .{
                .dst_id = dst.id,
                .dst_gen = dst.generation,
                .dst_va = dst.gpu_va + dst_off,
                .src_id = src.id,
                .src_gen = src.generation,
                .src_va = src.gpu_va + src_off,
                .size = size,
            },
        });
    }

    pub fn pushBarrier(self: *CommandList, dep: completion.MemoryDep) !void {
        try self.ops.append(self.allocator, .{ .barrier = dep });
    }
};

test "CommandList dereferences *const extern struct and checks copy bounds/overlap" {
    const Args = extern struct { a: u64, b: u32, c: u32 };
    var cl = CommandList.init(std.testing.allocator);
    defer cl.deinit();

    const k: kernel.KernelHandle = .{ .id = 7, .code_va = 0x1000 };
    const local_args: Args = .{ .a = 0xdeadbeef, .b = 123, .c = 456 };
    // Passing &local_args must serialize the 16-byte struct, NOT the 8-byte pointer!
    try cl.pushDispatch(k, .{ .grid = .{ 4, 1, 1 }, .block = .{ 256, 1, 1 } }, &local_args);
    try std.testing.expectEqual(@as(u32, 16), cl.ops.items[0].dispatch.args_len);

    const stored = std.mem.bytesToValue(Args, cl.arg_bytes.items[0..16]);
    try std.testing.expectEqual(@as(u64, 0xdeadbeef), stored.a);

    const buf: buffer.Buffer = .{ .id = 1, .gpu_va = 0x10000, .requested_size = 64, .size = 4096 };
    try std.testing.expectError(CommandError.CopyOutOfBounds, cl.pushCopy(&buf, 32, &buf, 0, 48));
    try std.testing.expectError(CommandError.CopyOverlapUnsupported, cl.pushCopy(&buf, 16, &buf, 0, 32));
    try cl.pushCopy(&buf, 32, &buf, 0, 32);
}
