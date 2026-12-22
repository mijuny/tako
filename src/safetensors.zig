const std = @import("std");
const builtin = @import("builtin");
const use_linux = (builtin.os.tag == .linux);
const linux = std.os.linux;
const c = if (!use_linux) @cImport({
    @cInclude("fcntl.h");
    @cInclude("sys/mman.h");
    @cInclude("sys/stat.h");
    @cInclude("unistd.h");
}) else struct {};

pub const TensorMeta = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    data_start: u64,
    data_end: u64,

    pub fn byteLen(self: TensorMeta) u64 {
        return self.data_end - self.data_start;
    }
};

pub const SafetensorsFile = struct {
    allocator: std.mem.Allocator,
    fd: i32,
    mapped: []align(std.heap.page_size_min) const u8,
    data_base: usize,
    parsed_json: std.json.Parsed(std.json.Value),
    tensors: []TensorMeta,

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !SafetensorsFile {
        const path_z = try allocator.dupeZ(u8, path);
        defer allocator.free(path_z);

        var fd: i32 = -1;
        var file_size: usize = 0;
        var mapped: []align(std.heap.page_size_min) const u8 = undefined;

        if (comptime use_linux) {
            const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
            if (linux.errno(open_rc) != .SUCCESS) return error.FileOpenFailed;
            fd = @intCast(open_rc);
            errdefer _ = linux.close(fd);

            var stx: linux.Statx = undefined;
            const st_rc = linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true }, &stx);
            if (linux.errno(st_rc) != .SUCCESS) return error.StatFailed;
            file_size = @intCast(stx.size);
            if (file_size < 8) return error.InvalidSafetensors;

            const map_rc = linux.mmap(null, file_size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
            if (linux.errno(map_rc) != .SUCCESS) return error.MmapFailed;
            mapped = @as([*]align(std.heap.page_size_min) const u8, @ptrFromInt(map_rc))[0..file_size];
        } else {
            const c_fd = c.open(path_z.ptr, c.O_RDONLY);
            if (c_fd < 0) return error.FileOpenFailed;
            fd = c_fd;
            errdefer _ = c.close(fd);

            var st: c.struct_stat = undefined;
            if (c.fstat(fd, &st) != 0) return error.StatFailed;
            file_size = @intCast(st.st_size);
            if (file_size < 8) return error.InvalidSafetensors;

            const ptr = c.mmap(null, file_size, c.PROT_READ, c.MAP_PRIVATE, fd, 0);
            if (ptr == c.MAP_FAILED) return error.MmapFailed;
            mapped = @as([*]align(std.heap.page_size_min) const u8, @ptrCast(@alignCast(ptr)))[0..file_size];
        }
        errdefer {
            if (comptime use_linux) {
                _ = linux.munmap(@constCast(mapped.ptr), mapped.len);
                _ = linux.close(fd);
            } else {
                _ = c.munmap(@ptrCast(@constCast(mapped.ptr)), mapped.len);
                _ = c.close(fd);
            }
        }

        const header_len = std.mem.readInt(u64, mapped[0..8], .little);
        if (header_len > @as(u64, file_size) - 8) return error.InvalidSafetensors;
        const payload_len: u64 = @as(u64, file_size) - 8 - header_len;

        const header_slice = mapped[8 .. 8 + @as(usize, @intCast(header_len))];
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, header_slice, .{});
        errdefer parsed.deinit();

        const root = switch (parsed.value) {
            .object => |obj| obj,
            else => return error.InvalidSafetensors,
        };

        var list: std.ArrayList(TensorMeta) = .empty;
        errdefer {
            for (list.items) |t| allocator.free(t.shape);
            list.deinit(allocator);
        }

        const dtypeElemBytes = struct {
            fn f(dt: []const u8) ?u64 {
                if (std.mem.eql(u8, dt, "BOOL") or std.mem.eql(u8, dt, "U8") or std.mem.eql(u8, dt, "I8") or std.mem.eql(u8, dt, "F8_E4M3") or std.mem.eql(u8, dt, "F8_E5M2")) return 1;
                if (std.mem.eql(u8, dt, "U16") or std.mem.eql(u8, dt, "I16") or std.mem.eql(u8, dt, "F16") or std.mem.eql(u8, dt, "BF16")) return 2;
                if (std.mem.eql(u8, dt, "U32") or std.mem.eql(u8, dt, "I32") or std.mem.eql(u8, dt, "F32")) return 4;
                if (std.mem.eql(u8, dt, "U64") or std.mem.eql(u8, dt, "I64") or std.mem.eql(u8, dt, "F64")) return 8;
                return null;
            }
        }.f;

        var it = root.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            const obj = switch (entry.value_ptr.*) {
                .object => |o| o,
                else => return error.InvalidSafetensors,
            };
            const dtype_val = obj.get("dtype") orelse return error.InvalidSafetensors;
            const shape_val = obj.get("shape") orelse return error.InvalidSafetensors;
            const offs_val = obj.get("data_offsets") orelse return error.InvalidSafetensors;

            const dtype = switch (dtype_val) {
                .string => |s| s,
                else => return error.InvalidSafetensors,
            };
            const elem_bytes = dtypeElemBytes(dtype) orelse return error.InvalidSafetensors;
            const shape_arr = switch (shape_val) {
                .array => |a| a.items,
                else => return error.InvalidSafetensors,
            };
            const offs_arr = switch (offs_val) {
                .array => |a| a.items,
                else => return error.InvalidSafetensors,
            };
            if (offs_arr.len != 2) return error.InvalidSafetensors;

            const start_i = switch (offs_arr[0]) {
                .integer => |n| n,
                else => return error.InvalidSafetensors,
            };
            const end_i = switch (offs_arr[1]) {
                .integer => |n| n,
                else => return error.InvalidSafetensors,
            };
            if (start_i < 0 or end_i < 0) return error.InvalidSafetensors;
            const start_off: u64 = @intCast(start_i);
            const end_off: u64 = @intCast(end_i);
            if (start_off > end_off or end_off > payload_len) return error.InvalidSafetensors;

            const shape = try allocator.alloc(u64, shape_arr.len);
            errdefer allocator.free(shape);
            var elem_count: u64 = 1;
            for (shape_arr, 0..) |sv, idx| {
                const dim_i = switch (sv) {
                    .integer => |n| n,
                    else => return error.InvalidSafetensors,
                };
                if (dim_i < 0) return error.InvalidSafetensors;
                const dim_u: u64 = @intCast(dim_i);
                shape[idx] = dim_u;
                elem_count = std.math.mul(u64, elem_count, dim_u) catch return error.InvalidSafetensors;
            }
            const expected_bytes = std.math.mul(u64, elem_count, elem_bytes) catch return error.InvalidSafetensors;
            if (end_off - start_off != expected_bytes) return error.InvalidSafetensors;

            try list.ensureUnusedCapacity(allocator, 1);
            list.appendAssumeCapacity(.{
                .name = name,
                .dtype = dtype,
                .shape = shape,
                .data_start = start_off,
                .data_end = end_off,
            });
        }

        const tensors = try list.toOwnedSlice(allocator);
        errdefer {
            for (tensors) |t| allocator.free(t.shape);
            allocator.free(tensors);
        }

        // Verify no two non-empty tensor payload intervals overlap!
        if (tensors.len > 1) {
            const Span = struct { start: u64, end: u64 };
            const spans = try allocator.alloc(Span, tensors.len);
            defer allocator.free(spans);
            for (tensors, 0..) |t, i| spans[i] = .{ .start = t.data_start, .end = t.data_end };
            std.mem.sort(Span, spans, {}, struct {
                fn lt(_: void, a: Span, b: Span) bool {
                    return if (a.start != b.start) a.start < b.start else a.end < b.end;
                }
            }.lt);
            for (1..spans.len) |i| {
                if (spans[i].start < spans[i - 1].end) return error.InvalidSafetensors;
            }
        }

        return SafetensorsFile{
            .allocator = allocator,
            .fd = fd,
            .mapped = mapped,
            .data_base = 8 + @as(usize, @intCast(header_len)),
            .parsed_json = parsed,
            .tensors = tensors,
        };
    }

    pub fn tensorBytes(self: *const SafetensorsFile, meta: TensorMeta) []const u8 {
        const s = self.data_base + @as(usize, @intCast(meta.data_start));
        const e = self.data_base + @as(usize, @intCast(meta.data_end));
        return self.mapped[s..e];
    }

    /// Evicts a copied tensor's clean file pages from the Linux page cache (preserving PLE shards
    /// in the same file!) so loading 20+ GiB checkpoints never doubles RAM footprint or triggers swap.
    pub fn releaseTensorPages(self: *const SafetensorsFile, meta: TensorMeta) void {
        const len = meta.data_end - meta.data_start;
        if (len < 65536) return;
        const off = @as(u64, self.data_base) + meta.data_start;
        if (comptime use_linux) {
            // Drop process PTEs on strictly interior OS pages (16 KiB on aarch64, 4 KiB on x86_64)
            // before fadvise so Linux immediately reclaims clean file pages during 50+ GiB UMA loads.
            const pg: usize = std.heap.pageSize();
            const base_addr = @intFromPtr(self.mapped.ptr);
            const s_addr = std.mem.alignForward(usize, base_addr + @as(usize, @intCast(off)), pg);
            const e_addr = std.mem.alignBackward(usize, base_addr + @as(usize, @intCast(off + len)), pg);
            if (e_addr > s_addr) {
                _ = linux.madvise(@ptrFromInt(s_addr), e_addr - s_addr, linux.MADV.DONTNEED);
            }
            const POSIX_FADV_DONTNEED: usize = 4;
            _ = linux.fadvise(self.fd, @intCast(off), @intCast(len), POSIX_FADV_DONTNEED);
        } else {
            const POSIX_FADV_DONTNEED: c_int = 4;
            _ = c.posix_fadvise(self.fd, @intCast(off), @intCast(len), POSIX_FADV_DONTNEED);
        }
    }

    pub fn deinit(self: *SafetensorsFile) void {
        for (self.tensors) |t| self.allocator.free(t.shape);
        self.allocator.free(self.tensors);
        self.parsed_json.deinit();
        if (comptime use_linux) {
            _ = linux.munmap(@constCast(self.mapped.ptr), self.mapped.len);
            _ = linux.close(self.fd);
        } else {
            _ = c.munmap(@ptrCast(@constCast(self.mapped.ptr)), self.mapped.len);
            _ = c.close(self.fd);
        }
    }
};
