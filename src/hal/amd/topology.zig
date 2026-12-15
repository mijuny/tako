//! Zero-libc AMD KFD sysfs topology discovery (`/sys/class/kfd/kfd/topology/nodes/`).

const std = @import("std");
const linux = std.os.linux;
const caps = @import("../capabilities.zig");

pub const MAX_AMD_GPUS: usize = 16;

pub const AmdGpuNode = struct {
    node_idx: u32 = 0,
    gpu_id: u32 = 0,
    gfx_target_version: u32 = 0,
    isa: caps.ComputeIsa = .unknown,
    vendor_id: u16 = 0,
    device_id: u16 = 0,
    pci: caps.PciDbdf = .{},
    drm_render_minor: u32 = 0,
    simd_count: u32 = 0,
    simd_per_cu: u32 = 2,
    num_xcc: u32 = 1,
    max_waves_per_simd: u32 = 0,
    wave_front_size: u32 = 32,
    lds_size_in_kb: u32 = 64,
    cwsr_size: u32 = 0,
    ctl_stack_size: u32 = 0,
    num_sdma_engines: u32 = 0,
    vram_total_bytes: u64 = 0,
    vram_public: bool = false,
    name_buf: [64]u8 = .{0} ** 64,
    name_len: usize = 0,

    pub fn name(self: *const AmdGpuNode) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn cuCount(self: *const AmdGpuNode) u32 {
        const spc = @max(self.simd_per_cu, 1);
        return self.simd_count / spc;
    }
};

pub const DrmMemInfo = struct {
    vram_total: u64 = 0,
    vram_used: u64 = 0,
    gtt_total: u64 = 0,
    gtt_used: u64 = 0,
    valid: bool = false,

    pub fn vramFree(self: DrmMemInfo) u64 {
        return self.vram_total -| self.vram_used;
    }

    pub fn gttFree(self: DrmMemInfo) u64 {
        return self.gtt_total -| self.gtt_used;
    }
};

fn readSysfsU64(render_minor: u32, leaf: []const u8) ?u64 {
    var path_buf: [128]u8 = undefined;
    var val_buf: [64]u8 = undefined;
    const path = std.fmt.bufPrintZ(&path_buf, "/sys/class/drm/renderD{d}/device/{s}", .{ render_minor, leaf }) catch return null;
    const raw = readSmallFile(path.ptr, &val_buf) orelse return null;
    return std.fmt.parseInt(u64, std.mem.trim(u8, raw, " \t\r\n"), 10) catch null;
}

pub fn readDrmMemInfo(render_minor: u32) DrmMemInfo {
    const vt = readSysfsU64(render_minor, "mem_info_vram_total") orelse return .{};
    const vu = readSysfsU64(render_minor, "mem_info_vram_used") orelse return .{};
    const gt = readSysfsU64(render_minor, "mem_info_gtt_total") orelse 0;
    const gu = readSysfsU64(render_minor, "mem_info_gtt_used") orelse 0;
    return .{
        .vram_total = vt,
        .vram_used = vu,
        .gtt_total = gt,
        .gtt_used = gu,
        .valid = true,
    };
}

pub const AmdDiscoveryResult = struct {
    gpus: [MAX_AMD_GPUS]AmdGpuNode = undefined,
    gpu_count: usize = 0,

    pub fn gpuSlice(self: *const AmdDiscoveryResult) []const AmdGpuNode {
        return self.gpus[0..self.gpu_count];
    }
};

fn readSmallFile(path_z: [*:0]const u8, buf: []u8) ?[]const u8 {
    const fd_rc = linux.openat(linux.AT.FDCWD, path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return null;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);
    var total: usize = 0;
    while (total < buf.len) {
        const rc = linux.read(fd, buf.ptr + total, buf.len - total);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS or rc == 0) break;
        total += rc;
    }
    return buf[0..total];
}

fn parsePropU64(text: []const u8, key: []const u8) ?u64 {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len <= key.len + 1) continue;
        if (!std.mem.startsWith(u8, line, key)) continue;
        if (line[key.len] != ' ' and line[key.len] != '\t') continue;
        const val_s = std.mem.trim(u8, line[key.len + 1 ..], " \t");
        return std.fmt.parseInt(u64, val_s, 10) catch null;
    }
    return null;
}

pub fn isaFromGfxTarget(gfx_target: u32) caps.ComputeIsa {
    return switch (gfx_target) {
        120000 => .amd_gfx1200,
        else => .unknown,
    };
}

fn friendlyNameFromDeviceId(device_id: u16) ?[]const u8 {
    return switch (device_id) {
        0x7590 => "AMD Radeon RX 9060 XT",
        0x7550 => "AMD Radeon RX 9070 / 9070 XT",
        else => null,
    };
}

pub fn decodeKfdLocationId(domain: u32, loc_id: u32) caps.PciDbdf {
    return .{
        .domain = domain,
        .bus = @truncate((loc_id >> 8) & 0xff),
        .device = @truncate((loc_id >> 3) & 0x1f),
        .function = @truncate(loc_id & 0x7),
        .valid = (loc_id != 0),
    };
}

pub fn discover() AmdDiscoveryResult {
    var out: AmdDiscoveryResult = .{};
    var path_buf: [256]u8 = undefined;
    var text_buf: [8192]u8 = undefined;
    var bank_buf: [2048]u8 = undefined;

    for (0..64) |node_idx| {
        if (out.gpu_count >= MAX_AMD_GPUS) break;
        const gid_path = std.fmt.bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/gpu_id", .{node_idx}) catch continue;
        const gid_s = readSmallFile(gid_path.ptr, &text_buf) orelse continue;
        const gpu_id = std.fmt.parseInt(u32, std.mem.trim(u8, gid_s, " \t\r\n"), 10) catch continue;
        if (gpu_id == 0) continue; // CPU node

        const prop_path = std.fmt.bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/properties", .{node_idx}) catch continue;
        const props = readSmallFile(prop_path.ptr, &text_buf) orelse continue;
        const simd_count: u32 = @intCast(parsePropU64(props, "simd_count") orelse 0);
        if (simd_count == 0) continue;

        var g = AmdGpuNode{
            .node_idx = @intCast(node_idx),
            .gpu_id = gpu_id,
            .gfx_target_version = @intCast(parsePropU64(props, "gfx_target_version") orelse 0),
            .vendor_id = @intCast(parsePropU64(props, "vendor_id") orelse 0x1002),
            .device_id = @intCast(parsePropU64(props, "device_id") orelse 0),
            .drm_render_minor = @intCast(parsePropU64(props, "drm_render_minor") orelse 0),
            .simd_count = simd_count,
            .simd_per_cu = @intCast(@max(parsePropU64(props, "simd_per_cu") orelse 2, 1)),
            .num_xcc = @intCast(@max(parsePropU64(props, "num_xcc") orelse 1, 1)),
            .max_waves_per_simd = @intCast(parsePropU64(props, "max_waves_per_simd") orelse 16),
            .wave_front_size = @intCast(parsePropU64(props, "wave_front_size") orelse 32),
            .lds_size_in_kb = @intCast(parsePropU64(props, "lds_size_in_kb") orelse 64),
            .cwsr_size = @intCast(parsePropU64(props, "cwsr_size") orelse 0),
            .ctl_stack_size = @intCast(parsePropU64(props, "ctl_stack_size") orelse 0),
            .num_sdma_engines = @intCast(parsePropU64(props, "num_sdma_engines") orelse 0),
            .vram_total_bytes = parsePropU64(props, "local_mem_size") orelse 0,
        };
        g.isa = isaFromGfxTarget(g.gfx_target_version);
        const domain: u32 = @intCast(parsePropU64(props, "domain") orelse 0);
        const loc_id: u32 = @intCast(parsePropU64(props, "location_id") orelse 0);
        g.pci = decodeKfdLocationId(domain, loc_id);

        // Read mem_banks/*/properties to discover full VRAM size & ReBAR visibility (local_mem_size is 0 on gfx1200!)
        const banks: usize = @intCast(@min(parsePropU64(props, "mem_banks_count") orelse 0, 8));
        var bank_vram: u64 = 0;
        for (0..banks) |bi| {
            const bpath = std.fmt.bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/mem_banks/{d}/properties", .{ node_idx, bi }) catch continue;
            const btxt = readSmallFile(bpath.ptr, &bank_buf) orelse continue;
            const htype = parsePropU64(btxt, "heap_type") orelse 0;
            const bsz = parsePropU64(btxt, "size_in_bytes") orelse 0;
            // heap_type 1 = FB_PUBLIC (CPU-visible ReBAR VRAM), 2 = FB_PRIVATE
            if (htype == 1 or htype == 2) {
                bank_vram += bsz;
                if (htype == 1) g.vram_public = true;
            }
        }
        if (bank_vram > g.vram_total_bytes) g.vram_total_bytes = bank_vram;

        const name_path = std.fmt.bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/name", .{node_idx}) catch continue;
        if (readSmallFile(name_path.ptr, &bank_buf)) |ns| {
            const trimmed = std.mem.trim(u8, ns, " \t\r\n");
            if (trimmed.len > 0 and !std.mem.eql(u8, trimmed, "ip discovery")) {
                const n = @min(trimmed.len, g.name_buf.len);
                @memcpy(g.name_buf[0..n], trimmed[0..n]);
                g.name_len = n;
            }
        }
        if (g.name_len == 0) {
            if (friendlyNameFromDeviceId(g.device_id)) |fname| {
                const n = @min(fname.len, g.name_buf.len);
                @memcpy(g.name_buf[0..n], fname[0..n]);
                g.name_len = n;
            } else {
                const fallback = std.fmt.bufPrint(&g.name_buf, "AMD gfx{d} (0x{x:0>4})", .{ g.gfx_target_version / 100, g.device_id }) catch "AMD GPU";
                g.name_len = fallback.len;
            }
        }

        out.gpus[out.gpu_count] = g;
        out.gpu_count += 1;
    }
    return out;
}

test "decodeKfdLocationId decodes 0x6300 to 0000:63:00.0" {
    const pci = decodeKfdLocationId(0, 25344);
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("0000:63:00.0", pci.formatBuf(&buf));
    try std.testing.expectEqual(caps.ComputeIsa.amd_gfx1200, isaFromGfxTarget(120000));
    try std.testing.expectEqual(caps.ComputeIsa.unknown, isaFromGfxTarget(120001));
}
