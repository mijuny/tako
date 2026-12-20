const std = @import("std");
const builtin = @import("builtin");

/// Apple Silicon UAT (Unified Address Translator) and Asahi Linux OS page size.
pub const APPLE_UAT_PAGE_SIZE: u64 = 16 * 1024;

/// Runtime host OS page size (e.g. 4096 on x86_64 Linux, 16384 on Apple Silicon / Asahi Linux).
pub inline fn hostPageSize() usize {
    return std.heap.pageSize();
}

/// Portable store ordering fence (x86_64 `sfence` / aarch64 `dmb ishst`).
/// Note: on Apple Silicon UMA, CPU->GPU visibility is established by the Asahi DRM
/// submit ioctl and syncobj completion contract rather than inner-shareable DMB alone.
pub inline fn cpuStoreFence() void {
    switch (builtin.cpu.arch) {
        .x86_64 => asm volatile ("sfence" ::: .{ .memory = true }),
        .aarch64 => asm volatile ("dmb ishst" ::: .{ .memory = true }),
        else => @compileError("cpuStoreFence requires an explicit barrier for this CPU architecture"),
    }
}

/// Portable load ordering fence (x86_64 `lfence` / aarch64 `dmb ishld`).
pub inline fn cpuLoadFence() void {
    switch (builtin.cpu.arch) {
        .x86_64 => asm volatile ("lfence" ::: .{ .memory = true }),
        .aarch64 => asm volatile ("dmb ishld" ::: .{ .memory = true }),
        else => @compileError("cpuLoadFence requires an explicit barrier for this CPU architecture"),
    }
}

/// Portable full memory barrier (x86_64 `mfence` / aarch64 `dmb ish`).
pub inline fn cpuFullFence() void {
    switch (builtin.cpu.arch) {
        .x86_64 => asm volatile ("mfence" ::: .{ .memory = true }),
        .aarch64 => asm volatile ("dmb ish" ::: .{ .memory = true }),
        else => @compileError("cpuFullFence requires an explicit barrier for this CPU architecture"),
    }
}

pub const BackendKind = enum {
    nv_bare,
    amd_kfd,
    apple_agx,
    intel_xe,
    vulkan_ref,
};

pub const Vendor = enum(u32) {
    nvidia = 0x10de,
    amd = 0x1002,
    intel = 0x8086,
    apple = 0x106b,
    unknown = 0,

    pub fn fromPciVendor(vendor_id: u32) Vendor {
        return switch (vendor_id) {
            0x10de => .nvidia,
            0x1002 => .amd,
            0x8086 => .intel,
            0x106b => .apple,
            else => .unknown,
        };
    }
};

pub const PciDbdf = struct {
    domain: u32 = 0,
    bus: u8 = 0,
    device: u8 = 0,
    function: u8 = 0,
    valid: bool = false,

    pub fn formatBuf(self: PciDbdf, buf: []u8) []const u8 {
        if (!self.valid) return "unknown";
        return std.fmt.bufPrint(buf, "{x:0>4}:{x:0>2}:{x:0>2}.{x}", .{
            self.domain,
            self.bus,
            self.device,
            self.function,
        }) catch "unknown";
    }

    pub fn matchesStr(self: PciDbdf, query: []const u8) bool {
        if (!self.valid) return false;
        var full: [32]u8 = undefined;
        const full_str = self.formatBuf(&full);
        if (std.ascii.eqlIgnoreCase(full_str, query)) return true;

        var short: [16]u8 = undefined;
        const short_str = std.fmt.bufPrint(&short, "{x:0>2}:{x:0>2}.{x}", .{
            self.bus,
            self.device,
            self.function,
        }) catch return false;
        if (std.ascii.eqlIgnoreCase(short_str, query)) return true;

        // Also match 8-digit domain (nvidia-smi format: 00000000:02:00.0)
        var long_dom: [32]u8 = undefined;
        const long_str = std.fmt.bufPrint(&long_dom, "{x:0>8}:{x:0>2}:{x:0>2}.{x}", .{
            self.domain,
            self.bus,
            self.device,
            self.function,
        }) catch return false;
        return std.ascii.eqlIgnoreCase(long_str, query);
    }
};

/// Optional backend capabilities beyond the required HAL core.
/// Models must remain functional even when all optional extensions are false.
pub const OptionalExtensions = struct {
    sparse_va_mapping: bool = false,
    large_phys_pages: bool = false,
    dedicated_copy_queue: bool = false,
    hardware_timeline_waits: bool = false,
    direct_usermode_doorbell: bool = false,
    hardware_indirect_launch: bool = false,
    cooperative_grid_launch: bool = false,
    external_memory_import: bool = false,
    hardware_timestamps: bool = false,
    cpu_gpu_coherent_atomics: bool = false,
};

pub const ComputeIsa = enum {
    unknown,
    nv_sm86,
    nv_sm89,
    nv_sm120,
    amd_gfx1200,
    apple_agx,
    intel_xe3,
    intel_xelpg,
    spirv_ref,
};

pub const DeviceCaps = struct {
    backend: BackendKind,
    vendor: Vendor = .unknown,
    pci: PciDbdf = .{},
    pci_device_id: u16 = 0,
    uuid: [16]u8 = .{0} ** 16,
    has_uuid: bool = false,
    name_buf: [128]u8 = .{0} ** 128,
    name_len: usize = 0,
    driver_buf: [64]u8 = .{0} ** 64,
    driver_len: usize = 0,

    isa: ComputeIsa = .unknown,
    is_discrete: bool = true,
    vram_total_bytes: u64 = 0,
    vram_free_bytes: u64 = 0,
    min_page_size: u64 = 4096,
    preferred_page_size: u64 = 2 * 1024 * 1024,
    warp_size: u32 = 32,
    max_shared_mem_per_block: u32 = 48 * 1024,

    // Hardware ISA feature flags (separate from tuning policy!)
    has_fp16_mma: bool = false,
    has_bf16_mma: bool = false,
    has_fp8_mma: bool = false,
    has_nvfp4_mma: bool = false,
    has_tma: bool = false,

    ext: OptionalExtensions = .{},

    pub fn name(self: *const DeviceCaps) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn driver(self: *const DeviceCaps) []const u8 {
        return self.driver_buf[0..self.driver_len];
    }

    pub fn setName(self: *DeviceCaps, s: []const u8) void {
        const n = @min(s.len, self.name_buf.len);
        @memcpy(self.name_buf[0..n], s[0..n]);
        self.name_len = n;
    }

    pub fn setDriver(self: *DeviceCaps, s: []const u8) void {
        const n = @min(s.len, self.driver_buf.len);
        @memcpy(self.driver_buf[0..n], s[0..n]);
        self.driver_len = n;
    }
};

test "PciDbdf formatting and matching" {
    const pci: PciDbdf = .{ .domain = 0, .bus = 0x02, .device = 0x00, .function = 0, .valid = true };
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("0000:02:00.0", pci.formatBuf(&buf));
    try std.testing.expect(pci.matchesStr("0000:02:00.0"));
    try std.testing.expect(pci.matchesStr("02:00.0"));
    try std.testing.expect(pci.matchesStr("00000000:02:00.0"));
    try std.testing.expect(!pci.matchesStr("0000:01:00.0"));
}

test "host page size and portable fences" {
    const ps = hostPageSize();
    try std.testing.expect(ps >= 4096);
    try std.testing.expect((ps & (ps - 1)) == 0); // power of two
    try std.testing.expectEqual(@as(u64, 16384), APPLE_UAT_PAGE_SIZE);
    cpuStoreFence();
    cpuLoadFence();
    cpuFullFence();
}
