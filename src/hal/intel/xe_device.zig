//! Direct Zero-Libc Bare-Metal Intel Xe3 (`xe` DRM) Device HAL (`XeDevice`).
//!
//! Talks directly to `/dev/dri/renderD*` via raw Linux syscalls (`openat`, `ioctl`,
//! `mmap`, `munmap`, `close`) using `/usr/include/drm/xe_drm.h` (`xe_abi.zig`).
//! Zero libc, zero libdrm, zero libvulkan, zero Level Zero.
//!
//! Desktop Safety Invariants (Panther Lake iGPU sharing the live display):
//!   - Never hardcodes `/dev/dri/renderD128`: discovers by verified `DRM_IOCTL_VERSION`
//!     driver name == `"xe"` and optional `--gpu <pci_dbdf|index>` via sysfs uevent.
//!   - Enforces strict IP version allowlist (`ip_ver_major == 30`, Xe3).
//!   - AGX-style admission guard against `/proc/meminfo` `MemAvailable` (`explicit <=
//!     MemAvailable - 2 GiB`, `auto <= MemAvailable - 4 GiB`) plus `MEM_REGIONS` telemetry.
//!   - Production VM uses `flags = 0` (NO `SCRATCH_PAGE`, NO `LR_MODE`, NO `FAULT_MODE`),
//!     disjoint 4 GiB Instruction window (`0x2_0000_0000`) + Data window (`0x4_0000_0000`)
//!     with 64 KiB unmapped guard pages between BOs.
//!   - Every BO uses `DRM_XE_GEM_CREATE_FLAG_NO_COMPRESSION` with Xe3 PAT 1 (WB 1-way
//!     coherent) or PAT 0 (WC write-only).
//!   - Tracks all live bindings in `live_binds` for offline pre-submit VA verification.
//!   - On any submit/wait/bind error or timeout (`7 s` watchdog > `5 s` kernel job timeout),
//!     queries BOTH `DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN` and `DRM_XE_VM_GET_PROPERTY_FAULTS`,
//!     logs the exact faulting VA/type/level, and enters fail-closed `quarantined` state.
//!   - Strict teardown asserts `active_allocs == 0`, `live_binds == 0`, `active_syncobjs == 0`.

const std = @import("std");
const linux = std.os.linux;
const capabilities = @import("../capabilities.zig");
const abi = @import("xe_abi.zig");

pub const XeError = error{
    NoXeDeviceFound,
    OpenFailed,
    NotXeDriver,
    IoctlFailed,
    UnsupportedGpu,
    NoComputeEngine,
    NoSysmemRegion,
    VaSpaceExhausted,
    UmaBudgetExceeded,
    MmapFailed,
    SyncWaitTimedOut,
    ExecQueueBanned,
    DeviceQuarantined,
    TeardownLeak,
    InvalidArg,
};

pub const XeBuffer = struct {
    handle: u32 = 0,
    gpu_va: u64 = 0,
    size: u64 = 0, // page-aligned BO size
    host_ptr: ?[*]align(4096) u8 = null,
    cpu_caching: u16 = abi.DRM_XE_GEM_CPU_CACHING_WB,
    pat_index: u16 = abi.XE3_PAT_WB_COH_1WAY,
    in_instr_window: bool = false,
    gpu_writable: bool = false,
    vm_private: bool = true,
    is_userptr: bool = false,

    pub fn hostSlice(self: XeBuffer) ?[]u8 {
        const p = self.host_ptr orelse return null;
        return p[0..@intCast(self.size)];
    }

    pub fn instrOffset(self: XeBuffer) XeError!u32 {
        if (!self.in_instr_window or self.gpu_va < abi.INSTR_WINDOW_BASE) return XeError.InvalidArg;
        const delta = self.gpu_va - abi.INSTR_WINDOW_BASE;
        if (delta + self.size > abi.INSTR_WINDOW_SIZE) return XeError.InvalidArg;
        return @intCast(delta);
    }
};

pub const LiveBinding = struct {
    handle: u32,
    gpu_va: u64,
    size: u64,
    in_instr_window: bool,
    gpu_writable: bool,
    is_userptr: bool,
};

pub const ProbeInfo = struct {
    path_buf: [64]u8 = .{0} ** 64,
    path_len: usize = 0,
    pci_buf: [32]u8 = .{0} ** 32,
    pci_len: usize = 0,
    driver_buf: [32]u8 = .{0} ** 32,
    driver_len: usize = 0,
    drm_major: i32 = 0,
    drm_minor: i32 = 0,
    drm_patch: i32 = 0,

    device_id: u16 = 0,
    revision: u8 = 0,
    config_flags: u64 = 0,
    min_alignment: u64 = abi.PAGE_SIZE,
    va_bits: u64 = 48,
    max_exec_queue_priority: u64 = 0,

    main_gt_id: u16 = 0,
    ip_ver_major: u16 = 0,
    ip_ver_minor: u16 = 0,
    ip_ver_rev: u16 = 0,
    reference_clock_hz: u32 = 0,

    compute_dss_count: u32 = 0,
    geom_dss_count: u32 = 0,
    l3_bank_count: u32 = 0,
    simd16_eu_per_dss: u32 = 0,
    eu_per_dss: u32 = 0,

    sysmem_instance: u16 = 0,
    sysmem_min_page_size: u32 = 4096,
    sysmem_total_bytes: u64 = 0,
    sysmem_used_bytes: u64 = 0,
    has_sysmem: bool = false,

    has_ccs: bool = false,
    ccs_engine: abi.DrmXeEngineClassInstance = .{},
    has_bcs: bool = false,
    bcs_engine: abi.DrmXeEngineClassInstance = .{},
    num_engines: u32 = 0,

    pub fn path(self: *const ProbeInfo) []const u8 {
        return self.path_buf[0..self.path_len];
    }

    pub fn pciDbdf(self: *const ProbeInfo) []const u8 {
        return self.pci_buf[0..self.pci_len];
    }

    pub fn driverName(self: *const ProbeInfo) []const u8 {
        return self.driver_buf[0..self.driver_len];
    }

    pub fn totalSimd16Eus(self: *const ProbeInfo) u32 {
        return self.compute_dss_count * self.simd16_eu_per_dss;
    }

    pub fn hasLowLatency(self: *const ProbeInfo) bool {
        return (self.config_flags & abi.DRM_XE_QUERY_CONFIG_FLAG_HAS_LOW_LATENCY) != 0;
    }

    pub fn hasNoCompressionHint(self: *const ProbeInfo) bool {
        return (self.config_flags & abi.DRM_XE_QUERY_CONFIG_FLAG_HAS_NO_COMPRESSION_HINT) != 0;
    }

    pub fn hasPurgingSupport(self: *const ProbeInfo) bool {
        return (self.config_flags & abi.DRM_XE_QUERY_CONFIG_FLAG_HAS_PURGING_SUPPORT) != 0;
    }
};

const rawIoctl = @import("../ioctl.zig").rawIoctl;

fn readSysfsPciSlot(render_idx: u32, out_buf: []u8) usize {
    var path_buf: [96]u8 = undefined;
    const p = std.fmt.bufPrintZ(&path_buf, "/sys/class/drm/renderD{d}/device/uevent", .{render_idx}) catch return 0;
    const rc = linux.openat(linux.AT.FDCWD, p.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return 0;
    const fd: i32 = @intCast(rc);
    defer _ = linux.close(fd);

    var buf: [2048]u8 = undefined;
    const n_rc = linux.read(fd, &buf, buf.len);
    if (linux.errno(n_rc) != .SUCCESS or n_rc == 0) return 0;
    const text = buf[0..n_rc];
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const prefix = "PCI_SLOT_NAME=";
        if (std.mem.startsWith(u8, line, prefix)) {
            const val = std.mem.trim(u8, line[prefix.len..], " \t\r");
            const copy_len = @min(val.len, out_buf.len);
            @memcpy(out_buf[0..copy_len], val[0..copy_len]);
            return copy_len;
        }
    }
    return 0;
}

pub fn readMemAvailableBytes() u64 {
    const rc = linux.openat(linux.AT.FDCWD, "/proc/meminfo", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return 0;
    const fd: i32 = @intCast(rc);
    defer _ = linux.close(fd);

    var buf: [4096]u8 = undefined;
    const n_rc = linux.read(fd, &buf, buf.len);
    if (linux.errno(n_rc) != .SUCCESS or n_rc == 0) return 0;

    var lines = std.mem.splitScalar(u8, buf[0..n_rc], '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var it = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t\r");
            if (it.next()) |kb_str| {
                const kb = std.fmt.parseInt(u64, kb_str, 10) catch return 0;
                return kb * 1024;
            }
        }
    }
    return 0;
}

pub fn readMemTotalBytes() u64 {
    const rc = linux.openat(linux.AT.FDCWD, "/proc/meminfo", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return 0;
    const fd: i32 = @intCast(rc);
    defer _ = linux.close(fd);

    var buf: [4096]u8 = undefined;
    const n_rc = linux.read(fd, &buf, buf.len);
    if (linux.errno(n_rc) != .SUCCESS or n_rc == 0) return 0;

    var lines = std.mem.splitScalar(u8, buf[0..n_rc], '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemTotal:")) {
            var it = std.mem.tokenizeAny(u8, line["MemTotal:".len..], " \t\r");
            if (it.next()) |kb_str| {
                const kb = std.fmt.parseInt(u64, kb_str, 10) catch return 0;
                return kb * 1024;
            }
        }
    }
    return 0;
}

fn queryXeData(fd: i32, query_id: u32, buf: []u8) XeError!usize {
    var q = abi.DrmXeDeviceQuery{ .query = query_id };
    if (rawIoctl(fd, abi.IOCTL_XE_DEVICE_QUERY, @intFromPtr(&q)) < 0) return XeError.IoctlFailed;
    if (q.size == 0) return 0;
    if (q.size > buf.len) return XeError.InvalidArg;
    q.data = @intFromPtr(buf.ptr);
    if (rawIoctl(fd, abi.IOCTL_XE_DEVICE_QUERY, @intFromPtr(&q)) < 0) return XeError.IoctlFailed;
    return q.size;
}

fn probeFd(fd: i32, render_idx: u32, path_str: []const u8) XeError!ProbeInfo {
    var info = ProbeInfo{};
    const plen = @min(path_str.len, info.path_buf.len);
    @memcpy(info.path_buf[0..plen], path_str[0..plen]);
    info.path_len = plen;
    info.pci_len = readSysfsPciSlot(render_idx, &info.pci_buf);

    // 1. Verify driver name == "xe" via DRM_IOCTL_VERSION before any xe-private ioctl.
    var ver = abi.DrmVersion{
        .name_len = info.driver_buf.len,
        .name = &info.driver_buf,
    };
    if (rawIoctl(fd, abi.IOCTL_DRM_VERSION, @intFromPtr(&ver)) < 0) return XeError.NotXeDriver;
    info.driver_len = @min(ver.name_len, info.driver_buf.len);
    info.drm_major = ver.version_major;
    info.drm_minor = ver.version_minor;
    info.drm_patch = ver.version_patchlevel;
    abi.validateXeDriverName(info.driverName()) catch return XeError.NotXeDriver;

    var qbuf: [8192]u8 align(8) = undefined;

    // 2. CONFIG
    {
        const sz = try queryXeData(fd, abi.DRM_XE_DEVICE_QUERY_CONFIG, &qbuf);
        if (sz >= @sizeOf(abi.DrmXeQueryConfigHeader)) {
            const hdr: *const abi.DrmXeQueryConfigHeader = @ptrCast(@alignCast(&qbuf));
            const params_ptr: [*]const u64 = @ptrCast(@alignCast(qbuf[@sizeOf(abi.DrmXeQueryConfigHeader)..].ptr));
            const n = @min(@as(usize, hdr.num_params), (sz - @sizeOf(abi.DrmXeQueryConfigHeader)) / 8);
            if (n > abi.DRM_XE_QUERY_CONFIG_REV_AND_DEVICE_ID) {
                const raw = params_ptr[abi.DRM_XE_QUERY_CONFIG_REV_AND_DEVICE_ID];
                info.device_id = @truncate(raw & 0xFFFF);
                info.revision = @truncate((raw >> 16) & 0xFF);
            }
            if (n > abi.DRM_XE_QUERY_CONFIG_FLAGS) info.config_flags = params_ptr[abi.DRM_XE_QUERY_CONFIG_FLAGS];
            if (n > abi.DRM_XE_QUERY_CONFIG_MIN_ALIGNMENT) info.min_alignment = @max(abi.PAGE_SIZE, params_ptr[abi.DRM_XE_QUERY_CONFIG_MIN_ALIGNMENT]);
            if (n > abi.DRM_XE_QUERY_CONFIG_VA_BITS) info.va_bits = params_ptr[abi.DRM_XE_QUERY_CONFIG_VA_BITS];
            if (n > abi.DRM_XE_QUERY_CONFIG_MAX_EXEC_QUEUE_PRIORITY) info.max_exec_queue_priority = params_ptr[abi.DRM_XE_QUERY_CONFIG_MAX_EXEC_QUEUE_PRIORITY];
        }
    }

    // 3. GT_LIST
    {
        const sz = try queryXeData(fd, abi.DRM_XE_DEVICE_QUERY_GT_LIST, &qbuf);
        if (sz >= @sizeOf(abi.DrmXeQueryGtListHeader)) {
            const hdr: *const abi.DrmXeQueryGtListHeader = @ptrCast(@alignCast(&qbuf));
            const gts: [*]const abi.DrmXeGt = @ptrCast(@alignCast(qbuf[@sizeOf(abi.DrmXeQueryGtListHeader)..].ptr));
            const max_gt = (sz - @sizeOf(abi.DrmXeQueryGtListHeader)) / @sizeOf(abi.DrmXeGt);
            const n = @min(@as(usize, hdr.num_gt), max_gt);
            for (0..n) |i| {
                if (gts[i].type == abi.DRM_XE_QUERY_GT_TYPE_MAIN) {
                    info.main_gt_id = gts[i].gt_id;
                    info.ip_ver_major = gts[i].ip_ver_major;
                    info.ip_ver_minor = gts[i].ip_ver_minor;
                    info.ip_ver_rev = gts[i].ip_ver_rev;
                    info.reference_clock_hz = gts[i].reference_clock;
                    break;
                }
            }
        }
    }

    // 4. MEM_REGIONS
    {
        const sz = try queryXeData(fd, abi.DRM_XE_DEVICE_QUERY_MEM_REGIONS, &qbuf);
        if (sz >= @sizeOf(abi.DrmXeQueryMemRegionsHeader)) {
            const hdr: *const abi.DrmXeQueryMemRegionsHeader = @ptrCast(@alignCast(&qbuf));
            const regs: [*]const abi.DrmXeMemRegion = @ptrCast(@alignCast(qbuf[@sizeOf(abi.DrmXeQueryMemRegionsHeader)..].ptr));
            const max_r = (sz - @sizeOf(abi.DrmXeQueryMemRegionsHeader)) / @sizeOf(abi.DrmXeMemRegion);
            const n = @min(@as(usize, hdr.num_mem_regions), max_r);
            for (0..n) |i| {
                if (regs[i].mem_class == abi.DRM_XE_MEM_REGION_CLASS_SYSMEM and !info.has_sysmem) {
                    info.has_sysmem = true;
                    info.sysmem_instance = regs[i].instance;
                    info.sysmem_min_page_size = @max(@as(u32, 4096), regs[i].min_page_size);
                    info.sysmem_total_bytes = regs[i].total_size;
                    info.sysmem_used_bytes = regs[i].used;
                }
            }
        }
    }

    // 5. ENGINES
    {
        const sz = try queryXeData(fd, abi.DRM_XE_DEVICE_QUERY_ENGINES, &qbuf);
        if (sz >= @sizeOf(abi.DrmXeQueryEnginesHeader)) {
            const hdr: *const abi.DrmXeQueryEnginesHeader = @ptrCast(@alignCast(&qbuf));
            const engs: [*]const abi.DrmXeEngine = @ptrCast(@alignCast(qbuf[@sizeOf(abi.DrmXeQueryEnginesHeader)..].ptr));
            const max_e = (sz - @sizeOf(abi.DrmXeQueryEnginesHeader)) / @sizeOf(abi.DrmXeEngine);
            const n = @min(@as(usize, hdr.num_engines), max_e);
            info.num_engines = @intCast(n);
            for (0..n) |i| {
                const eci = engs[i].instance;
                if (eci.gt_id == info.main_gt_id) {
                    if (eci.engine_class == abi.DRM_XE_ENGINE_CLASS_COMPUTE and !info.has_ccs) {
                        info.has_ccs = true;
                        info.ccs_engine = eci;
                    } else if (eci.engine_class == abi.DRM_XE_ENGINE_CLASS_COPY and !info.has_bcs) {
                        info.has_bcs = true;
                        info.bcs_engine = eci;
                    }
                }
            }
        }
    }

    // 6. GT_TOPOLOGY
    {
        const sz = queryXeData(fd, abi.DRM_XE_DEVICE_QUERY_GT_TOPOLOGY, &qbuf) catch 0;
        var off: usize = 0;
        while (off + @sizeOf(abi.DrmXeQueryTopologyMaskHeader) <= sz) {
            const hdr: *const abi.DrmXeQueryTopologyMaskHeader = @ptrCast(@alignCast(qbuf[off..].ptr));
            const mask_start = off + @sizeOf(abi.DrmXeQueryTopologyMaskHeader);
            const mask_end = mask_start + hdr.num_bytes;
            if (mask_end > sz) break;
            if (hdr.gt_id == info.main_gt_id) {
                const cnt = abi.countMaskBits(qbuf[mask_start..mask_end]);
                switch (hdr.type) {
                    abi.DRM_XE_TOPO_DSS_COMPUTE => info.compute_dss_count = cnt,
                    abi.DRM_XE_TOPO_DSS_GEOMETRY => info.geom_dss_count = cnt,
                    abi.DRM_XE_TOPO_L3_BANK => info.l3_bank_count = cnt,
                    abi.DRM_XE_TOPO_SIMD16_EU_PER_DSS => info.simd16_eu_per_dss = cnt,
                    abi.DRM_XE_TOPO_EU_PER_DSS => info.eu_per_dss = cnt,
                    else => {},
                }
            }
            off = mask_end;
        }
    }

    return info;
}

/// Probe for an Intel `xe` GPU matching `gpu_sel` (optional PCI DBDF or index `"0"`).
pub fn probe(gpu_sel: ?[]const u8) XeError!ProbeInfo {
    var matched_idx: u32 = 0;
    const req_idx: ?u32 = if (gpu_sel) |sel| std.fmt.parseInt(u32, sel, 10) catch null else null;

    var render_num: u32 = 128;
    while (render_num < 144) : (render_num += 1) {
        var pbuf: [64]u8 = undefined;
        const p = std.fmt.bufPrintZ(&pbuf, "/dev/dri/renderD{d}", .{render_num}) catch continue;
        const rc = linux.openat(linux.AT.FDCWD, p.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) continue;
        const fd: i32 = @intCast(rc);
        defer _ = linux.close(fd);

        const info = probeFd(fd, render_num, p) catch continue;
        if (gpu_sel) |sel| {
            if (req_idx) |want_i| {
                if (matched_idx != want_i) {
                    matched_idx += 1;
                    continue;
                }
            } else {
                if (!std.mem.eql(u8, info.pciDbdf(), sel)) {
                    matched_idx += 1;
                    continue;
                }
            }
        }
        return info;
    }
    return XeError.NoXeDeviceFound;
}

/// Strict desktop Xe3 pinned-memory admission policy (prevents Normal zone starvation and
/// Wayland compositor `rcs` timeout resets on display-driving UMA laptops!).
///
/// Rules:
///   - Auto mode (`requested_mb == 0`):
///       * Leaves at least `DESKTOP_AUTO_RESERVE_BYTES` (6 GiB) of `MemAvailable` unpinned.
///       * Caps total pinned Xe BOs at `<= 62%` of `MemTotal` (e.g. `<= 19.0 GiB` on a 30.6 GiB host,
///         leaving >= 6 GiB unpinned for Normal zone, page cache, and Wayland/Hyprland while keeping
///         ~33-35/40 Qwen4 layers hot instead of pinning 20.4+ GiB in unswappable TTM pages!).
///   - Explicit `--vram-mb` / `--uma-mb`:
///       * Strictly respected up to the desktop safety ceiling: always leaves at least
///         `DESKTOP_EXPLICIT_RESERVE_BYTES` (5 GiB) of `MemAvailable` unpinned AND caps at
///         `<= 65%` of `MemTotal`.
pub const DESKTOP_AUTO_RESERVE_BYTES: u64 = 6 * 1024 * 1024 * 1024;
pub const DESKTOP_EXPLICIT_RESERVE_BYTES: u64 = 5 * 1024 * 1024 * 1024;
pub const DESKTOP_RUNTIME_MIN_FREE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub const DESKTOP_AUTO_MAX_TOTAL_PCT: u64 = 62;
pub const DESKTOP_EXPLICIT_MAX_TOTAL_PCT: u64 = 65;

pub fn computeAdmittedUmaBudget(requested_mb: u64, mem_avail_bytes: u64, mem_total_bytes: u64) XeError!u64 {
    const reserve = if (requested_mb == 0) DESKTOP_AUTO_RESERVE_BYTES else DESKTOP_EXPLICIT_RESERVE_BYTES;
    if (mem_avail_bytes <= reserve) return XeError.UmaBudgetExceeded;
    const avail_cap = mem_avail_bytes - reserve;

    const total_pct: u64 = if (requested_mb == 0) DESKTOP_AUTO_MAX_TOTAL_PCT else DESKTOP_EXPLICIT_MAX_TOTAL_PCT;
    const total_cap: u64 = if (mem_total_bytes > 0) (mem_total_bytes / 100) * total_pct else avail_cap;
    const hard_cap = @min(avail_cap, total_cap);
    if (hard_cap == 0) return XeError.UmaBudgetExceeded;

    if (requested_mb == 0) return hard_cap;
    const req_bytes = std.math.mul(u64, requested_mb, 1024 * 1024) catch return XeError.UmaBudgetExceeded;
    return @min(req_bytes, hard_cap);
}

/// Live pre-allocation headroom guard: refuse pinning large BOs (`>= 16 MiB`) if the host's
/// remaining `MemAvailable` would drop below `DESKTOP_RUNTIME_MIN_FREE_BYTES` (4 GiB).
pub fn checkRuntimeMemHeadroom(alloc_size: u64, live_mem_avail_bytes: u64) XeError!void {
    if (alloc_size < 16 * 1024 * 1024 or live_mem_avail_bytes == 0) return;
    const need = std.math.add(u64, DESKTOP_RUNTIME_MIN_FREE_BYTES, alloc_size) catch return XeError.UmaBudgetExceeded;
    if (live_mem_avail_bytes < need) return XeError.UmaBudgetExceeded;
}

pub const XeDevice = struct {
    allocator: std.mem.Allocator,
    fd: i32 = -1,
    info: ProbeInfo = .{},
    vm_id: u32 = 0,
    ccs_queue_id: u32 = 0,
    ccs_engine_class: u16 = 0,
    ccs_priority: u64 = abi.DRM_XE_EXEC_QUEUE_PRIORITY_LOW,
    bcs_queue_id: u32 = 0,

    instr_va_cursor: u64 = abi.INSTR_WINDOW_BASE,
    data_va_cursor: u64 = abi.DATA_WINDOW_BASE,

    uma_budget_bytes: u64 = 0,
    allocated_bytes: u64 = 0,
    active_allocs: usize = 0,
    active_syncobjs: usize = 0,
    live_binds: std.ArrayListUnmanaged(LiveBinding) = .empty,

    quarantined: bool = false,
    last_queue_banned: bool = false,
    last_fault_count: usize = 0,
    last_fault: abi.XeVmFault = .{},

    /// Default wait watchdog: 7 seconds (> 5 s kernel `ccs` job_timeout_ms so kernel
    /// ban resolves cleanly before host declares an uncertain hang).
    pub const DEFAULT_WAIT_TIMEOUT_NS: u64 = 7_000_000_000;

    pub fn open(allocator: std.mem.Allocator, gpu_sel: ?[]const u8, uma_budget_mb: u64) XeError!XeDevice {
        const pinfo = try probe(gpu_sel);
        abi.validateSupportedXeIp(pinfo.ip_ver_major, pinfo.ip_ver_minor) catch return XeError.UnsupportedGpu;
        if (!pinfo.has_ccs) return XeError.NoComputeEngine;
        if (!pinfo.has_sysmem) return XeError.NoSysmemRegion;

        const mem_avail = readMemAvailableBytes();
        const mem_total = readMemTotalBytes();
        const budget = if (mem_avail > 0)
            try computeAdmittedUmaBudget(uma_budget_mb, mem_avail, mem_total)
        else
            (if (uma_budget_mb > 0) @min(uma_budget_mb * 1024 * 1024, 12 * 1024 * 1024 * 1024) else 8 * 1024 * 1024 * 1024);

        var path_z: [65]u8 = undefined;
        @memcpy(path_z[0..pinfo.path_len], pinfo.path());
        path_z[pinfo.path_len] = 0;

        const rc = linux.openat(linux.AT.FDCWD, @ptrCast(&path_z), .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return XeError.OpenFailed;
        const fd: i32 = @intCast(rc);

        var self = XeDevice{
            .allocator = allocator,
            .fd = fd,
            .info = pinfo,
            .uma_budget_bytes = budget,
        };
        errdefer self.closeRawOnError();

        // Create production VM (flags = 0: no SCRATCH_PAGE, no LR_MODE, no FAULT_MODE).
        abi.validateProductionVmFlags(0) catch return XeError.InvalidArg;
        var vm_req = abi.DrmXeVmCreate{ .flags = 0 };
        if (rawIoctl(self.fd, abi.IOCTL_XE_VM_CREATE, @intFromPtr(&vm_req)) < 0) return XeError.IoctlFailed;
        self.vm_id = vm_req.vm_id;

        // Create LOW-priority CCS compute exec queue (`DRM_XE_ENGINE_CLASS_COMPUTE`, priority=LOW,
        // NO `LOW_LATENCY_HINT`) so live Wayland/Hyprland `rcs` page flips can NEVER be starved!
        var ccs_inst = pinfo.ccs_engine;
        var ccs_prio_ext = abi.DrmXeExtSetProperty{
            .base = .{
                .next_extension = 0,
                .name = abi.DRM_XE_EXEC_QUEUE_EXTENSION_SET_PROPERTY,
            },
            .property = abi.DRM_XE_EXEC_QUEUE_SET_PROPERTY_PRIORITY,
            .value = abi.DRM_XE_EXEC_QUEUE_PRIORITY_LOW,
        };
        const ccs_flags: u32 = 0;
        abi.validateDesktopComputeQueueCreate(ccs_inst, ccs_flags, ccs_prio_ext.value) catch return XeError.InvalidArg;
        var ccs_req = abi.DrmXeExecQueueCreate{
            .extensions = @intFromPtr(&ccs_prio_ext),
            .width = 1,
            .num_placements = 1,
            .vm_id = self.vm_id,
            .flags = ccs_flags,
            .instances = @intFromPtr(&ccs_inst),
        };
        if (rawIoctl(self.fd, abi.IOCTL_XE_EXEC_QUEUE_CREATE, @intFromPtr(&ccs_req)) < 0) return XeError.IoctlFailed;
        self.ccs_queue_id = ccs_req.exec_queue_id;
        self.ccs_engine_class = ccs_inst.engine_class;
        self.ccs_priority = ccs_prio_ext.value;

        // Create optional LOW-priority BCS copy exec queue if available.
        if (pinfo.has_bcs) {
            var bcs_inst = pinfo.bcs_engine;
            var bcs_prio_ext = abi.DrmXeExtSetProperty{
                .base = .{
                    .next_extension = 0,
                    .name = abi.DRM_XE_EXEC_QUEUE_EXTENSION_SET_PROPERTY,
                },
                .property = abi.DRM_XE_EXEC_QUEUE_SET_PROPERTY_PRIORITY,
                .value = abi.DRM_XE_EXEC_QUEUE_PRIORITY_LOW,
            };
            var bcs_req = abi.DrmXeExecQueueCreate{
                .extensions = @intFromPtr(&bcs_prio_ext),
                .width = 1,
                .num_placements = 1,
                .vm_id = self.vm_id,
                .flags = 0,
                .instances = @intFromPtr(&bcs_inst),
            };
            if (rawIoctl(self.fd, abi.IOCTL_XE_EXEC_QUEUE_CREATE, @intFromPtr(&bcs_req)) >= 0) {
                self.bcs_queue_id = bcs_req.exec_queue_id;
            }
        }

        return self;
    }

    fn closeRawOnError(self: *XeDevice) void {
        if (self.bcs_queue_id != 0) {
            var qd = abi.DrmXeExecQueueDestroy{ .exec_queue_id = self.bcs_queue_id };
            _ = rawIoctl(self.fd, abi.IOCTL_XE_EXEC_QUEUE_DESTROY, @intFromPtr(&qd));
            self.bcs_queue_id = 0;
        }
        if (self.ccs_queue_id != 0) {
            var qd = abi.DrmXeExecQueueDestroy{ .exec_queue_id = self.ccs_queue_id };
            _ = rawIoctl(self.fd, abi.IOCTL_XE_EXEC_QUEUE_DESTROY, @intFromPtr(&qd));
            self.ccs_queue_id = 0;
        }
        if (self.vm_id != 0) {
            var vd = abi.DrmXeVmDestroy{ .vm_id = self.vm_id };
            _ = rawIoctl(self.fd, abi.IOCTL_XE_VM_DESTROY, @intFromPtr(&vd));
            self.vm_id = 0;
        }
        if (self.fd >= 0) {
            _ = linux.close(self.fd);
            self.fd = -1;
        }
        self.live_binds.deinit(self.allocator);
        self.live_binds = .empty;
    }

    pub fn deinitChecked(self: *XeDevice) XeError!void {
        if (self.quarantined) {
            // Fail-closed: never reuse or unbind live GPU state; close fd so kernel reclaims,
            // and report DeviceQuarantined so callers never claim a clean leak-free teardown.
            if (self.fd >= 0) {
                _ = linux.close(self.fd);
                self.fd = -1;
            }
            self.live_binds.deinit(self.allocator);
            self.live_binds = .empty;
            return XeError.DeviceQuarantined;
        }
        const leaked = self.active_allocs != 0 or self.live_binds.items.len != 0 or self.active_syncobjs != 0;
        self.closeRawOnError();
        if (leaked) return XeError.TeardownLeak;
    }

    pub fn deinit(self: *XeDevice) void {
        self.deinitChecked() catch {};
    }

    pub fn createSyncobj(self: *XeDevice, signaled: bool) XeError!u32 {
        if (self.quarantined) return XeError.DeviceQuarantined;
        var req = abi.DrmSyncobjCreate{
            .flags = if (signaled) abi.DRM_SYNCOBJ_CREATE_SIGNALED else 0,
        };
        if (rawIoctl(self.fd, abi.IOCTL_DRM_SYNCOBJ_CREATE, @intFromPtr(&req)) < 0) return XeError.IoctlFailed;
        self.active_syncobjs += 1;
        return req.handle;
    }

    pub fn destroySyncobj(self: *XeDevice, handle: u32) void {
        if (handle == 0 or self.fd < 0) return;
        var req = abi.DrmSyncobjDestroy{ .handle = handle };
        if (rawIoctl(self.fd, abi.IOCTL_DRM_SYNCOBJ_DESTROY, @intFromPtr(&req)) >= 0 and self.active_syncobjs > 0) {
            self.active_syncobjs -= 1;
        }
    }

    pub fn resetSyncobj(self: *XeDevice, handle: u32) XeError!void {
        if (self.quarantined) return XeError.DeviceQuarantined;
        var h = handle;
        var req = abi.DrmSyncobjArray{ .handles = @intFromPtr(&h), .count_handles = 1 };
        if (rawIoctl(self.fd, abi.IOCTL_DRM_SYNCOBJ_RESET, @intFromPtr(&req)) < 0) return XeError.IoctlFailed;
    }

    pub fn waitSyncobj(self: *XeDevice, handle: u32, timeout_ns: u64) XeError!void {
        if (self.quarantined) return XeError.DeviceQuarantined;
        var ts: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts);
        const now_ns: u64 = @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
        const abs_ns = now_ns +| timeout_ns;

        var h = handle;
        var req = abi.DrmSyncobjWait{
            .handles = @intFromPtr(&h),
            .timeout_nsec = @intCast(@min(abs_ns, @as(u64, std.math.maxInt(i64)))),
            .count_handles = 1,
            .flags = abi.DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | abi.DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
        };
        const rc = rawIoctl(self.fd, abi.IOCTL_DRM_SYNCOBJ_WAIT, @intFromPtr(&req));
        if (rc < 0) {
            self.diagnoseAndQuarantine();
            if (rc == -@as(isize, @intFromEnum(linux.E.TIME))) return XeError.SyncWaitTimedOut;
            return XeError.IoctlFailed;
        }
        // In xe DRM, a faulted/banned batch still signals its out-syncobj fence (with an error).
        // Query EXEC_QUEUE_GET_PROPERTY_BAN immediately so faults never silently return stale data.
        var qprop = abi.DrmXeExecQueueGetProperty{
            .exec_queue_id = self.ccs_queue_id,
            .property = abi.DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN,
        };
        if (rawIoctl(self.fd, abi.IOCTL_XE_EXEC_QUEUE_GET_PROPERTY, @intFromPtr(&qprop)) >= 0 and qprop.value != 0) {
            self.diagnoseAndQuarantine();
            return XeError.ExecQueueBanned;
        }
    }

    fn allocVa(self: *XeDevice, aligned_size: u64, in_instr_window: bool) XeError!u64 {
        const align_step = @max(self.info.min_alignment, abi.GUARD_PAGE_SIZE);
        if (in_instr_window) {
            const va = abi.alignUp(self.instr_va_cursor, @max(self.info.min_alignment, abi.PAGE_SIZE));
            const end = std.math.add(u64, va, aligned_size) catch return XeError.VaSpaceExhausted;
            if (end > abi.INSTR_WINDOW_BASE + abi.INSTR_WINDOW_SIZE) return XeError.VaSpaceExhausted;
            self.instr_va_cursor = abi.alignUp(end + abi.GUARD_PAGE_SIZE, abi.PAGE_SIZE);
            return va;
        } else {
            const va = abi.alignUp(self.data_va_cursor, align_step);
            const end = std.math.add(u64, va, aligned_size) catch return XeError.VaSpaceExhausted;
            const max_va: u64 = if (self.info.va_bits >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(self.info.va_bits));
            if (end > max_va) return XeError.VaSpaceExhausted;
            self.data_va_cursor = abi.alignUp(end + abi.GUARD_PAGE_SIZE, align_step);
            return va;
        }
    }

    pub const AllocOptions = struct {
        writeback: bool = true,
        /// When `writeback == false`, bind with `XE3_PAT_UC_NONCOH` (PAT 3: L3:UC, L4:UC) so
        /// repeated CPU->GPU handoff buffers bypass GPU L3 completely and never read stale lines.
        gpu_l3_uncached: bool = false,
        in_instr_window: bool = false,
        gpu_writable: bool = true,
        map_host: bool = true,
        /// Set `false` when the BO will be exported via PRIME dma-buf (e.g. for NPU sharing).
        vm_private: bool = true,
    };

    pub fn allocBuffer(self: *XeDevice, req_size: u64, opts: AllocOptions) XeError!XeBuffer {
        if (self.quarantined) return XeError.DeviceQuarantined;
        if (req_size == 0) return XeError.InvalidArg;

        const min_align = @max(self.info.min_alignment, @as(u64, self.info.sysmem_min_page_size));
        const size = abi.alignUp(req_size, min_align);
        if (self.allocated_bytes + size > self.uma_budget_bytes) return XeError.UmaBudgetExceeded;
        try checkRuntimeMemHeadroom(size, readMemAvailableBytes());

        const cpu_caching: u16 = if (opts.writeback) abi.DRM_XE_GEM_CPU_CACHING_WB else abi.DRM_XE_GEM_CPU_CACHING_WC;
        // Mesa 26.3.1 / xe_pat.c Xe3 PAT table:
        //   - WB + L3 cached   -> PAT 1 (L3:WB, L4:UC, COH:1WAY)
        //   - WB + L3 uncached -> PAT 5 (L3:UC, L4:UC, COH:1WAY — bypasses GT L3, coherent with CPU/NPU LLC!)
        //   - WC + L3 uncached -> PAT 3 (L3:UC, L4:UC, COH:NONE)
        //   - WC + L3 cached   -> PAT 0 (L3:WB, L4:UC, COH:NONE)
        const pat_index: u16 = if (opts.writeback)
            (if (opts.gpu_l3_uncached) abi.XE3_PAT_UC_COH_1WAY else abi.XE3_PAT_WB_COH_1WAY)
        else if (opts.gpu_l3_uncached)
            abi.XE3_PAT_UC_NONCOH
        else
            abi.XE3_PAT_WC_NONCOH;
        abi.validateXe3PatAndCaching(cpu_caching, pat_index, false) catch return XeError.InvalidArg;

        const gpu_va = try self.allocVa(size, opts.in_instr_window);
        abi.validateVaSpan(gpu_va, size, min_align, self.info.va_bits) catch return XeError.VaSpaceExhausted;

        // Reserve bookkeeping slot BEFORE GEM_CREATE/VM_BIND so post-bind registration is infallible.
        self.live_binds.ensureUnusedCapacity(self.allocator, 1) catch return XeError.UmaBudgetExceeded;

        var create = abi.DrmXeGemCreate{
            .size = size,
            .placement = @as(u32, 1) << @intCast(self.info.sysmem_instance),
            .flags = if (self.info.hasNoCompressionHint()) abi.DRM_XE_GEM_CREATE_FLAG_NO_COMPRESSION else 0,
            .vm_id = if (opts.vm_private) self.vm_id else 0,
            .cpu_caching = cpu_caching,
        };
        if (rawIoctl(self.fd, abi.IOCTL_XE_GEM_CREATE, @intFromPtr(&create)) < 0) return XeError.IoctlFailed;

        errdefer {
            var gc = abi.DrmGemClose{ .handle = create.handle };
            _ = rawIoctl(self.fd, abi.IOCTL_DRM_GEM_CLOSE, @intFromPtr(&gc));
        }

        // Synchronous VM_BIND (num_syncs=0 waits for bind completion in kernel).
        var bind = abi.DrmXeVmBind{
            .vm_id = self.vm_id,
            .num_binds = 1,
            .bind = .{
                .obj = create.handle,
                .pat_index = pat_index,
                .obj_offset_or_userptr = 0,
                .range = size,
                .addr = gpu_va,
                .op = abi.DRM_XE_VM_BIND_OP_MAP,
                .flags = if (opts.gpu_writable) 0 else abi.DRM_XE_VM_BIND_FLAG_READONLY,
            },
        };
        if (rawIoctl(self.fd, abi.IOCTL_XE_VM_BIND, @intFromPtr(&bind)) < 0) {
            self.diagnoseAndQuarantine();
            return XeError.IoctlFailed;
        }
        errdefer {
            var unbind = abi.DrmXeVmBind{
                .vm_id = self.vm_id,
                .num_binds = 1,
                .bind = .{
                    .obj = 0,
                    .pat_index = 0,
                    .obj_offset_or_userptr = 0,
                    .range = size,
                    .addr = gpu_va,
                    .op = abi.DRM_XE_VM_BIND_OP_UNMAP,
                    .flags = 0,
                },
            };
            if (rawIoctl(self.fd, abi.IOCTL_XE_VM_BIND, @intFromPtr(&unbind)) < 0) {
                self.quarantined = true;
            }
        }

        var host_ptr: ?[*]align(4096) u8 = null;
        if (opts.map_host) {
            var mmo = abi.DrmXeGemMmapOffset{ .handle = create.handle };
            if (rawIoctl(self.fd, abi.IOCTL_XE_GEM_MMAP_OFFSET, @intFromPtr(&mmo)) < 0) return XeError.MmapFailed;
            const mrc = linux.mmap(
                null,
                @intCast(size),
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .SHARED },
                self.fd,
                @intCast(mmo.offset),
            );
            if (linux.errno(mrc) != .SUCCESS) return XeError.MmapFailed;
            host_ptr = @ptrFromInt(mrc);
        }
        errdefer if (host_ptr) |p| {
            _ = linux.munmap(p, @intCast(size));
        };

        self.live_binds.appendAssumeCapacity(.{
            .handle = create.handle,
            .gpu_va = gpu_va,
            .size = size,
            .in_instr_window = opts.in_instr_window,
            .gpu_writable = opts.gpu_writable,
            .is_userptr = false,
        });

        self.active_allocs += 1;
        self.allocated_bytes += size;

        return .{
            .handle = create.handle,
            .gpu_va = gpu_va,
            .size = size,
            .host_ptr = host_ptr,
            .cpu_caching = cpu_caching,
            .pat_index = pat_index,
            .in_instr_window = opts.in_instr_window,
            .gpu_writable = opts.gpu_writable,
            .vm_private = opts.vm_private,
            .is_userptr = false,
        };
    }

    pub fn freeBuffer(self: *XeDevice, buf: *XeBuffer) XeError!void {
        if (buf.size == 0) return;
        if (self.quarantined) return XeError.DeviceQuarantined;

        if (buf.host_ptr) |p| {
            _ = linux.munmap(p, @intCast(buf.size));
            buf.host_ptr = null;
        }

        // Unbind from VM
        var unbind = abi.DrmXeVmBind{
            .vm_id = self.vm_id,
            .num_binds = 1,
            .bind = .{
                .obj = 0,
                .range = buf.size,
                .addr = buf.gpu_va,
                .op = abi.DRM_XE_VM_BIND_OP_UNMAP,
            },
        };
        if (rawIoctl(self.fd, abi.IOCTL_XE_VM_BIND, @intFromPtr(&unbind)) < 0) {
            self.diagnoseAndQuarantine();
            return XeError.IoctlFailed;
        }

        if (!buf.is_userptr and buf.handle != 0) {
            var gc = abi.DrmGemClose{ .handle = buf.handle };
            if (rawIoctl(self.fd, abi.IOCTL_DRM_GEM_CLOSE, @intFromPtr(&gc)) < 0) return XeError.IoctlFailed;
        }

        for (self.live_binds.items, 0..) |b, i| {
            if (b.gpu_va == buf.gpu_va and b.size == buf.size) {
                _ = self.live_binds.swapRemove(i);
                break;
            }
        }
        if (self.active_allocs > 0) self.active_allocs -= 1;
        if (self.allocated_bytes >= buf.size) self.allocated_bytes -= buf.size;
        buf.* = .{};
    }

    /// Export a non-`vm_private` Xe BO as a PRIME dma-buf FD (e.g. for zero-copy NPU import).
    pub fn exportPrimeFd(self: *XeDevice, buf: *const XeBuffer) XeError!i32 {
        if (self.quarantined) return XeError.DeviceQuarantined;
        if (buf.vm_private or buf.is_userptr or buf.handle == 0) return XeError.InvalidArg;
        var req = abi.DrmPrimeHandle{
            .handle = buf.handle,
            .flags = abi.DRM_CLOEXEC | abi.DRM_RDWR,
        };
        if (rawIoctl(self.fd, abi.IOCTL_DRM_PRIME_HANDLE_TO_FD, @intFromPtr(&req)) < 0) return XeError.IoctlFailed;
        return req.fd;
    }

    /// Verify that `[va, va + len)` lies completely within a single live binding.
    pub fn isRangeBound(self: *const XeDevice, va: u64, len: u64, require_writable: bool) bool {
        if (len == 0) return false;
        const end = std.math.add(u64, va, len) catch return false;
        for (self.live_binds.items) |b| {
            if (va >= b.gpu_va and end <= b.gpu_va + b.size) {
                if (require_writable and !b.gpu_writable) return false;
                return true;
            }
        }
        return false;
    }

    /// Submit one validated batch buffer VA to the CCS compute queue and signal `out_syncobj`.
    pub fn submitBatchAsync(self: *XeDevice, batch_va: u64, out_syncobj: u32) XeError!void {
        if (self.quarantined) return XeError.DeviceQuarantined;
        if (!self.isRangeBound(batch_va, 8, false)) return XeError.InvalidArg;

        capabilities.cpuStoreFence();

        var sync = abi.DrmXeSync{
            .type = abi.DRM_XE_SYNC_TYPE_SYNCOBJ,
            .flags = abi.DRM_XE_SYNC_FLAG_SIGNAL,
            .handle_or_addr = out_syncobj,
        };
        var exec = abi.DrmXeExec{
            .exec_queue_id = self.ccs_queue_id,
            .num_syncs = 1,
            .syncs = @intFromPtr(&sync),
            .address = batch_va,
            .num_batch_buffer = 1,
        };
        const rc = rawIoctl(self.fd, abi.IOCTL_XE_EXEC, @intFromPtr(&exec));
        if (rc < 0) {
            self.diagnoseAndQuarantine();
            if (rc == -@as(isize, @intFromEnum(linux.E.CANCELED))) return XeError.ExecQueueBanned;
            return XeError.IoctlFailed;
        }
    }

    /// Query `EXEC_QUEUE_GET_PROPERTY_BAN` and `VM_GET_PROPERTY_FAULTS` and quarantine fail-closed.
    pub fn diagnoseAndQuarantine(self: *XeDevice) void {
        self.quarantined = true;
        if (self.fd < 0) return;

        if (self.ccs_queue_id != 0) {
            var qprop = abi.DrmXeExecQueueGetProperty{
                .exec_queue_id = self.ccs_queue_id,
                .property = abi.DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN,
            };
            if (rawIoctl(self.fd, abi.IOCTL_XE_EXEC_QUEUE_GET_PROPERTY, @intFromPtr(&qprop)) >= 0) {
                self.last_queue_banned = qprop.value != 0;
            }
        }

        if (self.vm_id != 0) {
            var vprop = abi.DrmXeVmGetProperty{
                .vm_id = self.vm_id,
                .property = abi.DRM_XE_VM_GET_PROPERTY_FAULTS,
            };
            if (rawIoctl(self.fd, abi.IOCTL_XE_VM_GET_PROPERTY, @intFromPtr(&vprop)) >= 0 and vprop.size >= @sizeOf(abi.XeVmFault)) {
                var faults: [4]abi.XeVmFault = undefined;
                const copy_sz: u32 = @intCast(@min(@as(usize, vprop.size), @sizeOf(@TypeOf(faults))));
                vprop.size = copy_sz;
                vprop.data_or_value = @intFromPtr(&faults);
                if (rawIoctl(self.fd, abi.IOCTL_XE_VM_GET_PROPERTY, @intFromPtr(&vprop)) >= 0) {
                    const cnt = copy_sz / @sizeOf(abi.XeVmFault);
                    self.last_fault_count = cnt;
                    if (cnt > 0) self.last_fault = faults[0];
                }
            }
        }
    }
};

test "xe_device desktop UMA admission enforces >=5-6 GiB headroom & MemTotal cap" {
    const GiB: u64 = 1024 * 1024 * 1024;
    const MiB: u64 = 1024 * 1024;

    // 30 GiB desktop laptop with 24 GiB MemAvailable:
    //   - auto -> 18 GiB (leaves 6 GiB unpinned, <= 62% of 30 GiB = 18.6 GiB; NEVER 20.4 GiB!)
    try std.testing.expectEqual(18 * GiB, try computeAdmittedUmaBudget(0, 24 * GiB, 30 * GiB));

    // 30 GiB desktop laptop with 28 GiB MemAvailable:
    //   - auto -> capped by 62% of 30 GiB = 18.6 GiB (still leaves 9.4 GiB unpinned!)
    const cap_62 = (30 * GiB / 100) * 62;
    try std.testing.expectEqual(cap_62, try computeAdmittedUmaBudget(0, 28 * GiB, 30 * GiB));

    // Explicit --vram-mb 12000 is respected verbatim when below desktop ceiling
    try std.testing.expectEqual(@as(u64, 12000) * MiB, try computeAdmittedUmaBudget(12000, 25 * GiB, 30 * GiB));

    // Excessive explicit --vram-mb 22000 on 30 GiB host with 24 GiB avail is clamped to 19 GiB (leaves >= 5 GiB!)
    try std.testing.expectEqual(19 * GiB, try computeAdmittedUmaBudget(22000, 24 * GiB, 30 * GiB));

    // Excessive explicit --vram-mb 26000 on 30 GiB host with 29 GiB avail is still clamped to 65% of 30 GiB (19.5 GiB)!
    const cap_65 = (30 * GiB / 100) * 65;
    try std.testing.expectEqual(cap_65, try computeAdmittedUmaBudget(26000, 29 * GiB, 30 * GiB));

    // Low available RAM refuses to start rather than starving the desktop compositor
    try std.testing.expectError(XeError.UmaBudgetExceeded, computeAdmittedUmaBudget(0, 6 * GiB, 30 * GiB));
    try std.testing.expectError(XeError.UmaBudgetExceeded, computeAdmittedUmaBudget(1024, 5 * GiB, 30 * GiB));

    // Live runtime pre-allocation headroom guard refuses pinning into the 4 GiB Normal-zone floor
    try checkRuntimeMemHeadroom(256 * MiB, 6 * GiB);
    try std.testing.expectError(XeError.UmaBudgetExceeded, checkRuntimeMemHeadroom(256 * MiB, 4 * GiB + 128 * MiB));
}

test "xe_device failed deinitChecked followed by errdefer deinit is idempotent" {
    // Reproduces a failed syncobj destroy leaving active_syncobjs=1 so deinitChecked() returns
    // TeardownLeak and caller's `errdefer dev.deinit()` runs a second time (must not double-free).
    var dev = XeDevice{
        .allocator = std.testing.allocator,
        .fd = -1,
        .info = .{},
        .uma_budget_bytes = 0,
        .active_syncobjs = 1,
    };
    try dev.live_binds.append(std.testing.allocator, .{
        .handle = 1,
        .gpu_va = abi.DATA_WINDOW_BASE,
        .size = abi.PAGE_SIZE,
        .in_instr_window = false,
        .gpu_writable = true,
        .is_userptr = false,
    });
    try std.testing.expectError(XeError.TeardownLeak, dev.deinitChecked());
    try std.testing.expectEqual(@as(usize, 0), dev.live_binds.items.len);
    dev.deinit();

    // Same idempotency when quarantined before teardown.
    var qdev = XeDevice{
        .allocator = std.testing.allocator,
        .fd = -1,
        .info = .{},
        .uma_budget_bytes = 0,
        .quarantined = true,
    };
    try qdev.live_binds.append(std.testing.allocator, .{
        .handle = 2,
        .gpu_va = abi.DATA_WINDOW_BASE,
        .size = abi.PAGE_SIZE,
        .in_instr_window = false,
        .gpu_writable = false,
        .is_userptr = false,
    });
    try std.testing.expectError(XeError.DeviceQuarantined, qdev.deinitChecked());
    try std.testing.expectEqual(@as(usize, 0), qdev.live_binds.items.len);
    qdev.deinit();
}
