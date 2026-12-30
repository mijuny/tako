//! NVIDIA Resource Manager (RM) object lifecycle, versioned ABI profile selection,
//! dynamic class discovery, SM version query, USERMODE MMIO doorbell mapping,
//! VRAM budget queries, and checked reverse-order teardown.

const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi.zig");
const discovery = @import("discovery.zig");
const memory = @import("memory.zig");
const caps = @import("../capabilities.zig");

pub const RmError = error{
    RmAllocFailed,
    RmControlFailed,
    RmFreeFailed,
    RmMapFailed,
    RmUnmapFailed,
    UnsupportedDriverProfile,
    NoSupportedComputeClass,
    MissingRequiredChannelClasses,
    InvalidGpuNodePath,
    TeardownFailed,
};

pub const SelectedClasses = struct {
    compute: u32 = 0,
    copy: u32 = 0,
    gpfifo: u32 = 0,
    usermode: u32 = 0,
    qmd_version: u8 = 0,
    qmd_payload_bytes: u32 = 0,
    qmd_slot_bytes: u32 = 0,
};

pub const VramBudget = struct {
    ram_size_bytes: u64 = 0,
    heap_size_bytes: u64 = 0,
    heap_free_bytes: u64 = 0,
};

pub const RmSession = struct {
    ctl_fd: i32 = -1,
    dev_fd: i32 = -1,
    gpu: discovery.DiscoveredGpu = undefined,
    driver_version_buf: [64]u8 = .{0} ** 64,
    driver_version_len: usize = 0,
    profile: abi.RmDriverProfile = .v595,

    next_handle: u32 = 0xcafe0001,
    h_client: u32 = 0,
    h_device: u32 = 0,
    h_subdevice: u32 = 0,
    h_vaspace: u32 = 0,

    // Usermode MMIO doorbell page (mapped on subdevice via TURING/HOPPER_USERMODE_A).
    h_usermode: u32 = 0,
    usermode_mmio: ?[*]volatile u32 = null,
    usermode_mmap_len: u64 = 0,
    usermode_mmap_fd: i32 = -1,
    usermode_rm_linear_addr: u64 = 0,
    perf_boosted: bool = false,

    device_instance: u32 = 0,
    subdevice_instance: u32 = 0,
    sm_version: u32 = 0, // e.g. 0x0806 (SM 8.6), 0x0c00 (SM 12.0)
    uuid: [16]u8 = .{0} ** 16,
    uuid_ascii_buf: [64]u8 = .{0} ** 64,
    uuid_ascii_len: usize = 0,
    gpu_name_buf: [64]u8 = .{0} ** 64,
    gpu_name_len: usize = 0,

    classes: SelectedClasses = .{},
    total_class_count: u32 = 0,

    pub fn allocHandle(self: *RmSession) u32 {
        const h = self.next_handle;
        self.next_handle +%= 1;
        return h;
    }

    pub fn gpuName(self: *const RmSession) []const u8 {
        return self.gpu_name_buf[0..self.gpu_name_len];
    }

    pub fn uuidAscii(self: *const RmSession) []const u8 {
        return self.uuid_ascii_buf[0..self.uuid_ascii_len];
    }

    pub fn driverVersion(self: *const RmSession) []const u8 {
        return self.driver_version_buf[0..self.driver_version_len];
    }

    pub fn ringDoorbell(self: *const RmSession, work_submit_token: u32) void {
        const mmio = self.usermode_mmio.?;
        mmio[abi.NVC361_NOTIFY_CHANNEL_PENDING / 4] = work_submit_token;
    }

    pub fn init(self: *RmSession, selected: discovery.DiscoveredGpu) !void {
        self.* = .{ .gpu = selected };
        errdefer self.deinit();

        // 1. Open /dev/nvidiactl and select verified driver ABI profile.
        self.ctl_fd = try discovery.openDeviceRw("/dev/nvidiactl");
        self.driver_version_len = try discovery.queryDriverVersion(self.ctl_fd, &self.driver_version_buf);
        self.profile = abi.RmDriverProfile.fromVersionString(self.driverVersion()) orelse {
            std.debug.print("Unsupported NVIDIA kernel RM driver profile: {s} (supported: 595.xx, 615.xx, 620.xx)\n", .{self.driverVersion()});
            return RmError.UnsupportedDriverProfile;
        };

        // 2. Open ONLY /dev/nvidia<minor> for the selected GPU and attach its gpu_id.
        var path_buf: [32]u8 = undefined;
        const dev_path = std.fmt.bufPrintZ(&path_buf, "/dev/nvidia{d}", .{selected.minor_number}) catch return RmError.InvalidGpuNodePath;
        self.dev_fd = try discovery.openDeviceRw(dev_path);

        var reg_fd: i32 = self.ctl_fd;
        try discovery.ioctlRaw(self.dev_fd, abi.nvIowr(abi.NV_ESC_REGISTER_FD, i32), @intFromPtr(&reg_fd));

        var attach_gpu_id: u32 = selected.gpu_id;
        try discovery.ioctlRaw(self.ctl_fd, abi.nvIowr(abi.NV_ESC_ATTACH_GPUS_TO_FD, u32), @intFromPtr(&attach_gpu_id));

        // 3. Allocate RM root client (NV01_ROOT_CLIENT).
        self.h_client = try self.rmAlloc(0, 0, abi.NV01_ROOT_CLIENT, null);

        // 4. Query device instance and binary/ASCII GPU UUID.
        var id_info: abi.Nv0000CtrlGpuGetIdInfoV2Params = .{ .gpu_id = selected.gpu_id };
        try self.rmControl(self.h_client, abi.NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, &id_info);
        self.device_instance = id_info.device_instance;
        self.subdevice_instance = id_info.sub_device_instance;

        var uuid_bin: abi.Nv0000CtrlGpuGetUuidFromGpuIdParams = .{
            .gpu_id = selected.gpu_id,
            .flags = abi.NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID_FLAGS_FORMAT_BINARY |
                abi.NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID_FLAGS_TYPE_SHA1,
        };
        try self.rmControl(self.h_client, abi.NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID, &uuid_bin);
        @memcpy(&self.uuid, uuid_bin.gpu_uuid[0..16]);

        var uuid_str: abi.Nv0000CtrlGpuGetUuidFromGpuIdParams = .{
            .gpu_id = selected.gpu_id,
            .flags = abi.NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID_FLAGS_FORMAT_ASCII |
                abi.NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID_FLAGS_TYPE_SHA1,
        };
        try self.rmControl(self.h_client, abi.NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID, &uuid_str);
        const raw_len = @min(@as(usize, uuid_str.uuid_str_len), self.uuid_ascii_buf.len);
        const trimmed_len = std.mem.indexOfScalar(u8, uuid_str.gpu_uuid[0..raw_len], 0) orelse raw_len;
        @memcpy(self.uuid_ascii_buf[0..trimmed_len], uuid_str.gpu_uuid[0..trimmed_len]);
        self.uuid_ascii_len = trimmed_len;

        // 5. Allocate NV01_DEVICE_0 and NV20_SUBDEVICE_0.
        var dev_params: abi.Nv0080AllocParameters = .{
            .device_id = self.device_instance,
            .h_client_share = self.h_client,
        };
        self.h_device = try self.rmAlloc(self.h_client, self.h_client, abi.NV01_DEVICE_0, &dev_params);

        var sub_params: abi.Nv2080AllocParameters = .{
            .sub_device_id = self.subdevice_instance,
        };
        self.h_subdevice = try self.rmAlloc(self.h_client, self.h_device, abi.NV20_SUBDEVICE_0, &sub_params);

        // 6. Query GPU name, dynamic class list, and SM version (profile-selected GR_GET_INFO_V2).
        var name_params: abi.Nv2080CtrlGpuGetNameStringParams = .{};
        try self.rmControl(self.h_subdevice, abi.NV2080_CTRL_CMD_GPU_GET_NAME_STRING, &name_params);
        self.gpu_name_len = std.mem.indexOfScalar(u8, &name_params.gpu_name_string, 0) orelse name_params.gpu_name_string.len;
        @memcpy(self.gpu_name_buf[0..self.gpu_name_len], name_params.gpu_name_string[0..self.gpu_name_len]);

        var class_params: abi.Nv0080CtrlGpuGetClasslistV2Params = .{};
        try self.rmControl(self.h_device, abi.NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2, &class_params);
        self.total_class_count = class_params.num_classes;
        const n_cls: usize = @min(@as(usize, class_params.num_classes), class_params.class_list.len);
        self.classes = resolveClasses(class_params.class_list[0..n_cls]);
        if (self.classes.compute == 0) return RmError.NoSupportedComputeClass;
        if (self.classes.copy == 0 or self.classes.gpfifo == 0 or self.classes.usermode == 0) {
            return RmError.MissingRequiredChannelClasses;
        }

        self.sm_version = self.querySmVersion() catch 0;

        // 7. Allocate FERMI_VASPACE_A (UVM-owned GPU VASpace).
        var va_params: abi.NvVaspaceAllocationParameters = .{
            .index = abi.NV_VASPACE_ALLOCATION_INDEX_GPU_NEW,
            .flags = abi.NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING |
                abi.NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED,
            .va_size = 0,
            .big_page_size = 0,
            .va_base = 0,
        };
        self.h_vaspace = try self.rmAlloc(self.h_client, self.h_device, abi.FERMI_VASPACE_A, &va_params);

        // 8. Allocate & map USERMODE MMIO doorbell page (64 KiB on subdevice).
        self.h_usermode = try self.rmAlloc(self.h_client, self.h_subdevice, self.classes.usermode, null);
        const mmio_len: u64 = 64 * 1024;
        const mapped = try memory.mapCpuRm(self, self.h_usermode, mmio_len, true);
        self.usermode_mmio = @ptrCast(@alignCast(mapped.ptr));
        self.usermode_mmap_len = mmio_len;
        self.usermode_mmap_fd = mapped.fd;
        self.usermode_rm_linear_addr = mapped.rm_linear_addr;
    }

    /// Explicitly request CUDA high-priority max P-state boost (used by compute/benchmark paths, NOT read-only probe).
    pub fn enablePerfBoost(self: *RmSession) bool {
        if (self.perf_boosted or self.h_subdevice == 0) return self.perf_boosted;
        var boost: abi.Nv2080CtrlPerfBoostParams = .{
            .flags = abi.NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_YES |
                abi.NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_PRIORITY_HIGH |
                abi.NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_TO_MAX,
            .duration = abi.NV2080_CTRL_PERF_BOOST_DURATION_INFINITE,
        };
        if (self.rmControl(self.h_subdevice, abi.NV2080_CTRL_CMD_PERF_BOOST, &boost)) |_| {
            self.perf_boosted = true;
            return true;
        } else |_| {
            return false;
        }
    }

    fn querySmVersion(self: *const RmSession) !u32 {
        switch (self.profile) {
            .v595 => {
                var gr: abi.Nv2080CtrlGrGetInfoV2Params595 = .{ .gr_info_list_size = 1 };
                gr.gr_info_list[0] = .{ .index = abi.NV2080_CTRL_GR_INFO_INDEX_SM_VERSION };
                try self.rmControl(self.h_subdevice, abi.NV2080_CTRL_CMD_GR_GET_INFO_V2, &gr);
                return gr.gr_info_list[0].data;
            },
            .v615, .v620 => {
                var gr: abi.Nv2080CtrlGrGetInfoV2Params615 = .{ .gr_info_list_size = 1 };
                gr.gr_info_list[0] = .{ .index = abi.NV2080_CTRL_GR_INFO_INDEX_SM_VERSION };
                try self.rmControl(self.h_subdevice, abi.NV2080_CTRL_CMD_GR_GET_INFO_V2, &gr);
                return gr.gr_info_list[0].data;
            },
        }
    }

    /// Checked strict reverse-order teardown, safe after partial initialization.
    pub fn deinitChecked(self: *RmSession) !void {
        var had_err = false;
        if (self.perf_boosted and self.h_subdevice != 0) {
            var clear_boost: abi.Nv2080CtrlPerfBoostParams = .{
                .flags = abi.NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_YES | abi.NV2080_CTRL_PERF_BOOST_FLAGS_CMD_CLEAR,
                .duration = 0,
            };
            self.rmControl(self.h_subdevice, abi.NV2080_CTRL_CMD_PERF_BOOST, &clear_boost) catch {};
            self.perf_boosted = false;
        }
        if (self.usermode_mmio) |p| {
            const raw_p: [*]u8 = @ptrCast(@volatileCast(p));
            const rc = linux.munmap(raw_p, @intCast(self.usermode_mmap_len));
            if (linux.errno(rc) != .SUCCESS) had_err = true;
            self.usermode_mmio = null;
            memory.unmapCpuRmChecked(self, self.h_subdevice, self.h_usermode, self.usermode_rm_linear_addr) catch {
                had_err = true;
            };
        }
        discovery.closeFd(self.usermode_mmap_fd);
        self.usermode_mmap_fd = -1;
        if (self.h_usermode != 0) {
            self.rmFree(self.h_subdevice, self.h_usermode) catch {
                had_err = true;
            };
            self.h_usermode = 0;
        }
        if (self.h_vaspace != 0) {
            self.rmFree(self.h_device, self.h_vaspace) catch {
                had_err = true;
            };
            self.h_vaspace = 0;
        }
        if (self.h_subdevice != 0) {
            self.rmFree(self.h_device, self.h_subdevice) catch {
                had_err = true;
            };
            self.h_subdevice = 0;
        }
        if (self.h_device != 0) {
            self.rmFree(self.h_client, self.h_device) catch {
                had_err = true;
            };
            self.h_device = 0;
        }
        if (self.h_client != 0) {
            self.rmFree(self.h_client, self.h_client) catch {
                had_err = true;
            };
            self.h_client = 0;
        }
        discovery.closeFd(self.dev_fd);
        self.dev_fd = -1;
        discovery.closeFd(self.ctl_fd);
        self.ctl_fd = -1;
        if (had_err) return RmError.TeardownFailed;
    }

    pub fn deinit(self: *RmSession) void {
        self.deinitChecked() catch {};
    }

    pub fn rmAlloc(self: *RmSession, h_root: u32, h_parent: u32, h_class: u32, params_ptr: anytype) !u32 {
        return self.rmAllocOpt(h_root, h_parent, h_class, params_ptr, false);
    }

    pub fn rmAllocQuiet(self: *RmSession, h_root: u32, h_parent: u32, h_class: u32, params_ptr: anytype) !u32 {
        return self.rmAllocOpt(h_root, h_parent, h_class, params_ptr, true);
    }

    fn rmAllocOpt(self: *RmSession, h_root: u32, h_parent: u32, h_class: u32, params_ptr: anytype, quiet: bool) !u32 {
        const P = @TypeOf(params_ptr);
        const is_null = (P == @TypeOf(null));
        const h_new = if (h_class == abi.NV01_ROOT_CLIENT) 0 else self.allocHandle();
        var req: abi.Nvos21Parameters = .{
            .h_root = h_root,
            .h_object_parent = h_parent,
            .h_object_new = h_new,
            .h_class = h_class,
            .p_alloc_parms = if (is_null) 0 else @intFromPtr(params_ptr),
            .params_size = if (is_null) 0 else @sizeOf(@TypeOf(params_ptr.*)),
        };
        try discovery.ioctlRaw(self.ctl_fd, abi.nvIowr(abi.NV_ESC_RM_ALLOC, abi.Nvos21Parameters), @intFromPtr(&req));
        if (req.status != abi.NV_OK) {
            if (!quiet) {
                std.debug.print("RM_ALLOC(class=0x{x}, sz={d}) failed: 0x{x} ({s})\n", .{
                    h_class, req.params_size, req.status, abi.statusName(req.status),
                });
            }
            return RmError.RmAllocFailed;
        }
        return req.h_object_new;
    }

    pub fn rmFree(self: *RmSession, h_parent: u32, h_old: u32) !void {
        var req: abi.Nvos00Parameters = .{
            .h_root = self.h_client,
            .h_object_parent = h_parent,
            .h_object_old = h_old,
        };
        try discovery.ioctlRaw(self.ctl_fd, abi.nvIowr(abi.NV_ESC_RM_FREE, abi.Nvos00Parameters), @intFromPtr(&req));
        if (req.status != abi.NV_OK) {
            std.debug.print("RM_FREE(handle=0x{x}) failed: 0x{x} ({s})\n", .{ h_old, req.status, abi.statusName(req.status) });
            return RmError.RmFreeFailed;
        }
    }

    pub fn rmFreeQuiet(self: *RmSession, h_parent: u32, h_old: u32) void {
        if (self.ctl_fd < 0 or self.h_client == 0 or h_old == 0) return;
        self.rmFree(h_parent, h_old) catch {};
    }

    pub fn rmControl(self: *const RmSession, h_object: u32, cmd: u32, params_ptr: anytype) !void {
        var req: abi.Nvos54Parameters = .{
            .h_client = self.h_client,
            .h_object = h_object,
            .cmd = cmd,
            .flags = 0,
            .params = @intFromPtr(params_ptr),
            .params_size = @sizeOf(@TypeOf(params_ptr.*)),
        };
        try discovery.ioctlRaw(self.ctl_fd, abi.nvIowr(abi.NV_ESC_RM_CONTROL, abi.Nvos54Parameters), @intFromPtr(&req));
        if (req.status != abi.NV_OK) {
            std.debug.print("RM_CONTROL(cmd=0x{x}) failed: 0x{x} ({s})\n", .{ cmd, req.status, abi.statusName(req.status) });
            return RmError.RmControlFailed;
        }
    }

    pub fn queryVramBudget(self: *const RmSession) !VramBudget {
        var fb: abi.Nv2080CtrlFbGetInfoV2Params = .{ .fb_info_list_size = 3 };
        fb.fb_info_list[0] = .{ .index = abi.NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE };
        fb.fb_info_list[1] = .{ .index = abi.NV2080_CTRL_FB_INFO_INDEX_HEAP_SIZE };
        fb.fb_info_list[2] = .{ .index = abi.NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE };
        try self.rmControl(self.h_subdevice, abi.NV2080_CTRL_CMD_FB_GET_INFO_V2, &fb);
        return .{
            .ram_size_bytes = @as(u64, fb.fb_info_list[0].data) * 1024,
            .heap_size_bytes = @as(u64, fb.fb_info_list[1].data) * 1024,
            .heap_free_bytes = @as(u64, fb.fb_info_list[2].data) * 1024,
        };
    }

    pub fn populateCaps(self: *const RmSession, budget: VramBudget) caps.DeviceCaps {
        var c: caps.DeviceCaps = .{
            .backend = .nv_bare,
            .vendor = caps.Vendor.fromPciVendor(self.gpu.vendor_id),
            .pci = self.gpu.pci,
            .pci_device_id = self.gpu.device_id,
            .uuid = self.uuid,
            .has_uuid = true,
            .is_discrete = true,
            .vram_total_bytes = if (budget.ram_size_bytes > 0) budget.ram_size_bytes else self.gpu.fb_size_bytes,
            .vram_free_bytes = budget.heap_free_bytes,
            .min_page_size = 4096,
            .preferred_page_size = 2 * 1024 * 1024,
            .warp_size = 32,
            .has_fp16_mma = true,
            .has_bf16_mma = true,
            .ext = .{
                .sparse_va_mapping = true,
                .large_phys_pages = true,
                .dedicated_copy_queue = self.classes.copy != 0,
                .hardware_timeline_waits = true,
                .direct_usermode_doorbell = self.usermode_mmio != null,
                .hardware_timestamps = true,
            },
        };
        c.setName(self.gpuName());
        c.setDriver(self.driverVersion());

        // Classify compute ISA strictly from queried GR SM version (index 0x0c).
        // Note: RM reports consumer Blackwell GB202 as SM_VERSION_10_4 (0x0a04) or 12_00 (0x0c00).
        switch (self.sm_version) {
            0x0a04, 0x0c00, 0x0c01 => {
                c.isa = .nv_sm120;
                c.max_shared_mem_per_block = 100 * 1024;
                c.has_fp8_mma = true;
                c.has_nvfp4_mma = true;
                c.has_tma = true;
            },
            0x0809 => {
                c.isa = .nv_sm89;
                c.max_shared_mem_per_block = 100 * 1024;
                c.has_fp8_mma = true;
            },
            0x0806 => {
                c.isa = .nv_sm86;
                c.max_shared_mem_per_block = 100 * 1024;
            },
            else => {
                c.isa = .unknown;
            },
        }
        return c;
    }
};

fn hasClass(list: []const u32, target: u32) bool {
    for (list) |cls| {
        if (cls == target) return true;
    }
    return false;
}

fn pickFirst(list: []const u32, candidates: []const u32) u32 {
    for (candidates) |cand| {
        if (hasClass(list, cand)) return cand;
    }
    return 0;
}

pub fn resolveClasses(class_list: []const u32) SelectedClasses {
    const compute = pickFirst(class_list, &.{
        abi.BLACKWELL_COMPUTE_B,
        abi.BLACKWELL_COMPUTE_A,
        abi.HOPPER_COMPUTE_A,
        abi.ADA_COMPUTE_A,
        abi.AMPERE_COMPUTE_B,
        abi.AMPERE_COMPUTE_A,
    });
    const copy = pickFirst(class_list, &.{
        abi.BLACKWELL_DMA_COPY_B,
        abi.BLACKWELL_DMA_COPY_A,
        abi.HOPPER_DMA_COPY_A,
        abi.AMPERE_DMA_COPY_B,
        abi.AMPERE_DMA_COPY_A,
    });
    const gpfifo = pickFirst(class_list, &.{
        abi.BLACKWELL_CHANNEL_GPFIFO_A,
        abi.HOPPER_CHANNEL_GPFIFO_A,
        abi.AMPERE_CHANNEL_GPFIFO_A,
    });
    const usermode = pickFirst(class_list, &.{
        abi.HOPPER_USERMODE_A,
        abi.TURING_USERMODE_A,
    });

    const is_qmd5 = compute >= abi.BLACKWELL_COMPUTE_A;
    return .{
        .compute = compute,
        .copy = copy,
        .gpfifo = gpfifo,
        .usermode = usermode,
        .qmd_version = if (compute == 0) 0 else if (is_qmd5) 5 else 3,
        .qmd_payload_bytes = if (compute == 0) 0 else if (is_qmd5) 384 else 256,
        .qmd_slot_bytes = if (compute == 0) 0 else if (is_qmd5) 512 else 256,
    };
}

test "resolveClasses selects Ampere and Blackwell classes independently of driver profile" {
    const amp_list = [_]u32{ abi.AMPERE_COMPUTE_B, abi.AMPERE_DMA_COPY_B, abi.AMPERE_CHANNEL_GPFIFO_A, abi.TURING_USERMODE_A };
    const amp = resolveClasses(&amp_list);
    try std.testing.expectEqual(@as(u8, 3), amp.qmd_version);
    try std.testing.expectEqual(@as(u32, 256), amp.qmd_payload_bytes);

    const bw_list = [_]u32{ abi.BLACKWELL_COMPUTE_B, abi.BLACKWELL_DMA_COPY_B, abi.BLACKWELL_CHANNEL_GPFIFO_A, abi.HOPPER_USERMODE_A };
    const bw = resolveClasses(&bw_list);
    try std.testing.expectEqual(@as(u8, 5), bw.qmd_version);
    try std.testing.expectEqual(@as(u32, 384), bw.qmd_payload_bytes);
    try std.testing.expectEqual(@as(u32, 512), bw.qmd_slot_bytes);
}
