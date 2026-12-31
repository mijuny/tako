//! Zero-Libc Bare-Metal OpenAI + Ollama HTTP/SSE/NDJSON Server (`tako serve`).
//!
//! Uses direct Linux syscalls (`std.os.linux`) so the `tako` binary stays 100% static
//! (zero libc, zero libvulkan.so, zero libcuda.so/libcudart.so).
//!
//! Endpoints:
//!   - GET  /health
//!   - GET  /v1/models
//!   - POST /v1/chat/completions   (streaming SSE + non-streaming, reasoning_content + tool_calls)
//!   - POST /v1/completions        (streaming SSE + non-streaming)
//!   - GET  /api/tags, /api/ps, /api/version, POST /api/show
//!   - POST /api/chat, /api/generate (Ollama NDJSON streaming + non-streaming + format:json)

const std = @import("std");
const linux = std.os.linux;
const hal = @import("hal/nv/device.zig");
const amd_kfd = @import("hal/amd/kfd.zig");
const amd_topo = @import("hal/amd/topology.zig");
const agx_dev = @import("hal/apple/agx_device.zig");
const xe_dev = @import("hal/intel/xe_device.zig");
const qwen4 = @import("models/qwen4_nv.zig");
const qwen4_amd = @import("models/qwen4_amd.zig");
const mistral5 = @import("models/mistral5_nv.zig");
const mistral5_agx = @import("models/mistral5_agx.zig");
const qwen4_agx = @import("models/qwen4_agx.zig");
const qwen4_xe = @import("models/qwen4_xe.zig");
const mistral5_xe = @import("models/mistral5_xe.zig");
const tok_mod = @import("tokenizer.zig");
const http = @import("server/http.zig");
const cache = @import("server/cache.zig");
const engine_mod = @import("server/engine.zig");
const response = @import("server/response.zig");
const inference = @import("server/inference.zig");
const cli_args = @import("cli_args.zig");

const g_stop_requested = &http.g_stop_requested;
const installSignalHandlers = http.installSignalHandlers;
const nowNs = http.nowNs;
const unixSec = http.unixSec;
const closeFd = http.closeFd;
const ZeroingAllocator = http.ZeroingAllocator;
const AuthStore = http.AuthStore;
const computeModelDigest = http.computeModelDigest;
const bindAndListen = http.bindAndListen;
const configureClientSocket = http.configureClientSocket;
const sendHttpResponse = http.sendHttpResponse;
const sendJsonError = http.sendJsonError;
const isExactJsonMediaType = http.isExactJsonMediaType;
const isLoopbackBindHost = http.isLoopbackBindHost;
const isAllowedHostHeader = http.isAllowedHostHeader;
const readHttpRequest = http.readHttpRequest;
const OwnerId = http.OwnerId;

const PrefixCache = cache.PrefixCache;
const ServeEngine = engine_mod.ServeEngine;

pub const BackendKind = enum {
    auto,
    nv,
    amd,
    agx,
    xe,
};

pub const ServeConfig = struct {
    model_dir: []const u8,
    model_name: []const u8 = "qwen4-35b-a3b",
    model_aliases: []const []const u8 = &.{},
    backend: BackendKind = .auto,
    gpu_selector: ?[]const u8 = null,
    vram_budget_mb: u64 = 0,
    cache_path: ?[]const u8 = null,
    hybrid_moe: bool = false,
    cpu_threads: usize = 0,
    enable_dma_promote: bool = true,
    fp8_dense: bool = true,
    amd_layer_slice: bool = false,
    ane_prefill: bool = false,
    npu_prefill: bool = true,
    host: []const u8 = "127.0.0.1",
    port: u16 = 8098,
    max_ctx: u32 = 32768,
    default_temp: f32 = 0.6,
    default_top_p: f32 = 0.95,
    default_top_k: u32 = 20,
    default_max_tokens: u32 = 8192,
    default_thinking_budget: ?u32 = null,
    use_mtp: bool = true,
    kv_q8: bool = true,
    enable_prefix_cache: bool = true,
    prefix_cache_mb: usize = PrefixCache.MAX_CACHE_BYTES / (1024 * 1024),
    prefix_cache_mb_explicit: bool = false,
    kv_archive_slots: usize = qwen4.kv_archive.DEFAULT_SLOTS,
    api_key: ?[]const u8 = null,
    api_keys_file: ?[]const u8 = null,
    cors_origin: ?[]const u8 = null,
    allow_unauthenticated: bool = false,
    exit_on_fault: bool = true,
    io_timeout_sec: u32 = 30,
    max_body_bytes: usize = 16 * 1024 * 1024,
};

const ServerState = struct {
    allocator: std.mem.Allocator,
    cfg: ServeConfig,
    engine: ServeEngine,
    backend_name: []const u8,
    dev_name: []const u8,
    dev_isa: []const u8,
    tok: *const tok_mod.Tokenizer,
    auth: AuthStore,
    prefix_cache: PrefixCache,
    model_digest: [64]u8,
    started_at: i64,
    req_counter: u64 = 0,
    last_owner: ?OwnerId = null,
    unhealthy: bool = false,
    last_tok_s: f64 = 0.0,
    last_prompt_tokens: usize = 0,
    last_cached_tokens: usize = 0,

    fn init(
        allocator: std.mem.Allocator,
        cfg: ServeConfig,
        engine: ServeEngine,
        backend_name: []const u8,
        dev_name: []const u8,
        dev_isa: []const u8,
        tok: *const tok_mod.Tokenizer,
        auth: AuthStore,
    ) ServerState {
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .engine = engine,
            .backend_name = backend_name,
            .dev_name = dev_name,
            .dev_isa = dev_isa,
            .tok = tok,
            .auth = auth,
            .prefix_cache = PrefixCache.initWithBudget(allocator, cfg.prefix_cache_mb * 1024 * 1024),
            .model_digest = computeModelDigest(allocator, cfg.model_dir),
            .started_at = unixSec(),
        };
    }
};

fn sendHealthResponse(st: *const ServerState, fd: i32) void {
    response.sendHealthResponse(fd, .{
        .healthy = !st.unhealthy and !st.engine.isDeviceFaulted() and !st.engine.isPoisoned(),
        .backend_name = st.backend_name,
        .dev_name = st.dev_name,
        .dev_isa = st.dev_isa,
        .model_name = st.cfg.model_name,
        .family = st.engine.family(),
        .kv_q8 = st.engine.kvQ8(),
        .mtp = st.cfg.use_mtp and st.engine.hasMtp(),
        .max_ctx = st.engine.maxCtx(),
        .last_tok_s = st.last_tok_s,
        .last_prompt_tokens = st.last_prompt_tokens,
        .last_cached_tokens = st.last_cached_tokens,
        .amd_layer_slice = st.cfg.amd_layer_slice,
        .hybrid_moe = st.cfg.hybrid_moe,
        .ane_prefill_requested = st.cfg.ane_prefill,
        .ane_prefill_active = st.engine.anePrefillActive(),
        .cors_origin = st.cfg.cors_origin,
    });
}

fn sendOpenAiModelsResponse(st: *const ServerState, fd: i32) void {
    response.sendOpenAiModelsResponse(st.allocator, fd, st.cfg.model_name, st.cfg.model_aliases, st.started_at, st.engine.family(), st.cfg.cors_origin);
}

fn sendOllamaModelsResponse(st: *const ServerState, fd: i32, is_ps: bool) void {
    response.sendOllamaModelsResponse(
        st.allocator,
        fd,
        st.cfg.model_name,
        st.cfg.model_aliases,
        &st.model_digest,
        st.engine.storeTotalBytes(),
        st.engine.storeVramBytes(),
        st.started_at,
        st.engine.family(),
        is_ps,
        st.cfg.cors_origin,
    );
}

fn handleClient(st: *ServerState, fd: i32) void {
    defer closeFd(fd);
    configureClientSocket(fd, st.cfg.io_timeout_sec);

    var req_zero = ZeroingAllocator{ .child = st.allocator };
    const req_alloc = req_zero.allocator();
    var req = readHttpRequest(req_alloc, fd, st.cfg.max_body_bytes) catch |err| {
        switch (err) {
            error.ConnectionClosed, error.ServerStopping => {},
            error.RequestTooLarge, error.HeadersTooLarge => sendJsonError(fd, req_alloc, "413 Payload Too Large", "Request exceeds size limit", st.cfg.cors_origin),
            else => sendJsonError(fd, req_alloc, "400 Bad Request", "Malformed HTTP request", st.cfg.cors_origin),
        }
        return;
    };
    defer req.deinit(req_alloc);

    if (req.host_header == null) {
        sendJsonError(fd, req_alloc, "400 Bad Request", "Missing Host header", st.cfg.cors_origin);
        return;
    }
    if (!isAllowedHostHeader(req.host_header, st.cfg.host, st.cfg.port)) {
        sendJsonError(fd, req_alloc, "403 Forbidden", "Disallowed Host header", st.cfg.cors_origin);
        return;
    }

    if (std.mem.eql(u8, req.method, "OPTIONS")) {
        // Never reflect wildcard CORS unless --cors-origin was explicitly configured!
        sendHttpResponse(fd, "204 No Content", "text/plain", "", st.cfg.cors_origin);
        return;
    }
    if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/health") or std.mem.eql(u8, req.path, "/"))) {
        sendHealthResponse(st, fd);
        return;
    }
    const owner = st.auth.authenticate(req.auth_token) orelse {
        sendJsonError(fd, req_alloc, "401 Unauthorized", "Invalid or missing API key", st.cfg.cors_origin);
        return;
    };

    if (std.mem.eql(u8, req.method, "GET")) {
        if (std.mem.eql(u8, req.path, "/v1/models")) {
            sendOpenAiModelsResponse(st, fd);
            return;
        }
        if (std.mem.eql(u8, req.path, "/api/tags")) {
            sendOllamaModelsResponse(st, fd, false);
            return;
        }
        if (std.mem.eql(u8, req.path, "/api/ps")) {
            sendOllamaModelsResponse(st, fd, true);
            return;
        }
        if (std.mem.eql(u8, req.path, "/api/version")) {
            sendHttpResponse(fd, "200 OK", "application/json", "{\"version\":\"0.8.1-tako\"}", st.cfg.cors_origin);
            return;
        }
    } else if (std.mem.eql(u8, req.method, "POST")) {
        if (!isExactJsonMediaType(req.content_type)) {
            sendJsonError(fd, req_alloc, "415 Unsupported Media Type", "Content-Type must be application/json", st.cfg.cors_origin);
            return;
        }
        if (std.mem.eql(u8, req.path, "/v1/chat/completions")) {
            inference.handleInferenceRequest(st, fd, req.body, .openai_chat, owner, req.session_key);
            return;
        }
        if (std.mem.eql(u8, req.path, "/v1/completions")) {
            inference.handleInferenceRequest(st, fd, req.body, .openai_completions, owner, req.session_key);
            return;
        }
        if (std.mem.eql(u8, req.path, "/api/chat")) {
            inference.handleInferenceRequest(st, fd, req.body, .ollama_chat, owner, req.session_key);
            return;
        }
        if (std.mem.eql(u8, req.path, "/api/generate")) {
            inference.handleInferenceRequest(st, fd, req.body, .ollama_generate, owner, req.session_key);
            return;
        }
        if (std.mem.eql(u8, req.path, "/api/show")) {
            response.sendOllamaShowResponse(fd, st.engine.family(), st.cfg.cors_origin);
            return;
        }
    }

    sendJsonError(fd, st.allocator, "404 Not Found", "Unknown endpoint", st.cfg.cors_origin);
}

fn runServeLoop(state: *ServerState, listen_fd: i32) void {
    while (!g_stop_requested.load(.acquire)) {
        var pfd = [_]linux.pollfd{.{
            .fd = listen_fd,
            .events = linux.POLL.IN,
            .revents = 0,
        }};
        const prc = linux.poll(&pfd, 1, 200);
        const perr = linux.errno(prc);
        if (perr == .INTR or prc == 0) continue;
        if (perr != .SUCCESS) break;

        if ((pfd[0].revents & linux.POLL.IN) != 0) {
            var sa: linux.sockaddr.storage = undefined;
            var sa_len: linux.socklen_t = @sizeOf(linux.sockaddr.storage);
            const arc = linux.accept4(listen_fd, @ptrCast(&sa), &sa_len, linux.SOCK.CLOEXEC);
            if (linux.errno(arc) == .SUCCESS) {
                handleClient(state, @intCast(arc));
            }
        }
    }
}

fn resolveBackend(req: BackendKind, gpu_selector: ?[]const u8) !BackendKind {
    if (req != .auto) return req;
    // If an explicit PCI DBDF selector was provided, match it across both NVIDIA and AMD first!
    if (gpu_selector) |sel| {
        if (std.mem.indexOfScalar(u8, sel, ':') != null) {
            if (hal.nv_discovery.discover()) |nv_disc| {
                if (nv_disc.selectGpu(sel)) |_| return .nv else |_| {}
            } else |_| {}
            const amd_disc = amd_topo.discover();
            for (amd_disc.gpuSlice()) |g| {
                var bdf_buf: [16]u8 = undefined;
                const bdf_s = std.fmt.bufPrint(&bdf_buf, "{x:0>4}:{x:0>2}:{x:0>2}.{d}", .{
                    g.pci.domain, g.pci.bus, g.pci.device, g.pci.function,
                }) catch continue;
                if (std.ascii.eqlIgnoreCase(bdf_s, sel)) return .amd;
            }
            if (xe_dev.probe(sel)) |_| return .xe else |_| {}
            return error.GpuNotFound;
        }
    }
    if (hal.nv_discovery.discover()) |nv_disc| {
        if (nv_disc.gpu_count > 0) return .nv;
    } else |_| {}
    const amd_disc = amd_topo.discover();
    if (amd_disc.gpu_count > 0) return .amd;
    if (agx_dev.findAsahiNode(null)) |_| {
        return .agx;
    } else |_| {}
    if (xe_dev.probe(gpu_selector)) |_| {
        return .xe;
    } else |_| {}
    return error.NoSupportedGpuFound;
}

/// Apple AGX (G13X, Asahi `drm_asahi`) Qwen4-35B-A3B serve path. Shares every self-contained-snapshot
/// server feature with Mistral 5 AGX (multi-slot PrefixCache, LCP/penultimate/turn-end checkpoints,
/// ThinkingBudget, MTP S=2, ane_chunks/mtp_acc telemetry); on UMA the PrefixCache *is* the session
/// archive, so the discrete-GPU kv_archive is intentionally not used.
fn runServerAgxQwen4(allocator: std.mem.Allocator, cfg: ServeConfig, auth: AuthStore, tk: *tok_mod.Tokenizer) !void {
    var q_cfg = cfg;
    if (q_cfg.max_ctx > qwen4_agx.MAX_SUPPORTED_CTX) q_cfg.max_ctx = qwen4_agx.MAX_SUPPORTED_CTX;

    var dev = try agx_dev.AgxDevice.init(allocator, .{
        .render_node = q_cfg.gpu_selector,
        .uma_mb = q_cfg.vram_budget_mb,
    });
    errdefer dev.deinit();

    const t_load0 = nowNs();
    var model = try qwen4_agx.Qwen4Agx.init(allocator, &dev, q_cfg.model_dir, .{
        .max_ctx = q_cfg.max_ctx,
        .load_mtp = q_cfg.use_mtp,
        .enable_ane_prefill = q_cfg.ane_prefill,
    });
    var model_cleaned = false;
    errdefer if (!model_cleaned) model.deinit();
    try model.warmupGraphs();
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;

    const listen_fd = try bindAndListen(q_cfg.host, q_cfg.port);
    defer closeFd(listen_fd);

    var state = ServerState.init(allocator, q_cfg, .{ .q4_agx = &model }, "tako-agx", dev.probe.path(), @tagName(dev.chip), tk, auth);
    defer state.prefix_cache.deinit();

    std.debug.print(
        "tako serve listening on http://{s}:{d} | backend=tako-agx | model={s} (qwen4) | device={s} ({s}, cores={d}) | max_ctx={d} | cache={d}MiB | mtp={} | ane_prefill={} | load={d:.2}s | UMA={d} MiB\n",
        .{
            q_cfg.host,
            q_cfg.port,
            q_cfg.model_name,
            dev.probe.path(),
            @tagName(dev.chip),
            dev.probe.params.activeCoreCount(),
            q_cfg.max_ctx,
            q_cfg.prefix_cache_mb,
            model.mtp != null,
            model.isAnePrefillActive(),
            load_s,
            dev.uma_allocated_bytes / (1024 * 1024),
        },
    );

    runServeLoop(&state, listen_fd);
    std.debug.print("\ntako serve (agx qwen4) shutting down (unhealthy={})...\n", .{state.unhealthy});
    state.prefix_cache.clear();
    if (state.unhealthy or model.isDeviceFaulted()) {
        std.debug.print("tako serve exiting non-zero after AGX fault (quarantined)\n", .{});
        model_cleaned = true;
        return error.DeviceFaulted;
    }
    try model.scrubSessionMemoryChecked();
    model_cleaned = true;
    try model.deinitChecked();
    try dev.deinitChecked();
    std.debug.print("tako serve (agx qwen4) teardown complete (active_allocs=0, live_binds=0)\n", .{});
}

/// Intel Xe3 (`xe` DRM, Arc B390 / Panther Lake) Qwen4-35B-A3B serve path.
/// Shares self-contained UMA PrefixCache semantics with AGX Qwen4 (bounded to
/// 256 MiB by default on desktop laptops unless `--prefix-cache-mb` is set).
fn runServerXeQwen4(allocator: std.mem.Allocator, cfg: ServeConfig, auth: AuthStore, tk: *tok_mod.Tokenizer) !void {
    var q_cfg = cfg;
    if (q_cfg.max_ctx > qwen4_xe.MAX_SUPPORTED_CTX) q_cfg.max_ctx = qwen4_xe.MAX_SUPPORTED_CTX;
    if (!q_cfg.prefix_cache_mb_explicit and q_cfg.prefix_cache_mb > 256) q_cfg.prefix_cache_mb = 256;

    var dev = try xe_dev.XeDevice.open(allocator, q_cfg.gpu_selector, q_cfg.vram_budget_mb);
    errdefer dev.deinit();

    const t_load0 = nowNs();
    var model = try qwen4_xe.Qwen4Xe.init(allocator, &dev, q_cfg.model_dir, .{
        .max_ctx = q_cfg.max_ctx,
        .load_mtp = q_cfg.use_mtp,
        .enable_npu_prefill = q_cfg.npu_prefill,
    });
    var model_cleaned = false;
    errdefer if (!model_cleaned) model.deinit();
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;

    const listen_fd = try bindAndListen(q_cfg.host, q_cfg.port);
    defer closeFd(listen_fd);

    var isa_buf: [32]u8 = undefined;
    const isa_s = std.fmt.bufPrint(&isa_buf, "xe3_ip{d}.{d:0>2}.{d}", .{
        dev.info.ip_ver_major,
        dev.info.ip_ver_minor,
        dev.info.ip_ver_rev,
    }) catch "xe3";

    var state = ServerState.init(allocator, q_cfg, .{ .q4_xe = &model }, "tako-xe", dev.info.pciDbdf(), isa_s, tk, auth);
    defer state.prefix_cache.deinit();

    std.debug.print(
        "tako serve listening on http://{s}:{d} | backend=tako-xe | model={s} (qwen4) | device={s} ({s}, {d} EUs, engine=CCS prio=LOW) | mode={s} ({d}/{d} hot) | max_ctx={d} | cache={d}MiB | mtp={} | npu_prefill={} | load={d:.2}s | UMA={d}/{d} MiB\n",
        .{
            q_cfg.host,
            q_cfg.port,
            q_cfg.model_name,
            dev.info.pciDbdf(),
            isa_s,
            dev.info.totalSimd16Eus(),
            if (model.wstore.isFullUma()) "Full-UMA" else "Hybrid-NVMe",
            model.wstore.num_hot_layers,
            qwen4_xe.NUM_LAYERS,
            q_cfg.max_ctx,
            q_cfg.prefix_cache_mb,
            model.mtp != null,
            model.isNpuPrefillActive(),
            load_s,
            dev.allocated_bytes / (1024 * 1024),
            dev.uma_budget_bytes / (1024 * 1024),
        },
    );

    runServeLoop(&state, listen_fd);
    std.debug.print("\ntako serve (xe qwen4) shutting down (unhealthy={})...\n", .{state.unhealthy});
    state.prefix_cache.clear();
    if (state.unhealthy or model.isDeviceFaulted()) {
        std.debug.print("tako serve exiting non-zero after Xe3 fault (quarantined)\n", .{});
        model_cleaned = true;
        return error.DeviceFaulted;
    }
    try model.scrubSessionMemoryChecked();
    model_cleaned = true;
    try model.deinitChecked();
    try dev.deinitChecked();
    std.debug.print("tako serve (xe qwen4) teardown complete (active_allocs=0, live_binds=0, active_syncobjs=0)\n", .{});
}

/// Intel Xe3 (`xe` DRM, Arc B390 / Panther Lake) Mistral 5 Nano 95B-A7B serve path.
/// Automatically uses Full-UMA when admitted UMA >= 54 GiB, or Desktop-Safe NVMe-tiered
/// (`NvmeExpertTier` + `.tako` Layout 2) on 32 GiB laptops via `--cache <path>`.
fn runServerXeMistral5(allocator: std.mem.Allocator, cfg: ServeConfig, auth: AuthStore, tk: *tok_mod.Tokenizer) !void {
    var m5_cfg = cfg;
    if (std.mem.eql(u8, m5_cfg.model_name, "qwen4-35b-a3b")) m5_cfg.model_name = "mistral5-nano-95b-a7b";
    if (m5_cfg.max_ctx > mistral5_xe.MAX_SUPPORTED_CTX) m5_cfg.max_ctx = mistral5_xe.MAX_SUPPORTED_CTX;
    if (!m5_cfg.prefix_cache_mb_explicit and m5_cfg.prefix_cache_mb > 256) m5_cfg.prefix_cache_mb = 256;

    var dev = try xe_dev.XeDevice.open(allocator, m5_cfg.gpu_selector, m5_cfg.vram_budget_mb);
    errdefer dev.deinit();

    const t_load0 = nowNs();
    var model = try mistral5_xe.Mistral5Xe.init(allocator, &dev, m5_cfg.model_dir, .{
        .max_ctx = m5_cfg.max_ctx,
        .fp8_dense = m5_cfg.fp8_dense,
        .use_mtp = m5_cfg.use_mtp,
        .tako_cache_path = m5_cfg.cache_path,
    });
    var model_cleaned = false;
    errdefer if (!model_cleaned) model.deinit();
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;

    const listen_fd = try bindAndListen(m5_cfg.host, m5_cfg.port);
    defer closeFd(listen_fd);

    var isa_buf: [32]u8 = undefined;
    const isa_s = std.fmt.bufPrint(&isa_buf, "xe3_ip{d}.{d:0>2}.{d}", .{
        dev.info.ip_ver_major,
        dev.info.ip_ver_minor,
        dev.info.ip_ver_rev,
    }) catch "xe3";

    var state = ServerState.init(allocator, m5_cfg, .{ .m5_xe = &model }, "tako-xe", dev.info.pciDbdf(), isa_s, tk, auth);
    defer state.prefix_cache.deinit();

    std.debug.print(
        "tako serve listening on http://{s}:{d} | backend=tako-xe | model={s} (mistral5) | device={s} ({s}, {d} EUs, engine=CCS prio=LOW) | mode={s} | max_ctx={d} | cache={d}MiB | mtp={} | load={d:.2}s | UMA={d}/{d} MiB\n",
        .{
            m5_cfg.host,
            m5_cfg.port,
            m5_cfg.model_name,
            dev.info.pciDbdf(),
            isa_s,
            dev.info.totalSimd16Eus(),
            if (model.wstore.isFullUma()) "Full-UMA" else "NVMe-Tiered",
            m5_cfg.max_ctx,
            m5_cfg.prefix_cache_mb,
            model.mtp != null,
            load_s,
            dev.allocated_bytes / (1024 * 1024),
            dev.uma_budget_bytes / (1024 * 1024),
        },
    );

    runServeLoop(&state, listen_fd);
    std.debug.print("\ntako serve (xe mistral5) shutting down (unhealthy={})...\n", .{state.unhealthy});
    state.prefix_cache.clear();
    if (state.unhealthy or model.isDeviceFaulted()) {
        std.debug.print("tako serve exiting non-zero after Xe3 fault (quarantined)\n", .{});
        model_cleaned = true;
        return error.DeviceFaulted;
    }
    try model.scrubSessionMemoryChecked();
    model_cleaned = true;
    try model.deinitChecked();
    try dev.deinitChecked();
    std.debug.print("tako serve (xe mistral5) teardown complete (active_allocs=0, live_binds=0, active_syncobjs=0)\n", .{});
}

pub fn runServer(allocator: std.mem.Allocator, cfg: ServeConfig) !void {
    installSignalHandlers();

    var auth = try AuthStore.init(allocator, cfg.api_key, cfg.api_keys_file);
    defer auth.deinit(allocator);

    // Refuse non-loopback binds without authentication unless explicitly opted in!
    if (!isLoopbackBindHost(cfg.host) and !auth.require_auth and !cfg.allow_unauthenticated) {
        std.debug.print("Refusing to bind non-loopback host '{s}' without --api-key/--api-keys-file (pass --allow-unauthenticated to override)\n", .{cfg.host});
        return error.NonLoopbackRequiresAuth;
    }

    const chosen = try resolveBackend(cfg.backend, cfg.gpu_selector);
    if (chosen == .amd and !cfg.kv_q8) {
        std.debug.print("AMD backend currently supports --kv-q8 only (rejecting --kv-bf16)\n", .{});
        return error.UnsupportedBackendOption;
    }
    if (chosen == .amd and (cfg.hybrid_moe or cfg.cpu_threads > 0 or !cfg.enable_dma_promote)) {
        std.debug.print("AMD backend does not accept --hybrid-moe, --cpu-threads, or --no-dma-promote\n", .{});
        return error.UnsupportedBackendOption;
    }
    if (chosen == .nv and cfg.amd_layer_slice) {
        std.debug.print("NVIDIA backend does not accept --amd-layer-slice\n", .{});
        return error.UnsupportedBackendOption;
    }

    var tk = try tok_mod.Tokenizer.initFromDir(allocator, cfg.model_dir);
    defer tk.deinit();

    if (chosen == .xe) {
        if (tk.pretok != .tekken and tk.vocab_size == qwen4_xe.VOCAB) {
            return runServerXeQwen4(allocator, cfg, auth, &tk);
        }
        if (tk.pretok == .tekken and tk.vocab_size == mistral5_xe.VOCAB) {
            return runServerXeMistral5(allocator, cfg, auth, &tk);
        }
        std.debug.print("Intel Xe3 backend supports Qwen4-35B-A3B and Mistral 5 Nano 95B-A7B (Tekken v15) checkpoints\n", .{});
        return error.UnsupportedBackendOption;
    }

    if (chosen == .agx) {
        if (tk.pretok != .tekken and tk.vocab_size == qwen4_agx.VOCAB) {
            return runServerAgxQwen4(allocator, cfg, auth, &tk);
        }
        if (tk.pretok != .tekken or tk.vocab_size != mistral5_agx.VOCAB) {
            std.debug.print("Apple AGX backend serves Mistral 5 Nano (Tekken v15) or Qwen4-35B-A3B checkpoints\n", .{});
            return error.UnsupportedBackendOption;
        }
        var m5_cfg = cfg;
        if (std.mem.eql(u8, m5_cfg.model_name, "qwen4-35b-a3b")) m5_cfg.model_name = "mistral5-nano-95b-a7b";
        if (m5_cfg.max_ctx > mistral5_agx.MAX_SUPPORTED_CTX) m5_cfg.max_ctx = mistral5_agx.MAX_SUPPORTED_CTX;

        var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = m5_cfg.gpu_selector, .uma_mb = m5_cfg.vram_budget_mb });
        errdefer dev.deinit();

        const t_load0 = nowNs();
        var model = try mistral5_agx.Mistral5Agx.init(allocator, &dev, m5_cfg.model_dir, .{
            .max_ctx = m5_cfg.max_ctx,
            .fp8_dense = m5_cfg.fp8_dense,
            .use_mtp = m5_cfg.use_mtp,
            .ane_prefill = m5_cfg.ane_prefill,
        });
        var model_cleaned = false;
        errdefer if (!model_cleaned) model.deinit();
        const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;

        const listen_fd = try bindAndListen(m5_cfg.host, m5_cfg.port);
        defer closeFd(listen_fd);

        var state = ServerState.init(allocator, m5_cfg, .{ .m5_agx = &model }, "tako-agx", dev.probe.path(), @tagName(dev.chip), &tk, auth);
        defer state.prefix_cache.deinit();

        std.debug.print(
            "tako serve listening on http://{s}:{d} | backend=tako-agx | model={s} | device={s} ({s}, cores={d}) | max_ctx={d} | cache={d}MiB | mtp={} | ane_prefill={} | load={d:.2}s | UMA={d} MiB\n",
            .{
                m5_cfg.host,
                m5_cfg.port,
                m5_cfg.model_name,
                dev.probe.path(),
                @tagName(dev.chip),
                dev.probe.params.activeCoreCount(),
                m5_cfg.max_ctx,
                m5_cfg.prefix_cache_mb,
                model.mtp != null,
                model.isAnePrefillActive(),
                load_s,
                dev.uma_allocated_bytes / (1024 * 1024),
            },
        );

        runServeLoop(&state, listen_fd);
        std.debug.print("\ntako serve (agx) shutting down (unhealthy={})...\n", .{state.unhealthy});
        const ast = model.aneStats();
        if (ast.requested) {
            const c_f: f64 = @floatFromInt(@max(ast.chunks_executed, 1));
            std.debug.print(
                "tako serve (agx) ANE stats: active={} quarantined={} chunks={d} max|x|={d:.3} max|y|={d:.3} nf={d} ane_mib={d} active_bos={d} | ms/chunk: open={d:.1} gdp_split={d:.1}(ane={d:.1}) w1={d:.1}(ane={d:.1}) mid={d:.1} w2={d:.1}(ane={d:.1}) post={d:.1}\n",
                .{
                    ast.active,
                    ast.quarantined,
                    ast.chunks_executed,
                    ast.max_abs_x,
                    ast.max_abs_y,
                    ast.total_non_finite,
                    ast.ane_bytes / (1024 * 1024),
                    ast.active_bos,
                    @as(f64, @floatFromInt(ast.prof_open_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_gdp_split_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_gdp_ane_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_w1_total_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_w1_ane_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_mid_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_w2_total_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_w2_ane_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_post_ns)) / (1e6 * c_f),
                },
            );
        }
        state.prefix_cache.clear();
        if (state.unhealthy or model.isDeviceFaulted()) {
            std.debug.print("tako serve exiting non-zero after AGX fault (quarantined)\n", .{});
            model_cleaned = true;
            return error.DeviceFaulted;
        }
        try model.scrubSessionMemoryChecked();
        model_cleaned = true;
        try model.deinitChecked();
        try dev.deinitChecked();
        std.debug.print("tako serve (agx) teardown complete (active_allocs=0, live_binds=0)\n", .{});
        return;
    }

    if (chosen == .amd) {
        var dev = try amd_kfd.KfdDevice.init(cfg.gpu_selector);
        errdefer dev.deinit();
        if (dev.node.isa != .amd_gfx1200) return amd_kfd.KfdError.UnsupportedAmdIsa;
        try dev.initAqlQueue();
        const avail_before = try dev.queryAvailableVram();

        const slice_layers = [_]usize{ 0, 3 };
        const t_load0 = nowNs();
        var model = try qwen4_amd.Qwen4Amd.init(allocator, &dev, cfg.model_dir, .{
            .max_ctx = cfg.max_ctx,
            .vram_budget_mb = cfg.vram_budget_mb,
            .layer_subset = if (cfg.amd_layer_slice) &slice_layers else null,
            .load_mtp = cfg.use_mtp,
            .cache_path = cfg.cache_path,
            .skip_ple_madvise = true,
            .kv_archive_slots = if (cfg.enable_prefix_cache) cfg.kv_archive_slots else 0,
        });
        var model_cleaned = false;
        errdefer if (!model_cleaned) {
            dev.destroyQueueChecked() catch {};
            model.deinit();
        };
        const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;

        const listen_fd = try bindAndListen(cfg.host, cfg.port);
        defer closeFd(listen_fd);

        var state = ServerState.init(allocator, cfg, .{ .amd = &model }, "tako-amd", dev.node.name(), @tagName(dev.node.isa), &tk, auth);
        defer state.prefix_cache.deinit();

        std.debug.print(
            "tako serve listening on http://{s}:{d} | backend=tako-amd | device={s} ({s}) | KV=Q8_0 | MTP={} | max_ctx={d} | archive={d} | load={d:.2}s | VRAM={d} MiB ({d} exp) GTT={d} MiB ({d} exp)\n",
            .{
                cfg.host,
                cfg.port,
                dev.node.name(),
                @tagName(dev.node.isa),
                cfg.use_mtp and model.mtp != null,
                cfg.max_ctx,
                model.kv_archive_slots,
                load_s,
                model.store.vram_bytes / (1024 * 1024),
                model.store.vram_experts,
                model.store.gtt_bytes / (1024 * 1024),
                model.store.gtt_experts,
            },
        );

        runServeLoop(&state, listen_fd);
        std.debug.print("\ntako serve (amd) shutting down (unhealthy={})...\n", .{state.unhealthy});
        state.prefix_cache.clear();
        if (state.unhealthy or model.isDeviceFaulted()) {
            std.debug.print("tako serve exiting non-zero after AMD GPU fault\n", .{});
            if (dev.destroyQueueChecked()) |_| {
                model.scrubSessionMemoryChecked() catch {};
                model.deinitChecked() catch {};
                model_cleaned = true;
                dev.deinitChecked() catch {};
            } else |_| {
                model_cleaned = true;
            }
            return error.DeviceFaulted;
        }
        try model.scrubSessionMemoryChecked();
        try model.deinitChecked();
        model_cleaned = true;
        const avail_after = try dev.queryAvailableVram();
        try dev.deinitChecked();
        std.debug.print("tako serve (amd) teardown complete (KFD VRAM before={d} MiB, after={d} MiB, active_allocs={d})\n", .{
            avail_before / (1024 * 1024),
            avail_after / (1024 * 1024),
            dev.active_allocs,
        });
        return;
    }

    var dev: hal.Device = .{};
    try dev.initNvidiaInPlace(cfg.gpu_selector);
    errdefer dev.deinit();
    try dev.initComputeEngine(if (tk.pretok == .tekken) 512 else 256);
    const boosted = dev.enablePerfBoost();
    const free_before = try dev.queryFreeVram();

    if (tk.pretok == .tekken) {
        if (tk.vocab_size != mistral5.VOCAB) {
            std.debug.print("Mistral 5 tokenizer vocab_size mismatch: got {d}, expected {d}\n", .{ tk.vocab_size, mistral5.VOCAB });
            return error.TokenizerVocabMismatch;
        }
        var m5_cfg = cfg;
        if (std.mem.eql(u8, m5_cfg.model_name, "qwen4-35b-a3b")) m5_cfg.model_name = "mistral5-nano-95b-a7b";
        const use_hybrid = m5_cfg.hybrid_moe or (free_before < 56 * 1024 * 1024 * 1024);

        const t_load0 = nowNs();
        var m5_model = try mistral5.Mistral5Nv.init(allocator, &dev, m5_cfg.model_dir, .{
            .max_ctx = m5_cfg.max_ctx,
            .vram_budget_mb = m5_cfg.vram_budget_mb,
            .hybrid_moe = use_hybrid,
            .cpu_threads = m5_cfg.cpu_threads,
            .enable_dma_promote = m5_cfg.enable_dma_promote,
            .fp8_dense = m5_cfg.fp8_dense,
            .use_mtp = m5_cfg.use_mtp,
        });
        var m5_cleaned = false;
        errdefer if (!m5_cleaned) m5_model.deinit();
        const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;

        const listen_fd = try bindAndListen(m5_cfg.host, m5_cfg.port);
        defer closeFd(listen_fd);

        var state = ServerState.init(allocator, m5_cfg, .{ .m5_nv = &m5_model }, "tako-nv-m5", dev.caps.name(), @tagName(dev.caps.isa), &tk, auth);
        defer state.prefix_cache.deinit();

        std.debug.print(
            "tako serve listening on http://{s}:{d} | backend=tako-nv-m5 | model={s} | device={s} ({s}, perf_boost={}) | dense={s} | hybrid_moe={} | MTP={} | max_ctx={d} | load={d:.2}s | VRAM free={d} MiB\n",
            .{
                m5_cfg.host,
                m5_cfg.port,
                m5_cfg.model_name,
                dev.caps.name(),
                @tagName(dev.caps.isa),
                boosted,
                if (m5_cfg.fp8_dense) "FP8-E4M3" else "BF16",
                use_hybrid,
                m5_cfg.use_mtp and m5_model.hasMtp(),
                m5_cfg.max_ctx,
                load_s,
                (try dev.queryFreeVram()) / (1024 * 1024),
            },
        );

        runServeLoop(&state, listen_fd);
        std.debug.print("\ntako serve (m5) shutting down (unhealthy={})...\n", .{state.unhealthy});
        state.prefix_cache.clear();
        if (state.unhealthy or m5_model.isDeviceFaulted()) {
            std.debug.print("tako serve exiting non-zero after GPU fault (skipping unsafe buffer unmap)\n", .{});
            m5_cleaned = true;
            return error.DeviceFaulted;
        }
        try m5_model.scrubSessionMemoryChecked();
        m5_cleaned = true;
        try m5_model.deinitChecked();
        const free_after = try dev.queryFreeVram();
        try dev.deinitChecked();
        std.debug.print("tako serve (m5) teardown complete (VRAM free before={d} MiB, after={d} MiB, active_allocs={d})\n", .{
            free_before / (1024 * 1024),
            free_after / (1024 * 1024),
            dev.nv.mem.active_allocations,
        });
        return;
    }

    var nv_cfg = cfg;
    if (nv_cfg.hybrid_moe and nv_cfg.use_mtp) {
        nv_cfg.use_mtp = false;
        std.debug.print("tako serve: --hybrid-moe enabled; disabling S=2 MTP so decode uses CPU+GPU hybrid S=1\n", .{});
    }

    const t_load0 = nowNs();
    var model = try qwen4.Qwen4Nv.initWithOptions(allocator, &dev, nv_cfg.model_dir, .{
        .max_ctx = nv_cfg.max_ctx,
        .kv_q8 = nv_cfg.kv_q8,
        .load_mtp = nv_cfg.use_mtp,
        .skip_ple_madvise = true,
        .cache_path = nv_cfg.cache_path,
        .vram_budget_mb = nv_cfg.vram_budget_mb,
        .hybrid_moe = nv_cfg.hybrid_moe,
        .cpu_threads = nv_cfg.cpu_threads,
        .enable_dma_promote = nv_cfg.enable_dma_promote,
        .kv_archive_slots = if (nv_cfg.enable_prefix_cache) nv_cfg.kv_archive_slots else 0,
    });
    var model_cleaned = false;
    errdefer if (!model_cleaned) model.deinit();
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;

    const listen_fd = try bindAndListen(nv_cfg.host, nv_cfg.port);
    defer closeFd(listen_fd);

    var state = ServerState.init(allocator, nv_cfg, .{ .nv = &model }, "tako-nv", dev.caps.name(), @tagName(dev.caps.isa), &tk, auth);
    defer state.prefix_cache.deinit();

    std.debug.print(
        "tako serve listening on http://{s}:{d} | backend=tako-nv | device={s} ({s}, perf_boost={}) | KV={s} | MTP={} | max_ctx={d} | archive={d} ({d} MiB VRAM cap) | load={d:.2}s | VRAM free={d} MiB\n",
        .{
            nv_cfg.host,
            nv_cfg.port,
            dev.caps.name(),
            @tagName(dev.caps.isa),
            boosted,
            if (nv_cfg.kv_q8) "Q8_0" else "BF16",
            nv_cfg.use_mtp and model.mtp != null,
            nv_cfg.max_ctx,
            model.kv_archive_slots,
            model.kv_archive_vram_budget / (1024 * 1024),
            load_s,
            (try dev.queryFreeVram()) / (1024 * 1024),
        },
    );

    runServeLoop(&state, listen_fd);
    std.debug.print("\ntako serve shutting down (unhealthy={})...\n", .{state.unhealthy});
    state.prefix_cache.clear();
    if (state.unhealthy or model.isDeviceFaulted()) {
        std.debug.print("tako serve exiting non-zero after GPU fault (skipping unsafe buffer unmap)\n", .{});
        model_cleaned = true;
        return error.DeviceFaulted;
    }
    try model.scrubSessionMemoryChecked();
    model_cleaned = true;
    try model.deinitChecked();
    const free_after = try dev.queryFreeVram();
    try dev.deinitChecked();
    std.debug.print("tako serve teardown complete (VRAM free before={d} MiB, after={d} MiB, active_allocs={d})\n", .{
        free_before / (1024 * 1024),
        free_after / (1024 * 1024),
        dev.nv.mem.active_allocations,
    });
}

pub fn cmdServe(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    if (args.len < 1) {
        std.debug.print(
            \\usage: tako serve <model_dir> [--backend auto|nv|amd|agx|xe] [--gpu <pci|index|render-node>] [--vram-mb N | --uma-mb N]
            \\                  [--host 127.0.0.1] [--port 8098] [--max-ctx 32768]
            \\                  [--model-name <name>] [--model-alias <alias>]
            \\                  [--kv-q8 | --kv-bf16] [--kv-archive-slots 4] [--no-mtp] [--no-prefix-cache] [--prefix-cache-mb 2048]
            \\                  [--cache <path.tako>] [--hybrid-moe] [--cpu-threads N] [--no-dma-promote] [--no-fp8-dense] [--ane-prefill]
            \\                  [--temp 0.6] [--thinking-budget N]
            \\                  [--api-key <key>] [--api-keys-file <path>] [--allow-unauthenticated] [--cors-origin <origin>]
            \\                  [--no-exit-on-fault] [--amd-layer-slice]
            \\
        , .{});
        return error.MissingArgs;
    }

    var cfg = ServeConfig{ .model_dir = args[0] };
    var aliases: std.ArrayList([]const u8) = .empty;
    defer aliases.deinit(allocator);

    var cur = cli_args.ArgCursor{ .args = args[1..] };
    while (cur.next()) |a| {
        if (std.mem.eql(u8, a, "--backend")) {
            const v = try cur.requireStr();
            if (std.mem.eql(u8, v, "auto")) {
                cfg.backend = .auto;
            } else if (std.mem.eql(u8, v, "nv") or std.mem.eql(u8, v, "nvidia")) {
                cfg.backend = .nv;
            } else if (std.mem.eql(u8, v, "amd") or std.mem.eql(u8, v, "kfd")) {
                cfg.backend = .amd;
            } else if (std.mem.eql(u8, v, "agx") or std.mem.eql(u8, v, "apple")) {
                cfg.backend = .agx;
            } else if (std.mem.eql(u8, v, "xe") or std.mem.eql(u8, v, "intel")) {
                cfg.backend = .xe;
            } else {
                return error.InvalidBackend;
            }
        } else if (std.mem.eql(u8, a, "--vram-mb") or std.mem.eql(u8, a, "--uma-mb")) {
            cfg.vram_budget_mb = try cur.requireInt(u64);
        } else if (std.mem.eql(u8, a, "--cache")) {
            cfg.cache_path = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--hybrid-moe")) {
            cfg.hybrid_moe = true;
        } else if (std.mem.eql(u8, a, "--cpu-threads")) {
            cfg.cpu_threads = try cur.requireInt(usize);
        } else if (std.mem.eql(u8, a, "--no-dma-promote")) {
            cfg.enable_dma_promote = false;
        } else if (std.mem.eql(u8, a, "--no-fp8-dense")) {
            cfg.fp8_dense = false;
        } else if (std.mem.eql(u8, a, "--amd-layer-slice")) {
            cfg.amd_layer_slice = true;
        } else if (std.mem.eql(u8, a, "--ane-prefill")) {
            cfg.ane_prefill = true;
        } else if (std.mem.eql(u8, a, "--npu-prefill")) {
            cfg.npu_prefill = true;
        } else if (std.mem.eql(u8, a, "--no-npu-prefill")) {
            cfg.npu_prefill = false;
        } else if (std.mem.eql(u8, a, "--gpu")) {
            cfg.gpu_selector = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--host")) {
            cfg.host = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--port")) {
            cfg.port = try cur.requireInt(u16);
        } else if (std.mem.eql(u8, a, "--max-ctx")) {
            cfg.max_ctx = try cur.requireInt(u32);
        } else if (std.mem.eql(u8, a, "--model-name")) {
            cfg.model_name = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--model-alias")) {
            try aliases.append(allocator, try cur.requireStr());
        } else if (std.mem.eql(u8, a, "--kv-q8")) {
            cfg.kv_q8 = true;
        } else if (std.mem.eql(u8, a, "--kv-bf16")) {
            cfg.kv_q8 = false;
        } else if (std.mem.eql(u8, a, "--no-mtp")) {
            cfg.use_mtp = false;
        } else if (std.mem.eql(u8, a, "--no-prefix-cache")) {
            cfg.enable_prefix_cache = false;
        } else if (std.mem.eql(u8, a, "--prefix-cache-mb")) {
            const mb = try cur.requireInt(usize);
            if (mb < 64) {
                std.debug.print("--prefix-cache-mb must be >= 64 (got {d})\n", .{mb});
                return error.InvalidArgument;
            }
            cfg.prefix_cache_mb = mb;
            cfg.prefix_cache_mb_explicit = true;
        } else if (std.mem.eql(u8, a, "--kv-archive-slots")) {
            cfg.kv_archive_slots = @min(try cur.requireInt(usize), qwen4.kv_archive.MAX_SLOTS);
        } else if (std.mem.eql(u8, a, "--api-key")) {
            cfg.api_key = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--api-keys-file")) {
            cfg.api_keys_file = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--cors-origin")) {
            cfg.cors_origin = try cur.requireStr();
        } else if (std.mem.eql(u8, a, "--allow-unauthenticated")) {
            cfg.allow_unauthenticated = true;
        } else if (std.mem.eql(u8, a, "--no-exit-on-fault")) {
            cfg.exit_on_fault = false;
        } else if (std.mem.eql(u8, a, "--temp")) {
            cfg.default_temp = try cur.requireFloat(f32);
        } else if (std.mem.eql(u8, a, "--thinking-budget")) {
            cfg.default_thinking_budget = try cur.requireInt(u32);
        } else {
            std.debug.print("unexpected argument: {s}\n", .{a});
            return error.UnexpectedArgument;
        }
    }
    cfg.model_aliases = aliases.items;
    try runServer(allocator, cfg);
}

test {
    _ = http;
    _ = cache;
    _ = engine_mod;
    _ = response;
    _ = inference;
    _ = @import("server/speculate.zig");
}
