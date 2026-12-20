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
const hal = @import("hal/device.zig");
const amd_kfd = @import("hal/amd/kfd.zig");
const amd_topo = @import("hal/amd/topology.zig");
const agx_dev = @import("hal/apple/agx_device.zig");
const qwen4 = @import("models/qwen4_nv.zig");
const qwen4_amd = @import("models/qwen4_amd.zig");
const mistral5 = @import("models/mistral5_nv.zig");
const mistral5_agx = @import("models/mistral5_agx.zig");
const qwen4_agx = @import("models/qwen4_agx.zig");
const tok_mod = @import("tokenizer.zig");
const chat_mod = @import("chat_template.zig");
const m5_tpl = @import("mistral_chat_template.zig");
const sampler = @import("sampler.zig");

pub const BackendKind = enum {
    auto,
    nv,
    amd,
    agx,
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
    kv_archive_slots: usize = qwen4.kv_archive.DEFAULT_SLOTS,
    api_key: ?[]const u8 = null,
    api_keys_file: ?[]const u8 = null,
    cors_origin: ?[]const u8 = null,
    allow_unauthenticated: bool = false,
    exit_on_fault: bool = true,
    io_timeout_sec: u32 = 30,
    max_body_bytes: usize = 16 * 1024 * 1024,
};

const OwnerId = [32]u8;
const DEFAULT_OWNER: OwnerId = [_]u8{0xA5} ** 32;

var g_stop_requested: std.atomic.Value(bool) = .init(false);

fn handleStopSignal(_: linux.SIG) callconv(.c) void {
    g_stop_requested.store(true, .release);
}

fn installSignalHandlers() void {
    g_stop_requested.store(false, .release);
    const ign = linux.Sigaction{
        .handler = .{ .handler = linux.SIG.IGN },
        .mask = linux.sigemptyset(),
        .flags = 0,
    };
    _ = linux.sigaction(.PIPE, &ign, null);

    const stop = linux.Sigaction{
        .handler = .{ .handler = handleStopSignal },
        .mask = linux.sigemptyset(),
        .flags = 0,
    };
    _ = linux.sigaction(.INT, &stop, null);
    _ = linux.sigaction(.TERM, &stop, null);
}

fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn unixSec() i64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.REALTIME, &ts);
    return @intCast(ts.sec);
}

fn formatIso8601Utc(sec_i64: i64, buf: *[32]u8) []const u8 {
    const sec: u64 = if (sec_i64 > 0) @intCast(sec_i64) else 0;
    const es = std.time.epoch.EpochSeconds{ .secs = sec };
    const ed = es.getEpochDay();
    const yd = ed.calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = es.getDaySeconds();
    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        yd.year,
        md.month.numeric(),
        @as(u32, md.day_index) + 1,
        ds.getHoursIntoDay(),
        ds.getMinutesIntoHour(),
        ds.getSecondsIntoMinute(),
    }) catch "1970-01-01T00:00:00Z";
}

fn openReadOnly(path_z: [*:0]const u8) ?i32 {
    const rc = linux.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return null;
    return @intCast(rc);
}

fn readFd(fd: i32, dst: []u8) isize {
    while (true) {
        const rc = linux.read(fd, dst.ptr, dst.len);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return -1;
        return @intCast(rc);
    }
}

fn closeFd(fd: i32) void {
    if (fd >= 0) _ = linux.close(fd);
}

fn writeAll(fd: i32, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const rc = linux.sendto(fd, data.ptr + off, data.len - off, linux.MSG.NOSIGNAL, null, 0);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS or rc == 0) return error.ClientDisconnected;
        off += rc;
    }
}

/// Cryptographically zeroing allocator wrapper preventing prompt/response residue in RAM.
const ZeroingAllocator = struct {
    child: std.mem.Allocator,

    fn allocator(self: *ZeroingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            },
        };
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *ZeroingAllocator = @ptrCast(@alignCast(ctx));
        return self.child.rawAlloc(len, alignment, ret_addr);
    }

    fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *ZeroingAllocator = @ptrCast(@alignCast(ctx));
        if (new_len < memory.len) std.crypto.secureZero(u8, memory[new_len..]);
        return self.child.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *ZeroingAllocator = @ptrCast(@alignCast(ctx));
        if (new_len < memory.len) std.crypto.secureZero(u8, memory[new_len..]);
        if (self.child.rawResize(memory, alignment, new_len, ret_addr)) return memory.ptr;
        const new_ptr = self.child.rawAlloc(new_len, alignment, ret_addr) orelse return null;
        const copy_len = @min(memory.len, new_len);
        @memcpy(new_ptr[0..copy_len], memory[0..copy_len]);
        std.crypto.secureZero(u8, memory);
        self.child.rawFree(memory, alignment, ret_addr);
        return new_ptr;
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *ZeroingAllocator = @ptrCast(@alignCast(ctx));
        std.crypto.secureZero(u8, memory);
        self.child.rawFree(memory, alignment, ret_addr);
    }
};

const AuthStore = struct {
    salt: [32]u8,
    require_auth: bool = false,
    allowed_hashes: std.ArrayListUnmanaged(OwnerId) = .empty,

    fn init(allocator: std.mem.Allocator, api_key: ?[]const u8, api_keys_file: ?[]const u8) !AuthStore {
        var salt: [32]u8 = [_]u8{0} ** 32;
        var filled: usize = 0;
        if (openReadOnly("/dev/urandom")) |ufd| {
            defer closeFd(ufd);
            while (filled < salt.len) {
                const n = readFd(ufd, salt[filled..]);
                if (n <= 0) break;
                filled += @intCast(n);
            }
        }
        if (filled < salt.len) {
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            const t_ns = nowNs();
            const pid = linux.getpid();
            h.update(std.mem.asBytes(&t_ns));
            h.update(std.mem.asBytes(&pid));
            h.final(&salt);
        }

        var store = AuthStore{ .salt = salt };
        errdefer store.deinit(allocator);

        if (api_key) |k| {
            const trimmed = std.mem.trim(u8, k, " \t\r\n");
            if (trimmed.len == 0) return error.EmptyApiKey;
            try store.allowed_hashes.append(allocator, store.hashToken(trimmed));
            store.require_auth = true;
        }
        if (api_keys_file) |path| {
            const path_z = try allocator.dupeZ(u8, path);
            defer allocator.free(path_z);
            const fd = openReadOnly(path_z.ptr) orelse return error.ApiKeysFileOpenFailed;
            defer closeFd(fd);
            var raw: std.ArrayList(u8) = .empty;
            defer {
                std.crypto.secureZero(u8, raw.items);
                raw.deinit(allocator);
            }
            var tmp: [4096]u8 = undefined;
            defer std.crypto.secureZero(u8, &tmp);
            while (true) {
                const n = readFd(fd, &tmp);
                if (n < 0) return error.ApiKeysFileReadFailed;
                if (n == 0) break;
                try raw.appendSlice(allocator, tmp[0..@intCast(n)]);
                if (raw.items.len > 1024 * 1024) return error.ApiKeysFileTooLarge;
            }
            var it = std.mem.splitScalar(u8, raw.items, '\n');
            while (it.next()) |line| {
                const trimmed = std.mem.trim(u8, line, " \t\r");
                if (trimmed.len == 0 or trimmed[0] == '#') continue;
                try store.allowed_hashes.append(allocator, store.hashToken(trimmed));
            }
            if (store.allowed_hashes.items.len == 0) return error.ApiKeysFileEmpty;
            store.require_auth = true;
        }
        return store;
    }

    fn deinit(self: *AuthStore, allocator: std.mem.Allocator) void {
        if (self.allowed_hashes.items.len > 0) {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.allowed_hashes.items));
        }
        self.allowed_hashes.deinit(allocator);
        std.crypto.secureZero(u8, &self.salt);
    }

    fn hashToken(self: *const AuthStore, token: []const u8) OwnerId {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(&self.salt);
        h.update(&[_]u8{0});
        h.update(token);
        var out: OwnerId = undefined;
        h.final(&out);
        return out;
    }

    fn authenticate(self: *const AuthStore, token_opt: ?[]const u8) ?OwnerId {
        if (!self.require_auth) return std.mem.zeroes(OwnerId);
        const tok = token_opt orelse return null;
        if (tok.len == 0) return null;
        const digest = self.hashToken(tok);
        var matched = false;
        for (self.allowed_hashes.items) |allowed| {
            if (std.crypto.timing_safe.eql(OwnerId, digest, allowed)) matched = true;
        }
        return if (matched) digest else null;
    }
};

fn computeModelDigest(allocator: std.mem.Allocator, model_dir: []const u8) [64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    const idx_path = std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{model_dir}) catch null;
    defer if (idx_path) |p| allocator.free(p);
    var hashed_file = false;
    if (idx_path) |p| {
        if (allocator.dupeZ(u8, p)) |pz| {
            defer allocator.free(pz);
            if (openReadOnly(pz.ptr)) |fd| {
                defer closeFd(fd);
                var tmp: [16384]u8 = undefined;
                while (true) {
                    const n = readFd(fd, &tmp);
                    if (n <= 0) break;
                    hasher.update(tmp[0..@intCast(n)]);
                }
                hashed_file = true;
            }
        } else |_| {}
    }
    if (!hashed_file) hasher.update(model_dir);
    var digest_bytes: [32]u8 = undefined;
    hasher.final(&digest_bytes);
    return std.fmt.bytesToHex(digest_bytes, .lower);
}

fn parseIpv4Be(host: []const u8) ![4]u8 {
    if (std.mem.eql(u8, host, "localhost")) return .{ 127, 0, 0, 1 };
    var out: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, host, '.');
    var idx: usize = 0;
    while (it.next()) |part| {
        if (idx >= 4) return error.InvalidHostAddress;
        out[idx] = std.fmt.parseInt(u8, part, 10) catch return error.InvalidHostAddress;
        idx += 1;
    }
    if (idx != 4) return error.InvalidHostAddress;
    return out;
}

fn bindAndListen(host: []const u8, port: u16) !i32 {
    if (std.mem.eql(u8, host, "::") or std.mem.eql(u8, host, "::1")) {
        const sock_rc = linux.socket(linux.AF.INET6, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, 0);
        if (linux.errno(sock_rc) != .SUCCESS) return error.SocketCreateFailed;
        const fd: i32 = @intCast(sock_rc);
        errdefer closeFd(fd);

        const one: i32 = 1;
        _ = linux.setsockopt(fd, linux.SOL.SOCKET, linux.SO.REUSEADDR, std.mem.asBytes(&one).ptr, @sizeOf(i32));
        if (std.mem.eql(u8, host, "::")) {
            // Dual-stack: accept both IPv6 and IPv4-mapped connections on a single socket!
            const zero: i32 = 0;
            const IPV6_V6ONLY: u32 = 26;
            _ = linux.setsockopt(fd, linux.IPPROTO.IPV6, IPV6_V6ONLY, std.mem.asBytes(&zero).ptr, @sizeOf(i32));
        }

        var addr6: [16]u8 = .{0} ** 16;
        if (std.mem.eql(u8, host, "::1")) addr6[15] = 1;
        const sa6 = linux.sockaddr.in6{
            .family = linux.AF.INET6,
            .port = std.mem.nativeToBig(u16, port),
            .flowinfo = 0,
            .addr = addr6,
            .scope_id = 0,
        };
        const bind_rc = linux.bind(fd, @ptrCast(&sa6), @sizeOf(linux.sockaddr.in6));
        if (linux.errno(bind_rc) != .SUCCESS) return error.SocketBindFailed;

        const lis_rc = linux.listen(fd, 64);
        if (linux.errno(lis_rc) != .SUCCESS) return error.SocketListenFailed;
        return fd;
    }

    const ip = try parseIpv4Be(host);
    const sock_rc = linux.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, 0);
    if (linux.errno(sock_rc) != .SUCCESS) return error.SocketCreateFailed;
    const fd: i32 = @intCast(sock_rc);
    errdefer closeFd(fd);

    const one: i32 = 1;
    _ = linux.setsockopt(fd, linux.SOL.SOCKET, linux.SO.REUSEADDR, std.mem.asBytes(&one).ptr, @sizeOf(i32));

    const sa = linux.sockaddr.in{
        .family = linux.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast(ip),
    };
    const bind_rc = linux.bind(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in));
    if (linux.errno(bind_rc) != .SUCCESS) return error.SocketBindFailed;

    const lis_rc = linux.listen(fd, 64);
    if (linux.errno(lis_rc) != .SUCCESS) return error.SocketListenFailed;
    return fd;
}

fn configureClientSocket(fd: i32, timeout_sec: u32) void {
    const one: i32 = 1;
    _ = linux.setsockopt(fd, linux.IPPROTO.TCP, linux.TCP.NODELAY, std.mem.asBytes(&one).ptr, @sizeOf(i32));
    if (timeout_sec > 0) {
        const tv = linux.timeval{ .sec = @intCast(timeout_sec), .usec = 0 };
        _ = linux.setsockopt(fd, linux.SOL.SOCKET, linux.SO.RCVTIMEO, std.mem.asBytes(&tv).ptr, @sizeOf(linux.timeval));
        _ = linux.setsockopt(fd, linux.SOL.SOCKET, linux.SO.SNDTIMEO, std.mem.asBytes(&tv).ptr, @sizeOf(linux.timeval));
    }
}

fn sendHttpResponse(fd: i32, status: []const u8, content_type: []const u8, body: []const u8, cors_origin: ?[]const u8) void {
    var hdr_buf: [768]u8 = undefined;
    const hdr = if (cors_origin) |origin|
        std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 {s}\r\n" ++
                "Content-Type: {s}\r\n" ++
                "Content-Length: {d}\r\n" ++
                "Access-Control-Allow-Origin: {s}\r\n" ++
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                "Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key, X-Tako-Session\r\n" ++
                "Connection: close\r\n\r\n",
            .{ status, content_type, body.len, origin },
        ) catch return
    else
        std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 {s}\r\n" ++
                "Content-Type: {s}\r\n" ++
                "Content-Length: {d}\r\n" ++
                "Connection: close\r\n\r\n",
            .{ status, content_type, body.len },
        ) catch return;
    writeAll(fd, hdr) catch return;
    if (body.len > 0) writeAll(fd, body) catch return;
}

fn sendJsonError(fd: i32, allocator: std.mem.Allocator, status: []const u8, msg: []const u8, cors_origin: ?[]const u8) void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    buf.appendSlice(allocator, "{\"error\":{\"message\":") catch return;
    chat_mod.appendJsonString(&buf, allocator, msg) catch return;
    buf.appendSlice(allocator, ",\"type\":\"invalid_request_error\"}}") catch return;
    sendHttpResponse(fd, status, "application/json", buf.items, cors_origin);
}

fn exceedsEffectiveContext(prompt_tokens: usize, requested_max_tokens: u32, max_ctx: u32) bool {
    if (prompt_tokens + 4 >= max_ctx) return true;
    // Guard against client-side max_tokens clamping dead zone (e.g. Pi clamping max_tokens=1
    // when prompt is within 4096 tokens of max_ctx): return 400 context_length_exceeded
    // immediately so the client triggers automatic overflow compaction instead of stalling!
    if (max_ctx > 4096 and prompt_tokens + 4096 >= max_ctx and requested_max_tokens <= 16) return true;
    return false;
}

/// True when the decode loop exited early because SIGTERM/SIGINT was received, rather than
/// hitting EOS/stop-string, requested `max_tokens`, or `max_ctx`. Prevents emitting a bogus
/// `finish_reason: "length"` on server restart/shutdown.
fn isShutdownInterrupted(
    stop_hit: bool,
    completion_tokens: u32,
    max_tokens: u32,
    cur_pos: u32,
    max_ctx: u32,
    stop_requested: bool,
) bool {
    return stop_requested and !stop_hit and completion_tokens < max_tokens and cur_pos < max_ctx;
}

fn endsAtSentenceOrNewline(tok_bytes: []const u8) bool {
    var end = tok_bytes.len;
    while (end > 0 and (tok_bytes[end - 1] == ' ' or tok_bytes[end - 1] == '\t' or tok_bytes[end - 1] == '\r')) {
        end -= 1;
    }
    if (end == 0) return false;
    return switch (tok_bytes[end - 1]) {
        '\n', '.', '?', '!' => true,
        else => false,
    };
}

const ThinkingBudget = struct {
    soft_limit: u32 = 0,
    hard_limit: u32 = 0,
    reasoning_tokens: u32 = 0,
    last_was_boundary: bool = false,
    forced_closed: bool = false,
    think_end_tok: u32 = tok_mod.TOK_THINK_END,
    think_start_tok: u32 = tok_mod.TOK_THINK,

    /// Compute automatic soft/hard thinking-budget limits so runaway `<think>` loops always
    /// close cleanly with `</think>` while reserving enough tokens for the visible answer or tool call.
    fn init(
        starts_in_reasoning: bool,
        effort: chat_mod.Effort,
        effective_max: u32,
        explicit_budget: ?u32,
    ) ThinkingBudget {
        if (!starts_in_reasoning or effort == .off or effective_max < 2) return .{};
        var hard: u32 = 0;
        if (explicit_budget) |eb| {
            if (eb == 0) return .{};
            // Always reserve at least min(512, effective_max / 4) (floor 3: up to 1 token for S=2 MTP
            // step overshoot + 1 for [/THINK] + 1 for a visible answer token) so small max_tokens +
            // explicit effort (e.g. max_tokens=400, low=512) never emits zero visible content.
            const min_reserve: u32 = @max(@as(u32, 3), @min(@as(u32, 512), effective_max / 4));
            hard = @min(eb, effective_max -| min_reserve);
            if (hard == 0) return .{};
        } else {
            if (effective_max < 512) return .{};
            const reserve: u32 = switch (effort) {
                .off => return .{},
                .low, .high => @min(@as(u32, 4096), effective_max / 4),
                .xhigh => @min(@as(u32, 2048), @max(@as(u32, 256), effective_max / 8)),
            };
            hard = effective_max -| reserve;
            if (effort == .low) {
                hard = @min(hard, 4096);
            }
            if (hard == 0) return .{};
        }
        const grace: u32 = if (hard > 128) 64 else hard / 4;
        return .{
            .soft_limit = hard - grace,
            .hard_limit = hard,
        };
    }

    fn observeEmitted(self: *ThinkingBudget, tok_id: u32, state_after: chat_mod.StreamState, tok_bytes: []const u8) void {
        if (tok_id == self.think_end_tok or tok_id == self.think_start_tok or state_after != .reasoning) {
            self.last_was_boundary = false;
            return;
        }
        self.reasoning_tokens += 1;
        self.last_was_boundary = endsAtSentenceOrNewline(tok_bytes);
    }

    fn shouldForceClose(self: *const ThinkingBudget, parser_state: chat_mod.StreamState) bool {
        if (self.hard_limit == 0 or self.forced_closed) return false;
        if (parser_state != .reasoning) return false;
        if (self.reasoning_tokens >= self.hard_limit) return true;
        if (self.reasoning_tokens >= self.soft_limit and self.last_was_boundary) return true;
        return false;
    }
};

fn sendContextLengthExceeded(fd: i32, allocator: std.mem.Allocator, prompt_tokens: usize, max_ctx: u32, cors_origin: ?[]const u8) void {
    var msg_buf: [192]u8 = undefined;
    const msg = std.fmt.bufPrint(
        &msg_buf,
        "This model's maximum context length is {d} tokens. However, your messages resulted in {d} tokens.",
        .{ max_ctx, prompt_tokens },
    ) catch "Prompt exceeds maximum context length";
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    buf.appendSlice(allocator, "{\"error\":{\"message\":") catch return;
    chat_mod.appendJsonString(&buf, allocator, msg) catch return;
    buf.appendSlice(allocator, ",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"context_length_exceeded\"}}") catch return;
    sendHttpResponse(fd, "400 Bad Request", "application/json", buf.items, cors_origin);
}

fn clientSocketClosed(fd: i32) bool {
    const POLL_RDHUP: i16 = 0x2000;
    const mask: i16 = POLL_RDHUP | linux.POLL.HUP | linux.POLL.ERR;
    var pfd = [1]linux.pollfd{.{
        .fd = fd,
        .events = mask,
        .revents = 0,
    }};
    const rc = linux.poll(&pfd, 1, 0);
    if (linux.errno(rc) != .SUCCESS or rc <= 0) return false;
    return (pfd[0].revents & mask) != 0;
}

fn hashSessionKey(key: ?[]const u8) u64 {
    const s = key orelse return 0;
    if (s.len == 0) return 0;
    const h = std.hash.Wyhash.hash(0x7A4B_0123_55AA_9911, s);
    return if (h == 0) 1 else h;
}

fn sendStreamHeaders(fd: i32, content_type: []const u8, cors_origin: ?[]const u8) !void {
    var hdr_buf: [768]u8 = undefined;
    const hdr = if (cors_origin) |origin|
        try std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 200 OK\r\n" ++
                "Content-Type: {s}\r\n" ++
                "Cache-Control: no-cache\r\n" ++
                "X-Accel-Buffering: no\r\n" ++
                "Access-Control-Allow-Origin: {s}\r\n" ++
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                "Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key, X-Tako-Session\r\n" ++
                "Connection: close\r\n\r\n",
            .{ content_type, origin },
        )
    else
        try std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 200 OK\r\n" ++
                "Content-Type: {s}\r\n" ++
                "Cache-Control: no-cache\r\n" ++
                "X-Accel-Buffering: no\r\n" ++
                "Connection: close\r\n\r\n",
            .{content_type},
        );
    try writeAll(fd, hdr);
}

const HttpRequest = struct {
    method: []u8,
    path: []u8,
    body: []u8,
    auth_token: ?[]u8 = null,
    content_type: ?[]u8 = null,
    host_header: ?[]u8 = null,
    session_key: ?[]u8 = null,

    fn deinit(self: *HttpRequest, allocator: std.mem.Allocator) void {
        allocator.free(self.method);
        allocator.free(self.path);
        std.crypto.secureZero(u8, self.body);
        allocator.free(self.body);
        if (self.auth_token) |tok| {
            std.crypto.secureZero(u8, tok);
            allocator.free(tok);
            self.auth_token = null;
        }
        if (self.content_type) |ct| {
            allocator.free(ct);
            self.content_type = null;
        }
        if (self.host_header) |hh| {
            allocator.free(hh);
            self.host_header = null;
        }
        if (self.session_key) |sk| {
            allocator.free(sk);
            self.session_key = null;
        }
    }
};

fn parseStrictDecUsize(s: []const u8) !usize {
    if (s.len == 0) return error.InvalidContentLength;
    var val: usize = 0;
    for (s) |c| {
        if (c < '0' or c > '9') return error.InvalidContentLength;
        val = std.math.mul(usize, val, 10) catch return error.InvalidContentLength;
        val = std.math.add(usize, val, c - '0') catch return error.InvalidContentLength;
    }
    return val;
}

fn parseStrictHexUsize(s: []const u8) !usize {
    if (s.len == 0) return error.InvalidChunkedBody;
    var val: usize = 0;
    for (s) |c| {
        const digit: usize = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            'A'...'F' => c - 'A' + 10,
            else => return error.InvalidChunkedBody,
        };
        val = std.math.mul(usize, val, 16) catch return error.InvalidChunkedBody;
        val = std.math.add(usize, val, digit) catch return error.InvalidChunkedBody;
    }
    return val;
}

fn isValidHttpHeaderName(name: []const u8) bool {
    if (name.len == 0) return false;
    for (name) |c| {
        // RFC 9110 §5.6.2 tchar (rejects whitespace before colon, CTLs, separators)
        const ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or
            switch (c) {
                '!', '#', '$', '%', '&', '\'', '*', '+', '-', '.', '^', '_', '`', '|', '~' => true,
                else => false,
            };
        if (!ok) return false;
    }
    return true;
}

fn isExactJsonMediaType(ct_opt: ?[]const u8) bool {
    const ct = ct_opt orelse return false;
    const semi = std.mem.indexOfScalar(u8, ct, ';') orelse ct.len;
    const media = std.mem.trim(u8, ct[0..semi], " \t");
    return std.ascii.eqlIgnoreCase(media, "application/json");
}

fn isLoopbackBindHost(bind_host: []const u8) bool {
    return std.mem.eql(u8, bind_host, "127.0.0.1") or
        std.ascii.eqlIgnoreCase(bind_host, "localhost") or
        std.mem.eql(u8, bind_host, "::1");
}

fn isAllowedHostHeader(host_hdr: ?[]const u8, bind_host: []const u8, port: u16) bool {
    const h = host_hdr orelse return false;
    const host_only = blk: {
        if (h.len > 0 and h[0] == '[') {
            const close = std.mem.indexOfScalar(u8, h, ']') orelse return false;
            if (close + 1 < h.len) {
                if (h[close + 1] != ':') return false;
                const p = parseStrictDecUsize(h[close + 2 ..]) catch return false;
                if (p != port) return false;
            }
            break :blk h[0 .. close + 1];
        }
        if (std.mem.lastIndexOfScalar(u8, h, ':')) |colon| {
            const p = parseStrictDecUsize(h[colon + 1 ..]) catch return false;
            if (p != port) return false;
            break :blk h[0..colon];
        }
        break :blk h;
    };
    if (!isLoopbackBindHost(bind_host)) return true;
    return std.ascii.eqlIgnoreCase(host_only, "localhost") or
        std.mem.eql(u8, host_only, "127.0.0.1") or
        std.mem.eql(u8, host_only, "[::1]");
}

/// Incremental, boundary-safe RFC 9112 §7.1 chunked decoder (O(N) across reads, zero quadratic re-decoding).
const ChunkedDecoder = struct {
    out: std.ArrayList(u8) = .empty,
    pos: usize = 0,
    state: enum { size_line, data, data_crlf, trailer, done } = .size_line,
    remaining_chunk: usize = 0,
    max_body_bytes: usize,

    fn deinit(self: *ChunkedDecoder, allocator: std.mem.Allocator) void {
        std.crypto.secureZero(u8, self.out.items);
        self.out.deinit(allocator);
    }

    /// Feed cumulative raw bytes starting from the chunked body start.
    /// Returns true when the complete chunked message (including terminal CRLF / trailers) is decoded.
    fn feed(self: *ChunkedDecoder, allocator: std.mem.Allocator, raw: []const u8) !bool {
        while (true) {
            switch (self.state) {
                .size_line => {
                    const crlf = std.mem.indexOfPos(u8, raw, self.pos, "\r\n") orelse {
                        if (raw.len - self.pos > 1024) return error.InvalidChunkedBody;
                        return false;
                    };
                    const line = raw[self.pos..crlf];
                    const semi = std.mem.indexOfScalar(u8, line, ';') orelse line.len;
                    const hex_part = std.mem.trim(u8, line[0..semi], " \t");
                    const chunk_len = try parseStrictHexUsize(hex_part);
                    self.pos = crlf + 2;
                    if (chunk_len == 0) {
                        self.state = .trailer;
                        continue;
                    }
                    // Reject oversized declared chunks immediately BEFORE waiting for payload!
                    if (chunk_len > self.max_body_bytes - self.out.items.len) return error.RequestTooLarge;
                    self.remaining_chunk = chunk_len;
                    self.state = .data;
                },
                .data => {
                    const avail = raw.len - self.pos;
                    if (avail == 0) return false;
                    const take = @min(avail, self.remaining_chunk);
                    try self.out.appendSlice(allocator, raw[self.pos .. self.pos + take]);
                    self.pos += take;
                    self.remaining_chunk -= take;
                    if (self.remaining_chunk == 0) {
                        self.state = .data_crlf;
                    } else {
                        return false;
                    }
                },
                .data_crlf => {
                    const avail = raw.len - self.pos;
                    if (avail == 0) return false;
                    if (raw[self.pos] != '\r') return error.InvalidChunkedBody;
                    if (avail == 1) return false;
                    if (raw[self.pos + 1] != '\n') return error.InvalidChunkedBody;
                    self.pos += 2;
                    self.state = .size_line;
                },
                .trailer => {
                    const avail = raw.len - self.pos;
                    if (avail == 0) return false;
                    if (raw[self.pos] == '\r') {
                        if (avail == 1) return false;
                        if (raw[self.pos + 1] != '\n') return error.InvalidChunkedBody;
                        self.pos += 2;
                        self.state = .done;
                        return true;
                    }
                    // Consume one trailer line at a time until empty CRLF line
                    const crlf = std.mem.indexOfPos(u8, raw, self.pos, "\r\n") orelse {
                        if (avail > 8192) return error.InvalidChunkedBody;
                        return false;
                    };
                    self.pos = crlf + 2;
                },
                .done => return true,
            }
        }
    }
};

fn decodeChunked(allocator: std.mem.Allocator, raw: []const u8, max_body_bytes: usize) ![]u8 {
    var dec = ChunkedDecoder{ .max_body_bytes = max_body_bytes };
    errdefer dec.deinit(allocator);
    const done = try dec.feed(allocator, raw);
    if (!done) return error.IncompleteChunkedBody;
    return dec.out.toOwnedSlice(allocator);
}

fn longestStopPrefixSuffix(text: []const u8, stops: []const []const u8) usize {
    var max_hold: usize = 0;
    for (stops) |sw| {
        if (sw.len <= 1) continue;
        const limit = @min(text.len, sw.len - 1);
        var k: usize = limit;
        while (k > max_hold) : (k -= 1) {
            if (std.mem.eql(u8, text[text.len - k ..], sw[0..k])) {
                max_hold = k;
                break;
            }
        }
    }
    return max_hold;
}

fn readHttpRequest(allocator: std.mem.Allocator, fd: i32, max_req_bytes: usize) !HttpRequest {
    var buf: std.ArrayList(u8) = .empty;
    defer {
        std.crypto.secureZero(u8, buf.items);
        buf.deinit(allocator);
    }

    var tmp: [16384]u8 = undefined;
    defer std.crypto.secureZero(u8, &tmp);

    const MAX_HEADER_BYTES: usize = 64 * 1024;
    var header_end: ?usize = null;
    while (header_end == null) {
        if (g_stop_requested.load(.acquire)) return error.ServerStopping;
        const n = readFd(fd, &tmp);
        if (n <= 0) return error.ConnectionClosed;
        try buf.appendSlice(allocator, tmp[0..@intCast(n)]);
        if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |pos| {
            if (pos + 4 > MAX_HEADER_BYTES) return error.HeadersTooLarge;
            header_end = pos + 4;
        } else if (buf.items.len > MAX_HEADER_BYTES) {
            return error.HeadersTooLarge;
        }
    }

    const h_end = header_end.?;
    const hdr_bytes = buf.items[0 .. h_end - 4];
    const first_crlf = std.mem.indexOf(u8, hdr_bytes, "\r\n") orelse hdr_bytes.len;
    const req_line = hdr_bytes[0..first_crlf];

    var sp_it = std.mem.splitScalar(u8, req_line, ' ');
    const method_s = sp_it.next() orelse return error.MalformedHttpRequest;
    const raw_target = sp_it.next() orelse return error.MalformedHttpRequest;
    const http_ver = sp_it.next() orelse return error.MalformedHttpRequest;
    if (sp_it.next() != null) return error.MalformedHttpRequest;
    if (method_s.len == 0 or raw_target.len == 0) return error.MalformedHttpRequest;
    const is_http11 = std.mem.eql(u8, http_ver, "HTTP/1.1");
    if (!is_http11 and !std.mem.eql(u8, http_ver, "HTTP/1.0")) return error.MalformedHttpRequest;
    const qpos = std.mem.indexOfScalar(u8, raw_target, '?') orelse raw_target.len;
    const path_s = raw_target[0..qpos];

    var content_len: ?usize = null;
    var has_te = false;
    var is_chunked = false;
    var auth_tok_slice: ?[]const u8 = null;
    var content_type_slice: ?[]const u8 = null;
    var host_slice: ?[]const u8 = null;
    var session_slice: ?[]const u8 = null;
    var host_count: usize = 0;
    if (first_crlf + 2 < hdr_bytes.len) {
        var lines = std.mem.splitSequence(u8, hdr_bytes[first_crlf + 2 ..], "\r\n");
        while (lines.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse return error.MalformedHttpRequest;
            const k = line[0..colon];
            if (!isValidHttpHeaderName(k)) return error.MalformedHttpRequest;
            const v = std.mem.trim(u8, line[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(k, "content-length")) {
                const parsed_len = try parseStrictDecUsize(v);
                if (content_len != null) return error.DuplicateContentLength;
                content_len = parsed_len;
            } else if (std.ascii.eqlIgnoreCase(k, "transfer-encoding")) {
                has_te = true;
                var te_it = std.mem.splitScalar(u8, v, ',');
                var te_count: usize = 0;
                while (te_it.next()) |coding_raw| {
                    const coding = std.mem.trim(u8, coding_raw, " \t");
                    if (coding.len == 0) continue;
                    te_count += 1;
                    if (!std.ascii.eqlIgnoreCase(coding, "chunked") or is_chunked) {
                        return error.UnsupportedTransferEncoding;
                    }
                    is_chunked = true;
                }
                if (te_count == 0) return error.UnsupportedTransferEncoding;
            } else if (std.ascii.eqlIgnoreCase(k, "authorization")) {
                if (v.len > 7 and std.ascii.eqlIgnoreCase(v[0..7], "bearer ")) {
                    const t = std.mem.trim(u8, v[7..], " \t");
                    if (t.len > 0) auth_tok_slice = t;
                }
            } else if (std.ascii.eqlIgnoreCase(k, "x-api-key") and auth_tok_slice == null) {
                if (v.len > 0) auth_tok_slice = v;
            } else if (std.ascii.eqlIgnoreCase(k, "content-type")) {
                if (v.len > 0) content_type_slice = v;
            } else if (std.ascii.eqlIgnoreCase(k, "x-tako-session") or std.ascii.eqlIgnoreCase(k, "x-session-id")) {
                if (v.len > 0 and v.len <= 256) session_slice = v;
            } else if (std.ascii.eqlIgnoreCase(k, "host")) {
                host_count += 1;
                if (host_count > 1 or v.len == 0) return error.MalformedHttpRequest;
                host_slice = v;
            }
        }
    }
    // RFC 9112 §3.2 & §6.3: HTTP/1.1 requires exactly one Host header; reject TE+CL smuggling!
    if (is_http11 and host_count != 1) return error.MalformedHttpRequest;
    if (has_te and content_len != null) return error.AmbiguousHttpFraming;

    // Duplicate method, path, auth, content-type, and host BEFORE body reads can reallocate `buf.items`!
    const method_dup = try allocator.dupe(u8, method_s);
    errdefer allocator.free(method_dup);
    const path_dup = try allocator.dupe(u8, path_s);
    errdefer allocator.free(path_dup);
    const auth_dup = if (auth_tok_slice) |t| try allocator.dupe(u8, t) else null;
    errdefer if (auth_dup) |t| {
        std.crypto.secureZero(u8, t);
        allocator.free(t);
    };
    const ct_dup = if (content_type_slice) |c| try allocator.dupe(u8, c) else null;
    errdefer if (ct_dup) |c| allocator.free(c);
    const host_dup = if (host_slice) |hh| try allocator.dupe(u8, hh) else null;
    errdefer if (host_dup) |hh| allocator.free(hh);
    const session_dup = if (session_slice) |ss| try allocator.dupe(u8, ss) else null;
    errdefer if (session_dup) |ss| allocator.free(ss);

    if (is_chunked) {
        if (buf.items.len - h_end > max_req_bytes + 4096) return error.RequestTooLarge;
        var dec = ChunkedDecoder{ .max_body_bytes = max_req_bytes };
        errdefer dec.deinit(allocator);
        while (true) {
            if (try dec.feed(allocator, buf.items[h_end..])) {
                return .{
                    .method = method_dup,
                    .path = path_dup,
                    .body = try dec.out.toOwnedSlice(allocator),
                    .auth_token = auth_dup,
                    .content_type = ct_dup,
                    .host_header = host_dup,
                    .session_key = session_dup,
                };
            }
            if (g_stop_requested.load(.acquire)) return error.ServerStopping;
            const n = readFd(fd, &tmp);
            if (n <= 0) return error.ConnectionClosed;
            try buf.appendSlice(allocator, tmp[0..@intCast(n)]);
            if (buf.items.len - h_end > max_req_bytes + 65536) return error.RequestTooLarge;
        }
    } else {
        const want = content_len orelse 0;
        if (want > max_req_bytes) return error.RequestTooLarge;
        if (buf.items.len - h_end > max_req_bytes) return error.RequestTooLarge;
        while (buf.items.len - h_end < want) {
            if (g_stop_requested.load(.acquire)) return error.ServerStopping;
            const n = readFd(fd, &tmp);
            if (n <= 0) return error.ConnectionClosed;
            try buf.appendSlice(allocator, tmp[0..@intCast(n)]);
            if (buf.items.len - h_end > max_req_bytes) return error.RequestTooLarge;
        }
    }

    const want = content_len orelse 0;
    const body_slice = try allocator.dupe(u8, buf.items[h_end .. h_end + want]);
    errdefer {
        std.crypto.secureZero(u8, body_slice);
        allocator.free(body_slice);
    }

    return .{
        .method = method_dup,
        .path = path_dup,
        .body = body_slice,
        .auth_token = auth_dup,
        .content_type = ct_dup,
        .host_header = host_dup,
        .session_key = session_dup,
    };
}

fn getOptString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn getOptBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}

fn getOptFloat(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn getOptU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        .float => |f| if (f >= 0 and f <= @as(f64, @floatFromInt(std.math.maxInt(u32)))) @intFromFloat(f) else null,
        else => null,
    };
}

fn getOptU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        else => null,
    };
}

fn cleanJsonContent(raw: []const u8) []const u8 {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.startsWith(u8, s, "```")) {
        if (std.mem.indexOfScalar(u8, s, '\n')) |nl| {
            s = s[nl + 1 ..];
            if (std.mem.lastIndexOf(u8, s, "```")) |end_fence| s = s[0..end_fence];
            s = std.mem.trim(u8, s, " \t\r\n");
        }
    }
    if (s.len == 0 or s[0] == '{' or s[0] == '[') return s;
    const obj_start = std.mem.indexOfScalar(u8, s, '{');
    const arr_start = std.mem.indexOfScalar(u8, s, '[');
    if (obj_start != null and (arr_start == null or obj_start.? < arr_start.?)) {
        if (std.mem.lastIndexOfScalar(u8, s, '}')) |end_i| {
            if (end_i > obj_start.?) return s[obj_start.? .. end_i + 1];
        }
    } else if (arr_start) |as| {
        if (std.mem.lastIndexOfScalar(u8, s, ']')) |end_i| {
            if (end_i > as) return s[as .. end_i + 1];
        }
    }
    return s;
}

const ApiMode = enum {
    openai_chat,
    openai_completions,
    ollama_chat,
    ollama_generate,

    fn isOllama(self: ApiMode) bool {
        return self == .ollama_chat or self == .ollama_generate;
    }
};

const EmittedTc = struct {
    id: []u8,
    name: []u8,
    args: []u8,
};

const AnyPrefixSnapshot = union(enum) {
    qwen4: qwen4.Qwen4Nv.PrefixSnapshot,
    mistral5: mistral5.PrefixSnapshot,
    mistral5_agx: mistral5_agx.AgxPrefixSnapshot,
    qwen4_agx: qwen4_agx.AgxQwen4PrefixSnapshot,

    fn deinit(self: *AnyPrefixSnapshot, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .qwen4 => |*s| s.deinit(allocator),
            .mistral5 => |*s| s.deinit(allocator),
            .mistral5_agx => |*s| s.deinit(allocator),
            .qwen4_agx => |*s| s.deinit(allocator),
        }
    }

    fn tokensSlice(self: *const AnyPrefixSnapshot) []const u32 {
        return switch (self.*) {
            .qwen4 => |*s| s.tokens,
            .mistral5 => |*s| s.tokens,
            .mistral5_agx => |*s| s.tokens,
            .qwen4_agx => |*s| s.tokens,
        };
    }

    fn matchesMtpReq(self: *const AnyPrefixSnapshot, require_mtp: bool) bool {
        if (!require_mtp) return true;
        return switch (self.*) {
            .qwen4 => |*s| s.mtp_ready and s.pos == s.tokens.len and s.mtp_pos + 1 == s.pos,
            .mistral5 => |*s| s.mtp_ready and s.pos == s.tokens.len and s.mtp_pos + 1 == s.pos,
            .mistral5_agx => |*s| s.mtp_ready and s.pos == s.tokens.len and s.mtp_pos + 1 == s.pos,
            .qwen4_agx => |*s| s.mtp_ready and s.pos == s.tokens.len and s.mtp_pos + 1 == s.pos,
        };
    }

    fn byteSize(self: *const AnyPrefixSnapshot) usize {
        return switch (self.*) {
            .qwen4 => |*s| s.tokens.len * @sizeOf(u32) + s.ple_conv_state.len + s.gdn_conv_slab.len + s.gdn_state_bank.len + s.mtp_prev_tail.len,
            .mistral5 => |*s| s.tokens.len * @sizeOf(u32) + s.gdp_state.len + s.gdp_conv.len + s.mqa_kv.len + s.mtp_kv.len + s.mtp_prev_tail.len,
            .mistral5_agx => |*s| s.tokens.len * @sizeOf(u32) + s.gdp_state.len + s.gdp_conv.len + s.mqa_kv.len + s.mtp_kv.len + s.mtp_h_tail.len,
            .qwen4_agx => |*s| s.byteSize(),
        };
    }
};

const PrefixCache = struct {
    const SYS_SLOTS: usize = 4;    // Slots 0..3: persistent cross-session system-prompt & LCP checkpoints
    const PROMPT_SLOTS: usize = 8; // Slots 4..7: 4 prompt-end checkpoints (prompt[0..N-1] for repeat & multi-turn!)
    const MAX_SNAPS: usize = 10;   // Slots 8..9: end-of-turn checkpoints (prompt + gen, never evicts prompt-end!)
    const MAX_CACHE_BYTES: usize = 2048 * 1024 * 1024; // 2 GiB RAM ceiling (anonymous turn-ends yield to prompt-ends!)
    const SYS_BUDGET_BYTES: usize = 384 * 1024 * 1024; // Cap SYS_SLOTS at 384 MiB so 51K+31K+20K prompt slots keep >= 1.66 GiB!
    allocator: std.mem.Allocator,
    max_cache_bytes: usize = MAX_CACHE_BYTES,
    sys_budget_bytes: usize = SYS_BUDGET_BYTES,
    snaps: [MAX_SNAPS]?AnyPrefixSnapshot = .{null} ** MAX_SNAPS,
    slot_session: [MAX_SNAPS]u64 = .{0} ** MAX_SNAPS,
    slot_lru: [MAX_SNAPS]u64 = .{0} ** MAX_SNAPS,
    lru_clock: u64 = 0,

    fn init(allocator: std.mem.Allocator) PrefixCache {
        return .{ .allocator = allocator };
    }

    fn deinit(self: *PrefixCache) void {
        self.clear();
    }

    fn clear(self: *PrefixCache) void {
        for (&self.snaps, 0..) |*s, i| {
            if (s.*) |*sp| {
                sp.deinit(self.allocator);
                s.* = null;
            }
            self.slot_session[i] = 0;
            self.slot_lru[i] = 0;
        }
    }

    fn totalBytes(self: *const PrefixCache) usize {
        var total: usize = 0;
        for (self.snaps) |s_opt| {
            if (s_opt) |sp| total += sp.byteSize();
        }
        return total;
    }

    fn sysBytes(self: *const PrefixCache) usize {
        var total: usize = 0;
        for (self.snaps[0..SYS_SLOTS]) |s_opt| {
            if (s_opt) |sp| total += sp.byteSize();
        }
        return total;
    }

    const EvictLimit = enum {
        all,
        anon_turn_only, // Anonymous turn-end may only evict other anonymous turn-ends (Tier 1a)
        turn_only,      // Tagged turn-end may evict any turn-end (Tier 1a + 1b), NEVER prompt-end or system!
    };

    fn enforceBudget(self: *PrefixCache, incoming_bytes: usize, protect_slot: ?usize, limit: EvictLimit) bool {
        while (self.totalBytes() + incoming_bytes > self.max_cache_bytes) {
            var victim: ?usize = null;
            var oldest_lru: u64 = std.math.maxInt(u64);
            // Tier 1a: Evict oldest ANONYMOUS (session_tag == 0) turn-end slot first!
            // Single-turn clients without X-Tako-Session never extend generated turns, whereas their
            // prompt-end slot (SYS_SLOTS..PROMPT_SLOTS) serves identical-prompt repeats (e.g. 51K + 31K + 20K).
            for (PROMPT_SLOTS..MAX_SNAPS) |i| {
                if (protect_slot != null and i == protect_slot.?) continue;
                if (self.snaps[i] != null and self.slot_session[i] == 0 and self.slot_lru[i] < oldest_lru) {
                    oldest_lru = self.slot_lru[i];
                    victim = i;
                }
            }
            // Anonymous turn-end admissions must NEVER displace a tagged turn-end, prompt-end, or system slot!
            if (victim == null and limit == .anon_turn_only) return false;
            // Tier 1b: Evict oldest remaining turn-end slot (even session-tagged) BEFORE evicting any
            // prompt-end slot! Keeps 20K + 31K + 51K prompt-end checkpoints coexisting under 2 GiB even
            // when every request sends X-Tako-Session.
            if (victim == null) {
                oldest_lru = std.math.maxInt(u64);
                for (PROMPT_SLOTS..MAX_SNAPS) |i| {
                    if (protect_slot != null and i == protect_slot.?) continue;
                    if (self.snaps[i] != null and self.slot_lru[i] < oldest_lru) {
                        oldest_lru = self.slot_lru[i];
                        victim = i;
                    }
                }
            }
            // Turn-end admissions (even tagged) yield before Tier 2: dropping a turn-end costs only the
            // generated suffix (~0.8s) vs evicting a prompt-end checkpoint (38-101s cold prefill!).
            if (victim == null and limit == .turn_only) return false;
            // Tier 2: Evict oldest prompt-end slot
            if (victim == null) {
                oldest_lru = std.math.maxInt(u64);
                for (SYS_SLOTS..PROMPT_SLOTS) |i| {
                    if (protect_slot != null and i == protect_slot.?) continue;
                    if (self.snaps[i] != null and self.slot_lru[i] < oldest_lru) {
                        oldest_lru = self.slot_lru[i];
                        victim = i;
                    }
                }
            }
            // Tier 3: Evict oldest system/LCP slot
            if (victim == null) {
                oldest_lru = std.math.maxInt(u64);
                for (0..SYS_SLOTS) |i| {
                    if (protect_slot != null and i == protect_slot.?) continue;
                    if (self.snaps[i] != null and self.slot_lru[i] < oldest_lru) {
                        oldest_lru = self.slot_lru[i];
                        victim = i;
                    }
                }
            }
            const v = victim orelse return false;
            if (self.snaps[v]) |*old| {
                old.deinit(self.allocator);
                self.snaps[v] = null;
            }
            self.slot_session[v] = 0;
            self.slot_lru[v] = 0;
        }
        return true;
    }

    fn enforceSysBudget(self: *PrefixCache, incoming_bytes: usize, protect_slot: ?usize) void {
        while (self.sysBytes() + incoming_bytes > self.sys_budget_bytes) {
            var victim: ?usize = null;
            var oldest_lru: u64 = std.math.maxInt(u64);
            for (0..SYS_SLOTS) |i| {
                if (protect_slot != null and i == protect_slot.?) continue;
                if (self.snaps[i] != null and self.slot_lru[i] < oldest_lru) {
                    oldest_lru = self.slot_lru[i];
                    victim = i;
                }
            }
            const v = victim orelse break;
            if (self.snaps[v]) |*old| {
                old.deinit(self.allocator);
                self.snaps[v] = null;
            }
            self.slot_session[v] = 0;
            self.slot_lru[v] = 0;
        }
    }

    fn findBestMatch(self: *PrefixCache, prompt_ids: []const u32, require_mtp: bool, session_tag: u64) ?usize {
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        var best_same_session: bool = false;
        for (self.snaps, 0..) |s_opt, i| {
            const sp = s_opt orelse continue;
            const toks = sp.tokensSlice();
            // Must leave at least 1 suffix token to compute next-token logits!
            if (toks.len == 0 or toks.len >= prompt_ids.len) continue;
            if (!sp.matchesMtpReq(require_mtp)) continue;
            if (std.mem.eql(u32, toks, prompt_ids[0..toks.len])) {
                const same_sess = (session_tag != 0 and self.slot_session[i] == session_tag);
                if (toks.len > best_len or (toks.len == best_len and same_sess and !best_same_session)) {
                    best_len = toks.len;
                    best_idx = i;
                    best_same_session = same_sess;
                }
            }
        }
        if (best_idx) |bi| {
            self.lru_clock +%= 1;
            self.slot_lru[bi] = self.lru_clock;
            // Also refresh any system-slot prefix of the hit so pre-tail fallback checkpoints stay warm.
            for (0..SYS_SLOTS) |si| {
                if (si == bi) continue;
                if (self.snaps[si]) |sp| {
                    const stoks = sp.tokensSlice();
                    if (stoks.len > 0 and stoks.len < best_len and std.mem.eql(u32, stoks, prompt_ids[0..stoks.len])) {
                        self.slot_lru[si] = self.lru_clock;
                    }
                }
            }
        }
        return best_idx;
    }

    const PartialLcpResult = struct {
        lcp: usize = 0,
        diverged: bool = false, // True only when a real token mismatch was observed before `limit`
    };

    /// Compute the longest common token prefix between `prompt_ids` and any existing compatible
    /// snapshot (clamped to `min(cap_len, prompt_ids.len - 1)`). Must be called BEFORE any clear/eviction
    /// and is strictly used to plan a future forward-prefill save point (never a partial restore).
    fn findBestPartialLcp(self: *const PrefixCache, prompt_ids: []const u32, require_mtp: bool, cap_len: usize) PartialLcpResult {
        if (prompt_ids.len <= 1 or cap_len == 0) return .{};
        const limit = @min(cap_len, prompt_ids.len - 1);
        var best_lcp: usize = 0;
        var best_diverged = false;
        for (self.snaps) |s_opt| {
            const sp = s_opt orelse continue;
            if (!sp.matchesMtpReq(require_mtp)) continue;
            const toks = sp.tokensSlice();
            const n = @min(toks.len, limit);
            if (n < best_lcp) continue;
            var k: usize = 0;
            while (k < n and toks[k] == prompt_ids[k]) : (k += 1) {}
            const div = (k < n);
            if (k > best_lcp or (k == best_lcp and div and !best_diverged)) {
                best_lcp = k;
                best_diverged = div;
            }
        }
        return .{ .lcp = best_lcp, .diverged = best_diverged };
    }

    fn saveSlot(self: *PrefixCache, slot: usize, snap: AnyPrefixSnapshot, session_tag: u64) void {
        var owned = snap;
        if (slot >= MAX_SNAPS) {
            owned.deinit(self.allocator);
            return;
        }
        const in_bytes = owned.byteSize();
        // Reject oversized snapshots BEFORE touching or evicting any existing slot!
        if (in_bytes > self.max_cache_bytes or (slot < SYS_SLOTS and in_bytes > self.sys_budget_bytes)) {
            owned.deinit(self.allocator);
            return;
        }
        const evict_limit: EvictLimit = if (slot >= PROMPT_SLOTS)
            (if (session_tag == 0) .anon_turn_only else .turn_only)
        else
            .all;
        // For turn-end admissions (both anonymous and tagged), verify fit BEFORE discarding the
        // destination slot so a huge turn-end never displaces higher-priority prompt-end or system slots.
        if (evict_limit != .all) {
            const old_b: usize = if (self.snaps[slot]) |old| old.byteSize() else 0;
            const net_in = in_bytes -| old_b;
            if (!self.enforceBudget(net_in, slot, evict_limit)) {
                owned.deinit(self.allocator);
                return;
            }
        }
        if (self.snaps[slot]) |*old| {
            old.deinit(self.allocator);
            self.snaps[slot] = null;
        }
        if (slot < SYS_SLOTS) self.enforceSysBudget(in_bytes, slot);
        if (!self.enforceBudget(in_bytes, slot, evict_limit)) {
            owned.deinit(self.allocator);
            return;
        }
        self.lru_clock +%= 1;
        self.snaps[slot] = owned;
        self.slot_session[slot] = session_tag;
        self.slot_lru[slot] = self.lru_clock;
    }

    /// Save a system-prompt or LCP checkpoint into dedicated slots 0..SYS_SLOTS-1 so short single-turn
    /// chats never evict long agentic system prompts. Deduplicates exact matches AND near-duplicate
    /// system/LCP checkpoints (length diff <= 64 sharing the full shorter prefix) to prevent slot churn.
    fn saveSystemPrompt(self: *PrefixCache, snap: AnyPrefixSnapshot) void {
        const snap_toks = snap.tokensSlice();
        const snap_mtp = snap.matchesMtpReq(true);
        // Exact dedup first: refresh LRU if identical system prompt already cached (never downgrade MTP->plain!)
        for (0..SYS_SLOTS) |i| {
            if (self.snaps[i]) |old| {
                if (std.mem.eql(u32, old.tokensSlice(), snap_toks)) {
                    if (old.matchesMtpReq(true) and !snap_mtp) {
                        var tmp = snap;
                        tmp.deinit(self.allocator);
                        self.lru_clock +%= 1;
                        self.slot_lru[i] = self.lru_clock;
                        return;
                    }
                    self.saveSlot(i, snap, 0);
                    return;
                }
            }
        }
        // Near-duplicate dedup: only replace an existing LONGER system slot within <= 64 tokens
        // (converges toward the shorter stable prefix without oscillating when two projects alternate,
        // and never downgrades MTP->plain!).
        for (0..SYS_SLOTS) |i| {
            if (self.snaps[i]) |old| {
                const old_toks = old.tokensSlice();
                if (snap_toks.len >= 256 and snap_toks.len <= old_toks.len and old_toks.len - snap_toks.len <= 64 and
                    std.mem.eql(u32, old_toks[0..snap_toks.len], snap_toks))
                {
                    if (old.matchesMtpReq(true) and !snap_mtp) continue;
                    self.saveSlot(i, snap, 0);
                    return;
                }
            }
        }
        // Empty slot first
        for (0..SYS_SLOTS) |i| {
            if (self.snaps[i] == null) {
                self.saveSlot(i, snap, 0);
                return;
            }
        }
        // Evict LRU system slot
        var victim: usize = 0;
        var oldest_lru: u64 = self.slot_lru[0];
        for (1..SYS_SLOTS) |i| {
            if (self.slot_lru[i] < oldest_lru) {
                oldest_lru = self.slot_lru[i];
                victim = i;
            }
        }
        self.saveSlot(victim, snap, 0);
    }

    fn saveRangeLineage(self: *PrefixCache, lo: usize, hi: usize, snap: AnyPrefixSnapshot, session_tag: u64) void {
        const snap_toks = snap.tokensSlice();
        const snap_mtp = snap.matchesMtpReq(true);
        // 1. Replace the LONGEST existing prefix lineage in [lo..hi) (never overwrite divergent prompts).
        //    Preserve MTP-ready entries if an identical-token plain snapshot arrives.
        var best_lin: ?usize = null;
        var best_lin_len: usize = 0;
        for (lo..hi) |i| {
            if (self.snaps[i]) |old| {
                const old_toks = old.tokensSlice();
                if (old_toks.len <= snap_toks.len and old_toks.len >= best_lin_len and
                    std.mem.eql(u32, old_toks, snap_toks[0..old_toks.len]))
                {
                    best_lin = i;
                    best_lin_len = old_toks.len;
                }
            }
        }
        if (best_lin) |bi| {
            const old = self.snaps[bi].?;
            if (best_lin_len == snap_toks.len and old.matchesMtpReq(true) and !snap_mtp) {
                var tmp = snap;
                tmp.deinit(self.allocator);
                self.lru_clock +%= 1;
                self.slot_lru[bi] = self.lru_clock;
                return;
            }
            self.saveSlot(bi, snap, session_tag);
            return;
        }
        // 2. Empty slot first
        for (lo..hi) |i| {
            if (self.snaps[i] == null) {
                self.saveSlot(i, snap, session_tag);
                return;
            }
        }
        // 3. True LRU eviction across [lo..hi) (never blind FIFO ring clobbering!).
        //    For an incoming anonymous turn-end (session_tag == 0), prefer evicting an existing
        //    anonymous turn-end slot before touching a session-tagged turn-end slot.
        var victim: ?usize = null;
        var oldest_lru: u64 = std.math.maxInt(u64);
        if (lo == PROMPT_SLOTS and session_tag == 0) {
            for (lo..hi) |i| {
                if (self.slot_session[i] == 0 and self.slot_lru[i] < oldest_lru) {
                    oldest_lru = self.slot_lru[i];
                    victim = i;
                }
            }
        }
        if (victim == null) {
            oldest_lru = std.math.maxInt(u64);
            for (lo..hi) |i| {
                if (self.slot_lru[i] < oldest_lru) {
                    oldest_lru = self.slot_lru[i];
                    victim = i;
                }
            }
        }
        self.saveSlot(victim orelse lo, snap, session_tag);
    }

    fn saveForSession(self: *PrefixCache, snap: AnyPrefixSnapshot, session_tag: u64) void {
        self.saveRangeLineage(SYS_SLOTS, PROMPT_SLOTS, snap, session_tag);
    }

    fn saveTurnEnd(self: *PrefixCache, snap: AnyPrefixSnapshot, session_tag: u64) void {
        self.saveRangeLineage(PROMPT_SLOTS, MAX_SNAPS, snap, session_tag);
    }

    /// Return the index of the deepest live snapshot currently resident in active KV cache.
    fn findDeepest(self: *const PrefixCache) ?usize {
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.snaps, 0..) |s_opt, i| {
            const sp = s_opt orelse continue;
            const len = sp.tokensSlice().len;
            if (len > best_len) {
                best_len = len;
                best_idx = i;
            }
        }
        return best_idx;
    }

    /// Any snapshot extending past `keep_pos` will have its VRAM KV rows overwritten by the new suffix!
    fn invalidateBeyond(self: *PrefixCache, keep_pos: usize) void {
        for (&self.snaps, 0..) |*s, i| {
            if (s.*) |*sp| {
                if (sp.tokensSlice().len > keep_pos) {
                    sp.deinit(self.allocator);
                    s.* = null;
                    self.slot_session[i] = 0;
                }
            }
        }
    }
};

const ModelFamily = enum {
    qwen4,
    mistral5,

    fn str(self: ModelFamily) []const u8 {
        return @tagName(self);
    }

    fn parameterSize(self: ModelFamily) []const u8 {
        return switch (self) {
            .qwen4 => "35B-A3B",
            .mistral5 => "95B-A7B",
        };
    }

    fn quantizationLevel(self: ModelFamily) []const u8 {
        return switch (self) {
            .qwen4 => "oQ4e",
            .mistral5 => "MXFP4",
        };
    }
};

const ServeEngine = union(enum) {
    nv: *qwen4.Qwen4Nv,
    amd: *qwen4_amd.Qwen4Amd,
    m5_nv: *mistral5.Mistral5Nv,
    m5_agx: *mistral5_agx.Mistral5Agx,
    q4_agx: *qwen4_agx.Qwen4Agx,

    /// Model family: selects chat template, tokenizer, think tokens, stream parser and
    /// the reasoning-effort -> ThinkingBudget map. Independent of backend/cache semantics.
    fn family(self: ServeEngine) ModelFamily {
        return switch (self) {
            .nv, .amd, .q4_agx => .qwen4,
            .m5_nv, .m5_agx => .mistral5,
        };
    }

    fn isMistral5(self: ServeEngine) bool {
        return self.family() == .mistral5;
    }

    /// True when every PrefixSnapshot fully owns its recurrent + KV state (no live-slab aliasing),
    /// so several conversations can coexist in PrefixCache, misses keep other slots, and the
    /// LCP / penultimate / turn-end checkpoint plan applies. Discrete-GPU Qwen4 (nv/amd) instead
    /// keeps a single live prefix and spills to the device kv_archive.
    fn selfContainedSnapshots(self: ServeEngine) bool {
        return switch (self) {
            .m5_nv, .m5_agx, .q4_agx => true,
            .nv, .amd => false,
        };
    }

    /// Largest prefill batch the engine accepts per call (used for abort-friendly chunking).
    fn maxBatch(self: ServeEngine, fallback: usize) usize {
        return switch (self) {
            .amd => qwen4_amd.MAX_BATCH,
            .m5_nv => mistral5.MAX_BATCH,
            .m5_agx => mistral5_agx.MAX_BATCH,
            .q4_agx => qwen4_agx.MAX_BATCH,
            .nv => fallback,
        };
    }

    /// Engines whose MTP-observing prefill takes (compute_logits, next_tok_hint) per chunk.
    fn hasMtpChunkPrefill(self: ServeEngine) bool {
        return self == .m5_agx or self == .q4_agx;
    }

    fn vocabSize(self: ServeEngine) u32 {
        return switch (self.family()) {
            .mistral5 => mistral5.VOCAB,
            .qwen4 => qwen4.VOCAB,
        };
    }

    fn isDeviceFaulted(self: ServeEngine) bool {
        return switch (self) {
            .nv => |m| m.isDeviceFaulted(),
            .amd => |m| m.isDeviceFaulted(),
            .m5_nv => |m| m.isDeviceFaulted(),
            .m5_agx => |m| m.isDeviceFaulted(),
            .q4_agx => |m| m.isDeviceFaulted(),
        };
    }

    fn isPoisoned(self: ServeEngine) bool {
        return switch (self) {
            .nv => |m| m.poisoned,
            .amd => |m| m.poisoned,
            .m5_nv => |m| m.poisoned,
            .m5_agx => |m| m.poisoned,
            .q4_agx => |m| m.poisoned,
        };
    }

    fn kvQ8(self: ServeEngine) bool {
        return switch (self) {
            .nv => |m| m.kv_q8,
            .amd, .q4_agx => true,
            .m5_nv, .m5_agx => false,
        };
    }

    fn hasMtp(self: ServeEngine) bool {
        return switch (self) {
            .nv => |m| m.mtp != null,
            .amd => |m| m.mtp != null,
            .m5_nv => |m| m.hasMtp(),
            .m5_agx => |m| m.mtp != null,
            .q4_agx => |m| m.mtp != null,
        };
    }

    fn anePrefillActive(self: ServeEngine) bool {
        return switch (self) {
            .m5_agx => |m| m.isAnePrefillActive(),
            .q4_agx => |m| m.isAnePrefillActive(),
            else => false,
        };
    }

    fn aneChunksExecuted(self: ServeEngine) u64 {
        return switch (self) {
            .m5_agx => |m| m.aneChunksExecuted(),
            .q4_agx => |m| m.aneChunksExecuted(),
            else => 0,
        };
    }

    fn maxCtx(self: ServeEngine) u32 {
        return switch (self) {
            .nv => |m| m.max_ctx,
            .amd => |m| m.max_ctx,
            .m5_nv => |m| m.max_ctx,
            .m5_agx => |m| m.max_ctx,
            .q4_agx => |m| m.max_ctx,
        };
    }

    fn curPos(self: ServeEngine) u32 {
        return switch (self) {
            .nv => |m| m.pos,
            .amd => |m| m.pos,
            .m5_nv => |m| m.pos,
            .m5_agx => |m| m.pos,
            .q4_agx => |m| m.pos,
        };
    }

    fn curMtpPos(self: ServeEngine) u32 {
        return switch (self) {
            .nv => |m| m.mtp_pos,
            .amd => |m| m.mtp_pos,
            .m5_nv => |m| m.mtp_pos,
            .m5_agx => |m| m.mtp_pos,
            .q4_agx => |m| m.mtp_pos,
        };
    }

    fn markPoisoned(self: ServeEngine) void {
        switch (self) {
            .nv => |m| m.poisoned = true,
            .amd => |m| m.poisoned = true,
            .m5_nv => |m| m.poisoned = true,
            .m5_agx => |m| m.poisoned = true,
            .q4_agx => |m| m.poisoned = true,
        }
    }

    fn storeTotalBytes(self: ServeEngine) u64 {
        return switch (self) {
            .nv => |m| m.store.total_bytes + (if (m.tier_mgr) |tm| tm.stats.vram_bytes + tm.stats.host_bytes else 0),
            .amd => |m| m.store.vram_bytes + m.store.gtt_bytes,
            .m5_nv => |m| m.ws.total_bytes + m.tier.stats.vram_bytes + m.tier.stats.host_bytes,
            .m5_agx => |m| m.wstore.totalBytes(),
            .q4_agx => |m| m.wstore.totalBytes(),
        };
    }

    fn storeVramBytes(self: ServeEngine) u64 {
        return switch (self) {
            .nv => |m| m.store.vram_bytes + (if (m.tier_mgr) |tm| tm.stats.vram_bytes else 0),
            .amd => |m| m.store.vram_bytes,
            .m5_nv => |m| m.ws.vram_bytes + m.lm_cs_buf.size + m.tier.stats.vram_bytes,
            .m5_agx => |m| m.wstore.totalBytes(),
            .q4_agx => |m| m.wstore.totalBytes(),
        };
    }

    fn scrubSessionMemoryChecked(self: ServeEngine) !void {
        return switch (self) {
            .nv => |m| m.scrubSessionMemoryChecked(),
            .amd => |m| m.scrubSessionMemoryChecked(),
            .m5_nv => |m| m.scrubSessionMemoryChecked(),
            .m5_agx => |m| m.scrubSessionMemoryChecked(),
            .q4_agx => |m| m.scrubSessionMemoryChecked(),
        };
    }

    fn scrubRequestMemoryChecked(self: ServeEngine) !void {
        return switch (self) {
            .m5_nv => |m| m.scrubRequestMemoryChecked(),
            else => self.scrubSessionMemoryChecked(),
        };
    }

    fn setCandDelta(self: ServeEngine, delta: f32) void {
        switch (self) {
            .nv => |m| m.setCandDelta(delta),
            .amd => |m| m.setCandDelta(delta),
            .m5_nv => |m| m.setCandDelta(delta),
            .m5_agx => |m| m.setCandDelta(delta),
            .q4_agx => |m| m.setCandDelta(delta),
        }
    }

    fn setLmForceFull(self: ServeEngine, force: bool) void {
        switch (self) {
            .m5_agx => |m| m.setLmForceFull(force),
            .q4_agx => |m| m.setLmForceFull(force),
            else => {},
        }
    }

    fn resetCache(self: ServeEngine) !void {
        return switch (self) {
            .nv => |m| m.resetCache(),
            .amd => |m| m.resetCache(),
            .m5_nv => |m| m.resetCache(),
            .m5_agx => |m| m.resetCache(),
            .q4_agx => |m| m.resetCache(),
        };
    }

    fn restorePrefixSnapshot(self: ServeEngine, snap: *const AnyPrefixSnapshot) !void {
        return switch (self) {
            .nv => |m| switch (snap.*) {
                .qwen4 => |*s| m.restorePrefixSnapshot(s),
                else => error.UnsupportedOperation,
            },
            .amd => |m| switch (snap.*) {
                .qwen4 => |*s| m.restorePrefixSnapshot(s),
                else => error.UnsupportedOperation,
            },
            .m5_nv => |m| switch (snap.*) {
                .mistral5 => |*s| m.restorePrefixSnapshot(s),
                else => error.UnsupportedOperation,
            },
            .m5_agx => |m| switch (snap.*) {
                .mistral5_agx => |*s| m.restoreAgxPrefixSnapshot(s),
                else => error.UnsupportedOperation,
            },
            .q4_agx => |m| switch (snap.*) {
                .qwen4_agx => |*s| m.restoreAgxPrefixSnapshot(s),
                else => error.UnsupportedOperation,
            },
        };
    }

    fn capturePrefixSnapshot(self: ServeEngine, allocator: std.mem.Allocator, toks: []const u32, observe_mtp: bool) !AnyPrefixSnapshot {
        return switch (self) {
            .nv => |m| .{ .qwen4 = try m.capturePrefixSnapshot(allocator, toks, observe_mtp) },
            .amd => |m| .{ .qwen4 = try m.capturePrefixSnapshot(allocator, toks, observe_mtp) },
            .m5_nv => |m| .{ .mistral5 = try m.capturePrefixSnapshot(allocator, toks) },
            .m5_agx => |m| .{ .mistral5_agx = try m.captureAgxPrefixSnapshot(allocator, toks, observe_mtp) },
            .q4_agx => |m| .{ .qwen4_agx = try m.captureAgxPrefixSnapshot(allocator, toks, observe_mtp) },
        };
    }

    fn findBestArchiveMatch(self: ServeEngine, prompt_ids: []const u32, require_mtp: bool, session_tag: u64) ?qwen4.kv_archive.ArchiveMatch {
        return switch (self) {
            .nv => |m| m.findBestArchiveMatch(prompt_ids, require_mtp, session_tag),
            .amd => |m| m.findBestArchiveMatch(prompt_ids, require_mtp, session_tag),
            .m5_nv, .m5_agx, .q4_agx => null,
        };
    }

    fn archiveLiveSnapshot(self: ServeEngine, snap: *const AnyPrefixSnapshot, session_tag: u64, pinned_slot: ?usize) !bool {
        return switch (self) {
            .nv => |m| switch (snap.*) {
                .qwen4 => |*s| m.archiveLiveSnapshot(s, session_tag, pinned_slot),
                else => false,
            },
            .amd => |m| switch (snap.*) {
                .qwen4 => |*s| m.archiveLiveSnapshot(s, session_tag, pinned_slot),
                else => false,
            },
            .m5_nv, .m5_agx, .q4_agx => false,
        };
    }

    fn restoreFromKvArchive(self: ServeEngine, slot: usize) !qwen4.kv_archive.RestoreInfo {
        return switch (self) {
            .nv => |m| m.restoreFromKvArchive(slot),
            .amd => |m| m.restoreFromKvArchive(slot),
            .m5_nv, .m5_agx, .q4_agx => error.UnsupportedOperation,
        };
    }

    fn cloneArchiveSnapshotForLive(self: ServeEngine, slot: usize, allocator: std.mem.Allocator) !qwen4.Qwen4Nv.ClonedLiveSnap {
        return switch (self) {
            .nv => |m| m.cloneArchiveSnapshotForLive(slot, allocator),
            .amd => |m| m.cloneArchiveSnapshotForLive(slot, allocator),
            .m5_nv, .m5_agx, .q4_agx => error.UnsupportedOperation,
        };
    }

    fn clearKvArchive(self: ServeEngine) !void {
        return switch (self) {
            .nv => |m| m.clearKvArchiveChecked(),
            .amd => |m| m.clearKvArchive(),
            .m5_nv, .m5_agx, .q4_agx => {},
        };
    }

    fn prefillForMtp(self: ServeEngine, toks: []const u32) !qwen4.StepResult {
        return switch (self) {
            .nv => |m| m.prefillForMtp(toks),
            .amd => |m| blk: {
                const r = try m.prefillForMtp(toks);
                break :blk .{ .next_tok = r.next_tok, .max_logit = r.max_logit, .dispatches = r.dispatches };
            },
            .m5_agx => |m| blk: {
                const r = try m.prefillForMtp(toks);
                break :blk .{ .next_tok = r.next_tok, .max_logit = r.max_logit, .dispatches = r.dispatches };
            },
            .q4_agx => |m| m.prefillForMtp(toks),
            .m5_nv => |m| blk: {
                const r = try m.prefillTokens(toks, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = m.lastMaxLogit(), .dispatches = 0 };
            },
        };
    }

    fn prefillForMtpChunk(self: ServeEngine, toks: []const u32, compute_logits: bool, next_tok_hint: ?u32) !qwen4.StepResult {
        return switch (self) {
            .m5_agx => |m| blk: {
                const r = try m.prefillForMtpChunk(toks, compute_logits, next_tok_hint);
                break :blk .{ .next_tok = r.next_tok, .max_logit = r.max_logit, .dispatches = r.dispatches };
            },
            .q4_agx => |m| m.prefillForMtpChunk(toks, compute_logits, next_tok_hint),
            else => self.prefillForMtp(toks),
        };
    }

    fn mtpDraftInitial(self: ServeEngine, anchor: u32) !u32 {
        return switch (self) {
            .nv => |m| m.mtpDraftInitial(anchor),
            .amd => |m| m.mtpDraftInitial(anchor),
            .m5_agx => |m| m.mtpDraftInitial(anchor),
            .q4_agx => |m| m.mtpDraftInitial(anchor),
            .m5_nv => |m| m.mtpDraftInitial(anchor),
        };
    }

    fn stepVerifyAndDraft(self: ServeEngine, anchor: u32, draft: u32) !qwen4.VerifyDraftResult {
        return switch (self) {
            .nv => |m| m.stepVerifyAndDraft(anchor, draft),
            .amd => |m| blk: {
                const r = try m.stepVerifyAndDraft(anchor, draft);
                break :blk .{
                    .tok0 = r.tok0,
                    .tok1 = r.tok1,
                    .logit0 = r.logit0,
                    .logit1 = r.logit1,
                    .spec_next_draft = r.spec_next_draft,
                    .dispatches = r.dispatches,
                };
            },
            .m5_agx => |m| blk: {
                const r = try m.stepVerifyAndDraft(anchor, draft);
                break :blk .{
                    .tok0 = r.tok0,
                    .tok1 = r.tok1,
                    .logit0 = r.logit0,
                    .logit1 = r.logit1,
                    .spec_next_draft = r.spec_next_draft,
                    .dispatches = r.dispatches,
                };
            },
            .q4_agx => |m| m.stepVerifyAndDraft(anchor, draft),
            .m5_nv => error.UnsupportedOperation,
        };
    }

    fn commitFastAccept(self: ServeEngine, pos0: u32) void {
        switch (self) {
            .nv => |m| m.commitFastAccept(pos0),
            .amd => |m| m.commitFastAccept(pos0),
            .m5_agx => |m| m.commitFastAccept(pos0),
            .q4_agx => |m| m.commitFastAccept(pos0),
            .m5_nv => {},
        }
    }

    fn mtpRollbackAndDraft(self: ServeEngine, pos0: u32, bonus_tok: u32, draft_next: bool) !u32 {
        return switch (self) {
            .nv => |m| m.mtpRollbackAndDraft(pos0, bonus_tok, draft_next),
            .amd => |m| m.mtpRollbackAndDraft(pos0, bonus_tok, draft_next),
            .m5_agx => |m| m.mtpRollbackAndDraft(pos0, bonus_tok, draft_next),
            .q4_agx => |m| m.mtpRollbackAndDraft(pos0, bonus_tok, draft_next),
            .m5_nv => error.UnsupportedOperation,
        };
    }

    fn mtpRedraftSlot1(self: ServeEngine, mtp_pos_target: u32, sampled_tok1: u32) !u32 {
        return switch (self) {
            .nv => |m| m.mtpRedraftSlot1(mtp_pos_target, sampled_tok1),
            .amd => |m| m.mtpRedraftSlot1(mtp_pos_target, sampled_tok1),
            .m5_agx => |m| m.mtpRedraftSlot1(mtp_pos_target, sampled_tok1),
            .q4_agx => |m| m.mtpRedraftSlot1(mtp_pos_target, sampled_tok1),
            .m5_nv => error.UnsupportedOperation,
        };
    }

    fn prefillChunkPlain(self: ServeEngine, toks: []const u32, compute_logits: bool) !qwen4.StepResult {
        return switch (self) {
            .m5_nv => |m| blk: {
                const r = try m.forwardBatch(toks, compute_logits, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = if (compute_logits) m.lastMaxLogit() else 0.0, .dispatches = 0 };
            },
            .m5_agx => |m| blk: {
                const r = try m.forwardBatch(toks, compute_logits, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = if (compute_logits) m.lastMaxLogit() else 0.0, .dispatches = 0 };
            },
            .q4_agx => |m| m.prefillBatch(toks, compute_logits),
            else => self.prefillPlain(toks),
        };
    }

    fn prefillPlain(self: ServeEngine, toks: []const u32) !qwen4.StepResult {
        return switch (self) {
            .nv => |m| m.prefill(toks, .flat),
            .amd => |m| blk: {
                const r = try m.prefill(toks);
                break :blk .{ .next_tok = r.next_tok, .max_logit = r.max_logit, .dispatches = r.dispatches };
            },
            .m5_nv => |m| blk: {
                const r = try m.prefillTokens(toks, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = m.lastMaxLogit(), .dispatches = 0 };
            },
            .m5_agx => |m| blk: {
                const r = try m.prefillTokens(toks, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = m.lastMaxLogit(), .dispatches = 0 };
            },
            .q4_agx => |m| m.prefillBatch(toks, true),
        };
    }

    fn stepOnePlain(self: ServeEngine, tok: u32) !qwen4.StepResult {
        return switch (self) {
            .nv => |m| m.stepOne(tok, .flat),
            .amd => |m| blk: {
                const r = try m.stepOne(tok);
                break :blk .{ .next_tok = r.next_tok, .max_logit = r.max_logit, .dispatches = r.dispatches };
            },
            .m5_nv => |m| blk: {
                const r = try m.decodeOne(tok, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = m.lastMaxLogit(), .dispatches = 0 };
            },
            .m5_agx => |m| blk: {
                const r = try m.decodeOne(tok, null, null, null);
                break :blk .{ .next_tok = r.token_id, .max_logit = m.lastMaxLogit(), .dispatches = 0 };
            },
            .q4_agx => |m| m.stepOne(tok),
        };
    }

    fn buildDistForSlot(self: ServeEngine, slot: usize, cfg: sampler.SampleConfig, seen: ?*const std.AutoHashMapUnmanaged(u32, u32)) !sampler.FilteredDist {
        return switch (self) {
            .nv => |m| m.buildDistForSlot(slot, cfg, seen),
            .amd => |m| m.buildDistForSlot(slot, cfg, seen),
            .m5_nv => |m| m.buildDistForSlot(slot, cfg, seen),
            .m5_agx => |m| m.buildDistForSlot(slot, cfg, seen),
            .q4_agx => |m| m.buildDistForSlot(slot, cfg, seen),
        };
    }
};

const UnifiedStreamParser = union(enum) {
    qwen4: chat_mod.Qwen4StreamParser,
    mistral5: m5_tpl.Mistral5StreamParser,

    fn deinit(self: *UnifiedStreamParser) void {
        switch (self.*) {
            .qwen4 => |*p| p.deinit(),
            .mistral5 => |*p| p.deinit(),
        }
    }

    fn feed(self: *UnifiedStreamParser, tok_id: u32) !chat_mod.StreamEvent {
        return switch (self.*) {
            .qwen4 => |*p| p.feed(tok_id),
            .mistral5 => |*p| p.feed(tok_id),
        };
    }

    fn curState(self: *const UnifiedStreamParser) chat_mod.StreamState {
        return switch (self.*) {
            .qwen4 => |*p| p.state,
            .mistral5 => |*p| switch (p.state) {
                .reasoning => .reasoning,
                .normal => .normal,
                .tool_name, .tool_call_id, .tool_args => .tool_call,
            },
        };
    }
};

const SystemCheckpointPlan = struct {
    cuts: [3]usize = .{ 0, 0, 0 },
    len: usize = 0,

    fn slice(self: *const SystemCheckpointPlan) []const usize {
        return self.cuts[0..self.len];
    }

    fn push(self: *SystemCheckpointPlan, pos: usize) void {
        if (self.len > 0 and pos <= self.cuts[self.len - 1]) return;
        if (self.len < self.cuts.len) {
            self.cuts[self.len] = pos;
            self.len += 1;
        }
    }
};

/// Default ThinkingBudget per model family when the request and server give none.
/// - Mistral 5 Nano: always budgeted (low/minimal/none/off=512, medium=1536, high=2048, max/xhigh=runway;
///   thinking disabled=256; unspecified=1536) so short Q&A never rambles for thousands of tokens.
/// - Qwen4: the chat template already conditions reasoning length on the effort line, so only an
///   explicit low/minimal (1024) or medium (2048) effort adds a soft cap; unspecified, none/off and
///   high/xhigh keep the previous uncapped behaviour on every backend.
fn defaultThinkingBudget(family: ModelFamily, reasoning_effort: ?[]const u8, enable_thinking: ?bool) ?u32 {
    const eq = std.mem.eql;
    switch (family) {
        .mistral5 => {
            if (reasoning_effort) |re| {
                if (eq(u8, re, "low") or eq(u8, re, "minimal") or eq(u8, re, "none") or eq(u8, re, "off")) return 512;
                if (eq(u8, re, "medium")) return 1536;
                if (eq(u8, re, "high")) return 2048;
                return null; // "max" / "xhigh" -> full reserve-based runway
            }
            if (enable_thinking == false) return 256;
            return 1536;
        },
        .qwen4 => {
            const re = reasoning_effort orelse return null;
            if (eq(u8, re, "low") or eq(u8, re, "minimal")) return 1024;
            if (eq(u8, re, "medium")) return 2048;
            return null;
        },
    }
}

/// Plan sorted, deduplicated forward-prefill system/LCP checkpoint positions strictly inside
/// `(cached_tokens, prompt_len - 1]`.
/// - For Mistral 5 long system prompts (`sys_end >= 1024`), schedules a 512-aligned `+ 1` pre-tail
///   cut (e.g. 1537 for 2050-tok prompts so MTP `len - 1 = 1536 = 1024 + 512` has zero cascade!)
///   so a new session with a volatile date/cwd tail immediately hits ~75% cache on Session 2.
/// - When `best_lcp` detects a longer stable prefix shared with a prior session, backs off by 24
///   tokens (to survive hour/timestamp-digit drift) and aligns `(cut - 1 - base)` to a multiple of
///   64 tokens, so Session 3+ hits ~92-97% cache (~0.45s TTFT) with zero cascade.
/// - Skips saving the volatile `sys_end` tail when already within 160 tokens of a stable checkpoint.
fn planSystemCheckpoints(
    cached_tokens: usize,
    sys_end: usize,
    sys_msg_end: usize,
    best_lcp: usize,
    lcp_diverged: bool,
    prompt_len: usize,
    multi_checkpoint: bool, // self-contained snapshots: pre-tail + LCP + sys_end plan
) SystemCheckpointPlan {
    var plan: SystemCheckpointPlan = .{};
    if (prompt_len <= 1) return plan;
    const max_cut = prompt_len - 1;

    if (!multi_checkpoint) {
        if (sys_end > cached_tokens and sys_end <= max_cut and sys_end >= 16) {
            plan.push(sys_end);
        }
        return plan;
    }

    // Compute pre-tail and LCP candidates independently so an earlier LCP (< pre_tail) is never suppressed,
    // then sort and deduplicate. Anchor pre_tail on `sys_msg_end` (end of [SYSTEM_PROMPT] before
    // [AVAILABLE_TOOLS]/[MODEL_SETTINGS]) when present so agents with dynamic cwd/date at the end of their
    // system message immediately hit cache on Session 2! Align LCP to an absolute multiple of 64 (e.g. 1920)
    // so Session 3+ crosses the DSA_TOPK=2048 boundary cleanly.
    var cands: [2]usize = .{ 0, 0 };
    var n_cands: usize = 0;

    const pre_anchor: usize = if (sys_msg_end >= 512) sys_msg_end else sys_end;
    if (pre_anchor >= 1024) {
        const pre_tail = ((pre_anchor - 128) / 512) * 512 + 1;
        if (pre_tail > cached_tokens + 128 and pre_tail + 128 <= pre_anchor and pre_tail <= max_cut) {
            cands[n_cands] = pre_tail;
            n_cands += 1;
        }
    }
    if (best_lcp >= 256 and best_lcp > cached_tokens + 64) {
        const raw = best_lcp -| 24;
        const aligned = (raw / 64) * 64;
        if (aligned >= cached_tokens + 64 and aligned <= max_cut) {
            cands[n_cands] = aligned;
            n_cands += 1;
        }
    }
    if (n_cands == 2 and cands[0] > cands[1]) {
        const tmp = cands[0];
        cands[0] = cands[1];
        cands[1] = tmp;
    }

    var cursor = cached_tokens;
    for (cands[0..n_cands]) |c| {
        if (c >= cursor + 64) {
            plan.push(c);
            cursor = c;
        }
    }

    // 3. Exact sys_end checkpoint: skip when already within 160 tokens of a cached/LCP checkpoint,
    //    OR when a prior session observed a real token mismatch strictly before sys_end (volatile tail!).
    const sys_tail_volatile = (lcp_diverged and best_lcp >= 256 and best_lcp + 32 < sys_end);
    if (!sys_tail_volatile and sys_end >= 16 and sys_end <= max_cut and sys_end > cursor) {
        if (cursor == 0 or sys_end > cursor + 160) {
            plan.push(sys_end);
        }
    }

    return plan;
}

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
};

fn sendOpenAiSseDelta(
    fd: i32,
    allocator: std.mem.Allocator,
    cmpl_id: []const u8,
    created: i64,
    model_name: []const u8,
    is_completions: bool,
    field: []const u8,
    text: []const u8,
) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try out.appendSlice(allocator, "data: {\"id\":");
    try chat_mod.appendJsonString(&out, allocator, cmpl_id);
    var b: [192]u8 = undefined;
    const obj_str = if (is_completions) "text_completion" else "chat.completion.chunk";
    const mid = try std.fmt.bufPrint(&b, ",\"object\":\"{s}\",\"created\":{d},\"model\":", .{ obj_str, created });
    try out.appendSlice(allocator, mid);
    try chat_mod.appendJsonString(&out, allocator, model_name);
    if (is_completions) {
        try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"text\":");
        try chat_mod.appendJsonString(&out, allocator, text);
        try out.appendSlice(allocator, ",\"finish_reason\":null}]}\n\n");
    } else {
        try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"delta\":{\"");
        try out.appendSlice(allocator, field);
        try out.appendSlice(allocator, "\":");
        try chat_mod.appendJsonString(&out, allocator, text);
        try out.appendSlice(allocator, "},\"finish_reason\":null}]}\n\n");
    }
    try writeAll(fd, out.items);
}

fn sendOpenAiSseToolCall(
    fd: i32,
    allocator: std.mem.Allocator,
    cmpl_id: []const u8,
    created: i64,
    model_name: []const u8,
    tc_idx: usize,
    tc: EmittedTc,
) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try out.appendSlice(allocator, "data: {\"id\":");
    try chat_mod.appendJsonString(&out, allocator, cmpl_id);
    var b: [192]u8 = undefined;
    const mid = try std.fmt.bufPrint(&b, ",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
    try out.appendSlice(allocator, mid);
    try chat_mod.appendJsonString(&out, allocator, model_name);
    const tc_hdr = try std.fmt.bufPrint(&b, ",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":", .{tc_idx});
    try out.appendSlice(allocator, tc_hdr);
    try chat_mod.appendJsonString(&out, allocator, tc.id);
    try out.appendSlice(allocator, ",\"type\":\"function\",\"function\":{\"name\":");
    try chat_mod.appendJsonString(&out, allocator, tc.name);
    try out.appendSlice(allocator, ",\"arguments\":");
    try chat_mod.appendJsonString(&out, allocator, tc.args);
    try out.appendSlice(allocator, "}}]},\"finish_reason\":null}]}\n\n");
    try writeAll(fd, out.items);
}

fn sendOllamaStreamDelta(
    fd: i32,
    allocator: std.mem.Allocator,
    model_name: []const u8,
    is_generate: bool,
    is_thinking: bool,
    text: []const u8,
) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    var ts_b: [32]u8 = undefined;
    const ts = formatIso8601Utc(unixSec(), &ts_b);
    try out.appendSlice(allocator, "{\"model\":");
    try chat_mod.appendJsonString(&out, allocator, model_name);
    try out.appendSlice(allocator, ",\"created_at\":\"");
    try out.appendSlice(allocator, ts);
    if (is_generate) {
        if (is_thinking) {
            try out.appendSlice(allocator, "\",\"response\":\"\",\"thinking\":");
            try chat_mod.appendJsonString(&out, allocator, text);
            try out.appendSlice(allocator, ",\"done\":false}\n");
        } else {
            try out.appendSlice(allocator, "\",\"response\":");
            try chat_mod.appendJsonString(&out, allocator, text);
            try out.appendSlice(allocator, ",\"done\":false}\n");
        }
    } else {
        if (is_thinking) {
            try out.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"thinking\":");
            try chat_mod.appendJsonString(&out, allocator, text);
            try out.appendSlice(allocator, "},\"done\":false}\n");
        } else {
            try out.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":");
            try chat_mod.appendJsonString(&out, allocator, text);
            try out.appendSlice(allocator, "},\"done\":false}\n");
        }
    }
    try writeAll(fd, out.items);
}

fn sendOllamaStreamToolCall(
    fd: i32,
    allocator: std.mem.Allocator,
    model_name: []const u8,
    tc: EmittedTc,
) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    var ts_b: [32]u8 = undefined;
    const ts = formatIso8601Utc(unixSec(), &ts_b);
    try out.appendSlice(allocator, "{\"model\":");
    try chat_mod.appendJsonString(&out, allocator, model_name);
    try out.appendSlice(allocator, ",\"created_at\":\"");
    try out.appendSlice(allocator, ts);
    try out.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":{\"name\":");
    try chat_mod.appendJsonString(&out, allocator, tc.name);
    try out.appendSlice(allocator, ",\"arguments\":");
    const trimmed = std.mem.trim(u8, tc.args, " \t\r\n");
    if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
        try out.appendSlice(allocator, trimmed);
    } else {
        try out.appendSlice(allocator, "{}");
    }
    try out.appendSlice(allocator, "}}]},\"done\":false}\n");
    try writeAll(fd, out.items);
}

fn sendHealthResponse(st: *const ServerState, fd: i32) void {
    const healthy = !st.unhealthy and !st.engine.isDeviceFaulted() and !st.engine.isPoisoned();
    var buf: [896]u8 = undefined;
    const body = std.fmt.bufPrint(
        &buf,
        "{{\"status\":\"{s}\",\"backend\":\"{s}\",\"device\":\"{s}\",\"isa\":\"{s}\",\"model\":\"{s}\",\"family\":\"{s}\",\"kv_cache\":\"{s}\",\"mtp\":{},\"max_ctx\":{d},\"last_tok_s\":{d:.1},\"last_prompt_tokens\":{d},\"last_cached_tokens\":{d}{s}{s}{s}}}",
        .{
            if (healthy) "ok" else "unhealthy",
            st.backend_name,
            st.dev_name,
            st.dev_isa,
            st.cfg.model_name,
            st.engine.family().str(),
            if (st.engine.kvQ8()) "Q8_0" else "BF16",
            st.cfg.use_mtp and st.engine.hasMtp(),
            st.engine.maxCtx(),
            st.last_tok_s,
            st.last_prompt_tokens,
            st.last_cached_tokens,
            if (st.cfg.amd_layer_slice) ",\"layer_slice\":true" else "",
            if (st.cfg.hybrid_moe) ",\"hybrid_moe\":true" else "",
            if (st.cfg.ane_prefill)
                (if (st.engine.anePrefillActive()) ",\"ane_prefill\":true" else ",\"ane_prefill\":false")
            else
                "",
        },
    ) catch return;
    sendHttpResponse(fd, if (healthy) "200 OK" else "503 Service Unavailable", "application/json", body, st.cfg.cors_origin);
}

fn sendOpenAiModelsResponse(st: *const ServerState, fd: i32) void {
    const allocator = st.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    out.appendSlice(allocator, "{\"object\":\"list\",\"data\":[") catch return;
    const appendOne = struct {
        fn f(o: *std.ArrayList(u8), alloc: std.mem.Allocator, name: []const u8, created: i64, fam: ModelFamily, first: bool) !void {
            if (!first) try o.append(alloc, ',');
            try o.appendSlice(alloc, "{\"id\":");
            try chat_mod.appendJsonString(o, alloc, name);
            var b: [160]u8 = undefined;
            const s = try std.fmt.bufPrint(&b, ",\"object\":\"model\",\"created\":{d},\"owned_by\":\"tako\",\"family\":\"{s}\"}}", .{ created, fam.str() });
            try o.appendSlice(alloc, s);
        }
    }.f;
    const fam = st.engine.family();
    appendOne(&out, allocator, st.cfg.model_name, st.started_at, fam, true) catch return;
    for (st.cfg.model_aliases) |al| {
        if (std.mem.eql(u8, al, st.cfg.model_name)) continue;
        appendOne(&out, allocator, al, st.started_at, fam, false) catch return;
    }
    out.appendSlice(allocator, "]}") catch return;
    sendHttpResponse(fd, "200 OK", "application/json", out.items, st.cfg.cors_origin);
}

fn sendOllamaModelsResponse(st: *const ServerState, fd: i32, is_ps: bool) void {
    const allocator = st.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    var ts_b: [32]u8 = undefined;
    const mod_at = formatIso8601Utc(st.started_at, &ts_b);
    const sz = st.engine.storeTotalBytes();
    const vram_sz = st.engine.storeVramBytes();

    const appendOne = struct {
        fn f(o: *std.ArrayList(u8), alloc: std.mem.Allocator, name: []const u8, digest: []const u8, s_sz: u64, v_sz: u64, mod: []const u8, fam: ModelFamily, ps: bool, first: bool) !void {
            if (!first) try o.append(alloc, ',');
            try o.appendSlice(alloc, "{\"name\":");
            try chat_mod.appendJsonString(o, alloc, name);
            try o.appendSlice(alloc, ",\"model\":");
            try chat_mod.appendJsonString(o, alloc, name);
            var b: [512]u8 = undefined;
            if (ps) {
                const tail = try std.fmt.bufPrint(
                    &b,
                    ",\"size\":{d},\"digest\":\"{s}\",\"size_vram\":{d},\"expires_at\":\"2099-01-01T00:00:00Z\",\"details\":{{\"format\":\"safetensors\",\"family\":\"{s}\",\"parameter_size\":\"{s}\",\"quantization_level\":\"{s}\"}}}}",
                    .{ s_sz, digest, v_sz, fam.str(), fam.parameterSize(), fam.quantizationLevel() },
                );
                try o.appendSlice(alloc, tail);
            } else {
                const tail = try std.fmt.bufPrint(
                    &b,
                    ",\"modified_at\":\"{s}\",\"size\":{d},\"digest\":\"{s}\",\"details\":{{\"format\":\"safetensors\",\"family\":\"{s}\",\"parameter_size\":\"{s}\",\"quantization_level\":\"{s}\"}}}}",
                    .{ mod, s_sz, digest, fam.str(), fam.parameterSize(), fam.quantizationLevel() },
                );
                try o.appendSlice(alloc, tail);
            }
        }
    }.f;

    out.appendSlice(allocator, "{\"models\":[") catch return;
    appendOne(&out, allocator, st.cfg.model_name, &st.model_digest, sz, vram_sz, mod_at, st.engine.family(), is_ps, true) catch return;
    for (st.cfg.model_aliases) |al| {
        if (std.mem.eql(u8, al, st.cfg.model_name)) continue;
        appendOne(&out, allocator, al, &st.model_digest, sz, vram_sz, mod_at, st.engine.family(), is_ps, false) catch return;
    }
    out.appendSlice(allocator, "]}") catch return;
    sendHttpResponse(fd, "200 OK", "application/json", out.items, st.cfg.cors_origin);
}

fn handlePreStreamFault(st: *ServerState, fd: i32, allocator: std.mem.Allocator, msg: []const u8, cors: ?[]const u8) void {
    st.prefix_cache.clear();
    st.unhealthy = true;
    sendJsonError(fd, allocator, "503 Service Unavailable", msg, cors);
    if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
}

fn handleInferenceRequest(st: *ServerState, fd: i32, req_body: []const u8, mode: ApiMode, owner: OwnerId, hdr_session_key: ?[]const u8) void {
    var zero_alloc = ZeroingAllocator{ .child = st.allocator };
    const allocator = zero_alloc.allocator();
    const cors = st.cfg.cors_origin;
    const is_ollama = mode.isOllama();

    if (st.unhealthy or st.engine.isDeviceFaulted()) {
        handlePreStreamFault(st, fd, allocator, "GPU engine unhealthy; restart required", cors);
        return;
    }

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, req_body, .{}) catch {
        sendJsonError(fd, allocator, "400 Bad Request", "Invalid JSON body", cors);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        sendJsonError(fd, allocator, "400 Bad Request", "Expected JSON object", cors);
        return;
    }
    const obj = parsed.value.object;
    const opts_map: ?std.json.ObjectMap = if (obj.get("options")) |ov| (if (ov == .object) ov.object else null) else null;

    const model_name = getOptString(obj, "model") orelse st.cfg.model_name;
    const stream = getOptBool(obj, "stream") orelse is_ollama;
    var max_tokens: u32 = st.cfg.default_max_tokens;
    if (opts_map) |om| {
        if (getOptU32(om, "num_predict")) |np| {
            if (np > 0) max_tokens = np;
        }
    }
    if (getOptU32(obj, "max_completion_tokens")) |mt| {
        max_tokens = mt;
    } else if (getOptU32(obj, "max_tokens")) |mt| {
        max_tokens = mt;
    }

    const s_cfg = sampler.SampleConfig{
        .temperature = (if (opts_map) |om| getOptFloat(om, "temperature") else null) orelse getOptFloat(obj, "temperature") orelse st.cfg.default_temp,
        .top_p = (if (opts_map) |om| getOptFloat(om, "top_p") else null) orelse getOptFloat(obj, "top_p") orelse st.cfg.default_top_p,
        .top_k = (if (opts_map) |om| getOptU32(om, "top_k") else null) orelse getOptU32(obj, "top_k") orelse st.cfg.default_top_k,
        .min_p = (if (opts_map) |om| getOptFloat(om, "min_p") else null) orelse getOptFloat(obj, "min_p") orelse 0.0,
        .repetition_penalty = (if (opts_map) |om| getOptFloat(om, "repeat_penalty") else null) orelse getOptFloat(obj, "repetition_penalty") orelse 1.0,
        .presence_penalty = (if (opts_map) |om| getOptFloat(om, "presence_penalty") else null) orelse getOptFloat(obj, "presence_penalty") orelse 0.0,
        .frequency_penalty = (if (opts_map) |om| getOptFloat(om, "frequency_penalty") else null) orelse getOptFloat(obj, "frequency_penalty") orelse 0.0,
    };
    if (!std.math.isFinite(s_cfg.temperature) or s_cfg.temperature < 0.0 or
        !std.math.isFinite(s_cfg.top_p) or s_cfg.top_p <= 0.0 or s_cfg.top_p > 1.0 or
        !std.math.isFinite(s_cfg.min_p) or s_cfg.min_p < 0.0 or s_cfg.min_p > 1.0 or
        !std.math.isFinite(s_cfg.repetition_penalty) or s_cfg.repetition_penalty <= 0.0 or
        !std.math.isFinite(s_cfg.presence_penalty) or !std.math.isFinite(s_cfg.frequency_penalty) or
        (!s_cfg.isGreedy() and (s_cfg.top_k == 0 or s_cfg.top_k > sampler.FilteredDist.MAX_CANDS)))
    {
        sendJsonError(fd, allocator, "400 Bad Request", "Invalid sampling parameters (top_k must be in 1..256 when temperature > 0)", cors);
        return;
    }
    const seed_val: u64 = (if (opts_map) |om| getOptU64(om, "seed") else null) orelse getOptU64(obj, "seed") orelse nowNs();
    var rng = std.Random.Xoshiro256.init(seed_val);

    var want_json_format = false;
    if (obj.get("format")) |fv| {
        if ((fv == .string and std.ascii.eqlIgnoreCase(fv.string, "json")) or fv == .object) want_json_format = true;
    }

    var stop_strs: std.ArrayList([]const u8) = .empty;
    defer stop_strs.deinit(allocator);
    const stop_sources = [_]?std.json.Value{
        obj.get("stop"),
        if (opts_map) |om| om.get("stop") else null,
    };
    for (stop_sources) |sv_opt| {
        if (sv_opt) |sv| {
            if (sv == .string and sv.string.len > 0) {
                stop_strs.append(allocator, sv.string) catch {};
            } else if (sv == .array) {
                for (sv.array.items) |it| {
                    if (it == .string and it.string.len > 0) stop_strs.append(allocator, it.string) catch {};
                }
            }
        }
    }

    var enable_thinking: ?bool = getOptBool(obj, "enable_thinking");
    var reasoning_effort: ?[]const u8 = getOptString(obj, "reasoning_effort");
    var preserve_thinking = true;
    var req_thinking_budget: ?u32 = st.cfg.default_thinking_budget;
    if (opts_map) |om| {
        if (getOptU32(om, "thinking_budget")) |tb| req_thinking_budget = tb;
    }
    if (getOptU32(obj, "thinking_budget")) |tb| req_thinking_budget = tb;
    if (obj.get("think")) |tv| {
        if (tv == .bool) {
            enable_thinking = tv.bool;
        } else if (tv == .string) {
            reasoning_effort = tv.string;
        }
    }
    if (obj.get("chat_template_kwargs")) |ctk| {
        if (ctk == .object) {
            if (getOptBool(ctk.object, "enable_thinking")) |b| enable_thinking = b;
            if (getOptString(ctk.object, "reasoning_effort")) |s| reasoning_effort = s;
            if (getOptBool(ctk.object, "preserve_thinking")) |b| preserve_thinking = b;
            if (getOptU32(ctk.object, "thinking_budget")) |tb| req_thinking_budget = tb;
        }
    }

    const tools_val = obj.get("tools");
    const is_raw_completions = (mode == .openai_completions) or (mode == .ollama_generate and (getOptBool(obj, "raw") orelse false));

    var prompt_ids: []u32 = &.{};
    var sys_end: usize = 0;
    var sys_msg_end: usize = 0;
    var starts_in_reasoning = false;
    var effective_effort: chat_mod.Effort = .off;

    if (is_raw_completions) {
        const pv = obj.get("prompt") orelse {
            sendJsonError(fd, allocator, "400 Bad Request", "Missing 'prompt'", cors);
            return;
        };
        if (pv == .string) {
            prompt_ids = st.tok.encode(allocator, pv.string, true) catch {
                sendJsonError(fd, allocator, "500 Internal Server Error", "Tokenization failed", cors);
                return;
            };
        } else if (pv == .array) {
            var list: std.ArrayList(u32) = .empty;
            defer list.deinit(allocator);
            for (pv.array.items) |it| {
                if (it != .integer or it.integer < 0 or it.integer >= st.engine.vocabSize()) {
                    sendJsonError(fd, allocator, "400 Bad Request", "Invalid token ID in 'prompt' array", cors);
                    return;
                }
                list.append(allocator, @intCast(it.integer)) catch return;
            }
            prompt_ids = list.toOwnedSlice(allocator) catch return;
        } else {
            sendJsonError(fd, allocator, "400 Bad Request", "Invalid 'prompt' type", cors);
            return;
        }
    } else if (mode == .ollama_generate) {
        const pv = getOptString(obj, "prompt") orelse {
            sendJsonError(fd, allocator, "400 Bad Request", "Missing 'prompt'", cors);
            return;
        };
        var synth_arr = std.json.Array.init(allocator);
        defer synth_arr.deinit();
        var sys_obj: std.json.ObjectMap = .empty;
        defer sys_obj.deinit(allocator);
        if (getOptString(obj, "system")) |sys_str| {
            if (sys_str.len > 0) {
                sys_obj.put(allocator, "role", .{ .string = "system" }) catch return;
                sys_obj.put(allocator, "content", .{ .string = sys_str }) catch return;
                synth_arr.append(.{ .object = sys_obj }) catch return;
            }
        }
        var usr_obj: std.json.ObjectMap = .empty;
        defer usr_obj.deinit(allocator);
        usr_obj.put(allocator, "role", .{ .string = "user" }) catch return;
        usr_obj.put(allocator, "content", .{ .string = pv }) catch return;
        synth_arr.append(.{ .object = usr_obj }) catch return;

        if (st.engine.isMistral5()) {
            const m5_eff_str: ?[]const u8 = if (reasoning_effort) |re| re else if (enable_thinking == false) "none" else null;
            const rendered = m5_tpl.renderMistral5Prompt(allocator, st.tok, .{ .array = synth_arr }, null, m5_eff_str) catch {
                sendJsonError(fd, allocator, "400 Bad Request", "Mistral 5 chat template error", cors);
                return;
            };
            prompt_ids = rendered.ids;
            sys_end = rendered.sys_end;
            sys_msg_end = rendered.sys_msg_end;
            starts_in_reasoning = (rendered.effort != .none); // activates ThinkingBudget if model emits [THINK]
            effective_effort = switch (rendered.effort) {
                .none => .off,
                .low => .low,
                .high => .high,
                .max => .xhigh,
            };
        } else {
            const rendered = chat_mod.renderChatPrompt(
                allocator,
                st.tok,
                .{ .array = synth_arr },
                null,
                enable_thinking,
                reasoning_effort,
                preserve_thinking,
                true,
            ) catch {
                sendJsonError(fd, allocator, "400 Bad Request", "Chat template error", cors);
                return;
            };
            prompt_ids = rendered.ids;
            sys_end = rendered.sys_end;
            starts_in_reasoning = rendered.starts_in_reasoning;
            effective_effort = rendered.effort;
        }
    } else {
        const msgs_val = obj.get("messages") orelse {
            sendJsonError(fd, allocator, "400 Bad Request", "Missing 'messages'", cors);
            return;
        };
        if (st.engine.isMistral5()) {
            const m5_eff_str: ?[]const u8 = if (reasoning_effort) |re| re else if (enable_thinking == false) "none" else null;
            const rendered = m5_tpl.renderMistral5Prompt(allocator, st.tok, msgs_val, tools_val, m5_eff_str) catch {
                sendJsonError(fd, allocator, "400 Bad Request", "Mistral 5 chat template error", cors);
                return;
            };
            prompt_ids = rendered.ids;
            sys_end = rendered.sys_end;
            sys_msg_end = rendered.sys_msg_end;
            starts_in_reasoning = (rendered.effort != .none);
            effective_effort = switch (rendered.effort) {
                .none => .off,
                .low => .low,
                .high => .high,
                .max => .xhigh,
            };
        } else {
            const rendered = chat_mod.renderChatPrompt(
                allocator,
                st.tok,
                msgs_val,
                tools_val,
                enable_thinking,
                reasoning_effort,
                preserve_thinking,
                true,
            ) catch {
                sendJsonError(fd, allocator, "400 Bad Request", "Chat template error", cors);
                return;
            };
            prompt_ids = rendered.ids;
            sys_end = rendered.sys_end;
            starts_in_reasoning = rendered.starts_in_reasoning;
            effective_effort = rendered.effort;
        }
    }
    defer allocator.free(prompt_ids);

    if (prompt_ids.len == 0) {
        sendJsonError(fd, allocator, "400 Bad Request", "Empty prompt", cors);
        return;
    }
    if (exceedsEffectiveContext(prompt_ids.len, max_tokens, st.engine.maxCtx())) {
        sendContextLengthExceeded(fd, allocator, prompt_ids.len, st.engine.maxCtx(), cors);
        return;
    }

    const session_tag = hashSessionKey(hdr_session_key orelse getOptString(obj, "prompt_cache_key"));

    st.req_counter += 1;
    const created = unixSec();
    var id_buf: [64]u8 = undefined;
    const cmpl_id = std.fmt.bufPrint(&id_buf, "chatcmpl-tako-{d}-{x}", .{ st.req_counter, @as(u32, @truncate(nowNs())) }) catch "chatcmpl-tako";

    // Multi-tenant isolation: if API key owner changed, clear prefix cache and scrub shared VRAM!
    if (st.last_owner) |prev_owner| {
        if (!std.crypto.timing_safe.eql(OwnerId, prev_owner, owner)) {
            st.prefix_cache.clear();
            st.engine.scrubSessionMemoryChecked() catch {
                st.unhealthy = true;
                sendJsonError(fd, allocator, "503 Service Unavailable", "Session scrub failed", cors);
                return;
            };
        }
    }
    st.last_owner = owner;

    // Delay streaming HTTP 200 headers until AFTER prefix restore + prefill succeed!
    defer if (!st.cfg.enable_prefix_cache) {
        st.prefix_cache.clear();
        st.engine.scrubRequestMemoryChecked() catch {
            st.unhealthy = true;
            if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
        };
    };

    var use_gpu_cands = !s_cfg.isGreedy() and !s_cfg.hasPenalties() and s_cfg.top_k >= 1 and s_cfg.top_k <= sampler.FilteredDist.MAX_CANDS;
    var req_cand_delta: f32 = 0.0;
    if (use_gpu_cands) {
        if (st.engine == .m5_agx or st.engine == .q4_agx) {
            req_cand_delta = @max(3.5, 11.5 * s_cfg.temperature);
            if (s_cfg.min_p > 0.0 and s_cfg.min_p < 1.0 and s_cfg.top_p >= 1.0) {
                req_cand_delta = @min(req_cand_delta, -@log(s_cfg.min_p) * s_cfg.temperature + 0.5);
            }
            // High-temperature requests needing a >10.5-logit window take the 1-submit direct-BF16 path
            // on AGX instead of silently truncating the tail or overflowing 2-stage rescore!
            if (req_cand_delta > 10.5) {
                use_gpu_cands = false;
                req_cand_delta = 0.0;
            }
        } else if (st.engine == .m5_nv) {
            // Mistral 5 NV CS-LM head uses MAX_CS_RESCORE=16384 and auto-falls back to exact BF16 on overflow.
            req_cand_delta = @max(3.5, 11.5 * s_cfg.temperature);
        } else {
            // Preserve exact Qwen4 NV/AMD sampling candidate window.
            req_cand_delta = @max(10.0, 14.0 * s_cfg.temperature);
        }
    }
    st.engine.setCandDelta(req_cand_delta);
    defer st.engine.setCandDelta(0.0);
    st.engine.setLmForceFull((st.engine == .m5_agx or st.engine == .q4_agx) and !s_cfg.isGreedy() and !use_gpu_cands);
    defer st.engine.setLmForceFull(false);

    // Always observe MTP during prefill whenever MTP is loaded (even on penalty requests),
    // so every saved snapshot stays MTP-ready for subsequent requests!
    const observe_mtp = st.cfg.use_mtp and st.engine.hasMtp();
    const use_mtp = observe_mtp and !s_cfg.hasPenalties();

    const t_req0 = nowNs();
    const t_pre0 = t_req0;
    var cached_tokens: usize = 0;
    var best_partial_lcp: PrefixCache.PartialLcpResult = .{};
    var arch_restore = qwen4.kv_archive.RestoreInfo{ .cached_tokens = 0, .backend = .none, .elapsed_ns = 0 };
    if (st.cfg.enable_prefix_cache) {
        // Compute partial LCP BEFORE any cache clear/invalidation/eviction (clamped to sys_end, or 4096
        // when no system role is present, so deep 10K-51K conversational branches never pollute SYS_SLOTS).
        if (st.engine.selfContainedSnapshots()) {
            const lcp_cap: usize = if (sys_end > 0) sys_end else 4096;
            best_partial_lcp = st.prefix_cache.findBestPartialLcp(prompt_ids, observe_mtp, lcp_cap);
        }
        const live_idx_opt = st.prefix_cache.findBestMatch(prompt_ids, observe_mtp, session_tag);
        const live_len: usize = if (live_idx_opt) |li| (if (st.prefix_cache.snaps[li]) |sp| sp.tokensSlice().len else 0) else 0;
        const arch_hit_opt = st.engine.findBestArchiveMatch(prompt_ids, observe_mtp, session_tag);
        const arch_len: usize = if (arch_hit_opt) |ah| ah.len else 0;
        const use_arch = (arch_hit_opt != null and arch_len > live_len);

        // Before ANY destructive branch switch / reset / archive swap, preserve the deepest live checkpoint!
        if (st.prefix_cache.findDeepest()) |deep_idx| {
            if (st.prefix_cache.snaps[deep_idx]) |*deep_sp| {
                const is_destructive = use_arch or live_len == 0 or live_len < deep_sp.tokensSlice().len;
                if (is_destructive) {
                    const pin: ?usize = if (use_arch) arch_hit_opt.?.slot else null;
                    _ = st.engine.archiveLiveSnapshot(deep_sp, st.prefix_cache.slot_session[deep_idx], pin) catch {
                        if (st.engine.isDeviceFaulted()) {
                            st.unhealthy = true;
                            sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during KV archive", cors);
                            if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
                            return;
                        }
                    };
                }
            }
        }

        if (use_arch) {
            const slot = arch_hit_opt.?.slot;
            st.prefix_cache.clear();
            if (st.engine.restoreFromKvArchive(slot)) |info| {
                arch_restore = info;
                cached_tokens = info.cached_tokens;
                if (st.engine.cloneArchiveSnapshotForLive(slot, st.allocator)) |cloned| {
                    st.prefix_cache.saveForSession(.{ .qwen4 = cloned.snap }, cloned.session_tag);
                } else |_| {}
            } else |_| {
                if (st.engine.isDeviceFaulted()) {
                    st.unhealthy = true;
                    sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during KV archive restore", cors);
                    if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
                    return;
                }
                cached_tokens = 0;
            }
        } else if (live_idx_opt) |snap_idx| {
            if (st.prefix_cache.snaps[snap_idx]) |*sp| {
                const snap_tok_len = sp.tokensSlice().len;
                if (st.engine.restorePrefixSnapshot(sp)) {
                    cached_tokens = snap_tok_len;
                } else |_| {
                    if (st.engine.isDeviceFaulted()) {
                        st.unhealthy = true;
                        sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during prefix restore", cors);
                        if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
                        return;
                    }
                    // Miss fallback: clear stale cache once; common miss path below resets model once.
                    st.prefix_cache.clear();
                    cached_tokens = 0;
                }
            }
        }
    }
    if (cached_tokens == 0) {
        // Self-contained snapshots (Mistral 5, Apple AGX Qwen4) own their full recurrent + KV state:
        // preserve other conversations' slots on miss!
        if (!st.engine.selfContainedSnapshots()) st.prefix_cache.clear();
        st.engine.resetCache() catch {
            st.unhealthy = true;
            sendJsonError(fd, allocator, "503 Service Unavailable", "Cache reset failed", cors);
            if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
            return;
        };
    } else if (arch_restore.backend == .none and !st.engine.selfContainedSnapshots()) {
        st.prefix_cache.invalidateBeyond(cached_tokens);
    }

    const reported_cached_tokens = cached_tokens;
    const ane_chunks0 = st.engine.aneChunksExecuted();

    // Prefill & checkpoint sorted system/LCP cut points (pre-tail, backed-off LCP, and/or sys_end).
    // Always pass hint=null at every capture boundary so MTP state leaves mtp_ready=true && mtp_pos+1==pos!
    if (st.cfg.enable_prefix_cache) {
        const cp_plan = planSystemCheckpoints(cached_tokens, sys_end, sys_msg_end, best_partial_lcp.lcp, best_partial_lcp.diverged, prompt_ids.len, st.engine.selfContainedSnapshots());
        for (cp_plan.slice()) |cut| {
            if (cut <= cached_tokens or cut >= prompt_ids.len) continue;
            const seg = prompt_ids[cached_tokens..cut];
            var seg_off: usize = 0;
            const seg_step: usize = st.engine.maxBatch(seg.len);
            while (seg_off < seg.len) {
                if (g_stop_requested.load(.acquire)) {
                    sendJsonError(fd, allocator, "503 Service Unavailable", "Server shutting down", cors);
                    return;
                }
                if (clientSocketClosed(fd)) return;
                const take = @min(seg.len - seg_off, seg_step);
                const sub = seg[seg_off .. seg_off + take];
                const res = if (observe_mtp and st.engine.hasMtpChunkPrefill()) blk_sm: {
                    // Intermediate chunks inside the segment can use next-token hint; final chunk MUST pass null!
                    const hint: ?u32 = if (seg_off + take < seg.len) seg[seg_off + take] else null;
                    break :blk_sm st.engine.prefillForMtpChunk(sub, false, hint);
                } else if (st.engine == .m5_nv)
                    st.engine.prefillChunkPlain(sub, false)
                else if (observe_mtp)
                    st.engine.prefillForMtp(sub)
                else if (st.engine.selfContainedSnapshots())
                    st.engine.prefillChunkPlain(sub, false)
                else
                    st.engine.prefillPlain(sub);
                _ = res catch {
                    if (st.engine.isDeviceFaulted()) {
                        st.unhealthy = true;
                        sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during prefill", cors);
                        if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
                    } else {
                        sendJsonError(fd, allocator, "500 Internal Server Error", "Prefill failed", cors);
                    }
                    return;
                };
                seg_off += take;
            }
            if (st.engine.capturePrefixSnapshot(st.allocator, prompt_ids[0..cut], observe_mtp)) |snap| {
                st.prefix_cache.saveSystemPrompt(snap);
            } else |_| {
                if (st.engine.isDeviceFaulted()) {
                    st.unhealthy = true;
                    sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during prefix snapshot", cors);
                    if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
                    return;
                }
            }
            cached_tokens = cut;
        }
    }

    const suffix = prompt_ids[cached_tokens..];
    // For Mistral 5 `enable_thinking: false`, prompts end with `[THINK][/THINK]`, which Turn 2 omits
    // from history. Checkpoint before `[THINK][/THINK]` (tail_len=2) instead of before the last token
    // (tail_len=1) so both identical repeats AND Turn-2 extensions hit 99.9% cache!
    const is_nothink_tail = st.engine.isMistral5() and prompt_ids.len >= 18 and
        prompt_ids[prompt_ids.len - 2] == tok_mod.TEKKEN_THINK and
        prompt_ids[prompt_ids.len - 1] == tok_mod.TEKKEN_THINK_END;
    const m5_tail_len: usize = if (is_nothink_tail) 2 else 1;
    var saved_m5_penultimate = false;
    const first_res: qwen4.StepResult = blk_pre: {
        // For self-contained-snapshot engines (Mistral 5, AGX Qwen4) with PrefixCache enabled and
        // suffix > m5_tail_len: prefill suffix[0..len-tail], checkpoint prompt[0..N-tail] (so even
        // IDENTICAL repeat prompts hit 99.998% cache AND multi-turn extensions hit N-tail even if
        // the client reformats assistant history!), then run the final tail token(s) with compute_logits=true!
        if (st.engine.selfContainedSnapshots()) {
            const m5_batch: usize = st.engine.maxBatch(suffix.len);
            const min_penult_len: usize = if (is_nothink_tail) 18 else 32;
            const want_penult = st.cfg.enable_prefix_cache and prompt_ids.len >= min_penult_len and suffix.len > m5_tail_len;
            const main_len: usize = if (want_penult) suffix.len - m5_tail_len else suffix.len;
            var off: usize = 0;
            var last_r: qwen4.StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
            while (off < main_len) {
                if (g_stop_requested.load(.acquire)) {
                    sendJsonError(fd, allocator, "503 Service Unavailable", "Server shutting down", cors);
                    return;
                }
                if (clientSocketClosed(fd)) return;
                const take = @min(main_len - off, m5_batch);
                const compute_lg = !want_penult and (off + take == main_len);
                const chunk_res = if (observe_mtp and st.engine.hasMtpChunkPrefill()) blk_mc: {
                    const hint: ?u32 = if (off + take < main_len) suffix[off + take] else null;
                    break :blk_mc st.engine.prefillForMtpChunk(suffix[off .. off + take], compute_lg, hint);
                } else st.engine.prefillChunkPlain(suffix[off .. off + take], compute_lg);
                last_r = chunk_res catch {
                    if (st.engine.isDeviceFaulted()) {
                        st.unhealthy = true;
                        sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during prefill", cors);
                        if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
                    } else {
                        sendJsonError(fd, allocator, "500 Internal Server Error", "Prefill failed", cors);
                    }
                    return;
                };
                off += take;
            }
            if (want_penult) {
                if (st.engine.capturePrefixSnapshot(st.allocator, prompt_ids[0 .. prompt_ids.len - m5_tail_len], observe_mtp)) |snap| {
                    st.prefix_cache.saveForSession(snap, session_tag);
                    saved_m5_penultimate = true;
                } else |_| {
                    if (st.engine.isDeviceFaulted()) {
                        st.unhealthy = true;
                        sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during prefix snapshot", cors);
                        if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
                        return;
                    }
                }
                const tail_res = if (observe_mtp and st.engine.hasMtpChunkPrefill())
                    st.engine.prefillForMtpChunk(suffix[suffix.len - m5_tail_len ..], true, null)
                else
                    st.engine.prefillChunkPlain(suffix[suffix.len - m5_tail_len ..], true);
                last_r = tail_res catch {
                    if (st.engine.isDeviceFaulted()) {
                        st.unhealthy = true;
                        sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during prefill", cors);
                        if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
                    } else {
                        sendJsonError(fd, allocator, "500 Internal Server Error", "Prefill failed", cors);
                    }
                    return;
                };
            }
            break :blk_pre last_r;
        }
        // Chunk in MAX_BATCH batches on AMD so client abort & SIGTERM interrupt long prompts cleanly!
        if (st.engine == .amd and suffix.len > qwen4_amd.MAX_BATCH) {
            const batch_step: usize = qwen4_amd.MAX_BATCH;
            var off: usize = 0;
            var last_r: qwen4.StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
            while (off < suffix.len) {
                if (g_stop_requested.load(.acquire)) {
                    sendJsonError(fd, allocator, "503 Service Unavailable", "Server shutting down", cors);
                    return;
                }
                if (clientSocketClosed(fd)) return;
                const take = @min(suffix.len - off, batch_step);
                const chunk_r = if (observe_mtp)
                    st.engine.prefillForMtp(suffix[off .. off + take])
                else
                    st.engine.prefillPlain(suffix[off .. off + take]);
                last_r = chunk_r catch {
                    if (st.engine.isDeviceFaulted()) {
                        st.unhealthy = true;
                        sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during prefill", cors);
                        if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
                    } else {
                        sendJsonError(fd, allocator, "500 Internal Server Error", "Prefill failed", cors);
                    }
                    return;
                };
                off += take;
            }
            break :blk_pre last_r;
        }
        if (observe_mtp) {
            break :blk_pre st.engine.prefillForMtp(suffix) catch {
                if (st.engine.isDeviceFaulted()) {
                    st.unhealthy = true;
                    sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during prefill", cors);
                    if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
                } else {
                    sendJsonError(fd, allocator, "500 Internal Server Error", "Prefill failed", cors);
                }
                return;
            };
        }
        break :blk_pre st.engine.prefillPlain(suffix) catch {
            if (st.engine.isDeviceFaulted()) {
                st.unhealthy = true;
                sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during prefill", cors);
                if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
            } else {
                sendJsonError(fd, allocator, "500 Internal Server Error", "Prefill failed", cors);
            }
            return;
        };
    };
    const prefill_ns = nowNs() - t_pre0;

    // Save prompt-end checkpoint into session-pinned rolling slots for instant multi-turn reuse!
    if (st.cfg.enable_prefix_cache and prompt_ids.len >= 16 and !saved_m5_penultimate and !(st.engine.selfContainedSnapshots() and suffix.len <= m5_tail_len)) {
        if (st.engine.capturePrefixSnapshot(st.allocator, prompt_ids, observe_mtp)) |snap| {
            st.prefix_cache.saveForSession(snap, session_tag);
        } else |_| {
            if (st.engine.isDeviceFaulted()) {
                st.unhealthy = true;
                sendJsonError(fd, allocator, "503 Service Unavailable", "GPU fault during prefix snapshot", cors);
                if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
                return;
            }
        }
    }

    var seen_counts: std.AutoHashMapUnmanaged(u32, u32) = .{};
    defer seen_counts.deinit(allocator);
    if (s_cfg.hasPenalties()) {
        for (prompt_ids) |tid| {
            const gop = seen_counts.getOrPut(allocator, tid) catch {
                sendJsonError(fd, allocator, "500 Internal Server Error", "Out of memory building sampling penalties", cors);
                return;
            };
            gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        }
    }

    // Build first-token sampling distribution BEFORE committing HTTP 200 streaming headers!
    var cur_tok: u32 = if (s_cfg.isGreedy())
        first_res.next_tok
    else blk: {
        const d0 = st.engine.buildDistForSlot(0, s_cfg, if (s_cfg.hasPenalties()) &seen_counts else null) catch {
            if (st.engine.isDeviceFaulted()) {
                handlePreStreamFault(st, fd, allocator, "GPU fault during sampling", cors);
            } else {
                sendJsonError(fd, allocator, "500 Internal Server Error", "Sampling failed", cors);
            }
            return;
        };
        break :blk d0.sample(&rng);
    };

    // Prefill, checkpointing, and first-token sampling succeeded — check shutdown before committing HTTP 200 headers!
    if (g_stop_requested.load(.acquire)) {
        sendJsonError(fd, allocator, "503 Service Unavailable", "Server shutting down", cors);
        return;
    }

    if (stream) {
        sendStreamHeaders(fd, if (is_ollama) "application/x-ndjson" else "text/event-stream", cors) catch return;
    }

    var all_tokens: std.ArrayList(u32) = .empty;
    defer all_tokens.deinit(allocator);
    all_tokens.appendSlice(allocator, prompt_ids) catch {};

    var full_reasoning: std.ArrayList(u8) = .empty;
    defer full_reasoning.deinit(allocator);
    var full_content: std.ArrayList(u8) = .empty;
    defer full_content.deinit(allocator);
    var full_tcs: std.ArrayList(EmittedTc) = .empty;
    defer {
        for (full_tcs.items) |tc| {
            allocator.free(tc.id);
            allocator.free(tc.name);
            allocator.free(tc.args);
        }
        full_tcs.deinit(allocator);
    }

    var parser: UnifiedStreamParser = if (st.engine.isMistral5())
        .{ .mistral5 = m5_tpl.Mistral5StreamParser.init(allocator, st.tok) }
    else
        .{ .qwen4 = chat_mod.Qwen4StreamParser.init(allocator, st.tok, tools_val, starts_in_reasoning) };
    defer parser.deinit();
    const think_end_tok: u32 = if (st.engine.isMistral5()) tok_mod.TEKKEN_THINK_END else tok_mod.TOK_THINK_END;

    const avail_ctx_tokens: u32 = if (prompt_ids.len < st.engine.maxCtx())
        @intCast(st.engine.maxCtx() - prompt_ids.len)
    else
        0;
    // Map reasoning_effort -> family-specific default thinking budget when no explicit thinking_budget
    // or server --thinking-budget was provided (see defaultThinkingBudget).
    if (req_thinking_budget == null) {
        req_thinking_budget = defaultThinkingBudget(st.engine.family(), reasoning_effort, enable_thinking);
    }
    var think_budget = ThinkingBudget.init(
        starts_in_reasoning,
        effective_effort,
        @min(max_tokens, avail_ctx_tokens),
        req_thinking_budget,
    );
    think_budget.think_end_tok = think_end_tok;
    think_budget.think_start_tok = if (st.engine.isMistral5()) tok_mod.TEKKEN_THINK else tok_mod.TOK_THINK;

    var finish_reason: []const u8 = "length";
    var completion_tokens: u32 = 0;
    var client_disconnected = false;
    var stop_hit = false;
    var streamed_content_len: usize = 0;

    const emitToken = struct {
        fn run(
            tok_id: u32,
            p_alloc: std.mem.Allocator,
            p_fd: i32,
            p_stream: bool,
            p_mode: ApiMode,
            p_cmpl_id: []const u8,
            p_created: i64,
            p_model_name: []const u8,
            p_parser: *UnifiedStreamParser,
            p_all_toks: *std.ArrayList(u32),
            p_seen: *std.AutoHashMapUnmanaged(u32, u32),
            p_has_pen: bool,
            p_reasoning: *std.ArrayList(u8),
            p_content: *std.ArrayList(u8),
            p_streamed_len: *usize,
            p_tcs: *std.ArrayList(EmittedTc),
            p_stops: []const []const u8,
            p_comp_toks: *u32,
            p_finish: *[]const u8,
            p_disc: *bool,
        ) bool {
            p_all_toks.append(p_alloc, tok_id) catch {};
            if (p_has_pen) {
                const gop = p_seen.getOrPut(p_alloc, tok_id) catch null;
                if (gop) |g| g.value_ptr.* = if (g.found_existing) g.value_ptr.* + 1 else 1;
            }
            p_comp_toks.* += 1;

            const ev = p_parser.feed(tok_id) catch return true;
            switch (ev) {
                .none => return false,
                .stop_eos => {
                    p_finish.* = if (p_tcs.items.len > 0) "tool_calls" else "stop";
                    return true;
                },
                .reasoning_delta => |txt| {
                    p_reasoning.appendSlice(p_alloc, txt) catch {};
                    if (p_stream) {
                        if (p_mode.isOllama()) {
                            sendOllamaStreamDelta(p_fd, p_alloc, p_model_name, p_mode == .ollama_generate, true, txt) catch {
                                p_disc.* = true;
                                return true;
                            };
                        } else if (p_mode == .openai_chat) {
                            sendOpenAiSseDelta(p_fd, p_alloc, p_cmpl_id, p_created, p_model_name, false, "reasoning_content", txt) catch {
                                p_disc.* = true;
                                return true;
                            };
                        }
                    }
                    return false;
                },
                .content_delta => |txt| {
                    const prev_len = p_content.items.len;
                    p_content.appendSlice(p_alloc, txt) catch {};
                    var hit_stop = false;
                    var best_cut = p_content.items.len;
                    for (p_stops) |sw| {
                        const search_from = if (prev_len >= sw.len) prev_len - sw.len else 0;
                        if (std.mem.indexOfPos(u8, p_content.items, search_from, sw)) |pos| {
                            if (pos < best_cut) {
                                best_cut = pos;
                                hit_stop = true;
                            }
                        }
                    }
                    if (hit_stop) {
                        p_content.shrinkRetainingCapacity(best_cut);
                        if (p_stream and best_cut > p_streamed_len.*) {
                            const emit_txt = p_content.items[p_streamed_len.*..best_cut];
                            if (p_mode.isOllama()) {
                                sendOllamaStreamDelta(p_fd, p_alloc, p_model_name, p_mode == .ollama_generate, false, emit_txt) catch {
                                    p_disc.* = true;
                                };
                            } else {
                                sendOpenAiSseDelta(p_fd, p_alloc, p_cmpl_id, p_created, p_model_name, p_mode == .openai_completions, "content", emit_txt) catch {
                                    p_disc.* = true;
                                };
                            }
                            p_streamed_len.* = best_cut;
                        }
                        p_finish.* = "stop";
                        return true;
                    }
                    if (p_stream) {
                        const hold = longestStopPrefixSuffix(p_content.items, p_stops);
                        const safe_end = p_content.items.len - hold;
                        if (safe_end > p_streamed_len.*) {
                            const emit_txt = p_content.items[p_streamed_len.*..safe_end];
                            if (p_mode.isOllama()) {
                                sendOllamaStreamDelta(p_fd, p_alloc, p_model_name, p_mode == .ollama_generate, false, emit_txt) catch {
                                    p_disc.* = true;
                                    return true;
                                };
                            } else {
                                sendOpenAiSseDelta(p_fd, p_alloc, p_cmpl_id, p_created, p_model_name, p_mode == .openai_completions, "content", emit_txt) catch {
                                    p_disc.* = true;
                                    return true;
                                };
                            }
                            p_streamed_len.* = safe_end;
                        }
                    }
                    return false;
                },
                .tool_call => |tc_raw| {
                    var tc_id_b: [32]u8 = undefined;
                    const tc_id_s = std.fmt.bufPrint(&tc_id_b, "call_tako_{d}", .{p_tcs.items.len}) catch "call_tako_0";
                    const tc_id = p_alloc.dupe(u8, tc_id_s) catch return false;
                    const tc = EmittedTc{ .id = tc_id, .name = tc_raw.name, .args = tc_raw.arguments_json };
                    const tc_idx = p_tcs.items.len;
                    p_tcs.append(p_alloc, tc) catch return false;
                    if (p_stream) {
                        if (p_mode == .openai_chat) {
                            sendOpenAiSseToolCall(p_fd, p_alloc, p_cmpl_id, p_created, p_model_name, tc_idx, tc) catch {
                                p_disc.* = true;
                                return true;
                            };
                        } else if (p_mode == .ollama_chat) {
                            sendOllamaStreamToolCall(p_fd, p_alloc, p_model_name, tc) catch {
                                p_disc.* = true;
                                return true;
                            };
                        }
                    }
                    if (p_parser.* == .mistral5 and tok_id == tok_mod.TEKKEN_EOS) {
                        p_finish.* = "tool_calls";
                        return true;
                    }
                    return false;
                },
            }
        }
    }.run;

    const t_gen0 = nowNs();
    if (max_tokens > 0) {
        stop_hit = emitToken(
            cur_tok,
            allocator,
            fd,
            stream,
            mode,
            cmpl_id,
            created,
            model_name,
            &parser,
            &all_tokens,
            &seen_counts,
            s_cfg.hasPenalties(),
            &full_reasoning,
            &full_content,
            &streamed_content_len,
            &full_tcs,
            stop_strs.items,
            &completion_tokens,
            &finish_reason,
            &client_disconnected,
        );
        think_budget.observeEmitted(cur_tok, parser.curState(), st.tok.tokenBytes(cur_tok));
    }

    // 2. Decode loop: 1-submit fused MTP S=2 (greedy OR lossless Leviathan/Chen temperature) or plain S=1!
    var decode_failed = false;
    var mtp_verify_steps: u64 = 0;
    var mtp_accepted_drafts: u64 = 0;
    if (!stop_hit and completion_tokens < max_tokens) {
        if (use_mtp and st.engine == .m5_nv and st.engine.m5_nv.canMtpDraft()) {
            const m5 = st.engine.m5_nv;
            const m5_samp: ?sampler.SampleConfig = if (s_cfg.isGreedy()) null else s_cfg;
            var anchor = cur_tok;
            var cur_draft: u32 = 0;
            if (m5.mtpDraftInitial(anchor)) |d| {
                cur_draft = d;
            } else |_| {
                decode_failed = true;
            }
            var fallback_s1 = false;
            while (!decode_failed and !stop_hit and !client_disconnected and completion_tokens < max_tokens and !g_stop_requested.load(.acquire)) {
                if (clientSocketClosed(fd)) {
                    client_disconnected = true;
                    break;
                }
                const force_think_end = think_budget.shouldForceClose(parser.curState());
                if (fallback_s1 or force_think_end or m5.pos + 2 > m5.max_ctx or m5.mtp_pos + 2 > m5.max_ctx) {
                    if (m5.pos >= m5.max_ctx) break;
                    const r = m5.decodeOne(anchor, if (force_think_end) null else m5_samp, if (force_think_end) null else &rng, null) catch {
                        decode_failed = true;
                        break;
                    };
                    const next_t: u32 = if (force_think_end) blk_ft: {
                        think_budget.forced_closed = true;
                        fallback_s1 = true;
                        break :blk_ft think_end_tok;
                    } else r.token_id;
                    anchor = next_t;
                    stop_hit = emitToken(next_t, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                    think_budget.observeEmitted(next_t, parser.curState(), st.tok.tokenBytes(next_t));
                    continue;
                }

                const want_next = (completion_tokens + 1 < max_tokens);
                const vr = m5.stepVerifyAndDraft(anchor, cur_draft, m5_samp, &rng, null, want_next) catch {
                    decode_failed = true;
                    break;
                };
                if (vr.accepted) {
                    stop_hit = emitToken(vr.tok0, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                    think_budget.observeEmitted(vr.tok0, parser.curState(), st.tok.tokenBytes(vr.tok0));
                    if (!stop_hit and completion_tokens < max_tokens) {
                        stop_hit = emitToken(vr.tok1, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                        think_budget.observeEmitted(vr.tok1, parser.curState(), st.tok.tokenBytes(vr.tok1));
                    }
                    anchor = vr.tok1;
                    cur_draft = vr.next_draft;
                } else {
                    stop_hit = emitToken(vr.tok0, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                    think_budget.observeEmitted(vr.tok0, parser.curState(), st.tok.tokenBytes(vr.tok0));
                    anchor = vr.tok0;
                    cur_draft = vr.next_draft;
                }
            }
        } else if (use_mtp and st.engine != .m5_nv) {
            var anchor = cur_tok;
            var cur_draft: u32 = 0;
            if (st.engine.mtpDraftInitial(anchor)) |d| {
                cur_draft = d;
            } else |_| {
                decode_failed = true;
            }
            while (!decode_failed and !stop_hit and !client_disconnected and completion_tokens < max_tokens and !g_stop_requested.load(.acquire)) {
                if (clientSocketClosed(fd)) {
                    client_disconnected = true;
                    break;
                }
                const force_think_end = think_budget.shouldForceClose(parser.curState());
                if (st.engine.curPos() + 2 > st.engine.maxCtx() or st.engine.curMtpPos() + 2 > st.engine.maxCtx()) {
                    if (st.engine.curPos() >= st.engine.maxCtx()) break;
                    const r = st.engine.stepOnePlain(anchor) catch {
                        decode_failed = true;
                        break;
                    };
                    const next_t: u32 = if (force_think_end) blk_ft: {
                        think_budget.forced_closed = true;
                        break :blk_ft think_end_tok;
                    } else if (s_cfg.isGreedy()) r.next_tok else blk: {
                        const d = st.engine.buildDistForSlot(0, s_cfg, null) catch {
                            decode_failed = true;
                            break;
                        };
                        break :blk d.sample(&rng);
                    };
                    stop_hit = emitToken(next_t, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                    think_budget.observeEmitted(next_t, parser.curState(), st.tok.tokenBytes(next_t));
                    break;
                }

                const pos0 = st.engine.curPos();
                const vr = st.engine.stepVerifyAndDraft(anchor, cur_draft) catch {
                    decode_failed = true;
                    break;
                };
                mtp_verify_steps += 1;

                if (force_think_end) {
                    think_budget.forced_closed = true;
                    if (cur_draft == think_end_tok) {
                        mtp_accepted_drafts += 1;
                        st.engine.commitFastAccept(pos0);
                        stop_hit = emitToken(cur_draft, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                        think_budget.observeEmitted(cur_draft, parser.curState(), st.tok.tokenBytes(cur_draft));
                        if (!stop_hit and completion_tokens < max_tokens) {
                            const tok1: u32 = if (s_cfg.isGreedy()) vr.tok1 else blk_t1: {
                                const p1 = st.engine.buildDistForSlot(1, s_cfg, null) catch {
                                    decode_failed = true;
                                    break;
                                };
                                break :blk_t1 p1.sample(&rng);
                            };
                            stop_hit = emitToken(tok1, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                            think_budget.observeEmitted(tok1, parser.curState(), st.tok.tokenBytes(tok1));
                            anchor = tok1;
                            if (!stop_hit and completion_tokens < max_tokens) {
                                cur_draft = if (tok1 == vr.tok1)
                                    vr.spec_next_draft
                                else
                                    (st.engine.mtpRedraftSlot1(pos0 + 1, tok1) catch {
                                        decode_failed = true;
                                        break;
                                    });
                            }
                        }
                    } else {
                        const bonus: u32 = think_end_tok;
                        stop_hit = emitToken(bonus, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                        think_budget.observeEmitted(bonus, parser.curState(), st.tok.tokenBytes(bonus));
                        const want_more = !stop_hit and completion_tokens < max_tokens;
                        cur_draft = st.engine.mtpRollbackAndDraft(pos0, bonus, want_more) catch {
                            decode_failed = true;
                            break;
                        };
                        anchor = bonus;
                    }
                } else if (s_cfg.isGreedy()) {
                    if (vr.tok0 == cur_draft) {
                        mtp_accepted_drafts += 1;
                        st.engine.commitFastAccept(pos0);
                        stop_hit = emitToken(cur_draft, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                        think_budget.observeEmitted(cur_draft, parser.curState(), st.tok.tokenBytes(cur_draft));
                        if (!stop_hit and completion_tokens < max_tokens) {
                            stop_hit = emitToken(vr.tok1, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                            think_budget.observeEmitted(vr.tok1, parser.curState(), st.tok.tokenBytes(vr.tok1));
                        }
                        anchor = vr.tok1;
                        cur_draft = vr.spec_next_draft;
                    } else {
                        const bonus = vr.tok0;
                        stop_hit = emitToken(bonus, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                        think_budget.observeEmitted(bonus, parser.curState(), st.tok.tokenBytes(bonus));
                        const want_more = !stop_hit and completion_tokens < max_tokens;
                        cur_draft = st.engine.mtpRollbackAndDraft(pos0, bonus, want_more) catch {
                            decode_failed = true;
                            break;
                        };
                        anchor = bonus;
                    }
                } else {
                    // Exact lossless Leviathan/Chen speculative sampling for deterministic MTP draft!
                    const p0 = st.engine.buildDistForSlot(0, s_cfg, null) catch {
                        st.engine.markPoisoned();
                        decode_failed = true;
                        break;
                    };
                    const p_acc = p0.probOf(cur_draft);
                    const accepted = (p_acc >= 1.0) or (p_acc > 0.0 and rng.random().float(f32) < p_acc);
                    if (accepted) {
                        mtp_accepted_drafts += 1;
                        st.engine.commitFastAccept(pos0);
                        stop_hit = emitToken(cur_draft, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                        think_budget.observeEmitted(cur_draft, parser.curState(), st.tok.tokenBytes(cur_draft));
                        if (!stop_hit and completion_tokens < max_tokens) {
                            const p1 = st.engine.buildDistForSlot(1, s_cfg, null) catch {
                                decode_failed = true;
                                break;
                            };
                            const tok1 = p1.sample(&rng);
                            stop_hit = emitToken(tok1, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                            think_budget.observeEmitted(tok1, parser.curState(), st.tok.tokenBytes(tok1));
                            anchor = tok1;
                            if (!stop_hit and completion_tokens < max_tokens) {
                                cur_draft = if (tok1 == vr.tok1)
                                    vr.spec_next_draft
                                else
                                    (st.engine.mtpRedraftSlot1(pos0 + 1, tok1) catch {
                                        decode_failed = true;
                                        break;
                                    });
                            }
                        }
                    } else {
                        const bonus = sampler.sampleExcluding(&p0, cur_draft, &rng);
                        stop_hit = emitToken(bonus, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, false, &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                        think_budget.observeEmitted(bonus, parser.curState(), st.tok.tokenBytes(bonus));
                        const want_more = !stop_hit and completion_tokens < max_tokens;
                        cur_draft = st.engine.mtpRollbackAndDraft(pos0, bonus, want_more) catch {
                            decode_failed = true;
                            break;
                        };
                        anchor = bonus;
                    }
                }
            }
        } else {
            while (!decode_failed and !stop_hit and !client_disconnected and completion_tokens < max_tokens and !g_stop_requested.load(.acquire)) {
                if (clientSocketClosed(fd)) {
                    client_disconnected = true;
                    break;
                }
                if (st.engine.curPos() >= st.engine.maxCtx()) break;
                const force_think_end = think_budget.shouldForceClose(parser.curState());
                const r = st.engine.stepOnePlain(cur_tok) catch {
                    decode_failed = true;
                    break;
                };
                const next_t: u32 = if (force_think_end) blk_ft: {
                    think_budget.forced_closed = true;
                    break :blk_ft think_end_tok;
                } else if (s_cfg.isGreedy()) r.next_tok else blk: {
                    const d = st.engine.buildDistForSlot(0, s_cfg, if (s_cfg.hasPenalties()) &seen_counts else null) catch {
                        decode_failed = true;
                        break;
                    };
                    break :blk d.sample(&rng);
                };
                cur_tok = next_t;
                stop_hit = emitToken(cur_tok, allocator, fd, stream, mode, cmpl_id, created, model_name, &parser, &all_tokens, &seen_counts, s_cfg.hasPenalties(), &full_reasoning, &full_content, &streamed_content_len, &full_tcs, stop_strs.items, &completion_tokens, &finish_reason, &client_disconnected);
                think_budget.observeEmitted(cur_tok, parser.curState(), st.tok.tokenBytes(cur_tok));
            }
        }
    }
    const t_done = nowNs();
    const gen_ns = t_done - t_gen0;
    const total_ns = t_done - t_req0;

    if (decode_failed) {
        st.prefix_cache.clear();
        if (st.engine.isDeviceFaulted()) {
            st.unhealthy = true;
            if (st.cfg.exit_on_fault) g_stop_requested.store(true, .release);
        }
        std.debug.print("[req #{d}] {s} FAILED during decode (unhealthy={})\n", .{ st.req_counter, @tagName(mode), st.unhealthy });
        if (!client_disconnected) {
            if (stream) {
                if (is_ollama) {
                    writeAll(fd, "{\"error\":\"Inference failed during decode\",\"done\":true}\n") catch {};
                } else {
                    writeAll(fd, "data: {\"error\":{\"message\":\"Inference failed during decode\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n") catch {};
                }
            } else {
                sendJsonError(fd, allocator, if (st.unhealthy) "503 Service Unavailable" else "500 Internal Server Error", "Inference failed during decode", cors);
            }
        }
        return;
    }

    if (client_disconnected) return;

    if (isShutdownInterrupted(stop_hit, completion_tokens, max_tokens, st.engine.curPos(), st.engine.maxCtx(), g_stop_requested.load(.acquire))) {
        std.debug.print("[req #{d}] {s} INTERRUPTED by server shutdown (prompt={d}, gen={d}tok)\n", .{
            st.req_counter,
            @tagName(mode),
            prompt_ids.len,
            completion_tokens,
        });
        if (stream) {
            if (is_ollama) {
                writeAll(fd, "{\"error\":\"Server shutting down\",\"done\":true}\n") catch {};
            } else {
                writeAll(fd, "data: {\"error\":{\"message\":\"Server shutting down\",\"type\":\"server_error\"}}\n\n") catch {};
            }
        } else {
            sendJsonError(fd, allocator, "503 Service Unavailable", "Server shutting down", cors);
        }
        return;
    }

    // Flush any unmatched stop-string holdback suffix cleanly on completion!
    if (stream and streamed_content_len < full_content.items.len) {
        const rem = full_content.items[streamed_content_len..];
        if (is_ollama) {
            sendOllamaStreamDelta(fd, allocator, model_name, mode == .ollama_generate, false, rem) catch return;
        } else {
            sendOpenAiSseDelta(fd, allocator, cmpl_id, created, model_name, is_raw_completions, "content", rem) catch return;
        }
        streamed_content_len = full_content.items.len;
    }

    // End-of-turn PrefixCache checkpoint for self-contained-snapshot engines: saves (prompt + generated tokens already fed
    // into KV/GDP state) so multi-turn agentic loops (e.g. Pi tool calls) skip re-prefilling the
    // assistant's previous thinking + tool call output on the next turn!
    if (st.cfg.enable_prefix_cache and st.engine.selfContainedSnapshots() and !is_nothink_tail and !decode_failed and !client_disconnected) {
        const cur_p: usize = st.engine.curPos();
        const fed_gen: usize = cur_p -| prompt_ids.len;
        if (fed_gen >= 16 and cur_p <= all_tokens.items.len) {
            if (st.engine.capturePrefixSnapshot(st.allocator, all_tokens.items[0..cur_p], observe_mtp)) |snap_val| {
                var snap = snap_val;
                if (snap.matchesMtpReq(observe_mtp)) {
                    st.prefix_cache.saveTurnEnd(snap, session_tag);
                } else {
                    snap.deinit(st.allocator);
                }
            } else |_| {}
        }
    }

    const dec_tps = if (gen_ns > 0 and completion_tokens > 1)
        @as(f64, @floatFromInt(completion_tokens - 1)) * 1e9 / @as(f64, @floatFromInt(gen_ns))
    else
        0.0;
    st.last_tok_s = dec_tps;
    st.last_prompt_tokens = prompt_ids.len;
    st.last_cached_tokens = reported_cached_tokens;
    var tc_note_buf: [32]u8 = undefined;
    const tc_note: []const u8 = if (think_budget.forced_closed)
        (std.fmt.bufPrint(&tc_note_buf, " think_cap={d}", .{think_budget.reasoning_tokens}) catch "")
    else
        "";
    const req_ane_chunks = st.engine.aneChunksExecuted() -| ane_chunks0;
    var ane_note_buf: [64]u8 = undefined;
    const ane_note: []const u8 = blk_note: {
        if (req_ane_chunks > 0 and mtp_verify_steps > 0) {
            const pct = (mtp_accepted_drafts * 100 + mtp_verify_steps / 2) / mtp_verify_steps;
            break :blk_note std.fmt.bufPrint(&ane_note_buf, " ane_chunks={d} mtp_acc={d}%", .{ req_ane_chunks, pct }) catch "";
        } else if (req_ane_chunks > 0) {
            break :blk_note std.fmt.bufPrint(&ane_note_buf, " ane_chunks={d}", .{req_ane_chunks}) catch "";
        } else if (mtp_verify_steps > 0) {
            const pct = (mtp_accepted_drafts * 100 + mtp_verify_steps / 2) / mtp_verify_steps;
            break :blk_note std.fmt.bufPrint(&ane_note_buf, " mtp_acc={d}%", .{pct}) catch "";
        } else {
            break :blk_note "";
        }
    };
    if (arch_restore.backend != .none) {
        std.debug.print("[req #{d}] {s} prompt={d} (cached={d}, arch={s} {d:.1}ms) prefill={d:.1}ms gen={d}tok ({d:.1} tok/s) finish={s}{s}{s}\n", .{
            st.req_counter,
            @tagName(mode),
            prompt_ids.len,
            reported_cached_tokens,
            @tagName(arch_restore.backend),
            @as(f64, @floatFromInt(arch_restore.elapsed_ns)) / 1e6,
            @as(f64, @floatFromInt(prefill_ns)) / 1e6,
            completion_tokens,
            dec_tps,
            finish_reason,
            tc_note,
            ane_note,
        });
    } else {
        std.debug.print("[req #{d}] {s} prompt={d} (cached={d}) prefill={d:.1}ms gen={d}tok ({d:.1} tok/s) finish={s}{s}{s}\n", .{
            st.req_counter,
            @tagName(mode),
            prompt_ids.len,
            reported_cached_tokens,
            @as(f64, @floatFromInt(prefill_ns)) / 1e6,
            completion_tokens,
            dec_tps,
            finish_reason,
            tc_note,
            ane_note,
        });
    }

    const content_slice = if (want_json_format and !stream) cleanJsonContent(full_content.items) else full_content.items;

    if (stream) {
        if (is_ollama) {
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(allocator);
            var ts_b: [32]u8 = undefined;
            const ts = formatIso8601Utc(unixSec(), &ts_b);
            out.appendSlice(allocator, "{\"model\":") catch return;
            chat_mod.appendJsonString(&out, allocator, model_name) catch return;
            out.appendSlice(allocator, ",\"created_at\":\"") catch return;
            out.appendSlice(allocator, ts) catch return;
            if (mode == .ollama_generate) {
                out.appendSlice(allocator, "\",\"response\":\"\"") catch return;
            } else {
                out.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":\"\"}") catch return;
            }
            var tb: [320]u8 = undefined;
            const tail = std.fmt.bufPrint(
                &tb,
                ",\"done\":true,\"done_reason\":\"{s}\",\"total_duration\":{d},\"load_duration\":0,\"prompt_eval_count\":{d},\"prompt_eval_duration\":{d},\"eval_count\":{d},\"eval_duration\":{d}}}\n",
                .{ finish_reason, total_ns, prompt_ids.len, prefill_ns, completion_tokens, gen_ns },
            ) catch return;
            out.appendSlice(allocator, tail) catch return;
            writeAll(fd, out.items) catch {};
        } else {
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(allocator);
            out.appendSlice(allocator, "data: {\"id\":") catch return;
            chat_mod.appendJsonString(&out, allocator, cmpl_id) catch return;
            var b: [256]u8 = undefined;
            const obj_str = if (is_raw_completions) "text_completion" else "chat.completion.chunk";
            const mid = std.fmt.bufPrint(&b, ",\"object\":\"{s}\",\"created\":{d},\"model\":", .{ obj_str, created }) catch return;
            out.appendSlice(allocator, mid) catch return;
            chat_mod.appendJsonString(&out, allocator, model_name) catch return;
            const fin = std.fmt.bufPrint(
                &b,
                ",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n",
                .{ finish_reason, prompt_ids.len, completion_tokens, prompt_ids.len + completion_tokens, reported_cached_tokens },
            ) catch return;
            out.appendSlice(allocator, fin) catch return;
            writeAll(fd, out.items) catch {};
        }
        return;
    }

    // Non-streaming JSON response
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    if (is_ollama) {
        var ts_b: [32]u8 = undefined;
        const ts = formatIso8601Utc(unixSec(), &ts_b);
        out.appendSlice(allocator, "{\"model\":") catch return;
        chat_mod.appendJsonString(&out, allocator, model_name) catch return;
        out.appendSlice(allocator, ",\"created_at\":\"") catch return;
        out.appendSlice(allocator, ts) catch return;
        if (mode == .ollama_generate) {
            out.appendSlice(allocator, "\",\"response\":") catch return;
            chat_mod.appendJsonString(&out, allocator, content_slice) catch return;
            if (full_reasoning.items.len > 0) {
                out.appendSlice(allocator, ",\"thinking\":") catch return;
                chat_mod.appendJsonString(&out, allocator, full_reasoning.items) catch return;
            }
        } else {
            out.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":") catch return;
            chat_mod.appendJsonString(&out, allocator, content_slice) catch return;
            if (full_reasoning.items.len > 0) {
                out.appendSlice(allocator, ",\"thinking\":") catch return;
                chat_mod.appendJsonString(&out, allocator, full_reasoning.items) catch return;
            }
            if (full_tcs.items.len > 0) {
                out.appendSlice(allocator, ",\"tool_calls\":[") catch return;
                for (full_tcs.items, 0..) |tc, ti| {
                    if (ti > 0) out.append(allocator, ',') catch return;
                    out.appendSlice(allocator, "{\"function\":{\"name\":") catch return;
                    chat_mod.appendJsonString(&out, allocator, tc.name) catch return;
                    out.appendSlice(allocator, ",\"arguments\":") catch return;
                    const trimmed = std.mem.trim(u8, tc.args, " \t\r\n");
                    if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
                        out.appendSlice(allocator, trimmed) catch return;
                    } else {
                        out.appendSlice(allocator, "{}") catch return;
                    }
                    out.appendSlice(allocator, "}}") catch return;
                }
                out.append(allocator, ']') catch return;
            }
            out.append(allocator, '}') catch return;
        }
        var tb: [320]u8 = undefined;
        const tail = std.fmt.bufPrint(
            &tb,
            ",\"done\":true,\"done_reason\":\"{s}\",\"total_duration\":{d},\"load_duration\":0,\"prompt_eval_count\":{d},\"prompt_eval_duration\":{d},\"eval_count\":{d},\"eval_duration\":{d}}}",
            .{ finish_reason, prefill_ns + gen_ns, prompt_ids.len, prefill_ns, completion_tokens, gen_ns },
        ) catch return;
        out.appendSlice(allocator, tail) catch return;
        sendHttpResponse(fd, "200 OK", "application/json", out.items, cors);
        return;
    }

    out.appendSlice(allocator, "{\"id\":") catch return;
    chat_mod.appendJsonString(&out, allocator, cmpl_id) catch return;
    var b: [256]u8 = undefined;
    const obj_str = if (is_raw_completions) "text_completion" else "chat.completion";
    const mid = std.fmt.bufPrint(&b, ",\"object\":\"{s}\",\"created\":{d},\"model\":", .{ obj_str, created }) catch return;
    out.appendSlice(allocator, mid) catch return;
    chat_mod.appendJsonString(&out, allocator, model_name) catch return;
    out.appendSlice(allocator, ",\"system_fingerprint\":\"tako\",\"choices\":[{\"index\":0,") catch return;

    if (is_raw_completions) {
        out.appendSlice(allocator, "\"text\":") catch return;
        chat_mod.appendJsonString(&out, allocator, content_slice) catch return;
        out.appendSlice(allocator, ",\"finish_reason\":") catch return;
        chat_mod.appendJsonString(&out, allocator, finish_reason) catch return;
    } else {
        out.appendSlice(allocator, "\"message\":{\"role\":\"assistant\",\"content\":") catch return;
        if (content_slice.len == 0 and full_tcs.items.len > 0) {
            out.appendSlice(allocator, "null") catch return;
        } else {
            chat_mod.appendJsonString(&out, allocator, content_slice) catch return;
        }
        if (full_reasoning.items.len > 0) {
            out.appendSlice(allocator, ",\"reasoning_content\":") catch return;
            chat_mod.appendJsonString(&out, allocator, full_reasoning.items) catch return;
        }
        if (full_tcs.items.len > 0) {
            out.appendSlice(allocator, ",\"tool_calls\":[") catch return;
            for (full_tcs.items, 0..) |tc, ti| {
                if (ti > 0) out.append(allocator, ',') catch return;
                out.appendSlice(allocator, "{\"id\":") catch return;
                chat_mod.appendJsonString(&out, allocator, tc.id) catch return;
                out.appendSlice(allocator, ",\"type\":\"function\",\"function\":{\"name\":") catch return;
                chat_mod.appendJsonString(&out, allocator, tc.name) catch return;
                out.appendSlice(allocator, ",\"arguments\":") catch return;
                chat_mod.appendJsonString(&out, allocator, tc.args) catch return;
                out.appendSlice(allocator, "}}") catch return;
            }
            out.append(allocator, ']') catch return;
        }
        out.appendSlice(allocator, "},\"finish_reason\":") catch return;
        chat_mod.appendJsonString(&out, allocator, finish_reason) catch return;
    }
    const tail = std.fmt.bufPrint(
        &b,
        "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}",
        .{ prompt_ids.len, completion_tokens, prompt_ids.len + completion_tokens, reported_cached_tokens },
    ) catch return;
    out.appendSlice(allocator, tail) catch return;
    sendHttpResponse(fd, "200 OK", "application/json", out.items, cors);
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
            sendHttpResponse(fd, "200 OK", "application/json", "{\"version\":\"0.5.0-tako\"}", st.cfg.cors_origin);
            return;
        }
    } else if (std.mem.eql(u8, req.method, "POST")) {
        if (!isExactJsonMediaType(req.content_type)) {
            sendJsonError(fd, req_alloc, "415 Unsupported Media Type", "Content-Type must be application/json", st.cfg.cors_origin);
            return;
        }
        if (std.mem.eql(u8, req.path, "/v1/chat/completions")) {
            handleInferenceRequest(st, fd, req.body, .openai_chat, owner, req.session_key);
            return;
        }
        if (std.mem.eql(u8, req.path, "/v1/completions")) {
            handleInferenceRequest(st, fd, req.body, .openai_completions, owner, req.session_key);
            return;
        }
        if (std.mem.eql(u8, req.path, "/api/chat")) {
            handleInferenceRequest(st, fd, req.body, .ollama_chat, owner, req.session_key);
            return;
        }
        if (std.mem.eql(u8, req.path, "/api/generate")) {
            handleInferenceRequest(st, fd, req.body, .ollama_generate, owner, req.session_key);
            return;
        }
        if (std.mem.eql(u8, req.path, "/api/show")) {
            const fam = st.engine.family();
            var show_buf: [256]u8 = undefined;
            const show_body = std.fmt.bufPrint(
                &show_buf,
                "{{\"details\":{{\"format\":\"safetensors\",\"family\":\"{s}\",\"parameter_size\":\"{s}\",\"quantization_level\":\"{s}\"}},\"capabilities\":[\"completion\",\"tools\",\"thinking\"]}}",
                .{ fam.str(), fam.parameterSize(), fam.quantizationLevel() },
            ) catch return;
            sendHttpResponse(fd, "200 OK", "application/json", show_body, st.cfg.cors_origin);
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

    var state = ServerState{
        .allocator = allocator,
        .cfg = q_cfg,
        .engine = .{ .q4_agx = &model },
        .backend_name = "tako-agx",
        .dev_name = dev.probe.path(),
        .dev_isa = @tagName(dev.chip),
        .tok = tk,
        .auth = auth,
        .prefix_cache = PrefixCache.init(allocator),
        .model_digest = computeModelDigest(allocator, q_cfg.model_dir),
        .started_at = unixSec(),
    };
    defer state.prefix_cache.deinit();

    std.debug.print(
        "tako serve listening on http://{s}:{d} | backend=tako-agx | model={s} (qwen4) | device={s} ({s}, cores={d}) | max_ctx={d} | mtp={} | ane_prefill={} | load={d:.2}s | UMA={d} MiB\n",
        .{
            q_cfg.host,
            q_cfg.port,
            q_cfg.model_name,
            dev.probe.path(),
            @tagName(dev.chip),
            dev.probe.params.activeCoreCount(),
            q_cfg.max_ctx,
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

    if (chosen == .agx) {
        if (tk.pretok != .tekken and tk.vocab_size == qwen4_agx.VOCAB) {
            return runServerAgxQwen4(allocator, cfg, auth, &tk);
        }
        if (tk.pretok != .tekken or tk.vocab_size != mistral5_agx.VOCAB) {
            std.debug.print("Apple AGX backend serves Mistral 5 Nano (Tekken v15) or Qwen4-35B-A3B checkpoints\n", .{});
            return error.UnsupportedBackendOption;
        }
        var m5_cfg = cfg;
        if (std.mem.eql(u8, m5_cfg.model_name, "qwen4-35b-a3b")) {
            m5_cfg.model_name = "mistral5-nano-95b-a7b";
        }
        if (m5_cfg.max_ctx > 65536) m5_cfg.max_ctx = 65536;

        var dev = try agx_dev.AgxDevice.init(allocator, .{
            .render_node = m5_cfg.gpu_selector,
            .uma_mb = m5_cfg.vram_budget_mb,
        });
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

        var state = ServerState{
            .allocator = allocator,
            .cfg = m5_cfg,
            .engine = .{ .m5_agx = &model },
            .backend_name = "tako-agx",
            .dev_name = dev.probe.path(),
            .dev_isa = @tagName(dev.chip),
            .tok = &tk,
            .auth = auth,
            .prefix_cache = PrefixCache.init(allocator),
            .model_digest = computeModelDigest(allocator, m5_cfg.model_dir),
            .started_at = unixSec(),
        };
        defer state.prefix_cache.deinit();

        std.debug.print(
            "tako serve listening on http://{s}:{d} | backend=tako-agx | model={s} | device={s} ({s}, cores={d}) | max_ctx={d} | mtp={} | ane_prefill={} | load={d:.2}s | UMA={d} MiB\n",
            .{
                m5_cfg.host,
                m5_cfg.port,
                m5_cfg.model_name,
                dev.probe.path(),
                @tagName(dev.chip),
                dev.probe.params.activeCoreCount(),
                m5_cfg.max_ctx,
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

        var state = ServerState{
            .allocator = allocator,
            .cfg = cfg,
            .engine = .{ .amd = &model },
            .backend_name = "tako-amd",
            .dev_name = dev.node.name(),
            .dev_isa = @tagName(dev.node.isa),
            .tok = &tk,
            .auth = auth,
            .prefix_cache = PrefixCache.init(allocator),
            .model_digest = computeModelDigest(allocator, cfg.model_dir),
            .started_at = unixSec(),
        };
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
            // Destroy hardware AQL queue FIRST so GPU waves are evicted; only scrub/free model if queue teardown succeeded!
            if (dev.destroyQueueChecked()) |_| {
                model.scrubSessionMemoryChecked() catch {};
                model.deinitChecked() catch {};
                model_cleaned = true;
                dev.deinitChecked() catch {};
            } else |_| {
                // Queue destruction failed: retain all device handles/allocations so live DMA cannot race freed pages.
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
        if (std.mem.eql(u8, m5_cfg.model_name, "qwen4-35b-a3b")) {
            m5_cfg.model_name = "mistral5-nano-95b-a7b";
        }
        // Default to CPU+GPU hybrid MoE on 1x GPU unless user explicitly set a huge VRAM cap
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

        var state = ServerState{
            .allocator = allocator,
            .cfg = m5_cfg,
            .engine = .{ .m5_nv = &m5_model },
            .backend_name = "tako-nv-m5",
            .dev_name = dev.caps.name(),
            .dev_isa = @tagName(dev.caps.isa),
            .tok = &tk,
            .auth = auth,
            .prefix_cache = PrefixCache.init(allocator),
            .model_digest = computeModelDigest(allocator, m5_cfg.model_dir),
            .started_at = unixSec(),
        };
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
        // Hybrid CPU+GPU MoE executes on S=1 decode; disable S=2 MTP so requests use the hybrid path.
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

    var state = ServerState{
        .allocator = allocator,
        .cfg = nv_cfg,
        .engine = .{ .nv = &model },
        .backend_name = "tako-nv",
        .dev_name = dev.caps.name(),
        .dev_isa = @tagName(dev.caps.isa),
        .tok = &tk,
        .auth = auth,
        .prefix_cache = PrefixCache.init(allocator),
        .model_digest = computeModelDigest(allocator, nv_cfg.model_dir),
        .started_at = unixSec(),
    };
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
            \\usage: tako serve <model_dir> [--backend auto|nv|amd|agx] [--gpu <pci|index>] [--vram-mb N | --uma-mb N]
            \\                  [--host 127.0.0.1] [--port 8098] [--max-ctx 32768]
            \\                  [--model-name <name>] [--model-alias <alias>]
            \\                  [--kv-q8 | --kv-bf16] [--no-mtp] [--no-prefix-cache] [--ane-prefill]
            \\                  [--api-key <key>] [--api-keys-file <path>] [--cors-origin <origin>]
            \\
        , .{});
        return error.MissingArgs;
    }

    var cfg = ServeConfig{ .model_dir = args[0] };
    var aliases: std.ArrayList([]const u8) = .empty;
    defer aliases.deinit(allocator);

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--backend")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            if (std.mem.eql(u8, args[i], "auto")) {
                cfg.backend = .auto;
            } else if (std.mem.eql(u8, args[i], "nv") or std.mem.eql(u8, args[i], "nvidia")) {
                cfg.backend = .nv;
            } else if (std.mem.eql(u8, args[i], "amd") or std.mem.eql(u8, args[i], "kfd")) {
                cfg.backend = .amd;
            } else if (std.mem.eql(u8, args[i], "agx") or std.mem.eql(u8, args[i], "apple")) {
                cfg.backend = .agx;
            } else {
                return error.InvalidBackend;
            }
        } else if (std.mem.eql(u8, a, "--vram-mb") or std.mem.eql(u8, a, "--uma-mb")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.vram_budget_mb = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, a, "--cache")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.cache_path = args[i];
        } else if (std.mem.eql(u8, a, "--hybrid-moe")) {
            cfg.hybrid_moe = true;
        } else if (std.mem.eql(u8, a, "--cpu-threads")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.cpu_threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--no-dma-promote")) {
            cfg.enable_dma_promote = false;
        } else if (std.mem.eql(u8, a, "--no-fp8-dense")) {
            cfg.fp8_dense = false;
        } else if (std.mem.eql(u8, a, "--amd-layer-slice")) {
            cfg.amd_layer_slice = true;
        } else if (std.mem.eql(u8, a, "--ane-prefill")) {
            cfg.ane_prefill = true;
        } else if (std.mem.eql(u8, a, "--gpu")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.gpu_selector = args[i];
        } else if (std.mem.eql(u8, a, "--host")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.host = args[i];
        } else if (std.mem.eql(u8, a, "--port")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, a, "--max-ctx")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.max_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--model-name")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.model_name = args[i];
        } else if (std.mem.eql(u8, a, "--model-alias")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            try aliases.append(allocator, args[i]);
        } else if (std.mem.eql(u8, a, "--kv-q8")) {
            cfg.kv_q8 = true;
        } else if (std.mem.eql(u8, a, "--kv-bf16")) {
            cfg.kv_q8 = false;
        } else if (std.mem.eql(u8, a, "--no-mtp")) {
            cfg.use_mtp = false;
        } else if (std.mem.eql(u8, a, "--no-prefix-cache")) {
            cfg.enable_prefix_cache = false;
        } else if (std.mem.eql(u8, a, "--kv-archive-slots")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.kv_archive_slots = @min(try std.fmt.parseInt(usize, args[i], 10), qwen4.kv_archive.MAX_SLOTS);
        } else if (std.mem.eql(u8, a, "--api-key")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.api_key = args[i];
        } else if (std.mem.eql(u8, a, "--api-keys-file")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.api_keys_file = args[i];
        } else if (std.mem.eql(u8, a, "--cors-origin")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.cors_origin = args[i];
        } else if (std.mem.eql(u8, a, "--allow-unauthenticated")) {
            cfg.allow_unauthenticated = true;
        } else if (std.mem.eql(u8, a, "--no-exit-on-fault")) {
            cfg.exit_on_fault = false;
        } else if (std.mem.eql(u8, a, "--temp")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.default_temp = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--thinking-budget")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.default_thinking_budget = try std.fmt.parseInt(u32, args[i], 10);
        } else {
            std.debug.print("unexpected argument: {s}\n", .{a});
            return error.UnexpectedArgument;
        }
    }
    cfg.model_aliases = aliases.items;
    try runServer(allocator, cfg);
}

test "ChunkedDecoder handles every byte split boundary, strict hex, and immediate size rejection" {
    const alloc = std.testing.allocator;
    // Oversized declared chunk rejected immediately without waiting for body bytes!
    try std.testing.expectError(error.RequestTooLarge, decodeChunked(alloc, "ffffffffffffffff\r\nabc", 1024));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(alloc, "+5\r\nhello\r\n0\r\n\r\n", 1024));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(alloc, "1_0\r\nabc\r\n0\r\n\r\n", 1024));
    try std.testing.expectError(error.IncompleteChunkedBody, decodeChunked(alloc, "4\r\ntest\r\n", 1024));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(alloc, "4\r\ntestXX0\r\n\r\n", 1024));

    // Feed 1 byte at a time across EVERY split boundary!
    const wire = "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
    for (1..wire.len) |split_at| {
        var dec = ChunkedDecoder{ .max_body_bytes = 1024 };
        defer dec.deinit(alloc);
        const done1 = try dec.feed(alloc, wire[0..split_at]);
        try std.testing.expect(!done1);
        const done2 = try dec.feed(alloc, wire);
        try std.testing.expect(done2);
        try std.testing.expectEqualStrings("hello world", dec.out.items);
    }
}

test "HTTP header validation, exact JSON media type, and streaming stop holdback" {
    try std.testing.expectEqual(@as(usize, 12345), try parseStrictDecUsize("12345"));
    try std.testing.expectError(error.InvalidContentLength, parseStrictDecUsize("1_0"));
    try std.testing.expectError(error.InvalidContentLength, parseStrictDecUsize("+5"));
    try std.testing.expectError(error.InvalidContentLength, parseStrictDecUsize(""));

    try std.testing.expect(isValidHttpHeaderName("Content-Type"));
    try std.testing.expect(!isValidHttpHeaderName("Host "));
    try std.testing.expect(!isValidHttpHeaderName(" Host"));
    try std.testing.expect(!isValidHttpHeaderName(""));

    try std.testing.expect(isExactJsonMediaType("application/json"));
    try std.testing.expect(isExactJsonMediaType("application/json; charset=utf-8"));
    try std.testing.expect(!isExactJsonMediaType("application/json-evil"));
    try std.testing.expect(!isExactJsonMediaType("text/plain"));
    try std.testing.expect(!isExactJsonMediaType(null));

    try std.testing.expect(isAllowedHostHeader("127.0.0.1:8098", "127.0.0.1", 8098));
    try std.testing.expect(isAllowedHostHeader("localhost:8098", "127.0.0.1", 8098));
    try std.testing.expect(!isAllowedHostHeader("evil.example:8098", "127.0.0.1", 8098));
    try std.testing.expect(!isAllowedHostHeader("127.0.0.1:9999", "127.0.0.1", 8098));
    try std.testing.expect(!isAllowedHostHeader(null, "127.0.0.1", 8098));

    const stops = [_][]const u8{ "END_STOP", "\nUser:" };
    try std.testing.expectEqual(@as(usize, 4), longestStopPrefixSuffix("hello END_", &stops));
    try std.testing.expectEqual(@as(usize, 3), longestStopPrefixSuffix("abc\nUs", &stops));
    try std.testing.expectEqual(@as(usize, 0), longestStopPrefixSuffix("hello world", &stops));

    // Dead-zone overflow guard (client clamping max_tokens <= 16 within 4096 of max_ctx)
    try std.testing.expect(exceedsEffectiveContext(64630, 1, 65536));
    try std.testing.expect(exceedsEffectiveContext(127000, 1, 131072));
    try std.testing.expect(exceedsEffectiveContext(65532, 64, 65536));
    try std.testing.expect(!exceedsEffectiveContext(500, 1, 65536));
    try std.testing.expect(!exceedsEffectiveContext(64630, 64, 65536));

    // Shutdown interruption must not masquerade as finish_reason="length"
    try std.testing.expect(isShutdownInterrupted(false, 262, 16384, 15760, 131072, true));
    try std.testing.expect(!isShutdownInterrupted(true, 262, 16384, 15760, 131072, true));
    try std.testing.expect(!isShutdownInterrupted(false, 16384, 16384, 31000, 131072, true));
    try std.testing.expect(!isShutdownInterrupted(false, 262, 16384, 131072, 131072, true));
    try std.testing.expect(!isShutdownInterrupted(false, 262, 16384, 15760, 131072, false));
}

test "ThinkingBudget reserves answer runway and closes cleanly at sentence/newline or hard limit" {
    // Default high effort @ 16384 -> 4096 reserved for answer, 12288 hard / 12224 soft
    var tb_hi = ThinkingBudget.init(true, .high, 16384, null);
    try std.testing.expectEqual(@as(u32, 12288), tb_hi.hard_limit);
    try std.testing.expectEqual(@as(u32, 12224), tb_hi.soft_limit);
    try std.testing.expect(!tb_hi.shouldForceClose(.reasoning));

    // Default low effort @ 16384 -> capped at 4096
    const tb_lo = ThinkingBudget.init(true, .low, 16384, null);
    try std.testing.expectEqual(@as(u32, 4096), tb_lo.hard_limit);

    // Default xhigh effort @ 16384 -> 2048 reserved for answer, 14336 hard
    const tb_xhi = ThinkingBudget.init(true, .xhigh, 16384, null);
    try std.testing.expectEqual(@as(u32, 14336), tb_xhi.hard_limit);

    // Disabled for tiny smoke tests (< 512) unless explicitly requested, or when effort == .off, or explicit 0
    try std.testing.expectEqual(@as(u32, 0), ThinkingBudget.init(true, .high, 128, null).hard_limit);
    try std.testing.expectEqual(@as(u32, 0), ThinkingBudget.init(false, .high, 16384, null).hard_limit);
    try std.testing.expectEqual(@as(u32, 0), ThinkingBudget.init(true, .off, 16384, null).hard_limit);
    try std.testing.expectEqual(@as(u32, 0), ThinkingBudget.init(true, .high, 16384, 0).hard_limit);

    // Explicit small budget closes at sentence boundary within soft grace window, or hard limit otherwise
    var tb_exp = ThinkingBudget.init(true, .high, 200, 16);
    try std.testing.expectEqual(@as(u32, 16), tb_exp.hard_limit);
    try std.testing.expectEqual(@as(u32, 12), tb_exp.soft_limit);
    for (0..11) |_| tb_exp.observeEmitted(100, .reasoning, "word ");
    try std.testing.expect(!tb_exp.shouldForceClose(.reasoning));
    tb_exp.observeEmitted(101, .reasoning, "done. ");
    try std.testing.expect(tb_exp.shouldForceClose(.reasoning));
    try std.testing.expect(!tb_exp.shouldForceClose(.normal));
    tb_exp.forced_closed = true;
    try std.testing.expect(!tb_exp.shouldForceClose(.reasoning));

    // Without punctuation/newline, triggers at hard limit
    var tb_hard = ThinkingBudget.init(true, .high, 200, 16);
    for (0..15) |_| tb_hard.observeEmitted(100, .reasoning, "abc");
    try std.testing.expect(!tb_hard.shouldForceClose(.reasoning));
    tb_hard.observeEmitted(100, .reasoning, "abc");
    try std.testing.expect(tb_hard.shouldForceClose(.reasoning));

    // Explicit budget larger than small max_tokens reserves effective_max/4 (capped at 512) for the visible answer
    const tb_small_cap = ThinkingBudget.init(true, .low, 400, 512);
    try std.testing.expectEqual(@as(u32, 300), tb_small_cap.hard_limit);
    try std.testing.expectEqual(@as(u32, 236), tb_small_cap.soft_limit);

    // Large max_tokens (e.g. 8192) leaves normal explicit effort budgets untouched, caps extreme budgets to leave 512
    const tb_large_cap = ThinkingBudget.init(true, .high, 8192, 1536);
    try std.testing.expectEqual(@as(u32, 1536), tb_large_cap.hard_limit);
    const tb_large_extreme = ThinkingBudget.init(true, .high, 8192, 8000);
    try std.testing.expectEqual(@as(u32, 7680), tb_large_extreme.hard_limit);

    // Tiny effective_max=4 reserves 3 tokens (S=2 overshoot + [/THINK] + >=1 visible answer token); 3 disables cap
    const tb_tiny = ThinkingBudget.init(true, .low, 4, 512);
    try std.testing.expectEqual(@as(u32, 1), tb_tiny.hard_limit);
    try std.testing.expectEqual(@as(u32, 0), ThinkingBudget.init(true, .low, 3, 512).hard_limit);
}

test "planSystemCheckpoints plans aligned pre-tail, backed-off LCP, and volatile tail skip" {
    // Session 1 cold Pi prompt with tools (sys_msg_end=1200, sys_end=1940, prompt=1957):
    // Anchors pre_tail on sys_msg_end -> saves 1025 (1024+1) + 1940 so Session 2 immediately hits 1025!
    const p_pi1 = planSystemCheckpoints(0, 1940, 1200, 0, false, 1957, true);
    try std.testing.expectEqual(@as(usize, 2), p_pi1.len);
    try std.testing.expectEqual(@as(usize, 1025), p_pi1.cuts[0]);
    try std.testing.expectEqual(@as(usize, 1940), p_pi1.cuts[1]);

    // Session 2 cold Pi prompt (real mismatch at ~1180): restores 1025, saves 1152, skips volatile 1940!
    const p_pi2 = planSystemCheckpoints(1025, 1940, 1200, 1180, true, 1957, true);
    try std.testing.expectEqual(@as(usize, 1), p_pi2.len);
    try std.testing.expectEqual(@as(usize, 1152), p_pi2.cuts[0]);

    // Session 3+ cold Pi prompt: restores 1152 directly -> 0 extra checkpoints (zero slot churn)!
    const p_pi3 = planSystemCheckpoints(1152, 1940, 1200, 1180, true, 1957, true);
    try std.testing.expectEqual(@as(usize, 0), p_pi3.len);

    // Fully matching shorter checkpoint (diverged=false) must NOT falsely suppress stable sys_end!
    const p_stable = planSystemCheckpoints(1025, 1940, 1200, 1025, false, 1957, true);
    try std.testing.expectEqual(@as(usize, 1), p_stable.len);
    try std.testing.expectEqual(@as(usize, 1940), p_stable.cuts[0]);

    // Session 1 long system prompt without separate tools (sys_msg_end=2050, sys_end=2050, prompt=2107): saves 1537 + 2050
    const p1 = planSystemCheckpoints(0, 2050, 2050, 0, false, 2107, true);
    try std.testing.expectEqual(@as(usize, 2), p1.len);
    try std.testing.expectEqual(@as(usize, 1537), p1.cuts[0]);
    try std.testing.expectEqual(@as(usize, 2050), p1.cuts[1]);

    // Session 2 different cwd/time: restores 1537, LCP=1980 (diverged) -> saves 1920, skips volatile 2050!
    const p2 = planSystemCheckpoints(1537, 2050, 2050, 1980, true, 2107, true);
    try std.testing.expectEqual(@as(usize, 1), p2.len);
    try std.testing.expectEqual(@as(usize, 1920), p2.cuts[0]);
    try std.testing.expectEqual(@as(usize, 0), p2.cuts[0] % 64);

    // Session 3+ (even hours later): restores 1920 directly -> 0 extra checkpoints!
    const p3 = planSystemCheckpoints(1920, 2050, 2050, 1980, true, 2107, true);
    try std.testing.expectEqual(@as(usize, 0), p3.len);

    // Earlier LCP (< pre_tail) is NOT suppressed by pre_tail: both 1152 and 1537 are scheduled in sorted order
    // (and volatile 2050 is skipped because best_lcp=1200 observed real divergence before 2050!)
    const p_early = planSystemCheckpoints(0, 2050, 2050, 1200, true, 2107, true);
    try std.testing.expectEqual(@as(usize, 2), p_early.len);
    try std.testing.expectEqual(@as(usize, 1152), p_early.cuts[0]);
    try std.testing.expectEqual(@as(usize, 1537), p_early.cuts[1]);

    // Small system prompt (<1024): saves exact sys_end once
    const p_small = planSystemCheckpoints(0, 400, 400, 0, false, 500, true);
    try std.testing.expectEqual(@as(usize, 1), p_small.len);
    try std.testing.expectEqual(@as(usize, 400), p_small.cuts[0]);

    // Non-Mistral5 preserves single sys_end checkpoint
    const p_q4 = planSystemCheckpoints(0, 2050, 0, 1980, true, 2107, false);
    try std.testing.expectEqual(@as(usize, 1), p_q4.len);
    try std.testing.expectEqual(@as(usize, 2050), p_q4.cuts[0]);

    // PrefixCache slot boundary & budget invariants (4/8/10, 2 GiB total w/ anon turn-end yield, 384 MiB sys cap)
    try std.testing.expectEqual(@as(usize, 4), PrefixCache.SYS_SLOTS);
    try std.testing.expectEqual(@as(usize, 8), PrefixCache.PROMPT_SLOTS);
    try std.testing.expectEqual(@as(usize, 10), PrefixCache.MAX_SNAPS);
    try std.testing.expectEqual(@as(usize, 2048 * 1024 * 1024), PrefixCache.MAX_CACHE_BYTES);
    try std.testing.expectEqual(@as(usize, 384 * 1024 * 1024), PrefixCache.SYS_BUDGET_BYTES);
}

fn makeSyntheticM5AgxSnap(allocator: std.mem.Allocator, doc_id: u32, tok_len: usize, payload_bytes: usize, mtp_ready: bool) !AnyPrefixSnapshot {
    const toks = try allocator.alloc(u32, tok_len);
    errdefer allocator.free(toks);
    for (toks, 0..) |*t, i| t.* = doc_id * 100000 + @as(u32, @intCast(i));
    const kv = try allocator.alloc(u8, payload_bytes);
    errdefer allocator.free(kv);
    @memset(kv, 0);
    const tail: []u8 = if (mtp_ready) try allocator.alloc(u8, 16) else &.{};
    return .{ .mistral5_agx = .{
        .tokens = toks,
        .pos = @intCast(tok_len),
        .gdp_state = &.{},
        .gdp_conv = &.{},
        .mqa_kv = kv,
        .mtp_kv = &.{},
        .mtp_h_tail = tail,
        .mtp_pos = if (mtp_ready and tok_len > 0) @intCast(tok_len - 1) else 0,
        .mtp_ready = mtp_ready,
    } };
}

test "PrefixCache 4-slot LRU & 20K/51K/31K coexistence under 2 GiB cap" {
    const alloc = std.testing.allocator;
    // Scale 1 MiB -> 1 KiB so tests run in <1 ms on any host while exercising exact 2048/384/617/395/270 ratios!
    const K: usize = 1024;
    var cache = PrefixCache.init(alloc);
    cache.max_cache_bytes = 2048 * K;
    cache.sys_budget_bytes = 384 * K;
    defer cache.deinit();

    // 1. Seed 4 SYS_SLOTS (~64 MiB eq each -> 256 <= 384 SYS cap)
    for (0..4) |si| {
        const s = try makeSyntheticM5AgxSnap(alloc, @intCast(10 + si), 64, 64 * K, true);
        cache.saveSystemPrompt(s);
    }

    // 2. Reproduce exact 20K -> 20K -> 51K -> 51K -> 31K -> 31K -> 51K sequence with distinct docs & anon turn-ends!
    // Exact Mistral 5 Nano Agx ratios: 20K=270, 51K=617, 31K=395 (sum = 1282 + 256 sys = 1538 <= 2048).
    var q20: [200]u32 = undefined;
    var q51: [200]u32 = undefined;
    var q31: [200]u32 = undefined;
    for (0..200) |i| {
        q20[i] = 1 * 100000 + @as(u32, @intCast(i));
        q51[i] = 2 * 100000 + @as(u32, @intCast(i));
        q31[i] = 3 * 100000 + @as(u32, @intCast(i));
    }

    // 20K cold + anon turn-end
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 1, 199, 270 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 1, 200, 272 * K, true), 0);
    try std.testing.expect(cache.findBestMatch(&q20, true, 0) != null);

    // 51K cold + anon turn-end + repeat
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 2, 199, 617 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 2, 200, 620 * K, true), 0);
    try std.testing.expect(cache.findBestMatch(&q51, true, 0) != null);

    // 31K cold + anon turn-end + repeat
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 3, 199, 395 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 3, 200, 398 * K, true), 0);
    try std.testing.expect(cache.findBestMatch(&q31, true, 0) != null);

    // Final 51K repeat MUST HIT (coexists with 31K AND 20K under 2 GiB cap!)
    const hit51 = cache.findBestMatch(&q51, true, 0);
    try std.testing.expect(hit51 != null);
    try std.testing.expectEqual(@as(usize, 199), cache.snaps[hit51.?].?.tokensSlice().len);
    try std.testing.expect(cache.findBestMatch(&q31, true, 0) != null);
    try std.testing.expect(cache.findBestMatch(&q20, true, 0) != null);
    try std.testing.expect(cache.totalBytes() <= cache.max_cache_bytes);

    // 3. Exercise 4-slot LRU eviction: fill 4 prompt slots (docs 1..4), hit oldest doc 1 to refresh LRU,
    //    then insert doc 5 -> oldest unrefreshed doc 2 must be evicted while refreshed doc 1 survives!
    cache.clear();
    var docs: [5][32]u32 = undefined;
    for (0..5) |d| {
        for (0..32) |i| docs[d][i] = @as(u32, @intCast(d + 1)) * 100000 + @as(u32, @intCast(i));
    }
    for (0..4) |d| {
        cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, @intCast(d + 1), 31, 16 * K, true), 0);
    }
    // Hit doc 0 (oldest slot) so doc 1 becomes true LRU!
    try std.testing.expect(cache.findBestMatch(&docs[0], true, 0) != null);
    // Insert 5th distinct prompt -> MUST evict doc 1, keeping refreshed doc 0!
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 5, 31, 16 * K, true), 0);
    try std.testing.expect(cache.findBestMatch(&docs[0], true, 0) != null);
    try std.testing.expect(cache.findBestMatch(&docs[1], true, 0) == null);
    try std.testing.expect(cache.findBestMatch(&docs[4], true, 0) != null);

    // 4. Plain identical-token save must NOT downgrade an existing MTP-ready prompt-end slot!
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 1, 31, 16 * K, false), 0);
    try std.testing.expect(cache.findBestMatch(&docs[0], true, 0) != null);

    // 5. Mixed-tag turn-end slots: incoming anonymous turn-end MUST prefer evicting an existing
    //    anonymous turn-end over an older session-tagged turn-end!
    cache.clear();
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 1, 31, 16 * K, true), 0xCAFE);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 2, 31, 16 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 3, 31, 16 * K, true), 0);
    try std.testing.expect(cache.findBestMatch(&docs[0], true, 0xCAFE) != null);
    try std.testing.expect(cache.findBestMatch(&docs[1], true, 0) == null);
    try std.testing.expect(cache.findBestMatch(&docs[2], true, 0) != null);

    // 6. Session-tagged 20K -> 51K -> 31K -> 51K(repeat+turn-end!) -> 20K coexistence:
    //    Turn-end admissions yield before Tier 2 so ALL THREE (20K, 31K, 51K) stay cached under 2 GiB!
    cache.clear();
    for (0..4) |si| {
        cache.saveSystemPrompt(try makeSyntheticM5AgxSnap(alloc, @intCast(20 + si), 64, 64 * K, true));
    }
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 1, 199, 270 * K, true), 0xA001);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 1, 200, 272 * K, true), 0xA001);
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 2, 199, 617 * K, true), 0xA002);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 2, 200, 620 * K, true), 0xA002);
    cache.saveForSession(try makeSyntheticM5AgxSnap(alloc, 3, 199, 395 * K, true), 0xA003);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 3, 200, 398 * K, true), 0xA003);
    // 51K repeat hits and tries to save a 620 MiB tagged turn-end (would exceed 2048 MiB -> yields cleanly!)
    try std.testing.expect(cache.findBestMatch(&q51, true, 0xA002) != null);
    cache.saveTurnEnd(try makeSyntheticM5AgxSnap(alloc, 2, 200, 620 * K, true), 0xA002);
    // ALL THREE prompt-ends (51K, 31K, AND 20K!) MUST still hit!
    try std.testing.expect(cache.findBestMatch(&q51, true, 0xA002) != null);
    try std.testing.expect(cache.findBestMatch(&q31, true, 0xA003) != null);
    try std.testing.expect(cache.findBestMatch(&q20, true, 0xA001) != null);
    try std.testing.expect(cache.totalBytes() <= cache.max_cache_bytes);
}

fn makeSyntheticQ4AgxSnap(allocator: std.mem.Allocator, doc_id: u32, tok_len: usize, payload_bytes: usize, mtp_ready: bool) !AnyPrefixSnapshot {
    const toks = try allocator.alloc(u32, tok_len);
    errdefer allocator.free(toks);
    for (toks, 0..) |*t, i| t.* = doc_id * 100000 + @as(u32, @intCast(i));
    const kv = try allocator.alloc(u8, payload_bytes);
    errdefer allocator.free(kv);
    @memset(kv, 0);
    const empty = [_]u8{};
    return .{ .qwen4_agx = .{
        .tokens = toks,
        .pos = @intCast(tok_len),
        .mtp_pos = if (mtp_ready and tok_len > 0) @intCast(tok_len - 1) else 0,
        .mtp_ready = mtp_ready,
        .ple_prev_toks = .{ 0, 0 },
        .ple_conv_state = try allocator.dupe(u8, &empty),
        .gdn_conv = try allocator.dupe(u8, &empty),
        .gdn_state = try allocator.dupe(u8, &empty),
        .attn_kv = kv,
        .mtp_kv = try allocator.dupe(u8, &empty),
        .mtp_prev_tail = try allocator.dupe(u8, &empty),
    } };
}

test "ServeEngine family / selfContainedSnapshots split (AGX Qwen4 shares Mistral cache semantics)" {
    const q4a: ServeEngine = .{ .q4_agx = undefined };
    const m5a: ServeEngine = .{ .m5_agx = undefined };
    const q4n: ServeEngine = .{ .nv = undefined };
    const q4amd: ServeEngine = .{ .amd = undefined };
    try std.testing.expectEqual(ModelFamily.qwen4, q4a.family());
    try std.testing.expectEqual(ModelFamily.mistral5, m5a.family());
    try std.testing.expect(q4a.selfContainedSnapshots() and m5a.selfContainedSnapshots());
    try std.testing.expect(!q4n.selfContainedSnapshots() and !q4amd.selfContainedSnapshots());
    try std.testing.expect(q4a.hasMtpChunkPrefill() and m5a.hasMtpChunkPrefill() and !q4n.hasMtpChunkPrefill());
    try std.testing.expectEqual(@as(usize, qwen4_agx.MAX_BATCH), q4a.maxBatch(4096));
    try std.testing.expectEqual(@as(usize, 4096), q4n.maxBatch(4096));
    try std.testing.expectEqual(qwen4.VOCAB, q4a.vocabSize());
    try std.testing.expectEqualStrings("qwen4", q4a.family().str());
    try std.testing.expectEqualStrings("95B-A7B", m5a.family().parameterSize());
}

test "defaultThinkingBudget per model family" {
    // Mistral 5: unchanged v18-v21 map
    try std.testing.expectEqual(@as(?u32, 512), defaultThinkingBudget(.mistral5, "low", null));
    try std.testing.expectEqual(@as(?u32, 512), defaultThinkingBudget(.mistral5, "none", null));
    try std.testing.expectEqual(@as(?u32, 1536), defaultThinkingBudget(.mistral5, "medium", null));
    try std.testing.expectEqual(@as(?u32, 2048), defaultThinkingBudget(.mistral5, "high", null));
    try std.testing.expectEqual(@as(?u32, null), defaultThinkingBudget(.mistral5, "max", null));
    try std.testing.expectEqual(@as(?u32, 256), defaultThinkingBudget(.mistral5, null, false));
    try std.testing.expectEqual(@as(?u32, 1536), defaultThinkingBudget(.mistral5, null, null));
    // Qwen4: only explicit low/minimal/medium add a soft cap; default stays uncapped on every backend
    try std.testing.expectEqual(@as(?u32, 1024), defaultThinkingBudget(.qwen4, "low", null));
    try std.testing.expectEqual(@as(?u32, 1024), defaultThinkingBudget(.qwen4, "minimal", null));
    try std.testing.expectEqual(@as(?u32, 2048), defaultThinkingBudget(.qwen4, "medium", null));
    try std.testing.expectEqual(@as(?u32, null), defaultThinkingBudget(.qwen4, "high", null));
    try std.testing.expectEqual(@as(?u32, null), defaultThinkingBudget(.qwen4, "none", null));
    try std.testing.expectEqual(@as(?u32, null), defaultThinkingBudget(.qwen4, null, null));
    try std.testing.expectEqual(@as(?u32, null), defaultThinkingBudget(.qwen4, null, false));
}

test "PrefixCache AGX Qwen4 20K/51K/31K coexistence under 2 GiB cap" {
    const alloc = std.testing.allocator;
    // Scale 1 MiB -> 1 KiB. Exact Qwen4-35B-A3B AGX snapshot sizes (Q8_0 10 FullAttn + MTP KV = 11,440 B/token,
    // + 61.6 MiB fixed GDN/conv/PLE state): Qwen4 tokenizer 20K=21,435 tok -> 296 MiB, 31K=33,793 -> 431 MiB,
    // 51K=55,794 -> 671 MiB, Pi ~1.95K-token system checkpoint -> 83 MiB (4 x 83 = 332 <= 384 SYS cap).
    const K: usize = 1024;
    var cache = PrefixCache.init(alloc);
    cache.max_cache_bytes = 2048 * K;
    cache.sys_budget_bytes = 384 * K;
    defer cache.deinit();

    for (0..4) |si| {
        cache.saveSystemPrompt(try makeSyntheticQ4AgxSnap(alloc, @intCast(10 + si), 64, 83 * K, true));
    }

    var q20: [200]u32 = undefined;
    var q51: [200]u32 = undefined;
    var q31: [200]u32 = undefined;
    for (0..200) |i| {
        q20[i] = 1 * 100000 + @as(u32, @intCast(i));
        q51[i] = 2 * 100000 + @as(u32, @intCast(i));
        q31[i] = 3 * 100000 + @as(u32, @intCast(i));
    }

    // Anonymous 20K -> 51K -> 31K with turn-ends (turn-ends must yield before evicting prompt-ends)
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 1, 199, 296 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 1, 200, 298 * K, true), 0);
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 2, 199, 671 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 2, 200, 674 * K, true), 0);
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 3, 199, 431 * K, true), 0);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 3, 200, 434 * K, true), 0);

    const hit51 = cache.findBestMatch(&q51, true, 0);
    try std.testing.expect(hit51 != null);
    try std.testing.expect(cache.snaps[hit51.?].?.tokensSlice().len >= 199);
    try std.testing.expect(cache.findBestMatch(&q31, true, 0) != null);
    try std.testing.expect(cache.findBestMatch(&q20, true, 0) != null);
    try std.testing.expect(cache.totalBytes() <= cache.max_cache_bytes);

    // Session-tagged variant incl. a 51K repeat that tries to admit another 674 MiB turn-end
    cache.clear();
    for (0..4) |si| {
        cache.saveSystemPrompt(try makeSyntheticQ4AgxSnap(alloc, @intCast(20 + si), 64, 83 * K, true));
    }
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 1, 199, 296 * K, true), 0xB001);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 1, 200, 298 * K, true), 0xB001);
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 2, 199, 671 * K, true), 0xB002);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 2, 200, 674 * K, true), 0xB002);
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 3, 199, 431 * K, true), 0xB003);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 3, 200, 434 * K, true), 0xB003);
    try std.testing.expect(cache.findBestMatch(&q51, true, 0xB002) != null);
    cache.saveTurnEnd(try makeSyntheticQ4AgxSnap(alloc, 2, 200, 674 * K, true), 0xB002);
    try std.testing.expect(cache.findBestMatch(&q51, true, 0xB002) != null);
    try std.testing.expect(cache.findBestMatch(&q31, true, 0xB003) != null);
    try std.testing.expect(cache.findBestMatch(&q20, true, 0xB001) != null);
    try std.testing.expect(cache.totalBytes() <= cache.max_cache_bytes);

    // MTP-ready gating: a non-MTP Qwen4 AGX snapshot never satisfies an MTP-requiring lookup
    cache.clear();
    cache.saveForSession(try makeSyntheticQ4AgxSnap(alloc, 7, 31, 16 * K, false), 0);
    var q7: [32]u32 = undefined;
    for (0..32) |i| q7[i] = 7 * 100000 + @as(u32, @intCast(i));
    try std.testing.expect(cache.findBestMatch(&q7, true, 0) == null);
    try std.testing.expect(cache.findBestMatch(&q7, false, 0) != null);
}
