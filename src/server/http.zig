//! Zero-libc Linux HTTP/1.1, dual-stack IPv4/IPv6 transport, RFC 9112 chunked
//! framing, API-key authentication, SSE/Ollama streaming writers, and signal helpers.

const std = @import("std");
const linux = std.os.linux;
const chat_mod = @import("../chat_template.zig");

pub const OwnerId = [32]u8;
pub const DEFAULT_OWNER: OwnerId = [_]u8{0xA5} ** 32;

pub var g_stop_requested: std.atomic.Value(bool) = .init(false);

fn handleStopSignal(_: linux.SIG) callconv(.c) void {
    g_stop_requested.store(true, .release);
}

pub fn installSignalHandlers() void {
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

pub fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub fn unixSec() i64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.REALTIME, &ts);
    return @intCast(ts.sec);
}

pub fn formatIso8601Utc(sec_i64: i64, buf: *[32]u8) []const u8 {
    const sec: u64 = if (sec_i64 > 0) @intCast(sec_i64) else 0;
    const es = std.time.epoch.EpochSeconds{ .secs = sec };
    const yd = es.getEpochDay().calculateYearDay();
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

pub fn openReadOnly(path_z: [*:0]const u8) ?i32 {
    const rc = linux.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return null;
    return @intCast(rc);
}

pub fn readFd(fd: i32, dst: []u8) isize {
    while (true) {
        const rc = linux.read(fd, dst.ptr, dst.len);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return -1;
        return @intCast(rc);
    }
}

pub fn closeFd(fd: i32) void {
    if (fd >= 0) _ = linux.close(fd);
}

pub fn writeAll(fd: i32, data: []const u8) !void {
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
pub const ZeroingAllocator = struct {
    child: std.mem.Allocator,

    pub fn allocator(self: *ZeroingAllocator) std.mem.Allocator {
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

pub const AuthStore = struct {
    salt: [32]u8,
    require_auth: bool = false,
    allowed_hashes: std.ArrayListUnmanaged(OwnerId) = .empty,

    pub fn init(allocator: std.mem.Allocator, api_key: ?[]const u8, api_keys_file: ?[]const u8) !AuthStore {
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

    pub fn deinit(self: *AuthStore, allocator: std.mem.Allocator) void {
        if (self.allowed_hashes.items.len > 0) {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.allowed_hashes.items));
        }
        self.allowed_hashes.deinit(allocator);
        std.crypto.secureZero(u8, &self.salt);
    }

    pub fn hashToken(self: *const AuthStore, token: []const u8) OwnerId {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(&self.salt);
        h.update(&[_]u8{0});
        h.update(token);
        var out: OwnerId = undefined;
        h.final(&out);
        return out;
    }

    pub fn authenticate(self: *const AuthStore, token_opt: ?[]const u8) ?OwnerId {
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

pub fn computeModelDigest(allocator: std.mem.Allocator, model_dir: []const u8) [64]u8 {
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

pub fn bindAndListen(host: []const u8, port: u16) !i32 {
    const is_v6 = std.mem.eql(u8, host, "::") or std.mem.eql(u8, host, "::1");
    const family: u32 = if (is_v6) linux.AF.INET6 else linux.AF.INET;
    const sock_rc = linux.socket(family, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, 0);
    if (linux.errno(sock_rc) != .SUCCESS) return error.SocketCreateFailed;
    const fd: i32 = @intCast(sock_rc);
    errdefer closeFd(fd);

    const one: i32 = 1;
    _ = linux.setsockopt(fd, linux.SOL.SOCKET, linux.SO.REUSEADDR, std.mem.asBytes(&one).ptr, @sizeOf(i32));

    if (is_v6) {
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
        if (linux.errno(linux.bind(fd, @ptrCast(&sa6), @sizeOf(linux.sockaddr.in6))) != .SUCCESS) {
            return error.SocketBindFailed;
        }
    } else {
        const ip = try parseIpv4Be(host);
        const sa = linux.sockaddr.in{
            .family = linux.AF.INET,
            .port = std.mem.nativeToBig(u16, port),
            .addr = @bitCast(ip),
        };
        if (linux.errno(linux.bind(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in))) != .SUCCESS) {
            return error.SocketBindFailed;
        }
    }

    if (linux.errno(linux.listen(fd, 64)) != .SUCCESS) return error.SocketListenFailed;
    return fd;
}

pub fn configureClientSocket(fd: i32, timeout_sec: u32) void {
    const one: i32 = 1;
    _ = linux.setsockopt(fd, linux.IPPROTO.TCP, linux.TCP.NODELAY, std.mem.asBytes(&one).ptr, @sizeOf(i32));
    if (timeout_sec > 0) {
        const tv = linux.timeval{ .sec = @intCast(timeout_sec), .usec = 0 };
        _ = linux.setsockopt(fd, linux.SOL.SOCKET, linux.SO.RCVTIMEO, std.mem.asBytes(&tv).ptr, @sizeOf(linux.timeval));
        _ = linux.setsockopt(fd, linux.SOL.SOCKET, linux.SO.SNDTIMEO, std.mem.asBytes(&tv).ptr, @sizeOf(linux.timeval));
    }
}

pub fn sendHttpResponse(fd: i32, status: []const u8, content_type: []const u8, body: []const u8, cors_origin: ?[]const u8) void {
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

pub fn sendJsonError(fd: i32, allocator: std.mem.Allocator, status: []const u8, msg: []const u8, cors_origin: ?[]const u8) void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    buf.appendSlice(allocator, "{\"error\":{\"message\":") catch return;
    chat_mod.appendJsonString(&buf, allocator, msg) catch return;
    buf.appendSlice(allocator, ",\"type\":\"invalid_request_error\"}}") catch return;
    sendHttpResponse(fd, status, "application/json", buf.items, cors_origin);
}

pub fn exceedsEffectiveContext(prompt_tokens: usize, requested_max_tokens: u32, max_ctx: u32) bool {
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
pub fn isShutdownInterrupted(
    stop_hit: bool,
    completion_tokens: u32,
    max_tokens: u32,
    cur_pos: u32,
    max_ctx: u32,
    stop_requested: bool,
) bool {
    return stop_requested and !stop_hit and completion_tokens < max_tokens and cur_pos < max_ctx;
}

pub fn sendContextLengthExceeded(fd: i32, allocator: std.mem.Allocator, prompt_tokens: usize, max_ctx: u32, cors_origin: ?[]const u8) void {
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

pub fn clientSocketClosed(fd: i32) bool {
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

pub fn sendStreamHeaders(fd: i32, content_type: []const u8, cors_origin: ?[]const u8) !void {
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

pub const HttpRequest = struct {
    method: []u8,
    path: []u8,
    body: []u8,
    auth_token: ?[]u8 = null,
    content_type: ?[]u8 = null,
    host_header: ?[]u8 = null,
    session_key: ?[]u8 = null,

    pub fn deinit(self: *HttpRequest, allocator: std.mem.Allocator) void {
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

pub fn parseStrictDecUsize(s: []const u8) !usize {
    if (s.len == 0) return error.InvalidContentLength;
    var val: usize = 0;
    for (s) |c| {
        if (c < '0' or c > '9') return error.InvalidContentLength;
        val = std.math.mul(usize, val, 10) catch return error.InvalidContentLength;
        val = std.math.add(usize, val, c - '0') catch return error.InvalidContentLength;
    }
    return val;
}

pub fn parseStrictHexUsize(s: []const u8) !usize {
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

pub fn isValidHttpHeaderName(name: []const u8) bool {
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

pub fn isExactJsonMediaType(ct_opt: ?[]const u8) bool {
    const ct = ct_opt orelse return false;
    const semi = std.mem.indexOfScalar(u8, ct, ';') orelse ct.len;
    const media = std.mem.trim(u8, ct[0..semi], " \t");
    return std.ascii.eqlIgnoreCase(media, "application/json");
}

pub fn isLoopbackBindHost(bind_host: []const u8) bool {
    return std.mem.eql(u8, bind_host, "127.0.0.1") or
        std.ascii.eqlIgnoreCase(bind_host, "localhost") or
        std.mem.eql(u8, bind_host, "::1");
}

pub fn isAllowedHostHeader(host_hdr: ?[]const u8, bind_host: []const u8, port: u16) bool {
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
pub const ChunkedDecoder = struct {
    out: std.ArrayList(u8) = .empty,
    pos: usize = 0,
    state: enum { size_line, data, data_crlf, trailer, done } = .size_line,
    remaining_chunk: usize = 0,
    max_body_bytes: usize,

    pub fn deinit(self: *ChunkedDecoder, allocator: std.mem.Allocator) void {
        std.crypto.secureZero(u8, self.out.items);
        self.out.deinit(allocator);
    }

    pub fn feed(self: *ChunkedDecoder, allocator: std.mem.Allocator, raw: []const u8) !bool {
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

pub fn decodeChunked(allocator: std.mem.Allocator, raw: []const u8, max_body_bytes: usize) ![]u8 {
    var dec = ChunkedDecoder{ .max_body_bytes = max_body_bytes };
    errdefer dec.deinit(allocator);
    const done = try dec.feed(allocator, raw);
    if (!done) return error.IncompleteChunkedBody;
    return dec.out.toOwnedSlice(allocator);
}

pub fn longestStopPrefixSuffix(text: []const u8, stops: []const []const u8) usize {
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

pub fn readHttpRequest(allocator: std.mem.Allocator, fd: i32, max_req_bytes: usize) !HttpRequest {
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

pub fn getOptString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

pub fn getOptBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}

pub fn getOptFloat(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

pub fn getOptU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        .float => |f| if (f >= 0 and f <= @as(f64, @floatFromInt(std.math.maxInt(u32)))) @intFromFloat(f) else null,
        else => null,
    };
}

pub fn getOptU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        else => null,
    };
}

pub fn cleanJsonContent(raw: []const u8) []const u8 {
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

pub const ApiMode = enum {
    openai_chat,
    openai_completions,
    ollama_chat,
    ollama_generate,

    pub fn isOllama(self: ApiMode) bool {
        return self == .ollama_chat or self == .ollama_generate;
    }
};

pub const EmittedTc = struct {
    id: []u8,
    name: []u8,
    args: []u8,
};

pub fn sendOpenAiSseDelta(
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
    try out.appendSlice(allocator, try std.fmt.bufPrint(&b, ",\"object\":\"{s}\",\"created\":{d},\"model\":", .{ obj_str, created }));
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

pub fn sendOpenAiSseToolCall(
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
    try out.appendSlice(allocator, try std.fmt.bufPrint(&b, ",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created}));
    try chat_mod.appendJsonString(&out, allocator, model_name);
    try out.appendSlice(allocator, try std.fmt.bufPrint(&b, ",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":", .{tc_idx}));
    try chat_mod.appendJsonString(&out, allocator, tc.id);
    try out.appendSlice(allocator, ",\"type\":\"function\",\"function\":{\"name\":");
    try chat_mod.appendJsonString(&out, allocator, tc.name);
    try out.appendSlice(allocator, ",\"arguments\":");
    try chat_mod.appendJsonString(&out, allocator, tc.args);
    try out.appendSlice(allocator, "}}]},\"finish_reason\":null}]}\n\n");
    try writeAll(fd, out.items);
}

pub fn sendOllamaStreamDelta(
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
    const prefix = if (is_generate)
        (if (is_thinking) "\",\"response\":\"\",\"thinking\":" else "\",\"response\":")
    else
        (if (is_thinking) "\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"thinking\":" else "\",\"message\":{\"role\":\"assistant\",\"content\":");
    try out.appendSlice(allocator, prefix);
    try chat_mod.appendJsonString(&out, allocator, text);
    try out.appendSlice(allocator, if (is_generate) ",\"done\":false}\n" else "},\"done\":false}\n");
    try writeAll(fd, out.items);
}

pub fn sendOllamaStreamToolCall(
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

test "ChunkedDecoder handles every byte split boundary, strict hex, and immediate size rejection" {
    const alloc = std.testing.allocator;
    try std.testing.expectError(error.RequestTooLarge, decodeChunked(alloc, "ffffffffffffffff\r\nabc", 1024));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(alloc, "+5\r\nhello\r\n0\r\n\r\n", 1024));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(alloc, "1_0\r\nabc\r\n0\r\n\r\n", 1024));
    try std.testing.expectError(error.IncompleteChunkedBody, decodeChunked(alloc, "4\r\ntest\r\n", 1024));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(alloc, "4\r\ntestXX0\r\n\r\n", 1024));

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

    try std.testing.expect(exceedsEffectiveContext(64630, 1, 65536));
    try std.testing.expect(exceedsEffectiveContext(127000, 1, 131072));
    try std.testing.expect(exceedsEffectiveContext(65532, 64, 65536));
    try std.testing.expect(!exceedsEffectiveContext(500, 1, 65536));
    try std.testing.expect(!exceedsEffectiveContext(64630, 64, 65536));

    try std.testing.expect(isShutdownInterrupted(false, 262, 16384, 15760, 131072, true));
    try std.testing.expect(!isShutdownInterrupted(true, 262, 16384, 15760, 131072, true));
    try std.testing.expect(!isShutdownInterrupted(false, 16384, 16384, 31000, 131072, true));
    try std.testing.expect(!isShutdownInterrupted(false, 262, 16384, 131072, 131072, true));
    try std.testing.expect(!isShutdownInterrupted(false, 262, 16384, 15760, 131072, false));
}
