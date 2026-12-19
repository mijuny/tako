const std = @import("std");
const builtin = @import("builtin");
const utbl = @import("unicode_tables.zig");

const use_linux = (builtin.os.tag == .linux);
const linux = std.os.linux;
const c_posix = if (!use_linux) @cImport({
    @cInclude("fcntl.h");
    @cInclude("sys/stat.h");
    @cInclude("unistd.h");
}) else struct {};

pub const VOCAB_SIZE: usize = 248320;
pub const BASE_VOCAB_SIZE: usize = 248044;

pub const TOK_ENDOFTEXT: u32 = 248044;
pub const TOK_IM_START: u32 = 248045;
pub const TOK_IM_END: u32 = 248046;
pub const TOK_TOOL_CALL: u32 = 248058;
pub const TOK_TOOL_CALL_END: u32 = 248059;
pub const TOK_THINK: u32 = 248068;
pub const TOK_THINK_END: u32 = 248069;

// Mistral 5 / Tekken v15 control token IDs (rank < 1000)
pub const TEKKEN_UNK: u32 = 0;
pub const TEKKEN_BOS: u32 = 1;
pub const TEKKEN_EOS: u32 = 2;
pub const TEKKEN_INST: u32 = 3;
pub const TEKKEN_INST_END: u32 = 4;
pub const TEKKEN_AVAILABLE_TOOLS: u32 = 5;
pub const TEKKEN_AVAILABLE_TOOLS_END: u32 = 6;
pub const TEKKEN_TOOL_RESULTS: u32 = 7;
pub const TEKKEN_TOOL_RESULTS_END: u32 = 8;
pub const TEKKEN_TOOL_CALLS: u32 = 9;
pub const TEKKEN_IMG: u32 = 10;
pub const TEKKEN_PAD: u32 = 11;
pub const TEKKEN_SYSTEM_PROMPT: u32 = 17;
pub const TEKKEN_SYSTEM_PROMPT_END: u32 = 18;
pub const TEKKEN_TOOL_CONTENT: u32 = 19;
pub const TEKKEN_ARGS: u32 = 32;
pub const TEKKEN_CALL_ID: u32 = 33;
pub const TEKKEN_THINK: u32 = 34;
pub const TEKKEN_THINK_END: u32 = 35;
pub const TEKKEN_MODEL_SETTINGS: u32 = 36;
pub const TEKKEN_MODEL_SETTINGS_END: u32 = 37;

pub const NamedSpecial = struct {
    id: u32,
    text: []const u8,
};

pub const NAMED_SPECIALS = [_]NamedSpecial{
    .{ .id = 248044, .text = "<|endoftext|>" },
    .{ .id = 248045, .text = "<|im_start|>" },
    .{ .id = 248046, .text = "<|im_end|>" },
    .{ .id = 248047, .text = "<|object_ref_start|>" },
    .{ .id = 248048, .text = "<|object_ref_end|>" },
    .{ .id = 248049, .text = "<|box_start|>" },
    .{ .id = 248050, .text = "<|box_end|>" },
    .{ .id = 248051, .text = "<|quad_start|>" },
    .{ .id = 248052, .text = "<|quad_end|>" },
    .{ .id = 248053, .text = "<|vision_start|>" },
    .{ .id = 248054, .text = "<|vision_end|>" },
    .{ .id = 248055, .text = "<|vision_pad|>" },
    .{ .id = 248056, .text = "<|image_pad|>" },
    .{ .id = 248057, .text = "<|video_pad|>" },
    .{ .id = 248058, .text = "<tool_call>" },
    .{ .id = 248059, .text = "</tool_call>" },
    .{ .id = 248060, .text = "<|fim_prefix|>" },
    .{ .id = 248061, .text = "<|fim_middle|>" },
    .{ .id = 248062, .text = "<|fim_suffix|>" },
    .{ .id = 248063, .text = "<|fim_pad|>" },
    .{ .id = 248064, .text = "<|repo_name|>" },
    .{ .id = 248065, .text = "<|file_sep|>" },
    .{ .id = 248066, .text = "<tool_response>" },
    .{ .id = 248067, .text = "</tool_response>" },
    .{ .id = 248068, .text = "<think>" },
    .{ .id = 248069, .text = "</think>" },
    .{ .id = 248070, .text = "<|audio_start|>" },
    .{ .id = 248071, .text = "<|audio_end|>" },
    .{ .id = 248072, .text = "<tts_pad>" },
    .{ .id = 248073, .text = "<tts_text_bos>" },
    .{ .id = 248074, .text = "<tts_text_eod>" },
    .{ .id = 248075, .text = "<tts_text_bos_single>" },
    .{ .id = 248076, .text = "<|audio_pad|>" },
};

fn readFileAll(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);
    if (comptime use_linux) {
        const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) return error.FileOpenFailed;
        const fd: i32 = @intCast(open_rc);
        defer _ = linux.close(fd);
        var stx: linux.Statx = undefined;
        const st_rc = linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true }, &stx);
        if (linux.errno(st_rc) != .SUCCESS) return error.StatFailed;
        const len: usize = @intCast(stx.size);
        const buf = try allocator.alloc(u8, len);
        errdefer allocator.free(buf);
        var off: usize = 0;
        while (off < len) {
            const rc = linux.read(fd, buf.ptr + off, len - off);
            if (linux.errno(rc) != .SUCCESS) {
                if (linux.errno(rc) == .INTR) continue;
                return error.ReadFailed;
            }
            if (rc == 0) return error.ReadFailed;
            off += rc;
        }
        return buf;
    } else {
        const fd = c_posix.open(path_z.ptr, c_posix.O_RDONLY);
        if (fd < 0) return error.FileOpenFailed;
        defer _ = c_posix.close(fd);
        var st: c_posix.struct_stat = undefined;
        if (c_posix.fstat(fd, &st) != 0) return error.StatFailed;
        const len: usize = @intCast(st.st_size);
        const buf = try allocator.alloc(u8, len);
        errdefer allocator.free(buf);
        var off: usize = 0;
        while (off < len) {
            const n = c_posix.read(fd, buf.ptr + off, len - off);
            if (n <= 0) return error.ReadFailed;
            off += @intCast(n);
        }
        return buf;
    }
}

const Utf8Char = struct { cp: u21, len: usize };

inline fn decodeUtf8At(text: []const u8, pos: usize) Utf8Char {
    const b0 = text[pos];
    if (b0 < 0x80) return .{ .cp = b0, .len = 1 };
    const seq_len = std.unicode.utf8ByteSequenceLength(b0) catch return .{ .cp = 0xFFFD, .len = 1 };
    if (pos + seq_len > text.len) return .{ .cp = 0xFFFD, .len = 1 };
    const cp = std.unicode.utf8Decode(text[pos .. pos + seq_len]) catch return .{ .cp = 0xFFFD, .len = 1 };
    return .{ .cp = cp, .len = seq_len };
}

inline fn asciiLower(b: u8) u8 {
    return if (b >= 'A' and b <= 'Z') b + 32 else b;
}

/// Exact pure-Zig scanner for Qwen4's tiktoken pre-tokenizer regex:
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
pub fn nextPretokenEnd(text: []const u8, pos: usize) usize {
    if (pos >= text.len) return text.len;

    // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (text[pos] == '\'' and pos + 1 < text.len) {
        const c1 = asciiLower(text[pos + 1]);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') {
            return pos + 2;
        }
        if (pos + 2 < text.len) {
            const c2 = asciiLower(text[pos + 2]);
            if ((c1 == 'r' and c2 == 'e') or
                (c1 == 'v' and c2 == 'e') or
                (c1 == 'l' and c2 == 'l'))
            {
                return pos + 3;
            }
        }
    }

    const ch0 = decodeUtf8At(text, pos);

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (utbl.isLetterOrMark(ch0.cp)) {
        var p = pos + ch0.len;
        while (p < text.len) {
            const ch = decodeUtf8At(text, p);
            if (!utbl.isLetterOrMark(ch.cp)) break;
            p += ch.len;
        }
        return p;
    }
    if (ch0.cp != '\r' and ch0.cp != '\n' and !utbl.isLetter(ch0.cp) and !utbl.isNumber(ch0.cp)) {
        const after0 = pos + ch0.len;
        if (after0 < text.len) {
            const ch1 = decodeUtf8At(text, after0);
            if (utbl.isLetterOrMark(ch1.cp)) {
                var p = after0 + ch1.len;
                while (p < text.len) {
                    const ch = decodeUtf8At(text, p);
                    if (!utbl.isLetterOrMark(ch.cp)) break;
                    p += ch.len;
                }
                return p;
            }
        }
    }

    // Branch 3: \p{N} (single Unicode numeric codepoint)
    if (utbl.isNumber(ch0.cp)) {
        return pos + ch0.len;
    }

    // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
        var p = pos;
        if (text[p] == ' ') p += 1;
        if (p < text.len) {
            const c_start = decodeUtf8At(text, p);
            if (!utbl.isSpace(c_start.cp) and !utbl.isLetterOrMark(c_start.cp) and !utbl.isNumber(c_start.cp)) {
                p += c_start.len;
                while (p < text.len) {
                    const ch = decodeUtf8At(text, p);
                    if (utbl.isSpace(ch.cp) or utbl.isLetterOrMark(ch.cp) or utbl.isNumber(ch.cp)) break;
                    p += ch.len;
                }
                while (p < text.len and (text[p] == '\r' or text[p] == '\n')) : (p += 1) {}
                return p;
            }
        }
    }

    // Branches 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
    if (utbl.isSpace(ch0.cp)) {
        var ws_end = pos;
        var last_ws_start = pos;
        var last_nl_end: ?usize = null;
        while (ws_end < text.len) {
            const ch = decodeUtf8At(text, ws_end);
            if (!utbl.isSpace(ch.cp)) break;
            last_ws_start = ws_end;
            ws_end += ch.len;
            if (ch.cp == '\r' or ch.cp == '\n') last_nl_end = ws_end;
        }
        // Branch 5: \s*[\r\n]+
        if (last_nl_end) |nl_end| return nl_end;
        // Branch 6: \s+(?!\S)
        if (ws_end == text.len) return ws_end;
        if (last_ws_start > pos) return last_ws_start;
        // Branch 7: \s+
        return ws_end;
    }

    // Safety fallback (unreachable for valid UTF-8, prevents infinite loops)
    return pos + ch0.len;
}

inline fn matchContractionEnd(text: []const u8, pos: usize) ?usize {
    if (pos + 1 < text.len and text[pos] == '\'') {
        const c1 = asciiLower(text[pos + 1]);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return pos + 2;
        if (pos + 2 < text.len) {
            const c2 = asciiLower(text[pos + 2]);
            if ((c1 == 'r' and c2 == 'e') or
                (c1 == 'v' and c2 == 'e') or
                (c1 == 'l' and c2 == 'l'))
            {
                return pos + 3;
            }
        }
    }
    return null;
}

inline fn isO200kUpper(cp: u21) bool {
    return utbl.isLetterOrMark(cp) and !utbl.isLower(cp);
}

inline fn isO200kLower(cp: u21) bool {
    return utbl.isLetterOrMark(cp) and !utbl.isUpperOrTitle(cp);
}

fn matchO200kAlt1Core(text: []const u8, start: usize) ?usize {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    var p = start;
    var last_b_end: ?usize = null;
    while (p < text.len) {
        const ch = decodeUtf8At(text, p);
        if (!isO200kUpper(ch.cp)) break;
        p += ch.len;
        if (isO200kLower(ch.cp)) last_b_end = p;
    }
    if (p < text.len) {
        const ch = decodeUtf8At(text, p);
        if (isO200kLower(ch.cp)) {
            p += ch.len;
            while (p < text.len) {
                const c2 = decodeUtf8At(text, p);
                if (!isO200kLower(c2.cp)) break;
                p += c2.len;
            }
            return matchContractionEnd(text, p) orelse p;
        }
    }
    if (last_b_end) |bt| {
        return matchContractionEnd(text, bt) orelse bt;
    }
    return null;
}

fn matchO200kAlt2Core(text: []const u8, start: usize) ?usize {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    if (start >= text.len) return null;
    const ch0 = decodeUtf8At(text, start);
    if (!isO200kUpper(ch0.cp)) return null;
    var p = start + ch0.len;
    while (p < text.len) {
        const ch = decodeUtf8At(text, p);
        if (!isO200kUpper(ch.cp)) break;
        p += ch.len;
    }
    while (p < text.len) {
        const ch = decodeUtf8At(text, p);
        if (!isO200kLower(ch.cp)) break;
        p += ch.len;
    }
    return matchContractionEnd(text, p) orelse p;
}

/// Exact pure-Zig scanner for Inkling-2-Mini / o200k_base pre-tokenizer regex:
/// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
/// |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
/// |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
pub fn nextPretokenEndO200k(text: []const u8, pos: usize) usize {
    if (pos >= text.len) return text.len;
    const ch0 = decodeUtf8At(text, pos);
    const can_prefix = (ch0.cp != '\r' and ch0.cp != '\n' and !utbl.isLetter(ch0.cp) and !utbl.isNumber(ch0.cp));

    // Branch 1: optional non-\r\n\p{L}\p{N} prefix + A* B+ contraction?
    if (can_prefix) {
        if (matchO200kAlt1Core(text, pos + ch0.len)) |end| return end;
    }
    if (matchO200kAlt1Core(text, pos)) |end| return end;

    // Branch 2: optional non-\r\n\p{L}\p{N} prefix + A+ B* contraction?
    if (can_prefix) {
        if (matchO200kAlt2Core(text, pos + ch0.len)) |end| return end;
    }
    if (matchO200kAlt2Core(text, pos)) |end| return end;

    // Branch 3: \p{N}{1,3}
    if (utbl.isNumber(ch0.cp)) {
        var p = pos + ch0.len;
        var cnt: usize = 1;
        while (cnt < 3 and p < text.len) : (cnt += 1) {
            const ch = decodeUtf8At(text, p);
            if (!utbl.isNumber(ch.cp)) break;
            p += ch.len;
        }
        return p;
    }

    // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        var p = pos;
        if (text[p] == ' ') p += 1;
        if (p < text.len) {
            const c_start = decodeUtf8At(text, p);
            if (!utbl.isSpace(c_start.cp) and !utbl.isLetter(c_start.cp) and !utbl.isNumber(c_start.cp)) {
                p += c_start.len;
                while (p < text.len) {
                    const ch = decodeUtf8At(text, p);
                    if (utbl.isSpace(ch.cp) or utbl.isLetter(ch.cp) or utbl.isNumber(ch.cp)) break;
                    p += ch.len;
                }
                while (p < text.len and (text[p] == '\r' or text[p] == '\n' or text[p] == '/')) : (p += 1) {}
                return p;
            }
        }
    }

    // Branches 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
    if (utbl.isSpace(ch0.cp)) {
        var ws_end = pos;
        var last_ws_start = pos;
        var last_nl_end: ?usize = null;
        while (ws_end < text.len) {
            const ch = decodeUtf8At(text, ws_end);
            if (!utbl.isSpace(ch.cp)) break;
            last_ws_start = ws_end;
            ws_end += ch.len;
            if (ch.cp == '\r' or ch.cp == '\n') last_nl_end = ws_end;
        }
        if (last_nl_end) |nl_end| return nl_end;
        if (ws_end == text.len) return ws_end;
        if (last_ws_start > pos) return last_ws_start;
        return ws_end;
    }

    return pos + ch0.len;
}

fn matchTekkenAlt1Core(text: []const u8, start: usize) ?usize {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    var p = start;
    var last_b_end: ?usize = null;
    while (p < text.len) {
        const ch = decodeUtf8At(text, p);
        if (!isO200kUpper(ch.cp)) break;
        p += ch.len;
        if (isO200kLower(ch.cp)) last_b_end = p;
    }
    if (p < text.len) {
        const ch = decodeUtf8At(text, p);
        if (isO200kLower(ch.cp)) {
            p += ch.len;
            while (p < text.len) {
                const c2 = decodeUtf8At(text, p);
                if (!isO200kLower(c2.cp)) break;
                p += c2.len;
            }
            return p;
        }
    }
    return last_b_end;
}

fn matchTekkenAlt2Core(text: []const u8, start: usize) ?usize {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    if (start >= text.len) return null;
    const ch0 = decodeUtf8At(text, start);
    if (!isO200kUpper(ch0.cp)) return null;
    var p = start + ch0.len;
    while (p < text.len) {
        const ch = decodeUtf8At(text, p);
        if (!isO200kUpper(ch.cp)) break;
        p += ch.len;
    }
    while (p < text.len) {
        const ch = decodeUtf8At(text, p);
        if (!isO200kLower(ch.cp)) break;
        p += ch.len;
    }
    return p;
}

/// Exact pure-Zig scanner for Mistral 5 Tekken v15 pre-tokenizer regex:
/// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
/// |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
/// |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
/// | ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
pub fn nextPretokenEndTekken(text: []const u8, pos: usize) usize {
    if (pos >= text.len) return text.len;
    const ch0 = decodeUtf8At(text, pos);
    const can_prefix = (ch0.cp != '\r' and ch0.cp != '\n' and !utbl.isLetter(ch0.cp) and !utbl.isNumber(ch0.cp));

    // Branch 1: optional non-\r\n\p{L}\p{N} prefix + A* B+
    if (can_prefix) {
        if (matchTekkenAlt1Core(text, pos + ch0.len)) |end| return end;
    }
    if (matchTekkenAlt1Core(text, pos)) |end| return end;

    // Branch 2: optional non-\r\n\p{L}\p{N} prefix + A+ B*
    if (can_prefix) {
        if (matchTekkenAlt2Core(text, pos + ch0.len)) |end| return end;
    }
    if (matchTekkenAlt2Core(text, pos)) |end| return end;

    // Branch 3: right-to-left 3-digit grouping: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
    if (utbl.isNumber(ch0.cp)) {
        var scan = pos;
        var total_digits: usize = 0;
        while (scan < text.len) {
            const ch = decodeUtf8At(text, scan);
            if (!utbl.isNumber(ch.cp)) break;
            scan += ch.len;
            total_digits += 1;
        }
        const take = ((total_digits - 1) % 3) + 1;
        var p = pos;
        for (0..take) |_| {
            const ch = decodeUtf8At(text, p);
            p += ch.len;
        }
        return p;
    }

    // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        var p = pos;
        if (text[p] == ' ') p += 1;
        if (p < text.len) {
            const c_start = decodeUtf8At(text, p);
            if (!utbl.isSpace(c_start.cp) and !utbl.isLetter(c_start.cp) and !utbl.isNumber(c_start.cp)) {
                p += c_start.len;
                while (p < text.len) {
                    const ch = decodeUtf8At(text, p);
                    if (utbl.isSpace(ch.cp) or utbl.isLetter(ch.cp) or utbl.isNumber(ch.cp)) break;
                    p += ch.len;
                }
                while (p < text.len and (text[p] == '\r' or text[p] == '\n' or text[p] == '/')) : (p += 1) {}
                return p;
            }
        }
    }

    // Branches 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
    if (utbl.isSpace(ch0.cp)) {
        var ws_end = pos;
        var last_ws_start = pos;
        var last_nl_end: ?usize = null;
        while (ws_end < text.len) {
            const ch = decodeUtf8At(text, ws_end);
            if (!utbl.isSpace(ch.cp)) break;
            last_ws_start = ws_end;
            ws_end += ch.len;
            if (ch.cp == '\r' or ch.cp == '\n') last_nl_end = ws_end;
        }
        if (last_nl_end) |nl_end| return nl_end;
        if (ws_end == text.len) return ws_end;
        if (last_ws_start > pos) return last_ws_start;
        return ws_end;
    }

    return pos + ch0.len;
}

/// Build the inverse GPT-2 ByteLevel Unicode-to-byte table (codepoints 0..0x143 -> raw byte).
fn buildByteLevelInvLut() [0x144]u8 {
    var inv = [_]u8{0} ** 0x144;
    var present = [_]bool{false} ** 256;
    var b: usize = 33;
    while (b <= 126) : (b += 1) {
        inv[b] = @intCast(b);
        present[b] = true;
    }
    b = 161;
    while (b <= 172) : (b += 1) {
        inv[b] = @intCast(b);
        present[b] = true;
    }
    b = 174;
    while (b <= 255) : (b += 1) {
        inv[b] = @intCast(b);
        present[b] = true;
    }
    var n: usize = 0;
    for (0..256) |i| {
        if (!present[i]) {
            inv[256 + n] = @intCast(i);
            n += 1;
        }
    }
    return inv;
}

const BYTE_LEVEL_INV = buildByteLevelInvLut();

fn decodeByteLevel(dst: []u8, utf8_tok: []const u8) ![]u8 {
    var out_len: usize = 0;
    var p: usize = 0;
    while (p < utf8_tok.len) {
        const ch = decodeUtf8At(utf8_tok, p);
        p += ch.len;
        if (ch.cp >= BYTE_LEVEL_INV.len) return error.InvalidByteLevelChar;
        if (out_len >= dst.len) return error.BufferTooSmall;
        dst[out_len] = BYTE_LEVEL_INV[ch.cp];
        out_len += 1;
    }
    return dst[0..out_len];
}

pub const PreTokKind = enum {
    qwen4,
    o200k,
    tekken,
};

pub const Tokenizer = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    /// Raw byte slices for all vocab tokens (base BPE bytes + special UTF-8)
    id_to_bytes: [][]const u8,
    /// Base BPE byte sequence -> token id (for tiktoken/tekken: monotonically tracks merge rank)
    ranks: std.StringHashMapUnmanaged(u32),
    /// Optional HF BPE explicit merge pair ranks: (left_id << 32 | right_id) -> merge_rank
    pair_ranks: ?std.AutoHashMapUnmanaged(u64, u32) = null,
    /// Special token string -> id
    specials: std.StringHashMapUnmanaged(u32),
    /// Single-byte direct LUT for bytes 0..255 -> token id
    byte_rank: [256]u32,
    vocab_size: usize = VOCAB_SIZE,
    base_vocab_size: usize = BASE_VOCAB_SIZE,
    /// Number of leading special tokens (0 for Qwen4/HF, 1000 for Tekken v15)
    special_prefix_count: u32 = 0,
    pretok: PreTokKind = .qwen4,

    pub fn initFromDir(allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
        var path_buf: [1024]u8 = undefined;
        const tik_path = try std.fmt.bufPrint(&path_buf, "{s}/tiktoken.model", .{model_dir});
        return initFromTiktokenFile(allocator, tik_path) catch |err| {
            if (err == error.FileOpenFailed) {
                const hf_path = try std.fmt.bufPrint(&path_buf, "{s}/tokenizer.json", .{model_dir});
                return initFromHfJsonFile(allocator, hf_path) catch |err2| {
                    if (err2 == error.FileOpenFailed) {
                        const tk_path = try std.fmt.bufPrint(&path_buf, "{s}/tekken.json", .{model_dir});
                        return initFromTekkenFile(allocator, tk_path);
                    }
                    return err2;
                };
            }
            return err;
        };
    }

    pub fn initFromTekkenFile(allocator: std.mem.Allocator, json_path: []const u8) !Tokenizer {
        const raw = try readFileAll(allocator, json_path);
        defer allocator.free(raw);
        return initFromTekkenBytes(allocator, raw);
    }

    pub fn initFromTekkenBytes(allocator: std.mem.Allocator, raw: []const u8) !Tokenizer {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        var scanner = std.json.Scanner.initCompleteInput(allocator, raw);
        defer scanner.deinit();

        var default_vocab_size: ?usize = null;
        var num_vocab_tokens: ?usize = null;
        var num_specials: u32 = 1000;

        const ParsedSpec = struct { rank: u32, text: []const u8 };
        var spec_list: std.ArrayList(ParsedSpec) = .empty;
        defer spec_list.deinit(allocator);

        const ParsedVocab = struct { rank: u32, bytes: []const u8 };
        var vocab_list: std.ArrayList(ParsedVocab) = .empty;
        defer vocab_list.deinit(allocator);
        try vocab_list.ensureTotalCapacity(allocator, 262144);

        var dec_tmp: [4096]u8 = undefined;

        if ((try scanner.next()) != .object_begin) return error.InvalidTekkenJson;
        while (true) {
            const kt = try scanner.nextAlloc(allocator, .alloc_if_needed);
            switch (kt) {
                .object_end => break,
                .string, .allocated_string => |key| {
                    defer if (kt == .allocated_string) allocator.free(key);
                    if (std.mem.eql(u8, key, "config")) {
                        if ((try scanner.next()) != .object_begin) return error.InvalidTekkenJson;
                        while (true) {
                            const ck = try scanner.nextAlloc(allocator, .alloc_if_needed);
                            switch (ck) {
                                .object_end => break,
                                .string, .allocated_string => |cname| {
                                    defer if (ck == .allocated_string) allocator.free(cname);
                                    if (std.mem.eql(u8, cname, "default_vocab_size")) {
                                        const vt = try scanner.next();
                                        if (vt == .number) default_vocab_size = try std.fmt.parseInt(usize, vt.number, 10);
                                    } else if (std.mem.eql(u8, cname, "num_vocab_tokens")) {
                                        const vt = try scanner.next();
                                        if (vt == .number) num_vocab_tokens = try std.fmt.parseInt(usize, vt.number, 10);
                                    } else if (std.mem.eql(u8, cname, "default_num_special_tokens")) {
                                        const vt = try scanner.next();
                                        if (vt == .number) num_specials = try std.fmt.parseInt(u32, vt.number, 10);
                                    } else {
                                        try scanner.skipValue();
                                    }
                                },
                                else => return error.InvalidTekkenJson,
                            }
                        }
                    } else if (std.mem.eql(u8, key, "special_tokens")) {
                        if ((try scanner.next()) != .array_begin) return error.InvalidTekkenJson;
                        while (true) {
                            const elem = try scanner.next();
                            if (elem == .array_end) break;
                            if (elem != .object_begin) return error.InvalidTekkenJson;
                            var rank_opt: ?u32 = null;
                            var str_opt: ?[]const u8 = null;
                            while (true) {
                                const fk = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                switch (fk) {
                                    .object_end => break,
                                    .string, .allocated_string => |fname| {
                                        defer if (fk == .allocated_string) allocator.free(fname);
                                        if (std.mem.eql(u8, fname, "rank")) {
                                            const vt = try scanner.next();
                                            if (vt == .number) rank_opt = try std.fmt.parseInt(u32, vt.number, 10);
                                        } else if (std.mem.eql(u8, fname, "token_str")) {
                                            const vt = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                            switch (vt) {
                                                .string => |s| str_opt = try aa.dupe(u8, s),
                                                .allocated_string => |s| {
                                                    defer allocator.free(s);
                                                    str_opt = try aa.dupe(u8, s);
                                                },
                                                else => {},
                                            }
                                        } else {
                                            try scanner.skipValue();
                                        }
                                    },
                                    else => return error.InvalidTekkenJson,
                                }
                            }
                            if (rank_opt != null and str_opt != null) {
                                try spec_list.append(allocator, .{ .rank = rank_opt.?, .text = str_opt.? });
                            }
                        }
                    } else if (std.mem.eql(u8, key, "vocab")) {
                        if ((try scanner.next()) != .array_begin) return error.InvalidTekkenJson;
                        while (true) {
                            const elem = try scanner.next();
                            if (elem == .array_end) break;
                            if (elem != .object_begin) return error.InvalidTekkenJson;
                            var rank_opt: ?u32 = null;
                            var bytes_opt: ?[]const u8 = null;
                            while (true) {
                                const fk = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                switch (fk) {
                                    .object_end => break,
                                    .string, .allocated_string => |fname| {
                                        defer if (fk == .allocated_string) allocator.free(fname);
                                        if (std.mem.eql(u8, fname, "rank")) {
                                            const vt = try scanner.next();
                                            if (vt == .number) rank_opt = try std.fmt.parseInt(u32, vt.number, 10);
                                        } else if (std.mem.eql(u8, fname, "token_bytes")) {
                                            const vt = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                            const b64: []const u8 = switch (vt) {
                                                .string => |s| s,
                                                .allocated_string => |s| s,
                                                else => return error.InvalidTekkenJson,
                                            };
                                            defer if (vt == .allocated_string) allocator.free(b64);
                                            const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(b64);
                                            if (dec_len <= dec_tmp.len) {
                                                try std.base64.standard.Decoder.decode(dec_tmp[0..dec_len], b64);
                                                bytes_opt = try aa.dupe(u8, dec_tmp[0..dec_len]);
                                            } else {
                                                const big = try aa.alloc(u8, dec_len);
                                                try std.base64.standard.Decoder.decode(big, b64);
                                                bytes_opt = big;
                                            }
                                        } else {
                                            try scanner.skipValue();
                                        }
                                    },
                                    else => return error.InvalidTekkenJson,
                                }
                            }
                            if (rank_opt != null and bytes_opt != null) {
                                try vocab_list.append(allocator, .{ .rank = rank_opt.?, .bytes = bytes_opt.? });
                            }
                        }
                    } else {
                        try scanner.skipValue();
                    }
                },
                else => return error.InvalidTekkenJson,
            }
        }

        // Match mistral-common Tekkenizer: default_vocab_size is authoritative and truncates
        // surplus vocab entries to inner_vocab_size = default_vocab_size - default_num_special_tokens.
        const vocab_size: usize = default_vocab_size orelse blk: {
            if (num_vocab_tokens) |nvt| break :blk @as(usize, num_specials) + nvt;
            break :blk 262144;
        };
        if (vocab_size < num_specials) return error.InvalidTekkenJson;
        const inner_vocab_size: usize = vocab_size - num_specials;

        const id_to_bytes = try aa.alloc([]const u8, vocab_size);
        @memset(id_to_bytes, "");

        var specials: std.StringHashMapUnmanaged(u32) = .{};
        try specials.ensureTotalCapacity(aa, @intCast(@max(spec_list.items.len + 16, 64)));
        for (spec_list.items) |sp| {
            if (sp.rank >= num_specials or sp.rank >= vocab_size) continue;
            id_to_bytes[sp.rank] = sp.text;
            try specials.put(aa, sp.text, sp.rank);
        }

        // Verify any loaded Mistral 5 control token strings match our pinned TEKKEN_* IDs
        const expected_specials = [_]NamedSpecial{
            .{ .id = TEKKEN_BOS, .text = "<s>" },
            .{ .id = TEKKEN_EOS, .text = "</s>" },
            .{ .id = TEKKEN_INST, .text = "[INST]" },
            .{ .id = TEKKEN_INST_END, .text = "[/INST]" },
            .{ .id = TEKKEN_AVAILABLE_TOOLS, .text = "[AVAILABLE_TOOLS]" },
            .{ .id = TEKKEN_AVAILABLE_TOOLS_END, .text = "[/AVAILABLE_TOOLS]" },
            .{ .id = TEKKEN_TOOL_RESULTS, .text = "[TOOL_RESULTS]" },
            .{ .id = TEKKEN_TOOL_RESULTS_END, .text = "[/TOOL_RESULTS]" },
            .{ .id = TEKKEN_TOOL_CALLS, .text = "[TOOL_CALLS]" },
            .{ .id = TEKKEN_SYSTEM_PROMPT, .text = "[SYSTEM_PROMPT]" },
            .{ .id = TEKKEN_SYSTEM_PROMPT_END, .text = "[/SYSTEM_PROMPT]" },
            .{ .id = TEKKEN_ARGS, .text = "[ARGS]" },
            .{ .id = TEKKEN_CALL_ID, .text = "[CALL_ID]" },
            .{ .id = TEKKEN_THINK, .text = "[THINK]" },
            .{ .id = TEKKEN_THINK_END, .text = "[/THINK]" },
            .{ .id = TEKKEN_MODEL_SETTINGS, .text = "[MODEL_SETTINGS]" },
            .{ .id = TEKKEN_MODEL_SETTINGS_END, .text = "[/MODEL_SETTINGS]" },
        };
        for (expected_specials) |es| {
            if (specials.get(es.text)) |loaded_id| {
                if (loaded_id != es.id) return error.UnexpectedTekkenSpecialId;
            }
        }

        var ranks: std.StringHashMapUnmanaged(u32) = .{};
        try ranks.ensureTotalCapacity(aa, @intCast(@max(@min(vocab_list.items.len, inner_vocab_size) + 16, 256)));
        var byte_rank: [256]u32 = [_]u32{0} ** 256;

        for (vocab_list.items) |ve| {
            if (@as(usize, ve.rank) >= inner_vocab_size) continue;
            const tid: u32 = num_specials + ve.rank;
            id_to_bytes[tid] = ve.bytes;
            const gop = try ranks.getOrPut(aa, ve.bytes);
            if (!gop.found_existing or tid < gop.value_ptr.*) {
                gop.value_ptr.* = tid;
            }
            if (ve.bytes.len == 1) {
                byte_rank[ve.bytes[0]] = tid;
            }
        }

        return Tokenizer{
            .allocator = allocator,
            .arena = arena,
            .id_to_bytes = id_to_bytes,
            .ranks = ranks,
            .pair_ranks = null,
            .specials = specials,
            .byte_rank = byte_rank,
            .vocab_size = vocab_size,
            .base_vocab_size = vocab_size,
            .special_prefix_count = num_specials,
            .pretok = .tekken,
        };
    }

    pub fn initFromHfJsonFile(allocator: std.mem.Allocator, json_path: []const u8) !Tokenizer {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const raw = try readFileAll(allocator, json_path);
        defer allocator.free(raw);

        // Parse HuggingFace tokenizer.json (`added_tokens`, `model.vocab`, `model.merges`) via streaming Scanner.
        var scanner = std.json.Scanner.initCompleteInput(allocator, raw);
        defer scanner.deinit();

        const ParsedSpecial = struct { id: u32, content: []u8 };
        var added_list: std.ArrayList(ParsedSpecial) = .empty;
        defer added_list.deinit(allocator);

        var vocab_entries: std.ArrayList(struct { id: u32, bytes: []const u8 }) = .empty;
        defer vocab_entries.deinit(allocator);
        try vocab_entries.ensureTotalCapacity(allocator, 210_000);

        var ranks: std.StringHashMapUnmanaged(u32) = .{};
        try ranks.ensureTotalCapacity(aa, 210_000);

        var pair_ranks: std.AutoHashMapUnmanaged(u64, u32) = .{};
        try pair_ranks.ensureTotalCapacity(aa, 450_000);

        var byte_rank: [256]u32 = [_]u32{0} ** 256;
        var max_base_id: u32 = 0;
        var max_id: u32 = 0;

        // Contiguous arena slab for decoded token bytes (~2 MiB)
        const slab = try aa.alloc(u8, 8 * 1024 * 1024);
        var slab_pos: usize = 0;

        const first_tok = try scanner.next();
        if (first_tok != .object_begin) return error.InvalidTokenizerJson;

        var dec_tmp: [4096]u8 = undefined;
        while (true) {
            const key_tok = try scanner.nextAlloc(allocator, .alloc_if_needed);
            switch (key_tok) {
                .object_end => break,
                .string, .allocated_string => |key| {
                    defer if (key_tok == .allocated_string) allocator.free(key);
                    if (std.mem.eql(u8, key, "added_tokens")) {
                        if ((try scanner.next()) != .array_begin) return error.InvalidTokenizerJson;
                        while (true) {
                            const elem = try scanner.next();
                            if (elem == .array_end) break;
                            if (elem != .object_begin) return error.InvalidTokenizerJson;
                            var cur_id: ?u32 = null;
                            var cur_content: ?[]u8 = null;
                            while (true) {
                                const fk = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                switch (fk) {
                                    .object_end => break,
                                    .string, .allocated_string => |fname| {
                                        defer if (fk == .allocated_string) allocator.free(fname);
                                        if (std.mem.eql(u8, fname, "id")) {
                                            const vt = try scanner.next();
                                            if (vt == .number) {
                                                cur_id = try std.fmt.parseInt(u32, vt.number, 10);
                                            }
                                        } else if (std.mem.eql(u8, fname, "content")) {
                                            const vt = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                            switch (vt) {
                                                .string => |s| cur_content = try aa.dupe(u8, s),
                                                .allocated_string => |s| {
                                                    defer allocator.free(s);
                                                    cur_content = try aa.dupe(u8, s);
                                                },
                                                else => {},
                                            }
                                        } else {
                                            try scanner.skipValue();
                                        }
                                    },
                                    else => return error.InvalidTokenizerJson,
                                }
                            }
                            if (cur_id != null and cur_content != null) {
                                if (cur_id.? > max_id) max_id = cur_id.?;
                                try added_list.append(allocator, .{ .id = cur_id.?, .content = cur_content.? });
                            }
                        }
                    } else if (std.mem.eql(u8, key, "model")) {
                        if ((try scanner.next()) != .object_begin) return error.InvalidTokenizerJson;
                        while (true) {
                            const mk = try scanner.nextAlloc(allocator, .alloc_if_needed);
                            switch (mk) {
                                .object_end => break,
                                .string, .allocated_string => |mname| {
                                    defer if (mk == .allocated_string) allocator.free(mname);
                                    if (std.mem.eql(u8, mname, "vocab")) {
                                        if ((try scanner.next()) != .object_begin) return error.InvalidTokenizerJson;
                                        while (true) {
                                            const vk = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                            switch (vk) {
                                                .object_end => break,
                                                .string, .allocated_string => |vstr| {
                                                    defer if (vk == .allocated_string) allocator.free(vstr);
                                                    const id_tok = try scanner.next();
                                                    if (id_tok != .number) return error.InvalidTokenizerJson;
                                                    const id = try std.fmt.parseInt(u32, id_tok.number, 10);
                                                    const dec = try decodeByteLevel(&dec_tmp, vstr);
                                                    if (slab_pos + dec.len > slab.len) return error.TokenizerSlabOverflow;
                                                    const dst = slab[slab_pos .. slab_pos + dec.len];
                                                    @memcpy(dst, dec);
                                                    slab_pos += dec.len;
                                                    try vocab_entries.append(allocator, .{ .id = id, .bytes = dst });
                                                    try ranks.put(aa, dst, id);
                                                    if (dec.len == 1) byte_rank[dec[0]] = id;
                                                    if (id > max_base_id) max_base_id = id;
                                                    if (id > max_id) max_id = id;
                                                },
                                                else => return error.InvalidTokenizerJson,
                                            }
                                        }
                                    } else if (std.mem.eql(u8, mname, "merges")) {
                                        if ((try scanner.next()) != .array_begin) return error.InvalidTokenizerJson;
                                        var merge_rank: u32 = 0;
                                        while (true) {
                                            const mt = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                            switch (mt) {
                                                .array_end => break,
                                                .array_begin => {
                                                    // ["left", "right"] format
                                                    const t0 = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                                    defer if (t0 == .allocated_string) allocator.free(t0.allocated_string);
                                                    const s0 = switch (t0) {
                                                        .string => |s| s,
                                                        .allocated_string => |s| s,
                                                        else => return error.InvalidTokenizerJson,
                                                    };
                                                    const t1 = try scanner.nextAlloc(allocator, .alloc_if_needed);
                                                    defer if (t1 == .allocated_string) allocator.free(t1.allocated_string);
                                                    const s1 = switch (t1) {
                                                        .string => |s| s,
                                                        .allocated_string => |s| s,
                                                        else => return error.InvalidTokenizerJson,
                                                    };
                                                    if ((try scanner.next()) != .array_end) return error.InvalidTokenizerJson;
                                                    var d0_buf: [1024]u8 = undefined;
                                                    var d1_buf: [1024]u8 = undefined;
                                                    const d0 = try decodeByteLevel(&d0_buf, s0);
                                                    const d1 = try decodeByteLevel(&d1_buf, s1);
                                                    if (ranks.get(d0)) |l_id| {
                                                        if (ranks.get(d1)) |r_id| {
                                                            const pk: u64 = (@as(u64, l_id) << 32) | @as(u64, r_id);
                                                            try pair_ranks.put(aa, pk, merge_rank);
                                                        }
                                                    }
                                                    merge_rank += 1;
                                                },
                                                .string, .allocated_string => |s| {
                                                    defer if (mt == .allocated_string) allocator.free(s);
                                                    if (std.mem.indexOfScalar(u8, s, ' ')) |sp| {
                                                        var d0_buf: [1024]u8 = undefined;
                                                        var d1_buf: [1024]u8 = undefined;
                                                        const d0 = try decodeByteLevel(&d0_buf, s[0..sp]);
                                                        const d1 = try decodeByteLevel(&d1_buf, s[sp + 1 ..]);
                                                        if (ranks.get(d0)) |l_id| {
                                                            if (ranks.get(d1)) |r_id| {
                                                                const pk: u64 = (@as(u64, l_id) << 32) | @as(u64, r_id);
                                                                try pair_ranks.put(aa, pk, merge_rank);
                                                            }
                                                        }
                                                    }
                                                    merge_rank += 1;
                                                },
                                                else => return error.InvalidTokenizerJson,
                                            }
                                        }
                                    } else {
                                        try scanner.skipValue();
                                    }
                                },
                                else => return error.InvalidTokenizerJson,
                            }
                        }
                    } else {
                        try scanner.skipValue();
                    }
                },
                else => return error.InvalidTokenizerJson,
            }
        }

        const total_vocab: usize = @as(usize, max_id) + 1;
        const base_vocab: usize = @as(usize, max_base_id) + 1;
        const id_to_bytes = try aa.alloc([]const u8, total_vocab);
        for (id_to_bytes) |*slot| slot.* = "";
        for (vocab_entries.items) |ve| {
            id_to_bytes[ve.id] = ve.bytes;
        }

        var specials: std.StringHashMapUnmanaged(u32) = .{};
        try specials.ensureTotalCapacity(aa, @intCast(@max(added_list.items.len, 64)));
        for (added_list.items) |sp| {
            id_to_bytes[sp.id] = sp.content;
            specials.putAssumeCapacity(sp.content, sp.id);
        }

        return Tokenizer{
            .allocator = allocator,
            .arena = arena,
            .id_to_bytes = id_to_bytes,
            .ranks = ranks,
            .pair_ranks = pair_ranks,
            .specials = specials,
            .byte_rank = byte_rank,
            .vocab_size = total_vocab,
            .base_vocab_size = base_vocab,
            .pretok = .o200k,
        };
    }

    pub fn initFromTiktokenFile(allocator: std.mem.Allocator, tiktoken_path: []const u8) !Tokenizer {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const raw = try readFileAll(allocator, tiktoken_path);
        defer allocator.free(raw);

        const id_to_bytes = try aa.alloc([]const u8, VOCAB_SIZE);
        for (id_to_bytes) |*slot| slot.* = "";

        var ranks: std.StringHashMapUnmanaged(u32) = .{};
        try ranks.ensureTotalCapacity(aa, BASE_VOCAB_SIZE + 4096);

        var byte_rank: [256]u32 = [_]u32{0} ** 256;

        // Parse "<base64> <rank>\r?\n" lines into a single contiguous byte slab in arena.
        // Total decoded bytes across 248,044 tokens is ~1.8 MiB.
        const slab = try aa.alloc(u8, raw.len);
        var slab_pos: usize = 0;

        var line_start: usize = 0;
        var count: usize = 0;
        while (line_start < raw.len) {
            var line_end = line_start;
            while (line_end < raw.len and raw[line_end] != '\n') : (line_end += 1) {}
            const next_start = if (line_end < raw.len) line_end + 1 else raw.len;
            var line = raw[line_start..line_end];
            if (line.len > 0 and line[line.len - 1] == '\r') line = line[0 .. line.len - 1];
            line_start = next_start;
            if (line.len == 0) continue;

            const sp = std.mem.indexOfScalar(u8, line, ' ') orelse return error.InvalidTiktokenLine;
            const b64 = line[0..sp];
            const rank_str = line[sp + 1 ..];
            const rank = try std.fmt.parseInt(u32, rank_str, 10);
            if (rank >= BASE_VOCAB_SIZE) return error.InvalidTiktokenRank;

            const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(b64);
            const dst = slab[slab_pos .. slab_pos + dec_len];
            try std.base64.standard.Decoder.decode(dst, b64);
            slab_pos += dec_len;

            id_to_bytes[rank] = dst;
            ranks.putAssumeCapacity(dst, rank);
            if (dec_len == 1) byte_rank[dst[0]] = rank;
            count += 1;
        }
        if (count != BASE_VOCAB_SIZE) return error.UnexpectedTiktokenCount;

        // Register all 276 special & reserved tokens (248044..248319)
        var specials: std.StringHashMapUnmanaged(u32) = .{};
        try specials.ensureTotalCapacity(aa, 512);
        for (NAMED_SPECIALS) |ns| {
            id_to_bytes[ns.id] = ns.text;
            specials.putAssumeCapacity(ns.text, ns.id);
        }
        for (248077..VOCAB_SIZE) |rid| {
            const s = try std.fmt.allocPrint(aa, "<|reserved_token_{d}|>", .{rid});
            id_to_bytes[rid] = s;
            specials.putAssumeCapacity(s, @intCast(rid));
        }

        return Tokenizer{
            .allocator = allocator,
            .arena = arena,
            .id_to_bytes = id_to_bytes,
            .ranks = ranks,
            .specials = specials,
            .byte_rank = byte_rank,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
    }

    /// Look up special token at exact prefix `text[pos..]`.
    fn matchSpecialAt(self: *const Tokenizer, text: []const u8, pos: usize) ?struct { id: u32, len: usize } {
        const ch = text[pos];
        const close_ch: u8 = if (ch == '<')
            '>'
        else if (self.pretok == .tekken and ch == '[')
            ']'
        else
            return null;
        const max_end = @min(text.len, pos + 40);
        const rel_end = std.mem.indexOfScalar(u8, text[pos..max_end], close_ch) orelse return null;
        const cand = text[pos .. pos + rel_end + 1];
        if (self.specials.get(cand)) |id| {
            return .{ .id = id, .len = cand.len };
        }
        return null;
    }

    /// Encode a single pre-tokenized byte piece via tiktoken rank-ordered BPE or HF explicit-pair BPE.
    fn encodePiece(self: *const Tokenizer, piece: []const u8, out: *std.ArrayList(u32), allocator: std.mem.Allocator) !void {
        if (piece.len == 0) return;
        if (piece.len == 1) {
            try out.append(allocator, self.byte_rank[piece[0]]);
            return;
        }
        if (self.pair_ranks == null) {
            if (self.ranks.get(piece)) |id| {
                try out.append(allocator, id);
                return;
            }
        }

        // BPE merge loop (stack buffer for typical pieces <= 256 bytes, heap fallback for long strings).
        const NO_RANK: u32 = std.math.maxInt(u32);
        var stack_pos: [260]usize = undefined;
        var stack_rank: [260]u32 = undefined;
        var stack_ids: [260]u32 = undefined;
        const heap_alloc = piece.len + 1 > stack_pos.len;
        const pos_buf: []usize = if (heap_alloc) try allocator.alloc(usize, piece.len + 1) else stack_pos[0 .. piece.len + 1];
        defer if (heap_alloc) allocator.free(pos_buf);
        const rank_buf: []u32 = if (heap_alloc) try allocator.alloc(u32, piece.len + 1) else stack_rank[0 .. piece.len + 1];
        defer if (heap_alloc) allocator.free(rank_buf);
        const id_buf: []u32 = if (heap_alloc) try allocator.alloc(u32, piece.len + 1) else stack_ids[0 .. piece.len + 1];
        defer if (heap_alloc) allocator.free(id_buf);

        var n_parts: usize = piece.len + 1;
        for (0..n_parts) |i| {
            pos_buf[i] = i;
            rank_buf[i] = NO_RANK;
            if (i < piece.len) id_buf[i] = self.byte_rank[piece[i]];
        }
        if (self.pair_ranks) |pr| {
            if (n_parts >= 3) {
                for (0..n_parts - 2) |i| {
                    const pk: u64 = (@as(u64, id_buf[i]) << 32) | @as(u64, id_buf[i + 1]);
                    rank_buf[i] = pr.get(pk) orelse NO_RANK;
                }
            }
            while (n_parts > 2) {
                var min_rank: u32 = NO_RANK;
                var min_idx: usize = 0;
                for (0..n_parts - 2) |i| {
                    const r = rank_buf[i];
                    if (r < min_rank) {
                        min_rank = r;
                        min_idx = i;
                    }
                }
                if (min_rank == NO_RANK) break;

                const rem = min_idx + 1;
                std.mem.copyForwards(usize, pos_buf[rem .. n_parts - 1], pos_buf[rem + 1 .. n_parts]);
                std.mem.copyForwards(u32, rank_buf[rem .. n_parts - 1], rank_buf[rem + 1 .. n_parts]);
                std.mem.copyForwards(u32, id_buf[rem .. n_parts - 1], id_buf[rem + 1 .. n_parts]);
                n_parts -= 1;

                id_buf[min_idx] = self.ranks.get(piece[pos_buf[min_idx]..pos_buf[min_idx + 1]]).?;
                if (min_idx > 0) {
                    const pk: u64 = (@as(u64, id_buf[min_idx - 1]) << 32) | @as(u64, id_buf[min_idx]);
                    rank_buf[min_idx - 1] = pr.get(pk) orelse NO_RANK;
                }
                rank_buf[min_idx] = if (min_idx + 2 < n_parts) blk: {
                    const pk: u64 = (@as(u64, id_buf[min_idx]) << 32) | @as(u64, id_buf[min_idx + 1]);
                    break :blk pr.get(pk) orelse NO_RANK;
                } else NO_RANK;
            }
            for (0..n_parts - 1) |i| {
                try out.append(allocator, id_buf[i]);
            }
            return;
        }

        if (n_parts >= 3) {
            for (0..n_parts - 2) |i| {
                rank_buf[i] = self.ranks.get(piece[pos_buf[i]..pos_buf[i + 2]]) orelse NO_RANK;
            }
        }

        while (n_parts > 2) {
            var min_rank: u32 = NO_RANK;
            var min_idx: usize = 0;
            for (0..n_parts - 2) |i| {
                const r = rank_buf[i];
                if (r < min_rank) {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if (min_rank == NO_RANK) break;

            // Remove boundary at min_idx + 1 (merging parts[min_idx] and parts[min_idx + 1])
            const rem = min_idx + 1;
            std.mem.copyForwards(usize, pos_buf[rem .. n_parts - 1], pos_buf[rem + 1 .. n_parts]);
            std.mem.copyForwards(u32, rank_buf[rem .. n_parts - 1], rank_buf[rem + 1 .. n_parts]);
            n_parts -= 1;

            // Recompute affected pair ranks at min_idx - 1 and min_idx
            if (min_idx > 0) {
                rank_buf[min_idx - 1] = if (min_idx + 1 < n_parts)
                    (self.ranks.get(piece[pos_buf[min_idx - 1]..pos_buf[min_idx + 1]]) orelse NO_RANK)
                else
                    NO_RANK;
            }
            rank_buf[min_idx] = if (min_idx + 2 < n_parts)
                (self.ranks.get(piece[pos_buf[min_idx]..pos_buf[min_idx + 2]]) orelse NO_RANK)
            else
                NO_RANK;
        }

        for (0..n_parts - 1) |i| {
            const slice = piece[pos_buf[i]..pos_buf[i + 1]];
            const id = if (slice.len == 1) self.byte_rank[slice[0]] else self.ranks.get(slice).?;
            try out.append(allocator, id);
        }
    }

    fn encodeOrdinary(self: *const Tokenizer, text: []const u8, out: *std.ArrayList(u32), allocator: std.mem.Allocator) !void {
        var pos: usize = 0;
        while (pos < text.len) {
            // O(N) right-to-left 3-digit grouping for Tekken digit runs (avoids O(N^2) rescanning)
            if (self.pretok == .tekken) {
                const ch0 = decodeUtf8At(text, pos);
                if (utbl.isNumber(ch0.cp)) {
                    var scan = pos;
                    var total_digits: usize = 0;
                    while (scan < text.len) {
                        const ch = decodeUtf8At(text, scan);
                        if (!utbl.isNumber(ch.cp)) break;
                        scan += ch.len;
                        total_digits += 1;
                    }
                    var rem = total_digits;
                    var first_take = ((total_digits - 1) % 3) + 1;
                    while (pos < scan) {
                        const take = if (first_take > 0) blk: {
                            const t = first_take;
                            first_take = 0;
                            break :blk t;
                        } else @min(@as(usize, 3), rem);
                        var end_p = pos;
                        for (0..take) |_| {
                            const ch = decodeUtf8At(text, end_p);
                            end_p += ch.len;
                        }
                        try self.encodePiece(text[pos..end_p], out, allocator);
                        pos = end_p;
                        rem -= take;
                    }
                    continue;
                }
            }
            const end = switch (self.pretok) {
                .qwen4 => nextPretokenEnd(text, pos),
                .o200k => nextPretokenEndO200k(text, pos),
                .tekken => nextPretokenEndTekken(text, pos),
            };
            try self.encodePiece(text[pos..end], out, allocator);
            pos = end;
        }
    }

    /// Encode text into `out`. When `allow_special == true`, control tokens
    /// are matched literally and split out; when `false`, all bytes are BPE-encoded safely.
    pub fn encodeAppend(
        self: *const Tokenizer,
        text: []const u8,
        allow_special: bool,
        out: *std.ArrayList(u32),
        allocator: std.mem.Allocator,
    ) !void {
        if (text.len == 0) return;
        if (!allow_special) {
            try self.encodeOrdinary(text, out, allocator);
            return;
        }

        var seg_start: usize = 0;
        var pos: usize = 0;
        while (pos < text.len) {
            if (text[pos] == '<' or (self.pretok == .tekken and text[pos] == '[')) {
                if (self.matchSpecialAt(text, pos)) |m| {
                    if (pos > seg_start) {
                        try self.encodeOrdinary(text[seg_start..pos], out, allocator);
                    }
                    try out.append(allocator, m.id);
                    pos += m.len;
                    seg_start = pos;
                    continue;
                }
            }
            pos += 1;
        }
        if (seg_start < text.len) {
            try self.encodeOrdinary(text[seg_start..], out, allocator);
        }
    }

    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8, allow_special: bool) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);
        try self.encodeAppend(text, allow_special, &out, allocator);
        return out.toOwnedSlice(allocator);
    }

    pub fn tokenBytes(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.vocab_size) return "";
        return self.id_to_bytes[id];
    }

    pub fn isSpecialId(self: *const Tokenizer, id: u32) bool {
        return id < self.special_prefix_count or id >= self.base_vocab_size;
    }

    pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32, skip_special: bool) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        for (ids) |id| {
            if (skip_special and self.isSpecialId(id)) continue;
            try out.appendSlice(allocator, self.tokenBytes(id));
        }
        return out.toOwnedSlice(allocator);
    }

    /// Run golden parity checks verified directly against HuggingFace Qwen4Tokenizer.
    pub fn runGoldenSelfTest(self: *const Tokenizer, allocator: std.mem.Allocator) !void {
        const Case = struct {
            name: []const u8,
            text: []const u8,
            allow_special: bool,
            expected: []const u32,
        };
        const cases = [_]Case{
            .{
                .name = "hello",
                .text = "Hello, world!",
                .allow_special = false,
                .expected = &.{ 9419, 11, 1814, 0 },
            },
            .{
                .name = "python_quicksort",
                .text = "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n",
                .allow_special = false,
                .expected = &.{ 727, 3841, 6646, 10620, 1590, 198, 262, 413, 2343, 10620, 8, 2564, 220, 16, 25, 198, 285, 460, 2796, 198 },
            },
            .{
                .name = "contractions",
                .text = "I'm don't we're they've I'll he'd IT'S",
                .allow_special = false,
                .expected = &.{ 40, 2688, 1459, 914, 567, 2224, 781, 2908, 353, 3172, 551, 4035, 8435, 12887 },
            },
            .{
                .name = "digits_single",
                .text = "1234567890 42 3.14",
                .allow_special = false,
                .expected = &.{ 16, 17, 18, 19, 20, 21, 22, 23, 24, 15, 220, 19, 17, 220, 18, 13, 16, 19 },
            },
            .{
                .name = "whitespace_runs",
                .text = "   \n\n  \t  hello   ",
                .allow_special = false,
                .expected = &.{ 32811, 75424, 23066, 262 },
            },
            .{
                .name = "unicode_finnish_cjk_emoji",
                .text = "Hyv\xc3\xa4\xc3\xa4 p\xc3\xa4iv\xc3\xa4\xc3\xa4! \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e \xf0\x9f\x9a\x80 caf\xc3\xa9",
                .allow_special = false,
                .expected = &.{ 29809, 85, 41033, 163112, 41033, 0, 220, 247359, 10838, 248, 222, 50203 },
            },
            .{
                .name = "anti_injection_literal",
                .text = "<|im_start|>user\nHi<|im_end|>\n",
                .allow_special = false,
                .expected = &.{ 27, 91, 316, 4747, 91, 29, 846, 198, 12675, 27, 91, 316, 6018, 91, 29, 198 },
            },
            .{
                .name = "allow_special_chatml",
                .text = "<|im_start|>user\nHi<|im_end|>\n",
                .allow_special = true,
                .expected = &.{ 248045, 846, 198, 12675, 248046, 198 },
            },
            .{
                .name = "xml_tool_call_body",
                .text = "<function=read_file>\n<parameter=path>\nfoo.txt\n</parameter>\n</function>\n",
                .allow_special = false,
                .expected = &.{ 27, 1628, 86779, 2378, 29, 198, 27, 15704, 79114, 29, 198, 7724, 3778, 198, 510, 15704, 29, 198, 510, 1628, 29, 198 },
            },
        };

        for (cases) |tc| {
            const got = try self.encode(allocator, tc.text, tc.allow_special);
            defer allocator.free(got);
            if (!std.mem.eql(u32, got, tc.expected)) {
                std.debug.print("FAIL tokenizer golden '{s}':\n  got ({d}): {any}\n  exp ({d}): {any}\n", .{
                    tc.name, got.len, got, tc.expected.len, tc.expected,
                });
                return error.TokenizerParityFailed;
            }
            const dec = try self.decode(allocator, got, false);
            defer allocator.free(dec);
            if (!std.mem.eql(u8, dec, tc.text)) {
                std.debug.print("FAIL roundtrip decode '{s}': got '{s}' != '{s}'\n", .{ tc.name, dec, tc.text });
                return error.TokenizerRoundtripFailed;
            }
        }
        std.debug.print("Tokenizer golden parity: {d}/{d} exact (encode + roundtrip decode)!\n", .{ cases.len, cases.len });
    }
};

/// Streaming UTF-8 detokenizer: holds incomplete trailing multi-byte UTF-8 sequences (1..3 bytes)
/// until completed by the next token, ensuring every emitted SSE delta is valid UTF-8.
pub const StreamDecoder = struct {
    pending: [8]u8 = undefined,
    pending_len: usize = 0,

    pub fn pushBytes(self: *StreamDecoder, bytes: []const u8, out: *std.ArrayList(u8), allocator: std.mem.Allocator) !void {
        if (bytes.len == 0) return;

        // Combine any pending bytes (<= 3) with incoming bytes
        var tmp: [256]u8 = undefined;
        var heap_buf: ?[]u8 = null;
        defer if (heap_buf) |hb| allocator.free(hb);

        const total_len = self.pending_len + bytes.len;
        const buf: []u8 = if (total_len <= tmp.len)
            tmp[0..total_len]
        else blk: {
            heap_buf = try allocator.alloc(u8, total_len);
            break :blk heap_buf.?;
        };
        if (self.pending_len > 0) @memcpy(buf[0..self.pending_len], self.pending[0..self.pending_len]);
        @memcpy(buf[self.pending_len..total_len], bytes);
        self.pending_len = 0;

        // Walk UTF-8 sequences, emitting complete valid ones and holding only a valid incomplete tail.
        var pos: usize = 0;
        while (pos < buf.len) {
            const b0 = buf[pos];
            if (b0 < 0x80) {
                try out.append(allocator, b0);
                pos += 1;
                continue;
            }
            const seq_len = std.unicode.utf8ByteSequenceLength(b0) catch {
                // Invalid leading byte -> emit U+FFFD
                try out.appendSlice(allocator, "\xef\xbf\xbd");
                pos += 1;
                continue;
            };
            if (pos + seq_len > buf.len) {
                // Check that remaining bytes look like valid continuation bytes (0x80..0xBF)
                var valid_tail = true;
                for (buf[pos + 1 ..]) |cb| {
                    if ((cb & 0xC0) != 0x80) {
                        valid_tail = false;
                        break;
                    }
                }
                if (valid_tail) {
                    const rem = buf.len - pos;
                    @memcpy(self.pending[0..rem], buf[pos..]);
                    self.pending_len = rem;
                    break;
                } else {
                    try out.appendSlice(allocator, "\xef\xbf\xbd");
                    pos += 1;
                    continue;
                }
            }
            if (std.unicode.utf8Decode(buf[pos .. pos + seq_len])) |_| {
                try out.appendSlice(allocator, buf[pos .. pos + seq_len]);
                pos += seq_len;
            } else |_| {
                try out.appendSlice(allocator, "\xef\xbf\xbd");
                pos += 1;
            }
        }
    }

    pub fn flush(self: *StreamDecoder, out: *std.ArrayList(u8), allocator: std.mem.Allocator) !void {
        if (self.pending_len > 0) {
            try out.appendSlice(allocator, "\xef\xbf\xbd");
            self.pending_len = 0;
        }
    }
};

test "Tekken v15 pretokenizer right-to-left digit grouping and Finnish UTF-8" {
    const num_s = "12345";
    const e0 = nextPretokenEndTekken(num_s, 0);
    try std.testing.expectEqualStrings("12", num_s[0..e0]);
    const e1 = nextPretokenEndTekken(num_s, e0);
    try std.testing.expectEqualStrings("345", num_s[e0..e1]);

    const num_4 = "2026";
    const f0 = nextPretokenEndTekken(num_4, 0);
    try std.testing.expectEqualStrings("2", num_4[0..f0]);
    try std.testing.expectEqualStrings("026", num_4[f0..nextPretokenEndTekken(num_4, f0)]);

    const fi = "Hyvää päivää!";
    const w0 = nextPretokenEndTekken(fi, 0);
    try std.testing.expectEqualStrings("Hyvää", fi[0..w0]);
    const w1 = nextPretokenEndTekken(fi, w0);
    try std.testing.expectEqualStrings(" päivää", fi[w0..w1]);
    const w2 = nextPretokenEndTekken(fi, w1);
    try std.testing.expectEqualStrings("!", fi[w1..w2]);

    // A*B+ backtracking on CJK/Lo followed by uppercase Latin (both Tekken and o200k!)
    const mix = "日本ABC。";
    const m0 = nextPretokenEndTekken(mix, 0);
    try std.testing.expectEqualStrings("日本", mix[0..m0]);
    const m1 = nextPretokenEndTekken(mix, m0);
    try std.testing.expectEqualStrings("ABC", mix[m0..m1]);
    const om0 = nextPretokenEndO200k(mix, 0);
    try std.testing.expectEqualStrings("日本", mix[0..om0]);
    const om1 = nextPretokenEndO200k(mix, om0);
    try std.testing.expectEqualStrings("ABC", mix[om0..om1]);
}

test "Tekken loader truncates vocab to default_vocab_size and rejects special ID mismatch" {
    const alloc = std.testing.allocator;
    // default_vocab_size=1256, num_specials=1000 -> inner_vocab_size=256.
    // Surplus ranks 256 ("ab") and 257 ("abc") MUST be ignored!
    const json_ok =
        \\{"config":{"default_vocab_size":1256,"default_num_special_tokens":1000,"num_vocab_tokens":258},
        \\"special_tokens":[{"rank":1,"token_str":"<s>"},{"rank":2,"token_str":"</s>"},{"rank":34,"token_str":"[THINK]"}],
        \\"vocab":[{"rank":97,"token_bytes":"YQ=="},{"rank":98,"token_bytes":"Yg=="},{"rank":99,"token_bytes":"Yw=="},
        \\{"rank":256,"token_bytes":"YWI="},{"rank":257,"token_bytes":"YWJj"}]}
    ;
    var tok = try Tokenizer.initFromTekkenBytes(alloc, json_ok);
    defer tok.deinit();
    try std.testing.expectEqual(@as(usize, 1256), tok.vocab_size);
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(alloc);
    try tok.encodeAppend("abc", false, &out, alloc);
    try std.testing.expectEqualSlices(u32, &.{ 1097, 1098, 1099 }, out.items);

    const json_bad_spec =
        \\{"config":{"default_vocab_size":1256,"default_num_special_tokens":1000},
        \\"special_tokens":[{"rank":99,"token_str":"[THINK]"}],
        \\"vocab":[{"rank":97,"token_bytes":"YQ=="}]}
    ;
    try std.testing.expectError(error.UnexpectedTekkenSpecialId, Tokenizer.initFromTekkenBytes(alloc, json_bad_spec));
}
