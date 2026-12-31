//! Shared EINTR/EAGAIN-retrying raw Linux `ioctl(2)` wrapper for zero-libc DRM/accel HALs.

const linux = @import("std").os.linux;

pub fn rawIoctl(fd: i32, req: u32, arg: usize) isize {
    while (true) {
        const rc: isize = @bitCast(linux.syscall3(.ioctl, @intCast(fd), req, arg));
        if (rc == -@as(isize, @intFromEnum(linux.E.INTR)) or rc == -@as(isize, @intFromEnum(linux.E.AGAIN))) {
            continue;
        }
        return rc;
    }
}
