const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Bare-metal static binary (ZERO shared libs: no libc, no libvulkan, no libcuda, no libhsa).
    const tako_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    const tako_exe = b.addExecutable(.{
        .name = "tako",
        .root_module = tako_mod,
    });
    b.installArtifact(tako_exe);

    const run_tako = b.addRunArtifact(tako_exe);
    run_tako.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_tako.addArgs(args);
    }
    const run_step = b.step("run", "Run bare-metal tako");
    run_step.dependOn(&run_tako.step);

    const tako_tests = b.addTest(.{
        .root_module = tako_mod,
    });
    const run_tako_tests = b.addRunArtifact(tako_tests);
    const test_step = b.step("test", "Run bare-metal tako unit tests");
    test_step.dependOn(&run_tako_tests.step);
}
