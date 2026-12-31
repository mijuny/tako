/*
 * Host-only offline AOT compiler for Intel Panther Lake NPU 5 (`8086:b03e`)
 * runtime-weight MatMul & fused Shared-Expert templates -> embedded `.npuet` bundle (`NPU5TPL\0`).
 *
 * Linked ONLY on the build host against OpenVINO C API + intel-npu-compiler.
 * The `tako` runtime binary itself NEVER links OpenVINO, Level Zero, or libc;
 * it embeds the generated `.npuet` bundle via `@embedFile` and executes raw
 * `vpux_elf` blobs directly through Linux `/dev/accel/accel*` (`intel_vpu`).
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <errno.h>
#include <openvino/c/openvino.h>

#define NPUET_MAGIC "NPU5TPL\0"
#define NPUET_VERSION 1u

#define NPUET_FLAG_SHARED_EXPERT_4IN 1u

struct __attribute__((packed)) npuet_header {
    char     magic[8];
    uint32_t version;
    uint16_t fw_jsm_major;
    uint16_t fw_jsm_minor;
    uint16_t fw_nnrt_major;
    uint16_t fw_nnrt_minor;
    uint32_t num_templates;
    uint32_t strtab_offset;
    uint32_t strtab_bytes;
    uint32_t blob_offset;
    uint32_t blob_bytes;
    uint64_t reserved[3];
};

struct __attribute__((packed)) npuet_entry {
    uint32_t name_off;
    uint32_t name_len;
    uint32_t blob_off;
    uint32_t blob_len;
    uint32_t M;
    uint32_t K;
    uint32_t N;
    uint32_t elem_bytes_a;
    uint32_t elem_bytes_b;
    uint32_t elem_bytes_c;
    uint32_t flags;
    uint32_t num_inputs;
};

_Static_assert(sizeof(struct npuet_header) == 64, "npuet_header must be 64B");
_Static_assert(sizeof(struct npuet_entry) == 48, "npuet_entry must be 48B");

typedef enum {
    TPL_MATMUL_2IN = 0,
    TPL_SH_FULL_4IN = 1,
} TplKind;

typedef struct {
    const char *name;
    TplKind kind;
    uint32_t M, K, N;
    uint8_t *elf;
    size_t elf_len;
    struct npuet_entry entry;
} CompiledTpl;

static uint32_t align_up32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static int write_matmul_f16_xml(const char *path, uint32_t M, uint32_t K, uint32_t N) {
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f,
        "<?xml version=\"1.0\"?>\n"
        "<net name=\"mm_%ux%ux%u_f16\" version=\"11\">\n"
        "  <layers>\n"
        "    <layer id=\"0\" name=\"A\" type=\"Parameter\" version=\"opset1\">\n"
        "      <data shape=\"%u,%u\" element_type=\"f16\"/>\n"
        "      <output><port id=\"0\" precision=\"FP16\" names=\"A\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"1\" name=\"B\" type=\"Parameter\" version=\"opset1\">\n"
        "      <data shape=\"%u,%u\" element_type=\"f16\"/>\n"
        "      <output><port id=\"0\" precision=\"FP16\" names=\"B\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"2\" name=\"MM\" type=\"MatMul\" version=\"opset1\">\n"
        "      <data transpose_a=\"false\" transpose_b=\"true\"/>\n"
        "      <input>\n"
        "        <port id=\"0\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port>\n"
        "        <port id=\"1\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port>\n"
        "      </input>\n"
        "      <output><port id=\"2\" precision=\"FP16\" names=\"C\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"3\" name=\"Result\" type=\"Result\" version=\"opset1\">\n"
        "      <input><port id=\"0\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port></input>\n"
        "    </layer>\n"
        "  </layers>\n"
        "  <edges>\n"
        "    <edge from-layer=\"0\" from-port=\"0\" to-layer=\"2\" to-port=\"0\"/>\n"
        "    <edge from-layer=\"1\" from-port=\"0\" to-layer=\"2\" to-port=\"1\"/>\n"
        "    <edge from-layer=\"2\" from-port=\"2\" to-layer=\"3\" to-port=\"0\"/>\n"
        "  </edges>\n"
        "</net>\n",
        M, K, N,
        M, K, M, K,
        N, K, N, K,
        M, K, N, K, M, N,
        M, N);
    if (fclose(f) != 0) return -1;
    return 0;
}

/*
 * Full 3-MatMul Fused Shared Expert on NPU 5 (`dpu=3, shave=0, pure Type-0 R_VPU_64`):
 *   Inputs:  0: A[M, K], 1: W_gate[N, K], 2: W_up[N, K], 3: W_down[K, N] (all FP16)
 *   Output:  0: C[M, K] = (Swish(A @ W_gate^T) * (A @ W_up^T)) @ W_down^T (FP16)
 */
static int write_sh_full_f16_xml(const char *path, uint32_t M, uint32_t K, uint32_t N) {
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f,
        "<?xml version=\"1.0\"?>\n"
        "<net name=\"sh_full_%u_f16_4in\" version=\"11\">\n"
        "  <layers>\n"
        "    <layer id=\"0\" name=\"A\" type=\"Parameter\" version=\"opset1\">\n"
        "      <data shape=\"%u,%u\" element_type=\"f16\"/>\n"
        "      <output><port id=\"0\" precision=\"FP16\" names=\"A\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"1\" name=\"Wg\" type=\"Parameter\" version=\"opset1\">\n"
        "      <data shape=\"%u,%u\" element_type=\"f16\"/>\n"
        "      <output><port id=\"0\" precision=\"FP16\" names=\"Wg\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"2\" name=\"Wu\" type=\"Parameter\" version=\"opset1\">\n"
        "      <data shape=\"%u,%u\" element_type=\"f16\"/>\n"
        "      <output><port id=\"0\" precision=\"FP16\" names=\"Wu\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"3\" name=\"Wd\" type=\"Parameter\" version=\"opset1\">\n"
        "      <data shape=\"%u,%u\" element_type=\"f16\"/>\n"
        "      <output><port id=\"0\" precision=\"FP16\" names=\"Wd\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"4\" name=\"MMg\" type=\"MatMul\" version=\"opset1\">\n"
        "      <data transpose_a=\"false\" transpose_b=\"true\"/>\n"
        "      <input>\n"
        "        <port id=\"0\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port>\n"
        "        <port id=\"1\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port>\n"
        "      </input>\n"
        "      <output><port id=\"2\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"5\" name=\"MMu\" type=\"MatMul\" version=\"opset1\">\n"
        "      <data transpose_a=\"false\" transpose_b=\"true\"/>\n"
        "      <input>\n"
        "        <port id=\"0\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port>\n"
        "        <port id=\"1\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port>\n"
        "      </input>\n"
        "      <output><port id=\"2\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"6\" name=\"Sw\" type=\"Swish\" version=\"opset4\">\n"
        "      <input><port id=\"0\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port></input>\n"
        "      <output><port id=\"1\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"7\" name=\"Mul\" type=\"Multiply\" version=\"opset1\">\n"
        "      <data auto_broadcast=\"numpy\"/>\n"
        "      <input>\n"
        "        <port id=\"0\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port>\n"
        "        <port id=\"1\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port>\n"
        "      </input>\n"
        "      <output><port id=\"2\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"8\" name=\"MMd\" type=\"MatMul\" version=\"opset1\">\n"
        "      <data transpose_a=\"false\" transpose_b=\"true\"/>\n"
        "      <input>\n"
        "        <port id=\"0\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port>\n"
        "        <port id=\"1\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port>\n"
        "      </input>\n"
        "      <output><port id=\"2\" precision=\"FP16\" names=\"C\"><dim>%u</dim><dim>%u</dim></port></output>\n"
        "    </layer>\n"
        "    <layer id=\"9\" name=\"Result\" type=\"Result\" version=\"opset1\">\n"
        "      <input><port id=\"0\" precision=\"FP16\"><dim>%u</dim><dim>%u</dim></port></input>\n"
        "    </layer>\n"
        "  </layers>\n"
        "  <edges>\n"
        "    <edge from-layer=\"0\" from-port=\"0\" to-layer=\"4\" to-port=\"0\"/>\n"
        "    <edge from-layer=\"1\" from-port=\"0\" to-layer=\"4\" to-port=\"1\"/>\n"
        "    <edge from-layer=\"0\" from-port=\"0\" to-layer=\"5\" to-port=\"0\"/>\n"
        "    <edge from-layer=\"2\" from-port=\"0\" to-layer=\"5\" to-port=\"1\"/>\n"
        "    <edge from-layer=\"4\" from-port=\"2\" to-layer=\"6\" to-port=\"0\"/>\n"
        "    <edge from-layer=\"6\" from-port=\"1\" to-layer=\"7\" to-port=\"0\"/>\n"
        "    <edge from-layer=\"5\" from-port=\"2\" to-layer=\"7\" to-port=\"1\"/>\n"
        "    <edge from-layer=\"7\" from-port=\"2\" to-layer=\"8\" to-port=\"0\"/>\n"
        "    <edge from-layer=\"3\" from-port=\"0\" to-layer=\"8\" to-port=\"1\"/>\n"
        "    <edge from-layer=\"8\" from-port=\"2\" to-layer=\"9\" to-port=\"0\"/>\n"
        "  </edges>\n"
        "</net>\n",
        M,
        M, K, M, K,
        N, K, N, K,
        N, K, N, K,
        K, N, K, N,
        M, K, N, K, M, N,
        M, K, N, K, M, N,
        M, N, M, N,
        M, N, M, N, M, N,
        M, N, K, N, M, K,
        M, K);
    if (fclose(f) != 0) return -1;
    return 0;
}

static int compile_one(ov_core_t *core, CompiledTpl *t) {
    char xml_path[256], blob_path[256];
    snprintf(xml_path, sizeof(xml_path), "/tmp/tako_npu_aot_%s.xml", t->name);
    snprintf(blob_path, sizeof(blob_path), "/tmp/tako_npu_aot_%s.blob", t->name);

    int wrc = (t->kind == TPL_SH_FULL_4IN)
        ? write_sh_full_f16_xml(xml_path, t->M, t->K, t->N)
        : write_matmul_f16_xml(xml_path, t->M, t->K, t->N);
    if (wrc != 0) {
        fprintf(stderr, "ERROR: failed writing %s\n", xml_path);
        return -1;
    }

    ov_compiled_model_t *cm = NULL;
    ov_status_e st = ov_core_compile_model_from_file(core, xml_path, "NPU", 2, &cm, "NPU_TURBO", "YES");
    remove(xml_path);
    if (st != OK || !cm) {
        fprintf(stderr, "ERROR: compile failed for %s (status=%d)\n", t->name, (int)st);
        return -1;
    }

    st = ov_compiled_model_export_model(cm, blob_path);
    ov_compiled_model_free(cm);
    if (st != OK) {
        fprintf(stderr, "ERROR: export failed for %s (status=%d)\n", t->name, (int)st);
        remove(blob_path);
        return -1;
    }

    FILE *f = fopen(blob_path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot read %s\n", blob_path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 64) {
        fclose(f);
        remove(blob_path);
        return -1;
    }
    uint8_t *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        remove(blob_path);
        return -1;
    }
    fclose(f);
    remove(blob_path);

    if (memcmp(buf, "\x7f""ELF", 4) != 0) {
        fprintf(stderr, "ERROR: exported blob for %s does not start with ELF magic\n", t->name);
        free(buf);
        return -1;
    }

    t->elf = buf;
    t->elf_len = (size_t)sz;
    memset(&t->entry, 0, sizeof(t->entry));
    t->entry.M = t->M;
    t->entry.K = t->K;
    t->entry.N = t->N;
    t->entry.elem_bytes_a = 2;
    t->entry.elem_bytes_b = 2;
    t->entry.elem_bytes_c = 2;
    t->entry.flags = (t->kind == TPL_SH_FULL_4IN) ? NPUET_FLAG_SHARED_EXPERT_4IN : 0u;
    t->entry.num_inputs = (t->kind == TPL_SH_FULL_4IN) ? 4u : 2u;
    t->entry.blob_len = (uint32_t)sz;
    printf("  [npu_aot] %-24s (%ux%ux%u f16, %u inputs) -> %zu bytes vpux_elf\n",
           t->name, t->M, t->K, t->N, t->entry.num_inputs, t->elf_len);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3 || strcmp(argv[1], "-o") != 0) {
        fprintf(stderr, "Usage: %s -o <out.npuet> [--jsm MAJ.MIN] [--nnrt MAJ.MIN]\n", argv[0]);
        return 1;
    }
    const char *out_path = argv[2];
    uint16_t jsm_maj = 4, jsm_min = 17;
    uint16_t nnrt_maj = 11, nnrt_min = 15;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "--jsm") == 0) sscanf(argv[i + 1], "%hu.%hu", &jsm_maj, &jsm_min);
        else if (strcmp(argv[i], "--nnrt") == 0) sscanf(argv[i + 1], "%hu.%hu", &nnrt_maj, &nnrt_min);
    }

    ov_core_t *core = NULL;
    if (ov_core_create(&core) != OK || !core) {
        fprintf(stderr, "ERROR: ov_core_create failed\n");
        return 1;
    }

    CompiledTpl tpls[] = {
        { .name = "mm_512x2048x1024_f16", .kind = TPL_MATMUL_2IN,  .M = 512, .K = 2048, .N = 1024 },
        { .name = "mm_512x2048x4096_f16", .kind = TPL_MATMUL_2IN,  .M = 512, .K = 2048, .N = 4096 },
        { .name = "mm_512x2048x8192_f16", .kind = TPL_MATMUL_2IN,  .M = 512, .K = 2048, .N = 8192 },
        { .name = "mm_256x2048x1024_f16", .kind = TPL_MATMUL_2IN,  .M = 256, .K = 2048, .N = 1024 },
        { .name = "mm_256x2048x4096_f16", .kind = TPL_MATMUL_2IN,  .M = 256, .K = 2048, .N = 4096 },
        { .name = "sh_full_256_f16_4in",  .kind = TPL_SH_FULL_4IN, .M = 256, .K = 2048, .N = 512  },
        { .name = "sh_full_512_f16_4in",  .kind = TPL_SH_FULL_4IN, .M = 512, .K = 2048, .N = 512  },
    };
    const uint32_t n_tpls = (uint32_t)(sizeof(tpls) / sizeof(tpls[0]));

    for (uint32_t i = 0; i < n_tpls; i++) {
        if (compile_one(core, &tpls[i]) != 0) {
            ov_core_free(core);
            return 1;
        }
    }
    ov_core_free(core);

    uint32_t str_off = (uint32_t)(sizeof(struct npuet_header) + n_tpls * sizeof(struct npuet_entry));
    uint32_t str_cur = 0;
    for (uint32_t i = 0; i < n_tpls; i++) {
        uint32_t nlen = (uint32_t)strlen(tpls[i].name);
        tpls[i].entry.name_off = str_cur;
        tpls[i].entry.name_len = nlen;
        str_cur += nlen + 1u;
    }

    uint32_t blob_off = align_up32(str_off + str_cur, 64u);
    uint32_t blob_cur = 0;
    for (uint32_t i = 0; i < n_tpls; i++) {
        blob_cur = align_up32(blob_cur, 64u);
        tpls[i].entry.blob_off = blob_cur;
        blob_cur += tpls[i].entry.blob_len;
    }

    struct npuet_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, NPUET_MAGIC, 8);
    hdr.version = NPUET_VERSION;
    hdr.fw_jsm_major = jsm_maj;
    hdr.fw_jsm_minor = jsm_min;
    hdr.fw_nnrt_major = nnrt_maj;
    hdr.fw_nnrt_minor = nnrt_min;
    hdr.num_templates = n_tpls;
    hdr.strtab_offset = str_off;
    hdr.strtab_bytes = str_cur;
    hdr.blob_offset = blob_off;
    hdr.blob_bytes = blob_cur;

    char tmp_path[4096];
    if (snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", out_path) >= (int)sizeof(tmp_path)) return 1;
    FILE *out = fopen(tmp_path, "wb");
    if (!out) {
        fprintf(stderr, "ERROR: cannot write %s: %s\n", tmp_path, strerror(errno));
        return 1;
    }

    bool ok = (fwrite(&hdr, 1, sizeof(hdr), out) == sizeof(hdr));
    for (uint32_t i = 0; ok && i < n_tpls; i++)
        ok = (fwrite(&tpls[i].entry, 1, sizeof(struct npuet_entry), out) == sizeof(struct npuet_entry));
    for (uint32_t i = 0; ok && i < n_tpls; i++)
        ok = (fwrite(tpls[i].name, 1, tpls[i].entry.name_len + 1u, out) == tpls[i].entry.name_len + 1u);
    uint32_t cur = str_off + str_cur;
    while (ok && cur < blob_off) { ok = (fputc(0, out) != EOF); cur++; }
    for (uint32_t i = 0; ok && i < n_tpls; i++) {
        uint32_t target = blob_off + tpls[i].entry.blob_off;
        while (ok && cur < target) { ok = (fputc(0, out) != EOF); cur++; }
        ok = ok && (fwrite(tpls[i].elf, 1, tpls[i].elf_len, out) == tpls[i].elf_len);
        cur += (uint32_t)tpls[i].elf_len;
    }
    if (fclose(out) != 0) ok = false;
    if (!ok || rename(tmp_path, out_path) != 0) {
        fprintf(stderr, "ERROR: failed finalizing %s\n", out_path);
        remove(tmp_path);
        return 1;
    }

    printf("Wrote %s (%u templates, %u bytes total, JSM=%u.%u NNRT=%u.%u)\n",
           out_path, n_tpls, blob_off + blob_cur, jsm_maj, jsm_min, nnrt_maj, nnrt_min);
    for (uint32_t i = 0; i < n_tpls; i++) free(tpls[i].elf);
    return 0;
}
