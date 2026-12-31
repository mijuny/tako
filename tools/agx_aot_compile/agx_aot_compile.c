/*
 * Portions adapted from Mesa hk_shader.c, Copyright 2024 Valve Corporation, 2024 Alyssa Rosenzweig,
 * 2022-2023 Collabora Ltd. and Red Hat Inc., 2023 Advanced Micro Devices, Inc., 2018 Intel Corporation,
 * and vk_nir.c, Copyright 2015 Intel Corporation, 2022 Collabora, LTD (MIT). See THIRD_PARTY_NOTICES.md.
 *
 * Host-only AOT Apple AGX (G13X) SPIR-V -> USC -> .agxbin (AGX0 v1) compiler.
 *
 * Linked ONLY on the build host against Mesa's libasahi_compiler.a + libnir.a +
 * libvtn.a. NEVER linked into `tako` (which remains a 100% static zero-libc ELF
 * embedding the compiled .agxbin blobs via @embedFile).
 *
 * Uniform / Argument ABI:
 *   - GLSL `layout(push_constant)` fields are lowered directly to
 *     `nir_load_preamble(.base = offset_bytes / 2)` with
 *     `key.reserved_preamble = arg_halfs`.
 *   - At runtime, `tako` binds the kernel argument buffer VA at uniform slot u0
 *     via `USC_UNIFORM`, and promoted constants (`info.rodata`) at
 *     `info.rodata.base_uniform` via `USC_UNIFORM`.
 *   - Hard build-time assertions guarantee `scratch_size == 0`,
 *     `preamble_scratch_size == 0`, `spills == 0`, `texture_state_count == 0`,
 *     `sampler_state_count == 0`, `!uses_txf`, `!uses_sampler_heap`, and
 *     `imageblock_stride == 0` so `drm_asahi_cmd_compute.helper` and
 *     `sampler_heap` remain zeroed.
 */

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "asahi/isa/disasm.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/macros.h"
#include "util/ralloc.h"

static uint32_t
ieee_crc32(const uint8_t *data, size_t len)
{
   uint32_t crc = 0xffffffffu;
   for (size_t i = 0; i < len; i++) {
      crc ^= data[i];
      for (int b = 0; b < 8; b++) {
         crc = (crc >> 1) ^ (0xedb88320u & (-(crc & 1u)));
      }
   }
   return ~crc;
}

/* Must match src/hal/apple/agxbin.zig byte-for-byte. */
#define AGXBIN_MAGIC_0 'A'
#define AGXBIN_MAGIC_1 'G'
#define AGXBIN_MAGIC_2 'X'
#define AGXBIN_MAGIC_3 '0'
#define AGXBIN_VERSION 1
#define AGXBIN_MAX_NAME 64
#define AGXBIN_BINARY_ALIGN 128

#define AGXBIN_CHIP_G13G 1
#define AGXBIN_CHIP_G13X 2
#define AGXBIN_CHIP_G14G 3
#define AGXBIN_CHIP_G14X 4

#define AGXBIN_HDR_FLAG_G13X_COHERENCY (1u << 0)
#define AGXBIN_HDR_FLAG_SOFT_FAULT     (1u << 1)

#define AGXBIN_KFLAG_USES_TXF          (1u << 0)
#define AGXBIN_KFLAG_HAS_PREAMBLE      (1u << 1)
#define AGXBIN_KFLAG_USES_SAMPLER_HEAP (1u << 2)

struct agxbin_file_header {
   uint8_t magic[4];
   uint16_t version;
   uint16_t chip;
   uint32_t kernel_count;
   uint32_t payload_offset;
   uint32_t payload_size;
   uint32_t bundle_crc32;
   uint32_t flags;
   uint32_t reserved;
};
_Static_assert(sizeof(struct agxbin_file_header) == 32, "FileHeader size");

struct agxbin_kernel_entry {
   char name[AGXBIN_MAX_NAME];
   uint32_t binary_offset;
   uint32_t binary_size;
   uint32_t main_offset;
   uint32_t preamble_offset;
   uint32_t rodata_offset;
   uint16_t rodata_size_16;
   uint16_t rodata_base_uniform;
   uint32_t workgroup_size[3];
   uint32_t local_size_bytes;
   uint16_t nr_gprs;
   uint16_t nr_preamble_gprs;
   uint16_t push_count;
   uint16_t arg_halfs;
   uint16_t flags;
   uint16_t imageblock_stride;
   uint32_t scratch_size;
   uint32_t preamble_scratch_size;
   uint32_t spills;
   uint16_t texture_count;
   uint16_t sampler_count;
   uint32_t reserved0;
};
_Static_assert(sizeof(struct agxbin_kernel_entry) == 136, "KernelEntry size");

struct push_lower_ctx {
   uint32_t max_end_bytes;
   bool error;
};

static bool
lower_push_const_to_preamble_instr(nir_builder *b, nir_intrinsic_instr *intr,
                                   void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_push_constant)
      return false;

   struct push_lower_ctx *ctx = (struct push_lower_ctx *)data;
   if (!nir_src_is_const(intr->src[0])) {
      fprintf(stderr,
              "ERROR: non-constant push_constant offset is not supported\n");
      ctx->error = true;
      return false;
   }

   uint32_t base_B = nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[0]);
   if ((base_B & 1u) != 0) {
      fprintf(stderr,
              "ERROR: push_constant load at odd byte offset %u is unsupported\n",
              base_B);
      ctx->error = true;
      return false;
   }

   unsigned bit_size = intr->def.bit_size;
   unsigned comps = intr->def.num_components;
   if (bit_size < 16) {
      fprintf(stderr,
              "ERROR: push_constant load bit_size=%u (<16) is unsupported\n",
              bit_size);
      ctx->error = true;
      return false;
   }

   uint32_t bytes = (comps * bit_size) / 8u;
   if (base_B + bytes > ctx->max_end_bytes)
      ctx->max_end_bytes = base_B + bytes;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *val = nir_load_preamble(b, comps, bit_size, .base = base_B / 2u);
   nir_def_replace(&intr->def, val);
   return true;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   /* Exact match to Mesa hk_shader.c: natural component size/alignment so
    * float16_t / uint16_t shared arrays pack at 2-byte stride (matching
    * agx_nir_lower_simdmat's ptr_stride = 2!). */
   if (glsl_type_is_vector_or_scalar(type)) {
      uint32_t comp_size =
         glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
      unsigned length = glsl_get_vector_elements(type);
      *size = comp_size * length;
      *align = comp_size;
   } else {
      glsl_get_natural_size_align_bytes(type, size, align);
   }
}

static uint8_t *
read_file_all(const char *path, size_t *out_len)
{
   FILE *f = fopen(path, "rb");
   if (!f) {
      fprintf(stderr, "ERROR: cannot open %s: %s\n", path, strerror(errno));
      return NULL;
   }
   if (fseek(f, 0, SEEK_END) != 0) {
      fclose(f);
      return NULL;
   }
   long sz = ftell(f);
   if (sz <= 0 || (sz & 3) != 0) {
      fprintf(stderr, "ERROR: invalid SPIR-V size %ld for %s\n", sz, path);
      fclose(f);
      return NULL;
   }
   fseek(f, 0, SEEK_SET);
   uint8_t *buf = malloc((size_t)sz);
   if (!buf) {
      fclose(f);
      return NULL;
   }
   if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
      free(buf);
      fclose(f);
      return NULL;
   }
   fclose(f);
   *out_len = (size_t)sz;
   return buf;
}

static bool
compile_spirv_kernel(const char *name, const char *spv_path, uint16_t chip,
                     bool soft_fault, bool disasm,
                     struct agxbin_kernel_entry *out_entry,
                     uint8_t **out_binary)
{
   size_t spv_len = 0;
   uint8_t *spv_bytes = read_file_all(spv_path, &spv_len);
   if (!spv_bytes)
      return false;

   struct spirv_to_nir_options spirv_opts = {
      .environment = NIR_SPIRV_VULKAN,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
      .ssbo_addr_format = nir_address_format_64bit_global,
      .ubo_addr_format = nir_address_format_64bit_global,
      .min_ssbo_alignment = 4,
      .min_ubo_alignment = 16,
      .group_non_uniform_subgroup_size = 32,
   };

   nir_shader *nir = spirv_to_nir((const uint32_t *)spv_bytes, spv_len / 4,
                                  NULL, MESA_SHADER_COMPUTE, "main",
                                  &spirv_opts, &agx_nir_options);
   free(spv_bytes);
   if (!nir) {
      fprintf(stderr, "ERROR: spirv_to_nir failed for %s (%s)\n", name,
              spv_path);
      return false;
   }

   /* Standard Mesa vk_spirv_to_nir cleanup: lower returns and inline all helper functions! */
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   bool progress = false;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);

   NIR_PASS(_, nir, nir_lower_system_values);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
   /* Match Mesa Honeykrisp (hk_shader.c) pass order:
    * Run agx_preprocess_nir BEFORE lowering shared memory to explicit offsets
    * so agx_nir_lower_simdmat sees typed shared-memory derefs for
    * GL_KHR_cooperative_matrix -> G13D hardware simd_matrix_fmadd32! */
   agx_preprocess_nir(nir);

   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_lower_var_copies);

   nir_lower_compute_system_values_options csv_opts = {
      .has_base_workgroup_id = false,
      .global_id_is_32bit = true,
   };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_opts);

   /* Lower push constants -> direct preamble uniform loads starting at u0. */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);
   struct push_lower_ctx pctx = {0};
   NIR_PASS(_, nir, nir_shader_intrinsics_pass,
            lower_push_const_to_preamble_instr, nir_metadata_control_flow,
            &pctx);
   if (pctx.error) {
      ralloc_free(nir);
      return false;
   }

   NIR_PASS(_, nir, nir_lower_memory_model);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);

   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);

   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp | nir_var_shader_temp, UINT32_MAX);

   /* Second agx_preprocess_nir (matching hk_shader.c:1045) lowers 32-bit shared
    * memory offsets to 16-bit local_load/local_store indices and cleans up IO. */
   agx_preprocess_nir(nir);

   /* Catch any push constant loads exposed after preprocess/folding. */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass,
            lower_push_const_to_preamble_instr, nir_metadata_control_flow,
            &pctx);
   if (pctx.error) {
      ralloc_free(nir);
      return false;
   }

   nir_opt_peephole_select_options peephole_opts = {
      .limit = 0,
      .discard_ok = true,
   };
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_opts);
   NIR_PASS(_, nir, nir_opt_if,
            nir_opt_if_optimize_phi_true_false | nir_opt_if_avoid_64bit_phis);

   /* Align arg size to 4 bytes so subsequent slots and USC uniform buffers stay 4B aligned. */
   uint32_t arg_bytes = ALIGN_POT(pctx.max_end_bytes, 4);
   uint32_t arg_halfs = arg_bytes / 2u;

   struct agx_shader_key key = {
      .dev = {
         .needs_g13x_coherency =
            u_tristate_make(chip == AGXBIN_CHIP_G13X),
         .soft_fault = soft_fault,
         .g13 = (chip == AGXBIN_CHIP_G13G || chip == AGXBIN_CHIP_G13X),
         .hoist_loads = true,
         .hoist_load_addrs = true,
         .smart_waits = true,
         .fold_shared_offsets = true,
      },
      .reserved_preamble = arg_halfs,
      .has_scratch = false,
      .is_helper = false,
      .promote_constants = true,
      .promote_textures = false,
   };

   struct agx_shader_part compiled;
   memset(&compiled, 0, sizeof(compiled));
   agx_compile_shader_nir(nir, &key, &compiled);

   const struct agx_shader_info *info = &compiled.info;
   bool ok = true;

   /* Hard runtime-enforced build assertions (never stripped by NDEBUG). */
   if (info->binary_size == 0 || (info->binary_size & 1u) != 0) {
      fprintf(stderr, "ERROR [%s]: invalid binary_size=%u\n", name,
              info->binary_size);
      ok = false;
   }
   if (info->scratch_size != 0 || info->preamble_scratch_size != 0) {
      fprintf(stderr,
              "ERROR [%s]: non-zero scratch (main=%u, preamble=%u)\n", name,
              info->scratch_size, info->preamble_scratch_size);
      ok = false;
   }
   if (info->stats.spills != 0) {
      fprintf(stderr, "ERROR [%s]: non-zero register spills=%u\n", name,
              info->stats.spills);
      ok = false;
   }
   if (info->texture_state_count != 0 || info->sampler_state_count != 0 ||
       info->uses_txf || info->uses_sampler_heap ||
       info->imageblock_stride != 0) {
      fprintf(stderr,
              "ERROR [%s]: forbidden tex/sampler/imageblock usage (tex=%u samp=%u txf=%d heap=%d ib=%u)\n",
              name, info->texture_state_count, info->sampler_state_count,
              info->uses_txf, info->uses_sampler_heap, info->imageblock_stride);
      ok = false;
   }
   if (info->local_size > 32768) {
      fprintf(stderr, "ERROR [%s]: shared mem %u > 32768\n", name,
              info->local_size);
      ok = false;
   }
   if (info->nr_gprs == 0 || info->nr_gprs > 256 ||
       info->nr_preamble_gprs > 256) {
      fprintf(stderr, "ERROR [%s]: invalid GPR counts (main=%u pre=%u)\n", name,
              info->nr_gprs, info->nr_preamble_gprs);
      ok = false;
   }
   if (info->has_preamble && info->nr_preamble_gprs == 0) {
      fprintf(stderr, "ERROR [%s]: has_preamble=true but nr_preamble_gprs=0\n",
              name);
      ok = false;
   }
   if (info->push_count > 512 || arg_halfs > info->push_count) {
      fprintf(stderr, "ERROR [%s]: invalid uniform counts (arg_halfs=%u push=%u)\n",
              name, arg_halfs, info->push_count);
      ok = false;
   }

   if (!ok) {
      free(compiled.binary);
      ralloc_free(nir);
      return false;
   }

   memset(out_entry, 0, sizeof(*out_entry));
   if (strlen(name) == 0 || strlen(name) > AGXBIN_MAX_NAME) {
      fprintf(stderr, "ERROR: kernel name too long: %s\n", name);
      free(compiled.binary);
      ralloc_free(nir);
      return false;
   }
   memcpy(out_entry->name, name, strlen(name));
   out_entry->binary_size = info->binary_size;
   out_entry->main_offset = info->main_offset;
   out_entry->preamble_offset = info->has_preamble ? info->preamble_offset : 0;
   out_entry->rodata_offset = info->rodata.size_16 ? info->rodata.offset : 0;
   out_entry->rodata_size_16 = info->rodata.size_16;
   out_entry->rodata_base_uniform =
      info->rodata.size_16 ? info->rodata.base_uniform : 0;
   out_entry->workgroup_size[0] = info->workgroup_size[0];
   out_entry->workgroup_size[1] = info->workgroup_size[1];
   out_entry->workgroup_size[2] = info->workgroup_size[2];
   out_entry->local_size_bytes = info->local_size;
   out_entry->nr_gprs = info->nr_gprs;
   out_entry->nr_preamble_gprs = info->has_preamble ? info->nr_preamble_gprs : 0;
   out_entry->push_count = info->push_count;
   out_entry->arg_halfs = (uint16_t)arg_halfs;
   out_entry->flags = info->has_preamble ? AGXBIN_KFLAG_HAS_PREAMBLE : 0;
   out_entry->imageblock_stride = 0;
   out_entry->scratch_size = 0;
   out_entry->preamble_scratch_size = 0;
   out_entry->spills = 0;
   out_entry->texture_count = 0;
   out_entry->sampler_count = 0;
   out_entry->reserved0 = 0;

   printf("  [agx_aot] %-24s bin=%5u B main=0x%x pre=%s(0x%x,%u gpr) ro=%u@u%u(0x%x) wg=%ux%ux%u smem=%u gprs=%u args=%uh push=%uh instrs=%u spills=%u\n",
          name, info->binary_size, info->main_offset,
          info->has_preamble ? "yes" : "no",
          out_entry->preamble_offset, out_entry->nr_preamble_gprs,
          out_entry->rodata_size_16, out_entry->rodata_base_uniform,
          out_entry->rodata_offset,
          out_entry->workgroup_size[0], out_entry->workgroup_size[1],
          out_entry->workgroup_size[2], out_entry->local_size_bytes,
          out_entry->nr_gprs, out_entry->arg_halfs, out_entry->push_count,
          info->stats.instrs, info->stats.spills);

   if (disasm) {
      if (info->has_preamble) {
         printf("    --- preamble (0x%x) ---\n", info->preamble_offset);
         agx2_disassemble((uint8_t *)compiled.binary + info->preamble_offset,
                          info->binary_size - info->preamble_offset, stdout);
      }
      printf("    --- main (0x%x) ---\n", info->main_offset);
      agx2_disassemble((uint8_t *)compiled.binary + info->main_offset,
                       info->binary_size - info->main_offset, stdout);
   }

   *out_binary = (uint8_t *)compiled.binary;
   ralloc_free(nir);
   return true;
}

int
main(int argc, char **argv)
{
   const char *out_path = NULL;
   uint16_t chip = AGXBIN_CHIP_G13X;
   bool soft_fault = true;
   bool disasm = false;

   const char *names[512];
   const char *paths[512];
   uint32_t count = 0;

   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "-o") && i + 1 < argc) {
         out_path = argv[++i];
      } else if (!strcmp(argv[i], "--chip") && i + 1 < argc) {
         const char *c = argv[++i];
         if (!strcmp(c, "g13g")) chip = AGXBIN_CHIP_G13G;
         else if (!strcmp(c, "g13x")) chip = AGXBIN_CHIP_G13X;
         else if (!strcmp(c, "g14g")) chip = AGXBIN_CHIP_G14G;
         else if (!strcmp(c, "g14x")) chip = AGXBIN_CHIP_G14X;
         else {
            fprintf(stderr, "ERROR: unknown chip '%s'\n", c);
            return 1;
         }
      } else if (!strcmp(argv[i], "--soft-fault") && i + 1 < argc) {
         soft_fault = atoi(argv[++i]) != 0;
      } else if (!strcmp(argv[i], "--disasm")) {
         disasm = true;
      } else {
         const char *colon = strchr(argv[i], ':');
         if (!colon || count >= 512) {
            fprintf(stderr, "Usage: %s [-o out.agxbin] [--chip g13x] [--soft-fault 0|1] [--disasm] name:file.spv ...\n",
                    argv[0]);
            return 1;
         }
         size_t nlen = (size_t)(colon - argv[i]);
         char *nm = calloc(nlen + 1, 1);
         memcpy(nm, argv[i], nlen);
         names[count] = nm;
         paths[count] = colon + 1;
         count++;
      }
   }

   if (!out_path || count == 0) {
      fprintf(stderr, "ERROR: must specify -o <out.agxbin> and at least one name:file.spv\n");
      return 1;
   }

   glsl_type_singleton_init_or_ref();

   struct agxbin_kernel_entry *entries = calloc(count, sizeof(*entries));
   uint8_t **bins = calloc(count, sizeof(*bins));
   uint32_t payload_size = 0;

   for (uint32_t i = 0; i < count; i++) {
      if (!compile_spirv_kernel(names[i], paths[i], chip, soft_fault, disasm,
                                &entries[i], &bins[i])) {
         glsl_type_singleton_decref();
         return 1;
      }
      payload_size = ALIGN_POT(payload_size, AGXBIN_BINARY_ALIGN);
      entries[i].binary_offset = payload_size;
      payload_size += entries[i].binary_size;
   }

   uint32_t dir_end = (uint32_t)sizeof(struct agxbin_file_header) +
                      count * (uint32_t)sizeof(struct agxbin_kernel_entry);
   uint32_t payload_offset = ALIGN_POT(dir_end, AGXBIN_BINARY_ALIGN);
   uint32_t total_size = payload_offset + payload_size;

   uint8_t *out = calloc(total_size, 1);
   memcpy(out + sizeof(struct agxbin_file_header), entries,
          count * sizeof(*entries));
   for (uint32_t i = 0; i < count; i++) {
      memcpy(out + payload_offset + entries[i].binary_offset, bins[i],
             entries[i].binary_size);
      free(bins[i]);
   }

   struct agxbin_file_header hdr = {
      .magic = {AGXBIN_MAGIC_0, AGXBIN_MAGIC_1, AGXBIN_MAGIC_2, AGXBIN_MAGIC_3},
      .version = AGXBIN_VERSION,
      .chip = chip,
      .kernel_count = count,
      .payload_offset = payload_offset,
      .payload_size = payload_size,
      .bundle_crc32 = ieee_crc32(out + sizeof(struct agxbin_file_header),
                                 total_size - sizeof(struct agxbin_file_header)),
      .flags = (chip == AGXBIN_CHIP_G13X ? AGXBIN_HDR_FLAG_G13X_COHERENCY : 0) |
               (soft_fault ? AGXBIN_HDR_FLAG_SOFT_FAULT : 0),
      .reserved = 0,
   };
   memcpy(out, &hdr, sizeof(hdr));

   FILE *fp = fopen(out_path, "wb");
   if (!fp) {
      fprintf(stderr, "ERROR: cannot write %s: %s\n", out_path, strerror(errno));
      free(out);
      return 1;
   }
   if (fwrite(out, 1, total_size, fp) != total_size) {
      fprintf(stderr, "ERROR: short write to %s\n", out_path);
      fclose(fp);
      free(out);
      return 1;
   }
   fclose(fp);
   printf("Wrote %s (%u bytes, %u kernels, crc32=0x%08x)\n", out_path,
          total_size, count, hdr.bundle_crc32);

   free(out);
   free(bins);
   free(entries);
   glsl_type_singleton_decref();
   return 0;
}
