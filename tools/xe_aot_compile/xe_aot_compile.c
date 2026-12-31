/*
 * Portions adapted from Mesa vk_nir.c, Copyright 2015 Intel Corporation, 2022 Collabora, LTD (MIT).
 * See THIRD_PARTY_NOTICES.md.
 *
 * Host-only AOT Intel Xe3 (IP 30.xx, Panther Lake / Arc B390) SPIR-V -> BRW -> .xebin (XE00 v1) compiler.
 *
 * Linked ONLY on the build host against Mesa 26.3.1's libintel_compiler.a + libintel_dev.a +
 * libnir.a + libvtn.a + libmesa_util.a. NEVER linked into `tako` (which remains a 100% static
 * zero-libc ELF embedding the compiled .xebin blobs via @embedFile).
 *
 * Push-Constant / BDA ABI (exact match to Mesa ANV 26.3.1 on Xe3):
 *   - COMPUTE_WALKER InlineData[0..1] holds the 64-bit GPU VA of the push-constant buffer.
 *   - Every GLSL `layout(push_constant)` load is lowered to:
 *       push_ptr = nir_load_inline_data_intel(base=0, 64-bit)
 *       val = nir_load_global_constant(push_ptr + offset)
 *   - Hard build-time assertions enforce the Intel Xe3 zero-spill invariant:
 *       * prog_data.base.total_scratch == 0
 *       * (prog_data.prog_spilled & (1 << simd_idx)) == 0
 *       * dispatched SIMD width == requested width (16 or 32)
 *       * exact `grf_used` -> `RegistersPerThread` (224 rounds up to 256 -> enc 7).
 */

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv_info.h"
#include "intel/compiler/brw/brw_compiler.h"
#include "intel/compiler/brw/brw_nir.h"
#include "intel/dev/intel_debug.h"
#include "intel/dev/intel_device_info.h"
#include "util/macros.h"
#include "util/ralloc.h"

/* Must match src/hal/intel/xebin.zig byte-for-byte. */
struct xebin_header {
   uint8_t magic[8];
   uint32_t version;
   uint16_t ip_ver_major;
   uint16_t ip_ver_minor;
   uint32_t num_kernels;
   uint32_t mesa_hash_prefix;
   uint64_t device_hash;
   uint32_t code_offset;
   uint32_t code_bytes;
   uint32_t strtab_offset;
   uint32_t strtab_bytes;
   uint64_t reserved[2];
};
_Static_assert(sizeof(struct xebin_header) == 64, "XebinHeader size");

struct xebin_kernel_entry {
   uint32_t name_off;
   uint32_t name_len;
   uint32_t code_off;
   uint32_t code_len;
   uint32_t prog_offset;
   uint8_t simd_size;
   uint8_t prog_mask;
   uint8_t prog_spilled;
   uint8_t uses_barrier;
   uint8_t generate_local_id;
   uint8_t walk_order;
   uint8_t registers_per_thread;
   uint8_t inline_dwords;
   uint16_t grf_used;
   uint16_t reserved0;
   uint32_t total_scratch;
   uint32_t total_shared;
   uint32_t push_bytes;
   uint32_t local_size[3];
   uint32_t reserved1[2];
};
_Static_assert(sizeof(struct xebin_kernel_entry) == 64, "XebinKernelEntry size");

struct push_lower_ctx {
   uint32_t max_end_bytes;
};

static bool
lower_push_const_to_inline_ptr_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_push_constant)
      return false;

   struct push_lower_ctx *ctx = (struct push_lower_ctx *)data;
   unsigned comps = intr->def.num_components;
   unsigned bit_size = intr->def.bit_size;
   uint32_t base = nir_intrinsic_base(intr);

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base_addr = nir_load_inline_data_intel(b, 1, 64, nir_imm_int(b, 0), .base = 0);

   nir_def *val = NULL;
   if (nir_src_is_const(intr->src[0])) {
      uint32_t final_off = base + nir_src_as_uint(intr->src[0]);
      uint32_t bytes = (comps * bit_size) / 8u;
      if (final_off + bytes > ctx->max_end_bytes)
         ctx->max_end_bytes = final_off + bytes;

      uint32_t aligned_off = final_off & ~3u;
      uint32_t sub_bit = (final_off - aligned_off) * 8u;
      unsigned n_dwords = (sub_bit + comps * bit_size + 31u) / 32u;
      nir_def *raw = nir_load_global_constant(
         b, n_dwords, 32,
         nir_iadd_imm(b, base_addr, aligned_off),
         .align_mul = 4, .align_offset = 0);
      if (sub_bit == 0 && bit_size == 32 && n_dwords == comps) {
         val = raw;
      } else if (sub_bit == 0 && bit_size == 64 && n_dwords == comps * 2) {
         nir_def *v64[NIR_MAX_VEC_COMPONENTS];
         for (unsigned c = 0; c < comps; c++) {
            v64[c] = nir_pack_64_2x32_split(b, nir_channel(b, raw, c * 2), nir_channel(b, raw, c * 2 + 1));
         }
         val = (comps == 1) ? v64[0] : nir_vec(b, v64, comps);
      } else {
         val = nir_extract_bits(b, &raw, 1, sub_bit, comps, bit_size);
      }
   } else {
      nir_def *off64 = nir_u2u64(b, nir_iadd_imm(b, intr->src[0].ssa, base));
      val = nir_load_global_constant(b, comps, bit_size, nir_iadd(b, base_addr, off64));
   }

   nir_def_replace(&intr->def, val);
   return true;
}

static bool
lower_num_workgroups_to_inline_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)data;
   if (intr->intrinsic != nir_intrinsic_load_num_workgroups)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   /* InlineData[2..4] (byte offset 8..19) carries grid[0..2] from COMPUTE_WALKER. */
   nir_def *nwg = nir_load_inline_data_intel(b, 3, 32, nir_imm_int(b, 0), .base = 8);
   nir_def_replace(&intr->def, nwg);
   return true;
}

static bool
lower_base_workgroup_id_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)data;
   if (intr->intrinsic != nir_intrinsic_load_base_workgroup_id)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *zero3 = nir_imm_ivec3(b, 0, 0, 0);
   nir_def_replace(&intr->def, zero3);
   return true;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   if (glsl_type_is_vector_or_scalar(type)) {
      uint32_t comp_size = glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
      unsigned length = glsl_get_vector_elements(type);
      *size = comp_size * length;
      *align = comp_size;
   } else {
      glsl_get_natural_size_align_bytes(type, size, align);
   }
}

static void
noop_shader_log(void *data, unsigned *id, const char *str, ...)
{
   (void)data;
   (void)id;
   (void)str;
}

static uint8_t
encode_xe3_rpt(uint16_t grf_used)
{
   uint16_t blocks = (grf_used + 31u) / 32u;
   uint8_t enc = (blocks > 0) ? (uint8_t)(blocks - 1u) : 0u;
   return (enc == 6u) ? 7u : enc; /* 224 GRFs unsupported on Xe3 -> 256 (7) */
}

static uint8_t *
read_file_all(const char *path, size_t *out_len)
{
   FILE *f = fopen(path, "rb");
   if (!f) {
      fprintf(stderr, "ERROR: cannot open %s: %s\n", path, strerror(errno));
      return NULL;
   }
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   if (sz <= 0 || (sz & 3) != 0) {
      fprintf(stderr, "ERROR: invalid SPIR-V size %ld for %s\n", sz, path);
      fclose(f);
      return NULL;
   }
   fseek(f, 0, SEEK_SET);
   uint8_t *buf = malloc((size_t)sz);
   if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
      free(buf);
      fclose(f);
      return NULL;
   }
   fclose(f);
   *out_len = (size_t)sz;
   return buf;
}

static uint32_t
align_up32(uint32_t v, uint32_t a)
{
   return (v + a - 1u) & ~(a - 1u);
}

struct compiled_kernel {
   char *name;
   struct xebin_kernel_entry entry;
   uint8_t *code;
};

int
main(int argc, char **argv)
{
   const char *out_path = NULL;
   uint32_t pci_id = 0xb080; /* Intel Arc B390 (Panther Lake Xe3 30.00) */
   uint32_t mesa_hash = 0xfec8830eu;
   bool allow_spill = false;
   bool dump_nir = false;
   int first_spec = -1;

   process_intel_debug_variable();

   for (int i = 1; i < argc; i++) {
      if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
         out_path = argv[++i];
      } else if (strcmp(argv[i], "--pci-id") == 0 && i + 1 < argc) {
         pci_id = (uint32_t)strtoul(argv[++i], NULL, 0);
      } else if (strcmp(argv[i], "--allow-spill") == 0) {
         allow_spill = true;
      } else if (strcmp(argv[i], "--dump-nir") == 0) {
         dump_nir = true;
      } else {
         first_spec = i;
         break;
      }
   }

   if (!out_path || first_spec < 0) {
      fprintf(stderr, "usage: %s [-o out.xebin] [--pci-id 0xb080] name:path.spv[:16|:32] ...\n", argv[0]);
      return 2;
   }

   glsl_type_singleton_init_or_ref();

   struct intel_device_info devinfo;
   memset(&devinfo, 0, sizeof(devinfo));
   if (!intel_get_device_info_from_pci_id((int)pci_id, &devinfo)) {
      fprintf(stderr, "ERROR: unknown Intel PCI ID 0x%x\n", pci_id);
      return 1;
   }
   if (devinfo.ver != 30) {
      fprintf(stderr, "ERROR: expected Xe3 (ver 30), got ver %u.%u\n", devinfo.ver, devinfo.verx10 % 10);
      return 1;
   }
   /* We invoke the mature BRW backend directly; disable Jay-specific NIR skips
    * (e.g. unlowered nir_intrinsic_elect after nir_opt_uniform_atomics). */
   devinfo.no_jay = true;

   void *top_ctx = ralloc_context(NULL);
   struct brw_compiler *compiler = brw_compiler_create(top_ctx, &devinfo);
   if (!compiler) {
      fprintf(stderr, "ERROR: brw_compiler_create failed\n");
      return 1;
   }
   compiler->shader_debug_log = noop_shader_log;
   compiler->shader_perf_log = noop_shader_log;

   int n_kernels = argc - first_spec;
   struct compiled_kernel *kernels = calloc((size_t)n_kernels, sizeof(*kernels));

   for (int k = 0; k < n_kernels; k++) {
      /* Parse name:path.spv[:simd] */
      char *spec = strdup(argv[first_spec + k]);
      char *c1 = strchr(spec, ':');
      if (!c1) {
         fprintf(stderr, "ERROR: invalid spec '%s' (expected name:file.spv[:16|:32])\n", spec);
         return 2;
      }
      *c1 = '\0';
      char *name = spec;
      char *spv_path = c1 + 1;
      uint32_t req_simd = 16; /* Default to native Xe3 SIMD16 */
      char *c2 = strrchr(spv_path, ':');
      if (c2 && (strcmp(c2 + 1, "16") == 0 || strcmp(c2 + 1, "32") == 0)) {
         *c2 = '\0';
         req_simd = (uint32_t)atoi(c2 + 1);
      }

      size_t spv_len = 0;
      uint8_t *spv_bytes = read_file_all(spv_path, &spv_len);
      if (!spv_bytes) return 1;

      struct spirv_capabilities caps;
      memset(&caps, 0, sizeof(caps));
      caps.Shader = true;
      caps.Int8 = true;
      caps.Int16 = true;
      caps.Int64 = true;
      caps.Float16 = true;
      caps.Float64 = true;
      caps.BFloat16TypeKHR = true;
      caps.BFloat16DotProductKHR = true;
      caps.BFloat16CooperativeMatrixKHR = true;
      caps.StorageBuffer8BitAccess = true;
      caps.StorageBuffer16BitAccess = true;
      caps.UniformAndStorageBuffer8BitAccess = true;
      caps.UniformAndStorageBuffer16BitAccess = true;
      caps.StoragePushConstant8 = true;
      caps.StoragePushConstant16 = true;
      caps.VariablePointers = true;
      caps.VariablePointersStorageBuffer = true;
      caps.PhysicalStorageBufferAddresses = true;
      caps.GroupNonUniform = true;
      caps.GroupNonUniformVote = true;
      caps.GroupNonUniformArithmetic = true;
      caps.GroupNonUniformBallot = true;
      caps.GroupNonUniformShuffle = true;
      caps.GroupNonUniformShuffleRelative = true;
      caps.GroupNonUniformClustered = true;
      caps.GroupNonUniformQuad = true;
      caps.VulkanMemoryModel = true;
      caps.VulkanMemoryModelDeviceScope = true;
      caps.CooperativeMatrixKHR = true;
      caps.ComputeDerivativeGroupQuadsKHR = true;
      caps.ComputeDerivativeGroupLinearKHR = true;

      struct spirv_to_nir_options spv_opts;
      memset(&spv_opts, 0, sizeof(spv_opts));
      spv_opts.environment = NIR_SPIRV_VULKAN;
      spv_opts.create_library = false;
      spv_opts.capabilities = &caps;
      spv_opts.group_non_uniform_subgroup_size = (uint8_t)req_simd;
      spv_opts.ubo_addr_format = nir_address_format_32bit_index_offset;
      spv_opts.ssbo_addr_format = nir_address_format_64bit_global_32bit_offset;
      spv_opts.phys_ssbo_addr_format = nir_address_format_64bit_global;
      spv_opts.push_const_addr_format = nir_address_format_32bit_offset;
      spv_opts.shared_addr_format = nir_address_format_32bit_offset;
      spv_opts.min_ubo_alignment = 32;
      spv_opts.min_ssbo_alignment = 4;

      nir_shader *nir = spirv_to_nir((const uint32_t *)spv_bytes, spv_len / 4,
                                     NULL, MESA_SHADER_COMPUTE, "main",
                                     &spv_opts, &compiler->nir_options[MESA_SHADER_COMPUTE]);
      free(spv_bytes);
      if (!nir) {
         fprintf(stderr, "ERROR: spirv_to_nir failed for %s\n", name);
         return 1;
      }

      /* Lock subgroup size to requested SIMD16/SIMD32 before cmat lowering. */
      nir->info.api_subgroup_size = (uint8_t)req_simd;
      nir->info.min_subgroup_size = (uint8_t)req_simd;
      nir->info.max_subgroup_size = (uint8_t)req_simd;

      /* Canonical Mesa Vulkan SPIR-V -> NIR cleanup (matches vk_nir.c): lower local
       * initializers + returns BEFORE inlining, then promote function-temp arrays to SSA. */
      NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
      NIR_PASS(_, nir, nir_lower_returns);
      NIR_PASS(_, nir, nir_inline_functions);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_deref);
      nir_remove_non_entrypoints(nir);
      NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);
      NIR_PASS(_, nir, nir_split_var_copies);
      NIR_PASS(_, nir, nir_split_per_member_structs);

      NIR_PASS(_, nir, nir_lower_system_values);
      {
         nir_lower_compute_system_values_options csv = {
            .has_base_workgroup_id = false,
            .lower_cs_local_id_to_index = false,
         };
         NIR_PASS(_, nir, nir_lower_compute_system_values, &csv);
      }

      if (nir->info.cs.has_cooperative_matrix) {
         NIR_PASS(_, nir, brw_nir_lower_cmat, nir->info.api_subgroup_size);
         NIR_PASS(_, nir, nir_opt_dce);
         NIR_PASS(_, nir, nir_inline_functions);
         nir_remove_non_entrypoints(nir);
      }

      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
      NIR_PASS(_, nir, nir_split_array_vars, nir_var_function_temp);
      NIR_PASS(_, nir, nir_opt_copy_prop_vars);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_function_temp, 64);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);

      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      NIR_PASS(_, nir, nir_lower_memory_model);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const, nir_address_format_32bit_offset);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global, nir_address_format_64bit_global);
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared, shared_var_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);

      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);

      struct push_lower_ctx pctx = { .max_end_bytes = 0 };
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_push_const_to_inline_ptr_instr,
               nir_metadata_control_flow, &pctx);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_base_workgroup_id_instr,
               nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_num_workgroups_to_inline_instr,
               nir_metadata_control_flow, NULL);

      struct brw_nir_compiler_opts nir_opts;
      memset(&nir_opts, 0, sizeof(nir_opts));
      brw_preprocess_nir(compiler, nir, &nir_opts);
      void *k_ctx = ralloc_context(NULL);
      struct brw_cs_prog_key key;
      memset(&key, 0, sizeof(key));
      struct brw_cs_prog_data prog_data;
      memset(&prog_data, 0, sizeof(prog_data));
      prog_data.base.push_sizes[0] = 32; /* 8 inline dwords */

      NIR_PASS(_, nir, brw_nir_lower_cs_intrinsics, compiler->devinfo, &prog_data);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      if (dump_nir) {
         nir_print_shader(nir, stderr);
      }

      struct genisa_stats stats[3];
      memset(stats, 0, sizeof(stats));

      struct brw_compile_params params;
      memset(&params, 0, sizeof(params));
      params.mem_ctx = k_ctx;
      params.nir = nir;
      params.key = &key.base;
      params.prog_data = &prog_data.base;
      params.stats = stats;

      const unsigned *code = brw_compile(compiler, &params);
      if (!code) {
         fprintf(stderr, "ERROR: brw_compile failed for %s: %s\n", name,
                 params.error_str ? params.error_str : "unknown");
         return 1;
      }

      unsigned simd_idx = req_simd / 16u; /* 1 = SIMD16, 2 = SIMD32 */
      if ((prog_data.prog_mask & (1u << simd_idx)) == 0) {
         fprintf(stderr, "ERROR: %s did not emit requested SIMD%u (prog_mask=0x%x)\n",
                 name, req_simd, prog_data.prog_mask);
         return 1;
      }
      bool spilled = (prog_data.base.total_scratch != 0) ||
                     ((prog_data.prog_spilled & (1u << simd_idx)) != 0);
      if (spilled && !allow_spill) {
         fprintf(stderr, "ERROR: %s violated Xe3 zero-spill invariant (scratch=%u prog_spilled=0x%x SIMD%u)\n",
                 name, prog_data.base.total_scratch, prog_data.prog_spilled, req_simd);
         return 1;
      }

      uint16_t grf_used = (uint16_t)prog_data.base.grf_used;
      if (grf_used == 0) grf_used = 128;
      uint8_t rpt = encode_xe3_rpt(grf_used);

      uint32_t prog_sz = prog_data.base.program_size;
      uint32_t aligned_sz = align_up32(prog_sz, 64u);
      kernels[k].name = strdup(name);
      kernels[k].code = calloc(1, aligned_sz);
      memcpy(kernels[k].code, code, prog_sz);

      struct xebin_kernel_entry *e = &kernels[k].entry;
      e->code_len = aligned_sz;
      e->prog_offset = prog_data.prog_offset[simd_idx];
      e->simd_size = (uint8_t)req_simd;
      e->prog_mask = (uint8_t)prog_data.prog_mask;
      e->prog_spilled = (uint8_t)prog_data.prog_spilled;
      e->uses_barrier = prog_data.uses_barrier ? 1u : 0u;
      e->generate_local_id = prog_data.generate_local_id;
      e->walk_order = (uint8_t)prog_data.walk_order;
      e->registers_per_thread = rpt;
      e->inline_dwords = 8;
      e->grf_used = grf_used;
      e->total_scratch = prog_data.base.total_scratch;
      e->total_shared = prog_data.base.total_shared;
      e->push_bytes = pctx.max_end_bytes;
      e->local_size[0] = prog_data.local_size[0];
      e->local_size[1] = prog_data.local_size[1];
      e->local_size[2] = prog_data.local_size[2];

      printf("  [xe_aot] %-22s SIMD%u grf=%3u (rpt=%u) slm=%5uB bar=%u local=(%u,%u,%u) ksp_off=0x%x size=%uB scratch=%u push=%uB\n",
             name, req_simd, grf_used, rpt, e->total_shared, e->uses_barrier,
             e->local_size[0], e->local_size[1], e->local_size[2],
             e->prog_offset, prog_sz, e->total_scratch, e->push_bytes);

      ralloc_free(k_ctx);
      ralloc_free(nir);
      free(spec);
   }

   /* Pack .xebin (XE00 v1) */
   uint32_t tbl_off = sizeof(struct xebin_header);
   uint32_t tbl_bytes = (uint32_t)n_kernels * sizeof(struct xebin_kernel_entry);
   uint32_t str_off = tbl_off + tbl_bytes;
   uint32_t str_cursor = 0;
   for (int k = 0; k < n_kernels; k++) {
      kernels[k].entry.name_off = str_cursor;
      kernels[k].entry.name_len = (uint32_t)strlen(kernels[k].name);
      str_cursor += kernels[k].entry.name_len + 1u;
   }
   uint32_t code_off = align_up32(str_off + str_cursor, 64u);
   uint32_t code_cursor = 0;
   for (int k = 0; k < n_kernels; k++) {
      kernels[k].entry.code_off = code_cursor;
      code_cursor += kernels[k].entry.code_len;
   }

   struct xebin_header hdr;
   memset(&hdr, 0, sizeof(hdr));
   memcpy(hdr.magic, "XE00BIN\0", 8);
   hdr.version = 1;
   hdr.ip_ver_major = 30;
   hdr.ip_ver_minor = 0;
   hdr.num_kernels = (uint32_t)n_kernels;
   hdr.mesa_hash_prefix = mesa_hash;
   hdr.device_hash = ((uint64_t)30 << 32) | pci_id;
   hdr.strtab_offset = str_off;
   hdr.strtab_bytes = str_cursor;
   hdr.code_offset = code_off;
   hdr.code_bytes = code_cursor;

   char tmp_path[4096];
   if (snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", out_path) >= (int)sizeof(tmp_path)) {
      fprintf(stderr, "ERROR: output path too long: %s\n", out_path);
      return 1;
   }
   FILE *out = fopen(tmp_path, "wb");
   if (!out) {
      fprintf(stderr, "ERROR: cannot write %s: %s\n", tmp_path, strerror(errno));
      return 1;
   }
   bool write_ok = (fwrite(&hdr, 1, sizeof(hdr), out) == sizeof(hdr));
   for (int k = 0; write_ok && k < n_kernels; k++)
      write_ok = (fwrite(&kernels[k].entry, 1, sizeof(struct xebin_kernel_entry), out) == sizeof(struct xebin_kernel_entry));
   for (int k = 0; write_ok && k < n_kernels; k++)
      write_ok = (fwrite(kernels[k].name, 1, kernels[k].entry.name_len + 1u, out) == kernels[k].entry.name_len + 1u);
   uint32_t cur_pos = str_off + str_cursor;
   while (write_ok && cur_pos < code_off) {
      write_ok = (fputc(0, out) != EOF);
      cur_pos++;
   }
   for (int k = 0; write_ok && k < n_kernels; k++)
      write_ok = (fwrite(kernels[k].code, 1, kernels[k].entry.code_len, out) == kernels[k].entry.code_len);
   if (fclose(out) != 0) write_ok = false;
   if (!write_ok) {
      fprintf(stderr, "ERROR: failed writing %s: %s\n", tmp_path, strerror(errno));
      remove(tmp_path);
      return 1;
   }
   if (rename(tmp_path, out_path) != 0) {
      fprintf(stderr, "ERROR: cannot rename %s -> %s: %s\n", tmp_path, out_path, strerror(errno));
      remove(tmp_path);
      return 1;
   }

   printf("Wrote %s (%u kernels, %u bytes total)\n", out_path, hdr.num_kernels, code_off + code_cursor);

   for (int k = 0; k < n_kernels; k++) {
      free(kernels[k].name);
      free(kernels[k].code);
   }
   free(kernels);
   ralloc_free(top_ctx);
   glsl_type_singleton_decref();
   return 0;
}
