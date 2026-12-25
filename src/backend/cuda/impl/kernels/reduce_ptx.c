/*
 * Copyright (C) 2026 Recep Aslantas
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* writes reduce_ptx.inc: the PTX USL makes of reduce.usl and exchange.usl, for
 * each element type and operation. PTX of the first devices that can run it:
 * the driver compiles it for the one that is there. exchange.usl's needs a
 * driver that knows PTX 8.4, for loads and stores of 16 bytes at once.
 *
 *   gpu-cuda-reduce-ptx reduce.us exchange.us reduce_ptx.inc
 */

#include <us/us.h>
#include <us/compiler.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  REDUCE_LINE_LENGTH    = 112,
  REDUCE_ARTIFACT_COUNT = 2,
  REDUCE_EXCHANGE       = 1 /* the second artifact */
};

typedef struct ReduceKernel {
  const char *entry;
  const char *name;
  const char *symbol;
  uint32_t    op;
  uint32_t    artifact;
  bool        bfloat;
} ReduceKernel;

static const ReduceKernel reduceKernels[] = {
  {"reduce_f32",   "sum_f32",           "cuda__sumF32",          0u, 0u, false},
  {"reduce_f16",   "sum_f16",           "cuda__sumF16",          0u, 0u, false},
  {"reduce_bf16",  "sum_bf16",          "cuda__sumBF16",         0u, 0u, true},
  {"reduce_u32",   "sum_u32",           "cuda__sumU32",          0u, 0u, false},
  {"reduce_f32",   "min_f32",           "cuda__minF32",          1u, 0u, false},
  {"reduce_i32",   "min_i32",           "cuda__minI32",          1u, 0u, false},
  {"reduce_u32",   "min_u32",           "cuda__minU32",          1u, 0u, false},
  {"reduce_f32",   "max_f32",           "cuda__maxF32",          2u, 0u, false},
  {"reduce_i32",   "max_i32",           "cuda__maxI32",          2u, 0u, false},
  {"reduce_u32",   "max_u32",           "cuda__maxU32",          2u, 0u, false},
  {"exchange_f32", "exchange_sum_f32",  "cuda__exchangeSumF32",  0u, 1u, false},
  {"exchange_16",  "exchange_sum_f16",  "cuda__exchangeSumF16",  0u, 1u, false},
  {"exchange_16",  "exchange_sum_bf16", "cuda__exchangeSumBF16", 0u, 1u, true},
  {"exchange_u32", "exchange_sum_u32",  "cuda__exchangeSumU32",  0u, 1u, false},
  {"exchange_f32", "exchange_min_f32",  "cuda__exchangeMinF32",  1u, 1u, false},
  {"exchange_i32", "exchange_min_i32",  "cuda__exchangeMinI32",  1u, 1u, false},
  {"exchange_u32", "exchange_min_u32",  "cuda__exchangeMinU32",  1u, 1u, false},
  {"exchange_f32", "exchange_max_f32",  "cuda__exchangeMaxF32",  2u, 1u, false},
  {"exchange_i32", "exchange_max_i32",  "cuda__exchangeMaxI32",  2u, 1u, false},
  {"exchange_u32", "exchange_max_u32",  "cuda__exchangeMaxU32",  2u, 1u, false}
};

static void*
reduceRead(const char *path, size_t *outSize) {
  FILE *file;
  void *data;
  long  size;

  if (!(file = fopen(path, "rb")))
    return NULL;

  data = NULL;

  if (fseek(file, 0, SEEK_END) == 0 && (size = ftell(file)) > 0 && fseek(file, 0, SEEK_SET) == 0
      && (data = malloc((size_t)size)) && fread(data, 1u, (size_t)size, file) == (size_t)size) {
    *outSize = (size_t)size;
  } else {
    free(data);
    data = NULL;
  }

  fclose(file);

  return data;
}

/* the entry under the kernel's own name, as many lines to a line as fit */
static bool
reduceWrite(FILE *output, const ReduceKernel *kernel, const char *ptx, size_t size) {
  const char *end;
  const char *line;
  const char *next;
  const char *entry;
  size_t      column;
  size_t      length;

  end    = ptx + size;
  entry  = strstr(ptx, kernel->entry);
  column = 0u;
  fprintf(output, "\nstatic const char %s[] =\n  \"", kernel->symbol);

  for (line = ptx; line < end && *line; line = next < end ? next + 1 : end) {
    if (!(next = memchr(line, '\n', (size_t)(end - line))))
      next = end;

    while (line < next && *line == ' ') {
      line++;
    }

    if ((length = (size_t)(next - line)) == 0u)
      continue;

    if (column + length + 1u > REDUCE_LINE_LENGTH) {
      fputs(" \"\n  \"", output);
      column = 0u;
    } else if (column > 0u) {
      fputc(' ', output);
      column++;
    }

    if (entry >= line && entry < next) {
      fprintf(output, "%.*s%s", (int)(entry - line), line, kernel->name);
      line = entry + strlen(kernel->entry);
    }

    fprintf(output, "%.*s", (int)(next - line), line);
    column += length;
  }

  fputs("\";\n", output);

  return ferror(output) == 0;
}

int
main(int argc, char **argv) {
  USCompileInput        input  = {0};
  USCompileOutput       result = {0};
  USLCapabilityAtomDesc atoms[2];
  USLCompileOptions     options;
  USLTargetSpec         targets[REDUCE_ARTIFACT_COUNT];
  USConstant            constants[2] = {0};
  FILE                 *output;
  void                 *artifacts[REDUCE_ARTIFACT_COUNT] = {0};
  size_t                sizes[REDUCE_ARTIFACT_COUNT];
  uint32_t              floatModes[REDUCE_ARTIFACT_COUNT];
  uint32_t              flags;
  uint32_t              i;
  bool                  ok;

  ok = argc == REDUCE_ARTIFACT_COUNT + 2;

  for (i = 0u; i < REDUCE_ARTIFACT_COUNT && ok; i++) {
    ok = (artifacts[i] = reduceRead(argv[i + 1u], &sizes[i]))
         && us_artifact_float_mode(artifacts[i], sizes[i], &floatModes[i]) == USLOk;
  }

  for (i = 0u; i < REDUCE_ARTIFACT_COUNT && ok; i++) {
    ok = us_target_init(&targets[i], USL_BACKEND_PTX, USL_TARGET_PROFILE_NONE) == USLOk;
  }

  if (!ok || us_cap_atom_text(&atoms[0], "ptx_8_4") != USLOk || us_cap_atom_text(&atoms[1], "sm_70") != USLOk
      || us_target_extra_atoms(&targets[REDUCE_EXCHANGE], atoms, 2u) != USLOk
      || us_compile_options_default(&options) != USLOk || !(output = fopen(argv[REDUCE_ARTIFACT_COUNT + 1], "wb"))) {
    fprintf(stderr, "usage: %s reduce.us exchange.us reduce_ptx.inc\n", argv[0]);
    free(artifacts[1]);
    free(artifacts[0]);
    return 2;
  }

  flags                = options.flags;
  constants[0].id      = 0u;
  constants[0].type    = USL_RUNTIME_TYPE_U32;
  constants[1].id      = 1u;
  constants[1].type    = USL_RUNTIME_TYPE_BOOL;
  input.abi_version    = US_COMPILE_INPUT_VERSION;
  input.flags          = US_COMPILE_INPUT_FLAG_DISABLE_DISK_CACHE;
  input.options        = &options;
  input.constants      = constants;
  input.constant_count = 2u;
  ok                   = fputs("/* made from reduce.usl and exchange.usl by reduce_ptx.c */\n", output) >= 0;

  for (i = 0u; i < sizeof(reduceKernels) / sizeof(reduceKernels[0]) && ok; i++) {
    constants[0].value.u32     = reduceKernels[i].op;
    constants[1].value.boolean = reduceKernels[i].bfloat;
    input.entry_point_names    = &reduceKernels[i].entry;
    input.entry_point_count    = 1u;
    input.target               = &targets[reduceKernels[i].artifact];
    input.artifact             = artifacts[reduceKernels[i].artifact];
    input.artifact_size        = sizes[reduceKernels[i].artifact];
    options.flags              = flags | floatModes[reduceKernels[i].artifact];

    if ((ok = us_compile(&input, &result) == USLOk)) {
      ok = reduceWrite(output, &reduceKernels[i], result.backend_data, result.backend_size);
    } else {
      fprintf(stderr, "%s: %s\n", reduceKernels[i].name, us_compile_diagnostics());
    }

    us_free_compile_output(&result);
    memset(&result, 0, sizeof(result));
  }

  ok = fclose(output) == 0 && ok;
  free(artifacts[1]);
  free(artifacts[0]);

  return ok ? 0 : 1;
}
