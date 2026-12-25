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

/* pipeline constants over the fake driver: CUDA has none, so the kernel is
 * compiled again with the values, which its text then has */

#include "group_test.h"

typedef struct Words {
  uint32_t count;
  int32_t  byte;
  uint32_t ushort;
  uint32_t half; /* as a float */
  uint32_t number;
  uint64_t wide;
  uint64_t real;
} Words;

static const Words kDefaults = {
  3u, -7, 60000u, 0x3fc00000u, 0x40200000u, (uint64_t)-5000000000ll, 0x3fb999999999999aull
};

static const Words kGiven = {
  77u, -100, 50001u, 0x3eaaa000u, 0xc0e80000u, 0x123456789abcdef0ull, 0x3fd3333333333333ull
};

static bool
hasWord(uint32_t word) {
  char text[32];

  snprintf(text, sizeof(text), ", %u;", word);

  return fakeCudaLoaded(text);
}

static bool
hasWords(const Words *words) {
  CHECK(hasWord(words->count));
  CHECK(hasWord((uint32_t)words->byte));
  CHECK(hasWord(words->ushort));
  CHECK(hasWord(words->half));
  CHECK(hasWord(words->number));
  CHECK(hasWord((uint32_t)words->wide));
  CHECK(hasWord((uint32_t)(words->wide >> 32)));
  CHECK(hasWord((uint32_t)words->real));
  CHECK(hasWord((uint32_t)(words->real >> 32)));

  return true;
}

static bool
checkConstants(const char *artifact) {
  GPUConstant values[] = {
    {{.f64 = 0.3},                   6u, GPU_CONSTANT_F64},
    {{.u32 = 77u},                   0u, GPU_CONSTANT_U32},
    {{.i8  = -100},                  1u, GPU_CONSTANT_I8 },
    {{.u16 = 50001u},                2u, GPU_CONSTANT_U16},
    {{.f16 = 0x3555u},               3u, GPU_CONSTANT_F16},
    {{.f32 = -7.25f},                4u, GPU_CONSTANT_F32},
    {{.i64 = 0x123456789abcdef0ll},  5u, GPU_CONSTANT_I64}
  };
  GPUComputePipelineCreateInfo info      = {0};
  GPUPipelineConstants         constants = {0};
  GPUComputePipeline          *pipeline;
  GroupTest                    test;
  FakeTopology                 topology;

  fakeTopologySwitch(&topology, 1u, 0u);
  CHECK(groupTestCreate(&test, &topology, artifact, "valued"));
  CHECK(hasWords(&kDefaults));

  constants.chain.sType      = GPU_STRUCTURE_TYPE_PIPELINE_CONSTANTS;
  constants.chain.structSize = sizeof(constants);
  constants.pConstants       = values;
  constants.constantCount    = (uint32_t)GPU_ARRAY_LEN(values);

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.chain.pNext      = &constants;
  info.library          = test.devices[0].library;
  info.layout           = test.devices[0].layout->pipelineLayout;
  info.entryPoint       = "valued";

  pipeline = NULL;
  CHECK(GPUCreateComputePipeline(test.devices[0].device, &info, &pipeline) == GPU_OK);
  CHECK(hasWords(&kGiven));
  GPUDestroyComputePipeline(pipeline);

  /* some of them: the others stay as they were compiled */

  constants.pConstants    = &values[1];
  constants.constantCount = 1u;
  pipeline                = NULL;
  CHECK(GPUCreateComputePipeline(test.devices[0].device, &info, &pipeline) == GPU_OK);
  CHECK(hasWord(kGiven.count) && !hasWord(kDefaults.count));
  CHECK(hasWord((uint32_t)kDefaults.byte) && hasWord((uint32_t)kDefaults.real));
  GPUDestroyComputePipeline(pipeline);

  /* another type than the constant's */

  values[1].type = GPU_CONSTANT_I32;
  pipeline       = NULL;
  CHECK(GPUCreateComputePipeline(test.devices[0].device, &info, &pipeline) == GPU_ERROR_INVALID_ARGUMENT && !pipeline);

  CHECK(groupTestDestroy(&test));

  return true;
}

int
main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s constants.us\n", argv[0]);
    return EXIT_FAILURE;
  }

  if (!checkConstants(argv[1]))
    return EXIT_FAILURE;

  puts("constants ok");

  return EXIT_SUCCESS;
}
