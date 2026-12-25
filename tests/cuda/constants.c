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
 * compiled again with the values, which its text then has, and launched */

#include "group_test.h"

enum {
  VALUE_COUNT = 1024u,
  BLOCK_SIZE  = 64u
};

typedef struct Push {
  uint32_t offset;
  uint32_t count;
  float    factor;
} Push;

/* constants.usl's, and how PTX writes the one that a product takes */
typedef struct ConstantCase {
  const char *text;
  float       factor;
  uint32_t    shift;
  bool        biased;
  uint32_t    count; /* set by the pipeline, the others are the kernel's own */
} ConstantCase;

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

static uint32_t gWrong;

static const ConstantCase *gCase; /* the next launch's */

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

static uint32_t
countText(const char *text, const char *part) {
  uint32_t count;

  for (count = 0u; (text = strstr(text, part)); text += strlen(part)) {
    count++;
  }

  return count;
}

/* the parameters are the same whatever the constants leave in use */
static void
launchedDescribe(FakeCall *call) {
  uint32_t i;

  if (call->paramCount != 4u)
    return;

  call->accessCount = 3u;

  for (i = 0u; i < 3u; i++) {
    call->accesses[i] = (FakeAccess){
      .address = *(const uint64_t *)call->params[i],
      .size    = VALUE_COUNT * sizeof(float),
      .write   = i == 0u
    };
  }
}

/* the kernel that was loaded is the one with the pipeline's constants, and does what they say */
static void
launchedRun(FakeCall *call) {
  const Push  *push;
  const float *values;
  const float *biases;
  float       *output;
  uint32_t     i;

  if (call->paramCount != 4u) {
    gWrong++;
    return;
  }

  push    = call->params[3];
  output  = (float *)(uintptr_t)call->accesses[0].address;
  values  = (const float *)(uintptr_t)call->accesses[1].address;
  biases  = (const float *)(uintptr_t)call->accesses[2].address;
  gWrong += countText(call->text, gCase->text) != 1u
            || countText(call->text, "ld.global") != (gCase->biased ? 2u : 1u);

  for (i = push->offset; i < push->offset + push->count; i++) {
    output[i] = values[i ^ gCase->shift] * gCase->factor * push->factor + (gCase->biased ? biases[i] : 0.0f);
  }

  gCase++;
}

/* pipelines of one kernel with other constants, in one pass, beside the one without any */
static bool
checkLaunched(const char *artifact) {
  static const ConstantCase cases[] = {
    {"0f40200000", 2.5f, 3u, false, 0u},
    {"0f40f00000", 7.5f, 3u, false, 1u},
    {"0f40f00000", 7.5f, 64u, false, 2u},
    {"0fbf000000", -0.5f, 1u, true, 3u}
  };
  enum { CASES = sizeof(cases) / sizeof(cases[0]) };

  GPUBindGroupCreateInfo groupInfo    = {0};
  GPUBindGroupEntry      entries[3]   = {0};
  GPUQueueSubmitInfo     submitInfo   = {0};
  GPUConstant            constants[3] = {0};
  FakeTopology           topology;
  GroupTest              test;
  Push                   push;
  float                  values[VALUE_COUNT];
  float                  expected[VALUE_COUNT];
  GPUComputePipeline    *pipelines[CASES];
  GPUBuffer             *buffers[3];
  GroupDevice           *device;
  GPUComputePassEncoder *pass;
  GPUCommandBuffer      *cmdb;
  GPUBindGroup          *group;
  const ConstantCase    *info;
  uint32_t               i;

  fakeTopologySwitch(&topology, 1u, 0u);
  CHECK(groupTestCreate(&test, &topology, artifact, "launched"));
  device = &test.devices[0];

  for (i = 0u; i < 3u; i++) {
    CHECK(buffers[i] = groupTestBuffer(&test, 0u, sizeof(values), GPU_BUFFER_USAGE_STORAGE));
    entries[i].binding       = i;
    entries[i].bindingType   = i == 0u ? GPU_BINDING_STORAGE_BUFFER : GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
    entries[i].buffer.buffer = buffers[i];
    entries[i].buffer.size   = sizeof(values);
  }

  push.count = VALUE_COUNT / CASES;

  for (i = 0u; i < VALUE_COUNT; i++) {
    info        = &cases[i / push.count];
    values[i]   = (float)i;
    expected[i] = (float)(i ^ info->shift) * info->factor * 2.0f + (info->biased ? (float)i : 0.0f);
  }

  CHECK(groupTestWrite(&test, 0u, buffers[1], values, sizeof(values)));
  CHECK(groupTestWrite(&test, 0u, buffers[2], values, sizeof(values)));

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = device->layout->bindGroupLayouts[0];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = 3u;
  CHECK(GPUCreateBindGroup(device->device, &groupInfo, &group) == GPU_OK);

  pipelines[0]      = device->pipeline;
  constants[0].id   = 8u;
  constants[0].type = GPU_CONSTANT_F32;
  constants[1].id   = 9u;
  constants[1].type = GPU_CONSTANT_U32;
  constants[2].id   = 10u;
  constants[2].type = GPU_CONSTANT_BOOL;

  for (i = 1u; i < CASES; i++) {
    constants[0].value.f32     = cases[i].factor;
    constants[1].value.u32     = cases[i].shift;
    constants[2].value.boolean = cases[i].biased;
    CHECK(groupTestPipeline(device, "launched", constants, cases[i].count, &pipelines[i]) == GPU_OK);
  }

  CHECK(GPUAcquireCommandBuffer(device->queues[0], "launched", &cmdb) == GPU_OK);
  CHECK(pass = GPUBeginComputePass(cmdb, "launched"));
  push.factor = 2.0f;

  for (i = 0u; i < CASES; i++) {
    push.offset = i * push.count;
    GPUBindComputePipeline(pass, pipelines[i]);
    GPUBindComputeGroup(pass, 0u, group, 0u, NULL);
    GPUSetComputePushConstants(pass, 0u, sizeof(push), &push);
    GPUDispatch(pass, push.count / BLOCK_SIZE, 1u, 1u);
  }

  GPUEndComputePass(pass);

  gCase                         = cases;
  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.ppCommandBuffers   = &cmdb;
  submitInfo.commandBufferCount = 1u;
  CHECK(GPUQueueSubmit(device->queues[0], &submitInfo) == GPU_OK);
  CHECK(groupTestWait(&test));
  CHECK(gWrong == 0u && gCase == cases + CASES);
  CHECK(groupTestRead(&test, 0u, buffers[0], values, sizeof(values)));
  CHECK(memcmp(values, expected, sizeof(values)) == 0);

  for (i = 1u; i < CASES; i++) {
    GPUDestroyComputePipeline(pipelines[i]);
  }

  /* one that the kernel doesn't have, or has as something else */
  constants[1].id = 7u;
  CHECK(groupTestPipeline(device, "launched", constants, 2u, &pipelines[1]) == GPU_ERROR_INVALID_ARGUMENT);
  constants[1].id   = 9u;
  constants[1].type = GPU_CONSTANT_I32;
  CHECK(groupTestPipeline(device, "launched", constants, 2u, &pipelines[1]) == GPU_ERROR_INVALID_ARGUMENT);

  GPUDestroyBindGroup(group);

  for (i = 0u; i < 3u; i++) {
    GPUDestroyBuffer(buffers[i]);
  }

  return groupTestDestroy(&test);
}

int
main(int argc, char **argv) {
  static const FakeKernel kernel = {.name = "launched", .describe = launchedDescribe, .run = launchedRun};

  if (argc != 2) {
    fprintf(stderr, "usage: %s constants.us\n", argv[0]);
    return EXIT_FAILURE;
  }

  fakeCudaAddKernel(&kernel);

  if (!checkConstants(argv[1]))
    return EXIT_FAILURE;

  puts("constants ok");

  if (!checkLaunched(argv[1]))
    return EXIT_FAILURE;

  puts("launches ok");

  return EXIT_SUCCESS;
}
