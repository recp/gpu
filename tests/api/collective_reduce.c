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

/* the reduction kernels of collectives (src/backend/cuda/impl/kernels) on
 * a Metal device: every type and operation, 1 to 8 sources and
 * targets, lengths that end inside a thread's four elements, a target that is
 * a source, and the bfloats' own rounding */

#include "test.h"

#include <math.h>

enum {
  RANGE_BYTES  = 8192,
  RANGE_COUNT  = 17, /* 8 sources, 8 targets, and one no kernel may touch */
  SOURCE_COUNT = 8,
  MAX_COUNT    = 1027
};

/* in the order of their artifacts */
typedef enum Type {
  TYPE_F32   = 0,
  TYPE_F16   = 1,
  TYPE_BF16  = 2,
  TYPE_I32   = 3,
  TYPE_U32   = 4,
  TYPE_COUNT = 5
} Type;

typedef struct Push {
  uint32_t count;
  uint32_t sources;
  uint32_t targets;
  float    scale;
} Push;

typedef struct Kernel {
  const char *entry;
  Type        type;
  uint32_t    op; /* sum, min, max */
} Kernel;

static const Kernel kernels[] = {
  {"reduce_f32",  TYPE_F32,  0u},
  {"reduce_f16",  TYPE_F16,  0u},
  {"reduce_bf16", TYPE_BF16, 0u},
  {"reduce_u32",  TYPE_U32,  0u},
  {"reduce_f32",  TYPE_F32,  1u},
  {"reduce_i32",  TYPE_I32,  1u},
  {"reduce_u32",  TYPE_U32,  1u},
  {"reduce_f32",  TYPE_F32,  2u},
  {"reduce_i32",  TYPE_I32,  2u},
  {"reduce_u32",  TYPE_U32,  2u}
};

#define REQUIRE(condition)                                                    \
  do {                                                                        \
    if (!(condition)) {                                                       \
      fprintf(stderr, "collective reduce:%d: %s\n", __LINE__, #condition);    \
      goto cleanup;                                                           \
    }                                                                         \
  } while (0)

static uint32_t randomState = 12345u;

static uint32_t
randomNext(void) {
  randomState = randomState * 1664525u + 1013904223u;
  return randomState >> 8u;
}

static uint32_t
typeSize(Type type) {
  return type == TYPE_F16 || type == TYPE_BF16 ? 2u : 4u;
}

static float
floatOf(uint32_t bits) {
  float value;

  memcpy(&value, &bits, sizeof(value));
  return value;
}

static uint32_t
bitsOf(float value) {
  uint32_t bits;

  memcpy(&bits, &value, sizeof(bits));
  return bits;
}

/* normal halves only, as the values here are */
static uint32_t
halfOf(float value) {
  uint32_t bits;
  uint32_t rounded;

  bits    = bitsOf(value);
  rounded = (bits & 0x7fffffffu) - (112u << 23u);
  rounded = (rounded + 0xfffu + (rounded >> 13u & 1u)) >> 13u;

  return (bits >> 16u & 0x8000u) | (value == 0.0f ? 0u : rounded);
}

static uint32_t
load(Type type, const uint8_t *data, uint32_t index) {
  uint32_t bits;
  uint16_t half;

  if (typeSize(type) == 4u) {
    memcpy(&bits, data + index * 4u, sizeof(bits));
    return bits;
  }

  memcpy(&half, data + index * 2u, sizeof(half));

  return half;
}

static float
number(Type type, uint32_t bits) {
  if (type == TYPE_F16)
    return floatOf((bits & 0x7fffu) == 0u ? bits << 16u
                                          : (bits & 0x8000u) << 16u | (((bits & 0x7fffu) << 13u) + (112u << 23u)));

  return floatOf(type == TYPE_BF16 ? bits << 16u : bits);
}

/* sums in pairs, the way the kernel does, so the rounding is the same */
static float
sum(const float *values, uint32_t count) {
  volatile float result; /* no fusing, no wider one */

  if (count == 1u)
    return values[0];

  result = sum(values, (count + 1u) / 2u) + sum(values + (count + 1u) / 2u, count / 2u);

  return result;
}

static uint32_t
expected(const Kernel *kernel, const Push *push, uint8_t sources[][RANGE_BYTES], uint32_t index) {
  float          values[SOURCE_COUNT];
  volatile float scaled;
  uint32_t       bits;
  uint32_t       next;
  uint32_t       i;
  bool           less;

  bits = load(kernel->type, sources[0], index);

  for (i = 0u; i < push->sources; i++) {
    next      = load(kernel->type, sources[i], index);
    values[i] = number(kernel->type, next);

    if (i == 0u)
      continue;

    less = kernel->type == TYPE_I32   ? (int32_t)next < (int32_t)bits
           : kernel->type == TYPE_U32 ? next < bits : values[i] < floatOf(bits);
    bits = kernel->op == 0u ? bits + next : (kernel->op == 1u) == less ? next : bits;
  }

  if (kernel->op != 0u || kernel->type == TYPE_U32)
    return bits;

  scaled = sum(values, push->sources) * push->scale;
  bits   = bitsOf(scaled);

  switch (kernel->type) {
    case TYPE_F16:  return halfOf(scaled);
    case TYPE_BF16: return (bits & 0x7fffffffu) > 0x7f800000u ? 0x7fc0u : (bits + 0x7fffu + (bits >> 16u & 1u)) >> 16u;
    default:        return bits;
  }
}

/* floats of a few magnitudes, so that sums round; any integer */
static void
fill(Type type, uint8_t *data) {
  float    value;
  uint32_t bits;
  uint16_t half;
  uint32_t i;

  for (i = 0u; i < RANGE_BYTES / typeSize(type); i++) {
    bits  = randomNext() << 12u ^ randomNext();
    value = ldexpf((float)((int32_t)(bits & 0xffffu) - 0x8000) + 0.5f, (int)(randomNext() % 4u) - 12);

    /* two infinities apart make a NaN, which has to stay one */
    if (type == TYPE_BF16 && bits >> 24u == 7u)
      value = bits & 1u ? INFINITY : -INFINITY;

    bits = type == TYPE_F32 ? bitsOf(value) : type == TYPE_F16 ? halfOf(value)
           : type == TYPE_BF16 ? bitsOf(value) >> 16u : bits;

    if (typeSize(type) == 4u) {
      memcpy(data + i * 4u, &bits, sizeof(bits));
    } else {
      half = (uint16_t)bits;
      memcpy(data + i * 2u, &half, sizeof(half));
    }
  }
}

typedef struct Reduce {
  GPUDevice        *device;
  GPUQueue         *queue;
  GPUShaderLibrary *libraries[TYPE_COUNT];
  GPUShaderLayout  *layouts[TYPE_COUNT];
  GPUBuffer        *buffer;
  uint8_t           sources[SOURCE_COUNT][RANGE_BYTES];
  uint8_t           before[RANGE_COUNT * RANGE_BYTES];
  uint8_t           after[RANGE_COUNT * RANGE_BYTES];
} Reduce;

/* inPlace: the first target is the last source */
static bool
runCase(Reduce *reduce, const Kernel *kernel, GPUComputePipeline *pipeline, const Push *push, bool inPlace) {
  GPUBindGroupCreateInfo info                         = {0};
  GPUBindGroupEntry      entries[SOURCE_COUNT * 2u]   = {{0}};
  GPUQueueSubmitInfo     submit                       = {0};
  GPUComputePassEncoder *pass;
  GPUCommandBuffer      *cmdb;
  GPUBindGroup          *group;
  uint32_t               places[SOURCE_COUNT * 2u];
  uint32_t               size;
  uint32_t               got;
  uint32_t               want;
  uint32_t               i;
  uint32_t               j;
  bool                   ok;

  ok    = false;
  group = NULL;
  size  = typeSize(kernel->type);

  /* what the kernel doesn't use is bound to its first ones all the same */
  for (i = 0u; i < SOURCE_COUNT * 2u; i++) {
    places[i] = i < SOURCE_COUNT ? (i < push->sources ? i : 0u)
                                 : SOURCE_COUNT + (i - SOURCE_COUNT < push->targets ? i - SOURCE_COUNT : 0u);

    if (inPlace && places[i] == SOURCE_COUNT)
      places[i] = push->sources - 1u;

    entries[i].binding       = i;
    entries[i].bindingType   = i < SOURCE_COUNT ? GPU_BINDING_READ_ONLY_STORAGE_BUFFER : GPU_BINDING_STORAGE_BUFFER;
    entries[i].buffer.buffer = reduce->buffer;
    entries[i].buffer.offset = (uint64_t)places[i] * RANGE_BYTES;
    entries[i].buffer.size   = RANGE_BYTES;
  }

  info.chain.sType          = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  info.chain.structSize     = sizeof(info);
  info.layout               = reduce->layouts[kernel->type]->bindGroupLayouts[0];
  info.pEntries             = entries;
  info.entryCount           = SOURCE_COUNT * 2u;
  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.ppCommandBuffers   = &cmdb;
  submit.commandBufferCount = 1u;

  memset(reduce->before, 0xcd, sizeof(reduce->before));

  for (i = 0u; i < push->sources; i++) {
    fill(kernel->type, reduce->sources[i]);
    memcpy(reduce->before + i * RANGE_BYTES, reduce->sources[i], RANGE_BYTES);
  }

  REQUIRE(GPUQueueWriteBuffer(reduce->queue, reduce->buffer, 0u, reduce->before, sizeof(reduce->before)) == GPU_OK);
  REQUIRE(GPUCreateBindGroup(reduce->device, &info, &group) == GPU_OK);
  REQUIRE(GPUAcquireCommandBuffer(reduce->queue, "reduce", &cmdb) == GPU_OK);
  REQUIRE(pass = GPUBeginComputePass(cmdb, "reduce"));
  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 0u, group, 0u, NULL);
  GPUSetComputePushConstants(pass, 0u, sizeof(*push), push);
  GPUDispatch(pass, (push->count + 1023u) / 1024u, 1u, 1u);
  GPUEndComputePass(pass);
  REQUIRE(GPUQueueSubmit(reduce->queue, &submit) == GPU_OK);
  REQUIRE(GPUQueueWaitIdle(reduce->queue) == GPU_OK);
  REQUIRE(GPUQueueReadBuffer(reduce->queue, reduce->buffer, 0u, reduce->after, sizeof(reduce->after)) == GPU_OK);

  for (i = 0u; i < push->targets; i++) {
    for (j = 0u; j < push->count; j++) {
      got  = load(kernel->type, reduce->after + places[SOURCE_COUNT + i] * RANGE_BYTES, j);
      want = expected(kernel, push, reduce->sources, j);

      if (got != want) {
        fprintf(stderr,
                "%s op %u, %u to %u, %u elements: %x at %u of target %u, not %x\n",
                kernel->entry,
                kernel->op,
                push->sources,
                push->targets,
                push->count,
                got,
                j,
                i,
                want);
        goto cleanup;
      }
    }

    memcpy(reduce->before + places[SOURCE_COUNT + i] * RANGE_BYTES,
           reduce->after + places[SOURCE_COUNT + i] * RANGE_BYTES,
           push->count * size);
  }

  /* and nothing else was written */
  REQUIRE(memcmp(reduce->before, reduce->after, sizeof(reduce->before)) == 0);
  ok = true;

cleanup:
  GPUDestroyBindGroup(group);
  return ok;
}

static bool
runKernel(Reduce *reduce, const Kernel *kernel, uint32_t *caseCount) {
  static const float           scales[]  = {1.0f, 0.5f, 1.0f / 3.0f, 1.0f / 7.0f};
  GPUComputePipelineCreateInfo info      = {0};
  GPUPipelineConstants         constants = {0};
  GPUConstant                  values[2] = {{0}};
  GPUComputePipeline          *pipeline;
  Push                         push;
  uint32_t                     i;
  bool                         ok;

  values[0].value.u32        = kernel->op;
  values[0].id               = 0u;
  values[0].type             = GPU_CONSTANT_U32;
  values[1].value.boolean    = kernel->type == TYPE_BF16;
  values[1].id               = 1u;
  values[1].type             = GPU_CONSTANT_BOOL;
  constants.chain.sType      = GPU_STRUCTURE_TYPE_PIPELINE_CONSTANTS;
  constants.chain.structSize = sizeof(constants);
  constants.pConstants       = values;
  constants.constantCount    = 2u;
  info.chain.sType           = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize      = sizeof(info);
  info.chain.pNext           = &constants;
  info.library               = reduce->libraries[kernel->type];
  info.layout                = reduce->layouts[kernel->type]->pipelineLayout;
  info.entryPoint            = kernel->entry;

  if (GPUCreateComputePipeline(reduce->device, &info, &pipeline) != GPU_OK) {
    fprintf(stderr, "no pipeline of %s\n", kernel->entry);
    return false;
  }

  ok = true;

  for (i = 0u; i < 24u && ok; i++) {
    push.sources = i % 8u + 1u;
    push.targets = (i * 5u + 2u) % 8u + 1u;
    push.count   = i < 8u ? i + 1u : i < 16u ? 1020u + i % 8u : randomNext() % MAX_COUNT + 1u;
    push.scale   = scales[i % 4u];
    ok           = runCase(reduce, kernel, pipeline, &push, i % 3u == 0u);
    (*caseCount)++;
  }

  GPUDestroyComputePipeline(pipeline);

  return ok;
}

int
main(int argc, char **argv) {
  GPUInstanceCreateInfo instanceInfo = {0};
  GPUDeviceCreateInfo   deviceInfo   = {0};
  GPUBufferCreateInfo   bufferInfo   = {0};
  GPUFeature            feature      = GPU_FEATURE_COMPUTE;
  GPUInstance          *instance     = NULL;
  GPUAdapter           *adapter      = NULL;
  Reduce               *reduce       = NULL;
  void                 *artifact     = NULL;
  uint64_t              size;
  uint32_t              caseCount;
  uint32_t              i;
  int                   status;

  if (argc != 1 + TYPE_COUNT) {
    fprintf(stderr, "usage: %s f32.us f16.us bf16.us i32.us u32.us\n", argv[0]);
    return 2;
  }

  status                        = 1;
  caseCount                     = 0u;
  instanceInfo.chain.sType      = GPU_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instanceInfo.chain.structSize = sizeof(instanceInfo);
  instanceInfo.enableValidation = true;
  instanceInfo.preferredBackend = GPU_BACKEND_METAL;

  if (GPUCreateInstance(&instanceInfo, &instance) != GPU_OK || gpu_test_request_adapter(instance, &adapter) != GPU_OK
      || !adapter || !GPUIsFeatureSupported(adapter, feature)) {
    GPUDestroyInstance(instance);
    puts("collective reduce: no adapter");
    return 77;
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = &feature;
  deviceInfo.required.featureCount = 1u;
  bufferInfo.chain.sType           = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize      = sizeof(bufferInfo);
  bufferInfo.sizeBytes             = RANGE_COUNT * RANGE_BYTES;
  bufferInfo.usage                 = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;

  REQUIRE(reduce = calloc(1, sizeof(*reduce)));
  REQUIRE(gpu_test_create_device(adapter, &deviceInfo, &reduce->device) == GPU_OK);
  REQUIRE(reduce->queue = GPUGetQueue(reduce->device, GPU_QUEUE_GRAPHICS, 0u));
  REQUIRE(GPUCreateBuffer(reduce->device, &bufferInfo, &reduce->buffer) == GPU_OK);

  for (i = 0u; i < TYPE_COUNT; i++) {
    REQUIRE(artifact = gpu_test_read_file(argv[1u + i], &size));
    REQUIRE(GPUCreateShaderLibraryFromUSL(reduce->device, artifact, size, &reduce->libraries[i]) == GPU_OK);
    REQUIRE(GPUCreateShaderLayout(reduce->device, reduce->libraries[i], &reduce->layouts[i]) == GPU_OK);
    free(artifact);
    artifact = NULL;
  }

  for (i = 0u; i < sizeof(kernels) / sizeof(kernels[0]); i++) {
    if (!runKernel(reduce, &kernels[i], &caseCount))
      goto cleanup;
  }

  printf("collective reduce: %u reductions ok\n", caseCount);
  status = 0;

cleanup:
  if (reduce) {
    GPUDestroyBuffer(reduce->buffer);

    for (i = 0u; i < TYPE_COUNT; i++) {
      GPUDestroyShaderLayout(reduce->layouts[i]);
      GPUDestroyShaderLibrary(reduce->libraries[i]);
    }

    GPUDestroyDevice(reduce->device);
  }

  GPUDestroyInstance(instance);
  free(artifact);
  free(reduce);

  return status;
}
