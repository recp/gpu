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

#ifndef reduce_h
#define reduce_h

/* what the collectives' kernels do (reduce.usl) */

#include "fake_cuda.h"
#include "number.h"

enum {
  KERNEL_BLOCK = 1024 /* elements */
};

typedef struct Push {
  uint32_t count;
  uint32_t sources;
  uint32_t targets;
  float    scale;
} Push;

static void
reduceDescribe(FakeCall *call, uint32_t elementSize) {
  const Push *push;
  uint32_t    i;

  push              = call->params[16];
  call->accessCount = 0u;

  /* a launch that isn't the kernel's own shape touches what no buffer holds */
  if (call->paramCount != 17u || call->paramSizes[16] != sizeof(*push) || call->block[0] != 256u
      || call->grid[0] != (push->count + KERNEL_BLOCK - 1u) / KERNEL_BLOCK || push->sources - 1u >= 8u
      || push->targets - 1u >= 8u) {
    call->accesses[call->accessCount++] = (FakeAccess){.address = 1u, .size = 1u};
    return;
  }

  for (i = 0u; i < push->sources + push->targets; i++) {
    call->accesses[call->accessCount++] = (FakeAccess){
      .address = *(const uint64_t *)call->params[i < push->sources ? i : 8u + i - push->sources],
      .size    = (uint64_t)push->count * elementSize,
      .write   = i >= push->sources
    };
  }
}

static void
reduceRun(FakeCall *call, GPUTensorDataTypeEXT type, GPUCollectiveReduceOpEXT op) {
  const Push *push;
  double      value;
  uint32_t    i;
  uint32_t    j;

  push = call->params[16];

  for (i = 0u; i < push->count; i++) {
    value = load(type, (const void *)(uintptr_t)call->accesses[0].address, i);

    for (j = 1u; j < push->sources; j++) {
      value = join(op, value, load(type, (const void *)(uintptr_t)call->accesses[j].address, i));
    }

    if (type != GPU_TENSOR_DATA_TYPE_I32_EXT && type != GPU_TENSOR_DATA_TYPE_U32_EXT && op == GPU_COLLECTIVE_SUM_EXT)
      value = (float)value * push->scale;

    for (j = 0u; j < push->targets; j++) {
      store(type, (void *)(uintptr_t)call->accesses[push->sources + j].address, i, value);
    }
  }
}

static void
describe16(FakeCall *call) {
  reduceDescribe(call, 2u);
}

static void
describe32(FakeCall *call) {
  reduceDescribe(call, 4u);
}

#define REDUCE_RUN(name, type, op)                                            \
  static void name(FakeCall *call) {                                          \
    reduceRun(call, GPU_TENSOR_DATA_TYPE_##type##_EXT, GPU_COLLECTIVE_##op##_EXT); \
  }

REDUCE_RUN(sumF32,  F32,  SUM)
REDUCE_RUN(sumF16,  F16,  SUM)
REDUCE_RUN(sumBF16, BF16, SUM)
REDUCE_RUN(sumU32,  U32,  SUM)
REDUCE_RUN(minF32,  F32,  MIN)
REDUCE_RUN(minI32,  I32,  MIN)
REDUCE_RUN(minU32,  U32,  MIN)
REDUCE_RUN(maxF32,  F32,  MAX)
REDUCE_RUN(maxI32,  I32,  MAX)
REDUCE_RUN(maxU32,  U32,  MAX)

#undef REDUCE_RUN

static const FakeKernel reduceKernels[] = {
  {.name = "sum_f32",  .describe = describe32, .run = sumF32},
  {.name = "sum_f16",  .describe = describe16, .run = sumF16},
  {.name = "sum_bf16", .describe = describe16, .run = sumBF16},
  {.name = "sum_u32",  .describe = describe32, .run = sumU32},
  {.name = "min_f32",  .describe = describe32, .run = minF32},
  {.name = "min_i32",  .describe = describe32, .run = minI32},
  {.name = "min_u32",  .describe = describe32, .run = minU32},
  {.name = "max_f32",  .describe = describe32, .run = maxF32},
  {.name = "max_i32",  .describe = describe32, .run = maxI32},
  {.name = "max_u32",  .describe = describe32, .run = maxU32}
};

#endif /* reduce_h */
