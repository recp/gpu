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

/* what the collectives' kernels do (reduce.usl, exchange.usl) */

#include "fake_cuda.h"
#include "number.h"

enum {
  KERNEL_BLOCK    = 1024, /* elements */
  EXCHANGE_WORDS  = 3,    /* to a number of its round */
  EXCHANGE_PLACES = 1024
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

typedef struct ExchangePush {
  uint32_t words;
  uint32_t slot;
  uint32_t rank;
  uint32_t ranks;
  uint32_t threads;
  uint32_t round;
  float    scale;
} ExchangePush;

/* where values lie that their reader hasn't taken: the next ones would be on
 * top of them */
static uint64_t exchangeUnread[EXCHANGE_PLACES];

/* what the last rank needs to take them (ns), where the others need no time */
static double exchangeTaking;

static uint64_t*
exchangePlace(uint64_t address) {
  uint32_t i;
  uint32_t empty;

  empty = 0u;

  for (i = 0u; i < EXCHANGE_PLACES && exchangeUnread[i] != address; i++) {
    empty = exchangeUnread[i] == 0u ? i : empty;
  }

  return &exchangeUnread[i < EXCHANGE_PLACES ? i : empty];
}

/* parameters: src, dst, inbox, stop, and where the values go in each rank's */
static uint64_t
exchangeAddress(const FakeCall *call, uint32_t index) {
  return *(const uint64_t *)call->params[index];
}

static void
exchangeDescribe(FakeCall *call) {
  const ExchangePush *push;
  uint64_t            size;
  uint32_t            i;

  push              = call->params[12];
  call->accessCount = 0u;

  if (call->paramCount != 13u || call->paramSizes[12] != sizeof(*push) || call->block[0] != 256u
      || call->grid[0] * 256u != push->threads || push->ranks - 2u > 6u || push->rank >= push->ranks
      || push->round == 0u) {
    call->accesses[call->accessCount++] = (FakeAccess){.address = 1u, .size = 1u};
    return;
  }

  call->taking                        = push->rank + 1u == push->ranks ? exchangeTaking : 0.0;
  size                                = (push->words + EXCHANGE_WORDS - 1u) / EXCHANGE_WORDS * 16u;
  call->accesses[call->accessCount++] = (FakeAccess){.address = exchangeAddress(call, 0u), .size = push->words * 4u};
  call->accesses[call->accessCount++] = (FakeAccess){
    .address = exchangeAddress(call, 1u),
    .size    = push->words * 4u,
    .write   = true
  };
  call->accesses[call->accessCount++] = (FakeAccess){.address = exchangeAddress(call, 3u), .size = 4u, .shared = true};

  for (i = 0u; i < push->ranks; i++) {
    if (i == push->rank)
      continue;

    call->accesses[call->accessCount++] = (FakeAccess){
      .address = exchangeAddress(call, 2u) + (uint64_t)i * push->slot * 16u,
      .size    = size,
      .shared  = true
    };
    call->accesses[call->accessCount++] = (FakeAccess){
      .address = exchangeAddress(call, 4u + i),
      .size    = size,
      .write   = true,
      .shared  = true
    };
  }
}

static bool
exchangeSend(FakeCall *call) {
  const ExchangePush *push;
  const uint32_t     *src;
  uint32_t           *to;
  uint64_t           *place;
  uint32_t            i;
  uint32_t            j;
  bool                taken;

  push  = call->params[12];
  src   = (const uint32_t *)(uintptr_t)exchangeAddress(call, 0u);
  taken = true;

  for (i = 0u; i < push->ranks; i++) {
    if (i == push->rank)
      continue;

    to     = (uint32_t *)(uintptr_t)exchangeAddress(call, 4u + i);
    place  = exchangePlace(exchangeAddress(call, 4u + i));
    taken  = taken && *place != exchangeAddress(call, 4u + i);
    *place = exchangeAddress(call, 4u + i);

    for (j = 0u; j < push->words; j++) {
      to[j / EXCHANGE_WORDS * 4u + j % EXCHANGE_WORDS] = src[j];
      to[j / EXCHANGE_WORDS * 4u + 3u]                 = push->round;
    }
  }

  return taken;
}

static bool
exchangeReady(FakeCall *call) {
  const ExchangePush *push;
  const uint32_t     *from;
  uint32_t            i;
  uint32_t            j;

  push = call->params[12];

  if (*(const uint32_t *)(uintptr_t)exchangeAddress(call, 3u) != 0u) {
    memset(exchangeUnread, 0, sizeof(exchangeUnread));
    return true;
  }

  for (i = 0u; i < push->ranks; i++) {
    from = (const uint32_t *)(uintptr_t)exchangeAddress(call, 2u) + (uint64_t)i * push->slot * 4u;

    for (j = 0u; i != push->rank && j < push->words; j += EXCHANGE_WORDS) {
      if (from[j / EXCHANGE_WORDS * 4u + 3u] != push->round)
        return false;
    }
  }

  return true;
}

static void
exchangeRun(FakeCall *call, GPUTensorDataTypeEXT type, GPUCollectiveReduceOpEXT op) {
  const ExchangePush *push;
  uint32_t           *dst;
  const uint32_t     *from;
  double              value[2];
  double              other;
  uint64_t            place;
  uint32_t            own;
  uint32_t            word;
  uint32_t            halves;
  uint32_t            i;
  uint32_t            j;
  uint32_t            k;

  push   = call->params[12];
  dst    = (uint32_t *)(uintptr_t)exchangeAddress(call, 1u);
  halves = 4u / typeSize(type);

  for (j = 0u; j < push->words; j++) {
    own = ((const uint32_t *)(uintptr_t)exchangeAddress(call, 0u))[j];

    for (i = 0u; i < push->ranks; i++) {
      from = (const uint32_t *)(uintptr_t)exchangeAddress(call, 2u) + (uint64_t)i * push->slot * 4u;
      word = i == push->rank ? own : from[j / EXCHANGE_WORDS * 4u + j % EXCHANGE_WORDS];

      for (k = 0u; k < halves; k++) {
        other    = load(type, &word, k);
        value[k] = i == 0u ? other : join(op, value[k], other);
      }
    }

    for (k = 0u; k < halves; k++) {
      if (type != GPU_TENSOR_DATA_TYPE_U32_EXT && op == GPU_COLLECTIVE_SUM_EXT)
        value[k] = (float)value[k] * push->scale;

      store(type, &dst[j], k, value[k]);
    }
  }

  for (i = 0u; i < push->ranks; i++) {
    place = exchangeAddress(call, 2u) + (uint64_t)i * push->slot * 16u;

    if (i != push->rank && *exchangePlace(place) == place)
      *exchangePlace(place) = 0u;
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

#define EXCHANGE_RUN(name, type, op)                                            \
  static void name(FakeCall *call) {                                            \
    exchangeRun(call, GPU_TENSOR_DATA_TYPE_##type##_EXT, GPU_COLLECTIVE_##op##_EXT); \
  }

EXCHANGE_RUN(exchangeSumF32,  F32,  SUM)
EXCHANGE_RUN(exchangeSumF16,  F16,  SUM)
EXCHANGE_RUN(exchangeSumBF16, BF16, SUM)
EXCHANGE_RUN(exchangeSumU32,  U32,  SUM)
EXCHANGE_RUN(exchangeMinF32,  F32,  MIN)
EXCHANGE_RUN(exchangeMinI32,  I32,  MIN)
EXCHANGE_RUN(exchangeMinU32,  U32,  MIN)
EXCHANGE_RUN(exchangeMaxF32,  F32,  MAX)
EXCHANGE_RUN(exchangeMaxI32,  I32,  MAX)
EXCHANGE_RUN(exchangeMaxU32,  U32,  MAX)

#undef EXCHANGE_RUN

#define EXCHANGE_KERNEL(name, run) {name, exchangeDescribe, run, exchangeSend, exchangeReady, {0u, 0u, 0u}}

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
  {.name = "max_u32",  .describe = describe32, .run = maxU32},
  EXCHANGE_KERNEL("exchange_sum_f32",  exchangeSumF32),
  EXCHANGE_KERNEL("exchange_sum_f16",  exchangeSumF16),
  EXCHANGE_KERNEL("exchange_sum_bf16", exchangeSumBF16),
  EXCHANGE_KERNEL("exchange_sum_u32",  exchangeSumU32),
  EXCHANGE_KERNEL("exchange_min_f32",  exchangeMinF32),
  EXCHANGE_KERNEL("exchange_min_i32",  exchangeMinI32),
  EXCHANGE_KERNEL("exchange_min_u32",  exchangeMinU32),
  EXCHANGE_KERNEL("exchange_max_f32",  exchangeMaxF32),
  EXCHANGE_KERNEL("exchange_max_i32",  exchangeMaxI32),
  EXCHANGE_KERNEL("exchange_max_u32",  exchangeMaxU32)
};

#undef EXCHANGE_KERNEL

#endif /* reduce_h */
