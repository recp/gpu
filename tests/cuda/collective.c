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

/* collectives over the fake driver: every operation's values on machines with
 * a switch, uneven links, a bus and no way between peers, in place and not;
 * and that they run beside the kernels of the same devices */

#include "group_test.h"
#include "../../src/api/collective_internal.h"
#include "reduce.h"

#include <pthread.h>
#include <time.h>

enum {
  OVERLAP_COUNT   = 4u << 20,
  WORK_BLOCK_SIZE = 256u
};

typedef struct Reduction {
  GPUTensorDataTypeEXT     type;
  GPUCollectiveReduceOpEXT op;
} Reduction;

static const Reduction reductions[] = {
  {GPU_TENSOR_DATA_TYPE_F32_EXT,  GPU_COLLECTIVE_SUM_EXT},
  {GPU_TENSOR_DATA_TYPE_BF16_EXT, GPU_COLLECTIVE_AVERAGE_EXT},
  {GPU_TENSOR_DATA_TYPE_I32_EXT,  GPU_COLLECTIVE_MIN_EXT},
  {GPU_TENSOR_DATA_TYPE_F16_EXT,  GPU_COLLECTIVE_SUM_EXT},
  {GPU_TENSOR_DATA_TYPE_U32_EXT,  GPU_COLLECTIVE_MAX_EXT},
  {GPU_TENSOR_DATA_TYPE_F32_EXT,  GPU_COLLECTIVE_AVERAGE_EXT},
  {GPU_TENSOR_DATA_TYPE_I32_EXT,  GPU_COLLECTIVE_SUM_EXT},
  {GPU_TENSOR_DATA_TYPE_F32_EXT,  GPU_COLLECTIVE_MIN_EXT},
  {GPU_TENSOR_DATA_TYPE_BF16_EXT, GPU_COLLECTIVE_SUM_EXT},
  {GPU_TENSOR_DATA_TYPE_U32_EXT,  GPU_COLLECTIVE_MIN_EXT},
  {GPU_TENSOR_DATA_TYPE_F16_EXT,  GPU_COLLECTIVE_AVERAGE_EXT},
  {GPU_TENSOR_DATA_TYPE_I32_EXT,  GPU_COLLECTIVE_MAX_EXT},
  {GPU_TENSOR_DATA_TYPE_U32_EXT,  GPU_COLLECTIVE_SUM_EXT},
  {GPU_TENSOR_DATA_TYPE_F32_EXT,  GPU_COLLECTIVE_MAX_EXT}
};

enum {
  REDUCTION_COUNT = sizeof(reductions) / sizeof(reductions[0])
};

/* scaled(values, output, params): the work a collective runs beside */
static double workNanoseconds;

static void
workDescribe(FakeCall *call) {
  uint64_t size;

  size              = (uint64_t)call->grid[0] * call->block[0] * sizeof(float);
  call->accessCount = 2u;
  call->accesses[0] = (FakeAccess){.address = *(const uint64_t *)call->params[0], .size = size};
  call->accesses[1] = (FakeAccess){.address = *(const uint64_t *)call->params[1], .size = size, .write = true};
  call->nanoseconds = workNanoseconds;
}

static void
workRun(FakeCall *call) {
  const float *values;
  float       *output;
  uint32_t     i;

  values = (const float *)(uintptr_t)call->accesses[0].address;
  output = (float *)(uintptr_t)call->accesses[1].address;

  for (i = 0u; i < call->grid[0] * call->block[0]; i++) {
    output[i] = values[i] * 2.0f;
  }
}

static const FakeKernel workKernel = {.name = "scaled", .describe = workDescribe, .run = workRun};

/* a rank's number at an element of its src */
static double
number(GPUTensorDataTypeEXT type, uint32_t rank, uint64_t index) {
  return (double)((index * 7u + index / 1000u + rank * 13u) % 15u) - (type == GPU_TENSOR_DATA_TYPE_U32_EXT ? 0.0 : 7.0);
}

typedef struct Case {
  GPUCollectiveCreateInfoEXT info;
  uint64_t                   offset; /* of every buffer */
  bool                       inPlace;
} Case;

static uint64_t
srcCount(const Case *test, uint32_t ranks) {
  return test->info.elementCount * (test->info.op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? ranks : 1u);
}

static uint64_t
dstCount(const Case *test, uint32_t ranks) {
  return test->info.elementCount * (test->info.op == GPU_COLLECTIVE_ALL_GATHER_EXT ? ranks : 1u);
}

static double
expected(const Case *test, uint32_t ranks, uint32_t rank, uint64_t index) {
  uint8_t  bytes[4];
  double   value;
  uint64_t count;
  uint32_t i;

  count = test->info.elementCount;

  if (test->info.op == GPU_COLLECTIVE_ALL_GATHER_EXT)
    return number(test->info.dataType, (uint32_t)(index / count), index % count);

  if (test->info.op == GPU_COLLECTIVE_BROADCAST_EXT)
    return number(test->info.dataType, test->info.root, index);

  index += test->info.op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? rank * count : 0u;
  value  = number(test->info.dataType, 0u, index);

  for (i = 1u; i < ranks; i++) {
    value = join(test->info.reduceOp, value, number(test->info.dataType, i, index));
  }

  if (test->info.reduceOp == GPU_COLLECTIVE_AVERAGE_EXT)
    value = (float)value * (1.0f / (float)ranks);

  /* as the type holds it */
  store(test->info.dataType, bytes, 0u, value);

  return load(test->info.dataType, bytes, 0u);
}

static bool
submitCopy(GPUQueue *queue, GPUBuffer *dst, uint64_t dstOffset, GPUBuffer *src, uint64_t srcOffset, uint64_t size) {
  GPUQueueSubmitInfo      submit = {0};
  GPUBufferCopyRegion     region = {0};
  GPUTransferPassEncoder *pass;
  GPUCommandBuffer       *command;

  region.srcOffset          = srcOffset;
  region.dstOffset          = dstOffset;
  region.sizeBytes          = size;
  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;

  CHECK(GPUAcquireCommandBuffer(queue, NULL, &command) == GPU_OK);
  CHECK(pass = GPUBeginTransferPass(command, NULL));
  GPUCopyBufferToBuffer(pass, src, dst, &region);
  GPUEndTransferPass(pass);

  return GPUQueueSubmit(queue, &submit) == GPU_OK;
}

/* runs it four times, all but the first without a new object or a wait on the
 * host, and the last two with nothing between them that sees the first done.
 * each rank's queue fills its buffers right before and takes its dst right
 * after, so a step that waits for neither shows */
static bool
checkCase(GroupTest *test, Case *item) {
  GPUCollectiveRankEXT ranks[FAKE_MAX_DEVICES] = {{0}};
  GPUBuffer           *filled[FAKE_MAX_DEVICES]; /* what goes into dst, then into src */
  GPUBuffer           *taken[FAKE_MAX_DEVICES];
  GPUCollectiveEXT    *collective;
  uint8_t             *data;
  uint64_t             size;
  uint64_t             srcOffset;
  uint64_t             srcSize;
  uint64_t             dstSize;
  uint64_t             block;
  uint64_t             i;
  uint32_t             elementSize;
  uint32_t             slow;
  uint32_t             run;
  uint32_t             r;
  bool                 has;

  elementSize       = typeSize(item->info.dataType);
  block             = item->info.elementCount * elementSize;
  srcSize           = srcCount(item, test->deviceCount) * elementSize;
  dstSize           = dstCount(item, test->deviceCount) * elementSize;
  size              = item->offset + (srcSize > dstSize ? srcSize : dstSize);
  item->info.pRanks = ranks;
  CHECK(data = malloc(2u * size));

  for (r = 0u; r < test->deviceCount; r++) {
    has                = item->info.op != GPU_COLLECTIVE_BROADCAST_EXT || r == item->info.root;
    ranks[r].queue     = test->devices[r].queues[1];
    ranks[r].srcOffset = item->offset;
    ranks[r].dstOffset = item->offset;
    CHECK(ranks[r].dst = groupTestBuffer(test, r, size, GPU_BUFFER_USAGE_STORAGE));
    CHECK(filled[r] = groupTestBuffer(test, r, 2u * size, GPU_BUFFER_USAGE_STORAGE));
    CHECK(taken[r] = groupTestBuffer(test, r, size, GPU_BUFFER_USAGE_STORAGE));

    if (item->inPlace && has) {
      ranks[r].src        = ranks[r].dst;
      ranks[r].srcOffset += item->info.op == GPU_COLLECTIVE_ALL_GATHER_EXT ? r * block : 0u;
      ranks[r].dstOffset += item->info.op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? r * block : 0u;
    } else if (has) {
      CHECK(ranks[r].src = groupTestBuffer(test, r, size, GPU_BUFFER_USAGE_STORAGE));
    }
  }

  CHECK(GPUCreateCollectiveEXT(test->group, &item->info, &collective) == GPU_OK);

  for (r = 0u; r < test->deviceCount; r++) {
    srcOffset = ranks[r].srcOffset;
    memset(data, 0xcd, 2u * size);

    for (i = 0u; ranks[r].src && i < srcSize / elementSize; i++) {
      store(item->info.dataType, data + size + srcOffset, i, number(item->info.dataType, r, i));
    }

    CHECK(groupTestWrite(test, r, filled[r], data, 2u * size));
  }

  for (run = 0u; run < 3u; run++) {
    fakeCudaClearOps();
    fakeCudaHold(true);

    for (r = 0u; r < test->deviceCount; r++) {
      CHECK(submitCopy(ranks[r].queue, ranks[r].dst, 0u, filled[r], 0u, size));

      if (ranks[r].src)
        CHECK(submitCopy(ranks[r].queue, ranks[r].src, 0u, filled[r], size, size));
    }

    CHECK(GPUSubmitCollectiveEXT(collective, NULL) == GPU_OK);

    for (r = 0u; run == 2u && r < test->deviceCount; r++) {
      CHECK(submitCopy(ranks[r].queue, ranks[r].dst, 0u, filled[r], 0u, size));

      if (ranks[r].src)
        CHECK(submitCopy(ranks[r].queue, ranks[r].src, 0u, filled[r], size, size));
    }

    CHECK(run != 2u || GPUSubmitCollectiveEXT(collective, NULL) == GPU_OK);

    for (r = 0u; r < test->deviceCount; r++) {
      CHECK(submitCopy(ranks[r].queue, taken[r], 0u, ranks[r].dst, 0u, size));
    }

    slow = fakeCudaSlowCalls();
    fakeCudaHold(false);
    CHECK(groupTestWait(test));
    CHECK(run == 0u || slow == 0u);
    CHECK(fakeCudaErrors() == 0u);

    for (r = 0u; r < test->deviceCount; r++) {
      CHECK(groupTestRead(test, r, taken[r], data, size));

      for (i = 0u; i < dstSize / elementSize; i++) {
        CHECK(load(item->info.dataType, data + ranks[r].dstOffset, i) == expected(item, test->deviceCount, r, i));
      }

      /* nothing before it, nor what a src kept */
      for (i = 0u; i < item->offset; i++) {
        CHECK(data[i] == 0xcdu);
      }
    }
  }

  GPUDestroyCollectiveEXT(collective);

  for (r = 0u; r < test->deviceCount; r++) {
    if (ranks[r].src != ranks[r].dst)
      GPUDestroyBuffer(ranks[r].src);

    GPUDestroyBuffer(ranks[r].dst);
    GPUDestroyBuffer(filled[r]);
    GPUDestroyBuffer(taken[r]);
  }

  free(data);

  return true;
}

static bool
reaches(const FakeTopology *topology) {
  uint32_t i;
  uint32_t j;

  for (i = 0u; i < topology->deviceCount; i++) {
    for (j = 0u; j < topology->deviceCount; j++) {
      if (i != j && !topology->peer[i][j])
        return false;
    }
  }

  return topology->peerLimit == 0u || topology->peerLimit >= topology->deviceCount - 1u;
}

/* each has a link to all the others */
static bool
exchanges(const FakeTopology *topology) {
  uint32_t i;
  uint32_t j;

  for (i = 0u; i < topology->deviceCount; i++) {
    for (j = 0u; j < topology->deviceCount; j++) {
      if (i != j && topology->switchLinks == 0u && topology->links[i][j] == 0u)
        return false;
    }
  }

  return topology->deviceCount <= 8u;
}

static bool
checkValues(const char *name, const FakeTopology *topology) {
  static const uint32_t counts[] = {1u, 7u, 3001u, 600000u};
  GroupTest             test;
  Case                  item;
  uint32_t              cases;
  uint32_t              next;
  uint32_t              op;
  uint32_t              algorithm;
  uint32_t              c;
  uint32_t              inPlace;
  bool                  reduces;

  cases = 0u;
  next  = 0u;
  CHECK(groupTestCreate(&test, topology, NULL, NULL));

  for (op = 0u; op < 4u; op++) {
    for (algorithm = 0u; algorithm < 5u; algorithm++) {
      reduces = op == GPU_COLLECTIVE_ALL_REDUCE_EXT || op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT;

      if (algorithm == GPU_COLLECTIVE_EXCHANGE_EXT
          && (op != GPU_COLLECTIVE_ALL_REDUCE_EXT || !exchanges(topology))) {
        continue;
      }

      if (reduces && algorithm == GPU_COLLECTIVE_DIRECT_EXT && !reaches(topology))
        continue;

      for (c = 0u; c < sizeof(counts) / sizeof(counts[0]); c++) {
        for (inPlace = 0u; inPlace < 2u; inPlace++) {
          memset(&item, 0, sizeof(item));
          item.info.chain.sType      = GPU_STRUCTURE_TYPE_COLLECTIVE_CREATE_INFO_EXT;
          item.info.chain.structSize = sizeof(item.info);
          item.info.op               = (GPUCollectiveOpEXT)op;
          item.info.algorithm        = (GPUCollectiveAlgorithmEXT)algorithm;
          item.info.dataType         = reductions[next % REDUCTION_COUNT].type;
          item.info.reduceOp         = reductions[next % REDUCTION_COUNT].op;
          item.info.elementCount     = counts[c];
          item.info.root             = next % topology->deviceCount;
          item.info.chunkSizeBytes   = c == 3u && next % 3u == 0u ? 100000u : 0u;
          item.offset                = next % 2u == 0u ? 0u : reduces ? 48u : 20u;
          item.inPlace               = inPlace == 1u;

          if (op == GPU_COLLECTIVE_ALL_GATHER_EXT || op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT)
            item.info.elementCount = (counts[c] + topology->deviceCount - 1u) / topology->deviceCount;

          if (op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT)
            item.info.elementCount = (item.info.elementCount + 7u) / 8u * 8u;

          /* whole words */
          if (algorithm == GPU_COLLECTIVE_EXCHANGE_EXT)
            item.info.elementCount += item.info.elementCount % 2u;

          next++;
          cases++;

          if (!checkCase(&test, &item)) {
            fprintf(stderr,
                    "%s: op %u, algorithm %u, %llu elements of type %d, reduced by %d, in place %u\n",
                    name,
                    op,
                    algorithm,
                    (unsigned long long)item.info.elementCount,
                    (int)item.info.dataType,
                    (int)item.info.reduceOp,
                    inPlace);
            return false;
          }
        }
      }
    }
  }

  CHECK(groupTestDestroy(&test));
  printf("%s: %u collectives ok\n", name, cases);

  return true;
}

typedef struct Exchange {
  GPUCollectiveRankEXT ranks[FAKE_MAX_DEVICES];
  GPUCollectiveEXT    *collective;
} Exchange;

static bool
createExchange(GroupTest *test, Exchange *exchange, uint32_t count) {
  GPUCollectiveCreateInfoEXT info = {0};
  uint32_t                   i;

  memset(exchange, 0, sizeof(*exchange));

  for (i = 0u; i < test->deviceCount; i++) {
    exchange->ranks[i].queue = test->devices[i].queues[1];
    CHECK(exchange->ranks[i].src = groupTestBuffer(test, i, count * sizeof(float), GPU_BUFFER_USAGE_STORAGE));
    CHECK(exchange->ranks[i].dst = groupTestBuffer(test, i, count * sizeof(float), GPU_BUFFER_USAGE_STORAGE));
  }

  info.pRanks       = exchange->ranks;
  info.elementCount = count;
  info.dataType     = GPU_TENSOR_DATA_TYPE_F32_EXT;
  info.algorithm    = GPU_COLLECTIVE_EXCHANGE_EXT;

  return GPUCreateCollectiveEXT(test->group, &info, &exchange->collective) == GPU_OK;
}

static void
destroyExchange(GroupTest *test, Exchange *exchange) {
  uint32_t i;

  GPUDestroyCollectiveEXT(exchange->collective);

  for (i = 0u; i < test->deviceCount; i++) {
    GPUDestroyBuffer(exchange->ranks[i].src);
    GPUDestroyBuffer(exchange->ranks[i].dst);
  }
}

/* writes its values, runs it and reads what came of them */
static bool
runExchange(GroupTest *test, Exchange *exchange, uint32_t count, uint32_t round) {
  float   *data;
  float    sum;
  uint32_t i;
  uint32_t j;

  CHECK(data = malloc(count * sizeof(*data)));

  for (i = 0u; i < test->deviceCount; i++) {
    for (j = 0u; j < count; j++) {
      data[j] = (float)(j % 97u + i * round);
    }

    CHECK(groupTestWrite(test, i, exchange->ranks[i].src, data, count * sizeof(*data)));
  }

  CHECK(GPUSubmitCollectiveEXT(exchange->collective, NULL) == GPU_OK && groupTestWait(test));

  for (i = 0u; i < test->deviceCount; i++) {
    CHECK(groupTestRead(test, i, exchange->ranks[i].dst, data, count * sizeof(*data)));

    for (j = 0u; j < count; j++) {
      sum = (float)(j % 97u * test->deviceCount + round * test->deviceCount * (test->deviceCount - 1u) / 2u);
      CHECK(data[j] == sum);
    }
  }

  free(data);

  return true;
}

/* a launch is refused with some of the ranks' kernels given: those end, the
 * submit fails, and the next ones are as if it had never been */
static bool
checkExchangeStop(void) {
  GroupTest    test;
  Exchange     exchange;
  FakeTopology topology;
  uint32_t     rank;

  fakeTopologySwitch(&topology, 4u, 18u);
  CHECK(groupTestCreate(&test, &topology, NULL, NULL));
  CHECK(createExchange(&test, &exchange, 5000u));

  for (rank = 0u; rank < 4u; rank++) {
    fakeCudaFailLaunch(rank);
    CHECK(GPUSubmitCollectiveEXT(exchange.collective, NULL) == GPU_ERROR_BACKEND_FAILURE);
    CHECK(fakeCudaErrors() == 0u);
    CHECK(runExchange(&test, &exchange, 5000u, rank * 2u + 1u) && runExchange(&test, &exchange, 5000u, rank * 2u + 2u));
  }

  destroyExchange(&test, &exchange);
  CHECK(groupTestDestroy(&test));

  return true;
}

/* the pinned memory of a rank's writes is free when they are done, not when
 * the exchange behind them is, so a mark is between the two */
static bool
checkExchangeWrites(void) {
  GroupTest     test;
  Exchange      exchange;
  FakeTopology  topology;
  const FakeOp *ops;
  float         value;
  uint32_t      count;
  uint32_t      kernel;
  uint32_t      i;

  fakeTopologySwitch(&topology, 2u, 18u);
  CHECK(groupTestCreate(&test, &topology, NULL, NULL));
  CHECK(createExchange(&test, &exchange, 1024u) && runExchange(&test, &exchange, 1024u, 1u));

  value = 3.0f;
  fakeCudaHold(true);
  fakeCudaClearOps();
  CHECK(GPUQueueWriteBuffer(exchange.ranks[0].queue, exchange.ranks[0].src, 0u, &value, sizeof(value)) == GPU_OK);
  CHECK(GPUSubmitCollectiveEXT(exchange.collective, NULL) == GPU_OK);
  fakeCudaHold(false);
  CHECK(groupTestWait(&test) && fakeCudaErrors() == 0u);
  ops = fakeCudaOps(&count);

  for (kernel = 0u; kernel < count && (ops[kernel].kind != FAKE_OP_KERNEL || ops[kernel].device != 0); kernel++) {}

  for (i = kernel; i > 0u && (ops[i - 1u].device != 0 || ops[i - 1u].stream != ops[kernel].stream); i--) {}

  CHECK(kernel < count && i > 1u && ops[i - 1u].kind == FAKE_OP_RECORD && ops[i - 2u].kind == FAKE_OP_COPY);

  destroyExchange(&test, &exchange);
  CHECK(groupTestDestroy(&test));

  return true;
}

/* another thread's work: what the first device signals, the second waits for */
typedef struct Meanwhile {
  GroupTest      *test;
  GPUSemaphore   *timeline[FAKE_MAX_DEVICES];
  pthread_t       thread;
  pthread_mutex_t lock;
  pthread_cond_t  changed;
  bool            given;
  bool            ok;
} Meanwhile;

static bool
submitTimeline(GPUQueue *queue, GPUSemaphore *wait, GPUSemaphore *signal, uint64_t value) {
  GPUQueueSubmitExInfo    info       = {0};
  GPUQueueSemaphoreWait   waitInfo   = {0};
  GPUQueueSemaphoreSignal signalInfo = {0};
  GPUCommandBuffer       *command;

  CHECK(GPUAcquireCommandBuffer(queue, NULL, &command) == GPU_OK);
  waitInfo.semaphore      = wait;
  waitInfo.value          = value;
  waitInfo.waitStages     = GPU_STAGE_COMPUTE;
  signalInfo.semaphore    = signal;
  signalInfo.value        = value;
  info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
  info.chain.structSize   = sizeof(info);
  info.ppCommandBuffers   = &command;
  info.commandBufferCount = 1u;
  info.pWaits             = wait ? &waitInfo : NULL;
  info.waitCount          = wait ? 1u : 0u;
  info.pSignals           = signal ? &signalInfo : NULL;
  info.signalCount        = signal ? 1u : 0u;

  return GPUQueueSubmitEx(queue, &info) == GPU_OK;
}

static void*
meanwhileRun(void *context) {
  Meanwhile *work;
  bool       ok;

  work = context;
  ok   = submitTimeline(work->test->devices[0].queues[0], NULL, work->timeline[0], 1u)
         && submitTimeline(work->test->devices[1].queues[0], work->timeline[1], NULL, 1u);
  pthread_mutex_lock(&work->lock);
  work->ok    = ok;
  work->given = true;
  pthread_cond_signal(&work->changed);
  pthread_mutex_unlock(&work->lock);

  return NULL;
}

/* a rank waits for what another queue writes, and what comes after it waits for the rank */
static bool
checkExchangeSemaphores(void) {
  GPUCollectiveRankSubmitEXT submits[2] = {{0}};
  GPUQueueSemaphoreSignal    signal     = {0};
  GPUQueueSemaphoreWait      wait       = {0};
  GroupTest                  test;
  Exchange                   exchange;
  FakeTopology               topology;
  GPUSemaphore              *timeline[2];
  GPUBuffer                 *taken;
  float                      values[256];
  float                      sums[256];
  uint32_t                   i;

  fakeTopologySwitch(&topology, 2u, 18u);
  CHECK(groupTestCreate(&test, &topology, NULL, NULL));
  CHECK(createExchange(&test, &exchange, 256u) && runExchange(&test, &exchange, 256u, 1u));
  CHECK(GPUCreateGroupSemaphoreEXT(test.group, NULL, timeline) == GPU_OK);
  CHECK(taken = groupTestBuffer(&test, 0u, sizeof(sums), GPU_BUFFER_USAGE_STORAGE));

  for (i = 0u; i < 256u; i++) {
    values[i] = (float)(i * 5u);
  }

  signal.semaphore       = timeline[0];
  signal.value           = 2u;
  wait.semaphore         = timeline[0];
  wait.value             = 1u;
  wait.waitStages        = GPU_STAGE_COMPUTE;
  submits[0].pWaits      = &wait;
  submits[0].pSignals    = &signal;
  submits[0].waitCount   = 1u;
  submits[0].signalCount = 1u;

  fakeCudaHold(true);
  CHECK(GPUQueueWriteBuffer(test.devices[0].queues[0], exchange.ranks[0].src, 0u, values, sizeof(values)) == GPU_OK);
  CHECK(submitTimeline(test.devices[0].queues[0], NULL, timeline[0], 1u));
  CHECK(GPUSubmitCollectiveEXT(exchange.collective, submits) == GPU_OK);
  CHECK(submitTimeline(test.devices[0].queues[0], timeline[0], NULL, 2u));
  CHECK(submitCopy(test.devices[0].queues[0], taken, 0u, exchange.ranks[0].dst, 0u, sizeof(sums)));
  fakeCudaHold(false);
  CHECK(groupTestWait(&test) && fakeCudaErrors() == 0u);
  CHECK(groupTestRead(&test, 0u, taken, sums, sizeof(sums)));

  for (i = 0u; i < 256u; i++) {
    CHECK(sums[i] == values[i] + (float)(i % 97u + 1u));
  }

  GPUDestroyBuffer(taken);
  GPUDestroySemaphore(timeline[1]);
  GPUDestroySemaphore(timeline[0]);
  destroyExchange(&test, &exchange);
  CHECK(groupTestDestroy(&test));

  return true;
}

/* time enough for it to give its work, if nothing holds it back */
static void
meanwhileStart(void *context) {
  Meanwhile      *work;
  struct timespec until;
  int             result;

  work   = context;
  result = 0;
  clock_gettime(CLOCK_REALTIME, &until);
  until.tv_nsec += 50000000;

  if (until.tv_nsec >= 1000000000) {
    until.tv_nsec -= 1000000000;
    until.tv_sec++;
  }

  if (pthread_create(&work->thread, NULL, meanwhileRun, work) != 0)
    return;

  pthread_mutex_lock(&work->lock);

  while (!work->given && result == 0) {
    result = pthread_cond_timedwait(&work->changed, &work->lock, &until);
  }

  pthread_mutex_unlock(&work->lock);
}

/* each device's streams are on one queue, so all of them wait for the kernels
 * that wait for each other: no wait may get between those that is for what is
 * behind the first */
static bool
checkExchangeOrder(void) {
  Meanwhile    work = {.lock = PTHREAD_MUTEX_INITIALIZER, .changed = PTHREAD_COND_INITIALIZER};
  GroupTest    test;
  Exchange     exchange;
  FakeTopology topology;
  uint32_t     i;

  fakeTopologySwitch(&topology, 2u, 18u);
  topology.channels = 1u;
  CHECK(groupTestCreate(&test, &topology, NULL, NULL));
  CHECK(createExchange(&test, &exchange, 1024u));
  CHECK(GPUCreateGroupSemaphoreEXT(test.group, NULL, work.timeline) == GPU_OK);
  work.test = &test;

  fakeCudaHold(true);
  fakeCudaBetween(meanwhileStart, &work);
  CHECK(GPUSubmitCollectiveEXT(exchange.collective, NULL) == GPU_OK);
  CHECK(pthread_join(work.thread, NULL) == 0 && work.ok);
  fakeCudaHold(false);
  CHECK(groupTestWait(&test) && fakeCudaErrors() == 0u);
  CHECK(runExchange(&test, &exchange, 1024u, 1u));

  for (i = 0u; i < 2u; i++) {
    GPUDestroySemaphore(work.timeline[i]);
  }

  destroyExchange(&test, &exchange);
  CHECK(groupTestDestroy(&test));

  return true;
}

/* where it isn't: launches that return only when they are done, devices
 * without links between all of them, too many, and too much */
static bool
checkExchangeChoice(void) {
  GroupTest    test;
  Exchange     exchange;
  FakeTopology topology;
  uint32_t     i;

  for (i = 0u; i < 4u; i++) {
    fakeTopologySwitch(&topology, i == 1u ? 9u : 2u, 18u);

    if (i == 2u)
      fakeTopologyBus(&topology, 2u, true);

    topology.computeMajor = i == 3u ? 6 : 9;

    if (i == 0u)
      setenv("CUDA_LAUNCH_BLOCKING", "1", 1);

    CHECK(groupTestCreate(&test, &topology, NULL, NULL));
    unsetenv("CUDA_LAUNCH_BLOCKING");
    CHECK(!createExchange(&test, &exchange, 1024u) && !exchange.collective);
    destroyExchange(&test, &exchange);
    CHECK(groupTestDestroy(&test));
  }

  fakeTopologySwitch(&topology, 2u, 18u);
  CHECK(groupTestCreate(&test, &topology, NULL, NULL));
  CHECK(!createExchange(&test, &exchange, (1u << 20) + 1u) && !exchange.collective);
  destroyExchange(&test, &exchange);
  CHECK(createExchange(&test, &exchange, 1u << 20) && runExchange(&test, &exchange, 1u << 20, 1u));
  destroyExchange(&test, &exchange);
  CHECK(groupTestDestroy(&test));

  return true;
}

/* what can't be asked for */
static bool
checkRefusals(void) {
  GPUCollectiveRankEXT       ranks[2] = {{0}};
  GPUCollectiveCreateInfoEXT info     = {0};
  GPUCollectiveEXT          *collective;
  GroupTest                  test;
  FakeTopology               topology;
  uint32_t                   i;

  fakeTopologyBus(&topology, 2u, false);
  CHECK(groupTestCreate(&test, &topology, NULL, NULL));

  for (i = 0u; i < 2u; i++) {
    ranks[i].queue = test.devices[i].queues[0];
    CHECK(ranks[i].src = groupTestBuffer(&test, i, 4096u, GPU_BUFFER_USAGE_STORAGE));
    CHECK(ranks[i].dst = groupTestBuffer(&test, i, 4096u, GPU_BUFFER_USAGE_STORAGE));
  }

  info.pRanks       = ranks;
  info.elementCount = 1024u;
  info.dataType     = GPU_TENSOR_DATA_TYPE_F32_EXT;
  CHECK(GPUCreateCollectiveEXT(test.group, &info, &collective) == GPU_OK);
  GPUDestroyCollectiveEXT(collective);

  /* no way for a kernel to reach the other's memory */
  info.algorithm = GPU_COLLECTIVE_DIRECT_EXT;
  CHECK(GPUCreateCollectiveEXT(test.group, &info, &collective) == GPU_ERROR_UNSUPPORTED && !collective);
  info.algorithm = GPU_COLLECTIVE_AUTO_EXT;
  info.dataType  = GPU_TENSOR_DATA_TYPE_I32_EXT;
  info.reduceOp  = GPU_COLLECTIVE_AVERAGE_EXT;
  CHECK(GPUCreateCollectiveEXT(test.group, &info, &collective) == GPU_ERROR_UNSUPPORTED);
  info.dataType = GPU_TENSOR_DATA_TYPE_I8_EXT;
  info.reduceOp = GPU_COLLECTIVE_SUM_EXT;
  CHECK(GPUCreateCollectiveEXT(test.group, &info, &collective) == GPU_ERROR_UNSUPPORTED);
  info.dataType     = GPU_TENSOR_DATA_TYPE_F32_EXT;
  info.elementCount = 1025u;
  CHECK(GPUCreateCollectiveEXT(test.group, &info, &collective) == GPU_ERROR_INVALID_ARGUMENT);
  info.elementCount = 512u;
  ranks[1].srcOffset = 8u;
  CHECK(GPUCreateCollectiveEXT(test.group, &info, &collective) == GPU_ERROR_INVALID_ARGUMENT);

  /* moved only: any offset, but not over itself */
  info.op = GPU_COLLECTIVE_BROADCAST_EXT;
  CHECK(GPUCreateCollectiveEXT(test.group, &info, &collective) == GPU_OK);
  GPUDestroyCollectiveEXT(collective);
  info.root = 1u;
  ranks[1].dst = ranks[1].src;
  CHECK(GPUCreateCollectiveEXT(test.group, &info, &collective) == GPU_ERROR_INVALID_ARGUMENT);
  info.root = 2u;
  CHECK(GPUCreateCollectiveEXT(test.group, &info, &collective) == GPU_ERROR_INVALID_ARGUMENT);
  info.root      = 0u;
  ranks[1].queue = test.devices[0].queues[0];
  CHECK(GPUCreateCollectiveEXT(test.group, &info, &collective) == GPU_ERROR_INVALID_ARGUMENT);

  GPUDestroyBuffer(ranks[0].src);
  GPUDestroyBuffer(ranks[0].dst);
  GPUDestroyBuffer(ranks[1].src);
  CHECK(fakeCudaErrors() == 0u);

  return true;
}

typedef struct WorkDevice {
  GPUBindGroup *fill[2]; /* params, buffers: in to src */
  GPUBindGroup *more[2]; /* in to other */
  GPUBindGroup *use[2];  /* dst to out */
  GPUBuffer    *params;
  GPUBuffer    *in;
  GPUBuffer    *src;
  GPUBuffer    *other;
  GPUBuffer    *dst;
  GPUBuffer    *out;
} WorkDevice;

static bool
createWork(GroupTest *test, uint32_t device, GPUBuffer *params, GPUBuffer *in, GPUBuffer *out, GPUBindGroup **groups) {
  GPUBindGroupCreateInfo info       = {0};
  GPUBindGroupEntry      entries[2] = {{0}};
  GroupDevice           *native;

  native                   = &test->devices[device];
  entries[0].bindingType   = GPU_BINDING_UNIFORM_BUFFER;
  entries[0].buffer.buffer = params;
  entries[0].buffer.size   = 8u;
  info.chain.sType         = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  info.chain.structSize    = sizeof(info);
  info.layout              = native->layout->bindGroupLayouts[0];
  info.pEntries            = entries;
  info.entryCount          = 1u;
  CHECK(GPUCreateBindGroup(native->device, &info, &groups[0]) == GPU_OK);

  entries[0].bindingType   = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
  entries[0].buffer.buffer = in;
  entries[0].buffer.size   = in->sizeBytes;
  entries[1].binding       = 1u;
  entries[1].bindingType   = GPU_BINDING_STORAGE_BUFFER;
  entries[1].buffer.buffer = out;
  entries[1].buffer.size   = out->sizeBytes;
  info.layout              = native->layout->bindGroupLayouts[1];
  info.entryCount          = 2u;
  CHECK(GPUCreateBindGroup(native->device, &info, &groups[1]) == GPU_OK);

  return true;
}

static bool
submitWork(GroupDevice   *device,
           GPUBindGroup **groups,
           GPUSemaphore  *wait,
           uint64_t       waitValue,
           GPUSemaphore  *signal,
           uint64_t       signalValue) {
  GPUQueueSubmitExInfo    info       = {0};
  GPUQueueSemaphoreWait   waitInfo   = {0};
  GPUQueueSemaphoreSignal signalInfo = {0};
  GPUComputePassEncoder  *pass;
  GPUCommandBuffer       *cmdb;
  uint32_t                offset;

  offset = 0u;
  CHECK(GPUAcquireCommandBuffer(device->queues[0], "work", &cmdb) == GPU_OK);
  CHECK(pass = GPUBeginComputePass(cmdb, "work"));
  GPUBindComputePipeline(pass, device->pipeline);
  GPUBindComputeGroup(pass, 0u, groups[0], 1u, &offset);
  GPUBindComputeGroup(pass, 1u, groups[1], 0u, NULL);
  GPUDispatch(pass, OVERLAP_COUNT / WORK_BLOCK_SIZE, 1u, 1u);
  GPUEndComputePass(pass);

  waitInfo.semaphore      = wait;
  waitInfo.value          = waitValue;
  waitInfo.waitStages     = GPU_STAGE_COMPUTE;
  signalInfo.semaphore    = signal;
  signalInfo.value        = signalValue;
  info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
  info.chain.structSize   = sizeof(info);
  info.ppCommandBuffers   = &cmdb;
  info.commandBufferCount = 1u;
  info.pWaits             = wait ? &waitInfo : NULL;
  info.waitCount          = wait ? 1u : 0u;
  info.pSignals           = signal ? &signalInfo : NULL;
  info.signalCount        = signal ? 1u : 0u;
  CHECK(GPUQueueSubmitEx(device->queues[0], &info) == GPU_OK);

  return true;
}

/* reductions go before what a long kernel still has to start, and it doesn't
 * wait for the links to take what they store. the vendor's library launches its
 * own as it likes */
static bool
checkPriorities(void) {
  const FakeOp *ops;
  uint32_t      count;
  uint32_t      reductions;
  uint32_t      i;
  bool          reduction;
  bool          library;

  ops        = fakeCudaOps(&count);
  reductions = 0u;

  for (i = 0u; i < count; i++) {
    if (ops[i].kind != FAKE_OP_KERNEL)
      continue;

    reduction   = strcmp(ops[i].name, "scaled") != 0;
    library     = strncmp(ops[i].name, "library", 7u) == 0;
    reductions += reduction;
    CHECK(ops[i].priority == (reduction ? FAKE_FIRST_PRIORITY : 0));
    CHECK(library || ops[i].remote == reduction);
  }

  CHECK(reductions > 0u);

  return true;
}

/* every device fills its src, the group reduces, and each uses the result;
 * meanwhile each has other work. beside: the collective is on the other
 * queue, or in line with the work. outSpan: all of it, in virtual time */
static bool
runWork(GroupTest                *test,
        WorkDevice               *work,
        GPUCollectiveAlgorithmEXT algorithm,
        bool                      beside,
        double                   *outSpan) {
  GPUCollectiveRankSubmitEXT submits[FAKE_MAX_DEVICES] = {{0}};
  GPUQueueSemaphoreWait      waits[FAKE_MAX_DEVICES]   = {{0}};
  GPUQueueSemaphoreSignal    signals[FAKE_MAX_DEVICES] = {{0}};
  GPUCollectiveRankEXT       ranks[FAKE_MAX_DEVICES]   = {{0}};
  GPUCollectiveCreateInfoEXT info                      = {0};
  GPUFenceCreateInfo         fenceInfo                 = {0};
  GPUSemaphore              *timeline[FAKE_MAX_DEVICES];
  GPUFence                  *fences[FAKE_MAX_DEVICES];
  GPUCollectiveEXT          *collective;
  float                     *data;
  uint64_t                   size;
  uint32_t                   count;
  uint32_t                   slow;
  uint32_t                   round;
  uint32_t                   i;
  uint32_t                   j;
  float                      sum;

  count                      = test->deviceCount;
  size                       = (uint64_t)OVERLAP_COUNT * sizeof(float);
  fenceInfo.chain.sType      = GPU_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  fenceInfo.chain.structSize = sizeof(fenceInfo);
  info.chain.sType           = GPU_STRUCTURE_TYPE_COLLECTIVE_CREATE_INFO_EXT;
  info.chain.structSize      = sizeof(info);
  info.pRanks                = ranks;
  info.elementCount          = OVERLAP_COUNT;
  info.dataType              = GPU_TENSOR_DATA_TYPE_F32_EXT;
  info.algorithm             = algorithm;
  CHECK(data = malloc(size));
  CHECK(GPUCreateGroupSemaphoreEXT(test->group, NULL, timeline) == GPU_OK);

  for (i = 0u; i < count; i++) {
    ranks[i].queue         = test->devices[i].queues[beside ? 1 : 0];
    ranks[i].src           = work[i].src;
    ranks[i].dst           = work[i].dst;
    waits[i].semaphore     = timeline[i];
    waits[i].waitStages    = GPU_STAGE_COMPUTE;
    signals[i].semaphore   = timeline[i];
    submits[i].pWaits      = &waits[i];
    submits[i].waitCount   = 1u;
    submits[i].pSignals    = &signals[i];
    submits[i].signalCount = 1u;
    CHECK(GPUCreateFence(test->devices[i].device, &fenceInfo, &fences[i]) == GPU_OK);
    submits[i].fence = fences[i];
  }

  CHECK(GPUCreateCollectiveEXT(test->group, &info, &collective) == GPU_OK);
  slow = 0u;

  for (round = 0u; round < 3u; round++) {
    for (i = 0u; i < count; i++) {
      for (j = 0u; j < OVERLAP_COUNT; j++) {
        data[j] = (float)((j + i + round) & 255u);
      }

      CHECK(groupTestWrite(test, i, work[i].in, data, size));
      GPUResetFence(fences[i]);
    }

    fakeCudaClearOps();
    fakeCudaHold(true);

    /* one timeline: ranks fill in order, then signal in order */
    for (i = 0u; i < count; i++) {
      waits[i].value   = (uint64_t)round * 2u * count + i + 1u;
      signals[i].value = (uint64_t)round * 2u * count + count + i + 1u;
      CHECK(submitWork(&test->devices[i], work[i].fill, NULL, 0u, timeline[i], waits[i].value));
    }

    for (i = 0u; i < count && beside; i++) {
      CHECK(submitWork(&test->devices[i], work[i].more, NULL, 0u, NULL, 0u));
    }

    CHECK(GPUSubmitCollectiveEXT(collective, submits) == GPU_OK);

    for (i = 0u; i < count && !beside; i++) {
      CHECK(submitWork(&test->devices[i], work[i].more, NULL, 0u, NULL, 0u));
    }

    for (i = 0u; i < count; i++) {
      CHECK(submitWork(&test->devices[i], work[i].use, timeline[i], signals[i].value, NULL, 0u));
    }

    slow = fakeCudaSlowCalls();
    fakeCudaHold(false);

    for (i = 0u; i < count; i++) {
      CHECK(GPUWaitFence(fences[i], UINT64_MAX) == GPU_OK);
    }

    CHECK(groupTestWait(test));
  }

  CHECK(slow == 0u && fakeCudaErrors() == 0u && checkPriorities());
  *outSpan = groupTestSpan();

  for (i = 0u; i < count; i++) {
    CHECK(groupTestRead(test, i, work[i].out, data, size));

    for (j = 0u; j < OVERLAP_COUNT; j++) {
      sum = 0.0f;

      for (round = 0u; round < count; round++) {
        sum += (float)((j + round + 2u) & 255u) * 2.0f;
      }

      CHECK(data[j] == sum * 2.0f);
    }

    GPUDestroyFence(fences[i]);
    GPUDestroySemaphore(timeline[i]);
  }

  GPUDestroyCollectiveEXT(collective);
  free(data);

  return true;
}

/* the same work with the collective in line, and beside it */
static bool
checkOverlap(const char               *name,
             const FakeTopology       *topology,
             const char               *artifact,
             GPUCollectiveAlgorithmEXT algorithm) {
  WorkDevice work[FAKE_MAX_DEVICES];
  GroupTest  test;
  double     line;
  double     beside;
  double     none;
  uint64_t   size;
  uint32_t   i;

  size = (uint64_t)OVERLAP_COUNT * sizeof(float);
  CHECK(groupTestCreate(&test, topology, artifact, "scaled"));

  for (i = 0u; i < test.deviceCount; i++) {
    CHECK(work[i].params = groupTestBuffer(&test, i, 16u, GPU_BUFFER_USAGE_UNIFORM));
    CHECK(work[i].in = groupTestBuffer(&test, i, size, GPU_BUFFER_USAGE_STORAGE));
    CHECK(work[i].src = groupTestBuffer(&test, i, size, GPU_BUFFER_USAGE_STORAGE));
    CHECK(work[i].other = groupTestBuffer(&test, i, size, GPU_BUFFER_USAGE_STORAGE));
    CHECK(work[i].dst = groupTestBuffer(&test, i, size, GPU_BUFFER_USAGE_STORAGE));
    CHECK(work[i].out = groupTestBuffer(&test, i, size, GPU_BUFFER_USAGE_STORAGE));
    CHECK(createWork(&test, i, work[i].params, work[i].in, work[i].src, work[i].fill));
    CHECK(createWork(&test, i, work[i].params, work[i].in, work[i].other, work[i].more));
    CHECK(createWork(&test, i, work[i].params, work[i].dst, work[i].out, work[i].use));
  }

  /* what the collective takes: all but the three kernels. then kernels of
   * that time: beside each other, one of the two is for free */
  workNanoseconds = 20000.0;
  CHECK(runWork(&test, work, algorithm, false, &none));
  none            = none - 3.0 * workNanoseconds;
  workNanoseconds = none;
  CHECK(runWork(&test, work, algorithm, false, &line));
  CHECK(runWork(&test, work, algorithm, true, &beside));
  CHECK(none > 0.0 && line - beside > 0.8 * none);
  /* the library's part isn't copies */
  CHECK(algorithm == GPU_COLLECTIVE_LIBRARY_EXT || groupTestOverlap(-1) > 0.0);

  for (i = 0u; i < test.deviceCount; i++) {
    GPUDestroyBindGroup(work[i].fill[0]);
    GPUDestroyBindGroup(work[i].fill[1]);
    GPUDestroyBindGroup(work[i].more[0]);
    GPUDestroyBindGroup(work[i].more[1]);
    GPUDestroyBindGroup(work[i].use[0]);
    GPUDestroyBindGroup(work[i].use[1]);
    GPUDestroyBuffer(work[i].params);
    GPUDestroyBuffer(work[i].in);
    GPUDestroyBuffer(work[i].src);
    GPUDestroyBuffer(work[i].other);
    GPUDestroyBuffer(work[i].dst);
    GPUDestroyBuffer(work[i].out);
  }

  CHECK(groupTestDestroy(&test));
  printf("%s: beside the work, %.0f%% of the collective's time is hidden\n", name, (line - beside) / none * 100.0);

  return true;
}

/* four devices whose neighbours are joined by links and the others by the bus */
static void
topologyLoop(FakeTopology *topology) {
  uint32_t i;
  uint32_t j;

  fakeTopologyBus(topology, 4u, true);

  for (i = 0u; i < 4u; i++) {
    j                      = (i + 1u) % 4u;
    topology->links[i][j]  = 2u;
    topology->links[j][i]  = 2u;
  }
}

/* two pairs, each joined; none reaches the other */
static void
topologyIslands(FakeTopology *topology) {
  uint32_t i;
  uint32_t j;

  fakeTopologyBus(topology, 4u, true);

  for (i = 0u; i < 4u; i++) {
    for (j = 0u; j < 4u; j++) {
      topology->links[i][j] = i != j && i % 2u == j % 2u ? 4u : 0u;
      topology->peer[i][j]  = i != j && i % 2u == j % 2u;
    }
  }
}

int
main(int argc, char **argv) {
  static const uint32_t switched[] = {1u, 2u, 3u, 8u, 16u};
  FakeTopology          topology;
  char                  name[32];
  uint32_t              i;

  if (argc != 2) {
    fprintf(stderr, "usage: gpu-cuda-collective-test artifact.us\n");
    return 1;
  }

  for (i = 0u; i < sizeof(reduceKernels) / sizeof(reduceKernels[0]); i++) {
    fakeCudaAddKernel(&reduceKernels[i]);
  }

  fakeCudaAddKernel(&workKernel);

  /* the others are at the next one by then */
  exchangeTaking = 20000.0;

  for (i = 0u; i < sizeof(switched) / sizeof(switched[0]); i++) {
    fakeTopologySwitch(&topology, switched[i], 18u);
    snprintf(name, sizeof(name), "switch, %u devices", switched[i]);

    if (!checkValues(name, &topology))
      return 1;
  }

  /* all of a device's streams on one queue */
  fakeTopologySwitch(&topology, 4u, 18u);
  topology.channels = 1u;

  if (!checkValues("switch, one queue a device", &topology) || !checkExchangeStop() || !checkExchangeWrites()
      || !checkExchangeSemaphores() || !checkExchangeOrder() || !checkExchangeChoice()) {
    return 1;
  }

  puts("exchanges ok");
  topologyLoop(&topology);

  if (!checkValues("links between neighbours", &topology)
      || !checkOverlap("links between neighbours", &topology, argv[1], GPU_COLLECTIVE_AUTO_EXT)) {
    return 1;
  }

  topologyIslands(&topology);

  if (!checkValues("two islands", &topology))
    return 1;

  fakeTopologyBus(&topology, 8u, true);
  topology.peerLimit = 4u;

  if (!checkValues("bus, four peers at most", &topology))
    return 1;

  fakeTopologyBus(&topology, 4u, false);

  if (!checkValues("bus, no peers", &topology)
      || !checkOverlap("bus, no peers", &topology, argv[1], GPU_COLLECTIVE_AUTO_EXT))
    return 1;

  /* more targets than lanes: one goes on through another stage */
  fakeTopologyBus(&topology, 10u, false);

  if (!checkValues("bus, ten without peers", &topology))
    return 1;

  fakeTopologySwitch(&topology, 4u, 18u);

  if (!checkOverlap("switch, 4 devices", &topology, argv[1], GPU_COLLECTIVE_AUTO_EXT)
      || !checkOverlap("the library, 4 devices", &topology, argv[1], GPU_COLLECTIVE_LIBRARY_EXT) || !checkRefusals())
    return 1;

  puts("refusals ok");

  return 0;
}
