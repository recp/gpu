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

/* push constants as a kernel's last parameter, kernels launched in clusters,
 * and dispatches whose grids are in a buffer, over the fake driver */

#include "group_test.h"
#include "reduce.h"
#include "../../src/api/library_internal.h"

#include <pthread.h>
#include <stddef.h>
#include <time.h>

enum {
  VALUE_COUNT   = 1024u,
  BLOCK_SIZE    = 64u,
  GRID_LIMIT    = 1024u,
  STAGE_COUNT   = 5u,
  SLOT_BYTES    = 4u << 20, /* of a queue's pinned memory */
  SLOT_COUNT    = 4u,
  THREAD_COUNT  = 4u,
  THREAD_ROUNDS = 12u,
  OPEN_NS       = 50000000 /* until counts are written that a call may wait for */
};

typedef struct Scale {
  uint32_t offset;
  uint32_t count;
  float    factor;
} Scale;

/* where an indirect dispatch's counts come from */
typedef enum Source {
  SOURCE_KERNEL,  /* a dispatch before it */
  SOURCE_COPY,    /* a copy before it */
  SOURCE_ADDRESS, /* a dispatch, and the buffer's address can be anywhere */
  SOURCE_PEER,    /* the host, to another device's memory */
  SOURCE_STORAGE, /* the host, to a buffer that a kernel can write */
  SOURCE_HOST,    /* the host, and nobody else can */
  SOURCE_COUNT
} Source;

/* what has to wait, or its caller has, behind a dispatch whose counts aren't there yet */
typedef enum Call {
  CALL_READ,
  CALL_WAIT,
  CALL_WRITE, /* more than the queue's pinned memory holds */
  CALL_UNPINNED_WRITE,
  CALL_GROUP,
  CALL_COLLECTIVE,
  CALL_COUNT
} Call;

typedef struct IndirectTest {
  GroupTest           group;
  GPUDevice          *device;
  GPUQueue           *queues[2];
  GPUComputePipeline *counting; /* writes counts */
  GPUBuffer          *numbers;  /* the counts it writes, as the host gives them */
  GPUBuffer          *args;     /* where they go */
  GPUBuffer          *stages[STAGE_COUNT];
  GPUBindGroup       *toArgs;
  GPUBindGroup       *steps[STAGE_COUNT - 1u]; /* from each stage to the next */
  GPUSemaphore       *timeline;
  uint32_t            errors; /* the device told */
} IndirectTest;

typedef struct IndirectThread {
  IndirectTest *test;
  pthread_t     thread;
  uint32_t      index;
  bool          ok;
} IndirectThread;

typedef struct ReadBack {
  GPUQueue  *queue;
  GPUBuffer *buffer;
  float      values[VALUE_COUNT];
  bool       given; /* the work it reads behind was submitted */
  bool       done;
} ReadBack;

static uint32_t gCluster[3]; /* the last launch's */
static uint32_t gGrids[GRID_LIMIT][3]; /* those that ran, in their order */
static uint32_t gGridCount;
static bool     gClosed; /* counts aren't written until it is false */

static uint32_t
pushedCount(const FakeCall *call) {
  const Scale *push;
  uint32_t    count;

  push  = call->params[2];
  count = call->grid[0] * call->grid[1] * call->grid[2] * BLOCK_SIZE;

  return count < push->count ? count : push->count;
}

static void
pushedDescribe(FakeCall *call) {
  const Scale *push;
  uint64_t    offset;
  uint64_t    size;

  push              = call->params[2];
  offset            = (uint64_t)push->offset * sizeof(float);
  size              = (uint64_t)pushedCount(call) * sizeof(float);
  call->accessCount = 2u;
  call->accesses[0] = (FakeAccess){.address = *(const uint64_t *)call->params[0] + offset, .size = size};
  call->accesses[1] = (FakeAccess){.address = *(const uint64_t *)call->params[1] + offset, .size = size, .write = true};
  memcpy(gCluster, call->cluster, sizeof(gCluster));
}

static void
pushedRun(FakeCall *call) {
  const Scale  *push;
  const float *values;
  float       *output;
  uint32_t     i;

  push   = call->params[2];
  values = (const float *)(uintptr_t)call->accesses[0].address;
  output = (float *)(uintptr_t)call->accesses[1].address;

  for (i = 0u; i < pushedCount(call); i++) {
    output[i] = values[i] * push->factor;
  }

  if (gGridCount < GRID_LIMIT)
    memcpy(gGrids[gGridCount++], call->grid, sizeof(gGrids[0]));
}

static void
countedRun(FakeCall *call) {
  const float *values;
  uint32_t    *counts;
  uint32_t     i;

  values = (const float *)(uintptr_t)call->accesses[0].address;
  counts = (uint32_t *)(uintptr_t)call->accesses[1].address;

  for (i = 0u; i < pushedCount(call); i++) {
    counts[i] = (uint32_t)values[i];
  }
}

/* its counts are its first parameter, and what it writes besides comes after them */
static void
countedFirstDescribe(FakeCall *call) {
  pushedDescribe(call);
  call->accesses[0].write = true;
}

static void
countedFirstRun(FakeCall *call) {
  const Scale *push;
  uint32_t    *counts;
  float       *output;
  uint32_t     i;

  push   = call->params[2];
  counts = (uint32_t *)(uintptr_t)call->accesses[0].address;
  output = (float *)(uintptr_t)call->accesses[1].address;

  for (i = 0u; i < pushedCount(call); i++) {
    counts[i] = 1u;
    output[i] = push->factor;
  }

  if (gGridCount < GRID_LIMIT)
    memcpy(gGrids[gGridCount++], call->grid, sizeof(gGrids[0]));
}

static bool
countedReady(FakeCall *call) {
  (void)call;

  return !__atomic_load_n(&gClosed, __ATOMIC_ACQUIRE);
}

static void
setClosed(bool closed) {
  __atomic_store_n(&gClosed, closed, __ATOMIC_RELEASE);
}

/* where the first device's shader reads and writes */
static bool
checkLaunch(const char     *artifact,
            const char     *entry,
            const uint32_t *cluster,
            uint32_t        inputDevice,
            uint32_t        outputDevice) {
  GPUBindGroupCreateInfo groupInfo  = {0};
  GPUBindGroupEntry      entries[2] = {0};
  GPUQueueSubmitInfo     submitInfo = {0};
  FakeTopology           topology;
  GroupTest              test;
  float                  values[VALUE_COUNT];
  Scale                   push;
  GroupDevice           *device;
  GPUComputePassEncoder *pass;
  GPUCommandBuffer      *cmdb;
  GPUBindGroup          *group;
  GPUBuffer             *input;
  GPUBuffer             *output;
  GPUBuffer             *bound[2];
  const FakeOp          *ops;
  uint32_t               count;
  uint32_t               x;
  uint32_t               i;

  fakeTopologySwitch(&topology, 2u, 18u);
  CHECK(groupTestCreate(&test, &topology, artifact, entry));

  device = &test.devices[0];
  CHECK(input = groupTestBuffer(&test, inputDevice, sizeof(values), GPU_BUFFER_USAGE_STORAGE));
  CHECK(output = groupTestBuffer(&test, outputDevice, sizeof(values), GPU_BUFFER_USAGE_STORAGE));
  bound[0] = input;
  bound[1] = output;
  CHECK(inputDevice == 0u || GPUCreatePeerBufferEXT(test.group, input, 0u, &bound[0]) == GPU_OK);
  CHECK(outputDevice == 0u || GPUCreatePeerBufferEXT(test.group, output, 0u, &bound[1]) == GPU_OK);

  for (i = 0u; i < VALUE_COUNT; i++) {
    values[i] = (float)i;
  }

  CHECK(groupTestWrite(&test, inputDevice, input, values, sizeof(values)));

  entries[0].bindingType     = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
  entries[0].buffer.buffer   = bound[0];
  entries[0].buffer.size     = sizeof(values);
  entries[1].binding         = 1u;
  entries[1].bindingType     = GPU_BINDING_STORAGE_BUFFER;
  entries[1].buffer.buffer   = bound[1];
  entries[1].buffer.size     = sizeof(values);
  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = device->layout->bindGroupLayouts[0];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = 2u;
  CHECK(GPUCreateBindGroup(device->device, &groupInfo, &group) == GPU_OK);

  /* a dispatch keeps the constants it was recorded with */
  CHECK(GPUAcquireCommandBuffer(device->queues[0], "launch", &cmdb) == GPU_OK);
  CHECK(pass = GPUBeginComputePass(cmdb, "launch"));
  GPUBindComputePipeline(pass, device->pipeline);
  GPUBindComputeGroup(pass, 0u, group, 0u, NULL);
  push.count = VALUE_COUNT / 4u;
  x          = push.count / BLOCK_SIZE;

  for (i = 0u; i < 4u; i++) {
    push.offset = i * push.count;
    push.factor = (float)(i + 1u);

    if (i == 0u) {
      GPUSetComputePushConstants(pass, 0u, sizeof(push), &push);
    } else {
      GPUSetComputePushConstants(pass, offsetof(Scale, offset), sizeof(push.offset), &push.offset);
      GPUSetComputePushConstants(pass, offsetof(Scale, factor), sizeof(push.factor), &push.factor);
    }

    GPUDispatch(pass, x, 1u, 1u);
  }

  GPUEndComputePass(pass);

  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.ppCommandBuffers   = &cmdb;
  submitInfo.commandBufferCount = 1u;
  CHECK(GPUQueueSubmit(device->queues[0], &submitInfo) == GPU_OK);
  CHECK(groupTestWait(&test));
  CHECK(groupTestRead(&test, outputDevice, output, values, sizeof(values)));
  CHECK(memcmp(gCluster, cluster, sizeof(gCluster)) == 0);

  /* only stores that leave the device are kept apart from the others' */
  ops = fakeCudaOps(&count);

  for (i = 0u; i < count; i++) {
    CHECK(ops[i].kind != FAKE_OP_KERNEL || ops[i].remote == (outputDevice != 0u));
  }

  for (i = 0u; i < VALUE_COUNT; i++) {
    CHECK(values[i] == (float)i * (float)(i / push.count + 1u));
  }

  /* a grid that doesn't divide into clusters */
  if (cluster[0] > 0u) {
    CHECK(GPUAcquireCommandBuffer(device->queues[0], "odd grid", &cmdb) == GPU_OK);
    CHECK(pass = GPUBeginComputePass(cmdb, "odd grid"));
    GPUBindComputePipeline(pass, device->pipeline);
    GPUBindComputeGroup(pass, 0u, group, 0u, NULL);
    GPUDispatch(pass, cluster[0] + 1u, 1u, 1u);
    GPUEndComputePass(pass);
    CHECK(GPUQueueSubmit(device->queues[0], &submitInfo) == GPU_ERROR_INVALID_ARGUMENT);
  }

  GPUDestroyBindGroup(group);

  if (inputDevice != 0u)
    GPUDestroyBuffer(bound[0]);

  if (outputDevice != 0u)
    GPUDestroyBuffer(bound[1]);

  GPUDestroyBuffer(input);
  GPUDestroyBuffer(output);

  return groupTestDestroy(&test);
}

/* kernels without tensor maps have nothing to share: they load as much as without clusters, and keep no source */
static bool
checkModules(const char *artifact, const char *entry) {
  static const char *const sizes[2] = {"0", "8"};
  FakeTopology             topology;
  GroupTest                test;
  uint32_t                 loaded[2];
  uint32_t                 i;

  fakeTopologySwitch(&topology, 1u, 0u);

  for (i = 0u; i < 2u; i++) {
    CHECK(setenv("GPU_CUDA_CLUSTER", sizes[i], 1) == 0);
    loaded[i] = fakeCudaSlowCalls();
    CHECK(groupTestCreate(&test, &topology, artifact, entry));
    loaded[i] = fakeCudaSlowCalls() - loaded[i];
    CHECK(!test.devices[0].library->_uslSource);
    CHECK(groupTestDestroy(&test));
  }

  CHECK(loaded[0] == loaded[1]);
  CHECK(unsetenv("GPU_CUDA_CLUSTER") == 0);

  return true;
}

/* a launch reads whole words of the push constants, which have to be there */
static bool
checkWords(const char *artifact) {
  GPUShaderPTXEntryView ptx;
  FakeTopology          topology;
  GroupTest             test;

  fakeTopologySwitch(&topology, 1u, 0u);
  CHECK(groupTestCreate(&test, &topology, artifact, "pushedSmall"));
  CHECK(getShaderLibraryPTXEntry(test.devices[0].library, "pushedSmall", &ptx));
  CHECK(ptx.paramCount == 3u && ptx.params[2].kind == GPUShaderPTXParamPushConstants);
  CHECK(ptx.params[2].dataSize == 8u && ptx.paramDataSize == 24u);

  return groupTestDestroy(&test);
}

static void
onDeviceError(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  (void)device;
  (void)error;
  __atomic_add_fetch((uint32_t *)userData, 1u, __ATOMIC_RELEASE);
}

static GPUBindGroup*
bindPair(IndirectTest *test, uint32_t device, GPUBuffer *input, GPUBuffer *output) {
  GPUBindGroupCreateInfo info       = {0};
  GPUBindGroupEntry      entries[2] = {0};
  GPUBindGroup          *group;

  entries[0].bindingType   = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
  entries[0].buffer.buffer = input;
  entries[0].buffer.size   = input->sizeBytes;
  entries[1].binding       = 1u;
  entries[1].bindingType   = GPU_BINDING_STORAGE_BUFFER;
  entries[1].buffer.buffer = output;
  entries[1].buffer.size   = output->sizeBytes;
  info.chain.sType         = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  info.chain.structSize    = sizeof(info);
  info.layout              = test->group.devices[device].layout->bindGroupLayouts[0];
  info.pEntries            = entries;
  info.entryCount          = 2u;
  group                    = NULL;

  return GPUCreateBindGroup(test->group.handles[device], &info, &group) == GPU_OK ? group : NULL;
}

/* usage: of the buffer with the counts */
static bool
openIndirect(IndirectTest *test, const char *artifact, const char *entry, uint32_t devices, GPUBufferUsageFlags usage) {
  GPUComputePipelineCreateInfo info = {0};
  FakeTopology                 topology;
  float                        values[VALUE_COUNT];
  uint32_t                     i;

  memset(test, 0, sizeof(*test));
  setClosed(false);
  fakeTopologySwitch(&topology, devices, devices > 1u ? 18u : 0u);

  /* several threads may use the others at a time */
  CHECK(groupTestCreateWith(&test->group,
                            &topology,
                            artifact,
                            entry,
                            (usage & GPU_BUFFER_USAGE_DEVICE_ADDRESS_EXT) != 0u ? GPU_FEATURE_BUFFER_DEVICE_ADDRESS
                                                                                : GPU_FEATURE_THREADED_UPLOADS));
  test->device          = test->group.devices[0].device;
  test->queues[0]       = test->group.devices[0].queues[0];
  test->queues[1]       = test->group.devices[0].queues[1];
  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = test->group.devices[0].layout->pipelineLayout;
  info.library          = test->group.devices[0].library;
  info.entryPoint       = "counted";
  CHECK(GPUCreateComputePipeline(test->device, &info, &test->counting) == GPU_OK);
  CHECK(GPUCreateSemaphore(test->device, NULL, &test->timeline) == GPU_OK);
  GPUSetDeviceErrorCallback(test->device, onDeviceError, &test->errors);

  CHECK(test->numbers = groupTestBuffer(&test->group, 0u, sizeof(values), GPU_BUFFER_USAGE_STORAGE));
  CHECK(test->args = groupTestBuffer(&test->group, 0u, sizeof(values), usage | GPU_BUFFER_USAGE_INDIRECT));

  if ((usage & GPU_BUFFER_USAGE_STORAGE) != 0u)
    CHECK(test->toArgs = bindPair(test, 0u, test->numbers, test->args));

  for (i = 0u; i < STAGE_COUNT; i++) {
    CHECK(test->stages[i] = groupTestBuffer(&test->group, 0u, sizeof(values), GPU_BUFFER_USAGE_STORAGE));
    CHECK(i == 0u || (test->steps[i - 1u] = bindPair(test, 0u, test->stages[i - 1u], test->stages[i])));
  }

  for (i = 0u; i < VALUE_COUNT; i++) {
    values[i] = (float)(i + 1u);
  }

  CHECK(groupTestWrite(&test->group, 0u, test->stages[0], values, sizeof(values)));
  gGridCount = 0u;

  return true;
}

static bool
closeIndirect(IndirectTest *test) {
  uint32_t i;

  CHECK(groupTestWait(&test->group));

  for (i = 0u; i < STAGE_COUNT - 1u; i++) {
    GPUDestroyBindGroup(test->steps[i]);
  }

  for (i = 0u; i < STAGE_COUNT; i++) {
    GPUDestroyBuffer(test->stages[i]);
  }

  if (test->toArgs)
    GPUDestroyBindGroup(test->toArgs);

  GPUDestroyBuffer(test->args);
  GPUDestroyBuffer(test->numbers);
  GPUDestroySemaphore(test->timeline);
  GPUDestroyComputePipeline(test->counting);

  return groupTestDestroy(&test->group);
}

static GPUComputePassEncoder*
beginPass(GPUQueue *queue, GPUCommandBuffer **outCommand) {
  *outCommand = NULL;

  return GPUAcquireCommandBuffer(queue, "indirect", outCommand) == GPU_OK ? GPUBeginComputePass(*outCommand, "indirect")
                                                                          : NULL;
}

/* the next dispatches multiply the group's values */
static void
bindStep(IndirectTest *test, GPUComputePassEncoder *pass, GPUBindGroup *group, float factor) {
  Scale push = {0u, VALUE_COUNT, 0.0f};

  push.factor = factor;
  GPUBindComputePipeline(pass, test->group.devices[0].pipeline);
  GPUBindComputeGroup(pass, 0u, group, 0u, NULL);
  GPUSetComputePushConstants(pass, 0u, sizeof(push), &push);
}

/* a dispatch that writes the counts */
static void
recordCounting(IndirectTest *test, GPUComputePassEncoder *pass) {
  const Scale push = {0u, VALUE_COUNT, 0.0f};

  GPUBindComputePipeline(pass, test->counting);
  GPUBindComputeGroup(pass, 0u, test->toArgs, 0u, NULL);
  GPUSetComputePushConstants(pass, 0u, sizeof(push), &push);
  GPUDispatch(pass, VALUE_COUNT / BLOCK_SIZE, 1u, 1u);
}

/* wait and signal: the timeline's values, 0: none. outFence: NULL, or one the caller destroys */
static GPUResult
submitStep(IndirectTest     *test,
           uint32_t          queue,
           GPUCommandBuffer *command,
           uint64_t          wait,
           uint64_t          signal,
           GPUFence        **outFence) {
  GPUQueueSemaphoreSignal signalInfo = {0};
  GPUQueueSemaphoreWait   waitInfo   = {0};
  GPUQueueSubmitExInfo    info       = {0};

  waitInfo.semaphore      = test->timeline;
  waitInfo.value          = wait;
  waitInfo.waitStages     = GPU_STAGE_COMPUTE;
  signalInfo.semaphore    = test->timeline;
  signalInfo.value        = signal;
  info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
  info.chain.structSize   = sizeof(info);
  info.ppCommandBuffers   = &command;
  info.commandBufferCount = 1u;
  info.pWaits             = &waitInfo;
  info.waitCount          = wait > 0u;
  info.pSignals           = &signalInfo;
  info.signalCount        = signal > 0u;

  if (outFence) {
    if (GPUCreateFence(test->device, NULL, outFence) != GPU_OK)
      return GPU_ERROR_OUT_OF_MEMORY;

    info.fence = *outFence;
  }

  return GPUQueueSubmitEx(test->queues[queue], &info);
}

static GPUResult
endFence(GPUFence *fence) {
  GPUResult result;

  result = GPUWaitFence(fence, UINT64_MAX);
  GPUDestroyFence(fence);

  return result;
}

/* the first grid's words, for the kernel that writes the counts */
static bool
giveNumbers(IndirectTest *test, uint32_t x, uint32_t y, uint32_t z) {
  float numbers[VALUE_COUNT] = {0.0f};

  numbers[0] = (float)x;
  numbers[1] = (float)y;
  numbers[2] = (float)z;

  return groupTestWrite(&test->group, 0u, test->numbers, numbers, sizeof(numbers));
}

/* counts that a kernel writes and a dispatch that takes them, from the first stage to the second */
static bool
recordIndirect(IndirectTest *test, uint32_t queue, GPUCommandBuffer **outCommand) {
  GPUComputePassEncoder *pass;

  CHECK(pass = beginPass(test->queues[queue], outCommand));
  recordCounting(test, pass);
  bindStep(test, pass, test->steps[0], 2.0f);
  GPUDispatchIndirect(pass, test->args, 0u);
  GPUEndComputePass(pass);

  return true;
}

/* a dispatch by the counts as they are, from the first stage to the second */
static bool
recordArgs(IndirectTest *test, GPUCommandBuffer **outCommand) {
  GPUComputePassEncoder *pass;

  CHECK(pass = beginPass(test->queues[0], outCommand));
  bindStep(test, pass, test->steps[0], 2.0f);
  GPUDispatchIndirect(pass, test->args, 0u);
  GPUEndComputePass(pass);

  return true;
}

static bool
recordStep(IndirectTest *test, uint32_t queue, uint32_t step, float factor, GPUCommandBuffer **outCommand) {
  GPUComputePassEncoder *pass;

  CHECK(pass = beginPass(test->queues[queue], outCommand));
  bindStep(test, pass, test->steps[step], factor);
  GPUDispatch(pass, VALUE_COUNT / BLOCK_SIZE, 1u, 1u);
  GPUEndComputePass(pass);

  return true;
}

/* the first count values are the first stage's times factor. what is behind them isn't looked at */
static bool
stageIs(IndirectTest *test, uint32_t queue, uint32_t stage, uint32_t count, float factor) {
  float    values[VALUE_COUNT];
  uint32_t i;

  CHECK(GPUQueueReadBuffer(test->queues[queue], test->stages[stage], 0u, values, sizeof(values)) == GPU_OK);

  for (i = 0u; i < count; i++) {
    CHECK(values[i] == (float)(i + 1u) * factor);
  }

  return true;
}

static uint32_t
opCount(FakeOpKind kind, const char *name, int dstDevice) {
  const FakeOp *ops;
  uint32_t      count;
  uint32_t      found;
  uint32_t      i;

  ops   = fakeCudaOps(&count);
  found = 0u;

  for (i = 0u; i < count; i++) {
    found += ops[i].kind == kind
             && (kind == FAKE_OP_KERNEL ? strcmp(ops[i].name, name) == 0 : ops[i].dstDevice == dstDevice);
  }

  return found;
}

/* single and batched dispatches, with empty grids among them, between two that aren't indirect */
static bool
checkGrids(const char *artifact, const char *entry, Source source) {
  static const uint32_t grids[6][3] = {
    {4u, 1u, 1u}, {0u, 1u, 1u}, {2u, 2u, 1u}, {2u, 1u, 0u}, {6u, 1u, 2u}, {8u, 1u, 1u}
  };
  static const uint32_t expected[6][3] = {
    {2u, 1u, 1u}, {4u, 1u, 1u}, {2u, 2u, 1u}, {6u, 1u, 2u}, {8u, 1u, 1u}, {10u, 1u, 1u}
  };
  static const GPUBufferUsageFlags usages[SOURCE_COUNT] = {
    [SOURCE_KERNEL]  = GPU_BUFFER_USAGE_STORAGE,
    [SOURCE_ADDRESS] = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_DEVICE_ADDRESS_EXT,
    [SOURCE_STORAGE] = GPU_BUFFER_USAGE_STORAGE
  };
  GPUBufferCopyRegion     region = {0};
  IndirectTest            test;
  GPUTransferPassEncoder *copies;
  GPUComputePassEncoder  *pass;
  GPUCommandBuffer       *command;
  GPUBuffer              *peer;
  GPUBuffer              *args;
  const FakeOp           *ops;
  float                   numbers[VALUE_COUNT] = {0.0f};
  uint32_t                counts[VALUE_COUNT]  = {0u};
  uint32_t                count;
  uint32_t                first;
  uint32_t                i;
  uint32_t                j;

  CHECK(openIndirect(&test, artifact, entry, 2u, usages[source]));
  args = test.args;
  peer = NULL;

  if (source == SOURCE_PEER) {
    CHECK(peer = groupTestBuffer(&test.group, 1u, sizeof(counts), GPU_BUFFER_USAGE_INDIRECT));
    CHECK(GPUCreatePeerBufferEXT(test.group.group, peer, 0u, &args) == GPU_OK);
  }

  /* five of them 20 bytes apart, and one far from them */
  for (i = 0u; i < 6u; i++) {
    for (j = 0u; j < 3u; j++) {
      counts[(i < 5u ? 2u + i * 5u : 800u) + j]  = grids[i][j];
      numbers[(i < 5u ? 2u + i * 5u : 800u) + j] = (float)grids[i][j];
    }
  }

  if (source == SOURCE_PEER) {
    CHECK(groupTestWrite(&test.group, 1u, peer, counts, sizeof(counts)));
  } else if (source == SOURCE_HOST || source == SOURCE_STORAGE) {
    CHECK(groupTestWrite(&test.group, 0u, args, counts, sizeof(counts)));
  } else {
    /* a copy takes the counts as they are, the kernel makes them of floats */
    CHECK(groupTestWrite(&test.group,
                         0u,
                         test.numbers,
                         source == SOURCE_COPY ? (const void *)counts : (const void *)numbers,
                         sizeof(counts)));
  }

  fakeCudaClearOps();
  gGridCount = 0u;

  if (source == SOURCE_COPY) {
    CHECK(GPUAcquireCommandBuffer(test.queues[0], "indirect", &command) == GPU_OK);
    CHECK(copies = GPUBeginTransferPass(command, "counts"));
    region.sizeBytes = sizeof(counts);
    GPUCopyBufferToBuffer(copies, test.numbers, args, &region);
    GPUEndTransferPass(copies);
    CHECK(pass = GPUBeginComputePass(command, "indirect"));
  } else {
    CHECK(pass = beginPass(test.queues[0], &command));
  }

  if (source == SOURCE_KERNEL || source == SOURCE_ADDRESS)
    recordCounting(&test, pass);

  bindStep(&test, pass, test.steps[0], 3.0f);
  GPUDispatch(pass, 2u, 1u, 1u);
  GPUMultiDispatchIndirect(pass, args, 2u * sizeof(uint32_t), 5u, 5u * sizeof(uint32_t));
  GPUDispatchIndirect(pass, args, 800u * sizeof(uint32_t));
  GPUDispatch(pass, 10u, 1u, 1u);
  GPUEndComputePass(pass);

  /* on a device that does nothing yet, the submit gives what it can and returns */
  fakeCudaHold(true);
  CHECK(submitStep(&test, 0u, command, 0u, 0u, NULL) == GPU_OK);
  CHECK(fakeCudaStreamWaits() == 0u);

  if (source == SOURCE_HOST) {
    CHECK(opCount(FAKE_OP_KERNEL, entry, 0) == 6u);
    CHECK(opCount(FAKE_OP_COPY, NULL, FAKE_HOST) == 0u);
  } else {
    /* the counts are on their way as early as they can be: right after what writes them, or if that can be any dispatch
     * right before the one that takes them */
    CHECK(opCount(FAKE_OP_KERNEL, entry, 0) == 1u);
    CHECK(opCount(FAKE_OP_COPY, NULL, FAKE_HOST) == (source == SOURCE_ADDRESS ? 1u : 2u));
    ops = fakeCudaOps(&count);

    for (i = 0u; i < count && (ops[i].kind != FAKE_OP_COPY || ops[i].dstDevice != FAKE_HOST); i++) {}
    first = i;
    for (i = 0u; i < count && (ops[i].kind != FAKE_OP_KERNEL || strcmp(ops[i].name, entry) != 0); i++) {}

    CHECK(source == SOURCE_ADDRESS ? i < first : first < i);
  }

  fakeCudaHold(false);
  CHECK(groupTestWait(&test.group));
  CHECK(gGridCount == 6u);

  for (i = 0u; i < 6u; i++) {
    CHECK(memcmp(gGrids[i], expected[i], sizeof(expected[i])) == 0);
  }

  CHECK(stageIs(&test, 0u, 1u, 12u * BLOCK_SIZE, 3.0f));
  CHECK(opCount(FAKE_OP_KERNEL, entry, 0) == 6u);
  CHECK(test.errors == 0u);

  if (peer) {
    GPUDestroyBuffer(args);
    GPUDestroyBuffer(peer);
  }

  return closeIndirect(&test);
}

/* more counts than a command has room for at first: side by side, far from each other, and written between
 * dispatches */
static bool
checkManyGrids(const char *artifact) {
  GPUBufferCopyRegion     region = {0};
  IndirectTest            test;
  GPUTransferPassEncoder *copies;
  GPUComputePassEncoder  *pass;
  GPUCommandBuffer       *command;
  GPUBuffer              *args;
  uint32_t               *counts;
  uint32_t                round;
  uint32_t                i;

  CHECK(openIndirect(&test, artifact, "pushed", 1u, GPU_BUFFER_USAGE_STORAGE));
  CHECK(args = groupTestBuffer(&test.group, 0u, 64u * 1024u, GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_INDIRECT));
  CHECK(counts = calloc(16u, 1024u * sizeof(*counts)));

  for (i = 0u; i < 400u; i++) {
    counts[i * 3u] = i % 7u + 1u;
    counts[i * 3u + 1u] = counts[i * 3u + 2u] = 1u;
  }

  for (i = 0u; i < 30u; i++) {
    counts[2048u + i * 256u]      = i + 1u;
    counts[2048u + i * 256u + 1u] = counts[2048u + i * 256u + 2u] = 1u;
  }

  CHECK(groupTestWrite(&test.group, 0u, args, counts, 64u * 1024u));
  CHECK(giveNumbers(&test, 5u, 1u, 1u));

  /* the command is used again, and has its room then */
  for (round = 0u; round < 20u; round++) {
    gGridCount = 0u;
    CHECK(pass = beginPass(test.queues[0], &command));
    bindStep(&test, pass, test.steps[0], 1.0f);

    for (i = 0u; i < 400u; i++) {
      GPUDispatchIndirect(pass, args, i * 3u * sizeof(uint32_t));
    }

    GPUMultiDispatchIndirect(pass, args, 2048u * sizeof(uint32_t), 30u, 1024u);

    /* the first counts again, and others that are written only now */
    recordCounting(&test, pass);
    bindStep(&test, pass, test.steps[0], 1.0f);
    GPUDispatchIndirect(pass, args, 0u);
    GPUDispatchIndirect(pass, test.args, 0u);
    GPUEndComputePass(pass);

    /* and the same words again, as a copy leaves them */
    CHECK(copies = GPUBeginTransferPass(command, "counts"));
    region.srcOffset = 6u * 3u * sizeof(uint32_t);
    region.sizeBytes = 3u * sizeof(uint32_t);
    GPUCopyBufferToBuffer(copies, args, test.args, &region);
    GPUEndTransferPass(copies);
    CHECK(pass = GPUBeginComputePass(command, "indirect"));
    bindStep(&test, pass, test.steps[0], 1.0f);
    GPUDispatchIndirect(pass, test.args, 0u);
    GPUEndComputePass(pass);
    CHECK(submitStep(&test, 0u, command, 0u, 0u, NULL) == GPU_OK);
    CHECK(groupTestWait(&test.group));
    CHECK(gGridCount == 433u && gGrids[430][0] == 1u && gGrids[431][0] == 5u && gGrids[432][0] == 7u);

    for (i = 0u; i < 430u; i++) {
      CHECK(gGrids[i][0] == (i < 400u ? i % 7u + 1u : i - 399u));
    }
  }

  free(counts);
  GPUDestroyBuffer(args);

  return closeIndirect(&test);
}

/* buffers beside each other that only the host writes: it has the counts of both */
static bool
checkNeighbours(const char *artifact) {
  static const uint32_t  counts[2][3] = {{3u, 1u, 1u}, {4u, 1u, 1u}};
  IndirectTest           test;
  GPUComputePassEncoder *pass;
  GPUCommandBuffer      *command;
  GPUBuffer             *buffers[2];
  uint32_t               i;

  CHECK(openIndirect(&test, artifact, "pushed", 1u, 0u));

  for (i = 0u; i < 2u; i++) {
    CHECK(buffers[i] = groupTestBuffer(&test.group, 0u, sizeof(counts[i]), GPU_BUFFER_USAGE_INDIRECT));
    CHECK(groupTestWrite(&test.group, 0u, buffers[i], counts[i], sizeof(counts[i])));
  }

  fakeCudaClearOps();
  gGridCount = 0u;
  CHECK(pass = beginPass(test.queues[0], &command));
  bindStep(&test, pass, test.steps[0], 1.0f);

  for (i = 0u; i < 4u; i++) {
    GPUDispatchIndirect(pass, buffers[i % 2u], 0u);
  }

  GPUEndComputePass(pass);
  CHECK(submitStep(&test, 0u, command, 0u, 0u, NULL) == GPU_OK);
  CHECK(opCount(FAKE_OP_COPY, NULL, FAKE_HOST) == 0u);
  CHECK(groupTestWait(&test.group));

  for (i = 0u; i < 4u; i++) {
    CHECK(gGridCount == 4u && gGrids[i][0] == counts[i % 2u][0]);
  }

  GPUDestroyBuffer(buffers[0]);
  GPUDestroyBuffer(buffers[1]);

  return closeIndirect(&test);
}

/* a buffer that is bound after the one with the counts doesn't hide that they are written */
static bool
checkOrder(const char *artifact) {
  const Scale                  push       = {0u, VALUE_COUNT, 2.0f};
  GPUBindGroupCreateInfo       groupInfo  = {0};
  GPUComputePipelineCreateInfo info       = {0};
  GPUBindGroupEntry            entries[2] = {0};
  IndirectTest                 test;
  GPUComputePassEncoder       *pass;
  GPUComputePipeline          *pipeline;
  GPUCommandBuffer            *command;
  GPUBindGroup                *group;
  const FakeOp                *ops;
  uint32_t                     count;
  uint32_t                     i;

  CHECK(openIndirect(&test, artifact, "pushed", 2u, GPU_BUFFER_USAGE_STORAGE));
  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = test.group.devices[0].layout->pipelineLayout;
  info.library          = test.group.devices[0].library;
  info.entryPoint       = "countedFirst";
  CHECK(GPUCreateComputePipeline(test.device, &info, &pipeline) == GPU_OK);

  for (i = 0u; i < 2u; i++) {
    entries[i].binding       = i;
    entries[i].bindingType   = GPU_BINDING_STORAGE_BUFFER;
    entries[i].buffer.buffer = i == 0u ? test.args : test.stages[1];
    entries[i].buffer.size   = entries[i].buffer.buffer->sizeBytes;
  }

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = test.group.devices[0].layout->bindGroupLayouts[1];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = 2u;
  CHECK(GPUCreateBindGroup(test.device, &groupInfo, &group) == GPU_OK);
  fakeCudaClearOps();
  gGridCount = 0u;

  CHECK(pass = beginPass(test.queues[0], &command));
  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 1u, group, 0u, NULL);
  GPUSetComputePushConstants(pass, 0u, sizeof(push), &push);
  GPUDispatch(pass, VALUE_COUNT / BLOCK_SIZE, 1u, 1u);
  GPUDispatchIndirect(pass, test.args, 0u);
  GPUEndComputePass(pass);
  CHECK(submitStep(&test, 0u, command, 0u, 0u, NULL) == GPU_OK);
  CHECK(groupTestWait(&test.group));
  CHECK(gGridCount == 2u && gGrids[1][0] == 1u && gGrids[1][1] == 1u && gGrids[1][2] == 1u);
  ops = fakeCudaOps(&count);

  /* counts are the device's own */
  for (i = 0u; i < count; i++) {
    CHECK(!ops[i].remote);
  }

  GPUDestroyBindGroup(group);
  GPUDestroyComputePipeline(pipeline);

  return closeIndirect(&test);
}

/* what can't run says so, and nothing of the next submit is lost with it */
static bool
checkRefused(const char *artifact) {
  GPUDeviceGroupSubmitInfoEXT groupInfo = {0};
  GPUQueueSubmitExInfo        info      = {0};
  IndirectTest                test;
  GPUCommandBuffer           *command;
  GPUFence                   *fence;
  uint32_t                    counts[3] = {2u, 1u, 1u};
  uint32_t                    i;

  /* a grid that doesn't divide into the clusters it has to run in, and one that is too large */
  for (i = 0u; i < 2u; i++) {
    CHECK(openIndirect(&test, artifact, i == 0u ? "pushedPair" : "pushed", 1u, GPU_BUFFER_USAGE_STORAGE));
    CHECK(giveNumbers(&test, 3u, i == 0u ? 1u : 70000u, 1u));
    CHECK(recordIndirect(&test, 0u, &command));
    CHECK(submitStep(&test, 0u, command, 0u, 0u, &fence) == GPU_OK);
    CHECK(endFence(fence) == GPU_ERROR_BACKEND_FAILURE);
    CHECK(__atomic_load_n(&test.errors, __ATOMIC_ACQUIRE) == 1u);
    CHECK(gGridCount == 0u);
    CHECK(giveNumbers(&test, 2u, 1u, 1u));
    CHECK(recordIndirect(&test, 0u, &command));
    CHECK(submitStep(&test, 0u, command, 0u, 0u, &fence) == GPU_OK);
    CHECK(endFence(fence) == GPU_OK);
    CHECK(stageIs(&test, 0u, 1u, 2u * BLOCK_SIZE, 2.0f));
    CHECK(closeIndirect(&test));
  }

  /* the host knows these: the submit itself fails */
  CHECK(openIndirect(&test, artifact, "pushedPair", 1u, 0u));
  counts[0] = 3u;
  CHECK(groupTestWrite(&test.group, 0u, test.args, counts, sizeof(counts)));
  CHECK(recordArgs(&test, &command));
  CHECK(submitStep(&test, 0u, command, 0u, 0u, NULL) == GPU_ERROR_BACKEND_FAILURE);

  /* a group's submit takes counts the host knows */
  counts[0] = 2u;
  CHECK(groupTestWrite(&test.group, 0u, test.args, counts, sizeof(counts)));
  CHECK(recordArgs(&test, &command));
  info.chain.sType           = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
  info.chain.structSize      = sizeof(info);
  info.ppCommandBuffers      = &command;
  info.commandBufferCount    = 1u;
  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO_EXT;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.ppQueues         = test.queues;
  groupInfo.pSubmits         = &info;
  groupInfo.queueCount       = 1u;
  CHECK(GPUSubmitDeviceGroupEXT(test.group.group, &groupInfo) == GPU_OK);
  CHECK(stageIs(&test, 0u, 1u, 2u * BLOCK_SIZE, 2.0f));
  CHECK(closeIndirect(&test));

  /* ... and no others. without pinned memory there is nowhere to read counts from */
  CHECK(openIndirect(&test, artifact, "pushed", 1u, GPU_BUFFER_USAGE_STORAGE));
  fakeCudaLimitPinned(0u);
  CHECK(recordIndirect(&test, 0u, &command));
  CHECK(submitStep(&test, 0u, command, 0u, 0u, NULL) == GPU_ERROR_OUT_OF_MEMORY);
  fakeCudaLimitPinned(UINT32_MAX);
  CHECK(recordIndirect(&test, 0u, &command));
  CHECK(GPUSubmitDeviceGroupEXT(test.group.group, &groupInfo) == GPU_ERROR_UNSUPPORTED);
  CHECK(gGridCount == 0u);

  return closeIndirect(&test);
}

static GPUTexture*
smallTexture(IndirectTest *test) {
  GPUTextureCreateInfo info = {0};
  GPUTexture          *texture;

  info.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.dimension        = GPU_TEXTURE_DIMENSION_2D;
  info.format           = GPU_FORMAT_RGBA8_UNORM;
  info.width            = 32u;
  info.height           = 32u;
  info.depthOrLayers    = 2u;
  info.mipLevelCount    = 1u;
  info.sampleCount      = 1u;
  info.usage            = GPU_TEXTURE_USAGE_COPY_DST;
  texture               = NULL;

  return GPUCreateTexture(test->device, &info, &texture) == GPU_OK ? texture : NULL;
}

/* a device waits for one that is behind its counts, by a timeline of the group whose handles go in between: the
 * signaller's before the other waits for it, or both after that, in either order */
static bool
checkGroupTimeline(const char *artifact) {
  const Scale            push = {0u, VALUE_COUNT, 3.0f};
  IndirectTest           test;
  IndirectTest           sides[2];
  GPUComputePassEncoder *pass;
  GPUCommandBuffer      *command;
  GPUSemaphore          *handles[2];
  GPUBindGroup          *group;
  GPUBuffer             *output;
  GPUBuffer             *peer;
  float                  values[VALUE_COUNT];
  uint32_t               round;
  uint32_t               i;

  CHECK(openIndirect(&test, artifact, "pushed", 2u, GPU_BUFFER_USAGE_STORAGE));
  CHECK(giveNumbers(&test, VALUE_COUNT / BLOCK_SIZE, 1u, 1u));
  CHECK(output = groupTestBuffer(&test.group, 1u, sizeof(values), GPU_BUFFER_USAGE_STORAGE));
  CHECK(GPUCreatePeerBufferEXT(test.group.group, test.stages[1], 1u, &peer) == GPU_OK);
  CHECK(group = bindPair(&test, 1u, peer, output));

  for (round = 0u; round < 3u; round++) {
    memset(values, 0, sizeof(values));
    CHECK(groupTestWrite(&test.group, 0u, test.stages[1], values, sizeof(values)));
    CHECK(GPUCreateGroupSemaphoreEXT(test.group.group, NULL, handles) == GPU_OK);
    sides[0]           = test;
    sides[0].timeline  = handles[0];
    sides[1]           = test;
    sides[1].timeline  = handles[1];
    sides[1].queues[0] = test.group.devices[1].queues[0];
    fakeCudaClearOps();
    setClosed(true);

    CHECK(recordIndirect(&test, 0u, &command));
    CHECK(submitStep(&sides[0], 0u, command, 0u, 1u, NULL) == GPU_OK);

    if (round == 0u)
      GPUDestroySemaphore(handles[0]);

    CHECK(pass = beginPass(sides[1].queues[0], &command));
    GPUBindComputePipeline(pass, test.group.devices[1].pipeline);
    GPUBindComputeGroup(pass, 0u, group, 0u, NULL);
    GPUSetComputePushConstants(pass, 0u, sizeof(push), &push);
    GPUDispatch(pass, VALUE_COUNT / BLOCK_SIZE, 1u, 1u);
    GPUEndComputePass(pass);
    CHECK(submitStep(&sides[1], 0u, command, 1u, 0u, NULL) == GPU_OK);

    if (round > 0u)
      GPUDestroySemaphore(handles[round - 1u]);

    GPUDestroySemaphore(handles[round < 2u]);
    CHECK(opCount(FAKE_OP_KERNEL, "pushed", 0) == 0u);
    setClosed(false);
    CHECK(groupTestRead(&test.group, 1u, output, values, sizeof(values)));

    for (i = 0u; i < VALUE_COUNT; i++) {
      CHECK(values[i] == (float)(i + 1u) * 2.0f * 3.0f);
    }
  }

  CHECK(test.errors == 0u);
  GPUDestroyBindGroup(group);
  GPUDestroyBuffer(peer);
  GPUDestroyBuffer(output);

  return closeIndirect(&test);
}

/* everything a queue is given behind counts that aren't there: the calls return, nothing overtakes, other queues wait
 * for what they were told to, and what is destroyed stays until it isn't used. pooled: memory isn't the driver's to
 * take back */
static bool
checkHeld(const char *artifact, bool pooled) {
  GPUTextureWriteRegion  region = {0};
  IndirectTest           test;
  GPUCommandBuffer      *commands[4];
  GPUComputePassEncoder *pass;
  GPUBindGroup          *toLarge;
  GPUBindGroup          *fromLarge;
  GPUTexture            *textures[2];
  GPUBuffer             *large;
  uint8_t                texels[31u * 128u];
  uint8_t                untouched[33u * 128u];
  const uint8_t         *written;
  float                  values[VALUE_COUNT];
  float                  value;
  uint64_t               size;
  uint32_t               round;
  uint32_t               i;

  CHECK(pooled || setenv("GPU_RESOURCE_POOL", "0", 1) == 0);
  CHECK(openIndirect(&test, artifact, "pushed", 1u, GPU_BUFFER_USAGE_STORAGE));
  CHECK(unsetenv("GPU_RESOURCE_POOL") == 0);
  CHECK(giveNumbers(&test, VALUE_COUNT / BLOCK_SIZE, 1u, 1u));
  region.width       = 32u;
  region.height      = 31u;
  region.depth       = 1u;
  region.layerCount  = 1u;
  region.bytesPerRow = 128u;
  region.y           = 1u;

  for (i = 0u; i < sizeof(texels); i++) {
    texels[i] = (uint8_t)(i * 7u + (i >> 8u) + 1u);
  }

  for (round = 0u; round < 3u; round++) {
    /* a buffer that is gone before it is used, and so is the first texture */
    CHECK(large = groupTestBuffer(&test.group, 0u, 4u * sizeof(values), GPU_BUFFER_USAGE_STORAGE));
    CHECK(toLarge = bindPair(&test, 0u, test.stages[1], large));
    CHECK(fromLarge = bindPair(&test, 0u, large, test.stages[2]));
    CHECK(textures[0] = smallTexture(&test));
    CHECK(textures[1] = smallTexture(&test));
    memcpy(untouched, fakeCudaArrayData(0u, &size), sizeof(untouched));
    CHECK(groupTestWait(&test.group));
    fakeCudaClearOps();
    gGridCount = 0u;
    setClosed(true);

    /* stage 1 = 2 x stage 0, by the counts */
    CHECK(recordIndirect(&test, 0u, &commands[0]));
    CHECK(submitStep(&test, 0u, commands[0], 0u, round * 3u + 1u, NULL) == GPU_OK);

    /* the other queue: large = 3 x stage 1 and stage 2 = 5 x large, and then the first: stage 3 = 7 x stage 2 */
    CHECK(pass = beginPass(test.queues[1], &commands[1]));
    bindStep(&test, pass, toLarge, 3.0f);
    GPUDispatch(pass, VALUE_COUNT / BLOCK_SIZE, 1u, 1u);
    bindStep(&test, pass, fromLarge, 5.0f);
    GPUDispatch(pass, VALUE_COUNT / BLOCK_SIZE, 1u, 1u);
    GPUEndComputePass(pass);
    CHECK(submitStep(&test, 1u, commands[1], round * 3u + 1u, round * 3u + 2u, NULL) == GPU_OK);
    GPUDestroyBindGroup(toLarge);
    GPUDestroyBindGroup(fromLarge);
    GPUDestroyBuffer(large);

    /* stage 0 is written over only then */
    for (i = 0u; i < VALUE_COUNT; i++) {
      values[i] = -1.0f;
    }

    CHECK(GPUQueueWriteBuffer(test.queues[0], test.stages[0], 0u, values, sizeof(values)) == GPU_OK);
    memset(values, 0xff, sizeof(values));

    /* each of these by itself: more and more is held, from where the last round ended */
    for (i = 0u; i < round * 30u; i++) {
      value = (float)(i + 100u);
      CHECK(GPUQueueWriteBuffer(test.queues[0], test.stages[0], i * sizeof(value), &value, sizeof(value)) == GPU_OK);
    }

    CHECK(recordStep(&test, 0u, 2u, 7.0f, &commands[2]));
    CHECK(submitStep(&test, 0u, commands[2], round * 3u + 2u, 0u, NULL) == GPU_OK);
    CHECK(GPUQueueWriteTexture(test.queues[0], textures[0], &region, texels, sizeof(texels)) == GPU_OK);
    region.baseArrayLayer = 1u;
    CHECK(GPUQueueWriteTexture(test.queues[0], textures[1], &region, texels, sizeof(texels)) == GPU_OK);
    region.baseArrayLayer = 0u;
    GPUDestroyTexture(textures[0]);

    /* and a submit that is only behind them: stage 4 = 11 x stage 3 */
    CHECK(recordStep(&test, 0u, 3u, 11.0f, &commands[3]));
    CHECK(submitStep(&test, 0u, commands[3], 0u, round * 3u + 3u, NULL) == GPU_OK);
    CHECK(gGridCount == 0u && fakeCudaStreamWaits() == 0u);
    CHECK(opCount(FAKE_OP_KERNEL, "pushed", 0) == 0u);
    CHECK(opCount(FAKE_OP_COPY, NULL, FAKE_HOST) == 1u && opCount(FAKE_OP_COPY, NULL, 0) == 0u);

    /* the last submits' signals go on without it */
    if (round == 2u) {
      GPUDestroySemaphore(test.timeline);
      CHECK(GPUCreateSemaphore(test.device, NULL, &test.timeline) == GPU_OK);
    }

    setClosed(false);

    CHECK(stageIs(&test, 0u, 4u, VALUE_COUNT, 2.0f * 3.0f * 5.0f * 7.0f * 11.0f));
    CHECK(gGridCount == 5u);
    CHECK(GPUQueueReadBuffer(test.queues[0], test.stages[0], 0u, values, sizeof(values)) == GPU_OK);

    for (i = 0u; i < VALUE_COUNT; i++) {
      CHECK(values[i] == (i < round * 30u ? (float)(i + 100u) : -1.0f));
      values[i] = (float)(i + 1u);
    }

    /* two layers of 32 rows, the first row of the second as it was */
    CHECK((written = fakeCudaArrayData(0u, &size)) && size == 2u * 32u * 128u);
    CHECK(memcmp(written + 33u * 128u, texels, sizeof(texels)) == 0);
    CHECK(memcmp(written, untouched, sizeof(untouched)) == 0);
    GPUDestroyTexture(textures[1]);
    CHECK(groupTestWrite(&test.group, 0u, test.stages[0], values, sizeof(values)));
  }

  CHECK(test.errors == 0u);

  return closeIndirect(&test);
}

/* a write that was held back failed, and no held submit came after it: the first who can tell does */
static bool
checkFailedWrite(const char *artifact) {
  IndirectTest      test;
  GPUCommandBuffer *command;
  GPUFence         *fence;
  float             values[VALUE_COUNT];
  uint32_t          i;

  CHECK(openIndirect(&test, artifact, "pushed", 1u, GPU_BUFFER_USAGE_STORAGE));
  CHECK(giveNumbers(&test, VALUE_COUNT / BLOCK_SIZE, 1u, 1u));

  for (i = 0u; i < 3u; i++) {
    setClosed(true);
    CHECK(recordIndirect(&test, 0u, &command));
    CHECK(submitStep(&test, 0u, command, 0u, 0u, &fence) == GPU_OK);
    memset(values, 0, sizeof(values));
    fakeCudaFailCopy();
    CHECK(GPUQueueWriteBuffer(test.queues[0], test.stages[2], 0u, values, sizeof(values)) == GPU_OK);
    setClosed(false);
    CHECK(endFence(fence) == GPU_OK);

    if (i == 0u) {
      CHECK(recordStep(&test, 0u, 0u, 1.0f, &command));
      CHECK(submitStep(&test, 0u, command, 0u, 0u, NULL) == GPU_ERROR_BACKEND_FAILURE);
    } else if (i == 1u) {
      CHECK(GPUQueueReadBuffer(test.queues[0], test.stages[2], 0u, values, sizeof(values))
            == GPU_ERROR_BACKEND_FAILURE);
    } else {
      CHECK(GPUDeviceWaitIdle(test.device) == GPU_ERROR_BACKEND_FAILURE);
    }

    /* once */
    CHECK(recordStep(&test, 0u, 0u, 4.0f, &command));
    CHECK(submitStep(&test, 0u, command, 0u, 0u, NULL) == GPU_OK);
    CHECK(stageIs(&test, 0u, 1u, VALUE_COUNT, 4.0f));
  }

  return closeIndirect(&test);
}

/* a launch, or a write, that the driver refuses after the submit was taken */
static bool
checkFailed(const char *artifact) {
  GPUQueueSemaphoreSignal signal = {0};
  GPUQueueSubmitExInfo    info   = {0};
  IndirectTest            test;
  GPUCommandBuffer       *commands[2];
  GPUCommandBuffer       *command;
  GPUFence               *fences[3];
  float                   value;
  uint32_t                i;

  for (i = 0u; i < 2u; i++) {
    CHECK(openIndirect(&test, artifact, "pushed", 1u, GPU_BUFFER_USAGE_STORAGE));
    CHECK(giveNumbers(&test, VALUE_COUNT / BLOCK_SIZE, 1u, 1u));
    CHECK(GPUCreateFence(test.device, NULL, &fences[0]) == GPU_OK);
    setClosed(true);

    /* the second one is the indirect dispatch's */
    if (i == 0u)
      fakeCudaFailLaunch(1u);

    CHECK(recordIndirect(&test, 0u, &commands[0]));
    CHECK(recordStep(&test, 0u, 1u, 3.0f, &commands[1]));
    signal.semaphore        = test.timeline;
    signal.value            = 1u;
    info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
    info.chain.structSize   = sizeof(info);
    info.ppCommandBuffers   = commands;
    info.commandBufferCount = 2u;
    info.pSignals           = &signal;
    info.signalCount        = 1u;
    info.fence              = fences[0];
    CHECK(GPUQueueSubmitEx(test.queues[0], &info) == GPU_OK);

    /* the counts' copy is given already: the next one is the write's, and what fails is the submit after it */
    if (i == 1u)
      fakeCudaFailCopy();

    value = 1.0f;
    CHECK(GPUQueueWriteBuffer(test.queues[0], test.stages[0], 0u, &value, sizeof(value)) == GPU_OK);
    CHECK(recordStep(&test, 0u, 0u, 5.0f, &command));
    CHECK(submitStep(&test, 0u, command, 0u, 0u, &fences[1]) == GPU_OK);

    /* who waits for the signal gets it */
    CHECK(recordStep(&test, 1u, 2u, 7.0f, &command));
    CHECK(submitStep(&test, 1u, command, 1u, 0u, &fences[2]) == GPU_OK);
    setClosed(false);
    CHECK(endFence(fences[0]) == (i == 0u ? GPU_ERROR_BACKEND_FAILURE : GPU_OK));
    CHECK(endFence(fences[1]) == (i == 0u ? GPU_OK : GPU_ERROR_BACKEND_FAILURE));
    CHECK(endFence(fences[2]) == GPU_OK);
    CHECK(groupTestWait(&test.group));
    CHECK(gGridCount == (i == 0u ? 2u : 3u));
    CHECK(__atomic_load_n(&test.errors, __ATOMIC_ACQUIRE) == (i == 0u ? 2u : 1u));
    CHECK(closeIndirect(&test));
  }

  return true;
}

static void
onCompleted(void *__restrict sender, GPUCommandBuffer *__restrict command) {
  const struct timespec moment = {.tv_nsec = 1000000};
  ReadBack             *read;

  (void)command;
  read = sender;

  while (!__atomic_load_n(&read->given, __ATOMIC_ACQUIRE)) {
    nanosleep(&moment, NULL);
  }

  setClosed(false);

  if (GPUQueueReadBuffer(read->queue, read->buffer, 0u, read->values, sizeof(read->values)) == GPU_OK)
    __atomic_store_n(&read->done, true, __ATOMIC_RELEASE);
}

/* a completion that reads what the other queue does only once this one's counts are there */
static bool
checkCompletion(const char *artifact) {
  IndirectTest      test;
  ReadBack          read = {0};
  GPUCommandBuffer *command;
  uint32_t          i;

  CHECK(openIndirect(&test, artifact, "pushed", 1u, GPU_BUFFER_USAGE_STORAGE));
  CHECK(giveNumbers(&test, VALUE_COUNT / BLOCK_SIZE, 1u, 1u));
  read.queue  = test.queues[1];
  read.buffer = test.stages[2];
  setClosed(true);
  CHECK(recordStep(&test, 0u, 2u, 1.0f, &command));
  GPUSetCommandBufferCompletionHandler(command, &read, onCompleted);
  CHECK(submitStep(&test, 0u, command, 0u, 0u, NULL) == GPU_OK);
  CHECK(recordIndirect(&test, 0u, &command));
  CHECK(submitStep(&test, 0u, command, 0u, 1u, NULL) == GPU_OK);
  CHECK(recordStep(&test, 1u, 1u, 3.0f, &command));
  CHECK(submitStep(&test, 1u, command, 1u, 0u, NULL) == GPU_OK);
  __atomic_store_n(&read.given, true, __ATOMIC_RELEASE);
  CHECK(groupTestWait(&test.group));
  CHECK(__atomic_load_n(&read.done, __ATOMIC_ACQUIRE));

  for (i = 0u; i < VALUE_COUNT; i++) {
    CHECK(read.values[i] == (float)(i + 1u) * 6.0f);
  }

  return closeIndirect(&test);
}

static void*
openSoon(void *unused) {
  const struct timespec moment = {.tv_nsec = OPEN_NS};

  (void)unused;
  nanosleep(&moment, NULL);
  setClosed(false);

  return NULL;
}

/* calls that need all of a queue's work in its stream. other: it is the other queue that holds, and signals what this
 * one's work waits for */
static bool
checkCall(const char *artifact, Call call, bool other) {
  GPUDeviceGroupSubmitInfoEXT groupInfo  = {0};
  GPUCollectiveCreateInfoEXT  createInfo = {0};
  GPUCollectiveRankSubmitEXT  rankInfo   = {0};
  GPUCollectiveRankEXT        rank       = {0};
  GPUQueueSemaphoreWait       wait       = {0};
  GPUQueueSubmitExInfo        info       = {0};
  IndirectTest                test;
  GPUCollectiveEXT           *collective;
  GPUCommandBuffer           *command;
  GPUBuffer                  *buffer;
  uint8_t                    *data;
  uint8_t                    *copy;
  pthread_t                   opener;
  size_t                      size;
  size_t                      i;

  CHECK(openIndirect(&test, artifact, "pushed", 1u, GPU_BUFFER_USAGE_STORAGE));
  CHECK(giveNumbers(&test, VALUE_COUNT / BLOCK_SIZE, 1u, 1u));
  collective = NULL;
  buffer     = NULL;
  data       = NULL;
  copy       = NULL;
  size       = (size_t)(SLOT_COUNT + 2u) * SLOT_BYTES + 100u;

  if (call == CALL_COLLECTIVE) {
    rank.queue                  = test.queues[0];
    rank.src                    = test.stages[1];
    rank.dst                    = test.stages[2];
    createInfo.chain.sType      = GPU_STRUCTURE_TYPE_COLLECTIVE_CREATE_INFO_EXT;
    createInfo.chain.structSize = sizeof(createInfo);
    createInfo.pRanks           = &rank;
    createInfo.elementCount     = VALUE_COUNT;
    createInfo.op               = GPU_COLLECTIVE_ALL_GATHER_EXT;
    createInfo.dataType         = GPU_TENSOR_DATA_TYPE_F32_EXT;
    CHECK(GPUCreateCollectiveEXT(test.group.group, &createInfo, &collective) == GPU_OK);
  } else if (call == CALL_WRITE || call == CALL_UNPINNED_WRITE) {
    CHECK(buffer = groupTestBuffer(&test.group, 0u, size, GPU_BUFFER_USAGE_STORAGE));
    CHECK((data = malloc(size)) && (copy = malloc(size)));

    /* no two slots' bytes are the same */
    for (i = 0u; i < size; i++) {
      data[i] = (uint8_t)(i * 7u + (i >> 12u) + i / SLOT_BYTES);
    }
  }

  /* the counts' memory is there, for the queue that has none for writes */
  if (call == CALL_UNPINNED_WRITE) {
    CHECK(groupTestWait(&test.group));
    GPUTrimDevice(test.device, GPU_TRIM_ALL);
  }

  setClosed(true);
  CHECK(recordIndirect(&test, other ? 1u : 0u, &command));
  CHECK(submitStep(&test, other ? 1u : 0u, command, 0u, 1u, NULL) == GPU_OK);
  wait.semaphore  = test.timeline;
  wait.value      = 1u;
  wait.waitStages = GPU_STAGE_COMPUTE;

  if (other && call != CALL_GROUP && call != CALL_COLLECTIVE) {
    CHECK(recordStep(&test, 0u, 1u, 1.0f, &command));
    CHECK(submitStep(&test, 0u, command, 1u, 0u, NULL) == GPU_OK);
  }

  if (call == CALL_UNPINNED_WRITE)
    fakeCudaLimitPinned(0u);

  CHECK(pthread_create(&opener, NULL, openSoon, NULL) == 0);

  switch (call) {
    case CALL_READ:
      CHECK(stageIs(&test, 0u, other ? 2u : 1u, VALUE_COUNT, 2.0f));
      break;

    case CALL_WAIT:
      CHECK(GPUDeviceWaitIdle(test.device) == GPU_OK);
      CHECK(gGridCount == (other ? 2u : 1u));
      break;

    case CALL_UNPINNED_WRITE:
      /* over what the work before it reads */
      CHECK(GPUQueueWriteBuffer(test.queues[0], test.stages[other], 0u, data, VALUE_COUNT * sizeof(float)) == GPU_OK);
      CHECK(stageIs(&test, 0u, other ? 2u : 1u, VALUE_COUNT, 2.0f));
      break;

    case CALL_WRITE:
      CHECK(GPUQueueWriteBuffer(test.queues[0], buffer, 0u, data, size) == GPU_OK);
      CHECK(GPUQueueReadBuffer(test.queues[0], buffer, 0u, copy, size) == GPU_OK);
      CHECK(memcmp(copy, data, size) == 0);
      break;

    case CALL_GROUP:
      CHECK(recordStep(&test, 0u, 1u, 1.0f, &command));
      info.chain.sType           = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
      info.chain.structSize      = sizeof(info);
      info.ppCommandBuffers      = &command;
      info.commandBufferCount    = 1u;
      info.pWaits                = &wait;
      info.waitCount             = other;
      groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO_EXT;
      groupInfo.chain.structSize = sizeof(groupInfo);
      groupInfo.ppQueues         = test.queues;
      groupInfo.pSubmits         = &info;
      groupInfo.queueCount       = 1u;
      CHECK(GPUSubmitDeviceGroupEXT(test.group.group, &groupInfo) == GPU_OK);
      CHECK(stageIs(&test, 0u, 2u, VALUE_COUNT, 2.0f));
      break;

    default:
      rankInfo.pWaits    = &wait;
      rankInfo.waitCount = other;
      CHECK(GPUSubmitCollectiveEXT(collective, &rankInfo) == GPU_OK);
      CHECK(stageIs(&test, 0u, 2u, VALUE_COUNT, 2.0f));
      break;
  }

  CHECK(pthread_join(opener, NULL) == 0);
  fakeCudaLimitPinned(UINT32_MAX);

  if (collective)
    GPUDestroyCollectiveEXT(collective);

  if (buffer)
    GPUDestroyBuffer(buffer);

  free(copy);
  free(data);

  return closeIndirect(&test);
}

/* a thread's own buffers on a queue that others use too: counts it writes, a dispatch by them, a write behind it */
static bool
runThread(IndirectThread *thread) {
  IndirectTest          *test;
  GPUComputePassEncoder *pass;
  GPUCommandBuffer      *command;
  GPUBindGroup          *toArgs;
  GPUBindGroup          *step;
  GPUBuffer             *buffers[4]; /* numbers, counts, values, results */
  GPUQueue              *queue;
  const Scale             push = {0u, 3u, 0.0f};
  float                  values[VALUE_COUNT];
  float                  results[VALUE_COUNT];
  float                  numbers[3];
  uint32_t               round;
  uint32_t               i;

  test  = thread->test;
  queue = test->queues[thread->index % 2u];

  for (i = 0u; i < 4u; i++) {
    CHECK(buffers[i] = groupTestBuffer(&test->group,
                                       0u,
                                       sizeof(values),
                                       GPU_BUFFER_USAGE_STORAGE | (i == 1u ? GPU_BUFFER_USAGE_INDIRECT : 0u)));
  }

  CHECK(toArgs = bindPair(test, 0u, buffers[0], buffers[1]));
  CHECK(step = bindPair(test, 0u, buffers[2], buffers[3]));

  for (round = 0u; round < THREAD_ROUNDS; round++) {
    numbers[0] = (float)((round + thread->index) % 16u);
    numbers[1] = numbers[2] = 1.0f;

    for (i = 0u; i < VALUE_COUNT; i++) {
      values[i]  = (float)(thread->index * 10000u + round * 100u + i % 97u);
      results[i] = -1.0f;
    }

    CHECK(GPUQueueWriteBuffer(queue, buffers[0], 0u, numbers, sizeof(numbers)) == GPU_OK);
    CHECK(GPUQueueWriteBuffer(queue, buffers[2], 0u, values, sizeof(values)) == GPU_OK);
    CHECK(GPUQueueWriteBuffer(queue, buffers[3], 0u, results, sizeof(results)) == GPU_OK);
    CHECK(pass = beginPass(queue, &command));
    GPUBindComputePipeline(pass, test->counting);
    GPUBindComputeGroup(pass, 0u, toArgs, 0u, NULL);
    GPUSetComputePushConstants(pass, 0u, sizeof(push), &push);
    GPUDispatch(pass, 1u, 1u, 1u);
    bindStep(test, pass, step, 2.0f);
    GPUDispatchIndirect(pass, buffers[1], 0u);
    GPUEndComputePass(pass);
    CHECK(submitStep(test, thread->index % 2u, command, 0u, 0u, NULL) == GPU_OK);
    CHECK(GPUQueueWriteBuffer(queue, buffers[2], 0u, results, sizeof(results)) == GPU_OK);
    CHECK(GPUQueueReadBuffer(queue, buffers[3], 0u, results, sizeof(results)) == GPU_OK);

    for (i = 0u; i < VALUE_COUNT; i++) {
      CHECK(results[i] == (i < (uint32_t)numbers[0] * BLOCK_SIZE ? values[i] * 2.0f : -1.0f));
    }
  }

  GPUDestroyBindGroup(step);
  GPUDestroyBindGroup(toArgs);

  for (i = 0u; i < 4u; i++) {
    GPUDestroyBuffer(buffers[i]);
  }

  return true;
}

static void*
threadMain(void *context) {
  IndirectThread *thread;

  thread     = context;
  thread->ok = runThread(thread);

  return NULL;
}

static bool
checkThreads(const char *artifact) {
  IndirectThread threads[THREAD_COUNT];
  IndirectTest   test;
  uint32_t       i;

  CHECK(openIndirect(&test, artifact, "pushed", 1u, GPU_BUFFER_USAGE_STORAGE));

  for (i = 0u; i < THREAD_COUNT; i++) {
    threads[i] = (IndirectThread){.test = &test, .index = i};
    CHECK(pthread_create(&threads[i].thread, NULL, threadMain, &threads[i]) == 0);
  }

  for (i = 0u; i < THREAD_COUNT; i++) {
    CHECK(pthread_join(threads[i].thread, NULL) == 0);
  }

  for (i = 0u; i < THREAD_COUNT; i++) {
    CHECK(threads[i].ok);
  }

  CHECK(test.errors == 0u);

  return closeIndirect(&test);
}

int
main(int argc, char **argv) {
  static const FakeKernel kernels[2] = {
    {.name = "pushed", .describe = pushedDescribe, .run = pushedRun},
    {.name = "pushedPair", .describe = pushedDescribe, .run = pushedRun, .cluster = {2u, 1u, 1u}}
  };
  static const FakeKernel counted = {
    .name = "counted", .describe = pushedDescribe, .run = countedRun, .ready = countedReady
  };
  static const FakeKernel countedFirst = {
    .name = "countedFirst", .describe = countedFirstDescribe, .run = countedFirstRun
  };
  static const uint32_t none[3] = {0u, 0u, 0u};
  uint32_t              source;
  uint32_t              call;
  uint32_t              i;

  if (argc != 2) {
    fprintf(stderr, "usage: gpu-cuda-launch-test artifact.us\n");
    return 1;
  }

  fakeCudaAddKernel(&kernels[0]);
  fakeCudaAddKernel(&kernels[1]);
  fakeCudaAddKernel(&counted);
  fakeCudaAddKernel(&countedFirst);

  for (i = 0u; i < sizeof(reduceKernels) / sizeof(reduceKernels[0]); i++) {
    fakeCudaAddKernel(&reduceKernels[i]);
  }

  if (!checkLaunch(argv[1], "pushed", none, 0u, 0u) || !checkLaunch(argv[1], "pushed", none, 1u, 0u))
    return 1;

  puts("push constants ok");

  if (!checkLaunch(argv[1], "pushedPair", kernels[1].cluster, 0u, 0u)
      || !checkLaunch(argv[1], "pushedPair", kernels[1].cluster, 0u, 1u))
    return 1;

  puts("clusters ok");

  if (!checkModules(argv[1], "pushed") || !checkModules(argv[1], "pushedPair"))
    return 1;

  puts("modules ok");

  if (!checkWords(argv[1]))
    return 1;

  puts("small push constants ok");

  for (source = 0u; source < SOURCE_COUNT; source++) {
    if (!checkGrids(argv[1], "pushed", (Source)source) || !checkGrids(argv[1], "pushedPair", (Source)source))
      return 1;
  }

  puts("indirect grids ok");

  if (!checkManyGrids(argv[1]) || !checkNeighbours(argv[1]) || !checkOrder(argv[1]) || !checkRefused(argv[1])
      || !checkHeld(argv[1], true) || !checkHeld(argv[1], false) || !checkGroupTimeline(argv[1])
      || !checkFailed(argv[1]) || !checkFailedWrite(argv[1]) || !checkCompletion(argv[1])) {
    return 1;
  }

  puts("indirect submits ok");

  for (call = 0u; call < CALL_COUNT; call++) {
    if (!checkCall(argv[1], (Call)call, false) || !checkCall(argv[1], (Call)call, true))
      return 1;
  }

  puts("calls behind counts ok");

  if (!checkThreads(argv[1]))
    return 1;

  puts("indirect threads ok");

  return 0;
}
