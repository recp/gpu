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

/* several queues' work at once: shaders that wait for each other as they run,
 * the order they are given in, and what comes of a refused one */

#include "group_test.h"
#include "../../src/api/device_group_internal.h"

#include <pthread.h>
#include <time.h>

enum {
  VALUE_COUNT = 1000u,
  BLOCK_SIZE  = 64u,
  MAX_RANKS   = FAKE_MAX_DEVICES * 2u,
  MAX_ROUNDS  = 8u,
  THREAD_RUNS = 8u
};

/* group_submit.usl's */
typedef struct Round {
  uint32_t count;
  uint32_t turn;
  uint32_t round;
} Round;

/* shaders on a queue each, in a ring: each waits for what the one before it sends */
typedef struct Ring {
  GroupTest       *test;
  GPUCommandBuffer *commands[MAX_RANKS][MAX_ROUNDS];
  GPUQueue         *queues[MAX_RANKS];
  GPUBuffer        *values[MAX_RANKS];
  GPUBuffer        *inboxes[MAX_RANKS];
  GPUBuffer        *outboxes[MAX_RANKS]; /* the next one's inbox, by a peer's handle or itself */
  GPUBuffer        *outputs[MAX_RANKS];
  GPUBuffer        *kept[MAX_RANKS];
  GPUBuffer        *stops[MAX_RANKS];
  GPUBindGroup     *groups[MAX_RANKS];
  GPUFence         *fences[MAX_RANKS];
  uint32_t          devices[MAX_RANKS];
  uint32_t          rankCount;
  uint32_t          round;
} Ring;

/* parameters: values, inbox, stop, outbox, output and the round */
static uint64_t
meetPlace(const FakeCall *call, uint32_t param) {
  const Round *round;

  round = call->params[5];

  return *(const uint64_t *)call->params[param] + (uint64_t)round->turn * (round->count + 1u) * sizeof(float);
}

static void
meetDescribe(FakeCall *call) {
  const Round *round;
  uint64_t     size;

  round             = call->params[5];
  size              = (uint64_t)round->count * sizeof(float);
  call->accessCount = 5u;
  call->nanoseconds = 1000.0;
  call->accesses[0] = (FakeAccess){.address = *(const uint64_t *)call->params[0], .size = size};
  call->accesses[1] = (FakeAccess){.address = meetPlace(call, 1u), .size = size + sizeof(float), .shared = true};
  call->accesses[2] = (FakeAccess){.address = *(const uint64_t *)call->params[2], .size = 4u, .shared = true};
  call->accesses[3] = (FakeAccess){
    .address = meetPlace(call, 3u),
    .size    = size + sizeof(float),
    .write   = true,
    .shared  = true
  };
  call->accesses[4] = (FakeAccess){.address = *(const uint64_t *)call->params[4], .size = size, .write = true};
}

static bool
meetSend(FakeCall *call) {
  const Round *round;
  float       *outbox;

  round  = call->params[5];
  outbox = (float *)(uintptr_t)meetPlace(call, 3u);
  memcpy(outbox, (const void *)(uintptr_t)call->accesses[0].address, round->count * sizeof(float));
  outbox[round->count] = (float)round->round;

  return true;
}

static bool
meetReady(FakeCall *call) {
  const Round *round;

  round = call->params[5];

  return *(const uint32_t *)(uintptr_t)call->accesses[2].address != 0u
         || ((const float *)(uintptr_t)meetPlace(call, 1u))[round->count] == (float)round->round;
}

static void
meetRun(FakeCall *call) {
  const Round *round;
  const float *values;
  const float *inbox;
  float       *output;
  uint32_t     i;

  round  = call->params[5];
  values = (const float *)(uintptr_t)call->accesses[0].address;
  inbox  = (const float *)(uintptr_t)meetPlace(call, 1u);
  output = (float *)(uintptr_t)call->accesses[4].address;

  for (i = 0u; i < round->count; i++) {
    output[i] = values[i] + inbox[i];
  }
}

static void
restDescribe(FakeCall *call) {
  call->accessCount = 1u;
  call->accesses[0] = (FakeAccess){
    .address = *(const uint64_t *)call->params[0],
    .size    = VALUE_COUNT * sizeof(float),
    .write   = true
  };
}

static void
restRun(FakeCall *call) {
  memset((void *)(uintptr_t)call->accesses[0].address, 0, VALUE_COUNT * sizeof(float));
}

static bool
createRing(GroupTest *test, Ring *ring, uint32_t rankCount, const uint32_t *devices, const uint32_t *queues) {
  GPUBindGroupCreateInfo info       = {0};
  GPUBindGroupEntry      entries[5] = {0};
  GPUBuffer             *buffers[5];
  float                  zeros[(VALUE_COUNT + 1u) * 2u] = {0.0f};
  uint64_t               size;
  uint32_t               next;
  uint32_t               i;
  uint32_t               j;

  memset(ring, 0, sizeof(*ring));
  ring->test      = test;
  ring->rankCount = rankCount;
  size            = VALUE_COUNT * sizeof(float);

  for (i = 0u; i < rankCount; i++) {
    ring->devices[i] = devices[i];
    ring->queues[i]  = test->devices[devices[i]].queues[queues[i]];
    CHECK(ring->values[i] = groupTestBuffer(test, devices[i], size, GPU_BUFFER_USAGE_STORAGE));
    CHECK(ring->outputs[i] = groupTestBuffer(test, devices[i], size, GPU_BUFFER_USAGE_STORAGE));
    CHECK(ring->kept[i] = groupTestBuffer(test, devices[i], size, GPU_BUFFER_USAGE_STORAGE));
    CHECK(ring->stops[i] = groupTestBuffer(test, devices[i], sizeof(uint32_t), GPU_BUFFER_USAGE_STORAGE));
    CHECK(ring->inboxes[i] = groupTestBuffer(test,
                                             devices[i],
                                             (size + sizeof(float)) * rankCount,
                                             GPU_BUFFER_USAGE_STORAGE));
    CHECK(groupTestWrite(test, devices[i], ring->stops[i], zeros, sizeof(uint32_t)));

    for (j = 0u; j < rankCount; j++) {
      CHECK(GPUQueueWriteBuffer(test->devices[devices[i]].queues[0],
                                ring->inboxes[i],
                                j * (size + sizeof(float)),
                                zeros,
                                size + sizeof(float)) == GPU_OK);
    }

    /* the ring's queue can be the other one */
    CHECK(GPUQueueWaitIdle(test->devices[devices[i]].queues[0]) == GPU_OK);

    CHECK(GPUCreateFence(test->devices[devices[i]].device, NULL, &ring->fences[i]) == GPU_OK);
  }

  for (i = 0u; i < rankCount; i++) {
    next = (i + 1u) % rankCount;

    if (devices[next] == devices[i]) {
      ring->outboxes[i] = ring->inboxes[next];
    } else {
      CHECK(GPUCreatePeerBufferEXT(test->group, ring->inboxes[next], devices[i], &ring->outboxes[i]) == GPU_OK);
    }

    buffers[0] = ring->values[i];
    buffers[1] = ring->inboxes[i];
    buffers[2] = ring->stops[i];
    buffers[3] = ring->outboxes[i];
    buffers[4] = ring->outputs[i];

    for (j = 0u; j < 5u; j++) {
      entries[j].binding       = j;
      entries[j].bindingType   = j < 3u ? GPU_BINDING_READ_ONLY_STORAGE_BUFFER : GPU_BINDING_STORAGE_BUFFER;
      entries[j].buffer.buffer = buffers[j];
      entries[j].buffer.size   = buffers[j]->sizeBytes;
    }

    info.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
    info.chain.structSize = sizeof(info);
    info.layout           = test->devices[devices[i]].layout->bindGroupLayouts[0];
    info.pEntries         = entries;
    info.entryCount       = 5u;
    CHECK(GPUCreateBindGroup(test->devices[devices[i]].device, &info, &ring->groups[i]) == GPU_OK);
  }

  return true;
}

static void
destroyRing(Ring *ring) {
  uint32_t i;

  for (i = 0u; i < ring->rankCount; i++) {
    GPUDestroyBindGroup(ring->groups[i]);

    if (ring->outboxes[i] != ring->inboxes[(i + 1u) % ring->rankCount])
      GPUDestroyBuffer(ring->outboxes[i]);
  }

  for (i = 0u; i < ring->rankCount; i++) {
    GPUDestroyFence(ring->fences[i]);
    GPUDestroyBuffer(ring->values[i]);
    GPUDestroyBuffer(ring->outputs[i]);
    GPUDestroyBuffer(ring->kept[i]);
    GPUDestroyBuffer(ring->stops[i]);
    GPUDestroyBuffer(ring->inboxes[i]);
  }
}

static bool
recordCopy(GPUCommandBuffer *command, GPUBuffer *src, GPUBuffer *dst) {
  GPUTransferPassEncoder *pass;
  GPUBufferCopyRegion     region = {0};

  region.sizeBytes = VALUE_COUNT * sizeof(float);
  CHECK(pass = GPUBeginTransferPass(command, NULL));
  GPUCopyBufferToBuffer(pass, src, dst, &region);
  GPUEndTransferPass(pass);

  return true;
}

/* the rank's next rounds, in as many command buffers. the last one keeps what
 * came out, and of every other rank each: that takes no turn */
static bool
recordRounds(Ring *ring, uint32_t rank, uint32_t roundCount, uint32_t commandCount) {
  GPUComputePassEncoder *pass;
  GroupDevice           *device;
  Round                  round;
  uint32_t               i;
  uint32_t               j;

  device      = &ring->test->devices[ring->devices[rank]];
  round.count = VALUE_COUNT;

  for (i = 0u, j = 0u; i < commandCount; i++) {
    CHECK(GPUAcquireCommandBuffer(ring->queues[rank], NULL, &ring->commands[rank][i]) == GPU_OK);
    CHECK(pass = GPUBeginComputePass(ring->commands[rank][i], NULL));
    GPUBindComputePipeline(pass, device->pipeline);
    GPUBindComputeGroup(pass, 0u, ring->groups[rank], 0u, NULL);

    for (; j < roundCount * (i + 1u) / commandCount; j++) {
      round.round = ring->round + j + 1u;
      round.turn  = round.round % ring->rankCount;
      GPUSetComputePushConstants(pass, 0u, sizeof(round), &round);
      GPUDispatch(pass, (VALUE_COUNT + BLOCK_SIZE - 1u) / BLOCK_SIZE, 1u, 1u);
    }

    GPUEndComputePass(pass);

    if (i + 1u == commandCount || rank % 2u == 0u)
      CHECK(recordCopy(ring->commands[rank][i], ring->outputs[rank], ring->kept[rank]));
  }

  return true;
}

static bool
recordRing(Ring *ring, uint32_t roundCount, uint32_t commandCount) {
  uint32_t i;

  for (i = 0u; i < ring->rankCount; i++) {
    CHECK(recordRounds(ring, i, roundCount, commandCount));
  }

  ring->round += roundCount;

  return true;
}

static void
describeRing(Ring *ring, uint32_t commandCount, GPUQueueSubmitExInfo *submits, GPUDeviceGroupSubmitInfoEXT *info) {
  uint32_t i;

  memset(submits, 0, ring->rankCount * sizeof(*submits));
  memset(info, 0, sizeof(*info));

  for (i = 0u; i < ring->rankCount; i++) {
    submits[i].chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
    submits[i].chain.structSize   = sizeof(submits[i]);
    submits[i].ppCommandBuffers   = ring->commands[i];
    submits[i].commandBufferCount = commandCount;
    submits[i].fence              = ring->fences[i];
  }

  info->chain.sType      = GPU_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO_EXT;
  info->chain.structSize = sizeof(*info);
  info->ppQueues         = ring->queues;
  info->pSubmits         = submits;
  info->queueCount       = ring->rankCount;
}

static GPUResult
submitRing(Ring *ring, uint32_t commandCount) {
  GPUQueueSubmitExInfo        submits[MAX_RANKS];
  GPUDeviceGroupSubmitInfoEXT info;

  describeRing(ring, commandCount, submits, &info);

  return GPUSubmitDeviceGroupEXT(ring->test->group, &info);
}

static bool
writeRing(Ring *ring, float seed) {
  float    data[VALUE_COUNT];
  uint32_t i;
  uint32_t j;

  for (i = 0u; i < ring->rankCount; i++) {
    for (j = 0u; j < VALUE_COUNT; j++) {
      data[j] = seed + (float)(i * 10000u + j);
    }

    CHECK(groupTestWrite(ring->test, ring->devices[i], ring->values[i], data, sizeof(data)));
  }

  return true;
}

static bool
checkRing(Ring *ring, float seed) {
  float    data[VALUE_COUNT];
  uint32_t before;
  uint32_t i;
  uint32_t j;

  for (i = 0u; i < ring->rankCount; i++) {
    before = (i + ring->rankCount - 1u) % ring->rankCount;
    CHECK(GPUWaitFence(ring->fences[i], UINT64_MAX) == GPU_OK);
    CHECK(groupTestRead(ring->test, ring->devices[i], ring->kept[i], data, sizeof(data)));

    for (j = 0u; j < VALUE_COUNT; j++) {
      CHECK(data[j] == seed * 2.0f + (float)((i + before) * 10000u + j * 2u));
    }
  }

  return fakeCudaErrors() == 0u;
}

/* the first of each queue, then the second of each, whatever command buffers
 * they are in. remote: they store in other devices, and no two of them that
 * can wait for each other are on the same one */
static bool
checkTurns(uint32_t rankCount, uint32_t roundCount, uint32_t commandCount, bool remote) {
  const FakeOp *ops;
  uint32_t      streams[MAX_RANKS];
  uint32_t      count;
  uint32_t      kernels;
  uint32_t      copies;
  uint32_t      i;
  uint32_t      j;

  ops     = fakeCudaOps(&count);
  kernels = 0u;
  copies  = 0u;

  for (i = 0u; i < count; i++) {
    copies += ops[i].kind == FAKE_OP_COPY;

    if (ops[i].kind != FAKE_OP_KERNEL)
      continue;

    if (kernels < rankCount) {
      streams[kernels] = ops[i].stream;

      for (j = 0u; j < kernels; j++) {
        CHECK(streams[j] != streams[kernels]);
      }
    }

    CHECK(ops[i].stream == streams[kernels % rankCount] && ops[i].remote == remote);
    kernels++;
  }

  CHECK(kernels == rankCount * roundCount);
  CHECK(copies == (rankCount + 1u) / 2u * commandCount + rankCount / 2u);

  return true;
}

static bool
checkRounds(const char *name, const FakeTopology *topology, const char *artifact, uint32_t rankCount) {
  static const uint32_t shapes[4][2] = {{1u, 1u}, {4u, 1u}, {4u, 4u}, {8u, 3u}};
  GPUPeerPropertiesEXT  properties;
  GroupTest             test;
  Ring                  ring;
  uint32_t              devices[MAX_RANKS];
  uint32_t              queues[MAX_RANKS];
  uint32_t              slow;
  uint32_t              i;
  uint32_t              j;
  bool                  remote;

  CHECK(groupTestCreate(&test, topology, artifact, "meet"));
  remote = rankCount == test.deviceCount && topology->computeMajor != 8;

  for (i = 0u; i < rankCount; i++) {
    devices[i] = i % test.deviceCount;
    queues[i]  = 1u - i / test.deviceCount;
    GPUGetPeerPropertiesEXT(test.group, devices[i], 0u, &properties);
    CHECK(properties.concurrentAccess);
  }

  CHECK(createRing(&test, &ring, rankCount, devices, queues));

  /* warm, it makes nothing and waits for nothing on the host */
  for (i = 0u; i < 3u; i++) {
    for (j = 0u; j < 4u; j++) {
      CHECK(writeRing(&ring, (float)(i * 4u + j)));
      fakeCudaClearOps();
      fakeCudaHold(true);
      slow = fakeCudaSlowCalls();
      CHECK(recordRing(&ring, shapes[j][0], shapes[j][1]) && submitRing(&ring, shapes[j][1]) == GPU_OK);
      CHECK(i == 0u || fakeCudaSlowCalls() == slow);
      fakeCudaHold(false);
      CHECK(checkTurns(rankCount, shapes[j][0], shapes[j][1], remote) && checkRing(&ring, (float)(i * 4u + j)));
    }
  }

  destroyRing(&ring);
  CHECK(groupTestDestroy(&test));
  printf("%s ok\n", name);

  return true;
}

static bool
submitCopy(GPUQueue *queue, GPUBuffer *src, GPUBuffer *dst, GPUSemaphore *wait, GPUSemaphore *signal, uint64_t value) {
  GPUQueueSubmitExInfo    info       = {0};
  GPUQueueSemaphoreWait   waitInfo   = {0};
  GPUQueueSemaphoreSignal signalInfo = {0};
  GPUCommandBuffer       *command;

  CHECK(GPUAcquireCommandBuffer(queue, NULL, &command) == GPU_OK);
  CHECK(!src || recordCopy(command, src, dst));
  waitInfo.semaphore      = wait;
  waitInfo.value          = value;
  waitInfo.waitStages     = GPU_STAGE_COMPUTE;
  signalInfo.semaphore    = signal;
  signalInfo.value        = value;
  info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
  info.chain.structSize   = sizeof(info);
  info.ppCommandBuffers   = &command;
  info.commandBufferCount = 1u;
  info.pWaits             = &waitInfo;
  info.waitCount          = wait ? 1u : 0u;
  info.pSignals           = &signalInfo;
  info.signalCount        = signal ? 1u : 0u;

  return GPUQueueSubmitEx(queue, &info) == GPU_OK;
}

/* its values come from other queues' work, and what comes out goes to other
 * queues: by one timeline, with nothing waited for on the host */
static bool
checkTimeline(const char *artifact) {
  static const uint32_t       devices[4] = {0u, 1u, 2u, 3u};
  static const uint32_t       queues[4]  = {1u, 1u, 1u, 1u};
  GPUQueueSubmitExInfo        submits[MAX_RANKS];
  GPUQueueSemaphoreWait       waits[4]   = {0};
  GPUQueueSemaphoreSignal     signals[4] = {0};
  GPUDeviceGroupSubmitInfoEXT info;
  GroupTest                   test;
  Ring                        ring;
  FakeTopology                topology;
  GPUSemaphore               *timeline[4];
  GPUBuffer                  *sources[4];
  GPUBuffer                  *copies[4];
  float                       data[VALUE_COUNT];
  uint32_t                    i;
  uint32_t                    j;

  fakeTopologySwitch(&topology, 4u, 18u);
  CHECK(groupTestCreate(&test, &topology, artifact, "meet"));
  CHECK(createRing(&test, &ring, 4u, devices, queues));
  CHECK(GPUCreateGroupSemaphoreEXT(test.group, NULL, timeline) == GPU_OK);

  for (i = 0u; i < 4u; i++) {
    for (j = 0u; j < VALUE_COUNT; j++) {
      data[j] = (float)(i * 10000u + j);
    }

    CHECK(sources[i] = groupTestBuffer(&test, i, sizeof(data), GPU_BUFFER_USAGE_STORAGE));
    CHECK(copies[i] = groupTestBuffer(&test, i, sizeof(data), GPU_BUFFER_USAGE_STORAGE));
    CHECK(groupTestWrite(&test, i, sources[i], data, sizeof(data)));
  }

  fakeCudaHold(true);
  CHECK(recordRing(&ring, 2u, 1u));
  describeRing(&ring, 1u, submits, &info);

  for (i = 0u; i < 4u; i++) {
    waits[i].semaphore     = timeline[i];
    waits[i].value         = i + 1u;
    waits[i].waitStages    = GPU_STAGE_COMPUTE;
    signals[i].semaphore   = timeline[i];
    signals[i].value       = 5u + i;
    submits[i].pWaits      = &waits[i];
    submits[i].waitCount   = 1u;
    submits[i].pSignals    = &signals[i];
    submits[i].signalCount = 1u;
    CHECK(submitCopy(test.devices[i].queues[0], sources[i], ring.values[i], NULL, timeline[i], i + 1u));
  }

  CHECK(GPUSubmitDeviceGroupEXT(test.group, &info) == GPU_OK);

  for (i = 0u; i < 4u; i++) {
    CHECK(submitCopy(test.devices[i].queues[0], ring.kept[i], copies[i], timeline[i], NULL, i + 5u));
  }

  fakeCudaHold(false);
  CHECK(checkRing(&ring, 0.0f) && groupTestWait(&test));

  for (i = 0u; i < 4u; i++) {
    CHECK(groupTestRead(&test, i, copies[i], data, sizeof(data)));
    CHECK(data[7] == (float)((i + (i + 3u) % 4u) * 10000u + 14u));
    GPUDestroyBuffer(sources[i]);
    GPUDestroyBuffer(copies[i]);
    GPUDestroySemaphore(timeline[i]);
  }

  destroyRing(&ring);

  return groupTestDestroy(&test);
}

/* by themselves too, only shaders whose stores leave the device are launched as
 * such, whatever was bound before */
static bool
checkRemote(const char *artifact) {
  static const uint32_t        devices[4]   = {0u, 1u, 0u, 0u};
  static const uint32_t        queues[4]    = {0u, 0u, 0u, 1u};
  GPUComputePipelineCreateInfo pipelineInfo = {0};
  GPUQueueSubmitInfo           info         = {0};
  Round                        round        = {.count = VALUE_COUNT, .round = 1u};
  GPUComputePipeline          *rest;
  GPUFence                    *fence;
  GPUCommandBuffer            *command;
  GPUComputePassEncoder       *pass;
  const FakeOp                *ops;
  GroupTest                    test;
  Ring                         far;
  Ring                         near;
  FakeTopology                 topology;
  uint32_t                     count;
  uint32_t                     kernels;
  uint32_t                     stop;
  uint32_t                     i;

  fakeTopologySwitch(&topology, 2u, 18u);
  CHECK(groupTestCreate(&test, &topology, artifact, "meet"));
  CHECK(createRing(&test, &far, 2u, devices, queues) && createRing(&test, &near, 2u, &devices[2], &queues[2]));
  stop = 1u;
  CHECK(groupTestWrite(&test, 0u, far.stops[0], &stop, sizeof(stop)));
  CHECK(groupTestWrite(&test, 0u, near.stops[0], &stop, sizeof(stop)));
  CHECK(GPUCreateFence(test.devices[0].device, NULL, &fence) == GPU_OK);
  pipelineInfo.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.chain.structSize = sizeof(pipelineInfo);
  pipelineInfo.layout           = test.devices[0].layout->pipelineLayout;
  pipelineInfo.library          = test.devices[0].library;
  pipelineInfo.entryPoint       = "rest";
  CHECK(GPUCreateComputePipeline(test.devices[0].device, &pipelineInfo, &rest) == GPU_OK);
  fakeCudaClearOps();
  CHECK(GPUAcquireCommandBuffer(test.devices[0].queues[0], NULL, &command) == GPU_OK);
  CHECK(pass = GPUBeginComputePass(command, NULL));
  GPUBindComputePipeline(pass, test.devices[0].pipeline);
  GPUSetComputePushConstants(pass, 0u, sizeof(round), &round);

  for (i = 0u; i < 5u; i++) {
    /* the first pass ends with other devices' memory bound */
    if (i == 3u) {
      GPUEndComputePass(pass);
      CHECK(pass = GPUBeginComputePass(command, NULL));
      GPUBindComputePipeline(pass, test.devices[0].pipeline);
      GPUSetComputePushConstants(pass, 0u, sizeof(round), &round);
    }

    GPUBindComputeGroup(pass, 0u, i == 0u || i == 2u ? far.groups[0] : near.groups[0], 0u, NULL);
    GPUDispatch(pass, (VALUE_COUNT + BLOCK_SIZE - 1u) / BLOCK_SIZE, 1u, 1u);
  }

  /* of the same group, a shader that uses only what the device has itself */
  GPUBindComputeGroup(pass, 0u, far.groups[0], 0u, NULL);
  GPUBindComputePipeline(pass, rest);
  GPUDispatch(pass, VALUE_COUNT / BLOCK_SIZE, 1u, 1u);
  GPUEndComputePass(pass);
  info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  info.chain.structSize   = sizeof(info);
  info.ppCommandBuffers   = &command;
  info.commandBufferCount = 1u;
  info.fence              = fence;
  CHECK(GPUQueueSubmit(test.devices[0].queues[0], &info) == GPU_OK);
  CHECK(GPUWaitFence(fence, UINT64_MAX) == GPU_OK);
  ops     = fakeCudaOps(&count);
  kernels = 0u;

  for (i = 0u; i < count; i++) {
    if (ops[i].kind == FAKE_OP_KERNEL) {
      CHECK(ops[i].remote == (kernels == 0u || kernels == 2u));
      kernels++;
    }
  }

  CHECK(kernels == 6u && fakeCudaErrors() == 0u);
  GPUDestroyFence(fence);
  GPUDestroyComputePipeline(rest);
  destroyRing(&far);
  destroyRing(&near);

  return groupTestDestroy(&test);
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

static void*
meanwhileRun(void *context) {
  Meanwhile *work;
  bool       ok;

  work = context;
  ok   = submitCopy(work->test->devices[0].queues[0], NULL, NULL, NULL, work->timeline[0], 1u)
         && submitCopy(work->test->devices[1].queues[0], NULL, NULL, work->timeline[1], NULL, 1u);
  pthread_mutex_lock(&work->lock);
  work->ok    = ok;
  work->given = true;
  pthread_cond_signal(&work->changed);
  pthread_mutex_unlock(&work->lock);

  return NULL;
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

/* each device's streams are on one queue, so all of them wait for the shaders
 * that wait for each other: no wait may get between those that is for what is
 * behind the first */
static bool
checkOrder(const char *artifact) {
  static const uint32_t devices[2] = {0u, 1u};
  static const uint32_t queues[2]  = {1u, 1u};
  Meanwhile             work       = {.lock = PTHREAD_MUTEX_INITIALIZER, .changed = PTHREAD_COND_INITIALIZER};
  GroupTest             test;
  Ring                  ring;
  FakeTopology          topology;
  uint32_t              i;

  fakeTopologySwitch(&topology, 2u, 18u);
  topology.channels = 1u;
  CHECK(groupTestCreate(&test, &topology, artifact, "meet"));
  CHECK(createRing(&test, &ring, 2u, devices, queues) && writeRing(&ring, 0.0f));
  CHECK(GPUCreateGroupSemaphoreEXT(test.group, NULL, work.timeline) == GPU_OK);
  work.test = &test;

  CHECK(recordRing(&ring, 1u, 1u));
  fakeCudaHold(true);
  fakeCudaBetween(meanwhileStart, &work);
  CHECK(submitRing(&ring, 1u) == GPU_OK);
  CHECK(pthread_join(work.thread, NULL) == 0 && work.ok);
  fakeCudaHold(false);
  CHECK(checkRing(&ring, 0.0f) && groupTestWait(&test));

  for (i = 0u; i < 2u; i++) {
    GPUDestroySemaphore(work.timeline[i]);
  }

  destroyRing(&ring);

  return groupTestDestroy(&test);
}

static bool
writeStops(Ring *ring, uint32_t value) {
  uint32_t i;

  for (i = 0u; i < ring->rankCount; i++) {
    CHECK(groupTestWrite(ring->test, ring->devices[i], ring->stops[i], &value, sizeof(value)));
  }

  return true;
}

/* a device refuses a launch while others wait for it: the submit tells, the
 * host stops those, every fence comes with the error, and the next submit is
 * as if this one had never been */
static bool
checkRefusedLaunch(const char *artifact) {
  static const uint32_t       devices[4] = {0u, 1u, 2u, 3u};
  static const uint32_t       queues[4]  = {1u, 1u, 1u, 1u};
  GPUQueueSubmitExInfo        submits[MAX_RANKS];
  GPUQueueSemaphoreSignal     signal = {0};
  GPUDeviceGroupSubmitInfoEXT info;
  GroupTest                   test;
  Ring                        ring;
  FakeTopology                topology;
  GPUSemaphore               *timeline[4];
  uint32_t                    launch;
  uint32_t                    i;

  fakeTopologySwitch(&topology, 4u, 18u);
  CHECK(groupTestCreate(&test, &topology, artifact, "meet"));
  CHECK(createRing(&test, &ring, 4u, devices, queues));
  CHECK(GPUCreateGroupSemaphoreEXT(test.group, NULL, timeline) == GPU_OK);
  signal.semaphore = timeline[0];

  for (launch = 0u; launch < 8u; launch++) {
    CHECK(recordRing(&ring, 2u, 2u));
    describeRing(&ring, 2u, submits, &info);
    signal.value           = launch + 1u;
    submits[0].pSignals    = &signal;
    submits[0].signalCount = 1u;
    fakeCudaFailLaunch(launch);
    CHECK(GPUSubmitDeviceGroupEXT(test.group, &info) == GPU_ERROR_BACKEND_FAILURE);

    /* the first one is still waiting for the last, and nothing says otherwise */
    CHECK(launch == 0u || launch > 3u || !GPUIsFenceSignaled(ring.fences[0]));

    CHECK(writeStops(&ring, 1u));

    for (i = 0u; i < 4u; i++) {
      CHECK(GPUWaitFence(ring.fences[i], UINT64_MAX) == GPU_ERROR_BACKEND_FAILURE);
    }

    /* nobody is told that it is done */
    CHECK(!submitCopy(test.devices[1].queues[0], NULL, NULL, timeline[1], NULL, launch + 1u));

    CHECK(writeStops(&ring, 0u) && writeRing(&ring, (float)launch));
    CHECK(recordRing(&ring, 2u, 2u) && submitRing(&ring, 2u) == GPU_OK && checkRing(&ring, (float)launch));
  }

  for (i = 0u; i < 4u; i++) {
    GPUDestroySemaphore(timeline[i]);
  }

  destroyRing(&ring);

  return groupTestDestroy(&test);
}

/* what is refused before a device gets anything */
static bool
checkArguments(const char *artifact) {
  static const uint32_t       devices[2] = {0u, 1u};
  static const uint32_t       queues[2]  = {1u, 1u};
  GPUQueueSubmitExInfo        submits[MAX_RANKS];
  GPUQueueSemaphoreWait       wait = {0};
  GPUDeviceGroupCreateInfoEXT pairInfo = {0};
  GPUDeviceGroupSubmitInfoEXT info;
  GPUDeviceGroupSubmitInfoEXT bad;
  GPUDeviceGroupEXT          *pair;
  GroupTest                   test;
  Ring                        ring;
  FakeTopology                topology;
  GPUSemaphore               *timeline[3];
  GPUQueue                   *others[2];
  GPUCommandBuffer           *command;
  uint32_t                    count;
  uint32_t                    i;

  fakeTopologySwitch(&topology, 3u, 18u);
  CHECK(groupTestCreate(&test, &topology, artifact, "meet"));
  CHECK(createRing(&test, &ring, 2u, devices, queues) && writeRing(&ring, 3.0f));
  CHECK(GPUCreateGroupSemaphoreEXT(test.group, NULL, timeline) == GPU_OK);
  CHECK(recordRing(&ring, 1u, 1u));
  describeRing(&ring, 1u, submits, &info);

  CHECK(GPUSubmitDeviceGroupEXT(NULL, &info) == GPU_ERROR_INVALID_ARGUMENT);
  CHECK(GPUSubmitDeviceGroupEXT(test.group, NULL) == GPU_ERROR_INVALID_ARGUMENT);

  bad            = info;
  bad.queueCount = 0u;
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &bad) == GPU_ERROR_INVALID_ARGUMENT);
  bad.queueCount = GPU_DEVICE_GROUP_MAX_QUEUES + 1u;
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &bad) == GPU_ERROR_UNSUPPORTED);
  bad             = info;
  bad.chain.pNext = &wait;
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &bad) == GPU_ERROR_UNSUPPORTED);
  bad             = info;
  bad.chain.sType = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &bad) == GPU_ERROR_INVALID_ARGUMENT);

  /* a queue twice, in the group's order and out of it, and none */
  for (i = 0u; i < 3u; i++) {
    others[0]    = ring.queues[i == 0u ? 0u : 1u];
    others[1]    = i == 2u ? NULL : others[0];
    bad          = info;
    bad.ppQueues = others;
    CHECK(GPUSubmitDeviceGroupEXT(test.group, &bad) == GPU_ERROR_INVALID_ARGUMENT);
  }

  /* also with work of its own each time */
  CHECK(GPUAcquireCommandBuffer(ring.queues[0], NULL, &command) == GPU_OK);
  others[0]                   = ring.queues[0];
  others[1]                   = ring.queues[0];
  submits[1].ppCommandBuffers = &command;
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &bad) == GPU_ERROR_INVALID_ARGUMENT);
  CHECK(GPUDiscardCommandBuffer(command) == GPU_OK);
  submits[1].ppCommandBuffers = ring.commands[1];

  /* another device's queue */
  pairInfo.ppDevices   = &test.handles[1];
  pairInfo.deviceCount = 2u;
  CHECK(GPUCreateDeviceGroupEXT(&pairInfo, &pair) == GPU_OK);
  CHECK(GPUSubmitDeviceGroupEXT(pair, &info) == GPU_ERROR_INVALID_ARGUMENT);
  GPUDestroyDeviceGroupEXT(pair);

  /* a queue without work, or with a wait that isn't its device's */
  count                         = submits[1].commandBufferCount;
  submits[1].commandBufferCount = 0u;
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &info) == GPU_ERROR_INVALID_ARGUMENT);
  submits[1].commandBufferCount = count;
  wait.semaphore                = timeline[0];
  wait.value                    = 1u;
  wait.waitStages               = GPU_STAGE_COMPUTE;
  submits[1].pWaits             = &wait;
  submits[1].waitCount          = 1u;
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &info) == GPU_ERROR_INVALID_ARGUMENT);

  /* the work is still there to submit after all of that */
  submits[1].waitCount = 0u;
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &info) == GPU_OK && checkRing(&ring, 3.0f));
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &info) == GPU_ERROR_INVALID_ARGUMENT);

  /* a wait for what nothing signals: the work is taken, and its fences tell */
  CHECK(recordRing(&ring, 1u, 1u));
  describeRing(&ring, 1u, submits, &info);
  wait.semaphore       = timeline[1];
  submits[1].pWaits    = &wait;
  submits[1].waitCount = 1u;
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &info) == GPU_ERROR_INVALID_ARGUMENT);

  for (i = 0u; i < 2u; i++) {
    CHECK(GPUWaitFence(ring.fences[i], 0u) == GPU_ERROR_INVALID_ARGUMENT);
  }

  CHECK(recordRing(&ring, 1u, 1u) && submitRing(&ring, 1u) == GPU_OK && checkRing(&ring, 3.0f));

  for (i = 0u; i < 3u; i++) {
    GPUDestroySemaphore(timeline[i]);
  }

  /* an empty command buffer is work too */
  CHECK(GPUAcquireCommandBuffer(ring.queues[0], NULL, &command) == GPU_OK);
  describeRing(&ring, 1u, submits, &info);
  submits[0].ppCommandBuffers = &command;
  info.queueCount             = 1u;
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &info) == GPU_OK);
  CHECK(GPUWaitFence(ring.fences[0], UINT64_MAX) == GPU_OK);
  destroyRing(&ring);

  return groupTestDestroy(&test);
}

/* devices that can't: launches that return only when they are done, too old
 * ones, and copies that go through host memory */
static bool
checkUnsupported(const char *artifact) {
  static const uint32_t       devices[2] = {0u, 0u};
  static const uint32_t       queues[2]  = {0u, 1u};
  GPUQueueSubmitExInfo        submits[MAX_RANKS];
  GPUDeviceGroupSubmitInfoEXT info;
  GPUPeerPropertiesEXT        properties;
  GroupTest                   test;
  Ring                        ring;
  FakeTopology                topology;
  GPUBuffer                  *far;
  GPUBuffer                  *peer;
  uint32_t                    i;

  for (i = 0u; i < 2u; i++) {
    fakeTopologySwitch(&topology, 2u, 18u);
    topology.computeMajor = i == 1u ? 6 : 9;

    if (i == 0u)
      setenv("CUDA_LAUNCH_BLOCKING", "1", 1);

    CHECK(groupTestCreate(&test, &topology, artifact, "meet"));
    unsetenv("CUDA_LAUNCH_BLOCKING");
    CHECK(createRing(&test, &ring, 2u, devices, queues) && recordRing(&ring, 1u, 1u));
    CHECK(GPUGetPeerPropertiesEXT(test.group, 0u, 1u, &properties) == GPU_OK);
    CHECK(properties.directAccess && !properties.concurrentAccess);
    CHECK(submitRing(&ring, 1u) == GPU_ERROR_UNSUPPORTED);
    CHECK(GPUDiscardCommandBuffer(ring.commands[0][0]) == GPU_OK);
    CHECK(GPUDiscardCommandBuffer(ring.commands[1][0]) == GPU_OK);
    destroyRing(&ring);
    CHECK(groupTestDestroy(&test));
  }

  /* the queues of a device can, also where no other device is reached */
  fakeTopologyBus(&topology, 2u, false);
  CHECK(groupTestCreate(&test, &topology, artifact, "meet"));
  CHECK(createRing(&test, &ring, 2u, devices, queues) && writeRing(&ring, 1.0f));
  CHECK(GPUGetPeerPropertiesEXT(test.group, 0u, 1u, &properties) == GPU_OK && !properties.concurrentAccess);
  CHECK(recordRing(&ring, 3u, 1u) && submitRing(&ring, 1u) == GPU_OK && checkRing(&ring, 1.0f));

  CHECK(far = groupTestBuffer(&test, 1u, VALUE_COUNT * sizeof(float), GPU_BUFFER_USAGE_STORAGE));
  CHECK(GPUCreatePeerBufferEXT(test.group, far, 0u, &peer) == GPU_OK);
  CHECK(recordRing(&ring, 1u, 1u) && recordCopy(ring.commands[1][0], ring.values[1], peer));
  describeRing(&ring, 1u, submits, &info);
  CHECK(GPUSubmitDeviceGroupEXT(test.group, &info) == GPU_ERROR_UNSUPPORTED);
  CHECK(GPUWaitFence(ring.fences[0], 0u) == GPU_ERROR_UNSUPPORTED);

  /* and not the next work of that command buffer's memory */
  CHECK(recordRing(&ring, 1u, 1u) && submitRing(&ring, 1u) == GPU_OK && checkRing(&ring, 1.0f));
  GPUDestroyBuffer(peer);
  GPUDestroyBuffer(far);
  destroyRing(&ring);

  return groupTestDestroy(&test);
}

typedef struct Submitter {
  Ring      ring;
  pthread_t thread;
  bool      ok;
} Submitter;

static bool
submitRecorded(Ring *ring) {
  GPUQueueSubmitExInfo        submits[MAX_RANKS];
  GPUDeviceGroupSubmitInfoEXT info;
  uint32_t                    i;
  uint32_t                    j;

  describeRing(ring, 1u, submits, &info);

  for (i = 0u; i < MAX_ROUNDS; i++) {
    for (j = 0u; j < ring->rankCount; j++) {
      submits[j].ppCommandBuffers = &ring->commands[j][i];
    }

    CHECK(GPUSubmitDeviceGroupEXT(ring->test->group, &info) == GPU_OK);

    for (j = 0u; j < ring->rankCount; j++) {
      CHECK(GPUWaitFence(ring->fences[j], UINT64_MAX) == GPU_OK);
    }
  }

  return true;
}

static void*
submitterRun(void *context) {
  Submitter *submitter;

  submitter     = context;
  submitter->ok = submitRecorded(&submitter->ring);

  return NULL;
}

/* two threads on the same queues, each naming them the other way round */
static bool
checkThreads(const char *artifact) {
  static const uint32_t devices[2][2] = {{0u, 1u}, {1u, 0u}};
  static const uint32_t queues[2]     = {1u, 1u};
  Submitter             submitters[2];
  GroupTest             test;
  FakeTopology          topology;
  uint32_t              run;
  uint32_t              i;

  fakeTopologySwitch(&topology, 2u, 18u);
  topology.channels = 1u;
  CHECK(groupTestCreate(&test, &topology, artifact, "meet"));

  for (i = 0u; i < 2u; i++) {
    CHECK(createRing(&test, &submitters[i].ring, 2u, devices[i], queues) && writeRing(&submitters[i].ring, (float)i));
  }

  for (run = 0u; run < THREAD_RUNS; run++) {
    for (i = 0u; i < 2u; i++) {
      CHECK(recordRing(&submitters[i].ring, MAX_ROUNDS, MAX_ROUNDS));
    }

    for (i = 0u; i < 2u; i++) {
      CHECK(pthread_create(&submitters[i].thread, NULL, submitterRun, &submitters[i]) == 0);
    }

    for (i = 0u; i < 2u; i++) {
      CHECK(pthread_join(submitters[i].thread, NULL) == 0);
    }

    for (i = 0u; i < 2u; i++) {
      CHECK(submitters[i].ok && checkRing(&submitters[i].ring, (float)i));
    }
  }

  for (i = 0u; i < 2u; i++) {
    destroyRing(&submitters[i].ring);
  }

  return groupTestDestroy(&test);
}

int
main(int argc, char **argv) {
  static const FakeKernel meet = {
    .name     = "meet",
    .describe = meetDescribe,
    .run      = meetRun,
    .send     = meetSend,
    .ready    = meetReady
  };
  static const FakeKernel rest = {.name = "rest", .describe = restDescribe, .run = restRun};
  FakeTopology topology;

  if (argc != 2) {
    fprintf(stderr, "usage: gpu-cuda-group-submit-test artifact.us\n");
    return 1;
  }

  fakeCudaAddKernel(&meet);
  fakeCudaAddKernel(&rest);

  /* all of a device's streams on one queue */
  fakeTopologySwitch(&topology, 8u, 18u);
  topology.channels = 1u;

  if (!checkRounds("a queue a device", &topology, argv[1], 8u))
    return 1;

  fakeTopologySwitch(&topology, 4u, 18u);

  if (!checkRounds("two queues a device", &topology, argv[1], 8u))
    return 1;

  fakeTopologySwitch(&topology, 1u, 0u);

  if (!checkRounds("one device", &topology, argv[1], 2u))
    return 1;

  fakeTopologySwitch(&topology, 4u, 18u);
  topology.computeMajor = 8;

  if (!checkRounds("devices with one domain", &topology, argv[1], 4u) || !checkRemote(argv[1]))
    return 1;

  if (!checkTimeline(argv[1]) || !checkOrder(argv[1]))
    return 1;

  puts("order ok");

  if (!checkRefusedLaunch(argv[1]))
    return 1;

  puts("refused launches ok");

  if (!checkArguments(argv[1]) || !checkUnsupported(argv[1]))
    return 1;

  puts("arguments ok");

  if (!checkThreads(argv[1]))
    return 1;

  puts("threads ok");

  return 0;
}
