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

/* a group over the fake driver: what joins its devices, peers' buffers,
 * copies between them straight and through host memory, and one timeline */

#include "group_test.h"

enum {
  VALUE_COUNT = 5u << 20, /* 20 MiB: more than a stage's slots hold */
  BLOCK_SIZE  = 256u,
  ROUND_COUNT = 40u
};

typedef struct Scale {
  float factor;
  float bias;
} Scale;

/* scaled(values, output, params) */
static void
scaledDescribe(FakeCall *call) {
  uint64_t size;

  size              = (uint64_t)call->grid[0] * call->block[0] * sizeof(float);
  call->accessCount = 3u;
  call->accesses[0] = (FakeAccess){.address = *(const uint64_t *)call->params[0], .size = size};
  call->accesses[1] = (FakeAccess){.address = *(const uint64_t *)call->params[1], .size = size, .write = true};
  call->accesses[2] = (FakeAccess){.address = *(const uint64_t *)call->params[2], .size = sizeof(Scale)};
  call->nanoseconds = 400000.0;
}

static void
scaledRun(FakeCall *call) {
  const Scale *scale;
  const float *values;
  float       *output;
  uint32_t     count;
  uint32_t     i;

  values = (const float *)(uintptr_t)call->accesses[0].address;
  output = (float *)(uintptr_t)call->accesses[1].address;
  scale  = (const Scale *)(uintptr_t)call->accesses[2].address;
  count  = call->grid[0] * call->block[0];

  for (i = 0u; i < count; i++) {
    output[i] = values[i] * scale->factor + scale->bias;
  }
}

static bool
submit(GPUQueue         *queue,
       GPUCommandBuffer *cmdb,
       GPUSemaphore     *wait,
       uint64_t          waitValue,
       GPUSemaphore     *signal,
       uint64_t          signalValue,
       GPUResult         expected) {
  GPUQueueSubmitExInfo    info       = {0};
  GPUQueueSemaphoreWait   waitInfo   = {0};
  GPUQueueSemaphoreSignal signalInfo = {0};

  waitInfo.semaphore      = wait;
  waitInfo.value          = waitValue;
  waitInfo.waitStages     = (GPUPipelineStageMask)(GPU_STAGE_COMPUTE | GPU_STAGE_TRANSFER);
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

  CHECK(GPUQueueSubmitEx(queue, &info) == expected);

  return true;
}

static bool
recordCopy(GPUCommandBuffer *cmdb,
           GPUBuffer        *src,
           GPUBuffer        *dst,
           uint64_t          srcOffset,
           uint64_t          dstOffset,
           uint64_t          size) {
  GPUTransferPassEncoder *pass;
  GPUBufferCopyRegion     region = {0};

  region.srcOffset = srcOffset;
  region.dstOffset = dstOffset;
  region.sizeBytes = size;

  CHECK(pass = GPUBeginTransferPass(cmdb, "peer copy"));
  GPUCopyBufferToBuffer(pass, src, dst, &region);
  GPUEndTransferPass(pass);

  return true;
}

static bool
recordScale(GroupDevice *device, GPUCommandBuffer *cmdb, GPUBindGroup *params, GPUBindGroup *data) {
  GPUComputePassEncoder *pass;
  uint32_t               offset;

  offset = 0u;
  CHECK(pass = GPUBeginComputePass(cmdb, "scale"));
  GPUBindComputePipeline(pass, device->pipeline);
  GPUBindComputeGroup(pass, 0u, params, 1u, &offset);
  GPUBindComputeGroup(pass, 1u, data, 0u, NULL);
  GPUDispatch(pass, VALUE_COUNT / BLOCK_SIZE, 1u, 1u);
  GPUEndComputePass(pass);

  return true;
}

static bool
createGroups(GroupTest     *test,
             uint32_t       device,
             GPUBuffer     *in,
             GPUBuffer     *out,
             GPUBuffer     *params,
             GPUBindGroup **groups) {
  GPUBindGroupCreateInfo info       = {0};
  GPUBindGroupEntry      entries[2] = {0};
  GroupDevice           *native;

  native                   = &test->devices[device];
  entries[0].bindingType   = GPU_BINDING_UNIFORM_BUFFER;
  entries[0].buffer.buffer = params;
  entries[0].buffer.size   = sizeof(Scale);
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

/* device 0 fills a buffer and gives it to device 1 on its other queue while it
 * computes on; device 1 computes with what came, then with its own memory only */
static bool
checkExchange(const FakeTopology *topology, const char *artifact, bool direct) {
  const Scale       scale = {3.0f, 1.0f};
  GroupTest         test;
  GPUBindGroup     *groups[2][2] = {{NULL}};
  GPUBindGroup     *more[2]      = {NULL};
  GPUCommandBuffer *cmdb;
  GPUSemaphore     *timeline[2];
  GPUBuffer        *values;
  GPUBuffer        *filled;
  GPUBuffer        *other;
  GPUBuffer        *received;
  GPUBuffer        *result;
  GPUBuffer        *peer;
  GPUBuffer        *params[2];
  float            *data;
  uint64_t          size;
  uint32_t          slow;
  uint32_t          i;

  size = (uint64_t)VALUE_COUNT * sizeof(float);
  data = malloc(size);
  CHECK(data);
  CHECK(groupTestCreate(&test, topology, artifact, "scaled"));
  CHECK(values = groupTestBuffer(&test, 0u, size, GPU_BUFFER_USAGE_STORAGE));
  CHECK(filled = groupTestBuffer(&test, 0u, size, GPU_BUFFER_USAGE_STORAGE));
  CHECK(other = groupTestBuffer(&test, 0u, size, GPU_BUFFER_USAGE_STORAGE));
  CHECK(received = groupTestBuffer(&test, 1u, size, GPU_BUFFER_USAGE_STORAGE));
  CHECK(result = groupTestBuffer(&test, 1u, size, GPU_BUFFER_USAGE_STORAGE));

  for (i = 0u; i < 2u; i++) {
    CHECK(params[i] = groupTestBuffer(&test, i, sizeof(scale), GPU_BUFFER_USAGE_UNIFORM));
    CHECK(groupTestWrite(&test, i, params[i], &scale, sizeof(scale)));
  }

  for (i = 0u; i < VALUE_COUNT; i++) {
    data[i] = (float)(i & 1023u);
  }

  CHECK(groupTestWrite(&test, 0u, values, data, size));

  /* the handle is device 0's, the memory device 1's */
  CHECK(GPUCreatePeerBufferEXT(test.group, received, 1u, &peer) == GPU_ERROR_INVALID_ARGUMENT);
  CHECK(GPUCreatePeerBufferEXT(test.group, received, 0u, &peer) == GPU_OK);
  CHECK(peer->device == test.handles[0] && peer->sizeBytes == size);
  CHECK(((peer->usage & GPU_BUFFER_USAGE_STORAGE) != 0u) == direct);

  CHECK(createGroups(&test, 0u, values, filled, params[0], groups[0]));
  CHECK(createGroups(&test, 0u, values, other, params[0], more));
  CHECK(createGroups(&test, 1u, received, result, params[1], groups[1]));
  CHECK(GPUCreateGroupSemaphoreEXT(test.group, NULL, timeline) == GPU_OK);

  slow = 0u;

  for (i = 0u; i < ROUND_COUNT; i++) {
    if (i >= ROUND_COUNT - 2u) {
      fakeCudaClearOps();
      fakeCudaHold(true);
    }

    /* 1: filled */
    CHECK(GPUAcquireCommandBuffer(test.devices[0].queues[0], "fill", &cmdb) == GPU_OK);
    CHECK(recordScale(&test.devices[0], cmdb, groups[0][0], groups[0][1]));
    CHECK(submit(test.devices[0].queues[0], cmdb, NULL, 0u, timeline[0], i * 3u + 1u, GPU_OK));

    /* 2: across, on the other queue */
    CHECK(GPUAcquireCommandBuffer(test.devices[0].queues[1], "send", &cmdb) == GPU_OK);
    CHECK(recordCopy(cmdb, filled, peer, 0u, 0u, size / 2u));
    CHECK(recordCopy(cmdb, filled, peer, size / 2u, size / 2u, size - size / 2u));
    CHECK(submit(test.devices[0].queues[1], cmdb, timeline[0], i * 3u + 1u, timeline[0], i * 3u + 2u, GPU_OK));

    /* meanwhile */
    CHECK(GPUAcquireCommandBuffer(test.devices[0].queues[0], "more", &cmdb) == GPU_OK);
    CHECK(recordScale(&test.devices[0], cmdb, more[0], more[1]));
    CHECK(submit(test.devices[0].queues[0], cmdb, NULL, 0u, NULL, 0u, GPU_OK));

    /* 3: device 1 computes with it */
    CHECK(GPUAcquireCommandBuffer(test.devices[1].queues[0], "use", &cmdb) == GPU_OK);
    CHECK(recordScale(&test.devices[1], cmdb, groups[1][0], groups[1][1]));
    CHECK(submit(test.devices[1].queues[0], cmdb, timeline[1], i * 3u + 2u, timeline[1], i * 3u + 3u, GPU_OK));

    /* device 0 fills again only after that */
    CHECK(GPUAcquireCommandBuffer(test.devices[0].queues[0], "next", &cmdb) == GPU_OK);
    CHECK(submit(test.devices[0].queues[0], cmdb, timeline[0], i * 3u + 3u, NULL, 0u, GPU_OK));

    if (i >= ROUND_COUNT - 2u)
      slow = fakeCudaSlowCalls();

    fakeCudaHold(false);
    CHECK(groupTestWait(&test));
  }

  /* warm: nothing made, nothing waited for on the host, and both at once */
  CHECK(slow == 0u);
  CHECK(groupTestOverlap(0) > 0.0);

  CHECK(groupTestRead(&test, 1u, result, data, size));

  for (i = 0u; i < VALUE_COUNT; i++) {
    CHECK(data[i] == ((float)(i & 1023u) * 3.0f + 1.0f) * 3.0f + 1.0f);
  }

  /* back again, read by device 0 from where it is */
  CHECK(GPUAcquireCommandBuffer(test.devices[0].queues[1], "fetch", &cmdb) == GPU_OK);
  CHECK(recordCopy(cmdb, peer, other, 64u, 0u, size - 64u));
  CHECK(submit(test.devices[0].queues[1], cmdb, NULL, 0u, NULL, 0u, GPU_OK));
  CHECK(groupTestWait(&test));
  CHECK(groupTestRead(&test, 0u, other, data, size - 64u));

  for (i = 0u; i < VALUE_COUNT - 16u; i++) {
    CHECK(data[i] == (float)((i + 16u) & 1023u) * 3.0f + 1.0f);
  }

  /* a wait nothing signals would never end, and a timeline doesn't go back */
  CHECK(GPUAcquireCommandBuffer(test.devices[1].queues[0], "never", &cmdb) == GPU_OK);
  CHECK(submit(test.devices[1].queues[0], cmdb, timeline[1], 10000u, NULL, 0u, GPU_ERROR_INVALID_ARGUMENT));
  CHECK(GPUAcquireCommandBuffer(test.devices[1].queues[0], "back", &cmdb) == GPU_OK);
  CHECK(submit(test.devices[1].queues[0], cmdb, NULL, 0u, timeline[1], 1u, GPU_ERROR_INVALID_ARGUMENT));

  for (i = 0u; i < 2u; i++) {
    GPUDestroySemaphore(timeline[i]);
    GPUDestroyBindGroup(groups[i][0]);
    GPUDestroyBindGroup(groups[i][1]);
    GPUDestroyBindGroup(more[i]);
    GPUDestroyBuffer(params[i]);
  }

  GPUDestroyBuffer(peer);
  GPUDestroyBuffer(values);
  GPUDestroyBuffer(filled);
  GPUDestroyBuffer(other);
  GPUDestroyBuffer(received);
  GPUDestroyBuffer(result);
  free(data);

  return groupTestDestroy(&test);
}

/* the pairs of a machine with direct links, a switch, only a bus, and no
 * management library */
static bool
checkTopology(void) {
  FakeTopology         topology;
  GroupTest            test;
  GPUPeerPropertiesEXT properties;
  uint32_t             i;

  fakeTopologySwitch(&topology, 8u, 18u);
  CHECK(groupTestCreate(&test, &topology, NULL, NULL));

  for (i = 1u; i < 8u; i++) {
    CHECK(GPUGetPeerPropertiesEXT(test.group, 0u, i, &properties) == GPU_OK);
    CHECK(properties.link == GPU_PEER_LINK_FABRIC_EXT && properties.linkCount == 18u);
    CHECK(properties.busDistance == GPU_PEER_BUS_HOST_NODE_EXT);
    CHECK(properties.directAccess && properties.atomics && properties.performanceRank == 0u);
  }

  CHECK(GPUGetPeerPropertiesEXT(test.group, 3u, 3u, &properties) == GPU_OK);
  CHECK(properties.link == GPU_PEER_LINK_SAME_EXT && properties.directAccess);
  CHECK(GPUGetPeerPropertiesEXT(test.group, 0u, 8u, &properties) == GPU_ERROR_INVALID_ARGUMENT);
  CHECK(groupTestDestroy(&test));

  /* 0 and 1 joined by two links, 2 on the bus, 3 out of reach */
  fakeTopologyBus(&topology, 4u, true);
  topology.links[0][1] = topology.links[1][0] = 2u;

  for (i = 0u; i < 3u; i++) {
    topology.peer[i][3]     = topology.peer[3][i] = false;
    topology.distance[i][3] = topology.distance[3][i] = 50u;
    topology.rank[i][3]     = topology.rank[3][i] = 2u;
    topology.rank[i][2]     = topology.rank[2][i] = 1u;
  }

  CHECK(groupTestCreate(&test, &topology, NULL, NULL));
  CHECK(GPUGetPeerPropertiesEXT(test.group, 1u, 0u, &properties) == GPU_OK);
  CHECK(properties.link == GPU_PEER_LINK_FABRIC_EXT && properties.linkCount == 2u);
  CHECK(properties.busDistance == GPU_PEER_BUS_ONE_SWITCH_EXT && properties.directAccess);
  CHECK(GPUGetPeerPropertiesEXT(test.group, 0u, 2u, &properties) == GPU_OK);
  CHECK(properties.link == GPU_PEER_LINK_BUS_EXT && properties.linkCount == 0u);
  CHECK(properties.directAccess && !properties.atomics && properties.performanceRank == 1u);
  CHECK(GPUGetPeerPropertiesEXT(test.group, 3u, 0u, &properties) == GPU_OK);
  CHECK(properties.link == GPU_PEER_LINK_BUS_EXT && properties.busDistance == GPU_PEER_BUS_HOST_NODES_EXT);
  CHECK(!properties.directAccess && !properties.atomics && properties.performanceRank == 2u);
  CHECK(groupTestDestroy(&test));

  /* the driver says who can reach whom without it */
  topology.noManagement = true;
  CHECK(groupTestCreate(&test, &topology, NULL, NULL));
  CHECK(GPUGetPeerPropertiesEXT(test.group, 0u, 1u, &properties) == GPU_OK);
  CHECK(properties.link == GPU_PEER_LINK_UNKNOWN_EXT && properties.busDistance == GPU_PEER_BUS_UNKNOWN_EXT);
  CHECK(properties.directAccess && properties.linkCount == 0u);
  CHECK(groupTestDestroy(&test));

  /* a device holds fewer peers than there are: the rest are staged */
  fakeTopologyBus(&topology, 8u, true);
  topology.peerLimit = 4u;
  CHECK(groupTestCreate(&test, &topology, NULL, NULL));
  CHECK(GPUGetPeerPropertiesEXT(test.group, 0u, 4u, &properties) == GPU_OK && properties.directAccess);
  CHECK(GPUGetPeerPropertiesEXT(test.group, 0u, 5u, &properties) == GPU_OK && !properties.directAccess);

  return groupTestDestroy(&test);
}

int
main(int argc, char **argv) {
  static const FakeKernel kernel = {.name = "scaled", .describe = scaledDescribe, .run = scaledRun};
  FakeTopology            topology;

  if (argc != 2) {
    fprintf(stderr, "usage: gpu-cuda-device-group-test artifact.us\n");
    return 1;
  }

  fakeCudaAddKernel(&kernel);

  if (!checkTopology())
    return 1;

  puts("topology ok");
  fakeTopologySwitch(&topology, 2u, 4u);

  if (!checkExchange(&topology, argv[1], true))
    return 1;

  puts("straight copies ok");
  fakeTopologyBus(&topology, 2u, false);

  if (!checkExchange(&topology, argv[1], false))
    return 1;

  puts("copies through host memory ok");

  return 0;
}
