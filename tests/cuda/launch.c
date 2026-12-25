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

/* push constants as a kernel's last parameter, and kernels launched in
 * clusters, over the fake driver */

#include "group_test.h"
#include "../../src/api/library_internal.h"

#include <stddef.h>

enum {
  VALUE_COUNT = 1024u,
  BLOCK_SIZE  = 64u
};

typedef struct Push {
  uint32_t offset;
  uint32_t count;
  float    factor;
} Push;

static uint32_t gCluster[3]; /* the last launch's */

static void
pushedDescribe(FakeCall *call) {
  const Push *push;
  uint64_t    offset;
  uint64_t    size;

  push              = call->params[2];
  offset            = (uint64_t)push->offset * sizeof(float);
  size              = (uint64_t)push->count * sizeof(float);
  call->accessCount = 2u;
  call->accesses[0] = (FakeAccess){.address = *(const uint64_t *)call->params[0] + offset, .size = size};
  call->accesses[1] = (FakeAccess){.address = *(const uint64_t *)call->params[1] + offset, .size = size, .write = true};
  memcpy(gCluster, call->cluster, sizeof(gCluster));
}

static void
pushedRun(FakeCall *call) {
  const Push  *push;
  const float *values;
  float       *output;
  uint32_t     i;

  push   = call->params[2];
  values = (const float *)(uintptr_t)call->accesses[0].address;
  output = (float *)(uintptr_t)call->accesses[1].address;

  for (i = 0u; i < push->count; i++) {
    output[i] = values[i] * push->factor;
  }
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
  Push                   push;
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
      GPUSetComputePushConstants(pass, offsetof(Push, offset), sizeof(push.offset), &push.offset);
      GPUSetComputePushConstants(pass, offsetof(Push, factor), sizeof(push.factor), &push.factor);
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

int
main(int argc, char **argv) {
  static const FakeKernel kernels[2] = {
    {.name = "pushed", .describe = pushedDescribe, .run = pushedRun},
    {.name = "pushedPair", .describe = pushedDescribe, .run = pushedRun, .cluster = {2u, 1u, 1u}}
  };
  static const uint32_t none[3] = {0u, 0u, 0u};

  if (argc != 2) {
    fprintf(stderr, "usage: gpu-cuda-launch-test artifact.us\n");
    return 1;
  }

  fakeCudaAddKernel(&kernels[0]);
  fakeCudaAddKernel(&kernels[1]);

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

  return 0;
}
