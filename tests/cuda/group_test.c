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

#include "group_test.h"

static void*
readFile(const char *path, uint64_t *outSize) {
  FILE *file;
  void *data;
  long  size;

  if (!(file = path ? fopen(path, "rb") : NULL))
    return NULL;

  data = NULL;

  if (fseek(file, 0, SEEK_END) == 0 && (size = ftell(file)) > 0 && fseek(file, 0, SEEK_SET) == 0
      && (data = malloc((size_t)size)) && fread(data, 1u, (size_t)size, file) == (size_t)size) {
    *outSize = (uint64_t)size;
  } else {
    free(data);
    data = NULL;
  }

  fclose(file);

  return data;
}

/* what a call before may leave behind for the next one to trip over */
static __attribute__((noinline)) void
dirtyStack(void) {
  volatile uint8_t bytes[8192];
  uint32_t         i;

  for (i = 0u; i < sizeof(bytes); i++) {
    bytes[i] = 0xffu;
  }
}

GPUResult
groupTestPipeline(const GroupDevice   *device,
                  const char          *entry,
                  const GPUConstant   *constants,
                  uint32_t             count,
                  GPUComputePipeline **outPipeline) {
  GPUComputePipelineCreateInfo info = {0};
  GPUPipelineConstants         own  = {0};

  own.chain.sType       = GPU_STRUCTURE_TYPE_PIPELINE_CONSTANTS;
  own.chain.structSize  = sizeof(own);
  own.pConstants        = constants;
  own.constantCount     = count;
  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.chain.pNext      = count > 0u ? &own : NULL;
  info.layout           = device->layout->pipelineLayout;
  info.library          = device->library;
  info.entryPoint       = entry;

  return GPUCreateComputePipeline(device->device, &info, outPipeline);
}

static bool
createDevice(GroupTest        *test,
             GPUAdapter       *adapter,
             GroupDevice      *device,
             const char       *entry,
             const GPUFeature *feature) {
  GPUDeviceCreateInfo info   = {0};
  GPUQueueRequest     queues = {0};

  queues.type                = GPU_QUEUE_COMPUTE_BIT;
  queues.count               = 2u;
  info.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  info.chain.structSize      = sizeof(info);
  info.queues.pRequests      = &queues;
  info.queues.requestCount   = 1u;
  info.required.pFeatures    = feature;
  info.required.featureCount = feature ? 1u : 0u;

  dirtyStack();
  CHECK(GPUCreateDevice(adapter, &info, &device->device) == GPU_OK);
  CHECK(device->queues[0] = GPUGetQueue(device->device, GPU_QUEUE_COMPUTE_BIT, 0u));
  CHECK(device->queues[1] = GPUGetQueue(device->device, GPU_QUEUE_COMPUTE_BIT, 1u));

  if (!entry)
    return true;

  CHECK(GPUCreateShaderLibraryFromUSL(device->device, test->artifact, test->artifactSize, &device->library) == GPU_OK);
  CHECK(GPUCreateShaderLayout(device->device, device->library, &device->layout) == GPU_OK);
  CHECK(groupTestPipeline(device, entry, NULL, 0u, &device->pipeline) == GPU_OK);

  return true;
}

static bool
createGroup(GroupTest          *test,
            const FakeTopology *topology,
            const char         *artifact,
            const char         *entry,
            const GPUFeature   *feature) {
  GPUInstanceCreateInfo       info      = {0};
  GPUDeviceGroupCreateInfoEXT groupInfo = {0};
  GPUAdapter                 *adapters[FAKE_MAX_DEVICES];
  uint32_t                    i;

  memset(test, 0, sizeof(*test));
  fakeCudaSetTopology(topology);

  info.chain.sType      = GPU_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.preferredBackend = GPU_BACKEND_CUDA;
  info.enableValidation = true;
  test->deviceCount     = topology->deviceCount;

  CHECK(!entry || (test->artifact = readFile(artifact, &test->artifactSize)));
  CHECK(GPUCreateInstance(&info, &test->instance) == GPU_OK);
  CHECK(GPUEnumerateAdapters(test->instance, &test->deviceCount, adapters) == GPU_OK);
  CHECK(test->deviceCount == topology->deviceCount);

  for (i = 0u; i < test->deviceCount; i++) {
    CHECK(createDevice(test, adapters[i], &test->devices[i], entry, feature));
    test->handles[i] = test->devices[i].device;
  }

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_DEVICE_GROUP_CREATE_INFO_EXT;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.ppDevices        = test->handles;
  groupInfo.deviceCount      = test->deviceCount;
  CHECK(GPUCreateDeviceGroupEXT(&groupInfo, &test->group) == GPU_OK);

  return true;
}

bool
groupTestCreate(GroupTest *test, const FakeTopology *topology, const char *artifact, const char *entry) {
  return createGroup(test, topology, artifact, entry, NULL);
}

bool
groupTestCreateWith(GroupTest          *test,
                    const FakeTopology *topology,
                    const char         *artifact,
                    const char         *entry,
                    GPUFeature          feature) {
  return createGroup(test, topology, artifact, entry, &feature);
}

bool
groupTestDestroy(GroupTest *test) {
  uint32_t i;

  GPUDestroyDeviceGroupEXT(test->group);

  for (i = 0u; i < test->deviceCount; i++) {
    GPUDestroyComputePipeline(test->devices[i].pipeline);
    GPUDestroyShaderLayout(test->devices[i].layout);
    GPUDestroyShaderLibrary(test->devices[i].library);
    GPUDestroyDevice(test->devices[i].device);
  }

  GPUDestroyInstance(test->instance);
  free(test->artifact);
  fakeCudaClearOps();
  CHECK(fakeCudaErrors() == 0u);
  CHECK(fakeCudaLive() == 0u);

  return true;
}

GPUBuffer*
groupTestBuffer(GroupTest *test, uint32_t device, uint64_t size, GPUBufferUsageFlags usage) {
  GPUBufferCreateInfo info = {0};
  GPUBuffer          *buffer;

  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.sizeBytes        = size;
  info.usage            = usage | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
  buffer                = NULL;

  return GPUCreateBuffer(test->devices[device].device, &info, &buffer) == GPU_OK ? buffer : NULL;
}

bool
groupTestWrite(GroupTest *test, uint32_t device, GPUBuffer *buffer, const void *data, uint64_t size) {
  return GPUQueueWriteBuffer(test->devices[device].queues[0], buffer, 0u, data, size) == GPU_OK
         && GPUQueueWaitIdle(test->devices[device].queues[0]) == GPU_OK;
}

bool
groupTestRead(GroupTest *test, uint32_t device, GPUBuffer *buffer, void *data, uint64_t size) {
  return GPUQueueReadBuffer(test->devices[device].queues[0], buffer, 0u, data, size) == GPU_OK;
}

bool
groupTestWait(GroupTest *test) {
  uint32_t i;

  for (i = 0u; i < test->deviceCount; i++) {
    CHECK(GPUQueueWaitIdle(test->devices[i].queues[0]) == GPU_OK);
    CHECK(GPUQueueWaitIdle(test->devices[i].queues[1]) == GPU_OK);
  }

  return true;
}

double
groupTestOverlap(int device) {
  const FakeOp *ops;
  double        overlap;
  double        start;
  double        end;
  uint32_t      count;
  uint32_t      i;
  uint32_t      j;

  ops     = fakeCudaOps(&count);
  overlap = 0.0;

  for (i = 0u; i < count; i++) {
    for (j = 0u; ops[i].kind == FAKE_OP_KERNEL && j < count; j++) {
      if (ops[j].kind != FAKE_OP_COPY
          || (device >= 0 && (ops[i].device != device
                              || (ops[j].srcDevice != device && ops[j].dstDevice != device)))) {
        continue;
      }

      start    = ops[i].start > ops[j].start ? ops[i].start : ops[j].start;
      end      = ops[i].end < ops[j].end ? ops[i].end : ops[j].end;
      overlap += end > start ? end - start : 0.0;
    }
  }

  return overlap;
}

double
groupTestSpan(void) {
  const FakeOp *ops;
  double        start;
  double        end;
  uint32_t      count;
  uint32_t      i;

  ops   = fakeCudaOps(&count);
  start = count > 0u ? ops[0].start : 0.0;
  end   = start;

  for (i = 0u; i < count; i++) {
    start = ops[i].start < start ? ops[i].start : start;
    end   = ops[i].end > end ? ops[i].end : end;
  }

  return end - start;
}
