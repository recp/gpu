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
/*
 * a subgroup's sums and shuffles of halves, with the validation layer on: Vulkan has them behind a feature of their own
 * (shaderSubgroupExtendedTypes). a device without it (GPU_VULKAN_SUBGROUP_EXTENDED_TYPES=0 hides it) runs the same
 * library, its halves held in 32 bits.
 *   subgroup_halves <subgroup_halves.us>
 */

#include "../api/test.h"
#include "../../src/api/device_internal.h"
#include "../../src/api/instance_internal.h"

enum {
  SH_LANES = 64u,
  SH_SKIP  = 77
};

typedef struct SHTest {
  GPUInstance        *instance;
  GPUDevice          *device;
  GPUShaderLibrary   *library;
  GPUShaderLayout    *layout;
  GPUComputePipeline *pipeline;
  GPUBuffer          *agreed;
  GPUBindGroup       *group;
  GPUFence           *fence;
} SHTest;

static bool
sh_run(SHTest *t, GPUQueue *queue) {
  GPUQueueSubmitInfo     submit = {0};
  GPUCommandBuffer      *cmdb   = NULL;
  GPUComputePassEncoder *pass;

  if (GPUAcquireCommandBuffer(queue, "subgroup-halves", &cmdb) != GPU_OK || !cmdb)
    return false;

  if (!(pass = GPUBeginComputePass(cmdb, "subgroup-halves"))) {
    (void)GPUDiscardCommandBuffer(cmdb);
    return false;
  }

  GPUBindComputePipeline(pass, t->pipeline);
  GPUBindComputeGroup(pass, 0u, t->group, 0u, NULL);
  GPUDispatch(pass, 1u, 1u, 1u);
  GPUEndComputePass(pass);

  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.commandBufferCount = 1u;
  submit.ppCommandBuffers   = &cmdb;
  submit.fence              = t->fence;

  return GPUQueueSubmit(queue, &submit) == GPU_OK && GPUWaitFence(t->fence, UINT64_MAX) == GPU_OK;
}

static bool
sh_make(SHTest *t, const char *path) {
  GPUComputePipelineCreateInfo pipeline = {0};
  GPUBufferCreateInfo          buffer   = {0};
  GPUBindGroupCreateInfo       group    = {0};
  GPUBindGroupEntry            entry    = {0};
  void                        *bytecode;
  uint64_t                     size;
  bool                         ok;

  if (!(bytecode = gpu_test_read_file(path, &size)))
    return false;

  ok = GPUCreateShaderLibraryFromUSL(t->device, bytecode, size, &t->library) == GPU_OK
       && GPUCreateShaderLayout(t->device, t->library, &t->layout) == GPU_OK;
  free(bytecode);

  if (!ok)
    return false;

  pipeline.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline.chain.structSize = sizeof(pipeline);
  pipeline.layout           = t->layout->pipelineLayout;
  pipeline.library          = t->library;
  pipeline.entryPoint       = "subgroup_halves_cs";

  buffer.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer.chain.structSize = sizeof(buffer);
  buffer.sizeBytes        = SH_LANES * sizeof(uint32_t);
  buffer.usage            = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC;

  if (GPUCreateComputePipeline(t->device, &pipeline, &t->pipeline) != GPU_OK
      || GPUCreateBuffer(t->device, &buffer, &t->agreed) != GPU_OK)
    return false;

  entry.bindingType   = GPU_BINDING_STORAGE_BUFFER;
  entry.buffer.buffer = t->agreed;
  entry.buffer.size   = buffer.sizeBytes;

  group.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  group.chain.structSize = sizeof(group);
  group.layout           = t->layout->bindGroupLayouts[0];
  group.entryCount       = 1u;
  group.pEntries         = &entry;

  return GPUCreateBindGroup(t->device, &group, &t->group) == GPU_OK
         && GPUCreateFence(t->device, NULL, &t->fence) == GPU_OK;
}

int
main(int argc, char **argv) {
  static const GPUFeature features[] = {GPU_FEATURE_SUBGROUPS, GPU_FEATURE_SHADER_F16};
  GPUInstanceCreateInfo   instance   = {0};
  GPUDeviceCreateInfo     device     = {0};
  GPUAdapterCapabilities  caps;
  GPUAdapter             *adapter = NULL;
  GPUQueue               *queue;
  SHTest                  t = {0};
  uint32_t                agreed[SH_LANES] = {0};
  uint32_t                i;
  int                     rc = 1;

  if (argc != 2) {
    fprintf(stderr, "usage: %s <subgroup_halves.us>\n", argv[0]);
    return 2;
  }

  instance.chain.sType      = GPU_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instance.chain.structSize = sizeof(instance);
  instance.preferredBackend = GPU_BACKEND_VULKAN;
  instance.enableValidation = true;

  if (GPUCreateInstance(&instance, &t.instance) != GPU_OK || !t.instance
      || gpu_test_request_adapter(t.instance, &adapter) != GPU_OK || !adapter
      || GPUGetAdapterCapabilities(adapter, &caps) != GPU_OK) {
    fprintf(stderr, "subgroup halves: no validated Vulkan adapter\n");
    goto done;
  }

  if (!GPUIsFeatureSupported(adapter, GPU_FEATURE_SUBGROUPS) || !GPUIsFeatureSupported(adapter, GPU_FEATURE_SHADER_F16)
      || !(caps.limits.subgroupStages & GPU_SHADER_STAGE_COMPUTE_BIT) || caps.limits.minSubgroupSize < 2u) {
    fprintf(stderr, "subgroup halves: the device has no subgroups or no halves\n");
    rc = SH_SKIP;
    goto done;
  }

  device.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  device.chain.structSize      = sizeof(device);
  device.required.featureCount = 2u;
  device.required.pFeatures    = features;

  if (gpu_test_create_device(adapter, &device, &t.device) != GPU_OK || !t.device
      || !(queue = GPUGetQueue(t.device, GPU_QUEUE_COMPUTE, 0u)) || !sh_make(&t, argv[1]) || !sh_run(&t, queue)
      || GPUQueueReadBuffer(queue, t.agreed, 0u, agreed, sizeof(agreed)) != GPU_OK) {
    fprintf(stderr, "subgroup halves: the kernel didn't run\n");
    goto done;
  }

  for (i = 0u, rc = 0; i < SH_LANES; i++) {
    if (agreed[i] != i) {
      fprintf(stderr, "subgroup halves: lane %u's halves aren't its floats\n", i);
      rc = 1;
      break;
    }
  }

  if (t.instance->validationError) {
    fprintf(stderr, "subgroup halves: the validation layer objects\n");
    rc = 1;
  }

done:
  GPUDestroyFence(t.fence);
  GPUDestroyBindGroup(t.group);
  GPUDestroyBuffer(t.agreed);
  GPUDestroyComputePipeline(t.pipeline);
  GPUDestroyShaderLayout(t.layout);
  GPUDestroyShaderLibrary(t.library);
  if (t.device)
    GPUDestroyDevice(t.device);
  if (t.instance)
    GPUDestroyInstance(t.instance);

  return rc;
}
