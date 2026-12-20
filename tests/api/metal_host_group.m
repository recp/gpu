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


#include "../../src/backend/mt/common.h"
#include <assert.h>
#include <unistd.h>

enum { GROUPS = 2u, STRIDE = 256u, WORDS = 4u };

static GPUCommandBuffer*
record(GPUQueue *queue, GPUComputePipeline *pipeline, GPUBindGroup *group) {
  GPUCommandBuffer      *command;
  GPUComputePassEncoder *pass;

  assert(GPUAcquireCommandBuffer(queue, NULL, &command) == GPU_OK);
  assert((pass = GPUBeginComputePass(command, NULL)));
  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 0u, group, 0u, NULL);
  GPUDispatch(pass, WORDS, 1u, 1u);
  GPUEndComputePass(pass);
  return command;
}

static int
checkGroups(GPUDevice *device, const char *path) {
  GPUComputePipelineCreateInfo compute = {0};
  GPUBufferHostMemoryEXT       host = {0};
  GPUBufferCreateInfo          info = {0};
  GPUBindGroupCreateInfo       bindings = {0};
  GPUBindGroupEntry            entry = {0};
  GPUQueueSubmitInfo           submit = {0};
  GPUCommandBuffer            *commands[GROUPS];
  GPUBindGroup                *groups[GROUPS];
  GPUBindGroup               **shared;
  GPUQueue                    *queue;
  GPUShaderLibrary            *library;
  GPUShaderLayout             *layout;
  GPUComputePipeline          *pipeline;
  GPUBuffer                   *buffer;
  GPUFence                    *fence;
  NSData                      *shader;
  const char                  *requested;
  uint32_t                    *words;
  size_t                       page;
  uint32_t                     i, j;
  bool                         modern;

  queue     = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);
  modern    = mt_commandQueue(queue)->mode == MTCommandMode4;
  requested = getenv("GPU_METAL_MODE");
  if (requested && !strcmp(requested, "metal4") && !modern)
    return 77;
  if (requested && !strcmp(requested, "classic"))
    assert(!modern);

  shader = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path]];
  assert(shader && GPUCreateShaderLibraryFromUSL(device, shader.bytes, shader.length, &library) == GPU_OK);
  assert(GPUCreateShaderLayout(device, library, &layout) == GPU_OK);
  compute.layout     = layout->pipelineLayout;
  compute.library    = library;
  compute.entryPoint = "api_indirect_cs";
  assert(GPUCreateComputePipeline(device, &compute, &pipeline) == GPU_OK);
  assert(GPUWaitComputePipeline(pipeline) == GPU_OK);

  page = getpagesize();
  assert(!posix_memalign(&host.pData, page, page));
  memset(host.pData, 0, page);
  host.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_HOST_MEMORY_EXT;
  host.chain.structSize = sizeof(host);
  host.allocationSize   = page;
  info.chain.pNext      = &host;
  info.sizeBytes        = page;
  info.usage            = GPU_BUFFER_USAGE_STORAGE;
  assert(GPUCreateBuffer(device, &info, &buffer) == GPU_OK);

  bindings.layout     = layout->bindGroupLayouts[0];
  bindings.pEntries   = &entry;
  bindings.entryCount = 1u;
  entry.bindingType   = GPU_BINDING_STORAGE_BUFFER;
  entry.buffer.buffer = buffer;
  entry.buffer.size   = WORDS * sizeof(uint32_t);
  for (i = 0u; i < GROUPS; i++) {
    entry.buffer.offset = (i + 1u) * STRIDE;
    assert(GPUCreateBindGroup(device, &bindings, &groups[i]) == GPU_OK);
  }

  /* independent encoders race the promotion of the same immutable groups.
   * discarded commands must release their references too. */
  shared = groups;
  dispatch_apply(2u, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t worker) {
    @autoreleasepool {
      GPUCommandBuffer *command;
      uint32_t          round;

      for (round = 0u; round < 32u; round++) {
        command = record(queue, pipeline, shared[(round + worker) % GROUPS]);
        assert(GPUDiscardCommandBuffer(command) == GPU_OK);
      }
    }
  });

  for (i = 0u; i < GROUPS; i++) {
    commands[i] = record(queue, pipeline, groups[i]);
    if (modern)
      assert(!mt_commandBuffer(commands[i])->residencyEntries);
    GPUDestroyBindGroup(groups[i]);
  }
  assert(GPUCreateFence(device, NULL, &fence) == GPU_OK);
  submit.ppCommandBuffers   = commands;
  submit.commandBufferCount = GROUPS;
  submit.fence              = fence;
  assert(GPUQueueSubmit(queue, &submit) == GPU_OK);
  assert(GPUWaitFence(fence, UINT64_C(5000000000)) == GPU_OK);
  words = host.pData;
  for (i = 0u; i < GROUPS; i++) {
    for (j = 0u; j < STRIDE / sizeof(*words); j++) {
      assert(words[(i + 1u) * STRIDE / sizeof(*words) + j] == (j < WORDS ? j + 1u : 0u));
    }
  }
  GPUDestroyFence(fence);
  GPUDestroyBuffer(buffer);
  GPUDestroyComputePipeline(pipeline);
  GPUDestroyShaderLayout(layout);
  GPUDestroyShaderLibrary(library);
  free(host.pData);
  return 0;
}

int
main(int argc, char **argv) {
  @autoreleasepool {
    const GPUFeature     features[] = {GPU_FEATURE_COMPUTE, GPU_FEATURE_BUFFER_HOST_MEMORY_EXT,
                                       GPU_FEATURE_THREADED_UPLOADS};
    GPUDeviceCreateInfo info = {0};
    GPUInstance        *instance;
    GPUDevice          *device;
    GPUResult           result;
    int                 status;

    assert(argc == 2);
    assert(GPUCreateInstance(NULL, &instance) == GPU_OK);
    info.required.pFeatures    = features;
    info.required.featureCount = GPU_ARRAY_LEN(features);
    result = GPUCreateDevice(GPUGetAutoSelectedAdapter(instance), &info, &device);
    if (result == GPU_ERROR_UNSUPPORTED) {
      GPUDestroyInstance(instance);
      return 77;
    }
    assert(result == GPU_OK);
    status = checkGroups(device, argv[1]);
    GPUDestroyDevice(device);
    GPUDestroyInstance(instance);
    return status;
  }
}
