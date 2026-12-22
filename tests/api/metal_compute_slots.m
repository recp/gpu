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


/* compute passes that go on in one encoder: each starts with empty argument
 * slots, though only those a dispatch could read are cleared. passes swap
 * groups, layouts and buffers of both kinds, and every word must match. */

#include "../../src/backend/mt/common.h"
#include "../../src/api/descr/descriptor_internal.h"
#include <assert.h>
#include <unistd.h>

enum { WORDS = 64u, BUFFERS = 3u, MIXES = 4u, SUMS = 2u, PASSES = 96u };

typedef struct Kernel {
  GPUShaderLibrary   *library;
  GPUShaderLayout    *layout;
  GPUComputePipeline *pipeline;
} Kernel;

static void
openKernel(GPUDevice *device, const char *path, const char *entry, Kernel *kernel) {
  GPUComputePipelineCreateInfo info = {0};
  NSData                      *shader;

  shader = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path]];
  assert(shader && GPUCreateShaderLibraryFromUSL(device, shader.bytes, shader.length, &kernel->library) == GPU_OK);
  assert(GPUCreateShaderLayout(device, kernel->library, &kernel->layout) == GPU_OK);
  info.layout     = kernel->layout->pipelineLayout;
  info.library    = kernel->library;
  info.entryPoint = entry;
  assert(GPUCreateComputePipeline(device, &info, &kernel->pipeline) == GPU_OK);
  assert(GPUWaitComputePipeline(kernel->pipeline) == GPU_OK);
}

static void
closeKernel(Kernel *kernel) {
  GPUDestroyComputePipeline(kernel->pipeline);
  GPUDestroyShaderLayout(kernel->layout);
  GPUDestroyShaderLibrary(kernel->library);
}

static GPUBindGroup*
makeGroup(GPUDevice *device, const Kernel *kernel, GPUBuffer *const *buffers, const uint8_t *order, uint32_t count) {
  GPUBindGroupCreateInfo info = {0};
  GPUBindGroupEntry      entries[BUFFERS] = {0};
  GPUBindGroup          *group;
  uint32_t               i;

  for (i = 0u; i < count; i++) {
    entries[i].binding       = i;
    entries[i].bindingType   = i + 1u < count ? GPU_BINDING_READ_ONLY_STORAGE_BUFFER : GPU_BINDING_STORAGE_BUFFER;
    entries[i].buffer.buffer = buffers[order[i]];
    entries[i].buffer.size   = WORDS * sizeof(uint32_t);
  }
  info.layout     = kernel->layout->bindGroupLayouts[0];
  info.pEntries   = entries;
  info.entryCount = count;
  assert(GPUCreateBindGroup(device, &info, &group) == GPU_OK);
  return group;
}

static void
order(GPUCommandBuffer *command, GPUBuffer *buffer) {
  GPUBufferBarrier edge = {0};
  GPUBarrierBatch  batch = {0};

  edge.buffer              = buffer;
  edge.sizeBytes           = WORDS * sizeof(uint32_t);
  edge.srcAccess           = GPU_ACCESS_SHADER_WRITE;
  edge.dstAccess           = GPU_ACCESS_SHADER_READ | GPU_ACCESS_SHADER_WRITE;
  batch.srcStages          = GPU_STAGE_COMPUTE;
  batch.dstStages          = GPU_STAGE_COMPUTE;
  batch.bufferBarrierCount = 1u;
  batch.pBufferBarriers    = &edge;
  GPUEncodeBarriers(command, &batch);
}

static void
dispatch(GPUCommandBuffer *command, const Kernel *kernel, GPUBindGroup *group) {
  GPUComputePassEncoder *pass;

  assert((pass = GPUBeginComputePass(command, NULL)));
  GPUBindComputePipeline(pass, kernel->pipeline);
  if (group)
    GPUBindComputeGroup(pass, 0u, group, 0u, NULL);
  GPUDispatch(pass, WORDS, 1u, 1u);
  GPUEndComputePass(pass);
}

/* a slot this pass's pipeline may read and nobody bound holds null; one it
 * can't read may keep its old address */
static void
checkEmptySlots(GPUQueue *queue, const Kernel *mix, const Kernel *sum, GPUBindGroup *sumGroup) {
  GPUCommandBuffer *command;
  MTArgumentState  *slots;

  assert(((GPUPipelineLayoutPriv *)mix->layout->pipelineLayout->_priv)->bufferSlots == 3u);
  assert(((GPUPipelineLayoutPriv *)sum->layout->pipelineLayout->_priv)->bufferSlots == 7u);
  assert(GPUAcquireCommandBuffer(queue, NULL, &command) == GPU_OK);
  slots = &mt_commandBuffer(command)->computeArguments;
  dispatch(command, sum, sumGroup);
  assert(slots->bufferMask == 7u && !slots->staleMask);
  dispatch(command, mix, NULL);
  assert(slots->bufferMask == 4u && slots->staleMask == 4u);
  dispatch(command, sum, NULL);
  assert(!slots->bufferMask && !slots->staleMask);
  assert(GPUDiscardCommandBuffer(command) == GPU_OK);
}

static int
checkSlots(GPUDevice *device, char **paths) {
  static const uint8_t mixes[MIXES][2] = {{0, 1}, {1, 0}, {2, 1}, {0, 2}};
  static const uint8_t sums[SUMS][3]   = {{0, 1, 2}, {2, 1, 0}};

  GPUBufferHostMemoryEXT host = {0};
  GPUBufferCreateInfo    info = {0};
  GPUQueueSubmitInfo     submit = {0};
  GPUCommandBuffer      *command;
  GPUBindGroup          *mixGroups[MIXES], *sumGroups[SUMS];
  GPUBuffer             *buffers[BUFFERS];
  GPUQueue              *queue;
  GPUFence              *fence;
  Kernel                 mix, sum;
  const char            *requested;
  uint32_t              *words[BUFFERS];
  uint32_t               want[BUFFERS][WORDS];
  size_t                 page;
  uint32_t               i, j, round, seed, pick;
  const uint8_t         *o;
  bool                   modern;

  queue     = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);
  modern    = mt_commandQueue(queue)->mode == MTCommandMode4;
  requested = getenv("GPU_METAL_MODE");
  if (requested && !strcmp(requested, "metal4") && !modern)
    return 77;

  openKernel(device, paths[0], "slots_mix", &mix);
  openKernel(device, paths[1], "slots_sum", &sum);

  /* the first is the caller's memory, the others the device's */
  page = getpagesize();
  assert(!posix_memalign(&host.pData, page, page));
  host.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_HOST_MEMORY_EXT;
  host.chain.structSize = sizeof(host);
  host.allocationSize   = page;
  info.sizeBytes        = page;
  info.usage            = GPU_BUFFER_USAGE_STORAGE;
  for (i = 0u; i < BUFFERS; i++) {
    info.chain.pNext = i ? NULL : &host;
    assert(GPUCreateBuffer(device, &info, &buffers[i]) == GPU_OK);
    assert((words[i] = GPUGetBufferHostAddress(buffers[i])));
    for (j = 0u; j < WORDS; j++)
      words[i][j] = want[i][j] = 1000u * i + j;
  }
  for (i = 0u; i < MIXES; i++)
    mixGroups[i] = makeGroup(device, &mix, buffers, mixes[i], 2u);
  for (i = 0u; i < SUMS; i++)
    sumGroups[i] = makeGroup(device, &sum, buffers, sums[i], 3u);

  /* Metal's own validation stops at a null buffer, as it should */
  if (modern && !getenv("MTL_DEBUG_LAYER"))
    checkEmptySlots(queue, &mix, &sum, sumGroups[0]);

  /* the second round runs on a command buffer that was used before */
  assert(GPUCreateFence(device, NULL, &fence) == GPU_OK);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;
  submit.fence              = fence;
  for (seed = 7u, round = 0u; round < 3u; round++) {
    assert(GPUAcquireCommandBuffer(queue, NULL, &command) == GPU_OK);
    for (i = 0u; i < PASSES; i++) {
      seed = seed * 1664525u + 1013904223u;
      pick = (seed >> 16) % (MIXES + SUMS);
      if (pick < MIXES) {
        o = mixes[pick];
        dispatch(command, &mix, mixGroups[pick]);
        for (j = 0u; j < WORDS; j++)
          want[o[1]][j] = want[o[1]][j] * 3u + want[o[0]][j] + 1u;
        order(command, buffers[o[1]]);
      } else {
        o = sums[pick - MIXES];
        dispatch(command, &sum, sumGroups[pick - MIXES]);
        for (j = 0u; j < WORDS; j++)
          want[o[2]][j] += want[o[0]][j] ^ want[o[1]][j];
        order(command, buffers[o[2]]);
      }
    }
    assert(GPUQueueSubmit(queue, &submit) == GPU_OK);
    assert(GPUWaitFence(fence, UINT64_C(5000000000)) == GPU_OK);
    GPUResetFence(fence);
    for (i = 0u; i < BUFFERS; i++)
      assert(!memcmp(words[i], want[i], sizeof(want[i])));
  }

  GPUDestroyFence(fence);
  for (i = 0u; i < MIXES; i++)
    GPUDestroyBindGroup(mixGroups[i]);
  for (i = 0u; i < SUMS; i++)
    GPUDestroyBindGroup(sumGroups[i]);
  for (i = 0u; i < BUFFERS; i++)
    GPUDestroyBuffer(buffers[i]);
  closeKernel(&sum);
  closeKernel(&mix);
  free(host.pData);
  return 0;
}

int
main(int argc, char **argv) {
  @autoreleasepool {
    const GPUFeature       features[] = {GPU_FEATURE_COMPUTE, GPU_FEATURE_BUFFER_HOST_MEMORY_EXT};
    GPUDeviceCreateInfo    info = {0};
    GPUInstance           *instance;
    GPUDevice             *device;
    GPUResult              result;
    int                    status;

    assert(argc == 3);
    assert(GPUCreateInstance(NULL, &instance) == GPU_OK);
    info.required.pFeatures    = features;
    info.required.featureCount = GPU_ARRAY_LEN(features);
    result = GPUCreateDevice(GPUGetAutoSelectedAdapter(instance), &info, &device);
    if (result == GPU_ERROR_UNSUPPORTED) {
      GPUDestroyInstance(instance);
      return 77;
    }
    assert(result == GPU_OK);
    status = checkSlots(device, argv + 1);
    GPUDestroyDevice(device);
    GPUDestroyInstance(instance);
    return status;
  }
}
