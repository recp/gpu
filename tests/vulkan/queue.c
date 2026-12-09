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

#include <gpu/gpu.h>

#include "backend/vk/common.h"
#include "api/buffer_internal.h"
#include "api/cmdqueue_internal.h"
#include "api/descr/descriptor_internal.h"
#include "api/device_internal.h"
#include "api/instance_internal.h"
#include "api/suballoc_internal.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum {
  VULKAN_COMMAND_BATCH_SIZE       = 4u,
  VULKAN_TRANSFER_TEST_BYTES      = 64u * 1024u,
  VULKAN_BUFFER_UPLOADS_PER_SLOT  = GPU_VK_BUFFER_TRANSFER_CAPACITY /
                                    VULKAN_TRANSFER_TEST_BYTES,
  VULKAN_TEXTURE_UPLOADS_PER_SLOT = GPU_VK_TEXTURE_TRANSFER_CAPACITY /
                                    VULKAN_TRANSFER_TEST_BYTES,
  VULKAN_WARM_ITERATIONS          = 256u,
  VULKAN_STAGING_KEEP             = 16u * 1024u * 1024u, /* cmdque.c's VK_TRANSFER_STAGING_KEEP */
  VULKAN_LARGE_TRANSFER_BYTES     = 24u * 1024u * 1024u,
  VULKAN_BATCH_TEXTURE_SIZE       = 64u
};

typedef struct CompletionProbe {
  GPUCommandBuffer *cmdb;
  uint32_t          count;
} CompletionProbe;

#ifdef VK_EXT_descriptor_buffer
typedef struct DescriptorBufferProbe {
  uint32_t bindCallCount;
  uint32_t offsetCallCount;
  uint32_t boundBufferCount;
  uint32_t offsetSetCount;
  uint32_t lastFirstSet;
  uint32_t lastSetCount;
  bool     valid;
} DescriptorBufferProbe;
#endif

_Static_assert(sizeof(GPUPipelineStatisticsResult) == 11u * sizeof(uint64_t),
               "pipeline statistics result layout changed");

#define VULKAN_CHECK(label, expression)                                     \
  do {                                                                      \
    if (ok && !(expression)) {                                              \
      fprintf(stderr, "vulkan queue check failed: %s\n", label);            \
      ok = 0;                                                               \
    }                                                                       \
  } while (0)

static uint8_t kBufferUpload[VULKAN_TRANSFER_TEST_BYTES];
static uint8_t kTextureUpload[VULKAN_TRANSFER_TEST_BYTES];
static GPUTexture *kBatchTexture; /* open_transfer_batch's, made at its first use */

static int
feature_set_contains(const GPUFeatureSet *set, GPUFeature feature) {
  uint32_t i;

  if (!set || !set->pFeatures) {
    return 0;
  }

  for (i = 0; i < set->featureCount; i++) {
    if (set->pFeatures[i] == feature) {
      return 1;
    }
  }

  return 0;
}

static void
on_complete(void *sender, GPUCommandBuffer *cmdb) {
  CompletionProbe *probe;

  probe       = sender;
  probe->cmdb = cmdb;
  probe->count++;
}

#ifdef VK_EXT_descriptor_buffer
static VKAPI_ATTR void VKAPI_CALL
descriptor_probe_bind(VkCommandBuffer                         command,
                      uint32_t                                bufferCount,
                      const VkDescriptorBufferBindingInfoEXT *bufferInfos) {
  DescriptorBufferProbe *probe;
  uint32_t               i;

  probe = (DescriptorBufferProbe *)(uintptr_t)command;

  if (!probe) {
    return;
  }

  probe->bindCallCount++;
  probe->boundBufferCount = bufferCount;
  probe->valid            = probe->valid && bufferCount > 0u && bufferInfos;

  for (i = 0u; probe->valid && i < bufferCount; i++) {
    probe->valid = bufferInfos[i].sType ==
                     VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT
                   && bufferInfos[i].address != 0u;
  }
}

static VKAPI_ATTR void VKAPI_CALL
descriptor_probe_offsets(VkCommandBuffer     command,
                         VkPipelineBindPoint bindPoint,
                         VkPipelineLayout    layout,
                         uint32_t            firstSet,
                         uint32_t            setCount,
                         const uint32_t     *bufferIndices,
                         const VkDeviceSize *offsets) {
  DescriptorBufferProbe *probe;
  uint32_t               i;

  probe = (DescriptorBufferProbe *)(uintptr_t)command;

  if (!probe) {
    return;
  }

  probe->offsetCallCount++;
  probe->offsetSetCount += setCount;
  probe->lastFirstSet = firstSet;
  probe->lastSetCount = setCount;
  probe->valid        = probe->valid
                        && bindPoint == VK_PIPELINE_BIND_POINT_COMPUTE && layout
                        && setCount > 0u && bufferIndices && offsets;

  for (i = 0u; probe->valid && i < setCount; i++) {
    probe->valid = bufferIndices[i] < probe->boundBufferCount;
  }
}

static bool
descriptor_probe_group(GPUApi                *api,
                       GPUComputePassEncoder *pass,
                       GPUPipelineLayout     *pipeline,
                       uint32_t               groupIndex,
                       GPUBindGroup          *group) {
  return api->descriptor.bindComputeGroup(pass,
                                          pipeline,
                                          groupIndex,
                                          group,
                                          0u,
                                          NULL);
}

static int
descriptor_buffer_state_shadow(GPUDevice *gpuDevice) {
  GPUDeviceVk                device      = {0};
  GPUBindGroupLayoutVk       layout      = {0};
  GPUPipelineLayoutVk        pipelineVk  = {0};
  GPUPipelineLayout          pipeline    = {0};
  GPUDescriptorBufferChunkVk chunks[3]   = {0};
  GPUBindGroupVk             groupsVk[3] = {0};
  GPUBindGroup               groups[3]   = {0};
  GPUComputeEncoderVk        encoder     = {0};
  GPUComputePassEncoder      pass        = {0};
  DescriptorBufferProbe      probe       = {0};
  GPUApi                    *api;
  VkDevice                   deviceHandle;
  VkPipelineLayout           layoutHandle;
  uint32_t                   i;

  api = deviceApi(gpuDevice);

  if (!api || !api->descriptor.bindComputeGroup) {
    return 0;
  }

  probe.valid                       = true;
  deviceHandle                      = (VkDevice)(uintptr_t)1u;
  layoutHandle                      = (VkPipelineLayout)(uintptr_t)2u;
  device.bindDescriptorBuffers      = descriptor_probe_bind;
  device.setDescriptorBufferOffsets = descriptor_probe_offsets;
  device.descriptorBuffer           = true;
  layout.gpuDevice                  = &device;
  layout.device                     = deviceHandle;
  layout.descriptorBuffer           = true;
  pipelineVk.device                 = deviceHandle;
  pipelineVk.layout                 = layoutHandle;
  pipelineVk.descriptorBuffer       = true;
  pipeline._native                  = &pipelineVk;
  chunks[0].address                 = 0x1000u;
  chunks[1].address                 = 0x2000u;
  chunks[2].address                 = 0x3000u;

  for (i = 0u; i < 3u; i++) {
    groupsVk[i].layout           = &layout;
    groupsVk[i].descriptorChunk  = &chunks[i];
    groupsVk[i].device           = deviceHandle;
    groupsVk[i].descriptorOffset = (VkDeviceSize)i * 64u;
    groups[i]._native            = &groupsVk[i];
  }

  encoder.command        = (VkCommandBuffer)(uintptr_t)&probe;
  encoder.bindPoint      = VK_PIPELINE_BIND_POINT_COMPUTE;
  encoder.pipelineLayout = layoutHandle;
  pass._priv             = &encoder;

  if (!descriptor_probe_group(api, &pass, &pipeline, 0u, &groups[0])
      || probe.bindCallCount != 1u || probe.offsetCallCount != 1u
      || probe.offsetSetCount != 1u || encoder.descriptors.chunkCount != 1u
      || !descriptor_probe_group(api, &pass, &pipeline, 0u, &groups[0])
      || probe.bindCallCount != 1u || probe.offsetCallCount != 1u
      || !descriptor_probe_group(api, &pass, &pipeline, 1u, &groups[0])
      || probe.bindCallCount != 1u || probe.offsetCallCount != 2u
      || probe.offsetSetCount != 2u || probe.lastFirstSet != 1u
      || probe.lastSetCount != 1u
      || !descriptor_probe_group(api, &pass, &pipeline, 0u, &groups[1])
      || probe.bindCallCount != 2u || probe.offsetCallCount != 3u
      || probe.offsetSetCount != 4u || probe.lastFirstSet != 0u
      || probe.lastSetCount != 2u || encoder.descriptors.chunkCount != 2u
      || !descriptor_probe_group(api, &pass, &pipeline, 1u, &groups[2])
      || probe.bindCallCount != 3u || probe.offsetCallCount != 4u
      || probe.offsetSetCount != 6u || probe.lastSetCount != 2u
      || encoder.descriptors.chunkCount != 2u || !probe.valid) {
    return 0;
  }

  memset(encoder.descriptors.groups, 0, sizeof(encoder.descriptors.groups));

  if (!descriptor_probe_group(api, &pass, &pipeline, 0u, &groups[1])
      || probe.bindCallCount != 3u || probe.offsetCallCount != 5u
      || probe.offsetSetCount != 7u || probe.lastFirstSet != 0u
      || probe.lastSetCount != 1u || !probe.valid) {
    return 0;
  }

  return 1;
}
#else
static int
descriptor_buffer_state_shadow(GPUDevice *device) {
  (void)device;
  return 1;
}
#endif

static int
descriptor_binding_path(GPUDevice *device,
                        GPUQueue  *queue,
                        GPUFence  *fence,
                        bool       bindless) {
  GPUBindlessLayoutEXT          bindlessInfo     = {0};
  GPUBindGroupLayoutEntry       layoutEntries[2] = {0};
  GPUBindGroupLayoutEntry       dynamicEntry     = {0};
  GPUBindGroupLayoutCreateInfo  layoutInfo       = {0};
  GPUBindGroupLayoutCreateInfo  dynamicInfo      = {0};
  GPUBindGroupEntry             groupEntry       = {0};
  GPUBindGroupCreateInfo        groupInfo        = {0};
  GPUPipelineLayoutCreateInfo   pipelineInfo     = {0};
  GPUQueueSubmitInfo            submitInfo       = {0};
  GPUBufferCreateInfo           bufferInfo       = {0};
  GPUBindGroupLayout           *layouts[2];
#ifdef VK_EXT_descriptor_buffer
  VkDescriptorGetInfoEXT        samplerGetInfo = {0};
#endif
  GPUDeviceVk                  *deviceVk;
  GPUBindGroupLayout           *layout;
  GPUBindGroupLayout           *dynamicLayout;
  GPUBindGroupLayoutVk         *layoutVk;
  GPUBindGroupLayoutVk         *dynamicLayoutVk;
  GPUPipelineLayout            *pipelineLayout;
  GPUPipelineLayout            *mixedPipelineLayout;
  GPUPipelineLayoutVk          *pipelineLayoutVk;
  GPUPipelineLayoutVk          *mixedPipelineLayoutVk;
  GPUBindGroup                 *group;
  GPUBindGroupVk               *groupVk;
  GPUBuffer                    *buffer;
  GPUCommandBuffer             *cmdb;
  GPUComputePassEncoder        *pass;
  GPUComputeEncoderVk          *passVk;
#ifdef VK_EXT_descriptor_buffer
  const GPUDescriptorBindingVk *samplerBinding;
  VkSampler                     sampler;
  uint8_t                      *expectedSampler;
  const uint8_t                *actualSampler;
#endif
  int                           ok;
#ifdef VK_EXT_descriptor_buffer
  uint32_t                      bindingIndex;
  uint32_t                      samplerIndex;
#endif

#ifdef VK_EXT_descriptor_buffer
#endif

  deviceVk            = device ? device->_priv : NULL;
  layout              = NULL;
  dynamicLayout       = NULL;
  pipelineLayout      = NULL;
  mixedPipelineLayout = NULL;
  group               = NULL;
  buffer              = NULL;
  cmdb                = NULL;
#ifdef VK_EXT_descriptor_buffer
  expectedSampler     = NULL;
#endif
  ok                  = 0;

  if (!deviceVk) {
    return 0;
  }

  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.label            = "vulkan-descriptor-buffer";
  bufferInfo.sizeBytes        = 256u;
  bufferInfo.usage            = GPU_BUFFER_USAGE_UNIFORM |
                                GPU_BUFFER_USAGE_COPY_DST;

  if (GPUCreateBuffer(device, &bufferInfo, &buffer) != GPU_OK || !buffer) {
    goto cleanup;
  }

  layoutEntries[0].binding                        = 0u;
  layoutEntries[0].bindingType                    = GPU_BINDING_UNIFORM_BUFFER;
  layoutEntries[0].visibility                     = GPU_SHADER_STAGE_COMPUTE_BIT;
  layoutEntries[0].arrayCount                     = bindless ? 2u : 1u;
  layoutEntries[1].binding                        = 1u;
  layoutEntries[1].bindingType                    = GPU_BINDING_SAMPLER;
  layoutEntries[1].visibility                     = GPU_SHADER_STAGE_COMPUTE_BIT;
  layoutEntries[1].arrayCount                     = 2u;
  layoutEntries[1].immutableSampler               = true;
  layoutEntries[1].immutableSamplerDesc.minFilter = GPU_FILTER_LINEAR;
  layoutEntries[1].immutableSamplerDesc.magFilter = GPU_FILTER_LINEAR;
  layoutEntries[1].immutableSamplerDesc.mipFilter = GPU_MIP_FILTER_LINEAR;
  layoutEntries[1].immutableSamplerDesc.addressU  = GPU_ADDRESS_MODE_REPEAT;
  layoutEntries[1].immutableSamplerDesc.addressV  = GPU_ADDRESS_MODE_REPEAT;
  layoutEntries[1].immutableSamplerDesc.addressW  = GPU_ADDRESS_MODE_REPEAT;

  bindlessInfo.chain.sType      = GPU_STRUCTURE_TYPE_BINDLESS_LAYOUT_EXT;
  bindlessInfo.chain.structSize = sizeof(bindlessInfo);

  layoutInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO;
  layoutInfo.chain.structSize = sizeof(layoutInfo);
  layoutInfo.chain.pNext      = bindless ? &bindlessInfo.chain : NULL;
  layoutInfo.label            = "vulkan-descriptor-layout";
  layoutInfo.entryCount       = 2u;
  layoutInfo.pEntries         = layoutEntries;

  if (GPUCreateBindGroupLayout(device, &layoutInfo, &layout) != GPU_OK
      || !layout) {
    goto cleanup;
  }

  dynamicEntry.binding          = 0u;
  dynamicEntry.bindingType      = GPU_BINDING_UNIFORM_BUFFER;
  dynamicEntry.visibility       = GPU_SHADER_STAGE_COMPUTE_BIT;
  dynamicEntry.arrayCount       = 1u;
  dynamicEntry.hasDynamicOffset = true;
  dynamicInfo.chain.sType       = GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO;
  dynamicInfo.chain.structSize  = sizeof(dynamicInfo);
  dynamicInfo.label             = "vulkan-dynamic-descriptor-layout";
  dynamicInfo.entryCount        = 1u;
  dynamicInfo.pEntries          = &dynamicEntry;

  if (GPUCreateBindGroupLayout(device,
                               &dynamicInfo,
                               &dynamicLayout) != GPU_OK
      || !dynamicLayout) {
    goto cleanup;
  }

  groupEntry.binding         = 0u;
  groupEntry.arrayIndex      = bindless ? 1u : 0u;
  groupEntry.bindingType     = GPU_BINDING_UNIFORM_BUFFER;
  groupEntry.buffer.buffer   = buffer;
  groupEntry.buffer.size     = bufferInfo.sizeBytes;
  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.label            = "vulkan-descriptor-group";
  groupInfo.layout           = layout;
  groupInfo.entryCount       = bindless ? 0u : 1u;
  groupInfo.pEntries         = bindless ? NULL : &groupEntry;

  if (GPUCreateBindGroup(device, &groupInfo, &group) != GPU_OK || !group) {
    goto cleanup;
  }

  if (bindless
      && GPUUpdateBindGroupEXT(group, 1u, &groupEntry) != GPU_OK) {
    goto cleanup;
  }

  layouts[0]                        = layout;
  pipelineInfo.chain.sType          = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipelineInfo.chain.structSize     = sizeof(pipelineInfo);
  pipelineInfo.bindGroupLayoutCount = 1u;
  pipelineInfo.ppBindGroupLayouts   = layouts;

  if (GPUCreatePipelineLayout(device,
                              &pipelineInfo,
                              &pipelineLayout) != GPU_OK
      || !pipelineLayout) {
    goto cleanup;
  }

  layouts[1]                        = dynamicLayout;
  pipelineInfo.label                = "vulkan-mixed-descriptor-pipeline";
  pipelineInfo.bindGroupLayoutCount = 2u;

  if (GPUCreatePipelineLayout(device,
                              &pipelineInfo,
                              &mixedPipelineLayout) != GPU_OK
      || !mixedPipelineLayout
      || GPUAcquireCommandBuffer(queue,
                                 "vulkan-descriptor-bind",
                                 &cmdb) != GPU_OK
      || !cmdb || !(pass = GPUBeginComputePass(cmdb,
                                               "vulkan-descriptor-bind"))) {
    goto cleanup;
  }

  pipelineLayoutVk = pipelineLayout->_native;
  passVk           = pass->_priv;

  if (!pipelineLayoutVk || !passVk) {
    GPUEndComputePass(pass);
    goto cleanup;
  }

  pass->_pipelineLayout              = pipelineLayout;
  passVk->pipelineLayout             = pipelineLayoutVk->layout;
  passVk->descriptors.pipelineLayout = pipelineLayoutVk;
  GPUBindComputeGroup(pass, 0u, group, 0u, NULL);

  ok = pass->_boundGroups[0] == group;
  GPUEndComputePass(pass);

  if (!ok) {
    goto cleanup;
  }

  pass = GPUBeginComputePass(cmdb, "vulkan-descriptor-set-fallback");

  if (!pass) {
    ok = 0;
    goto cleanup;
  }

  mixedPipelineLayoutVk = mixedPipelineLayout->_native;
  passVk                = pass->_priv;

  if (!mixedPipelineLayoutVk || !passVk) {
    GPUEndComputePass(pass);
    ok = 0;
    goto cleanup;
  }

  pass->_pipelineLayout              = mixedPipelineLayout;
  passVk->pipelineLayout             = mixedPipelineLayoutVk->layout;
  passVk->descriptors.pipelineLayout = mixedPipelineLayoutVk;
  GPUBindComputeGroup(pass, 0u, group, 0u, NULL);

  ok = pass->_boundGroups[0] == group;
  GPUEndComputePass(pass);

  if (!ok) {
    goto cleanup;
  }

  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.commandBufferCount = 1u;
  submitInfo.ppCommandBuffers   = &cmdb;
  submitInfo.fence              = fence;

  if (GPUQueueSubmit(queue, &submitInfo) != GPU_OK
      || GPUWaitFence(fence, 5000000000ull) != GPU_OK) {
    ok = 0;
    goto cleanup;
  }

  layoutVk        = layout->_native;
  dynamicLayoutVk = dynamicLayout->_native;
  groupVk         = group->_native;
  ok              = layoutVk && dynamicLayoutVk && groupVk && mixedPipelineLayoutVk
                    && layoutVk->descriptorBuffer == deviceVk->descriptorBuffer
                    && !dynamicLayoutVk->descriptorBuffer
                    && !mixedPipelineLayoutVk->descriptorBuffer;
#ifdef VK_EXT_descriptor_buffer
  if (ok && deviceVk->descriptorBuffer) {
    samplerBinding = NULL;

    for (bindingIndex = 0u; bindingIndex < layoutVk->descriptorBindingCount; bindingIndex++) {
      if (layoutVk->descriptorBindings[bindingIndex].binding == 1u) {
        samplerBinding = &layoutVk->descriptorBindings[bindingIndex];
        break;
      }
    }

    ok = pipelineLayoutVk->descriptorBuffer && groupVk->descriptorChunk
         && groupVk->set && buffer->_gpuAddress != 0u && samplerBinding
         && samplerBinding->immutableSamplers && samplerBinding->count == 2u
         && samplerBinding->size > 0u;

    if (ok) {
      expectedSampler = malloc((size_t)samplerBinding->size);
      ok              = expectedSampler != NULL;
    }

    for (samplerIndex = 0u; ok && samplerIndex < samplerBinding->count; samplerIndex++) {
      sampler                      = samplerBinding->immutableSamplers[samplerIndex];
      samplerGetInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
      samplerGetInfo.type          = VK_DESCRIPTOR_TYPE_SAMPLER;
      samplerGetInfo.data.pSampler = &sampler;
      deviceVk->getDescriptor(deviceVk->device,
                              &samplerGetInfo,
                              samplerBinding->size,
                              expectedSampler);
      actualSampler = (const uint8_t *)groupVk->descriptorChunk->mapped +
                      groupVk->descriptorOffset + samplerBinding->offset +
                      samplerBinding->size * samplerIndex;
      ok            = memcmp(actualSampler,
                             expectedSampler,
                             samplerBinding->size) == 0;
    }
  } else
#endif
  if (ok) {
    ok = groupVk->set != VK_NULL_HANDLE;
  }

cleanup:
#ifdef VK_EXT_descriptor_buffer
  free(expectedSampler);
#endif
  GPUDestroyBindGroup(group);
  GPUDestroyPipelineLayout(mixedPipelineLayout);
  GPUDestroyPipelineLayout(pipelineLayout);
  GPUDestroyBindGroupLayout(dynamicLayout);
  GPUDestroyBindGroupLayout(layout);
  GPUDestroyBuffer(buffer);
  return ok;
}

static int
wait_queue(GPUQueue *queue, GPUFence *fence) {
  GPUQueueSubmitInfo submitInfo = {0};
  GPUCommandBuffer  *cmdb;

  cmdb = NULL;

  if (!queue || !fence
      || GPUAcquireCommandBuffer(queue, "vulkan-transfer-wait", &cmdb) != GPU_OK
      || !cmdb) {
    return 0;
  }

  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.commandBufferCount = 1u;
  submitInfo.ppCommandBuffers   = &cmdb;
  submitInfo.fence              = fence;
  return GPUQueueSubmit(queue, &submitInfo) == GPU_OK
         && GPUWaitFence(fence, UINT64_MAX) == GPU_OK;
}

/* host-visible device memory (an integrated GPU's) is written straight while
 * nothing the queue was given runs or waits, through the transfer batch while
 * something does (buffer.c's vk_writeBuffer); a texture upload left open in
 * the batch is such a thing, so the buffer's writes after it take the batch
 * on every device */
static int
open_transfer_batch(GPUQueue *queue, GPUBuffer *buffer) {
  GPUTextureCreateInfo  info   = {0};
  GPUTextureWriteRegion region = {0};
  GPUQueueVk           *native;
  GPUBufferVk          *bufferVk;

  native   = queue ? queue->_priv : NULL;
  bufferVk = buffer ? buffer->_priv : NULL;

  if (!native || !bufferVk) {
    return 0;
  }

  if (!bufferVk->deviceMapped) {
    return 1;
  }

  if (!kBatchTexture) {
    info.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
    info.chain.structSize = sizeof(info);
    info.label            = "vulkan-transfer-batch";
    info.dimension        = GPU_TEXTURE_DIMENSION_2D;
    info.format           = GPU_FORMAT_RGBA8_UNORM;
    info.width            = VULKAN_BATCH_TEXTURE_SIZE;
    info.height           = VULKAN_BATCH_TEXTURE_SIZE;
    info.depthOrLayers    = 1u;
    info.mipLevelCount    = 1u;
    info.sampleCount      = 1u;
    info.usage            = GPU_TEXTURE_USAGE_COPY_DST;

    if (GPUCreateTexture(queue->_device, &info, &kBatchTexture) != GPU_OK
        || !kBatchTexture) {
      return 0;
    }
  }

  region.width        = VULKAN_BATCH_TEXTURE_SIZE;
  region.height       = VULKAN_BATCH_TEXTURE_SIZE;
  region.depth        = 1u;
  region.layerCount   = 1u;
  region.bytesPerRow  = VULKAN_BATCH_TEXTURE_SIZE * 4u;
  region.rowsPerImage = VULKAN_BATCH_TEXTURE_SIZE;
  return GPUQueueWriteTexture(queue,
                              kBatchTexture,
                              &region,
                              kTextureUpload,
                              VULKAN_BATCH_TEXTURE_SIZE *
                                VULKAN_BATCH_TEXTURE_SIZE * 4u) == GPU_OK
         && native->transferOpen;
}

static int
frame_time_roundtrip(GPUDevice *device,
                     GPUQueue  *queue,
                     GPUFence  *fence) {
  GPUFrameStats      stats;
  GPUQueueSubmitInfo submitInfo = {0};
  GPUCommandBuffer  *cmdb;

  GPUResetStats(device);
  cmdb = NULL;

  if (GPUAcquireCommandBuffer(queue, "vulkan-frame-time", &cmdb) != GPU_OK
      || !cmdb) {
    return 0;
  }

  cmdb->_recordsGPUFrameTime    = true;
  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.commandBufferCount = 1u;
  submitInfo.ppCommandBuffers   = &cmdb;
  submitInfo.fence              = fence;

  if (GPUQueueSubmit(queue, &submitInfo) != GPU_OK
      || GPUWaitFence(fence, 5000000000ull) != GPU_OK
      || GPUGetLastFrameStats(device, &stats) != GPU_OK) {
    return 0;
  }

  return stats.gpuFrameMs > 0.0;
}

static int
buffer_transfers_reuse(GPUDevice *device,
                       GPUQueue  *queue,
                       GPUFence  *fence) {
  GPUQueueVk         *native;
  GPUBufferCreateInfo bufferInfo = {0};
  GPUTransferSlotVk   slots[GPU_VK_TRANSFER_SLOT_COUNT];
  GPUBuffer          *buffer;
  GPUBufferVk        *bufferNative;
  GPUBuffer          *readback;
  GPUBuffer          *readbackBefore;
  GPUBufferVk        *readbackNative;
  VkBuffer            readbackBuffer;
  VkDeviceMemory      readbackMemory;
  void               *readbackMapped;
  uint64_t            readbackCapacity;
  uint32_t            value;
  uint32_t            copied;
  uint32_t            used;
  int                 stagedReads;
  int                 ok;

  native = queue ? queue->_priv : NULL;
  buffer = NULL;

  if (!native || !device) {
    return 0;
  }

  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.label            = "vulkan-sync-buffer-transfer";
  bufferInfo.sizeBytes        = sizeof(kBufferUpload);
  bufferInfo.usage            = GPU_BUFFER_USAGE_COPY_SRC |
                                GPU_BUFFER_USAGE_COPY_DST;

  if (GPUCreateBuffer(device, &bufferInfo, &buffer) != GPU_OK || !buffer) {
    return 0;
  }

  bufferNative   = buffer->_priv;
  ok             = bufferNative != NULL;
  readbackBefore = native->readbackStaging;
  /* host-visible device memory the host caches is read from its mapping */
  stagedReads    = ok && (!bufferNative->mapped || bufferNative->stagedReads);

  /* nothing in flight: such memory is written straight, no batch opens */
  if (ok && bufferNative->deviceMapped) {
    ok = GPUQueueWaitIdle(queue) == GPU_OK
         && GPUQueueWriteBuffer(queue,
                                buffer,
                                0u,
                                kBufferUpload,
                                sizeof(kBufferUpload)) == GPU_OK
         && !native->transferOpen;
  }

  ok = ok && open_transfer_batch(queue, buffer);

  for (uint32_t i = 0u;
       ok && i < GPU_VK_TRANSFER_SLOT_COUNT *
                 VULKAN_BUFFER_UPLOADS_PER_SLOT;
       i++) {
    value = UINT32_C(0x12340000) + i;
    memcpy(kBufferUpload, &value, sizeof(value));
    ok = GPUQueueWriteBuffer(queue,
                             buffer,
                             0u,
                             kBufferUpload,
                             sizeof(kBufferUpload)) == GPU_OK
         && native->transferOpen;
  }

  copied = 0u;
  ok     = ok && GPUQueueReadBuffer(queue,
                                    buffer,
                                    0u,
                                    &copied,
                                    sizeof(copied)) == GPU_OK
           && copied == value && !native->transferOpen;

  if (!ok) {
    (void)wait_queue(queue, fence);
    GPUDestroyBuffer(buffer);
    return 0;
  }

  /* uploads take finished slots first, so only some may be set up (all
   * of them only while the GPU lags behind); each set up one is whole */
  used = 0u;

  for (uint32_t i = 0u; i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
    GPUBufferVk *upload;

    slots[i] = native->transferSlots[i];
    upload   = slots[i].uploadStaging ? slots[i].uploadStaging->_priv : NULL;

    /* set up for uploads (a readback's slot has a command, its staging is the queue's) */
    if (!slots[i].uploadStaging) {
      continue;
    }

    used++;

    if (!slots[i].command || !slots[i].fence || !upload
        || !upload->buffer || !upload->memory || !upload->mapped
        || slots[i].uploadCapacity < VULKAN_TRANSFER_TEST_BYTES) {
      (void)wait_queue(queue, fence);
      GPUDestroyBuffer(buffer);
      return 0;
    }
  }

  if (used == 0u) {
    (void)wait_queue(queue, fence);
    GPUDestroyBuffer(buffer);
    return 0;
  }

  readback         = native->readbackStaging;
  readbackNative   = readback ? readback->_priv : NULL;
  readbackBuffer   = readbackNative ? readbackNative->buffer : VK_NULL_HANDLE;
  readbackMemory   = readbackNative ? readbackNative->memory : VK_NULL_HANDLE;
  readbackMapped   = readbackNative ? readbackNative->mapped : NULL;
  readbackCapacity = native->readbackCapacity;

  /* a staged read sets up the queue's readback staging; one from the
   * mapping leaves it as it was */
  if (stagedReads ? !readbackNative || !readbackBuffer || !readbackMemory
                    || !readbackMapped || readbackCapacity < sizeof(value)
                  : readback != readbackBefore) {
    (void)wait_queue(queue, fence);
    GPUDestroyBuffer(buffer);
    return 0;
  }

  for (uint32_t i = 0u; i < 16u; i++) {
    value  = UINT32_C(0xabc00000) + i;
    copied = 0u;

    if (!open_transfer_batch(queue, buffer)
        || GPUQueueWriteBuffer(queue,
                               buffer,
                               0u,
                               &value,
                               sizeof(value)) != GPU_OK
        || GPUQueueReadBuffer(queue,
                              buffer,
                              0u,
                              &copied,
                              sizeof(copied)) != GPU_OK
        || copied != value
        || native->readbackStaging != readback
        || (readbackNative
            && (native->readbackStaging->_priv != readbackNative
                || readbackNative->buffer != readbackBuffer
                || readbackNative->memory != readbackMemory
                || readbackNative->mapped != readbackMapped))
        || native->readbackCapacity != readbackCapacity
        || native->transferOpen) {
      ok = 0;
      break;
    }
  }

  /* set up slots are reused as they are; unused ones may be set up since */
  for (uint32_t i = 0u; ok && i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
    GPUTransferSlotVk *slot;

    if (!slots[i].uploadStaging) {
      continue;
    }

    slot = &native->transferSlots[i];
    ok   = slot->command == slots[i].command
           && slot->fence == slots[i].fence
           && slot->uploadStaging == slots[i].uploadStaging
           && slot->uploadCapacity == slots[i].uploadCapacity;
  }

  ok = wait_queue(queue, fence) && ok;
  GPUDestroyBuffer(buffer);
  return ok;
}

/* a large write and read leave large staging behind, given back after the
 * small transfers that follow (cmdque.c: VK_TRANSFER_LARGE_IDLE batches);
 * a read from host-visible device memory the host caches leaves none */
static int
large_staging_goes_back(GPUDevice *device,
                        GPUQueue  *queue,
                        GPUFence  *fence) {
  GPUBufferCreateInfo info = {0};
  GPUQueueVk         *native;
  GPUBuffer          *buffer;
  uint8_t            *bytes;
  uint32_t            value, copied, i;
  int                 large, ok;

  native = queue ? queue->_priv : NULL;
  buffer = NULL;

  if (!native || !(bytes = malloc(VULKAN_LARGE_TRANSFER_BYTES))) {
    return 0;
  }

  memset(bytes, 7, VULKAN_LARGE_TRANSFER_BYTES);
  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.label            = "vulkan-large-staging";
  info.sizeBytes        = VULKAN_LARGE_TRANSFER_BYTES;
  info.usage            = GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;

  ok = GPUCreateBuffer(device, &info, &buffer) == GPU_OK && buffer
       && open_transfer_batch(queue, buffer)
       && GPUQueueWriteBuffer(queue, buffer, 0u, bytes, VULKAN_LARGE_TRANSFER_BYTES) == GPU_OK
       && GPUQueueReadBuffer(queue, buffer, 0u, bytes, VULKAN_LARGE_TRANSFER_BYTES) == GPU_OK
       && bytes[VULKAN_LARGE_TRANSFER_BYTES - 1u] == 7u;
  free(bytes);

  large = native->readbackCapacity > VULKAN_STAGING_KEEP;
  for (i = 0u; i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
    large |= native->transferSlots[i].uploadCapacity > VULKAN_STAGING_KEEP;
  }
  ok = ok && large;

  for (i = 0u; ok && i < 40u; i++) {
    value  = 0x5a000000u + i;
    copied = 0u;
    ok     = open_transfer_batch(queue, buffer)
             && GPUQueueWriteBuffer(queue, buffer, 0u, &value, sizeof(value)) == GPU_OK
             && GPUQueueReadBuffer(queue, buffer, 0u, &copied, sizeof(copied)) == GPU_OK
             && copied == value;
  }

  ok = ok && native->readbackCapacity <= VULKAN_STAGING_KEEP;
  for (i = 0u; ok && i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
    ok = native->transferSlots[i].uploadCapacity <= VULKAN_STAGING_KEEP;
  }

  ok = wait_queue(queue, fence) && ok;
  GPUDestroyBuffer(buffer);
  return ok;
}

static int
texture_uploads_reuse(GPUDevice *device,
                      GPUQueue  *queue,
                      GPUFence  *fence) {
  GPUTextureCreateInfo  textureInfo = {0};
  GPUTextureWriteRegion writeRegion = {0};
  GPUTransferSlotVk     slots[GPU_VK_TRANSFER_SLOT_COUNT];
  GPUQueueVk           *native;
  GPUTexture           *texture;
  int                   ok;

  native  = queue ? queue->_priv : NULL;
  texture = NULL;

  if (!native || !device) {
    return 0;
  }

  textureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize = sizeof(textureInfo);
  textureInfo.label            = "vulkan-sync-texture-transfer";
  textureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format           = GPU_FORMAT_RGBA8_UNORM;
  textureInfo.width            = 128u;
  textureInfo.height           = 128u;
  textureInfo.depthOrLayers    = 1u;
  textureInfo.mipLevelCount    = 1u;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_COPY_DST;

  if (GPUCreateTexture(device, &textureInfo, &texture) != GPU_OK
      || !texture) {
    return 0;
  }

  writeRegion.width        = 128u;
  writeRegion.height       = 128u;
  writeRegion.depth        = 1u;
  writeRegion.layerCount   = 1u;
  writeRegion.bytesPerRow  = 128u * 4u;
  writeRegion.rowsPerImage = 128u;
  memset(kTextureUpload, 0, sizeof(kTextureUpload));
  kTextureUpload[3] = 255u;
  ok                = 1;

  for (uint32_t i = 0u;
       ok && i < GPU_VK_TRANSFER_SLOT_COUNT *
                 VULKAN_TEXTURE_UPLOADS_PER_SLOT;
       i++) {
    kTextureUpload[0] = (uint8_t)i;
    ok                = GPUQueueWriteTexture(queue,
                                             texture,
                                             &writeRegion,
                                             kTextureUpload,
                                             sizeof(kTextureUpload)) == GPU_OK;
  }

  ok = ok && wait_queue(queue, fence);

  /* uploads take finished slots first: each slot set up for uploads is
   * whole, and one is at least */
  {
    int any = 0;
    for (uint32_t i = 0u; i < GPU_VK_TRANSFER_SLOT_COUNT; i++)
      any |= native->transferSlots[i].uploadStaging != NULL;
    ok = ok && any;
  }

  for (uint32_t i = 0u; ok && i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
    GPUBufferVk *upload;

    slots[i] = native->transferSlots[i];
    upload   = slots[i].uploadStaging ? slots[i].uploadStaging->_priv : NULL;
    ok       = !slots[i].uploadStaging
               || (slots[i].command && slots[i].fence && upload && upload->buffer
                   && upload->memory && upload->mapped
                   && slots[i].uploadCapacity >= sizeof(kTextureUpload));
  }

  for (uint32_t i = 0u; ok && i < 16u; i++) {
    kTextureUpload[0] = (uint8_t)i;
    kTextureUpload[1] = (uint8_t)(i + 1u);
    kTextureUpload[2] = (uint8_t)(i + 2u);

    if (GPUQueueWriteTexture(queue,
                             texture,
                             &writeRegion,
                             kTextureUpload,
                             sizeof(kTextureUpload)) != GPU_OK
        || !native->transferOpen) {
      ok = 0;
      break;
    }
  }

  /* set up slots are reused as they are; unused ones may be set up since */
  for (uint32_t i = 0u; ok && i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
    GPUTransferSlotVk *slot;

    if (!slots[i].uploadStaging) {
      continue;
    }

    slot = &native->transferSlots[i];
    ok   = slot->command == slots[i].command
           && slot->fence == slots[i].fence
           && slot->uploadStaging == slots[i].uploadStaging
           && slot->uploadCapacity == slots[i].uploadCapacity;
  }

  ok = wait_queue(queue, fence) && ok;
  GPUDestroyTexture(texture);
  return ok;
}

static int
submit_empty_batch(GPUQueue        *queue,
                   GPUFence        *fence,
                   CompletionProbe *probe) {
  GPUCommandBuffer  *buffers[VULKAN_COMMAND_BATCH_SIZE];
  GPUQueueSubmitInfo submitInfo = {0};
  uint32_t           i;

  memset(buffers, 0, sizeof(buffers));

  for (i = 0; i < VULKAN_COMMAND_BATCH_SIZE; i++) {
    if (GPUAcquireCommandBuffer(queue,
                                "vulkan-empty",
                                &buffers[i]) != GPU_OK
        || !buffers[i]) {
      return 0;
    }
  }

  if (probe) {
    GPUSetCommandBufferCompletionHandler(buffers[VULKAN_COMMAND_BATCH_SIZE - 1u],
                                         probe,
                                         on_complete);
  }

  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.commandBufferCount = VULKAN_COMMAND_BATCH_SIZE;
  submitInfo.ppCommandBuffers   = buffers;
  submitInfo.fence              = fence;
  return GPUQueueSubmit(queue, &submitInfo) == GPU_OK
         && GPUWaitFence(fence, UINT64_MAX) == GPU_OK;
}

static int
submit_empty_compute(GPUQueue *queue, GPUFence *fence) {
  GPUQueueSubmitInfo     submitInfo = {0};
  GPUCommandBuffer      *cmdb;
  GPUComputePassEncoder *pass;

  cmdb = NULL;

  if (GPUAcquireCommandBuffer(queue, "vulkan-empty-compute", &cmdb) != GPU_OK
      || !cmdb || !(pass = GPUBeginComputePass(cmdb, "vulkan-empty-compute"))) {
    return 0;
  }

  GPUEndComputePass(pass);

  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.commandBufferCount = 1u;
  submitInfo.ppCommandBuffers   = &cmdb;
  submitInfo.fence              = fence;
  return GPUQueueSubmit(queue, &submitInfo) == GPU_OK
         && GPUWaitFence(fence, UINT64_MAX) == GPU_OK;
}

static int
timestamp_roundtrip(GPUDevice *device,
                    GPUQueue  *queue,
                    GPUFence  *fence) {
  GPUQuerySetCreateInfo    queryInfo       = {0};
  GPUBufferCreateInfo      bufferInfo      = {0};
  GPUQueueSubmitInfo       submitInfo      = {0};
  GPUComputePassCreateInfo passInfo        = {0};
  GPUPassTimestampWrites   timestampWrites = {0};
  uint64_t                 timestamps[2]   = {UINT64_MAX, UINT64_MAX};
  GPUCommandBuffer        *cmdb;
  GPUComputePassEncoder   *pass;
  GPUQuerySet             *set;
  GPUBuffer               *buffer;
  double                   timestampPeriod;
  bool                     layered;
  int                      ok;

  set    = NULL;
  buffer = NULL;
  cmdb   = NULL;
  pass   = NULL;
  ok     = 0;

  /* Vulkan over Metal (MoltenVK) copies query results without waiting for
   * the submit's samples: a stamp reads 0 or the previous submit's
   * (tests/api/query.c). There only the copy is checked, both words written */
#if defined(__APPLE__)
  layered = true;
#else
  layered = false;
#endif

  timestampPeriod = 0.0;

  if (GPUGetTimestampPeriod(queue, &timestampPeriod) != GPU_OK
      || !(timestampPeriod > 0.0)) {
    goto cleanup;
  }

  queryInfo.chain.sType      = GPU_STRUCTURE_TYPE_QUERY_SET_CREATE_INFO;
  queryInfo.chain.structSize = sizeof(queryInfo);
  queryInfo.label            = "vulkan-timestamps";
  queryInfo.type             = GPU_QUERY_TIMESTAMP;
  queryInfo.count            = 2u;

  if (GPUCreateQuerySet(device, &queryInfo, &set) != GPU_OK || !set) {
    goto cleanup;
  }

  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.label            = "vulkan-timestamp-results";
  bufferInfo.sizeBytes        = sizeof(timestamps);
  bufferInfo.usage            = GPU_BUFFER_USAGE_COPY_DST |
                                GPU_BUFFER_USAGE_COPY_SRC;

  if (GPUCreateBuffer(device, &bufferInfo, &buffer) != GPU_OK || !buffer) {
    goto cleanup;
  }

  if (GPUQueueWriteBuffer(queue,
                          buffer,
                          0u,
                          timestamps,
                          sizeof(timestamps)) != GPU_OK) {
    goto cleanup;
  }

  if (GPUAcquireCommandBuffer(queue,
                              "vulkan-timestamp",
                              &cmdb) != GPU_OK || !cmdb) {
    goto cleanup;
  }

  timestampWrites.querySet   = set;
  timestampWrites.beginIndex = 0u;
  timestampWrites.endIndex   = 0u;
  passInfo.chain.sType       = GPU_STRUCTURE_TYPE_COMPUTE_PASS_CREATE_INFO;
  passInfo.chain.structSize  = sizeof(passInfo);
  passInfo.label             = "vulkan-timestamp-pass";
  passInfo.timestampWrites   = &timestampWrites;
  pass                       = GPUBeginComputePassWithInfo(cmdb, &passInfo);

  if (pass) {
    GPUEndComputePass(pass);
    pass = NULL;
    goto cleanup;
  }

  timestampWrites.endIndex = 1u;
  pass                     = GPUBeginComputePassWithInfo(cmdb, &passInfo);

  if (!pass) {
    goto cleanup;
  }

  GPUEndComputePass(pass);
  pass = NULL;
  GPUResolveQuerySet(cmdb, set, 0u, 2u, buffer, 0u);

  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.commandBufferCount = 1u;
  submitInfo.ppCommandBuffers   = &cmdb;
  submitInfo.fence              = fence;

  if (GPUQueueSubmit(queue, &submitInfo) != GPU_OK) {
    cmdb = NULL;
    goto cleanup;
  }

  cmdb = NULL;

  if (GPUWaitFence(fence, UINT64_MAX) != GPU_OK
      || GPUQueueReadBuffer(queue,
                            buffer,
                            0u,
                            timestamps,
                            sizeof(timestamps)) != GPU_OK
      || timestamps[0] == UINT64_MAX || timestamps[1] == UINT64_MAX
      || (!layered && timestamps[1] < timestamps[0])) {
    goto cleanup;
  }

  ok = 1;

cleanup:
  if (pass) {
    GPUEndComputePass(pass);
  }

  if (cmdb) {
    (void)GPUDiscardCommandBuffer(cmdb);
  }

  GPUDestroyBuffer(buffer);
  GPUDestroyQuerySet(set);
  return ok;
}

static int
pipeline_statistics_roundtrip(GPUDevice *device,
                              GPUQueue  *queue,
                              GPUFence  *fence) {
  GPUQuerySetCreateInfo       queryInfo  = {0};
  GPUBufferCreateInfo         bufferInfo = {0};
  GPUQueueSubmitInfo          submitInfo = {0};
  GPUCommandBuffer           *cmdb;
  GPUComputePassEncoder      *pass;
  GPUQuerySet                *set;
  GPUBuffer                  *buffer;
  GPUCommandBuffer           *buffers[1];
  GPUPipelineStatisticsResult result;
  int                         ok;

  set    = NULL;
  buffer = NULL;
  cmdb   = NULL;
  ok     = 0;
  memset(&result, 0, sizeof(result));

  queryInfo.chain.sType       = GPU_STRUCTURE_TYPE_QUERY_SET_CREATE_INFO;
  queryInfo.chain.structSize  = sizeof(queryInfo);
  queryInfo.label             = "vulkan-pipeline-statistics";
  queryInfo.type              = GPU_QUERY_PIPELINE_STATISTICS;
  queryInfo.count             = 1u;
  queryInfo.pipelineStatsMask = GPU_PIPESTAT_ALL;

  if (GPUCreateQuerySet(device, &queryInfo, &set) != GPU_OK || !set) {
    goto cleanup;
  }

  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.label            = "vulkan-pipeline-statistics-results";
  bufferInfo.sizeBytes        = sizeof(result);
  bufferInfo.usage            = GPU_BUFFER_USAGE_COPY_DST |
                                GPU_BUFFER_USAGE_COPY_SRC;

  if (GPUCreateBuffer(device, &bufferInfo, &buffer) != GPU_OK || !buffer
      || GPUAcquireCommandBuffer(queue,
                                 "vulkan-pipeline-statistics",
                                 &cmdb) != GPU_OK || !cmdb) {
    goto cleanup;
  }

  buffers[0]                    = cmdb;
  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.commandBufferCount = 1u;
  submitInfo.ppCommandBuffers   = buffers;
  submitInfo.fence              = fence;

  GPUBeginPipelineStatisticsQuery(cmdb, set, 0u);

  if (GPUQueueSubmit(queue, &submitInfo) != GPU_ERROR_INVALID_ARGUMENT
      || !(pass = GPUBeginComputePass(cmdb, "vulkan-pipeline-statistics"))) {
    goto cleanup;
  }

  GPUEndComputePass(pass);
  GPUEndPipelineStatisticsQuery(cmdb, set);
  GPUResolveQuerySet(cmdb, set, 0u, 1u, buffer, 0u);

  if (GPUQueueSubmit(queue, &submitInfo) != GPU_OK) {
    cmdb = NULL;
    goto cleanup;
  }

  cmdb = NULL;

  if (GPUWaitFence(fence, UINT64_MAX) != GPU_OK
      || GPUQueueReadBuffer(queue,
                            buffer,
                            0u,
                            &result,
                            sizeof(result)) != GPU_OK) {
    goto cleanup;
  }

  ok = 1;

cleanup:
  GPUDestroyBuffer(buffer);
  GPUDestroyQuerySet(set);
  return ok;
}

static int
occlusion_roundtrip(GPUDevice *device,
                    GPUQueue  *queue,
                    GPUFence  *fence) {
  GPUTextureCreateInfo                textureInfo        = {0};
  GPUTextureCreateInfo                resolveTextureInfo = {0};
  GPUTextureCreateInfo                depthTextureInfo   = {0};
  GPUTextureViewCreateInfo            viewInfo           = {0};
  GPUTextureViewCreateInfo            depthViewInfo      = {0};
  GPUQuerySetCreateInfo               queryInfo          = {0};
  GPUBufferCreateInfo                 bufferInfo         = {0};
  GPURenderPassColorAttachment        colors[2]          = {{0}};
  GPURenderPassDepthStencilAttachment depthStencil       = {0};
  GPURenderPassCreateInfo             passInfo           = {0};
  GPUQueueSubmitInfo                  submitInfo         = {0};
  GPUTexture                         *texture;
  GPUTexture                         *texture2;
  GPUTexture                         *resolveTexture;
  GPUTexture                         *resolveTexture2;
  GPUTexture                         *depthTexture;
  GPUTextureView                     *view;
  GPUTextureView                     *view2;
  GPUTextureView                     *resolveView;
  GPUTextureView                     *resolveView2;
  GPUTextureView                     *depthView;
  GPUQuerySet                        *querySet;
  GPUBuffer                          *resultBuffer;
  GPUCommandBuffer                   *cmdb;
  GPURenderPassEncoder               *pass;
  uint64_t                            resultValue;
  int                                 ok;
  uint32_t                            i;

  texture         = NULL;
  texture2        = NULL;
  resolveTexture  = NULL;
  resolveTexture2 = NULL;
  depthTexture    = NULL;
  view            = NULL;
  view2           = NULL;
  resolveView     = NULL;
  resolveView2    = NULL;
  depthView       = NULL;
  querySet        = NULL;
  resultBuffer    = NULL;
  cmdb            = NULL;
  pass            = NULL;
  resultValue     = UINT64_MAX;
  ok              = 0;

  textureInfo.chain.sType           = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize      = sizeof(textureInfo);
  textureInfo.label                 = "vulkan-occlusion-target";
  textureInfo.dimension             = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format                = GPU_FORMAT_BGRA8_UNORM;
  textureInfo.width                 = 4u;
  textureInfo.height                = 4u;
  textureInfo.depthOrLayers         = 1u;
  textureInfo.mipLevelCount         = 1u;
  textureInfo.sampleCount           = 4u;
  textureInfo.usage                 = GPU_TEXTURE_USAGE_COLOR_TARGET;
  viewInfo.chain.sType              = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize         = sizeof(viewInfo);
  viewInfo.label                    = "vulkan-occlusion-target-view";
  viewInfo.viewType                 = GPU_TEXTURE_VIEW_2D;
  viewInfo.format                   = GPU_FORMAT_BGRA8_UNORM;
  viewInfo.mipLevelCount            = 1u;
  viewInfo.arrayLayerCount          = 1u;
  resolveTextureInfo                = textureInfo;
  resolveTextureInfo.label          = "vulkan-resolve-target";
  resolveTextureInfo.sampleCount    = 1u;
  depthTextureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  depthTextureInfo.chain.structSize = sizeof(depthTextureInfo);
  depthTextureInfo.label            = "vulkan-depth-stencil-target";
  depthTextureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  depthTextureInfo.format           = GPU_FORMAT_DEPTH32_FLOAT_STENCIL8;
  depthTextureInfo.width            = 4u;
  depthTextureInfo.height           = 4u;
  depthTextureInfo.depthOrLayers    = 1u;
  depthTextureInfo.mipLevelCount    = 1u;
  depthTextureInfo.sampleCount      = 4u;
  depthTextureInfo.usage            = GPU_TEXTURE_USAGE_DEPTH_STENCIL;
  depthViewInfo.chain.sType         = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  depthViewInfo.chain.structSize    = sizeof(depthViewInfo);
  depthViewInfo.label               = "vulkan-depth-stencil-view";
  depthViewInfo.viewType            = GPU_TEXTURE_VIEW_2D;
  depthViewInfo.format              = GPU_FORMAT_DEPTH32_FLOAT_STENCIL8;
  depthViewInfo.mipLevelCount       = 1u;
  depthViewInfo.arrayLayerCount     = 1u;
  queryInfo.chain.sType             = GPU_STRUCTURE_TYPE_QUERY_SET_CREATE_INFO;
  queryInfo.chain.structSize        = sizeof(queryInfo);
  queryInfo.label                   = "vulkan-occlusion";
  queryInfo.type                    = GPU_QUERY_OCCLUSION;
  queryInfo.count                   = 1u;
  bufferInfo.chain.sType            = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize       = sizeof(bufferInfo);
  bufferInfo.label                  = "vulkan-occlusion-result";
  bufferInfo.sizeBytes              = sizeof(resultValue);
  bufferInfo.usage                  = GPU_BUFFER_USAGE_COPY_DST |
                                      GPU_BUFFER_USAGE_COPY_SRC;

  if (GPUCreateTexture(device, &textureInfo, &texture) != GPU_OK || !texture
      || GPUCreateTextureView(texture, &viewInfo, &view) != GPU_OK || !view
      || GPUCreateTexture(device, &textureInfo, &texture2) != GPU_OK || !texture2
      || GPUCreateTextureView(texture2, &viewInfo, &view2) != GPU_OK || !view2
      || GPUCreateTexture(device, &resolveTextureInfo, &resolveTexture) != GPU_OK
      || !resolveTexture
      || GPUCreateTextureView(resolveTexture, &viewInfo, &resolveView) != GPU_OK
      || !resolveView
      || GPUCreateTexture(device,
                          &resolveTextureInfo,
                          &resolveTexture2) != GPU_OK
      || !resolveTexture2
      || GPUCreateTextureView(resolveTexture2,
                              &viewInfo,
                              &resolveView2) != GPU_OK
      || !resolveView2
      || GPUCreateTexture(device, &depthTextureInfo, &depthTexture) != GPU_OK
      || !depthTexture
      || GPUCreateTextureView(depthTexture, &depthViewInfo, &depthView) != GPU_OK
      || !depthView
      || GPUCreateQuerySet(device, &queryInfo, &querySet) != GPU_OK || !querySet
      || GPUCreateBuffer(device, &bufferInfo, &resultBuffer) != GPU_OK
      || !resultBuffer
      || GPUAcquireCommandBuffer(queue, "vulkan-occlusion", &cmdb) != GPU_OK
      || !cmdb) {
    goto cleanup;
  }

  colors[0].view        = view;
  colors[0].resolveView = resolveView;
  colors[0].loadOp      = GPU_LOAD_OP_CLEAR;
  colors[0].storeOp     = GPU_STORE_OP_STORE;
  colors[1] = colors[0];
  colors[1].view        = view2;
  colors[1].resolveView = resolveView2;
  depthStencil.view           = depthView;
  depthStencil.depthLoadOp    = GPU_LOAD_OP_CLEAR;
  depthStencil.depthStoreOp   = GPU_STORE_OP_STORE;
  depthStencil.stencilLoadOp  = GPU_LOAD_OP_CLEAR;
  depthStencil.stencilStoreOp = GPU_STORE_OP_STORE;
  depthStencil.clearDepth     = 1.0f;
  depthStencil.clearStencil   = 7u;
  passInfo.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  passInfo.chain.structSize        = sizeof(passInfo);
  passInfo.label                   = "vulkan-occlusion";
  passInfo.occlusionQuerySet       = querySet;
  passInfo.colorAttachmentCount    = 2u;
  passInfo.pColorAttachments       = colors;
  passInfo.pDepthStencilAttachment = &depthStencil;
  pass = GPUBeginRenderPass(cmdb, &passInfo);

  if (!pass) {
    goto cleanup;
  }

  GPUBeginOcclusionQuery(pass, querySet, 0u);

  if (!pass->_occlusionQueryActive) {
    goto cleanup;
  }

  GPUEndOcclusionQuery(pass);
  GPUEndRenderPass(pass);
  pass = NULL;
  GPUResolveQuerySet(cmdb, querySet, 0u, 1u, resultBuffer, 0u);

  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.commandBufferCount = 1u;
  submitInfo.ppCommandBuffers   = &cmdb;
  submitInfo.fence              = fence;

  if (GPUQueueSubmit(queue, &submitInfo) != GPU_OK
      || GPUWaitFence(fence, UINT64_MAX) != GPU_OK
      || GPUQueueReadBuffer(queue,
                            resultBuffer,
                            0u,
                            &resultValue,
                            sizeof(resultValue)) != GPU_OK
      || resultValue != 0u) {
    cmdb = NULL;
    goto cleanup;
  }

  cmdb = NULL;

  passInfo.occlusionQuerySet = NULL;
  GPUResetStats(device);

  for (i = 0u; i < VULKAN_WARM_ITERATIONS; i++) {
    colors[0].loadOp              = (GPULoadOp)(i % 3u);
    colors[0].storeOp             = (GPUStoreOp)((i / 3u) % 2u);
    colors[1].loadOp              = (GPULoadOp)((i / 2u) % 3u);
    colors[1].storeOp             = (GPUStoreOp)((i / 5u) % 2u);
    depthStencil.depthLoadOp      = (GPULoadOp)((i / 2u) % 3u);
    depthStencil.depthStoreOp     = (GPUStoreOp)((i / 5u) % 2u);
    depthStencil.stencilLoadOp    = (GPULoadOp)((i / 3u) % 3u);
    depthStencil.stencilStoreOp   = (GPUStoreOp)((i / 7u) % 2u);
    passInfo.colorAttachmentCount = i % 3u;

    if (GPUAcquireCommandBuffer(queue,
                                "vulkan-offscreen-warm",
                                &cmdb) != GPU_OK
        || !cmdb || !(pass = GPUBeginRenderPass(cmdb, &passInfo))) {
      goto cleanup;
    }

    GPUEndRenderPass(pass);
    pass = NULL;

    submitInfo.ppCommandBuffers = &cmdb;

    if (GPUQueueSubmit(queue, &submitInfo) != GPU_OK
        || GPUWaitFence(fence, UINT64_MAX) != GPU_OK) {
      cmdb = NULL;
      goto cleanup;
    }

    cmdb = NULL;
  }

  passInfo.colorAttachmentCount = 2u;

  if (device->currentFrameStats.hotPathAllocCount != 0u
      || device->currentFrameStats.hotPathFreeCount != 0u) {
    goto cleanup;
  }

  ok = 1;

cleanup:
  if (pass) {
    GPUEndOcclusionQuery(pass);
    GPUEndRenderPass(pass);
  }

  GPUDestroyBuffer(resultBuffer);
  GPUDestroyQuerySet(querySet);
  GPUDestroyTextureView(depthView);
  GPUDestroyTexture(depthTexture);
  GPUDestroyTextureView(view);
  GPUDestroyTexture(texture);
  GPUDestroyTextureView(view2);
  GPUDestroyTexture(texture2);
  GPUDestroyTextureView(resolveView);
  GPUDestroyTexture(resolveTexture);
  GPUDestroyTextureView(resolveView2);
  GPUDestroyTexture(resolveTexture2);
  return ok;
}

/* the pool's blocks: large ones (one resource over the small ones' limit each) or the rest; empty: those nothing
 * lives in */
static uint32_t
pool_blocks(const GPUSubAllocator *pool, bool large, uint32_t *empty) {
  uint32_t i, n;

  for (i = n = 0u; i < pool->blockCount; i++) {
    if (pool->blocks[i]->large != large)
      continue;
    n++;
    if (empty && !pool->blocks[i]->used)
      (*empty)++;
  }
  return n;
}

/* a full trim with a large pooled buffer alive: its block stays while it lives and goes with it (once the GPU is
 * done), not kept empty for a next one that may never come; one made after the trim is kept as before. staging the
 * queues give back at a full trim leaves no block empty: they are trimmed before the pool */
static int
large_blocks_trimmed(GPUDevice *device,
                     GPUQueue  *queue,
                     GPUFence  *fence) {
  GPUBufferCreateInfo info = {0};
  GPUSubAllocator    *pool;
  GPUBuffer          *buffer;
  uint8_t            *bytes;
  uint32_t            large, empty, copied, i;
  int                 ok;

  pool   = ((GPUDeviceVk *)device->_priv)->resourcePool;
  buffer = NULL;
  if (!pool)
    return 1;

  if (!(bytes = malloc(2u << 20)))
    return 0;

  memset(bytes, 3, 2u << 20);
  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.label            = "vulkan-large-trimmed";
  info.sizeBytes        = 16u << 20;
  info.usage            = GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;

  ok = wait_queue(queue, fence);
  GPUTrimDevice(device, GPU_TRIM_ALL);
  large  = pool_blocks(pool, true, NULL);
  copied = 0u;

  /* through staging, which the queue keeps till the trim */
  ok = ok && GPUCreateBuffer(device, &info, &buffer) == GPU_OK && buffer
       && pool_blocks(pool, true, NULL) == large + 1u
       && open_transfer_batch(queue, buffer)
       && GPUQueueWriteBuffer(queue, buffer, 0u, bytes, 2u << 20) == GPU_OK
       && GPUQueueReadBuffer(queue, buffer, (1u << 20) - 2u, &copied, sizeof(copied)) == GPU_OK
       && copied == 0x03030303u && wait_queue(queue, fence);
  free(bytes);

  empty = 0u;
  GPUTrimDevice(device, GPU_TRIM_ALL);
  ok = ok && pool_blocks(pool, true, &empty) == large + 1u;
  pool_blocks(pool, false, &empty);
  if (ok && empty) {
    fprintf(stderr, "vulkan: %u pool blocks left empty by a full trim\n", empty);
    ok = 0;
  }

  GPUDestroyBuffer(buffer);
  buffer = NULL;
  for (i = 0u; ok && i < 4u && pool_blocks(pool, true, NULL) > large; i++)
    ok = wait_queue(queue, fence);
  if (ok && pool_blocks(pool, true, NULL) != large) {
    fprintf(stderr, "vulkan: a large block alive at a full trim kept after its buffer went\n");
    ok = 0;
  }

  /* made after the trim: kept when it goes */
  ok = ok && GPUCreateBuffer(device, &info, &buffer) == GPU_OK && buffer;
  GPUDestroyBuffer(buffer);
  ok = ok && wait_queue(queue, fence) && wait_queue(queue, fence) && pool_blocks(pool, true, NULL) == large + 1u;
  GPUTrimDevice(device, GPU_TRIM_ALL);
  return ok && pool_blocks(pool, true, NULL) == large;
}

/* objects destroyed while the queue still uses them: a buffer and a texture
 * written by the queue whose transfer batch keeps recording, and a buffer a
 * command buffer in flight reads. Each goes once the work given before its
 * destroy finished, and validation sees no use of a destroyed object. */
static int
destroy_while_in_use(GPUDevice *device,
                     GPUQueue  *queue,
                     GPUFence  *fence) {
  GPUBufferCreateInfo      bufferInfo  = {0};
  GPUTextureCreateInfo     textureInfo = {0};
  GPUTextureViewCreateInfo viewInfo    = {0};
  GPUTextureWriteRegion    writeRegion = {0};
  GPUBufferCopyRegion      copy        = {0};
  GPUQueueSubmitInfo       submitInfo  = {0};
  GPUDeviceVk             *deviceVk;
  GPUQueueVk              *native;
  GPUBuffer               *written;
  GPUBuffer               *source;
  GPUBuffer               *kept;
  GPUTexture              *texture;
  GPUTextureView          *view;
  GPUCommandBuffer        *cmdb;
  GPUTransferPassEncoder  *pass;
  uint32_t                 values[64];
  uint32_t                 zeros[64];
  uint32_t                 readback[64];
  uint32_t                 validationBefore;
  uint32_t                 i;
  int                      ok;

  native   = queue ? queue->_priv : NULL;
  deviceVk = device ? device->_priv : NULL;
  written  = NULL;
  source   = NULL;
  kept     = NULL;
  texture  = NULL;
  view     = NULL;
  cmdb     = NULL;
  pass     = NULL;

  if (!native || !deviceVk || !device->inst) {
    return 0;
  }

  validationBefore              = device->inst->validationError;
  device->inst->validationError = 0u;

  for (i = 0u; i < 64u; i++) {
    values[i] = UINT32_C(0xA5000000) + i;
  }

  memset(zeros, 0, sizeof(zeros));
  memset(readback, 0, sizeof(readback));

  bufferInfo.chain.sType       = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize  = sizeof(bufferInfo);
  bufferInfo.label             = "vulkan-destroyed-in-use";
  bufferInfo.sizeBytes         = sizeof(values);
  bufferInfo.usage             = GPU_BUFFER_USAGE_COPY_SRC |
                                 GPU_BUFFER_USAGE_COPY_DST;
  textureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize = sizeof(textureInfo);
  textureInfo.label            = "vulkan-destroyed-in-use";
  textureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format           = GPU_FORMAT_RGBA8_UNORM;
  textureInfo.width            = 64u;
  textureInfo.height           = 64u;
  textureInfo.depthOrLayers    = 1u;
  textureInfo.mipLevelCount    = 1u;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_COPY_DST |
                                 GPU_TEXTURE_USAGE_SAMPLED;
  viewInfo.chain.sType         = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize    = sizeof(viewInfo);
  viewInfo.label               = "vulkan-destroyed-in-use";
  viewInfo.viewType            = GPU_TEXTURE_VIEW_2D;
  viewInfo.format              = GPU_FORMAT_RGBA8_UNORM;
  viewInfo.mipLevelCount       = 1u;
  viewInfo.arrayLayerCount     = 1u;
  writeRegion.width            = 64u;
  writeRegion.height           = 64u;
  writeRegion.depth            = 1u;
  writeRegion.layerCount       = 1u;
  writeRegion.bytesPerRow      = 64u * 4u;
  writeRegion.rowsPerImage     = 64u;

  ok = GPUCreateBuffer(device, &bufferInfo, &written) == GPU_OK && written
       && GPUCreateBuffer(device, &bufferInfo, &source) == GPU_OK && source
       && GPUCreateBuffer(device, &bufferInfo, &kept) == GPU_OK && kept
       && GPUCreateTexture(device, &textureInfo, &texture) == GPU_OK && texture
       && GPUCreateTextureView(texture, &viewInfo, &view) == GPU_OK && view
       && GPUQueueWaitIdle(queue) == GPU_OK;

  /* written, then destroyed while its batch records: the batch takes more */
  ok = ok && open_transfer_batch(queue, written)
       && GPUQueueWriteBuffer(queue, written, 0u, values, sizeof(values)) == GPU_OK
       && native->transferOpen;
  GPUDestroyBuffer(written);
  written = NULL;
  ok      = ok && deviceVk->retire.head != NULL
            && GPUQueueWriteTexture(queue,
                                    texture,
                                    &writeRegion,
                                    kTextureUpload,
                                    64u * 64u * 4u) == GPU_OK
            && native->transferOpen;
  GPUDestroyTextureView(view);
  GPUDestroyTexture(texture);
  view    = NULL;
  texture = NULL;
  ok      = ok
            && GPUQueueWriteBuffer(queue, source, 0u, values, sizeof(values)) == GPU_OK
            && GPUQueueWriteBuffer(queue, kept, 0u, values, sizeof(values)) == GPU_OK
            && GPUQueueReadBuffer(queue, kept, 0u, readback, sizeof(readback)) == GPU_OK
            && memcmp(readback, values, sizeof(values)) == 0
            && deviceVk->retire.head == NULL;

  /* read by a command buffer in flight, then destroyed */
  ok = ok && GPUQueueWriteBuffer(queue, kept, 0u, zeros, sizeof(zeros)) == GPU_OK
       && GPUAcquireCommandBuffer(queue, "vulkan-destroyed-in-use", &cmdb) == GPU_OK
       && cmdb && (pass = GPUBeginTransferPass(cmdb, "vulkan-destroyed-in-use"));

  if (ok) {
    copy.sizeBytes = sizeof(values);
    GPUCopyBufferToBuffer(pass, source, kept, &copy);
    GPUEndTransferPass(pass);
    submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
    submitInfo.chain.structSize   = sizeof(submitInfo);
    submitInfo.commandBufferCount = 1u;
    submitInfo.ppCommandBuffers   = &cmdb;
    submitInfo.fence              = fence;
    ok                            = GPUQueueSubmit(queue, &submitInfo) == GPU_OK;
    cmdb                          = NULL;
  }

  GPUDestroyBuffer(source);
  source = NULL;
  memset(readback, 0, sizeof(readback));
  ok = ok && GPUWaitFence(fence, UINT64_MAX) == GPU_OK
       && deviceVk->retire.head == NULL
       && GPUQueueReadBuffer(queue, kept, 0u, readback, sizeof(readback)) == GPU_OK
       && memcmp(readback, values, sizeof(values)) == 0;

  /* nothing in flight: a destroy frees at once */
  ok = ok && GPUQueueWaitIdle(queue) == GPU_OK;
  GPUDestroyBuffer(kept);
  kept = NULL;
  ok   = ok && deviceVk->retire.head == NULL
         && device->inst->validationError == 0u;

  if (cmdb) {
    GPUDiscardCommandBuffer(cmdb);
  }

  GPUDestroyBuffer(written);
  GPUDestroyBuffer(source);
  GPUDestroyBuffer(kept);
  GPUDestroyTextureView(view);
  GPUDestroyTexture(texture);
  (void)GPUQueueWaitIdle(queue);
  device->inst->validationError |= validationBefore;

  return ok;
}

static uint32_t
retired_count(const GPUDeviceVk *deviceVk) {
  const GPURetired *node;
  uint32_t          count;

  for (count = 0u, node = deviceVk->retire.head; node; node = node->next)
    count++;
  return count;
}

/* samplers, bind groups and their layouts destroyed while the queue still
 * uses them wait for that work, as buffers do: a group's descriptor set or
 * slot, a layout's pools and chunks are what the next ones are given. A
 * layout destroyed before its group waits for the group, which frees it. */
static int
destroy_bindings_while_in_use(GPUDevice *device, GPUQueue *queue) {
  GPUBindGroupLayoutEntry      layoutEntries[2] = {0};
  GPUBindGroupLayoutCreateInfo layoutInfo       = {0};
  GPUBindGroupEntry            groupEntries[2]  = {0};
  GPUBindGroupCreateInfo       groupInfo        = {0};
  GPUBufferCreateInfo          bufferInfo       = {0};
  GPUSamplerCreateInfo         samplerInfo      = {0};
  GPUQuerySetCreateInfo        queryInfo        = {0};
  GPUDeviceVk                 *deviceVk;
  GPUQuerySet                 *queries;
  GPUQueueVk                  *native;
  GPUBindGroupLayout          *layout;
  GPUBindGroup                *group;
  GPUSampler                  *sampler;
  GPUBuffer                   *uniform;
  GPUBuffer                   *kept;
  uint32_t                     values[64];
  uint32_t                     readback[64];
  uint32_t                     validationBefore;
  uint32_t                     i;
  int                          ok;

  native   = queue ? queue->_priv : NULL;
  deviceVk = device ? device->_priv : NULL;
  layout   = NULL;
  group    = NULL;
  sampler  = NULL;
  queries  = NULL;
  uniform  = NULL;
  kept     = NULL;

  if (!native || !deviceVk || !device->inst) {
    return 0;
  }

  validationBefore              = device->inst->validationError;
  device->inst->validationError = 0u;

  for (i = 0u; i < 64u; i++) {
    values[i] = UINT32_C(0x5A000000) + i;
  }

  memset(readback, 0, sizeof(readback));
  bufferInfo.chain.sType          = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize     = sizeof(bufferInfo);
  bufferInfo.label                = "vulkan-bindings-destroyed-in-use";
  bufferInfo.sizeBytes            = sizeof(values);
  bufferInfo.usage                = GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST;
  samplerInfo.chain.sType         = GPU_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  samplerInfo.chain.structSize    = sizeof(samplerInfo);
  samplerInfo.label               = "vulkan-bindings-destroyed-in-use";
  samplerInfo.desc.minFilter      = GPU_FILTER_LINEAR;
  samplerInfo.desc.magFilter      = GPU_FILTER_LINEAR;
  samplerInfo.desc.mipFilter      = GPU_MIP_FILTER_LINEAR;
  samplerInfo.desc.addressU       = GPU_ADDRESS_MODE_REPEAT;
  samplerInfo.desc.addressV       = GPU_ADDRESS_MODE_REPEAT;
  samplerInfo.desc.addressW       = GPU_ADDRESS_MODE_REPEAT;
  layoutEntries[0].binding        = 0u;
  layoutEntries[0].bindingType    = GPU_BINDING_UNIFORM_BUFFER;
  layoutEntries[0].visibility     = GPU_SHADER_STAGE_COMPUTE_BIT;
  layoutEntries[0].arrayCount     = 1u;
  layoutEntries[1].binding        = 1u;
  layoutEntries[1].bindingType    = GPU_BINDING_SAMPLER;
  layoutEntries[1].visibility     = GPU_SHADER_STAGE_COMPUTE_BIT;
  layoutEntries[1].arrayCount     = 1u;
  layoutInfo.chain.sType          = GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO;
  layoutInfo.chain.structSize     = sizeof(layoutInfo);
  layoutInfo.label                = "vulkan-bindings-destroyed-in-use";
  layoutInfo.entryCount           = 2u;
  layoutInfo.pEntries             = layoutEntries;
  groupEntries[0].binding         = 0u;
  groupEntries[0].bindingType     = GPU_BINDING_UNIFORM_BUFFER;
  groupEntries[0].buffer.size     = sizeof(values);
  groupEntries[1].binding         = 1u;
  groupEntries[1].bindingType     = GPU_BINDING_SAMPLER;
  groupInfo.chain.sType           = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize      = sizeof(groupInfo);
  groupInfo.label                 = "vulkan-bindings-destroyed-in-use";
  groupInfo.entryCount            = 2u;
  groupInfo.pEntries              = groupEntries;
  queryInfo.chain.sType           = GPU_STRUCTURE_TYPE_QUERY_SET_CREATE_INFO;
  queryInfo.chain.structSize      = sizeof(queryInfo);
  queryInfo.label                 = "vulkan-bindings-destroyed-in-use";
  queryInfo.type                  = GPU_QUERY_OCCLUSION;
  queryInfo.count                 = 4u;

  ok = GPUCreateBuffer(device, &bufferInfo, &uniform) == GPU_OK && uniform;
  /* written by the queue's transfer batch, as destroy_while_in_use's are */
  bufferInfo.usage = GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
  ok = ok && GPUCreateBuffer(device, &bufferInfo, &kept) == GPU_OK && kept
       && GPUCreateSampler(device, &samplerInfo, false, &sampler) == GPU_OK && sampler
       && GPUCreateBindGroupLayout(device, &layoutInfo, &layout) == GPU_OK && layout
       && GPUCreateQuerySet(device, &queryInfo, &queries) == GPU_OK && queries;

  if (ok) {
    groupEntries[0].buffer.buffer = uniform;
    groupEntries[1].sampler       = sampler;
    groupInfo.layout              = layout;
    ok = GPUCreateBindGroup(device, &groupInfo, &group) == GPU_OK && group
         && GPUQueueWaitIdle(queue) == GPU_OK;
  }

  /* destroyed while a transfer batch records: all four wait for it */
  ok = ok && open_transfer_batch(queue, kept)
       && GPUQueueWriteBuffer(queue, kept, 0u, values, sizeof(values)) == GPU_OK
       && native->transferOpen;
  GPUDestroyBindGroup(group);
  GPUDestroyBindGroupLayout(layout);
  GPUDestroySampler(sampler);
  GPUDestroyQuerySet(queries);
  group   = NULL;
  layout  = NULL;
  sampler = NULL;
  queries = NULL;
  ok      = ok && retired_count(deviceVk) == 4u;
  if (!ok)
    fprintf(stderr, "bindings destroyed in use: %u waiting, 4 expected\n", retired_count(deviceVk));
  ok = ok && GPUQueueReadBuffer(queue, kept, 0u, readback, sizeof(readback)) == GPU_OK
       && memcmp(readback, values, sizeof(values)) == 0
       && deviceVk->retire.head == NULL && deviceVk->orphanLayouts == NULL;

  /* a layout destroyed before its group: kept for the group, freed with it */
  ok = ok && GPUQueueWaitIdle(queue) == GPU_OK
       && GPUCreateSampler(device, &samplerInfo, false, &sampler) == GPU_OK && sampler
       && GPUCreateBindGroupLayout(device, &layoutInfo, &layout) == GPU_OK && layout;

  if (ok) {
    groupEntries[1].sampler = sampler;
    groupInfo.layout        = layout;
    ok = GPUCreateBindGroup(device, &groupInfo, &group) == GPU_OK && group;
  }

  GPUDestroyBindGroupLayout(layout);
  layout = NULL;
  ok     = ok && deviceVk->retire.head == NULL && deviceVk->orphanLayouts != NULL;
  GPUDestroyBindGroup(group);
  group = NULL;
  ok    = ok && deviceVk->orphanLayouts == NULL
          && device->inst->validationError == 0u;

  GPUDestroyBindGroup(group);
  GPUDestroyBindGroupLayout(layout);
  GPUDestroySampler(sampler);
  GPUDestroyQuerySet(queries);
  GPUDestroyBuffer(uniform);
  GPUDestroyBuffer(kept);
  (void)GPUQueueWaitIdle(queue);
  device->inst->validationError |= validationBefore;

  return ok;
}

int
main(void) {
  GPUInstanceCreateInfo  instanceInfo  = {0};
  GPUDeviceCreateInfo    deviceInfo    = {0};
  GPURuntimeConfig       runtimeConfig = {0};
  GPUAdapterCapabilities adapterCaps   = {0};
  GPUDeviceCapabilities  deviceCaps    = {0};
  CompletionProbe        probe         = {0};
  GPUFrameStats          stats;
  GPUFeature             requiredFeatures[6];
  GPUInstance           *instance;
  GPUAdapter            *adapter;
  GPUDevice             *device;
  GPUQueue              *graphics;
  GPUQueue              *compute;
  GPUFence              *fence;
  GPUResult              result;
  uint32_t               adapterCount;
  uint32_t               requiredFeatureCount;
  int                    ok;
  int                    checked;
  uint32_t               i;
  bool                   pipelineStatsSupported;
  bool                   bindlessSupported;

  instanceInfo.chain.sType      = GPU_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instanceInfo.chain.structSize = sizeof(instanceInfo);
  instanceInfo.preferredBackend = GPU_BACKEND_VULKAN;
  instanceInfo.enableValidation = true;
  instance                      = NULL;

  if (GPUCreateInstance(&instanceInfo, &instance) != GPU_OK || !instance) {
    fprintf(stderr, "vulkan instance failed\n");
    return 1;
  }

  adapter      = NULL;
  adapterCount = 1u;
  result       = GPUEnumerateAdapters(instance, &adapterCount, &adapter);

  if ((result != GPU_OK && result != GPU_ERROR_INSUFFICIENT_CAPACITY)
      || !adapter) {
    fprintf(stderr, "vulkan adapter failed\n");
    GPUDestroyInstance(instance);
    return 1;
  }

  pipelineStatsSupported = GPUIsFeatureSupported(adapter, GPU_FEATURE_PIPELINE_STATISTICS);
  bindlessSupported      = GPUIsFeatureSupported(adapter, GPU_FEATURE_BINDLESS);

  if (!GPUIsFeatureSupported(adapter, GPU_FEATURE_COMPUTE)
      || !GPUIsFeatureSupported(adapter, GPU_FEATURE_TIMESTAMPS)
      || !GPUIsFeatureSupported(adapter, GPU_FEATURE_INDIRECT_DRAW)
      || !GPUIsFeatureSupported(adapter, GPU_FEATURE_MULTI_DRAW)
      || GPUGetAdapterCapabilities(adapter, &adapterCaps) != GPU_OK
      || feature_set_contains(&adapterCaps.supported,
                              GPU_FEATURE_PIPELINE_STATISTICS) !=
        pipelineStatsSupported) {
    fprintf(stderr, "vulkan feature reporting failed\n");
    GPUDestroyInstance(instance);
    return 1;
  }

  requiredFeatures[0]  = GPU_FEATURE_COMPUTE;
  requiredFeatures[1]  = GPU_FEATURE_TIMESTAMPS;
  requiredFeatures[2]  = GPU_FEATURE_INDIRECT_DRAW;
  requiredFeatures[3]  = GPU_FEATURE_MULTI_DRAW;
  requiredFeatureCount = 4u;

  if (pipelineStatsSupported) {
    requiredFeatures[requiredFeatureCount++] = GPU_FEATURE_PIPELINE_STATISTICS;
  }

  if (bindlessSupported) {
    requiredFeatures[requiredFeatureCount++] = GPU_FEATURE_BINDLESS;
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.featureCount = requiredFeatureCount;
  deviceInfo.required.pFeatures    = requiredFeatures;

  if (GPUCreateDevice(adapter, &deviceInfo, &device) != GPU_OK || !device) {
    fprintf(stderr, "vulkan device failed\n");
    GPUDestroyInstance(instance);
    return 1;
  }

  if (!GPUIsFeatureEnabled(device, GPU_FEATURE_COMPUTE)
      || !GPUIsFeatureEnabled(device, GPU_FEATURE_TIMESTAMPS)
      || !GPUIsFeatureEnabled(device, GPU_FEATURE_INDIRECT_DRAW)
      || !GPUIsFeatureEnabled(device, GPU_FEATURE_MULTI_DRAW)
      || GPUIsFeatureEnabled(device, GPU_FEATURE_BINDLESS) !=
        bindlessSupported
      || GPUIsFeatureEnabled(device, GPU_FEATURE_PIPELINE_STATISTICS) !=
        pipelineStatsSupported
      || GPUGetDeviceCapabilities(device, &deviceCaps) != GPU_OK
      || feature_set_contains(&deviceCaps.enabled,
                              GPU_FEATURE_PIPELINE_STATISTICS) !=
        pipelineStatsSupported
      || feature_set_contains(&deviceCaps.enabled, GPU_FEATURE_BINDLESS) !=
        bindlessSupported) {
    fprintf(stderr, "vulkan enabled feature reporting failed\n");
    GPUDestroyDevice(device);
    GPUDestroyInstance(instance);
    return 1;
  }

  runtimeConfig.chain.sType       = GPU_STRUCTURE_TYPE_RUNTIME_CONFIG;
  runtimeConfig.chain.structSize  = sizeof(runtimeConfig);
  runtimeConfig.validationMode    = GPU_VALIDATION_FULL;
  runtimeConfig.enableVerboseLogs = true;
  runtimeConfig.enableStats       = true;
  GPUConfigureRuntime(device, &runtimeConfig);

  graphics = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);
  compute  = GPUGetQueue(device, GPU_QUEUE_COMPUTE, 0u);

  if (!graphics || !compute
      || !(GPUGetAvailableQueueBits(device) & GPU_QUEUE_GRAPHICS)
      || !(GPUGetAvailableQueueBits(device) & GPU_QUEUE_COMPUTE)) {
    fprintf(stderr, "vulkan queues failed\n");
    GPUDestroyDevice(device);
    GPUDestroyInstance(instance);
    return 1;
  }

  fence = NULL;

  if (GPUCreateFence(device, NULL, &fence) != GPU_OK || !fence) {
    fprintf(stderr, "vulkan fence failed\n");
    GPUDestroyDevice(device);
    GPUDestroyInstance(instance);
    return 1;
  }

  ok = 1;
  VULKAN_CHECK("descriptor buffer state shadow",
               descriptor_buffer_state_shadow(device));
  VULKAN_CHECK("descriptor binding path",
               descriptor_binding_path(device, compute, fence, false));
  VULKAN_CHECK("bindless descriptor binding path",
               !bindlessSupported
                 || descriptor_binding_path(device, compute, fence, true));
  VULKAN_CHECK("buffer transfer reuse",
               buffer_transfers_reuse(device, graphics, fence));
  VULKAN_CHECK("texture upload reuse",
               texture_uploads_reuse(device, graphics, fence));
  VULKAN_CHECK("large staging goes back",
               large_staging_goes_back(device, graphics, fence));
  VULKAN_CHECK("large blocks trimmed",
               large_blocks_trimmed(device, graphics, fence));
  VULKAN_CHECK("destroy while in use",
               destroy_while_in_use(device, graphics, fence));
  VULKAN_CHECK("bindings destroyed while in use",
               destroy_bindings_while_in_use(device, graphics));
  VULKAN_CHECK("timestamp roundtrip",
               timestamp_roundtrip(device, graphics, fence));
  VULKAN_CHECK("frame time roundtrip",
               frame_time_roundtrip(device, graphics, fence));
  VULKAN_CHECK("occlusion roundtrip",
               occlusion_roundtrip(device, graphics, fence));

  if (pipelineStatsSupported) {
    VULKAN_CHECK("pipeline statistics roundtrip",
                 pipeline_statistics_roundtrip(device, graphics, fence));
  }

  VULKAN_CHECK("graphics batch submit",
               submit_empty_batch(graphics, fence, &probe));
  VULKAN_CHECK("compute submit", submit_empty_compute(compute, fence));
  VULKAN_CHECK("completion callback",
               probe.count == 1u && probe.cmdb != NULL);
  GPUResetStats(device);
  checked = ok;

  for (i = 0; ok && i < VULKAN_WARM_ITERATIONS; i++) {
    ok = submit_empty_batch(graphics, fence, NULL)
         && submit_empty_compute(compute, fence);
  }

  device->lastFrameStats = device->currentFrameStats;
  memset(&stats, 0, sizeof(stats));
  ok = ok && GPUGetLastFrameStats(device, &stats) == GPU_OK
       && stats.hotPathAllocCount == 0u
       && stats.hotPathFreeCount == 0u;

  GPUDestroyTexture(kBatchTexture);
  GPUDestroyFence(fence);
  GPUDestroyDevice(device);
  GPUDestroyInstance(instance);

  /* a failed check skips the warm path: its line is for its own failure */
  if (!ok) {
    if (checked) {
      fprintf(stderr,
              "vulkan warm path failed: %llu allocs, %llu frees\n",
              (unsigned long long)stats.hotPathAllocCount,
              (unsigned long long)stats.hotPathFreeCount);
    }
    return 1;
  }

  puts("Vulkan queue validation passed");
  return 0;
}
