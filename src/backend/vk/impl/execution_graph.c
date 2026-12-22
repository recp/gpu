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

#include "../common.h"
#include "../impl.h"
#include "../../../api/buffer_internal.h"
#include "pipeline_cache.h"

#include <us/compiler.h>

#ifdef VK_AMDX_shader_enqueue

typedef struct ExecutionGraphEntryVk {
  const char               *entryPoint;
  GPUExecutionGraphEntryEXT entry;
  uint64_t                  nameHash;
  uint32_t                  nameLength;
} ExecutionGraphEntryVk;

typedef struct ExecutionGraphVk {
  GPUDeviceVk              *gpuDevice;
  GPURetired                retired;
  GPUShaderLayoutVk         shaderLayout;
  VkPipeline                pipeline;
  ExecutionGraphEntryVk    *entries;
  uint32_t                  entryCount;
} ExecutionGraphVk;

typedef struct ExecutionGraphInstanceVk {
  GPUCommandBufferVk      *recordingCommandBuffer;
  VkDispatchGraphInfoAMDX *hostInfos;
  VkDevice                 device;
  VkBuffer                 scratchBuffer;
  VkDeviceMemory           scratchMemory;
  VkDeviceAddress          scratchAddress;
  uint64_t                 scratchOffset;
  uint32_t                 inputCapacity;
  bool                     initialized;
} ExecutionGraphInstanceVk;

struct GPUExecutionGraphInputChunkVk {
  struct GPUExecutionGraphInputChunkVk *next;
  uint8_t                              *mapped;
  VkDevice                              device;
  VkBuffer                              buffer;
  VkDeviceMemory                        memory;
  VkDeviceAddress                       address;
  uint64_t                              capacity;
  uint64_t                              offset;
};

enum {
  GPU_VK_GRAPH_INPUT_CHUNK_CAPACITY = 4096u
};

#endif

#ifdef VK_AMDX_shader_enqueue

static uint64_t
vk_graphNameHash(const char *name, size_t length) {
  uint64_t hash;
  size_t   i;

  hash = UINT64_C(1469598103934665603);

  for (i = 0u; i < length; i++) {
    hash ^= (uint8_t)name[i];
    hash *= UINT64_C(1099511628211);
  }

  return hash;
}

static GPUResult
vk_graphResult(VkResult result) {
  return result == VK_ERROR_OUT_OF_HOST_MEMORY
         || result == VK_ERROR_OUT_OF_DEVICE_MEMORY
           ? GPU_ERROR_OUT_OF_MEMORY
           : GPU_ERROR_BACKEND_FAILURE;
}

static void
vk_destroyExecutionGraphState(ExecutionGraphVk    *native) {
  if (!native) {
    return;
  }

  if (native->gpuDevice && native->gpuDevice->device && native->pipeline) {
    vkDestroyPipeline(native->gpuDevice->device, native->pipeline, NULL);
  }

  vk_destroyShaderLayout(&native->shaderLayout);
  free(native);
}

/* the graph's pipeline, its nodes' stages in arrays of entryCount */
static GPUResult
vk_createExecutionGraphIn(GPUDevice                               *device,
                          const GPUExecutionGraphCreateInfoEXT    *info,
                          GPUExecutionGraphEXT                    *graph,
                          uint32_t                                 entryCount,
                          GPUShaderExecutionGraphEntryInfo        *reflected,
                          VkPipelineShaderStageNodeCreateInfoAMDX *nodeInfos,
                          VkPipelineShaderStageCreateInfo         *stages) {
  VkExecutionGraphPipelineCreateInfoAMDX  pipelineInfo = {0};
  VkExecutionGraphPipelineScratchSizeAMDX scratch      = {0};
  GPUShaderLibraryVk                     *library;
  ExecutionGraphVk                       *native;
  VkPipelineCache                         cache;
  uint8_t                                *storage;
  size_t                                  allocationSize;
  size_t                                  namesSize;
  GPUShaderEntrySet                       entries;
  GPUResult                               layoutResult;
  size_t                                  nameSize;
  size_t                                  stageNameSize;
  uint32_t                                programEntryCount;
  VkResult                                result;
  uint32_t                                entryIndex;
  uint32_t                                nodeIndex;
  bool                                    picked;

  library = info && info->library ? info->library->_priv : NULL;

  if (!device || !device->_priv || !info || !graph || !library
      || !library->module || entryCount == 0u
      || (info->graphName && strcmp(info->graphName, "main") != 0)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!shaderEntrySetInit(info->library, &entries)) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  namesSize         = 0u;
  picked            = false;
  programEntryCount = 0u;

  for (entryIndex = 0u; entryIndex < entryCount; entryIndex++) {
    if (!getShaderLibraryExecutionGraphEntryAt(info->library,
                                               entryIndex,
                                               &reflected[entryIndex])
        || !reflected[entryIndex].entryPoint || !reflected[entryIndex].entryPoint[0]
        || !reflected[entryIndex].nodeName || !reflected[entryIndex].nodeName[0]
        || reflected[entryIndex].recordSizeBytes != 0u) {
      shaderEntrySetFree(&entries);
      return GPU_ERROR_UNSUPPORTED;
    }

    picked  |= shaderEntryPick(info->library, reflected[entryIndex].entryPoint, &entries);
    nameSize = strlen(reflected[entryIndex].entryPoint) + 1u;

    if (namesSize > SIZE_MAX - nameSize) {
      shaderEntrySetFree(&entries);
      return GPU_ERROR_OUT_OF_MEMORY;
    }

    namesSize += nameSize;
    programEntryCount += reflected[entryIndex].programEntry;
  }

  if (!picked || programEntryCount == 0u
      || entryCount > (SIZE_MAX - sizeof(*native) - namesSize) /
                     sizeof(*native->entries)) {
    shaderEntrySetFree(&entries);
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  allocationSize = sizeof(*native) +
                   entryCount * sizeof(*native->entries) + namesSize;

  if (!(native = calloc(1, allocationSize))) {
    shaderEntrySetFree(&entries);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  native->gpuDevice  = device->_priv;
  native->entries    = (ExecutionGraphEntryVk *)(native + 1);
  native->entryCount = entryCount;
  storage            = (uint8_t *)(native->entries + entryCount);

  layoutResult = native->gpuDevice->executionGraph && native->gpuDevice->createExecutionGraphPipelines
                   ? vk_createShaderLayout(device, info->layout, info->library, &entries, &native->shaderLayout)
                   : GPU_ERROR_UNSUPPORTED;
  shaderEntrySetFree(&entries);

  if (layoutResult != GPU_OK) {
    vk_destroyExecutionGraphState(native);
    return GPU_ERROR_UNSUPPORTED;
  }

  memset(stages, 0, entryCount * sizeof(stages[0]));
  memset(nodeInfos, 0, entryCount * sizeof(nodeInfos[0]));

  for (uint32_t stageIndex = 0u; stageIndex < entryCount; stageIndex++) {
    nodeInfos[stageIndex].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NODE_CREATE_INFO_AMDX;
    nodeInfos[stageIndex].pName = reflected[stageIndex].nodeName;
    nodeInfos[stageIndex].index = reflected[stageIndex].nodeIndex;
    stages[stageIndex].sType    = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[stageIndex].pNext    = &nodeInfos[stageIndex];
    stages[stageIndex].stage    = VK_SHADER_STAGE_COMPUTE_BIT;
    stages[stageIndex].module   = library->module;
    stages[stageIndex].pName    = reflected[stageIndex].entryPoint;

    stageNameSize = strlen(reflected[stageIndex].entryPoint) + 1u;
    memcpy(storage, reflected[stageIndex].entryPoint, stageNameSize);
    native->entries[stageIndex].entryPoint = (const char *)storage;
    native->entries[stageIndex].nameLength = (uint32_t)(stageNameSize - 1u);
    native->entries[stageIndex].nameHash   = vk_graphNameHash(reflected[stageIndex].entryPoint,
                                                              stageNameSize - 1u);

    storage += stageNameSize;
  }

  pipelineInfo.sType             = VK_STRUCTURE_TYPE_EXECUTION_GRAPH_PIPELINE_CREATE_INFO_AMDX;
  pipelineInfo.stageCount        = entryCount;
  pipelineInfo.pStages           = stages;
  pipelineInfo.layout            = native->shaderLayout.layout;
  pipelineInfo.basePipelineIndex = -1;
#ifdef VK_EXT_descriptor_buffer
  if (native->shaderLayout.descriptorBuffer) {
    pipelineInfo.flags |= VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
  }
#endif
  cache  = vk_lockCache(info->cache);
  result = native->gpuDevice->createExecutionGraphPipelines(native->gpuDevice->device,
                                                            cache,
                                                            1u,
                                                            &pipelineInfo,
                                                            NULL,
                                                            &native->pipeline);
  vk_unlockCache(info->cache);

  if (result != VK_SUCCESS || !native->pipeline) {
    vk_destroyExecutionGraphState(native);
    return vk_graphResult(result);
  }

  for (nodeIndex = 0u; nodeIndex < entryCount; nodeIndex++) {
    result = native->gpuDevice->getExecutionGraphPipelineNodeIndex(native->gpuDevice->device,
                                                                   native->pipeline,
                                                                   &nodeInfos[nodeIndex],
                                                                   &native->entries[nodeIndex].entry.index);

    if (result != VK_SUCCESS) {
      vk_destroyExecutionGraphState(native);
      return vk_graphResult(result);
    }

    native->entries[nodeIndex].entry.recordSizeBytes      = reflected[nodeIndex].recordSizeBytes;
    native->entries[nodeIndex].entry.recordAlignmentBytes = 1u;
  }

  scratch.sType = VK_STRUCTURE_TYPE_EXECUTION_GRAPH_PIPELINE_SCRATCH_SIZE_AMDX;
  result        = native->gpuDevice->getExecutionGraphPipelineScratchSize(native->gpuDevice->device,
                                                                          native->pipeline,
                                                                          &scratch);

  if (result != VK_SUCCESS || scratch.minSize > scratch.maxSize
      || (scratch.maxSize > 0u && scratch.sizeGranularity == 0u)) {
    vk_destroyExecutionGraphState(native);
    return result == VK_SUCCESS ? GPU_ERROR_BACKEND_FAILURE
                                : vk_graphResult(result);
  }

  graph->memoryRequirements.minSizeBytes         = scratch.minSize;
  graph->memoryRequirements.maxSizeBytes         = scratch.maxSize;
  graph->memoryRequirements.sizeGranularityBytes = scratch.sizeGranularity;
  graph->_priv                                   = native;

  return GPU_OK;
}

/* a few nodes' stages in place, more in one allocation */
static GPUResult
vk_createExecutionGraph(GPUDevice                            *device,
                        const GPUExecutionGraphCreateInfoEXT *info,
                        GPUExecutionGraphEXT                 *graph) {
  GPUShaderExecutionGraphEntryInfo        reflectedLocal[8];
  VkPipelineShaderStageNodeCreateInfoAMDX nodeInfosLocal[8];
  VkPipelineShaderStageCreateInfo         stagesLocal[8];
  GPUShaderExecutionGraphEntryInfo       *reflected;
  VkPipelineShaderStageNodeCreateInfoAMDX *nodeInfos;
  VkPipelineShaderStageCreateInfo        *stages;
  GPUResult                               result;
  uint32_t                                entryCount;
  size_t                                  stride;

  entryCount = info ? getShaderLibraryExecutionGraphEntryCount(info->library) : 0u;
  reflected  = reflectedLocal;
  nodeInfos  = nodeInfosLocal;
  stages     = stagesLocal;
  stride     = sizeof(*stages) + sizeof(*nodeInfos) + sizeof(*reflected);

  if (entryCount > GPU_ARRAY_LEN(stagesLocal)) {
    if (entryCount > SIZE_MAX / stride || !(stages = malloc((size_t)entryCount * stride)))
      return GPU_ERROR_OUT_OF_MEMORY;

    /* each array's elements are pointer-aligned (they hold pointers) */
    nodeInfos = (VkPipelineShaderStageNodeCreateInfoAMDX *)(void *)(stages + entryCount);
    reflected = (GPUShaderExecutionGraphEntryInfo *)(void *)(nodeInfos + entryCount);
  }

  result = vk_createExecutionGraphIn(device, info, graph, entryCount, reflected, nodeInfos, stages);

  if (stages != stagesLocal)
    free(stages);

  return result;
}

static void
vk__releaseExecutionGraph(void *context, void *owner) {
  GPU__UNUSED(context);
  vk_destroyExecutionGraphState(owner);
}

/* kept until the work given before it finishes (impl/retire.c) */
static void
vk_destroyExecutionGraph(GPUExecutionGraphEXT *graph) {
  ExecutionGraphVk *native;

  if (!graph || !(native = graph->_priv)) {
    return;
  }

  graph->_priv = NULL;

  if (!native->gpuDevice) {
    vk_destroyExecutionGraphState(native);
    return;
  }

  vk_retire(native->gpuDevice, &native->retired, native, vk__releaseExecutionGraph);
}

static uint64_t
vk_graphAlignedOffset(VkDeviceAddress address, uint64_t alignment) {
  uint64_t remainder;

  remainder = alignment > 0u ? address % alignment : 0u;

  return remainder ? alignment - remainder : 0u;
}

static GPUResult
vk_createGraphBuffer(GPUDevice            *device,
                     uint64_t              sizeBytes,
                     VkBufferUsageFlags    usage,
                     VkMemoryPropertyFlags requiredMemory,
                     VkBuffer             *outBuffer,
                     VkDeviceMemory       *outMemory,
                     VkDeviceAddress      *outAddress,
                     void                **outMapped) {
  VkBufferCreateInfo        bufferInfo      = {0};
  VkMemoryAllocateFlagsInfo allocationFlags = {0};
  VkMemoryAllocateInfo      allocationInfo  = {0};
  VkBufferDeviceAddressInfo addressInfo     = {0};
  VkMemoryRequirements      requirements;
  GPUDeviceVk              *deviceVk;
  VkMemoryPropertyFlags     memoryFlags;
  uint32_t                  memoryTypeIndex;
  VkResult                  result;

  deviceVk = device ? device->_priv : NULL;

  if (!deviceVk || !outBuffer || !outMemory || !outAddress
      || sizeBytes == 0u || sizeBytes > UINT64_MAX - 1u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outBuffer  = VK_NULL_HANDLE;
  *outMemory  = VK_NULL_HANDLE;
  *outAddress = 0u;

  if (outMapped) {
    *outMapped = NULL;
  }

  bufferInfo.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.size        = sizeBytes;
  bufferInfo.usage       = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  result                 = vkCreateBuffer(deviceVk->device,
                                          &bufferInfo,
                                          NULL,
                                          outBuffer);

  if (result != VK_SUCCESS) {
    return vk_graphResult(result);
  }

  vkGetBufferMemoryRequirements(deviceVk->device,
                                *outBuffer,
                                &requirements);

  if (!vk_findMemoryType(device,
                         requirements.memoryTypeBits,
                         requiredMemory,
                         0u,
                         &memoryTypeIndex,
                         &memoryFlags)) {
    vkDestroyBuffer(deviceVk->device, *outBuffer, NULL);
    *outBuffer = VK_NULL_HANDLE;
    return GPU_ERROR_UNSUPPORTED;
  }

  allocationFlags.sType          = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  allocationFlags.flags          = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  allocationInfo.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocationInfo.pNext           = &allocationFlags;
  allocationInfo.allocationSize  = requirements.size;
  allocationInfo.memoryTypeIndex = memoryTypeIndex;
  result                         = vkAllocateMemory(deviceVk->device,
                                                    &allocationInfo,
                                                    NULL,
                                                    outMemory);

  if (result != VK_SUCCESS
      || vkBindBufferMemory(deviceVk->device,
                            *outBuffer,
                            *outMemory,
                            0u) != VK_SUCCESS) {
    vkDestroyBuffer(deviceVk->device, *outBuffer, NULL);

    if (*outMemory) {
      vkFreeMemory(deviceVk->device, *outMemory, NULL);
    }

    *outMemory = VK_NULL_HANDLE;
    *outBuffer = VK_NULL_HANDLE;
    return result != VK_SUCCESS ? vk_graphResult(result)
                                : GPU_ERROR_BACKEND_FAILURE;
  }

  if (outMapped
      && vkMapMemory(deviceVk->device,
                     *outMemory,
                     0u,
                     VK_WHOLE_SIZE,
                     0u,
                     outMapped) != VK_SUCCESS) {
    vkDestroyBuffer(deviceVk->device, *outBuffer, NULL);
    vkFreeMemory(deviceVk->device, *outMemory, NULL);
    *outMemory = VK_NULL_HANDLE;
    *outBuffer = VK_NULL_HANDLE;
    return GPU_ERROR_BACKEND_FAILURE;
  }

  addressInfo.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  addressInfo.buffer = *outBuffer;
  *outAddress        = deviceVk->getBufferDeviceAddress(deviceVk->device,
                                                        &addressInfo);

  if (!*outAddress) {
    if (outMapped && *outMapped) {
      vkUnmapMemory(deviceVk->device, *outMemory);
      *outMapped = NULL;
    }

    vkDestroyBuffer(deviceVk->device, *outBuffer, NULL);
    vkFreeMemory(deviceVk->device, *outMemory, NULL);
    *outMemory = VK_NULL_HANDLE;
    *outBuffer = VK_NULL_HANDLE;
    return GPU_ERROR_BACKEND_FAILURE;
  }

  GPU__UNUSED(memoryFlags);

  return GPU_OK;
}

static bool
vk_graphInputOffset(GPUExecutionGraphInputChunkVk *chunk,
                    uint64_t                       alignment,
                    uint64_t                       sizeBytes,
                    uint64_t                      *outOffset) {
  uint64_t address;
  uint64_t padding;
  uint64_t offset;

  if (!chunk || !outOffset || alignment == 0u
      || chunk->offset > UINT64_MAX - chunk->address) {
    return false;
  }

  address = chunk->address + chunk->offset;
  padding = (alignment - address % alignment) % alignment;

  if (chunk->offset > UINT64_MAX - padding) {
    return false;
  }

  offset = chunk->offset + padding;

  if (offset > chunk->capacity || sizeBytes > chunk->capacity - offset) {
    return false;
  }

  *outOffset = offset;

  return true;
}

static bool
vk_reserveGraphInput(GPUComputePassEncoder *pass,
                     uint64_t               sizeBytes,
                     uint64_t               alignment,
                     void                 **outMapped,
                     VkDeviceAddress       *outAddress) {
  GPUCommandBufferVk            *command;
  GPUDevice                     *device;
  GPUDeviceVk                   *deviceVk;
  GPUExecutionGraphInputChunkVk *chunk;
  void                          *mapped;
  VkDeviceAddress                address;
  uint64_t                       capacity;
  uint64_t                       offset;
  GPUResult                      result;

  command  = pass && pass->_cmdb ? pass->_cmdb->_priv : NULL;
  device   = pass ? pass->_device : NULL;
  deviceVk = device ? device->_priv : NULL;

  if (!command || !deviceVk || sizeBytes == 0u || alignment == 0u
      || !outMapped || !outAddress) {
    return false;
  }

  for (chunk = command->graphInputChunks; chunk; chunk = chunk->next) {
    if (vk_graphInputOffset(chunk, alignment, sizeBytes, &offset)) {
      chunk->offset = offset + sizeBytes;
      *outMapped    = chunk->mapped + offset;
      *outAddress   = chunk->address + offset;
      return true;
    }
  }

  if (sizeBytes > UINT64_MAX - (alignment - 1u)) {
    return false;
  }

  capacity = sizeBytes + alignment - 1u;

  if (capacity < GPU_VK_GRAPH_INPUT_CHUNK_CAPACITY) {
    capacity = GPU_VK_GRAPH_INPUT_CHUNK_CAPACITY;
  }

  if (!(chunk = calloc(1, sizeof(*chunk)))) {
    return false;
  }

  mapped = NULL;
  result = vk_createGraphBuffer(device,
                                capacity,
                                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &chunk->buffer,
                                &chunk->memory,
                                &address,
                                &mapped);

  if (result != GPU_OK) {
    free(chunk);
    return false;
  }

  chunk->device   = deviceVk->device;
  chunk->mapped   = mapped;
  chunk->address  = address;
  chunk->capacity = capacity;

  if (!vk_graphInputOffset(chunk, alignment, sizeBytes, &offset)) {
    vkUnmapMemory(chunk->device, chunk->memory);
    vkDestroyBuffer(chunk->device, chunk->buffer, NULL);
    vkFreeMemory(chunk->device, chunk->memory, NULL);
    free(chunk);
    return false;
  }

  chunk->offset             = offset + sizeBytes;
  chunk->next               = command->graphInputChunks;
  command->graphInputChunks = chunk;
  deviceRecordHotPathAlloc(device, sizeof(*chunk) + capacity);

  *outMapped  = chunk->mapped + offset;
  *outAddress = chunk->address + offset;

  return true;
}

static void
vk_destroyExecutionGraphInstanceState(ExecutionGraphInstanceVk    *native) {
  if (!native) {
    return;
  }

  if (native->device && native->scratchBuffer) {
    vkDestroyBuffer(native->device, native->scratchBuffer, NULL);
  }

  if (native->device && native->scratchMemory) {
    vkFreeMemory(native->device, native->scratchMemory, NULL);
  }

  free(native);
}

static GPUResult
vk_createExecutionGraphInstance(GPUDevice                                    *device,
                                const GPUExecutionGraphInstanceCreateInfoEXT *info,
                                GPUExecutionGraphInstanceEXT                 *instance) {
  ExecutionGraphVk            *graph;
  ExecutionGraphInstanceVk    *native;
  GPUDeviceVk                 *deviceVk;
  VkDeviceAddress              address;
  uint64_t                     scratchSize;
  GPUResult                    result;

  graph    = info && info->graph ? info->graph->_priv : NULL;
  deviceVk = device ? device->_priv : NULL;

  if (!deviceVk || !graph || !instance || graph->entryCount == 0u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!(native = calloc(1, sizeof(*native) + graph->entryCount * sizeof(*native->hostInfos)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  native->device        = deviceVk->device;
  native->hostInfos     = (VkDispatchGraphInfoAMDX *)(native + 1);
  native->inputCapacity = graph->entryCount;

  if (info->memorySizeBytes > UINT64_MAX - 63u) {
    vk_destroyExecutionGraphInstanceState(native);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  scratchSize = info->memorySizeBytes + 63u;
  result      = vk_createGraphBuffer(device,
                                     scratchSize,
                                     VK_BUFFER_USAGE_EXECUTION_GRAPH_SCRATCH_BIT_AMDX,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                     &native->scratchBuffer,
                                     &native->scratchMemory,
                                     &address,
                                     NULL);

  if (result != GPU_OK) {
    vk_destroyExecutionGraphInstanceState(native);
    return result;
  }

  native->scratchOffset  = vk_graphAlignedOffset(address, 64u);
  native->scratchAddress = address + native->scratchOffset;

  instance->_priv = native;

  return GPU_OK;
}

static void
vk_destroyExecutionGraphInstance(GPUExecutionGraphInstanceEXT *instance) {
  if (!instance) {
    return;
  }

  vk_destroyExecutionGraphInstanceState(instance->_priv);
  instance->_priv = NULL;
}

static GPUResult
vk_getExecutionGraphEntry(const GPUExecutionGraphEXT *graph,
                          const char                 *entryName,
                          GPUExecutionGraphEntryEXT  *outEntry) {
  ExecutionGraphVk               *native;
  const ExecutionGraphEntryVk    *entry;
  uint64_t                        hash;
  size_t                          length;
  uint32_t                        i;

  native = graph ? graph->_priv : NULL;

  if (!native || !entryName || !outEntry) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  length = strlen(entryName);

  if (length > UINT32_MAX) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  hash = vk_graphNameHash(entryName, length);

  for (i = 0u; i < native->entryCount; i++) {
    entry = &native->entries[i];

    if (entry->nameHash == hash && entry->nameLength == (uint32_t)length
        && memcmp(entry->entryPoint, entryName, length) == 0) {
      *outEntry = entry->entry;
      return GPU_OK;
    }
  }

  return GPU_ERROR_INVALID_ARGUMENT;
}

static void
vk_bindExecutionGraph(GPUComputePassEncoder *pass,
                      GPUExecutionGraphEXT  *graph) {
  GPUComputeEncoderVk *encoder;
  ExecutionGraphVk    *native;

  encoder = pass ? pass->_priv : NULL;
  native  = graph ? graph->_priv : NULL;

  if (!encoder || !encoder->command || !native || !native->pipeline) {
    return;
  }

  vkCmdBindPipeline(encoder->command,
                    VK_PIPELINE_BIND_POINT_EXECUTION_GRAPH_AMDX,
                    native->pipeline);

  if (encoder->descriptors.pipelineLayout !=
      native->shaderLayout.baseLayout) {
    memset(encoder->descriptors.groups, 0, sizeof(encoder->descriptors.groups));
  }

  vk_bindShaderSamplers(encoder->command,
                        VK_PIPELINE_BIND_POINT_EXECUTION_GRAPH_AMDX,
                        &native->shaderLayout);
  encoder->pipelineLayout             = native->shaderLayout.layout;
  encoder->pushStages                 = native->shaderLayout.pushStages;
  encoder->descriptors.pipelineLayout = native->shaderLayout.baseLayout;
  encoder->bindPoint                  = VK_PIPELINE_BIND_POINT_EXECUTION_GRAPH_AMDX;
  encoder->executionGraph             = graph;
  encoder->executionGraphInstance     = NULL;
}

static bool
vk_executionGraphEntryMatches(const ExecutionGraphVk          *graph,
                              const GPUExecutionGraphEntryEXT *entry) {
  const GPUExecutionGraphEntryEXT *expected;
  uint32_t                         i;

  if (!graph || !entry) {
    return false;
  }

  for (i = 0u; i < graph->entryCount; i++) {
    expected = &graph->entries[i].entry;

    if (expected->index == entry->index) {
      return expected->recordSizeBytes == entry->recordSizeBytes
             && expected->recordAlignmentBytes == entry->recordAlignmentBytes;
    }
  }

  return false;
}

static bool
vk_trackGraphInitialization(GPUComputePassEncoder        *pass,
                            GPUExecutionGraphInstanceEXT *instance,
                            ExecutionGraphInstanceVk     *native) {
  GPUCommandBufferVk *command;

  if (!pass || !instance || !native || native->initialized) {
    return false;
  }

  command = pass->_cmdb ? pass->_cmdb->_priv : NULL;

  if (!command) {
    return true;
  }

  if (native->recordingCommandBuffer == command) {
    return false;
  }

  if (command->graphInitializationCount >=
      GPU_VK_GRAPH_INIT_TRACK_COUNT) {
    return true;
  }

  command->graphInitializations[command->graphInitializationCount++] = instance;
  native->recordingCommandBuffer                                     = command;

  return true;
}

static bool
vk_prepareExecutionGraphInstance(GPUComputePassEncoder        *pass,
                                 GPUExecutionGraphInstanceEXT *instance) {
  VkMemoryBarrier              barrier;
  GPUComputeEncoderVk         *encoder;
  ExecutionGraphVk            *graph;
  ExecutionGraphInstanceVk    *native;

  encoder = pass ? pass->_priv : NULL;
  graph   = instance && instance->graph ? instance->graph->_priv : NULL;
  native  = instance ? instance->_priv : NULL;

  if (!encoder || !encoder->command || !graph || !native
      || encoder->executionGraph != instance->graph) {
    return false;
  }

  if (vk_trackGraphInitialization(pass, instance, native)) {
    barrier = (VkMemoryBarrier) {0};

    graph->gpuDevice->initializeGraphScratchMemory(encoder->command,
                                                   graph->pipeline,
                                                   native->scratchAddress,
                                                   instance->memorySizeBytes);

    barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

    vkCmdPipelineBarrier(encoder->command,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0u,
                         1u,
                         &barrier,
                         0u,
                         NULL,
                         0u,
                         NULL);
  }

  encoder->executionGraphInstance = instance;

  return true;
}

static void
vk_dispatchExecutionGraph(GPUComputePassEncoder           *pass,
                          GPUExecutionGraphInstanceEXT    *instance,
                          uint32_t                         inputCount,
                          const GPUExecutionGraphInputEXT *inputs) {
  VkDispatchGraphCountInfoAMDX countInfo = {0};
  GPUComputeEncoderVk         *encoder;
  ExecutionGraphVk            *graph;
  ExecutionGraphInstanceVk    *native;
  uint32_t                     i;

  encoder = pass ? pass->_priv : NULL;
  graph   = instance && instance->graph ? instance->graph->_priv : NULL;
  native  = instance ? instance->_priv : NULL;

  if (!encoder || !graph || !native || !inputs || inputCount == 0u
      || inputCount > native->inputCapacity
      || !vk_prepareExecutionGraphInstance(pass, instance)) {
    return;
  }

  for (i = 0u; i < inputCount; i++) {
    if (!vk_executionGraphEntryMatches(graph, &inputs[i].entry)) {
      return;
    }

    native->hostInfos[i].nodeIndex            = inputs[i].entry.index;
    native->hostInfos[i].payloadCount         = inputs[i].recordCount;
    native->hostInfos[i].payloads.hostAddress = inputs[i].pRecords;
    native->hostInfos[i].payloadStride        = inputs[i].recordStrideBytes
                                           ? inputs[i].recordStrideBytes
                                           : inputs[i].entry.recordSizeBytes;
  }

  countInfo.count             = inputCount;
  countInfo.infos.hostAddress = native->hostInfos;
  countInfo.stride            = sizeof(*native->hostInfos);
  graph->gpuDevice->dispatchGraph(encoder->command,
                                  native->scratchAddress,
                                  instance->memorySizeBytes,
                                  &countInfo);
}

static void
vk_dispatchExecutionGraphBuffer(GPUComputePassEncoder                 *pass,
                                GPUExecutionGraphInstanceEXT          *instance,
                                uint32_t                               inputCount,
                                const GPUExecutionGraphBufferInputEXT *inputs) {
  VkDispatchGraphCountInfoAMDX countInfo = {0};
  GPUComputeEncoderVk         *encoder;
  ExecutionGraphVk            *graph;
  ExecutionGraphInstanceVk    *native;
  VkDispatchGraphInfoAMDX     *gpuInfos;
  VkDeviceAddress              inputAddress;
  uint64_t                     alignment;
  uint64_t                     tableSize;
  VkDeviceAddress              address;
  VkDeviceAddress              recordAddress;
  uint32_t                     validationIndex;
  uint32_t                     dispatchIndex;

  encoder = pass ? pass->_priv : NULL;
  graph   = instance && instance->graph ? instance->graph->_priv : NULL;
  native  = instance ? instance->_priv : NULL;

  if (!encoder || !graph || !native || !inputs || inputCount == 0u
      || inputCount > native->inputCapacity) {
    return;
  }

  alignment = graph->gpuDevice->executionGraphDispatchAddressAlignment;

  for (validationIndex = 0u; validationIndex < inputCount; validationIndex++) {
    address = inputs[validationIndex].records
                ? inputs[validationIndex].records->_gpuAddress + inputs[validationIndex].recordOffset
                : 0u;

    if (!address || address % alignment != 0u
        || !vk_executionGraphEntryMatches(graph, &inputs[validationIndex].entry)) {
      return;
    }
  }

  tableSize = (uint64_t)inputCount * sizeof(*gpuInfos);

  if (!vk_reserveGraphInput(pass,
                            tableSize,
                            alignment,
                            (void **)&gpuInfos,
                            &inputAddress)
      || !vk_prepareExecutionGraphInstance(pass, instance)) {
    return;
  }

  for (dispatchIndex = 0u; dispatchIndex < inputCount; dispatchIndex++) {
    recordAddress = inputs[dispatchIndex].records->_gpuAddress + inputs[dispatchIndex].recordOffset;

    gpuInfos[dispatchIndex].nodeIndex              = inputs[dispatchIndex].entry.index;
    gpuInfos[dispatchIndex].payloadCount           = inputs[dispatchIndex].recordCount;
    gpuInfos[dispatchIndex].payloads.deviceAddress = recordAddress;
    gpuInfos[dispatchIndex].payloadStride          = inputs[dispatchIndex].recordStrideBytes
                                                     ? inputs[dispatchIndex].recordStrideBytes
                                                     : inputs[dispatchIndex].entry.recordSizeBytes;
  }

  countInfo.count               = inputCount;
  countInfo.infos.deviceAddress = inputAddress;
  countInfo.stride              = sizeof(*gpuInfos);
  graph->gpuDevice->dispatchGraphIndirect(encoder->command,
                                          native->scratchAddress,
                                          instance->memorySizeBytes,
                                          &countInfo);
}

#endif

GPU_HIDE
void
vk_resetGraphInitializations(GPUCommandBufferVk *command) {
#ifdef VK_AMDX_shader_enqueue
  GPUExecutionGraphInstanceEXT  *instance;
  ExecutionGraphInstanceVk      *native;
  GPUExecutionGraphInputChunkVk *chunk;
  uint32_t                       i;
#endif

#ifdef VK_AMDX_shader_enqueue
  if (!command) {
    return;
  }

  for (i = 0u; i < command->graphInitializationCount; i++) {
    instance = command->graphInitializations[i];
    native   = instance ? instance->_priv : NULL;

    if (native && native->recordingCommandBuffer == command) {
      native->recordingCommandBuffer = NULL;
    }

    command->graphInitializations[i] = NULL;
  }

  command->graphInitializationCount = 0u;

  for (chunk = command->graphInputChunks; chunk; chunk = chunk->next) {
    chunk->offset = 0u;
  }
#else
  GPU__UNUSED(command);
#endif
}

GPU_HIDE
void
vk_destroyGraphInputScratch(GPUCommandBufferVk *command) {
#ifdef VK_AMDX_shader_enqueue
  GPUExecutionGraphInputChunkVk *chunk;
  GPUExecutionGraphInputChunkVk *next;
#endif

#ifdef VK_AMDX_shader_enqueue
  chunk = command ? command->graphInputChunks : NULL;

  while (chunk) {
    next = chunk->next;

    if (chunk->device && chunk->memory && chunk->mapped) {
      vkUnmapMemory(chunk->device, chunk->memory);
    }

    if (chunk->device && chunk->buffer) {
      vkDestroyBuffer(chunk->device, chunk->buffer, NULL);
    }

    if (chunk->device && chunk->memory) {
      vkFreeMemory(chunk->device, chunk->memory, NULL);
    }

    free(chunk);
    chunk = next;
  }

  if (command) {
    command->graphInputChunks = NULL;
  }
#else
  GPU__UNUSED(command);
#endif
}

GPU_HIDE
void
vk_submitGraphInitializations(GPUCommandBufferVk *command) {
#ifdef VK_AMDX_shader_enqueue
  GPUExecutionGraphInstanceEXT *instance;
  ExecutionGraphInstanceVk     *native;
  uint32_t                      i;
#endif

#ifdef VK_AMDX_shader_enqueue
  if (!command) {
    return;
  }

  for (i = 0u; i < command->graphInitializationCount; i++) {
    instance = command->graphInitializations[i];
    native   = instance ? instance->_priv : NULL;

    if (native && native->recordingCommandBuffer == command) {
      native->recordingCommandBuffer = NULL;
      native->initialized            = true;
    }

    command->graphInitializations[i] = NULL;
  }

  command->graphInitializationCount = 0u;
#else
  GPU__UNUSED(command);
#endif
}

GPU_HIDE
void
vk_initExecutionGraph(GPUExecutionGraphApi *api) {
#ifdef VK_AMDX_shader_enqueue
  api->create          = vk_createExecutionGraph;
  api->destroy         = vk_destroyExecutionGraph;
  api->createInstance  = vk_createExecutionGraphInstance;
  api->destroyInstance = vk_destroyExecutionGraphInstance;
  api->getEntry        = vk_getExecutionGraphEntry;
  api->bind            = vk_bindExecutionGraph;
  api->dispatch        = vk_dispatchExecutionGraph;
  api->dispatchBuffer  = vk_dispatchExecutionGraphBuffer;
#else
  GPU__UNUSED(api);
#endif
}
