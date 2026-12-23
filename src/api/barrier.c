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
#include "buffer_internal.h"
#include "cmdqueue_internal.h"
#include "device_internal.h"
#include "image_buffer_internal.h"
#include "memory_internal.h"
#include "texture_internal.h"

static bool
validStageMask(GPUPipelineStageMask stages) {
  const uint32_t knownMask = GPU_STAGE_TOP |
                            GPU_STAGE_VERTEX |
                            GPU_STAGE_FRAGMENT |
                            GPU_STAGE_COMPUTE |
                            GPU_STAGE_TRANSFER |
                            GPU_STAGE_BOTTOM |
                            GPU_STAGE_ML_EXT |
                            GPU_STAGE_TILE;

  return stages != 0u && (((uint32_t)stages & ~knownMask) == 0u);
}

static bool
validAccessMask(GPUAccessMask access) {
  const uint32_t knownMask = GPU_ACCESS_SHADER_READ |
                            GPU_ACCESS_SHADER_WRITE |
                            GPU_ACCESS_COLOR_READ |
                            GPU_ACCESS_COLOR_WRITE |
                            GPU_ACCESS_DEPTH_READ |
                            GPU_ACCESS_DEPTH_WRITE |
                            GPU_ACCESS_TRANSFER_READ |
                            GPU_ACCESS_TRANSFER_WRITE |
                            GPU_ACCESS_INDIRECT_READ;

  return (((uint32_t)access & ~knownMask) == 0u);
}

static bool
validTextureAccess(const GPUTexture *texture, GPUAccessMask access) {
  GPUTextureUsageFlags usage;

  if (!texture || !validAccessMask(access)
      || (access & GPU_ACCESS_INDIRECT_READ) != 0u) {
    return false;
  }

  usage = texture->usage | texture->_imageBufferUsage;

  if ((access & GPU_ACCESS_SHADER_READ) != 0u
      && (usage & (GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_STORAGE)) == 0u) {
    return false;
  }

  if ((access & GPU_ACCESS_SHADER_WRITE) != 0u
      && (usage & GPU_TEXTURE_USAGE_STORAGE) == 0u) {
    return false;
  }

  if ((access & (GPU_ACCESS_COLOR_READ | GPU_ACCESS_COLOR_WRITE)) != 0u
      && (usage & GPU_TEXTURE_USAGE_COLOR_TARGET) == 0u) {
    return false;
  }

  if ((access & (GPU_ACCESS_DEPTH_READ | GPU_ACCESS_DEPTH_WRITE)) != 0u
      && (usage & GPU_TEXTURE_USAGE_DEPTH_STENCIL) == 0u) {
    return false;
  }

  /* mip generation uses sampled/color plus transfer access without copy usages. */
  if (((access & GPU_ACCESS_TRANSFER_READ) != 0u
       && (usage & GPU_TEXTURE_USAGE_COPY_SRC) == 0u)
      || ((access & GPU_ACCESS_TRANSFER_WRITE) != 0u
          && (usage & GPU_TEXTURE_USAGE_COPY_DST) == 0u)) {
    if (texture->dimension != GPU_TEXTURE_DIMENSION_2D
        || texture->sampleCount != 1u
        || texture->mipLevelCount <= 1u
        || (usage & (GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_COLOR_TARGET))
           != (GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_COLOR_TARGET)) {
      return false;
    }

    if (((access & GPU_ACCESS_TRANSFER_READ) != 0u
         && (usage & GPU_TEXTURE_USAGE_COPY_SRC) == 0u
         && (access & GPU_ACCESS_SHADER_READ) == 0u)
        || ((access & GPU_ACCESS_TRANSFER_WRITE) != 0u
            && (usage & GPU_TEXTURE_USAGE_COPY_DST) == 0u
            && (access & GPU_ACCESS_COLOR_WRITE) == 0u)) {
      return false;
    }
  }

  return true;
}

static GPUPipelineStageMask
textureAccessStages(GPUAccessMask access, bool source) {
  GPUPipelineStageMask stages;

  if (access == GPU_ACCESS_NONE) {
    return source ? GPU_STAGE_TOP : GPU_STAGE_BOTTOM;
  }

  stages = 0u;

  if ((access & (GPU_ACCESS_SHADER_READ | GPU_ACCESS_SHADER_WRITE)) != 0u) {
    stages |= GPU_STAGE_VERTEX | GPU_STAGE_FRAGMENT | GPU_STAGE_COMPUTE;
  }

  if ((access & (GPU_ACCESS_COLOR_READ |
                 GPU_ACCESS_COLOR_WRITE |
                 GPU_ACCESS_DEPTH_READ |
                 GPU_ACCESS_DEPTH_WRITE)) != 0u) {
    stages |= GPU_STAGE_FRAGMENT;
  }

  if ((access & (GPU_ACCESS_TRANSFER_READ |
                 GPU_ACCESS_TRANSFER_WRITE)) != 0u) {
    stages |= GPU_STAGE_TRANSFER;
  }

  return stages;
}

static bool
validAliasingBarrier(GPUDevice                *device,
                     const GPUAliasingBarrier *barrier) {
  GPUHeap  *beforeHeap;
  GPUHeap  *afterHeap;
  uint64_t  beforeOffset;
  uint64_t  beforeSize;
  uint64_t  afterOffset;
  uint64_t  afterSize;
  uint32_t  beforeCount;
  uint32_t  afterCount;

  beforeCount = (barrier->beforeBuffer != NULL) + (barrier->beforeTexture != NULL);
  afterCount  = (barrier->afterBuffer != NULL) + (barrier->afterTexture != NULL);

  if (beforeCount != 1u || afterCount != 1u) {
    return false;
  }

  if (barrier->beforeBuffer) {
    if (barrier->beforeBuffer->device != device) {
      return false;
    }

    beforeHeap   = barrier->beforeBuffer->_heap;
    beforeOffset = barrier->beforeBuffer->_heapOffset;
    beforeSize   = barrier->beforeBuffer->_allocationSize;
  } else {
    if (barrier->beforeTexture->device != device) {
      return false;
    }

    beforeHeap   = barrier->beforeTexture->_heap;
    beforeOffset = barrier->beforeTexture->_heapOffset;
    beforeSize   = barrier->beforeTexture->_allocationSize;
  }

  if (barrier->afterBuffer) {
    if (barrier->afterBuffer->device != device) {
      return false;
    }

    afterHeap   = barrier->afterBuffer->_heap;
    afterOffset = barrier->afterBuffer->_heapOffset;
    afterSize   = barrier->afterBuffer->_allocationSize;
  } else {
    if (barrier->afterTexture->device != device) {
      return false;
    }

    afterHeap   = barrier->afterTexture->_heap;
    afterOffset = barrier->afterTexture->_heapOffset;
    afterSize   = barrier->afterTexture->_allocationSize;
  }

  return beforeHeap && beforeHeap == afterHeap
         && beforeSize > 0u && afterSize > 0u
         && beforeOffset < afterOffset + afterSize
         && afterOffset < beforeOffset + beforeSize;
}

/* why a batch is refused, NULL when it isn't */
static const char*
barrierBatchError(GPUDevice *device, const GPUBarrierBatch *barriers) {
  const GPUTextureBarrier *textureBarrier;
  const GPUBufferBarrier  *bufferBarrier;
  uint32_t                 i;

  if (!barriers) {
    return "GPUEncodeBarriers: no batch";
  }

  if (!validStageMask(barriers->srcStages)
      || !validStageMask(barriers->dstStages)) {
    return "GPUEncodeBarriers: srcStages or dstStages empty or unknown";
  }

  if (((barriers->srcStages | barriers->dstStages) & GPU_STAGE_TILE) != 0u
      && !GPUIsFeatureEnabled(device, GPU_FEATURE_TILE_SHADERS)) {
    return "GPUEncodeBarriers: GPU_STAGE_TILE without GPU_FEATURE_TILE_SHADERS";
  }

  if (((barriers->srcStages | barriers->dstStages) & GPU_STAGE_ML_EXT) != 0u
      && !GPUIsFeatureEnabled(device, GPU_FEATURE_ML_MODEL_EXT)) {
    return "GPUEncodeBarriers: GPU_STAGE_ML_EXT without GPU_FEATURE_ML_MODEL_EXT";
  }

  if ((barriers->bufferBarrierCount > 0u && !barriers->pBufferBarriers)
      || (barriers->textureBarrierCount > 0u && !barriers->pTextureBarriers)
      || (barriers->aliasingBarrierCount > 0u && !barriers->pAliasingBarriers)) {
    return "GPUEncodeBarriers: a barrier count without its array";
  }

  for (i = 0; i < barriers->bufferBarrierCount; i++) {
    bufferBarrier = &barriers->pBufferBarriers[i];

    if (!bufferBarrier->buffer || bufferBarrier->buffer->device != device) {
      return "GPUEncodeBarriers: a buffer barrier without a buffer of this device";
    }

    /* sizeBytes 0 is no range, not the whole buffer */
    if (!bufferRangeValid(bufferBarrier->buffer,
                          bufferBarrier->offset,
                          bufferBarrier->sizeBytes)) {
      return "GPUEncodeBarriers: a buffer barrier's range is empty (sizeBytes 0) or past the buffer";
    }

    if (!validAccessMask(bufferBarrier->srcAccess)
        || !validAccessMask(bufferBarrier->dstAccess)) {
      return "GPUEncodeBarriers: a buffer barrier's access unknown";
    }
  }

  for (i = 0; i < barriers->textureBarrierCount; i++) {
    textureBarrier = &barriers->pTextureBarriers[i];

    if (!textureBarrier->texture || textureBarrier->texture->device != device) {
      return "GPUEncodeBarriers: a texture barrier without a texture of this device";
    }

    if (!textureSubresourceRangeValid(textureBarrier->texture,
                                      textureBarrier->baseMip,
                                      textureBarrier->mipCount,
                                      textureBarrier->baseLayer,
                                      textureBarrier->layerCount)) {
      return "GPUEncodeBarriers: a texture barrier's mips or layers empty or past the texture";
    }

    if (!validTextureAccess(textureBarrier->texture, textureBarrier->srcAccess)
        || !validTextureAccess(textureBarrier->texture, textureBarrier->dstAccess)) {
      return "GPUEncodeBarriers: a texture barrier's access unknown or not in the texture's usage";
    }
  }

  for (i = 0; i < barriers->aliasingBarrierCount; i++) {
    if (!validAliasingBarrier(device, &barriers->pAliasingBarriers[i])) {
      return "GPUEncodeBarriers: an aliasing barrier's resources not one before and one after, overlapping in one heap";
    }
  }

  return NULL;
}

/* barriers between passes: a command buffer still recorded, no pass begun */
static inline bool
betweenPasses(const GPUCommandBuffer *cmdb) {
  return cmdb && !cmdb->_submitted && !cmdb->_activeEncoder;
}

/* a batch handed to the backend: inside pass if there is one */
static void
forwardBarriers(GPUApi                *api,
                GPUCommandBuffer      *cmdb,
                GPUComputePassEncoder *pass,
                const GPUBarrierBatch *barriers) {
  if (pass && api->compute.encodeBarriers) {
    api->compute.encodeBarriers(pass, barriers);
  } else if (api->renderPass.encodeBarriers) {
    api->renderPass.encodeBarriers(cmdb, barriers);
  }
}

static void
gpu_encodeBarriers(GPUCommandBuffer *cmdb, GPUComputePassEncoder *pass, const GPUBarrierBatch *barriers) {
  GPUDevice  *device;
  GPUApi     *api;
  const char *error;

  device = cmdb->_queue ? cmdb->_queue->_device : NULL;

  /* a refused batch orders nothing: said under validation, as backends
   * without hazard tracking (Metal 4, Vulkan, DX12) then race */
  if ((error = barrierBatchError(device, barriers))) {
    deviceRecordValidationError(device, error);
    return;
  }

  if (pass && (barriers->srcStages != GPU_STAGE_COMPUTE || barriers->dstStages != GPU_STAGE_COMPUTE)) {
    deviceRecordValidationError(device, "GPUEncodeComputeBarriers: a stage other than GPU_STAGE_COMPUTE");
    return;
  }

  /* nothing to order: no barriers, no ML stage */
  if (!barriers->bufferBarrierCount
      && !barriers->textureBarrierCount
      && !barriers->aliasingBarrierCount
      && ((barriers->srcStages | barriers->dstStages) & GPU_STAGE_ML_EXT) == 0u) {
    return;
  }

  if (!(api = deviceApi(device))) {
    return;
  }

  /* an emulated read-write texture's buffer holds its texels too */

  if (device->_imageBuffers && barriers->textureBarrierCount) {
    GPUBufferBarrier       storage[8];
    GPUBufferBarrier      *allocated;
    GPUBarrierBatch        extended;
    const GPUBarrierBatch *batch;

    allocated = NULL;
    batch     = imageBufferBarriers(barriers, &extended, storage, GPU_ARRAY_LEN(storage), &allocated);

    forwardBarriers(api, cmdb, pass, batch ? batch : barriers);
    free(allocated);
    return;
  }

  forwardBarriers(api, cmdb, pass, barriers);
}

GPU_EXPORT
void
GPUEncodeBarriers(GPUCommandBuffer *cmdb, const GPUBarrierBatch *barriers) {
  if (betweenPasses(cmdb)) {
    gpu_encodeBarriers(cmdb, NULL, barriers);
  }
}

GPU_EXPORT
void
GPUEncodeComputeBarriers(GPUComputePassEncoder *pass, const GPUBarrierBatch *barriers) {
  if (pass && !pass->_ended && pass->_cmdb) {
    gpu_encodeBarriers(pass->_cmdb, pass, barriers);
  }
}

GPU_EXPORT
void
GPUTransitionTexture(GPUCommandBuffer *cmdb,
                     GPUTexture       *texture,
                     GPUAccessMask     srcAccess,
                     GPUAccessMask     dstAccess) {
  GPUTextureBarrier textureBarrier = {0};
  GPUBarrierBatch   barrierBatch   = {0};

  if (!texture || !betweenPasses(cmdb)) {
    return;
  }

  textureBarrier.texture    = texture;
  textureBarrier.srcAccess  = srcAccess;
  textureBarrier.dstAccess  = dstAccess;
  textureBarrier.mipCount   = texture->mipLevelCount;
  textureBarrier.layerCount = textureArrayLayerCount(texture);

  barrierBatch.pTextureBarriers    = &textureBarrier;
  barrierBatch.srcStages           = textureAccessStages(srcAccess, true);
  barrierBatch.dstStages           = textureAccessStages(dstAccess, false);
  barrierBatch.textureBarrierCount = 1u;

  gpu_encodeBarriers(cmdb, NULL, &barrierBatch);
}
