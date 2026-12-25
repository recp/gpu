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

/* copies as commands on the queue's stream: of buffers between any of a group's
 * devices, straight where the queue's device reaches both ends, through pinned
 * host memory (GPUCudaStage) where it doesn't, and of buffers to textures */

#include "../group.h"

CUresult
cuda_copy(GPUCUDA           *driver,
          const GPUCudaLane *lane,
          GPUCudaStage      *stage,
          CUdeviceptr        dst,
          CUdeviceptr        src,
          uint64_t           size) {
  CUresult result;

  if (!stage)
    return driver->memcpyAsync(dst, src, (size_t)size, lane->stream);

  cuda_orderLock();

  if ((result = driver->eventRecord(lane->order, lane->stream)) == CUDA_SUCCESS
      && (result = driver->streamWaitEvent(stage->outStream, lane->order, 0u)) == CUDA_SUCCESS) {
    result = cuda_stageCopy(driver, lane->stream, stage, dst, src, size);
  }

  cuda_orderUnlock();

  return result;
}

CUresult
cuda_stageCopy(GPUCUDA      *driver,
               CUstream      stream,
               GPUCudaStage *stage,
               CUdeviceptr   dst,
               CUdeviceptr   src,
               uint64_t      size) {
  CUdeviceptr host;
  uint64_t    offset;
  uint64_t    chunk;
  uint32_t    slot;
  CUresult    result;

  result = CUDA_SUCCESS;
  slot   = 0u;
  cuda_lock(&stage->lock);

  for (offset = 0u; offset < size && result == CUDA_SUCCESS; offset += chunk) {
    chunk       = size - offset < CUDA_STAGE_SLOT_BYTES ? size - offset : CUDA_STAGE_SLOT_BYTES;
    slot        = stage->next;
    stage->next = (slot + 1u) % CUDA_STAGE_SLOT_COUNT;
    host        = (CUdeviceptr)(uintptr_t)stage->host + (uint64_t)slot * CUDA_STAGE_SLOT_BYTES;

    if ((result = driver->ctxPushCurrent(stage->srcContext)) != CUDA_SUCCESS)
      break;

    /* the slot's last copy has left it (none yet: nothing to wait for) */
    if ((result = driver->streamWaitEvent(stage->outStream, stage->in[slot], 0u)) == CUDA_SUCCESS
        && (result = driver->memcpyAsync(host, src + offset, (size_t)chunk, stage->outStream)) == CUDA_SUCCESS)
      result = driver->eventRecord(stage->out[slot], stage->outStream);

    cuda_pop(driver);

    if (result != CUDA_SUCCESS || (result = driver->ctxPushCurrent(stage->dstContext)) != CUDA_SUCCESS)
      break;

    if ((result = driver->streamWaitEvent(stage->inStream, stage->out[slot], 0u)) == CUDA_SUCCESS
        && (result = driver->memcpyAsync(dst + offset, host, (size_t)chunk, stage->inStream)) == CUDA_SUCCESS)
      result = driver->eventRecord(stage->in[slot], stage->inStream);

    cuda_pop(driver);
  }

  if (result == CUDA_SUCCESS)
    result = driver->streamWaitEvent(stream, stage->in[slot], 0u);

  cuda_unlock(&stage->lock);

  return result;
}

static GPUTransferPassEncoder*
cuda_beginTransferPass(GPUCommandBuffer *cmdb, const char *label) {
  GPUCommandCuda *command;

  GPU__UNUSED(label);
  command = cuda_command(cmdb);

  if (!command || command->recordResult != GPU_OK)
    return NULL;

  memset(&command->transfer, 0, sizeof(command->transfer));
  command->transfer._priv = command;

  return &command->transfer;
}

static GPUCopyCuda*
cuda__newCopy(GPUCommandCuda *command) {
  GPUCopyCuda *copies;
  uint32_t     capacity;

  if (command->copyCount == command->copyCapacity) {
    capacity = command->copyCapacity ? command->copyCapacity * 2u : CUDA_INITIAL_COPY_CAPACITY;

    if (capacity <= command->copyCapacity || !(copies = realloc(command->copies, capacity * sizeof(*copies))))
      return NULL;

    deviceRecordHotPathAlloc(command->owner->queue._device, (capacity - command->copyCapacity) * sizeof(*copies));
    command->copies       = copies;
    command->copyCapacity = capacity;
  }

  return &command->copies[command->copyCount++];
}

static void
cuda_copyBufferToBuffer(GPUTransferPassEncoder    *pass,
                        GPUBuffer                 *src,
                        GPUBuffer                 *dst,
                        const GPUBufferCopyRegion *region) {
  GPUCommandCuda     *command;
  GPUDevice          *device;
  GPUDeviceGroupCuda *group;
  GPUBufferCuda      *srcNative;
  GPUBufferCuda      *dstNative;
  GPUCudaStage       *stage;
  GPUCopyCuda        *copy;
  uint32_t            srcOwner;
  uint32_t            dstOwner;
  uint32_t            self;

  command   = pass->_priv;
  device    = command->owner->queue._device;
  srcNative = src->_priv;
  dstNative = dst->_priv;
  group     = srcNative->group ? srcNative->group : dstNative->group;
  stage     = NULL;

  if (src->device != device || dst->device != device
      || (dstNative->group && dstNative->group != group)) {
    command->recordResult = GPU_ERROR_INVALID_ARGUMENT;
    return;
  }

  if (group) {
    self     = deviceGroupIndex(group->group, device);
    srcOwner = srcNative->group ? srcNative->owner : self;
    dstOwner = dstNative->group ? dstNative->owner : self;

    if (((!srcNative->host && !cuda_reaches(group, self, srcOwner))
         || (!dstNative->host && !cuda_reaches(group, self, dstOwner)))
        && (command->recordResult = cuda_groupStage(group, srcOwner, dstOwner, &stage)) != GPU_OK) {
      return;
    }
  }

  if (!(copy = cuda__newCopy(command))) {
    command->recordResult = GPU_ERROR_OUT_OF_MEMORY;
    return;
  }

  cuda_forgetContents(dstNative);
  command->staged     = command->staged || stage;
  copy->stage         = stage;
  copy->array         = NULL;
  copy->dst           = dstNative->address + region->dstOffset;
  copy->src           = srcNative->address + region->srcOffset;
  copy->size          = region->sizeBytes;
  copy->dispatchIndex = command->dispatchCount;

  if (bufferHasUsage(dst, GPU_BUFFER_USAGE_INDIRECT))
    command->argsWritten = command->dispatchCount;
}

static void
cuda_copyBufferToTexture(GPUTransferPassEncoder           *pass,
                         GPUBuffer                        *src,
                         GPUTexture                       *dst,
                         const GPUBufferTextureCopyRegion *region) {
  const GPUTextureSubresourceRegion *target;
  GPUCommandCuda                    *command;
  GPUDevice                         *device;
  GPUBufferCuda                     *srcNative;
  GPUTextureCuda                    *dstNative;
  GPUCopyCuda                       *copy;
  CUarray                            array;
  CUresult                           result;
  bool                               volume;

  command   = pass->_priv;
  device    = command->owner->queue._device;
  srcNative = src->_priv;
  dstNative = dst->_priv;
  target    = &region->texture;
  volume    = dst->dimension == GPU_TEXTURE_DIMENSION_3D;

  if (src->device != device || dst->device != device || target->texture.aspect != GPU_TEXTURE_ASPECT_ALL) {
    command->recordResult = GPU_ERROR_INVALID_ARGUMENT;
    return;
  }

  if (srcNative->group && !srcNative->host
      && !cuda_reaches(srcNative->group, deviceGroupIndex(srcNative->group->group, device), srcNative->owner)) {
    command->recordResult = GPU_ERROR_UNSUPPORTED;
    return;
  }

  if (cuda_push(command->owner->driver, command->owner->context) != GPU_OK) {
    command->recordResult = GPU_ERROR_BACKEND_FAILURE;
    return;
  }

  result = cuda_textureLevel(dstNative, target->texture.mipLevel, &array);
  cuda_pop(command->owner->driver);

  if (result != CUDA_SUCCESS) {
    cuda_report(device, result, "texture copy");
    command->recordResult = GPU_ERROR_BACKEND_FAILURE;
    return;
  }

  if (!(copy = cuda__newCopy(command))) {
    command->recordResult = GPU_ERROR_OUT_OF_MEMORY;
    return;
  }

  copy->stage         = NULL;
  copy->array         = array;
  copy->fromHost      = srcNative->host != NULL;
  copy->src           = (copy->fromHost ? (CUdeviceptr)(uintptr_t)srcNative->host : srcNative->address)
                        + region->bufferOffset;
  copy->dispatchIndex = command->dispatchCount;
  copy->rowPitch      = region->bytesPerRow;
  copy->imageRows     = region->rowsPerImage ? region->rowsPerImage : target->height;
  copy->origin[0]     = target->texture.x * dstNative->format.bytesPerTexel;
  copy->origin[1]     = target->texture.y;
  copy->origin[2]     = volume ? target->texture.z : target->texture.baseArrayLayer;
  copy->extent[0]     = target->width * dstNative->format.bytesPerTexel;
  copy->extent[1]     = target->height;
  copy->extent[2]     = volume ? target->depth : target->layerCount;
}

CUresult
cuda_copyRegion(GPUCUDA *driver, CUstream stream, const GPUCopyCuda *copy) {
  CUDA_MEMCPY3D region = {0};

  if (copy->fromHost) {
    region.srcMemoryType = CU_MEMORYTYPE_HOST;
    region.srcHost       = (const void *)(uintptr_t)copy->src;
  } else {
    region.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    region.srcDevice     = copy->src;
  }

  region.srcPitch      = copy->rowPitch;
  region.srcHeight     = copy->imageRows;
  region.dstMemoryType = CU_MEMORYTYPE_ARRAY;
  region.dstArray      = copy->array;
  region.dstXInBytes   = copy->origin[0];
  region.dstY          = copy->origin[1];
  region.dstZ          = copy->origin[2];
  region.WidthInBytes  = copy->extent[0];
  region.Height        = copy->extent[1];
  region.Depth         = copy->extent[2];

  return driver->memcpy3DAsync(&region, stream);
}

static void
cuda_endTransferPass(GPUTransferPassEncoder *pass) {
  GPU__UNUSED(pass);
}

void
cuda_initTransfer(GPURenderPassApi *api) {
  api->beginTransferPass   = cuda_beginTransferPass;
  api->copyBufferToBuffer  = cuda_copyBufferToBuffer;
  api->copyBufferToTexture = cuda_copyBufferToTexture;
  api->endTransferPass     = cuda_endTransferPass;
}
