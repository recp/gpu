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

/* buffer copies as commands on the queue's stream, between any of a group's
 * devices: straight where the queue's device reaches both ends, through
 * pinned host memory (GPUCudaStage) where it doesn't */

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
  copy->dst           = dstNative->address + region->dstOffset;
  copy->src           = srcNative->address + region->srcOffset;
  copy->size          = region->sizeBytes;
  copy->dispatchIndex = command->dispatchCount;
}

static void
cuda_endTransferPass(GPUTransferPassEncoder *pass) {
  GPU__UNUSED(pass);
}

void
cuda_initTransfer(GPURenderPassApi *api) {
  api->beginTransferPass  = cuda_beginTransferPass;
  api->copyBufferToBuffer = cuda_copyBufferToBuffer;
  api->endTransferPass    = cuda_endTransferPass;
}
