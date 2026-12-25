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

/* the host's writes, in the order of the queue's stream and without a wait for
 * it. from pageable memory the driver may copy only when the stream is done, so
 * a write's data goes to pinned memory first: a ring of slots that grows, up to
 * a limit, while its oldest is still being copied from. a write waits only when
 * all of the ring is ahead of it. */

#include "../common.h"

#include <string.h>

/* a slot after the current one, which it becomes */
static bool
cuda__addUploadSlot(GPUQueueCuda *queue) {
  GPUCudaUploads    *uploads;
  GPUCudaUploadSlot *slot;
  GPUCUDA           *driver;
  void              *host;

  driver  = queue->driver;
  uploads = &queue->uploads;
  host    = NULL;

  if (uploads->count == CUDA_UPLOAD_SLOT_COUNT || !driver->memHostAlloc || !driver->memFreeHost)
    return false;

  slot = &uploads->slots[uploads->count];

  if (driver->memHostAlloc(&host, CUDA_UPLOAD_SLOT_BYTES, 0u) != CUDA_SUCCESS)
    return false;

  /* a thread that waits for it sleeps */
  if (driver->eventCreate(&slot->done, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
    (void)driver->memFreeHost(host);
    return false;
  }

  slot->host = host;
  slot->next = 0u;

  if (uploads->count > 0u) {
    slot->next                            = uploads->slots[uploads->current].next;
    uploads->slots[uploads->current].next = uploads->count;
  }

  uploads->current = uploads->count++;
  uploads->used    = 0u;
  deviceRecordHotPathAlloc(queue->queue._device, CUDA_UPLOAD_SLOT_BYTES);

  return true;
}

CUresult
cuda_closeUploads(GPUQueueCuda *queue) {
  GPUCudaUploads *uploads;
  CUresult        result;

  uploads = &queue->uploads;

  if (!uploads->open)
    return CUDA_SUCCESS;

  if ((result = queue->driver->eventRecord(uploads->slots[uploads->current].done, queue->stream)) == CUDA_SUCCESS)
    uploads->open = false;

  return result;
}

/* the current slot is full: the oldest one if its copies are done, a new one,
 * or the oldest one when they are */
static CUresult
cuda__nextUploadSlot(GPUQueueCuda *queue) {
  GPUCudaUploads *uploads;
  CUevent         oldest;
  CUresult        result;
  uint32_t        next;

  uploads = &queue->uploads;
  next    = uploads->slots[uploads->current].next;
  oldest  = uploads->slots[next].done;

  if ((result = cuda_closeUploads(queue)) != CUDA_SUCCESS)
    return result;

  if (queue->driver->eventQuery(oldest) != CUDA_SUCCESS) {
    if (cuda__addUploadSlot(queue))
      return CUDA_SUCCESS;

    if ((result = queue->driver->eventSynchronize(oldest)) != CUDA_SUCCESS)
      return result;
  }

  uploads->current = next;
  uploads->used    = 0u;

  return CUDA_SUCCESS;
}

/* size bytes of a slot, at most all of it. *outHost NULL: there is no pinned memory */
static CUresult
cuda__uploadSpace(GPUQueueCuda *queue, size_t size, uint8_t **outHost) {
  GPUCudaUploads *uploads;
  CUresult        result;

  uploads  = &queue->uploads;
  *outHost = NULL;

  if (uploads->count == 0u) {
    if (!cuda__addUploadSlot(queue))
      return CUDA_SUCCESS;
  } else if (size > CUDA_UPLOAD_SLOT_BYTES - uploads->used
             && (result = cuda__nextUploadSlot(queue)) != CUDA_SUCCESS) {
    return result;
  }

  *outHost      = uploads->slots[uploads->current].host + uploads->used;
  uploads->used = (uploads->used + (uint32_t)size + CUDA_UPLOAD_ALIGNMENT - 1u) & ~(CUDA_UPLOAD_ALIGNMENT - 1u);
  uploads->open = true;

  return CUDA_SUCCESS;
}

/* what is destroyed from now on waits for the writes too */
static void
cuda__openWrites(GPUQueueCuda *queue) {
  uint64_t before;

  if (queue->writeSerial == 0u) {
    gpuRetireOpenBatch(&cuda_device(queue->queue._device)->retire,
                       &queue->queue,
                       &queue->writeSerial,
                       &before);
  }
}

CUresult
cuda_uploadBuffer(GPUQueueCuda *queue, CUdeviceptr dst, const void *data, size_t size) {
  const uint8_t *bytes;
  GPUCUDA       *driver;
  uint8_t       *host;
  size_t         offset;
  size_t         chunk;
  CUresult       result;

  bytes  = data;
  driver = queue->driver;
  result = CUDA_SUCCESS;
  cuda__openWrites(queue);

  for (offset = 0u; offset < size && result == CUDA_SUCCESS; offset += chunk) {
    chunk = size - offset < CUDA_UPLOAD_SLOT_BYTES ? size - offset : CUDA_UPLOAD_SLOT_BYTES;

    if ((result = cuda__uploadSpace(queue, chunk, &host)) != CUDA_SUCCESS)
      break;

    if (!host) {
      if ((result = driver->streamSynchronize(queue->stream)) == CUDA_SUCCESS)
        result = driver->memcpyHtoD(dst + offset, bytes + offset, size - offset);
      break;
    }

    memcpy(host, bytes + offset, chunk);
    result = driver->memcpyHtoDAsync(dst + offset, host, chunk, queue->stream);
  }

  return result;
}

/* count images of rows rows, without what is between them in src */
static void
cuda__packImages(uint8_t *dst, const uint8_t *src, const CUDA_MEMCPY3D *copy, size_t rows, size_t count) {
  size_t image;
  size_t row;

  if (copy->srcPitch == copy->WidthInBytes && (count == 1u || copy->srcHeight == rows)) {
    memcpy(dst, src, copy->WidthInBytes * rows * count);
    return;
  }

  for (image = 0u; image < count; image++) {
    for (row = 0u; row < rows; row++) {
      memcpy(dst, src + (image * copy->srcHeight + row) * copy->srcPitch, copy->WidthInBytes);
      dst += copy->WidthInBytes;
    }
  }
}

CUresult
cuda_uploadTexture(GPUQueueCuda *queue, const CUDA_MEMCPY3D *copy) {
  CUDA_MEMCPY3D  part;
  const uint8_t *bytes;
  GPUCUDA       *driver;
  uint8_t       *host;
  size_t         slotRows;
  size_t         rows;
  size_t         count;
  size_t         y;
  size_t         z;
  CUresult       result;

  bytes    = copy->srcHost;
  driver   = queue->driver;
  slotRows = CUDA_UPLOAD_SLOT_BYTES / copy->WidthInBytes;
  part     = *copy;
  host     = NULL;
  result   = CUDA_SUCCESS;
  y        = 0u;
  z        = 0u;
  cuda__openWrites(queue);

  while (slotRows > 0u && z < copy->Depth) {
    /* as many whole images as a slot has room for, or a part of one */
    rows  = copy->Height - y < slotRows ? copy->Height - y : slotRows;
    count = rows == copy->Height ? slotRows / rows : 1u;
    count = copy->Depth - z < count ? copy->Depth - z : count;

    if ((result = cuda__uploadSpace(queue, copy->WidthInBytes * rows * count, &host)) != CUDA_SUCCESS)
      return result;

    if (!host)
      break;

    cuda__packImages(host, bytes + (z * copy->srcHeight + y) * copy->srcPitch, copy, rows, count);
    part.srcHost   = host;
    part.srcPitch  = copy->WidthInBytes;
    part.srcHeight = rows;
    part.dstY      = copy->dstY + y;
    part.dstZ      = copy->dstZ + z;
    part.Height    = rows;
    part.Depth     = count;

    if ((result = driver->memcpy3DAsync(&part, queue->stream)) != CUDA_SUCCESS)
      return result;

    if ((y += rows) == copy->Height) {
      y  = 0u;
      z += count;
    }
  }

  if (host)
    return CUDA_SUCCESS;

  if ((result = driver->streamSynchronize(queue->stream)) == CUDA_SUCCESS)
    result = driver->memcpy3D(copy);

  return result;
}

void
cuda_destroyUploads(GPUQueueCuda *queue) {
  GPUCudaUploads *uploads;
  uint32_t        i;

  uploads = &queue->uploads;

  for (i = 0u; i < uploads->count; i++) {
    (void)queue->driver->eventDestroy(uploads->slots[i].done);
    (void)queue->driver->memFreeHost(uploads->slots[i].host);
  }

  uploads->count = 0u;
  uploads->open  = false;
}

void
cuda_trimUploads(GPUQueueCuda *queue) {
  const GPURetireQueue *retire;

  /* who has it may be waiting, and writes or submits then: the memory is in use */
  if (!cuda_queueTryLock(queue))
    return;

  retire = &queue->queue._retire;

  if (queue->uploads.count > 0u && gpuRetireLoad(&retire->done) >= gpuRetireLoad(&retire->given)
      && cuda_push(queue->driver, queue->context) == GPU_OK) {
    cuda_destroyUploads(queue);
    cuda_pop(queue->driver);
  }

  cuda_queueUnlock(queue);
}
