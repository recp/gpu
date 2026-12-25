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

/* dispatches whose grids are in a buffer. a launch takes its grid from the host, so the host has to know the counts:
 * it does where only it wrote them. what the device may have written is copied to pinned memory, right after the last
 * thing recorded that can write it, so with work between that and the dispatch the counts are here in time. if they
 * aren't, the launch and all after it wait for them outside of the stream (impl/held.c). */

#include "../common.h"

/* room for bytes of counts in pinned memory. while a command is recorded nothing is in it yet */
static bool
cuda__reserveCountsHost(GPUCommandCuda *command, uint64_t bytes) {
  GPUDeviceCuda *device;
  GPUCUDA       *driver;
  void          *host;
  CUdeviceptr    address;
  uint32_t       capacity;

  if (bytes <= command->countsHostBytes)
    return true;

  if (bytes > UINT32_MAX / 2u)
    return false;

  driver   = command->owner->driver;
  device   = cuda_device(command->owner->queue._device);
  capacity = command->countsHostBytes ? command->countsHostBytes : CUDA_INITIAL_COUNTS_BYTES;

  while (capacity < bytes) {
    capacity *= 2u;
  }

  if (!cuda_allocHost(device, capacity, &host, &address))
    return false;

  if (command->countsHost && cuda_push(driver, command->owner->context) == GPU_OK) {
    (void)driver->memFreeHost(command->countsHost);
    cuda_pop(driver);
  }

  deviceRecordHotPathAlloc(command->owner->queue._device, capacity - command->countsHostBytes);
  command->countsHost      = host;
  command->countsAddress   = address;
  command->countsHostBytes = capacity;

  return true;
}

/* a grid at src of buffer, read after the first dispatchIndex dispatches: in the last counts if it is close to them, or
 * in new ones. *outOffset: where in the command's bytes it will be */
static bool
cuda__addGrid(GPUCommandCuda *command,
              GPUBufferCuda  *buffer,
              CUdeviceptr     src,
              uint32_t        dispatchIndex,
              uint32_t       *outOffset) {
  GPUCudaCounts *counts;
  uint64_t       start;
  uint32_t       capacity;

  counts = command->countsCount > 0u ? &command->counts[command->countsCount - 1u] : NULL;

  if (counts && counts->buffer == buffer && counts->dispatchIndex == dispatchIndex && src >= counts->src
      && (start = src - counts->src) <= (uint64_t)counts->size + CUDA_COUNTS_GAP) {
    if (start + CUDA_GRID_BYTES > counts->size) {
      if (!cuda__reserveCountsHost(command, counts->offset + start + CUDA_GRID_BYTES))
        return false;

      counts->size         = (uint32_t)start + CUDA_GRID_BYTES;
      command->countsBytes = counts->offset + counts->size;
    }

    *outOffset = counts->offset + (uint32_t)start;

    return true;
  }

  if (!cuda__reserveCountsHost(command, (uint64_t)command->countsBytes + CUDA_GRID_BYTES))
    return false;

  if (command->countsCount == command->countsCapacity) {
    capacity = command->countsCapacity ? command->countsCapacity * 2u : CUDA_INITIAL_COUNTS_CAPACITY;

    if (!(counts = realloc(command->counts, capacity * sizeof(*counts))))
      return false;

    deviceRecordHotPathAlloc(command->owner->queue._device, (capacity - command->countsCapacity) * sizeof(*counts));
    command->counts         = counts;
    command->countsCapacity = capacity;
  }

  counts                = &command->counts[command->countsCount++];
  counts->buffer        = buffer;
  counts->src           = src;
  counts->size          = CUDA_GRID_BYTES;
  counts->offset        = command->countsBytes;
  counts->dispatchIndex = dispatchIndex;
  counts->known         = false;
  command->countsBytes += CUDA_GRID_BYTES;
  *outOffset            = counts->offset;

  return true;
}

void
cuda_dispatchIndirect(GPUComputePassEncoder *encoder, GPUBuffer *argsBuffer, uint64_t argsOffset) {
  GPUCommandCuda  *command;
  GPUBufferCuda   *native;
  GPUDispatchCuda *dispatch;
  uint32_t         dispatchIndex;
  uint32_t         offset;

  command = encoder->_priv;
  native  = argsBuffer->_priv;

  if (!command || command->recordResult != GPU_OK)
    return;

  if (!native || argsBuffer->device != encoder->_device) {
    command->recordResult = GPU_ERROR_INVALID_ARGUMENT;
    return;
  }

  /* through its address any dispatch can write the buffer */
  dispatchIndex = bufferHasUsage(argsBuffer, GPU_BUFFER_USAGE_DEVICE_ADDRESS_EXT) ? command->dispatchCount
                                                                                 : command->argsWritten;

  if (!cuda__addGrid(command, native, native->address + argsOffset, dispatchIndex, &offset)) {
    command->recordResult = GPU_ERROR_OUT_OF_MEMORY;
    return;
  }

  if (!(dispatch = cuda_newDispatch(encoder)))
    return;

  dispatch->indirect   = true;
  dispatch->counts     = command->countsCount - 1u;
  dispatch->gridOffset = offset;
}

bool
cuda_findCounts(GPUCommandCuda *command) {
  GPUCudaCounts *counts;
  uint64_t       offset;
  uint32_t       i;
  bool           all;

  all = true;

  for (i = 0u; i < command->countsCount; i++) {
    counts        = &command->counts[i];
    offset        = counts->src - counts->buffer->address;
    counts->known = offset + counts->size <= cuda_contentsSize(counts->buffer);

    if (counts->known) {
      memcpy(command->countsHost + counts->offset, counts->buffer->contents + offset, counts->size);
    } else {
      all = false;
    }
  }

  return all;
}

CUresult
cuda_launchCounts(GPUQueueCuda *queue, GPUCommandCuda *command) {
  const GPUCudaCounts *counts;
  GPUCUDA             *driver;
  CUresult             result;
  bool                 copied;

  driver = queue->driver;
  copied = false;

  while (command->nextCounts < command->countsCount
         && (counts = &command->counts[command->nextCounts])->dispatchIndex <= command->nextDispatch) {
    command->nextCounts++;

    if (counts->known)
      continue;

    if ((result = driver->memcpyAsync(command->countsAddress + counts->offset,
                                      counts->src,
                                      counts->size,
                                      queue->stream)) != CUDA_SUCCESS)
      return result;

    copied = true;
  }

  if (!copied)
    return CUDA_SUCCESS;

  /* the thread that waits for it sleeps */
  if (!command->counted
      && (result = driver->eventCreate(&command->counted, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING))
           != CUDA_SUCCESS) {
    return result;
  }

  command->counting = true;

  return driver->eventRecord(command->counted, queue->stream);
}

CUresult
cuda_findGrid(GPUQueueCuda *queue, GPUCommandCuda *command, GPUDispatchCuda *dispatch) {
  CUresult result;

  if (command->counting && !command->counts[dispatch->counts].known) {
    if ((result = queue->driver->eventQuery(command->counted)) != CUDA_SUCCESS)
      return result;

    command->counting = false;
  }

  memcpy(dispatch->grid, command->countsHost + dispatch->gridOffset, sizeof(dispatch->grid));

  return CUDA_SUCCESS;
}

void
cuda_destroyCounts(GPUCommandCuda *command) {
  GPUCUDA *driver;

  driver = command->owner->driver;

  if (command->counted)
    (void)driver->eventDestroy(command->counted);

  if (command->countsHost)
    (void)driver->memFreeHost(command->countsHost);

  free(command->counts);
}
