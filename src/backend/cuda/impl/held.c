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

/* what a queue's stream can't be given yet. the driver takes a launch's grid from the host, so a launch whose counts
 * the device is still to write has to wait here for them, and all that the queue is given after it too, in its order.
 * who submits goes on: a thread of the queue sleeps until the counts are there, or a signal that is held back itself,
 * and gives the stream what it can then. it runs nothing of the application's, so whatever that waits for in a
 * completion still comes. */

#include "../group.h"

bool
cuda_reserveHeld(GPUQueueCuda *queue, uint32_t count) {
  GPUCudaHeldList *held;
  GPUCudaHeld     *items;
  uint32_t         capacity;
  uint32_t         i;

  held = &queue->held;

  if (count <= held->capacity - held->count)
    return true;

  if (count > UINT32_MAX / 4u - held->count)
    return false;

  capacity = held->capacity ? held->capacity : CUDA_INITIAL_HELD_CAPACITY;

  while (capacity - held->count < count) {
    capacity *= 2u;
  }

  if (!(items = malloc(capacity * sizeof(*items))))
    return false;

  for (i = 0u; i < held->count; i++) {
    items[i] = held->items[(held->first + i) & (held->capacity - 1u)];
  }

  deviceRecordHotPathAlloc(queue->queue._device, (capacity - held->capacity) * sizeof(*items));
  free(held->items);
  held->items    = items;
  held->first    = 0u;
  held->capacity = capacity;

  return true;
}

GPUCudaHeld*
cuda_hold(GPUQueueCuda *queue, GPUCudaHeldKind kind) {
  GPUCudaHeldList *held;
  GPUCudaHeld     *item;

  held       = &queue->held;
  item       = &held->items[(held->first + held->count++) & (held->capacity - 1u)];
  item->kind = kind;
  item->last = false;

  return item;
}

static CUresult
cuda__giveWait(GPUQueueCuda *queue, GPUSemaphoreCuda *native, uint64_t value) {
  GPUQueueSemaphoreWait wait   = {0};
  GPUSemaphore          handle = {0};

  /* the application's own can be gone */
  handle._priv   = native;
  wait.semaphore = &handle;
  wait.value     = value;

  return cuda_waitSemaphores(queue, &wait, 1u);
}

static CUresult
cuda__giveSignal(GPUQueueCuda *queue, GPUSemaphoreCuda *native, uint64_t value) {
  GPUQueueSemaphoreSignal signal = {0};
  GPUSemaphore            handle = {0};

  if (native->timeline)
    return cuda_keepPromise(native->timeline, queue->stream, value);

  handle._priv     = native;
  signal.semaphore = &handle;
  signal.value     = value;

  return cuda_signalSemaphores(queue, &signal, 1u);
}

/* of a submit that failed the signals are still given, as its caller was told that they will be */
static CUresult
cuda__give(GPUQueueCuda *queue, const GPUCudaHeld *item) {
  CUDA_MEMCPY3D   copy = {0};
  GPUCommandCuda *command;
  GPUCUDA        *driver;
  CUresult        failure;
  CUresult        result;

  driver  = queue->driver;
  failure = queue->held.failure;

  switch (item->kind) {
    case CUDA_HELD_WAIT:
      return failure == CUDA_SUCCESS ? cuda__giveWait(queue, item->of.semaphore.native, item->of.semaphore.value)
                                     : CUDA_SUCCESS;

    case CUDA_HELD_COMMAND:
      return failure == CUDA_SUCCESS ? cuda_launchCommand(queue, item->of.command) : CUDA_SUCCESS;

    case CUDA_HELD_SIGNAL:
      return cuda__giveSignal(queue, item->of.semaphore.native, item->of.semaphore.value);

    case CUDA_HELD_END:
      command               = item->of.command;
      result                = driver->eventRecord(command->completion, queue->stream);
      command->heldResult   = failure != CUDA_SUCCESS ? failure : result;
      command->recordResult = command->heldResult == CUDA_SUCCESS ? GPU_OK : GPU_ERROR_BACKEND_FAILURE;
      cuda_queuePending(queue, command);
      return result;

    case CUDA_HELD_BUFFER:
      return driver->memcpyHtoDAsync(item->of.buffer.dst, item->of.buffer.src, item->of.buffer.size, queue->stream);

    case CUDA_HELD_TEXTURE:
      copy.srcMemoryType = CU_MEMORYTYPE_HOST;
      copy.srcHost       = item->of.texture.src;
      copy.srcPitch      = item->of.texture.extent[0];
      copy.srcHeight     = item->of.texture.extent[1];
      copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
      copy.dstArray      = item->of.texture.dst;
      copy.dstXInBytes   = item->of.texture.origin[0];
      copy.dstY          = item->of.texture.origin[1];
      copy.dstZ          = item->of.texture.origin[2];
      copy.WidthInBytes  = item->of.texture.extent[0];
      copy.Height        = item->of.texture.extent[1];
      copy.Depth         = item->of.texture.extent[2];
      return driver->memcpy3DAsync(&copy, queue->stream);

    case CUDA_HELD_SLOT:
      queue->uploads.slots[item->of.slot].held = false;
      return driver->eventRecord(queue->uploads.slots[item->of.slot].done, queue->stream);
  }

  return CUDA_SUCCESS;
}

/* until one can't be given yet */
static void
cuda__giveHeld(GPUQueueCuda *queue) {
  GPUCudaHeldList *held;
  GPUCudaHeld      item;
  CUresult         pushed;
  CUresult         result;

  held   = &queue->held;
  pushed = queue->driver->ctxPushCurrent(queue->context);

  while (held->count > 0u) {
    if (held->failure == CUDA_SUCCESS)
      held->failure = pushed;

    item = held->items[held->first];

    if ((result = cuda__give(queue, &item)) == CUDA_ERROR_NOT_READY)
      break;

    if (held->failure == CUDA_SUCCESS)
      held->failure = result;

    if (item.last)
      held->failure = CUDA_SUCCESS;

    held->first = (held->first + 1u) & (held->capacity - 1u);
    held->count--;
  }

  if (pushed == CUDA_SUCCESS)
    cuda_pop(queue->driver);
}

static void
cuda__giveLoop(GPUQueueCuda *queue) {
  const GPUCudaHeld *next;
  CUevent            counted;
  uint64_t           turn;

  for (;;) {
    cuda_queueLock(queue);

    while (queue->held.count == 0u && !queue->stopping) {
      cuda_queueWait(queue);
    }

    if (queue->held.count == 0u) {
      cuda_queueUnlock(queue);
      return;
    }

    /* asked before the try: a promise that is kept right after it isn't missed */
    turn = cuda_promiseTurn();
    cuda__giveHeld(queue);
    next    = queue->held.count > 0u ? &queue->held.items[queue->held.first] : NULL;
    counted = next && next->kind == CUDA_HELD_COMMAND ? next->of.command->counted : NULL;
    cuda_queueSignal(queue);
    cuda_queueUnlock(queue);

    if (counted) {
      if (cuda_push(queue->driver, queue->context) == GPU_OK) {
        (void)queue->driver->eventSynchronize(counted);
        cuda_pop(queue->driver);
      }
    } else if (next) {
      cuda_awaitPromise(turn);
    }
  }
}

#if defined(_WIN32) || defined(WIN32)
static DWORD WINAPI
cuda__giveThread(void *userData) {
  cuda__giveLoop(userData);
  return 0;
}
#else
static void*
cuda__giveThread(void *userData) {
  cuda__giveLoop(userData);
  return NULL;
}
#endif

static bool
cuda__startGiver(GPUQueueCuda *queue) {
  if (queue->giverStarted)
    return true;

#if defined(_WIN32) || defined(WIN32)
  queue->giver        = CreateThread(NULL, 0u, cuda__giveThread, queue, 0u, NULL);
  queue->giverStarted = queue->giver != NULL;
#else
  queue->giverStarted = pthread_create(&queue->giver, NULL, cuda__giveThread, queue) == 0;
#endif

  return queue->giverStarted;
}

CUresult
cuda_holdSubmit(GPUQueueCuda *queue, const GPUQueueSubmitExInfo *info, bool waited, uint32_t first) {
  GPUSemaphoreCuda *semaphore;
  GPUCommandCuda   *command;
  GPUCudaHeld      *item;
  CUresult          result;
  uint32_t          waitCount;
  uint32_t          i;

  waitCount = waited ? 0u : info->waitCount;

  /* a command is two of them: its launches and its end */
  if (!cuda__startGiver(queue)
      || !cuda_reserveHeld(queue, waitCount + info->commandBufferCount * 2u + info->signalCount)) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }

  for (i = 0u; i < info->signalCount; i++) {
    semaphore = info->pSignals[i].semaphore->_priv;

    if (!semaphore->timeline
        || (result = cuda_promiseTimeline(semaphore->timeline, semaphore->timelineDevice, info->pSignals[i].value))
             == CUDA_SUCCESS) {
      continue;
    }

    while (i-- > 0u) {
      semaphore = info->pSignals[i].semaphore->_priv;

      if (semaphore->timeline)
        (void)cuda__giveSignal(queue, semaphore, info->pSignals[i].value);
    }

    return result;
  }

  item = NULL;

  for (i = 0u; i < waitCount; i++) {
    item                      = cuda_hold(queue, CUDA_HELD_WAIT);
    item->of.semaphore.native = info->pWaits[i].semaphore->_priv;
    item->of.semaphore.value  = info->pWaits[i].value;
  }

  for (i = first; i < info->commandBufferCount; i++) {
    item             = cuda_hold(queue, CUDA_HELD_COMMAND);
    item->of.command = cuda_command(info->ppCommandBuffers[i]);
    cuda_holdMaps(item->of.command);
  }

  for (i = 0u; i < info->signalCount; i++) {
    item                      = cuda_hold(queue, CUDA_HELD_SIGNAL);
    item->of.semaphore.native = info->pSignals[i].semaphore->_priv;
    item->of.semaphore.value  = info->pSignals[i].value;
  }

  for (i = 0u; i < info->commandBufferCount; i++) {
    command          = cuda_command(info->ppCommandBuffers[i]);
    item             = cuda_hold(queue, CUDA_HELD_END);
    item->of.command = command;
    cuda_submitted(queue, command);
  }

  if (item)
    item->last = true;

  return CUDA_SUCCESS;
}

void
cuda_drainQueue(GPUQueueCuda *queue) {
  while (queue->held.count > 0u) {
    cuda_queueWait(queue);
  }
}

CUresult
cuda_heldFailure(GPUQueueCuda *queue) {
  CUresult failure;

  if (queue->held.count > 0u)
    return CUDA_SUCCESS;

  failure             = queue->held.failure;
  queue->held.failure = CUDA_SUCCESS;

  return failure;
}

void
cuda_destroyHeld(GPUQueueCuda *queue) {
  if (queue->giverStarted) {
#if defined(_WIN32) || defined(WIN32)
    WaitForSingleObject(queue->giver, INFINITE);
    CloseHandle(queue->giver);
#else
    pthread_join(queue->giver, NULL);
#endif
  }

  free(queue->held.items);
  memset(&queue->held, 0, sizeof(queue->held));
  queue->giverStarted = false;
}
