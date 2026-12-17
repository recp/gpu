/*
 * Copyright (C) 2020 Recep Aslantas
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
#include "../../../api/frame_feedback_internal.h"

enum {
  VK_SUBMIT_STACK_COUNT = 64u,
  VK_TRANSFER_OFFSET_ALIGNMENT = 512u
};

GPU_HIDE
GPUResult
vk_commitCommandBuffer(GPUCommandBuffer *__restrict cmdb);

static GPUResult
vk__flushTransfers(GPUQueue *queue, bool wait);

static void
vk__abortTransfer(GPUQueue *queue);

static void
vk__queueLock(GPUQueueVk *queue) {
#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&queue->poolLock);
#else
  pthread_mutex_lock(&queue->poolLock);
#endif
}

static void
vk__queueUnlock(GPUQueueVk *queue) {
#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(&queue->poolLock);
#else
  pthread_mutex_unlock(&queue->poolLock);
#endif
}

/* the transfer slots' staging against vk_trimTransfers: whoever writes
 * through the queue takes it where a batch begins, ends or is waited for,
 * the trim only tries it. Made and let go with the worker: a queue being
 * made or destroyed is its own thread's */
static void
vk__transferLock(GPUQueueVk *queue) {
  if (!queue->workerStarted)
    return;
#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&queue->transferLock);
#else
  pthread_mutex_lock(&queue->transferLock);
#endif
}

static void
vk__transferUnlock(GPUQueueVk *queue) {
  if (!queue->workerStarted)
    return;
#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(&queue->transferLock);
#else
  pthread_mutex_unlock(&queue->transferLock);
#endif
}

static bool
vk__transferTryLock(GPUQueueVk *queue) {
  if (!queue->workerStarted)
    return false;
#if defined(_WIN32) || defined(WIN32)
  return TryEnterCriticalSection(&queue->transferLock) != 0;
#else
  return pthread_mutex_trylock(&queue->transferLock) == 0;
#endif
}

GPU_HIDE
void
vk_queueSubmitLock(GPUQueueVk *queue) {
#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&queue->submitLock);
#else
  pthread_mutex_lock(&queue->submitLock);
#endif
}

GPU_HIDE
void
vk_queueSubmitUnlock(GPUQueueVk *queue) {
#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(&queue->submitLock);
#else
  pthread_mutex_unlock(&queue->submitLock);
#endif
}

/* *serial: the submit's (impl/retire.c); 0 takes the next one, a transfer
 * batch passes the one it took when it opened */
static VkResult
vk__queueSubmit(GPUQueueVk         *queue,
                const VkSubmitInfo *info,
                VkFence             fence,
                uint64_t           *serial) {
  VkResult result;

  /* from the background nothing reaches MoltenVK (vk_gpuRefused) */
  if (vk_gpuRefused()) {
    return VK_ERROR_NOT_PERMITTED_EXT;
  }

  vk_queueSubmitLock(queue);
  result = vkQueueSubmit(queue->queRaw, 1u, info, fence);

  if (result == VK_SUCCESS) {
    gpuRetireSubmitted(&((GPUDeviceVk *)queue->queue->_device->_priv)->retire, queue->queue, serial);
  }

  vk_queueSubmitUnlock(queue);

  return result;
}

/* a transfer batch that won't go out gives its serial back */
static void
vk__dropTransferSerial(GPUQueueVk *queue, GPUTransferSlotVk *slot) {
  gpuRetireDropBatch(queue->queue, &slot->serial, slot->givenBefore);
}

static VkResult
vk__queuePresent(GPUQueueVk         *queue,
                 GPUSwapchainVk     *swapchain,
                 VkSemaphore         wait,
                 uint32_t            imageIndex,
                 GPUCommandBufferVk *command) {
  return vk_presentFrame(swapchain, queue, wait, imageIndex, command->commandBuffer._frameFeedback);
}

/* GPU_FEATURE_THREADED_UPLOADS: the queue operations GPU-C serializes */

static void
vk_lockQueue(GPUQueue *queue) {
  vk_queueSubmitLock(queue->_priv);
}

static void
vk_unlockQueue(GPUQueue *queue) {
  vk_queueSubmitUnlock(queue->_priv);
}

static void
vk__queueSignal(GPUQueueVk *queue) {
#if defined(_WIN32) || defined(WIN32)
  WakeConditionVariable(&queue->pendingCondition);
#else
  pthread_cond_signal(&queue->pendingCondition);
#endif
}

static void
vk__queueBroadcast(GPUQueueVk *queue) {
#if defined(_WIN32) || defined(WIN32)
  WakeAllConditionVariable(&queue->pendingCondition);
#else
  pthread_cond_broadcast(&queue->pendingCondition);
#endif
}

static void
vk__queueWait(GPUQueueVk *queue) {
#if defined(_WIN32) || defined(WIN32)
  SleepConditionVariableCS(&queue->pendingCondition,
                           &queue->poolLock,
                           INFINITE);
#else
  pthread_cond_wait(&queue->pendingCondition, &queue->poolLock);
#endif
}

static void
vk__waitQueueIdle(GPUQueueVk *queue) {
  vk__queueLock(queue);

  while (queue->inFlightCount > 0u) {
    vk__queueWait(queue);
  }

  vk__queueUnlock(queue);
}

static GPUResult
vk__queueResult(VkResult result) {
  switch (result) {
    case VK_SUCCESS:                    return GPU_OK;
    case VK_ERROR_DEVICE_LOST:          return GPU_ERROR_DEVICE_LOST;
    case VK_ERROR_OUT_OF_HOST_MEMORY:
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return GPU_ERROR_OUT_OF_MEMORY;
    default:                            return GPU_ERROR_BACKEND_FAILURE;
  }
}

/* the hang limit (GPURuntimeConfig.hangLimitNs): the completion thread waits
 * on a command buffer's fence that long at most, from the one before it (or
 * its submit, the queue idle); past it the queue is lost. Off, the wait is
 * as long as it takes */

static uint64_t
vk__hangLimit(GPUDeviceVk *device) {
#if defined(_MSC_VER) && !defined(__clang__)
  return (uint64_t)InterlockedCompareExchange64((volatile LONG64 *)&device->hangLimitNs, 0, 0);
#else
  return __atomic_load_n(&device->hangLimitNs, __ATOMIC_RELAXED);
#endif
}

static void
vk_setHangLimit(GPUDevice *device, uint64_t limitNs) {
  GPUDeviceVk *deviceVk;

  if (!device || !(deviceVk = device->_priv))
    return;
#if defined(_MSC_VER) && !defined(__clang__)
  InterlockedExchange64((volatile LONG64 *)&deviceVk->hangLimitNs, (LONG64)limitNs);
#else
  __atomic_store_n(&deviceVk->hangLimitNs, limitNs, __ATOMIC_RELAXED);
#endif
}

static bool
vk__queueLost(GPUQueueVk *queue) {
#if defined(_MSC_VER) && !defined(__clang__)
  return InterlockedCompareExchange((volatile LONG *)&queue->lost, 0, 0) != 0;
#else
  return __atomic_load_n(&queue->lost, __ATOMIC_ACQUIRE) != 0u;
#endif
}

/* by the completion thread, the only one that loses a queue: reported first,
 * so a wait the loss ends finds the device lost. What was in flight is
 * abandoned (the GPU may still hold it: never reused, nor retired), and
 * nothing submitted after runs */
static void
vk__hangQueue(GPUQueueVk *queue, uint64_t limit) {
  if (vk__queueLost(queue))
    return;

  deviceReportQueueHang(queue->queue->_device, "Vulkan", limit);
#if defined(_MSC_VER) && !defined(__clang__)
  InterlockedExchange((volatile LONG *)&queue->lost, 1);
#else
  __atomic_store_n(&queue->lost, 1u, __ATOMIC_RELEASE);
#endif
}

/* a fence wait off the completion thread: under a hang limit in slices of a
 * quarter of it (1 ms at least), so one behind hung work ends with the
 * queue's loss (VK_TIMEOUT then) */
static VkResult
vk__waitFence(GPUQueueVk *queue, GPUDeviceVk *device, VkFence fence) {
  uint64_t limit;
  VkResult result;

  do {
    limit  = vk__hangLimit(device);
    result = vkWaitForFences(device->device,
                             1u,
                             &fence,
                             VK_TRUE,
                             limit == 0u ? UINT64_MAX : limit / 4u > 1000000u ? limit / 4u : 1000000u);
  } while (result == VK_TIMEOUT && !vk__queueLost(queue));

  return result;
}

static void
vk__reportQueueError(GPUCommandBuffer *cmdb,
                     const char       *operation,
                     VkResult          result) {
  char               message[96];
  GPUDevice         *device;
  GPUDeviceErrorType type;
  GPUResult          gpuResult;

  device = cmdb && cmdb->_queue ? cmdb->_queue->_device : NULL;

  if (!device) {
    return;
  }

  type      = GPU_DEVICE_ERROR_BACKEND;
  gpuResult = vk__queueResult(result);

  if (result == VK_ERROR_DEVICE_LOST) {
    type = GPU_DEVICE_ERROR_LOST;
  } else if (gpuResult == GPU_ERROR_OUT_OF_MEMORY) {
    type = GPU_DEVICE_ERROR_OUT_OF_MEMORY;
  }

  if (result == VK_ERROR_NOT_PERMITTED_EXT) {
    snprintf(message, sizeof(message), "Vulkan %s refused: the app is in the background", operation);
  } else {
    snprintf(message,
             sizeof(message),
             "Vulkan %s failed: %d",
             operation,
             result);
  }
  deviceReportError(device,
                    type,
                    GPU_DEVICE_LOST_REASON_UNKNOWN,
                    gpuResult,
                    message);
}

/* a command buffer's timestamps: 1, its end marker, on every queue that has
 * timestamps (GPUDeviceVk.endMarks), written once all its work is done; 0,
 * its start, only for frame times (enableStats on a graphics queue). Both
 * reset as it begins, so the marker is unwritten until its end is reached: a
 * driver may signal the fence of work it dropped (its watchdog, a fault) as
 * if the work finished, and only the marker tells (vk__endReached). Returns
 * whether frame times are recorded */
static bool
vk__beginQueries(GPUCommandBufferVk *native) {
  VkQueryPoolCreateInfo queryInfo = {0};
  GPUQueueVk           *queue;
  GPUDevice            *device;
  GPUDeviceVk          *deviceVk;

  queue    = native ? native->owner : NULL;
  device   = queue && queue->queue ? queue->queue->_device : NULL;
  deviceVk = device ? device->_priv : NULL;

  if (native)
    native->endMarked = false;

  /* a query pool reset is recorded on graphics and compute queues only */
  if (!native || !queue || !device || !deviceVk || queue->timestampValidBits == 0u
      || !(queue->queue->bits & (GPU_QUEUE_GRAPHICS_BIT | GPU_QUEUE_COMPUTE_BIT))) {
    return false;
  }

  /* no marker: the pool only for frame times, as before */
  if (!deviceVk->endMarks
      && (!device->runtimeConfig.enableStats || !(queue->queue->bits & GPU_QUEUE_GRAPHICS_BIT)
          || !(queue->timestampPeriodNs > 0.0))) {
    return false;
  }

  if (!native->frameTimeQueries) {
    queryInfo.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queryInfo.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    queryInfo.queryCount = 2u;

    if (vkCreateQueryPool(deviceVk->device,
                          &queryInfo,
                          NULL,
                          &native->frameTimeQueries) != VK_SUCCESS) {
      native->frameTimeQueries = VK_NULL_HANDLE;
      return false;
    }
  }

  vkCmdResetQueryPool(native->command, native->frameTimeQueries, 0u, 2u);
  native->endMarked = deviceVk->endMarks;

  if (!device->runtimeConfig.enableStats
      || !(queue->queue->bits & GPU_QUEUE_GRAPHICS_BIT)
      || !(queue->timestampPeriodNs > 0.0)) {
    return false;
  }

  vkCmdWriteTimestamp(native->command,
                      VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                      native->frameTimeQueries,
                      0u);

  return true;
}

static void
vk__endQueries(GPUCommandBufferVk *native) {
  if (!native || (!native->endMarked
                  && (!native->frameTimeActive || !native->commandBuffer._recordsGPUFrameTime))) {
    return;
  }

  vkCmdWriteTimestamp(native->command,
                      VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                      native->frameTimeQueries,
                      1u);
}

/* after its fence signaled: false when its end marker is still unwritten,
 * the work dropped (vk__beginQueries) */
static bool
vk__endReached(GPUDeviceVk *device, GPUCommandBufferVk *native) {
  uint64_t stamp;
  VkResult result;

  if (!native->endMarked) {
    return true;
  }

  result = vkGetQueryPoolResults(device->device,
                                 native->frameTimeQueries,
                                 1u,
                                 1u,
                                 sizeof(stamp),
                                 &stamp,
                                 sizeof(stamp),
                                 VK_QUERY_RESULT_64_BIT);

  return result != VK_NOT_READY && result != VK_ERROR_DEVICE_LOST;
}

/* copies and resolves into HOST_READ buffers made visible to the host once
 * the command buffer's fence signals: a fence alone orders device access
 * only. One barrier at the end, however many copies */

static void
vk__endRecording(GPUCommandBufferVk *native) {
  GPUQueueVk *queue;
  GPUDevice  *device;

  if (native && native->hostReads) {
    queue  = native->owner;
    device = queue && queue->queue ? queue->queue->_device : NULL;
    vk_memoryBarrier(device ? device->_priv : NULL,
                     native->command,
                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_PIPELINE_STAGE_HOST_BIT,
                     VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_ACCESS_HOST_READ_BIT);
    native->hostReads = false;
  }

  vk__endQueries(native);
}

static void
vk__recordFrameTime(GPUCommandBufferVk *native) {
  uint64_t    timestamps[2];
  GPUQueueVk *queue;
  GPUDevice  *device;
  uint64_t    elapsed;
  uint64_t    mask;
  double      milliseconds;
  VkResult    result;

  queue  = native ? native->owner : NULL;
  device = queue && queue->queue ? queue->queue->_device : NULL;

  if (!native || !native->frameTimeActive
      || !native->commandBuffer._recordsGPUFrameTime
      || !native->frameTimeQueries || !device || !device->_priv) {
    return;
  }

  result = vkGetQueryPoolResults(((GPUDeviceVk *)device->_priv)->device,
                                 native->frameTimeQueries,
                                 0u,
                                 2u,
                                 sizeof(timestamps),
                                 timestamps,
                                 sizeof(timestamps[0]),
                                 VK_QUERY_RESULT_64_BIT);

  if (result != VK_SUCCESS) {
    return;
  }

  if (queue->timestampValidBits < 64u) {
    mask = (1ull << queue->timestampValidBits) - 1ull;
    timestamps[0] &= mask;
    timestamps[1] &= mask;
    elapsed = (timestamps[1] - timestamps[0]) & mask;
  } else {
    elapsed = timestamps[1] - timestamps[0];
  }

  if (elapsed == 0u) {
    elapsed = 1u;
  }

  milliseconds = (double)elapsed * queue->timestampPeriodNs / 1000000.0;
  deviceRecordGPUFrameTime(device, milliseconds);
}

static void
vk__recycleCommandBuffer(GPUCommandBuffer *cmdb) {
  GPUCommandBufferVk *native;
  GPUQueueVk         *queue;
#ifdef __APPLE__
  GPUTransferChunkVk *chunk;
#endif

#ifdef __APPLE__
#endif

  native = cmdb ? cmdb->_priv : NULL;
  queue  = native ? native->owner : NULL;

  if (!native || !queue) {
    return;
  }

#ifdef __APPLE__
  for (chunk = native->transferChunks; chunk; chunk = chunk->next) {
    chunk->offset = 0u;
  }
#endif
  vk__queueLock(queue);
  native->poolNext    = queue->freeCommands;
  queue->freeCommands = native;
  vk__queueUnlock(queue);
}

static GPUCommandBufferVk*
vk__takePendingCommand(GPUQueueVk *queue) {
  GPUCommandBufferVk *native;

  vk__queueLock(queue);

  while (!queue->stopping && !queue->pendingHead) {
    vk__queueWait(queue);
  }

  native = queue->pendingHead;

  if (native) {
    queue->pendingHead = native->pendingNext;

    if (!queue->pendingHead) {
      queue->pendingTail = NULL;
    }

    native->pendingNext = NULL;
  }

  vk__queueUnlock(queue);

  return native;
}

static void
vk__completionLoop(GPUQueueVk *queue) {
  GPUCommandBufferVk *native;
  GPUCommandBuffer   *cmdb;
  GPUDeviceVk        *deviceVk;
  GPUFrameSyncVk     *completionSync;
  VkFence             waitFence;
  VkResult            result;
  uint64_t            limit;
  bool                abandoned, dropped;

  deviceVk = queue->queue->_device->_priv;

  while ((native = vk__takePendingCommand(queue))) {
    cmdb      = &native->commandBuffer;
    waitFence = native->submitFence ? native->submitFence : native->fence;

    /* on a lost queue only what finished before completes */
    if (vk__queueLost(queue)) {
      result = vkGetFenceStatus(deviceVk->device, waitFence);
    } else {
      limit  = vk__hangLimit(deviceVk);
      result = vkWaitForFences(deviceVk->device,
                               1u,
                               &waitFence,
                               VK_TRUE,
                               limit != 0u ? limit : UINT64_MAX);
      if (result == VK_TIMEOUT)
        vk__hangQueue(queue, limit);
    }

    /* signaled for work the driver dropped: lost, as a wait that says so */
    dropped = result == VK_SUCCESS && !vk__endReached(deviceVk, native);
    if (dropped)
      result = VK_ERROR_DEVICE_LOST;

    abandoned = result != VK_SUCCESS && vk__queueLost(queue);

    if (abandoned) {
      result = VK_ERROR_DEVICE_LOST;
    } else if (result != VK_SUCCESS) {
      vk__reportQueueError(cmdb, dropped ? "command (signaled, its end not reached)" : "fence wait", result);
    } else {
      vk__recordFrameTime(native);
      /* before its completion is reported: what was destroyed while it ran
       * is gone by the time a fence wait returns */
      vk_queueDone(deviceVk, queue, native->serial);
      if (cmdb->_frameFeedback) {
        frameFeedbackComplete(cmdb->_frameFeedback, GPU_OK, 0.0, 0.0);
      }
    }

    completionSync            = native->completionSync;
    native->submitFence       = native->fence;
    native->presentSwapchain  = NULL;
    native->completionSync    = NULL;
    native->presentImageIndex = 0u;
    native->presentFrameIndex = 0u;
    finishCommandBuffer(cmdb, abandoned ? NULL : vk__recycleCommandBuffer, vk__queueResult(result));

    vk__queueLock(queue);

    if (completionSync && completionSync->pendingCommandCount > 0u) {
      completionSync->pendingCommandCount--;

      if (completionSync->pendingCommandCount == 0u
          && completionSync->swapchain
          && completionSync->swapchain->inFlightCommandCount > 0u) {
        completionSync->swapchain->inFlightCommandCount--;
      }
    }

    if (queue->inFlightCount > 0u) {
      queue->inFlightCount--;
    }

    vk__queueBroadcast(queue);
    vk__queueUnlock(queue);
  }
}

#if defined(_WIN32) || defined(WIN32)

static DWORD WINAPI
vk__completionMain(LPVOID context) {
  vk__completionLoop(context);
  return 0;
}

#endif

#if defined(_WIN32) || defined(WIN32)

#else

static void*
vk__completionMain(void *context) {
  vk__completionLoop(context);
  return NULL;
}

#endif

static bool
vk__startWorker(GPUQueueVk *queue) {
#if defined(_WIN32) || defined(WIN32)
  InitializeCriticalSection(&queue->submitLock); /* recursive */
  InitializeCriticalSection(&queue->poolLock);
  InitializeCriticalSection(&queue->transferLock);
  InitializeConditionVariable(&queue->pendingCondition);
  queue->worker        = CreateThread(NULL,
                                      0,
                                      vk__completionMain,
                                      queue,
                                      0,
                                      NULL);
  queue->workerStarted = queue->worker != NULL;

  if (!queue->workerStarted) {
    DeleteCriticalSection(&queue->transferLock);
    DeleteCriticalSection(&queue->poolLock);
    DeleteCriticalSection(&queue->submitLock);
  }
#else
  pthread_mutexattr_t recursive;

  if (pthread_mutexattr_init(&recursive) != 0)
    return false;

  if (pthread_mutexattr_settype(&recursive, PTHREAD_MUTEX_RECURSIVE) != 0
      || pthread_mutex_init(&queue->submitLock, &recursive) != 0) {
    pthread_mutexattr_destroy(&recursive);
    return false;
  }

  pthread_mutexattr_destroy(&recursive);

  if (pthread_mutex_init(&queue->poolLock, NULL) != 0) {
    pthread_mutex_destroy(&queue->submitLock);
    return false;
  }

  if (pthread_mutex_init(&queue->transferLock, NULL) != 0) {
    pthread_mutex_destroy(&queue->poolLock);
    pthread_mutex_destroy(&queue->submitLock);
    return false;
  }

  if (pthread_cond_init(&queue->pendingCondition, NULL) != 0) {
    pthread_mutex_destroy(&queue->transferLock);
    pthread_mutex_destroy(&queue->poolLock);
    pthread_mutex_destroy(&queue->submitLock);
    return false;
  }

  queue->workerStarted = pthread_create(&queue->worker,
                                        NULL,
                                        vk__completionMain,
                                        queue) == 0;

  if (!queue->workerStarted) {
    pthread_cond_destroy(&queue->pendingCondition);
    pthread_mutex_destroy(&queue->transferLock);
    pthread_mutex_destroy(&queue->poolLock);
    pthread_mutex_destroy(&queue->submitLock);
  }
#endif

  return queue->workerStarted;
}

static void
vk__stopWorker(GPUQueueVk *queue) {
  if (!queue || !queue->workerStarted) {
    return;
  }

  vk__queueLock(queue);
  queue->stopping = true;
  vk__queueSignal(queue);
  vk__queueUnlock(queue);

#if defined(_WIN32) || defined(WIN32)
  WaitForSingleObject(queue->worker, INFINITE);
  CloseHandle(queue->worker);
  DeleteCriticalSection(&queue->transferLock);
  DeleteCriticalSection(&queue->poolLock);
  DeleteCriticalSection(&queue->submitLock);
#else
  pthread_join(queue->worker, NULL);
  pthread_cond_destroy(&queue->pendingCondition);
  pthread_mutex_destroy(&queue->transferLock);
  pthread_mutex_destroy(&queue->poolLock);
  pthread_mutex_destroy(&queue->submitLock);
#endif
  queue->workerStarted = false;
}

/* staging grows by doubling up to VK_TRANSFER_STAGING_KEEP; a larger
 * transfer gets staging of about its own size, kept while such transfers
 * keep coming and given back once VK_TRANSFER_LARGE_IDLE batches went by
 * without one (as on Metal, where a 125 MB page image otherwise pinned
 * 128 MB for good, and making it again took 8-20 ms) */
enum {
  VK_TRANSFER_STAGING_KEEP  = 16u * 1024u * 1024u,
  VK_TRANSFER_STAGING_LARGE = 1024u * 1024u, /* large staging rounds up to this */
  VK_TRANSFER_LARGE_IDLE    = 32u
};

static uint64_t
vk__transferCapacity(uint64_t sizeBytes, uint64_t minimumCapacity) {
  uint64_t capacity;

  if (sizeBytes > VK_TRANSFER_STAGING_KEEP && sizeBytes >= minimumCapacity) {
    capacity = (sizeBytes + VK_TRANSFER_STAGING_LARGE - 1u) & ~(uint64_t)(VK_TRANSFER_STAGING_LARGE - 1u);
    return capacity >= sizeBytes ? capacity : sizeBytes;
  }

  capacity = minimumCapacity > GPU_VK_BUFFER_TRANSFER_CAPACITY
               ? minimumCapacity
               : GPU_VK_BUFFER_TRANSFER_CAPACITY;

  while (capacity < sizeBytes) {
    if (capacity > UINT64_MAX / 2u) {
      return sizeBytes;
    }

    capacity *= 2u;
  }

  return capacity;
}

static bool
vk__ensureTransferContext(GPUQueueVk        *queue,
                          GPUDeviceVk       *device,
                          GPUTransferSlotVk *slot) {
  VkCommandBufferAllocateInfo allocationInfo = {0};
  VkFenceCreateInfo           fenceInfo      = {0};
  VkCommandBuffer             command;
  VkFence                     fence;

  if (!queue || !device || !device->device || !queue->commandPool || !slot) {
    return false;
  }

  if (slot->command && slot->fence) {
    return true;
  }

  if (slot->command || slot->fence) {
    return false;
  }

  command                           = VK_NULL_HANDLE;
  fence                             = VK_NULL_HANDLE;
  allocationInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocationInfo.commandPool        = queue->commandPool;
  allocationInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocationInfo.commandBufferCount = 1u;

  if (vkAllocateCommandBuffers(device->device,
                               &allocationInfo,
                               &command) != VK_SUCCESS) {
    return false;
  }

  fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

  if (vkCreateFence(device->device, &fenceInfo, NULL, &fence) != VK_SUCCESS) {
    vkFreeCommandBuffers(device->device,
                         queue->commandPool,
                         1u,
                         &command);
    return false;
  }

  slot->command = command;
  slot->fence   = fence;

  return true;
}

static bool
vk__ensureTransferBuffer(GPUQueueVk        *queue,
                         GPUTransferSlotVk *transfer,
                         bool               upload,
                         uint64_t           sizeBytes,
                         uint64_t           minimumCapacity) {
  GPUBufferCreateInfo info = {0};
  GPUBuffer         **slot;
  GPUBuffer          *staging;
  uint64_t           *currentCapacity;
  uint64_t            capacity;

  if (!queue || !transfer || sizeBytes == 0u) {
    return false;
  }

  slot            = upload ? &transfer->uploadStaging
                           : &queue->readbackStaging;
  currentCapacity = upload ? &transfer->uploadCapacity
                           : &queue->readbackCapacity;

  if (*slot && *currentCapacity >= sizeBytes
      && *currentCapacity >= minimumCapacity) {
    return true;
  }

  capacity              = vk__transferCapacity(sizeBytes, minimumCapacity);
  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.label            = upload ? "vulkan-upload-staging"
                                 : "vulkan-readback-staging";
  info.sizeBytes        = capacity;
  info.usage            = upload ? GPU_BUFFER_USAGE_COPY_SRC
                                 : GPU_BUFFER_USAGE_COPY_DST;
  staging               = NULL;

  if ((upload ? vk_createHostBuffer(queue->queue->_device, &info, &staging)
              : vk_createReadbackBuffer(queue->queue->_device, &info, &staging)) != GPU_OK
      || !staging) {
    return false;
  }

  vk_releaseBuffer(*slot);

  *slot            = staging;
  *currentCapacity = capacity;

  return true;
}

static GPUResult
vk__waitTransfer(GPUQueue          *queue,
                 GPUTransferSlotVk *slot,
                 bool               countStall) {
  GPUQueueVk  *native;
  GPUDeviceVk *device;
  VkResult     result;

  native = queue ? queue->_priv : NULL;
  device = queue && queue->_device ? queue->_device->_priv : NULL;

  if (!native || !device || !device->device || !slot) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!slot->pending) {
    return GPU_OK;
  }

  if (!slot->fence) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  result = vkGetFenceStatus(device->device, slot->fence);

  if (result == VK_NOT_READY && !vk__queueLost(native)) {
    if (countStall) {
      queue->_device->allocatorStats.uploadStallCount++;
    }

    result = vk__waitFence(native, device, slot->fence);
  }

  if (result != VK_SUCCESS) {
    /* behind work the queue's loss abandoned: the GPU may still hold it */
    if (vk__queueLost(native))
      return GPU_ERROR_DEVICE_LOST;

    if (!vk_gpuRefused())
      (void)vkDeviceWaitIdle(device->device);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  slot->pending = false;
  vk_queueDone(device, native, slot->serial);

  return GPU_OK;
}

/* under the queue's transfer lock */
static GPUResult
vk__flushTransfersLocked(GPUQueue *queue, bool wait) {
  VkSubmitInfo       submitInfo = {0};
  GPUQueueVk        *native;
  GPUDeviceVk       *device;
  GPUTransferSlotVk *slot;
  VkResult           result;
  uint32_t           i;
  GPUResult          waitResult;

  native = queue ? queue->_priv : NULL;
  device = queue && queue->_device ? queue->_device->_priv : NULL;

  if (!native || !device || !device->device || !native->queRaw) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  /* nothing runs on a lost queue: an open batch is dropped */
  if (vk__queueLost(native)) {
    vk__abortTransfer(queue);
    return GPU_ERROR_DEVICE_LOST;
  }

  /* from the background (vk_gpuRefused) an open batch stays open: it goes
   * with the first submit once the app is back. What's in flight is waited */
  if (native->transferOpen && vk_gpuRefused()) {
    deviceReportError(queue->_device,
                      GPU_DEVICE_ERROR_BACKEND,
                      GPU_DEVICE_LOST_REASON_UNKNOWN,
                      GPU_ERROR_BACKEND_FAILURE,
                      "Vulkan transfer submit refused: the app is in the background");
    for (i = 0u; wait && i < GPU_VK_TRANSFER_SLOT_COUNT; i++)
      (void)vk__waitTransfer(queue, &native->transferSlots[i], false);

    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (native->transferOpen) {
    slot = native->activeTransferSlot < GPU_VK_TRANSFER_SLOT_COUNT
             ? &native->transferSlots[native->activeTransferSlot]
             : NULL;

    if (!slot || !slot->command || !slot->fence) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    result                 = vkEndCommandBuffer(slot->command);
    native->transferOpen   = false;
    native->transferUpload = false;

    if (result == VK_SUCCESS) {
      result = vkResetFences(device->device, 1u, &slot->fence);
    }

    if (result == VK_SUCCESS) {
      submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
      submitInfo.commandBufferCount = 1u;
      submitInfo.pCommandBuffers    = &slot->command;
      result                        = vk__queueSubmit(native, &submitInfo, slot->fence, &slot->serial);
    }

    if (result != VK_SUCCESS) {
      vk__dropTransferSerial(native, slot);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    slot->pending            = true;
    native->nextTransferSlot = (native->activeTransferSlot + 1u) % GPU_VK_TRANSFER_SLOT_COUNT;
  }

  if (wait) {
    for (i = 0u; i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
      waitResult = vk__waitTransfer(queue, &native->transferSlots[i], false);

      if (waitResult != GPU_OK) {
        return waitResult;
      }
    }
  }

  return GPU_OK;
}

static GPUResult
vk__flushTransfers(GPUQueue *queue, bool wait) {
  GPUQueueVk *native;
  GPUResult   result;

  if (!queue || !(native = queue->_priv))
    return GPU_ERROR_INVALID_ARGUMENT;

  vk__transferLock(native);
  result = vk__flushTransfersLocked(queue, wait);
  vk__transferUnlock(native);

  return result;
}

static GPUCommandBufferVk*
vk__createCommandBufferState(GPUQueue *queue) {
  VkCommandBufferAllocateInfo allocInfo = {0};
  VkCommandPoolCreateInfo     poolInfo  = {0};
  VkFenceCreateInfo           fenceInfo = {0};
  GPUQueueVk                 *queueVk;
  GPUCommandBufferVk         *native;
  GPUCommandBuffer           *cmdb;
  GPUDeviceVk                *deviceVk;

  queueVk  = queue->_priv;
  deviceVk = queue->_device->_priv;

  if (!(native = calloc(1, sizeof(*native)))) {
    return NULL;
  }

  deviceRecordHotPathAlloc(queue->_device, sizeof(*native));

  /* a pool of its own: command pools take one thread at a time, and command
   * buffers are recorded on any thread (kept with the state when recycled) */

  poolInfo.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  poolInfo.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  poolInfo.queueFamilyIndex = queueVk->familyIndex;

  if (vkCreateCommandPool(deviceVk->device, &poolInfo, NULL, &native->pool) != VK_SUCCESS) {
    deviceRecordHotPathFree(queue->_device, sizeof(*native));
    free(native);
    return NULL;
  }

  allocInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocInfo.commandPool        = native->pool;
  allocInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocInfo.commandBufferCount = 1u;

  if (vkAllocateCommandBuffers(deviceVk->device,
                               &allocInfo,
                               &native->command) != VK_SUCCESS) {
    vkDestroyCommandPool(deviceVk->device, native->pool, NULL);
    deviceRecordHotPathFree(queue->_device, sizeof(*native));
    free(native);
    return NULL;
  }

  fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

  if (vkCreateFence(deviceVk->device,
                    &fenceInfo,
                    NULL,
                    &native->fence) != VK_SUCCESS) {
    vkDestroyCommandPool(deviceVk->device, native->pool, NULL);
    deviceRecordHotPathFree(queue->_device, sizeof(*native));
    free(native);
    return NULL;
  }

  cmdb                = &native->commandBuffer;
  native->owner       = queueVk;
  native->submitFence = native->fence;
  cmdb->_priv         = native;
  cmdb->_queue        = queue;

  vk__queueLock(queueVk);
  native->next      = queueVk->commands;
  queueVk->commands = native;
  queueVk->commandCount++;
  vk__queueUnlock(queueVk);

  return native;
}

static GPUCommandBufferVk*
vk__takeCommandBufferState(GPUQueue *queue) {
  GPUQueueVk         *queueVk;
  GPUCommandBufferVk *native;

  queueVk = queue->_priv;
  vk__queueLock(queueVk);
  native = queueVk->freeCommands;

  if (native) {
    queueVk->freeCommands = native->poolNext;
    native->poolNext      = NULL;
  }

  vk__queueUnlock(queueVk);

  return native ? native : vk__createCommandBufferState(queue);
}

static GPUResult
vk__commitCommandBuffers(uint32_t                 count,
                         GPUCommandBuffer *const *buffers) {
  GPUResult result;
  uint32_t  i;
  GPUResult commitResult;

  result = GPU_OK;

  for (i = 0u; i < count; i++) {
    commitResult = vk_commitCommandBuffer(buffers[i]);

    if (result == GPU_OK && commitResult != GPU_OK) {
      result = commitResult;
    }
  }

  return result;
}

static void
vk__finishCommandBuffers(uint32_t                 count,
                         GPUCommandBuffer *const *buffers,
                         bool                     recycle,
                         GPUResult                result) {
  uint32_t i;

  for (i = 0u; i < count; i++) {
    finishCommandBuffer(buffers[i],
                        recycle ? vk__recycleCommandBuffer : NULL,
                        result);
  }
}

/* work submitted from the background (vk_gpuRefused): those command buffers
 * fail alone and at once, reported as a backend failure; the queue goes on,
 * and an open transfer batch waits for the first submit once the app is back */
static GPUResult
vk__refuseCommandBuffers(uint32_t                 count,
                         GPUCommandBuffer *const *buffers,
                         const char              *operation) {
  vk__reportQueueError(buffers[0], operation, VK_ERROR_NOT_PERMITTED_EXT);
  vk__finishCommandBuffers(count, buffers, true, GPU_ERROR_BACKEND_FAILURE);
  return GPU_ERROR_BACKEND_FAILURE;
}

/* a refused submit never runs: what it would signal is given, as Metal gives
 * a failed command buffer's, so what waits on it once the app is back isn't
 * held for good. A value the semaphore is past already stays */
static void
vk__settleSignals(GPUDeviceVk *device, const GPUQueueSubmitExInfo *info) {
#if defined(__APPLE__)
  VkSemaphoreSignalInfo signal = {0};
  GPUSemaphoreVk       *semaphore;
  uint64_t              value;
  uint32_t              i;

  signal.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
  for (i = 0u; i < info->signalCount; i++) {
    semaphore = info->pSignals[i].semaphore ? info->pSignals[i].semaphore->_priv : NULL;
    if (!semaphore || semaphore->device != device->device || !semaphore->semaphore
        || vkGetSemaphoreCounterValue(device->device, semaphore->semaphore, &value) != VK_SUCCESS
        || value >= info->pSignals[i].value) {
      continue;
    }

    signal.semaphore = semaphore->semaphore;
    signal.value     = info->pSignals[i].value;
    (void)vkSignalSemaphore(device->device, &signal);
  }
#else
  GPU__UNUSED(device);
  GPU__UNUSED(info);
#endif
}

static VkPipelineStageFlags
vk_submitWaitStages(const GPUDeviceVk *device, GPUPipelineStageMask stages) {
  VkPipelineStageFlags native;

  native = 0u;

  if (stages & GPU_STAGE_TOP)
    native |= VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;

  if (stages & GPU_STAGE_VERTEX) {
    native |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
#ifdef VK_EXT_mesh_shader
    if (device && device->taskShader) {
      native |= VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT;
    }

    if (device && device->meshShader) {
      native |= VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT;
    }
#endif
  }

  if (stages & GPU_STAGE_FRAGMENT)
    native |= VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;

  if (stages & GPU_STAGE_COMPUTE)
    native |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

  if (stages & GPU_STAGE_TRANSFER)
    native |= VK_PIPELINE_STAGE_TRANSFER_BIT;

  if (stages & GPU_STAGE_BOTTOM)
    native |= VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;

  return native;
}

static GPUResult
vk_createSemaphore(GPUDevice                    *device,
                   const GPUSemaphoreCreateInfo *info,
                   GPUSemaphore                 *semaphore) {
  VkSemaphoreTypeCreateInfo typeInfo   = {0};
  VkSemaphoreCreateInfo     createInfo = {0};
  GPUDeviceVk              *deviceVk;
  GPUSemaphoreVk           *native;

  deviceVk = device ? device->_priv : NULL;

  if (!deviceVk || !deviceVk->device || !semaphore) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!deviceVk->timelineSemaphore) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(native = calloc(1, sizeof(*native)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  typeInfo.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  typeInfo.initialValue  = info ? info->initialValue : 0u;
  createInfo.sType       = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  createInfo.pNext       = &typeInfo;

  if (vkCreateSemaphore(deviceVk->device,
                        &createInfo,
                        NULL,
                        &native->semaphore) != VK_SUCCESS) {
    free(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  native->device   = deviceVk->device;
  semaphore->_priv = native;
  vk_setDebugName(device,
                  VK_OBJECT_TYPE_SEMAPHORE,
                  (uint64_t)(uintptr_t)native->semaphore,
                  info ? deviceDebugLabel(device, info->label) : NULL);

  return GPU_OK;
}

static void
vk_destroySemaphore(GPUSemaphore *semaphore) {
  GPUSemaphoreVk *native;

  native = semaphore ? semaphore->_priv : NULL;

  if (!native) {
    return;
  }

  if (native->device && native->semaphore) {
    vkDestroySemaphore(native->device, native->semaphore, NULL);
  }

  free(native);
  semaphore->_priv = NULL;
}

static GPUResult
vk_submitEx(GPUQueue                   *queueHandle,
            const GPUQueueSubmitExInfo *info) {
  GPUCommandBufferVk           *natives[VK_SUBMIT_STACK_COUNT];
  VkCommandBuffer               commands[VK_SUBMIT_STACK_COUNT];
  VkSemaphore                   waits[VK_SUBMIT_STACK_COUNT + 1u];
  VkSemaphore                   signals[VK_SUBMIT_STACK_COUNT + 1u];
  VkPipelineStageFlags          waitStages[VK_SUBMIT_STACK_COUNT + 1u];
  uint64_t                      waitValues[VK_SUBMIT_STACK_COUNT + 1u];
  uint64_t                      signalValues[VK_SUBMIT_STACK_COUNT + 1u];
  VkTimelineSemaphoreSubmitInfo timelineInfo = {0};
  VkSubmitInfo                  submitInfo   = {0};
  GPUQueueVk                   *queue;
  GPUDeviceVk                  *device;
  GPUSwapchainVk               *swapchain;
  GPUCommandBufferVk           *presentNative;
  GPUFrameSyncVk               *frameSync;
  VkSemaphore                   renderFinished;
  VkFence                       submitFence;
  GPUSemaphoreVk               *waitSemaphore;
  GPUSemaphoreVk               *signalSemaphore;
  GPUResult                     flushResult;
  VkResult                      result;
  VkResult                      presentResult;
  uint64_t                      serial;
  uint32_t                      waitCount;
  uint32_t                      signalCount;
  bool                          frameFenceReset;

  serial = 0u;
  queue  = queueHandle ? queueHandle->_priv : NULL;
  device = queueHandle && queueHandle->_device
             ? queueHandle->_device->_priv
             : NULL;

  if (!queue || !device || !device->timelineSemaphore || !info
      || info->commandBufferCount == 0u
      || info->commandBufferCount > VK_SUBMIT_STACK_COUNT
      || info->waitCount > VK_SUBMIT_STACK_COUNT
      || info->signalCount > VK_SUBMIT_STACK_COUNT) {
    return GPU_ERROR_UNSUPPORTED;
  }

  swapchain     = NULL;
  presentNative = NULL;

  for (uint32_t i = 0u; i < info->commandBufferCount; i++) {
    natives[i] = info->ppCommandBuffers[i]
                   ? info->ppCommandBuffers[i]->_priv
                   : NULL;

    if (!natives[i] || natives[i]->owner != queue || !natives[i]->command) {
      vk__finishCommandBuffers(info->commandBufferCount,
                               info->ppCommandBuffers,
                               true,
                               GPU_ERROR_BACKEND_FAILURE);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (natives[i]->presentSwapchain) {
      if (swapchain) {
        vk__finishCommandBuffers(info->commandBufferCount,
                                 info->ppCommandBuffers,
                                 true,
                                 GPU_ERROR_INVALID_ARGUMENT);
        return GPU_ERROR_INVALID_ARGUMENT;
      }

      swapchain     = natives[i]->presentSwapchain;
      presentNative = natives[i];
    }

    commands[i] = natives[i]->command;
  }

  if (vk_gpuRefused()) {
    vk__settleSignals(device, info);
    return vk__refuseCommandBuffers(info->commandBufferCount, info->ppCommandBuffers, "advanced queue submit");
  }

  flushResult = vk__flushTransfers(queueHandle, false);

  if (flushResult != GPU_OK) {
    vk__finishCommandBuffers(info->commandBufferCount,
                             info->ppCommandBuffers,
                             true,
                             flushResult);
    return flushResult;
  }

  frameSync       = NULL;
  renderFinished  = VK_NULL_HANDLE;
  submitFence     = natives[info->commandBufferCount - 1u]->fence;
  frameFenceReset = false;

  if (swapchain) {
    if (!swapchain->frameActive || !swapchain->frameScheduled
        || presentNative->presentFrameIndex >= swapchain->imageCount
        || presentNative->presentImageIndex >= swapchain->imageCount) {
      vk__finishCommandBuffers(info->commandBufferCount,
                               info->ppCommandBuffers,
                               true,
                               GPU_ERROR_BACKEND_FAILURE);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    frameSync      = &swapchain->frameSync[presentNative->presentFrameIndex];
    submitFence    = frameSync->fence;
    renderFinished = swapchain->renderFinished[presentNative->presentImageIndex];

    if (!renderFinished) {
      vk__finishCommandBuffers(info->commandBufferCount,
                               info->ppCommandBuffers,
                               true,
                               GPU_ERROR_BACKEND_FAILURE);
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  waitCount = info->waitCount;

  for (uint32_t j = 0u; j < info->waitCount; j++) {
    waitSemaphore = info->pWaits[j].semaphore->_priv;

    if (!waitSemaphore || waitSemaphore->device != device->device || !waitSemaphore->semaphore) {
      vk__finishCommandBuffers(info->commandBufferCount,
                               info->ppCommandBuffers,
                               true,
                               GPU_ERROR_BACKEND_FAILURE);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    waits[j]      = waitSemaphore->semaphore;
    waitValues[j] = info->pWaits[j].value;
    waitStages[j] = vk_submitWaitStages(device, info->pWaits[j].waitStages);
  }

  if (frameSync) {
    waits[waitCount]      = frameSync->imageAvailable;
    waitValues[waitCount] = 0u;
    waitStages[waitCount] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    waitCount++;
  }

  signalCount = info->signalCount;

  for (uint32_t k = 0u; k < info->signalCount; k++) {
    signalSemaphore = info->pSignals[k].semaphore->_priv;

    if (!signalSemaphore || signalSemaphore->device != device->device || !signalSemaphore->semaphore) {
      vk__finishCommandBuffers(info->commandBufferCount,
                               info->ppCommandBuffers,
                               true,
                               GPU_ERROR_BACKEND_FAILURE);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    signals[k]      = signalSemaphore->semaphore;
    signalValues[k] = info->pSignals[k].value;
  }

  if (frameSync) {
    signals[signalCount]      = renderFinished;
    signalValues[signalCount] = 0u;
    signalCount++;
  }

  result = VK_SUCCESS;

  for (uint32_t m = 0u; m < info->commandBufferCount; m++) {
    vk__endRecording(natives[m]);
    result = vkEndCommandBuffer(commands[m]);

    if (result != VK_SUCCESS) {
      break;
    }
  }

  if (result == VK_SUCCESS) {
    result          = vkResetFences(device->device, 1u, &submitFence);
    frameFenceReset = result == VK_SUCCESS && frameSync != NULL;
  }

  if (result == VK_SUCCESS) {
    timelineInfo.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    timelineInfo.waitSemaphoreValueCount   = waitCount;
    timelineInfo.pWaitSemaphoreValues      = waitValues;
    timelineInfo.signalSemaphoreValueCount = signalCount;
    timelineInfo.pSignalSemaphoreValues    = signalValues;

    submitInfo.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.pNext                = &timelineInfo;
    submitInfo.waitSemaphoreCount   = waitCount;
    submitInfo.pWaitSemaphores      = waits;
    submitInfo.pWaitDstStageMask    = waitStages;
    submitInfo.commandBufferCount   = info->commandBufferCount;
    submitInfo.pCommandBuffers      = commands;
    submitInfo.signalSemaphoreCount = signalCount;
    submitInfo.pSignalSemaphores    = signals;
    result                          = vk__queueSubmit(queue, &submitInfo, submitFence, &serial);
  }

  if (result != VK_SUCCESS) {
    if (frameFenceReset) {
      (void)vk_restoreFrameFence(swapchain, frameSync);
    }

    vk__reportQueueError(info->ppCommandBuffers[0],
                         "advanced queue submit",
                         result);
    vk__finishCommandBuffers(info->commandBufferCount,
                             info->ppCommandBuffers,
                             true,
                             vk__queueResult(result));
    return vk__queueResult(result);
  }

  for (uint32_t n = 0u; n < info->commandBufferCount; n++) {
    vk_submitGraphInitializations(natives[n]);
  }

  if (swapchain) {
    swapchain->frameSubmitted = true;
    presentResult             = vk__queuePresent(queue, swapchain, renderFinished, presentNative->presentImageIndex,
                                                 presentNative);

    if (presentResult != VK_SUCCESS && presentResult != VK_SUBOPTIMAL_KHR) {
      vk__reportQueueError(info->ppCommandBuffers[0],
                           "advanced present",
                           presentResult);
    }

  } else {
    presentResult = VK_SUCCESS;
  }

  vk__queueLock(queue);

  for (uint32_t q = 0u; q < info->commandBufferCount; q++) {
    natives[q]->submitFence    = submitFence;
    natives[q]->serial         = serial;
    natives[q]->completionSync = frameSync;
    natives[q]->pendingNext    = NULL;

    if (queue->pendingTail) {
      queue->pendingTail->pendingNext = natives[q];
    } else {
      queue->pendingHead = natives[q];
    }

    queue->pendingTail = natives[q];
  }

  queue->inFlightCount += info->commandBufferCount;

  if (frameSync) {
    frameSync->pendingCommandCount += info->commandBufferCount;
    swapchain->inFlightCommandCount++;
  }

  vk__queueSignal(queue);
  vk__queueUnlock(queue);

  return presentResult == VK_SUCCESS || presentResult == VK_SUBOPTIMAL_KHR
           ? GPU_OK
           : GPU_ERROR_BACKEND_FAILURE;
}

GPU_HIDE
bool
vk_waitFrameCompletion(GPUFrameSyncVk *sync) {
  GPUQueueVk *queue;
  bool        completed;

  queue = sync && sync->swapchain ? sync->swapchain->queue : NULL;

  if (!queue) {
    return false;
  }

  vk__queueLock(queue);

  while (!queue->stopping && sync->pendingCommandCount > 0u) {
    vk__queueWait(queue);
  }

  completed = sync->pendingCommandCount == 0u;
  vk__queueUnlock(queue);

  return completed;
}

/* without waiting: the slot's command buffers all retired */
GPU_HIDE
bool
vk_frameCompletionDone(GPUFrameSyncVk *sync) {
  GPUQueueVk *queue;
  bool        completed;

  queue = sync && sync->swapchain ? sync->swapchain->queue : NULL;

  if (!queue) {
    return false;
  }

  vk__queueLock(queue);
  completed = sync->pendingCommandCount == 0u;
  vk__queueUnlock(queue);

  return completed;
}

/* a queue's work in flight waited for, nothing submitted: from the background
 * (vk_gpuRefused) an open transfer batch stays open */
GPU_HIDE
void
vk_waitQueueInFlight(GPUQueue *queue) {
  GPUQueueVk *native;
  uint32_t    slot;

  if (!queue || !(native = queue->_priv))
    return;

  vk__transferLock(native);
  for (slot = 0u; slot < GPU_VK_TRANSFER_SLOT_COUNT; slot++)
    (void)vk__waitTransfer(queue, &native->transferSlots[slot], false);
  vk__transferUnlock(native);

  vk__waitQueueIdle(native);
}

GPU_HIDE
void
vk_waitSwapchainIdle(GPUSwapchainVk *swapchain) {
  GPUQueueVk *queue;

  queue = swapchain ? swapchain->queue : NULL;

  if (!queue) {
    return;
  }

  vk__queueLock(queue);

  while (swapchain->inFlightCommandCount > 0u) {
    vk__queueWait(queue);
  }

  vk__queueUnlock(queue);
}

GPU_HIDE
GPUResult
vk_waitDeviceIdle(GPUDevice *__restrict device) {
  GPUDeviceVk *deviceVk;
  GPUQueue    *queue;
  GPUQueueVk  *nativeQueue;
  GPUResult    flushResult;
  VkResult     result;
  uint32_t     i;
  GPUResult    queueResult;
  uint64_t     before;
  uint64_t     submitted;
  uint32_t     j;
  uint32_t     slot;

  deviceVk = device ? device->_priv : NULL;

  if (!deviceVk || !deviceVk->device) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  flushResult = GPU_OK;

  for (i = 0u; i < deviceVk->nCreatedQueues; i++) {
    queue = deviceVk->createdQueues[i];

    if (!queue) {
      continue;
    }

    queueResult = vk__flushTransfers(queue, false);

    if (flushResult == GPU_OK && queueResult != GPU_OK) {
      flushResult = queueResult;
    }
  }

  /* vkDeviceWaitIdle would wait for what a lost queue abandoned, maybe for
   * good: then each queue's own work instead. So too from the background,
   * where MoltenVK's commits a command buffer the system refuses */
  for (i = 0u; i < deviceVk->nCreatedQueues; i++) {
    if (deviceVk->createdQueues[i] && vk__queueLost(deviceVk->createdQueues[i]->_priv))
      break;
  }

  if (i < deviceVk->nCreatedQueues) {
    for (j = 0u; j < deviceVk->nCreatedQueues; j++) {
      if (deviceVk->createdQueues[j])
        (void)vk_waitCommandQueueIdle(deviceVk->createdQueues[j]);
    }

    return GPU_ERROR_DEVICE_LOST;
  }

  if (vk_gpuRefused()) {
    for (j = 0u; j < deviceVk->nCreatedQueues; j++)
      vk_waitQueueInFlight(deviceVk->createdQueues[j]);

    return flushResult;
  }

  before = gpuRetireLoad(&deviceVk->retire.serial);
  result = vkDeviceWaitIdle(deviceVk->device);

  for (j = 0u; j < deviceVk->nCreatedQueues; j++) {
    nativeQueue = deviceVk->createdQueues[j] ?
      deviceVk->createdQueues[j]->_priv : NULL;

    if (nativeQueue) {
      if (result == VK_SUCCESS) {
        for (slot = 0u; slot < GPU_VK_TRANSFER_SLOT_COUNT; slot++) {
          nativeQueue->transferSlots[slot].pending = false;
        }

        /* what was submitted before the wait finished (and objects
         * destroyed meanwhile go, before the pool is trimmed below) */
        submitted = gpuRetireLoad(&nativeQueue->queue->_retire.submitted);
        vk_queueDone(deviceVk, nativeQueue, submitted < before ? submitted : before);
      }

      vk__waitQueueIdle(nativeQueue);
    }
  }

  if (flushResult != GPU_OK) {
    return flushResult;
  }

  if (result == VK_SUCCESS) {
    /* idle: pooled memory blocks nothing lives in go back */
    vk_trimResourcePool(deviceVk, true);
    return GPU_OK;
  }

  if (result == VK_ERROR_OUT_OF_HOST_MEMORY
      || result == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  return GPU_ERROR_BACKEND_FAILURE;
}

/* a slot with no upload in flight (none, or one the GPU has finished), looked for without waiting, the first ones
 * first; with every one in flight, the next in turn (its upload waited for) */
static GPUTransferSlotVk*
vk__freeTransferSlot(GPUQueueVk *native, GPUDeviceVk *device) {
  GPUTransferSlotVk *slot;
  uint32_t           i;

  for (i = 0u; i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
    slot = &native->transferSlots[i];
    if (!slot->pending || (slot->fence && vkGetFenceStatus(device->device, slot->fence) == VK_SUCCESS)) {
      return slot;
    }
  }

  return &native->transferSlots[native->nextTransferSlot];
}

/* large staging the GPU is done with goes back: upload slots whose copies
 * finished, and the readback staging (each readback waits for its copy) */
static void
vk__trimTransferStaging(GPUQueue *queue, GPUQueueVk *native, GPUDeviceVk *device) {
  GPUTransferSlotVk *slot;
  uint32_t           i;

  for (i = 0u; i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
    slot = &native->transferSlots[i];

    if (!slot->uploadStaging || slot->uploadCapacity <= VK_TRANSFER_STAGING_KEEP
        || (native->transferOpen && native->activeTransferSlot == i))
      continue;

    if (slot->pending) {
      if (!slot->fence || vkGetFenceStatus(device->device, slot->fence) != VK_SUCCESS)
        continue;
      (void)vk__waitTransfer(queue, slot, false);
    }

    vk_releaseBuffer(slot->uploadStaging);
    slot->uploadStaging  = NULL;
    slot->uploadCapacity = 0u;
    slot->uploadUsed     = 0u;
  }

  if (native->readbackStaging && native->readbackCapacity > VK_TRANSFER_STAGING_KEEP
      && !(native->transferOpen && !native->transferUpload)) {
    vk_releaseBuffer(native->readbackStaging);
    native->readbackStaging  = NULL;
    native->readbackCapacity = 0u;
  }
}

/* GPUTrimDevice: upload staging the GPU is done with given back, every
 * slot's but the open batch's (the next batch on a slot makes it again).
 * Only where no batch begins or ends meanwhile, so it never waits; none on
 * a lost queue (the GPU may still hold what it was given). The readback
 * staging stays: a read copies out of it after its batch ends (WaitIdle
 * trims it past its keep size) */
GPU_HIDE
void
vk_trimTransfers(GPUQueue *queue) {
  GPUQueueVk        *native;
  GPUDeviceVk       *device;
  GPUTransferSlotVk *slot;
  uint32_t           i;

  native = queue ? queue->_priv : NULL;
  device = queue && queue->_device ? queue->_device->_priv : NULL;

  if (!native || !device || !device->device || vk__queueLost(native) || !vk__transferTryLock(native))
    return;

  for (i = 0u; i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
    slot = &native->transferSlots[i];

    if (!slot->uploadStaging || (native->transferOpen && native->activeTransferSlot == i)
        || (slot->pending && (!slot->fence || vkGetFenceStatus(device->device, slot->fence) != VK_SUCCESS)))
      continue;

    vk_releaseBuffer(slot->uploadStaging);
    slot->uploadStaging  = NULL;
    slot->uploadCapacity = 0u;
    slot->uploadUsed     = 0u;
  }

  vk__transferUnlock(native);
}

/* GPUTrimDevice: what idle pooled command buffers keep for their next
 * recording given back, each one's own command pool reset with its memory
 * (VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT; the next use resets the
 * buffer anyway). They're off the pool meanwhile (one wanted then is made
 * anew) */
GPU_HIDE
void
vk_trimCommandBuffers(GPUQueue *queue) {
  GPUQueueVk         *queueVk;
  GPUDeviceVk        *deviceVk;
  GPUCommandBufferVk *idle, *native, *last;
#ifdef __APPLE__
  GPUTransferChunkVk *chunk, *next;
#endif

  queueVk  = queue ? queue->_priv : NULL;
  deviceVk = queue && queue->_device ? queue->_device->_priv : NULL;

  if (!queueVk || !deviceVk || !deviceVk->device || !queueVk->workerStarted)
    return;

  vk__queueLock(queueVk);
  idle                  = queueVk->freeCommands;
  queueVk->freeCommands = NULL;
  vk__queueUnlock(queueVk);

  if (!idle)
    return;

  for (native = last = idle; native; native = native->poolNext) {
    last = native;
    if (native->pool)
      (void)vkResetCommandPool(deviceVk->device, native->pool, VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT);
#ifdef __APPLE__
    if (native->transferChunks) {
      for (chunk = native->transferChunks->next; chunk; chunk = next) {
        next = chunk->next;
        GPUDestroyBuffer(chunk->buffer);
        free(chunk);
      }
      native->transferChunks->next = NULL;
    }
#endif
  }

  vk__queueLock(queueVk);
  last->poolNext        = queueVk->freeCommands;
  queueVk->freeCommands = idle;
  vk__queueUnlock(queueVk);
}

GPU_HIDE
GPUResult
vk_beginTransfer(GPUQueue        *queue,
                 bool             upload,
                 uint64_t         sizeBytes,
                 uint64_t         minimumCapacity,
                 VkCommandBuffer *outCommand,
                 GPUBuffer      **outStaging,
                 uint64_t        *outOffset) {
  VkCommandBufferBeginInfo beginInfo = {0};
  GPUQueueVk              *native;
  GPUDeviceVk             *device;
  GPUTransferSlotVk       *slot;
  uint64_t                 offset;
  GPUResult                result;

  if (!queue || !queue->_device || !outCommand || !outStaging || !outOffset
      || sizeBytes == 0u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outCommand = VK_NULL_HANDLE;
  *outStaging = NULL;
  *outOffset  = 0u;
  native      = queue->_priv;
  device      = queue->_device->_priv;

  if (!native || !device || !device->device || !native->queRaw) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (vk__queueLost(native)) {
    return GPU_ERROR_DEVICE_LOST;
  }

  if (sizeBytes > VK_TRANSFER_STAGING_KEEP)
    native->transfersSinceLarge = 0u;

  if (native->transferOpen) {
    if (!native->transferUpload) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    if (upload) {
      slot = &native->transferSlots[native->activeTransferSlot];

      if (slot->uploadCapacity >= minimumCapacity
          && slot->uploadUsed <=
          UINT64_MAX - (VK_TRANSFER_OFFSET_ALIGNMENT - 1u)) {
        offset = (slot->uploadUsed + VK_TRANSFER_OFFSET_ALIGNMENT - 1u) &
                 ~(uint64_t)(VK_TRANSFER_OFFSET_ALIGNMENT - 1u);

        if (offset <= slot->uploadCapacity
            && sizeBytes <= slot->uploadCapacity - offset) {
          slot->uploadUsed = offset + sizeBytes;
          *outCommand      = slot->command;
          *outStaging      = slot->uploadStaging;
          *outOffset       = offset;

          return GPU_OK;
        }
      }
    }

    result = vk__flushTransfers(queue, false);

    if (result != GPU_OK) {
      return result;
    }
  }

  vk__transferLock(native);
  slot   = vk__freeTransferSlot(native, device);
  result = vk__waitTransfer(queue, slot, true);

  if (result != GPU_OK) {
    vk__transferUnlock(native);
    return result;
  }

  /* a batch: past VK_TRANSFER_LARGE_IDLE without large staging, the large
   * staging left goes, this slot's too (done with: it's set up small below) */
  if (sizeBytes <= VK_TRANSFER_STAGING_KEEP && native->transfersSinceLarge < VK_TRANSFER_LARGE_IDLE)
    native->transfersSinceLarge++;
  if (native->transfersSinceLarge >= VK_TRANSFER_LARGE_IDLE)
    vk__trimTransferStaging(queue, native, device);

  if (!vk__ensureTransferContext(native, device, slot)
      || !vk__ensureTransferBuffer(native,
                                   slot,
                                   upload,
                                   sizeBytes,
                                   minimumCapacity)) {
    vk__transferUnlock(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (vkResetCommandBuffer(slot->command, 0u) != VK_SUCCESS) {
    vk__transferUnlock(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

  if (vkBeginCommandBuffer(slot->command, &beginInfo) != VK_SUCCESS) {
    vk__transferUnlock(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  /* the batch's serial now: what is destroyed while it records waits for it */
  gpuRetireOpenBatch(&device->retire, queue, &slot->serial, &slot->givenBefore);
  native->activeTransferSlot = (uint32_t)(slot - native->transferSlots);
  native->transferOpen       = true;
  native->transferUpload     = upload;
  slot->uploadUsed           = upload ? sizeBytes : 0u;
  *outCommand                = slot->command;
  *outStaging                = upload ? slot->uploadStaging
                                      : native->readbackStaging;
  *outOffset                 = 0u;
  vk__transferUnlock(native);

  return GPU_OK;
}

GPU_HIDE
GPUResult
vk_flushTransfers(GPUQueue *queue) {
  return vk__flushTransfers(queue, false);
}

GPU_HIDE
GPUResult
vk_waitCommandQueueIdle(GPUQueue *queue) {
  GPUQueueVk *native;
  GPUResult   result;

  native = queue ? queue->_priv : NULL;

  if (!native) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  result = vk__flushTransfers(queue, true);

  if (result != GPU_OK && result != GPU_ERROR_DEVICE_LOST) {
    return result;
  }

  /* a lost queue's in-flight work was let go: this returns */
  vk__waitQueueIdle(native);
  if (vk__queueLost(native))
    return GPU_ERROR_DEVICE_LOST;
  if (native->transfersSinceLarge >= VK_TRANSFER_LARGE_IDLE && queue->_device && queue->_device->_priv) {
    vk__transferLock(native);
    vk__trimTransferStaging(queue, native, queue->_device->_priv);
    vk__transferUnlock(native);
  }

  return GPU_OK;
}

GPU_HIDE
GPUResult
vk_submitTransfer(GPUQueue *queue, bool wait) {
  GPUQueueVk *native;

  native = queue ? queue->_priv : NULL;

  if (!native || !native->transferOpen) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!wait && native->transferUpload) {
    return GPU_OK;
  }

  return vk__flushTransfers(queue, wait);
}

static void
vk__abortTransfer(GPUQueue *queue) {
  GPUQueueVk        *native;
  GPUTransferSlotVk *slot;

  native = queue ? queue->_priv : NULL;
  slot   = native && native->activeTransferSlot < GPU_VK_TRANSFER_SLOT_COUNT
           ? &native->transferSlots[native->activeTransferSlot]
           : NULL;

  if (!native || !slot || !native->transferOpen || !slot->command) {
    return;
  }

  (void)vkEndCommandBuffer(slot->command);
  vk__dropTransferSerial(native, slot);
  slot->uploadUsed       = 0u;
  native->transferOpen   = false;
  native->transferUpload = false;
}

GPU_HIDE
void
vk_abortTransfer(GPUQueue *queue) {
  GPUQueueVk *native;

  if (!queue || !(native = queue->_priv))
    return;

  vk__transferLock(native);
  vk__abortTransfer(queue);
  vk__transferUnlock(native);
}

GPU_HIDE
GPUQueue*
vk_createCommandQueue(GPUDevice       *device,
                      uint32_t         familyIndex,
                      uint32_t         queueIndex,
                      GPUQueueFlagBits bits) {
  VkCommandPoolCreateInfo poolInfo = {0};
  GPUQueue               *queue;
  GPUQueueVk             *native;
  GPUDeviceVk            *deviceVk;
  GPUAdapterVk           *adapterVk;

  if (!device || !device->_priv || bits == 0u) {
    return NULL;
  }

  queue  = calloc(1, sizeof(*queue));
  native = calloc(1, sizeof(*native));

  if (!queue || !native) {
    free(native);
    free(queue);
    return NULL;
  }

  deviceVk  = device->_priv;
  adapterVk = device->adapter ? device->adapter->_priv : NULL;

  queue->_priv   = native;
  queue->_device = device;
  queue->bits    = bits;

  native->queue              = queue;
  native->familyIndex        = familyIndex;
  native->queueIndex         = queueIndex;
  native->timestampValidBits = 0u;
  native->timestampPeriodNs  = 0.0;

  if (adapterVk && familyIndex < adapterVk->nQueFamilies) {
    native->timestampValidBits = adapterVk->queueFamilyProps[familyIndex].timestampValidBits;
    native->timestampPeriodNs  = (double)adapterVk->props.limits.timestampPeriod;
  }

  vkGetDeviceQueue(deviceVk->device, familyIndex, queueIndex, &native->queRaw);

  if (!native->queRaw) {
    free(native);
    free(queue);
    return NULL;
  }

  poolInfo.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  poolInfo.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                              VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  poolInfo.queueFamilyIndex = familyIndex;

  if (vkCreateCommandPool(deviceVk->device,
                          &poolInfo,
                          NULL,
                          &native->commandPool) != VK_SUCCESS
      || !vk__startWorker(native)) {
    if (native->commandPool) {
      vkDestroyCommandPool(deviceVk->device, native->commandPool, NULL);
    }

    free(native);
    free(queue);
    return NULL;
  }

  return queue;
}

GPU_HIDE
void
vk_destroyCommandQueue(GPUQueue *queue) {
  GPUCommandBufferVk *command;
  GPUCommandBufferVk *next;
  GPUQueueVk         *native;
  GPUDeviceVk        *deviceVk;
#ifdef __APPLE__
  GPUTransferChunkVk *chunk;
#endif
  GPUTransferSlotVk  *transfer;

  if (!queue) {
    return;
  }

  native   = queue->_priv;
  deviceVk = queue->_device ? queue->_device->_priv : NULL;

  if (native) {
    vk__stopWorker(native);

    if (vk__flushTransfers(queue, true) != GPU_OK) {
      vk_abortTransfer(queue);
    }

    for (uint32_t slot = 0u; slot < GPU_VK_TRANSFER_SLOT_COUNT; slot++) {
      (void)vk__waitTransfer(queue, &native->transferSlots[slot], false);
    }

    command = native->commands;

    while (command) {
      next = command->next;
      vk_resetGraphInitializations(command);
      vk_destroyGraphInputScratch(command);
#ifdef __APPLE__
      while (command->transferChunks) {
        chunk                   = command->transferChunks;
        command->transferChunks = chunk->next;
        GPUDestroyBuffer(chunk->buffer);
        free(chunk);
      }
#endif
      if (deviceVk && command->fence) {
        vkDestroyFence(deviceVk->device, command->fence, NULL);
      }

      if (deviceVk && command->pool) {
        vkDestroyCommandPool(deviceVk->device, command->pool, NULL);
      }

      if (deviceVk && command->frameTimeQueries) {
        vkDestroyQueryPool(deviceVk->device,
                           command->frameTimeQueries,
                           NULL);
      }

      free(command);
      command = next;
    }

    for (uint32_t i = 0u; i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
      transfer = &native->transferSlots[i];

      if (deviceVk && transfer->fence) {
        vkDestroyFence(deviceVk->device, transfer->fence, NULL);
      }

      vk_releaseBuffer(transfer->uploadStaging);
    }

    vk_releaseBuffer(native->readbackStaging);

    if (deviceVk && native->commandPool) {
      vkDestroyCommandPool(deviceVk->device, native->commandPool, NULL);
    }

    free(native);
  }

  free(queue);
}

GPU_HIDE
GPUQueue*
vk_getCommandQueue(GPUDevice *device, GPUQueueFlagBits bits, uint32_t index) {
  GPUQueue    *queue;
  GPUDeviceVk *deviceVk;
  uint32_t     matchIndex;
  uint32_t     i;

  deviceVk   = device->_priv;
  matchIndex = 0;

  for (i = 0; i < deviceVk->nCreatedQueues; i++) {
    queue = deviceVk->createdQueues[i];

    if (queue && (queue->bits & bits) == bits) {
      if (matchIndex == index) {
        return queue;
      }

      matchIndex++;
    }
  }

  return NULL;
}

GPU_HIDE
GPUResult
vk_getTimestampPeriod(GPUQueue *queue,
                      double   *outNanosecondsPerTick) {
  GPUQueueVk *native;

  native = queue ? queue->_priv : NULL;

  if (!native || native->timestampValidBits == 0u
      || !(native->timestampPeriodNs > 0.0)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  *outNanosecondsPerTick = native->timestampPeriodNs;

  return GPU_OK;
}

GPU_HIDE
GPUQueue*
vk_newCommandQueue(GPUDevice *__restrict device) {
  return vk_getCommandQueue(device,
                            GPU_QUEUE_GRAPHICS_BIT | GPU_QUEUE_COMPUTE_BIT,
                            0);
}

GPU_HIDE
bool
vk_reserveCommandBuffers(GPUQueue *queue, uint32_t minimumCount) {
  GPUCommandBufferVk *native;
  GPUQueueVk         *queueVk;
  uint32_t            commandCount;

  queueVk = queue ? queue->_priv : NULL;

  if (!queueVk) {
    return false;
  }

  vk__queueLock(queueVk);
  commandCount = queueVk->commandCount;
  vk__queueUnlock(queueVk);

  while (commandCount < minimumCount) {
    if (!(native = vk__createCommandBufferState(queue))) {
      return false;
    }

    vk__recycleCommandBuffer(&native->commandBuffer);
    commandCount++;
  }

  return true;
}

GPU_HIDE
GPUCommandBuffer*
vk_newCommandBuffer(GPUQueue         *__restrict queue,
                    const char       *__restrict label,
                    void             *__restrict sender,
                    GPUCommandBufferCompletionFn oncomplete) {
  VkCommandBufferBeginInfo beginInfo = {0};
  GPUCommandBufferVk      *native;
  GPUCommandBuffer        *cmdb;

  if (!queue || !queue->_priv || !queue->_device) {
    return NULL;
  }

  if (!(native = vk__takeCommandBufferState(queue))) {
    return NULL;
  }

  vk_resetGraphInitializations(native);
  cmdb = &native->commandBuffer;
  memset(cmdb, 0, sizeof(*cmdb));
  native->presentSwapchain     = NULL;
  native->completionSync       = NULL;
  native->submitFence          = native->fence;
  native->presentImageIndex    = 0u;
  native->presentFrameIndex    = 0u;
  native->frameTimeActive      = false;
  native->endMarked            = false;
  native->copyDebugLabelActive = false;
  native->hostReads            = false;
  cmdb->_priv                  = native;
  cmdb->_queue                 = queue;

  if (vkResetCommandBuffer(native->command, 0u) != VK_SUCCESS) {
    vk__recycleCommandBuffer(cmdb);
    return NULL;
  }

  beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

  if (vkBeginCommandBuffer(native->command, &beginInfo) != VK_SUCCESS) {
    vk__recycleCommandBuffer(cmdb);
    return NULL;
  }

  native->frameTimeActive = vk__beginQueries(native);

  vk_setDebugName(queue->_device,
                  VK_OBJECT_TYPE_COMMAND_BUFFER,
                  (uint64_t)(uintptr_t)native->command,
                  label);

  cmdb->_onCompleteSender = sender;
  cmdb->_onComplete       = oncomplete;

  return cmdb;
}

GPU_HIDE
void
vk_commandBufferOnComplete(GPUCommandBuffer *__restrict cmdb,
                           void             *__restrict sender,
                           GPUCommandBufferCompletionFn oncomplete) {
  if (!cmdb || cmdb->_submitted) {
    return;
  }

  cmdb->_onCompleteSender = sender;
  cmdb->_onComplete       = oncomplete;
}

GPU_HIDE
GPUResult
vk_discardCommandBuffer(GPUCommandBuffer *__restrict cmdb) {
  GPUCommandBufferVk *native;
  GPUSwapchainVk     *swapchain;
  VkResult            result;

  native = cmdb ? cmdb->_priv : NULL;

  if (!native || !native->command) {
    discardCommandBufferState(cmdb, NULL);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  swapchain = native->presentSwapchain;

  if (swapchain) {
    swapchain->frameScheduled = false;
  }

  native->presentSwapchain  = NULL;
  native->presentImageIndex = 0u;
  native->presentFrameIndex = 0u;
  native->frameTimeActive   = false;
  native->endMarked         = false;
  native->hostReads         = false;
  vk_resetGraphInitializations(native);

  result = vkResetCommandBuffer(native->command, 0u);

  if (result != VK_SUCCESS) {
    vk__reportQueueError(cmdb, "command buffer discard", result);
    discardCommandBufferState(cmdb, NULL);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  discardCommandBufferState(cmdb, vk__recycleCommandBuffer);

  return GPU_OK;
}

GPU_HIDE
GPUResult
vk_commitCommandBuffer(GPUCommandBuffer *__restrict cmdb) {
  VkSubmitInfo         submitInfo = {0};
  GPUCommandBufferVk  *native;
  GPUQueueVk          *queue;
  GPUDeviceVk         *deviceVk;
  GPUSwapchainVk      *swapchain;
  GPUFrameSyncVk      *frameSync;
  VkSemaphore          renderFinished;
  VkFence              submitFence;
  VkPipelineStageFlags waitStage;
  VkResult             result;
  VkResult             presentResult;
  GPUResult            commitResult;
  uint64_t             serial;
  bool                 frameFenceReset;

  serial   = 0u;
  native   = cmdb ? cmdb->_priv : NULL;
  queue    = native ? native->owner : NULL;
  deviceVk = cmdb && cmdb->_queue && cmdb->_queue->_device ?
    cmdb->_queue->_device->_priv : NULL;

  if (!native || !queue || !deviceVk) {
    finishCommandBuffer(cmdb, vk__recycleCommandBuffer, GPU_ERROR_BACKEND_FAILURE);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (vk_gpuRefused()) {
    vk__reportQueueError(cmdb, "queue submit", VK_ERROR_NOT_PERMITTED_EXT);
    finishCommandBuffer(cmdb, vk__recycleCommandBuffer, GPU_ERROR_BACKEND_FAILURE);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  commitResult = vk__flushTransfers(queue->queue, false);

  if (commitResult != GPU_OK) {
    finishCommandBuffer(cmdb, vk__recycleCommandBuffer, commitResult);
    return commitResult;
  }

  swapchain       = native->presentSwapchain;
  frameSync       = NULL;
  renderFinished  = VK_NULL_HANDLE;
  submitFence     = native->fence;
  waitStage       = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  frameFenceReset = false;

  if (swapchain) {
    if (!swapchain->frameActive || !swapchain->frameScheduled
        || native->presentFrameIndex >= swapchain->imageCount
        || native->presentImageIndex >= swapchain->imageCount) {
      finishCommandBuffer(cmdb, vk__recycleCommandBuffer, GPU_ERROR_BACKEND_FAILURE);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    frameSync      = &swapchain->frameSync[native->presentFrameIndex];
    submitFence    = frameSync->fence;
    renderFinished = swapchain->renderFinished[native->presentImageIndex];

    if (!renderFinished) {
      finishCommandBuffer(cmdb, vk__recycleCommandBuffer, GPU_ERROR_BACKEND_FAILURE);
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  vk__endRecording(native);
  result = vkEndCommandBuffer(native->command);

  if (result == VK_SUCCESS) {
    result          = vkResetFences(deviceVk->device, 1u, &submitFence);
    frameFenceReset = result == VK_SUCCESS && frameSync != NULL;
  }

  if (result == VK_SUCCESS) {
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1u;
    submitInfo.pCommandBuffers    = &native->command;

    if (frameSync) {
      submitInfo.waitSemaphoreCount   = 1u;
      submitInfo.pWaitSemaphores      = &frameSync->imageAvailable;
      submitInfo.pWaitDstStageMask    = &waitStage;
      submitInfo.signalSemaphoreCount = 1u;
      submitInfo.pSignalSemaphores    = &renderFinished;
    }

    result = vk__queueSubmit(queue, &submitInfo, submitFence, &serial);
  }

  if (result != VK_SUCCESS) {
    if (frameFenceReset) {
      (void)vk_restoreFrameFence(swapchain, frameSync);
    }

    vk__reportQueueError(cmdb, "queue submit", result);
    finishCommandBuffer(cmdb, vk__recycleCommandBuffer, vk__queueResult(result));
    return vk__queueResult(result);
  }

  vk_submitGraphInitializations(native);

  commitResult        = GPU_OK;
  native->submitFence = submitFence;
  native->serial      = serial;

  if (swapchain) {
    swapchain->frameSubmitted = true;

    presentResult = vk__queuePresent(queue, swapchain, renderFinished, native->presentImageIndex, native);

    if (presentResult != VK_SUCCESS && presentResult != VK_SUBOPTIMAL_KHR) {
      vk__reportQueueError(cmdb, "present", presentResult);
      commitResult = GPU_ERROR_BACKEND_FAILURE;
    }
  }

  vk__queueLock(queue);
  queue->inFlightCount++;

  if (frameSync) {
    native->completionSync = frameSync;
    frameSync->pendingCommandCount++;
    swapchain->inFlightCommandCount++;
  }

  if (queue->pendingTail) {
    queue->pendingTail->pendingNext = native;
  } else {
    queue->pendingHead = native;
  }

  queue->pendingTail = native;
  vk__queueSignal(queue);
  vk__queueUnlock(queue);

  return commitResult;
}

GPU_HIDE
GPUResult
vk_submitCommandBuffers(GPUQueue                *__restrict queueHandle,
                        uint32_t                            count,
                        GPUCommandBuffer *const *__restrict buffers) {
  GPUCommandBufferVk *natives[VK_SUBMIT_STACK_COUNT];
  VkCommandBuffer     commands[VK_SUBMIT_STACK_COUNT];
  VkSubmitInfo        submitInfo = {0};
  GPUQueueVk         *queue;
  GPUDeviceVk        *device;
  VkFence             submitFence;
  GPUResult           flushResult;
  VkResult            result;
  uint64_t            serial;

  serial = 0u;
  queue  = queueHandle ? queueHandle->_priv : NULL;
  device = queueHandle && queueHandle->_device
             ? queueHandle->_device->_priv
             : NULL;

  if (!queue || !device || !buffers || count < 2u) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (count > VK_SUBMIT_STACK_COUNT) {
    return vk__commitCommandBuffers(count, buffers);
  }

  for (uint32_t i = 0u; i < count; i++) {
    natives[i] = buffers[i] ? buffers[i]->_priv : NULL;

    if (!natives[i] || natives[i]->owner != queue
        || !natives[i]->command || natives[i]->presentSwapchain) {
      return vk__commitCommandBuffers(count, buffers);
    }

    commands[i] = natives[i]->command;
  }

  if (vk_gpuRefused()) {
    return vk__refuseCommandBuffers(count, buffers, "queue batch submit");
  }

  flushResult = vk__flushTransfers(queueHandle, false);

  if (flushResult != GPU_OK) {
    vk__finishCommandBuffers(count, buffers, true, flushResult);
    return flushResult;
  }

  for (uint32_t j = 0u; j < count; j++) {
    vk__endRecording(natives[j]);
    result = vkEndCommandBuffer(commands[j]);

    if (result != VK_SUCCESS) {
      vk__reportQueueError(buffers[j], "command buffer end", result);
      vk__finishCommandBuffers(count, buffers, true, GPU_ERROR_BACKEND_FAILURE);
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  submitFence = natives[count - 1u]->fence;
  result      = vkResetFences(device->device, 1u, &submitFence);

  if (result == VK_SUCCESS) {
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = count;
    submitInfo.pCommandBuffers    = commands;
    result                        = vk__queueSubmit(queue, &submitInfo, submitFence, &serial);
  }

  if (result != VK_SUCCESS) {
    vk__reportQueueError(buffers[0], "queue batch submit", result);
    vk__finishCommandBuffers(count, buffers, true, vk__queueResult(result));
    return vk__queueResult(result);
  }

  for (uint32_t k = 0u; k < count; k++) {
    vk_submitGraphInitializations(natives[k]);
  }

  vk__queueLock(queue);

  for (uint32_t m = 0u; m < count; m++) {
    natives[m]->submitFence = submitFence;
    natives[m]->serial      = serial;
    natives[m]->pendingNext = NULL;

    if (queue->pendingTail) {
      queue->pendingTail->pendingNext = natives[m];
    } else {
      queue->pendingHead = natives[m];
    }

    queue->pendingTail = natives[m];
  }

  queue->inFlightCount += count;
  vk__queueSignal(queue);
  vk__queueUnlock(queue);

  return GPU_OK;
}

GPU_HIDE
bool
vk_queueIdle(GPUQueue *queue) {
  GPUQueueVk  *native;
  GPUDeviceVk *deviceVk;
  uint32_t     i;
  bool         idle;

  if (!queue || !(native = queue->_priv) || !queue->_device || !(deviceVk = queue->_device->_priv)
      || native->transferOpen)
    return false;

  vk__queueLock(native);
  idle = native->inFlightCount == 0u;
  vk__queueUnlock(native);

  for (i = 0u; idle && i < GPU_VK_TRANSFER_SLOT_COUNT; i++) {
    if (native->transferSlots[i].pending
        && vkGetFenceStatus(deviceVk->device, native->transferSlots[i].fence) != VK_SUCCESS)
      idle = false;
  }

  return idle;
}

GPU_HIDE
bool
vk_queueLostToHang(GPUQueue *queue) {
  return queue && queue->_priv && vk__queueLost(queue->_priv);
}

GPU_HIDE
void
vk_letQueueGo(GPUQueue *queue) {
  if (queue && queue->_priv)
    vk__stopWorker(queue->_priv);
}

/* GPUQueueWaitIdle: queue writes' transfers, then every command buffer GPU-C
 * tracks in flight (no vkQueueWaitIdle: other threads keep submitting) */

static GPUResult
vk_waitQueueIdle(GPUQueue *queue) {
  GPUQueueVk *native;
  GPUResult   result;

  if (!queue || !(native = queue->_priv)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  result = vk__flushTransfers(queue, true);
  vk__waitQueueIdle(native);

  return vk__queueLost(native) ? GPU_ERROR_DEVICE_LOST : result;
}

GPU_HIDE
void
vk_initCmdQue(GPUCommandQueueApi *apiQue) {
  apiQue->getCommandQueue         = vk_getCommandQueue;
  apiQue->getTimestampPeriod      = vk_getTimestampPeriod;
  apiQue->newCommandQueue         = vk_newCommandQueue;
  apiQue->newCommandBuffer        = vk_newCommandBuffer;
  apiQue->commandBufferOnComplete = vk_commandBufferOnComplete;
  apiQue->discard                 = vk_discardCommandBuffer;
  apiQue->commit                  = vk_commitCommandBuffer;
  apiQue->submit                  = vk_submitCommandBuffers;
  apiQue->createSemaphore         = vk_createSemaphore;
  apiQue->destroySemaphore        = vk_destroySemaphore;
  apiQue->submitEx                = vk_submitEx;
  apiQue->lock                    = vk_lockQueue;
  apiQue->unlock                  = vk_unlockQueue;
  apiQue->waitIdle                = vk_waitQueueIdle;
  apiQue->setHangLimit            = vk_setHangLimit;
}
