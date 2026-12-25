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

#include "../../common.h"
#include "../cmdqueue_internal.h"
#include "../frame_feedback_internal.h"
#include "../tile_internal.h"

#if !defined(_WIN32) && !defined(WIN32)
#  include <pthread.h>
#  include <time.h>
#endif

enum {
  GPU_SUBMIT_EX_MAX_COMMAND_BUFFERS = 64u,
  GPU_SUBMIT_EX_MAX_SEMAPHORES      = 64u
};

struct GPUFence {
#if defined(_WIN32) || defined(WIN32)
  CRITICAL_SECTION   lock;
  CONDITION_VARIABLE cond;
#else
  pthread_mutex_t mutex;
  pthread_cond_t  cond;
#endif
  GPUFenceObserver  *completion;
  GPUUploaderReadyFn ready;
  void              *readyUser;
  uint32_t          references;
  GPUResult         result; /* the signaled work's: GPUWaitFence returns it */
  bool              signaled;
};

/* waiters wake after the lock is let go: one woken under it would only sleep again for it. they may destroy the fence
 * as soon as they see it signaled, so this holds it until they are woken */
static void
gpu_signalFence(GPUFence *fence, GPUResult result) {
  GPUFenceObserver  *completion;
  GPUUploaderReadyFn ready;
  void             *user;

  if (!fence)
    return;

#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&fence->lock);
#else
  pthread_mutex_lock(&fence->mutex);
#endif

  completion        = fence->completion;
  fence->completion = NULL;
  ready             = fence->ready;
  user              = NULL;
  if (ready) {
    user             = fence->readyUser;
    fence->ready     = NULL;
    fence->readyUser = NULL;
  }
  fence->result   = result;
  fence->signaled = true;
  retainFence(fence);

#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(&fence->lock);
  WakeAllConditionVariable(&fence->cond);
#else
  pthread_mutex_unlock(&fence->mutex);
  pthread_cond_broadcast(&fence->cond);
#endif
  GPUDestroyFence(fence);

  if (completion)
    completion->ready(completion->user);
  if (ready)
    ready(user);
}

GPU_HIDE
GPUResult
observeFenceCompletion(GPUFence *fence, GPUFenceObserver *observer) {
  bool signaled, duplicate;

#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&fence->lock);
#else
  pthread_mutex_lock(&fence->mutex);
#endif

  signaled  = fence->signaled;
  duplicate = fence->completion != NULL;
  if (!signaled && !duplicate)
    fence->completion = observer;

#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(&fence->lock);
#else
  pthread_mutex_unlock(&fence->mutex);
#endif

  if (duplicate)
    return GPU_ERROR_INVALID_ARGUMENT;

  if (signaled)
    observer->ready(observer->user);
  return GPU_OK;
}

GPU_HIDE
GPUResult
observeFenceOnce(GPUFence *fence, GPUUploaderReadyFn callback, void *user) {
  bool ready, duplicate;

#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&fence->lock);
#else
  pthread_mutex_lock(&fence->mutex);
#endif

  ready     = fence->signaled;
  duplicate = fence->ready != NULL;
  if (!ready && !duplicate) {
    fence->ready     = callback;
    fence->readyUser = user;
  }

#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(&fence->lock);
#else
  pthread_mutex_unlock(&fence->mutex);
#endif

  if (duplicate)
    return GPU_ERROR_INVALID_ARGUMENT;

  if (ready)
    callback(user);

  return GPU_OK;
}

static void
resetFenceInternal(GPUFence *fence) {
  if (!fence) {
    return;
  }

#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&fence->lock);
  fence->signaled = false;
  fence->result   = GPU_OK;
  LeaveCriticalSection(&fence->lock);
#else
  pthread_mutex_lock(&fence->mutex);
  fence->signaled = false;
  fence->result   = GPU_OK;
  pthread_mutex_unlock(&fence->mutex);
#endif
}

#if !defined(_WIN32) && !defined(WIN32)
static void
timeoutFromNow(uint64_t timeoutNs, struct timespec *outTime) {
  uint64_t sec;
  uint64_t nsec;

  clock_gettime(CLOCK_REALTIME, outTime);

  sec  = timeoutNs / 1000000000ull;
  nsec = timeoutNs % 1000000000ull;

  outTime->tv_sec  += (time_t)sec;
  outTime->tv_nsec += (long)nsec;

  if (outTime->tv_nsec >= 1000000000l) {
    outTime->tv_sec++;
    outTime->tv_nsec -= 1000000000l;
  }
}
#endif

static GPUCommandBuffer*
gpu_newCommandBuffer(GPUQueue         *__restrict cmdq,
                     const char       *__restrict label,
                     void             *__restrict sender,
                     GPUCommandBufferCompletionFn oncomplete) {
  GPUApi           *api;
  GPUCommandBuffer *cmdb;

  if (!cmdq)
    return NULL;

  if (!(api = commandQueueApi(cmdq)))
    return NULL;

  if (!api->cmdque.newCommandBuffer)
    return NULL;

  label = deviceDebugLabel(cmdq->_device, label);
  cmdb  = api->cmdque.newCommandBuffer(cmdq, label, sender, oncomplete);

  if (cmdb) {
    cmdb->_queue = cmdq;
  }

  return cmdb;
}

static GPUResult
prepareQueueSubmit(GPUQueue                *cmdq,
                   uint32_t                 commandBufferCount,
                   GPUCommandBuffer *const *commandBuffers,
                   GPUFence                *fence,
                   GPUApi                 **outApi) {
  GPUApi           *api;
  GPUDevice        *device;
  GPUFence         *transientFence;
  GPUCommandBuffer *lastCmdb;
  GPUCommandBuffer *cmdb;
  GPUResult         result;
  uint32_t          transientFrameIndex;
  uint32_t          i;
  uint32_t          j;
  bool              transientFrameTagged;

  if (!cmdq || commandBufferCount == 0u || !commandBuffers || !outApi) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  device = commandQueueDevice(cmdq);

  if (!(api = commandQueueApi(cmdq)))
    return GPU_ERROR_BACKEND_FAILURE;

  if (!api->cmdque.commit)
    return GPU_ERROR_BACKEND_FAILURE;

  transientFence       = NULL;
  transientFrameIndex  = 0u;
  transientFrameTagged = false;

  for (i = 0; i < commandBufferCount; i++) {
    cmdb = commandBuffers[i];

    if (!cmdb || cmdb->_submitted || cmdb->_activeEncoder
        || cmdb->_pipelineStatsQuery || cmdb->_queue != cmdq) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    for (j = 0; j < i; j++) {
      if (commandBuffers[j] == cmdb) {
        return GPU_ERROR_INVALID_ARGUMENT;
      }
    }

    if (cmdb->_transientFrameTagged) {
      if (!device || !device->transientConfigured
          || !device->transientFrameFences
          || cmdb->_transientFrameIndex >= device->transientConfig.framesInFlight
          || (transientFrameTagged
              && transientFrameIndex != cmdb->_transientFrameIndex)) {
        return GPU_ERROR_INVALID_ARGUMENT;
      }

      transientFrameIndex  = cmdb->_transientFrameIndex;
      transientFrameTagged = true;
    }
  }

  if (device && device->transientConfigured) {
    if (!transientFrameTagged) {
      transientFrameIndex = device->transientFrameIndex;
    }

    result = deviceFlushTransientUploads(cmdq, transientFrameIndex);

    if (result != GPU_OK) {
      return result;
    }
  }

  lastCmdb = commandBuffers[commandBufferCount - 1u];

  if (transientFrameTagged) {
    if (!api->cmdque.commandBufferOnComplete) {
      return GPU_ERROR_UNSUPPORTED;
    }

    transientFence = device->transientFrameFences[transientFrameIndex];

    if (!transientFence || !GPUIsFenceSignaled(transientFence)) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }
  }

  if (fence) {
    if (!api->cmdque.commandBufferOnComplete) {
      return GPU_ERROR_UNSUPPORTED;
    }

    resetFenceInternal(fence);
    lastCmdb->_submitFence = fence;
  }

  if (transientFence) {
    GPUResetFence(transientFence);
    lastCmdb->_transientFence = transientFence;
  }

  for (i = 0; i < commandBufferCount; i++) {
    commandBuffers[i]->_submitted = true;
  }

  *outApi = api;

  return GPU_OK;
}

GPU_HIDE
void
finishCommandBuffer(GPUCommandBuffer         *cmdb,
                    GPUCommandBufferRecycleFn recycle,
                    GPUResult                 result) {
  GPUFrameFeedback            *feedback;
  GPUFence                    *fence;
  GPUFence                    *transientFence;
  void                        *sender;
  GPUCommandBufferCompletionFn onComplete;

  if (!cmdb) {
    return;
  }

  fence          = cmdb->_submitFence;
  feedback       = cmdb->_frameFeedback;
  transientFence = cmdb->_transientFence;
  sender         = cmdb->_onCompleteSender;
  onComplete     = cmdb->_onComplete;

  cmdb->_submitFence      = NULL;
  cmdb->_frameFeedback    = NULL;
  cmdb->_transientFence   = NULL;
  cmdb->_onCompleteSender = NULL;
  cmdb->_onComplete       = NULL;

  gpu_signalFence(transientFence, result);

  if (cmdb->_tileBlocks) {
    tileReleaseBlocks(cmdb);
  }

  if (feedback) {
    /* native completion publishes its result first; this covers submit failure. */
    frameFeedbackComplete(feedback, result != GPU_OK ? result : GPU_ERROR_BACKEND_FAILURE, 0.0, 0.0);
    frameFeedbackRelease(feedback);
  }

  if (onComplete) {
    onComplete(sender, cmdb);
  }

  if (recycle) {
    recycle(cmdb);
  }

  gpu_signalFence(fence, result);
}

GPU_HIDE
void
discardCommandBufferState(GPUCommandBuffer         *cmdb,
                          GPUCommandBufferRecycleFn recycle) {
  GPUFrameFeedback *feedback;

  if (!cmdb) {
    return;
  }

  cmdb->_submitFence      = NULL;
  cmdb->_transientFence   = NULL;
  cmdb->_onCompleteSender = NULL;
  cmdb->_onComplete       = NULL;

  if (cmdb->_tileBlocks) {
    tileReleaseBlocks(cmdb);
  }

  feedback            = cmdb->_frameFeedback;
  cmdb->_frameFeedback = NULL;
  if (feedback) {
    frameFeedbackDiscard(feedback);
    frameFeedbackRelease(feedback);
  }

  if (recycle) {
    recycle(cmdb);
  }
}

GPU_EXPORT
GPUQueue*
GPUGetCommandQueue(GPUDevice *__restrict device, GPUQueueFlagBits bits) {
  return GPUGetQueue(device, bits, 0);
}

GPU_EXPORT
GPUQueue*
GPUGetQueue(GPUDevice *__restrict device,
            GPUQueueFlagBits      bits,
            uint32_t              index) {
  GPUApi *api;

  if (!device || bits == 0) {
    return NULL;
  }

  if (!(api = deviceApi(device)))
    return NULL;

  if (!api->cmdque.getCommandQueue)
    return NULL;

  return api->cmdque.getCommandQueue(device, bits, index);
}

GPU_EXPORT
GPUResult
GPUAcquireCommandBuffer(GPUQueue          *__restrict cmdq,
                        const char        *__restrict label,
                        GPUCommandBuffer **__restrict outCmdb) {
  if (!outCmdb) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outCmdb = NULL;

  if (!cmdq) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outCmdb = gpu_newCommandBuffer(cmdq, label, NULL, NULL);

  return *outCmdb ? GPU_OK : GPU_ERROR_BACKEND_FAILURE;
}

GPU_EXPORT
GPUResult
GPUDiscardCommandBuffer(GPUCommandBuffer *__restrict cmdb) {
  GPUApi *api;

  if (!cmdb || cmdb->_submitted || cmdb->_activeEncoder
      || cmdb->_pipelineStatsQuery) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!(api = commandBufferApi(cmdb)) || !api->cmdque.discard) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  cmdb->_submitted = true;

  return api->cmdque.discard(cmdb);
}

GPU_EXPORT
void
GPUSetCommandBufferCompletionHandler(GPUCommandBuffer *__restrict cmdb,
                                     void             *__restrict sender,
                                     GPUCommandBufferCompletionFn oncomplete) {
  GPUApi *api;

  if (!cmdb || cmdb->_submitted)
    return;

  if (!(api = commandBufferApi(cmdb)))
    return;

  if (!api->cmdque.commandBufferOnComplete)
    return;

  api->cmdque.commandBufferOnComplete(cmdb, sender, oncomplete);
}

GPU_EXPORT
void
GPUCommit(GPUCommandBuffer *__restrict cmdb) {
  GPUQueueSubmitInfo submitInfo = {0};
  GPUCommandBuffer  *buffers[1];

  if (!cmdb || !cmdb->_queue || cmdb->_submitted)
    return;

  buffers[0] = cmdb;

  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.commandBufferCount = 1;
  submitInfo.ppCommandBuffers   = buffers;

  (void)GPUQueueSubmit(cmdb->_queue, &submitInfo);
}

GPU_EXPORT
GPUResult
GPUQueueSubmit(GPUQueue                 *__restrict cmdq,
               const GPUQueueSubmitInfo *__restrict info) {
  GPUApi    *api;
  GPUResult  result;
  GPUResult  commitResult;
  uint32_t   i;

  if (!cmdq || !info || info->commandBufferCount == 0u
      || !info->ppCommandBuffers) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.structSize != 0u
      && info->chain.structSize < sizeof(*info)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.pNext) {
    return GPU_ERROR_UNSUPPORTED;
  }

  result = prepareQueueSubmit(cmdq,
                              info->commandBufferCount,
                              info->ppCommandBuffers,
                              info->fence,
                              &api);

  if (result != GPU_OK) {
    return result;
  }

  if (info->commandBufferCount > 1u && api->cmdque.submit) {
    commandQueueLock(cmdq, api);
    result = api->cmdque.submit(cmdq, info->commandBufferCount, info->ppCommandBuffers);
    commandQueueUnlock(cmdq, api);
    return result;
  }

  result = GPU_OK;
  commandQueueLock(cmdq, api);

  for (i = 0; i < info->commandBufferCount; i++) {
    commitResult = api->cmdque.commit(info->ppCommandBuffers[i]);

    if (result == GPU_OK && commitResult != GPU_OK) {
      result = commitResult;
    }
  }

  commandQueueUnlock(cmdq, api);
  return result;
}

GPU_HIDE
bool
commandQueueSemaphoresValid(const GPUQueue                *queue,
                            const GPUQueueSemaphoreWait   *waits,
                            uint32_t                       waitCount,
                            const GPUQueueSemaphoreSignal *signals,
                            uint32_t                       signalCount) {
  const GPUSemaphore  *semaphore;
  GPUPipelineStageMask validStages;
  uint32_t             i;

  if ((waitCount > 0u && !waits) || (signalCount > 0u && !signals))
    return false;

  validStages = GPU_STAGE_TOP | GPU_STAGE_VERTEX | GPU_STAGE_FRAGMENT |
                GPU_STAGE_COMPUTE | GPU_STAGE_TRANSFER | GPU_STAGE_BOTTOM;

  if (GPUIsFeatureEnabled(queue->_device, GPU_FEATURE_ML_MODEL_EXT)) {
    validStages |= GPU_STAGE_ML_EXT;
  }

  for (i = 0; i < waitCount; i++) {
    semaphore = waits[i].semaphore;

    if (!semaphore || semaphore->_device != queue->_device
        || waits[i].waitStages == 0u
        || (waits[i].waitStages & ~validStages) != 0u) {
      return false;
    }
  }

  for (i = 0; i < signalCount; i++) {
    semaphore = signals[i].semaphore;

    if (!semaphore || semaphore->_device != queue->_device) {
      return false;
    }
  }

  return true;
}

GPU_HIDE
GPUResult
commandQueuePrepare(GPUQueue                *queue,
                    uint32_t                 commandBufferCount,
                    GPUCommandBuffer *const *commandBuffers,
                    GPUFence                *fence) {
  GPUApi *api;

  return prepareQueueSubmit(queue, commandBufferCount, commandBuffers, fence, &api);
}

GPU_HIDE
void
commandQueueUnprepare(uint32_t commandBufferCount, GPUCommandBuffer *const *commandBuffers) {
  GPUCommandBuffer *lastCmdb;
  uint32_t          i;

  lastCmdb = commandBuffers[commandBufferCount - 1u];

  /* the frame's other work doesn't wait for this */
  gpu_signalFence(lastCmdb->_transientFence, GPU_OK);
  lastCmdb->_transientFence = NULL;
  lastCmdb->_submitFence    = NULL;

  for (i = 0u; i < commandBufferCount; i++) {
    commandBuffers[i]->_submitted = false;
  }
}

GPU_HIDE
GPUResult
commandQueueCheckSubmitEx(const GPUQueue *queue, const GPUQueueSubmitExInfo *info) {
  if (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.structSize != 0u && info->chain.structSize < sizeof(*info))
    return GPU_ERROR_INVALID_ARGUMENT;

  if (!commandQueueSemaphoresValid(queue, info->pWaits, info->waitCount, info->pSignals, info->signalCount))
    return GPU_ERROR_INVALID_ARGUMENT;

  return info->chain.pNext ? GPU_ERROR_UNSUPPORTED : GPU_OK;
}

GPU_EXPORT
GPUResult
GPUQueueSubmitEx(GPUQueue                   *__restrict cmdq,
                 const GPUQueueSubmitExInfo *__restrict info) {
  GPUQueueSubmitInfo baseInfo;
  GPUApi            *api;
  GPUResult          result;

  if (!cmdq || !info) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if ((result = commandQueueCheckSubmitEx(cmdq, info)) != GPU_OK)
    return result;

  if (info->waitCount == 0u && info->signalCount == 0u) {
    baseInfo = (GPUQueueSubmitInfo){0};

    baseInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
    baseInfo.chain.structSize   = sizeof(baseInfo);
    baseInfo.commandBufferCount = info->commandBufferCount;
    baseInfo.ppCommandBuffers   = info->ppCommandBuffers;
    baseInfo.fence              = info->fence;

    return GPUQueueSubmit(cmdq, &baseInfo);
  }

  if (info->commandBufferCount > GPU_SUBMIT_EX_MAX_COMMAND_BUFFERS
      || info->waitCount > GPU_SUBMIT_EX_MAX_SEMAPHORES
      || info->signalCount > GPU_SUBMIT_EX_MAX_SEMAPHORES) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(api = commandQueueApi(cmdq)) || !api->cmdque.submitEx) {
    return GPU_ERROR_UNSUPPORTED;
  }

  result = prepareQueueSubmit(cmdq,
                              info->commandBufferCount,
                              info->ppCommandBuffers,
                              info->fence,
                              &api);

  if (result != GPU_OK)
    return result;

  commandQueueLock(cmdq, api);
  result = api->cmdque.submitEx(cmdq, info);
  commandQueueUnlock(cmdq, api);
  return result;
}

GPU_EXPORT
GPUResult
GPUQueueWaitIdle(GPUQueue *__restrict cmdq) {
  GPUApi *api;

  if (!cmdq) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!(api = commandQueueApi(cmdq))) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (api->cmdque.waitIdle) {
    return api->cmdque.waitIdle(cmdq);
  }

  return commandQueueWaitIdleSubmit(cmdq);
}

/* an empty submission's fence: queues finish their submissions in order */
GPU_HIDE
GPUResult
commandQueueWaitIdleSubmit(GPUQueue *cmdq) {
  GPUQueueSubmitInfo submit = {0};
  GPUCommandBuffer  *cmdb;
  GPUFence          *fence;
  GPUResult          result;

  cmdb  = NULL;
  fence = NULL;

  if ((result = GPUCreateFence(commandQueueDevice(cmdq), NULL, &fence)) != GPU_OK) {
    return result;
  }

  if ((result = GPUAcquireCommandBuffer(cmdq, "gpu queue wait idle", &cmdb)) == GPU_OK) {
    submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
    submit.chain.structSize   = sizeof(submit);
    submit.commandBufferCount = 1u;
    submit.ppCommandBuffers   = &cmdb;
    submit.fence              = fence;

    if ((result = GPUQueueSubmit(cmdq, &submit)) == GPU_OK) {
      result = GPUWaitFence(fence, UINT64_MAX);
    }
  }

  GPUDestroyFence(fence);

  return result;
}

GPU_EXPORT
GPUResult
GPUDeviceWaitIdle(GPUDevice *__restrict device) {
  static const GPUQueueFlagBits types[] = {GPU_QUEUE_GRAPHICS_BIT, GPU_QUEUE_COMPUTE_BIT, GPU_QUEUE_TRANSFER_BIT};
  GPUQueue                     *queues[3];
  GPUApi                       *api;
  GPUResult                     result, queueResult;
  uint32_t                      i, j, count;

  if (!device) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!(api = deviceApi(device))) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (api->device.waitIdle) {
    return api->device.waitIdle(device);
  }

  /* each distinct queue the device hands out */

  result = GPU_OK;
  count  = 0u;

  for (i = 0u; i < sizeof(types) / sizeof(types[0]); i++) {
    GPUQueue *queue = (GPUGetAvailableQueueBits(device) & types[i]) ? GPUGetQueue(device, types[i], 0u) : NULL;

    for (j = 0u; queue && j < count && queues[j] != queue; j++) {}

    if (!queue || j < count) {
      continue;
    }

    queues[count++] = queue;

    if ((queueResult = GPUQueueWaitIdle(queue)) != GPU_OK && result == GPU_OK) {
      result = queueResult;
    }
  }

  return result;
}

GPU_EXPORT
void
GPUTrimDevice(GPUDevice *__restrict device, GPUTrimFlags flags) {
  GPUApi *api;

  if (device && (api = deviceApi(device)) && api->device.trim) {
    api->device.trim(device, flags);
  }
}

GPU_EXPORT
GPUResult
GPUCreateFence(GPUDevice                *__restrict device,
               const GPUFenceCreateInfo *__restrict info,
               GPUFence                **__restrict outFence) {
  GPUFence *fence;

  if (!outFence) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outFence = NULL;

  if (!device) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info
      && info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_FENCE_CREATE_INFO) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info && info->chain.structSize != 0 && info->chain.structSize < sizeof(*info)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info && info->chain.pNext) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(fence = calloc(1, sizeof(*fence)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

#if defined(_WIN32) || defined(WIN32)
  InitializeCriticalSection(&fence->lock);
  InitializeConditionVariable(&fence->cond);
#else
  if (pthread_mutex_init(&fence->mutex, NULL) != 0) {
    free(fence);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (pthread_cond_init(&fence->cond, NULL) != 0) {
    pthread_mutex_destroy(&fence->mutex);
    free(fence);
    return GPU_ERROR_BACKEND_FAILURE;
  }
#endif

  fence->references = 1u;
  fence->signaled   = info ? info->signaled : false;
  *outFence       = fence;

  return GPU_OK;
}

GPU_HIDE
void
retainFence(GPUFence *fence) {
#if defined(_WIN32) || defined(WIN32)
  InterlockedIncrement((volatile LONG *)&fence->references);
#else
  __atomic_add_fetch(&fence->references, 1u, __ATOMIC_RELAXED);
#endif
}

GPU_HIDE
GPUResult
submitUploadCommandBuffer(GPUCommandBuffer *cmdb, GPUFence *fence, uint64_t *progress) {
  GPUApi   *api;
  GPUQueue *queue;
  GPUResult result;

  if (!cmdb || cmdb->_submitted || cmdb->_activeEncoder || !fence
      || !(api = commandBufferApi(cmdb)) || !api->cmdque.commit
      || !api->cmdque.commandBufferOnComplete)
    return GPU_ERROR_INVALID_ARGUMENT;

  resetFenceInternal(fence);
  queue = cmdb->_queue;
  cmdb->_submitFence = fence;
  cmdb->_submitted   = true;
  commandQueueLock(queue, api);
  result = api->cmdque.commit(cmdb);
  /* completion may recycle cmdb before commit returns. */
  if (progress) {
    *progress = result == GPU_OK && api->cmdque.uploadProgress ? api->cmdque.uploadProgress(queue, false) : 0u;
  }
  commandQueueUnlock(queue, api);
  return result;
}

GPU_EXPORT
void
GPUDestroyFence(GPUFence *__restrict fence) {
  if (!fence)
    return;

#if defined(_WIN32) || defined(WIN32)
  if (InterlockedDecrement((volatile LONG *)&fence->references) != 0)
    return;
#else
  if (__atomic_sub_fetch(&fence->references, 1u, __ATOMIC_ACQ_REL) != 0u)
    return;
#endif

#if defined(_WIN32) || defined(WIN32)
  DeleteCriticalSection(&fence->lock);
#else
  pthread_cond_destroy(&fence->cond);
  pthread_mutex_destroy(&fence->mutex);
#endif
  free(fence);
}

GPU_EXPORT
GPUResult
GPUWaitFence(GPUFence *__restrict fence, uint64_t timeoutNs) {
  GPUResult result;
#if defined(_WIN32) || defined(WIN32)
  DWORD timeoutMs;
  DWORD error;
  BOOL  ok;
#else
  struct timespec deadline;
  int             rc;
#endif

  if (!fence) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

#if defined(_WIN32) || defined(WIN32)
  timeoutMs = timeoutNs == UINT64_MAX ? INFINITE : (DWORD)((timeoutNs + 999999ull) / 1000000ull);
  EnterCriticalSection(&fence->lock);

  while (!fence->signaled && timeoutNs != 0u) {
    ok = SleepConditionVariableCS(&fence->cond, &fence->lock, timeoutMs);

    if (!ok) {
      error = GetLastError();
      LeaveCriticalSection(&fence->lock);
      if (error == ERROR_TIMEOUT) {
        return GPU_ERROR_TIMEOUT;
      }
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  result = fence->signaled ? fence->result : GPU_ERROR_TIMEOUT;
  LeaveCriticalSection(&fence->lock);
#else
  pthread_mutex_lock(&fence->mutex);

  if (timeoutNs == UINT64_MAX) {
    while (!fence->signaled) {
      rc = pthread_cond_wait(&fence->cond, &fence->mutex);

      if (rc != 0) {
        pthread_mutex_unlock(&fence->mutex);
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }
  } else if (!fence->signaled) {
    if (!timeoutNs) {
      pthread_mutex_unlock(&fence->mutex);
      return GPU_ERROR_TIMEOUT;
    }

    timeoutFromNow(timeoutNs, &deadline);

    while (!fence->signaled) {
      rc = pthread_cond_timedwait(&fence->cond, &fence->mutex, &deadline);

      if (rc != 0) {
        pthread_mutex_unlock(&fence->mutex);
        if (rc == ETIMEDOUT) {
          return GPU_ERROR_TIMEOUT;
        }
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }
  }

  result = fence->result;
  pthread_mutex_unlock(&fence->mutex);
#endif

  return result;
}

GPU_EXPORT
bool
GPUIsFenceSignaled(GPUFence *__restrict fence) {
  bool signaled;

  if (!fence) {
    return false;
  }

#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&fence->lock);
  signaled = fence->signaled;
  LeaveCriticalSection(&fence->lock);
#else
  pthread_mutex_lock(&fence->mutex);
  signaled = fence->signaled;
  pthread_mutex_unlock(&fence->mutex);
#endif

  return signaled;
}

GPU_EXPORT
void
GPUResetFence(GPUFence *__restrict fence) {
  resetFenceInternal(fence);
}

GPU_EXPORT
GPUResult
GPUCreateSemaphore(GPUDevice                    *__restrict device,
                   const GPUSemaphoreCreateInfo *__restrict info,
                   GPUSemaphore                **__restrict outSemaphore) {
  GPUApi       *api;
  GPUSemaphore *semaphore;
  GPUResult     result;

  if (!outSemaphore) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outSemaphore = NULL;

  if (!device) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info
      && info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info && info->chain.structSize != 0 && info->chain.structSize < sizeof(*info)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info && info->chain.pNext) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(api = deviceApi(device)) || !api->cmdque.createSemaphore
      || !api->cmdque.destroySemaphore) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(semaphore = calloc(1, sizeof(*semaphore)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  semaphore->_device = device;
  result = api->cmdque.createSemaphore(device, info, semaphore);

  if (result != GPU_OK) {
    free(semaphore);
    return result;
  }

  *outSemaphore = semaphore;

  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroySemaphore(GPUSemaphore *__restrict semaphore) {
  GPUApi *api;

  if (!semaphore) {
    return;
  }

  api = deviceApi(semaphore->_device);

  if (api && api->cmdque.destroySemaphore) {
    api->cmdque.destroySemaphore(semaphore);
  }

  free(semaphore);
}
