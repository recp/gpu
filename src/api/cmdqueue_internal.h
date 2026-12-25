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

#ifndef gpu_cmdqueue_internal_h
#define gpu_cmdqueue_internal_h

#include "../common.h"
#include "device_internal.h"
#include "retire_internal.h"

struct GPUQueue {
  void            *_priv;
  GPUDevice       *_device;
  GPURetireQueue   _retire; /* backends that retire destroyed objects (retire_internal.h) */
  GPUQueueFlagBits bits;
};

struct GPUSemaphore {
  void      *_priv;
  GPUDevice *_device;
};

struct GPUCommandBuffer {
  void                         *_priv;
  GPUQueue                     *_queue;
  GPUFence                     *_submitFence;
  GPUFence                     *_transientFence;
  GPUQuerySet                  *_pipelineStatsQuery;
  GPUFrameFeedback             *_frameFeedback;
  void                         *_onCompleteSender;
  GPUCommandBufferCompletionFn  _onComplete;
  struct GPUTileBlock          *_tileBlocks; /* emulated tile shading's imageblocks it holds (tile.c) */
  uint32_t                      _pipelineStatsQueryIndex;
  uint32_t                      _transientFrameIndex;
  bool                          _submitted;
  bool                          _activeEncoder;
  bool                          _transientFrameTagged;
  bool                          _recordsGPUFrameTime;
  bool                          _orderedUploads;
};

typedef void (*GPUCommandBufferRecycleFn)(GPUCommandBuffer *cmdb);

/* result: what the buffer's work came to, its fences signaled with it */
GPU_HIDE
void
finishCommandBuffer(GPUCommandBuffer         *cmdb,
                    GPUCommandBufferRecycleFn recycle,
                    GPUResult                 result);

GPU_HIDE
void
discardCommandBufferState(GPUCommandBuffer         *cmdb,
                          GPUCommandBufferRecycleFn recycle);

GPU_HIDE
GPUResult
submitUploadCommandBuffer(GPUCommandBuffer *cmdb, GPUFence *fence, uint64_t *progress);

/* waits and signals a submit to queue may have */
GPU_HIDE
bool
commandQueueSemaphoresValid(const GPUQueue                *queue,
                            const GPUQueueSemaphoreWait   *waits,
                            uint32_t                       waitCount,
                            const GPUQueueSemaphoreSignal *signals,
                            uint32_t                       signalCount);

/* a submit's structure, waits and signals, not yet its command buffers */
GPU_HIDE
GPUResult
commandQueueCheckSubmitEx(const GPUQueue *queue, const GPUQueueSubmitExInfo *info);

/* command buffers the backend is about to submit by another way than
 * GPUQueueSubmit: what that does before it hands them over, */
GPU_HIDE
GPUResult
commandQueuePrepare(GPUQueue                *queue,
                    uint32_t                 commandBufferCount,
                    GPUCommandBuffer *const *commandBuffers,
                    GPUFence                *fence);
/* and back, if they aren't submitted after all. the fence stays reset */
GPU_HIDE
void
commandQueueUnprepare(uint32_t commandBufferCount, GPUCommandBuffer *const *commandBuffers);

/* GPUQueueWaitIdle by an empty command buffer's fence (a backend without a
 * wait of its own, or not one this time) */
GPU_HIDE
GPUResult
commandQueueWaitIdleSubmit(GPUQueue *cmdq);

GPU_HIDE
void
retainFence(GPUFence *fence);

typedef struct GPUFenceObserver {
  GPUUploaderReadyFn ready;
  void              *user;
} GPUFenceObserver;

GPU_HIDE
GPUResult
observeFenceCompletion(GPUFence *fence, GPUFenceObserver *observer);

GPU_HIDE
GPUResult
observeFenceOnce(GPUFence *fence, GPUUploaderReadyFn callback, void *user);

static inline void
commandQueueLock(GPUQueue *queue, GPUApi *api) {
  if (api->cmdque.lock
      && (queue->_device->enabledFeatureMask & (UINT64_C(1) << GPU_FEATURE_THREADED_UPLOADS)))
    api->cmdque.lock(queue);
}

static inline void
commandQueueUnlock(GPUQueue *queue, GPUApi *api) {
  if (api->cmdque.unlock
      && (queue->_device->enabledFeatureMask & (UINT64_C(1) << GPU_FEATURE_THREADED_UPLOADS)))
    api->cmdque.unlock(queue);
}

static inline GPUDevice*
commandQueueDevice(const GPUQueue *queue) {
  return queue ? queue->_device : NULL;
}

static inline GPUApi*
commandQueueApi(const GPUQueue *queue) {
  return deviceApi(commandQueueDevice(queue));
}

static inline GPUDevice*
commandBufferDevice(const GPUCommandBuffer *cmdb) {
  return cmdb ? commandQueueDevice(cmdb->_queue) : NULL;
}

static inline GPUApi*
commandBufferApi(const GPUCommandBuffer *cmdb) {
  return deviceApi(commandBufferDevice(cmdb));
}

#endif /* gpu_cmdqueue_internal_h */
