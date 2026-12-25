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

#include "../group.h"

enum {
  CUDA_SUBMIT_STACK_COUNT    = 64u,
  CUDA_SEMAPHORE_BATCH_COUNT = 16u
};

/* the copies recorded before the dispatch, from copyIndex on */
static CUresult
cuda__launchCopies(GPUQueueCuda *queue, GPUCommandCuda *command, uint32_t dispatchIndex, uint32_t *copyIndex) {
  GPUCudaLane        lane;
  const GPUCopyCuda *copy;
  CUresult           result;

  lane.context = queue->context;
  lane.stream  = queue->stream;
  lane.order   = queue->order;
  result       = CUDA_SUCCESS;

  while (result == CUDA_SUCCESS && *copyIndex < command->copyCount
         && command->copies[*copyIndex].dispatchIndex <= dispatchIndex) {
    copy   = &command->copies[(*copyIndex)++];
    result = cuda_copy(queue->driver, &lane, copy->stage, copy->dst, copy->src, copy->size);
  }

  return result;
}

static CUresult
cuda__launch(GPUQueueCuda                 *queue,
             const GPUComputePipelineCuda *pipeline,
             const GPUDispatchCuda        *dispatch,
             void                        **parameters) {
  CUlaunchConfig    config;
  CUlaunchAttribute attribute;

  if (pipeline->cluster[0] == 0u) {
    return queue->driver->launchKernel(pipeline->function,
                                       dispatch->grid[0],
                                       dispatch->grid[1],
                                       dispatch->grid[2],
                                       dispatch->block[0],
                                       dispatch->block[1],
                                       dispatch->block[2],
                                       0u,
                                       queue->stream,
                                       parameters,
                                       NULL);
  }

  memset(&attribute, 0, sizeof(attribute));
  attribute.id                 = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
  attribute.value.clusterDim.x = pipeline->cluster[0];
  attribute.value.clusterDim.y = pipeline->cluster[1];
  attribute.value.clusterDim.z = pipeline->cluster[2];

  config.gridDimX       = dispatch->grid[0];
  config.gridDimY       = dispatch->grid[1];
  config.gridDimZ       = dispatch->grid[2];
  config.blockDimX      = dispatch->block[0];
  config.blockDimY      = dispatch->block[1];
  config.blockDimZ      = dispatch->block[2];
  config.sharedMemBytes = 0u;
  config.stream         = queue->stream;
  config.attributes     = &attribute;
  config.attributeCount = 1u;

  return queue->driver->launchKernelEx(&config, pipeline->function, parameters, NULL);
}

static CUresult
cuda__launchCommand(GPUQueueCuda *queue, GPUCommandCuda *command) {
  GPUCudaTensorMapParam   maps;
  void                   *parameters[GPU_SHADER_PTX_MAX_PARAM_COUNT + 1u];
  GPUComputePipelineCuda *pipeline;
  GPUDispatchCuda        *dispatch;
  uint8_t                *paramData;
  CUresult                result;
  uint32_t                i;
  uint32_t                j;
  uint32_t                copyIndex;

  result    = CUDA_SUCCESS;
  copyIndex = 0u;

  for (i = 0u; i < command->dispatchCount; i++) {
    if (copyIndex < command->copyCount
        && (result = cuda__launchCopies(queue, command, i, &copyIndex)) != CUDA_SUCCESS) {
      return result;
    }

    dispatch = &command->dispatches[i];
    pipeline = dispatch->pipeline->_state;

    if (!pipeline || pipeline->paramCount > GPU_SHADER_PTX_MAX_PARAM_COUNT
        || dispatch->paramDataSize != pipeline->paramDataSize) {
      return CUDA_ERROR_INVALID_VALUE;
    }

    if (dispatch->paramDataSize <= sizeof(dispatch->inlineParams)) {
      paramData = dispatch->inlineParams;
    } else {
      if (!command->paramData
          || dispatch->paramDataOffset > command->paramDataCount
          || dispatch->paramDataSize > command->paramDataCount - dispatch->paramDataOffset) {
        return CUDA_ERROR_INVALID_VALUE;
      }

      paramData = command->paramData + dispatch->paramDataOffset;
    }

    for (j = 0u; j < pipeline->paramCount; j++) {
      parameters[j] = paramData + pipeline->params[j].dataOffset;
    }

    if (pipeline->tensorMaps) {
      cuda_makeTensorMaps(pipeline, paramData, &maps);
      parameters[j] = &maps;
    }

    result = cuda__launch(queue, pipeline, dispatch, pipeline->paramCount > 0u ? parameters : NULL);

    if (result != CUDA_SUCCESS) {
      return result;
    }
  }

  return copyIndex < command->copyCount ? cuda__launchCopies(queue, command, i, &copyIndex) : CUDA_SUCCESS;
}

static void
cuda__queuePending(GPUQueueCuda *queue, GPUCommandCuda *command) {
  command->next    = NULL;
  command->pending = true;

  if (queue->pendingTail) {
    queue->pendingTail->next = command;
  } else {
    queue->pendingHead = command;
  }

  queue->pendingTail = command;
  queue->pendingCount++;
}

/* under the queue lock, so the queue's serials follow its stream order */
static void
cuda__submitted(GPUQueueCuda *queue, GPUCommandCuda *command) {
  command->serial = 0u;
  gpuRetireSubmitted(&cuda_device(queue->queue._device)->retire,
                     &queue->queue,
                     &command->serial);
}

static void
cuda__finishCommands(uint32_t count, GPUCommandBuffer *const *commands, GPUResult result) {
  uint32_t i;

  for (i = 0u; i < count; i++) {
    if (commands[i]) {
      finishCommandBuffer(commands[i], cuda_recycleCommand, result);
    }
  }
}

/* checked before anything is launched. GPU_ERROR_INVALID_ARGUMENT: a timeline
 * would go back, or a wait has no signal submitted before it to wait for */
static GPUResult
cuda__checkSemaphores(GPUQueueCuda                  *queue,
                      const GPUQueueSemaphoreWait   *waits,
                      uint32_t                       waitCount,
                      const GPUQueueSemaphoreSignal *signals,
                      uint32_t                       signalCount) {
  GPUSemaphoreCuda *native;
  uint32_t          i;

  for (i = 0u; i < waitCount; i++) {
    native = waits[i].semaphore->_priv;

    if (!native || native->driver != queue->driver || (!native->semaphore && !native->timeline))
      return GPU_ERROR_BACKEND_FAILURE;

    if (native->timeline) {
      if (!cuda_timelineSubmitted(native->timeline, waits[i].value))
        return GPU_ERROR_INVALID_ARGUMENT;
    } else if (!queue->driver->waitExternalSemaphoresAsync) {
      return GPU_ERROR_UNSUPPORTED;
    }
  }

  for (i = 0u; i < signalCount; i++) {
    native = signals[i].semaphore->_priv;

    if (!native || native->driver != queue->driver || (!native->semaphore && !native->timeline))
      return GPU_ERROR_BACKEND_FAILURE;

    if (native->timeline) {
      if (cuda_timelineSubmitted(native->timeline, signals[i].value))
        return GPU_ERROR_INVALID_ARGUMENT;
    } else if (!queue->driver->signalExternalSemaphoresAsync) {
      return GPU_ERROR_UNSUPPORTED;
    }
  }

  return GPU_OK;
}

static CUresult
cuda__waitSemaphores(GPUQueueCuda                *queue,
                     const GPUQueueSemaphoreWait *waits,
                     uint32_t                     count) {
  CUDAExternalSemaphoreWaitParams params[CUDA_SEMAPHORE_BATCH_COUNT];
  CUexternalSemaphore             native[CUDA_SEMAPHORE_BATCH_COUNT];
  GPUSemaphoreCuda               *semaphore;
  CUresult                        result;
  uint32_t                        batchCount;
  uint32_t                        i;

  batchCount = 0u;

  for (i = 0u; i < count; i++) {
    semaphore = waits[i].semaphore->_priv;

    if (semaphore->timeline) {
      if ((result = cuda_waitTimeline(semaphore->timeline, queue->stream, waits[i].value)) != CUDA_SUCCESS)
        return result;
      continue;
    }

    memset(&params[batchCount], 0, sizeof(params[0]));
    params[batchCount].params.fence.value = waits[i].value;
    native[batchCount++]                  = semaphore->semaphore;

    if (batchCount == CUDA_SEMAPHORE_BATCH_COUNT) {
      if ((result = queue->driver->waitExternalSemaphoresAsync(native,
                                                               params,
                                                               batchCount,
                                                               queue->stream)) != CUDA_SUCCESS)
        return result;
      batchCount = 0u;
    }
  }

  return batchCount > 0u ? queue->driver->waitExternalSemaphoresAsync(native, params, batchCount, queue->stream)
                         : CUDA_SUCCESS;
}

static CUresult
cuda__signalSemaphores(GPUQueueCuda                  *queue,
                       const GPUQueueSemaphoreSignal *signals,
                       uint32_t                       count) {
  CUDAExternalSemaphoreSignalParams params[CUDA_SEMAPHORE_BATCH_COUNT];
  CUexternalSemaphore               native[CUDA_SEMAPHORE_BATCH_COUNT];
  GPUSemaphoreCuda                 *semaphore;
  CUresult                          result;
  uint32_t                          batchCount;
  uint32_t                          i;

  batchCount = 0u;

  for (i = 0u; i < count; i++) {
    semaphore = signals[i].semaphore->_priv;

    if (semaphore->timeline) {
      if ((result = cuda_signalTimeline(semaphore->timeline,
                                        semaphore->timelineDevice,
                                        queue->stream,
                                        signals[i].value)) != CUDA_SUCCESS)
        return result;
      continue;
    }

    memset(&params[batchCount], 0, sizeof(params[0]));
    params[batchCount].params.fence.value = signals[i].value;
    native[batchCount++]                  = semaphore->semaphore;

    if (batchCount == CUDA_SEMAPHORE_BATCH_COUNT) {
      if ((result = queue->driver->signalExternalSemaphoresAsync(native,
                                                                 params,
                                                                 batchCount,
                                                                 queue->stream)) != CUDA_SUCCESS)
        return result;
      batchCount = 0u;
    }
  }

  return batchCount > 0u ? queue->driver->signalExternalSemaphoresAsync(native, params, batchCount, queue->stream)
                         : CUDA_SUCCESS;
}

GPUResult
cuda_queueCheck(GPUQueueCuda *queue, const GPUCollectiveRankSubmitEXT *submit) {
  return submit ? cuda__checkSemaphores(queue,
                                        submit->pWaits,
                                        submit->waitCount,
                                        submit->pSignals,
                                        submit->signalCount) : GPU_OK;
}

CUresult
cuda_queueStart(GPUQueueCuda *queue, const GPUCollectiveRankSubmitEXT *submit, CUevent started) {
  CUresult result;

  cuda_queueLock(queue);

  if ((result = queue->driver->ctxPushCurrent(queue->context)) == CUDA_SUCCESS) {
    if (submit && submit->waitCount > 0u)
      result = cuda__waitSemaphores(queue, submit->pWaits, submit->waitCount);

    if (result == CUDA_SUCCESS)
      result = queue->driver->eventRecord(started, queue->stream);

    cuda_pop(queue->driver);
  }

  cuda_queueUnlock(queue);

  return result;
}

CUresult
cuda_queueFinish(GPUQueueCuda                     *queue,
                 const GPUCollectiveRankSubmitEXT *submit,
                 GPUCommandCuda                   *command,
                 const CUevent                    *marks,
                 const uint32_t                   *waits,
                 uint32_t                          waitCount) {
  CUresult result;
  uint32_t i;

  cuda_queueLock(queue);

  if ((result = queue->driver->ctxPushCurrent(queue->context)) == CUDA_SUCCESS) {
    for (i = 0u; i < waitCount && result == CUDA_SUCCESS; i++) {
      result = queue->driver->streamWaitEvent(queue->stream, marks[waits[i]], 0u);
    }

    if (result == CUDA_SUCCESS && submit && submit->signalCount > 0u)
      result = cuda__signalSemaphores(queue, submit->pSignals, submit->signalCount);

    if (result == CUDA_SUCCESS)
      result = queue->driver->eventRecord(command->completion, queue->stream);

    cuda_pop(queue->driver);
  }

  if (result == CUDA_SUCCESS) {
    cuda__submitted(queue, command);
    cuda__queuePending(queue, command);
    cuda_queueSignal(queue);
  }

  cuda_queueUnlock(queue);

  return result;
}

static GPUQueue*
cuda_getQueue(GPUDevice *__restrict device,
              GPUQueueFlagBits      bits,
              uint32_t              index) {
  GPUDeviceCuda *native;

  native = cuda_device(device);

  if (!native || bits != GPU_QUEUE_COMPUTE_BIT || index >= native->queueCount) {
    return NULL;
  }

  return &native->queues[index].queue;
}

static GPUCommandBuffer*
cuda_newCommandBuffer(GPUQueue         *__restrict queue,
                      const char       *__restrict label,
                      void             *__restrict sender,
                      GPUCommandBufferCompletionFn onComplete) {
  GPUCommandCuda *command;
  GPUQueueCuda   *native;

  GPU__UNUSED(label);
  native = cuda_queue(queue);

  if (!native) {
    return NULL;
  }

  cuda_queueLock(native);
  command = native->freeCommands;

  if (command) {
    native->freeCommands = command->next;
  }

  cuda_queueUnlock(native);

  if (!command) {
    if (cuda_push(native->driver, native->context) != GPU_OK) {
      return NULL;
    }

    command = cuda_createCommand(native);
    cuda_pop(native->driver);

    if (!command) {
      return NULL;
    }

    deviceRecordHotPathAlloc(queue->_device,
                             sizeof(*command) + CUDA_INITIAL_DISPATCH_CAPACITY * sizeof(*command->dispatches));
  }

  memset(&command->command, 0, sizeof(command->command));
  memset(&command->compute, 0, sizeof(command->compute));
  command->command._priv             = command;
  command->command._queue            = queue;
  command->command._onCompleteSender = sender;
  command->command._onComplete       = onComplete;
  command->pipeline                  = NULL;
  command->dispatchCount             = 0u;
  command->copyCount                 = 0u;
  command->paramDataCount            = 0u;
  command->recordResult              = GPU_OK;
  command->pending                   = false;
  command->next                      = NULL;
  memset(command->boundParamMask, 0, sizeof(command->boundParamMask));

  return &command->command;
}

static void
cuda_commandBufferOnComplete(GPUCommandBuffer *__restrict cmdb,
                             void             *__restrict sender,
                             GPUCommandBufferCompletionFn onComplete) {
  if (!cmdb) {
    return;
  }

  cmdb->_onCompleteSender = sender;
  cmdb->_onComplete       = onComplete;
}

static GPUResult
cuda_discardCommandBuffer(GPUCommandBuffer *__restrict cmdb) {
  if (!cuda_command(cmdb)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  discardCommandBufferState(cmdb, cuda_recycleCommand);

  return GPU_OK;
}

static GPUResult
cuda_commitCommandBuffer(GPUCommandBuffer *__restrict cmdb) {
  GPUCommandCuda *command;
  GPUQueueCuda   *queue;
  CUresult        result;
  GPUResult       recordResult;

  command = cuda_command(cmdb);
  queue   = command ? command->owner : NULL;

  if (!command || !queue) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (command->recordResult != GPU_OK) {
    recordResult = command->recordResult;
    finishCommandBuffer(cmdb, cuda_recycleCommand, recordResult);
    return recordResult;
  }

  cuda_queueLock(queue);

  if (cuda_push(queue->driver, queue->context) != GPU_OK) {
    cuda_queueUnlock(queue);
    finishCommandBuffer(cmdb, cuda_recycleCommand, GPU_ERROR_BACKEND_FAILURE);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  result = cuda__launchCommand(queue, command);

  if (result == CUDA_SUCCESS) {
    result = queue->driver->eventRecord(command->completion, queue->stream);
  }

  if (result != CUDA_SUCCESS) {
    (void)queue->driver->streamSynchronize(queue->stream);
    cuda_pop(queue->driver);
    cuda_queueUnlock(queue);
    cuda_report(queue->queue._device, result, "command submission");
    finishCommandBuffer(cmdb, cuda_recycleCommand, GPU_ERROR_BACKEND_FAILURE);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  cuda_pop(queue->driver);

  cuda__submitted(queue, command);
  cuda__queuePending(queue, command);
  cuda_queueSignal(queue);
  cuda_queueUnlock(queue);

  return GPU_OK;
}

static GPUResult
cuda_createSemaphore(GPUDevice                    *device,
                     const GPUSemaphoreCreateInfo *info,
                     GPUSemaphore                 *semaphore) {
  GPUSemaphoreCuda *native;

  if (!(native = calloc(1, sizeof(*native))))
    return GPU_ERROR_OUT_OF_MEMORY;

  native->driver   = cuda_device(device)->driver;
  native->timeline = cuda_createTimeline(native->driver, 1u, info ? info->initialValue : 0u);

  if (!native->timeline) {
    free(native);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  semaphore->_priv = native;

  return GPU_OK;
}

static void
cuda_destroySemaphore(GPUSemaphore *semaphore) {
  GPUSemaphoreCuda *native;
  GPUDeviceCuda    *device;

  native = semaphore ? semaphore->_priv : NULL;
  device = semaphore ? cuda_device(semaphore->_device) : NULL;

  if (native && native->timeline)
    cuda_releaseTimeline(native->timeline, device, native->timelineDevice);

  if (native && native->semaphore && native->driver && device
      && cuda_push(native->driver, device->context) == GPU_OK) {
    if (native->driver->destroyExternalSemaphore) {
      (void)native->driver->destroyExternalSemaphore(native->semaphore);
    }

    cuda_pop(native->driver);
  }

  free(native);

  if (semaphore) {
    semaphore->_priv = NULL;
  }
}

static GPUResult
cuda_submitEx(GPUQueue                   *queueHandle,
              const GPUQueueSubmitExInfo *info) {
  GPUCommandCuda *commands[CUDA_SUBMIT_STACK_COUNT];
  GPUQueueCuda   *queue;
  CUresult        result;
  GPUResult       recordResult;
  uint32_t        i;

  queue = cuda_queue(queueHandle);

  if (!queue || !info) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (info->commandBufferCount == 0u
      || info->commandBufferCount > CUDA_SUBMIT_STACK_COUNT
      || info->waitCount > CUDA_SUBMIT_STACK_COUNT
      || info->signalCount > CUDA_SUBMIT_STACK_COUNT) {
    cuda__finishCommands(info->commandBufferCount, info->ppCommandBuffers, GPU_ERROR_UNSUPPORTED);
    return GPU_ERROR_UNSUPPORTED;
  }

  for (i = 0u; i < info->commandBufferCount; i++) {
    commands[i] = cuda_command(info->ppCommandBuffers[i]);

    if (!commands[i] || commands[i]->owner != queue) {
      cuda__finishCommands(info->commandBufferCount, info->ppCommandBuffers, GPU_ERROR_BACKEND_FAILURE);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (commands[i]->recordResult != GPU_OK) {
      recordResult = commands[i]->recordResult;
      cuda__finishCommands(info->commandBufferCount, info->ppCommandBuffers, recordResult);
      return recordResult;
    }
  }

  recordResult = cuda__checkSemaphores(queue,
                                       info->pWaits,
                                       info->waitCount,
                                       info->pSignals,
                                       info->signalCount);

  if (recordResult != GPU_OK) {
    cuda__finishCommands(info->commandBufferCount, info->ppCommandBuffers, recordResult);
    return recordResult;
  }

  cuda_queueLock(queue);

  if (cuda_push(queue->driver, queue->context) != GPU_OK) {
    cuda_queueUnlock(queue);
    cuda__finishCommands(info->commandBufferCount, info->ppCommandBuffers, GPU_ERROR_BACKEND_FAILURE);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  result = info->waitCount > 0u ? cuda__waitSemaphores(queue, info->pWaits, info->waitCount) : CUDA_SUCCESS;

  for (i = 0u; i < info->commandBufferCount && result == CUDA_SUCCESS; i++) {
    result = cuda__launchCommand(queue, commands[i]);
  }

  if (result == CUDA_SUCCESS && info->signalCount > 0u) {
    result = cuda__signalSemaphores(queue,
                                    info->pSignals,
                                    info->signalCount);
  }

  for (i = 0u; i < info->commandBufferCount && result == CUDA_SUCCESS; i++) {
    result = queue->driver->eventRecord(commands[i]->completion, queue->stream);
  }

  if (result != CUDA_SUCCESS) {
    (void)queue->driver->streamSynchronize(queue->stream);
    cuda_pop(queue->driver);
    cuda_queueUnlock(queue);
    cuda_report(queueHandle->_device, result, "advanced queue submission");
    cuda__finishCommands(info->commandBufferCount, info->ppCommandBuffers, GPU_ERROR_BACKEND_FAILURE);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  cuda_pop(queue->driver);

  for (i = 0u; i < info->commandBufferCount; i++) {
    cuda__submitted(queue, commands[i]);
    cuda__queuePending(queue, commands[i]);
  }

  cuda_queueSignal(queue);
  cuda_queueUnlock(queue);

  return GPU_OK;
}

void
cuda_initQueue(GPUCommandQueueApi *api) {
  api->getCommandQueue         = cuda_getQueue;
  api->newCommandBuffer        = cuda_newCommandBuffer;
  api->commandBufferOnComplete = cuda_commandBufferOnComplete;
  api->discard                 = cuda_discardCommandBuffer;
  api->commit                  = cuda_commitCommandBuffer;
  api->createSemaphore         = cuda_createSemaphore;
  api->destroySemaphore        = cuda_destroySemaphore;
  api->submitEx                = cuda_submitEx;
}
