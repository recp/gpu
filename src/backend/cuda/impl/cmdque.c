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
  CUDA_SEMAPHORE_BATCH_COUNT = 16u
};

/* how far a queue's part of a group's submit is given */
typedef struct GPUCudaPart {
  uint32_t command;
  uint32_t dispatch; /* of the command, as the copies are */
  uint32_t copy;
  bool     shared; /* the submit has another queue of the device, and their shaders can wait for each other */
} GPUCudaPart;

/* a submit at a time takes the locks of more than one queue */
static GPUCudaLock cudaQueues = CUDA_LOCK_INIT;

/* the copies recorded before the dispatch, from copyIndex on */
static CUresult
cuda__launchCopies(GPUQueueCuda *queue, GPUCommandCuda *command, uint32_t dispatchIndex, uint32_t *copyIndex) {
  GPUCudaLane        lane;
  const GPUCopyCuda *copy;
  CUresult           result;

  if (*copyIndex == command->copyCount)
    return CUDA_SUCCESS;

  lane.context = queue->context;
  lane.stream  = queue->stream;
  lane.order   = queue->order;
  result       = CUDA_SUCCESS;

  while (result == CUDA_SUCCESS && *copyIndex < command->copyCount
         && command->copies[*copyIndex].dispatchIndex <= dispatchIndex) {
    copy   = &command->copies[(*copyIndex)++];
    result = copy->array ? cuda_copyRegion(queue->driver, queue->stream, copy)
                         : cuda_copy(queue->driver, &lane, copy->stage, copy->dst, copy->src, copy->size);
  }

  return result;
}

CUresult
cuda_launch(GPUCUDA        *driver,
            CUlaunchConfig *config,
            const uint32_t *cluster,
            CUfunction      function,
            void          **parameters,
            bool            remote) {
  CUlaunchAttribute attributes[2];
  uint32_t          count;

  count = 0u;

  if (cluster && cluster[0] > 0u) {
    memset(&attributes[count], 0, sizeof(attributes[count]));
    attributes[count].id                 = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attributes[count].value.clusterDim.x = cluster[0];
    attributes[count].value.clusterDim.y = cluster[1];
    attributes[count].value.clusterDim.z = cluster[2];
    count++;
  }

  if (remote) {
    memset(&attributes[count], 0, sizeof(attributes[count]));
    attributes[count].id                  = CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN;
    attributes[count].value.memSyncDomain = CU_LAUNCH_MEM_SYNC_DOMAIN_REMOTE;
    count++;
  }

  if (count == 0u) {
    return driver->launchKernel(function,
                                config->gridDimX,
                                config->gridDimY,
                                config->gridDimZ,
                                config->blockDimX,
                                config->blockDimY,
                                config->blockDimZ,
                                config->sharedMemBytes,
                                config->stream,
                                parameters,
                                NULL);
  }

  config->attributes     = attributes;
  config->attributeCount = count;

  return driver->launchKernelEx(config, function, parameters, NULL);
}

/* alone: what else runs on the device doesn't wait for its stores */
static CUresult
cuda__launchDispatch(GPUQueueCuda *queue, GPUCommandCuda *command, uint32_t index, bool alone) {
  GPUCudaTensorMapParam   maps;
  CUlaunchConfig          config;
  void                   *parameters[GPU_SHADER_PTX_MAX_PARAM_COUNT + 1u];
  GPUComputePipelineCuda *pipeline;
  const GPUCudaKernel    *kernel;
  GPUDispatchCuda        *dispatch;
  uint8_t                *paramData;
  uint32_t                i;

  dispatch = &command->dispatches[index];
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

  for (i = 0u; i < pipeline->paramCount; i++) {
    parameters[i] = paramData + pipeline->params[i].dataOffset;
  }

  if (pipeline->tensorMaps && pipeline->tensorMaps->counts[dispatch->kernel] > 0u) {
    cuda_makeTensorMaps(pipeline, dispatch->kernel, paramData, &maps);
    parameters[i] = &maps;
  }

  config.gridDimX       = dispatch->grid[0];
  config.gridDimY       = dispatch->grid[1];
  config.gridDimZ       = dispatch->grid[2];
  config.blockDimX      = dispatch->block[0];
  config.blockDimY      = dispatch->block[1];
  config.blockDimZ      = dispatch->block[2];
  config.sharedMemBytes = 0u;
  config.stream         = queue->stream;
  kernel                = &pipeline->kernels[dispatch->kernel];

  return cuda_launch(queue->driver,
                     &config,
                     kernel->cluster,
                     kernel->function,
                     pipeline->paramCount > 0u ? parameters : NULL,
                     dispatch->remote && alone);
}

static CUresult
cuda__launchCommand(GPUQueueCuda *queue, GPUCommandCuda *command) {
  CUresult result;
  uint32_t copyIndex;
  uint32_t i;

  copyIndex = 0u;

  for (i = 0u; i < command->dispatchCount; i++) {
    if ((result = cuda__launchCopies(queue, command, i, &copyIndex)) != CUDA_SUCCESS
        || (result = cuda__launchDispatch(queue, command, i, true)) != CUDA_SUCCESS) {
      return result;
    }
  }

  return cuda__launchCopies(queue, command, i, &copyIndex);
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

/* under the queue lock, so the queue's serials follow its stream order. the
 * command's comes after the writes', and its end after theirs */
static void
cuda__submitted(GPUQueueCuda *queue, GPUCommandCuda *command) {
  queue->writeSerial = 0u;
  command->serial    = 0u;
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

  result = CUDA_SUCCESS;
  cuda_queueLock(queue);

  if ((started || queue->uploads.open || (submit && submit->waitCount > 0u))
      && (result = queue->driver->ctxPushCurrent(queue->context)) == CUDA_SUCCESS) {
    (void)cuda_closeUploads(queue);

    if (submit && submit->waitCount > 0u)
      result = cuda__waitSemaphores(queue, submit->pWaits, submit->waitCount);

    if (result == CUDA_SUCCESS && started)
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
  command->staged                    = false;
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

  (void)cuda_closeUploads(queue);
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

void
cuda_endWrites(GPUDeviceCuda *native) {
  const GPURetireQueue *retire;
  GPUCommandBuffer     *command;
  uint64_t              given;
  uint32_t              i;

  for (i = 0u; i < native->queueCount; i++) {
    retire = &native->queues[i].queue._retire;
    given  = gpuRetireLoad(&retire->given);

    if (given > gpuRetireLoad(&retire->submitted) && given > gpuRetireLoad(&retire->done)
        && (command = cuda_newCommandBuffer(&native->queues[i].queue, NULL, NULL, NULL))) {
      (void)cuda_commitCommandBuffer(command);
    }
  }
}

/* the API's lock: a thread's uploads and submits of several calls stay together */

static void
cuda_lockQueue(GPUQueue *queue) {
#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&cuda_queue(queue)->submitLock);
#else
  pthread_mutex_lock(&cuda_queue(queue)->submitLock);
#endif
}

static void
cuda_unlockQueue(GPUQueue *queue) {
#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(&cuda_queue(queue)->submitLock);
#else
  pthread_mutex_unlock(&cuda_queue(queue)->submitLock);
#endif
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

/* everything that can be refused before a device is given any of it */
static GPUResult
cuda__checkSubmit(GPUQueueCuda *queue, const GPUQueueSubmitExInfo *info) {
  const GPUCommandCuda *command;
  uint32_t              i;

  for (i = 0u; i < info->commandBufferCount; i++) {
    command = cuda_command(info->ppCommandBuffers[i]);

    if (!command || command->owner != queue)
      return GPU_ERROR_BACKEND_FAILURE;

    if (command->recordResult != GPU_OK)
      return command->recordResult;
  }

  return cuda__checkSemaphores(queue, info->pWaits, info->waitCount, info->pSignals, info->signalCount);
}

static GPUResult
cuda_submitEx(GPUQueue                   *queueHandle,
              const GPUQueueSubmitExInfo *info) {
  GPUCommandCuda *command;
  GPUQueueCuda   *queue;
  CUresult        result;
  GPUResult       ready;
  uint32_t        i;

  if (!(queue = cuda_queue(queueHandle)) || !info)
    return GPU_ERROR_BACKEND_FAILURE;

  if ((ready = cuda__checkSubmit(queue, info)) != GPU_OK) {
    cuda__finishCommands(info->commandBufferCount, info->ppCommandBuffers, ready);
    return ready;
  }

  cuda_queueLock(queue);

  if (cuda_push(queue->driver, queue->context) != GPU_OK) {
    cuda_queueUnlock(queue);
    cuda__finishCommands(info->commandBufferCount, info->ppCommandBuffers, GPU_ERROR_BACKEND_FAILURE);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  (void)cuda_closeUploads(queue);
  result = cuda__waitSemaphores(queue, info->pWaits, info->waitCount);

  for (i = 0u; i < info->commandBufferCount && result == CUDA_SUCCESS; i++) {
    result = cuda__launchCommand(queue, cuda_command(info->ppCommandBuffers[i]));
  }

  if (result == CUDA_SUCCESS)
    result = cuda__signalSemaphores(queue, info->pSignals, info->signalCount);

  for (i = 0u; i < info->commandBufferCount && result == CUDA_SUCCESS; i++) {
    result = queue->driver->eventRecord(cuda_command(info->ppCommandBuffers[i])->completion, queue->stream);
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
    command = cuda_command(info->ppCommandBuffers[i]);
    cuda__submitted(queue, command);
    cuda__queuePending(queue, command);
  }

  cuda_queueSignal(queue);
  cuda_queueUnlock(queue);

  return GPU_OK;
}

/* the part's next command with something left to give, or NULL */
static GPUCommandCuda*
cuda__nextCommand(const GPUQueueSubmitExInfo *info, GPUCudaPart *part) {
  GPUCommandCuda *command;

  while (part->command < info->commandBufferCount) {
    command = cuda_command(info->ppCommandBuffers[part->command]);

    if (part->dispatch < command->dispatchCount || part->copy < command->copyCount)
      return command;

    part->command++;
    part->dispatch = 0u;
    part->copy     = 0u;
  }

  return NULL;
}

/* the part's next dispatch, and the copies recorded before it. false: nothing was left */
static bool
cuda__launchNext(GPUQueueCuda *queue, const GPUQueueSubmitExInfo *info, GPUCudaPart *part, CUresult *result) {
  GPUCommandCuda *command;

  if (!(command = cuda__nextCommand(info, part)))
    return false;

  if ((*result = queue->driver->ctxPushCurrent(queue->context)) != CUDA_SUCCESS)
    return true;

  do {
    if ((*result = cuda__launchCopies(queue, command, part->dispatch, &part->copy)) == CUDA_SUCCESS
        && part->dispatch < command->dispatchCount) {
      *result = cuda__launchDispatch(queue, command, part->dispatch++, !part->shared);
      break;
    }
  } while (*result == CUDA_SUCCESS && (command = cuda__nextCommand(info, part)));

  cuda_pop(queue->driver);

  return true;
}

/* under the order lock and all the queues': a dispatch of each queue, then the
 * next of each. what waits for one that runs is given only after all that this
 * one may wait for, so neither can stand before the other on a shared queue.
 * outFailed: the queue whose part isn't taken */
static CUresult
cuda__launchTurns(const GPUDeviceGroupSubmitInfoEXT *info, uint32_t *outFailed) {
  GPUCudaPart parts[GPU_DEVICE_GROUP_MAX_QUEUES];
  CUresult    result;
  uint32_t    i;
  uint32_t    j;
  bool        given;

  memset(parts, 0, info->queueCount * sizeof(parts[0]));
  result = CUDA_SUCCESS;

  for (i = 1u; i < info->queueCount; i++) {
    for (j = 0u; j < i; j++) {
      if (info->ppQueues[j]->_device == info->ppQueues[i]->_device)
        parts[i].shared = parts[j].shared = true;
    }
  }

  do {
    given = false;

    for (i = 0u; i < info->queueCount; i++) {
      given = cuda__launchNext(cuda_queue(info->ppQueues[i]), &info->pSubmits[i], &parts[i], &result) || given;

      if (result != CUDA_SUCCESS) {
        *outFailed = i;
        return result;
      }
    }
  } while (given);

  return CUDA_SUCCESS;
}

/* a queue's signals, if all went well until now, and its commands' ends; its
 * lock is given back. on an error too the commands end when what was given of
 * them does: it may wait for a word of the application's, so not here */
static CUresult
cuda__endPart(GPUQueueCuda *queue, const GPUQueueSubmitExInfo *info, CUresult result) {
  GPUCommandCuda *command;
  CUresult        recorded;
  uint32_t        i;

  if ((recorded = queue->driver->ctxPushCurrent(queue->context)) == CUDA_SUCCESS) {
    if (result == CUDA_SUCCESS)
      result = cuda__signalSemaphores(queue, info->pSignals, info->signalCount);

    for (i = 0u; i < info->commandBufferCount && recorded == CUDA_SUCCESS; i++) {
      recorded = queue->driver->eventRecord(cuda_command(info->ppCommandBuffers[i])->completion, queue->stream);
    }

    cuda_pop(queue->driver);
  }

  for (i = 0u; i < info->commandBufferCount && recorded == CUDA_SUCCESS; i++) {
    command               = cuda_command(info->ppCommandBuffers[i]);
    command->recordResult = result == CUDA_SUCCESS ? GPU_OK : GPU_ERROR_BACKEND_FAILURE;
    cuda__submitted(queue, command);
    cuda__queuePending(queue, command);
  }

  cuda_queueSignal(queue);
  cuda_queueUnlock(queue);

  /* a device that doesn't even take an event runs nothing anymore */
  if (recorded != CUDA_SUCCESS)
    cuda__finishCommands(info->commandBufferCount, info->ppCommandBuffers, GPU_ERROR_BACKEND_FAILURE);

  return result == CUDA_SUCCESS ? recorded : result;
}

GPUResult
cuda_submitGroup(GPUDeviceGroupEXT *group, const GPUDeviceGroupSubmitInfoEXT *info) {
  const GPUQueueSubmitExInfo *submit;
  GPUQueueCuda               *queue;
  CUresult                    result;
  CUresult                    ended;
  GPUResult                   ready;
  uint32_t                    failed;
  uint32_t                    i;
  uint32_t                    j;

  ready = GPU_OK;

  for (i = 0u; i < info->queueCount && ready == GPU_OK; i++) {
    submit = &info->pSubmits[i];
    ready  = cuda__checkSubmit(cuda_queue(info->ppQueues[i]), submit);

    /* its streams wait for each other's between two devices */
    for (j = 0u; j < submit->commandBufferCount && ready == GPU_OK; j++) {
      if (cuda_command(submit->ppCommandBuffers[j])->staged)
        ready = GPU_ERROR_UNSUPPORTED;
    }
  }

  if (ready != GPU_OK) {
    for (i = 0u; i < info->queueCount; i++) {
      cuda__finishCommands(info->pSubmits[i].commandBufferCount, info->pSubmits[i].ppCommandBuffers, ready);
    }

    return ready;
  }

  cuda_lock(&cudaQueues);

  for (i = 0u; i < info->queueCount; i++) {
    cuda_queueLock(cuda_queue(info->ppQueues[i]));
  }

  cuda_unlock(&cudaQueues);
  result = CUDA_SUCCESS;
  failed = 0u;

  for (i = 0u; i < info->queueCount && result == CUDA_SUCCESS; i++) {
    queue  = cuda_queue(info->ppQueues[i]);
    submit = &info->pSubmits[i];
    failed = i;

    if ((submit->waitCount > 0u || queue->uploads.open)
        && (result = queue->driver->ctxPushCurrent(queue->context)) == CUDA_SUCCESS) {
      (void)cuda_closeUploads(queue);
      result = cuda__waitSemaphores(queue, submit->pWaits, submit->waitCount);
      cuda_pop(queue->driver);
    }
  }

  if (result == CUDA_SUCCESS) {
    cuda_orderLock();
    result = cuda__launchTurns(info, &failed);
    cuda_orderUnlock();
  }

  for (i = 0u; i < info->queueCount; i++) {
    ended = cuda__endPart(cuda_queue(info->ppQueues[i]), &info->pSubmits[i], result);

    if (result == CUDA_SUCCESS && ended != CUDA_SUCCESS) {
      result = ended;
      failed = i;
    }
  }

  if (result == CUDA_SUCCESS)
    return GPU_OK;

  cuda_report(info->ppQueues[failed]->_device, result, "group submission");

  return GPU_ERROR_BACKEND_FAILURE;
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
  api->lock                    = cuda_lockQueue;
  api->unlock                  = cuda_unlockQueue;
}
