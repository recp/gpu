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

#include "../common.h"
#include "../../../api/usl_target.h"

/* how many groups along x run as a cluster, for kernels whose tiles have a side
 * in common there: it is read once and sent to each. two, as that already
 * saves half of the side's reads and each doubling after it half as much as
 * the one before, every even grid divides into them, and two processors are
 * free together sooner than four. that is reasoning, not a measurement: with
 * GPU_CUDA_CLUSTER=0, 2, 4 or 8 a device can tell (0: none) */
static uint32_t
cuda__clusterSize(const GPUDeviceCuda *native) {
  const char *env;

  if (!native->clusterLaunch || !native->tensorMaps || !native->driver->occupancyMaxActiveClusters)
    return 0u;

  env = getenv("GPU_CUDA_CLUSTER");

  return env && env[0] && !env[1] && strchr("0248", env[0]) ? (uint32_t)(env[0] - '0') : 2u;
}

static void
cuda__releaseDispatches(GPUCommandCuda *command) {
  uint32_t i;

  for (i = 0u; i < command->dispatchCount; i++) {
    GPUDestroyComputePipeline(command->dispatches[i].pipeline);
  }

  command->dispatchCount = 0u;
}

static void
cuda__completionLoop(GPUQueueCuda *queue) {
  GPUCommandCuda *command;
  GPUDeviceCuda  *device;
  CUresult        result;

  for (;;) {
    cuda_queueLock(queue);

    while (!queue->pendingHead && (!queue->stopping || queue->held.count > 0u)) {
      cuda_queueWait(queue);
    }

    command = queue->pendingHead;

    if (command) {
      queue->pendingHead = command->next;

      if (!queue->pendingHead) {
        queue->pendingTail = NULL;
      }

      command->next = NULL;
    } else {
      cuda_queueUnlock(queue);
      break;
    }

    cuda_queueUnlock(queue);

    if (cuda_push(queue->driver, queue->context) == GPU_OK) {
      result = queue->driver->eventSynchronize(command->completion);
      cuda_pop(queue->driver);
    } else {
      result = -1;
    }

    if (result != CUDA_SUCCESS) {
      cuda_report(queue->queue._device, result, "event synchronization");
    }

    if (command->heldResult != CUDA_SUCCESS)
      cuda_report(queue->queue._device, command->heldResult, "command submission");

    /* before the fence: what was destroyed while it ran is gone by then */
    device = cuda_device(queue->queue._device);
    gpuRetireQueueDone(&device->retire,
                       device->queueList,
                       device->queueCount,
                       &queue->queue,
                       command->serial);
    finishCommandBuffer(&command->command, cuda_recycleCommand,
                        result == CUDA_SUCCESS ? command->recordResult : GPU_ERROR_BACKEND_FAILURE);
  }
}

#if defined(_WIN32) || defined(WIN32)
static DWORD WINAPI
cuda__completionThread(void *userData) {
  cuda__completionLoop(userData);
  return 0;
}
#else
static void*
cuda__completionThread(void *userData) {
  cuda__completionLoop(userData);
  return NULL;
}
#endif

static void
cuda__destroyQueue(GPUQueueCuda *queue) {
  GPUCommandCuda *command;
  GPUCommandCuda *next;

  if (!queue || !queue->driver) {
    return;
  }

  if (queue->workerStarted) {
    cuda_queueLock(queue);
    queue->stopping = true;
    cuda_queueSignal(queue);
    cuda_queueUnlock(queue);
#if defined(_WIN32) || defined(WIN32)
    WaitForSingleObject(queue->worker, INFINITE);
    CloseHandle(queue->worker);
#else
    pthread_join(queue->worker, NULL);
#endif
  }

  cuda_destroyHeld(queue);

  if (cuda_push(queue->driver, queue->context) == GPU_OK) {
    for (command = queue->commands; command; command = next) {
      next = command->allNext;
      cuda__releaseDispatches(command);

      cuda_destroyCounts(command);

      if (command->completion) {
        (void)queue->driver->eventDestroy(command->completion);
      }

      free(command->maps);
      free(command->paramData);
      free(command->dispatches);
      free(command->copies);
      free(command);
    }

    cuda_destroyUploads(queue);

    if (queue->order) {
      (void)queue->driver->eventDestroy(queue->order);
    }

    if (queue->stream) {
      (void)queue->driver->streamDestroy(queue->stream);
    }

    cuda_pop(queue->driver);
  }

#if defined(_WIN32) || defined(WIN32)
  DeleteCriticalSection(&queue->lock);
  DeleteCriticalSection(&queue->submitLock);
#else
  pthread_cond_destroy(&queue->condition);
  pthread_mutex_destroy(&queue->lock);
  pthread_mutex_destroy(&queue->submitLock);
#endif
  memset(queue, 0, sizeof(*queue));
}

static bool
cuda__initLocks(GPUQueueCuda *queue) {
#if defined(_WIN32) || defined(WIN32)
  InitializeCriticalSection(&queue->submitLock); /* recursive as it is */
  InitializeCriticalSection(&queue->lock);
  InitializeConditionVariable(&queue->condition);

  return true;
#else
  pthread_mutexattr_t recursive;
  bool                ready;

  if (pthread_mutexattr_init(&recursive) != 0)
    return false;

  ready = pthread_mutexattr_settype(&recursive, PTHREAD_MUTEX_RECURSIVE) == 0
          && pthread_mutex_init(&queue->submitLock, &recursive) == 0;
  pthread_mutexattr_destroy(&recursive);

  if (!ready)
    return false;

  if (pthread_mutex_init(&queue->lock, NULL) != 0) {
    pthread_mutex_destroy(&queue->submitLock);
    return false;
  }

  if (pthread_cond_init(&queue->condition, NULL) != 0) {
    pthread_mutex_destroy(&queue->lock);
    pthread_mutex_destroy(&queue->submitLock);
    return false;
  }

  return true;
#endif
}

static bool
cuda__initQueue(GPUDevice     *device,
                GPUDeviceCuda *native,
                GPUQueueCuda  *queue) {
  GPUCommandCuda *command;
  CUresult        result;
  uint32_t        i;

  queue->driver        = native->driver;
  queue->context       = native->context;
  queue->queue._priv   = queue;
  queue->queue._device = device;
  queue->queue.bits    = GPU_QUEUE_COMPUTE_BIT;

  if (!cuda__initLocks(queue))
    return false;

  result = native->driver->streamCreate(&queue->stream,
                                        CU_STREAM_NON_BLOCKING);

  if (result == CUDA_SUCCESS) {
    result = native->driver->eventCreate(&queue->order,
                                         CU_EVENT_DISABLE_TIMING);
  }

  if (result != CUDA_SUCCESS) {
    cuda__destroyQueue(queue);
    return false;
  }

  for (i = 0u; i < CUDA_COMMAND_SLOT_COUNT; i++) {
    if (!(command = cuda_createCommand(queue))) {
      cuda__destroyQueue(queue);
      return false;
    }

    command->next       = queue->freeCommands;
    queue->freeCommands = command;
  }

#if defined(_WIN32) || defined(WIN32)
  if (!(queue->worker = CreateThread(NULL,
                                     0u,
                                     cuda__completionThread,
                                     queue,
                                     0u,
                                     NULL))) {
    cuda__destroyQueue(queue);
    return false;
  }

  queue->workerStarted = true;
#else
  if (pthread_create(&queue->worker,
                     NULL,
                     cuda__completionThread,
                     queue) != 0) {
    memset(&queue->worker, 0, sizeof(queue->worker));
    cuda__destroyQueue(queue);
    return false;
  }

  queue->workerStarted = true;
#endif

  return true;
}

static GPUAdapter*
cuda_getAvailableAdapters(GPUInstance *__restrict inst,
                          uint32_t                maxNumberOfItems) {
  GPUAdapter *head;
  GPUAdapter *tail;
  GPUCUDA    *driver;
  uint32_t    emitted;
  int         count;
  int         ordinal;

  driver = cuda_driver();

  if (!driver || maxNumberOfItems == 0u
      || driver->deviceGetCount(&count) != CUDA_SUCCESS || count <= 0) {
    return NULL;
  }

  head    = NULL;
  tail    = NULL;
  emitted = 0u;

  for (ordinal = 0; ordinal < count && emitted < maxNumberOfItems; ordinal++) {
    GPUAdapterCuda  candidate = {0};
    GPUAdapterCuda *native;
    GPUAdapter     *adapter;

    candidate.driver  = driver;
    candidate.ordinal = ordinal;

    if (driver->deviceGet(&candidate.device, ordinal) != CUDA_SUCCESS
        || driver->deviceGetName(candidate.name,
                                 (int)sizeof(candidate.name),
                                 candidate.device) != CUDA_SUCCESS
        || driver->deviceGetUuid(&candidate.uuid,
                                 candidate.device) != CUDA_SUCCESS) {
      continue;
    }

    candidate.name[sizeof(candidate.name) - 1u] = '\0';

    if (driver->deviceGetAttribute(&candidate.computeMajor,
                                   CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                   candidate.device) != CUDA_SUCCESS
        || driver->deviceGetAttribute(&candidate.computeMinor,
                                      CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                      candidate.device) != CUDA_SUCCESS
        || driver->deviceGetAttribute(&candidate.maxThreadsPerBlock,
                                      CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                      candidate.device) != CUDA_SUCCESS
        || driver->deviceGetAttribute(&candidate.warpSize,
                                      CU_DEVICE_ATTRIBUTE_WARP_SIZE,
                                      candidate.device) != CUDA_SUCCESS
        || driver->deviceGetAttribute(&candidate.maxBlockDim[0],
                                      CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X,
                                      candidate.device) != CUDA_SUCCESS
        || driver->deviceGetAttribute(&candidate.maxBlockDim[1],
                                      CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
                                      candidate.device) != CUDA_SUCCESS
        || driver->deviceGetAttribute(&candidate.maxBlockDim[2],
                                      CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z,
                                      candidate.device) != CUDA_SUCCESS
        || driver->deviceGetAttribute(&candidate.maxGridDim[0],
                                      CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                      candidate.device) != CUDA_SUCCESS
        || driver->deviceGetAttribute(&candidate.maxGridDim[1],
                                      CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
                                      candidate.device) != CUDA_SUCCESS
        || driver->deviceGetAttribute(&candidate.maxGridDim[2],
                                      CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
                                      candidate.device) != CUDA_SUCCESS
        || candidate.computeMajor <= 0 || candidate.computeMinor < 0
        || candidate.maxThreadsPerBlock <= 0 || candidate.warpSize <= 0
        || candidate.maxBlockDim[0] <= 0 || candidate.maxBlockDim[1] <= 0
        || candidate.maxBlockDim[2] <= 0 || candidate.maxGridDim[0] <= 0
        || candidate.maxGridDim[1] <= 0 || candidate.maxGridDim[2] <= 0) {
      continue;
    }

    (void)driver->deviceGetAttribute(&candidate.unifiedAddressing,
                                     CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,
                                     candidate.device);
    (void)driver->deviceGetAttribute(&candidate.clusterLaunch,
                                     CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH,
                                     candidate.device);
    (void)driver->deviceGetAttribute(&candidate.tensorMaps,
                                     CU_DEVICE_ATTRIBUTE_TENSOR_MAP_ACCESS,
                                     candidate.device);
    (void)driver->deviceGetAttribute(&candidate.syncDomains,
                                     CU_DEVICE_ATTRIBUTE_MEM_SYNC_DOMAIN_COUNT,
                                     candidate.device);
    (void)driver->deviceGetAttribute(&candidate.memoryPools,
                                     CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
                                     candidate.device);

    adapter = calloc(1, sizeof(*adapter));
    native  = malloc(sizeof(*native));

    if (!adapter || !native) {
      free(native);
      free(adapter);
      break;
    }

    *native = candidate;

    adapter->inst  = inst;
    adapter->_priv = native;

    if (tail) {
      tail->next = adapter;
    } else {
      head = adapter;
    }

    tail = adapter;
    emitted++;
  }

  return head;
}

static GPUAdapter*
cuda_selectAdapter(GPUInstance *__restrict inst,
                   GPUAdapter  *__restrict adapters,
                   GPUPowerPreference      powerPreference) {
  GPU__UNUSED(inst);
  GPU__UNUSED(powerPreference);
  return adapters;
}

static void
cuda_destroyAdapter(GPUAdapter *__restrict adapter) {
  if (adapter) {
    free(adapter->_priv);
    free(adapter);
  }
}

static GPUResult
cuda_getAdapterProperties(const GPUAdapter     *__restrict adapter,
                          GPUAdapterProperties *__restrict outProperties) {
  GPUAdapterCuda *native;

  native = cuda_adapter(adapter);

  if (!native || !outProperties) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  memset(outProperties, 0, sizeof(*outProperties));
  outProperties->name           = native->name;
  outProperties->backend        = GPU_BACKEND_CUDA;
  outProperties->type           = GPU_ADAPTER_TYPE_DISCRETE;
  outProperties->executionFlags = GPU_EXECUTION_COMPUTE_BIT;

  return GPU_OK;
}

static GPUResult
cuda_getAdapterIdentity(const GPUAdapter   *__restrict adapter,
                        GPUAdapterIdentity *__restrict outIdentity) {
#if defined(_WIN32) || defined(WIN32)
  char            luid[8];
#endif
  GPUAdapterCuda *native;
#if defined(_WIN32) || defined(WIN32)
  unsigned int    nodeMask;
#endif

  native = cuda_adapter(adapter);

  if (!native || !outIdentity) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  memset(outIdentity, 0, sizeof(*outIdentity));
  memcpy(outIdentity->deviceUUID,
         native->uuid.bytes,
         sizeof(outIdentity->deviceUUID));
  outIdentity->validFlags = GPU_ADAPTER_IDENTITY_UUID_BIT;
#if defined(_WIN32) || defined(WIN32)
  if (native->driver->deviceGetLuid) {
    nodeMask = 0u;

    if (native->driver->deviceGetLuid(luid,
                                      &nodeMask,
                                      native->device) == CUDA_SUCCESS) {
      memcpy(&outIdentity->luid, luid, sizeof(luid));
      outIdentity->luidNodeMask = nodeMask;
      outIdentity->validFlags  |= GPU_ADAPTER_IDENTITY_LUID_BIT;
    }
  }
#endif

  return GPU_OK;
}

static bool
cuda_hasSubgroups(const GPUAdapterCuda *adapter) {
  return adapter && adapter->computeMajor >= 3 && adapter->warpSize == 32;
}

static bool
cuda_hasShaderF16(const GPUAdapterCuda *adapter) {
  return adapter
         && (adapter->computeMajor > 5
             || (adapter->computeMajor == 5 && adapter->computeMinor >= 3));
}

static bool
cuda_hasSubgroupMatrix(const GPUAdapterCuda *adapter) {
  return cuda_hasSubgroups(adapter) && adapter->computeMajor >= 7;
}

static bool
cuda_hasAtomic64(const GPUAdapterCuda *adapter) {
  return adapter && adapter->computeMajor >= 5;
}

static bool
cuda_hasShaderSubgroupClock(const GPUAdapterCuda *adapter) {
  return adapter && adapter->computeMajor >= 2;
}

static bool
cuda_hasShaderDeviceClock(const GPUAdapterCuda *adapter) {
  return adapter && adapter->computeMajor >= 3;
}

static bool
cuda_hasComputeDerivatives(const GPUAdapterCuda *adapter) {
  return cuda_hasSubgroups(adapter) && adapter->computeMajor >= 7;
}

/* the upload buffers are the host's and the device's at once */
static bool
cuda_hasThreadedUploads(const GPUAdapterCuda *adapter) {
  return adapter && adapter->driver->memHostAlloc && adapter->driver->memFreeHost
         && adapter->driver->memHostGetDevicePointer;
}

static bool
cuda_supportsFeature(const GPUAdapter *__restrict adapter,
                     GPUFeature                   feature) {
  GPUAdapterCuda *native;

  native = cuda_adapter(adapter);

  if (!native) {
    return false;
  }

  switch (feature) {
    case GPU_FEATURE_COMPUTE:
    case GPU_FEATURE_DESCRIPTOR_INDEXING:
      return true;

    case GPU_FEATURE_SUBGROUPS:
      return cuda_hasSubgroups(native);

    case GPU_FEATURE_SHADER_F16:
      return cuda_hasShaderF16(native);

    case GPU_FEATURE_SUBGROUP_MATRIX:
      return cuda_hasSubgroupMatrix(native);

    case GPU_FEATURE_ATOMIC64:
      return cuda_hasAtomic64(native);

    case GPU_FEATURE_TENSOR_UNITS_EXT:
      return native->computeMajor >= 8;

    case GPU_FEATURE_SHADER_SUBGROUP_CLOCK:
      return cuda_hasShaderSubgroupClock(native);

    case GPU_FEATURE_SHADER_DEVICE_CLOCK:
      return cuda_hasShaderDeviceClock(native);

    case GPU_FEATURE_COMPUTE_DERIVATIVES_QUADS:
    case GPU_FEATURE_COMPUTE_DERIVATIVES_LINEAR:
      return cuda_hasComputeDerivatives(native);

    case GPU_FEATURE_BUFFER_DEVICE_ADDRESS:
      return native->unifiedAddressing != 0;

    case GPU_FEATURE_THREADED_UPLOADS:
      return cuda_hasThreadedUploads(native);

    default:
      return false;
  }
}

static bool
cuda_supportsSubgroupOperations(const GPUAdapter     *__restrict adapter,
                                GPUShaderStageFlags              stage,
                                GPUBackendSubgroupOperationFlags operations) {
  GPUAdapterCuda                        *native;
  const GPUBackendSubgroupOperationFlags supported = GPU_BACKEND_SUBGROUP_OPERATION_BASIC_BIT
                                                     | GPU_BACKEND_SUBGROUP_OPERATION_SHUFFLE_BIT
                                                     | GPU_BACKEND_SUBGROUP_OPERATION_SHUFFLE_RELATIVE_BIT
                                                     | GPU_BACKEND_SUBGROUP_OPERATION_ARITHMETIC_BIT
                                                     | GPU_BACKEND_SUBGROUP_OPERATION_BALLOT_BIT
                                                     | GPU_BACKEND_SUBGROUP_OPERATION_VOTE_BIT;

  native = cuda_adapter(adapter);

  return cuda_hasSubgroups(native) && stage == GPU_SHADER_STAGE_COMPUTE_BIT
         && operations != 0u && (operations & ~supported) == 0u;
}

static void
cuda_getLimits(const GPUAdapter *__restrict adapter,
               GPULimits        *__restrict outLimits) {
  GPUAdapterCuda *native;

  native = cuda_adapter(adapter);

  if (!native || !outLimits) {
    return;
  }

  outLimits->maxBindGroups                   = GPU_ENCODER_MAX_BIND_GROUPS;
  outLimits->maxBindingsPerGroup             = 64u;
  outLimits->minUniformBufferOffsetAlignment = 1u;
  outLimits->minStorageBufferOffsetAlignment = 1u;
  outLimits->maxColorAttachments             = 0u;
  outLimits->maxComputeWorkgroupSizeX        = (uint32_t)native->maxBlockDim[0];
  outLimits->maxComputeWorkgroupSizeY        = (uint32_t)native->maxBlockDim[1];
  outLimits->maxComputeWorkgroupSizeZ        = (uint32_t)native->maxBlockDim[2];
  outLimits->maxPushConstantSizeBytes        = CUDA_MAX_PUSH_CONSTANT_BYTES;
  outLimits->maxSamplerAnisotropy            = CUDA_MAX_SAMPLER_ANISOTROPY;

  if (cuda_hasSubgroups(native)) {
    outLimits->minSubgroupSize = (uint32_t)native->warpSize;
    outLimits->maxSubgroupSize = (uint32_t)native->warpSize;
  }
}

static void
cuda_getFormatCapabilities(const GPUAdapter      *__restrict adapter,
                           GPUFormat                         format,
                           GPUFormatCapabilities *__restrict outCapabilities) {
  GPUCudaFormatInfo info;

  if (outCapabilities) {
    memset(outCapabilities, 0, sizeof(*outCapabilities));

    if (cuda_adapter(adapter) && cuda_formatInfo(format, &info)) {
      outCapabilities->supportedSampleCounts = GPU_SAMPLE_COUNT_1_BIT;
      outCapabilities->sampled               = (info.flags & GPU_CUDA_FORMAT_SAMPLED_BIT) != 0u;
      outCapabilities->filterable            = (info.flags & GPU_CUDA_FORMAT_FILTERABLE_BIT) != 0u;
      outCapabilities->storage               = (info.flags & GPU_CUDA_FORMAT_STORAGE_BIT) != 0u;
      /* surfaces load and store (so storageAlwaysReadWrite) */
      outCapabilities->storageReadWrite      = outCapabilities->storage;
    }
  }
}

static GPUResult
cuda_getSubgroupMatrixProperties(const GPUAdapter               *__restrict adapter,
                                 uint32_t                       *__restrict inoutPropertyCount,
                                 GPUSubgroupMatrixPropertiesEXT *__restrict outProperties) {
  GPUAdapterCuda *native;
  uint32_t        capacity;

  native = cuda_adapter(adapter);

  if (!native || !inoutPropertyCount) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!cuda_hasSubgroupMatrix(native)) {
    *inoutPropertyCount = 0u;
    return GPU_ERROR_UNSUPPORTED;
  }

  capacity            = *inoutPropertyCount;
  *inoutPropertyCount = 1u;

  if (outProperties && capacity > 0u) {
    memset(outProperties, 0, sizeof(*outProperties));
    outProperties->m          = 16u;
    outProperties->n          = 16u;
    outProperties->k          = 16u;
    outProperties->aType      = GPU_SUBGROUP_MATRIX_COMPONENT_F16_EXT;
    outProperties->bType      = GPU_SUBGROUP_MATRIX_COMPONENT_F16_EXT;
    outProperties->cType      = GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT;
    outProperties->resultType = GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT;
    outProperties->stages     = GPU_SHADER_STAGE_COMPUTE_BIT;
    outProperties->scope      = GPU_SUBGROUP_MATRIX_SCOPE_SUBGROUP_EXT;
  }

  return outProperties && capacity == 0u ? GPU_ERROR_INSUFFICIENT_CAPACITY : GPU_OK;
}

static GPUDevice*
cuda_createDevice(GPUAdapter   *__restrict adapter,
                  const GPUQueueCreateInfo queueInfos[],
                  uint32_t                 queueInfoCount,
                  uint64_t                 enabledFeatureMask) {
  GPUAdapterCuda *adapterNative;
  GPUDeviceCuda  *native;
  GPUDevice      *device;
  uint64_t        supportedMask;
  uint32_t        queueCount;
  CUresult        result;

  adapterNative = cuda_adapter(adapter);
  supportedMask = (1ull << GPU_FEATURE_COMPUTE) |
                  (1ull << GPU_FEATURE_DESCRIPTOR_INDEXING);

  if (cuda_hasSubgroups(adapterNative)) {
    supportedMask |= 1ull << GPU_FEATURE_SUBGROUPS;
  }

  if (cuda_hasShaderF16(adapterNative)) {
    supportedMask |= 1ull << GPU_FEATURE_SHADER_F16;
  }

  if (cuda_hasSubgroupMatrix(adapterNative)) {
    supportedMask |= 1ull << GPU_FEATURE_SUBGROUP_MATRIX;
  }

  if (cuda_hasAtomic64(adapterNative)) {
    supportedMask |= 1ull << GPU_FEATURE_ATOMIC64;
  }

  if (cuda_hasShaderSubgroupClock(adapterNative)) {
    supportedMask |= 1ull << GPU_FEATURE_SHADER_SUBGROUP_CLOCK;
  }

  if (cuda_hasShaderDeviceClock(adapterNative)) {
    supportedMask |= 1ull << GPU_FEATURE_SHADER_DEVICE_CLOCK;
  }

  if (cuda_hasComputeDerivatives(adapterNative)) {
    supportedMask |= 1ull << GPU_FEATURE_COMPUTE_DERIVATIVES_QUADS;
    supportedMask |= 1ull << GPU_FEATURE_COMPUTE_DERIVATIVES_LINEAR;
  }

  if (adapterNative && adapterNative->unifiedAddressing != 0) {
    supportedMask |= 1ull << GPU_FEATURE_BUFFER_DEVICE_ADDRESS;
  }

  if (cuda_hasThreadedUploads(adapterNative)) {
    supportedMask |= 1ull << GPU_FEATURE_THREADED_UPLOADS;
  }

  if (!adapterNative || (enabledFeatureMask & ~supportedMask) != 0u) {
    return NULL;
  }

  queueCount = queueInfoCount == 0u ? 1u : 0u;

  for (uint32_t i = 0u; i < queueInfoCount; i++) {
    if (queueInfos[i].flags != GPU_QUEUE_COMPUTE_BIT
        || ((uint32_t)queueInfos[i].optionalFlags & ~(uint32_t)GPU_QUEUE_COMPUTE_BIT) != 0u
        || queueInfos[i].count > CUDA_MAX_QUEUE_COUNT - queueCount) {
      return NULL;
    }

    queueCount += queueInfos[i].count;
  }

  if (queueCount == 0u || queueCount > CUDA_MAX_QUEUE_COUNT) {
    return NULL;
  }

  device = calloc(1, sizeof(*device));
  native = calloc(1, sizeof(*native));

  if (!device || !native) {
    free(native);
    free(device);
    return NULL;
  }

  if (!(native->queues = calloc(queueCount, sizeof(*native->queues)))) {
    free(native);
    free(device);
    return NULL;
  }

  native->driver             = adapterNative->driver;
  native->cudaDevice         = adapterNative->device;
  native->queueCount         = queueCount;
  native->maxThreadsPerBlock = (uint32_t)adapterNative->maxThreadsPerBlock;
  native->clusterLaunch      = adapterNative->clusterLaunch != 0 && adapterNative->driver->launchKernelEx
                               && adapterNative->driver->functionGetAttribute;
  native->tensorMaps         = adapterNative->tensorMaps != 0 && adapterNative->driver->tensorMapEncodeTiled;
  native->remoteDomain       = adapterNative->syncDomains > 1 && adapterNative->driver->launchKernelEx;
  native->streamFrees        = adapterNative->memoryPools != 0 && adapterNative->driver->memFreeAsync;

  for (uint32_t i = 0u; i < 3u; i++) {
    native->maxBlockDim[i] = (uint32_t)adapterNative->maxBlockDim[i];
    native->maxGridDim[i]  = (uint32_t)adapterNative->maxGridDim[i];
  }

  device->_priv         = native;
  device->inst          = adapter->inst;
  device->adapter       = adapter;
  device->queueFamilies = GPU_QUEUE_COMPUTE_BIT;

  device->uslTargetArchitecture = (uint32_t)(adapterNative->computeMajor * 10 + adapterNative->computeMinor);
  device->uslTargetVersion      = uslCUDAPTXVersion(adapterNative->driver->driverVersion);
  device->uslTensorMaps         = native->tensorMaps;
  device->uslCluster            = cuda__clusterSize(native);

  if (device->uslTargetVersion == 0u) {
    free(native->queues);
    free(native);
    free(device);
    return NULL;
  }

  device->uslBoundedDescriptorIndexing = (enabledFeatureMask & (1ull << GPU_FEATURE_DESCRIPTOR_INDEXING)) != 0u;

  result = native->driver->primaryCtxRetain(&native->context,
                                            native->cudaDevice);

  if (result != CUDA_SUCCESS
      || cuda_push(native->driver, native->context) != GPU_OK) {
    if (result == CUDA_SUCCESS) {
      (void)native->driver->primaryCtxRelease(native->cudaDevice);
    }

    free(native->queues);
    free(native);
    free(device);
    return NULL;
  }

  if (!gpuRetireInit(&native->retire, native)) {
    cuda_pop(native->driver);
    (void)native->driver->primaryCtxRelease(native->cudaDevice);
    free(native->queues);
    free(native);
    free(device);
    return NULL;
  }

  for (uint32_t i = 0u; i < queueCount; i++) {
    native->queueList[i] = &native->queues[i].queue;
  }

  for (uint32_t i = 0u; i < queueCount; i++) {
    if (!cuda__initQueue(device, native, &native->queues[i])) {
      cuda_pop(native->driver);

      for (uint32_t j = 0u; j < i; j++) {
        cuda__destroyQueue(&native->queues[j]);
      }

      gpuRetireDestroy(&native->retire);
      (void)native->driver->primaryCtxRelease(native->cudaDevice);
      free(native->queues);
      free(native);
      free(device);
      return NULL;
    }
  }

  cuda_pop(native->driver);
  cuda_initResourcePool(native);

  return device;
}

static GPUResult
cuda_waitIdle(GPUDevice *__restrict device) {
  GPUDeviceCuda *native;
  GPUQueueCuda  *queue;
  uint64_t       written;
  GPUResult      result;
  CUresult       cudaResult;
  CUresult       failure;
  uint32_t       i;

  native = cuda_device(device);

  if (!native) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  result = GPU_OK;

  for (i = 0u; i < native->queueCount; i++) {
    queue = &native->queues[i];
    cuda_queueLock(queue);
    cuda_drainQueue(queue);

    if (cuda_push(native->driver, native->context) != GPU_OK) {
      cuda_queueUnlock(queue);
      result = GPU_ERROR_BACKEND_FAILURE;
      continue;
    }

    failure    = cuda_heldFailure(queue);
    cudaResult = native->driver->streamSynchronize(queue->stream);
    cuda_pop(native->driver);
    written = 0u;

    if (cudaResult == CUDA_SUCCESS) {
      written            = queue->writeSerial;
      queue->writeSerial = 0u;
    }

    cuda_queueUnlock(queue);

    if (cudaResult != CUDA_SUCCESS || (cudaResult = failure) != CUDA_SUCCESS) {
      cuda_report(device, cudaResult, "stream synchronization");
      result = GPU_ERROR_BACKEND_FAILURE;
    }

    /* writes that no submit came after are done too */
    gpuRetireQueueDone(&native->retire, native->queueList, native->queueCount, &queue->queue, written);
  }

  for (i = 0u; i < native->queueCount; i++) {
    queue = &native->queues[i];
    cuda_queueLock(queue);

    while (queue->pendingCount > 0u) {
      cuda_queueWait(queue);
    }

    cuda_queueUnlock(queue);
  }

  /* idle: pooled blocks nothing lives in go back */
  if (result == GPU_OK)
    cuda_trimResourcePool(native, true);

  return result;
}

static void
cuda_destroyDevice(GPUDevice *__restrict device) {
  GPUDeviceCuda *native;
  uint32_t       i;

  native = cuda_device(device);

  if (!native) {
    free(device);
    return;
  }

  /* idle (GPUDestroyDevice waited): what waits goes back to the pool first */
  gpuRetireFinish(&native->retire);
  cuda_destroyResourcePool(native);

  for (i = 0u; i < native->queueCount; i++) {
    cuda__destroyQueue(&native->queues[i]);
  }

  gpuRetireDestroy(&native->retire);

  if (native->freeStream && cuda_push(native->driver, native->context) == GPU_OK) {
    (void)native->driver->streamDestroy(native->freeStream);
    cuda_pop(native->driver);
  }

  (void)native->driver->primaryCtxRelease(native->cudaDevice);
  free(native->queues);
  free(native);
  free(device);
}

void
cuda_queueLock(GPUQueueCuda *queue) {
#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&queue->lock);
#else
  pthread_mutex_lock(&queue->lock);
#endif
}

bool
cuda_queueTryLock(GPUQueueCuda *queue) {
#if defined(_WIN32) || defined(WIN32)
  return TryEnterCriticalSection(&queue->lock) != 0;
#else
  return pthread_mutex_trylock(&queue->lock) == 0;
#endif
}

void
cuda_queueUnlock(GPUQueueCuda *queue) {
#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(&queue->lock);
#else
  pthread_mutex_unlock(&queue->lock);
#endif
}

void
cuda_queueSignal(GPUQueueCuda *queue) {
#if defined(_WIN32) || defined(WIN32)
  WakeAllConditionVariable(&queue->condition);
#else
  pthread_cond_broadcast(&queue->condition);
#endif
}

void
cuda_queueWait(GPUQueueCuda *queue) {
#if defined(_WIN32) || defined(WIN32)
  SleepConditionVariableCS(&queue->condition, &queue->lock, INFINITE);
#else
  pthread_cond_wait(&queue->condition, &queue->lock);
#endif
}

GPUCommandCuda*
cuda_createCommand(GPUQueueCuda *queue) {
  GPUCommandCuda *command;

  if (!queue || !queue->driver) {
    return NULL;
  }

  if (!(command = calloc(1, sizeof(*command)))) {
    return NULL;
  }

  command->owner            = queue;
  command->command._priv    = command;
  command->command._queue   = &queue->queue;
  command->dispatchCapacity = CUDA_INITIAL_DISPATCH_CAPACITY;
  command->dispatches       = calloc(command->dispatchCapacity,
                                     sizeof(*command->dispatches));

  if (!command->dispatches
      || queue->driver->eventCreate(&command->completion,
                                    CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
    free(command->dispatches);
    free(command);
    return NULL;
  }

  cuda_queueLock(queue);
  command->allNext = queue->commands;
  queue->commands  = command;
  cuda_queueUnlock(queue);

  return command;
}

void
cuda_recycleCommand(GPUCommandBuffer *cmdb) {
  GPUCommandCuda *command;
  GPUQueueCuda   *queue;

  command = cuda_command(cmdb);
  queue   = command ? command->owner : NULL;

  if (!command || !queue) {
    return;
  }

  cuda__releaseDispatches(command);
  cuda_queueLock(queue);
  command->next       = queue->freeCommands;
  queue->freeCommands = command;

  if (command->pending && queue->pendingCount > 0u) {
    queue->pendingCount--;
  }

  command->pending = false;
  cuda_queueSignal(queue);
  cuda_queueUnlock(queue);
}

void
cuda_initDevice(GPUDeviceApi *api) {
  api->getAvailableAdapters        = cuda_getAvailableAdapters;
  api->selectAdapter               = cuda_selectAdapter;
  api->destroyAdapter              = cuda_destroyAdapter;
  api->getAdapterProperties        = cuda_getAdapterProperties;
  api->getAdapterIdentity          = cuda_getAdapterIdentity;
  api->supportsFeature             = cuda_supportsFeature;
  api->supportsSubgroupOperations  = cuda_supportsSubgroupOperations;
  api->getLimits                   = cuda_getLimits;
  api->getFormatCapabilities       = cuda_getFormatCapabilities;
  api->getSubgroupMatrixProperties = cuda_getSubgroupMatrixProperties;
  api->createDevice                = cuda_createDevice;
  api->waitIdle                    = cuda_waitIdle;
  api->trim                        = cuda_trimDevice;
  api->destroyDevice               = cuda_destroyDevice;
}
