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
  CUDA_EXCHANGE_DRIVER_VERSION = 12040 /* PTX 8.4: a store of 128 bits, for all devices to see */
};

static GPUCudaLock cudaOrder = CUDA_LOCK_INIT;

static void
cuda__destroyStage(GPUCudaStage *stage) {
  uint32_t i;

  if (!stage->driver)
    return;

  /* its streams' last copies end before their events and memory go */
  if (cuda_push(stage->driver, stage->srcContext) == GPU_OK) {
    if (stage->outStream) {
      (void)stage->driver->streamSynchronize(stage->outStream);
      (void)stage->driver->streamDestroy(stage->outStream);
    }

    for (i = 0u; i < CUDA_STAGE_SLOT_COUNT; i++) {
      if (stage->out[i])
        (void)stage->driver->eventDestroy(stage->out[i]);
    }

    cuda_pop(stage->driver);
  }

  if (cuda_push(stage->driver, stage->dstContext) == GPU_OK) {
    if (stage->inStream) {
      (void)stage->driver->streamSynchronize(stage->inStream);
      (void)stage->driver->streamDestroy(stage->inStream);
    }

    for (i = 0u; i < CUDA_STAGE_SLOT_COUNT; i++) {
      if (stage->in[i])
        (void)stage->driver->eventDestroy(stage->in[i]);
    }

    if (stage->host)
      (void)stage->driver->memFreeHost(stage->host);

    cuda_pop(stage->driver);
  }

  cuda_lockDestroy(&stage->lock);
  memset(stage, 0, sizeof(*stage));
}

static CUresult
cuda__stageSide(GPUCUDA *driver, CUcontext context, CUstream *stream, CUevent *events) {
  CUresult result;
  uint32_t i;

  if ((result = driver->ctxPushCurrent(context)) != CUDA_SUCCESS)
    return result;

  result = driver->streamCreate(stream, CU_STREAM_NON_BLOCKING);

  for (i = 0u; i < CUDA_STAGE_SLOT_COUNT && result == CUDA_SUCCESS; i++) {
    result = driver->eventCreate(&events[i], CU_EVENT_DISABLE_TIMING);
  }

  cuda_pop(driver);

  return result;
}

static GPUResult
cuda__createStage(GPUDeviceGroupCuda *group, GPUCudaStage *stage, GPUDevice *src, GPUDevice *dst) {
  CUresult result;

  if (!group->driver->memHostAlloc || !group->driver->memFreeHost)
    return GPU_ERROR_UNSUPPORTED;

  if (!cuda_lockInit(&stage->lock))
    return GPU_ERROR_BACKEND_FAILURE;

  stage->driver     = group->driver;
  stage->srcContext = cuda_device(src)->context;
  stage->dstContext = cuda_device(dst)->context;

  if ((result = cuda__stageSide(group->driver, stage->srcContext, &stage->outStream, stage->out)) == CUDA_SUCCESS
      && (result = cuda__stageSide(group->driver, stage->dstContext, &stage->inStream, stage->in)) == CUDA_SUCCESS
      && (result = group->driver->ctxPushCurrent(stage->dstContext)) == CUDA_SUCCESS) {
    /* pinned for both devices */
    result = group->driver->memHostAlloc(&stage->host,
                                         (size_t)CUDA_STAGE_SLOT_COUNT * CUDA_STAGE_SLOT_BYTES,
                                         CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP);
    cuda_pop(group->driver);
  }

  if (result != CUDA_SUCCESS) {
    cuda_report(dst, result, "peer copy staging");
    cuda__destroyStage(stage);
    return result == CUDA_ERROR_OUT_OF_MEMORY ? GPU_ERROR_OUT_OF_MEMORY : GPU_ERROR_BACKEND_FAILURE;
  }

  stage->ready = true;

  return GPU_OK;
}

GPUResult
cuda_groupStage(GPUDeviceGroupCuda *group, uint32_t src, uint32_t dst, GPUCudaStage **outStage) {
  GPUCudaStage *stage;
  GPUResult     result;

  stage  = &group->peers[src * group->deviceCount + dst].stage;
  result = GPU_OK;

  cuda_lock(&group->lock);

  if (!stage->ready)
    result = cuda__createStage(group, stage, group->group->devices[src], group->group->devices[dst]);

  cuda_unlock(&group->lock);

  if (result == GPU_OK)
    *outStage = stage;

  return result;
}

/* lets device's context reach peer's memory. it stays on: the contexts are
 * the devices' primary ones, and others in the process may count on it too */
static bool
cuda__enablePeer(GPUCUDA *driver, const GPUDeviceCuda *device, const GPUDeviceCuda *peer) {
  CUresult result;
  int      canAccess;

  canAccess = 0;

  if (!driver->deviceCanAccessPeer || !driver->ctxEnablePeerAccess
      || driver->deviceCanAccessPeer(&canAccess, device->cudaDevice, peer->cudaDevice) != CUDA_SUCCESS
      || canAccess == 0 || cuda_push(driver, device->context) != GPU_OK) {
    return false;
  }

  /* too many peers is a refusal here as well: the pair's copies are staged */
  result = driver->ctxEnablePeerAccess(peer->context, 0u);
  cuda_pop(driver);

  return result == CUDA_SUCCESS || result == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED;
}

static void
cuda__peerProperties(GPUDeviceGroupCuda *group, uint32_t first, uint32_t second, const GPUCudaPeerLink *link) {
  GPUPeerPropertiesEXT *properties;
  const GPUDeviceCuda  *device;
  const GPUDeviceCuda  *peer;
  int                   value;

  properties = &group->peers[first * group->deviceCount + second].properties;
  device     = cuda_device(group->group->devices[first]);
  peer       = cuda_device(group->group->devices[second]);

  if (device->cudaDevice == peer->cudaDevice) {
    properties->link         = GPU_PEER_LINK_SAME_EXT;
    properties->busDistance  = GPU_PEER_BUS_SAME_BOARD_EXT;
    properties->directAccess = true;
    properties->atomics      = true;
    return;
  }

  properties->link         = link->link;
  properties->busDistance  = link->busDistance;
  properties->linkCount    = link->linkCount;
  properties->directAccess = cuda__enablePeer(group->driver, device, peer);

  if (!group->driver->deviceGetP2PAttribute)
    return;

  if (group->driver->deviceGetP2PAttribute(&value,
                                           CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK,
                                           device->cudaDevice,
                                           peer->cudaDevice) == CUDA_SUCCESS
      && value > 0) {
    properties->performanceRank = (uint32_t)value;
  }

  if (properties->directAccess
      && group->driver->deviceGetP2PAttribute(&value,
                                              CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC,
                                              device->cudaDevice,
                                              peer->cudaDevice) == CUDA_SUCCESS) {
    properties->atomics = value != 0;
  }
}

void
cuda_orderLock(void) {
  cuda_lock(&cudaOrder);
}

void
cuda_orderUnlock(void) {
  cuda_unlock(&cudaOrder);
}

/* shaders see each other's stores as they run, and the driver starts what it
 * is given without being asked again, and gives the next one before the last
 * is done */
static bool
cuda__concurrent(const GPUDeviceGroupEXT *group) {
  const GPUAdapterCuda *adapter;
  const char           *blocking;
  uint32_t              i;
#if defined(_WIN32) || defined(WIN32)
  int compute;
#endif

  if ((blocking = getenv("CUDA_LAUNCH_BLOCKING")) && strcmp(blocking, "0") != 0)
    return false;

  for (i = 0u; i < group->deviceCount; i++) {
    adapter = cuda_adapter(group->devices[i]->adapter);

    if (adapter->computeMajor < 7)
      return false;

#if defined(_WIN32) || defined(WIN32)
    compute = 0;

    if (adapter->driver->deviceGetAttribute(&compute, CU_DEVICE_ATTRIBUTE_TCC_DRIVER, adapter->device) != CUDA_SUCCESS
        || compute == 0) {
      return false;
    }
#endif
  }

  return true;
}

static void
cuda_destroyDeviceGroup(GPUDeviceGroupEXT *group) {
  GPUDeviceGroupCuda *native;
  uint32_t            i;

  native = cuda_group(group);
  cuda_destroyCollectiveObjects(native);
  cuda_leaveWorld(native);

  for (i = 0u; i < native->deviceCount * native->deviceCount; i++) {
    cuda__destroyStage(&native->peers[i].stage);
  }

  cuda_lockDestroy(&native->laneLock);
  cuda_lockDestroy(&native->lock);
  free(native->devices);
  free(native);
}

static GPUResult
cuda_createDeviceGroup(GPUDeviceGroupEXT *group, const GPUDeviceWorldIdEXT *world) {
  GPUDeviceGroupCuda *native;
  GPUCudaGroupDevice *devices;
  GPUCudaPeerLink    *links;
  CUuuid             *uuids;
  uint32_t            count;
  uint32_t            i;
  uint32_t            j;
  GPUResult           result;
  bool                locked;

  count = group->deviceCount;

  /* one address space over the devices: a copy's ends, a peer's pointer */
  for (i = 0u; i < count; i++) {
    if (cuda_adapter(group->devices[i]->adapter)->unifiedAddressing == 0)
      return GPU_ERROR_UNSUPPORTED;
  }

  native  = calloc(1, sizeof(*native) + (size_t)count * count * sizeof(native->peers[0]));
  devices = calloc(count, sizeof(*devices));
  links   = calloc((size_t)count * count, sizeof(*links));
  uuids   = calloc(count, sizeof(*uuids));

  locked  = native && cuda_lockInit(&native->lock);

  if (!locked || !devices || !links || !uuids || !cuda_lockInit(&native->laneLock)) {
    if (locked)
      cuda_lockDestroy(&native->lock);

    free(uuids);
    free(links);
    free(devices);
    free(native);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  native->driver      = cuda_device(group->devices[0])->driver;
  native->group       = group;
  native->devices     = devices;
  native->deviceCount = count;
  group->_priv        = native;
  group->concurrent   = cuda__concurrent(group);
  group->exchange     = group->concurrent && native->driver->driverVersion >= CUDA_EXCHANGE_DRIVER_VERSION
                        && native->driver->memsetD32Async && native->driver->memHostAlloc;

  for (i = 0u; i < count; i++) {
    uuids[i] = cuda_adapter(group->devices[i]->adapter)->uuid;
  }

  cuda_peerLinks(uuids, count, links);

  for (i = 0u; i < count; i++) {
    for (j = 0u; j < count; j++) {
      cuda__peerProperties(native, i, j, &links[i * count + j]);
    }
  }

  free(uuids);
  free(links);

  if (world && (result = cuda_joinWorld(native, world)) != GPU_OK) {
    cuda_destroyDeviceGroup(group);
    return result;
  }

  return GPU_OK;
}

static void
cuda_getPeerProperties(const GPUDeviceGroupEXT *group,
                       uint32_t                 device,
                       uint32_t                 peer,
                       GPUPeerPropertiesEXT    *outProperties) {
  *outProperties = cuda_group(group)->peers[device * group->deviceCount + peer].properties;
  outProperties->concurrentAccess = group->concurrent && outProperties->directAccess;
}

static GPUResult
cuda_createPeerBuffer(GPUDeviceGroupEXT   *group,
                      GPUBuffer           *buffer,
                      uint32_t             owner,
                      uint32_t             device,
                      GPUBuffer          **outBuffer,
                      GPUBufferUsageFlags *outUsage) {
  GPUDeviceGroupCuda *groupNative;
  GPUBufferCuda      *source;
  GPUBufferCuda      *native;
  GPUBuffer          *peer;
  GPUCudaStage       *stage;
  GPUResult           result;

  groupNative = cuda_group(group);
  source      = buffer->_priv;

  /* a peer's handle: make one from the buffer itself */
  if (!source || source->group)
    return GPU_ERROR_INVALID_ARGUMENT;

  /* another API's memory: peer access doesn't cover it */
  if (source->externalMemory)
    return GPU_ERROR_UNSUPPORTED;

  if (!source->host && !cuda_reaches(groupNative, device, owner)) {
    *outUsage = GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;

    if ((result = cuda_groupStage(groupNative, owner, device, &stage)) != GPU_OK
        || (result = cuda_groupStage(groupNative, device, owner, &stage)) != GPU_OK) {
      return result;
    }
  }

  peer   = calloc(1, sizeof(*peer));
  native = calloc(1, sizeof(*native));

  if (!peer || !native) {
    free(native);
    free(peer);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  /* its peers write it too */
  cuda_forgetContents(source);
  native->driver    = source->driver;
  native->address   = source->address;
  native->host      = source->host;
  native->group     = groupNative;
  native->owner     = owner;
  peer->_priv       = native;
  peer->_gpuAddress = source->address;
  *outBuffer        = peer;

  return GPU_OK;
}

static GPUResult
cuda_createGroupSemaphores(GPUDeviceGroupEXT            *group,
                           const GPUSemaphoreCreateInfo *info,
                           GPUSemaphore *const          *semaphores) {
  GPUSemaphoreCuda *native;
  GPUCudaTimeline  *timeline;
  uint32_t          i;

  if (!(timeline = cuda_createTimeline(cuda_group(group)->driver, group->deviceCount, info ? info->initialValue : 0u)))
    return GPU_ERROR_OUT_OF_MEMORY;

  for (i = 0u; i < group->deviceCount; i++) {
    if (!(native = calloc(1, sizeof(*native)))) {
      while (i < group->deviceCount) {
        cuda_releaseTimeline(timeline, cuda_device(group->devices[i]), i);
        i++;
      }

      for (i = 0u; i < group->deviceCount && semaphores[i]->_priv; i++) {
        cuda_releaseTimeline(timeline, cuda_device(group->devices[i]), i);
        free(semaphores[i]->_priv);
        semaphores[i]->_priv = NULL;
      }

      return GPU_ERROR_OUT_OF_MEMORY;
    }

    native->driver         = cuda_group(group)->driver;
    native->timeline       = timeline;
    native->timelineDevice = i;
    semaphores[i]->_priv   = native;
  }

  return GPU_OK;
}

void
cuda_initDeviceGroup(GPUDeviceGroupApi *api) {
  api->create            = cuda_createDeviceGroup;
  api->destroy           = cuda_destroyDeviceGroup;
  api->createWorldId     = cuda_createWorldId;
  api->checkWorld        = cuda_checkWorld;
  api->getPeerProperties = cuda_getPeerProperties;
  api->createPeerBuffer  = cuda_createPeerBuffer;
  api->createSemaphores  = cuda_createGroupSemaphores;
  api->submit            = cuda_submitGroup;
  api->createCollective  = cuda_createCollective;
  api->destroyCollective = cuda_destroyCollective;
  api->submitCollective  = cuda_submitCollective;
}
