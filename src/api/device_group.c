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

#include "buffer_internal.h"
#include "cmdqueue_internal.h"
#include "device_group_internal.h"

GPU_EXPORT
GPUResult
GPUCreateDeviceWorldIdEXT(GPUDevice *device, GPUDeviceWorldIdEXT *outId) {
  GPUApi *api;

  if (!outId)
    return GPU_ERROR_INVALID_ARGUMENT;

  memset(outId, 0, sizeof(*outId));

  if (!device)
    return GPU_ERROR_INVALID_ARGUMENT;

  if (!(api = deviceApi(device)) || !api->deviceGroup.createWorldId)
    return GPU_ERROR_UNSUPPORTED;

  return api->deviceGroup.createWorldId(device, outId);
}

/* the world in the chain, or NULL. false: something else, or not a world */
static bool
deviceGroupWorld(const GPUDeviceGroupCreateInfoEXT *info, const GPUDeviceWorldInfoEXT **outWorld, GPUResult *outError) {
  const GPUDeviceWorldInfoEXT *world;

  *outWorld = NULL;

  if (!info->chain.pNext)
    return true;

  world = info->chain.pNext;

  if (world->chain.sType != GPU_STRUCTURE_TYPE_DEVICE_WORLD_INFO_EXT || world->chain.pNext) {
    *outError = GPU_ERROR_UNSUPPORTED;
    return false;
  }

  if ((world->chain.structSize != 0u && world->chain.structSize < sizeof(*world))
      || world->rankCount < info->deviceCount || world->firstRank > world->rankCount - info->deviceCount) {
    *outError = GPU_ERROR_INVALID_ARGUMENT;
    return false;
  }

  *outWorld = world;

  return true;
}

GPU_EXPORT
GPUResult
GPUCreateDeviceGroupEXT(const GPUDeviceGroupCreateInfoEXT *info, GPUDeviceGroupEXT **outGroup) {
  const GPUDeviceWorldInfoEXT *world;
  GPUDeviceGroupEXT           *group;
  GPUApi                      *api;
  GPUResult                    result;
  uint32_t                     i;

  if (!outGroup)
    return GPU_ERROR_INVALID_ARGUMENT;

  *outGroup = NULL;

  if (!info || !info->ppDevices || info->deviceCount == 0u || !info->ppDevices[0]
      || (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
          && info->chain.sType != GPU_STRUCTURE_TYPE_DEVICE_GROUP_CREATE_INFO_EXT)
      || (info->chain.structSize != 0u && info->chain.structSize < sizeof(*info))) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!deviceGroupWorld(info, &world, &result))
    return result;

  if (info->deviceCount > GPU_DEVICE_GROUP_MAX_DEVICES
      || !(api = deviceApi(info->ppDevices[0]))
      || !api->deviceGroup.create || !api->deviceGroup.destroy) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(group = calloc(1, sizeof(*group) + info->deviceCount * sizeof(group->devices[0]))))
    return GPU_ERROR_OUT_OF_MEMORY;

  group->api = api;

  for (i = 0u; i < info->deviceCount; i++) {
    if (!info->ppDevices[i] || deviceGroupIndex(group, info->ppDevices[i]) != UINT32_MAX) {
      free(group);
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    if (deviceApi(info->ppDevices[i]) != api) {
      free(group);
      return GPU_ERROR_UNSUPPORTED;
    }

    group->devices[group->deviceCount++] = info->ppDevices[i];
  }

  group->rankCount = world ? world->rankCount : group->deviceCount;
  group->firstRank = world ? world->firstRank : 0u;

  if (deviceGroupRemote(group) && !api->deviceGroup.createWorldId) {
    free(group);
    return GPU_ERROR_UNSUPPORTED;
  }

  result = api->deviceGroup.create(group, deviceGroupRemote(group) ? &world->id : NULL);

  if (result != GPU_OK) {
    free(group);
    return result;
  }

  *outGroup = group;

  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroyDeviceGroupEXT(GPUDeviceGroupEXT *group) {
  if (!group)
    return;

  group->api->deviceGroup.destroy(group);
  free(group);
}

GPU_EXPORT
GPUResult
GPUCheckDeviceWorldEXT(GPUDeviceGroupEXT *group) {
  if (!group)
    return GPU_ERROR_INVALID_ARGUMENT;

  return group->api->deviceGroup.checkWorld ? group->api->deviceGroup.checkWorld(group) : GPU_OK;
}

GPU_EXPORT
GPUResult
GPUGetPeerPropertiesEXT(const GPUDeviceGroupEXT *group,
                        uint32_t                 deviceIndex,
                        uint32_t                 peerIndex,
                        GPUPeerPropertiesEXT    *outProperties) {
  if (!outProperties)
    return GPU_ERROR_INVALID_ARGUMENT;

  memset(outProperties, 0, sizeof(*outProperties));

  if (!group || deviceIndex >= group->deviceCount || peerIndex >= group->deviceCount)
    return GPU_ERROR_INVALID_ARGUMENT;

  group->api->deviceGroup.getPeerProperties(group, deviceIndex, peerIndex, outProperties);

  return GPU_OK;
}

GPU_EXPORT
GPUResult
GPUCreatePeerBufferEXT(GPUDeviceGroupEXT *group,
                       GPUBuffer         *buffer,
                       uint32_t           deviceIndex,
                       GPUBuffer        **outBuffer) {
  GPUBufferUsageFlags usage;
  GPUResult           result;
  uint32_t            owner;

  if (!outBuffer)
    return GPU_ERROR_INVALID_ARGUMENT;

  *outBuffer = NULL;

  if (!group || !buffer || deviceIndex >= group->deviceCount
      || (owner = deviceGroupIndex(group, buffer->device)) == UINT32_MAX || owner == deviceIndex) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  usage  = buffer->usage;
  result = group->api->deviceGroup.createPeerBuffer(group, buffer, owner, deviceIndex, outBuffer, &usage);

  if (result != GPU_OK)
    return result;

  (*outBuffer)->device    = group->devices[deviceIndex];
  (*outBuffer)->sizeBytes = buffer->sizeBytes;
  (*outBuffer)->usage     = buffer->usage & usage;

  return GPU_OK;
}

GPU_EXPORT
GPUResult
GPUCreateGroupSemaphoreEXT(GPUDeviceGroupEXT            *group,
                           const GPUSemaphoreCreateInfo *info,
                           GPUSemaphore                **outSemaphores) {
  GPUResult result;
  uint32_t  i;

  if (!group || !outSemaphores)
    return GPU_ERROR_INVALID_ARGUMENT;

  memset(outSemaphores, 0, group->deviceCount * sizeof(*outSemaphores));

  if (info
      && ((info->chain.sType != GPU_STRUCTURE_TYPE_NONE
           && info->chain.sType != GPU_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO)
          || (info->chain.structSize != 0u && info->chain.structSize < sizeof(*info)))) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info && info->chain.pNext)
    return GPU_ERROR_UNSUPPORTED;

  result = GPU_OK;

  for (i = 0u; i < group->deviceCount && result == GPU_OK; i++) {
    if ((outSemaphores[i] = calloc(1, sizeof(*outSemaphores[i])))) {
      outSemaphores[i]->_device = group->devices[i];
    } else {
      result = GPU_ERROR_OUT_OF_MEMORY;
    }
  }

  if (result == GPU_OK)
    result = group->api->deviceGroup.createSemaphores(group, info, outSemaphores);

  if (result != GPU_OK) {
    for (i = 0u; i < group->deviceCount; i++) {
      free(outSemaphores[i]);
      outSemaphores[i] = NULL;
    }
  }

  return result;
}

/* the queues are of the group's devices, and each is there once */
static bool
deviceGroupQueuesValid(const GPUDeviceGroupEXT *group, GPUQueue *const *queues, uint32_t count) {
  uint32_t i;
  uint32_t j;
  bool     inOrder;

  inOrder = true;

  for (i = 0u; i < count; i++) {
    if (!queues[i])
      return false;

    /* mostly there is one for each device, in the group's order */
    if ((inOrder = inOrder && i < group->deviceCount && queues[i]->_device == group->devices[i]))
      continue;

    if (deviceGroupIndex(group, queues[i]->_device) == UINT32_MAX)
      return false;

    for (j = 0u; j < i; j++) {
      if (queues[j] == queues[i])
        return false;
    }
  }

  return true;
}

GPU_EXPORT
GPUResult
GPUSubmitDeviceGroupEXT(GPUDeviceGroupEXT *group, const GPUDeviceGroupSubmitInfoEXT *info) {
  const GPUQueueSubmitExInfo *submit;
  GPUResult                   result;
  uint32_t                    i;

  if (!group || !info || !info->ppQueues || !info->pSubmits || info->queueCount == 0u
      || (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
          && info->chain.sType != GPU_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO_EXT)
      || (info->chain.structSize != 0u && info->chain.structSize < sizeof(*info))) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.pNext || info->queueCount > GPU_DEVICE_GROUP_MAX_QUEUES || !group->concurrent)
    return GPU_ERROR_UNSUPPORTED;

  if (!deviceGroupQueuesValid(group, info->ppQueues, info->queueCount))
    return GPU_ERROR_INVALID_ARGUMENT;

  result = GPU_OK;

  for (i = 0u; i < info->queueCount && result == GPU_OK; i++) {
    result = commandQueueCheckSubmitEx(info->ppQueues[i], &info->pSubmits[i]);
  }

  if (result != GPU_OK)
    return result;

  for (i = 0u; i < info->queueCount && result == GPU_OK; i++) {
    submit = &info->pSubmits[i];
    result = commandQueuePrepare(info->ppQueues[i],
                                 submit->commandBufferCount,
                                 submit->ppCommandBuffers,
                                 submit->fence);
  }

  if (result == GPU_OK)
    return group->api->deviceGroup.submit(group, info);

  /* the last one isn't prepared */
  for (i--; i-- > 0u;) {
    commandQueueUnprepare(info->pSubmits[i].commandBufferCount, info->pSubmits[i].ppCommandBuffers);
  }

  return result;
}
