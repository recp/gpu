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

#ifndef gpu_gpudef_device_group_h
#define gpu_gpudef_device_group_h

#include <gpu/gpu.h>

typedef struct GPUDeviceGroupApi {
  /* world: the one it joins, NULL if all its ranks are here */
  GPUResult (*create)(GPUDeviceGroupEXT *group, const GPUDeviceWorldIdEXT *world);

  void (*destroy)(GPUDeviceGroupEXT *group);

  void
  (*getPeerProperties)(const GPUDeviceGroupEXT *group,
                       uint32_t                 device,
                       uint32_t                 peer,
                       GPUPeerPropertiesEXT    *outProperties);

  /* both NULL: groups stay in their process */
  GPUResult (*createWorldId)(GPUDevice *device, GPUDeviceWorldIdEXT *outId);

  GPUResult (*checkWorld)(GPUDeviceGroupEXT *group);

  /* outUsage: what of the buffer's usage the device can do with it */
  GPUResult
  (*createPeerBuffer)(GPUDeviceGroupEXT   *group,
                      GPUBuffer           *buffer,
                      uint32_t             owner,
                      uint32_t             device,
                      GPUBuffer          **outBuffer,
                      GPUBufferUsageFlags *outUsage);

  /* semaphores: one for each device, _device set */
  GPUResult
  (*createSemaphores)(GPUDeviceGroupEXT            *group,
                      const GPUSemaphoreCreateInfo *info,
                      GPUSemaphore *const          *semaphores);

  /* each queue's work is checked and prepared. NULL: no group is concurrent */
  GPUResult
  (*submit)(GPUDeviceGroupEXT *group, const GPUDeviceGroupSubmitInfoEXT *info);

  /* the plan, the ranks and their scratch are there. NULL: no collectives */
  GPUResult (*createCollective)(GPUCollectiveEXT *collective);

  void (*destroyCollective)(GPUCollectiveEXT *collective);

  /* each rank's command is there for its completion, prepared and still empty.
   * it is finished or discarded here, also when this fails. submits: one for
   * each rank, or NULL */
  GPUResult
  (*submitCollective)(GPUCollectiveEXT *collective, const GPUCollectiveRankSubmitEXT *submits);
} GPUDeviceGroupApi;

#endif /* gpu_gpudef_device_group_h */
