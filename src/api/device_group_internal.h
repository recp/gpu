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

#ifndef gpu_device_group_internal_h
#define gpu_device_group_internal_h

#include "device_internal.h"

enum {
  GPU_DEVICE_GROUP_MAX_DEVICES = 64u,
  GPU_DEVICE_GROUP_MAX_QUEUES  = 128u /* of one submit */
};

struct GPUDeviceGroupEXT {
  void      *_priv;
  GPUApi    *api;
  uint32_t   deviceCount;
  uint32_t   rankCount; /* its world's; without one its own */
  uint32_t   firstRank;
  bool       concurrent; /* what is given to a device starts by itself, and beside what runs there */
  bool       exchange;   /* and a store of 16 bytes is whole for every device that looks */
  GPUDevice *devices[];
};

/* some ranks are in other processes */
static inline bool
deviceGroupRemote(const GPUDeviceGroupEXT *group) {
  return group->rankCount > group->deviceCount;
}

/* the group's index of a device, or UINT32_MAX */
static inline uint32_t
deviceGroupIndex(const GPUDeviceGroupEXT *group, const GPUDevice *device) {
  uint32_t i;

  for (i = 0u; i < group->deviceCount; i++) {
    if (group->devices[i] == device)
      return i;
  }

  return UINT32_MAX;
}

#endif /* gpu_device_group_internal_h */
