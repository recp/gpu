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

/* the management library's (NVML) view of the fake driver's devices */

#include "fake_cuda.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FAKE_API __attribute__((visibility("default")))

enum {
  FAKE_NVML_INVALID       = 2,
  FAKE_NVML_NOT_FOUND     = 6,
  FAKE_NVML_UNKNOWN       = 999,
  FAKE_NVML_REMOTE_DEVICE = 0,
  FAKE_NVML_REMOTE_SWITCH = 2
};

typedef struct FakePciInfo {
  char     busIdLegacy[16];
  uint32_t domain;
  uint32_t bus;
  uint32_t device;
  uint32_t pciDeviceId;
  uint32_t pciSubSystemId;
  char     busId[32];
} FakePciInfo;

/* a handle is the device's index plus one */
static uint32_t
fakeIndex(const void *device) {
  return (uint32_t)(uintptr_t)device - 1u;
}

/* the device link number `link` of `device` ends at; -1: its switch, -2: none */
static int
fakeLinkEnd(uint32_t device, uint32_t link) {
  const FakeTopology *topology;
  uint32_t            peer;

  topology = fakeCudaTopology();

  for (peer = 0u; peer < topology->deviceCount; peer++) {
    if (link < topology->links[device][peer])
      return (int)peer;

    link -= topology->links[device][peer];
  }

  return link < topology->switchLinks ? -1 : -2;
}

static void
fakePci(uint32_t index, FakePciInfo *pci) {
  memset(pci, 0, sizeof(*pci));
  pci->bus = index + 1u;
}

FAKE_API int
nvmlInit_v2(void);
FAKE_API int
nvmlShutdown(void);
FAKE_API int
nvmlDeviceGetHandleByUUID(const char *uuid, void **device);
FAKE_API int
nvmlDeviceGetPciInfo_v3(void *device, FakePciInfo *pci);
FAKE_API int
nvmlDeviceGetNvLinkState(void *device, unsigned int link, int *active);
FAKE_API int
nvmlDeviceGetNvLinkRemotePciInfo_v2(void *device, unsigned int link, FakePciInfo *pci);
FAKE_API int
nvmlDeviceGetNvLinkRemoteDeviceType(void *device, unsigned int link, int *type);
FAKE_API int
nvmlDeviceGetTopologyCommonAncestor(void *first, void *second, int *level);

int
nvmlInit_v2(void) {
  return fakeCudaTopology()->noManagement ? FAKE_NVML_UNKNOWN : 0;
}

int
nvmlShutdown(void) {
  return 0;
}

/* the uuid's last byte is the device */
int
nvmlDeviceGetHandleByUUID(const char *uuid, void **device) {
  uint32_t index;

  if (strlen(uuid) != 40u || strncmp(uuid, "GPU-fa000000-0000-0000-0000-", 28u) != 0)
    return FAKE_NVML_INVALID;

  index = (uint32_t)strtoul(uuid + 38, NULL, 16);

  if (index >= fakeCudaTopology()->deviceCount)
    return FAKE_NVML_NOT_FOUND;

  *device = (void *)(uintptr_t)(index + 1u);

  return 0;
}

int
nvmlDeviceGetPciInfo_v3(void *device, FakePciInfo *pci) {
  fakePci(fakeIndex(device), pci);
  return 0;
}

int
nvmlDeviceGetNvLinkState(void *device, unsigned int link, int *active) {
  *active = fakeLinkEnd(fakeIndex(device), link) != -2;
  return 0;
}

int
nvmlDeviceGetNvLinkRemotePciInfo_v2(void *device, unsigned int link, FakePciInfo *pci) {
  int end;

  if ((end = fakeLinkEnd(fakeIndex(device), link)) == -2)
    return FAKE_NVML_INVALID;

  fakePci(end < 0 ? 0xf0u : (uint32_t)end, pci);

  return 0;
}

int
nvmlDeviceGetNvLinkRemoteDeviceType(void *device, unsigned int link, int *type) {
  int end;

  if ((end = fakeLinkEnd(fakeIndex(device), link)) == -2)
    return FAKE_NVML_INVALID;

  *type = end < 0 ? FAKE_NVML_REMOTE_SWITCH : FAKE_NVML_REMOTE_DEVICE;

  return 0;
}

int
nvmlDeviceGetTopologyCommonAncestor(void *first, void *second, int *level) {
  *level = (int)fakeCudaTopology()->distance[fakeIndex(first)][fakeIndex(second)];
  return 0;
}
