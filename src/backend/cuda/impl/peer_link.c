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

/* what lies between physical devices, from the system's management library
 * (NVML), loaded only while it is asked: the driver API tells whether a pair
 * can reach each other and in what order they rank, not by what way */

#include "../group.h"

#if !defined(_WIN32) && !defined(WIN32)
#  include <dlfcn.h>
#endif

enum {
  NVML_SUCCESS                    = 0,
  NVML_LINK_COUNT                 = 36,
  NVML_FEATURE_ENABLED            = 1,
  NVML_LINK_REMOTE_DEVICE         = 0,
  NVML_LINK_REMOTE_SWITCH         = 2,
  NVML_LINK_REMOTE_UNKNOWN        = 0xff,
  NVML_TOPOLOGY_INTERNAL          = 0,
  NVML_TOPOLOGY_SINGLE            = 10,
  NVML_TOPOLOGY_MULTIPLE          = 20,
  NVML_TOPOLOGY_HOSTBRIDGE        = 30,
  NVML_TOPOLOGY_NODE              = 40,
  NVML_TOPOLOGY_SYSTEM            = 50
};

typedef struct nvmlDevice_st *nvmlDevice;

typedef struct NVMLPciInfo {
  char     busIdLegacy[16];
  uint32_t domain;
  uint32_t bus;
  uint32_t device;
  uint32_t pciDeviceId;
  uint32_t pciSubSystemId;
  char     busId[32];
} NVMLPciInfo;

_Static_assert(sizeof(NVMLPciInfo) == 68u, "NVML PCI info ABI drift");

typedef struct NVML {
  void *library;

  int (*init)(void);
  int (*shutdown)(void);
  int (*deviceGetHandleByUUID)(const char *uuid, nvmlDevice *device);
  int (*deviceGetPciInfo)(nvmlDevice device, NVMLPciInfo *pci);
  int (*deviceGetNvLinkState)(nvmlDevice device, unsigned int link, int *active);
  int (*deviceGetNvLinkRemotePciInfo)(nvmlDevice device, unsigned int link, NVMLPciInfo *pci);
  int (*deviceGetNvLinkRemoteDeviceType)(nvmlDevice device, unsigned int link, int *type);
  int (*deviceGetTopologyCommonAncestor)(nvmlDevice first, nvmlDevice second, int *level);
} NVML;

typedef struct NVMLPeer {
  nvmlDevice  device;
  NVMLPciInfo pci;
  uint32_t    remoteDomain[NVML_LINK_COUNT];
  uint32_t    remoteBus[NVML_LINK_COUNT];
  uint32_t    remoteDevice[NVML_LINK_COUNT];
  uint32_t    directCount; /* links that end at another device, their remotes above */
  uint32_t    switchCount; /* links that end at a switch */
} NVMLPeer;

static void*
nvml__symbol(const NVML *nvml, const char *name) {
#if defined(_WIN32) || defined(WIN32)
  return (void *)GetProcAddress((HMODULE)nvml->library, name);
#else
  return dlsym(nvml->library, name);
#endif
}

static void
nvml__close(NVML *nvml) {
#if defined(_WIN32) || defined(WIN32)
  FreeLibrary((HMODULE)nvml->library);
#else
  dlclose(nvml->library);
#endif
  nvml->library = NULL;
}

static bool
nvml__open(NVML *nvml) {
  memset(nvml, 0, sizeof(*nvml));
#if defined(_WIN32) || defined(WIN32)
  nvml->library = LoadLibraryA("nvml.dll");
#else
  nvml->library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
#endif

  if (!nvml->library)
    return false;

  nvml->init                            = (void *)nvml__symbol(nvml, "nvmlInit_v2");
  nvml->shutdown                        = (void *)nvml__symbol(nvml, "nvmlShutdown");
  nvml->deviceGetHandleByUUID           = (void *)nvml__symbol(nvml, "nvmlDeviceGetHandleByUUID");
  nvml->deviceGetPciInfo                = (void *)nvml__symbol(nvml, "nvmlDeviceGetPciInfo_v3");
  nvml->deviceGetNvLinkState            = (void *)nvml__symbol(nvml, "nvmlDeviceGetNvLinkState");
  nvml->deviceGetNvLinkRemotePciInfo    = (void *)nvml__symbol(nvml, "nvmlDeviceGetNvLinkRemotePciInfo_v2");
  nvml->deviceGetNvLinkRemoteDeviceType = (void *)nvml__symbol(nvml, "nvmlDeviceGetNvLinkRemoteDeviceType");
  nvml->deviceGetTopologyCommonAncestor = (void *)nvml__symbol(nvml, "nvmlDeviceGetTopologyCommonAncestor");

  if (!nvml->init || !nvml->shutdown || !nvml->deviceGetHandleByUUID || !nvml->deviceGetPciInfo
      || nvml->init() != NVML_SUCCESS) {
    nvml__close(nvml);
    return false;
  }

  return true;
}

static void
nvml__readPeer(const NVML *nvml, const CUuuid *uuid, NVMLPeer *peer) {
  NVMLPciInfo    remote;
  char           name[64];
  const uint8_t *b;
  uint32_t       link;
  int            active;
  int            type;

  b = uuid->bytes;
  snprintf(name,
           sizeof(name),
           "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
           b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
           b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);

  if (nvml->deviceGetHandleByUUID(name, &peer->device) != NVML_SUCCESS
      || nvml->deviceGetPciInfo(peer->device, &peer->pci) != NVML_SUCCESS) {
    peer->device = NULL;
    return;
  }

  if (!nvml->deviceGetNvLinkState || !nvml->deviceGetNvLinkRemotePciInfo)
    return;

  for (link = 0u; link < NVML_LINK_COUNT; link++) {
    active = 0;
    type   = NVML_LINK_REMOTE_UNKNOWN;

    if (nvml->deviceGetNvLinkState(peer->device, link, &active) != NVML_SUCCESS || active != NVML_FEATURE_ENABLED)
      continue;

    if (nvml->deviceGetNvLinkRemoteDeviceType)
      (void)nvml->deviceGetNvLinkRemoteDeviceType(peer->device, link, &type);

    if (type == NVML_LINK_REMOTE_SWITCH) {
      peer->switchCount++;
    } else if ((type == NVML_LINK_REMOTE_DEVICE || type == NVML_LINK_REMOTE_UNKNOWN)
               && nvml->deviceGetNvLinkRemotePciInfo(peer->device, link, &remote) == NVML_SUCCESS) {
      peer->remoteDomain[peer->directCount] = remote.domain;
      peer->remoteBus[peer->directCount]    = remote.bus;
      peer->remoteDevice[peer->directCount] = remote.device;
      peer->directCount++;
    }
  }
}

static GPUPeerBusDistanceEXT
nvml__busDistance(int level) {
  switch (level) {
    case NVML_TOPOLOGY_INTERNAL:
      return GPU_PEER_BUS_SAME_BOARD_EXT;
    case NVML_TOPOLOGY_SINGLE:
      return GPU_PEER_BUS_ONE_SWITCH_EXT;
    case NVML_TOPOLOGY_MULTIPLE:
      return GPU_PEER_BUS_SWITCHES_EXT;
    case NVML_TOPOLOGY_HOSTBRIDGE:
      return GPU_PEER_BUS_HOST_BRIDGE_EXT;
    case NVML_TOPOLOGY_NODE:
      return GPU_PEER_BUS_HOST_NODE_EXT;
    case NVML_TOPOLOGY_SYSTEM:
      return GPU_PEER_BUS_HOST_NODES_EXT;
    default:
      return GPU_PEER_BUS_UNKNOWN_EXT;
  }
}

static void
nvml__link(const NVML *nvml, const NVMLPeer *first, const NVMLPeer *second, GPUCudaPeerLink *link) {
  uint32_t i;
  int      level;

  if (!first->device || !second->device)
    return;

  if (nvml->deviceGetTopologyCommonAncestor
      && nvml->deviceGetTopologyCommonAncestor(first->device, second->device, &level) == NVML_SUCCESS) {
    link->busDistance = nvml__busDistance(level);
    link->link        = GPU_PEER_LINK_BUS_EXT;
  }

  for (i = 0u; i < first->directCount; i++) {
    if (first->remoteDomain[i] == second->pci.domain && first->remoteBus[i] == second->pci.bus
        && first->remoteDevice[i] == second->pci.device) {
      link->linkCount++;
    }
  }

  if (link->linkCount == 0u)
    link->linkCount = first->switchCount < second->switchCount ? first->switchCount : second->switchCount;

  if (link->linkCount > 0u)
    link->link = GPU_PEER_LINK_FABRIC_EXT;
}

void
cuda_peerLinks(const CUuuid *uuids, uint32_t count, GPUCudaPeerLink *links) {
  NVML      nvml;
  NVMLPeer *peers;
  uint32_t  i;
  uint32_t  j;

  for (i = 0u; i < count * count; i++) {
    links[i].link        = GPU_PEER_LINK_UNKNOWN_EXT;
    links[i].busDistance = GPU_PEER_BUS_UNKNOWN_EXT;
    links[i].linkCount   = 0u;
  }

  if (count < 2u || !nvml__open(&nvml))
    return;

  if ((peers = calloc(count, sizeof(*peers)))) {
    for (i = 0u; i < count; i++) {
      nvml__readPeer(&nvml, &uuids[i], &peers[i]);
    }

    for (i = 0u; i < count; i++) {
      for (j = 0u; j < count; j++) {
        if (i != j)
          nvml__link(&nvml, &peers[i], &peers[j], &links[i * count + j]);
      }
    }

    free(peers);
  }

  (void)nvml.shutdown();
  nvml__close(&nvml);
}
