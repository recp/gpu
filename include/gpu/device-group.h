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

#ifndef gpu_device_group_h
#define gpu_device_group_h
#ifdef __cplusplus
extern "C" {
#endif

#include "buffer.h"
#include "cmdqueue.h"
#include "device.h"

/* devices of one backend that work on the same data: what lies between each
 * pair, buffers in another device's memory, and one timeline over all of
 * them. a device's place in the group is its index in ppDevices.
 */
typedef struct GPUDeviceGroupEXT GPUDeviceGroupEXT;

typedef enum GPUPeerLinkEXT {
  GPU_PEER_LINK_UNKNOWN_EXT = 0, /* the system doesn't say what lies between them */
  GPU_PEER_LINK_SAME_EXT    = 1, /* one physical device */
  GPU_PEER_LINK_BUS_EXT     = 2, /* the machine's I/O bus */
  GPU_PEER_LINK_FABRIC_EXT  = 3  /* links between devices, direct or through a switch */
} GPUPeerLinkEXT;

typedef enum GPUPeerBusDistanceEXT {
  GPU_PEER_BUS_SAME_BOARD_EXT  = 0,
  GPU_PEER_BUS_ONE_SWITCH_EXT  = 1,
  GPU_PEER_BUS_SWITCHES_EXT    = 2,
  GPU_PEER_BUS_HOST_BRIDGE_EXT = 3,
  GPU_PEER_BUS_HOST_NODE_EXT   = 4, /* host bridges of one NUMA node */
  GPU_PEER_BUS_HOST_NODES_EXT  = 5, /* across NUMA nodes */
  GPU_PEER_BUS_UNKNOWN_EXT     = 6
} GPUPeerBusDistanceEXT;

/* how one device of a group reaches another's memory */
typedef struct GPUPeerPropertiesEXT {
  GPUPeerLinkEXT        link;
  GPUPeerBusDistanceEXT busDistance;
  uint32_t              linkCount;       /* fabric links the pair can use, 0: none or unknown */
  uint32_t              performanceRank; /* the driver's own order of the pairs, 0 is the fastest */
  bool                  directAccess;    /* shaders and copies reach the memory itself; otherwise copies only, which
                                          * go through host memory */
  bool                  atomics;         /* shader atomics on the peer's memory are atomic to every device */
  bool                  concurrentAccess; /* shaders of the two can wait for each other's stores as they run:
                                           * GPUSubmitDeviceGroupEXT */
} GPUPeerPropertiesEXT;

typedef struct GPUDeviceGroupCreateInfoEXT {
  GPUChainedStruct  chain;
  const char       *label;
  GPUDevice *const *ppDevices;
  uint32_t          deviceCount;
} GPUDeviceGroupCreateInfoEXT;

/* what the processes of a world know each other by */
typedef struct GPUDeviceWorldIdEXT {
  uint64_t opaque[16];
} GPUDeviceWorldIdEXT;

/* chained to GPUDeviceGroupCreateInfoEXT: the group's devices are some of a
 * world's, whose others are in other processes, on this machine or not. each
 * device is a rank, and collectives go over all of them; everything else of a
 * group stays among its own devices.
 * making the group waits for all the other processes to make theirs, and
 * destroying it may. they make and submit the same collectives in the same
 * order, and a submit may wait for theirs, the first one above all. groups
 * with a device in common submit collectives of worlds one at a time. */
typedef struct GPUDeviceWorldInfoEXT {
  GPUChainedStruct    chain;
  GPUDeviceWorldIdEXT id;
  uint32_t            rankCount; /* the devices of all processes */
  uint32_t            firstRank; /* the group's first device's. the others follow it */
} GPUDeviceWorldInfoEXT;

/* one process makes the id and the application takes it to the others. that
 * process is part of the world, and stays for as long as the world does.
 * GPU_ERROR_UNSUPPORTED: nothing here reaches other processes. */
GPU_EXPORT
GPUResult
GPUCreateDeviceWorldIdEXT(GPUDevice *device, GPUDeviceWorldIdEXT *outId);

/* GPU_ERROR_UNSUPPORTED: devices of more than one backend, or of one without
 * groups. the devices outlive the group, and the group what is made from it. */
GPU_EXPORT
GPUResult
GPUCreateDeviceGroupEXT(const GPUDeviceGroupCreateInfoEXT *info, GPUDeviceGroupEXT **outGroup);

GPU_EXPORT
void
GPUDestroyDeviceGroupEXT(GPUDeviceGroupEXT *group);

GPU_EXPORT
GPUResult
GPUGetPeerPropertiesEXT(const GPUDeviceGroupEXT *group,
                        uint32_t                 deviceIndex,
                        uint32_t                 peerIndex,
                        GPUPeerPropertiesEXT    *outProperties);

/* GPU_ERROR_DEVICE_LOST: a rank of the group's world is gone or can't be
 * reached. what would have waited for it forever has then been given up: its
 * fences come, its data is worth nothing, and no collective is submitted to
 * the group anymore. ask now and then while a fence doesn't come. */
GPU_EXPORT
GPUResult
GPUCheckDeviceWorldEXT(GPUDeviceGroupEXT *group);

/* a handle of the group's device deviceIndex to a buffer that lives in
 * another device's memory: recorded, bound and destroyed like any buffer of
 * that device, and never copied by itself. without directAccess it takes
 * copies only (its usage is COPY_SRC and COPY_DST). the buffer outlives its
 * peer handles and the work that uses them. */
GPU_EXPORT
GPUResult
GPUCreatePeerBufferEXT(GPUDeviceGroupEXT *group,
                       GPUBuffer         *buffer,
                       uint32_t           deviceIndex,
                       GPUBuffer        **outBuffer);

/* one timeline, a handle per device: outSemaphores takes the group's device
 * count, each for that device's queues. destroy each once the work that uses
 * the timeline has finished. submit the work that signals a value before the
 * work that waits for it: a wait for a value nothing submitted yet signals is
 * refused where a device can't hold it. */
GPU_EXPORT
GPUResult
GPUCreateGroupSemaphoreEXT(GPUDeviceGroupEXT            *group,
                           const GPUSemaphoreCreateInfo *info,
                           GPUSemaphore                **outSemaphores);

typedef struct GPUDeviceGroupSubmitInfoEXT {
  GPUChainedStruct            chain;
  GPUQueue            *const *ppQueues; /* of the group's devices, each queue once */
  const GPUQueueSubmitExInfo *pSubmits; /* one for each queue, as GPUQueueSubmitEx takes it */
  uint32_t                    queueCount;
} GPUDeviceGroupSubmitInfoEXT;

/* gives several queues their work at once, for shaders that wait for each
 * other as they run. submitted one queue after another, some of those could
 * end up behind work that waits for the others, and none would ever finish.
 * all the queues' waits come first. then the dispatches in turns: the first of
 * each queue, the second of each, and so on, each with the copies recorded
 * before it. last the signals, in the order of the queues.
 * a dispatch may wait for what those of its own turn and of earlier ones store,
 * between devices with concurrentAccess and between queues of one device. all
 * that wait on a device at a time must fit on it together, and leave room for
 * what they wait for there.
 * GPU_ERROR_UNSUPPORTED: the group has no concurrentAccess, or a copy goes
 * through host memory.
 * a device can refuse a dispatch when others are already running. then the
 * error is returned while they still do, and the fences come with an error
 * once they are done. shaders that wait for the refused one don't end by
 * themselves: have them look at a word that the host sets after an error. */
GPU_EXPORT
GPUResult
GPUSubmitDeviceGroupEXT(GPUDeviceGroupEXT *group, const GPUDeviceGroupSubmitInfoEXT *info);

#ifdef __cplusplus
}
#endif
#endif /* gpu_device_group_h */
