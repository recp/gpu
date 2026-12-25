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

#ifndef gpu_cuda_group_h
#define gpu_cuda_group_h

#include "common.h"
#include "../../api/collective_internal.h"
#include "../../api/device_group_internal.h"

enum {
  CUDA_STAGE_SLOT_COUNT        = 4u,
  CUDA_STAGE_SLOT_BYTES        = 4u << 20,
  CUDA_REDUCE_KERNEL_COUNT     = 10u,
  CUDA_COLLECTIVE_KERNEL_COUNT = CUDA_REDUCE_KERNEL_COUNT * 2u /* and as many that exchange */
};

#if defined(_WIN32) || defined(WIN32)
typedef SRWLOCK         GPUCudaLock;
#  define CUDA_LOCK_INIT SRWLOCK_INIT
#else
typedef pthread_mutex_t GPUCudaLock;
#  define CUDA_LOCK_INIT PTHREAD_MUTEX_INITIALIZER
#endif

/* a stream work is given to, and an event of its own that other streams wait
 * on to come after it */
typedef struct GPUCudaLane {
  CUcontext context;
  CUstream  stream;
  CUevent   order;
} GPUCudaLane;

/* copies between two devices no path joins: out of one into a ring of pinned
 * host slots, and from them into the other, both at once. events order the two
 * and the slots' reuse, so the host never waits */
struct GPUCudaStage {
  GPUCUDA    *driver;
  CUcontext   srcContext;
  CUcontext   dstContext;
  void       *host;
  CUstream    outStream;
  CUstream    inStream;
  CUevent     out[CUDA_STAGE_SLOT_COUNT];
  CUevent     in[CUDA_STAGE_SLOT_COUNT];
  GPUCudaLock lock;
  uint32_t    next;
  bool        ready;
};

typedef struct GPUCudaPeer {
  GPUPeerPropertiesEXT properties;
  GPUCudaStage         stage; /* from the first device's memory to the second's */
} GPUCudaPeer;

/* a rank of the vendor's library */
typedef struct ncclComm *GPUCudaComm;

/* what collectives have on a device, made when the first one needs it */
typedef struct GPUCudaGroupDevice {
  GPUCudaLane    lanes[GPU_COLLECTIVE_LANES];
  GPUCudaModule *modules[CUDA_COLLECTIVE_KERNEL_COUNT];
  CUfunction     functions[CUDA_COLLECTIVE_KERNEL_COUNT];
} GPUCudaGroupDevice;

struct GPUDeviceGroupCuda {
  GPUCUDA            *driver;
  GPUDeviceGroupEXT  *group;
  GPUCudaGroupDevice *devices;
  GPUCudaComm        *comms;    /* each device's, once the library is used */
  GPUCudaLock         lock;     /* the making of stages, lanes, kernels and comms */
  GPUCudaLock         laneLock; /* what is given to the lanes: a collective at a time. worldLost */
  uint32_t            deviceCount;
  uint32_t            worldRank;  /* the one an error was seen at */
  int                 worldError; /* the library's, until it is told */
  bool                worldLost;  /* the comms were given up */
  GPUCudaPeer         peers[]; /* [device * deviceCount + peer] */
};

typedef struct GPUCudaPeerLink {
  GPUPeerLinkEXT        link;
  GPUPeerBusDistanceEXT busDistance;
  uint32_t              linkCount;
} GPUCudaPeerLink;

static GPU_INLINE bool
cuda_lockInit(GPUCudaLock *lock) {
#if defined(_WIN32) || defined(WIN32)
  InitializeSRWLock(lock);
  return true;
#else
  return pthread_mutex_init(lock, NULL) == 0;
#endif
}

static GPU_INLINE void
cuda_lockDestroy(GPUCudaLock *lock) {
#if defined(_WIN32) || defined(WIN32)
  GPU__UNUSED(lock);
#else
  pthread_mutex_destroy(lock);
#endif
}

static GPU_INLINE void
cuda_lock(GPUCudaLock *lock) {
#if defined(_WIN32) || defined(WIN32)
  AcquireSRWLockExclusive(lock);
#else
  pthread_mutex_lock(lock);
#endif
}

static GPU_INLINE void
cuda_unlock(GPUCudaLock *lock) {
#if defined(_WIN32) || defined(WIN32)
  ReleaseSRWLockExclusive(lock);
#else
  pthread_mutex_unlock(lock);
#endif
}

/* the process' order between devices. the driver puts a device's streams on a
 * few queues, where work may stay behind another stream's that has nothing to
 * do with it. while each waits only for what was given before it, that costs
 * time and no more. but kernels that wait for each other as they run are given
 * one after another: a wait for another device that comes between them can
 * stand before one and be for what stands behind the other. so such kernels
 * are given under this lock, and so is every wait for another device's event.
 * taken after a queue's lock or a laneLock, before a timeline's or a stage's */
void
cuda_orderLock(void);
void
cuda_orderUnlock(void);

static GPU_INLINE GPUDeviceGroupCuda*
cuda_group(const GPUDeviceGroupEXT *group) {
  return group->_priv;
}

static GPU_INLINE bool
cuda_reaches(const GPUDeviceGroupCuda *group, uint32_t device, uint32_t peer) {
  return device == peer || group->peers[device * group->deviceCount + peer].properties.directAccess;
}

/* what joins each pair of physical devices, links[first * count + second];
 * left unknown where the system's management library isn't there */
void
cuda_peerLinks(const CUuuid *uuids, uint32_t count, GPUCudaPeerLink *links);

/* the stage from one device's memory to another's, made at the first call */
GPUResult
cuda_groupStage(GPUDeviceGroupCuda *group, uint32_t src, uint32_t dst, GPUCudaStage **outStage);

/* config's launch, with a cluster (NULL or zeros: without). remote: its stores
 * leave the device, and nothing that runs beside it on the device looks at
 * them. what else ends there doesn't wait then for the links to take them */
CUresult
cuda_launch(GPUCUDA        *driver,
            CUlaunchConfig *config,
            const uint32_t *cluster,
            CUfunction      function,
            void          **parameters,
            bool            remote);

/* gives lane's stream a copy, through stage or (NULL) straight. the lane's
 * context is current */
CUresult
cuda_copy(GPUCUDA           *driver,
          const GPUCudaLane *lane,
          GPUCudaStage      *stage,
          CUdeviceptr        dst,
          CUdeviceptr        src,
          uint64_t           size);
/* through stage, as soon as what stage->outStream was given is done; stream
 * comes after it. one copy leaves the source while the last one still arrives */
/* a buffer's region to a texture */
CUresult
cuda_copyRegion(GPUCUDA *driver, CUstream stream, const GPUCopyCuda *copy);

CUresult
cuda_stageCopy(GPUCUDA      *driver,
               CUstream      stream,
               GPUCudaStage *stage,
               CUdeviceptr   dst,
               CUdeviceptr   src,
               uint64_t      size);

GPUResult
cuda_submitGroup(GPUDeviceGroupEXT *group, const GPUDeviceGroupSubmitInfoEXT *info);

GPUResult
cuda_createCollective(GPUCollectiveEXT *collective);
void
cuda_destroyCollective(GPUCollectiveEXT *collective);
GPUResult
cuda_submitCollective(GPUCollectiveEXT *collective, const GPUCollectiveRankSubmitEXT *submits);
/* the group's lanes and kernels, once no collective uses them */
void
cuda_destroyCollectiveObjects(GPUDeviceGroupCuda *group);

/* the vendor's library: ranks of a world, or with NULL the group's alone.
 * GPU_ERROR_UNSUPPORTED: it isn't installed */
GPUResult
cuda_createWorldId(GPUDevice *device, GPUDeviceWorldIdEXT *outId);
GPUResult
cuda_joinWorld(GPUDeviceGroupCuda *group, const GPUDeviceWorldIdEXT *world);
void
cuda_leaveWorld(GPUDeviceGroupCuda *group);
GPUResult
cuda_checkWorld(GPUDeviceGroupEXT *handle);
/* a collective, with the laneLock held: begin, then each rank's part with its
 * context current, and the end, which gives them all to the streams. a part's
 * error (the library's own, 0: none) goes to the end, and one there or in the
 * end loses the world */
GPUResult
cuda_worldBegin(GPUDeviceGroupCuda *group);
int
cuda_worldGive(GPUCollectiveEXT *collective,
               uint32_t          rank,
               CUdeviceptr       src,
               CUdeviceptr       dst,
               uint64_t          size,
               uint32_t          elementBytes,
               CUstream          stream);
GPUResult
cuda_worldEnd(GPUDeviceGroupCuda *group, uint32_t rank, int error);

/* a rank's part of work that spans the group, on its queue: whether its waits
 * and signals can be given, */
GPUResult
cuda_queueCheck(GPUQueueCuda *queue, const GPUCollectiveRankSubmitEXT *submit);
/* its waits, and an event (or NULL) for what the lanes do after them, */
CUresult
cuda_queueStart(GPUQueueCuda *queue, const GPUCollectiveRankSubmitEXT *submit, CUevent started);
/* and the end: after the marks the lanes left, its signals and the command's
 * completion. marks[waits[i]], waitCount of them */
CUresult
cuda_queueFinish(GPUQueueCuda                     *queue,
                 const GPUCollectiveRankSubmitEXT *submit,
                 GPUCommandCuda                   *command,
                 const CUevent                    *marks,
                 const uint32_t                   *waits,
                 uint32_t                          waitCount);

/* a timeline over count devices, with a reference for each */
GPUCudaTimeline*
cuda_createTimeline(GPUCUDA *driver, uint32_t count, uint64_t initialValue);
/* releases device's reference, its context current */
void
cuda_releaseTimeline(GPUCudaTimeline *timeline, GPUDeviceCuda *device, uint32_t index);
/* a value a submit signals or one already reached */
bool
cuda_timelineSubmitted(GPUCudaTimeline *timeline, uint64_t value);
/* CUDA_ERROR_NOT_READY: its signal was submitted, but its queue holds it back */
CUresult
cuda_waitTimeline(GPUCudaTimeline *timeline, CUstream stream, uint64_t value);
CUresult
cuda_signalTimeline(GPUCudaTimeline *timeline, uint32_t device, CUstream stream, uint64_t value);
/* a signal in two parts: at the submit that is held back, and when the stream gets it. if that fails the value counts
 * as reached, or who waits for it would for good */
CUresult
cuda_promiseTimeline(GPUCudaTimeline *timeline, uint32_t device, uint64_t value);
CUresult
cuda_keepPromise(GPUCudaTimeline *timeline, CUstream stream, uint64_t value);
/* false: a wait for the value has to wait for a promise first */
bool
cuda_timelineGiven(GPUCudaTimeline *timeline, uint64_t value);
/* how many promises were kept until now, of all timelines, and a wait for one more */
uint64_t
cuda_promiseTurn(void);
void
cuda_awaitPromise(uint64_t turn);

#endif /* gpu_cuda_group_h */
