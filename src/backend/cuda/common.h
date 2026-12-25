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

#ifndef gpu_cuda_common_h
#define gpu_cuda_common_h

#include "../common.h"
#include "../../api/adapter_internal.h"
#include "../../api/buffer_internal.h"
#include "../../api/cmdqueue_internal.h"
#include "../../api/compute_internal.h"
#include "../../api/descr/descriptor_internal.h"
#include "../../api/instance_internal.h"
#include "../../api/library_internal.h"
#include "../../api/constants_internal.h"
#include "../../api/pipeline_cache_internal.h"
#include "../../api/sampler_internal.h"
#include "../../api/texture_internal.h"
#include "driver.h"
#include "format.h"
#include "sampler_plan.h"
#include "texture_plan.h"

#if !defined(_WIN32) && !defined(WIN32)
#  include <pthread.h>
#endif

enum {
  CUDA_COMMAND_SLOT_COUNT            = 16u,
  CUDA_INITIAL_DISPATCH_CAPACITY     = 64u,
  CUDA_INITIAL_COPY_CAPACITY         = 16u,
  CUDA_INLINE_PARAM_BYTES            = 64u,
  CUDA_MAX_PUSH_CONSTANT_BYTES       = GPU_SHADER_PTX_MAX_PARAM_BYTES / 2u, /* the rest is the bindings' */
  CUDA_INLINE_TEXTURE_CACHE_CAPACITY = 4u,
  CUDA_TEXTURE_CACHE_CAPACITY        = 64u,
  CUDA_MAX_QUEUE_COUNT               = 64u,
  CUDA_PARAM_MASK_WORD_COUNT         = GPU_SHADER_PTX_MAX_PARAM_COUNT / 64u,
  CUDA_MAX_UNIFORM_COPY_BYTES        = 1024u * 1024u,
  CUDA_MAX_TENSOR_MAPS               = 16u,
  CUDA_TENSOR_MAP_NUMBERS            = 4u,
  CUDA_TENSOR_BATCH_NUMBERS          = 2u, /* more, for a matrix of a batch */
  CUDA_MAX_TENSOR_MAP_NUMBERS        = CUDA_TENSOR_MAP_NUMBERS + CUDA_TENSOR_BATCH_NUMBERS,
  CUDA_MAX_TENSOR_MAP_BUFFERS        = CUDA_MAX_TENSOR_MAPS * (CUDA_MAX_TENSOR_MAP_NUMBERS + 1u),
  CUDA_MAX_PARAM_DATA_BYTES          = GPU_SHADER_PTX_MAX_PARAM_BYTES + CUDA_MAX_TENSOR_MAP_BUFFERS * 8u,
  CUDA_UPLOAD_SLOT_COUNT             = 4u,
  CUDA_UPLOAD_SLOT_BYTES             = 4u << 20,
  CUDA_UPLOAD_ALIGNMENT              = 64u,
  CUDA_GRID_BYTES                    = 3u * sizeof(uint32_t),
  CUDA_INITIAL_COUNTS_CAPACITY       = 8u,
  CUDA_INITIAL_COUNTS_BYTES          = 4096u,
  CUDA_COUNTS_GAP                    = 256u, /* bytes between two grids that one copy still takes along */
  CUDA_INITIAL_HELD_CAPACITY         = 32u
};

/* whose memory a pool's block is */
enum {
  CUDA_POOL_DEVICE = 0u,
  CUDA_POOL_HOST   = 1u /* pinned, and mapped for the device */
};

/* a pipeline's kernels: the plain one, and for grids that divide into them one whose groups run in clusters */
enum {
  CUDA_KERNEL_PLAIN    = 0u,
  CUDA_KERNEL_CLUSTERS = 1u,
  CUDA_KERNEL_COUNT    = 2u
};

typedef struct GPUCudaStage       GPUCudaStage;
typedef struct GPUCudaTimeline    GPUCudaTimeline;
typedef struct GPUDeviceGroupCuda GPUDeviceGroupCuda;

typedef struct GPUAdapterCuda {
  GPUCUDA *driver;
  CUdevice device;
  CUuuid   uuid;
  char     name[256];
  int      maxBlockDim[3];
  int      maxGridDim[3];
  int      ordinal;
  int      computeMajor;
  int      computeMinor;
  int      maxThreadsPerBlock;
  int      warpSize;
  int      unifiedAddressing;
  int      clusterLaunch;
  int      tensorMaps;
  int      syncDomains;
  int      memoryPools;
} GPUAdapterCuda;

typedef struct GPUBufferCuda {
  GPUCUDA            *driver;
  CUexternalMemory    externalMemory;
  CUdeviceptr         address;
  struct GPUSubBlock *poolBlock; /* NULL: its own cuMemAlloc */
  void               *host;      /* pinned and device-mapped (HOST_READ, or only COPY_SRC), or NULL */
  uint64_t            poolOffset;
  uint64_t            poolSize;
  GPURetired          retired; /* waits here for the work using it */
  GPUDeviceGroupCuda *group;   /* a handle to the memory of the group's device owner, or NULL: its own */
  uint32_t            owner;
  uint32_t            contentsSize; /* of the data's copy here (uniform data, and counts only the host writes), 0: none,
                                     * or the device may have written the data */
  uint8_t             contents[];
} GPUBufferCuda;

typedef struct GPUTextureCuda {
  GPUCUDA          *driver;
  CUexternalMemory  externalMemory;
  CUmipmappedArray  mipmap;
  CUarray           array;
  GPURetired        retired; /* waits here for the work using it */
  GPUCudaFormatInfo format;
  uint32_t          arrayFlags;
} GPUTextureCuda;

typedef struct GPUCudaTextureCacheEntry {
  CUDA_TEXTURE_DESC desc;
  CUtexObject       texture;
} GPUCudaTextureCacheEntry;

typedef struct GPUTextureViewCuda {
  GPUCUDA                  *driver;
  GPUCudaTextureCacheEntry *cache;
#if defined(_WIN32) || defined(WIN32)
  CRITICAL_SECTION lock;
#else
  pthread_mutex_t lock;
#endif
  CUDA_RESOURCE_VIEW_DESC  resourceView;
  CUarray                  array;
  CUsurfObject             surface;
  GPURetired               retired; /* its objects wait here for the work using them */
  uint32_t                 cacheCount;
  uint32_t                 cacheCapacity;
  bool                     cacheDynamic;
  bool                     hasResourceView;
  GPUCudaTextureCacheEntry inlineCache[CUDA_INLINE_TEXTURE_CACHE_CAPACITY];
} GPUTextureViewCuda;

typedef struct GPUCudaTextureMetadata {
  uint32_t mipLevelCount;
  uint32_t arrayLayerCount;
  uint32_t sampleCount;
  uint32_t reserved;
} GPUCudaTextureMetadata;

_Static_assert(sizeof(GPUCudaTextureMetadata) == 16u,
               "CUDA texture metadata ABI drift");

/* one of the two: another API's semaphore, or a timeline of this one's events */
typedef struct GPUSemaphoreCuda {
  GPUCUDA            *driver;
  CUexternalSemaphore semaphore;
  GPUCudaTimeline    *timeline;
  GPURetired          retired; /* waits here for the submits using it */
  uint32_t            timelineDevice;
} GPUSemaphoreCuda;

typedef struct GPUCudaModule {
  GPUCUDA  *driver;
  CUcontext context;
  CUmodule  module;
  uint32_t  refCount;
} GPUCudaModule;

typedef struct GPUShaderLibraryCuda {
  GPUCudaModule *module;
} GPUShaderLibraryCuda;

typedef struct GPUSamplerCuda {
  CUDA_TEXTURE_DESC desc;
} GPUSamplerCuda;

/* a number the host has too */
typedef struct GPUCudaNumber {
  uint32_t source; /* CUDA_NUMBER_VALUE, CUDA_NUMBER_PUSHED, or its uniform buffer: an index of the maps' buffers */
  uint32_t value;  /* the number, or its bytes from the start of the parameters or of the uniform data */
} GPUCudaNumber;

#define CUDA_NUMBER_VALUE  UINT32_MAX
#define CUDA_NUMBER_PUSHED (UINT32_MAX - 1u)

typedef struct GPUCudaKernel {
  GPUCudaModule *module;
  CUfunction     function;   /* NULL: the pipeline has no such kernel */
  uint32_t       cluster[3]; /* the blocks of a cluster, 0: it has none */
} GPUCudaKernel;

/* a matrix the kernel's tiles are copied from, or a batch of them: only the kernel knows which one it takes */
typedef struct GPUCudaTensorMap {
  uint32_t      param;  /* its address */
  uint32_t      bits;   /* of an element, 0: of a kind that gets no map */
  uint32_t      box[3]; /* its columns are bytes for elements of 4 bits */
  uint32_t      factor; /* of a batch: with the last two numbers, how many elements apart they are. 0: one matrix */
  uint32_t      room;   /* of a batch: its buffer, an index of the maps' */
  GPUCudaNumber numbers[CUDA_MAX_TENSOR_MAP_NUMBERS]; /* first element, columns, rows and stride */
} GPUCudaTensorMap;

/* what a pipeline's kernels have the host describe to the copy engine at each launch (impl/tensor_map.c) */
typedef struct GPUCudaTensorMaps {
  uint32_t         bufferOffset; /* in a dispatch's parameters, 8 bytes for each of the buffers: a uniform buffer's
                                  * GPUBufferCuda*, or how many bytes a storage buffer has from its address on */
  uint32_t         bufferCount;
  uint32_t         buffers[CUDA_MAX_TENSOR_MAP_BUFFERS]; /* the parameters with numbers, or with a batch */
  uint32_t         counts[CUDA_KERNEL_COUNT]; /* 0: the kernel has no parameter for maps */
  GPUCudaTensorMap maps[]; /* the plain kernel's, then the other's: its boxes, and so how many it has, can differ */
} GPUCudaTensorMaps;

/* the kernel's last parameter: bit k of made says that map k is there */
typedef struct GPUCudaTensorMapParam {
  _Alignas(64) uint32_t made;
  CUtensorMap           maps[CUDA_MAX_TENSOR_MAPS];
} GPUCudaTensorMapParam;

_Static_assert(offsetof(GPUCudaTensorMapParam, maps) == 64u, "tensor map parameter drift");

typedef struct GPUComputePipelineCuda {
  GPUComputePipelineState base;
  GPUComputePipeline     *pipeline;
  CUDA_TEXTURE_DESC      *staticSamplers;
  GPUCudaTensorMaps      *tensorMaps; /* NULL: the kernels have none */
  GPUCudaKernel           kernels[CUDA_KERNEL_COUNT]; /* with the same parameters, but for the maps */
  uint32_t                paramCount;
  uint32_t                paramDataSize; /* with what the tensor maps need of the buffers */
  uint32_t                staticSamplerCount;
  GPUShaderPTXParamInfo   params[];
} GPUComputePipelineCuda;

typedef struct GPUDispatchCuda {
  GPUComputePipeline *pipeline;
  uint32_t            grid[3];
  uint32_t            block[3];
  uint32_t            paramDataOffset;
  uint32_t            paramDataSize;
  uint32_t            kernel;     /* of the pipeline's. indirect: chosen at the launch, as the grid is read */
  uint32_t            counts;     /* indirect: which of the command's counts its grid is in, */
  uint32_t            gridOffset; /* and where in all their bytes */
  uint32_t            maps;       /* 0: made at the launch. made before: 1 + the first one's index, or CUDA_NO_MAPS */
  bool                remote;     /* it can write other devices' memory */
  bool                indirect;
  uint8_t             inlineParams[CUDA_INLINE_PARAM_BYTES];
} GPUDispatchCuda;

#define CUDA_NO_MAPS UINT32_MAX

/* grids in a buffer, which the host has to know for their launches (impl/indirect.c) */
typedef struct GPUCudaCounts {
  GPUBufferCuda *buffer;
  CUdeviceptr    src;
  uint32_t       size;
  uint32_t       offset;        /* of their copy, in the command's */
  uint32_t       dispatchIndex; /* the dispatches recorded before their copy: none after them writes the buffer */
  bool           known;         /* the host has them already */
} GPUCudaCounts;

typedef struct GPUCopyCuda {
  GPUCudaStage *stage; /* host memory it goes through, or NULL */
  CUarray       array; /* what a texture's region is copied to, or NULL: dst */
  CUdeviceptr   dst;
  CUdeviceptr   src;
  uint64_t      size;
  uint32_t      dispatchIndex; /* the dispatches recorded before it */
  uint32_t      rowPitch;      /* a region's, in src */
  uint32_t      imageRows;
  uint32_t      origin[3]; /* a region's in the array, the first in bytes */
  uint32_t      extent[3];
  bool          fromHost; /* a region's src is the host's address */
} GPUCopyCuda;

/* pinned memory a queue's writes go through. full, it is used again once its
 * copies are done (impl/upload.c) */
typedef struct GPUCudaUploadSlot {
  uint8_t *host;
  CUevent  done; /* recorded after its copies */
  uint32_t next; /* the slots are a ring: after the one in use comes the oldest */
  bool     held; /* its copies and its event are held back: the event says nothing */
} GPUCudaUploadSlot;

typedef struct GPUCudaUploads {
  GPUCudaUploadSlot slots[CUDA_UPLOAD_SLOT_COUNT];
  uint32_t          count;
  uint32_t          current;
  uint32_t          used; /* bytes of the current one */
  bool              open; /* its event isn't recorded after the last copy yet */
} GPUCudaUploads;

typedef struct GPUCommandCuda GPUCommandCuda;

/* what a queue's stream isn't given yet (impl/held.c) */
typedef enum GPUCudaHeldKind {
  CUDA_HELD_WAIT    = 0,
  CUDA_HELD_COMMAND = 1, /* or the rest of it */
  CUDA_HELD_SIGNAL  = 2,
  CUDA_HELD_END     = 3, /* a command's completion */
  CUDA_HELD_BUFFER  = 4, /* a write's copy, from an upload slot */
  CUDA_HELD_TEXTURE = 5,
  CUDA_HELD_SLOT    = 6 /* an upload slot's event */
} GPUCudaHeldKind;

typedef struct GPUCudaHeld {
  union {
    GPUCommandCuda *command;
    struct {
      GPUSemaphoreCuda *native;
      uint64_t          value;
    } semaphore;
    struct {
      const void *src;
      CUdeviceptr dst;
      size_t      size;
    } buffer;
    struct {
      const void *src; /* its rows and images one after another */
      CUarray     dst;
      uint32_t    origin[3]; /* the first in bytes */
      uint32_t    extent[3];
    } texture;
    uint32_t slot;
  } of;
  GPUCudaHeldKind kind;
  bool            last; /* of its submit */
} GPUCudaHeld;

typedef struct GPUCudaHeldList {
  GPUCudaHeld *items; /* a ring */
  uint32_t     first;
  uint32_t     count;
  uint32_t     capacity; /* a power of two */
  CUresult     failure;  /* of the submit whose items are next, or of a write before it */
} GPUCudaHeldList;

typedef struct GPUQueueCuda {
  GPUQueue        queue;
  GPUCUDA        *driver;
  CUcontext       context;
  CUstream        stream;
  CUevent         order; /* recorded for another stream to wait on */
  GPUCommandCuda *freeCommands;
  GPUCommandCuda *pendingHead;
  GPUCommandCuda *pendingTail;
  GPUCommandCuda *commands;
  uint64_t        writeSerial; /* the retire serial of the writes no submit came after yet, 0: none */
  GPUCudaUploads  uploads;
  GPUCudaHeldList held; /* with anything in it, the stream is given nothing but by it */
#if defined(_WIN32) || defined(WIN32)
  CRITICAL_SECTION   submitLock; /* recursive. the API's, over several of its calls; the lock is taken inside it */
  CRITICAL_SECTION   lock;
  CONDITION_VARIABLE condition;
  HANDLE             worker;
  HANDLE             giver;
#else
  pthread_mutex_t submitLock; /* recursive. the API's, over several of its calls; the lock is taken inside it */
  pthread_mutex_t lock;
  pthread_cond_t  condition;
  pthread_t       worker;
  pthread_t       giver;
#endif
  uint32_t pendingCount;
  bool     stopping;
  bool     workerStarted;
  bool     giverStarted; /* the thread that gives what is held: from the first time on that something is */
} GPUQueueCuda;

struct GPUCommandCuda {
  GPUCommandBuffer        command;
  GPUComputePassEncoder   compute;
  GPUTransferPassEncoder  transfer;
  GPUCommandCuda         *next;
  GPUCommandCuda         *allNext;
  GPUQueueCuda           *owner;
  GPUDispatchCuda        *dispatches;
  GPUCopyCuda            *copies;
  GPUCudaCounts          *counts;
  GPUComputePipelineCuda *pipeline;
  uint8_t                *paramData;
  uint8_t                *countsHost; /* pinned: what the counts are copied to */
  uint8_t                *maps;       /* GPUCudaTensorMapParams made at the submit, for launches after it */
  CUevent                 completion;
  CUevent                 counted;    /* after the last copies of counts. NULL: it never had any */
  CUdeviceptr             countsAddress;
  uint64_t                serial; /* the device's retire serial, at submit */
  uint64_t                boundParamMask[CUDA_PARAM_MASK_WORD_COUNT];
  uint64_t                peerParamMask[CUDA_PARAM_MASK_WORD_COUNT]; /* written, and another device's */
  uint64_t                argsParamMask[CUDA_PARAM_MASK_WORD_COUNT]; /* written, and grids can be in it */
  uint32_t                dispatchCount;
  uint32_t                dispatchCapacity;
  uint32_t                copyCount;
  uint32_t                copyCapacity;
  uint32_t                paramDataCount;
  uint32_t                paramDataCapacity;
  uint32_t                countsCount;
  uint32_t                countsCapacity;
  uint32_t                countsBytes;
  uint32_t                countsHostBytes;
  uint32_t                mapsCapacity;
  uint32_t                argsWritten;  /* the dispatches recorded up to the last thing that may write grids */
  uint32_t                nextDispatch; /* the first one the stream isn't given yet, as with the next two */
  uint32_t                nextCopy;
  uint32_t                nextCounts;
  CUresult                heldResult;   /* what failed after the submit, for its thread to tell */
  GPUResult               recordResult; /* or the submit's, for its fence */
  bool                    staged;       /* a copy goes through host memory */
  bool                    pending;
  bool                    counting;     /* a copy of counts may still be under way */
  bool                    marked;       /* one of the two masks after boundParamMask may have a bit */
  uint8_t                 boundParams[CUDA_MAX_PARAM_DATA_BYTES];
};

typedef struct GPUDeviceCuda {
  GPUCUDA                *driver;
  CUdevice                cudaDevice;
  CUcontext               context;
  GPUQueueCuda           *queues;
  struct GPUSubAllocator *resourcePool; /* NULL: every buffer its own memory */
  GPURetireList           retire;       /* what was destroyed while in use */
  GPUQueue               *queueList[CUDA_MAX_QUEUE_COUNT]; /* queues[i].queue */
  CUstream                freeStream; /* for cuda_freeMemory alone, made when it is first needed (atomic) */
  uint32_t                maxBlockDim[3];
  uint32_t                maxGridDim[3];
  uint32_t                queueCount;
  uint32_t                maxThreadsPerBlock;
  bool                    clusterLaunch;
  bool                    tensorMaps;
  bool                    remoteDomain; /* a launch can keep its stores apart from the others' */
  bool                    streamFrees;  /* a stream can free memory */
} GPUDeviceCuda;

/* small buffers in pooled blocks (impl/pool.c) */
void
cuda_initResourcePool(GPUDeviceCuda *native);
void
cuda_destroyResourcePool(GPUDeviceCuda *native);
void
cuda_trimResourcePool(GPUDeviceCuda *native, bool keepNewest);

void
cuda_trimDevice(GPUDevice *__restrict device, GPUTrimFlags flags);
/* memory of cuMemAlloc that no work uses any more, without a wait for the work
 * there is. both are in the device's context */
void
cuda_freeMemory(GPUDeviceCuda *native, CUdeviceptr address);
/* memory ran out: empty blocks go back, and what is being freed is by the time
 * it returns. nothing else is waited for */
void
cuda_reclaimMemory(GPUDeviceCuda *native);
/* key: CUDA_POOL_DEVICE or CUDA_POOL_HOST */
bool
cuda_poolAllocate(GPUDeviceCuda *native, uint32_t key, uint64_t size, GPUBufferCuda *buffer);
/* frees buffer once its range is back */
void
cuda_poolRelease(GPUDeviceCuda *native, GPUBufferCuda *buffer);

GPUResult
cuda_push(GPUCUDA *driver, CUcontext context);
void
cuda_pop(GPUCUDA *driver);
void
cuda_report(GPUDevice *device, CUresult result, const char *operation);
GPUCudaModule*
cuda_createModule(GPUDevice  *device,
                  const void *image,
                  uint64_t    imageSize);
void
cuda_retainModule(GPUCudaModule *module);
void
cuda_releaseModule(GPUCudaModule *module);
CUresult
cuda_getModuleFunction(GPUCudaModule *module,
                       const char    *name,
                       CUfunction    *outFunction);
/* what a kernel's module says of its tensor maps, the plain one's first; none is GPU_OK too */
GPUResult
cuda_readTensorMaps(GPUComputePipelineCuda *pipeline, uint32_t kernel, const char *entryPoint);
/* the maps of one launch, from its parameters. in the device's context */
void
cuda_makeTensorMaps(const GPUComputePipelineCuda *pipeline,
                    uint32_t                      kernel,
                    const uint8_t                *paramData,
                    GPUCudaTensorMapParam        *outParam);
/* the device may write the buffer from now on: its copy on the host says nothing */
void
cuda_forgetContents(GPUBufferCuda *buffer);
/* the bytes of the copy that hold what the last write left, 0: none */
uint32_t
cuda_contentsSize(const GPUBufferCuda *buffer);

/* pinned host memory the device reaches too, for buffer->host and its address */
bool
cuda_allocHost(GPUDeviceCuda *native, uint64_t size, void **outHost, CUdeviceptr *outAddress);

/* the queue's stream copies data from pinned memory of the queue's: data is the
 * caller's again on return. under the queue's lock and in its context */
CUresult
cuda_uploadBuffer(GPUQueueCuda *queue, CUdeviceptr dst, const void *data, size_t size);
/* copy: from the host's memory to an array */
CUresult
cuda_uploadTexture(GPUQueueCuda *queue, const CUDA_MEMCPY3D *copy);
/* before the stream gets anything else: a slot isn't to wait for what comes after
 * its copies. an error is told by the write that needs the slot */
CUresult
cuda_closeUploads(GPUQueueCuda *queue);
/* in the queue's context, with the queue idle */
void
cuda_destroyUploads(GPUQueueCuda *queue);
/* the pinned memory given back if the queue is done with it. waits for nothing */
void
cuda_trimUploads(GPUQueueCuda *queue);
/* before something is retired: writes that no submit came after get their end
 * here, or it would wait for a submit that may never come */
void
cuda_endWrites(GPUDeviceCuda *native);

/* a dispatch with all but its grid and kernel. NULL: the command's recordResult says why */
GPUDispatchCuda*
cuda_newDispatch(GPUComputePassEncoder *encoder);
/* the pipeline's kernel for a grid. false: none can run it */
bool
cuda_chooseKernel(const GPUDeviceCuda          *device,
                  const GPUComputePipelineCuda *pipeline,
                  const uint32_t                grid[3],
                  uint32_t                     *outKernel);

/* dispatches whose grids are in a buffer (impl/indirect.c) */
void
cuda_dispatchIndirect(GPUComputePassEncoder *encoder, GPUBuffer *argsBuffer, uint64_t argsOffset);
/* takes the counts that only the host wrote. true: that was all of the command's. at its submit, under the queue's
 * lock */
bool
cuda_findCounts(GPUCommandCuda *command);
/* the copies of the others that the command's next dispatch or one after it needs, as early as they can be. under the
 * queue's lock and in its context, as the next two */
CUresult
cuda_launchCounts(GPUQueueCuda *queue, GPUCommandCuda *command);
/* CUDA_ERROR_NOT_READY: the grid isn't here yet */
CUresult
cuda_findGrid(GPUQueueCuda *queue, GPUCommandCuda *command, GPUDispatchCuda *dispatch);
/* in the queue's context, with the command done */
void
cuda_destroyCounts(GPUCommandCuda *command);

/* what is left of a command. CUDA_ERROR_NOT_READY: it goes on from there when it is called again. under the queue's
 * lock and in its context, as the next two */
CUresult
cuda_launchCommand(GPUQueueCuda *queue, GPUCommandCuda *command);
CUresult
cuda_waitSemaphores(GPUQueueCuda *queue, const GPUQueueSemaphoreWait *waits, uint32_t count);
CUresult
cuda_signalSemaphores(GPUQueueCuda *queue, const GPUQueueSemaphoreSignal *signals, uint32_t count);
/* the tensor maps of the launches left, from what the uniform data is now */
void
cuda_holdMaps(GPUCommandCuda *command);
/* the command's place among all that the device's queues were given. under the queue lock, so that a queue's serials
 * follow its stream's order */
void
cuda_submitted(GPUQueueCuda *queue, GPUCommandCuda *command);
/* its end was given: the queue's thread waits for it */
void
cuda_queuePending(GPUQueueCuda *queue, GPUCommandCuda *command);

/* while a queue holds something back, all that it is given goes behind that. under its lock, but for the last one */
/* room for count more. false: there is no memory */
bool
cuda_reserveHeld(GPUQueueCuda *queue, uint32_t count);
/* the next one, in room that is there */
GPUCudaHeld*
cuda_hold(GPUQueueCuda *queue, GPUCudaHeldKind kind);
/* a submit from its waits on, or if it has waited from the command first on. on an error nothing of it is held */
CUresult
cuda_holdSubmit(GPUQueueCuda *queue, const GPUQueueSubmitExInfo *info, bool waited, uint32_t first);
/* waits, without the lock meanwhile, until nothing is held */
void
cuda_drainQueue(GPUQueueCuda *queue);
/* what a held write failed with, if no held submit has told it: once, to the first who finds nothing held */
CUresult
cuda_heldFailure(GPUQueueCuda *queue);
/* of a queue that stops */
void
cuda_destroyHeld(GPUQueueCuda *queue);

/* the array of a texture's level. in the device's context */
CUresult
cuda_textureLevel(const GPUTextureCuda *native, uint32_t mipLevel, CUarray *outArray);

void
cuda_queueLock(GPUQueueCuda *queue);
bool
cuda_queueTryLock(GPUQueueCuda *queue);
void
cuda_queueUnlock(GPUQueueCuda *queue);
void
cuda_queueSignal(GPUQueueCuda *queue);
/* for the next signal, without the lock meanwhile */
void
cuda_queueWait(GPUQueueCuda *queue);
void
cuda_recycleCommand(GPUCommandBuffer *cmdb);
GPUCommandCuda*
cuda_createCommand(GPUQueueCuda *queue);

void
cuda_initInstance(GPUInstanceApi *api);
void
cuda_initDevice(GPUDeviceApi *api);
void
cuda_initQueue(GPUCommandQueueApi *api);
void
cuda_initBuffer(GPUBufferApi *api);
void
cuda_initTexture(GPUTextureApi *api);
void
cuda_initSampler(GPUSamplerApi *api);
void
cuda_initDescriptor(GPUDescriptorApi *api);
void
cuda_initLibrary(GPULibraryApi *api);
void
cuda_initCompute(GPUComputeApi *api);
void
cuda_initMultiGPU(GPUMultiGPUApi *api);
void
cuda_initDeviceGroup(GPUDeviceGroupApi *api);
void
cuda_initTransfer(GPURenderPassApi *api);

GPUResult
cuda_getTextureObject(GPUTextureView          *view,
                      const CUDA_TEXTURE_DESC *desc,
                      bool                     exactCoordinates,
                      CUtexObject             *outTexture);
void
cuda_setComputeBuffer(GPUComputePassEncoder *encoder,
                      GPUBuffer             *buffer,
                      uint64_t               offset,
                      uint32_t               index);
void
cuda_setComputeTexture(GPUComputePassEncoder *encoder,
                       GPUTextureView        *view,
                       uint32_t               index);
bool
cuda_bindComputeGroup(GPUComputePassEncoder *pass,
                      GPUPipelineLayout     *pipelineLayout,
                      uint32_t               groupIndex,
                      GPUBindGroup          *group,
                      uint32_t               dynamicOffsetCount,
                      const uint32_t        *dynamicOffsets);
void
cuda_rebindComputeGroups(GPUComputePassEncoder *pass);

static GPU_INLINE GPUAdapterCuda*
cuda_adapter(const GPUAdapter *adapter) {
  return adapter ? adapter->_priv : NULL;
}

static GPU_INLINE GPUDeviceCuda*
cuda_device(const GPUDevice *device) {
  return device ? device->_priv : NULL;
}

static GPU_INLINE GPUQueueCuda*
cuda_queue(const GPUQueue *queue) {
  return queue ? queue->_priv : NULL;
}

static GPU_INLINE GPUCommandCuda*
cuda_command(const GPUCommandBuffer *command) {
  return command ? command->_priv : NULL;
}

#endif /* gpu_cuda_common_h */
