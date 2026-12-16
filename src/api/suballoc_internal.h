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

/*
 * small resources placed in shared device memory blocks
 *
 * backends whose memory is allocated explicitly (Vulkan's VkDeviceMemory,
 * D3D12 heaps) give each small buffer or texture a range of a larger block
 * instead of an allocation of its own: allocating is a kernel call and
 * drivers cap how many allocations a device holds. a key names what may
 * share a block (memory type, buffers or images, mapping, allocation
 * flags, an image's format class); blocks grow from firstBlockSize to
 * largestBlockSize as a key needs more. a free range goes back at once, so
 * a resource is freed only once the GPU is done with it, as for a dedicated
 * allocation. empty blocks stay until gpuSubTrim (device wait idle,
 * GPUTrimDevice) or gpuSubDestroy.
 * a resource over maxResourceSize (to maxLargeSize) is alone in a block of
 * about its size, kept for the next one of its key that fits; one a full
 * trim finds in use goes with its resource instead. so is a medium one
 * (GPU_SUB_MEDIUM) a key would make a block for, over half that block.
 */

#ifndef gpu_suballoc_internal_h
#define gpu_suballoc_internal_h

#include "../common.h"

#if defined(_WIN32) || defined(WIN32)
#  include <windows.h>
#else
#  include <pthread.h>
#endif

typedef struct GPUSubRange {
  uint64_t offset;
  uint64_t size;
} GPUSubRange;

typedef struct GPUSubBlock {
  GPUSubRange *free;   /* sorted by offset, coalesced */
  void        *mapped; /* host address of offset 0, or NULL */
  uint64_t     handle; /* the backend's memory object */
  uint64_t     size;
  uint64_t     used;
  uint32_t     freeCount;
  uint32_t     freeCapacity;
  uint32_t     key;
  bool         large; /* one resource over maxResourceSize at a time */
  bool         letGo; /* large, in use at a full trim: goes when its resource does, not kept */
} GPUSubBlock;

typedef struct GPUSubAllocatorInfo {
  /* a block of size bytes for key; false: none (the caller allocates on its own) */
  bool (*createBlock)(void *user, uint32_t key, uint64_t size, uint64_t *outHandle, void **outMapped);
  void (*destroyBlock)(void *user, uint32_t key, uint64_t handle, void *mapped);
  void     *user;
  uint64_t  firstBlockSize;
  uint64_t  largestBlockSize;
  uint64_t  maxResourceSize;
  uint64_t  maxLargeSize; /* 0: one over maxResourceSize is the caller's to allocate */
  /* key bits that only sort what tends to live alike, an image's format: a pass's intermediate targets go after it,
   * images uploaded stay. side by side, the few kept ones made during a burst would each pin one of its blocks, grown
   * to the largest, once the rest went; apart, the burst's blocks empty and go. an empty block of a key differing
   * only in these is taken over (a warm-up's too) rather than a block made; large ones go by the rest of the key */
  uint32_t  classMask;
} GPUSubAllocatorInfo;

#define GPU_SUB_LARGE_MAX   ((uint64_t)256u << 20) /* maxLargeSize the backends ask for */
#define GPU_SUB_LARGE_GRAIN ((uint64_t)1u << 20)   /* a large block's size: its resource's, rounded up to this */

/* from GPU_SUB_MEDIUM, one a key would make a block for, over half of it before the block is doubled to fit: alone as
 * a large one (maxLargeSize permitting), in a block of its size to GPU_SUB_MEDIUM_GRAIN, unless an empty block of
 * about its size is taken over. the key's new block, doubled for it, was two to four times its size, and one kept (an
 * image, a tile array) held the rest empty at rest. once the key made blocks twice its size it goes in, as it does
 * while GPU_SUB_MEDIUM_MAX of its memory are alone in use */
#define GPU_SUB_MEDIUM       ((uint64_t)512u << 10)
#define GPU_SUB_MEDIUM_GRAIN ((uint64_t)64u << 10)

enum {
  GPU_SUB_MEDIUM_MAX  = 16,
  GPU_SUB_WARM_MAX    = 8,
  GPU_SUB_WARM_QUEUED = 1,
  GPU_SUB_WARM_MAKING = 2
};

typedef struct GPUSubAllocator {
  GPUSubAllocatorInfo info;
  GPUSubBlock       **blocks;
  uint32_t            blockCount;
  uint32_t            blockCapacity;
#if defined(_WIN32) || defined(WIN32)
  SRWLOCK             lock;
#else
  pthread_mutex_t     lock;
#endif
  uint32_t            warmKeys[GPU_SUB_WARM_MAX];  /* first blocks a warm-up makes */
  uint8_t             warmState[GPU_SUB_WARM_MAX]; /* GPU_SUB_WARM_QUEUED, _MAKING */
  uint32_t            warmCount;
} GPUSubAllocator;

typedef struct GPUSubAllocation {
  GPUSubBlock *block; /* NULL: not placed */
  uint64_t     offset;
  uint64_t     size;
} GPUSubAllocation;

GPU_HIDE
bool
gpuSubInit(GPUSubAllocator *alloc, const GPUSubAllocatorInfo *info);

/* every block goes back, whatever still lives in it */
GPU_HIDE
void
gpuSubDestroy(GPUSubAllocator *alloc);

/* alignment: a power of two; false when size is over maxResourceSize (and
 * maxLargeSize) or no block can be had */
GPU_HIDE
bool
gpuSubAllocate(GPUSubAllocator  *alloc,
               uint32_t          key,
               uint64_t          size,
               uint64_t          alignment,
               GPUSubAllocation *out);

/* a warm-up's first blocks: keys queued, then made by its threads */
GPU_HIDE
void
gpuSubQueue(GPUSubAllocator *alloc, const uint32_t *keys, uint32_t count);

GPU_HIDE
int
gpuSubMakeQueued(GPUSubAllocator *alloc);

GPU_HIDE
void
gpuSubFree(GPUSubAllocator *alloc, const GPUSubAllocation *allocation);

/* empty blocks go back, but the newest of each key where keepNewest; without
 * it (a full trim) a large one still in use goes once its range is freed */
GPU_HIDE
void
gpuSubTrim(GPUSubAllocator *alloc, bool keepNewest);

#endif /* gpu_suballoc_internal_h */
