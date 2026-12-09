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

/* small buffers and textures placed in pooled heaps: one driver allocation
 * serves many resources, so creating and destroying them stays out of the
 * kernel. Metal 4 devices only: their command buffers order work through
 * GPU-C's barriers. classic ones track a heap as one resource, so anything
 * writing in it makes later passes wait: a compute pass and the render pass
 * after it run one after the other in one heap, and pooling only what
 * shaders read still lets uploads and readback copies write there.
 * command buffers hold what they use (a placed resource on their held list,
 * its heap in their residency set), so a destroyed resource's space is reused
 * only once the GPU is done with it. GPU_RESOURCE_POOL=0 turns the
 * pool off. */

#include "../common.h"

#include <mach/vm_page_size.h>
#include <stdlib.h>
#include <string.h>

/* buffers of a page or more keep page-aligned host memory (it can back
 * another buffer, GPU_BUFFER_HOST_MEMORY_EXT): page multiples in heaps of
 * their own, where every offset stays a page multiple */
enum {
  MT_POOL_BUFFERS          = 0,
  MT_POOL_PAGE_BUFFERS     = 1,
  MT_POOL_SHARED_TEXTURES  = 2,
  MT_POOL_PRIVATE_TEXTURES = 3,
  MT_POOL_SMALL_KINDS      = 4,
  /* over MT_POOL_MAX_RESOURCE: each alone in a heap of about its size (mt_placeLarge) */
  MT_POOL_LARGE_BUFFERS          = 4,
  MT_POOL_LARGE_SHARED_TEXTURES  = 5,
  MT_POOL_LARGE_PRIVATE_TEXTURES = 6,
  MT_POOL_KINDS                  = 7,
  MT_POOL_MAX_HEAPS              = 16
};

/* a kind's first heap, each next one twice the largest it has (up to the
 * largest, and twice what it's made for): after a burst's heaps went empty
 * and were trimmed, small again. The first resources made are mostly kept
 * for a device's life and pin their heap: 2 MB first heaps hold 8 MB at
 * rest where 8 MB ones held 32; a first resource past half of one makes
 * the next heap at its first submit (+0.06 ms CPU) */
#define MT_POOL_FIRST_HEAP   ((NSUInteger)2u << 20)
#define MT_POOL_LARGEST_HEAP ((NSUInteger)64u << 20)
#define MT_POOL_MAX_RESOURCE ((NSUInteger)4u << 20)
#define MT_POOL_MAX_LARGE    ((NSUInteger)256u << 20) /* larger: an allocation of its own */
#define MT_POOL_LARGE_GRAIN  ((NSUInteger)1u << 20)   /* a large heap's size: its resource's, rounded up to this */

struct MTResourcePool {
  os_unfair_lock   lock;
  id<MTLHeap>      heaps[MT_POOL_KINDS][MT_POOL_MAX_HEAPS];
  NSUInteger       first, largest; /* heap sizes: a kind's first, the most one grows to */
  uint32_t         count[MT_POOL_KINDS];
  dispatch_group_t warming; /* the first heaps, made on a worker */
};

static id<MTLHeap>
mt_newPoolHeap(GPUDeviceMT *deviceMT, MTLStorageMode storageMode, NSUInteger size) {
  MTLHeapDescriptor *heapDesc;
  id<MTLHeap>        heap;

  heapDesc                    = [MTLHeapDescriptor new];
  heapDesc.type               = MTLHeapTypeAutomatic;
  heapDesc.storageMode        = storageMode;
  heapDesc.cpuCacheMode       = MTLCPUCacheModeDefaultCache;
  heapDesc.hazardTrackingMode = MTLHazardTrackingModeTracked;
  heapDesc.size               = size;
  heap                        = [deviceMT->device newHeapWithDescriptor:heapDesc];
  [heapDesc release];

#if GPU_BUILD_WITH_DEBUG_MARKERS
  if (heap)
    heap.label = @"gpu-resource-pool";
#endif

  return heap;
}

/* the first heap of each kind, made and made resident on a worker while the
 * app starts: a heap's first residency maps all of it, and a page's first
 * submit paid that (four 8 MB heaps: +1.8 M instructions, +0.7 ms CPU on an
 * M-series Mac). Nothing waits for it: an allocation that comes first makes
 * its own heap as before, and the worker's spare is let go */
static void
mt_warmResourcePool(GPUDeviceMT *deviceMT, MTResourcePool *pool) {
  id<MTLHeap> made[MT_POOL_KINDS] = {nil};
  uint32_t    kind, kept;

  for (kind = 0u; kind < MT_POOL_SMALL_KINDS; kind++)
    made[kind] = mt_newPoolHeap(deviceMT,
                                kind == MT_POOL_PRIVATE_TEXTURES ? MTLStorageModePrivate : MTLStorageModeShared,
                                pool->first);

  kept = 0u;
  os_unfair_lock_lock(&pool->lock);
  for (kind = 0u; kind < MT_POOL_KINDS; kind++) {
    if (!made[kind] || pool->count[kind]) {
      [made[kind] release];
      made[kind] = nil;
      continue;
    }
    pool->heaps[kind][pool->count[kind]++] = made[kind];
    kept++;
  }
  os_unfair_lock_unlock(&pool->lock);

  /* a hint, kept for the heaps' life; the set itself can go */
#if MT_HAS_METAL4
  if (@available(macOS 15.0, iOS 18.0, *)) {
    MTLResidencySetDescriptor *setDesc;
    id<MTLResidencySet>        set;

    if (!kept)
      return;

    setDesc = [MTLResidencySetDescriptor new];
    set     = [deviceMT->device newResidencySetWithDescriptor:setDesc error:nil];
    [setDesc release];

    if (!set)
      return;

    for (kind = 0u; kind < MT_POOL_KINDS; kind++) {
      if (made[kind])
        [set addAllocation:made[kind]];
    }

    [set commit];
    [set requestResidency];
    [set release];
  }
#endif
}

/* a heap size from the environment in KB (GPU_POOL_FIRST_KB, GPU_POOL_LARGEST_KB: measuring a device's memory
 * against its first frames), else the default; a power of two from 64 KB */
static NSUInteger
mt_poolSize(const char *name, NSUInteger fallback) {
  const char        *env;
  unsigned long long kb;
  NSUInteger         size;

  if (!(env = getenv(name)) || !(kb = strtoull(env, NULL, 10)) || kb < 64u || kb > (1ull << 22))
    return fallback;
  for (size = (NSUInteger)64u << 10; size < (NSUInteger)(kb << 10); size <<= 1u) {}
  return size;
}

GPU_HIDE
void
mt_initResourcePool(GPUDeviceMT *deviceMT) {
  MTResourcePool *pool;
  const char     *env;

  if (!deviceMT || deviceMT->commandMode != MTCommandMode4
      || ((env = getenv("GPU_RESOURCE_POOL")) && strcmp(env, "0") == 0)
      || ![deviceMT->device respondsToSelector:@selector(hasUnifiedMemory)]
      || !deviceMT->device.hasUnifiedMemory)
    return;

  if (!(pool = calloc(1, sizeof(*pool))))
    return;

  pool->lock    = OS_UNFAIR_LOCK_INIT;
  pool->first   = mt_poolSize("GPU_POOL_FIRST_KB", MT_POOL_FIRST_HEAP);
  pool->largest = mt_poolSize("GPU_POOL_LARGEST_KB", MT_POOL_LARGEST_HEAP);
  if (pool->largest < pool->first)
    pool->largest = pool->first;

  deviceMT->resourcePool = pool;

  /* the device outlives the worker: destroying the pool waits for it. GPU_POOL_WARM=0 (measuring): none made ahead */
  if (!((env = getenv("GPU_POOL_WARM")) && strcmp(env, "0") == 0) && (pool->warming = dispatch_group_create())) {
    dispatch_group_async(pool->warming, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      mt_warmResourcePool(deviceMT, pool);
    });
  }
}

GPU_HIDE
void
mt_destroyResourcePool(GPUDeviceMT *deviceMT) {
  MTResourcePool *pool;
  uint32_t        kind, i;

  if (!deviceMT || !(pool = deviceMT->resourcePool))
    return;

  if (pool->warming) {
    dispatch_group_wait(pool->warming, DISPATCH_TIME_FOREVER);
    dispatch_release(pool->warming);
  }

  /* resources still alive keep their heap */
  for (kind = 0u; kind < MT_POOL_KINDS; kind++) {
    for (i = 0u; i < pool->count[kind]; i++)
      [pool->heaps[kind][i] release];
  }

  free(pool);
  deviceMT->resourcePool = NULL;
}

/* heaps nothing lives in, but the newest of each kind where keepNewest: a large kind's only up to the largest heap's
 * size (one past it, an image's say, waits for nothing like it) */

GPU_HIDE
void
mt_trimResourcePool(GPUDeviceMT *deviceMT, bool keepNewest) {
  MTResourcePool *pool;
  uint32_t        kind, i, kept;
  bool            newest;

  if (!deviceMT || !(pool = deviceMT->resourcePool))
    return;

  os_unfair_lock_lock(&pool->lock);
  for (kind = 0u; kind < MT_POOL_KINDS; kind++) {
    kept = 0u;
    for (i = 0u; i < pool->count[kind]; i++) {
      newest = keepNewest && i + 1u == pool->count[kind]
               && (kind < MT_POOL_SMALL_KINDS || pool->heaps[kind][i].size <= pool->largest);
      if (!newest && pool->heaps[kind][i].usedSize == 0u) {
        [pool->heaps[kind][i] release];
        continue;
      }
      pool->heaps[kind][kept++] = pool->heaps[kind][i];
    }
    pool->count[kind] = kept;
  }
  os_unfair_lock_unlock(&pool->lock);
}

/* GPUTrimDevice: a heap's usedSize counts its resources still alive, those work given to a queue holds too.
 * GPU_TRIM_ALL: the queues' idle staging and idle command buffers' memory too */
GPU_HIDE
void
mt_trimDevice(GPUDevice *__restrict device, GPUTrimFlags flags) {
  GPUDeviceMT *deviceMT;
  uint32_t     i;

  deviceMT = device ? device->_priv : NULL;
  mt_trimResourcePool(deviceMT, (flags & GPU_TRIM_ALL) == 0u);

  if (deviceMT && (flags & GPU_TRIM_ALL)) {
    for (i = 0u; i < deviceMT->nCreatedQueues; i++) {
      if (!deviceMT->createdQueues[i])
        continue;
      mt_trimCommandBuffers(deviceMT, mt_commandQueue(deviceMT->createdQueues[i]));
      mt_trimTransfers(deviceMT->createdQueues[i]);
    }
  }
}

static id
mt_placeIn(id<MTLHeap> heap, MTLTextureDescriptor *desc, NSUInteger length) {
  return desc ? (id)[heap newTextureWithDescriptor:desc]
              : (id)[heap newBufferWithLength:length options:heap.resourceOptions];
}

/* a resource over MT_POOL_MAX_RESOURCE: alone in a heap of about its size, which stays when it goes, for the next one
 * that fits (half as large again at most, so no more than that lies idle under it). one made again and again (a
 * layer each pass, say) is then placed in memory already made resident, where a fresh allocation's first residency
 * maps all of it (~20 us a MB, at the submit). never beside small ones, which would keep it: two
 * or three large ones in a shared block leave gaps too small for the next (the reason for MT_POOL_MAX_RESOURCE).
 * empty heaps a new one passes over stay while they come to the largest heap's size, newest first; GPUTrimDevice lets
 * them go. nil: too large, or no heap (the caller makes it alone) */

static id
mt_placeLarge(GPUDeviceMT          *deviceMT,
              uint32_t              kind,
              MTLStorageMode        storageMode,
              MTLSizeAndAlign       sizeAndAlign,
              MTLTextureDescriptor *desc,
              NSUInteger            length) {
  MTResourcePool *pool;
  id<MTLHeap>     heap, gone[MT_POOL_MAX_HEAPS];
  NSUInteger      need, spare;
  id              resource;
  uint32_t        i, kept, goneCount;
  bool            room;

  pool = deviceMT->resourcePool;
  need = sizeAndAlign.size;
  if (need > MT_POOL_MAX_LARGE)
    return nil;

  resource  = nil;
  goneCount = 0u;
  os_unfair_lock_lock(&pool->lock);

  for (i = pool->count[kind]; i > 0u && !resource; i--) {
    heap = pool->heaps[kind][i - 1u];
    if (heap.usedSize == 0u && heap.size >= need && heap.size - need <= need / 2u)
      resource = mt_placeIn(heap, desc, length);
  }

  if (!resource) {
    spare = 0u;
    for (i = pool->count[kind]; i > 0u; i--) {
      heap = pool->heaps[kind][i - 1u];
      if (heap.usedSize == 0u && (spare += heap.size) > pool->largest) {
        gone[goneCount++]         = heap;
        pool->heaps[kind][i - 1u] = nil;
      }
    }

    kept = 0u;
    for (i = 0u; i < pool->count[kind]; i++) {
      if (pool->heaps[kind][i])
        pool->heaps[kind][kept++] = pool->heaps[kind][i];
    }

    /* full: the oldest empty one makes room */
    for (i = 0u; kept == MT_POOL_MAX_HEAPS && i < kept; i++) {
      if (pool->heaps[kind][i].usedSize == 0u) {
        gone[goneCount++] = pool->heaps[kind][i];
        memmove(&pool->heaps[kind][i], &pool->heaps[kind][i + 1u], (kept - i - 1u) * sizeof(id<MTLHeap>));
        kept--;
      }
    }
    pool->count[kind] = kept;
  }

  os_unfair_lock_unlock(&pool->lock);

  for (i = 0u; i < goneCount; i++)
    [gone[i] release];

  if (resource)
    return resource;

  /* made outside the lock: the heap is this resource's alone till it's listed */
  if (!(heap = mt_newPoolHeap(deviceMT, storageMode, (need + MT_POOL_LARGE_GRAIN - 1u) & ~(MT_POOL_LARGE_GRAIN - 1u))))
    return nil;

  if (!(resource = mt_placeIn(heap, desc, length))) {
    [heap release];
    return nil;
  }

  os_unfair_lock_lock(&pool->lock);
  if ((room = pool->count[kind] < MT_POOL_MAX_HEAPS))
    pool->heaps[kind][pool->count[kind]++] = heap;
  os_unfair_lock_unlock(&pool->lock);

  /* no room: the resource keeps its heap, which goes with it */
  if (!room)
    [heap release];

  return resource;
}

/* newest heaps first: they are the largest */

static id
mt_placeResource(GPUDeviceMT          *deviceMT,
                 uint32_t              kind,
                 MTLStorageMode        storageMode,
                 MTLSizeAndAlign       sizeAndAlign,
                 MTLTextureDescriptor *desc,
                 NSUInteger            length) {
  MTResourcePool    *pool;
  id<MTLHeap>        heap;
  NSUInteger         size;
  id                 resource;
  uint32_t           i;

  pool = deviceMT->resourcePool;
  if (!pool || !sizeAndAlign.size)
    return nil;

  if (sizeAndAlign.size > MT_POOL_MAX_RESOURCE)
    return mt_placeLarge(deviceMT,
                         kind == MT_POOL_SHARED_TEXTURES    ? MT_POOL_LARGE_SHARED_TEXTURES
                         : kind == MT_POOL_PRIVATE_TEXTURES ? MT_POOL_LARGE_PRIVATE_TEXTURES
                                                            : MT_POOL_LARGE_BUFFERS,
                         storageMode, sizeAndAlign, desc, length);

  resource = nil;
  os_unfair_lock_lock(&pool->lock);

  /* placed straight in each heap, the newest first: one where it doesn't fit gives nil. asking each heap's largest
     free range first walked its free list (most of a small buffer's create once a heap held thousands) */
  for (i = pool->count[kind]; i > 0u && !resource; i--) {
    heap     = pool->heaps[kind][i - 1u];
    resource = mt_placeIn(heap, desc, length);
  }

  if (!resource && pool->count[kind] == MT_POOL_MAX_HEAPS) {
    os_unfair_lock_unlock(&pool->lock);
    mt_trimResourcePool(deviceMT, true);
    os_unfair_lock_lock(&pool->lock);
  }

  if (!resource && pool->count[kind] < MT_POOL_MAX_HEAPS) {
    size = pool->first;
    for (i = 0u; i < pool->count[kind]; i++) {
      if (pool->heaps[kind][i].size >= size && size < pool->largest)
        size = pool->heaps[kind][i].size * 2u;
    }
    if (size > pool->largest)
      size = pool->largest;
    while (size < 2u * sizeAndAlign.size)
      size *= 2u;

    heap = mt_newPoolHeap(deviceMT, storageMode, size);

    if (heap) {
      pool->heaps[kind][pool->count[kind]++] = heap;
      resource = mt_placeIn(heap, desc, length);
    }
  }

  os_unfair_lock_unlock(&pool->lock);

  return resource;
}

/* a texture surely under MT_POOL_MAX_RESOURCE: 16 bytes a texel (the widest
 * uncompressed format) and a third more for its mip levels. asking its size
 * builds a whole texture in the driver (a third of a pooled create), so
 * these skip it and go straight into the newest heap; nil: not that small,
 * no heap yet, or the newest is full (then sizes are asked, every heap tried) */

static id<MTLTexture>
mt_tryNewest(GPUDeviceMT *deviceMT, uint32_t kind, MTLTextureDescriptor *desc) {
  MTResourcePool *pool;
  id<MTLTexture>  texture;
  uint64_t        texels;

  texels = (uint64_t)desc.width * desc.height * desc.depth * desc.arrayLength * desc.sampleCount;
  if (desc.textureType == MTLTextureTypeCube || desc.textureType == MTLTextureTypeCubeArray)
    texels *= 6u;
  if (desc.mipmapLevelCount > 1u)
    texels += texels / 3u + 1u;

  if (!texels || texels > MT_POOL_MAX_RESOURCE / 16u)
    return nil;

  pool    = deviceMT->resourcePool;
  texture = nil;

  os_unfair_lock_lock(&pool->lock);
  if (pool->count[kind])
    texture = [pool->heaps[kind][pool->count[kind] - 1u] newTextureWithDescriptor:desc];
  os_unfair_lock_unlock(&pool->lock);

  return texture;
}

GPU_HIDE
id<MTLBuffer>
mt_poolBuffer(GPUDeviceMT *deviceMT, NSUInteger length) {
  MTLSizeAndAlign sizeAndAlign;
  id<MTLBuffer>   buffer;
  NSUInteger      page;
  uint32_t        kind;

  if (!deviceMT || !deviceMT->resourcePool || !length || length > MT_POOL_MAX_LARGE)
    return nil;

  page = (NSUInteger)vm_page_size;
  kind = MT_POOL_BUFFERS;
  if (length >= page) {
    kind   = MT_POOL_PAGE_BUFFERS;
    length = (length + page - 1u) & ~(page - 1u);
  }

  sizeAndAlign = [deviceMT->device heapBufferSizeAndAlignWithLength:length
                                                            options:MTLResourceStorageModeShared];
  if (kind == MT_POOL_PAGE_BUFFERS && (sizeAndAlign.size & (page - 1u)))
    return nil;

  buffer = mt_placeResource(deviceMT, kind, MTLStorageModeShared, sizeAndAlign, nil, length);

  if (buffer && kind == MT_POOL_PAGE_BUFFERS && ((uintptr_t)buffer.contents & (page - 1u))) {
    [buffer release];
    buffer = nil;
  }

  return buffer;
}

/* desc's storage mode: private or shared; managed (copy destinations on
 * macOS) is shared here, which is the same memory on unified-memory GPUs */

GPU_HIDE
id<MTLTexture>
mt_poolTexture(GPUDeviceMT *deviceMT, MTLTextureDescriptor *desc) {
  MTLSizeAndAlign sizeAndAlign;
  MTLStorageMode  storageMode, original;
  id<MTLTexture>  texture;
  uint32_t        kind;

  if (!deviceMT || !deviceMT->resourcePool || !desc)
    return nil;

  storageMode = original = desc.storageMode;
#if TARGET_OS_OSX
  if (storageMode == MTLStorageModeManaged)
    storageMode = MTLStorageModeShared;
#endif

  if (storageMode != MTLStorageModeShared && storageMode != MTLStorageModePrivate)
    return nil;

  desc.storageMode = storageMode;
  kind             = storageMode == MTLStorageModeShared ? MT_POOL_SHARED_TEXTURES : MT_POOL_PRIVATE_TEXTURES;

  /* surely small: straight into the newest heap, which says when it's full */
  if ((texture = mt_tryNewest(deviceMT, kind, desc)))
    return texture;

  sizeAndAlign = [deviceMT->device heapTextureSizeAndAlignWithDescriptor:desc];
  texture      = mt_placeResource(deviceMT, kind, storageMode, sizeAndAlign, desc, 0u);

  if (!texture)
    desc.storageMode = original;

  return texture;
}
