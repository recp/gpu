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
 * command buffers hold what they use (a placed resource on their held list),
 * so a destroyed resource's space is reused only once the GPU is done with
 * it. every heap is resident from its making till it goes, through one set
 * on every queue (mt_poolResidencySet): in a command buffer's own set, which
 * is emptied once the GPU is done with it, a heap was made resident again at
 * each commit. a new heap joins the set at once, but the commit that maps it
 * (~20 us a MB) runs on a worker, off the thread making the resource; work
 * committed after it commits it first only if the worker hasn't yet
 * (mt_poolResident). GPU_RESOURCE_POOL=0 turns the pool off. */

#include "../common.h"
#include "../../../api/format_internal.h"

#import <objc/runtime.h>
#include <mach/vm_page_size.h>
#include <stdatomic.h>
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
  MT_POOL_MAX_HEAPS              = 16,
  MT_POOL_MEDIUMS                = 1, /* a large kind's chain of medium ones (MT_POOL_MEDIUM), apart from its large */
  MT_POOL_MAX_DRAINING           = (MT_POOL_KINDS - MT_POOL_SMALL_KINDS) * 2 * MT_POOL_MAX_HEAPS,
  /* a small texture kind's chains: one a pixel format, past that many the last one shared */
  MT_POOL_FORMATS = 8,
  MT_POOL_PENDING = 64 /* heaps made since the set's last commit; more: added by the thread making them */
};

/* small textures of one pixel format in heaps of their own. what one format holds tends to live alike, and differently
 * from another's (intermediate layers or targets drawn into and dropped after a burst, images uploaded and kept):
 * placed side by side, the few made mid-burst and kept would each pin one of the burst's heaps, grown to 64 MB, once
 * the rest went. apart, the burst's heaps empty and go with a full trim. an empty heap no larger than a chain would
 * make next is taken from another chain (the warm-up's spare too) rather than made */
typedef struct MTPoolChain {
  id<MTLHeap>    heaps[MT_POOL_MAX_HEAPS]; /* small kinds': newest last, the largest */
  uint32_t       count;
  MTLPixelFormat format; /* invalid: buffers, a large kind, or the warm-up's spare */
} MTPoolChain;

/* a chain's first heap, each next one twice the largest it has (up to the
 * largest, and at least what it's made for: twice that left one kept alone
 * in a heap twice its size): after a burst's heaps went empty and were
 * trimmed, small again. The first resources made are mostly kept for a
 * device's life and pin their heap, each chain's first: 1 MB ones held
 * 6 MB more at rest than these, and smaller ones no less */
#define MT_POOL_FIRST_HEAP   ((NSUInteger)256u << 10)
#define MT_POOL_LARGEST_HEAP ((NSUInteger)64u << 20)
#define MT_POOL_MAX_RESOURCE ((NSUInteger)4u << 20)
#define MT_POOL_MAX_LARGE    ((NSUInteger)256u << 20) /* larger: an allocation of its own */
#define MT_POOL_LARGE_GRAIN  ((NSUInteger)1u << 20)   /* a large heap's size: its resource's, rounded up to this */

/* from MT_POOL_MEDIUM, one a chain would grow for, over half the heap it would make, is alone as a large one
 * (mt_placeLarge), in a heap of its size to MT_POOL_MEDIUM_GRAIN, kept for the next of about its size as large ones
 * are: in the chain's new heap it took half of it or more, and one kept (an image, a tile array) held the rest empty
 * at rest. once the chain made heaps twice its size it goes in, as it does when its kind's MT_POOL_MAX_HEAPS mediums
 * are alone already (large ones keep their own) */
#define MT_POOL_MEDIUM       ((NSUInteger)512u << 10)
#define MT_POOL_MEDIUM_GRAIN ((NSUInteger)64u << 10)

struct MTResourcePool {
  os_unfair_lock    lock;
  MTPoolChain       chains[MT_POOL_KINDS][MT_POOL_FORMATS]; /* buffers': the first alone; large kinds': and mediums */
  id<MTLHeap>       draining[MT_POOL_MAX_DRAINING]; /* large heaps a full trim found in use: go with their resource */
  NSUInteger        first, largest; /* heap sizes: a chain's first, the most one grows to */
  uint32_t          drainingCount;
  atomic_uint       refs;          /* the device's, and one a large resource alive (its MTPoolLargeGone) */
  dispatch_group_t  workers;       /* the first heaps made, residency committed: on workers */
  id                resident;      /* MTLResidencySet (Metal 4): every heap, on every queue; nil once the device went */
  os_unfair_lock    residentLock;  /* its changes and commits, apart from placing */
  os_unfair_lock    pendingLock;   /* the heaps made, to add at its next commit: held only to list or take them */
  id<MTLHeap>       pending[MT_POOL_PENDING];
  uint32_t          pendingCount;
  _Atomic(uint64_t) residentAsked; /* additions asked, counted (under pendingLock); those committed (mt__poolCommit) */
  _Atomic(uint64_t) residentDone;
  bool              residentWorker; /* new heaps committed on a worker; GPU_POOL_RESIDENT_WORKER=0: by their first use */
};

static void
mt__poolUnref(MTResourcePool *pool) {
  if (atomic_fetch_sub_explicit(&pool->refs, 1u, memory_order_acq_rel) != 1u)
    return;

  if (pool->workers)
    dispatch_release(pool->workers);
  free(pool);
}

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

#if MT_HAS_METAL4
/* the heaps listed since the last commit into set, under residentLock; bump: one more addition asked (the caller's,
 * added after these). the additions asked so far */
API_AVAILABLE(macos(15.0), ios(18.0))
static uint64_t
mt__poolTake(MTResourcePool *pool, id<MTLResidencySet> set, bool bump) {
  id<MTLHeap> taken[MT_POOL_PENDING];
  uint64_t    asked;
  uint32_t    count, i;

  os_unfair_lock_lock(&pool->pendingLock);
  count = pool->pendingCount;
  memcpy(taken, pool->pending, count * sizeof(id<MTLHeap>));
  pool->pendingCount = 0u;
  asked              = atomic_load_explicit(&pool->residentAsked, memory_order_relaxed) + (bump ? 1u : 0u);
  atomic_store_explicit(&pool->residentAsked, asked, memory_order_release);
  os_unfair_lock_unlock(&pool->pendingLock);

  for (i = 0u; i < count; i++)
    [set addAllocation:taken[i]];

  return asked;
}
#endif

/* the set's changes up to ticket committed, here unless done already (a
 * worker's, or work's that used the heap first) */
static void
mt__poolCommit(MTResourcePool *pool, uint64_t ticket) {
#if MT_HAS_METAL4
  uint64_t asked;

  if (atomic_load_explicit(&pool->residentDone, memory_order_acquire) >= ticket)
    return;

  if (@available(macOS 15.0, iOS 18.0, *)) {
    os_unfair_lock_lock(&pool->residentLock);
    if (pool->resident && atomic_load_explicit(&pool->residentDone, memory_order_relaxed) < ticket) {
      asked = mt__poolTake(pool, pool->resident, false);
      [(id<MTLResidencySet>)pool->resident commit];
      atomic_store_explicit(&pool->residentDone, asked, memory_order_release);
    }
    os_unfair_lock_unlock(&pool->residentLock);
  }
#else
  GPU__UNUSED(pool);
  GPU__UNUSED(ticket);
#endif
}

/* heaps into and out of the queues' set: before a heap's resources are handed
 * out, after the last of them went (usedSize 0), so no work using it is in
 * flight. a removal is committed at once (nothing to map); an addition only
 * listed, its commit (which maps the heap) on a worker unless now. listed
 * apart from the set: a commit in progress, mapping heaps made before, held
 * the thread making the next one till it was done (most of a burst of
 * creates after a full trim); the commit takes them in */
static void
mt__poolResidency(MTResourcePool *pool, id<MTLHeap> const *added, uint32_t addCount, id<MTLHeap> const *removed,
                  uint32_t removeCount, bool now) {
#if MT_HAS_METAL4
  id<MTLResidencySet> set;
  uint64_t            ticket;
  uint32_t            i;
  bool                later;

  if (!(addCount + removeCount))
    return;

  if (@available(macOS 15.0, iOS 18.0, *)) {
    later  = false;
    ticket = 0u;

    if (!now && !removeCount) {
      os_unfair_lock_lock(&pool->pendingLock);
      if (pool->pendingCount + addCount <= MT_POOL_PENDING) {
        memcpy(&pool->pending[pool->pendingCount], added, addCount * sizeof(id<MTLHeap>));
        pool->pendingCount += addCount;
        ticket   = atomic_load_explicit(&pool->residentAsked, memory_order_relaxed) + 1u;
        atomic_store_explicit(&pool->residentAsked, ticket, memory_order_release);
        addCount = 0u;
      }
      os_unfair_lock_unlock(&pool->pendingLock);
      later = !addCount && pool->residentWorker;
    }

    /* listed above unless the list was full */
    if (addCount + removeCount) {
      os_unfair_lock_lock(&pool->residentLock);
      if ((set = pool->resident)) {
        /* those listed first: one of them removed here goes after it was added */
        ticket = mt__poolTake(pool, set, addCount != 0u);
        for (i = 0u; i < removeCount; i++)
          [set removeAllocation:removed[i]];
        for (i = 0u; i < addCount; i++)
          [set addAllocation:added[i]];
        if (now || removeCount) {
          [set commit];
          atomic_store_explicit(&pool->residentDone, ticket, memory_order_release);
        } else {
          later = pool->residentWorker;
        }
      }
      os_unfair_lock_unlock(&pool->residentLock);
    }

    /* the pool outlives it: destroying it waits for its workers */
    if (later) {
      dispatch_group_async(pool->workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        mt__poolCommit(pool, ticket);
      });
    }
  }
#else
  GPU__UNUSED(pool);
  GPU__UNUSED(added);
  GPU__UNUSED(addCount);
  GPU__UNUSED(removed);
  GPU__UNUSED(removeCount);
  GPU__UNUSED(now);
#endif
}

/* the first heap of each kind, made and made resident on a worker while the
 * app starts: a heap's first residency maps all of it, and a page's first
 * submit paid that (four 8 MB heaps: +1.8 M instructions, +0.7 ms CPU on an
 * M-series Mac). Nothing waits for it: an allocation that comes first makes
 * its own heap as before, and the worker's spare is let go */
static void
mt_warmResourcePool(GPUDeviceMT *deviceMT, MTResourcePool *pool) {
  id<MTLHeap> made[MT_POOL_KINDS] = {nil}, all[MT_POOL_SMALL_KINDS];
  uint32_t    kind, kept, count, spares;

  for (kind = 0u; kind < MT_POOL_SMALL_KINDS; kind++)
    made[kind] = mt_newPoolHeap(deviceMT,
                                kind == MT_POOL_PRIVATE_TEXTURES ? MTLStorageModePrivate : MTLStorageModeShared,
                                pool->first);

  /* resident before any of them is listed, so before anything is placed in them */
  for (kind = 0u, count = 0u; kind < MT_POOL_SMALL_KINDS; kind++) {
    if (made[kind])
      all[count++] = made[kind];
  }
  mt__poolResidency(pool, all, count, NULL, 0u, true);

  /* a texture kind's in its first chain, untagged: the first chain of any format to need a heap takes it */
  kept = spares = 0u;
  os_unfair_lock_lock(&pool->lock);
  for (kind = 0u; kind < MT_POOL_SMALL_KINDS; kind++) {
    if (!made[kind])
      continue;
    if (pool->chains[kind][0].count) {
      all[spares++] = made[kind];
      continue;
    }
    pool->chains[kind][0].heaps[pool->chains[kind][0].count++] = made[kind];
    kept++;
  }
  os_unfair_lock_unlock(&pool->lock);

  mt__poolResidency(pool, NULL, 0u, all, spares, true);
  for (kind = 0u; kind < spares; kind++)
    [all[kind] release];

  /* mapped now, on this worker, not at the first submit */
#if MT_HAS_METAL4
  if (kept && pool->resident) {
    if (@available(macOS 15.0, iOS 18.0, *))
      [(id<MTLResidencySet>)pool->resident requestResidency];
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

  pool->lock        = OS_UNFAIR_LOCK_INIT;
  pool->pendingLock = OS_UNFAIR_LOCK_INIT;
  pool->first       = mt_poolSize("GPU_POOL_FIRST_KB", MT_POOL_FIRST_HEAP);
  pool->largest     = mt_poolSize("GPU_POOL_LARGEST_KB", MT_POOL_LARGEST_HEAP);
  if (pool->largest < pool->first)
    pool->largest = pool->first;
  atomic_init(&pool->refs, 1u);
  atomic_init(&pool->residentAsked, 0u);
  atomic_init(&pool->residentDone, 0u);

  /* GPU_POOL_RESIDENT_WORKER=0 (measuring): a new heap's commit left to the first work using it */
  pool->workers        = dispatch_group_create();
  pool->residentWorker = pool->workers && !((env = getenv("GPU_POOL_RESIDENT_WORKER")) && strcmp(env, "0") == 0);

  deviceMT->resourcePool = pool;

#if MT_HAS_METAL4
  if (@available(macOS 26.0, iOS 26.0, *)) {
    MTLResidencySetDescriptor *setDesc;

    pool->residentLock      = OS_UNFAIR_LOCK_INIT;
    setDesc                 = [MTLResidencySetDescriptor new];
    setDesc.initialCapacity = 16u;
#  if GPU_BUILD_WITH_DEBUG_MARKERS
    setDesc.label = @"gpu-resource-pool";
#  endif
    pool->resident = [deviceMT->device newResidencySetWithDescriptor:setDesc error:nil];
    [setDesc release];
  }
#endif

  /* the device outlives the worker: destroying the pool waits for it. GPU_POOL_WARM=0 (measuring): none made ahead */
  if (!((env = getenv("GPU_POOL_WARM")) && strcmp(env, "0") == 0) && pool->workers) {
    dispatch_group_async(pool->workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      mt_warmResourcePool(deviceMT, pool);
    });
  }
}

/* resources still alive keep their heap; the pool itself stays till the last
 * large one goes (its MTPoolLargeGone), holding nothing then */
GPU_HIDE
void
mt_destroyResourcePool(GPUDeviceMT *deviceMT) {
  MTResourcePool *pool;
  id<MTLHeap>     heaps[MT_POOL_KINDS * MT_POOL_FORMATS * MT_POOL_MAX_HEAPS + MT_POOL_MAX_DRAINING];
  MTPoolChain    *chain;
  id              set;
  uint32_t        kind, c, i, count;

  if (!deviceMT || !(pool = deviceMT->resourcePool))
    return;

  if (pool->workers)
    dispatch_group_wait(pool->workers, DISPATCH_TIME_FOREVER);

  count = 0u;
  os_unfair_lock_lock(&pool->lock);
  for (kind = 0u; kind < MT_POOL_KINDS; kind++) {
    for (c = 0u; c < MT_POOL_FORMATS; c++) {
      chain = &pool->chains[kind][c];
      for (i = 0u; i < chain->count; i++)
        heaps[count++] = chain->heaps[i];
      chain->count = 0u;
    }
  }
  for (i = 0u; i < pool->drainingCount; i++)
    heaps[count++] = pool->draining[i];
  pool->drainingCount = 0u;
  os_unfair_lock_unlock(&pool->lock);

  /* none listed for the set once they're let go: a large resource going meanwhile commits it */
  os_unfair_lock_lock(&pool->pendingLock);
  pool->pendingCount = 0u;
  os_unfair_lock_unlock(&pool->pendingLock);

  for (i = 0u; i < count; i++)
    [heaps[i] release];

  /* under its lock: a large resource going on another thread meanwhile may be taking a heap out of it */
  os_unfair_lock_lock(&pool->residentLock);
  set            = pool->resident;
  pool->resident = nil;
  os_unfair_lock_unlock(&pool->residentLock);
  [set release];

  deviceMT->resourcePool = NULL;
  mt__poolUnref(pool);
}

/* draining heaps whose resource went, out of the pool: under its lock */
static uint32_t
mt__poolDrained(MTResourcePool *pool, id<MTLHeap> *gone) {
  uint32_t i, kept, goneCount;

  for (i = kept = goneCount = 0u; i < pool->drainingCount; i++) {
    if (pool->draining[i].usedSize == 0u)
      gone[goneCount++] = pool->draining[i];
    else
      pool->draining[kept++] = pool->draining[i];
  }
  pool->drainingCount = kept;

  return goneCount;
}

/* heaps nothing lives in, but the newest of each chain where keepNewest: a large kind's only up to the largest heap's
 * size (one past it, an image's say, waits for nothing like it). without keepNewest (GPU_TRIM_ALL), a large heap
 * still in use (its resource destroyed after this, or work in flight holding it) is draining: resident till its
 * resource goes, then let go (MTPoolLargeGone) rather than kept empty for a next one that may never come */

GPU_HIDE
void
mt_trimResourcePool(GPUDeviceMT *deviceMT, bool keepNewest) {
  MTResourcePool *pool;
  MTPoolChain    *chain;
  id<MTLHeap>     gone[MT_POOL_KINDS * MT_POOL_FORMATS * MT_POOL_MAX_HEAPS + MT_POOL_MAX_DRAINING];
  uint32_t        kind, c, i, kept, goneCount;
  bool            newest;

  if (!deviceMT || !(pool = deviceMT->resourcePool))
    return;

  os_unfair_lock_lock(&pool->lock);
  goneCount = mt__poolDrained(pool, gone);
  for (kind = 0u; kind < MT_POOL_KINDS; kind++) {
    for (c = 0u; c < MT_POOL_FORMATS; c++) {
      chain = &pool->chains[kind][c];
      kept  = 0u;
      for (i = 0u; i < chain->count; i++) {
        newest = keepNewest && i + 1u == chain->count
                 && (kind < MT_POOL_SMALL_KINDS || chain->heaps[i].size <= pool->largest);
        if (!newest && chain->heaps[i].usedSize == 0u) {
          gone[goneCount++] = chain->heaps[i];
          continue;
        }
        if (!keepNewest && kind >= MT_POOL_SMALL_KINDS && pool->drainingCount < MT_POOL_MAX_DRAINING) {
          pool->draining[pool->drainingCount++] = chain->heaps[i];
          continue;
        }
        chain->heaps[kept++] = chain->heaps[i];
      }
      chain->count = kept;
    }
  }
  os_unfair_lock_unlock(&pool->lock);

  mt__poolResidency(pool, NULL, 0u, gone, goneCount, true);
  for (i = 0u; i < goneCount; i++)
    [gone[i] release];
}

/* GPUTrimDevice: a heap's usedSize counts its resources still alive, those work given to a queue holds too.
 * GPU_TRIM_ALL: the queues' idle staging and idle command buffers' memory too, first (none of it is pooled here, but
 * the pool then sees what they let go of, as on the other backends) */
GPU_HIDE
void
mt_trimDevice(GPUDevice *__restrict device, GPUTrimFlags flags) {
  GPUDeviceMT *deviceMT;
  uint32_t     i;

  deviceMT = device ? device->_priv : NULL;

  if (deviceMT && (flags & GPU_TRIM_ALL)) {
    for (i = 0u; i < deviceMT->nCreatedQueues; i++) {
      if (!deviceMT->createdQueues[i])
        continue;
      mt_trimCommandBuffers(deviceMT, mt_commandQueue(deviceMT->createdQueues[i]));
      mt_trimTransfers(deviceMT->createdQueues[i]);
    }
  }

  mt_trimResourcePool(deviceMT, (flags & GPU_TRIM_ALL) == 0u);
}

/* on every large pooled resource (its heap is the resource's alone): told when the last reference to it goes, which
 * may be a command buffer's, a view's or Metal's own, on any thread. a draining heap is let go then; one in the pool's
 * lists stays, kept for the next that fits. Holds the pool (a destroyed device's included) till then */
@interface MTPoolLargeGone : NSObject {
@public
  MTResourcePool *owner;
}
@end

@implementation MTPoolLargeGone
- (void)dealloc {
  MTResourcePool *pool;
  id<MTLHeap>     gone[MT_POOL_MAX_DRAINING];
  uint32_t        goneCount, i;

  /* under the lock, so a trim draining the heap meanwhile either sees it empty or is seen here */
  pool = owner;
  os_unfair_lock_lock(&pool->lock);
  goneCount = pool->drainingCount ? mt__poolDrained(pool, gone) : 0u;
  os_unfair_lock_unlock(&pool->lock);

  mt__poolResidency(pool, NULL, 0u, gone, goneCount, true);
  for (i = 0u; i < goneCount; i++)
    [gone[i] release];

  mt__poolUnref(pool);
  [super dealloc];
}
@end

static char mt_poolLargeKey;

static void
mt__watchLarge(MTResourcePool *pool, id resource) {
  MTPoolLargeGone *watch;

  if (!resource || !(watch = [MTPoolLargeGone new]))
    return;

  atomic_fetch_add_explicit(&pool->refs, 1u, memory_order_relaxed);
  watch->owner = pool;
  objc_setAssociatedObject(resource, &mt_poolLargeKey, watch, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  [watch release];
}

static id
mt_placeIn(id<MTLHeap> heap, MTLTextureDescriptor *desc, NSUInteger length) {
  return desc ? (id)[heap newTextureWithDescriptor:desc]
              : (id)[heap newBufferWithLength:length options:heap.resourceOptions];
}

/* where a small kind's large ones go */
static uint32_t
mt__largeKind(uint32_t kind) {
  return kind == MT_POOL_SHARED_TEXTURES    ? MT_POOL_LARGE_SHARED_TEXTURES
         : kind == MT_POOL_PRIVATE_TEXTURES ? MT_POOL_LARGE_PRIVATE_TEXTURES
                                            : MT_POOL_LARGE_BUFFERS;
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
              bool                  medium,
              MTLStorageMode        storageMode,
              MTLSizeAndAlign       sizeAndAlign,
              MTLTextureDescriptor *desc,
              NSUInteger            length) {
  MTResourcePool *pool;
  MTPoolChain    *chain;
  id<MTLHeap>     heap, gone[MT_POOL_MAX_HEAPS];
  NSUInteger      need, spare, grain;
  id              resource;
  uint32_t        i, kept, goneCount;
  bool            room, full;

  pool  = deviceMT->resourcePool;
  chain = &pool->chains[kind][medium ? MT_POOL_MEDIUMS : 0u];
  need  = sizeAndAlign.size;
  if (need > MT_POOL_MAX_LARGE)
    return nil;

  resource  = nil;
  goneCount = 0u;
  os_unfair_lock_lock(&pool->lock);

  /* a heap's size is a field, its usedSize a call into the driver (~65 ns): asked last */
  for (i = chain->count; i > 0u && !resource; i--) {
    heap = chain->heaps[i - 1u];
    if (heap.size >= need && heap.size - need <= need / 2u && heap.usedSize == 0u)
      resource = mt_placeIn(heap, desc, length);
  }

  if (!resource) {
    spare = 0u;
    for (i = chain->count; i > 0u; i--) {
      heap = chain->heaps[i - 1u];
      if (heap.usedSize == 0u && (spare += heap.size) > pool->largest) {
        gone[goneCount++]    = heap;
        chain->heaps[i - 1u] = nil;
      }
    }

    kept = 0u;
    for (i = 0u; i < chain->count; i++) {
      if (chain->heaps[i])
        chain->heaps[kept++] = chain->heaps[i];
    }

    /* full: the oldest empty one makes room */
    for (i = 0u; kept == MT_POOL_MAX_HEAPS && i < kept; i++) {
      if (chain->heaps[i].usedSize == 0u) {
        gone[goneCount++] = chain->heaps[i];
        memmove(&chain->heaps[i], &chain->heaps[i + 1u], (kept - i - 1u) * sizeof(id<MTLHeap>));
        kept--;
      }
    }
    chain->count = kept;
  }

  full = medium && !resource && chain->count == MT_POOL_MAX_HEAPS;
  os_unfair_lock_unlock(&pool->lock);

  mt__poolResidency(pool, NULL, 0u, gone, goneCount, true);
  for (i = 0u; i < goneCount; i++)
    [gone[i] release];

  if (resource) {
    mt__watchLarge(pool, resource);
    return resource;
  }

  /* mediums' chain full: the medium goes in its own kind's chain */
  if (full)
    return nil;

  /* made outside the lock: the heap is this resource's alone till it's listed */
  grain = medium ? MT_POOL_MEDIUM_GRAIN : MT_POOL_LARGE_GRAIN;
  if (!(heap = mt_newPoolHeap(deviceMT, storageMode, (need + grain - 1u) & ~(grain - 1u))))
    return nil;

  if (!(resource = mt_placeIn(heap, desc, length))) {
    [heap release];
    return nil;
  }

  os_unfair_lock_lock(&pool->lock);
  if ((room = chain->count < MT_POOL_MAX_HEAPS))
    chain->heaps[chain->count++] = heap;
  os_unfair_lock_unlock(&pool->lock);

  /* no room: the resource keeps its heap, which goes with it, resident through the command buffers that use it. never
     in the set then: added and taken out again, it was a commit (mapping the heaps listed meanwhile) each */
  if (!room) {
    [heap release];
    return resource;
  }

  /* in the set before its resource is handed out (nothing else is placed in a heap in use, nor is it let go); mapped
     on a worker */
  mt__poolResidency(pool, &heap, 1u, NULL, 0u, false);
  mt__watchLarge(pool, resource);

  return resource;
}

/* the chain textures of format go in, under the lock: the one holding that format, else one holding nothing, tagged
 * with it; past MT_POOL_FORMATS formats, the last. buffers' kinds have one */

static MTPoolChain*
mt__poolChain(MTResourcePool *pool, uint32_t kind, MTLPixelFormat format) {
  MTPoolChain *chains, *empty;
  uint32_t     i;

  chains = pool->chains[kind];
  if (format == MTLPixelFormatInvalid)
    return &chains[0];

  empty = NULL;
  for (i = 0u; i < MT_POOL_FORMATS; i++) {
    if (chains[i].format == format)
      return &chains[i];
    if (!empty && !chains[i].count)
      empty = &chains[i];
  }

  if (!empty)
    return &chains[MT_POOL_FORMATS - 1u];

  empty->format = format;
  return empty;
}

/* an empty heap of another of kind's chains, at least min and at most max, the largest such: moved into chain, under
 * the lock. it stays resident; nil: none */

static id<MTLHeap>
mt__poolAdopt(MTResourcePool *pool, uint32_t kind, MTPoolChain *chain, NSUInteger min, NSUInteger max) {
  MTPoolChain *other, *from;
  id<MTLHeap>  heap, best;
  uint32_t     c, i, at;

  best = nil;
  from = NULL;
  at   = 0u;
  for (c = 0u; c < MT_POOL_FORMATS; c++) {
    if ((other = &pool->chains[kind][c]) == chain)
      continue;
    for (i = 0u; i < other->count; i++) {
      heap = other->heaps[i];
      if (heap.size >= min && heap.size <= max && (!best || heap.size > best.size) && heap.usedSize == 0u) {
        best = heap;
        from = other;
        at   = i;
      }
    }
  }

  if (best) {
    memmove(&from->heaps[at], &from->heaps[at + 1u], (from->count - at - 1u) * sizeof(id<MTLHeap>));
    from->count--;
    chain->heaps[chain->count++] = best;
  }

  return best;
}

/* newest heaps of the chain first: they are the largest. format: a texture's (its chain), invalid for buffers */

static id
mt_placeResource(GPUDeviceMT          *deviceMT,
                 uint32_t              kind,
                 MTLPixelFormat        format,
                 MTLStorageMode        storageMode,
                 MTLSizeAndAlign       sizeAndAlign,
                 MTLTextureDescriptor *desc,
                 NSUInteger            length) {
  MTResourcePool    *pool;
  MTPoolChain       *chain;
  id<MTLHeap>        heap;
  NSUInteger         size;
  id                 resource;
  uint32_t           i;

  pool = deviceMT->resourcePool;
  if (!pool || !sizeAndAlign.size)
    return nil;

  if (sizeAndAlign.size > MT_POOL_MAX_RESOURCE)
    return mt_placeLarge(deviceMT, mt__largeKind(kind), false, storageMode, sizeAndAlign, desc, length);

  resource = nil;
  os_unfair_lock_lock(&pool->lock);
  chain = mt__poolChain(pool, kind, format);

  /* placed straight in each heap, the newest first: one where it doesn't fit gives nil. asking each heap's largest
     free range first walked its free list (most of a small buffer's create once a heap held thousands). one smaller
     than the resource is passed over: a buffer asked of it fails Metal's validation */
  for (i = chain->count; i > 0u && !resource; i--) {
    heap = chain->heaps[i - 1u];
    if (heap.size >= sizeAndAlign.size)
      resource = mt_placeIn(heap, desc, length);
  }

  if (!resource && chain->count == MT_POOL_MAX_HEAPS) {
    os_unfair_lock_unlock(&pool->lock);
    mt_trimResourcePool(deviceMT, true);
    os_unfair_lock_lock(&pool->lock);
  }

  if (!resource && chain->count < MT_POOL_MAX_HEAPS) {
    size = pool->first;
    for (i = 0u; i < chain->count; i++) {
      if (chain->heaps[i].size >= size && size < pool->largest)
        size = chain->heaps[i].size * 2u;
    }
    if (size > pool->largest)
      size = pool->largest;

    /* a medium: an empty heap of about its size taken over, as a large one's is, else alone */
    heap = nil;
    if (sizeAndAlign.size >= MT_POOL_MEDIUM && sizeAndAlign.size > size / 2u
        && !(heap = mt__poolAdopt(pool, kind, chain, sizeAndAlign.size, sizeAndAlign.size + sizeAndAlign.size / 2u))) {
      os_unfair_lock_unlock(&pool->lock);
      if ((resource = mt_placeLarge(deviceMT, mt__largeKind(kind), true, storageMode, sizeAndAlign, desc, length)))
        return resource;
      os_unfair_lock_lock(&pool->lock);
    }

    while (size < sizeAndAlign.size)
      size *= 2u;

    /* the lock let go meanwhile: the chain may have filled */
    if (!heap && chain->count < MT_POOL_MAX_HEAPS && !(heap = mt__poolAdopt(pool, kind, chain, sizeAndAlign.size, size))
        && (heap = mt_newPoolHeap(deviceMT, storageMode, size))) {
      mt__poolResidency(pool, &heap, 1u, NULL, 0u, false); /* in the set before it's listed */
      chain->heaps[chain->count++] = heap;
    }
    if (heap)
      resource = mt_placeIn(heap, desc, length);
  }

  os_unfair_lock_unlock(&pool->lock);

  return resource;
}

/* a texture of up to MT_POOL_MAX_RESOURCE bytes by its format (a third more
 * for its mip levels): asking its size builds a whole texture in the driver
 * (a third of a pooled create), so these skip it and go straight into the
 * newest heap of their format. its allocation pads it, up to 1.35× past
 * 200 KB: one of over half the limit is let go if that took it past. nil:
 * not that small, no heap yet, or the newest is full (then sizes are asked,
 * every heap tried) */

static id<MTLTexture>
mt_tryNewest(GPUDeviceMT *deviceMT, uint32_t kind, MTLTextureDescriptor *desc, GPUFormat format) {
  MTResourcePool *pool;
  MTPoolChain    *chain;
  GPUFormatLayout layout;
  id<MTLTexture>  texture;
  uint64_t        bytes;

  if (!gpuFormatLayout(format, &layout))
    layout = (GPUFormatLayout){16u, 1u, 1u}; /* the widest uncompressed */

  bytes = (uint64_t)((desc.width + layout.blockWidth - 1u) / layout.blockWidth)
          * ((desc.height + layout.blockHeight - 1u) / layout.blockHeight) * layout.bytesPerBlock * desc.depth
          * desc.arrayLength * desc.sampleCount;
  if (desc.textureType == MTLTextureTypeCube || desc.textureType == MTLTextureTypeCubeArray)
    bytes *= 6u;
  if (desc.mipmapLevelCount > 1u)
    bytes += bytes / 3u + 1u;

  if (!bytes || bytes > MT_POOL_MAX_RESOURCE)
    return nil;

  pool    = deviceMT->resourcePool;
  texture = nil;

  os_unfair_lock_lock(&pool->lock);
  chain = mt__poolChain(pool, kind, desc.pixelFormat);
  if (chain->count)
    texture = [chain->heaps[chain->count - 1u] newTextureWithDescriptor:desc];
  os_unfair_lock_unlock(&pool->lock);

  if (texture && bytes > MT_POOL_MAX_RESOURCE / 2u && texture.allocatedSize > MT_POOL_MAX_RESOURCE) {
    [texture release];
    texture = nil;
  }

  return texture;
}

GPU_HIDE
id<MTLBuffer>
mt_poolBuffer(GPUDeviceMT *deviceMT, NSUInteger length, bool *outHeld) {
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

  buffer = mt_placeResource(deviceMT, kind, MTLPixelFormatInvalid, MTLStorageModeShared, sizeAndAlign, nil, length);

  if (buffer && kind == MT_POOL_PAGE_BUFFERS && ((uintptr_t)buffer.contents & (page - 1u))) {
    [buffer release];
    buffer = nil;
  }

  /* one alone in its heap (mt_placeLarge) may have found the pool's list full */
  if (buffer) {
    @autoreleasepool {
      *outHeld = sizeAndAlign.size < MT_POOL_MEDIUM ? deviceMT->resourcePool->resident != nil
                                                    : mt_poolHolds(deviceMT, buffer.heap);
    }
  }

  return buffer;
}

/* desc's storage mode: private or shared; managed (copy destinations on
 * macOS) is shared here, which is the same memory on unified-memory GPUs.
 * format: the texture's, for its size */

GPU_HIDE
id<MTLTexture>
mt_poolTexture(GPUDeviceMT *deviceMT, MTLTextureDescriptor *desc, GPUFormat format) {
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

  /* small by its format: straight into the newest heap, which says when it's full */
  if ((texture = mt_tryNewest(deviceMT, kind, desc, format)))
    return texture;

  sizeAndAlign = [deviceMT->device heapTextureSizeAndAlignWithDescriptor:desc];
  texture      = mt_placeResource(deviceMT, kind, desc.pixelFormat, storageMode, sizeAndAlign, desc, 0u);

  if (!texture)
    desc.storageMode = original;

  return texture;
}

/* the set holding every heap of the pool, for each Metal 4 queue to hold
 * (addResidencySet); nil without a pool */

GPU_HIDE
id
mt_poolResidencySet(GPUDeviceMT *deviceMT) {
  return deviceMT && deviceMT->resourcePool ? deviceMT->resourcePool->resident : nil;
}

/* the heaps stay mapped while nothing runs (imported.m) */

GPU_HIDE
void
mt_askPool(GPUDeviceMT *deviceMT) {
  MTResourcePool *pool;

  if (!(pool = deviceMT->resourcePool) || !pool->resident)
    return;

  if (@available(macOS 15.0, iOS 18.0, *)) {
    os_unfair_lock_lock(&pool->residentLock);
    [(id<MTLResidencySet>)pool->resident requestResidency];
    os_unfair_lock_unlock(&pool->residentLock);
  }
}

/* whether heap is one of the pool's, resident through that set: a command
 * buffer asks once a heap */

GPU_HIDE
bool
mt_poolHolds(GPUDeviceMT *deviceMT, id heap) {
  MTResourcePool *pool;
  MTPoolChain    *chain;
  uint32_t        kind, c, i;
  bool            holds;

  if (!deviceMT || !(pool = deviceMT->resourcePool) || !pool->resident || !heap)
    return false;

  holds = false;
  os_unfair_lock_lock(&pool->lock);
  for (kind = 0u; kind < MT_POOL_KINDS && !holds; kind++) {
    for (c = 0u; c < MT_POOL_FORMATS && !holds; c++) {
      chain = &pool->chains[kind][c];
      for (i = 0u; i < chain->count && !holds; i++)
        holds = chain->heaps[i] == heap;
    }
  }
  for (i = 0u; i < pool->drainingCount && !holds; i++)
    holds = pool->draining[i] == heap;
  os_unfair_lock_unlock(&pool->lock);

  return holds;
}

/* before work is committed: heaps made before it mapped, if a worker hasn't
 * yet (it may be mapping them now: then this waits for it). every heap, not
 * only those the work names: a buffer read through its address alone
 * (GPUGetBufferDeviceAddressEXT) is resident only through the set. one load
 * when nothing waits */

GPU_HIDE
void
mt_poolResident(GPUDeviceMT *deviceMT) {
  MTResourcePool *pool;

  if (deviceMT && (pool = deviceMT->resourcePool))
    mt__poolCommit(pool, atomic_load_explicit(&pool->residentAsked, memory_order_acquire));
}
