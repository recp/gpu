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

#include "../../src/backend/mt/common.h"
#import <objc/runtime.h>
#include <stdlib.h>
#include <unistd.h>

enum {
  RESIDENCY_COMMANDS = 4,
  RESIDENCY_WIDTH    = 64,
  RESIDENCY_HEIGHT   = 4,
  RESIDENCY_LAYERS   = 4,
  RESIDENCY_ROW      = RESIDENCY_WIDTH * 4,
  RESIDENCY_BYTES    = RESIDENCY_ROW * RESIDENCY_HEIGHT * RESIDENCY_LAYERS,
  LARGE_PROBE        = 64u << 10
};

typedef struct ReleaseState {
  dispatch_semaphore_t signal;
  atomic_uint          count;
} ReleaseState;

typedef struct Resources {
  GPUTexture       *texture;
  GPUBuffer        *source;
  GPUBuffer        *readback;
  GPUCommandBuffer *command;
  MTCommandBuffer  *native;
} Resources;

@interface ReleaseObserver : NSObject {
@public
  ReleaseState *state;
}
@end

static ReleaseState kCompleted;
static ReleaseState kDiscarded;
static ReleaseState kTrimmed;
static ReleaseState kHeld;
static ReleaseState kBusy;
static ReleaseState kKept;
static ReleaseState kApart;
static ReleaseState kImported;
static ReleaseState kHuge;
static char         kReleaseKey;

@implementation ReleaseObserver
- (void)dealloc {
  atomic_fetch_add_explicit(&state->count, 1u, memory_order_release);
  dispatch_semaphore_signal(state->signal);
  [super dealloc];
}
@end

static void
observe_release(id allocation, ReleaseState *state) {
  ReleaseObserver *observer;

  observer = [ReleaseObserver new];
  observer->state = state;
  objc_setAssociatedObject(allocation, &kReleaseKey, observer, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  [observer release];
}

static bool
wait_releases_for(ReleaseState *state, uint32_t expected, int64_t ns) {
  dispatch_time_t deadline;

  deadline = dispatch_time(DISPATCH_TIME_NOW, ns);
  while (atomic_load_explicit(&state->count, memory_order_acquire) < expected) {
    if (dispatch_semaphore_wait(state->signal, deadline) != 0)
      return false;
  }
  return atomic_load_explicit(&state->count, memory_order_acquire) == expected;
}

static bool
wait_releases(ReleaseState *state, uint32_t expected) {
  return wait_releases_for(state, expected, INT64_C(1000000000));
}

static uint8_t
payload(uint32_t index, uint32_t epoch) {
  return (uint8_t)(index * 29u + (index >> 7u) * 13u + epoch * 37u);
}

static id<MTLTexture>
owned_texture(GPUTexture *texture) {
  GPUTextureMT *native;

  native = texture->_priv;
  return native->texture;
}

static bool
create_resources(GPUDevice *device, Resources *resources, ReleaseState *state, uint32_t epoch) {
  GPUTextureCreateInfo texture = {0};
  GPUBufferCreateInfo  buffer  = {0};
  uint8_t             *source;
  void                *readback;
  uint32_t             i;

  texture.dimension     = GPU_TEXTURE_DIMENSION_2D;
  texture.format        = GPU_FORMAT_RGBA8_UNORM;
  texture.width         = RESIDENCY_WIDTH;
  texture.height        = RESIDENCY_HEIGHT;
  texture.depthOrLayers = RESIDENCY_LAYERS;
  texture.mipLevelCount = 1u;
  texture.sampleCount   = 1u;
  texture.usage         = GPU_TEXTURE_USAGE_COPY_SRC | GPU_TEXTURE_USAGE_COPY_DST;
  buffer.sizeBytes      = RESIDENCY_BYTES;
  buffer.usage          = GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
  if (GPUCreateTexture(device, &texture, &resources->texture) != GPU_OK
      || GPUCreateBuffer(device, &buffer, &resources->source) != GPU_OK
      || GPUCreateBuffer(device, &buffer, &resources->readback) != GPU_OK)
    return false;

  observe_release(owned_texture(resources->texture), state);
  observe_release((id<MTLBuffer>)resources->source->_priv, state);
  observe_release((id<MTLBuffer>)resources->readback->_priv, state);
  source   = GPUGetBufferHostAddress(resources->source);
  readback = GPUGetBufferHostAddress(resources->readback);
  if (!source || !readback)
    return false;

  for (i = 0u; i < RESIDENCY_BYTES; i++) {
    source[i] = payload(i, epoch);
  }
  memset(readback, 0xa5, RESIDENCY_BYTES);
  return true;
}

static bool
encode_roundtrip(GPUQueue *queue, Resources *resources) {
  GPUBufferTextureCopyRegion copy    = {0};
  GPUTextureBarrier          texture = {0};
  GPUBarrierBatch            barrier = {0};
  GPUTransferPassEncoder    *pass;

  if (GPUAcquireCommandBuffer(queue, "residency roundtrip", &resources->command) != GPU_OK)
    return false;

  resources->native = mt_commandBuffer(resources->command);
  if (!(pass = GPUBeginTransferPass(resources->command, "array write")))
    return false;

  copy.bytesPerRow        = RESIDENCY_ROW;
  copy.rowsPerImage       = RESIDENCY_HEIGHT;
  copy.texture.width      = RESIDENCY_WIDTH;
  copy.texture.height     = RESIDENCY_HEIGHT;
  copy.texture.depth      = 1u;
  copy.texture.layerCount = RESIDENCY_LAYERS;
  GPUCopyBufferToTexture(pass, resources->source, resources->texture, &copy);
  GPUEndTransferPass(pass);

  texture.texture    = resources->texture;
  texture.srcAccess  = GPU_ACCESS_TRANSFER_WRITE;
  texture.dstAccess  = GPU_ACCESS_TRANSFER_READ;
  texture.mipCount   = 1u;
  texture.layerCount = RESIDENCY_LAYERS;
  barrier.pTextureBarriers     = &texture;
  barrier.textureBarrierCount = 1u;
  barrier.srcStages            = GPU_STAGE_TRANSFER;
  barrier.dstStages            = GPU_STAGE_TRANSFER;
  GPUEncodeBarriers(resources->command, &barrier);
  if (!(pass = GPUBeginTransferPass(resources->command, "array readback")))
    return false;

  GPUCopyTextureToBuffer(pass, resources->texture, resources->readback, &copy);
  GPUEndTransferPass(pass);
  return true;
}

static void
finish_pending(GPUQueue *queue) {
  MTCommandQueue *native;

  native = mt_commandQueue(queue);
  if (dispatch_group_wait(native->inFlightGroup,
                          dispatch_time(DISPATCH_TIME_NOW, INT64_C(5000000000))) != 0) {
    fprintf(stderr, "residency: GPU completion timed out\n");
    abort();
  }
}

static void
destroy_resources(Resources *resources) {
  if (resources->command)
    GPUDiscardCommandBuffer(resources->command);

  GPUDestroyTexture(resources->texture);
  GPUDestroyBuffer(resources->source);
  GPUDestroyBuffer(resources->readback);
  memset(resources, 0, sizeof(*resources));
}

static bool
check_empty(GPUDevice *device) {
  GPUQueueSubmitInfo submit = {0};
  GPUCommandBuffer  *command = NULL;
  MTCommandBuffer   *native;
  GPUQueue          *queue;
  GPUFence          *fence = NULL;
  uint32_t           i;
  bool               correct = false;

  queue = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);
  if (GPUCreateFence(device, NULL, &fence) != GPU_OK)
    goto cleanup;

  for (i = 0u; i < 2u; i++) {
    if (GPUAcquireCommandBuffer(queue, "empty residency", &command) != GPU_OK)
      goto cleanup;

    native = mt_commandBuffer(command);
    if (native->residencyAllocationCount != 0u)
      goto cleanup;

    if (i == 0u) {
      if (GPUDiscardCommandBuffer(command) != GPU_OK)
        goto cleanup;
    } else {
      submit.ppCommandBuffers   = &command;
      submit.commandBufferCount = 1u;
      submit.fence               = fence;
      if (GPUQueueSubmit(queue, &submit) != GPU_OK)
        goto cleanup;

      command = NULL;
      if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK)
        goto cleanup;
      finish_pending(queue);
    }
    command = NULL;
    if (native->residencyAllocationCount != 0u)
      goto cleanup;
  }
  correct = true;

cleanup:
  if (command)
    GPUDiscardCommandBuffer(command);
  finish_pending(queue);
  GPUDestroyFence(fence);
  printf("residency: resource-free discard/submit=%s\n", correct ? "pass" : "fail");
  return correct;
}

static bool
check_completed(GPUDevice *device) {
  Resources                resources[RESIDENCY_COMMANDS] = {{0}};
  GPUCommandBuffer        *commands[RESIDENCY_COMMANDS];
  GPUQueueSubmitExInfo     submit = {0};
  GPUQueueSemaphoreWait    wait   = {0};
  GPUQueue                *queue;
  MTCommandQueue          *nativeQueue;
  MTCommandBuffer         *pooled;
  GPUFence                *fence = NULL;
  GPUSemaphore            *gate  = NULL;
  const uint8_t           *bytes;
  uint32_t                 i, j, pooledMask = 0u;
  bool                     correct = false, released;

  queue       = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);
  nativeQueue = mt_commandQueue(queue);
  @autoreleasepool {
    if (GPUCreateFence(device, NULL, &fence) != GPU_OK
        || GPUCreateSemaphore(device, NULL, &gate) != GPU_OK)
      goto cleanup;

    /* acquiring every command first prevents the pool from reusing one state. */
    for (i = 0u; i < RESIDENCY_COMMANDS; i++) {
      if (!create_resources(device, &resources[i], &kCompleted, i)
          || !encode_roundtrip(queue, &resources[i]))
        goto cleanup;
      commands[i] = resources[i].command;
    }

    wait.semaphore  = gate;
    wait.value      = 1u;
    wait.waitStages = GPU_STAGE_TRANSFER;
    submit.ppCommandBuffers   = commands;
    submit.commandBufferCount = RESIDENCY_COMMANDS;
    submit.pWaits              = &wait;
    submit.waitCount           = 1u;
    submit.fence               = fence;
    if (GPUQueueSubmitEx(queue, &submit) != GPU_OK)
      goto cleanup;

    for (i = 0u; i < RESIDENCY_COMMANDS; i++) {
      resources[i].command = NULL;
    }

    if (GPUWaitFence(fence, 0u) != GPU_ERROR_TIMEOUT
        || atomic_load_explicit(&kCompleted.count, memory_order_acquire) != 0u)
      goto cleanup;

#if MT_HAS_METAL4
    if (@available(macOS 26.0, iOS 26.0, *)) {
      if (nativeQueue->mode == MTCommandMode4) {
        /* resident itself, or through the heap it was placed in: a pool's heap through the set every queue
           holds, never the command buffer's own */
        for (i = 0u; i < RESIDENCY_COMMANDS; i++) {
          id<MTLTexture>      texture = owned_texture(resources[i].texture);
          id<MTLResidencySet> own     = resources[i].native->residency;
          id<MTLResidencySet> pool    = nativeQueue->poolResidency;

          if (texture.heap && pool && [pool containsAllocation:texture.heap]) {
            if ([own containsAllocation:texture.heap])
              goto cleanup;
            continue;
          }
          if (![own containsAllocation:texture] && !(texture.heap && [own containsAllocation:texture.heap]))
            goto cleanup;
        }
      }
    }
#endif

    [(id<MTLSharedEvent>)gate->_priv setSignaledValue:1u];
    if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK)
      goto cleanup;
    finish_pending(queue);

    correct = true;
    for (i = 0u; i < RESIDENCY_COMMANDS; i++) {
      bytes = GPUGetBufferHostAddress(resources[i].readback);
      for (j = 0u; j < RESIDENCY_BYTES; j++) {
        if (bytes[j] != payload(j, i)) {
          fprintf(stderr, "residency readback %u:%u got=%u expected=%u\n",
                  i, j, bytes[j], payload(j, i));
          correct = false;
          goto cleanup;
        }
      }
    }

    os_unfair_lock_lock(&nativeQueue->poolLock);
    for (pooled = nativeQueue->freeCommands; pooled; pooled = pooled->poolNext) {
      for (i = 0u; i < RESIDENCY_COMMANDS; i++) {
        if (pooled == resources[i].native)
          pooledMask |= 1u << i;
      }
    }
    os_unfair_lock_unlock(&nativeQueue->poolLock);
    correct = pooledMask == (1u << RESIDENCY_COMMANDS) - 1u;

cleanup:
    if (gate)
      [(id<MTLSharedEvent>)gate->_priv setSignaledValue:1u];
    finish_pending(queue);
    for (i = 0u; i < RESIDENCY_COMMANDS; i++) {
      destroy_resources(&resources[i]);
    }
    GPUDestroySemaphore(gate);
    GPUDestroyFence(fence);
  }

  /* no command is acquired after completion, including for the CPU readback. */
  released = wait_releases(&kCompleted, RESIDENCY_COMMANDS * 3u);
  printf("residency: completed idle pool=%u exact bytes=%u native releases=%u/%u result=%s\n",
         RESIDENCY_COMMANDS, RESIDENCY_COMMANDS * RESIDENCY_BYTES,
         atomic_load_explicit(&kCompleted.count, memory_order_acquire), RESIDENCY_COMMANDS * 3u,
         correct && released ? "pass" : "fail");
  return correct && released;
}

static bool
check_discarded(GPUDevice *device) {
  Resources resources[RESIDENCY_COMMANDS] = {{0}};
  GPUQueue *queue;
  uint32_t  i;
  bool      correct = false, released;

  queue = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);
  @autoreleasepool {
    for (i = 0u; i < RESIDENCY_COMMANDS; i++) {
      if (!create_resources(device, &resources[i], &kDiscarded, i + 17u)
          || !encode_roundtrip(queue, &resources[i]))
        goto cleanup;
    }

    correct = true;
    for (i = 0u; i < RESIDENCY_COMMANDS; i++) {
      if (GPUDiscardCommandBuffer(resources[i].command) != GPU_OK)
        correct = false;
      resources[i].command = NULL;
    }

cleanup:
    for (i = 0u; i < RESIDENCY_COMMANDS; i++) {
      destroy_resources(&resources[i]);
    }
  }

  released = wait_releases(&kDiscarded, RESIDENCY_COMMANDS * 3u);
  printf("residency: discarded unused pool=%u native releases=%u/%u result=%s\n",
         RESIDENCY_COMMANDS, atomic_load_explicit(&kDiscarded.count, memory_order_acquire),
         RESIDENCY_COMMANDS * 3u, correct && released ? "pass" : "fail");
  return correct && released;
}

/* a command buffer copying 'src', whose bytes are payload(i)'s; 'apart': src is in its own set, not in the queues'.
 * 'last': the source goes once that is recorded */
static bool
copy_imported(GPUQueue *queue, GPUFence *fence, GPUBuffer **src, GPUBuffer *readback, uint8_t *bytes, uint32_t size,
              uint32_t i, bool apart, bool last) {
  GPUQueueSubmitInfo      submit = {0};
  GPUBufferCopyRegion     copy   = {.sizeBytes = size};
  GPUCommandBuffer       *command;
  GPUTransferPassEncoder *pass;
  const uint8_t          *copied = GPUGetBufferHostAddress(readback);
  uint32_t                j;

  for (j = 0u; j < size; j++)
    bytes[j] = payload(j, i);

  if (!copied || GPUAcquireCommandBuffer(queue, "imported", &command) != GPU_OK
      || !(pass = GPUBeginTransferPass(command, "read")))
    return false;
  GPUCopyBufferToBuffer(pass, *src, readback, &copy);
  GPUEndTransferPass(pass);

#if MT_HAS_METAL4
  MTCommandBuffer *native = mt_commandBuffer(command);

  if (native->mode == MTCommandMode4 && mt_commandQueue(queue)->poolResidency
      && (native->residencyEntries != 0u) != apart) {
    fprintf(stderr, "imported use %u: %u entries\n", i, native->residencyEntries);
    return false;
  }
#endif

  if (last) {
    GPUDestroyBuffer(*src);
    *src = NULL;
    if (atomic_load_explicit(&kImported.count, memory_order_acquire))
      return false;
  }

  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;
  submit.fence              = fence;
  GPUResetFence(fence);
  if (GPUQueueSubmit(queue, &submit) != GPU_OK || GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK)
    return false;

  for (j = 0u; j < size; j++) {
    if (copied[j] != payload(j, i))
      return false;
  }
  return true;
}

/* memory imported and used again and again is in no command buffer's own set, leaves the queues' while another import
 * is used, comes back with use, stays till the last one using it is done, and is let go then */
/* requests for a set to stay resident, by any thread */
static atomic_uint kAsked;
static void      (*kAsk)(id, SEL);

static void
count_ask(id set, SEL name) {
  atomic_fetch_add_explicit(&kAsked, 1u, memory_order_relaxed);
  kAsk(set, name);
}

static bool
watch_asks(GPUDevice *device) {
  MTLResidencySetDescriptor *desc;
  id<MTLResidencySet>        set;
  Method                     ask;

  desc = [MTLResidencySetDescriptor new];
  set  = [((GPUDeviceMT *)device->_priv)->device newResidencySetWithDescriptor:desc error:NULL];
  [desc release];
  if (!set || !(ask = class_getInstanceMethod(object_getClass(set), @selector(requestResidency)))) {
    [set release];
    return false;
  }
  if (!kAsk)
    kAsk = (void (*)(id, SEL))method_setImplementation(ask, (IMP)count_ask);
  [set release];
  return true;
}

static bool
check_imported(GPUAdapter *adapter) {
  enum { USES = 8, OTHERS = 200, BYTES = 4096 };
  const GPUFeature       features[]  = {GPU_FEATURE_BUFFER_HOST_MEMORY_EXT};
  GPUDeviceCreateInfo    wanted      = {0};
  GPUBufferHostMemoryEXT host        = {0};
  GPUBufferCreateInfo    info        = {0};
  GPUDevice             *device      = NULL;
  GPUBuffer             *imported[2] = {0}, *readback = NULL;
  GPUFence              *fence       = NULL;
  GPUQueue              *queue;
  uint8_t               *bytes       = NULL;
  size_t                 page        = (size_t)getpagesize();
  uint32_t               i;
  bool                   correct     = false, asked = true, released, quiet;

  if (!GPUIsFeatureSupported(adapter, GPU_FEATURE_BUFFER_HOST_MEMORY_EXT))
    return true;

  @autoreleasepool {
    wanted.required.pFeatures    = features;
    wanted.required.featureCount = 1u;
    if (GPUCreateDevice(adapter, &wanted, &device) != GPU_OK || GPUCreateFence(device, NULL, &fence) != GPU_OK
        || posix_memalign((void **)&bytes, page, 2u * page))
      goto cleanup;

    host.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_HOST_MEMORY_EXT;
    host.chain.structSize = sizeof(host);
    host.allocationSize   = page;
    info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.chain.structSize = sizeof(info);
    info.chain.pNext      = &host;
    info.sizeBytes        = BYTES;
    info.usage            = GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
    for (i = 0u; i < 2u; i++) {
      host.pData = bytes + i * page;
      if (GPUCreateBuffer(device, &info, &imported[i]) != GPU_OK)
        goto cleanup;
    }
    info.chain.pNext = NULL;
    if (GPUCreateBuffer(device, &info, &readback) != GPU_OK)
      goto cleanup;

    observe_release((id<MTLBuffer>)imported[0]->_priv, &kImported);
    queue = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);

    for (i = 0u; i < USES; i++) {
      if (!copy_imported(queue, fence, &imported[0], readback, bytes, BYTES, i, i < 4u, false))
        goto cleanup;
    }
    for (i = 0u; i < OTHERS; i++) {
      if (!copy_imported(queue, fence, &imported[1], readback, bytes + page, BYTES, i, i < 4u, false))
        goto cleanup;
      finish_pending(queue);
    }
    for (i = 0u; i < USES; i++) {
      if (!copy_imported(queue, fence, &imported[0], readback, bytes, BYTES, i, i < 4u, i + 1u == USES))
        goto cleanup;
    }
    finish_pending(queue);

    /* used a moment ago, it's asked for while nothing runs */
    if (((GPUDeviceMT *)device->_priv)->commandMode == MTCommandMode4) {
      if (!watch_asks(device))
        goto cleanup;
      atomic_store(&kAsked, 0u);
      usleep(2600000u);
      asked = atomic_load(&kAsked) >= 2u;
    }
    correct = asked;

cleanup:
    GPUDestroyBuffer(imported[0]);
    GPUDestroyBuffer(imported[1]);
    GPUDestroyBuffer(readback);
  }

  released = wait_releases(&kImported, 1u);
  GPUDestroyFence(fence);
  GPUDestroyDevice(device);
  free(bytes);

  /* and by nobody once the device went */
  atomic_store(&kAsked, 0u);
  usleep(1000000u);
  quiet = !atomic_load(&kAsked);
  printf("residency: imported memory=%s asked=%s released=%s quiet=%s\n", correct ? "pass" : "fail",
         asked ? "pass" : "fail", released ? "pass" : "fail", quiet ? "pass" : "fail");
  return correct && released && quiet;
}

static GPUTexture*
float_texture(GPUDevice *device, uint32_t width, uint32_t height) {
  GPUTextureCreateInfo info    = {0};
  GPUTexture          *texture = NULL;

  info.dimension     = GPU_TEXTURE_DIMENSION_2D;
  info.format        = GPU_FORMAT_RGBA32_FLOAT;
  info.width         = width;
  info.height        = height;
  info.depthOrLayers = info.mipLevelCount = info.sampleCount = 1u;
  info.usage         = GPU_TEXTURE_USAGE_STORAGE | GPU_TEXTURE_USAGE_SAMPLED;
  return GPUCreateTexture(device, &info, &texture) == GPU_OK ? texture : NULL;
}

static GPUBuffer*
shared_buffer(GPUDevice *device, uint64_t bytes) {
  GPUBufferCreateInfo info   = {0};
  GPUBuffer          *buffer = NULL;

  info.sizeBytes = bytes;
  info.usage     = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST;
  return GPUCreateBuffer(device, &info, &buffer) == GPU_OK ? buffer : NULL;
}

/* pooled devices: a resource over the small ones' limit alone in a heap of about its size, the heap taken again by
 * the next of that size once it's gone, never by one much smaller nor by a small one, and let go by a trim; one past
 * the largest heap's size (64 MB) by a default trim too, newest or not */
/* whether heap is in set within 2 s: a new heap is added at the set's next commit, a worker's. read 50 ms apart: a
 * set read while the worker changes it fails Metal's validation, and the worker takes ~1 ms */
static bool
joins_set(id set, id<MTLHeap> heap) {
  uint32_t i;
  bool     joined;

  for (i = 0u, joined = false; i < 40u && !joined; i++) {
    usleep(50000u);
    joined = [(id<MTLResidencySet>)set containsAllocation:heap];
  }
  return joined;
}

static bool
check_large(GPUDevice *device) {
  GPUTexture    *large = NULL, *again = NULL, *smaller = NULL, *small = NULL, *big = NULL;
  GPUBuffer     *buffer = NULL, *bufferAgain = NULL;
  id<MTLHeap>    heap, bufferHeap, bigHeap;
  bool           correct = false, released;

  if (!((GPUDeviceMT *)device->_priv)->resourcePool) {
    printf("residency: large pooled skipped (no pool)\n");
    return true;
  }

  @autoreleasepool {
    /* 16 MB, then the same again; in the queues' set once the worker committed it */
    if (!(large = float_texture(device, 1024u, 1024u)) || !(heap = owned_texture(large).heap)
        || heap.size < (16u << 20) || heap.size > (17u << 20)
        || !joins_set(mt_commandQueue(GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u))->poolResidency, heap))
      goto cleanup;
    observe_release(heap, &kTrimmed);
    GPUDestroyTexture(large);
    large = NULL;
    if (!(again = float_texture(device, 1024u, 1024u)) || owned_texture(again).heap != heap)
      goto cleanup;
    GPUDestroyTexture(again);
    again = NULL;

    /* 5 MB: not in the 16 MB heap; a small one never in a large heap */
    if (!(smaller = float_texture(device, 1024u, 320u)) || owned_texture(smaller).heap == heap
        || !(small = float_texture(device, 64u, 64u)) || owned_texture(small).heap == heap
        || owned_texture(small).heap == owned_texture(smaller).heap)
      goto cleanup;

    /* a large buffer: its heap taken again too */
    if (!(buffer = shared_buffer(device, 8u << 20)) || !(bufferHeap = ((id<MTLBuffer>)buffer->_priv).heap))
      goto cleanup;
    GPUDestroyBuffer(buffer);
    buffer = NULL;
    if (!(bufferAgain = shared_buffer(device, 8u << 20)) || ((id<MTLBuffer>)bufferAgain->_priv).heap != bufferHeap)
      goto cleanup;

    correct = true;

cleanup:
    GPUDestroyTexture(large);
    GPUDestroyTexture(again);
    GPUDestroyTexture(smaller);
    GPUDestroyTexture(small);
    GPUDestroyBuffer(buffer);
    GPUDestroyBuffer(bufferAgain);

    /* 72 MB: its heap the kind's newest, empty, yet let go by a default trim, as is the 16 MB one */
    if (correct) {
      correct = false;
      if ((big = float_texture(device, 2048u, 2304u)) && (bigHeap = owned_texture(big).heap)
          && bigHeap.size > (64u << 20)) {
        observe_release(bigHeap, &kTrimmed);
        GPUDestroyTexture(big);
        big = NULL;
        GPUTrimDevice(device, GPU_TRIM_DEFAULT);
        correct = wait_releases(&kTrimmed, 2u);
      }
      GPUDestroyTexture(big);
    }
    GPUTrimDevice(device, GPU_TRIM_ALL);
  }

  released = wait_releases(&kTrimmed, 2u);
  printf("residency: large pooled result=%s (heap let go by a trim: %s)\n", correct && released ? "pass" : "fail",
         released ? "yes" : "no");
  return correct && released;
}

static GPUBuffer*
probe_buffer(GPUDevice *device, uint64_t bytes) {
  GPUBufferCreateInfo info   = {0};
  GPUBuffer          *buffer = NULL;

  info.sizeBytes = bytes;
  info.usage     = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
  return GPUCreateBuffer(device, &info, &buffer) == GPU_OK ? buffer : NULL;
}

static id<MTLHeap>
buffer_heap(GPUBuffer *buffer) {
  id<MTLHeap> heap;

  @autoreleasepool {
    heap = ((id<MTLBuffer>)buffer->_priv).heap;
  }
  return heap;
}

static id<MTLHeap>
texture_heap(GPUTexture *texture) {
  id<MTLHeap> heap;

  @autoreleasepool {
    heap = owned_texture(texture).heap;
  }
  return heap;
}

static GPUTexture*
format_texture(GPUDevice *device, GPUFormat format, uint32_t width, uint32_t height) {
  GPUTextureCreateInfo info    = {0};
  GPUTexture          *texture = NULL;

  info.dimension     = GPU_TEXTURE_DIMENSION_2D;
  info.format        = format;
  info.width         = width;
  info.height        = height;
  info.depthOrLayers = info.mipLevelCount = info.sampleCount = 1u;
  info.usage         = GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_COPY_DST;
  return GPUCreateTexture(device, &info, &texture) == GPU_OK ? texture : NULL;
}

enum {
  APART_BURST = 48, /* 256 KB each: heaps grown to 8 MB */
  APART_KEPT  = 16  /* 16 KB each, one made after every third of the burst */
};

/* pooled devices: textures of one format made among many of another (images kept, made during a burst of a pass's
 * targets) sit in heaps of their own format; once the burst's are gone a full trim lets all of its heaps go, the kept
 * ones holding only their format's first, small heaps. an empty heap of another format is taken over rather than one
 * made, by a medium one only of about its size; a small buffer's chain grows to fit the largest small one */
static bool
check_formats_apart(GPUDevice *device) {
  GPUTexture *burst[APART_BURST] = {0}, *kept[APART_KEPT] = {0}, *other = NULL, *medium = NULL;
  GPUBuffer  *little = NULL, *most = NULL;
  id<MTLHeap> heaps[APART_BURST], keptHeaps[APART_KEPT], heap;
  NSUInteger  keptBytes = 0u;
  uint32_t    i, j, k, heapCount = 0u, keptCount = 0u;
  bool        apart = false, small = false, adopted = false, fits = false, released;

  if (!((GPUDeviceMT *)device->_priv)->resourcePool) {
    printf("residency: formats apart skipped (no pool)\n");
    return true;
  }

  @autoreleasepool {
    GPUTrimDevice(device, GPU_TRIM_ALL);
    for (i = 0u, k = 0u; i < APART_BURST; i++) {
      if (!(burst[i] = format_texture(device, GPU_FORMAT_R8_UNORM, 512u, 512u)))
        goto cleanup;
      if (i % 3u == 0u && k < APART_KEPT && !(kept[k++] = format_texture(device, GPU_FORMAT_RGBA8_UNORM, 64u, 64u)))
        goto cleanup;
    }

    for (i = 0u; i < APART_BURST; i++) {
      if (!(heap = texture_heap(burst[i])))
        goto cleanup;
      for (j = 0u; j < heapCount && heaps[j] != heap; j++) {}
      if (j == heapCount)
        heaps[heapCount++] = heap;
    }
    apart = true;
    for (i = 0u; i < APART_KEPT; i++) {
      if (!(heap = texture_heap(kept[i])))
        goto cleanup;
      for (j = 0u; j < heapCount && apart; j++)
        apart = heaps[j] != heap;
      for (j = 0u; j < keptCount && keptHeaps[j] != heap; j++) {}
      if (j == keptCount) {
        keptHeaps[keptCount++] = heap;
        keptBytes             += heap.size;
      }
    }
    small = keptBytes <= (1u << 20);

    for (i = 0u; i < heapCount; i++)
      observe_release(heaps[i], &kApart);
    for (i = 0u; i < APART_BURST; i++) {
      GPUDestroyTexture(burst[i]);
      burst[i] = NULL;
    }

    /* a third format's first: into one of the burst's empty heaps */
    if (!(other = format_texture(device, GPU_FORMAT_RGBA16_FLOAT, 200u, 200u)) || !(heap = texture_heap(other)))
      goto cleanup;
    for (j = 0u; j < heapCount && !adopted; j++)
      adopted = heaps[j] == heap && heap.size == (512u << 10);

    /* then a medium one of it, ~700 KB, past the room left: into the 1 MB one */
    if (!(medium = format_texture(device, GPU_FORMAT_RGBA16_FLOAT, 300u, 300u)) || !(heap = texture_heap(medium)))
      goto cleanup;
    for (j = 0u, i = 0u; j < heapCount && !i; j++)
      i = heaps[j] == heap && heap.size == (1u << 20);
    adopted = adopted && i;

    /* the largest small buffer beside a small heap: a heap of its size */
    if (!(little = shared_buffer(device, 4096u)) || !(most = shared_buffer(device, 4u << 20))
        || !(heap = buffer_heap(most)))
      goto cleanup;
    fits = heap.size >= (4u << 20) && heap != buffer_heap(little);

cleanup:
    for (i = 0u; i < APART_BURST; i++)
      GPUDestroyTexture(burst[i]);
    GPUDestroyTexture(other);
    GPUDestroyTexture(medium);
    GPUDestroyBuffer(little);
    GPUDestroyBuffer(most);
    GPUTrimDevice(device, GPU_TRIM_ALL);
  }

  released = heapCount && wait_releases(&kApart, heapCount);
  for (i = 0u; i < APART_KEPT; i++)
    GPUDestroyTexture(kept[i]);
  GPUTrimDevice(device, GPU_TRIM_ALL);

  printf("residency: formats apart=%s kept in %u heaps of %lu KB (burst %u heaps) let go=%s adopted=%s"
         " largest small buffer fits=%s result=%s\n",
         apart ? "yes" : "no", keptCount, (unsigned long)(keptBytes >> 10), heapCount, released ? "yes" : "no",
         adopted ? "yes" : "no", fits ? "yes" : "no", apart && small && released && adopted && fits ? "pass" : "fail");
  return apart && small && released && adopted && fits;
}

enum {
  MEDIUM_SIDE  = 280u, /* RGBA32F: ~1.2 MB, which a chain's new heap rounded up to 2 MB */
  MEDIUM_ALIVE = 24u   /* more than a kind's mediums alone (16): the rest in the chain */
};

/* pooled devices: a medium texture a chain would grow for is alone in a heap of about its size, not in the chain's
 * new heap twice it; that heap is taken again by the next of its size once it's gone, never by a small one. many
 * alive at once: past the ones alone they go in the chain, every heap the pool's (in the queues' set), and a large
 * one still has a heap the pool holds */
static bool
check_mediums(GPUDevice *device) {
  GPUTexture *medium = NULL, *again = NULL, *small = NULL, *large = NULL, *alive[MEDIUM_ALIVE] = {0};
  id<MTLHeap> heap, heaps[MEDIUM_ALIVE + 1u];
  id          set;
  NSUInteger  used = 0u, size = 0u;
  uint32_t    i, j, heapCount = 0u, tries;
  bool        alone = false, reused = false, apart = false, held = false, largeHeld = false, correct;

  if (!((GPUDeviceMT *)device->_priv)->resourcePool) {
    printf("residency: mediums skipped (no pool)\n");
    return true;
  }

  @autoreleasepool {
    GPUTrimDevice(device, GPU_TRIM_ALL);
    if (!(medium = float_texture(device, MEDIUM_SIDE, MEDIUM_SIDE)) || !(heap = texture_heap(medium)))
      goto cleanup;
    used  = owned_texture(medium).allocatedSize;
    size  = heap.size;
    alone = size >= used && size - used < (64u << 10);

    if (!(small = float_texture(device, 64u, 64u)))
      goto cleanup;
    apart = texture_heap(small) != heap;

    GPUDestroyTexture(medium);
    medium = NULL;
    if (!(again = float_texture(device, MEDIUM_SIDE, MEDIUM_SIDE - 8u)))
      goto cleanup;
    reused = texture_heap(again) == heap;

    GPUDestroyTexture(again);
    GPUDestroyTexture(small);
    again = small = NULL;
    GPUTrimDevice(device, GPU_TRIM_ALL);

    for (i = 0u; i < MEDIUM_ALIVE; i++) {
      if (!(alive[i] = float_texture(device, MEDIUM_SIDE, MEDIUM_SIDE)) || !(heap = texture_heap(alive[i])))
        goto cleanup;
      for (j = 0u; j < heapCount && heaps[j] != heap; j++) {}
      if (j == heapCount)
        heaps[heapCount++] = heap;
    }

    if (!(large = float_texture(device, 1024u, 1024u)) || !(heap = texture_heap(large)))
      goto cleanup;
    heaps[heapCount] = heap;

    /* every heap in the set within 2 s, read 50 ms apart (as in joins_set); one the pool didn't list never joins */
    set = mt_commandQueue(GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u))->poolResidency;
    for (tries = 0u, held = false; tries < 40u && !held; tries++) {
      usleep(50000u);
      for (j = 0u, held = true; j <= heapCount && held; j++)
        held = [(id<MTLResidencySet>)set containsAllocation:heaps[j]];
    }
    largeHeld = [(id<MTLResidencySet>)set containsAllocation:heaps[heapCount]];
    for (j = 0u, held = heapCount < MEDIUM_ALIVE; j < heapCount && held; j++)
      held = [(id<MTLResidencySet>)set containsAllocation:heaps[j]];

cleanup:
    GPUDestroyTexture(medium);
    GPUDestroyTexture(again);
    GPUDestroyTexture(small);
    GPUDestroyTexture(large);
    for (i = 0u; i < MEDIUM_ALIVE; i++)
      GPUDestroyTexture(alive[i]);
    GPUTrimDevice(device, GPU_TRIM_ALL);
  }

  correct = alone && apart && reused && held && largeHeld;
  printf("residency: medium alone=%s (heap %lu KB for %lu KB) apart from small=%s reused=%s; %u alive in %u heaps"
         " held=%s, large held=%s result=%s\n",
         alone ? "yes" : "no", (unsigned long)(size >> 10), (unsigned long)(used >> 10), apart ? "yes" : "no",
         reused ? "yes" : "no", MEDIUM_ALIVE, heapCount, held ? "yes" : "no", largeHeld ? "yes" : "no",
         correct ? "pass" : "fail");
  return correct;
}

/* source's bytes into large at offset, then out of it into readback */
static bool
encode_through(GPUQueue          *queue,
               GPUBuffer         *source,
               GPUBuffer         *large,
               GPUBuffer         *readback,
               uint64_t           offset,
               GPUCommandBuffer **outCommand) {
  GPUBufferCopyRegion     region  = {0};
  GPUBufferBarrier        buffer  = {0};
  GPUBarrierBatch         barrier = {0};
  GPUTransferPassEncoder *pass;

  if (GPUAcquireCommandBuffer(queue, "large probe", outCommand) != GPU_OK)
    return false;

  if (!(pass = GPUBeginTransferPass(*outCommand, "large write")))
    return false;

  region.dstOffset = offset;
  region.sizeBytes = LARGE_PROBE;
  GPUCopyBufferToBuffer(pass, source, large, &region);
  GPUEndTransferPass(pass);

  buffer.buffer              = large;
  buffer.srcAccess           = GPU_ACCESS_TRANSFER_WRITE;
  buffer.dstAccess           = GPU_ACCESS_TRANSFER_READ;
  buffer.offset              = offset;
  buffer.sizeBytes           = LARGE_PROBE;
  barrier.pBufferBarriers    = &buffer;
  barrier.bufferBarrierCount = 1u;
  barrier.srcStages          = GPU_STAGE_TRANSFER;
  barrier.dstStages          = GPU_STAGE_TRANSFER;
  GPUEncodeBarriers(*outCommand, &barrier);

  if (!(pass = GPUBeginTransferPass(*outCommand, "large readback")))
    return false;

  region.srcOffset = offset;
  region.dstOffset = 0u;
  GPUCopyBufferToBuffer(pass, large, readback, &region);
  GPUEndTransferPass(pass);
  return true;
}

static bool
probe_filled(GPUBuffer *source, GPUBuffer *readback, uint32_t epoch) {
  uint8_t *bytes;
  uint32_t i;

  if (!(bytes = GPUGetBufferHostAddress(source)) || !GPUGetBufferHostAddress(readback))
    return false;

  for (i = 0u; i < LARGE_PROBE; i++)
    bytes[i] = payload(i, epoch);
  memset(GPUGetBufferHostAddress(readback), 0xa5, LARGE_PROBE);
  return true;
}

static bool
probe_read(GPUBuffer *readback, uint32_t epoch, const char *what) {
  const uint8_t *bytes;
  uint32_t       i;

  bytes = GPUGetBufferHostAddress(readback);
  for (i = 0u; i < LARGE_PROBE; i++) {
    if (bytes[i] != payload(i, epoch)) {
      fprintf(stderr, "residency: %s readback %u got=%u expected=%u\n", what, i, bytes[i], payload(i, epoch));
      return false;
    }
  }
  return true;
}

enum { MANY_LARGE = 18 }; /* past the heaps one kind lists (MT_POOL_MAX_HEAPS) */

/* large buffers alive past the heaps the pool lists: one whose heap it doesn't hold is in the set of each command
 * buffer that uses it, every other in the queues', and what the GPU writes in each is read back */
static bool
check_many_large(GPUDevice *device) {
  GPUQueueSubmitInfo submit  = {0};
  GPUCommandBuffer  *command = NULL;
  GPUBuffer         *large[MANY_LARGE] = {0}, *source = NULL, *readback = NULL;
  GPUQueue          *queue;
  GPUFence          *fence = NULL;
  id<MTLHeap>        heap;
  id                 set;
  uint32_t           i, own = 0u, missing = 0u;
  bool               alone[MANY_LARGE] = {false}, read = true, correct = false;

  if (!((GPUDeviceMT *)device->_priv)->resourcePool) {
    printf("residency: many large skipped (no pool)\n");
    return true;
  }

  queue = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);
  @autoreleasepool {
    if (!(source = probe_buffer(device, LARGE_PROBE)) || !(readback = probe_buffer(device, LARGE_PROBE)))
      goto cleanup;

    for (i = 0u; i < MANY_LARGE; i++) {
      if (!(large[i] = probe_buffer(device, 5u << 20)))
        goto cleanup;
    }

    for (i = 0u; i < MANY_LARGE; i++) {
      if (GPUCreateFence(device, NULL, &fence) != GPU_OK || !probe_filled(source, readback, i)
          || !encode_through(queue, source, large[i], readback, 4u << 20, &command))
        goto cleanup;

      if (!(heap = buffer_heap(large[i])))
        goto cleanup;
      alone[i] = [(id<MTLResidencySet>)mt_commandBuffer(command)->residency containsAllocation:heap];

      submit.ppCommandBuffers   = &command;
      submit.commandBufferCount = 1u;
      submit.fence              = fence;
      if (GPUQueueSubmit(queue, &submit) != GPU_OK)
        goto cleanup;
      command = NULL;
      if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK)
        goto cleanup;
      GPUDestroyFence(fence);
      fence = NULL;
      read  = probe_read(readback, i, "many large") && read;
    }

    /* read once its last commit is done: each submit above waited for it */
    set = mt_commandQueue(queue)->poolResidency;
    for (i = 0u; i < MANY_LARGE; i++) {
      own += alone[i];
      if (!alone[i] && ![(id<MTLResidencySet>)set containsAllocation:buffer_heap(large[i])])
        missing++;
    }
    correct = own != 0u && !missing && read;

cleanup:
    if (command)
      GPUDiscardCommandBuffer(command);
    finish_pending(queue);
    for (i = 0u; i < MANY_LARGE; i++)
      GPUDestroyBuffer(large[i]);
    GPUDestroyBuffer(source);
    GPUDestroyBuffer(readback);
    GPUDestroyFence(fence);
    GPUTrimDevice(device, GPU_TRIM_ALL);
  }

  printf("residency: %u large alive, %u in a heap of their own past the pool's, %u of them not resident, read=%s"
         " result=%s\n",
         MANY_LARGE, own, missing, read ? "yes" : "no", correct ? "pass" : "fail");
  return correct;
}

/* a buffer too large for the pool, used again and again: in the set of its first command buffers, in the queues' after,
 * what the GPU writes in it read back, and it goes with the last one using it */
static bool
check_huge(GPUDevice *device) {
  enum { USES = 8, OWN = 4 };
  GPUQueueSubmitInfo submit  = {0};
  GPUCommandBuffer  *command = NULL;
  GPUBuffer         *huge = NULL, *source = NULL, *readback = NULL;
  GPUFence          *fence = NULL;
  GPUQueue          *queue;
  uint32_t           i;
  bool               correct = false, released = true;

  if (((GPUDeviceMT *)device->_priv)->commandMode != MTCommandMode4)
    return true;

  queue = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);
  @autoreleasepool {
    if (!(source = probe_buffer(device, LARGE_PROBE)) || !(readback = probe_buffer(device, LARGE_PROBE))
        || !(huge = probe_buffer(device, 257u << 20)) || buffer_heap(huge)
        || GPUCreateFence(device, NULL, &fence) != GPU_OK)
      goto cleanup;
    observe_release((id<MTLBuffer>)huge->_priv, &kHuge);

    for (i = 0u; i < USES; i++) {
      if (!probe_filled(source, readback, i)
          || !encode_through(queue, source, huge, readback, 256u << 20, &command)
          || [(id<MTLResidencySet>)mt_commandBuffer(command)->residency containsAllocation:(id<MTLBuffer>)huge->_priv]
                 != (i < OWN))
        goto cleanup;

      if (i + 1u == USES) {
        GPUDestroyBuffer(huge);
        huge = NULL;
        if (atomic_load_explicit(&kHuge.count, memory_order_acquire))
          goto cleanup;
      }

      submit.ppCommandBuffers   = &command;
      submit.commandBufferCount = 1u;
      submit.fence              = fence;
      GPUResetFence(fence);
      if (GPUQueueSubmit(queue, &submit) != GPU_OK)
        goto cleanup;
      command = NULL;
      if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK || !probe_read(readback, i, "huge"))
        goto cleanup;
      finish_pending(queue);
    }
    correct = true;

cleanup:
    if (command)
      GPUDiscardCommandBuffer(command);
    finish_pending(queue);
    GPUDestroyBuffer(huge);
    GPUDestroyBuffer(source);
    GPUDestroyBuffer(readback);
    GPUDestroyFence(fence);
  }

  released = wait_releases(&kHuge, 1u);
  printf("residency: past the pool's largest=%s released=%s\n", correct ? "pass" : "fail", released ? "pass" : "fail");
  return correct && released;
}

/* a full trim with large pooled resources alive: their heaps stay resident while they live, and go with them, no
 * later trim needed (kept, they'd wait empty for a next one that may never come); one the GPU is still on only once
 * it's done. one made after the trim is kept when it goes, for the next that fits */
static bool
check_trim_in_use(GPUDevice *device) {
  GPUQueueSubmitExInfo  submit = {0};
  GPUQueueSemaphoreWait wait   = {0};
  GPUCommandBuffer     *command = NULL;
  GPUTexture           *held = NULL, *fresh = NULL, *again = NULL;
  GPUBuffer            *busy = NULL, *source = NULL, *readback = NULL;
  GPUSemaphore         *gate  = NULL;
  GPUFence             *fence = NULL;
  GPUQueue             *queue;
  id                    set;
  id<MTLHeap>           heldHeap, busyHeap, freshHeap = nil;
  bool                  correct = false, resident = false, heldGone = false, busyWaited = false, busyGone = false;
  bool                  read = false, kept = false, released = true;

  if (!((GPUDeviceMT *)device->_priv)->resourcePool) {
    printf("residency: trim in use skipped (no pool)\n");
    return true;
  }

  queue = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);
  set   = mt_commandQueue(queue)->poolResidency;
  @autoreleasepool {
    if (GPUCreateFence(device, NULL, &fence) != GPU_OK || GPUCreateSemaphore(device, NULL, &gate) != GPU_OK
        || !(source = probe_buffer(device, LARGE_PROBE)) || !(readback = probe_buffer(device, LARGE_PROBE))
        || !probe_filled(source, readback, 5u)
        || !(held = float_texture(device, 1024u, 1024u)) || !(busy = probe_buffer(device, 8u << 20))
        || !(heldHeap = texture_heap(held)) || !(busyHeap = buffer_heap(busy)) || heldHeap == busyHeap)
      goto cleanup;

    observe_release(heldHeap, &kHeld);
    observe_release(busyHeap, &kBusy);

    /* work on the large buffer the GPU holds back till the gate opens */
    if (!encode_through(queue, source, busy, readback, 6u << 20, &command))
      goto cleanup;

    wait.semaphore            = gate;
    wait.value                = 1u;
    wait.waitStages           = GPU_STAGE_TRANSFER;
    submit.ppCommandBuffers   = &command;
    submit.commandBufferCount = 1u;
    submit.pWaits             = &wait;
    submit.waitCount          = 1u;
    submit.fence              = fence;
    if (GPUQueueSubmitEx(queue, &submit) != GPU_OK)
      goto cleanup;
    command = NULL;

    GPUTrimDevice(device, GPU_TRIM_ALL);
    resident = [(id<MTLResidencySet>)set containsAllocation:heldHeap]
               && [(id<MTLResidencySet>)set containsAllocation:busyHeap];

    /* the texture's heap goes with it; the buffer's once the GPU is done with it */
    GPUDestroyTexture(held);
    GPUDestroyBuffer(busy);
    held       = NULL;
    busy       = NULL;
    heldGone   = wait_releases(&kHeld, 1u);
    busyWaited = !wait_releases_for(&kBusy, 1u, INT64_C(50000000));
    [(id<MTLSharedEvent>)gate->_priv setSignaledValue:1u];
    if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK)
      goto cleanup;
    finish_pending(queue);
    busyGone = wait_releases(&kBusy, 1u);
    read     = probe_read(readback, 5u, "trimmed in use");

    /* made after the trim: kept when it goes, taken again by the next of its size */
    if (!(fresh = float_texture(device, 1024u, 1024u)) || !(freshHeap = texture_heap(fresh)))
      goto cleanup;
    observe_release(freshHeap, &kKept);
    GPUDestroyTexture(fresh);
    fresh = NULL;
    if (!(again = float_texture(device, 1024u, 1024u)))
      goto cleanup;
    kept = texture_heap(again) == freshHeap && atomic_load_explicit(&kKept.count, memory_order_acquire) == 0u;

    correct = resident && heldGone && busyWaited && busyGone && read && kept;

cleanup:
    if (gate)
      [(id<MTLSharedEvent>)gate->_priv setSignaledValue:1u];
    if (command)
      GPUDiscardCommandBuffer(command);
    finish_pending(queue);
    GPUDestroyTexture(held);
    GPUDestroyTexture(fresh);
    GPUDestroyTexture(again);
    GPUDestroyBuffer(busy);
    GPUDestroyBuffer(source);
    GPUDestroyBuffer(readback);
    GPUDestroySemaphore(gate);
    GPUDestroyFence(fence);
    GPUTrimDevice(device, GPU_TRIM_ALL);
  }

  if (freshHeap)
    released = wait_releases(&kKept, 1u);
  printf("residency: trim in use resident=%s texture's heap gone=%s buffer's after the GPU=%s/%s read=%s kept after=%s"
         " result=%s\n",
         resident ? "yes" : "no", heldGone ? "yes" : "no", busyWaited ? "yes" : "no", busyGone ? "yes" : "no",
         read ? "yes" : "no", kept ? "yes" : "no", correct && released ? "pass" : "fail");
  return correct && released;
}

static NSUInteger
set_bytes(id set) {
  return (NSUInteger)[(id<MTLResidencySet>)set allocatedSize];
}

/* a new heap joins every queue's set, mapped (the set's commit) off the thread making its resource: on a worker, which
 * needs no submit; with none (GPU_POOL_RESIDENT_WORKER=0), by the first work committed after it, which then reads and
 * writes it */
static bool
check_resident_later(GPUAdapter *adapter, GPUDevice *device) {
  GPUQueueSubmitInfo submit  = {0};
  GPUCommandBuffer  *command = NULL;
  GPUDevice         *later   = NULL;
  GPUBuffer         *worked = NULL, *large = NULL, *source = NULL, *readback = NULL;
  GPUFence          *fence = NULL;
  GPUQueue          *queue;
  GPUResult          result;
  id                 set;
  id<MTLHeap>        heap;
  NSUInteger         before;
  uint32_t           i;
  bool               byWorker = false, listed = false, unmapped = false, mapped = false, read = false;

  if (!((GPUDeviceMT *)device->_priv)->resourcePool) {
    printf("residency: resident later skipped (no pool)\n");
    return true;
  }

  @autoreleasepool {
    /* the worker's */
    GPUTrimDevice(device, GPU_TRIM_ALL);
    set    = mt_commandQueue(GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u))->poolResidency;
    before = set_bytes(set);
    if (!(worked = probe_buffer(device, 32u << 20)) || !(heap = buffer_heap(worked)))
      goto cleanup;
    for (i = 0u; i < 40u && !byWorker; i++) {
      usleep(50000u); /* apart, as in joins_set */
      byWorker = set_bytes(set) >= before + heap.size;
    }

    /* none: left to the first work */
    setenv("GPU_POOL_WARM", "0", 1);
    setenv("GPU_POOL_RESIDENT_WORKER", "0", 1);
    result = GPUCreateDevice(adapter, NULL, &later);
    unsetenv("GPU_POOL_WARM");
    unsetenv("GPU_POOL_RESIDENT_WORKER");
    if (result != GPU_OK || !((GPUDeviceMT *)later->_priv)->resourcePool)
      goto cleanup;

    queue = GPUGetQueue(later, GPU_QUEUE_GRAPHICS, 0u);
    set   = mt_commandQueue(queue)->poolResidency;
    if (GPUCreateFence(later, NULL, &fence) != GPU_OK || !(source = probe_buffer(later, LARGE_PROBE))
        || !(readback = probe_buffer(later, LARGE_PROBE)) || !probe_filled(source, readback, 9u))
      goto cleanup;

    before = set_bytes(set);
    if (!(large = probe_buffer(later, 32u << 20)) || !(heap = buffer_heap(large)))
      goto cleanup;
    unmapped = set_bytes(set) == before && ![(id<MTLResidencySet>)set containsAllocation:heap];

    if (!encode_through(queue, source, large, readback, 20u << 20, &command))
      goto cleanup;
    submit.ppCommandBuffers   = &command;
    submit.commandBufferCount = 1u;
    submit.fence              = fence;
    if (GPUQueueSubmit(queue, &submit) != GPU_OK)
      goto cleanup;
    command = NULL;
    if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK)
      goto cleanup;
    finish_pending(queue);
    listed = [(id<MTLResidencySet>)set containsAllocation:heap];
    mapped = set_bytes(set) >= before + heap.size;
    read   = probe_read(readback, 9u, "mapped by its first work");

cleanup:
    if (command)
      GPUDiscardCommandBuffer(command);
    GPUDestroyBuffer(worked);
    GPUDestroyBuffer(large);
    GPUDestroyBuffer(source);
    GPUDestroyBuffer(readback);
    GPUDestroyFence(fence);
    GPUDestroyDevice(later);
    GPUTrimDevice(device, GPU_TRIM_ALL);
  }

  printf("residency: resident later by a worker=%s; without one unmapped=%s listed=%s mapped by its work=%s read=%s"
         " result=%s\n",
         byWorker ? "yes" : "no", unmapped ? "yes" : "no", listed ? "yes" : "no", mapped ? "yes" : "no",
         read ? "yes" : "no", byWorker && listed && unmapped && mapped && read ? "pass" : "fail");
  return byWorker && listed && unmapped && mapped && read;
}

int
main(void) {
  GPUAdapterProperties properties = {0};
  GPUInstance         *instance = NULL;
  GPUAdapter          *adapter;
  GPUDevice           *device = NULL;
  MTCommandQueue      *native;
  const char          *requested;
  GPUResult            result;
  int                  status = 1;
  bool                 empty, completed, discarded, large, apart, mediums, many, trimmed, later, imported;

  requested = getenv("GPU_METAL_MODE");
  atomic_init(&kCompleted.count, 0u);
  atomic_init(&kDiscarded.count, 0u);
  atomic_init(&kTrimmed.count, 0u);
  atomic_init(&kHeld.count, 0u);
  atomic_init(&kBusy.count, 0u);
  atomic_init(&kKept.count, 0u);
  atomic_init(&kApart.count, 0u);
  atomic_init(&kImported.count, 0u);
  atomic_init(&kHuge.count, 0u);
  kCompleted.signal = dispatch_semaphore_create(0);
  kDiscarded.signal = dispatch_semaphore_create(0);
  kTrimmed.signal   = dispatch_semaphore_create(0);
  kHeld.signal      = dispatch_semaphore_create(0);
  kBusy.signal      = dispatch_semaphore_create(0);
  kKept.signal      = dispatch_semaphore_create(0);
  kApart.signal     = dispatch_semaphore_create(0);
  kImported.signal  = dispatch_semaphore_create(0);
  kHuge.signal      = dispatch_semaphore_create(0);
  @autoreleasepool {
    if (GPUCreateInstance(NULL, &instance) != GPU_OK)
      goto cleanup;

    if (!(adapter = GPUGetAutoSelectedAdapter(instance))
        || GPUGetAdapterProperties(adapter, &properties) != GPU_OK
        || properties.backend != GPU_BACKEND_METAL)
      goto cleanup;

    result = GPUCreateDevice(adapter, NULL, &device);
    if (result != GPU_OK) {
      if (result == GPU_ERROR_UNSUPPORTED && requested && !strcmp(requested, "metal4"))
        status = 77;
      goto cleanup;
    }

    native = mt_commandQueue(GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u));
    if (!native)
      goto cleanup;

    printf("residency: requested=%s native=%s\n", requested ? requested : "auto",
           native->mode == MTCommandMode4 ? "metal4" : "classic");
    if (requested && !strcmp(requested, "metal4") && native->mode != MTCommandMode4) {
      status = 77;
      goto cleanup;
    }

    if (requested && !strcmp(requested, "classic") && native->mode != MTCommandModeClassic)
      goto cleanup;

    empty     = check_empty(device);
    completed = check_completed(device);
    discarded = check_discarded(device);
    large     = check_large(device);
    apart     = check_formats_apart(device);
    mediums   = check_mediums(device);
    many      = check_many_large(device) && check_huge(device);
    trimmed   = check_trim_in_use(device);
    later     = check_resident_later(adapter, device);
    imported  = check_imported(adapter);
    status = empty && completed && discarded && large && apart && mediums && many && trimmed && later
               && imported ? 0 : 1;

cleanup:
    GPUDestroyDevice(device);
    GPUDestroyInstance(instance);
  }
  dispatch_release(kCompleted.signal);
  dispatch_release(kDiscarded.signal);
  dispatch_release(kTrimmed.signal);
  dispatch_release(kHeld.signal);
  dispatch_release(kBusy.signal);
  dispatch_release(kKept.signal);
  dispatch_release(kApart.signal);
  dispatch_release(kImported.signal);
  dispatch_release(kHuge.signal);
  return status;
}
