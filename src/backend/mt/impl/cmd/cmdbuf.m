/*
 * Copyright (C) 2020 Recep Aslantas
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

#include "../../common.h"
#include "../texture_view_pool.h"

enum {
  MT_CONSTANT_UPLOAD_CHUNK_SIZE = 64u * 1024u,
  MT_CONSTANT_UPLOAD_ALIGNMENT  = 256u,
  MT_COMMAND_HEAP_KEEP_BYTES    = 16u << 20
};

static uint64_t
mt_alignUp(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1u) & ~(alignment - 1u);
}

#if MT_HAS_METAL4
static void
mt_resetArgumentState(MTArgumentState *state, bool keepAddresses) {
  MTLResourceID         empty;
  id<MTL4ArgumentTable> table;
  uint64_t              textureMask;
  uint32_t              bufferMask;
  uint32_t              resourceMask;
  uint32_t              bufferIndex;
  uint32_t              resourceIndex;
  uint32_t              word;
  uint32_t              textureIndex;
  uint32_t              samplerIndex;
  uint16_t              samplerMask;

  if (!state || !state->table) {
    return;
  }

  /* a pass starts with empty slots, but most are set again before anything
   * reads them: compute clears the ones left over at its dispatches */
  if (keepAddresses) {
    state->staleMask = state->bufferMask;
    if (!(state->textureMask[0] | state->textureMask[1] | state->resourceMask | state->samplerMask))
      return;
  }

  if (@available(macOS 26.0, iOS 26.0, *)) {
    table = state->table;
    empty = (MTLResourceID){0};

    bufferMask = keepAddresses ? 0u : state->bufferMask;

    while (bufferMask != 0u) {
      bufferIndex = (uint32_t)__builtin_ctz(bufferMask);

      [table setAddress:0 atIndex:bufferIndex];
      bufferMask &= bufferMask - 1u;
    }

    resourceMask = state->resourceMask;

    while (resourceMask != 0u) {
      resourceIndex = (uint32_t)__builtin_ctz(resourceMask);

      [table setResource:empty atBufferIndex:resourceIndex];
      resourceMask &= resourceMask - 1u;
    }

    for (word = 0; word < 2u; word++) {
      textureMask = state->textureMask[word];

      while (textureMask != 0u) {
        textureIndex = word * 64u + (uint32_t)__builtin_ctzll(textureMask);

        [table setTexture:empty atIndex:textureIndex];
        textureMask &= textureMask - 1u;
      }
    }

    samplerMask = state->samplerMask;

    while (samplerMask != 0u) {
      samplerIndex = (uint32_t)__builtin_ctz((uint32_t)samplerMask);

      [table setSamplerState:empty atIndex:samplerIndex];
      samplerMask &= (uint16_t)(samplerMask - 1u);
    }
  }

  memset(state->textureMask, 0, sizeof(state->textureMask));
  if (!keepAddresses) {
    state->bufferMask = 0u;
    state->staleMask  = 0u;
  }
  state->resourceMask = 0u;
  state->samplerMask  = 0u;
}
#endif

static void
mt_clearRenderPassResources(MTRenderPass *pass) {
  MTLRenderPassDescriptor *classic;
  MTRenderPassColorState  *state;
  uint32_t                i;

  classic = pass->classic;

  for (i = 0u; i < pass->colorAttachmentCount; i++) {
    state = &pass->colorAttachments[i];

    if (state->texture)
      classic.colorAttachments[i].texture = nil;

    if (state->resolveTexture)
      classic.colorAttachments[i].resolveTexture = nil;
  }

  if (pass->depthAttachmentActive)
    classic.depthAttachment.texture = nil;

  if (pass->stencilAttachmentActive)
    classic.stencilAttachment.texture = nil;

  if (pass->visibilityResultBuffer)
    classic.visibilityResultBuffer = nil;

  if (pass->rasterizationRateMap)
    classic.rasterizationRateMap = nil;

#if MT_HAS_METAL4
  if (pass->modern) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      MTL4RenderPassDescriptor *modern;

      modern = pass->modern;

      for (i = 0u; i < pass->colorAttachmentCount; i++) {
        state = &pass->colorAttachments[i];

        if (state->texture)
          modern.colorAttachments[i].texture = nil;

        if (state->resolveTexture)
          modern.colorAttachments[i].resolveTexture = nil;
      }

      if (pass->depthAttachmentActive)
        modern.depthAttachment.texture = nil;

      if (pass->stencilAttachmentActive)
        modern.stencilAttachment.texture = nil;

      if (pass->visibilityResultBuffer)
        modern.visibilityResultBuffer = nil;

      if (pass->rasterizationRateMap)
        modern.rasterizationRateMap = nil;
    }
  }
#endif

  /* keep scalar descriptor state cached; release completed resource ownership. */

  for (i = 0u; i < pass->colorAttachmentCount; i++) {
    pass->colorAttachments[i].texture        = nil;
    pass->colorAttachments[i].resolveTexture = nil;
  }
  pass->depthAttachmentActive   = false;
  pass->stencilAttachmentActive = false;
  pass->visibilityResultBuffer  = nil;
  pass->rasterizationRateMap    = nil;
  pass->hasResources            = false;
}

static bool
mt_counterApiAvailable(void) {
  if (@available(macOS 10.15, iOS 14.0, *)) {
    return true;
  }

  return false;
}

static id<MTLCounterSet>
mt_timestampCounterSet(id<MTLDevice> device) {
  id<MTLCounterSet> counterSet;

  if (!device) {
    return nil;
  }

  if (!mt_counterApiAvailable()) {
    return nil;
  }

  for (counterSet in device.counterSets) {
    if ([counterSet.name isEqualToString:MTLCommonCounterSetTimestamp]) {
      return counterSet;
    }
  }

  return nil;
}

static bool
mt_supportsBlitCounterSampling(id<MTLDevice> device) {
  if (!device) {
    return false;
  }

  if (@available(macOS 11.0, iOS 14.0, *)) {
    return [device supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary];
  }

  return false;
}

GPU_HIDE
bool
mt_prepareArgumentState(GPUCommandBuffer *cmdb,
                        MTArgumentState  *state,
                        bool              keepAddresses,
                        const char       *label) {
#if MT_HAS_METAL4
  GPUDeviceMT                 *deviceMT;
  NSError                     *error;
  MTL4ArgumentTableDescriptor *desc;

  if (!cmdb || !state || !mt_commandBufferIsModern(cmdb)
      || !cmdb->_queue || !cmdb->_queue->_device) {
    return false;
  }

  if (state->table) {
    mt_resetArgumentState(state, keepAddresses);
    return true;
  }

  deviceMT = cmdb->_queue->_device->_priv;

  if (!deviceMT || !deviceMT->device) {
    return false;
  }

  error = nil;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    desc                          = [MTL4ArgumentTableDescriptor new];
    desc.maxBufferBindCount       = MT_ARGUMENT_BUFFER_COUNT;
    desc.maxTextureBindCount      = MT_ARGUMENT_TEXTURE_COUNT;
    desc.maxSamplerStateBindCount = MT_ARGUMENT_SAMPLER_COUNT;
    desc.initializeBindings       = YES;
#if GPU_BUILD_WITH_DEBUG_MARKERS
    if (deviceDebugMarkersEnabled(cmdb->_queue->_device)
        && label && label[0] != '\0') {
      desc.label = [NSString stringWithUTF8String:label];
    }
#else
    GPU__UNUSED(label);
#endif

    state->table = [deviceMT->device newArgumentTableWithDescriptor:desc error:&error];
    [desc release];
  }

  if (!state->table) {
#if GPU_BUILD_WITH_VALIDATION
    if (cmdb->_queue->_device->runtimeConfig.enableVerboseLogs && error) {
      NSLog(@"GPU Metal 4 argument table failed: %@", error);
    }
#endif
    return false;
  }

  return true;
#else
  GPU__UNUSED(cmdb);
  GPU__UNUSED(state);
  GPU__UNUSED(label);
  return false;
#endif
}

static bool
mt__reserveHeld(MTCommandBuffer *native) {
  id      *grown;
  uint32_t capacity;

  if (native->heldObjectCount == native->heldObjectCapacity) {
    capacity = native->heldObjectCapacity ? native->heldObjectCapacity * 2u : 16u;
    if (!(grown = realloc(native->heldObjects, capacity * sizeof(*grown))))
      return false;
    native->heldObjects        = grown;
    native->heldObjectCapacity = capacity;
  }

  return true;
}

/* retained until the GPU is done with this command buffer (mt__releaseHeld) */
static void
mt__appendHeld(MTCommandBuffer *native, id object) {
  if (mt__reserveHeld(native))
    native->heldObjects[native->heldObjectCount++] = [object retain];
}

#if MT_HAS_METAL4
static inline uint32_t
mt__pointerHash(const void *pointer) {
  return (uint32_t)((((uintptr_t)pointer >> 4) * UINT64_C(0x9E3779B97F4A7C15)) >> 32);
}

/* true the first time this command buffer meets the allocation */
static bool
mt__residencyFirstUse(MTCommandBuffer *native, id allocation) {
  void   **grown, *key;
  uint32_t capacity, mask, i, j;

  if (2u * (native->residencyAllocationCount + 1u) > native->residencySeenCapacity) {
    capacity = native->residencySeenCapacity ? native->residencySeenCapacity * 2u : 256u;
    if (!(grown = calloc(capacity, sizeof(*grown))))
      return true; /* added or held twice then: still right */

    for (i = 0u; i < native->residencySeenCapacity; i++) {
      if (!(key = native->residencySeen[i]))
        continue;
      for (j = mt__pointerHash(key) & (capacity - 1u); grown[j]; j = (j + 1u) & (capacity - 1u))
        ;
      grown[j] = key;
    }

    free(native->residencySeen);
    native->residencySeen         = grown;
    native->residencySeenCapacity = capacity;
  }

  mask = native->residencySeenCapacity - 1u;
  for (i = mt__pointerHash(allocation) & mask; (key = native->residencySeen[i]); i = (i + 1u) & mask) {
    if (key == (void *)allocation)
      return false;
  }

  native->residencySeen[i] = (void *)allocation;
  native->residencyAllocationCount++;
  return true;
}

/* the command buffer takes its own set along once something is in it */
static inline void
mt__addResident(MTCommandBuffer *native, id allocation) {
  if (@available(macOS 26.0, iOS 26.0, *)) {
    if (!native->residencyEntries++)
      [native->modern useResidencySet:native->residency];
    [native->residency addAllocation:allocation];
  }
}

/* building a set costs several submissions on M6: memory used by a few
 * command buffers goes in their own sets. one encoder builds, concurrent
 * ones never wait. */
static id
mt__hostResidency(id<MTLDevice> device, GPUBuffer *buffer) {
  enum { BUILD = 5u, READY = BUILD + 1u };
  MTLResidencySetDescriptor *desc;
  id<MTLResidencySet>        set;
  uint32_t                   uses;

  uses = __atomic_load_n(&buffer->_residencyUses, __ATOMIC_ACQUIRE);
  if (uses == READY)
    return buffer->_residency;

  if (uses >= BUILD
      || !__atomic_compare_exchange_n(&buffer->_residencyUses, &uses, uses + 1u, false,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED)
      || uses + 1u != BUILD)
    return nil;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    if (!(desc = [MTLResidencySetDescriptor new]))
      return nil;

    desc.initialCapacity = 1u;
    set = [device newResidencySetWithDescriptor:desc error:NULL];
    [desc release];
    if (!set)
      return nil;

    [set addAllocation:(id<MTLBuffer>)buffer->_priv];
    [set commit];
    buffer->_residency = set;
    __atomic_store_n(&buffer->_residencyUses, READY, __ATOMIC_RELEASE);
    return set;
  }

  return nil;
}

GPU_HIDE
void
mt_meetBuffer(GPUCommandBuffer *cmdb, MTCommandBuffer *native, GPUBuffer *buffer) {
  id set;

  /* every queue holds the pool's heaps: only the buffer's space there is kept until the GPU is done */
  if (buffer->_pooled && native->modern) {
    if (mt__residencyFirstUse(native, (id)buffer->_priv))
      mt__appendHeld(native, (id)buffer->_priv);
    __atomic_store_n(&buffer->_metBy, native->serial, __ATOMIC_RELAXED);
    return;
  }

  /* imported memory is in no heap: its own set saves adding it to every
   * command buffer's. the buffer may go once recorded, so the set is held;
   * room for the hold comes first, as failing leaves the other way open */
  set = buffer->_hostImported && native->modern
          ? mt__hostResidency(((GPUDeviceMT *)cmdb->_queue->_device->_priv)->device, buffer) : nil;
  if (set && mt__reserveHeld(native)) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      if (mt__residencyFirstUse(native, set)) {
        native->heldObjects[native->heldObjectCount++] = [set retain];
        [native->modern useResidencySet:set];
      }
    }
  } else {
    mt_useAllocation(cmdb, buffer->_priv);
  }

  __atomic_store_n(&buffer->_metBy, native->serial, __ATOMIC_RELAXED);
}
#endif

GPU_HIDE
void
mt_useAllocation(GPUCommandBuffer *cmdb, id allocation) {
#if MT_HAS_METAL4
  MTCommandBuffer *native;

  native = mt_commandBuffer(cmdb);

  if (!native || native->mode != MTCommandMode4
      || !native->residency || !allocation) {
    return;
  }

  if (native->lastResidencyAllocation == allocation) {
    return;
  }

  if (native->previousResidencyAllocation == allocation) {
    native->previousResidencyAllocation = native->lastResidencyAllocation;
    native->lastResidencyAllocation     = allocation;
    return;
  }

  native->previousResidencyAllocation = native->lastResidencyAllocation;
  native->lastResidencyAllocation     = allocation;

  if (!mt__residencyFirstUse(native, allocation))
    return;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    id<MTLHeap> heap = nil;

    /* a resource placed in a heap is resident through its heap: one entry
     * for all of them, as a set's commit costs by its entries, none for the
     * pool's (on every queue, mt_poolResidencySet). the command buffer holds
     * the resource itself until the GPU is done, as the set would have, so
     * its space in the heap isn't reused under this work */
    if ([allocation respondsToSelector:@selector(heap)])
      heap = [(id<MTLResource>)allocation heap];

    if (heap) {
      mt__appendHeld(native, allocation);

      if (mt__residencyFirstUse(native, heap)
          && !mt_poolHolds(cmdb->_queue->_device->_priv, heap)) {
        mt__addResident(native, heap);
      }
    } else {
      mt__addResident(native, allocation);
    }
  }
#else
  GPU__UNUSED(cmdb);
  GPU__UNUSED(allocation);
#endif
}

GPU_HIDE
void
mt_setArgumentBuffer(GPUCommandBuffer *cmdb,
                     MTArgumentState  *state,
                     GPUBuffer        *buffer,
                     uint64_t          offset,
                     uint32_t          index) {
  if (!state || !state->table || !buffer
      || index >= MT_ARGUMENT_BUFFER_COUNT || offset > buffer->sizeBytes) {
    return;
  }

  mt_setArgumentBufferFast(cmdb, state, buffer, offset, index);
}

/* argument tables reach views and samplers by resource id, which no
 * residency set holds: the command buffer keeps them until it's done
 * (mt__releaseHeld at recycle), so one destroyed meanwhile can't hand its id
 * to a new one under this work. Repeats of the last one are skipped */
static void
mt__holdView(GPUCommandBuffer *cmdb, const MTTextureViewSlot *slot) {
  MTCommandBuffer   *native;
  MTTextureViewSlot *grown;
  uint32_t           capacity;

  if (!slot || !slot->page || !(native = mt_commandBuffer(cmdb)))
    return;

  if (native->heldViewCount
      && native->heldViews[native->heldViewCount - 1u].page == slot->page
      && native->heldViews[native->heldViewCount - 1u].index == slot->index)
    return;

  if (native->heldViewCount == native->heldViewCapacity) {
    capacity = native->heldViewCapacity ? native->heldViewCapacity * 2u : 32u;
    if (!(grown = realloc(native->heldViews, capacity * sizeof(*grown))))
      return; /* no memory: the old behaviour, released at destroy */
    native->heldViews        = grown;
    native->heldViewCapacity = capacity;
  }

  mt_holdTextureView(slot);
  native->heldViews[native->heldViewCount++] = *slot;
}

GPU_HIDE
void
mt_holdObject(GPUCommandBuffer *cmdb, id object) {
  MTCommandBuffer *native;
  uint32_t         i;

  if (!object || !(native = mt_commandBuffer(cmdb)))
    return;

  /* the last few: a pass sets the same pipeline, depth state and samplers over and over */
  for (i = native->heldObjectCount; i > 0u && i + 4u > native->heldObjectCount; i--)
    if (native->heldObjects[i - 1u] == object)
      return;

#if MT_HAS_METAL4
  if (native->mode == MTCommandMode4 && !mt__residencyFirstUse(native, object))
    return;
#endif

  mt__appendHeld(native, object);
}

/* the GPU is done with this command buffer's work (or it never ran) */
static void
mt__releaseHeld(MTCommandBuffer *native, GPUDeviceMT *device) {
  uint32_t i;

  for (i = 0u; i < native->heldViewCount; i++)
    mt_dropTextureView(device, native->heldViews[i]);
  for (i = 0u; i < native->heldObjectCount; i++)
    [native->heldObjects[i] release];
  native->heldViewCount   = 0u;
  native->heldObjectCount = 0u;
}

GPU_HIDE
void
mt_setArgumentTexture(GPUCommandBuffer *cmdb,
                      MTArgumentState  *state,
                      GPUTextureView   *view,
                      uint32_t          index) {
#if MT_HAS_METAL4
  MTLResourceID resourceID;
  if (!state || !state->table || !view || !view->_priv
      || index >= MT_ARGUMENT_TEXTURE_COUNT) {
    return;
  }

  if (@available(macOS 26.0, iOS 26.0, *)) {
    resourceID._impl = view->_gpuResourceID;
    [(id<MTL4ArgumentTable>)state->table
      setTexture:resourceID
         atIndex:index];
    state->textureMask[index / 64u] |= 1ull << (index % 64u);
    mt_useAllocation(cmdb, mt_nativeTexture(view->_texture));
    mt__holdView(cmdb, (const MTTextureViewSlot *)(view + 1));
  }
#else
  GPU__UNUSED(cmdb);
  GPU__UNUSED(state);
  GPU__UNUSED(view);
  GPU__UNUSED(index);
#endif
}

GPU_HIDE
void
mt_setArgumentTexel(GPUCommandBuffer *cmdb,
                    MTArgumentState  *state,
                    id                texture,
                    GPUBuffer        *buffer,
                    uint32_t          index) {
#if MT_HAS_METAL4
  if (!state || !state->table || !texture || index >= MT_ARGUMENT_TEXTURE_COUNT)
    return;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    [(id<MTL4ArgumentTable>)state->table setTexture:((id<MTLTexture>)texture).gpuResourceID atIndex:index];
    state->textureMask[index / 64u] |= 1ull << (index % 64u);
    /* the view's memory is the buffer's */
    mt_useAllocation(cmdb, texture);
    if (buffer && buffer->_priv)
      mt_useAllocation(cmdb, (id)buffer->_priv);
    mt_holdObject(cmdb, texture);
  }
#else
  GPU__UNUSED(cmdb);
  GPU__UNUSED(state);
  GPU__UNUSED(texture);
  GPU__UNUSED(buffer);
  GPU__UNUSED(index);
#endif
}

GPU_HIDE
void
mt_setArgumentSampler(GPUCommandBuffer *cmdb,
                      MTArgumentState  *state,
                      GPUSampler       *sampler,
                      uint32_t          index) {
#if MT_HAS_METAL4
  MTLResourceID resourceID;
  if (!state || !state->table || !sampler || !sampler->_priv
      || index >= MT_ARGUMENT_SAMPLER_COUNT) {
    return;
  }

  if (@available(macOS 26.0, iOS 26.0, *)) {
    resourceID._impl = sampler->_gpuResourceID;
    [(id<MTL4ArgumentTable>)state->table
      setSamplerState:resourceID
              atIndex:index];
    state->samplerMask |= (uint16_t)(1u << index);
    mt_holdObject(cmdb, (id)sampler->_priv);
  }
#else
  GPU__UNUSED(cmdb);
  GPU__UNUSED(state);
  GPU__UNUSED(sampler);
  GPU__UNUSED(index);
#endif
}

GPU_HIDE
void
mt_setArgumentAccelerationStructure(GPUCommandBuffer            *cmdb,
                                    MTArgumentState             *state,
                                    GPUAccelerationStructureEXT *structure,
                                    uint32_t                     index) {
#if MT_HAS_METAL4
  GPUAccelerationStructureMT  *native;
  id<MTLAccelerationStructure> child;

  if (!state || !state->table || !structure
      || index >= MT_ARGUMENT_BUFFER_COUNT) {
    return;
  }

  native = structure->_priv;

  if (!native || !native->structure) {
    return;
  }

  if (@available(macOS 26.0, iOS 26.0, *)) {
    [(id<MTL4ArgumentTable>)state->table
      setResource:native->structure.gpuResourceID
    atBufferIndex:index];
    mt_noteResource(state, index);
    mt_useAllocation(cmdb, native->structure);

    for (child in native->children) {
      mt_useAllocation(cmdb, child);
    }
  }
#else
  GPU__UNUSED(cmdb);
  GPU__UNUSED(state);
  GPU__UNUSED(structure);
  GPU__UNUSED(index);
#endif
}

GPU_HIDE
bool
mt_reserveUpload(GPUCommandBuffer *cmdb,
                 uint64_t          sizeBytes,
                 uint64_t          alignment,
                 id<MTLBuffer>    *outBuffer,
                 uint64_t         *outOffset) {
  MTCommandBuffer *native;
  MTUploadChunk   *chunk;
  MTUploadChunk   *candidate;
  GPUDeviceMT     *deviceMT;
  uint64_t         alignedOffset;
  uint64_t         capacity;
  uint64_t         offset;

  if (!cmdb || sizeBytes == 0u || sizeBytes > NSUIntegerMax
      || alignment == 0u || (alignment & (alignment - 1u)) != 0u
      || !outBuffer || !outOffset
      || !cmdb->_queue || !cmdb->_queue->_device) {
    return false;
  }

  *outBuffer = nil;
  *outOffset = 0u;

  native   = mt_commandBuffer(cmdb);
  deviceMT = cmdb->_queue->_device->_priv;

  if (!native || !deviceMT) {
    return false;
  }

  chunk         = NULL;
  alignedOffset = 0u;

  for (candidate = native->uploads; candidate; candidate = candidate->next) {
    if (candidate->offset > UINT64_MAX - (alignment - 1u)) {
      continue;
    }

    offset = mt_alignUp(candidate->offset, alignment);

    if (offset <= candidate->capacity
        && sizeBytes <= candidate->capacity - offset) {
      chunk         = candidate;
      alignedOffset = offset;
      break;
    }
  }

  if (!chunk) {
    if (sizeBytes > UINT64_MAX - (alignment - 1u)) {
      return false;
    }

    capacity = sizeBytes > MT_CONSTANT_UPLOAD_CHUNK_SIZE
                 ? mt_alignUp(sizeBytes, alignment)
                 : MT_CONSTANT_UPLOAD_CHUNK_SIZE;

    if (capacity > NSUIntegerMax) {
      return false;
    }

    if (!(chunk = calloc(1, sizeof(*chunk)))) {
      return false;
    }

    if (!(chunk->buffer = [deviceMT->device newBufferWithLength:(NSUInteger)capacity
                                                        options:MTLResourceStorageModeShared])) {
      free(chunk);
      return false;
    }
#if GPU_BUILD_WITH_DEBUG_MARKERS
    if (deviceDebugMarkersEnabled(cmdb->_queue->_device)) {
      chunk->buffer.label = @"gpu-command-upload";
    }
#endif
    chunk->capacity = capacity;
    chunk->next     = native->uploads;
    native->uploads = chunk;
    deviceRecordHotPathAlloc(cmdb->_queue->_device,
                             sizeof(*chunk) + capacity);
    alignedOffset = 0u;
  }

  chunk->offset = alignedOffset + sizeBytes;
  *outBuffer    = chunk->buffer;
  *outOffset    = alignedOffset;
  mt_useAllocation(cmdb, chunk->buffer);

  return true;
}

GPU_HIDE
bool
mt_uploadConstants(GPUCommandBuffer *cmdb,
                   const void       *data,
                   uint32_t          sizeBytes,
                   uint64_t         *outAddress) {
#if MT_HAS_METAL4
  MTCommandBuffer *native;
  id<MTLBuffer>    buffer;
  uint64_t         offset;

  native = mt_commandBuffer(cmdb);

  if (!native || native->mode != MTCommandMode4 || !data || !outAddress
      || !mt_reserveUpload(cmdb,
                           sizeBytes,
                           MT_CONSTANT_UPLOAD_ALIGNMENT,
                           &buffer,
                           &offset)) {
    return false;
  }

  memcpy((uint8_t *)buffer.contents + offset, data, sizeBytes);

  if (@available(macOS 26.0, iOS 26.0, *)) {
    *outAddress = buffer.gpuAddress + offset;
  } else {
    return false;
  }

  return true;
#else
  GPU__UNUSED(cmdb);
  GPU__UNUSED(data);
  GPU__UNUSED(sizeBytes);
  GPU__UNUSED(outAddress);
  return false;
#endif
}

GPU_HIDE
uint64_t
mt_chainBarrierStages(MTCommandQueue *queue, uint64_t afterStages, uint64_t beforeStages) {
  uint64_t widened, bits, missing;

  if (!queue || !afterStages || !beforeStages)
    return afterStages;

  /* chains only grow: once a barrier's own are in them, as a frame or two
   * makes them, reading says so without the lock */
  widened = afterStages;
  for (bits = afterStages & (uint64_t)INT64_MAX; bits; bits &= bits - 1u)
    widened |= __atomic_load_n(&queue->stageChains[__builtin_ctzll(bits)], __ATOMIC_RELAXED);

  missing = 0u;
  for (bits = beforeStages & (uint64_t)INT64_MAX; bits; bits &= bits - 1u)
    missing |= widened & ~__atomic_load_n(&queue->stageChains[__builtin_ctzll(bits)], __ATOMIC_RELAXED);

  if (!missing)
    return widened;

  os_unfair_lock_lock(&queue->poolLock);

  for (bits = afterStages & (uint64_t)INT64_MAX; bits; bits &= bits - 1u)
    widened |= queue->stageChains[__builtin_ctzll(bits)];

  for (bits = beforeStages & (uint64_t)INT64_MAX; bits; bits &= bits - 1u)
    __atomic_fetch_or(&queue->stageChains[__builtin_ctzll(bits)], widened, __ATOMIC_RELAXED);

  os_unfair_lock_unlock(&queue->poolLock);

  return widened;
}

GPU_HIDE
void
mt_carryPendingBarrier(GPUCommandBuffer *cmdb) {
  MTCommandBuffer *native;
  MTCommandQueue  *queue;

  if (!cmdb || !(native = mt_commandBuffer(cmdb)) || !(queue = native->owner)
      || !native->pendingAfterStages || !native->pendingBeforeStages)
    return;

  os_unfair_lock_lock(&queue->poolLock);
  queue->carriedAfterStages  |= native->pendingAfterStages;
  queue->carriedBeforeStages |= native->pendingBeforeStages;
  queue->carriedVisibility   |= native->pendingVisibility;
  os_unfair_lock_unlock(&queue->poolLock);

  native->pendingAfterStages  = 0u;
  native->pendingBeforeStages = 0u;
  native->pendingVisibility   = 0u;
}

#if MT_HAS_METAL4
/* the barriers since the last pass as one producer barrier on encoder: every
 * later encoder, here or in a later command buffer, waits for the work before
 * it (the GPU starts later work sooner than with a barrier at the next
 * encoder's start) */
static void
mt__orderLaterEncoders(MTCommandBuffer *native, id encoder) API_AVAILABLE(macos(26.0), ios(26.0)) {
  if (native->groupBeforeStages) {
    [(id<MTL4ComputeCommandEncoder>)encoder barrierAfterStages:native->groupAfterStages
                                             beforeQueueStages:native->groupBeforeStages
                                             visibilityOptions:native->groupVisibility];
  }

  native->groupAfterStages  = 0u;
  native->groupBeforeStages = 0u;
  native->groupVisibility   = 0u;
}
#endif

GPU_HIDE
void
mt_flushPendingBarrier(GPUCommandBuffer *cmdb) {
#if MT_HAS_METAL4
  MTCommandBuffer *native;

  if (!(native = mt_commandBuffer(cmdb)) || native->mode != MTCommandMode4)
    return;

  mt_closeOpenEncoder(native);

  if (!native->groupBeforeStages)
    return;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    id<MTL4ComputeCommandEncoder> encoder;

    if ((encoder = [(id<MTL4CommandBuffer>)native->modern computeCommandEncoder])) {
      mt_applyPendingBarrier(cmdb, encoder, 0u);
      mt__orderLaterEncoders(native, encoder);
      [encoder endEncoding];
    }
  }
#else
  GPU__UNUSED(cmdb);
#endif
}

GPU_HIDE
void
mt_closeOpenEncoder(MTCommandBuffer *native) {
#if MT_HAS_METAL4
  id encoder;

  if (!native || !(encoder = native->openCompute))
    return;

  native->openCompute = nil;
  native->openOrdered = false;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    mt__orderLaterEncoders(native, encoder);
    [(id<MTL4ComputeCommandEncoder>)encoder endEncoding];
  }

  [encoder release];
#else
  GPU__UNUSED(native);
#endif
}

#if MT_HAS_METAL4
/* the barriers since the last pass, before another pass goes on in the open
 * encoder: its work waits for the encoder's own earlier work (an encoder
 * barrier takes only stages it runs) and for earlier encoders' */
static void
mt__orderLaterPasses(MTCommandBuffer *native, id<MTL4ComputeCommandEncoder> encoder)
    API_AVAILABLE(macos(26.0), ios(26.0)) {
  uint64_t after, inside, visibility, encoderStages;

  encoderStages = MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure;
  after         = native->groupAfterStages;
  inside        = native->groupBeforeStages & encoderStages;
  visibility    = native->groupVisibility;

  if (after & encoderStages) {
    [encoder barrierAfterEncoderStages:after & encoderStages
                   beforeEncoderStages:inside
                     visibilityOptions:visibility];
  }

  /* earlier encoders stay the same ones: waiting for them once will do */
  if ((after & ~native->waitedAfterStages) || (inside & ~native->waitedBeforeStages)
      || (visibility & ~native->waitedVisibility)) {
    [encoder barrierAfterQueueStages:after
                        beforeStages:inside
                   visibilityOptions:visibility];
    if (!(native->waitedAfterStages & ~after) && !(native->waitedBeforeStages & ~inside)
        && !(native->waitedVisibility & ~visibility)) {
      native->waitedAfterStages  = after;
      native->waitedBeforeStages = inside;
      native->waitedVisibility   = visibility;
    }
  }

  mt__orderLaterEncoders(native, encoder);
}

static bool
mt__fullBarriers(void) {
  static int cached = -1; /* encoders on any thread: read and written atomically */
  int        value;

  if ((value = __atomic_load_n(&cached, __ATOMIC_RELAXED)) < 0) {
    const char *env = getenv("GPU_METAL_FULL_BARRIERS");
    value           = env && env[0] && env[0] != '0';
    __atomic_store_n(&cached, value, __ATOMIC_RELAXED);
  }

  return value != 0;
}
#endif

GPU_HIDE
void
mt_applyPendingBarrier(GPUCommandBuffer *cmdb,
                       id                encoder,
                       uint64_t          encoderStages) {
#if MT_HAS_COMMAND_BARRIERS
  MTCommandBuffer *native;
  MTCommandQueue  *owner;
  uint64_t         applyStages;
#if MT_HAS_METAL4
  MTCommandQueue  *queue;
  uint64_t         destinationStages;
#endif
#endif

#if MT_HAS_COMMAND_BARRIERS
  native = mt_commandBuffer(cmdb);

  if (!native || !encoder) {
    return;
  }

#if MT_HAS_METAL4
  queue = native->owner;

  if (native->mode == MTCommandMode4 && queue
      && __atomic_load_n(&queue->pendingSparseBarrier, __ATOMIC_RELAXED)) {
    if (__atomic_exchange_n(&queue->pendingSparseBarrier, false, __ATOMIC_ACQ_REL)) {
      native->pendingAfterStages  |= MTLStageResourceState;
      native->pendingBeforeStages |= MTLStageAll;
      native->pendingVisibility   |= MTL4VisibilityOptionDevice;
    }
  }
#endif
#if MT_HAS_METAL4
  if (@available(macOS 26.0, iOS 26.0, *)) {
    if (native->mode == MTCommandMode4 && native->pendingMLBeforeStages != 0u) {
      destinationStages = native->pendingMLBeforeStages & encoderStages;

      if (destinationStages != 0u) {
        [(id<MTL4CommandEncoder>)encoder
          barrierAfterQueueStages:native->pendingMLAfterStages
                     beforeStages:destinationStages
                visibilityOptions:native->pendingMLVisibility];
        native->pendingMLBeforeStages &= ~destinationStages;

        if (native->pendingMLBeforeStages == 0u) {
          native->pendingMLAfterStages = 0u;
          native->pendingMLVisibility  = 0u;
        }
      }
    }
  }
#endif
  /* a barrier an earlier command buffer on this queue left pending at commit */

  if ((owner = native->owner) && owner->carriedBeforeStages) {
    os_unfair_lock_lock(&owner->poolLock);
    native->pendingAfterStages  |= owner->carriedAfterStages;
    native->pendingBeforeStages |= owner->carriedBeforeStages;
    native->pendingVisibility   |= owner->carriedVisibility;
    owner->carriedAfterStages    = 0u;
    owner->carriedBeforeStages   = 0u;
    owner->carriedVisibility     = 0u;
    os_unfair_lock_unlock(&owner->poolLock);
  }

  /* GPU_METAL_FULL_BARRIERS=1, a debug aid: every encoder waits for all the
   * work before it with every write made visible, to tell a missing barrier
   * from other faults (Metal 4's, where the SDK has it) */
#if MT_HAS_METAL4
  if (native->mode == MTCommandMode4 && mt__fullBarriers()) {
    native->pendingAfterStages  = (uint64_t)MTLStageAll;
    native->pendingBeforeStages = (uint64_t)MTLStageAll;
    native->pendingVisibility  |= MTL4VisibilityOptionDevice;
  }
#endif

  if (native->pendingAfterStages == 0 || native->pendingBeforeStages == 0) {
    return;
  }

  /* the stages this encoder runs wait here; the rest wait for an encoder
   * that runs them (or the next command buffer's) */

  applyStages = encoderStages ? native->pendingBeforeStages & encoderStages : native->pendingBeforeStages;

  if (!applyStages)
    return;

  if (@available(macOS 26.0, iOS 26.0, *)) {
#if MT_HAS_METAL4
    if (native->mode == MTCommandMode4) {
      [(id<MTL4CommandEncoder>)encoder
        barrierAfterQueueStages:native->pendingAfterStages
                   beforeStages:applyStages
              visibilityOptions:native->pendingVisibility];
    } else
#endif
    {
#if !TARGET_OS_SIMULATOR
      /* the Simulator's encoders say they have queue barriers and throw; classic resources are tracked */
      [(id<MTLCommandEncoder>)encoder
        barrierAfterQueueStages:native->pendingAfterStages
                   beforeStages:applyStages];
#endif
    }
  }

  native->pendingBeforeStages &= ~applyStages;

  if (native->pendingBeforeStages == 0u) {
    native->pendingAfterStages = 0u;
    native->pendingVisibility  = 0u;
  }
#else
  GPU__UNUSED(cmdb);
  GPU__UNUSED(encoder);
#endif
}

GPU_HIDE
id
mt_reuseOpenEncoder(GPUCommandBuffer *cmdb, bool labelled) {
#if MT_HAS_METAL4
  MTCommandBuffer *native;
  id               encoder;

  if (!(native = mt_commandBuffer(cmdb)))
    return nil;

  /* not across passes nothing orders (they may overlap, as encoders of their
   * own do), labelled ones (debug markers: one encoder a pass, as captures
   * show them) or GPU_METAL_FULL_BARRIERS' (every encoder waits whole) */
  if (!native->openCompute || !native->openOrdered || labelled || mt__fullBarriers()) {
    mt_flushPendingBarrier(cmdb);
    return nil;
  }

  encoder             = native->openCompute;
  native->openCompute = nil;
  native->openOrdered = false;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    mt__orderLaterPasses(native, encoder);
  }

  return encoder;
#else
  mt_flushPendingBarrier(cmdb);
  GPU__UNUSED(labelled);
  return nil;
#endif
}

GPU_HIDE
void
mt_destroyCommandBufferState(MTCommandBuffer *native) {
  MTUploadChunk *chunk;
  MTUploadChunk *next;

  if (!native) {
    return;
  }

  if (native->commandBuffer._frameFeedback)
    discardCommandBufferState(&native->commandBuffer, NULL);

  mt__releaseHeld(native, native->commandBuffer._queue && native->commandBuffer._queue->_device
                            ? native->commandBuffer._queue->_device->_priv : NULL);
  free(native->heldViews);
  free(native->heldObjects);

  [native->vertexArguments.table release];
  [native->fragmentArguments.table release];
  [native->tileArguments.table release];
  [native->taskArguments.table release];
  [native->meshArguments.table release];
  [native->computeArguments.table release];
  [native->openCompute release];
  [native->renderState.classic release];
  [native->computeState.classic release];
  [native->copyState.classic release];
  [native->rayQueryState.classic release];
  [native->renderPassState.classic release];
  [native->renderPassState.modern release];
  [native->classic release];
  [native->drawable release];
  [native->feedbackDrawable release];
  [native->residency release];
  free(native->residencySeen);
  [native->completed release];
  [native->allocator release];
  [native->modern release];

  chunk = native->uploads;

  while (chunk) {
    next = chunk->next;

    [chunk->buffer release];
    free(chunk);
    chunk = next;
  }

  free(native);
}

/* GPUTrimDevice: what idle pooled command buffers keep for their next use
 * given back: a Metal 4 allocator's memory (an empty one in its place) and
 * the constant upload chunks past one. They're off the pool meanwhile (one
 * wanted then is made anew), so nothing is made under its lock */
GPU_HIDE
void
mt_trimCommandBuffers(GPUDeviceMT *deviceMT, MTCommandQueue *queue) {
  MTCommandBuffer *idle, *native, *last;
  MTUploadChunk   *chunk, *next;

  if (!deviceMT || !queue)
    return;

  os_unfair_lock_lock(&queue->poolLock);
  idle                = queue->freeCommands;
  queue->freeCommands = NULL;
  os_unfair_lock_unlock(&queue->poolLock);

  if (!idle)
    return;

  for (native = last = idle; native; native = native->poolNext) {
    last = native;

    if (native->uploads) {
      for (chunk = native->uploads->next; chunk; chunk = next) {
        next = chunk->next;
        [chunk->buffer release];
        free(chunk);
      }
      native->uploads->next = NULL;
    }

#if MT_HAS_METAL4
    if (native->mode == MTCommandMode4) {
      if (@available(macOS 26.0, iOS 26.0, *)) {
        id<MTL4CommandAllocator> allocator;

        if (native->allocator && [(id<MTL4CommandAllocator>)native->allocator allocatedSize] > 0u
            && (allocator = [deviceMT->device newCommandAllocator])) {
          [native->allocator release];
          native->allocator = allocator;
        }
      }
    }
#endif
  }

  os_unfair_lock_lock(&queue->poolLock);
  last->poolNext      = queue->freeCommands;
  queue->freeCommands = idle;
  os_unfair_lock_unlock(&queue->poolLock);
}

GPU_HIDE
void
mt_recycleCommandBuffer(GPUCommandBuffer *cmdb) {
  MTCommandBuffer *native;
  MTCommandQueue  *queue;
  MTUploadChunk   *upload;
#if MT_HAS_METAL4
  id<MTL4CommandAllocator> allocator;
#endif

  native = mt_commandBuffer(cmdb);

  if (!native || !native->owner) {
    return;
  }

  queue = native->owner;
  mt__releaseHeld(native, cmdb->_queue && cmdb->_queue->_device ? cmdb->_queue->_device->_priv : NULL);
  [native->openCompute release];
  native->openCompute = nil;
  native->openOrdered = false;
  [native->renderState.classic release];
  native->renderState.classic = nil;
  [native->computeState.classic release];
  native->computeState.classic = nil;
  [native->copyState.classic release];
  native->copyState.classic = nil;
  [native->rayQueryState.classic release];
  native->rayQueryState.classic = nil;
  [native->classic release];
  native->classic = nil;

  if (native->renderPassState.hasResources)
    mt_clearRenderPassResources(&native->renderPassState);

  [native->drawable release];
  if (native->feedbackDrawable) {
    [native->feedbackDrawable release];
    native->feedbackDrawable = nil;
  }
  native->drawable              = nil;
  native->presentSwapchain      = NULL;
  native->pendingAfterStages    = 0u;
  native->pendingBeforeStages   = 0u;
  native->pendingVisibility     = 0u;
  native->pendingMLAfterStages  = 0u;
  native->pendingMLBeforeStages = 0u;
  native->pendingMLVisibility   = 0u;
  native->groupAfterStages      = 0u;
  native->groupBeforeStages     = 0u;
  native->groupVisibility       = 0u;

  for (upload = native->uploads; upload; upload = upload->next) {
    upload->offset = 0u;
  }

#if MT_HAS_METAL4
  if (native->mode == MTCommandMode4) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      /* shader validation retains stale ml scratch heap records across reuse. */
      if (native->refreshModern) {
        [native->modern release];
        native->modern        = nil;
        native->refreshModern = false;
      }

      /* reset retained heaps; a completed heap being replaced needs no
         reusable state. keep the native command object, and stage the new
         allocator before releasing the old heap. */
      allocator = nil;
      if ([(id<MTL4CommandAllocator>)native->allocator allocatedSize] > MT_COMMAND_HEAP_KEEP_BYTES)
        allocator = [((GPUDeviceMT *)cmdb->_queue->_device->_priv)->device newCommandAllocator];

      if (allocator) {
        [native->allocator release];
        native->allocator = allocator;
      } else {
        [native->allocator reset];
      }

      if (native->residencyAllocationCount != 0u) {
        /* idle pooled commands must not retain completed resource allocations. */
        if (native->residencyEntries != 0u) {
          [native->residency removeAllAllocations];
          [native->residency commit];
        }
        memset(native->residencySeen, 0, native->residencySeenCapacity * sizeof(*native->residencySeen));
      }

      native->residencyAllocationCount    = 0u;
      native->residencyEntries            = 0u;
      native->lastResidencyAllocation     = nil;
      native->previousResidencyAllocation = nil;
    }
  }
#endif

  os_unfair_lock_lock(&queue->poolLock);
  native->poolNext    = queue->freeCommands;
  queue->freeCommands = native;
  os_unfair_lock_unlock(&queue->poolLock);
}

GPU_HIDE
bool
mt_cmdBufDrawable(GPUCommandBuffer *cmdb, GPUFrame *frame) {
  MTCommandBuffer   *native;
  GPUSwapchainMetal *swapchain;

  native = mt_commandBuffer(cmdb);

  if (!native || !frame || !frame->drawable) {
    return false;
  }

  swapchain = frame->_priv;
  if (swapchain && swapchain->presentsWithTransaction) {
    if (![NSThread isMainThread])
      return false;

    [native->drawable release];
    native->drawable         = [(id<CAMetalDrawable>)frame->drawable retain];
    native->presentSwapchain = swapchain;
    return true;
  }
#if MT_HAS_METAL4
  if (native->mode == MTCommandMode4) {
    [native->drawable release];
    native->drawable         = [(id<CAMetalDrawable>)frame->drawable retain];
    native->presentSwapchain = swapchain;
    return true;
  }
#endif

  if (frame->_feedback) {
    [native->feedbackDrawable release];
    native->feedbackDrawable = [(id<CAMetalDrawable>)frame->drawable retain];
  }
  [native->classic presentDrawable:(id<CAMetalDrawable>)frame->drawable];

  return true;
}

GPU_HIDE
GPUResult
mt_createQuerySet(GPUDevice                   *device,
                  const GPUQuerySetCreateInfo *info,
                  GPUQuerySet                 *set) {
  GPUDeviceMT                      *deviceMT;
  MTQuerySet                       *native;
  MTLCounterSampleBufferDescriptor *desc;
  id<MTLCounterSampleBuffer>        sampleBuffer;
  id<MTLCounterSet>                 counterSet;
  NSError                          *error;
#if MT_HAS_METAL4
  MTL4CounterHeapDescriptor        *heapDesc;
#endif
  uint64_t                          resultBytes;

  if (!device || !info || !set
      || (info->type != GPU_QUERY_TIMESTAMP
          && info->type != GPU_QUERY_OCCLUSION)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!device->_priv) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  deviceMT = device->_priv;

  if (!(native = calloc(1, sizeof(*native)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  native->mode = (MTCommandMode)deviceMT->commandMode;

  if (info->type == GPU_QUERY_OCCLUSION) {
    resultBytes = (uint64_t)info->count * sizeof(uint64_t);

    if (resultBytes > NSUIntegerMax) {
      free(native);
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    native->visibility = [deviceMT->device
      newBufferWithLength:(NSUInteger)resultBytes
                  options:MTLResourceStorageModePrivate];

    if (!native->visibility) {
      free(native);
      return GPU_ERROR_BACKEND_FAILURE;
    }
#if GPU_BUILD_WITH_DEBUG_MARKERS
    if (deviceDebugMarkersEnabled(device)
        && info->label && info->label[0] != '\0') {
      native->visibility.label = [NSString stringWithUTF8String:info->label];
    }
#endif
    set->_priv = native;

    return GPU_OK;
  }

  if (!mt_counterApiAvailable()) {
    free(native);
    return GPU_ERROR_UNSUPPORTED;
  }

#if MT_HAS_METAL4
  if (native->mode == MTCommandMode4) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      heapDesc       = [MTL4CounterHeapDescriptor new];
      heapDesc.type  = MTL4CounterHeapTypeTimestamp;
      heapDesc.count = info->count;
      error          = nil;
      native->modern = [deviceMT->device newCounterHeapWithDescriptor:heapDesc
                                                                error:&error];
      [heapDesc release];
#if GPU_BUILD_WITH_DEBUG_MARKERS
      if (native->modern && deviceDebugMarkersEnabled(device)
          && info->label && info->label[0] != '\0') {
        [(id<MTL4CounterHeap>)native->modern
          setLabel:[NSString stringWithUTF8String:info->label]];
      }
#endif
    }

    if (!native->modern) {
      free(native);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    set->_priv = native;

    return GPU_OK;
  }
#endif

  if (!mt_supportsBlitCounterSampling(deviceMT->device)) {
    free(native);
    return GPU_ERROR_UNSUPPORTED;
  }

  counterSet = mt_timestampCounterSet(deviceMT->device);

  if (!counterSet) {
    free(native);
    return GPU_ERROR_UNSUPPORTED;
  }

  desc             = [[MTLCounterSampleBufferDescriptor alloc] init];
  desc.counterSet  = counterSet;
  desc.sampleCount = (NSUInteger)info->count;
  desc.storageMode = MTLStorageModePrivate;
#if GPU_BUILD_WITH_DEBUG_MARKERS
  if (deviceDebugMarkersEnabled(device)
      && info->label && info->label[0] != '\0') {
    desc.label = [NSString stringWithUTF8String:info->label];
  }
#endif

  error        = nil;
  sampleBuffer = [deviceMT->device newCounterSampleBufferWithDescriptor:desc
                                                                  error:&error];
  [desc release];

  if (!sampleBuffer) {
    free(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  native->classic = sampleBuffer;
  set->_priv      = native;

  return GPU_OK;
}

GPU_HIDE
void
mt_destroyQuerySet(GPUQuerySet *set) {
  MTQuerySet *native;

  if (!set || !set->_priv) {
    return;
  }

  native = set->_priv;
  [native->classic release];
  [native->visibility release];
  [native->modern release];
  free(native);
  set->_priv = NULL;
}

GPU_HIDE
void
mt_writeTimestamp(GPUCommandBuffer *cmdb,
                  GPUQuerySet      *set,
                  uint32_t          queryIndex,
                  bool              beginningOfPass) {
  MTQuerySet               *native;
  id<MTLBlitCommandEncoder> blit;

  GPU__UNUSED(beginningOfPass);

  if (!cmdb || !cmdb->_priv || !set || !set->_priv || queryIndex >= set->count) {
    return;
  }

  mt_flushPendingBarrier(cmdb);

  if (!mt_counterApiAvailable()) {
    return;
  }

  native = set->_priv;
#if MT_HAS_METAL4
  if (native->mode == MTCommandMode4) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      [mt_modernCommandBuffer(cmdb) writeTimestampIntoHeap:native->modern
                                                   atIndex:queryIndex];
    }

    return;
  }
#endif
  if (!mt_supportsBlitCounterSampling(native->classic.device)) {
    return;
  }

  @autoreleasepool {
    if (!(blit = [mt_classicCommandBuffer(cmdb) blitCommandEncoder])) {
      return;
    }

    mt_applyPendingBarrier(cmdb, blit, MT_ENCODER_STAGES(MTLStageBlit));

    [blit sampleCountersInBuffer:native->classic
                   atSampleIndex:(NSUInteger)queryIndex
                     withBarrier:YES];
    [blit endEncoding];
  }
}

GPU_HIDE
void
mt_beginOcclusionQuery(GPURenderPassEncoder *pass,
                       GPUQuerySet          *set,
                       uint32_t              queryIndex) {
  MTRenderEncoder *encoder;
  MTQuerySet      *native;
  NSUInteger       offset;

  encoder = pass ? pass->_priv : NULL;
  native  = set ? set->_priv : NULL;

  if (!encoder || !native || !native->visibility) {
    return;
  }

  offset = (NSUInteger)queryIndex * sizeof(uint64_t);
#if MT_HAS_METAL4
  if (encoder->modern) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      [encoder->modern setVisibilityResultMode:MTLVisibilityResultModeBoolean
                                        offset:offset];
    }

    return;
  }
#endif
  [encoder->classic setVisibilityResultMode:MTLVisibilityResultModeBoolean
                                     offset:offset];
}

GPU_HIDE
void
mt_endOcclusionQuery(GPURenderPassEncoder *pass,
                     GPUQuerySet          *set,
                     uint32_t              queryIndex) {
  MTRenderEncoder *encoder;
  MTQuerySet      *native;
  NSUInteger       offset;

  encoder = pass ? pass->_priv : NULL;
  native  = set ? set->_priv : NULL;

  if (!encoder || !native || !native->visibility) {
    return;
  }

  offset = (NSUInteger)queryIndex * sizeof(uint64_t);
#if MT_HAS_METAL4
  if (encoder->modern) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      [encoder->modern setVisibilityResultMode:MTLVisibilityResultModeDisabled
                                        offset:offset];
    }

    return;
  }
#endif
  [encoder->classic setVisibilityResultMode:MTLVisibilityResultModeDisabled
                                     offset:offset];
}

GPU_HIDE
void
mt_resolveQuerySet(GPUCommandBuffer *cmdb,
                   GPUQuerySet      *set,
                   uint32_t          firstQuery,
                   uint32_t          queryCount,
                   GPUBuffer        *dstBuffer,
                   uint64_t          dstOffset) {
#if MT_HAS_METAL4
  MTL4BufferRange               range;
#endif
  MTQuerySet                   *native;
  id<MTLBlitCommandEncoder>     blit;
  id<MTLBuffer>                 dst;
#if MT_HAS_METAL4
  id<MTL4ComputeCommandEncoder> copy;
#endif
  uint64_t                      resolveBytes;
  uint64_t                      sourceOffset;

  if (!cmdb || !cmdb->_priv || !set || !set->_priv || !dstBuffer
      || queryCount == 0u || firstQuery > set->count
      || queryCount > set->count - firstQuery) {
    return;
  }

  mt_flushPendingBarrier(cmdb);

  dst          = (id<MTLBuffer>)dstBuffer->_priv;
  resolveBytes = (uint64_t)queryCount * sizeof(uint64_t);

  if (dstOffset > [dst length] || resolveBytes > [dst length] - dstOffset) {
    return;
  }

  native = set->_priv;

  if (set->type == GPU_QUERY_OCCLUSION) {
    sourceOffset = (uint64_t)firstQuery * sizeof(uint64_t);

    if (!native->visibility
        || sourceOffset > [native->visibility length]
        || resolveBytes > [native->visibility length] - sourceOffset) {
      return;
    }
#if MT_HAS_METAL4
    if (native->mode == MTCommandMode4) {
      if (@available(macOS 26.0, iOS 26.0, *)) {
        if (!(copy = [(id<MTL4CommandBuffer>)mt_modernCommandBuffer(cmdb)
          computeCommandEncoder])) {
          return;
        }

        mt_applyPendingBarrier(cmdb, copy, MT_ENCODER_STAGES(MTLStageBlit));
        [copy barrierAfterQueueStages:MTLStageVertex | MTLStageFragment
                         beforeStages:MTLStageBlit
                    visibilityOptions:MTL4VisibilityOptionDevice];
        mt_useAllocation(cmdb, native->visibility);
        mt_useAllocation(cmdb, dst);
        [copy copyFromBuffer:native->visibility
                sourceOffset:(NSUInteger)sourceOffset
                    toBuffer:dst
           destinationOffset:(NSUInteger)dstOffset
                        size:(NSUInteger)resolveBytes];
        [copy endEncoding];
      }

      return;
    }
#endif

    @autoreleasepool {
      if (!(blit = [mt_classicCommandBuffer(cmdb) blitCommandEncoder])) {
        return;
      }

      mt_applyPendingBarrier(cmdb, blit, MT_ENCODER_STAGES(MTLStageBlit));
      [blit copyFromBuffer:native->visibility
              sourceOffset:(NSUInteger)sourceOffset
                  toBuffer:dst
         destinationOffset:(NSUInteger)dstOffset
                      size:(NSUInteger)resolveBytes];
      [blit endEncoding];
    }

    return;
  }

  if (!mt_counterApiAvailable()) {
    return;
  }

#if MT_HAS_METAL4
  if (native->mode == MTCommandMode4) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      range = MTL4BufferRangeMake(dst.gpuAddress + dstOffset, resolveBytes);
      mt_useAllocation(cmdb, dst);
      [mt_modernCommandBuffer(cmdb) resolveCounterHeap:native->modern
                                             withRange:NSMakeRange(firstQuery, queryCount)
                                            intoBuffer:range
                                             waitFence:nil
                                           updateFence:nil];
    }

    return;
  }
#endif

  @autoreleasepool {
    if (!(blit = [mt_classicCommandBuffer(cmdb) blitCommandEncoder])) {
      return;
    }

    mt_applyPendingBarrier(cmdb, blit, MT_ENCODER_STAGES(MTLStageBlit));

    [blit resolveCounters:native->classic
                  inRange:NSMakeRange((NSUInteger)firstQuery,
                                      (NSUInteger)queryCount)
        destinationBuffer:dst
        destinationOffset:(NSUInteger)dstOffset];
    [blit endEncoding];
  }
}

GPU_HIDE
void
mt_initCmdBuff(GPUCommandBufferApi *api) {
  api->presentDrawable     = mt_cmdBufDrawable;
  api->createQuerySet      = mt_createQuerySet;
  api->destroyQuerySet     = mt_destroyQuerySet;
  api->writeTimestamp      = mt_writeTimestamp;
  api->beginOcclusionQuery = mt_beginOcclusionQuery;
  api->endOcclusionQuery   = mt_endOcclusionQuery;
  api->resolveQuerySet     = mt_resolveQuerySet;
}
