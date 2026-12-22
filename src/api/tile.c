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

#include "tile_internal.h"
#include "cmdqueue_internal.h"
#include "compute_internal.h"
#include "device_internal.h"
#include "library_internal.h"
#include "texture_internal.h"
#include "vrs_internal.h"
#include "descr/descriptor_internal.h"

#include <us/compiler.h>

#if !defined(_WIN32) && !defined(WIN32)
#  include <pthread.h>
#endif

/* emulated tile shading (tile_internal.h): the device's shared layouts and
 * its free imageblock buffers and pass states */
struct GPUTileDevice {
  void               *lock;
  GPUBindGroupLayout *blockLayout; /* an imageblock: one storage buffer, binding 0 */
  GPUBindGroupLayout *emptyLayout; /* the groups between a pipeline's and its imageblock's */
  GPUBindGroup       *emptyGroup;
  GPUTileBlock       *blocks;
  GPUTilePass        *passes;
};

enum {
  GPU_TILE_DEFAULT_SIZE  = 16u,
  GPU_TILE_MAX_THREADS   = 1024u,
  GPU_TILE_BLOCK_ALIGN   = 64u * 1024u, /* imageblock buffers grow in these */
  GPU_TILE_HEADER_BYTES  = 16u
};

static void*
tileLockNew(void) {
  void *lock;
#if defined(_WIN32) || defined(WIN32)
  if ((lock = calloc(1, sizeof(CRITICAL_SECTION))))
    InitializeCriticalSection(lock);
#else
  if ((lock = calloc(1, sizeof(pthread_mutex_t))) && pthread_mutex_init(lock, NULL) != 0) {
    free(lock);
    lock = NULL;
  }
#endif
  return lock;
}

static void
tileLockFree(void *lock) {
  if (!lock)
    return;
#if defined(_WIN32) || defined(WIN32)
  DeleteCriticalSection(lock);
#else
  pthread_mutex_destroy(lock);
#endif
  free(lock);
}

static void
tileLock(void *lock) {
#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(lock);
#else
  pthread_mutex_lock(lock);
#endif
}

static void
tileUnlock(void *lock) {
#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(lock);
#else
  pthread_mutex_unlock(lock);
#endif
}

static GPUTileVariant*
tileVariantsLoad(GPUTileVariant **variants) {
#if defined(_MSC_VER) && !defined(__clang__)
  return InterlockedCompareExchangePointer((PVOID volatile *)variants, NULL, NULL);
#else
  return __atomic_load_n(variants, __ATOMIC_ACQUIRE);
#endif
}

static void
tileVariantsStore(GPUTileVariant **variants, GPUTileVariant *variant) {
#if defined(_MSC_VER) && !defined(__clang__)
  InterlockedExchangePointer((PVOID volatile *)variants, variant);
#else
  __atomic_store_n(variants, variant, __ATOMIC_RELEASE);
#endif
}

GPU_HIDE
void
initTileDevice(GPUDevice *device) {
  struct GPUTileDevice *tileDevice;
  GPUApi               *api;

  device->_tileDevice = NULL;

  if (!(api = deviceApi(device)) || !api->tile.emulated
      || (!GPUIsFeatureEnabled(device, GPU_FEATURE_TILE_SHADERS)
          && !GPUIsFeatureEnabled(device, GPU_FEATURE_IMAGEBLOCKS)))
    return;

  if (!(tileDevice = calloc(1, sizeof(*tileDevice))))
    return;

  if (!(tileDevice->lock = tileLockNew())) {
    free(tileDevice);
    return;
  }

  device->_tileDevice = tileDevice;
}

static void
tileBlockDestroy(GPUTileBlock *block) {
  GPUDestroyBindGroup(block->group);
  GPUDestroyBuffer(block->buffer);
  free(block);
}

GPU_HIDE
void
destroyTileDevice(GPUDevice *device) {
  struct GPUTileDevice *tileDevice;
  GPUTileBlock         *block;
  GPUTilePass          *tilePass;

  if (!device || !(tileDevice = device->_tileDevice))
    return;

  while ((block = tileDevice->blocks)) {
    tileDevice->blocks = block->next;
    tileBlockDestroy(block);
  }

  while ((tilePass = tileDevice->passes)) {
    tileDevice->passes = tilePass->next;
    free(tilePass);
  }

  GPUDestroyBindGroup(tileDevice->emptyGroup);
  GPUDestroyBindGroupLayout(tileDevice->emptyLayout);
  GPUDestroyBindGroupLayout(tileDevice->blockLayout);
  tileLockFree(tileDevice->lock);
  free(tileDevice);
  device->_tileDevice = NULL;
}

/* the shared layouts, made with the first emulated tile pipeline */
static GPUResult
tileDeviceLayouts(GPUDevice *device, struct GPUTileDevice *tileDevice) {
  GPUBindGroupLayoutCreateInfo layoutInfo;
  GPUBindGroupLayoutEntry      entry;
  GPUBindGroupCreateInfo       groupInfo;
  GPUResult                    result;

  tileLock(tileDevice->lock);

  if (tileDevice->emptyGroup) {
    tileUnlock(tileDevice->lock);
    return GPU_OK;
  }

  /* tile kernels' and fragments' alike: one buffer a pass */
  memset(&entry, 0, sizeof(entry));
  entry.bindingType        = GPU_BINDING_STORAGE_BUFFER;
  entry.visibility         = GPU_SHADER_STAGE_COMPUTE_BIT | GPU_SHADER_STAGE_FRAGMENT_BIT;
  entry.binding            = 0u;
  entry.arrayCount         = 1u;
  entry.buffer.strideBytes = 4u; /* the records as uints: a structured view's elements where views have them */

  memset(&layoutInfo, 0, sizeof(layoutInfo));
  layoutInfo.label      = "gpu tile imageblock";
  layoutInfo.pEntries   = &entry;
  layoutInfo.entryCount = 1u;

  if ((result = GPUCreateBindGroupLayout(device, &layoutInfo, &tileDevice->blockLayout)) == GPU_OK) {
    layoutInfo.label      = "gpu tile empty group";
    layoutInfo.pEntries   = NULL;
    layoutInfo.entryCount = 0u;
    result                = GPUCreateBindGroupLayout(device, &layoutInfo, &tileDevice->emptyLayout);
  }

  if (result == GPU_OK) {
    memset(&groupInfo, 0, sizeof(groupInfo));
    groupInfo.label  = "gpu tile empty group";
    groupInfo.layout = tileDevice->emptyLayout;
    result           = GPUCreateBindGroup(device, &groupInfo, &tileDevice->emptyGroup);
  }

  if (result != GPU_OK) {
    GPUDestroyBindGroupLayout(tileDevice->emptyLayout);
    GPUDestroyBindGroupLayout(tileDevice->blockLayout);
    tileDevice->emptyLayout = NULL;
    tileDevice->blockLayout = NULL;
  }

  tileUnlock(tileDevice->lock);
  return result;
}

static uint32_t
tileVariantKey(uint32_t tileWidth, uint32_t tileHeight, uint32_t threadsX, uint32_t threadsY) {
  return tileWidth | (tileHeight << 8) | (threadsX << 16) | (threadsY << 24);
}

static GPUResult
tileVariantCompile(GPUTilePipeline *pipeline, GPUTileVariant *variant,
                   uint32_t tileWidth, uint32_t tileHeight, uint32_t threadsX, uint32_t threadsY) {
  GPUComputePipelineCreateInfo info;
  GPUTileEmulation            *emulated;
  GPUShaderLibrary            *library;
  GPUResult                    result;
  char                         atom[USL_CAPABILITY_ATOM_TEXT_MAX];
  int                          length;

  emulated = pipeline->emulated;

  /* the library's own compile is the default tile's, one sample */
  if (tileWidth == GPU_TILE_DEFAULT_SIZE && tileHeight == GPU_TILE_DEFAULT_SIZE
      && threadsX == tileWidth && threadsY == tileHeight
      && (emulated->group == UINT32_MAX
          || (pipeline->sampleCount == 1u && emulated->group == emulated->libraryGroup))) {
    library = emulated->library;
  } else {
    length = snprintf(atom, sizeof(atom), USL_IMAGEBLOCK_ATOM_PREFIX "%ux%us%ug%u",
                      (unsigned)tileWidth, (unsigned)tileHeight, (unsigned)pipeline->sampleCount,
                      (unsigned)(emulated->group != UINT32_MAX ? emulated->group : emulated->libraryGroup));

    if (length > 0 && (threadsX != tileWidth || threadsY != tileHeight))
      length += snprintf(atom + length, sizeof(atom) - (size_t)length, "t%ux%u",
                         (unsigned)threadsX, (unsigned)threadsY);

    if (length <= 0 || (size_t)length >= sizeof(atom))
      return GPU_ERROR_UNSUPPORTED;

    if ((result = shaderTileCompile(pipeline->device, emulated->source, emulated->entryPoint,
                                    atom, &variant->library)) != GPU_OK)
      return result;

    library = variant->library;
  }

  memset(&info, 0, sizeof(info));
  info.label      = emulated->entryPoint;
  info.layout     = emulated->layout;
  info.library    = library;
  info.entryPoint = emulated->entryPoint;
  return createTileComputePipeline(pipeline->device, &info, &variant->pipeline);
}

/* the kernel for a tile and its threads: compiled once, the first time */
static GPUComputePipeline*
tileVariant(GPUTilePipeline *pipeline,
            uint32_t         tileWidth,
            uint32_t         tileHeight,
            uint32_t         threadsX,
            uint32_t         threadsY,
            GPUResult       *outResult) {
  GPUTileEmulation *emulated;
  GPUTileVariant   *variant;
  uint32_t          key;

  emulated   = pipeline->emulated;
  key        = tileVariantKey(tileWidth, tileHeight, threadsX, threadsY);
  *outResult = GPU_OK;

  for (variant = tileVariantsLoad(&emulated->variants); variant; variant = variant->next) {
    if (variant->key == key)
      goto found;
  }

  tileLock(emulated->lock);

  for (variant = emulated->variants; variant; variant = variant->next) {
    if (variant->key == key) {
      tileUnlock(emulated->lock);
      goto found;
    }
  }

  if (!(variant = calloc(1, sizeof(*variant)))) {
    tileUnlock(emulated->lock);
    *outResult = GPU_ERROR_OUT_OF_MEMORY;
    return NULL;
  }

  variant->key  = key;
  variant->next = emulated->variants;
  *outResult    = tileVariantCompile(pipeline, variant, tileWidth, tileHeight, threadsX, threadsY);

  if (*outResult != GPU_OK && variant->library) {
    GPUDestroyShaderLibrary(variant->library);
    variant->library = NULL;
  }

  /* a failed one stays: it fails again without compiling again */
  tileVariantsStore(&emulated->variants, variant);
  tileUnlock(emulated->lock);
  return variant->pipeline;

found:
  if (!variant->pipeline)
    *outResult = GPU_ERROR_UNSUPPORTED;
  return variant->pipeline;
}

static void
tileEmulationDestroy(GPUTilePipeline *pipeline) {
  GPUTileEmulation *emulated;
  GPUTileVariant   *variant;

  if (!(emulated = pipeline->emulated))
    return;

  while ((variant = emulated->variants)) {
    emulated->variants = variant->next;
    GPUDestroyComputePipeline(variant->pipeline);
    GPUDestroyShaderLibrary(variant->library);
    free(variant);
  }

  GPUDestroyPipelineLayout(emulated->layout);
  tileLockFree(emulated->lock);
  free(emulated->entryPoint);
  free(emulated->source);
  free(emulated);
  pipeline->emulated = NULL;
}

/* a tile pipeline as compute kernels: the layout's groups, empty ones up to
 * the imageblock's (the lowest group past them the module leaves), the
 * imageblock's; the default tile's kernel compiled here, others when used */
static GPUResult
tileEmulationCreate(GPUDevice                       *device,
                    const GPUTilePipelineCreateInfo *info,
                    GPUTilePipeline                 *pipeline) {
  GPUBindGroupLayout          *groups[GPU_ENCODER_MAX_BIND_GROUPS];
  GPUBindGroupLayout *const   *userGroups;
  GPUPipelineLayoutCreateInfo  layoutInfo;
  GPUDeviceCapabilities        caps;
  struct GPUTileDevice        *tileDevice;
  GPUTileEmulation            *emulated;
  GPUApi                      *api;
  GPUResult                    result;
  size_t                       length;
  uint32_t                     moduleGroups, userCount, limit, binding, blockGroup, maxThreads, i;

  api = pipeline->api;

  if (!(tileDevice = device->_tileDevice))
    return GPU_ERROR_UNSUPPORTED;

  if ((result = tileDeviceLayouts(device, tileDevice)) != GPU_OK
      || (result = GPUGetDeviceCapabilities(device, &caps)) != GPU_OK)
    return result;

  if (!(emulated = calloc(1, sizeof(*emulated))))
    return GPU_ERROR_OUT_OF_MEMORY;

  pipeline->emulated  = emulated;
  emulated->group     = UINT32_MAX;
  emulated->library   = shaderLibraryForLayout(info->library, info->layout);
  length              = strlen(info->entryPoint) + 1u;

  if (!(emulated->lock = tileLockNew()) || !(emulated->entryPoint = malloc(length))) {
    tileEmulationDestroy(pipeline);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  memcpy(emulated->entryPoint, info->entryPoint, length);

  /* compiled with tile kernels' atom: its artifact kept for other tiles */
  if (!shaderLibraryTileGroups(emulated->library, &moduleGroups, &emulated->libraryGroup)
      || !(emulated->source = shaderLibraryTileSource(emulated->library))) {
    tileEmulationDestroy(pipeline);
    return GPU_ERROR_UNSUPPORTED;
  }

  userGroups = info->layout ? getPipelineLayoutGroups(info->layout, &userCount) : NULL;
  if (!info->layout)
    userCount = 0u;

  limit = caps.limits.maxBindGroups < GPU_ENCODER_MAX_BIND_GROUPS
            ? caps.limits.maxBindGroups : GPU_ENCODER_MAX_BIND_GROUPS;

  if (userCount > limit || (userCount && !userGroups)) {
    tileEmulationDestroy(pipeline);
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  for (i = 0u; i < userCount; i++)
    groups[i] = userGroups[i];

  emulated->groupCount = userCount;

  if (shaderEntryImageblock(emulated->library, info->entryPoint, &emulated->stride, &blockGroup, &binding)) {
    for (i = userCount; i < limit; i++) {
      if (!(moduleGroups & (1u << i)) && i != api->tile.pushConstantGroup)
        break;
    }

    /* the contract's binding; no group left past the layout's */
    if (binding != 0u || i >= limit) {
      tileEmulationDestroy(pipeline);
      return GPU_ERROR_UNSUPPORTED;
    }

    emulated->group = i;

    for (i = userCount; i < emulated->group; i++)
      groups[i] = tileDevice->emptyLayout;

    groups[emulated->group] = tileDevice->blockLayout;
  }

  memset(&layoutInfo, 0, sizeof(layoutInfo));
  layoutInfo.label                = "gpu tile kernel";
  layoutInfo.ppBindGroupLayouts   = groups;
  layoutInfo.bindGroupLayoutCount = emulated->group != UINT32_MAX ? emulated->group + 1u : userCount;

  if (info->layout)
    getPipelineLayoutPushConstants(info->layout, &layoutInfo.pushConstantSizeBytes, &layoutInfo.pushConstantStages);

  if (layoutInfo.pushConstantSizeBytes)
    layoutInfo.pushConstantStages = GPU_SHADER_STAGE_COMPUTE_BIT;

  if ((result = GPUCreatePipelineLayout(device, &layoutInfo, &emulated->layout)) != GPU_OK) {
    tileEmulationDestroy(pipeline);
    return result;
  }

  maxThreads = api->tile.maxThreads ? api->tile.maxThreads(device) : GPU_TILE_MAX_THREADS;

  pipeline->properties.maxThreadsPerThreadgroup       = maxThreads < GPU_TILE_MAX_THREADS ? maxThreads : GPU_TILE_MAX_THREADS;
  pipeline->properties.imageblockSampleLength         = emulated->stride;
  pipeline->properties.threadgroupSizeMatchesTileSize = info->threadgroupSizeMatchesTileSize;
  pipeline->nonSquareDispatch                         = true;

  /* the default tile, a thread a pixel: compiled now */
  if (GPU_TILE_DEFAULT_SIZE * GPU_TILE_DEFAULT_SIZE <= pipeline->properties.maxThreadsPerThreadgroup
      && !tileVariant(pipeline, GPU_TILE_DEFAULT_SIZE, GPU_TILE_DEFAULT_SIZE,
                      GPU_TILE_DEFAULT_SIZE, GPU_TILE_DEFAULT_SIZE, &result)) {
    tileEmulationDestroy(pipeline);
    return result;
  }

  return GPU_OK;
}

/* a depth-stencil attachment's aspects */
static bool
tileFormatDepth(GPUFormat format) {
  return format != GPU_FORMAT_STENCIL8;
}

static bool
tileFormatStencil(GPUFormat format) {
  return format == GPU_FORMAT_STENCIL8
         || format == GPU_FORMAT_DEPTH24_UNORM_STENCIL8
         || format == GPU_FORMAT_DEPTH32_FLOAT_STENCIL8;
}

static GPUTileBlock*
tileTakeBlock(GPUCommandBuffer  *cmdb,
              const GPUTilePass *tilePass,
              uint32_t           sampleLength,
              uint32_t           samples,
              bool              *outReused);

GPU_HIDE
GPUTilePass*
tilePassBegin(GPUCommandBuffer              *cmdb,
              const GPURenderPassCreateInfo *info,
              const GPUTileRenderPassEXT    *tile) {
  const GPUShadingRateAttachmentEXT          *shadingRate;
  const GPURasterizationRateMapRenderPassEXT *rateMap;
  const GPUTextureView                       *view;
  struct GPUTileDevice                       *tileDevice;
  GPURenderPassDepthStencilAttachment        *depthStencil;
  GPUChainedStruct                          **chain;
  GPUTilePass                                *tilePass;
  GPUDevice                                  *device;
  uint32_t                                    i;
  bool                                        reused;

  device = cmdb->_queue->_device;

  if (!(tileDevice = device->_tileDevice) || !renderPassVRSExtensions(info, &shadingRate, &rateMap))
    return NULL;

  tileLock(tileDevice->lock);
  if ((tilePass = tileDevice->passes))
    tileDevice->passes = tilePass->next;
  tileUnlock(tileDevice->lock);

  if (!tilePass && !(tilePass = malloc(sizeof(*tilePass))))
    return NULL;

  tilePass->next    = NULL;
  tilePass->compute = NULL;
  tilePass->block   = NULL;
  tilePass->info    = *info;
  chain             = (GPUChainedStruct **)&tilePass->info.chain.pNext;
  *chain            = NULL;

  if (shadingRate) {
    tilePass->shadingRate            = *shadingRate;
    tilePass->shadingRate.chain.pNext = NULL;
    *chain                           = &tilePass->shadingRate.chain;
    chain                            = (GPUChainedStruct **)&tilePass->shadingRate.chain.pNext;
  }

  if (rateMap) {
    tilePass->rateMap            = *rateMap;
    tilePass->rateMap.chain.pNext = NULL;
    *chain                       = &tilePass->rateMap.chain;
  }

  if (info->timestampWrites) {
    tilePass->timestamps           = *info->timestampWrites;
    tilePass->info.timestampWrites = &tilePass->timestamps;
  }

  /* every segment stores what the next loads; the caller's resolves in each */
  view = NULL;

  for (i = 0u; i < info->colorAttachmentCount; i++) {
    tilePass->colors[i] = info->pColorAttachments[i];

    if (!(tilePass->colors[i].view->_texture->usage & GPU_TEXTURE_USAGE_TRANSIENT_ATTACHMENT))
      tilePass->colors[i].storeOp = GPU_STORE_OP_STORE;

    if (!view)
      view = tilePass->colors[i].view;
  }

  tilePass->info.pColorAttachments = tilePass->colors;

  if (info->pDepthStencilAttachment) {
    depthStencil  = &tilePass->depthStencil;
    *depthStencil = *info->pDepthStencilAttachment;

    if (!(depthStencil->view->_texture->usage & GPU_TEXTURE_USAGE_TRANSIENT_ATTACHMENT)) {
      if (tileFormatDepth(depthStencil->view->format))
        depthStencil->depthStoreOp = GPU_STORE_OP_STORE;
      if (tileFormatStencil(depthStencil->view->format))
        depthStencil->stencilStoreOp = GPU_STORE_OP_STORE;
    }

    tilePass->info.pDepthStencilAttachment = depthStencil;

    if (!view)
      view = depthStencil->view;
  }

  tilePass->width      = view ? view->_texture->width >> view->baseMipLevel : 0u;
  tilePass->height     = view ? view->_texture->height >> view->baseMipLevel : 0u;
  tilePass->width      = tilePass->width ? tilePass->width : 1u;
  tilePass->height     = tilePass->height ? tilePass->height : 1u;
  tilePass->tileWidth  = tile->tileWidth ? tile->tileWidth : GPU_TILE_DEFAULT_SIZE;
  tilePass->tileHeight = tile->tileHeight ? tile->tileHeight : GPU_TILE_DEFAULT_SIZE;

  /* the imageblock its fragments and tile kernels share (pipelines bound with
   * it need no more than its storage, at its samples), taken before the pass
   * begins: one an earlier pass of the command buffer used is ordered there */
  if (tile->imageblockSampleLength) {
    if (!(tilePass->block = tileTakeBlock(cmdb, tilePass, tile->imageblockSampleLength,
                                          view ? view->_texture->sampleCount : 1u, &reused))) {
      tilePassRelease(device, tilePass);
      return NULL;
    }

    if (reused)
      deviceApi(device)->tile.barrier(cmdb, GPU_TILE_BARRIER_PASS_TO_PASS);
  }

  return tilePass;
}

GPU_HIDE
void
tilePassBegun(GPUTilePass *tilePass) {
  GPURenderPassDepthStencilAttachment *depthStencil;
  uint32_t                             i;

  /* later segments load what earlier ones stored; nothing clears again */
  for (i = 0u; i < tilePass->info.colorAttachmentCount; i++) {
    if (!(tilePass->colors[i].view->_texture->usage & GPU_TEXTURE_USAGE_TRANSIENT_ATTACHMENT))
      tilePass->colors[i].loadOp = GPU_LOAD_OP_LOAD;
  }

  if (tilePass->info.pDepthStencilAttachment) {
    depthStencil = &tilePass->depthStencil;

    if (!(depthStencil->view->_texture->usage & GPU_TEXTURE_USAGE_TRANSIENT_ATTACHMENT)) {
      if (tileFormatDepth(depthStencil->view->format))
        depthStencil->depthLoadOp = GPU_LOAD_OP_LOAD;
      if (tileFormatStencil(depthStencil->view->format))
        depthStencil->stencilLoadOp = GPU_LOAD_OP_LOAD;
    }
  }
}

GPU_HIDE
void
tilePassRelease(GPUDevice *device, GPUTilePass *tilePass) {
  struct GPUTileDevice *tileDevice;

  if (!tilePass)
    return;

  if (!(tileDevice = device->_tileDevice)) {
    free(tilePass);
    return;
  }

  tileLock(tileDevice->lock);
  tilePass->next     = tileDevice->passes;
  tileDevice->passes = tilePass;
  tileUnlock(tileDevice->lock);
}

/* a pass's imageblock buffer: one its command buffer holds already, with the
 * same header (its passes run in order; *outReused), else the device's, else
 * a new one; the header written by the queue before the command buffer runs */
static GPUTileBlock*
tileTakeBlock(GPUCommandBuffer  *cmdb,
              const GPUTilePass *tilePass,
              uint32_t           sampleLength,
              uint32_t           samples,
              bool              *outReused) {
  GPUBufferCreateInfo     bufferInfo;
  GPUBindGroupCreateInfo  groupInfo;
  GPUBindGroupEntry       entry;
  struct GPUTileDevice   *tileDevice;
  GPUDevice              *device;
  GPUTileBlock           *block, **link;
  uint64_t                size;
  uint32_t                header[4], pitch, rows, record;

  device     = cmdb->_queue->_device;
  tileDevice = device->_tileDevice;
  pitch      = (tilePass->width + tilePass->tileWidth - 1u) / tilePass->tileWidth * tilePass->tileWidth;
  rows       = (tilePass->height + tilePass->tileHeight - 1u) / tilePass->tileHeight * tilePass->tileHeight;
  record     = (sampleLength + 3u) & ~3u;
  size       = GPU_TILE_HEADER_BYTES + (uint64_t)pitch * rows * samples * record;
  *outReused = false;

  if (tileDeviceLayouts(device, tileDevice) != GPU_OK)
    return NULL;

  for (block = cmdb->_tileBlocks; block; block = block->next) {
    if (block->size >= size && block->pitch == pitch && block->samples == samples) {
      *outReused = true;
      return block;
    }
  }

  tileLock(tileDevice->lock);

  for (link = &tileDevice->blocks; (block = *link); link = &block->next) {
    if (block->size >= size) {
      *link = block->next;
      break;
    }
  }

  tileUnlock(tileDevice->lock);

  if (!block) {
    if (!(block = calloc(1, sizeof(*block))))
      return NULL;

    memset(&bufferInfo, 0, sizeof(bufferInfo));
    bufferInfo.label     = "gpu tile imageblock";
    bufferInfo.sizeBytes = (size + GPU_TILE_BLOCK_ALIGN - 1u) & ~(uint64_t)(GPU_TILE_BLOCK_ALIGN - 1u);
    bufferInfo.usage     = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST;

    memset(&entry, 0, sizeof(entry));
    entry.buffer.size = bufferInfo.sizeBytes;
    entry.bindingType = GPU_BINDING_STORAGE_BUFFER;

    memset(&groupInfo, 0, sizeof(groupInfo));
    groupInfo.label      = "gpu tile imageblock";
    groupInfo.layout     = tileDevice->blockLayout;
    groupInfo.pEntries   = &entry;
    groupInfo.entryCount = 1u;

    if (GPUCreateBuffer(device, &bufferInfo, &block->buffer) != GPU_OK
        || !(entry.buffer.buffer = block->buffer)
        || GPUCreateBindGroup(device, &groupInfo, &block->group) != GPU_OK) {
      GPUDestroyBuffer(block->buffer);
      free(block);
      return NULL;
    }

    block->size = bufferInfo.sizeBytes;
  }

  if (block->pitch != pitch || block->samples != samples) {
    header[0] = pitch;
    header[1] = samples;
    header[2] = 0u;
    header[3] = 0u;

    if (GPUQueueWriteBuffer(cmdb->_queue, block->buffer, 0u, header, sizeof(header)) != GPU_OK) {
      tileLock(tileDevice->lock);
      block->next        = tileDevice->blocks;
      tileDevice->blocks = block;
      tileUnlock(tileDevice->lock);
      return NULL;
    }

    block->pitch   = pitch;
    block->samples = samples;
  }

  block->next       = cmdb->_tileBlocks;
  cmdb->_tileBlocks = block;
  return block;
}

GPU_HIDE
void
tileReleaseBlocks(GPUCommandBuffer *cmdb) {
  struct GPUTileDevice *tileDevice;
  GPUTileBlock         *first, *last;
  GPUDevice            *device;

  first             = cmdb->_tileBlocks;
  cmdb->_tileBlocks = NULL;
  device            = cmdb->_queue ? cmdb->_queue->_device : NULL;

  if (!first || !device || !(tileDevice = device->_tileDevice))
    return;

  for (last = first; last->next; last = last->next) {}

  tileLock(tileDevice->lock);
  last->next         = tileDevice->blocks;
  tileDevice->blocks = first;
  tileUnlock(tileDevice->lock);
}

/* tile work between rendering: the pass's rendering suspended (its
 * attachments stored) for a compute pass, kept till rendering resumes */
static GPUResult
tileDispatchEmulated(GPURenderPassEncoder *pass, uint32_t width, uint32_t height) {
  GPUComputePassEncoder *compute;
  GPUComputePipeline    *kernel;
  GPUTileEmulation      *emulated;
  GPUTilePipeline       *pipeline;
  GPUTilePass           *tilePass;
  GPUCommandBuffer      *cmdb;
  GPUApi                *api;
  GPUResult              result;
  uint32_t               i;

  api      = pass->_api;
  cmdb     = pass->_cmdb;
  tilePass = pass->_tilePass;
  pipeline = pass->_tilePipeline;

  if (!tilePass || !pipeline || !(emulated = pipeline->emulated))
    return GPU_ERROR_INVALID_ARGUMENT;

  /* a query counts in one native pass: tile work would split it */
  if (pass->_occlusionQueryActive)
    return GPU_ERROR_UNSUPPORTED;

  if (!(kernel = tileVariant(pipeline, tilePass->tileWidth, tilePass->tileHeight, width, height, &result)))
    return result;

  /* the pass's imageblock, taken at its begin (a pipeline with one asks for storage) */
  if (emulated->group != UINT32_MAX && !tilePass->block)
    return GPU_ERROR_INVALID_ARGUMENT;

  if (!pass->_tileSuspended) {
    api->tile.suspendRender(pass);
    cmdb->_activeEncoder = false;
    api->tile.barrier(cmdb, GPU_TILE_BARRIER_RENDER_TO_COMPUTE);
    pass->_tileSuspended = true;

    if (!(tilePass->compute = GPUBeginComputePass(cmdb, NULL))) {
      tilePassResume(pass);
      return GPU_ERROR_BACKEND_FAILURE;
    }
  } else {
    api->tile.barrier(cmdb, GPU_TILE_BARRIER_COMPUTE_TO_COMPUTE);
  }

  compute = tilePass->compute;
  GPUBindComputePipeline(compute, kernel);

  /* the caller's groups the kernel reads (a backend's layout may leave the
   * others out), empty ones up to the imageblock's */
  for (i = 0u; i < emulated->groupCount; i++) {
    if (pass->_tileBoundGroupMask & kernel->_requiredBindGroupMask & (1u << i))
      GPUBindComputeGroup(compute, i, pass->_boundGroups[i],
                          pass->_boundDynamicOffsetCounts[i], pass->_boundDynamicOffsets[i]);
  }

  if (emulated->group != UINT32_MAX) {
    for (; i < emulated->group; i++)
      GPUBindComputeGroup(compute, i, pass->_device->_tileDevice->emptyGroup, 0u, NULL);

    GPUBindComputeGroup(compute, emulated->group, tilePass->block->group, 0u, NULL);
  }

  if (pipeline->pushConstantSize)
    GPUSetComputePushConstants(compute, 0u, pipeline->pushConstantSize, pass->_pushConstants);

  GPUDispatch(compute,
              (tilePass->width + tilePass->tileWidth - 1u) / tilePass->tileWidth,
              (tilePass->height + tilePass->tileHeight - 1u) / tilePass->tileHeight,
              1u);
  return GPU_OK;
}

GPU_HIDE
bool
tilePassResume(GPURenderPassEncoder *pass) {
  GPUTilePass *tilePass;
  GPUApi      *api;

  tilePass = pass->_tilePass;
  api      = pass->_api;

  GPUEndComputePass(tilePass->compute);
  tilePass->compute = NULL;
  api->tile.barrier(pass->_cmdb, GPU_TILE_BARRIER_COMPUTE_TO_RENDER);
  pass->_cmdb->_activeEncoder = true;

  if (api->tile.resumeRender(pass, &tilePass->info) != GPU_OK) {
    /* stays suspended: render commands skip, the end only finishes */
    deviceRecordValidationError(pass->_device, "render pass could not resume after tile work");
    return false;
  }

  pass->_tileSuspended = false;
  return true;
}

GPU_HIDE
void
tilePassEnd(GPURenderPassEncoder *pass) {
  GPUTilePass *tilePass;

  tilePass = pass->_tilePass;

  if (pass->_tileSuspended) {
    GPUEndComputePass(tilePass->compute);
    tilePass->compute    = NULL;
    pass->_tileSuspended = false;
    pass->_api->tile.endSuspended(pass);
  } else {
    pass->_api->rce.endEncoding(pass);
  }

  pass->_tilePass     = NULL;
  pass->_tilePipeline = NULL;
  tilePassRelease(pass->_device, tilePass);
}

static GPUResult
setPartialTilePushConstants(GPURenderPassEncoder *pass,
                           uint32_t              offset,
                           uint32_t              sizeBytes,
                           const void           *data) {
  uint8_t   previous[4096];
  GPUResult result;

  memcpy(previous, pass->_pushConstants + offset, sizeBytes);
  memcpy(pass->_pushConstants + offset, data, sizeBytes);
  result = pass->_api->tile.pushConstants(pass, pass->_pushConstants,
                                         pass->_pushConstantSizeBytes);
  if (result != GPU_OK)
    memcpy(pass->_pushConstants + offset, previous, sizeBytes);
  return result;
}

GPU_HIDE
void
tileRenderDestroy(GPUTileRender *render) {
  if (!render)
    return;

  GPUDestroyPipelineLayout(render->layout);
  GPUDestroyShaderLibrary(render->library);
  free(render);
}

/* a render pipeline whose fragment has an emulated imageblock: the buffer in
 * the lowest group past the layout's the module leaves (empty groups between),
 * the library compiled again for the pipeline's samples or another group than
 * its own compile's (one sample, the lowest group it leaves) */
GPU_HIDE
GPUResult
tileRenderCreate(GPUDevice           *device,
                 GPUShaderLibrary    *library,
                 GPUPipelineLayout   *layout,
                 const char *const   *entries,
                 uint32_t             entryCount,
                 uint32_t             sampleCount,
                 GPUTileRender      **outRender) {
  GPUBindGroupLayout          *groups[GPU_ENCODER_MAX_BIND_GROUPS];
  GPUBindGroupLayout *const   *userGroups;
  GPUPipelineLayoutCreateInfo  layoutInfo;
  GPUDeviceCapabilities        caps;
  struct GPUTileDevice        *tileDevice;
  GPUTileRender               *render;
  GPUApi                      *api;
  GPUResult                    result;
  char                         atom[USL_CAPABILITY_ATOM_TEXT_MAX];
  uint32_t                     stride, blockGroup, binding, moduleGroups, libraryGroup, userCount, limit, i;

  *outRender = NULL;

  if (!(api = deviceApi(device)) || !api->tile.emulated
      || !shaderEntryImageblock(library, entries[entryCount - 1u], &stride, &blockGroup, &binding))
    return GPU_OK;

  if (!(tileDevice = device->_tileDevice) || binding != 0u
      || !shaderLibraryTileGroups(library, &moduleGroups, &libraryGroup))
    return GPU_ERROR_UNSUPPORTED;

  if ((result = tileDeviceLayouts(device, tileDevice)) != GPU_OK
      || (result = GPUGetDeviceCapabilities(device, &caps)) != GPU_OK)
    return result;

  userGroups = getPipelineLayoutGroups(layout, &userCount);
  limit      = caps.limits.maxBindGroups < GPU_ENCODER_MAX_BIND_GROUPS
                 ? caps.limits.maxBindGroups : GPU_ENCODER_MAX_BIND_GROUPS;

  if (userCount > limit || (userCount && !userGroups))
    return GPU_ERROR_INVALID_ARGUMENT;

  for (i = 0u; i < userCount; i++)
    groups[i] = userGroups[i];

  for (; i < limit; i++) {
    if (!(moduleGroups & (1u << i)) && i != api->tile.pushConstantGroup)
      break;
  }

  /* no group left past the layout's */
  if (i >= limit)
    return GPU_ERROR_UNSUPPORTED;

  if (!(render = calloc(1, sizeof(*render))))
    return GPU_ERROR_OUT_OF_MEMORY;

  render->groupCount = userCount;
  render->group      = i;
  render->stride     = stride;

  for (i = userCount; i < render->group; i++)
    groups[i] = tileDevice->emptyLayout;

  groups[render->group] = tileDevice->blockLayout;

  if (sampleCount != 1u || render->group != libraryGroup) {
    if (snprintf(atom, sizeof(atom), USL_IMAGEBLOCK_ATOM_PREFIX "%ux%us%ug%u", (unsigned)GPU_TILE_DEFAULT_SIZE,
                 (unsigned)GPU_TILE_DEFAULT_SIZE, (unsigned)sampleCount, (unsigned)render->group) >= (int)sizeof(atom)
        || (result = shaderLibraryTileCompile(library, entries, entryCount, atom, &render->library)) != GPU_OK) {
      tileRenderDestroy(render);
      return result != GPU_OK ? result : GPU_ERROR_UNSUPPORTED;
    }
  }

  /* the caller's push constants as they are: its groups' bindings carry over */
  memset(&layoutInfo, 0, sizeof(layoutInfo));
  layoutInfo.label                = "gpu imageblock fragments";
  layoutInfo.ppBindGroupLayouts   = groups;
  layoutInfo.bindGroupLayoutCount = render->group + 1u;
  getPipelineLayoutPushConstants(layout, &layoutInfo.pushConstantSizeBytes, &layoutInfo.pushConstantStages);

  if ((result = GPUCreatePipelineLayout(device, &layoutInfo, &render->layout)) != GPU_OK) {
    tileRenderDestroy(render);
    return result;
  }

  *outRender = render;
  return GPU_OK;
}

GPU_HIDE
bool
tileRenderReady(const GPURenderPassEncoder *pass) {
  return pass->_tilePass && pass->_tilePass->block && pass->_api->descriptor.bindRenderGroup;
}

/* after the pipeline: empty groups up to the imageblock's, the pass's buffer */
GPU_HIDE
void
tileRenderBind(GPURenderPassEncoder *pass, const GPUTileRender *render) {
  GPUBindRenderGroupFn bind;
  GPUBindGroup        *empty;
  uint32_t             i;

  bind  = pass->_api->descriptor.bindRenderGroup;
  empty = pass->_device->_tileDevice->emptyGroup;

  for (i = render->groupCount; i < render->group; i++)
    bind(pass, render->layout, i, empty, 0u, NULL);

  bind(pass, render->layout, render->group, pass->_tilePass->block->group, 0u, NULL);
}

GPU_HIDE
bool
tileRenderPassExtension(const GPURenderPassCreateInfo *info,
                        const GPUDevice              *device,
                        const GPUTileRenderPassEXT   **outTile) {
  const GPUChainedStruct     *chain;
  const GPUTileRenderPassEXT *tile;

  *outTile = NULL;
  if (!info)
    return false;

  for (chain = info->chain.pNext; chain; chain = chain->pNext) {
    if (chain->sType != GPU_STRUCTURE_TYPE_TILE_RENDER_PASS_EXT)
      continue;

    tile = (const GPUTileRenderPassEXT *)chain;
    if (*outTile || (chain->structSize && chain->structSize < sizeof(*tile))
        || (!GPUIsFeatureEnabled(device, GPU_FEATURE_TILE_SHADERS)
            && !GPUIsFeatureEnabled(device, GPU_FEATURE_IMAGEBLOCKS))
        || ((tile->tileWidth == 0u) != (tile->tileHeight == 0u))
        || (tile->tileWidth && tile->tileWidth != 16u && tile->tileWidth != 32u)
        || (tile->tileHeight && tile->tileHeight != 16u && tile->tileHeight != 32u)
        || (tile->tileWidth == 16u && tile->tileHeight == 32u)
        || (tile->threadgroupMemoryLength & 15u)) {
      return false;
    }

    if (tile->imageblockSampleLength
        && !GPUIsFeatureEnabled(device, GPU_FEATURE_IMAGEBLOCKS))
      return false;

    *outTile = tile;
  }

  return true;
}

static GPUResult
createTilePipelineOnce(GPUDevice                       *device,
                       const GPUTilePipelineCreateInfo *info,
                       GPUTilePipeline               **outPipeline);

/* a failure is reported once, naming it (api/pipeline_report.c) */
GPU_EXPORT
GPUResult
GPUCreateTilePipeline(GPUDevice                       *device,
                      const GPUTilePipelineCreateInfo *info,
                      GPUTilePipeline               **outPipeline) {
  static const char *const stages[1] = {"tile"};
  GPUResult                result;

  pipelineDriverMessage(NULL);

  if ((result = createTilePipelineOnce(device, info, outPipeline)) != GPU_OK && device && info)
    pipelineFailed(device, result, "tile pipeline", info->label, info->library, stages, &info->entryPoint, 1u);
  else if (result == GPU_OK)
    deviceCountEmulations(device, shaderEntriesEmulations(info->library, &info->entryPoint, 1u));

  return result;
}

static GPUResult
createTilePipelineOnce(GPUDevice                       *device,
                       const GPUTilePipelineCreateInfo *info,
                       GPUTilePipeline               **outPipeline) {
  GPUShaderReflection        reflection;
  GPUFormatCapabilities      caps;
  GPUApi                    *api;
  GPUTilePipeline           *pipeline;
  GPUShaderStageFlags        stage;
  GPUResult                  result;
  uint32_t                   samples;
  uint32_t                   executionFlags;
  uint32_t                   requiredGroups = 0u;
  uint32_t                   i;

  if (!outPipeline)
    return GPU_ERROR_INVALID_ARGUMENT;

  *outPipeline = NULL;
  if (!device || !info || !info->library || !info->entryPoint
      || info->library->_device != device || info->chain.pNext
      || (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
          && info->chain.sType != GPU_STRUCTURE_TYPE_TILE_PIPELINE_CREATE_INFO)
      || (info->chain.structSize && info->chain.structSize < sizeof(*info))
      || (info->layout && info->layout->_device != device)
      || info->colorAttachmentCount > GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS
      || (info->colorAttachmentCount && !info->pColorFormats))
    return GPU_ERROR_INVALID_ARGUMENT;

  api = deviceApi(device);
  if (!GPUIsFeatureEnabled(device, GPU_FEATURE_TILE_SHADERS)
      || !api || !(api->tile.createPipeline || api->tile.emulated)
      || shaderEntryRefused(info->library, info->entryPoint))
    return GPU_ERROR_UNSUPPORTED;

  /* emulated: tile kernels alone, no fragment tile functions */
  if (!shaderEntryView(info->library, info->entryPoint, &stage, &reflection, &executionFlags)
      || (stage != GPU_SHADER_STAGE_FRAGMENT_BIT
          && (stage != GPU_SHADER_STAGE_COMPUTE_BIT
              || !(executionFlags & GPUShaderEntryExecutionTileBit)))
      || (api->tile.emulated && stage != GPU_SHADER_STAGE_COMPUTE_BIT))
    return GPU_ERROR_UNSUPPORTED;

  if ((reflection.resourceCount || reflection.pushConstantSizeBytes) && !info->layout)
    return GPU_ERROR_INVALID_ARGUMENT;

  if (reflection.pushConstantSizeBytes > sizeof(((GPURenderPassEncoder *)0)->_pushConstants)
      || (reflection.pushConstantSizeBytes & 3u))
    return GPU_ERROR_UNSUPPORTED;

  if (info->layout
      && !pipelineLayoutMatchesShaderEntries(info->layout,
                                             info->library,
                                             &info->entryPoint,
                                             1u,
                                             stage,
                                             &requiredGroups))
    return GPU_ERROR_INVALID_ARGUMENT;

  if (shaderFramebufferFetchMask(info->library, info->entryPoint)
      >> info->colorAttachmentCount)
    return GPU_ERROR_INVALID_ARGUMENT;

  samples = info->sampleCount ? info->sampleCount : 1u;
  if (samples != 1u && samples != 2u && samples != 4u && samples != 8u)
    return GPU_ERROR_INVALID_ARGUMENT;

  for (i = 0u; i < info->colorAttachmentCount; i++) {
    result = GPUGetFormatCapabilities(device->adapter, info->pColorFormats[i], &caps);
    if (result != GPU_OK)
      return result;

    if (!caps.colorAttachment || !(caps.supportedSampleCounts & samples))
      return GPU_ERROR_UNSUPPORTED;
  }

  if (!(pipeline = calloc(1, sizeof(*pipeline))))
    return GPU_ERROR_OUT_OF_MEMORY;

  pipeline->api         = api;
  pipeline->device      = device;
  pipeline->colorCount  = info->colorAttachmentCount;
  pipeline->sampleCount = samples;
  pipeline->layout      = info->layout;
  pipeline->sourceStage = stage;
  pipeline->requiredGroupMask = requiredGroups;
  pipeline->pushConstantSize  = reflection.pushConstantSizeBytes;
  if (pipeline->colorCount)
    memcpy(pipeline->colorFormats, info->pColorFormats,
           pipeline->colorCount * sizeof(*pipeline->colorFormats));

  result = api->tile.emulated
             ? tileEmulationCreate(device, info, pipeline)
             : api->tile.createPipeline(device, info, pipeline);
  if (result != GPU_OK) {
    free(pipeline);
    return result;
  }

  *outPipeline = pipeline;
  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroyTilePipeline(GPUTilePipeline *pipeline) {
  if (!pipeline)
    return;

  if (pipeline->emulated)
    tileEmulationDestroy(pipeline);
  else
    pipeline->api->tile.destroyPipeline(pipeline);
  free(pipeline);
}

GPU_EXPORT
GPUResult
GPUGetTilePipelineProperties(const GPUTilePipeline     *pipeline,
                             GPUTilePipelineProperties *outProperties) {
  if (!pipeline || !outProperties)
    return GPU_ERROR_INVALID_ARGUMENT;

  *outProperties = pipeline->properties;
  return GPU_OK;
}

GPU_EXPORT
GPUResult
GPUGetRenderPassTileSize(const GPURenderPassEncoder *pass,
                         uint32_t                   *outWidth,
                         uint32_t                   *outHeight) {
  if (!pass || pass->_ended || !outWidth || !outHeight)
    return GPU_ERROR_INVALID_ARGUMENT;

  *outWidth  = 0u;
  *outHeight = 0u;
  if (!pass->_tileConfigured)
    return GPU_ERROR_UNSUPPORTED;

  /* emulated: the pass's tiles, 16x16 unless it named others */
  if (pass->_tilePass) {
    *outWidth  = pass->_tilePass->tileWidth;
    *outHeight = pass->_tilePass->tileHeight;
    return GPU_OK;
  }

  if (!pass->_api->tile.getSize)
    return GPU_ERROR_UNSUPPORTED;

  pass->_api->tile.getSize(pass, outWidth, outHeight);
  return *outWidth && *outHeight ? GPU_OK : GPU_ERROR_BACKEND_FAILURE;
}

GPU_EXPORT
GPUResult
GPUBindTilePipeline(GPURenderPassEncoder *pass, GPUTilePipeline *pipeline) {
  GPUResult result;
  uint32_t  width;
  uint32_t  height;
  uint32_t  i;

  if (!pass || pass->_ended || !pipeline || pipeline->device != pass->_device)
    return GPU_ERROR_INVALID_ARGUMENT;

  if (!pass->_tileConfigured
      || !(pass->_tilePass ? pipeline->emulated != NULL : pass->_api->tile.bindPipeline != NULL))
    return GPU_ERROR_UNSUPPORTED;

  if (pipeline->colorCount != pass->_colorAttachmentCount
      || pipeline->properties.imageblockSampleLength > pass->_tileImageblockSampleLength)
    return GPU_ERROR_INVALID_ARGUMENT;

  for (i = 0u; i < pipeline->colorCount; i++) {
    if (pipeline->colorFormats[i] != pass->_colorAttachmentFormats[i]
        || pipeline->sampleCount != pass->_colorAttachmentSampleCounts[i])
      return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (pass->_depthStencilSampleCount
      && pipeline->sampleCount != pass->_depthStencilSampleCount)
    return GPU_ERROR_INVALID_ARGUMENT;

  result = GPUGetRenderPassTileSize(pass, &width, &height);
  if (result != GPU_OK)
    return result;

  /* emulated: bound by the dispatches it makes */
  result = pass->_tilePass ? GPU_OK : pass->_api->tile.bindPipeline(pass, pipeline);
  if (result != GPU_OK)
    return result;

  pass->_tilePipeline = pipeline;

  /* ordinary rendering sees a layout change on the next explicit rebind. */
  pass->_pipelineLayout = NULL;
  pass->_tileLayout = pipeline->layout;
  memset(pass->_boundGroups, 0, sizeof(pass->_boundGroups));
  memset(pass->_boundGroupLayouts, 0, sizeof(pass->_boundGroupLayouts));
  memset(pass->_boundDynamicOffsetCounts, 0, sizeof(pass->_boundDynamicOffsetCounts));
  pass->_tileBoundGroupMask    = 0u;
  pass->_tileSourceStage       = pipeline->sourceStage;
  pass->_requiredBindGroupMask = pipeline->requiredGroupMask;
  pass->_pushConstantSizeBytes = pipeline->pushConstantSize;
  pass->_pushConstantsEmitted  = false;
  if (pipeline->pushConstantSize)
    memset(pass->_pushConstants, 0, pipeline->pushConstantSize);

  pass->_tileWidth       = width;
  pass->_tileHeight      = height;
  pass->_tileMaxThreads  = pipeline->properties.maxThreadsPerThreadgroup;
  pass->_tileMatchesSize = pipeline->properties.threadgroupSizeMatchesTileSize;
  pass->_tileNonSquare   = pipeline->nonSquareDispatch;
  pass->_hasTilePipeline = true;
  pass->_hasPipeline     = false;
  pass->_pipeline        = NULL;
  return GPU_OK;
}

GPU_EXPORT
GPUResult
GPUBindTileGroup(GPURenderPassEncoder *pass,
                 uint32_t              groupIndex,
                 GPUBindGroup         *group,
                 uint32_t              dynamicOffsetCount,
                 const uint32_t       *pDynamicOffsets) {
  GPUResult result;

  if (!pass || pass->_ended || !pass->_hasTilePipeline || !pass->_tileLayout
      || !group || groupIndex >= GPU_ENCODER_MAX_BIND_GROUPS
      || bindGroupGetDevice(group) != pass->_device
      || !validateBindGroupDynamicOffsets(pass->_tileLayout, groupIndex, group,
                                          dynamicOffsetCount, pDynamicOffsets))
    return GPU_ERROR_INVALID_ARGUMENT;

  frameStatsRecordBindRequest(pass->_stats);
  if (bindGroupShadowMatches(pass->_boundGroups[groupIndex],
                             pass->_boundDynamicOffsetCounts[groupIndex],
                             pass->_boundDynamicOffsets[groupIndex],
                             group, dynamicOffsetCount, pDynamicOffsets))
    return GPU_OK;

  /* emulated: the shadow is what its dispatches bind */
  if (pass->_tilePass && dynamicOffsetCount > GPU_ENCODER_DYNAMIC_OFFSET_SHADOW_CAPACITY)
    return GPU_ERROR_UNSUPPORTED;

  result = pass->_tilePass ? GPU_OK
                           : pass->_api->tile.bindGroup(pass, groupIndex, group,
                                                        dynamicOffsetCount, pDynamicOffsets);
  if (result != GPU_OK)
    return result;

  pass->_boundGroups[groupIndex]       = group;
  pass->_boundGroupLayouts[groupIndex] = bindGroupGetLayout(group);
  storeBindGroupShadow(&pass->_boundDynamicOffsetCounts[groupIndex],
                       pass->_boundDynamicOffsets[groupIndex],
                       dynamicOffsetCount, pDynamicOffsets);
  pass->_tileBoundGroupMask |= 1u << groupIndex;
  frameStatsRecordBindEmission(pass->_stats);
  return GPU_OK;
}

GPU_EXPORT
GPUResult
GPUSetTilePushConstants(GPURenderPassEncoder *pass,
                        uint32_t              offset,
                        uint32_t              sizeBytes,
                        const void           *data) {
  GPUResult result;

  if (!pass || pass->_ended || !pass->_hasTilePipeline
      || offset > pass->_pushConstantSizeBytes
      || sizeBytes > pass->_pushConstantSizeBytes - offset
      || ((offset | sizeBytes) & 3u) || (sizeBytes && !data))
    return GPU_ERROR_INVALID_ARGUMENT;

  if (!sizeBytes)
    return GPU_OK;

  frameStatsRecordStateRequest(pass->_stats);
  if (pass->_pushConstantsEmitted
      && memcmp(pass->_pushConstants + offset, data, sizeBytes) == 0)
    return GPU_OK;

  if (pass->_tilePass) {
    /* emulated: its dispatches push them */
    memcpy(pass->_pushConstants + offset, data, sizeBytes);
    result = GPU_OK;
  } else if (offset == 0u && sizeBytes == pass->_pushConstantSizeBytes) {
    result = pass->_api->tile.pushConstants(pass, data, sizeBytes);
    if (result == GPU_OK)
      memcpy(pass->_pushConstants, data, sizeBytes);
  } else {
    result = setPartialTilePushConstants(pass, offset, sizeBytes, data);
  }
  if (result != GPU_OK)
    return result;

  pass->_pushConstantsEmitted = true;
  frameStatsRecordStateEmission(pass->_stats);
  return GPU_OK;
}

GPU_EXPORT
GPUResult
GPUDispatchThreadsPerTile(GPURenderPassEncoder *pass,
                          uint32_t              width,
                          uint32_t              height) {
  if (!pass || pass->_ended || !pass->_hasTilePipeline || !width || !height
      || width > pass->_tileWidth || height > pass->_tileHeight
      || (uint64_t)width * height > pass->_tileMaxThreads
      || (pass->_tileMatchesSize
          && (width != pass->_tileWidth || height != pass->_tileHeight)))
    return GPU_ERROR_INVALID_ARGUMENT;

  if ((pass->_tileBoundGroupMask & pass->_requiredBindGroupMask) != pass->_requiredBindGroupMask
      || (pass->_pushConstantSizeBytes && !pass->_pushConstantsEmitted))
    return GPU_ERROR_INVALID_ARGUMENT;

  if (width != height && !pass->_tileNonSquare)
    return GPU_ERROR_UNSUPPORTED;

  if (pass->_tilePass)
    return tileDispatchEmulated(pass, width, height);

  pass->_api->tile.dispatch(pass, width, height);
  return GPU_OK;
}
