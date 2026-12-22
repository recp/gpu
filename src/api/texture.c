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

#include "../common.h"
#include "cmdqueue_internal.h"
#include "device_internal.h"
#include "pass/blit_internal.h"
#include "texture_internal.h"
#include "image_buffer_internal.h"
#include "buffer_internal.h"

#include <math.h>

static bool
isTextureDimensionValid(GPUTextureDimension dimension) {
  return dimension == GPU_TEXTURE_DIMENSION_1D
         || dimension == GPU_TEXTURE_DIMENSION_2D
         || dimension == GPU_TEXTURE_DIMENSION_3D;
}

static bool
isTextureViewTypeValid(GPUTextureViewType viewType) {
  return viewType == GPU_TEXTURE_VIEW_1D
         || viewType == GPU_TEXTURE_VIEW_1D_ARRAY
         || viewType == GPU_TEXTURE_VIEW_2D
         || viewType == GPU_TEXTURE_VIEW_2D_ARRAY
         || viewType == GPU_TEXTURE_VIEW_CUBE
         || viewType == GPU_TEXTURE_VIEW_CUBE_ARRAY
         || viewType == GPU_TEXTURE_VIEW_3D;
}

static bool
textureViewCompatible(const GPUTexture               *texture,
                      const GPUTextureViewCreateInfo *info) {
  switch (texture->dimension) {
    case GPU_TEXTURE_DIMENSION_1D:
      if (texture->depthOrLayers == 1u) {
        return info->viewType == GPU_TEXTURE_VIEW_1D
               && info->baseArrayLayer == 0u
               && info->arrayLayerCount == 1u;
      }

      return info->viewType == GPU_TEXTURE_VIEW_1D_ARRAY;

    case GPU_TEXTURE_DIMENSION_2D:
      if (info->viewType == GPU_TEXTURE_VIEW_2D) {
        return texture->depthOrLayers == 1u
               && info->baseArrayLayer == 0u
               && info->arrayLayerCount == 1u;
      }

      if (info->viewType == GPU_TEXTURE_VIEW_2D_ARRAY) {
        return texture->depthOrLayers > 1u;
      }

      if (info->viewType == GPU_TEXTURE_VIEW_CUBE
          || info->viewType == GPU_TEXTURE_VIEW_CUBE_ARRAY) {
        return texture->depthOrLayers >= 6u
               && texture->depthOrLayers % 6u == 0u;
      }

      return false;

    case GPU_TEXTURE_DIMENSION_3D:
      return info->viewType == GPU_TEXTURE_VIEW_3D
             && info->baseArrayLayer == 0u
             && info->arrayLayerCount == 1u;

    default:
      return false;
  }
}

static bool
textureViewRangeValid(const GPUTextureViewCreateInfo *info) {
  if (info->viewType == GPU_TEXTURE_VIEW_CUBE) {
    return info->baseArrayLayer == 0u && info->arrayLayerCount == 6u;
  }

  if (info->viewType == GPU_TEXTURE_VIEW_CUBE_ARRAY) {
    return info->baseArrayLayer % 6u == 0u
           && info->arrayLayerCount % 6u == 0u;
  }

  if (info->viewType == GPU_TEXTURE_VIEW_3D) {
    return info->baseArrayLayer == 0u && info->arrayLayerCount == 1u;
  }

  return true;
}

static bool
isSampleCountValid(uint32_t sampleCount) {
  return sampleCount == 0u || sampleCount == 1u || sampleCount == 2u
         || sampleCount == 4u || sampleCount == 8u;
}

static uint32_t
maxMipLevelCount(const GPUTextureCreateInfo *info) {
  uint32_t extent;
  uint32_t count;

  extent = info->width;

  if (info->dimension != GPU_TEXTURE_DIMENSION_1D
      && info->height > extent) {
    extent = info->height;
  }

  if (info->dimension == GPU_TEXTURE_DIMENSION_3D
      && info->depthOrLayers > extent) {
    extent = info->depthOrLayers;
  }

  count = 0u;

  do {
    count++;
    extent >>= 1u;
  } while (extent != 0u);

  return count;
}

static GPUResult
validateTextureFormatUsage(const GPUDevice     *device,
                           GPUFormat            format,
                           GPUTextureUsageFlags usage,
                           uint32_t             sampleCount) {
  GPUFormatCapabilities caps;
  GPUResult             result;

  result = GPUGetFormatCapabilities(device->adapter, format, &caps);

  if (result != GPU_OK) {
    return result;
  }

  if (!caps.sampled && !caps.filterable && !caps.storage
      && !caps.colorAttachment && !caps.blendable && !caps.depthStencil) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (((usage & GPU_TEXTURE_USAGE_SAMPLED) && !caps.sampled)
      || ((usage & GPU_TEXTURE_USAGE_STORAGE) && !caps.storage)
      || ((usage & GPU_TEXTURE_USAGE_COLOR_TARGET) && !caps.colorAttachment)
      || ((usage & GPU_TEXTURE_USAGE_DEPTH_STENCIL) && !caps.depthStencil)
      || (sampleCount > 1u
          && (caps.supportedSampleCounts & sampleCount) == 0u)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  return GPU_OK;
}

static uint32_t
gpuMipExtent(uint32_t extent, uint32_t mipLevel) {
  uint32_t mipExtent;

  mipExtent = extent >> mipLevel;

  return mipExtent > 0 ? mipExtent : 1u;
}

static bool
textureRegionInRange(const GPUTexture *texture,
                     uint32_t          mipLevel,
                     uint32_t          x,
                     uint32_t          y,
                     uint32_t          z,
                     uint32_t          width,
                     uint32_t          height,
                     uint32_t          depth,
                     uint32_t          baseArrayLayer,
                     uint32_t          layerCount) {
  uint32_t mipWidth;
  uint32_t mipHeight;
  uint32_t mipDepth;

  if (!texture
      || mipLevel >= texture->mipLevelCount
      || width == 0
      || height == 0
      || depth == 0
      || layerCount == 0) {
    return false;
  }

  mipWidth  = gpuMipExtent(texture->width, mipLevel);
  mipHeight = gpuMipExtent(texture->height, mipLevel);

  if (x > mipWidth || width > mipWidth - x
      || y > mipHeight || height > mipHeight - y) {
    return false;
  }

  if (texture->dimension == GPU_TEXTURE_DIMENSION_3D) {
    mipDepth = gpuMipExtent(texture->depthOrLayers, mipLevel);

    return baseArrayLayer == 0
           && layerCount == 1
           && z <= mipDepth
           && depth <= mipDepth - z;
  }

  return z == 0
         && depth == 1
         && baseArrayLayer < texture->depthOrLayers
         && layerCount <= texture->depthOrLayers - baseArrayLayer;
}

static bool
textureWriteLayoutValid(const GPUTexture            *texture,
                        const GPUTextureWriteRegion *region,
                        uint64_t                     sizeBytes,
                        GPUFormatDataLayout         *layout) {
  GPUTextureAspect aspect;
  uint32_t         mipHeight;
  uint32_t         mipWidth;

  if (!texture || !region || sizeBytes == 0u
      || !formatResolveCopyAspect(texture->format,
                                  region->aspect,
                                  &aspect)) {
    return false;
  }

  mipWidth  = gpuMipExtent(texture->width, region->mipLevel);
  mipHeight = gpuMipExtent(texture->height, region->mipLevel);

  if (aspect != GPU_TEXTURE_ASPECT_ALL
      && (region->x != 0u || region->y != 0u || region->z != 0u
          || region->width != mipWidth || region->height != mipHeight
          || region->depth != 1u)) {
    return false;
  }

  if (!formatCopyAligned(texture->format,
                         region->x,
                         region->y,
                         region->width,
                         region->height,
                         mipWidth,
                         mipHeight)) {
    return false;
  }

  return formatAspectDataLayout(texture->format,
                                region->aspect,
                                region->width,
                                region->height,
                                region->depth,
                                region->layerCount,
                                region->bytesPerRow,
                                region->rowsPerImage,
                                layout)
         && sizeBytes >= layout->requiredBytes;
}

GPU_HIDE
GPUResult
validateTextureCreateInfo(const GPUDevice            *device,
                          const GPUTextureCreateInfo *info) {
  const GPUTextureUsageFlags known = GPU_TEXTURE_USAGE_SAMPLED
                                     | GPU_TEXTURE_USAGE_STORAGE
                                     | GPU_TEXTURE_USAGE_COLOR_TARGET
                                     | GPU_TEXTURE_USAGE_DEPTH_STENCIL
                                     | GPU_TEXTURE_USAGE_COPY_SRC
                                     | GPU_TEXTURE_USAGE_COPY_DST
                                     | GPU_TEXTURE_USAGE_SHADING_RATE_ATTACHMENT_EXT
                                     | GPU_TEXTURE_USAGE_TRANSIENT_ATTACHMENT;

  if (!device || !info
      || info->format <= GPU_FORMAT_UNDEFINED
      || info->format >= GPU_FORMAT_COUNT
      || info->width == 0u
      || info->height == 0u
      || info->depthOrLayers == 0u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.structSize != 0u
      && info->chain.structSize < sizeof(*info)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!isTextureDimensionValid(info->dimension) || info->usage == 0u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if ((info->usage & ~known) != 0u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if ((info->usage & GPU_TEXTURE_USAGE_TRANSIENT_ATTACHMENT)
      && (info->dimension != GPU_TEXTURE_DIMENSION_2D
          || info->mipLevelCount > 1u
          || !(info->usage & (GPU_TEXTURE_USAGE_COLOR_TARGET | GPU_TEXTURE_USAGE_DEPTH_STENCIL))
          || (info->usage & ~(GPU_TEXTURE_USAGE_TRANSIENT_ATTACHMENT
                             | GPU_TEXTURE_USAGE_COLOR_TARGET
                             | GPU_TEXTURE_USAGE_DEPTH_STENCIL))))
    return GPU_ERROR_INVALID_ARGUMENT;

  if (info->dimension == GPU_TEXTURE_DIMENSION_1D && info->height != 1u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if ((info->mipLevelCount ? info->mipLevelCount : 1u) > maxMipLevelCount(info)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!isSampleCountValid(info->sampleCount)
      || (info->sampleCount > 1u
          && (info->dimension != GPU_TEXTURE_DIMENSION_2D
              || info->depthOrLayers != 1u || info->mipLevelCount != 1u
              || (info->usage & (GPU_TEXTURE_USAGE_COLOR_TARGET | GPU_TEXTURE_USAGE_DEPTH_STENCIL)) == 0u
              || (info->usage & (GPU_TEXTURE_USAGE_COPY_SRC
                                 | GPU_TEXTURE_USAGE_COPY_DST
                                 | GPU_TEXTURE_USAGE_STORAGE)) != 0u))) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.pNext) {
    return GPU_ERROR_UNSUPPORTED;
  }

  return validateTextureFormatUsage(device,
                                    info->format,
                                    info->usage,
                                    info->sampleCount ? info->sampleCount : 1u);
}

GPU_EXPORT
GPUResult
GPUCreateTexture(GPUDevice                  *__restrict device,
                 const GPUTextureCreateInfo *__restrict info,
                 GPUTexture                **__restrict outTexture) {
  GPUTextureCreateInfo emulated;
  GPUTextureUsageFlags usage, buffered;
  GPUApi              *api;
  GPUResult            result;

  if (!outTexture) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outTexture = NULL;

  result = validateTextureCreateInfo(device, info);

  if (result != GPU_OK) {
    return result;
  }

  if (!(api = deviceApi(device)) || !api->texture.create) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  /* a texture whose read-write bindings are a buffer is copied to and from
   * it; with no storage of its format at all, the buffer is its storage. one
   * whose read-only bindings sample is a texture that samples too */

  buffered = 0u;

  if (device->imageBufferFormats || device->imageSampledReads) {
    usage          = imageBufferTextureUsage(device, info);
    emulated       = *info;
    emulated.usage = imageBufferNativeUsage(device, info->format, usage);

    if (emulated.usage != info->usage) {
      buffered = usage & ~emulated.usage;
      info     = &emulated;
    }
  }

  result = api->texture.create(device, info, outTexture);

  if (result != GPU_OK) {
    return result;
  }

  if (!*outTexture) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  (*outTexture)->device            = device;
  (*outTexture)->_imageBufferUsage = buffered;

  return GPU_OK;
}

GPU_EXPORT
void
GPURetainTexture(GPUTexture *__restrict texture) {
  if (!texture) {
    return;
  }

#if defined(_WIN32) || defined(WIN32)
  InterlockedIncrement((volatile LONG *)&texture->_extraRefs);
#else
  __atomic_add_fetch(&texture->_extraRefs, 1u, __ATOMIC_RELAXED);
#endif
}

/* one holder fewer when others remain (true): the texture stays */
static bool
releaseTextureHolder(GPUTexture *texture) {
#if defined(_WIN32) || defined(WIN32)
  LONG refs = (LONG)texture->_extraRefs, seen;

  while (refs > 0) {
    seen = InterlockedCompareExchange((volatile LONG *)&texture->_extraRefs, refs - 1, refs);
    if (seen == refs) {
      return true;
    }
    refs = seen;
  }
#else
  uint32_t refs = __atomic_load_n(&texture->_extraRefs, __ATOMIC_ACQUIRE);

  while (refs) {
    if (__atomic_compare_exchange_n(&texture->_extraRefs, &refs, refs - 1u, true, __ATOMIC_ACQ_REL,
                                    __ATOMIC_ACQUIRE)) {
      return true;
    }
  }
#endif
  return false;
}

GPU_EXPORT
void
GPUDestroyTexture(GPUTexture *__restrict texture) {
  GPUApi *api;

  if (!texture || releaseTextureHolder(texture)) {
    return;
  }

  if (texture->_sharedPeer && texture->_sharedPeer->_sharedPeer == texture) {
    texture->_sharedPeer->_sharedPeer = NULL;
  }

  texture->_sharedPeer = NULL;

  if (!(api = deviceApi(texture->device)) || !api->texture.destroy) {
    return;
  }

  destroyTextureBlitViews(texture);
  destroyImageBuffer(texture);
  api->texture.destroy(texture);
}

GPU_EXPORT
void
GPUMakeTextureResident(GPUTexture *__restrict texture) {
  GPUApi *api;

  if (!texture || !(api = deviceApi(texture->device)) || !api->texture.makeResident)
    return;

  api->texture.makeResident(texture);
}

GPU_EXPORT
GPUResult
GPUGetTextureInfo(GPUTexture     *__restrict texture,
                  GPUTextureInfo *__restrict outInfo) {
  if (!outInfo) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  memset(outInfo, 0, sizeof(*outInfo));

  if (!texture) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  outInfo->dimension     = texture->dimension;
  outInfo->format        = texture->format;
  outInfo->width         = texture->width;
  outInfo->height        = texture->height;
  outInfo->depthOrLayers = texture->depthOrLayers;
  outInfo->mipLevelCount = texture->mipLevelCount;
  outInfo->sampleCount   = texture->sampleCount;
  outInfo->usage         = texture->usage | texture->_imageBufferUsage;

  return GPU_OK;
}

GPU_EXPORT
GPUResult
GPUCreateTextureView(GPUTexture                     *__restrict texture,
                     const GPUTextureViewCreateInfo *__restrict info,
                     GPUTextureView                **__restrict outView) {
  const GPUTextureViewMinLODEXT *lod;
  GPUApi                       *api;
  GPUTextureView               *view;
  GPUResult                     result;

  if (!outView) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outView = NULL;

  if (!texture || !info
      || info->format <= GPU_FORMAT_UNDEFINED
      || info->format >= GPU_FORMAT_COUNT
      || info->mipLevelCount == 0
      || info->arrayLayerCount == 0) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.structSize != 0 && info->chain.structSize < sizeof(*info)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!isTextureViewTypeValid(info->viewType)
      || info->format != texture->format
      || !textureViewCompatible(texture, info)
      || !textureViewRangeValid(info)
      || info->baseMipLevel >= texture->mipLevelCount
      || info->mipLevelCount > texture->mipLevelCount - info->baseMipLevel
      || info->baseArrayLayer >= texture->depthOrLayers
      || info->arrayLayerCount > texture->depthOrLayers - info->baseArrayLayer) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  lod = info->chain.pNext;

  if (lod && (lod->chain.sType != GPU_STRUCTURE_TYPE_TEXTURE_VIEW_MIN_LOD_EXT
              || lod->chain.structSize < sizeof(*lod)
              || lod->chain.pNext
              || !isfinite(lod->minLOD) || lod->minLOD < 0.0f
              || lod->minLOD > (float)(info->baseMipLevel + info->mipLevelCount - 1u))) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (lod && lod->minLOD != 0.0f
      && (texture->sampleCount != 1u
          || !GPUIsFeatureEnabled(texture->device, GPU_FEATURE_TEXTURE_VIEW_MIN_LOD))) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(api = deviceApi(texture->device)) || !api->texture.createView) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  view   = NULL;
  result = api->texture.createView(texture, info, &view);

  if (result != GPU_OK) {
    return result;
  }

  if (!view) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  view->_texture        = texture;
  view->format          = info->format;
  view->viewType        = info->viewType;
  view->baseMipLevel    = info->baseMipLevel;
  view->mipLevelCount   = info->mipLevelCount;
  view->baseArrayLayer  = info->baseArrayLayer;
  view->arrayLayerCount = info->arrayLayerCount;
  *outView              = view;

  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroyTextureView(GPUTextureView *__restrict view) {
  GPUApi *api;

  if (!view) {
    return;
  }

  if (!view->_texture
      || !(api = deviceApi(view->_texture->device))
      || !api->texture.destroyView) {
    return;
  }

  api->texture.destroyView(view);
}

GPU_EXPORT
uint32_t
GPUGetLinearTextureAlignment(GPUDevice *device, GPUFormat format) {
  GPUApi *api;

  api = deviceApi(device);
  return api && api->texture.linearAlignment ? api->texture.linearAlignment(device, format) : 0u;
}

GPU_EXPORT
GPUResult
GPUCreateTextureFromBuffer(GPUDevice                        *__restrict device,
                           const GPUBufferTextureCreateInfo *__restrict info,
                           GPUTexture                      **__restrict outTexture) {
  GPUFormatLayout layout;
  GPUApi         *api;
  uint64_t        extent;
  uint32_t        alignment;

  if (outTexture)
    *outTexture = NULL;

  if (!device || !info || !outTexture || !info->buffer || info->buffer->device != device
      || info->chain.sType != GPU_STRUCTURE_TYPE_BUFFER_TEXTURE_CREATE_INFO
      || info->chain.structSize < sizeof(*info) || info->chain.pNext
      || !info->width || !info->height || !info->bytesPerRow
      || !(info->usage & GPU_TEXTURE_USAGE_SAMPLED)
      || (info->usage & ~(GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_COPY_SRC | GPU_TEXTURE_USAGE_COPY_DST)))
    return GPU_ERROR_INVALID_ARGUMENT;

  if (!GPUIsFeatureEnabled(device, GPU_FEATURE_BUFFER_TEXTURES))
    return GPU_ERROR_UNSUPPORTED;

  api = deviceApi(device);
  if (!api || !api->texture.fromBuffer || !GPUGetBufferHostAddress(info->buffer))
    return GPU_ERROR_UNSUPPORTED;

  alignment = GPUGetLinearTextureAlignment(device, info->format);
  if (!alignment || !gpuFormatLayout(info->format, &layout)
      || layout.blockWidth != 1u || layout.blockHeight != 1u)
    return GPU_ERROR_UNSUPPORTED;

  extent = (uint64_t)info->bytesPerRow * info->height;
  if (info->offset % alignment || info->bytesPerRow % alignment
      || (uint64_t)info->width * layout.bytesPerBlock > info->bytesPerRow
      || !bufferRangeValid(info->buffer, info->offset, extent))
    return GPU_ERROR_INVALID_ARGUMENT;

  return api->texture.fromBuffer(device, info, outTexture);
}

GPU_HIDE
bool
textureWriteRegionValid(const GPUTexture *texture, const GPUTextureWriteRegion *region,
                         uint64_t sizeBytes, GPUFormatDataLayout *layout) {
  return texture && texture->sampleCount == 1u && region && sizeBytes
         && (texture->usage & GPU_TEXTURE_USAGE_COPY_DST)
         && region->width && region->height && region->depth
         && region->layerCount && region->bytesPerRow
         && textureRegionInRange(texture, region->mipLevel, region->x, region->y, region->z,
                                  region->width, region->height, region->depth,
                                  region->baseArrayLayer, region->layerCount)
         && textureWriteLayoutValid(texture, region, sizeBytes, layout);
}

GPU_EXPORT
GPUResult
GPUQueueWriteTexture(GPUQueue                    *__restrict queue,
                     GPUTexture                  *__restrict texture,
                     const GPUTextureWriteRegion *__restrict region,
                     const void                  *__restrict data,
                     uint64_t                                sizeBytes) {
  GPUFormatDataLayout layout;
  GPUApi             *api;
  GPUResult           result;

  if (!queue || !data || !textureWriteRegionValid(texture, region, sizeBytes, &layout)
      || queue->_device != texture->device)
    return GPU_ERROR_INVALID_ARGUMENT;

  if (!(api = deviceApi(texture->device)) || !api->texture.write) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  commandQueueLock(queue, api);
  result = api->texture.write(queue, texture, region, data, sizeBytes, &layout);
  commandQueueUnlock(queue, api);

  /* an emulated read-write texture's buffer takes the texels too, else the texture is newer */

  if (result == GPU_OK && texture->_imageBuffer && !imageBufferTextureUploaded(queue, texture, region, data))
    imageBufferTextureWritten(texture, region->mipLevel, region->baseArrayLayer, region->layerCount);

  return result;
}
