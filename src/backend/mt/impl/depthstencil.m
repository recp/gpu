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
#include "texture_view_pool.h"
#include <string.h>

GPU_INLINE
MTLTextureUsage
mt_textureUsage(GPUTextureUsageFlags usage) {
  MTLTextureUsage mtUsage;

  mtUsage = MTLTextureUsageUnknown;

  if ((usage & GPU_TEXTURE_USAGE_SAMPLED) != 0) {
    mtUsage |= MTLTextureUsageShaderRead;
  }

  if ((usage & GPU_TEXTURE_USAGE_STORAGE) != 0) {
    mtUsage |= MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
  }

  if ((usage & (GPU_TEXTURE_USAGE_COLOR_TARGET | GPU_TEXTURE_USAGE_DEPTH_STENCIL)) != 0) {
    mtUsage |= MTLTextureUsageRenderTarget;
  }

  return mtUsage;
}

static bool
mt_formatIsDepthStencil(GPUFormat format) {
  return format >= GPU_FORMAT_DEPTH16_UNORM
         && format <= GPU_FORMAT_DEPTH32_FLOAT_STENCIL8;
}

static MTLPixelFormat
mt_stencilCopyFormat(GPUFormat format) {
  switch (format) {
#if !TARGET_OS_IOS
    case GPU_FORMAT_DEPTH24_UNORM_STENCIL8:
      return MTLPixelFormatX24_Stencil8;
#endif
    case GPU_FORMAT_DEPTH32_FLOAT_STENCIL8:
      return MTLPixelFormatX32_Stencil8;
    default:
      return MTLPixelFormatInvalid;
  }
}

GPU_INLINE
MTLTextureType
mt_textureType(GPUTextureDimension dimension, uint32_t depthOrLayers) {
  switch (dimension) {
    case GPU_TEXTURE_DIMENSION_1D:
      return depthOrLayers > 1 ? MTLTextureType1DArray : MTLTextureType1D;
    case GPU_TEXTURE_DIMENSION_3D:
      return MTLTextureType3D;
    case GPU_TEXTURE_DIMENSION_2D:
    default:
      return depthOrLayers > 1 ? MTLTextureType2DArray : MTLTextureType2D;
  }
}

GPU_INLINE
MTLTextureType
mt_textureViewType(GPUTextureViewType viewType, uint32_t sampleCount) {
  switch (viewType) {
    case GPU_TEXTURE_VIEW_1D:
      return MTLTextureType1D;
    case GPU_TEXTURE_VIEW_1D_ARRAY:
      return MTLTextureType1DArray;
    case GPU_TEXTURE_VIEW_2D_ARRAY:
      return sampleCount > 1u ? MTLTextureType2DMultisampleArray : MTLTextureType2DArray;
    case GPU_TEXTURE_VIEW_CUBE:
      return MTLTextureTypeCube;
    case GPU_TEXTURE_VIEW_CUBE_ARRAY:
      return MTLTextureTypeCubeArray;
    case GPU_TEXTURE_VIEW_3D:
      return MTLTextureType3D;
    case GPU_TEXTURE_VIEW_2D:
    default:
      return sampleCount > 1u ? MTLTextureType2DMultisample : MTLTextureType2D;
  }
}

static GPUResult
mt_writeTextureBlit(GPUQueue                    *queue,
                    GPUTexture                  *texture,
                    const GPUTextureWriteRegion *region,
                    const void                  *data,
                    const GPUFormatDataLayout   *dataLayout,
                    MTLBlitOption                option) {
  MTLSize                   size;
  id<MTLBlitCommandEncoder> blit;
  id<MTLBuffer>             upload;
  id<MTLTexture>            nativeTexture;
  uint8_t                  *contents;
  uint64_t                  uploadOffset;
  GPUResult                 result;
  uint32_t                  i;

  nativeTexture = mt_nativeTexture(texture);

  if (!nativeTexture || dataLayout->requiredBytes > NSUIntegerMax) {
    return GPU_ERROR_UNSUPPORTED;
  }

  result = mt_beginTransfer(queue,
                            dataLayout->requiredBytes,
                            &blit,
                            &upload,
                            &uploadOffset);

  if (result != GPU_OK) {
    return result;
  }

  contents = (uint8_t *)[upload contents];

  if (!contents) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  memcpy(contents + uploadOffset,
         data,
         (size_t)dataLayout->requiredBytes);

  size = MTLSizeMake(region->width,
                     region->height,
                     texture->dimension == GPU_TEXTURE_DIMENSION_3D ? region->depth : 1u);

  if (texture->dimension == GPU_TEXTURE_DIMENSION_3D) {
    [blit copyFromBuffer:upload
            sourceOffset:(NSUInteger)uploadOffset
       sourceBytesPerRow:region->bytesPerRow
     sourceBytesPerImage:(NSUInteger)dataLayout->bytesPerImage
              sourceSize:size
               toTexture:nativeTexture
        destinationSlice:0u
        destinationLevel:region->mipLevel
       destinationOrigin:MTLOriginMake(region->x, region->y, region->z)
                 options:option];

    return GPU_OK;
  }

  for (i = 0u; i < region->layerCount; i++) {
    [blit copyFromBuffer:upload
            sourceOffset:(NSUInteger)(uploadOffset +
                                      (uint64_t)i * dataLayout->bytesPerImage)
       sourceBytesPerRow:region->bytesPerRow
     sourceBytesPerImage:(NSUInteger)dataLayout->bytesPerImage
              sourceSize:size
               toTexture:nativeTexture
        destinationSlice:region->baseArrayLayer + i
        destinationLevel:region->mipLevel
       destinationOrigin:MTLOriginMake(region->x, region->y, region->z)
                 options:option];
  }

  return GPU_OK;
}

#if MT_HAS_METAL4
static GPUResult
mt_writeSparseTexture4(GPUQueue                    *queue,
                       GPUTexture                  *texture,
                       const GPUTextureWriteRegion *region,
                       const void                  *data,
                       const GPUFormatDataLayout   *dataLayout) {
  MTLSize                       size;
  GPUCommandBuffer             *cmdb;
  MTCommandQueue               *nativeQueue;
  GPUHeapMT                    *nativeHeap;
  id<MTL4ComputeCommandEncoder> encoder;
  id<MTLTexture>                nativeTexture;
  id<MTLBuffer>                 upload;
  uint64_t                      uploadOffset;
  GPUResult                     result;
  uint32_t                      i;

  nativeQueue   = mt_commandQueue(queue);
  nativeHeap    = texture && texture->_heap ? texture->_heap->_priv : NULL;
  nativeTexture = mt_nativeTexture(texture);
  cmdb          = NULL;

  if (!nativeQueue || nativeQueue->mode != MTCommandMode4
      || !nativeTexture || !nativeHeap || !nativeHeap->heap) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  result = GPUAcquireCommandBuffer(queue, "sparse texture upload", &cmdb);

  if (result != GPU_OK || !cmdb
      || !mt_reserveUpload(cmdb,
                           dataLayout->requiredBytes,
                           256u,
                           &upload,
                           &uploadOffset)) {
    if (cmdb) {
      GPUDiscardCommandBuffer(cmdb);
    }

    return result != GPU_OK ? result : GPU_ERROR_BACKEND_FAILURE;
  }

  memcpy((uint8_t *)upload.contents + uploadOffset,
         data,
         (size_t)dataLayout->requiredBytes);

  if (@available(macOS 26.0, iOS 26.0, *)) {
    if (!(encoder = [(id<MTL4CommandBuffer>)mt_modernCommandBuffer(cmdb) computeCommandEncoder])) {
      GPUDiscardCommandBuffer(cmdb);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    mt_applyPendingBarrier(cmdb, encoder, MT_ENCODER_STAGES(MTLStageBlit));
    mt_useAllocation(cmdb, nativeHeap->heap);
    mt_useAllocation(cmdb, nativeTexture);
    size = MTLSizeMake(region->width,
                       region->height,
                       texture->dimension == GPU_TEXTURE_DIMENSION_3D ? region->depth : 1u);

    if (texture->dimension == GPU_TEXTURE_DIMENSION_3D) {
      [encoder copyFromBuffer:upload
                 sourceOffset:(NSUInteger)uploadOffset
            sourceBytesPerRow:region->bytesPerRow
          sourceBytesPerImage:(NSUInteger)dataLayout->bytesPerImage
                   sourceSize:size
                    toTexture:nativeTexture
             destinationSlice:0u
             destinationLevel:region->mipLevel
            destinationOrigin:MTLOriginMake(region->x, region->y, region->z)
                      options:MTLBlitOptionNone];
    } else {
      for (i = 0u; i < region->layerCount; i++) {
        [encoder copyFromBuffer:upload
                   sourceOffset:(NSUInteger)(uploadOffset +
                                               (uint64_t)i *
                                                 dataLayout->bytesPerImage)
              sourceBytesPerRow:region->bytesPerRow
            sourceBytesPerImage:(NSUInteger)dataLayout->bytesPerImage
                     sourceSize:size
                      toTexture:nativeTexture
               destinationSlice:region->baseArrayLayer + i
               destinationLevel:region->mipLevel
              destinationOrigin:MTLOriginMake(region->x, region->y, region->z)
                        options:MTLBlitOptionNone];
      }
    }

    [encoder barrierAfterStages:MTLStageBlit
              beforeQueueStages:MTLStageAll
              visibilityOptions:MTL4VisibilityOptionDevice];
    [encoder endEncoding];

    /* the queue write already owns native submission order. */
    cmdb->_submitted = true;
    return commandQueueApi(queue)->cmdque.commit(cmdb);
  }

  GPUDiscardCommandBuffer(cmdb);

  return GPU_ERROR_UNSUPPORTED;
}
#endif

GPU_HIDE
id<MTLTexture>
mt_nativeTexture(GPUTexture *texture) {
  GPUTextureMT *native;

  if (!texture || !texture->_priv) {
    return nil;
  }

  if (!texture->_ownsNative) {
    return (id<MTLTexture>)texture->_priv;
  }

  native = texture->_priv;

  return native->texture;
}

GPU_HIDE
id<MTLTexture>
mt_copyTexture(GPUTexture *texture, GPUTextureAspect aspect) {
  GPUTextureMT    *native;
  GPUTextureAspect resolved;

  if (!texture || !texture->_priv
      || !formatResolveCopyAspect(texture->format, aspect, &resolved)) {
    return nil;
  }

  if (resolved == GPU_TEXTURE_ASPECT_ALL
      || texture->format == GPU_FORMAT_DEPTH16_UNORM
      || texture->format == GPU_FORMAT_DEPTH32_FLOAT
      || texture->format == GPU_FORMAT_STENCIL8) {
    return mt_nativeTexture(texture);
  }

  if (!texture->_ownsNative) {
    return nil;
  }

  native = texture->_priv;

  if (resolved == GPU_TEXTURE_ASPECT_DEPTH_ONLY) {
    return native->texture;
  }

  return native->stencilCopyView;
}

GPU_HIDE
MTLBlitOption
mt_copyOption(GPUFormat format, GPUTextureAspect aspect) {
  GPUTextureAspect resolved;

  if ((format != GPU_FORMAT_DEPTH24_UNORM_STENCIL8
       && format != GPU_FORMAT_DEPTH32_FLOAT_STENCIL8)
      || !formatResolveCopyAspect(format, aspect, &resolved)) {
    return MTLBlitOptionNone;
  }

  return resolved == GPU_TEXTURE_ASPECT_DEPTH_ONLY
           ? MTLBlitOptionDepthFromDepthStencil
           : MTLBlitOptionStencilFromDepthStencil;
}

GPU_HIDE
GPUResult
mt_createTextureDescriptor(GPUDevice                  *device,
                           const GPUTextureCreateInfo *info,
                           MTLStorageMode              storageMode,
                           MTLTextureDescriptor      **outDesc,
                           MTLPixelFormat             *outStencilCopyFormat) {
  GPUDeviceMT          *deviceMT;
  MTLTextureDescriptor *desc;
  MTLPixelFormat        stencilCopyFormat;
  uint32_t              sampleCount;

  if (!device || !device->_priv || !info || !outDesc
      || !outStencilCopyFormat) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outDesc              = nil;
  *outStencilCopyFormat = MTLPixelFormatInvalid;

  if (info->dimension == GPU_TEXTURE_DIMENSION_1D && info->mipLevelCount > 1u)
    return GPU_ERROR_UNSUPPORTED;

  deviceMT    = device->_priv;
  sampleCount = info->sampleCount ? info->sampleCount : 1u;

  if ((info->usage & GPU_TEXTURE_USAGE_SHADING_RATE_ATTACHMENT_EXT) != 0u) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (sampleCount > 1u
      && ![deviceMT->device supportsTextureSampleCount:sampleCount]) {
    return GPU_ERROR_UNSUPPORTED;
  }

  desc                  = [MTLTextureDescriptor new];
  desc.textureType      = sampleCount > 1u
                            ? MTLTextureType2DMultisample
                            : mt_textureType(info->dimension,
                                             info->depthOrLayers);
  desc.pixelFormat      = mt_format(info->format);
  desc.width            = info->width;
  desc.height           = info->height;
  desc.depth            = info->dimension == GPU_TEXTURE_DIMENSION_3D
                            ? info->depthOrLayers
                            : 1u;
  desc.arrayLength      = info->dimension == GPU_TEXTURE_DIMENSION_3D
                            ? 1u
                            : info->depthOrLayers;
  desc.mipmapLevelCount = info->mipLevelCount ? info->mipLevelCount : 1u;
  desc.sampleCount      = sampleCount;
  desc.usage            = mt_textureUsage(info->usage);
  desc.storageMode      = storageMode;

  stencilCopyFormat = mt_stencilCopyFormat(info->format);

  if (stencilCopyFormat != MTLPixelFormatInvalid
      && (info->usage & (GPU_TEXTURE_USAGE_COPY_SRC |
                      GPU_TEXTURE_USAGE_COPY_DST)) != 0u) {
    desc.usage |= MTLTextureUsagePixelFormatView;
  }

  *outDesc              = desc;
  *outStencilCopyFormat = stencilCopyFormat;

  return GPU_OK;
}

GPU_HIDE
GPUResult
mt_wrapTexture(GPUDevice                  *device,
               const GPUTextureCreateInfo *info,
               id<MTLTexture>              nativeTexture,
               MTLPixelFormat              stencilCopyFormat,
               GPUTexture                **outTexture) {
  id<MTLTexture> stencilCopyView;
  GPUTexture    *texture;
  GPUTextureMT  *native;

  if (!device || !info || !nativeTexture || !outTexture) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  stencilCopyView = nil;

  if (stencilCopyFormat != MTLPixelFormatInvalid
      && (info->usage & (GPU_TEXTURE_USAGE_COPY_SRC |
                      GPU_TEXTURE_USAGE_COPY_DST)) != 0u) {
    if (!(stencilCopyView = [nativeTexture newTextureViewWithPixelFormat:stencilCopyFormat])) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

#if GPU_BUILD_WITH_DEBUG_MARKERS
  if (deviceDebugMarkersEnabled(device)
      && info->label && info->label[0] != '\0') {
    nativeTexture.label = [NSString stringWithUTF8String:info->label];
  }
#endif

  if (!(texture = calloc(1, sizeof(*texture) + sizeof(*native)))) {
    [stencilCopyView release];
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  native                  = (GPUTextureMT *)(texture + 1);
  native->texture         = nativeTexture;
  native->stencilCopyView = stencilCopyView;
  texture->_priv          = native;
  texture->device         = device;
  texture->format         = info->format;
  texture->dimension      = info->dimension;
  texture->width          = info->width;
  texture->height         = info->height;
  texture->depthOrLayers  = info->depthOrLayers;
  texture->mipLevelCount  = info->mipLevelCount ? info->mipLevelCount : 1u;
  texture->sampleCount    = info->sampleCount ? info->sampleCount : 1u;
  texture->usage          = info->usage;
  texture->_ownsNative    = true;
  *outTexture             = texture;

  return GPU_OK;
}

GPU_HIDE
GPUResult
mt_createTexture(GPUDevice                  *__restrict device,
                 const GPUTextureCreateInfo *__restrict info,
                 GPUTexture                **__restrict outTexture) {
  GPUDeviceMT          *deviceMT;
  MTLTextureDescriptor *desc;
  id<MTLTexture>        nativeTexture;
  MTLPixelFormat        stencilCopyFormat;
  MTLStorageMode        storageMode;
  GPUResult             result;

  if (!device || !info || !outTexture) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outTexture = NULL;

  deviceMT    = device->_priv;
  storageMode = MTLStorageModePrivate;

  if ((info->usage & GPU_TEXTURE_USAGE_TRANSIENT_ATTACHMENT)
      && GPUIsFeatureEnabled(device, GPU_FEATURE_MEMORYLESS_ATTACHMENTS))
    storageMode = MTLStorageModeMemoryless;

  if ((info->usage & GPU_TEXTURE_USAGE_COPY_DST) != 0
      && !mt_formatIsDepthStencil(info->format)) {
#if TARGET_OS_OSX
    storageMode = MTLStorageModeManaged;
#else
    storageMode = MTLStorageModeShared;
#endif
  }

  result = mt_createTextureDescriptor(device,
                                      info,
                                      storageMode,
                                      &desc,
                                      &stencilCopyFormat);

  if (result != GPU_OK) {
    return result;
  }

  nativeTexture = storageMode != MTLStorageModeMemoryless ? mt_poolTexture(deviceMT, desc, info->format) : nil;
  if (!nativeTexture)
    nativeTexture = [deviceMT->device newTextureWithDescriptor:desc];
  [desc release];

  if (!nativeTexture) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  result = mt_wrapTexture(device,
                          info,
                          nativeTexture,
                          stencilCopyFormat,
                          outTexture);

  if (result != GPU_OK) {
    [nativeTexture release];
    return result;
  }

  (*outTexture)->_memoryless = storageMode == MTLStorageModeMemoryless;

  return GPU_OK;
}

/* GPUMakeTextureResident: the texture (or the heap it lies in) in a residency set whose request is made on a worker,
 * the set let go after it (the request is a hint kept for the memory's life, as the pool's first heaps have it) */
static void
mt_makeTextureResident(GPUTexture *__restrict texture) {
#if MT_HAS_METAL4
  GPUTextureMT *native;
  id<MTLDevice> device;
  id            allocation;

  if (!texture || !(native = texture->_priv) || !native->texture || texture->_memoryless)
    return;

  if (@available(macOS 15.0, iOS 18.0, *)) {
    device     = native->texture.device;
    allocation = native->texture.heap ? (id)native->texture.heap : (id)native->texture;
    /* the block keeps the device and the memory until it's run */
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      MTLResidencySetDescriptor *setDesc;
      id<MTLResidencySet>        set;

      setDesc = [MTLResidencySetDescriptor new];
      set     = [device newResidencySetWithDescriptor:setDesc error:nil];
      [setDesc release];

      if (!set)
        return;

      [set addAllocation:allocation];
      [set commit];
      [set requestResidency];
      [set release];
    });
  }
#else
  (void)texture;
#endif
}

GPU_HIDE
void
mt_destroyTexture(GPUTexture *__restrict texture) {
  GPUTextureMT *native;

  if (!texture) {
    return;
  }

  if (texture->_ownsNative && texture->_priv) {
    native = texture->_priv;
    [native->stencilCopyView release];
    [native->texture release];
  }

  free(texture);
}

GPU_HIDE
GPUResult
mt_createTextureView(GPUTexture                     *__restrict texture,
                     const GPUTextureViewCreateInfo *__restrict info,
                     GPUTextureView                **__restrict outView) {
  NSRange                   levels;
  NSRange                   slices;
  id<MTLTexture>            nativeTexture;
  id<MTLTexture>            nativeView;
  MTTextureViewSlot        *slot;
  GPUTextureView           *view;
#if MT_HAS_METAL4
  GPUDeviceMT              *deviceMT;
  MTLTextureViewDescriptor *descriptor;
#endif
  MTLTextureType            nativeViewType;
  float                     minLOD;
#if MT_HAS_METAL4
  GPUResult                 result;
#endif
  bool                      fullView;

  if (!texture || !texture->_priv || !info || !outView
      || info->format != texture->format) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outView = NULL;

  nativeTexture  = mt_nativeTexture(texture);
  nativeViewType = mt_textureViewType(info->viewType, texture->sampleCount);
  nativeView     = nil;
  minLOD         = textureViewMinLOD(info);
  fullView       = info->format == texture->format
                   && nativeTexture.textureType == nativeViewType
                   && info->baseMipLevel == 0
                   && info->mipLevelCount == texture->mipLevelCount
                   && info->baseArrayLayer == 0
                   && info->arrayLayerCount == textureArrayLayerCount(texture)
                   && minLOD == 0.0f;

  if (!(view = calloc(1, sizeof(*view) + sizeof(*slot)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  slot = (MTTextureViewSlot *)(view + 1);

#if MT_HAS_METAL4
  if (!fullView) {
    deviceMT = texture->device->_priv;

    if (deviceMT && (deviceMT->commandMode == MTCommandMode4 || minLOD != 0.0f)) {
      if (@available(macOS 26.0, iOS 26.0, *)) {
        descriptor             = [MTLTextureViewDescriptor new];
        descriptor.pixelFormat = mt_format(info->format);
        descriptor.textureType = nativeViewType;
        descriptor.levelRange  = NSMakeRange(info->baseMipLevel,
                                             info->mipLevelCount);
        descriptor.sliceRange  = NSMakeRange(info->baseArrayLayer,
                                             info->arrayLayerCount);
#if defined(__MAC_27_0) && defined(__IPHONE_27_0)
        if (@available(macOS 27.0, iOS 27.0, *)) {
          descriptor.minLOD = minLOD;
        }
#endif

        if (deviceMT->commandMode == MTCommandMode4) {
          result = mt_acquireTextureView(deviceMT,
                                         nativeTexture,
                                         descriptor,
                                         slot,
                                         &view->_gpuResourceID);

          if (result != GPU_OK) {
            [descriptor release];
            free(view);
            return result;
          }
        }

        if (minLOD != 0.0f) {
          nativeView = [nativeTexture newTextureViewWithDescriptor:descriptor];
        } else if ((texture->usage &
                    (GPU_TEXTURE_USAGE_COLOR_TARGET |
                     GPU_TEXTURE_USAGE_DEPTH_STENCIL |
                     GPU_TEXTURE_USAGE_SHADING_RATE_ATTACHMENT_EXT)) == 0u) {
          nativeView = [nativeTexture retain];
        }

        [descriptor release];

        if (minLOD != 0.0f && !nativeView) {
          if (slot->page) {
            mt_releaseTextureView(texture->device->_priv, slot);
          }

          free(view);
          return GPU_ERROR_BACKEND_FAILURE;
        }
      }
    }
  }
#endif

  if (!nativeView && fullView) {
    nativeView = nativeTexture;
    [nativeView retain];
  } else if (!nativeView) {
    levels     = NSMakeRange(info->baseMipLevel, info->mipLevelCount);
    slices     = NSMakeRange(info->baseArrayLayer, info->arrayLayerCount);
    nativeView = [nativeTexture newTextureViewWithPixelFormat:mt_format(info->format)
                                                  textureType:nativeViewType
                                                       levels:levels
                                                       slices:slices];
  }

  if (!nativeView) {
    if (slot->page) {
      mt_releaseTextureView(texture->device->_priv, slot);
    }

    free(view);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  view->_priv       = nativeView;
  view->_texture    = texture;
  view->_ownsNative = true;

  if (view->_gpuResourceID == 0u) {
    if (@available(macOS 13.0, iOS 16.0, *)) {
      view->_gpuResourceID = nativeView.gpuResourceID._impl;
    }
  }

  *outView = view;

  return GPU_OK;
}

GPU_HIDE
void
mt_destroyTextureView(GPUTextureView *__restrict view) {
  MTTextureViewSlot *slot;

  if (!view) {
    return;
  }

  slot = (MTTextureViewSlot *)(view + 1);

  if (slot->page && view->_texture && view->_texture->device) {
    mt_releaseTextureView(view->_texture->device->_priv, slot);
  }

  if (view->_ownsNative && view->_priv) {
    [(id<MTLTexture>)view->_priv release];
  }

  free(view);
}

static bool
mt_textureWriteIdle(GPUQueue *queue, id<MTLTexture> texture) {
  MTCommandQueue *native;
  MTLStorageMode  storageMode;
  uint32_t        i;

  native      = mt_commandQueue(queue);
  storageMode = texture.storageMode;
  if (storageMode != MTLStorageModeShared
#if TARGET_OS_OSX
      && storageMode != MTLStorageModeManaged
#endif
     )
    return false;

  if (!native
      || native->transferOpen
      || dispatch_group_wait(native->inFlightGroup, DISPATCH_TIME_NOW) != 0)
    return false;

  for (i = 0u; i < MT_TRANSFER_SLOT_COUNT; i++) {
    if (native->transferSlots[i].pending
        && native->transferSlots[i].command.status != MTLCommandBufferStatusCompleted)
      return false;
  }

  return true;
}

GPU_HIDE
GPUResult
mt_writeTexture(GPUQueue                        *__restrict queue,
                GPUTexture                      *__restrict texture,
                const GPUTextureWriteRegion     *__restrict region,
                const void                      *__restrict data,
                uint64_t                                    sizeBytes,
                const struct GPUFormatDataLayout           *validatedLayout) {
  MTLRegion           mtRegion;
  id<MTLTexture>      nativeTexture;
  const uint8_t      *bytes;
#if MT_HAS_METAL4
  MTCommandQueue     *nativeQueue;
#endif
  MTLBlitOption       option;
  GPUTextureAspect    resolved;
  uint32_t            i;

  if (!texture || !texture->_priv || !region || !data
      || !formatResolveCopyAspect(texture->format,
                                  region->aspect,
                                  &resolved)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (sizeBytes < validatedLayout->requiredBytes
      || validatedLayout->bytesPerImage > NSUIntegerMax)
    return GPU_ERROR_INVALID_ARGUMENT;

  if (texture->format == GPU_FORMAT_DEPTH24_UNORM_STENCIL8
      || texture->format == GPU_FORMAT_DEPTH32_FLOAT_STENCIL8) {
    option = mt_copyOption(texture->format, region->aspect);

    if (option == MTLBlitOptionNone) {
      return GPU_ERROR_UNSUPPORTED;
    }

    return mt_writeTextureBlit(queue,
                               texture,
                               region,
                               data,
                               validatedLayout,
                               option);
  }

  if (texture->_sparse) {
#if MT_HAS_METAL4
    nativeQueue = mt_commandQueue(queue);

    if (nativeQueue && nativeQueue->mode == MTCommandMode4) {
      return mt_writeSparseTexture4(queue,
                                    texture,
                                    region,
                                    data,
                                    validatedLayout);
    }
#endif
    return mt_writeTextureBlit(queue,
                               texture,
                               region,
                               data,
                               validatedLayout,
                               MTLBlitOptionNone);
  }

  nativeTexture = mt_copyTexture(texture, region->aspect);

  if (!nativeTexture) {
    return GPU_ERROR_UNSUPPORTED;
  }

  /* direct host writes are ordered only while all preceding queue work is idle. */
  if (!mt_textureWriteIdle(queue, nativeTexture))
    return mt_writeTextureBlit(queue, texture, region, data, validatedLayout, MTLBlitOptionNone);

  bytes = data;

  if (nativeTexture.textureType == MTLTextureType3D) {
    mtRegion = MTLRegionMake3D(region->x, region->y, region->z,
                                 region->width, region->height, region->depth);
    [nativeTexture replaceRegion:mtRegion
                     mipmapLevel:region->mipLevel
                           slice:0
                       withBytes:bytes
                     bytesPerRow:region->bytesPerRow
                   bytesPerImage:(NSUInteger)validatedLayout->bytesPerImage];
    return GPU_OK;
  }

  mtRegion = MTLRegionMake2D(region->x, region->y, region->width, region->height);

  for (i = 0; i < region->layerCount; i++) {
    [nativeTexture replaceRegion:mtRegion
                     mipmapLevel:region->mipLevel
                           slice:region->baseArrayLayer + i
                       withBytes:bytes +
                                  ((NSUInteger)i *
                                   (NSUInteger)validatedLayout->bytesPerImage)
                     bytesPerRow:region->bytesPerRow
                   bytesPerImage:(NSUInteger)validatedLayout->bytesPerImage];
  }

  return GPU_OK;
}

static uint32_t
mt_linearTextureAlignment(GPUDevice *device, GPUFormat format) {
  GPUDeviceMT *native;
  NSUInteger   alignment;

  native = device ? device->_priv : NULL;
  if (!native || !native->device)
    return 0u;

  switch (format) {
    case GPU_FORMAT_R8_UNORM:
    case GPU_FORMAT_RG8_UNORM:
    case GPU_FORMAT_RGBA8_UNORM:
    case GPU_FORMAT_BGRA8_UNORM:
    case GPU_FORMAT_R16_FLOAT:
    case GPU_FORMAT_RG16_FLOAT:
    case GPU_FORMAT_RGBA16_FLOAT:
    case GPU_FORMAT_R32_FLOAT:
    case GPU_FORMAT_RG32_FLOAT:
    case GPU_FORMAT_RGBA32_FLOAT: break;
    default: return 0u;
  }

  alignment = [native->device minimumLinearTextureAlignmentForPixelFormat:mt_format(format)];
  return alignment <= UINT32_MAX ? (uint32_t)alignment : 0u;
}

static GPUResult
mt_textureFromBuffer(GPUDevice                        *device,
                      const GPUBufferTextureCreateInfo *info,
                      GPUTexture                      **outTexture) {
  GPUTextureCreateInfo  logical = {0};
  MTLTextureDescriptor *descriptor;
  id<MTLBuffer>         buffer;
  id<MTLTexture>        texture;
  GPUResult             result;

  buffer = info->buffer->_priv;
  if (!buffer || buffer.storageMode != MTLStorageModeShared)
    return GPU_ERROR_UNSUPPORTED;

  logical.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  logical.chain.structSize = sizeof(logical);
  logical.label            = info->label;
  logical.dimension        = GPU_TEXTURE_DIMENSION_2D;
  logical.format           = info->format;
  logical.width            = info->width;
  logical.height           = info->height;
  logical.depthOrLayers    = 1u;
  logical.mipLevelCount    = 1u;
  logical.sampleCount      = 1u;
  logical.usage            = info->usage;
  result = validateTextureCreateInfo(device, &logical);

  if (result != GPU_OK)
    return result;

  descriptor = [MTLTextureDescriptor new];
  descriptor.textureType = MTLTextureType2D;
  descriptor.pixelFormat = mt_format(info->format);
  descriptor.width       = info->width;
  descriptor.height      = info->height;
  descriptor.storageMode = MTLStorageModeShared;
  descriptor.usage       = MTLTextureUsageShaderRead;
  texture = [buffer newTextureWithDescriptor:descriptor
                                      offset:(NSUInteger)info->offset
                                 bytesPerRow:info->bytesPerRow];
  [descriptor release];
  if (!texture)
    return GPU_ERROR_UNSUPPORTED;

  result = mt_wrapTexture(device, &logical, texture, MTLPixelFormatInvalid, outTexture);
  if (result != GPU_OK)
    [texture release];

  return result;
}

GPU_HIDE
void
mt_initDepthStencil(GPUDepthStencilApi *api) {
  api->reserved = NULL;
}

GPU_HIDE
void
mt_initTexture(GPUTextureApi *api) {
  api->create      = mt_createTexture;
  api->destroy     = mt_destroyTexture;
  api->createView  = mt_createTextureView;
  api->destroyView = mt_destroyTextureView;
  api->write       = mt_writeTexture;
  api->linearAlignment = mt_linearTextureAlignment;
  api->fromBuffer      = mt_textureFromBuffer;
  api->makeResident    = mt_makeTextureResident;
}
