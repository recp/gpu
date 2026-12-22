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

#include "../common.h"
#include "../../../api/compute_internal.h"
#include "../../../api/descr/descriptor_internal.h"
#include "../../../api/render/rce_internal.h"

typedef struct MTBufferDescriptorArray {
  GPUBuffer      argumentBuffer;
  uint32_t       layoutEntryIndex;
  uint32_t       arrayCount;
  GPUBindingType bindingType;
} MTBufferDescriptorArray;

typedef struct MTPlainBuffer {
  uint64_t   address;
  GPUBuffer *buffer;
  uint32_t   entry;
} MTPlainBuffer;

typedef struct MTBindGroup {
  id                     *texels; /* a texture-buffer view per texel binding, indexed by layout entry */
  MTPlainBuffer          *plain;  /* a compute group of nothing but buffers: what a bind reads, in a row */
  uint32_t                plainCount;
  uint32_t                arrayCount;
  uint32_t                layoutEntryCount;
  MTBufferDescriptorArray arrays[];
} MTBindGroup;

typedef struct MTBindGroupScan {
  uint32_t arrayCount;
  uint32_t layoutEntryCount;
  uint32_t texelCount;
  uint32_t computeBuffers;
} MTBindGroupScan;

typedef struct MTBindGroupBuild {
  GPUDevice   *device;
  MTBindGroup *native;
  bool         valid;
} MTBindGroupBuild;

typedef struct MTBindContext {
  union {
    GPURenderPassEncoder  *render;
    GPUComputePassEncoder *compute;
  };
  MTBindGroup             *native;
  MTBufferDescriptorArray *dynamicRecord;
  GPUBuffer                dynamicBuffer;
  uint64_t                 dynamicOffset;
  uint32_t                 dynamicIndex;
  bool                     valid;
} MTBindContext;

typedef struct MTTileBindContext {
  GPURenderPassEncoder *pass;
  MTBindGroup          *group;
  id<MTLBuffer>         upload;
  uint64_t              offsets[MT_BIND_GROUP_BUFFER_COUNT];
  uint64_t              uploadOffset;
  uint64_t              size;
  bool                  valid;
  bool                  emit;
} MTTileBindContext;

typedef enum MTBindDynamicStatus {
  MT_BIND_DYNAMIC_FALLBACK = -1,
  MT_BIND_DYNAMIC_FAILED,
  MT_BIND_DYNAMIC_DONE
} MTBindDynamicStatus;

static uint32_t*
mt_bindGroupRecordMap(MTBindGroup *native) {
  return native ? (uint32_t *)&native->arrays[native->arrayCount] : NULL;
}

static MTBufferDescriptorArray*
mt_bufferDescriptorArray(MTBindGroup *native, uint32_t layoutEntryIndex) {
  uint32_t *recordMap;
  uint32_t  recordIndex;

  if (!native || layoutEntryIndex >= native->layoutEntryCount) {
    return NULL;
  }

  recordMap   = mt_bindGroupRecordMap(native);
  recordIndex = recordMap[layoutEntryIndex];

  return recordIndex < native->arrayCount ? &native->arrays[recordIndex] : NULL;
}

static bool
mt_isBufferDescriptorArray(const GPUBindGroupBindingView *binding) {
  return binding && binding->kind == GPUBindKindBuffer
         && binding->arrayCount > 1u;
}

static uint64_t
mt_bufferAddress(const GPUBindGroupBindingView *binding) {
  return binding && binding->buffer ? binding->buffer->_gpuAddress + binding->offset : 0u;
}

static void
mt_scanBindGroup(void *ctx, const GPUBindGroupBindingView *binding) {
  MTBindGroupScan *scan;

  if (!ctx || !binding) {
    return;
  }

  scan = ctx;

  if (binding->layoutEntryIndex >= scan->layoutEntryCount) {
    scan->layoutEntryCount = binding->layoutEntryIndex + 1u;
  }

  if (mt_isBufferDescriptorArray(binding) && binding->arrayIndex == 0u) {
    scan->arrayCount++;
  }

  if (binding->bindingType == GPU_BINDING_TEXEL_BUFFER) {
    scan->texelCount++;
  } else if (binding->visibility == GPU_SHADER_STAGE_COMPUTE_BIT
             && binding->kind == GPUBindKindBuffer && binding->buffer) {
    scan->computeBuffers++;
  }
}

/* a texture-buffer view of the binding's range (texel bindings are single, never arrays) */
static id
mt_newTexel(GPUDevice *device, const GPUBindGroupBindingView *binding) {
  MTLTextureDescriptor *desc;
  GPUFormatLayout       texel;
  id<MTLBuffer>         buffer;
  id<MTLDevice>         mtl;
  MTLPixelFormat        format;
  NSUInteger            align, rowBytes;

  buffer = binding->buffer ? (id<MTLBuffer>)binding->buffer->_priv : nil;
  mtl    = device && device->_priv ? ((GPUDeviceMT *)device->_priv)->device : nil;
  format = mt_format(binding->texelFormat);

  if (!buffer || !mtl || format == MTLPixelFormatInvalid || !gpuFormatLayout(binding->texelFormat, &texel)
      || texel.bytesPerBlock == 0u || binding->size % texel.bytesPerBlock != 0u)
    return nil;

  @autoreleasepool {
    desc = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:format
                                                                  width:(NSUInteger)(binding->size / texel.bytesPerBlock)
                                                        resourceOptions:buffer.resourceOptions
                                                                  usage:MTLTextureUsageShaderRead];
    /* the row is the whole view, rounded to the format's alignment while it stays in the buffer */
    align    = [mtl minimumTextureBufferAlignmentForPixelFormat:format];
    rowBytes = (NSUInteger)binding->size;
    if (align > 1u && rowBytes % align != 0u && binding->offset + (rowBytes / align + 1u) * align <= buffer.length)
      rowBytes = (rowBytes / align + 1u) * align;

    return [buffer newTextureWithDescriptor:desc offset:(NSUInteger)binding->offset bytesPerRow:rowBytes];
  }
}

static void
mt_buildTexels(void *ctx, const GPUBindGroupBindingView *binding) {
  MTBindGroupBuild *build;

  build = ctx;

  if (!build || !binding || binding->bindingType != GPU_BINDING_TEXEL_BUFFER)
    return;

  if (!build->valid || !build->native->texels || binding->layoutEntryIndex >= build->native->layoutEntryCount
      || build->native->texels[binding->layoutEntryIndex]
      || !(build->native->texels[binding->layoutEntryIndex] = mt_newTexel(build->device, binding))) {
    build->valid = false;
  }
}

static id
mt_texel(const MTBindGroup *native, const GPUBindGroupBindingView *binding) {
  return native && native->texels && binding->layoutEntryIndex < native->layoutEntryCount
           ? native->texels[binding->layoutEntryIndex]
           : nil;
}

static void
mt_releaseTexels(MTBindGroup *native) {
  uint32_t i;

  if (!native || !native->texels)
    return;

  for (i = 0u; i < native->layoutEntryCount; i++)
    [native->texels[i] release];

  free(native->texels);
  native->texels = NULL;
}

static void
mt_buildBindGroup(void *ctx, const GPUBindGroupBindingView *binding) {
  MTBufferDescriptorArray *record;
  MTBindGroupBuild        *build;
  GPUDeviceMT             *deviceMT;
  id<MTLBuffer>            argumentBuffer;
  uint32_t                *recordMap;
  uint64_t                *addresses;
  uint32_t                 recordIndex;

  if (!ctx || !mt_isBufferDescriptorArray(binding)) {
    return;
  }

  build     = ctx;
  recordMap = mt_bindGroupRecordMap(build->native);

  if (!build->valid || !recordMap
      || binding->layoutEntryIndex >= build->native->layoutEntryCount) {
    build->valid = false;
    return;
  }

  recordIndex = recordMap[binding->layoutEntryIndex];

  if (binding->arrayIndex == 0u) {
    if (recordIndex != UINT32_MAX) {
      build->valid = false;
      return;
    }

    for (recordIndex = 0u;
         recordIndex < build->native->arrayCount;
         recordIndex++) {
      if (!build->native->arrays[recordIndex].argumentBuffer._priv) {
        break;
      }
    }

    if (recordIndex >= build->native->arrayCount) {
      build->valid = false;
      return;
    }

    deviceMT = build->device->_priv;

    if (!(argumentBuffer = [deviceMT->device newBufferWithLength:(NSUInteger)binding->arrayCount * sizeof(*addresses)
                                                         options:MTLResourceStorageModeShared])) {
      build->valid = false;
      return;
    }

    record                           = &build->native->arrays[recordIndex];
    record->argumentBuffer._priv     = argumentBuffer;
    record->argumentBuffer.device    = build->device;
    record->argumentBuffer.sizeBytes = argumentBuffer.length;
    record->argumentBuffer.usage     = GPU_BUFFER_USAGE_UNIFORM;
    record->layoutEntryIndex         = binding->layoutEntryIndex;
    record->arrayCount               = binding->arrayCount;
    record->bindingType              = binding->bindingType;

    if (@available(macOS 13.0, iOS 16.0, *)) {
      record->argumentBuffer._gpuAddress = argumentBuffer.gpuAddress;
    }

    recordMap[binding->layoutEntryIndex] = recordIndex;
  } else if (recordIndex == UINT32_MAX) {
    build->valid = false;
    return;
  }

  record = &build->native->arrays[recordIndex];

  if (record->arrayCount != binding->arrayCount
      || binding->arrayIndex >= record->arrayCount) {
    build->valid = false;
    return;
  }

  addresses = record->argumentBuffer._priv
                ? [(id<MTLBuffer>)record->argumentBuffer._priv contents]
                : NULL;

  if (!addresses) {
    build->valid = false;
    return;
  }

  addresses[binding->arrayIndex] = mt_bufferAddress(binding);
}

/* the slots a pass has to clear before a dispatch could read an earlier
 * pass's address there. textures and samplers have slots of their own:
 * counting theirs too only clears more */
static GPUResult
mt_createPipelineLayout(GPUDevice *device, GPUPipelineLayout *layout) {
  GPUPipelineLayoutPriv  *priv;
  GPUBindGroupLayoutPriv *group;
  uint32_t                first, last, i, j;

  GPU__UNUSED(device);

  priv              = layout->_priv;
  priv->bufferSlots = priv->pushConstantSizeBytes ? 1u << MT_PUSH_CONSTANT_INDEX : 0u;

  for (i = 0u; i < priv->bindGroupLayoutCount; i++) {
    group = priv->bindGroupLayouts[i]->_priv;
    for (j = 0u; j < group->count; j++) {
      if ((first = priv->backendBindings[i][j]) >= MT_ARGUMENT_BUFFER_COUNT)
        continue;

      last = MT_ARGUMENT_BUFFER_COUNT - 1u;
      if (group->entries[j].arrayCount <= last - first)
        last = first + (group->entries[j].arrayCount ? group->entries[j].arrayCount - 1u : 0u);
      priv->bufferSlots |= (2u << last) - (1u << first);
    }
  }

  return GPU_OK;
}

#if MT_HAS_METAL4
/* every binding is a buffer of the group's own. a view shows an emulated
 * image as its buffer too, but the group holds the texture */
static bool
mt_groupHoldsBuffers(const GPUBindGroupPriv *priv) {
  uint32_t i;

  for (i = 0u; i < priv->count; i++)
    if (priv->bindings[i].kind != GPUBindKindBuffer)
      return false;

  return true;
}
#endif

static GPUResult
mt_createBindGroup(GPUDevice *device, GPUBindGroup *group) {
  MTBindGroupBuild build;
  MTBindGroupScan  scan;
#if MT_HAS_METAL4
  GPUBindGroupBindingPriv *binding;
  GPUBindGroupPriv        *priv;
  uint32_t                 i;
#endif
  MTBindGroup     *native;
  uint32_t        *recordMap;
  size_t           storageSize;
  uint32_t         mapIndex;
  uint32_t         cleanupIndex;

  if (!device || !group) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  memset(&scan, 0, sizeof(scan));

  if (!forEachBindGroupBinding(group, mt_scanBindGroup, &scan)) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (scan.arrayCount == 0u && scan.texelCount == 0u) {
#if MT_HAS_METAL4
    /* a compute group of plain buffers binds straight into the table */
    priv = group->_priv;
    if (scan.computeBuffers && scan.computeBuffers == priv->count && priv->count <= MT_BIND_GROUP_BUFFER_COUNT
        && !priv->bindless && !priv->dynamicOffsetCount && mt_groupHoldsBuffers(priv)
        && ((GPUDeviceMT *)device->_priv)->commandMode == MTCommandMode4
        && (native = calloc(1, sizeof(*native) + priv->count * sizeof(*native->plain)))) {
      native->plain      = (MTPlainBuffer *)(native + 1);
      native->plainCount = priv->count;
      for (i = 0u; i < priv->count; i++) {
        binding                  = &priv->bindings[i];
        native->plain[i].address = binding->buffer->_gpuAddress + binding->offset;
        native->plain[i].buffer  = binding->buffer;
        native->plain[i].entry   = binding->layoutEntryIndex;
      }
      group->_native = native;
    }
#endif
    return GPU_OK;
  }

  if ((size_t)scan.arrayCount >
        (SIZE_MAX - sizeof(*native)) / sizeof(*native->arrays)
      || (size_t)scan.layoutEntryCount >
        (SIZE_MAX - sizeof(*native) -
         (size_t)scan.arrayCount * sizeof(*native->arrays)) /
          sizeof(*recordMap)) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  storageSize = sizeof(*native) +
                (size_t)scan.arrayCount * sizeof(*native->arrays) +
                (size_t)scan.layoutEntryCount * sizeof(*recordMap);

  if (!(native = calloc(1, storageSize))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  native->arrayCount       = scan.arrayCount;
  native->layoutEntryCount = scan.layoutEntryCount;
  recordMap                = mt_bindGroupRecordMap(native);

  for (mapIndex = 0u; mapIndex < scan.layoutEntryCount; mapIndex++) {
    recordMap[mapIndex] = UINT32_MAX;
  }

  build.device = device;
  build.native = native;
  build.valid  = true;

  if (scan.texelCount > 0u && !(native->texels = calloc(scan.layoutEntryCount, sizeof(*native->texels)))) {
    free(native);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  if (!forEachBindGroupBinding(group, mt_buildBindGroup, &build)
      || (scan.texelCount > 0u && !forEachBindGroupBinding(group, mt_buildTexels, &build))
      || !build.valid) {
    for (cleanupIndex = 0u; cleanupIndex < native->arrayCount; cleanupIndex++) {
      [(id<MTLBuffer>)native->arrays[cleanupIndex].argumentBuffer._priv release];
    }

    mt_releaseTexels(native);
    free(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  group->_native = native;

  return GPU_OK;
}

static void
mt_updateBindGroupBinding(void                          *ctx,
                          const GPUBindGroupBindingView *binding) {
  MTBufferDescriptorArray *record;
  MTBindGroupBuild        *build;
  uint64_t                *addresses;

  if (!ctx || !mt_isBufferDescriptorArray(binding)) {
    return;
  }

  build  = ctx;
  record = mt_bufferDescriptorArray(build->native,
                                    binding->layoutEntryIndex);

  if (!build->valid || !record
      || binding->arrayIndex >= record->arrayCount) {
    build->valid = false;
    return;
  }

  addresses = record->argumentBuffer._priv
                ? [(id<MTLBuffer>)record->argumentBuffer._priv contents]
                : NULL;

  if (!addresses) {
    build->valid = false;
    return;
  }

  addresses[binding->arrayIndex] = mt_bufferAddress(binding);
}

static bool
mt_updateBindGroup(GPUBindGroup            *group,
                   uint32_t                 entryCount,
                   const GPUBindGroupEntry *entries) {
  MTBindGroupBuild build;

  if (!group || (entryCount > 0u && !entries)) {
    return false;
  }

  if (!group->_native) {
    return true;
  }

  build.device = bindGroupGetDevice(group);
  build.native = group->_native;
  build.valid  = true;

  return forEachBindGroupEntry(group,
                               entryCount,
                               entries,
                               mt_updateBindGroupBinding,
                               &build)
         && build.valid;
}

static void
mt_destroyBindGroup(GPUBindGroup *group) {
  MTBindGroup *native;
  uint32_t     i;

  native = group ? group->_native : NULL;

  if (!native) {
    return;
  }

  for (i = 0u; i < native->arrayCount; i++) {
    [(id<MTLBuffer>)native->arrays[i].argumentBuffer._priv release];
  }

  mt_releaseTexels(native);
  free(native);
  group->_native = NULL;
}

static MTLResourceUsage
mt_resourceUsage(GPUBindingType type) {
  return type == GPU_BINDING_STORAGE_BUFFER ? MTLResourceUsageRead | MTLResourceUsageWrite : MTLResourceUsageRead;
}

static MTLRenderStages
mt_renderStages(GPUShaderStageFlags visibility) {
  MTLRenderStages stages;

  stages = 0u;

  if ((visibility & GPU_SHADER_STAGE_VERTEX_BIT) != 0u) {
    stages |= MTLRenderStageVertex;
  }

  if ((visibility & GPU_SHADER_STAGE_FRAGMENT_BIT) != 0u) {
    stages |= MTLRenderStageFragment;
  }

  if (@available(macOS 13.0, iOS 16.0, *)) {
    if ((visibility & GPU_SHADER_STAGE_TASK_BIT) != 0u) {
      stages |= MTLRenderStageObject;
    }

    if ((visibility & GPU_SHADER_STAGE_MESH_BIT) != 0u) {
      stages |= MTLRenderStageMesh;
    }
  }

  return stages;
}

static void
mt_useRenderBuffer(MTBindContext                 *ctx,
                   const GPUBindGroupBindingView *binding) {
  MTRenderEncoder *native;
  id<MTLBuffer>    buffer;

  if (!ctx || !binding || !binding->buffer) {
    return;
  }

  native = ctx->render->_priv;
  buffer = binding->buffer->_priv;

  if (!native || !buffer) {
    ctx->valid = false;
    return;
  }
#if MT_HAS_METAL4
  if (native->modern) {
    mt_useAllocation(ctx->render->_cmdb, buffer);
    return;
  }
#endif
  if (@available(macOS 10.15, iOS 13.0, *)) {
    [native->classic useResource:buffer
                           usage:mt_resourceUsage(binding->bindingType)
                          stages:mt_renderStages(binding->visibility)];
  }
}

static void
mt_useComputeBuffer(MTBindContext                 *ctx,
                    const GPUBindGroupBindingView *binding) {
  MTComputeEncoder *native;
  id<MTLBuffer>     buffer;

  if (!ctx || !binding || !binding->buffer) {
    return;
  }

  native = ctx->compute->_priv;
  buffer = binding->buffer->_priv;

  if (!native || !buffer) {
    ctx->valid = false;
    return;
  }
#if MT_HAS_METAL4
  if (native->modern) {
    mt_useAllocation(ctx->compute->_cmdb, buffer);
    return;
  }
#endif
  [native->classic useResource:buffer
                         usage:mt_resourceUsage(binding->bindingType)];
}

static void
mt_bindRenderBuffer(GPURenderPassEncoder *pass,
                    GPUBuffer            *buffer,
                    uint64_t              offset,
                    uint32_t              index,
                    GPUShaderStageFlags   visibility) {
  if ((visibility & GPU_SHADER_STAGE_VERTEX_BIT) != 0u) {
    setRenderVertexBuffer(pass, buffer, offset, index);
  }

  if ((visibility & GPU_SHADER_STAGE_FRAGMENT_BIT) != 0u) {
    setRenderFragmentBuffer(pass, buffer, offset, index);
  }

  if ((visibility & GPU_SHADER_STAGE_TASK_BIT) != 0u) {
    setRenderTaskBuffer(pass, buffer, offset, index);
  }

  if ((visibility & GPU_SHADER_STAGE_MESH_BIT) != 0u) {
    setRenderMeshBuffer(pass, buffer, offset, index);
  }
}

static void
mt_bindRenderArgumentBuffer(MTBindContext                 *ctx,
                            MTBufferDescriptorArray       *record,
                            const GPUBindGroupBindingView *binding) {
  GPUBuffer    *argumentBuffer;
  uint64_t     *addresses;
  id<MTLBuffer> upload;
  uint64_t      argumentOffset;

  if (!binding->hasDynamicOffset) {
    if (binding->arrayIndex == 0u) {
      mt_bindRenderBuffer(ctx->render,
                          &record->argumentBuffer,
                          0u,
                          binding->binding,
                          binding->visibility);
    }

    mt_useRenderBuffer(ctx, binding);
    return;
  }

  if (binding->arrayIndex == 0u) {
    if (!mt_reserveUpload(ctx->render->_cmdb,
                          (uint64_t)record->arrayCount * sizeof(*addresses),
                          sizeof(*addresses),
                          &upload,
                          &ctx->dynamicOffset)) {
      ctx->valid = false;
      return;
    }

    ctx->dynamicRecord = record;
    ctx->dynamicIndex  = 0u;
    memset(&ctx->dynamicBuffer, 0, sizeof(ctx->dynamicBuffer));
    ctx->dynamicBuffer._priv     = upload;
    ctx->dynamicBuffer.device    = record->argumentBuffer.device;
    ctx->dynamicBuffer.sizeBytes = upload.length;

    if (@available(macOS 13.0, iOS 16.0, *)) {
      ctx->dynamicBuffer._gpuAddress = upload.gpuAddress;
    }

    mt_bindRenderBuffer(ctx->render,
                        &ctx->dynamicBuffer,
                        ctx->dynamicOffset,
                        binding->binding,
                        binding->visibility);
  }

  if (ctx->dynamicRecord != record
      || ctx->dynamicIndex != binding->arrayIndex) {
    ctx->valid = false;
    return;
  }

  argumentBuffer = &ctx->dynamicBuffer;
  argumentOffset = ctx->dynamicOffset;
  addresses      = argumentBuffer->_priv
                ? (uint64_t *)((uint8_t *)[(id<MTLBuffer>)argumentBuffer->_priv contents] + argumentOffset)
                : NULL;

  if (!addresses) {
    ctx->valid = false;
    return;
  }

  addresses[binding->arrayIndex] = mt_bufferAddress(binding);
  ctx->dynamicIndex++;
  mt_useRenderBuffer(ctx, binding);
}

static void
mt_bindComputeArgumentBuffer(MTBindContext                 *ctx,
                             MTBufferDescriptorArray       *record,
                             const GPUBindGroupBindingView *binding) {
  uint64_t     *addresses;
  id<MTLBuffer> upload;

  if (!binding->hasDynamicOffset) {
    if (binding->arrayIndex == 0u) {
      setComputeBuffer(ctx->compute,
                       &record->argumentBuffer,
                       0u,
                       binding->binding);
    }

    mt_useComputeBuffer(ctx, binding);
    return;
  }

  if (binding->arrayIndex == 0u) {
    if (!mt_reserveUpload(ctx->compute->_cmdb,
                          (uint64_t)record->arrayCount * sizeof(*addresses),
                          sizeof(*addresses),
                          &upload,
                          &ctx->dynamicOffset)) {
      ctx->valid = false;
      return;
    }

    ctx->dynamicRecord = record;
    ctx->dynamicIndex  = 0u;
    memset(&ctx->dynamicBuffer, 0, sizeof(ctx->dynamicBuffer));
    ctx->dynamicBuffer._priv     = upload;
    ctx->dynamicBuffer.device    = record->argumentBuffer.device;
    ctx->dynamicBuffer.sizeBytes = upload.length;

    if (@available(macOS 13.0, iOS 16.0, *)) {
      ctx->dynamicBuffer._gpuAddress = upload.gpuAddress;
    }

    setComputeBuffer(ctx->compute,
                     &ctx->dynamicBuffer,
                     ctx->dynamicOffset,
                     binding->binding);
  }

  if (ctx->dynamicRecord != record
      || ctx->dynamicIndex != binding->arrayIndex) {
    ctx->valid = false;
    return;
  }

  addresses = ctx->dynamicBuffer._priv
                ? (uint64_t *)((uint8_t *)[(id<MTLBuffer>)ctx->dynamicBuffer._priv contents] + ctx->dynamicOffset)
                : NULL;

  if (!addresses) {
    ctx->valid = false;
    return;
  }

  addresses[binding->arrayIndex] = mt_bufferAddress(binding);
  ctx->dynamicIndex++;
  mt_useComputeBuffer(ctx, binding);
}

static void
mt_bindRenderBinding(void *ctx, const GPUBindGroupBindingView *binding) {
  MTBufferDescriptorArray *record;
  MTBindContext           *bind;
  GPURCEApi               *api;
  uint32_t                 index;

  if (!ctx || !binding) {
    return;
  }

  bind  = ctx;
  index = binding->binding + binding->arrayIndex;

  if (!bind->valid || !bind->render || !bind->render->_api) {
    return;
  }

  api = &bind->render->_api->rce;

  if (binding->bindingType == GPU_BINDING_TEXEL_BUFFER) {
    mt_rceSetTexel(bind->render, binding->visibility, false, mt_texel(bind->native, binding), binding->buffer, index);
    return;
  }

  record = mt_bufferDescriptorArray(bind->native,
                                    binding->layoutEntryIndex);

  if (record) {
    mt_bindRenderArgumentBuffer(bind, record, binding);
    return;
  }

  if ((binding->visibility & GPU_SHADER_STAGE_VERTEX_BIT) != 0u) {
    if (binding->kind == GPUBindKindBuffer && binding->buffer
        && api->vertexBuffer) {
      api->vertexBuffer(bind->render, binding->buffer, binding->offset, index);
    } else if (binding->kind == GPUBindKindTexture && binding->textureView
               && api->setVertexTexture) {
      api->setVertexTexture(bind->render, binding->textureView, index);
    } else if (binding->kind == GPUBindKindSampler && binding->sampler
               && api->setVertexSampler) {
      api->setVertexSampler(bind->render, binding->sampler, index);
    } else if (binding->kind == GPUBindKindAccelerationStructure
               && binding->accelerationStructure
               && api->setVertexAccelerationStructure) {
      api->setVertexAccelerationStructure(bind->render,
                                          binding->accelerationStructure,
                                          index);
    }
  }

  if ((binding->visibility & GPU_SHADER_STAGE_FRAGMENT_BIT) != 0u) {
    if (binding->kind == GPUBindKindBuffer && binding->buffer
        && api->fragmentBuffer) {
      api->fragmentBuffer(bind->render,
                          binding->buffer,
                          binding->offset,
                          index);
    } else if (binding->kind == GPUBindKindTexture && binding->textureView
               && api->setFragmentTexture) {
      api->setFragmentTexture(bind->render, binding->textureView, index);
    } else if (binding->kind == GPUBindKindSampler && binding->sampler
               && api->setFragmentSampler) {
      api->setFragmentSampler(bind->render, binding->sampler, index);
    } else if (binding->kind == GPUBindKindAccelerationStructure
               && binding->accelerationStructure
               && api->setFragmentAccelerationStructure) {
      api->setFragmentAccelerationStructure(bind->render,
                                            binding->accelerationStructure,
                                            index);
    }
  }

  if ((binding->visibility & GPU_SHADER_STAGE_TASK_BIT) != 0u) {
    if (binding->kind == GPUBindKindBuffer && binding->buffer
        && api->taskBuffer) {
      api->taskBuffer(bind->render, binding->buffer, binding->offset, index);
    } else if (binding->kind == GPUBindKindTexture && binding->textureView
               && api->setTaskTexture) {
      api->setTaskTexture(bind->render, binding->textureView, index);
    } else if (binding->kind == GPUBindKindSampler && binding->sampler
               && api->setTaskSampler) {
      api->setTaskSampler(bind->render, binding->sampler, index);
    }
  }

  if ((binding->visibility & GPU_SHADER_STAGE_MESH_BIT) != 0u) {
    if (binding->kind == GPUBindKindBuffer && binding->buffer
        && api->meshBuffer) {
      api->meshBuffer(bind->render, binding->buffer, binding->offset, index);
    } else if (binding->kind == GPUBindKindTexture && binding->textureView
               && api->setMeshTexture) {
      api->setMeshTexture(bind->render, binding->textureView, index);
    } else if (binding->kind == GPUBindKindSampler && binding->sampler
               && api->setMeshSampler) {
      api->setMeshSampler(bind->render, binding->sampler, index);
    }
  }
}

static MTBindDynamicStatus
mt_bindRenderSingleDynamicBuffer(GPURenderPassEncoder *pass,
                                 GPUPipelineLayout    *pipelineLayout,
                                 uint32_t              groupIndex,
                                 GPUBindGroupPriv     *priv,
                                 const uint32_t       *dynamicOffsets) {
  GPUBindGroupBindingPriv *binding;
  GPUPipelineLayoutPriv   *pipeline;
  uint64_t                 offset;
  uint32_t                 index;

  binding  = priv->singleBuffer;
  pipeline = pipelineLayout ? pipelineLayout->_priv : NULL;

  if (!pass || !binding || !pipeline || !dynamicOffsets
      || groupIndex >= pipeline->bindGroupLayoutCount
      || pipeline->bindGroupLayouts[groupIndex] != priv->layout
      || !pipeline->backendBindings || !pipeline->backendBindings[groupIndex]
      || !binding->buffer) {
    return MT_BIND_DYNAMIC_FAILED;
  }

  offset = binding->offset + dynamicOffsets[0];

  if (offset < binding->offset
      || !bufferRangeValid(binding->buffer, offset, binding->size)) {
    return MT_BIND_DYNAMIC_FAILED;
  }

  index = pipeline->backendBindings[groupIndex][binding->layoutEntryIndex] +
          binding->arrayIndex;

  if (priv->singleBufferStages == GPU_SHADER_STAGE_FRAGMENT_BIT) {
    mt_fragmentBuffer(pass, binding->buffer, offset, index);
    return MT_BIND_DYNAMIC_DONE;
  }

  if (priv->singleBufferStages == GPU_SHADER_STAGE_VERTEX_BIT) {
    mt_vertexBuffer(pass, binding->buffer, offset, index);
    return MT_BIND_DYNAMIC_DONE;
  }

  return MT_BIND_DYNAMIC_FALLBACK;
}

static MTBindDynamicStatus
mt_bindRenderDynamicBuffers(GPURenderPassEncoder *pass,
                            GPUPipelineLayout    *pipelineLayout,
                            uint32_t              groupIndex,
                            GPUBindGroup         *group,
                            uint32_t              dynamicOffsetCount,
                            const uint32_t       *dynamicOffsets) {
  GPUBindGroupLayoutPriv        *layout;
  GPUBindGroupPriv              *priv;
  GPUPipelineLayoutPriv         *pipeline;
  GPURCEApi                     *api;
  MTBindGroup                   *native;
  const GPUBindGroupLayoutEntry *singleEntry;
  const GPUBindGroupBindingPriv *singleBinding;
  const GPUBindGroupLayoutEntry *entry;
  const GPUBindGroupBindingPriv *binding;
  uint64_t                       singleOffset;
  uint64_t                       offset;
  uint32_t                       singleIndex;
  uint32_t                       i;
  uint32_t                       index;

  priv   = group ? group->_priv : NULL;
  native = group ? group->_native : NULL;

  if (priv && dynamicOffsetCount == 1u && priv->singleBuffer
      && priv->singleBuffer->dynamicOffsetIndex == 0u) {
    return mt_bindRenderSingleDynamicBuffer(pass,
                                            pipelineLayout,
                                            groupIndex,
                                            priv,
                                            dynamicOffsets);
  }

  if (!priv || dynamicOffsetCount == 0u
      || dynamicOffsetCount != priv->dynamicOffsetCount
      || priv->dynamicOffsetCount != priv->count || priv->bindless
      || (native && native->arrayCount != 0u)) {
    return MT_BIND_DYNAMIC_FALLBACK;
  }

  layout   = priv->layout ? priv->layout->_priv : NULL;
  pipeline = pipelineLayout ? pipelineLayout->_priv : NULL;

  if (!pass || !pass->_api || !layout || !pipeline || !dynamicOffsets
      || groupIndex >= pipeline->bindGroupLayoutCount
      || pipeline->bindGroupLayouts[groupIndex] != priv->layout
      || !pipeline->backendBindings || !pipeline->backendBindings[groupIndex]) {
    return MT_BIND_DYNAMIC_FAILED;
  }

  api = &pass->_api->rce;

  if (priv->count == 1u) {
    singleBinding = priv->bindings;

    if (singleBinding->kind != GPUBindKindBuffer || !singleBinding->buffer
        || singleBinding->layoutEntryIndex >= layout->count
        || singleBinding->dynamicOffsetIndex >= dynamicOffsetCount) {
      return MT_BIND_DYNAMIC_FAILED;
    }

    singleOffset = singleBinding->offset +
             dynamicOffsets[singleBinding->dynamicOffsetIndex];

    if (singleOffset < singleBinding->offset
        || !bufferRangeValid(singleBinding->buffer, singleOffset, singleBinding->size)) {
      return MT_BIND_DYNAMIC_FAILED;
    }

    singleEntry = &layout->entries[singleBinding->layoutEntryIndex];
    singleIndex = pipeline->backendBindings[groupIndex][singleBinding->layoutEntryIndex] +
            singleBinding->arrayIndex;

    if (singleEntry->visibility == GPU_SHADER_STAGE_FRAGMENT_BIT) {
      mt_fragmentBuffer(pass, singleBinding->buffer, singleOffset, singleIndex);
      return MT_BIND_DYNAMIC_DONE;
    }

    if (singleEntry->visibility == GPU_SHADER_STAGE_VERTEX_BIT) {
      mt_vertexBuffer(pass, singleBinding->buffer, singleOffset, singleIndex);
      return MT_BIND_DYNAMIC_DONE;
    }
  }

  for (i = 0u; i < priv->count; i++) {
    binding = &priv->bindings[i];

    if (binding->kind != GPUBindKindBuffer || !binding->buffer
        || binding->layoutEntryIndex >= layout->count
        || binding->dynamicOffsetIndex >= dynamicOffsetCount) {
      return MT_BIND_DYNAMIC_FAILED;
    }

    offset = binding->offset +
             dynamicOffsets[binding->dynamicOffsetIndex];

    if (offset < binding->offset
        || !bufferRangeValid(binding->buffer, offset, binding->size)) {
      return MT_BIND_DYNAMIC_FAILED;
    }

    entry = &layout->entries[binding->layoutEntryIndex];
    index = pipeline->backendBindings[groupIndex][binding->layoutEntryIndex] +
            binding->arrayIndex;

    if ((entry->visibility & GPU_SHADER_STAGE_VERTEX_BIT) != 0u
        && api->vertexBuffer) {
      api->vertexBuffer(pass, binding->buffer, offset, index);
    }

    if ((entry->visibility & GPU_SHADER_STAGE_FRAGMENT_BIT) != 0u
        && api->fragmentBuffer) {
      api->fragmentBuffer(pass, binding->buffer, offset, index);
    }

    if ((entry->visibility & GPU_SHADER_STAGE_TASK_BIT) != 0u
        && api->taskBuffer) {
      api->taskBuffer(pass, binding->buffer, offset, index);
    }

    if ((entry->visibility & GPU_SHADER_STAGE_MESH_BIT) != 0u
        && api->meshBuffer) {
      api->meshBuffer(pass, binding->buffer, offset, index);
    }
  }

  return MT_BIND_DYNAMIC_DONE;
}

static GPU_INLINE bool
mt_bindStaticBuffer(GPURenderPassEncoder  *pass,
                    GPUPipelineLayoutPriv *pipeline,
                    uint32_t               groupIndex,
                    GPUBindGroupPriv      *priv) {
  GPUBindGroupBindingPriv *binding;
  MTRenderEncoder         *native;
#if MT_HAS_METAL4
  MTArgumentState         *arguments;
#endif
  uint32_t                 index;

  binding = priv ? priv->singleBuffer : NULL;
  native  = pass ? pass->_priv : NULL;

  if (!binding || !binding->buffer
      || binding->dynamicOffsetIndex != UINT32_MAX || !pipeline || !native
      || groupIndex >= pipeline->bindGroupLayoutCount
      || !pipeline->backendBindings
      || !pipeline->backendBindings[groupIndex]) {
    return false;
  }

  index = pipeline->backendBindings[groupIndex][binding->layoutEntryIndex] +
          binding->arrayIndex;
#if MT_HAS_METAL4
  if (native->modern) {
    arguments = priv->singleBufferStages == GPU_SHADER_STAGE_FRAGMENT_BIT
                  ? native->fragmentArguments
                  : native->vertexArguments;
    mt_setArgumentBufferFast(pass->_cmdb,
                             arguments,
                             binding->buffer,
                             binding->offset,
                             index);
    return true;
  }
#endif

  if (priv->singleBufferStages == GPU_SHADER_STAGE_FRAGMENT_BIT) {
    mt_fragmentBuffer(pass, binding->buffer, binding->offset, index);
    return true;
  }

  if (priv->singleBufferStages == GPU_SHADER_STAGE_VERTEX_BIT) {
    mt_vertexBuffer(pass, binding->buffer, binding->offset, index);
    return true;
  }

  return false;
}

static bool
mt_bindRenderGroupStatic(GPURenderPassEncoder *pass,
                         GPUPipelineLayout    *pipelineLayout,
                         uint32_t              groupIndex,
                         GPUBindGroup         *group) {
  GPUBindGroupLayoutPriv        *layout;
  GPUBindGroupPriv              *priv;
  GPUPipelineLayoutPriv         *pipeline;
  GPURCEApi                     *api;
  const GPUBindGroupLayoutEntry *singleEntry;
  const GPUBindGroupBindingPriv *singleBinding;
  const GPUBindGroupLayoutEntry *entry;
  const GPUBindGroupBindingPriv *binding;
  uint32_t                       singleIndex;
  uint32_t                       i;
  uint32_t                       index;

  priv     = group ? group->_priv : NULL;
  layout   = priv && priv->layout ? priv->layout->_priv : NULL;
  pipeline = pipelineLayout ? pipelineLayout->_priv : NULL;

  if (!pass || !pass->_api || !priv || !layout || !pipeline
      || groupIndex >= pipeline->bindGroupLayoutCount
      || pipeline->bindGroupLayouts[groupIndex] != priv->layout
      || (layout->count > 0u
          && (!pipeline->backendBindings || !pipeline->backendBindings[groupIndex]))) {
    return false;
  }

  if (priv->singleBuffer
      && priv->singleBuffer->dynamicOffsetIndex == UINT32_MAX) {
    return mt_bindStaticBuffer(pass, pipeline, groupIndex, priv);
  }

  if (priv->count == 1u) {
    singleBinding = priv->bindings;

    if (singleBinding->kind == GPUBindKindBuffer && singleBinding->buffer
        && singleBinding->layoutEntryIndex < layout->count) {
      singleEntry = &layout->entries[singleBinding->layoutEntryIndex];
      singleIndex = pipeline->backendBindings[groupIndex]
                                       [singleBinding->layoutEntryIndex] +
              singleBinding->arrayIndex;

      if (singleEntry->visibility == GPU_SHADER_STAGE_FRAGMENT_BIT) {
        mt_fragmentBuffer(pass, singleBinding->buffer, singleBinding->offset, singleIndex);
        return true;
      }

      if (singleEntry->visibility == GPU_SHADER_STAGE_VERTEX_BIT) {
        mt_vertexBuffer(pass, singleBinding->buffer, singleBinding->offset, singleIndex);
        return true;
      }
    }
  }

  api = &pass->_api->rce;

  for (i = 0u; i < priv->count; i++) {
    binding = &priv->bindings[i];

    if (binding->layoutEntryIndex >= layout->count) {
      return false;
    }

    entry = &layout->entries[binding->layoutEntryIndex];
    index = pipeline->backendBindings[groupIndex][binding->layoutEntryIndex] +
            binding->arrayIndex;

    if (entry->bindingType == GPU_BINDING_TEXEL_BUFFER) {
      id texel = group->_native && binding->layoutEntryIndex < ((MTBindGroup *)group->_native)->layoutEntryCount
                     && ((MTBindGroup *)group->_native)->texels
                   ? ((MTBindGroup *)group->_native)->texels[binding->layoutEntryIndex]
                   : nil;

      if (!texel)
        return false;

      mt_rceSetTexel(pass, entry->visibility, false, texel, binding->buffer, index);
      continue;
    }

    if ((entry->visibility & GPU_SHADER_STAGE_VERTEX_BIT) != 0u) {
      if (binding->kind == GPUBindKindBuffer && binding->buffer
          && api->vertexBuffer) {
        api->vertexBuffer(pass, binding->buffer, binding->offset, index);
      } else if (binding->kind == GPUBindKindTexture && binding->textureView
                 && api->setVertexTexture) {
        api->setVertexTexture(pass, binding->textureView, index);
      } else if (binding->kind == GPUBindKindSampler && binding->sampler
                 && api->setVertexSampler) {
        api->setVertexSampler(pass, binding->sampler, index);
      } else if (binding->kind == GPUBindKindAccelerationStructure
                 && binding->accelerationStructure
                 && api->setVertexAccelerationStructure) {
        api->setVertexAccelerationStructure(pass,
                                            binding->accelerationStructure,
                                            index);
      }
    }

    if ((entry->visibility & GPU_SHADER_STAGE_FRAGMENT_BIT) != 0u) {
      if (binding->kind == GPUBindKindBuffer && binding->buffer
          && api->fragmentBuffer) {
        api->fragmentBuffer(pass, binding->buffer, binding->offset, index);
      } else if (binding->kind == GPUBindKindTexture && binding->textureView
                 && api->setFragmentTexture) {
        api->setFragmentTexture(pass, binding->textureView, index);
      } else if (binding->kind == GPUBindKindSampler && binding->sampler
                 && api->setFragmentSampler) {
        api->setFragmentSampler(pass, binding->sampler, index);
      } else if (binding->kind == GPUBindKindAccelerationStructure
                 && binding->accelerationStructure
                 && api->setFragmentAccelerationStructure) {
        api->setFragmentAccelerationStructure(pass,
                                              binding->accelerationStructure,
                                              index);
      }
    }

    if ((entry->visibility & GPU_SHADER_STAGE_TASK_BIT) != 0u) {
      if (binding->kind == GPUBindKindBuffer && binding->buffer
          && api->taskBuffer) {
        api->taskBuffer(pass, binding->buffer, binding->offset, index);
      } else if (binding->kind == GPUBindKindTexture && binding->textureView
                 && api->setTaskTexture) {
        api->setTaskTexture(pass, binding->textureView, index);
      } else if (binding->kind == GPUBindKindSampler && binding->sampler
                 && api->setTaskSampler) {
        api->setTaskSampler(pass, binding->sampler, index);
      }
    }

    if ((entry->visibility & GPU_SHADER_STAGE_MESH_BIT) != 0u) {
      if (binding->kind == GPUBindKindBuffer && binding->buffer
          && api->meshBuffer) {
        api->meshBuffer(pass, binding->buffer, binding->offset, index);
      } else if (binding->kind == GPUBindKindTexture && binding->textureView
                 && api->setMeshTexture) {
        api->setMeshTexture(pass, binding->textureView, index);
      } else if (binding->kind == GPUBindKindSampler && binding->sampler
                 && api->setMeshSampler) {
        api->setMeshSampler(pass, binding->sampler, index);
      }
    }
  }

  return true;
}

static void
mt_bindComputeBinding(void *ctx, const GPUBindGroupBindingView *binding) {
  MTBufferDescriptorArray *record;
  MTBindContext           *bind;
  GPUComputeApi           *api;
  uint32_t                 index;

  if (!ctx || !binding
      || (binding->visibility & GPU_SHADER_STAGE_COMPUTE_BIT) == 0u) {
    return;
  }

  bind  = ctx;
  index = binding->binding + binding->arrayIndex;

  if (!bind->valid || !bind->compute || !bind->compute->_api) {
    return;
  }

  api = &bind->compute->_api->compute;

  if (binding->bindingType == GPU_BINDING_TEXEL_BUFFER) {
    id texel = mt_texel(bind->native, binding);

    if (!texel)
      bind->valid = false;
    else
      mt_computeTexel(bind->compute, texel, binding->buffer, index);

    return;
  }

  record = mt_bufferDescriptorArray(bind->native,
                                    binding->layoutEntryIndex);

  if (record) {
    mt_bindComputeArgumentBuffer(bind, record, binding);
  } else if (binding->kind == GPUBindKindBuffer && binding->buffer
             && api->buffer) {
    api->buffer(bind->compute, binding->buffer, binding->offset, index);
  } else if (binding->kind == GPUBindKindTexture && binding->textureView
             && api->texture) {
    api->texture(bind->compute, binding->textureView, index);
  } else if (binding->kind == GPUBindKindSampler && binding->sampler
             && api->sampler) {
    api->sampler(bind->compute, binding->sampler, index);
  } else if (binding->kind == GPUBindKindAccelerationStructure
             && binding->accelerationStructure
             && api->accelerationStructure) {
    api->accelerationStructure(bind->compute,
                               binding->accelerationStructure,
                               index);
  }
}

static bool
mt_bindRenderGroup(GPURenderPassEncoder *pass,
                   GPUPipelineLayout    *pipelineLayout,
                   uint32_t              groupIndex,
                   GPUBindGroup         *group,
                   uint32_t              dynamicOffsetCount,
                   const uint32_t       *dynamicOffsets) {
  MTBindContext       ctx;
  GPUBindGroupPriv   *priv;
  MTBindDynamicStatus result;

  priv = group ? group->_priv : NULL;

  /* a group with emulated read-write textures binds their buffers: resolved below */

  if (dynamicOffsetCount == 0u && priv && priv->dynamicOffsetCount == 0u
      && !priv->bindless && !priv->imageBuffers
      && (!group->_native || ((MTBindGroup *)group->_native)->arrayCount == 0u)) {
    return mt_bindRenderGroupStatic(pass, pipelineLayout, groupIndex, group);
  }

  result = mt_bindRenderDynamicBuffers(pass,
                                       pipelineLayout,
                                       groupIndex,
                                       group,
                                       dynamicOffsetCount,
                                       dynamicOffsets);

  if (result != MT_BIND_DYNAMIC_FALLBACK) {
    return result == MT_BIND_DYNAMIC_DONE;
  }

  memset(&ctx, 0, sizeof(ctx));
  ctx.render = pass;
  ctx.native = group ? group->_native : NULL;
  ctx.valid  = true;

  return forEachBindGroupBindingWithDynamicOffsets(pipelineLayout,
                                                   groupIndex,
                                                   group,
                                                   dynamicOffsetCount,
                                                   dynamicOffsets,
                                                   mt_bindRenderBinding,
                                                   &ctx)
         && ctx.valid;
}

#if MT_HAS_METAL4
static bool
mt_bindPlainBuffers(GPUComputePassEncoder *pass,
                    GPUPipelineLayout     *layout,
                    uint32_t               groupIndex,
                    GPUBindGroup          *group) {
  GPUPipelineLayoutPriv *pipeline;
  const MTPlainBuffer   *plain, *end;
  MTComputeEncoder      *enc;
  MTArgumentState       *args;
  const uint32_t        *indices;
  uint32_t               index;

  pipeline = layout ? layout->_priv : NULL;
  enc      = pass ? pass->_priv : NULL;
  if (!pipeline || groupIndex >= pipeline->bindGroupLayoutCount
      || pipeline->bindGroupLayouts[groupIndex] != ((GPUBindGroupPriv *)group->_priv)->layout
      || !pipeline->backendBindings || !(indices = pipeline->backendBindings[groupIndex])
      || !enc || !enc->modern || !(args = enc->arguments) || !args->table)
    return false;

  plain = ((MTBindGroup *)group->_native)->plain;
  for (end = plain + ((MTBindGroup *)group->_native)->plainCount; plain < end; plain++) {
    if ((index = indices[plain->entry]) >= MT_ARGUMENT_BUFFER_COUNT)
      return false;

    mt_setAddress(args, plain->address, index);
    mt_useBuffer(pass->_cmdb, plain->buffer);
  }

  return true;
}
#endif

static bool
mt_bindComputeGroup(GPUComputePassEncoder *pass,
                    GPUPipelineLayout     *pipelineLayout,
                    uint32_t               groupIndex,
                    GPUBindGroup          *group,
                    uint32_t               dynamicOffsetCount,
                    const uint32_t        *dynamicOffsets) {
  MTBindContext ctx;
  MTBindGroup  *native;

  native = group ? group->_native : NULL;
#if MT_HAS_METAL4
  if (native && native->plain && !dynamicOffsetCount)
    return mt_bindPlainBuffers(pass, pipelineLayout, groupIndex, group);
#endif

  memset(&ctx, 0, sizeof(ctx));
  ctx.compute = pass;
  ctx.native  = native;
  ctx.valid   = true;

  return forEachBindGroupBindingWithDynamicOffsets(pipelineLayout,
                                                   groupIndex,
                                                   group,
                                                   dynamicOffsetCount,
                                                   dynamicOffsets,
                                                   mt_bindComputeBinding,
                                                   &ctx)
         && ctx.valid;
}

static void
mt_tileBuffer(GPURenderPassEncoder *pass, GPUBuffer *buffer,
               uint64_t offset, uint32_t index) {
  MTRenderEncoder *native;

  native = pass->_priv;
#if MT_HAS_METAL4
  if (native->modern) {
    mt_setArgumentBuffer(pass->_cmdb, native->tileArguments, buffer, offset, index);
    return;
  }
#endif
  if (@available(macOS 11.0, iOS 11.0, *))
    [native->classic setTileBuffer:(id<MTLBuffer>)buffer->_priv offset:offset atIndex:index];
}

static void
mt_tileBinding(void *context, const GPUBindGroupBindingView *binding) {
  GPUBuffer                dynamicBuffer = {0};
  MTTileBindContext        *ctx;
  MTRenderEncoder          *native;
  MTBufferDescriptorArray  *record;
  uint64_t                 *addresses;
  uint64_t                  bytes, offset;
  uint32_t                  index, recordIndex;

  ctx = context;
  if (!ctx->valid || !(binding->visibility & ctx->pass->_tileSourceStage))
    return;

  native = ctx->pass->_priv;
  index  = binding->binding + binding->arrayIndex;
  record = mt_bufferDescriptorArray(ctx->group, binding->layoutEntryIndex);
  if (binding->bindingType == GPU_BINDING_TEXEL_BUFFER) {
    if (!mt_texel(ctx->group, binding) || index >= MT_ARGUMENT_TEXTURE_COUNT)
      ctx->valid = false;
    else if (ctx->emit)
      mt_rceSetTexel(ctx->pass, 0u, true, mt_texel(ctx->group, binding), binding->buffer, index);
    return;
  }
  if (!ctx->emit) {
    switch (binding->kind) {
      case GPUBindKindBuffer:
        if (!binding->buffer || !binding->buffer->_priv
            || binding->binding >= MT_BIND_GROUP_BUFFER_COUNT
            || binding->arrayIndex >= (binding->arrayCount ? binding->arrayCount : 1u)) {
          ctx->valid = false;
          return;
        }
        if (binding->arrayCount > 1u) {
          if (!record || record->arrayCount != binding->arrayCount
              || !record->argumentBuffer._priv || !binding->buffer->_gpuAddress) {
            ctx->valid = false;
            return;
          }
          if (binding->hasDynamicOffset && binding->arrayIndex == 0u) {
            recordIndex = (uint32_t)(record - ctx->group->arrays);
            bytes = (uint64_t)record->arrayCount * sizeof(*addresses);
            if (recordIndex >= MT_BIND_GROUP_BUFFER_COUNT || bytes > UINT64_MAX - ctx->size) {
              ctx->valid = false;
              return;
            }
            ctx->offsets[recordIndex] = ctx->size;
            ctx->size += bytes;
          }
        }
        break;
      case GPUBindKindTexture:
        if (!binding->textureView || !binding->textureView->_priv
            || index >= MT_ARGUMENT_TEXTURE_COUNT)
          ctx->valid = false;
        break;
      case GPUBindKindSampler:
        if (!binding->sampler || !binding->sampler->_priv || index >= MT_ARGUMENT_SAMPLER_COUNT)
          ctx->valid = false;
        break;
      default:
        ctx->valid = false;
        break;
    }
    return;
  }

  if (binding->kind == GPUBindKindBuffer) {
    if (record) {
      if (binding->hasDynamicOffset) {
        recordIndex = (uint32_t)(record - ctx->group->arrays);
        offset      = ctx->uploadOffset + ctx->offsets[recordIndex];
        addresses   = (uint64_t *)((uint8_t *)ctx->upload.contents + offset);
        addresses[binding->arrayIndex] = mt_bufferAddress(binding);
        if (binding->arrayIndex == 0u) {
          dynamicBuffer._priv     = ctx->upload;
          dynamicBuffer.device    = binding->buffer->device;
          dynamicBuffer.sizeBytes = ctx->upload.length;
          if (@available(macOS 13.0, iOS 16.0, *))
            dynamicBuffer._gpuAddress = ctx->upload.gpuAddress;
          mt_tileBuffer(ctx->pass, &dynamicBuffer, offset, binding->binding);
        }
      } else if (binding->arrayIndex == 0u) {
        mt_tileBuffer(ctx->pass, &record->argumentBuffer, 0u, binding->binding);
      }
#if MT_HAS_METAL4
      if (native->modern) {
        mt_useAllocation(ctx->pass->_cmdb, (id<MTLBuffer>)binding->buffer->_priv);
      } else
#endif
      if (@available(macOS 12.0, iOS 15.0, *)) {
        [native->classic useResource:(id<MTLBuffer>)binding->buffer->_priv
                               usage:mt_resourceUsage(binding->bindingType)
                              stages:MTLRenderStageTile];
      }
    } else {
      mt_tileBuffer(ctx->pass, binding->buffer, binding->offset, index);
    }
  } else if (binding->kind == GPUBindKindTexture) {
#if MT_HAS_METAL4
    if (native->modern) {
      mt_setArgumentTexture(ctx->pass->_cmdb, native->tileArguments, binding->textureView, index);
      return;
    }
#endif
    if (@available(macOS 11.0, iOS 11.0, *))
      [native->classic setTileTexture:(id<MTLTexture>)binding->textureView->_priv atIndex:index];
  } else if (binding->kind == GPUBindKindSampler) {
#if MT_HAS_METAL4
    if (native->modern) {
      mt_setArgumentSampler(ctx->pass->_cmdb, native->tileArguments, binding->sampler, index);
      return;
    }
#endif
    if (@available(macOS 11.0, iOS 11.0, *))
      [native->classic setTileSamplerState:(id<MTLSamplerState>)binding->sampler->_priv atIndex:index];
  }
}

GPU_HIDE
GPUResult
mt_bindTileGroup(GPURenderPassEncoder *pass,
                  uint32_t              groupIndex,
                  GPUBindGroup         *group,
                  uint32_t              dynamicOffsetCount,
                  const uint32_t       *dynamicOffsets) {
  MTTileBindContext ctx = {0};

  ctx.pass  = pass;
  ctx.group = group->_native;
  ctx.valid = true;
  if (!forEachBindGroupBindingWithDynamicOffsets(pass->_tileLayout,
                                                groupIndex, group,
                                                dynamicOffsetCount, dynamicOffsets,
                                                mt_tileBinding, &ctx)
      || !ctx.valid)
    return GPU_ERROR_INVALID_ARGUMENT;

  if (ctx.size
      && (!mt_reserveUpload(pass->_cmdb, ctx.size, sizeof(uint64_t), &ctx.upload, &ctx.uploadOffset)
          || !ctx.upload.contents))
    return GPU_ERROR_OUT_OF_MEMORY;

  ctx.emit = true;
  return forEachBindGroupBindingWithDynamicOffsets(pass->_tileLayout,
                                                   groupIndex, group,
                                                   dynamicOffsetCount, dynamicOffsets,
                                                   mt_tileBinding, &ctx)
           ? GPU_OK : GPU_ERROR_BACKEND_FAILURE;
}

GPU_HIDE
void
mt_initDescriptor(GPUDescriptorApi *api) {
  api->createPipelineLayout = mt_createPipelineLayout;
  api->createBindGroup      = mt_createBindGroup;
  api->updateBindGroup      = mt_updateBindGroup;
  api->destroyBindGroup     = mt_destroyBindGroup;
  api->bindRenderGroup      = mt_bindRenderGroup;
  api->bindComputeGroup     = mt_bindComputeGroup;

  /* Metal's samplers are the shaders' own (constexpr) or set with the
     encoder: an immutable one is set with its group */
  api->immutableSamplersInGroups = true;
}
