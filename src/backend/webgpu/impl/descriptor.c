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
#include "../impl.h"
#include "../../../api/format_internal.h"
#include "../../../api/image_buffer_internal.h"

typedef struct WebGPUBindGroupWrite {
  WGPUBindGroupEntry            *entries;
  WGPUTextureView               *ownedViews;
  const GPUBindGroupLayoutEntry *layoutEntries;
  uint32_t                       ownedViewCount;
  uint32_t                       ownedViewCapacity;
  uint32_t                       layoutEntryCount;
  uint32_t                       capacity;
  uint32_t                       count;
  GPUResult                      result;
  bool                           valid;
} WebGPUBindGroupWrite;

static const WGPUTextureViewDimension webgpu_viewDimensions[] = {
  [GPU_TEXTURE_VIEW_1D]         = WGPUTextureViewDimension_1D,
  [GPU_TEXTURE_VIEW_1D_ARRAY]   = WGPUTextureViewDimension_2DArray,
  [GPU_TEXTURE_VIEW_2D]         = WGPUTextureViewDimension_2D,
  [GPU_TEXTURE_VIEW_2D_ARRAY]   = WGPUTextureViewDimension_2DArray,
  [GPU_TEXTURE_VIEW_CUBE]       = WGPUTextureViewDimension_Cube,
  [GPU_TEXTURE_VIEW_CUBE_ARRAY] = WGPUTextureViewDimension_CubeArray,
  [GPU_TEXTURE_VIEW_3D]         = WGPUTextureViewDimension_3D
};

static const WGPUTextureSampleType webgpu_sampleTypes[] = {
  [GPU_TEXTURE_SAMPLE_TYPE_FLOAT]              = WGPUTextureSampleType_Float,
  [GPU_TEXTURE_SAMPLE_TYPE_UNFILTERABLE_FLOAT] = WGPUTextureSampleType_UnfilterableFloat,
  [GPU_TEXTURE_SAMPLE_TYPE_DEPTH]              = WGPUTextureSampleType_Depth,
  [GPU_TEXTURE_SAMPLE_TYPE_SINT]               = WGPUTextureSampleType_Sint,
  [GPU_TEXTURE_SAMPLE_TYPE_UINT]               = WGPUTextureSampleType_Uint
};

static const WGPUStorageTextureAccess webgpu_storageAccesses[] = {
  [GPU_STORAGE_TEXTURE_ACCESS_WRITE_ONLY] = WGPUStorageTextureAccess_WriteOnly,
  [GPU_STORAGE_TEXTURE_ACCESS_READ_ONLY]  = WGPUStorageTextureAccess_ReadOnly,
  [GPU_STORAGE_TEXTURE_ACCESS_READ_WRITE] = WGPUStorageTextureAccess_ReadWrite
};

static const WGPUSamplerBindingType webgpu_samplerTypes[] = {
  [GPU_SAMPLER_BINDING_FILTERING]     = WGPUSamplerBindingType_Filtering,
  [GPU_SAMPLER_BINDING_NON_FILTERING] = WGPUSamplerBindingType_NonFiltering,
  [GPU_SAMPLER_BINDING_COMPARISON]    = WGPUSamplerBindingType_Comparison
};

static WGPUShaderStage
webgpu_shaderStages(GPUShaderStageFlags stages) {
  WGPUShaderStage           result;
  const GPUShaderStageFlags supported = GPU_SHADER_STAGE_VERTEX_BIT |
                                        GPU_SHADER_STAGE_FRAGMENT_BIT |
                                        GPU_SHADER_STAGE_COMPUTE_BIT;

  if (stages & ~supported) {
    return WGPUShaderStage_None;
  }

  result = WGPUShaderStage_None;

  if (stages & GPU_SHADER_STAGE_VERTEX_BIT)
    result |= WGPUShaderStage_Vertex;

  if (stages & GPU_SHADER_STAGE_FRAGMENT_BIT)
    result |= WGPUShaderStage_Fragment;

  if (stages & GPU_SHADER_STAGE_COMPUTE_BIT)
    result |= WGPUShaderStage_Compute;

  return result;
}

static WGPUTextureViewDimension
webgpu_bindingViewDimension(GPUTextureViewType type) {
  return (uint32_t)type < GPU_ARRAY_LEN(webgpu_viewDimensions)
           ? webgpu_viewDimensions[type]
           : WGPUTextureViewDimension_Undefined;
}

static WGPUTextureSampleType
webgpu_textureSampleType(GPUTextureSampleType type) {
  return (uint32_t)type < GPU_ARRAY_LEN(webgpu_sampleTypes)
           ? webgpu_sampleTypes[type]
           : WGPUTextureSampleType_Undefined;
}

static bool
webgpu_integerCubeBinding(const GPUBindGroupLayoutEntry *entry) {
  GPUTextureSampleType sampleType;
  GPUTextureViewType   viewType;

  if (!entry || entry->bindingType != GPU_BINDING_SAMPLED_TEXTURE) {
    return false;
  }

  sampleType = entry->sampledTexture.sampleType;
  viewType   = entry->sampledTexture.viewType;

  return (sampleType == GPU_TEXTURE_SAMPLE_TYPE_SINT
          || sampleType == GPU_TEXTURE_SAMPLE_TYPE_UINT)
         && (viewType == GPU_TEXTURE_VIEW_CUBE
             || viewType == GPU_TEXTURE_VIEW_CUBE_ARRAY);
}

static WGPUStorageTextureAccess
webgpu_storageTextureAccess(GPUStorageTextureAccess access) {
  return (uint32_t)access < GPU_ARRAY_LEN(webgpu_storageAccesses)
           ? webgpu_storageAccesses[access]
           : WGPUStorageTextureAccess_Undefined;
}

static WGPUSamplerBindingType
webgpu_samplerBindingType(GPUSamplerBindingType type) {
  return (uint32_t)type < GPU_ARRAY_LEN(webgpu_samplerTypes)
           ? webgpu_samplerTypes[type]
           : WGPUSamplerBindingType_Undefined;
}

static bool
webgpu_initLayoutEntry(const GPUDevice               *device,
                       WGPUBindGroupLayoutEntry      *entry,
                       const GPUBindGroupLayoutEntry *source,
                       uint32_t                       binding) {
  if (!entry || !source) {
    return false;
  }

  *entry            = (WGPUBindGroupLayoutEntry) WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
  entry->binding    = binding;
  entry->visibility = webgpu_shaderStages(source->visibility);

  if (entry->visibility == WGPUShaderStage_None) {
    return false;
  }

  switch (source->bindingType) {
    case GPU_BINDING_UNIFORM_BUFFER:
      entry->buffer                  = (WGPUBufferBindingLayout) WGPU_BUFFER_BINDING_LAYOUT_INIT;
      entry->buffer.type             = WGPUBufferBindingType_Uniform;
      entry->buffer.hasDynamicOffset = source->hasDynamicOffset;
      return true;
    case GPU_BINDING_READ_ONLY_STORAGE_BUFFER:
      entry->buffer                  = (WGPUBufferBindingLayout) WGPU_BUFFER_BINDING_LAYOUT_INIT;
      entry->buffer.type             = WGPUBufferBindingType_ReadOnlyStorage;
      entry->buffer.hasDynamicOffset = source->hasDynamicOffset;
      return true;
    case GPU_BINDING_STORAGE_BUFFER:
      entry->buffer                  = (WGPUBufferBindingLayout) WGPU_BUFFER_BINDING_LAYOUT_INIT;
      entry->buffer.type             = WGPUBufferBindingType_Storage;
      entry->buffer.hasDynamicOffset = source->hasDynamicOffset;
      return true;
    case GPU_BINDING_TEXEL_BUFFER:
      /* USL's WGSL reads the texels from a storage array and decodes the format itself */
      entry->buffer      = (WGPUBufferBindingLayout) WGPU_BUFFER_BINDING_LAYOUT_INIT;
      entry->buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
      return true;
    case GPU_BINDING_SAMPLED_TEXTURE:
      entry->texture            = (WGPUTextureBindingLayout) WGPU_TEXTURE_BINDING_LAYOUT_INIT;
      entry->texture.sampleType = webgpu_textureSampleType(source->sampledTexture.sampleType);
      entry->texture.viewDimension = webgpu_integerCubeBinding(source)
                                       ? WGPUTextureViewDimension_2DArray
                                       : webgpu_bindingViewDimension(source->sampledTexture.viewType);
      entry->texture.multisampled  = source->sampledTexture.multisampled;
      return entry->texture.sampleType != WGPUTextureSampleType_Undefined
             && entry->texture.viewDimension != WGPUTextureViewDimension_Undefined;
    case GPU_BINDING_STORAGE_TEXTURE:
      /* a storage texture the device emulates binds its buffer (image_buffer_internal.h) */
      if (deviceEmulatesStorage(device, source->storageTexture.format, source->storageTexture.access)) {
        entry->buffer      = (WGPUBufferBindingLayout) WGPU_BUFFER_BINDING_LAYOUT_INIT;
        entry->buffer.type = WGPUBufferBindingType_Storage;
        return true;
      }

      /* a read-only one the shader samples (no read-only storage of its
       * format here): loads alone, so any float format binds unfilterable */
      if (deviceSamplesStorageReads(device, source->storageTexture.format, source->storageTexture.access)) {
        entry->texture               = (WGPUTextureBindingLayout) WGPU_TEXTURE_BINDING_LAYOUT_INIT;
        entry->texture.sampleType    = formatNumericType(source->storageTexture.format) == GPU_FORMAT_NUMERIC_UINT
                                         ? WGPUTextureSampleType_Uint
                                       : formatNumericType(source->storageTexture.format) == GPU_FORMAT_NUMERIC_SINT
                                         ? WGPUTextureSampleType_Sint
                                         : WGPUTextureSampleType_UnfilterableFloat;
        entry->texture.viewDimension = webgpu_bindingViewDimension(source->storageTexture.viewType);
        return entry->texture.viewDimension != WGPUTextureViewDimension_Undefined;
      }

      entry->storageTexture               = (WGPUStorageTextureBindingLayout) WGPU_STORAGE_TEXTURE_BINDING_LAYOUT_INIT;
      entry->storageTexture.access        = webgpu_storageTextureAccess(source->storageTexture.access);
      entry->storageTexture.format        = webgpuFormat(source->storageTexture.format);
      entry->storageTexture.viewDimension = webgpu_bindingViewDimension(source->storageTexture.viewType);
      return entry->storageTexture.access != WGPUStorageTextureAccess_Undefined
             && entry->storageTexture.format != WGPUTextureFormat_Undefined
             && entry->storageTexture.viewDimension != WGPUTextureViewDimension_Undefined;
    case GPU_BINDING_SAMPLER:
      entry->sampler      = (WGPUSamplerBindingLayout) WGPU_SAMPLER_BINDING_LAYOUT_INIT;
      entry->sampler.type = webgpu_samplerBindingType(source->sampler.type);
      return entry->sampler.type != WGPUSamplerBindingType_Undefined;
    default:
      return false;
  }
}

static GPUResult
webgpu_createBindGroupLayout(GPUDevice          *device,
                             GPUBindGroupLayout *layout) {
  WGPUBindGroupLayoutDescriptor  descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  WGPUBindGroupLayoutEntry      *nativeEntries;
  const GPUBindGroupLayoutEntry *entries;
  const uint32_t                *backendBindings;
  GPUBindGroupLayoutWebGPU      *state;
  GPUDeviceWebGPU               *native;
  WGPUSampler                    sampler;
  size_t                         stateSize;
  GPUResult                      result;
  uint32_t                       count;
  uint32_t                       backendBindingCount;
  uint32_t                       immutableCount;
  uint32_t                       nativeCount;
  uint32_t                       countIndex;
  uint32_t                       entryIndex;
  uint32_t                       ai;
  uint32_t                       nativeBinding;
  uint32_t                       cleanupIndex;
  bool                           vertexWritable;

  native          = webgpuDevice(device);
  entries         = getBindGroupLayoutBackendEntries(layout, &count);
  backendBindings = getBindGroupLayoutBackendBindings(layout,
                                                      &backendBindingCount);

  if (!native || !native->device || (count > 0u && !entries)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (count != backendBindingCount || (count > 0u && !backendBindings)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  immutableCount = 0u;
  nativeCount    = 0u;
#if GPU_WEBGPU_PROVIDER_WGPU_NATIVE
  vertexWritable = wgpuDeviceHasFeature(native->device,
                                         (WGPUFeatureName)WGPUNativeFeature_VertexWritableStorage);
#else
  vertexWritable = false;
#endif

  for (countIndex = 0u; countIndex < count; countIndex++) {
    if ((entries[countIndex].visibility & GPU_SHADER_STAGE_VERTEX_BIT) != 0u
        && (entries[countIndex].bindingType == GPU_BINDING_STORAGE_BUFFER
            || (entries[countIndex].bindingType == GPU_BINDING_STORAGE_TEXTURE
                && entries[countIndex].storageTexture.access != GPU_STORAGE_TEXTURE_ACCESS_READ_ONLY))
        && !vertexWritable) {
      return GPU_ERROR_UNSUPPORTED;
    }

#if GPU_WEBGPU_PROVIDER_WGPU_NATIVE
    if (entries[countIndex].bindingType == GPU_BINDING_STORAGE_TEXTURE
        && entries[countIndex].storageTexture.access != GPU_STORAGE_TEXTURE_ACCESS_WRITE_ONLY
        && !deviceEmulatesReadWrite(device, entries[countIndex].storageTexture.format)
        && !deviceSamplesStorageReads(device, entries[countIndex].storageTexture.format,
                                      entries[countIndex].storageTexture.access)
        && !wgpuDeviceHasFeature(native->device,
                                  (WGPUFeatureName)WGPUNativeFeature_TextureAdapterSpecificFormatFeatures)) {
      return GPU_ERROR_UNSUPPORTED;
    }
#endif

    if (entries[countIndex].arrayCount > UINT32_MAX - nativeCount
        || (entries[countIndex].immutableSampler
            && entries[countIndex].arrayCount > UINT32_MAX - immutableCount)) {
      return GPU_ERROR_OUT_OF_MEMORY;
    }

    nativeCount += entries[countIndex].arrayCount;

    if (entries[countIndex].immutableSampler) {
      immutableCount += entries[countIndex].arrayCount;
    }
  }

  if ((size_t)immutableCount >
      (SIZE_MAX - sizeof(*state)) / sizeof(*state->immutableSamplers)) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  stateSize     = sizeof(*state) +
                  (size_t)immutableCount * sizeof(*state->immutableSamplers);
  state         = calloc(1, stateSize);
  nativeEntries = nativeCount
                    ? calloc(nativeCount, sizeof(*nativeEntries))
                    : NULL;
  result        = GPU_ERROR_BACKEND_FAILURE;

  if (!state || (nativeCount > 0u && !nativeEntries)) {
    free(state);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  state->immutableSamplers = immutableCount ? (WGPUSampler *)(state + 1) : NULL;
  state->nativeEntryCount  = nativeCount;

  nativeCount = 0u;

  for (entryIndex = 0u; entryIndex < count; entryIndex++) {
    for (ai = 0u; ai < entries[entryIndex].arrayCount; ai++) {
      if (backendBindings[entryIndex] > UINT32_MAX - ai) {
        goto unsupported;
      }

      nativeBinding = backendBindings[entryIndex] + ai;

      if (!webgpu_initLayoutEntry(device,
                                  &nativeEntries[nativeCount++],
                                  &entries[entryIndex],
                                  nativeBinding)) {
        goto unsupported;
      }

      if (entries[entryIndex].immutableSampler) {
        if (entries[entryIndex].bindingType != GPU_BINDING_SAMPLER) {
          goto unsupported;
        }

        if (!(sampler = webgpuCreateSampler(device,
                                            &entries[entryIndex].immutableSamplerDesc,
                                            NULL,
                                            NULL))) {
          goto fail;
        }

        state->immutableSamplers[state->immutableSamplerCount++] = sampler;
      }
    }
  }

  descriptor.entryCount = nativeCount;
  descriptor.entries    = nativeEntries;

  if (!(state->layout = wgpuDeviceCreateBindGroupLayout(native->device,
                                                        &descriptor))) {
    goto fail;
  }

  free(nativeEntries);
  layout->_native = state;

  return GPU_OK;

unsupported:
  result = GPU_ERROR_UNSUPPORTED;

fail:
  for (cleanupIndex = 0u; cleanupIndex < state->immutableSamplerCount; cleanupIndex++) {
    wgpuSamplerRelease(state->immutableSamplers[cleanupIndex]);
  }

  free(nativeEntries);
  free(state);
  return result;
}

static void
webgpu_destroyBindGroupLayout(GPUBindGroupLayout *layout) {
  GPUBindGroupLayoutWebGPU *state;
  uint32_t                  i;

  state = layout ? layout->_native : NULL;

  if (!state) {
    return;
  }

  for (i = 0u; i < state->immutableSamplerCount; i++) {
    wgpuSamplerRelease(state->immutableSamplers[i]);
  }

  if (state->layout) {
    wgpuBindGroupLayoutRelease(state->layout);
  }

  free(state);
  layout->_native = NULL;
}

static GPUResult
webgpu_createPipelineLayout(GPUDevice *device, GPUPipelineLayout *layout) {
  GPUPipelineLayoutWebGPU state;
  uint32_t                groupCount;
  uint32_t                requiredGroupMask;
  GPUResult               result;

  getPipelineLayoutGroups(layout, &groupCount);

  requiredGroupMask = groupCount > 0u ? (1u << groupCount) - 1u : 0u;
  result            = webgpuCreatePipelineLayout(device,
                                                 layout,
                                                 requiredGroupMask,
                                                 0u,
                                                 &state);

  if (result != GPU_OK) {
    return result;
  }

  layout->_native = state.layout;
  state.layout    = NULL;
  webgpuDestroyPipelineLayout(&state);

  return GPU_OK;
}

static void
webgpu_destroyPipelineLayout(GPUPipelineLayout *layout) {
  if (layout && layout->_native) {
    wgpuPipelineLayoutRelease(layout->_native);
    layout->_native = NULL;
  }
}

static bool
webgpu_layoutIsImmutableOnly(GPUBindGroupLayout *layout) {
  const GPUBindGroupLayoutEntry *entries;
  uint32_t                       count;
  uint32_t                       i;

  entries = getBindGroupLayoutBackendEntries(layout, &count);

  if (!entries || count == 0u) {
    return false;
  }

  for (i = 0u; i < count; i++) {
    if (!entries[i].immutableSampler
        || entries[i].bindingType != GPU_BINDING_SAMPLER) {
      return false;
    }
  }

  return true;
}

static WGPUBindGroup
webgpu_createImmutableOnlyGroup(GPUDevice          *device,
                                GPUBindGroupLayout *layout) {
  WGPUBindGroupDescriptor        descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  const GPUBindGroupLayoutEntry *entries;
  const uint32_t                *backendBindings;
  GPUBindGroupLayoutWebGPU      *state;
  GPUDeviceWebGPU               *native;
  WGPUBindGroupEntry            *nativeEntries;
  WGPUBindGroup                  result;
  uint32_t                       backendBindingCount;
  uint32_t                       count;
  uint32_t                       cursor;
  uint32_t                       i;
  uint32_t                       ai;

  native          = webgpuDevice(device);
  state           = layout ? layout->_native : NULL;
  entries         = getBindGroupLayoutBackendEntries(layout, &count);
  backendBindings = getBindGroupLayoutBackendBindings(layout,
                                                      &backendBindingCount);

  if (!native || !native->device || !state || !state->layout
      || !webgpu_layoutIsImmutableOnly(layout)
      || count != backendBindingCount
      || state->nativeEntryCount != state->immutableSamplerCount) {
    return NULL;
  }

  nativeEntries = state->nativeEntryCount
                    ? calloc(state->nativeEntryCount, sizeof(*nativeEntries))
                    : NULL;

  if (state->nativeEntryCount > 0u && !nativeEntries) {
    return NULL;
  }

  cursor = 0u;

  for (i = 0u; i < count; i++) {
    for (ai = 0u; ai < entries[i].arrayCount; ai++) {
      if (cursor >= state->nativeEntryCount
          || backendBindings[i] > UINT32_MAX - ai) {
        free(nativeEntries);
        return NULL;
      }

      nativeEntries[cursor]         = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;
      nativeEntries[cursor].binding = backendBindings[i] + ai;
      nativeEntries[cursor].sampler = state->immutableSamplers[cursor];
      cursor++;
    }
  }

  if (cursor != state->nativeEntryCount) {
    free(nativeEntries);
    return NULL;
  }

  descriptor.layout     = state->layout;
  descriptor.entryCount = cursor;
  descriptor.entries    = nativeEntries;
  result                = wgpuDeviceCreateBindGroup(native->device, &descriptor);
  free(nativeEntries);
  return result;
}

static void
webgpu_writeBindGroupEntry(void                          *context,
                           const GPUBindGroupBindingView *binding) {
  WGPUTextureView                textureView;
  WebGPUBindGroupWrite          *write;
  WGPUBindGroupEntry            *entry;
  const GPUBindGroupLayoutEntry *layoutEntry;
  GPUTextureView                *view;
  GPUTexture                    *texture;

  write = context;

  if (!write || !binding || !write->valid
      || write->count >= write->capacity
      || binding->binding > UINT32_MAX - binding->arrayIndex) {
    if (write) {
      write->valid = false;
    }
    return;
  }

  entry          = &write->entries[write->count++];
  *entry         = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;
  entry->binding = binding->binding + binding->arrayIndex;

  switch (binding->kind) {
    case GPUBindKindBuffer:
      if (!binding->buffer || !binding->buffer->_priv) {
        write->valid = false;
        return;
      }

      entry->buffer = binding->buffer->_priv;
      entry->offset = binding->offset;
      entry->size   = binding->size;

      /* a view of 8- or 16-bit texels: whole words, as the storage array reads them */
      if (binding->bindingType == GPU_BINDING_TEXEL_BUFFER && (entry->size & 3u) != 0u
          && entry->offset + ((entry->size + 3u) & ~(uint64_t)3u) <= binding->buffer->sizeBytes) {
        entry->size = (entry->size + 3u) & ~(uint64_t)3u;
      }
      break;
    case GPUBindKindTexture:
      if (!binding->textureView || !binding->textureView->_priv) {
        write->valid = false;
        return;
      }

      textureView = binding->textureView->_priv;
      layoutEntry = binding->layoutEntryIndex < write->layoutEntryCount
                      ? &write->layoutEntries[binding->layoutEntryIndex]
                      : NULL;

      if (webgpu_integerCubeBinding(layoutEntry)) {
        WGPUTextureViewDescriptor descriptor = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;

        view    = binding->textureView;
        texture = view->_texture;

        if (!write->ownedViews
            || write->ownedViewCount >= write->ownedViewCapacity
            || !texture || !texture->_priv) {
          write->valid = false;
          return;
        }

        descriptor.format          = webgpuFormat(view->format);
        descriptor.dimension       = WGPUTextureViewDimension_2DArray;
        descriptor.baseMipLevel    = view->baseMipLevel;
        descriptor.mipLevelCount   = view->mipLevelCount;
        descriptor.baseArrayLayer  = view->baseArrayLayer;
        descriptor.arrayLayerCount = view->arrayLayerCount;
        descriptor.aspect          = WGPUTextureAspect_All;

        if (!(textureView = wgpuTextureCreateView(texture->_priv, &descriptor))) {
          write->result = GPU_ERROR_BACKEND_FAILURE;
          write->valid  = false;
          return;
        }

        write->ownedViews[write->ownedViewCount++] = textureView;
      }

      entry->textureView = textureView;
      break;
    case GPUBindKindSampler:
      if (!binding->sampler || !binding->sampler->_priv) {
        write->valid = false;
        return;
      }

      entry->sampler = binding->sampler->_priv;
      break;
    default:
      write->valid = false;
      break;
  }
}

static GPUResult
webgpu_createBindGroup(GPUDevice *device, GPUBindGroup *group) {
  WGPUBindGroupDescriptor        descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  WebGPUBindGroupWrite           write;
  WGPUBindGroupEntry            *entries;
  WGPUTextureView               *ownedViews;
  GPUBindGroupLayout            *layout;
  GPUBindGroupLayoutWebGPU      *layoutState;
  const GPUBindGroupLayoutEntry *layoutEntries;
  const uint32_t                *backendBindings;
  GPUDeviceWebGPU               *native;
  WGPUBindGroupEntry            *entry;
  size_t                         scratchSize;
  uint32_t                       count;
  uint32_t                       backendBindingCount;
  uint32_t                       nativeCount;
  uint32_t                       immutableCursor;
  uint32_t                       bindingIndex;
  uint32_t                       ai;
  uint32_t                       cleanupIndex;

  native          = webgpuDevice(device);
  layout          = bindGroupGetLayout(group);
  layoutEntries   = getBindGroupLayoutBackendEntries(layout, &count);
  backendBindings = getBindGroupLayoutBackendBindings(layout,
                                                      &backendBindingCount);
  layoutState     = layout ? layout->_native : NULL;

  if (!native || !native->device || !layout || !layoutState
      || !layoutState->layout || (count > 0u && !layoutEntries)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (count != backendBindingCount || (count > 0u && !backendBindings)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  nativeCount = layoutState->nativeEntryCount;

  if ((size_t)nativeCount >
      SIZE_MAX / (sizeof(*entries) + sizeof(*ownedViews))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  scratchSize = (size_t)nativeCount *
                (sizeof(*entries) + sizeof(*ownedViews));
  entries    = nativeCount ? calloc(1, scratchSize) : NULL;
  ownedViews = entries ? (WGPUTextureView *)(entries + nativeCount) : NULL;

  if (nativeCount > 0u && !entries) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  write.entries           = entries;
  write.ownedViews        = ownedViews;
  write.layoutEntries     = layoutEntries;
  write.ownedViewCount    = 0u;
  write.ownedViewCapacity = nativeCount;
  write.layoutEntryCount  = count;
  write.capacity          = nativeCount;
  write.count             = 0u;
  write.result            = GPU_OK;
  write.valid             = true;
  immutableCursor         = 0u;

  for (bindingIndex = 0u; bindingIndex < count; bindingIndex++) {
    if (!layoutEntries[bindingIndex].immutableSampler) {
      continue;
    }

    for (ai = 0u; ai < layoutEntries[bindingIndex].arrayCount; ai++) {
      if (immutableCursor >= layoutState->immutableSamplerCount
          || write.count >= write.capacity
          || backendBindings[bindingIndex] > UINT32_MAX - ai) {
        write.valid = false;
        break;
      }

      entry          = &write.entries[write.count++];
      *entry         = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;
      entry->binding = backendBindings[bindingIndex] + ai;
      entry->sampler = layoutState->immutableSamplers[immutableCursor++];
    }

    if (!write.valid)
      break;
  }

  if (!forEachBindGroupBinding(group,
                               webgpu_writeBindGroupEntry,
                               &write)
      || !write.valid || write.count != nativeCount
      || immutableCursor != layoutState->immutableSamplerCount) {
    for (cleanupIndex = 0u; cleanupIndex < write.ownedViewCount; cleanupIndex++) {
      wgpuTextureViewRelease(ownedViews[cleanupIndex]);
    }

    free(entries);
    return write.result != GPU_OK ? write.result : GPU_ERROR_UNSUPPORTED;
  }

  descriptor.layout     = layoutState->layout;
  descriptor.entryCount = write.count;
  descriptor.entries    = entries;
  group->_native        = wgpuDeviceCreateBindGroup(native->device, &descriptor);

  for (uint32_t i = 0u; i < write.ownedViewCount; i++) {
    wgpuTextureViewRelease(ownedViews[i]);
  }

  free(entries);
  return group->_native ? GPU_OK : GPU_ERROR_BACKEND_FAILURE;
}

static bool
webgpu_updateBindGroup(GPUBindGroup            *group,
                       uint32_t                 entryCount,
                       const GPUBindGroupEntry *entries) {
  GPU__UNUSED(group);
  GPU__UNUSED(entryCount);
  GPU__UNUSED(entries);
  return false;
}

static void
webgpu_destroyBindGroup(GPUBindGroup *group) {
  if (group && group->_native) {
    wgpuBindGroupRelease(group->_native);
    group->_native = NULL;
  }
}

static bool
webgpu_bindRenderGroup(GPURenderPassEncoder *pass,
                       GPUPipelineLayout    *pipelineLayout,
                       uint32_t              groupIndex,
                       GPUBindGroup         *group,
                       uint32_t              dynamicOffsetCount,
                       const uint32_t       *dynamicOffsets) {
  GPUCommandWebGPU *command;

  GPU__UNUSED(pipelineLayout);
  command = pass ? pass->_priv : NULL;

  if (!command || !command->renderEncoder || !group || !group->_native) {
    return false;
  }

  wgpuRenderPassEncoderSetBindGroup(command->renderEncoder,
                                    groupIndex,
                                    group->_native,
                                    dynamicOffsetCount,
                                    dynamicOffsets);

  return true;
}

static bool
webgpu_bindComputeGroup(GPUComputePassEncoder *pass,
                        GPUPipelineLayout     *pipelineLayout,
                        uint32_t               groupIndex,
                        GPUBindGroup          *group,
                        uint32_t               dynamicOffsetCount,
                        const uint32_t        *dynamicOffsets) {
  GPUCommandWebGPU *command;

  GPU__UNUSED(pipelineLayout);
  command = pass ? pass->_priv : NULL;

  if (!command || !command->computeEncoder || !group || !group->_native) {
    return false;
  }

  wgpuComputePassEncoderSetBindGroup(command->computeEncoder,
                                     groupIndex,
                                     group->_native,
                                     dynamicOffsetCount,
                                     dynamicOffsets);

  return true;
}

GPUResult
webgpuInitPushConstants(GPUDeviceWebGPU *device) {
  WGPUBindGroupLayoutDescriptor descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  WGPUBindGroupLayoutEntry      entry      = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;

  if (!device || !device->device) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (device->pushConstantLayout) {
    return GPU_OK;
  }

  entry.binding                 = GPU_WEBGPU_PUSH_CONSTANT_BINDING;
  entry.visibility              = WGPUShaderStage_Vertex |
                                  WGPUShaderStage_Fragment |
                                  WGPUShaderStage_Compute;
  entry.buffer                  = (WGPUBufferBindingLayout)WGPU_BUFFER_BINDING_LAYOUT_INIT;
  entry.buffer.type             = WGPUBufferBindingType_Uniform;
  entry.buffer.hasDynamicOffset = true;
  entry.buffer.minBindingSize   = GPU_WEBGPU_PUSH_CONSTANT_ALIGNMENT;
  descriptor.label              = webgpuString("gpu-push-constants");
  descriptor.entryCount         = 1u;
  descriptor.entries            = &entry;
  device->pushConstantLayout    = wgpuDeviceCreateBindGroupLayout(device->device, &descriptor);

  return device->pushConstantLayout ? GPU_OK : GPU_ERROR_BACKEND_FAILURE;
}

void
webgpuDestroyPushConstants(GPUDeviceWebGPU *device) {
  GPUCommandWebGPU *command;
  uint32_t          i;

  if (!device) {
    return;
  }

  for (i = 0u; i < GPU_WEBGPU_COMMAND_SLOT_COUNT; i++) {
    command = &device->commands[i];

    if (command->pushConstantGroup) {
      wgpuBindGroupRelease(command->pushConstantGroup);
      command->pushConstantGroup = NULL;
    }

    if (command->pushConstantBuffer) {
      wgpuBufferDestroy(command->pushConstantBuffer);
      wgpuBufferRelease(command->pushConstantBuffer);
      command->pushConstantBuffer = NULL;
    }

    command->pushConstantCursor = 0u;
  }

  if (device->pushConstantLayout) {
    wgpuBindGroupLayoutRelease(device->pushConstantLayout);
    device->pushConstantLayout = NULL;
  }
}

bool
webgpuUploadPushConstants(GPUCommandWebGPU *command,
                          const void       *data,
                          uint32_t          sizeBytes,
                          uint32_t         *outDynamicOffset) {
  WGPUBufferDescriptor    bufferInfo = WGPU_BUFFER_DESCRIPTOR_INIT;
  WGPUBindGroupDescriptor groupInfo  = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  WGPUBindGroupEntry      entry      = WGPU_BIND_GROUP_ENTRY_INIT;
  GPUDeviceWebGPU        *device;
  uint32_t                offset;

  device = webgpuDevice(commandBufferDevice(command ? &command->command : NULL));

  if (!command || !device || !device->device || !device->queue
      || !device->pushConstantLayout || !data || !outDynamicOffset
      || sizeBytes == 0u
      || sizeBytes > GPU_WEBGPU_PUSH_CONSTANT_ALIGNMENT) {
    return false;
  }

  if (!command->pushConstantBuffer) {
    bufferInfo.label = webgpuString("gpu-push-constant-upload");
    bufferInfo.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    bufferInfo.size  = GPU_WEBGPU_PUSH_CONSTANT_CAPACITY;

    if (!(command->pushConstantBuffer = wgpuDeviceCreateBuffer(device->device, &bufferInfo))) {
      return false;
    }

    entry.binding        = GPU_WEBGPU_PUSH_CONSTANT_BINDING;
    entry.buffer         = command->pushConstantBuffer;
    entry.offset         = 0u;
    entry.size           = GPU_WEBGPU_PUSH_CONSTANT_ALIGNMENT;
    groupInfo.label      = webgpuString("gpu-push-constant-group");
    groupInfo.layout     = device->pushConstantLayout;
    groupInfo.entryCount = 1u;
    groupInfo.entries    = &entry;

    if (!(command->pushConstantGroup = wgpuDeviceCreateBindGroup(device->device, &groupInfo))) {
      wgpuBufferDestroy(command->pushConstantBuffer);
      wgpuBufferRelease(command->pushConstantBuffer);
      command->pushConstantBuffer = NULL;
      return false;
    }
  }

  offset = command->pushConstantCursor;

  if (offset > GPU_WEBGPU_PUSH_CONSTANT_CAPACITY -
                 GPU_WEBGPU_PUSH_CONSTANT_ALIGNMENT) {
    deviceReportError(commandBufferDevice(&command->command),
                      GPU_DEVICE_ERROR_OUT_OF_MEMORY,
                      GPU_DEVICE_LOST_REASON_UNKNOWN,
                      GPU_ERROR_OUT_OF_MEMORY,
                      "WebGPU push-constant upload ring exhausted");
    return false;
  }

  wgpuQueueWriteBuffer(device->queue,
                       command->pushConstantBuffer,
                       offset,
                       data,
                       sizeBytes);
  command->pushConstantCursor += GPU_WEBGPU_PUSH_CONSTANT_ALIGNMENT;
  *outDynamicOffset = offset;

  return true;
}

GPUResult
webgpuCreatePipelineLayout(GPUDevice               *device,
                           GPUPipelineLayout       *logicalLayout,
                           uint32_t                 requiredGroupMask,
                           uint32_t                 automaticGroupMask,
                           GPUPipelineLayoutWebGPU *outLayout) {
  WGPUPipelineLayoutDescriptor  descriptor      = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  WGPUBindGroupLayoutDescriptor emptyLayoutInfo = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  WGPUBindGroupDescriptor       emptyGroupInfo  = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  WGPUBindGroupLayout           nativeGroups[GPU_ENCODER_MAX_BIND_GROUPS];
  WGPUBindGroupLayout           emptyLayouts[GPU_ENCODER_MAX_BIND_GROUPS];
  GPUBindGroupLayout    *const *groups;
  GPUDeviceWebGPU              *native;
  GPUBindGroupLayoutWebGPU     *requiredGroup;
  GPUBindGroupLayoutWebGPU     *automaticGroup;
  uint32_t                      groupCount;
  uint32_t                      logicalGroupCount;
  uint32_t                      pushConstantSize;
  GPUShaderStageFlags           pushConstantStages;
  uint32_t                      activeIndex;
  const GPUShaderStageFlags     supportedStages = GPU_SHADER_STAGE_VERTEX_BIT |
                                                  GPU_SHADER_STAGE_FRAGMENT_BIT |
                                                  GPU_SHADER_STAGE_COMPUTE_BIT;
  uint32_t                      groupIndex;
  uint32_t                      releaseIndex;
  uint32_t                      cleanupIndex;

  if (!outLayout) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  memset(outLayout, 0, sizeof(*outLayout));
  memset(nativeGroups, 0, sizeof(nativeGroups));
  memset(emptyLayouts, 0, sizeof(emptyLayouts));
  native = webgpuDevice(device);
  groups = getPipelineLayoutGroups(logicalLayout, &logicalGroupCount);
  getPipelineLayoutPushConstants(logicalLayout,
                                 &pushConstantSize,
                                 &pushConstantStages);

  if (!native || !native->device || !logicalLayout
      || (logicalGroupCount > 0u && !groups)
      || ((requiredGroupMask | automaticGroupMask) >>
        GPU_ENCODER_MAX_BIND_GROUPS) != 0u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  groupCount = 0u;

  for (activeIndex = 0u; activeIndex < GPU_ENCODER_MAX_BIND_GROUPS; activeIndex++) {
    if (((requiredGroupMask | automaticGroupMask) & (1u << activeIndex)) != 0u) {
      groupCount = activeIndex + 1u;
    }
  }

  if (groupCount > logicalGroupCount) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  for (uint32_t i = 0u; i < logicalGroupCount; i++) {
    if ((automaticGroupMask & (1u << i)) != 0u
        && (!groups[i] || !webgpu_layoutIsImmutableOnly(groups[i]))) {
      return GPU_ERROR_UNSUPPORTED;
    }
  }

  if (pushConstantSize > 0u) {
    if (!native->pushConstantLayout
        || pushConstantSize > GPU_WEBGPU_PUSH_CONSTANT_ALIGNMENT
        || (pushConstantStages & ~supportedStages) != 0u
        || logicalGroupCount > GPU_WEBGPU_PUSH_CONSTANT_GROUP
        || ((requiredGroupMask | automaticGroupMask) &
          (1u << GPU_WEBGPU_PUSH_CONSTANT_GROUP)) != 0u) {
      return GPU_ERROR_UNSUPPORTED;
    }

    groupCount                       = GPU_WEBGPU_PUSH_CONSTANT_GROUP + 1u;
    outLayout->pushConstantSizeBytes = pushConstantSize;
  }

  for (groupIndex = 0u; groupIndex < groupCount; groupIndex++) {
    if (pushConstantSize > 0u
        && groupIndex == GPU_WEBGPU_PUSH_CONSTANT_GROUP) {
      nativeGroups[groupIndex] = native->pushConstantLayout;
      continue;
    }

    if ((requiredGroupMask & (1u << groupIndex)) != 0u) {
      requiredGroup            = groups[groupIndex] ? groups[groupIndex]->_native : NULL;
      nativeGroups[groupIndex] = requiredGroup ? requiredGroup->layout : NULL;

      if (!nativeGroups[groupIndex]) {
        goto fail;
      }

      continue;
    }

    if ((automaticGroupMask & (1u << groupIndex)) != 0u) {
      automaticGroup = groups[groupIndex]->_native;

      nativeGroups[groupIndex]               = automaticGroup ? automaticGroup->layout : NULL;
      outLayout->automaticGroups[groupIndex] = webgpu_createImmutableOnlyGroup(device, groups[groupIndex]);

      if (!nativeGroups[groupIndex] || !outLayout->automaticGroups[groupIndex]) {
        goto fail;
      }

      outLayout->automaticGroupMask |= 1u << groupIndex;
      continue;
    }

    if (!(emptyLayouts[groupIndex] = wgpuDeviceCreateBindGroupLayout(native->device,
                                                                     &emptyLayoutInfo))) {
      goto fail;
    }

    nativeGroups[groupIndex] = emptyLayouts[groupIndex];
    emptyGroupInfo.layout    = emptyLayouts[groupIndex];

    if (!(outLayout->automaticGroups[groupIndex] = wgpuDeviceCreateBindGroup(native->device,
                                                                             &emptyGroupInfo))) {
      goto fail;
    }

    outLayout->automaticGroupMask |= 1u << groupIndex;
  }

  descriptor.bindGroupLayoutCount = groupCount;
  descriptor.bindGroupLayouts     = groupCount ? nativeGroups : NULL;
  outLayout->layout               = wgpuDeviceCreatePipelineLayout(native->device,
                                                                   &descriptor);

  for (releaseIndex = 0u; releaseIndex < groupCount; releaseIndex++) {
    if (emptyLayouts[releaseIndex]) {
      wgpuBindGroupLayoutRelease(emptyLayouts[releaseIndex]);
    }
  }

  if (!outLayout->layout) {
    webgpuDestroyPipelineLayout(outLayout);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  return GPU_OK;

fail:
  for (cleanupIndex = 0u; cleanupIndex < groupCount; cleanupIndex++) {
    if (outLayout->automaticGroups[cleanupIndex]) {
      wgpuBindGroupRelease(outLayout->automaticGroups[cleanupIndex]);
    }

    if (emptyLayouts[cleanupIndex]) {
      wgpuBindGroupLayoutRelease(emptyLayouts[cleanupIndex]);
    }
  }

  memset(outLayout, 0, sizeof(*outLayout));
  return GPU_ERROR_BACKEND_FAILURE;
}

void
webgpuDestroyPipelineLayout(GPUPipelineLayoutWebGPU *layout) {
  uint32_t i;

  if (!layout) {
    return;
  }

  for (i = 0u; i < GPU_ENCODER_MAX_BIND_GROUPS; i++) {
    if (layout->automaticGroups[i]) {
      wgpuBindGroupRelease(layout->automaticGroups[i]);
    }
  }

  if (layout->layout) {
    wgpuPipelineLayoutRelease(layout->layout);
  }

  memset(layout, 0, sizeof(*layout));
}

void
webgpuBindRenderAutomaticGroups(GPURenderPassEncoder          *pass,
                                const GPUPipelineLayoutWebGPU *layout) {
  GPUCommandWebGPU *command;
  uint32_t          i;

  command = webgpuCommand(pass ? pass->_cmdb : NULL);

  if (!command || !command->renderEncoder || !layout) {
    return;
  }

  for (i = 0u; i < GPU_ENCODER_MAX_BIND_GROUPS; i++) {
    if ((layout->automaticGroupMask & (1u << i)) != 0u) {
      wgpuRenderPassEncoderSetBindGroup(command->renderEncoder,
                                        i,
                                        layout->automaticGroups[i],
                                        0u,
                                        NULL);
    }
  }
}

void
webgpuBindComputeAutomaticGroups(GPUComputePassEncoder         *pass,
                                 const GPUPipelineLayoutWebGPU *layout) {
  GPUCommandWebGPU *command;
  uint32_t          i;

  command = webgpuCommand(pass ? pass->_cmdb : NULL);

  if (!command || !command->computeEncoder || !layout) {
    return;
  }

  for (i = 0u; i < GPU_ENCODER_MAX_BIND_GROUPS; i++) {
    if ((layout->automaticGroupMask & (1u << i)) != 0u) {
      wgpuComputePassEncoderSetBindGroup(command->computeEncoder,
                                         i,
                                         layout->automaticGroups[i],
                                         0u,
                                         NULL);
    }
  }
}

void
webgpu_initDescriptor(GPUDescriptorApi *api) {
  api->createBindGroupLayout  = webgpu_createBindGroupLayout;
  api->destroyBindGroupLayout = webgpu_destroyBindGroupLayout;
  api->createPipelineLayout   = webgpu_createPipelineLayout;
  api->destroyPipelineLayout  = webgpu_destroyPipelineLayout;
  api->createBindGroup        = webgpu_createBindGroup;
  api->updateBindGroup        = webgpu_updateBindGroup;
  api->destroyBindGroup       = webgpu_destroyBindGroup;
  api->bindRenderGroup        = webgpu_bindRenderGroup;
  api->bindComputeGroup       = webgpu_bindComputeGroup;
}
