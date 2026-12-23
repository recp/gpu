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

#ifndef gpu_bindgroup_h
#define gpu_bindgroup_h
#ifdef __cplusplus
extern "C" {
#endif

#include "common.h"
#include "cmdqueue.h"
#include "sampler.h"
#include "texture.h"

typedef struct GPUBuffer                   GPUBuffer;
typedef struct GPUDevice                   GPUDevice;
typedef struct GPUShaderLibrary            GPUShaderLibrary;
typedef struct GPUSampler                  GPUSampler;
typedef struct GPUBindGroupLayout          GPUBindGroupLayout;
typedef struct GPUBindGroup                GPUBindGroup;
typedef struct GPUPipelineLayout           GPUPipelineLayout;
typedef struct GPUAccelerationStructureEXT GPUAccelerationStructureEXT;
typedef struct GPUSamplerFeedbackMapEXT    GPUSamplerFeedbackMapEXT;

#ifndef GPU_RENDER_ENCODER_TYPES_DEFINED
#define GPU_RENDER_ENCODER_TYPES_DEFINED
typedef struct GPURenderPassEncoder GPURenderPassEncoder;
#endif

typedef enum GPUTextureSampleType {
  GPU_TEXTURE_SAMPLE_TYPE_FLOAT              = 0,
  GPU_TEXTURE_SAMPLE_TYPE_UNFILTERABLE_FLOAT = 1,
  GPU_TEXTURE_SAMPLE_TYPE_DEPTH              = 2,
  GPU_TEXTURE_SAMPLE_TYPE_SINT               = 3,
  GPU_TEXTURE_SAMPLE_TYPE_UINT               = 4
} GPUTextureSampleType;

typedef enum GPUStorageTextureAccess {
  GPU_STORAGE_TEXTURE_ACCESS_WRITE_ONLY = 0,
  GPU_STORAGE_TEXTURE_ACCESS_READ_ONLY  = 1,
  GPU_STORAGE_TEXTURE_ACCESS_READ_WRITE = 2
} GPUStorageTextureAccess;

typedef enum GPUSamplerBindingType {
  GPU_SAMPLER_BINDING_FILTERING     = 0,
  GPU_SAMPLER_BINDING_NON_FILTERING = 1,
  GPU_SAMPLER_BINDING_COMPARISON    = 2
} GPUSamplerBindingType;

typedef struct GPUTextureBindingLayout {
  GPUTextureViewType   viewType;
  GPUTextureSampleType sampleType;
  bool                 multisampled;
} GPUTextureBindingLayout;

typedef struct GPUStorageTextureBindingLayout {
  GPUTextureViewType      viewType;
  GPUFormat               format;
  GPUStorageTextureAccess access;
} GPUStorageTextureBindingLayout;

typedef struct GPUSamplerBindingLayout {
  GPUSamplerBindingType type;
  /* the shaders sample integer textures by it: where the device fetches those by the sampler's state (WebGPU, and
   * D3D12 short of shader model 6.7's advanced texture ops or for integer cubes), the layout binds the states of its
   * group's such samplers itself, one uniform buffer, and each bind group fills it from its samplers. a layout from
   * GPUCreateShaderLayout sets it where the shaders need it */
  bool                  integerSamples;
} GPUSamplerBindingLayout;

typedef struct GPUBufferBindingLayout {
  uint64_t minBindingSize;
  uint32_t strideBytes;
  bool     byteAddress;
  /* a read-only storage buffer the shader reads through texel views of this GPUFormat (GPUCreateShaderLayout fills
   * it from the shader where the device takes texel reads); the bound buffer needs nothing more. 16 bits keep the
   * struct at its 16 bytes */
  uint16_t texelView;
} GPUBufferBindingLayout;

/* a texel buffer's view: format UNDEFINED leaves it to each bind group entry (texelFormat) */
typedef struct GPUTexelBufferBindingLayout {
  GPUFormat            format;
  GPUTextureSampleType sampleType;
} GPUTexelBufferBindingLayout;

typedef struct GPUBindGroupLayoutEntry {
  GPUSamplerDesc      immutableSamplerDesc;
  union {
    GPUBufferBindingLayout         buffer;
    GPUTextureBindingLayout        sampledTexture;
    GPUStorageTextureBindingLayout storageTexture;
    GPUSamplerBindingLayout        sampler;
    GPUTexelBufferBindingLayout    texelBuffer;
  };
  GPUBindingType      bindingType;
  GPUShaderStageFlags visibility;
  uint32_t            binding;
  uint32_t            arrayCount;
  bool                hasDynamicOffset;
  bool                immutableSampler;
} GPUBindGroupLayoutEntry;

typedef struct GPUBindGroupLayoutCreateInfo {
  GPUChainedStruct               chain;
  const char                    *label;
  const GPUBindGroupLayoutEntry *pEntries;
  uint32_t                       entryCount;
} GPUBindGroupLayoutCreateInfo;

/* makes fixed-capacity bindings sparse and mutable. */
typedef struct GPUBindlessLayoutEXT {
  GPUChainedStruct          chain;
  const GPUBindGroupLayout *sourceLayout;
} GPUBindlessLayoutEXT;

typedef struct GPUBindGroupEntry {
  union {
    GPUTextureView              *textureView;
    GPUSampler                  *sampler;
    GPUAccelerationStructureEXT *accelerationStructure;
    GPUSamplerFeedbackMapEXT    *samplerFeedback;
    struct {
      GPUBuffer *buffer;
      uint64_t   offset;
      uint64_t   size;
    }                            buffer;
  };
  uint32_t       binding;
  uint32_t       arrayIndex; /* 0 for non-array. */
  GPUBindingType bindingType;
  /* GPU_BINDING_TEXEL_BUFFER: the view's format; UNDEFINED takes the layout's. buffer.offset is a multiple of
   * minTexelBufferOffsetAlignment (and of the texel size), buffer.size of the texel size */
  GPUFormat      texelFormat;
} GPUBindGroupEntry;

typedef struct GPUBindGroupCreateInfo {
  GPUChainedStruct         chain;
  const char              *label;
  GPUBindGroupLayout      *layout;
  const GPUBindGroupEntry *pEntries;
  uint32_t                 entryCount;
} GPUBindGroupCreateInfo;

typedef struct GPUShaderLayout {
  GPUPipelineLayout   *pipelineLayout;
  GPUBindGroupLayout **bindGroupLayouts;
  uint32_t             bindGroupLayoutCount;
} GPUShaderLayout;

typedef struct GPUPipelineLayoutCreateInfo {
  GPUChainedStruct           chain;
  const char                *label;
  GPUBindGroupLayout *const *ppBindGroupLayouts;
  uint32_t                   bindGroupLayoutCount;
  /* rounded up to whole words. The caller gives at least what each entry point used with the layout reads, and
   * all their stages: GPUGetShaderReflection has both, GPUCreateShaderLayout fills them in. No pipeline is
   * made of an entry point whose push constants or stage the layout leaves out; a backend's own shader text or
   * binary has no reflection to check them by */
  uint32_t                   pushConstantSizeBytes;
  GPUShaderStageFlags        pushConstantStages;
} GPUPipelineLayoutCreateInfo;

GPU_EXPORT
GPUResult
GPUCreateBindGroupLayout(GPUDevice                          *device,
                         const GPUBindGroupLayoutCreateInfo *info,
                         GPUBindGroupLayout                **outLayout);

GPU_EXPORT
const GPUBindGroupLayoutEntry*
GPUGetBindGroupLayoutEntries(const GPUBindGroupLayout *layout,
                             uint32_t                 *outCount);

GPU_EXPORT
void
GPUDestroyBindGroupLayout(GPUBindGroupLayout *layout);

GPU_EXPORT
GPUResult
GPUCreateBindGroup(GPUDevice                    *device,
                   const GPUBindGroupCreateInfo *info,
                   GPUBindGroup                **outGroup);

GPU_EXPORT
GPUResult
GPUUpdateBindGroupEXT(GPUBindGroup            *group,
                      uint32_t                 entryCount,
                      const GPUBindGroupEntry *pEntries);

GPU_EXPORT
void
GPUDestroyBindGroup(GPUBindGroup *group);

GPU_EXPORT
GPUResult
GPUCreatePipelineLayout(GPUDevice                         *device,
                        const GPUPipelineLayoutCreateInfo *info,
                        GPUPipelineLayout                **outLayout);

GPU_EXPORT
GPUResult
GPUCreateBindGroupLayoutsFromReflection(GPUDevice              *device,
                                        const GPUShaderLibrary *library,
                                        uint32_t               *inoutLayoutCount,
                                        GPUBindGroupLayout    **outLayouts);

GPU_EXPORT
GPUResult
GPUCreatePipelineLayoutFromReflection(GPUDevice                 *device,
                                      const GPUShaderLibrary    *library,
                                      uint32_t                   bindGroupLayoutCount,
                                      GPUBindGroupLayout *const *ppLayouts,
                                      GPUPipelineLayout        **outLayout);

GPU_EXPORT
GPUResult
GPUCreateShaderLayout(GPUDevice              *device,
                      const GPUShaderLibrary *library,
                      GPUShaderLayout       **outLayout);

GPU_EXPORT
void
GPUDestroyShaderLayout(GPUShaderLayout *layout);

GPU_EXPORT
void
GPUDestroyPipelineLayout(GPUPipelineLayout *layout);

GPU_EXPORT
void
GPUBindRenderGroup(GPURenderPassEncoder *pass,
                   uint32_t              groupIndex,
                   GPUBindGroup         *group,
                   uint32_t              dynamicOffsetCount,
                   const uint32_t       *pDynamicOffsets);

#ifdef __cplusplus
}
#endif
#endif /* gpu_bindgroup_h */
