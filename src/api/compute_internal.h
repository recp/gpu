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

#ifndef gpu_compute_internal_h
#define gpu_compute_internal_h

#include "../common.h"
#include <stddef.h>

/* Pipeline and execution graph binds clear the declared push range.
 * Until then its size is zero, even on a recycled encoder. */
static inline void
computePassReset(GPUComputePassEncoder *pass) {
  memset(pass, 0, offsetof(GPUComputePassEncoder, _pushConstants));
}

struct GPUComputePipelineState {
  void    *_priv;
  uint32_t workgroupSize[3];
};

struct GPUComputePipeline {
  GPUApi              *_api;
  void                *_priv;
  void                *_state;
  GPUDevice           *_device;
  GPUPipelineLayout   *_layout;
  GPUPipelineCache    *_cache;
  uint32_t             _requiredBindGroupMask;
  uint32_t             _pushConstantSizeBytes;
  GPUShaderStageFlags  _pushConstantStages;
  uint32_t             _refCount;
  GPUComputePipelineProperties _properties;
  struct ComputeCompileJob *_compile; /* set once: compiled on the device's threads */
  struct ComputeTexelTwin  *_texelTwin; /* texel reads: its plain twin for ranges views can't hold */
};

/* the compiled pipeline behind one made for a background compile (waits
 * for it); NULL when that compile failed. others return as they are. */
GPU_HIDE
GPUComputePipeline*
computePipelineResolve(GPUComputePipeline *pipeline);

/* a tile kernel compiled for one tile, as emulated tile shading runs it
 * (api/tile.c); compiled here, no cache */
GPU_HIDE
GPUResult
createTileComputePipeline(GPUDevice                          *device,
                          const GPUComputePipelineCreateInfo *info,
                          GPUComputePipeline                **outPipeline);

GPU_HIDE
void
setComputeBuffer(GPUComputePassEncoder *pass,
                 GPUBuffer             *buf,
                 uint64_t               off,
                 uint32_t               index);

GPU_HIDE
void
setComputeTexture(GPUComputePassEncoder *pass,
                  GPUTextureView        *view,
                  uint32_t               index);

GPU_HIDE
void
setComputeSampler(GPUComputePassEncoder *pass,
                  GPUSampler            *sampler,
                  uint32_t               index);

GPU_HIDE
void
setComputeAccelerationStructure(GPUComputePassEncoder       *pass,
                                GPUAccelerationStructureEXT *structure,
                                uint32_t                     index);

#endif /* gpu_compute_internal_h */
