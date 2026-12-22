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

#ifndef gpu_sampler_internal_h
#define gpu_sampler_internal_h

#include "../common.h"
#include "device_internal.h"

struct GPUSampler {
  GPUDevice     *device;
  void          *_priv;
  uint64_t       _gpuResourceID;
  GPUSamplerDesc desc;
  uint64_t       _uid; /* the bind group cache's key (descr/descriptor.c): never repeats, 0 until first bound */
  float          minLOD; /* the level of detail's range, for its state (gpu_samplerState) */
  float          maxLOD;
};

/* a sampler's state as USL reads it where integer textures it samples are fetched (USL_SAMPLER_STATE_ATOM): one
   word, its address modes and the first and last levels its level-of-detail range lets nearest mip filtering pick;
   an immutable sampler's from its description over the whole range */
GPU_HIDE
uint32_t
gpu_samplerState(const GPUSamplerDesc *desc, float minLOD, float maxLOD);

/* a group's sampler states, a uniform buffer holding 'words' (descr/descriptor.c) */
GPU_HIDE
GPUResult
gpu_createSamplerStates(GPUDevice *device, const void *words, uint64_t sizeBytes, GPUBuffer **outBuffer);

static inline const GPUSamplerLODClamp*
samplerLODClamp(const GPUSamplerCreateInfo *info) {
  return info ? (const GPUSamplerLODClamp *)info->chain.pNext : NULL;
}

static inline GPUApi*
samplerApi(const GPUSampler *sampler) {
  return sampler ? deviceApi(sampler->device) : NULL;
}

#endif /* gpu_sampler_internal_h */
