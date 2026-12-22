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
#include "buffer_internal.h"
#include "device_internal.h"
#include "sampler_internal.h"

#include <us/compiler.h>

#include <float.h>
#include <math.h>
#include <string.h>

static int
samplerDescIsValid(const GPUSamplerDesc *desc) {
  if (!desc) {
    return 0;
  }

  return (desc->minFilter == GPU_FILTER_NEAREST || desc->minFilter == GPU_FILTER_LINEAR)
         && (desc->magFilter == GPU_FILTER_NEAREST || desc->magFilter == GPU_FILTER_LINEAR)
         && (desc->mipFilter == GPU_MIP_FILTER_NEAREST || desc->mipFilter == GPU_MIP_FILTER_LINEAR)
         && (desc->addressU == GPU_ADDRESS_MODE_REPEAT
             || desc->addressU == GPU_ADDRESS_MODE_MIRRORED_REPEAT
             || desc->addressU == GPU_ADDRESS_MODE_CLAMP_TO_EDGE)
         && (desc->addressV == GPU_ADDRESS_MODE_REPEAT
             || desc->addressV == GPU_ADDRESS_MODE_MIRRORED_REPEAT
             || desc->addressV == GPU_ADDRESS_MODE_CLAMP_TO_EDGE)
         && (desc->addressW == GPU_ADDRESS_MODE_REPEAT
             || desc->addressW == GPU_ADDRESS_MODE_MIRRORED_REPEAT
             || desc->addressW == GPU_ADDRESS_MODE_CLAMP_TO_EDGE)
         && (uint32_t)desc->compare <= GPU_COMPARE_ALWAYS
         && desc->maxAnisotropy <= 16u
         && (desc->maxAnisotropy <= 1u
             || (desc->minFilter == GPU_FILTER_LINEAR
                 && desc->magFilter == GPU_FILTER_LINEAR
                 && desc->mipFilter == GPU_MIP_FILTER_LINEAR));
}

GPU_EXPORT
GPUResult
GPUCreateSampler(GPUDevice                  *__restrict device,
                 const GPUSamplerCreateInfo *__restrict info,
                 bool                                   staticIfSupported,
                 GPUSampler                **__restrict outSampler) {
  const GPUSamplerLODClamp *lod;
  GPUApi                  *api;
  GPUResult                result;

  if (!outSampler) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outSampler = NULL;

  if (!device || !info) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_SAMPLER_CREATE_INFO) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.structSize != 0 && info->chain.structSize < sizeof(*info)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!samplerDescIsValid(&info->desc)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  lod = samplerLODClamp(info);

  if (lod && (lod->chain.sType != GPU_STRUCTURE_TYPE_SAMPLER_LOD_CLAMP
              || lod->chain.structSize < sizeof(*lod)
              || lod->chain.pNext
              || !isfinite(lod->minLOD) || !isfinite(lod->maxLOD)
              || lod->minLOD < 0.0f || lod->maxLOD < lod->minLOD)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!(api = deviceApi(device)))
    return GPU_ERROR_BACKEND_FAILURE;

  if (!api->sampler.createSampler) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  result = api->sampler.createSampler(api,
                                     device,
                                     info,
                                     staticIfSupported,
                                     outSampler);

  if (result != GPU_OK) {
    return result;
  }

  if (!*outSampler) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  (*outSampler)->device = device;
  (*outSampler)->desc   = info->desc;
  (*outSampler)->minLOD = lod ? lod->minLOD : 0.0f;
  (*outSampler)->maxLOD = lod ? lod->maxLOD : FLT_MAX;

  return GPU_OK;
}

/* USLRuntimeAddressMode of an address mode */

static uint32_t
samplerStateAddressMode(GPUAddressMode mode) {
  switch (mode) {
    case GPU_ADDRESS_MODE_REPEAT:          return USL_RUNTIME_ADDRESS_REPEAT;
    case GPU_ADDRESS_MODE_MIRRORED_REPEAT: return USL_RUNTIME_ADDRESS_MIRRORED_REPEAT;
    case GPU_ADDRESS_MODE_CLAMP_TO_EDGE:
    default:                               return USL_RUNTIME_ADDRESS_CLAMP_TO_EDGE;
  }
}

/* the level nearest mip filtering picks at a level of detail, ties down, within the 8 bits a state gives it
   (compiler.h): ceil(lod + 0.5) - 1 in float, as the shaders take it */

static uint32_t
samplerStateLevel(float lod) {
  float level;

  level = ceilf(lod + 0.5f) - 1.0f;

  return level == level && level > 0.0f ? (level < 255.0f ? (uint32_t)level : 255u) : 0u;
}

GPU_HIDE
uint32_t
gpu_samplerState(const GPUSamplerDesc *desc, float minLOD, float maxLOD) {
  uint32_t first, last;

  first = samplerStateLevel(minLOD);
  last  = samplerStateLevel(maxLOD);

  return samplerStateAddressMode(desc->addressU) | samplerStateAddressMode(desc->addressV) << 4u
         | samplerStateAddressMode(desc->addressW) << 8u | first << 16u | (last > first ? last : first) << 24u;
}

GPU_HIDE
GPUResult
gpu_createSamplerStates(GPUDevice *device, const void *words, uint64_t sizeBytes, GPUBuffer **outBuffer) {
  GPUBufferCreateInfo info = {0};
  GPUBuffer          *states;
  GPUApi             *api;
  void               *contents;
  GPUResult           result;

  *outBuffer = NULL;

  if (!(api = deviceApi(device)))
    return GPU_ERROR_BACKEND_FAILURE;

  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.label            = "sampler states";
  info.sizeBytes        = sizeBytes;
  info.usage            = GPU_BUFFER_USAGE_UNIFORM;
  states                = NULL;

  /* made holding them where buffers have no contents (WebGPU), else written through its contents (D3D12's upload
     heap) */
  if (api->buf.createFilled) {
    if ((result = api->buf.createFilled(device, &info, words, &states)) != GPU_OK || !states)
      return result != GPU_OK ? result : GPU_ERROR_BACKEND_FAILURE;

    states->device    = device;
    states->sizeBytes = info.sizeBytes;
    states->usage     = info.usage;
  } else {
    if ((result = GPUCreateBuffer(device, &info, &states)) != GPU_OK || !states)
      return result != GPU_OK ? result : GPU_ERROR_BACKEND_FAILURE;

    if (!(contents = GPUGetBufferHostAddress(states))) {
      GPUDestroyBuffer(states);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    memcpy(contents, words, (size_t)sizeBytes);
  }

  *outBuffer = states;
  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroySampler(GPUSampler *__restrict sampler) {
  GPUApi *api;

  if (!sampler) {
    return;
  }

  if (!(api = samplerApi(sampler))) {
    return;
  }

  if (api->sampler.destroySampler) {
    api->sampler.destroySampler(sampler);
  }
}
