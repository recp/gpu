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

#ifndef gpu_constants_internal_h
#define gpu_constants_internal_h

#include "../common.h"
#include "library_internal.h"
#include <us/compiler.h>
#include <math.h>

/* owned cold-creation snapshot of the known pipeline extensions. */
typedef struct GPUPreparedConstants {
  GPUPipelineConstants                 constants;
  GPUMeshPipelineEXT                   mesh;
  GPUIntersectionFunctionPipelineEXT   intersection;
  const GPUChainedStruct              *chain;
  GPUConstant                         *values;
} GPUPreparedConstants;

/* an 8 or 16-bit integer constant's value, where the target holds it in 32 bits */
static inline int32_t
constantInteger(const GPUConstant *constant) {
  switch (constant->type) {
    case GPU_CONSTANT_I8:  return constant->value.i8;
    case GPU_CONSTANT_U8:  return constant->value.u8;
    case GPU_CONSTANT_I16: return constant->value.i16;
    default:               return constant->value.u16;
  }
}

/* a finite half's value, exact */
static inline float
constantHalf(const GPUConstant *constant) {
  uint32_t bits, exponent, mantissa;
  float    value;

  bits     = constant->value.f16;
  exponent = bits >> 10u & 0x1fu;
  mantissa = bits & 0x3ffu;
  value    = exponent ? ldexpf((float)(mantissa | 0x400u), (int)exponent - 25) : ldexpf((float)mantissa, -24);

  return bits & 0x8000u ? -value : value;
}

/* mark the existing id order once, without changing reflected metadata. */
GPU_HIDE
void
indexConstantMetadata(GPUShaderLibrary *library);

GPU_HIDE
GPUResult
prepareConstants(const GPUShaderLibrary *library,
                 const GPUChainedStruct *chain,
                 bool                    compute,
                 GPUPreparedConstants   *out);

GPU_HIDE
const GPUPipelineConstants*
pipelineConstants(const GPUChainedStruct *chain);

GPU_HIDE
const GPUMeshPipelineEXT*
pipelineMesh(const GPUChainedStruct *chain);

GPU_HIDE
GPUShaderFunction*
shaderVariant(GPUShaderLibrary           *library,
              const char                 *name,
              const GPUPipelineConstants *constants);

#endif /* gpu_constants_internal_h */
