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

#ifndef gpu_webgpu_constants_h
#define gpu_webgpu_constants_h

#include "../../../api/constants_internal.h"

enum {
  /* a 64-bit constant is two, as WGSL has no such type */
  WEBGPU_CONSTANT_ENTRIES = 2u * USL_RUNTIME_MAX_SPEC_CONSTANTS
};

static inline void
webgpu_constantEntry(WGPUConstantEntry *entry, char id[11], uint32_t constantID, double value) {
  snprintf(id, 11u, "%u", constantID);
  entry->key   = webgpuString(id);
  entry->value = value;
}

static inline uint32_t
webgpu_pipelineConstants(const GPUChainedStruct *chain,
                         WGPUConstantEntry      *entries,
                         char                  (*ids)[11]) {
  const GPUPipelineConstants *constants;
  const GPUConstant          *constant;
  uint64_t                    bits;
  double                      value;
  uint32_t                    count, i;

  constants = pipelineConstants(chain);

  if (!constants) {
    return 0u;
  }

  memset(entries, 0, 2u * (size_t)constants->constantCount * sizeof(entries[0]));

  for (i = 0u, count = 0u; i < constants->constantCount; i++) {
    constant = &constants->pConstants[i];
    value    = 0.0;

    switch (constant->type) {
      case GPU_CONSTANT_BOOL: value = constant->value.boolean ? 1.0 : 0.0; break;
      case GPU_CONSTANT_I32:  value = constant->value.i32; break;
      case GPU_CONSTANT_U32:  value = constant->value.u32; break;
      case GPU_CONSTANT_F32:  value = constant->value.f32; break;
      case GPU_CONSTANT_F16:  value = constantHalf(constant); break;
      case GPU_CONSTANT_I8:
      case GPU_CONSTANT_U8:
      case GPU_CONSTANT_I16:
      case GPU_CONSTANT_U16:  value = constantInteger(constant); break;
      case GPU_CONSTANT_I64:
      case GPU_CONSTANT_U64:
      case GPU_CONSTANT_F64:
        memcpy(&bits, &constant->value, sizeof(bits));
        webgpu_constantEntry(&entries[count], ids[count], constant->id | USL_SPEC_CONSTANT_HIGH_WORD,
                             (double)(bits >> 32u));
        count++;
        value = (double)(uint32_t)bits;
        break;
    }

    webgpu_constantEntry(&entries[count], ids[count], constant->id, value);
    count++;
  }

  return count;
}

#endif /* gpu_webgpu_constants_h */
