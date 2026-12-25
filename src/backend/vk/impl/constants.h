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

#ifndef gpu_vk_constants_h
#define gpu_vk_constants_h

#include "../../../api/constants_internal.h"

enum {
  /* a 64-bit constant is two where the module holds it as words */
  VK_CONSTANT_ENTRIES = 2u * USL_RUNTIME_MAX_SPEC_CONSTANTS
};

/* the module's own size of a constant: 4 bytes unless its table has the id */
static inline uint32_t
vk_constantSize(const GPUShaderLibraryVk *library, uint32_t id) {
  uint32_t i;

  for (i = 0u; i < library->constantSizeCount; i++) {
    if (library->constantSizes[i].id == id)
      return library->constantSizes[i].size;
  }

  return sizeof(uint32_t);
}

static inline void
vk_pipelineConstants(const GPUShaderLibraryVk *library,
                     const GPUChainedStruct   *chain,
                     VkSpecializationInfo     *info,
                     VkSpecializationMapEntry *entries,
                     uint64_t                 *data) {
  const GPUPipelineConstants *constants;
  const GPUConstant          *constant;
  uint32_t                    count, size, i;
  uint32_t                    word;
  int32_t                     number;
  float                       real;

  constants = pipelineConstants(chain);

  if (!constants) {
    return;
  }

  for (i = 0u, count = 0u; i < constants->constantCount; i++, count++) {
    constant = &constants->pConstants[i];
    size     = constant->type > GPU_CONSTANT_F32 ? vk_constantSize(library, constant->id) : sizeof(uint32_t);
    data[i]  = 0u;

    entries[count].constantID = constant->id;
    entries[count].offset     = i * (uint32_t)sizeof(data[0]);
    entries[count].size       = size;

    switch (constant->type) {
      case GPU_CONSTANT_BOOL:
        word = constant->value.boolean ? 1u : 0u;
        memcpy(&data[i], &word, sizeof(word));
        continue;
      case GPU_CONSTANT_I64:
      case GPU_CONSTANT_U64:
      case GPU_CONSTANT_F64:
        memcpy(&data[i], &constant->value, sizeof(data[i]));

        if (size == sizeof(uint32_t)) {
          entries[count + 1u]             = entries[count];
          entries[count + 1u].constantID |= USL_SPEC_CONSTANT_HIGH_WORD;
          entries[count + 1u].offset     += (uint32_t)sizeof(uint32_t);
          count++;
        }

        continue;
      default: break;
    }

    if (constant->type <= GPU_CONSTANT_F32 || size < sizeof(uint32_t)) {
      memcpy(&data[i], &constant->value, size);
      continue;
    }

    /* 8 and 16 bits in a 32-bit constant */

    if (constant->type == GPU_CONSTANT_F16) {
      real = constantHalf(constant);
      memcpy(&data[i], &real, sizeof(real));
    } else {
      number = constantInteger(constant);
      memcpy(&data[i], &number, sizeof(number));
    }
  }

  info->mapEntryCount = count;
  info->pMapEntries   = entries;
  info->dataSize      = (size_t)constants->constantCount * sizeof(data[0]);
  info->pData         = data;
}

#endif /* gpu_vk_constants_h */
