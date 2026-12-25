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
#include <us/compiler.h>

/*
 * the bytes of the module's spec constants that don't take 4, which a pipeline's values have to match: whether
 * the module has an 8, 16 or 64-bit constant as itself or in 32-bit ones isn't in its reflection. they come before
 * the first function. false: no memory
 */
static bool
vk_readConstantSizes(GPUShaderLibraryVk *library, const uint32_t *words, size_t count) {
  enum {
    OP_TYPE_INT      = 21u,
    OP_TYPE_FLOAT    = 22u,
    OP_SPEC_CONSTANT = 50u,
    OP_FUNCTION      = 54u,
    OP_DECORATE      = 71u,
    DECORATION_SPEC  = 1u
  };

  const uint32_t   *at;
  GPUConstantSizeVk sizes[USL_RUNTIME_MAX_SPEC_CONSTANTS];
  uint32_t          targets[2u * USL_RUNTIME_MAX_SPEC_CONSTANTS], ids[2u * USL_RUNTIME_MAX_SPEC_CONSTANTS];
  uint32_t          types[16], widths[16];
  uint32_t          targetCount, typeCount, sizeCount, op, i, k;
  size_t            offset, length;

  targetCount = 0u;
  typeCount   = 0u;
  sizeCount   = 0u;

  for (offset = 5u; offset < count; offset += length) {
    at     = &words[offset];
    op     = at[0] & 0xffffu;
    length = at[0] >> 16u;

    if (!length || length > count - offset || op == OP_FUNCTION)
      break;

    if (op == OP_DECORATE && length == 4u && at[2] == DECORATION_SPEC) {
      if (targetCount < GPU_ARRAY_LEN(targets)) {
        targets[targetCount] = at[1];
        ids[targetCount++]   = at[3];
      }
    } else if (!targetCount) {
      continue;
    } else if ((op == OP_TYPE_INT || op == OP_TYPE_FLOAT) && length >= 3u && at[2] != 32u) {
      if (typeCount < GPU_ARRAY_LEN(types)) {
        types[typeCount]    = at[1];
        widths[typeCount++] = at[2];
      }
    } else if (op == OP_SPEC_CONSTANT && length >= 4u) {
      for (i = 0u; i < typeCount && types[i] != at[1]; i++) {}
      for (k = 0u; k < targetCount && targets[k] != at[2]; k++) {}

      if (i < typeCount && k < targetCount && sizeCount < GPU_ARRAY_LEN(sizes)) {
        sizes[sizeCount].id     = ids[k];
        sizes[sizeCount++].size = widths[i] / 8u;
      }
    }
  }

  if (!sizeCount)
    return true;

  if (!(library->constantSizes = malloc(sizeCount * sizeof(*sizes))))
    return false;

  memcpy(library->constantSizes, sizes, sizeCount * sizeof(*sizes));
  library->constantSizeCount = sizeCount;

  return true;
}

GPU_HIDE
GPUShaderLibrary*
vk_newLibraryWithBinary(GPUDevice  *device,
                        const void *data,
                        uint64_t    size) {
  VkShaderModuleCreateInfo createInfo = {0};
  GPUDeviceVk             *deviceVk;
  GPUShaderLibraryVk      *libraryVk;
  GPUShaderLibrary        *library;
  const uint32_t          *words;
  uint32_t                *alignedWords;
  VkResult                 result;

  if (!device || !device->_priv || !data || size < 20u
      || size > (uint64_t)SIZE_MAX || size % sizeof(uint32_t) != 0u) {
    return NULL;
  }

  words        = data;
  alignedWords = NULL;

  if ((uintptr_t)data % _Alignof(uint32_t) != 0u) {
    if (!(alignedWords = malloc((size_t)size))) {
      return NULL;
    }

    memcpy(alignedWords, data, (size_t)size);
    words = alignedWords;
  }

  if (words[0] != 0x07230203u) {
    free(alignedWords);
    return NULL;
  }

  deviceVk  = device->_priv;
  library   = calloc(1, sizeof(*library));
  libraryVk = calloc(1, sizeof(*libraryVk));

  if (!library || !libraryVk
      || !vk_readConstantSizes(libraryVk, words, (size_t)size / sizeof(uint32_t))) {
    free(libraryVk);
    free(library);
    free(alignedWords);
    return NULL;
  }

  createInfo.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  createInfo.codeSize = (size_t)size;
  createInfo.pCode    = words;
  result              = vkCreateShaderModule(deviceVk->device,
                                             &createInfo,
                                             NULL,
                                             &libraryVk->module);
  free(alignedWords);

  if (result != VK_SUCCESS) {
    pipelineDriverMessage("vkCreateShaderModule returned %s (%d)", vk_resultName(result), (int)result);
    free(libraryVk->constantSizes);
    free(libraryVk);
    free(library);
    return NULL;
  }

  libraryVk->device = deviceVk->device;
  library->_priv    = libraryVk;

  return library;
}

GPU_HIDE
void
vk_destroyLibrary(GPUShaderLibrary *library) {
  GPUShaderLibraryVk *libraryVk;

  if (!library) {
    return;
  }

  libraryVk = library->_priv;

  if (libraryVk) {
    if (libraryVk->device && libraryVk->module) {
      vkDestroyShaderModule(libraryVk->device, libraryVk->module, NULL);
    }

    free(libraryVk->constantSizes);
    free(libraryVk);
  }

  free(library);
}

GPU_HIDE
void
vk_initLibrary(GPULibraryApi *api) {
  api->newLibraryWithBinary = vk_newLibraryWithBinary;
  api->destroyLibrary       = vk_destroyLibrary;
}
