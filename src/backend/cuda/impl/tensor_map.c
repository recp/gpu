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

/* tensor maps: a kernel whose tiles the copy engine can fetch has a last
 * parameter for the matrices' descriptions, and its module a table of what
 * they are, tensor_maps_<entry>:
 *
 *   1, count, then for each map
 *   the parameter with the matrix's address, the bits of an element,
 *   the box's columns and rows, the swizzle's bytes,
 *   and its first element, columns, rows and stride, two words each:
 *   a parameter and the number's bytes in it, or ~0 and the number.
 *
 * where only the kernel knows which matrix of a batch it takes, the swizzle
 * has a bit more and a second table, tensor_batches_<entry>, for each map
 *
 *   a constant and two numbers as those above: their product is how many
 *   elements the matrices of the batch are apart.
 *
 * the map has a third dimension then, as many matrices as the buffer holds.
 *
 * a map has to hold the numbers the kernel reads in that launch, so it is made
 * when they are final, at the launch. without a map the kernel fetches its
 * tiles by itself: leaving one out is always right. so a kind of matrix that
 * isn't known here gets none, and its kernel still runs.
 *
 * the engine has no elements of 4 bits: their maps are of bytes, two in each.
 */

#include "../common.h"

enum {
  CUDA__TABLE_VERSION   = 1u,
  CUDA__TABLE_MAP_WORDS = 5u + 2u * CUDA_TENSOR_MAP_NUMBERS,
  CUDA__TABLE_MAX_WORDS = 2u + CUDA_MAX_TENSOR_MAPS * CUDA__TABLE_MAP_WORDS,
  CUDA__BATCH_WORDS     = 1u + 2u * CUDA_TENSOR_BATCH_NUMBERS,
  CUDA__BATCH_MAX_WORDS = CUDA_MAX_TENSOR_MAPS * CUDA__BATCH_WORDS,
  CUDA__SWIZZLE         = 128u,
  CUDA__BATCH           = 1u << 16u /* in the swizzle's word */
};

/* the numbers' order in the table */
enum {
  CUDA__FIRST   = 0u,
  CUDA__COLUMNS = 1u,
  CUDA__ROWS    = 2u,
  CUDA__STRIDE  = 3u,
  CUDA__APART   = 4u /* two of them */
};

/* one of the entry's tables, in host memory. outCount: its words, 0 where it has none */
static GPUResult
cuda__readTable(const GPUCudaModule *module,
                const char          *prefix,
                const char          *entryPoint,
                uint32_t             capacity,
                uint32_t            *table,
                uint32_t            *outCount) {
  GPUCUDA    *driver;
  char       *name;
  CUdeviceptr address;
  size_t      size;
  size_t      start;
  size_t      length;
  CUresult    result;

  driver    = module->driver;
  start     = strlen(prefix);
  length    = strlen(entryPoint) + 1u;
  *outCount = 0u;

  if (!(name = malloc(start + length)))
    return GPU_ERROR_OUT_OF_MEMORY;

  memcpy(name, prefix, start);
  memcpy(name + start, entryPoint, length);

  if (cuda_push(driver, module->context) != GPU_OK) {
    free(name);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  size   = 0u;
  result = driver->moduleGetGlobal(&address, &size, module->module, name);

  if (result == CUDA_SUCCESS && size <= capacity * sizeof(table[0]))
    result = driver->memcpyDtoH(table, address, size);

  cuda_pop(driver);
  free(name);

  if (result == CUDA_ERROR_NOT_FOUND)
    return GPU_OK;

  if (result != CUDA_SUCCESS)
    return GPU_ERROR_BACKEND_FAILURE;

  if (size == 0u || size > capacity * sizeof(table[0]) || size % sizeof(table[0]) != 0u)
    return GPU_ERROR_UNSUPPORTED;

  *outCount = (uint32_t)(size / sizeof(table[0]));

  return GPU_OK;
}

/* the index of param in the maps' buffers. CUDA_MAX_TENSOR_MAP_BUFFERS: no room for it */
static uint32_t
cuda__useBuffer(GPUCudaTensorMaps *maps, uint32_t param) {
  uint32_t i;

  for (i = 0u; i < maps->bufferCount && maps->buffers[i] != param; i++) {}

  if (i == maps->bufferCount && i < CUDA_MAX_TENSOR_MAP_BUFFERS)
    maps->buffers[maps->bufferCount++] = param;

  return i;
}

/* where the host finds the number that word value of param is */
static bool
cuda__placeNumber(const GPUComputePipelineCuda *pipeline,
                  GPUCudaTensorMaps            *maps,
                  uint32_t                      param,
                  uint32_t                      value,
                  GPUCudaNumber                *outNumber) {
  const GPUShaderPTXParamInfo *info;

  outNumber->source = CUDA_NUMBER_VALUE;
  outNumber->value  = value;

  if (param == UINT32_MAX)
    return true;

  if (param >= pipeline->paramCount)
    return false;

  info = &pipeline->params[param];

  if (info->kind == GPUShaderPTXParamPushConstants) {
    outNumber->source = CUDA_NUMBER_PUSHED;
    outNumber->value  = info->dataOffset + value;

    return info->dataSize >= sizeof(uint32_t) && value <= info->dataSize - sizeof(uint32_t);
  }

  if (info->kind != GPUShaderPTXParamBuffer || info->bindingType != GPU_BINDING_UNIFORM_BUFFER)
    return false;

  outNumber->source = cuda__useBuffer(maps, param);

  return outNumber->source < CUDA_MAX_TENSOR_MAP_BUFFERS;
}

GPUResult
cuda_readTensorMaps(GPUComputePipelineCuda *pipeline, uint32_t kernel, const char *entryPoint) {
  uint32_t           table[CUDA__TABLE_MAX_WORDS];
  uint32_t           batches[CUDA__BATCH_MAX_WORDS];
  GPUCudaModule     *module;
  GPUCudaTensorMaps *maps;
  GPUCudaTensorMap  *map;
  const uint32_t    *words;
  const uint32_t    *batch;
  GPUResult          result;
  uint32_t           bufferCount;
  uint32_t           wordCount;
  uint32_t           batchWords;
  uint32_t           first;
  uint32_t           count;
  uint32_t           i;
  uint32_t           j;
  bool               valid;

  module = pipeline->kernels[kernel].module;
  result = cuda__readTable(module, "tensor_maps_", entryPoint, CUDA__TABLE_MAX_WORDS, table, &wordCount);

  if (result != GPU_OK || wordCount == 0u)
    return result;

  /* another layout, whose parameter is unknown here */
  if (wordCount < 2u || table[0] != CUDA__TABLE_VERSION || (count = table[1]) == 0u || count > CUDA_MAX_TENSOR_MAPS
      || wordCount != 2u + count * CUDA__TABLE_MAP_WORDS) {
    return GPU_ERROR_UNSUPPORTED;
  }

  for (i = 0u; i < count && table[2u + i * CUDA__TABLE_MAP_WORDS + 4u] != (CUDA__SWIZZLE | CUDA__BATCH); i++) {}

  batchWords = 0u;

  /* one of another layout is as good as none: its maps are left out */
  if (i < count) {
    result = cuda__readTable(module, "tensor_batches_", entryPoint, CUDA__BATCH_MAX_WORDS, batches, &batchWords);

    if (result != GPU_OK && result != GPU_ERROR_UNSUPPORTED)
      return result;
  }

  maps  = pipeline->tensorMaps;
  first = maps ? maps->counts[CUDA_KERNEL_PLAIN] : 0u;

  if (!(maps = realloc(maps, sizeof(*maps) + (first + count) * sizeof(maps->maps[0]))))
    return GPU_ERROR_OUT_OF_MEMORY;

  if (!pipeline->tensorMaps) {
    memset(maps, 0, sizeof(*maps));
    maps->bufferOffset = (pipeline->paramDataSize + 7u) & ~7u;
  }

  pipeline->tensorMaps = maps;
  bufferCount          = maps->bufferCount;
  valid                = true;
  memset(&maps->maps[first], 0, count * sizeof(maps->maps[0]));

  for (i = 0u; i < count && valid; i++) {
    words       = &table[2u + i * CUDA__TABLE_MAP_WORDS];
    batch       = &batches[i * CUDA__BATCH_WORDS];
    map         = &maps->maps[first + i];
    map->param  = words[0];
    map->box[0] = words[1] == 4u ? words[2] / 2u : words[2];
    map->box[1] = words[3];
    map->box[2] = 1u;

    if ((words[1] != 4u && words[1] != 8u && words[1] != 16u) || (words[4] & ~CUDA__BATCH) != CUDA__SWIZZLE)
      continue;

    if ((words[4] & CUDA__BATCH) != 0u) {
      if (batchWords != count * CUDA__BATCH_WORDS || batch[0] == 0u)
        continue;

      map->factor = batch[0];
    }

    map->bits = words[1];
    valid     = map->param < pipeline->paramCount
                && pipeline->params[map->param].kind == GPUShaderPTXParamBuffer;

    for (j = 0u; j < CUDA_TENSOR_MAP_NUMBERS && valid; j++) {
      valid = cuda__placeNumber(pipeline, maps, words[5u + 2u * j], words[6u + 2u * j], &map->numbers[j]);
    }

    if (map->factor == 0u || !valid)
      continue;

    /* how much a uniform buffer has isn't kept, and it hardly has a batch */
    if (pipeline->params[map->param].bindingType == GPU_BINDING_UNIFORM_BUFFER) {
      map->bits = 0u;
      continue;
    }

    map->room = cuda__useBuffer(maps, map->param);
    valid     = map->room < CUDA_MAX_TENSOR_MAP_BUFFERS;

    for (j = 0u; j < CUDA_TENSOR_BATCH_NUMBERS && valid; j++) {
      valid = cuda__placeNumber(pipeline,
                                maps,
                                batch[1u + 2u * j],
                                batch[2u + 2u * j],
                                &map->numbers[CUDA__APART + j]);
    }
  }

  if (!valid) {
    maps->bufferCount = bufferCount;
    return GPU_ERROR_UNSUPPORTED;
  }

  maps->counts[kernel]    = count;
  pipeline->paramDataSize = maps->bufferOffset + maps->bufferCount * (uint32_t)sizeof(uint64_t);

  return GPU_OK;
}

static bool
cuda__number(const GPUComputePipelineCuda *pipeline,
             const uint8_t                *paramData,
             const GPUCudaNumber          *number,
             uint32_t                     *outValue) {
  const GPUCudaTensorMaps *maps;
  const GPUBufferCuda     *buffer;
  CUdeviceptr              address;
  uint64_t                 offset;
  uint32_t                 size;

  if (number->source == CUDA_NUMBER_VALUE) {
    *outValue = number->value;
    return true;
  }

  if (number->source == CUDA_NUMBER_PUSHED) {
    memcpy(outValue, paramData + number->value, sizeof(*outValue));
    return true;
  }

  maps = pipeline->tensorMaps;
  memcpy(&buffer, paramData + maps->bufferOffset + number->source * sizeof(buffer), sizeof(buffer));
  memcpy(&address, paramData + pipeline->params[maps->buffers[number->source]].dataOffset, sizeof(address));
  offset = address - buffer->address + number->value;
  size   = cuda_contentsSize(buffer);

  if (size < sizeof(*outValue) || offset > size - sizeof(*outValue))
    return false;

  memcpy(outValue, buffer->contents + offset, sizeof(*outValue));

  return true;
}

/* how far apart the matrices of a batch are, in elements, and how many of them a buffer of size bytes has */
static bool
cuda__batch(const GPUCudaTensorMap *map,
            const uint32_t         *numbers,
            uint64_t                size,
            uint64_t               *outApart,
            uint64_t               *outLayers) {
  uint64_t apart;
  uint64_t end;
  uint64_t held;
  uint32_t i;

  apart = map->factor;

  for (i = 0u; i < CUDA_TENSOR_BATCH_NUMBERS; i++) {
    apart *= numbers[CUDA__APART + i];

    /* the kernel has 32 bits for it */
    if (apart == 0u || apart > UINT32_MAX)
      return false;
  }

  end  = (uint64_t)numbers[CUDA__FIRST] + (uint64_t)(numbers[CUDA__ROWS] - 1u) * numbers[CUDA__STRIDE]
         + numbers[CUDA__COLUMNS];
  held = size * 8u / map->bits;

  if (held < end)
    return false;

  *outApart  = apart;
  *outLayers = (held - end) / apart + 1u;

  return true;
}

void
cuda_makeTensorMaps(const GPUComputePipelineCuda *pipeline,
                    uint32_t                      kernel,
                    const uint8_t                *paramData,
                    GPUCudaTensorMapParam        *outParam) {
  static const uint32_t    everyElement[3] = {1u, 1u, 1u};
  const GPUCudaTensorMaps *maps;
  const GPUCudaTensorMap  *map;
  GPUCUDA                 *driver;
  uint64_t                 dims[3];
  uint64_t                 strides[2];
  CUdeviceptr              address;
  uint64_t                 room;
  uint64_t                 first;
  uint64_t                 rowBits;
  uint64_t                 apart;
  uint32_t                 numbers[CUDA_MAX_TENSOR_MAP_NUMBERS];
  uint32_t                 mapCount;
  uint32_t                 count;
  uint32_t                 i;
  uint32_t                 j;

  driver   = pipeline->kernels[kernel].module->driver;
  maps     = pipeline->tensorMaps;
  map      = &maps->maps[kernel == CUDA_KERNEL_PLAIN ? 0u : maps->counts[CUDA_KERNEL_PLAIN]];
  mapCount = maps->counts[kernel];
  memset(outParam, 0, offsetof(GPUCudaTensorMapParam, maps) + mapCount * sizeof(outParam->maps[0]));

  /* a module from elsewhere, on a driver without maps */
  if (!driver->tensorMapEncodeTiled)
    return;

  for (i = 0u; i < mapCount; i++, map++) {
    if (map->bits == 0u)
      continue;

    count = map->factor != 0u ? CUDA_MAX_TENSOR_MAP_NUMBERS : CUDA_TENSOR_MAP_NUMBERS;
    j     = 0u;

    while (j < count && cuda__number(pipeline, paramData, &map->numbers[j], &numbers[j])) {
      j++;
    }

    /* nothing is described of nothing */
    if (j < count || numbers[CUDA__COLUMNS] == 0u || numbers[CUDA__ROWS] == 0u)
      continue;

    apart   = 0u;
    dims[2] = 0u;

    if (map->factor != 0u) {
      memcpy(&room, paramData + maps->bufferOffset + map->room * sizeof(room), sizeof(room));

      if (!cuda__batch(map, numbers, room, &apart, &dims[2]))
        continue;
    }

    memcpy(&address, paramData + pipeline->params[map->param].dataOffset, sizeof(address));
    first       = (uint64_t)numbers[CUDA__FIRST] * map->bits;
    rowBits     = (uint64_t)numbers[CUDA__STRIDE] * map->bits;
    apart      *= map->bits;
    address    += first / 8u;
    strides[0]  = rowBits / 8u;
    strides[1]  = apart / 8u;
    dims[0]     = map->bits == 4u ? ((uint64_t)numbers[CUDA__COLUMNS] + 1u) / 2u : numbers[CUDA__COLUMNS];
    dims[1]     = numbers[CUDA__ROWS];

    /* what the engine can't address, on 16 bytes */
    if ((first & 7u) != 0u || (address & 15u) != 0u || (rowBits & 127u) != 0u || (apart & 127u) != 0u)
      continue;

    if (driver->tensorMapEncodeTiled(&outParam->maps[i],
                                     map->bits == 16u ? CU_TENSOR_MAP_DATA_TYPE_UINT16 : CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                     map->factor != 0u ? 3u : 2u,
                                     (void *)(uintptr_t)address,
                                     dims,
                                     strides,
                                     map->box,
                                     everyElement,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE,
                                     CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS) {
      outParam->made |= 1u << i;
    }
  }
}
