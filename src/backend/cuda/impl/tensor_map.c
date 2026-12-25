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
  CUDA__TABLE_MAX_WORDS = 2u + CUDA_MAX_TENSOR_MAPS * CUDA__TABLE_MAP_WORDS
};

/* the numbers' order in the table */
enum {
  CUDA__FIRST   = 0u,
  CUDA__COLUMNS = 1u,
  CUDA__ROWS    = 2u,
  CUDA__STRIDE  = 3u
};

/* the entry's table, in host memory. outCount: its words, 0 where it has none */
static GPUResult
cuda__readTable(const GPUCudaModule *module,
                const char          *entryPoint,
                uint32_t             table[CUDA__TABLE_MAX_WORDS],
                uint32_t            *outCount) {
  static const char prefix[] = "tensor_maps_";
  GPUCUDA          *driver;
  char             *name;
  CUdeviceptr       address;
  size_t            size;
  size_t            length;
  CUresult          result;

  driver    = module->driver;
  length    = strlen(entryPoint) + 1u;
  *outCount = 0u;

  if (!(name = malloc(sizeof(prefix) - 1u + length)))
    return GPU_ERROR_OUT_OF_MEMORY;

  memcpy(name, prefix, sizeof(prefix) - 1u);
  memcpy(name + sizeof(prefix) - 1u, entryPoint, length);

  if (cuda_push(driver, module->context) != GPU_OK) {
    free(name);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  size   = 0u;
  result = driver->moduleGetGlobal(&address, &size, module->module, name);

  if (result == CUDA_SUCCESS && size <= CUDA__TABLE_MAX_WORDS * sizeof(table[0]))
    result = driver->memcpyDtoH(table, address, size);

  cuda_pop(driver);
  free(name);

  if (result == CUDA_ERROR_NOT_FOUND)
    return GPU_OK;

  if (result != CUDA_SUCCESS)
    return GPU_ERROR_BACKEND_FAILURE;

  /* another layout, whose parameter is unknown here */
  if (size < 2u * sizeof(table[0]) || size > CUDA__TABLE_MAX_WORDS * sizeof(table[0])
      || table[0] != CUDA__TABLE_VERSION || table[1] == 0u || table[1] > CUDA_MAX_TENSOR_MAPS
      || size != (2u + table[1] * CUDA__TABLE_MAP_WORDS) * sizeof(table[0])) {
    return GPU_ERROR_UNSUPPORTED;
  }

  *outCount = table[1];

  return GPU_OK;
}

/* where the host finds the number that word value of param is */
static bool
cuda__placeNumber(const GPUComputePipelineCuda *pipeline,
                  GPUCudaTensorMaps            *maps,
                  uint32_t                      param,
                  uint32_t                      value,
                  GPUCudaNumber                *outNumber) {
  const GPUShaderPTXParamInfo *info;
  uint32_t                     i;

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

  for (i = 0u; i < maps->uniformCount && maps->uniforms[i] != param; i++) {}

  if (i == maps->uniformCount)
    maps->uniforms[maps->uniformCount++] = param;

  outNumber->source = i;

  return true;
}

GPUResult
cuda_readTensorMaps(GPUComputePipelineCuda *pipeline, const char *entryPoint) {
  uint32_t           table[CUDA__TABLE_MAX_WORDS];
  GPUCudaTensorMaps *maps;
  GPUCudaTensorMap  *map;
  const uint32_t    *words;
  GPUResult          result;
  uint32_t           count;
  uint32_t           i;
  uint32_t           j;
  bool               valid;

  if ((result = cuda__readTable(pipeline->module, entryPoint, table, &count)) != GPU_OK || count == 0u)
    return result;

  if (!(maps = calloc(1, sizeof(*maps) + count * sizeof(maps->maps[0]))))
    return GPU_ERROR_OUT_OF_MEMORY;

  maps->count = count;
  valid       = true;

  for (i = 0u; i < count && valid; i++) {
    words        = &table[2u + i * CUDA__TABLE_MAP_WORDS];
    map          = &maps->maps[i];
    map->param  = words[0];
    map->box[0] = words[1] == 4u ? words[2] / 2u : words[2];
    map->box[1] = words[3];

    if ((words[1] != 4u && words[1] != 8u && words[1] != 16u) || words[4] != 128u)
      continue;

    map->bits = words[1];
    valid     = map->param < pipeline->paramCount
                && pipeline->params[map->param].kind == GPUShaderPTXParamBuffer;

    for (j = 0u; j < CUDA_TENSOR_MAP_NUMBERS && valid; j++) {
      valid = cuda__placeNumber(pipeline, maps, words[5u + 2u * j], words[6u + 2u * j], &map->numbers[j]);
    }
  }

  if (!valid) {
    free(maps);
    return GPU_ERROR_UNSUPPORTED;
  }

  maps->uniformOffset     = (pipeline->paramDataSize + 7u) & ~7u;
  pipeline->paramDataSize = maps->uniformOffset + maps->uniformCount * (uint32_t)sizeof(GPUBufferCuda *);
  pipeline->tensorMaps    = maps;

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
  memcpy(&buffer, paramData + maps->uniformOffset + number->source * sizeof(buffer), sizeof(buffer));
  memcpy(&address, paramData + pipeline->params[maps->uniforms[number->source]].dataOffset, sizeof(address));
  offset = address - buffer->address + number->value;
  size   = cuda_contentsSize(buffer);

  if (size < sizeof(*outValue) || offset > size - sizeof(*outValue))
    return false;

  memcpy(outValue, buffer->contents + offset, sizeof(*outValue));

  return true;
}

void
cuda_makeTensorMaps(const GPUComputePipelineCuda *pipeline, const uint8_t *paramData, GPUCudaTensorMapParam *outParam) {
  static const uint32_t    everyElement[2] = {1u, 1u};
  const GPUCudaTensorMaps *maps;
  const GPUCudaTensorMap  *map;
  GPUCUDA                 *driver;
  uint64_t                 dims[2];
  CUdeviceptr              address;
  uint64_t                 first;
  uint64_t                 rowBits;
  uint64_t                 rowBytes;
  uint32_t                 numbers[CUDA_TENSOR_MAP_NUMBERS];
  uint32_t                 i;
  uint32_t                 j;

  driver = pipeline->module->driver;
  maps   = pipeline->tensorMaps;
  memset(outParam, 0, offsetof(GPUCudaTensorMapParam, maps) + maps->count * sizeof(outParam->maps[0]));

  /* a module from elsewhere, on a driver without maps */
  if (!driver->tensorMapEncodeTiled)
    return;

  for (i = 0u; i < maps->count; i++) {
    map = &maps->maps[i];

    if (map->bits == 0u)
      continue;

    j = 0u;

    while (j < CUDA_TENSOR_MAP_NUMBERS && cuda__number(pipeline, paramData, &map->numbers[j], &numbers[j])) {
      j++;
    }

    if (j < CUDA_TENSOR_MAP_NUMBERS)
      continue;

    memcpy(&address, paramData + pipeline->params[map->param].dataOffset, sizeof(address));
    first     = (uint64_t)numbers[CUDA__FIRST] * map->bits;
    rowBits   = (uint64_t)numbers[CUDA__STRIDE] * map->bits;
    address  += first / 8u;
    rowBytes  = rowBits / 8u;
    dims[0]   = map->bits == 4u ? ((uint64_t)numbers[CUDA__COLUMNS] + 1u) / 2u : numbers[CUDA__COLUMNS];
    dims[1]   = numbers[CUDA__ROWS];

    /* what the engine can't address, on 16 bytes, or has nothing of */
    if ((first & 7u) != 0u || (address & 15u) != 0u || (rowBits & 127u) != 0u || dims[0] == 0u || dims[1] == 0u)
      continue;

    if (driver->tensorMapEncodeTiled(&outParam->maps[i],
                                     map->bits == 16u ? CU_TENSOR_MAP_DATA_TYPE_UINT16 : CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                     2u,
                                     (void *)(uintptr_t)address,
                                     dims,
                                     &rowBytes,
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
