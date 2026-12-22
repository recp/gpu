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

#include "../common.h"
#include "adapter_internal.h"
#include "device_internal.h"

#include <us/compiler.h>

#include <stdlib.h>
#include <string.h>

/* the 8x8x8 forms USL keeps in registers where a device has none of its own
 * (us/compiler.h): a and b of one type, c and the result of another, compute
 * kernels. bit i of a form mask is gpu_emulatedMatrixForms[i] */
static const GPUSubgroupMatrixComponentTypeEXT gpu_emulatedMatrixForms[][2] = {
  {GPU_SUBGROUP_MATRIX_COMPONENT_F16_EXT, GPU_SUBGROUP_MATRIX_COMPONENT_F16_EXT},
  {GPU_SUBGROUP_MATRIX_COMPONENT_F16_EXT, GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT},
  {GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT, GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT},
  {GPU_SUBGROUP_MATRIX_COMPONENT_I8_EXT,  GPU_SUBGROUP_MATRIX_COMPONENT_I32_EXT},
  {GPU_SUBGROUP_MATRIX_COMPONENT_U8_EXT,  GPU_SUBGROUP_MATRIX_COMPONENT_I32_EXT},
  {GPU_SUBGROUP_MATRIX_COMPONENT_I32_EXT, GPU_SUBGROUP_MATRIX_COMPONENT_I32_EXT},
  {GPU_SUBGROUP_MATRIX_COMPONENT_I8_EXT,  GPU_SUBGROUP_MATRIX_COMPONENT_I8_EXT},
  {GPU_SUBGROUP_MATRIX_COMPONENT_U8_EXT,  GPU_SUBGROUP_MATRIX_COMPONENT_U8_EXT}
};

/* gpu_emulatedMatrixForms' as USL names them (USL_SUBGROUP_MATRIX_FORM) */
static const USLSubgroupMatrixFormElem gpu_uslMatrixForms[][2] = {
  {USL_SUBGROUP_MATRIX_FORM_F16, USL_SUBGROUP_MATRIX_FORM_F16},
  {USL_SUBGROUP_MATRIX_FORM_F16, USL_SUBGROUP_MATRIX_FORM_F32},
  {USL_SUBGROUP_MATRIX_FORM_F32, USL_SUBGROUP_MATRIX_FORM_F32},
  {USL_SUBGROUP_MATRIX_FORM_I8,  USL_SUBGROUP_MATRIX_FORM_I32},
  {USL_SUBGROUP_MATRIX_FORM_U8,  USL_SUBGROUP_MATRIX_FORM_I32},
  {USL_SUBGROUP_MATRIX_FORM_I32, USL_SUBGROUP_MATRIX_FORM_I32},
  {USL_SUBGROUP_MATRIX_FORM_I8,  USL_SUBGROUP_MATRIX_FORM_I8},
  {USL_SUBGROUP_MATRIX_FORM_U8,  USL_SUBGROUP_MATRIX_FORM_U8}
};

_Static_assert(GPU_ARRAY_LEN(gpu_uslMatrixForms) == GPU_ARRAY_LEN(gpu_emulatedMatrixForms), "a USL form a form");

/* the emulated form a property is, as its bit; 0 for any other */
static uint32_t
emulatedMatrixForm(const GPUSubgroupMatrixPropertiesEXT *property) {
  uint32_t i;

  if (property->m != 8u || property->n != 8u || property->k != 8u
      || property->aType != property->bType || property->cType != property->resultType
      || !(property->stages & GPU_SHADER_STAGE_COMPUTE_BIT)
      || property->scope != GPU_SUBGROUP_MATRIX_SCOPE_SUBGROUP_EXT
      || property->saturatingAccumulation)
    return 0u;

  for (i = 0u; i < GPU_ARRAY_LEN(gpu_emulatedMatrixForms); i++) {
    if (property->aType == gpu_emulatedMatrixForms[i][0]
        && property->cType == gpu_emulatedMatrixForms[i][1])
      return 1u << i;
  }

  return 0u;
}

/* the backend's own properties: into `into` (capacity entries) or, past it,
 * into memory of their own (*outOwned, freed by the caller) */
static uint32_t
ownMatrixProperties(const GPUAdapter               *adapter,
                    GPUSubgroupMatrixPropertiesEXT *into,
                    uint32_t                        capacity,
                    GPUSubgroupMatrixPropertiesEXT **outList,
                    GPUSubgroupMatrixPropertiesEXT **outOwned) {
  GPUApi  *api;
  uint32_t count;

  *outList  = NULL;
  *outOwned = NULL;
  count     = 0u;

  if (!(api = adapterApi(adapter)) || !api->device.getSubgroupMatrixProperties
      || !api->device.supportsFeature
      || !api->device.supportsFeature((GPUAdapter *)adapter, GPU_FEATURE_SUBGROUP_MATRIX)
      || api->device.getSubgroupMatrixProperties(adapter, &count, NULL) != GPU_OK
      || count == 0u)
    return 0u;

  if (!into || capacity < count) {
    if (SIZE_MAX / count < sizeof(**outOwned) || !(*outOwned = malloc((size_t)count * sizeof(**outOwned))))
      return 0u;

    into = *outOwned;
  }

  if (api->device.getSubgroupMatrixProperties(adapter, &count, into) != GPU_OK) {
    free(*outOwned);
    *outOwned = NULL;
    return 0u;
  }

  *outList = into;
  return count;
}

uint32_t
gpuSubgroupMatrixOwnForms(const GPUAdapter *adapter) {
  GPUSubgroupMatrixPropertiesEXT *list;
  GPUSubgroupMatrixPropertiesEXT *owned;
  uint32_t                        count;
  uint32_t                        forms;
  uint32_t                        i;

  count = ownMatrixProperties(adapter, NULL, 0u, &list, &owned);

  for (forms = 0u, i = 0u; i < count; i++)
    forms |= emulatedMatrixForm(&list[i]);

  free(owned);
  return forms;
}

uint32_t
gpuSubgroupMatrixUSLForms(uint32_t forms) {
  uint32_t usl, i;

  for (usl = 0u, i = 0u; i < GPU_ARRAY_LEN(gpu_uslMatrixForms); i++) {
    if (forms & (1u << i))
      usl |= USL_SUBGROUP_MATRIX_FORM(gpu_uslMatrixForms[i][0], gpu_uslMatrixForms[i][1]);
  }

  return usl;
}

GPU_EXPORT
GPUResult
GPUGetSubgroupMatrixPropertiesEXT(const GPUAdapter               *adapter,
                                  uint32_t                       *inoutPropertyCount,
                                  GPUSubgroupMatrixPropertiesEXT *outProperties) {
  GPUSubgroupMatrixPropertiesEXT *list;
  GPUSubgroupMatrixPropertiesEXT *owned;
  GPUSubgroupMatrixPropertiesEXT  property;
  GPUApi                         *api;
  uint32_t                        capacity;
  uint32_t                        count;
  uint32_t                        total;
  uint32_t                        forms;
  uint32_t                        i;

  if (!adapter || !inoutPropertyCount) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  capacity = outProperties ? *inoutPropertyCount : 0u;
  count    = ownMatrixProperties(adapter, outProperties, capacity, &list, &owned);

  /* the device's own first, then the 8x8x8 forms USL holds in registers
   * wherever kernels run */
  for (forms = 0u, i = 0u; i < count; i++)
    forms |= emulatedMatrixForm(&list[i]);

  if (owned && outProperties)
    memcpy(outProperties, owned, (size_t)capacity * sizeof(*outProperties));

  free(owned);

  /* the device's own, but in registers where kernels are one lane wide (USL holds each in its lane) */
  if (outProperties && count) {
    bool oneLane = !(adapterSubgroupStages(adapter) & GPU_SHADER_STAGE_COMPUTE_BIT);

    for (i = 0u; i < count && i < capacity; i++)
      outProperties[i].emulated = oneLane;
  }

  if (!(api = adapterApi(adapter)) || !GPUIsFeatureSupported((GPUAdapter *)adapter, GPU_FEATURE_COMPUTE))
    forms = (1u << GPU_ARRAY_LEN(gpu_emulatedMatrixForms)) - 1u;

  total = count;

  for (i = 0u; i < GPU_ARRAY_LEN(gpu_emulatedMatrixForms); i++) {
    if (forms & (1u << i))
      continue;

    if (total < capacity) {
      memset(&property, 0, sizeof(property));
      property.m          = 8u;
      property.n          = 8u;
      property.k          = 8u;
      property.aType      = gpu_emulatedMatrixForms[i][0];
      property.bType      = gpu_emulatedMatrixForms[i][0];
      property.cType      = gpu_emulatedMatrixForms[i][1];
      property.resultType = gpu_emulatedMatrixForms[i][1];
      property.stages     = GPU_SHADER_STAGE_COMPUTE_BIT;
      property.scope      = GPU_SUBGROUP_MATRIX_SCOPE_SUBGROUP_EXT;
      property.emulated   = true;

      outProperties[total] = property;
    }

    total++;
  }

  *inoutPropertyCount = total;

  if (total == 0u) {
    return GPU_ERROR_UNSUPPORTED;
  }

  return outProperties && capacity < total ? GPU_ERROR_INSUFFICIENT_CAPACITY : GPU_OK;
}
