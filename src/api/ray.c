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
#include "buffer_internal.h"
#include "cmdqueue_internal.h"
#include "compute_internal.h"
#include "descr/descriptor_internal.h"
#include "device_internal.h"
#include "library_internal.h"
#include "pipeline_cache_internal.h"
#include "ray_internal.h"
#include "render/pipeline_internal.h"
#include "tile_internal.h"

enum {
  GPU_ACCELERATION_STRUCTURE_BUILD_FLAGS_EXT =
    GPU_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_EXT |
    GPU_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_EXT |
    GPU_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_EXT,
  GPU_ACCELERATION_STRUCTURE_GEOMETRY_FLAGS_EXT =
    GPU_ACCELERATION_STRUCTURE_GEOMETRY_NON_OPAQUE_BIT_EXT,
  GPU_ACCELERATION_STRUCTURE_INSTANCE_FLAGS_EXT =
    GPU_ACCELERATION_STRUCTURE_INSTANCE_DISABLE_CULL_BIT_EXT |
    GPU_ACCELERATION_STRUCTURE_INSTANCE_FORCE_OPAQUE_BIT_EXT |
    GPU_ACCELERATION_STRUCTURE_INSTANCE_FORCE_NON_OPAQUE_BIT_EXT
};

static const GPUShaderStageFlags GPU_RAY_TRACING_GENERAL_STAGE_FLAGS_EXT =
  GPU_SHADER_STAGE_RAY_GENERATION_BIT |
  GPU_SHADER_STAGE_MISS_BIT |
  GPU_SHADER_STAGE_CALLABLE_BIT;

static const GPUShaderStageFlags GPU_RAY_TRACING_STAGE_FLAGS_EXT =
  GPU_SHADER_STAGE_RAY_GENERATION_BIT |
  GPU_SHADER_STAGE_MISS_BIT |
  GPU_SHADER_STAGE_CALLABLE_BIT |
  GPU_SHADER_STAGE_CLOSEST_HIT_BIT |
  GPU_SHADER_STAGE_ANY_HIT_BIT |
  GPU_SHADER_STAGE_INTERSECTION_BIT;

static bool
rayTypeValid(GPUAccelerationStructureTypeEXT type) {
  return type == GPU_ACCELERATION_STRUCTURE_BOTTOM_LEVEL_EXT
         || type == GPU_ACCELERATION_STRUCTURE_TOP_LEVEL_EXT;
}

static bool
rayChainValid(const GPUChainedStruct *chain,
              GPUStructureType        type,
              size_t                  size) {
  return chain
         && (chain->sType == GPU_STRUCTURE_TYPE_NONE || chain->sType == type)
         && (chain->structSize == 0u || chain->structSize >= size)
         && chain->pNext == NULL;
}

static bool
rayRangeValid(const GPUBuffer *buffer,
              uint64_t         offset,
              uint64_t         count,
              uint64_t         stride,
              uint64_t         elementSize) {
  uint64_t sizeBytes;

  if (!buffer || count == 0u || stride < elementSize
      || count - 1u > (UINT64_MAX - elementSize) / stride) {
    return false;
  }

  sizeBytes = (count - 1u) * stride + elementSize;

  return bufferRangeValid(buffer, offset, sizeBytes);
}

static bool
rayTriangleValid(GPUDevice                                         *device,
                 const GPUAccelerationStructureTriangleGeometryEXT *geometry) {
  uint64_t indexSize;

  if (!geometry || !geometry->vertexBuffer
      || geometry->vertexBuffer->device != device
      || !bufferHasUsage(geometry->vertexBuffer,
                         GPU_BUFFER_USAGE_ACCELERATION_STRUCTURE_INPUT_EXT)
      || geometry->vertexFormat != GPU_VERTEX_FORMAT_FLOAT32X3
      || geometry->vertexCount == 0u
      || geometry->vertexStride < 12u
      || (geometry->flags & ~GPU_ACCELERATION_STRUCTURE_GEOMETRY_FLAGS_EXT) != 0u
      || !rayRangeValid(geometry->vertexBuffer,
                        geometry->vertexOffset,
                        geometry->vertexCount,
                        geometry->vertexStride,
                        12u)) {
    return false;
  }

  if (!geometry->indexBuffer) {
    return geometry->vertexCount >= 3u
           && geometry->vertexCount % 3u == 0u
           && geometry->indexCount == 0u && geometry->indexOffset == 0u;
  }

  if (geometry->indexBuffer->device != device
      || !bufferHasUsage(geometry->indexBuffer,
                         GPU_BUFFER_USAGE_ACCELERATION_STRUCTURE_INPUT_EXT)
      || geometry->indexCount < 3u || geometry->indexCount % 3u != 0u
      || (geometry->indexType != GPU_INDEX_TYPE_UINT16
          && geometry->indexType != GPU_INDEX_TYPE_UINT32)) {
    return false;
  }

  indexSize = geometry->indexType == GPU_INDEX_TYPE_UINT32 ? 4u : 2u;

  return rayRangeValid(geometry->indexBuffer,
                       geometry->indexOffset,
                       geometry->indexCount,
                       indexSize,
                       indexSize);
}

static bool
rayAABBValid(GPUDevice                                     *device,
             const GPUAccelerationStructureAABBGeometryEXT *geometry) {
  return geometry && geometry->buffer
         && geometry->buffer->device == device
         && bufferHasUsage(geometry->buffer,
                           GPU_BUFFER_USAGE_ACCELERATION_STRUCTURE_INPUT_EXT)
         && geometry->stride >= 24u && geometry->stride % 8u == 0u
         && (geometry->flags & ~GPU_ACCELERATION_STRUCTURE_GEOMETRY_FLAGS_EXT) == 0u
         && rayRangeValid(geometry->buffer,
                          geometry->offset,
                          geometry->count,
                          geometry->stride,
                          24u);
}

static bool
rayGeometryValid(GPUDevice                                 *device,
                 const GPUAccelerationStructureGeometryEXT *geometry) {
  if (!geometry) {
    return false;
  }

  switch (geometry->type) {
    case GPU_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_EXT:
      return rayTriangleValid(device, &geometry->triangles);
    case GPU_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_EXT:
      return rayAABBValid(device, &geometry->aabbs);
    default:
      return false;
  }
}

static bool
rayInstanceValid(GPUDevice                                 *device,
                 const GPUAccelerationStructureInstanceEXT *instance) {
  if (!instance || !instance->structure
      || instance->structure->device != device
      || instance->structure->type != GPU_ACCELERATION_STRUCTURE_BOTTOM_LEVEL_EXT
      || instance->hitGroupOffset > 0x00ffffffu
      || (instance->flags & ~GPU_ACCELERATION_STRUCTURE_INSTANCE_FLAGS_EXT) != 0u) {
    return false;
  }

  return (instance->flags &
          (GPU_ACCELERATION_STRUCTURE_INSTANCE_FORCE_OPAQUE_BIT_EXT |
           GPU_ACCELERATION_STRUCTURE_INSTANCE_FORCE_NON_OPAQUE_BIT_EXT)) !=
         (GPU_ACCELERATION_STRUCTURE_INSTANCE_FORCE_OPAQUE_BIT_EXT |
          GPU_ACCELERATION_STRUCTURE_INSTANCE_FORCE_NON_OPAQUE_BIT_EXT);
}

static GPUResult
validateRayBuildInfo(GPUDevice                                  *device,
                     const GPUAccelerationStructureBuildInfoEXT *info) {
  uint32_t i;
  uint32_t j;

  if (!device || !info
      || !rayChainValid(&info->chain,
                        GPU_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_INFO_EXT,
                        sizeof(*info))
      || !rayTypeValid(info->type)
      || (info->flags & ~GPU_ACCELERATION_STRUCTURE_BUILD_FLAGS_EXT) != 0u
      || (info->mode != GPU_ACCELERATION_STRUCTURE_BUILD_EXT
          && info->mode != GPU_ACCELERATION_STRUCTURE_UPDATE_EXT)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->mode == GPU_ACCELERATION_STRUCTURE_BUILD_EXT && info->source) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->mode == GPU_ACCELERATION_STRUCTURE_UPDATE_EXT
      && (!info->source || info->source->device != device
          || info->source->type != info->type
          || (info->flags & GPU_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_EXT) == 0u)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->type == GPU_ACCELERATION_STRUCTURE_BOTTOM_LEVEL_EXT) {
    if (!info->bottomLevel.pGeometries
        || info->bottomLevel.geometryCount == 0u) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    for (i = 0u; i < info->bottomLevel.geometryCount; i++) {
      if (!rayGeometryValid(device, &info->bottomLevel.pGeometries[i])) {
        return GPU_ERROR_INVALID_ARGUMENT;
      }
    }
  } else {
    if (!info->topLevel.pInstances || info->topLevel.instanceCount == 0u) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    for (j = 0u; j < info->topLevel.instanceCount; j++) {
      if (!rayInstanceValid(device, &info->topLevel.pInstances[j])) {
        return GPU_ERROR_INVALID_ARGUMENT;
      }
    }
  }

  return GPU_OK;
}

static bool
intersectionFunctionStageValid(GPUShaderStageFlags stage,
                               GPUShaderStageFlags allowed) {
  return stage != 0u
         && (stage & (stage - 1u)) == 0u
         && (stage & allowed) != 0u;
}

/* a function the library's target can't run: the library's others still do */
static bool
intersectionFunctionsRefused(const GPUShaderLibrary *library, const GPUIntersectionFunctionPipelineEXT *info) {
  uint32_t i;

  for (i = 0u; library && shaderEntrySetAny(library, &library->_refused) && i < info->functionCount; i++) {
    if (shaderEntryRefused(library, info->pFunctions[i].entryPoint))
      return true;
  }

  return false;
}

static bool
intersectionFunctionListValid(const GPUShaderLibrary                   *library,
                              const GPUIntersectionFunctionPipelineEXT *info,
                              GPUShaderStageFlags                       allowedStages) {
  const GPUIntersectionFunctionEXT *function;
  const GPUIntersectionFunctionEXT *previous;
  GPUShaderStageFlags               reflectedStage;
  uint32_t                          i;
  uint32_t                          j;

  if (!library || !info || !info->pFunctions || info->functionCount == 0u
      || (info->chain.structSize != 0u
          && info->chain.structSize < sizeof(*info))) {
    return false;
  }

  for (i = 0u; i < info->functionCount; i++) {
    function = &info->pFunctions[i];

    if (!function->entryPoint || function->entryPoint[0] == '\0'
        || !intersectionFunctionStageValid(function->stage, allowedStages)) {
      return false;
    }

    if (getShaderLibraryEntryStage(library,
                                   function->entryPoint,
                                   &reflectedStage)
        && reflectedStage != GPU_SHADER_STAGE_INTERSECTION_BIT) {
      return false;
    }

    for (j = 0u; j < i; j++) {
      previous = &info->pFunctions[j];

      if (previous->stage == function->stage
          && strcmp(previous->entryPoint, function->entryPoint) == 0) {
        return false;
      }
    }
  }

  return true;
}

static bool
rayTracingGeneralStageValid(GPUShaderStageFlags stage) {
  return stage != 0u
         && (stage & (stage - 1u)) == 0u
         && (stage & GPU_RAY_TRACING_GENERAL_STAGE_FLAGS_EXT) != 0u;
}

static bool
rayTracingEntryStage(const GPUShaderLibrary *library,
                     const char             *entry,
                     GPUShaderStageFlags     requested,
                     GPUShaderStageFlags     expected,
                     GPUShaderStageFlags    *outStage) {
  GPUShaderStageFlags reflected;

  if (!library || !entry || !entry[0] || !outStage) {
    return false;
  }

  reflected = 0u;

  if (getShaderLibraryEntryStage(library, entry, &reflected)) {
    if ((requested && requested != reflected)
        || (expected && expected != reflected)) {
      return false;
    }

    *outStage = reflected;
    return true;
  }

  if (requested && (!expected || requested == expected)) {
    *outStage = requested;
    return true;
  }

  if (expected) {
    *outStage = expected;
    return true;
  }

  return false;
}

static bool
rayTracingGroupValid(const GPUShaderLibrary            *library,
                     const GPURayTracingShaderGroupEXT *group,
                     GPUShaderStageFlags               *outGeneralStage) {
  GPUShaderStageFlags stage;

  if (!library || !group || !outGeneralStage) {
    return false;
  }

  *outGeneralStage = 0u;

  switch (group->type) {
    case GPU_RAY_TRACING_SHADER_GROUP_GENERAL_EXT:
      if (!group->generalEntry || group->closestHitEntry
          || group->anyHitEntry || group->intersectionEntry) {
        return false;
      }

      if (!rayTracingEntryStage(library,
                                group->generalEntry,
                                group->generalStage,
                                0u,
                                &stage)
          || !rayTracingGeneralStageValid(stage)) {
        return false;
      }

      *outGeneralStage = stage;
      return true;

    case GPU_RAY_TRACING_SHADER_GROUP_TRIANGLES_HIT_EXT:
      if (group->generalEntry || group->intersectionEntry
          || group->generalStage
          || (!group->closestHitEntry && !group->anyHitEntry)) {
        return false;
      }

      if (group->closestHitEntry
          && !rayTracingEntryStage(library,
                                   group->closestHitEntry,
                                   0u,
                                   GPU_SHADER_STAGE_CLOSEST_HIT_BIT,
                                   &stage)) {
        return false;
      }

      return !group->anyHitEntry
             || rayTracingEntryStage(library,
                                     group->anyHitEntry,
                                     0u,
                                     GPU_SHADER_STAGE_ANY_HIT_BIT,
                                     &stage);

    case GPU_RAY_TRACING_SHADER_GROUP_PROCEDURAL_HIT_EXT:
      if (group->generalEntry || group->generalStage
          || !group->intersectionEntry) {
        return false;
      }

      if (!rayTracingEntryStage(library,
                                group->intersectionEntry,
                                0u,
                                GPU_SHADER_STAGE_INTERSECTION_BIT,
                                &stage)
          || (group->closestHitEntry
              && !rayTracingEntryStage(library,
                                       group->closestHitEntry,
                                       0u,
                                       GPU_SHADER_STAGE_CLOSEST_HIT_BIT,
                                       &stage))
          || (group->anyHitEntry
              && !rayTracingEntryStage(library,
                                       group->anyHitEntry,
                                       0u,
                                       GPU_SHADER_STAGE_ANY_HIT_BIT,
                                       &stage))) {
        return false;
      }

      return true;
  }

  return false;
}

static uint32_t
rayTracingGroupEntryCount(const GPURayTracingShaderGroupEXT *group) {
  if (!group) {
    return 0u;
  }

  return (group->generalEntry ? 1u : 0u) +
         (group->closestHitEntry ? 1u : 0u) +
         (group->anyHitEntry ? 1u : 0u) +
         (group->intersectionEntry ? 1u : 0u);
}

static void
rayTracingGroupEntries(const GPURayTracingShaderGroupEXT *group,
                       const char                       **entries,
                       uint32_t                          *index) {
  if (group->generalEntry)
    entries[(*index)++] = group->generalEntry;

  if (group->closestHitEntry)
    entries[(*index)++] = group->closestHitEntry;

  if (group->anyHitEntry)
    entries[(*index)++] = group->anyHitEntry;

  if (group->intersectionEntry)
    entries[(*index)++] = group->intersectionEntry;
}

static void
accumulateRayInterface(const GPUShaderLibrary *library,
                       const char             *entry,
                       GPUShaderStageFlags     stage,
                       uint32_t               *maxPayloadSizeBytes,
                       uint32_t               *maxHitAttributeSizeBytes,
                       bool                   *payloadMetadataMissing,
                       bool                   *hitMetadataMissing,
                       bool                   *callableMetadataMissing) {
  uint32_t payloadSizeBytes;
  uint32_t hitAttributeSizeBytes;
  uint32_t callableDataSizeBytes;
  bool     requirePayload;
  bool     requireHitAttribute;
  bool     requireCallableData;
  bool     reflected;

  if (!entry) {
    return;
  }

  requirePayload      = stage == GPU_SHADER_STAGE_MISS_BIT
                        || stage == GPU_SHADER_STAGE_CLOSEST_HIT_BIT
                        || stage == GPU_SHADER_STAGE_ANY_HIT_BIT;
  requireHitAttribute = stage == GPU_SHADER_STAGE_CLOSEST_HIT_BIT
                        || stage == GPU_SHADER_STAGE_ANY_HIT_BIT;
  requireCallableData = stage == GPU_SHADER_STAGE_CALLABLE_BIT;
  reflected           = getShaderLibraryRayInterfaceInfo(library,
                                                         entry,
                                                         stage,
                                                         &payloadSizeBytes,
                                                         &hitAttributeSizeBytes,
                                                         &callableDataSizeBytes) != 0;

  if (requirePayload && (!reflected || payloadSizeBytes == 0u)) {
    *payloadMetadataMissing = true;
  } else if (reflected && payloadSizeBytes > *maxPayloadSizeBytes) {
    *maxPayloadSizeBytes = payloadSizeBytes;
  }

  if (requireHitAttribute && (!reflected || hitAttributeSizeBytes == 0u)) {
    *hitMetadataMissing = true;
  } else if (reflected
             && hitAttributeSizeBytes > *maxHitAttributeSizeBytes) {
    *maxHitAttributeSizeBytes = hitAttributeSizeBytes;
  }

  if (requireCallableData && reflected && callableDataSizeBytes == 0u) {
    *callableMetadataMissing = true;
  }
}

static bool
resolveRayInterfaceLimits(const GPUShaderLibrary            *library,
                          const GPURayTracingShaderGroupEXT *groups,
                          const GPUShaderStageFlags         *generalStages,
                          uint32_t                           groupCount,
                          uint32_t                           requestedPayloadSizeBytes,
                          uint32_t                           requestedHitAttributeSizeBytes,
                          uint32_t                          *outPayloadSizeBytes,
                          uint32_t                          *outHitAttributeSizeBytes) {
  const GPURayTracingShaderGroupEXT *group;
  uint32_t                           reflectedPayloadSizeBytes;
  uint32_t                           reflectedHitAttributeSizeBytes;
  uint32_t                           i;
  GPUShaderStageFlags                stage;
  bool                               payloadMetadataMissing;
  bool                               hitMetadataMissing;
  bool                               callableMetadataMissing;

  reflectedPayloadSizeBytes      = 0u;
  reflectedHitAttributeSizeBytes = 0u;
  payloadMetadataMissing         = false;
  hitMetadataMissing             = false;
  callableMetadataMissing        = false;

  for (i = 0u; i < groupCount; i++) {
    group = &groups[i];

    if (group->type == GPU_RAY_TRACING_SHADER_GROUP_GENERAL_EXT) {
      stage = generalStages[i];

      accumulateRayInterface(library,
                             group->generalEntry,
                             stage,
                             &reflectedPayloadSizeBytes,
                             &reflectedHitAttributeSizeBytes,
                             &payloadMetadataMissing,
                             &hitMetadataMissing,
                             &callableMetadataMissing);
      continue;
    }

    accumulateRayInterface(library,
                           group->closestHitEntry,
                           GPU_SHADER_STAGE_CLOSEST_HIT_BIT,
                           &reflectedPayloadSizeBytes,
                           &reflectedHitAttributeSizeBytes,
                           &payloadMetadataMissing,
                           &hitMetadataMissing,
                           &callableMetadataMissing);
    accumulateRayInterface(library,
                           group->anyHitEntry,
                           GPU_SHADER_STAGE_ANY_HIT_BIT,
                           &reflectedPayloadSizeBytes,
                           &reflectedHitAttributeSizeBytes,
                           &payloadMetadataMissing,
                           &hitMetadataMissing,
                           &callableMetadataMissing);
    accumulateRayInterface(library,
                           group->intersectionEntry,
                           GPU_SHADER_STAGE_INTERSECTION_BIT,
                           &reflectedPayloadSizeBytes,
                           &reflectedHitAttributeSizeBytes,
                           &payloadMetadataMissing,
                           &hitMetadataMissing,
                           &callableMetadataMissing);
  }

  if ((requestedPayloadSizeBytes == 0u && payloadMetadataMissing)
      || (requestedHitAttributeSizeBytes == 0u && hitMetadataMissing)
      || callableMetadataMissing
      || (requestedPayloadSizeBytes > 0u
          && requestedPayloadSizeBytes < reflectedPayloadSizeBytes)
      || (requestedHitAttributeSizeBytes > 0u
          && requestedHitAttributeSizeBytes < reflectedHitAttributeSizeBytes)) {
    return false;
  }

  *outPayloadSizeBytes      = requestedPayloadSizeBytes > 0u
                               ? requestedPayloadSizeBytes
                               : reflectedPayloadSizeBytes;
  *outHitAttributeSizeBytes = requestedHitAttributeSizeBytes > 0u
                                ? requestedHitAttributeSizeBytes
                                : reflectedHitAttributeSizeBytes;

  return true;
}

static void
releaseRayTracingPipeline(GPURayTracingPipelineEXT *pipeline) {
  GPUApi *api;

  if (!pipeline) {
    return;
  }
#if defined(_WIN32) || defined(WIN32)
  if (InterlockedDecrement((volatile LONG *)&pipeline->refCount) != 0) {
    return;
  }
#else
  if (__atomic_sub_fetch(&pipeline->refCount, 1u, __ATOMIC_ACQ_REL) != 0u) {
    return;
  }
#endif
  api = pipeline->_api;

  if (api && api->rayTracing.destroyPipeline) {
    api->rayTracing.destroyPipeline(pipeline);
  }

  free(pipeline->generalStages);
  free(pipeline->groupTypes);
  free(pipeline);
}

static bool
shaderTableRecordValid(const GPURayTracingPipelineEXT *pipeline,
                       const GPUShaderTableRecordEXT  *record,
                       GPURayTracingShaderGroupTypeEXT type,
                       GPUShaderStageFlags             stage) {
  uint32_t index;

  if (!pipeline || !record || record->groupIndex >= pipeline->groupCount) {
    return false;
  }

  index = record->groupIndex;

  return pipeline->groupTypes[index] == type
         && (!stage || pipeline->generalStages[index] == stage);
}

GPU_HIDE
GPUResult
attachComputeIntersectionFunctions(GPUDevice                                *device,
                                   GPUShaderLibrary                         *library,
                                   const GPUIntersectionFunctionPipelineEXT *info,
                                   GPUComputePipeline                       *pipeline) {
  GPUShaderFunction **functions;
  GPUApi             *api;
  GPUResult           result;
  uint32_t            created;
  uint32_t            i;

  if (!device || !library || !pipeline
      || !intersectionFunctionListValid(library,
                                        info,
                                        GPU_SHADER_STAGE_COMPUTE_BIT)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!GPUIsFeatureEnabled(device,
                           GPU_FEATURE_INTERSECTION_FUNCTION_TABLE)
      || !(api = deviceApi(device))
      || !api->compute.setIntersectionFunctions
      || intersectionFunctionsRefused(library, info)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(functions = calloc(info->functionCount, sizeof(*functions)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  created = 0u;

  for (; created < info->functionCount; created++) {
    if (!(functions[created] = shaderFunction(library,
                                              info->pFunctions[created].entryPoint))) {
      result = GPU_ERROR_INVALID_ARGUMENT;
      goto cleanup;
    }
  }

  result = api->compute.setIntersectionFunctions(pipeline,
                                                 functions,
                                                 info->functionCount);

cleanup:
  for (i = 0u; i < created; i++) {
    destroyShaderFunction(library, functions[i]);
  }

  free(functions);

  return result;
}

GPU_HIDE
GPUResult
attachRenderIntersectionFunctions(GPUDevice                                *device,
                                  GPUShaderLibrary                         *library,
                                  const GPUIntersectionFunctionPipelineEXT *info,
                                  GPURenderPipeline                        *pipeline) {
  GPUShaderFunction  **functions;
  GPUShaderStageFlags *stages;
  GPUApi              *api;
  GPUResult            result;
  uint32_t             created;
  uint32_t             i;

  if (!device || !library || !pipeline
      || !intersectionFunctionListValid(library,
                                        info,
                                        GPU_SHADER_STAGE_VERTEX_BIT | GPU_SHADER_STAGE_FRAGMENT_BIT)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!GPUIsFeatureEnabled(device,
                           GPU_FEATURE_INTERSECTION_FUNCTION_TABLE)
      || !(api = deviceApi(device))
      || !api->render.setIntersectionFunctions
      || intersectionFunctionsRefused(library, info)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  functions = calloc(info->functionCount, sizeof(*functions));
  stages    = malloc((size_t)info->functionCount * sizeof(*stages));

  if (!functions || !stages) {
    free(stages);
    free(functions);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  created = 0u;

  for (; created < info->functionCount; created++) {
    functions[created] = shaderFunction(library,
                                        info->pFunctions[created].entryPoint);
    stages[created]    = info->pFunctions[created].stage;

    if (!functions[created]) {
      result = GPU_ERROR_INVALID_ARGUMENT;
      goto cleanup;
    }
  }

  result = api->render.setIntersectionFunctions(pipeline,
                                                functions,
                                                stages,
                                                info->functionCount);

cleanup:
  for (i = 0u; i < created; i++) {
    destroyShaderFunction(library, functions[i]);
  }

  free(stages);
  free(functions);

  return result;
}

GPU_HIDE
void
retainRayTracingPipeline(GPURayTracingPipelineEXT *pipeline) {
  if (!pipeline) {
    return;
  }
#if defined(_WIN32) || defined(WIN32)
  InterlockedIncrement((volatile LONG *)&pipeline->refCount);
#else
  __atomic_add_fetch(&pipeline->refCount, 1u, __ATOMIC_RELAXED);
#endif
}

GPU_EXPORT
GPUResult
GPUGetAccelerationStructureSizesEXT(GPUDevice                                  *device,
                                    const GPUAccelerationStructureBuildInfoEXT *info,
                                    GPUAccelerationStructureSizesEXT           *outSizes) {
  GPUApi   *api;
  GPUResult result;

  if (!outSizes) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  memset(outSizes, 0, sizeof(*outSizes));

  result = validateRayBuildInfo(device, info);

  if (result != GPU_OK) {
    return result;
  }

  if (!GPUIsFeatureEnabled(device, GPU_FEATURE_RAY_QUERY)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(api = deviceApi(device)) || !api->rayQuery.getSizes) {
    return GPU_ERROR_UNSUPPORTED;
  }

  return api->rayQuery.getSizes(device, info, outSizes);
}

GPU_EXPORT
GPUResult
GPUCreateAccelerationStructureEXT(GPUDevice                                   *device,
                                  const GPUAccelerationStructureCreateInfoEXT *info,
                                  GPUAccelerationStructureEXT                **outStructure) {
  GPUAccelerationStructureEXT *structure;
  GPUApi                      *api;
  GPUResult                    result;

  if (!outStructure) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outStructure = NULL;

  if (!device || !info || info->sizeBytes == 0u
      || !rayTypeValid(info->type)
      || !rayChainValid(&info->chain,
                        GPU_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_EXT,
                        sizeof(*info))) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!GPUIsFeatureEnabled(device, GPU_FEATURE_RAY_QUERY)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(api = deviceApi(device)) || !api->rayQuery.create) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(structure = calloc(1, sizeof(*structure)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  structure->device    = device;
  structure->sizeBytes = info->sizeBytes;
  structure->type      = info->type;
  result               = api->rayQuery.create(device, info, structure);

  if (result != GPU_OK) {
    free(structure);
    return result;
  }

  *outStructure = structure;

  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroyAccelerationStructureEXT(GPUAccelerationStructureEXT *structure) {
  GPUApi *api;

  if (!structure) {
    return;
  }

  api = deviceApi(structure->device);

  if (api && api->rayQuery.destroy) {
    api->rayQuery.destroy(structure);
  }

  free(structure);
}

GPU_EXPORT
GPUAccelerationStructurePassEncoderEXT*
GPUBeginAccelerationStructurePassEXT(GPUCommandBuffer *cmdb,
                                     const char       *label) {
  GPUAccelerationStructurePassEncoderEXT *pass;
  GPUDevice                              *device;
  GPUApi                                 *api;

  if (!cmdb || cmdb->_submitted || cmdb->_activeEncoder) {
    return NULL;
  }

  device = commandBufferDevice(cmdb);

  if (!device || !GPUIsFeatureEnabled(device, GPU_FEATURE_RAY_QUERY)
      || !(api = deviceApi(device)) || !api->rayQuery.beginPass) {
    return NULL;
  }

  label = deviceDebugLabel(device, label);

  if (!(pass = api->rayQuery.beginPass(cmdb, label))) {
    return NULL;
  }

  pass->_api           = api;
  pass->device         = device;
  pass->cmdb           = cmdb;
  cmdb->_activeEncoder = true;

  return pass;
}

GPU_EXPORT
GPUResult
GPUBuildAccelerationStructureEXT(GPUAccelerationStructurePassEncoderEXT     *pass,
                                 GPUAccelerationStructureEXT                *dst,
                                 const GPUAccelerationStructureBuildInfoEXT *info,
                                 GPUBuffer                                  *scratchBuffer,
                                 uint64_t                                    scratchOffset) {
  GPUResult result;

  if (!pass || pass->ended || !dst || dst->device != pass->device
      || !scratchBuffer || scratchBuffer->device != pass->device
      || !bufferHasUsage(scratchBuffer,
                         GPU_BUFFER_USAGE_ACCELERATION_STRUCTURE_SCRATCH_EXT)
      || !bufferOffsetValid(scratchBuffer, scratchOffset)
      || scratchOffset == scratchBuffer->sizeBytes) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  result = validateRayBuildInfo(pass->device, info);

  if (result != GPU_OK) {
    return result;
  }

  if (dst->type != info->type) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!pass->_api || !pass->_api->rayQuery.build) {
    return GPU_ERROR_UNSUPPORTED;
  }

  return pass->_api->rayQuery.build(pass,
                                    dst,
                                    info,
                                    scratchBuffer,
                                    scratchOffset);
}

GPU_EXPORT
void
GPUEndAccelerationStructurePassEXT(GPUAccelerationStructurePassEncoderEXT *pass) {
  if (!pass || pass->ended) {
    return;
  }

  if (pass->_api && pass->_api->rayQuery.endPass) {
    pass->_api->rayQuery.endPass(pass);
  }

  pass->ended = true;

  if (pass->cmdb) {
    pass->cmdb->_activeEncoder = false;
  }
}

GPU_EXPORT
GPUResult
GPUCreateIntersectionFunctionTableEXT(GPUDevice                                       *device,
                                      const GPUIntersectionFunctionTableCreateInfoEXT *info,
                                      GPUIntersectionFunctionTableEXT                **outTable) {
  GPUIntersectionFunctionTableEXT *table;
  GPUDevice                       *pipelineDevice;
  GPUIntersectionFunctionTableCreateInfoEXT resolvedInfo;
  GPUApi                          *api;
  GPUResult                        result;
  bool                             compute;

  if (!outTable) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outTable = NULL;

  if (!device || !info
      || !rayChainValid(&info->chain,
                        GPU_STRUCTURE_TYPE_INTERSECTION_FUNCTION_TABLE_CREATE_INFO_EXT,
                        sizeof(*info))
      || (info->computePipeline == NULL) == (info->renderPipeline == NULL)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  /* the compiled pipeline behind one compiled in the background */
  if (info->computePipeline && info->computePipeline->_compile) {
    resolvedInfo                 = *info;
    resolvedInfo.computePipeline = computePipelineResolve(info->computePipeline);
    if (!resolvedInfo.computePipeline)
      return GPU_ERROR_INVALID_ARGUMENT;
    info = &resolvedInfo;
  }

  compute = info->computePipeline != NULL;

  if (compute) {
    pipelineDevice = info->computePipeline->_device;

    if (info->stage != GPU_SHADER_STAGE_COMPUTE_BIT) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }
  } else {
    pipelineDevice = info->renderPipeline->_layout ? info->renderPipeline->_layout->_device : NULL;

    if (!intersectionFunctionStageValid(info->stage,
                                        GPU_SHADER_STAGE_VERTEX_BIT | GPU_SHADER_STAGE_FRAGMENT_BIT)
        || (info->stage == GPU_SHADER_STAGE_VERTEX_BIT
            && info->renderPipeline->_mesh)) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }
  }

  if (pipelineDevice != device) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!GPUIsFeatureEnabled(device,
                           GPU_FEATURE_INTERSECTION_FUNCTION_TABLE)
      || !(api = deviceApi(device))
      || !api->rayQuery.createIntersectionFunctionTable) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(table = calloc(1, sizeof(*table)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  table->_api            = api;
  table->device          = device;
  table->computePipeline = info->computePipeline;
  table->renderPipeline  = info->renderPipeline;
  table->stage           = info->stage;
  result                 = api->rayQuery.createIntersectionFunctionTable(device, info, table);

  if (result != GPU_OK) {
    free(table);
    return result;
  }

  if (compute) {
    retainComputePipeline(info->computePipeline);
  } else {
    retainRenderPipeline(info->renderPipeline);
  }

  *outTable = table;

  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroyIntersectionFunctionTableEXT(GPUIntersectionFunctionTableEXT *table) {
  if (!table) {
    return;
  }

  if (table->_api && table->_api->rayQuery.destroyIntersectionFunctionTable) {
    table->_api->rayQuery.destroyIntersectionFunctionTable(table);
  }

  GPUDestroyComputePipeline(table->computePipeline);
  GPUDestroyRenderPipeline(table->renderPipeline);
  free(table);
}

GPU_EXPORT
GPUResult
GPUSetIntersectionFunctionTableBufferEXT(GPUIntersectionFunctionTableEXT *table,
                                         uint32_t                         index,
                                         GPUBuffer                       *buffer,
                                         uint64_t                         offset) {
  if (!table || (buffer && (buffer->device != table->device
                            || !bufferOffsetValid(buffer, offset)))
      || (!buffer && offset != 0u)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!table->_api
      || !table->_api->rayQuery.setIntersectionFunctionTableBuffer) {
    return GPU_ERROR_UNSUPPORTED;
  }

  return table->_api->rayQuery.setIntersectionFunctionTableBuffer(table,
                                                                  index,
                                                                  buffer,
                                                                  offset);
}

GPU_EXPORT
void
GPUBindComputeIntersectionFunctionTableEXT(GPUComputePassEncoder           *pass,
                                           uint32_t                         index,
                                           GPUIntersectionFunctionTableEXT *table) {
  if (!pass || pass->_ended || !table
      || pass->_device != table->device
      || pass->_pipeline != table->computePipeline
      || table->stage != GPU_SHADER_STAGE_COMPUTE_BIT
      || pass->_api != table->_api
      || !table->_api->rayQuery.bindComputeIntersectionFunctionTable) {
    return;
  }

  table->_api->rayQuery.bindComputeIntersectionFunctionTable(pass,
                                                             index,
                                                             table);
}

GPU_EXPORT
void
GPUBindRenderIntersectionFunctionTableEXT(GPURenderPassEncoder            *pass,
                                          uint32_t                         index,
                                          GPUIntersectionFunctionTableEXT *table) {
  if (!pass || pass->_ended || !table
      || pass->_device != table->device
      || pass->_pipeline != table->renderPipeline
      || (table->stage != GPU_SHADER_STAGE_VERTEX_BIT
          && table->stage != GPU_SHADER_STAGE_FRAGMENT_BIT)
      || pass->_api != table->_api
      || !table->_api->rayQuery.bindRenderIntersectionFunctionTable) {
    return;
  }

  if (!tilePassRender(pass))
    return;

  table->_api->rayQuery.bindRenderIntersectionFunctionTable(pass,
                                                            index,
                                                            table);
}

static GPUResult
createRayTracingPipelineOnce(GPUDevice                                *device,
                             const GPURayTracingPipelineCreateInfoEXT *info,
                             GPURayTracingPipelineEXT                **outPipeline);

/* a failure is reported once, naming it and its groups' entry points
 * (api/pipeline_report.c) */
GPU_EXPORT
GPUResult
GPUCreateRayTracingPipelineEXT(GPUDevice                                *device,
                               const GPURayTracingPipelineCreateInfoEXT *info,
                               GPURayTracingPipelineEXT                **outPipeline) {
  const char *stages[16];
  const char *entries[16];
  uint32_t    count, emulations, i;
  GPUResult   result;

  pipelineDriverMessage(NULL);
  emulations = 0u;

  if ((result = createRayTracingPipelineOnce(device, info, outPipeline)) == GPU_OK) {
    /* the pipeline's emulations: its groups' entries together */
    for (i = 0u; i < info->groupCount; i++) {
      const GPURayTracingShaderGroupEXT *group      = &info->pGroups[i];
      const char                        *inGroup[4] = {group->generalEntry, group->closestHitEntry,
                                                       group->anyHitEntry, group->intersectionEntry};

      emulations |= shaderEntriesEmulations(info->library, inGroup, 4u);
    }
    deviceCountEmulations(device, emulations);
    return result;
  }
  if (!device || !info)
    return result;

  count = 0u;
  for (i = 0u; info->pGroups && i < info->groupCount && count + 4u <= 16u; i++) {
    const GPURayTracingShaderGroupEXT *group = &info->pGroups[i];

    stages[count] = "general";      entries[count++] = group->generalEntry;
    stages[count] = "closest hit";  entries[count++] = group->closestHitEntry;
    stages[count] = "any hit";      entries[count++] = group->anyHitEntry;
    stages[count] = "intersection"; entries[count++] = group->intersectionEntry;
  }

  pipelineFailed(device, result, "ray tracing pipeline", info->label, info->library, stages, entries, count);
  return result;
}

static GPUResult
createRayTracingPipelineOnce(GPUDevice                                *device,
                             const GPURayTracingPipelineCreateInfoEXT *info,
                             GPURayTracingPipelineEXT                **outPipeline) {
  GPURayTracingPipelineEXT          *pipeline;
  GPURayTracingShaderGroupTypeEXT   *groupTypes;
  GPUShaderStageFlags               *generalStages;
  const char                       **entries;
  GPUApi                            *api;
  GPURayTracingPipelineCreateInfoEXT resolvedInfo;
  GPURayTracingPipelineCreateInfoEXT withCache;
  GPUPipelineCacheKey                cacheKey;
  uint32_t                           entryCount;
  uint32_t                           entryIndex;
  uint32_t                           requiredBindGroupMask;
  uint32_t                           maxPayloadSizeBytes;
  uint32_t                           maxHitAttributeSizeBytes;
  GPUResult                          result;
  uint32_t                           i;
  uint32_t                           j;
  bool                               hasRayGeneration;

  /* the device's default cache when the info names none */
  if (device && info && !info->cache && device->_defaultPipelineCache) {
    withCache       = *info;
    withCache.cache = device->_defaultPipelineCache;
    info            = &withCache;
  }

  if (!outPipeline) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outPipeline = NULL;
  memset(&cacheKey, 0, sizeof(cacheKey));

  if (!device || !info || !info->library || !info->layout
      || !info->pGroups || info->groupCount == 0u
      || info->maxRecursionDepth == 0u
      || !rayChainValid(&info->chain,
                        GPU_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_EXT,
                        sizeof(*info))
      || info->library->_device != device
      || info->layout->_device != device
      || (info->cache && info->cache->device != device)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!GPUIsFeatureEnabled(device, GPU_FEATURE_RAY_TRACING_PIPELINE)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!device->rayTracingLimits.maxRecursionDepth
      || info->maxRecursionDepth > device->rayTracingLimits.maxRecursionDepth) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(api = deviceApi(device)) || !api->rayTracing.createPipeline) {
    return GPU_ERROR_UNSUPPORTED;
  }

  entryCount       = 0u;
  hasRayGeneration = false;

  for (i = 0u; i < info->groupCount; i++) {
    const GPURayTracingShaderGroupEXT *group = &info->pGroups[i];
    uint32_t                           count;

    count = rayTracingGroupEntryCount(group);

    if (count == 0u || entryCount > UINT32_MAX - count) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    /* an entry the library's target can't run: the library's others still do */
    if (shaderEntryRefused(info->library, group->generalEntry)
        || shaderEntryRefused(info->library, group->closestHitEntry)
        || shaderEntryRefused(info->library, group->anyHitEntry)
        || shaderEntryRefused(info->library, group->intersectionEntry)) {
      return GPU_ERROR_UNSUPPORTED;
    }

    entryCount += count;
  }

  if ((size_t)entryCount > SIZE_MAX / sizeof(*entries)
      || (size_t)info->groupCount > SIZE_MAX / sizeof(*generalStages)
      || (size_t)info->groupCount > SIZE_MAX / sizeof(*groupTypes)) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  entries       = calloc(entryCount, sizeof(*entries));
  generalStages = calloc(info->groupCount, sizeof(*generalStages));
  groupTypes    = calloc(info->groupCount, sizeof(*groupTypes));

  if (!entries || !generalStages || !groupTypes) {
    free(groupTypes);
    free(generalStages);
    free(entries);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  entryIndex = 0u;

  for (j = 0u; j < info->groupCount; j++) {
    if (!rayTracingGroupValid(info->library,
                              &info->pGroups[j],
                              &generalStages[j])) {
      free(groupTypes);
      free(generalStages);
      free(entries);
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    groupTypes[j] = info->pGroups[j].type;
    hasRayGeneration |= generalStages[j] == GPU_SHADER_STAGE_RAY_GENERATION_BIT;
    rayTracingGroupEntries(&info->pGroups[j], entries, &entryIndex);
  }

  if (!hasRayGeneration
      || !pipelineLayoutMatchesShaderEntries(info->layout,
                                             info->library,
                                             entries,
                                             entryCount,
                                             GPU_RAY_TRACING_STAGE_FLAGS_EXT,
                                             &requiredBindGroupMask)) {
    free(groupTypes);
    free(generalStages);
    free(entries);
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!resolveRayInterfaceLimits(info->library,
                                 info->pGroups,
                                 generalStages,
                                 info->groupCount,
                                 info->maxPayloadSizeBytes,
                                 info->maxHitAttributeSizeBytes,
                                 &maxPayloadSizeBytes,
                                 &maxHitAttributeSizeBytes)) {
    free(groupTypes);
    free(generalStages);
    free(entries);
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (device->rayTracingLimits.maxHitAttributeSizeBytes
      && maxHitAttributeSizeBytes > device->rayTracingLimits.maxHitAttributeSizeBytes) {
    free(groupTypes);
    free(generalStages);
    free(entries);
    return GPU_ERROR_UNSUPPORTED;
  }

  if (info->cache && !info->chain.pNext) {
    result = pipelineCacheFindRay(info->cache,
                                  info,
                                  &cacheKey,
                                  &pipeline);

    if (result != GPU_OK) {
      free(groupTypes);
      free(generalStages);
      free(entries);
      return result;
    }

    if (pipeline) {
      pipelineCacheReleaseKey(&cacheKey);
      free(groupTypes);
      free(generalStages);
      free(entries);
      *outPipeline = pipeline;
      return GPU_OK;
    }
  }

  free(entries);

  if (!(pipeline = calloc(1, sizeof(*pipeline)))) {
    pipelineCacheReleaseKey(&cacheKey);
    free(groupTypes);
    free(generalStages);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  pipeline->_api                     = api;
  pipeline->device                   = device;
  pipeline->layout                   = info->layout;
  pipeline->groupTypes               = groupTypes;
  pipeline->generalStages            = generalStages;
  pipeline->requiredBindGroupMask    = requiredBindGroupMask;
  pipeline->groupCount               = info->groupCount;
  pipeline->maxPayloadSizeBytes      = maxPayloadSizeBytes;
  pipeline->maxHitAttributeSizeBytes = maxHitAttributeSizeBytes;
  pipeline->refCount                 = 1u;

  resolvedInfo                          = *info;
  resolvedInfo.maxPayloadSizeBytes      = maxPayloadSizeBytes;
  resolvedInfo.maxHitAttributeSizeBytes = maxHitAttributeSizeBytes;

  result = api->rayTracing.createPipeline(device, &resolvedInfo, pipeline);

  if (result != GPU_OK) {
    pipelineCacheReleaseKey(&cacheKey);
    releaseRayTracingPipeline(pipeline);
    return result;
  }

  if (info->cache && !info->chain.pNext) {
    pipeline = pipelineCacheStoreRay(info->cache, &cacheKey, pipeline);
  } else {
    recordPipelineCompile(device, info->cache);
  }

  *outPipeline = pipeline;

  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroyRayTracingPipelineEXT(GPURayTracingPipelineEXT *pipeline) {
  releaseRayTracingPipeline(pipeline);
}

GPU_EXPORT
GPUResult
GPUCreateShaderTableEXT(GPUDevice                         *device,
                        const GPUShaderTableCreateInfoEXT *info,
                        GPUShaderTableEXT                **outTable) {
  GPUShaderTableEXT             *table;
  GPUApi                        *api;
  const GPUShaderTableRecordEXT *record;
  GPUResult                      result;
  uint32_t                       i;
  uint32_t                       j;
  uint32_t                       k;

  if (!outTable) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outTable = NULL;

  if (!device || !info || !info->pipeline
      || info->pipeline->device != device
      || !rayChainValid(&info->chain,
                        GPU_STRUCTURE_TYPE_SHADER_TABLE_CREATE_INFO_EXT,
                        sizeof(*info))
      || !shaderTableRecordValid(info->pipeline,
                                 info->pRayGenerationRecord,
                                 GPU_RAY_TRACING_SHADER_GROUP_GENERAL_EXT,
                                 GPU_SHADER_STAGE_RAY_GENERATION_BIT)
      || (info->missRecordCount > 0u && !info->pMissRecords)
      || (info->hitGroupRecordCount > 0u && !info->pHitGroupRecords)
      || (info->callableRecordCount > 0u && !info->pCallableRecords)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  for (i = 0u; i < info->missRecordCount; i++) {
    if (!shaderTableRecordValid(info->pipeline,
                                &info->pMissRecords[i],
                                GPU_RAY_TRACING_SHADER_GROUP_GENERAL_EXT,
                                GPU_SHADER_STAGE_MISS_BIT)) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }
  }

  for (j = 0u; j < info->hitGroupRecordCount; j++) {
    record = &info->pHitGroupRecords[j];

    if (record->groupIndex >= info->pipeline->groupCount
        || info->pipeline->groupTypes[record->groupIndex] == GPU_RAY_TRACING_SHADER_GROUP_GENERAL_EXT) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }
  }

  for (k = 0u; k < info->callableRecordCount; k++) {
    if (!shaderTableRecordValid(info->pipeline,
                                &info->pCallableRecords[k],
                                GPU_RAY_TRACING_SHADER_GROUP_GENERAL_EXT,
                                GPU_SHADER_STAGE_CALLABLE_BIT)) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }
  }

  api = info->pipeline->_api;

  if (!api || !api->rayTracing.createShaderTable) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(table = calloc(1, sizeof(*table)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  table->_api     = api;
  table->device   = device;
  table->pipeline = info->pipeline;
  result          = api->rayTracing.createShaderTable(device, info, table);

  if (result != GPU_OK) {
    free(table);
    return result;
  }

  retainRayTracingPipeline(info->pipeline);

  *outTable = table;

  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroyShaderTableEXT(GPUShaderTableEXT *table) {
  GPURayTracingPipelineEXT *pipeline;
  GPUApi                   *api;

  if (!table) {
    return;
  }

  pipeline = table->pipeline;
  api      = table->_api;

  if (api && api->rayTracing.destroyShaderTable) {
    api->rayTracing.destroyShaderTable(table);
  }

  free(table);
  releaseRayTracingPipeline(pipeline);
}

GPU_EXPORT
GPURayTracingPassEncoderEXT*
GPUBeginRayTracingPassEXT(GPUCommandBuffer *cmdb, const char *label) {
  GPURayTracingPassEncoderEXT *pass;
  GPUDevice                   *device;
  GPUApi                      *api;

  if (!cmdb || cmdb->_submitted || cmdb->_activeEncoder) {
    return NULL;
  }

  device = commandBufferDevice(cmdb);

  if (!device
      || !GPUIsFeatureEnabled(device, GPU_FEATURE_RAY_TRACING_PIPELINE)
      || !(api = deviceApi(device)) || !api->rayTracing.beginPass) {
    return NULL;
  }

  label = deviceDebugLabel(device, label);

  if (!(pass = api->rayTracing.beginPass(cmdb, label))) {
    return NULL;
  }

  pass->_api           = api;
  pass->device         = device;
  pass->cmdb           = cmdb;
  pass->stats          = device->runtimeConfig.enableStats ? &device->currentFrameStats : NULL;
  cmdb->_activeEncoder = true;

  return pass;
}

GPU_EXPORT
void
GPUBindRayTracingPipelineEXT(GPURayTracingPassEncoderEXT *pass,
                             GPURayTracingPipelineEXT    *pipeline) {
  GPUApi *api;

  if (!pass || pass->ended || !pipeline
      || pipeline->device != pass->device || pipeline->_api != pass->_api
      || !(api = pass->_api) || !api->rayTracing.bindPipeline) {
    return;
  }

  frameStatsRecordBindRequest(pass->stats);

  if (pass->_pipeline == pipeline) {
    return;
  }

  if (pass->pipelineLayout != pipeline->layout) {
    memset(pass->boundGroups, 0, sizeof(pass->boundGroups));
    memset(pass->boundGroupLayouts, 0, sizeof(pass->boundGroupLayouts));
    memset(pass->boundDynamicOffsetCounts,
           0,
           sizeof(pass->boundDynamicOffsetCounts));
  }

  pass->pipelineLayout = pipeline->layout;

  api->rayTracing.bindPipeline(pass, pipeline);
  frameStatsRecordBindEmission(pass->stats);
  pass->_pipeline             = pipeline;
  pass->requiredBindGroupMask = pipeline->requiredBindGroupMask;
  pass->hasPipeline           = true;
}

GPU_EXPORT
void
GPUBindRayTracingGroupEXT(GPURayTracingPassEncoderEXT *pass,
                          uint32_t                     groupIndex,
                          GPUBindGroup                *group,
                          uint32_t                     dynamicOffsetCount,
                          const uint32_t              *pDynamicOffsets) {
  GPUApi *api;

  if (!pass || pass->ended || !pass->hasPipeline || !group
      || groupIndex >= GPU_ENCODER_MAX_BIND_GROUPS
      || bindGroupGetDevice(group) != pass->device
      || !pipelineLayoutAcceptsBindGroup(pass->pipelineLayout,
                                         groupIndex,
                                         group)
      || bindGroupShadowMatches(pass->boundGroups[groupIndex],
                                pass->boundDynamicOffsetCounts[groupIndex],
                                pass->boundDynamicOffsets[groupIndex],
                                group,
                                dynamicOffsetCount,
                                pDynamicOffsets)) {
    if (pass && !pass->ended) {
      frameStatsRecordBindRequest(pass->stats);
    }
    return;
  }

  api = pass->_api;

  if (!api || !api->rayTracing.bindGroup
      || !validateBindGroupDynamicOffsets(pass->pipelineLayout,
                                          groupIndex,
                                          group,
                                          dynamicOffsetCount,
                                          pDynamicOffsets)) {
    return;
  }

  frameStatsRecordBindRequest(pass->stats);

  if (api->rayTracing.bindGroup(pass,
                                pass->pipelineLayout,
                                groupIndex,
                                group,
                                dynamicOffsetCount,
                                pDynamicOffsets)) {
    if (pass->boundGroups[groupIndex] != group) {
      pass->boundGroupLayouts[groupIndex] = bindGroupGetLayout(group);
    }

    pass->boundGroups[groupIndex] = group;
    storeBindGroupShadow(&pass->boundDynamicOffsetCounts[groupIndex],
                         pass->boundDynamicOffsets[groupIndex],
                         dynamicOffsetCount,
                         pDynamicOffsets);
    frameStatsRecordBindEmission(pass->stats);
  }
}

GPU_EXPORT
void
GPUDispatchRaysEXT(GPURayTracingPassEncoderEXT *pass,
                   GPUShaderTableEXT           *table,
                   uint32_t                     width,
                   uint32_t                     height,
                   uint32_t                     depth) {
  GPUApi *api;

  if (!pass || pass->ended || !pass->hasPipeline || !table
      || table->device != pass->device || table->pipeline != pass->_pipeline
      || width == 0u || height == 0u || depth == 0u
      || !(api = pass->_api) || !api->rayTracing.dispatch) {
    return;
  }

  if (!rayDispatchFits(width,
                       height,
                       depth,
                       pass->device->rayTracingLimits.maxDispatchSize,
                       pass->device->rayTracingLimits.maxDispatchCount)) {
    deviceRecordValidationError(pass->device,
                                "GPUDispatchRaysEXT skipped: dispatch exceeds device limits");
    return;
  }
#if GPU_BUILD_WITH_VALIDATION
  if (!pipelineLayoutMaskIsBound(pass->pipelineLayout,
                                 pass->boundGroupLayouts,
                                 GPU_ENCODER_MAX_BIND_GROUPS,
                                 pass->requiredBindGroupMask)) {
    deviceRecordValidationError(pass->device,
                                "GPUDispatchRaysEXT skipped: required bind group is missing");
    return;
  }
#endif
  api->rayTracing.dispatch(pass, table, width, height, depth);
}

GPU_EXPORT
void
GPUEndRayTracingPassEXT(GPURayTracingPassEncoderEXT *pass) {
  if (!pass || pass->ended) {
    return;
  }

  if (pass->_api && pass->_api->rayTracing.endPass) {
    pass->_api->rayTracing.endPass(pass);
  }

  pass->ended = true;

  if (pass->cmdb) {
    pass->cmdb->_activeEncoder = false;
  }
}
