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
#include "../impl.h"

#include "../../../api/usl_target.h"

#define VK__ADD_EXT_IF(X, R)                                                \
  if (!strcmp(X, extensions[i].extensionName)) {                            \
    adapterVk->extensionNames[adapterVk->nEnabledExtensions++] = X;         \
    R;                                                                      \
  }                                                                         \
  assert(adapterVk->nEnabledExtensions < 64);

typedef struct QueuePlanVk {
  GPUQueueFlagBits bits;
  uint32_t         familyIndex;
  uint32_t         count;
} QueuePlanVk;

#ifdef DEBUG
GPU_HIDE
static char const*
vk__devicetype_string(const VkPhysicalDeviceType type) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_OTHER:
      return "Other";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
      return "IntegratedGpu";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
      return "DiscreteGpu";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
      return "VirtualGpu";
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
      return "Cpu";
    default:
      return "Unknown";
  }
}
#endif

static GPUAdapterType
vk_adapterType(VkPhysicalDeviceType type) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
      return GPU_ADAPTER_TYPE_INTEGRATED;
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
      return GPU_ADAPTER_TYPE_DISCRETE;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
      return GPU_ADAPTER_TYPE_SOFTWARE;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
    case VK_PHYSICAL_DEVICE_TYPE_OTHER:
    default:
      return GPU_ADAPTER_TYPE_UNKNOWN;
  }
}

static bool
vk_hasQueueCapability(const GPUAdapterVk *adapter,
                      VkQueueFlags        capability) {
  uint32_t i;

  if (!adapter) {
    return false;
  }

  for (i = 0; i < adapter->nQueFamilies; i++) {
    if (adapter->queueFamilyProps[i].queueFlags & capability) {
      return true;
    }
  }

  return false;
}

static bool
vk_hasTimestampCapability(const GPUAdapterVk *adapter) {
  return adapter && adapter->props.limits.timestampComputeAndGraphics;
}

/* the widths (f16 1, f32 2, f64 4) a float mode is asked for: all it's
 * offered for where each width is set on its own; where widths can't be set
 * apart, those set together only if it's offered for every one of them a
 * shader can use (all of them, or f16 with f64 under 32_BIT_ONLY) */

static uint8_t
vk_floatModeWidths(uint8_t offered, uint8_t independence, uint8_t usable) {
  uint8_t tied;

  if (independence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL)
    return offered;

  tied = independence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY ? (uint8_t)(usable & 5u) : usable;

  return (offered & tied) == tied ? offered : (uint8_t)(offered & ~tied);
}

static uint32_t
vk_uslTargetProfile(const GPUAdapter *adapter) {
  const GPUInstanceVk *instanceVk;
  const GPUAdapterVk  *adapterVk;
  uint32_t version;

  if (!adapter || !adapter->inst || !adapter->inst->_priv || !adapter->_priv) {
    return 0u;
  }

  instanceVk = adapter->inst->_priv;
  adapterVk  = adapter->_priv;
  version    = instanceVk->apiVersion < adapterVk->props.apiVersion
                 ? instanceVk->apiVersion
                 : adapterVk->props.apiVersion;

  return uslVulkanProfile(VK_API_VERSION_MAJOR(version),
                          VK_API_VERSION_MINOR(version));
}

static bool
vk_subgroupStageFromGPU(GPUShaderStageFlags stage,
                        VkShaderStageFlags *outStage) {
  if (!outStage) {
    return false;
  }

  switch (stage) {
    case GPU_SHADER_STAGE_VERTEX_BIT:
      *outStage = VK_SHADER_STAGE_VERTEX_BIT;
      return true;
    case GPU_SHADER_STAGE_FRAGMENT_BIT:
      *outStage = VK_SHADER_STAGE_FRAGMENT_BIT;
      return true;
    case GPU_SHADER_STAGE_COMPUTE_BIT:
      *outStage = VK_SHADER_STAGE_COMPUTE_BIT;
      return true;
#ifdef VK_EXT_mesh_shader
    case GPU_SHADER_STAGE_TASK_BIT:
      *outStage = VK_SHADER_STAGE_TASK_BIT_EXT;
      return true;
    case GPU_SHADER_STAGE_MESH_BIT:
      *outStage = VK_SHADER_STAGE_MESH_BIT_EXT;
      return true;
#endif
    default:
      return false;
  }
}

static bool
vk_subgroupOperationsFromGPU(GPUBackendSubgroupOperationFlags operations,
                             VkSubgroupFeatureFlags          *outOperations) {
  const GPUBackendSubgroupOperationFlags knownOperations = GPU_BACKEND_SUBGROUP_OPERATION_BASIC_BIT |
                                                           GPU_BACKEND_SUBGROUP_OPERATION_SHUFFLE_BIT |
                                                           GPU_BACKEND_SUBGROUP_OPERATION_SHUFFLE_RELATIVE_BIT |
                                                           GPU_BACKEND_SUBGROUP_OPERATION_ARITHMETIC_BIT |
                                                           GPU_BACKEND_SUBGROUP_OPERATION_BALLOT_BIT |
                                                           GPU_BACKEND_SUBGROUP_OPERATION_VOTE_BIT;
  VkSubgroupFeatureFlags native;

  if (!outOperations || (operations & ~knownOperations) != 0u) {
    return false;
  }

  native = 0u;

  if ((operations & GPU_BACKEND_SUBGROUP_OPERATION_BASIC_BIT) != 0u) {
    native |= VK_SUBGROUP_FEATURE_BASIC_BIT;
  }

  if ((operations & GPU_BACKEND_SUBGROUP_OPERATION_SHUFFLE_BIT) != 0u) {
    native |= VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  }

  if ((operations &
       GPU_BACKEND_SUBGROUP_OPERATION_SHUFFLE_RELATIVE_BIT) != 0u) {
    native |= VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  }

  if ((operations & GPU_BACKEND_SUBGROUP_OPERATION_ARITHMETIC_BIT) != 0u) {
    native |= VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
  }

  if ((operations & GPU_BACKEND_SUBGROUP_OPERATION_BALLOT_BIT) != 0u) {
    native |= VK_SUBGROUP_FEATURE_BALLOT_BIT;
  }

  if ((operations & GPU_BACKEND_SUBGROUP_OPERATION_VOTE_BIT) != 0u) {
    native |= VK_SUBGROUP_FEATURE_VOTE_BIT;
  }

  *outOperations = native;

  return true;
}

static bool
vk_supportsSubgroupOperations(const GPUAdapter     *__restrict adapter,
                              GPUShaderStageFlags              stage,
                              GPUBackendSubgroupOperationFlags operations) {
  GPUAdapterVk *adapterVk;
  VkShaderStageFlags     nativeStage;
  VkSubgroupFeatureFlags nativeOperations;

  adapterVk = adapter ? adapter->_priv : NULL;

  return adapterVk && adapterVk->subgroupSize > 0u
         && vk_subgroupStageFromGPU(stage, &nativeStage)
         && vk_subgroupOperationsFromGPU(operations, &nativeOperations)
         && (adapterVk->subgroupStages & nativeStage) == nativeStage
         && (adapterVk->subgroupOperations & nativeOperations) ==
           nativeOperations;
}

static bool
vk_hasSubgroupCapability(const GPUAdapterVk *adapter) {
  return adapter && adapter->subgroupSize > 0u
         && (adapter->subgroupStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u
         && (adapter->subgroupOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) != 0u;
}

#ifdef VK_KHR_cooperative_matrix
static bool
vk_subgroupMatrixComponent(VkComponentTypeKHR                 native,
                           GPUSubgroupMatrixComponentTypeEXT *outType) {
  if (!outType) {
    return false;
  }

  switch (native) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_F16_EXT;
      return true;
    case VK_COMPONENT_TYPE_FLOAT32_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT;
      return true;
    case VK_COMPONENT_TYPE_FLOAT64_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_F64_EXT;
      return true;
    case VK_COMPONENT_TYPE_SINT8_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_I8_EXT;
      return true;
    case VK_COMPONENT_TYPE_SINT16_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_I16_EXT;
      return true;
    case VK_COMPONENT_TYPE_SINT32_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_I32_EXT;
      return true;
    case VK_COMPONENT_TYPE_SINT64_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_I64_EXT;
      return true;
    case VK_COMPONENT_TYPE_UINT8_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_U8_EXT;
      return true;
    case VK_COMPONENT_TYPE_UINT16_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_U16_EXT;
      return true;
    case VK_COMPONENT_TYPE_UINT32_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_U32_EXT;
      return true;
    case VK_COMPONENT_TYPE_UINT64_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_U64_EXT;
      return true;
    case VK_COMPONENT_TYPE_BFLOAT16_KHR:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_BF16_EXT;
      return true;
    default:
      return false;
  }
}

static GPUShaderStageFlags
vk_subgroupMatrixStages(VkShaderStageFlags native) {
  GPUShaderStageFlags stages;

  stages = 0u;

  if (native & VK_SHADER_STAGE_VERTEX_BIT) {
    stages |= GPU_SHADER_STAGE_VERTEX_BIT;
  }

  if (native & VK_SHADER_STAGE_FRAGMENT_BIT) {
    stages |= GPU_SHADER_STAGE_FRAGMENT_BIT;
  }

  if (native & VK_SHADER_STAGE_COMPUTE_BIT) {
    stages |= GPU_SHADER_STAGE_COMPUTE_BIT;
  }
#ifdef VK_EXT_mesh_shader
  if (native & VK_SHADER_STAGE_TASK_BIT_EXT) {
    stages |= GPU_SHADER_STAGE_TASK_BIT;
  }

  if (native & VK_SHADER_STAGE_MESH_BIT_EXT) {
    stages |= GPU_SHADER_STAGE_MESH_BIT;
  }
#endif

  return stages;
}

static GPUResult
vk_getSubgroupMatrixProperties(const GPUAdapter               *__restrict adapter,
                               uint32_t                       *__restrict inoutPropertyCount,
                               GPUSubgroupMatrixPropertiesEXT *__restrict outProperties) {
  GPUSubgroupMatrixPropertiesEXT property;
  GPUAdapterVk                     *adapterVk;
  VkCooperativeMatrixPropertiesKHR *native;
  VkResult            result;
  GPUShaderStageFlags stages;
  uint32_t            capacity;
  uint32_t            nativeCount;
  uint32_t            count;
  uint32_t            written;
  uint32_t            i;
  uint32_t            propertyIndex;

  adapterVk = adapter ? adapter->_priv : NULL;

  if (!adapterVk || !inoutPropertyCount) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!adapterVk->subgroupMatrix
      || !adapterVk->getCooperativeMatrixProperties) {
    *inoutPropertyCount = 0u;
    return GPU_ERROR_UNSUPPORTED;
  }

  nativeCount = 0u;
  result      = adapterVk->getCooperativeMatrixProperties(adapterVk->physicalDevice,
                                                          &nativeCount,
                                                          NULL);

  if (result != VK_SUCCESS || nativeCount == 0u) {
    *inoutPropertyCount = 0u;
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (!(native = calloc(nativeCount, sizeof(*native)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  for (i = 0u; i < nativeCount; i++) {
    native[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
  }

  result = adapterVk->getCooperativeMatrixProperties(adapterVk->physicalDevice,
                                                     &nativeCount,
                                                     native);

  if (result != VK_SUCCESS) {
    free(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  capacity = *inoutPropertyCount;
  stages   = vk_subgroupMatrixStages(adapterVk->subgroupMatrixStages);
  count    = 0u;
  written  = 0u;

  for (propertyIndex = 0u; propertyIndex < nativeCount; propertyIndex++) {
    memset(&property, 0, sizeof(property));

    if (native[propertyIndex].scope != VK_SCOPE_SUBGROUP_KHR || stages == 0u
        || !vk_subgroupMatrixComponent(native[propertyIndex].AType, &property.aType)
        || !vk_subgroupMatrixComponent(native[propertyIndex].BType, &property.bType)
        || !vk_subgroupMatrixComponent(native[propertyIndex].CType, &property.cType)
        || !vk_subgroupMatrixComponent(native[propertyIndex].ResultType,
                                       &property.resultType)) {
      continue;
    }

    property.m                      = native[propertyIndex].MSize;
    property.n                      = native[propertyIndex].NSize;
    property.k                      = native[propertyIndex].KSize;
    property.stages                 = stages;
    property.scope                  = GPU_SUBGROUP_MATRIX_SCOPE_SUBGROUP_EXT;
    property.saturatingAccumulation = native[propertyIndex].saturatingAccumulation != 0u;

    if (outProperties && written < capacity) {
      outProperties[written++] = property;
    }

    count++;
  }

  free(native);

  *inoutPropertyCount = count;
  if (count == 0u) {
    return GPU_ERROR_UNSUPPORTED;
  }

  return outProperties && capacity < count ? GPU_ERROR_INSUFFICIENT_CAPACITY : GPU_OK;
}

static bool
vk_hasSubgroupMatrixProperty(GPUAdapter *adapter) {
  GPUAdapterVk *adapterVk;
  GPUResult result;
  uint32_t  count;

  adapterVk = adapter ? adapter->_priv : NULL;

  if (!adapterVk || !vk_hasSubgroupCapability(adapterVk)) {
    return false;
  }

  adapterVk->subgroupMatrix = true;
  count                     = 0u;
  result                    = vk_getSubgroupMatrixProperties(adapter, &count, NULL);
  adapterVk->subgroupMatrix = result == GPU_OK && count > 0u;

  return adapterVk->subgroupMatrix;
}
#endif

static bool
vk_addDeviceExtension(GPUAdapterVk *adapter, const char *name) {
  uint32_t i;

  if (!adapter || !name) {
    return false;
  }

  for (i = 0u; i < adapter->nEnabledExtensions; i++) {
    if (strcmp(adapter->extensionNames[i], name) == 0) {
      return true;
    }
  }

  if (adapter->nEnabledExtensions >= GPU_ARRAY_LEN(adapter->extensionNames)) {
    return false;
  }

  adapter->extensionNames[adapter->nEnabledExtensions++] = (char *)name;

  return true;
}

#ifdef VK_NV_cooperative_vector
/* cooperative vectors as USL uses them (USL_SPV_VECTOR_ATOM): weights of halves and of chars, 128 rows and columns, in
 * every stage of the device's */
static bool
vk_hasMatrixVector(const GPUInstanceVk *instance, const GPUAdapterVk *adapter) {
  static const VkComponentTypeKHR forms[][5] = {
    {
      VK_COMPONENT_TYPE_FLOAT16_KHR,
      VK_COMPONENT_TYPE_FLOAT16_KHR,
      VK_COMPONENT_TYPE_FLOAT16_KHR,
      VK_COMPONENT_TYPE_FLOAT16_KHR,
      VK_COMPONENT_TYPE_FLOAT16_KHR
    },
    {
      VK_COMPONENT_TYPE_SINT8_KHR,
      VK_COMPONENT_TYPE_SINT8_KHR,
      VK_COMPONENT_TYPE_SINT8_KHR,
      VK_COMPONENT_TYPE_SINT32_KHR,
      VK_COMPONENT_TYPE_SINT32_KHR
    }
  };

  VkPhysicalDeviceCooperativeVectorFeaturesNV   features    = {0};
  VkPhysicalDeviceCooperativeVectorPropertiesNV limits      = {0};
  VkPhysicalDeviceFeatures2                     features2   = {0};
  VkPhysicalDeviceProperties2                   properties2 = {0};
  VkCooperativeVectorPropertiesNV              *properties;
  VkShaderStageFlags                            stages;
  uint32_t                                      count;
  uint32_t                                      found;
  uint32_t                                      i;
  uint32_t                                      j;

  PFN_vkGetPhysicalDeviceFeatures2                     getFeatures;
  PFN_vkGetPhysicalDeviceProperties2                   getLimits;
  PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV getProperties;

  /* its modules are SPIR-V 1.6 under the Vulkan memory model, the numbers in buffers of their own types */
  if (!instance || !adapter
      || instance->apiVersion < VK_API_VERSION_1_3
      || adapter->props.apiVersion < VK_API_VERSION_1_3
      || !adapter->vulkanMemoryModel || !adapter->shaderInt8
      || !adapter->storageBuffer16BitAccess || !adapter->storageBuffer8BitAccess) {
    return false;
  }

  getFeatures   = (PFN_vkGetPhysicalDeviceFeatures2)
    vkGetInstanceProcAddr(instance->inst, "vkGetPhysicalDeviceFeatures2");
  getLimits     = (PFN_vkGetPhysicalDeviceProperties2)
    vkGetInstanceProcAddr(instance->inst, "vkGetPhysicalDeviceProperties2");
  getProperties = (PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV)
    vkGetInstanceProcAddr(instance->inst, "vkGetPhysicalDeviceCooperativeVectorPropertiesNV");

  if (!getFeatures || !getLimits || !getProperties) {
    return false;
  }

  features.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV;
  features2.sType   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features2.pNext   = &features;
  limits.sType      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_PROPERTIES_NV;
  properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  properties2.pNext = &limits;
  getFeatures(adapter->physicalDevice, &features2);
  getLimits(adapter->physicalDevice, &properties2);

  stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
#ifdef VK_EXT_mesh_shader
  if (adapter->meshShader) {
    stages |= VK_SHADER_STAGE_MESH_BIT_EXT | (adapter->taskShader ? VK_SHADER_STAGE_TASK_BIT_EXT : 0u);
  }
#endif
#ifdef VK_KHR_ray_tracing_pipeline
  if (adapter->rayTracingPipeline) {
    stages |= VK_SHADER_STAGE_RAYGEN_BIT_KHR
              | VK_SHADER_STAGE_ANY_HIT_BIT_KHR
              | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR
              | VK_SHADER_STAGE_MISS_BIT_KHR
              | VK_SHADER_STAGE_INTERSECTION_BIT_KHR
              | VK_SHADER_STAGE_CALLABLE_BIT_KHR;
  }
#endif

  if (!features.cooperativeVector
      || (limits.cooperativeVectorSupportedStages & stages) != stages
      || limits.maxCooperativeVectorComponents < 128u) {
    return false;
  }

  count = 0u;

  if (getProperties(adapter->physicalDevice, &count, NULL) != VK_SUCCESS || count == 0u
      || !(properties = calloc(count, sizeof(*properties)))) {
    return false;
  }

  for (i = 0u; i < count; i++) {
    properties[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_VECTOR_PROPERTIES_NV;
  }

  found = 0u;

  if (getProperties(adapter->physicalDevice, &count, properties) == VK_SUCCESS) {
    for (i = 0u; i < count; i++) {
      for (j = 0u; j < GPU_ARRAY_LEN(forms); j++) {
        if (properties[i].inputType == forms[j][0]
            && properties[i].inputInterpretation == forms[j][1]
            && properties[i].matrixInterpretation == forms[j][2]
            && properties[i].biasInterpretation == forms[j][3]
            && properties[i].resultType == forms[j][4]) {
          found |= 1u << j;
        }
      }
    }
  }

  free(properties);

  return found == (1u << GPU_ARRAY_LEN(forms)) - 1u;
}
#endif

static bool
vk_featureEnabled(uint64_t enabledFeatureMask, GPUFeature feature) {
  return (enabledFeatureMask & (1ull << feature)) != 0u;
}

static bool
vk_extensionEnabled(const GPUAdapterVk *adapter,
                    const char         *name,
                    uint64_t            enabledFeatureMask) {
  bool descriptorIndexing;
  bool meshShader;
  bool rayQuery;
  bool rayTracingPipeline;
  bool executionGraph;

  descriptorIndexing = adapter && adapter->descriptorIndexing
                       && (vk_featureEnabled(enabledFeatureMask,
                                             GPU_FEATURE_DESCRIPTOR_INDEXING)
        || vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_BINDLESS));
  meshShader         = vk_featureEnabled(enabledFeatureMask,
                                         GPU_FEATURE_MESH_SHADER);
  rayQuery           = vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_RAY_QUERY);
  rayTracingPipeline = vk_featureEnabled(enabledFeatureMask,
                                         GPU_FEATURE_RAY_TRACING_PIPELINE);
  executionGraph     = vk_featureEnabled(enabledFeatureMask,
                                         GPU_FEATURE_EXECUTION_GRAPH);

  /* also for 8-bit integers, which USL otherwise keeps in 32-bit values */
  if (strcmp(name, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_SHADER_F16) || (adapter && adapter->shaderInt8);
  }

#ifdef VK_EXT_external_memory_host
  if (strcmp(name, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_BUFFER_HOST_MEMORY_EXT);
  }
#endif

#ifdef VK_EXT_image_view_min_lod
  if (strcmp(name, VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_TEXTURE_VIEW_MIN_LOD);
  }
#endif

  /* wherever offered: without 16-bit arithmetic USL keeps buffers of
   * 16-bit lanes native through it */
  if (strcmp(name, VK_KHR_16BIT_STORAGE_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_SHADER_F16)
           || (adapter && (adapter->storageBuffer16BitAccess || adapter->uniformAndStorageBuffer16BitAccess
                           || adapter->storagePushConstant16));
  }

  if (strcmp(name, VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask,
                             GPU_FEATURE_SUBGROUP_MATRIX);
  }

  if (strcmp(name, VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_ATOMIC64);
  }

  if (strcmp(name, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME) == 0) {
    return descriptorIndexing || rayQuery;
  }
#ifdef VK_EXT_descriptor_buffer
  if (strcmp(name, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME) == 0) {
    return adapter && adapter->descriptorBuffer;
  }
#endif
#ifdef VK_KHR_buffer_device_address
  if (strcmp(name, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME) == 0) {
    return (adapter && adapter->descriptorBuffer) || rayQuery
           || rayTracingPipeline || executionGraph
           || vk_featureEnabled(enabledFeatureMask,
                                GPU_FEATURE_BUFFER_DEVICE_ADDRESS);
  }
#endif
#ifdef VK_AMDX_shader_enqueue
  if (strcmp(name, VK_AMDX_SHADER_ENQUEUE_EXTENSION_NAME) == 0
      || strcmp(name, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME) == 0) {
    return executionGraph;
  }

  if (strcmp(name, VK_KHR_MAINTENANCE_5_EXTENSION_NAME) == 0) {
    return executionGraph
#ifdef VK_KHR_pipeline_binary
           || (adapter && adapter->pipelineBinary)
#endif
           ;
  }
#endif
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
  if (strcmp(name, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) == 0
      || strcmp(name, VK_KHR_RAY_QUERY_EXTENSION_NAME) == 0
      || strcmp(name, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) == 0) {
    return rayQuery || rayTracingPipeline;
  }
#endif
#ifdef VK_KHR_ray_tracing_pipeline
  if (strcmp(name, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) == 0) {
    return rayTracingPipeline;
  }
#endif
#ifdef VK_EXT_ray_tracing_invocation_reorder
  if (strcmp(name, VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME) == 0) {
    return rayTracingPipeline;
  }
#endif
#ifdef VK_EXT_mesh_shader
  if (strcmp(name, VK_EXT_MESH_SHADER_EXTENSION_NAME) == 0) {
    return meshShader;
  }
#endif
#ifdef VK_KHR_fragment_shading_rate
  if (strcmp(name, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask,
                             GPU_FEATURE_VARIABLE_RATE_SHADING);
  }
#endif
#ifdef VK_KHR_cooperative_matrix
  if (strcmp(name, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask,
                             GPU_FEATURE_SUBGROUP_MATRIX);
  }
#endif
#ifdef VK_KHR_shader_clock
  if (strcmp(name, VK_KHR_SHADER_CLOCK_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask,
                             GPU_FEATURE_SHADER_SUBGROUP_CLOCK)
           || vk_featureEnabled(enabledFeatureMask,
                                GPU_FEATURE_SHADER_DEVICE_CLOCK);
  }
#endif
#ifdef VK_KHR_compute_shader_derivatives
  if (strcmp(name,
             VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask,
                             GPU_FEATURE_COMPUTE_DERIVATIVES_QUADS)
           || vk_featureEnabled(enabledFeatureMask,
                                GPU_FEATURE_COMPUTE_DERIVATIVES_LINEAR);
  }
#endif
#ifdef VK_KHR_shader_untyped_pointers
  if (strcmp(name, VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME) == 0) {
    return adapter && adapter->shaderUntypedPointers;
  }
#endif
#ifdef VK_KHR_copy_memory_indirect
  if (strcmp(name, VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask,
                             GPU_FEATURE_INDIRECT_MEMORY_COPY)
           || vk_featureEnabled(enabledFeatureMask,
                                GPU_FEATURE_INDIRECT_MEMORY_TO_TEXTURE_COPY);
  }
#ifdef VK_KHR_format_feature_flags2
  if (strcmp(name, VK_KHR_FORMAT_FEATURE_FLAGS_2_EXTENSION_NAME) == 0) {
    return vk_featureEnabled(enabledFeatureMask,
                             GPU_FEATURE_INDIRECT_MEMORY_TO_TEXTURE_COPY);
  }
#endif
#endif
  if (strcmp(name, VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME) == 0) {
    return (adapter && (adapter->signedZeroInfNanPreserve || adapter->denormPreserve
                        || adapter->roundingRTE || adapter->floatControls2))
           || rayQuery || rayTracingPipeline || meshShader;
  }

  if (strcmp(name, VK_KHR_SPIRV_1_4_EXTENSION_NAME) == 0) {
    return rayQuery || rayTracingPipeline || meshShader;
  }

  return true;
}

static uint32_t
vk_collectDeviceExtensions(const GPUAdapterVk *adapter,
                           uint64_t            enabledFeatureMask,
                           const char        **extensions,
                           uint32_t            capacity) {
  uint32_t count;
  uint32_t i;

  count = 0u;

  for (i = 0u; i < adapter->nEnabledExtensions; i++) {
    if (!vk_extensionEnabled(adapter,
                             adapter->extensionNames[i],
                             enabledFeatureMask)) {
      continue;
    }

    if (count >= capacity) {
      return 0u;
    }

    extensions[count++] = adapter->extensionNames[i];
  }

  return count;
}

#ifdef VK_EXT_descriptor_buffer
static bool
vk_hasHostVisibleDescriptorBufferMemory(VkPhysicalDevice physicalDevice,
                                        VkDevice         device) {
  VkPhysicalDeviceMemoryProperties memoryProperties;
  VkBufferCreateInfo               info = {0};
  VkMemoryRequirements             requirements;
  VkBuffer buffer;
  uint32_t i;
  bool supported;

  if (!physicalDevice || !device) {
    return false;
  }

  info.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.size        = 256u;
  info.usage       = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
               VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  if (vkCreateBuffer(device, &info, NULL, &buffer) != VK_SUCCESS) {
    return false;
  }

  vkGetBufferMemoryRequirements(device, buffer, &requirements);
  vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);
  supported = false;

  for (i = 0u; i < memoryProperties.memoryTypeCount; i++) {
    if ((requirements.memoryTypeBits & (1u << i)) != 0u
        && (memoryProperties.memoryTypes[i].propertyFlags &
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u) {
      supported = true;
      break;
    }
  }

  vkDestroyBuffer(device, buffer, NULL);

  return supported;
}
#endif

static bool
vk_hasLazyAttachmentMemory(VkPhysicalDevice device) {
  VkPhysicalDeviceMemoryProperties properties;
  uint32_t                         i;

  vkGetPhysicalDeviceMemoryProperties(device, &properties);
  for (i = 0u; i < properties.memoryTypeCount; i++) {
    if ((properties.memoryTypes[i].propertyFlags
         & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT))
        == (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT))
      return true;
  }

  return false;
}

static void
vk_querySubgroupCapabilities(GPUInstanceVk *instance,
                             GPUAdapterVk  *adapter,
                             bool           sizeControl) {
  VkPhysicalDeviceSubgroupSizeControlProperties sizeProperties = {0};
  VkPhysicalDeviceSubgroupProperties            subgroup       = {0};
  VkPhysicalDeviceProperties2                   properties     = {0};
  PFN_vkGetPhysicalDeviceProperties2 getProperties2;

  if (!instance || !adapter
      || instance->apiVersion < VK_API_VERSION_1_1
      || adapter->props.apiVersion < VK_API_VERSION_1_1) {
    return;
  }

  getProperties2 = (PFN_vkGetPhysicalDeviceProperties2)
    vkGetInstanceProcAddr(instance->inst, "vkGetPhysicalDeviceProperties2");

  if (!getProperties2) {
    return;
  }

  subgroup.sType   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
  properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  properties.pNext = &subgroup;

  if (sizeControl) {
    sizeProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    subgroup.pNext       = &sizeProperties;
  }

  getProperties2(adapter->physicalDevice, &properties);

  adapter->subgroupOperations = subgroup.supportedOperations;
  adapter->subgroupStages     = subgroup.supportedStages;
  adapter->subgroupSize       = subgroup.subgroupSize;
  adapter->minSubgroupSize    = subgroup.subgroupSize;
  adapter->maxSubgroupSize    = subgroup.subgroupSize;

  if (sizeControl && sizeProperties.minSubgroupSize > 0u
      && sizeProperties.maxSubgroupSize >= sizeProperties.minSubgroupSize) {
    adapter->minSubgroupSize = sizeProperties.minSubgroupSize;
    adapter->maxSubgroupSize = sizeProperties.maxSubgroupSize;
  }
}

static uint32_t
vk_limitU32(uint32_t implementationLimit, uint32_t nativeLimit) {
  return implementationLimit < nativeLimit ? implementationLimit : nativeLimit;
}

static void
vk_getLimits(const GPUAdapter *__restrict adapter,
             GPULimits        *__restrict outLimits) {
  GPUAdapterVk                 *adapterVk;
  const VkPhysicalDeviceLimits *native;

  adapterVk = adapter ? adapter->_priv : NULL;

  if (!adapterVk || !outLimits) {
    return;
  }

  native                                     = &adapterVk->props.limits;
  outLimits->maxBindGroups                   = vk_limitU32(outLimits->maxBindGroups,
                                                           native->maxBoundDescriptorSets);
  outLimits->maxBindingsPerGroup             = vk_limitU32(outLimits->maxBindingsPerGroup,
                                                           native->maxPerStageResources);
  outLimits->maxDynamicUniformBuffers        = vk_limitU32(outLimits->maxDynamicUniformBuffers,
                                                           native->maxDescriptorSetUniformBuffersDynamic);
  outLimits->maxDynamicStorageBuffers        = vk_limitU32(outLimits->maxDynamicStorageBuffers,
                                                           native->maxDescriptorSetStorageBuffersDynamic);
  /* at least a 32-bit word: USL keeps 8/16-bit data in words where the
   * device can't store it narrow (descriptor.c refuses other offsets) */
  outLimits->minUniformBufferOffsetAlignment = native->minUniformBufferOffsetAlignment < 4u
                                                 ? 4u : native->minUniformBufferOffsetAlignment;
  outLimits->minStorageBufferOffsetAlignment = native->minStorageBufferOffsetAlignment < 4u
                                                 ? 4u : native->minStorageBufferOffsetAlignment;
  outLimits->maxColorAttachments             = vk_limitU32(outLimits->maxColorAttachments,
                                                           native->maxColorAttachments);
  outLimits->maxComputeWorkgroupSizeX        = native->maxComputeWorkGroupSize[0];
  outLimits->maxComputeWorkgroupSizeY        = native->maxComputeWorkGroupSize[1];
  outLimits->maxComputeWorkgroupSizeZ        = native->maxComputeWorkGroupSize[2];
  outLimits->maxPushConstantSizeBytes        = native->maxPushConstantsSize;
  outLimits->minTexelBufferOffsetAlignment   = native->minTexelBufferOffsetAlignment;
  outLimits->maxTexelBufferElements          = native->maxTexelBufferElements;
  outLimits->maxSamplerAnisotropy            = adapterVk->features.samplerAnisotropy
      ? vk_limitU32(16u, (uint32_t)native->maxSamplerAnisotropy)
      : 1u;

  if (vk_hasSubgroupCapability(adapterVk)) {
    outLimits->minSubgroupSize = adapterVk->minSubgroupSize;
    outLimits->maxSubgroupSize = adapterVk->maxSubgroupSize;
  }
}

static void
vk_getFormatCapabilities(const GPUAdapter      *__restrict adapter,
                         GPUFormat                         format,
                         GPUFormatCapabilities *__restrict outCaps) {
  VkImageFormatProperties imageProperties;
  VkFormatProperties      properties;
  GPUAdapterVk *adapterVk;
  VkFormat             nativeFormat;
  VkFormatFeatureFlags features;
  VkImageUsageFlags    imageUsage;

  adapterVk = adapter ? adapter->_priv : NULL;

  if (!adapterVk || !outCaps
      || !vk_formatFromGPU(format, &nativeFormat)) {
    if (outCaps) {
      memset(outCaps, 0, sizeof(*outCaps));
    }

    return;
  }

  vkGetPhysicalDeviceFormatProperties(adapterVk->physicalDevice,
                                      nativeFormat,
                                      &properties);

  features = properties.optimalTilingFeatures;
  memset(outCaps, 0, sizeof(*outCaps));
  outCaps->sampled         = (features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0u;
  outCaps->filterable      = (features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0u;
  outCaps->storage         = (features & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0u;
  outCaps->colorAttachment = (features & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0u;

  /* a storage image of a declared format reads as well as writes (the api's
   * storageAlwaysReadWrite skips the image-buffer probe on it) */
  outCaps->storageReadWrite = outCaps->storage;
  outCaps->blendable       = (features & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) != 0u;
  outCaps->depthStencil    = (features & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0u;
  outCaps->texelBuffer     = (properties.bufferFeatures & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT) != 0u;

  if (outCaps->colorAttachment || outCaps->depthStencil) {
    imageUsage = outCaps->depthStencil
                   ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                   : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

    if (vkGetPhysicalDeviceImageFormatProperties(adapterVk->physicalDevice,
                                                 nativeFormat,
                                                 VK_IMAGE_TYPE_2D,
                                                 VK_IMAGE_TILING_OPTIMAL,
                                                 imageUsage,
                                                 0u,
                                                 &imageProperties) == VK_SUCCESS) {
      outCaps->supportedSampleCounts = imageProperties.sampleCounts &
        (GPU_SAMPLE_COUNT_1_BIT |
         GPU_SAMPLE_COUNT_2_BIT |
         GPU_SAMPLE_COUNT_4_BIT |
         GPU_SAMPLE_COUNT_8_BIT);
    }
  }
}

static bool
vk__queueFlags(GPUQueueFlagBits bits, VkQueueFlags *outFlags) {
  VkQueueFlags flags;
  uint32_t     mappedBits;

  flags      = 0u;
  mappedBits = GPU_QUEUE_GRAPHICS_BIT |
               GPU_QUEUE_COMPUTE_BIT |
               GPU_QUEUE_TRANSFER_BIT;

  if (bits & GPU_QUEUE_GRAPHICS_BIT)
    flags |= VK_QUEUE_GRAPHICS_BIT;

  if (bits & GPU_QUEUE_COMPUTE_BIT)
    flags |= VK_QUEUE_COMPUTE_BIT;

  if (bits & GPU_QUEUE_TRANSFER_BIT)
    flags |= VK_QUEUE_TRANSFER_BIT;

  *outFlags = flags;

  return ((uint32_t)bits & ~mappedBits) == 0u;
}

static uint32_t
vk__flagCount(VkQueueFlags flags) {
  uint32_t count;

  count = 0u;

  while (flags) {
    flags &= flags - 1u;
    count++;
  }

  return count;
}

static uint32_t
vk__findQueueFamily(const GPUAdapterVk *adapterVk,
                    GPUQueueFlagBits    requiredBits,
                    GPUQueueFlagBits    optionalBits,
                    uint32_t            count,
                    VkQueueFlags        nativeRequiredFlags) {
  const VkQueueFamilyProperties *family;
  VkQueueFlags requiredFlags;
  VkQueueFlags optionalFlags;
  VkQueueFlags commonFlags;
  uint32_t     bestIndex;
  uint32_t     bestScore;
  uint32_t     i;
  uint32_t     missingOptional;
  uint32_t     extraCapabilities;
  uint32_t     score;

  requiredFlags = 0u;
  optionalFlags = 0u;

  if (!vk__queueFlags(requiredBits, &requiredFlags)) {
    return UINT32_MAX;
  }

  requiredFlags |= nativeRequiredFlags;
  (void)vk__queueFlags(optionalBits, &optionalFlags);
  commonFlags = VK_QUEUE_GRAPHICS_BIT |
                  VK_QUEUE_COMPUTE_BIT |
                  VK_QUEUE_TRANSFER_BIT |
                  VK_QUEUE_SPARSE_BINDING_BIT;
  bestIndex   = UINT32_MAX;
  bestScore   = UINT32_MAX;

  for (i = 0; i < adapterVk->nQueFamilies; i++) {
    family = &adapterVk->queueFamilyProps[i];

    if (family->queueCount < count
        || (family->queueFlags & requiredFlags) != requiredFlags) {
      continue;
    }

    missingOptional   = vk__flagCount(optionalFlags & ~family->queueFlags);
    extraCapabilities = vk__flagCount((family->queueFlags & commonFlags) & ~requiredFlags);
    score             = missingOptional * 16u + extraCapabilities;

    if (score < bestScore) {
      bestScore = score;
      bestIndex = i;
    }
  }

  return bestIndex;
}

static QueuePlanVk*
vk__findQueuePlan(QueuePlanVk    *plans,
                  uint32_t        planCount,
                  uint32_t        familyIndex) {
  uint32_t i;

  for (i = 0; i < planCount; i++) {
    if (plans[i].familyIndex == familyIndex) {
      return &plans[i];
    }
  }

  return NULL;
}

GPU_HIDE
GPUAdapter*
vk_newAdapter(GPUInstance * __restrict inst, VkPhysicalDevice raw) {
  GPUAdapter                         *adapter;
  GPUAdapterVk                       *adapterVk;
  GPUInstanceVk                      *instanceVk;
  VkExtensionProperties              *extensions;
  PFN_vkGetPhysicalDeviceFeatures2KHR getFeatures2;
  VkPhysicalDeviceDynamicRenderingFeaturesKHR  dynamicFeatures      = {0};
  VkPhysicalDeviceFeatures2KHR                 features2            = {0};
  VkPhysicalDeviceShaderFloat16Int8Features    float16Features      = {0};
  VkPhysicalDeviceFeatures2KHR                 float16Features2     = {0};
  VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures subgroupTypeFeatures  = {0};
  VkPhysicalDeviceFeatures2                           subgroupTypeFeatures2 = {0};
  VkPhysicalDevice16BitStorageFeatures         storage16Features    = {0};
  VkPhysicalDeviceFeatures2                    storage16Features2   = {0};
  VkPhysicalDevice8BitStorageFeatures          storage8Features     = {0};
  VkPhysicalDeviceFeatures2                    storage8Features2    = {0};
  VkPhysicalDeviceVulkanMemoryModelFeatures    memoryModelFeatures  = {0};
  VkPhysicalDeviceFeatures2                    memoryModelFeatures2 = {0};
  VkPhysicalDeviceShaderAtomicInt64Features    atomic64Features     = {0};
  VkPhysicalDeviceFeatures2                    atomic64Features2    = {0};
#ifdef VK_EXT_shader_atomic_float
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT floatAtomicFeatures  = {0};
  VkPhysicalDeviceFeatures2                    floatAtomicFeatures2 = {0};
  bool floatAtomicExtension = false;
#endif
  VkPhysicalDeviceDescriptorIndexingFeatures          descriptorFeatures          = {0};
  VkPhysicalDeviceFeatures2                           descriptorFeatures2         = {0};
  VkPhysicalDeviceTimelineSemaphoreFeatures           timelineFeatures            = {0};
  VkPhysicalDeviceFeatures2                           timelineFeatures2           = {0};
  VkPhysicalDeviceSynchronization2FeaturesKHR         sync2Features               = {0};
  VkPhysicalDeviceFeatures2                           sync2Features2              = {0};
#if defined(VK_KHR_present_id) && defined(VK_KHR_present_wait)
  VkPhysicalDevicePresentIdFeaturesKHR                presentIdFeatures           = {0};
  VkPhysicalDevicePresentWaitFeaturesKHR              presentWaitFeatures         = {0};
  VkPhysicalDeviceFeatures2                           presentFeatures2            = {0};
#endif
#ifdef VK_EXT_image_view_min_lod
  VkPhysicalDeviceImageViewMinLodFeaturesEXT           minLodFeatures              = {0};
  VkPhysicalDeviceFeatures2                           minLodFeatures2             = {0};
#endif
  VkPhysicalDeviceBufferDeviceAddressFeatures         bufferAddressFeatures       = {0};
  VkPhysicalDeviceFeatures2                           bufferAddressFeatures2      = {0};
#ifdef VK_EXT_descriptor_buffer
  VkPhysicalDeviceDescriptorBufferFeaturesEXT         descriptorBufferFeatures    = {0};
  VkPhysicalDeviceFeatures2                           descriptorBufferFeatures2   = {0};
  VkPhysicalDeviceDescriptorBufferPropertiesEXT       descriptorBufferProperties  = {0};
  VkPhysicalDeviceProperties2                         descriptorBufferProperties2 = {0};
#endif
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
  VkPhysicalDeviceAccelerationStructureFeaturesKHR    accelerationFeatures        = {0};
  VkPhysicalDeviceRayQueryFeaturesKHR                 rayQueryFeatures            = {0};
  VkPhysicalDeviceFeatures2                           rayQueryFeatures2           = {0};
  VkPhysicalDeviceAccelerationStructurePropertiesKHR  accelerationProperties      = {0};
  VkPhysicalDeviceProperties2                         rayQueryProperties2         = {0};
#endif
#ifdef VK_KHR_ray_tracing_pipeline
  VkPhysicalDeviceRayTracingPipelineFeaturesKHR       rayPipelineFeatures         = {0};
  VkPhysicalDeviceFeatures2                           rayPipelineFeatures2        = {0};
  VkPhysicalDeviceRayTracingPipelinePropertiesKHR     rayPipelineProperties       = {0};
  VkPhysicalDeviceProperties2                         rayPipelineProperties2      = {0};
#endif
#ifdef VK_EXT_ray_tracing_invocation_reorder
  VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT   reorderFeatures    = {0};
  VkPhysicalDeviceFeatures2                                reorderFeatures2   = {0};
  VkPhysicalDeviceRayTracingInvocationReorderPropertiesEXT reorderProperties  = {0};
  VkPhysicalDeviceProperties2                              reorderProperties2 = {0};
  bool reorderExtension = false;
#endif
#ifdef VK_NV_cooperative_vector
  bool vectorExtension = false;
#endif
#ifdef VK_KHR_fragment_shading_rate
  VkPhysicalDeviceFragmentShadingRateFeaturesKHR      vrsFeatures                 = {0};
  VkPhysicalDeviceFeatures2                           vrsFeatures2                = {0};
  VkPhysicalDeviceFragmentShadingRatePropertiesKHR    vrsProps                    = {0};
  VkPhysicalDeviceProperties2                         vrsProps2                   = {0};
#endif
#ifdef VK_EXT_mesh_shader
  VkPhysicalDeviceMeshShaderFeaturesEXT               meshFeatures                = {0};
  VkPhysicalDeviceFeatures2                           meshFeatures2               = {0};
  VkPhysicalDeviceMeshShaderPropertiesEXT             meshProperties              = {0};
  VkPhysicalDeviceProperties2                         meshProperties2             = {0};
#endif
#ifdef VK_KHR_cooperative_matrix
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR        cooperativeFeatures         = {0};
  VkPhysicalDeviceFeatures2                           cooperativeFeatures2        = {0};
  VkPhysicalDeviceCooperativeMatrixPropertiesKHR      cooperativeProperties       = {0};
  VkPhysicalDeviceProperties2                         cooperativeProperties2      = {0};
#endif
#ifdef VK_KHR_pipeline_binary
  VkPhysicalDeviceMaintenance5FeaturesKHR             maintenance5Features        = {0};
  VkPhysicalDevicePipelineBinaryFeaturesKHR           pipelineBinaryFeatures      = {0};
  VkPhysicalDeviceFeatures2                           pipelineBinaryFeatures2     = {0};
  VkPhysicalDevicePipelineBinaryPropertiesKHR         pipelineBinaryProperties    = {0};
  VkPhysicalDeviceProperties2                         pipelineBinaryProperties2   = {0};
#endif
#ifdef VK_KHR_shader_clock
  VkPhysicalDeviceShaderClockFeaturesKHR              shaderClockFeatures         = {0};
  VkPhysicalDeviceFeatures2                           shaderClockFeatures2        = {0};
#endif
#ifdef VK_KHR_compute_shader_derivatives
  VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR derivativeFeatures          = {0};
  VkPhysicalDeviceFeatures2                           derivativeFeatures2         = {0};
#endif
#ifdef VK_KHR_shader_fma
  VkPhysicalDeviceShaderFmaFeaturesKHR                fmaFeatures                 = {0};
  VkPhysicalDeviceFeatures2                           fmaFeatures2                = {0};
  bool shaderFmaExtension = false;
#endif
#ifdef VK_KHR_shader_integer_dot_product
  VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR  integerDotFeatures          = {0};
  VkPhysicalDeviceFeatures2                           integerDotFeatures2         = {0};
  bool integerDotExtension = false;
#endif
#ifdef VK_KHR_shader_float_controls2
  VkPhysicalDeviceShaderFloatControls2FeaturesKHR floatControls2Features  = {0};
  VkPhysicalDeviceFeatures2                       floatControls2Features2 = {0};
  bool floatControls2Extension = false;
#endif
#ifdef VK_EXT_fragment_shader_interlock
  VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT interlockFeatures  = {0};
  VkPhysicalDeviceFeatures2                          interlockFeatures2 = {0};
  bool interlockExtension = false;
#endif
#ifdef VK_KHR_shader_untyped_pointers
  VkPhysicalDeviceShaderUntypedPointersFeaturesKHR untypedPointerFeatures     = {0};
  VkPhysicalDeviceFeatures2                        untypedPointerFeatures2    = {0};
#endif
#ifdef VK_KHR_copy_memory_indirect
  VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR    indirectCopyFeatures       = {0};
  VkPhysicalDeviceFeatures2                        indirectCopyFeatures2      = {0};
  VkPhysicalDeviceCopyMemoryIndirectPropertiesKHR  indirectCopyProperties     = {0};
  VkPhysicalDeviceProperties2                      indirectCopyProperties2    = {0};
#endif
#ifdef VK_AMDX_shader_enqueue
  VkPhysicalDeviceShaderEnqueueFeaturesAMDX        executionGraphFeatures     = {0};
  VkPhysicalDeviceFeatures2                        executionGraphFeatures2    = {0};
  VkPhysicalDeviceMaintenance5FeaturesKHR          executionGraphMaintenance5 = {0};
#endif
#ifdef VK_AMDX_shader_enqueue
  bool executionGraphExtension;
  bool executionGraphMaintenance5Extension;
  bool pipelineLibraryExtension;
#endif
  VkResult err;
  uint32_t i;
  uint32_t nExtensions;
  bool incrementalPresentEnabled;
  bool displayTimingEnabled;
  bool dynamicExtension;
  bool dynamicCore;
  bool descriptorExtension;
  bool subgroupSizeControl;
  bool float16Extension;
  bool subgroupTypeExtension;
  bool hostMemoryExtension;
  bool float16Core;
  bool storage16Extension;
  bool storage16Core;
  bool storage8Extension;
  bool memoryModelExtension;
  bool memoryModelCore;
  bool atomic64Extension;
  bool atomic64Core;
  bool descriptorCore;
#ifdef VK_EXT_image_view_min_lod
  bool minLodExtension = false;
#endif
  bool bufferAddressExtension;
  bool bufferAddressCore;
#ifdef VK_EXT_descriptor_buffer
  bool descriptorBufferExtension;
#endif
  bool timelineCore;
  bool sync2Extension;
  bool sync2Core;
#if defined(_WIN32) || defined(WIN32) || \
    defined(__linux__) || defined(__ANDROID__)
  bool externalInteropCore;
  bool externalMemoryExtension;
  bool externalSemaphoreExtension;
#endif
#if defined(VK_KHR_present_id) && defined(VK_KHR_present_wait)
  bool presentIdExtension;
  bool presentWaitExtension;
#endif
  bool maintenance1Extension;
  bool maintenance1Core;
#ifdef VK_KHR_pipeline_binary
  bool maintenance5Extension;
  bool pipelineBinaryExtension;
#endif
#if defined(VK_KHR_pipeline_binary) || defined(VK_AMDX_shader_enqueue)
  bool maintenance5Core;
#endif
  bool spirv14Extension;
  bool shaderFloatControlsExtension;
  bool driverPropertiesExtension;
  bool spirv14Core;
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
  bool accelerationExtension;
  bool rayQueryExtension;
  bool deferredHostExtension;
  bool rayQueryDependencies;
#endif
#ifdef VK_KHR_ray_tracing_pipeline
  bool rayPipelineExtension;
#endif
#ifdef VK_KHR_fragment_shading_rate
  bool vrsExtension;
#endif
#ifdef VK_EXT_mesh_shader
  bool meshExtension;
  bool spirv14ExtensionUsable;
#endif
#ifdef VK_KHR_cooperative_matrix
  bool cooperativeExtension;
#endif
#ifdef VK_KHR_shader_clock
  bool shaderClockExtension;
#endif
#ifdef VK_KHR_compute_shader_derivatives
  bool derivativeExtension;
#endif
#ifdef VK_KHR_shader_untyped_pointers
  bool untypedPointerExtension;
#endif
#ifdef VK_KHR_copy_memory_indirect
  bool indirectCopyExtension;
  bool formatFeatureFlags2Extension;
  bool formatFeatureFlags2Core;
#endif

#ifdef VK_KHR_fragment_shading_rate
  VkFormatProperties formatProps;
#endif
  PFN_vkGetPhysicalDeviceProperties2             getFloatProperties;
#ifdef VK_KHR_pipeline_binary
  PFN_vkGetPhysicalDeviceProperties2             getBinaryProperties;
#endif
#ifdef VK_AMDX_shader_enqueue
  PFN_vkGetPhysicalDeviceProperties2             getGraphProperties;
#endif
#ifdef VK_KHR_copy_memory_indirect
  PFN_vkGetPhysicalDeviceProperties2             getCopyProperties;
#endif
#ifdef VK_EXT_descriptor_buffer
  PFN_vkGetPhysicalDeviceProperties2             getDescriptorProperties;
#endif
#ifdef VK_KHR_cooperative_matrix
  PFN_vkGetPhysicalDeviceProperties2             getMatrixProperties;
#endif
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
  PFN_vkGetPhysicalDeviceProperties2             getRayProperties;
#endif
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
#ifdef VK_KHR_ray_tracing_pipeline
  PFN_vkGetPhysicalDeviceProperties2             getPipelineProperties;
#endif
#endif
#ifdef VK_KHR_fragment_shading_rate
  PFN_vkGetPhysicalDeviceProperties2             getRateProperties;
  PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR getRates;
  VkPhysicalDeviceFragmentShadingRateKHR *rates;
#endif
#ifdef VK_EXT_mesh_shader
  PFN_vkGetPhysicalDeviceProperties2 getMeshProperties;
#endif
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
#ifdef VK_KHR_ray_tracing_pipeline
  uint64_t maxSize;
  uint32_t axisIndex;
#endif
#endif
#ifdef VK_KHR_fragment_shading_rate
  uint32_t rateCount;
#endif
#ifdef VK_KHR_shader_float_controls2
  bool core;
#endif
#ifdef VK_KHR_shader_integer_dot_product
  bool integerDotCore;
#endif
#ifdef VK_KHR_copy_memory_indirect
  bool memoryCopy;
  bool textureCopy;
#endif
#ifdef VK_AMDX_shader_enqueue
  executionGraphExtension             = false;
  executionGraphMaintenance5Extension = false;
  pipelineLibraryExtension            = false;
#endif

  extensions                = NULL;
  nExtensions               = 0;
  incrementalPresentEnabled = true;
  displayTimingEnabled      = true;
  dynamicExtension          = false;
  dynamicCore               = false;
  descriptorExtension       = false;
  subgroupSizeControl       = false;
  float16Extension          = false;
  subgroupTypeExtension     = false;
  hostMemoryExtension       = false;
  float16Core               = false;
  storage16Extension        = false;
  storage16Core             = false;
  storage8Extension         = false;
  memoryModelExtension      = false;
  memoryModelCore           = false;
  atomic64Extension         = false;
  atomic64Core              = false;
  descriptorCore            = false;
  bufferAddressExtension    = false;
  bufferAddressCore         = false;
#ifdef VK_EXT_descriptor_buffer
  descriptorBufferExtension = false;
#endif
  timelineCore   = false;
  sync2Extension = false;
  sync2Core      = false;
#if defined(_WIN32) || defined(WIN32) || \
    defined(__linux__) || defined(__ANDROID__)
  externalInteropCore        = false;
  externalMemoryExtension    = false;
  externalSemaphoreExtension = false;
#endif
#if defined(VK_KHR_present_id) && defined(VK_KHR_present_wait)
  presentIdExtension   = false;
  presentWaitExtension = false;
#endif
  maintenance1Extension = false;
  maintenance1Core      = false;
#ifdef VK_KHR_pipeline_binary
  maintenance5Extension   = false;
  pipelineBinaryExtension = false;
#endif
#if defined(VK_KHR_pipeline_binary) || defined(VK_AMDX_shader_enqueue)
  maintenance5Core = false;
#endif
  spirv14Extension             = false;
  shaderFloatControlsExtension = false;
  driverPropertiesExtension    = false;
  spirv14Core                  = false;
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
  accelerationExtension = false;
  rayQueryExtension     = false;
  deferredHostExtension = false;
  rayQueryDependencies  = false;
#endif
#ifdef VK_KHR_ray_tracing_pipeline
  rayPipelineExtension = false;
#endif
#ifdef VK_KHR_fragment_shading_rate
  vrsExtension = false;
#endif
#ifdef VK_EXT_mesh_shader
  meshExtension          = false;
  spirv14ExtensionUsable = false;
#endif
#ifdef VK_KHR_cooperative_matrix
  cooperativeExtension = false;
#endif
#ifdef VK_KHR_shader_clock
  shaderClockExtension = false;
#endif
#ifdef VK_KHR_compute_shader_derivatives
  derivativeExtension = false;
#endif
#ifdef VK_KHR_shader_untyped_pointers
  untypedPointerExtension = false;
#endif
#ifdef VK_KHR_copy_memory_indirect
  indirectCopyExtension        = false;
  formatFeatureFlags2Extension = false;
  formatFeatureFlags2Core      = false;
#endif

  adapter   = calloc(1, sizeof(*adapter));
  adapterVk = calloc(1, sizeof(*adapterVk));

  if (!adapter || !adapterVk) {
    goto fail;
  }

  adapterVk->physicalDevice = raw;
  adapterVk->memorylessAttachments = vk_hasLazyAttachmentMemory(raw);
  adapter->_priv            = adapterVk;
  adapter->inst             = inst;
  instanceVk                = inst ? inst->_priv : NULL;

  vkGetPhysicalDeviceProperties(raw, &adapterVk->props);

  /* call with NULL data to get count */
  vkGetPhysicalDeviceQueueFamilyProperties(adapterVk->physicalDevice,
                                           &adapterVk->nQueFamilies,
                                           NULL);

  if (adapterVk->nQueFamilies == 0u) {
    goto fail;
  }

  if (!(adapterVk->queueFamilyProps = malloc(adapterVk->nQueFamilies *
                                       sizeof(*adapterVk->queueFamilyProps)))) {
    goto fail;
  }

  vkGetPhysicalDeviceQueueFamilyProperties(adapterVk->physicalDevice,
                                           &adapterVk->nQueFamilies,
                                           adapterVk->queueFamilyProps);
  vkGetPhysicalDeviceFeatures(adapterVk->physicalDevice, &adapterVk->features);

  /* look for device extensions */
  err = vkEnumerateDeviceExtensionProperties(adapterVk->physicalDevice,
                                             NULL,
                                             &nExtensions,
                                             NULL);

  if (err != VK_SUCCESS) {
    goto fail;
  }

  if (nExtensions > 0) {
    if (!(extensions = malloc(sizeof(*extensions) * nExtensions))) {
      goto fail;
    }

    err = vkEnumerateDeviceExtensionProperties(adapterVk->physicalDevice,
                                               NULL,
                                               &nExtensions,
                                               extensions);

    if (err != VK_SUCCESS && err != VK_INCOMPLETE) {
      goto fail;
    }

    for (i = 0; i < nExtensions; i++) {
      VK__ADD_EXT_IF(VK_KHR_SWAPCHAIN_EXTENSION_NAME,
                     adapter->supportsSwapchain = true);

      VK__ADD_EXT_IF("VK_KHR_portability_subset", adapterVk->portabilitySubset = true);

      VK__ADD_EXT_IF(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME,
                     float16Extension = true);

      if (!strcmp(VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        subgroupTypeExtension = true;
      }
#ifdef VK_EXT_external_memory_host
      if (!strcmp(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME, extensions[i].extensionName)) {
        hostMemoryExtension = true;
      }
#endif

#ifdef VK_EXT_image_view_min_lod
      if (!strcmp(VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME, extensions[i].extensionName)) {
        minLodExtension = true;
      }
#endif

      if (!strcmp(VK_KHR_16BIT_STORAGE_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        storage16Extension = true;
      }

      if (!strcmp(VK_KHR_8BIT_STORAGE_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        storage8Extension = true;
      }

      if (!strcmp(VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        memoryModelExtension = true;
      }

      if (!strcmp(VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        atomic64Extension = true;
      }

      VK__ADD_EXT_IF(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME,
                     descriptorExtension = true);

#ifdef VK_EXT_descriptor_buffer
      if (!strcmp(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        descriptorBufferExtension = true;
      }
#endif
#ifdef VK_KHR_buffer_device_address
      if (!strcmp(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        bufferAddressExtension = true;
      }
#endif
#ifdef VK_KHR_copy_memory_indirect
      if (!strcmp(VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        indirectCopyExtension = true;
      }
#ifdef VK_KHR_format_feature_flags2
      if (!strcmp(VK_KHR_FORMAT_FEATURE_FLAGS_2_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        formatFeatureFlags2Extension = true;
      }
#endif
#endif

      if (!strcmp(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        dynamicExtension = true;
      }

      if (!strcmp(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        sync2Extension = true;
      }
#if defined(_WIN32) || defined(WIN32)
      if (!strcmp(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        externalMemoryExtension = true;
      }

      if (!strcmp(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        externalSemaphoreExtension = true;
      }
#elif defined(__linux__) || defined(__ANDROID__)
      if (!strcmp(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        externalMemoryExtension = true;
      }

      if (!strcmp(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        externalSemaphoreExtension = true;
      }
#endif
#if defined(VK_KHR_present_id) && defined(VK_KHR_present_wait)
      if (!strcmp(VK_KHR_PRESENT_ID_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        presentIdExtension = true;
      }

      if (!strcmp(VK_KHR_PRESENT_WAIT_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        presentWaitExtension = true;
      }
#endif
      if (!strcmp(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        subgroupSizeControl = true;
      }

      if (!strcmp(VK_KHR_MAINTENANCE1_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        maintenance1Extension = true;
      }
#ifdef VK_KHR_pipeline_binary
      if (!strcmp(VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        maintenance5Extension = true;
      }

      if (!strcmp(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        pipelineBinaryExtension = true;
      }
#endif
      if (!strcmp(VK_KHR_SPIRV_1_4_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        spirv14Extension = true;
      }

      if (!strcmp(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        shaderFloatControlsExtension = true;
      }

      if (!strcmp(VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        driverPropertiesExtension = true;
      }
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
      if (!strcmp(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        accelerationExtension = true;
      }

      if (!strcmp(VK_KHR_RAY_QUERY_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        rayQueryExtension = true;
      }

      if (!strcmp(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        deferredHostExtension = true;
      }
#endif
#ifdef VK_KHR_ray_tracing_pipeline
      if (!strcmp(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        rayPipelineExtension = true;
      }
#endif
#ifdef VK_EXT_ray_tracing_invocation_reorder
      if (!strcmp(VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME, extensions[i].extensionName)) {
        reorderExtension = true;
      }
#endif
#ifdef VK_NV_cooperative_vector
      if (!strcmp(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME, extensions[i].extensionName)) {
        vectorExtension = true;
      }
#endif
#ifdef VK_AMDX_shader_enqueue
      if (!strcmp(VK_AMDX_SHADER_ENQUEUE_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        executionGraphExtension = true;
      }

      if (!strcmp(VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        executionGraphMaintenance5Extension = true;
      }

      if (!strcmp(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        pipelineLibraryExtension = true;
      }
#endif
#ifdef VK_EXT_mesh_shader
      if (!strcmp(VK_EXT_MESH_SHADER_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        meshExtension = true;
      }
#endif
#ifdef VK_KHR_fragment_shading_rate
      if (!strcmp(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        vrsExtension = true;
      }
#endif
#ifdef VK_KHR_cooperative_matrix
      if (!strcmp(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        cooperativeExtension = true;
      }
#endif
#ifdef VK_KHR_shader_clock
      if (!strcmp(VK_KHR_SHADER_CLOCK_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        shaderClockExtension = true;
      }
#endif
#ifdef VK_KHR_compute_shader_derivatives
      if (!strcmp(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        derivativeExtension = true;
      }
#endif
#ifdef VK_KHR_shader_fma
      if (!strcmp(VK_KHR_SHADER_FMA_EXTENSION_NAME, extensions[i].extensionName)) {
        shaderFmaExtension = true;
      }
#endif
#ifdef VK_KHR_shader_integer_dot_product
      if (!strcmp(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME, extensions[i].extensionName)) {
        integerDotExtension = true;
      }
#endif
#ifdef VK_EXT_shader_atomic_float
      if (!strcmp(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME, extensions[i].extensionName)) {
        floatAtomicExtension = true;
      }
#endif
#ifdef VK_KHR_shader_float_controls2
      if (!strcmp(VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME, extensions[i].extensionName)) {
        floatControls2Extension = true;
      }
#endif
#ifdef VK_EXT_fragment_shader_interlock
      if (!strcmp(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME, extensions[i].extensionName)) {
        interlockExtension = true;
      }
#endif
#ifdef VK_KHR_shader_untyped_pointers
      if (!strcmp(VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME,
                  extensions[i].extensionName)) {
        untypedPointerExtension = true;
      }
#endif

      if (incrementalPresentEnabled) {
        VK__ADD_EXT_IF(VK_KHR_INCREMENTAL_PRESENT_EXTENSION_NAME,
                       adapter->supportsIncrementalPresent = true);
      }

      if (displayTimingEnabled) {
        VK__ADD_EXT_IF(VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME,
                       adapter->supportsDisplayTiming = true);
      }
    }

    free(extensions);
  }

  if (instanceVk && instanceVk->apiVersion >= VK_API_VERSION_1_3
      && adapterVk->props.apiVersion >= VK_API_VERSION_1_3) {
    subgroupSizeControl = true;
  }

  maintenance1Core = instanceVk
                     && instanceVk->apiVersion >= VK_API_VERSION_1_1
                     && adapterVk->props.apiVersion >= VK_API_VERSION_1_1;
#if defined(_WIN32) || defined(WIN32) || \
    defined(__linux__) || defined(__ANDROID__)
  externalInteropCore = maintenance1Core;
#endif
  if (!maintenance1Core && maintenance1Extension) {
    adapterVk->extensionNames[adapterVk->nEnabledExtensions++] = VK_KHR_MAINTENANCE1_EXTENSION_NAME;
    assert(adapterVk->nEnabledExtensions < 64);
  }

  adapterVk->negativeViewport = maintenance1Core || maintenance1Extension;
#if defined(_WIN32) || defined(WIN32)
  if (externalInteropCore && externalMemoryExtension
      && externalSemaphoreExtension
      && vk_addDeviceExtension(adapterVk,
                               VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME)
      && vk_addDeviceExtension(adapterVk,
                               VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME)) {
    adapterVk->externalInterop = true;
  }
#elif defined(__linux__) || defined(__ANDROID__)
  if (externalInteropCore && externalMemoryExtension
      && externalSemaphoreExtension
      && vk_addDeviceExtension(adapterVk,
                               VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME)
      && vk_addDeviceExtension(adapterVk,
                               VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME)) {
    adapterVk->externalInterop = true;
  }
#endif
  vk_querySubgroupCapabilities(instanceVk,
                               adapterVk,
                               subgroupSizeControl);

  dynamicCore  = instanceVk && instanceVk->apiVersion >= VK_API_VERSION_1_3
                 && adapterVk->props.apiVersion >= VK_API_VERSION_1_3;
  sync2Core    = dynamicCore;
  getFeatures2 = instanceVk
                   ? (PFN_vkGetPhysicalDeviceFeatures2KHR)
                       vkGetInstanceProcAddr(instanceVk->inst,
                                             "vkGetPhysicalDeviceFeatures2")
                   : NULL;

  if (!getFeatures2 && instanceVk) {
    getFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2KHR)
      vkGetInstanceProcAddr(instanceVk->inst,
                            "vkGetPhysicalDeviceFeatures2KHR");
  }

  float16Core       = instanceVk
                      && instanceVk->apiVersion >= VK_API_VERSION_1_2
                      && adapterVk->props.apiVersion >= VK_API_VERSION_1_2;
  storage16Core     = instanceVk
                      && instanceVk->apiVersion >= VK_API_VERSION_1_1
                      && adapterVk->props.apiVersion >= VK_API_VERSION_1_1;
  memoryModelCore   = instanceVk
                      && instanceVk->apiVersion >= VK_API_VERSION_1_2
                      && adapterVk->props.apiVersion >= VK_API_VERSION_1_2;
  atomic64Core      = instanceVk
                      && instanceVk->apiVersion >= VK_API_VERSION_1_2
                      && adapterVk->props.apiVersion >= VK_API_VERSION_1_2;
  descriptorCore    = instanceVk
                      && instanceVk->apiVersion >= VK_API_VERSION_1_2
                      && adapterVk->props.apiVersion >= VK_API_VERSION_1_2;
  bufferAddressCore = descriptorCore;
#ifdef VK_KHR_copy_memory_indirect
  formatFeatureFlags2Core = instanceVk
                            && instanceVk->apiVersion >= VK_API_VERSION_1_3
                            && adapterVk->props.apiVersion >= VK_API_VERSION_1_3;
#endif
  timelineCore = instanceVk
                 && instanceVk->apiVersion >= VK_API_VERSION_1_2
                 && adapterVk->props.apiVersion >= VK_API_VERSION_1_2;
  spirv14Core  = timelineCore;

  if (spirv14Core || shaderFloatControlsExtension) {
    VkPhysicalDeviceFloatControlsProperties floatControls   = {0};
    VkPhysicalDeviceProperties2             floatProperties = {0};

    getFloatProperties = (PFN_vkGetPhysicalDeviceProperties2)
      vkGetInstanceProcAddr(instanceVk->inst,
                            "vkGetPhysicalDeviceProperties2");

    if (!getFloatProperties) {
      getFloatProperties = (PFN_vkGetPhysicalDeviceProperties2)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceProperties2KHR");
    }

    if (getFloatProperties) {
      floatControls.sType   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
      floatProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      floatProperties.pNext = &floatControls;
      getFloatProperties(raw, &floatProperties);
      adapterVk->signedZeroInfNanPreserve = (floatControls.shaderSignedZeroInfNanPreserveFloat16 ? 1u : 0u) |
        (floatControls.shaderSignedZeroInfNanPreserveFloat32 ? 2u : 0u) |
        (floatControls.shaderSignedZeroInfNanPreserveFloat64 ? 4u : 0u);
      adapterVk->denormPreserve           = (floatControls.shaderDenormPreserveFloat16 ? 1u : 0u) |
        (floatControls.shaderDenormPreserveFloat32 ? 2u : 0u) |
        (floatControls.shaderDenormPreserveFloat64 ? 4u : 0u);
      adapterVk->roundingRTE              = (floatControls.shaderRoundingModeRTEFloat16 ? 1u : 0u) |
        (floatControls.shaderRoundingModeRTEFloat32 ? 2u : 0u) |
        (floatControls.shaderRoundingModeRTEFloat64 ? 4u : 0u);
      adapterVk->denormIndependence       = (uint8_t)floatControls.denormBehaviorIndependence;
      adapterVk->roundingIndependence     = (uint8_t)floatControls.roundingModeIndependence;

      if ((adapterVk->signedZeroInfNanPreserve || adapterVk->denormPreserve
           || adapterVk->roundingRTE) && !spirv14Core
          && !vk_addDeviceExtension(adapterVk,
                                    VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME)) {
        goto fail;
      }
    }
  }

  /* Qualcomm's own compiler: it asserts ("Unknown floating point rounding
   * mode") on NoContraction over OpFConvert, which strict SPIR-V without
   * float_controls2 puts on conversions, and it folds (x*c)>>s to x when
   * c = odd*2^k, s = k+1 and it thinks the product can't overflow; USL writes
   * around both for it (library.c). Turnip, the same vendor, needs neither,
   * so the driver decides; without driver properties, the vendor */
  if (adapterVk->props.vendorID == 0x5143u) {
    PFN_vkGetPhysicalDeviceProperties2 getDriverProperties;
    VkPhysicalDeviceDriverProperties   driverProperties   = {0};
    VkPhysicalDeviceProperties2        driverProperties2  = {0};

    getDriverProperties = NULL;

    if (timelineCore || driverPropertiesExtension) {
      getDriverProperties = (PFN_vkGetPhysicalDeviceProperties2)
        vkGetInstanceProcAddr(instanceVk->inst, "vkGetPhysicalDeviceProperties2");

      if (!getDriverProperties) {
        getDriverProperties = (PFN_vkGetPhysicalDeviceProperties2)
          vkGetInstanceProcAddr(instanceVk->inst, "vkGetPhysicalDeviceProperties2KHR");
      }
    }

    if (getDriverProperties) {
      driverProperties.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
      driverProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      driverProperties2.pNext = &driverProperties;
      getDriverProperties(raw, &driverProperties2);
    }

    adapterVk->qualcommCompiler = driverProperties.driverID == 0
                                 || driverProperties.driverID == VK_DRIVER_ID_QUALCOMM_PROPRIETARY;
  }
#ifdef VK_KHR_shader_float_controls2
  if (getFeatures2 && instanceVk->apiVersion >= VK_API_VERSION_1_1
      && adapterVk->props.apiVersion >= VK_API_VERSION_1_1) {
    core = instanceVk->apiVersion >= VK_MAKE_API_VERSION(0, 1, 4, 0)
                && adapterVk->props.apiVersion >= VK_MAKE_API_VERSION(0, 1, 4, 0);

    if (core || (floatControls2Extension && (spirv14Core || shaderFloatControlsExtension))) {
      floatControls2Features.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
      floatControls2Features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
      floatControls2Features2.pNext = &floatControls2Features;
      getFeatures2(raw, &floatControls2Features2);

      adapterVk->floatControls2 = floatControls2Features.shaderFloatControls2 == VK_TRUE;

      if (adapterVk->floatControls2 && !core
          && (!vk_addDeviceExtension(adapterVk, VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME)
              || (!spirv14Core && !vk_addDeviceExtension(adapterVk, VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME)))) {
        goto fail;
      }
    }
  }
#endif
#ifdef VK_EXT_fragment_shader_interlock
  /* fragments ordered per pixel (per sample besides): USL's raster_order,
   * the emulated imageblocks of fragments (api/tile.c). GPU_RASTER_ORDER=0
   * leaves the extension out, as on a device without it (tests) */
  if (interlockExtension && getFeatures2 && instanceVk->apiVersion >= VK_API_VERSION_1_1
      && !(getenv("GPU_RASTER_ORDER") && getenv("GPU_RASTER_ORDER")[0] == '0')
      && adapterVk->props.apiVersion >= VK_API_VERSION_1_1) {
    interlockFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT;
    interlockFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    interlockFeatures2.pNext = &interlockFeatures;
    getFeatures2(raw, &interlockFeatures2);

    if (interlockFeatures.fragmentShaderPixelInterlock == VK_TRUE
        && vk_addDeviceExtension(adapterVk, VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME)) {
      adapterVk->rasterOrder = GPU_USL_RASTER_ORDER_PIXEL
                               | (interlockFeatures.fragmentShaderSampleInterlock == VK_TRUE
                                    ? GPU_USL_RASTER_ORDER_SAMPLE : 0u);
    }
  }
#endif
#if defined(VK_KHR_pipeline_binary) || defined(VK_AMDX_shader_enqueue)
  maintenance5Core = instanceVk
                     && instanceVk->apiVersion >= VK_API_VERSION_1_4
                     && adapterVk->props.apiVersion >= VK_API_VERSION_1_4;
#endif
#ifdef VK_EXT_mesh_shader
  spirv14ExtensionUsable = instanceVk
                           && instanceVk->apiVersion >= VK_API_VERSION_1_1
                           && adapterVk->props.apiVersion >= VK_API_VERSION_1_1
                           && spirv14Extension
                           && shaderFloatControlsExtension;
#endif
#ifdef VK_EXT_external_memory_host
  /* host memory imported as buffers (GPU_FEATURE_BUFFER_HOST_MEMORY_EXT: memory the caller lends, written in place);
     its external memory is Vulkan 1.1's */
  if (hostMemoryExtension && instanceVk && instanceVk->apiVersion >= VK_API_VERSION_1_1
      && adapterVk->props.apiVersion >= VK_API_VERSION_1_1) {
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hostProperties = {0};
    VkPhysicalDeviceProperties2                     hostProperties2 = {0};
    PFN_vkGetPhysicalDeviceProperties2              getHostProperties;

    getHostProperties = (PFN_vkGetPhysicalDeviceProperties2)vkGetInstanceProcAddr(instanceVk->inst,
                                                                                  "vkGetPhysicalDeviceProperties2");
    hostProperties.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    hostProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    hostProperties2.pNext = &hostProperties;
    if (getHostProperties) {
      getHostProperties(raw, &hostProperties2);
    }

    if (hostProperties.minImportedHostPointerAlignment > 0u
        && (hostProperties.minImportedHostPointerAlignment & (hostProperties.minImportedHostPointerAlignment - 1u)) == 0u
        && vk_addDeviceExtension(adapterVk, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)) {
      adapterVk->hostMemoryImport     = true;
      adapterVk->hostPointerAlignment = hostProperties.minImportedHostPointerAlignment;
    }
  }
#endif
  if (getFeatures2 && (float16Core || float16Extension)) {
    float16Features.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    float16Features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    float16Features2.pNext = &float16Features;
    getFeatures2(raw, &float16Features2);

    adapterVk->shaderFloat16 = float16Features.shaderFloat16;
    adapterVk->shaderInt8    = float16Features.shaderInt8;
  }

  /* a subgroup's operations on halves, 8, 16 and 64-bit integers; GPU_VULKAN_SUBGROUP_EXTENDED_TYPES=0 (tests): none */
  if (getFeatures2 && (float16Core || subgroupTypeExtension)
      && !(getenv("GPU_VULKAN_SUBGROUP_EXTENDED_TYPES") && getenv("GPU_VULKAN_SUBGROUP_EXTENDED_TYPES")[0] == '0')) {
    subgroupTypeFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
    subgroupTypeFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    subgroupTypeFeatures2.pNext = &subgroupTypeFeatures;
    getFeatures2(raw, &subgroupTypeFeatures2);

    adapterVk->shaderSubgroupExtendedTypes = subgroupTypeFeatures.shaderSubgroupExtendedTypes;

    if (adapterVk->shaderSubgroupExtendedTypes && !float16Core
        && !vk_addDeviceExtension(adapterVk, VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME)) {
      goto fail;
    }
  }

  if (getFeatures2 && (storage16Core || storage16Extension)) {
    storage16Features.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    storage16Features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    storage16Features2.pNext = &storage16Features;
    getFeatures2(raw, &storage16Features2);

    adapterVk->storageBuffer16BitAccess           = storage16Features.storageBuffer16BitAccess;
    adapterVk->uniformAndStorageBuffer16BitAccess = storage16Features.uniformAndStorageBuffer16BitAccess;
    adapterVk->storageInputOutput16               = storage16Features.storageInputOutput16;
    adapterVk->storagePushConstant16              = storage16Features.storagePushConstant16;

    if ((adapterVk->storageBuffer16BitAccess
         || adapterVk->uniformAndStorageBuffer16BitAccess
         || adapterVk->storageInputOutput16
         || adapterVk->storagePushConstant16)
        && !storage16Core
        && !vk_addDeviceExtension(adapterVk,
                                  VK_KHR_16BIT_STORAGE_EXTENSION_NAME)) {
      goto fail;
    }
  }

  /* 8-bit data in storage buffers, uniform blocks and push constants: USL
   * keeps it narrow where the device has it, else in 32-bit words at the
   * same bytes (no atom, the same host layout) */
  if (getFeatures2 && (float16Core || storage8Extension)) {
    storage8Features.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    storage8Features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    storage8Features2.pNext = &storage8Features;
    getFeatures2(raw, &storage8Features2);

    adapterVk->storageBuffer8BitAccess           = storage8Features.storageBuffer8BitAccess;
    adapterVk->uniformAndStorageBuffer8BitAccess = storage8Features.uniformAndStorageBuffer8BitAccess;
    adapterVk->storagePushConstant8              = storage8Features.storagePushConstant8;

    if ((adapterVk->storageBuffer8BitAccess
         || adapterVk->uniformAndStorageBuffer8BitAccess
         || adapterVk->storagePushConstant8)
        && !float16Core
        && !vk_addDeviceExtension(adapterVk,
                                  VK_KHR_8BIT_STORAGE_EXTENSION_NAME)) {
      goto fail;
    }
  }

  if (getFeatures2 && (memoryModelCore || memoryModelExtension)) {
    memoryModelFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    memoryModelFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    memoryModelFeatures2.pNext = &memoryModelFeatures;
    getFeatures2(raw, &memoryModelFeatures2);

    adapterVk->vulkanMemoryModel = memoryModelFeatures.vulkanMemoryModel;

    if (adapterVk->vulkanMemoryModel && !memoryModelCore
        && !vk_addDeviceExtension(adapterVk,
                                  VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME)) {
      goto fail;
    }
  }
#ifdef VK_KHR_pipeline_binary
  if (getFeatures2 && pipelineBinaryExtension
      && (maintenance5Core || maintenance5Extension)) {
    maintenance5Features.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
    pipelineBinaryFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR;
    maintenance5Features.pNext    = &pipelineBinaryFeatures;
    pipelineBinaryFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    pipelineBinaryFeatures2.pNext = &maintenance5Features;
    getFeatures2(raw, &pipelineBinaryFeatures2);

    if (maintenance5Features.maintenance5
        && pipelineBinaryFeatures.pipelineBinaries) {
      getBinaryProperties = (PFN_vkGetPhysicalDeviceProperties2)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceProperties2");

      if (!getBinaryProperties) {
        getBinaryProperties = (PFN_vkGetPhysicalDeviceProperties2)
          vkGetInstanceProcAddr(instanceVk->inst,
                                "vkGetPhysicalDeviceProperties2KHR");
      }

      if (getBinaryProperties) {
        pipelineBinaryProperties.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR;
        pipelineBinaryProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        pipelineBinaryProperties2.pNext = &pipelineBinaryProperties;
        getBinaryProperties(raw, &pipelineBinaryProperties2);

        adapterVk->pipelineBinaryInternalCache        = pipelineBinaryProperties.pipelineBinaryInternalCache;
        adapterVk->pipelineBinaryPrefersInternalCache = pipelineBinaryProperties.pipelineBinaryPrefersInternalCache;

        if (!maintenance5Core
            && !vk_addDeviceExtension(adapterVk,
                                      VK_KHR_MAINTENANCE_5_EXTENSION_NAME)) {
          goto fail;
        }

        if (!vk_addDeviceExtension(adapterVk,
                                   VK_KHR_PIPELINE_BINARY_EXTENSION_NAME)) {
          goto fail;
        }

        adapterVk->pipelineBinary = true;
      }
    }
  }
#endif
#ifdef VK_EXT_shader_atomic_float
  if (getFeatures2 && floatAtomicExtension) {
    floatAtomicFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
    floatAtomicFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    floatAtomicFeatures2.pNext = &floatAtomicFeatures;
    getFeatures2(raw, &floatAtomicFeatures2);
    adapterVk->floatAtomicAdd = (floatAtomicFeatures.shaderBufferFloat32AtomicAdd ? 1u : 0u) |
                               (floatAtomicFeatures.shaderSharedFloat32AtomicAdd ? 2u : 0u);

    if (adapterVk->floatAtomicAdd
        && !vk_addDeviceExtension(adapterVk, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) {
      goto fail;
    }
  }
#endif
  if (getFeatures2 && (atomic64Core || atomic64Extension)) {
    atomic64Features.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
    atomic64Features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    atomic64Features2.pNext = &atomic64Features;
    getFeatures2(raw, &atomic64Features2);

    if (adapterVk->features.shaderInt64
        && atomic64Features.shaderBufferInt64Atomics) {
      if (!atomic64Core
          && !vk_addDeviceExtension(adapterVk,
                                    VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME)) {
        goto fail;
      }

      adapterVk->atomic64 = true;
    }
  }
#ifdef VK_KHR_shader_clock
  if (getFeatures2 && shaderClockExtension) {
    shaderClockFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
    shaderClockFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    shaderClockFeatures2.pNext = &shaderClockFeatures;
    getFeatures2(raw, &shaderClockFeatures2);
    adapterVk->shaderSubgroupClock = adapterVk->features.shaderInt64
                                     && shaderClockFeatures.shaderSubgroupClock == VK_TRUE;
    adapterVk->shaderDeviceClock   = adapterVk->features.shaderInt64
                                     && shaderClockFeatures.shaderDeviceClock == VK_TRUE;

    if ((adapterVk->shaderSubgroupClock || adapterVk->shaderDeviceClock)
        && !vk_addDeviceExtension(adapterVk,
                                  VK_KHR_SHADER_CLOCK_EXTENSION_NAME)) {
      goto fail;
    }
  }
#endif
#ifdef VK_KHR_compute_shader_derivatives
  if (getFeatures2 && derivativeExtension) {
    derivativeFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
    derivativeFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    derivativeFeatures2.pNext = &derivativeFeatures;
    getFeatures2(raw, &derivativeFeatures2);

    adapterVk->computeDerivativeQuads  = derivativeFeatures.computeDerivativeGroupQuads == VK_TRUE;
    adapterVk->computeDerivativeLinear = derivativeFeatures.computeDerivativeGroupLinear == VK_TRUE;

    if ((adapterVk->computeDerivativeQuads
         || adapterVk->computeDerivativeLinear)
        && !vk_addDeviceExtension(adapterVk,
                                  VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) {
      goto fail;
    }
  }
#endif
#ifdef VK_KHR_shader_fma
  if (getFeatures2 && shaderFmaExtension) {
    fmaFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR;
    fmaFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    fmaFeatures2.pNext = &fmaFeatures;
    getFeatures2(raw, &fmaFeatures2);
    adapterVk->shaderFma = (fmaFeatures.shaderFmaFloat16 ? 1u : 0u) |
      (fmaFeatures.shaderFmaFloat32 ? 2u : 0u) |
      (fmaFeatures.shaderFmaFloat64 ? 4u : 0u);

    if (adapterVk->shaderFma
        && !vk_addDeviceExtension(adapterVk, VK_KHR_SHADER_FMA_EXTENSION_NAME)) {
      goto fail;
    }
  }
#endif
#ifdef VK_KHR_shader_integer_dot_product
  integerDotCore = instanceVk
                   && instanceVk->apiVersion >= VK_API_VERSION_1_3
                   && adapterVk->props.apiVersion >= VK_API_VERSION_1_3;

  if (getFeatures2 && (integerDotCore || integerDotExtension)) {
    integerDotFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
    integerDotFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    integerDotFeatures2.pNext = &integerDotFeatures;
    getFeatures2(raw, &integerDotFeatures2);

    adapterVk->shaderIntegerDot = integerDotFeatures.shaderIntegerDotProduct == VK_TRUE;

    if (adapterVk->shaderIntegerDot && !integerDotCore
        && !vk_addDeviceExtension(adapterVk, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) {
      goto fail;
    }
  }
#endif
#ifdef VK_KHR_shader_untyped_pointers
  if (getFeatures2 && untypedPointerExtension) {
    untypedPointerFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR;
    untypedPointerFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    untypedPointerFeatures2.pNext = &untypedPointerFeatures;
    getFeatures2(raw, &untypedPointerFeatures2);

    adapterVk->shaderUntypedPointers = untypedPointerFeatures.shaderUntypedPointers == VK_TRUE;

    if (adapterVk->shaderUntypedPointers
        && !vk_addDeviceExtension(adapterVk,
                                  VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME)) {
      goto fail;
    }
  }
#endif
#ifdef VK_EXT_image_view_min_lod
  if (getFeatures2 && minLodExtension) {
    minLodFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
    minLodFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    minLodFeatures2.pNext = &minLodFeatures;
    getFeatures2(raw, &minLodFeatures2);

    adapterVk->imageViewMinLod = minLodFeatures.minLod == VK_TRUE;

    if (adapterVk->imageViewMinLod
        && !vk_addDeviceExtension(adapterVk, VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME)) {
      goto fail;
    }
  }
#endif

  if (getFeatures2 && (bufferAddressCore || bufferAddressExtension)) {
    bufferAddressFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    bufferAddressFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    bufferAddressFeatures2.pNext = &bufferAddressFeatures;
    getFeatures2(raw, &bufferAddressFeatures2);

    adapterVk->bufferDeviceAddress = bufferAddressFeatures.bufferDeviceAddress == VK_TRUE;
#ifdef VK_KHR_buffer_device_address
    if (adapterVk->bufferDeviceAddress && !bufferAddressCore
        && !vk_addDeviceExtension(adapterVk,
                                  VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)) {
      goto fail;
    }
#endif
  }
#ifdef VK_AMDX_shader_enqueue
  if (getFeatures2 && executionGraphExtension
      && pipelineLibraryExtension && adapterVk->bufferDeviceAddress
      && instanceVk && instanceVk->apiVersion >= VK_API_VERSION_1_3
      && adapterVk->props.apiVersion >= VK_API_VERSION_1_3
      && (maintenance5Core || executionGraphMaintenance5Extension)) {
    executionGraphFeatures.sType     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ENQUEUE_FEATURES_AMDX;
    executionGraphMaintenance5.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
    executionGraphFeatures.pNext     = &executionGraphMaintenance5;
    executionGraphFeatures2.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    executionGraphFeatures2.pNext    = &executionGraphFeatures;
    getFeatures2(raw, &executionGraphFeatures2);

    if (executionGraphFeatures.shaderEnqueue
        && executionGraphMaintenance5.maintenance5) {
      VkPhysicalDeviceShaderEnqueuePropertiesAMDX graphProperties  = {0};
      VkPhysicalDeviceProperties2                 graphProperties2 = {0};

      getGraphProperties = (PFN_vkGetPhysicalDeviceProperties2)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceProperties2");

      if (!getGraphProperties) {
        getGraphProperties = (PFN_vkGetPhysicalDeviceProperties2)
          vkGetInstanceProcAddr(instanceVk->inst,
                                "vkGetPhysicalDeviceProperties2KHR");
      }

      graphProperties.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ENQUEUE_PROPERTIES_AMDX;
      graphProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      graphProperties2.pNext = &graphProperties;

      if (getGraphProperties) {
        getGraphProperties(raw, &graphProperties2);
      }

      if (graphProperties.executionGraphDispatchAddressAlignment > 0u
          && vk_addDeviceExtension(adapterVk,
                                   VK_AMDX_SHADER_ENQUEUE_EXTENSION_NAME)
          && vk_addDeviceExtension(adapterVk,
                                   VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME)
          && (maintenance5Core
              || vk_addDeviceExtension(adapterVk,
                                       VK_KHR_MAINTENANCE_5_EXTENSION_NAME))) {
        adapterVk->executionGraphDispatchAddressAlignment = graphProperties.executionGraphDispatchAddressAlignment;
        adapterVk->executionGraph                         = true;
      }
    }
  }
#endif
#ifdef VK_KHR_copy_memory_indirect
  if (getFeatures2 && indirectCopyExtension
      && adapterVk->bufferDeviceAddress) {
    indirectCopyFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_KHR;
    indirectCopyFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    indirectCopyFeatures2.pNext = &indirectCopyFeatures;
    getFeatures2(raw, &indirectCopyFeatures2);

    memoryCopy  = indirectCopyFeatures.indirectMemoryCopy == VK_TRUE;
    textureCopy = indirectCopyFeatures.indirectMemoryToImageCopy == VK_TRUE
                  && (formatFeatureFlags2Core || formatFeatureFlags2Extension);

    getCopyProperties = (PFN_vkGetPhysicalDeviceProperties2)
      vkGetInstanceProcAddr(instanceVk->inst,
                            "vkGetPhysicalDeviceProperties2");

    if (!getCopyProperties) {
      getCopyProperties = (PFN_vkGetPhysicalDeviceProperties2)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceProperties2KHR");
    }

    if ((memoryCopy || textureCopy) && getCopyProperties) {
      indirectCopyProperties.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_PROPERTIES_KHR;
      indirectCopyProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      indirectCopyProperties2.pNext = &indirectCopyProperties;
      getCopyProperties(raw, &indirectCopyProperties2);

      if (indirectCopyProperties.supportedQueues != 0u
          && vk_addDeviceExtension(adapterVk,
                                   VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME)
          && (!textureCopy || formatFeatureFlags2Core
              || vk_addDeviceExtension(adapterVk,
                                       VK_KHR_FORMAT_FEATURE_FLAGS_2_EXTENSION_NAME))) {
        adapterVk->indirectMemoryCopy          = memoryCopy;
        adapterVk->indirectMemoryToTextureCopy = textureCopy;
        adapterVk->indirectCopyQueues          = indirectCopyProperties.supportedQueues;
      }
    }
  }
#endif
#ifdef VK_EXT_descriptor_buffer
  if (getFeatures2 && descriptorBufferExtension
      && adapterVk->bufferDeviceAddress) {
    descriptorBufferFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT;
    descriptorBufferFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    descriptorBufferFeatures2.pNext = &descriptorBufferFeatures;
    getFeatures2(raw, &descriptorBufferFeatures2);

    getDescriptorProperties = (PFN_vkGetPhysicalDeviceProperties2)
      vkGetInstanceProcAddr(instanceVk->inst,
                            "vkGetPhysicalDeviceProperties2");

    if (!getDescriptorProperties) {
      getDescriptorProperties = (PFN_vkGetPhysicalDeviceProperties2)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceProperties2KHR");
    }

    if (descriptorBufferFeatures.descriptorBuffer && getDescriptorProperties) {
      descriptorBufferProperties.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
      descriptorBufferProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      descriptorBufferProperties2.pNext = &descriptorBufferProperties;
      getDescriptorProperties(raw, &descriptorBufferProperties2);

      if (descriptorBufferProperties.descriptorBufferOffsetAlignment > 0u
          && descriptorBufferProperties.maxDescriptorBufferBindings >=
            GPU_ENCODER_MAX_BIND_GROUPS
          && descriptorBufferProperties.maxResourceDescriptorBufferBindings >=
            GPU_ENCODER_MAX_BIND_GROUPS
          && descriptorBufferProperties.maxSamplerDescriptorBufferBindings >=
            GPU_ENCODER_MAX_BIND_GROUPS
          && descriptorBufferProperties.maxResourceDescriptorBufferRange > 0u
          && descriptorBufferProperties.maxSamplerDescriptorBufferRange > 0u
          && vk_addDeviceExtension(adapterVk,
                                   VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)
          && (bufferAddressCore
              || vk_addDeviceExtension(adapterVk,
                                       VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME))) {
        adapterVk->descriptorBufferProperties = descriptorBufferProperties;
        adapterVk->descriptorBuffer           = true;
      }
    }
  }
#endif
  adapterVk->boundedDescriptorIndexing = true;

  if (getFeatures2 && (descriptorCore || descriptorExtension)) {
    descriptorFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    descriptorFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    descriptorFeatures2.pNext = &descriptorFeatures;
    getFeatures2(raw, &descriptorFeatures2);
    adapterVk->descriptorIndexing = descriptorFeatures.shaderUniformBufferArrayNonUniformIndexing
                                    && descriptorFeatures.shaderSampledImageArrayNonUniformIndexing
                                    && descriptorFeatures.shaderStorageBufferArrayNonUniformIndexing
                                    && descriptorFeatures.shaderStorageImageArrayNonUniformIndexing;
    adapterVk->bindless           = adapterVk->descriptorIndexing
                                    && descriptorFeatures.descriptorBindingPartiallyBound;
  }
#ifdef VK_KHR_cooperative_matrix
  if (getFeatures2 && cooperativeExtension) {
    cooperativeFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    cooperativeFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    cooperativeFeatures2.pNext = &cooperativeFeatures;
    getFeatures2(raw, &cooperativeFeatures2);

    getMatrixProperties = (PFN_vkGetPhysicalDeviceProperties2)
      vkGetInstanceProcAddr(instanceVk->inst,
                            "vkGetPhysicalDeviceProperties2");

    if (!getMatrixProperties) {
      getMatrixProperties = (PFN_vkGetPhysicalDeviceProperties2)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceProperties2KHR");
    }

    adapterVk->getCooperativeMatrixProperties = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

    if (cooperativeFeatures.cooperativeMatrix
        && adapterVk->vulkanMemoryModel && getMatrixProperties
        && adapterVk->getCooperativeMatrixProperties) {
      cooperativeProperties.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
      cooperativeProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      cooperativeProperties2.pNext = &cooperativeProperties;
      getMatrixProperties(raw, &cooperativeProperties2);

      adapterVk->subgroupMatrixStages = cooperativeProperties.cooperativeMatrixSupportedStages;

      if ((adapterVk->subgroupMatrixStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u
          && vk_hasSubgroupMatrixProperty(adapter)
          && !vk_addDeviceExtension(adapterVk,
                                    VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        goto fail;
      }
    }
  }
#endif
  if (getFeatures2 && timelineCore) {
    timelineFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    timelineFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    timelineFeatures2.pNext = &timelineFeatures;
    getFeatures2(raw, &timelineFeatures2);

    adapterVk->timelineSemaphore = timelineFeatures.timelineSemaphore;
  }

  if (getFeatures2 && (sync2Core || sync2Extension)) {
    sync2Features.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR;
    sync2Features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    sync2Features2.pNext = &sync2Features;
    getFeatures2(raw, &sync2Features2);

    if (sync2Features.synchronization2) {
      if (!sync2Core) {
        adapterVk->extensionNames[adapterVk->nEnabledExtensions++] = VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME;
        assert(adapterVk->nEnabledExtensions < 64);
      }

      adapterVk->synchronization2 = true;
    }
  }
#if defined(VK_KHR_present_id) && defined(VK_KHR_present_wait)
  if (getFeatures2 && presentIdExtension && presentWaitExtension) {
    presentIdFeatures.sType   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR;
    presentWaitFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR;
    presentFeatures2.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    presentWaitFeatures.pNext = &presentIdFeatures;
    presentFeatures2.pNext    = &presentWaitFeatures;
    getFeatures2(raw, &presentFeatures2);

    if (presentIdFeatures.presentId && presentWaitFeatures.presentWait
        && vk_addDeviceExtension(adapterVk,
                                 VK_KHR_PRESENT_ID_EXTENSION_NAME)
        && vk_addDeviceExtension(adapterVk,
                                 VK_KHR_PRESENT_WAIT_EXTENSION_NAME)) {
      adapterVk->presentWait = true;
    }
  }
#endif
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
  rayQueryDependencies = instanceVk
                         && instanceVk->apiVersion >= VK_API_VERSION_1_1
                         && adapterVk->props.apiVersion >= VK_API_VERSION_1_1
                         && accelerationExtension && rayQueryExtension
                         && deferredHostExtension
                         && (timelineCore
                             || (descriptorExtension && bufferAddressExtension
                              && spirv14Extension
                              && shaderFloatControlsExtension));

  if (getFeatures2 && rayQueryDependencies) {
    bufferAddressFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    accelerationFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    rayQueryFeatures.sType      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    rayQueryFeatures2.sType     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    rayQueryFeatures.pNext      = &accelerationFeatures;
    accelerationFeatures.pNext  = &bufferAddressFeatures;
    rayQueryFeatures2.pNext     = &rayQueryFeatures;
    getFeatures2(raw, &rayQueryFeatures2);

    if (rayQueryFeatures.rayQuery
        && accelerationFeatures.accelerationStructure
        && bufferAddressFeatures.bufferDeviceAddress) {
      if (!vk_addDeviceExtension(adapterVk,
                                 VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)
          || !vk_addDeviceExtension(adapterVk,
                                    VK_KHR_RAY_QUERY_EXTENSION_NAME)
          || !vk_addDeviceExtension(adapterVk,
                                    VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)
          || (!timelineCore
              && (!vk_addDeviceExtension(adapterVk,
                                         VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)
               || !vk_addDeviceExtension(adapterVk,
                                         VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME)
               || !vk_addDeviceExtension(adapterVk,
                                         VK_KHR_SPIRV_1_4_EXTENSION_NAME)))) {
        goto fail;
      }

      getRayProperties = (PFN_vkGetPhysicalDeviceProperties2)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceProperties2");

      if (!getRayProperties) {
        getRayProperties = (PFN_vkGetPhysicalDeviceProperties2)
          vkGetInstanceProcAddr(instanceVk->inst,
                                "vkGetPhysicalDeviceProperties2KHR");
      }

      if (getRayProperties) {
        accelerationProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
        rayQueryProperties2.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        rayQueryProperties2.pNext    = &accelerationProperties;
        getRayProperties(raw, &rayQueryProperties2);
        adapterVk->accelerationStructureScratchAlignment =
          accelerationProperties.minAccelerationStructureScratchOffsetAlignment;
        adapterVk->rayQuery                              = adapterVk->accelerationStructureScratchAlignment > 0u;
      }
    }
  }
#ifdef VK_KHR_ray_tracing_pipeline
  if (getFeatures2 && adapterVk->rayQuery && rayPipelineExtension) {
    rayPipelineFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
    rayPipelineFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    rayPipelineFeatures2.pNext = &rayPipelineFeatures;
    getFeatures2(raw, &rayPipelineFeatures2);

    if (rayPipelineFeatures.rayTracingPipeline
        && vk_addDeviceExtension(adapterVk,
                                 VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME)) {
      getPipelineProperties = (PFN_vkGetPhysicalDeviceProperties2)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceProperties2");

      if (!getPipelineProperties) {
        getPipelineProperties = (PFN_vkGetPhysicalDeviceProperties2)
          vkGetInstanceProcAddr(instanceVk->inst,
                                "vkGetPhysicalDeviceProperties2KHR");
      }

      if (getPipelineProperties) {
        rayPipelineProperties.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
        rayPipelineProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        rayPipelineProperties2.pNext = &rayPipelineProperties;
        getPipelineProperties(raw, &rayPipelineProperties2);

        adapterVk->rayTracingShaderGroupHandleSize      = rayPipelineProperties.shaderGroupHandleSize;
        adapterVk->rayTracingShaderGroupHandleAlignment = rayPipelineProperties.shaderGroupHandleAlignment;
        adapterVk->rayTracingShaderGroupBaseAlignment   = rayPipelineProperties.shaderGroupBaseAlignment;
        adapterVk->rayTracingMaxRecursionDepth          = rayPipelineProperties.maxRayRecursionDepth;
        adapterVk->rayTracingMaxHitAttributeSizeBytes   = rayPipelineProperties.maxRayHitAttributeSize;
        adapterVk->rayTracingMaxDispatchCount           = rayPipelineProperties.maxRayDispatchInvocationCount;

        for (axisIndex = 0u; axisIndex < 3u; axisIndex++) {
          maxSize                                         = (uint64_t)adapterVk->props.limits.maxComputeWorkGroupCount[axisIndex] *
            adapterVk->props.limits.maxComputeWorkGroupSize[axisIndex];
          adapterVk->rayTracingMaxDispatchSize[axisIndex] = maxSize > UINT32_MAX ? UINT32_MAX : (uint32_t)maxSize;
        }

        adapterVk->rayTracingPipeline = adapterVk->rayTracingShaderGroupHandleSize > 0u
                                        && adapterVk->rayTracingShaderGroupHandleAlignment > 0u
                                        && adapterVk->rayTracingShaderGroupBaseAlignment > 0u
                                        && adapterVk->rayTracingMaxRecursionDepth > 0u
                                        && adapterVk->rayTracingMaxHitAttributeSizeBytes > 0u
                                        && adapterVk->rayTracingMaxDispatchCount > 0u
                                        && adapterVk->rayTracingMaxDispatchSize[0] > 0u
                                        && adapterVk->rayTracingMaxDispatchSize[1] > 0u
                                        && adapterVk->rayTracingMaxDispatchSize[2] > 0u;
        adapterVk->rayCulling         = rayPipelineFeatures.rayTraversalPrimitiveCulling;
      }
    }
  }
#ifdef VK_EXT_ray_tracing_invocation_reorder
  /* hit objects wherever offered; whether the reorder moves anything is the hint's to say */
  if (adapterVk->rayTracingPipeline && reorderExtension) {
    reorderFeatures.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT;
    reorderFeatures2.sType   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    reorderFeatures2.pNext   = &reorderFeatures;
    reorderProperties.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_EXT;
    reorderProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    reorderProperties2.pNext = &reorderProperties;
    getFeatures2(raw, &reorderFeatures2);
    getPipelineProperties(raw, &reorderProperties2);

    if (reorderFeatures.rayTracingInvocationReorder
        && vk_addDeviceExtension(adapterVk, VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME)) {
      adapterVk->hitObjects    = true;
      adapterVk->shaderReorder = reorderProperties.rayTracingInvocationReorderReorderingHint
                                 == VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_EXT;
    }
  }
#endif
#endif
#endif
  if (getFeatures2
      && (dynamicCore
          || (dynamicExtension && instanceVk->apiVersion >= VK_API_VERSION_1_2
           && adapterVk->props.apiVersion >= VK_API_VERSION_1_2))) {
    dynamicFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR;
    features2.sType       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2_KHR;
    features2.pNext       = &dynamicFeatures;
    getFeatures2(raw, &features2);

    if (dynamicFeatures.dynamicRendering) {
      if (!dynamicCore) {
        adapterVk->extensionNames[adapterVk->nEnabledExtensions++] = VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME;
        assert(adapterVk->nEnabledExtensions < 64);
      }

      adapterVk->dynamicRendering = true;
    }
  }
#ifdef VK_KHR_fragment_shading_rate
  if (getFeatures2 && vrsExtension) {
    vrsFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR;
    vrsFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    vrsFeatures2.pNext = &vrsFeatures;
    getFeatures2(raw, &vrsFeatures2);

    adapterVk->vrsDrawRate   = vrsFeatures.pipelineFragmentShadingRate;
    adapterVk->vrsAttachment = vrsFeatures.attachmentFragmentShadingRate
                               && adapterVk->dynamicRendering;

    if (adapterVk->vrsDrawRate || adapterVk->vrsAttachment) {
      adapterVk->vrsCombiners = GPU_SHADING_RATE_COMBINER_KEEP_BIT_EXT |
        GPU_SHADING_RATE_COMBINER_REPLACE_BIT_EXT;

      getRateProperties = (PFN_vkGetPhysicalDeviceProperties2)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceProperties2");

      if (!getRateProperties) {
        getRateProperties = (PFN_vkGetPhysicalDeviceProperties2)
          vkGetInstanceProcAddr(instanceVk->inst,
                                "vkGetPhysicalDeviceProperties2KHR");
      }

      if (getRateProperties) {
        vrsProps.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR;
        vrsProps2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        vrsProps2.pNext = &vrsProps;
        getRateProperties(raw, &vrsProps2);

        adapterVk->minVRSTexelSize        = vrsProps.minFragmentShadingRateAttachmentTexelSize;
        adapterVk->maxVRSTexelSize        = vrsProps.maxFragmentShadingRateAttachmentTexelSize;
        adapterVk->maxVRSTexelAspectRatio = vrsProps.maxFragmentShadingRateAttachmentTexelSizeAspectRatio;

        if (vrsProps.fragmentShadingRateNonTrivialCombinerOps) {
          adapterVk->vrsCombiners |=
            GPU_SHADING_RATE_COMBINER_MIN_BIT_EXT |
            GPU_SHADING_RATE_COMBINER_MAX_BIT_EXT;
        }

      } else {
        adapterVk->vrsAttachment = false;
      }

      if (adapterVk->vrsAttachment) {
        memset(&formatProps, 0, sizeof(formatProps));
        vkGetPhysicalDeviceFormatProperties(raw,
                                            VK_FORMAT_R8_UINT,
                                            &formatProps);

        if (adapterVk->minVRSTexelSize.width == 0u
            || adapterVk->minVRSTexelSize.height == 0u
            || adapterVk->maxVRSTexelSize.width <
              adapterVk->minVRSTexelSize.width
            || adapterVk->maxVRSTexelSize.height <
              adapterVk->minVRSTexelSize.height
            || (formatProps.optimalTilingFeatures &
             VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR) ==
              0u) {
          adapterVk->vrsAttachment = false;
        }
      }

      getRates  = (PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceFragmentShadingRatesKHR");
      rateCount = 0u;
      rates     = NULL;

      if (getRates
          && getRates(raw, &rateCount, NULL) == VK_SUCCESS && rateCount > 0u) {
        rates = calloc(rateCount, sizeof(*rates));
      }

      if (rates) {
        for (i = 0u; i < rateCount; i++) {
          rates[i].sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR;
        }

        if (getRates(raw, &rateCount, rates) == VK_SUCCESS) {
          for (i = 0u; i < rateCount; i++) {
            const VkExtent2D size = rates[i].fragmentSize;

            if (size.width == 1u && size.height == 1u)
              adapterVk->vrsRates |= GPU_SHADING_RATE_1X1_BIT_EXT;
            else if (size.width == 1u && size.height == 2u)
              adapterVk->vrsRates |= GPU_SHADING_RATE_1X2_BIT_EXT;
            else if (size.width == 2u && size.height == 1u)
              adapterVk->vrsRates |= GPU_SHADING_RATE_2X1_BIT_EXT;
            else if (size.width == 2u && size.height == 2u)
              adapterVk->vrsRates |= GPU_SHADING_RATE_2X2_BIT_EXT;
            else if (size.width == 2u && size.height == 4u)
              adapterVk->vrsRates |= GPU_SHADING_RATE_2X4_BIT_EXT;
            else if (size.width == 4u && size.height == 2u)
              adapterVk->vrsRates |= GPU_SHADING_RATE_4X2_BIT_EXT;
            else if (size.width == 4u && size.height == 4u)
              adapterVk->vrsRates |= GPU_SHADING_RATE_4X4_BIT_EXT;
          }
        }

        free(rates);
      }

      if ((adapterVk->vrsRates & GPU_SHADING_RATE_1X1_BIT_EXT) == 0u) {
        adapterVk->vrsDrawRate   = false;
        adapterVk->vrsAttachment = false;
      }

      if (adapterVk->vrsDrawRate || adapterVk->vrsAttachment) {
        adapterVk->extensionNames[adapterVk->nEnabledExtensions++] = VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME;
        assert(adapterVk->nEnabledExtensions < 64);
      }
    }
  }
#endif
#ifdef VK_EXT_mesh_shader
  if (getFeatures2 && meshExtension
      && (spirv14Core || spirv14ExtensionUsable)) {
    meshFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
    meshFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    meshFeatures2.pNext = &meshFeatures;
    getFeatures2(raw, &meshFeatures2);
    getMeshProperties = (PFN_vkGetPhysicalDeviceProperties2)
      vkGetInstanceProcAddr(instanceVk->inst,
                            "vkGetPhysicalDeviceProperties2");

    if (!getMeshProperties) {
      getMeshProperties = (PFN_vkGetPhysicalDeviceProperties2)
        vkGetInstanceProcAddr(instanceVk->inst,
                              "vkGetPhysicalDeviceProperties2KHR");
    }

    if (meshFeatures.meshShader && getMeshProperties) {
      meshProperties.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT;
      meshProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      meshProperties2.pNext = &meshProperties;
      getMeshProperties(raw, &meshProperties2);

      if (!spirv14Core) {
        if (!vk_addDeviceExtension(adapterVk,
                                   VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME)
            || !vk_addDeviceExtension(adapterVk,
                                      VK_KHR_SPIRV_1_4_EXTENSION_NAME)) {
          goto fail;
        }
      }

      adapterVk->extensionNames[adapterVk->nEnabledExtensions++] = VK_EXT_MESH_SHADER_EXTENSION_NAME;
      assert(adapterVk->nEnabledExtensions < 64);
      adapterVk->meshShader = true;
      adapterVk->taskShader = meshFeatures.taskShader;
      memcpy(adapterVk->meshLimits.taskWorkgroupSize,
             meshProperties.maxTaskWorkGroupSize,
             sizeof(adapterVk->meshLimits.taskWorkgroupSize));
      memcpy(adapterVk->meshLimits.meshWorkgroupSize,
             meshProperties.maxMeshWorkGroupSize,
             sizeof(adapterVk->meshLimits.meshWorkgroupSize));
      adapterVk->meshLimits.maxTaskWorkgroupInvocations = meshFeatures.taskShader
          ? meshProperties.maxTaskWorkGroupInvocations
          : 0u;
      adapterVk->meshLimits.maxMeshWorkgroupInvocations = meshProperties.maxMeshWorkGroupInvocations;
      adapterVk->meshLimits.maxPayloadSizeBytes         = meshFeatures.taskShader ? meshProperties.maxTaskPayloadSize : 0u;
      adapterVk->meshLimits.maxOutputVertices           = meshProperties.maxMeshOutputVertices;
      adapterVk->meshLimits.maxOutputPrimitives         = meshProperties.maxMeshOutputPrimitives;
    }
  }
#endif
#ifdef VK_NV_cooperative_vector
  adapterVk->matrixVector = vectorExtension && vk_hasMatrixVector(instanceVk, adapterVk)
                            && vk_addDeviceExtension(adapterVk, VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
#endif

#undef VK__ADD_EXT_IF

  return adapter;

fail:
  free(extensions);

  if (adapterVk) {
    free(adapterVk->queueFamilyProps);
  }

  free(adapterVk);
  free(adapter);

  return NULL;
}

GPU_HIDE
GPUResult
vk_getAdapterProperties(const GPUAdapter     *__restrict adapter,
                        GPUAdapterProperties *__restrict outProps) {
  GPUAdapterVk *adapterVk;

  if (!adapter || !outProps || !adapter->_priv) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  adapterVk = adapter->_priv;
  memset(outProps, 0, sizeof(*outProps));
  outProps->backend = GPU_BACKEND_VULKAN;
  outProps->name    = adapterVk->props.deviceName;
  outProps->type    = vk_adapterType(adapterVk->props.deviceType);

  if (vk_hasQueueCapability(adapterVk, VK_QUEUE_GRAPHICS_BIT)) {
    outProps->executionFlags |= GPU_EXECUTION_GRAPHICS_BIT;
  }

  if (vk_hasQueueCapability(adapterVk, VK_QUEUE_COMPUTE_BIT)) {
    outProps->executionFlags |= GPU_EXECUTION_COMPUTE_BIT;
  }

  return GPU_OK;
}

GPU_HIDE
GPUResult
vk_getAdapterIdentity(const GPUAdapter   *__restrict adapter,
                      GPUAdapterIdentity *__restrict outIdentity) {
  VkPhysicalDeviceProperties2  properties;
  VkPhysicalDeviceIDProperties identity;
  uint8_t                      zeroUUID[VK_UUID_SIZE] = {0};
  PFN_vkGetPhysicalDeviceProperties2 getProperties2;
  GPUInstanceVk                     *instanceVk;
  GPUAdapterVk                      *adapterVk;

  if (!adapter || !outIdentity || !adapter->inst
      || !adapter->inst->_priv || !adapter->_priv) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  instanceVk     = adapter->inst->_priv;
  adapterVk      = adapter->_priv;
  getProperties2 = (PFN_vkGetPhysicalDeviceProperties2)
    vkGetInstanceProcAddr(instanceVk->inst,
                          "vkGetPhysicalDeviceProperties2");

  if (!getProperties2) {
    getProperties2 = (PFN_vkGetPhysicalDeviceProperties2)
      vkGetInstanceProcAddr(instanceVk->inst,
                            "vkGetPhysicalDeviceProperties2KHR");
  }

  if (!getProperties2) {
    return GPU_ERROR_UNSUPPORTED;
  }

  memset(&identity, 0, sizeof(identity));
  memset(&properties, 0, sizeof(properties));
  memset(outIdentity, 0, sizeof(*outIdentity));
  identity.sType   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
  properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  properties.pNext = &identity;
  getProperties2(adapterVk->physicalDevice, &properties);

  if (memcmp(identity.deviceUUID, zeroUUID, sizeof(zeroUUID)) != 0) {
    memcpy(outIdentity->deviceUUID,
           identity.deviceUUID,
           sizeof(outIdentity->deviceUUID));
    outIdentity->validFlags |= GPU_ADAPTER_IDENTITY_UUID_BIT;
  }

  if (identity.deviceLUIDValid) {
    _Static_assert(VK_LUID_SIZE == sizeof(outIdentity->luid),
                   "Vulkan LUID size changed");
    memcpy(&outIdentity->luid,
           identity.deviceLUID,
           sizeof(outIdentity->luid));
    outIdentity->luidNodeMask = identity.deviceNodeMask;
    outIdentity->validFlags  |= GPU_ADAPTER_IDENTITY_LUID_BIT;
  }

  return outIdentity->validFlags != 0u ? GPU_OK : GPU_ERROR_UNSUPPORTED;
}

GPU_HIDE
bool
vk_supportsFeature(const GPUAdapter * __restrict adapter, GPUFeature feature) {
  GPUAdapterVk *adapterVk;

  if (!adapter || !(adapterVk = adapter->_priv)) {
    return false;
  }

  switch (feature) {
    case GPU_FEATURE_MEMORYLESS_ATTACHMENTS:
      return adapterVk->memorylessAttachments;
    case GPU_FEATURE_SWAPCHAIN_SCALE:
      return vk_hasQueueCapability(adapterVk, VK_QUEUE_GRAPHICS_BIT);
    case GPU_FEATURE_FRAME_FEEDBACK:
      /* the display's time of a present: VK_GOOGLE_display_timing */
      return adapter->supportsDisplayTiming;
    case GPU_FEATURE_COMPUTE:
    /* tile kernels as compute dispatches, imageblocks as storage buffers (api/tile.c) */
    case GPU_FEATURE_TILE_SHADERS:
    case GPU_FEATURE_IMAGEBLOCKS:
      return vk_hasQueueCapability(adapterVk, VK_QUEUE_COMPUTE_BIT);
    case GPU_FEATURE_THREADED_UPLOADS:
      /* a pool per command buffer, every VkQueue call under its queue's submit lock */
      return true;
    case GPU_FEATURE_TIMESTAMPS:
      return vk_hasTimestampCapability(adapterVk);
    case GPU_FEATURE_PIPELINE_STATISTICS:
      return adapterVk->features.pipelineStatisticsQuery
             && (vk_hasQueueCapability(adapterVk, VK_QUEUE_GRAPHICS_BIT)
                 || vk_hasQueueCapability(adapterVk, VK_QUEUE_COMPUTE_BIT));
    case GPU_FEATURE_INDIRECT_DRAW:
      return vk_hasQueueCapability(adapterVk, VK_QUEUE_GRAPHICS_BIT);
    case GPU_FEATURE_MULTI_DRAW:
      return adapterVk->features.multiDrawIndirect
             && vk_hasQueueCapability(adapterVk, VK_QUEUE_GRAPHICS_BIT);
    case GPU_FEATURE_SUBGROUPS:
      return vk_hasSubgroupCapability(adapterVk);
    case GPU_FEATURE_SHADER_F16:
      return adapterVk->shaderFloat16;
    case GPU_FEATURE_DESCRIPTOR_INDEXING:
      return adapterVk->descriptorIndexing
             || adapterVk->boundedDescriptorIndexing;
    case GPU_FEATURE_BINDLESS:
      return adapterVk->bindless;
    case GPU_FEATURE_MESH_SHADER:
      return adapterVk->meshShader;
    case GPU_FEATURE_VARIABLE_RATE_SHADING:
      return adapterVk->vrsDrawRate || adapterVk->vrsAttachment;
    case GPU_FEATURE_RAY_QUERY:
      return adapterVk->rayQuery;
    case GPU_FEATURE_RAY_TRACING_PIPELINE:
      return adapterVk->rayTracingPipeline;
    case GPU_FEATURE_SHADER_REORDER:
      return adapterVk->shaderReorder;
    case GPU_FEATURE_MATRIX_VECTOR:
      return adapterVk->matrixVector;
    case GPU_FEATURE_EXECUTION_GRAPH:
      return adapterVk->executionGraph;
    case GPU_FEATURE_SUBGROUP_MATRIX:
      return adapterVk->subgroupMatrix;
    case GPU_FEATURE_ATOMIC64:
      return adapterVk->atomic64;
    case GPU_FEATURE_SHADER_SUBGROUP_CLOCK:
      return adapterVk->shaderSubgroupClock;
    case GPU_FEATURE_SHADER_DEVICE_CLOCK:
      return adapterVk->shaderDeviceClock;
    case GPU_FEATURE_COMPUTE_DERIVATIVES_QUADS:
      return adapterVk->computeDerivativeQuads;
    case GPU_FEATURE_COMPUTE_DERIVATIVES_LINEAR:
      return adapterVk->computeDerivativeLinear;
    case GPU_FEATURE_BUFFER_DEVICE_ADDRESS:
      return adapterVk->bufferDeviceAddress;
    case GPU_FEATURE_BUFFER_HOST_MEMORY_EXT:
      return adapterVk->hostMemoryImport;
    case GPU_FEATURE_TEXTURE_VIEW_MIN_LOD:
      return adapterVk->imageViewMinLod;
    case GPU_FEATURE_INDIRECT_MEMORY_COPY:
      return adapterVk->indirectMemoryCopy;
    case GPU_FEATURE_INDIRECT_MEMORY_TO_TEXTURE_COPY:
      return adapterVk->indirectMemoryToTextureCopy;
    case GPU_FEATURE_PLACED_RESOURCES:
      return true;
    case GPU_FEATURE_SPARSE_TEXTURES:
      return adapterVk->features.sparseBinding
             && (adapterVk->features.sparseResidencyImage2D
                 || adapterVk->features.sparseResidencyImage3D)
             && vk_hasQueueCapability(adapterVk,
                                      VK_QUEUE_SPARSE_BINDING_BIT);
    case GPU_FEATURE_SPARSE_BUFFERS:
      return adapterVk->features.sparseBinding
             && adapterVk->features.sparseResidencyBuffer
             && vk_hasQueueCapability(adapterVk,
                                      VK_QUEUE_SPARSE_BINDING_BIT);
    case GPU_FEATURE_SPARSE_EXPLICIT_PLACEMENT:
      return adapterVk->features.sparseBinding
             && (adapterVk->features.sparseResidencyBuffer
                 || adapterVk->features.sparseResidencyImage2D
                 || adapterVk->features.sparseResidencyImage3D)
             && vk_hasQueueCapability(adapterVk,
                                      VK_QUEUE_SPARSE_BINDING_BIT);
    default:
      return false;
  }
}

/* texel reads (USL_TEXEL_READS_ATOM) where they pay: Qualcomm's own compiler. A bound range a view can't hold
 * (too many texels, an offset off the views' alignment) runs that dispatch on the plain module (api/compute.c).
 * GPU_TEXEL_READS=0 turns them off; 1 forces them on any device (tests) */
static bool
vk__texelReads(const GPUAdapterVk *adapterVk) {
  const char *env;

  env = getenv("GPU_TEXEL_READS");

  if (env && (env[0] == '0' || env[0] == '1'))
    return env[0] == '1';

  return adapterVk->props.vendorID == 0x5143u && adapterVk->qualcommCompiler
         && adapterVk->props.limits.maxTexelBufferElements != 0u;
}

GPU_HIDE
GPUAdapter*
vk_getAvailableAdapters(GPUInstance *__restrict inst,
                        uint32_t                maxNumberOfItems) {
  GPUInstanceVk *instVk;
  GPUAdapter    *firstAdapter;
  GPUAdapter    *lastAdapter;
  GPUAdapter    *adapter;
  VkPhysicalDevice *physicalDevices;
  VkInstance instRaw;
  VkResult   err;
  uint32_t   i;
  uint32_t   gpuCount;

  firstAdapter = lastAdapter = NULL;
  instVk       = inst->_priv;
  instRaw      = instVk->inst;

  gpuCount = 0;
  err      = vkEnumeratePhysicalDevices(instRaw, &gpuCount, NULL);

  if (err != VK_SUCCESS || gpuCount == 0u) {
    return NULL;
  }

  if (!(physicalDevices = malloc(sizeof(VkPhysicalDevice) * gpuCount))) {
    return NULL;
  }

  err = vkEnumeratePhysicalDevices(instRaw,
                                   &gpuCount,
                                   physicalDevices);

  if (err != VK_SUCCESS && err != VK_INCOMPLETE) {
    free(physicalDevices);
    return NULL;
  }

  for (i = 0; i < gpuCount && i < maxNumberOfItems; i++) {
    adapter = vk_newAdapter(inst, physicalDevices[i]);

    if (!adapter) {
      continue;
    }

    if (lastAdapter) {
      lastAdapter->next = adapter;
    } else {
      firstAdapter = adapter;
    }

    lastAdapter = adapter;
  }

  free(physicalDevices);

  return firstAdapter;
}

GPU_HIDE
GPUAdapter*
vk_selectAdapter(GPUInstance *__restrict inst,
                 GPUAdapter  *__restrict adapters,
                 GPUPowerPreference      powerPreference) {
  GPUAdapter *adaptersByType[VK_PHYSICAL_DEVICE_TYPE_CPU + 1] = {0};
  GPUAdapter *priorityList[VK_PHYSICAL_DEVICE_TYPE_CPU + 1];
  GPUAdapter   *adapter;
  GPUAdapterVk *adapterVk;
  uint32_t i;

  GPU__UNUSED(inst);

  if (powerPreference == GPU_POWER_PREFERENCE_DEFAULT) {
    return adapters;
  }

  adapter   = adapters;
  adapterVk = NULL;

  while (adapter) {
    adapterVk = adapter->_priv;

    if (!adaptersByType[adapterVk->props.deviceType]) {
      adaptersByType[adapterVk->props.deviceType] = adapter;
    }

    adapter = adapter->next;
  }

  if (powerPreference == GPU_POWER_PREFERENCE_LOW_POWER) {
    priorityList[0] = adaptersByType[VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU];
    priorityList[1] = adaptersByType[VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU];
  } else {
    priorityList[0] = adaptersByType[VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU];
    priorityList[1] = adaptersByType[VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU];
  }

  priorityList[2] = adaptersByType[VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU];
  priorityList[3] = adaptersByType[VK_PHYSICAL_DEVICE_TYPE_CPU];
  priorityList[4] = adaptersByType[VK_PHYSICAL_DEVICE_TYPE_OTHER];

  for (i = 0;
       i < GPU_ARRAY_LEN(priorityList) && !(adapter = priorityList[i]);
       i++);

  if (!adapter) {
    goto err;
  }

  adapterVk = adapter->_priv;

#ifdef DEBUG
  fprintf(stderr, "Selected GPU: %s, type: %s\n",
          adapterVk->props.deviceName,
          vk__devicetype_string(adapterVk->props.deviceType));
#endif

  return adapter;

err:
  return NULL;
}

GPU_HIDE
void
vk_destroyAdapter(GPUAdapter * __restrict adapter) {
  GPUAdapterVk *adapterVk;

  if (!adapter) {
    return;
  }

  adapterVk = adapter->_priv;

  if (adapterVk) {
    free(adapterVk->queueFamilyProps);
    free(adapterVk);
  }

  free(adapter);
}

GPU_HIDE
GPUDevice*
vk_createDevice(GPUAdapter   *__restrict adapter,
                const GPUQueueCreateInfo queCI[],
                uint32_t                 nQueCI,
                uint64_t                 enabledFeatureMask) {
  const char                                         *deviceExtensions[64];
  VkPhysicalDeviceFeatures                            coreFeatures             = {0};
#ifdef VK_KHR_shader_float_controls2
  VkPhysicalDeviceShaderFloatControls2FeaturesKHR     floatControls2Features   = {0};
#endif
#ifdef VK_EXT_fragment_shader_interlock
  VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT  interlockFeatures        = {0};
#endif
#ifdef VK_KHR_shader_fma
  VkPhysicalDeviceShaderFmaFeaturesKHR                fmaFeatures              = {0};
#endif
#ifdef VK_KHR_shader_integer_dot_product
  VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR  integerDotFeatures       = {0};
#endif
  VkPhysicalDeviceDynamicRenderingFeaturesKHR         dynamicFeatures          = {0};
  VkPhysicalDeviceShaderFloat16Int8Features           float16Features          = {0};
  VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures subgroupTypeFeatures     = {0};
  VkPhysicalDevice16BitStorageFeatures                storage16Features        = {0};
  VkPhysicalDevice8BitStorageFeatures                 storage8Features         = {0};
  VkPhysicalDeviceVulkanMemoryModelFeatures           memoryModelFeatures      = {0};
  VkPhysicalDeviceShaderAtomicInt64Features           atomic64Features         = {0};
#ifdef VK_EXT_shader_atomic_float
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT        floatAtomicFeatures      = {0};
#endif
  VkPhysicalDeviceDescriptorIndexingFeatures          descriptorFeatures       = {0};
  VkPhysicalDeviceTimelineSemaphoreFeatures           timelineFeatures         = {0};
  VkPhysicalDeviceSynchronization2FeaturesKHR         sync2Features            = {0};
#if defined(VK_KHR_present_id) && defined(VK_KHR_present_wait)
  VkPhysicalDevicePresentIdFeaturesKHR                presentIdFeatures        = {0};
  VkPhysicalDevicePresentWaitFeaturesKHR              presentWaitFeatures      = {0};
#endif
  VkPhysicalDeviceBufferDeviceAddressFeatures         bufferAddressFeatures    = {0};
#ifdef VK_EXT_descriptor_buffer
  VkPhysicalDeviceDescriptorBufferFeaturesEXT         descriptorBufferFeatures = {0};
#endif
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
  VkPhysicalDeviceAccelerationStructureFeaturesKHR    accelerationFeatures     = {0};
  VkPhysicalDeviceRayQueryFeaturesKHR                 rayQueryFeatures         = {0};
#endif
#ifdef VK_KHR_ray_tracing_pipeline
  VkPhysicalDeviceRayTracingPipelineFeaturesKHR       rayPipelineFeatures      = {0};
#endif
#ifdef VK_EXT_ray_tracing_invocation_reorder
  VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT reorderFeatures       = {0};
#endif
#ifdef VK_NV_cooperative_vector
  VkPhysicalDeviceCooperativeVectorFeaturesNV         vectorFeatures           = {0};
#endif
#ifdef VK_EXT_mesh_shader
  VkPhysicalDeviceMeshShaderFeaturesEXT               meshFeatures             = {0};
#endif
#ifdef VK_KHR_fragment_shading_rate
  VkPhysicalDeviceFragmentShadingRateFeaturesKHR      vrsFeatures              = {0};
#endif
#ifdef VK_KHR_cooperative_matrix
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR        cooperativeFeatures      = {0};
#endif
#if defined(VK_KHR_pipeline_binary) || defined(VK_AMDX_shader_enqueue)
  VkPhysicalDeviceMaintenance5FeaturesKHR             maintenance5Features     = {0};
#endif
#ifdef VK_KHR_pipeline_binary
  VkPhysicalDevicePipelineBinaryFeaturesKHR           pipelineBinaryFeatures   = {0};
#endif
#ifdef VK_KHR_shader_clock
  VkPhysicalDeviceShaderClockFeaturesKHR              shaderClockFeatures      = {0};
#endif
#ifdef VK_KHR_compute_shader_derivatives
  VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR derivativeFeatures       = {0};
#endif
#ifdef VK_KHR_shader_untyped_pointers
  VkPhysicalDeviceShaderUntypedPointersFeaturesKHR    untypedPointerFeatures   = {0};
#endif
#ifdef VK_KHR_copy_memory_indirect
  VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR       indirectCopyFeatures     = {0};
#endif
#ifdef VK_AMDX_shader_enqueue
  VkPhysicalDeviceShaderEnqueueFeaturesAMDX           executionGraphFeatures   = {0};
#endif
#ifdef VK_EXT_image_view_min_lod
  VkPhysicalDeviceImageViewMinLodFeaturesEXT           minLodFeatures           = {0};
#endif
  VkDeviceCreateInfo deviceCI = {0};
  GPUDevice               *device;
  GPUDeviceVk             *deviceVk;
  GPUAdapterVk            *adapterVk;
  QueuePlanVk             *plans;
  QueuePlanVk             *plan;
  VkDeviceQueueCreateInfo *queues;
  float                   *queuePriorities;
  GPUQueue                *queue;
  VkResult result;
  uint32_t familyIndex;
  uint32_t deviceExtensionCount;
  uint32_t maxQueueCount;
  uint32_t planCount;
  uint32_t totalQueueCount;
  uint32_t queueInfoIndex;
  uint32_t planIndex;
  uint32_t sparseIndex;
  uint32_t priorityIndex;
  uint32_t nativeQueueIndex;
  uint32_t createdPlanIndex;
  uint32_t queueIndex;
  uint32_t cleanupIndex;
  uint32_t presentPlan;
  uint8_t  floatWidths;
  const char *presentEnv;
#if defined(VK_KHR_pipeline_binary) || defined(VK_AMDX_shader_enqueue)
  bool maintenance5Required;
#endif
  bool sparseQueue;

  device          = NULL;
  deviceVk        = NULL;
  plans           = NULL;
  queues          = NULL;
  queuePriorities = NULL;

  GPU__DEFINE_DEFAULT_QUEUES_IF_NEEDED(nQueCI, queCI);

  if (!adapter || !adapter->_priv || !queCI || nQueCI == 0u) {
    return NULL;
  }

  device   = calloc(1, sizeof(*device));
  deviceVk = calloc(1, sizeof(*deviceVk));
  plans    = calloc(nQueCI, sizeof(*plans));
  queues   = calloc(nQueCI, sizeof(*queues));

  if (!device || !deviceVk || !plans || !queues) {
    goto err;
  }
#if defined(_WIN32) || defined(WIN32)
  InitializeCriticalSection(&deviceVk->classicRenderLock);
  deviceVk->classicRenderLockInitialized = true;
  InitializeCriticalSection(&deviceVk->presentLock);
  deviceVk->presentLockInitialized = true;
#else
  if (pthread_mutex_init(&deviceVk->classicRenderLock, NULL) != 0) {
    goto err;
  }

  deviceVk->classicRenderLockInitialized = true;
  if (pthread_mutex_init(&deviceVk->presentLock, NULL) != 0) {
    goto err;
  }

  deviceVk->presentLockInitialized = true;
#endif
#if defined(_WIN32) || defined(WIN32)
  InitializeCriticalSection(&deviceVk->orphanLock);
  deviceVk->orphanLockInitialized = true;
#else
  if (pthread_mutex_init(&deviceVk->orphanLock, NULL) != 0) {
    goto err;
  }

  deviceVk->orphanLockInitialized = true;
#endif

  if (!vk_initRetire(deviceVk)) {
    goto err;
  }

  adapterVk = adapter->_priv;

  if (!adapterVk->negativeViewport) {
    goto err;
  }

  if ((enabledFeatureMask & (1ull << GPU_FEATURE_SHADER_F16)) != 0u
      && !adapterVk->shaderFloat16) {
    goto err;
  }

  if ((enabledFeatureMask & (1ull << GPU_FEATURE_ATOMIC64)) != 0u
      && !adapterVk->atomic64) {
    goto err;
  }

  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_SHADER_SUBGROUP_CLOCK)
      && !adapterVk->shaderSubgroupClock) {
    goto err;
  }

  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_SHADER_DEVICE_CLOCK)
      && !adapterVk->shaderDeviceClock) {
    goto err;
  }

  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_COMPUTE_DERIVATIVES_QUADS)
      && !adapterVk->computeDerivativeQuads) {
    goto err;
  }

  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_COMPUTE_DERIVATIVES_LINEAR)
      && !adapterVk->computeDerivativeLinear) {
    goto err;
  }

  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_BUFFER_DEVICE_ADDRESS)
      && !adapterVk->bufferDeviceAddress) {
    goto err;
  }

  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_INDIRECT_MEMORY_COPY)
      && !adapterVk->indirectMemoryCopy) {
    goto err;
  }

  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_INDIRECT_MEMORY_TO_TEXTURE_COPY) && !adapterVk->indirectMemoryToTextureCopy) {
    goto err;
  }

  if ((enabledFeatureMask & (1ull << GPU_FEATURE_DESCRIPTOR_INDEXING)) != 0u
      && !adapterVk->descriptorIndexing
      && !adapterVk->boundedDescriptorIndexing) {
    goto err;
  }

  if ((enabledFeatureMask & (1ull << GPU_FEATURE_BINDLESS)) != 0u
      && !adapterVk->bindless) {
    goto err;
  }

  if ((enabledFeatureMask & (1ull << GPU_FEATURE_MESH_SHADER)) != 0u
      && !adapterVk->meshShader) {
    goto err;
  }

  if ((enabledFeatureMask &
       (1ull << GPU_FEATURE_VARIABLE_RATE_SHADING)) != 0u
      && !adapterVk->vrsDrawRate && !adapterVk->vrsAttachment) {
    goto err;
  }

  if ((enabledFeatureMask & (1ull << GPU_FEATURE_RAY_QUERY)) != 0u
      && !adapterVk->rayQuery) {
    goto err;
  }

  if ((enabledFeatureMask &
       (1ull << GPU_FEATURE_RAY_TRACING_PIPELINE)) != 0u
      && !adapterVk->rayTracingPipeline) {
    goto err;
  }

  if (vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_EXECUTION_GRAPH)
      && !adapterVk->executionGraph) {
    goto err;
  }

  if ((enabledFeatureMask &
       (1ull << GPU_FEATURE_SUBGROUP_MATRIX)) != 0u
      && !adapterVk->subgroupMatrix) {
    goto err;
  }

  planCount       = 0u;
  maxQueueCount   = 0u;
  totalQueueCount = 0u;

  for (queueInfoIndex = 0; queueInfoIndex < nQueCI; queueInfoIndex++) {
    familyIndex = vk__findQueueFamily(adapterVk,
                                      queCI[queueInfoIndex].flags,
                                      queCI[queueInfoIndex].optionalFlags,
                                      queCI[queueInfoIndex].count,
                                      queueInfoIndex == 0u
                                      && (vk_featureEnabled(enabledFeatureMask,
                                                            GPU_FEATURE_SPARSE_TEXTURES)
                                          || vk_featureEnabled(enabledFeatureMask,
                                                               GPU_FEATURE_SPARSE_BUFFERS))
                                        ? VK_QUEUE_SPARSE_BINDING_BIT
                                        : 0u);

    if (familyIndex == UINT32_MAX) {
      goto err;
    }

    plan = vk__findQueuePlan(plans, planCount, familyIndex);

    if (!plan) {
      plan              = &plans[planCount++];
      plan->familyIndex = familyIndex;
    }

    plan->bits |= queCI[queueInfoIndex].flags;

    if (queCI[queueInfoIndex].count > plan->count) {
      plan->count = queCI[queueInfoIndex].count;
    }
  }

  for (planIndex = 0; planIndex < planCount; planIndex++) {
    if (plans[planIndex].count > maxQueueCount) {
      maxQueueCount = plans[planIndex].count;
    }

    totalQueueCount += plans[planIndex].count;
  }

  if (vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_SPARSE_TEXTURES)
      || vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_SPARSE_BUFFERS)) {
    sparseQueue = false;

    for (sparseIndex = 0u; sparseIndex < planCount; sparseIndex++) {
      if ((adapterVk->queueFamilyProps[plans[sparseIndex].familyIndex].queueFlags &
           VK_QUEUE_SPARSE_BINDING_BIT) != 0u) {
        sparseQueue = true;
        break;
      }
    }

    if (!sparseQueue) {
      goto err;
    }
  }

  /* swapchains present on a thread of their own (swapchain.c): on by default
   * where presenting blocks the caller (Android's queueBuffer); the graphics
   * family's next queue, where it has one, takes the presents */
  presentEnv              = getenv("GPU_VULKAN_PRESENT_THREAD");
#if defined(__ANDROID__)
  deviceVk->presentThread = !presentEnv || strcmp(presentEnv, "0") != 0;
#else
  deviceVk->presentThread = presentEnv && strcmp(presentEnv, "1") == 0;
#endif
  presentPlan = UINT32_MAX;
  if (deviceVk->presentThread) {
    for (planIndex = 0; planIndex < planCount; planIndex++) {
      if ((plans[planIndex].bits & VK_QUEUE_GRAPHICS_BIT)
          && adapterVk->queueFamilyProps[plans[planIndex].familyIndex].queueCount > plans[planIndex].count) {
        presentPlan = planIndex;
        break;
      }
    }
  }

  queuePriorities = calloc(maxQueueCount + 1u, sizeof(*queuePriorities));

  if (!queuePriorities || totalQueueCount == 0u) {
    goto err;
  }

  for (priorityIndex = 0; priorityIndex <= maxQueueCount; priorityIndex++) {
    queuePriorities[priorityIndex] = 1.0f;
  }

  for (nativeQueueIndex = 0; nativeQueueIndex < planCount; nativeQueueIndex++) {
    queues[nativeQueueIndex].sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queues[nativeQueueIndex].queueFamilyIndex = plans[nativeQueueIndex].familyIndex;
    queues[nativeQueueIndex].queueCount       = plans[nativeQueueIndex].count
                                                + (nativeQueueIndex == presentPlan ? 1u : 0u);
    queues[nativeQueueIndex].pQueuePriorities = queuePriorities;
  }

  deviceExtensionCount = vk_collectDeviceExtensions(adapterVk,
                                                    enabledFeatureMask,
                                                    deviceExtensions,
                                                    (uint32_t)GPU_ARRAY_LEN(deviceExtensions));

  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_PIPELINE_STATISTICS)) {
    coreFeatures.pipelineStatisticsQuery = adapterVk->features.pipelineStatisticsQuery;
  }

  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_DESCRIPTOR_INDEXING)
      || vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_BINDLESS)) {
    if (adapterVk->descriptorIndexing) {
      coreFeatures.shaderUniformBufferArrayDynamicIndexing =
        adapterVk->features.shaderUniformBufferArrayDynamicIndexing;
      coreFeatures.shaderSampledImageArrayDynamicIndexing  = adapterVk->features.shaderSampledImageArrayDynamicIndexing;
      coreFeatures.shaderStorageBufferArrayDynamicIndexing =
        adapterVk->features.shaderStorageBufferArrayDynamicIndexing;
      coreFeatures.shaderStorageImageArrayDynamicIndexing  = adapterVk->features.shaderStorageImageArrayDynamicIndexing;
    }
  }

  if (vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_MULTI_DRAW)) {
    coreFeatures.multiDrawIndirect = adapterVk->features.multiDrawIndirect;
  }

  if (vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_SPARSE_TEXTURES)) {
    coreFeatures.sparseBinding          = VK_TRUE;
    coreFeatures.sparseResidencyImage2D = adapterVk->features.sparseResidencyImage2D;
    coreFeatures.sparseResidencyImage3D = adapterVk->features.sparseResidencyImage3D;
  }

  if (vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_SPARSE_BUFFERS)) {
    coreFeatures.sparseBinding         = VK_TRUE;
    coreFeatures.sparseResidencyBuffer = VK_TRUE;
  }

  coreFeatures.independentBlend  = adapterVk->features.independentBlend;
  coreFeatures.shaderFloat64     = adapterVk->features.shaderFloat64;
  /* native 64-bit integers wherever the device has them: USL emulates them
   * in 32-bit words otherwise */
  coreFeatures.shaderInt64       = adapterVk->features.shaderInt64;

  /* storage writes from render stages, and storage images of every format SPIR-V names */
  coreFeatures.fragmentStoresAndAtomics          = adapterVk->features.fragmentStoresAndAtomics;
  coreFeatures.vertexPipelineStoresAndAtomics    = adapterVk->features.vertexPipelineStoresAndAtomics;
  coreFeatures.shaderStorageImageExtendedFormats = adapterVk->features.shaderStorageImageExtendedFormats;
  coreFeatures.imageCubeArray    = adapterVk->features.imageCubeArray;
  coreFeatures.samplerAnisotropy = adapterVk->features.samplerAnisotropy;
  coreFeatures.sampleRateShading = adapterVk->features.sampleRateShading;

  if ((enabledFeatureMask & (1ull << GPU_FEATURE_ATOMIC64)) != 0u
      || vk_featureEnabled(enabledFeatureMask,
                           GPU_FEATURE_SHADER_SUBGROUP_CLOCK)
      || vk_featureEnabled(enabledFeatureMask,
                           GPU_FEATURE_SHADER_DEVICE_CLOCK)) {
    coreFeatures.shaderInt64 = VK_TRUE;
  }

  /* native 16-bit integers wherever offered: USL emulates them otherwise */
  if (adapterVk->features.shaderInt16) {
    coreFeatures.shaderInt16 = VK_TRUE;
  }

  deviceCI.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceCI.pEnabledFeatures        = &coreFeatures;
  deviceCI.queueCreateInfoCount    = planCount;
  deviceCI.pQueueCreateInfos       = queues;
  deviceCI.enabledExtensionCount   = deviceExtensionCount;
  deviceCI.ppEnabledExtensionNames = deviceExtensions;

  if (adapterVk->dynamicRendering) {
    dynamicFeatures.sType            = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR;
    dynamicFeatures.dynamicRendering = VK_TRUE;
    deviceCI.pNext                   = &dynamicFeatures;
  }

#ifdef VK_EXT_image_view_min_lod
  if (vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_TEXTURE_VIEW_MIN_LOD)) {
    minLodFeatures.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
    minLodFeatures.pNext  = (void *)deviceCI.pNext;
    minLodFeatures.minLod = VK_TRUE;
    deviceCI.pNext        = &minLodFeatures;
  }
#endif

  /* native 8-bit integers wherever offered, as for 16-bit ones */
  if ((enabledFeatureMask & (1ull << GPU_FEATURE_SHADER_F16)) == 0u && adapterVk->shaderInt8) {
    float16Features.sType      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    float16Features.pNext      = (void *)deviceCI.pNext;
    float16Features.shaderInt8 = VK_TRUE;
    deviceCI.pNext             = &float16Features;
  }

  if ((enabledFeatureMask & (1ull << GPU_FEATURE_SHADER_F16)) != 0u) {
    float16Features.sType         = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    float16Features.pNext         = (void *)deviceCI.pNext;
    float16Features.shaderFloat16 = VK_TRUE;
    float16Features.shaderInt8    = adapterVk->shaderInt8;
    deviceCI.pNext                = &float16Features;
  }

  if (adapterVk->shaderSubgroupExtendedTypes) {
    subgroupTypeFeatures.sType                       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
    subgroupTypeFeatures.pNext                       = (void *)deviceCI.pNext;
    subgroupTypeFeatures.shaderSubgroupExtendedTypes = VK_TRUE;
    deviceCI.pNext                                   = &subgroupTypeFeatures;
  }

  /* 16-bit storage wherever offered: half and 16-bit integers in buffers,
   * uniform blocks (and the Uniform class's buffer blocks before SPIR-V
   * 1.3) and push constants, with 16-bit arithmetic or without it (USL
   * then computes in 32 bits and loads and stores the lanes) */
  if (adapterVk->storageBuffer16BitAccess
      || adapterVk->uniformAndStorageBuffer16BitAccess
      || adapterVk->storageInputOutput16
      || adapterVk->storagePushConstant16) {
    storage16Features.sType                              = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    storage16Features.pNext                              = (void *)deviceCI.pNext;
    storage16Features.storageBuffer16BitAccess           = adapterVk->storageBuffer16BitAccess;
    storage16Features.uniformAndStorageBuffer16BitAccess = adapterVk->uniformAndStorageBuffer16BitAccess;
    storage16Features.storageInputOutput16               = adapterVk->storageInputOutput16;
    storage16Features.storagePushConstant16              = adapterVk->storagePushConstant16;
    deviceCI.pNext                                       = &storage16Features;
  }

  if (adapterVk->storageBuffer8BitAccess
      || adapterVk->uniformAndStorageBuffer8BitAccess
      || adapterVk->storagePushConstant8) {
    storage8Features.sType                             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    storage8Features.pNext                             = (void *)deviceCI.pNext;
    storage8Features.storageBuffer8BitAccess           = adapterVk->storageBuffer8BitAccess;
    storage8Features.uniformAndStorageBuffer8BitAccess = adapterVk->uniformAndStorageBuffer8BitAccess;
    storage8Features.storagePushConstant8              = adapterVk->storagePushConstant8;
    deviceCI.pNext                                     = &storage8Features;
  }
#ifdef VK_EXT_shader_atomic_float
  if (adapterVk->floatAtomicAdd) {
    floatAtomicFeatures.sType                        = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
    floatAtomicFeatures.pNext                        = (void *)deviceCI.pNext;
    floatAtomicFeatures.shaderBufferFloat32AtomicAdd = (adapterVk->floatAtomicAdd & 1u) != 0u;
    floatAtomicFeatures.shaderSharedFloat32AtomicAdd = (adapterVk->floatAtomicAdd & 2u) != 0u;
    deviceCI.pNext                                   = &floatAtomicFeatures;
  }
#endif
  if ((enabledFeatureMask & (1ull << GPU_FEATURE_ATOMIC64)) != 0u) {
    atomic64Features.sType                    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
    atomic64Features.pNext                    = (void *)deviceCI.pNext;
    atomic64Features.shaderBufferInt64Atomics = VK_TRUE;
    deviceCI.pNext                            = &atomic64Features;
  }
#ifdef VK_KHR_shader_clock
  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_SHADER_SUBGROUP_CLOCK)
      || vk_featureEnabled(enabledFeatureMask,
                           GPU_FEATURE_SHADER_DEVICE_CLOCK)) {
    shaderClockFeatures.sType               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
    shaderClockFeatures.pNext               = (void *)deviceCI.pNext;
    shaderClockFeatures.shaderSubgroupClock = vk_featureEnabled(enabledFeatureMask,
                                                                GPU_FEATURE_SHADER_SUBGROUP_CLOCK);
    shaderClockFeatures.shaderDeviceClock   = vk_featureEnabled(enabledFeatureMask,
                                                                GPU_FEATURE_SHADER_DEVICE_CLOCK);
    deviceCI.pNext                          = &shaderClockFeatures;
  }
#endif
#ifdef VK_KHR_compute_shader_derivatives
  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_COMPUTE_DERIVATIVES_QUADS)
      || vk_featureEnabled(enabledFeatureMask,
                           GPU_FEATURE_COMPUTE_DERIVATIVES_LINEAR)) {
    derivativeFeatures.sType                        = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
    derivativeFeatures.pNext                        = (void *)deviceCI.pNext;
    derivativeFeatures.computeDerivativeGroupQuads  = vk_featureEnabled(enabledFeatureMask,
                                                                        GPU_FEATURE_COMPUTE_DERIVATIVES_QUADS);
    derivativeFeatures.computeDerivativeGroupLinear = vk_featureEnabled(enabledFeatureMask,
                                                                        GPU_FEATURE_COMPUTE_DERIVATIVES_LINEAR);
    deviceCI.pNext                                  = &derivativeFeatures;
  }
#endif
#ifdef VK_KHR_shader_fma
  if (adapterVk->shaderFma) {
    fmaFeatures.sType            = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR;
    fmaFeatures.pNext            = (void *)deviceCI.pNext;
    fmaFeatures.shaderFmaFloat16 = (adapterVk->shaderFma & 1u)
                                   && vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_SHADER_F16);
    fmaFeatures.shaderFmaFloat32 = (adapterVk->shaderFma & 2u) != 0u;
    fmaFeatures.shaderFmaFloat64 = (adapterVk->shaderFma & 4u) && coreFeatures.shaderFloat64;
    deviceCI.pNext               = &fmaFeatures;
  }
#endif
#ifdef VK_KHR_shader_integer_dot_product
  if (adapterVk->shaderIntegerDot) {
    integerDotFeatures.sType                   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
    integerDotFeatures.pNext                   = (void *)deviceCI.pNext;
    integerDotFeatures.shaderIntegerDotProduct = VK_TRUE;
    deviceCI.pNext                             = &integerDotFeatures;
  }
#endif
#ifdef VK_KHR_shader_float_controls2
  if (adapterVk->floatControls2) {
    floatControls2Features.sType                = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
    floatControls2Features.pNext                = (void *)deviceCI.pNext;
    floatControls2Features.shaderFloatControls2 = VK_TRUE;
    deviceCI.pNext                              = &floatControls2Features;
  }
#endif
#ifdef VK_EXT_fragment_shader_interlock
  if (adapterVk->rasterOrder) {
    interlockFeatures.sType                         = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT;
    interlockFeatures.pNext                         = (void *)deviceCI.pNext;
    interlockFeatures.fragmentShaderPixelInterlock  = VK_TRUE;
    interlockFeatures.fragmentShaderSampleInterlock = (adapterVk->rasterOrder & GPU_USL_RASTER_ORDER_SAMPLE) != 0u;
    deviceCI.pNext                                  = &interlockFeatures;
  }
#endif
#ifdef VK_KHR_shader_untyped_pointers
  if (adapterVk->shaderUntypedPointers) {
    untypedPointerFeatures.sType                 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR;
    untypedPointerFeatures.pNext                 = (void *)deviceCI.pNext;
    untypedPointerFeatures.shaderUntypedPointers = VK_TRUE;
    deviceCI.pNext                               = &untypedPointerFeatures;
  }
#endif
#ifdef VK_KHR_copy_memory_indirect
  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_INDIRECT_MEMORY_COPY)
      || vk_featureEnabled(enabledFeatureMask,
                           GPU_FEATURE_INDIRECT_MEMORY_TO_TEXTURE_COPY)) {
    indirectCopyFeatures.sType                     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_KHR;
    indirectCopyFeatures.pNext                     = (void *)deviceCI.pNext;
    indirectCopyFeatures.indirectMemoryCopy        = vk_featureEnabled(enabledFeatureMask,
                                                                       GPU_FEATURE_INDIRECT_MEMORY_COPY);
    indirectCopyFeatures.indirectMemoryToImageCopy = vk_featureEnabled(enabledFeatureMask,
                                                                       GPU_FEATURE_INDIRECT_MEMORY_TO_TEXTURE_COPY);
    deviceCI.pNext                                 = &indirectCopyFeatures;
  }
#endif
  if (adapterVk->descriptorIndexing
      && ((enabledFeatureMask &
        (1ull << GPU_FEATURE_DESCRIPTOR_INDEXING)) != 0u
          || (enabledFeatureMask & (1ull << GPU_FEATURE_BINDLESS)) != 0u)) {
    descriptorFeatures.sType                                      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    descriptorFeatures.pNext                                      = (void *)deviceCI.pNext;
    descriptorFeatures.shaderUniformBufferArrayNonUniformIndexing = VK_TRUE;
    descriptorFeatures.shaderSampledImageArrayNonUniformIndexing  = VK_TRUE;
    descriptorFeatures.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
    descriptorFeatures.shaderStorageImageArrayNonUniformIndexing  = VK_TRUE;

    if ((enabledFeatureMask & (1ull << GPU_FEATURE_BINDLESS)) != 0u) {
      descriptorFeatures.descriptorBindingPartiallyBound = VK_TRUE;
    }

    deviceCI.pNext = &descriptorFeatures;
  }

  if (adapterVk->timelineSemaphore) {
    timelineFeatures.sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    timelineFeatures.pNext             = (void *)deviceCI.pNext;
    timelineFeatures.timelineSemaphore = VK_TRUE;
    deviceCI.pNext                     = &timelineFeatures;
  }

  if (adapterVk->synchronization2) {
    sync2Features.sType            = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR;
    sync2Features.pNext            = (void *)deviceCI.pNext;
    sync2Features.synchronization2 = VK_TRUE;
    deviceCI.pNext                 = &sync2Features;
  }
#if defined(VK_KHR_present_id) && defined(VK_KHR_present_wait)
  if (adapterVk->presentWait) {
    presentIdFeatures.sType         = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR;
    presentIdFeatures.pNext         = (void *)deviceCI.pNext;
    presentIdFeatures.presentId     = VK_TRUE;
    presentWaitFeatures.sType       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR;
    presentWaitFeatures.pNext       = &presentIdFeatures;
    presentWaitFeatures.presentWait = VK_TRUE;
    deviceCI.pNext                  = &presentWaitFeatures;
  }
#endif
  if (adapterVk->descriptorBuffer
      || vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_RAY_QUERY)
      || vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_EXECUTION_GRAPH)
      || vk_featureEnabled(enabledFeatureMask,
                           GPU_FEATURE_BUFFER_DEVICE_ADDRESS)) {
    bufferAddressFeatures.sType               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    bufferAddressFeatures.pNext               = (void *)deviceCI.pNext;
    bufferAddressFeatures.bufferDeviceAddress = VK_TRUE;
    deviceCI.pNext                            = &bufferAddressFeatures;
  }
#ifdef VK_EXT_descriptor_buffer
  if (adapterVk->descriptorBuffer) {
    descriptorBufferFeatures.sType            = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT;
    descriptorBufferFeatures.pNext            = (void *)deviceCI.pNext;
    descriptorBufferFeatures.descriptorBuffer = VK_TRUE;
    deviceCI.pNext                            = &descriptorBufferFeatures;
  }
#endif
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
  if ((enabledFeatureMask & (1ull << GPU_FEATURE_RAY_QUERY)) != 0u) {
    accelerationFeatures.sType                 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    rayQueryFeatures.sType                     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    accelerationFeatures.pNext                 = (void *)deviceCI.pNext;
    accelerationFeatures.accelerationStructure = VK_TRUE;
    rayQueryFeatures.pNext                     = &accelerationFeatures;
    rayQueryFeatures.rayQuery                  = VK_TRUE;
    deviceCI.pNext                             = &rayQueryFeatures;
  }
#endif
#ifdef VK_KHR_ray_tracing_pipeline
  if ((enabledFeatureMask &
       (1ull << GPU_FEATURE_RAY_TRACING_PIPELINE)) != 0u) {
    rayPipelineFeatures.sType                        = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
    rayPipelineFeatures.pNext                        = (void *)deviceCI.pNext;
    rayPipelineFeatures.rayTracingPipeline           = VK_TRUE;
    rayPipelineFeatures.rayTraversalPrimitiveCulling = adapterVk->rayCulling;
    deviceCI.pNext                                   = &rayPipelineFeatures;
  }
#endif
#ifdef VK_EXT_ray_tracing_invocation_reorder
  if (vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_RAY_TRACING_PIPELINE) && adapterVk->hitObjects) {
    reorderFeatures.sType                       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT;
    reorderFeatures.pNext                       = (void *)deviceCI.pNext;
    reorderFeatures.rayTracingInvocationReorder = VK_TRUE;
    deviceCI.pNext                              = &reorderFeatures;
  }
#endif
#ifdef VK_EXT_mesh_shader
  if ((enabledFeatureMask & (1ull << GPU_FEATURE_MESH_SHADER)) != 0u) {
    meshFeatures.sType      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
    meshFeatures.pNext      = (void *)deviceCI.pNext;
    meshFeatures.meshShader = VK_TRUE;
    meshFeatures.taskShader = adapterVk->taskShader;
    deviceCI.pNext          = &meshFeatures;
  }
#endif
#ifdef VK_KHR_fragment_shading_rate
  if ((enabledFeatureMask &
       (1ull << GPU_FEATURE_VARIABLE_RATE_SHADING)) != 0u) {
    vrsFeatures.sType                         = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR;
    vrsFeatures.pNext                         = (void *)deviceCI.pNext;
    vrsFeatures.pipelineFragmentShadingRate   = adapterVk->vrsDrawRate;
    vrsFeatures.attachmentFragmentShadingRate = adapterVk->vrsAttachment;
    deviceCI.pNext                            = &vrsFeatures;
  }
#endif
  if (vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_SUBGROUP_MATRIX) || adapterVk->matrixVector) {
    memoryModelFeatures.sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    memoryModelFeatures.pNext             = (void *)deviceCI.pNext;
    memoryModelFeatures.vulkanMemoryModel = VK_TRUE;
    deviceCI.pNext                        = &memoryModelFeatures;
  }
#ifdef VK_NV_cooperative_vector
  if (adapterVk->matrixVector) {
    vectorFeatures.sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV;
    vectorFeatures.pNext             = (void *)deviceCI.pNext;
    vectorFeatures.cooperativeVector = VK_TRUE;
    deviceCI.pNext                   = &vectorFeatures;
  }
#endif
#ifdef VK_KHR_cooperative_matrix
  if ((enabledFeatureMask &
       (1ull << GPU_FEATURE_SUBGROUP_MATRIX)) != 0u) {
    cooperativeFeatures.sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    cooperativeFeatures.pNext             = (void *)deviceCI.pNext;
    cooperativeFeatures.cooperativeMatrix = VK_TRUE;
    deviceCI.pNext                        = &cooperativeFeatures;
  }
#endif
#if defined(VK_KHR_pipeline_binary) || defined(VK_AMDX_shader_enqueue)
  maintenance5Required = false;
#ifdef VK_KHR_pipeline_binary
  maintenance5Required = adapterVk->pipelineBinary;
#endif
#ifdef VK_AMDX_shader_enqueue
  maintenance5Required = maintenance5Required
                         || vk_featureEnabled(enabledFeatureMask,
                                              GPU_FEATURE_EXECUTION_GRAPH);
#endif
  if (maintenance5Required) {
    maintenance5Features.sType        = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
    maintenance5Features.pNext        = (void *)deviceCI.pNext;
    maintenance5Features.maintenance5 = VK_TRUE;
    deviceCI.pNext                    = &maintenance5Features;
  }
#endif
#ifdef VK_KHR_pipeline_binary
  if (adapterVk->pipelineBinary) {
    pipelineBinaryFeatures.sType            = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR;
    pipelineBinaryFeatures.pNext            = (void *)deviceCI.pNext;
    pipelineBinaryFeatures.pipelineBinaries = VK_TRUE;
    deviceCI.pNext                          = &pipelineBinaryFeatures;
  }
#endif
#ifdef VK_AMDX_shader_enqueue
  if (vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_EXECUTION_GRAPH)) {
    executionGraphFeatures.sType         = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ENQUEUE_FEATURES_AMDX;
    executionGraphFeatures.pNext         = (void *)deviceCI.pNext;
    executionGraphFeatures.shaderEnqueue = VK_TRUE;
    deviceCI.pNext                       = &executionGraphFeatures;
  }
#endif

#if defined(__APPLE__)
  /* from the device on, the app's background is followed (vk_gpuRefused) */
  appleWatchGPUAccess();
#endif
  result = vkCreateDevice(adapterVk->physicalDevice,
                          &deviceCI,
                          NULL,
                          &deviceVk->device);

  if (result != VK_SUCCESS) {
#ifdef DEBUG
    fprintf(stderr, "vkCreateDevice failed: %d\n", result);
#endif
    goto err;
  }

  if (presentPlan != UINT32_MAX) {
    vkGetDeviceQueue(deviceVk->device, plans[presentPlan].familyIndex,
                     plans[presentPlan].count, &deviceVk->presentQueue);
  }

  if (adapter->supportsDisplayTiming) {
    deviceVk->getPastTiming = (PFN_vkGetPastPresentationTimingGOOGLE)
      vkGetDeviceProcAddr(deviceVk->device, "vkGetPastPresentationTimingGOOGLE");
  }

  deviceVk->maxDrawIndirectCount = adapterVk->props.limits.maxDrawIndirectCount;
  deviceVk->colorSampleCounts    = adapterVk->props.limits.framebufferColorSampleCounts;
  deviceVk->depthSampleCounts    = adapterVk->props.limits.framebufferDepthSampleCounts;
  deviceVk->multiDrawIndirect    = coreFeatures.multiDrawIndirect;
  deviceVk->independentBlend     = coreFeatures.independentBlend;
  deviceVk->timelineSemaphore    = adapterVk->timelineSemaphore;
  /* not on a portability subset, layered on another API: there a timestamp
   * is a counter sample of its own, several microseconds a command */
  deviceVk->endMarks             = !adapterVk->portabilitySubset;
#if defined(_WIN32) || defined(WIN32)
  if (adapterVk->externalInterop) {
    deviceVk->getMemoryHandle       = (PFN_vkGetMemoryWin32HandleKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                         "vkGetMemoryWin32HandleKHR");
    deviceVk->getSemaphoreHandle    = (PFN_vkGetSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                            "vkGetSemaphoreWin32HandleKHR");
    deviceVk->importSemaphoreHandle = (PFN_vkImportSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                               "vkImportSemaphoreWin32HandleKHR");
    deviceVk->externalInterop       = deviceVk->getMemoryHandle
                                && deviceVk->getSemaphoreHandle
                                && deviceVk->importSemaphoreHandle;
  }
#elif defined(__linux__) || defined(__ANDROID__)
  if (adapterVk->externalInterop) {
    deviceVk->getMemoryHandle       = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                "vkGetMemoryFdKHR");
    deviceVk->getSemaphoreHandle    = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                   "vkGetSemaphoreFdKHR");
    deviceVk->importSemaphoreHandle = (PFN_vkImportSemaphoreFdKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                      "vkImportSemaphoreFdKHR");
    deviceVk->externalInterop       = deviceVk->getMemoryHandle
                                && deviceVk->getSemaphoreHandle
                                && deviceVk->importSemaphoreHandle;
  }
#endif
  device->uslFloatPreserve  = adapterVk->signedZeroInfNanPreserve;
  floatWidths               = 2u | (adapterVk->shaderFloat16 ? 1u : 0u) | (adapterVk->features.shaderFloat64 ? 4u : 0u);
  device->uslDenormPreserve = vk_floatModeWidths(adapterVk->denormPreserve, adapterVk->denormIndependence, floatWidths);
  device->uslRoundingRTE    = vk_floatModeWidths(adapterVk->roundingRTE, adapterVk->roundingIndependence, floatWidths);
  device->uslFloatControls2 = adapterVk->floatControls2;
  device->uslRasterOrder    = adapterVk->rasterOrder;
  device->uslStorageF16     = storage16Features.storageBuffer16BitAccess == VK_TRUE;
  device->uslIOF16          = storage16Features.storageInputOutput16 == VK_TRUE;
  device->uslNarrowStorage  = (storage16Features.uniformAndStorageBuffer16BitAccess ? GPU_USL_NARROW_UNIFORM16 : 0u)
                            | (storage16Features.storagePushConstant16 ? GPU_USL_NARROW_PUSH16 : 0u)
                            | (storage8Features.storageBuffer8BitAccess ? GPU_USL_NARROW_STORAGE8 : 0u)
                            | (storage8Features.uniformAndStorageBuffer8BitAccess ? GPU_USL_NARROW_UNIFORM8 : 0u)
                            | (storage8Features.storagePushConstant8 ? GPU_USL_NARROW_PUSH8 : 0u);
  /* core since 1.1: nothing to enable */
  device->uslSubgroupOps    = (adapterVk->subgroupStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0u ? 0u
                            : ((adapterVk->subgroupOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) ? GPU_USL_SUBGROUP_BALLOT : 0u)
                            | ((adapterVk->subgroupOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) ? GPU_USL_SUBGROUP_SHUFFLE : 0u);
  device->uslIntegerDot     = adapterVk->shaderIntegerDot;
  device->uslHitObjects     = adapterVk->hitObjects
                              && vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_RAY_TRACING_PIPELINE);
  device->uslMatrixVector   = adapterVk->matrixVector;
  device->uslNoSubgroupHalves = !adapterVk->shaderSubgroupExtendedTypes;
  device->uslHalfRoundtrip  = uslVulkanHalfRoundtrip(adapterVk->props.vendorID,
                                                     adapterVk->props.deviceID,
                                                     adapterVk->props.driverVersion);
  device->uslQualcommCompiler = adapterVk->qualcommCompiler;
  device->uslTexelReads       = vk__texelReads(adapterVk);
  device->uslTexelMaxElements = adapterVk->props.limits.maxTexelBufferElements;
  device->uslTexelAlignment   = (uint32_t)adapterVk->props.limits.minTexelBufferOffsetAlignment;
  device->uslWide64           = (coreFeatures.shaderInt64 ? GPU_USL_WIDE_INT64 : 0u)
                              | (coreFeatures.shaderFloat64 ? GPU_USL_WIDE_F64 : 0u);
  device->uslNarrowInt        = (coreFeatures.shaderInt16 ? GPU_USL_INT16 : 0u)
                              | (float16Features.shaderInt8 ? GPU_USL_INT8 : 0u);
  device->uslPortabilitySubset = adapterVk->portabilitySubset;
#ifdef VK_EXT_shader_atomic_float
  device->uslFloatAtomicAdd = (floatAtomicFeatures.shaderBufferFloat32AtomicAdd ? 1u : 0u) |
                            (floatAtomicFeatures.shaderSharedFloat32AtomicAdd ? 2u : 0u);
#endif
#ifdef VK_KHR_shader_fma
  device->uslFma = (fmaFeatures.shaderFmaFloat16 ? 1u : 0u) |
                   (fmaFeatures.shaderFmaFloat32 ? 2u : 0u) |
                   (fmaFeatures.shaderFmaFloat64 ? 4u : 0u);
#endif
#ifdef VK_KHR_shader_untyped_pointers
  deviceVk->shaderUntypedPointers = adapterVk->shaderUntypedPointers;
  device->uslUntypedPointers      = deviceVk->shaderUntypedPointers;
#endif
#ifdef VK_EXT_external_memory_host
  if (adapterVk->hostMemoryImport && vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_BUFFER_HOST_MEMORY_EXT)) {
    deviceVk->getMemoryHostPointerProperties = (PFN_vkGetMemoryHostPointerPropertiesEXT)
      vkGetDeviceProcAddr(deviceVk->device, "vkGetMemoryHostPointerPropertiesEXT");
    deviceVk->hostPointerAlignment = adapterVk->hostPointerAlignment;
  }
#endif
#if defined(VK_KHR_present_id) && defined(VK_KHR_present_wait)
  if (adapterVk->presentWait) {
    deviceVk->waitForPresent = (PFN_vkWaitForPresentKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                            "vkWaitForPresentKHR");
    deviceVk->presentWait    = deviceVk->waitForPresent != NULL;
  }
#endif
  if (adapterVk->bufferDeviceAddress
      && (adapterVk->descriptorBuffer
          || vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_RAY_QUERY)
          || vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_EXECUTION_GRAPH)
          || vk_featureEnabled(enabledFeatureMask,
                               GPU_FEATURE_BUFFER_DEVICE_ADDRESS))) {
    deviceVk->getBufferDeviceAddress = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(deviceVk->device,
                                                                                         "vkGetBufferDeviceAddress");

    if (!deviceVk->getBufferDeviceAddress) {
      deviceVk->getBufferDeviceAddress = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(deviceVk->device,
                                                                                           "vkGetBufferDeviceAddressKHR");
    }

    if (!deviceVk->getBufferDeviceAddress) {
      goto err;
    }

    deviceVk->bufferDeviceAddress = true;
  }
#ifdef VK_AMDX_shader_enqueue
  if (vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_EXECUTION_GRAPH)) {
    deviceVk->createExecutionGraphPipelines        =
      (PFN_vkCreateExecutionGraphPipelinesAMDX)vkGetDeviceProcAddr(deviceVk->device,
                                                                   "vkCreateExecutionGraphPipelinesAMDX");
    deviceVk->getExecutionGraphPipelineScratchSize =
      (PFN_vkGetExecutionGraphPipelineScratchSizeAMDX)vkGetDeviceProcAddr(deviceVk->device,
                                                                          "vkGetExecutionGraphPipelineScratchSizeAMDX");
    deviceVk->getExecutionGraphPipelineNodeIndex   =
      (PFN_vkGetExecutionGraphPipelineNodeIndexAMDX)vkGetDeviceProcAddr(deviceVk->device,
                                                                        "vkGetExecutionGraphPipelineNodeIndexAMDX");
    deviceVk->initializeGraphScratchMemory         =
      (PFN_vkCmdInitializeGraphScratchMemoryAMDX)vkGetDeviceProcAddr(deviceVk->device,
                                                                     "vkCmdInitializeGraphScratchMemoryAMDX");
    deviceVk->dispatchGraph                        = (PFN_vkCmdDispatchGraphAMDX)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                     "vkCmdDispatchGraphAMDX");
    deviceVk->dispatchGraphIndirect                = (PFN_vkCmdDispatchGraphIndirectAMDX)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                             "vkCmdDispatchGraphIndirectAMDX");

    if (!deviceVk->createExecutionGraphPipelines
        || !deviceVk->getExecutionGraphPipelineScratchSize
        || !deviceVk->getExecutionGraphPipelineNodeIndex
        || !deviceVk->initializeGraphScratchMemory
        || !deviceVk->dispatchGraph || !deviceVk->dispatchGraphIndirect
        || !deviceVk->getBufferDeviceAddress) {
      goto err;
    }

    deviceVk->executionGraphDispatchAddressAlignment = adapterVk->executionGraphDispatchAddressAlignment;
    deviceVk->executionGraph                         = true;
  }
#endif
#ifdef VK_KHR_copy_memory_indirect
  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_INDIRECT_MEMORY_COPY)) {
    deviceVk->copyMemoryIndirect = (PFN_vkCmdCopyMemoryIndirectKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                       "vkCmdCopyMemoryIndirectKHR");

    if (!deviceVk->copyMemoryIndirect) {
      goto err;
    }

    deviceVk->indirectMemoryCopy = true;
  }

  if (vk_featureEnabled(enabledFeatureMask,
                        GPU_FEATURE_INDIRECT_MEMORY_TO_TEXTURE_COPY)) {
    deviceVk->copyMemoryToImageIndirect = (PFN_vkCmdCopyMemoryToImageIndirectKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                     "vkCmdCopyMemoryToImageIndirectKHR");

    if (!deviceVk->copyMemoryToImageIndirect) {
      goto err;
    }

    deviceVk->indirectMemoryToTextureCopy = true;
  }
#endif
#ifdef VK_EXT_descriptor_buffer
  if (adapterVk->descriptorBuffer) {
    deviceVk->getDescriptorSetLayoutSize          = (PFN_vkGetDescriptorSetLayoutSizeEXT)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                             "vkGetDescriptorSetLayoutSizeEXT");
    deviceVk->getDescriptorSetLayoutBindingOffset =
      (PFN_vkGetDescriptorSetLayoutBindingOffsetEXT)vkGetDeviceProcAddr(deviceVk->device,
                                                                        "vkGetDescriptorSetLayoutBindingOffsetEXT");
    deviceVk->getDescriptor                       = (PFN_vkGetDescriptorEXT)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                "vkGetDescriptorEXT");
    deviceVk->bindDescriptorBuffers               = (PFN_vkCmdBindDescriptorBuffersEXT)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                           "vkCmdBindDescriptorBuffersEXT");
    deviceVk->setDescriptorBufferOffsets          = (PFN_vkCmdSetDescriptorBufferOffsetsEXT)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                                "vkCmdSetDescriptorBufferOffsetsEXT");

    if (deviceVk->getDescriptorSetLayoutSize
        && deviceVk->getDescriptorSetLayoutBindingOffset
        && deviceVk->getDescriptor && deviceVk->bindDescriptorBuffers
        && deviceVk->setDescriptorBufferOffsets
        && vk_hasHostVisibleDescriptorBufferMemory(adapterVk->physicalDevice,
                                                   deviceVk->device)) {
      deviceVk->descriptorBufferProperties = adapterVk->descriptorBufferProperties;
      deviceVk->descriptorBuffer           = true;
    }
  }
#endif
#ifdef VK_KHR_pipeline_binary
  if (adapterVk->pipelineBinary) {
    deviceVk->createPipelineBinaries      = (PFN_vkCreatePipelineBinariesKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                 "vkCreatePipelineBinariesKHR");
    deviceVk->destroyPipelineBinary       = (PFN_vkDestroyPipelineBinaryKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                "vkDestroyPipelineBinaryKHR");
    deviceVk->getPipelineKey              = (PFN_vkGetPipelineKeyKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                         "vkGetPipelineKeyKHR");
    deviceVk->getPipelineBinaryData       = (PFN_vkGetPipelineBinaryDataKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                "vkGetPipelineBinaryDataKHR");
    deviceVk->releaseCapturedPipelineData = (PFN_vkReleaseCapturedPipelineDataKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                      "vkReleaseCapturedPipelineDataKHR");

    if (deviceVk->createPipelineBinaries
        && deviceVk->destroyPipelineBinary && deviceVk->getPipelineKey
        && deviceVk->getPipelineBinaryData
        && deviceVk->releaseCapturedPipelineData) {
      deviceVk->pipelineBinary                     = true;
      deviceVk->pipelineBinaryInternalCache        = adapterVk->pipelineBinaryInternalCache;
      deviceVk->pipelineBinaryPrefersInternalCache = adapterVk->pipelineBinaryPrefersInternalCache;
    }
  }
#endif
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
  if ((enabledFeatureMask & (1ull << GPU_FEATURE_RAY_QUERY)) != 0u) {
    deviceVk->createAccelerationStructure        = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                             "vkCreateAccelerationStructureKHR");
    deviceVk->destroyAccelerationStructure       =
      (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                 "vkDestroyAccelerationStructureKHR");
    deviceVk->getAccelerationStructureBuildSizes =
      (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                       "vkGetAccelerationStructureBuildSizesKHR");
    deviceVk->buildAccelerationStructures        =
      (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                   "vkCmdBuildAccelerationStructuresKHR");
    deviceVk->getAccelerationStructureAddress    =
      (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                          "vkGetAccelerationStructureDeviceAddressKHR");

    if (!deviceVk->createAccelerationStructure
        || !deviceVk->destroyAccelerationStructure
        || !deviceVk->getAccelerationStructureBuildSizes
        || !deviceVk->buildAccelerationStructures
        || !deviceVk->getAccelerationStructureAddress) {
      goto err;
    }

    deviceVk->accelerationStructureScratchAlignment = adapterVk->accelerationStructureScratchAlignment;
    deviceVk->rayQuery                              = true;
  }
#endif
#ifdef VK_KHR_ray_tracing_pipeline
  if ((enabledFeatureMask &
       (1ull << GPU_FEATURE_RAY_TRACING_PIPELINE)) != 0u) {
    deviceVk->createRayTracingPipelines       = (PFN_vkCreateRayTracingPipelinesKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                        "vkCreateRayTracingPipelinesKHR");
    deviceVk->getRayTracingShaderGroupHandles =
      (PFN_vkGetRayTracingShaderGroupHandlesKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                    "vkGetRayTracingShaderGroupHandlesKHR");
    deviceVk->traceRays                       = (PFN_vkCmdTraceRaysKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                           "vkCmdTraceRaysKHR");

    if (!deviceVk->createRayTracingPipelines
        || !deviceVk->getRayTracingShaderGroupHandles
        || !deviceVk->traceRays) {
      goto err;
    }

    deviceVk->rayTracingShaderGroupHandleSize      = adapterVk->rayTracingShaderGroupHandleSize;
    deviceVk->rayTracingShaderGroupHandleAlignment = adapterVk->rayTracingShaderGroupHandleAlignment;
    deviceVk->rayTracingShaderGroupBaseAlignment   = adapterVk->rayTracingShaderGroupBaseAlignment;
    device->rayTracingLimits.maxDispatchCount      = adapterVk->rayTracingMaxDispatchCount;
    memcpy(device->rayTracingLimits.maxDispatchSize,
           adapterVk->rayTracingMaxDispatchSize,
           sizeof(device->rayTracingLimits.maxDispatchSize));
    device->rayTracingLimits.maxRecursionDepth        = adapterVk->rayTracingMaxRecursionDepth;
    device->rayTracingLimits.maxHitAttributeSizeBytes = adapterVk->rayTracingMaxHitAttributeSizeBytes;
    deviceVk->rayTracingPipeline                      = true;
  }
#endif
#ifdef VK_KHR_fragment_shading_rate
  if ((enabledFeatureMask &
       (1ull << GPU_FEATURE_VARIABLE_RATE_SHADING)) != 0u) {
    if (adapterVk->vrsDrawRate) {
      deviceVk->setFragmentShadingRate = (PFN_vkCmdSetFragmentShadingRateKHR)vkGetDeviceProcAddr(deviceVk->device,
                                                                                                 "vkCmdSetFragmentShadingRateKHR");

      if (!deviceVk->setFragmentShadingRate) {
        goto err;
      }
    }

    deviceVk->minVRSTexelSize        = adapterVk->minVRSTexelSize;
    deviceVk->maxVRSTexelSize        = adapterVk->maxVRSTexelSize;
    deviceVk->maxVRSTexelAspectRatio = adapterVk->maxVRSTexelAspectRatio;
    deviceVk->vrsDrawRate            = adapterVk->vrsDrawRate;
    deviceVk->vrsAttachment          = adapterVk->vrsAttachment;
  }
#endif
#ifdef VK_EXT_mesh_shader
  if ((enabledFeatureMask & (1ull << GPU_FEATURE_MESH_SHADER)) != 0u) {
    deviceVk->drawMeshTasks = (PFN_vkCmdDrawMeshTasksEXT)
      vkGetDeviceProcAddr(deviceVk->device, "vkCmdDrawMeshTasksEXT");

    if (!deviceVk->drawMeshTasks) {
      goto err;
    }

    deviceVk->meshShader = true;
    deviceVk->taskShader = adapterVk->taskShader;
    device->meshLimits   = adapterVk->meshLimits;
  }
#endif
  if (adapterVk->synchronization2) {
    deviceVk->pipelineBarrier2 = (PFN_vkCmdPipelineBarrier2KHR)
      vkGetDeviceProcAddr(deviceVk->device, "vkCmdPipelineBarrier2");

    if (!deviceVk->pipelineBarrier2) {
      deviceVk->pipelineBarrier2 = (PFN_vkCmdPipelineBarrier2KHR)
        vkGetDeviceProcAddr(deviceVk->device, "vkCmdPipelineBarrier2KHR");
    }

    deviceVk->synchronization2 = deviceVk->pipelineBarrier2 != NULL;
  }

  if (adapterVk->dynamicRendering) {
    deviceVk->beginRendering = (PFN_vkCmdBeginRenderingKHR)
      vkGetDeviceProcAddr(deviceVk->device, "vkCmdBeginRendering");
    deviceVk->endRendering   = (PFN_vkCmdEndRenderingKHR)
      vkGetDeviceProcAddr(deviceVk->device, "vkCmdEndRendering");

    if (!deviceVk->beginRendering || !deviceVk->endRendering) {
      deviceVk->beginRendering = (PFN_vkCmdBeginRenderingKHR)
        vkGetDeviceProcAddr(deviceVk->device, "vkCmdBeginRenderingKHR");
      deviceVk->endRendering   = (PFN_vkCmdEndRenderingKHR)
        vkGetDeviceProcAddr(deviceVk->device, "vkCmdEndRenderingKHR");
    }

    if (!deviceVk->beginRendering || !deviceVk->endRendering) {
      goto err;
    }

    deviceVk->dynamicRendering = true;
  }

  device->_priv                        = deviceVk;
  device->inst                         = adapter->inst;
  device->adapter                      = adapter;
  device->uslTargetProfile             = vk_uslTargetProfile(adapter);
  device->uslBoundedDescriptorIndexing = vk_featureEnabled(enabledFeatureMask, GPU_FEATURE_DESCRIPTOR_INDEXING)
                                         && !adapterVk->descriptorIndexing;

  if (device->uslTargetProfile == 0u) {
    goto err;
  }

  vk_initResourcePool(deviceVk);
  vk_warmResourcePool(device);

  if (!(deviceVk->createdQueues = calloc(totalQueueCount,
                                         sizeof(*deviceVk->createdQueues)))) {
    goto err;
  }

  for (createdPlanIndex = 0; createdPlanIndex < planCount; createdPlanIndex++) {
    for (queueIndex = 0; queueIndex < plans[createdPlanIndex].count; queueIndex++) {
      if (!(queue = vk_createCommandQueue(device,
                                          plans[createdPlanIndex].familyIndex,
                                          queueIndex,
                                          plans[createdPlanIndex].bits))) {
        goto err;
      }

      deviceVk->createdQueues[deviceVk->nCreatedQueues++] = queue;
      device->queueFamilies |= queue->bits;
    }
  }

  free(queuePriorities);
  free(queues);
  free(plans);

  return device;
err:
  free(queuePriorities);
  free(queues);
  free(plans);

  if (deviceVk) {
    if (deviceVk->device && !vk_gpuRefused()) {
      vkDeviceWaitIdle(deviceVk->device);
    }

    vk_finishRetire(deviceVk);
    vk_destroyOrphanLayouts(deviceVk);

    if (deviceVk->createdQueues) {
      for (cleanupIndex = 0; cleanupIndex < deviceVk->nCreatedQueues; cleanupIndex++) {
        vk_destroyCommandQueue(deviceVk->createdQueues[cleanupIndex]);
      }
    }

    free(deviceVk->createdQueues);

    if (deviceVk->device) {
      vk_destroyClassicRenderTargets(deviceVk);
      vk_destroyResourcePool(deviceVk);
      vkDestroyDevice(deviceVk->device, NULL);
    }

    if (deviceVk->classicRenderLockInitialized) {
#if defined(_WIN32) || defined(WIN32)
      DeleteCriticalSection(&deviceVk->classicRenderLock);
#else
      pthread_mutex_destroy(&deviceVk->classicRenderLock);
#endif
    }

    if (deviceVk->presentLockInitialized) {
#if defined(_WIN32) || defined(WIN32)
      DeleteCriticalSection(&deviceVk->presentLock);
#else
      pthread_mutex_destroy(&deviceVk->presentLock);
#endif
    }

    if (deviceVk->orphanLockInitialized) {
#if defined(_WIN32) || defined(WIN32)
      DeleteCriticalSection(&deviceVk->orphanLock);
#else
      pthread_mutex_destroy(&deviceVk->orphanLock);
#endif
    }

    vk_destroyRetire(deviceVk);
    free(deviceVk);
  }

  free(device);

  return NULL;
}

GPU_HIDE
void
vk_destroyDevice(GPUDevice * __restrict device) {
  GPUDeviceVk *deviceVk;
  uint32_t i;

  if (!device) {
    return;
  }

  deviceVk = device->_priv;

  /* a queue lost to the hang limit abandoned work that may never end, and
   * Vulkan can't destroy what a device's work may still use (its idle wait
   * would wait for good): such a device is let go, its queues' threads
   * stopped, its Vulkan objects and its instance left to the process, as
   * Metal leaves abandoned work to Metal */
  for (i = 0u; deviceVk && i < deviceVk->nCreatedQueues; i++) {
    if (vk_queueLostToHang(deviceVk->createdQueues[i]))
      break;
  }

  if (deviceVk && i < deviceVk->nCreatedQueues) {
    for (i = 0u; i < deviceVk->nCreatedQueues; i++)
      vk_letQueueGo(deviceVk->createdQueues[i]);

    if (device->inst && device->inst->_priv)
      ((GPUInstanceVk *)device->inst->_priv)->devicesLetGo = true;

    free(device);
    return;
  }

  if (deviceVk) {
    /* from the background MoltenVK's idle wait commits a command buffer of
     * its own, which the system refuses: each queue's own work instead */
    if (deviceVk->device && vk_gpuRefused()) {
      for (i = 0u; i < deviceVk->nCreatedQueues; i++)
        vk_waitQueueInFlight(deviceVk->createdQueues[i]);
    } else if (deviceVk->device) {
      vkDeviceWaitIdle(deviceVk->device);
    }

    /* idle: what was destroyed while in use goes, before the queues (their
     * last waits reclaim) and its memory's pool */
    vk_finishRetire(deviceVk);
    vk_destroyOrphanLayouts(deviceVk);

    if (deviceVk->createdQueues) {
      for (i = 0; i < deviceVk->nCreatedQueues; i++) {
        vk_destroyCommandQueue(deviceVk->createdQueues[i]);
      }
    }

    free(deviceVk->createdQueues);

    if (deviceVk->device) {
      vk_destroyClassicRenderTargets(deviceVk);
      vk_destroyResourcePool(deviceVk);
      vkDestroyDevice(deviceVk->device, NULL);
    }

    if (deviceVk->classicRenderLockInitialized) {
#if defined(_WIN32) || defined(WIN32)
      DeleteCriticalSection(&deviceVk->classicRenderLock);
#else
      pthread_mutex_destroy(&deviceVk->classicRenderLock);
#endif
    }

    if (deviceVk->presentLockInitialized) {
#if defined(_WIN32) || defined(WIN32)
      DeleteCriticalSection(&deviceVk->presentLock);
#else
      pthread_mutex_destroy(&deviceVk->presentLock);
#endif
    }

    if (deviceVk->orphanLockInitialized) {
#if defined(_WIN32) || defined(WIN32)
      DeleteCriticalSection(&deviceVk->orphanLock);
#else
      pthread_mutex_destroy(&deviceVk->orphanLock);
#endif
    }

    vk_destroyRetire(deviceVk);
    free(deviceVk);
  }

  free(device);
}

GPU_HIDE
void
vk_initDevice(GPUDeviceApi *apiDevice) {
  apiDevice->getAvailableAdapters       = vk_getAvailableAdapters;
  apiDevice->selectAdapter              = vk_selectAdapter;
  apiDevice->destroyAdapter             = vk_destroyAdapter;
  apiDevice->getAdapterProperties       = vk_getAdapterProperties;
  apiDevice->getAdapterIdentity         = vk_getAdapterIdentity;
  apiDevice->supportsFeature            = vk_supportsFeature;
  apiDevice->supportsSubgroupOperations = vk_supportsSubgroupOperations;
  apiDevice->getLimits                  = vk_getLimits;
  apiDevice->getFormatCapabilities      = vk_getFormatCapabilities;
#ifdef VK_KHR_cooperative_matrix
  apiDevice->getSubgroupMatrixProperties = vk_getSubgroupMatrixProperties;
#endif
  apiDevice->createDevice  = vk_createDevice;
  apiDevice->waitIdle      = vk_waitDeviceIdle;
  apiDevice->trim          = vk_trimDevice;
  apiDevice->destroyDevice = vk_destroyDevice;
}
