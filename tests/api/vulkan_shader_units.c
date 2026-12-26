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

/* hit objects and cooperative vectors on an adapter made to look as if it had them: the loader's calls are answered
 * here, the device made without them. what GPU-C says of the adapter, asks of the device, and has USL write.
 *   moves:   both, and the reorder moves invocations
 *   still:   both, and the reorder moves nothing: hit objects all the same
 *   partial: cooperative vectors in compute shaders alone, no reorder extension: neither is used */

#ifndef _GNU_SOURCE
#  define _GNU_SOURCE /* RTLD_NEXT */
#endif

#include "test.h"
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <assert.h>

#if !defined(VK_EXT_ray_tracing_invocation_reorder) || !defined(VK_NV_cooperative_vector)
int
main(void) {
  return 77; /* headers from before them */
}
#else

enum {
  CAPABILITY_REORDER = 5388, /* ShaderInvocationReorderEXT */
  CAPABILITY_VECTOR  = 5394  /* CooperativeVectorNV */
};

typedef struct Asked {
  bool vectorExtension;
  bool reorderExtension;
  bool vectors;
  bool reorders;
  bool culling;
  bool pipelines;
  bool f16;
  uint32_t memoryModels;
} Asked;

static const char *const gExtensions[] = {
  VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
  VK_KHR_RAY_QUERY_EXTENSION_NAME,
  VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
  VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
  VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME,
  VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME /* last: partial has it not */
};

static Asked       gAsked;
static const char *gMode;
static bool        gReorderCode; /* capabilities of the modules since they were last cleared */
static bool        gVectorCode;

static void *
real(const char *name) {
  void *function = dlsym(RTLD_NEXT, name);

  assert(function);

  return function;
}

static uint32_t
extension_count(void) {
  return (uint32_t)GPU_ARRAY_LEN(gExtensions) - (strcmp(gMode, "partial") == 0 ? 1u : 0u);
}

static bool
made_up(const char *name) {
  uint32_t i;

  for (i = 0u; i < GPU_ARRAY_LEN(gExtensions); i++) {
    if (strcmp(name, gExtensions[i]) == 0)
      return true;
  }

  return false;
}

static VKAPI_ATTR void VKAPI_CALL
features_of(VkPhysicalDevice physical, VkPhysicalDeviceFeatures2 *features) {
  VkBaseOutStructure *next;

  ((PFN_vkGetPhysicalDeviceFeatures2)real("vkGetPhysicalDeviceFeatures2"))(physical, features);

  for (next = features->pNext; next; next = next->pNext) {
    switch ((uint32_t)next->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR:
        ((VkPhysicalDeviceAccelerationStructureFeaturesKHR *)next)->accelerationStructure = VK_TRUE;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR:
        ((VkPhysicalDeviceRayQueryFeaturesKHR *)next)->rayQuery = VK_TRUE;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR:
        ((VkPhysicalDeviceRayTracingPipelineFeaturesKHR *)next)->rayTracingPipeline           = VK_TRUE;
        ((VkPhysicalDeviceRayTracingPipelineFeaturesKHR *)next)->rayTraversalPrimitiveCulling = VK_TRUE;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT:
        ((VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT *)next)->rayTracingInvocationReorder = VK_TRUE;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV:
        ((VkPhysicalDeviceCooperativeVectorFeaturesNV *)next)->cooperativeVector = VK_TRUE;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES:
        ((VkPhysicalDeviceVulkanMemoryModelFeatures *)next)->vulkanMemoryModel = VK_TRUE;
        break;
      default:
        break;
    }
  }
}

static VKAPI_ATTR void VKAPI_CALL
properties_of(VkPhysicalDevice physical, VkPhysicalDeviceProperties2 *properties) {
  VkPhysicalDeviceRayTracingPipelinePropertiesKHR *rays;
  VkPhysicalDeviceCooperativeVectorPropertiesNV   *vectors;
  VkBaseOutStructure                              *next;

  ((PFN_vkGetPhysicalDeviceProperties2)real("vkGetPhysicalDeviceProperties2"))(physical, properties);

  for (next = properties->pNext; next; next = next->pNext) {
    switch ((uint32_t)next->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR:
        ((VkPhysicalDeviceAccelerationStructurePropertiesKHR *)next)->minAccelerationStructureScratchOffsetAlignment = 128u;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR:
        rays                                = (VkPhysicalDeviceRayTracingPipelinePropertiesKHR *)next;
        rays->shaderGroupHandleSize         = 32u;
        rays->shaderGroupHandleAlignment    = 32u;
        rays->shaderGroupBaseAlignment      = 64u;
        rays->maxRayRecursionDepth          = 1u;
        rays->maxRayHitAttributeSize        = 32u;
        rays->maxRayDispatchInvocationCount = 1u << 20u;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_EXT:
        ((VkPhysicalDeviceRayTracingInvocationReorderPropertiesEXT *)next)->rayTracingInvocationReorderReorderingHint =
          strcmp(gMode, "moves") == 0 ? VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_EXT
                                      : VK_RAY_TRACING_INVOCATION_REORDER_MODE_NONE_EXT;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_PROPERTIES_NV:
        vectors                                  = (VkPhysicalDeviceCooperativeVectorPropertiesNV *)next;
        vectors->maxCooperativeVectorComponents  = 128u;
        vectors->cooperativeVectorSupportedStages = strcmp(gMode, "partial") == 0 ? VK_SHADER_STAGE_COMPUTE_BIT
                                                                                 : VK_SHADER_STAGE_ALL;
        break;
      default:
        break;
    }
  }
}

static VKAPI_ATTR VkResult VKAPI_CALL
vectors_of(VkPhysicalDevice physical, uint32_t *count, VkCooperativeVectorPropertiesNV *properties) {
  static const VkComponentTypeKHR forms[2][2] = {
    {VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR},
    {VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR}
  };
  uint32_t i;

  (void)physical;

  for (i = 0u; properties && i < *count && i < 2u; i++) {
    assert(properties[i].sType == VK_STRUCTURE_TYPE_COOPERATIVE_VECTOR_PROPERTIES_NV);
    properties[i].inputType            = forms[i][0];
    properties[i].inputInterpretation  = forms[i][0];
    properties[i].matrixInterpretation = forms[i][0];
    properties[i].biasInterpretation   = forms[i][1];
    properties[i].resultType           = forms[i][1];
    properties[i].transpose            = VK_FALSE;
  }

  *count = 2u;

  return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
never_called(void) {
  assert(!"no ray runs here");
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char *name) {
  if (strcmp(name, "vkGetPhysicalDeviceFeatures2") == 0)
    return (PFN_vkVoidFunction)features_of;

  if (strcmp(name, "vkGetPhysicalDeviceProperties2") == 0)
    return (PFN_vkVoidFunction)properties_of;

  if (strcmp(name, "vkGetPhysicalDeviceCooperativeVectorPropertiesNV") == 0)
    return (PFN_vkVoidFunction)vectors_of;

  return ((PFN_vkGetInstanceProcAddr)real("vkGetInstanceProcAddr"))(instance, name);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char *name) {
  PFN_vkVoidFunction function = ((PFN_vkGetDeviceProcAddr)real("vkGetDeviceProcAddr"))(device, name);

  if (!function && (strstr(name, "AccelerationStructure") || strstr(name, "RayTracing") || strstr(name, "TraceRays")))
    return never_called;

  return function;
}

VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateDeviceExtensionProperties(VkPhysicalDevice       physical,
                                     const char            *layer,
                                     uint32_t              *count,
                                     VkExtensionProperties *properties) {
  VkResult result;
  uint32_t capacity, own, i;

  capacity = properties ? *count : 0u;
  own      = 0u;
  result   = ((PFN_vkEnumerateDeviceExtensionProperties)real("vkEnumerateDeviceExtensionProperties"))(physical, layer,
                                                                                                    &own, NULL);
  if (result != VK_SUCCESS)
    return result;

  if (!properties) {
    *count = own + extension_count();
    return VK_SUCCESS;
  }

  assert(capacity >= own + extension_count());
  result = ((PFN_vkEnumerateDeviceExtensionProperties)real("vkEnumerateDeviceExtensionProperties"))(physical, layer,
                                                                                                    &own, properties);
  for (i = 0u; i < extension_count(); i++) {
    memset(&properties[own + i], 0, sizeof(*properties));
    strcpy(properties[own + i].extensionName, gExtensions[i]);
  }

  *count = own + extension_count();

  return result;
}

/* what is asked of the device noted, what it hasn't got taken out */
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateDevice(VkPhysicalDevice             physical,
               const VkDeviceCreateInfo    *info,
               const VkAllocationCallbacks *allocator,
               VkDevice                    *device) {
  const VkPhysicalDeviceRayTracingPipelineFeaturesKHR *rays;
  const char                                          *names[64];
  VkDeviceCreateInfo                                   plain = *info;
  VkBaseOutStructure                                  *previous;
  VkBaseOutStructure                                  *next;
  uint32_t                                             i, count = 0u;
  bool                                                 drop;

  memset(&gAsked, 0, sizeof(gAsked));

  for (i = 0u; i < info->enabledExtensionCount; i++) {
    gAsked.vectorExtension  |= strcmp(info->ppEnabledExtensionNames[i], VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME) == 0;
    gAsked.reorderExtension |= strcmp(info->ppEnabledExtensionNames[i],
                                      VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME) == 0;

    if (!made_up(info->ppEnabledExtensionNames[i]))
      names[count++] = info->ppEnabledExtensionNames[i];
  }

  previous = (VkBaseOutStructure *)&plain;

  for (next = (VkBaseOutStructure *)(uintptr_t)plain.pNext; next; next = next->pNext) {
    drop = true;

    switch ((uint32_t)next->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV:
        gAsked.vectors = ((VkPhysicalDeviceCooperativeVectorFeaturesNV *)next)->cooperativeVector;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT:
        gAsked.reorders = ((VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT *)next)->rayTracingInvocationReorder;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR:
        rays             = (const VkPhysicalDeviceRayTracingPipelineFeaturesKHR *)next;
        gAsked.pipelines = rays->rayTracingPipeline;
        gAsked.culling   = rays->rayTraversalPrimitiveCulling;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES:
        gAsked.memoryModels += ((VkPhysicalDeviceVulkanMemoryModelFeatures *)next)->vulkanMemoryModel;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR:
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
        gAsked.f16 = ((VkPhysicalDeviceShaderFloat16Int8Features *)next)->shaderFloat16;
        drop       = false;
        break;
      default:
        drop = false;
        break;
    }

    if (drop)
      previous->pNext = next->pNext;
    else
      previous = next;
  }

  plain.enabledExtensionCount   = count;
  plain.ppEnabledExtensionNames = names;

  return ((PFN_vkCreateDevice)real("vkCreateDevice"))(physical, &plain, allocator, device);
}

/* the driver can't take these modules: read, and never used */
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateShaderModule(VkDevice                        device,
                     const VkShaderModuleCreateInfo *info,
                     const VkAllocationCallbacks    *allocator,
                     VkShaderModule                 *module) {
  static uint64_t modules;
  size_t          at, count;
  uint32_t        length;

  (void)device;
  (void)allocator;
  count = info->codeSize / sizeof(*info->pCode);

  for (at = 5u; at + 1u < count && (length = info->pCode[at] >> 16u); at += length) {
    if ((info->pCode[at] & 0xffffu) == 17u) {
      gReorderCode |= info->pCode[at + 1u] == CAPABILITY_REORDER;
      gVectorCode  |= info->pCode[at + 1u] == CAPABILITY_VECTOR;
    }
  }

  *module = (VkShaderModule)(uintptr_t)(++modules);

  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
vkDestroyShaderModule(VkDevice device, VkShaderModule module, const VkAllocationCallbacks *allocator) {
  (void)device;
  (void)module;
  (void)allocator;
}

static void
compile(GPUDevice *device, const char *path) {
  GPUShaderLibraryCreateInfo info    = {0};
  GPUShaderLibrary          *library = NULL;
  void                      *bytes;
  uint64_t                   size;

  assert((bytes = gpu_test_read_file(path, &size)));
  info.sourceKind       = GPU_SHADER_SOURCE_USL_BYTECODE;
  info.sourceData       = bytes;
  info.sourceSize       = size;
  info.disableDiskCache = true;
  gReorderCode          = false;
  gVectorCode           = false;
  assert(GPUCreateShaderLibrary(device, &info, &library) == GPU_OK && library);
  GPUDestroyShaderLibrary(library);
  free(bytes);
}

int
main(int argc, char **argv) {
  static const GPUFeature rays[]       = {GPU_FEATURE_RAY_TRACING_PIPELINE, GPU_FEATURE_SHADER_F16};
  GPUInstanceCreateInfo   instanceInfo = {0};
  GPUDeviceCreateInfo     deviceInfo   = {0};
  GPUInstance            *instance     = NULL;
  GPUAdapter             *adapter      = NULL;
  GPUDevice              *device       = NULL;
  bool                    moves, objects, vectors;

  assert(argc == 4);
  gMode   = argv[1];
  moves   = strcmp(gMode, "moves") == 0;
  objects = strcmp(gMode, "partial") != 0;
  vectors = objects;

  instanceInfo.preferredBackend = GPU_BACKEND_VULKAN;
  assert(GPUCreateInstance(&instanceInfo, &instance) == GPU_OK);

  if (gpu_test_request_adapter(instance, &adapter) != GPU_OK || !adapter
      || !GPUIsFeatureSupported(adapter, GPU_FEATURE_RAY_TRACING_PIPELINE)
      || !GPUIsFeatureSupported(adapter, GPU_FEATURE_SHADER_F16)) {
    GPUDestroyInstance(instance);
    return 77;
  }

  assert(GPUIsFeatureSupported(adapter, GPU_FEATURE_SHADER_REORDER) == moves);
  assert(GPUIsFeatureSupported(adapter, GPU_FEATURE_MATRIX_VECTOR) == vectors);

  /* nobody names either feature */
  deviceInfo.required.pFeatures    = rays;
  deviceInfo.required.featureCount = 2u;
  assert(gpu_test_create_device(adapter, &deviceInfo, &device) == GPU_OK);
  assert(gAsked.pipelines && gAsked.culling && gAsked.f16);
  assert(gAsked.reorderExtension == objects && gAsked.reorders == objects);
  assert(gAsked.vectorExtension == vectors && gAsked.vectors == vectors);
  assert(gAsked.memoryModels == (vectors ? 1u : 0u));
  assert(GPUIsFeatureEnabled(device, GPU_FEATURE_SHADER_REORDER) == moves);
  assert(GPUIsFeatureEnabled(device, GPU_FEATURE_MATRIX_VECTOR) == vectors);

  compile(device, argv[2]);
  assert(gVectorCode == vectors && !gReorderCode);
  compile(device, argv[3]);
  assert(gReorderCode == objects && !gVectorCode);
  GPUDestroyDevice(device);

  /* no ray tracing: nothing of the reorder's, the vectors as before */
  device                           = NULL;
  deviceInfo.required.pFeatures    = rays + 1;
  deviceInfo.required.featureCount = 1u;
  assert(gpu_test_create_device(adapter, &deviceInfo, &device) == GPU_OK);
  assert(!gAsked.pipelines && !gAsked.reorderExtension && !gAsked.reorders);
  assert(gAsked.vectorExtension == vectors && gAsked.vectors == vectors);
  assert(!GPUIsFeatureEnabled(device, GPU_FEATURE_SHADER_REORDER));
  assert(GPUIsFeatureEnabled(device, GPU_FEATURE_MATRIX_VECTOR) == vectors);
  GPUDestroyDevice(device);
  GPUDestroyInstance(instance);

  printf("%s: reorder %d, hit objects %d, vectors %d\n", gMode, moves, objects, vectors);

  return 0;
}
#endif
