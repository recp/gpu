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

#ifndef vk_common_h
#define vk_common_h

#include "../common.h"
#include "../../api/adapter_internal.h"
#include "../../api/cmdqueue_internal.h"
#include "../../api/device_internal.h"
#include "../../api/execution_graph_internal.h"
#include "../../api/frame_internal.h"
#include "../../api/instance_internal.h"
#include "../../api/library_internal.h"
#include "../../api/memory_internal.h"
#include "../../api/ray_internal.h"
#include "../../api/surface_internal.h"
#include "../../api/swapchain_internal.h"
#include "../../api/texture_internal.h"
#if defined(__APPLE__)
#  include "../surface_apple.h"
#endif
#include <stdarg.h>
#include <assert.h>
#include <inttypes.h>

#ifndef VK_ENABLE_BETA_EXTENSIONS
#  define VK_ENABLE_BETA_EXTENSIONS 1
#endif

/* MoltenVK */
#ifdef __APPLE__
#  include <Availability.h>
#  define VK_USE_PLATFORM_METAL_EXT        1
#  ifdef __IPHONE_OS_VERSION_MAX_ALLOWED
#    define VK_USE_PLATFORM_IOS_MVK        1
#  endif
#  ifdef __MAC_OS_X_VERSION_MAX_ALLOWED
#    define VK_USE_PLATFORM_MACOS_MVK      1
#  endif
#elif defined(_WIN32) || defined(WIN32)
#  define VK_USE_PLATFORM_WIN32_KHR        1
#elif defined(__ANDROID__)
#  define VK_USE_PLATFORM_ANDROID_KHR      1
#elif defined(__linux__)
#  if GPU_VULKAN_HAS_XLIB
#    define VK_USE_PLATFORM_XLIB_KHR       1
#  endif
#  if GPU_VULKAN_HAS_WAYLAND
#    define VK_USE_PLATFORM_WAYLAND_KHR    1
#  endif
#endif

#include <vulkan/vulkan.h>

#if defined(_WIN32) || defined(WIN32)
#  include <windows.h>
#else
#  include <pthread.h>
#endif

#include "object_type_string_helper.h"

#define GPU_VK_APP_NAME "libgpu"

enum {
  GPU_VK_MAX_DYNAMIC_OFFSETS          = 64u,
  GPU_VK_DESCRIPTOR_POOL_TYPE_COUNT   = 8u,
  GPU_VK_DESCRIPTOR_BUFFER_SLOT_COUNT = 64u,
  GPU_VK_MAX_RENDER_ATTACHMENTS       =
    GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS * 2u + 1u
};

#if defined(NDEBUG) && defined(__GNUC__)
#  define U_ASSERT_ONLY __attribute__((unused))
#else
#  define U_ASSERT_ONLY
#endif

#define GET_INSTANCE_PROC_ADDR(gpuInstVk, entrypoint)                         \
  gpuInstVk->fp##entrypoint = (PFN_vk##entrypoint)                            \
      vkGetInstanceProcAddr(gpuInstVk->inst, "vk" #entrypoint);               \

#if !GPU_BUILD_WITH_DEBUG_MARKERS
#  define vk_beginDebugLabel(device, command, label) false
#  define vk_endDebugLabel(device, command) ((void)0)
#  define vk_setDebugName(device, objectType, objectHandle, label) ((void)0)
#endif

typedef struct GPUInstanceVk {
  VkInstance inst;
  uint32_t   apiVersion;
#if GPU_BUILD_WITH_VALIDATION || GPU_BUILD_WITH_DEBUG_MARKERS
  bool       debugUtilsEnabled;
#endif

  PFN_vkGetPhysicalDeviceSurfaceSupportKHR      fpGetPhysicalDeviceSurfaceSupportKHR;
  PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR fpGetPhysicalDeviceSurfaceCapabilitiesKHR;
  PFN_vkGetPhysicalDeviceSurfaceFormatsKHR      fpGetPhysicalDeviceSurfaceFormatsKHR;
  PFN_vkGetPhysicalDeviceSurfacePresentModesKHR fpGetPhysicalDeviceSurfacePresentModesKHR;
  PFN_vkCreateSwapchainKHR                      fpCreateSwapchainKHR;
  PFN_vkDestroySwapchainKHR                     fpDestroySwapchainKHR;
  PFN_vkGetSwapchainImagesKHR                   fpGetSwapchainImagesKHR;
  PFN_vkAcquireNextImageKHR                     fpAcquireNextImageKHR;
  PFN_vkQueuePresentKHR                         fpQueuePresentKHR;
  PFN_vkGetRefreshCycleDurationGOOGLE           fpGetRefreshCycleDurationGOOGLE;
  PFN_vkGetPastPresentationTimingGOOGLE         fpGetPastPresentationTimingGOOGLE;

#if GPU_BUILD_WITH_VALIDATION
  PFN_vkCreateDebugUtilsMessengerEXT  CreateDebugUtilsMessengerEXT;
  PFN_vkDestroyDebugUtilsMessengerEXT DestroyDebugUtilsMessengerEXT;
  PFN_vkSubmitDebugUtilsMessageEXT    SubmitDebugUtilsMessageEXT;
  VkDebugUtilsMessengerEXT            dbg_messenger;
#endif
#if GPU_BUILD_WITH_DEBUG_MARKERS
  PFN_vkCmdBeginDebugUtilsLabelEXT    CmdBeginDebugUtilsLabelEXT;
  PFN_vkCmdEndDebugUtilsLabelEXT      CmdEndDebugUtilsLabelEXT;
  PFN_vkCmdInsertDebugUtilsLabelEXT   CmdInsertDebugUtilsLabelEXT;
  PFN_vkSetDebugUtilsObjectNameEXT    SetDebugUtilsObjectNameEXT;
#endif
  bool devicesLetGo; /* a device was let go with work that may never end: the instance is too */
} GPUInstanceVk;

typedef struct GPUAdapterVk {
  char                                                 *extensionNames[64];
  VkQueueFamilyProperties                              *queueFamilyProps;
#ifdef VK_KHR_cooperative_matrix
  PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR getCooperativeMatrixProperties;
#endif
  VkPhysicalDevice                                      physicalDevice;
  VkSubgroupFeatureFlags                                subgroupOperations;
  VkShaderStageFlags                                    subgroupStages;
#ifdef VK_KHR_cooperative_matrix
  VkShaderStageFlags                                    subgroupMatrixStages;
#endif
  VkPhysicalDeviceProperties                            props;
  VkPhysicalDeviceFeatures                              features;
  GPUMeshLimits                                         meshLimits;
  GPUShadingRateFlagsEXT                                vrsRates;
  GPUShadingRateCombinerFlagsEXT                        vrsCombiners;
  VkExtent2D                                            minVRSTexelSize;
  VkExtent2D                                            maxVRSTexelSize;
  uint32_t                                              nQueFamilies;
  uint32_t                                              nEnabledExtensions;
  uint32_t                                              subgroupSize;
  uint32_t                                              minSubgroupSize;
  uint32_t                                              maxSubgroupSize;
  uint32_t                                              maxVRSTexelAspectRatio;
  uint32_t                                              accelerationStructureScratchAlignment;
  uint32_t                                              rayTracingShaderGroupHandleSize;
  uint32_t                                              rayTracingShaderGroupHandleAlignment;
  uint32_t                                              rayTracingShaderGroupBaseAlignment;
  uint32_t                                              rayTracingMaxRecursionDepth;
  uint32_t                                              rayTracingMaxHitAttributeSizeBytes;
  uint32_t                                              rayTracingMaxDispatchCount;
  uint32_t                                              rayTracingMaxDispatchSize[3];
  uint32_t                                              executionGraphDispatchAddressAlignment;
#ifdef VK_EXT_descriptor_buffer
  VkPhysicalDeviceDescriptorBufferPropertiesEXT         descriptorBufferProperties;
#endif
  uint8_t                                               signedZeroInfNanPreserve; /* f16/f32/f64 bits */
  uint8_t                                               shaderFma; /* same width bits */
  bool                                                  shaderIntegerDot; /* shaderIntegerDotProduct, enabled */
  uint8_t                                               floatAtomicAdd; /* buffer/workgroup bits */
  uint8_t                                               denormPreserve;
  uint8_t                                               roundingRTE;
  uint8_t                                               denormIndependence;   /* VkShaderFloatControlsIndependence */
  uint8_t                                               roundingIndependence;
  bool                                                  floatControls2;
  uint8_t                                               rasterOrder; /* GPU_USL_RASTER_ORDER_*: interlock, enabled */
  bool                                                  qualcommCompiler; /* Qualcomm's own shader compiler, quirks and all */
  bool                                                  portabilitySubset; /* VK_KHR_portability_subset */
  bool                                                  dynamicRendering;
  bool                                                  shaderFloat16;
  bool                                                  shaderSubgroupExtendedTypes;
  bool                                                  shaderInt8;
  bool                                                  storageBuffer16BitAccess;
  bool                                                  uniformAndStorageBuffer16BitAccess;
  bool                                                  storageInputOutput16;
  bool                                                  storagePushConstant16;
  bool                                                  storageBuffer8BitAccess;
  bool                                                  uniformAndStorageBuffer8BitAccess;
  bool                                                  storagePushConstant8;
  bool                                                  vulkanMemoryModel;
  bool                                                  descriptorIndexing;
  bool                                                  boundedDescriptorIndexing;
  bool                                                  bufferDeviceAddress;
  bool                                                  descriptorBuffer;
  bool                                                  bindless;
  bool                                                  meshShader;
  bool                                                  taskShader;
  bool                                                  vrsDrawRate;
  bool                                                  vrsAttachment;
  bool                                                  presentWait;
  bool                                                  timelineSemaphore;
  bool                                                  hostMemoryImport;     /* VK_EXT_external_memory_host */
  VkDeviceSize                                          hostPointerAlignment; /* its minImportedHostPointerAlignment */
  bool                                                  synchronization2;
  bool                                                  externalInterop;
  bool                                                  rayQuery;
  bool                                                  rayTracingPipeline;
  bool                                                  rayCulling;    /* rayTraversalPrimitiveCulling */
  bool                                                  hitObjects;    /* VK_EXT_ray_tracing_invocation_reorder */
  bool                                                  shaderReorder; /* its hint: the device moves invocations */
  bool                                                  matrixVector;  /* VK_NV_cooperative_vector, as USL uses it */
#ifdef VK_KHR_pipeline_binary
  bool                                                  pipelineBinary;
  bool                                                  pipelineBinaryInternalCache;
  bool                                                  pipelineBinaryPrefersInternalCache;
#endif
  bool                                                  subgroupMatrix;
  bool                                                  atomic64;
  bool                                                  shaderSubgroupClock;
  bool                                                  shaderDeviceClock;
  bool                                                  computeDerivativeQuads;
  bool                                                  computeDerivativeLinear;
  bool                                                  shaderUntypedPointers;
  bool                                                  imageViewMinLod;
  bool                                                  indirectMemoryCopy;
  bool                                                  indirectMemoryToTextureCopy;
  bool                                                  executionGraph;
  VkQueueFlags                                          indirectCopyQueues;
  bool                                                  negativeViewport;
  bool                                                  memorylessAttachments;
} GPUAdapterVk;

/* a buffer's or image's range of a pooled memory block (impl/pool.c) */
typedef struct VKPoolRange {
  struct GPUSubAllocator *pool; /* NULL: not pooled */
  struct GPUSubBlock     *block;
  uint64_t                offset;
  uint64_t                size;
} VKPoolRange;

typedef struct GPUDeviceVk {
  struct GPUSubAllocator                        *resourcePool; /* NULL: every resource its own memory */
  void                                          *resourcePoolWarm; /* the warm-up worker, joined before the pool goes */
  struct GPUClassicRenderPassVk                 *classicRenderPasses;
  struct GPUClassicFramebufferVk                *classicFramebuffers;
  GPUQueue                                     **createdQueues;
  PFN_vkCmdBeginRenderingKHR                     beginRendering;
  PFN_vkCmdEndRenderingKHR                       endRendering;
  PFN_vkCmdPipelineBarrier2KHR                   pipelineBarrier2;
  PFN_vkGetBufferDeviceAddress                   getBufferDeviceAddress;
#ifdef VK_EXT_external_memory_host
  PFN_vkGetMemoryHostPointerPropertiesEXT        getMemoryHostPointerProperties; /* host memory imported (NULL: none) */
#endif
  VkDeviceSize                                   hostPointerAlignment;
#ifdef VK_EXT_descriptor_buffer
  PFN_vkGetDescriptorSetLayoutSizeEXT            getDescriptorSetLayoutSize;
  PFN_vkGetDescriptorSetLayoutBindingOffsetEXT   getDescriptorSetLayoutBindingOffset;
  PFN_vkGetDescriptorEXT                         getDescriptor;
  PFN_vkCmdBindDescriptorBuffersEXT              bindDescriptorBuffers;
  PFN_vkCmdSetDescriptorBufferOffsetsEXT         setDescriptorBufferOffsets;
  VkPhysicalDeviceDescriptorBufferPropertiesEXT  descriptorBufferProperties;
#endif
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
  PFN_vkCreateAccelerationStructureKHR           createAccelerationStructure;
  PFN_vkDestroyAccelerationStructureKHR          destroyAccelerationStructure;
  PFN_vkGetAccelerationStructureBuildSizesKHR    getAccelerationStructureBuildSizes;
  PFN_vkCmdBuildAccelerationStructuresKHR        buildAccelerationStructures;
  PFN_vkGetAccelerationStructureDeviceAddressKHR getAccelerationStructureAddress;
#endif
#if defined(VK_KHR_acceleration_structure) && \
    defined(VK_KHR_ray_tracing_pipeline)
  PFN_vkCreateRayTracingPipelinesKHR             createRayTracingPipelines;
  PFN_vkGetRayTracingShaderGroupHandlesKHR       getRayTracingShaderGroupHandles;
  PFN_vkCmdTraceRaysKHR                          traceRays;
#endif
#ifdef VK_EXT_mesh_shader
  PFN_vkCmdDrawMeshTasksEXT                      drawMeshTasks;
#endif
#ifdef VK_KHR_fragment_shading_rate
  PFN_vkCmdSetFragmentShadingRateKHR             setFragmentShadingRate;
#endif
#ifdef VK_KHR_pipeline_binary
  PFN_vkCreatePipelineBinariesKHR                createPipelineBinaries;
  PFN_vkDestroyPipelineBinaryKHR                 destroyPipelineBinary;
  PFN_vkGetPipelineKeyKHR                        getPipelineKey;
  PFN_vkGetPipelineBinaryDataKHR                 getPipelineBinaryData;
  PFN_vkReleaseCapturedPipelineDataKHR           releaseCapturedPipelineData;
#endif
#ifdef VK_KHR_present_wait
  PFN_vkWaitForPresentKHR                        waitForPresent;
#endif
#if defined(_WIN32) || defined(WIN32)
  PFN_vkGetMemoryWin32HandleKHR                  getMemoryHandle;
  PFN_vkImportSemaphoreWin32HandleKHR            importSemaphoreHandle;
  PFN_vkGetSemaphoreWin32HandleKHR               getSemaphoreHandle;
#elif defined(__linux__) || defined(__ANDROID__)
  PFN_vkGetMemoryFdKHR                           getMemoryHandle;
  PFN_vkImportSemaphoreFdKHR                     importSemaphoreHandle;
  PFN_vkGetSemaphoreFdKHR                        getSemaphoreHandle;
#endif
#ifdef VK_KHR_copy_memory_indirect
  PFN_vkCmdCopyMemoryIndirectKHR                 copyMemoryIndirect;
  PFN_vkCmdCopyMemoryToImageIndirectKHR          copyMemoryToImageIndirect;
#endif
#ifdef VK_AMDX_shader_enqueue
  PFN_vkCreateExecutionGraphPipelinesAMDX        createExecutionGraphPipelines;
  PFN_vkGetExecutionGraphPipelineScratchSizeAMDX getExecutionGraphPipelineScratchSize;
  PFN_vkGetExecutionGraphPipelineNodeIndexAMDX   getExecutionGraphPipelineNodeIndex;
  PFN_vkCmdInitializeGraphScratchMemoryAMDX      initializeGraphScratchMemory;
  PFN_vkCmdDispatchGraphAMDX                     dispatchGraph;
  PFN_vkCmdDispatchGraphIndirectAMDX             dispatchGraphIndirect;
#endif
  VkDevice                                       device;
  uint64_t                                       hangLimitNs; /* GPURuntimeConfig's, 0: off (atomic) */
  VkSampleCountFlags                             colorSampleCounts;
  VkSampleCountFlags                             depthSampleCounts;
  VkExtent2D                                     minVRSTexelSize;
  VkExtent2D                                     maxVRSTexelSize;
  uint32_t                                       nCreatedQueues;
  uint32_t                                       maxDrawIndirectCount;
  uint32_t                                       maxVRSTexelAspectRatio;
  uint32_t                                       accelerationStructureScratchAlignment;
  uint32_t                                       rayTracingShaderGroupHandleSize;
  uint32_t                                       rayTracingShaderGroupHandleAlignment;
  uint32_t                                       rayTracingShaderGroupBaseAlignment;
  uint32_t                                       executionGraphDispatchAddressAlignment;
  VkBool32                                       multiDrawIndirect;
  VkBool32                                       independentBlend;
  bool                                           dynamicRendering;
  bool                                           meshShader;
  bool                                           taskShader;
  bool                                           vrsDrawRate;
  bool                                           vrsAttachment;
  bool                                           presentWait;
  bool                                           timelineSemaphore;
  bool                                           endMarks; /* command buffers' end markers (impl/cmdque.c) */
  bool                                           synchronization2;
  bool                                           externalInterop;
  bool                                           bufferDeviceAddress;
  bool                                           shaderUntypedPointers;
  bool                                           indirectMemoryCopy;
  bool                                           indirectMemoryToTextureCopy;
  bool                                           executionGraph;
  bool                                           descriptorBuffer;
  bool                                           rayQuery;
  bool                                           rayTracingPipeline;
#ifdef VK_KHR_pipeline_binary
  bool                                           pipelineBinary;
  bool                                           pipelineBinaryInternalCache;
  bool                                           pipelineBinaryPrefersInternalCache;
#endif
#if defined(_WIN32) || defined(WIN32)
  CRITICAL_SECTION                               classicRenderLock;
  CRITICAL_SECTION                               presentLock;      /* presentQueue's calls */
#else
  pthread_mutex_t                                classicRenderLock;
  pthread_mutex_t                                presentLock;
#endif
  VkQueue                                        presentQueue;     /* the graphics family's queue past GPU-C's, NULL: none */
  PFN_vkGetPastPresentationTimingGOOGLE          getPastTiming;    /* VK_GOOGLE_display_timing: frame feedback */
  bool                                           classicRenderLockInitialized;
  bool                                           presentLockInitialized;
  bool                                           presentThread;    /* swapchains present on a thread of their own */
  GPURetireList                                  retire;      /* destroyed objects work may still use (api/retire) */
  struct GPUBindGroupLayoutVk                   *orphanLayouts; /* destroyed with groups left (impl/descriptor.c) */
#if defined(_WIN32) || defined(WIN32)
  CRITICAL_SECTION                               orphanLock;
#else
  pthread_mutex_t                                orphanLock;
#endif
  bool                                           orphanLockInitialized;
} GPUDeviceVk;

typedef struct GPUBufferVk {
  void          *mapped;
  VkDevice       device;
  VkBuffer       buffer;
  VkDeviceMemory memory;
  VkDeviceSize   allocationSize;
  VKPoolRange    poolRange;
  GPURetired     retired;
  bool           coherent;
  bool           ownsMemory;
  bool           sparse;
  bool           deviceMapped; /* device-local memory mapped too: queue writes there keep the queue's order */
  bool           stagedReads;  /* device-local memory the host maps uncached: reads copy to cached staging */
  bool           imported;     /* the caller's pages (GPUBufferHostMemoryEXT): `mapped` is theirs, never unmapped */
} GPUBufferVk;

typedef struct GPUHeapVk {
  void                 *mapped;
  VkDevice              device;
  VkDeviceMemory        memory;
  VkDeviceSize          sizeBytes;
  VkMemoryPropertyFlags memoryFlags;
  uint32_t              memoryTypeIndex;
  bool                  coherent;
} GPUHeapVk;

#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
typedef struct GPUAccelerationStructureVk {
  GPUDeviceVk                              *gpuDevice;
  GPURetired                                retired;
  GPUBuffer                                *instanceBuffer;
  VkAccelerationStructureGeometryKHR       *geometries;
  VkAccelerationStructureBuildRangeInfoKHR *ranges;
  VkDevice                                  device;
  VkBuffer                                  buffer;
  VkDeviceMemory                            memory;
  VkAccelerationStructureKHR                structure;
  VkDeviceAddress                           address;
  uint64_t                                  instanceCapacity;
  uint32_t                                  geometryCapacity;
} GPUAccelerationStructureVk;

typedef struct GPUAccelerationStructureEncoderVk {
  VkCommandBuffer command;
  bool            debugLabelActive;
} GPUAccelerationStructureEncoderVk;
#endif

#ifdef __APPLE__
typedef struct GPUTransferChunkVk {
  GPUBuffer                 *buffer;
  struct GPUTransferChunkVk *next;
  uint64_t                   offset;
  uint64_t                   capacity;
} GPUTransferChunkVk;
#endif

typedef struct GPUTextureVk {
  GPUDeviceVk                    *gpuDevice;
  VkImageLayout                  *layouts;
  VkDevice                        device;
  VkImage                         image;
  VkDeviceMemory                  memory;
  VKPoolRange                     poolRange;
  GPURetired                      retired;
  VkRenderPass                    renderPasses[3][2];
  VkSparseImageMemoryRequirements sparseRequirements;
  VkImageLayout                   layout;
  VkImageAspectFlags              aspect;
  uint32_t                        mipLevelCount;
  uint32_t                        arrayLayerCount;
  uint32_t                        subresourceCount;
  bool                            layoutUniform;
  bool                            ownsMemory;
  bool                            sparse;
  bool                            blitSrc;
  bool                            blitDst;
  bool                            linearBlit;
#ifdef VK_KHR_copy_memory_indirect
  bool                            indirectCopyDst;
  bool                            indirectCopyPending;
#endif
} GPUTextureVk;

typedef struct GPUDescriptorPoolVk {
  struct GPUDescriptorPoolVk *next;
  VkDescriptorPool            pool;
} GPUDescriptorPoolVk;

#ifdef VK_EXT_descriptor_buffer
typedef struct GPUDescriptorBufferChunkVk {
  struct GPUDescriptorBufferChunkVk *next;
  void                              *mapped;
  VkBuffer                           buffer;
  VkDeviceMemory                     memory;
  VkDeviceAddress                    address;
  VkDeviceSize                       allocationSize;
  uint64_t                           usedSlots;
  bool                               coherent;
} GPUDescriptorBufferChunkVk;

typedef struct GPUDescriptorBindingVk {
  VkSampler       *immutableSamplers;
  VkDeviceSize     offset;
  VkDeviceSize     size;
  VkDescriptorType type;
  uint32_t         binding;
  uint32_t         count;
} GPUDescriptorBindingVk;
#endif

typedef struct GPUBindGroupLayoutVk {
  GPUDescriptorPoolVk        *descriptorPools;
#ifdef VK_EXT_descriptor_buffer
  GPUDescriptorBufferChunkVk *descriptorChunks;
  GPUDescriptorBindingVk     *descriptorBindings;
#endif
  GPUDeviceVk                *gpuDevice;
  struct GPUBindGroupLayoutVk *orphanPrev; /* destroyed, its groups not all gone: the device's list */
  struct GPUBindGroupLayoutVk *orphanNext;
  GPURetired                  retired;
  uint32_t                    liveGroups; /* under poolLock */
  bool                        destroyed;  /* under poolLock: the last group frees it */
  uint32_t                   *dynamicOrder;
  VkSampler                  *immutableSamplers;
  VkDevice                    device;
  VkDescriptorSetLayout       layout;
#ifdef VK_EXT_descriptor_buffer
  VkDescriptorSetLayout       descriptorLayout;
  VkDeviceSize                descriptorSize;
  VkDeviceSize                descriptorStride;
  VkDeviceSize                nonCoherentAtomSize;
#endif
#if defined(_WIN32) || defined(WIN32)
  CRITICAL_SECTION            poolLock;
#else
  pthread_mutex_t             poolLock;
#endif
  uint32_t                    dynamicCount;
  uint32_t                    immutableSamplerCount;
  uint32_t                    poolSizeCount;
  uint32_t                    poolSetCapacity;
#ifdef VK_EXT_descriptor_buffer
  uint32_t                    descriptorBindingCount;
  uint32_t                    descriptorSlotCapacity;
#endif
  bool                        poolLockInitialized;
  bool                        descriptorBuffer;
  VkDescriptorPoolSize        poolSizes[GPU_VK_DESCRIPTOR_POOL_TYPE_COUNT];
} GPUBindGroupLayoutVk;

typedef struct GPUPipelineLayoutVk {
  VkDevice           device;
  VkPipelineLayout   layout;
  VkShaderStageFlags pushStages; /* its push constant range's: each push names them all */
  bool               descriptorBuffer;
} GPUPipelineLayoutVk;

typedef struct GPUBindGroupVk {
  GPUBindGroupLayoutVk       *layout;
  GPUDescriptorPoolVk        *pool;
#ifdef VK_EXT_descriptor_buffer
  GPUDescriptorBufferChunkVk *descriptorChunk;
#endif
  VkDevice                    device;
  VkDescriptorSet             set;
  VkBufferView               *texelViews; /* the texel buffer bindings' views (descriptor sets only) */
  uint32_t                    texelViewCount;
  uint32_t                    texelViewCapacity;
#ifdef VK_EXT_descriptor_buffer
  VkDeviceSize                descriptorOffset;
  uint32_t                    descriptorSlot;
#endif
  GPURetired                  retired;
} GPUBindGroupVk;

typedef struct GPUDescriptorStateVk {
  GPUPipelineLayoutVk        *pipelineLayout;
  GPUBindGroupVk             *groups[GPU_ENCODER_MAX_BIND_GROUPS];
#ifdef VK_EXT_descriptor_buffer
  GPUDescriptorBufferChunkVk *chunks[GPU_ENCODER_MAX_BIND_GROUPS];
#endif
  uint32_t                    dynamicOffsets[GPU_VK_MAX_DYNAMIC_OFFSETS];
#ifdef VK_EXT_descriptor_buffer
  uint32_t                    chunkCount;
#endif
} GPUDescriptorStateVk;

typedef struct GPUSemaphoreVk {
  VkDevice    device;
  VkSemaphore semaphore;
} GPUSemaphoreVk;

typedef struct GPUQueueVk         GPUQueueVk;
typedef struct GPUCommandBufferVk GPUCommandBufferVk;
typedef struct GPUSwapchainVk     GPUSwapchainVk;

enum { GPU_VK_TIMING_RING = 16u }; /* watched presents awaiting their display time */
typedef struct GPUFrameSyncVk     GPUFrameSyncVk;
typedef struct GPUTextureViewVk   GPUTextureViewVk;

enum {
  GPU_VK_GRAPH_INIT_TRACK_COUNT = 8u
};

typedef struct GPUExecutionGraphInputChunkVk GPUExecutionGraphInputChunkVk;

typedef struct GPURenderPassVk {
  GPUSwapchainVk                                 *swapchain;
  GPUTextureViewVk                               *colorViews[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS];
  GPUTextureViewVk                               *resolveViews[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS];
  GPUTextureViewVk                               *depthStencilView;
  GPUTextureViewVk                               *shadingRateView;
  VkRenderPass                                    renderPass;
  VkFramebuffer                                   framebuffer;
  VkRenderingAttachmentInfoKHR                    colorAttachments[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS];
  VkRenderingAttachmentInfoKHR                    depthAttachment;
  VkRenderingAttachmentInfoKHR                    stencilAttachment;
#ifdef VK_KHR_fragment_shading_rate
  VkRenderingFragmentShadingRateAttachmentInfoKHR shadingRateAttachment;
#endif
  VkRenderingInfoKHR                              renderingInfo;
  VkExtent2D                                      extent;
  VkClearValue                                    clearValues[GPU_VK_MAX_RENDER_ATTACHMENTS];
  uint32_t                                        colorCount;
  uint32_t                                        clearValueCount;
  bool                                            dynamic;
} GPURenderPassVk;

typedef struct GPURenderEncoderVk {
  GPUDeviceVk         *device;
  GPURenderPassVk     *renderPass;
  GPUBuffer           *indexBuffer;
  VkCommandBuffer      command;
  VkPipelineLayout     pipelineLayout;
  VkShaderStageFlags   pushStages;
  GPUDescriptorStateVk descriptors;
  VkDeviceSize         indexOffset;
  VkExtent2D           extent;
  GPUIndexType         indexType;
  bool                 indexBound;
  bool                 debugLabelActive;
} GPURenderEncoderVk;

typedef struct GPUComputeEncoderVk {
  GPUExecutionGraphEXT         *executionGraph;
  GPUExecutionGraphInstanceEXT *executionGraphInstance;
  VkCommandBuffer               command;
  VkPipelineLayout              pipelineLayout;
  VkShaderStageFlags            pushStages;
  GPUDescriptorStateVk          descriptors;
  VkPipelineBindPoint           bindPoint;
  bool                          debugLabelActive;
} GPUComputeEncoderVk;

#if defined(VK_KHR_acceleration_structure) && \
    defined(VK_KHR_ray_tracing_pipeline)
typedef struct GPUShaderTableVk {
  GPUDeviceVk                    *gpuDevice;
  GPURetired                      retired;
  VkDevice                        device;
  VkBuffer                        buffer;
  VkDeviceMemory                  memory;
  VkStridedDeviceAddressRegionKHR rayGeneration;
  VkStridedDeviceAddressRegionKHR miss;
  VkStridedDeviceAddressRegionKHR hit;
  VkStridedDeviceAddressRegionKHR callable;
} GPUShaderTableVk;

typedef struct GPURayTracingEncoderVk {
  VkCommandBuffer      command;
  VkPipelineLayout     pipelineLayout;
  GPUDescriptorStateVk descriptors;
  bool                 debugLabelActive;
} GPURayTracingEncoderVk;
#endif

struct GPUCommandBufferVk {
  GPUQueueVk                            *owner;
  GPUCommandBufferVk                    *next;
  GPUCommandBufferVk                    *poolNext;
  GPUCommandBufferVk                    *pendingNext;
  GPUSwapchainVk                        *presentSwapchain;
  GPUFrameSyncVk                        *completionSync;
  GPUExecutionGraphInputChunkVk         *graphInputChunks;
  GPUExecutionGraphInstanceEXT          *graphInitializations[GPU_VK_GRAPH_INIT_TRACK_COUNT];
#ifdef __APPLE__
  GPUTransferChunkVk                    *transferChunks;
#endif
  VkCommandPool                          pool;    /* its own: threads record command buffers at once */
  VkCommandBuffer                        command;
  VkFence                                fence;
  VkFence                                submitFence;
  VkQueryPool                            frameTimeQueries;
  GPURenderPassDesc                      renderPass;
  GPURenderPassVk                        renderPassState;
  GPURenderPassEncoder                   renderEncoder;
  GPURenderEncoderVk                     renderState;
  GPUComputePassEncoder                  computeEncoder;
  GPUComputeEncoderVk                    computeState;
  GPUTransferPassEncoder                 copyEncoder;
#if defined(VK_KHR_acceleration_structure) && \
    defined(VK_KHR_ray_tracing_pipeline)
  GPURayTracingPassEncoderEXT            rayTracingEncoder;
  GPURayTracingEncoderVk                 rayTracingState;
#endif
#if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
  GPUAccelerationStructurePassEncoderEXT rayQueryEncoder;
  GPUAccelerationStructureEncoderVk      rayQueryState;
#endif
  GPUCommandBuffer                       commandBuffer;
  uint64_t                               serial; /* its submit's (api/retire) */
  uint32_t                               graphInitializationCount;
  uint32_t                               presentImageIndex;
  uint32_t                               presentFrameIndex;
  bool                                   frameTimeActive;
  bool                                   endMarked; /* frameTimeQueries' 1 written at its end (vk__beginQueries) */
  bool                                   copyDebugLabelActive;
  bool                                   hostReads; /* wrote a HOST_READ buffer */
};

enum {
  GPU_VK_BUFFER_TRANSFER_CAPACITY = 256u * 1024u,
  GPU_VK_TEXTURE_TRANSFER_CAPACITY = 1024u * 1024u,
  GPU_VK_TRANSFER_SLOT_COUNT       = 8
};

typedef struct GPUTransferSlotVk {
  GPUBuffer      *uploadStaging;
  VkCommandBuffer command;
  VkFence         fence;
  uint64_t        uploadCapacity;
  uint64_t        uploadUsed;
  uint64_t        serial;      /* its batch's, taken when the batch opens */
  uint64_t        givenBefore; /* the queue's given serial before the batch opened */
  bool            pending;
} GPUTransferSlotVk;

struct GPUQueueVk {
  GPUQueue           *queue;
  GPUCommandBufferVk *commands;
  GPUCommandBufferVk *freeCommands;
  GPUCommandBufferVk *pendingHead;
  GPUCommandBufferVk *pendingTail;
  GPUBuffer          *readbackStaging;
  GPUTransferSlotVk   transferSlots[GPU_VK_TRANSFER_SLOT_COUNT];
  VkQueue             queRaw;
  VkCommandPool       commandPool;
#if defined(_WIN32) || defined(WIN32)
  HANDLE              worker;
  CRITICAL_SECTION    poolLock;
  CRITICAL_SECTION    submitLock;       /* every VkQueue call (recursive: the public queue lock too) */
  CRITICAL_SECTION    transferLock;     /* the transfer slots' staging against GPUTrimDevice (vk_trimTransfers) */
  CONDITION_VARIABLE  pendingCondition;
#else
  pthread_t           worker;
  pthread_mutex_t     poolLock;
  pthread_mutex_t     submitLock;       /* every VkQueue call (recursive: the public queue lock too) */
  pthread_mutex_t     transferLock;     /* the transfer slots' staging against GPUTrimDevice (vk_trimTransfers) */
  pthread_cond_t      pendingCondition;
#endif
  uint32_t            familyIndex;
  uint32_t            queueIndex;
  uint32_t            timestampValidBits;
  uint32_t            commandCount;
  uint32_t            inFlightCount;
  uint32_t            activeTransferSlot;
  uint32_t            nextTransferSlot;
  uint64_t            readbackCapacity;
  uint32_t            transfersSinceLarge; /* transfer batches begun since one needed large staging */
  uint32_t            lost; /* atomic: hung past the hang limit; what was in flight abandoned, nothing runs after */
  double              timestampPeriodNs;
  bool                stopping;
  bool                workerStarted;
  bool                transferOpen;
  bool                transferUpload;
};

typedef struct GPUSurfaceVk {
  void        *metalLayer;
  void        *shown;      /* appleWatchView's: frames only while the system shows the view */
  VkInstance   inst;
  VkSurfaceKHR surface;
  uint32_t     formats[GPU_FORMAT_COUNT];
  uint32_t     presentModes[GPU_PRESENT_MODE_IMMEDIATE + 1u];
} GPUSurfaceVk;

struct GPUFrameSyncVk {
  GPUSwapchainVk *swapchain;
  VkSemaphore     imageAvailable;
  VkFence         fence;
  uint32_t        pendingCommandCount;
};

struct GPUTextureViewVk {
  GPUSwapchainVk    *swapchain;
  GPUTextureVk      *texture;
  VkImageLayout     *layout;
  VkDevice           device;
  VkImage            image;
  VkImageView        view;
  VkFramebuffer      framebuffer;
  GPURetired         retired;
  VkExtent2D         extent;
  VkImageLayout      localLayout;
  VkImageAspectFlags aspect;
  uint32_t           imageIndex;
  uint32_t           baseMip;
  uint32_t           mipCount;
  uint32_t           baseLayer;
  uint32_t           layerCount;
};

typedef struct GPUSamplerVk {
  GPUDeviceVk *gpuDevice;
  GPURetired   retired;
  VkDevice     device;
  VkSampler    sampler;
} GPUSamplerVk;

typedef struct GPUShaderLayoutVk {
  GPUPipelineLayoutVk  *baseLayout;
  VkSampler            *samplers;
  VkDevice              device;
  VkPipelineLayout      layout;
  VkDescriptorSetLayout samplerLayout;
  VkDescriptorSetLayout emptyLayout;
  VkDescriptorPool      samplerPool;
  VkDescriptorSet       samplerSet;
  VkShaderStageFlags    pushStages;
  uint32_t              samplerCount;
  uint32_t              samplerGroup;
  bool                  ownsLayout;
  bool                  descriptorBuffer;
} GPUShaderLayoutVk;

#if defined(VK_KHR_acceleration_structure) && \
    defined(VK_KHR_ray_tracing_pipeline)
typedef struct GPURayTracingPipelineVk {
  GPUShaderLayoutVk shaderLayout;
  GPUDeviceVk      *gpuDevice;
  GPURetired        retired;
  VkDevice          device;
  VkPipeline        pipeline;
  uint32_t          groupHandleSize;
  uint32_t          groupHandleAlignment;
  uint32_t          groupBaseAlignment;
} GPURayTracingPipelineVk;
#endif

typedef struct GPURenderPipelineVk {
  GPUShaderLayoutVk shaderLayout;
  GPUDeviceVk      *gpuDevice;
  GPURetired        retired;
  VkDevice          device;
  VkPipeline        pipeline;
  VkRenderPass      renderPass;
} GPURenderPipelineVk;

typedef struct GPUComputePipelineVk {
  GPUShaderLayoutVk shaderLayout;
  GPUDeviceVk      *gpuDevice;
  GPURetired        retired;
  VkDevice          device;
  VkPipeline        pipeline;
} GPUComputePipelineVk;

struct GPUSwapchainVk {
  GPUDevice        *gpuDevice;
  GPUSwapchain     *gpuSwapchain;
  GPUQueueVk       *queue;
  GPUSurfaceVk     *surface;
  VkImage          *images;
  VkImageView      *imageViews;
  VkFramebuffer    *framebuffers;
  GPUTexture       *textures;
  GPUTextureView   *textureViews;
  GPUTextureViewVk *nativeViews;
  GPUFrameSyncVk   *frameSync;
  VkSemaphore      *renderFinished;
  VkDevice          device;
  VkPhysicalDevice  physicalDevice;
  VkSwapchainKHR    swapchain;
  VkRenderPass      renderPasses[3][2];
  GPUFrame          frame;
  uint64_t          nextPresentId;
  uint64_t          lastPresentId;
  VkFormat          format;
  VkExtent2D        extent;
  uint32_t          imageCount;
  uint32_t          requestedImageCount;
  uint32_t          frameIndex;
  uint32_t          acquiredImageIndex;
  uint32_t          inFlightCommandCount;
  GPUFormat         gpuFormat;
  GPUPresentMode    presentMode;
  bool              frameActive;
  bool              frameScheduled;
  bool              frameSubmitted;
  bool              imageAcquired;   /* a paced frame acquires at its first use */
  bool              imageHeld;       /* the acquired image of a frame refused its submit: the next frame's */
  struct GPUPresenterVk *presenter; /* presents off the submitting thread; NULL: in the submit */
  struct GPUFrameFeedback *timingFeedbacks[GPU_VK_TIMING_RING]; /* by present id, oldest first */
  uint32_t          timingIds[GPU_VK_TIMING_RING];
  uint32_t          timingHead;
  uint32_t          timingCount;
  uint32_t          timingNextId;
};

typedef struct GPUConstantSizeVk {
  uint32_t id;
  uint32_t size;
} GPUConstantSizeVk;

typedef struct GPUShaderLibraryVk {
  VkDevice           device;
  VkShaderModule     module;
  GPUConstantSizeVk *constantSizes; /* the spec constants of 1, 2 or 8 bytes */
  uint32_t           constantSizeCount;
} GPUShaderLibraryVk;

GPU_HIDE
void
vk_fillSamplerInfo(const GPUSamplerDesc *desc, VkSamplerCreateInfo *outInfo);

GPU_HIDE
void
vk_fillStaticSamplerInfo(const GPUStaticSamplerDesc *desc,
                         VkSamplerCreateInfo        *outInfo);

GPU_HIDE
GPUResult
vk_createShaderLayout(GPUDevice              *device,
                      GPUPipelineLayout      *layout,
                      const GPUShaderLibrary  *library,
                      const GPUShaderEntrySet *entries, /* NULL: every entry */
                      GPUShaderLayoutVk       *outLayout);

GPU_HIDE
void
vk_destroyShaderLayout(GPUShaderLayoutVk *layout);

GPU_HIDE
void
vk_invalidateClassicFramebuffers(GPUDeviceVk *device, VkImageView view);

GPU_HIDE
void
vk_destroyClassicRenderTargets(GPUDeviceVk *device);

GPU_HIDE
void
vk_bindShaderSamplers(VkCommandBuffer          command,
                      VkPipelineBindPoint      bindPoint,
                      const GPUShaderLayoutVk *layout);

GPU_HIDE
bool
vk_formatFromGPU(GPUFormat format, VkFormat *outFormat);

/* a surface's formats and present modes, read into the caller's arrays with one call each when they fit (the
   count-then-fill pair is a compositor round trip a call on some platforms), else onto the heap: *outFormats and
   *outModes are the given arrays or heap ones, freed by vk_freeSurfaceLists */
GPU_HIDE
bool
vk_getSurfaceLists(VkPhysicalDevice     physicalDevice,
                   VkSurfaceKHR         surface,
                   VkSurfaceFormatKHR  *formats,
                   uint32_t             formatCapacity,
                   VkPresentModeKHR    *modes,
                   uint32_t             modeCapacity,
                   VkSurfaceFormatKHR **outFormats,
                   uint32_t            *outFormatCount,
                   VkPresentModeKHR   **outModes,
                   uint32_t            *outModeCount);

GPU_HIDE
void
vk_freeSurfaceLists(VkSurfaceFormatKHR *formats,
                    VkSurfaceFormatKHR *localFormats,
                    VkPresentModeKHR   *modes,
                    VkPresentModeKHR   *localModes);

/* where a buffer lives: device-local memory (mapped as well when it's
 * host-visible anyway, as on most phones: queue writes and cached reads then
 * skip staging), host memory written by the host (coherent where offered),
 * host memory read back (cached where offered: uncached reads are slow), or
 * host memory the host reads through its mapping alone (coherent, since
 * nothing invalidates it; cached where offered) */

typedef enum VKBufferMemory {
  VK_BUFFER_DEVICE        = 0,
  VK_BUFFER_HOST_WRITE    = 1,
  VK_BUFFER_HOST_READ     = 2,
  VK_BUFFER_HOST_READBACK = 3
} VKBufferMemory;

GPU_HIDE
bool
vk_bufferMemoryType(GPUDevice             *device,
                    uint32_t               typeBits,
                    VKBufferMemory         memory,
                    uint32_t              *outIndex,
                    VkMemoryPropertyFlags *outFlags);

GPU_HIDE
bool
vk_findMemoryType(GPUDevice             *device,
                  uint32_t               typeBits,
                  VkMemoryPropertyFlags  required,
                  VkMemoryPropertyFlags  preferred,
                  uint32_t              *outIndex,
                  VkMemoryPropertyFlags *outFlags);

GPU_HIDE
uint32_t
vk_filterMemoryTypes(GPUDevice *device, uint32_t typeBits);

GPU_HIDE
GPUFormat
vk_formatToGPU(VkFormat format);

GPU_HIDE
void
vk_pipelineBarrier(GPUDeviceVk                 *device,
                   VkCommandBuffer              command,
                   VkPipelineStageFlags         srcStages,
                   VkPipelineStageFlags         dstStages,
                   uint32_t                     bufferBarrierCount,
                   const VkBufferMemoryBarrier *bufferBarriers,
                   uint32_t                     imageBarrierCount,
                   const VkImageMemoryBarrier  *imageBarriers);

/* a VkResult's enumerator name, for reports (impl/pipeline_cache.c) */
GPU_HIDE
const char*
vk_resultName(VkResult result);

/* a dependency over all memory, not one resource */
GPU_HIDE
void
vk_memoryBarrier(GPUDeviceVk         *device,
                 VkCommandBuffer      command,
                 VkPipelineStageFlags srcStages,
                 VkPipelineStageFlags dstStages,
                 VkAccessFlags        srcAccess,
                 VkAccessFlags        dstAccess);

GPU_HIDE
VkPipelineStageFlags
vk_barrierStages(const GPUDeviceVk *device, GPUPipelineStageMask stages);

GPU_HIDE
VkAccessFlags
vk_barrierAccess(GPUAccessMask access);

GPU_HIDE
VkAccessFlags
vk_bufferBarrierAccess(const GPUBuffer     *buffer,
                       GPUAccessMask        access,
                       GPUPipelineStageMask stages);

GPU_HIDE
VkImageLayout
vk_textureBarrierLayout(const GPUTexture *texture,
                        GPUAccessMask     access,
                        bool              source);

GPU_HIDE
void
vk_transitionView(VkCommandBuffer   command,
                  GPUTextureViewVk *view,
                  VkImageLayout     nextLayout);

GPU_HIDE
bool
vk_transitionTexture(VkCommandBuffer command,
                     GPUTextureVk   *texture,
                     uint32_t        baseMip,
                     uint32_t        mipCount,
                     uint32_t        baseLayer,
                     uint32_t        layerCount,
                     VkImageLayout   nextLayout);

#ifdef VK_KHR_copy_memory_indirect
GPU_HIDE
bool
vk_transitionTextureIndirectCopy(VkCommandBuffer command,
                                 GPUTextureVk   *texture,
                                 uint32_t        baseMip,
                                 uint32_t        mipCount,
                                 uint32_t        baseLayer,
                                 uint32_t        layerCount);
#endif

GPU_HIDE
bool
vk_transitionTextureBarrier(VkCommandBuffer      command,
                            GPUTextureVk        *texture,
                            uint32_t             baseMip,
                            uint32_t             mipCount,
                            uint32_t             baseLayer,
                            uint32_t             layerCount,
                            VkImageLayout        nextLayout,
                            VkPipelineStageFlags srcStages,
                            VkPipelineStageFlags dstStages,
                            VkAccessFlags        srcAccess,
                            VkAccessFlags        dstAccess);

GPU_HIDE
void
vk_setTextureLayout(GPUTextureVk *texture,
                    uint32_t      baseMip,
                    uint32_t      mipCount,
                    uint32_t      baseLayer,
                    uint32_t      layerCount,
                    VkImageLayout layout);

GPU_HIDE
bool
vk_restoreFrameFence(GPUSwapchainVk *swapchain, GPUFrameSyncVk *sync);

GPU_HIDE
bool
vk_waitFrameCompletion(GPUFrameSyncVk *sync);

GPU_HIDE
bool
vk_frameCompletionDone(GPUFrameSyncVk *sync);

GPU_HIDE
void
vk_settleAcquiredFrame(GPUSwapchainVk *swapchain);

/* the frame's present: queued for the swapchain's present thread, or made now
 * on `queue` (under its submit lock) without one; a watched frame's feedback */
GPU_HIDE
VkResult
vk_presentFrame(GPUSwapchainVk          *swapchain,
                GPUQueueVk              *queue,
                VkSemaphore              wait,
                uint32_t                 imageIndex,
                struct GPUFrameFeedback *feedback);

/* the swapchain to the caller alone, once every queued present is issued:
 * around an acquire, a present-wait, a resize or destroy (calls on one
 * swapchain are externally synchronized); nothing without a present thread */
GPU_HIDE
void
vk_swapchainClaim(GPUSwapchainVk *swapchain);

GPU_HIDE
void
vk_swapchainUnclaim(GPUSwapchainVk *swapchain);

/* nothing queued or in progress, looked at without waiting */
GPU_HIDE
bool
vk_presenterIdle(GPUSwapchainVk *swapchain);

GPU_HIDE
VkResult
vk_presentSwapchain(GPUSwapchainVk          *swapchain,
                    VkQueue                  queue,
                    VkSemaphore              waitSemaphore,
                    uint32_t                 imageIndex,
                    struct GPUFrameFeedback *feedback);

/* a VkQueue is used by one thread at a time: submits, presents and sparse
 * binds hold its queue's submit lock (recursive) */

GPU_HIDE
void
vk_queueSubmitLock(GPUQueueVk *queue);

GPU_HIDE
void
vk_queueSubmitUnlock(GPUQueueVk *queue);

GPU_HIDE
GPUResult
vk_beginTransfer(GPUQueue        *queue,
                 bool             upload,
                 uint64_t         sizeBytes,
                 uint64_t         minimumCapacity,
                 VkCommandBuffer *outCommand,
                 GPUBuffer      **outStaging,
                 uint64_t        *outOffset);

GPU_HIDE
GPUResult
vk_submitTransfer(GPUQueue *queue, bool wait);

GPU_HIDE
void
vk_abortTransfer(GPUQueue *queue);

GPU_HIDE
void
vk_trimTransfers(GPUQueue *queue);

GPU_HIDE
void
vk_trimCommandBuffers(GPUQueue *queue);

GPU_HIDE
void
vk_waitSwapchainIdle(GPUSwapchainVk *swapchain);

GPU_HIDE
void
vk_waitQueueInFlight(GPUQueue *queue);

GPU_HIDE
bool
vk_reserveCommandBuffers(GPUQueue *queue, uint32_t minimumCount);

GPU_HIDE
void
vk_resetQuerySet(GPUCommandBuffer *cmdb, GPUQuerySet *set);

#if GPU_BUILD_WITH_DEBUG_MARKERS

static inline GPUInstanceVk*
vk_debugInstance(GPUDevice *device) {
  return device && device->inst ? device->inst->_priv : NULL;
}

static inline bool
vk_beginDebugLabel(GPUDevice      *device,
                   VkCommandBuffer command,
                   const char     *label) {
  VkDebugUtilsLabelEXT info = {0};
  GPUInstanceVk       *instance;

  instance = vk_debugInstance(device);

  if (!deviceDebugMarkersEnabled(device) || !command
      || !label || label[0] == '\0' || !instance
      || !instance->CmdBeginDebugUtilsLabelEXT) {
    return false;
  }

  info.sType      = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
  info.pLabelName = label;
  instance->CmdBeginDebugUtilsLabelEXT(command, &info);

  return true;
}

static inline void
vk_endDebugLabel(GPUDevice *device, VkCommandBuffer command) {
  GPUInstanceVk *instance;

  instance = vk_debugInstance(device);

  if (command && instance && instance->CmdEndDebugUtilsLabelEXT) {
    instance->CmdEndDebugUtilsLabelEXT(command);
  }
}

static inline void
vk_setDebugName(GPUDevice   *device,
                VkObjectType objectType,
                uint64_t     objectHandle,
                const char  *label) {
  VkDebugUtilsObjectNameInfoEXT info = {0};
  GPUInstanceVk                *instance;
  GPUDeviceVk                  *deviceVk;

  instance = vk_debugInstance(device);
  deviceVk = device ? device->_priv : NULL;

  if (!deviceDebugMarkersEnabled(device) || objectHandle == 0u
      || !label || label[0] == '\0' || !instance || !deviceVk
      || !instance->SetDebugUtilsObjectNameEXT) {
    return;
  }

  info.sType        = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
  info.objectType   = objectType;
  info.objectHandle = objectHandle;
  info.pObjectName  = label;
  instance->SetDebugUtilsObjectNameEXT(deviceVk->device, &info);
}

#endif

/* iOS: the app in the background. The system refuses its GPU work, and
 * MoltenVK loses the device and the physical device to one refused command
 * buffer, its own included (an acquire's semaphore signal, a wait for idle):
 * nothing goes to MoltenVK there that would commit one, and what can't wait
 * fails alone (VK_ERROR_NOT_PERMITTED_EXT, a backend failure) */
static inline bool
vk_gpuRefused(void) {
#if defined(__APPLE__)
  return appleGPURefused();
#else
  return false;
#endif
}

/* no frame where the system doesn't show the view, or from the background */
static inline bool
vk_framesRefused(const GPUSwapchainVk *swapchain) {
#if defined(__APPLE__)
  return appleGPURefused() || (swapchain->surface && appleViewHidden(swapchain->surface->shown));
#else
  (void)swapchain;
  return false;
#endif
}

static inline void
vk_setSwapchainStatus(GPUSwapchainVk *swapchain, VkResult result) {
  GPUSwapchainStatus status;

  switch (result) {
    case VK_SUCCESS:
      status = GPU_SWAPCHAIN_STATUS_READY;
      break;
    case VK_SUBOPTIMAL_KHR:
      status = GPU_SWAPCHAIN_STATUS_SUBOPTIMAL;
      break;
    case VK_ERROR_OUT_OF_DATE_KHR:
      status = GPU_SWAPCHAIN_STATUS_OUT_OF_DATE;
      break;
    case VK_ERROR_SURFACE_LOST_KHR:
      status = GPU_SWAPCHAIN_STATUS_SURFACE_LOST;
      break;
    default:
      status = GPU_SWAPCHAIN_STATUS_UNAVAILABLE;
      break;
  }

  swapchainSetStatus(swapchain ? swapchain->gpuSwapchain : NULL, status);
}

#endif /* vk_common_h */
