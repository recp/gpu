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

#ifndef gpu_device_h
#define gpu_device_h
#ifdef __cplusplus
extern "C" {
#endif

#include "common.h"
#include "instance.h"
#include "cmdqueue.h"
#include "format.h"
#include "buffer.h"

typedef struct GPUAdapter GPUAdapter;
typedef struct GPUDevice  GPUDevice;

typedef enum GPUAdapterType {
  GPU_ADAPTER_TYPE_UNKNOWN    = 0,
  GPU_ADAPTER_TYPE_INTEGRATED = 1,
  GPU_ADAPTER_TYPE_DISCRETE   = 2,
  GPU_ADAPTER_TYPE_SOFTWARE   = 3
} GPUAdapterType;

typedef uint32_t GPUExecutionFlags;
enum {
  GPU_EXECUTION_GRAPHICS_BIT = 1u << 0,
  GPU_EXECUTION_COMPUTE_BIT  = 1u << 1
};

typedef struct GPUAdapterProperties {
  const char       *name;
  GPUBackend        backend;
  GPUAdapterType    type;
  GPUExecutionFlags executionFlags;
} GPUAdapterProperties;

typedef uint32_t GPUAdapterIdentityFlags;
enum {
  GPU_ADAPTER_IDENTITY_UUID_BIT        = 1u << 0,
  GPU_ADAPTER_IDENTITY_LUID_BIT        = 1u << 1,
  GPU_ADAPTER_IDENTITY_REGISTRY_ID_BIT = 1u << 2
};

typedef struct GPUAdapterIdentity {
  uint64_t                luid;
  uint64_t                registryID;
  GPUAdapterIdentityFlags validFlags;
  uint32_t                luidNodeMask;
  uint8_t                 deviceUUID[16];
} GPUAdapterIdentity;

typedef enum GPUPowerPreference {
  GPU_POWER_PREFERENCE_DEFAULT          = 0,
  GPU_POWER_PREFERENCE_LOW_POWER        = 1,
  GPU_POWER_PREFERENCE_HIGH_PERFORMANCE = 2
} GPUPowerPreference;

typedef enum GPUWorkload {
  GPU_WORKLOAD_DEFAULT  = 0,
  GPU_WORKLOAD_GRAPHICS = 1,
  GPU_WORKLOAD_COMPUTE  = 2,
  GPU_WORKLOAD_HYBRID   = 3
} GPUWorkload;

typedef void (*GPUAdapterRequestCallback)(GPUResult   result,
                                          GPUAdapter *adapter,
                                          void       *userData);

typedef void (*GPUDeviceRequestCallback)(GPUResult  result,
                                         GPUDevice *device,
                                         void      *userData);

typedef enum GPUDeviceErrorType {
  GPU_DEVICE_ERROR_VALIDATION = 0,
  GPU_DEVICE_ERROR_OUT_OF_MEMORY,
  GPU_DEVICE_ERROR_BACKEND,
  GPU_DEVICE_ERROR_LOST
} GPUDeviceErrorType;

typedef enum GPUDeviceLostReason {
  GPU_DEVICE_LOST_REASON_UNKNOWN = 0,
  GPU_DEVICE_LOST_REASON_REMOVED,
  GPU_DEVICE_LOST_REASON_RESET,
  GPU_DEVICE_LOST_REASON_HUNG,
  GPU_DEVICE_LOST_REASON_DRIVER_ERROR
} GPUDeviceLostReason;

typedef struct GPUDeviceErrorInfo {
  const char         *message;
  GPUResult           result;
  GPUDeviceErrorType  type;
  GPUDeviceLostReason lostReason;
} GPUDeviceErrorInfo;

typedef void (*GPUDeviceErrorCallback)(GPUDevice                *device,
                                       const GPUDeviceErrorInfo *error,
                                       void                     *userData);

typedef void (*GPUProc)(void);

typedef enum GPUFeature {
  GPU_FEATURE_COMPUTE             = 0,
  GPU_FEATURE_TIMESTAMPS          = 1,
  GPU_FEATURE_PIPELINE_STATISTICS = 2,
  GPU_FEATURE_INDIRECT_DRAW       = 3,
  GPU_FEATURE_MULTI_DRAW          = 4,

  /* every device: its own subgroups, or one lane wide in the stages without
   * them (GPULimits.subgroupStages); subgroup matrices with them, 8x8 ones
   * and larger ones whose sides are multiples of 8, 16 tiles at most (in 8x8
   * tiles; one lane holds a whole one) */
  GPU_FEATURE_SUBGROUPS           = 5,
  GPU_FEATURE_SHADER_F16          = 6,

  /* non-uniform indexing of fixed-size resource arrays: the device's own, or
   * branches over the elements where it can't index them. */
  GPU_FEATURE_DESCRIPTOR_INDEXING   = 7,
  GPU_FEATURE_MESH_SHADER           = 8,
  GPU_FEATURE_RAY_QUERY             = 9,
  GPU_FEATURE_VARIABLE_RATE_SHADING = 10,
  GPU_FEATURE_BINDLESS              = 11,
  GPU_FEATURE_SUBGROUP_MATRIX       = 12,

  /* 64-bit storage-buffer add/min/max atomics. */
  GPU_FEATURE_ATOMIC64                   = 13,
  GPU_FEATURE_RAY_TRACING_PIPELINE       = 14,
  GPU_FEATURE_PLACED_RESOURCES           = 15,
  GPU_FEATURE_SPARSE_TEXTURES            = 16,
  GPU_FEATURE_SPARSE_BUFFERS             = 17,
  GPU_FEATURE_SPARSE_EXPLICIT_PLACEMENT  = 18,
  GPU_FEATURE_SHADER_SUBGROUP_CLOCK      = 19,
  GPU_FEATURE_SHADER_DEVICE_CLOCK        = 20,
  GPU_FEATURE_COMPUTE_DERIVATIVES_QUADS  = 21,
  GPU_FEATURE_COMPUTE_DERIVATIVES_LINEAR = 22,
  GPU_FEATURE_BUFFER_DEVICE_ADDRESS      = 23,
  GPU_FEATURE_INDIRECT_MEMORY_COPY       = 24,

  GPU_FEATURE_INDIRECT_MEMORY_TO_TEXTURE_COPY = 25,

  GPU_FEATURE_EXECUTION_GRAPH             = 26,
  GPU_FEATURE_SAMPLER_FEEDBACK            = 27,
  GPU_FEATURE_INTERSECTION_FUNCTION_TABLE = 28,
  GPU_FEATURE_TEXTURE_VIEW_MIN_LOD        = 29,
  GPU_FEATURE_TENSOR_RESOURCES_EXT        = 30,
  GPU_FEATURE_ML_MODEL_EXT                = 31,
  GPU_FEATURE_BUFFER_HOST_MEMORY_EXT      = 32,
  GPU_FEATURE_BUFFER_TEXTURES             = 33,
  GPU_FEATURE_FRAME_PACER                 = 34,
  GPU_FEATURE_THREADED_UPLOADS            = 35,
  GPU_FEATURE_SWAPCHAIN_SCALE             = 36,
  GPU_FEATURE_SWAPCHAIN_COLOR_SPACE       = 37,
  GPU_FEATURE_SWAPCHAIN_TRANSACTIONS      = 38,
  GPU_FEATURE_MEMORYLESS_ATTACHMENTS      = 39,
  GPU_FEATURE_FRAMEBUFFER_FETCH           = 40,
  GPU_FEATURE_TILE_SHADERS                = 41,
  GPU_FEATURE_IMAGEBLOCKS                 = 42,
  GPU_FEATURE_FRAME_FEEDBACK              = 43,

  /* kernels may call USL's device_fence(): storage buffers released and
   * acquired at device scope, no execution barrier, so the workgroup that
   * counts last can read what the others wrote in the same dispatch. USL
   * answers it for the device's shader target (WGSL has none); every device
   * whose target has it has it enabled, asked for or not. USL decides
   * #available(device_fence) when source becomes bytecode, so bytecode made
   * with the fence compiles only where this is enabled */
  GPU_FEATURE_DEVICE_FENCE                = 44,

  /* the GPU has units that multiply matrices, and USL's tensor products run
   * on them. on others they are loops, which are fastest with other sizes of
   * tiles. a device with the units has it enabled, asked for or not */
  GPU_FEATURE_TENSOR_UNITS_EXT            = 45,

  /* the device's ray generation shaders move at USL's reorder_hit and
   * reorder_hint, so that rays likely to run the same code run together. on
   * others both do nothing, and the results are the same. a device that moves
   * them has it enabled with GPU_FEATURE_RAY_TRACING_PIPELINE, asked for or
   * not */
  GPU_FEATURE_SHADER_REORDER              = 46,

  /* the device has an operation of its own for a matrix times a vector, and
   * USL's matrix_vector_mad runs on it in every stage (on halves with
   * GPU_FEATURE_SHADER_F16). on others it is loops with the same results. a
   * device with the operation has it enabled, asked for or not */
  GPU_FEATURE_MATRIX_VECTOR               = 47
} GPUFeature;

/* GPUIsFeatureEnabled reads immutable device state and may run on any thread
 * while the device lives. unless a header explicitly permits concurrency,
 * serialize calls that mutate an object and its owning device state. command
 * recording, uploader/queue concurrency and frame/presentation ownership are
 * specified in cmdqueue.h, uploader.h, frame.h and swapchain.h. destruction and
 * runtime/transient configuration require all users of the device to be idle.
 */

typedef struct GPUFeatureSet {
  const GPUFeature *pFeatures;
  uint32_t          featureCount;
} GPUFeatureSet;

typedef struct GPUAdapterRequestOptions {
  GPUChainedStruct   chain;
  const GPUFeature  *pRequiredFeatures;
  uint32_t           requiredFeatureCount;
  GPUPowerPreference powerPreference;
  GPUWorkload        workload;
} GPUAdapterRequestOptions;

typedef struct GPUQueueRequest {
  GPUQueueFlagBits type;
  uint32_t         count;
} GPUQueueRequest;

typedef struct GPUDeviceQueueCreateInfo {
  GPUChainedStruct       chain;
  const GPUQueueRequest *pRequests;
  uint32_t               requestCount;
} GPUDeviceQueueCreateInfo;

typedef struct GPUDeviceCreateInfo {
  GPUChainedStruct         chain;
  const char              *label;
  GPUFeatureSet            required;
  GPUFeatureSet            optional;
  GPUDeviceQueueCreateInfo queues;
} GPUDeviceCreateInfo;

/* what GPU-C emulates on a device, for callers that would pick another
 * algorithm on an emulated path (GPULimits.emulated, a device's: its adapter's
 * capabilities leave it 0). a bit set: the feature runs through USL's and
 * GPU-C's emulation, at the cost it names; clear: the device's own, or the
 * feature is off (GPUIsFeatureEnabled). elsewhere: subgroups one lane wide
 * by stage (GPULimits.subgroupStages), read-write storage textures by format
 * (GPUFormatCapabilities.storageReadWrite), subgroup matrices by shape
 * (GPUSubgroupMatrixPropertiesEXT.emulated) */
typedef uint32_t GPUEmulationFlags;
enum {
  /* GPU_FEATURE_DESCRIPTOR_INDEXING: an array read by a computed index
   * branches over its elements, each read by a constant there (a sample's
   * level from the quad's derivatives, taken before the branches); about N
   * tests and the elements the invocations take, for an array of N */
  GPU_EMULATION_DESCRIPTOR_INDEXING_BIT = 1u << 0,

  /* with the bit above: a depth compare by a computed index compares every
   * element where the sample was and picks one (no compare at a level here;
   * WebGPU's depth textures, every sample), N for an array of N */
  GPU_EMULATION_COMPARE_LEVEL_BIT       = 1u << 1,

  /* GPU_FEATURE_SUBGROUP_MATRIX: no matrix of the device's own (none, or
   * kernels one lane wide): each is held in registers, its multiply-adds
   * over the subgroup's lanes or in one */
  GPU_EMULATION_SUBGROUP_MATRIX_BIT     = 1u << 2,

  /* GPU_FEATURE_IMAGEBLOCKS: imageblocks in device memory, tile kernels as
   * compute dispatches, fragments ordered by the device's interlock
   * (GPULimits.imageblockFragments) */
  GPU_EMULATION_IMAGEBLOCKS_BIT         = 1u << 3,

  /* an integer texture sampled through a runtime sampler: the sampler's
   * address modes and level range read from a word the bind group holds, the
   * texel loaded */
  GPU_EMULATION_INTEGER_SAMPLES_BIT     = 1u << 4
};

typedef struct GPULimits {
  uint32_t maxBindGroups;
  uint32_t maxBindingsPerGroup;
  uint32_t maxDynamicUniformBuffers;
  uint32_t maxDynamicStorageBuffers;
  uint64_t minUniformBufferOffsetAlignment;
  uint64_t minStorageBufferOffsetAlignment;
  uint32_t maxColorAttachments;
  uint32_t maxComputeWorkgroupSizeX;
  uint32_t maxComputeWorkgroupSizeY;
  uint32_t maxComputeWorkgroupSizeZ;
  uint32_t maxPushConstantSizeBytes;
  uint32_t maxSamplerAnisotropy;
  uint32_t minSubgroupSize;
  uint32_t maxSubgroupSize;
  uint64_t minTexelBufferOffsetAlignment; /* GPU_BINDING_TEXEL_BUFFER offsets */
  uint32_t maxTexelBufferElements;        /* texels in one texel buffer view; 0: none */

  /* the stages whose subgroups are the device's own, min/maxSubgroupSize
   * theirs. GPU_FEATURE_SUBGROUPS runs the others' one lane wide: a subgroup
   * of one invocation, its size 1, its lane 0, a shuffle reading its own
   * value. none: every stage's, and the sizes 1 */
  GPUShaderStageFlags subgroupStages;

  /* GPU-C's emulations on the device (GPU_EMULATION_*); a device's alone */
  GPUEmulationFlags   emulated;

  /* GPU_FEATURE_IMAGEBLOCKS: fragments may read and write imageblocks, in
   * raster order (tile memory, or device memory and the device's interlock:
   * GPU_EMULATION_IMAGEBLOCKS_BIT); false: tile kernels alone, the
   * fragments' pipelines refused. a device's alone */
  bool                imageblockFragments;
} GPULimits;

typedef struct GPUAdapterCapabilities {
  GPUFeatureSet supported;
  GPULimits     limits;
} GPUAdapterCapabilities;

typedef struct GPUDeviceCapabilities {
  GPUFeatureSet enabled;
  GPULimits     limits;
} GPUDeviceCapabilities;

typedef uint32_t GPUSampleCountFlags;
enum {
  GPU_SAMPLE_COUNT_1_BIT = 1u << 0,
  GPU_SAMPLE_COUNT_2_BIT = 1u << 1,
  GPU_SAMPLE_COUNT_4_BIT = 1u << 2,
  GPU_SAMPLE_COUNT_8_BIT = 1u << 3
};

typedef struct GPUFormatCapabilities {
  GPUSampleCountFlags supportedSampleCounts;
  bool                sampled;
  bool                filterable;
  bool                storage;          /* storage texture usage: read-only and write-only bindings */
  bool                colorAttachment;
  bool                blendable;
  bool                depthStencil;
  bool                storageReadWrite; /* native read-write bindings; GPU-C emulates the rest it can */
  bool                texelBuffer;      /* readable through a texel buffer view (GPU_BINDING_TEXEL_BUFFER) */
} GPUFormatCapabilities;

typedef struct GPUCacheStats {
  uint64_t bindGroupHits;
  uint64_t bindGroupMisses;
  uint64_t bindGroupCollisions;
  uint64_t pipelineHits;
  uint64_t pipelineMisses;
  uint64_t pipelineCompiles;
} GPUCacheStats;

/* the pipelines the device made (GPUCreate*Pipeline*, GPUCreateExecutionGraphEXT)
 * whose entries run an emulated path, as USL marks each entry for the device's
 * target (GPULimits.emulated's kinds): a pipeline counts once in each kind any
 * of its entries emulates. unknown: those with an entry from an artifact made
 * before USL recorded computed indices, counted apart from the kinds (whether
 * it indexes or compares by them isn't known; its other kinds are counted).
 * GPUResetStats clears them */
typedef struct GPUEmulationStats {
  uint64_t pipelines;          /* every pipeline made */
  uint64_t emulatedPipelines;  /* those with any kind below */
  uint64_t descriptorIndexing; /* GPU_EMULATION_DESCRIPTOR_INDEXING_BIT */
  uint64_t compareLevel;       /* GPU_EMULATION_COMPARE_LEVEL_BIT */
  uint64_t subgroupMatrix;     /* GPU_EMULATION_SUBGROUP_MATRIX_BIT */
  uint64_t imageblocks;        /* GPU_EMULATION_IMAGEBLOCKS_BIT */
  uint64_t integerSamples;     /* GPU_EMULATION_INTEGER_SAMPLES_BIT */
  uint64_t unknown;
} GPUEmulationStats;

typedef enum GPUValidationMode {
  GPU_VALIDATION_OFF   = 0,
  GPU_VALIDATION_BASIC = 1,
  GPU_VALIDATION_FULL  = 2
} GPUValidationMode;

typedef struct GPURuntimeConfig {
  GPUChainedStruct  chain;
  GPUValidationMode validationMode;
  bool              enableDebugMarkers;
  bool              enableVerboseLogs;
  bool              enableStats;

  /* opt-in hang limit: work submitted while it is set is watched, and a
   * queue whose oldest unfinished submission has made no progress for this
   * long (counted from the queue's previous completion, or from the submit
   * if the queue was idle; semaphore waits included) is lost, as when the
   * system gives up on it: its waits return GPU_ERROR_DEVICE_LOST, later
   * submits fail, and the device reports GPU_DEVICE_ERROR_LOST with
   * GPU_DEVICE_LOST_REASON_HUNG. The caller promises that no submission
   * runs longer: long work and an endless kernel look the same. A device
   * with such a queue is let go by GPUDestroyDevice, not destroyed, where
   * its API can't destroy what work may still use (Vulkan, Direct3D 12):
   * what the GPU may still hold stays until the process ends. 0: off.
   * GPUConfigureRuntime returns GPU_ERROR_UNSUPPORTED on backends that
   * can't watch their queues (CUDA, WebGPU) */
  uint64_t          hangLimitNs;
} GPURuntimeConfig;

typedef struct GPUTransientAllocatorConfig {
  GPUChainedStruct chain;
  uint64_t         ringBytesPerFrame;
  uint64_t         chunkBytes;
  uint32_t         framesInFlight;
  bool             allowChunkFallback;
} GPUTransientAllocatorConfig;

typedef struct GPUTransientBufferSlice {
  GPUBuffer *buffer;
  void      *cpuPtr;
  uint64_t   offset;
  uint64_t   sizeBytes;
} GPUTransientBufferSlice;

typedef struct GPUFrameStats {
  double   cpuEncodeMs;
  double   gpuFrameMs;
  uint32_t drawCalls;
  uint32_t requestedStateCalls;
  uint32_t emittedStateCalls;
  uint32_t requestedBindCalls;
  uint32_t emittedBindCalls;
  uint64_t hotPathAllocCount;
  uint64_t hotPathAllocBytes;
  uint64_t hotPathFreeCount;
  uint64_t hotPathFreeBytes;
} GPUFrameStats;

typedef struct GPUAllocatorStats {
  uint64_t ringCapacityBytes;
  uint64_t ringUsedBytes;
  uint64_t ringHighWaterBytes;
  uint64_t ringWrapCount;
  uint64_t uploadStallCount;
} GPUAllocatorStats;

GPU_EXPORT
GPUResult
GPUEnumerateAdapters(GPUInstance *inst,
                     uint32_t    *inoutAdapterCount,
                     GPUAdapter **outAdapters);

GPU_EXPORT
GPUResult
GPURequestAdapter(GPUInstance                    *inst,
                  const GPUAdapterRequestOptions *options,
                  GPUAdapterRequestCallback       callback,
                  void                           *userData);

GPU_EXPORT
GPUResult
GPUGetAdapterProperties(const GPUAdapter     *adapter,
                        GPUAdapterProperties *outProps);

GPU_EXPORT
GPUResult
GPUGetAdapterIdentity(const GPUAdapter   *adapter,
                      GPUAdapterIdentity *outIdentity);

GPU_EXPORT
GPUResult
GPUAdaptersSharePhysicalDevice(const GPUAdapter *first,
                               const GPUAdapter *second,
                               bool             *outSameDevice);

GPU_EXPORT
GPUResult
GPUGetAdapterCapabilities(const GPUAdapter       *adapter,
                          GPUAdapterCapabilities *outCaps);

GPU_EXPORT
GPUResult
GPUGetDeviceCapabilities(const GPUDevice       *device,
                         GPUDeviceCapabilities *outCaps);

/* the backend the device runs on, its adapter's (GPUAdapterProperties.backend), for a caller holding only the
 * device; GPU_BACKEND_DEFAULT for NULL */
GPU_EXPORT
GPUBackend
GPUGetDeviceBackend(const GPUDevice *device);

GPU_EXPORT
GPUResult
GPUGetFormatCapabilities(const GPUAdapter      *adapter,
                         GPUFormat              format,
                         GPUFormatCapabilities *outCaps);

GPU_EXPORT
GPUResult
GPUGetCacheStats(GPUDevice *device, GPUCacheStats *outStats);

GPU_EXPORT
GPUResult
GPUGetEmulationStats(GPUDevice *device, GPUEmulationStats *outStats);

GPU_EXPORT
GPUResult
GPUConfigureRuntime(GPUDevice *device, const GPURuntimeConfig *config);

GPU_EXPORT
GPUResult
GPUSetDeviceErrorCallback(GPUDevice             *device,
                          GPUDeviceErrorCallback callback,
                          void                  *userData);

GPU_EXPORT
GPUResult
GPUConfigureTransientAllocator(GPUDevice                         *device,
                               const GPUTransientAllocatorConfig *config);

GPU_EXPORT
GPUResult
GPUAllocateTransientBuffer(GPUDevice               *device,
                           GPUBufferUsageFlags      usage,
                           uint64_t                 sizeBytes,
                           uint64_t                 alignment,
                           GPUTransientBufferSlice *outSlice);

GPU_EXPORT
GPUResult
GPUGetLastFrameStats(GPUDevice *device, GPUFrameStats *outStats);

GPU_EXPORT
GPUResult
GPUGetAllocatorStats(GPUDevice *device, GPUAllocatorStats *outStats);

GPU_EXPORT
void
GPUResetStats(GPUDevice *device);

GPU_EXPORT
bool
GPUIsFeatureSupported(const GPUAdapter *adapter, GPUFeature feature);

GPU_EXPORT
bool
GPUIsFeatureEnabled(const GPUDevice *device, GPUFeature feature);

GPU_EXPORT
GPUProc
GPUGetProcAddr(GPUDevice *device, const char *name);

GPU_EXPORT
GPUResult
GPUCreateDevice(GPUAdapter                *adapter,
                const GPUDeviceCreateInfo *info,
                GPUDevice                **outDevice);

GPU_EXPORT
GPUResult
GPURequestDevice(GPUAdapter                *adapter,
                 const GPUDeviceCreateInfo *info,
                 GPUDeviceRequestCallback   callback,
                 void                      *userData);

/*! returns an instance-owned adapter selected for general use. */
GPU_EXPORT
GPUAdapter*
GPUGetAutoSelectedAdapter(GPUInstance *inst);

GPU_EXPORT
GPUDevice*
GPUCreateDeviceWithDefaultQueues(GPUAdapter *adapter);

/*! returns queue bits created and usable on this device. */
GPU_EXPORT
GPUQueueFlagBits
GPUGetAvailableQueueBits(GPUDevice *__restrict device);

GPU_EXPORT
void
GPUDestroyDevice(GPUDevice *__restrict device);

/* GPUQueueWaitIdle on every queue of the device. */
GPU_EXPORT
GPUResult
GPUDeviceWaitIdle(GPUDevice *__restrict device);

typedef enum GPUTrimFlags {
  GPU_TRIM_DEFAULT = 0u, /* the newest empty block of each kind stays for what's made next */
  GPU_TRIM_ALL     = 1u  /* every empty block goes, and what the queues keep for their next work (below): a burst
                            of work over, nothing like it expected soon */
} GPUTrimFlags;

/* the device's pooled memory given back where nothing lives in it any more: Vulkan's and D3D12's memory blocks,
 * CUDA's pooled ranges, Metal's heaps, none of whose resources is alive or still used by work given to a queue (a
 * destroyed resource's range goes back only once the GPU is past it). With GPU_TRIM_ALL also the queues' staging
 * for writes the GPU is done with and the memory idle command buffers keep for recording (Metal 4's command
 * allocators, Vulkan's command pools, D3D12's command allocators): the next work makes them again. A queue that is
 * beginning or ending a batch of writes meanwhile keeps its staging. GPUDeviceWaitIdle trims too, with the
 * default; this doesn't wait for anything. Any thread. Nothing to do on backends without pools */
GPU_EXPORT
void
GPUTrimDevice(GPUDevice *__restrict device, GPUTrimFlags flags);

#ifdef __cplusplus
}
#endif
#endif /* gpu_device_h */
