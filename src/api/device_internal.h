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

#ifndef gpu_device_internal_h
#define gpu_device_internal_h

#include "adapter_internal.h"
#include "../common.h"

#if !GPU_BUILD_WITH_DEBUG_MARKERS
#  define deviceDebugMarkersEnabled(device) false
#  define deviceDebugLabel(device, label) NULL
#endif

#if !GPU_BUILD_WITH_VALIDATION
#  define deviceValidationEnabled(device) false
#  define deviceRecordValidationError(device, message) ((void)0)
#endif

typedef struct GPUTransientChunk {
  GPUBuffer                *buffer;
  void                     *cpuPtr;
  struct GPUTransientChunk *next;
  uint64_t                  sizeBytes;
  uint64_t                  offset;
  GPUBufferUsageFlags       usage;
  uint32_t                  frameIndex;
  bool                      cpuPtrOwned;
} GPUTransientChunk;

typedef struct GPUPipelineCache GPUPipelineCache;

typedef struct GPUMeshLimits {
  uint32_t taskWorkgroupSize[3];
  uint32_t meshWorkgroupSize[3];
  uint32_t maxTaskWorkgroupInvocations;
  uint32_t maxMeshWorkgroupInvocations;
  uint32_t maxPayloadSizeBytes;
  uint32_t maxOutputVertices;
  uint32_t maxOutputPrimitives;
} GPUMeshLimits;

typedef struct GPURayTracingLimits {
  uint64_t maxDispatchCount;
  uint32_t maxDispatchSize[3];
  uint32_t maxRecursionDepth;
  uint32_t maxHitAttributeSizeBytes;
} GPURayTracingLimits;

/* 8- and 16-bit data a device keeps narrow, by class (USL's spv_* storage
 * atoms); storage buffers' 16-bit is uslStorageF16, stage I/O uslIOF16 */
enum {
  GPU_USL_NARROW_UNIFORM16 = 1u << 0,
  GPU_USL_NARROW_PUSH16    = 1u << 1,
  GPU_USL_NARROW_STORAGE8  = 1u << 2,
  GPU_USL_NARROW_UNIFORM8  = 1u << 3,
  GPU_USL_NARROW_PUSH8     = 1u << 4
};

/* subgroup operations compute stages have, for USL's own use (its spv_*
 * subgroup atoms: packed 8/16-bit stores paired across lanes), apart from
 * GPU_FEATURE_SUBGROUPS an app enables for its own shaders */
enum {
  GPU_USL_SUBGROUP_BALLOT  = 1u << 0,
  GPU_USL_SUBGROUP_SHUFFLE = 1u << 1
};

/* 64-bit types a device's shaders run natively, for USL: on a target that
 * names its device, a type without its bit is emulated in 32-bit words */
enum {
  GPU_USL_WIDE_INT64 = 1u << 0,
  GPU_USL_WIDE_F64   = 1u << 1,

  /* native 8/16-bit integer arithmetic (uslNarrowInt): USL emulates the
   * others in 32-bit values */
  GPU_USL_INT8  = 1u << 0,
  GPU_USL_INT16 = 1u << 1
};

/* fragments ordered per pixel on a device (uslRasterOrder): USL's
 * raster_order atom (Metal's raster order groups, Vulkan's pixel interlock,
 * D3D12's rasterizer-ordered views); per sample besides (Vulkan's sample
 * interlock): spv_fragment_shader_sample_interlock */
enum {
  GPU_USL_RASTER_ORDER_PIXEL  = 1u << 0,
  GPU_USL_RASTER_ORDER_SAMPLE = 1u << 1
};

/* subgroup matrices for USL (uslMatrix): the backend's own (USL's
 * subgroup_matrix atom); 8x8 held in registers though where the device lacks
 * some of those forms (uslMatrixForms the ones it has: USL's
 * USL_SUBGROUP_MATRIX_FORMS_ATOM_PREFIX, USL_SUBGROUP_MATRIX_EMULATED_ATOM
 * where it has none); every subgroup uslMatrixLanes wide, not at least */
enum {
  GPU_USL_MATRIX_OWN          = 1u << 0,
  GPU_USL_MATRIX_IN_REGISTERS = 1u << 1,
  GPU_USL_MATRIX_EXACT_LANES  = 1u << 2
};

/* the 8x8x8 forms (subgroup.c) an adapter's backend has of its own, as bits */
uint32_t
gpuSubgroupMatrixOwnForms(const GPUAdapter *adapter);

/* those forms as USL's USL_SUBGROUP_MATRIX_FORM bits */
uint32_t
gpuSubgroupMatrixUSLForms(uint32_t forms);

struct GPUDevice {
  GPUInstance                *inst;
  GPUAdapter                 *adapter;
  GPUApi                     *_api;
  void                       *_priv;
  GPUBuffer                  *transientBuffer;
  GPUTransientChunk          *transientChunks;
  GPUFence                  **transientFrameFences;
  GPUPipelineCache           *_pipelineCaches;
  GPUPipelineCache           *_defaultPipelineCache;
  void                       *_compilePool;
  void                       *_pipelineCacheLock;
  void                       *_bindGroupCache;
  void                       *_blitContext;
  void                       *transientCpuPtr;
  GPUDeviceErrorCallback      errorCallback;
  void                       *errorUserData;
  GPUFeatureSet               enabledFeatures;
  GPUCacheStats               cacheStats;
  GPUEmulationStats           emulationStats;
  GPUVRSCapabilitiesEXT       vrsCapabilities;
  GPURayTracingLimits         rayTracingLimits;
  GPUMeshLimits               meshLimits;
  GPURuntimeConfig            runtimeConfig;
  GPUFrameStats               currentFrameStats;
  GPUFrameStats               lastFrameStats;
  GPUAllocatorStats           allocatorStats;
  GPUTransientAllocatorConfig transientConfig;
  uint64_t                    enabledFeatureMask;
  uint64_t                    transientFrameOffset;
  uint64_t                    transientFrameStride;
  uint64_t                    _nextPipelineCompileId;
  uint64_t                    _completedGPUFrameTimeBits;
  GPUQueueFlagBits            queueFamilies;
  GPUBufferUsageFlags         transientBufferUsage;
  uint32_t                    uslTargetProfile;
  uint32_t                    uslTargetArchitecture;
  uint32_t                    uslTargetVersion;
  uint32_t                    transientFrameIndex;
  uint32_t                    deviceLostReported;
  uint8_t                     uslFloatPreserve; /* f16/f32/f64 bits */
  uint8_t                     uslFma; /* same width bits, enabled native fma */
  uint8_t                     uslDenormPreserve;
  uint8_t                     uslRoundingRTE;
  uint8_t                     uslFloatAtomicAdd; /* buffer/workgroup bits, enabled on the device */
  bool                        uslFloatControls2;
  bool                        uslHalfRoundtrip;
  bool                        uslQualcommCompiler; /* its quirk atoms: spirv_bare_conversions, spirv_guard_mul_shift */
  bool                        uslTexelReads;       /* USL_TEXEL_READS_ATOM: read-only arrays through texel views */
  uint32_t                    uslTexelMaxElements; /* texel reads: a bound range past the views' limits runs the */
  uint32_t                    uslTexelAlignment;   /* plain module (descr/descriptor.c, compute.c) */
  bool                        uslStorageF16;
  uint8_t                     uslNarrowStorage; /* GPU_USL_NARROW_*: classes keeping 8/16-bit data narrow */
  uint8_t                     uslSubgroupOps;   /* GPU_USL_SUBGROUP_* */
  bool                        uslNoSubgroupHalves; /* Vulkan: none of its group operations takes halves */
  bool                        uslIntegerDot;    /* packed 4x8-bit dots enabled: OpSDot, OpUDot */
  bool                        uslHitObjects;    /* USL_SPV_REORDER_ATOM: hit objects enabled, moved or not */
  bool                        uslMatrixVector;  /* USL_SPV_VECTOR_ATOM: cooperative vectors enabled */
  uint8_t                     uslWide64;        /* GPU_USL_WIDE_* */
  uint8_t                     uslNarrowInt;     /* GPU_USL_INT8, GPU_USL_INT16 */
  uint8_t                     uslRasterOrder;   /* GPU_USL_RASTER_ORDER_* */
  uint8_t                     uslMatrix;        /* GPU_USL_MATRIX_* */
  uint8_t                     uslMatrixLanes;   /* the least subgroup width, 1 to 64; 0: no matrices */
  uint32_t                    uslMatrixForms;   /* GPU_USL_MATRIX_IN_REGISTERS: the device's own 8x8 forms, USL's bits */
  bool                        uslPortabilitySubset; /* VK_KHR_portability_subset: 64-bit division in words */
  bool                        uslIOF16;
  bool                        uslCubeGradFixup;
  bool                        uslTensorLoops;   /* Metal: the GPU would run the language's tensors on its cores */
  bool                        transientConfigured;
  bool                        transientFrameBegun;
  bool                        transientCpuPtrOwned;
  bool                        uslStorageExtAccess;
  bool                        uslStorageExtFormats;
  bool                        uslBoundedDescriptorIndexing;
  bool                        uslAdvancedTextureOps; /* USL_ADVANCED_TEXTURE_OPS_ATOM: D3D levelled compares, int samples */
  GPUShaderStageFlags         subgroupStages; /* SUBGROUPS enabled: the stages with the device's own, the
                                                 others one lane wide (USL_SUBGROUP_LANE_ATOM_PREFIX) */
  bool                        uslUntypedPointers;
  bool                        uslTensorMaps; /* tensor_maps: the backend describes a kernel's matrices to the copy engine */
  uint32_t                    uslCluster;    /* cluster_N beside it: groups along x that share what they copy; 0: none */
  GPUFeature                  enabledFeatureStorage[GPU_FEATURE_MATRIX_VECTOR + 1u];
  uint64_t                    imageBufferFormats; /* USL texel formats whose read-write images are buffers */
  uint64_t                    imageBufferWriteFormats; /* of those, no storage at all: write-only images too */
  uint64_t                    imageSampledReads; /* USL texel formats whose read-only images the shaders read as textures that sample */
  struct GPUImageBuffer      *_imageBuffers;
  void                       *_imageBufferLock;
  uint32_t                    _imageBufferGeneration; /* buffers made so far; 0: none */
  GPUBuffer                  *_imageBufferCounts;     /* 0, 1, 2...: layer counts copied into headers */
  struct GPUTileDevice       *_tileDevice;            /* emulated tile shading (tile.c); NULL: none */
};

GPU_HIDE
GPUResult
devicePrepareFrame(GPUDevice *device, uint32_t *outFrameIndex);

GPU_HIDE
void
deviceActivateFrame(GPUDevice *device, uint32_t frameIndex);

GPU_HIDE
void
deviceEndFrame(GPUDevice *device);

GPU_HIDE
void
deviceRecordHotPathAlloc(GPUDevice *device, uint64_t sizeBytes);

GPU_HIDE
void
deviceRecordHotPathFree(GPUDevice *device, uint64_t sizeBytes);

GPU_HIDE
void
deviceRecordGPUFrameTime(GPUDevice *device, double milliseconds);

GPU_HIDE
GPUResult
deviceFlushTransientUploads(GPUQueue *queue, uint32_t frameIndex);

GPU_HIDE
void
deviceReportError(GPUDevice          *device,
                  GPUDeviceErrorType  type,
                  GPUDeviceLostReason lostReason,
                  GPUResult           result,
                  const char         *message);

/* a queue lost to GPURuntimeConfig.hangLimitNs: reported before its waiters
 * are let go, so a wait that returns finds the device lost */
GPU_HIDE
void
deviceReportQueueHang(GPUDevice *device, const char *backend, uint64_t limitNs);

/* api/pipeline_report.c: a backend leaves the driver's words on a failed
 * pipeline or library for this thread (NULL clears); the api layer then
 * reports the failure once, naming label, entry points and payload */
GPU_HIDE
void
pipelineDriverMessage(const char *format, ...)
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((format(printf, 1, 2)))
#endif
  ;

/* this thread's failure reports held back (true) or let through again; the previous setting back: for an attempt
 * a fallback follows (texel reads), so only the outcome reaches the app */
GPU_HIDE
bool
pipelineReportsQuiet(bool quiet);

GPU_HIDE
void
pipelineFailed(GPUDevice              *device,
               GPUResult               result,
               const char             *kind,
               const char             *label,
               const GPUShaderLibrary *library,
               const char *const      *stages,
               const char *const      *entries,
               uint32_t                entryCount);

#if GPU_BUILD_WITH_VALIDATION
GPU_HIDE
void
deviceRecordValidationError(GPUDevice *device, const char *message);
#endif

static inline void
deviceCacheCounterAdd(uint64_t *counter, uint64_t value) {
#if defined(_WIN32) || defined(WIN32)
  InterlockedExchangeAdd64((volatile LONG64 *)counter, (LONG64)value);
#else
  __atomic_fetch_add(counter, value, __ATOMIC_RELAXED);
#endif
}

static inline uint64_t
deviceCacheCounterLoad(const uint64_t *counter) {
#if defined(_WIN32) || defined(WIN32)
  return (uint64_t)InterlockedCompareExchange64((volatile LONG64 *)counter,
                                                0,
                                                0);
#else
  return __atomic_load_n(counter, __ATOMIC_RELAXED);
#endif
}

static inline void
deviceCacheCounterReset(uint64_t *counter) {
#if defined(_WIN32) || defined(WIN32)
  InterlockedExchange64((volatile LONG64 *)counter, 0);
#else
  __atomic_store_n(counter, 0u, __ATOMIC_RELAXED);
#endif
}

static inline void
deviceGetCacheStats(const GPUDevice *device, GPUCacheStats *stats) {
  stats->bindGroupHits       = deviceCacheCounterLoad(&device->cacheStats.bindGroupHits);
  stats->bindGroupMisses     = deviceCacheCounterLoad(&device->cacheStats.bindGroupMisses);
  stats->bindGroupCollisions = deviceCacheCounterLoad(&device->cacheStats.bindGroupCollisions);
  stats->pipelineHits        = deviceCacheCounterLoad(&device->cacheStats.pipelineHits);
  stats->pipelineMisses      = deviceCacheCounterLoad(&device->cacheStats.pipelineMisses);
  stats->pipelineCompiles    = deviceCacheCounterLoad(&device->cacheStats.pipelineCompiles);
}

static inline void
deviceResetCacheStats(GPUDevice *device) {
  deviceCacheCounterReset(&device->cacheStats.bindGroupHits);
  deviceCacheCounterReset(&device->cacheStats.bindGroupMisses);
  deviceCacheCounterReset(&device->cacheStats.bindGroupCollisions);
  deviceCacheCounterReset(&device->cacheStats.pipelineHits);
  deviceCacheCounterReset(&device->cacheStats.pipelineMisses);
  deviceCacheCounterReset(&device->cacheStats.pipelineCompiles);
}

/* an entry from an artifact older than USL's record of computed indices (USL_RUNTIME_EMULATION_UNKNOWN) */
#define SHADER_EMULATION_UNKNOWN 0x80000000u

/* a pipeline made, what its entries emulate (shaderEntriesEmulations) */
static inline void
deviceCountEmulations(GPUDevice *device, uint32_t emulations) {
  GPUEmulationStats *stats = &device->emulationStats;

  deviceCacheCounterAdd(&stats->pipelines, 1u);

  if (emulations & (GPU_EMULATION_DESCRIPTOR_INDEXING_BIT | GPU_EMULATION_COMPARE_LEVEL_BIT
                    | GPU_EMULATION_SUBGROUP_MATRIX_BIT | GPU_EMULATION_IMAGEBLOCKS_BIT
                    | GPU_EMULATION_INTEGER_SAMPLES_BIT))
    deviceCacheCounterAdd(&stats->emulatedPipelines, 1u);
  if (emulations & GPU_EMULATION_DESCRIPTOR_INDEXING_BIT)
    deviceCacheCounterAdd(&stats->descriptorIndexing, 1u);
  if (emulations & GPU_EMULATION_COMPARE_LEVEL_BIT)
    deviceCacheCounterAdd(&stats->compareLevel, 1u);
  if (emulations & GPU_EMULATION_SUBGROUP_MATRIX_BIT)
    deviceCacheCounterAdd(&stats->subgroupMatrix, 1u);
  if (emulations & GPU_EMULATION_IMAGEBLOCKS_BIT)
    deviceCacheCounterAdd(&stats->imageblocks, 1u);
  if (emulations & GPU_EMULATION_INTEGER_SAMPLES_BIT)
    deviceCacheCounterAdd(&stats->integerSamples, 1u);
  if (emulations & SHADER_EMULATION_UNKNOWN)
    deviceCacheCounterAdd(&stats->unknown, 1u);
}

static inline void
deviceGetEmulationStats(const GPUDevice *device, GPUEmulationStats *stats) {
  stats->pipelines          = deviceCacheCounterLoad(&device->emulationStats.pipelines);
  stats->emulatedPipelines  = deviceCacheCounterLoad(&device->emulationStats.emulatedPipelines);
  stats->descriptorIndexing = deviceCacheCounterLoad(&device->emulationStats.descriptorIndexing);
  stats->compareLevel       = deviceCacheCounterLoad(&device->emulationStats.compareLevel);
  stats->subgroupMatrix     = deviceCacheCounterLoad(&device->emulationStats.subgroupMatrix);
  stats->imageblocks        = deviceCacheCounterLoad(&device->emulationStats.imageblocks);
  stats->integerSamples     = deviceCacheCounterLoad(&device->emulationStats.integerSamples);
  stats->unknown            = deviceCacheCounterLoad(&device->emulationStats.unknown);
}

static inline void
deviceResetEmulationStats(GPUDevice *device) {
  deviceCacheCounterReset(&device->emulationStats.pipelines);
  deviceCacheCounterReset(&device->emulationStats.emulatedPipelines);
  deviceCacheCounterReset(&device->emulationStats.descriptorIndexing);
  deviceCacheCounterReset(&device->emulationStats.compareLevel);
  deviceCacheCounterReset(&device->emulationStats.subgroupMatrix);
  deviceCacheCounterReset(&device->emulationStats.imageblocks);
  deviceCacheCounterReset(&device->emulationStats.integerSamples);
  deviceCacheCounterReset(&device->emulationStats.unknown);
}

static inline GPUResult
devicePrepareFrameSlotTimeout(GPUDevice *device, uint32_t *outFrameIndex, uint64_t timeout) {
  GPUFence *fence;
  GPUResult result;
  uint32_t  nextFrameIndex;

  if (!device || !outFrameIndex) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!device->transientConfigured) {
    *outFrameIndex = device->transientFrameIndex;
    return GPU_OK;
  }

  nextFrameIndex = device->transientFrameIndex + 1u;

  if (nextFrameIndex >= device->transientConfig.framesInFlight) {
    nextFrameIndex = 0u;
  }

  fence = device->transientFrameFences
            ? device->transientFrameFences[nextFrameIndex]
            : NULL;

  if (fence && !GPUIsFenceSignaled(fence)) {
    if (timeout == 0u)
      return GPU_ERROR_TIMEOUT;

    device->allocatorStats.uploadStallCount++;
    result = GPUWaitFence(fence, timeout);

    /* a failed frame's fence is signaled too: the GPU is done with its memory */
    if (result != GPU_OK && !GPUIsFenceSignaled(fence)) {
      return result;
    }
  }

  *outFrameIndex = nextFrameIndex;

  return GPU_OK;
}

static inline GPUResult
devicePrepareFrameSlot(GPUDevice *device, uint32_t *outFrameIndex) {
  return devicePrepareFrameSlotTimeout(device, outFrameIndex, UINT64_MAX);
}

static inline void
deviceActivateFrameSlot(GPUDevice *device, uint32_t frameIndex) {
  GPUTransientChunk *chunk;

  if (!device || !device->transientConfigured) {
    return;
  }

  if (device->transientFrameBegun
      && frameIndex <= device->transientFrameIndex) {
    device->allocatorStats.ringWrapCount++;
  }

  device->transientFrameIndex          = frameIndex;
  device->transientFrameOffset         = 0u;
  device->transientFrameBegun          = true;
  device->allocatorStats.ringUsedBytes = 0u;

  for (chunk = device->transientChunks; chunk; chunk = chunk->next) {
    if (chunk->frameIndex == frameIndex) {
      chunk->offset = 0u;
    }
  }
}

static inline GPUResult
deviceAdvanceFrameSlot(GPUDevice *device) {
  GPUResult result;
  uint32_t  frameIndex;

  result = devicePrepareFrameSlot(device, &frameIndex);

  if (result != GPU_OK) {
    return result;
  }

  deviceActivateFrameSlot(device, frameIndex);

  return GPU_OK;
}

static inline GPUApi*
deviceApi(const GPUDevice *device) {
  return device ? device->_api : NULL;
}

#if GPU_BUILD_WITH_DEBUG_MARKERS
static inline bool
deviceDebugMarkersEnabled(const GPUDevice *device) {
  return device && device->runtimeConfig.enableDebugMarkers;
}

static inline const char*
deviceDebugLabel(const GPUDevice *device, const char *label) {
  return deviceDebugMarkersEnabled(device) ? label : NULL;
}
#endif

static inline void
frameStatsRecordBindRequest(GPUFrameStats *stats) {
  if (stats) {
    stats->requestedBindCalls++;
  }
}

static inline void
frameStatsRecordBindEmission(GPUFrameStats *stats) {
  if (stats) {
    stats->emittedBindCalls++;
  }
}

static inline void
frameStatsRecordStateRequest(GPUFrameStats *stats) {
  if (stats) {
    stats->requestedStateCalls++;
  }
}

static inline void
frameStatsRecordStateEmission(GPUFrameStats *stats) {
  if (stats) {
    stats->emittedStateCalls++;
  }
}

static inline void
frameStatsRecordDraws(GPUFrameStats *stats, uint32_t drawCount) {
  if (stats) {
    stats->drawCalls += drawCount;
  }
}

#if GPU_BUILD_WITH_VALIDATION
static inline bool
deviceValidationEnabled(const GPUDevice *device) {
  return device
         && device->runtimeConfig.validationMode != GPU_VALIDATION_OFF;
}
#endif

/* a format's capabilities as the backend has them, before GPU-C's
 * emulation (GPUGetFormatCapabilities adds what that holds) */
GPU_HIDE
GPUResult
adapterNativeFormatCapabilities(const GPUAdapter *adapter, GPUFormat format, GPUFormatCapabilities *outCaps);

/* the device's own subgroups (GPU_SUBGROUPS=0: none, for tests) and the
 * stages they are in; elsewhere GPU_FEATURE_SUBGROUPS is one lane wide */
GPU_HIDE
bool
adapterOwnSubgroups(const GPUAdapter *adapter);

GPU_HIDE
GPUShaderStageFlags
adapterSubgroupStages(const GPUAdapter *adapter);

#endif /* gpu_device_internal_h */
