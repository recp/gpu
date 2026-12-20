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

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 199309L
#endif

#include "test.h"
#include "../../src/api/buffer_internal.h"
#include "../../src/api/cmdqueue_internal.h"
#include "../../src/api/compute_internal.h"
#include "../../src/api/device_internal.h"

#if defined(__APPLE__)
#  include <sys/stat.h>
#endif
#if !defined(_WIN32)
#  include <time.h>
#endif

typedef enum ComputeReadbackMode {
  COMPUTE_READBACK_DIRECT = 0,
  COMPUTE_READBACK_INDIRECT,
  COMPUTE_READBACK_MULTI_INDIRECT,
  COMPUTE_READBACK_REUSED_ADDRESS, /* direct, into a buffer made where a destroyed one lived */
  COMPUTE_READBACK_SHARED_COMPILE  /* direct, by the second of two creates of one pipeline */
} ComputeReadbackMode;

typedef struct DispatchArgs {
  uint32_t x, y, z;
} DispatchArgs;

static uint32_t gComputeDispatchCalls;
static uint32_t gComputeDispatchIndirectCalls;
static uint32_t gComputeMultiDispatchIndirectCalls;
static uint32_t gComputePushConstantCalls;
static bool     gComputeCompileThreads; /* the pass with background compiles */

static const DispatchArgs dispatchArgs = {4u, 1u, 1u};

static const DispatchArgs multiDispatchArgs[2] = {
  {2u, 1u, 1u},
  {4u, 1u, 1u}
};

static const uint32_t zeroWords[4] = {0u, 0u, 0u, 0u};

static int
create_compute_usl_library(GPUDevice         *device,
                           const char        *bytecodePath,
                           GPUShaderLibrary **outLibrary) {
  void     *bytecode;
  uint64_t  bytecodeSize;
  GPUResult result;

  if (!(bytecode = gpu_test_read_file(bytecodePath, &bytecodeSize))) {
    return 0;
  }

  result = GPUCreateShaderLibraryFromUSL(device,
                                         bytecode,
                                         bytecodeSize,
                                         outLibrary);
  free(bytecode);
  return result == GPU_OK && *outLibrary;
}

static int
expect_compute_pipeline_error(GPUDevice                          *device,
                              const GPUComputePipelineCreateInfo *info,
                              const char                         *message) {
  GPUComputePipeline *pipeline = (GPUComputePipeline *)(uintptr_t)1u;

  if (GPUCreateComputePipeline(device, info, &pipeline) != GPU_ERROR_INVALID_ARGUMENT
      || pipeline != NULL) {
    fprintf(stderr, "%s\n", message);
    GPUDestroyComputePipeline(pipeline);
    return 0;
  }

  return 1;
}

static int
check_compute_buffer_layout(GPUDevice *device, GPUShaderLibrary *library) {
  GPUBindGroupLayoutEntry        entry;
  GPUBindGroupLayoutCreateInfo   groupInfo    = {0};
  GPUPipelineLayoutCreateInfo    layoutInfo   = {0};
  GPUComputePipelineCreateInfo   pipelineInfo = {0};
  const GPUBindGroupLayoutEntry *entries;
  GPUShaderLayout               *reflected = NULL;
  GPUBindGroupLayout            *group     = NULL;
  GPUPipelineLayout             *layout    = NULL;
  GPUComputePipeline            *pipeline  = NULL;
  uint32_t                       entryCount;
  int                            ok = 0;
  uint32_t                       i;
  bool                           mismatch;

  if (GPUCreateShaderLayout(device, library, &reflected) != GPU_OK
      || !reflected || reflected->bindGroupLayoutCount != 1u)
    goto cleanup;

  entries = GPUGetBindGroupLayoutEntries(reflected->bindGroupLayouts[0], &entryCount);

  if (!entries || entryCount != 1u
      || entries[0].bindingType != GPU_BINDING_STORAGE_BUFFER
      || entries[0].buffer.strideBytes != sizeof(uint32_t))
    goto cleanup;

  groupInfo.chain.sType           = GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO;
  groupInfo.chain.structSize      = sizeof(groupInfo);
  groupInfo.entryCount            = 1u;
  groupInfo.pEntries              = &entry;
  layoutInfo.chain.sType          = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layoutInfo.chain.structSize     = sizeof(layoutInfo);
  layoutInfo.bindGroupLayoutCount = 1u;
  layoutInfo.ppBindGroupLayouts   = &group;
  pipelineInfo.chain.sType        = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.chain.structSize   = sizeof(pipelineInfo);
  pipelineInfo.library            = library;
  pipelineInfo.entryPoint         = "api_indirect_cs";

  /* only the access flag differs. test both public reflection matching and
     selected-entry pipeline validation, with valid clones before and after. */

  for (i = 0u; i < 3u; i++) {
    mismatch = i == 1u;

    entry = entries[0];

    if (mismatch)
      entry.buffer.byteAddress = !entry.buffer.byteAddress;

    if (GPUCreateBindGroupLayout(device, &groupInfo, &group) != GPU_OK)
      goto cleanup;

    if (mismatch) {
      if (GPUCreatePipelineLayoutFromReflection(device,
                                                library,
                                                1u,
                                                &group,
                                                &layout) != GPU_ERROR_INVALID_ARGUMENT || layout)
        goto cleanup;

      if (GPUCreatePipelineLayout(device, &layoutInfo, &layout) != GPU_OK)
        goto cleanup;
    } else if (GPUCreatePipelineLayoutFromReflection(device, library, 1u, &group, &layout) != GPU_OK) {
      goto cleanup;
    }

    pipelineInfo.layout = layout;

    if (mismatch) {
      if (!expect_compute_pipeline_error(device,
                                         &pipelineInfo,
                                         "compute pipeline accepted wrong buffer access")) {
        goto cleanup;
      }
    } else if (GPUCreateComputePipeline(device, &pipelineInfo, &pipeline) != GPU_OK
               || !pipeline) {
      goto cleanup;
    }

    GPUDestroyComputePipeline(pipeline);
    GPUDestroyPipelineLayout(layout);
    GPUDestroyBindGroupLayout(group);
    pipeline = NULL;
    layout   = NULL;
    group    = NULL;
  }

  ok = 1;

cleanup:
  if (!ok)
    fprintf(stderr, "compute buffer access layout validation failed\n");

  GPUDestroyComputePipeline(pipeline);
  GPUDestroyPipelineLayout(layout);
  GPUDestroyBindGroupLayout(group);
  GPUDestroyShaderLayout(reflected);
  return ok;
}

/* the file there within about 5 s */
static bool
wait_for_cache_file(const char *path) {
#if !defined(_WIN32)
  struct timespec step = {0, 10000000l};
#endif
  FILE           *file;
  uint32_t        i;

  for (i = 0u; i < 500u; i++) {
    if ((file = fopen(path, "rb"))) {
      fclose(file);
      return true;
    }
#if defined(_WIN32)
    Sleep(10u);
#else
    nanosleep(&step, NULL);
#endif
  }

  return false;
}

/* compiled in the background, the cache written once the compiles drained,
 * with no flush or destroy; then destroyed as that write may be starting */
static int
check_compute_drained_cache(GPUDevice                    *device,
                            GPUComputePipelineCreateInfo *info,
                            GPUPipelineCacheCreateInfo   *cacheInfo,
                            const char                   *path) {
  GPUComputePipeline *pipeline;
  GPUPipelineCache   *cache;
  uint32_t            round;

  for (round = 0u; round < 8u; round++) {
    cache = NULL;

    if (GPUCreatePipelineCache(device, cacheInfo, &cache) != GPU_OK || !cache) {
      fprintf(stderr, "failed to create drained compute disk cache\n");
      return 0;
    }

    pipeline    = NULL;
    info->cache = cache;

    if (GPUCreateComputePipeline(device, info, &pipeline) != GPU_OK
        || !pipeline || GPUWaitComputePipeline(pipeline) != GPU_OK) {
      fprintf(stderr, "background compute pipeline compile failed\n");
      GPUDestroyComputePipeline(pipeline);
      info->cache = NULL;
      GPUDestroyPipelineCache(cache);
      return 0;
    }

    GPUDestroyComputePipeline(pipeline);
    info->cache = NULL;

    if (round == 0u && !wait_for_cache_file(path)) {
      fprintf(stderr, "compute pipeline cache not written once its compiles drained\n");
      GPUDestroyPipelineCache(cache);
      return 0;
    }

    GPUDestroyPipelineCache(cache);
    remove(path);
  }

  return 1;
}

static int
check_compute_disk_cache(GPUDevice                    *device,
                         GPUComputePipelineCreateInfo *info) {
#if defined(__APPLE__)
  struct stat                archiveBefore;
  struct stat                metadataBefore;
  struct stat                archiveAfter;
  struct stat                metadataAfter;
#endif
  GPUPipelineCacheCreateInfo cacheInfo = {0};
  char                       path[160];
  char                       metadataPath[168];
  char                       metadataTemporaryPath[176];
  char                       temporaryPath[168];
  char                       lockPath[168];
  GPUComputePipeline        *pipeline;
  GPUPipelineCache          *cache;
  GPUApi                    *api;
  const char                *validation;
  FILE                      *file;
  long                       fileSize;
  int                        ok;

  if (!(api = deviceApi(device))) {
    return 0;
  }

  if (api->backend != GPU_BACKEND_METAL
      && api->backend != GPU_BACKEND_VULKAN
      && api->backend != GPU_BACKEND_DX12) {
    return 1;
  }

  /* shader instrumentation is incompatible with Metal binary archives.
   * https://developer.apple.com/documentation/xcode/validating-your-apps-metal-shader-usage
   */

  if (api->backend == GPU_BACKEND_METAL
      && (validation = getenv("MTL_SHADER_VALIDATION"))
      && strtol(validation, NULL, 10) != 0) {
    puts("compute: Metal binary archive check skipped during shader validation");
    return 1;
  }

  snprintf(path,
           sizeof(path),
           ".gpu-api-compute-cache-%u-%p.bin",
           (uint32_t)api->backend,
           (void *)device);
  snprintf(temporaryPath, sizeof(temporaryPath), "%s.tmp", path);
  snprintf(lockPath, sizeof(lockPath), "%s.lock", path);
  snprintf(metadataPath, sizeof(metadataPath), "%s.meta", path);
  snprintf(metadataTemporaryPath,
           sizeof(metadataTemporaryPath),
           "%s.meta.tmp",
           path);
  remove(path);
  remove(temporaryPath);
  remove(metadataPath);
  remove(metadataTemporaryPath);
  remove(lockPath);

  cacheInfo.chain.sType      = GPU_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  cacheInfo.chain.structSize = sizeof(cacheInfo);
  cacheInfo.label            = "api-compute-disk-cache";
  cacheInfo.enableDiskCache  = true;
  cacheInfo.cachePath        = path;
  cache                      = NULL;

  if (GPUCreatePipelineCache(device, &cacheInfo, &cache) != GPU_OK || !cache) {
    fprintf(stderr, "failed to create native compute disk cache\n");
    remove(lockPath);
    return 0;
  }

  ok          = 0;
  pipeline    = NULL;
  info->cache = NULL;

  if (gComputeCompileThreads) {
    GPUDestroyPipelineCache(cache);
    cache = NULL;
    remove(path);

    if (!check_compute_drained_cache(device, info, &cacheInfo, path)
        || GPUCreatePipelineCache(device, &cacheInfo, &cache) != GPU_OK || !cache) {
      goto cleanup;
    }
  }

  /* through the device's default cache, its file written before destroy */
  if (GPUSetDefaultPipelineCache(device, cache) != GPU_OK || GPUGetDefaultPipelineCache(device) != cache) {
    fprintf(stderr, "default pipeline cache not set\n");
    goto cleanup;
  }

  if (GPUCreateComputePipeline(device, info, &pipeline) != GPU_OK || !pipeline) {
    fprintf(stderr, "native cached compute pipeline create failed\n");
    goto cleanup;
  }

  GPUDestroyComputePipeline(pipeline);
  pipeline = NULL;

  if (GPUFlushPipelineCache(cache) != GPU_OK || !(file = fopen(path, "rb"))) {
    fprintf(stderr, "native compute pipeline cache file was not written by a flush\n");
    goto cleanup;
  }

  fclose(file);
  GPUDestroyPipelineCache(cache);
  cache = NULL;

  if (GPUGetDefaultPipelineCache(device)) {
    fprintf(stderr, "a destroyed pipeline cache stayed the default\n");
    goto cleanup;
  }

  if (!(file = fopen(path, "rb"))) {
    fprintf(stderr, "native compute pipeline cache file was not written\n");
    goto cleanup;
  }

  fseek(file, 0, SEEK_END);
  fileSize = ftell(file);
  fclose(file);

  if (fileSize <= 0) {
    fprintf(stderr, "native compute pipeline cache file is empty\n");
    goto cleanup;
  }

#if defined(__APPLE__)
  if (api->backend == GPU_BACKEND_METAL
      && (stat(path, &archiveBefore) != 0 || stat(metadataPath, &metadataBefore) != 0)) {
    fprintf(stderr, "failed to snapshot Metal pipeline cache files\n");
    goto cleanup;
  }
#endif

  if (GPUCreatePipelineCache(device, &cacheInfo, &cache) != GPU_OK || !cache) {
    fprintf(stderr, "native compute pipeline disk cache reopen failed\n");
    goto cleanup;
  }

  info->cache = cache;

  if (GPUCreateComputePipeline(device, info, &pipeline) != GPU_OK || !pipeline) {
    fprintf(stderr, "native compute pipeline create from reopened cache failed\n");
    goto cleanup;
  }

  GPUDestroyComputePipeline(pipeline);
  pipeline    = NULL;
  info->cache = NULL;
  GPUDestroyPipelineCache(cache);
  cache = NULL;

#if defined(__APPLE__)
  if (api->backend == GPU_BACKEND_METAL
      && (stat(path, &archiveAfter) != 0 || stat(metadataPath, &metadataAfter) != 0
          || archiveAfter.st_dev != archiveBefore.st_dev || archiveAfter.st_ino != archiveBefore.st_ino
          || archiveAfter.st_size != archiveBefore.st_size
          || metadataAfter.st_dev != metadataBefore.st_dev || metadataAfter.st_ino != metadataBefore.st_ino
          || metadataAfter.st_size != metadataBefore.st_size)) {
    fprintf(stderr, "Metal pipeline cache hit rewrote archive or metadata\n");
    goto cleanup;
  }
#endif

  ok = 1;

cleanup:
  GPUDestroyComputePipeline(pipeline);
  info->cache = NULL;
  GPUDestroyPipelineCache(cache);
  remove(path);
  remove(temporaryPath);
  remove(metadataPath);
  remove(metadataTemporaryPath);
  remove(lockPath);
  return ok;
}

/* a cache's bytes (GPUGetPipelineCacheData) and caches started from them
 * (GPUPipelineCacheDataInfo), as a device made again in a lost one's place
 * keeps its pipelines: Vulkan and D3D12 give bytes, other backends none.
 * bytes no driver can use are dropped; with a disk cache the file's come
 * first and the chain's join them */
static int
check_compute_cache_data(GPUDevice *device, GPUComputePipelineCreateInfo *info) {
  GPUPipelineCacheCreateInfo cacheInfo = {0};
  GPUPipelineCacheDataInfo   dataInfo  = {0};
  GPUComputePipeline        *pipeline  = NULL;
  GPUPipelineCache          *cache     = NULL;
  GPUPipelineCache          *seeded    = NULL;
  GPUApi                    *api;
  uint8_t                    junk[64];
  uint8_t                   *bytes     = NULL;
  char                       path[160];
  char                       temporaryPath[168];
  char                       lockPath[168];
  char                       metadataPath[168];
  char                       metadataTemporaryPath[176];
  const char                *validation;
  size_t                     size, again;
  uint32_t                   round, rounds;
  bool                       gives;
  int                        ok = 0;

  if (!(api = deviceApi(device))) {
    return 0;
  }

  gives  = api->backend == GPU_BACKEND_VULKAN || api->backend == GPU_BACKEND_DX12;
  /* the disk rounds where there is a disk cache, Metal's archives not under
   * shader validation (check_compute_disk_cache) */
  rounds = gives || api->backend == GPU_BACKEND_METAL ? 3u : 1u;

  if (api->backend == GPU_BACKEND_METAL && (validation = getenv("MTL_SHADER_VALIDATION"))
      && strtol(validation, NULL, 10) != 0) {
    rounds = 1u;
  }
  snprintf(path, sizeof(path), ".gpu-api-compute-cache-data-%u-%p.bin", (uint32_t)api->backend, (void *)device);
  snprintf(temporaryPath, sizeof(temporaryPath), "%s.tmp", path);
  snprintf(lockPath, sizeof(lockPath), "%s.lock", path);
  snprintf(metadataPath, sizeof(metadataPath), "%s.meta", path);
  snprintf(metadataTemporaryPath, sizeof(metadataTemporaryPath), "%s.meta.tmp", path);
  remove(path);
  remove(temporaryPath);
  remove(lockPath);
  remove(metadataPath);
  remove(metadataTemporaryPath);

  dataInfo.chain.sType       = GPU_STRUCTURE_TYPE_PIPELINE_CACHE_DATA_INFO;
  dataInfo.chain.structSize  = sizeof(dataInfo);
  cacheInfo.chain.sType      = GPU_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  cacheInfo.chain.structSize = sizeof(cacheInfo);
  cacheInfo.chain.pNext      = &dataInfo;
  cacheInfo.label            = "api-compute-cache-data";

  /* a size with no bytes */
  dataInfo.initialDataSize = 4u;

  if (GPUCreatePipelineCache(device, &cacheInfo, &cache) != GPU_ERROR_INVALID_ARGUMENT || cache) {
    fprintf(stderr, "compute cache data: initial size without bytes accepted\n");
    goto cleanup;
  }

  dataInfo.initialDataSize = 0u;

  if (GPUCreatePipelineCache(device, &cacheInfo, &cache) != GPU_OK || !cache) {
    fprintf(stderr, "compute cache data: in-memory cache not made\n");
    goto cleanup;
  }

  info->cache = cache;

  if (GPUCreateComputePipeline(device, info, &pipeline) != GPU_OK || !pipeline
      || GPUWaitComputePipeline(pipeline) != GPU_OK) {
    fprintf(stderr, "compute cache data: pipeline through the in-memory cache failed\n");
    goto cleanup;
  }

  GPUDestroyComputePipeline(pipeline);
  pipeline    = NULL;
  info->cache = NULL;
  size        = 1u;

  if (GPUGetPipelineCacheData(cache, NULL, &size) != GPU_OK || (gives ? size == 0u : size != 0u)) {
    fprintf(stderr, "compute cache data: %zu bytes on backend %u\n", size, (uint32_t)api->backend);
    goto cleanup;
  }

  if (gives) {
    if (!(bytes = malloc(size))) {
      goto cleanup;
    }

    again = size - 1u;

    if (GPUGetPipelineCacheData(cache, bytes, &again) != GPU_ERROR_INSUFFICIENT_CAPACITY) {
      fprintf(stderr, "compute cache data: %zu bytes fit in %zu\n", size, size - 1u);
      goto cleanup;
    }

    again = size;

    if (GPUGetPipelineCacheData(cache, bytes, &again) != GPU_OK || again != size) {
      fprintf(stderr, "compute cache data: %zu of %zu bytes given\n", again, size);
      goto cleanup;
    }
  }

  /* started from them, in memory, then on disk: made with no file, its file
   * written, made again from the file with the bytes joined */
  dataInfo.initialData     = bytes;
  dataInfo.initialDataSize = gives ? size : 0u;

  for (round = 0u; round < rounds; round++) {
    cacheInfo.enableDiskCache = round > 0u;
    cacheInfo.cachePath       = round > 0u ? path : NULL;

    if (GPUCreatePipelineCache(device, &cacheInfo, &seeded) != GPU_OK || !seeded) {
      fprintf(stderr, "compute cache data: cache from its bytes not made (round %u)\n", round);
      goto cleanup;
    }

    again = 0u;

    if (GPUGetPipelineCacheData(seeded, NULL, &again) != GPU_OK || (gives ? again < size : again != 0u)) {
      fprintf(stderr, "compute cache data: started from %zu bytes, gives %zu (round %u)\n", size, again, round);
      goto cleanup;
    }

    info->cache = seeded;

    if (GPUCreateComputePipeline(device, info, &pipeline) != GPU_OK || !pipeline
        || GPUWaitComputePipeline(pipeline) != GPU_OK) {
      fprintf(stderr, "compute cache data: pipeline through a started cache failed (round %u)\n", round);
      goto cleanup;
    }

    GPUDestroyComputePipeline(pipeline);
    pipeline    = NULL;
    info->cache = NULL;

    if (GPUFlushPipelineCache(seeded) != GPU_OK) {
      goto cleanup;
    }

    GPUDestroyPipelineCache(seeded);
    seeded = NULL;
  }

  /* bytes no driver can use: dropped, the cache made empty */
  memset(junk, 0xa5, sizeof(junk));
  dataInfo.initialData       = junk;
  dataInfo.initialDataSize   = sizeof(junk);
  cacheInfo.enableDiskCache  = false;
  cacheInfo.cachePath        = NULL;

  if (GPUCreatePipelineCache(device, &cacheInfo, &seeded) != GPU_OK || !seeded) {
    fprintf(stderr, "compute cache data: unusable bytes refused the cache\n");
    goto cleanup;
  }

  info->cache = seeded;

  if (GPUCreateComputePipeline(device, info, &pipeline) != GPU_OK || !pipeline
      || GPUWaitComputePipeline(pipeline) != GPU_OK) {
    fprintf(stderr, "compute cache data: pipeline through a cache from unusable bytes failed\n");
    goto cleanup;
  }

  ok = 1;

cleanup:
  GPUDestroyComputePipeline(pipeline);
  info->cache = NULL;
  GPUDestroyPipelineCache(seeded);
  GPUDestroyPipelineCache(cache);
  free(bytes);
  remove(path);
  remove(temporaryPath);
  remove(lockPath);
  remove(metadataPath);
  remove(metadataTemporaryPath);
  return ok;
}

static void
count_dispatch(GPUComputePassEncoder *enc,
               uint32_t               x,
               uint32_t               y,
               uint32_t               z) {
  (void)enc;
  (void)x;
  (void)y;
  (void)z;
  gComputeDispatchCalls++;
}

static void
count_dispatch_indirect(GPUComputePassEncoder *enc,
                        GPUBuffer             *argsBuffer,
                        uint64_t               argsOffset) {
  (void)enc;
  (void)argsBuffer;
  (void)argsOffset;
  gComputeDispatchIndirectCalls++;
}

static bool
count_multi_dispatch_indirect(GPUComputePassEncoder *enc,
                              GPUBuffer             *argsBuffer,
                              uint64_t               argsOffset,
                              uint32_t               dispatchCount,
                              uint32_t               strideBytes) {
  (void)enc;
  (void)argsBuffer;
  (void)argsOffset;
  (void)dispatchCount;
  (void)strideBytes;
  gComputeMultiDispatchIndirectCalls++;
  return true;
}

static void
count_compute_push_constants(GPUComputePassEncoder *enc,
                             const void            *data,
                             uint32_t               sizeBytes) {
  (void)enc;
  (void)data;
  (void)sizeBytes;
  gComputePushConstantCalls++;
}

static void
bind_test_pipeline(GPUComputePassEncoder *pass, GPUComputePipelineState *state) {
  (void)pass;
  (void)state;
}

static int
check_reused_compute_pass(GPUDevice *device) {
  GPUApi                  api = {0};
  GPUComputePassEncoder   pass;
  GPUComputePipeline      pipeline = {0};
  GPUComputePipelineState state = {0};
  const uint32_t          expected[] = {0u, 73u, 0u, 0u};

  api.compute.setComputePipelineState = bind_test_pipeline;
  api.compute.pushConstants           = count_compute_push_constants;
  pipeline._api                       = &api;
  pipeline._device                    = device;
  pipeline._state                     = &state;
  pipeline._pushConstantSizeBytes     = sizeof(expected);
  pipeline._pushConstantStages        = GPU_SHADER_STAGE_COMPUTE_BIT;

  memset(&pass, 0xff, sizeof(pass));
  computePassReset(&pass);
  if (pass._ended || pass._hasPipeline || pass._pushConstantSizeBytes || pass._pushConstantsEmitted)
    return 0;

  pass._api    = &api;
  pass._device = device;
  GPUBindComputePipeline(&pass, &pipeline);
  GPUSetComputePushConstants(&pass, sizeof(uint32_t), sizeof(uint32_t), &expected[1]);
  if (!pass._pushConstantsEmitted || memcmp(pass._pushConstants, expected, sizeof(expected))) {
    fprintf(stderr, "partial push inherited data from a previous compute pass\n");
    return 0;
  }

  return 1;
}

static int
check_compute_push_constant_shadowing_calls(GPUDevice *activeDevice) {
  GPUDevice             device = {0};
  GPUQueue              queue  = {0};
  GPUCommandBuffer      cmdb   = {0};
  GPUComputePassEncoder pass   = {0};
  GPUApi               *api;
  void ( *oldPushConstants)(GPUComputePassEncoder *, const void *, uint32_t);
  uint32_t              value;
  int                   ok;
  uint32_t              i;

  if (!(api = deviceApi(activeDevice))) {
    fprintf(stderr, "compute push constant shadowing has no device api\n");
    return 0;
  }

  oldPushConstants = api->compute.pushConstants;
  api->compute.pushConstants = count_compute_push_constants;
  device._api                      = api;
  device.runtimeConfig.enableStats = true;
  queue._device = &device;
  cmdb._queue = &queue;
  pass._cmdb                  = &cmdb;
  pass._stats                 = &device.currentFrameStats;
  pass._hasPipeline           = true;
  pass._pushConstantSizeBytes = 16u;
  pass._pushConstantStages    = GPU_SHADER_STAGE_COMPUTE_BIT;
  value                     = 0u;
  gComputePushConstantCalls = 0u;
  ok                        = 0;

  GPUSetComputePushConstants(&pass, 0u, sizeof(value), &value);
  GPUSetComputePushConstants(&pass, 0u, sizeof(value), &value);

  if (gComputePushConstantCalls != 1u
      || device.currentFrameStats.requestedStateCalls != 2u
      || device.currentFrameStats.emittedStateCalls != 1u) {
    fprintf(stderr, "compute push constant first-zero shadowing failed\n");
    goto cleanup;
  }

  GPUResetStats(&device);
  gComputePushConstantCalls = 0u;

  for (i = 1u; i <= 16u; i++) {
    value = i;
    GPUSetComputePushConstants(&pass, (i & 1u) * 4u, sizeof(value), &value);
    GPUSetComputePushConstants(&pass, (i & 1u) * 4u, sizeof(value), &value);
  }

  if (gComputePushConstantCalls != 16u
      || device.currentFrameStats.requestedStateCalls != 32u
      || device.currentFrameStats.emittedStateCalls != 16u
      || device.currentFrameStats.hotPathAllocCount != 0u
      || device.currentFrameStats.hotPathFreeCount != 0u) {
    fprintf(stderr, "compute push constant shadowing warm path mismatch\n");
    goto cleanup;
  }

  ok = 1;

cleanup:
  api->compute.pushConstants = oldPushConstants;
  return ok;
}

typedef struct ComputeFailureReport {
  GPUResult          result;
  GPUDeviceErrorType type;
  uint32_t           count;
  char               message[1024];
} ComputeFailureReport;

static void
capture_compute_failure(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  ComputeFailureReport *report = userData;

  (void)device;
  report->result = error->result;
  report->type   = error->type;
  report->count++;
  snprintf(report->message, sizeof(report->message), "%s", error->message ? error->message : "");
}

/* a failed pipeline is reported, naming its label, entry point and the
 * payload it came from, so an app can tell the user and fall back */
static int
expect_compute_failure_report(GPUDevice *device, GPUComputePipelineCreateInfo *info) {
  ComputeFailureReport   report = {0};
  GPUDeviceErrorCallback savedCallback;
  void                  *savedUserData;
  int                    ok;

  savedCallback = device->errorCallback;
  savedUserData = device->errorUserData;
  info->label   = "report-probe";
  GPUSetDeviceErrorCallback(device, capture_compute_failure, &report);
  ok = expect_compute_pipeline_error(device, info, "compute pipeline create accepted missing entry point");
  GPUSetDeviceErrorCallback(device, savedCallback, savedUserData);
  info->label = NULL;

  /* last: validation may have spoken first */
  if (ok && (report.count == 0u || report.result != GPU_ERROR_INVALID_ARGUMENT
             || report.type != GPU_DEVICE_ERROR_VALIDATION
             || !strstr(report.message, "compute pipeline \"report-probe\" failed")
             || !strstr(report.message, "compute missing_cs")
             || !strstr(report.message, " payload ") || !strstr(report.message, " bytes"))) {
    fprintf(stderr, "compute pipeline failure report (%u): %s\n", report.count, report.message);
    ok = 0;
  }

  return ok;
}

static int
check_compute_pipeline_validation(GPUDevice  *device,
                                  const char *bytecodePath) {
  GPUPipelineLayoutCreateInfo  layoutInfo = {0};
  GPUPipelineCacheCreateInfo   cacheInfo  = {0};
  GPUComputePipelineCreateInfo info       = {0};
  GPUCacheStats                stats;
  GPUShaderLibrary            *library        = NULL;
  GPUPipelineLayout           *pipelineLayout = NULL;
  GPUPipelineCache            *cache          = NULL;
  GPUComputePipeline          *pipeline;

  if (!create_compute_usl_library(device, bytecodePath, &library)) {
    fprintf(stderr, "failed to create compute pipeline test library\n");
    return 0;
  }

  if (!check_compute_buffer_layout(device, library)) {
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.library          = library;
  info.entryPoint       = "api_cs";

  pipeline = (GPUComputePipeline *)(uintptr_t)1u;

  if (GPUCreateComputePipeline(NULL, &info, &pipeline) != GPU_ERROR_INVALID_ARGUMENT
      || pipeline != NULL) {
    fprintf(stderr, "compute pipeline create accepted null device\n");
    GPUDestroyComputePipeline(pipeline);
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  if (GPUCreateComputePipeline(device, &info, NULL) != GPU_ERROR_INVALID_ARGUMENT) {
    fprintf(stderr, "compute pipeline create accepted null output\n");
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  info.chain.sType = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;

  if (!expect_compute_pipeline_error(device,
                                     &info,
                                     "compute pipeline create accepted wrong sType")) {
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = (uint32_t)(sizeof(info) - 1u);

  if (!expect_compute_pipeline_error(device,
                                     &info,
                                     "compute pipeline create accepted short structSize")) {
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  info.chain.structSize = sizeof(info);
  info.library          = NULL;

  if (!expect_compute_pipeline_error(device,
                                     &info,
                                     "compute pipeline create accepted null library")) {
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  info.library    = library;
  info.entryPoint = NULL;

  if (!expect_compute_pipeline_error(device,
                                     &info,
                                     "compute pipeline create accepted null entry point")) {
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  info.entryPoint = "missing_cs";

  if (!expect_compute_failure_report(device, &info)) {
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  info.entryPoint = "api_cs";

  if (!expect_compute_pipeline_error(device,
                                     &info,
                                     "compute pipeline create accepted null layout")) {
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  layoutInfo.chain.sType      = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layoutInfo.chain.structSize = sizeof(layoutInfo);
  layoutInfo.label            = "api-compute-empty-layout";

  if (GPUCreatePipelineLayout(device, &layoutInfo, &pipelineLayout) != GPU_OK
      || !pipelineLayout) {
    fprintf(stderr, "failed to create compute validation pipeline layout\n");
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  info.layout = pipelineLayout;
  pipeline    = NULL;

  if (GPUCreateComputePipeline(device, &info, &pipeline) != GPU_OK || !pipeline) {
    fprintf(stderr, "compute pipeline create rejected valid pipeline\n");
    GPUDestroyPipelineLayout(pipelineLayout);
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  GPUDestroyComputePipeline(pipeline);
  pipeline = NULL;

  if (!check_compute_disk_cache(device, &info)) {
    GPUDestroyPipelineLayout(pipelineLayout);
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  if (!check_compute_cache_data(device, &info)) {
    GPUDestroyPipelineLayout(pipelineLayout);
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  cacheInfo.chain.sType      = GPU_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  cacheInfo.chain.structSize = sizeof(cacheInfo);
  cacheInfo.label            = "api-compute-cache";
  cacheInfo.maxEntries       = 2u;
  GPUResetStats(device);

  if (GPUCreatePipelineCache(device, &cacheInfo, &cache) != GPU_OK || !cache) {
    fprintf(stderr, "failed to create compute pipeline cache\n");
    GPUDestroyPipelineLayout(pipelineLayout);
    GPUDestroyShaderLibrary(library);
    return 0;
  }

  info.cache = cache;

  if (GPUCreateComputePipeline(device, &info, &pipeline) != GPU_OK
      || !pipeline) {
    fprintf(stderr, "compute pipeline cache miss create failed\n");
    goto cache_fail;
  }

  GPUDestroyComputePipeline(pipeline);
  pipeline = NULL;

  if (GPUCreateComputePipeline(device, &info, &pipeline) != GPU_OK
      || !pipeline) {
    fprintf(stderr, "compute pipeline cache hit failed\n");
    goto cache_fail;
  }

  GPUDestroyComputePipeline(pipeline);
  pipeline = NULL;

  if (GPUGetCacheStats(device, &stats) != GPU_OK
      || stats.pipelineCompiles != 1u
      || stats.pipelineMisses != 1u
      || stats.pipelineHits != 1u) {
    fprintf(stderr, "compute pipeline cache stats mismatch\n");
    goto cache_fail;
  }

  info.cache = NULL;
  GPUDestroyPipelineCache(cache);
  GPUDestroyPipelineLayout(pipelineLayout);
  GPUDestroyShaderLibrary(library);
  return 1;

cache_fail:
  info.cache = NULL;
  GPUDestroyComputePipeline(pipeline);
  GPUDestroyPipelineCache(cache);
  GPUDestroyPipelineLayout(pipelineLayout);
  GPUDestroyShaderLibrary(library);
  return 0;
}

/* a library made where a destroyed one lived, through the cache holding the
 * destroyed one's pipeline: keyed by address, the cache gave that pipeline
 * back (another library's code under the same entry name); by id, a compile */
static int
check_compute_cache_reused_library(GPUDevice *device, const char *bytecodePath) {
  const char                  *label      = "api-compute-reused-library";
  GPUPipelineLayoutCreateInfo  layoutInfo = {0};
  GPUPipelineCacheCreateInfo   cacheInfo  = {0};
  GPUComputePipelineCreateInfo info       = {0};
  GPUCacheStats                before     = {0};
  GPUCacheStats                after      = {0};
  GPUShaderLibrary            *spare[64];
  GPUShaderLibrary            *library    = NULL;
  GPUPipelineLayout           *layout     = NULL;
  GPUPipelineCache            *cache      = NULL;
  GPUComputePipeline          *pipeline   = NULL;
  const void                  *oldAddress;
  uint32_t                     spareCount = 0u;
  int                          ok         = 0;

  layoutInfo.chain.sType      = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layoutInfo.chain.structSize = sizeof(layoutInfo);
  layoutInfo.label            = label;
  cacheInfo.chain.sType       = GPU_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  cacheInfo.chain.structSize  = sizeof(cacheInfo);
  cacheInfo.label             = label;
  cacheInfo.maxEntries        = 4u;

  if (!create_compute_usl_library(device, bytecodePath, &library)
      || GPUCreatePipelineLayout(device, &layoutInfo, &layout) != GPU_OK || !layout
      || GPUCreatePipelineCache(device, &cacheInfo, &cache) != GPU_OK || !cache) {
    fprintf(stderr, "%s: setup failed\n", label);
    goto cleanup;
  }

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.label            = label;
  info.library          = library;
  info.layout           = layout;
  info.entryPoint       = "api_cs";
  info.cache            = cache;

  if (GPUCreateComputePipeline(device, &info, &pipeline) != GPU_OK || !pipeline
      || GPUWaitComputePipeline(pipeline) != GPU_OK) {
    fprintf(stderr, "%s: first pipeline failed\n", label);
    goto cleanup;
  }

  GPUDestroyComputePipeline(pipeline);
  pipeline   = NULL;
  oldAddress = library;
  GPUDestroyShaderLibrary(library);
  library = NULL;

  while (spareCount < 64u) {
    if (!create_compute_usl_library(device, bytecodePath, &library)) {
      fprintf(stderr, "%s: library failed\n", label);
      goto cleanup;
    }

    if ((const void *)library == oldAddress)
      break;

    spare[spareCount++] = library;
    library             = NULL;
  }

  if (!library) {
    printf("%s: the allocator never reused the address, skipped\n", label);
    ok = 1;
    goto cleanup;
  }

  info.library = library;

  if (GPUGetCacheStats(device, &before) != GPU_OK
      || GPUCreateComputePipeline(device, &info, &pipeline) != GPU_OK || !pipeline
      || GPUWaitComputePipeline(pipeline) != GPU_OK
      || GPUGetCacheStats(device, &after) != GPU_OK) {
    fprintf(stderr, "%s: second pipeline failed\n", label);
    goto cleanup;
  }

  if (after.pipelineHits != before.pipelineHits
      || after.pipelineMisses - before.pipelineMisses != 1u) {
    fprintf(stderr, "%s: the new library got the destroyed one's cached pipeline\n", label);
    goto cleanup;
  }

  ok = 1;

cleanup:
  GPUDestroyComputePipeline(pipeline);
  while (spareCount > 0u)
    GPUDestroyShaderLibrary(spare[--spareCount]);
  GPUDestroyShaderLibrary(library);
  GPUDestroyPipelineCache(cache);
  GPUDestroyPipelineLayout(layout);
  return ok;
}

/* two shader layouts of one library are one object, so pipelines made with
 * each meet in the pipeline cache: one compile (two renderers sharing a
 * library); a destroy lets go of one hold, and the layout outlives its library */
static int
check_compute_shared_shader_layout(GPUDevice *device, const char *bytecodePath) {
  const char                  *label     = "api-compute-shared-layout";
  GPUPipelineCacheCreateInfo   cacheInfo = {0};
  GPUComputePipelineCreateInfo info      = {0};
  GPUCacheStats                before    = {0};
  GPUCacheStats                after     = {0};
  GPUShaderLibrary            *library   = NULL;
  GPUShaderLayout             *first     = NULL;
  GPUShaderLayout             *second    = NULL;
  GPUPipelineCache            *cache     = NULL;
  GPUComputePipeline          *pipelines[3] = {NULL, NULL, NULL};
  uint32_t                     i;
  int                          ok        = 0;

  cacheInfo.chain.sType      = GPU_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  cacheInfo.chain.structSize = sizeof(cacheInfo);
  cacheInfo.label            = label;
  cacheInfo.maxEntries       = 4u;

  if (!create_compute_usl_library(device, bytecodePath, &library)
      || GPUCreateShaderLayout(device, library, &first) != GPU_OK || !first
      || GPUCreateShaderLayout(device, library, &second) != GPU_OK || !second
      || GPUCreatePipelineCache(device, &cacheInfo, &cache) != GPU_OK || !cache) {
    fprintf(stderr, "%s: setup failed\n", label);
    goto cleanup;
  }

  if (first != second || !first->pipelineLayout) {
    fprintf(stderr, "%s: two shader layouts of one library aren't one\n", label);
    goto cleanup;
  }

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.label            = label;
  info.library          = library;
  info.entryPoint       = "api_indirect_cs";
  info.cache            = cache;

  if (GPUGetCacheStats(device, &before) != GPU_OK) {
    goto cleanup;
  }

  /* back to back: the second while the first may still be compiling */
  for (i = 0u; i < 2u; i++) {
    info.layout = (i ? second : first)->pipelineLayout;
    if (GPUCreateComputePipeline(device, &info, &pipelines[i]) != GPU_OK || !pipelines[i]) {
      fprintf(stderr, "%s: pipeline %u failed\n", label, i);
      goto cleanup;
    }
  }

  if (GPUWaitComputePipeline(pipelines[0]) != GPU_OK
      || GPUWaitComputePipeline(pipelines[1]) != GPU_OK
      || GPUGetCacheStats(device, &after) != GPU_OK
      || after.pipelineCompiles - before.pipelineCompiles != 1u
      || after.pipelineHits - before.pipelineHits != 1u) {
    fprintf(stderr,
            "%s: two layouts' creates made %llu compiles and %llu cache hits, expected 1 and 1\n",
            label,
            (unsigned long long)(after.pipelineCompiles - before.pipelineCompiles),
            (unsigned long long)(after.pipelineHits - before.pipelineHits));
    goto cleanup;
  }

  /* one hold let go: the layout still works for the other */
  GPUDestroyShaderLayout(first);
  first       = NULL;
  info.layout = second->pipelineLayout;

  if (GPUCreateComputePipeline(device, &info, &pipelines[2]) != GPU_OK || !pipelines[2]
      || GPUWaitComputePipeline(pipelines[2]) != GPU_OK) {
    fprintf(stderr, "%s: the layout's other hold doesn't work\n", label);
    goto cleanup;
  }

  ok = 1;

cleanup:
  for (i = 0u; i < 3u; i++)
    GPUDestroyComputePipeline(pipelines[i]);
  GPUDestroyShaderLayout(first);
  GPUDestroyPipelineCache(cache);
  GPUDestroyShaderLibrary(library);
  GPUDestroyShaderLayout(second); /* after its library */
  return ok;
}

static int
check_compute_dispatch_validation_calls(GPUDevice *device) {
  GPUBindGroupLayoutEntry      entry      = {0};
  GPUBindGroupLayoutCreateInfo layoutInfo = {0};
  GPUBindGroupLayout          *layouts[1];
  GPUPipelineLayoutCreateInfo  pipelineInfo     = {0};
  GPUComputePassEncoder        pass             = {0};
  GPUBuffer                    indirectBuffer   = {0};
  GPUBuffer                    wrongUsageBuffer = {0};
  GPUApi                      *api;
  void ( *oldDispatch)(GPUComputePassEncoder *, uint32_t, uint32_t, uint32_t);
  void ( *oldDispatchIndirect)(GPUComputePassEncoder *, GPUBuffer *, uint64_t);
  bool ( *oldMultiDispatchIndirect)(GPUComputePassEncoder *, GPUBuffer *, uint64_t, uint32_t, uint32_t);
  GPUBindGroupLayout          *layout         = NULL;
  GPUPipelineLayout           *pipelineLayout = NULL;
  GPUValidationMode            savedValidationMode;
  int                          ok = 0;

  if (!(api = deviceApi(device))) {
    fprintf(stderr, "compute dispatch validation has no device api\n");
    return 0;
  }

  entry.binding               = 0u;
  entry.bindingType           = GPU_BINDING_STORAGE_BUFFER;
  entry.visibility            = GPU_SHADER_STAGE_COMPUTE_BIT;
  entry.arrayCount            = 1u;
  layoutInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO;
  layoutInfo.chain.structSize = sizeof(layoutInfo);
  layoutInfo.label            = "dispatch-validation-layout";
  layoutInfo.entryCount       = 1u;
  layoutInfo.pEntries         = &entry;

  if (GPUCreateBindGroupLayout(device, &layoutInfo, &layout) != GPU_OK || !layout) {
    fprintf(stderr, "compute dispatch validation layout setup failed\n");
    return 0;
  }

  layouts[0]                        = layout;
  pipelineInfo.chain.sType          = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipelineInfo.chain.structSize     = sizeof(pipelineInfo);
  pipelineInfo.bindGroupLayoutCount = 1u;
  pipelineInfo.ppBindGroupLayouts   = layouts;

  if (GPUCreatePipelineLayout(device, &pipelineInfo, &pipelineLayout) != GPU_OK
      || !pipelineLayout) {
    fprintf(stderr, "compute dispatch validation pipeline layout setup failed\n");
    GPUDestroyBindGroupLayout(layout);
    return 0;
  }

  oldDispatch                        = api->compute.dispatch;
  oldDispatchIndirect                = api->compute.dispatchIndirect;
  oldMultiDispatchIndirect           = api->compute.multiDispatchIndirect;
  api->compute.dispatch              = count_dispatch;
  api->compute.dispatchIndirect      = count_dispatch_indirect;
  api->compute.multiDispatchIndirect = count_multi_dispatch_indirect;
  gComputeDispatchCalls              = 0u;
  gComputeDispatchIndirectCalls      = 0u;
  gComputeMultiDispatchIndirectCalls = 0u;

  indirectBuffer.sizeBytes   = 64u;
  indirectBuffer.usage       = GPU_BUFFER_USAGE_INDIRECT;
  wrongUsageBuffer.sizeBytes = 64u;
  wrongUsageBuffer.usage     = GPU_BUFFER_USAGE_STORAGE;

  pass._hasPipeline    = true;
  pass._pipelineLayout = pipelineLayout;
  savedValidationMode  = device->runtimeConfig.validationMode;

  device->runtimeConfig.validationMode = GPU_VALIDATION_OFF;
  pass._requiredBindGroupMask          = 1u;
  GPUDispatch(&pass, 1u, 1u, 1u);

  if (gComputeDispatchCalls != 1u) {
    fprintf(stderr, "compute dispatch runtime-off fast path failed\n");
    goto cleanup;
  }

  gComputeDispatchCalls                = 0u;
  device->runtimeConfig.validationMode = GPU_VALIDATION_BASIC;

  pass._requiredBindGroupMask = 0u;
  GPUDispatch(&pass, 1u, 1u, 1u);
  GPUDispatchIndirect(&pass, &indirectBuffer, 0u);

  if (gComputeDispatchCalls != 1u
      || gComputeDispatchIndirectCalls != 1u) {
    fprintf(stderr, "compute dispatch validation rejected no-bind pipeline\n");
    goto cleanup;
  }

  gComputeDispatchCalls         = 0u;
  gComputeDispatchIndirectCalls = 0u;

  pass._requiredBindGroupMask = 1u;
  GPUDispatch(&pass, 1u, 1u, 1u);
  GPUDispatchIndirect(&pass, &indirectBuffer, 0u);
  GPUMultiDispatchIndirect(&pass, &indirectBuffer, 0u, 2u, 12u);
#if GPU_BUILD_WITH_VALIDATION
  if (gComputeDispatchCalls != 0u
      || gComputeDispatchIndirectCalls != 0u
      || gComputeMultiDispatchIndirectCalls != 0u) {
    fprintf(stderr, "compute dispatch validation called backend without required bind group\n");
    goto cleanup;
  }
#else
  if (gComputeDispatchCalls != 1u
      || gComputeDispatchIndirectCalls != 1u
      || gComputeMultiDispatchIndirectCalls != 1u) {
    fprintf(stderr, "compiled-out compute validation did not reach backend\n");
    goto cleanup;
  }
#endif
  gComputeDispatchCalls              = 0u;
  gComputeDispatchIndirectCalls      = 0u;
  gComputeMultiDispatchIndirectCalls = 0u;

  pass._boundGroupLayouts[0] = layout;
  GPUDispatch(&pass, 0u, 1u, 1u);
  GPUDispatch(&pass, 1u, 0u, 1u);
  GPUDispatch(&pass, 1u, 1u, 0u);
  GPUDispatchIndirect(&pass, &wrongUsageBuffer, 0u);
  GPUDispatchIndirect(&pass, &indirectBuffer, 2u);
  GPUDispatchIndirect(&pass, &indirectBuffer, 60u);
  GPUMultiDispatchIndirect(&pass, &indirectBuffer, UINT64_MAX, 2u, 12u);
  GPUMultiDispatchIndirect(&pass, &indirectBuffer, 0u, 0u, 12u);
  GPUMultiDispatchIndirect(&pass, &indirectBuffer, 2u, 2u, 12u);
  GPUMultiDispatchIndirect(&pass, &indirectBuffer, 0u, 2u, 8u);
  GPUMultiDispatchIndirect(&pass, &indirectBuffer, 0u, 2u, 14u);
  GPUMultiDispatchIndirect(&pass, &indirectBuffer, 48u, 2u, 12u);

  if (gComputeDispatchCalls != 0u
      || gComputeDispatchIndirectCalls != 0u
      || gComputeMultiDispatchIndirectCalls != 0u) {
    fprintf(stderr, "compute dispatch validation called backend for invalid dispatch\n");
    goto cleanup;
  }

  GPUDispatch(&pass, 1u, 1u, 1u);
  GPUDispatchIndirect(&pass, &indirectBuffer, 0u);
  GPUMultiDispatchIndirect(&pass, &indirectBuffer, 0u, 2u, 12u);

  if (gComputeDispatchCalls != 1u
      || gComputeDispatchIndirectCalls != 1u
      || gComputeMultiDispatchIndirectCalls != 1u) {
    fprintf(stderr, "compute dispatch validation rejected valid dispatch\n");
    goto cleanup;
  }

  ok = 1;

cleanup:
  device->runtimeConfig.validationMode = savedValidationMode;
  api->compute.dispatch                = oldDispatch;
  api->compute.dispatchIndirect        = oldDispatchIndirect;
  api->compute.multiDispatchIndirect   = oldMultiDispatchIndirect;
  GPUDestroyPipelineLayout(pipelineLayout);
  GPUDestroyBindGroupLayout(layout);
  return ok;
}

static int
check_compute_pass_validation(GPUDevice *device) {
  GPUQueue              fakeQueue         = {0};
  GPUCommandBuffer      fakeCmdb          = {0};
  GPUComputePassEncoder fakePass          = {0};
  GPUComputePipeline    fakePipeline      = {0};
  GPUBuffer             fakeBufferStorage = {0};
  uint8_t               pushBefore[16];
  GPUBuffer            *fakeBuffer;
  uint32_t              dynamicOffset = 0u;
  uint32_t              pushValue     = 0x11223344u;

  fakeBuffer = &fakeBufferStorage;

  fakeQueue._device           = device;
  fakeCmdb._queue             = &fakeQueue;
  fakePass._cmdb              = &fakeCmdb;
  fakeBufferStorage.sizeBytes = 128u;
  fakeBufferStorage.usage     = GPU_BUFFER_USAGE_INDIRECT;

  if (GPUBeginComputePass(NULL, "null")) {
    fprintf(stderr, "compute pass accepted null command buffer\n");
    return 0;
  }

  fakeCmdb._submitted = true;

  if (GPUBeginComputePass(&fakeCmdb, "submitted")) {
    fprintf(stderr, "compute pass accepted submitted command buffer\n");
    return 0;
  }

  fakeCmdb._submitted     = false;
  fakeCmdb._activeEncoder = true;

  if (GPUBeginComputePass(&fakeCmdb, "active")) {
    fprintf(stderr, "compute pass accepted command buffer with active encoder\n");
    return 0;
  }

  GPUBindComputePipeline(NULL, NULL);
  GPUBindComputePipeline(&fakePass, &fakePipeline);
  GPUBindComputeGroup(NULL, 0u, NULL, 0u, NULL);
  GPUBindComputeGroup(&fakePass, 1u, NULL, 0u, NULL);
  GPUBindComputeGroup(&fakePass, 0u, NULL, 1u, &dynamicOffset);
  GPUSetComputePushConstants(NULL, 0u, sizeof(pushValue), &pushValue);
  GPUSetComputePushConstants(&fakePass, 0u, sizeof(pushValue), &pushValue);
  GPUDispatch(NULL, 1u, 1u, 1u);
  GPUDispatch(&fakePass, 1u, 1u, 1u);
  GPUDispatch(&fakePass, 0u, 1u, 1u);
  GPUDispatch(&fakePass, 1u, 0u, 1u);
  GPUDispatch(&fakePass, 1u, 1u, 0u);
  GPUDispatchIndirect(NULL, fakeBuffer, 0u);
  GPUDispatchIndirect(&fakePass, NULL, 0u);
  GPUMultiDispatchIndirect(NULL, fakeBuffer, 0u, 1u, 12u);
  GPUMultiDispatchIndirect(&fakePass, NULL, 0u, 1u, 12u);
  GPUMultiDispatchIndirect(&fakePass, fakeBuffer, 0u, 0u, 12u);
  GPUMultiDispatchIndirect(&fakePass, fakeBuffer, 0u, 2u, 0u);
  GPUEndComputePass(NULL);

  fakePass._hasPipeline = true;
  GPUMultiDispatchIndirect(&fakePass, fakeBuffer, UINT64_MAX, 2u, 12u);
  GPUMultiDispatchIndirect(&fakePass, fakeBuffer, 0u, 2u, 12u);
  fakePass._pushConstantSizeBytes = sizeof(pushBefore);
  fakePass._pushConstantStages    = GPU_SHADER_STAGE_COMPUTE_BIT;
  GPUSetComputePushConstants(&fakePass, 4u, sizeof(pushValue), &pushValue);

  if (memcmp(fakePass._pushConstants + 4u, &pushValue, sizeof(pushValue)) != 0) {
    fprintf(stderr, "compute push constants did not update expected range\n");
    return 0;
  }

  memcpy(pushBefore, fakePass._pushConstants, sizeof(pushBefore));
  GPUSetComputePushConstants(&fakePass, 14u, sizeof(pushValue), &pushValue);

  if (memcmp(fakePass._pushConstants, pushBefore, sizeof(pushBefore)) != 0) {
    fprintf(stderr, "compute push constants accepted out-of-range update\n");
    return 0;
  }

  fakePass._ended = true;
  GPUBindComputePipeline(&fakePass, &fakePipeline);
  GPUBindComputeGroup(&fakePass, 0u, NULL, 0u, NULL);
  GPUSetComputePushConstants(&fakePass, 0u, sizeof(pushValue), &pushValue);
  GPUDispatch(&fakePass, 1u, 1u, 1u);
  GPUDispatchIndirect(&fakePass, fakeBuffer, 0u);
  GPUMultiDispatchIndirect(&fakePass, fakeBuffer, 0u, 2u, 12u);
  GPUEndComputePass(&fakePass);

  return 1;
}

static int
check_compute_readback_case(GPUDevice          *device,
                            ComputeReadbackMode mode,
                            const char         *bytecodePath) {
  const uint32_t              *expectedWords;
  const uint32_t               expectedSingle[4] = {1u, 2u, 3u, 4u};
  const uint32_t               expectedMulti[4] = {1u, 2u, 3u, 4u};
  const int                    multi = mode == COMPUTE_READBACK_MULTI_INDIRECT;
  const int                    indirect = mode == COMPUTE_READBACK_INDIRECT || multi;
  const int                    reused = mode == COMPUTE_READBACK_REUSED_ADDRESS;
  const int                    shared = mode == COMPUTE_READBACK_SHARED_COMPILE;
  const char                  *label = multi ? "api-compute-multi-indirect"
                                         : (indirect ? "api-compute-indirect"
                                              : (reused ? "api-compute-reused-address"
                                                   : (shared ? "api-compute-shared-compile"
                                                        : "api-compute-direct")));
  GPUQueue                    *queue;
  GPUShaderLibrary            *library = NULL;
  GPUShaderReflection          reflection = {0};
  GPUBindGroupLayout          *bindGroupLayout = NULL;
  GPUPipelineLayout           *pipelineLayout = NULL;
  GPUComputePipeline          *pipeline = NULL;
  GPUComputePipeline          *first = NULL;
  GPUPipelineCache            *cache = NULL;
  GPUCacheStats                statsBefore = {0};
  GPUCacheStats                statsAfter = {0};
  GPUBuffer                   *outputBuffer = NULL;
  GPUBuffer                   *argsBuffer = NULL;
  GPUBindGroup                *bindGroup = NULL;
  GPUBindGroup                *held = NULL;
  GPUBuffer                   *spare[64];
  uint32_t                     spareCount = 0u;
  GPUCommandBuffer            *cmdb = NULL;
  GPUCommandBuffer            *buffers[1];
  GPUComputePassEncoder       *computePass = NULL;
  GPUFence                    *fence = NULL;
  GPUBindGroupLayoutEntry      layoutEntry = {0};
  GPUBindGroupLayoutCreateInfo layoutInfo = {0};
  GPUPipelineLayoutCreateInfo  pipelineLayoutInfo = {0};
  GPUBindGroupLayout          *layouts[1];
  GPUComputePipelineCreateInfo pipelineInfo = {0};
  GPUBufferCreateInfo          bufferInfo = {0};
  GPUBindGroupEntry            groupEntry = {0};
  GPUBindGroupCreateInfo       groupInfo = {0};
  GPUBufferBarrier             bufferBarrier = {0};
  GPUBarrierBatch              barrierBatch = {0};
  GPUQueueSubmitInfo           submitInfo = {0};
  GPUResult                    pipelineResult;
  uint32_t                     readWords[4] = {0u, 0u, 0u, 0u};
  int                          ok = 0;

  expectedWords = multi ? expectedMulti : expectedSingle;

  if (!(queue = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u))) {
    fprintf(stderr, "failed to get graphics queue for %s test\n", label);
    return 0;
  }

  if (!create_compute_usl_library(device, bytecodePath, &library)) {
    fprintf(stderr, "failed to create %s library\n", label);
    goto cleanup;
  }

  if (GPUGetShaderReflection(library, &reflection) != GPU_OK
      || reflection.resourceCount != 1u
      || !reflection.pResources
      || reflection.pResources[0].groupIndex != 0u
      || reflection.pResources[0].binding != 0u
      || reflection.pResources[0].bindingType != GPU_BINDING_STORAGE_BUFFER
      || reflection.pResources[0].buffer.strideBytes != sizeof(uint32_t)) {
    fprintf(stderr, "unexpected %s storage-buffer reflection\n", label);
    goto cleanup;
  }

  layoutEntry.binding         = 0u;
  layoutEntry.bindingType     = GPU_BINDING_STORAGE_BUFFER;
  layoutEntry.visibility      = GPU_SHADER_STAGE_COMPUTE_BIT;
  layoutEntry.arrayCount      = 1u;
  layoutEntry.buffer          = reflection.pResources[0].buffer;
  layoutInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO;
  layoutInfo.chain.structSize = sizeof(layoutInfo);
  layoutInfo.label            = label;
  layoutInfo.entryCount       = 1u;
  layoutInfo.pEntries         = &layoutEntry;

  if (GPUCreateBindGroupLayout(device,
                               &layoutInfo,
                               &bindGroupLayout) != GPU_OK
      || !bindGroupLayout) {
    fprintf(stderr, "failed to create %s bind group layout\n", label);
    goto cleanup;
  }

  layouts[0] = bindGroupLayout;
  pipelineLayoutInfo.chain.sType          = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipelineLayoutInfo.chain.structSize     = sizeof(pipelineLayoutInfo);
  pipelineLayoutInfo.label                = label;
  pipelineLayoutInfo.bindGroupLayoutCount = 1u;
  pipelineLayoutInfo.ppBindGroupLayouts   = layouts;

  if (GPUCreatePipelineLayout(device,
                              &pipelineLayoutInfo,
                              &pipelineLayout) != GPU_OK
      || !pipelineLayout) {
    fprintf(stderr, "failed to create %s pipeline layout\n", label);
    goto cleanup;
  }

  pipelineInfo.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.chain.structSize = sizeof(pipelineInfo);
  pipelineInfo.label            = label;
  pipelineInfo.layout           = pipelineLayout;
  pipelineInfo.library          = library;
  pipelineInfo.entryPoint       = "api_indirect_cs";

  /* two creates of one pipeline, the second while the first may still be
   * compiling on the device's threads: one compile, shared, and the second
   * outlives the first's destroy */
  if (shared) {
    GPUPipelineCacheCreateInfo cacheInfo = {0};

    cacheInfo.chain.sType      = GPU_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    cacheInfo.chain.structSize = sizeof(cacheInfo);
    cacheInfo.label            = label;
    cacheInfo.maxEntries       = 4u;

    if (GPUCreatePipelineCache(device, &cacheInfo, &cache) != GPU_OK || !cache
        || !(pipelineInfo.cache = cache)
        || GPUGetCacheStats(device, &statsBefore) != GPU_OK
        || GPUCreateComputePipeline(device, &pipelineInfo, &first) != GPU_OK || !first) {
      fprintf(stderr, "failed to create %s first pipeline\n", label);
      goto cleanup;
    }
  }

  pipelineResult                = GPUCreateComputePipeline(device, &pipelineInfo, &pipeline);

  if (pipelineResult != GPU_OK || !pipeline) {
    fprintf(stderr,
            "failed to create %s pipeline (%d)\n",
            label,
            pipelineResult);
    goto cleanup;
  }

  if (shared) {
    if (GPUWaitComputePipeline(pipeline) != GPU_OK || GPUWaitComputePipeline(first) != GPU_OK
        || GPUGetCacheStats(device, &statsAfter) != GPU_OK
        || statsAfter.pipelineCompiles - statsBefore.pipelineCompiles != 1u
        || statsAfter.pipelineHits - statsBefore.pipelineHits != 1u) {
      fprintf(stderr,
              "%s: two creates made %llu compiles and %llu cache hits, expected 1 and 1\n",
              label,
              (unsigned long long)(statsAfter.pipelineCompiles - statsBefore.pipelineCompiles),
              (unsigned long long)(statsAfter.pipelineHits - statsBefore.pipelineHits));
      goto cleanup;
    }

    GPUDestroyComputePipeline(first);
    first = NULL;
  }

  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.label            = label;
  bufferInfo.sizeBytes        = sizeof(readWords);
  bufferInfo.usage            = GPU_BUFFER_USAGE_STORAGE |
                                GPU_BUFFER_USAGE_COPY_SRC |
                                GPU_BUFFER_USAGE_COPY_DST;

  /* the group outlives its buffer, as an app may let it; the output is a
   * buffer made at the destroyed one's address. Where a group bakes its
   * descriptors (Vulkan sets, D3D12 tables, WebGPU, Metal argument buffers) a
   * cache keyed by address gave back the old group and the dispatch wrote the
   * destroyed buffer; Metal's plain buffer binds read the pointer at bind */
  if (reused) {
    GPUBindGroupEntry      heldEntry = {0};
    GPUBindGroupCreateInfo heldInfo  = {0};
    GPUBufferCreateInfo    otherInfo;
    const void            *oldAddress;
    GPUBuffer             *candidate;

    heldEntry.binding         = 0u;
    heldEntry.bindingType     = GPU_BINDING_STORAGE_BUFFER;
    heldEntry.buffer.size     = sizeof(readWords);
    heldInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
    heldInfo.chain.structSize = sizeof(heldInfo);
    heldInfo.label            = label;
    heldInfo.layout           = bindGroupLayout;
    heldInfo.entryCount       = 1u;
    heldInfo.pEntries         = &heldEntry;

    if (GPUCreateBuffer(device, &bufferInfo, &outputBuffer) != GPU_OK || !outputBuffer
        || !(heldEntry.buffer.buffer = outputBuffer)
        || GPUCreateBindGroup(device, &heldInfo, &held) != GPU_OK || !held) {
      fprintf(stderr, "failed to create %s first buffer and group\n", label);
      goto cleanup;
    }

    oldAddress = outputBuffer;
    GPUDestroyBuffer(outputBuffer);
    outputBuffer = NULL;

    /* another size: the new buffer's memory comes from elsewhere, so the old
     * group's writes can't land in it by chance (a pool hands the freed range
     * to the next buffer of the same size) */
    otherInfo           = bufferInfo;
    otherInfo.sizeBytes = 64u * 1024u;

    while (spareCount < 64u) {
      candidate = NULL;
      if (GPUCreateBuffer(device, &otherInfo, &candidate) != GPU_OK || !candidate) {
        fprintf(stderr, "failed to create %s buffer\n", label);
        goto cleanup;
      }
      if ((const void *)candidate == oldAddress) {
        outputBuffer = candidate;
        break;
      }
      spare[spareCount++] = candidate;
    }

    if (!outputBuffer) {
      printf("%s: the allocator never reused the address, skipped\n", label);
      ok = 1;
      goto cleanup;
    }
  }

  if ((!outputBuffer
       && (GPUCreateBuffer(device, &bufferInfo, &outputBuffer) != GPU_OK || !outputBuffer))
      || GPUQueueWriteBuffer(queue,
                             outputBuffer,
                             0u,
                             zeroWords,
                             sizeof(zeroWords)) != GPU_OK) {
    fprintf(stderr, "failed to create %s output buffer\n", label);
    goto cleanup;
  }

  if (indirect) {
    bufferInfo.label     = label;
    bufferInfo.sizeBytes = multi ? sizeof(multiDispatchArgs) :
                                   sizeof(dispatchArgs);
    bufferInfo.usage     = GPU_BUFFER_USAGE_INDIRECT | GPU_BUFFER_USAGE_COPY_DST;

    if (GPUCreateBuffer(device, &bufferInfo, &argsBuffer) != GPU_OK
        || !argsBuffer
        || GPUQueueWriteBuffer(queue,
                               argsBuffer,
                               0u,
                               multi ? (const void *)multiDispatchArgs : (const void *)&dispatchArgs,
                               bufferInfo.sizeBytes) != GPU_OK) {
      fprintf(stderr, "failed to create %s args buffer\n", label);
      goto cleanup;
    }
  }

  groupEntry.binding         = 0u;
  groupEntry.bindingType     = GPU_BINDING_STORAGE_BUFFER;
  groupEntry.buffer.buffer   = outputBuffer;
  groupEntry.buffer.offset   = 0u;
  groupEntry.buffer.size     = sizeof(readWords);
  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.label            = label;
  groupInfo.layout           = bindGroupLayout;
  groupInfo.entryCount       = 1u;
  groupInfo.pEntries         = &groupEntry;

  if (GPUCreateBindGroup(device, &groupInfo, &bindGroup) != GPU_OK
      || !bindGroup) {
    fprintf(stderr, "failed to create %s bind group\n", label);
    goto cleanup;
  }

  if (GPUAcquireCommandBuffer(queue, label, &cmdb) != GPU_OK
      || !cmdb) {
    fprintf(stderr, "failed to acquire %s command buffer\n", label);
    goto cleanup;
  }

  if (!(computePass = GPUBeginComputePass(cmdb, label))) {
    fprintf(stderr, "failed to begin %s pass\n", label);
    goto cleanup;
  }

  if (!indirect) {
    GPUResetStats(device);
  }

  GPUBindComputePipeline(computePass, pipeline);
  GPUBindComputePipeline(computePass, pipeline);
  GPUBindComputeGroup(computePass, 0u, bindGroup, 0u, NULL);
  GPUBindComputeGroup(computePass, 0u, bindGroup, 0u, NULL);

  if (!indirect
      && (device->currentFrameStats.requestedBindCalls != 4u
          || device->currentFrameStats.emittedBindCalls != 2u)) {
    fprintf(stderr,
            "compute bind shadowing mismatch: %u requested, %u emitted\n",
            device->currentFrameStats.requestedBindCalls,
            device->currentFrameStats.emittedBindCalls);
    goto cleanup;
  }

  if (!indirect) {
    GPUDispatch(computePass, 4u, 1u, 1u);
  } else if (multi) {
    GPUMultiDispatchIndirect(computePass,
                             argsBuffer,
                             0u,
                             2u,
                             (uint32_t)sizeof(DispatchArgs));
  } else {
    GPUDispatchIndirect(computePass, argsBuffer, 0u);
  }

  GPUEndComputePass(computePass);
  computePass = NULL;

  bufferBarrier.buffer            = outputBuffer;
  bufferBarrier.srcAccess         = GPU_ACCESS_SHADER_WRITE;
  bufferBarrier.dstAccess         = GPU_ACCESS_TRANSFER_READ;
  bufferBarrier.sizeBytes         = sizeof(readWords);
  barrierBatch.srcStages          = GPU_STAGE_COMPUTE;
  barrierBatch.dstStages          = GPU_STAGE_TRANSFER;
  barrierBatch.bufferBarrierCount = 1u;
  barrierBatch.pBufferBarriers    = &bufferBarrier;
  GPUEncodeBarriers(cmdb, &barrierBatch);

  if (GPUCreateFence(device, NULL, &fence) != GPU_OK || !fence) {
    fprintf(stderr, "failed to create %s fence\n", label);
    goto cleanup;
  }

  buffers[0]                    = cmdb;
  submitInfo.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submitInfo.chain.structSize   = sizeof(submitInfo);
  submitInfo.commandBufferCount = 1u;
  submitInfo.ppCommandBuffers   = buffers;
  submitInfo.fence              = fence;

  if (GPUQueueSubmit(queue, &submitInfo) != GPU_OK
      || GPUWaitFence(fence, UINT64_MAX) != GPU_OK) {
    fprintf(stderr, "%s submit failed\n", label);
    cmdb = NULL;
    goto cleanup;
  }

  cmdb = NULL;

  if (GPUQueueReadBuffer(queue,
                         outputBuffer,
                         0u,
                         readWords,
                         sizeof(readWords)) != GPU_OK
      || memcmp(readWords, expectedWords, sizeof(readWords)) != 0) {
    fprintf(stderr,
            "%s readback mismatch: %u %u %u %u\n",
            label,
            readWords[0],
            readWords[1],
            readWords[2],
            readWords[3]);
    goto cleanup;
  }

  ok = 1;

cleanup:
  if (computePass) {
    GPUEndComputePass(computePass);
  }

  GPUDestroyFence(fence);
  GPUDestroyBindGroup(bindGroup);
  GPUDestroyBindGroup(held);
  GPUDestroyBuffer(argsBuffer);
  GPUDestroyBuffer(outputBuffer);
  while (spareCount > 0u)
    GPUDestroyBuffer(spare[--spareCount]);
  GPUDestroyComputePipeline(first);
  GPUDestroyComputePipeline(pipeline);
  GPUDestroyPipelineCache(cache);
  GPUDestroyPipelineLayout(pipelineLayout);
  GPUDestroyBindGroupLayout(bindGroupLayout);
  GPUFreeShaderReflection(&reflection);
  GPUDestroyShaderLibrary(library);
  return ok;
}

static int
check_compute_readback(GPUDevice *device, const char *bytecodePath) {
  return check_compute_readback_case(device,
                                     COMPUTE_READBACK_DIRECT,
                                     bytecodePath)
         && check_compute_readback_case(device,
                                        COMPUTE_READBACK_INDIRECT,
                                        bytecodePath)
         && check_compute_readback_case(device,
                                        COMPUTE_READBACK_MULTI_INDIRECT,
                                        bytecodePath)
         && check_compute_readback_case(device,
                                        COMPUTE_READBACK_REUSED_ADDRESS,
                                        bytecodePath)
         && check_compute_readback_case(device,
                                        COMPUTE_READBACK_SHARED_COMPILE,
                                        bytecodePath);
}

int
gpu_test_compute(GPUDevice *device, const char *bytecodePath) {
  GPURuntimeConfig config;
  GPURuntimeConfig savedConfig;
  int              ok;

  if (!device) {
    return 0;
  }

  savedConfig             = device->runtimeConfig;
  config                  = savedConfig;
  config.chain.sType      = GPU_STRUCTURE_TYPE_RUNTIME_CONFIG;
  config.chain.structSize = sizeof(config);
  config.enableStats      = true;

  if (GPUConfigureRuntime(device, &config) != GPU_OK) {
    return 0;
  }

  ok                    = check_compute_pass_validation(device)
                          && check_compute_pipeline_validation(device, bytecodePath)
                          && check_compute_cache_reused_library(device, bytecodePath)
                          && check_compute_shared_shader_layout(device, bytecodePath)
                          && check_compute_dispatch_validation_calls(device)
                          && check_reused_compute_pass(device)
                          && check_compute_push_constant_shadowing_calls(device)
                          && check_compute_readback(device, bytecodePath);

  /* again with pipelines compiled on background threads: binds wait for them */
  if (ok) {
    gComputeCompileThreads = true;
    ok = GPUSetPipelineCompileThreads(device, 3u) == GPU_OK
         && GPUWaitComputePipeline(NULL) == GPU_ERROR_INVALID_ARGUMENT
         && check_compute_pipeline_validation(device, bytecodePath)
         && check_compute_cache_reused_library(device, bytecodePath)
         && check_compute_shared_shader_layout(device, bytecodePath)
         && check_compute_readback(device, bytecodePath)
         /* held: a bind compiles its own there, the rest once released or destroyed */
         && GPUHoldPipelineCompiles(NULL, true) == GPU_ERROR_INVALID_ARGUMENT
         && GPUReleaseHeldPipelines(NULL) == GPU_ERROR_INVALID_ARGUMENT
         && GPUHoldPipelineCompiles(device, true) == GPU_OK
         && check_compute_readback(device, bytecodePath)
         && check_compute_shared_shader_layout(device, bytecodePath)
         && GPUReleaseHeldPipelines(device) == GPU_OK
         && check_compute_pipeline_validation(device, bytecodePath)
         && GPUHoldPipelineCompiles(device, false) == GPU_OK
         && check_compute_readback(device, bytecodePath);
    (void)GPUSetPipelineCompileThreads(device, 0u);
    gComputeCompileThreads = false;
    /* without threads a hold changes nothing */
    ok = ok && GPUHoldPipelineCompiles(device, true) == GPU_OK
         && check_compute_readback(device, bytecodePath)
         && GPUHoldPipelineCompiles(device, false) == GPU_OK;
    if (!ok)
      fprintf(stderr, "compute: background pipeline compiles failed\n");
  }

  device->runtimeConfig = savedConfig;
  return ok;
}
