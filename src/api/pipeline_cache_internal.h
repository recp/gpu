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

#ifndef gpu_pipeline_cache_internal_h
#define gpu_pipeline_cache_internal_h

#include "device_internal.h"

#define GPU_PIPELINE_CACHE_INLINE_KEY_SIZE 256u

typedef struct GPUPipelineCacheEntry GPUPipelineCacheEntry;
typedef struct GPUPipelineCompileJob GPUPipelineCompileJob;

typedef struct GPUPipelineCacheKey {
  uint8_t *data;
  size_t   size;
  uint64_t hash;
  bool     ownsData;
  uint8_t  inlineData[GPU_PIPELINE_CACHE_INLINE_KEY_SIZE];
} GPUPipelineCacheKey;

/* a compute pipeline compiled on the device's threads for a cache: identical
 * creates made meanwhile share that compile (compute.c) */
typedef struct GPUPipelineCacheInflight GPUPipelineCacheInflight;

struct GPUPipelineCacheInflight {
  GPUPipelineCacheInflight *next;
  GPUPipelineCacheKey       key;
  uint32_t                  refs; /* the creates sharing it */
};

struct GPUPipelineCache {
  GPUDevice              *device;
  void                   *_sync;
  void                   *_priv;
  GPUPipelineCache       *deviceNext;
  GPUPipelineCacheEntry  *head;
  GPUPipelineCacheEntry  *tail;
  GPUPipelineCacheEntry **buckets;
  GPUPipelineCompileJob  *jobs;
  GPUPipelineCompileJob  *queueHead;
  GPUPipelineCompileJob  *queueTail;
  GPUPipelineCacheInflight *inflight;
  GPUCacheStats           stats;
  uint64_t                maxEntries;
  uint64_t                entryCount;
  uint64_t                jobCount;
  size_t                  bucketCount;
  bool                    stopWorker;
};

/* the backend cache's path and first bytes for its create: the path NULL
 * without a disk cache, the bytes NULL without a GPUPipelineCacheDataInfo
 * (GPUCreatePipelineCache checked the chain) */
static inline const char*
pipelineCachePath(const GPUPipelineCacheCreateInfo *info) {
  return info->enableDiskCache ? info->cachePath : NULL;
}

static inline const GPUPipelineCacheDataInfo*
pipelineCacheDataInfo(const GPUPipelineCacheCreateInfo *info) {
  return info->chain.pNext;
}

GPU_HIDE
GPUResult
initPipelineCacheDevice(GPUDevice *device);

GPU_HIDE
void
destroyPipelineCacheDevice(GPUDevice *device);

GPU_HIDE
void
recordPipelineCompile(GPUDevice *device, GPUPipelineCache *cache);

/* the device's caches that keep a file written, as GPUFlushPipelineCache
 * does (a compile pool thread, once its queue drained) */
GPU_HIDE
void
storeDevicePipelineCaches(GPUDevice *device);

GPU_HIDE
void
pipelineCacheReleaseKey(GPUPipelineCacheKey *key);

GPU_HIDE
GPUResult
pipelineCacheFindRender(GPUPipelineCache                  *cache,
                        const GPURenderPipelineCreateInfo *info,
                        GPUPipelineCacheKey               *outKey,
                        GPURenderPipeline                **outPipeline);

GPU_HIDE
GPURenderPipeline*
pipelineCacheStoreRender(GPUPipelineCache    *cache,
                         GPUPipelineCacheKey *key,
                         GPURenderPipeline   *pipeline);

GPU_HIDE
GPUResult
pipelineCacheFindCompute(GPUPipelineCache                   *cache,
                         const GPUComputePipelineCreateInfo *info,
                         GPUPipelineCacheKey                *outKey,
                         GPUComputePipeline                **outPipeline);

GPU_HIDE
GPUComputePipeline*
pipelineCacheStoreCompute(GPUPipelineCache    *cache,
                          GPUPipelineCacheKey *key,
                          GPUComputePipeline  *pipeline);

/* a background compute compile about to start: *outPipeline when the cache
 * holds it, *outShared when an identical one is compiling (its refs then
 * count this create too), else mine is compiling until
 * pipelineCacheEndCompute */
GPU_HIDE
GPUResult
pipelineCacheBeginCompute(GPUPipelineCache                   *cache,
                          const GPUComputePipelineCreateInfo *info,
                          GPUPipelineCacheInflight           *mine,
                          GPUComputePipeline                **outPipeline,
                          GPUPipelineCacheInflight          **outShared);

/* mine compiled (and in the cache): how many creates joined it */
GPU_HIDE
uint32_t
pipelineCacheEndCompute(GPUPipelineCache *cache, GPUPipelineCacheInflight *mine);

GPU_HIDE
GPUResult
pipelineCacheFindRay(GPUPipelineCache                         *cache,
                     const GPURayTracingPipelineCreateInfoEXT *info,
                     GPUPipelineCacheKey                      *outKey,
                     GPURayTracingPipelineEXT                **outPipeline);

GPU_HIDE
GPURayTracingPipelineEXT*
pipelineCacheStoreRay(GPUPipelineCache         *cache,
                      GPUPipelineCacheKey      *key,
                      GPURayTracingPipelineEXT *pipeline);

GPU_HIDE
GPUResult
pipelineCacheFindGraph(GPUPipelineCache                     *cache,
                       const GPUExecutionGraphCreateInfoEXT *info,
                       GPUPipelineCacheKey                  *outKey,
                       GPUExecutionGraphEXT                **outGraph);

GPU_HIDE
GPUExecutionGraphEXT*
pipelineCacheStoreGraph(GPUPipelineCache     *cache,
                        GPUPipelineCacheKey  *key,
                        GPUExecutionGraphEXT *graph);

GPU_HIDE
bool
releaseRenderPipeline(GPURenderPipeline *pipeline);

GPU_HIDE
void
retainRenderPipeline(GPURenderPipeline *pipeline);

GPU_HIDE
bool
releaseComputePipeline(GPUComputePipeline *pipeline);

GPU_HIDE
void
retainComputePipeline(GPUComputePipeline *pipeline);

#endif /* gpu_pipeline_cache_internal_h */
