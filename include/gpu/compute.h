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

#ifndef gpu_compute_h
#define gpu_compute_h
#ifdef __cplusplus
extern "C" {
#endif

#include "common.h"
#include "cmdqueue.h"
#include "pipeline.h"
#include "bindgroup.h"
#include "buffer.h"
#include "pass.h"

typedef struct GPUComputePipeline    GPUComputePipeline;
typedef struct GPUComputePassEncoder GPUComputePassEncoder;

typedef struct GPUComputePipelineCreateInfo {
  GPUChainedStruct   chain;
  const char        *label;
  GPUPipelineLayout *layout;
  GPUPipelineCache  *cache;
  GPUShaderLibrary  *library;
  const char        *entryPoint;
} GPUComputePipelineCreateInfo;

/* a kernel's group: its threads, and the rows and columns of a tensor kernel's
 * result that one makes, 0 for other kernels. where the source leaves them
 * open they are picked for the device, and may be others in a later version:
 * a product of m x n takes n / tileColumns by m / tileRows groups, both
 * rounded up */
typedef struct GPUComputePipelineProperties {
  uint32_t workgroupSize[3];
  uint32_t tileRows;
  uint32_t tileColumns;
} GPUComputePipelineProperties;

typedef struct GPUComputePassCreateInfo {
  GPUChainedStruct              chain;
  const char                   *label;
  const GPUPassTimestampWrites *timestampWrites;
} GPUComputePassCreateInfo;

GPU_EXPORT
GPUResult
GPUCreateComputePipeline(GPUDevice                          *__restrict device,
                         const GPUComputePipelineCreateInfo *__restrict info,
                         GPUComputePipeline                **__restrict outPipeline);

GPU_EXPORT
void
GPUDestroyComputePipeline(GPUComputePipeline *pipeline);

/* waits for nothing: they are known before the pipeline is compiled */
GPU_EXPORT
GPUResult
GPUGetComputePipelineProperties(const GPUComputePipeline     *pipeline,
                                GPUComputePipelineProperties *outProperties);

/* compute pipelines compiled on threadCount background threads (at most
 * 16; 0, the default, compiles on the creating thread): GPUCreateComputePipeline
 * checks its info and returns at once, and binding the pipeline waits for
 * its compile, running it there if no thread started it yet. destroying the
 * pipeline, or the shader library or pipeline layout it was made from, waits
 * too. a compile that fails shows at GPUWaitComputePipeline, and a bind of
 * it is skipped. WebGPU through Dawn or a browser, whose device only one
 * thread may call, starts no threads: its own async pipeline creation
 * compiles them in the background, waited for the same way. */
GPU_EXPORT
GPUResult
GPUSetPipelineCompileThreads(GPUDevice *device, uint32_t threadCount);

/* compute pipelines created while held (hold true; false: those created
 * after compile as before, the held stay held) wait for the compile threads
 * to have nothing else: a thread starts one only while no compile runs that
 * was made outside the hold or that something waits for. so the pipelines a
 * first frame binds compile alone, not slowed by the others beside them. a
 * held pipeline's bind or wait compiles it there at once, as one no thread
 * started. no-op where pipelines compile on the creating thread or by the
 * backend's own means (GPUSetPipelineCompileThreads) */
GPU_EXPORT
GPUResult
GPUHoldPipelineCompiles(GPUDevice *device, bool hold);

/* the held pipelines compiled as any other, in the order they were made:
 * when one of them is wanted soon */
GPU_EXPORT
GPUResult
GPUReleaseHeldPipelines(GPUDevice *device);

/* GPU_OK once the pipeline's compile is done and it can be bound */
GPU_EXPORT
GPUResult
GPUWaitComputePipeline(GPUComputePipeline *pipeline);

GPU_EXPORT
GPUComputePassEncoder*
GPUBeginComputePass(GPUCommandBuffer *cmdb, const char *label);

GPU_EXPORT
GPUComputePassEncoder*
GPUBeginComputePassWithInfo(GPUCommandBuffer               *cmdb,
                            const GPUComputePassCreateInfo *info);

GPU_EXPORT
void
GPUBindComputePipeline(GPUComputePassEncoder *pass,
                       GPUComputePipeline    *pipeline);

GPU_EXPORT
void
GPUBindComputeGroup(GPUComputePassEncoder *pass,
                    uint32_t               groupIndex,
                    GPUBindGroup          *bindGroup,
                    uint32_t               dynamicOffsetCount,
                    const uint32_t        *pDynamicOffsets);

/* offset is a multiple of 4; sizeBytes may be any, and no byte past it is read */
GPU_EXPORT
void
GPUSetComputePushConstants(GPUComputePassEncoder *pass,
                           uint32_t               offset,
                           uint32_t               sizeBytes,
                           const void            *data);

GPU_EXPORT
void
GPUDispatch(GPUComputePassEncoder *pass,
            uint32_t               x,
            uint32_t               y,
            uint32_t               z);

GPU_EXPORT
void
GPUDispatchIndirect(GPUComputePassEncoder *pass,
                    GPUBuffer             *argsBuffer,
                    uint64_t               argsOffset);

GPU_EXPORT
void
GPUMultiDispatchIndirect(GPUComputePassEncoder *pass,
                         GPUBuffer             *argsBuffer,
                         uint64_t               argsOffset,
                         uint32_t               dispatchCount,
                         uint32_t               strideBytes);

GPU_EXPORT
void
GPUEndComputePass(GPUComputePassEncoder *pass);

#ifdef __cplusplus
}
#endif
#endif /* gpu_compute_h */
