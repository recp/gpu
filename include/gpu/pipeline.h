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

#ifndef gpu_pipeline_h
#define gpu_pipeline_h
#ifdef __cplusplus
extern "C" {
#endif

#include "common.h"
#include "format.h"
#include "library.h"
#include "cmdqueue.h"
#include "vertex.h"
#include "depthstencil.h"

typedef struct GPURenderPipeline GPURenderPipeline;
typedef struct GPUPipelineLayout GPUPipelineLayout;
typedef struct GPUPipelineCache  GPUPipelineCache;
typedef struct GPUDevice         GPUDevice;

typedef enum GPUConstantType {
  GPU_CONSTANT_BOOL = 1,
  GPU_CONSTANT_I32,
  GPU_CONSTANT_U32,
  GPU_CONSTANT_F32,
  GPU_CONSTANT_I64,
  GPU_CONSTANT_U64,
  GPU_CONSTANT_F64,
  GPU_CONSTANT_F16,
  GPU_CONSTANT_I8,
  GPU_CONSTANT_U8,
  GPU_CONSTANT_I16,
  GPU_CONSTANT_U16
} GPUConstantType;

typedef union GPUConstantValue {
  int64_t  i64;
  uint64_t u64;
  double   f64;
  int32_t  i32;
  uint32_t u32;
  float    f32;
  int16_t  i16;
  uint16_t u16;
  uint16_t f16; /* a binary16's bits */
  int8_t   i8;
  uint8_t  u8;
  bool     boolean;
} GPUConstantValue;

typedef struct GPUConstant {
  GPUConstantValue value;
  uint32_t         id;
  GPUConstantType  type;
} GPUConstant;

/* one value per id, shared by the selected render/compute stages. */
typedef struct GPUPipelineConstants {
  GPUChainedStruct   chain;
  const GPUConstant *pConstants;
  uint32_t           constantCount;
} GPUPipelineConstants;

typedef enum GPUPrimitiveTopology {
  GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST  = 0,
  GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP = 1,
  GPU_PRIMITIVE_TOPOLOGY_LINE_LIST      = 2,
  GPU_PRIMITIVE_TOPOLOGY_LINE_STRIP     = 3,
  GPU_PRIMITIVE_TOPOLOGY_POINT_LIST     = 4
} GPUPrimitiveTopology;

typedef enum GPUCullMode {
  GPU_CULL_MODE_NONE  = 0,
  GPU_CULL_MODE_FRONT = 1,
  GPU_CULL_MODE_BACK  = 2
} GPUCullMode;

typedef enum GPUFrontFace {
  GPU_FRONT_FACE_CCW = 0,
  GPU_FRONT_FACE_CW  = 1
} GPUFrontFace;

typedef enum GPUBlendFactor {
  GPU_BLEND_FACTOR_ZERO                = 0,
  GPU_BLEND_FACTOR_ONE                 = 1,
  GPU_BLEND_FACTOR_SRC_ALPHA           = 2,
  GPU_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA = 3
} GPUBlendFactor;

typedef enum GPUBlendOp {
  GPU_BLEND_OP_ADD              = 0,
  GPU_BLEND_OP_SUBTRACT         = 1,
  GPU_BLEND_OP_REVERSE_SUBTRACT = 2,
  GPU_BLEND_OP_MIN              = 3,
  GPU_BLEND_OP_MAX              = 4
} GPUBlendOp;

typedef uint32_t GPUColorWriteMaskFlags;

/* zero-initialized masks write all channels; NONE must be used alone. */
enum {
  GPU_COLOR_WRITE_DEFAULT = 0u,
  GPU_COLOR_WRITE_R       = 1u << 0,
  GPU_COLOR_WRITE_G       = 1u << 1,
  GPU_COLOR_WRITE_B       = 1u << 2,
  GPU_COLOR_WRITE_A       = 1u << 3,
  GPU_COLOR_WRITE_NONE    = 1u << 4,
  GPU_COLOR_WRITE_ALL     = GPU_COLOR_WRITE_R | GPU_COLOR_WRITE_G |
                            GPU_COLOR_WRITE_B | GPU_COLOR_WRITE_A
};

typedef struct GPUBlendComponent {
  GPUBlendFactor srcFactor;
  GPUBlendFactor dstFactor;
  GPUBlendOp     op;
} GPUBlendComponent;

typedef struct GPUBlendState {
  GPUBlendComponent      color;
  GPUBlendComponent      alpha;
  GPUColorWriteMaskFlags writeMask;
  bool                   enabled;
} GPUBlendState;

typedef struct GPUColorTargetState {
  GPUFormat     format;
  GPUBlendState blend;
} GPUColorTargetState;

typedef struct GPUPipelineCacheCreateInfo {
  GPUChainedStruct chain;
  const char      *label;
  const char      *cachePath;
  uint64_t         maxEntries;
  bool             enableDiskCache;
} GPUPipelineCacheCreateInfo;

/* chained to GPUPipelineCacheCreateInfo: the backend's own cache kept in
 * memory, with or without a disk cache, for GPUGetPipelineCacheData, started
 * from initialData: bytes GPUGetPipelineCacheData gave on a device of the
 * same adapter and driver, such as one lost and made again (bytes the driver
 * can't use are dropped). with a disk cache the file's come first and these
 * join them. */
typedef struct GPUPipelineCacheDataInfo {
  GPUChainedStruct chain;
  const void      *initialData;
  size_t           initialDataSize;
} GPUPipelineCacheDataInfo;

typedef struct GPUPipelineCompileHandle {
  uint64_t id;
} GPUPipelineCompileHandle;

typedef enum GPUPipelineCompileStatus {
  GPU_PIPELINE_COMPILE_PENDING = 0,
  GPU_PIPELINE_COMPILE_READY   = 1,
  GPU_PIPELINE_COMPILE_FAILED  = 2
} GPUPipelineCompileStatus;

typedef struct GPUMultisampleState {
  uint32_t sampleCount;
  uint32_t sampleMask;
  bool     alphaToCoverageEnable;
} GPUMultisampleState;

typedef struct GPURenderPipelineCreateInfo {
  GPUChainedStruct            chain;
  const char                 *label;
  GPUPipelineLayout          *layout;
  GPUPipelineCache           *cache;
  GPUShaderLibrary           *library;
  const char                 *vertexEntry;
  const char                 *fragmentEntry;
  const GPUColorTargetState  *pColorTargets;
  const GPUDepthStencilState *pDepthStencilState;
  GPUVertexState              vertex;
  uint32_t                    colorTargetCount;
  GPUFormat                   depthStencilFormat;
  GPUPrimitiveTopology        primitiveTopology;
  GPUCullMode                 cullMode;
  GPUFrontFace                frontFace;
  GPUMultisampleState         multisample;
} GPURenderPipelineCreateInfo;

/* replaces the vertex stage when chained to GPURenderPipelineCreateInfo. */
typedef struct GPUMeshPipelineEXT {
  GPUChainedStruct chain;
  const char      *taskEntry;
  const char      *meshEntry;
  uint32_t         payloadSizeBytes;
} GPUMeshPipelineEXT;

GPU_EXPORT
GPUResult
GPUCreateRenderPipeline(GPUDevice                         *__restrict device,
                        const GPURenderPipelineCreateInfo *__restrict info,
                        GPURenderPipeline                **__restrict outPipeline);

GPU_EXPORT
GPUResult
GPUCreatePipelineCache(GPUDevice                        *__restrict device,
                       const GPUPipelineCacheCreateInfo *__restrict info,
                       GPUPipelineCache                **__restrict outCache);

GPU_EXPORT
void
GPUDestroyPipelineCache(GPUPipelineCache *cache);

/* the cache a device's pipelines use when their create info names none:
 * compute, render, ray tracing and execution graph pipelines, async compiles
 * and prewarming. NULL clears it; destroying the cache clears it too. set it
 * before other threads create pipelines. */
GPU_EXPORT
GPUResult
GPUSetDefaultPipelineCache(GPUDevice *__restrict device, GPUPipelineCache *cache);

GPU_EXPORT
GPUPipelineCache*
GPUGetDefaultPipelineCache(GPUDevice *__restrict device);

/* writes a disk cache (enableDiskCache) now, not only at destroy: an app can
 * be ended without destroying it. nothing is written when nothing changed
 * since the last write; GPU_OK for a cache without a disk cache. */
GPU_EXPORT
GPUResult
GPUFlushPipelineCache(GPUPipelineCache *cache);

/* the backend cache's bytes, to start a cache on another device of the same
 * adapter and driver from (GPUPipelineCacheDataInfo): with data NULL, *size
 * is how many there are now; else at most *size are written and *size set to
 * how many, GPU_ERROR_INSUFFICIENT_CAPACITY when they don't all fit (what was
 * written is not to be used: ask the size again, compiles may have added
 * some). pipelines still compiling may be left out; a lost device's cache
 * can be asked. *size 0 where there is no backend cache to give: on Metal,
 * whose own shader cache serves a device made again, on WebGPU, and for a
 * cache made with neither a disk cache nor GPUPipelineCacheDataInfo. */
GPU_EXPORT
GPUResult
GPUGetPipelineCacheData(GPUPipelineCache *__restrict cache,
                        void             *__restrict data,
                        size_t           *__restrict size);

GPU_EXPORT
GPUResult
GPUPrewarmRenderPipelines(GPUDevice                         *__restrict device,
                          GPUPipelineCache                  *__restrict cache,
                          uint32_t                                      count,
                          const GPURenderPipelineCreateInfo *__restrict infos);

GPU_EXPORT
GPUResult
GPUCompileRenderPipelineAsync(GPUDevice                         *__restrict device,
                              GPUPipelineCache                  *__restrict cache,
                              const GPURenderPipelineCreateInfo *__restrict info,
                              GPUPipelineCompileHandle          *__restrict outHandle);

GPU_EXPORT
GPUResult
GPUPollRenderPipelineCompile(GPUDevice                *__restrict device,
                             GPUPipelineCompileHandle             handle,
                             GPUPipelineCompileStatus *__restrict outStatus,
                             GPURenderPipeline       **__restrict outPipeline);

/* native bytes per sample for a typed USL imageblock entry; zero without metadata. */
GPU_EXPORT
uint32_t
GPUGetRenderPipelineImageblockSampleLength(const GPURenderPipeline *pipeline);

GPU_EXPORT
void
GPUDestroyRenderPipeline(GPURenderPipeline *pipeline);

#ifdef __cplusplus
}
#endif
#endif /* gpu_pipeline_h */
