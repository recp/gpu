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

#ifndef gpu_api_tile_h
#define gpu_api_tile_h

#include <gpu/tile.h>

/* emulated tile shading's barriers: memory the next work reads or writes,
 * written by the work before */
typedef enum GPUTileBarrier {
  GPU_TILE_BARRIER_RENDER_TO_COMPUTE  = 0, /* the pass's draws and attachments, and earlier tile work and uploads */
  GPU_TILE_BARRIER_COMPUTE_TO_COMPUTE = 1, /* in one compute pass */
  GPU_TILE_BARRIER_COMPUTE_TO_RENDER  = 2, /* and the attachments the suspended pass stored, for its loads */
  GPU_TILE_BARRIER_PASS_TO_PASS       = 3  /* an imageblock an earlier pass's fragments and tile work wrote */
} GPUTileBarrier;

typedef struct GPUTileApi {
  GPUResult (*createPipeline)(GPUDevice *device,
                              const GPUTilePipelineCreateInfo *info,
                              GPUTilePipeline *pipeline);
  void (*destroyPipeline)(GPUTilePipeline *pipeline);
  GPUResult (*bindPipeline)(GPURenderPassEncoder *pass, GPUTilePipeline *pipeline);
  GPUResult (*bindGroup)(GPURenderPassEncoder *pass,
                          uint32_t groupIndex,
                          GPUBindGroup *group,
                          uint32_t dynamicOffsetCount,
                          const uint32_t *dynamicOffsets);
  GPUResult (*pushConstants)(GPURenderPassEncoder *pass,
                              const void *data,
                              uint32_t sizeBytes);
  void (*dispatch)(GPURenderPassEncoder *pass, uint32_t width, uint32_t height);
  void (*getSize)(const GPURenderPassEncoder *pass, uint32_t *width, uint32_t *height);

  /* emulated tile shading, without tile memory (api/tile.c): a tile kernel
   * is a compute dispatch over the pass's tiles, its imageblock a storage
   * buffer. the first tile dispatch after rendering suspends the pass: its
   * attachments stored, resolved as its begin asked, no present transition.
   * rendering after resumes it, loading every attachment; a pass ending
   * suspended only finishes (present transitions, labels) */
  bool      emulated;
  uint32_t  pushConstantGroup; /* the group push constants take, no imageblock's; UINT32_MAX: none */
  uint32_t  (*maxThreads)(GPUDevice *device);
  void      (*suspendRender)(GPURenderPassEncoder *pass);
  GPUResult (*resumeRender)(GPURenderPassEncoder *pass, const GPURenderPassCreateInfo *info);
  void      (*endSuspended)(GPURenderPassEncoder *pass);
  void      (*barrier)(GPUCommandBuffer *cmdb, GPUTileBarrier kind);
} GPUTileApi;

#endif /* gpu_api_tile_h */
