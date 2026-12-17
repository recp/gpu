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

#ifndef gpu_tile_internal_h
#define gpu_tile_internal_h

#include "../common.h"

/* emulated tile shading (tile.c): where a backend has no tile memory a tile
 * kernel is a compute kernel of its threads per tile, dispatched over the
 * pass's tiles between its rendering, and its imageblock a storage buffer
 * of every tile's records (USL's imageblock_<w>x<h>s<s>g<g>t<x>x<y> atom) */

/* a tile kernel compiled for one tile size and threads per tile */
typedef struct GPUTileVariant {
  struct GPUTileVariant *next;
  GPUShaderLibrary      *library;  /* its own compile; NULL: the pipeline's library's */
  GPUComputePipeline    *pipeline; /* NULL: it failed */
  uint32_t               key;      /* tileWidth, tileHeight, threads x, y: a byte each */
} GPUTileVariant;

typedef struct GPUTileEmulation {
  struct ShaderUSLSource *source;   /* the library's artifact and target, the pipeline's own copy */
  GPUShaderLibrary       *library;  /* what the default tile compiled from (the pipeline's layout's) */
  GPUPipelineLayout      *layout;   /* the pipeline's groups, empty ones, then the imageblock's */
  GPUTileVariant         *variants; /* added under lock, read without */
  void                   *lock;
  char                   *entryPoint;
  uint32_t                groupCount; /* the pipeline layout's */
  uint32_t                group;      /* the imageblock's; UINT32_MAX: no imageblock */
  uint32_t                stride;     /* a record's bytes */
  uint32_t                libraryGroup; /* the library's own compile's imageblock group */
} GPUTileEmulation;

struct GPUTilePipeline {
  GPUApi                    *api;
  GPUDevice                 *device;
  GPUPipelineLayout         *layout;
  void                      *native;
  GPUTilePipelineProperties  properties;
  GPUFormat                  colorFormats[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS];
  uint32_t                   colorCount;
  uint32_t                   sampleCount;
  uint32_t                   requiredGroupMask;
  uint32_t                   pushConstantSize;
  GPUShaderStageFlags        sourceStage;
  GPUTileEmulation          *emulated; /* a backend without tile memory */
  bool                       nonSquareDispatch;
};

/* a render pipeline whose fragment reads or writes an emulated imageblock
 * (USL's imageblock atom with raster_order): the buffer at a group of its own,
 * which the pass binds with the pipeline (tileRenderBind) */
typedef struct GPUTileRender {
  GPUShaderLibrary  *library;    /* compiled for its samples and group; NULL: the caller's library */
  GPUPipelineLayout *layout;     /* the caller's groups, empty ones, then the imageblock's */
  uint32_t           groupCount; /* the caller's */
  uint32_t           group;
  uint32_t           stride;     /* a record's bytes */
} GPUTileRender;

/* an imageblock buffer: 16-byte header (pitch, samples), then the records */
typedef struct GPUTileBlock {
  struct GPUTileBlock *next;
  GPUBuffer           *buffer;
  GPUBindGroup        *group;
  uint64_t             size;
  uint32_t             pitch;
  uint32_t             samples;
} GPUTileBlock;

/* an emulated tile pass: how its rendering resumes after tile work */
typedef struct GPUTilePass {
  struct GPUTilePass                   *next;
  GPUComputePassEncoder                *compute; /* while suspended */
  GPUTileBlock                         *block;
  GPURenderPassCreateInfo               info;    /* every attachment stored; loaded after the first segment */
  GPURenderPassColorAttachment          colors[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS];
  GPURenderPassDepthStencilAttachment   depthStencil;
  GPUPassTimestampWrites                timestamps;
  GPUShadingRateAttachmentEXT           shadingRate;
  GPURasterizationRateMapRenderPassEXT  rateMap;
  uint32_t                              width, height;
  uint32_t                              tileWidth, tileHeight;
} GPUTilePass;

GPU_HIDE
void
initTileDevice(GPUDevice *device);

GPU_HIDE
void
destroyTileDevice(GPUDevice *device);

/* a render pass's emulated tile state: made before its first segment begins
 * (info: the one to begin with), let go when it ends. a pass with imageblock
 * storage takes its buffer here, which its fragments and tile kernels share */
GPU_HIDE
GPUTilePass*
tilePassBegin(GPUCommandBuffer              *cmdb,
              const GPURenderPassCreateInfo *info,
              const GPUTileRenderPassEXT    *tile);

GPU_HIDE
void
tilePassBegun(GPUTilePass *tilePass);

GPU_HIDE
void
tilePassRelease(GPUDevice *device, GPUTilePass *tilePass);

/* GPUEndRenderPass of an emulated tile pass */
GPU_HIDE
void
tilePassEnd(GPURenderPassEncoder *pass);

/* rendering after tile work: the pass's next segment */
GPU_HIDE
bool
tilePassResume(GPURenderPassEncoder *pass);

/* every render command of a pass emulating tile shading begins here */
static GPU_INLINE bool
tilePassRender(GPURenderPassEncoder *pass) {
  return !pass->_tileSuspended || tilePassResume(pass);
}

/* a render pipeline's emulated imageblock (*outRender NULL: its fragment has
 * none): entries the pipeline's, the fragment last */
GPU_HIDE
GPUResult
tileRenderCreate(GPUDevice           *device,
                 GPUShaderLibrary    *library,
                 GPUPipelineLayout   *layout,
                 const char *const   *entries,
                 uint32_t             entryCount,
                 uint32_t             sampleCount,
                 GPUTileRender      **outRender);

GPU_HIDE
void
tileRenderDestroy(GPUTileRender *render);

/* the pass's imageblock for a pipeline just bound; false: the pass has none */
GPU_HIDE
bool
tileRenderReady(const GPURenderPassEncoder *pass);

GPU_HIDE
void
tileRenderBind(GPURenderPassEncoder *pass, const GPUTileRender *render);

/* a command buffer done with: its imageblock buffers back to the device */
GPU_HIDE
void
tileReleaseBlocks(GPUCommandBuffer *cmdb);

GPU_HIDE
bool
tileRenderPassExtension(const GPURenderPassCreateInfo *info,
                        const GPUDevice              *device,
                        const GPUTileRenderPassEXT   **outTile);

#endif /* gpu_tile_internal_h */
