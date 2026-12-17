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

#include "../../common.h"
#include "../buffer_internal.h"
#include "../cmdqueue_internal.h"
#include "../descr/descriptor_internal.h"
#include "../device_internal.h"
#include "pipeline_internal.h"
#include "rce_internal.h"
#include "../tile_internal.h"

#if GPU_BUILD_WITH_VALIDATION
#  include <math.h>
#else
#  define renderValidationError(pass, message) ((void)0)
#  define renderBindingsComplete(pass) true
#endif

static GPUDevice*
renderPassDevice(const GPURenderPassEncoder *pass) {
  if (!pass) {
    return NULL;
  }

  if (pass->_device) {
    return pass->_device;
  }

  if (!pass->_cmdb || !pass->_cmdb->_queue) {
    return NULL;
  }

  return pass->_cmdb->_queue->_device;
}

static GPUApi*
renderPassApi(const GPURenderPassEncoder *pass) {
  if (pass && pass->_api) {
    return pass->_api;
  }

  return deviceApi(renderPassDevice(pass));
}

#if GPU_BUILD_WITH_VALIDATION
static bool
validViewport(const GPUViewport *viewport) {
  return viewport
         && isfinite(viewport->x)
         && isfinite(viewport->y)
         && isfinite(viewport->width)
         && isfinite(viewport->height)
         && isfinite(viewport->minDepth)
         && isfinite(viewport->maxDepth)
         && viewport->width > 0.0f
         && viewport->height > 0.0f
         && viewport->minDepth >= 0.0f
         && viewport->minDepth <= 1.0f
         && viewport->maxDepth >= 0.0f
         && viewport->maxDepth <= 1.0f;
}
#endif

#if GPU_BUILD_WITH_VALIDATION
static void
renderValidationError(const GPURenderPassEncoder *pass,
                      const char                 *message) {
  deviceRecordValidationError(renderPassDevice(pass), message);
}

static inline bool
renderBindingsComplete(const GPURenderPassEncoder *pass) {
  if (!deviceValidationEnabled(renderPassDevice(pass))) {
    return true;
  }

  return pipelineLayoutMaskIsBound(pass->_pipelineLayout,
                                   pass->_boundGroupLayouts,
                                   GPU_ENCODER_MAX_BIND_GROUPS,
                                   pass->_requiredBindGroupMask);
}
#endif

static GPUPrimitiveType
primitiveTypeFromTopology(GPUPrimitiveTopology topology) {
  switch (topology) {
    case GPU_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return GPUPrimitiveTypePoint;
    case GPU_PRIMITIVE_TOPOLOGY_LINE_LIST:
      return GPUPrimitiveTypeLine;
    case GPU_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return GPUPrimitiveTypeLineStrip;
    case GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      return GPUPrimitiveTypeTriangleStrip;
    case GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
    default:
      return GPUPrimitiveTypeTriangle;
  }
}

static bool
validIndexType(GPUIndexType indexType) {
  return indexType == GPU_INDEX_TYPE_UINT16
         || indexType == GPU_INDEX_TYPE_UINT32;
}

#if GPU_BUILD_WITH_VALIDATION
static bool
validDynamicStateApplyInfo(const GPUDynamicStateApplyInfo *info) {
  const GPUDynamicStateMask validMask = GPU_DYNAMIC_STATE_VIEWPORT_BIT
                                       | GPU_DYNAMIC_STATE_SCISSOR_BIT
                                       | GPU_DYNAMIC_STATE_BLEND_CONSTANT_BIT
                                       | GPU_DYNAMIC_STATE_STENCIL_REFERENCE_BIT;

  if (!info) {
    return false;
  }

  if (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_DYNAMIC_STATE_APPLY_INFO) {
    return false;
  }

  if (info->chain.structSize != 0 && info->chain.structSize < sizeof(*info)) {
    return false;
  }

  return (info->mask & ~validMask) == 0u;
}
#endif

static bool
validPushConstantRange(uint32_t    limit,
                       uint32_t    offset,
                       uint32_t    sizeBytes,
                       const void *data) {
  if (sizeBytes == 0u) {
    return true;
  }

  if (!data || offset > limit || ((offset | sizeBytes) & 3u) != 0u) {
    return false;
  }

  return sizeBytes <= limit - offset;
}

#if GPU_BUILD_WITH_VALIDATION
static bool
renderPipelineMatchesPass(const GPURenderPassEncoder *pass,
                          const GPURenderPipeline    *pipeline) {
  uint32_t i;

  if (pipeline->_colorTargetCount != pass->_colorAttachmentCount) {
    return false;
  }

  for (i = 0; i < pipeline->_colorTargetCount; i++) {
    if (pipeline->_colorTargetFormats[i] != pass->_colorAttachmentFormats[i]
        || pipeline->_sampleCount != pass->_colorAttachmentSampleCounts[i]) {
      return false;
    }

    if (pass->_colorAttachmentHasResolve[i] && pipeline->_sampleCount <= 1u) {
      return false;
    }
  }

  if (pipeline->_depthStencilFormat != pass->_depthStencilFormat) {
    return false;
  }

  if (pass->_depthStencilFormat != GPU_FORMAT_UNDEFINED
      && pipeline->_sampleCount != pass->_depthStencilSampleCount) {
    return false;
  }

  return true;
}
#endif

static bool
validIndirectBatch(GPUBuffer *argsBuffer,
                   uint64_t   argsOffset,
                   uint32_t   commandCount,
                   uint32_t   strideBytes,
                   uint32_t   commandSize) {
  uint64_t maxCommandIndex;
  uint64_t lastCommandOffset;

  if (!bufferHasUsage(argsBuffer, GPU_BUFFER_USAGE_INDIRECT)
      || (argsOffset & 3u) != 0u
      || commandCount == 0u
      || strideBytes < commandSize
      || (strideBytes & 3u) != 0u
      || commandSize > UINT64_MAX - argsOffset) {
    return false;
  }

  maxCommandIndex = (uint64_t)commandCount - 1u;

  if (maxCommandIndex > (UINT64_MAX - argsOffset - commandSize) / strideBytes) {
    return false;
  }

  lastCommandOffset = argsOffset + maxCommandIndex * strideBytes;

  return bufferRangeValid(argsBuffer, lastCommandOffset, commandSize);
}

static bool
validIndexRange(GPUBuffer   *buffer,
                uint64_t     baseOffset,
                GPUIndexType indexType,
                uint32_t     firstIndex,
                uint32_t     indexCount) {
  uint64_t indexSize;
  uint64_t firstByte;
  uint64_t byteCount;

  indexSize = indexType == GPU_INDEX_TYPE_UINT32 ? 4u : 2u;

  if (firstIndex > UINT64_MAX / indexSize
      || indexCount > UINT64_MAX / indexSize) {
    return false;
  }

  firstByte = (uint64_t)firstIndex * indexSize;
  byteCount = (uint64_t)indexCount * indexSize;

  if (baseOffset > UINT64_MAX - firstByte) {
    return false;
  }

  return bufferRangeValid(buffer, baseOffset + firstByte, byteCount);
}

static void
bindRenderVertexBuffer(GPURenderPassEncoder  *pass,
                       GPUVertexInputBufferFn bind,
                       GPUBuffer             *buf,
                       uint64_t               off,
                       uint32_t               index) {
  uint32_t slotBit;

  frameStatsRecordBindRequest(pass->_stats);

  if (index < GPU__RENDER_VERTEX_SHADOW_SLOT_COUNT) {
    slotBit = 1u << index;

    if ((pass->_vertexBufferMask & slotBit) != 0u
        && pass->_vertexBuffers[index] == buf
        && pass->_vertexBufferOffsets[index] == off) {
      return;
    }
  } else {
    slotBit = 0u;
  }

  bind(pass, buf, off, index);
  frameStatsRecordBindEmission(pass->_stats);

  if (slotBit != 0u) {
    pass->_vertexBuffers[index]       = buf;
    pass->_vertexBufferOffsets[index] = off;
    pass->_vertexBufferMask          |= slotBit;
  }
}

static GPU_INLINE void
gpu_setViewport(GPURenderPassEncoder *pass,
                GPUApi               *api,
                const GPUViewport    *viewport) {
#if GPU_BUILD_WITH_VALIDATION
  if (!validViewport(viewport)) {
    renderValidationError(pass, "GPUSetViewport ignored invalid viewport");
    return;
  }
#endif
  frameStatsRecordStateRequest(pass->_stats);

  if ((pass->_dynamicStateMask & GPU_DYNAMIC_STATE_VIEWPORT_BIT) != 0u
      && memcmp(&pass->_viewport, viewport, sizeof(*viewport)) == 0)
    return;

  if (!api || !api->rce.viewport)
    return;

  api->rce.viewport(pass, viewport);
  pass->_viewport          = *viewport;
  pass->_dynamicStateMask |= GPU_DYNAMIC_STATE_VIEWPORT_BIT;
  frameStatsRecordStateEmission(pass->_stats);
}

static GPU_INLINE void
setScissor(GPURenderPassEncoder *pass,
           GPUApi               *api,
           const GPUScissorRect *scissor) {
  frameStatsRecordStateRequest(pass->_stats);

  if ((pass->_dynamicStateMask & GPU_DYNAMIC_STATE_SCISSOR_BIT) != 0u
      && memcmp(&pass->_scissor, scissor, sizeof(*scissor)) == 0)
    return;

  if (!api || !api->rce.scissor)
    return;

  api->rce.scissor(pass, scissor);
  pass->_scissor           = *scissor;
  pass->_dynamicStateMask |= GPU_DYNAMIC_STATE_SCISSOR_BIT;
  frameStatsRecordStateEmission(pass->_stats);
}

static GPU_INLINE void
setBlendConstant(GPURenderPassEncoder *pass,
                 GPUApi               *api,
                 const float           rgba[4]) {
  frameStatsRecordStateRequest(pass->_stats);

  if ((pass->_dynamicStateMask & GPU_DYNAMIC_STATE_BLEND_CONSTANT_BIT) != 0u
      && memcmp(pass->_blendConstant, rgba, sizeof(pass->_blendConstant)) == 0)
    return;

  if (!api || !api->rce.blendConstant)
    return;

  api->rce.blendConstant(pass, rgba);
  memcpy(pass->_blendConstant, rgba, sizeof(pass->_blendConstant));
  pass->_dynamicStateMask |= GPU_DYNAMIC_STATE_BLEND_CONSTANT_BIT;
  frameStatsRecordStateEmission(pass->_stats);
}

static GPU_INLINE void
setStencilReference(GPURenderPassEncoder *pass,
                    GPUApi               *api,
                    uint32_t              reference) {
  frameStatsRecordStateRequest(pass->_stats);

  if ((pass->_dynamicStateMask & GPU_DYNAMIC_STATE_STENCIL_REFERENCE_BIT) != 0u
      && pass->_stencilReference == reference)
    return;

  if (!api || !api->rce.stencilReference)
    return;

  api->rce.stencilReference(pass, reference);
  pass->_stencilReference  = reference;
  pass->_dynamicStateMask |= GPU_DYNAMIC_STATE_STENCIL_REFERENCE_BIT;
  frameStatsRecordStateEmission(pass->_stats);
}

GPU_HIDE
void
setRenderVertexBuffer(GPURenderPassEncoder *pass,
                      GPUBuffer            *buf,
                      uint64_t              off,
                      uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !buf)
    return;

  if (!(api = renderPassApi(pass)) || !api->rce.vertexBuffer)
    return;

  api->rce.vertexBuffer(pass, buf, off, index);
}

GPU_HIDE
void
setRenderVertexTexture(GPURenderPassEncoder *pass,
                       GPUTextureView       *view,
                       uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !view)
    return;

  if (!(api = renderPassApi(pass)))
    return;

  if (api->rce.setVertexTexture) {
    api->rce.setVertexTexture(pass, view, index);
  }
}

GPU_HIDE
void
setRenderVertexSampler(GPURenderPassEncoder *pass,
                       GPUSampler           *sampler,
                       uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !sampler)
    return;

  if (!(api = renderPassApi(pass)))
    return;

  if (api->rce.setVertexSampler) {
    api->rce.setVertexSampler(pass, sampler, index);
  }
}

GPU_HIDE
void
setRenderVertexAccelerationStructure(GPURenderPassEncoder        *pass,
                                     GPUAccelerationStructureEXT *structure,
                                     uint32_t                     index) {
  GPUApi *api;

  if (!pass || pass->_ended || !structure
      || !(api = renderPassApi(pass))
      || !api->rce.setVertexAccelerationStructure) {
    return;
  }

  api->rce.setVertexAccelerationStructure(pass, structure, index);
}

GPU_HIDE
void
setRenderTaskBuffer(GPURenderPassEncoder *pass,
                    GPUBuffer            *buf,
                    uint64_t              off,
                    uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !buf
      || !(api = renderPassApi(pass)) || !api->rce.taskBuffer) {
    return;
  }

  api->rce.taskBuffer(pass, buf, off, index);
}

GPU_HIDE
void
setRenderTaskTexture(GPURenderPassEncoder *pass,
                     GPUTextureView       *view,
                     uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !view
      || !(api = renderPassApi(pass)) || !api->rce.setTaskTexture) {
    return;
  }

  api->rce.setTaskTexture(pass, view, index);
}

GPU_HIDE
void
setRenderTaskSampler(GPURenderPassEncoder *pass,
                     GPUSampler           *sampler,
                     uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !sampler
      || !(api = renderPassApi(pass)) || !api->rce.setTaskSampler) {
    return;
  }

  api->rce.setTaskSampler(pass, sampler, index);
}

GPU_HIDE
void
setRenderMeshBuffer(GPURenderPassEncoder *pass,
                    GPUBuffer            *buf,
                    uint64_t              off,
                    uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !buf
      || !(api = renderPassApi(pass)) || !api->rce.meshBuffer) {
    return;
  }

  api->rce.meshBuffer(pass, buf, off, index);
}

GPU_HIDE
void
setRenderMeshTexture(GPURenderPassEncoder *pass,
                     GPUTextureView       *view,
                     uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !view
      || !(api = renderPassApi(pass)) || !api->rce.setMeshTexture) {
    return;
  }

  api->rce.setMeshTexture(pass, view, index);
}

GPU_HIDE
void
setRenderMeshSampler(GPURenderPassEncoder *pass,
                     GPUSampler           *sampler,
                     uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !sampler
      || !(api = renderPassApi(pass)) || !api->rce.setMeshSampler) {
    return;
  }

  api->rce.setMeshSampler(pass, sampler, index);
}

GPU_HIDE
void
setRenderFragmentBuffer(GPURenderPassEncoder *pass,
                        GPUBuffer            *buf,
                        uint64_t              off,
                        uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !buf)
    return;

  if (!(api = renderPassApi(pass)) || !api->rce.fragmentBuffer)
    return;

  api->rce.fragmentBuffer(pass, buf, off, index);
}

GPU_HIDE
void
setRenderFragmentTexture(GPURenderPassEncoder *pass,
                         GPUTextureView       *view,
                         uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !view)
    return;

  if (!(api = renderPassApi(pass)) || !api->rce.setFragmentTexture)
    return;

  api->rce.setFragmentTexture(pass, view, index);
}

GPU_HIDE
void
setRenderFragmentSampler(GPURenderPassEncoder *pass,
                         GPUSampler           *sampler,
                         uint32_t              index) {
  GPUApi *api;

  if (!pass || pass->_ended || !sampler)
    return;

  if (!(api = renderPassApi(pass)))
    return;

  if (api->rce.setFragmentSampler) {
    api->rce.setFragmentSampler(pass, sampler, index);
  }
}

GPU_HIDE
void
setRenderFragmentAccelerationStructure(GPURenderPassEncoder        *pass,
                                       GPUAccelerationStructureEXT *structure,
                                       uint32_t                     index) {
  GPUApi *api;

  if (!pass || pass->_ended || !structure
      || !(api = renderPassApi(pass))
      || !api->rce.setFragmentAccelerationStructure) {
    return;
  }

  api->rce.setFragmentAccelerationStructure(pass, structure, index);
}

GPU_EXPORT
void
GPUBindRenderPipeline(GPURenderPassEncoder *pass, GPURenderPipeline *pipeline) {
  GPURenderPipelineState state;
  GPUApi                *api;
#if GPU_BUILD_WITH_VALIDATION
  GPUDevice             *device;
#endif

  if (!pass || pass->_ended || !pipeline || !pipeline->_state
      || !pipeline->_layout)
    return;

  if (!tilePassRender(pass))
    return;

  if (pass->_pipeline == pipeline) {
    frameStatsRecordBindRequest(pass->_stats);
    return;
  }
  if (pipeline->_imageblockSampleLength > pass->_tileImageblockSampleLength
      || (pipeline->_tileRender && !tileRenderReady(pass))) {
    renderValidationError(pass, "GPUBindRenderPipeline skipped: insufficient imageblock storage");
    return;
  }

#if GPU_BUILD_WITH_VALIDATION
  if (!renderPipelineMatchesPass(pass, pipeline))
    return;

  device = renderPassDevice(pass);

  if (pipeline->_api != renderPassApi(pass)
      || pipeline->_layout->_device != device) {
    renderValidationError(pass,
                          "GPUBindRenderPipeline skipped: device mismatch");
    return;
  }
#endif
  if (!(api = renderPassApi(pass)) || !api->rce.setRenderPipelineState)
    return;

  frameStatsRecordBindRequest(pass->_stats);

  if (pass->_pipelineLayout != pipeline->_layout) {
    memset(pass->_boundGroups, 0, sizeof(pass->_boundGroups));
    memset(pass->_boundGroupLayouts, 0, sizeof(pass->_boundGroupLayouts));
    memset(pass->_boundDynamicOffsetCounts,
           0,
           sizeof(pass->_boundDynamicOffsetCounts));
  }

  pass->_pipelineLayout = pipeline->_layout;

  state._priv = pipeline->_state;
  api->rce.setRenderPipelineState(pass,
                                  &state,
                                  pipeline->_cullMode,
                                  pipeline->_frontFace);

  /* a fragment's emulated imageblock: the pass's buffer */
  if (pipeline->_tileRender)
    tileRenderBind(pass, pipeline->_tileRender);

  frameStatsRecordBindEmission(pass->_stats);
  pass->_hasTilePipeline       = false;
  pass->_hasPipeline           = true;
  pass->_pipeline              = pipeline;
  pass->_requiredBindGroupMask = pipeline->_requiredBindGroupMask;
  pass->_primitiveType         = primitiveTypeFromTopology(pipeline->_primitiveTopology);
  pass->_pushConstantSizeBytes = pipeline->_pushConstantSizeBytes;
  pass->_pushConstantStages    = pipeline->_pushConstantStages
                                 & (GPU_SHADER_STAGE_VERTEX_BIT
                                    | GPU_SHADER_STAGE_FRAGMENT_BIT
                                    | GPU_SHADER_STAGE_TASK_BIT
                                    | GPU_SHADER_STAGE_MESH_BIT);
  pass->_meshPipeline         = pipeline->_mesh;
  pass->_pushConstantsEmitted = false;

  if (pass->_pushConstantSizeBytes > 0u) {
    memset(pass->_pushConstants, 0, pass->_pushConstantSizeBytes);
  }
}

GPU_EXPORT
void
GPUBindVertexBuffers(GPURenderPassEncoder   *pass,
                     uint32_t                firstSlot,
                     uint32_t                count,
                     const GPUBufferBinding *bindings) {
  GPUApi                *api;
  GPUVertexInputBufferFn bind;
  uint32_t               i;

  if (!pass || pass->_ended || !bindings)
    return;

  if (!tilePassRender(pass))
    return;

  if (count == 0 || firstSlot > UINT32_MAX - (count - 1u))
    return;

  bind = pass->_vertexInputBuffer;

  if (!bind) {
    if (!(api = renderPassApi(pass))
        || !(bind = api->rce.vertexInputBuffer))
      return;
  }

  if (count == 1u) {
    if (!bindings->buffer) {
      return;
    }
#if GPU_BUILD_WITH_VALIDATION
    if (!bufferHasUsage(bindings->buffer, GPU_BUFFER_USAGE_VERTEX)
        || !bufferOffsetValid(bindings->buffer, bindings->offset)) {
      return;
    }
#endif
    bindRenderVertexBuffer(pass,
                           bind,
                           bindings->buffer,
                           bindings->offset,
                           firstSlot);
    return;
  }

  for (i = 0; i < count; i++) {
    if (!bindings[i].buffer) {
      continue;
    }
#if GPU_BUILD_WITH_VALIDATION
    if (!bufferHasUsage(bindings[i].buffer, GPU_BUFFER_USAGE_VERTEX)
        || !bufferOffsetValid(bindings[i].buffer, bindings[i].offset)) {
      continue;
    }
#endif
    bindRenderVertexBuffer(pass,
                           bind,
                           bindings[i].buffer,
                           bindings[i].offset,
                           firstSlot + i);
  }
}

GPU_EXPORT
void
GPUBindIndexBuffer(GPURenderPassEncoder *pass,
                   GPUBuffer            *indexBuffer,
                   uint64_t              offset,
                   GPUIndexType          indexType) {
  if (!pass || pass->_ended || !indexBuffer)
    return;

  if (!validIndexType(indexType))
    return;

  if (!bufferHasUsage(indexBuffer, GPU_BUFFER_USAGE_INDEX)
      || !bufferOffsetValid(indexBuffer, offset))
    return;

  pass->_indexBuffer       = indexBuffer;
  pass->_indexBufferOffset = offset;
  pass->_indexType         = indexType;
  pass->_hasIndexBuffer    = true;
}

GPU_EXPORT
void
GPUSetViewport(GPURenderPassEncoder *pass, const GPUViewport *viewport) {
  if (!pass || pass->_ended || !viewport)
    return;

  if (!tilePassRender(pass))
    return;

  gpu_setViewport(pass, renderPassApi(pass), viewport);
}

GPU_EXPORT
void
GPUSetScissor(GPURenderPassEncoder *pass, const GPUScissorRect *scissor) {
  if (!pass || pass->_ended || !scissor)
    return;

  if (!tilePassRender(pass))
    return;

  setScissor(pass, renderPassApi(pass), scissor);
}

GPU_EXPORT
void
GPUSetBlendConstant(GPURenderPassEncoder *pass, const float rgba[4]) {
  if (!pass || pass->_ended || !rgba)
    return;

  if (!tilePassRender(pass))
    return;

  setBlendConstant(pass, renderPassApi(pass), rgba);
}

GPU_EXPORT
void
GPUSetStencilReference(GPURenderPassEncoder *pass, uint32_t reference) {
  if (!pass || pass->_ended)
    return;

  if (!tilePassRender(pass))
    return;

  setStencilReference(pass, renderPassApi(pass), reference);
}

GPU_EXPORT
void
GPUSetRenderPushConstants(GPURenderPassEncoder *pass,
                          uint32_t              offset,
                          uint32_t              sizeBytes,
                          const void           *data) {
  GPUApi *api;

  if (!pass || pass->_ended || !pass->_hasPipeline
      || pass->_pushConstantSizeBytes == 0u
      || pass->_pushConstantStages == 0u) {
    return;
  }

  if (!tilePassRender(pass))
    return;

  if (!validPushConstantRange(pass->_pushConstantSizeBytes,
                              offset,
                              sizeBytes,
                              data)) {
    return;
  }

  if (sizeBytes == 0u) {
    return;
  }

  frameStatsRecordStateRequest(pass->_stats);

  if (pass->_pushConstantsEmitted
      && memcmp(pass->_pushConstants + offset, data, sizeBytes) == 0) {
    return;
  }

  if (!(api = renderPassApi(pass)) || !api->rce.pushConstants) {
    return;
  }

  memcpy(pass->_pushConstants + offset, data, sizeBytes);
  api->rce.pushConstants(pass,
                         pass->_pushConstantStages,
                         pass->_pushConstants,
                         pass->_pushConstantSizeBytes);
  pass->_pushConstantsEmitted = true;
  frameStatsRecordStateEmission(pass->_stats);
}

GPU_EXPORT
void
GPUDraw(GPURenderPassEncoder *pass,
        uint32_t              vertexCount,
        uint32_t              instanceCount,
        uint32_t              firstVertex,
        uint32_t              firstInstance) {
  GPUApi             *api;
  GPUDrawPrimitivesFn draw;

  if (!pass || pass->_ended)
    return;

  if (!tilePassRender(pass))
    return;

  if (!pass->_hasPipeline) {
    renderValidationError(pass, "GPUDraw skipped: no render pipeline bound");
    return;
  }

  if (pass->_meshPipeline) {
    renderValidationError(pass, "GPUDraw skipped: mesh pipeline bound");
    return;
  }

  if (!renderBindingsComplete(pass)) {
    renderValidationError(pass, "GPUDraw skipped: missing render bind group");
    return;
  }

  if (vertexCount == 0 || instanceCount == 0) {
    renderValidationError(pass, "GPUDraw skipped: zero draw count");
    return;
  }

  draw = pass->_drawPrimitives;

  if (!draw) {
    if (!(api = renderPassApi(pass)) || !(draw = api->rce.drawPrimitives))
      return;
  }

  draw(pass,
       pass->_primitiveType,
       firstVertex,
       vertexCount,
       instanceCount,
       firstInstance);
  frameStatsRecordDraws(pass->_stats, 1u);
}

GPU_EXPORT
void
GPUDrawIndexed(GPURenderPassEncoder *pass,
               uint32_t              indexCount,
               uint32_t              instanceCount,
               uint32_t              firstIndex,
               int32_t               vertexOffset,
               uint32_t              firstInstance) {
  GPUApi               *api;
  GPUDrawIndexedPrimsFn draw;

  if (!pass || pass->_ended)
    return;

  if (!tilePassRender(pass))
    return;

  if (!pass->_hasPipeline) {
    renderValidationError(pass, "GPUDrawIndexed skipped: no render pipeline bound");
    return;
  }

  if (pass->_meshPipeline) {
    renderValidationError(pass,
                          "GPUDrawIndexed skipped: mesh pipeline bound");
    return;
  }

  if (!renderBindingsComplete(pass)) {
    renderValidationError(pass, "GPUDrawIndexed skipped: missing render bind group");
    return;
  }

  if (indexCount == 0 || instanceCount == 0) {
    renderValidationError(pass, "GPUDrawIndexed skipped: zero draw count");
    return;
  }

  if (!pass->_hasIndexBuffer
      || !validIndexRange(pass->_indexBuffer,
                          pass->_indexBufferOffset,
                          pass->_indexType,
                          firstIndex,
                          indexCount)) {
    renderValidationError(pass, "GPUDrawIndexed skipped: invalid index buffer");
    return;
  }

  draw = pass->_drawIndexedPrims;

  if (!draw) {
    if (!(api = renderPassApi(pass)) || !(draw = api->rce.drawIndexedPrims))
      return;
  }

  draw(pass,
       indexCount,
       instanceCount,
       firstIndex,
       vertexOffset,
       firstInstance);
  frameStatsRecordDraws(pass->_stats, 1u);
}

GPU_EXPORT
void
GPUDrawMeshEXT(GPURenderPassEncoder *pass,
               uint32_t              groupCountX,
               uint32_t              groupCountY,
               uint32_t              groupCountZ) {
  GPURenderPipeline *pipeline;
  GPUApi            *api;

  if (!pass || pass->_ended) {
    return;
  }

  if (!tilePassRender(pass))
    return;

  if (!pass->_hasPipeline || !pass->_meshPipeline) {
    renderValidationError(pass,
                          "GPUDrawMeshEXT skipped: no mesh pipeline bound");
    return;
  }

  if (!renderBindingsComplete(pass)) {
    renderValidationError(pass,
                          "GPUDrawMeshEXT skipped: missing render bind group");
    return;
  }

  if (groupCountX == 0u || groupCountY == 0u || groupCountZ == 0u) {
    renderValidationError(pass,
                          "GPUDrawMeshEXT skipped: zero group count");
    return;
  }

  if (!(api = renderPassApi(pass)) || !api->rce.drawMesh) {
    return;
  }

  pipeline = pass->_pipeline;
  api->rce.drawMesh(pass,
                    groupCountX,
                    groupCountY,
                    groupCountZ,
                    pipeline->_taskWorkgroupSize,
                    pipeline->_meshWorkgroupSize);
  frameStatsRecordDraws(pass->_stats, 1u);
}

GPU_EXPORT
void
GPUDrawIndirect(GPURenderPassEncoder *pass,
                GPUBuffer            *argsBuffer,
                uint64_t              argsOffset) {
  GPUApi *api;

  if (!pass || pass->_ended)
    return;

  if (!tilePassRender(pass))
    return;

  if (!pass->_hasPipeline) {
    renderValidationError(pass, "GPUDrawIndirect skipped: no render pipeline bound");
    return;
  }

  if (pass->_meshPipeline) {
    renderValidationError(pass,
                          "GPUDrawIndirect skipped: mesh pipeline bound");
    return;
  }

  if (!renderBindingsComplete(pass)) {
    renderValidationError(pass, "GPUDrawIndirect skipped: missing render bind group");
    return;
  }

  if (!bufferHasUsage(argsBuffer, GPU_BUFFER_USAGE_INDIRECT)
      || (argsOffset & 3u) != 0u
      || !bufferRangeValid(argsBuffer, argsOffset, 16u)) {
    renderValidationError(pass, "GPUDrawIndirect skipped: invalid indirect buffer");
    return;
  }

  if (!(api = renderPassApi(pass)) || !api->rce.drawPrimitivesIndirect)
    return;

  api->rce.drawPrimitivesIndirect(pass,
                                  pass->_primitiveType,
                                  argsBuffer,
                                  argsOffset);
  frameStatsRecordDraws(pass->_stats, 1u);
}

GPU_EXPORT
void
GPUDrawIndexedIndirect(GPURenderPassEncoder *pass,
                       GPUBuffer            *argsBuffer,
                       uint64_t              argsOffset) {
  GPUApi *api;

  if (!pass || pass->_ended)
    return;

  if (!tilePassRender(pass))
    return;

  if (!pass->_hasPipeline) {
    renderValidationError(pass, "GPUDrawIndexedIndirect skipped: no render pipeline bound");
    return;
  }

  if (pass->_meshPipeline) {
    renderValidationError(pass,
                          "GPUDrawIndexedIndirect skipped: mesh pipeline bound");
    return;
  }

  if (!renderBindingsComplete(pass)) {
    renderValidationError(pass, "GPUDrawIndexedIndirect skipped: missing render bind group");
    return;
  }

  if (!pass->_hasIndexBuffer
      || !bufferHasUsage(argsBuffer, GPU_BUFFER_USAGE_INDIRECT)
      || (argsOffset & 3u) != 0u
      || !bufferRangeValid(argsBuffer, argsOffset, 20u)) {
    renderValidationError(pass, "GPUDrawIndexedIndirect skipped: invalid indirect/index buffer");
    return;
  }

  if (!(api = renderPassApi(pass)) || !api->rce.drawIndexedPrimsIndirect)
    return;

  api->rce.drawIndexedPrimsIndirect(pass, argsBuffer, argsOffset);
  frameStatsRecordDraws(pass->_stats, 1u);
}

GPU_EXPORT
void
GPUMultiDrawIndirect(GPURenderPassEncoder *pass,
                     GPUBuffer            *argsBuffer,
                     uint64_t              argsOffset,
                     uint32_t              drawCount,
                     uint32_t              strideBytes) {
  GPUDevice *device;
  GPUApi    *api;

  if (!pass || pass->_ended) {
    return;
  }

  if (!tilePassRender(pass))
    return;

  if (!pass->_hasPipeline) {
    renderValidationError(pass,
                          "GPUMultiDrawIndirect skipped: no render pipeline bound");
    return;
  }

  if (pass->_meshPipeline) {
    renderValidationError(pass,
                          "GPUMultiDrawIndirect skipped: mesh pipeline bound");
    return;
  }

  if (!renderBindingsComplete(pass)) {
    renderValidationError(pass,
                          "GPUMultiDrawIndirect skipped: missing render bind group");
    return;
  }

  if (!validIndirectBatch(argsBuffer,
                          argsOffset,
                          drawCount,
                          strideBytes,
                          16u)) {
    renderValidationError(pass,
                          "GPUMultiDrawIndirect skipped: invalid indirect batch");
    return;
  }

  if (!(api = renderPassApi(pass))) {
    return;
  }

  device = renderPassDevice(pass);

  if (GPUIsFeatureEnabled(device, GPU_FEATURE_MULTI_DRAW)
      && api->rce.multiDrawPrimitivesIndirect
      && api->rce.multiDrawPrimitivesIndirect(pass,
                                              pass->_primitiveType,
                                              argsBuffer,
                                              argsOffset,
                                              drawCount,
                                              strideBytes)) {
    frameStatsRecordDraws(pass->_stats, drawCount);
    return;
  }

  if (!api->rce.drawPrimitivesIndirect) {
    return;
  }

  for (uint32_t i = 0; i < drawCount; i++) {
    api->rce.drawPrimitivesIndirect(pass,
                                    pass->_primitiveType,
                                    argsBuffer,
                                    argsOffset + (uint64_t)i * strideBytes);
  }

  frameStatsRecordDraws(pass->_stats, drawCount);
}

GPU_EXPORT
void
GPUMultiDrawIndexedIndirect(GPURenderPassEncoder *pass,
                            GPUBuffer            *argsBuffer,
                            uint64_t              argsOffset,
                            uint32_t              drawCount,
                            uint32_t              strideBytes) {
  GPUDevice *device;
  GPUApi    *api;

  if (!pass || pass->_ended) {
    return;
  }

  if (!tilePassRender(pass))
    return;

  if (!pass->_hasPipeline) {
    renderValidationError(pass,
                          "GPUMultiDrawIndexedIndirect skipped: no render pipeline bound");
    return;
  }

  if (pass->_meshPipeline) {
    renderValidationError(pass,
                          "GPUMultiDrawIndexedIndirect skipped: mesh pipeline bound");
    return;
  }

  if (!renderBindingsComplete(pass)) {
    renderValidationError(pass,
                          "GPUMultiDrawIndexedIndirect skipped: missing render bind group");
    return;
  }

  if (!pass->_hasIndexBuffer
      || !validIndirectBatch(argsBuffer,
                             argsOffset,
                             drawCount,
                             strideBytes,
                             20u)) {
    renderValidationError(pass,
                          "GPUMultiDrawIndexedIndirect skipped: invalid indirect/index batch");
    return;
  }

  if (!(api = renderPassApi(pass))) {
    return;
  }

  device = renderPassDevice(pass);

  if (GPUIsFeatureEnabled(device, GPU_FEATURE_MULTI_DRAW)
      && api->rce.multiDrawIndexedPrimsIndirect
      && api->rce.multiDrawIndexedPrimsIndirect(pass,
                                                argsBuffer,
                                                argsOffset,
                                                drawCount,
                                                strideBytes)) {
    frameStatsRecordDraws(pass->_stats, drawCount);
    return;
  }

  if (!api->rce.drawIndexedPrimsIndirect) {
    return;
  }

  for (uint32_t i = 0; i < drawCount; i++) {
    api->rce.drawIndexedPrimsIndirect(pass,
                                      argsBuffer,
                                      argsOffset + (uint64_t)i * strideBytes);
  }

  frameStatsRecordDraws(pass->_stats, drawCount);
}

GPU_EXPORT
void
GPUApplyDynamicState(GPURenderPassEncoder           *pass,
                     const GPUDynamicStateApplyInfo *info) {
  GPUApi             *api;
  GPUDynamicStateMask dirtyMask;

  if (!pass || pass->_ended || !info || info->chain.pNext) {
    return;
  }

  if (!tilePassRender(pass))
    return;

#if GPU_BUILD_WITH_VALIDATION
  if (!validDynamicStateApplyInfo(info))
    return;
#endif
  if (!(api = renderPassApi(pass)) || !api->rce.applyDynamicState) {
    if (info->mask & GPU_DYNAMIC_STATE_VIEWPORT_BIT)
      gpu_setViewport(pass, api, &info->viewport);

    if (info->mask & GPU_DYNAMIC_STATE_SCISSOR_BIT)
      setScissor(pass, api, &info->scissor);

    if (info->mask & GPU_DYNAMIC_STATE_BLEND_CONSTANT_BIT)
      setBlendConstant(pass, api, info->blendConstant);

    if (info->mask & GPU_DYNAMIC_STATE_STENCIL_REFERENCE_BIT)
      setStencilReference(pass, api, info->stencilReference);
    return;
  }

  dirtyMask = 0u;

  if ((info->mask & GPU_DYNAMIC_STATE_VIEWPORT_BIT) != 0u) {
    frameStatsRecordStateRequest(pass->_stats);
#if GPU_BUILD_WITH_VALIDATION
    if (!validViewport(&info->viewport)) {
      renderValidationError(pass,
                            "GPUSetViewport ignored invalid viewport");
    } else
#endif
    if ((pass->_dynamicStateMask & GPU_DYNAMIC_STATE_VIEWPORT_BIT) == 0u
        || memcmp(&pass->_viewport,
                  &info->viewport,
                  sizeof(info->viewport)) != 0) {
      dirtyMask |= GPU_DYNAMIC_STATE_VIEWPORT_BIT;
    }
  }

  if ((info->mask & GPU_DYNAMIC_STATE_SCISSOR_BIT) != 0u) {
    frameStatsRecordStateRequest(pass->_stats);

    if ((pass->_dynamicStateMask & GPU_DYNAMIC_STATE_SCISSOR_BIT) == 0u
        || memcmp(&pass->_scissor,
                  &info->scissor,
                  sizeof(info->scissor)) != 0) {
      dirtyMask |= GPU_DYNAMIC_STATE_SCISSOR_BIT;
    }
  }

  if ((info->mask & GPU_DYNAMIC_STATE_BLEND_CONSTANT_BIT) != 0u) {
    frameStatsRecordStateRequest(pass->_stats);

    if ((pass->_dynamicStateMask & GPU_DYNAMIC_STATE_BLEND_CONSTANT_BIT) == 0u
        || memcmp(pass->_blendConstant,
                  info->blendConstant,
                  sizeof(info->blendConstant)) != 0) {
      dirtyMask |= GPU_DYNAMIC_STATE_BLEND_CONSTANT_BIT;
    }
  }

  if ((info->mask & GPU_DYNAMIC_STATE_STENCIL_REFERENCE_BIT) != 0u) {
    frameStatsRecordStateRequest(pass->_stats);

    if ((pass->_dynamicStateMask & GPU_DYNAMIC_STATE_STENCIL_REFERENCE_BIT) == 0u
        || pass->_stencilReference != info->stencilReference) {
      dirtyMask |= GPU_DYNAMIC_STATE_STENCIL_REFERENCE_BIT;
    }
  }

  if (dirtyMask == 0u) {
    return;
  }

  api->rce.applyDynamicState(pass, dirtyMask, info);

  if ((dirtyMask & GPU_DYNAMIC_STATE_VIEWPORT_BIT) != 0u) {
    pass->_viewport = info->viewport;
    frameStatsRecordStateEmission(pass->_stats);
  }

  if ((dirtyMask & GPU_DYNAMIC_STATE_SCISSOR_BIT) != 0u) {
    pass->_scissor = info->scissor;
    frameStatsRecordStateEmission(pass->_stats);
  }

  if ((dirtyMask & GPU_DYNAMIC_STATE_BLEND_CONSTANT_BIT) != 0u) {
    memcpy(pass->_blendConstant,
           info->blendConstant,
           sizeof(pass->_blendConstant));
    frameStatsRecordStateEmission(pass->_stats);
  }

  if ((dirtyMask & GPU_DYNAMIC_STATE_STENCIL_REFERENCE_BIT) != 0u) {
    pass->_stencilReference = info->stencilReference;
    frameStatsRecordStateEmission(pass->_stats);
  }

  pass->_dynamicStateMask |= dirtyMask;
}
