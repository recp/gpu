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

#include "../common.h"
#include "../../../api/buffer_internal.h"
#include "../../../api/render/pipeline_internal.h"

#ifdef VK_KHR_fragment_shading_rate
static const VkExtent2D vk_shadingRates[] = {
  [GPU_SHADING_RATE_1X1_EXT] = {1u, 1u},
  [GPU_SHADING_RATE_1X2_EXT] = {1u, 2u},
  [GPU_SHADING_RATE_2X1_EXT] = {2u, 1u},
  [GPU_SHADING_RATE_2X2_EXT] = {2u, 2u},
  [GPU_SHADING_RATE_2X4_EXT] = {2u, 4u},
  [GPU_SHADING_RATE_4X2_EXT] = {4u, 2u},
  [GPU_SHADING_RATE_4X4_EXT] = {4u, 4u}
};

static const VkFragmentShadingRateCombinerOpKHR vk_shadingCombiners[] = {
  [GPU_SHADING_RATE_COMBINER_KEEP_EXT] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
  [GPU_SHADING_RATE_COMBINER_REPLACE_EXT] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR,
  [GPU_SHADING_RATE_COMBINER_MIN_EXT] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MIN_KHR,
  [GPU_SHADING_RATE_COMBINER_MAX_EXT] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MAX_KHR
};
#endif

static GPURenderEncoderVk*
vk__renderEncoder(GPURenderPassEncoder *encoder) {
  return encoder ? encoder->_priv : NULL;
}

static VkViewport
vk__viewport(float x,
             float y,
             float width,
             float height,
             float minDepth,
             float maxDepth) {
  VkViewport viewport;

  viewport.x        = x;
  viewport.y        = y + height;
  viewport.width    = width;
  viewport.height   = -height;
  viewport.minDepth = minDepth;
  viewport.maxDepth = maxDepth;

  return viewport;
}

static void
vk__scissorAxis(int32_t   origin,
                uint32_t  extent,
                uint32_t  limit,
                int32_t  *outOrigin,
                uint32_t *outExtent) {
  uint64_t clipped;
  uint64_t maxExtent;

  if (origin < 0) {
    clipped = (uint64_t)-(int64_t)origin;
    extent  = clipped >= extent ? 0u : extent - (uint32_t)clipped;
    origin  = 0;
  }

  if ((uint32_t)origin >= limit) {
    *outOrigin = (int32_t)limit;
    *outExtent = 0u;
    return;
  }

  maxExtent  = limit - (uint32_t)origin;
  *outOrigin = origin;
  *outExtent = extent > maxExtent ? (uint32_t)maxExtent : extent;
}

static bool
vk__bindIndexBuffer(GPURenderPassEncoder *encoder,
                    GPURenderEncoderVk   *native) {
  GPUBuffer   *buffer;
  GPUBufferVk *bufferVk;
  VkDeviceSize offset;
  uint64_t     indexSize;
  VkIndexType  indexType;

  buffer    = encoder ? encoder->_indexBuffer : NULL;
  bufferVk  = buffer ? buffer->_priv : NULL;
  offset    = encoder ? encoder->_indexBufferOffset : 0u;
  indexSize = encoder && encoder->_indexType == GPU_INDEX_TYPE_UINT32 ? 4u : 2u;
  indexType = indexSize == 4u ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;

  if (!native || !native->command || !buffer || !bufferVk
      || !bufferVk->buffer || offset >= buffer->sizeBytes
      || buffer->sizeBytes - offset < indexSize
      || (offset & (indexSize - 1u)) != 0u) {
    return false;
  }

  if (native->indexBound && native->indexBuffer == buffer
      && native->indexOffset == offset
      && native->indexType == encoder->_indexType) {
    return true;
  }

  vkCmdBindIndexBuffer(native->command, bufferVk->buffer, offset, indexType);
  native->indexBuffer = buffer;
  native->indexOffset = offset;
  native->indexType   = encoder->_indexType;
  native->indexBound  = true;

  return true;
}

static void
vk__beginRendering(GPURenderEncoderVk *native, GPURenderPassVk *renderPass) {
  VkRenderPassBeginInfo beginInfo = {0};

  if (renderPass->dynamic) {
    native->device->beginRendering(native->command,
                                   &renderPass->renderingInfo);
    return;
  }

  beginInfo.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  beginInfo.renderPass        = renderPass->renderPass;
  beginInfo.framebuffer       = renderPass->framebuffer;
  beginInfo.renderArea.extent = renderPass->extent;
  beginInfo.clearValueCount   = renderPass->clearValueCount;
  beginInfo.pClearValues      = renderPass->clearValues;
  vkCmdBeginRenderPass(native->command,
                       &beginInfo,
                       VK_SUBPASS_CONTENTS_INLINE);
}

GPU_HIDE
GPURenderPassEncoder*
vk_renderCommandEncoder(GPUCommandBuffer *cmdb, GPURenderPassDesc *pass) {
  VkViewport            viewport  = {0};
  VkRect2D              scissor   = {0};
  GPUCommandBufferVk   *command;
  GPURenderPassVk      *renderPass;
  GPURenderPassEncoder *encoder;
  GPURenderEncoderVk   *native;

  command    = cmdb ? cmdb->_priv : NULL;
  renderPass = pass ? pass->_priv : NULL;

  if (!command || !renderPass
      || (renderPass->dynamic
            ? (!renderPass->renderingInfo.pColorAttachments
            && !renderPass->renderingInfo.pDepthAttachment)
            : (!renderPass->renderPass || !renderPass->framebuffer))) {
    return NULL;
  }

  encoder = &command->renderEncoder;
  native  = &command->renderState;
  memset(encoder, 0, sizeof(*encoder));
  memset(native, 0, sizeof(*native));
  native->device     = cmdb && cmdb->_queue && cmdb->_queue->_device ? cmdb->_queue->_device->_priv : NULL;
  native->renderPass = renderPass;
  native->command    = command->command;
  native->extent     = renderPass->extent;

  if (renderPass->dynamic
      && (!native->device || !native->device->beginRendering)) {
    return NULL;
  }

  native->debugLabelActive = vk_beginDebugLabel(commandBufferDevice(cmdb),
                                                native->command,
                                                pass->label);

  vk__beginRendering(native, renderPass);
#ifdef VK_KHR_fragment_shading_rate
  if (native->device && native->device->vrsDrawRate
      && native->device->setFragmentShadingRate) {
    const VkExtent2D                   rate = {1u, 1u};
    VkFragmentShadingRateCombinerOpKHR combiners[2];

    combiners[0] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
    combiners[1] = renderPass->shadingRateView
                     ? VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR
                     : VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
    native->device->setFragmentShadingRate(native->command,
                                           &rate,
                                           combiners);
  }
#endif

  viewport = vk__viewport(0.0f,
                          0.0f,
                          (float)native->extent.width,
                          (float)native->extent.height,
                          0.0f,
                          1.0f);

  scissor.extent = native->extent;
  vkCmdSetViewport(native->command, 0u, 1u, &viewport);
  vkCmdSetScissor(native->command, 0u, 1u, &scissor);
  vkCmdSetStencilReference(native->command,
                           VK_STENCIL_FACE_FRONT_AND_BACK,
                           0u);

  encoder->_priv          = native;
  encoder->_primitiveType = GPUPrimitiveTypeTriangle;

  return encoder;
}

GPU_HIDE
void
vk_setRenderPipelineState(GPURenderPassEncoder   *encoder,
                          GPURenderPipelineState *pipelineState,
                          GPUCullMode             cullMode,
                          GPUFrontFace            frontFace) {
  GPURenderEncoderVk  *native;
  GPURenderPipelineVk *pipeline;

  GPU__UNUSED(cullMode);
  GPU__UNUSED(frontFace);
  native   = vk__renderEncoder(encoder);
  pipeline = pipelineState ? pipelineState->_priv : NULL;

  if (!native || !pipeline) {
    return;
  }

  vkCmdBindPipeline(native->command,
                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                    pipeline->pipeline);

  if (native->descriptors.pipelineLayout != pipeline->shaderLayout.baseLayout) {
    memset(native->descriptors.groups, 0, sizeof(native->descriptors.groups));
  }

  vk_bindShaderSamplers(native->command,
                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                        &pipeline->shaderLayout);
  native->pipelineLayout             = pipeline->shaderLayout.layout;
  native->pushStages                 = pipeline->shaderLayout.pushStages;
  native->descriptors.pipelineLayout = pipeline->shaderLayout.baseLayout;
}

GPU_HIDE
void
vk_viewport(GPURenderPassEncoder *encoder, const GPUViewport *value) {
  VkViewport          viewport;
  GPURenderEncoderVk *native;

  native = vk__renderEncoder(encoder);

  if (!native || !value) {
    return;
  }

  viewport = vk__viewport(value->x,
                          value->y,
                          value->width,
                          value->height,
                          value->minDepth,
                          value->maxDepth);
  vkCmdSetViewport(native->command, 0u, 1u, &viewport);
}

GPU_HIDE
void
vk_scissor(GPURenderPassEncoder *encoder, const GPUScissorRect *value) {
  VkRect2D            scissor;
  GPURenderEncoderVk *native;

  native = vk__renderEncoder(encoder);

  if (!native || !value) {
    return;
  }

  vk__scissorAxis(value->x,
                  value->width,
                  native->extent.width,
                  &scissor.offset.x,
                  &scissor.extent.width);
  vk__scissorAxis(value->y,
                  value->height,
                  native->extent.height,
                  &scissor.offset.y,
                  &scissor.extent.height);
  vkCmdSetScissor(native->command, 0u, 1u, &scissor);
}

GPU_HIDE
void
vk_blendConstant(GPURenderPassEncoder *encoder, const float rgba[4]) {
  GPURenderEncoderVk *native;

  native = vk__renderEncoder(encoder);

  if (!native || !rgba) {
    return;
  }

  vkCmdSetBlendConstants(native->command, rgba);
}

GPU_HIDE
void
vk_stencilReference(GPURenderPassEncoder *encoder, uint32_t reference) {
  GPURenderEncoderVk *native;

  native = vk__renderEncoder(encoder);

  if (!native) {
    return;
  }

  vkCmdSetStencilReference(native->command,
                           VK_STENCIL_FACE_FRONT_AND_BACK,
                           reference);
}

GPU_HIDE
void
vk_setFragmentShadingRate(GPURenderPassEncoder     *encoder,
                          GPUShadingRateEXT         rate,
                          GPUShadingRateCombinerEXT primitiveCombiner,
                          GPUShadingRateCombinerEXT attachmentCombiner) {
#ifdef VK_KHR_fragment_shading_rate
  VkFragmentShadingRateCombinerOpKHR nativeCombiners[2];
  GPURenderEncoderVk                *native;
  native = vk__renderEncoder(encoder);

  if (!native || !native->device || !native->device->vrsDrawRate
      || !native->device->setFragmentShadingRate) {
    return;
  }

  nativeCombiners[0] = vk_shadingCombiners[primitiveCombiner];
  nativeCombiners[1] = vk_shadingCombiners[attachmentCombiner];
  native->device->setFragmentShadingRate(native->command,
                                         &vk_shadingRates[rate],
                                         nativeCombiners);
#else
  GPU__UNUSED(encoder);
  GPU__UNUSED(rate);
  GPU__UNUSED(primitiveCombiner);
  GPU__UNUSED(attachmentCombiner);
#endif
}

GPU_HIDE
void
vk_renderPushConstants(GPURenderPassEncoder *encoder,
                       GPUShaderStageFlags   stages,
                       const void           *data,
                       uint32_t              sizeBytes) {
  GPURenderEncoderVk *native;
  VkShaderStageFlags  stageFlags;

  native = vk__renderEncoder(encoder);

  if (!native || !native->pipelineLayout || !data || sizeBytes == 0u) {
    return;
  }

  stageFlags = 0u;

  if ((stages & GPU_SHADER_STAGE_VERTEX_BIT) != 0u) {
    stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;
  }

  if ((stages & GPU_SHADER_STAGE_FRAGMENT_BIT) != 0u) {
    stageFlags |= VK_SHADER_STAGE_FRAGMENT_BIT;
  }
#ifdef VK_EXT_mesh_shader
  if ((stages & GPU_SHADER_STAGE_TASK_BIT) != 0u) {
    stageFlags |= VK_SHADER_STAGE_TASK_BIT_EXT;
  }

  if ((stages & GPU_SHADER_STAGE_MESH_BIT) != 0u) {
    stageFlags |= VK_SHADER_STAGE_MESH_BIT_EXT;
  }
#endif
  /* the layout's range: a layout shared with compute names its stage too */
  if (stageFlags != 0u) {
    vkCmdPushConstants(native->command,
                       native->pipelineLayout,
                       native->pushStages ? native->pushStages : stageFlags,
                       0u,
                       sizeBytes,
                       data);
  }
}

GPU_HIDE
void
vk_vertexBuffer(GPURenderPassEncoder *encoder,
                GPUBuffer            *buffer,
                uint64_t              offset,
                uint32_t              index) {
  GPURenderEncoderVk *native;
  GPUBufferVk        *bufferVk;
  VkDeviceSize        nativeOffset;

  native   = vk__renderEncoder(encoder);
  bufferVk = buffer ? buffer->_priv : NULL;

  if (!native || !bufferVk || !bufferVk->buffer) {
    return;
  }

  nativeOffset = offset;
  vkCmdBindVertexBuffers(native->command,
                         index,
                         1u,
                         &bufferVk->buffer,
                         &nativeOffset);
}

GPU_HIDE
void
vk_drawPrimitives(GPURenderPassEncoder *encoder,
                  GPUPrimitiveType      type,
                  size_t                start,
                  size_t                count,
                  uint32_t              instanceCount,
                  uint32_t              firstInstance) {
  GPURenderEncoderVk *native;

  GPU__UNUSED(type);

  native = vk__renderEncoder(encoder);

  if (!native || start > UINT32_MAX || count > UINT32_MAX) {
    return;
  }

  vkCmdDraw(native->command,
            (uint32_t)count,
            instanceCount,
            (uint32_t)start,
            firstInstance);
}

GPU_HIDE
void
vk_drawIndexedPrims(GPURenderPassEncoder *encoder,
                    uint32_t              indexCount,
                    uint32_t              instanceCount,
                    uint32_t              firstIndex,
                    int32_t               vertexOffset,
                    uint32_t              firstInstance) {
  GPURenderEncoderVk *native;

  native = vk__renderEncoder(encoder);

  if (!vk__bindIndexBuffer(encoder, native)) {
    return;
  }

  vkCmdDrawIndexed(native->command,
                   indexCount,
                   instanceCount,
                   firstIndex,
                   vertexOffset,
                   firstInstance);
}

GPU_HIDE
void
vk_drawPrimitivesIndirect(GPURenderPassEncoder *encoder,
                          GPUPrimitiveType      type,
                          GPUBuffer            *argsBuffer,
                          uint64_t              argsOffset) {
  GPURenderEncoderVk *native;
  GPUBufferVk        *buffer;

  GPU__UNUSED(type);

  native = vk__renderEncoder(encoder);
  buffer = argsBuffer ? argsBuffer->_priv : NULL;

  if (!native || !native->command || !buffer || !buffer->buffer) {
    return;
  }

  vkCmdDrawIndirect(native->command,
                    buffer->buffer,
                    argsOffset,
                    1u,
                    sizeof(VkDrawIndirectCommand));
}

GPU_HIDE
void
vk_drawIndexedPrimsIndirect(GPURenderPassEncoder *encoder,
                            GPUBuffer            *argsBuffer,
                            uint64_t              argsOffset) {
  GPURenderEncoderVk *native;
  GPUBufferVk        *buffer;

  native = vk__renderEncoder(encoder);
  buffer = argsBuffer ? argsBuffer->_priv : NULL;

  if (!vk__bindIndexBuffer(encoder, native) || !buffer || !buffer->buffer) {
    return;
  }

  vkCmdDrawIndexedIndirect(native->command,
                           buffer->buffer,
                           argsOffset,
                           1u,
                           sizeof(VkDrawIndexedIndirectCommand));
}

GPU_HIDE
bool
vk_multiDrawPrimitivesIndirect(GPURenderPassEncoder *encoder,
                               GPUPrimitiveType      type,
                               GPUBuffer            *argsBuffer,
                               uint64_t              argsOffset,
                               uint32_t              drawCount,
                               uint32_t              strideBytes) {
  GPURenderEncoderVk *native;
  GPUBufferVk        *buffer;

  GPU__UNUSED(type);

  native = vk__renderEncoder(encoder);
  buffer = argsBuffer ? argsBuffer->_priv : NULL;

  if (!native || !native->device || !native->command
      || !buffer || !buffer->buffer
      || drawCount > native->device->maxDrawIndirectCount
      || (drawCount > 1u && !native->device->multiDrawIndirect)) {
    return false;
  }

  vkCmdDrawIndirect(native->command,
                    buffer->buffer,
                    argsOffset,
                    drawCount,
                    strideBytes);

  return true;
}

GPU_HIDE
bool
vk_multiDrawIndexedPrimsIndirect(GPURenderPassEncoder *encoder,
                                 GPUBuffer            *argsBuffer,
                                 uint64_t              argsOffset,
                                 uint32_t              drawCount,
                                 uint32_t              strideBytes) {
  GPURenderEncoderVk *native;
  GPUBufferVk        *buffer;

  native = vk__renderEncoder(encoder);
  buffer = argsBuffer ? argsBuffer->_priv : NULL;

  if (!native || !native->device || !native->command
      || !buffer || !buffer->buffer
      || drawCount > native->device->maxDrawIndirectCount
      || (drawCount > 1u && !native->device->multiDrawIndirect)
      || !vk__bindIndexBuffer(encoder, native)) {
    return false;
  }

  vkCmdDrawIndexedIndirect(native->command,
                           buffer->buffer,
                           argsOffset,
                           drawCount,
                           strideBytes);

  return true;
}

GPU_HIDE
void
vk_drawMesh(GPURenderPassEncoder *encoder,
            uint32_t              groupCountX,
            uint32_t              groupCountY,
            uint32_t              groupCountZ,
            const uint32_t        taskWorkgroupSize[3],
            const uint32_t        meshWorkgroupSize[3]) {
#ifdef VK_EXT_mesh_shader
  GPURenderEncoderVk *native;
#endif

#ifdef VK_EXT_mesh_shader
  GPU__UNUSED(taskWorkgroupSize);
  GPU__UNUSED(meshWorkgroupSize);

  native = vk__renderEncoder(encoder);

  if (!native || !native->device || !native->device->drawMeshTasks) {
    return;
  }

  native->device->drawMeshTasks(native->command,
                                groupCountX,
                                groupCountY,
                                groupCountZ);
#else
  GPU__UNUSED(encoder);
  GPU__UNUSED(groupCountX);
  GPU__UNUSED(groupCountY);
  GPU__UNUSED(groupCountZ);
  GPU__UNUSED(taskWorkgroupSize);
  GPU__UNUSED(meshWorkgroupSize);
#endif
}

/* the pass's end after its rendering ended: swapchain images to present */
static void
vk__finishRendering(GPURenderPassEncoder *encoder, GPURenderEncoderVk *native) {
  GPUTextureViewVk *view;
  uint32_t          i;

  if (native->renderPass && native->renderPass->dynamic) {
    for (i = 0u; i < native->renderPass->colorCount; i++) {
      view = native->renderPass->colorViews[i];

      if (view && view->swapchain) {
        vk_transitionView(native->command,
                          view,
                          VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
      }

      view = native->renderPass->resolveViews[i];

      if (view && view->swapchain) {
        vk_transitionView(native->command,
                          view,
                          VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
      }
    }
  }

  if (native->debugLabelActive) {
    vk_endDebugLabel(commandBufferDevice(encoder->_cmdb), native->command);
    native->debugLabelActive = false;
  }
}

/* emulated tile shading (api/tile.c): rendering ends for tile work, the
 * encoder's state kept for the next segment; dynamic state, pipelines and
 * descriptor sets are the command buffer's and outlive the render pass */
static void
vk_tileSuspendRender(GPURenderPassEncoder *encoder) {
  GPURenderEncoderVk *native;

  if (!(native = vk__renderEncoder(encoder)) || !native->renderPass)
    return;

  if (native->renderPass->dynamic)
    native->device->endRendering(native->command);
  else
    vkCmdEndRenderPass(native->command);
}

static GPUResult
vk_tileResumeRender(GPURenderPassEncoder *encoder, const GPURenderPassCreateInfo *info) {
  GPURenderPassCreateInfo resume;
  GPURenderEncoderVk     *native;
  GPURenderPassDesc      *desc;

  if (!(native = vk__renderEncoder(encoder)))
    return GPU_ERROR_BACKEND_FAILURE;

  /* queries reset at the pass's begin; timestamps are the command buffer's */
  resume                   = *info;
  resume.occlusionQuerySet = NULL;
  resume.timestampWrites   = NULL;

  if (!(desc = encoder->_api->renderPass.beginRenderPass(encoder->_cmdb, &resume)) || !desc->_priv)
    return GPU_ERROR_BACKEND_FAILURE;

  native->renderPass = desc->_priv;
  native->extent     = native->renderPass->extent;
  vk__beginRendering(native, native->renderPass);
  encoder->_api->renderPass.destroyRenderPass(desc);
  return GPU_OK;
}

static void
vk_tileEndSuspended(GPURenderPassEncoder *encoder) {
  GPURenderEncoderVk *native;

  if ((native = vk__renderEncoder(encoder)))
    vk__finishRendering(encoder, native);
}

/* storage written before, read and written after; the attachments a
 * segment stored, loaded by the next */
static void
vk_tileBarrier(GPUCommandBuffer *cmdb, GPUTileBarrier kind) {
  GPUCommandBufferVk  *command;
  GPUDeviceVk         *device;
  VkPipelineStageFlags graphics, attachments;
  VkAccessFlags        attachmentWrites;

  command = cmdb ? cmdb->_priv : NULL;
  device  = cmdb && cmdb->_queue && cmdb->_queue->_device ? cmdb->_queue->_device->_priv : NULL;

  if (!command || !command->command || !device)
    return;

  graphics         = vk_barrierStages(device, GPU_STAGE_VERTEX | GPU_STAGE_FRAGMENT);
  attachments      = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
                     | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                     | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  attachmentWrites = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

  switch (kind) {
    case GPU_TILE_BARRIER_RENDER_TO_COMPUTE:
      vk_memoryBarrier(device, command->command,
                       graphics | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | attachmentWrites,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      break;
    case GPU_TILE_BARRIER_COMPUTE_TO_COMPUTE:
      vk_memoryBarrier(device, command->command,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      break;
    case GPU_TILE_BARRIER_PASS_TO_PASS:
      vk_memoryBarrier(device, command->command,
                       graphics | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       graphics | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      break;
    case GPU_TILE_BARRIER_COMPUTE_TO_RENDER:
      vk_memoryBarrier(device, command->command,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | attachments,
                       VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | graphics,
                       VK_ACCESS_SHADER_WRITE_BIT | attachmentWrites,
                       VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT
                       | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT
                       | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                       | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                       | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | attachmentWrites);
      break;
  }
}

static uint32_t
vk_tileMaxThreads(GPUDevice *device) {
  const GPUAdapterVk *adapter;

  adapter = device && device->adapter ? device->adapter->_priv : NULL;
  return adapter ? adapter->props.limits.maxComputeWorkGroupInvocations : 128u;
}

GPU_HIDE
void
vk_initTile(GPUTileApi *api) {
  api->emulated          = true;
  api->pushConstantGroup = UINT32_MAX;
  api->maxThreads        = vk_tileMaxThreads;
  api->suspendRender     = vk_tileSuspendRender;
  api->resumeRender      = vk_tileResumeRender;
  api->endSuspended      = vk_tileEndSuspended;
  api->barrier           = vk_tileBarrier;
}

GPU_HIDE
void
vk_endRenderEncoding(GPURenderPassEncoder *encoder) {
  GPURenderEncoderVk *native;

  native = vk__renderEncoder(encoder);

  if (native) {
    if (native->renderPass && native->renderPass->dynamic) {
      native->device->endRendering(native->command);
    } else {
      vkCmdEndRenderPass(native->command);
    }

    vk__finishRendering(encoder, native);
  }
}

GPU_HIDE
void
vk_initRCE(GPURCEApi *api) {
  api->renderCommandEncoder     = vk_renderCommandEncoder;
  api->setRenderPipelineState   = vk_setRenderPipelineState;
  api->viewport                 = vk_viewport;
  api->scissor                  = vk_scissor;
  api->blendConstant            = vk_blendConstant;
  api->stencilReference         = vk_stencilReference;
  api->setFragmentShadingRate   = vk_setFragmentShadingRate;
  api->pushConstants            = vk_renderPushConstants;
  api->vertexBuffer             = vk_vertexBuffer;
  api->vertexInputBuffer        = vk_vertexBuffer;
  api->drawPrimitives           = vk_drawPrimitives;
  api->drawIndexedPrims         = vk_drawIndexedPrims;
  api->drawMesh                 = vk_drawMesh;
  api->drawPrimitivesIndirect   = vk_drawPrimitivesIndirect;
  api->drawIndexedPrimsIndirect = vk_drawIndexedPrimsIndirect;

  api->multiDrawPrimitivesIndirect   = vk_multiDrawPrimitivesIndirect;
  api->multiDrawIndexedPrimsIndirect = vk_multiDrawIndexedPrimsIndirect;

  api->endEncoding = vk_endRenderEncoding;
}
