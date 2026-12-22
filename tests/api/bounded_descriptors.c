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

/* descriptor arrays indexed per invocation, by the device or, where it
 * can't (GPU_DESCRIPTOR_INDEXING=bounded runs it so), by branches over the
 * elements: every element's texture, sampler and buffer read back, and the
 * mip a fragment's derivatives pick with its texture, cube, array of layers,
 * depth compare or offset sample changing inside a quad */

#include "test.h"

enum {
  BD_TEXTURES   = 3,
  BD_SAMPLERS   = 2,
  BD_CUBES      = 2,
  BD_MIPS       = 4,
  BD_SIZE       = 8,
  BD_CUBE_MIPS  = 6,
  BD_CUBE_SIZE  = 32,
  BD_ARRAYS     = 2, /* of BD_LAYERS layers, BD_SIZE a side */
  BD_LAYERS     = 2,
  BD_DEPTHS     = 2, /* BD_MIPS levels, BD_SIZE a side */
  BD_GRIDS      = 2,
  BD_GRID_MIPS  = 4,
  BD_GRID_SIZE  = 32,
  BD_THREADS    = 64,
  BD_SLOTS      = 32,
  BD_ROW_BYTES  = 256,
  BD_TARGET     = 8,
  BD_ENTRIES    = BD_TEXTURES + BD_SAMPLERS + BD_TEXTURES + 1 + BD_CUBES + BD_ARRAYS + 1 + BD_DEPTHS + BD_GRIDS
};

typedef struct BDTest {
  const char       *backend;
  GPUDevice        *device;
  GPUQueue         *queue;
  GPUShaderLibrary *library;
  GPUShaderLayout  *layout;
  GPUTexture       *textures[BD_TEXTURES];
  GPUTextureView   *views[BD_TEXTURES];
  GPUTexture       *cubes[BD_CUBES];
  GPUTextureView   *cubeViews[BD_CUBES];
  GPUTexture       *arrays[BD_ARRAYS];
  GPUTextureView   *arrayViews[BD_ARRAYS];
  GPUTexture       *depths[BD_DEPTHS];
  GPUTextureView   *depthViews[BD_DEPTHS];
  GPUTexture       *grids[BD_GRIDS];
  GPUTextureView   *gridViews[BD_GRIDS];
  GPUSampler       *samplers[BD_SAMPLERS];
  GPUSampler       *shadow;
  GPUBuffer        *counters[BD_TEXTURES];
  GPUBuffer        *out;
  GPUBindGroup     *group;
  uint32_t          failures;
} BDTest;

static void
bd_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  BDTest *t = userData;

  (void)device;
  t->failures++;
  fprintf(stderr, "bounded descriptors on %s: device error: %s\n", t->backend,
          error && error->message ? error->message : "?");
}

static void
bd_fail(BDTest *t, const char *what, uint32_t at, uint32_t got, uint32_t want) {
  if (t->failures++ < 8u)
    fprintf(stderr, "bounded descriptors on %s: %s at %u gave 0x%x, not 0x%x\n", t->backend, what, at, got, want);
}

/* texture i's mip m, one colour over it */
static uint32_t
bd_color(uint32_t texture, uint32_t mip) {
  return (40u * (texture + 1u)) | (10u + 60u * mip) << 8u | 200u << 16u | 255u << 24u;
}

/* grid i's texel (x, y) at mip m: its level's colour, its place in blue */
static uint32_t
bd_grid(uint32_t grid, uint32_t mip, uint32_t x, uint32_t y) {
  return (bd_color(grid, mip) & ~0xff0000u) | ((x & 15u) | (y & 15u) << 4u) << 16u;
}

/* depths i's level m */
static float
bd_depth(uint32_t depths, uint32_t mip) {
  return ((float)(depths * BD_MIPS + mip) + 0.5f) / 8.0f;
}

/* what pixel (x, y) of an entry gives */
typedef uint32_t (*BDWant)(uint32_t x, uint32_t y, uint32_t elements);

static uint32_t
bd_want_color(uint32_t x, uint32_t y, uint32_t elements) {
  (void)y;
  return bd_color(x % elements, 2u);
}

/* the references passing, and the depth itself: the depth's 4 * element + level, as 32 a step */
static uint32_t
bd_want_compare(uint32_t x, uint32_t y, uint32_t elements) {
  uint32_t step = ((x % elements) * BD_MIPS + 2u) * 32u;

  (void)y;
  return step | step << 8u | 255u << 24u;
}

/* mip 2 of the grid is eight texels a side, one a pixel: the texel right of and above the pixel's */
static uint32_t
bd_want_offset(uint32_t x, uint32_t y, uint32_t elements) {
  return bd_grid(x % elements, 2u, (x + 1u) & 7u, (y - 1u) & 7u);
}

static GPUResult
bd_submit(BDTest *t, GPUCommandBuffer *command);

static GPUResult
bd_buffer(BDTest *t, uint64_t size, const void *data, GPUBuffer **out) {
  GPUBufferCreateInfo info = {0};
  GPUResult           result;

  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.sizeBytes        = size;
  info.usage            = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;

  if ((result = GPUCreateBuffer(t->device, &info, out)) != GPU_OK || !*out)
    return result != GPU_OK ? result : GPU_ERROR_BACKEND_FAILURE;

  return data ? GPUQueueWriteBuffer(t->queue, *out, 0u, data, size) : GPU_OK;
}

/* each level of a depth texture cleared to its depth, then read by shaders */
static GPUResult
bd_clear_depths(BDTest *t, GPUTexture *texture, uint32_t depths) {
  GPUTextureViewCreateInfo            viewInfo = {0};
  GPURenderPassDepthStencilAttachment depth    = {0};
  GPURenderPassCreateInfo             passInfo = {0};
  GPUTextureView                     *views[BD_MIPS] = {0};
  GPUCommandBuffer                   *command  = NULL;
  GPURenderPassEncoder               *pass;
  uint32_t                            m;
  GPUResult                           result;

  viewInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize = sizeof(viewInfo);
  viewInfo.viewType         = GPU_TEXTURE_VIEW_2D;
  viewInfo.format           = GPU_FORMAT_DEPTH32_FLOAT;
  viewInfo.mipLevelCount    = 1u;
  viewInfo.arrayLayerCount  = 1u;
  depth.depthLoadOp         = GPU_LOAD_OP_CLEAR;
  depth.depthStoreOp        = GPU_STORE_OP_STORE;
  depth.stencilLoadOp       = GPU_LOAD_OP_DONT_CARE;
  depth.stencilStoreOp      = GPU_STORE_OP_DONT_CARE;
  passInfo.chain.sType      = GPU_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  passInfo.chain.structSize = sizeof(passInfo);
  passInfo.label            = "bounded depths";
  passInfo.pDepthStencilAttachment = &depth;

  if ((result = GPUAcquireCommandBuffer(t->queue, passInfo.label, &command)) != GPU_OK)
    return result;

  for (m = 0u; m < BD_MIPS; m++) {
    viewInfo.baseMipLevel = m;

    if ((result = GPUCreateTextureView(texture, &viewInfo, &views[m])) != GPU_OK) {
      GPUDiscardCommandBuffer(command);
      goto cleanup;
    }

    depth.view       = views[m];
    depth.clearDepth = bd_depth(depths, m);

    if (!(pass = GPUBeginRenderPass(command, &passInfo))) {
      GPUDiscardCommandBuffer(command);
      result = GPU_ERROR_BACKEND_FAILURE;
      goto cleanup;
    }

    GPUEndRenderPass(pass);
  }

  GPUTransitionTexture(command, texture, GPU_ACCESS_DEPTH_WRITE, GPU_ACCESS_SHADER_READ);
  result = bd_submit(t, command);

cleanup:
  for (m = 0u; m < BD_MIPS; m++)
    GPUDestroyTextureView(views[m]);

  return result;
}

static GPUResult
bd_resources(BDTest *t) {
  GPUTextureCreateInfo     textureInfo = {0};
  GPUTextureViewCreateInfo viewInfo    = {0};
  GPUTextureWriteRegion    region      = {0};
  GPUSamplerCreateInfo     samplerInfo = {0};
  GPUBindGroupCreateInfo   groupInfo   = {0};
  GPUBindGroupEntry        entries[BD_ENTRIES];
  uint32_t                 texels[6u * BD_CUBE_SIZE * BD_CUBE_SIZE];
  uint32_t                 zeros[BD_SLOTS > BD_THREADS ? BD_SLOTS : BD_THREADS] = {0};
  uint32_t                 i, m, k, n;
  GPUResult                result;

  textureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize = sizeof(textureInfo);
  textureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format           = GPU_FORMAT_RGBA8_UNORM;
  textureInfo.width            = BD_SIZE;
  textureInfo.height           = BD_SIZE;
  textureInfo.depthOrLayers    = 1u;
  textureInfo.mipLevelCount    = BD_MIPS;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_COPY_DST;
  viewInfo.chain.sType         = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize    = sizeof(viewInfo);
  viewInfo.viewType            = GPU_TEXTURE_VIEW_2D;
  viewInfo.format              = GPU_FORMAT_RGBA8_UNORM;
  viewInfo.mipLevelCount       = BD_MIPS;
  viewInfo.arrayLayerCount     = 1u;
  region.depth                 = 1u;
  region.layerCount            = 1u;

  for (i = 0u; i < BD_TEXTURES; i++) {
    if ((result = GPUCreateTexture(t->device, &textureInfo, &t->textures[i])) != GPU_OK)
      return result;

    for (m = 0u; m < BD_MIPS; m++) {
      n = BD_SIZE >> m;

      for (k = 0u; k < n * n; k++)
        texels[k] = bd_color(i, m);

      region.width        = n;
      region.height       = n;
      region.mipLevel     = m;
      region.bytesPerRow  = n * 4u;
      region.rowsPerImage = n;

      if ((result = GPUQueueWriteTexture(t->queue, t->textures[i], &region, texels, n * n * 4u)) != GPU_OK)
        return result;
    }

    if ((result = GPUCreateTextureView(t->textures[i], &viewInfo, &t->views[i])) != GPU_OK)
      return result;
  }

  /* cube i's level m: bd_color(i, m) on every face */
  textureInfo.width         = BD_CUBE_SIZE;
  textureInfo.height        = BD_CUBE_SIZE;
  textureInfo.depthOrLayers = 6u;
  textureInfo.mipLevelCount = BD_CUBE_MIPS;
  viewInfo.viewType         = GPU_TEXTURE_VIEW_CUBE;
  viewInfo.mipLevelCount    = BD_CUBE_MIPS;
  viewInfo.arrayLayerCount  = 6u;
  region.layerCount         = 6u;

  for (i = 0u; i < BD_CUBES; i++) {
    if ((result = GPUCreateTexture(t->device, &textureInfo, &t->cubes[i])) != GPU_OK)
      return result;

    for (m = 0u; m < BD_CUBE_MIPS; m++) {
      n = BD_CUBE_SIZE >> m;

      for (k = 0u; k < 6u * n * n; k++)
        texels[k] = bd_color(i, m);

      region.width        = n;
      region.height       = n;
      region.mipLevel     = m;
      region.bytesPerRow  = n * 4u;
      region.rowsPerImage = n;

      if ((result = GPUQueueWriteTexture(t->queue, t->cubes[i], &region, texels, 6u * n * n * 4u)) != GPU_OK)
        return result;
    }

    if ((result = GPUCreateTextureView(t->cubes[i], &viewInfo, &t->cubeViews[i])) != GPU_OK)
      return result;
  }

  /* array i's layer l at level m: bd_color(i + BD_ARRAYS * l, m) */
  textureInfo.width         = BD_SIZE;
  textureInfo.height        = BD_SIZE;
  textureInfo.depthOrLayers = BD_LAYERS;
  textureInfo.mipLevelCount = BD_MIPS;
  viewInfo.viewType         = GPU_TEXTURE_VIEW_2D_ARRAY;
  viewInfo.mipLevelCount    = BD_MIPS;
  viewInfo.arrayLayerCount  = BD_LAYERS;
  region.layerCount         = BD_LAYERS;

  for (i = 0u; i < BD_ARRAYS; i++) {
    if ((result = GPUCreateTexture(t->device, &textureInfo, &t->arrays[i])) != GPU_OK)
      return result;

    for (m = 0u; m < BD_MIPS; m++) {
      n = BD_SIZE >> m;

      for (k = 0u; k < BD_LAYERS * n * n; k++)
        texels[k] = bd_color(i + BD_ARRAYS * (k / (n * n)), m);

      region.width        = n;
      region.height       = n;
      region.mipLevel     = m;
      region.bytesPerRow  = n * 4u;
      region.rowsPerImage = n;

      if ((result = GPUQueueWriteTexture(t->queue, t->arrays[i], &region, texels, BD_LAYERS * n * n * 4u)) != GPU_OK)
        return result;
    }

    if ((result = GPUCreateTextureView(t->arrays[i], &viewInfo, &t->arrayViews[i])) != GPU_OK)
      return result;
  }

  /* grid i's level m: bd_grid(i, m, x, y) at each texel */
  textureInfo.width         = BD_GRID_SIZE;
  textureInfo.height        = BD_GRID_SIZE;
  textureInfo.depthOrLayers = 1u;
  textureInfo.mipLevelCount = BD_GRID_MIPS;
  viewInfo.viewType         = GPU_TEXTURE_VIEW_2D;
  viewInfo.mipLevelCount    = BD_GRID_MIPS;
  viewInfo.arrayLayerCount  = 1u;
  region.layerCount         = 1u;

  for (i = 0u; i < BD_GRIDS; i++) {
    if ((result = GPUCreateTexture(t->device, &textureInfo, &t->grids[i])) != GPU_OK)
      return result;

    for (m = 0u; m < BD_GRID_MIPS; m++) {
      n = BD_GRID_SIZE >> m;

      for (k = 0u; k < n * n; k++)
        texels[k] = bd_grid(i, m, k % n, k / n);

      region.width        = n;
      region.height       = n;
      region.mipLevel     = m;
      region.bytesPerRow  = n * 4u;
      region.rowsPerImage = n;

      if ((result = GPUQueueWriteTexture(t->queue, t->grids[i], &region, texels, n * n * 4u)) != GPU_OK)
        return result;
    }

    if ((result = GPUCreateTextureView(t->grids[i], &viewInfo, &t->gridViews[i])) != GPU_OK)
      return result;
  }

  /* depths i's level m: bd_depth(i, m), each level cleared to it */
  textureInfo.width         = BD_SIZE;
  textureInfo.height        = BD_SIZE;
  textureInfo.mipLevelCount = BD_MIPS;
  textureInfo.format        = GPU_FORMAT_DEPTH32_FLOAT;
  textureInfo.usage         = GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_DEPTH_STENCIL;
  viewInfo.format           = GPU_FORMAT_DEPTH32_FLOAT;
  viewInfo.mipLevelCount    = BD_MIPS;

  for (i = 0u; i < BD_DEPTHS; i++) {
    if ((result = GPUCreateTexture(t->device, &textureInfo, &t->depths[i])) != GPU_OK
        || (result = GPUCreateTextureView(t->depths[i], &viewInfo, &t->depthViews[i])) != GPU_OK
        || (result = bd_clear_depths(t, t->depths[i], i)) != GPU_OK)
      return result;
  }

  samplerInfo.chain.sType      = GPU_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  samplerInfo.chain.structSize = sizeof(samplerInfo);
  samplerInfo.desc.minFilter   = GPU_FILTER_NEAREST;
  samplerInfo.desc.magFilter   = GPU_FILTER_NEAREST;
  samplerInfo.desc.mipFilter   = GPU_MIP_FILTER_NEAREST;

  for (i = 0u; i < BD_SAMPLERS; i++) {
    /* the two differ in their edges alone, which nothing here reaches */
    samplerInfo.desc.addressU = samplerInfo.desc.addressV = samplerInfo.desc.addressW
      = i ? GPU_ADDRESS_MODE_REPEAT : GPU_ADDRESS_MODE_CLAMP_TO_EDGE;

    if ((result = GPUCreateSampler(t->device, &samplerInfo, false, &t->samplers[i])) != GPU_OK)
      return result;
  }

  /* a compare filtering its four texels, the level nearest: one depth over a level passes or fails whole */
  samplerInfo.desc.minFilter     = GPU_FILTER_LINEAR;
  samplerInfo.desc.magFilter     = GPU_FILTER_LINEAR;
  samplerInfo.desc.addressU      = samplerInfo.desc.addressV = samplerInfo.desc.addressW = GPU_ADDRESS_MODE_CLAMP_TO_EDGE;
  samplerInfo.desc.compare       = GPU_COMPARE_LESS;
  samplerInfo.desc.compareEnable = true;

  if ((result = GPUCreateSampler(t->device, &samplerInfo, false, &t->shadow)) != GPU_OK)
    return result;

  for (i = 0u; i < BD_TEXTURES; i++) {
    if ((result = bd_buffer(t, BD_SLOTS * sizeof(uint32_t), zeros, &t->counters[i])) != GPU_OK)
      return result;
  }

  if ((result = bd_buffer(t, BD_THREADS * sizeof(uint32_t), zeros, &t->out)) != GPU_OK)
    return result;

  memset(entries, 0, sizeof(entries));
  n = 0u;

  for (i = 0u; i < BD_TEXTURES; i++, n++) {
    entries[n].binding     = 0u;
    entries[n].arrayIndex  = i;
    entries[n].bindingType = GPU_BINDING_SAMPLED_TEXTURE;
    entries[n].textureView = t->views[i];
  }

  for (i = 0u; i < BD_SAMPLERS; i++, n++) {
    entries[n].binding     = 3u;
    entries[n].arrayIndex  = i;
    entries[n].bindingType = GPU_BINDING_SAMPLER;
    entries[n].sampler     = t->samplers[i];
  }

  for (i = 0u; i < BD_TEXTURES; i++, n++) {
    entries[n].binding       = 5u;
    entries[n].arrayIndex    = i;
    entries[n].bindingType   = GPU_BINDING_STORAGE_BUFFER;
    entries[n].buffer.buffer = t->counters[i];
    entries[n].buffer.size   = BD_SLOTS * sizeof(uint32_t);
  }

  entries[n].binding       = 8u;
  entries[n].bindingType   = GPU_BINDING_STORAGE_BUFFER;
  entries[n].buffer.buffer = t->out;
  entries[n].buffer.size   = BD_THREADS * sizeof(uint32_t);
  n++;

  for (i = 0u; i < BD_CUBES; i++, n++) {
    entries[n].binding     = 9u;
    entries[n].arrayIndex  = i;
    entries[n].bindingType = GPU_BINDING_SAMPLED_TEXTURE;
    entries[n].textureView = t->cubeViews[i];
  }

  for (i = 0u; i < BD_ARRAYS; i++, n++) {
    entries[n].binding     = 11u;
    entries[n].arrayIndex  = i;
    entries[n].bindingType = GPU_BINDING_SAMPLED_TEXTURE;
    entries[n].textureView = t->arrayViews[i];
  }

  entries[n].binding     = 13u;
  entries[n].bindingType = GPU_BINDING_SAMPLER;
  entries[n].sampler     = t->shadow;
  n++;

  for (i = 0u; i < BD_DEPTHS; i++, n++) {
    entries[n].binding     = 14u;
    entries[n].arrayIndex  = i;
    entries[n].bindingType = GPU_BINDING_SAMPLED_TEXTURE;
    entries[n].textureView = t->depthViews[i];
  }

  for (i = 0u; i < BD_GRIDS; i++, n++) {
    entries[n].binding     = 16u;
    entries[n].arrayIndex  = i;
    entries[n].bindingType = GPU_BINDING_SAMPLED_TEXTURE;
    entries[n].textureView = t->gridViews[i];
  }

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = t->layout->bindGroupLayouts[0];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = n;

  return GPUCreateBindGroup(t->device, &groupInfo, &t->group);
}

static GPUResult
bd_submit(BDTest *t, GPUCommandBuffer *command) {
  GPUQueueSubmitInfo submit = {0};
  GPUFence          *fence  = NULL;
  GPUResult          result;

  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;

  if ((result = GPUCreateFence(t->device, NULL, &fence)) != GPU_OK) {
    GPUDiscardCommandBuffer(command);
    return result;
  }

  submit.fence = fence;

  if ((result = GPUQueueSubmit(t->queue, &submit)) == GPU_OK)
    result = GPUWaitFence(fence, UINT64_C(5000000000));
  else
    GPUDiscardCommandBuffer(command);

  GPUDestroyFence(fence);
  return result;
}

/* the kernel: every invocation's colour (mip 2 of its texture), each buffer's
 * count and the invocations that wrote it */
static void
bd_compute(BDTest *t) {
  GPUComputePipelineCreateInfo info    = {0};
  GPUComputePipeline          *pipeline = NULL;
  GPUCommandBuffer            *command  = NULL;
  GPUComputePassEncoder       *pass;
  uint32_t                     words[BD_THREADS];
  uint32_t                     slots[BD_SLOTS];
  uint32_t                     i, g, want;
  GPUResult                    result;

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = t->layout->pipelineLayout;
  info.library          = t->library;
  info.entryPoint       = "bounded_arrays_cs";
  info.label            = info.entryPoint;

  if ((result = GPUCreateComputePipeline(t->device, &info, &pipeline)) != GPU_OK
      || (result = GPUAcquireCommandBuffer(t->queue, info.label, &command)) != GPU_OK
      || !(pass = GPUBeginComputePass(command, info.label))) {
    fprintf(stderr, "bounded descriptors on %s: kernel setup gave %d\n", t->backend, (int)result);
    if (command)
      GPUDiscardCommandBuffer(command);
    t->failures++;
    goto cleanup;
  }

  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 0u, t->group, 0u, NULL);
  GPUDispatch(pass, 1u, 1u, 1u);
  GPUEndComputePass(pass);

  if ((result = bd_submit(t, command)) != GPU_OK
      || (result = GPUQueueReadBuffer(t->queue, t->out, 0u, words, sizeof(words))) != GPU_OK) {
    fprintf(stderr, "bounded descriptors on %s: kernel run gave %d\n", t->backend, (int)result);
    t->failures++;
    goto cleanup;
  }

  for (g = 0u; g < BD_THREADS; g++) {
    if (words[g] != bd_color(g % 3u, 2u))
      bd_fail(t, "kernel colour", g, words[g], bd_color(g % 3u, 2u));
  }

  for (i = 0u; i < BD_TEXTURES; i++) {
    if (GPUQueueReadBuffer(t->queue, t->counters[i], 0u, slots, sizeof(slots)) != GPU_OK) {
      t->failures++;
      break;
    }

    want = (BD_THREADS - i + 2u) / 3u;
    if (slots[0] != want)
      bd_fail(t, "buffer count", i, slots[0], want);

    for (g = i; g < BD_THREADS; g += 3u) {
      if (slots[1u + g / 3u] != g)
        bd_fail(t, "buffer slot", g, slots[1u + g / 3u], g);
    }
  }

cleanup:
  GPUDestroyComputePipeline(pipeline);
}

/* a fragment entry: column x samples element x % elements at the mip its
 * derivatives pick, 2 in every pixel, the colour want gives */
static void
bd_render(BDTest *t, const char *entry, uint32_t elements, BDWant want) {
  GPURenderPipelineCreateInfo  info        = {0};
  GPUColorTargetState          target      = {0};
  GPUTextureCreateInfo         textureInfo = {0};
  GPUTextureViewCreateInfo     viewInfo    = {0};
  GPUBufferCreateInfo          bufferInfo  = {0};
  GPURenderPassColorAttachment color       = {0};
  GPURenderPassCreateInfo      passInfo    = {0};
  GPUTextureBarrier            barrier     = {0};
  GPUBarrierBatch              batch       = {0};
  GPUBufferTextureCopyRegion   copy        = {0};
  GPURenderPipeline           *pipeline    = NULL;
  GPUTexture                  *texture     = NULL;
  GPUTextureView              *view        = NULL;
  GPUBuffer                   *readback    = NULL;
  GPUCommandBuffer            *command     = NULL;
  GPURenderPassEncoder        *pass;
  GPUTransferPassEncoder      *transfer;
  uint32_t                     pixels[BD_ROW_BYTES / 4u * BD_TARGET];
  uint32_t                     x, y, got;
  GPUResult                    result;

  target.format                = GPU_FORMAT_RGBA8_UNORM;
  target.blend.writeMask       = GPU_COLOR_WRITE_ALL;
  info.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PIPELINE_CREATE_INFO;
  info.chain.structSize        = sizeof(info);
  info.label                   = entry;
  info.library                 = t->library;
  info.layout                  = t->layout->pipelineLayout;
  info.vertexEntry             = "bounded_vs";
  info.fragmentEntry           = entry;
  info.pColorTargets           = &target;
  info.colorTargetCount        = 1u;
  info.primitiveTopology       = GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.cullMode                = GPU_CULL_MODE_NONE;
  info.multisample.sampleCount = 1u;
  info.multisample.sampleMask  = UINT32_MAX;

  textureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize = sizeof(textureInfo);
  textureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format           = GPU_FORMAT_RGBA8_UNORM;
  textureInfo.width            = BD_TARGET;
  textureInfo.height           = BD_TARGET;
  textureInfo.depthOrLayers    = 1u;
  textureInfo.mipLevelCount    = 1u;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_COLOR_TARGET | GPU_TEXTURE_USAGE_COPY_SRC;
  viewInfo.chain.sType         = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize    = sizeof(viewInfo);
  viewInfo.viewType            = GPU_TEXTURE_VIEW_2D;
  viewInfo.format              = GPU_FORMAT_RGBA8_UNORM;
  viewInfo.mipLevelCount       = 1u;
  viewInfo.arrayLayerCount     = 1u;
  bufferInfo.chain.sType       = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize  = sizeof(bufferInfo);
  bufferInfo.sizeBytes         = sizeof(pixels);
  bufferInfo.usage             = GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_COPY_SRC;

  if ((result = GPUCreateRenderPipeline(t->device, &info, &pipeline)) != GPU_OK
      || (result = GPUCreateTexture(t->device, &textureInfo, &texture)) != GPU_OK
      || (result = GPUCreateTextureView(texture, &viewInfo, &view)) != GPU_OK
      || (result = GPUCreateBuffer(t->device, &bufferInfo, &readback)) != GPU_OK
      || (result = GPUAcquireCommandBuffer(t->queue, info.label, &command)) != GPU_OK) {
    fprintf(stderr, "bounded descriptors on %s: render setup gave %d\n", t->backend, (int)result);
    t->failures++;
    goto cleanup;
  }

  color.view                    = view;
  color.loadOp                  = GPU_LOAD_OP_CLEAR;
  color.storeOp                 = GPU_STORE_OP_STORE;
  passInfo.chain.sType          = GPU_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  passInfo.chain.structSize     = sizeof(passInfo);
  passInfo.label                = info.label;
  passInfo.colorAttachmentCount = 1u;
  passInfo.pColorAttachments    = &color;

  if (!(pass = GPUBeginRenderPass(command, &passInfo))) {
    GPUDiscardCommandBuffer(command);
    t->failures++;
    goto cleanup;
  }

  GPUBindRenderPipeline(pass, pipeline);
  GPUBindRenderGroup(pass, 0u, t->group, 0u, NULL);
  GPUDraw(pass, 3u, 1u, 0u, 0u);
  GPUEndRenderPass(pass);

  barrier.texture           = texture;
  barrier.srcAccess         = GPU_ACCESS_COLOR_WRITE;
  barrier.dstAccess         = GPU_ACCESS_TRANSFER_READ;
  barrier.mipCount          = 1u;
  barrier.layerCount        = 1u;
  batch.srcStages           = GPU_STAGE_FRAGMENT;
  batch.dstStages           = GPU_STAGE_TRANSFER;
  batch.textureBarrierCount = 1u;
  batch.pTextureBarriers    = &barrier;
  GPUEncodeBarriers(command, &batch);

  if (!(transfer = GPUBeginTransferPass(command, info.label))) {
    GPUDiscardCommandBuffer(command);
    t->failures++;
    goto cleanup;
  }

  copy.bytesPerRow        = BD_ROW_BYTES;
  copy.rowsPerImage       = BD_TARGET;
  copy.texture.width      = BD_TARGET;
  copy.texture.height     = BD_TARGET;
  copy.texture.depth      = 1u;
  copy.texture.layerCount = 1u;
  GPUCopyTextureToBuffer(transfer, texture, readback, &copy);
  GPUEndTransferPass(transfer);

  if ((result = bd_submit(t, command)) != GPU_OK
      || (result = GPUQueueReadBuffer(t->queue, readback, 0u, pixels, sizeof(pixels))) != GPU_OK) {
    fprintf(stderr, "bounded descriptors on %s: render run gave %d\n", t->backend, (int)result);
    t->failures++;
    goto cleanup;
  }

  for (y = 0u; y < BD_TARGET; y++) {
    for (x = 0u; x < BD_TARGET; x++) {
      got = pixels[y * (BD_ROW_BYTES / 4u) + x];
      if (got != want(x, y, elements))
        bd_fail(t, entry, y * BD_TARGET + x, got, want(x, y, elements));
    }
  }

cleanup:
  GPUDestroyBuffer(readback);
  GPUDestroyTextureView(view);
  GPUDestroyTexture(texture);
  GPUDestroyRenderPipeline(pipeline);
}

/* the pipelines made, counted by what they emulate (GPUEmulationStats): every one of the six indexes by
   a computed value, the depth compare's alone compares by one, as the device's own flags say */
static void
bd_stats(BDTest *t) {
  GPUDeviceCapabilities caps    = {0};
  GPUEmulationStats     s       = {0};
  uint64_t              indexed, compared;

  if (GPUGetDeviceCapabilities(t->device, &caps) != GPU_OK || GPUGetEmulationStats(t->device, &s) != GPU_OK) {
    fprintf(stderr, "bounded descriptors on %s: no capabilities or emulation stats\n", t->backend);
    t->failures++;
    return;
  }

  indexed  = (caps.limits.emulated & GPU_EMULATION_DESCRIPTOR_INDEXING_BIT) ? 6u : 0u;
  compared = (caps.limits.emulated & GPU_EMULATION_COMPARE_LEVEL_BIT) ? 1u : 0u;
  printf("  emulation stats: %llu pipelines, %llu emulated, %llu indexing, %llu at a level, %llu unknown\n",
         (unsigned long long)s.pipelines, (unsigned long long)s.emulatedPipelines,
         (unsigned long long)s.descriptorIndexing, (unsigned long long)s.compareLevel,
         (unsigned long long)s.unknown);
  if (s.pipelines != 6u || s.emulatedPipelines != indexed || s.descriptorIndexing != indexed
      || s.compareLevel != compared || s.subgroupMatrix || s.imageblocks || s.integerSamples || s.unknown) {
    fprintf(stderr, "bounded descriptors on %s: emulation stats, want 6 pipelines, %llu indexing, %llu at a level\n",
            t->backend, (unsigned long long)indexed, (unsigned long long)compared);
    t->failures++;
  }

  GPUResetStats(t->device);
  if (GPUGetEmulationStats(t->device, &s) != GPU_OK || s.pipelines || s.emulatedPipelines || s.descriptorIndexing
      || s.compareLevel) {
    fprintf(stderr, "bounded descriptors on %s: emulation stats not cleared\n", t->backend);
    t->failures++;
  }
}

int
main(int argc, char **argv) {
  static const GPUFeature features[] = {GPU_FEATURE_COMPUTE, GPU_FEATURE_DESCRIPTOR_INDEXING};
  GPUInstanceCreateInfo   instanceInfo = {0};
  GPUDeviceCreateInfo     deviceInfo   = {0};
  BDTest                  t            = {0};
  GPUInstance            *instance     = NULL;
  GPUAdapter             *adapter      = NULL;
  const char             *mode;
  void                   *bytecode     = NULL;
  uint64_t                size;
  uint32_t                i;
  GPUResult               result;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <bounded_descriptors.us>\n", argv[0]);
    return 2;
  }

  t.backend                     = argv[1];
  mode                          = getenv("GPU_DESCRIPTOR_INDEXING");
  instanceInfo.chain.sType      = GPU_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instanceInfo.chain.structSize = sizeof(instanceInfo);
  instanceInfo.enableValidation = true;
  instanceInfo.preferredBackend = strcmp(argv[1], "metal") == 0    ? GPU_BACKEND_METAL
                                  : strcmp(argv[1], "webgpu") == 0 ? GPU_BACKEND_WEBGPU
                                  : strcmp(argv[1], "dx12") == 0   ? GPU_BACKEND_DX12
                                                                   : GPU_BACKEND_VULKAN;

  if (GPUCreateInstance(&instanceInfo, &instance) != GPU_OK
      || gpu_test_request_adapter(instance, &adapter) != GPU_OK || !adapter) {
    GPUDestroyInstance(instance);
    puts("bounded descriptors: no adapter");
    return 77;
  }

  if (!GPUIsFeatureSupported(adapter, GPU_FEATURE_DESCRIPTOR_INDEXING)) {
    printf("bounded descriptors on %s: no descriptor indexing, skipped\n", t.backend);
    GPUDestroyInstance(instance);
    return 77;
  }

  if (!(bytecode = gpu_test_read_file(argv[2], &size))) {
    fprintf(stderr, "bounded descriptors: %s unreadable\n", argv[2]);
    GPUDestroyInstance(instance);
    return 1;
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = features;
  deviceInfo.required.featureCount = GPU_ARRAY_LEN(features);

  if (gpu_test_create_device(adapter, &deviceInfo, &t.device) != GPU_OK || !t.device) {
    fprintf(stderr, "bounded descriptors on %s: device with descriptor indexing failed\n", t.backend);
    free(bytecode);
    GPUDestroyInstance(instance);
    return 1;
  }

  GPUSetDeviceErrorCallback(t.device, bd_error, &t);
  t.queue = GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);
  result  = GPUCreateShaderLibraryFromUSL(t.device, bytecode, size, &t.library);

  if (result != GPU_OK || !t.library
      || GPUCreateShaderLayout(t.device, t.library, &t.layout) != GPU_OK || t.layout->bindGroupLayoutCount != 1u
      || (result = bd_resources(&t)) != GPU_OK || !t.group) {
    fprintf(stderr, "bounded descriptors on %s: library, layout or resources gave %d\n", t.backend, (int)result);
    t.failures++;
    goto cleanup;
  }

  bd_compute(&t);
  bd_render(&t, "bounded_fs", BD_TEXTURES, bd_want_color);
  bd_render(&t, "bounded_cube_fs", BD_CUBES, bd_want_color);
  bd_render(&t, "bounded_layers_fs", BD_ARRAYS * BD_LAYERS, bd_want_color);
  bd_render(&t, "bounded_compare_fs", BD_DEPTHS, bd_want_compare);
  bd_render(&t, "bounded_offset_fs", BD_GRIDS, bd_want_offset);
  if (!t.failures)
    bd_stats(&t);

cleanup:
  printf("bounded descriptors on %s (%s): %s\n", t.backend, mode ? mode : "the device's", t.failures ? "fail" : "pass");
  GPUDestroyBindGroup(t.group);
  GPUDestroyBuffer(t.out);
  for (i = 0u; i < BD_TEXTURES; i++) {
    GPUDestroyBuffer(t.counters[i]);
    GPUDestroyTextureView(t.views[i]);
    GPUDestroyTexture(t.textures[i]);
  }
  for (i = 0u; i < BD_ARRAYS; i++) {
    GPUDestroyTextureView(t.arrayViews[i]);
    GPUDestroyTexture(t.arrays[i]);
  }
  for (i = 0u; i < BD_CUBES; i++) {
    GPUDestroyTextureView(t.cubeViews[i]);
    GPUDestroyTexture(t.cubes[i]);
  }
  for (i = 0u; i < BD_DEPTHS; i++) {
    GPUDestroyTextureView(t.depthViews[i]);
    GPUDestroyTexture(t.depths[i]);
  }
  for (i = 0u; i < BD_GRIDS; i++) {
    GPUDestroyTextureView(t.gridViews[i]);
    GPUDestroyTexture(t.grids[i]);
  }
  for (i = 0u; i < BD_SAMPLERS; i++)
    GPUDestroySampler(t.samplers[i]);
  GPUDestroySampler(t.shadow);
  GPUDestroyShaderLayout(t.layout);
  GPUDestroyShaderLibrary(t.library);
  GPUDestroyDevice(t.device);
  free(bytecode);
  GPUDestroyInstance(instance);
  return t.failures ? 1 : 0;
}
