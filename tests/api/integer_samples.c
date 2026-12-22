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

/* integer textures sampled by runtime samplers, per pixel: each sampler's
 * address modes and level-of-detail range over a grid's levels (given,
 * derived, offset, by gradients, biased), an array's layers and a cube's
 * faces. a device that samples them itself and one that fetches them by its
 * group's sampler states give the same texels, through the layout the
 * shaders give, through one made by hand with the sampler marked
 * integerSamples and through one holding the repeating sampler immutable;
 * unmarked, a layout by hand can't make a pipeline that fetches */

#include "test.h"

#include <math.h>

enum {
  IS_GRID       = 16, /* a side of level 0 */
  IS_GRID_MIPS  = 5,
  IS_LAYER      = 8,
  IS_LAYERS     = 3,
  IS_CUBE       = 8,
  IS_CUBE_MIPS  = 2,
  IS_SAMPLERS   = 4,
  IS_TARGET     = 8,
  IS_ROW_BYTES  = 256
};

typedef struct ISTest {
  const char       *backend;
  GPUDevice        *device;
  GPUQueue         *queue;
  GPUShaderLibrary *library;
  GPUShaderLayout    *layout;
  GPUBindGroupLayout *groupLayout;    /* the groups' layout and the pipelines': reflected, then made by hand */
  GPUPipelineLayout  *pipelineLayout;
  const char         *round;
  uint32_t            expectedErrors; /* device errors a refusal asked for gives */
  uint32_t            first, end;     /* the samplers a round draws through: groups[first..end) */
  bool                immutable;      /* the round's layout holds the sampler itself: is_modes[1], no range */
  GPUTexture       *grid, *layers, *cube;
  GPUTextureView   *gridView, *layerView, *cubeView;
  GPUSampler       *samplers[IS_SAMPLERS];
  GPUBindGroup     *groups[IS_SAMPLERS];
  uint32_t          failures;
} ISTest;

/* sampler i: clamp to edge, repeat, mirrored repeat, and repeat within levels of detail 1 to 2 */
static const GPUAddressMode is_modes[IS_SAMPLERS] = {
  GPU_ADDRESS_MODE_CLAMP_TO_EDGE, GPU_ADDRESS_MODE_REPEAT, GPU_ADDRESS_MODE_MIRRORED_REPEAT, GPU_ADDRESS_MODE_REPEAT
};

static const char *is_names[IS_SAMPLERS] = {"clamp", "repeat", "mirror", "lod 1-2"};

/* texels naming their place: the grid's level and place, an array's layer, a cube's face */
static uint32_t
is_grid(uint32_t mip, uint32_t x, uint32_t y) {
  return mip << 16 | y << 8 | x;
}

static uint32_t
is_layer(uint32_t layer, uint32_t x, uint32_t y) {
  return 1u << 24 | layer << 16 | y << 8 | x;
}

static uint32_t
is_face(uint32_t face, uint32_t mip, uint32_t x, uint32_t y) {
  return 2u << 24 | face << 20 | mip << 16 | y << 8 | x;
}

static void
is_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  ISTest *t = userData;

  (void)device;

  if (t->expectedErrors) {
    t->expectedErrors--;
    return;
  }

  t->failures++;
  fprintf(stderr, "integer samples on %s: device error: %s\n", t->backend, error && error->message ? error->message : "?");
}

/* the level nearest a level of detail, within the sampler's range and the texture's levels */
static uint32_t
is_level(double lod, uint32_t sampler, uint32_t levels) {
  double level;

  lod   = sampler == 3u ? fmin(fmax(lod, 1.0), 2.0) : fmax(lod, 0.0);
  level = ceil(lod + 0.5) - 1.0;

  return level <= 0.0 ? 0u : level >= (double)(levels - 1u) ? levels - 1u : (uint32_t)level;
}

/* the texel at t of n by the sampler's address mode */
static uint32_t
is_wrap(int32_t t, int32_t n, uint32_t sampler) {
  int32_t m;

  switch (is_modes[sampler]) {
    case GPU_ADDRESS_MODE_REPEAT:
      return (uint32_t)(((t % n) + n) % n);
    case GPU_ADDRESS_MODE_MIRRORED_REPEAT:
      m = ((t % (2 * n)) + 2 * n) % (2 * n);
      return (uint32_t)(m < n ? m : 2 * n - 1 - m);
    default:
      return (uint32_t)(t < 0 ? 0 : t >= n ? n - 1 : t);
  }
}

/* what pixel (x, y) of an entry gives through sampler s */
typedef uint32_t (*ISWant)(uint32_t x, uint32_t y, uint32_t s);

/* a grid's texel at (u, v) on the level nearest lod, moved by (dx, dy) */
static uint32_t
is_grid_at(double u, double v, double lod, int32_t dx, int32_t dy, uint32_t s) {
  uint32_t m = is_level(lod, s, IS_GRID_MIPS);
  int32_t  n = IS_GRID >> m;

  return is_grid(m, is_wrap((int32_t)floor(u * n) + dx, n, s), is_wrap((int32_t)floor(v * n) + dy, n, s));
}

/* integer_uv: two texels of the base past each side across, a quarter texel into the rows down */
static double
is_u(uint32_t x) {
  return ((double)x + 0.5 - 2.0) * 0.25 + 0.015625;
}

static double
is_v(uint32_t y) {
  return ((double)y + 0.25) * 0.125;
}

static uint32_t
is_want_level(uint32_t x, uint32_t y, uint32_t s) {
  return is_grid_at(is_u(x), is_v(y), (double)y * 0.5 - 0.25, 0, 0, s);
}

static uint32_t
is_want_derived(uint32_t x, uint32_t y, uint32_t s) {
  return is_grid_at(((double)x + 0.5) * 0.25 - 0.5 + 0.015625, ((double)y + 0.5) * 0.25 - 0.5 + 0.015625, 2.0, 0, 0, s);
}

static uint32_t
is_want_offset(uint32_t x, uint32_t y, uint32_t s) {
  return is_grid_at(((double)x + 0.5) * 0.25 - 0.5 + 0.015625, ((double)y + 0.5) * 0.25 - 0.5 + 0.015625, 2.0, 1, -1, s);
}

static uint32_t
is_want_grad(uint32_t x, uint32_t y, uint32_t s) {
  return is_grid_at(is_u(x), is_v(y), 1.0, 0, 0, s);
}

static uint32_t
is_want_bias(uint32_t x, uint32_t y, uint32_t s) {
  return is_grid_at(((double)x + 0.5) * 0.125 - 0.25 + 0.015625, ((double)y + 0.5) * 0.125 - 0.25 + 0.015625, 2.0, 0, 0, s);
}

/* one level: the layer y / 2 - 0.7 rounded into the array */
static uint32_t
is_want_layer(uint32_t x, uint32_t y, uint32_t s) {
  double layer = nearbyint((double)y * 0.5 - 0.7);
  int32_t n    = IS_LAYER;

  layer = layer < 0.0 ? 0.0 : layer > IS_LAYERS - 1 ? IS_LAYERS - 1 : layer;
  return is_layer((uint32_t)layer, is_wrap((int32_t)floor(is_u(x) * n), n, s), is_wrap((int32_t)floor(is_v(y) * n), n, s));
}

/* the face a row names, its coordinates (sc, tc) by the major axis (one, so s = sc / 2 + 1 / 2) */
static uint32_t
is_want_cube(uint32_t x, uint32_t y, uint32_t s) {
  static const double sc[6] = {-1.0, 1.0, 1.0, 1.0, 1.0, -1.0}; /* of a */
  static const double tc[6] = {-1.0, -1.0, 1.0, -1.0, -1.0, -1.0}; /* of b */
  double   a    = ((double)x + 0.5) * 0.25 - 1.0 + 0.015625;
  double   b    = 0.3;
  uint32_t face = y < 6u ? y : (y == 6u ? 0u : 5u);
  uint32_t m    = is_level(y < 6u ? 1.0 : 0.0, s, IS_CUBE_MIPS);
  int32_t  n    = IS_CUBE >> m;
  int32_t  tx   = (int32_t)floor((sc[face] * a * 0.5 + 0.5) * n);
  int32_t  ty   = (int32_t)floor((tc[face] * b * 0.5 + 0.5) * n);

  tx = tx < 0 ? 0 : tx >= n ? n - 1 : tx;
  ty = ty < 0 ? 0 : ty >= n ? n - 1 : ty;
  return is_face(face, m, (uint32_t)tx, (uint32_t)ty);
}

static GPUResult
is_submit(ISTest *t, GPUCommandBuffer *command) {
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

/* a texture of 'layers' layers and 'mips' levels, n a side at level 0, each texel what 'texel' names */
static GPUResult
is_texture(ISTest            *t,
           GPUTextureViewType type,
           uint32_t           n,
           uint32_t           layers,
           uint32_t           mips,
           uint32_t (*texel)(uint32_t layer, uint32_t mip, uint32_t x, uint32_t y),
           GPUTexture       **outTexture,
           GPUTextureView   **outView) {
  GPUTextureCreateInfo     textureInfo = {0};
  GPUTextureViewCreateInfo viewInfo    = {0};
  GPUTextureWriteRegion    region      = {0};
  uint32_t                 texels[6u * IS_GRID * IS_GRID];
  uint32_t                 m, k, size;
  GPUResult                result;

  textureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize = sizeof(textureInfo);
  textureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format           = GPU_FORMAT_R32_UINT;
  textureInfo.width            = n;
  textureInfo.height           = n;
  textureInfo.depthOrLayers    = layers;
  textureInfo.mipLevelCount    = mips;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_COPY_DST;

  if ((result = GPUCreateTexture(t->device, &textureInfo, outTexture)) != GPU_OK)
    return result;

  region.depth      = 1u;
  region.layerCount = layers;

  for (m = 0u; m < mips; m++) {
    size = n >> m;

    for (k = 0u; k < layers * size * size; k++)
      texels[k] = texel(k / (size * size), m, k % size, k / size % size);

    region.width        = size;
    region.height       = size;
    region.mipLevel     = m;
    region.bytesPerRow  = size * 4u;
    region.rowsPerImage = size;

    if ((result = GPUQueueWriteTexture(t->queue, *outTexture, &region, texels, layers * size * size * 4u)) != GPU_OK)
      return result;
  }

  viewInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize = sizeof(viewInfo);
  viewInfo.viewType         = type;
  viewInfo.format           = GPU_FORMAT_R32_UINT;
  viewInfo.mipLevelCount    = mips;
  viewInfo.arrayLayerCount  = layers;

  return GPUCreateTextureView(*outTexture, &viewInfo, outView);
}

static uint32_t
is_grid_texel(uint32_t layer, uint32_t mip, uint32_t x, uint32_t y) {
  (void)layer;
  return is_grid(mip, x, y);
}

static uint32_t
is_layer_texel(uint32_t layer, uint32_t mip, uint32_t x, uint32_t y) {
  (void)mip;
  return is_layer(layer, x, y);
}

static uint32_t
is_face_texel(uint32_t layer, uint32_t mip, uint32_t x, uint32_t y) {
  return is_face(layer, mip, x, y);
}

static GPUResult
is_resources(ISTest *t) {
  GPUSamplerCreateInfo samplerInfo = {0};
  GPUSamplerLODClamp   lod         = {0};
  uint32_t             i;
  GPUResult            result;

  if ((result = is_texture(t, GPU_TEXTURE_VIEW_2D, IS_GRID, 1u, IS_GRID_MIPS, is_grid_texel, &t->grid, &t->gridView))
        != GPU_OK
      || (result = is_texture(t, GPU_TEXTURE_VIEW_2D_ARRAY, IS_LAYER, IS_LAYERS, 1u, is_layer_texel, &t->layers,
                              &t->layerView)) != GPU_OK
      || (result = is_texture(t, GPU_TEXTURE_VIEW_CUBE, IS_CUBE, 6u, IS_CUBE_MIPS, is_face_texel, &t->cube,
                              &t->cubeView)) != GPU_OK)
    return result;

  samplerInfo.chain.sType      = GPU_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  samplerInfo.chain.structSize = sizeof(samplerInfo);
  samplerInfo.desc.minFilter   = GPU_FILTER_NEAREST;
  samplerInfo.desc.magFilter   = GPU_FILTER_NEAREST;
  samplerInfo.desc.mipFilter   = GPU_MIP_FILTER_NEAREST;
  lod.chain.sType              = GPU_STRUCTURE_TYPE_SAMPLER_LOD_CLAMP;
  lod.chain.structSize         = sizeof(lod);
  lod.minLOD                   = 1.0f;
  lod.maxLOD                   = 2.0f;

  for (i = 0u; i < IS_SAMPLERS; i++) {
    samplerInfo.desc.addressU = samplerInfo.desc.addressV = samplerInfo.desc.addressW = is_modes[i];
    samplerInfo.chain.pNext   = i == 3u ? &lod.chain : NULL;

    if ((result = GPUCreateSampler(t->device, &samplerInfo, false, &t->samplers[i])) != GPU_OK)
      return result;
  }

  return GPU_OK;
}

/* a group a sampler over the current group layout */
static GPUResult
is_groups(ISTest *t) {
  GPUBindGroupCreateInfo groupInfo = {0};
  GPUBindGroupEntry      entries[4];
  uint32_t               i;
  GPUResult              result;

  memset(entries, 0, sizeof(entries));
  entries[0].binding     = 0u;
  entries[0].bindingType = GPU_BINDING_SAMPLED_TEXTURE;
  entries[0].textureView = t->gridView;
  entries[1].binding     = 1u;
  entries[1].bindingType = GPU_BINDING_SAMPLED_TEXTURE;
  entries[1].textureView = t->layerView;
  entries[2].binding     = 2u;
  entries[2].bindingType = GPU_BINDING_SAMPLED_TEXTURE;
  entries[2].textureView = t->cubeView;
  entries[3].binding     = 3u;
  entries[3].bindingType = GPU_BINDING_SAMPLER;

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = t->groupLayout;
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = t->immutable ? 3u : GPU_ARRAY_LEN(entries);

  for (i = 0u; i < IS_SAMPLERS; i++) {
    GPUDestroyBindGroup(t->groups[i]);
    t->groups[i]       = NULL;
    entries[3].sampler = t->samplers[i];

    if (i >= t->first && i < t->end
        && (result = GPUCreateBindGroup(t->device, &groupInfo, &t->groups[i])) != GPU_OK)
      return result;
  }

  return GPU_OK;
}

/* the group's layout by hand: the three integer textures and the sampler, marked integerSamples or not, of the
 * reflected sampler's type; immutable, it holds the repeating one (is_modes[1]) itself */
static GPUResult
is_user_layout(ISTest *t, bool integerSamples, bool immutable, GPUBindGroupLayout **outGroup,
               GPUPipelineLayout **outPipeline) {
  static const GPUTextureViewType views[3] = {GPU_TEXTURE_VIEW_2D, GPU_TEXTURE_VIEW_2D_ARRAY, GPU_TEXTURE_VIEW_CUBE};
  const GPUBindGroupLayoutEntry *reflected;
  GPUBindGroupLayoutCreateInfo   groupInfo    = {0};
  GPUPipelineLayoutCreateInfo    pipelineInfo = {0};
  GPUBindGroupLayoutEntry        entries[4];
  uint32_t                       count, i;
  GPUResult                      result;

  *outGroup    = NULL;
  *outPipeline = NULL;
  reflected    = GPUGetBindGroupLayoutEntries(t->layout->bindGroupLayouts[0], &count);

  memset(entries, 0, sizeof(entries));

  for (i = 0u; i < 4u; i++) {
    entries[i].binding    = i;
    entries[i].visibility = GPU_SHADER_STAGE_FRAGMENT_BIT;
    entries[i].arrayCount = 1u;

    if (i < 3u) {
      entries[i].bindingType               = GPU_BINDING_SAMPLED_TEXTURE;
      entries[i].sampledTexture.viewType   = views[i];
      entries[i].sampledTexture.sampleType = GPU_TEXTURE_SAMPLE_TYPE_UINT;
    }
  }

  entries[3].bindingType            = GPU_BINDING_SAMPLER;
  entries[3].sampler.integerSamples = integerSamples;
  entries[3].immutableSampler       = immutable;

  if (immutable) {
    entries[3].immutableSamplerDesc.minFilter = GPU_FILTER_NEAREST;
    entries[3].immutableSamplerDesc.magFilter = GPU_FILTER_NEAREST;
    entries[3].immutableSamplerDesc.mipFilter = GPU_MIP_FILTER_NEAREST;
    entries[3].immutableSamplerDesc.addressU  = is_modes[1];
    entries[3].immutableSamplerDesc.addressV  = is_modes[1];
    entries[3].immutableSamplerDesc.addressW  = is_modes[1];
  }

  for (i = 0u; reflected && i < count; i++) {
    if (reflected[i].bindingType == GPU_BINDING_SAMPLER && reflected[i].binding == 3u)
      entries[3].sampler.type = reflected[i].sampler.type;
  }

  groupInfo.chain.sType           = GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO;
  groupInfo.chain.structSize      = sizeof(groupInfo);
  groupInfo.pEntries              = entries;
  groupInfo.entryCount            = GPU_ARRAY_LEN(entries);
  pipelineInfo.chain.sType        = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipelineInfo.chain.structSize   = sizeof(pipelineInfo);
  pipelineInfo.bindGroupLayoutCount = 1u;

  if ((result = GPUCreateBindGroupLayout(t->device, &groupInfo, outGroup)) != GPU_OK)
    return result;

  /* the entries given back as given */
  if (!(reflected = GPUGetBindGroupLayoutEntries(*outGroup, &count)) || count != 4u
      || reflected[3].sampler.integerSamples != integerSamples) {
    fprintf(stderr, "integer samples on %s: a layout by hand lists %u entries\n", t->backend, count);
    t->failures++;
  }

  pipelineInfo.ppBindGroupLayouts = outGroup;

  return GPUCreatePipelineLayout(t->device, &pipelineInfo, outPipeline);
}

/* a fragment entry drawn through each sampler, every pixel what want gives */
static void
is_render(ISTest *t, const char *entry, ISWant want) {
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
  uint32_t                     pixels[IS_ROW_BYTES / 4u * IS_TARGET];
  uint32_t                     s, x, y, got, wanted, wrong;
  GPUResult                    result;

  target.format                = GPU_FORMAT_R32_UINT;
  target.blend.writeMask       = GPU_COLOR_WRITE_ALL;
  info.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PIPELINE_CREATE_INFO;
  info.chain.structSize        = sizeof(info);
  info.label                   = entry;
  info.library                 = t->library;
  info.layout                  = t->pipelineLayout;
  info.vertexEntry             = "integer_vs";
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
  textureInfo.format           = GPU_FORMAT_R32_UINT;
  textureInfo.width            = IS_TARGET;
  textureInfo.height           = IS_TARGET;
  textureInfo.depthOrLayers    = 1u;
  textureInfo.mipLevelCount    = 1u;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_COLOR_TARGET | GPU_TEXTURE_USAGE_COPY_SRC;
  viewInfo.chain.sType         = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize    = sizeof(viewInfo);
  viewInfo.viewType            = GPU_TEXTURE_VIEW_2D;
  viewInfo.format              = GPU_FORMAT_R32_UINT;
  viewInfo.mipLevelCount       = 1u;
  viewInfo.arrayLayerCount     = 1u;
  bufferInfo.chain.sType       = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize  = sizeof(bufferInfo);
  bufferInfo.sizeBytes         = sizeof(pixels);
  bufferInfo.usage             = GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_COPY_SRC;

  if ((result = GPUCreateRenderPipeline(t->device, &info, &pipeline)) != GPU_OK
      || (result = GPUCreateTexture(t->device, &textureInfo, &texture)) != GPU_OK
      || (result = GPUCreateTextureView(texture, &viewInfo, &view)) != GPU_OK
      || (result = GPUCreateBuffer(t->device, &bufferInfo, &readback)) != GPU_OK) {
    fprintf(stderr, "integer samples on %s: %s (%s layout) setup gave %d\n", t->backend, entry, t->round,
            (int)result);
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
  barrier.texture               = texture;
  barrier.srcAccess             = GPU_ACCESS_COLOR_WRITE;
  barrier.dstAccess             = GPU_ACCESS_TRANSFER_READ;
  barrier.mipCount              = 1u;
  barrier.layerCount            = 1u;
  batch.srcStages               = GPU_STAGE_FRAGMENT;
  batch.dstStages               = GPU_STAGE_TRANSFER;
  batch.textureBarrierCount     = 1u;
  batch.pTextureBarriers        = &barrier;
  copy.bytesPerRow              = IS_ROW_BYTES;
  copy.rowsPerImage             = IS_TARGET;
  copy.texture.width            = IS_TARGET;
  copy.texture.height           = IS_TARGET;
  copy.texture.depth            = 1u;
  copy.texture.layerCount       = 1u;

  for (s = t->first; s < t->end; s++) {
    if ((result = GPUAcquireCommandBuffer(t->queue, info.label, &command)) != GPU_OK
        || !(pass = GPUBeginRenderPass(command, &passInfo))) {
      if (result == GPU_OK)
        GPUDiscardCommandBuffer(command);
      t->failures++;
      goto cleanup;
    }

    GPUBindRenderPipeline(pass, pipeline);
    GPUBindRenderGroup(pass, 0u, t->groups[s], 0u, NULL);
    GPUDraw(pass, 3u, 1u, 0u, 0u);
    GPUEndRenderPass(pass);
    GPUEncodeBarriers(command, &batch);

    if (!(transfer = GPUBeginTransferPass(command, info.label))) {
      GPUDiscardCommandBuffer(command);
      t->failures++;
      goto cleanup;
    }

    GPUCopyTextureToBuffer(transfer, texture, readback, &copy);
    GPUEndTransferPass(transfer);

    if ((result = is_submit(t, command)) != GPU_OK
        || (result = GPUQueueReadBuffer(t->queue, readback, 0u, pixels, sizeof(pixels))) != GPU_OK) {
      fprintf(stderr, "integer samples on %s: %s (%s layout) run gave %d\n", t->backend, entry, t->round,
              (int)result);
      t->failures++;
      goto cleanup;
    }

    for (y = 0u, wrong = 0u; y < IS_TARGET; y++) {
      for (x = 0u; x < IS_TARGET; x++) {
        got    = pixels[y * (IS_ROW_BYTES / 4u) + x];
        wanted = want(x, y, s);

        if (got != wanted && wrong++ < 4u)
          fprintf(stderr, "integer samples on %s: %s (%s layout) by %s at (%u, %u) gave 0x%x, not 0x%x\n",
                  t->backend, entry, t->round, is_names[s], x, y, got, wanted);
      }
    }

    t->failures += wrong;
  }

cleanup:
  GPUDestroyBuffer(readback);
  GPUDestroyTextureView(view);
  GPUDestroyTexture(texture);
  GPUDestroyRenderPipeline(pipeline);
}

int
main(int argc, char **argv) {
  GPUInstanceCreateInfo instanceInfo = {0};
  GPUDeviceCreateInfo   deviceInfo   = {0};
  ISTest                t            = {0};
  GPUInstance          *instance     = NULL;
  GPUAdapter           *adapter      = NULL;
  void                 *bytecode     = NULL;
  GPUBindGroupLayout   *userGroup[2]    = {NULL, NULL}, *plainGroup    = NULL;
  GPUPipelineLayout    *userPipeline[2] = {NULL, NULL}, *plainPipeline = NULL;
  uint64_t              size;
  uint32_t              i, round;
  GPUResult             result;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <integer_samples.us>\n", argv[0]);
    return 2;
  }

  t.backend                     = argv[1];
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
    puts("integer samples: no adapter");
    return 77;
  }

  if (!(bytecode = gpu_test_read_file(argv[2], &size))) {
    fprintf(stderr, "integer samples: %s unreadable\n", argv[2]);
    GPUDestroyInstance(instance);
    return 1;
  }

  deviceInfo.chain.sType      = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize = sizeof(deviceInfo);

  if (gpu_test_create_device(adapter, &deviceInfo, &t.device) != GPU_OK || !t.device) {
    fprintf(stderr, "integer samples on %s: no device\n", t.backend);
    free(bytecode);
    GPUDestroyInstance(instance);
    return 1;
  }

  GPUSetDeviceErrorCallback(t.device, is_error, &t);
  t.queue = GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);
  result  = GPUCreateShaderLibraryFromUSL(t.device, bytecode, size, &t.library);

  if (result != GPU_OK || !t.library
      || GPUCreateShaderLayout(t.device, t.library, &t.layout) != GPU_OK || t.layout->bindGroupLayoutCount != 1u
      || (result = is_resources(&t)) != GPU_OK) {
    fprintf(stderr, "integer samples on %s: library, layout or resources gave %d\n", t.backend, (int)result);
    t.failures++;
    goto cleanup;
  }

  /* the layout the shaders give, one by hand with the sampler marked integerSamples, one holding it immutable: the
     same pixels */
  for (round = 0u; round < 3u; round++) {
    t.first     = round == 2u ? 1u : 0u;
    t.end       = round == 2u ? 2u : IS_SAMPLERS;
    t.immutable = round == 2u;

    if (round == 0u) {
      t.round          = "reflected";
      t.groupLayout    = t.layout->bindGroupLayouts[0];
      t.pipelineLayout = t.layout->pipelineLayout;
    } else {
      t.round = round == 1u ? "user" : "immutable";

      if ((result = is_user_layout(&t, true, round == 2u, &userGroup[round - 1u], &userPipeline[round - 1u]))
          != GPU_OK) {
        fprintf(stderr, "integer samples on %s: a layout by hand (%s) gave %d\n", t.backend, t.round, (int)result);
        t.failures++;
        break;
      }

      t.groupLayout    = userGroup[round - 1u];
      t.pipelineLayout = userPipeline[round - 1u];
    }

    if ((result = is_groups(&t)) != GPU_OK) {
      fprintf(stderr, "integer samples on %s: groups (%s layout) gave %d\n", t.backend, t.round, (int)result);
      t.failures++;
      break;
    }

    is_render(&t, "integer_level_fs", is_want_level);
    is_render(&t, "integer_derived_fs", is_want_derived);
    is_render(&t, "integer_offset_fs", is_want_offset);
    is_render(&t, "integer_grad_fs", is_want_grad);
    is_render(&t, "integer_bias_fs", is_want_bias);
    is_render(&t, "integer_layer_fs", is_want_layer);
    is_render(&t, "integer_cube_fs", is_want_cube);
  }

  /* where integer cubes are fetched by their samplers' states, a layout by hand that doesn't mark the sampler
     can't make the cube's pipeline: it names no states */
  if (!t.failures && (strcmp(t.backend, "webgpu") == 0 || strcmp(t.backend, "dx12") == 0)) {
    GPURenderPipelineCreateInfo info     = {0};
    GPUColorTargetState         target   = {0};
    GPURenderPipeline          *pipeline = NULL;

    if ((result = is_user_layout(&t, false, false, &plainGroup, &plainPipeline)) != GPU_OK) {
      fprintf(stderr, "integer samples on %s: an unmarked layout gave %d\n", t.backend, (int)result);
      t.failures++;
    } else {
      target.format                = GPU_FORMAT_R32_UINT;
      target.blend.writeMask       = GPU_COLOR_WRITE_ALL;
      info.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PIPELINE_CREATE_INFO;
      info.chain.structSize        = sizeof(info);
      info.library                 = t.library;
      info.layout                  = plainPipeline;
      info.vertexEntry             = "integer_vs";
      info.fragmentEntry           = "integer_cube_fs";
      info.pColorTargets           = &target;
      info.colorTargetCount        = 1u;
      info.primitiveTopology       = GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      info.cullMode                = GPU_CULL_MODE_NONE;
      info.multisample.sampleCount = 1u;
      info.multisample.sampleMask  = UINT32_MAX;
      t.expectedErrors             = 1u;

      if (GPUCreateRenderPipeline(t.device, &info, &pipeline) == GPU_OK) {
        fprintf(stderr, "integer samples on %s: an unmarked layout made the cube's pipeline\n", t.backend);
        t.failures++;
      }

      t.expectedErrors = 0u;
      GPUDestroyRenderPipeline(pipeline);
    }
  }

cleanup:
  printf("integer samples on %s: %s\n", t.backend, t.failures ? "fail" : "pass");
  for (i = 0u; i < IS_SAMPLERS; i++) {
    GPUDestroyBindGroup(t.groups[i]);
    GPUDestroySampler(t.samplers[i]);
  }
  GPUDestroyTextureView(t.gridView);
  GPUDestroyTexture(t.grid);
  GPUDestroyTextureView(t.layerView);
  GPUDestroyTexture(t.layers);
  GPUDestroyTextureView(t.cubeView);
  GPUDestroyTexture(t.cube);
  for (i = 0u; i < 2u; i++) {
    GPUDestroyPipelineLayout(userPipeline[i]);
    GPUDestroyBindGroupLayout(userGroup[i]);
  }
  GPUDestroyPipelineLayout(plainPipeline);
  GPUDestroyBindGroupLayout(plainGroup);
  GPUDestroyShaderLayout(t.layout);
  GPUDestroyShaderLibrary(t.library);
  GPUDestroyDevice(t.device);
  free(bytecode);
  GPUDestroyInstance(instance);
  return t.failures ? 1 : 0;
}
