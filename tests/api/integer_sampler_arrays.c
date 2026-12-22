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

/* an integer texture sampled through an array of samplers whose elements
 * differ and a sampler past it, per pixel (integer_sampler_arrays.usl): with
 * the layout the shaders give, one by hand, and one by hand holding the
 * array immutable (each element the first's sampler, from the layout). each
 * texel names its level and place, so a pixel shows the element's address
 * mode and level range */

#include "test.h"

#include <math.h>

enum {
  SA_GRID      = 16, /* a side of level 0 */
  SA_GRID_MIPS = 5,
  SA_SAMPLERS  = 3,  /* the array's two, the one past it */
  SA_TARGET    = 8,
  SA_ROW_BYTES = 256
};

typedef struct SATest {
  const char         *backend;
  const char         *round;
  GPUDevice          *device;
  GPUQueue           *queue;
  GPUShaderLibrary   *library;
  GPUShaderLayout    *layout;
  GPUTexture         *grid;
  GPUTextureView     *gridView;
  GPUSampler         *samplers[SA_SAMPLERS];
  uint32_t            failures;
  bool                immutable; /* the round's layout holds the array's samplers: sa_modes[0], no range */
} SATest;

/* the first element repeats, the second clamps to edge within levels of detail 1 to 2, the one past them mirrors */
static const GPUAddressMode sa_modes[SA_SAMPLERS] = {
  GPU_ADDRESS_MODE_REPEAT, GPU_ADDRESS_MODE_CLAMP_TO_EDGE, GPU_ADDRESS_MODE_MIRRORED_REPEAT
};

static uint32_t
sa_grid(uint32_t mip, uint32_t x, uint32_t y) {
  return mip << 16 | y << 8 | x;
}

static void
sa_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  SATest *t = userData;

  (void)device;
  t->failures++;
  fprintf(stderr, "integer sampler arrays on %s: device error: %s\n", t->backend,
          error && error->message ? error->message : "?");
}

/* the level nearest a level of detail, within the sampler's range and the texture's levels */
static uint32_t
sa_level(double lod, uint32_t s) {
  double level;

  lod   = s == 1u ? fmin(fmax(lod, 1.0), 2.0) : fmax(lod, 0.0);
  level = ceil(lod + 0.5) - 1.0;

  return level <= 0.0 ? 0u : level >= (double)(SA_GRID_MIPS - 1u) ? SA_GRID_MIPS - 1u : (uint32_t)level;
}

/* the texel at t of n by the sampler's address mode */
static uint32_t
sa_wrap(int32_t t, int32_t n, uint32_t s) {
  int32_t m;

  switch (sa_modes[s]) {
    case GPU_ADDRESS_MODE_REPEAT:
      return (uint32_t)(((t % n) + n) % n);
    case GPU_ADDRESS_MODE_MIRRORED_REPEAT:
      m = ((t % (2 * n)) + 2 * n) % (2 * n);
      return (uint32_t)(m < n ? m : 2 * n - 1 - m);
    default:
      return (uint32_t)(t < 0 ? 0 : t >= n ? n - 1 : t);
  }
}

/* what pixel (x, y) gives through sampler s */
static uint32_t
sa_want(uint32_t x, uint32_t y, uint32_t s) {
  double   u = ((double)x + 0.5 - 2.0) * 0.25 + 0.015625;
  double   v = ((double)y + 0.25) * 0.125;
  uint32_t m = sa_level((double)y * 0.5 - 0.25, s);
  int32_t  n = SA_GRID >> m;

  return sa_grid(m, sa_wrap((int32_t)floor(u * n), n, s), sa_wrap((int32_t)floor(v * n), n, s));
}

static GPUResult
sa_submit(SATest *t, GPUCommandBuffer *command) {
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

static GPUResult
sa_resources(SATest *t) {
  GPUTextureCreateInfo     textureInfo = {0};
  GPUTextureViewCreateInfo viewInfo    = {0};
  GPUTextureWriteRegion    region      = {0};
  GPUSamplerCreateInfo     samplerInfo = {0};
  GPUSamplerLODClamp       lod         = {0};
  uint32_t                 texels[SA_GRID * SA_GRID];
  uint32_t                 m, k, size, i;
  GPUResult                result;

  textureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize = sizeof(textureInfo);
  textureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format           = GPU_FORMAT_R32_UINT;
  textureInfo.width            = SA_GRID;
  textureInfo.height           = SA_GRID;
  textureInfo.depthOrLayers    = 1u;
  textureInfo.mipLevelCount    = SA_GRID_MIPS;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_COPY_DST;

  if ((result = GPUCreateTexture(t->device, &textureInfo, &t->grid)) != GPU_OK)
    return result;

  region.depth      = 1u;
  region.layerCount = 1u;

  for (m = 0u; m < SA_GRID_MIPS; m++) {
    size = SA_GRID >> m;

    for (k = 0u; k < size * size; k++)
      texels[k] = sa_grid(m, k % size, k / size);

    region.width        = size;
    region.height       = size;
    region.mipLevel     = m;
    region.bytesPerRow  = size * 4u;
    region.rowsPerImage = size;

    if ((result = GPUQueueWriteTexture(t->queue, t->grid, &region, texels, size * size * 4u)) != GPU_OK)
      return result;
  }

  viewInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize = sizeof(viewInfo);
  viewInfo.viewType         = GPU_TEXTURE_VIEW_2D;
  viewInfo.format           = GPU_FORMAT_R32_UINT;
  viewInfo.mipLevelCount    = SA_GRID_MIPS;
  viewInfo.arrayLayerCount  = 1u;

  if ((result = GPUCreateTextureView(t->grid, &viewInfo, &t->gridView)) != GPU_OK)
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

  for (i = 0u; i < SA_SAMPLERS; i++) {
    samplerInfo.desc.addressU = samplerInfo.desc.addressV = samplerInfo.desc.addressW = sa_modes[i];
    samplerInfo.chain.pNext   = i == 1u ? &lod.chain : NULL;

    if ((result = GPUCreateSampler(t->device, &samplerInfo, false, &t->samplers[i])) != GPU_OK)
      return result;
  }

  return GPU_OK;
}

/* the group's layout by hand: the texture, the array, the sampler past it, the samplers marked integerSamples;
   immutable, the array holds the first element's sampler in each element */
static GPUResult
sa_user_layout(SATest *t, GPUBindGroupLayout **outGroup, GPUPipelineLayout **outPipeline) {
  const GPUBindGroupLayoutEntry *reflected;
  GPUBindGroupLayoutCreateInfo   groupInfo    = {0};
  GPUPipelineLayoutCreateInfo    pipelineInfo = {0};
  GPUBindGroupLayoutEntry        entries[3];
  uint32_t                       count, i, j;
  GPUResult                      result;

  *outGroup    = NULL;
  *outPipeline = NULL;
  reflected    = GPUGetBindGroupLayoutEntries(t->layout->bindGroupLayouts[0], &count);

  memset(entries, 0, sizeof(entries));

  for (i = 0u; i < 3u; i++) {
    entries[i].binding    = i;
    entries[i].visibility = GPU_SHADER_STAGE_FRAGMENT_BIT;
    entries[i].arrayCount = i == 1u ? 2u : 1u;

    if (i == 0u) {
      entries[i].bindingType               = GPU_BINDING_SAMPLED_TEXTURE;
      entries[i].sampledTexture.viewType   = GPU_TEXTURE_VIEW_2D;
      entries[i].sampledTexture.sampleType = GPU_TEXTURE_SAMPLE_TYPE_UINT;
      continue;
    }

    entries[i].bindingType            = GPU_BINDING_SAMPLER;
    entries[i].sampler.integerSamples = true;
    entries[i].immutableSampler       = t->immutable && i == 1u;

    if (entries[i].immutableSampler) {
      entries[i].immutableSamplerDesc.minFilter = GPU_FILTER_NEAREST;
      entries[i].immutableSamplerDesc.magFilter = GPU_FILTER_NEAREST;
      entries[i].immutableSamplerDesc.mipFilter = GPU_MIP_FILTER_NEAREST;
      entries[i].immutableSamplerDesc.addressU  = sa_modes[0];
      entries[i].immutableSamplerDesc.addressV  = sa_modes[0];
      entries[i].immutableSamplerDesc.addressW  = sa_modes[0];
    }

    for (j = 0u; reflected && j < count; j++) {
      if (reflected[j].bindingType == GPU_BINDING_SAMPLER && reflected[j].binding == i)
        entries[i].sampler.type = reflected[j].sampler.type;
    }
  }

  groupInfo.chain.sType             = GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO;
  groupInfo.chain.structSize        = sizeof(groupInfo);
  groupInfo.pEntries                = entries;
  groupInfo.entryCount              = GPU_ARRAY_LEN(entries);
  pipelineInfo.chain.sType          = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipelineInfo.chain.structSize     = sizeof(pipelineInfo);
  pipelineInfo.bindGroupLayoutCount = 1u;

  if ((result = GPUCreateBindGroupLayout(t->device, &groupInfo, outGroup)) != GPU_OK)
    return result;

  pipelineInfo.ppBindGroupLayouts = outGroup;

  return GPUCreatePipelineLayout(t->device, &pipelineInfo, outPipeline);
}

/* the entry drawn once, every pixel's four samples what sa_want gives */
static void
sa_render(SATest *t, GPUBindGroupLayout *groupLayout, GPUPipelineLayout *pipelineLayout) {
  GPURenderPipelineCreateInfo  info        = {0};
  GPUColorTargetState          target      = {0};
  GPUTextureCreateInfo         textureInfo = {0};
  GPUTextureViewCreateInfo     viewInfo    = {0};
  GPUBufferCreateInfo          bufferInfo  = {0};
  GPUBindGroupCreateInfo       groupInfo   = {0};
  GPUBindGroupEntry            entries[4];
  GPURenderPassColorAttachment color       = {0};
  GPURenderPassCreateInfo      passInfo    = {0};
  GPUTextureBarrier            barrier     = {0};
  GPUBarrierBatch              batch       = {0};
  GPUBufferTextureCopyRegion   copy        = {0};
  GPURenderPipeline           *pipeline    = NULL;
  GPUTexture                  *texture     = NULL;
  GPUTextureView              *view        = NULL;
  GPUBuffer                   *readback    = NULL;
  GPUBindGroup                *group       = NULL;
  GPUCommandBuffer            *command     = NULL;
  GPURenderPassEncoder        *pass;
  GPUTransferPassEncoder      *transfer;
  uint32_t                     pixels[SA_ROW_BYTES / 4u * SA_TARGET];
  uint32_t                     x, y, k, n, s, got, wanted, wrong;
  GPUResult                    result;

  memset(entries, 0, sizeof(entries));
  entries[0].binding     = 0u;
  entries[0].bindingType = GPU_BINDING_SAMPLED_TEXTURE;
  entries[0].textureView = t->gridView;

  /* the array's two, the one past it; an immutable array's none */
  for (k = 1u, n = 1u; k < 4u; k++) {
    if (t->immutable && k < 3u)
      continue;

    entries[n].binding     = k < 3u ? 1u : 2u;
    entries[n].arrayIndex  = k == 2u ? 1u : 0u;
    entries[n].bindingType = GPU_BINDING_SAMPLER;
    entries[n].sampler     = t->samplers[k - 1u];
    n++;
  }

  groupInfo.chain.sType        = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize   = sizeof(groupInfo);
  groupInfo.layout             = groupLayout;
  groupInfo.pEntries           = entries;
  groupInfo.entryCount         = n;
  target.format                = GPU_FORMAT_RGBA32_UINT;
  target.blend.writeMask       = GPU_COLOR_WRITE_ALL;
  info.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PIPELINE_CREATE_INFO;
  info.chain.structSize        = sizeof(info);
  info.label                   = "arrays_fs";
  info.library                 = t->library;
  info.layout                  = pipelineLayout;
  info.vertexEntry             = "arrays_vs";
  info.fragmentEntry           = "arrays_fs";
  info.pColorTargets           = &target;
  info.colorTargetCount        = 1u;
  info.primitiveTopology       = GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.cullMode                = GPU_CULL_MODE_NONE;
  info.multisample.sampleCount = 1u;
  info.multisample.sampleMask  = UINT32_MAX;
  textureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize = sizeof(textureInfo);
  textureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format           = GPU_FORMAT_RGBA32_UINT;
  textureInfo.width            = SA_TARGET;
  textureInfo.height           = SA_TARGET;
  textureInfo.depthOrLayers    = 1u;
  textureInfo.mipLevelCount    = 1u;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_COLOR_TARGET | GPU_TEXTURE_USAGE_COPY_SRC;
  viewInfo.chain.sType         = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize    = sizeof(viewInfo);
  viewInfo.viewType            = GPU_TEXTURE_VIEW_2D;
  viewInfo.format              = GPU_FORMAT_RGBA32_UINT;
  viewInfo.mipLevelCount       = 1u;
  viewInfo.arrayLayerCount     = 1u;
  bufferInfo.chain.sType       = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize  = sizeof(bufferInfo);
  bufferInfo.sizeBytes         = sizeof(pixels);
  bufferInfo.usage             = GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_COPY_SRC;

  if ((result = GPUCreateBindGroup(t->device, &groupInfo, &group)) != GPU_OK
      || (result = GPUCreateRenderPipeline(t->device, &info, &pipeline)) != GPU_OK
      || (result = GPUCreateTexture(t->device, &textureInfo, &texture)) != GPU_OK
      || (result = GPUCreateTextureView(texture, &viewInfo, &view)) != GPU_OK
      || (result = GPUCreateBuffer(t->device, &bufferInfo, &readback)) != GPU_OK) {
    fprintf(stderr, "integer sampler arrays on %s: %s layout setup gave %d\n", t->backend, t->round, (int)result);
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
  copy.bytesPerRow              = SA_ROW_BYTES;
  copy.rowsPerImage             = SA_TARGET;
  copy.texture.width            = SA_TARGET;
  copy.texture.height           = SA_TARGET;
  copy.texture.depth            = 1u;
  copy.texture.layerCount       = 1u;

  if ((result = GPUAcquireCommandBuffer(t->queue, info.label, &command)) != GPU_OK
      || !(pass = GPUBeginRenderPass(command, &passInfo))) {
    if (result == GPU_OK)
      GPUDiscardCommandBuffer(command);
    t->failures++;
    goto cleanup;
  }

  GPUBindRenderPipeline(pass, pipeline);
  GPUBindRenderGroup(pass, 0u, group, 0u, NULL);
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

  if ((result = sa_submit(t, command)) != GPU_OK
      || (result = GPUQueueReadBuffer(t->queue, readback, 0u, pixels, sizeof(pixels))) != GPU_OK) {
    fprintf(stderr, "integer sampler arrays on %s: %s layout run gave %d\n", t->backend, t->round, (int)result);
    t->failures++;
    goto cleanup;
  }

  for (y = 0u, wrong = 0u; y < SA_TARGET; y++) {
    for (x = 0u; x < SA_TARGET; x++) {
      for (k = 0u; k < 4u; k++) {
        s      = t->immutable && k != 2u ? 0u : k < 3u ? k : x & 1u;
        got    = pixels[y * (SA_ROW_BYTES / 4u) + x * 4u + k];
        wanted = sa_want(x, y, s);

        if (got != wanted && wrong++ < 6u)
          fprintf(stderr, "integer sampler arrays on %s: %s layout, sample %u at (%u, %u) gave 0x%x, not 0x%x\n",
                  t->backend, t->round, k, x, y, got, wanted);
      }
    }
  }

  t->failures += wrong;

cleanup:
  GPUDestroyBuffer(readback);
  GPUDestroyTextureView(view);
  GPUDestroyTexture(texture);
  GPUDestroyRenderPipeline(pipeline);
  GPUDestroyBindGroup(group);
}

int
main(int argc, char **argv) {
  static const GPUFeature features[] = {GPU_FEATURE_DESCRIPTOR_INDEXING};
  GPUInstanceCreateInfo   instanceInfo = {0};
  GPUDeviceCreateInfo     deviceInfo   = {0};
  SATest                  t            = {0};
  GPUInstance            *instance     = NULL;
  GPUAdapter             *adapter      = NULL;
  GPUBindGroupLayout     *userGroup[2]    = {NULL, NULL};
  GPUPipelineLayout      *userPipeline[2] = {NULL, NULL};
  void                   *bytecode     = NULL;
  uint64_t                size;
  uint32_t                i;
  GPUResult               result;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <integer_sampler_arrays.us>\n", argv[0]);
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
    puts("integer sampler arrays: no adapter");
    return 77;
  }

  if (!GPUIsFeatureSupported(adapter, GPU_FEATURE_DESCRIPTOR_INDEXING)) {
    printf("integer sampler arrays on %s: no descriptor indexing, skipped\n", t.backend);
    GPUDestroyInstance(instance);
    return 77;
  }

  if (!(bytecode = gpu_test_read_file(argv[2], &size))) {
    fprintf(stderr, "integer sampler arrays: %s unreadable\n", argv[2]);
    GPUDestroyInstance(instance);
    return 1;
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = features;
  deviceInfo.required.featureCount = GPU_ARRAY_LEN(features);

  if (gpu_test_create_device(adapter, &deviceInfo, &t.device) != GPU_OK || !t.device) {
    fprintf(stderr, "integer sampler arrays on %s: no device\n", t.backend);
    free(bytecode);
    GPUDestroyInstance(instance);
    return 1;
  }

  GPUSetDeviceErrorCallback(t.device, sa_error, &t);
  t.queue = GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);
  result  = GPUCreateShaderLibraryFromUSL(t.device, bytecode, size, &t.library);

  if (result != GPU_OK || !t.library
      || GPUCreateShaderLayout(t.device, t.library, &t.layout) != GPU_OK || t.layout->bindGroupLayoutCount != 1u
      || (result = sa_resources(&t)) != GPU_OK) {
    fprintf(stderr, "integer sampler arrays on %s: library, layout or resources gave %d\n", t.backend, (int)result);
    t.failures++;
    goto cleanup;
  }

  /* the layout the shaders give, then one by hand: the same pixels; then one by hand holding the array */
  t.round = "reflected";
  sa_render(&t, t.layout->bindGroupLayouts[0], t.layout->pipelineLayout);

  for (i = 0u; i < 2u; i++) {
    t.round     = i ? "immutable" : "user";
    t.immutable = i == 1u;

    if ((result = sa_user_layout(&t, &userGroup[i], &userPipeline[i])) != GPU_OK) {
      fprintf(stderr, "integer sampler arrays on %s: a layout by hand (%s) gave %d\n", t.backend, t.round,
              (int)result);
      t.failures++;
    } else {
      sa_render(&t, userGroup[i], userPipeline[i]);
    }
  }

cleanup:
  printf("integer sampler arrays on %s: %s\n", t.backend, t.failures ? "fail" : "pass");
  for (i = 0u; i < SA_SAMPLERS; i++)
    GPUDestroySampler(t.samplers[i]);
  GPUDestroyTextureView(t.gridView);
  GPUDestroyTexture(t.grid);
  for (i = 0u; i < 2u; i++) {
    GPUDestroyPipelineLayout(userPipeline[i]);
    GPUDestroyBindGroupLayout(userGroup[i]);
  }
  GPUDestroyShaderLayout(t.layout);
  GPUDestroyShaderLibrary(t.library);
  GPUDestroyDevice(t.device);
  free(bytecode);
  GPUDestroyInstance(instance);
  return t.failures ? 1 : 0;
}
