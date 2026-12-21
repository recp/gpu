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

/* samplers a group's layout holds (immutable), per pixel: a draw and a
 * dispatch read a texture through them with no sampler given in the group,
 * every element of an array of them, and get the texels their filters and
 * address modes give, not those of a sampler a backend falls back to */

#include "test.h"

#include <math.h>

enum {
  IM_TARGET    = 8,
  IM_ROW_BYTES = 256,
  IM_TEXELS    = IM_TARGET * IM_TARGET
};

typedef struct IMTest {
  const char         *backend;
  GPUDevice          *device;
  GPUQueue           *queue;
  GPUShaderLibrary   *library;
  GPUShaderLayout    *reflected;
  GPUBindGroupLayout *groupLayout;
  GPUPipelineLayout  *pipelineLayout;
  GPUTexture         *texture;
  GPUTextureView     *view;
  GPUBuffer          *texels;
  GPUBindGroup       *group;
  uint32_t            failures;
} IMTest;

static void
im_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  IMTest *t = userData;

  (void)device;

  t->failures++;
  fprintf(stderr, "immutable samplers on %s: device error: %s\n", t->backend,
          error && error->message ? error->message : "?");
}

/* the 2x2 texture's red along a row (its column) or green down a column (its row): 0 or 1 */
static double
im_texel(int32_t i) {
  return (double)(((i % 2) + 2) % 2);
}

/* at pixel or invocation i: u = (i + 1/2) / 4 - 7/16, linear filtering that repeats */
static double
im_repeating(uint32_t i) {
  double s, f, k;

  s = ((double)i + 0.5) * 0.25 - 0.4375;
  s = s * 2.0 - 0.5;
  k = floor(s);
  f = s - k;

  return im_texel((int32_t)k) * (1.0 - f) + im_texel((int32_t)k + 1) * f;
}

/* nearest filtering that mirrors */
static double
im_mirroring(uint32_t i) {
  int32_t k, m;

  k = (int32_t)floor((((double)i + 0.5) * 0.25 - 0.4375) * 2.0);
  m = ((k % 4) + 4) % 4;

  return im_texel(m < 2 ? m : 3 - m);
}

static void
im_want(uint32_t x, uint32_t y, double want[4]) {
  want[0] = im_repeating(x);
  want[1] = im_repeating(y);
  want[2] = im_mirroring(x);
  want[3] = im_mirroring(y);
}

/* filtered channels within the two units of the last place a filter's weights may round by; the nearest ones exact */
static bool
im_close(const double got[4], const double want[4]) {
  return fabs(got[0] - want[0]) <= 2.0 / 255.0 && fabs(got[1] - want[1]) <= 2.0 / 255.0
         && fabs(got[2] - want[2]) <= 0.5 / 255.0 && fabs(got[3] - want[3]) <= 0.5 / 255.0;
}

static GPUResult
im_submit(IMTest *t, GPUCommandBuffer *command) {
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

/* the group's layout: the shaders', its samplers held by it, linear filtering that repeats (the array) and nearest
 * filtering that mirrors; the group gives the texture and the buffer alone */
static GPUResult
im_layout(IMTest *t) {
  GPUBindGroupLayoutCreateInfo   groupInfo    = {0};
  GPUPipelineLayoutCreateInfo    pipelineInfo = {0};
  GPUBindGroupCreateInfo         bindInfo     = {0};
  GPUBindGroupEntry              bind[2];
  GPUBindGroupLayoutEntry        entries[8];
  const GPUBindGroupLayoutEntry *reflected, *held;
  uint32_t                       count, samplers, i;
  GPUResult                      result;

  if (!(reflected = GPUGetBindGroupLayoutEntries(t->reflected->bindGroupLayouts[0], &count)) || count != 4u) {
    fprintf(stderr, "immutable samplers on %s: the shaders' group has %u entries, not 4\n", t->backend, count);
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  memcpy(entries, reflected, count * sizeof(*entries));

  for (i = 0u, samplers = 0u; i < count; i++) {
    GPUSamplerDesc *desc = &entries[i].immutableSamplerDesc;

    if (entries[i].bindingType != GPU_BINDING_SAMPLER)
      continue;

    samplers++;
    entries[i].immutableSampler = true;
    entries[i].sampler.type     = GPU_SAMPLER_BINDING_FILTERING;
    memset(desc, 0, sizeof(*desc));

    if (entries[i].arrayCount == 2u) {
      desc->minFilter = desc->magFilter = GPU_FILTER_LINEAR;
      desc->addressU = desc->addressV = desc->addressW = GPU_ADDRESS_MODE_REPEAT;
    } else {
      desc->minFilter = desc->magFilter = GPU_FILTER_NEAREST;
      desc->addressU = desc->addressV = desc->addressW = GPU_ADDRESS_MODE_MIRRORED_REPEAT;
    }

    desc->mipFilter = GPU_MIP_FILTER_NEAREST;
  }

  if (samplers != 2u) {
    fprintf(stderr, "immutable samplers on %s: the shaders' group has %u samplers, not 2\n", t->backend, samplers);
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  groupInfo.chain.sType             = GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO;
  groupInfo.chain.structSize        = sizeof(groupInfo);
  groupInfo.pEntries                = entries;
  groupInfo.entryCount              = count;
  pipelineInfo.chain.sType          = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipelineInfo.chain.structSize     = sizeof(pipelineInfo);
  pipelineInfo.bindGroupLayoutCount = 1u;

  if ((result = GPUCreateBindGroupLayout(t->device, &groupInfo, &t->groupLayout)) != GPU_OK)
    return result;

  /* the layout lists its samplers as given */
  held = GPUGetBindGroupLayoutEntries(t->groupLayout, &count);

  for (i = 0u, samplers = 0u; held && i < count; i++)
    samplers += held[i].bindingType == GPU_BINDING_SAMPLER && held[i].immutableSampler;

  if (count != 4u || samplers != 2u) {
    fprintf(stderr, "immutable samplers on %s: the layout lists %u entries, %u samplers it holds\n", t->backend,
            count, samplers);
    t->failures++;
  }

  pipelineInfo.ppBindGroupLayouts = &t->groupLayout;

  if ((result = GPUCreatePipelineLayout(t->device, &pipelineInfo, &t->pipelineLayout)) != GPU_OK)
    return result;

  memset(bind, 0, sizeof(bind));

  for (i = 0u, count = 0u; i < 4u; i++) {
    if (entries[i].bindingType == GPU_BINDING_SAMPLED_TEXTURE) {
      bind[count].binding     = entries[i].binding;
      bind[count].bindingType = GPU_BINDING_SAMPLED_TEXTURE;
      bind[count].textureView = t->view;
      count++;
    } else if (entries[i].bindingType == GPU_BINDING_STORAGE_BUFFER) {
      bind[count].binding       = entries[i].binding;
      bind[count].bindingType   = GPU_BINDING_STORAGE_BUFFER;
      bind[count].buffer.buffer = t->texels;
      bind[count].buffer.size   = IM_TEXELS * 16u;
      count++;
    }
  }

  bindInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  bindInfo.chain.structSize = sizeof(bindInfo);
  bindInfo.layout           = t->groupLayout;
  bindInfo.pEntries         = bind;
  bindInfo.entryCount       = count;

  return GPUCreateBindGroup(t->device, &bindInfo, &t->group);
}

/* the 2x2 texture, red its column and green its row; the buffer the dispatch writes */
static GPUResult
im_resources(IMTest *t) {
  static const uint8_t     texels[16] = {0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 255, 255, 0, 255};
  GPUTextureCreateInfo     textureInfo = {0};
  GPUTextureViewCreateInfo viewInfo    = {0};
  GPUTextureWriteRegion    region      = {0};
  GPUBufferCreateInfo      bufferInfo  = {0};
  GPUResult                result;

  textureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize = sizeof(textureInfo);
  textureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format           = GPU_FORMAT_RGBA8_UNORM;
  textureInfo.width            = 2u;
  textureInfo.height           = 2u;
  textureInfo.depthOrLayers    = 1u;
  textureInfo.mipLevelCount    = 1u;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_COPY_DST;
  region.width                 = 2u;
  region.height                = 2u;
  region.depth                 = 1u;
  region.layerCount            = 1u;
  region.bytesPerRow           = 8u;
  region.rowsPerImage          = 2u;
  viewInfo.chain.sType         = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize    = sizeof(viewInfo);
  viewInfo.viewType            = GPU_TEXTURE_VIEW_2D;
  viewInfo.format              = GPU_FORMAT_RGBA8_UNORM;
  viewInfo.mipLevelCount       = 1u;
  viewInfo.arrayLayerCount     = 1u;
  bufferInfo.chain.sType       = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize  = sizeof(bufferInfo);
  bufferInfo.sizeBytes         = IM_TEXELS * 16u;
  bufferInfo.usage             = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC;

  if ((result = GPUCreateTexture(t->device, &textureInfo, &t->texture)) != GPU_OK
      || (result = GPUQueueWriteTexture(t->queue, t->texture, &region, texels, sizeof(texels))) != GPU_OK
      || (result = GPUCreateTextureView(t->texture, &viewInfo, &t->view)) != GPU_OK)
    return result;

  return GPUCreateBuffer(t->device, &bufferInfo, &t->texels);
}

static void
im_check(IMTest *t, const char *what, uint32_t x, uint32_t y, const double got[4], uint32_t *wrong) {
  double want[4];

  im_want(x, y, want);

  if (!im_close(got, want) && (*wrong)++ < 4u)
    fprintf(stderr,
            "immutable samplers on %s: %s at (%u, %u) gave (%.4f %.4f %.4f %.4f), not (%.4f %.4f %.4f %.4f)\n",
            t->backend, what, x, y, got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
}

/* the draw: every pixel of an 8x8 target */
static void
im_draw(IMTest *t) {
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
  uint8_t                      pixels[IM_ROW_BYTES * IM_TARGET];
  double                       got[4];
  uint32_t                     x, y, c, wrong;
  GPUResult                    result;

  target.format                = GPU_FORMAT_RGBA8_UNORM;
  target.blend.writeMask       = GPU_COLOR_WRITE_ALL;
  info.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PIPELINE_CREATE_INFO;
  info.chain.structSize        = sizeof(info);
  info.label                   = "immutable_fs";
  info.library                 = t->library;
  info.layout                  = t->pipelineLayout;
  info.vertexEntry             = "immutable_vs";
  info.fragmentEntry           = "immutable_fs";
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
  textureInfo.width            = IM_TARGET;
  textureInfo.height           = IM_TARGET;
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
      || (result = GPUCreateBuffer(t->device, &bufferInfo, &readback)) != GPU_OK) {
    fprintf(stderr, "immutable samplers on %s: the draw's setup gave %d\n", t->backend, (int)result);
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
  copy.bytesPerRow              = IM_ROW_BYTES;
  copy.rowsPerImage             = IM_TARGET;
  copy.texture.width            = IM_TARGET;
  copy.texture.height           = IM_TARGET;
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
  GPUBindRenderGroup(pass, 0u, t->group, 0u, NULL);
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

  if ((result = im_submit(t, command)) != GPU_OK
      || (result = GPUQueueReadBuffer(t->queue, readback, 0u, pixels, sizeof(pixels))) != GPU_OK) {
    fprintf(stderr, "immutable samplers on %s: the draw gave %d\n", t->backend, (int)result);
    t->failures++;
    goto cleanup;
  }

  for (y = 0u, wrong = 0u; y < IM_TARGET; y++) {
    for (x = 0u; x < IM_TARGET; x++) {
      for (c = 0u; c < 4u; c++)
        got[c] = pixels[y * IM_ROW_BYTES + x * 4u + c] / 255.0;

      im_check(t, "draw", x, y, got, &wrong);
    }
  }

  t->failures += wrong;

cleanup:
  GPUDestroyBuffer(readback);
  GPUDestroyTextureView(view);
  GPUDestroyTexture(texture);
  GPUDestroyRenderPipeline(pipeline);
}

/* the dispatch: 8x8 invocations, each writing what it reads */
static void
im_dispatch(IMTest *t) {
  GPUComputePipelineCreateInfo info     = {0};
  GPUComputePipeline          *pipeline = NULL;
  GPUCommandBuffer            *command  = NULL;
  GPUComputePassEncoder       *pass;
  float                        texels[IM_TEXELS * 4u];
  double                       got[4];
  uint32_t                     x, y, c, wrong;
  GPUResult                    result;

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.label            = "immutable_cs";
  info.layout           = t->pipelineLayout;
  info.library          = t->library;
  info.entryPoint       = "immutable_cs";

  if ((result = GPUCreateComputePipeline(t->device, &info, &pipeline)) != GPU_OK
      || (result = GPUAcquireCommandBuffer(t->queue, info.label, &command)) != GPU_OK) {
    fprintf(stderr, "immutable samplers on %s: the dispatch's setup gave %d\n", t->backend, (int)result);
    t->failures++;
    goto cleanup;
  }

  if (!(pass = GPUBeginComputePass(command, info.label))) {
    GPUDiscardCommandBuffer(command);
    t->failures++;
    goto cleanup;
  }

  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 0u, t->group, 0u, NULL);
  GPUDispatch(pass, 1u, 1u, 1u);
  GPUEndComputePass(pass);

  if ((result = im_submit(t, command)) != GPU_OK
      || (result = GPUQueueReadBuffer(t->queue, t->texels, 0u, texels, sizeof(texels))) != GPU_OK) {
    fprintf(stderr, "immutable samplers on %s: the dispatch gave %d\n", t->backend, (int)result);
    t->failures++;
    goto cleanup;
  }

  for (y = 0u, wrong = 0u; y < IM_TARGET; y++) {
    for (x = 0u; x < IM_TARGET; x++) {
      for (c = 0u; c < 4u; c++)
        got[c] = texels[(y * IM_TARGET + x) * 4u + c];

      im_check(t, "dispatch", x, y, got, &wrong);
    }
  }

  t->failures += wrong;

cleanup:
  GPUDestroyComputePipeline(pipeline);
}

int
main(int argc, char **argv) {
  GPUInstanceCreateInfo instanceInfo = {0};
  GPUDeviceCreateInfo   deviceInfo   = {0};
  IMTest                t            = {0};
  GPUInstance          *instance     = NULL;
  GPUAdapter           *adapter      = NULL;
  void                 *bytecode     = NULL;
  uint64_t              size;
  GPUResult             result;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <immutable_samplers.us>\n", argv[0]);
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
    puts("immutable samplers: no adapter");
    return 77;
  }

  if (!(bytecode = gpu_test_read_file(argv[2], &size))) {
    fprintf(stderr, "immutable samplers: %s unreadable\n", argv[2]);
    GPUDestroyInstance(instance);
    return 1;
  }

  deviceInfo.chain.sType      = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize = sizeof(deviceInfo);

  if (gpu_test_create_device(adapter, &deviceInfo, &t.device) != GPU_OK || !t.device) {
    fprintf(stderr, "immutable samplers on %s: no device\n", t.backend);
    free(bytecode);
    GPUDestroyInstance(instance);
    return 1;
  }

  GPUSetDeviceErrorCallback(t.device, im_error, &t);
  t.queue = GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);
  result  = GPUCreateShaderLibraryFromUSL(t.device, bytecode, size, &t.library);

  if (result != GPU_OK || !t.library
      || (result = GPUCreateShaderLayout(t.device, t.library, &t.reflected)) != GPU_OK
      || t.reflected->bindGroupLayoutCount != 1u || (result = im_resources(&t)) != GPU_OK
      || (result = im_layout(&t)) != GPU_OK) {
    fprintf(stderr, "immutable samplers on %s: library, layout or resources gave %d\n", t.backend, (int)result);
    t.failures++;
    goto cleanup;
  }

  im_draw(&t);
  im_dispatch(&t);

cleanup:
  printf("immutable samplers on %s: %s\n", t.backend, t.failures ? "fail" : "pass");
  GPUDestroyBindGroup(t.group);
  GPUDestroyBuffer(t.texels);
  GPUDestroyTextureView(t.view);
  GPUDestroyTexture(t.texture);
  GPUDestroyPipelineLayout(t.pipelineLayout);
  GPUDestroyBindGroupLayout(t.groupLayout);
  GPUDestroyShaderLayout(t.reflected);
  GPUDestroyShaderLibrary(t.library);
  GPUDestroyDevice(t.device);
  free(bytecode);
  GPUDestroyInstance(instance);
  return t.failures ? 1 : 0;
}
