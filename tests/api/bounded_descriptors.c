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
 * mip a fragment's derivatives pick with its texture, cube or array of
 * layers changing inside a quad */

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
  BD_THREADS    = 64,
  BD_SLOTS      = 32,
  BD_ROW_BYTES  = 256,
  BD_TARGET     = 8,
  BD_ENTRIES    = BD_TEXTURES + BD_SAMPLERS + BD_TEXTURES + 1 + BD_CUBES + BD_ARRAYS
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
  GPUSampler       *samplers[BD_SAMPLERS];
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
 * derivatives pick, 2 in every pixel */
static void
bd_render(BDTest *t, const char *entry, uint32_t elements) {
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
      if (got != bd_color(x % elements, 2u))
        bd_fail(t, entry, y * BD_TARGET + x, got, bd_color(x % elements, 2u));
    }
  }

cleanup:
  GPUDestroyBuffer(readback);
  GPUDestroyTextureView(view);
  GPUDestroyTexture(texture);
  GPUDestroyRenderPipeline(pipeline);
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
  bd_render(&t, "bounded_fs", BD_TEXTURES);
  bd_render(&t, "bounded_cube_fs", BD_CUBES);
  bd_render(&t, "bounded_layers_fs", BD_ARRAYS * BD_LAYERS);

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
  for (i = 0u; i < BD_SAMPLERS; i++)
    GPUDestroySampler(t.samplers[i]);
  GPUDestroyShaderLayout(t.layout);
  GPUDestroyShaderLibrary(t.library);
  GPUDestroyDevice(t.device);
  free(bytecode);
  GPUDestroyInstance(instance);
  return t.failures ? 1 : 0;
}
