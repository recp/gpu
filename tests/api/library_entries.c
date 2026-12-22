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

/* a library of 74 entries, more than one 64-bit word has bits: each of its 70
 * kernels' pipelines is made and those on either side of the 64th run; the
 * kernel past them with a sampler of its own runs with it; the tile kernel
 * past them is refused where tile shaders aren't enabled, the render pipeline
 * of the vertex and fragment past them is made, and a name it hasn't fails.
 * then a library of 130 kernels whose resources, builtins, static samplers and
 * sampled pairs pass the sizes fixed tables had (256, 128, 256 and 256): each
 * pipeline is made and those beside the old ends run, through both samplers */

#include "test.h"

enum {
  LE_LANES   = 64,
  LE_KERNELS = 70,
  LE_TABLES  = 130, /* library_tables.usl's kernels (tests/api/CMakeLists.txt) */
  LE_TEXEL   = 51 /* the texture's red, read back as texel * 255 */
};

typedef struct LETest {
  const char       *backend;
  GPUDevice        *device;
  GPUQueue         *queue;
  GPUShaderLibrary *library;
  GPUShaderLayout  *layout;
  GPUBuffer        *buffer;
  GPUBindGroup     *outputs;
  GPUTexture       *texture;
  GPUTextureView   *view;
  GPUBindGroup     *image;
  uint32_t          failures;
} LETest;

static void
le_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  LETest *t = userData;

  /* a refused or unknown entry's pipeline is reported too; the test checks those by result */
  (void)device;
  if (error && (error->result == GPU_ERROR_UNSUPPORTED || error->result == GPU_ERROR_INVALID_ARGUMENT))
    return;

  t->failures++;
  fprintf(stderr, "library entries on %s: device error: %s\n", t->backend, error && error->message ? error->message : "?");
}

static void
le_expect(LETest *t, const char *what, GPUResult got, bool ok) {
  if (!ok) {
    fprintf(stderr, "library entries on %s: %s gave %d\n", t->backend, what, (int)got);
    t->failures++;
  }
}

static GPUResult
le_compute(LETest *t, const char *entry, GPUComputePipeline **pipeline) {
  GPUComputePipelineCreateInfo info = {0};

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = t->layout->pipelineLayout;
  info.library          = t->library;
  info.entryPoint       = entry;
  info.label            = entry;
  return GPUCreateComputePipeline(t->device, &info, pipeline);
}

static GPUResult
le_render(LETest *t, GPURenderPipeline **pipeline) {
  GPURenderPipelineCreateInfo info   = {0};
  GPUColorTargetState         target = {0};

  target.format                = GPU_FORMAT_RGBA8_UNORM;
  target.blend.writeMask       = GPU_COLOR_WRITE_ALL;
  info.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PIPELINE_CREATE_INFO;
  info.chain.structSize        = sizeof(info);
  info.label                   = "many_vs";
  info.library                 = t->library;
  info.layout                  = t->layout->pipelineLayout;
  info.vertexEntry             = "many_vs";
  info.fragmentEntry           = "many_fs";
  info.pColorTargets           = &target;
  info.colorTargetCount        = 1u;
  info.primitiveTopology       = GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.cullMode                = GPU_CULL_MODE_NONE;
  info.multisample.sampleCount = 1u;
  info.multisample.sampleMask  = UINT32_MAX;
  return GPUCreateRenderPipeline(t->device, &info, pipeline);
}

/* the output buffer in group 0 and a 1x1 texture in group 1 */
static bool
le_resources(LETest *t) {
  static const uint8_t     texel[4]    = {LE_TEXEL, 0u, 0u, 255u};
  GPUBufferCreateInfo      bufferInfo  = {0};
  GPUTextureCreateInfo     textureInfo = {0};
  GPUTextureViewCreateInfo viewInfo    = {0};
  GPUTextureWriteRegion    region      = {0};
  GPUBindGroupCreateInfo   groupInfo   = {0};
  GPUBindGroupEntry        entry       = {0};

  bufferInfo.chain.sType       = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize  = sizeof(bufferInfo);
  bufferInfo.sizeBytes         = LE_LANES * sizeof(float);
  bufferInfo.usage             = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
  textureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize = sizeof(textureInfo);
  textureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format           = GPU_FORMAT_RGBA8_UNORM;
  textureInfo.width            = 1u;
  textureInfo.height           = 1u;
  textureInfo.depthOrLayers    = 1u;
  textureInfo.mipLevelCount    = 1u;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_COPY_DST;
  region.width                 = 1u;
  region.height                = 1u;
  region.depth                 = 1u;
  region.layerCount            = 1u;
  region.bytesPerRow           = 4u;
  region.rowsPerImage          = 1u;
  viewInfo.chain.sType         = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize    = sizeof(viewInfo);
  viewInfo.viewType            = GPU_TEXTURE_VIEW_2D;
  viewInfo.format              = GPU_FORMAT_RGBA8_UNORM;
  viewInfo.mipLevelCount       = 1u;
  viewInfo.arrayLayerCount     = 1u;

  if (GPUCreateBuffer(t->device, &bufferInfo, &t->buffer) != GPU_OK
      || GPUCreateTexture(t->device, &textureInfo, &t->texture) != GPU_OK
      || GPUQueueWriteTexture(t->queue, t->texture, &region, texel, sizeof(texel)) != GPU_OK
      || GPUCreateTextureView(t->texture, &viewInfo, &t->view) != GPU_OK)
    return false;

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.pEntries         = &entry;
  groupInfo.entryCount       = 1u;
  groupInfo.layout           = t->layout->bindGroupLayouts[0];
  entry.binding              = 0u;
  entry.bindingType          = GPU_BINDING_STORAGE_BUFFER;
  entry.buffer.buffer        = t->buffer;
  entry.buffer.size          = bufferInfo.sizeBytes;

  if (GPUCreateBindGroup(t->device, &groupInfo, &t->outputs) != GPU_OK)
    return false;

  memset(&entry, 0, sizeof(entry));
  groupInfo.layout  = t->layout->bindGroupLayouts[1];
  entry.binding     = 0u;
  entry.bindingType = GPU_BINDING_SAMPLED_TEXTURE;
  entry.textureView = t->view;

  return GPUCreateBindGroup(t->device, &groupInfo, &t->image) == GPU_OK;
}

/* one kernel on 64 lanes: lane i writes i * 3 + base, or the texel * 255 + i with the texture */
static bool
le_run(LETest *t, const char *what, GPUComputePipeline *pipeline, bool sampled, bool image, uint32_t base) {
  GPUQueueSubmitInfo     submit  = {0};
  GPUCommandBuffer      *command = NULL;
  GPUComputePassEncoder *pass;
  GPUFence              *fence   = NULL;
  float                  words[LE_LANES], want;
  uint32_t               i;
  bool                   ok      = false;

  memset(words, 0xA5, sizeof(words));

  if (GPUQueueWriteBuffer(t->queue, t->buffer, 0u, words, sizeof(words)) != GPU_OK
      || GPUAcquireCommandBuffer(t->queue, "library-entries", &command) != GPU_OK
      || !(pass = GPUBeginComputePass(command, "library-entries"))) {
    fprintf(stderr, "library entries on %s: %s setup failed\n", t->backend, what);
    goto cleanup;
  }

  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 0u, t->outputs, 0u, NULL);

  if (sampled || image)
    GPUBindComputeGroup(pass, 1u, t->image, 0u, NULL);

  GPUDispatch(pass, 1u, 1u, 1u);
  GPUEndComputePass(pass);

  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;

  if (GPUCreateFence(t->device, NULL, &fence) != GPU_OK || !(submit.fence = fence)
      || GPUQueueSubmit(t->queue, &submit) != GPU_OK) {
    fprintf(stderr, "library entries on %s: %s submit failed\n", t->backend, what);
    goto cleanup;
  }

  command = NULL;

  if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK
      || GPUQueueReadBuffer(t->queue, t->buffer, 0u, words, sizeof(words)) != GPU_OK) {
    fprintf(stderr, "library entries on %s: %s readback failed\n", t->backend, what);
    goto cleanup;
  }

  for (i = 0u; i < LE_LANES; i++) {
    want = sampled ? (float)(LE_TEXEL + i) : (float)(i * 3u + base);

    if (words[i] != want) {
      fprintf(stderr, "library entries on %s: %s lane %u = %g, not %g\n", t->backend, what, i, (double)words[i],
              (double)want);
      goto cleanup;
    }
  }

  ok = true;

cleanup:
  if (command)
    GPUDiscardCommandBuffer(command);
  GPUDestroyFence(fence);
  return ok;
}

/* a device, the library, its layout and the output buffer and texture */
static bool
le_open(LETest *t, GPUAdapter *adapter, const void *bytecode, uint64_t size) {
  static const GPUFeature features[] = {GPU_FEATURE_COMPUTE};
  GPUDeviceCreateInfo     deviceInfo = {0};
  GPUResult               result;

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = features;
  deviceInfo.required.featureCount = GPU_ARRAY_LEN(features);

  if (gpu_test_create_device(adapter, &deviceInfo, &t->device) != GPU_OK || !t->device) {
    fprintf(stderr, "library entries on %s: no device\n", t->backend);
    return false;
  }

  GPUSetDeviceErrorCallback(t->device, le_error, t);
  t->queue = GPUGetQueue(t->device, GPU_QUEUE_GRAPHICS, 0u);
  result   = GPUCreateShaderLibraryFromUSL(t->device, bytecode, size, &t->library);

  if (result != GPU_OK || !t->library
      || GPUCreateShaderLayout(t->device, t->library, &t->layout) != GPU_OK || t->layout->bindGroupLayoutCount != 2u
      || !le_resources(t)) {
    fprintf(stderr, "library entries on %s: library (%d), layout or resources failed\n", t->backend, (int)result);
    t->failures++;
    return false;
  }

  return true;
}

static void
le_close(LETest *t) {
  GPUDestroyBindGroup(t->image);
  GPUDestroyBindGroup(t->outputs);
  GPUDestroyTextureView(t->view);
  GPUDestroyTexture(t->texture);
  GPUDestroyBuffer(t->buffer);
  GPUDestroyShaderLayout(t->layout);
  GPUDestroyShaderLibrary(t->library);
  GPUDestroyDevice(t->device);
  t->image   = t->outputs = NULL;
  t->view    = NULL;
  t->texture = NULL;
  t->buffer  = NULL;
  t->layout  = NULL;
  t->library = NULL;
  t->device  = NULL;
  t->queue   = NULL;
}

/* every table kernel's pipeline; those beside the old table ends run, each texel through both its samplers */
static void
le_tables(LETest *t) {
  GPUComputePipeline *compute = NULL;
  GPUResult           result;
  char                name[16];
  uint32_t            i, made;
  bool                run;

  for (i = made = 0u; i < LE_TABLES; i++) {
    snprintf(name, sizeof(name), "tab_%u", i);
    result = le_compute(t, name, &compute);
    made  += result == GPU_OK;
    run    = i == 0u || i == 63u || i == 64u || i == 127u || i == 128u || i == LE_TABLES - 1u;
    le_expect(t, name, result, result == GPU_OK && (!run || le_run(t, name, compute, false, true, i)));
    GPUDestroyComputePipeline(compute);
    compute = NULL;
  }

  printf("library tables on %s: %u of %u kernels' pipelines made: %s\n", t->backend, made, (unsigned)LE_TABLES,
         t->failures ? "fail" : "pass");
}

static void
le_entries(LETest *t) {
  GPUComputePipeline       *compute  = NULL;
  GPURenderPipeline        *render   = NULL;
  GPUTilePipelineCreateInfo tileInfo = {0};
  GPUTilePipeline          *tile     = NULL;
  const GPUFormat           format   = GPU_FORMAT_RGBA8_UNORM;
  GPUResult                 result;
  char                      name[16];
  uint32_t                  i, made;
  bool                      run;

  /* every kernel's pipeline; those beside the first word's end run */
  for (i = made = 0u; i < LE_KERNELS; i++) {
    snprintf(name, sizeof(name), "many_%02u", i);
    result = le_compute(t, name, &compute);
    made  += result == GPU_OK;
    run    = i == 0u || i == 1u || i == 63u || i == 64u || i == 65u || i == LE_KERNELS - 1u;
    le_expect(t, name, result, result == GPU_OK && (!run || le_run(t, name, compute, false, false, i)));
    GPUDestroyComputePipeline(compute);
    compute = NULL;
  }

  /* its sampler alone, past the first word */
  result = le_compute(t, "many_sampled", &compute);
  le_expect(t, "many_sampled", result, result == GPU_OK && le_run(t, "many_sampled", compute, true, false, 0u));
  GPUDestroyComputePipeline(compute);
  compute = NULL;

  /* tile shaders aren't enabled: refused, past the first word */
  tileInfo.chain.sType          = GPU_STRUCTURE_TYPE_TILE_PIPELINE_CREATE_INFO;
  tileInfo.chain.structSize     = sizeof(tileInfo);
  tileInfo.label                = "many_tile";
  tileInfo.library              = t->library;
  tileInfo.layout               = t->layout->pipelineLayout;
  tileInfo.entryPoint           = "many_tile";
  tileInfo.pColorFormats        = &format;
  tileInfo.colorAttachmentCount = 1u;
  tileInfo.sampleCount          = 1u;
  result                        = GPUCreateTilePipeline(t->device, &tileInfo, &tile);
  le_expect(t, "many_tile", result, result == GPU_ERROR_UNSUPPORTED);
  GPUDestroyTilePipeline(tile);

  result = le_render(t, &render);
  le_expect(t, "many_vs", result, result == GPU_OK);
  GPUDestroyRenderPipeline(render);

  result = le_compute(t, "many_none", &compute);
  le_expect(t, "many_none", result, result != GPU_OK && !compute);
  GPUDestroyComputePipeline(compute);
  compute = NULL;

  printf("library entries on %s: %u of %u kernels' pipelines made: %s\n", t->backend, made, (unsigned)LE_KERNELS,
         t->failures ? "fail" : "pass");
}

int
main(int argc, char **argv) {
  GPUInstanceCreateInfo instanceInfo = {0};
  LETest                t            = {0};
  GPUInstance          *instance     = NULL;
  GPUAdapter           *adapter      = NULL;
  void                 *bytecode;
  void                 *tables;
  uint64_t              size;
  uint64_t              tablesSize;
  bool                  ok;

  if (argc != 4) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <library_entries.us> <library_tables.us>\n", argv[0]);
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
    puts("library entries: no adapter");
    return 77;
  }

  bytecode = gpu_test_read_file(argv[2], &size);
  tables   = gpu_test_read_file(argv[3], &tablesSize);

  if (!bytecode || !tables) {
    fprintf(stderr, "library entries: %s unreadable\n", bytecode ? argv[3] : argv[2]);
    free(bytecode);
    free(tables);
    GPUDestroyInstance(instance);
    return 1;
  }

  if ((ok = le_open(&t, adapter, bytecode, size)))
    le_entries(&t);

  le_close(&t);

  if (ok && (ok = le_open(&t, adapter, tables, tablesSize)))
    le_tables(&t);

  le_close(&t);

  free(bytecode);
  free(tables);
  GPUDestroyInstance(instance);
  return ok && t.failures == 0u ? 0 : 1;
}
