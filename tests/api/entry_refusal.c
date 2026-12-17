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

/* a library whose entries need different device features loads on a device
 * without them: its ordinary kernel runs and its ordinary render pipeline is
 * made, and only the pipelines of entries needing a feature the device hasn't
 * enabled (or lacks in that stage, or for that matrix) are refused,
 * GPU_ERROR_UNSUPPORTED. first with compute alone, then with halves,
 * subgroups, subgroup matrices and imageblocks where the adapter has them
 * (never tile shaders, so the tile kernel stays refused) */

#include "test.h"
#include <gpu/subgroup.h>
#include <gpu/tile.h>

enum {
  ER_COUNT = 64
};

typedef struct ERTest {
  const char      *backend;
  GPUDevice       *device;
  GPUQueue        *queue;
  GPUShaderLibrary *library;
  GPUShaderLayout *layout;
  uint32_t         failures;
} ERTest;

static void
er_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  ERTest *t = userData;

  /* a refused pipeline is reported too; the test checks those by result */
  (void)device;
  if (error && error->result == GPU_ERROR_UNSUPPORTED)
    return;

  t->failures++;
  fprintf(stderr, "entry refusal on %s: device error: %s\n", t->backend, error && error->message ? error->message : "?");
}

static void
er_expect(ERTest *t, const char *what, GPUResult got, bool ok) {
  if (!ok) {
    fprintf(stderr, "entry refusal on %s: %s gave %d\n", t->backend, what, (int)got);
    t->failures++;
  }
}

/* whether the adapter lists refusal_matrix's 8x8 float accumulator, filled and stored in a kernel: any that runs
 * kernels does (subgroup.c), its own or held in registers; a shape it lists none of is refused (library.c,
 * subgroupMatrixPropertyMatches) */
static bool
er_matrix_8x8(const GPUAdapter *adapter) {
  GPUSubgroupMatrixPropertiesEXT properties[64];
  uint32_t                       count = GPU_ARRAY_LEN(properties), i;
  bool                           fill = false, store = false;

  if (GPUGetSubgroupMatrixPropertiesEXT(adapter, &count, properties) != GPU_OK)
    return false;

  for (i = 0u; i < count && i < GPU_ARRAY_LEN(properties); i++) {
    if (properties[i].m != 8u || properties[i].n != 8u || properties[i].saturatingAccumulation
        || properties[i].scope != GPU_SUBGROUP_MATRIX_SCOPE_SUBGROUP_EXT
        || !(properties[i].stages & GPU_SHADER_STAGE_COMPUTE_BIT))
      continue;

    fill  = fill || properties[i].cType == GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT;
    store = store || properties[i].resultType == GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT;
  }

  return fill && store;
}

static GPUResult
er_compute(ERTest *t, const char *entry, GPUComputePipeline **pipeline) {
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
er_render(ERTest *t, const char *vertex, GPURenderPipeline **pipeline) {
  GPURenderPipelineCreateInfo info   = {0};
  GPUColorTargetState         target = {0};

  target.format                = GPU_FORMAT_RGBA8_UNORM;
  target.blend.writeMask       = GPU_COLOR_WRITE_ALL;
  info.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PIPELINE_CREATE_INFO;
  info.chain.structSize        = sizeof(info);
  info.label                   = vertex;
  info.library                 = t->library;
  info.layout                  = t->layout->pipelineLayout;
  info.vertexEntry             = vertex;
  info.fragmentEntry           = "refusal_fs";
  info.pColorTargets           = &target;
  info.colorTargetCount        = 1u;
  info.primitiveTopology       = GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.cullMode                = GPU_CULL_MODE_NONE;
  info.multisample.sampleCount = 1u;
  info.multisample.sampleMask  = UINT32_MAX;
  return GPUCreateRenderPipeline(t->device, &info, pipeline);
}

static GPUResult
er_tile(ERTest *t, GPUTilePipeline **pipeline) {
  GPUTilePipelineCreateInfo info   = {0};
  const GPUFormat           format = GPU_FORMAT_RGBA8_UNORM;

  info.chain.sType          = GPU_STRUCTURE_TYPE_TILE_PIPELINE_CREATE_INFO;
  info.chain.structSize     = sizeof(info);
  info.label                = "refusal_tile";
  info.library              = t->library;
  info.layout               = t->layout->pipelineLayout;
  info.entryPoint           = "refusal_tile";
  info.pColorFormats        = &format;
  info.colorAttachmentCount = 1u;
  info.sampleCount          = 1u;
  return GPUCreateTilePipeline(t->device, &info, pipeline);
}

/* the ordinary kernel, run: out[i] = i * 3 + 1 */
static bool
er_run_plain(ERTest *t, GPUComputePipeline *pipeline) {
  GPUBufferCreateInfo     bufferInfo = {0};
  GPUBindGroupCreateInfo  groupInfo  = {0};
  GPUBindGroupEntry       entry      = {0};
  GPUQueueSubmitInfo      submit     = {0};
  GPUBuffer              *buffer     = NULL;
  GPUBindGroup           *group      = NULL;
  GPUCommandBuffer       *command    = NULL;
  GPUComputePassEncoder  *pass;
  GPUFence               *fence      = NULL;
  float                   words[ER_COUNT];
  uint32_t                i;
  bool                    ok         = false;

  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.sizeBytes        = sizeof(words);
  bufferInfo.usage            = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
  memset(words, 0xA5, sizeof(words));

  entry.binding              = 0u;
  entry.bindingType          = GPU_BINDING_STORAGE_BUFFER;
  entry.buffer.size          = sizeof(words);
  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = t->layout->bindGroupLayouts[0];
  groupInfo.pEntries         = &entry;
  groupInfo.entryCount       = 1u;

  if (GPUCreateBuffer(t->device, &bufferInfo, &buffer) != GPU_OK
      || GPUQueueWriteBuffer(t->queue, buffer, 0u, words, sizeof(words)) != GPU_OK
      || !(entry.buffer.buffer = buffer)
      || GPUCreateBindGroup(t->device, &groupInfo, &group) != GPU_OK
      || GPUAcquireCommandBuffer(t->queue, "entry-refusal", &command) != GPU_OK
      || !(pass = GPUBeginComputePass(command, "entry-refusal"))) {
    fprintf(stderr, "entry refusal on %s: plain kernel setup failed\n", t->backend);
    goto cleanup;
  }

  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 0u, group, 0u, NULL);
  GPUDispatch(pass, 1u, 1u, 1u);
  GPUEndComputePass(pass);

  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;

  if (GPUCreateFence(t->device, NULL, &fence) != GPU_OK || !(submit.fence = fence)
      || GPUQueueSubmit(t->queue, &submit) != GPU_OK) {
    fprintf(stderr, "entry refusal on %s: plain kernel submit failed\n", t->backend);
    goto cleanup;
  }

  command = NULL;

  if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK
      || GPUQueueReadBuffer(t->queue, buffer, 0u, words, sizeof(words)) != GPU_OK) {
    fprintf(stderr, "entry refusal on %s: plain kernel readback failed\n", t->backend);
    goto cleanup;
  }

  for (i = 0u; i < ER_COUNT; i++) {
    if (words[i] != (float)(i * 3u + 1u)) {
      fprintf(stderr, "entry refusal on %s: plain kernel word %u = %g\n", t->backend, i, (double)words[i]);
      goto cleanup;
    }
  }

  ok = true;

cleanup:
  if (command)
    GPUDiscardCommandBuffer(command);
  GPUDestroyFence(fence);
  GPUDestroyBindGroup(group);
  GPUDestroyBuffer(buffer);
  return ok;
}

/* one device: the library loads, the ordinary entries run, and each other one is made or refused as its feature is
 * there or not */
static bool
er_device(ERTest *t, GPUAdapter *adapter, const void *bytecode, uint64_t size, const GPUFeature *features,
          uint32_t featureCount) {
  GPUDeviceCreateInfo  deviceInfo = {0};
  GPUComputePipeline  *compute    = NULL;
  GPURenderPipeline   *render     = NULL;
  GPUTilePipeline     *tile       = NULL;
  GPUResult            result;
  bool                 f16, subgroups, matrices, webgpu, metal;
  uint32_t             failures;

  failures = t->failures;
  webgpu   = strcmp(t->backend, "webgpu") == 0;
  metal    = strcmp(t->backend, "metal") == 0;

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = features;
  deviceInfo.required.featureCount = featureCount;

  if (gpu_test_create_device(adapter, &deviceInfo, &t->device) != GPU_OK || !t->device) {
    fprintf(stderr, "entry refusal on %s: no device\n", t->backend);
    return false;
  }

  GPUSetDeviceErrorCallback(t->device, er_error, t);
  t->queue  = GPUGetQueue(t->device, GPU_QUEUE_GRAPHICS, 0u);
  f16       = GPUIsFeatureEnabled(t->device, GPU_FEATURE_SHADER_F16);
  subgroups = GPUIsFeatureEnabled(t->device, GPU_FEATURE_SUBGROUPS);
  matrices  = GPUIsFeatureEnabled(t->device, GPU_FEATURE_SUBGROUP_MATRIX);

  result = GPUCreateShaderLibraryFromUSL(t->device, bytecode, size, &t->library);
  if (result != GPU_OK || !t->library
      || GPUCreateShaderLayout(t->device, t->library, &t->layout) != GPU_OK || t->layout->bindGroupLayoutCount != 1u) {
    fprintf(stderr, "entry refusal on %s: library (%d) or layout failed\n", t->backend, (int)result);
    t->failures++;
    goto cleanup;
  }

  /* the ordinary entries */
  result = er_compute(t, "refusal_plain", &compute);
  er_expect(t, "refusal_plain", result, result == GPU_OK && er_run_plain(t, compute));
  GPUDestroyComputePipeline(compute);
  compute = NULL;
  result = er_render(t, "refusal_vs", &render);
  er_expect(t, "refusal_vs", result, result == GPU_OK);
  GPUDestroyRenderPipeline(render);
  render = NULL;

  /* halves and subgroups: made where enabled, refused where not */
  result = er_compute(t, "refusal_f16", &compute);
  er_expect(t, "refusal_f16", result, result == (f16 ? GPU_OK : GPU_ERROR_UNSUPPORTED));
  GPUDestroyComputePipeline(compute);
  compute = NULL;
  result = er_compute(t, "refusal_subgroup", &compute);
  er_expect(t, "refusal_subgroup", result, result == (subgroups ? GPU_OK : GPU_ERROR_UNSUPPORTED));
  GPUDestroyComputePipeline(compute);
  compute = NULL;

  /* subgroups in a vertex: WebGPU has none there, Metal has; others answer for their device */
  result = er_render(t, "refusal_subgroup_vs", &render);
  er_expect(t, "refusal_subgroup_vs", result,
            !subgroups || webgpu ? result == GPU_ERROR_UNSUPPORTED
            : metal              ? result == GPU_OK
                                 : result == GPU_OK || result == GPU_ERROR_UNSUPPORTED);
  GPUDestroyRenderPipeline(render);
  render = NULL;

  /* an 8x8 float accumulator: made wherever matrices are enabled (the device's own, or held in registers) */
  result = er_compute(t, "refusal_matrix", &compute);
  er_expect(t, "refusal_matrix", result,
            result == (matrices && er_matrix_8x8(adapter) ? GPU_OK : GPU_ERROR_UNSUPPORTED));
  GPUDestroyComputePipeline(compute);
  compute = NULL;

  /* never enabled here */
  result = er_tile(t, &tile);
  er_expect(t, "refusal_tile", result, result == GPU_ERROR_UNSUPPORTED);
  GPUDestroyTilePipeline(tile);

cleanup:
  printf("entry refusal on %s, f16=%u subgroups=%u matrices=%u imageblocks=%u: %s\n", t->backend, (unsigned)f16,
         (unsigned)subgroups, (unsigned)matrices, (unsigned)GPUIsFeatureEnabled(t->device, GPU_FEATURE_IMAGEBLOCKS),
         t->failures == failures ? "pass" : "fail");
  GPUDestroyShaderLayout(t->layout);
  GPUDestroyShaderLibrary(t->library);
  GPUDestroyDevice(t->device);
  t->layout  = NULL;
  t->library = NULL;
  t->device  = NULL;
  return t->failures == failures;
}

int
main(int argc, char **argv) {
  static const GPUFeature optional[] = {GPU_FEATURE_SHADER_F16, GPU_FEATURE_SUBGROUPS, GPU_FEATURE_SUBGROUP_MATRIX,
                                        GPU_FEATURE_IMAGEBLOCKS};
  GPUInstanceCreateInfo instanceInfo = {0};
  GPUFeature            features[1u + GPU_ARRAY_LEN(optional)];
  ERTest                t            = {0};
  GPUInstance          *instance     = NULL;
  GPUAdapter           *adapter      = NULL;
  void                 *bytecode;
  uint64_t              size;
  uint32_t              i, count;
  bool                  ok;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <entry_refusal.us>\n", argv[0]);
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
    puts("entry refusal: no adapter");
    return 77;
  }

  if (!(bytecode = gpu_test_read_file(argv[2], &size))) {
    fprintf(stderr, "entry refusal: %s unreadable\n", argv[2]);
    GPUDestroyInstance(instance);
    return 1;
  }

  features[0] = GPU_FEATURE_COMPUTE;

  for (i = 0u, count = 1u; i < GPU_ARRAY_LEN(optional); i++) {
    if (GPUIsFeatureSupported(adapter, optional[i]))
      features[count++] = optional[i];
  }

  ok = er_device(&t, adapter, bytecode, size, features, 1u);
  ok = er_device(&t, adapter, bytecode, size, features, count) && ok;

  free(bytecode);
  GPUDestroyInstance(instance);
  return ok ? 0 : 1;
}
