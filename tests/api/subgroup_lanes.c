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

/* subgroups everywhere: the device's own, or one lane wide where it has none
 * (GPU_SUBGROUPS=0 runs the adapter as if it had none). the limits say which
 * stages have its own and their sizes, 1 where none; a kernel's size, lane
 * and shuffles read back agree with them, and a render pipeline with
 * subgroups in its vertex and fragment is made */

#include "test.h"

enum {
  SL_INVOCATIONS = 64,
  SL_WORDS       = SL_INVOCATIONS * 4
};

typedef struct SLTest {
  const char      *backend;
  GPUDevice       *device;
  GPUQueue        *queue;
  GPUShaderLibrary *library;
  GPUShaderLayout *layout;
  uint32_t         failures;
} SLTest;

static void
sl_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  SLTest *t = userData;

  (void)device;
  if (error && error->result == GPU_ERROR_UNSUPPORTED)
    return;

  t->failures++;
  fprintf(stderr, "subgroup lanes on %s: device error: %s\n", t->backend, error && error->message ? error->message : "?");
}

static void
sl_fail(SLTest *t, const char *what, uint32_t at, uint32_t got, uint32_t want) {
  if (t->failures++ < 8u)
    fprintf(stderr, "subgroup lanes on %s: %s at %u gave %u, not %u\n", t->backend, what, at, got, want);
}

/* runs a kernel over SL_INVOCATIONS invocations into words */
static GPUResult
sl_run(SLTest *t, const char *entryPoint, uint32_t words[SL_WORDS]) {
  GPUComputePipelineCreateInfo info       = {0};
  GPUBufferCreateInfo          bufferInfo = {0};
  GPUBindGroupCreateInfo       groupInfo  = {0};
  GPUBindGroupEntry            entry      = {0};
  GPUQueueSubmitInfo           submit     = {0};
  GPUComputePipeline          *pipeline   = NULL;
  GPUBuffer                   *buffer     = NULL;
  GPUBindGroup                *group      = NULL;
  GPUCommandBuffer            *command    = NULL;
  GPUComputePassEncoder       *pass;
  GPUFence                    *fence      = NULL;
  GPUResult                    result;

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = t->layout->pipelineLayout;
  info.library          = t->library;
  info.entryPoint       = entryPoint;
  info.label            = entryPoint;

  if ((result = GPUCreateComputePipeline(t->device, &info, &pipeline)) != GPU_OK)
    return result;

  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.sizeBytes        = SL_WORDS * sizeof(uint32_t);
  bufferInfo.usage            = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
  memset(words, 0xA5, SL_WORDS * sizeof(uint32_t));

  entry.binding              = 0u;
  entry.bindingType          = GPU_BINDING_STORAGE_BUFFER;
  entry.buffer.size          = bufferInfo.sizeBytes;
  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = t->layout->bindGroupLayouts[0];
  groupInfo.pEntries         = &entry;
  groupInfo.entryCount       = 1u;
  result                     = GPU_ERROR_BACKEND_FAILURE;

  if (GPUCreateBuffer(t->device, &bufferInfo, &buffer) != GPU_OK
      || GPUQueueWriteBuffer(t->queue, buffer, 0u, words, bufferInfo.sizeBytes) != GPU_OK
      || !(entry.buffer.buffer = buffer)
      || GPUCreateBindGroup(t->device, &groupInfo, &group) != GPU_OK
      || GPUAcquireCommandBuffer(t->queue, entryPoint, &command) != GPU_OK
      || !(pass = GPUBeginComputePass(command, entryPoint))) {
    fprintf(stderr, "subgroup lanes on %s: %s setup failed\n", t->backend, entryPoint);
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
    fprintf(stderr, "subgroup lanes on %s: %s submit failed\n", t->backend, entryPoint);
    goto cleanup;
  }

  command = NULL;

  if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK
      || GPUQueueReadBuffer(t->queue, buffer, 0u, words, bufferInfo.sizeBytes) != GPU_OK) {
    fprintf(stderr, "subgroup lanes on %s: %s readback failed\n", t->backend, entryPoint);
    goto cleanup;
  }

  result = GPU_OK;

cleanup:
  if (command)
    GPUDiscardCommandBuffer(command);
  GPUDestroyFence(fence);
  GPUDestroyBindGroup(group);
  GPUDestroyBuffer(buffer);
  GPUDestroyComputePipeline(pipeline);
  return result;
}

/* size, lane, xor 1 + lane ^ 1 by name (x 65536) and v + xor 2 (a helper),
 * each invocation's. lanes are taken as consecutive invocations, as the
 * subgroup test does */
static void
sl_check_lanes(SLTest *t, const GPULimits *limits, bool own, const uint32_t words[SL_WORDS]) {
  uint32_t gid, size, lane, at;

  for (gid = 0u; gid < SL_INVOCATIONS; gid++) {
    at   = gid * 4u;
    size = words[at];
    lane = words[at + 1u];

    if (!own) {
      if (size != 1u)
        sl_fail(t, "one-lane size", gid, size, 1u);
      if (lane != 0u)
        sl_fail(t, "one-lane lane", gid, lane, 0u);
      if (words[at + 2u] != gid * 65537u)
        sl_fail(t, "one-lane shuffles", gid, words[at + 2u], gid * 65537u);
      if (words[at + 3u] != gid * 2u)
        sl_fail(t, "one-lane helper", gid, words[at + 3u], gid * 2u);
      continue;
    }

    if (size < limits->minSubgroupSize || size > limits->maxSubgroupSize || SL_INVOCATIONS % size != 0u) {
      sl_fail(t, "size", gid, size, limits->minSubgroupSize);
      continue;
    }

    if (lane != gid % size)
      sl_fail(t, "lane", gid, lane, gid % size);
    /* xor 1, and lane ^ 1 by name, each its neighbour's */
    if (words[at + 2u] != (size > 1u ? gid ^ 1u : gid) * 65537u)
      sl_fail(t, "shuffles", gid, words[at + 2u], (size > 1u ? gid ^ 1u : gid) * 65537u);
    if (words[at + 3u] != gid + (size > 2u ? gid ^ 2u : gid))
      sl_fail(t, "helper", gid, words[at + 3u], gid + (size > 2u ? gid ^ 2u : gid));
  }
}

/* down 1, up 1, fill-down 1 and 0: lanes past the subgroup's edge read
 * nothing defined but the fill-down's fill (the subgroup's first lanes'), and
 * one lane wide a shuffle reads its own value */
static void
sl_check_relative(SLTest *t, uint32_t size, const uint32_t words[SL_WORDS]) {
  uint32_t gid, lane, at, fill;

  for (gid = 0u; gid < SL_INVOCATIONS; gid++) {
    at   = gid * 4u;
    lane = gid % size;
    fill = lane + 1u < size ? gid + 1u : gid + 1u - size + 1000u;

    if (size == 1u && words[at] != gid)
      sl_fail(t, "one-lane down", gid, words[at], gid);
    if (size == 1u && words[at + 1u] != gid)
      sl_fail(t, "one-lane up", gid, words[at + 1u], gid);
    if (lane + 1u < size && words[at] != gid + 1u)
      sl_fail(t, "down", gid, words[at], gid + 1u);
    if (lane >= 1u && words[at + 1u] != gid - 1u)
      sl_fail(t, "up", gid, words[at + 1u], gid - 1u);
    if (words[at + 2u] != fill)
      sl_fail(t, "fill-down", gid, words[at + 2u], fill);
    if (words[at + 3u] != gid)
      sl_fail(t, "fill-down 0", gid, words[at + 3u], gid);
  }
}

int
main(int argc, char **argv) {
  static const GPUFeature     features[] = {GPU_FEATURE_COMPUTE, GPU_FEATURE_SUBGROUPS};
  GPUInstanceCreateInfo       instanceInfo = {0};
  GPUDeviceCreateInfo         deviceInfo   = {0};
  GPURenderPipelineCreateInfo renderInfo   = {0};
  GPUColorTargetState         target       = {0};
  GPUAdapterCapabilities      adapterCaps;
  GPUDeviceCapabilities       deviceCaps;
  SLTest                      t            = {0};
  GPUInstance                *instance     = NULL;
  GPUAdapter                 *adapter      = NULL;
  GPURenderPipeline          *render       = NULL;
  const char                 *env;
  void                       *bytecode;
  uint64_t                    size;
  uint32_t                    words[SL_WORDS];
  uint32_t                    width;
  GPUResult                   result;
  bool                        none, own;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <subgroup_lanes.us>\n", argv[0]);
    return 2;
  }

  t.backend                     = argv[1];
  none                          = (env = getenv("GPU_SUBGROUPS")) && env[0] == '0';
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
    puts("subgroup lanes: no adapter");
    return 77;
  }

  if (!(bytecode = gpu_test_read_file(argv[2], &size))) {
    fprintf(stderr, "subgroup lanes: %s unreadable\n", argv[2]);
    GPUDestroyInstance(instance);
    return 1;
  }

  /* every adapter has subgroups: its own or one lane wide; 8x8 matrices with
   * them wherever kernels run (one lane holds one whole) */
  if (!GPUIsFeatureSupported(adapter, GPU_FEATURE_SUBGROUPS) || GPUGetAdapterCapabilities(adapter, &adapterCaps) != GPU_OK
      || (none && adapterCaps.limits.subgroupStages != 0u)
      || (GPUIsFeatureSupported(adapter, GPU_FEATURE_COMPUTE) && !GPUIsFeatureSupported(adapter, GPU_FEATURE_SUBGROUP_MATRIX))
      || (!adapterCaps.limits.subgroupStages
          && (adapterCaps.limits.minSubgroupSize != 1u || adapterCaps.limits.maxSubgroupSize != 1u))
      || adapterCaps.limits.minSubgroupSize == 0u
      || adapterCaps.limits.maxSubgroupSize < adapterCaps.limits.minSubgroupSize) {
    fprintf(stderr, "subgroup lanes on %s: adapter subgroups %u, stages 0x%x, sizes %u..%u, matrices %u\n", t.backend,
            (unsigned)GPUIsFeatureSupported(adapter, GPU_FEATURE_SUBGROUPS), adapterCaps.limits.subgroupStages,
            adapterCaps.limits.minSubgroupSize, adapterCaps.limits.maxSubgroupSize,
            (unsigned)GPUIsFeatureSupported(adapter, GPU_FEATURE_SUBGROUP_MATRIX));
    free(bytecode);
    GPUDestroyInstance(instance);
    return 1;
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = features;
  deviceInfo.required.featureCount = GPU_ARRAY_LEN(features);

  if (gpu_test_create_device(adapter, &deviceInfo, &t.device) != GPU_OK || !t.device
      || !GPUIsFeatureEnabled(t.device, GPU_FEATURE_SUBGROUPS)
      || GPUGetDeviceCapabilities(t.device, &deviceCaps) != GPU_OK
      || deviceCaps.limits.subgroupStages != adapterCaps.limits.subgroupStages
      || deviceCaps.limits.minSubgroupSize != adapterCaps.limits.minSubgroupSize
      || deviceCaps.limits.maxSubgroupSize != adapterCaps.limits.maxSubgroupSize) {
    fprintf(stderr, "subgroup lanes on %s: device with subgroups failed\n", t.backend);
    GPUDestroyDevice(t.device);
    free(bytecode);
    GPUDestroyInstance(instance);
    return 1;
  }

  GPUSetDeviceErrorCallback(t.device, sl_error, &t);
  own     = (deviceCaps.limits.subgroupStages & GPU_SHADER_STAGE_COMPUTE_BIT) != 0u;
  t.queue = GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);
  result  = GPUCreateShaderLibraryFromUSL(t.device, bytecode, size, &t.library);

  if (result != GPU_OK || !t.library
      || GPUCreateShaderLayout(t.device, t.library, &t.layout) != GPU_OK || t.layout->bindGroupLayoutCount != 1u) {
    fprintf(stderr, "subgroup lanes on %s: library (%d) or layout failed\n", t.backend, (int)result);
    t.failures++;
    goto cleanup;
  }

  if ((result = sl_run(&t, "lanes_cs", words)) != GPU_OK) {
    fprintf(stderr, "subgroup lanes on %s: lanes_cs gave %d\n", t.backend, (int)result);
    t.failures++;
    goto cleanup;
  }

  sl_check_lanes(&t, &deviceCaps.limits, own, words);
  width = own ? words[0] : 1u;

  if (t.failures)
    goto cleanup;

  /* relative shuffles: a stage with the device's own may lack them, its entries refused there */
  if ((result = sl_run(&t, "lanes_relative_cs", words)) == GPU_OK)
    sl_check_relative(&t, width, words);
  else if (result != GPU_ERROR_UNSUPPORTED || !own) {
    fprintf(stderr, "subgroup lanes on %s: lanes_relative_cs gave %d\n", t.backend, (int)result);
    t.failures++;
  }

  /* subgroups in a vertex and a fragment: made, the device's own or one lane wide */
  target.format                      = GPU_FORMAT_RGBA8_UNORM;
  target.blend.writeMask             = GPU_COLOR_WRITE_ALL;
  renderInfo.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PIPELINE_CREATE_INFO;
  renderInfo.chain.structSize        = sizeof(renderInfo);
  renderInfo.label                   = "lanes";
  renderInfo.library                 = t.library;
  renderInfo.layout                  = t.layout->pipelineLayout;
  renderInfo.vertexEntry             = "lanes_vs";
  renderInfo.fragmentEntry           = "lanes_fs";
  renderInfo.pColorTargets           = &target;
  renderInfo.colorTargetCount        = 1u;
  renderInfo.primitiveTopology       = GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  renderInfo.cullMode                = GPU_CULL_MODE_NONE;
  renderInfo.multisample.sampleCount = 1u;
  renderInfo.multisample.sampleMask  = UINT32_MAX;

  result = GPUCreateRenderPipeline(t.device, &renderInfo, &render);
  if (result != GPU_OK && !(result == GPU_ERROR_UNSUPPORTED && (deviceCaps.limits.subgroupStages
                                                                 & (GPU_SHADER_STAGE_VERTEX_BIT
                                                                    | GPU_SHADER_STAGE_FRAGMENT_BIT)))) {
    fprintf(stderr, "subgroup lanes on %s: render pipeline gave %d\n", t.backend, (int)result);
    t.failures++;
  }
  GPUDestroyRenderPipeline(render);

cleanup:
  printf("subgroup lanes on %s: stages 0x%x, sizes %u..%u, kernels %s: %s\n", t.backend,
         deviceCaps.limits.subgroupStages, deviceCaps.limits.minSubgroupSize, deviceCaps.limits.maxSubgroupSize,
         own ? "the device's own" : "one lane wide", t.failures ? "fail" : "pass");
  GPUDestroyShaderLayout(t.layout);
  GPUDestroyShaderLibrary(t.library);
  GPUDestroyDevice(t.device);
  free(bytecode);
  GPUDestroyInstance(instance);
  return t.failures ? 1 : 0;
}
