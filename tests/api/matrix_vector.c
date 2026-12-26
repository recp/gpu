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

/* GPU_FEATURE_MATRIX_VECTOR and GPU_FEATURE_SHADER_REORDER: what the adapter says, what a device has without asking and
 * when asked. matrix_vector_mad's sums are the CPU's, by the device's operation or in loops */

#include "test.h"

enum {
  LAYER_CALLS       = 5,
  LAYER_OUT         = 16, /* ten rows of halves, six of chars */
  LAYER_HALF_ROWS   = 10,
  LAYER_HALF_STRIDE = 16,
  LAYER_CHAR_ROWS   = 6,
  LAYER_CHAR_STRIDE = 32,
  LAYER_BUFFERS     = 5
};

typedef struct LayerTest {
  const char       *backend;
  GPUAdapter       *adapter;
  GPUDevice        *device;
  GPUQueue         *queue;
  GPUShaderLibrary *library;
  GPUShaderLayout  *layout;
  GPUBuffer        *buffers[LAYER_BUFFERS];
  GPUBindGroup     *group;
  uint32_t          failures;
} LayerTest;

static uint16_t gHalfWeights[LAYER_HALF_ROWS * LAYER_HALF_STRIDE];
static uint16_t gHalfBias[LAYER_HALF_ROWS + 6];
static int8_t   gCharWeights[LAYER_CHAR_ROWS * LAYER_CHAR_STRIDE];
static int32_t  gIntBias[LAYER_CHAR_ROWS + 2];
static int32_t  gOut[LAYER_CALLS * LAYER_OUT];
static int32_t  gWant[LAYER_CALLS * LAYER_OUT];

static void
layer_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  LayerTest *t = userData;

  (void)device;
  t->failures++;
  fprintf(stderr, "matrix vector on %s: device error: %s\n", t->backend, error && error->message ? error->message : "?");
}

/* a whole number under 2048 as a half's bits */
static uint16_t
layer_half(int32_t value) {
  uint32_t magnitude, power;

  if (!value)
    return 0u;

  magnitude = (uint32_t)(value < 0 ? -value : value);

  for (power = 0u; magnitude >> (power + 1u); power++) {
  }

  return (uint16_t)((value < 0 ? 0x8000u : 0u) | ((power + 15u) << 10u) | ((magnitude << (10u - power)) & 0x3ffu));
}

static void
layer_values(void) {
  int32_t  weight, sum;
  uint32_t call, row, i;

  for (row = 0u; row < LAYER_HALF_ROWS; row++)
    gHalfBias[row] = layer_half((int32_t)(row * 3u) - 11);

  for (row = 0u; row < LAYER_CHAR_ROWS; row++)
    gIntBias[row] = (int32_t)(row * 70001u) - 150000;

  for (i = 0u; i < LAYER_HALF_ROWS * LAYER_HALF_STRIDE; i++)
    gHalfWeights[i] = layer_half((int32_t)((i * 7u + 2u) % 9u) - 4);

  for (i = 0u; i < LAYER_CHAR_ROWS * LAYER_CHAR_STRIDE; i++)
    gCharWeights[i] = (int8_t)((int32_t)((i * 37u + 5u) % 256u) - 128);

  for (call = 0u; call < LAYER_CALLS; call++) {
    for (row = 0u; row < LAYER_HALF_ROWS; row++) {
      sum = (int32_t)(row * 3u) - 11;

      for (i = 0u; i < 12u; i++) {
        weight = (int32_t)(((row * LAYER_HALF_STRIDE + i) * 7u + 2u) % 9u) - 4;
        sum   += weight * ((int32_t)((i * 5u + call * 3u) % 7u) - 3);
      }

      gWant[call * LAYER_OUT + row] = sum;
    }

    for (row = 0u; row < LAYER_CHAR_ROWS; row++) {
      sum = gIntBias[row];

      for (i = 0u; i < 20u; i++)
        sum += gCharWeights[row * LAYER_CHAR_STRIDE + i] * ((int32_t)((i * 11u + call * 29u) % 255u) - 127);

      gWant[call * LAYER_OUT + LAYER_HALF_ROWS + row] = sum;
    }
  }
}

/* a feature asked for: given, with what it needs, where the adapter has it, refused elsewhere */
static void
layer_asked(LayerTest *t, GPUFeature feature, GPUFeature needed, const char *name) {
  GPUDeviceCreateInfo info   = {0};
  GPUDevice          *device = NULL;
  GPUResult           result;
  bool                ok;

  info.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  info.chain.structSize      = sizeof(info);
  info.required.pFeatures    = &feature;
  info.required.featureCount = 1u;
  result                     = gpu_test_create_device(t->adapter, &info, &device);

  if (GPUIsFeatureSupported(t->adapter, feature))
    ok = result == GPU_OK && device && GPUIsFeatureEnabled(device, feature) && GPUIsFeatureEnabled(device, needed);
  else
    ok = result == GPU_ERROR_UNSUPPORTED && !device;

  if (!ok) {
    fprintf(stderr, "matrix vector on %s: asking for %s gave %d\n", t->backend, name, (int)result);
    t->failures++;
  }

  GPUDestroyDevice(device);
}

static void
layer_answers(LayerTest *t) {
  bool vector, reorder, pipelines;

  vector    = GPUIsFeatureSupported(t->adapter, GPU_FEATURE_MATRIX_VECTOR);
  reorder   = GPUIsFeatureSupported(t->adapter, GPU_FEATURE_SHADER_REORDER);
  pipelines = GPUIsFeatureEnabled(t->device, GPU_FEATURE_RAY_TRACING_PIPELINE);

  printf("  the device's own matrix vector: %d, reorder: %d\n", vector, reorder);

  if (GPUIsFeatureEnabled(t->device, GPU_FEATURE_MATRIX_VECTOR) != vector
      || GPUIsFeatureEnabled(t->device, GPU_FEATURE_SHADER_REORDER) != (reorder && pipelines)
      || (reorder && !GPUIsFeatureSupported(t->adapter, GPU_FEATURE_RAY_TRACING_PIPELINE))) {
    fprintf(stderr, "matrix vector on %s: the device's answers differ from the adapter's\n", t->backend);
    t->failures++;
  }

  layer_asked(t, GPU_FEATURE_MATRIX_VECTOR, GPU_FEATURE_MATRIX_VECTOR, "matrix vector");
  layer_asked(t, GPU_FEATURE_SHADER_REORDER, GPU_FEATURE_RAY_TRACING_PIPELINE, "reorder");
}

static bool
layer_setup(LayerTest *t) {
  const void                    *data[LAYER_BUFFERS]  = {gHalfWeights, gHalfBias, gCharWeights, gIntBias, gOut};
  const uint64_t                 sizes[LAYER_BUFFERS] = {
    sizeof(gHalfWeights), sizeof(gHalfBias), sizeof(gCharWeights), sizeof(gIntBias), sizeof(gOut)
  };
  const GPUBindGroupLayoutEntry *layout;
  GPUBindGroupEntry              entries[LAYER_BUFFERS];
  GPUBufferCreateInfo            bufferInfo = {0};
  GPUBindGroupCreateInfo         groupInfo  = {0};
  uint32_t                       i, count   = 0u;

  if (!(layout = GPUGetBindGroupLayoutEntries(t->layout->bindGroupLayouts[0], &count)) || count != LAYER_BUFFERS)
    return false;

  memset(entries, 0, sizeof(entries));
  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.usage            = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;

  for (i = 0u; i < LAYER_BUFFERS; i++) {
    bufferInfo.sizeBytes = sizes[i];

    if (GPUCreateBuffer(t->device, &bufferInfo, &t->buffers[i]) != GPU_OK
        || GPUQueueWriteBuffer(t->queue, t->buffers[i], 0u, data[i], sizes[i]) != GPU_OK)
      return false;
  }

  for (i = 0u; i < LAYER_BUFFERS; i++) {
    entries[i].binding       = layout[i].binding;
    entries[i].bindingType   = layout[i].bindingType;
    entries[i].buffer.buffer = t->buffers[layout[i].binding];
    entries[i].buffer.size   = sizes[layout[i].binding];
  }

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = t->layout->bindGroupLayouts[0];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = LAYER_BUFFERS;

  return GPUCreateBindGroup(t->device, &groupInfo, &t->group) == GPU_OK;
}

static bool
layer_run(LayerTest *t) {
  static const char *const     names[]      = {"layer_of_halves", "layer_of_chars"};
  GPUComputePipelineCreateInfo info         = {0};
  GPUComputePipeline          *pipelines[2] = {0};
  GPUQueueSubmitInfo           submit       = {0};
  GPUCommandBuffer            *command      = NULL;
  GPUComputePassEncoder       *pass;
  GPUFence                    *fence        = NULL;
  uint32_t                     i;
  bool                         ok           = false;

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = t->layout->pipelineLayout;
  info.library          = t->library;

  for (i = 0u; i < 2u; i++) {
    info.entryPoint = names[i];
    info.label      = names[i];

    if (GPUCreateComputePipeline(t->device, &info, &pipelines[i]) != GPU_OK)
      goto cleanup;
  }

  /* each writes rows of its own */
  for (i = 0u; i < 2u; i++) {
    if (GPUAcquireCommandBuffer(t->queue, names[i], &command) != GPU_OK
        || !(pass = GPUBeginComputePass(command, names[i])))
      goto cleanup;

    GPUBindComputePipeline(pass, pipelines[i]);
    GPUBindComputeGroup(pass, 0u, t->group, 0u, NULL);
    GPUDispatch(pass, LAYER_CALLS, 1u, 1u);
    GPUEndComputePass(pass);

    submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
    submit.chain.structSize   = sizeof(submit);
    submit.ppCommandBuffers   = &command;
    submit.commandBufferCount = 1u;

    if (GPUCreateFence(t->device, NULL, &fence) != GPU_OK || !(submit.fence = fence)
        || GPUQueueSubmit(t->queue, &submit) != GPU_OK)
      goto cleanup;

    command = NULL;

    if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK)
      goto cleanup;

    GPUDestroyFence(fence);
    fence = NULL;
  }

  ok = GPUQueueReadBuffer(t->queue, t->buffers[4], 0u, gOut, sizeof(gOut)) == GPU_OK;

cleanup:
  if (command)
    GPUDiscardCommandBuffer(command);

  GPUDestroyFence(fence);

  for (i = 0u; i < 2u; i++)
    GPUDestroyComputePipeline(pipelines[i]);

  return ok;
}

int
main(int argc, char **argv) {
  static const GPUFeature optional[]   = {GPU_FEATURE_SHADER_F16, GPU_FEATURE_RAY_TRACING_PIPELINE};
  GPUInstanceCreateInfo   instanceInfo = {0};
  GPUDeviceCreateInfo     deviceInfo   = {0};
  LayerTest               t            = {0};
  GPUInstance            *instance     = NULL;
  void                   *bytecode     = NULL;
  uint64_t                size;
  uint32_t                i, bad       = 0u;
  GPUResult               result;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <matrix_vector.us>\n", argv[0]);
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
      || gpu_test_request_adapter(instance, &t.adapter) != GPU_OK || !t.adapter) {
    GPUDestroyInstance(instance);
    puts("matrix vector: no adapter");
    return 77;
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.optional.pFeatures    = optional;
  deviceInfo.optional.featureCount = (uint32_t)GPU_ARRAY_LEN(optional);

  if (!(bytecode = gpu_test_read_file(argv[2], &size))
      || gpu_test_create_device(t.adapter, &deviceInfo, &t.device) != GPU_OK || !t.device) {
    fprintf(stderr, "matrix vector on %s: no bytecode or device\n", t.backend);
    free(bytecode);
    GPUDestroyInstance(instance);
    return 1;
  }

  layer_values();
  GPUSetDeviceErrorCallback(t.device, layer_error, &t);
  layer_answers(&t);

  t.queue = GPUGetQueue(t.device, GPU_QUEUE_COMPUTE, 0u);
  t.queue = t.queue ? t.queue : GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);
  result  = GPUCreateShaderLibraryFromUSL(t.device, bytecode, size, &t.library);

  if (result != GPU_OK || !t.library || GPUCreateShaderLayout(t.device, t.library, &t.layout) != GPU_OK
      || t.layout->bindGroupLayoutCount != 1u || !layer_setup(&t) || !layer_run(&t)) {
    fprintf(stderr, "matrix vector on %s: library (%d), bind group or run failed\n", t.backend, (int)result);
    t.failures++;
  } else {
    for (i = 0u; i < GPU_ARRAY_LEN(gWant); i++) {
      if (gOut[i] == gWant[i])
        continue;

      if (!bad++)
        fprintf(stderr, "matrix vector on %s: call %u row %u is %d, not %d\n", t.backend, i / LAYER_OUT, i % LAYER_OUT,
                (int)gOut[i], (int)gWant[i]);
    }

    t.failures += bad;
  }

  GPUDestroyBindGroup(t.group);

  for (i = 0u; i < LAYER_BUFFERS; i++)
    GPUDestroyBuffer(t.buffers[i]);

  GPUDestroyShaderLayout(t.layout);
  GPUDestroyShaderLibrary(t.library);
  GPUDestroyDevice(t.device);
  GPUDestroyInstance(instance);
  free(bytecode);

  printf("matrix vector on %s: %u sums, %u failures\n", t.backend, (unsigned)GPU_ARRAY_LEN(gWant), t.failures);

  return t.failures ? 1 : 0;
}
