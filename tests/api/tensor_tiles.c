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

/* the tile of a tensor kernel that the source leaves to the device, asked of its pipeline: a product dispatched by it
 * is the CPU's exactly (every value is exact). a tile the source gives is told as it is, a kernel without one has 0
 * and its threads. on compile threads they are there before anything is compiled */

#include "test.h"

enum {
  TILES_ROWS     = 100,
  TILES_COLUMNS  = 150,
  TILES_DEPTH    = 40,
  TILES_BINDINGS = 4,
  TILES_UNSEEN   = 12345 /* what the output holds before */
};

typedef struct TilesShape {
  uint32_t rows;
  uint32_t columns;
  uint32_t depth;
} TilesShape;

typedef struct TilesTest {
  const char       *backend;
  GPUDevice        *device;
  GPUQueue         *queue;
  GPUShaderLibrary *library;
  GPUShaderLayout  *layout;
  GPUBuffer        *buffers[TILES_BINDINGS];
  GPUBindGroup     *group;
  uint32_t          failures;
} TilesTest;

static float gA[TILES_ROWS * TILES_DEPTH];
static float gB[TILES_DEPTH * TILES_COLUMNS];
static float gC[TILES_ROWS * TILES_COLUMNS];
static float gWant[TILES_ROWS * TILES_COLUMNS];

static void
tiles_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  TilesTest *t = userData;

  (void)device;
  t->failures++;
  fprintf(stderr, "tensor tiles on %s: device error: %s\n", t->backend, error && error->message ? error->message : "?");
}

static void
tiles_values(void) {
  uint32_t i, j, k;

  for (i = 0u; i < TILES_ROWS * TILES_DEPTH; i++)
    gA[i] = (float)((int)((i * 7u + i / TILES_DEPTH) % 9u) - 4);

  for (i = 0u; i < TILES_DEPTH * TILES_COLUMNS; i++)
    gB[i] = (float)((int)((i * 5u + i / TILES_COLUMNS) % 7u) - 3);

  for (i = 0u; i < TILES_ROWS; i++) {
    for (j = 0u; j < TILES_COLUMNS; j++) {
      for (k = 0u; k < TILES_DEPTH; k++)
        gWant[i * TILES_COLUMNS + j] += gA[i * TILES_DEPTH + k] * gB[k * TILES_COLUMNS + j];
    }
  }
}

/* the two sides, the output and the shape, one bind group for every kernel */
static bool
tiles_setup(TilesTest *t) {
  static const TilesShape        shape = {TILES_ROWS, TILES_COLUMNS, TILES_DEPTH};
  const void                    *data[TILES_BINDINGS]  = {gA, gB, gC, &shape};
  const uint64_t                 sizes[TILES_BINDINGS] = {sizeof(gA), sizeof(gB), sizeof(gC), sizeof(shape)};
  const GPUBindGroupLayoutEntry *layout;
  GPUBindGroupEntry              entries[TILES_BINDINGS];
  GPUBufferCreateInfo            bufferInfo = {0};
  GPUBindGroupCreateInfo         groupInfo  = {0};
  uint32_t                       i, count   = 0u;

  if (!(layout = GPUGetBindGroupLayoutEntries(t->layout->bindGroupLayouts[0], &count)) || count != TILES_BINDINGS)
    return false;

  memset(entries, 0, sizeof(entries));
  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);

  for (i = 0u; i < TILES_BINDINGS; i++) {
    bufferInfo.sizeBytes = (sizes[i] + 15u) & ~UINT64_C(15);
    bufferInfo.usage     = GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST
                       | (i == 3u ? GPU_BUFFER_USAGE_UNIFORM : GPU_BUFFER_USAGE_STORAGE);

    if (GPUCreateBuffer(t->device, &bufferInfo, &t->buffers[i]) != GPU_OK
        || GPUQueueWriteBuffer(t->queue, t->buffers[i], 0u, data[i], sizes[i]) != GPU_OK)
      return false;

    entries[i].binding       = i;
    entries[i].bindingType   = layout[i].bindingType;
    entries[i].buffer.buffer = t->buffers[i];
    entries[i].buffer.size   = bufferInfo.sizeBytes;
  }

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = t->layout->bindGroupLayouts[0];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = TILES_BINDINGS;

  return GPUCreateBindGroup(t->device, &groupInfo, &t->group) == GPU_OK;
}

static bool
tiles_run(TilesTest *t, GPUComputePipeline *pipeline, uint32_t x, uint32_t y) {
  GPUQueueSubmitInfo     submit  = {0};
  GPUCommandBuffer      *command = NULL;
  GPUComputePassEncoder *pass;
  GPUFence              *fence   = NULL;
  uint32_t               i;
  bool                   ok      = false;

  for (i = 0u; i < GPU_ARRAY_LEN(gC); i++)
    gC[i] = (float)TILES_UNSEEN;

  if (GPUQueueWriteBuffer(t->queue, t->buffers[2], 0u, gC, sizeof(gC)) != GPU_OK
      || GPUAcquireCommandBuffer(t->queue, "tensor-tiles", &command) != GPU_OK
      || !(pass = GPUBeginComputePass(command, "tensor-tiles")))
    goto cleanup;

  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 0u, t->group, 0u, NULL);
  GPUDispatch(pass, x, y, 1u);
  GPUEndComputePass(pass);

  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;

  if (GPUCreateFence(t->device, NULL, &fence) != GPU_OK || !(submit.fence = fence)
      || GPUQueueSubmit(t->queue, &submit) != GPU_OK)
    goto cleanup;

  command = NULL;
  ok      = GPUWaitFence(fence, UINT64_C(5000000000)) == GPU_OK
            && GPUQueueReadBuffer(t->queue, t->buffers[2], 0u, gC, sizeof(gC)) == GPU_OK;

cleanup:
  if (command)
    GPUDiscardCommandBuffer(command);
  GPUDestroyFence(fence);
  return ok;
}

/* the entry's pipeline and what it says of itself. want: what it has to be, or NULL for one the device picks */
static void
tiles_entry(TilesTest *t, const char *entry, const GPUComputePipelineProperties *want) {
  GPUComputePipelineCreateInfo info     = {0};
  GPUComputePipelineProperties got, after;
  GPUComputePipeline          *pipeline = NULL;
  const uint32_t              *size;
  uint32_t                     i, bad = 0u;
  bool                         ok;

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = t->layout->pipelineLayout;
  info.library          = t->library;
  info.entryPoint       = entry;
  info.label            = entry;
  memset(&got, 0xA5, sizeof(got));

  if (GPUCreateComputePipeline(t->device, &info, &pipeline) != GPU_OK
      || GPUGetComputePipelineProperties(pipeline, &got) != GPU_OK || GPUWaitComputePipeline(pipeline) != GPU_OK
      || GPUGetComputePipelineProperties(pipeline, &after) != GPU_OK) {
    fprintf(stderr, "tensor tiles on %s: %s's pipeline failed\n", t->backend, entry);
    t->failures++;
    goto cleanup;
  }

  size = got.workgroupSize;
  printf("  %s: %u x %u, threads %u %u %u\n", entry, got.tileRows, got.tileColumns, size[0], size[1], size[2]);

  ok = memcmp(&got, &after, sizeof(got)) == 0
       && (want ? memcmp(&got, want, sizeof(got)) == 0
                : got.tileRows && got.tileColumns && size[0] && size[1] == 1u && size[2] == 1u);

  if (!ok) {
    fprintf(stderr, "tensor tiles on %s: %s's tile or threads are wrong\n", t->backend, entry);
    t->failures++;
    goto cleanup;
  }

  if (!got.tileRows)
    goto cleanup;

  if (!tiles_run(t, pipeline, (TILES_COLUMNS + got.tileColumns - 1u) / got.tileColumns,
                 (TILES_ROWS + got.tileRows - 1u) / got.tileRows)) {
    fprintf(stderr, "tensor tiles on %s: %s didn't run\n", t->backend, entry);
    t->failures++;
    goto cleanup;
  }

  for (i = 0u; i < GPU_ARRAY_LEN(gC); i++)
    bad += gC[i] != gWant[i];

  if (bad) {
    fprintf(stderr, "tensor tiles on %s: %s: %u of %u wrong\n", t->backend, entry, bad,
            (unsigned)GPU_ARRAY_LEN(gC));
    t->failures++;
  }

cleanup:
  GPUDestroyComputePipeline(pipeline);
}

static void
tiles_entries(TilesTest *t) {
  static const GPUComputePipelineProperties hand = {{64u, 1u, 1u}, 16u, 32u};
  static const GPUComputePipelineProperties none = {{8u, 4u, 2u}, 0u, 0u};
  GPUComputePipelineProperties              properties;

  if (GPUGetComputePipelineProperties(NULL, &properties) != GPU_ERROR_INVALID_ARGUMENT) {
    fprintf(stderr, "tensor tiles on %s: no pipeline has properties\n", t->backend);
    t->failures++;
  }

  tiles_entry(t, "tiles_picked", NULL);
  tiles_entry(t, "tiles_by_hand", &hand);
  tiles_entry(t, "tiles_none", &none);
}

int
main(int argc, char **argv) {
  static const GPUFeature optional[] = {GPU_FEATURE_SHADER_F16, GPU_FEATURE_SUBGROUPS, GPU_FEATURE_SUBGROUP_MATRIX};
  GPUInstanceCreateInfo   instanceInfo = {0};
  GPUDeviceCreateInfo     deviceInfo   = {0};
  GPUFeature              features[1u + GPU_ARRAY_LEN(optional)];
  TilesTest               t            = {0};
  GPUInstance            *instance     = NULL;
  GPUAdapter             *adapter      = NULL;
  void                   *bytecode     = NULL;
  const char             *units;
  uint64_t                size;
  uint32_t                i, count;
  GPUResult               result;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <tensor_tiles.us>\n", argv[0]);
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
    puts("tensor tiles: no adapter");
    return 77;
  }

  features[0] = GPU_FEATURE_COMPUTE;

  for (i = 0u, count = 1u; i < GPU_ARRAY_LEN(optional); i++) {
    if (GPUIsFeatureSupported(adapter, optional[i]))
      features[count++] = optional[i];
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = features;
  deviceInfo.required.featureCount = count;

  if (!(bytecode = gpu_test_read_file(argv[2], &size))
      || gpu_test_create_device(adapter, &deviceInfo, &t.device) != GPU_OK || !t.device) {
    fprintf(stderr, "tensor tiles on %s: no bytecode or device\n", t.backend);
    free(bytecode);
    GPUDestroyInstance(instance);
    return 1;
  }

  /* a device has the units its adapter has, though nobody asked. those of the environment's are off */
  units = getenv("GPU_METAL_TENSOR_UNITS");

  if (GPUIsFeatureEnabled(t.device, GPU_FEATURE_TENSOR_UNITS_EXT)
          != GPUIsFeatureSupported(adapter, GPU_FEATURE_TENSOR_UNITS_EXT)
      || (units && strcmp(units, "0") == 0 && instanceInfo.preferredBackend == GPU_BACKEND_METAL
          && GPUIsFeatureEnabled(t.device, GPU_FEATURE_TENSOR_UNITS_EXT))) {
    fprintf(stderr, "tensor tiles on %s: wrong about matrix units\n", t.backend);
    t.failures++;
  }

  tiles_values();
  GPUSetDeviceErrorCallback(t.device, tiles_error, &t);
  t.queue = GPUGetQueue(t.device, GPU_QUEUE_COMPUTE, 0u);
  t.queue = t.queue ? t.queue : GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);
  result  = GPUCreateShaderLibraryFromUSL(t.device, bytecode, size, &t.library);

  if (result != GPU_OK || !t.library || GPUCreateShaderLayout(t.device, t.library, &t.layout) != GPU_OK
      || t.layout->bindGroupLayoutCount != 1u || !tiles_setup(&t)) {
    fprintf(stderr, "tensor tiles on %s: library (%d), layout or bind group failed\n", t.backend, (int)result);
    t.failures++;
  } else {
    tiles_entries(&t);

    /* held, so nothing is compiled when they are asked */
    if (GPUSetPipelineCompileThreads(t.device, 2u) != GPU_OK || GPUHoldPipelineCompiles(t.device, true) != GPU_OK) {
      fprintf(stderr, "tensor tiles on %s: no compile threads\n", t.backend);
      t.failures++;
    }

    tiles_entries(&t);
    (void)GPUHoldPipelineCompiles(t.device, false);
    (void)GPUSetPipelineCompileThreads(t.device, 0u);
  }

  printf("tensor tiles on %s: %s\n", t.backend, t.failures ? "fail" : "pass");
  GPUDestroyBindGroup(t.group);

  for (i = 0u; i < TILES_BINDINGS; i++)
    GPUDestroyBuffer(t.buffers[i]);

  GPUDestroyShaderLayout(t.layout);
  GPUDestroyShaderLibrary(t.library);
  GPUDestroyDevice(t.device);
  free(bytecode);
  GPUDestroyInstance(instance);

  return t.failures ? 1 : 0;
}
