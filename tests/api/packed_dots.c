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

/* packed 4x8-bit dots match the CPU's on every backend. on Vulkan the module holds OpSDot and OpUDot where the device
 * enabled shaderIntegerDotProduct, and with its bit cleared neither, with the same results */

#include "test.h"
#include "../../src/api/device_internal.h"
#include "../../src/backend/api/gpudef.h"

enum {
  PD_ROWS        = 256,
  PD_BINDINGS    = 3,
  PD_OP_SDOT     = 4450,
  PD_OP_UDOT     = 4451,
  PD_SPIRV_MAGIC = 0x07230203
};

static GPUShaderLibrary *(*pdNewLibrary)(GPUDevice *device, const void *data, uint64_t size);
static uint32_t            pdModules;
static uint32_t            pdSigned;
static uint32_t            pdUnsigned;

/* the backend's own, the module's dots counted first */
static GPUShaderLibrary*
pd_new_library(GPUDevice *device, const void *data, uint64_t size) {
  const uint32_t *words;
  size_t          count, at;
  uint32_t        length;

  words = data;
  count = (size_t)(size / sizeof(*words));

  if (count >= 5u && words[0] == PD_SPIRV_MAGIC) {
    pdModules++;

    for (at = 5u; at < count && (length = words[at] >> 16u) != 0u; at += length) {
      pdSigned   += (words[at] & 0xffffu) == PD_OP_SDOT;
      pdUnsigned += (words[at] & 0xffffu) == PD_OP_UDOT;
    }
  }

  return pdNewLibrary(device, data, size);
}

/* every lane's extremes first, then mixed words */
static uint32_t
pd_word(uint32_t row, uint32_t side) {
  static const uint32_t edges[] = {0u, 0xffffffffu, 0x80808080u, 0x7f7f7f7fu, 0x01010101u, 0x80ff7f01u};
  uint32_t              x;

  if (row < GPU_ARRAY_LEN(edges) * GPU_ARRAY_LEN(edges))
    return edges[side ? row / GPU_ARRAY_LEN(edges) : row % GPU_ARRAY_LEN(edges)];

  x  = (row * 2u + side) * 0x9e3779b9u;
  x ^= x >> 15u;
  x *= 0x85ebca6bu;

  return x ^ (x >> 13u);
}

static uint32_t
pd_dot(uint32_t a, uint32_t b, bool isSigned) {
  uint32_t lane, x, y, sum;

  for (lane = sum = 0u; lane < 4u; lane++) {
    x    = a >> (8u * lane) & 0xffu;
    y    = b >> (8u * lane) & 0xffu;
    sum += isSigned ? (x ^ 0x80u) * (y ^ 0x80u) - 128u * ((x ^ 0x80u) + (y ^ 0x80u)) + 16384u : x * y;
  }

  return sum;
}

/* the kernel over PD_ROWS rows, from a library compiled for the device as it stands */
static bool
pd_run(const char *backend, GPUDevice *device, const void *bytecode, uint64_t size) {
  GPUShaderLibraryCreateInfo   libraryInfo  = {0};
  GPUComputePipelineCreateInfo pipelineInfo = {0};
  GPUBufferCreateInfo          bufferInfo   = {0};
  GPUBindGroupCreateInfo       groupInfo    = {0};
  GPUQueueSubmitInfo           submit       = {0};
  GPUBindGroupEntry            entries[PD_BINDINGS];
  uint32_t                     data[PD_BINDINGS][2u * PD_ROWS];
  GPUBuffer                   *buffers[PD_BINDINGS] = {0};
  GPUShaderLibrary            *library  = NULL;
  GPUShaderLayout             *layout   = NULL;
  GPUComputePipeline          *pipeline = NULL;
  GPUBindGroup                *group    = NULL;
  GPUCommandBuffer            *command  = NULL;
  GPUComputePassEncoder       *pass;
  GPUFence                    *fence    = NULL;
  GPUQueue                    *queue;
  const char                  *step;
  uint32_t                     i, bad;
  bool                         ok = false;

  memset(entries, 0, sizeof(entries));
  memset(data, 0, sizeof(data));

  for (i = 0u; i < PD_ROWS; i++) {
    data[0][i] = pd_word(i, 0u);
    data[1][i] = pd_word(i, 1u);
  }

  queue = GPUGetQueue(device, GPU_QUEUE_COMPUTE, 0u);
  queue = queue ? queue : GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);

  step                         = "library";
  libraryInfo.chain.sType      = GPU_STRUCTURE_TYPE_SHADER_LIBRARY_CREATE_INFO;
  libraryInfo.chain.structSize = sizeof(libraryInfo);
  libraryInfo.sourceKind       = GPU_SHADER_SOURCE_USL_BYTECODE;
  libraryInfo.sourceData       = bytecode;
  libraryInfo.sourceSize       = size;
  libraryInfo.disableDiskCache = true;

  if (GPUCreateShaderLibrary(device, &libraryInfo, &library) != GPU_OK || !library
      || GPUCreateShaderLayout(device, library, &layout) != GPU_OK || layout->bindGroupLayoutCount != 1u)
    goto cleanup;

  step                          = "pipeline";
  pipelineInfo.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.chain.structSize = sizeof(pipelineInfo);
  pipelineInfo.layout           = layout->pipelineLayout;
  pipelineInfo.library          = library;
  pipelineInfo.entryPoint       = "packed_dots";
  pipelineInfo.label            = "packed_dots";

  if (GPUCreateComputePipeline(device, &pipelineInfo, &pipeline) != GPU_OK)
    goto cleanup;

  step                        = "buffers";
  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.sizeBytes        = sizeof(data[0]);
  bufferInfo.usage            = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;

  for (i = 0u; i < PD_BINDINGS; i++) {
    if (GPUCreateBuffer(device, &bufferInfo, &buffers[i]) != GPU_OK
        || GPUQueueWriteBuffer(queue, buffers[i], 0u, data[i], sizeof(data[i])) != GPU_OK)
      goto cleanup;

    entries[i].binding       = i;
    entries[i].bindingType   = GPU_BINDING_STORAGE_BUFFER;
    entries[i].buffer.buffer = buffers[i];
    entries[i].buffer.size   = sizeof(data[i]);
  }

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = layout->bindGroupLayouts[0];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = PD_BINDINGS;

  if (GPUCreateBindGroup(device, &groupInfo, &group) != GPU_OK)
    goto cleanup;

  step = "dispatch";

  if (GPUAcquireCommandBuffer(queue, "packed-dots", &command) != GPU_OK
      || !(pass = GPUBeginComputePass(command, "packed-dots")))
    goto cleanup;

  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 0u, group, 0u, NULL);
  GPUDispatch(pass, PD_ROWS / 64u, 1u, 1u);
  GPUEndComputePass(pass);

  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;

  if (GPUCreateFence(device, NULL, &fence) != GPU_OK || !(submit.fence = fence)
      || GPUQueueSubmit(queue, &submit) != GPU_OK)
    goto cleanup;

  command = NULL;

  if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK
      || GPUQueueReadBuffer(queue, buffers[2], 0u, data[2], sizeof(data[2])) != GPU_OK)
    goto cleanup;

  step = NULL;

  for (i = bad = 0u; i < PD_ROWS; i++) {
    if (data[2][2u * i] == pd_dot(data[0][i], data[1][i], true)
        && data[2][2u * i + 1u] == pd_dot(data[0][i], data[1][i], false))
      continue;

    if (!bad++)
      fprintf(stderr, "packed dots on %s: %08x . %08x: %d, %u, expected %d, %u\n", backend, data[0][i], data[1][i],
              (int32_t)data[2][2u * i], data[2][2u * i + 1u], (int32_t)pd_dot(data[0][i], data[1][i], true),
              pd_dot(data[0][i], data[1][i], false));
  }

  if (bad)
    fprintf(stderr, "packed dots on %s: %u of %u rows wrong\n", backend, bad, (uint32_t)PD_ROWS);

  ok = bad == 0u;

cleanup:
  if (step)
    fprintf(stderr, "packed dots on %s: %s failed\n", backend, step);
  if (command)
    GPUDiscardCommandBuffer(command);
  GPUDestroyFence(fence);
  GPUDestroyBindGroup(group);

  for (i = 0u; i < PD_BINDINGS; i++)
    GPUDestroyBuffer(buffers[i]);

  GPUDestroyComputePipeline(pipeline);
  GPUDestroyShaderLayout(layout);
  GPUDestroyShaderLibrary(library);
  return ok;
}

int
main(int argc, char **argv) {
  static const GPUFeature compute      = GPU_FEATURE_COMPUTE;
  GPUInstanceCreateInfo   instanceInfo = {0};
  GPUDeviceCreateInfo     deviceInfo   = {0};
  GPUInstance            *instance     = NULL;
  GPUAdapter             *adapter      = NULL;
  GPUDevice              *device       = NULL;
  void                   *bytecode     = NULL;
  uint64_t                size;
  uint32_t                round;
  bool                    native, ok = false;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <packed_dots.us>\n", argv[0]);
    return 2;
  }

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
    puts("packed dots: no adapter");
    return 77;
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = &compute;
  deviceInfo.required.featureCount = 1u;

  if (!(bytecode = gpu_test_read_file(argv[2], &size))
      || gpu_test_create_device(adapter, &deviceInfo, &device) != GPU_OK || !device) {
    fprintf(stderr, "packed dots on %s: no bytecode or device\n", argv[1]);
    goto cleanup;
  }

  native = device->uslIntegerDot;

  if (instanceInfo.preferredBackend != GPU_BACKEND_VULKAN) {
    ok = pd_run(argv[1], device, bytecode, size);
  } else {
    pdNewLibrary                               = device->_api->library.newLibraryWithBinary;
    device->_api->library.newLibraryWithBinary = pd_new_library;

    /* the device's own dots, then as on a device without them */
    for (round = 0u, ok = true; round < (native ? 2u : 1u); round++) {
      device->uslIntegerDot = native && round == 0u;
      pdModules             = pdSigned = pdUnsigned = 0u;
      ok                   &= pd_run(argv[1], device, bytecode, size);

      if (!pdModules || (pdSigned != 0u) != device->uslIntegerDot || (pdUnsigned != 0u) != device->uslIntegerDot) {
        fprintf(stderr, "packed dots on vulkan: %u modules, %u OpSDot, %u OpUDot, expected %s\n", pdModules, pdSigned,
                pdUnsigned, device->uslIntegerDot ? "both" : "neither");
        ok = false;
      }
    }

    device->_api->library.newLibraryWithBinary = pdNewLibrary;
  }

  printf("packed dots on %s, OpSDot/OpUDot=%u: %s\n", argv[1], (unsigned)native, ok ? "pass" : "fail");

cleanup:
  GPUDestroyDevice(device);
  free(bytecode);
  GPUDestroyInstance(instance);
  return ok ? 0 : 1;
}
