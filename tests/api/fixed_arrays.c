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

/* a read-only array of fixed size binds as what its backend's shader declares:
 * a uniform buffer to Vulkan and D3D12, read-only storage to Metal and WebGPU.
 * an unsized array is storage and a lone struct a uniform buffer on all of
 * them. each buffer has only the usage its reflected type needs, and the
 * kernel gives the arrays' values back */

#include "test.h"
#include "../../src/api/instance_internal.h"

enum {
  FA_ROWS     = 64,
  FA_BINDINGS = 6,
  FA_OUT      = 0,
  FA_PAIRS    = 1,
  FA_WORDS    = 4,
  FA_ONE      = 5,
  FA_OFFSET   = 256 /* the pairs', one every device takes */
};

typedef struct FAPair {
  uint32_t count;
  float    bias;
} FAPair;

static const FAPair   faPairs[3]   = {{100u, 7.0f}, {200u, 11.0f}, {300u, 13.0f}};
static const float    faWeights[7] = {3.0f, 5.0f, 17.0f, 19.0f, 23.0f, 29.0f, 31.0f};
static const uint32_t faRows[2][4] = {{41u, 43u, 47u, 53u}, {59u, 61u, 67u, 71u}};
static const FAPair   faOne        = {1000u, 37.0f};

static void
fa_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  uint32_t *errors = userData;

  (void)device;
  (*errors)++;
  fprintf(stderr, "fixed arrays: %s\n", error && error->message ? error->message : "device error");
}

static GPUBindingType
fa_type(GPUBackend backend, uint32_t binding) {
  if (binding == FA_OUT)
    return GPU_BINDING_STORAGE_BUFFER;

  if (binding == FA_ONE)
    return GPU_BINDING_UNIFORM_BUFFER;

  return binding != FA_WORDS && (backend == GPU_BACKEND_VULKAN || backend == GPU_BACKEND_DX12)
           ? GPU_BINDING_UNIFORM_BUFFER
           : GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
}

static bool
fa_run(const char *name, GPUBackend backend, GPUDevice *device, const void *bytecode, uint64_t size) {
  static const uint32_t        offset           = FA_OFFSET;
  GPUShaderReflection          reflection       = {0};
  GPUComputePipelineCreateInfo pipelineInfo     = {0};
  GPUBufferCreateInfo          bufferInfo       = {0};
  GPUBindGroupCreateInfo       groupInfo        = {0};
  GPUQueueSubmitInfo           submit           = {0};
  GPUBindGroupEntry            entries[FA_BINDINGS];
  uint32_t                     words[FA_ROWS], out[FA_ROWS][4], want[4];
  uint8_t                      pairs[FA_OFFSET + sizeof(faPairs)];
  const void                  *data[FA_BINDINGS] = {out, pairs, faWeights, faRows, words, &faOne};
  static const uint32_t        sizes[FA_BINDINGS] = {sizeof(out), sizeof(pairs), sizeof(faWeights),
                                                     sizeof(faRows), sizeof(words), sizeof(faOne)};
  const GPUShaderResourceReflection *resource;
  GPUBuffer                   *buffers[FA_BINDINGS] = {0};
  GPUShaderLibrary            *library  = NULL;
  GPUShaderLayout             *layout   = NULL;
  GPUComputePipeline          *pipeline = NULL;
  GPUBindGroup                *group    = NULL;
  GPUCommandBuffer            *command  = NULL;
  GPUComputePassEncoder       *pass;
  GPUFence                    *fence    = NULL;
  GPUQueue                    *queue;
  const char                  *step;
  uint32_t                     i;
  bool                         ok = false;

  memset(entries, 0, sizeof(entries));
  memset(out, 0, sizeof(out));
  memset(pairs, 0xff, sizeof(pairs));
  memcpy(pairs + FA_OFFSET, faPairs, sizeof(faPairs));

  for (i = 0u; i < FA_ROWS; i++)
    words[i] = i * 3u;

  queue = GPUGetQueue(device, GPU_QUEUE_COMPUTE, 0u);
  queue = queue ? queue : GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);

  step = "library";

  if (GPUCreateShaderLibraryFromUSL(device, bytecode, size, &library) != GPU_OK || !library
      || GPUGetShaderReflection(library, &reflection) != GPU_OK || reflection.resourceCount != FA_BINDINGS)
    goto cleanup;

  step                        = "binding types";
  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);

  for (i = 0u; i < FA_BINDINGS; i++) {
    resource = &reflection.pResources[i];

    if (resource->binding >= FA_BINDINGS || resource->bindingType != fa_type(backend, resource->binding)
        || resource->buffer.minBindingSize == 0u || resource->buffer.minBindingSize > sizes[resource->binding]
        || resource->hasDynamicOffset != (resource->binding == FA_PAIRS)) {
      fprintf(stderr, "fixed arrays on %s: '%s' is binding type %d of %u bytes\n", name, resource->name,
              (int)resource->bindingType, (uint32_t)resource->buffer.minBindingSize);
      goto cleanup;
    }

    bufferInfo.sizeBytes = sizes[resource->binding];
    bufferInfo.usage     = GPU_BUFFER_USAGE_COPY_DST
                           | (resource->binding == FA_OUT ? GPU_BUFFER_USAGE_COPY_SRC : 0u)
                           | (resource->bindingType == GPU_BINDING_UNIFORM_BUFFER ? GPU_BUFFER_USAGE_UNIFORM
                                                                                  : GPU_BUFFER_USAGE_STORAGE);

    if (GPUCreateBuffer(device, &bufferInfo, &buffers[resource->binding]) != GPU_OK
        || GPUQueueWriteBuffer(queue, buffers[resource->binding], 0u, data[resource->binding],
                               sizes[resource->binding]) != GPU_OK)
      goto cleanup;

    entries[i].binding       = resource->binding;
    entries[i].bindingType   = resource->bindingType;
    entries[i].buffer.buffer = buffers[resource->binding];
    entries[i].buffer.size   = resource->binding == FA_PAIRS ? sizeof(faPairs) : sizes[resource->binding];
  }

  step                          = "pipeline";
  pipelineInfo.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.chain.structSize = sizeof(pipelineInfo);
  pipelineInfo.library          = library;
  pipelineInfo.entryPoint       = "fixed_arrays";
  pipelineInfo.label            = "fixed_arrays";

  if (GPUCreateShaderLayout(device, library, &layout) != GPU_OK || layout->bindGroupLayoutCount != 1u
      || !(pipelineInfo.layout = layout->pipelineLayout)
      || GPUCreateComputePipeline(device, &pipelineInfo, &pipeline) != GPU_OK)
    goto cleanup;

  step                       = "bind group";
  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = layout->bindGroupLayouts[0];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = FA_BINDINGS;

  if (GPUCreateBindGroup(device, &groupInfo, &group) != GPU_OK)
    goto cleanup;

  step = "dispatch";

  if (GPUAcquireCommandBuffer(queue, "fixed-arrays", &command) != GPU_OK
      || !(pass = GPUBeginComputePass(command, "fixed-arrays")))
    goto cleanup;

  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 0u, group, 1u, &offset);
  GPUDispatch(pass, 1u, 1u, 1u);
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
      || GPUQueueReadBuffer(queue, buffers[FA_OUT], 0u, out, sizeof(out)) != GPU_OK)
    goto cleanup;

  step = NULL;
  ok   = true;

  for (i = 0u; i < FA_ROWS && ok; i++) {
    want[0] = faPairs[i % 3u].count + (uint32_t)faPairs[(i + 1u) % 3u].bias;
    want[1] = (uint32_t)faWeights[i % 7u];
    want[2] = faRows[i & 1u][(i >> 1u) & 3u];
    want[3] = words[i] + faOne.count + (uint32_t)faOne.bias;

    if (memcmp(out[i], want, sizeof(want)) != 0) {
      fprintf(stderr, "fixed arrays on %s: row %u is %u %u %u %u, expected %u %u %u %u\n", name, i, out[i][0], out[i][1],
              out[i][2], out[i][3], want[0], want[1], want[2], want[3]);
      ok = false;
    }
  }

cleanup:
  if (step)
    fprintf(stderr, "fixed arrays on %s: %s failed\n", name, step);
  if (command)
    GPUDiscardCommandBuffer(command);
  GPUDestroyFence(fence);
  GPUDestroyBindGroup(group);

  for (i = 0u; i < FA_BINDINGS; i++)
    GPUDestroyBuffer(buffers[i]);

  GPUDestroyComputePipeline(pipeline);
  GPUDestroyShaderLayout(layout);
  GPUFreeShaderReflection(&reflection);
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
  uint32_t                errors = 0u;
  bool                    ok     = false;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <fixed_arrays.us>\n", argv[0]);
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
      || gpu_test_request_adapter(instance, &adapter) != GPU_OK || !adapter
      || !GPUIsFeatureSupported(adapter, compute)) {
    GPUDestroyInstance(instance);
    puts("fixed arrays: no adapter");
    return 77;
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = &compute;
  deviceInfo.required.featureCount = 1u;

  if (!(bytecode = gpu_test_read_file(argv[2], &size))
      || gpu_test_create_device(adapter, &deviceInfo, &device) != GPU_OK || !device) {
    fprintf(stderr, "fixed arrays on %s: no bytecode or device\n", argv[1]);
    goto cleanup;
  }

  GPUSetDeviceErrorCallback(device, fa_error, &errors);
  ok = fa_run(argv[1], instanceInfo.preferredBackend, device, bytecode, size);

  /* the validation layer's word, where it is installed */
  if (errors != 0u || instance->validationError != 0u) {
    fprintf(stderr, "fixed arrays on %s: %u device errors, validation error %u\n", argv[1], errors,
            instance->validationError);
    ok = false;
  }

  printf("fixed arrays on %s: %s\n", argv[1], ok ? "pass" : "fail");

cleanup:
  GPUDestroyDevice(device);
  free(bytecode);
  GPUDestroyInstance(instance);
  return ok ? 0 : 1;
}
