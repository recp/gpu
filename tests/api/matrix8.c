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


/* 8x8 subgroup matrices on any device that runs kernels: GPU_FEATURE_SUBGROUP_MATRIX is there, the 8x8x8 forms are
 * listed, and float, half-to-float and 8-bit-to-int multiply-adds match the CPU's exactly (every value is exact),
 * whether the device has matrices of its own or USL holds them in the subgroup's registers; a 16x16 one too, in 8x8
 * tiles where the device has none of its shape */

#include "test.h"
#include <gpu/subgroup.h>

enum {
  M8_GROUPS   = 4,
  M8_BYTES    = 4096,
  M8_BINDINGS = 8
};

typedef struct M8Test {
  const char       *backend;
  GPUDevice        *device;
  GPUQueue         *queue;
  GPUShaderLibrary *library;
  GPUShaderLayout  *layout;
  GPUBuffer        *buffers[M8_BINDINGS];
  GPUBindGroup     *group;
  uint32_t          failures;
} M8Test;

static void
m8_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  M8Test *t = userData;

  (void)device;
  t->failures++;
  fprintf(stderr, "matrix8 on %s: device error: %s\n", t->backend, error && error->message ? error->message : "?");
}

/* a half's bits for a float a half holds exactly */
static uint16_t
m8_half(float value) {
  uint32_t bits;

  memcpy(&bits, &value, sizeof(bits));

  if ((bits & 0x7fffffffu) == 0u)
    return (uint16_t)(bits >> 16);

  return (uint16_t)((bits >> 16 & 0x8000u) | (((bits >> 23 & 0xffu) - 112u) << 10) | (bits >> 13 & 0x3ffu));
}

static float
m8_a(uint32_t g, uint32_t i, uint32_t k) {
  return (float)((int)((i * 7u + k * 3u + g) % 9u) - 4);
}

static float
m8_b(uint32_t g, uint32_t k, uint32_t j) {
  return (float)((int)((k * 5u + j * 2u + g) % 7u) - 3);
}

/* one buffer per binding, one bind group for every kernel */
static bool
m8_setup(M8Test *t) {
  GPUBufferCreateInfo    bufferInfo = {0};
  GPUBindGroupCreateInfo groupInfo  = {0};
  GPUBindGroupEntry      entries[M8_BINDINGS];
  uint32_t               i;

  memset(entries, 0, sizeof(entries));
  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.sizeBytes        = M8_BYTES;
  bufferInfo.usage            = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;

  for (i = 0u; i < M8_BINDINGS; i++) {
    if (GPUCreateBuffer(t->device, &bufferInfo, &t->buffers[i]) != GPU_OK)
      return false;

    entries[i].binding       = i;
    entries[i].bindingType   = GPU_BINDING_STORAGE_BUFFER;
    entries[i].buffer.buffer = t->buffers[i];
    entries[i].buffer.size   = M8_BYTES;
  }

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = t->layout->bindGroupLayouts[0];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = M8_BINDINGS;

  return GPUCreateBindGroup(t->device, &groupInfo, &t->group) == GPU_OK;
}

/* the entry run over M8_GROUPS groups: a, b and out written at their bindings first, out read back */
static bool
m8_run(M8Test *t, const char *entry, uint32_t bindA, const void *a, const void *b, uint32_t bindOut, void *out) {
  GPUComputePipelineCreateInfo info    = {0};
  GPUQueueSubmitInfo           submit  = {0};
  GPUComputePipeline          *pipeline = NULL;
  GPUCommandBuffer            *command = NULL;
  GPUComputePassEncoder       *pass;
  GPUFence                    *fence   = NULL;
  GPUResult                    result;
  bool                         ok      = false;

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = t->layout->pipelineLayout;
  info.library          = t->library;
  info.entryPoint       = entry;
  info.label            = entry;

  if ((result = GPUCreateComputePipeline(t->device, &info, &pipeline)) != GPU_OK) {
    fprintf(stderr, "matrix8 on %s: %s's pipeline failed (%d)\n", t->backend, entry, (int)result);
    return false;
  }

  if (GPUQueueWriteBuffer(t->queue, t->buffers[bindA], 0u, a, M8_BYTES) != GPU_OK
      || GPUQueueWriteBuffer(t->queue, t->buffers[bindA + 1u], 0u, b, M8_BYTES) != GPU_OK
      || GPUQueueWriteBuffer(t->queue, t->buffers[bindOut], 0u, out, M8_BYTES) != GPU_OK
      || GPUAcquireCommandBuffer(t->queue, "matrix8", &command) != GPU_OK
      || !(pass = GPUBeginComputePass(command, "matrix8"))) {
    fprintf(stderr, "matrix8 on %s: %s's setup failed\n", t->backend, entry);
    goto cleanup;
  }

  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 0u, t->group, 0u, NULL);
  GPUDispatch(pass, M8_GROUPS, 1u, 1u);
  GPUEndComputePass(pass);

  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;

  if (GPUCreateFence(t->device, NULL, &fence) != GPU_OK || !(submit.fence = fence)
      || GPUQueueSubmit(t->queue, &submit) != GPU_OK) {
    fprintf(stderr, "matrix8 on %s: %s's submit failed\n", t->backend, entry);
    goto cleanup;
  }

  command = NULL;

  if (GPUWaitFence(fence, UINT64_C(5000000000)) != GPU_OK
      || GPUQueueReadBuffer(t->queue, t->buffers[bindOut], 0u, out, M8_BYTES) != GPU_OK) {
    fprintf(stderr, "matrix8 on %s: %s's readback failed\n", t->backend, entry);
    goto cleanup;
  }

  ok = true;

cleanup:
  if (command)
    GPUDiscardCommandBuffer(command);
  GPUDestroyFence(fence);
  GPUDestroyComputePipeline(pipeline);
  return ok;
}

/* out = C + 2 A B: A row-major, B column-major, C loaded */
static void
m8_float(M8Test *t) {
  static float a[M8_BYTES / 4u], b[M8_BYTES / 4u], out[M8_BYTES / 4u];
  uint32_t     g, i, j, k, bad = 0u;
  float        want;

  memset(out, 0, sizeof(out));

  for (g = 0u; g < M8_GROUPS; g++) {
    for (i = 0u; i < 8u; i++) {
      for (j = 0u; j < 8u; j++) {
        a[g * 64u + i * 8u + j] = m8_a(g, i, j);
        b[g * 64u + j * 8u + i] = m8_b(g, i, j);
        out[g * 64u + i * 8u + j] = (float)((int)((i + 2u * j + g) % 5u) - 2);
      }
    }
  }

  if (!m8_run(t, "m8_float", 0u, a, b, 2u, out)) {
    t->failures++;
    return;
  }

  for (g = 0u; g < M8_GROUPS; g++) {
    for (i = 0u; i < 8u; i++) {
      for (j = 0u; j < 8u; j++) {
        for (want = (float)((int)((i + 2u * j + g) % 5u) - 2), k = 0u; k < 8u; k++)
          want += 2.0f * m8_a(g, i, k) * m8_b(g, k, j);

        bad += out[g * 64u + i * 8u + j] != want;
      }
    }
  }

  if (bad) {
    fprintf(stderr, "matrix8 on %s: m8_float: %u of %u wrong\n", t->backend, bad, M8_GROUPS * 64u);
    t->failures++;
  }
}

/* out = g / 4 + A B, halves into floats: A column-major, B row-major, out column-major */
static void
m8_half_float(M8Test *t) {
  static uint16_t a[M8_BYTES / 2u], b[M8_BYTES / 2u];
  static float    out[M8_BYTES / 4u];
  uint32_t        g, i, j, k, bad = 0u;
  float           want;

  memset(out, 0, sizeof(out));

  for (g = 0u; g < M8_GROUPS; g++) {
    for (i = 0u; i < 8u; i++) {
      for (j = 0u; j < 8u; j++) {
        a[g * 64u + j * 8u + i] = m8_half(m8_a(g, i, j));
        b[g * 64u + i * 8u + j] = m8_half(m8_b(g, i, j));
      }
    }
  }

  if (!m8_run(t, "m8_half_float", 3u, a, b, 2u, out)) {
    t->failures++;
    return;
  }

  for (g = 0u; g < M8_GROUPS; g++) {
    for (i = 0u; i < 8u; i++) {
      for (j = 0u; j < 8u; j++) {
        for (want = (float)g * 0.25f, k = 0u; k < 8u; k++)
          want += m8_a(g, i, k) * m8_b(g, k, j);

        bad += out[g * 64u + j * 8u + i] != want;
      }
    }
  }

  if (bad) {
    fprintf(stderr, "matrix8 on %s: m8_half_float: %u of %u wrong\n", t->backend, bad, M8_GROUPS * 64u);
    t->failures++;
  }
}

/* chars into ints (every byte value) and uchars into ints */
static void
m8_char(M8Test *t) {
  static int8_t  a[M8_BYTES];
  static uint8_t b[M8_BYTES];
  static int32_t out[M8_BYTES / 4u];
  uint32_t       g, i, j, k, n, bad = 0u;
  int32_t        want, wantU;

  memset(out, 0, sizeof(out));

  for (n = 0u; n < 512u; n++) {
    a[n] = (int8_t)(int)((n * 37u + 11u) % 256u - 128u);
    b[n] = (uint8_t)((n * 53u + 7u) % 256u);
  }

  if (!m8_run(t, "m8_char", 5u, a, b, 7u, out)) {
    t->failures++;
    return;
  }

  for (g = 0u; g < M8_GROUPS; g++) {
    for (i = 0u; i < 8u; i++) {
      for (j = 0u; j < 8u; j++) {
        for (want = (int32_t)g - 3, wantU = 7, k = 0u; k < 8u; k++) {
          want += a[g * 64u + i * 8u + k] * a[256u + g * 64u + j * 8u + k];
          wantU += b[g * 64u + i * 8u + k] * b[256u + g * 64u + k * 8u + j];
        }

        bad += out[g * 128u + i * 8u + j] != want;
        bad += out[g * 128u + 64u + j * 8u + i] != wantU;
      }
    }
  }

  if (bad) {
    fprintf(stderr, "matrix8 on %s: m8_char: %u of %u wrong\n", t->backend, bad, M8_GROUPS * 128u);
    t->failures++;
  }
}

/* out = g / 2 + A B over 16x16 (8x8 tiles where the device has no 16x16 of its own): A row-major, B column-major */
static void
m16_half_float(M8Test *t) {
  static uint16_t a[M8_BYTES / 2u], b[M8_BYTES / 2u];
  static float    out[M8_BYTES / 4u];
  uint32_t        g, i, j, k, bad = 0u;
  float           want;

  memset(out, 0, sizeof(out));

  for (g = 0u; g < M8_GROUPS; g++) {
    for (i = 0u; i < 16u; i++) {
      for (j = 0u; j < 16u; j++) {
        a[g * 256u + i * 16u + j] = m8_half(m8_a(g, i, j));
        b[g * 256u + j * 16u + i] = m8_half(m8_b(g, i, j));
      }
    }
  }

  if (!m8_run(t, "m16_half_float", 3u, a, b, 2u, out)) {
    t->failures++;
    return;
  }

  for (g = 0u; g < M8_GROUPS; g++) {
    for (i = 0u; i < 16u; i++) {
      for (j = 0u; j < 16u; j++) {
        for (want = (float)g * 0.5f, k = 0u; k < 16u; k++)
          want += m8_a(g, i, k) * m8_b(g, k, j);

        bad += out[g * 256u + i * 16u + j] != want;
      }
    }
  }

  if (bad) {
    fprintf(stderr, "matrix8 on %s: m16_half_float: %u of %u wrong\n", t->backend, bad, M8_GROUPS * 256u);
    t->failures++;
  }
}

/* the eight 8x8x8 forms, listed for compute kernels */
static bool
m8_listed(const GPUAdapter *adapter) {
  GPUSubgroupMatrixPropertiesEXT properties[256];
  uint32_t                       count = GPU_ARRAY_LEN(properties), i, forms = 0u;

  if (GPUGetSubgroupMatrixPropertiesEXT(adapter, &count, properties) != GPU_OK)
    return false;

  for (i = 0u; i < count; i++) {
    const GPUSubgroupMatrixPropertiesEXT *p = &properties[i];

    if (p->m != 8u || p->n != 8u || p->k != 8u || p->aType != p->bType || p->cType != p->resultType
        || !(p->stages & GPU_SHADER_STAGE_COMPUTE_BIT))
      continue;

    forms |= p->aType == GPU_SUBGROUP_MATRIX_COMPONENT_F16_EXT && p->cType == GPU_SUBGROUP_MATRIX_COMPONENT_F16_EXT ? 1u
             : p->aType == GPU_SUBGROUP_MATRIX_COMPONENT_F16_EXT && p->cType == GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT ? 2u
             : p->aType == GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT && p->cType == GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT ? 4u
             : p->aType == GPU_SUBGROUP_MATRIX_COMPONENT_I8_EXT && p->cType == GPU_SUBGROUP_MATRIX_COMPONENT_I32_EXT ? 8u
             : p->aType == GPU_SUBGROUP_MATRIX_COMPONENT_U8_EXT && p->cType == GPU_SUBGROUP_MATRIX_COMPONENT_I32_EXT ? 16u
             : p->aType == GPU_SUBGROUP_MATRIX_COMPONENT_I32_EXT && p->cType == GPU_SUBGROUP_MATRIX_COMPONENT_I32_EXT ? 32u
             : p->aType == GPU_SUBGROUP_MATRIX_COMPONENT_I8_EXT && p->cType == GPU_SUBGROUP_MATRIX_COMPONENT_I8_EXT ? 64u
             : p->aType == GPU_SUBGROUP_MATRIX_COMPONENT_U8_EXT && p->cType == GPU_SUBGROUP_MATRIX_COMPONENT_U8_EXT ? 128u
                                                                                                                    : 0u;
  }

  return forms == 0xffu;
}

int
main(int argc, char **argv) {
  static const GPUFeature optional[] = {GPU_FEATURE_SHADER_F16, GPU_FEATURE_SUBGROUPS};
  GPUInstanceCreateInfo instanceInfo = {0};
  GPUDeviceCreateInfo   deviceInfo   = {0};
  GPUFeature            features[2u + GPU_ARRAY_LEN(optional)];
  M8Test                t            = {0};
  GPUInstance          *instance     = NULL;
  GPUAdapter           *adapter      = NULL;
  void                 *bytecode     = NULL;
  uint64_t              size;
  uint32_t              i, count;
  GPUResult             result;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <matrix8.us>\n", argv[0]);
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
    puts("matrix8: no adapter");
    return 77;
  }

  /* wherever kernels run */
  if (!GPUIsFeatureSupported(adapter, GPU_FEATURE_SUBGROUP_MATRIX) || !m8_listed(adapter)) {
    fprintf(stderr, "matrix8 on %s: 8x8 subgroup matrices not offered\n", t.backend);
    GPUDestroyInstance(instance);
    return 1;
  }

  features[0] = GPU_FEATURE_COMPUTE;
  features[1] = GPU_FEATURE_SUBGROUP_MATRIX;

  for (i = 0u, count = 2u; i < GPU_ARRAY_LEN(optional); i++) {
    if (GPUIsFeatureSupported(adapter, optional[i]))
      features[count++] = optional[i];
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = features;
  deviceInfo.required.featureCount = count;

  if (!(bytecode = gpu_test_read_file(argv[2], &size))
      || gpu_test_create_device(adapter, &deviceInfo, &t.device) != GPU_OK || !t.device) {
    fprintf(stderr, "matrix8 on %s: no bytecode or device\n", t.backend);
    free(bytecode);
    GPUDestroyInstance(instance);
    return 1;
  }

  GPUSetDeviceErrorCallback(t.device, m8_error, &t);
  t.queue = GPUGetQueue(t.device, GPU_QUEUE_COMPUTE, 0u);
  t.queue = t.queue ? t.queue : GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);
  result  = GPUCreateShaderLibraryFromUSL(t.device, bytecode, size, &t.library);

  if (result != GPU_OK || !t.library || GPUCreateShaderLayout(t.device, t.library, &t.layout) != GPU_OK
      || t.layout->bindGroupLayoutCount != 1u || !m8_setup(&t)) {
    fprintf(stderr, "matrix8 on %s: library (%d), layout or bind group failed\n", t.backend, (int)result);
    t.failures++;
  } else {
    m8_float(&t);
    m8_half_float(&t);
    m8_char(&t);
    m16_half_float(&t);
  }

  printf("matrix8 on %s, subgroups=%u f16=%u: %s\n", t.backend,
         (unsigned)GPUIsFeatureEnabled(t.device, GPU_FEATURE_SUBGROUPS),
         (unsigned)GPUIsFeatureEnabled(t.device, GPU_FEATURE_SHADER_F16), t.failures ? "fail" : "pass");
  GPUDestroyBindGroup(t.group);

  for (i = 0u; i < M8_BINDINGS; i++)
    GPUDestroyBuffer(t.buffers[i]);

  GPUDestroyShaderLayout(t.layout);
  GPUDestroyShaderLibrary(t.library);
  GPUDestroyDevice(t.device);
  free(bytecode);
  GPUDestroyInstance(instance);
  return t.failures ? 1 : 0;
}
