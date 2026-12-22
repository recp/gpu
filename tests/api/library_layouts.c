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

/* a library has one layout a slot. entries that want two at the same one are
 * refused, and the device's error says which entries and which slot */

#include "test.h"

typedef struct LLTest {
  uint32_t reports;
  bool     named;
} LLTest;

static void
ll_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  LLTest *t = userData;

  (void)device;
  t->reports++;
  t->named = error && error->message
             && strstr(error->message, "group 0 binding 1 has one layout")
             && strstr(error->message, "'layouts_words'")
             && strstr(error->message, "'layouts_pairs'");
  if (!t->named)
    fprintf(stderr, "library layouts: reported as: %s\n", error && error->message ? error->message : "?");
}

int
main(int argc, char **argv) {
  static const GPUFeature features[] = {GPU_FEATURE_COMPUTE};

  GPUInstanceCreateInfo instanceInfo = {0};
  GPUDeviceCreateInfo   deviceInfo   = {0};
  LLTest                t            = {0};
  GPUInstance          *instance     = NULL;
  GPUAdapter           *adapter      = NULL;
  GPUDevice            *device       = NULL;
  GPUShaderLibrary     *library      = NULL;
  void                 *bytecode;
  uint64_t              size;
  GPUResult             rc;
  bool                  ok;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|dx12> <library_layouts.us>\n", argv[0]);
    return 2;
  }

  instanceInfo.chain.sType      = GPU_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instanceInfo.chain.structSize = sizeof(instanceInfo);
  instanceInfo.enableValidation = true;
  instanceInfo.preferredBackend = strcmp(argv[1], "metal") == 0  ? GPU_BACKEND_METAL
                                  : strcmp(argv[1], "dx12") == 0 ? GPU_BACKEND_DX12
                                                                 : GPU_BACKEND_VULKAN;

  if (GPUCreateInstance(&instanceInfo, &instance) != GPU_OK
      || gpu_test_request_adapter(instance, &adapter) != GPU_OK || !adapter) {
    GPUDestroyInstance(instance);
    puts("library layouts: no adapter");
    return 77;
  }

  if (!(bytecode = gpu_test_read_file(argv[2], &size))) {
    fprintf(stderr, "library layouts: %s unreadable\n", argv[2]);
    GPUDestroyInstance(instance);
    return 1;
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = features;
  deviceInfo.required.featureCount = GPU_ARRAY_LEN(features);

  ok = GPUCreateDevice(adapter, &deviceInfo, &device) == GPU_OK;
  if (ok) {
    GPUSetDeviceErrorCallback(device, ll_error, &t);
    rc = GPUCreateShaderLibraryFromUSL(device, bytecode, size, &library);
    ok = rc == GPU_ERROR_BACKEND_FAILURE && !library && t.reports == 1u && t.named;
    if (!ok)
      fprintf(stderr, "library layouts on %s: gave %d, %u reports\n", argv[1], (int)rc, t.reports);
    GPUDestroyShaderLibrary(library);
    GPUDestroyDevice(device);
  }

  free(bytecode);
  GPUDestroyInstance(instance);
  return ok ? 0 : 1;
}
