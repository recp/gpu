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

/* what a device says GPU-C emulates (GPULimits.emulated, imageblockFragments,
 * GPUSubgroupMatrixPropertiesEXT.emulated): each backend's own answers, and
 * the test switches turning the device's own off (GPU_DESCRIPTOR_INDEXING=
 * bounded and GPU_SUBGROUPS=0 here; GPU_RASTER_ORDER=0, which Vulkan reads
 * with its adapters, from the run's environment) turning the bits on */

#include "test.h"

#include <stdbool.h>

static const char *ef_backend;
static uint32_t    ef_failures;

#define EF_CHECK(cond, ...) do { \
  if (!(cond)) { \
    fprintf(stderr, "emulation flags on %s: ", ef_backend); \
    fprintf(stderr, __VA_ARGS__); \
    fputc('\n', stderr); \
    ef_failures++; \
  } \
} while (0)

/* a test switch GPU-C reads (NULL: gone) */
static void
ef_env(const char *name, const char *value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value)
    setenv(name, value, 1);
  else
    unsetenv(name);
#endif
}

/* a device with the wanted features its adapter has, made under env=value (NULL: as it is) */
static GPUDevice *
ef_device(GPUAdapter *adapter, const GPUFeature *wanted, uint32_t count, const char *env, const char *value) {
  GPUDeviceCreateInfo info = {0};
  GPUFeature          features[8];
  GPUDevice          *device = NULL;
  uint32_t            i, n;

  for (i = 0u, n = 0u; i < count && n < 8u; i++)
    if (GPUIsFeatureSupported(adapter, wanted[i]))
      features[n++] = wanted[i];

  if (env)
    ef_env(env, value);
  info.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  info.chain.structSize      = sizeof(info);
  info.required.pFeatures    = features;
  info.required.featureCount = n;
  if (gpu_test_create_device(adapter, &info, &device) != GPU_OK)
    device = NULL;
  if (env)
    ef_env(env, NULL);
  return device;
}

static GPULimits
ef_limits(GPUDevice *device) {
  GPUDeviceCapabilities caps = {0};

  EF_CHECK(GPUGetDeviceCapabilities(device, &caps) == GPU_OK, "no device capabilities");
  return caps.limits;
}

/* the bits every device's answer keeps, whatever its backend */
static void
ef_common(GPUDevice *device, const char *round) {
  GPULimits l = ef_limits(device);

  EF_CHECK(!(l.emulated & ~(GPUEmulationFlags)0x1fu), "%s: unknown bits 0x%x", round, (unsigned)l.emulated);
  EF_CHECK(!(l.emulated & GPU_EMULATION_COMPARE_LEVEL_BIT) || (l.emulated & GPU_EMULATION_DESCRIPTOR_INDEXING_BIT),
           "%s: compares at a level emulated without descriptor indexing", round);
  EF_CHECK(GPUIsFeatureEnabled(device, GPU_FEATURE_DESCRIPTOR_INDEXING)
             || !(l.emulated & (GPU_EMULATION_DESCRIPTOR_INDEXING_BIT | GPU_EMULATION_COMPARE_LEVEL_BIT)),
           "%s: descriptor indexing emulated but off", round);
  EF_CHECK(GPUIsFeatureEnabled(device, GPU_FEATURE_SUBGROUP_MATRIX) || !(l.emulated & GPU_EMULATION_SUBGROUP_MATRIX_BIT),
           "%s: subgroup matrices emulated but off", round);
  EF_CHECK(GPUIsFeatureEnabled(device, GPU_FEATURE_IMAGEBLOCKS)
             || (!(l.emulated & GPU_EMULATION_IMAGEBLOCKS_BIT) && !l.imageblockFragments),
           "%s: imageblocks named but off", round);
}

/* the shapes: the device's own first, the ones in registers after; every one in registers where kernels are one
   lane wide */
static uint32_t
ef_shapes(GPUAdapter *adapter, bool oneLane, const char *round) {
  GPUSubgroupMatrixPropertiesEXT shapes[64];
  uint32_t                       count = 64u, i, own = 0u;
  bool                           past  = false;

  if (GPUGetSubgroupMatrixPropertiesEXT(adapter, &count, shapes) != GPU_OK)
    return 0u;

  for (i = 0u; i < count && i < 64u; i++) {
    EF_CHECK(!past || shapes[i].emulated, "%s: shape %u (%ux%ux%u) the device's own after one in registers", round, i,
             shapes[i].m, shapes[i].n, shapes[i].k);
    EF_CHECK(!oneLane || shapes[i].emulated, "%s: shape %u (%ux%ux%u) not in registers with kernels one lane wide",
             round, i, shapes[i].m, shapes[i].n, shapes[i].k);
    past |= shapes[i].emulated;
    own  += !shapes[i].emulated;
  }

  printf("  %s: %u shapes, %u the device's own\n", round, count, own);
  return own;
}

int
main(int argc, char **argv) {
  static const GPUFeature   features[] = {GPU_FEATURE_DESCRIPTOR_INDEXING, GPU_FEATURE_SUBGROUPS,
                                          GPU_FEATURE_SUBGROUP_MATRIX, GPU_FEATURE_TILE_SHADERS,
                                          GPU_FEATURE_IMAGEBLOCKS};
  GPUInstanceCreateInfo     instanceInfo = {0};
  GPUAdapterCapabilities    adapterCaps  = {0};
  GPUInstance              *instance     = NULL;
  GPUAdapter               *adapter      = NULL;
  GPUDevice                *device       = NULL, *plain = NULL;
  GPULimits                 l;
  GPUBackend                backend;
  uint32_t                  own;
  bool                      webgpu, metal, dx12, vulkan;

  if (argc != 2) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12>\n", argv[0]);
    return 2;
  }

  ef_backend                    = argv[1];
  metal                         = strcmp(argv[1], "metal") == 0;
  webgpu                        = strcmp(argv[1], "webgpu") == 0;
  dx12                          = strcmp(argv[1], "dx12") == 0;
  vulkan                        = !metal && !webgpu && !dx12;
  backend                       = metal ? GPU_BACKEND_METAL : webgpu ? GPU_BACKEND_WEBGPU
                                  : dx12 ? GPU_BACKEND_DX12 : GPU_BACKEND_VULKAN;
  instanceInfo.chain.sType      = GPU_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instanceInfo.chain.structSize = sizeof(instanceInfo);
  instanceInfo.enableValidation = true;
  instanceInfo.preferredBackend = backend;

  if (GPUCreateInstance(&instanceInfo, &instance) != GPU_OK
      || gpu_test_request_adapter(instance, &adapter) != GPU_OK || !adapter) {
    GPUDestroyInstance(instance);
    puts("emulation flags: no adapter");
    return 77;
  }

  /* an adapter names none: they are a device's */
  EF_CHECK(GPUGetAdapterCapabilities(adapter, &adapterCaps) == GPU_OK && adapterCaps.limits.emulated == 0u
             && !adapterCaps.limits.imageblockFragments,
           "the adapter names emulations");

  /* a device with none of the features: only the integer samples, which need none */
  if (!(plain = ef_device(adapter, NULL, 0u, NULL, NULL))) {
    fprintf(stderr, "emulation flags on %s: no device\n", ef_backend);
    GPUDestroyInstance(instance);
    return 1;
  }
  ef_common(plain, "plain");
  l = ef_limits(plain);
  EF_CHECK((l.emulated & ~GPU_EMULATION_INTEGER_SAMPLES_BIT) == 0u, "plain: 0x%x", (unsigned)l.emulated);
  EF_CHECK(!(webgpu || metal || vulkan) || ((l.emulated & GPU_EMULATION_INTEGER_SAMPLES_BIT) != 0u) == webgpu,
           "plain: integer samples %s", (l.emulated & GPU_EMULATION_INTEGER_SAMPLES_BIT) ? "emulated" : "native");

  /* every feature it has */
  if ((device = ef_device(adapter, features, GPU_ARRAY_LEN(features), NULL, NULL))) {
    ef_common(device, "full");
    l = ef_limits(device);
    printf("  full: emulated 0x%x, imageblock fragments %d\n", (unsigned)l.emulated, (int)l.imageblockFragments);
    EF_CHECK(!webgpu || !GPUIsFeatureEnabled(device, GPU_FEATURE_DESCRIPTOR_INDEXING)
               || (l.emulated & (GPU_EMULATION_DESCRIPTOR_INDEXING_BIT | GPU_EMULATION_COMPARE_LEVEL_BIT))
                    == (GPU_EMULATION_DESCRIPTOR_INDEXING_BIT | GPU_EMULATION_COMPARE_LEVEL_BIT),
             "full: WebGPU's descriptor arrays not its cases");
    EF_CHECK(!GPUIsFeatureEnabled(device, GPU_FEATURE_IMAGEBLOCKS)
               || ((l.emulated & GPU_EMULATION_IMAGEBLOCKS_BIT) != 0u) == !metal,
             "full: imageblocks %s on %s", (l.emulated & GPU_EMULATION_IMAGEBLOCKS_BIT) ? "emulated" : "native",
             ef_backend);
    EF_CHECK(!metal || !GPUIsFeatureEnabled(device, GPU_FEATURE_IMAGEBLOCKS) || l.imageblockFragments,
             "full: Metal's tile memory without fragments");
    /* every matrix in registers just where no shape is the device's own */
    own = ef_shapes(adapter, !(l.subgroupStages & GPU_SHADER_STAGE_COMPUTE_BIT), "full");
    EF_CHECK(!GPUIsFeatureEnabled(device, GPU_FEATURE_SUBGROUP_MATRIX)
               || ((l.emulated & GPU_EMULATION_SUBGROUP_MATRIX_BIT) != 0u) == (own == 0u),
             "full: matrices %s with %u shapes the device's own",
             (l.emulated & GPU_EMULATION_SUBGROUP_MATRIX_BIT) ? "emulated" : "native", own);
    GPUDestroyDevice(device);
  }

  /* the switches: descriptor arrays by their cases, kernels one lane wide, no fragment ordering */
  if (!webgpu && (device = ef_device(adapter, features, 1u, "GPU_DESCRIPTOR_INDEXING", "bounded"))) {
    ef_common(device, "bounded");
    l = ef_limits(device);
    EF_CHECK(!GPUIsFeatureEnabled(device, GPU_FEATURE_DESCRIPTOR_INDEXING) || (l.emulated & GPU_EMULATION_DESCRIPTOR_INDEXING_BIT),
             "bounded: descriptor indexing not emulated");
    GPUDestroyDevice(device);
  }

  ef_env("GPU_SUBGROUPS", "0");
  if ((device = ef_device(adapter, features + 1u, 2u, NULL, NULL))) {
    ef_common(device, "one lane");
    l = ef_limits(device);
    EF_CHECK(!(l.subgroupStages & GPU_SHADER_STAGE_COMPUTE_BIT), "one lane: kernels' subgroups still the device's");
    EF_CHECK(!GPUIsFeatureEnabled(device, GPU_FEATURE_SUBGROUP_MATRIX) || (l.emulated & GPU_EMULATION_SUBGROUP_MATRIX_BIT),
             "one lane: matrices not emulated");
    ef_shapes(adapter, true, "one lane");
    GPUDestroyDevice(device);
  }
  ef_env("GPU_SUBGROUPS", NULL);

  /* no interlock: tile kernels alone */
  if ((vulkan || dx12) && getenv("GPU_RASTER_ORDER") && getenv("GPU_RASTER_ORDER")[0] == '0'
      && (device = ef_device(adapter, features + 3u, 2u, NULL, NULL))) {
    ef_common(device, "unordered");
    l = ef_limits(device);
    EF_CHECK(!l.imageblockFragments, "unordered: fragments still take imageblocks");
    EF_CHECK(!GPUIsFeatureEnabled(device, GPU_FEATURE_IMAGEBLOCKS) || (l.emulated & GPU_EMULATION_IMAGEBLOCKS_BIT),
             "unordered: imageblocks not emulated");
    GPUDestroyDevice(device);
  }

  GPUDestroyDevice(plain);
  GPUDestroyInstance(instance);
  printf("emulation flags on %s: %s\n", ef_backend, ef_failures ? "fail" : "pass");
  return ef_failures ? 1 : 0;
}
