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

/*
 * a D3D12 device's native 16-bit integers reach USL (device->uslNarrowInt):
 * the HLSL GPU-C hands its backend names int16_t and uint16_t exactly where
 * the device has them and the profile is 6.2 or later; elsewhere USL keeps
 * them in 32-bit values. The uniform's shorts are read from its words both
 * ways: a constant buffer's rows place them apart from the host's offsets
 */

#if !defined(_WIN32) && !defined(WIN32) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L /* unsetenv */
#endif

#include "../../src/api/device_internal.h"
#include "../../src/backend/api/gpudef.h"

#include <us/compiler.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Case {
  uint32_t profile;
  uint8_t  bits;
  bool     native;
} Case;

static const char *dump;
static uint32_t    calls;
static bool        native16;
static bool        min16;
static bool        words;

static GPUShaderLibrary*
capture_source(GPUDevice *device, const char *source, uint64_t size, uint32_t flags) {
  FILE *file;
  char *text;

  (void)device;
  (void)flags;
  calls++;

  if (!source || !size || !(text = malloc((size_t)size + 1u)))
    return NULL;

  memcpy(text, source, (size_t)size);
  text[size] = '\0';

  native16 = strstr(text, "int16_t") && strstr(text, "uint16_t");
  min16    = strstr(text, "min16") != NULL;
  words    = !strstr(text, "Offsets");

  if (dump && (file = fopen(dump, "wb"))) {
    fwrite(text, 1u, (size_t)size, file);
    fclose(file);
  }

  free(text);

  /* the payload only: no native library */
  return NULL;
}

/* argv[2], optional: the last text is written there, for DXC */
int
main(int argc, char **argv) {
  static const Case cases[] = {
    {USL_TARGET_PROFILE_HLSL_SM_6_0, 0u,            false},
    {USL_TARGET_PROFILE_HLSL_SM_6_1, GPU_USL_INT16, false},
    {USL_TARGET_PROFILE_HLSL_SM_6_6, 0u,            false},
    {USL_TARGET_PROFILE_HLSL_SM_6_2, GPU_USL_INT16, true},
    {USL_TARGET_PROFILE_HLSL_SM_6_6, GPU_USL_INT16, true}
  };

  GPUShaderLibraryCreateInfo info   = {0};
  GPUDevice                  device = {0};
  GPUApi                     api    = {0};
  GPUShaderLibrary          *library;
  FILE                      *file;
  void                      *artifact;
  long                       size;
  uint32_t                   i;
  int                        ok = 1;

  if (argc < 2 || argc > 3 || !(file = fopen(argv[1], "rb")))
    return 1;

  if (fseek(file, 0, SEEK_END) || (size = ftell(file)) <= 0 || fseek(file, 0, SEEK_SET))
    return 1;

  artifact = malloc((size_t)size);
  dump     = argc == 3 ? argv[2] : NULL;

  if (!artifact || fread(artifact, 1u, (size_t)size, file) != (size_t)size)
    return 1;

  fclose(file);

  /* D3D12's default path: HLSL text for DXC */
#if defined(_WIN32) || defined(WIN32)
  _putenv("GPU_DX12_NATIVE_DXIL=");
#else
  unsetenv("GPU_DX12_NATIVE_DXIL");
#endif

  api.backend                      = GPU_BACKEND_DX12;
  api.library.newLibraryWithSource = capture_source;
  device._api                      = &api;
  info.chain.sType                 = GPU_STRUCTURE_TYPE_SHADER_LIBRARY_CREATE_INFO;
  info.chain.structSize            = sizeof(info);
  info.sourceKind                  = GPU_SHADER_SOURCE_USL_BYTECODE;
  info.sourceData                  = artifact;
  info.sourceSize                  = (uint64_t)size;
  info.disableDiskCache            = true;

  for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
    device.uslTargetProfile = cases[i].profile;
    device.uslNarrowInt     = cases[i].bits;
    native16                = min16 = words = false;
    calls                   = 0u;
    library                 = NULL;

    if (GPUCreateShaderLibrary(&device, &info, &library) != GPU_ERROR_BACKEND_FAILURE || library
        || calls != 1u || native16 != cases[i].native || min16 || !words) {
      fprintf(stderr, "native int16: profile %x, device bits %u: calls %u, int16_t %d (expected %d), min16 %d, "
              "uniform in words %d\n",
              cases[i].profile, cases[i].bits, calls, native16, cases[i].native, min16, words);
      ok = 0;
    }
  }

  free(artifact);
  return ok ? 0 : 1;
}
