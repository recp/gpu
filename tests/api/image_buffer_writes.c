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
 * write-only storage textures of formats a device may have no storage
 * texture of at all (webgpu's tier-one formats without texture-formats-tier1;
 * bgra8unorm without bgra8unorm-storage; GPU_WEBGPU_TEXTURE_TIERS=0 hides
 * them, GPU_IMAGE_BUFFERS=2 emulates every format's writes): r8unorm, an
 * r8unorm array, rg8snorm, r16float, rgb10a2unorm, rg11b10ufloat and
 * bgra8unorm written by one kernel, a third of their texels left as
 * uploaded, then the r8unorm and bgra8unorm images read by a later kernel.
 * every texel is checked exactly, so the native and emulated runs agree bit
 * for bit.
 *   gpu-image-buffer-writes-test <metal|vulkan|webgpu> <native|emulated|any> <image_buffer_writes{,_read}.us>
 */

#include "test.h"
#include "../../src/api/texture_internal.h"

#include <math.h>

enum {
  IBW_W      = 13u, /* odd: words hold texels of two rows' ends */
  IBW_H      = 5u,
  IBW_LAYERS = 2u,
  IBW_ROW    = 256u,
  IBW_SLOT   = IBW_ROW * 16u,
  IBW_IMAGES = 7u,
  IBW_TEXELS = IBW_W * IBW_H
};

typedef struct IBWTest {
  GPUDevice          *device;
  GPUQueue           *queue;
  GPUShaderLibrary   *libraries[2];
  GPUShaderLayout    *layouts[2];
  GPUComputePipeline *writes, *read;
  GPUBuffer          *out, *readback;
  GPUTexture         *textures[IBW_IMAGES];
  GPUTextureView     *views[IBW_IMAGES + 1u]; /* the last: the read kernel's of the first */
  GPUBindGroup       *groups[2];
} IBWTest;

static const GPUFormat ibw_formats[IBW_IMAGES] = {
  GPU_FORMAT_R8_UNORM, GPU_FORMAT_R8_UNORM, GPU_FORMAT_RG8_SNORM,
  GPU_FORMAT_R16_FLOAT, GPU_FORMAT_RGB10A2_UNORM, GPU_FORMAT_RG11B10_UFLOAT, GPU_FORMAT_BGRA8_UNORM
};

static const uint32_t ibw_bytes[IBW_IMAGES] = {1u, 1u, 2u, 2u, 4u, 4u, 4u};

/* ---------------------------------------------------------------------------
 * the texels: uploaded, and what the kernel writes over two thirds of them
 * ------------------------------------------------------------------------- */

static bool
ibw_written(uint32_t x, uint32_t y) {
  return (x + y) % 3u != 0u;
}

/* small floats this test's values hold exactly */

static uint32_t
ibw_small(float value, uint32_t mant) {
  int   exp;
  float frac;

  if (value == 0.0f)
    return 0u;

  frac = frexpf(fabsf(value), &exp); /* value = frac * 2^exp, frac in [0.5, 1) */

  return ((uint32_t)(exp - 1 + 15) << mant) | (uint32_t)ldexpf(frac * 2.0f - 1.0f, (int)mant);
}

static uint32_t
ibw_half(float value) {
  return ibw_small(value, 10u) | (signbit(value) ? 0x8000u : 0u);
}

static void
ibw_texel(uint32_t image, uint32_t x, uint32_t y, uint32_t layer, bool written, uint8_t out[4]) {
  uint32_t v;
  int8_t   s[2];

  memset(out, 0, 4u);

  switch (image) {
    case 0u:
      out[0] = (uint8_t)(written ? (x * 19u + y * 7u) % 256u : (x * 3u + y * 5u + 1u) % 256u);
      break;
    case 1u:
      out[0] = (uint8_t)(written ? (x * 5u + y * 11u + layer * 40u) % 256u : (x + y * 13u + layer * 90u + 7u) % 256u);
      break;
    case 2u:
      s[0] = (int8_t)(written ? (int)x * 9 - 50 : (int)x - 6);
      s[1] = (int8_t)(written ? (int)y * 20 - 40 : 100 - (int)y);
      memcpy(out, s, 2u);
      break;
    case 3u:
      v = ibw_half(written ? ((float)x - 6.0f) * 0.125f * (float)(y + 1u) : 0.5f * (float)x - 1.0f);
      memcpy(out, &v, 2u);
      break;
    case 4u:
      v = written ? (x * 70u) | ((y * 200u) << 10) | (((x + y) * 30u) << 20) | ((x % 4u) << 30)
                  : (x + 1u) | ((y + 2u) << 10) | (3u << 20) | (1u << 30);
      memcpy(out, &v, 4u);
      break;
    case 5u:
      v = written ? ibw_small(0.125f * (float)(x + y), 6u) | (ibw_small(0.25f * (float)(x + 2u * y), 6u) << 11)
                      | (ibw_small(0.5f * (float)y, 5u) << 22)
                  : ibw_small(0.5f * (float)(y + 1u), 6u) | (ibw_small(0.125f * (float)(x + 1u), 6u) << 11)
                      | (ibw_small(1.0f, 5u) << 22);
      memcpy(out, &v, 4u);
      break;
    default: /* blue, green, red, alpha in memory */
      out[0] = (uint8_t)(written ? ((x + y) * 17u) % 256u : (x * 7u + 1u) % 256u);
      out[1] = (uint8_t)(written ? (y * 41u + 3u) % 256u : (y * 29u) % 256u);
      out[2] = (uint8_t)(written ? (x * 23u) % 256u : (x + y * 3u + 11u) % 256u);
      out[3] = (uint8_t)(written ? (x * y * 13u) % 256u : 200u);
      break;
  }
}

/* ---------------------------------------------------------------------------
 * setup
 * ------------------------------------------------------------------------- */

static GPUBuffer*
ibw_buffer(GPUDevice *device, uint64_t size, GPUBufferUsageFlags usage) {
  GPUBufferCreateInfo info   = {0};
  GPUBuffer          *buffer = NULL;

  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.sizeBytes        = size;
  info.usage            = usage;

  return GPUCreateBuffer(device, &info, &buffer) == GPU_OK ? buffer : NULL;
}

static bool
ibw_library(IBWTest *t, uint32_t index, const char *path) {
  void    *bytecode;
  uint64_t size;
  bool     ok;

  if (!(bytecode = gpu_test_read_file(path, &size)))
    return false;

  ok = GPUCreateShaderLibraryFromUSL(t->device, bytecode, size, &t->libraries[index]) == GPU_OK
       && GPUCreateShaderLayout(t->device, t->libraries[index], &t->layouts[index]) == GPU_OK;
  free(bytecode);

  return ok;
}

static GPUComputePipeline*
ibw_compute(IBWTest *t, uint32_t index, const char *entry) {
  GPUComputePipelineCreateInfo info     = {0};
  GPUComputePipeline          *pipeline = NULL;

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = t->layouts[index]->pipelineLayout;
  info.library          = t->libraries[index];
  info.entryPoint       = entry;

  return GPUCreateComputePipeline(t->device, &info, &pipeline) == GPU_OK ? pipeline : NULL;
}

static bool
ibw_textures(IBWTest *t) {
  GPUTextureCreateInfo     info = {0};
  GPUTextureViewCreateInfo view = {0};
  uint32_t                 i;

  for (i = 0u; i < IBW_IMAGES; i++) {
    info.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
    info.chain.structSize = sizeof(info);
    info.dimension        = GPU_TEXTURE_DIMENSION_2D;
    info.format           = ibw_formats[i];
    info.width            = IBW_W;
    info.height           = IBW_H;
    info.depthOrLayers    = i == 1u ? IBW_LAYERS : 1u;
    info.mipLevelCount    = 1u;
    info.sampleCount      = 1u;
    info.usage            = GPU_TEXTURE_USAGE_STORAGE | GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_COPY_SRC
                            | GPU_TEXTURE_USAGE_COPY_DST;

    if (GPUCreateTexture(t->device, &info, &t->textures[i]) != GPU_OK || !t->textures[i])
      return false;

    view.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
    view.chain.structSize = sizeof(view);
    view.viewType         = i == 1u ? GPU_TEXTURE_VIEW_2D_ARRAY : GPU_TEXTURE_VIEW_2D;
    view.format           = ibw_formats[i];
    view.mipLevelCount    = 1u;
    view.arrayLayerCount  = info.depthOrLayers;

    if (GPUCreateTextureView(t->textures[i], &view, &t->views[i]) != GPU_OK || !t->views[i])
      return false;
  }

  /* the read kernel's view of the first */

  view.viewType        = GPU_TEXTURE_VIEW_2D;
  view.format          = ibw_formats[0];
  view.arrayLayerCount = 1u;

  return GPUCreateTextureView(t->textures[0], &view, &t->views[IBW_IMAGES]) == GPU_OK && t->views[IBW_IMAGES];
}

/* a group of these views at bindings 0.., the out buffer after them: each
 * typed as the shader's layout has it (a read-only image may be sampled) */

static GPUBindGroup*
ibw_group(IBWTest *t, uint32_t index, GPUTextureView *const *views, uint32_t count, bool out) {
  const GPUBindGroupLayoutEntry *layout;
  GPUBindGroupCreateInfo         info  = {0};
  GPUBindGroupEntry              entries[IBW_IMAGES + 1u];
  GPUBindGroup                  *group = NULL;
  uint32_t                       layoutCount, i, j;

  if (!(layout = GPUGetBindGroupLayoutEntries(t->layouts[index]->bindGroupLayouts[0], &layoutCount)))
    return NULL;

  memset(entries, 0, sizeof(entries));

  for (i = 0u; i < count + (out ? 1u : 0u); i++) {
    for (j = 0u; j < layoutCount && layout[j].binding != i; j++) {}

    if (j == layoutCount)
      return NULL;

    entries[i].binding     = i;
    entries[i].bindingType = layout[j].bindingType;

    if (i < count) {
      entries[i].textureView = views[i];
    } else {
      entries[i].buffer.buffer = t->out;
      entries[i].buffer.size   = IBW_TEXELS * 2u * 4u;
    }
  }

  info.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = t->layouts[index]->bindGroupLayouts[0];
  info.entryCount       = count + (out ? 1u : 0u);
  info.pEntries         = entries;

  return GPUCreateBindGroup(t->device, &info, &group) == GPU_OK ? group : NULL;
}

static bool
ibw_upload(IBWTest *t) {
  GPUTextureWriteRegion write = {0};
  uint8_t               data[IBW_W * IBW_H * IBW_LAYERS * 4u], texel[4];
  uint32_t              i, x, y, layer, layers;

  for (i = 0u; i < IBW_IMAGES; i++) {
    layers = i == 1u ? IBW_LAYERS : 1u;

    for (layer = 0u; layer < layers; layer++) {
      for (y = 0u; y < IBW_H; y++) {
        for (x = 0u; x < IBW_W; x++) {
          ibw_texel(i, x, y, layer, false, texel);
          memcpy(data + ((layer * IBW_H + y) * IBW_W + x) * ibw_bytes[i], texel, ibw_bytes[i]);
        }
      }
    }

    write.width        = IBW_W;
    write.height       = IBW_H;
    write.depth        = 1u;
    write.layerCount   = layers;
    write.bytesPerRow  = IBW_W * ibw_bytes[i];
    write.rowsPerImage = IBW_H;

    if (GPUQueueWriteTexture(t->queue, t->textures[i], &write, data, (uint64_t)IBW_W * IBW_H * layers * ibw_bytes[i])
        != GPU_OK)
      return false;
  }

  return true;
}

/* ---------------------------------------------------------------------------
 * the run
 * ------------------------------------------------------------------------- */

static void
ibw_dispatch(GPUCommandBuffer *cmdb, GPUComputePipeline *pipeline, GPUBindGroup *group) {
  GPUComputePassEncoder *pass;

  if (!(pass = GPUBeginComputePass(cmdb, "image-buffer-writes")))
    return;

  GPUBindComputePipeline(pass, pipeline);
  GPUBindComputeGroup(pass, 0u, group, 0u, NULL);
  GPUDispatch(pass, (IBW_W + 7u) / 8u, (IBW_H + 7u) / 8u, 1u);
  GPUEndComputePass(pass);
}

#define IBW_EXPECT(cond, ...)                                                                                          \
  do {                                                                                                                 \
    if (!(cond)) {                                                                                                     \
      fprintf(stderr, "image buffer writes: " __VA_ARGS__);                                                            \
      fputc('\n', stderr);                                                                                             \
      return 0;                                                                                                        \
    }                                                                                                                  \
  } while (0)

static int
ibw_run(IBWTest *t) {
  GPUBufferTextureCopyRegion region = {0};
  GPUQueueSubmitInfo         submit = {0};
  GPUTransferPassEncoder    *copy;
  GPUCommandBuffer          *cmdb  = NULL;
  GPUFence                  *fence = NULL;
  static uint8_t             readback[IBW_SLOT * IBW_IMAGES];
  uint32_t                   out[IBW_TEXELS * 2u];
  GPUTextureView            *reads[2];
  uint8_t                    want[4];
  const uint8_t             *got;
  uint32_t                   i, x, y, layer, layers;
  int                        ok;

  IBW_EXPECT(ibw_textures(t) && ibw_upload(t), "textures");
  reads[0] = t->views[IBW_IMAGES];
  reads[1] = t->views[IBW_IMAGES - 1u];
  IBW_EXPECT((t->groups[0] = ibw_group(t, 0u, t->views, IBW_IMAGES, false))
               && (t->groups[1] = ibw_group(t, 1u, reads, 2u, true)),
             "groups");
  IBW_EXPECT(GPUAcquireCommandBuffer(t->queue, "image-buffer-writes", &cmdb) == GPU_OK && cmdb, "command buffer");

  ibw_dispatch(cmdb, t->writes, t->groups[0]);
  GPUTransitionTexture(cmdb, t->textures[0], GPU_ACCESS_SHADER_WRITE, GPU_ACCESS_SHADER_READ);
  GPUTransitionTexture(cmdb, t->textures[IBW_IMAGES - 1u], GPU_ACCESS_SHADER_WRITE, GPU_ACCESS_SHADER_READ);
  ibw_dispatch(cmdb, t->read, t->groups[1]);

  for (i = 0u; i < IBW_IMAGES; i++)
    GPUTransitionTexture(cmdb, t->textures[i], GPU_ACCESS_SHADER_WRITE | GPU_ACCESS_SHADER_READ,
                         GPU_ACCESS_TRANSFER_READ);

  IBW_EXPECT((copy = GPUBeginTransferPass(cmdb, "image-buffer-writes-readback")), "transfer pass");

  for (i = 0u; i < IBW_IMAGES; i++) {
    region.texture.width      = IBW_W;
    region.texture.height     = IBW_H;
    region.texture.depth      = 1u;
    region.texture.layerCount = i == 1u ? IBW_LAYERS : 1u;
    region.bufferOffset       = (uint64_t)i * IBW_SLOT;
    region.bytesPerRow        = IBW_ROW;
    region.rowsPerImage       = IBW_H;
    GPUCopyTextureToBuffer(copy, t->textures[i], t->readback, &region);
  }

  GPUEndTransferPass(copy);

  IBW_EXPECT(GPUCreateFence(t->device, NULL, &fence) == GPU_OK, "fence");

  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.commandBufferCount = 1u;
  submit.ppCommandBuffers   = &cmdb;
  submit.fence              = fence;

  ok = GPUQueueSubmit(t->queue, &submit) == GPU_OK && GPUWaitFence(fence, UINT64_MAX) == GPU_OK
       && GPUQueueReadBuffer(t->queue, t->out, 0u, out, sizeof(out)) == GPU_OK
       && GPUQueueReadBuffer(t->queue, t->readback, 0u, readback, sizeof(readback)) == GPU_OK;
  GPUDestroyFence(fence);
  IBW_EXPECT(ok, "submission or readback");

  for (i = 0u; i < IBW_IMAGES; i++) {
    layers = i == 1u ? IBW_LAYERS : 1u;

    for (layer = 0u; layer < layers; layer++) {
      for (y = 0u; y < IBW_H; y++) {
        for (x = 0u; x < IBW_W; x++) {
          ibw_texel(i, x, y, layer, ibw_written(x, y), want);
          got = readback + (uint64_t)i * IBW_SLOT + (uint64_t)(layer * IBW_H + y) * IBW_ROW + x * ibw_bytes[i];
          IBW_EXPECT(memcmp(got, want, ibw_bytes[i]) == 0,
                     "image %u layer %u at %u,%u is %02x%02x%02x%02x, expected %02x%02x%02x%02x", i, layer, x, y,
                     got[0], ibw_bytes[i] > 1u ? got[1] : 0u, ibw_bytes[i] > 2u ? got[2] : 0u,
                     ibw_bytes[i] > 3u ? got[3] : 0u, want[0], want[1], want[2], want[3]);
        }
      }
    }
  }

  for (y = 0u; y < IBW_H; y++) {
    for (x = 0u; x < IBW_W; x++) {
      ibw_texel(0u, x, y, 0u, ibw_written(x, y), want);
      IBW_EXPECT(out[y * IBW_W + x] == want[0], "read back %u at %u,%u, expected %u", out[y * IBW_W + x], x, y,
                 want[0]);
      ibw_texel(IBW_IMAGES - 1u, x, y, 0u, ibw_written(x, y), want); /* read as red, green, blue, alpha */
      IBW_EXPECT(out[IBW_TEXELS + y * IBW_W + x] == ((uint32_t)want[2] | (uint32_t)want[1] << 8
                                                     | (uint32_t)want[0] << 16 | (uint32_t)want[3] << 24),
                 "read back %08x at %u,%u from bgra8unorm", out[IBW_TEXELS + y * IBW_W + x], x, y);
    }
  }

  return 1;
}

int
main(int argc, char **argv) {
  GPUInstanceCreateInfo instanceInfo = {0};
  GPUFormatCapabilities caps;
  IBWTest               t            = {0};
  GPUInstance          *instance     = NULL;
  GPUAdapter           *adapter      = NULL;
  uint32_t              i, emulated;
  int                   ok;

  if (argc != 5) {
    fprintf(stderr,
            "usage: %s <metal|vulkan|webgpu> <native|emulated|any> <image_buffer_writes.us> "
            "<image_buffer_writes_read.us>\n",
            argv[0]);
    return 2;
  }

  instanceInfo.chain.sType      = GPU_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instanceInfo.chain.structSize = sizeof(instanceInfo);
  instanceInfo.enableValidation = true;
  instanceInfo.preferredBackend = strcmp(argv[1], "metal") == 0    ? GPU_BACKEND_METAL
                                  : strcmp(argv[1], "webgpu") == 0 ? GPU_BACKEND_WEBGPU
                                                                   : GPU_BACKEND_VULKAN;

  if (GPUCreateInstance(&instanceInfo, &instance) != GPU_OK || gpu_test_request_adapter(instance, &adapter) != GPU_OK
      || !adapter || gpu_test_create_device(adapter, NULL, &t.device) != GPU_OK || !t.device) {
    GPUDestroyInstance(instance);
    puts("image buffer writes: no device");
    return 77;
  }

  /* every format here is storage, natively or as a buffer */

  for (i = 0u; i < IBW_IMAGES; i++) {
    if (GPUGetFormatCapabilities(adapter, ibw_formats[i], &caps) != GPU_OK || !caps.storage) {
      printf("image buffer writes: format %u has no storage\n", (unsigned)ibw_formats[i]);
      GPUDestroyDevice(t.device);
      GPUDestroyInstance(instance);
      return 77;
    }
  }

  t.queue = GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);
  ok      = t.queue && ibw_library(&t, 0u, argv[3]) && ibw_library(&t, 1u, argv[4])
            && (t.writes = ibw_compute(&t, 0u, "image_buffer_writes_cs"))
            && (t.read = ibw_compute(&t, 1u, "image_buffer_writes_read_cs"))
            && (t.out = ibw_buffer(t.device, IBW_TEXELS * 2u * 4u,
                                   GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC))
            && (t.readback = ibw_buffer(t.device, sizeof(uint8_t) * IBW_SLOT * IBW_IMAGES,
                                        GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_COPY_SRC));

  if (!ok)
    fprintf(stderr, "image buffer writes: setup failed\n");
  else
    ok = ibw_run(&t);

  /* which textures the device stood a buffer in for: all, or none */

  for (i = 0u, emulated = 0u; i < IBW_IMAGES; i++)
    emulated += t.textures[i] && t.textures[i]->_imageBuffer;

  if (ok && ((strcmp(argv[2], "native") == 0 && emulated)
             || (strcmp(argv[2], "emulated") == 0 && emulated != IBW_IMAGES))) {
    fprintf(stderr, "image buffer writes: %u of %u textures emulated, expected %s\n", emulated, IBW_IMAGES, argv[2]);
    ok = 0;
  }

  printf("image buffer writes on %s (%u emulated): %s\n", argv[1], emulated, ok ? "ok" : "FAILED");

  for (i = 0u; i < 2u; i++)
    GPUDestroyBindGroup(t.groups[i]);

  for (i = 0u; i <= IBW_IMAGES; i++)
    GPUDestroyTextureView(t.views[i]);

  for (i = 0u; i < IBW_IMAGES; i++)
    GPUDestroyTexture(t.textures[i]);

  GPUDestroyBuffer(t.readback);
  GPUDestroyBuffer(t.out);
  GPUDestroyComputePipeline(t.read);
  GPUDestroyComputePipeline(t.writes);

  for (i = 0u; i < 2u; i++) {
    GPUDestroyShaderLayout(t.layouts[i]);
    GPUDestroyShaderLibrary(t.libraries[i]);
  }

  GPUDestroyDevice(t.device);
  GPUDestroyInstance(instance);

  return ok ? 0 : 1;
}
