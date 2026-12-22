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
 * unorm and snorm conversions where a buffer stands in for a texture, bit for
 * bit against exact rounding (what the device's own textures do): floats
 * written to write-only images of 8-, 16-, 10- and 2-bit unorm and 8- and
 * 16-bit snorm channels (values on both sides of every code's rounding edge,
 * the codes themselves, signed zeros, infinities, nans, subnormals and values
 * out of range), every code read back through read-only images (textures)
 * and read-write ones, then floats written over those. GPU_IMAGE_BUFFERS=2
 * makes buffers of every format's write-only and read-write images.
 *   gpu-image-buffer-conversions-test <metal|vulkan|webgpu> <device|emulated>
 *     <image_buffer_conversions{,_read,_rw}.us>
 */

#include "test.h"
#include "../../src/api/texture_internal.h"

enum {
  IBC_FORMATS = 7u,
  IBC_W       = 1024u, /* the written images: a row per 1024 values */
  IBC_CODES_W = 256u,  /* the read ones: 65536 texels, every 16-bit code */
  IBC_CODES   = IBC_CODES_W * IBC_CODES_W,
  IBC_SHIFT   = 977u, /* channel c takes value i + c * 977 */
  IBC_VALUES  = 532480u /* room for what ibc_values makes, rows of 1024 */
};

enum { IBC_WRITE, IBC_READ, IBC_RW, IBC_KERNELS };

typedef struct IBCFormat {
  GPUFormat   format;
  const char *name;
  uint32_t    bytes, channels;
  uint32_t    bits[4];
  bool        snorm;
} IBCFormat;

static const IBCFormat ibc_formats[IBC_FORMATS] = {
  {GPU_FORMAT_R8_UNORM,      "r8unorm",      1u, 1u, {8u, 0u, 0u, 0u},     false},
  {GPU_FORMAT_R8_SNORM,      "r8snorm",      1u, 1u, {8u, 0u, 0u, 0u},     true },
  {GPU_FORMAT_RGBA8_UNORM,   "rgba8unorm",   4u, 4u, {8u, 8u, 8u, 8u},     false},
  {GPU_FORMAT_R16_UNORM,     "r16unorm",     2u, 1u, {16u, 0u, 0u, 0u},    false},
  {GPU_FORMAT_R16_SNORM,     "r16snorm",     2u, 1u, {16u, 0u, 0u, 0u},    true },
  {GPU_FORMAT_RGBA16_SNORM,  "rgba16snorm",  8u, 4u, {16u, 16u, 16u, 16u}, true },
  {GPU_FORMAT_RGB10A2_UNORM, "rgb10a2unorm", 4u, 4u, {10u, 10u, 10u, 2u},  false}
};

typedef struct IBCTest {
  GPUDevice          *device;
  GPUQueue           *queue;
  GPUShaderLibrary   *libraries[IBC_KERNELS];
  GPUShaderLayout    *layouts[IBC_KERNELS];
  GPUComputePipeline *pipelines[IBC_KERNELS];
  GPUBindGroup       *groups[IBC_KERNELS];
  GPUTexture         *textures[IBC_KERNELS][IBC_FORMATS];
  GPUTextureView     *views[IBC_KERNELS][IBC_FORMATS];
  GPUBuffer          *values, *outs[2], *readback;
  uint32_t           *list;
  uint32_t            count, rows;
} IBCTest;

/* ---------------------------------------------------------------------------
 * exact conversions
 * ------------------------------------------------------------------------- */

static uint32_t
ibc_bits(float f) {
  uint32_t u;

  memcpy(&u, &f, 4u);
  return u;
}

/* x * (2^n - 1) rounded as an exact product, halves up (a float lands on a
 * half only at 0.5, where even rounds up too); nan 0, clamped to [0, 1] */

static uint32_t
ibc_unorm(uint32_t b, uint32_t n) {
  uint64_t m, max;
  uint32_t e;
  int      s;

  max = (UINT64_C(1) << n) - 1u;
  e   = (b >> 23) & 0xffu;

  if (b & 0x80000000u)
    return 0u;

  if (e == 0xffu)
    return b & 0x7fffffu ? 0u : (uint32_t)max;

  if (b >= 0x3f800000u)
    return (uint32_t)max;

  if (e == 0u) /* subnormals: below every code's half step */
    return 0u;

  m = (b & 0x7fffffu) | 0x800000u;
  s = 150 - (int)e; /* x = m / 2^s, s >= 24 */

  return s > 63 ? 0u : (uint32_t)((m * max + (UINT64_C(1) << (s - 1))) >> s);
}

/* the magnitude as unorm of one bit fewer, then the sign: [-1, 1], nan 0 */

static uint32_t
ibc_snorm(uint32_t b, uint32_t n) {
  uint32_t r;

  if ((b & 0x7fffffffu) > 0x7f800000u)
    return 0u;

  r = ibc_unorm(b & 0x7fffffffu, n - 1u);

  return (b >> 31 ? 0u - r : r) & ((1u << n) - 1u);
}

/* a code's float, correctly rounded (the quotient never lands on a half) */

static uint32_t
ibc_decode(uint32_t code, uint32_t n, bool snorm) {
  int32_t v;
  float   f;

  if (!snorm)
    return ibc_bits((float)((double)code / (double)((1u << n) - 1u)));

  v = (int32_t)(code << (32u - n)) >> (32u - n);
  f = (float)((double)v / (double)((1u << (n - 1u)) - 1u));

  return ibc_bits(f < -1.0f ? -1.0f : f);
}

static uint64_t
ibc_pack(const IBCFormat *f, const uint32_t codes[4]) {
  uint64_t word = 0u;
  uint32_t c, shift = 0u;

  for (c = 0u; c < f->channels; c++) {
    word |= (uint64_t)codes[c] << shift;
    shift += f->bits[c];
  }

  return word;
}

/* ---------------------------------------------------------------------------
 * the values: each width's codes, the floats nearest each half step between
 * codes and their neighbours (one of them on each side), snorm's negated;
 * signed zeros, infinities, nans, subnormals and values out of range; in a
 * fixed shuffled order so any run of them mixes all
 * ------------------------------------------------------------------------- */

static uint32_t
ibc_values(uint32_t *out) {
  static const uint32_t specials[] = {
    0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u,
    0x7fffffffu, 0xffffffffu, 0x3f800000u, 0xbf800000u, 0x3f800001u, 0xbf800001u, 0x3f7fffffu, 0xbf7fffffu,
    0x40000000u, 0xc0000000u, 0x7f7fffffu, 0xff7fffffu, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
    0x00800000u, 0x80800000u, 0x3f000000u, 0xbf000000u, 0x33800000u, 0xb3800000u};
  static const uint32_t widths[] = {2u, 7u, 8u, 10u, 15u, 16u};
  uint32_t              count, first, w, n, k, i, max, mid, state, swap;

  count = 0u;

  for (i = 0u; i < sizeof(specials) / sizeof(specials[0]); i++)
    out[count++] = specials[i];

  for (w = 0u; w < sizeof(widths) / sizeof(widths[0]); w++) {
    n     = widths[w];
    max   = (1u << n) - 1u;
    first = count;

    for (k = 0u; k <= max; k++) {
      out[count++] = ibc_bits((float)((double)k / (double)max));

      if (k < max) {
        mid          = ibc_bits((float)(((double)k + 0.5) / (double)max));
        out[count++] = mid - 1u;
        out[count++] = mid;
        out[count++] = mid + 1u;
      }
    }

    if (n == 7u || n == 15u) { /* snorm's magnitudes */
      for (i = first, k = count; i < k; i++)
        out[count++] = out[i] | 0x80000000u;
    }
  }

  while (count % IBC_W)
    out[count++] = 0u;

  for (i = count - 1u, state = 0x9e3779b9u; i > 0u; i--) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    k      = state % (i + 1u);
    swap   = out[i];
    out[i] = out[k];
    out[k] = swap;
  }

  return count;
}

/* the code a read kernel's texel holds in channel c */

static uint32_t
ibc_code(const IBCFormat *f, uint32_t texel, uint32_t c) {
  return (texel + c * IBC_SHIFT) & ((1u << f->bits[c]) - 1u);
}

/* the code a value written to channel c of a format gives */

static uint32_t
ibc_encode(const IBCFormat *f, uint32_t value, uint32_t c) {
  return f->snorm ? ibc_snorm(value, f->bits[c]) : ibc_unorm(value, f->bits[c]);
}

/* ---------------------------------------------------------------------------
 * setup
 * ------------------------------------------------------------------------- */

static GPUBuffer*
ibc_buffer(GPUDevice *device, uint64_t size, GPUBufferUsageFlags usage) {
  GPUBufferCreateInfo info   = {0};
  GPUBuffer          *buffer = NULL;

  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.sizeBytes        = size;
  info.usage            = usage;

  return GPUCreateBuffer(device, &info, &buffer) == GPU_OK ? buffer : NULL;
}

static bool
ibc_kernel(IBCTest *t, uint32_t kernel, const char *path, const char *entry) {
  GPUComputePipelineCreateInfo info = {0};
  void                        *bytecode;
  uint64_t                     size;
  bool                         ok;

  if (!(bytecode = gpu_test_read_file(path, &size)))
    return false;

  ok = GPUCreateShaderLibraryFromUSL(t->device, bytecode, size, &t->libraries[kernel]) == GPU_OK
       && GPUCreateShaderLayout(t->device, t->libraries[kernel], &t->layouts[kernel]) == GPU_OK;
  free(bytecode);

  if (!ok)
    return false;

  info.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = t->layouts[kernel]->pipelineLayout;
  info.library          = t->libraries[kernel];
  info.entryPoint       = entry;

  return GPUCreateComputePipeline(t->device, &info, &t->pipelines[kernel]) == GPU_OK && t->pipelines[kernel];
}

static bool
ibc_textures(IBCTest *t) {
  GPUTextureCreateInfo     info = {0};
  GPUTextureViewCreateInfo view = {0};
  uint32_t                 k, i;

  for (k = 0u; k < IBC_KERNELS; k++) {
    for (i = 0u; i < IBC_FORMATS; i++) {
      info.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
      info.chain.structSize = sizeof(info);
      info.dimension        = GPU_TEXTURE_DIMENSION_2D;
      info.format           = ibc_formats[i].format;
      info.width            = k == IBC_WRITE ? IBC_W : IBC_CODES_W;
      info.height           = k == IBC_WRITE ? t->rows : IBC_CODES_W;
      info.depthOrLayers    = 1u;
      info.mipLevelCount    = 1u;
      info.sampleCount      = 1u;
      info.usage            = GPU_TEXTURE_USAGE_STORAGE | GPU_TEXTURE_USAGE_SAMPLED | GPU_TEXTURE_USAGE_COPY_SRC
                              | GPU_TEXTURE_USAGE_COPY_DST;

      if (GPUCreateTexture(t->device, &info, &t->textures[k][i]) != GPU_OK || !t->textures[k][i])
        return false;

      view.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
      view.chain.structSize = sizeof(view);
      view.viewType         = GPU_TEXTURE_VIEW_2D;
      view.format           = ibc_formats[i].format;
      view.mipLevelCount    = 1u;
      view.arrayLayerCount  = 1u;

      if (GPUCreateTextureView(t->textures[k][i], &view, &t->views[k][i]) != GPU_OK || !t->views[k][i])
        return false;
    }
  }

  return true;
}

/* a kernel's group: its images at their bindings, the buffers after them,
 * each typed as the shader's layout has it (a read-only image may sample) */

static GPUBindGroup*
ibc_group(IBCTest *t, uint32_t kernel) {
  const GPUBindGroupLayoutEntry *layout;
  GPUBindGroupCreateInfo         info  = {0};
  GPUBindGroupEntry              entries[IBC_FORMATS + 2u];
  GPUBindGroup                  *group = NULL;
  uint32_t                       layoutCount, count, first, i, j;

  if (!(layout = GPUGetBindGroupLayoutEntries(t->layouts[kernel]->bindGroupLayouts[0], &layoutCount)))
    return NULL;

  memset(entries, 0, sizeof(entries));
  count = kernel == IBC_RW ? IBC_FORMATS + 2u : IBC_FORMATS + 1u;
  first = kernel == IBC_WRITE ? 1u : 0u; /* the write kernel's values first */

  for (i = 0u; i < count; i++) {
    for (j = 0u; j < layoutCount && layout[j].binding != i; j++) {}

    if (j == layoutCount)
      return NULL;

    entries[i].binding     = i;
    entries[i].bindingType = layout[j].bindingType;

    if (i >= first && i < first + IBC_FORMATS) {
      entries[i].textureView = t->views[kernel][i - first];
    } else if (kernel == IBC_WRITE || i == IBC_FORMATS + 1u) {
      entries[i].buffer.buffer = t->values;
      entries[i].buffer.size   = (uint64_t)t->count * 4u;
    } else {
      entries[i].buffer.buffer = t->outs[kernel - IBC_READ];
      entries[i].buffer.size   = (uint64_t)IBC_FORMATS * IBC_CODES * 16u;
    }
  }

  info.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = t->layouts[kernel]->bindGroupLayouts[0];
  info.entryCount       = count;
  info.pEntries         = entries;

  return GPUCreateBindGroup(t->device, &info, &group) == GPU_OK ? group : NULL;
}

/* every code into the read and read-write kernels' images */

static bool
ibc_upload(IBCTest *t) {
  GPUTextureWriteRegion write = {0};
  uint8_t              *data;
  uint32_t              codes[4], k, i, x, c;
  uint64_t              word;
  bool                  ok = true;

  if (!(data = malloc((size_t)IBC_CODES * 8u)))
    return false;

  for (k = IBC_READ; k <= IBC_RW && ok; k++) {
    for (i = 0u; i < IBC_FORMATS && ok; i++) {
      for (x = 0u; x < IBC_CODES; x++) {
        for (c = 0u; c < 4u; c++)
          codes[c] = c < ibc_formats[i].channels ? ibc_code(&ibc_formats[i], x, c) : 0u;

        word = ibc_pack(&ibc_formats[i], codes);
        memcpy(data + (size_t)x * ibc_formats[i].bytes, &word, ibc_formats[i].bytes); /* little endian */
      }

      write.width        = IBC_CODES_W;
      write.height       = IBC_CODES_W;
      write.depth        = 1u;
      write.layerCount   = 1u;
      write.bytesPerRow  = IBC_CODES_W * ibc_formats[i].bytes;
      write.rowsPerImage = IBC_CODES_W;
      ok = GPUQueueWriteTexture(t->queue, t->textures[k][i], &write, data, (uint64_t)IBC_CODES * ibc_formats[i].bytes)
           == GPU_OK;
    }
  }

  free(data);

  return ok && GPUQueueWriteBuffer(t->queue, t->values, 0u, t->list, (uint64_t)t->count * 4u) == GPU_OK;
}

/* ---------------------------------------------------------------------------
 * the run
 * ------------------------------------------------------------------------- */

static void
ibc_dispatch(GPUCommandBuffer *cmdb, IBCTest *t, uint32_t kernel) {
  GPUComputePassEncoder *pass;

  if (!(pass = GPUBeginComputePass(cmdb, "image-buffer-conversions")))
    return;

  GPUBindComputePipeline(pass, t->pipelines[kernel]);
  GPUBindComputeGroup(pass, 0u, t->groups[kernel], 0u, NULL);

  if (kernel == IBC_WRITE)
    GPUDispatch(pass, IBC_W / 16u, (t->rows + 15u) / 16u, 1u);
  else
    GPUDispatch(pass, IBC_CODES_W / 16u, IBC_CODES_W / 16u, 1u);

  GPUEndComputePass(pass);
}

/* where a readback slot starts: the write kernel's images, then the
 * read-write kernel's */

static uint64_t
ibc_slot(const IBCTest *t, uint32_t kernel, uint32_t format) {
  uint64_t at = 0u;
  uint32_t i;

  for (i = 0u; i < IBC_FORMATS; i++) {
    if (kernel == IBC_WRITE && i == format)
      return at;

    at += (uint64_t)IBC_W * t->rows * ibc_formats[i].bytes;
  }

  for (i = 0u; i < format; i++)
    at += (uint64_t)IBC_CODES * ibc_formats[i].bytes;

  return at;
}

typedef struct IBCCheck {
  const char *what;
  uint32_t    wrong;
} IBCCheck;

static void
ibc_wrong(IBCCheck *check, const IBCFormat *f, uint32_t texel, uint32_t c, uint32_t input, uint32_t got,
          uint32_t want) {
  if (check->wrong++ < 4u)
    fprintf(stderr, "image buffer conversions: %s %s texel %u channel %u: %08x gives %08x, expected %08x\n",
            f->name, check->what, texel, c, input, got, want);
}

/* the codes of the texels written, from their bytes */

static void
ibc_check_written(IBCCheck *check, const IBCFormat *f, const uint8_t *bytes, uint32_t texels, const uint32_t *list,
                  uint32_t count) {
  uint64_t word;
  uint32_t x, c, shift, got, want, input;

  for (x = 0u; x < texels; x++) {
    word = 0u;
    memcpy(&word, bytes + (size_t)x * f->bytes, f->bytes);

    for (c = 0u, shift = 0u; c < f->channels; shift += f->bits[c], c++) {
      input = list[(x + c * IBC_SHIFT) % count];
      got   = (uint32_t)(word >> shift) & ((1u << f->bits[c]) - 1u);
      want  = ibc_encode(f, input, c);

      if (got != want)
        ibc_wrong(check, f, x, c, input, got, want);
    }
  }
}

/* the floats read: each channel's code converted, absent channels 0 and alpha 1 */

static void
ibc_check_read(IBCCheck *check, const IBCFormat *f, const uint32_t *out) {
  uint32_t x, c, code, want;

  for (x = 0u; x < IBC_CODES; x++) {
    for (c = 0u; c < 4u; c++) {
      code = c < f->channels ? ibc_code(f, x, c) : 0u;
      want = c < f->channels ? ibc_decode(code, f->bits[c], f->snorm) : c == 3u ? 0x3f800000u : 0u;

      if (out[x * 4u + c] != want)
        ibc_wrong(check, f, x, c, code, out[x * 4u + c], want);
    }
  }
}

#define IBC_EXPECT(cond, ...)                                                                                          \
  do {                                                                                                                 \
    if (!(cond)) {                                                                                                     \
      fprintf(stderr, "image buffer conversions: " __VA_ARGS__);                                                       \
      fputc('\n', stderr);                                                                                             \
      return 0;                                                                                                        \
    }                                                                                                                  \
  } while (0)

static int
ibc_run(IBCTest *t) {
  GPUBufferTextureCopyRegion region = {0};
  GPUQueueSubmitInfo         submit = {0};
  GPUTransferPassEncoder    *copy;
  GPUCommandBuffer          *cmdb  = NULL;
  GPUFence                  *fence = NULL;
  IBCCheck                   checks[4];
  uint8_t                   *readback;
  uint32_t                  *outs[2], wrong, i, k;
  uint64_t                   readbackSize, outSize;
  int                        ok;

  readbackSize = ibc_slot(t, IBC_RW, IBC_FORMATS);
  outSize      = (uint64_t)IBC_FORMATS * IBC_CODES * 16u;

  IBC_EXPECT((t->values = ibc_buffer(t->device, (uint64_t)t->count * 4u,
                                     GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST))
               && (t->outs[0] = ibc_buffer(t->device, outSize, GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC))
               && (t->outs[1] = ibc_buffer(t->device, outSize, GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC))
               && (t->readback = ibc_buffer(t->device, readbackSize,
                                            GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_COPY_SRC)),
             "buffers");
  IBC_EXPECT(ibc_textures(t) && ibc_upload(t), "textures");

  for (k = 0u; k < IBC_KERNELS; k++)
    IBC_EXPECT((t->groups[k] = ibc_group(t, k)), "group %u", k);

  IBC_EXPECT(GPUAcquireCommandBuffer(t->queue, "image-buffer-conversions", &cmdb) == GPU_OK && cmdb,
             "command buffer");

  for (k = 0u; k < IBC_KERNELS; k++)
    ibc_dispatch(cmdb, t, k);

  for (i = 0u; i < IBC_FORMATS; i++) {
    GPUTransitionTexture(cmdb, t->textures[IBC_WRITE][i], GPU_ACCESS_SHADER_WRITE, GPU_ACCESS_TRANSFER_READ);
    GPUTransitionTexture(cmdb, t->textures[IBC_RW][i], GPU_ACCESS_SHADER_WRITE | GPU_ACCESS_SHADER_READ,
                         GPU_ACCESS_TRANSFER_READ);
  }

  IBC_EXPECT((copy = GPUBeginTransferPass(cmdb, "image-buffer-conversions-readback")), "transfer pass");

  for (k = IBC_WRITE; k <= IBC_RW; k += IBC_RW - IBC_WRITE) {
    for (i = 0u; i < IBC_FORMATS; i++) {
      region.texture.width      = k == IBC_WRITE ? IBC_W : IBC_CODES_W;
      region.texture.height     = k == IBC_WRITE ? t->rows : IBC_CODES_W;
      region.texture.depth      = 1u;
      region.texture.layerCount = 1u;
      region.bufferOffset       = ibc_slot(t, k, i);
      region.bytesPerRow        = region.texture.width * ibc_formats[i].bytes;
      region.rowsPerImage       = region.texture.height;
      GPUCopyTextureToBuffer(copy, t->textures[k][i], t->readback, &region);
    }
  }

  GPUEndTransferPass(copy);

  IBC_EXPECT(GPUCreateFence(t->device, NULL, &fence) == GPU_OK, "fence");

  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.commandBufferCount = 1u;
  submit.ppCommandBuffers   = &cmdb;
  submit.fence              = fence;

  readback = malloc((size_t)readbackSize);
  outs[0]  = malloc((size_t)outSize);
  outs[1]  = malloc((size_t)outSize);
  ok       = readback && outs[0] && outs[1] && GPUQueueSubmit(t->queue, &submit) == GPU_OK
             && GPUWaitFence(fence, UINT64_MAX) == GPU_OK
             && GPUQueueReadBuffer(t->queue, t->readback, 0u, readback, readbackSize) == GPU_OK
             && GPUQueueReadBuffer(t->queue, t->outs[0], 0u, outs[0], outSize) == GPU_OK
             && GPUQueueReadBuffer(t->queue, t->outs[1], 0u, outs[1], outSize) == GPU_OK;
  GPUDestroyFence(fence);

  if (!ok) {
    fprintf(stderr, "image buffer conversions: submission or readback\n");
  } else {
    for (i = 0u, wrong = 0u; i < IBC_FORMATS; i++) {
      checks[0] = (IBCCheck){"write", 0u};
      checks[1] = (IBCCheck){"read", 0u};
      checks[2] = (IBCCheck){"read-write read", 0u};
      checks[3] = (IBCCheck){"read-write write", 0u};

      ibc_check_written(&checks[0], &ibc_formats[i], readback + ibc_slot(t, IBC_WRITE, i), IBC_W * t->rows, t->list,
                        t->count);
      ibc_check_read(&checks[1], &ibc_formats[i], outs[0] + (size_t)i * IBC_CODES * 4u);
      ibc_check_read(&checks[2], &ibc_formats[i], outs[1] + (size_t)i * IBC_CODES * 4u);
      ibc_check_written(&checks[3], &ibc_formats[i], readback + ibc_slot(t, IBC_RW, i), IBC_CODES, t->list,
                        t->count);

      printf("  %-12s write %s %u wrong, read %u, read-write %s %u + %u\n", ibc_formats[i].name,
             t->textures[IBC_WRITE][i]->_imageBuffer ? "buffer" : "texture", checks[0].wrong, checks[1].wrong,
             t->textures[IBC_RW][i]->_imageBuffer ? "buffer" : "texture", checks[2].wrong, checks[3].wrong);
      wrong += checks[0].wrong + checks[1].wrong + checks[2].wrong + checks[3].wrong;
    }

    ok = wrong == 0u;
  }

  free(readback);
  free(outs[0]);
  free(outs[1]);

  return ok;
}

int
main(int argc, char **argv) {
  static const char *const entries[IBC_KERNELS] = {
    "image_buffer_conversions_cs", "image_buffer_conversions_read_cs", "image_buffer_conversions_rw_cs"};
  GPUInstanceCreateInfo instanceInfo = {0};
  GPUFormatCapabilities caps;
  IBCTest               t            = {0};
  GPUInstance          *instance     = NULL;
  GPUAdapter           *adapter      = NULL;
  uint32_t              i, k, emulated;
  int                   ok;

  if (argc != 6) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu> <device|emulated> <write.us> <read.us> <rw.us>\n", argv[0]);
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
    puts("image buffer conversions: no device");
    return 77;
  }

  /* every format here is storage, natively or as a buffer, and sampled */

  for (i = 0u; i < IBC_FORMATS; i++) {
    if (GPUGetFormatCapabilities(adapter, ibc_formats[i].format, &caps) != GPU_OK || !caps.storage || !caps.sampled) {
      printf("image buffer conversions: %s is no storage texture here\n", ibc_formats[i].name);
      GPUDestroyDevice(t.device);
      GPUDestroyInstance(instance);
      return 77;
    }
  }

  t.list  = malloc(IBC_VALUES * sizeof(uint32_t));
  t.count = t.list ? ibc_values(t.list) : 0u;
  t.rows  = t.count / IBC_W;
  t.queue = GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);
  ok      = t.list && t.queue && t.count <= IBC_VALUES;

  for (k = 0u; k < IBC_KERNELS && ok; k++)
    ok = ibc_kernel(&t, k, argv[3 + k], entries[k]);

  if (!ok)
    fprintf(stderr, "image buffer conversions: setup failed\n");
  else
    ok = ibc_run(&t);

  /* the written images' buffers: all of them, or as the device has them */

  for (i = 0u, emulated = 0u; i < IBC_FORMATS; i++)
    emulated += (t.textures[IBC_WRITE][i] && t.textures[IBC_WRITE][i]->_imageBuffer)
                + (t.textures[IBC_RW][i] && t.textures[IBC_RW][i]->_imageBuffer);

  if (ok && strcmp(argv[2], "emulated") == 0 && emulated != 2u * IBC_FORMATS) {
    fprintf(stderr, "image buffer conversions: %u of %u images emulated, expected all\n", emulated,
            2u * IBC_FORMATS);
    ok = 0;
  }

  printf("image buffer conversions on %s, %u values (%u of %u images buffers): %s\n", argv[1], t.count, emulated,
         2u * IBC_FORMATS, ok ? "ok" : "FAILED");

  for (k = 0u; k < IBC_KERNELS; k++) {
    GPUDestroyBindGroup(t.groups[k]);

    for (i = 0u; i < IBC_FORMATS; i++) {
      GPUDestroyTextureView(t.views[k][i]);
      GPUDestroyTexture(t.textures[k][i]);
    }
  }

  GPUDestroyBuffer(t.readback);
  GPUDestroyBuffer(t.outs[0]);
  GPUDestroyBuffer(t.outs[1]);
  GPUDestroyBuffer(t.values);

  for (k = 0u; k < IBC_KERNELS; k++) {
    GPUDestroyComputePipeline(t.pipelines[k]);
    GPUDestroyShaderLayout(t.layouts[k]);
    GPUDestroyShaderLibrary(t.libraries[k]);
  }

  GPUDestroyDevice(t.device);
  GPUDestroyInstance(instance);
  free(t.list);

  return ok ? 0 : 1;
}
