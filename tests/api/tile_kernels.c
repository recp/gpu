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

/* tile kernels on every backend: Metal's own, compute dispatches between
 * render segments elsewhere (api/tile.c). each case fills the imageblock
 * with kernels, runs tile_kernel.usl's kernel on it, dumps every sample of
 * every pixel into a buffer and compares the words with what Metal's tile
 * memory gives; draws around the tile work check that the pass's attachments
 * and its viewport and scissor survive it */

#include "test.h"
#include <gpu/tile.h>

enum {
  TK_WIDTH   = 45,
  TK_HEIGHT  = 37,
  TK_ROW     = 256,
  TK_IMAGE   = TK_HEIGHT * TK_ROW,
  TK_OUT_AT  = 16384,
  TK_CONFIG  = 37
};

typedef enum TKKind {
  TK_NEIGHBOR,
  TK_UNIFORM,
  TK_LOOP,
  TK_MIXED,
  TK_MIXED_SMALL
} TKKind;

typedef struct TKCase {
  TKKind   kind;
  uint32_t samples, tileWidth, tileHeight, threadsX, threadsY;
} TKCase;

/* kernel, the kernel filling its imageblock, the one dumping it, words a sample */
static const struct {
  const char *kernel, *init, *dump, *label;
  uint32_t    words;
} tk_kinds[] = {
  [TK_NEIGHBOR]    = {"kernel_update",      "init_master", "dump_master", "neighbor",    4u},
  [TK_UNIFORM]     = {"kernel_uniform",     NULL,          "dump_master", "uniform",     4u},
  [TK_LOOP]        = {"kernel_loop",        NULL,          "dump_master", "loop",        4u},
  [TK_MIXED]       = {"kernel_mixed",       "init_mixed",  "dump_mixed",  "mixed",      12u},
  [TK_MIXED_SMALL] = {"kernel_mixed_small", "init_small",  "dump_small",  "mixed small", 5u}
};

typedef struct TKTest {
  GPUDevice        *device;
  GPUQueue         *queue;
  GPUShaderLibrary *library;
  GPUShaderLayout  *layout;
  uint32_t          errors;
} TKTest;

static void
tk_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  TKTest *t = userData;

  (void)device;
  t->errors++;
  fprintf(stderr, "tile kernels: device error: %s\n", error && error->message ? error->message : "?");
}

static uint32_t
tk_bits(float value) {
  uint32_t bits;

  memcpy(&bits, &value, sizeof(bits));
  return bits;
}

/* the pixel a tile thread reads after its barrier */
static uint32_t
tk_next(uint32_t lx, uint32_t ly, uint32_t tw, uint32_t th) {
  return (ly * tw + lx + 17u) % (tw * th);
}

/* kernel_update after init_master's seed (0.125, 0.25, 0.375, 0.5): pixels
 * outside the image start from its negation */
static void
tk_expect_neighbor(const TKCase *c, uint32_t x, uint32_t y, uint32_t s, uint32_t *words) {
  uint32_t gx, gy, nx, ny;
  float    sign;

  gx   = x / c->tileWidth;
  gy   = y / c->tileHeight;
  nx   = (x % c->tileWidth + 7u) % c->tileWidth;
  ny   = (y % c->tileHeight + 5u) % c->tileHeight;
  sign = gx * c->tileWidth + nx < TK_WIDTH && gy * c->tileHeight + ny < TK_HEIGHT ? 1.0f : -1.0f;

  words[0] = tk_bits((sign * 0.125f + (float)nx / 32.0f) * 0.5f + (float)TK_CONFIG / 256.0f);
  words[1] = tk_bits((sign * 0.25f + (float)ny / 64.0f) * 0.5f + 0.0625f);
  words[2] = tk_bits((sign * 0.375f + (float)s / 16.0f) * 0.5f + 0.03125f);
  words[3] = tk_bits((sign * 0.5f + (float)(gx + gy * 2u) / 16.0f) * 0.5f + 0.125f);
}

/* kernel_uniform and kernel_loop: each tile's steps over its own pixels */
static void
tk_expect_steps(const TKCase *c, uint32_t x, uint32_t y, uint32_t s, uint32_t *words) {
  static const float offset[4] = {0.125f, 0.0625f, 0.03125f, 0.25f};
  float              values[2][32 * 32][4];
  uint32_t           gx, gy, lx, ly, steps, step, i, n, k, cur;

  gx = x / c->tileWidth;
  gy = y / c->tileHeight;
  n  = c->tileWidth * c->tileHeight;

  for (i = 0u; i < n; i++) {
    lx = i % c->tileWidth;
    ly = i / c->tileWidth;
    values[0][i][0] = (float)lx / 32.0f;
    values[0][i][1] = (float)ly / 64.0f;
    values[0][i][2] = 0.25f + (float)s * 0.0625f;
    values[0][i][3] = 0.5f + (float)(gx + gy * 2u) / 16.0f;
  }

  if (c->kind == TK_UNIFORM)
    steps = (((gx + gy) & 1u) == 0u) + (c->tileWidth == c->tileHeight);
  else
    steps = (gx + gy * 2u) & 3u;

  for (step = 0u, cur = 0u; step < steps; step++, cur ^= 1u) {
    for (i = 0u; i < n; i++) {
      k = tk_next(i % c->tileWidth, i / c->tileWidth, c->tileWidth, c->tileHeight);
      values[cur ^ 1u][i][0] = values[cur][k][0] * 0.5f + offset[0];
      values[cur ^ 1u][i][1] = values[cur][k][1] * 0.5f + offset[1];
      values[cur ^ 1u][i][2] = values[cur][k][2] * 0.5f + offset[2];
      values[cur ^ 1u][i][3] = values[cur][k][3] * 0.5f + offset[3];
    }
  }

  i = (y % c->tileHeight) * c->tileWidth + x % c->tileWidth;
  words[0] = tk_bits(values[cur][i][0]);
  words[1] = tk_bits(values[cur][i][1]);
  words[2] = tk_bits(values[cur][i][2]);
  words[3] = tk_bits(values[cur][i][3]);
}

/* kernel_mixed and kernel_mixed_small: each pixel's update, then its
 * neighbour's record (init values everywhere, inside the image or not) */
static void
tk_expect_mixed(const TKCase *c, uint32_t x, uint32_t y, uint32_t s, uint32_t *words) {
  uint32_t gx, gy, lx, ly, k, g;

  gx = x / c->tileWidth;
  gy = y / c->tileHeight;
  k  = tk_next(x % c->tileWidth, y % c->tileHeight, c->tileWidth, c->tileHeight);
  lx = k % c->tileWidth;
  ly = k / c->tileWidth;
  g  = gx + gy * 2u;

  if (c->kind == TK_MIXED) {
    words[0]  = tk_bits(1.0f + (float)lx);
    words[1]  = tk_bits(2.0f + (float)ly);
    words[2]  = tk_bits(3.0f + (float)s);
    words[3]  = (uint32_t)(-8 + (int32_t)lx);
    words[4]  = (uint32_t)(4 + (int32_t)ly);
    words[5]  = 7u + gx;
    words[6]  = 11u + gy;
    words[7]  = tk_bits(0.125f + (float)lx / 32.0f);
    words[8]  = tk_bits(0.25f + (float)ly / 64.0f);
    words[9]  = tk_bits(0.375f + (float)s / 16.0f);
    words[10] = 1234u + lx + ly * c->tileWidth + s * c->tileWidth * c->tileHeight;
    words[11] = tk_bits(0.5f + (float)g / 16.0f);
  } else {
    words[0] = tk_bits(0.125f + (float)lx / 32.0f);
    words[1] = tk_bits(0.25f + (float)ly / 64.0f);
    words[2] = tk_bits(0.375f + ((float)s / 16.0f + (float)g / 128.0f));
    words[3] = (uint32_t)(-8 + (int32_t)lx);
    words[4] = 1234u + lx + ly * c->tileWidth + s * c->tileWidth * c->tileHeight;
  }
}

static GPUTilePipeline*
tk_tile(TKTest *t, const char *entry, uint32_t samples) {
  GPUTilePipelineCreateInfo info   = {0};
  GPUTilePipeline          *tile   = NULL;
  const GPUFormat           format = GPU_FORMAT_RGBA8_UNORM;
  GPUResult                 result;

  info.chain.sType          = GPU_STRUCTURE_TYPE_TILE_PIPELINE_CREATE_INFO;
  info.chain.structSize     = sizeof(info);
  info.label                = entry;
  info.library              = t->library;
  info.layout               = t->layout->pipelineLayout;
  info.entryPoint           = entry;
  info.pColorFormats        = &format;
  info.colorAttachmentCount = 1u;
  info.sampleCount          = samples;

  if ((result = GPUCreateTilePipeline(t->device, &info, &tile)) != GPU_OK)
    fprintf(stderr, "tile kernels: %s samples=%u: tile pipeline %d\n", entry, samples, (int)result);

  return tile;
}

static GPURenderPipeline*
tk_paint(TKTest *t, uint32_t samples) {
  GPURenderPipelineCreateInfo info  = {0};
  GPUColorTargetState         color = {0};
  GPURenderPipeline          *paint = NULL;

  color.format                 = GPU_FORMAT_RGBA8_UNORM;
  color.blend.writeMask        = GPU_COLOR_WRITE_ALL;
  info.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PIPELINE_CREATE_INFO;
  info.chain.structSize        = sizeof(info);
  info.library                 = t->library;
  info.layout                  = t->layout->pipelineLayout;
  info.vertexEntry             = "paint_vs";
  info.fragmentEntry           = "paint_fs";
  info.pColorTargets           = &color;
  info.colorTargetCount        = 1u;
  info.primitiveTopology       = GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.cullMode                = GPU_CULL_MODE_NONE;
  info.multisample.sampleCount = samples;
  info.multisample.sampleMask  = UINT32_MAX;

  return GPUCreateRenderPipeline(t->device, &info, &paint) == GPU_OK ? paint : NULL;
}

static bool
tk_texture(TKTest *t, uint32_t samples, GPUTextureUsageFlags usage, GPUTexture **texture, GPUTextureView **view) {
  GPUTextureCreateInfo     info     = {0};
  GPUTextureViewCreateInfo viewInfo = {0};

  info.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.dimension        = GPU_TEXTURE_DIMENSION_2D;
  info.format           = GPU_FORMAT_RGBA8_UNORM;
  info.width            = TK_WIDTH;
  info.height           = TK_HEIGHT;
  info.depthOrLayers    = 1u;
  info.mipLevelCount    = 1u;
  info.sampleCount      = samples;
  info.usage            = usage;

  viewInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize = sizeof(viewInfo);
  viewInfo.viewType         = GPU_TEXTURE_VIEW_2D;
  viewInfo.format           = info.format;
  viewInfo.mipLevelCount    = 1u;
  viewInfo.arrayLayerCount  = 1u;

  return GPUCreateTexture(t->device, &info, texture) == GPU_OK
         && GPUCreateTextureView(*texture, &viewInfo, view) == GPU_OK;
}

static GPUBuffer*
tk_buffer(TKTest *t, uint64_t size, GPUBufferUsageFlags usage) {
  GPUBufferCreateInfo info   = {0};
  GPUBuffer          *buffer = NULL;

  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.sizeBytes        = size;
  info.usage            = usage;

  return GPUCreateBuffer(t->device, &info, &buffer) == GPU_OK ? buffer : NULL;
}

/* one tile pipeline's work: its groups and push constants bound after it */
static bool
tk_dispatch(GPURenderPassEncoder *pass, GPUTilePipeline *tile, GPUBindGroup *group,
            const float *seed, const TKCase *c) {
  return GPUBindTilePipeline(pass, tile) == GPU_OK
         && GPUBindTileGroup(pass, 0u, group, 0u, NULL) == GPU_OK
         && (!seed || GPUSetTilePushConstants(pass, 0u, 4u * sizeof(float), seed) == GPU_OK)
         && GPUDispatchThreadsPerTile(pass, c->threadsX, c->threadsY) == GPU_OK;
}

static void
tk_draw(GPURenderPassEncoder *pass, GPURenderPipeline *paint, const float color[4]) {
  GPUBindRenderPipeline(pass, paint);
  GPUSetRenderPushConstants(pass, 0u, 4u * sizeof(float), color);
  GPUDraw(pass, 3u, 1u, 0u, 0u);
}

/* top left red, drawn before the tile work; top right green: the viewport
 * set before it; bottom right yellow: the scissor set before the second
 * split; bottom left the clear's blue */
static bool
tk_check_pixels(const TKCase *c, const uint8_t *image) {
  uint8_t  expected[4];
  uint32_t x, y;
  bool     top, left;

  for (y = 0u; y < TK_HEIGHT; y++) {
    for (x = 0u; x < TK_WIDTH; x++) {
      top  = y < TK_HEIGHT / 2u;
      left = x < TK_WIDTH / 2u;
      expected[0] = (top && left) || (!top && !left) ? 255u : 0u;
      expected[1] = !left ? 255u : 0u;
      expected[2] = !top && left ? 255u : 0u;
      expected[3] = 255u;

      if (memcmp(image + y * TK_ROW + x * 4u, expected, 4u) != 0) {
        fprintf(stderr, "tile kernels %s samples=%u tile=%ux%u: pixel %u,%u = %u %u %u %u, expected %u %u %u %u\n",
                tk_kinds[c->kind].label, c->samples, c->tileWidth, c->tileHeight, x, y,
                image[y * TK_ROW + x * 4u], image[y * TK_ROW + x * 4u + 1u],
                image[y * TK_ROW + x * 4u + 2u], image[y * TK_ROW + x * 4u + 3u],
                expected[0], expected[1], expected[2], expected[3]);
        return false;
      }
    }
  }

  return true;
}

static bool
tk_check_words(const TKCase *c, const uint32_t *out) {
  uint32_t expected[12], words, x, y, s, i, base;

  words = tk_kinds[c->kind].words;

  for (y = 0u; y < TK_HEIGHT; y++) {
    for (x = 0u; x < TK_WIDTH; x++) {
      for (s = 0u; s < c->samples; s++) {
        if (c->kind == TK_NEIGHBOR)
          tk_expect_neighbor(c, x, y, s, expected);
        else if (c->kind == TK_UNIFORM || c->kind == TK_LOOP)
          tk_expect_steps(c, x, y, s, expected);
        else
          tk_expect_mixed(c, x, y, s, expected);

        base = ((y * TK_WIDTH + x) * c->samples + s) * words;
        for (i = 0u; i < words; i++) {
          if (out[base + i] != expected[i]) {
            fprintf(stderr, "tile kernels %s samples=%u tile=%ux%u threads=%ux%u: pixel %u,%u sample %u word %u = 0x%08x, expected 0x%08x\n",
                    tk_kinds[c->kind].label, c->samples, c->tileWidth, c->tileHeight,
                    c->threadsX, c->threadsY, x, y, s, i, out[base + i], expected[i]);
            return false;
          }
        }
      }
    }
  }

  return true;
}

/* 1: passed, 0: failed, -1: skipped */
static int
tk_run(TKTest *t, const TKCase *c) {
  static const float red[4]    = {1.0f, 0.0f, 0.0f, 1.0f};
  static const float green[4]  = {0.0f, 1.0f, 0.0f, 1.0f};
  static const float yellow[4] = {1.0f, 1.0f, 0.0f, 1.0f};
  static const float seed[4]   = {0.125f, 0.25f, 0.375f, 0.5f};
  GPURenderPassColorAttachment color      = {0};
  GPURenderPassCreateInfo      passInfo   = {0};
  GPUTileRenderPassEXT         tilePass   = {0};
  GPUTilePipelineProperties    properties = {0};
  GPUBindGroupCreateInfo       groupInfo  = {0};
  GPUBindGroupEntry            entries[2];
  GPUBufferBarrier             bufferBarriers[2];
  GPUTextureBarrier            textureBarrier = {0};
  GPUBarrierBatch              batch      = {0};
  GPUBufferTextureCopyRegion   region     = {0};
  GPUBufferCopyRegion          copy       = {0};
  GPUQueueSubmitInfo           submit     = {0};
  GPUViewport                  viewport   = {0};
  GPUScissorRect               scissor    = {0};
  GPUTilePipeline             *tiles[3]   = {NULL, NULL, NULL};
  GPURenderPipeline           *paint      = NULL;
  GPUTexture                  *target     = NULL, *multisample = NULL;
  GPUTextureView              *targetView = NULL, *multisampleView = NULL;
  GPUBuffer                   *config = NULL, *out = NULL, *readback = NULL;
  GPUBindGroup                *group  = NULL;
  GPUCommandBuffer            *command = NULL;
  GPURenderPassEncoder        *pass   = NULL;
  GPUTransferPassEncoder      *transfer;
  GPUFence                    *fence  = NULL;
  uint8_t                     *bytes  = NULL;
  uint32_t                    *fill   = NULL;
  uint32_t                     configWords[4];
  uint64_t                     outSize;
  uint32_t                     width, height, i, errors;
  int                          status = 0;

#define REQUIRE(expr) do { \
  if (!(expr)) { \
    fprintf(stderr, "tile kernels %s samples=%u tile=%ux%u threads=%ux%u line=%u: %s\n", \
            tk_kinds[c->kind].label, c->samples, c->tileWidth, c->tileHeight, \
            c->threadsX, c->threadsY, __LINE__, #expr); \
    goto cleanup; \
  } \
} while (0)

  errors  = t->errors;
  outSize = (uint64_t)TK_WIDTH * TK_HEIGHT * c->samples * tk_kinds[c->kind].words * sizeof(uint32_t);

  REQUIRE((tiles[0] = tk_tile(t, tk_kinds[c->kind].kernel, c->samples)));
  REQUIRE((tiles[1] = tk_tile(t, tk_kinds[c->kind].dump, c->samples)));
  REQUIRE(!tk_kinds[c->kind].init || (tiles[2] = tk_tile(t, tk_kinds[c->kind].init, c->samples)));
  REQUIRE((paint = tk_paint(t, c->samples)));

  tilePass.chain.sType      = GPU_STRUCTURE_TYPE_TILE_RENDER_PASS_EXT;
  tilePass.chain.structSize = sizeof(tilePass);
  tilePass.tileWidth        = c->tileWidth;
  tilePass.tileHeight       = c->tileHeight;

  for (i = 0u; i < 3u; i++) {
    if (!tiles[i])
      continue;
    REQUIRE(GPUGetTilePipelineProperties(tiles[i], &properties) == GPU_OK && properties.imageblockSampleLength);
    if (properties.maxThreadsPerThreadgroup < c->threadsX * c->threadsY) {
      printf("tile kernels %s samples=%u tile=%ux%u threads=%ux%u: %u threads at most, skipped\n",
             tk_kinds[c->kind].label, c->samples, c->tileWidth, c->tileHeight,
             c->threadsX, c->threadsY, properties.maxThreadsPerThreadgroup);
      status = -1;
      goto cleanup;
    }
    if (properties.imageblockSampleLength > tilePass.imageblockSampleLength)
      tilePass.imageblockSampleLength = properties.imageblockSampleLength;
  }

  REQUIRE(tk_texture(t, 1u, GPU_TEXTURE_USAGE_COLOR_TARGET | GPU_TEXTURE_USAGE_COPY_SRC, &target, &targetView));
  REQUIRE(c->samples == 1u
          || tk_texture(t, c->samples, GPU_TEXTURE_USAGE_COLOR_TARGET, &multisample, &multisampleView));

  configWords[0] = TK_WIDTH;
  configWords[1] = TK_HEIGHT;
  configWords[2] = c->threadsX > c->threadsY ? c->threadsX : c->threadsY;
  configWords[3] = TK_CONFIG;

  REQUIRE((config = tk_buffer(t, sizeof(configWords), GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST)));
  REQUIRE((out = tk_buffer(t, outSize, GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST)));
  REQUIRE((readback = tk_buffer(t, TK_OUT_AT + outSize, GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_COPY_SRC)));
  REQUIRE((fill = malloc((size_t)outSize)) && (bytes = malloc((size_t)(TK_OUT_AT + outSize))));
  memset(fill, 0xA5, (size_t)outSize);
  REQUIRE(GPUQueueWriteBuffer(t->queue, config, 0u, configWords, sizeof(configWords)) == GPU_OK);
  REQUIRE(GPUQueueWriteBuffer(t->queue, out, 0u, fill, outSize) == GPU_OK);

  memset(entries, 0, sizeof(entries));
  entries[0].binding       = 1u;
  entries[0].bindingType   = GPU_BINDING_STORAGE_BUFFER;
  entries[0].buffer.buffer = out;
  entries[0].buffer.size   = outSize;
  entries[1].binding       = 3u;
  entries[1].bindingType   = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
  entries[1].buffer.buffer = config;
  entries[1].buffer.size   = sizeof(configWords);
  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = t->layout->bindGroupLayouts[0];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = 2u;
  REQUIRE(GPUCreateBindGroup(t->device, &groupInfo, &group) == GPU_OK);

  REQUIRE(GPUAcquireCommandBuffer(t->queue, "tile-kernels", &command) == GPU_OK);

  memset(bufferBarriers, 0, sizeof(bufferBarriers));
  bufferBarriers[0].buffer    = config;
  bufferBarriers[0].sizeBytes = sizeof(configWords);
  bufferBarriers[0].srcAccess = GPU_ACCESS_TRANSFER_WRITE;
  bufferBarriers[0].dstAccess = GPU_ACCESS_SHADER_READ;
  bufferBarriers[1].buffer    = out;
  bufferBarriers[1].sizeBytes = outSize;
  bufferBarriers[1].srcAccess = GPU_ACCESS_TRANSFER_WRITE;
  bufferBarriers[1].dstAccess = GPU_ACCESS_SHADER_WRITE;
  batch.srcStages          = GPU_STAGE_TRANSFER;
  batch.dstStages          = GPU_STAGE_TILE;
  batch.pBufferBarriers    = bufferBarriers;
  batch.bufferBarrierCount = 2u;
  GPUEncodeBarriers(command, &batch);

  color.view                  = multisampleView ? multisampleView : targetView;
  color.resolveView           = multisampleView ? targetView : NULL;
  color.loadOp                = GPU_LOAD_OP_CLEAR;
  color.storeOp               = GPU_STORE_OP_STORE;
  color.clearColor.float32[2] = 1.0f;
  color.clearColor.float32[3] = 1.0f;
  passInfo.chain.sType          = GPU_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  passInfo.chain.structSize     = sizeof(passInfo);
  passInfo.chain.pNext          = &tilePass;
  passInfo.pColorAttachments    = &color;
  passInfo.colorAttachmentCount = 1u;
  REQUIRE((pass = GPUBeginRenderPass(command, &passInfo)));
  REQUIRE(GPUGetRenderPassTileSize(pass, &width, &height) == GPU_OK
          && width == c->tileWidth && height == c->tileHeight);

  /* the top half's left: red */
  viewport.width    = (float)TK_WIDTH;
  viewport.height   = (float)(TK_HEIGHT / 2u);
  viewport.maxDepth = 1.0f;
  scissor.width     = TK_WIDTH / 2u;
  scissor.height    = TK_HEIGHT;
  GPUBindRenderPipeline(pass, paint);
  GPUSetViewport(pass, &viewport);
  GPUSetScissor(pass, &scissor);
  GPUSetRenderPushConstants(pass, 0u, 4u * sizeof(float), red);
  GPUDraw(pass, 3u, 1u, 0u, 0u);

  /* the imageblock filled, the kernel on it */
  REQUIRE(!tiles[2] || tk_dispatch(pass, tiles[2], group, c->kind == TK_NEIGHBOR ? seed : NULL, c));
  REQUIRE(tk_dispatch(pass, tiles[0], group, NULL, c));

  /* the top half's right, through the viewport set before: green */
  scissor.x     = TK_WIDTH / 2u;
  scissor.width = TK_WIDTH - TK_WIDTH / 2u;
  GPUSetScissor(pass, &scissor);
  tk_draw(pass, paint, green);

  /* every sample of every pixel the image covers */
  REQUIRE(tk_dispatch(pass, tiles[1], group, NULL, c));

  /* the bottom half's right, through the scissor set before: yellow */
  viewport.y      = (float)(TK_HEIGHT / 2u);
  viewport.height = (float)(TK_HEIGHT - TK_HEIGHT / 2u);
  GPUSetViewport(pass, &viewport);
  tk_draw(pass, paint, yellow);
  GPUEndRenderPass(pass);
  pass = NULL;

  memset(bufferBarriers, 0, sizeof(bufferBarriers));
  bufferBarriers[0].buffer       = out;
  bufferBarriers[0].sizeBytes    = outSize;
  bufferBarriers[0].srcAccess    = GPU_ACCESS_SHADER_WRITE;
  bufferBarriers[0].dstAccess    = GPU_ACCESS_TRANSFER_READ;
  textureBarrier.texture         = target;
  textureBarrier.srcAccess       = GPU_ACCESS_COLOR_WRITE;
  textureBarrier.dstAccess       = GPU_ACCESS_TRANSFER_READ;
  textureBarrier.mipCount        = 1u;
  textureBarrier.layerCount      = 1u;
  memset(&batch, 0, sizeof(batch));
  batch.srcStages           = GPU_STAGE_FRAGMENT | GPU_STAGE_TILE;
  batch.dstStages           = GPU_STAGE_TRANSFER;
  batch.pBufferBarriers     = bufferBarriers;
  batch.bufferBarrierCount  = 1u;
  batch.pTextureBarriers    = &textureBarrier;
  batch.textureBarrierCount = 1u;
  GPUEncodeBarriers(command, &batch);

  REQUIRE((transfer = GPUBeginTransferPass(command, "tile-kernels-readback")));
  region.bytesPerRow        = TK_ROW;
  region.rowsPerImage       = TK_HEIGHT;
  region.texture.width      = TK_WIDTH;
  region.texture.height     = TK_HEIGHT;
  region.texture.depth      = 1u;
  region.texture.layerCount = 1u;
  GPUCopyTextureToBuffer(transfer, target, readback, &region);
  copy.dstOffset = TK_OUT_AT;
  copy.sizeBytes = outSize;
  GPUCopyBufferToBuffer(transfer, out, readback, &copy);
  GPUEndTransferPass(transfer);

  REQUIRE(GPUCreateFence(t->device, NULL, &fence) == GPU_OK);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;
  submit.fence              = fence;
  REQUIRE(GPUQueueSubmit(t->queue, &submit) == GPU_OK);
  command = NULL;
  REQUIRE(GPUWaitFence(fence, UINT64_C(5000000000)) == GPU_OK);
  REQUIRE(GPUQueueReadBuffer(t->queue, readback, 0u, bytes, TK_OUT_AT + outSize) == GPU_OK);

  REQUIRE(tk_check_pixels(c, bytes));
  REQUIRE(tk_check_words(c, (const uint32_t *)(bytes + TK_OUT_AT)));
  REQUIRE(t->errors == errors);
  status = 1;

cleanup:
  if (pass)
    GPUEndRenderPass(pass);
  if (command)
    GPUDiscardCommandBuffer(command);
  if (status >= 0)
    printf("tile kernels %s samples=%u tile=%ux%u threads=%ux%u sampleBytes=%u: %s\n",
           tk_kinds[c->kind].label, c->samples, c->tileWidth, c->tileHeight,
           c->threadsX, c->threadsY, tilePass.imageblockSampleLength, status ? "pass" : "fail");
  GPUDestroyFence(fence);
  GPUDestroyBindGroup(group);
  GPUDestroyBuffer(readback);
  GPUDestroyBuffer(out);
  GPUDestroyBuffer(config);
  GPUDestroyTextureView(multisampleView);
  GPUDestroyTexture(multisample);
  GPUDestroyTextureView(targetView);
  GPUDestroyTexture(target);
  GPUDestroyRenderPipeline(paint);
  for (i = 0u; i < 3u; i++)
    GPUDestroyTilePipeline(tiles[i]);
  free(bytes);
  free(fill);
  return status;
#undef REQUIRE
}

int
main(int argc, char **argv) {
  static const TKCase cases[] = {
    {TK_NEIGHBOR,    1u, 16u, 16u, 16u, 16u},
    {TK_NEIGHBOR,    1u, 16u, 16u,  8u,  8u},
    {TK_UNIFORM,     1u, 16u, 16u, 16u, 16u},
    {TK_LOOP,        1u, 16u, 16u, 16u, 16u},
    {TK_MIXED,       1u, 16u, 16u, 16u, 16u},
    {TK_MIXED_SMALL, 1u, 16u, 16u, 16u, 16u},
    {TK_NEIGHBOR,    1u, 32u, 32u, 16u, 16u},
    {TK_NEIGHBOR,    1u, 32u, 16u, 16u, 16u},
    {TK_UNIFORM,     1u, 32u, 16u, 32u, 16u},
    {TK_LOOP,        1u, 32u, 32u, 32u, 32u},
    {TK_MIXED_SMALL, 1u, 32u, 16u, 32u, 16u},
    {TK_NEIGHBOR,    2u, 16u, 16u, 16u, 16u},
    {TK_NEIGHBOR,    2u, 16u, 16u,  8u,  8u},
    {TK_NEIGHBOR,    4u, 16u, 16u, 16u, 16u},
    {TK_NEIGHBOR,    4u, 16u, 16u,  8u,  8u},
    {TK_UNIFORM,     4u, 16u, 16u, 16u, 16u},
    {TK_LOOP,        4u, 16u, 16u, 16u, 16u},
    {TK_MIXED_SMALL, 4u, 16u, 16u, 16u, 16u}
  };
  static const GPUFeature features[] = {GPU_FEATURE_COMPUTE, GPU_FEATURE_TILE_SHADERS, GPU_FEATURE_IMAGEBLOCKS};
  GPUInstanceCreateInfo  instanceInfo = {0};
  GPUDeviceCreateInfo    deviceInfo   = {0};
  GPURuntimeConfig       runtime      = {0};
  GPUFormatCapabilities  caps         = {0};
  TKTest                 t            = {0};
  GPUInstance           *instance     = NULL;
  GPUAdapter            *adapter      = NULL;
  void                  *bytecode;
  uint64_t               size;
  uint32_t               i, passed = 0u, skipped = 0u;
  int                    status;
  bool                   ok = false;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <tile_kernels.us>\n", argv[0]);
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
    puts("tile kernels: no adapter");
    return 77;
  }

  for (i = 0u; i < GPU_ARRAY_LEN(features); i++) {
    if (!GPUIsFeatureSupported(adapter, features[i])) {
      printf("tile kernels: feature %u unsupported\n", (unsigned)features[i]);
      GPUDestroyInstance(instance);
      return 77;
    }
  }

  deviceInfo.chain.sType        = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize   = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = features;
  deviceInfo.required.featureCount = GPU_ARRAY_LEN(features);

  if (gpu_test_create_device(adapter, &deviceInfo, &t.device) != GPU_OK || !t.device) {
    fprintf(stderr, "tile kernels: no device\n");
    goto cleanup;
  }

  GPUSetDeviceErrorCallback(t.device, tk_error, &t);
  t.queue = GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);

  /* a refused call (a barrier batch with an empty range, say) reports itself and fails its case */
  runtime.chain.sType      = GPU_STRUCTURE_TYPE_RUNTIME_CONFIG;
  runtime.chain.structSize = sizeof(runtime);
  runtime.validationMode   = GPU_VALIDATION_BASIC;
  if (GPUConfigureRuntime(t.device, &runtime) != GPU_OK) {
    fprintf(stderr, "tile kernels: runtime validation unavailable\n");
    goto cleanup;
  }

  if (!(bytecode = gpu_test_read_file(argv[2], &size))) {
    fprintf(stderr, "tile kernels: %s unreadable\n", argv[2]);
    goto cleanup;
  }

  ok = GPUCreateShaderLibraryFromUSL(t.device, bytecode, size, &t.library) == GPU_OK
       && GPUCreateShaderLayout(t.device, t.library, &t.layout) == GPU_OK
       && t.layout->bindGroupLayoutCount == 1u;
  free(bytecode);

  if (!ok) {
    fprintf(stderr, "tile kernels: library or layout failed\n");
    goto cleanup;
  }

  if (GPUGetFormatCapabilities(adapter, GPU_FORMAT_RGBA8_UNORM, &caps) != GPU_OK) {
    ok = false;
    goto cleanup;
  }

  for (i = 0u; i < GPU_ARRAY_LEN(cases); i++) {
    if (cases[i].samples > 1u && !(caps.supportedSampleCounts & cases[i].samples)) {
      printf("tile kernels %s samples=%u: unsupported, skipped\n",
             tk_kinds[cases[i].kind].label, cases[i].samples);
      skipped++;
      continue;
    }

    status  = tk_run(&t, &cases[i]);
    ok      = status != 0 && ok;
    passed += status > 0;
    skipped += status < 0;
  }

  printf("tile kernels on %s: %u passed, %u skipped, %s\n", argv[1], passed, skipped, ok ? "pass" : "fail");

cleanup:
  GPUDestroyShaderLayout(t.layout);
  GPUDestroyShaderLibrary(t.library);
  GPUDestroyDevice(t.device);
  GPUDestroyInstance(instance);
  return ok ? 0 : 1;
}
