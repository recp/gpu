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

/* fragments reading and writing an imageblock on every backend: Metal's tile
 * memory, a storage buffer in raster order elsewhere (Vulkan's fragment
 * shader interlock, D3D12's rasterizer-ordered views; api/tile.c). each case
 * draws overlapping triangles whose updates depend on their order, dumps every
 * sample of every pixel with a tile kernel in the same pass and compares the
 * words with the order the triangles were given in. the corners sit a quarter
 * of a subpixel step past a sixteenth of a pixel, so every rasterizer snaps
 * them alike, and no sample of the standard patterns lies on an edge.
 * a device that can't order fragments (WebGPU; Vulkan without fragment shader
 * interlock and D3D12 without rasterizer-ordered views, GPU_RASTER_ORDER=0
 * besides) loads the library and runs its ordinary entries, an ordinary
 * fragment and the tile kernel, refusing only the ordered fragments'
 * pipelines, GPU_ERROR_UNSUPPORTED */

#include "test.h"
#include <gpu/tile.h>

enum {
  TF_WIDTH   = 45,
  TF_HEIGHT  = 37,
  TF_ROW     = 256,
  TF_IMAGE   = TF_HEIGHT * TF_ROW,
  TF_TRIS    = 12,
  TF_MARKS   = 6,
  TF_SPLIT   = 6,
  TF_WORDS   = 4,
  TF_THREADS = 16
};

typedef enum TFKind {
  TF_ACCUMULATE, /* init, the triangles folded in, dump */
  TF_MARK,       /* init, the first ones written without reading, all folded in, dump */
  TF_SPLITS      /* init, the first ones folded in, dump, the rest, dump again */
} TFKind;

typedef struct TFCase {
  TFKind   kind;
  uint32_t samples, tileWidth, tileHeight;
} TFCase;

static const char *const tf_labels[] = {
  [TF_ACCUMULATE] = "accumulate",
  [TF_MARK]       = "mark",
  [TF_SPLITS]     = "split"
};

typedef struct TFTest {
  GPUDevice        *device;
  GPUQueue         *queue;
  GPUShaderLibrary *library;
  GPUShaderLayout  *layout;
  float             corners[TF_TRIS * 3u * 2u]; /* clip space */
  int64_t           snapped[TF_TRIS * 3u * 2u]; /* pixels, in 1/1024 */
  uint32_t          errors;
} TFTest;

/* standard sample positions, in sixteenths of a pixel */
static const uint8_t tf_one[1][2]  = {{8u, 8u}};
static const uint8_t tf_two[2][2]  = {{12u, 12u}, {4u, 4u}};
static const uint8_t tf_four[4][2] = {{6u, 2u}, {14u, 6u}, {2u, 10u}, {10u, 14u}};

static const uint8_t (*tf_positions(uint32_t samples))[2] {
  return samples == 4u ? tf_four : samples == 2u ? tf_two : tf_one;
}

static void
tf_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  TFTest *t = userData;

  (void)device;
  t->errors++;
  fprintf(stderr, "tile fragments: device error: %s\n", error && error->message ? error->message : "?");
}

static uint32_t
tf_bits(float value) {
  uint32_t bits;

  memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static int64_t
tf_edge(const int64_t *a, const int64_t *b, int64_t sx, int64_t sy) {
  return (b[0] - a[0]) * (sy - a[1]) - (b[1] - a[1]) * (sx - a[0]);
}

/* whether a sample (x, y in 1/1024) lies inside triangle t; 0 on an edge */
static int
tf_inside(const int64_t *corners, int64_t sx, int64_t sy) {
  int64_t e0, e1, e2;

  e0 = tf_edge(corners + 0, corners + 2, sx, sy);
  e1 = tf_edge(corners + 2, corners + 4, sx, sy);
  e2 = tf_edge(corners + 4, corners + 0, sx, sy);

  if (!e0 || !e1 || !e2)
    return 0;
  return (e0 > 0) == (e1 > 0) && (e1 > 0) == (e2 > 0) ? 1 : -1;
}

/* a triangle every rasterizer covers alike: big enough, no sample of any
 * pattern on its edges whether its corners are snapped or not */
static bool
tf_settled(const int64_t *snapped) {
  static const uint32_t counts[3] = {1u, 2u, 4u};
  int64_t               exact[6], area;
  uint32_t              x, y, p, s;
  const uint8_t       (*at)[2];

  area = tf_edge(snapped, snapped + 2, snapped[4], snapped[5]);
  if ((area < 0 ? -area : area) < (int64_t)2 * 40 * 1024 * 1024)
    return false;

  for (s = 0u; s < 6u; s++)
    exact[s] = snapped[s] + 1;

  for (p = 0u; p < 3u; p++) {
    at = tf_positions(counts[p]);
    for (y = 0u; y < TF_HEIGHT; y++) {
      for (x = 0u; x < TF_WIDTH; x++) {
        for (s = 0u; s < counts[p]; s++) {
          int64_t sx = ((int64_t)x * 16 + at[s][0]) * 64;
          int64_t sy = ((int64_t)y * 16 + at[s][1]) * 64;
          int     a  = tf_inside(snapped, sx, sy), b = tf_inside(exact, sx, sy);

          if (!a || a != b)
            return false;
        }
      }
    }
  }

  return true;
}

static uint32_t
tf_random(uint32_t *state) {
  *state = *state * 1664525u + 1013904223u;
  return *state >> 8;
}

/* corners in pixels at sixteenths, then a quarter subpixel step on (8 bits a
 * pixel: rounding and truncating both land back on the sixteenth) */
static void
tf_place(TFTest *t) {
  uint32_t state = 0x5eedu, i, c;
  int64_t *snapped;
  double   px, py;

  for (i = 0u; i < TF_TRIS; i++) {
    snapped = t->snapped + i * 6u;
    do {
      for (c = 0u; c < 3u; c++) {
        snapped[c * 2u]      = (int64_t)(tf_random(&state) % (TF_WIDTH * 16u + 1u)) * 64;
        snapped[c * 2u + 1u] = (int64_t)(tf_random(&state) % (TF_HEIGHT * 16u + 1u)) * 64;
      }
    } while (!tf_settled(snapped));

    for (c = 0u; c < 3u; c++) {
      px = ((double)snapped[c * 2u] + 1.0) / 1024.0;
      py = ((double)snapped[c * 2u + 1u] + 1.0) / 1024.0;
      t->corners[i * 6u + c * 2u]      = (float)(px * 2.0 / TF_WIDTH - 1.0);
      t->corners[i * 6u + c * 2u + 1u] = (float)(1.0 - py * 2.0 / TF_HEIGHT);
    }
  }
}

typedef struct TFRecord {
  float    sum[2];
  uint32_t count;
  float    last;
} TFRecord;

/* triangles [from, to) folded into a sample's record, in their order */
static void
tf_fold(const TFTest *t, TFRecord *r, int64_t sx, int64_t sy, uint32_t from, uint32_t to, bool mark) {
  float    value;
  uint32_t i;

  for (i = from; i < to; i++) {
    if (tf_inside(t->snapped + i * 6u, sx, sy) <= 0)
      continue;
    value = (float)(i + 1u);
    if (mark) {
      r->sum[0] = value;
      r->sum[1] = 1.0f;
      r->count  = 7u;
    } else {
      r->sum[0] = r->sum[0] * 0.5f + value;
      r->sum[1] = r->sum[1] * 0.5f + (value * 2.0f + 0.25f);
      r->count  = r->count * 3u + i + 1u;
    }
    r->last = value;
  }
}

/* dump: 0 the first, 1 the second (TF_SPLITS) */
static bool
tf_check_words(const TFTest *t, const TFCase *c, const uint32_t *out, uint32_t dump) {
  const uint8_t (*at)[2];
  TFRecord        r;
  uint32_t        expected[TF_WORDS], x, y, s, i, base;
  int64_t         sx, sy;

  at = tf_positions(c->samples);

  for (y = 0u; y < TF_HEIGHT; y++) {
    for (x = 0u; x < TF_WIDTH; x++) {
      for (s = 0u; s < c->samples; s++) {
        sx = ((int64_t)x * 16 + at[s][0]) * 64;
        sy = ((int64_t)y * 16 + at[s][1]) * 64;

        r.sum[0] = r.sum[1] = 0.0f;
        r.count  = 0u;
        r.last   = -1.0f;
        if (c->kind == TF_MARK)
          tf_fold(t, &r, sx, sy, 0u, TF_MARKS, true);
        tf_fold(t, &r, sx, sy, 0u, c->kind == TF_SPLITS && dump == 0u ? TF_SPLIT : TF_TRIS, false);

        expected[0] = tf_bits(r.sum[0]);
        expected[1] = tf_bits(r.sum[1]);
        expected[2] = r.count;
        expected[3] = tf_bits(r.last);

        base = ((y * TF_WIDTH + x) * c->samples + s) * TF_WORDS;
        for (i = 0u; i < TF_WORDS; i++) {
          if (out[base + i] != expected[i]) {
            fprintf(stderr, "tile fragments %s samples=%u tile=%ux%u dump %u: pixel %u,%u sample %u word %u = 0x%08x, expected 0x%08x\n",
                    tf_labels[c->kind], c->samples, c->tileWidth, c->tileHeight, dump,
                    x, y, s, i, out[base + i], expected[i]);
            return false;
          }
        }
      }
    }
  }

  return true;
}

/* frag_mark's color (the last mark over the pixel's center, a sixteenth of its
 * number), one sample a pixel; the clear's zero where none is, and everywhere
 * the other cases draw (their pipelines write no color) */
static bool
tf_check_pixels(const TFTest *t, const TFCase *c, const uint8_t *image) {
  TFRecord r;
  uint32_t x, y, i;
  int      expected, got;

  for (y = 0u; y < TF_HEIGHT; y++) {
    for (x = 0u; x < TF_WIDTH; x++) {
      memset(&r, 0, sizeof(r));
      if (c->kind == TF_MARK)
        tf_fold(t, &r, ((int64_t)x * 16 + 8) * 64, ((int64_t)y * 16 + 8) * 64, 0u, TF_MARKS, true);
      expected = (int)(r.last * 0.0625f * 255.0f + 0.5f);

      for (i = 0u; i < 4u; i++) {
        got = image[y * TF_ROW + x * 4u + i];
        if (got < expected - 1 || got > expected + 1) {
          fprintf(stderr, "tile fragments %s samples=%u tile=%ux%u: pixel %u,%u channel %u = %d, expected %d\n",
                  tf_labels[c->kind], c->samples, c->tileWidth, c->tileHeight, x, y, i, got, expected);
          return false;
        }
      }
    }
  }

  return true;
}

static GPUTilePipeline*
tf_tile(TFTest *t, uint32_t samples) {
  GPUTilePipelineCreateInfo info   = {0};
  GPUTilePipeline          *tile   = NULL;
  const GPUFormat           format = GPU_FORMAT_RGBA8_UNORM;
  GPUResult                 result;

  info.chain.sType          = GPU_STRUCTURE_TYPE_TILE_PIPELINE_CREATE_INFO;
  info.chain.structSize     = sizeof(info);
  info.label                = "dump_frag";
  info.library              = t->library;
  info.layout               = t->layout->pipelineLayout;
  info.entryPoint           = "dump_frag";
  info.pColorFormats        = &format;
  info.colorAttachmentCount = 1u;
  info.sampleCount          = samples;

  if ((result = GPUCreateTilePipeline(t->device, &info, &tile)) != GPU_OK)
    fprintf(stderr, "tile fragments: dump_frag samples=%u: tile pipeline %d\n", samples, (int)result);

  return tile;
}

static GPUResult
tf_render(TFTest *t, const char *vertex, const char *fragment, bool color, uint32_t samples,
          GPURenderPipeline **pipeline) {
  GPURenderPipelineCreateInfo info   = {0};
  GPUColorTargetState         target = {0};
  GPUResult                   result;

  target.format                = GPU_FORMAT_RGBA8_UNORM;
  target.blend.writeMask       = color ? GPU_COLOR_WRITE_ALL : 0u;
  info.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PIPELINE_CREATE_INFO;
  info.chain.structSize        = sizeof(info);
  info.label                   = fragment;
  info.library                 = t->library;
  info.layout                  = t->layout->pipelineLayout;
  info.vertexEntry             = vertex;
  info.fragmentEntry           = fragment;
  info.pColorTargets           = &target;
  info.colorTargetCount        = 1u;
  info.primitiveTopology       = GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  info.cullMode                = GPU_CULL_MODE_NONE;
  info.multisample.sampleCount = samples;
  info.multisample.sampleMask  = UINT32_MAX;

  if ((result = GPUCreateRenderPipeline(t->device, &info, pipeline)) != GPU_OK && result != GPU_ERROR_UNSUPPORTED)
    fprintf(stderr, "tile fragments: %s samples=%u: render pipeline %d\n", fragment, samples, (int)result);

  return result;
}

static bool
tf_texture(TFTest *t, uint32_t samples, GPUTextureUsageFlags usage, GPUTexture **texture, GPUTextureView **view) {
  GPUTextureCreateInfo     info     = {0};
  GPUTextureViewCreateInfo viewInfo = {0};

  info.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.dimension        = GPU_TEXTURE_DIMENSION_2D;
  info.format           = GPU_FORMAT_RGBA8_UNORM;
  info.width            = TF_WIDTH;
  info.height           = TF_HEIGHT;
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
tf_buffer(TFTest *t, uint64_t size, GPUBufferUsageFlags usage) {
  GPUBufferCreateInfo info   = {0};
  GPUBuffer          *buffer = NULL;

  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.sizeBytes        = size;
  info.usage            = usage;

  return GPUCreateBuffer(t->device, &info, &buffer) == GPU_OK ? buffer : NULL;
}

/* a draw with its group bound after its pipeline */
static void
tf_draw(GPURenderPassEncoder *pass, GPURenderPipeline *pipeline, GPUBindGroup *group,
        uint32_t first, uint32_t count) {
  GPUBindRenderPipeline(pass, pipeline);
  GPUBindRenderGroup(pass, 0u, group, 0u, NULL);
  GPUDraw(pass, count, 1u, first, 0u);
}

static bool
tf_dump(GPURenderPassEncoder *pass, GPUTilePipeline *tile, GPUBindGroup *group) {
  return GPUBindTilePipeline(pass, tile) == GPU_OK
         && GPUBindTileGroup(pass, 0u, group, 0u, NULL) == GPU_OK
         && GPUDispatchThreadsPerTile(pass, TF_THREADS, TF_THREADS) == GPU_OK;
}

/* 1: passed, 0: failed, -1: skipped (no fragments in raster order) */
static int
tf_run(TFTest *t, const TFCase *c) {
  GPURenderPassColorAttachment color      = {0};
  GPURenderPassCreateInfo      passInfo   = {0};
  GPUTileRenderPassEXT         tilePass   = {0};
  GPUTilePipelineProperties    properties = {0};
  GPUBindGroupCreateInfo       groupInfo  = {0};
  GPUBindGroupEntry            entries[3];
  GPUBufferBarrier             bufferBarriers[3];
  GPUTextureBarrier            textureBarrier = {0};
  GPUBarrierBatch              batch      = {0};
  GPUBufferTextureCopyRegion   region     = {0};
  GPUBufferCopyRegion          copy       = {0};
  GPUQueueSubmitInfo           submit     = {0};
  GPURenderPipeline           *init = NULL, *accumulate = NULL, *mark = NULL;
  GPUTilePipeline             *dump = NULL;
  GPUTexture                  *target     = NULL, *multisample = NULL;
  GPUTextureView              *targetView = NULL, *multisampleView = NULL;
  GPUBuffer                   *config = NULL, *corners = NULL, *out[2] = {NULL, NULL}, *readback = NULL;
  GPUBindGroup                *groups[2] = {NULL, NULL};
  GPUCommandBuffer            *command = NULL;
  GPURenderPassEncoder        *pass   = NULL;
  GPUTransferPassEncoder      *transfer;
  GPUFence                    *fence  = NULL;
  uint8_t                     *bytes  = NULL;
  uint32_t                    *fill   = NULL;
  uint32_t                     configWords[4], length, dumps, i, errors;
  uint64_t                     outSize;
  GPUResult                    result;
  int                          status = 0;

#define REQUIRE(expr) do { \
  if (!(expr)) { \
    fprintf(stderr, "tile fragments %s samples=%u tile=%ux%u line=%u: %s\n", \
            tf_labels[c->kind], c->samples, c->tileWidth, c->tileHeight, __LINE__, #expr); \
    goto cleanup; \
  } \
} while (0)

  errors  = t->errors;
  dumps   = c->kind == TF_SPLITS ? 2u : 1u;
  outSize = (uint64_t)TF_WIDTH * TF_HEIGHT * c->samples * TF_WORDS * sizeof(uint32_t);

  /* a device whose fragments can't run in order refuses them alone, each of them */
  result = tf_render(t, "frag_tris", "frag_accumulate", false, c->samples, &accumulate);
  if (result == GPU_ERROR_UNSUPPORTED) {
    REQUIRE(tf_render(t, "frag_full", "frag_init", false, c->samples, &init) == GPU_ERROR_UNSUPPORTED);
    REQUIRE(tf_render(t, "frag_tris", "frag_mark", true, c->samples, &mark) == GPU_ERROR_UNSUPPORTED);
    printf("tile fragments %s samples=%u: no fragments in raster order, refused, skipped\n", tf_labels[c->kind],
           c->samples);
    return -1;
  }
  REQUIRE(result == GPU_OK);
  REQUIRE(tf_render(t, "frag_full", "frag_init", false, c->samples, &init) == GPU_OK);
  REQUIRE(c->kind != TF_MARK || tf_render(t, "frag_tris", "frag_mark", true, c->samples, &mark) == GPU_OK);
  REQUIRE((dump = tf_tile(t, c->samples)));

  tilePass.chain.sType      = GPU_STRUCTURE_TYPE_TILE_RENDER_PASS_EXT;
  tilePass.chain.structSize = sizeof(tilePass);
  tilePass.tileWidth        = c->tileWidth;
  tilePass.tileHeight       = c->tileHeight;

  REQUIRE(GPUGetTilePipelineProperties(dump, &properties) == GPU_OK && properties.imageblockSampleLength);
  REQUIRE(properties.maxThreadsPerThreadgroup >= TF_THREADS * TF_THREADS);
  tilePass.imageblockSampleLength = properties.imageblockSampleLength;
  length = GPUGetRenderPipelineImageblockSampleLength(accumulate);
  tilePass.imageblockSampleLength = length > tilePass.imageblockSampleLength ? length : tilePass.imageblockSampleLength;
  length = mark ? GPUGetRenderPipelineImageblockSampleLength(mark) : 0u;
  tilePass.imageblockSampleLength = length > tilePass.imageblockSampleLength ? length : tilePass.imageblockSampleLength;

  REQUIRE(tf_texture(t, 1u, GPU_TEXTURE_USAGE_COLOR_TARGET | GPU_TEXTURE_USAGE_COPY_SRC, &target, &targetView));
  REQUIRE(c->samples == 1u
          || tf_texture(t, c->samples, GPU_TEXTURE_USAGE_COLOR_TARGET, &multisample, &multisampleView));

  configWords[0] = TF_WIDTH;
  configWords[1] = TF_HEIGHT;
  configWords[2] = TF_THREADS;
  configWords[3] = 0u;

  REQUIRE((config = tf_buffer(t, sizeof(configWords), GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST)));
  REQUIRE((corners = tf_buffer(t, sizeof(t->corners), GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST)));
  REQUIRE((readback = tf_buffer(t, TF_IMAGE + dumps * outSize, GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_COPY_SRC)));
  REQUIRE((fill = malloc((size_t)outSize)) && (bytes = malloc((size_t)(TF_IMAGE + dumps * outSize))));
  memset(fill, 0xA5, (size_t)outSize);
  REQUIRE(GPUQueueWriteBuffer(t->queue, config, 0u, configWords, sizeof(configWords)) == GPU_OK);
  REQUIRE(GPUQueueWriteBuffer(t->queue, corners, 0u, t->corners, sizeof(t->corners)) == GPU_OK);

  for (i = 0u; i < dumps; i++) {
    REQUIRE((out[i] = tf_buffer(t, outSize, GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST)));
    REQUIRE(GPUQueueWriteBuffer(t->queue, out[i], 0u, fill, outSize) == GPU_OK);

    memset(entries, 0, sizeof(entries));
    entries[0].binding       = 1u;
    entries[0].bindingType   = GPU_BINDING_STORAGE_BUFFER;
    entries[0].buffer.buffer = out[i];
    entries[0].buffer.size   = outSize;
    entries[1].binding       = 2u;
    entries[1].bindingType   = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
    entries[1].buffer.buffer = corners;
    entries[1].buffer.size   = sizeof(t->corners);
    entries[2].binding       = 3u;
    entries[2].bindingType   = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
    entries[2].buffer.buffer = config;
    entries[2].buffer.size   = sizeof(configWords);
    groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
    groupInfo.chain.structSize = sizeof(groupInfo);
    groupInfo.layout           = t->layout->bindGroupLayouts[0];
    groupInfo.pEntries         = entries;
    groupInfo.entryCount       = 3u;
    REQUIRE(GPUCreateBindGroup(t->device, &groupInfo, &groups[i]) == GPU_OK);
  }

  REQUIRE(GPUAcquireCommandBuffer(t->queue, "tile-fragments", &command) == GPU_OK);

  memset(bufferBarriers, 0, sizeof(bufferBarriers));
  bufferBarriers[0].buffer    = config;
  bufferBarriers[0].sizeBytes = sizeof(configWords);
  bufferBarriers[0].srcAccess = GPU_ACCESS_TRANSFER_WRITE;
  bufferBarriers[0].dstAccess = GPU_ACCESS_SHADER_READ;
  bufferBarriers[1].buffer    = corners;
  bufferBarriers[1].sizeBytes = sizeof(t->corners);
  bufferBarriers[1].srcAccess = GPU_ACCESS_TRANSFER_WRITE;
  bufferBarriers[1].dstAccess = GPU_ACCESS_SHADER_READ;
  batch.srcStages          = GPU_STAGE_TRANSFER;
  batch.dstStages          = GPU_STAGE_VERTEX | GPU_STAGE_TILE;
  batch.pBufferBarriers    = bufferBarriers;
  batch.bufferBarrierCount = 2u;
  GPUEncodeBarriers(command, &batch);

  memset(bufferBarriers, 0, sizeof(bufferBarriers));
  for (i = 0u; i < dumps; i++) {
    bufferBarriers[i].buffer    = out[i];
    bufferBarriers[i].sizeBytes = outSize;
    bufferBarriers[i].srcAccess = GPU_ACCESS_TRANSFER_WRITE;
    bufferBarriers[i].dstAccess = GPU_ACCESS_SHADER_WRITE;
  }
  memset(&batch, 0, sizeof(batch));
  batch.srcStages          = GPU_STAGE_TRANSFER;
  batch.dstStages          = GPU_STAGE_TILE;
  batch.pBufferBarriers    = bufferBarriers;
  batch.bufferBarrierCount = dumps;
  GPUEncodeBarriers(command, &batch);

  color.view        = multisampleView ? multisampleView : targetView;
  color.resolveView = multisampleView ? targetView : NULL;
  color.loadOp      = GPU_LOAD_OP_CLEAR;
  color.storeOp     = GPU_STORE_OP_STORE;
  passInfo.chain.sType          = GPU_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  passInfo.chain.structSize     = sizeof(passInfo);
  passInfo.chain.pNext          = &tilePass;
  passInfo.pColorAttachments    = &color;
  passInfo.colorAttachmentCount = 1u;
  REQUIRE((pass = GPUBeginRenderPass(command, &passInfo)));

  tf_draw(pass, init, groups[0], 0u, 3u);
  if (mark)
    tf_draw(pass, mark, groups[0], 0u, TF_MARKS * 3u);

  if (c->kind == TF_SPLITS) {
    tf_draw(pass, accumulate, groups[0], 0u, TF_SPLIT * 3u);
    REQUIRE(tf_dump(pass, dump, groups[0]));
    tf_draw(pass, accumulate, groups[1], TF_SPLIT * 3u, (TF_TRIS - TF_SPLIT) * 3u);
    REQUIRE(tf_dump(pass, dump, groups[1]));
  } else {
    tf_draw(pass, accumulate, groups[0], 0u, TF_TRIS * 3u);
    REQUIRE(tf_dump(pass, dump, groups[0]));
  }

  GPUEndRenderPass(pass);
  pass = NULL;

  memset(bufferBarriers, 0, sizeof(bufferBarriers));
  for (i = 0u; i < dumps; i++) {
    bufferBarriers[i].buffer    = out[i];
    bufferBarriers[i].sizeBytes = outSize;
    bufferBarriers[i].srcAccess = GPU_ACCESS_SHADER_WRITE;
    bufferBarriers[i].dstAccess = GPU_ACCESS_TRANSFER_READ;
  }
  textureBarrier.texture    = target;
  textureBarrier.srcAccess  = GPU_ACCESS_COLOR_WRITE;
  textureBarrier.dstAccess  = GPU_ACCESS_TRANSFER_READ;
  textureBarrier.mipCount   = 1u;
  textureBarrier.layerCount = 1u;
  memset(&batch, 0, sizeof(batch));
  batch.srcStages           = GPU_STAGE_FRAGMENT | GPU_STAGE_TILE;
  batch.dstStages           = GPU_STAGE_TRANSFER;
  batch.pBufferBarriers     = bufferBarriers;
  batch.bufferBarrierCount  = dumps;
  batch.pTextureBarriers    = &textureBarrier;
  batch.textureBarrierCount = 1u;
  GPUEncodeBarriers(command, &batch);

  REQUIRE((transfer = GPUBeginTransferPass(command, "tile-fragments-readback")));
  region.bytesPerRow        = TF_ROW;
  region.rowsPerImage       = TF_HEIGHT;
  region.texture.width      = TF_WIDTH;
  region.texture.height     = TF_HEIGHT;
  region.texture.depth      = 1u;
  region.texture.layerCount = 1u;
  GPUCopyTextureToBuffer(transfer, target, readback, &region);
  for (i = 0u; i < dumps; i++) {
    copy.dstOffset = TF_IMAGE + i * outSize;
    copy.sizeBytes = outSize;
    GPUCopyBufferToBuffer(transfer, out[i], readback, &copy);
  }
  GPUEndTransferPass(transfer);

  REQUIRE(GPUCreateFence(t->device, NULL, &fence) == GPU_OK);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;
  submit.fence              = fence;
  REQUIRE(GPUQueueSubmit(t->queue, &submit) == GPU_OK);
  command = NULL;
  REQUIRE(GPUWaitFence(fence, UINT64_C(5000000000)) == GPU_OK);
  REQUIRE(GPUQueueReadBuffer(t->queue, readback, 0u, bytes, TF_IMAGE + dumps * outSize) == GPU_OK);

  for (i = 0u; i < dumps; i++)
    REQUIRE(tf_check_words(t, c, (const uint32_t *)(bytes + TF_IMAGE + i * outSize), i));
  REQUIRE(c->samples != 1u || tf_check_pixels(t, c, bytes));
  REQUIRE(t->errors == errors);
  status = 1;

cleanup:
  if (pass)
    GPUEndRenderPass(pass);
  if (command)
    GPUDiscardCommandBuffer(command);
  printf("tile fragments %s samples=%u tile=%ux%u sampleBytes=%u: %s\n",
         tf_labels[c->kind], c->samples, c->tileWidth, c->tileHeight,
         tilePass.imageblockSampleLength, status ? "pass" : "fail");
  GPUDestroyFence(fence);
  for (i = 0u; i < 2u; i++) {
    GPUDestroyBindGroup(groups[i]);
    GPUDestroyBuffer(out[i]);
  }
  GPUDestroyBuffer(readback);
  GPUDestroyBuffer(corners);
  GPUDestroyBuffer(config);
  GPUDestroyTextureView(multisampleView);
  GPUDestroyTexture(multisample);
  GPUDestroyTextureView(targetView);
  GPUDestroyTexture(target);
  GPUDestroyRenderPipeline(init);
  GPUDestroyRenderPipeline(accumulate);
  GPUDestroyRenderPipeline(mark);
  GPUDestroyTilePipeline(dump);
  free(bytes);
  free(fill);
  return status;
#undef REQUIRE
}

/* the library's ordinary entries on any device: frag_plain draws the marks' colors, the tile kernel's pipeline is
 * made. 1: passed, 0: failed */
static int
tf_plain(TFTest *t) {
  static const TFCase          c          = {TF_MARK, 1u, 0u, 0u};
  GPURenderPassColorAttachment color      = {0};
  GPURenderPassCreateInfo      passInfo   = {0};
  GPUBindGroupCreateInfo       groupInfo  = {0};
  GPUBindGroupEntry            entries[3];
  GPUBufferBarrier             bufferBarrier  = {0};
  GPUTextureBarrier            textureBarrier = {0};
  GPUBarrierBatch              batch      = {0};
  GPUBufferTextureCopyRegion   region     = {0};
  GPUQueueSubmitInfo           submit     = {0};
  GPURenderPipeline           *plain      = NULL;
  GPUTilePipeline             *dump       = NULL;
  GPUTexture                  *target     = NULL;
  GPUTextureView              *targetView = NULL;
  GPUBuffer                   *config = NULL, *corners = NULL, *out = NULL, *readback = NULL;
  GPUBindGroup                *group  = NULL;
  GPUCommandBuffer            *command = NULL;
  GPURenderPassEncoder        *pass   = NULL;
  GPUTransferPassEncoder      *transfer;
  GPUFence                    *fence  = NULL;
  uint8_t                     *bytes  = NULL;
  uint32_t                     errors;
  int                          status = 0;

#define REQUIRE(expr) do { \
  if (!(expr)) { \
    fprintf(stderr, "tile fragments plain line=%u: %s\n", __LINE__, #expr); \
    goto cleanup; \
  } \
} while (0)

  errors = t->errors;

  REQUIRE(tf_render(t, "frag_tris", "frag_plain", true, 1u, &plain) == GPU_OK);
  REQUIRE((dump = tf_tile(t, 1u)));
  REQUIRE(tf_texture(t, 1u, GPU_TEXTURE_USAGE_COLOR_TARGET | GPU_TEXTURE_USAGE_COPY_SRC, &target, &targetView));
  REQUIRE((config = tf_buffer(t, 16u, GPU_BUFFER_USAGE_STORAGE)));
  REQUIRE((out = tf_buffer(t, 16u, GPU_BUFFER_USAGE_STORAGE)));
  REQUIRE((corners = tf_buffer(t, sizeof(t->corners), GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST)));
  REQUIRE((readback = tf_buffer(t, TF_IMAGE, GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_COPY_SRC)));
  REQUIRE((bytes = malloc(TF_IMAGE)));
  REQUIRE(GPUQueueWriteBuffer(t->queue, corners, 0u, t->corners, sizeof(t->corners)) == GPU_OK);

  memset(entries, 0, sizeof(entries));
  entries[0].binding       = 1u;
  entries[0].bindingType   = GPU_BINDING_STORAGE_BUFFER;
  entries[0].buffer.buffer = out;
  entries[0].buffer.size   = 16u;
  entries[1].binding       = 2u;
  entries[1].bindingType   = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
  entries[1].buffer.buffer = corners;
  entries[1].buffer.size   = sizeof(t->corners);
  entries[2].binding       = 3u;
  entries[2].bindingType   = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
  entries[2].buffer.buffer = config;
  entries[2].buffer.size   = 16u;
  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = t->layout->bindGroupLayouts[0];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = 3u;
  REQUIRE(GPUCreateBindGroup(t->device, &groupInfo, &group) == GPU_OK);

  REQUIRE(GPUAcquireCommandBuffer(t->queue, "tile-fragments-plain", &command) == GPU_OK);

  bufferBarrier.buffer    = corners;
  bufferBarrier.sizeBytes = sizeof(t->corners);
  bufferBarrier.srcAccess = GPU_ACCESS_TRANSFER_WRITE;
  bufferBarrier.dstAccess = GPU_ACCESS_SHADER_READ;
  batch.srcStages          = GPU_STAGE_TRANSFER;
  batch.dstStages          = GPU_STAGE_VERTEX;
  batch.pBufferBarriers    = &bufferBarrier;
  batch.bufferBarrierCount = 1u;
  GPUEncodeBarriers(command, &batch);

  color.view        = targetView;
  color.loadOp      = GPU_LOAD_OP_CLEAR;
  color.storeOp     = GPU_STORE_OP_STORE;
  passInfo.chain.sType          = GPU_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  passInfo.chain.structSize     = sizeof(passInfo);
  passInfo.pColorAttachments    = &color;
  passInfo.colorAttachmentCount = 1u;
  REQUIRE((pass = GPUBeginRenderPass(command, &passInfo)));
  tf_draw(pass, plain, group, 0u, TF_MARKS * 3u);
  GPUEndRenderPass(pass);
  pass = NULL;

  textureBarrier.texture    = target;
  textureBarrier.srcAccess  = GPU_ACCESS_COLOR_WRITE;
  textureBarrier.dstAccess  = GPU_ACCESS_TRANSFER_READ;
  textureBarrier.mipCount   = 1u;
  textureBarrier.layerCount = 1u;
  memset(&batch, 0, sizeof(batch));
  batch.srcStages           = GPU_STAGE_FRAGMENT;
  batch.dstStages           = GPU_STAGE_TRANSFER;
  batch.pTextureBarriers    = &textureBarrier;
  batch.textureBarrierCount = 1u;
  GPUEncodeBarriers(command, &batch);

  REQUIRE((transfer = GPUBeginTransferPass(command, "tile-fragments-plain-readback")));
  region.bytesPerRow        = TF_ROW;
  region.rowsPerImage       = TF_HEIGHT;
  region.texture.width      = TF_WIDTH;
  region.texture.height     = TF_HEIGHT;
  region.texture.depth      = 1u;
  region.texture.layerCount = 1u;
  GPUCopyTextureToBuffer(transfer, target, readback, &region);
  GPUEndTransferPass(transfer);

  REQUIRE(GPUCreateFence(t->device, NULL, &fence) == GPU_OK);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;
  submit.fence              = fence;
  REQUIRE(GPUQueueSubmit(t->queue, &submit) == GPU_OK);
  command = NULL;
  REQUIRE(GPUWaitFence(fence, UINT64_C(5000000000)) == GPU_OK);
  REQUIRE(GPUQueueReadBuffer(t->queue, readback, 0u, bytes, TF_IMAGE) == GPU_OK);
  REQUIRE(tf_check_pixels(t, &c, bytes));
  REQUIRE(t->errors == errors);
  status = 1;

cleanup:
  if (pass)
    GPUEndRenderPass(pass);
  if (command)
    GPUDiscardCommandBuffer(command);
  printf("tile fragments plain: %s\n", status ? "pass" : "fail");
  GPUDestroyFence(fence);
  GPUDestroyBindGroup(group);
  GPUDestroyBuffer(readback);
  GPUDestroyBuffer(corners);
  GPUDestroyBuffer(out);
  GPUDestroyBuffer(config);
  GPUDestroyTextureView(targetView);
  GPUDestroyTexture(target);
  GPUDestroyRenderPipeline(plain);
  GPUDestroyTilePipeline(dump);
  free(bytes);
  return status;
#undef REQUIRE
}

int
main(int argc, char **argv) {
  static const TFCase cases[] = {
    {TF_ACCUMULATE, 1u, 16u, 16u},
    {TF_MARK,       1u, 16u, 16u},
    {TF_SPLITS,     1u, 16u, 16u},
    {TF_ACCUMULATE, 1u, 32u, 32u},
    {TF_SPLITS,     1u, 32u, 16u},
    {TF_ACCUMULATE, 2u, 16u, 16u},
    {TF_ACCUMULATE, 4u, 16u, 16u},
    {TF_MARK,       4u, 16u, 16u},
    {TF_SPLITS,     4u, 16u, 16u}
  };
  static const GPUFeature features[] = {GPU_FEATURE_COMPUTE, GPU_FEATURE_TILE_SHADERS, GPU_FEATURE_IMAGEBLOCKS};
  GPUInstanceCreateInfo  instanceInfo = {0};
  GPUDeviceCreateInfo    deviceInfo   = {0};
  GPURuntimeConfig       runtime      = {0};
  GPUFormatCapabilities  caps         = {0};
  TFTest                 t            = {0};
  GPUInstance           *instance     = NULL;
  GPUAdapter            *adapter      = NULL;
  void                  *bytecode;
  uint64_t               size;
  uint32_t               i, passed = 0u, skipped = 0u;
  GPUResult              result;
  int                    status;
  bool                   ok = false;

  if (argc != 3) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <tile_fragments.us>\n", argv[0]);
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
    puts("tile fragments: no adapter");
    return 77;
  }

  for (i = 0u; i < GPU_ARRAY_LEN(features); i++) {
    if (!GPUIsFeatureSupported(adapter, features[i])) {
      printf("tile fragments: feature %u unsupported\n", (unsigned)features[i]);
      GPUDestroyInstance(instance);
      return 77;
    }
  }

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = features;
  deviceInfo.required.featureCount = GPU_ARRAY_LEN(features);

  if (gpu_test_create_device(adapter, &deviceInfo, &t.device) != GPU_OK || !t.device) {
    fprintf(stderr, "tile fragments: no device\n");
    goto cleanup;
  }

  GPUSetDeviceErrorCallback(t.device, tf_error, &t);
  t.queue = GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);

  runtime.chain.sType      = GPU_STRUCTURE_TYPE_RUNTIME_CONFIG;
  runtime.chain.structSize = sizeof(runtime);
  runtime.validationMode   = GPU_VALIDATION_BASIC;
  if (GPUConfigureRuntime(t.device, &runtime) != GPU_OK) {
    fprintf(stderr, "tile fragments: runtime validation unavailable\n");
    goto cleanup;
  }

  if (!(bytecode = gpu_test_read_file(argv[2], &size))) {
    fprintf(stderr, "tile fragments: %s unreadable\n", argv[2]);
    goto cleanup;
  }

  /* a target that can't order fragments loads the library all the same */
  result = GPUCreateShaderLibraryFromUSL(t.device, bytecode, size, &t.library);
  ok     = result == GPU_OK
           && GPUCreateShaderLayout(t.device, t.library, &t.layout) == GPU_OK
           && t.layout->bindGroupLayoutCount == 1u;
  free(bytecode);

  if (!ok) {
    fprintf(stderr, "tile fragments: library (%d) or layout failed\n", (int)result);
    goto cleanup;
  }

  if (GPUGetFormatCapabilities(adapter, GPU_FORMAT_RGBA8_UNORM, &caps) != GPU_OK) {
    ok = false;
    goto cleanup;
  }

  tf_place(&t);

  status  = tf_plain(&t);
  ok      = status != 0;
  passed += status > 0;

  for (i = 0u; i < GPU_ARRAY_LEN(cases); i++) {
    if (cases[i].samples > 1u && !(caps.supportedSampleCounts & cases[i].samples)) {
      printf("tile fragments %s samples=%u: unsupported, skipped\n", tf_labels[cases[i].kind], cases[i].samples);
      skipped++;
      continue;
    }

    status   = tf_run(&t, &cases[i]);
    ok       = status != 0 && ok;
    passed  += status > 0;
    skipped += status < 0;
  }

  printf("tile fragments on %s: %u passed, %u skipped, %s\n", argv[1], passed, skipped, ok ? "pass" : "fail");
  if (ok && !passed) {
    GPUDestroyShaderLayout(t.layout);
    GPUDestroyShaderLibrary(t.library);
    GPUDestroyDevice(t.device);
    GPUDestroyInstance(instance);
    return 77;
  }

cleanup:
  GPUDestroyShaderLayout(t.layout);
  GPUDestroyShaderLibrary(t.library);
  GPUDestroyDevice(t.device);
  GPUDestroyInstance(instance);
  return ok ? 0 : 1;
}
