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

/* push constant structs whose size isn't a multiple of 4: a layout rounds it
 * up to whole words, a push reads the bytes it names and no more, and an
 * offset off a word is refused. compute, render and tile work each push the
 * struct of every push_sizes_*.usl and give its fields back. no pipeline is
 * made of a layout too small for the struct or without the work's stage */

#if !defined(_WIN32)
#  define _DEFAULT_SOURCE
#  define _DARWIN_C_SOURCE
#  include <sys/mman.h>
#  include <unistd.h>
#endif

#include "test.h"
#include <gpu/tile.h>

enum {
  PS_KINDS  = 4,
  PS_SIZE   = 16, /* the target, one tile */
  PS_CELL   = PS_SIZE / PS_KINDS,
  PS_ROW    = 256,
  PS_STRIDE = 256 /* each kind's place in the output, a storage offset every device takes */
};

/* the bytes pushed and the fields they give; the word's other three bytes
 * stay the pipeline bind's zeros */
static const struct {
  const char *label;
  uint32_t    size;
  uint8_t     bytes[8];
  float       fields[4];
} ps_kinds[PS_KINDS] = {
  {"bool",         1u, {1u},                                       {40.0f, 0.0f, 0.0f, 255.0f}},
  {"half",         2u, {0x00u, 0x51u},                             {40.0f, 0.0f, 0.0f, 255.0f}},
  {"three halves", 6u, {0x00u, 0x51u, 0x00u, 0x55u, 0x80u, 0x57u}, {40.0f, 80.0f, 120.0f, 255.0f}},
  {"word's byte",  1u, {40u, 0xFFu, 0xFFu, 0xFFu},                 {40.0f, 0.0f, 0.0f, 255.0f}}
};

typedef struct PSKind {
  GPUShaderLibrary   *library;
  GPUShaderLayout    *layout;
  GPUPipelineLayout  *own; /* the word's, made for the byte it is given */
  const uint8_t      *bytes;
  GPUComputePipeline *compute;
  GPURenderPipeline  *render;
  GPUTilePipeline    *tile;
  GPUBindGroup       *group;
} PSKind;

typedef struct PSTest {
  GPUDevice *device;
  GPUQueue  *queue;
  PSKind     kinds[PS_KINDS];
  uint32_t   errors;
  bool       tiles;
} PSTest;

#define REQUIRE(expr) do { \
  if (!(expr)) { \
    fprintf(stderr, "push sizes line=%u: %s\n", __LINE__, #expr); \
    goto cleanup; \
  } \
} while (0)

static void
ps_error(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  PSTest *t = userData;

  (void)device;
  t->errors++;
  fprintf(stderr, "push sizes: device error: %s\n", error && error->message ? error->message : "?");
}

/* the bytes at the very end of a readable page: reading one past them faults */
static uint8_t*
ps_atPageEnd(const uint8_t *bytes, uint32_t size) {
#if defined(_WIN32)
  uint8_t *copy = malloc(size);

  if (copy)
    memcpy(copy, bytes, size);
  return copy;
#else
  uint8_t *pages;
  size_t   page;

  page  = (size_t)sysconf(_SC_PAGESIZE);
  pages = mmap(NULL, 2u * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (pages == MAP_FAILED || mprotect(pages + page, page, PROT_NONE) != 0)
    return NULL;

  return memcpy(pages + page - size, bytes, size);
#endif
}

/* the limit counts whole words, and no size wraps around to a small one */
static bool
ps_checkLimits(PSTest *t) {
  GPUDeviceCapabilities       caps;
  GPUPipelineLayoutCreateInfo info   = {0};
  GPUPipelineLayout          *layout = NULL;
  uint32_t                    limit, i, refused[3];
  GPUResult                   result;

  if (GPUGetDeviceCapabilities(t->device, &caps) != GPU_OK)
    return false;

  limit = caps.limits.maxPushConstantSizeBytes & ~3u;
  if (limit > 4096u)
    limit = 4096u;

  info.chain.sType           = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  info.chain.structSize      = sizeof(info);
  info.pushConstantStages    = GPU_SHADER_STAGE_COMPUTE_BIT;
  info.pushConstantSizeBytes = limit - 3u;
  if (GPUCreatePipelineLayout(t->device, &info, &layout) != GPU_OK) {
    fprintf(stderr, "push sizes: %u bytes refused, the limit is %u\n", info.pushConstantSizeBytes, limit);
    return false;
  }
  GPUDestroyPipelineLayout(layout);

  refused[0] = limit + 1u;
  refused[1] = UINT32_MAX;
  refused[2] = UINT32_MAX - 3u;
  for (i = 0u; i < GPU_ARRAY_LEN(refused); i++) {
    info.pushConstantSizeBytes = refused[i];
    result = GPUCreatePipelineLayout(t->device, &info, &layout);
    if (result != GPU_ERROR_INVALID_ARGUMENT || layout) {
      fprintf(stderr, "push sizes: %u bytes accepted, the limit is %u\n", refused[i], limit);
      GPUDestroyPipelineLayout(layout);
      return false;
    }
  }

  return true;
}

/* the kind's compute, render or tile pipeline (work 0, 1, 2) with this layout, into made */
static GPUResult
ps_make(PSTest *t, const PSKind *kind, GPUPipelineLayout *layout, uint32_t work, PSKind *made) {
  static const GPUFormat       format  = GPU_FORMAT_RGBA8_UNORM;
  GPUComputePipelineCreateInfo compute = {0};
  GPURenderPipelineCreateInfo  render  = {0};
  GPUTilePipelineCreateInfo    tile    = {0};
  GPUColorTargetState          color   = {0};

  if (work == 0u) {
    compute.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    compute.chain.structSize = sizeof(compute);
    compute.library          = kind->library;
    compute.layout           = layout;
    compute.entryPoint       = "from_compute";
    return GPUCreateComputePipeline(t->device, &compute, &made->compute);
  }

  if (work == 1u) {
    color.format                   = format;
    color.blend.writeMask          = GPU_COLOR_WRITE_ALL;
    render.chain.sType             = GPU_STRUCTURE_TYPE_RENDER_PIPELINE_CREATE_INFO;
    render.chain.structSize        = sizeof(render);
    render.library                 = kind->library;
    render.layout                  = layout;
    render.vertexEntry             = "cover";
    render.fragmentEntry           = "from_draw";
    render.pColorTargets           = &color;
    render.colorTargetCount        = 1u;
    render.primitiveTopology       = GPU_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    render.cullMode                = GPU_CULL_MODE_NONE;
    render.multisample.sampleCount = 1u;
    render.multisample.sampleMask  = UINT32_MAX;
    return GPUCreateRenderPipeline(t->device, &render, &made->render);
  }

  tile.chain.sType          = GPU_STRUCTURE_TYPE_TILE_PIPELINE_CREATE_INFO;
  tile.chain.structSize     = sizeof(tile);
  tile.library              = kind->library;
  tile.layout               = layout;
  tile.entryPoint           = "from_tile";
  tile.pColorFormats        = &format;
  tile.colorAttachmentCount = 1u;
  tile.sampleCount          = 1u;
  return GPUCreateTilePipeline(t->device, &tile, &made->tile);
}

static bool
ps_pipelines(PSTest *t, uint32_t index, const char *path) {
  GPUPipelineLayoutCreateInfo own = {0};
  GPUShaderReflection         reflection;
  GPUPipelineLayout          *layout;
  PSKind                     *kind;
  void                       *bytecode;
  uint64_t                    size;
  uint32_t                    work;
  bool                        word;

  kind = &t->kinds[index];
  word = index == PS_KINDS - 1u;

  REQUIRE((bytecode = gpu_test_read_file(path, &size)));
  REQUIRE(GPUCreateShaderLibraryFromUSL(t->device, bytecode, size, &kind->library) == GPU_OK);
  REQUIRE(GPUCreateShaderLayout(t->device, kind->library, &kind->layout) == GPU_OK
          && kind->layout->bindGroupLayoutCount == 1u);

  /* the reflection keeps the struct's own size */
  REQUIRE(GPUGetShaderReflection(kind->library, &reflection) == GPU_OK
          && reflection.pushConstantSizeBytes == (word ? 4u : ps_kinds[index].size));
  REQUIRE((kind->bytes = word ? ps_kinds[index].bytes : ps_atPageEnd(ps_kinds[index].bytes, ps_kinds[index].size)));

  layout = kind->layout->pipelineLayout;
  if (word) {
    own.chain.sType           = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    own.chain.structSize      = sizeof(own);
    own.ppBindGroupLayouts    = kind->layout->bindGroupLayouts;
    own.bindGroupLayoutCount  = 1u;
    own.pushConstantSizeBytes = ps_kinds[index].size;
    own.pushConstantStages    = GPU_SHADER_STAGE_COMPUTE_BIT | GPU_SHADER_STAGE_FRAGMENT_BIT;
    REQUIRE(GPUCreatePipelineLayout(t->device, &own, &kind->own) == GPU_OK);
    layout = kind->own;
  }

  for (work = 0u; work < (t->tiles ? 3u : 2u); work++)
    REQUIRE(ps_make(t, kind, layout, work, kind) == GPU_OK);

  free(bytecode);
  return true;

cleanup:
  fprintf(stderr, "push sizes: %s's pipelines\n", ps_kinds[index].label);
  free(bytecode);
  return false;
}

typedef struct PSRefusal {
  char     message[512];
  uint32_t count;
} PSRefusal;

static void
ps_refused(GPUDevice *device, const GPUDeviceErrorInfo *error, void *user) {
  PSRefusal *refusal = user;

  (void)device;
  snprintf(refusal->message, sizeof(refusal->message), "%s", error->message ? error->message : "");
  refusal->count++;
}

/* the three halves' 6 bytes with layouts of other sizes and stages: one refused says so once, with the entry point,
 * and makes nothing; one with room is taken as it is */
static bool
ps_checkLayouts(PSTest *t) {
  static const char *const entries[] = {"'from_compute'", "'from_draw'", "'from_tile'"};
  static const struct {
    uint32_t    size;
    bool        stage; /* the layout names the work's stage */
    const char *says;  /* NULL: taken */
  } cases[] = {
    {0u,  false, "reads 6 bytes of push constants, its layout has 0"},
    {4u,  true,  "reads 6 bytes of push constants, its layout has 4"},
    {8u,  false, "pushConstantStages"},
    {5u,  true,  NULL}, /* a layout of 8 */
    {64u, true,  NULL}
  };
  GPUPipelineLayoutCreateInfo info = {0};
  GPUShaderReflection         reflection;
  GPUPipelineLayout          *layout = NULL;
  const PSKind               *kind   = &t->kinds[2];
  PSKind                      made;
  PSRefusal                   refusal;
  GPUResult                   result;
  uint32_t                    i, work;
  bool                        ok = true, right;

  if (GPUGetShaderReflection(kind->library, &reflection) != GPU_OK)
    return false;

  GPUSetDeviceErrorCallback(t->device, ps_refused, &refusal);
  info.chain.sType          = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  info.chain.structSize     = sizeof(info);
  info.ppBindGroupLayouts   = kind->layout->bindGroupLayouts;
  info.bindGroupLayoutCount = 1u;

  for (work = 0u; work < (t->tiles ? 3u : 2u); work++) {
    for (i = 0u; i < GPU_ARRAY_LEN(cases); i++) {
      info.pushConstantSizeBytes = cases[i].size;
      info.pushConstantStages    = cases[i].size == 0u ? 0u : reflection.pushConstantStages;
      if (!cases[i].stage)
        info.pushConstantStages &= work == 1u ? ~GPU_SHADER_STAGE_FRAGMENT_BIT : GPU_SHADER_STAGE_FRAGMENT_BIT;

      memset(&made, 0, sizeof(made));
      memset(&refusal, 0, sizeof(refusal));
      result = GPUCreatePipelineLayout(t->device, &info, &layout);
      if (result == GPU_OK)
        result = ps_make(t, kind, layout, work, &made);

      if (cases[i].says)
        right = result == GPU_ERROR_INVALID_ARGUMENT && !made.compute && !made.render && !made.tile
                && refusal.count == 1u && strstr(refusal.message, entries[work])
                && strstr(refusal.message, cases[i].says);
      else
        right = result == GPU_OK && refusal.count == 0u && (made.compute || made.render || made.tile);

      if (!right) {
        fprintf(stderr, "push sizes: %s with a layout of %u bytes, stages 0x%x: result %d, %u errors: %s\n",
                entries[work], cases[i].size, (unsigned)info.pushConstantStages, (int)result,
                refusal.count, refusal.message);
        ok = false;
      }

      GPUDestroyTilePipeline(made.tile);
      GPUDestroyRenderPipeline(made.render);
      GPUDestroyComputePipeline(made.compute);
      GPUDestroyPipelineLayout(layout);
      layout = NULL;
    }
  }

  GPUSetDeviceErrorCallback(t->device, ps_error, t);
  return ok;
}

static bool
ps_run(PSTest *t) {
  static const uint8_t         other[4] = {9u, 9u, 9u, 9u};
  GPURenderPassColorAttachment color    = {0};
  GPURenderPassCreateInfo      passInfo = {0};
  GPUTileRenderPassEXT         tilePass = {0};
  GPUBufferCreateInfo          buffer   = {0};
  GPUTextureCreateInfo         texture  = {0};
  GPUTextureViewCreateInfo     viewInfo = {0};
  GPUBindGroupCreateInfo       groupInfo = {0};
  GPUBindGroupEntry            entry;
  GPUBufferBarrier             bufferBarrier  = {0};
  GPUTextureBarrier            textureBarrier = {0};
  GPUBarrierBatch              batch    = {0};
  GPUBufferTextureCopyRegion   region   = {0};
  GPUQueueSubmitInfo           submit   = {0};
  GPUViewport                  viewport = {0};
  GPUTexture                  *target   = NULL;
  GPUTextureView              *view     = NULL;
  GPUBuffer                   *out      = NULL, *pixels = NULL;
  GPUCommandBuffer            *command  = NULL;
  GPUComputePassEncoder       *compute;
  GPURenderPassEncoder        *pass     = NULL;
  GPUTransferPassEncoder      *transfer;
  GPUFence                    *fence    = NULL;
  float                        fields[PS_KINDS][PS_STRIDE / sizeof(float)];
  uint8_t                      image[PS_SIZE * PS_ROW];
  const uint8_t               *pixel;
  uint32_t                     i, c;
  bool                         ok = false;

  texture.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  texture.chain.structSize = sizeof(texture);
  texture.dimension        = GPU_TEXTURE_DIMENSION_2D;
  texture.format           = GPU_FORMAT_RGBA8_UNORM;
  texture.width            = PS_SIZE;
  texture.height           = PS_SIZE;
  texture.depthOrLayers    = 1u;
  texture.mipLevelCount    = 1u;
  texture.sampleCount      = 1u;
  texture.usage            = GPU_TEXTURE_USAGE_COLOR_TARGET | GPU_TEXTURE_USAGE_COPY_SRC;
  REQUIRE(GPUCreateTexture(t->device, &texture, &target) == GPU_OK);

  viewInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  viewInfo.chain.structSize = sizeof(viewInfo);
  viewInfo.viewType         = GPU_TEXTURE_VIEW_2D;
  viewInfo.format           = texture.format;
  viewInfo.mipLevelCount    = 1u;
  viewInfo.arrayLayerCount  = 1u;
  REQUIRE(GPUCreateTextureView(target, &viewInfo, &view) == GPU_OK);

  buffer.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer.chain.structSize = sizeof(buffer);
  buffer.sizeBytes        = sizeof(fields);
  buffer.usage            = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
  REQUIRE(GPUCreateBuffer(t->device, &buffer, &out) == GPU_OK);
  memset(fields, 0, sizeof(fields));
  REQUIRE(GPUQueueWriteBuffer(t->queue, out, 0u, fields, sizeof(fields)) == GPU_OK);
  buffer.sizeBytes = sizeof(image);
  buffer.usage     = GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
  REQUIRE(GPUCreateBuffer(t->device, &buffer, &pixels) == GPU_OK);

  memset(&entry, 0, sizeof(entry));
  entry.bindingType          = GPU_BINDING_STORAGE_BUFFER;
  entry.buffer.buffer        = out;
  entry.buffer.size          = PS_STRIDE;
  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.pEntries         = &entry;
  groupInfo.entryCount       = 1u;
  for (i = 0u; i < PS_KINDS; i++) {
    entry.buffer.offset = i * PS_STRIDE;
    groupInfo.layout    = t->kinds[i].layout->bindGroupLayouts[0];
    REQUIRE(GPUCreateBindGroup(t->device, &groupInfo, &t->kinds[i].group) == GPU_OK);
  }

  REQUIRE(GPUAcquireCommandBuffer(t->queue, "push-sizes", &command) == GPU_OK);
  bufferBarrier.buffer     = out;
  bufferBarrier.sizeBytes  = sizeof(fields);
  bufferBarrier.srcAccess  = GPU_ACCESS_TRANSFER_WRITE;
  bufferBarrier.dstAccess  = GPU_ACCESS_SHADER_WRITE;
  batch.srcStages          = GPU_STAGE_TRANSFER;
  batch.dstStages          = GPU_STAGE_COMPUTE;
  batch.pBufferBarriers    = &bufferBarrier;
  batch.bufferBarrierCount = 1u;
  GPUEncodeBarriers(command, &batch);

  /* an offset off a word changes nothing */
  REQUIRE((compute = GPUBeginComputePass(command, "push-sizes")));
  for (i = 0u; i < PS_KINDS; i++) {
    GPUBindComputePipeline(compute, t->kinds[i].compute);
    GPUBindComputeGroup(compute, 0u, t->kinds[i].group, 0u, NULL);
    GPUSetComputePushConstants(compute, 0u, ps_kinds[i].size, t->kinds[i].bytes);
    GPUSetComputePushConstants(compute, 1u, 1u, other);
    GPUSetComputePushConstants(compute, 2u, 2u, other);
    GPUDispatch(compute, 1u, 1u, 1u);
  }
  GPUEndComputePass(compute);

  color.view                    = view;
  color.loadOp                  = GPU_LOAD_OP_CLEAR;
  color.storeOp                 = GPU_STORE_OP_STORE;
  passInfo.chain.sType          = GPU_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  passInfo.chain.structSize     = sizeof(passInfo);
  passInfo.pColorAttachments    = &color;
  passInfo.colorAttachmentCount = 1u;
  viewport.width                = (float)PS_CELL;
  viewport.height               = (float)PS_SIZE;
  viewport.maxDepth             = 1.0f;
  REQUIRE((pass = GPUBeginRenderPass(command, &passInfo)));
  for (i = 0u; i < PS_KINDS; i++) {
    viewport.x = (float)(i * PS_CELL);
    GPUBindRenderPipeline(pass, t->kinds[i].render);
    GPUSetViewport(pass, &viewport);
    GPUSetRenderPushConstants(pass, 0u, ps_kinds[i].size, t->kinds[i].bytes);
    GPUSetRenderPushConstants(pass, 1u, 1u, other);
    GPUSetRenderPushConstants(pass, 2u, 2u, other);
    GPUDraw(pass, 3u, 1u, 0u, 0u);
  }
  GPUEndRenderPass(pass);
  pass = NULL;

  if (t->tiles) {
    bufferBarrier.srcAccess = GPU_ACCESS_SHADER_WRITE;
    batch.srcStages         = GPU_STAGE_COMPUTE;
    batch.dstStages         = GPU_STAGE_TILE;
    GPUEncodeBarriers(command, &batch);

    tilePass.chain.sType      = GPU_STRUCTURE_TYPE_TILE_RENDER_PASS_EXT;
    tilePass.chain.structSize = sizeof(tilePass);
    tilePass.tileWidth        = PS_SIZE;
    tilePass.tileHeight       = PS_SIZE;
    passInfo.chain.pNext      = &tilePass;
    color.loadOp              = GPU_LOAD_OP_LOAD;
    REQUIRE((pass = GPUBeginRenderPass(command, &passInfo)));
    for (i = 0u; i < PS_KINDS; i++) {
      REQUIRE(GPUBindTilePipeline(pass, t->kinds[i].tile) == GPU_OK);
      REQUIRE(GPUBindTileGroup(pass, 0u, t->kinds[i].group, 0u, NULL) == GPU_OK);
      REQUIRE(GPUSetTilePushConstants(pass, 0u, ps_kinds[i].size, t->kinds[i].bytes) == GPU_OK);
      REQUIRE(GPUSetTilePushConstants(pass, 1u, 1u, other) == GPU_ERROR_INVALID_ARGUMENT);
      REQUIRE(GPUSetTilePushConstants(pass, 2u, 2u, other) == GPU_ERROR_INVALID_ARGUMENT);
      REQUIRE(GPUDispatchThreadsPerTile(pass, 1u, 1u) == GPU_OK);
    }
    GPUEndRenderPass(pass);
    pass = NULL;
  }

  bufferBarrier.srcAccess    = GPU_ACCESS_SHADER_WRITE;
  bufferBarrier.dstAccess    = GPU_ACCESS_TRANSFER_READ;
  textureBarrier.texture     = target;
  textureBarrier.srcAccess   = GPU_ACCESS_COLOR_WRITE;
  textureBarrier.dstAccess   = GPU_ACCESS_TRANSFER_READ;
  textureBarrier.mipCount    = 1u;
  textureBarrier.layerCount  = 1u;
  batch.srcStages            = GPU_STAGE_COMPUTE | GPU_STAGE_FRAGMENT | (t->tiles ? GPU_STAGE_TILE : 0u);
  batch.dstStages            = GPU_STAGE_TRANSFER;
  batch.pTextureBarriers     = &textureBarrier;
  batch.textureBarrierCount  = 1u;
  GPUEncodeBarriers(command, &batch);

  REQUIRE((transfer = GPUBeginTransferPass(command, "push-sizes-readback")));
  region.bytesPerRow        = PS_ROW;
  region.rowsPerImage       = PS_SIZE;
  region.texture.width      = PS_SIZE;
  region.texture.height     = PS_SIZE;
  region.texture.depth      = 1u;
  region.texture.layerCount = 1u;
  GPUCopyTextureToBuffer(transfer, target, pixels, &region);
  GPUEndTransferPass(transfer);

  REQUIRE(GPUCreateFence(t->device, NULL, &fence) == GPU_OK);
  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;
  submit.fence              = fence;
  REQUIRE(GPUQueueSubmit(t->queue, &submit) == GPU_OK);
  command = NULL;
  REQUIRE(GPUWaitFence(fence, UINT64_C(5000000000)) == GPU_OK);
  REQUIRE(GPUQueueReadBuffer(t->queue, out, 0u, fields, sizeof(fields)) == GPU_OK);
  REQUIRE(GPUQueueReadBuffer(t->queue, pixels, 0u, image, sizeof(image)) == GPU_OK);
  REQUIRE(t->errors == 0u);

  ok = true;
  for (i = 0u; i < PS_KINDS; i++) {
    pixel = image + (PS_SIZE / 2u) * PS_ROW + (i * PS_CELL + PS_CELL / 2u) * 4u;
    for (c = 0u; c < 4u; c++) {
      if (fields[i][c] != ps_kinds[i].fields[c]
          || (float)pixel[c] != ps_kinds[i].fields[c]
          || (t->tiles && fields[i][4u + c] != ps_kinds[i].fields[c])) {
        fprintf(stderr, "push sizes: %s field %u: compute %g, render %u, tile %g, expected %g\n",
                ps_kinds[i].label, c, fields[i][c], pixel[c],
                t->tiles ? fields[i][4u + c] : -1.0f, ps_kinds[i].fields[c]);
        ok = false;
      }
    }
  }

cleanup:
  if (pass)
    GPUEndRenderPass(pass);
  if (command)
    GPUDiscardCommandBuffer(command);
  GPUDestroyFence(fence);
  GPUDestroyBuffer(pixels);
  GPUDestroyBuffer(out);
  GPUDestroyTextureView(view);
  GPUDestroyTexture(target);
  return ok;
}

int
main(int argc, char **argv) {
  static const GPUFeature features[] = {GPU_FEATURE_COMPUTE, GPU_FEATURE_TILE_SHADERS, GPU_FEATURE_IMAGEBLOCKS};
  GPUInstanceCreateInfo  instanceInfo = {0};
  GPUDeviceCreateInfo    deviceInfo   = {0};
  GPURuntimeConfig       runtime      = {0};
  PSTest                 t            = {0};
  GPUInstance           *instance     = NULL;
  GPUAdapter            *adapter      = NULL;
  uint32_t               i;
  bool                   ok = false;

  if (argc != 2 + PS_KINDS) {
    fprintf(stderr, "usage: %s <metal|vulkan|webgpu|dx12> <push_sizes_bool.us> <_half> <_halves> <_word>\n", argv[0]);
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
      || !GPUIsFeatureSupported(adapter, GPU_FEATURE_COMPUTE)) {
    GPUDestroyInstance(instance);
    puts("push sizes: no adapter");
    return 77;
  }

  t.tiles = GPUIsFeatureSupported(adapter, GPU_FEATURE_TILE_SHADERS)
            && GPUIsFeatureSupported(adapter, GPU_FEATURE_IMAGEBLOCKS);

  deviceInfo.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  deviceInfo.chain.structSize      = sizeof(deviceInfo);
  deviceInfo.required.pFeatures    = features;
  deviceInfo.required.featureCount = t.tiles ? GPU_ARRAY_LEN(features) : 1u;
  REQUIRE(gpu_test_create_device(adapter, &deviceInfo, &t.device) == GPU_OK && t.device);

  GPUSetDeviceErrorCallback(t.device, ps_error, &t);
  t.queue = GPUGetQueue(t.device, GPU_QUEUE_GRAPHICS, 0u);

  runtime.chain.sType      = GPU_STRUCTURE_TYPE_RUNTIME_CONFIG;
  runtime.chain.structSize = sizeof(runtime);
  runtime.validationMode   = GPU_VALIDATION_BASIC;
  REQUIRE(GPUConfigureRuntime(t.device, &runtime) == GPU_OK);

  ok = ps_checkLimits(&t);
  for (i = 0u; i < PS_KINDS; i++)
    ok = ps_pipelines(&t, i, argv[2u + i]) && ok;
  ok = ok && ps_checkLayouts(&t);
  ok = ok && ps_run(&t);
  printf("push sizes on %s: compute, render%s: %s\n", argv[1], t.tiles ? ", tile" : " (no tile shaders)", ok ? "pass" : "fail");

cleanup:
  for (i = 0u; i < PS_KINDS; i++) {
    GPUDestroyBindGroup(t.kinds[i].group);
    GPUDestroyTilePipeline(t.kinds[i].tile);
    GPUDestroyRenderPipeline(t.kinds[i].render);
    GPUDestroyComputePipeline(t.kinds[i].compute);
    GPUDestroyPipelineLayout(t.kinds[i].own);
    GPUDestroyShaderLayout(t.kinds[i].layout);
    GPUDestroyShaderLibrary(t.kinds[i].library);
  }
  GPUDestroyDevice(t.device);
  GPUDestroyInstance(instance);
  return ok ? 0 : 1;
}
