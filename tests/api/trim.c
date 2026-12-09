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
 * GPUTrimDevice(GPU_TRIM_ALL) on any backend gives back the queues' staging
 * and idle command buffers' memory: what comes after makes them again. Round
 * after round a buffer and a texture are written through the queue, copied
 * and read back, trimmed while the copies run and once they're done; then a
 * thread trims over and over while the main thread writes and copies, every
 * byte checked after.
 */

#include "test.h"

#if defined(_WIN32) || defined(WIN32)
#  include <windows.h>
typedef HANDLE        TRThread;
typedef volatile LONG TRFlag;
#else
#  include <pthread.h>
typedef pthread_t TRThread;
typedef int       TRFlag;
#endif

enum {
  TR_BYTES  = 1024u * 1024u,     /* a write past a first staging's half */
  TR_ROUNDS = 6u,
  TR_SIZE   = 64u,               /* the texture: 64 x 64 RGBA8, 256-byte rows */
  TR_ROW    = TR_SIZE * 4u,
  TR_CHUNK  = 16u * 1024u,       /* the threaded part's writes */
  TR_CHUNKS = 16u,
  TR_WRITES = 192u
};

static TRFlag tr_trimming;

static bool
tr_get(TRFlag *flag) {
#if defined(_WIN32) || defined(WIN32)
  return InterlockedCompareExchange(flag, 0, 0) != 0;
#else
  return __atomic_load_n(flag, __ATOMIC_ACQUIRE) != 0;
#endif
}

static void
tr_set(TRFlag *flag, int value) {
#if defined(_WIN32) || defined(WIN32)
  InterlockedExchange(flag, value);
#else
  __atomic_store_n(flag, value, __ATOMIC_RELEASE);
#endif
}

static uint8_t
tr_byte(uint32_t round, uint32_t at) {
  return (uint8_t)(round * 37u + at * 13u + (at >> 9));
}

#if defined(_WIN32) || defined(WIN32)
static DWORD WINAPI
tr_trimMain(LPVOID user) {
#else
static void*
tr_trimMain(void *user) {
#endif
  GPUDevice *device = user;

  while (tr_get(&tr_trimming))
    GPUTrimDevice(device, GPU_TRIM_ALL);
#if defined(_WIN32) || defined(WIN32)
  return 0;
#else
  return NULL;
#endif
}

static bool
tr_start(TRThread *thread, GPUDevice *device) {
#if defined(_WIN32) || defined(WIN32)
  return (*thread = CreateThread(NULL, 0, tr_trimMain, device, 0, NULL)) != NULL;
#else
  return pthread_create(thread, NULL, tr_trimMain, device) == 0;
#endif
}

static void
tr_join(TRThread thread) {
#if defined(_WIN32) || defined(WIN32)
  WaitForSingleObject(thread, INFINITE);
  CloseHandle(thread);
#else
  pthread_join(thread, NULL);
#endif
}

/* src's bytes [offset, offset + size) copied to dst's, and the texture to `rows` where given; submitted with
 * `fence`, trimmed right after where `trimInFlight` */
static bool
tr_copy(GPUDevice *device, GPUQueue *queue, GPUBuffer *src, GPUBuffer *dst, uint64_t offset, uint64_t size,
        GPUTexture *texture, GPUBuffer *rows, GPUFence *fence, bool trimInFlight) {
  GPUBufferCopyRegion        copy        = {0};
  GPUBufferTextureCopyRegion textureCopy = {0};
  GPUQueueSubmitInfo         submit      = {0};
  GPUCommandBuffer          *command     = NULL;
  GPUTransferPassEncoder    *pass;

  if (GPUAcquireCommandBuffer(queue, "trim copy", &command) != GPU_OK || !command
      || !(pass = GPUBeginTransferPass(command, "trim copy")))
    return false;

  copy.srcOffset = copy.dstOffset = offset;
  copy.sizeBytes = size;
  GPUCopyBufferToBuffer(pass, src, dst, &copy);
  if (texture) {
    textureCopy.bytesPerRow        = TR_ROW;
    textureCopy.rowsPerImage       = TR_SIZE;
    textureCopy.texture.width      = TR_SIZE;
    textureCopy.texture.height     = TR_SIZE;
    textureCopy.texture.depth      = 1u;
    textureCopy.texture.layerCount = 1u;
    GPUCopyTextureToBuffer(pass, texture, rows, &textureCopy);
  }
  GPUEndTransferPass(pass);

  submit.ppCommandBuffers   = &command;
  submit.commandBufferCount = 1u;
  submit.fence              = fence;
  if (fence)
    GPUResetFence(fence);
  if (GPUQueueSubmit(queue, &submit) != GPU_OK)
    return false;
  if (trimInFlight)
    GPUTrimDevice(device, GPU_TRIM_ALL);
  return true;
}

int
main(void) {
  GPUBufferCreateInfo   bufferInfo  = {0};
  GPUTextureCreateInfo  textureInfo = {0};
  GPUTextureWriteRegion write       = {0};
  GPUInstance          *instance = NULL;
  GPUAdapter           *adapter  = NULL;
  GPUDevice            *device   = NULL;
  GPUQueue             *queue;
  GPUBuffer            *src = NULL, *dst = NULL, *rows = NULL;
  GPUTexture           *texture = NULL;
  GPUFence             *fence = NULL;
  TRThread              thread;
  static uint8_t        bytes[TR_BYTES], got[TR_BYTES];
  uint32_t              round, at, chunk, last[TR_CHUNKS];
  bool                  ok, started = false;

  if (GPUCreateInstance(NULL, &instance) != GPU_OK || gpu_test_request_adapter(instance, &adapter) != GPU_OK
      || !adapter) {
    GPUDestroyInstance(instance);
    puts("trim: no adapter");
    return 77;
  }

  if (gpu_test_create_device(adapter, NULL, &device) != GPU_OK || !device) {
    GPUDestroyInstance(instance);
    puts("trim: no device");
    return 77;
  }

  queue = GPUGetQueue(device, GPU_QUEUE_GRAPHICS, 0u);
  ok    = queue != NULL;

  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.usage            = GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
  bufferInfo.sizeBytes        = TR_BYTES;
  ok = ok && GPUCreateBuffer(device, &bufferInfo, &src) == GPU_OK
       && GPUCreateBuffer(device, &bufferInfo, &dst) == GPU_OK;
  bufferInfo.sizeBytes = (uint64_t)TR_ROW * TR_SIZE;
  ok = ok && GPUCreateBuffer(device, &bufferInfo, &rows) == GPU_OK;

  textureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize = sizeof(textureInfo);
  textureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format           = GPU_FORMAT_RGBA8_UNORM;
  textureInfo.width            = TR_SIZE;
  textureInfo.height           = TR_SIZE;
  textureInfo.depthOrLayers    = 1u;
  textureInfo.mipLevelCount    = 1u;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_COPY_SRC | GPU_TEXTURE_USAGE_COPY_DST | GPU_TEXTURE_USAGE_SAMPLED;
  ok = ok && GPUCreateTexture(device, &textureInfo, &texture) == GPU_OK
       && GPUCreateFence(device, NULL, &fence) == GPU_OK;

  if (!ok) {
    fprintf(stderr, "trim: setup failed\n");
    goto done;
  }

  write.width        = TR_SIZE;
  write.height       = TR_SIZE;
  write.depth        = 1u;
  write.layerCount   = 1u;
  write.bytesPerRow  = TR_ROW;
  write.rowsPerImage = TR_SIZE;

  /* rounds: trimmed in flight on odd ones, at rest after each */
  for (round = 0u; ok && round < TR_ROUNDS; round++) {
    for (at = 0u; at < TR_BYTES; at++)
      bytes[at] = tr_byte(round, at);

    ok = GPUQueueWriteBuffer(queue, src, 0u, bytes, TR_BYTES) == GPU_OK
         && GPUQueueWriteTexture(queue, texture, &write, bytes + 4096u, (uint64_t)TR_ROW * TR_SIZE) == GPU_OK
         && tr_copy(device, queue, src, dst, 0u, TR_BYTES, texture, rows, fence, (round & 1u) != 0u)
         && GPUWaitFence(fence, UINT64_MAX) == GPU_OK;
    GPUTrimDevice(device, GPU_TRIM_ALL);

    ok = ok && GPUQueueReadBuffer(queue, dst, 0u, got, TR_BYTES) == GPU_OK;
    if (ok && memcmp(got, bytes, TR_BYTES) != 0) {
      fprintf(stderr, "trim: round %u: buffer bytes differ\n", round);
      ok = false;
    }

    ok = ok && GPUQueueReadBuffer(queue, rows, 0u, got, (uint64_t)TR_ROW * TR_SIZE) == GPU_OK;
    if (ok && memcmp(got, bytes + 4096u, (size_t)TR_ROW * TR_SIZE) != 0) {
      fprintf(stderr, "trim: round %u: texture bytes differ\n", round);
      ok = false;
    }

    if (!ok)
      fprintf(stderr, "trim: round %u failed\n", round);
  }

  /* a thread trimming the whole time while this one writes and copies, nothing waited for till the end */
  tr_set(&tr_trimming, 1);
  started = ok && tr_start(&thread, device);
  ok = ok && started;
  memset(last, 0, sizeof(last));

  for (round = 0u; ok && round < TR_WRITES; round++) {
    chunk = round % TR_CHUNKS;
    for (at = 0u; at < TR_CHUNK; at++)
      bytes[chunk * TR_CHUNK + at] = tr_byte(round + 7u, at);
    last[chunk] = round + 7u;

    ok = GPUQueueWriteBuffer(queue, src, (uint64_t)chunk * TR_CHUNK, bytes + chunk * TR_CHUNK, TR_CHUNK) == GPU_OK
         && tr_copy(device, queue, src, dst, (uint64_t)chunk * TR_CHUNK, TR_CHUNK, NULL, NULL, NULL, false);
    if (!ok)
      fprintf(stderr, "trim: threaded write %u failed\n", round);
  }

  tr_set(&tr_trimming, 0);
  if (started)
    tr_join(thread);

  ok = ok && GPUQueueWaitIdle(queue) == GPU_OK
       && GPUQueueReadBuffer(queue, dst, 0u, got, (uint64_t)TR_CHUNK * TR_CHUNKS) == GPU_OK;

  for (chunk = 0u; ok && chunk < TR_CHUNKS; chunk++) {
    for (at = 0u; at < TR_CHUNK; at++) {
      if (got[chunk * TR_CHUNK + at] != tr_byte(last[chunk], at)) {
        fprintf(stderr, "trim: threaded chunk %u byte %u differs\n", chunk, at);
        ok = false;
        break;
      }
    }
  }

done:
  GPUDestroyFence(fence);
  GPUDestroyTexture(texture);
  GPUDestroyBuffer(rows);
  GPUDestroyBuffer(dst);
  GPUDestroyBuffer(src);
  GPUDestroyDevice(device);
  GPUDestroyInstance(instance);

  puts(ok ? "trim: ok" : "trim: FAILED");
  return ok ? 0 : 1;
}
