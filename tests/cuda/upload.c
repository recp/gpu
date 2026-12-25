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

/* what the host writes and uploads, over the fake driver: without a wait for
 * the queue, in its order, and with nothing freed or written over under a copy */

#include "group_test.h"
#include "reduce.h"

#include <pthread.h>
#include <stddef.h>
#include <time.h>

enum {
  VALUE_COUNT   = 1024u,
  LAUNCH_COUNT  = 6u,
  SLOT_BYTES    = 4u << 20, /* of the queue's pinned memory */
  SLOT_COUNT    = 4u,
  THREAD_COUNT  = 4u,
  THREAD_ROUNDS = 24u,
  PATIENCE_MS   = 5000u
};

typedef struct Scale {
  uint32_t offset;
  uint32_t count;
  float    factor;
} Scale;

/* one device, whose kernel copies values times a factor to an output */
typedef struct UploadTest {
  GroupTest     group;
  GPUDevice    *device;
  GPUQueue     *queues[2];
  GPUBuffer    *values;
  GPUBuffer    *outputs[LAUNCH_COUNT];
  GPUBindGroup *bindings[LAUNCH_COUNT];

  GPUCollectiveEXT *collective;
  GPUSemaphore     *timeline;
  uint64_t          signaled;
} UploadTest;

/* how a queue gets work */
typedef enum Way {
  WAY_SUBMIT,
  WAY_SUBMIT_EX,
  WAY_GROUP,
  WAY_COLLECTIVE,
  WAY_COUNT
} Way;

/* what is destroyed with a write not done */
typedef enum Thing {
  THING_TEXTURE,
  THING_POOLED,    /* a range of a block the device's buffers share */
  THING_HOST,      /* ... or of the host's */
  THING_HOST_READ, /* memory of its own */
  THING_COUNT
} Thing;

typedef struct UploadThread {
  UploadTest *test;
  GPUBuffer  *buffer;
  pthread_t   thread;
  uint32_t    index;
  bool        ok;
} UploadThread;

static bool     gClosed; /* launches don't end until it is false */
static uint32_t gRuns;

static void
pushedDescribe(FakeCall *call) {
  const Scale *push;
  uint64_t     size;

  push              = call->params[2];
  size              = (uint64_t)push->count * sizeof(float);
  call->nanoseconds = 1e6; /* long beside any write */
  call->accessCount = 2u;
  call->accesses[0] = (FakeAccess){.address = *(const uint64_t *)call->params[0], .size = size};
  call->accesses[1] = (FakeAccess){.address = *(const uint64_t *)call->params[1], .size = size, .write = true};
}

static void
pushedRun(FakeCall *call) {
  const Scale *push;
  const float *values;
  float       *output;
  uint32_t     i;

  push   = call->params[2];
  values = (const float *)(uintptr_t)call->accesses[0].address;
  output = (float *)(uintptr_t)call->accesses[1].address;

  for (i = 0u; i < push->count; i++) {
    output[i] = values[i] * push->factor;
  }

  __atomic_add_fetch(&gRuns, 1u, __ATOMIC_RELEASE);
}

static bool
pushedReady(FakeCall *call) {
  (void)call;

  return !__atomic_load_n(&gClosed, __ATOMIC_ACQUIRE);
}

static bool
openUpload(UploadTest *test, const char *artifact, bool uploads) {
  GPUBindGroupCreateInfo info       = {0};
  GPUBindGroupEntry      entries[2] = {0};
  FakeTopology           topology;
  uint32_t               i;

  memset(test, 0, sizeof(*test));
  fakeTopologySwitch(&topology, 1u, 0u);
  CHECK(uploads ? groupTestCreateWith(&test->group, &topology, artifact, "pushed", GPU_FEATURE_THREADED_UPLOADS)
                : groupTestCreate(&test->group, &topology, artifact, "pushed"));
  test->device    = test->group.devices[0].device;
  test->queues[0] = test->group.devices[0].queues[0];
  test->queues[1] = test->group.devices[0].queues[1];
  CHECK(test->values = groupTestBuffer(&test->group, 0u, VALUE_COUNT * sizeof(float), GPU_BUFFER_USAGE_STORAGE));

  entries[0].bindingType   = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
  entries[0].buffer.buffer = test->values;
  entries[0].buffer.size   = VALUE_COUNT * sizeof(float);
  entries[1].binding       = 1u;
  entries[1].bindingType   = GPU_BINDING_STORAGE_BUFFER;
  entries[1].buffer.size   = VALUE_COUNT * sizeof(float);
  info.chain.sType         = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  info.chain.structSize    = sizeof(info);
  info.layout              = test->group.devices[0].layout->bindGroupLayouts[0];
  info.pEntries            = entries;
  info.entryCount          = 2u;

  for (i = 0u; i < LAUNCH_COUNT; i++) {
    CHECK(test->outputs[i] = groupTestBuffer(&test->group,
                                             0u,
                                             VALUE_COUNT * sizeof(float),
                                             GPU_BUFFER_USAGE_STORAGE));
    entries[1].buffer.buffer = test->outputs[i];
    CHECK(GPUCreateBindGroup(test->device, &info, &test->bindings[i]) == GPU_OK);
  }

  fakeCudaClearOps();

  return true;
}

static bool
closeUpload(UploadTest *test) {
  uint32_t i;

  for (i = 0u; i < LAUNCH_COUNT; i++) {
    GPUDestroyBindGroup(test->bindings[i]);
    GPUDestroyBuffer(test->outputs[i]);
  }

  GPUDestroyBuffer(test->values);

  return groupTestDestroy(&test->group);
}

static bool
submit(GPUQueue *queue, GPUCommandBuffer *command) {
  GPUQueueSubmitInfo info = {0};

  info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  info.chain.structSize   = sizeof(info);
  info.ppCommandBuffers   = &command;
  info.commandBufferCount = 1u;

  return GPUQueueSubmit(queue, &info) == GPU_OK;
}

static bool
record(UploadTest *test, GPUQueue *queue, uint32_t output, float factor, GPUCommandBuffer **outCommand) {
  GPUCommandBuffer      *command;
  GPUComputePassEncoder *pass;
  Scale                   push;

  push.offset = 0u;
  push.count  = VALUE_COUNT;
  push.factor = factor;
  CHECK(GPUAcquireCommandBuffer(queue, "launch", &command) == GPU_OK);
  CHECK(pass = GPUBeginComputePass(command, "launch"));
  GPUBindComputePipeline(pass, test->group.devices[0].pipeline);
  GPUBindComputeGroup(pass, 0u, test->bindings[output], 0u, NULL);
  GPUSetComputePushConstants(pass, 0u, sizeof(push), &push);
  GPUDispatch(pass, VALUE_COUNT / 64u, 1u, 1u);
  GPUEndComputePass(pass);
  *outCommand = command;

  return true;
}

/* the values as they are then in the queue's order, times factor, to an output */
static bool
launch(UploadTest *test, uint32_t output, float factor) {
  GPUCommandBuffer *command;

  return record(test, test->queues[0], output, factor, &command) && submit(test->queues[0], command);
}

/* waits for a launch of the other queue: it has none of its own */
static bool
giveCollective(UploadTest *test) {
  GPUCollectiveCreateInfoEXT createInfo = {0};
  GPUCollectiveRankSubmitEXT rankInfo   = {0};
  GPUQueueSemaphoreSignal    signal     = {0};
  GPUQueueSemaphoreWait      wait       = {0};
  GPUQueueSubmitExInfo       info       = {0};
  GPUCollectiveRankEXT       rank       = {0};
  GPUCommandBuffer          *command;

  rank.queue                  = test->queues[0];
  rank.src                    = test->values;
  rank.dst                    = test->outputs[0];
  createInfo.chain.sType      = GPU_STRUCTURE_TYPE_COLLECTIVE_CREATE_INFO_EXT;
  createInfo.chain.structSize = sizeof(createInfo);
  createInfo.pRanks           = &rank;
  createInfo.elementCount     = VALUE_COUNT;
  createInfo.op               = GPU_COLLECTIVE_ALL_GATHER_EXT;
  createInfo.dataType         = GPU_TENSOR_DATA_TYPE_F32_EXT;

  if (!test->collective) {
    CHECK(GPUCreateCollectiveEXT(test->group.group, &createInfo, &test->collective) == GPU_OK);
  }

  signal.semaphore        = test->timeline;
  signal.value            = ++test->signaled;
  wait.semaphore          = test->timeline;
  wait.value              = test->signaled;
  wait.waitStages         = GPU_STAGE_COMPUTE;
  CHECK(record(test, test->queues[1], 1u, 1.0f, &command));
  info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
  info.chain.structSize   = sizeof(info);
  info.ppCommandBuffers   = &command;
  info.commandBufferCount = 1u;
  info.pSignals           = &signal;
  info.signalCount        = 1u;
  CHECK(GPUQueueSubmitEx(test->queues[1], &info) == GPU_OK);

  rankInfo.pWaits    = &wait;
  rankInfo.waitCount = 1u;

  return GPUSubmitCollectiveEXT(test->collective, &rankInfo) == GPU_OK;
}

/* a launch, or what waits for one, to the first queue in one of the ways it can get work */
static bool
give(UploadTest *test, Way way) {
  GPUDeviceGroupSubmitInfoEXT groupInfo = {0};
  GPUQueueSemaphoreSignal     signal    = {0};
  GPUQueueSubmitExInfo        info      = {0};
  GPUCommandBuffer           *command;

  if (way == WAY_SUBMIT)
    return launch(test, 0u, 1.0f);

  if (way == WAY_COLLECTIVE)
    return giveCollective(test);

  CHECK(record(test, test->queues[0], 0u, 1.0f, &command));
  info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
  info.chain.structSize   = sizeof(info);
  info.ppCommandBuffers   = &command;
  info.commandBufferCount = 1u;

  if (way == WAY_SUBMIT_EX) {
    /* without a semaphore it is a plain submit */
    signal.semaphore = test->timeline;
    signal.value     = ++test->signaled;
    info.pSignals    = &signal;
    info.signalCount = 1u;

    return GPUQueueSubmitEx(test->queues[0], &info) == GPU_OK;
  }

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO_EXT;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.ppQueues         = test->queues;
  groupInfo.pSubmits         = &info;
  groupInfo.queueCount       = 1u;

  return GPUSubmitDeviceGroupEXT(test->group.group, &groupInfo) == GPU_OK;
}

static void
fillValues(float *values, uint32_t turn) {
  uint32_t i;

  for (i = 0u; i < VALUE_COUNT; i++) {
    values[i] = (float)(turn * 5000u + i);
  }
}

static void
fillBytes(uint8_t *bytes, uint64_t size, uint32_t seed) {
  uint64_t i;

  for (i = 0u; i < size; i++) {
    bytes[i] = (uint8_t)(seed * 61u + i * 7u + (i >> 8u) + (i >> 20u) * 13u);
  }
}

static bool
readsAs(GPUQueue *queue, GPUBuffer *buffer, const void *expected, uint64_t size) {
  void *data;
  bool  same;

  CHECK(data = malloc(size));
  same = GPUQueueReadBuffer(queue, buffer, 0u, data, size) == GPU_OK && memcmp(data, expected, size) == 0;
  free(data);

  return same;
}

/* the first launch's end, in the host's time */
static double
firstEnd(void) {
  const FakeOp *ops;
  uint32_t      count;
  uint32_t      i;

  ops = fakeCudaOps(&count);

  for (i = 0u; i < count && ops[i].kind != FAKE_OP_KERNEL; i++) {}

  return i < count ? ops[i].end : 0.0;
}

/* launches with a write before each: every one of them has its own write's
 * values, and the host is done with it all before the first one is */
static bool
checkOrder(const char *artifact) {
  UploadTest test;
  float      values[VALUE_COUNT];
  float      expected[VALUE_COUNT];
  double     given;
  uint32_t   slow;
  uint32_t   i;
  uint32_t   j;

  CHECK(openUpload(&test, artifact, false));

  /* the first write makes its memory */
  fillValues(values, 9u);
  CHECK(GPUQueueWriteBuffer(test.queues[0], test.values, 0u, values, sizeof(values)) == GPU_OK);
  CHECK(groupTestWait(&test.group));
  fakeCudaClearOps();
  slow = fakeCudaSlowCalls();
  fakeCudaHold(true);

  for (i = 0u; i < LAUNCH_COUNT; i++) {
    fillValues(values, i);

    /* in two parts, the second over some of the first */
    CHECK(GPUQueueWriteBuffer(test.queues[0], test.values, 0u, values, 3000u) == GPU_OK);
    CHECK(GPUQueueWriteBuffer(test.queues[0], test.values, 2000u, (uint8_t *)values + 2000u, sizeof(values) - 2000u)
          == GPU_OK);

    /* the data is the host's again */
    memset(values, 0xff, sizeof(values));
    CHECK(launch(&test, i, (float)(i + 1u)));
  }

  given = fakeCudaHostTime();
  CHECK(fakeCudaStreamWaits() == 0u);
  CHECK(fakeCudaSlowCalls() == slow);
  fakeCudaHold(false);
  CHECK(groupTestWait(&test.group));
  CHECK(firstEnd() > 0.0 && given < firstEnd());

  for (i = 0u; i < LAUNCH_COUNT; i++) {
    fillValues(values, i);

    for (j = 0u; j < VALUE_COUNT; j++) {
      expected[j] = values[j] * (float)(i + 1u);
    }

    CHECK(readsAs(test.queues[0], test.outputs[i], expected, sizeof(expected)));
  }

  return closeUpload(&test);
}

/* the host can be all of the pinned memory ahead, again and again */
static bool
checkAhead(const char *artifact, Way way) {
  UploadTest test;
  GPUBuffer *buffer;
  uint8_t   *data;
  uint32_t   round;
  uint32_t   runs;
  uint32_t   i;

  CHECK(openUpload(&test, artifact, false));
  CHECK(buffer = groupTestBuffer(&test.group,
                                 0u,
                                 (uint64_t)SLOT_COUNT * SLOT_BYTES,
                                 GPU_BUFFER_USAGE_STORAGE));
  CHECK(data = malloc((size_t)SLOT_COUNT * SLOT_BYTES));
  CHECK(GPUCreateGroupSemaphoreEXT(test.group.group, NULL, &test.timeline) == GPU_OK);

  for (round = 0u; round < 3u; round++) {
    fillBytes(data, (uint64_t)SLOT_COUNT * SLOT_BYTES, round);
    fakeCudaClearOps();
    runs = __atomic_load_n(&gRuns, __ATOMIC_ACQUIRE);
    __atomic_store_n(&gClosed, true, __ATOMIC_RELEASE);
    CHECK(give(&test, way));

    /* with one slot fewer in use, or one that waits for that work too, the last write doesn't return */
    for (i = 0u; i < SLOT_COUNT; i++) {
      CHECK(GPUQueueWriteBuffer(test.queues[0],
                                buffer,
                                (uint64_t)i * SLOT_BYTES,
                                data + (size_t)i * SLOT_BYTES,
                                SLOT_BYTES) == GPU_OK);
    }

    CHECK(fakeCudaStreamWaits() == 0u);
    CHECK(__atomic_load_n(&gRuns, __ATOMIC_ACQUIRE) == runs);
    __atomic_store_n(&gClosed, false, __ATOMIC_RELEASE);

    /* the queue gets nothing after the writes until the next round's work */
    CHECK(GPUDeviceWaitIdle(test.device) == GPU_OK);
    CHECK(__atomic_load_n(&gRuns, __ATOMIC_ACQUIRE) == runs + 1u);
    CHECK(readsAs(test.queues[0], buffer, data, (uint64_t)SLOT_COUNT * SLOT_BYTES));
  }

  GPUDestroyCollectiveEXT(test.collective);
  GPUDestroySemaphore(test.timeline);

  free(data);
  GPUDestroyBuffer(buffer);

  return closeUpload(&test);
}

/* writes of all sizes, together many times what the queue's pinned memory
 * holds: slots are used again, and only when their copies are done */
static bool
checkSlots(const char *artifact, uint32_t slots) {
  static const uint64_t sizes[] = {
    1u, 63u, 64u, 65u, SLOT_BYTES - 1u, SLOT_BYTES, 3u, SLOT_BYTES + 1u, 300000u, 2u * SLOT_BYTES, 1000000u, 700001u
  };
  const uint32_t sizeCount = sizeof(sizes) / sizeof(sizes[0]);
  UploadTest     test;
  GPUBuffer     *buffer;
  uint8_t       *data;
  uint8_t       *expected;
  uint64_t       size;
  uint64_t       offset;
  uint32_t       live;
  uint32_t       i;

  size = 9u * (uint64_t)SLOT_BYTES + 12345u;
  CHECK(openUpload(&test, artifact, false));
  CHECK(buffer = groupTestBuffer(&test.group, 0u, size, GPU_BUFFER_USAGE_STORAGE));
  CHECK((data = malloc(size)) && (expected = malloc(size)));
  live = fakeCudaLive();
  fakeCudaLimitPinned(slots);

  /* more than all of the ring at once */
  fillBytes(expected, size, 1u);
  memcpy(data, expected, size);
  CHECK(GPUQueueWriteBuffer(test.queues[0], buffer, 0u, data, size) == GPU_OK);
  memset(data, 0, size);
  CHECK(fakeCudaStreamWaits() == 0u);
  CHECK(readsAs(test.queues[0], buffer, expected, size));
  offset = 0u;
  fakeCudaClearOps();

  for (i = 0u; i < 5u * sizeCount; i++) {
    fillBytes(data, sizes[i % sizeCount], i + 2u);
    offset = (offset + 1234567u) % (size - sizes[i % sizeCount]);
    memcpy(expected + offset, data, sizes[i % sizeCount]);
    CHECK(GPUQueueWriteBuffer(test.queues[0], buffer, offset, data, sizes[i % sizeCount]) == GPU_OK);
  }

  CHECK(fakeCudaStreamWaits() == 0u);
  CHECK(readsAs(test.queues[0], buffer, expected, size));

  /* an event and the memory of each slot, and no more of them than there may be */
  CHECK(fakeCudaLive() == live + 2u * (slots < SLOT_COUNT ? slots : SLOT_COUNT));
  fakeCudaLimitPinned(UINT32_MAX);
  free(expected);
  free(data);
  GPUDestroyBuffer(buffer);

  return closeUpload(&test);
}

/* without any pinned memory a write waits, as it has to, and is right */
static bool
checkNoPinned(const char *artifact) {
  const GPUTextureWriteRegion region = {
    .width       = 16u,
    .height      = 16u,
    .depth       = 1u,
    .layerCount  = 1u,
    .bytesPerRow = 64u
  };

  GPUTextureCreateInfo        textureInfo = {0};
  GPUUploaderCreateInfo       info        = {0};
  GPUBufferCreateInfo         bufferInfo  = {0};
  UploadTest                  test;
  GPUUploader                *uploader;
  GPUTexture                 *texture;
  GPUBuffer                  *buffer;
  const uint8_t              *texels;
  uint8_t                     data[1024];
  float                       values[VALUE_COUNT];
  uint64_t                    size;

  CHECK(openUpload(&test, artifact, true));
  fakeCudaLimitPinned(0u);
  fillValues(values, 3u);
  CHECK(launch(&test, 0u, 1.0f));
  CHECK(GPUQueueWriteBuffer(test.queues[0], test.values, 0u, values, sizeof(values)) == GPU_OK);
  CHECK(fakeCudaStreamWaits() == 1u);
  CHECK(launch(&test, 1u, 1.0f));
  CHECK(readsAs(test.queues[0], test.outputs[1], values, sizeof(values)));

  textureInfo.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  textureInfo.chain.structSize = sizeof(textureInfo);
  textureInfo.dimension        = GPU_TEXTURE_DIMENSION_2D;
  textureInfo.format           = GPU_FORMAT_RGBA8_UNORM;
  textureInfo.width            = 16u;
  textureInfo.height           = 16u;
  textureInfo.depthOrLayers    = 1u;
  textureInfo.mipLevelCount    = 1u;
  textureInfo.sampleCount      = 1u;
  textureInfo.usage            = GPU_TEXTURE_USAGE_COPY_DST;
  CHECK(GPUCreateTexture(test.device, &textureInfo, &texture) == GPU_OK);
  fillBytes(data, sizeof(data), 1u);
  CHECK(GPUQueueWriteTexture(test.queues[0], texture, &region, data, sizeof(data)) == GPU_OK);
  texels = fakeCudaArrayData(0u, &size);
  CHECK(size == sizeof(data) && memcmp(texels, data, size) == 0);
  GPUDestroyTexture(texture);

  /* the buffer is there, but the host can't write to it, and an uploader has to */
  bufferInfo.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.chain.structSize = sizeof(bufferInfo);
  bufferInfo.sizeBytes        = 4096u;
  bufferInfo.usage            = GPU_BUFFER_USAGE_COPY_SRC;
  CHECK(GPUCreateBuffer(test.device, &bufferInfo, &buffer) == GPU_OK);
  CHECK(!GPUGetBufferHostAddress(buffer));
  GPUDestroyBuffer(buffer);
  info.chain.sType      = GPU_STRUCTURE_TYPE_UPLOADER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  CHECK(GPUCreateUploader(test.queues[0], &info, &uploader) == GPU_ERROR_UNSUPPORTED);
  fakeCudaLimitPinned(UINT32_MAX);

  return closeUpload(&test);
}

static GPUTexture*
createTexture(UploadTest         *test,
              GPUTextureDimension dimension,
              uint32_t            width,
              uint32_t            height,
              uint32_t            depthOrLayers,
              uint32_t            levels) {
  GPUTextureCreateInfo info = {0};
  GPUTexture          *texture;

  info.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.dimension        = dimension;
  info.format           = GPU_FORMAT_RGBA8_UNORM;
  info.width            = width;
  info.height           = height;
  info.depthOrLayers    = depthOrLayers;
  info.mipLevelCount    = levels;
  info.sampleCount      = 1u;
  info.usage            = GPU_TEXTURE_USAGE_COPY_DST;
  texture               = NULL;

  return GPUCreateTexture(test->device, &info, &texture) == GPU_OK ? texture : NULL;
}

/* writes the region, by the queue or an uploader, and checks all of its level:
 * the region's texels are the data's, and the others what they were */
static bool
writeRegion(UploadTest                  *test,
            GPUUploader                 *uploader,
            GPUTexture                  *texture,
            const GPUTextureWriteRegion *region,
            uint32_t                     width,
            uint32_t                     height,
            uint32_t                     seed) {
  const uint8_t *texels;
  uint8_t       *data;
  uint8_t       *expected;
  uint64_t       size;
  uint64_t       levelSize;
  uint32_t       rows;
  uint32_t       images;
  uint32_t       first;
  uint32_t       image;
  uint32_t       row;

  rows   = region->rowsPerImage ? region->rowsPerImage : region->height;
  images = region->depth * region->layerCount;
  first  = region->z + region->baseArrayLayer;
  size   = (uint64_t)region->bytesPerRow * rows * images;
  texels = fakeCudaArrayData(region->mipLevel, &levelSize);
  CHECK((data = malloc(size)) && (expected = malloc(levelSize)));
  CHECK((uint64_t)width * 4u * height * (first + images) <= levelSize);
  fillBytes(data, size, seed);
  memcpy(expected, texels, levelSize);

  for (image = 0u; image < images; image++) {
    for (row = 0u; row < region->height; row++) {
      memcpy(expected + (((uint64_t)first + image) * height + region->y + row) * width * 4u + region->x * 4u,
             data + ((uint64_t)image * rows + row) * region->bytesPerRow,
             region->width * 4u);
    }
  }

  if (uploader) {
    /* what comes first in the slot goes elsewhere */
    CHECK(GPUUploadBuffer(uploader, test->values, 0u, data, 100u) == GPU_OK);
    CHECK(GPUUploadTexture(uploader, texture, region, data, size) == GPU_OK);
    memset(data, 0, size);
    CHECK(GPUFlushUploads(uploader, NULL) == GPU_OK);
  } else {
    CHECK(GPUQueueWriteTexture(test->queues[0], texture, region, data, size) == GPU_OK);
    memset(data, 0, size);
  }

  CHECK(fakeCudaStreamWaits() == 0u);
  CHECK(GPUQueueWaitIdle(test->queues[0]) == GPU_OK);
  CHECK(memcmp(texels, expected, levelSize) == 0);
  free(expected);
  free(data);

  return true;
}

/* parts of levels, layers and depths, with room between rows and images, and
 * images that fill a slot many times, or of which many fit in one */
static bool
checkTextures(const char *artifact) {
  GPUTextureWriteRegion region = {0};
  GPUUploaderCreateInfo info   = {0};
  UploadTest            test;
  GPUUploader          *uploaders[2];
  GPUTexture           *texture;
  uint8_t               texels[4096];
  double                given;
  uint32_t              i;

  CHECK(openUpload(&test, artifact, true));
  info.chain.sType      = GPU_STRUCTURE_TYPE_UPLOADER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  uploaders[0]          = NULL;
  CHECK(GPUCreateUploader(test.queues[0], &info, &uploaders[1]) == GPU_OK);

  for (i = 0u; i < 2u; i++) {
    CHECK(texture = createTexture(&test, GPU_TEXTURE_DIMENSION_2D, 100u, 60u, 5u, 3u));
    region.width          = 31u;
    region.height         = 17u;
    region.depth          = 1u;
    region.mipLevel       = 1u;
    region.baseArrayLayer = 1u;
    region.layerCount     = 3u;
    region.bytesPerRow    = 160u;
    region.rowsPerImage   = 20u;
    region.x              = 7u;
    region.y              = 5u;
    CHECK(writeRegion(&test, uploaders[i], texture, &region, 50u, 30u, 1u));
    region.rowsPerImage = 0u;
    region.bytesPerRow  = 124u;
    region.x            = 0u;
    CHECK(writeRegion(&test, uploaders[i], texture, &region, 50u, 30u, 2u));
    region.rowsPerImage = 20u;
    CHECK(writeRegion(&test, uploaders[i], texture, &region, 50u, 30u, 3u));
    GPUDestroyTexture(texture);

    memset(&region, 0, sizeof(region));
    CHECK(texture = createTexture(&test, GPU_TEXTURE_DIMENSION_3D, 40u, 24u, 12u, 1u));
    region.width       = 40u;
    region.height      = 20u;
    region.depth       = 7u;
    region.layerCount  = 1u;
    region.bytesPerRow = 160u;
    region.y           = 3u;
    region.z           = 4u;
    CHECK(writeRegion(&test, uploaders[i], texture, &region, 40u, 24u, 3u));
    GPUDestroyTexture(texture);
    memset(&region, 0, sizeof(region));
  }

  /* 1 MiB each, ten of them, and one of 9 MiB with rows that don't divide a slot */
  CHECK(texture = createTexture(&test, GPU_TEXTURE_DIMENSION_2D, 512u, 512u, 10u, 1u));
  region.width       = 512u;
  region.height      = 512u;
  region.depth       = 1u;
  region.layerCount  = 10u;
  region.bytesPerRow = 512u * 4u;
  CHECK(writeRegion(&test, NULL, texture, &region, 512u, 512u, 4u));
  GPUDestroyTexture(texture);
  CHECK(texture = createTexture(&test, GPU_TEXTURE_DIMENSION_2D, 1536u, 1536u, 2u, 1u));
  region.width        = 1500u;
  region.height       = 1530u;
  region.layerCount   = 2u;
  region.bytesPerRow  = 1536u * 4u;
  region.rowsPerImage = 1536u;
  region.x            = 30u;
  region.y            = 6u;
  CHECK(writeRegion(&test, NULL, texture, &region, 1536u, 1536u, 5u));
  GPUDestroyTexture(texture);
  GPUDestroyUploader(uploaders[1]);

  /* behind a launch, without a wait for it */
  CHECK(texture = createTexture(&test, GPU_TEXTURE_DIMENSION_2D, 32u, 32u, 1u, 1u));
  memset(&region, 0, sizeof(region));
  region.width       = 32u;
  region.height      = 32u;
  region.depth       = 1u;
  region.layerCount  = 1u;
  region.bytesPerRow = 128u;
  fakeCudaClearOps();
  fakeCudaHold(true);
  CHECK(launch(&test, 0u, 1.0f));
  fillBytes(texels, sizeof(texels), 6u);
  CHECK(GPUQueueWriteTexture(test.queues[0], texture, &region, texels, sizeof(texels)) == GPU_OK);
  given = fakeCudaHostTime();
  CHECK(fakeCudaStreamWaits() == 0u);

  /* the copy is still to come */
  GPUDestroyTexture(texture);
  fakeCudaHold(false);
  CHECK(groupTestWait(&test.group));
  CHECK(given < firstEnd());

  return closeUpload(&test);
}

/* a buffer destroyed right after its write: its memory is nobody else's before
 * the write is done, whichever queue the next owner's write goes to */
static bool
checkDestroyed(const char *artifact) {
  UploadTest test;
  GPUBuffer *buffers[2];
  uint8_t    data[4096];
  uint8_t    expected[4096];
  uint64_t   size;
  uint32_t   i;

  CHECK(openUpload(&test, artifact, false));

  for (i = 0u; i < 8u; i++) {
    /* one of a shared block, one with memory of its own */
    size = (i & 1u) == 0u ? sizeof(data) : 40u * (uint64_t)SLOT_BYTES;
    CHECK(buffers[0] = groupTestBuffer(&test.group, 0u, size, GPU_BUFFER_USAGE_STORAGE));

    /* its free can wait for the device, which can't while all of it is held */
    fakeCudaHold((i & 1u) == 0u);

    /* the write alone, or behind something that was submitted */
    if (i < 4u)
      CHECK(launch(&test, 0u, 1.0f));

    fillBytes(data, sizeof(data), i);
    CHECK(GPUQueueWriteBuffer(test.queues[0], buffers[0], 0u, data, sizeof(data)) == GPU_OK);
    GPUDestroyBuffer(buffers[0]);
    CHECK(buffers[1] = groupTestBuffer(&test.group, 0u, size, GPU_BUFFER_USAGE_STORAGE));
    fillBytes(expected, sizeof(expected), i + 100u);
    CHECK(GPUQueueWriteBuffer(test.queues[1], buffers[1], 0u, expected, sizeof(expected)) == GPU_OK);
    fakeCudaHold(false);
    CHECK(groupTestWait(&test.group));
    CHECK(readsAs(test.queues[1], buffers[1], expected, sizeof(expected)));
    GPUDestroyBuffer(buffers[1]);
  }

  /* nothing is submitted after this one */
  CHECK(GPUQueueWriteBuffer(test.queues[1], test.values, 0u, data, sizeof(data)) == GPU_OK);

  return closeUpload(&test);
}

static bool
createThing(UploadTest *test, Thing thing, GPUTexture **outTexture, GPUBuffer **outBuffer) {
  GPUBufferCreateInfo info = {0};

  *outTexture           = NULL;
  *outBuffer            = NULL;
  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.sizeBytes        = 4096u;

  switch (thing) {
    case THING_TEXTURE:
      return (*outTexture = createTexture(test, GPU_TEXTURE_DIMENSION_2D, 32u, 32u, 1u, 1u)) != NULL;
    case THING_HOST:
      info.usage = GPU_BUFFER_USAGE_COPY_SRC;
      break;
    case THING_HOST_READ:
      info.usage = GPU_BUFFER_USAGE_HOST_READ | GPU_BUFFER_USAGE_COPY_DST;
      break;
    default:
      info.usage = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST;
      break;
  }

  return GPUCreateBuffer(test->device, &info, outBuffer) == GPU_OK;
}

/* a write to the thing, or one beside it where the host writes the thing itself */
static bool
writeThing(UploadTest *test, GPUTexture *texture, GPUBuffer *buffer, const uint8_t *data) {
  GPUTextureWriteRegion region = {0};

  if (texture) {
    region.width       = 32u;
    region.height      = 32u;
    region.depth       = 1u;
    region.layerCount  = 1u;
    region.bytesPerRow = 128u;

    return GPUQueueWriteTexture(test->queues[0], texture, &region, data, 4096u) == GPU_OK;
  }

  return GPUQueueWriteBuffer(test->queues[0],
                             (buffer->usage & GPU_BUFFER_USAGE_COPY_DST) != 0u ? buffer : test->values,
                             0u,
                             data,
                             4096u) == GPU_OK;
}

/* memory goes back when the writes are done, with no submit after them, and
 * what they went through when it is asked for */
static bool
checkReturned(const char *artifact) {
  const struct timespec moment = {.tv_nsec = 1000000};
  UploadTest            test;
  GPUTexture           *texture;
  GPUBuffer            *buffer;
  uint8_t               data[4096];
  uint32_t              thing;
  uint32_t              live;
  uint32_t              used;
  uint32_t              i;

  CHECK(openUpload(&test, artifact, false));
  fillBytes(data, sizeof(data), 1u);
  CHECK(GPUDeviceWaitIdle(test.device) == GPU_OK);
  GPUTrimDevice(test.device, GPU_TRIM_ALL);
  live = fakeCudaLive();

  for (thing = 0u; thing < THING_COUNT; thing++) {
    CHECK(createThing(&test, (Thing)thing, &texture, &buffer));
    fakeCudaHold(true);
    CHECK(writeThing(&test, texture, buffer, data));
    used = fakeCudaLive();

    /* nothing yet: it is all in use */
    GPUTrimDevice(test.device, GPU_TRIM_ALL);
    CHECK(fakeCudaLive() == used && used > live);
    GPUDestroyTexture(texture);
    GPUDestroyBuffer(buffer);
    GPUTrimDevice(test.device, GPU_TRIM_ALL);
    CHECK(fakeCudaLive() == used);
    fakeCudaHold(false);

    for (i = 0u; i < PATIENCE_MS && fakeCudaLive() != live; i++) {
      nanosleep(&moment, NULL);
      GPUTrimDevice(test.device, GPU_TRIM_ALL);
    }

    CHECK(fakeCudaLive() == live);

    /* after a wait it goes at once */
    CHECK(createThing(&test, (Thing)thing, &texture, &buffer));
    CHECK(writeThing(&test, texture, buffer, data));
    CHECK(GPUDeviceWaitIdle(test.device) == GPU_OK);
    used = fakeCudaLive();
    GPUTrimDevice(test.device, GPU_TRIM_DEFAULT);
    CHECK(fakeCudaLive() == used);
    fakeCudaHold(true);
    GPUDestroyTexture(texture);
    GPUDestroyBuffer(buffer);
    GPUTrimDevice(test.device, GPU_TRIM_ALL);
    CHECK(fakeCudaLive() == live);
    fakeCudaHold(false);
  }

  return closeUpload(&test);
}

/* memory the host writes to and the device copies from */
static bool
checkHostSource(const char *artifact) {
  GPUBufferCreateInfo     info   = {0};
  GPUBufferCopyRegion     region = {0};
  UploadTest              test;
  GPUTransferPassEncoder *pass;
  GPUCommandBuffer       *command;
  GPUBuffer              *source;
  float                   values[VALUE_COUNT];
  float                  *host;
  uint32_t                i;

  CHECK(openUpload(&test, artifact, false));
  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.usage            = GPU_BUFFER_USAGE_COPY_SRC;
  region.sizeBytes      = sizeof(values);

  for (i = 0u; i < 4u; i++) {
    /* one of a shared block, one with memory of its own */
    info.sizeBytes = (i & 1u) == 0u ? sizeof(values) : 40u * (uint64_t)SLOT_BYTES;
    CHECK(GPUCreateBuffer(test.device, &info, &source) == GPU_OK);
    CHECK(host = GPUGetBufferHostAddress(source));
    fillValues(values, i);
    memcpy(host, values, sizeof(values));
    fakeCudaHold(true);
    CHECK(launch(&test, 0u, 1.0f));
    CHECK(GPUAcquireCommandBuffer(test.queues[0], "copy", &command) == GPU_OK);
    CHECK(pass = GPUBeginTransferPass(command, "copy"));
    GPUCopyBufferToBuffer(pass, source, test.values, &region);
    GPUEndTransferPass(pass);
    CHECK(submit(test.queues[0], command));

    /* the copy is still to come, and the next source isn't where it reads */
    GPUDestroyBuffer(source);
    CHECK(GPUCreateBuffer(test.device, &info, &source) == GPU_OK);
    CHECK(host = GPUGetBufferHostAddress(source));
    memset(host, 0xff, sizeof(values));
    fakeCudaHold(false);
    CHECK(readsAs(test.queues[0], test.values, values, sizeof(values)));
    GPUDestroyBuffer(source);
  }

  /* what a kernel can use stays the device's */
  CHECK(!GPUGetBufferHostAddress(test.values));

  return closeUpload(&test);
}

static bool
createUploader(UploadTest *test, uint64_t slotSize, uint32_t slots, bool defer, GPUUploader **outUploader) {
  GPUUploaderCreateInfo info    = {0};
  GPUUploaderOptions    options = {0};

  options.chain.sType      = GPU_STRUCTURE_TYPE_UPLOADER_OPTIONS;
  options.chain.structSize = sizeof(options);
  options.deferWhenBusy    = defer;
  info.chain.sType         = GPU_STRUCTURE_TYPE_UPLOADER_CREATE_INFO;
  info.chain.structSize    = sizeof(info);
  info.chain.pNext         = &options;
  info.stagingSizeBytes    = slotSize;
  info.stagingBufferCount  = slots;

  return GPUCreateUploader(test->queues[0], &info, outUploader) == GPU_OK;
}

/* uploads and launches in turns, all given before the first of them has ended */
static bool
checkUploader(const char *artifact) {
  UploadTest   test;
  GPUUploader *uploader;
  GPUFence    *fence;
  float        values[VALUE_COUNT];
  double       given;
  uint32_t     i;

  CHECK(openUpload(&test, artifact, false));
  CHECK(!createUploader(&test, 0u, 0u, false, &uploader)); /* it has to be asked for */
  CHECK(closeUpload(&test));

  CHECK(openUpload(&test, artifact, true));
  CHECK(createUploader(&test, 2u * sizeof(values), LAUNCH_COUNT, false, &uploader));
  fakeCudaClearOps();
  fakeCudaHold(true);

  for (i = 0u; i < LAUNCH_COUNT; i++) {
    fillValues(values, i);
    CHECK(GPUUploadBuffer(uploader, test.values, 0u, values, 2048u) == GPU_OK);
    CHECK(GPUUploadBuffer(uploader, test.values, 2048u, (uint8_t *)values + 2048u, sizeof(values) - 2048u) == GPU_OK);
    memset(values, 0xff, sizeof(values));
    CHECK(GPUFlushUploads(uploader, i + 1u == LAUNCH_COUNT ? &fence : NULL) == GPU_OK);
    CHECK(launch(&test, i, 1.0f));
  }

  given = fakeCudaHostTime();
  CHECK(fakeCudaStreamWaits() == 0u);
  CHECK(!GPUIsFenceSignaled(fence));
  fakeCudaHold(false);
  CHECK(GPUWaitFence(fence, UINT64_MAX) == GPU_OK);
  GPUDestroyFence(fence);
  CHECK(groupTestWait(&test.group));
  CHECK(firstEnd() > 0.0 && given < firstEnd());

  for (i = 0u; i < LAUNCH_COUNT; i++) {
    fillValues(values, i);
    CHECK(readsAs(test.queues[0], test.outputs[i], values, sizeof(values)));
  }

  GPUDestroyUploader(uploader);

  return closeUpload(&test);
}

static void
countReady(void *user) {
  __atomic_add_fetch((uint32_t *)user, 1u, __ATOMIC_RELEASE);
}

/* an uploader that is told not to wait says so when its slots are in use, and
 * tells when one isn't anymore */
static bool
checkBusy(const char *artifact) {
  const struct timespec moment = {.tv_nsec = 1000000};
  UploadTest            test;
  GPUUploader          *uploader;
  GPUUploaderReady     *ready;
  float                 values[VALUE_COUNT];
  uint32_t              count;
  uint32_t              i;

  CHECK(openUpload(&test, artifact, true));
  CHECK(createUploader(&test, sizeof(values), 2u, true, &uploader));
  count = 0u;
  fakeCudaHold(true);
  CHECK(launch(&test, 0u, 1.0f));

  for (i = 0u; i < 2u; i++) {
    fillValues(values, i);
    CHECK(GPUUploadBuffer(uploader, test.values, 0u, values, sizeof(values)) == GPU_OK);
    CHECK(GPUFlushUploads(uploader, NULL) == GPU_OK);
  }

  fillValues(values, 2u);
  CHECK(GPUUploadBuffer(uploader, test.values, 0u, values, sizeof(values)) == GPU_ERROR_TIMEOUT);
  CHECK(GPUUploaderNotifyReady(uploader, countReady, &count, &ready) == GPU_OK);
  CHECK(__atomic_load_n(&count, __ATOMIC_ACQUIRE) == 0u);
  fakeCudaHold(false);

  for (i = 0u; i < PATIENCE_MS && __atomic_load_n(&count, __ATOMIC_ACQUIRE) == 0u; i++) {
    nanosleep(&moment, NULL);
  }

  CHECK(__atomic_load_n(&count, __ATOMIC_ACQUIRE) == 1u);
  GPUDestroyUploaderReady(ready);
  CHECK(GPUUploadBuffer(uploader, test.values, 0u, values, sizeof(values)) == GPU_OK);
  CHECK(GPUFlushUploads(uploader, NULL) == GPU_OK);
  CHECK(readsAs(test.queues[0], test.values, values, sizeof(values)));
  GPUDestroyUploader(uploader);

  return closeUpload(&test);
}

static bool
uploadRounds(UploadThread *thread) {
  uint8_t     *data;
  GPUUploader *uploader;
  uint32_t     size;
  uint32_t     round;
  bool         ok;

  size = 3u * 16384u;
  CHECK(createUploader(thread->test, 2u * 16384u, 2u, false, &uploader));
  CHECK(data = malloc(size));
  ok = true;

  /* more than a slot in a round: the ring is flushed on the way, too */
  for (round = 0u; ok && round < THREAD_ROUNDS; round++) {
    fillBytes(data, size, thread->index * THREAD_ROUNDS + round);
    ok = GPUUploadBuffer(uploader, thread->buffer, 0u, data, 16384u) == GPU_OK
         && GPUUploadBuffer(uploader, thread->buffer, 16384u, data + 16384u, 32768u) == GPU_OK
         && GPUQueueWriteBuffer(thread->test->queues[0], thread->buffer, size, data, size) == GPU_OK
         && GPUFlushUploads(uploader, NULL) == GPU_OK;
  }

  free(data);
  GPUDestroyUploader(uploader);

  return ok;
}

static void*
uploadThread(void *argument) {
  UploadThread *thread;

  thread     = argument;
  thread->ok = uploadRounds(thread);

  return NULL;
}

/* threads with an uploader each on one queue, beside writes and launches on it */
static bool
checkThreads(const char *artifact) {
  UploadTest   test;
  UploadThread threads[THREAD_COUNT] = {{0}};
  uint8_t     *expected;
  float        values[VALUE_COUNT];
  uint32_t     size;
  uint32_t     i;

  size = 3u * 16384u;
  CHECK(openUpload(&test, artifact, true));
  CHECK(expected = malloc(2u * size));

  for (i = 0u; i < THREAD_COUNT; i++) {
    threads[i].test  = &test;
    threads[i].index = i;
    CHECK(threads[i].buffer = groupTestBuffer(&test.group, 0u, 2u * size, GPU_BUFFER_USAGE_STORAGE));
    CHECK(pthread_create(&threads[i].thread, NULL, uploadThread, &threads[i]) == 0);
  }

  for (i = 0u; i < THREAD_ROUNDS; i++) {
    fillValues(values, i);
    CHECK(GPUQueueWriteBuffer(test.queues[0], test.values, 0u, values, sizeof(values)) == GPU_OK);
    CHECK(launch(&test, i % LAUNCH_COUNT, 1.0f));
  }

  for (i = 0u; i < THREAD_COUNT; i++) {
    CHECK(pthread_join(threads[i].thread, NULL) == 0 && threads[i].ok);
  }

  CHECK(fakeCudaStreamWaits() == 0u);

  for (i = 0u; i < THREAD_COUNT; i++) {
    fillBytes(expected, size, i * THREAD_ROUNDS + THREAD_ROUNDS - 1u);
    memcpy(expected + size, expected, size);
    CHECK(readsAs(test.queues[0], threads[i].buffer, expected, 2u * size));
    GPUDestroyBuffer(threads[i].buffer);
  }

  for (i = THREAD_ROUNDS - LAUNCH_COUNT; i < THREAD_ROUNDS; i++) {
    fillValues(values, i);
    CHECK(readsAs(test.queues[0], test.outputs[i % LAUNCH_COUNT], values, sizeof(values)));
  }

  free(expected);

  return closeUpload(&test);
}

int
main(int argc, char **argv) {
  static const FakeKernel kernel = {
    .name     = "pushed",
    .describe = pushedDescribe,
    .run      = pushedRun,
    .ready    = pushedReady
  };
  uint32_t                way;
  uint32_t                i;

  if (argc != 2) {
    fprintf(stderr, "usage: %s launch.us\n", argv[0]);
    return EXIT_FAILURE;
  }

  fakeCudaAddKernel(&kernel);

  for (i = 0u; i < sizeof(reduceKernels) / sizeof(reduceKernels[0]); i++) {
    fakeCudaAddKernel(&reduceKernels[i]);
  }

  if (!checkOrder(argv[1]))
    return EXIT_FAILURE;

  puts("writes between launches ok");

  for (way = 0u; way < WAY_COUNT; way++) {
    if (!checkAhead(argv[1], (Way)way))
      return EXIT_FAILURE;
  }

  if (!checkSlots(argv[1], UINT32_MAX) || !checkSlots(argv[1], 1u) || !checkSlots(argv[1], 2u))
    return EXIT_FAILURE;

  puts("slots used again ok");

  if (!checkNoPinned(argv[1]))
    return EXIT_FAILURE;

  puts("no pinned memory ok");

  if (!checkTextures(argv[1]))
    return EXIT_FAILURE;

  puts("textures ok");

  if (!checkDestroyed(argv[1]) || !checkReturned(argv[1]) || !checkHostSource(argv[1]))
    return EXIT_FAILURE;

  puts("destroyed under a copy ok");

  if (!checkUploader(argv[1]) || !checkBusy(argv[1]))
    return EXIT_FAILURE;

  puts("uploader ok");

  if (!checkThreads(argv[1]))
    return EXIT_FAILURE;

  puts("threads ok");

  return EXIT_SUCCESS;
}
