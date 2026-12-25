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

/* what is destroyed while the device works, over the fake driver: it goes once
 * the work that uses it is done, and nothing waits for the rest */

#include "group_test.h"

#include <pthread.h>
#include <time.h>

enum {
  SIDE          = 8u,
  OUTPUT_BYTES  = SIDE * SIDE * 16u,
  OBJECT_COUNT  = 3u, /* of a painting: a surface, and two textures of one view */
  THREAD_COUNT  = 4u,
  THREAD_ROUNDS = 32u,
  DEVICE_ROUNDS = 6u,
  PATIENCE_MS   = 5000u
};

/* all that a launch uses */
typedef struct Painting {
  GPUTexture     *textures[2]; /* written, read */
  GPUTextureView *views[2];
  GPUBuffer      *output;
  GPUBindGroup   *bindings;
} Painting;

typedef struct DestroyThread {
  GroupTest *group;
  pthread_t  thread;
  uint32_t   index;
  bool       ok;
} DestroyThread;

static const uint64_t kMiB = 1u << 20;

static uint32_t gOpen; /* the launches up to this turn may end */
static uint32_t gRuns;

static float
turnOf(const FakeCall *call) {
  uint32_t i;

  for (i = 0u; i < call->paramCount; i++) {
    if (call->paramSizes[i] == sizeof(float))
      return *(const float *)call->params[i];
  }

  return 0.0f;
}

static void
paintedDescribe(FakeCall *call) {
  FakeAccess access;
  uint64_t   value;
  uint32_t   i;

  call->accessCount = 0u;

  for (i = 0u; i < call->paramCount; i++) {
    if (call->paramSizes[i] != sizeof(value))
      continue;

    memcpy(&value, call->params[i], sizeof(value));
    access = fakeCudaObject(value, false);

    if (access.size == 0u)
      access = (FakeAccess){.address = value, .size = OUTPUT_BYTES, .write = true};

    call->accesses[call->accessCount++] = access;
  }
}

static void
paintedRun(FakeCall *call) {
  volatile uint8_t byte;
  uint32_t         i;

  /* all of it is still there */
  for (i = 0u; i < call->accessCount; i++) {
    byte = *(const uint8_t *)(uintptr_t)call->accesses[i].address;
  }

  (void)byte;
  __atomic_add_fetch(&gRuns, 1u, __ATOMIC_RELEASE);
}

static bool
paintedReady(FakeCall *call) {
  return (uint32_t)turnOf(call) <= __atomic_load_n(&gOpen, __ATOMIC_ACQUIRE);
}

static void
openTo(uint32_t turn) {
  __atomic_store_n(&gOpen, turn, __ATOMIC_RELEASE);
}

/* pool: small buffers share memory, and large ones' is kept for the next. threads: several may use a queue at a time */
static bool
openDestroy(GroupTest *test, const char *artifact, bool pool, bool streamFrees, bool threads) {
  FakeTopology topology;

  fakeTopologySwitch(&topology, 1u, 0u);
  topology.noStreamFrees = !streamFrees;
  CHECK((pool ? unsetenv("GPU_RESOURCE_POOL") : setenv("GPU_RESOURCE_POOL", "0", 1)) == 0);
  openTo(0u);

  return threads ? groupTestCreateWith(test, &topology, artifact, "painted", GPU_FEATURE_THREADED_UPLOADS)
                 : groupTestCreate(test, &topology, artifact, "painted");
}

static GPUResult
createTexture(GroupTest           *test,
              uint32_t             width,
              uint32_t             height,
              uint32_t             levels,
              GPUTextureUsageFlags usage,
              GPUTexture         **outTexture) {
  GPUTextureCreateInfo info = {0};

  info.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.dimension        = GPU_TEXTURE_DIMENSION_2D;
  info.format           = GPU_FORMAT_RGBA32_FLOAT;
  info.width            = width;
  info.height           = height;
  info.depthOrLayers    = 1u;
  info.mipLevelCount    = levels;
  info.sampleCount      = 1u;
  info.usage            = usage;
  *outTexture           = NULL;

  return GPUCreateTexture(test->devices[0].device, &info, outTexture);
}

static bool
createView(GPUTexture *texture, uint32_t levels, GPUTextureView **outView) {
  GPUTextureViewCreateInfo info = {0};

  info.chain.sType      = GPU_STRUCTURE_TYPE_TEXTURE_VIEW_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.viewType         = GPU_TEXTURE_VIEW_2D;
  info.format           = GPU_FORMAT_RGBA32_FLOAT;
  info.mipLevelCount    = levels;
  info.arrayLayerCount  = 1u;

  return GPUCreateTextureView(texture, &info, outView) == GPU_OK;
}

static bool
createPainting(GroupTest *test, uint32_t levels, Painting *painting) {
  GPUBindGroupCreateInfo info       = {0};
  GPUBindGroupEntry      entries[3] = {0};

  CHECK(createTexture(test, SIDE, SIDE, 1u, GPU_TEXTURE_USAGE_STORAGE, &painting->textures[0]) == GPU_OK);
  CHECK(createTexture(test, SIDE, SIDE, levels, GPU_TEXTURE_USAGE_SAMPLED, &painting->textures[1]) == GPU_OK);
  CHECK(createView(painting->textures[0], 1u, &painting->views[0]));
  CHECK(createView(painting->textures[1], levels, &painting->views[1]));
  CHECK(painting->output = groupTestBuffer(test, 0u, OUTPUT_BYTES, GPU_BUFFER_USAGE_STORAGE));

  entries[0].bindingType   = GPU_BINDING_STORAGE_TEXTURE;
  entries[0].textureView   = painting->views[0];
  entries[1].binding       = 1u;
  entries[1].bindingType   = GPU_BINDING_SAMPLED_TEXTURE;
  entries[1].textureView   = painting->views[1];
  entries[2].binding       = 2u;
  entries[2].bindingType   = GPU_BINDING_STORAGE_BUFFER;
  entries[2].buffer.buffer = painting->output;
  entries[2].buffer.size   = OUTPUT_BYTES;
  info.chain.sType         = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  info.chain.structSize    = sizeof(info);
  info.layout              = test->devices[0].layout->bindGroupLayouts[0];
  info.pEntries            = entries;
  info.entryCount          = 3u;

  return GPUCreateBindGroup(test->devices[0].device, &info, &painting->bindings) == GPU_OK;
}

static void
destroyPainting(Painting *painting) {
  GPUDestroyBindGroup(painting->bindings);
  GPUDestroyTextureView(painting->views[0]);
  GPUDestroyTextureView(painting->views[1]);
  GPUDestroyTexture(painting->textures[0]);
  GPUDestroyTexture(painting->textures[1]);
  GPUDestroyBuffer(painting->output);
}

/* a launch that ends only when its turn is open */
static bool
paint(GroupTest *test, uint32_t queue, const Painting *painting, float turn, GPUFence *fence) {
  GPUQueueSubmitInfo    info = {0};
  GPUComputePassEncoder *pass;
  GPUCommandBuffer      *command;

  CHECK(GPUAcquireCommandBuffer(test->devices[0].queues[queue], "paint", &command) == GPU_OK);
  CHECK(pass = GPUBeginComputePass(command, "paint"));
  GPUBindComputePipeline(pass, test->devices[0].pipeline);
  GPUBindComputeGroup(pass, 0u, painting->bindings, 0u, NULL);
  GPUSetComputePushConstants(pass, 0u, sizeof(turn), &turn);
  GPUDispatch(pass, 1u, 1u, 1u);
  GPUEndComputePass(pass);

  info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  info.chain.structSize   = sizeof(info);
  info.ppCommandBuffers   = &command;
  info.commandBufferCount = 1u;
  info.fence              = fence;

  return GPUQueueSubmit(test->devices[0].queues[queue], &info) == GPU_OK;
}

static bool
createFences(GroupTest *test, GPUFence *fences[2]) {
  GPUFenceCreateInfo info = {0};

  info.chain.sType      = GPU_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  info.chain.structSize = sizeof(info);

  return GPUCreateFence(test->devices[0].device, &info, &fences[0]) == GPU_OK
         && GPUCreateFence(test->devices[0].device, &info, &fences[1]) == GPU_OK;
}

static void
moment(void) {
  const struct timespec time = {.tv_nsec = 1000000};

  nanosleep(&time, NULL);
}

/* the objects of a view a launch has: until it is done, and no longer */
static bool
checkViews(const char *artifact) {
  GroupTest test;
  GPUFence *fences[2];
  Painting  first;
  Painting  second;
  uint32_t  runs;
  uint32_t  i;

  CHECK(openDestroy(&test, artifact, true, true, false));
  CHECK(createFences(&test, fences));
  runs = __atomic_load_n(&gRuns, __ATOMIC_ACQUIRE);

  for (i = 0u; i < 2u; i++) {
    /* a level's array, and a mipmapped one's */
    CHECK(createPainting(&test, 1u + i * 2u, &first));
    CHECK(createPainting(&test, 1u, &second));
    CHECK(paint(&test, 0u, &first, (float)(i * 2u + 1u), fences[0]));
    CHECK(fakeCudaObjects() == OBJECT_COUNT + 1u);
    destroyPainting(&first);
    CHECK(paint(&test, 0u, &second, (float)(i * 2u + 2u), fences[1]));
    CHECK(fakeCudaObjects() == 2u * OBJECT_COUNT);

    /* when the first launch's fence says it is done, with the second one still there */
    openTo(i * 2u + 1u);
    CHECK(GPUWaitFence(fences[0], UINT64_MAX) == GPU_OK);
    CHECK(!GPUIsFenceSignaled(fences[1]));
    CHECK(fakeCudaObjects() == OBJECT_COUNT);
    CHECK(__atomic_load_n(&gRuns, __ATOMIC_ACQUIRE) == runs + i * 2u + 1u);

    /* at once, with nothing left to use them */
    openTo(i * 2u + 2u);
    CHECK(GPUWaitFence(fences[1], UINT64_MAX) == GPU_OK);
    CHECK(GPUDeviceWaitIdle(test.devices[0].device) == GPU_OK);
    destroyPainting(&second);
    CHECK(fakeCudaObjects() == 0u);
    GPUResetFence(fences[0]);
    GPUResetFence(fences[1]);
  }

  /* a write that no submit follows doesn't keep them */
  CHECK(createPainting(&test, 1u, &first));
  fakeCudaHold(true);
  CHECK(GPUQueueWriteBuffer(test.devices[0].queues[0], first.output, 0u, &runs, sizeof(runs)) == GPU_OK);
  GPUDestroyBindGroup(first.bindings);
  GPUDestroyTextureView(first.views[0]);
  fakeCudaHold(false);

  for (i = 0u; i < PATIENCE_MS && fakeCudaObjects() > 0u; i++) {
    moment();
  }

  CHECK(fakeCudaObjects() == 0u);
  GPUDestroyTextureView(first.views[1]);
  GPUDestroyTexture(first.textures[0]);
  GPUDestroyTexture(first.textures[1]);
  GPUDestroyBuffer(first.output);
  GPUDestroyFence(fences[0]);
  GPUDestroyFence(fences[1]);

  return groupTestDestroy(&test);
}

/* memory of a buffer's own goes without a wait for the launches after its last one: their fences aren't late */
static bool
checkFrees(const char *artifact) {
  GroupTest test;
  GPUFence *fences[2];
  Painting  paintings[2];
  uint32_t  frees;
  uint32_t  live;
  uint32_t  queue;
  uint32_t  i;

  CHECK(openDestroy(&test, artifact, false, true, false));
  CHECK(createFences(&test, fences));
  CHECK(createPainting(&test, 1u, &paintings[1]));
  live = fakeCudaLive();

  for (i = 0u; i < 4u; i++) {
    /* the later launch on the same queue or on the other one */
    queue = i >> 1u;
    CHECK(createPainting(&test, 1u, &paintings[0]));
    CHECK(paint(&test, queue, &paintings[0], (float)(i * 2u + 1u), fences[0]));
    frees = fakeCudaFrees();
    destroyPainting(&paintings[0]);
    CHECK(paint(&test, queue ^ (i & 1u), &paintings[1], (float)(i * 2u + 2u), fences[1]));
    CHECK(fakeCudaFrees() == frees);
    openTo(i * 2u + 1u);

    if ((i & 1u) == 0u) {
      CHECK(GPUWaitFence(fences[0], UINT64_MAX) == GPU_OK);
      CHECK(!GPUIsFenceSignaled(fences[1]));
      CHECK(fakeCudaFrees() == frees);
    }

    openTo(i * 2u + 2u);
    CHECK(GPUDeviceWaitIdle(test.devices[0].device) == GPU_OK);
    fakeCudaRun();

    /* a stream was made for them, once */
    CHECK(fakeCudaLive() == live + OBJECT_COUNT - 1u + 1u);
    GPUResetFence(fences[0]);
    GPUResetFence(fences[1]);
  }

  /* with nothing to wait for, there and then */
  frees = fakeCudaFrees();
  live  = fakeCudaLive();
  GPUDestroyBuffer(groupTestBuffer(&test, 0u, OUTPUT_BYTES, GPU_BUFFER_USAGE_STORAGE));
  CHECK(fakeCudaFrees() == frees + 1u && fakeCudaLive() == live);
  destroyPainting(&paintings[1]);
  GPUDestroyFence(fences[0]);
  GPUDestroyFence(fences[1]);

  return groupTestDestroy(&test);
}

static bool
waitObjects(uint32_t count) {
  uint32_t i;

  for (i = 0u; i < PATIENCE_MS && fakeCudaObjects() > count; i++) {
    moment();
  }

  return fakeCudaObjects() == count;
}

/* the device's first two at once, from the threads of both queues: one stream is enough for them */
static bool
checkFirstFrees(const char *artifact) {
  GroupTest test;
  GPUFence *fences[2];
  Painting  paintings[4];
  uint32_t  frees;
  uint32_t  left;
  uint32_t  live;
  uint32_t  i;

  CHECK(openDestroy(&test, artifact, false, true, false));
  CHECK(createFences(&test, fences));
  live = fakeCudaLive();

  for (i = 0u; i < 4u; i++) {
    CHECK(createPainting(&test, 1u, &paintings[i]));
  }

  /* two of them, with the textures' objects, and the stream */
  left  = live + (fakeCudaLive() - live) / 2u + 2u * (OBJECT_COUNT - 1u) + 1u;
  frees = fakeCudaFrees();
  fakeCudaMeetStreams();

  /* what the first launch had goes when launch 2 is done, by the second queue's thread, and what launch 2 had
   * after launch 3, by the first queue's. launch 4 keeps the device working */
  CHECK(paint(&test, 0u, &paintings[0], 1.0f, fences[0]));
  destroyPainting(&paintings[0]);
  CHECK(paint(&test, 1u, &paintings[1], 2.0f, NULL));
  destroyPainting(&paintings[1]);
  CHECK(paint(&test, 0u, &paintings[2], 3.0f, NULL));
  CHECK(paint(&test, 1u, &paintings[3], 4.0f, NULL));
  openTo(1u);
  CHECK(GPUWaitFence(fences[0], UINT64_MAX) == GPU_OK);
  openTo(2u);
  CHECK(waitObjects(3u * OBJECT_COUNT));
  openTo(3u);
  CHECK(waitObjects(2u * OBJECT_COUNT));

  for (i = 0u; i < PATIENCE_MS && fakeCudaLive() > left; i++) {
    moment();
  }

  CHECK(fakeCudaLive() == left && fakeCudaFrees() == frees);
  openTo(4u);
  CHECK(GPUDeviceWaitIdle(test.devices[0].device) == GPU_OK);
  destroyPainting(&paintings[2]);
  destroyPainting(&paintings[3]);
  CHECK(fakeCudaLive() == live + 1u);
  GPUDestroyFence(fences[0]);
  GPUDestroyFence(fences[1]);

  return groupTestDestroy(&test);
}

/* a driver whose streams can't free, or don't this time: it takes a wait, and nothing stays */
static bool
checkPlainFrees(const char *artifact, bool streamFrees) {
  GroupTest test;
  Painting  paintings[2];
  uint32_t  frees;
  uint32_t  i;

  CHECK(openDestroy(&test, artifact, false, streamFrees, false));
  CHECK(createPainting(&test, 1u, &paintings[0]));
  CHECK(createPainting(&test, 1u, &paintings[1]));
  CHECK(paint(&test, 0u, &paintings[0], 1.0f, NULL));
  frees = fakeCudaFrees();

  if (streamFrees)
    fakeCudaFailFree();

  destroyPainting(&paintings[0]);
  CHECK(paint(&test, 0u, &paintings[1], 2.0f, NULL));
  CHECK(fakeCudaFrees() == frees);
  openTo(1u);

  for (i = 0u; i < PATIENCE_MS && fakeCudaFrees() == frees; i++) {
    moment();
  }

  CHECK(fakeCudaFrees() == frees + 1u);
  openTo(2u);
  CHECK(GPUDeviceWaitIdle(test.devices[0].device) == GPU_OK);
  destroyPainting(&paintings[1]);

  return groupTestDestroy(&test);
}

/* empty blocks go back, when asked for or when memory runs out, with a launch that doesn't end */
static bool
checkBlocks(const char *artifact) {
  GPUBufferCreateInfo info = {0};
  GroupTest           test;
  GPUTexture         *texture;
  GPUBuffer          *buffer;
  Painting            painting;
  uint32_t            frees;
  uint32_t            live;
  uint32_t            i;

  CHECK(openDestroy(&test, artifact, true, true, false));
  CHECK(createPainting(&test, 1u, &painting));
  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.usage            = GPU_BUFFER_USAGE_STORAGE;
  live                  = fakeCudaLive();
  fakeCudaLimitMemory(8u * kMiB);

  for (i = 0u; i < 3u; i++) {
    /* its block stays for the next like it */
    GPUDestroyBuffer(groupTestBuffer(&test, 0u, 5u * kMiB, GPU_BUFFER_USAGE_STORAGE));
    CHECK(fakeCudaLive() == live + 1u);
    CHECK(paint(&test, 0u, &painting, (float)(i + 1u), NULL));
    live   += i == 0u ? 3u : 0u; /* the two texture objects, and the stream that frees */
    frees   = fakeCudaFrees();
    texture = NULL;
    buffer  = NULL;

    switch (i) {
      case 0u:
        GPUTrimDevice(test.devices[0].device, GPU_TRIM_ALL);
        break;
      case 1u:
        info.sizeBytes = 7u * kMiB;
        CHECK(GPUCreateBuffer(test.devices[0].device, &info, &buffer) == GPU_OK);
        break;
      default:
        CHECK(createTexture(&test, 1024u, 448u, 1u, GPU_TEXTURE_USAGE_SAMPLED, &texture) == GPU_OK);

        /* what isn't there can't be had */
        info.sizeBytes = 2u * kMiB;
        CHECK(GPUCreateBuffer(test.devices[0].device, &info, &buffer) == GPU_ERROR_OUT_OF_MEMORY);
        break;
    }

    CHECK(fakeCudaFrees() == frees && fakeCudaErrors() == 0u);
    openTo(i + 1u);
    CHECK(GPUDeviceWaitIdle(test.devices[0].device) == GPU_OK);
    GPUDestroyBuffer(buffer);
    GPUDestroyTexture(texture);
    GPUTrimDevice(test.devices[0].device, GPU_TRIM_ALL);
    fakeCudaRun();
    CHECK(fakeCudaLive() == live);
  }

  fakeCudaLimitMemory(UINT64_MAX);
  destroyPainting(&painting);

  return groupTestDestroy(&test);
}

static void*
destroyLoop(void *context) {
  DestroyThread *thread;
  Painting       painting;
  uint32_t       i;

  thread     = context;
  thread->ok = true;

  for (i = 0u; i < THREAD_ROUNDS && thread->ok; i++) {
    if ((thread->ok = createPainting(thread->group, 1u, &painting)
                      && paint(thread->group, thread->index & 1u, &painting, 0.0f, NULL)))
      destroyPainting(&painting);
  }

  return NULL;
}

/* from several threads, with the device's first free among them */
static bool
checkThreads(const char *artifact) {
  DestroyThread threads[THREAD_COUNT];
  GroupTest     test;
  uint32_t      round;
  uint32_t      i;

  for (round = 0u; round < DEVICE_ROUNDS; round++) {
    CHECK(openDestroy(&test, artifact, false, true, true));

    for (i = 0u; i < THREAD_COUNT; i++) {
      threads[i].group = &test;
      threads[i].index = i;
      CHECK(pthread_create(&threads[i].thread, NULL, destroyLoop, &threads[i]) == 0);
    }

    for (i = 0u; i < THREAD_COUNT; i++) {
      CHECK(pthread_join(threads[i].thread, NULL) == 0);
      CHECK(threads[i].ok);
    }

    CHECK(GPUDeviceWaitIdle(test.devices[0].device) == GPU_OK);
    CHECK(fakeCudaObjects() == 0u);
    CHECK(groupTestDestroy(&test));
  }

  return true;
}

int
main(int argc, char **argv) {
  static const FakeKernel kernel = {
    .name     = "painted",
    .describe = paintedDescribe,
    .run      = paintedRun,
    .ready    = paintedReady
  };

  if (argc != 2) {
    fprintf(stderr, "usage: %s destroy.us\n", argv[0]);
    return EXIT_FAILURE;
  }

  fakeCudaAddKernel(&kernel);

  if (!checkViews(argv[1]))
    return EXIT_FAILURE;

  puts("views ok");

  if (!checkFrees(argv[1]) || !checkFirstFrees(argv[1]) || !checkPlainFrees(argv[1], false)
      || !checkPlainFrees(argv[1], true))
    return EXIT_FAILURE;

  puts("frees ok");

  if (!checkBlocks(argv[1]))
    return EXIT_FAILURE;

  puts("blocks ok");

  if (!checkThreads(argv[1]))
    return EXIT_FAILURE;

  puts("threads ok");

  return EXIT_SUCCESS;
}
