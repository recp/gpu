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

/* the descriptions of a kernel's matrices for the copy engine: they hold what
 * the kernel reads when it runs, or aren't there. over the fake driver */

#include "group_test.h"

#include <stddef.h>

enum {
  LHS_COUNT      = 8192u,
  RHS_COUNT      = 8192u,
  OUTPUT_COUNT   = 8192u,
  UNIFORM_SIZE   = 512u,
  UNIFORM_OFFSET = 256u,
  BOTH_MADE      = 3u
};

typedef enum Writer {
  WRITER_KERNEL     = 0,
  WRITER_PEER       = 1,
  WRITER_COLLECTIVE = 2
} Writer;

typedef struct Shape {
  uint32_t k;
  uint32_t m;
  uint32_t n;
  uint32_t aStride;
  uint32_t bStride;
  uint32_t cStride;
  uint32_t aOffset;
  uint32_t bOffset;
} Shape;

typedef struct TileTest {
  GroupTest     group;
  GPUBindGroup *bindings;
  GPUBuffer    *lhs;
  GPUBuffer    *rhs;
  GPUBuffer    *output;
  GPUBuffer    *uniform;
} TileTest;

/* what the launches that ran had */
static uint32_t gRuns;
static uint32_t gWrong;
static uint32_t gMade;
static bool     gHasMaps;

static const Shape kShape = {.k = 80u, .m = 48u, .n = 56u, .aStride = 80u, .bStride = 64u, .cStride = 56u};

static void
tileDescribe(FakeCall *call) {
  call->accessCount = 4u;
  call->accesses[0] = (FakeAccess){.address = *(const uint64_t *)call->params[0], .size = LHS_COUNT * 2u};
  call->accesses[1] = (FakeAccess){.address = *(const uint64_t *)call->params[1], .size = RHS_COUNT * 2u};
  call->accesses[2] = (FakeAccess){.address = *(const uint64_t *)call->params[2], .size = 64u, .write = true};
  call->accesses[3] = (FakeAccess){.address = *(const uint64_t *)call->params[3], .size = sizeof(Shape)};
}

static bool
mapMatches(const FakeTensorMap *map,
           uint64_t             address,
           uint32_t             first,
           uint32_t             columns,
           uint32_t             rows,
           uint32_t             stride) {
  return map->address == address + first * 2u && map->rowBytes == stride * 2u && map->columns == columns
         && map->rows == rows && map->bits == 16u && map->box[0] == 64u;
}

/* as the kernel would, it reads its numbers now */
static void
tileRun(FakeCall *call) {
  FakeTensorMap map;
  const uint8_t *maps;
  const Shape   *shape;

  gRuns++;
  gMade    = 0u;
  gHasMaps = call->paramCount == 5u;

  if (!gHasMaps)
    return;

  shape = *(const Shape *const *)call->params[3];
  maps  = call->params[4];
  gWrong += call->paramSizes[4] != 64u + 2u * 128u;
  memcpy(&gMade, maps, sizeof(gMade));

  if ((gMade & 1u) != 0u) {
    memcpy(&map, maps + 64u, sizeof(map));
    gWrong += !mapMatches(&map, *(const uint64_t *)call->params[0], shape->aOffset, shape->k, shape->m, shape->aStride);
  }

  if ((gMade & 2u) != 0u) {
    memcpy(&map, maps + 192u, sizeof(map));
    gWrong += !mapMatches(&map, *(const uint64_t *)call->params[1], shape->bOffset, shape->n, shape->k, shape->bStride);
  }
}

static bool
writeShape(TileTest *test, const Shape *shape) {
  return GPUQueueWriteBuffer(test->group.devices[0].queues[0], test->uniform, UNIFORM_OFFSET, shape, sizeof(*shape))
         == GPU_OK;
}

static bool
bindTile(TileTest *test, GPUBuffer *output, GPUBindGroup **outGroup) {
  GPUBindGroupCreateInfo info       = {0};
  GPUBindGroupEntry      entries[4] = {0};

  entries[0].bindingType   = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
  entries[0].buffer.buffer = test->lhs;
  entries[0].buffer.size   = LHS_COUNT * 2u;
  entries[1].binding       = 1u;
  entries[1].bindingType   = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
  entries[1].buffer.buffer = test->rhs;
  entries[1].buffer.size   = RHS_COUNT * 2u;
  entries[2].binding       = 2u;
  entries[2].bindingType   = GPU_BINDING_STORAGE_BUFFER;
  entries[2].buffer.buffer = output;
  entries[2].buffer.size   = UNIFORM_OFFSET;
  entries[3].binding       = 3u;
  entries[3].bindingType   = GPU_BINDING_UNIFORM_BUFFER;
  entries[3].buffer.buffer = test->uniform;
  entries[3].buffer.offset = UNIFORM_OFFSET;
  entries[3].buffer.size   = sizeof(Shape);
  info.chain.sType         = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  info.chain.structSize    = sizeof(info);
  info.layout              = test->group.devices[0].layout->bindGroupLayouts[0];
  info.pEntries            = entries;
  info.entryCount          = 4u;

  return GPUCreateBindGroup(test->group.devices[0].device, &info, outGroup) == GPU_OK;
}

static bool
openTile(TileTest *test, const FakeTopology *topology, const char *artifact) {
  memset(test, 0, sizeof(*test));
  CHECK(groupTestCreate(&test->group, topology, artifact, "tile"));
  CHECK(test->lhs = groupTestBuffer(&test->group, 0u, LHS_COUNT * 2u, GPU_BUFFER_USAGE_STORAGE));
  CHECK(test->rhs = groupTestBuffer(&test->group, 0u, RHS_COUNT * 2u, GPU_BUFFER_USAGE_STORAGE));
  CHECK(test->output = groupTestBuffer(&test->group, 0u, OUTPUT_COUNT * 4u, GPU_BUFFER_USAGE_STORAGE));
  CHECK(test->uniform = groupTestBuffer(&test->group,
                                        0u,
                                        UNIFORM_SIZE,
                                        GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_STORAGE));
  CHECK(bindTile(test, test->output, &test->bindings));

  return true;
}

static bool
closeTile(TileTest *test) {
  GPUDestroyBindGroup(test->bindings);
  GPUDestroyBuffer(test->lhs);
  GPUDestroyBuffer(test->rhs);
  GPUDestroyBuffer(test->output);
  GPUDestroyBuffer(test->uniform);

  return groupTestDestroy(&test->group);
}

/* copy: from the output into the uniform buffer, after the launch */
static bool
record(TileTest *test, GPUBindGroup *bindings, bool copy, GPUCommandBuffer **outCommand) {
  GPUBufferCopyRegion     region = {0};
  GroupDevice            *device;
  GPUComputePassEncoder  *pass;
  GPUTransferPassEncoder *transfer;

  device = &test->group.devices[0];
  CHECK(GPUAcquireCommandBuffer(device->queues[0], "tile", outCommand) == GPU_OK);
  CHECK(pass = GPUBeginComputePass(*outCommand, "tile"));
  GPUBindComputePipeline(pass, device->pipeline);
  GPUBindComputeGroup(pass, 0u, bindings, 0u, NULL);
  GPUDispatch(pass, 1u, 1u, 1u);
  GPUEndComputePass(pass);

  if (copy) {
    CHECK(transfer = GPUBeginTransferPass(*outCommand, "tile"));
    region.dstOffset = UNIFORM_OFFSET;
    region.sizeBytes = sizeof(Shape);
    GPUCopyBufferToBuffer(transfer, test->output, test->uniform, &region);
    GPUEndTransferPass(transfer);
  }

  return true;
}

static bool
submit(TileTest *test, GPUCommandBuffer *command) {
  GPUQueueSubmitInfo info = {0};

  info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  info.chain.structSize   = sizeof(info);
  info.ppCommandBuffers   = &command;
  info.commandBufferCount = 1u;

  return GPUQueueSubmit(test->group.devices[0].queues[0], &info) == GPU_OK;
}

/* one launch, and the maps it must have had */
static bool
launch(TileTest *test, GPUBindGroup *bindings, uint32_t made) {
  GPUCommandBuffer *command;
  uint32_t          runs;

  runs = gRuns;
  CHECK(record(test, bindings, false, &command));
  CHECK(submit(test, command));
  CHECK(groupTestWait(&test->group));
  CHECK(gRuns == runs + 1u);
  CHECK(gWrong == 0u);
  CHECK(gMade == made);

  return true;
}

/* rows that don't lie on 16 bytes, first elements that don't, and matrices of nothing */
static bool
checkPlaces(TileTest *test) {
  Shape    shape;
  uint32_t i;

  static const struct {
    size_t   member;
    uint32_t value;
    uint32_t made;
  } cases[] = {
    {offsetof(Shape, aStride), 88u, 3u}, {offsetof(Shape, aStride), 84u, 2u}, {offsetof(Shape, bStride), 60u, 1u},
    {offsetof(Shape, aOffset), 24u, 3u}, {offsetof(Shape, aOffset), 4u, 2u},  {offsetof(Shape, bOffset), 9u, 1u},
    {offsetof(Shape, m), 0u, 2u},        {offsetof(Shape, k), 0u, 0u},        {offsetof(Shape, n), 0u, 1u}
  };

  for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
    shape = kShape;
    memcpy((uint8_t *)&shape + cases[i].member, &cases[i].value, sizeof(cases[i].value));
    CHECK(writeShape(test, &shape));
    CHECK(launch(test, test->bindings, cases[i].made));
  }

  return true;
}

static bool
checkUniform(const char *artifact) {
  FakeTopology      topology;
  TileTest          test;
  Shape             shape;
  GPUCommandBuffer *commands[2];
  uint32_t          slow;

  fakeTopologySwitch(&topology, 1u, 0u);
  CHECK(openTile(&test, &topology, artifact));
  CHECK(writeShape(&test, &kShape));
  CHECK(launch(&test, test.bindings, BOTH_MADE));
  CHECK(gHasMaps);
  CHECK(checkPlaces(&test));

  /* the numbers are those of the submit, and making maps allocates nothing */
  shape         = kShape;
  shape.m       = 40u;
  shape.aStride = 96u;
  CHECK(record(&test, test.bindings, false, &commands[0]));
  CHECK(writeShape(&test, &shape));
  slow = fakeCudaSlowCalls();
  CHECK(submit(&test, commands[0]));
  CHECK(fakeCudaSlowCalls() == slow);
  CHECK(groupTestWait(&test.group));
  CHECK(gWrong == 0u && gMade == BOTH_MADE);

  /* a copy writes the numbers: recorded before a launch's submit, it can run before the launch too */
  CHECK(record(&test, test.bindings, false, &commands[0]));
  CHECK(record(&test, test.bindings, true, &commands[1]));
  CHECK(submit(&test, commands[1]));
  CHECK(submit(&test, commands[0]));
  CHECK(groupTestWait(&test.group));
  CHECK(gWrong == 0u && gMade == 0u);
  CHECK(writeShape(&test, &kShape));
  CHECK(launch(&test, test.bindings, 0u));

  return closeTile(&test);
}

/* what else writes the uniform data */
static bool
checkWriter(const char *artifact, Writer writer) {
  GPUCollectiveCreateInfoEXT info     = {0};
  GPUCollectiveRankEXT       ranks[2] = {0};
  FakeTopology               topology;
  TileTest                   test;
  GPUCollectiveEXT          *collective;
  GPUBindGroup              *bindings;
  GPUBuffer                 *buffers[3];

  fakeTopologySwitch(&topology, 2u, 1u);
  CHECK(openTile(&test, &topology, artifact));
  CHECK(writeShape(&test, &kShape));
  CHECK(launch(&test, test.bindings, BOTH_MADE));

  switch (writer) {
    case WRITER_KERNEL:
      CHECK(bindTile(&test, test.uniform, &bindings));
      CHECK(launch(&test, bindings, 0u));
      CHECK(launch(&test, test.bindings, 0u));
      GPUDestroyBindGroup(bindings);
      break;

    case WRITER_PEER:
      CHECK(GPUCreatePeerBufferEXT(test.group.group, test.uniform, 1u, &buffers[0]) == GPU_OK);
      CHECK(launch(&test, test.bindings, 0u));
      GPUDestroyBuffer(buffers[0]);
      break;

    case WRITER_COLLECTIVE:
      CHECK(buffers[0] = groupTestBuffer(&test.group, 0u, UNIFORM_SIZE, GPU_BUFFER_USAGE_STORAGE));
      CHECK(buffers[1] = groupTestBuffer(&test.group, 1u, UNIFORM_SIZE, GPU_BUFFER_USAGE_STORAGE));
      CHECK(buffers[2] = groupTestBuffer(&test.group, 1u, UNIFORM_SIZE, GPU_BUFFER_USAGE_STORAGE));
      ranks[0].queue        = test.group.devices[0].queues[0];
      ranks[0].src          = buffers[0];
      ranks[0].dst          = test.uniform;
      ranks[1].queue        = test.group.devices[1].queues[0];
      ranks[1].src          = buffers[1];
      ranks[1].dst          = buffers[2];
      info.chain.sType      = GPU_STRUCTURE_TYPE_COLLECTIVE_CREATE_INFO_EXT;
      info.chain.structSize = sizeof(info);
      info.pRanks           = ranks;
      info.elementCount     = UNIFORM_SIZE / sizeof(uint32_t);
      info.op               = GPU_COLLECTIVE_BROADCAST_EXT;
      info.dataType         = GPU_TENSOR_DATA_TYPE_U32_EXT;
      info.root             = 1u;
      CHECK(GPUCreateCollectiveEXT(test.group.group, &info, &collective) == GPU_OK);
      CHECK(launch(&test, test.bindings, 0u));
      GPUDestroyCollectiveEXT(collective);
      GPUDestroyBuffer(buffers[0]);
      GPUDestroyBuffer(buffers[1]);
      GPUDestroyBuffer(buffers[2]);
      break;
  }

  return closeTile(&test);
}

/* a device without the engine compiles kernels that don't ask for maps */
static bool
checkWithout(const char *artifact) {
  FakeTopology topology;
  TileTest     test;

  fakeTopologySwitch(&topology, 1u, 0u);
  topology.computeMajor = 8;
  topology.computeMinor = 0;
  CHECK(openTile(&test, &topology, artifact));
  CHECK(writeShape(&test, &kShape));
  CHECK(launch(&test, test.bindings, 0u));
  CHECK(!gHasMaps);

  return closeTile(&test);
}

int
main(int argc, char **argv) {
  static const FakeKernel kernel = {.name = "tile", .describe = tileDescribe, .run = tileRun};

  if (argc != 2) {
    fprintf(stderr, "usage: gpu-cuda-tensor-map-test artifact.us\n");
    return 1;
  }

  fakeCudaAddKernel(&kernel);

  if (!checkUniform(argv[1]) || !checkWriter(argv[1], WRITER_KERNEL) || !checkWriter(argv[1], WRITER_PEER)
      || !checkWriter(argv[1], WRITER_COLLECTIVE)) {
    return 1;
  }

  puts("tensor maps ok");

  if (!checkWithout(argv[1]))
    return 1;

  puts("no maps ok");

  return 0;
}
