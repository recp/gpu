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
 * the kernel reads when it runs, or aren't there. and the kernel's second
 * version for clusters, whose tiles differ: the grid picks one of the two. over
 * the fake driver */

#include "group_test.h"

#include <stddef.h>

enum {
  LHS_COUNT      = 8192u,
  RHS_COUNT      = 8192u,
  OUTPUT_COUNT   = 8192u,
  UNIFORM_SIZE   = 512u,
  UNIFORM_OFFSET = 256u,
  BATCH_OFFSET   = 512u, /* of the left matrices in their buffer */
  BOTH_MADE      = 3u,
  ATTENTION_MAPS = 3u, /* queries, keys and values */
  FETCHED_KEYS   = 128u,
  GRIDS          = 16u,
  KERNEL_OBJECTS = 2u /* the module and its table */
};

typedef enum Writer {
  WRITER_KERNEL     = 0,
  WRITER_PEER       = 1,
  WRITER_COLLECTIVE = 2
} Writer;

typedef enum Kind {
  KIND_ALONE  = 0,
  KIND_PACKED = 1, /* elements of 4 bits, with a scale for each 16 */
  KIND_BATCH  = 2  /* one of many, which is the kernel's to say */
} Kind;

typedef struct Shape {
  uint32_t k;
  uint32_t m;
  uint32_t n;
  uint32_t aStride;
  uint32_t bStride;
  uint32_t cStride;
  uint32_t aOffset;
  uint32_t bOffset;
  uint32_t extra; /* the scales' stride, how far apart the right ones of a batch are, in fours, or the first value */
} Shape;

/* how far apart the matrices of a batch are, pushed */
typedef struct Apart {
  uint32_t c;
  uint32_t b;
} Apart;

/* a number of the shape, and the maps a launch has with it */
typedef struct Place {
  size_t   member;
  uint32_t value;
  uint32_t made;
} Place;

/* a device, what GPU_CUDA_CLUSTER says, and the clusters its grids run in then */
typedef struct ClusterCase {
  const char *setting;
  uint32_t    cluster;
  uint32_t    maxCluster;
  int         computeMajor;
} ClusterCase;

/* objects of the driver */
typedef struct Objects {
  uint32_t made;
  uint32_t kept;
} Objects;

typedef struct TileTest {
  GroupTest     group;
  GPUBindGroup *bindings;
  GPUBuffer    *lhs;
  GPUBuffer    *rhs;
  GPUBuffer    *output;
  GPUBuffer    *uniform;
  Apart         apart;
} TileTest;

/* what the launches that ran had */
static uint32_t gRuns;
static uint32_t gWrong;
static uint32_t gMade;
static uint32_t gCluster;    /* the device's, 0: none */
static uint32_t gClustered;  /* launches in one */
static uint32_t gThreads;    /* a group's, where the device picks them */
static uint32_t gRows = 64u; /* a tile's */
static uint32_t gStride;     /* the pipeline's own constant, 0: it has none */
static bool     gHasMaps;
static Kind     gKind;

static const Shape kShape = {
  .k       = 80u,
  .m       = 48u,
  .n       = 56u,
  .aStride = 80u,
  .bStride = 64u,
  .cStride = 56u,
  .extra   = 2048u
};

/* an odd depth: the last byte of a row has one element */
static const Shape kPacked = {
  .k       = 81u,
  .m       = 48u,
  .n       = 56u,
  .aStride = 96u,
  .bStride = 128u,
  .cStride = 56u,
  .extra   = 8u
};

/* five on the left. on the right a row has one of each */
static const Shape kBatch = {
  .k       = 24u,
  .m       = 48u,
  .n       = 56u,
  .aStride = 32u,
  .bStride = 256u,
  .cStride = 56u,
  .extra   = 16u
};

static uint32_t
lhsOffset(void) {
  return gKind == KIND_BATCH ? BATCH_OFFSET : 0u;
}

static void
tileDescribe(FakeCall *call) {
  call->accessCount = 4u;
  call->accesses[0] = (FakeAccess){.address = *(const uint64_t *)call->params[0], .size = LHS_COUNT * 2u - lhsOffset()};
  call->accesses[1] = (FakeAccess){.address = *(const uint64_t *)call->params[1], .size = RHS_COUNT * 2u};
  call->accesses[2] = (FakeAccess){.address = *(const uint64_t *)call->params[2], .size = 64u, .write = true};
  call->accesses[3] = (FakeAccess){.address = *(const uint64_t *)call->params[3], .size = sizeof(Shape)};
}

/* a square has no second matrix */
static void
squareDescribe(FakeCall *call) {
  call->accessCount = 3u;
  call->accesses[0] = (FakeAccess){.address = *(const uint64_t *)call->params[0], .size = LHS_COUNT * 2u};
  call->accesses[1] = (FakeAccess){.address = *(const uint64_t *)call->params[1], .size = 64u, .write = true};
  call->accesses[2] = (FakeAccess){.address = *(const uint64_t *)call->params[2], .size = sizeof(Shape)};
}

/* the grid alone decides between the two kernels. returns the groups that share a side */
static uint32_t
noteLaunch(const FakeCall *call) {
  uint32_t cluster;

  cluster = gCluster > 0u && call->grid[0] % gCluster == 0u ? gCluster : 0u;
  gRuns++;
  gWrong     += call->cluster[0] != cluster;
  gClustered += call->cluster[0] > 0u;
  gMade       = 0u;

  return cluster > 0u ? cluster : 1u;
}

/* fetched: the rows of a tile that a group fetches at once.
 * apart: of a batch, whose matrices all lie in the elements there are, and one more wouldn't */
static bool
mapMatches(const FakeTensorMap *map,
           uint32_t             fetched,
           uint64_t             address,
           uint32_t             elements,
           uint32_t             first,
           uint32_t             columns,
           uint32_t             rows,
           uint32_t             stride,
           uint64_t             apart) {
  uint64_t end;

  if (gKind == KIND_BATCH) {
    end = first + map->layers * apart + (uint64_t)(rows - 1u) * stride + columns;

    if (map->layers == 0u || map->layerBytes != apart * 2u || end <= elements || end - apart > elements)
      return false;
  } else if (map->layers != 0u) {
    return false;
  }

  /* two in a byte */
  if (gKind == KIND_PACKED)
    return map->address == address + first / 2u && map->rowBytes == stride / 2u && map->columns == (columns + 1u) / 2u
           && map->rows == rows && map->bits == 8u && map->box[0] == 128u && map->box[1] == fetched;

  return map->address == address + first * 2u && map->rowBytes == stride * 2u && map->columns == columns
         && map->rows == rows && map->bits == 16u && map->box[0] == 64u && map->box[1] == fetched;
}

/* as the kernel would, it reads its numbers now */
static void
tileRun(FakeCall *call) {
  FakeTensorMap map;
  const uint8_t *maps;
  const Shape   *shape;
  uint32_t       extra;
  uint32_t       sharing;
  uint32_t       last;

  sharing  = noteLaunch(call);
  last     = gKind == KIND_PACKED ? 6u : gKind == KIND_BATCH ? 5u : 4u;
  gHasMaps = call->paramCount == last + 1u;

  if (!gHasMaps)
    return;

  shape = *(const Shape *const *)call->params[3];
  extra = gKind == KIND_BATCH ? ((const Apart *)call->params[4])->b : shape->extra;
  maps  = call->params[last];
  gWrong += call->paramSizes[last] != 64u + 2u * 128u;
  memcpy(&gMade, maps, sizeof(gMade));
  gWrong += gCluster > 0u && gMade != BOTH_MADE;

  if ((gMade & 1u) != 0u) {
    memcpy(&map, maps + 64u, sizeof(map));
    gWrong += !mapMatches(&map,
                          (gKind == KIND_PACKED ? 128u : gRows) / sharing,
                          *(const uint64_t *)call->params[0],
                          LHS_COUNT - lhsOffset() / 2u,
                          shape->aOffset,
                          shape->k,
                          shape->m,
                          shape->aStride,
                          (uint64_t)shape->m * shape->aStride);
  }

  if ((gMade & 2u) != 0u) {
    memcpy(&map, maps + 192u, sizeof(map));
    gWrong += !mapMatches(&map,
                          gKind == KIND_PACKED ? 128u : 64u,
                          *(const uint64_t *)call->params[1],
                          RHS_COUNT,
                          shape->bOffset,
                          gKind == KIND_PACKED ? shape->k : shape->n,
                          gKind == KIND_PACKED ? shape->n : shape->k,
                          shape->bStride,
                          (uint64_t)extra * 4u);
  }
}

/* the plain kernel fetches both sides by one map, a cluster's needs two */
static void
squareRun(FakeCall *call) {
  FakeTensorMap map;
  const uint8_t *maps;
  const Shape   *shape;
  uint32_t       sharing;
  uint32_t       count;
  uint32_t       i;

  sharing = noteLaunch(call);
  count   = sharing > 1u ? 2u : 1u;
  shape   = *(const Shape *const *)call->params[2];
  maps    = call->params[3];

  if (call->paramCount != 4u || call->paramSizes[3] != 64u + count * 128u) {
    gWrong++;
    return;
  }

  memcpy(&gMade, maps, sizeof(gMade));
  gWrong += gMade != (1u << count) - 1u;

  for (i = 0u; i < count; i++) {
    memcpy(&map, maps + 64u + i * 128u, sizeof(map));
    gWrong += !mapMatches(&map,
                          i == 0u ? 64u / sharing : 64u,
                          *(const uint64_t *)call->params[0],
                          LHS_COUNT,
                          shape->aOffset,
                          shape->k,
                          shape->k,
                          shape->aStride,
                          0u);
  }
}

/* a cluster shares the keys and the values, and each of its groups has queries of its own */
static void
attendRun(FakeCall *call) {
  FakeTensorMap map;
  const uint8_t *maps;
  const Shape   *shape;
  uint32_t       sharing;
  uint32_t       found[ATTENTION_MAPS] = {0};
  uint32_t       i;

  sharing  = noteLaunch(call);
  gHasMaps = call->paramCount == 5u;

  if (!gHasMaps)
    return;

  shape   = *(const Shape *const *)call->params[3];
  maps    = call->params[4];
  gWrong += call->paramSizes[4] != 64u + ATTENTION_MAPS * 128u;
  memcpy(&gMade, maps, sizeof(gMade));
  gWrong += gMade != (1u << ATTENTION_MAPS) - 1u;

  for (i = 0u; i < ATTENTION_MAPS; i++) {
    memcpy(&map, maps + 64u + i * 128u, sizeof(map));
    found[0] += mapMatches(&map,
                           64u,
                           *(const uint64_t *)call->params[0],
                           LHS_COUNT,
                           shape->aOffset,
                           64u,
                           shape->m,
                           shape->aStride,
                           0u);
    found[1] += mapMatches(&map,
                           FETCHED_KEYS / sharing,
                           *(const uint64_t *)call->params[1],
                           RHS_COUNT,
                           shape->bOffset,
                           64u,
                           shape->k,
                           shape->bStride,
                           0u);
    found[2] += mapMatches(&map,
                           FETCHED_KEYS / sharing,
                           *(const uint64_t *)call->params[1],
                           RHS_COUNT,
                           shape->extra,
                           64u,
                           shape->k,
                           shape->bStride,
                           0u);
  }

  gWrong += found[0] != 1u || found[1] != 1u || found[2] != 1u;
}

static bool
writeShape(TileTest *test, const Shape *shape) {
  test->apart.c = shape->m * shape->cStride;
  test->apart.b = shape->extra;

  return GPUQueueWriteBuffer(test->group.devices[0].queues[0], test->uniform, UNIFORM_OFFSET, shape, sizeof(*shape))
         == GPU_OK;
}

static bool
bindTile(TileTest *test, GPUBuffer *output, GPUBindGroup **outGroup) {
  GPUBindGroupCreateInfo info       = {0};
  GPUBindGroupEntry      entries[6] = {0};

  entries[0].bindingType   = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
  entries[0].buffer.buffer = test->lhs;
  entries[0].buffer.offset = lhsOffset();
  entries[0].buffer.size   = LHS_COUNT * 2u - lhsOffset();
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
  entries[4]               = entries[0];
  entries[4].binding       = 4u;
  entries[5]               = entries[0];
  entries[5].binding       = 5u;
  info.chain.sType         = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  info.chain.structSize    = sizeof(info);
  info.layout              = test->group.devices[0].layout->bindGroupLayouts[0];
  info.pEntries            = entries;
  info.entryCount          = gKind == KIND_PACKED ? 6u : 4u;

  return GPUCreateBindGroup(test->group.devices[0].device, &info, outGroup) == GPU_OK;
}

static bool
openKernel(TileTest *test, const FakeTopology *topology, const char *artifact, const char *entry) {
  memset(test, 0, sizeof(*test));
  CHECK(groupTestCreate(&test->group, topology, artifact, entry));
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
openTile(TileTest *test, const FakeTopology *topology, const char *artifact) {
  return openKernel(test, topology, artifact, "tile");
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

/* a launch of each grid from 1 to grids. copy: from the output into the uniform buffer, after them */
static bool
record(TileTest *test, GPUBindGroup *bindings, uint32_t grids, bool copy, GPUCommandBuffer **outCommand) {
  GPUBufferCopyRegion     region = {0};
  GroupDevice            *device;
  GPUComputePassEncoder  *pass;
  GPUTransferPassEncoder *transfer;
  uint32_t                i;

  device = &test->group.devices[0];
  CHECK(GPUAcquireCommandBuffer(device->queues[0], "tile", outCommand) == GPU_OK);
  CHECK(pass = GPUBeginComputePass(*outCommand, "tile"));
  GPUBindComputePipeline(pass, device->pipeline);
  GPUBindComputeGroup(pass, 0u, bindings, 0u, NULL);

  if (gKind == KIND_BATCH)
    GPUSetComputePushConstants(pass, 0u, sizeof(test->apart), &test->apart);

  for (i = 1u; i <= grids; i++) {
    GPUDispatch(pass, i, 1u, 1u);
  }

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

/* the same work beside other queues': its launches are given one by one */
static bool
submitGroup(TileTest *test, GPUCommandBuffer *command) {
  GPUDeviceGroupSubmitInfoEXT info = {0};
  GPUQueueSubmitExInfo        part = {0};

  part.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
  part.chain.structSize   = sizeof(part);
  part.ppCommandBuffers   = &command;
  part.commandBufferCount = 1u;
  info.chain.sType        = GPU_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO_EXT;
  info.chain.structSize   = sizeof(info);
  info.ppQueues           = test->group.devices[0].queues;
  info.pSubmits           = &part;
  info.queueCount         = 1u;

  return GPUSubmitDeviceGroupEXT(test->group.group, &info) == GPU_OK;
}

/* one launch, and the maps it must have had */
static bool
launch(TileTest *test, GPUBindGroup *bindings, uint32_t made) {
  GPUCommandBuffer *command;
  uint32_t          runs;

  runs = gRuns;
  CHECK(record(test, bindings, 1u, false, &command));
  CHECK(submit(test, command));
  CHECK(groupTestWait(&test->group));
  CHECK(gRuns == runs + 1u);
  CHECK(gWrong == 0u);
  CHECK(gMade == made);

  return true;
}

/* rows that don't lie on 16 bytes, first elements that don't, and matrices of nothing */
static bool
checkPlaces(TileTest *test, const Shape *base, const Place *places, uint32_t count) {
  Shape    shape;
  uint32_t i;

  for (i = 0u; i < count; i++) {
    shape = *base;
    memcpy((uint8_t *)&shape + places[i].member, &places[i].value, sizeof(places[i].value));
    CHECK(writeShape(test, &shape));
    CHECK(launch(test, test->bindings, places[i].made));
  }

  return true;
}

static bool
checkUniform(const char *artifact) {
  static const Place places[] = {
    {offsetof(Shape, aStride), 88u, 3u}, {offsetof(Shape, aStride), 84u, 2u}, {offsetof(Shape, bStride), 60u, 1u},
    {offsetof(Shape, aOffset), 24u, 3u}, {offsetof(Shape, aOffset), 4u, 2u},  {offsetof(Shape, bOffset), 9u, 1u},
    {offsetof(Shape, m), 0u, 2u},        {offsetof(Shape, k), 0u, 0u},        {offsetof(Shape, n), 0u, 1u}
  };

  FakeTopology      topology;
  TileTest          test;
  Shape             shape;
  GPUCommandBuffer *commands[4];
  uint32_t          slow;
  uint32_t          runs;
  uint32_t          i;

  fakeTopologySwitch(&topology, 1u, 0u);
  CHECK(openTile(&test, &topology, artifact));
  CHECK(writeShape(&test, &kShape));
  CHECK(launch(&test, test.bindings, BOTH_MADE));
  CHECK(gHasMaps);
  CHECK(checkPlaces(&test, &kShape, places, sizeof(places) / sizeof(places[0])));

  /* the numbers are those of the submit, and making maps allocates nothing */
  shape         = kShape;
  shape.m       = 40u;
  shape.aStride = 96u;
  CHECK(record(&test, test.bindings, 1u, false, &commands[0]));
  CHECK(writeShape(&test, &shape));
  slow = fakeCudaSlowCalls();
  CHECK(submit(&test, commands[0]));
  CHECK(fakeCudaSlowCalls() == slow);
  CHECK(groupTestWait(&test.group));
  CHECK(gWrong == 0u && gMade == BOTH_MADE);

  /* given at once, each launch with the numbers written before it: those of its maps are what it reads */
  runs = gRuns;

  for (i = 0u; i < 4u; i++) {
    CHECK(record(&test, test.bindings, 1u, false, &commands[i]));
  }

  fakeCudaClearOps();
  fakeCudaHold(true);

  for (i = 0u; i < 4u; i++) {
    shape.m = 40u - i * 8u;
    CHECK(writeShape(&test, &shape));
    CHECK(submit(&test, commands[i]));
  }

  shape.m = 0u;
  CHECK(writeShape(&test, &shape));
  CHECK(fakeCudaStreamWaits() == 0u && gRuns == runs);
  fakeCudaHold(false);
  CHECK(groupTestWait(&test.group));
  CHECK(gRuns == runs + 4u && gWrong == 0u && gMade == BOTH_MADE);

  shape.m = 40u;
  CHECK(writeShape(&test, &shape));
  CHECK(launch(&test, test.bindings, BOTH_MADE));

  /* a copy writes the numbers: recorded before a launch's submit, it can run before the launch too */
  CHECK(record(&test, test.bindings, 1u, false, &commands[0]));
  CHECK(record(&test, test.bindings, 1u, true, &commands[1]));
  CHECK(submit(&test, commands[1]));
  CHECK(submit(&test, commands[0]));
  CHECK(groupTestWait(&test.group));
  CHECK(gWrong == 0u && gMade == 0u);
  CHECK(writeShape(&test, &kShape));
  CHECK(launch(&test, test.bindings, 0u));
  CHECK(closeTile(&test));

  /* what a write that failed left isn't known */
  CHECK(openTile(&test, &topology, artifact));
  CHECK(writeShape(&test, &kShape));
  CHECK(launch(&test, test.bindings, BOTH_MADE));
  fakeCudaFailCopy();
  CHECK(!writeShape(&test, &kShape));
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

/* every grid on a device, in one pass, by each of the two submits. outObjects: with the pipeline there */
static bool
runGrids(const char *artifact, const char *entry, const ClusterCase *info, Objects *outObjects) {
  GPUConstant       constant = {0};
  FakeTopology      topology;
  TileTest          test;
  Shape             shape;
  GPUCommandBuffer *command;
  uint32_t          clustered;
  uint32_t          runs;
  uint32_t          slow;
  uint32_t          i;

  CHECK((info->setting ? setenv("GPU_CUDA_CLUSTER", info->setting, 1) : unsetenv("GPU_CUDA_CLUSTER")) == 0);
  fakeTopologySwitch(&topology, 1u, 0u);
  topology.computeMajor = info->computeMajor;
  topology.maxCluster   = info->maxCluster;
  gCluster              = info->cluster;
  runs                  = gRuns;
  clustered             = gClustered;
  slow                  = fakeCudaSlowCalls();
  CHECK(openKernel(&test, &topology, artifact, entry));
  outObjects->made = fakeCudaSlowCalls() - slow;
  outObjects->kept = fakeCudaLive();

  if (gStride > 0u) {
    constant.id        = 2u;
    constant.type      = GPU_CONSTANT_U32;
    constant.value.u32 = gStride;
    GPUDestroyComputePipeline(test.group.devices[0].pipeline);
    CHECK(groupTestPipeline(&test.group.devices[0], entry, &constant, 1u, &test.group.devices[0].pipeline) == GPU_OK);
  }

  for (i = 1u; i <= 2u; i++) {
    shape = gKind == KIND_PACKED ? kPacked : gKind == KIND_BATCH ? kBatch : kShape;
    CHECK(writeShape(&test, &shape));
    CHECK(record(&test, test.bindings, GRIDS, false, &command));

    /* both kernels' numbers are those of the submit */
    shape.k        = 16u;
    shape.aStride += 32u;
    shape.aOffset  = 32u;
    CHECK(writeShape(&test, &shape));
    slow = fakeCudaSlowCalls();
    CHECK(i == 1u ? submit(&test, command) : submitGroup(&test, command));
    CHECK(fakeCudaSlowCalls() == slow);
    CHECK(groupTestWait(&test.group));
    CHECK(gRuns == runs + GRIDS * i);
    CHECK(gWrong == 0u);
    CHECK(gClustered - clustered == (gCluster > 0u ? GRIDS / gCluster : 0u) * i);
  }

  CHECK(closeTile(&test));
  gCluster = 0u;
  CHECK(unsetenv("GPU_CUDA_CLUSTER") == 0);

  return true;
}

/* the same grids from a buffer that a copy writes: the launches wait for it, and their maps are the submit's */
static bool
runIndirect(const char *artifact, const ClusterCase *info) {
  GPUBufferCopyRegion     region = {0};
  FakeTopology            topology;
  TileTest                test;
  Shape                   shape;
  GroupDevice            *device;
  GPUCommandBuffer       *command;
  GPUTransferPassEncoder *transfer;
  GPUComputePassEncoder  *pass;
  GPUBuffer              *numbers;
  GPUBuffer              *args;
  uint32_t                counts[GRIDS][3];
  uint32_t                clustered;
  uint32_t                runs;
  uint32_t                i;

  CHECK(setenv("GPU_CUDA_CLUSTER", info->setting, 1) == 0);
  fakeTopologySwitch(&topology, 1u, 0u);
  topology.computeMajor = info->computeMajor;
  gCluster              = info->cluster;
  runs                  = gRuns;
  clustered             = gClustered;
  CHECK(openTile(&test, &topology, artifact));
  device = &test.group.devices[0];
  CHECK(numbers = groupTestBuffer(&test.group, 0u, sizeof(counts), GPU_BUFFER_USAGE_STORAGE));
  CHECK(args = groupTestBuffer(&test.group, 0u, sizeof(counts), GPU_BUFFER_USAGE_INDIRECT));

  for (i = 0u; i < GRIDS; i++) {
    counts[i][0] = i + 1u;
    counts[i][1] = counts[i][2] = 1u;
  }

  CHECK(groupTestWrite(&test.group, 0u, numbers, counts, sizeof(counts)));

  for (i = 1u; i <= 2u; i++) {
    shape = kShape;
    CHECK(writeShape(&test, &shape));
    CHECK(GPUAcquireCommandBuffer(device->queues[0], "tile", &command) == GPU_OK);
    CHECK(transfer = GPUBeginTransferPass(command, "tile"));
    region.sizeBytes = sizeof(counts);
    GPUCopyBufferToBuffer(transfer, numbers, args, &region);
    GPUEndTransferPass(transfer);
    CHECK(pass = GPUBeginComputePass(command, "tile"));
    GPUBindComputePipeline(pass, device->pipeline);
    GPUBindComputeGroup(pass, 0u, test.bindings, 0u, NULL);
    GPUMultiDispatchIndirect(pass, args, 0u, GRIDS, sizeof(counts[0]));
    GPUEndComputePass(pass);
    fakeCudaHold(true);
    CHECK(submit(&test, command));
    CHECK(gRuns == runs + GRIDS * (i - 1u));

    /* the numbers are others before the first launch is given */
    shape.k        = 16u;
    shape.aStride += 32u;
    shape.aOffset  = 32u;
    CHECK(writeShape(&test, &shape));
    fakeCudaHold(false);
    CHECK(groupTestWait(&test.group));
    CHECK(gRuns == runs + GRIDS * i);
    CHECK(gWrong == 0u);
    CHECK(gClustered - clustered == (gCluster > 0u ? GRIDS / gCluster : 0u) * i);
  }

  GPUDestroyBuffer(args);
  GPUDestroyBuffer(numbers);
  CHECK(closeTile(&test));
  gCluster = 0u;
  CHECK(unsetenv("GPU_CUDA_CLUSTER") == 0);

  return true;
}

/* elements of 4 bits are described as bytes. a first one or a row that ends inside a byte can't be */
static bool
checkPacked(const char *artifact) {
  static const Place places[] = {
    {offsetof(Shape, k), 80u, 3u},        {offsetof(Shape, aStride), 128u, 3u}, {offsetof(Shape, aStride), 112u, 2u},
    {offsetof(Shape, aStride), 97u, 2u},  {offsetof(Shape, bStride), 130u, 1u}, {offsetof(Shape, aOffset), 32u, 3u},
    {offsetof(Shape, aOffset), 33u, 2u},  {offsetof(Shape, bOffset), 16u, 1u},  {offsetof(Shape, bOffset), 1u, 1u},
    {offsetof(Shape, bOffset), 224u, 3u}, {offsetof(Shape, m), 0u, 2u},         {offsetof(Shape, k), 0u, 0u}
  };
  static const ClusterCase clusters[2] = {{"2", 2u, 0u, 10}, {"8", 8u, 0u, 10}};

  FakeTopology topology;
  TileTest     test;
  Objects      objects;

  fakeTopologySwitch(&topology, 1u, 0u);
  topology.computeMajor = 10;
  topology.computeMinor = 0;
  gKind                 = KIND_PACKED;
  CHECK(openTile(&test, &topology, artifact));
  CHECK(writeShape(&test, &kPacked));
  CHECK(launch(&test, test.bindings, BOTH_MADE));
  CHECK(gHasMaps);
  CHECK(checkPlaces(&test, &kPacked, places, sizeof(places) / sizeof(places[0])));
  CHECK(closeTile(&test));
  CHECK(runGrids(artifact, "tile", &clusters[0], &objects));
  CHECK(runGrids(artifact, "tile", &clusters[1], &objects));
  gKind = KIND_ALONE;

  return true;
}

/* one of a batch: as many as the buffer has from its address on. what is between two of them has to lie on 16 bytes,
 * and to fit the kernel's 32 bits */
static bool
checkBatch(const char *artifact) {
  static const Place places[] = {
    {offsetof(Shape, aStride), 40u, 3u},
    {offsetof(Shape, aStride), 36u, 2u},
    {offsetof(Shape, aStride), 160u, 3u},
    {offsetof(Shape, aStride), 176u, 2u},
    {offsetof(Shape, aOffset), 1280u, 3u},
    {offsetof(Shape, bOffset), 2248u, 3u},
    {offsetof(Shape, bOffset), 2256u, 1u},
    {offsetof(Shape, m), 1u, 3u},
    {offsetof(Shape, m), 0u, 2u},
    {offsetof(Shape, k), 0u, 0u},
    {offsetof(Shape, extra), 0u, 1u},
    {offsetof(Shape, extra), 1u, 1u},
    {offsetof(Shape, extra), 2u, 3u},
    {offsetof(Shape, extra), 562u, 3u},
    {offsetof(Shape, extra), 564u, 3u},
    {offsetof(Shape, extra), 1u << 30u, 1u},
    {offsetof(Shape, extra), (1u << 30u) + 16u, 1u},
    {offsetof(Shape, extra), (1u << 30u) - 4u, 3u}
  };
  static const ClusterCase clusters[2] = {{"2", 2u, 0u, 9}, {"4", 4u, 0u, 9}};

  FakeTopology topology;
  TileTest     test;
  Objects      objects;

  gKind = KIND_BATCH;
  fakeTopologySwitch(&topology, 1u, 0u);
  CHECK(openTile(&test, &topology, artifact));
  CHECK(writeShape(&test, &kBatch));
  CHECK(launch(&test, test.bindings, BOTH_MADE));
  CHECK(gHasMaps);
  CHECK(checkPlaces(&test, &kBatch, places, sizeof(places) / sizeof(places[0])));
  CHECK(closeTile(&test));
  CHECK(runGrids(artifact, "tile", &clusters[0], &objects));
  CHECK(runGrids(artifact, "tile", &clusters[1], &objects));
  gKind = KIND_ALONE;

  return true;
}

/* a kernel with matrices of a kind the host doesn't know: it runs, without their maps */
static bool
checkUnknown(const char *artifact, const char *batchArtifact) {
  static const struct {
    const char *table;
    uint32_t    word;
    uint32_t    value;
    uint32_t    made;
    Kind        kind;
  } words[] = {
    {"tensor_maps_", 3u, 32u, 2u, KIND_ALONE}, /* bits */
    {"tensor_maps_", 3u, 0u, 2u, KIND_ALONE},
    {"tensor_maps_", 6u, 64u, 2u, KIND_ALONE}, /* swizzle */
    {"tensor_maps_", 6u, 128u + (2u << 16u), 2u, KIND_ALONE},
    {"tensor_maps_", 6u, 128u + (1u << 16u), 2u, KIND_ALONE}, /* one of a batch no table tells of */
    {"tensor_maps_", 6u, 64u, 2u, KIND_BATCH},
    {"tensor_maps_", 6u, 64u + (1u << 16u), 2u, KIND_BATCH},
    {"tensor_maps_", 19u, 128u + (3u << 16u), 1u, KIND_BATCH},
    {"tensor_batches_", 0u, 0u, 2u, KIND_BATCH},
    {"tensor_batches_", UINT32_MAX, 9u, 0u, KIND_BATCH}, /* that many words */
    {"tensor_batches_", UINT32_MAX, 5u, 0u, KIND_BATCH},
    {"tensor_batches_", UINT32_MAX, 0u, 0u, KIND_BATCH}
  };
  FakeTopology topology;
  TileTest     test;
  uint32_t     i;

  for (i = 0u; i < sizeof(words) / sizeof(words[0]); i++) {
    gKind = words[i].kind;
    fakeCudaSetTableWord(words[i].table, words[i].word, words[i].value);
    fakeTopologySwitch(&topology, 1u, 0u);
    CHECK(openTile(&test, &topology, gKind == KIND_BATCH ? batchArtifact : artifact));
    CHECK(writeShape(&test, gKind == KIND_BATCH ? &kBatch : &kShape));
    CHECK(launch(&test, test.bindings, words[i].made));
    CHECK(gHasMaps);
    CHECK(closeTile(&test));
  }

  gKind = KIND_ALONE;
  fakeCudaSetTableWord(NULL, 0u, 0u);

  return true;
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

/* a grid that divides runs in clusters of the device's size, any other without them */
static bool
checkClusters(const char *artifact) {
  static const ClusterCase cases[] = {
    {"2", 2u, 0u, 9},  {"4", 4u, 0u, 9}, {"8", 8u, 0u, 9}, {NULL, 2u, 0u, 9}, {"", 2u, 0u, 9}, {"3", 2u, 0u, 9},
    {"82", 2u, 0u, 9}, {"8", 8u, 8u, 9}, {"8", 0u, 4u, 9}, {NULL, 0u, 1u, 9}, {"0", 0u, 0u, 9}
  };
  static const ClusterCase none = {"0", 0u, 0u, 9};
  static const ClusterCase old  = {"4", 0u, 0u, 8};
  ClusterCase              apart;
  Objects                  plain;
  Objects                  objects;
  uint32_t                 i;

  CHECK(runGrids(artifact, "tile", &none, &plain));

  for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
    CHECK(runGrids(artifact, "tile", &cases[i], &objects));
    CHECK(objects.kept == plain.kept + (cases[i].cluster > 0u ? KERNEL_OBJECTS : 0u));
    CHECK(runGrids(artifact, "square", &cases[i], &objects));
  }

  CHECK(runGrids(artifact, "tile", &old, &objects));
  CHECK(runIndirect(artifact, &none) && runIndirect(artifact, &cases[0]));

  /* neighbours that share nothing: no second module, not even for a moment */
  for (i = 0u; i < 3u; i++) {
    apart         = cases[i];
    apart.cluster = 0u;
    CHECK(runGrids(artifact, "apart", &apart, &objects));
    CHECK(objects.made == plain.made && objects.kept == plain.kept);
  }

  return true;
}

/* a pipeline's own constant is in both of its kernels: their maps have the stride that the submits' numbers have.
 * without clusters nothing but the constants keeps the kernels' source */
static bool
checkConstants(const char *artifact) {
  static const ClusterCase cases[] = {{"0", 0u, 0u, 9}, {"2", 2u, 0u, 9}, {"4", 4u, 0u, 9}};
  Objects                  objects;
  uint32_t                 i;

  gStride = kShape.aStride + 32u;

  for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
    CHECK(runGrids(artifact, "stated", &cases[i], &objects));
  }

  gStride = 0u;

  return true;
}

/* a device whose units don't take maps for it has no clusters either */
static bool
checkAttention(const char *artifact) {
  static const ClusterCase cases[] = {
    {"0", 0u, 0u, 9}, {"2", 2u, 0u, 9}, {"4", 4u, 0u, 9}, {"8", 8u, 0u, 9}, {"4", 0u, 0u, 10}
  };
  Objects                  objects;
  uint32_t                 i;

  for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
    CHECK(runGrids(artifact, "attend", &cases[i], &objects));
    CHECK(gHasMaps == (cases[i].computeMajor == 9));
  }

  return true;
}

/* its tile is the device's to pick: each launch has the threads of the first */
static void
pickedRun(FakeCall *call) {
  tileRun(call);
  gThreads = gThreads > 0u ? gThreads : call->block[0];
  gWrong  += call->block[0] != gThreads || call->block[1] != 1u || call->block[2] != 1u;
}

/* what a pipeline says of its group is what runs, in clusters too. a device without matrix units makes smaller tiles */
static bool
checkPicked(const char *artifact) {
  static const int             majors[]   = {7, 9, 10};
  static const char *const     clusters[] = {"0", "2"};
  GPUComputePipelineProperties said[3], again;
  FakeTopology                 topology;
  TileTest                     test;
  GPUCommandBuffer            *command;
  uint32_t                     runs, i, k;

  for (i = 0u; i < 3u; i++) {
    for (k = 0u; k < 2u; k++) {
      CHECK(setenv("GPU_CUDA_CLUSTER", clusters[k], 1) == 0);
      fakeTopologySwitch(&topology, 1u, 0u);
      topology.computeMajor = majors[i];
      topology.computeMinor = majors[i] == 7 ? 5 : 0;
      gCluster              = k > 0u && majors[i] >= 9 ? 2u : 0u;
      gClustered            = 0u;
      gThreads              = 0u;
      CHECK(openKernel(&test, &topology, artifact, "picked"));
      CHECK(GPUGetComputePipelineProperties(test.group.devices[0].pipeline, &again) == GPU_OK);
      CHECK(writeShape(&test, &kShape));
      gRows = again.tileRows;
      runs  = gRuns;
      CHECK(record(&test, test.bindings, 2u, false, &command));
      CHECK(submit(&test, command));
      CHECK(groupTestWait(&test.group));
      CHECK(gRuns == runs + 2u && gWrong == 0u);
      CHECK(gMade == (majors[i] >= 9 ? BOTH_MADE : 0u));
      CHECK(gThreads > 0u && gThreads == again.workgroupSize[0]);
      CHECK(gClustered == (gCluster > 0u ? 1u : 0u));
      CHECK(k == 0u || memcmp(&said[i], &again, sizeof(again)) == 0);
      said[i] = again;
      CHECK(closeTile(&test));
    }

    printf("compute capability %d: tiles of %u x %u, %u threads\n",
           majors[i],
           said[i].tileRows,
           said[i].tileColumns,
           said[i].workgroupSize[0]);
  }

  gCluster = 0u;
  gRows    = 64u;
  CHECK(unsetenv("GPU_CUDA_CLUSTER") == 0);
  CHECK(said[0].tileRows > 0u && said[0].tileColumns > 0u);
  CHECK(said[1].tileRows * said[1].tileColumns > said[0].tileRows * said[0].tileColumns);
  CHECK(said[2].tileRows * said[2].tileColumns > said[0].tileRows * said[0].tileColumns);

  return true;
}

int
main(int argc, char **argv) {
  static const FakeKernel kernels[] = {
    {.name = "tile", .describe = tileDescribe, .run = tileRun},
    {.name = "square", .describe = squareDescribe, .run = squareRun},
    {.name = "apart", .describe = tileDescribe, .run = tileRun},
    {.name = "stated", .describe = tileDescribe, .run = tileRun},
    {.name = "picked", .describe = tileDescribe, .run = pickedRun},
    {.name = "attend", .describe = tileDescribe, .run = attendRun}
  };
  uint32_t i;

  if (argc != 4) {
    fprintf(stderr, "usage: gpu-cuda-tensor-map-test artifact.us packed.us batch.us\n");
    return 1;
  }

  unsetenv("GPU_CUDA_CLUSTER");

  for (i = 0u; i < sizeof(kernels) / sizeof(kernels[0]); i++) {
    fakeCudaAddKernel(&kernels[i]);
  }

  if (!checkUniform(argv[1]) || !checkWriter(argv[1], WRITER_KERNEL) || !checkWriter(argv[1], WRITER_PEER)
      || !checkWriter(argv[1], WRITER_COLLECTIVE)) {
    return 1;
  }

  puts("tensor maps ok");

  if (!checkPacked(argv[2]))
    return 1;

  puts("packed elements ok");

  if (!checkBatch(argv[3]))
    return 1;

  puts("batches ok");

  if (!checkUnknown(argv[1], argv[3]))
    return 1;

  puts("unknown kinds ok");

  if (!checkWithout(argv[1]))
    return 1;

  puts("no maps ok");

  if (!checkClusters(argv[1]))
    return 1;

  puts("clusters ok");

  if (!checkConstants(argv[1]))
    return 1;

  puts("pipeline constants ok");

  if (!checkAttention(argv[1]))
    return 1;

  puts("attention ok");

  if (!checkPicked(argv[1]))
    return 1;

  puts("picked tiles ok");

  return 0;
}
