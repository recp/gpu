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

/* a world of two processes, as two threads whose groups have no device in
 * common: every collective's values, what can't be asked for, a rank that is
 * lost, and a machine without the library */

#include "group_test.h"
#include "number.h"

#include <pthread.h>

enum {
  RANK_COUNT  = 5,
  FIRST_COUNT = 2, /* the first process' devices */
  ELEMENTS    = 3000,
  OFFSET      = 32
};

typedef struct World {
  GroupTest          *test;
  GPUDeviceWorldIdEXT id;
  pthread_mutex_t     lock;
  pthread_cond_t      changed;
  uint32_t            ready;
  bool                lost;
} World;

typedef struct Process {
  World    *world;
  uint32_t  first;
  uint32_t  count;
  bool      ok;
} Process;

typedef struct Case {
  GPUCollectiveOpEXT       op;
  GPUTensorDataTypeEXT     type;
  GPUCollectiveReduceOpEXT reduceOp;
  uint32_t                 root;
  bool                     inPlace;
} Case;

static const Case cases[] = {
  {GPU_COLLECTIVE_ALL_REDUCE_EXT,     GPU_TENSOR_DATA_TYPE_F32_EXT,  GPU_COLLECTIVE_SUM_EXT,     0u, false},
  {GPU_COLLECTIVE_ALL_REDUCE_EXT,     GPU_TENSOR_DATA_TYPE_BF16_EXT, GPU_COLLECTIVE_AVERAGE_EXT, 0u, true},
  {GPU_COLLECTIVE_ALL_REDUCE_EXT,     GPU_TENSOR_DATA_TYPE_I32_EXT,  GPU_COLLECTIVE_MIN_EXT,     0u, true},
  {GPU_COLLECTIVE_ALL_REDUCE_EXT,     GPU_TENSOR_DATA_TYPE_U32_EXT,  GPU_COLLECTIVE_MAX_EXT,     0u, false},
  {GPU_COLLECTIVE_REDUCE_SCATTER_EXT, GPU_TENSOR_DATA_TYPE_F16_EXT,  GPU_COLLECTIVE_SUM_EXT,     0u, false},
  {GPU_COLLECTIVE_REDUCE_SCATTER_EXT, GPU_TENSOR_DATA_TYPE_F32_EXT,  GPU_COLLECTIVE_AVERAGE_EXT, 0u, true},
  {GPU_COLLECTIVE_ALL_GATHER_EXT,     GPU_TENSOR_DATA_TYPE_F16_EXT,  GPU_COLLECTIVE_SUM_EXT,     0u, false},
  {GPU_COLLECTIVE_ALL_GATHER_EXT,     GPU_TENSOR_DATA_TYPE_U32_EXT,  GPU_COLLECTIVE_SUM_EXT,     0u, true},
  {GPU_COLLECTIVE_BROADCAST_EXT,      GPU_TENSOR_DATA_TYPE_F32_EXT,  GPU_COLLECTIVE_SUM_EXT,     1u, false},
  {GPU_COLLECTIVE_BROADCAST_EXT,      GPU_TENSOR_DATA_TYPE_BF16_EXT, GPU_COLLECTIVE_SUM_EXT,     4u, true}
};

static double
number(GPUTensorDataTypeEXT type, uint32_t rank, uint32_t index) {
  return (double)((index * 5u + index / 100u + rank * 11u) % 13u) - (type == GPU_TENSOR_DATA_TYPE_U32_EXT ? 0.0 : 6.0);
}

static double
expected(const Case *item, uint32_t rank, uint32_t index) {
  uint8_t  bytes[4];
  double   value;
  uint32_t i;

  if (item->op == GPU_COLLECTIVE_ALL_GATHER_EXT)
    return number(item->type, index / ELEMENTS, index % ELEMENTS);

  if (item->op == GPU_COLLECTIVE_BROADCAST_EXT)
    return number(item->type, item->root, index);

  index += item->op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? rank * ELEMENTS : 0u;
  value  = number(item->type, 0u, index);

  for (i = 1u; i < RANK_COUNT; i++) {
    value = join(item->reduceOp, value, number(item->type, i, index));
  }

  if (item->reduceOp == GPU_COLLECTIVE_AVERAGE_EXT)
    value = (float)value * (1.0f / RANK_COUNT);

  store(item->type, bytes, 0u, value);

  return load(item->type, bytes, 0u);
}

static GPUResult
createGroup(World *world, uint32_t first, uint32_t count, uint32_t rankCount, GPUDeviceGroupEXT **outGroup) {
  GPUDeviceGroupCreateInfoEXT info      = {0};
  GPUDeviceWorldInfoEXT       worldInfo = {0};

  worldInfo.chain.sType      = GPU_STRUCTURE_TYPE_DEVICE_WORLD_INFO_EXT;
  worldInfo.chain.structSize = sizeof(worldInfo);
  worldInfo.id               = world->id;
  worldInfo.rankCount        = rankCount;
  worldInfo.firstRank        = first;
  info.chain.sType           = GPU_STRUCTURE_TYPE_DEVICE_GROUP_CREATE_INFO_EXT;
  info.chain.structSize      = sizeof(info);
  info.chain.pNext           = &worldInfo;
  info.ppDevices             = &world->test->handles[first];
  info.deviceCount           = count;

  return GPUCreateDeviceGroupEXT(&info, outGroup);
}

static bool
runCase(Process *process, GPUDeviceGroupEXT *group, const Case *item) {
  GPUCollectiveRankEXT       ranks[RANK_COUNT] = {{0}};
  GPUCollectiveCreateInfoEXT info              = {0};
  GPUCollectiveEXT          *collective;
  GroupTest                 *test;
  uint8_t                   *data;
  uint64_t                   size;
  uint64_t                   block;
  uint32_t                   srcCount;
  uint32_t                   dstCount;
  uint32_t                   rank;
  uint32_t                   run;
  uint32_t                   r;
  uint32_t                   i;

  test     = process->world->test;
  block    = (uint64_t)ELEMENTS * typeSize(item->type);
  size     = OFFSET + block * RANK_COUNT;
  srcCount = ELEMENTS * (item->op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? RANK_COUNT : 1u);
  dstCount = ELEMENTS * (item->op == GPU_COLLECTIVE_ALL_GATHER_EXT ? RANK_COUNT : 1u);
  CHECK(data = calloc(1, size));

  for (r = 0u; r < process->count; r++) {
    rank               = process->first + r;
    ranks[r].queue     = test->devices[rank].queues[1];
    ranks[r].srcOffset = OFFSET;
    ranks[r].dstOffset = OFFSET;
    CHECK(ranks[r].dst = groupTestBuffer(test, rank, size, GPU_BUFFER_USAGE_STORAGE));

    if (item->op == GPU_COLLECTIVE_BROADCAST_EXT && rank != item->root)
      continue;

    if (item->inPlace) {
      ranks[r].src        = ranks[r].dst;
      ranks[r].srcOffset += item->op == GPU_COLLECTIVE_ALL_GATHER_EXT ? rank * block : 0u;
      ranks[r].dstOffset += item->op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? rank * block : 0u;
    } else {
      CHECK(ranks[r].src = groupTestBuffer(test, rank, size, GPU_BUFFER_USAGE_STORAGE));
    }
  }

  info.chain.sType      = GPU_STRUCTURE_TYPE_COLLECTIVE_CREATE_INFO_EXT;
  info.chain.structSize = sizeof(info);
  info.pRanks           = ranks;
  info.elementCount     = ELEMENTS;
  info.op               = item->op;
  info.dataType         = item->type;
  info.reduceOp         = item->reduceOp;
  info.root             = item->root;
  CHECK(GPUCreateCollectiveEXT(group, &info, &collective) == GPU_OK);

  for (run = 0u; run < 2u; run++) {
    for (r = 0u; r < process->count; r++) {
      if (!ranks[r].src)
        continue;

      for (i = 0u; i < srcCount; i++) {
        store(item->type, data + ranks[r].srcOffset, i, number(item->type, process->first + r, i));
      }

      CHECK(groupTestWrite(test, process->first + r, ranks[r].src, data, size));
    }

    CHECK(GPUSubmitCollectiveEXT(collective, NULL) == GPU_OK);

    for (r = 0u; r < process->count; r++) {
      CHECK(GPUQueueWaitIdle(ranks[r].queue) == GPU_OK);
      CHECK(groupTestRead(test, process->first + r, ranks[r].dst, data, size));

      for (i = 0u; i < dstCount; i++) {
        CHECK(load(item->type, data + ranks[r].dstOffset, i) == expected(item, process->first + r, i));
      }
    }
  }

  GPUDestroyCollectiveEXT(collective);

  for (r = 0u; r < process->count; r++) {
    if (ranks[r].src != ranks[r].dst)
      GPUDestroyBuffer(ranks[r].src);

    GPUDestroyBuffer(ranks[r].dst);
  }

  free(data);

  return true;
}

/* a group's own algorithms go no further than its devices, and a root is a rank of the world */
static bool
checkRefusals(const Process *process, GPUDeviceGroupEXT *group) {
  GPUCollectiveRankEXT       ranks[RANK_COUNT] = {{0}};
  GPUCollectiveCreateInfoEXT info              = {0};
  GPUCollectiveEXT          *collective;
  uint32_t                   r;

  for (r = 0u; r < process->count; r++) {
    ranks[r].queue = process->world->test->devices[process->first + r].queues[0];
    CHECK(ranks[r].dst = groupTestBuffer(process->world->test, process->first + r, 4096u, GPU_BUFFER_USAGE_STORAGE));
    ranks[r].src = ranks[r].dst;
  }

  info.pRanks       = ranks;
  info.elementCount = 1024u;
  info.dataType     = GPU_TENSOR_DATA_TYPE_F32_EXT;
  info.algorithm    = GPU_COLLECTIVE_DIRECT_EXT;
  CHECK(GPUCreateCollectiveEXT(group, &info, &collective) == GPU_ERROR_UNSUPPORTED);
  info.algorithm = GPU_COLLECTIVE_RING_EXT;
  CHECK(GPUCreateCollectiveEXT(group, &info, &collective) == GPU_ERROR_UNSUPPORTED);
  info.algorithm = GPU_COLLECTIVE_AUTO_EXT;
  info.op        = GPU_COLLECTIVE_BROADCAST_EXT;
  info.root      = RANK_COUNT;
  CHECK(GPUCreateCollectiveEXT(group, &info, &collective) == GPU_ERROR_INVALID_ARGUMENT);

  /* room for this group's blocks isn't enough for the world's */
  info.op           = GPU_COLLECTIVE_ALL_GATHER_EXT;
  info.elementCount = 1024u / process->count;
  CHECK(GPUCreateCollectiveEXT(group, &info, &collective) == GPU_ERROR_INVALID_ARGUMENT);

  for (r = 0u; r < process->count; r++) {
    GPUDestroyBuffer(ranks[r].dst);
  }

  return true;
}

static bool
runProcess(Process *process) {
  GPUDeviceGroupEXT *group;
  uint32_t           i;

  CHECK(createGroup(process->world, process->first, process->count, RANK_COUNT, &group) == GPU_OK);
  CHECK(checkRefusals(process, group));

  for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
    if (!runCase(process, group, &cases[i])) {
      fprintf(stderr, "case %u, the process of rank %u\n", i, process->first);
      return false;
    }
  }

  CHECK(GPUCheckDeviceWorldEXT(group) == GPU_OK);
  GPUDestroyDeviceGroupEXT(group);

  return true;
}

static void
countError(GPUDevice *device, const GPUDeviceErrorInfo *error, void *userData) {
  (void)device;

  if (error->result == GPU_ERROR_DEVICE_LOST)
    (*(uint32_t *)userData)++;
}

/* both processes have their group and a collective when the rank is lost */
static bool
runLoss(Process *process) {
  GPUCollectiveRankEXT       ranks[RANK_COUNT] = {{0}};
  GPUCollectiveCreateInfoEXT info              = {0};
  GPUCollectiveEXT          *collective;
  GPUDeviceGroupEXT         *group;
  World                     *world;
  uint32_t                   errors;
  uint32_t                   r;

  world  = process->world;
  errors = 0u;
  CHECK(createGroup(world, process->first, process->count, RANK_COUNT, &group) == GPU_OK);

  for (r = 0u; r < process->count; r++) {
    ranks[r].queue = world->test->devices[process->first + r].queues[0];
    CHECK(ranks[r].dst = groupTestBuffer(world->test, process->first + r, 4096u, GPU_BUFFER_USAGE_STORAGE));
    ranks[r].src = ranks[r].dst;
    GPUSetDeviceErrorCallback(world->test->handles[process->first + r], countError, &errors);
  }

  info.pRanks       = ranks;
  info.elementCount = 1024u;
  info.dataType     = GPU_TENSOR_DATA_TYPE_F32_EXT;
  CHECK(GPUCreateCollectiveEXT(group, &info, &collective) == GPU_OK);
  CHECK(GPUSubmitCollectiveEXT(collective, NULL) == GPU_OK);
  CHECK(GPUCheckDeviceWorldEXT(group) == GPU_OK);

  pthread_mutex_lock(&world->lock);

  if (++world->ready == 2u) {
    fakeCudaLoseRank();
    world->lost = true;
    pthread_cond_broadcast(&world->changed);
  }

  while (!world->lost) {
    pthread_cond_wait(&world->changed, &world->lock);
  }

  pthread_mutex_unlock(&world->lock);

  /* one of them hears of it by a submit, the other by asking */
  if (process->first == 0u)
    CHECK(GPUSubmitCollectiveEXT(collective, NULL) == GPU_ERROR_DEVICE_LOST);

  CHECK(GPUCheckDeviceWorldEXT(group) == GPU_ERROR_DEVICE_LOST);
  CHECK(GPUCheckDeviceWorldEXT(group) == GPU_ERROR_DEVICE_LOST && errors == 1u);
  CHECK(GPUSubmitCollectiveEXT(collective, NULL) == GPU_ERROR_DEVICE_LOST);

  for (r = 0u; r < process->count; r++) {
    CHECK(GPUQueueWaitIdle(ranks[r].queue) == GPU_OK);
    GPUSetDeviceErrorCallback(world->test->handles[process->first + r], NULL, NULL);
  }

  GPUDestroyCollectiveEXT(collective);
  GPUDestroyDeviceGroupEXT(group);

  for (r = 0u; r < process->count; r++) {
    GPUDestroyBuffer(ranks[r].dst);
  }

  return true;
}

static void*
processThread(void *context) {
  Process *process;

  process     = context;
  process->ok = runProcess(process);

  return NULL;
}

static void*
lossThread(void *context) {
  Process *process;

  process     = context;
  process->ok = runLoss(process);

  return NULL;
}

static bool
runProcesses(World *world, void *(*thread)(void *)) {
  Process   processes[2] = {{0}};
  pthread_t threads[2];
  uint32_t  i;

  CHECK(GPUCreateDeviceWorldIdEXT(world->test->handles[0], &world->id) == GPU_OK);

  for (i = 0u; i < 2u; i++) {
    processes[i].world = world;
    processes[i].first = i == 0u ? 0u : FIRST_COUNT;
    processes[i].count = i == 0u ? FIRST_COUNT : RANK_COUNT - FIRST_COUNT;
    CHECK(pthread_create(&threads[i], NULL, thread, &processes[i]) == 0);
  }

  for (i = 0u; i < 2u; i++) {
    pthread_join(threads[i], NULL);
  }

  return processes[0].ok && processes[1].ok;
}

/* a world whose ranks are all here is a group like any other: absent or not,
 * the library isn't needed */
static bool
checkOwnWorld(World *world, bool absent) {
  GPUCollectiveRankEXT       ranks[RANK_COUNT] = {{0}};
  GPUCollectiveCreateInfoEXT info              = {0};
  GPUCollectiveEXT          *collective;
  GPUDeviceGroupEXT         *group;
  uint32_t                   r;

  CHECK(createGroup(world, 0u, RANK_COUNT, RANK_COUNT - 1u, &group) == GPU_ERROR_INVALID_ARGUMENT && !group);
  CHECK(createGroup(world, 3u, 2u, 4u, &group) == GPU_ERROR_INVALID_ARGUMENT);
  CHECK(createGroup(world, 0u, RANK_COUNT, RANK_COUNT, &group) == GPU_OK);
  CHECK(GPUCheckDeviceWorldEXT(group) == GPU_OK);

  for (r = 0u; r < RANK_COUNT; r++) {
    ranks[r].queue = world->test->devices[r].queues[0];
    CHECK(ranks[r].dst = groupTestBuffer(world->test, r, 4096u, GPU_BUFFER_USAGE_STORAGE));
    ranks[r].src = ranks[r].dst;
  }

  info.pRanks       = ranks;
  info.elementCount = 1024u;
  info.dataType     = GPU_TENSOR_DATA_TYPE_F32_EXT;
  CHECK(GPUCreateCollectiveEXT(group, &info, &collective) == GPU_OK);
  GPUDestroyCollectiveEXT(collective);
  info.algorithm = GPU_COLLECTIVE_LIBRARY_EXT;
  CHECK(GPUCreateCollectiveEXT(group, &info, &collective) == (absent ? GPU_ERROR_UNSUPPORTED : GPU_OK));
  GPUDestroyCollectiveEXT(collective);
  GPUDestroyDeviceGroupEXT(group);

  for (r = 0u; r < RANK_COUNT; r++) {
    GPUDestroyBuffer(ranks[r].dst);
  }

  return true;
}

int
main(int argc, char **argv) {
  FakeTopology topology;
  GroupTest    test;
  World        world = {.lock = PTHREAD_MUTEX_INITIALIZER, .changed = PTHREAD_COND_INITIALIZER};
  GPUDeviceGroupEXT *group;
  const char  *version;
  GPUResult    result;
  bool         absent;

  (void)argc;
  (void)argv;
  version = getenv("FAKE_NCCL_VERSION");
  absent  = version && atoi(version) < 21000;
  fakeTopologyBus(&topology, RANK_COUNT, false);

  if (!groupTestCreate(&test, &topology, NULL, NULL))
    return 1;

  world.test = &test;
  result     = GPUCreateDeviceWorldIdEXT(test.handles[0], &world.id);

  if (result != (absent ? GPU_ERROR_UNSUPPORTED : GPU_OK) || !checkOwnWorld(&world, absent))
    return 1;

  if (absent) {
    if (createGroup(&world, 0u, FIRST_COUNT, RANK_COUNT, &group) != GPU_ERROR_UNSUPPORTED)
      return 1;
  } else if (!runProcesses(&world, processThread) || !runProcesses(&world, lossThread)) {
    return 1;
  }

  if (!groupTestDestroy(&test))
    return 1;

  puts(absent ? "without the library ok" : "two processes, a lost rank ok");

  return 0;
}
