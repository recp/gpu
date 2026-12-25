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

/* a group of devices: how fast each pair's copies are, the collectives beside
 * those of the devices' own library, what a small one adds between two
 * kernels, and what is left of a large one's time when other work runs beside
 * it.
 *
 * gpu-device-group-bench <device_group.us> [options], see usage(). devices
 * are picked by the driver's own means (CUDA_VISIBLE_DEVICES). rates are in
 * 1e9 bytes a second, times are medians. */

#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif

#include "bench.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32) && !defined(WIN32)
#  include <time.h>
#endif

enum {
  MAX_DEVICES     = 16,
  MAX_ROUNDS      = 64,
  WORK_COUNT      = 2,
  ALGORITHM_COUNT = 5,
  OP_COUNT        = 4,
  LATENCY_COUNT   = 3,
  STEP_COUNT      = 8,    /* of work, each with a collective */
  CHAIN_COUNT     = 64,   /* small kernels in a row. more than a stream holds would make the host wait */
  GATE_LIMIT      = 4096, /* dispatches */
  COPY_MIN        = 4,    /* in one command buffer */
  COPY_MAX        = 64,
  CHECK_COUNT     = 1024, /* elements compared at once */
  THREADS         = 256,  /* the kernels' */
  MAX_TIMES       = 200,
  MAX_FLOWS       = MAX_DEVICES * (MAX_DEVICES - 1)
};

static const uint64_t kMegabyte      = 1ull << 20;
static const uint64_t kFirstSize     = 128u;
static const uint64_t kLatencyMax    = 1u << 20;
static const uint64_t kFlowSize      = 64u << 20;   /* what is moved at least, so that a copy's start is little of it */
static const uint32_t kArithmeticMax = 1u << 22;    /* threads: more only make the kernel longer */

typedef struct BenchDevice {
  GPUDevice          *device;
  GPUQueue           *queues[MAX_DEVICES]; /* work, and what runs beside it: one for each peer */
  GPUShaderLibrary   *library;
  GPUShaderLayout    *layout;
  GPUComputePipeline *pipelines[WORK_COUNT];
  GPUBindGroup       *workGroup;
  GPUBuffer          *src;
  GPUBuffer          *dst;
  GPUBuffer          *values;
  GPUBuffer          *output;
  GPUBuffer          *peerDst[MAX_DEVICES]; /* the others' buffers, as this device's */
  GPUBuffer          *peerSrc[MAX_DEVICES];
  GPUSemaphore       *timeline;
  GPUFence           *fence;
  uint64_t            timelineValue;
} BenchDevice;

typedef struct Bench {
  BenchDevice        devices[MAX_DEVICES];
  GPUDevice         *handles[MAX_DEVICES];
  GPUInstance       *instance;
  GPUDeviceGroupEXT *group;
  const char        *artifactPath;
  const char        *worldPath;
  void              *artifact;
  uint64_t           artifactSize;
  uint64_t           maxSize;
  uint64_t           workSize;
  uint64_t           chunkSize;
  uint64_t           roundSize; /* what a round moves, of small sizes many times */
  double             deviceRate; /* what a device sends to all others at once, 1e9 bytes a second. 0: not known */
  uint32_t           deviceCount;
  uint32_t           deviceLimit;
  uint32_t           queueCount; /* each device's */
  uint32_t           rounds;
  uint32_t           rankCount; /* of the world, or the devices */
  uint32_t           firstRank;
  bool               copies;
  bool               collectives;
  bool               latency;
  bool               overlap;
} Bench;

/* what is told when work ends */
typedef enum WorkEnd {
  WORK_END_NONE     = 0,
  WORK_END_TIMELINE = 1,
  WORK_END_FENCE    = 2
} WorkEnd;

/* a copy between two devices, by one of them */
typedef struct Flow {
  uint64_t offset; /* in both */
  uint32_t src;
  uint32_t dst;
  uint32_t by;
  uint32_t queue;
} Flow;

static const char *const kOpNames[OP_COUNT] = {
  [GPU_COLLECTIVE_ALL_REDUCE_EXT]     = "all-reduce",
  [GPU_COLLECTIVE_ALL_GATHER_EXT]     = "all-gather",
  [GPU_COLLECTIVE_REDUCE_SCATTER_EXT] = "reduce-scatter",
  [GPU_COLLECTIVE_BROADCAST_EXT]      = "broadcast"
};

static const char *const kAlgorithmNames[ALGORITHM_COUNT] = {
  [GPU_COLLECTIVE_AUTO_EXT]     = "auto",
  [GPU_COLLECTIVE_DIRECT_EXT]   = "direct",
  [GPU_COLLECTIVE_RING_EXT]     = "ring",
  [GPU_COLLECTIVE_LIBRARY_EXT]  = "library",
  [GPU_COLLECTIVE_EXCHANGE_EXT] = "exchange"
};

/* what a small sum is measured with */
static const GPUCollectiveAlgorithmEXT kLatencyAlgorithms[LATENCY_COUNT] = {
  GPU_COLLECTIVE_AUTO_EXT, GPU_COLLECTIVE_DIRECT_EXT, GPU_COLLECTIVE_LIBRARY_EXT
};

static const char *const kWorkNames[WORK_COUNT] = {"arithmetic", "memory"};

#define CHECK(condition)                                                      \
  do {                                                                        \
    if (!(condition)) {                                                       \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);         \
      return false;                                                           \
    }                                                                         \
  } while (0)

static void
usage(void) {
  fputs("gpu-device-group-bench <device_group.us>\n"
        "  --devices <n>     the first n devices (all)\n"
        "  --max-mb <n>      the largest collective (1024)\n"
        "  --work-mb <n>     what the work beside reads and writes, each (256)\n"
        "  --chunk-kb <n>    the collectives' chunks (chosen)\n"
        "  --rounds <n>      a figure is their median (5)\n"
        "  --round-mb <n>    what a round moves, by several collectives if they are smaller (64)\n"
        "  --rate <n>        1e9 bytes a second that a device can send at once, for the shares (measured)\n"
        "  --only copies|collectives|latency|overlap\n"
        "  --world <file> <first rank> <ranks>\n"
        "                    collectives with other processes: each has its own devices, and the file, which isn't\n"
        "                    there before, takes the world's id from the first rank's to the others\n",
        stderr);
}

static bool
waitAll(Bench *bench) {
  uint32_t i;
  uint32_t j;

  for (i = 0u; i < bench->deviceCount; i++) {
    for (j = 0u; j < bench->queueCount; j++) {
      CHECK(GPUQueueWaitIdle(bench->devices[i].queues[j]) == GPU_OK);
    }
  }

  return true;
}

static bool
createBuffer(GPUDevice *device, uint64_t size, GPUBuffer **outBuffer) {
  GPUBufferCreateInfo info = {0};

  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.sizeBytes        = size;
  info.usage            = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;

  return GPUCreateBuffer(device, &info, outBuffer) == GPU_OK;
}

static bool
createDevice(Bench *bench, GPUAdapter *adapter, BenchDevice *device) {
  GPUComputePipelineCreateInfo pipelineInfo = {0};
  GPUBindGroupCreateInfo       groupInfo    = {0};
  GPUDeviceCreateInfo          info         = {0};
  GPUQueueRequest              queues       = {0};
  GPUBindGroupEntry            entries[2]   = {{0}};
  uint32_t                     i;

  queues.type           = GPU_QUEUE_COMPUTE_BIT;
  queues.count          = bench->queueCount;
  info.chain.sType      = GPU_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.queues.pRequests = &queues;

  info.queues.requestCount = 1u;
  CHECK(GPUCreateDevice(adapter, &info, &device->device) == GPU_OK);

  for (i = 0u; i < bench->queueCount; i++) {
    CHECK(device->queues[i] = GPUGetQueue(device->device, GPU_QUEUE_COMPUTE_BIT, i));
  }

  CHECK(createBuffer(device->device, bench->maxSize, &device->src));
  CHECK(createBuffer(device->device, bench->maxSize, &device->dst));

  if (!bench->overlap && !bench->latency)
    return true;

  CHECK(GPUCreateShaderLibraryFromUSL(device->device, bench->artifact, bench->artifactSize, &device->library)
        == GPU_OK);
  CHECK(GPUCreateShaderLayout(device->device, device->library, &device->layout) == GPU_OK);
  pipelineInfo.chain.sType      = GPU_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.chain.structSize = sizeof(pipelineInfo);
  pipelineInfo.layout           = device->layout->pipelineLayout;
  pipelineInfo.library          = device->library;

  for (i = 0u; i < WORK_COUNT; i++) {
    pipelineInfo.entryPoint = kWorkNames[i];
    CHECK(GPUCreateComputePipeline(device->device, &pipelineInfo, &device->pipelines[i]) == GPU_OK);
  }

  CHECK(createBuffer(device->device, bench->workSize, &device->values));
  CHECK(createBuffer(device->device, bench->workSize, &device->output));
  CHECK(GPUCreateSemaphore(device->device, NULL, &device->timeline) == GPU_OK);
  CHECK(GPUCreateFence(device->device, NULL, &device->fence) == GPU_OK);

  entries[0].bindingType     = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
  entries[0].buffer.buffer   = device->values;
  entries[0].buffer.size     = bench->workSize;
  entries[1].binding         = 1u;
  entries[1].bindingType     = GPU_BINDING_STORAGE_BUFFER;
  entries[1].buffer.buffer   = device->output;
  entries[1].buffer.size     = bench->workSize;
  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.layout           = device->layout->bindGroupLayouts[0];
  groupInfo.pEntries         = entries;
  groupInfo.entryCount       = 2u;
  CHECK(GPUCreateBindGroup(device->device, &groupInfo, &device->workGroup) == GPU_OK);

  return true;
}

/* the world's id, from the first rank's process to the others by a file */
static bool
shareWorldId(Bench *bench, GPUDeviceWorldIdEXT *id) {
#if !defined(_WIN32) && !defined(WIN32)
  const struct timespec pause = {.tv_nsec = 10000000};
  char                  path[4096];
  FILE                 *file;

  if (bench->firstRank == 0u) {
    CHECK(snprintf(path, sizeof(path), "%s.new", bench->worldPath) < (int)sizeof(path));
    CHECK(GPUCreateDeviceWorldIdEXT(bench->handles[0], id) == GPU_OK);
    CHECK(file = fopen(path, "wb"));
    CHECK(fwrite(id, sizeof(*id), 1u, file) == 1u && fclose(file) == 0);

    /* whole, or not there */
    return rename(path, bench->worldPath) == 0;
  }

  while (!(file = fopen(bench->worldPath, "rb"))) {
    (void)nanosleep(&pause, NULL);
  }

  CHECK(fread(id, sizeof(*id), 1u, file) == 1u);

  return fclose(file) == 0;
#else
  (void)bench;
  (void)id;

  return false;
#endif
}

/* the elements of a rank's block. a reduction's blocks start at 16 bytes */
static uint64_t
blockCount(const Bench *bench, GPUCollectiveOpEXT op, uint64_t size) {
  if (op == GPU_COLLECTIVE_ALL_GATHER_EXT || op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT)
    return size / sizeof(float) / bench->rankCount & ~(uint64_t)3u;

  return size / sizeof(float);
}

/* what every rank's src holds: a sum over ranks is exact */
static float
srcValue(uint32_t rank, uint64_t index) {
  return (float)((index + index / 1000u + rank * 37u) & 255u);
}

static bool
fillSrc(Bench *bench) {
  float   *data;
  uint64_t count;
  uint64_t i;
  uint32_t rank;

  count = bench->maxSize / sizeof(float);
  CHECK(data = malloc(bench->maxSize));

  for (rank = 0u; rank < bench->deviceCount; rank++) {
    for (i = 0u; i < count; i++) {
      data[i] = srcValue(bench->firstRank + rank, i);
    }

    CHECK(GPUQueueWriteBuffer(bench->devices[rank].queues[0], bench->devices[rank].src, 0u, data, bench->maxSize)
          == GPU_OK);
  }

  free(data);

  return waitAll(bench);
}

static bool
createBench(Bench *bench) {
  GPUDeviceGroupCreateInfoEXT groupInfo = {0};
  GPUDeviceWorldInfoEXT       worldInfo = {0};
  GPUInstanceCreateInfo       info      = {0};
  GPUAdapterProperties        properties;
  GPUAdapter                 *adapters[MAX_DEVICES];
  uint32_t                    i;

  info.chain.sType      = GPU_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.preferredBackend = GPU_BACKEND_CUDA;
  bench->deviceCount    = MAX_DEVICES;
  CHECK((!bench->overlap && !bench->latency)
        || (bench->artifact = bench_read(bench->artifactPath, &bench->artifactSize)));
  CHECK(GPUCreateInstance(&info, &bench->instance) == GPU_OK);
  CHECK(GPUEnumerateAdapters(bench->instance, &bench->deviceCount, adapters) == GPU_OK);

  if (bench->deviceLimit != 0u && bench->deviceLimit < bench->deviceCount)
    bench->deviceCount = bench->deviceLimit;

  bench->queueCount = bench->deviceCount > 2u ? bench->deviceCount - 1u : 2u;

  puts("# device name");

  for (i = 0u; i < bench->deviceCount; i++) {
    CHECK(GPUGetAdapterProperties(adapters[i], &properties) == GPU_OK);
    CHECK(createDevice(bench, adapters[i], &bench->devices[i]));
    bench->handles[i] = bench->devices[i].device;
    printf("device %u %s\n", bench->firstRank + i, properties.name);
  }

  groupInfo.chain.sType      = GPU_STRUCTURE_TYPE_DEVICE_GROUP_CREATE_INFO_EXT;
  groupInfo.chain.structSize = sizeof(groupInfo);
  groupInfo.ppDevices        = bench->handles;
  groupInfo.deviceCount      = bench->deviceCount;

  if (bench->worldPath) {
    worldInfo.chain.sType      = GPU_STRUCTURE_TYPE_DEVICE_WORLD_INFO_EXT;
    worldInfo.chain.structSize = sizeof(worldInfo);
    worldInfo.rankCount        = bench->rankCount;
    worldInfo.firstRank        = bench->firstRank;
    groupInfo.chain.pNext      = &worldInfo;
    CHECK(shareWorldId(bench, &worldInfo.id));
  } else {
    bench->rankCount = bench->deviceCount;
  }

  CHECK(GPUCreateDeviceGroupEXT(&groupInfo, &bench->group) == GPU_OK);

  return fillSrc(bench);
}

static void
destroyBench(Bench *bench) {
  BenchDevice *device;
  uint32_t     i;
  uint32_t     j;

  for (i = 0u; i < bench->deviceCount; i++) {
    for (j = 0u; j < bench->deviceCount; j++) {
      GPUDestroyBuffer(bench->devices[i].peerDst[j]);
      GPUDestroyBuffer(bench->devices[i].peerSrc[j]);
    }
  }

  GPUDestroyDeviceGroupEXT(bench->group);

  for (i = 0u; i < bench->deviceCount; i++) {
    device = &bench->devices[i];
    GPUDestroyBindGroup(device->workGroup);
    GPUDestroySemaphore(device->timeline);
    GPUDestroyFence(device->fence);
    GPUDestroyBuffer(device->src);
    GPUDestroyBuffer(device->dst);
    GPUDestroyBuffer(device->values);
    GPUDestroyBuffer(device->output);

    for (j = 0u; j < WORK_COUNT; j++) {
      GPUDestroyComputePipeline(device->pipelines[j]);
    }

    GPUDestroyShaderLayout(device->layout);
    GPUDestroyShaderLibrary(device->library);
    GPUDestroyDevice(device->device);
  }

  GPUDestroyInstance(bench->instance);
  free(bench->artifact);
}

/* all flows at once, each of size bytes. outRate: of one of them */
static bool
measureFlows(Bench *bench, const Flow *flows, uint32_t flowCount, uint64_t size, double *outRate) {
  double                  times[MAX_ROUNDS];
  GPUBufferCopyRegion     region = {.sizeBytes = size};
  GPUQueueSubmitInfo      submit = {0};
  GPUTransferPassEncoder *pass;
  GPUCommandBuffer       *commands[MAX_FLOWS];
  BenchDevice            *device;
  double                  start;
  uint32_t                count;
  uint32_t                round;
  uint32_t                i;
  uint32_t                j;

  count                     = (uint32_t)(kFlowSize / size);
  count                     = count < COPY_MIN ? COPY_MIN : count > COPY_MAX ? COPY_MAX : count;
  submit.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_INFO;
  submit.chain.structSize   = sizeof(submit);
  submit.commandBufferCount = 1u;

  for (round = 0u; round <= bench->rounds; round++) {
    for (i = 0u; i < flowCount; i++) {
      device           = &bench->devices[flows[i].by];
      region.srcOffset = flows[i].offset;
      region.dstOffset = flows[i].offset;
      CHECK(GPUAcquireCommandBuffer(device->queues[flows[i].queue], "copies", &commands[i]) == GPU_OK);
      CHECK(pass = GPUBeginTransferPass(commands[i], "copies"));

      for (j = 0u; j < count; j++) {
        GPUCopyBufferToBuffer(pass,
                              flows[i].src == flows[i].by ? device->src : device->peerSrc[flows[i].src],
                              flows[i].dst == flows[i].by ? device->dst : device->peerDst[flows[i].dst],
                              &region);
      }

      GPUEndTransferPass(pass);
    }

    start = bench_now();

    for (i = 0u; i < flowCount; i++) {
      submit.ppCommandBuffers = &commands[i];
      CHECK(GPUQueueSubmit(bench->devices[flows[i].by].queues[flows[i].queue], &submit) == GPU_OK);
    }

    CHECK(waitAll(bench));

    /* the first one sets things up */
    if (round > 0u)
      times[round - 1u] = bench_now() - start;
  }

  *outRate = (double)size * count / bench_percentile(times, bench->rounds, 0.5) * 1e-9;

  return true;
}

static uint64_t
copySize(const Bench *bench) {
  return bench->maxSize < 256u * kMegabyte ? bench->maxSize : 256u * kMegabyte;
}

/* each device's buffers as the others see them, and how much it sends when it
 * sends to all of them at once: what the collectives' shares are of */
static bool
measureDevices(Bench *bench) {
  Flow     flows[MAX_FLOWS];
  double   rate;
  uint64_t size;
  uint32_t count;
  uint32_t i;
  uint32_t j;

  if (bench->worldPath || bench->deviceCount < 2u)
    return true;

  count = 0u;
  size  = copySize(bench) / bench->deviceCount & ~(uint64_t)15u;

  for (i = 0u; i < bench->deviceCount; i++) {
    for (j = 0u; j < bench->deviceCount; j++) {
      if (i == j)
        continue;

      CHECK(GPUCreatePeerBufferEXT(bench->group, bench->devices[j].dst, i, &bench->devices[i].peerDst[j]) == GPU_OK);
      CHECK(GPUCreatePeerBufferEXT(bench->group, bench->devices[j].src, i, &bench->devices[i].peerSrc[j]) == GPU_OK);
    }
  }

  for (i = 0u; i < bench->deviceCount; i++) {
    for (j = 1u; j < bench->deviceCount; j++) {
      flows[count++] = (Flow){
        .offset = i * size, .src = i, .dst = (i + j) % bench->deviceCount, .by = i, .queue = j - 1u
      };
    }
  }

  CHECK(measureFlows(bench, flows, count, size, &rate));
  rate *= bench->deviceCount - 1u;
  printf("\n# all: every device to every other one at once, GB/s that each sends\nall %8.2f\n", rate);

  if (bench->deviceRate == 0.0)
    bench->deviceRate = rate;

  return true;
}

static bool
runCopies(Bench *bench) {
  GPUPeerPropertiesEXT properties;
  Flow                 flows[MAX_DEVICES];
  double               rates[4];
  uint64_t             size;
  uint32_t             i;
  uint32_t             j;

  size = copySize(bench);
  puts("\n# pair from to link(1 same, 2 bus, 3 fabric) links distance rank direct atomics");

  for (i = 0u; i < bench->deviceCount; i++) {
    for (j = 0u; j < bench->deviceCount; j++) {
      if (i == j)
        continue;

      CHECK(GPUGetPeerPropertiesEXT(bench->group, i, j, &properties) == GPU_OK);
      printf("pair %2u %2u %d %2u %d %u %d %d\n",
             i,
             j,
             (int)properties.link,
             properties.linkCount,
             (int)properties.busDistance,
             properties.performanceRank,
             properties.directAccess,
             properties.atomics);
    }
  }

  printf("\n# copy from to, GB/s: by-source by-target a-link each-of-both-ways (%llu MB)\n",
         (unsigned long long)(size / kMegabyte));

  for (i = 0u; i < bench->deviceCount; i++) {
    for (j = 0u; j < bench->deviceCount; j++) {
      if (i == j)
        continue;

      CHECK(GPUGetPeerPropertiesEXT(bench->group, i, j, &properties) == GPU_OK);
      flows[0] = (Flow){.src = i, .dst = j, .by = i};
      CHECK(measureFlows(bench, flows, 1u, size, &rates[0]));
      flows[0].by = j;
      CHECK(measureFlows(bench, flows, 1u, size, &rates[1]));
      flows[0].by = i;
      flows[1]    = (Flow){.src = j, .dst = i, .by = j};
      CHECK(measureFlows(bench, flows, 2u, size, &rates[3]));
      rates[2] = rates[0] > rates[1] ? rates[0] : rates[1];
      rates[2] = properties.linkCount > 0u ? rates[2] / properties.linkCount : 0.0;
      printf("copy %2u %2u %8.2f %8.2f %8.2f %8.2f\n", i, j, rates[0], rates[1], rates[2], rates[3]);
    }
  }

  if (bench->deviceCount < 2u)
    return true;

  for (i = 0u; i < bench->deviceCount; i++) {
    flows[i] = (Flow){.src = i, .dst = (i + 1u) % bench->deviceCount, .by = i};
  }

  CHECK(measureFlows(bench, flows, bench->deviceCount, size, &rates[0]));
  printf("# circle: every device to its next at once, GB/s each\ncircle %8.2f\n", rates[0]);

  return true;
}

/* size: of the larger of a rank's src and dst */
static bool
createCollective(Bench                    *bench,
                 GPUCollectiveOpEXT        op,
                 GPUCollectiveAlgorithmEXT algorithm,
                 uint64_t                  size,
                 uint32_t                  queue,
                 GPUCollectiveEXT        **outCollective) {
  GPUCollectiveRankEXT       ranks[MAX_DEVICES] = {{0}};
  GPUCollectiveCreateInfoEXT info               = {0};
  GPUResult                  result;
  uint32_t                   i;

  for (i = 0u; i < bench->deviceCount; i++) {
    ranks[i].queue = bench->devices[i].queues[queue];
    ranks[i].src   = bench->devices[i].src;
    ranks[i].dst   = bench->devices[i].dst;
  }

  info.chain.sType      = GPU_STRUCTURE_TYPE_COLLECTIVE_CREATE_INFO_EXT;
  info.chain.structSize = sizeof(info);
  info.pRanks           = ranks;
  info.elementCount     = blockCount(bench, op, size);
  info.chunkSizeBytes   = bench->chunkSize;
  info.op               = op;
  info.dataType         = GPU_TENSOR_DATA_TYPE_F32_EXT;
  info.algorithm        = algorithm;
  *outCollective        = NULL;

  result = GPUCreateCollectiveEXT(bench->group, &info, outCollective);
  CHECK(result == GPU_OK || result == GPU_ERROR_UNSUPPORTED);

  return true;
}

static float
dstValue(const Bench *bench, GPUCollectiveOpEXT op, uint64_t block, uint32_t rank, uint64_t index) {
  float    sum;
  uint32_t i;

  if (op == GPU_COLLECTIVE_BROADCAST_EXT)
    return srcValue(0u, index);

  if (op == GPU_COLLECTIVE_ALL_GATHER_EXT)
    return srcValue((uint32_t)(index / block), index % block);

  index += op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? rank * block : 0u;
  sum    = 0.0f;

  for (i = 0u; i < bench->rankCount; i++) {
    sum += srcValue(i, index);
  }

  return sum;
}

/* its first, middle and last elements: what was there before is wiped */
static bool
checkCollective(Bench *bench, GPUCollectiveEXT *collective, GPUCollectiveOpEXT op, uint64_t size) {
  float    data[CHECK_COUNT];
  uint64_t count;
  uint64_t block;
  uint64_t offset;
  uint64_t checked;
  uint32_t pass;
  uint32_t rank;
  uint32_t part;
  uint32_t i;

  block   = blockCount(bench, op, size);
  count   = block * (op == GPU_COLLECTIVE_ALL_GATHER_EXT ? bench->rankCount : 1u);
  checked = count < CHECK_COUNT ? count : CHECK_COUNT;

  for (pass = 0u; pass < 2u; pass++) {
    for (rank = 0u; rank < bench->deviceCount; rank++) {
      for (part = 0u; part < 3u; part++) {
        offset = (count - checked) / 2u * part;

        if (pass == 0u) {
          memset(data, 0xff, sizeof(data));
          CHECK(GPUQueueWriteBuffer(bench->devices[rank].queues[0],
                                    bench->devices[rank].dst,
                                    offset * sizeof(float),
                                    data,
                                    checked * sizeof(float)) == GPU_OK);
          continue;
        }

        CHECK(GPUQueueReadBuffer(bench->devices[rank].queues[0],
                                 bench->devices[rank].dst,
                                 offset * sizeof(float),
                                 data,
                                 checked * sizeof(float)) == GPU_OK);

        for (i = 0u; i < checked; i++) {
          CHECK(data[i] == dstValue(bench, op, block, bench->firstRank + rank, offset + i));
        }
      }
    }

    CHECK(waitAll(bench));

    if (pass == 0u)
      CHECK(GPUSubmitCollectiveEXT(collective, NULL) == GPU_OK && waitAll(bench));
  }

  return true;
}

/* one after another on their queues. the count comes from the size alone:
 * every process of a world gives as many */
static bool
measureCollective(Bench *bench, GPUCollectiveEXT *collective, uint64_t size, double *outSeconds) {
  double   times[MAX_ROUNDS];
  double   start;
  uint64_t count;
  uint32_t round;
  uint32_t i;

  count = bench->roundSize / size;
  count = count < 1u ? 1u : count > MAX_TIMES ? MAX_TIMES : count;

  for (round = 0u; round < bench->rounds; round++) {
    start = bench_now();

    for (i = 0u; i < count; i++) {
      CHECK(GPUSubmitCollectiveEXT(collective, NULL) == GPU_OK);
    }

    CHECK(waitAll(bench));
    times[round] = (bench_now() - start) / (double)count;
  }

  *outSeconds = bench_percentile(times, bench->rounds, 0.5);

  return true;
}

/* of what a device can send, the part that the collective's own data took: what
 * every rank has to send where the switch between them reduces nothing */
static double
linkShare(const Bench *bench, GPUCollectiveOpEXT op, uint64_t size, double seconds) {
  double part;

  if (seconds <= 0.0 || bench->deviceRate == 0.0 || bench->rankCount < 2u)
    return 0.0;

  part = op == GPU_COLLECTIVE_BROADCAST_EXT ? 1.0 : (double)(bench->rankCount - 1u) / bench->rankCount;
  part = op == GPU_COLLECTIVE_ALL_REDUCE_EXT ? 2.0 * part : part;

  return (double)size * part / seconds * 1e-9 / bench->deviceRate;
}

static uint64_t
nextSize(uint64_t size) {
  return size == kFirstSize ? size * 2u : size * 4u;
}

static bool
runCollectives(Bench *bench) {
  static const GPUCollectiveAlgorithmEXT kBeside[] = {GPU_COLLECTIVE_AUTO_EXT, GPU_COLLECTIVE_LIBRARY_EXT};
  GPUCollectiveEXT                      *collective;
  double                                 seconds[ALGORITHM_COUNT];
  double                                 time;
  uint64_t                               size;
  uint32_t                               op;
  uint32_t                               i;

  printf("\n# collective ranks bytes, us of:");

  for (i = 0u; i < ALGORITHM_COUNT; i++) {
    printf(" %s", kAlgorithmNames[i]);
  }

  puts(". then of auto and of library GB/s, and the share of what the links\n"
       "# can carry; and library's time over auto's. bytes: a rank's src or dst, the larger one. 0: it can't be done "
       "that way,\n# or the links aren't known. a share over 100%: the switch between the devices reduces as well");

  for (op = 0u; op < OP_COUNT; op++) {
    for (size = kFirstSize; size <= bench->maxSize; size = nextSize(size)) {
      if (blockCount(bench, (GPUCollectiveOpEXT)op, size) == 0u)
        continue;

      printf("%-14s %2u %11llu", kOpNames[op], bench->rankCount, (unsigned long long)size);

      for (i = 0u; i < ALGORITHM_COUNT; i++) {
        seconds[i] = 0.0;
        CHECK(createCollective(bench,
                               (GPUCollectiveOpEXT)op,
                               (GPUCollectiveAlgorithmEXT)i,
                               size,
                               1u,
                               &collective));

        if (collective) {
          CHECK(checkCollective(bench, collective, (GPUCollectiveOpEXT)op, size));
          CHECK(measureCollective(bench, collective, size, &seconds[i]));
          GPUDestroyCollectiveEXT(collective);
        }

        printf(" %10.2f", seconds[i] * 1e6);
      }

      for (i = 0u; i < sizeof(kBeside) / sizeof(kBeside[0]); i++) {
        time = seconds[kBeside[i]];
        printf(" %8.3f %5.1f%%",
               time > 0.0 ? (double)size / time * 1e-9 : 0.0,
               linkShare(bench, (GPUCollectiveOpEXT)op, size, time) * 100.0);
      }

      printf(" %6.3f\n", seconds[0] > 0.0 ? seconds[GPU_COLLECTIVE_LIBRARY_EXT] / seconds[0] : 0.0);
      fflush(stdout);
    }
  }

  return true;
}

/* count dispatches on every device, of groups or (0) over all of the work's
 * memory. tell: the device's timeline, or its fence */
static bool
submitWork(Bench *bench, uint32_t work, uint32_t groups, uint32_t count, WorkEnd tell) {
  GPUQueueSemaphoreSignal signalInfo = {0};
  GPUQueueSubmitExInfo    info       = {0};
  GPUComputePassEncoder  *pass;
  GPUCommandBuffer       *command;
  BenchDevice            *device;
  uint64_t                threads;
  uint32_t                i;
  uint32_t                j;

  threads                 = bench->workSize / sizeof(float);
  threads                 = work == 0u && threads > kArithmeticMax ? kArithmeticMax : threads;
  groups                  = groups > 0u ? groups : (uint32_t)(threads / THREADS);
  info.chain.sType        = GPU_STRUCTURE_TYPE_QUEUE_SUBMIT_EX_INFO;
  info.chain.structSize   = sizeof(info);
  info.ppCommandBuffers   = &command;
  info.commandBufferCount = 1u;
  info.pSignals           = &signalInfo;
  info.signalCount        = tell == WORK_END_TIMELINE ? 1u : 0u;

  for (i = 0u; i < bench->deviceCount; i++) {
    device = &bench->devices[i];
    CHECK(GPUAcquireCommandBuffer(device->queues[0], "work", &command) == GPU_OK);
    CHECK(pass = GPUBeginComputePass(command, "work"));
    GPUBindComputePipeline(pass, device->pipelines[work]);
    GPUBindComputeGroup(pass, 0u, device->workGroup, 0u, NULL);

    for (j = 0u; j < count; j++) {
      GPUDispatch(pass, groups, 1u, 1u);
    }

    GPUEndComputePass(pass);

    if (tell == WORK_END_FENCE) {
      GPUResetFence(device->fence);
      info.fence = device->fence;
    } else if (tell == WORK_END_TIMELINE) {
      signalInfo.semaphore = device->timeline;
      signalInfo.value     = ++device->timelineValue;
    }

    CHECK(GPUQueueSubmitEx(device->queues[0], &info) == GPU_OK);
  }

  return true;
}

/* steps of work, each with a collective of what it made: in line, or on the
 * other queue while the next step goes on. outSeconds: a step's */
static bool
measureSteps(Bench            *bench,
             uint32_t          work,
             uint32_t          dispatches,
             GPUCollectiveEXT *collective,
             bool              beside,
             double           *outSeconds) {
  GPUCollectiveRankSubmitEXT submits[MAX_DEVICES] = {{0}};
  GPUQueueSemaphoreWait      waits[MAX_DEVICES]   = {{0}};
  double                     times[MAX_ROUNDS];
  double                     start;
  uint32_t                   round;
  uint32_t                   step;
  uint32_t                   i;

  for (i = 0u; i < bench->deviceCount; i++) {
    waits[i].semaphore   = bench->devices[i].timeline;
    waits[i].waitStages  = GPU_STAGE_COMPUTE;
    submits[i].pWaits    = &waits[i];
    submits[i].waitCount = 1u;
  }

  for (round = 0u; round < bench->rounds; round++) {
    start = bench_now();

    for (step = 0u; step < STEP_COUNT; step++) {
      CHECK(submitWork(bench, work, 0u, dispatches, beside ? WORK_END_TIMELINE : WORK_END_NONE));

      for (i = 0u; i < bench->deviceCount; i++) {
        waits[i].value = bench->devices[i].timelineValue;
      }

      if (collective)
        CHECK(GPUSubmitCollectiveEXT(collective, beside ? submits : NULL) == GPU_OK);
    }

    CHECK(waitAll(bench));
    times[round] = (bench_now() - start) / STEP_COUNT;
  }

  *outSeconds = bench_percentile(times, bench->rounds, 0.5);

  return true;
}

/* small kernels in a row, each with a collective after it, all on one queue.
 * they are given behind long work, so that the devices' time counts and not
 * the host's; false in outBehind: the host was still giving them when that
 * work ended. outHost: what it takes to give one of each */
static bool
measureChain(Bench            *bench,
             GPUCollectiveEXT *collective,
             uint32_t          gate,
             double           *outSeconds,
             double           *outHost,
             bool             *outBehind) {
  double   times[MAX_ROUNDS];
  double   hosts[MAX_ROUNDS];
  double   start;
  uint32_t round;
  uint32_t i;

  *outBehind = true;

  for (round = 0u; round < bench->rounds; round++) {
    start = bench_now();
    CHECK(submitWork(bench, 0u, 0u, gate, WORK_END_FENCE));

    for (i = 0u; i < CHAIN_COUNT; i++) {
      CHECK(submitWork(bench, 0u, 1u, 1u, WORK_END_NONE));

      if (collective)
        CHECK(GPUSubmitCollectiveEXT(collective, NULL) == GPU_OK);
    }

    for (i = 0u; i < bench->deviceCount; i++) {
      *outBehind = *outBehind && !GPUIsFenceSignaled(bench->devices[i].fence);
    }

    hosts[round] = (bench_now() - start) / CHAIN_COUNT;
    CHECK(waitAll(bench));
    times[round] = bench_now() - start;
  }

  *outSeconds = bench_percentile(times, bench->rounds, 0.5);
  *outHost    = bench_percentile(hosts, bench->rounds, 0.5);

  return true;
}

/* what a small all-reduce adds between the kernel that makes its values and
 * the one that takes the sum */
static bool
runLatency(Bench *bench) {
  GPUCollectiveEXT *collective;
  double            devices[LATENCY_COUNT];
  double            hosts[LATENCY_COUNT];
  double            alone;
  double            aloneHost;
  double            seconds;
  double            host;
  uint64_t          size;
  uint32_t          gate;
  uint32_t          i;
  bool              behind;

  printf("\n# latency ranks bytes, us that an all-reduce adds between two kernels on the devices, of:");

  for (i = 0u; i < LATENCY_COUNT; i++) {
    printf(" %s", kAlgorithmNames[kLatencyAlgorithms[i]]);
  }

  puts(". then the\n# host's time to give one, of the same. 0: it can't be done that way, -1: the host was too slow to "
       "tell");

  for (size = kFirstSize; size <= kLatencyMax && size <= bench->maxSize; size = nextSize(size)) {
    for (i = 0u; i < LATENCY_COUNT; i++) {
      devices[i] = 0.0;
      hosts[i]   = 0.0;
      CHECK(createCollective(bench, GPU_COLLECTIVE_ALL_REDUCE_EXT, kLatencyAlgorithms[i], size, 0u, &collective));

      if (!collective)
        continue;

      CHECK(checkCollective(bench, collective, GPU_COLLECTIVE_ALL_REDUCE_EXT, size));
      gate = 1u;

      do {
        CHECK(measureChain(bench, collective, gate, &seconds, &host, &behind));
      } while (!behind && (gate *= 2u) <= GATE_LIMIT);

      if (behind) {
        CHECK(measureChain(bench, NULL, gate, &alone, &aloneHost, &behind));
        devices[i] = (seconds - alone) / CHAIN_COUNT;
        hosts[i]   = host - aloneHost;
      } else {
        devices[i] = -1e-6;
        hosts[i]   = -1e-6;
      }

      GPUDestroyCollectiveEXT(collective);
    }

    printf("latency %2u %11llu", bench->rankCount, (unsigned long long)size);

    for (i = 0u; i < LATENCY_COUNT; i++) {
      printf(" %8.2f", devices[i] * 1e6);
    }

    for (i = 0u; i < LATENCY_COUNT; i++) {
      printf(" %8.2f", hosts[i] * 1e6);
    }

    printf("\n");
    fflush(stdout);
  }

  return true;
}

static bool
runOverlap(Bench *bench) {
  static const GPUCollectiveAlgorithmEXT kAlgorithms[] = {GPU_COLLECTIVE_AUTO_EXT, GPU_COLLECTIVE_LIBRARY_EXT};
  GPUCollectiveEXT                      *line;
  GPUCollectiveEXT                      *beside;
  double                                 alone;
  double                                 workAlone;
  double                                 lineTime;
  double                                 besideTime;
  uint64_t                               size;
  uint32_t                               dispatches;
  uint32_t                               work;
  uint32_t                               i;

  size = bench->maxSize < 256u * kMegabyte ? bench->maxSize : 256u * kMegabyte;
  printf("\n# overlap work algorithm, ms: collective work in-line beside, and the part of the collective's time that\n"
         "# is hidden beside work as long as it (all-reduce of %llu bytes, %d steps; 100: all but the last step's)\n",
         (unsigned long long)size,
         (int)STEP_COUNT);

  for (work = 0u; work < WORK_COUNT; work++) {
    for (i = 0u; i < sizeof(kAlgorithms) / sizeof(kAlgorithms[0]); i++) {
      CHECK(createCollective(bench, GPU_COLLECTIVE_ALL_REDUCE_EXT, kAlgorithms[i], size, 0u, &line));
      CHECK(createCollective(bench, GPU_COLLECTIVE_ALL_REDUCE_EXT, kAlgorithms[i], size, 1u, &beside));

      if (!line || !beside) {
        printf("overlap %-10s %-7s can't be done\n", kWorkNames[work], kAlgorithmNames[kAlgorithms[i]]);
        continue;
      }

      CHECK(checkCollective(bench, line, GPU_COLLECTIVE_ALL_REDUCE_EXT, size));
      CHECK(checkCollective(bench, beside, GPU_COLLECTIVE_ALL_REDUCE_EXT, size));
      CHECK(measureCollective(bench, beside, size, &alone));
      CHECK(measureSteps(bench, work, 4u, NULL, false, &workAlone));
      dispatches = (uint32_t)(alone / workAlone * 4.0 + 0.5);
      dispatches = dispatches > 0u ? dispatches : 1u;
      CHECK(measureSteps(bench, work, dispatches, NULL, false, &workAlone));
      CHECK(measureSteps(bench, work, dispatches, line, false, &lineTime));
      CHECK(measureSteps(bench, work, dispatches, beside, true, &besideTime));
      printf("overlap %-10s %-7s %8.3f %8.3f %8.3f %8.3f %6.1f%%\n",
             kWorkNames[work],
             kAlgorithmNames[kAlgorithms[i]],
             alone * 1e3,
             workAlone * 1e3,
             lineTime * 1e3,
             besideTime * 1e3,
             (lineTime - besideTime) * STEP_COUNT / (alone * (STEP_COUNT - 1)) * 100.0);
      fflush(stdout);
      GPUDestroyCollectiveEXT(line);
      GPUDestroyCollectiveEXT(beside);
    }
  }

  return true;
}

static bool
parseSize(const char *value, uint64_t unit, uint64_t *outSize) {
  uint32_t count;

  if (!bench_parseU32(value, 1u, &count))
    return false;

  *outSize = count * unit;

  return true;
}

static bool
parseArguments(Bench *bench, int argc, char **argv) {
  const char *option;
  const char *value;
  uint32_t    rate;
  int         i;

  bench->artifactPath = argc > 1 ? argv[1] : NULL;
  bench->maxSize      = 1024u * kMegabyte;
  bench->workSize     = 256u * kMegabyte;
  bench->roundSize    = 64u * kMegabyte;
  bench->rounds       = 5u;
  bench->copies       = true;
  bench->collectives  = true;
  bench->latency      = true;
  bench->overlap      = true;

  for (i = 2; i + 1 < argc; i += 2) {
    option = argv[i];
    value  = argv[i + 1];

    if (strcmp(option, "--devices") == 0 && bench_parseU32(value, 1u, &bench->deviceLimit))
      continue;

    if (strcmp(option, "--max-mb") == 0 && parseSize(value, kMegabyte, &bench->maxSize))
      continue;

    if (strcmp(option, "--work-mb") == 0 && parseSize(value, kMegabyte, &bench->workSize))
      continue;

    if (strcmp(option, "--chunk-kb") == 0 && parseSize(value, 1024u, &bench->chunkSize))
      continue;

    if (strcmp(option, "--round-mb") == 0 && parseSize(value, kMegabyte, &bench->roundSize))
      continue;

    if (strcmp(option, "--rounds") == 0 && bench_parseU32(value, 1u, &bench->rounds) && bench->rounds <= MAX_ROUNDS)
      continue;

    if (strcmp(option, "--rate") == 0 && bench_parseU32(value, 1u, &rate)) {
      bench->deviceRate = rate;
      continue;
    }

    if (strcmp(option, "--only") == 0) {
      bench->copies      = strcmp(value, "copies") == 0;
      bench->collectives = strcmp(value, "collectives") == 0;
      bench->latency     = strcmp(value, "latency") == 0;
      bench->overlap     = strcmp(value, "overlap") == 0;

      if (bench->copies || bench->collectives || bench->latency || bench->overlap)
        continue;
    }

    if (strcmp(option, "--world") == 0 && i + 3 < argc && bench_parseU32(argv[i + 2], 0u, &bench->firstRank)
        && bench_parseU32(argv[i + 3], 1u, &bench->rankCount)) {
      bench->worldPath   = value;
      bench->copies      = false;
      bench->collectives = true;
      bench->latency     = false;
      bench->overlap     = false;
      i                 += 2;
      continue;
    }

    return false;
  }

  return bench->artifactPath && i == argc;
}

int
main(int argc, char **argv) {
  Bench bench = {0};
  bool  ok;

  if (!parseArguments(&bench, argc, argv)) {
    usage();
    return 2;
  }

  ok = createBench(&bench) && ((!bench.copies && !bench.collectives) || measureDevices(&bench))
       && (!bench.copies || runCopies(&bench)) && (!bench.collectives || runCollectives(&bench))
       && (!bench.latency || runLatency(&bench)) && (!bench.overlap || runOverlap(&bench)) && waitAll(&bench);

  /* what failed may still be waiting for other ranks */
  if (!ok)
    return 1;

  destroyBench(&bench);

  return 0;
}
