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

/* the benchmark of a device group (benchmarks/device_group.c) over devices
 * whose links are known: its figures have to be theirs. its clock is the fake
 * driver's, so they are the same on every run */

#include "reduce.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
  DEVICE_COUNT  = 4,
  LINK_COUNT    = 6,
  SIZE_COUNT    = 9, /* from 128 bytes to 4 MB */
  LATENCY_COUNT = 8  /* to 1 MB */
};

static const double kWorkNanoseconds = 5000.0;

typedef struct Process {
  const char *artifact;
  const char *world;
  const char *firstRank;
  int         result;
} Process;

int
benchMain(int argc, char **argv);

static pthread_mutex_t waiting = PTHREAD_MUTEX_INITIALIZER;

/* its waits: streams are held, so that what it gives at once runs at once,
 * and move only while it waits */
GPUResult
benchWaitIdle(GPUQueue *queue) {
  GPUResult result;

  pthread_mutex_lock(&waiting);
  fakeCudaHold(false);
  result = GPUQueueWaitIdle(queue);
  fakeCudaHold(true);
  pthread_mutex_unlock(&waiting);

  return result;
}

static void
workDescribe(FakeCall *call) {
  uint64_t size;

  size              = (uint64_t)call->grid[0] * call->block[0] * sizeof(float);
  call->accessCount = 2u;
  call->accesses[0] = (FakeAccess){.address = *(const uint64_t *)call->params[0], .size = size};
  call->accesses[1] = (FakeAccess){.address = *(const uint64_t *)call->params[1], .size = size, .write = true};
  call->nanoseconds = kWorkNanoseconds;
}

static void
workRun(FakeCall *call) {
  (void)call;
}

static const FakeKernel workKernels[] = {
  {.name = "arithmetic", .describe = workDescribe, .run = workRun},
  {.name = "memory",     .describe = workDescribe, .run = workRun}
};

/* but for what a step costs whatever its size */
static bool
near(double value, double expected) {
  return value > expected * 0.97 && value < expected * 1.03;
}

/* what it printed */
static bool
checkFigures(const char *path, const FakeTopology *topology) {
  char     line[512];
  char     name[32];
  FILE    *file;
  double   times[9];
  double   reduced[SIZE_COUNT]; /* an all-reduce's times */
  double   ratio;
  double   part;
  double   rate; /* a device's, as it was measured */
  double   device;
  double   ideal;
  uint64_t size;
  uint32_t copies;
  uint32_t collectives;
  uint32_t overlaps;
  uint32_t latencies;
  uint32_t ranks;
  bool     ok;

  copies      = 0u;
  collectives = 0u;
  overlaps    = 0u;
  latencies   = 0u;
  rate        = 0.0;
  device      = topology->linkBytesPerNs * topology->switchLinks;
  ok          = (file = fopen(path, "r")) != NULL;
  memset(reduced, 0, sizeof(reduced));

  while (ok && fgets(line, sizeof(line), file)) {
    if (sscanf(line, "copy %*u %*u %lf %lf %lf %lf", &times[0], &times[1], &times[2], &times[3]) == 4) {
      copies++;
      ok = near(times[0], device) && near(times[1], device) && near(times[2], topology->linkBytesPerNs)
           && near(times[3], device);
    } else if (sscanf(line, "circle %lf", &times[0]) == 1 ) {
      ok = near(times[0], device);
    } else if (sscanf(line, "all %lf", &rate) == 1) {
      /* in pieces of a megabyte, whose starts count */
      ok = rate > device * 0.85 && rate < device * 1.01;
    } else if (sscanf(line, "overlap %*s %*s %lf %lf %lf %lf %lf", &times[0], &times[1], &times[2], &times[3], &ratio)
               == 5) {
      overlaps++;
      ok = near(times[2], times[0] + times[1]) && ratio > 80.0 && ratio < 102.0;
    } else if (sscanf(line,
                      "latency %u %llu %lf %lf %lf %lf %lf %lf",
                      &ranks,
                      (unsigned long long *)&size,
                      &times[0],
                      &times[1],
                      &times[2],
                      &times[3],
                      &times[4],
                      &times[5]) == 8) {
      /* the host's time isn't in it, as it is in a round of them. a small one is a kernel on each device, not steps
       * that wait for each other */
      ok = ranks == DEVICE_COUNT && latencies < LATENCY_COUNT && times[0] > 0.9 && times[2] > 1.0 && times[3] > 0.0
           && times[5] > 0.0 && times[0] < reduced[latencies] * 1.05
           && (size > 1u << 16 || times[0] < times[1] * 0.7);
      latencies++;
    } else if (sscanf(line,
                      "%31s %u %llu %lf %lf %lf %lf %lf %lf %lf%% %lf %lf%% %lf",
                      name,
                      &ranks,
                      (unsigned long long *)&size,
                      &times[0],
                      &times[1],
                      &times[2],
                      &times[3],
                      &times[4],
                      &times[5],
                      &times[6],
                      &times[7],
                      &times[8],
                      &ratio) == 13
               && strcmp(name, "pair") != 0) {
      if (collectives < SIZE_COUNT)
        reduced[collectives] = times[0];

      collectives++;
      part = strcmp(name, "broadcast") == 0 ? 1.0 : (double)(DEVICE_COUNT - 1) / DEVICE_COUNT;
      part = strcmp(name, "all-reduce") == 0 ? 2.0 * part : part;
      ok   = ranks == DEVICE_COUNT && times[0] > 0.0 && times[1] > 0.0 && times[2] > 0.0 && times[3] > 0.0
           && (times[4] > 0.0) == (strcmp(name, "all-reduce") == 0);

      /* by hand from the time, as far as the digits go */
      if (size > 1u << 16)
        ok = ok && near(times[5], (double)size / times[0] * 1e-3)
             && near(times[6], times[5] * part / rate * 100.0) && near(times[8], times[7] * part / rate * 100.0);

      /* each device sends every other one a block, all at once: that and a few microseconds of steps */
      if (strcmp(name, "all-gather") == 0 && size > 1u << 20) {
        ideal = (double)size / DEVICE_COUNT * (DEVICE_COUNT - 1) / device * 1e-3;
        ok    = ok && times[1] > ideal && times[1] < ideal + 5.0;
      }
    }
  }

  if (!ok)
    fprintf(stderr, "not what the links give: %s", file ? line : path);

  if (file)
    fclose(file);

  if (!ok || copies != DEVICE_COUNT * (DEVICE_COUNT - 1u) || collectives != 4u * SIZE_COUNT
      || latencies != LATENCY_COUNT || overlaps != 4u) {
    fprintf(stderr, "%u copies, %u collectives, %u latencies, %u overlaps\n", copies, collectives, latencies, overlaps);
    return false;
  }

  return true;
}

static int
run(const char *artifact, const char *part, const char *megabytes) {
  const char *arguments[] = {
    "bench", artifact, "--only", part, "--max-mb", megabytes, "--work-mb", "1", "--round-mb", "16", "--rounds", "1"
  };

  return benchMain((int)(sizeof(arguments) / sizeof(arguments[0])), (char **)arguments);
}

static void*
processThread(void *context) {
  Process    *process;
  const char *arguments[] = {
    "bench", NULL, "--max-mb", "1", "--round-mb", "1", "--rounds", "1", "--world", NULL, NULL, "8"
  };

  process         = context;
  arguments[1]    = process->artifact;
  arguments[9]    = process->world;
  arguments[10]   = process->firstRank;
  process->result = benchMain((int)(sizeof(arguments) / sizeof(arguments[0])), (char **)arguments);

  return NULL;
}

int
main(int argc, char **argv) {
  char         path[64];
  char         world[80];
  Process      processes[2] = {{.firstRank = "0"}, {.firstRank = "4"}};
  FakeTopology topology;
  pthread_t    threads[2];
  uint32_t     i;
  int          descriptor;
  int          result;

  strcpy(path, "/tmp/gpu-group-bench.XXXXXX");

  if (argc < 2 || (descriptor = mkstemp(path)) < 0)
    return 1;

  close(descriptor);
  snprintf(world, sizeof(world), "%s.world", path);
  fakeTopologySwitch(&topology, DEVICE_COUNT, LINK_COUNT);
  fakeCudaSetTopology(&topology);

  for (i = 0u; i < sizeof(reduceKernels) / sizeof(reduceKernels[0]); i++) {
    fakeCudaAddKernel(&reduceKernels[i]);
  }

  fakeCudaAddKernel(&workKernels[0]);
  fakeCudaAddKernel(&workKernels[1]);

  fakeCudaHold(true);

  if (!freopen(path, "w", stdout))
    return 1;

  result = run(argv[1], "copies", "16");
  result = result == 0 ? run(argv[1], "collectives", "4") : result;
  result = result == 0 ? run(argv[1], "latency", "4") : result;
  result = result == 0 ? run(argv[1], "overlap", "4") : result;
  fflush(stdout);

  if (result == 0 && !checkFigures(path, &topology))
    result = 1;

  /* two processes of four ranks each */
  for (i = 0u; i < 2u && result == 0; i++) {
    processes[i].artifact = argv[1];
    processes[i].world    = world;

    if (pthread_create(&threads[i], NULL, processThread, &processes[i]) != 0)
      return 1;
  }

  for (i = 0u; i < 2u && result == 0; i++) {
    pthread_join(threads[i], NULL);
  }

  fakeCudaClearOps();
  remove(world);

  if (getenv("GPU_BENCH_KEEP"))
    fprintf(stderr, "%s\n", path);
  else
    remove(path);

  if (result != 0 || processes[0].result != 0 || processes[1].result != 0 || fakeCudaErrors() != 0u
      || fakeCudaLive() != 0u) {
    fprintf(stderr,
            "bench %d, processes %d %d, %u rules broken, %u left\n",
            result,
            processes[0].result,
            processes[1].result,
            fakeCudaErrors(),
            fakeCudaLive());
    return 1;
  }

  return 0;
}
