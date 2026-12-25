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

#include "fake_cuda.h"
#include "../../src/backend/cuda/driver.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <time.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FAKE_API __attribute__((visibility("default")))

enum {
  FAKE_MAX_STREAMS    = 1024,
  FAKE_MAX_FLOWS      = FAKE_MAX_ACCESSES,
  FAKE_MAX_KERNELS    = 64,
  FAKE_MAX_CHANNELS   = 32,
  FAKE_PATIENCE_MS    = 2000, /* for a word of the host's that a kernel looks at */
  FAKE_CONTEXT_STACK  = 16,
  FAKE_ERROR_NOT_INIT = 3,
  FAKE_INVALID_DEVICE = 101,
  FAKE_INVALID_HANDLE = 400,
  FAKE_NOT_FOUND      = CUDA_ERROR_NOT_FOUND,
  FAKE_NOT_READY      = 600,
  FAKE_TOO_MANY_PEERS = 711,
  FAKE_NOT_SUPPORTED  = 801,
  FAKE_MAX_CLUSTER    = 8, /* blocks */
  FAKE_MAX_LEVELS     = 16
};

/* directed pairs, then each device's way out of and into its switch, the bus,
 * and its own memory */
enum {
  FAKE_PAIRS      = FAKE_MAX_DEVICES * FAKE_MAX_DEVICES,
  FAKE_SWITCH_OUT = FAKE_PAIRS,
  FAKE_SWITCH_IN  = FAKE_SWITCH_OUT + FAKE_MAX_DEVICES,
  FAKE_BUS_OUT    = FAKE_SWITCH_IN + FAKE_MAX_DEVICES,
  FAKE_BUS_IN     = FAKE_BUS_OUT + FAKE_MAX_DEVICES,
  FAKE_MEMORY     = FAKE_BUS_IN + FAKE_MAX_DEVICES,
  FAKE_RESOURCES  = FAKE_MEMORY + FAKE_MAX_DEVICES
};

static const double kMemoryBytesPerNs = 2000.0;
static const double kCopyNs           = 1000.0;
static const double kCallNs           = 300.0;

/* the first 16 bits of a texture or surface object */
static const uint64_t kObjectTag = 0x7e5fu;

typedef struct CUctx_st {
  int      device;
  uint32_t retained;
  uint64_t peers; /* devices whose memory it reaches */
} FakeContext;

typedef struct FakeStreamOp FakeStreamOp;

typedef struct CUstream_st {
  FakeContext  *context;
  FakeStreamOp *last; /* of the batch */
  uint32_t     *clock;
  uint32_t      index;
  int           priority;
} FakeStream;

typedef struct CUevent_st {
  FakeContext  *context;
  FakeStreamOp *op; /* its last record in the batch, or NULL: done, or none yet */
} FakeEvent;

typedef struct FakeAllocation {
  struct FakeAllocation *next;
  uint8_t               *base;
  size_t                 size;
  int                    device;
  bool                   portable;
} FakeAllocation;

/* of a texture or a surface: its handle says that it is one */
typedef struct FakeObject {
  struct FakeObject *next;
  uint64_t           handle;
  uint64_t           address; /* its array's memory */
  uint64_t           size;
} FakeObject;

/* a level of a mipmapped one, or all there is */
typedef struct CUarray_st {
  uint8_t *base;
  size_t   rowBytes;
  size_t   height;
  size_t   depth; /* or layers */
} FakeArray;

typedef struct CUmipmappedArray_st {
  FakeArray levels[FAKE_MAX_LEVELS];
  uint32_t  count;
} FakeMipmap;

typedef struct FakeEntry {
  struct FakeEntry *next;
  char             *text;
  char              name[128];
  uint32_t          paramSizes[FAKE_MAX_PARAMS];
  uint32_t          paramAligns[FAKE_MAX_PARAMS];
  uint32_t          paramCount;
  uint32_t          cluster[3];
} FakeEntry;

/* an initialized array of 32-bit words */
typedef struct FakeGlobal {
  struct FakeGlobal *next;
  char               name[128];
  uint32_t          *words; /* in the device's memory */
  uint32_t           count;
} FakeGlobal;

typedef struct CUmod_st {
  FakeEntry  *entries;
  FakeGlobal *globals;
} FakeModule;

typedef struct FakeFlow {
  double   remaining;
  double   rate;
  uint32_t resources[2];
  uint32_t resourceCount;
} FakeFlow;

struct FakeStreamOp {
  FakeStreamOp     *next;
  FakeStreamOp     *previous; /* on its stream */
  FakeStreamOp     *after;    /* a wait's record */
  FakeStreamOp     *behind;   /* what is before it on the queue its stream shares */
  FakeStream       *stream;
  const FakeKernel *kernel;
  void (*work)(void *context); /* another library's */
  void             *workContext;
  CUDA_MEMCPY3D    *region; /* a copy's to an array */
  FakeAllocation   *freed;
  void             *paramData;
  uint32_t         *clock; /* what came before it, by stream */
  FakeCall          call;
  FakeFlow          flows[FAKE_MAX_FLOWS];
  double            submitted;
  double            minEnd;
  uint32_t          flowCount;
  uint32_t          logIndex;
  uint32_t          streamIndex;
  uint32_t          fill;
  bool              started;
  bool              sent;
  bool              ready;
  bool              done;
};

typedef struct FakeTouch {
  uint64_t begin;
  uint64_t end;
  uint32_t stream;
  uint32_t clock;
  bool     write;
  bool     shared;
} FakeTouch;

static struct {
  FakeTopology    topology;
  FakeContext     contexts[FAKE_MAX_DEVICES];
  FakeKernel      kernels[FAKE_MAX_KERNELS];
  uint32_t        streamClocks[FAKE_MAX_STREAMS];
  bool            streamUsed[FAKE_MAX_STREAMS];
  double          capacity[FAKE_RESOURCES];
  uint32_t        copying[FAKE_MAX_DEVICES];
  FakeAllocation *allocations;
  FakeObject     *objects;
  FakeStreamOp   *head;
  FakeStreamOp   *tail;
  FakeStreamOp   *first;   /* the first not done yet */
  FakeStreamOp   *channels[FAKE_MAX_DEVICES][FAKE_MAX_CHANNELS]; /* the last on each */
  FakeStreamOp  **running;
  FakeEvent     **events;
  FakeOp         *log;
  FakeTouch      *touches;
  FakeMipmap      lastArray;
  double          now;     /* the devices' */
  double          hostNow; /* the thread's that gives them work */
  pthread_mutex_t lock;
  pthread_cond_t  done;
  void          (*between)(void *context);
  void           *betweenContext;
  char           *loaded; /* the last module's text */
  uint32_t        failLaunch; /* 0: none, 1: the next */
  uint32_t        kernelCount;
  uint32_t        runningCount;
  uint32_t        runningCapacity;
  uint32_t        eventCount;
  uint32_t        eventCapacity;
  uint32_t        logCount;
  uint32_t        logCapacity;
  uint32_t        touchCount;
  uint32_t        touchCapacity;
  uint32_t        errors;
  uint32_t        slowCalls;
  uint32_t        streamWaits;
  uint32_t        pinnedLeft;
  const char     *table; /* NULL: none */
  uint32_t        tableWord;
  uint32_t        tableValue;
  uint32_t        live;
  uint32_t        frees;
  uint32_t        meeting; /* streams still to come before those made return */
  uint64_t        objectCount; /* ever */
  uint64_t        memoryUsed[FAKE_MAX_DEVICES];
  uint64_t        memoryLimits[FAKE_MAX_DEVICES]; /* 0: none */
  bool            initialized;
  bool            failCopy;
  bool            failFree;
  bool            hold;
  bool            rankLost;
} fake = {.lock = PTHREAD_MUTEX_INITIALIZER, .done = PTHREAD_COND_INITIALIZER, .pinnedLeft = UINT32_MAX};

static __thread FakeContext *contextStack[FAKE_CONTEXT_STACK];
static __thread uint32_t     contextDepth;

static void
fakeError(const char *format, ...) {
  va_list args;

  if (fake.errors++ > 0u)
    return;

  fputs("fake CUDA: ", stderr);
  va_start(args, format);
  vfprintf(stderr, format, args);
  va_end(args);
  fputc('\n', stderr);
}

static FakeContext*
fakeCurrent(void) {
  return contextDepth > 0u ? contextStack[contextDepth - 1u] : NULL;
}

/* topology */

FAKE_API
void
fakeTopologySwitch(FakeTopology *topology, uint32_t deviceCount, uint32_t switchLinks) {
  uint32_t i;
  uint32_t j;

  memset(topology, 0, sizeof(*topology));
  topology->deviceCount    = deviceCount;
  topology->switchLinks    = switchLinks;
  topology->linkBytesPerNs = 25.0;
  topology->busBytesPerNs  = 50.0;

  for (i = 0u; i < deviceCount; i++) {
    for (j = 0u; j < deviceCount; j++) {
      topology->peer[i][j]     = i != j;
      topology->distance[i][j] = 40u;
    }
  }
}

FAKE_API
void
fakeTopologyBus(FakeTopology *topology, uint32_t deviceCount, bool peers) {
  uint32_t i;
  uint32_t j;

  fakeTopologySwitch(topology, deviceCount, 0u);

  for (i = 0u; i < deviceCount; i++) {
    for (j = 0u; j < deviceCount; j++) {
      topology->peer[i][j]     = peers && i != j;
      topology->distance[i][j] = 10u;
    }
  }
}

FAKE_API
const FakeTopology*
fakeCudaTopology(void) {
  return &fake.topology;
}

FAKE_API
void
fakeCudaSetTopology(const FakeTopology *topology) {
  uint32_t i;
  uint32_t j;

  pthread_mutex_lock(&fake.lock);
  fake.topology = *topology;

  if (fake.topology.copyEngines == 0u)
    fake.topology.copyEngines = 4u;

  if (fake.topology.computeMajor == 0)
    fake.topology.computeMajor = 9;

  if (fake.topology.maxCluster == 0u)
    fake.topology.maxCluster = FAKE_MAX_CLUSTER;

  for (i = 0u; i < FAKE_MAX_DEVICES; i++) {
    fake.contexts[i].device            = (int)i;
    fake.contexts[i].peers             = 0u;
    fake.capacity[FAKE_SWITCH_OUT + i] = topology->switchLinks * topology->linkBytesPerNs;
    fake.capacity[FAKE_SWITCH_IN + i]  = topology->switchLinks * topology->linkBytesPerNs;
    fake.capacity[FAKE_BUS_OUT + i]    = topology->busBytesPerNs;
    fake.capacity[FAKE_BUS_IN + i]     = topology->busBytesPerNs;
    fake.capacity[FAKE_MEMORY + i]     = kMemoryBytesPerNs;

    for (j = 0u; j < FAKE_MAX_DEVICES; j++) {
      fake.capacity[i * FAKE_MAX_DEVICES + j] = topology->links[i][j] * topology->linkBytesPerNs;
    }
  }

  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
void
fakeCudaAddKernel(const FakeKernel *kernel) {
  if (fake.kernelCount < FAKE_MAX_KERNELS)
    fake.kernels[fake.kernelCount++] = *kernel;
}

/* memory */

static FakeAllocation*
fakeFind(uint64_t address, uint64_t size) {
  FakeAllocation *allocation;
  uint64_t        base;

  for (allocation = fake.allocations; allocation; allocation = allocation->next) {
    base = (uint64_t)(uintptr_t)allocation->base;

    if (address >= base && address - base <= allocation->size && size <= allocation->size - (address - base))
      return allocation;
  }

  return NULL;
}

static bool
fakeReaches(const FakeContext *context, const FakeAllocation *allocation) {
  if (allocation->device == FAKE_HOST)
    return true;

  return allocation->device == context->device || (context->peers >> allocation->device & 1u) != 0u;
}

/* false: the device has no room for it */
static bool
fakeTakeMemory(size_t size, int device) {
  bool taken;

  if (device == FAKE_HOST)
    return true;

  pthread_mutex_lock(&fake.lock);
  taken = fake.memoryLimits[device] == 0u || fake.memoryUsed[device] + size <= fake.memoryLimits[device];

  if (taken)
    fake.memoryUsed[device] += size;

  pthread_mutex_unlock(&fake.lock);

  return taken;
}

static void*
fakeAllocate(size_t size, int device, bool portable) {
  FakeAllocation *allocation;
  size_t          i;

  if (!fakeTakeMemory(size, device))
    return NULL;

  if (!(allocation = calloc(1, sizeof(*allocation))) || posix_memalign((void **)&allocation->base, 4096u, size) != 0) {
    free(allocation);
    return NULL;
  }

  memset(allocation->base, 0xcd, size);

  /* what was there before can look like anything: like the first of a count, too */
  for (i = 12u; i + sizeof(uint32_t) <= size; i += 16u) {
    memcpy(allocation->base + i, &(uint32_t){1u}, sizeof(uint32_t));
  }

  allocation->size     = size;
  allocation->device   = device;
  allocation->portable = portable;

  pthread_mutex_lock(&fake.lock);
  allocation->next = fake.allocations;
  fake.allocations = allocation;
  fake.live++;
  fake.slowCalls++;
  pthread_mutex_unlock(&fake.lock);

  return allocation->base;
}

static void
fakeRunFor(const FakeStream *stream, const FakeEvent *event);
static void
fakeRunLocked(void);

/* locked: something given and not done touches the memory */
static bool
fakeInUse(const FakeAllocation *allocation) {
  const FakeStreamOp *op;
  uint64_t            begin;
  uint32_t            i;

  begin = (uint64_t)(uintptr_t)allocation->base;

  for (op = fake.head; op; op = op->next) {
    for (i = 0u; !op->done && i < op->call.accessCount; i++) {
      if (op->call.accesses[i].address < begin + allocation->size
          && begin < op->call.accesses[i].address + op->call.accesses[i].size)
        return true;
    }
  }

  return false;
}

/* locked: it was taken from the list already */
static void
fakeGiveBack(FakeAllocation *allocation) {
  if (allocation->device != FAKE_HOST)
    fake.memoryUsed[allocation->device] -= allocation->size;

  fake.live--;
  free(allocation->base);
  free(allocation);
}

/* waits: for all there is, as the free of the device's memory may */
static CUresult
fakeFree(const void *base, bool waits) {
  FakeAllocation **link;
  FakeAllocation  *allocation;

  pthread_mutex_lock(&fake.lock);

  if (waits) {
    fake.frees++;
    fakeRunLocked();
  }

  fake.slowCalls++;

  for (link = &fake.allocations; (allocation = *link); link = &allocation->next) {
    if (allocation->base == base) {
      if (fakeInUse(allocation)) {
        fakeError("freed %s that is still in use", allocation->device == FAKE_HOST ? "host memory" : "a texture");
        fakeRunLocked();
      }

      *link = allocation->next;
      fakeGiveBack(allocation);
      pthread_mutex_unlock(&fake.lock);
      return CUDA_SUCCESS;
    }
  }

  fakeError("freed memory it never gave");
  pthread_mutex_unlock(&fake.lock);

  return CUDA_ERROR_INVALID_VALUE;
}

/* virtual time */

static void
fakeAddFlow(FakeStreamOp *op, int src, int dst, uint64_t bytes) {
  const FakeTopology *topology;
  FakeFlow           *flow;

  if (bytes == 0u || op->flowCount == FAKE_MAX_FLOWS)
    return;

  topology        = &fake.topology;
  flow            = &op->flows[op->flowCount++];
  flow->remaining = (double)bytes;

  if (src == dst) {
    flow->resourceCount = src == FAKE_HOST ? 0u : 1u;
    flow->resources[0]  = src == FAKE_HOST ? 0u : FAKE_MEMORY + (uint32_t)src;
  } else if (src == FAKE_HOST || dst == FAKE_HOST) {
    flow->resourceCount = 1u;
    flow->resources[0]  = src == FAKE_HOST ? FAKE_BUS_IN + (uint32_t)dst : FAKE_BUS_OUT + (uint32_t)src;
  } else if (topology->links[src][dst] > 0u) {
    flow->resourceCount = 1u;
    flow->resources[0]  = (uint32_t)(src * FAKE_MAX_DEVICES + dst);
  } else {
    flow->resourceCount = 2u;
    flow->resources[0]  = (topology->switchLinks > 0u ? FAKE_SWITCH_OUT : FAKE_BUS_OUT) + (uint32_t)src;
    flow->resources[1]  = (topology->switchLinks > 0u ? FAKE_SWITCH_IN : FAKE_BUS_IN) + (uint32_t)dst;
  }
}

/* a fair share for every flow in flight: the tightest link first */
static void
fakeShareLinks(void) {
  double        left[FAKE_RESOURCES];
  uint32_t      users[FAKE_RESOURCES];
  FakeStreamOp *op;
  FakeFlow     *flow;
  double        share;
  uint32_t      i;
  uint32_t      o;
  uint32_t      r;
  uint32_t      tightest;

  memcpy(left, fake.capacity, sizeof(left));
  memset(users, 0, sizeof(users));

  for (o = 0u; o < fake.runningCount; o++) {
    op = fake.running[o];

    for (i = 0u; i < op->flowCount; i++) {
      flow       = &op->flows[i];
      flow->rate = flow->remaining > 0.0 ? -1.0 : 0.0;

      if (flow->rate < 0.0 && flow->resourceCount == 0u)
        flow->rate = kMemoryBytesPerNs;

      for (r = 0u; flow->rate < 0.0 && r < flow->resourceCount; r++) {
        users[flow->resources[r]]++;
      }
    }
  }

  for (;;) {
    share    = INFINITY;
    tightest = FAKE_RESOURCES;

    for (r = 0u; r < FAKE_RESOURCES; r++) {
      if (users[r] > 0u && left[r] / users[r] < share) {
        share    = left[r] / users[r];
        tightest = r;
      }
    }

    if (tightest == FAKE_RESOURCES)
      return;

    for (o = 0u; o < fake.runningCount; o++) {
      op = fake.running[o];

      for (i = 0u; i < op->flowCount; i++) {
        flow = &op->flows[i];

        if (flow->rate >= 0.0
            || (flow->resources[0] != tightest && (flow->resourceCount < 2u || flow->resources[1] != tightest))) {
          continue;
        }

        flow->rate = share;

        for (r = 0u; r < flow->resourceCount; r++) {
          left[flow->resources[r]] -= share;
          users[flow->resources[r]]--;
        }
      }
    }
  }
}

static bool
fakeFlowing(const FakeStreamOp *op) {
  uint32_t i;

  for (i = 0u; i < op->flowCount; i++) {
    if (op->flows[i].remaining > 0.0)
      return true;
  }

  return false;
}

static void
fakeStartOp(FakeStreamOp *op) {
  op->started                  = true;
  op->minEnd                   = fake.now + op->call.nanoseconds;
  fake.log[op->logIndex].start = fake.now;

  if (fake.log[op->logIndex].kind == FAKE_OP_COPY)
    fake.copying[op->stream->context->device]++;

  if (fake.runningCount == fake.runningCapacity) {
    fake.runningCapacity = fake.runningCapacity ? fake.runningCapacity * 2u : 64u;
    fake.running         = realloc(fake.running, fake.runningCapacity * sizeof(*fake.running));
  }

  fake.running[fake.runningCount++] = op;
}

static void
fakeMoveRegion(const CUDA_MEMCPY3D *region) {
  const FakeArray *array;
  const uint8_t   *src;
  size_t           z;
  size_t           y;

  array = region->dstArray;
  src   = region->srcMemoryType == CU_MEMORYTYPE_HOST ? region->srcHost
                                                      : (const uint8_t *)(uintptr_t)region->srcDevice;

  for (z = 0u; z < region->Depth; z++) {
    for (y = 0u; y < region->Height; y++) {
      memcpy(array->base + ((region->dstZ + z) * array->height + region->dstY + y) * array->rowBytes
                 + region->dstXInBytes,
             src + (z * region->srcHeight + y) * region->srcPitch,
             region->WidthInBytes);
    }
  }
}

static void
fakeFinishOp(uint32_t index) {
  FakeStreamOp *op;
  uint64_t      i;

  op                         = fake.running[index];
  fake.running[index]        = fake.running[--fake.runningCount];
  op->done                   = true;
  fake.log[op->logIndex].end = fake.now;

  if (fake.log[op->logIndex].kind == FAKE_OP_COPY) {
    fake.copying[op->stream->context->device]--;

    if (op->region) {
      fakeMoveRegion(op->region);
    } else {
      memcpy((void *)(uintptr_t)op->call.accesses[1].address,
             (const void *)(uintptr_t)op->call.accesses[0].address,
             op->call.accesses[0].size);
    }
  } else if (fake.log[op->logIndex].kind == FAKE_OP_FILL) {
    for (i = 0u; i < op->call.accesses[0].size; i += sizeof(op->fill)) {
      memcpy((void *)(uintptr_t)(op->call.accesses[0].address + i), &op->fill, sizeof(op->fill));
    }
  } else if (op->freed) {
    fakeGiveBack(op->freed);
  } else if (op->kernel) {
    op->kernel->run(&op->call);
  } else if (op->work) {
    op->work(op->workContext);
  }
}

/* starts and ends everything that can at this moment */
static void
fakeSettle(void) {
  FakeStreamOp *op;
  uint32_t      i;
  bool          moved;

  do {
    moved = false;

    while (fake.first && fake.first->done) {
      fake.first = fake.first->next;
    }

    for (op = fake.first; op && op->submitted <= fake.now; op = op->next) {
      if (op->started || (op->previous && !op->previous->done) || (op->after && !op->after->done)
          || (op->behind && !op->behind->done)
          || (fake.log[op->logIndex].kind == FAKE_OP_COPY
              && fake.copying[op->stream->context->device] == fake.topology.copyEngines)) {
        continue;
      }

      fakeStartOp(op);
      moved = true;
    }

    for (i = 0u; i < fake.runningCount;) {
      op = fake.running[i];

      if (op->minEnd > fake.now || fakeFlowing(op)) {
        i++;
        continue;
      }

      if (op->kernel && op->kernel->send && !op->sent) {
        if (!op->kernel->send(&op->call))
          fakeError("%s on stream %u sends on top of what isn't taken yet", op->kernel->name, op->streamIndex);

        op->sent = true;
        moved    = true;
      }

      if (op->kernel && op->kernel->ready && !op->ready) {
        if ((op->ready = op->kernel->ready(&op->call))) {
          op->minEnd = fake.now + op->call.taking;
          moved      = true;
        }

        i++;
        continue;
      }

      fakeFinishOp(i);
      moved = true;
    }
  } while (moved);
}

/* to the next moment something changes; false: nothing is left to */
static bool
fakeAdvance(void) {
  FakeStreamOp *op;
  double        next;
  double        end;
  double        step;
  uint32_t      i;
  uint32_t      o;

  next = INFINITY;
  fakeShareLinks();

  for (op = fake.first; op && op->submitted <= fake.now; op = op->next) {}

  if (op)
    next = op->submitted;

  for (o = 0u; o < fake.runningCount; o++) {
    op = fake.running[o];

    if (op->minEnd > fake.now && op->minEnd < next)
      next = op->minEnd;

    for (i = 0u; i < op->flowCount; i++) {
      if (op->flows[i].remaining > 0.0) {
        end  = fake.now + op->flows[i].remaining / op->flows[i].rate;
        next = end < next ? end : next;
      }
    }
  }

  if (next == INFINITY)
    return false;

  step = next - fake.now;

  for (o = 0u; o < fake.runningCount; o++) {
    op = fake.running[o];

    for (i = 0u; i < op->flowCount; i++) {
      op->flows[i].remaining -= op->flows[i].rate * step;

      if (op->flows[i].remaining < 1e-3)
        op->flows[i].remaining = 0.0;
    }
  }

  fake.now = next;

  return true;
}

/* locked: everything there is, as far as it gets. false: some of it stays */
static bool
fakeRunSome(void) {
  FakeStreamOp *op;

  fake.first = fake.head;

  do {
    fakeSettle();
  } while (fakeAdvance());

  for (op = fake.head; op && op->done; op = op->next) {}

  return !op;
}

/* locked: what comes after was given by a host that saw all of this done */
static void
fakeForget(void) {
  FakeStreamOp *op;
  FakeStreamOp *next;
  uint32_t      i;

  for (i = 0u; i < fake.eventCount; i++) {
    fake.events[i]->op = NULL;
  }

  for (op = fake.head; op; op = next) {
    next = op->next;

    if (!op->done) {
      fakeError(op->started ? "%s on stream %u waits for what never comes" : "%s on stream %u never starts",
                op->kernel ? op->kernel->name : "a step",
                op->streamIndex);
    }

    if (op->stream)
      op->stream->last = NULL;

    free(op->region);
    free(op->paramData);
    free(op->clock);
    free(op);
  }

  fake.head         = NULL;
  fake.tail         = NULL;
  fake.runningCount = 0u;
  fake.touchCount   = 0u;
  memset(fake.channels, 0, sizeof(fake.channels));
  memset(fake.copying, 0, sizeof(fake.copying));
  pthread_cond_broadcast(&fake.done);
}

/* locked: a millisecond for others, or less when something was done */
static void
fakeWaitMoment(void) {
  struct timespec until;

  clock_gettime(CLOCK_REALTIME, &until);
  until.tv_nsec += 1000000;

  if (until.tv_nsec >= 1000000000) {
    until.tv_nsec -= 1000000000;
    until.tv_sec++;
  }

  (void)pthread_cond_timedwait(&fake.done, &fake.lock, &until);
}

/* a wait returns early for others' work too: what is left of the patience is
 * the clock's to say, not the count of waits */
static uint64_t
fakePatienceEnd(void) {
  struct timespec now;

  clock_gettime(CLOCK_MONOTONIC, &now);

  return (uint64_t)now.tv_sec * 1000u + (uint64_t)now.tv_nsec / 1000000u + FAKE_PATIENCE_MS;
}

static bool
fakeImpatient(uint64_t end) {
  return fakePatienceEnd() >= end + FAKE_PATIENCE_MS;
}

/* locked: until what stream or event was given is done, or with both NULL
 * everything. what doesn't end gets some time for the host to end it, and is
 * an error then */
static void
fakeRunFor(const FakeStream *stream, const FakeEvent *event) {
  uint64_t end;

  end = fakePatienceEnd();

  while (fake.head) {
    if (fakeRunSome() || fakeImpatient(end)) {
      fakeForget();
      return;
    }

    if ((stream && (!stream->last || stream->last->done)) || (event && (!event->op || event->op->done)))
      return;

    fakeWaitMoment();
  }
}

static void
fakeRunLocked(void) {
  fakeRunFor(NULL, NULL);
}

FAKE_API
void
fakeCudaRun(void) {
  pthread_mutex_lock(&fake.lock);
  fakeRunLocked();
  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
double
fakeCudaSeconds(void) {
  double seconds;

  pthread_mutex_lock(&fake.lock);
  fakeRunLocked();
  seconds = fake.now * 1e-9;
  pthread_mutex_unlock(&fake.lock);

  return seconds;
}

FAKE_API
void
fakeCudaHold(bool hold) {
  pthread_mutex_lock(&fake.lock);
  fake.hold = hold;

  if (!hold)
    fakeRunLocked();

  pthread_cond_broadcast(&fake.done);
  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
const FakeOp*
fakeCudaOps(uint32_t *outCount) {
  *outCount = fake.logCount;
  return fake.log;
}

FAKE_API
void
fakeCudaClearOps(void) {
  pthread_mutex_lock(&fake.lock);
  fakeRunLocked();
  fake.logCount    = 0u;
  fake.slowCalls   = 0u;
  fake.streamWaits = 0u;
  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
uint32_t
fakeCudaErrors(void) {
  return fake.errors;
}

FAKE_API
void
fakeCudaSetTableWord(const char *prefix, uint32_t word, uint32_t value) {
  fake.table      = prefix;
  fake.tableWord  = word;
  fake.tableValue = value;
}

FAKE_API
uint32_t
fakeCudaSlowCalls(void) {
  return fake.slowCalls;
}

FAKE_API
uint32_t
fakeCudaStreamWaits(void) {
  uint32_t count;

  pthread_mutex_lock(&fake.lock);
  count = fake.streamWaits;
  pthread_mutex_unlock(&fake.lock);

  return count;
}

FAKE_API
double
fakeCudaHostTime(void) {
  double time;

  pthread_mutex_lock(&fake.lock);
  time = fake.hostNow > fake.now ? fake.hostNow : fake.now;
  pthread_mutex_unlock(&fake.lock);

  return time;
}

FAKE_API
void
fakeCudaLimitPinned(uint32_t count) {
  pthread_mutex_lock(&fake.lock);
  fake.pinnedLeft = count;
  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
const uint8_t*
fakeCudaArrayData(uint32_t level, uint64_t *outBytes) {
  const FakeArray *array;

  array     = &fake.lastArray.levels[level];
  *outBytes = (uint64_t)array->rowBytes * array->height * array->depth;

  return array->base;
}

FAKE_API
uint32_t
fakeCudaLive(void) {
  uint32_t count;

  pthread_mutex_lock(&fake.lock);
  count = fake.live;
  pthread_mutex_unlock(&fake.lock);

  return count;
}

/* order: an access and an earlier one to the same bytes, one of them a write,
 * need a path of streams and events between them */
static void
fakeTouch(FakeStreamOp *op, const FakeAccess *access) {
  FakeTouch *touch;
  uint64_t   begin;
  uint64_t   end;
  uint32_t   i;

  begin = access->address;
  end   = begin + access->size;

  for (i = 0u; i < fake.touchCount; i++) {
    touch = &fake.touches[i];

    if (touch->begin < end && begin < touch->end && (touch->write || access->write)
        && !(touch->shared && access->shared) && touch->stream != op->streamIndex
        && op->clock[touch->stream] < touch->clock) {
      fakeError("%s of %llu bytes on stream %u races a %s on stream %u",
                access->write ? "a write" : "a read",
                (unsigned long long)access->size,
                op->streamIndex,
                touch->write ? "write" : "read",
                touch->stream);
      return;
    }
  }

  if (fake.touchCount == fake.touchCapacity) {
    fake.touchCapacity = fake.touchCapacity ? fake.touchCapacity * 2u : 1024u;
    fake.touches       = realloc(fake.touches, fake.touchCapacity * sizeof(*fake.touches));
  }

  touch         = &fake.touches[fake.touchCount++];
  touch->begin  = begin;
  touch->end    = end;
  touch->stream = op->streamIndex;
  touch->clock  = op->clock[op->streamIndex];
  touch->write  = access->write;
  touch->shared = access->shared;
}

/* locked. after: a wait's record */
static FakeStreamOp*
fakeGive(FakeStream *stream, FakeOpKind kind, FakeStreamOp *after) {
  FakeStreamOp **channel;
  FakeStreamOp  *op;
  FakeOp        *log;
  uint32_t       i;

  op        = calloc(1, sizeof(*op));
  op->clock = malloc(FAKE_MAX_STREAMS * sizeof(*op->clock));

  if (stream->last) {
    memcpy(op->clock, stream->last->clock, FAKE_MAX_STREAMS * sizeof(*op->clock));
  } else {
    memset(op->clock, 0, FAKE_MAX_STREAMS * sizeof(*op->clock));
  }

  for (i = 0u; after && i < FAKE_MAX_STREAMS; i++) {
    if (after->clock[i] > op->clock[i])
      op->clock[i] = after->clock[i];
  }

  op->clock[stream->index] = ++fake.streamClocks[stream->index];

  if (fake.hostNow < fake.now)
    fake.hostNow = fake.now;

  fake.hostNow   += kCallNs;
  op->submitted   = fake.hostNow;
  op->stream      = stream;
  op->streamIndex = stream->index;
  op->previous    = stream->last;
  op->after       = after;
  stream->last    = op;

  if (fake.topology.channels > 0u) {
    channel    = &fake.channels[stream->context->device][stream->index % fake.topology.channels];
    op->behind = *channel;
    *channel   = op;
  }

  if (fake.tail) {
    fake.tail->next = op;
  } else {
    fake.head = op;
  }

  fake.tail = op;

  if (fake.logCount == fake.logCapacity) {
    fake.logCapacity = fake.logCapacity ? fake.logCapacity * 2u : 1024u;
    fake.log         = realloc(fake.log, fake.logCapacity * sizeof(*fake.log));
  }

  op->logIndex = fake.logCount++;
  log          = &fake.log[op->logIndex];
  memset(log, 0, sizeof(*log));
  log->kind      = kind;
  log->device    = stream->context->device;
  log->stream    = stream->index;
  log->priority  = stream->priority;
  log->srcDevice = FAKE_HOST;
  log->dstDevice = FAKE_HOST;

  return op;
}

static bool
fakeStreamValid(const FakeStream *stream, const char *call) {
  if (!stream || fakeCurrent() != stream->context) {
    fakeError("%s on a stream of another context", call);
    return false;
  }

  return true;
}

/* driver */

FAKE_API
CUresult
cuInit(unsigned int flags) {
  (void)flags;
  fake.initialized = true;
  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuDriverGetVersion(int *version) {
  *version = 12080;
  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuDeviceGetCount(int *count) {
  *count = (int)fake.topology.deviceCount;
  return fake.initialized ? CUDA_SUCCESS : FAKE_ERROR_NOT_INIT;
}

FAKE_API
CUresult
cuDeviceGet(CUdevice *device, int ordinal) {
  *device = ordinal;
  return ordinal >= 0 && ordinal < (int)fake.topology.deviceCount ? CUDA_SUCCESS : FAKE_INVALID_DEVICE;
}

FAKE_API
CUresult
cuDeviceGetName(char *name, int length, CUdevice device) {
  snprintf(name, (size_t)length, "fake device %d", device);
  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuDeviceGetUuid_v2(CUuuid *uuid, CUdevice device) {
  memset(uuid, 0, sizeof(*uuid));
  uuid->bytes[0]  = 0xfa;
  uuid->bytes[15] = (uint8_t)device;
  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuDeviceGetAttribute(int *value, int attribute, CUdevice device) {
  (void)device;

  switch (attribute) {
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:
      *value = 1024;
      break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:
      *value = 64;
      break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:
      *value = INT32_MAX;
      break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:
      *value = 65535;
      break;
    case CU_DEVICE_ATTRIBUTE_WARP_SIZE:
      *value = 32;
      break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:
      *value = 128;
      break;
    case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:
      *value = 1;
      break;
    case CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED:
      *value = !fake.topology.noStreamFrees;
      break;
    case CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH:
    case CU_DEVICE_ATTRIBUTE_TENSOR_MAP_ACCESS:
      *value = fake.topology.computeMajor >= 9;
      break;
    case CU_DEVICE_ATTRIBUTE_MEM_SYNC_DOMAIN_COUNT:
      *value = fake.topology.computeMajor >= 9 ? 4 : 1;
      break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:
      *value = fake.topology.computeMajor;
      break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:
      *value = fake.topology.computeMinor;
      break;
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuDeviceCanAccessPeer(int *canAccess, CUdevice device, CUdevice peer) {
  *canAccess = fake.topology.peer[device][peer];
  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuDeviceGetP2PAttribute(int *value, int attribute, CUdevice device, CUdevice peer) {
  *value = 0;

  if (device == peer)
    return FAKE_INVALID_DEVICE;

  if (attribute == CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK) {
    *value = (int)fake.topology.rank[device][peer];
  } else if (attribute == CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC) {
    *value = fake.topology.switchLinks > 0u || fake.topology.links[device][peer] > 0u;
  }

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuDevicePrimaryCtxRetain(CUcontext *context, CUdevice device) {
  pthread_mutex_lock(&fake.lock);
  fake.contexts[device].retained++;
  fake.live++;
  pthread_mutex_unlock(&fake.lock);
  *context = &fake.contexts[device];

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuDevicePrimaryCtxRelease_v2(CUdevice device) {
  pthread_mutex_lock(&fake.lock);

  if (fake.contexts[device].retained == 0u) {
    fakeError("released a context it doesn't hold");
  } else {
    fake.live--;

    if (--fake.contexts[device].retained == 0u)
      fake.contexts[device].peers = 0u;
  }

  pthread_mutex_unlock(&fake.lock);

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuCtxPushCurrent_v2(CUcontext context) {
  if (contextDepth == FAKE_CONTEXT_STACK) {
    fakeError("contexts pushed without a pop");
    return CUDA_ERROR_INVALID_VALUE;
  }

  contextStack[contextDepth++] = context;

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuCtxPopCurrent_v2(CUcontext *context) {
  if (contextDepth == 0u) {
    fakeError("popped a context it never pushed");
    return CUDA_ERROR_INVALID_VALUE;
  }

  *context = contextStack[--contextDepth];

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuCtxEnablePeerAccess(CUcontext peer, unsigned int flags) {
  FakeContext *current;
  CUresult     result;

  (void)flags;
  current = fakeCurrent();

  if (!current || !peer || !fake.topology.peer[current->device][peer->device])
    return 217;

  pthread_mutex_lock(&fake.lock);
  result = CUDA_SUCCESS;

  if ((current->peers >> peer->device & 1u) != 0u) {
    result = CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED;
  } else if (fake.topology.peerLimit > 0u
             && (uint32_t)__builtin_popcountll(current->peers) >= fake.topology.peerLimit) {
    result = FAKE_TOO_MANY_PEERS;
  } else {
    current->peers |= UINT64_C(1) << peer->device;
  }

  pthread_mutex_unlock(&fake.lock);

  return result;
}

FAKE_API
CUresult
cuCtxGetStreamPriorityRange(int *least, int *greatest) {
  if (!fakeCurrent())
    return CUDA_ERROR_INVALID_VALUE;

  *least    = 0;
  *greatest = FAKE_FIRST_PRIORITY;

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuStreamCreateWithPriority(CUstream *stream, unsigned int flags, int priority) {
  FakeStream *native;
  uint64_t    end;
  uint32_t    index;

  (void)flags;

  if (!fakeCurrent() || !(native = calloc(1, sizeof(*native))))
    return CUDA_ERROR_INVALID_VALUE;

  pthread_mutex_lock(&fake.lock);

  for (index = 0u; index < FAKE_MAX_STREAMS && fake.streamUsed[index]; index++) {}

  if (index == FAKE_MAX_STREAMS) {
    pthread_mutex_unlock(&fake.lock);
    free(native);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }

  fake.streamUsed[index] = true;
  fake.live++;
  fake.slowCalls++;

  if (fake.meeting > 0u) {
    fake.meeting--;
    pthread_cond_broadcast(&fake.done);

    end = fakePatienceEnd();

    while (fake.meeting > 0u && !fakeImpatient(end)) {
      fakeWaitMoment();
    }
  }

  pthread_mutex_unlock(&fake.lock);

  native->context  = fakeCurrent();
  native->index    = index;
  native->priority = priority;
  *stream          = native;

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuStreamCreate(CUstream *stream, unsigned int flags) {
  return cuStreamCreateWithPriority(stream, flags, 0);
}

FAKE_API
CUresult
cuStreamDestroy_v2(CUstream stream) {
  FakeStreamOp *op;

  /* its own work is done first; the others' isn't waited for */
  pthread_mutex_lock(&fake.lock);
  fakeRunFor(stream, NULL);

  for (op = fake.head; op; op = op->next) {
    if (op->stream == stream)
      op->stream = NULL;
  }

  fake.streamUsed[stream->index] = false;
  fake.live--;
  pthread_mutex_unlock(&fake.lock);
  free(stream);

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuStreamSynchronize(CUstream stream) {
  pthread_mutex_lock(&fake.lock);
  fake.slowCalls++;
  fake.streamWaits++;
  fakeRunFor(stream, NULL);
  pthread_mutex_unlock(&fake.lock);

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuStreamWaitEvent(CUstream stream, CUevent event, unsigned int flags) {
  (void)flags;

  if (!stream || !event) {
    fakeError("a wait without a stream or an event");
    return FAKE_INVALID_HANDLE;
  }

  /* only what is recorded now counts: nothing yet, or done, is no wait */
  pthread_mutex_lock(&fake.lock);

  if (event->op)
    (void)fakeGive(stream, FAKE_OP_WAIT, event->op);

  pthread_mutex_unlock(&fake.lock);

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuEventCreate(CUevent *event, unsigned int flags) {
  FakeEvent *native;

  (void)flags;

  if (!fakeCurrent() || !(native = calloc(1, sizeof(*native))))
    return CUDA_ERROR_INVALID_VALUE;

  native->context = fakeCurrent();
  pthread_mutex_lock(&fake.lock);

  if (fake.eventCount == fake.eventCapacity) {
    fake.eventCapacity = fake.eventCapacity ? fake.eventCapacity * 2u : 256u;
    fake.events        = realloc(fake.events, fake.eventCapacity * sizeof(*fake.events));
  }

  fake.events[fake.eventCount++] = native;
  fake.live++;
  fake.slowCalls++;
  pthread_mutex_unlock(&fake.lock);
  *event = native;

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuEventDestroy_v2(CUevent event) {
  uint32_t i;

  pthread_mutex_lock(&fake.lock);

  for (i = 0u; i < fake.eventCount && fake.events[i] != event; i++) {}

  if (i == fake.eventCount) {
    fakeError("destroyed an event it never made");
    pthread_mutex_unlock(&fake.lock);
    return FAKE_INVALID_HANDLE;
  }

  fake.events[i] = fake.events[--fake.eventCount];
  fake.live--;
  pthread_mutex_unlock(&fake.lock);
  free(event);

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuEventRecord(CUevent event, CUstream stream) {
  if (!event || !stream || event->context != stream->context) {
    fakeError("an event recorded on a stream of another context");
    return FAKE_INVALID_HANDLE;
  }

  pthread_mutex_lock(&fake.lock);
  event->op = fakeGive(stream, FAKE_OP_RECORD, NULL);
  pthread_mutex_unlock(&fake.lock);

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuEventSynchronize(CUevent event) {
  pthread_mutex_lock(&fake.lock);

  while (event->op && !event->op->done) {
    if (fake.hold) {
      pthread_cond_wait(&fake.done, &fake.lock);
    } else {
      fakeRunFor(NULL, event);
    }
  }

  pthread_mutex_unlock(&fake.lock);

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuEventQuery(CUevent event) {
  CUresult result;

  pthread_mutex_lock(&fake.lock);
  result = event->op && !event->op->done ? FAKE_NOT_READY : CUDA_SUCCESS;
  pthread_mutex_unlock(&fake.lock);

  return result;
}

FAKE_API
CUresult
cuMemAlloc_v2(CUdeviceptr *address, size_t size) {
  void *base;

  if (!fakeCurrent() || !(base = fakeAllocate(size, fakeCurrent()->device, false)))
    return CUDA_ERROR_OUT_OF_MEMORY;

  *address = (CUdeviceptr)(uintptr_t)base;

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuMemFree_v2(CUdeviceptr address) {
  return fakeFree((const void *)(uintptr_t)address, true);
}

/* in the stream's order. here nothing may use the memory any more, and no
 * other work may be before it, that would keep the memory for as long */
FAKE_API
CUresult
cuMemFreeAsync(CUdeviceptr address, CUstream stream) {
  FakeAllocation **link;
  FakeAllocation  *allocation;
  FakeStreamOp    *op;

  pthread_mutex_lock(&fake.lock);

  if (!fakeStreamValid(stream, "a free")) {
    pthread_mutex_unlock(&fake.lock);
    return FAKE_INVALID_HANDLE;
  }

  if (fake.failFree) {
    fake.failFree = false;
    pthread_mutex_unlock(&fake.lock);
    return FAKE_NOT_SUPPORTED;
  }

  for (link = &fake.allocations; (allocation = *link); link = &allocation->next) {
    if (allocation->base == (const uint8_t *)(uintptr_t)address)
      break;
  }

  if (!allocation || fake.topology.noStreamFrees) {
    fakeError(allocation ? "a stream can't free memory here" : "a stream freed memory that isn't there");
    pthread_mutex_unlock(&fake.lock);
    return CUDA_ERROR_INVALID_VALUE;
  }

  if (fakeInUse(allocation))
    fakeError("a stream freed memory that is still in use");

  for (op = stream->last; op && !op->done; op = op->previous) {
    if (!op->freed)
      fakeError("a free is behind other work");
  }

  *link                = allocation->next;
  op                   = fakeGive(stream, FAKE_OP_FREE, NULL);
  op->freed            = allocation;
  op->call.nanoseconds = kCopyNs;
  pthread_mutex_unlock(&fake.lock);

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuMemHostAlloc(void **host, size_t size, unsigned int flags) {
  bool left;

  pthread_mutex_lock(&fake.lock);
  left             = fake.pinnedLeft > 0u;
  fake.pinnedLeft -= left && fake.pinnedLeft != UINT32_MAX;
  pthread_mutex_unlock(&fake.lock);

  if (!left)
    return CUDA_ERROR_OUT_OF_MEMORY;

  if (!fakeCurrent() || !(*host = fakeAllocate(size, FAKE_HOST, (flags & CU_MEMHOSTALLOC_PORTABLE) != 0u)))
    return CUDA_ERROR_OUT_OF_MEMORY;

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuMemFreeHost(void *host) {
  return fakeFree(host, false);
}

FAKE_API
CUresult
cuMemHostGetDevicePointer_v2(CUdeviceptr *address, void *host, unsigned int flags) {
  (void)flags;
  *address = (CUdeviceptr)(uintptr_t)host;
  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t size) {
  FakeAllocation *allocation;

  pthread_mutex_lock(&fake.lock);

  /* a kernel that still runs can be waiting for just this */
  if (fakeRunSome())
    fakeForget();

  allocation = fakeFind(dst, size);

  if (!allocation || !fakeCurrent() || !fakeReaches(fakeCurrent(), allocation)) {
    fakeError("a host write outside what the context reaches");
    pthread_mutex_unlock(&fake.lock);
    return CUDA_ERROR_INVALID_VALUE;
  }

  memcpy((void *)(uintptr_t)dst, src, size);
  pthread_cond_broadcast(&fake.done);
  pthread_mutex_unlock(&fake.lock);

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t size) {
  FakeAllocation *allocation;

  pthread_mutex_lock(&fake.lock);
  fakeRunLocked();
  allocation = fakeFind(src, size);

  if (!allocation || !fakeCurrent() || !fakeReaches(fakeCurrent(), allocation)) {
    fakeError("a host read outside what the context reaches");
    pthread_mutex_unlock(&fake.lock);
    return CUDA_ERROR_INVALID_VALUE;
  }

  memcpy(dst, (const void *)(uintptr_t)src, size);
  pthread_mutex_unlock(&fake.lock);

  return CUDA_SUCCESS;
}

/* checks op's accesses, and makes their transfers its flows */
static bool
fakePlace(FakeStreamOp *op, const char *what) {
  const FakeAccess     *access;
  const FakeAllocation *allocation;
  FakeContext          *context;
  uint32_t              i;

  context = op->stream->context;

  for (i = 0u; i < op->call.accessCount; i++) {
    access = &op->call.accesses[i];

    if (access->size == 0u)
      continue;

    if (!(allocation = fakeFind(access->address, access->size))) {
      fakeError("%s touches %llu bytes that aren't all in one allocation",
                what,
                (unsigned long long)access->size);
      return false;
    }

    if (!fakeReaches(context, allocation)) {
      fakeError("%s on device %d touches device %d's memory without access to it",
                what,
                context->device,
                allocation->device);
      return false;
    }

    fakeTouch(op, access);
  }

  return true;
}

/* the owner of what a launch touches, for its flows */
static void
fakeKernelFlows(FakeStreamOp *op) {
  const FakeAllocation *allocation;
  const FakeAccess     *access;
  uint32_t              i;
  int                   device;

  device = op->stream->context->device;

  for (i = 0u; i < op->call.accessCount; i++) {
    access = &op->call.accesses[i];

    if (access->size == 0u || !(allocation = fakeFind(access->address, access->size)))
      continue;

    if (access->write) {
      fakeAddFlow(op, device, allocation->device, access->size);
    } else {
      fakeAddFlow(op, allocation->device, device, access->size);
    }

    fake.log[op->logIndex].bytes += access->size;
  }
}

/* region: the copy's to an array, dst and src are the bytes from its first to its last then */
static CUresult
fakeCopy(const FakeAccess *dst, const FakeAccess *src, const CUDA_MEMCPY3D *region, CUstream stream) {
  const FakeAllocation *from;
  const FakeAllocation *to;
  FakeStreamOp         *op;
  uint64_t              bytes;
  CUresult              result;

  pthread_mutex_lock(&fake.lock);

  if (!fakeStreamValid(stream, "a copy")) {
    pthread_mutex_unlock(&fake.lock);
    return FAKE_INVALID_HANDLE;
  }

  if (fake.failCopy) {
    fake.failCopy = false;
    pthread_mutex_unlock(&fake.lock);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }

  op                   = fakeGive(stream, FAKE_OP_COPY, NULL);
  op->call.accessCount = 2u;
  op->call.accesses[0] = *src;
  op->call.accesses[1] = *dst;
  op->call.nanoseconds = kCopyNs;
  result               = CUDA_SUCCESS;
  bytes                = region ? (uint64_t)region->WidthInBytes * region->Height * region->Depth : src->size;

  if (fakePlace(op, "a copy")) {
    from                             = fakeFind(src->address, src->size);
    to                               = fakeFind(dst->address, dst->size);
    fake.log[op->logIndex].srcDevice = from->device;
    fake.log[op->logIndex].dstDevice = to->device;
    fake.log[op->logIndex].bytes     = bytes;
    fakeAddFlow(op, from->device, to->device, bytes);

    if (region) {
      op->region  = malloc(sizeof(*op->region));
      *op->region = *region;
    }
  } else {
    op->call.accesses[0].size = 0u;
    result                    = CUDA_ERROR_INVALID_VALUE;
  }

  pthread_mutex_unlock(&fake.lock);

  return result;
}

FAKE_API
CUresult
cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t size, CUstream stream) {
  const FakeAccess to   = {.address = dst, .size = size, .write = true};
  const FakeAccess from = {.address = src, .size = size};

  return fakeCopy(&to, &from, NULL, stream);
}

/* a real driver can wait for the stream to copy from other memory */
static bool
fakePinned(const void *host, uint64_t size) {
  const FakeAllocation *allocation;
  bool                  pinned;

  pthread_mutex_lock(&fake.lock);
  allocation = fakeFind((uint64_t)(uintptr_t)host, size);

  if (!(pinned = allocation && allocation->device == FAKE_HOST))
    fakeError("a copy the host doesn't wait for, from memory that isn't pinned");

  pthread_mutex_unlock(&fake.lock);

  return pinned;
}

FAKE_API
CUresult
cuMemcpyHtoDAsync_v2(CUdeviceptr dst, const void *src, size_t size, CUstream stream) {
  const FakeAccess from = {.address = (uint64_t)(uintptr_t)src, .size = size};
  /* a word comes whole: kernels that look at it as they run don't mind */
  const FakeAccess to = {.address = dst, .size = size, .write = true, .shared = size == sizeof(uint32_t)};

  return fakePinned(src, size) ? fakeCopy(&to, &from, NULL, stream) : CUDA_ERROR_INVALID_VALUE;
}

/* what a copy to an array touches. false: it isn't inside, or of a kind this doesn't do */
static bool
fakeRegionSpans(const CUDA_MEMCPY3D *region, FakeAccess *dst, FakeAccess *src) {
  const FakeArray *array;
  bool             host;

  array = region->dstArray;
  host  = region->srcMemoryType == CU_MEMORYTYPE_HOST;

  if (region->dstMemoryType != CU_MEMORYTYPE_ARRAY || !array || (!host && region->srcMemoryType != CU_MEMORYTYPE_DEVICE)
      || region->srcXInBytes != 0u || region->srcY != 0u || region->srcZ != 0u || region->srcLOD != 0u
      || region->dstLOD != 0u || region->WidthInBytes == 0u || region->Height == 0u || region->Depth == 0u
      || region->dstXInBytes + region->WidthInBytes > array->rowBytes || region->dstY + region->Height > array->height
      || region->dstZ + region->Depth > array->depth || region->srcPitch < region->WidthInBytes
      || (region->Depth > 1u && region->srcHeight < region->Height)) {
    fakeCudaRefuse("a copy that isn't inside its texture");
    return false;
  }

  dst->address = (uint64_t)(uintptr_t)array->base
                 + (region->dstZ * array->height + region->dstY) * array->rowBytes + region->dstXInBytes;
  dst->size    = ((region->Depth - 1u) * array->height + region->Height - 1u) * array->rowBytes + region->WidthInBytes;
  dst->write   = true;
  dst->shared  = false;
  src->address = host ? (uint64_t)(uintptr_t)region->srcHost : region->srcDevice;
  src->size    = ((region->Depth - 1u) * region->srcHeight + region->Height - 1u) * region->srcPitch
                 + region->WidthInBytes;
  src->write   = false;
  src->shared  = false;

  return true;
}

FAKE_API
CUresult
cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D *region, CUstream stream) {
  FakeAccess dst;
  FakeAccess src;

  if (!fakeRegionSpans(region, &dst, &src)
      || (region->srcMemoryType == CU_MEMORYTYPE_HOST && !fakePinned(region->srcHost, src.size))) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  return fakeCopy(&dst, &src, region, stream);
}

FAKE_API
CUresult
cuMemcpy3D_v2(const CUDA_MEMCPY3D *region) {
  FakeAccess dst;
  FakeAccess src;

  if (!fakeCurrent() || !fakeRegionSpans(region, &dst, &src))
    return CUDA_ERROR_INVALID_VALUE;

  pthread_mutex_lock(&fake.lock);
  fakeRunLocked();
  fakeMoveRegion(region);
  pthread_mutex_unlock(&fake.lock);

  return CUDA_SUCCESS;
}

/* textures: arrays a host can look at */

static CUresult
fakeCreateLevels(FakeMipmap *mipmap, const CUDA_ARRAY3D_DESCRIPTOR *desc, uint32_t count) {
  FakeArray *level;
  uint8_t   *base;
  size_t     size;
  uint32_t   bytes;
  uint32_t   i;

  switch (desc->Format) {
    case CU_AD_FORMAT_UNSIGNED_INT8:
    case CU_AD_FORMAT_SIGNED_INT8:
      bytes = 1u;
      break;
    case CU_AD_FORMAT_UNSIGNED_INT16:
    case CU_AD_FORMAT_SIGNED_INT16:
    case CU_AD_FORMAT_HALF:
      bytes = 2u;
      break;
    default:
      bytes = 4u;
      break;
  }

  if (!fakeCurrent() || count == 0u || count > FAKE_MAX_LEVELS)
    return CUDA_ERROR_INVALID_VALUE;

  size = 0u;

  for (i = 0u; i < count; i++) {
    level           = &mipmap->levels[i];
    level->rowBytes = (desc->Width >> i > 0u ? desc->Width >> i : 1u) * bytes * desc->NumChannels;
    level->height   = desc->Height >> i > 0u ? desc->Height >> i : 1u;
    level->depth    = desc->Depth > 0u ? desc->Depth : 1u;

    if ((desc->Flags & CUDA_ARRAY3D_LAYERED) == 0u)
      level->depth = level->depth >> i > 0u ? level->depth >> i : 1u;

    size += level->rowBytes * level->height * level->depth;
  }

  if (!(base = fakeAllocate(size, fakeCurrent()->device, false)))
    return CUDA_ERROR_OUT_OF_MEMORY;

  for (i = 0u; i < count; i++) {
    level       = &mipmap->levels[i];
    level->base = base;
    base       += level->rowBytes * level->height * level->depth;
  }

  mipmap->count  = count;
  fake.lastArray = *mipmap;

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuMipmappedArrayCreate(CUmipmappedArray *mipmap, const CUDA_ARRAY3D_DESCRIPTOR *desc, unsigned int levelCount) {
  CUresult result;

  if (!(*mipmap = calloc(1, sizeof(**mipmap))))
    return CUDA_ERROR_OUT_OF_MEMORY;

  if ((result = fakeCreateLevels(*mipmap, desc, levelCount)) != CUDA_SUCCESS) {
    free(*mipmap);
    *mipmap = NULL;
  }

  return result;
}

FAKE_API
CUresult
cuMipmappedArrayDestroy(CUmipmappedArray mipmap) {
  CUresult result;

  result = fakeFree(mipmap->levels[0].base, false);
  free(mipmap);

  return result;
}

FAKE_API
CUresult
cuMipmappedArrayGetLevel(CUarray *array, CUmipmappedArray mipmap, unsigned int level) {
  if (level >= mipmap->count)
    return CUDA_ERROR_INVALID_VALUE;

  *array = &mipmap->levels[level];

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuArray3DCreate_v2(CUarray *array, const CUDA_ARRAY3D_DESCRIPTOR *desc) {
  CUmipmappedArray mipmap;
  CUresult         result;

  /* the first member of what it is freed as */
  if ((result = cuMipmappedArrayCreate(&mipmap, desc, 1u)) == CUDA_SUCCESS)
    *array = mipmap->levels;

  return result;
}

FAKE_API
CUresult
cuArrayDestroy(CUarray array) {
  return cuMipmappedArrayDestroy((CUmipmappedArray)array);
}

FAKE_API
CUresult
cuMemsetD32Async(CUdeviceptr dst, unsigned int value, size_t count, CUstream stream) {
  FakeStreamOp *op;
  CUresult      result;

  pthread_mutex_lock(&fake.lock);

  if (!fakeStreamValid(stream, "a fill")) {
    pthread_mutex_unlock(&fake.lock);
    return FAKE_INVALID_HANDLE;
  }

  op                   = fakeGive(stream, FAKE_OP_FILL, NULL);
  op->fill             = value;
  op->call.accessCount = 1u;
  op->call.accesses[0] = (FakeAccess){.address = dst, .size = count * sizeof(value), .write = true};
  op->call.nanoseconds = kCopyNs;
  result               = CUDA_SUCCESS;

  if (fakePlace(op, "a fill")) {
    fakeKernelFlows(op);
  } else {
    op->call.accesses[0].size = 0u;
    result                    = CUDA_ERROR_INVALID_VALUE;
  }

  pthread_mutex_unlock(&fake.lock);

  return result;
}

/* modules: the entries' names, parameters and clusters, read from the PTX */

static const char*
fakeSkipSpace(const char *text) {
  while (*text && isspace((unsigned char)*text)) {
    text++;
  }

  return text;
}

static uint32_t
fakeTypeSize(const char *type) {
  const char *digits;

  digits = type;

  while (*digits && !isdigit((unsigned char)*digits)) {
    digits++;
  }

  return (uint32_t)strtoul(digits, NULL, 10) / 8u;
}

/* .param [.align n] .type [.ptr ...] name[size] */
static bool
fakeParseParam(const char *text, const char *end, FakeEntry *entry) {
  const char *type;
  const char *bracket;
  uint32_t    size;
  uint32_t    align;

  if (entry->paramCount == FAKE_MAX_PARAMS || strncmp(text, ".param", 6u) != 0)
    return false;

  text  = fakeSkipSpace(text + 6u);
  align = 0u;

  if (strncmp(text, ".align", 6u) == 0) {
    align = (uint32_t)strtoul(text + 6u, (char **)&text, 10);
    text  = fakeSkipSpace(text);
  }

  type    = text;
  size    = fakeTypeSize(type);
  bracket = memchr(text, '[', (size_t)(end - text));

  if (bracket)
    size *= (uint32_t)strtoul(bracket + 1, NULL, 10);

  entry->paramSizes[entry->paramCount]  = size;
  entry->paramAligns[entry->paramCount] = align ? align : fakeTypeSize(type);
  entry->paramCount++;

  return size > 0u;
}

static FakeEntry*
fakeParseEntry(const char *text) {
  FakeEntry  *entry;
  const char *end;
  const char *close;
  const char *body;
  const char *cluster;
  size_t      length;
  uint32_t    i;

  if (!(entry = calloc(1, sizeof(*entry))))
    return NULL;

  end    = strstr(text, ".entry");
  length = end ? (size_t)(end - text) : strlen(text);

  if (!(entry->text = malloc(length + 1u))) {
    free(entry);
    return NULL;
  }

  memcpy(entry->text, text, length);
  entry->text[length] = '\0';

  text   = fakeSkipSpace(text);
  length = strcspn(text, " \t\r\n({");
  snprintf(entry->name, sizeof(entry->name), "%.*s", (int)length, text);
  text   = fakeSkipSpace(text + length);

  if (*text == '(') {
    close = strchr(text, ')');
    text  = fakeSkipSpace(text + 1);

    while (close && text < close) {
      end = memchr(text, ',', (size_t)(close - text));
      end = end ? end : close;

      if (!fakeParseParam(text, end, entry)) {
        fakeError("%s has a parameter this can't read: %.*s", entry->name, (int)(end - text), text);
        break;
      }

      text = fakeSkipSpace(end + (end < close));
    }

    text = close ? close : text;
  }

  body    = strchr(text, '{');
  cluster = strstr(text, ".reqnctapercluster");

  if (cluster && body && cluster < body) {
    entry->cluster[0] = entry->cluster[1] = entry->cluster[2] = 1u;
    sscanf(cluster + 18, "%u , %u , %u", &entry->cluster[0], &entry->cluster[1], &entry->cluster[2]);
  }

  for (i = 0u; i < fake.kernelCount; i++) {
    if (fake.kernels[i].cluster[0] > 0u && strcmp(fake.kernels[i].name, entry->name) == 0)
      memcpy(entry->cluster, fake.kernels[i].cluster, sizeof(entry->cluster));
  }

  return entry;
}

/* .global .align 4 .b32 name[count] = {words}; */
static FakeGlobal*
fakeParseGlobal(const char *text) {
  FakeGlobal *global;
  const char *end;
  uint32_t    i;

  end  = strchr(text, ';');
  text = strstr(text, ".b32");

  if (!end || !text || text > end || !(global = calloc(1, sizeof(*global))))
    return NULL;

  if (sscanf(text, ".b32 %127[A-Za-z0-9_$][%u] = {", global->name, &global->count) != 2 || global->count == 0u
      || !(global->words = fakeAllocate(global->count * sizeof(uint32_t), fakeCurrent()->device, false))) {
    free(global);
    return NULL;
  }

  text = strchr(text, '{') + 1;

  for (i = 0u; i < global->count; i++) {
    global->words[i] = (uint32_t)strtoul(text, (char **)&text, 10);
    text += *text == ',';
  }

  if (fake.table && strncmp(global->name, fake.table, strlen(fake.table)) == 0) {
    if (fake.tableWord < global->count)
      global->words[fake.tableWord] = fake.tableValue;
    else if (fake.tableValue < global->count)
      global->count = fake.tableValue;
  }

  return global;
}

FAKE_API
CUresult
cuModuleLoadDataEx(CUmodule    *module,
                   const void  *image,
                   unsigned int optionCount,
                   int         *options,
                   void       **optionValues) {
  FakeModule *native;
  FakeGlobal *global;
  FakeEntry  *entry;
  const char *text;

  (void)optionCount;
  (void)options;
  (void)optionValues;

  if (!(native = calloc(1, sizeof(*native))))
    return CUDA_ERROR_OUT_OF_MEMORY;

  if (getenv("FAKE_CUDA_PRINT"))
    puts(image);

  for (text = image; (text = strstr(text, ".entry")); text += 6u) {
    if ((entry = fakeParseEntry(text + 6u))) {
      entry->next     = native->entries;
      native->entries = entry;
    }
  }

  for (text = image; (text = strstr(text, ".visible .global")); text += 16u) {
    if ((global = fakeParseGlobal(text))) {
      global->next    = native->globals;
      native->globals = global;
    }
  }

  pthread_mutex_lock(&fake.lock);
  free(fake.loaded);
  fake.loaded = strdup(image);
  fake.live++;
  fake.slowCalls++;
  pthread_mutex_unlock(&fake.lock);
  *module = native;

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuModuleUnload(CUmodule module) {
  FakeGlobal *global;
  FakeEntry  *entry;
  FakeEntry  *next;

  pthread_mutex_lock(&fake.lock);
  fakeRunLocked();
  fake.live--;
  pthread_mutex_unlock(&fake.lock);

  for (entry = module->entries; entry; entry = next) {
    next = entry->next;
    free(entry->text);
    free(entry);
  }

  while ((global = module->globals)) {
    module->globals = global->next;
    (void)fakeFree(global->words, true);
    free(global);
  }

  free(module);

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuModuleGetFunction(CUfunction *function, CUmodule module, const char *name) {
  FakeEntry *entry;

  for (entry = module->entries; entry && strcmp(entry->name, name) != 0; entry = entry->next) {}

  *function = (CUfunction)entry;

  return entry ? CUDA_SUCCESS : FAKE_NOT_FOUND;
}

FAKE_API
CUresult
cuModuleGetGlobal_v2(CUdeviceptr *address, size_t *size, CUmodule module, const char *name) {
  const FakeGlobal *global;

  for (global = module->globals; global && strcmp(global->name, name) != 0; global = global->next) {}

  if (!global)
    return FAKE_NOT_FOUND;

  *address = (CUdeviceptr)(uintptr_t)global->words;
  *size    = global->count * sizeof(uint32_t);

  return CUDA_SUCCESS;
}

/* what the engine takes: matrices, or layers of them, in rows of 128 bytes with their units swizzled */
FAKE_API
CUresult
cuTensorMapEncodeTiled(CUtensorMap    *map,
                       int             dataType,
                       uint32_t        rank,
                       void           *address,
                       const uint64_t *dims,
                       const uint64_t *strides,
                       const uint32_t *box,
                       const uint32_t *elementStrides,
                       int             interleave,
                       int             swizzle,
                       int             l2Promotion,
                       int             oobFill) {
  FakeTensorMap description;
  uint32_t      bytes;
  uint32_t      i;
  bool          valid;

  bytes = dataType == CU_TENSOR_MAP_DATA_TYPE_UINT8 ? 1u : dataType == CU_TENSOR_MAP_DATA_TYPE_UINT16 ? 2u : 0u;

  if (!fakeCurrent() || ((uintptr_t)map & 63u) != 0u || bytes == 0u || rank < 2u || rank > 3u
      || interleave != CU_TENSOR_MAP_INTERLEAVE_NONE || swizzle != CU_TENSOR_MAP_SWIZZLE_128B
      || l2Promotion != CU_TENSOR_MAP_L2_PROMOTION_NONE || oobFill != CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) {
    fakeCudaRefuse("a tensor map of a kind the test's kernels don't have");
    return CUDA_ERROR_INVALID_VALUE;
  }

  valid = ((uintptr_t)address & 15u) == 0u && box[0] * bytes <= 128u && (box[0] * bytes & 15u) == 0u;

  for (i = 0u; i < rank; i++) {
    valid = valid && dims[i] > 0u && dims[i] <= UINT64_C(1) << 31u && box[i] > 0u && box[i] <= 256u
            && elementStrides[i] == 1u;
    valid = valid && (i == 0u || ((strides[i - 1u] & 15u) == 0u && strides[i - 1u] < UINT64_C(1) << 40u));
  }

  if (!valid || (rank == 3u && box[2] != 1u)) {
    fakeCudaRefuse("a tensor map the encoder refuses");
    return CUDA_ERROR_INVALID_VALUE;
  }

  memset(map, 0, sizeof(*map));
  description.address    = (uint64_t)(uintptr_t)address;
  description.rowBytes   = strides[0];
  description.columns    = dims[0];
  description.rows       = dims[1];
  description.layerBytes = rank == 3u ? strides[1] : 0u;
  description.layers     = rank == 3u ? dims[2] : 0u;
  description.box[0]     = box[0];
  description.box[1]     = box[1];
  description.bits       = bytes * 8u;
  memcpy(map, &description, sizeof(description));

  return CUDA_SUCCESS;
}

/* texture and surface objects, by value in a launch's parameters */

static uint64_t
fakeObjectParam(const FakeCall *call, uint32_t index) {
  uint64_t value;

  if (call->paramSizes[index] != sizeof(value))
    return 0u;

  memcpy(&value, call->params[index], sizeof(value));

  return value >> 48u == kObjectTag ? value : 0u;
}

/* locked */
static FakeObject**
fakeFindObject(uint64_t handle) {
  FakeObject **link;

  for (link = &fake.objects; *link && (*link)->handle != handle; link = &(*link)->next) {}

  return link;
}

/* locked */
static bool
fakeObjectsValid(const FakeCall *call) {
  uint64_t handle;
  uint32_t i;

  for (i = 0u; i < call->paramCount; i++) {
    if ((handle = fakeObjectParam(call, i)) != 0u && !*fakeFindObject(handle))
      return false;
  }

  return true;
}

static CUresult
fakeCreateObject(uint64_t *outHandle, const CUDA_RESOURCE_DESC *desc) {
  const FakeArray *array;
  FakeObject      *object;

  if (!fakeCurrent() || !(object = calloc(1, sizeof(*object))))
    return CUDA_ERROR_INVALID_VALUE;

  /* the levels are one allocation, that begins with the first */
  array           = desc->resType == CU_RESOURCE_TYPE_ARRAY ? desc->res.array.hArray
                                                            : &desc->res.mipmap.hMipmappedArray->levels[0];
  object->address = (uint64_t)(uintptr_t)array->base;
  object->size    = (uint64_t)array->rowBytes * array->height * array->depth;

  pthread_mutex_lock(&fake.lock);
  object->handle = kObjectTag << 48u | ++fake.objectCount;
  object->next   = fake.objects;
  fake.objects   = object;
  *outHandle     = object->handle;
  fake.live++;
  pthread_mutex_unlock(&fake.lock);

  return CUDA_SUCCESS;
}

static CUresult
fakeDestroyObject(uint64_t handle) {
  const FakeStreamOp *op;
  FakeObject        **link;
  FakeObject         *object;
  uint32_t            i;

  pthread_mutex_lock(&fake.lock);
  link = fakeFindObject(handle);

  if (!(object = *link)) {
    fakeError("destroyed a texture or surface object that isn't there");
    pthread_mutex_unlock(&fake.lock);
    return FAKE_INVALID_HANDLE;
  }

  for (op = fake.head; op; op = op->next) {
    for (i = 0u; !op->done && op->kernel && i < op->call.paramCount; i++) {
      if (fakeObjectParam(&op->call, i) == handle)
        fakeError("destroyed a texture or surface object that is still in use");
    }
  }

  *link = object->next;
  fake.live--;
  pthread_mutex_unlock(&fake.lock);
  free(object);

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuSurfObjectCreate(CUsurfObject *surface, const CUDA_RESOURCE_DESC *desc) {
  return fakeCreateObject(surface, desc);
}

FAKE_API
CUresult
cuSurfObjectDestroy(CUsurfObject surface) {
  return fakeDestroyObject(surface);
}

FAKE_API
CUresult
cuTexObjectCreate(CUtexObject                   *texture,
                  const CUDA_RESOURCE_DESC      *resourceDesc,
                  const CUDA_TEXTURE_DESC       *textureDesc,
                  const CUDA_RESOURCE_VIEW_DESC *resourceViewDesc) {
  (void)textureDesc;
  (void)resourceViewDesc;

  return fakeCreateObject(texture, resourceDesc);
}

FAKE_API
CUresult
cuTexObjectDestroy(CUtexObject texture) {
  return fakeDestroyObject(texture);
}

/* in a describe, so locked */
FAKE_API
FakeAccess
fakeCudaObject(uint64_t handle, bool write) {
  const FakeObject *object;

  if (!(object = *fakeFindObject(handle)))
    return (FakeAccess){0};

  return (FakeAccess){.address = object->address, .size = object->size, .write = write};
}

FAKE_API
uint32_t
fakeCudaObjects(void) {
  const FakeObject *object;
  uint32_t          count;

  pthread_mutex_lock(&fake.lock);
  count = 0u;

  for (object = fake.objects; object; object = object->next) {
    count++;
  }

  pthread_mutex_unlock(&fake.lock);

  return count;
}

static CUresult
fakeLaunch(const FakeEntry *entry,
           const uint32_t  *grid,
           const uint32_t  *block,
           const uint32_t  *cluster,
           CUstream         stream,
           void           **params,
           bool             remote) {
  const FakeKernel *kernel;
  FakeStreamOp     *op;
  uint8_t          *data;
  void            (*between)(void *context);
  void             *context;
  size_t            size;
  uint32_t          i;

  pthread_mutex_lock(&fake.lock);

  if (!entry || !fakeStreamValid(stream, "a launch")) {
    pthread_mutex_unlock(&fake.lock);
    return FAKE_INVALID_HANDLE;
  }

  if (grid[0] == 0u || grid[1] == 0u || grid[2] == 0u || block[0] * block[1] * block[2] > 1024u) {
    fakeError("%s launched with an empty grid or too large a block", entry->name);
    pthread_mutex_unlock(&fake.lock);
    return CUDA_ERROR_INVALID_VALUE;
  }

  for (i = 0u; i < 3u; i++) {
    if ((entry->cluster[i] != 0u && entry->cluster[i] != cluster[i])
        || (cluster[i] != 0u
            && (grid[i] % cluster[i] != 0u || cluster[0] * cluster[1] * cluster[2] > fake.topology.maxCluster))) {
      fakeError("%s launched with a cluster its grid or entry doesn't allow", entry->name);
      pthread_mutex_unlock(&fake.lock);
      return CUDA_ERROR_INVALID_VALUE;
    }
  }

  if (fake.failLaunch > 0u && --fake.failLaunch == 0u) {
    pthread_mutex_unlock(&fake.lock);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }

  kernel = NULL;

  for (i = 0u; i < fake.kernelCount; i++) {
    if (strcmp(fake.kernels[i].name, entry->name) == 0)
      kernel = &fake.kernels[i];
  }

  if (!kernel) {
    fakeError("no stand-in for kernel %s", entry->name);
    pthread_mutex_unlock(&fake.lock);
    return FAKE_NOT_FOUND;
  }

  op   = fakeGive(stream, FAKE_OP_KERNEL, NULL);
  size = 0u;

  for (i = 0u; i < entry->paramCount; i++) {
    size += (entry->paramSizes[i] + 15u) & ~15u;
  }

  op->paramData       = data = calloc(1, size + 16u);
  op->call.text       = entry->text;
  op->call.paramCount = entry->paramCount;

  for (i = 0u; i < entry->paramCount; i++) {
    op->call.params[i]     = data;
    op->call.paramSizes[i] = entry->paramSizes[i];
    memcpy(data, params[i], entry->paramSizes[i]);
    data += (entry->paramSizes[i] + 15u) & ~15u;
  }

  if (!fakeObjectsValid(&op->call)) {
    fakeError("%s launched with a texture or surface object that isn't there", entry->name);
    pthread_mutex_unlock(&fake.lock);
    return CUDA_ERROR_INVALID_VALUE;
  }

  op->kernel = kernel;
  memcpy(op->call.grid, grid, sizeof(op->call.grid));
  memcpy(op->call.block, block, sizeof(op->call.block));
  memcpy(op->call.cluster, cluster, sizeof(op->call.cluster));
  fake.log[op->logIndex].name   = kernel->name;
  fake.log[op->logIndex].remote = remote;
  op->call.nanoseconds        = kCopyNs;
  kernel->describe(&op->call);

  if (!fakePlace(op, entry->name)) {
    op->kernel = NULL;
    pthread_mutex_unlock(&fake.lock);
    return CUDA_ERROR_INVALID_VALUE;
  }

  fakeKernelFlows(op);
  between = NULL;
  context = NULL;

  if (kernel->ready) {
    between      = fake.between;
    context      = fake.betweenContext;
    fake.between = NULL;
  }

  pthread_mutex_unlock(&fake.lock);

  if (between)
    between(context);

  return CUDA_SUCCESS;
}

FAKE_API
void
fakeCudaFailLaunch(uint32_t count) {
  pthread_mutex_lock(&fake.lock);
  fake.failLaunch = count + 1u;
  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
void
fakeCudaFailCopy(void) {
  pthread_mutex_lock(&fake.lock);
  fake.failCopy = true;
  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
void
fakeCudaFailFree(void) {
  pthread_mutex_lock(&fake.lock);
  fake.failFree = true;
  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
void
fakeCudaMeetStreams(void) {
  pthread_mutex_lock(&fake.lock);
  fake.meeting = 2u;
  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
void
fakeCudaLimitMemory(uint64_t bytes) {
  uint32_t i;

  pthread_mutex_lock(&fake.lock);

  for (i = 0u; i < FAKE_MAX_DEVICES; i++) {
    fake.memoryLimits[i] = bytes == UINT64_MAX ? 0u : fake.memoryUsed[i] + bytes;
  }

  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
bool
fakeCudaLoaded(const char *text) {
  bool has;

  pthread_mutex_lock(&fake.lock);
  has = fake.loaded && strstr(fake.loaded, text);
  pthread_mutex_unlock(&fake.lock);

  return has;
}

FAKE_API
uint32_t
fakeCudaFrees(void) {
  uint32_t count;

  pthread_mutex_lock(&fake.lock);
  count = fake.frees;
  pthread_mutex_unlock(&fake.lock);

  return count;
}

FAKE_API
void
fakeCudaBetween(void (*call)(void *context), void *context) {
  pthread_mutex_lock(&fake.lock);
  fake.between        = call;
  fake.betweenContext = context;
  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
bool
fakeCudaWork(void             *stream,
             const char       *name,
             const FakeAccess *access,
             double            nanoseconds,
             void            (*run)(void *context),
             void             *context) {
  FakeStreamOp *op;
  bool          placed;

  pthread_mutex_lock(&fake.lock);

  if (!fakeStreamValid(stream, name)) {
    pthread_mutex_unlock(&fake.lock);
    return false;
  }

  op                          = fakeGive(stream, FAKE_OP_KERNEL, NULL);
  op->work                    = run;
  op->workContext             = context;
  op->call.accesses[0]        = *access;
  op->call.accessCount        = 1u;
  op->call.nanoseconds        = nanoseconds;
  fake.log[op->logIndex].name = name;
  placed                      = fakePlace(op, name);
  pthread_mutex_unlock(&fake.lock);

  return placed;
}

FAKE_API
void
fakeCudaLoseRank(void) {
  pthread_mutex_lock(&fake.lock);
  fake.rankLost = true;
  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
bool
fakeCudaRankLost(void) {
  bool lost;

  pthread_mutex_lock(&fake.lock);
  lost = fake.rankLost;
  pthread_mutex_unlock(&fake.lock);

  return lost;
}

FAKE_API
void*
fakeCudaContext(void) {
  return fakeCurrent();
}

FAKE_API
void
fakeCudaRefuse(const char *what) {
  pthread_mutex_lock(&fake.lock);
  fakeError("%s", what);
  pthread_mutex_unlock(&fake.lock);
}

FAKE_API
CUresult
cuLaunchKernel(CUfunction   function,
               unsigned int gridX,
               unsigned int gridY,
               unsigned int gridZ,
               unsigned int blockX,
               unsigned int blockY,
               unsigned int blockZ,
               unsigned int sharedMemoryBytes,
               CUstream     stream,
               void       **kernelParams,
               void       **extra) {
  const uint32_t grid[3]    = {gridX, gridY, gridZ};
  const uint32_t block[3]   = {blockX, blockY, blockZ};
  const uint32_t cluster[3] = {0u, 0u, 0u};

  (void)sharedMemoryBytes;
  (void)extra;

  return fakeLaunch((const FakeEntry *)function, grid, block, cluster, stream, kernelParams, false);
}

FAKE_API
CUresult
cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction function, void **kernelParams, void **extra) {
  const uint32_t grid[3]    = {config->gridDimX, config->gridDimY, config->gridDimZ};
  const uint32_t block[3]   = {config->blockDimX, config->blockDimY, config->blockDimZ};
  uint32_t       cluster[3] = {0u, 0u, 0u};
  uint32_t       i;
  bool           remote;

  (void)extra;
  remote = false;

  for (i = 0u; i < config->attributeCount; i++) {
    if (config->attributes[i].id == CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN && fake.topology.computeMajor >= 9) {
      remote = config->attributes[i].value.memSyncDomain == CU_LAUNCH_MEM_SYNC_DOMAIN_REMOTE;
      continue;
    }

    if (config->attributes[i].id != CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION)
      return CUDA_ERROR_INVALID_VALUE;

    cluster[0] = config->attributes[i].value.clusterDim.x;
    cluster[1] = config->attributes[i].value.clusterDim.y;
    cluster[2] = config->attributes[i].value.clusterDim.z;
  }

  return fakeLaunch((const FakeEntry *)function, grid, block, cluster, config->stream, kernelParams, remote);
}

FAKE_API
CUresult
cuFuncGetAttribute(int *value, int attribute, CUfunction function) {
  const FakeEntry *entry;

  entry = (const FakeEntry *)function;

  switch (attribute) {
    case CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET:
      *value = entry->cluster[0] > 0u;
      break;
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH:
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT:
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH:
      *value = (int)entry->cluster[attribute - CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH];
      break;
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }

  return CUDA_SUCCESS;
}

FAKE_API
CUresult
cuOccupancyMaxActiveClusters(int *count, CUfunction function, const CUlaunchConfig *config) {
  const FakeEntry *entry;
  uint32_t         size;
  uint32_t         i;

  entry = (const FakeEntry *)function;
  size  = 0u;

  for (i = 0u; i < config->attributeCount; i++) {
    if (config->attributes[i].id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) {
      if (config->attributes[i].value.clusterDim.x != entry->cluster[0]
          || config->attributes[i].value.clusterDim.y != entry->cluster[1]
          || config->attributes[i].value.clusterDim.z != entry->cluster[2]) {
        return CUDA_ERROR_INVALID_VALUE;
      }

      size = entry->cluster[0] * entry->cluster[1] * entry->cluster[2];
    }
  }

  if (size == 0u)
    return CUDA_ERROR_INVALID_VALUE;

  *count = (int)(fake.topology.maxCluster / size);

  return CUDA_SUCCESS;
}

/* what the backend loads and these tests don't use */

#define FAKE_UNSUPPORTED(name)                                                \
  FAKE_API CUresult name(void);                                               \
  FAKE_API CUresult name(void) { return FAKE_NOT_SUPPORTED; }
