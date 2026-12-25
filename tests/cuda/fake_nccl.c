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

/* the vendor's collectives library over the fake driver: ranks in this
 * process, whatever thread they come from. it keeps to what the real one asks
 * for: a rank's calls come from one thread at a time, those that wait for
 * other ranks of the same thread are grouped, all ranks give the same
 * collectives in the same order. a call that would wait forever fails. */

#include "fake_cuda.h"
#include "number.h"
#include "../../src/backend/cuda/driver.h"

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define FAKE_API __attribute__((visibility("default")))

enum {
  FAKE_MAX_RANKS    = 16,
  FAKE_MAX_CALLS    = 32,
  FAKE_VERSION      = 23203,
  FAKE_WAIT_SECONDS = 10
};

typedef enum FakeResult {
  FAKE_SUCCESS          = 0,
  FAKE_CUDA_ERROR       = 1,
  FAKE_SYSTEM_ERROR     = 2,
  FAKE_INVALID_ARGUMENT = 4,
  FAKE_INVALID_USAGE    = 5,
  FAKE_REMOTE_ERROR     = 6
} FakeResult;

typedef enum FakeCallKind {
  FAKE_CALL_JOIN   = 0,
  FAKE_CALL_LEAVE  = 1,
  FAKE_ALL_REDUCE  = 2,
  FAKE_SCATTER     = 3,
  FAKE_ALL_GATHER  = 4,
  FAKE_BROADCAST   = 5
} FakeCallKind;

typedef struct FakeId {
  char bytes[128];
} FakeId;

typedef struct FakeRankCall {
  struct ncclComm *comm;
  const void      *src;
  void            *dst;
  size_t           count;
  CUstream         stream;
  FakeCallKind     kind;
  int              type;
  int              op;
  int              root;
} FakeRankCall;

typedef struct FakeWorld {
  struct FakeWorld *next;
  struct ncclComm  *comms[FAKE_MAX_RANKS];
  FakeRankCall      calls[FAKE_MAX_RANKS]; /* of the round that is being made */
  FakeId            id;
  uint64_t          round;
  uint32_t          rankCount;
  uint32_t          given; /* calls of this round */
  uint32_t          joined;
  bool              refused;
} FakeWorld;

struct ncclComm {
  FakeWorld *world;
  CUcontext  context;
  CUevent    before;
  CUevent    between;
  uint32_t   rank;
};

/* a round's data, until its last rank has written */
typedef struct FakeRound {
  FakeRankCall calls[FAKE_MAX_RANKS];
  uint8_t     *data[FAKE_MAX_RANKS];
  uint32_t     rankCount;
  uint32_t     left;
} FakeRound;

typedef struct FakePart {
  FakeRound *round;
  uint32_t   rank;
} FakePart;

CUresult cuCtxPushCurrent_v2(CUcontext context);
CUresult cuCtxPopCurrent_v2(CUcontext *context);
CUresult cuEventCreate(CUevent *event, unsigned int flags);
CUresult cuEventDestroy_v2(CUevent event);
CUresult cuEventRecord(CUevent event, CUstream stream);
CUresult cuStreamWaitEvent(CUstream stream, CUevent event, unsigned int flags);

static pthread_mutex_t lock    = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  changed = PTHREAD_COND_INITIALIZER;
static FakeWorld      *worlds;
static uint32_t        idCount;

static __thread FakeRankCall grouped[FAKE_MAX_CALLS];
static __thread uint32_t     groupedCount;
static __thread uint32_t     groupDepth;

static FakeResult
refuse(const char *what) {
  fakeCudaRefuse(what);
  return FAKE_INVALID_USAGE;
}

static GPUTensorDataTypeEXT
typeOf(int type) {
  switch (type) {
    case 2:  return GPU_TENSOR_DATA_TYPE_I32_EXT;
    case 3:  return GPU_TENSOR_DATA_TYPE_U32_EXT;
    case 6:  return GPU_TENSOR_DATA_TYPE_F16_EXT;
    case 9:  return GPU_TENSOR_DATA_TYPE_BF16_EXT;
    default: return GPU_TENSOR_DATA_TYPE_F32_EXT;
  }
}

static size_t
sizeOf(int type) {
  return type <= 1 ? 1u : typeSize(typeOf(type));
}

static uint64_t
srcSize(const FakeRankCall *call, uint32_t rank, uint32_t rankCount) {
  if (call->kind == FAKE_BROADCAST && (uint32_t)call->root != rank)
    return 0u;

  return call->count * sizeOf(call->type) * (call->kind == FAKE_SCATTER ? rankCount : 1u);
}

static uint64_t
dstSize(const FakeRankCall *call, uint32_t rankCount) {
  return call->count * sizeOf(call->type) * (call->kind == FAKE_ALL_GATHER ? rankCount : 1u);
}

static void
readPart(void *context) {
  FakePart *part;
  uint64_t  size;

  part = context;
  size = srcSize(&part->round->calls[part->rank], part->rank, part->round->rankCount);

  if (size > 0u) {
    part->round->data[part->rank] = malloc(size);
    memcpy(part->round->data[part->rank], part->round->calls[part->rank].src, size);
  }

  free(part);
}

static void
writePart(void *context) {
  const FakeRankCall *call;
  FakePart           *part;
  FakeRound          *round;
  uint8_t            *dst;
  double              value;
  uint64_t            size;
  uint64_t            first;
  uint64_t            i;
  uint32_t            rank;

  part  = context;
  round = part->round;
  call  = &round->calls[part->rank];
  size  = call->count * sizeOf(call->type);
  dst   = call->dst;

  if (call->kind == FAKE_ALL_GATHER) {
    for (rank = 0u; rank < round->rankCount; rank++) {
      memcpy(dst + rank * size, round->data[rank], size);
    }
  } else if (call->kind == FAKE_BROADCAST) {
    memcpy(dst, round->data[call->root], size);
  } else {
    first = call->kind == FAKE_SCATTER ? part->rank * call->count : 0u;

    for (i = 0u; i < call->count; i++) {
      value = load(typeOf(call->type), round->data[0], first + i);

      for (rank = 1u; rank < round->rankCount; rank++) {
        value = join(call->op == 2   ? GPU_COLLECTIVE_MAX_EXT
                     : call->op == 3 ? GPU_COLLECTIVE_MIN_EXT : GPU_COLLECTIVE_SUM_EXT,
                     value,
                     load(typeOf(call->type), round->data[rank], first + i));
      }

      store(typeOf(call->type), dst, i, call->op == 4 ? (float)value * (1.0f / (float)round->rankCount) : value);
    }
  }

  if (--round->left == 0u) {
    for (rank = 0u; rank < round->rankCount; rank++) {
      free(round->data[rank]);
    }

    free(round);
  }

  free(part);
}

/* phase 0: each rank's src, once all ranks have come this far. phase 1: each
 * rank's dst, once every src is read */
static bool
givePhase(FakeWorld *world, FakeRound *round, uint32_t phase) {
  FakeAccess    access = {0};
  FakeRankCall *call;
  FakePart     *part;
  CUcontext     context;
  uint32_t      rank;
  uint32_t      other;
  bool          ok;

  ok = true;

  for (rank = 0u; rank < world->rankCount; rank++) {
    (void)cuCtxPushCurrent_v2(world->comms[rank]->context);
    ok = cuEventRecord(phase == 0u ? world->comms[rank]->before : world->comms[rank]->between,
                       round->calls[rank].stream) == CUDA_SUCCESS && ok;
    (void)cuCtxPopCurrent_v2(&context);
  }

  for (rank = 0u; rank < world->rankCount; rank++) {
    call = &round->calls[rank];
    (void)cuCtxPushCurrent_v2(world->comms[rank]->context);

    for (other = 0u; other < world->rankCount; other++) {
      (void)cuStreamWaitEvent(call->stream,
                              phase == 0u ? world->comms[other]->before : world->comms[other]->between,
                              0u);
    }

    part           = malloc(sizeof(*part));
    part->round    = round;
    part->rank     = rank;
    access.address = (uint64_t)(uintptr_t)(phase == 0u ? call->src : call->dst);
    access.size    = phase == 0u ? srcSize(call, rank, world->rankCount) : dstSize(call, world->rankCount);
    access.write   = phase == 1u;
    ok             = fakeCudaWork(call->stream,
                                  phase == 0u ? "library, reading" : "library, writing",
                                  &access,
                                  1000.0 + (double)access.size / 100.0,
                                  phase == 0u ? readPart : writePart,
                                  part) && ok;
    (void)cuCtxPopCurrent_v2(&context);
  }

  return ok;
}

/* the last rank of a round has come. locked */
static void
finishRound(FakeWorld *world) {
  const FakeRankCall *first;
  const FakeRankCall *call;
  FakeRound          *round;
  uint32_t            rank;

  first = &world->calls[0];

  for (rank = 0u; rank < world->rankCount; rank++) {
    call = &world->calls[rank];

    if (call->kind != first->kind || call->count != first->count || call->type != first->type || call->op != first->op
        || call->root != first->root) {
      world->refused = true;
      (void)refuse("the library's ranks were given different collectives");
    }
  }

  if (!world->refused && first->kind >= FAKE_ALL_REDUCE) {
    round            = calloc(1, sizeof(*round));
    round->rankCount = world->rankCount;
    round->left      = world->rankCount;
    memcpy(round->calls, world->calls, sizeof(round->calls));
    world->refused = !givePhase(world, round, 0u) || !givePhase(world, round, 1u);
  }

  world->given = 0u;
  world->round++;
  pthread_cond_broadcast(&changed);
}

/* gives a rank's calls, then waits until all other ranks have given theirs */
static FakeResult
finishCalls(void) {
  struct timespec until;
  FakeWorld      *world;
  uint64_t        rounds[FAKE_MAX_CALLS];
  FakeResult      result;
  uint32_t        count;
  uint32_t        i;

  count        = groupedCount;
  groupedCount = 0u;
  result       = FAKE_SUCCESS;
  clock_gettime(CLOCK_REALTIME, &until);
  until.tv_sec += FAKE_WAIT_SECONDS;
  pthread_mutex_lock(&lock);

  for (i = 0u; i < count; i++) {
    world                               = grouped[i].comm->world;
    rounds[i]                           = world->round;
    world->calls[grouped[i].comm->rank] = grouped[i];

    if (++world->given == world->rankCount)
      finishRound(world);
  }

  for (i = 0u; i < count; i++) {
    world = grouped[i].comm->world;

    while (world->round == rounds[i] && result == FAKE_SUCCESS) {
      if (pthread_cond_timedwait(&changed, &lock, &until) == ETIMEDOUT)
        result = refuse("a rank of the library never gave its part");
    }

    if (world->refused)
      result = FAKE_INVALID_USAGE;
  }

  pthread_mutex_unlock(&lock);

  return result;
}

static FakeResult
give(const FakeRankCall *call) {
  if (!call->comm)
    return refuse("a call to the library without a rank");

  if (fakeCudaRankLost())
    return FAKE_REMOTE_ERROR;

  if (groupedCount == FAKE_MAX_CALLS || fakeCudaContext() != call->comm->context)
    return refuse("a call to the library in another context than its rank's");

  grouped[groupedCount++] = *call;

  return groupDepth == 0u ? finishCalls() : FAKE_SUCCESS;
}

FAKE_API
FakeResult
ncclGetVersion(int *version) {
  const char *other;

  other    = getenv("FAKE_NCCL_VERSION");
  *version = other ? atoi(other) : FAKE_VERSION;

  return FAKE_SUCCESS;
}

FAKE_API
FakeResult
ncclGetUniqueId(FakeId *id) {
  memset(id, 0, sizeof(*id));
  pthread_mutex_lock(&lock);
  snprintf(id->bytes, sizeof(id->bytes), "world %u", ++idCount);
  pthread_mutex_unlock(&lock);

  return FAKE_SUCCESS;
}

FAKE_API
const char*
ncclGetErrorString(FakeResult result) {
  return result == FAKE_REMOTE_ERROR ? "a remote process is gone" : "fake library error";
}

FAKE_API
FakeResult
ncclGroupStart(void) {
  groupDepth++;
  return FAKE_SUCCESS;
}

FAKE_API
FakeResult
ncclGroupEnd(void) {
  if (groupDepth == 0u)
    return refuse("the library's group ended without a start");

  return --groupDepth == 0u ? finishCalls() : FAKE_SUCCESS;
}

FAKE_API
FakeResult
ncclCommInitRank(struct ncclComm **outComm, int rankCount, FakeId id, int rank) {
  FakeRankCall     call = {0};
  struct ncclComm *comm;
  FakeWorld       *world;

  if (rankCount < 1 || rankCount > FAKE_MAX_RANKS || rank < 0 || rank >= rankCount || !fakeCudaContext())
    return FAKE_INVALID_ARGUMENT;

  pthread_mutex_lock(&lock);

  for (world = worlds; world && memcmp(&world->id, &id, sizeof(id)) != 0; world = world->next) {}

  if (!world) {
    world            = calloc(1, sizeof(*world));
    world->id        = id;
    world->rankCount = (uint32_t)rankCount;
    world->next      = worlds;
    worlds           = world;
  }

  if (world->rankCount != (uint32_t)rankCount || world->comms[rank]) {
    pthread_mutex_unlock(&lock);
    return FAKE_INVALID_USAGE;
  }

  comm               = calloc(1, sizeof(*comm));
  comm->world        = world;
  comm->rank         = (uint32_t)rank;
  comm->context      = fakeCudaContext();
  world->comms[rank] = comm;
  world->joined++;
  pthread_mutex_unlock(&lock);
  (void)cuEventCreate(&comm->before, 0u);
  (void)cuEventCreate(&comm->between, 0u);

  *outComm  = comm;
  call.comm = comm;
  call.kind = FAKE_CALL_JOIN;

  return give(&call);
}

FAKE_API
FakeResult
ncclCommFinalize(struct ncclComm *comm) {
  const FakeRankCall call = {.comm = comm, .kind = FAKE_CALL_LEAVE};
  CUcontext          context;
  FakeResult         result;

  (void)cuCtxPushCurrent_v2(comm->context);
  result = give(&call);
  (void)cuCtxPopCurrent_v2(&context);

  return result;
}

FAKE_API
FakeResult
ncclCommDestroy(struct ncclComm *comm) {
  FakeWorld **link;
  FakeWorld  *world;

  (void)cuEventDestroy_v2(comm->before);
  (void)cuEventDestroy_v2(comm->between);
  pthread_mutex_lock(&lock);
  world = comm->world;

  if (--world->joined == 0u) {
    for (link = &worlds; *link != world; link = &(*link)->next) {}

    *link = world->next;
    free(world);
  }

  pthread_mutex_unlock(&lock);
  free(comm);

  return FAKE_SUCCESS;
}

FAKE_API
FakeResult
ncclCommAbort(struct ncclComm *comm) {
  return ncclCommDestroy(comm);
}

FAKE_API
FakeResult
ncclCommGetAsyncError(struct ncclComm *comm, FakeResult *error) {
  (void)comm;
  *error = fakeCudaRankLost() ? FAKE_REMOTE_ERROR : FAKE_SUCCESS;

  return FAKE_SUCCESS;
}

FAKE_API
FakeResult
ncclAllReduce(const void *src, void *dst, size_t count, int type, int op, struct ncclComm *comm, CUstream stream) {
  const FakeRankCall call = {
    .comm   = comm,
    .src    = src,
    .dst    = dst,
    .count  = count,
    .stream = stream,
    .kind   = FAKE_ALL_REDUCE,
    .type   = type,
    .op     = op
  };

  return give(&call);
}

FAKE_API
FakeResult
ncclReduceScatter(const void *src, void *dst, size_t count, int type, int op, struct ncclComm *comm, CUstream stream) {
  const FakeRankCall call = {
    .comm   = comm,
    .src    = src,
    .dst    = dst,
    .count  = count,
    .stream = stream,
    .kind   = FAKE_SCATTER,
    .type   = type,
    .op     = op
  };

  return give(&call);
}

FAKE_API
FakeResult
ncclAllGather(const void *src, void *dst, size_t count, int type, struct ncclComm *comm, CUstream stream) {
  const FakeRankCall call = {
    .comm   = comm,
    .src    = src,
    .dst    = dst,
    .count  = count,
    .stream = stream,
    .kind   = FAKE_ALL_GATHER,
    .type   = type
  };

  return give(&call);
}

FAKE_API
FakeResult
ncclBroadcast(const void *src, void *dst, size_t count, int type, int root, struct ncclComm *comm, CUstream stream) {
  const FakeRankCall call = {
    .comm   = comm,
    .src    = src,
    .dst    = dst,
    .count  = count,
    .stream = stream,
    .kind   = FAKE_BROADCAST,
    .type   = type,
    .root   = root
  };

  return give(&call);
}
