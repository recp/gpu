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

#ifndef fake_cuda_h
#define fake_cuda_h

/* a CUDA driver without a GPU: devices, links, streams and events in virtual
 * time. copies move real memory and kernels are C functions the test gives,
 * so results can be checked; the driver itself checks what a real one leaves
 * to luck: two steps on the same bytes with no order between them, a peer's
 * memory touched without access, a stream used outside its context, kernels
 * that wait for each other where one can't start, host memory or a texture
 * freed under a copy, a copy the host doesn't wait for from memory that isn't
 * pinned.
 *
 * its times come from the links' widths and say what overlaps what. they are
 * not a prediction of any device's speed.
 */

#include <stdbool.h>
#include <stdint.h>

enum {
  FAKE_MAX_DEVICES  = 16,
  FAKE_MAX_PARAMS   = 32,
  FAKE_MAX_ACCESSES = 20,
  FAKE_HOST         = -1, /* pinned host memory, as a device */
  /* a stream's that starts before all others; it is noted, and changes no time */
  FAKE_FIRST_PRIORITY = -5
};

typedef struct FakeTopology {
  uint32_t deviceCount;
  uint32_t links[FAKE_MAX_DEVICES][FAKE_MAX_DEVICES];    /* fabric links that join a pair directly */
  uint32_t switchLinks;                                  /* each device's links to one switch */
  bool     peer[FAKE_MAX_DEVICES][FAKE_MAX_DEVICES];     /* the pair can reach each other */
  uint32_t rank[FAKE_MAX_DEVICES][FAKE_MAX_DEVICES];     /* the driver's performance rank */
  uint32_t distance[FAKE_MAX_DEVICES][FAKE_MAX_DEVICES]; /* NVML's topology level */
  double   linkBytesPerNs;                               /* a fabric link's, each way */
  double   busBytesPerNs;                                /* a device's bus, each way */
  uint32_t peerLimit;                                    /* 0: none */
  uint32_t copyEngines;                                  /* copies at once on a device, 0: 4 */
  /* the queues a device's streams share, each done with one thing before the next. 0: as many as streams */
  uint32_t channels;
  int      computeMajor;                                 /* 0: 9.0 */
  int      computeMinor;
  uint32_t maxCluster;   /* the most groups that fit in one, as on a share of a device. 0: 8 */
  bool     noManagement;  /* NVML isn't there */
  bool     noStreamFrees; /* a stream can't free memory */
} FakeTopology;

typedef struct FakeAccess {
  uint64_t address;
  uint64_t size;
  bool     write;
  bool     shared; /* by kernels that run at once, and none of them minds */
} FakeAccess;

/* one launch: its parameters by value, as the PTX entry declares them */
typedef struct FakeCall {
  const char *text;                    /* the entry's PTX */
  const void *params[FAKE_MAX_PARAMS];
  uint32_t    paramSizes[FAKE_MAX_PARAMS];
  uint32_t    paramCount;
  uint32_t    grid[3];
  uint32_t    block[3];
  uint32_t    cluster[3]; /* 0: launched without one */
  FakeAccess  accesses[FAKE_MAX_ACCESSES];
  uint32_t    accessCount;
  double      nanoseconds; /* its time beside its transfers */
  double      taking;      /* ... and after it is ready */
} FakeCall;

/* describe names what the launch reads and writes, before it runs; run does
 * it. of kernels that wait for each other as they run, send is what one gives
 * the others, once its transfers are done (false: on top of what one of them
 * hasn't taken yet), and until ready it doesn't end: only a kernel that comes
 * or a word that the host writes can make it so */
typedef struct FakeKernel {
  const char *name;
  void (*describe)(FakeCall *call);
  void (*run)(FakeCall *call);
  bool (*send)(FakeCall *call);
  bool (*ready)(FakeCall *call);
  uint32_t cluster[3]; /* as if the entry were compiled for one; 0: what its PTX says */
} FakeKernel;

/* what the fake encoder makes of a matrix: the start of a CUtensorMap */
typedef struct FakeTensorMap {
  uint64_t address;
  uint64_t rowBytes;
  uint64_t columns;
  uint64_t rows;
  uint64_t layerBytes;
  uint64_t layers; /* 0: it has two dimensions */
  uint32_t box[2];
  uint32_t bits;
} FakeTensorMap;

typedef enum FakeOpKind {
  FAKE_OP_COPY   = 0,
  FAKE_OP_KERNEL = 1,
  FAKE_OP_RECORD = 2,
  FAKE_OP_WAIT   = 3,
  FAKE_OP_FILL   = 4,
  FAKE_OP_FREE   = 5
} FakeOpKind;

typedef struct FakeOp {
  FakeOpKind  kind;
  int         device; /* the stream's */
  int         priority;
  uint32_t    stream;
  int         srcDevice; /* a copy's */
  int         dstDevice;
  uint64_t    bytes;
  double      start; /* ns, virtual */
  double      end;
  const char *name; /* a kernel's */
  bool        remote; /* launched in the domain of those whose stores leave the device */
} FakeOp;

void
fakeCudaSetTopology(const FakeTopology *topology);
void
fakeCudaAddKernel(const FakeKernel *kernel);
/* held, what streams are given runs only at fakeCudaRun (or when the host
 * asks for a result), so a test sees one timeline of all of it */
void
fakeCudaHold(bool hold);
void
fakeCudaRun(void);
/* a clock for a host that takes no time itself: runs what was given and tells
 * the devices' time */
double
fakeCudaSeconds(void);
/* what ran since the last clear, in the order it was given */
const FakeOp*
fakeCudaOps(uint32_t *outCount);
void
fakeCudaClearOps(void);
/* rules broken so far; the first is printed when it happens */
uint32_t
fakeCudaErrors(void);
/* another value for a word of the tables whose names start with prefix, in the
 * modules loaded from now on; a word past their end cuts them to value words.
 * prefix NULL: they are as they were compiled */
void
fakeCudaSetTableWord(const char *prefix, uint32_t word, uint32_t value);
/* whether the last module loaded has text in it */
bool
fakeCudaLoaded(const char *text);
/* driver calls that allocate, make objects or wait for the device */
uint32_t
fakeCudaSlowCalls(void);
/* times the host waited for all a stream was given, since the last clear */
uint32_t
fakeCudaStreamWaits(void);
/* the time of the host that gives the work, in the ops' ns: past all it waited
 * for, and maybe before what it gave ends. runs nothing */
double
fakeCudaHostTime(void);
/* pinned memory can be had count more times, UINT32_MAX: always */
void
fakeCudaLimitPinned(uint32_t count);
/* what the last array made has in a level, rows and then images without gaps. outBytes: all of it */
const uint8_t*
fakeCudaArrayData(uint32_t level, uint64_t *outBytes);
/* objects not destroyed and memory not freed yet */
uint32_t
fakeCudaLive(void);

/* the management library's view of the same devices (fake_nvml.c) */
const FakeTopology*
fakeCudaTopology(void);

/* what another library does on a stream of the current context: it touches
 * access, and run(context) is done at its end */
bool
fakeCudaWork(void             *stream,
             const char       *name,
             const FakeAccess *access,
             double            nanoseconds,
             void            (*run)(void *context),
             void             *context);
void*
fakeCudaContext(void);
/* a rule of that library is broken */
void
fakeCudaRefuse(const char *what);

/* the launch after count more is refused */
void
fakeCudaFailLaunch(uint32_t count);
/* the next copy is */
void
fakeCudaFailCopy(void);
/* the next free that a stream does */
void
fakeCudaFailFree(void);
/* the next two streams are made at once: neither call returns before the other's is made */
void
fakeCudaMeetStreams(void);
/* what a device has left for cuMemAlloc and arrays, as of now. UINT64_MAX: no end of it */
void
fakeCudaLimitMemory(uint64_t bytes);
/* frees that wait for all there is */
uint32_t
fakeCudaFrees(void);
/* the memory of a texture or surface object's array, for a kernel's describe */
FakeAccess
fakeCudaObject(uint64_t object, bool write);
/* the texture and surface objects there are */
uint32_t
fakeCudaObjects(void);
/* called once, right after the next launch of a kernel that waits for others:
 * what other threads could do before the next of them is given */
void
fakeCudaBetween(void (*call)(void *context), void *context);

/* for the collectives library (fake_nccl.c): from now on every world has lost a rank */
void
fakeCudaLoseRank(void);
bool
fakeCudaRankLost(void);

/* helpers for topologies */
void
fakeTopologySwitch(FakeTopology *topology, uint32_t deviceCount, uint32_t switchLinks);
void
fakeTopologyBus(FakeTopology *topology, uint32_t deviceCount, bool peers);

#endif /* fake_cuda_h */
