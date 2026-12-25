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

#ifndef gpu_collective_plan_h
#define gpu_collective_plan_h

#include "../common.h"
#include <gpu/collective.h>

/* a collective as steps for a backend to run: each a kernel or a copy on one
 * of a rank's lanes. a lane's steps follow each other; what else a step has
 * to come after are marks, which it waits for. nothing here knows a device. */

enum {
  GPU_COLLECTIVE_FAN     = 8u,  /* the most sources of a kernel, and targets */
  GPU_COLLECTIVE_LANES   = 8u,  /* a rank's: the first for kernels, the others for copies */
  GPU_COLLECTIVE_ALIGN   = 16u, /* what a kernel's sources and targets start at */
  GPU_COLLECTIVE_LINK    = 64u, /* a pair's cost over one link of its own. what costs more shares its devices' bus */
  GPU_COLLECTIVE_FAR     = 1u << 16, /* a pair of this cost and more: copies only */
  GPU_COLLECTIVE_WORDS   = 3u,  /* of data in an EXCHANGE's four: the last one is the round's number */
  GPU_COLLECTIVE_TURNS   = 2u,
  GPU_COLLECTIVE_NO_MARK = UINT32_MAX
};

typedef enum GPUCollectiveSpace {
  GPU_COLLECTIVE_SPACE_SRC     = 0,
  GPU_COLLECTIVE_SPACE_DST     = 1,
  GPU_COLLECTIVE_SPACE_SCRATCH = 2
} GPUCollectiveSpace;

typedef struct GPUCollectiveRef {
  uint64_t offset;
  uint32_t rank;
  uint32_t space;
} GPUCollectiveRef;

typedef struct GPUCollectiveStep {
  uint64_t size;     /* bytes of each source and target */
  uint32_t firstRef; /* the sources, then the targets */
  uint32_t firstWait;
  uint32_t mark; /* its own, for others to wait for */
  uint32_t lane; /* rank * GPU_COLLECTIVE_LANES + the rank's lane */
  uint16_t waitCount;
  uint8_t  sourceCount;
  uint8_t  targetCount;
  bool     kernel; /* or a copy, from one source to one target; or with LIBRARY, a rank's whole part. an
                    * EXCHANGE has one kernel for each rank: its source is the rank's src, its targets the rank's
                    * dst, then each rank's scratch where this one's values go, its own from the start */
  bool     last;   /* of a block's reduction: an average is scaled here */
} GPUCollectiveStep;

typedef struct GPUCollectiveEnd {
  uint32_t firstWait;
  uint32_t waitCount;
} GPUCollectiveEnd;

typedef struct GPUCollectivePlan {
  GPUCollectiveStep        *steps;
  GPUCollectiveRef         *refs;
  uint32_t                 *waits; /* marks */
  GPUCollectiveEnd         *ends;  /* what a rank's memory is last used by, for each rank */
  uint64_t                  scratchBytes; /* each rank's */
  uint64_t                  chunkBytes;
  uint64_t                  slotBytes; /* EXCHANGE: what a rank has of another's scratch, for each of two turns */
  uint32_t                  rankCount;
  uint32_t                  stepCount;
  uint32_t                  refCount;
  uint32_t                  waitCount;
  uint32_t                  markCount; /* the first rankCount are the ranks' starts */
  GPUCollectiveAlgorithmEXT algorithm;
} GPUCollectivePlan;

typedef struct GPUCollectivePlanInfo {
  const uint32_t           *costs;      /* [from * rankCount + to]: the way from one's memory to another */
  uint64_t                  blockBytes;
  uint64_t                  chunkBytes; /* 0: chosen */
  uint64_t                  inPlace;    /* a bit for each rank whose own block is in its dst already */
  uint32_t                  rankCount;
  uint32_t                  root;       /* LIBRARY: may be none of these ranks */
  GPUCollectiveOpEXT        op;
  GPUCollectiveAlgorithmEXT algorithm;
  bool                      fabric;     /* links wide enough for larger chunks */
  bool                      kernelCopy; /* kernels can move the blocks: all are aligned words */
  bool                      exchange;   /* a kernel sees what one on another device stores while both run */
} GPUCollectivePlanInfo;

/* GPU_ERROR_UNSUPPORTED: the algorithm needs a reach some pair doesn't have */
GPU_HIDE
GPUResult
collectivePlan(const GPUCollectivePlanInfo *info, GPUCollectivePlan *plan);

GPU_HIDE
void
collectivePlanFree(GPUCollectivePlan *plan);

#endif /* gpu_collective_plan_h */
