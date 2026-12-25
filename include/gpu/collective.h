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

#ifndef gpu_collective_h
#define gpu_collective_h
#ifdef __cplusplus
extern "C" {
#endif

#include "buffer.h"
#include "cmdqueue.h"
#include "device-group.h"
#include "tensor.h"

/* an exchange of data in which every device of a group takes part, a rank
 * each (and with a world, every device of it): planned once for its buffers, submitted as often as needed. it runs
 * beside what the devices compute: copies on lanes of their own, reductions
 * as kernels. */
typedef struct GPUCollectiveEXT GPUCollectiveEXT;

/* a block is elementCount elements */
typedef enum GPUCollectiveOpEXT {
  GPU_COLLECTIVE_ALL_REDUCE_EXT     = 0, /* src: a block. dst: all ranks' blocks reduced to one */
  GPU_COLLECTIVE_ALL_GATHER_EXT     = 1, /* src: a block. dst: each rank's block, in their order */
  GPU_COLLECTIVE_REDUCE_SCATTER_EXT = 2, /* src: a block for each rank. dst: the rank's own, reduced over all */
  GPU_COLLECTIVE_BROADCAST_EXT      = 3  /* src: a block, the root's (others have none). dst: that block */
} GPUCollectiveOpEXT;

typedef enum GPUCollectiveReduceOpEXT {
  GPU_COLLECTIVE_SUM_EXT     = 0,
  GPU_COLLECTIVE_AVERAGE_EXT = 1, /* floats */
  GPU_COLLECTIVE_MIN_EXT     = 2, /* 32-bit elements */
  GPU_COLLECTIVE_MAX_EXT     = 3  /* 32-bit elements */
} GPUCollectiveReduceOpEXT;

typedef enum GPUCollectiveAlgorithmEXT {
  GPU_COLLECTIVE_AUTO_EXT     = 0, /* by what lies between the devices, and the size. LIBRARY for other processes' */
  GPU_COLLECTIVE_DIRECT_EXT   = 1, /* each pair at once. a reduction needs directAccess between all of them */
  GPU_COLLECTIVE_RING_EXT     = 2, /* from each device to the next, in the order of the best links */
  GPU_COLLECTIVE_LIBRARY_EXT  = 3, /* the devices' vendor's own library, where it is installed */
  /* an all-reduce of up to 4 MB in one kernel on each device: it sends its
   * values to the others' memory, and waits there for theirs as it runs. the
   * soonest done where the data is small, as nothing goes back and forth. while
   * another's queue isn't there yet, it holds a small part of its device. up to
   * 8 devices, a link between all of them. it reduces in the order of the ranks */
  GPU_COLLECTIVE_EXCHANGE_EXT = 4
} GPUCollectiveAlgorithmEXT;

/* the queue orders the rank's part: it comes after what was submitted there
 * before, and what is submitted later comes after it. for work to go on
 * meanwhile, give it a queue other than the work's. */
typedef struct GPUCollectiveRankEXT {
  GPUQueue  *queue;
  GPUBuffer *src;
  GPUBuffer *dst;
  uint64_t   srcOffset;
  uint64_t   dstOffset;
} GPUCollectiveRankEXT;

typedef struct GPUCollectiveCreateInfoEXT {
  GPUChainedStruct            chain;
  const char                 *label;
  const GPUCollectiveRankEXT *pRanks; /* one for each of the group's devices, in its order */
  uint64_t                    elementCount;
  uint64_t                    chunkSizeBytes; /* the most a step moves at once, 0: chosen */
  GPUCollectiveOpEXT          op;
  GPUTensorDataTypeEXT        dataType; /* reduced: F32, F16, BF16, I32, U32 */
  GPUCollectiveReduceOpEXT    reduceOp;
  GPUCollectiveAlgorithmEXT   algorithm;
  uint32_t                    root; /* a broadcast's, a rank of the world if there is one */
} GPUCollectiveCreateInfoEXT;

/* a rank's src and dst don't overlap, unless they are the same bytes: all of
 * an all-reduce's or a root's, and the rank's own block where one of them
 * holds a block for each rank. reductions take buffers of usage STORAGE and
 * offsets of 16 bytes (the blocks of a reduce-scatter as well); the others
 * COPY_SRC and COPY_DST, at any offset. the buffers and queues outlive the
 * collective.
 * the ranks end with the same bits: each element is reduced once, or by all
 * of them in the same order.
 * GPU_ERROR_UNSUPPORTED: the algorithm needs directAccess, links or a library
 * that isn't there, or doesn't reach other processes, or can't reduce the
 * type or as much */
GPU_EXPORT
GPUResult
GPUCreateCollectiveEXT(GPUDeviceGroupEXT                *group,
                       const GPUCollectiveCreateInfoEXT *info,
                       GPUCollectiveEXT                **outCollective);

/* once its last submit has finished */
GPU_EXPORT
void
GPUDestroyCollectiveEXT(GPUCollectiveEXT *collective);

typedef struct GPUCollectiveRankSubmitEXT {
  const GPUQueueSemaphoreWait   *pWaits;   /* before the rank's src is read or its dst written */
  const GPUQueueSemaphoreSignal *pSignals; /* the rank's dst is complete and its src free */
  GPUFence                      *fence;    /* optional, the same for the host */
  uint32_t                       waitCount;
  uint32_t                       signalCount;
} GPUCollectiveRankSubmitEXT;

/* gives every rank's part to the devices. pRanks: one for each rank, or NULL
 * where the queues' own order is enough. signals are given in the order of
 * the ranks. a collective is submitted from one thread at a time; its next
 * submit may come before the last one has finished. */
GPU_EXPORT
GPUResult
GPUSubmitCollectiveEXT(GPUCollectiveEXT *collective, const GPUCollectiveRankSubmitEXT *pRanks);

#ifdef __cplusplus
}
#endif
#endif /* gpu_collective_h */
