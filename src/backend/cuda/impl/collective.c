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

/* a collective's plan on streams: a lane is a stream of the group's, a mark
 * an event, and a step one copy or one launch. all of it is given at once,
 * the devices do the rest among themselves. */

#include "../group.h"

#include "kernels/reduce_ptx.inc"

enum {
  CUDA_REDUCE_BLOCK_SIZE  = 256u, /* the kernels' workgroup */
  CUDA_REDUCE_VECTOR      = 4u,   /* elements a thread takes */
  CUDA_REDUCE_PARAM_COUNT = GPU_COLLECTIVE_FAN * 2u + 1u,
  CUDA_LIBRARY_ERROR      = 1 /* the library's number for a failed driver call */
};

typedef struct GPUCudaReduceKernel {
  const char              *name;
  const char              *ptx;
  uint64_t                 ptxSize;
  GPUTensorDataTypeEXT     dataType;
  GPUCollectiveReduceOpEXT reduceOp;
} GPUCudaReduceKernel;

/* reduce.usl's */
typedef struct GPUCudaReducePush {
  uint32_t count;
  uint32_t sources;
  uint32_t targets;
  float    scale;
} GPUCudaReducePush;

typedef struct GPUCudaCollective {
  CUfunction   *functions; /* each rank's kernel */
  CUdeviceptr  *addresses; /* the plan's refs */
  GPUCudaStage **stages;   /* a step's copy goes through, or NULL */
  uint32_t     *owners;    /* the rank a mark is recorded by */
  bool         *follows;   /* a step's lane was last on something else than its stage */
  uint32_t      elementBytes;
  float         scale;
  CUevent       marks[];
} GPUCudaCollective;

#define CUDA_REDUCE_KERNEL(name, ptx, type, op) \
  {name, ptx, sizeof(ptx) - 1u, GPU_TENSOR_DATA_TYPE_##type##_EXT, GPU_COLLECTIVE_##op##_EXT}

static const GPUCudaReduceKernel cudaReduceKernels[CUDA_REDUCE_KERNEL_COUNT] = {
  CUDA_REDUCE_KERNEL("sum_f32",  cuda__sumF32,  F32,  SUM),
  CUDA_REDUCE_KERNEL("sum_f16",  cuda__sumF16,  F16,  SUM),
  CUDA_REDUCE_KERNEL("sum_bf16", cuda__sumBF16, BF16, SUM),
  CUDA_REDUCE_KERNEL("sum_u32",  cuda__sumU32,  U32,  SUM),
  CUDA_REDUCE_KERNEL("min_f32",  cuda__minF32,  F32,  MIN),
  CUDA_REDUCE_KERNEL("min_i32",  cuda__minI32,  I32,  MIN),
  CUDA_REDUCE_KERNEL("min_u32",  cuda__minU32,  U32,  MIN),
  CUDA_REDUCE_KERNEL("max_f32",  cuda__maxF32,  F32,  MAX),
  CUDA_REDUCE_KERNEL("max_i32",  cuda__maxI32,  I32,  MAX),
  CUDA_REDUCE_KERNEL("max_u32",  cuda__maxU32,  U32,  MAX)
};

/* the index of the kernel for the collective's elements, or
 * CUDA_REDUCE_KERNEL_COUNT. one that only moves data takes it as words */
static uint32_t
cuda__reduceKernel(const GPUCollectiveEXT *collective) {
  GPUCollectiveReduceOpEXT op;
  GPUTensorDataTypeEXT     type;
  uint32_t                 i;

  op   = collective->reduceOp == GPU_COLLECTIVE_AVERAGE_EXT ? GPU_COLLECTIVE_SUM_EXT : collective->reduceOp;
  type = collective->dataType;

  if (!collective->reduces
      || (type == GPU_TENSOR_DATA_TYPE_I32_EXT && op == GPU_COLLECTIVE_SUM_EXT)) {
    op   = GPU_COLLECTIVE_SUM_EXT;
    type = GPU_TENSOR_DATA_TYPE_U32_EXT;
  }

  for (i = 0u; i < CUDA_REDUCE_KERNEL_COUNT; i++) {
    if (cudaReduceKernels[i].dataType == type && cudaReduceKernels[i].reduceOp == op)
      break;
  }

  return i;
}

/* the group's lock is held */
static CUresult
cuda__createLane(GPUCUDA *driver, CUcontext context, GPUCudaLane *lane, bool kernels) {
  CUstream stream;
  CUevent  order;
  CUresult result;
  int      least;
  int      greatest;

  if ((result = driver->ctxPushCurrent(context)) != CUDA_SUCCESS)
    return result;

  /* a reduction is short and others wait for it: its blocks go before the
   * ones a long kernel still has to start */
  if (kernels && driver->streamCreateWithPriority && driver->ctxGetStreamPriorityRange
      && driver->ctxGetStreamPriorityRange(&least, &greatest) == CUDA_SUCCESS) {
    result = driver->streamCreateWithPriority(&stream, CU_STREAM_NON_BLOCKING, greatest);
  } else {
    result = driver->streamCreate(&stream, CU_STREAM_NON_BLOCKING);
  }

  if (result == CUDA_SUCCESS && (result = driver->eventCreate(&order, CU_EVENT_DISABLE_TIMING)) != CUDA_SUCCESS)
    (void)driver->streamDestroy(stream);

  if (result == CUDA_SUCCESS) {
    lane->context = context;
    lane->stream  = stream;
    lane->order   = order;
  }

  cuda_pop(driver);

  return result;
}

/* the lanes the plan runs on, the kernel on the ranks that launch it, and the
 * library if it is the one that runs it */
static GPUResult
cuda__prepareDevices(GPUCollectiveEXT *collective) {
  const GPUCollectiveStep *step;
  GPUDeviceGroupCuda      *group;
  GPUCudaCollective       *native;
  GPUCudaGroupDevice      *device;
  GPUCudaLane             *lane;
  CUresult                 result;
  GPUResult                ready;
  uint32_t                 kernel;
  uint32_t                 rank;
  uint32_t                 i;

  group  = cuda_group(collective->group);
  native = collective->_priv;
  kernel = cuda__reduceKernel(collective);

  if (collective->plan.algorithm == GPU_COLLECTIVE_LIBRARY_EXT && !group->comms
      && (ready = cuda_joinWorld(group, NULL)) != GPU_OK) {
    return ready;
  }

  for (i = 0u; i < collective->plan.stepCount; i++) {
    step   = &collective->plan.steps[i];
    rank   = step->lane / GPU_COLLECTIVE_LANES;
    device = &group->devices[rank];
    lane   = &device->lanes[step->lane % GPU_COLLECTIVE_LANES];

    if (!lane->stream) {
      result = cuda__createLane(group->driver,
                                cuda_device(collective->group->devices[rank])->context,
                                lane,
                                step->lane % GPU_COLLECTIVE_LANES == 0u);

      if (result != CUDA_SUCCESS) {
        cuda_report(collective->group->devices[rank], result, "collective lane");
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (!step->kernel)
      continue;

    if (!device->functions[kernel]) {
      if (!device->modules[kernel])
        device->modules[kernel] = cuda_createModule(collective->group->devices[rank],
                                                    cudaReduceKernels[kernel].ptx,
                                                    cudaReduceKernels[kernel].ptxSize);

      if (!device->modules[kernel]
          || cuda_getModuleFunction(device->modules[kernel], cudaReduceKernels[kernel].name, &device->functions[kernel])
               != CUDA_SUCCESS) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    native->functions[rank] = device->functions[kernel];
  }

  return GPU_OK;
}

static GPUResult
cuda__resolveRefs(GPUCollectiveEXT *collective) {
  const GPUCollectiveRank *rank;
  const GPUCollectiveStep *step;
  const GPUCollectiveRef  *ref;
  GPUBufferCuda           *buffer;
  GPUDeviceGroupCuda      *group;
  GPUCudaCollective       *native;
  uint64_t                 offset;
  uint32_t                 previous[GPU_DEVICE_GROUP_MAX_DEVICES * GPU_COLLECTIVE_LANES] = {0};
  GPUResult                result;
  uint32_t                 self;
  uint32_t                 i;

  group  = cuda_group(collective->group);
  native = collective->_priv;

  for (i = 0u; i < collective->plan.refCount; i++) {
    ref    = &collective->plan.refs[i];
    rank   = &collective->ranks[ref->rank];
    buffer = ref->space == GPU_COLLECTIVE_SPACE_SRC ? rank->info.src->_priv
             : ref->space == GPU_COLLECTIVE_SPACE_DST ? rank->info.dst->_priv : rank->scratch->_priv;
    offset = ref->space == GPU_COLLECTIVE_SPACE_SRC ? rank->info.srcOffset
             : ref->space == GPU_COLLECTIVE_SPACE_DST ? rank->info.dstOffset : 0u;

    /* the device's own memory only: what peers reach */
    if (!buffer || buffer->group || buffer->host || buffer->externalMemory)
      return GPU_ERROR_UNSUPPORTED;

    if (ref->space != GPU_COLLECTIVE_SPACE_SRC)
      cuda_forgetContents(buffer);

    native->addresses[i] = buffer->address + offset + ref->offset;
  }

  for (i = 0u; i < collective->plan.stepCount; i++) {
    step = &collective->plan.steps[i];
    ref  = &collective->plan.refs[step->firstRef];
    self = step->lane / GPU_COLLECTIVE_LANES;

    if (!step->kernel && collective->plan.algorithm != GPU_COLLECTIVE_LIBRARY_EXT
        && (!cuda_reaches(group, self, ref[0].rank) || !cuda_reaches(group, self, ref[1].rank))
        && (result = cuda_groupStage(group, ref[0].rank, ref[1].rank, &native->stages[i])) != GPU_OK) {
      return result;
    }

    if (previous[step->lane] > 0u && native->stages[i])
      native->follows[i] = native->stages[previous[step->lane] - 1u] != native->stages[i];

    previous[step->lane] = i + 1u;
  }

  return GPU_OK;
}

static GPUResult
cuda__createMarks(GPUCollectiveEXT *collective) {
  const GPUCollectivePlan *plan;
  GPUCudaCollective       *native;
  GPUCUDA                 *driver;
  CUresult                 result;
  uint32_t                 i;

  plan   = &collective->plan;
  native = collective->_priv;
  driver = cuda_group(collective->group)->driver;

  for (i = 0u; i < plan->rankCount; i++) {
    native->owners[i] = i;
  }

  for (i = 0u; i < plan->stepCount; i++) {
    if (plan->steps[i].mark != GPU_COLLECTIVE_NO_MARK)
      native->owners[plan->steps[i].mark] = plan->steps[i].lane / GPU_COLLECTIVE_LANES;
  }

  for (i = 0u; i < plan->markCount; i++) {
    if (cuda_push(driver, cuda_device(collective->group->devices[native->owners[i]])->context) != GPU_OK)
      return GPU_ERROR_BACKEND_FAILURE;

    result = driver->eventCreate(&native->marks[i], CU_EVENT_DISABLE_TIMING);
    cuda_pop(driver);

    if (result != CUDA_SUCCESS) {
      cuda_report(collective->group->devices[native->owners[i]], result, "collective event");
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  return GPU_OK;
}

GPUResult
cuda_createCollective(GPUCollectiveEXT *collective) {
  const GPUCollectivePlan *plan;
  GPUDeviceGroupCuda      *group;
  GPUCudaCollective       *native;
  uint8_t                 *memory;
  GPUResult                result;

  plan  = &collective->plan;
  group = cuda_group(collective->group);

  /* 8-byte items first, so all of them are aligned */
  memory = calloc(1,
                  sizeof(*native) + plan->markCount * sizeof(native->marks[0])
                    + plan->refCount * sizeof(native->addresses[0]) + plan->stepCount * sizeof(native->stages[0])
                    + plan->rankCount * sizeof(native->functions[0]) + plan->markCount * sizeof(native->owners[0])
                    + plan->stepCount * sizeof(native->follows[0]));

  if (!memory)
    return GPU_ERROR_OUT_OF_MEMORY;

  native                = (GPUCudaCollective *)(void *)memory;
  native->addresses     = (CUdeviceptr *)(void *)&native->marks[plan->markCount];
  native->stages        = (GPUCudaStage **)(void *)&native->addresses[plan->refCount];
  native->functions     = (CUfunction *)(void *)&native->stages[plan->stepCount];
  native->owners        = (uint32_t *)(void *)&native->functions[plan->rankCount];
  native->follows       = (bool *)(void *)&native->owners[plan->markCount];
  native->elementBytes  = collective->reduces && (collective->dataType == GPU_TENSOR_DATA_TYPE_F16_EXT
                                                  || collective->dataType == GPU_TENSOR_DATA_TYPE_BF16_EXT) ? 2u : 4u;
  native->scale         = collective->reduceOp == GPU_COLLECTIVE_AVERAGE_EXT ? 1.0f / (float)plan->rankCount : 1.0f;
  collective->_priv     = native;

  result = cuda__resolveRefs(collective);

  if (result == GPU_OK) {
    cuda_lock(&group->lock);
    result = cuda__prepareDevices(collective);
    cuda_unlock(&group->lock);
  }

  if (result == GPU_OK)
    result = cuda__createMarks(collective);

  if (result != GPU_OK)
    cuda_destroyCollective(collective);

  return result;
}

void
cuda_destroyCollective(GPUCollectiveEXT *collective) {
  GPUCudaCollective *native;
  GPUCUDA           *driver;
  uint32_t           i;

  native = collective->_priv;
  driver = cuda_group(collective->group)->driver;

  for (i = 0u; i < collective->plan.markCount; i++) {
    if (native->marks[i]
        && cuda_push(driver, cuda_device(collective->group->devices[native->owners[i]])->context) == GPU_OK) {
      (void)driver->eventDestroy(native->marks[i]);
      cuda_pop(driver);
    }
  }

  free(native);
  collective->_priv = NULL;
}

void
cuda_destroyCollectiveObjects(GPUDeviceGroupCuda *group) {
  GPUCudaGroupDevice *device;
  GPUCudaLane        *lane;
  uint32_t            i;
  uint32_t            j;

  for (i = 0u; i < group->deviceCount; i++) {
    device = &group->devices[i];

    for (j = 0u; j < GPU_COLLECTIVE_LANES; j++) {
      lane = &device->lanes[j];

      if (lane->stream && cuda_push(group->driver, lane->context) == GPU_OK) {
        (void)group->driver->streamSynchronize(lane->stream);
        (void)group->driver->streamDestroy(lane->stream);
        (void)group->driver->eventDestroy(lane->order);
        cuda_pop(group->driver);
      }
    }

    for (j = 0u; j < CUDA_REDUCE_KERNEL_COUNT; j++) {
      cuda_releaseModule(device->modules[j]);
    }
  }
}

static CUresult
cuda__launchReduce(GPUCUDA                 *driver,
                   const GPUCudaCollective *native,
                   const GPUCollectiveStep *step,
                   CUfunction               function,
                   CUstream                 stream,
                   bool                     remote) {
  CUlaunchConfig    config;
  void             *parameters[CUDA_REDUCE_PARAM_COUNT];
  GPUCudaReducePush push;
  CUdeviceptr      *addresses;
  uint32_t          i;

  addresses    = &native->addresses[step->firstRef];
  push.count   = (uint32_t)(step->size / native->elementBytes);
  push.sources = step->sourceCount;
  push.targets = step->targetCount;
  push.scale   = step->last ? native->scale : 1.0f;

  /* the ones the kernel doesn't use are set all the same */
  for (i = 0u; i < GPU_COLLECTIVE_FAN; i++) {
    parameters[i]                      = &addresses[i < step->sourceCount ? i : 0u];
    parameters[GPU_COLLECTIVE_FAN + i] = &addresses[step->sourceCount + (i < step->targetCount ? i : 0u)];
  }

  parameters[GPU_COLLECTIVE_FAN * 2u] = &push;

  config.gridDimX       = (push.count + CUDA_REDUCE_BLOCK_SIZE * CUDA_REDUCE_VECTOR - 1u)
                          / (CUDA_REDUCE_BLOCK_SIZE * CUDA_REDUCE_VECTOR);
  config.gridDimY       = 1u;
  config.gridDimZ       = 1u;
  config.blockDimX      = CUDA_REDUCE_BLOCK_SIZE;
  config.blockDimY      = 1u;
  config.blockDimZ      = 1u;
  config.sharedMemBytes = 0u;
  config.stream         = stream;

  return cuda_launch(driver, &config, NULL, function, parameters, remote);
}

static CUresult
cuda__runSteps(GPUCollectiveEXT *collective) {
  const GPUCollectivePlan *plan;
  const GPUCollectiveStep *step;
  const GPUCudaCollective *native;
  const CUdeviceptr       *addresses;
  const GPUCudaLane       *lane;
  GPUDeviceGroupCuda      *group;
  GPUCudaStage            *stage;
  GPUCUDA                 *driver;
  CUstream                 stream;
  CUresult                 result;
  uint32_t                 current;
  uint32_t                 rank;
  uint32_t                 i;
  uint32_t                 j;

  plan    = &collective->plan;
  native  = collective->_priv;
  group   = cuda_group(collective->group);
  driver  = group->driver;
  result  = CUDA_SUCCESS;
  current = UINT32_MAX;

  for (i = 0u; i < plan->stepCount && result == CUDA_SUCCESS; i++) {
    step      = &plan->steps[i];
    addresses = &native->addresses[step->firstRef];
    rank      = step->lane / GPU_COLLECTIVE_LANES;
    lane      = &group->devices[rank].lanes[step->lane % GPU_COLLECTIVE_LANES];

    if (rank != current) {
      if (current != UINT32_MAX)
        cuda_pop(driver);

      current = UINT32_MAX;

      if ((result = driver->ctxPushCurrent(lane->context)) != CUDA_SUCCESS)
        break;

      current = rank;
    }

    stage  = native->stages[i];
    stream = stage ? stage->outStream : lane->stream;

    for (j = 0u; j < step->waitCount && result == CUDA_SUCCESS; j++) {
      result = driver->streamWaitEvent(stream, native->marks[plan->waits[step->firstWait + j]], 0u);
    }

    /* two copies on the same stage are in order by themselves, and can be on
     * their way at once: the later one reads nothing the earlier one writes */
    if (native->follows[i] && result == CUDA_SUCCESS
        && (result = driver->eventRecord(lane->order, lane->stream)) == CUDA_SUCCESS) {
      result = driver->streamWaitEvent(stream, lane->order, 0u);
    }

    if (result == CUDA_SUCCESS) {
      result = step->kernel ? cuda__launchReduce(driver,
                                                  native,
                                                  step,
                                                  native->functions[rank],
                                                  stream,
                                                  cuda_device(collective->group->devices[rank])->remoteDomain)
               : stage      ? cuda_stageCopy(driver, lane->stream, stage, addresses[1], addresses[0], step->size)
                            : driver->memcpyAsync(addresses[1], addresses[0], (size_t)step->size, stream);
    }

    if (result == CUDA_SUCCESS && step->mark != GPU_COLLECTIVE_NO_MARK)
      result = driver->eventRecord(native->marks[step->mark], lane->stream);
  }

  if (current != UINT32_MAX)
    cuda_pop(driver);

  return result;
}

/* every rank's part to the library at once, between its waits and its mark */
static GPUResult
cuda__runLibrary(GPUCollectiveEXT *collective) {
  const GPUCollectivePlan *plan;
  const GPUCollectiveStep *step;
  const GPUCudaCollective *native;
  const CUdeviceptr       *addresses;
  const GPUCudaLane       *lane;
  GPUDeviceGroupCuda      *group;
  GPUCUDA                 *driver;
  CUresult                 result;
  GPUResult                ready;
  int                      error;
  uint32_t                 i;
  uint32_t                 j;

  plan   = &collective->plan;
  native = collective->_priv;
  group  = cuda_group(collective->group);
  driver = group->driver;
  error  = 0;

  if ((ready = cuda_worldBegin(group)) != GPU_OK)
    return ready;

  for (i = 0u; i < plan->stepCount && error == 0; i++) {
    step      = &plan->steps[i];
    addresses = &native->addresses[step->firstRef];
    lane      = &group->devices[i].lanes[0];
    result    = CUDA_SUCCESS;

    if (driver->ctxPushCurrent(lane->context) != CUDA_SUCCESS) {
      error = CUDA_LIBRARY_ERROR;
      break;
    }

    for (j = 0u; j < step->waitCount && result == CUDA_SUCCESS; j++) {
      result = driver->streamWaitEvent(lane->stream, native->marks[plan->waits[step->firstWait + j]], 0u);
    }

    /* without a src its dst is there twice */
    error = result != CUDA_SUCCESS ? CUDA_LIBRARY_ERROR
                                   : cuda_worldGive(collective,
                                                    i,
                                                    addresses[0],
                                                    addresses[step->sourceCount],
                                                    step->size,
                                                    native->elementBytes,
                                                    lane->stream);
    cuda_pop(driver);
  }

  if ((ready = cuda_worldEnd(group, i < plan->stepCount ? i : plan->stepCount - 1u, error)) != GPU_OK)
    return ready;

  /* what the library was given is on the streams only now */
  for (i = 0u; i < plan->stepCount && ready == GPU_OK; i++) {
    lane = &group->devices[i].lanes[0];

    if ((ready = cuda_push(driver, lane->context)) != GPU_OK)
      break;

    if (driver->eventRecord(native->marks[plan->steps[i].mark], lane->stream) != CUDA_SUCCESS)
      ready = GPU_ERROR_BACKEND_FAILURE;

    cuda_pop(driver);
  }

  return ready;
}

/* a part of it was given and will not be finished: nothing of it may still
 * run when the caller hears of it */
static void
cuda__abandon(GPUCollectiveEXT *collective) {
  GPUDeviceGroupCuda *group;
  GPUQueueCuda       *queue;
  GPUCudaLane        *lane;
  uint32_t            i;
  uint32_t            j;

  group = cuda_group(collective->group);

  for (i = 0u; i < group->deviceCount; i++) {
    queue = cuda_queue(collective->ranks[i].info.queue);

    if (cuda_push(group->driver, queue->context) != GPU_OK)
      continue;

    for (j = 0u; j < GPU_COLLECTIVE_LANES; j++) {
      if ((lane = &group->devices[i].lanes[j])->stream)
        (void)group->driver->streamSynchronize(lane->stream);
    }

    (void)group->driver->streamSynchronize(queue->stream);
    cuda_pop(group->driver);
  }
}

GPUResult
cuda_submitCollective(GPUCollectiveEXT *collective, const GPUCollectiveRankSubmitEXT *submits) {
  const GPUCollectivePlan *plan;
  GPUDeviceGroupCuda      *group;
  GPUCudaCollective       *native;
  GPUCollectiveRank       *rank;
  CUresult                 result;
  GPUResult                ready;
  uint32_t                 finished;
  uint32_t                 i;
  bool                     local;

  plan     = &collective->plan;
  group    = cuda_group(collective->group);
  native   = collective->_priv;
  local    = !deviceGroupRemote(collective->group);
  ready    = GPU_OK;
  result   = CUDA_SUCCESS;
  finished = 0u;

  for (i = 0u; i < plan->rankCount && ready == GPU_OK; i++) {
    ready = cuda_queueCheck(cuda_queue(collective->ranks[i].info.queue), submits ? &submits[i] : NULL);
  }

  if (ready == GPU_OK) {
    for (i = 0u; i < plan->rankCount && result == CUDA_SUCCESS; i++) {
      result = cuda_queueStart(cuda_queue(collective->ranks[i].info.queue),
                               submits ? &submits[i] : NULL,
                               native->marks[i]);
    }

    if (result == CUDA_SUCCESS) {
      cuda_lock(&group->laneLock);

      /* the library's kernels wait for each other too. a world's order between
       * processes is its caller's: one here must not wait for another's there */
      if (local)
        cuda_orderLock();

      if (plan->algorithm == GPU_COLLECTIVE_LIBRARY_EXT) {
        ready = cuda__runLibrary(collective);
      } else {
        result = cuda__runSteps(collective);
      }

      if (local)
        cuda_orderUnlock();

      cuda_unlock(&group->laneLock);
    }

    while (finished < plan->rankCount && result == CUDA_SUCCESS && ready == GPU_OK) {
      rank   = &collective->ranks[finished];
      result = cuda_queueFinish(cuda_queue(rank->info.queue),
                                submits ? &submits[finished] : NULL,
                                cuda_command(rank->command),
                                native->marks,
                                &plan->waits[plan->ends[finished].firstWait],
                                plan->ends[finished].waitCount);

      if (result == CUDA_SUCCESS)
        finished++;
    }

    if (result != CUDA_SUCCESS || ready != GPU_OK) {
      ready = ready != GPU_OK ? ready : GPU_ERROR_BACKEND_FAILURE;
      cuda__abandon(collective);
      (void)cuda_checkWorld(collective->group); /* tells what happened to it */
      cuda_report(collective->group->devices[finished], result, "collective submission");
    }
  }

  for (i = finished; i < plan->rankCount; i++) {
    finishCommandBuffer(collective->ranks[i].command, cuda_recycleCommand, ready);
  }

  for (i = 0u; i < plan->rankCount; i++) {
    collective->ranks[i].command = NULL;
  }

  return ready;
}
