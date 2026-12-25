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

/* collectives over devices of other processes, and the vendor's own ones
 * within one: its library is loaded the first time either is asked for, if it
 * is installed. a rank's part goes on the rank's stream like any other work,
 * so what is around it stays the same. */

#include "../group.h"

#if !defined(_WIN32) && !defined(WIN32)
#  include <dlfcn.h>
#endif

typedef enum NCCLResult {
  NCCL_SUCCESS     = 0,
  NCCL_IN_PROGRESS = 7
} NCCLResult;

typedef enum NCCLDataType {
  NCCL_UINT8    = 1,
  NCCL_INT32    = 2,
  NCCL_UINT32   = 3,
  NCCL_FLOAT16  = 6,
  NCCL_FLOAT32  = 7,
  NCCL_BFLOAT16 = 9
} NCCLDataType;

typedef enum NCCLReduceOp {
  NCCL_SUM     = 0,
  NCCL_MAX     = 2,
  NCCL_MIN     = 3,
  NCCL_AVERAGE = 4
} NCCLReduceOp;

enum {
  NCCL_FIRST_VERSION = 21000 /* 2.10: averages and bfloats */
};

/* passed by value */
typedef struct NCCLUniqueId {
  char bytes[128];
} NCCLUniqueId;

_Static_assert(sizeof(NCCLUniqueId) == sizeof(GPUDeviceWorldIdEXT), "a world's id is the library's");
_Static_assert(sizeof(NCCLResult) == sizeof(int) && sizeof(NCCLDataType) == sizeof(int)
                 && sizeof(NCCLReduceOp) == sizeof(int), "the library's enums are ints");

typedef struct NCCL {
  NCCLResult (*getVersion)(int *version);
  NCCLResult (*getUniqueId)(NCCLUniqueId *id);
  const char *(*getErrorString)(NCCLResult result);
  NCCLResult (*groupStart)(void);
  NCCLResult (*groupEnd)(void);
  NCCLResult (*commInitRank)(GPUCudaComm *comm, int rankCount, NCCLUniqueId id, int rank);
  NCCLResult (*commFinalize)(GPUCudaComm comm); /* or NULL: since 2.14 */
  NCCLResult (*commDestroy)(GPUCudaComm comm);
  NCCLResult (*commAbort)(GPUCudaComm comm);
  NCCLResult (*commGetAsyncError)(GPUCudaComm comm, NCCLResult *error);
  NCCLResult (*allReduce)(const void  *src,
                          void        *dst,
                          size_t       count,
                          NCCLDataType type,
                          NCCLReduceOp op,
                          GPUCudaComm  comm,
                          CUstream     stream);
  NCCLResult (*reduceScatter)(const void  *src,
                              void        *dst,
                              size_t       dstCount,
                              NCCLDataType type,
                              NCCLReduceOp op,
                              GPUCudaComm  comm,
                              CUstream     stream);
  NCCLResult
  (*allGather)(const void *src, void *dst, size_t srcCount, NCCLDataType type, GPUCudaComm comm, CUstream stream);
  NCCLResult (*broadcast)(const void  *src,
                          void        *dst,
                          size_t       count,
                          NCCLDataType type,
                          int          root,
                          GPUCudaComm  comm,
                          CUstream     stream);
} NCCL;

#if defined(_WIN32) || defined(WIN32)

/* there is none */
static const NCCL*
nccl__library(void) {
  return NULL;
}

#else

static NCCL           nccl;
static bool           ncclLoaded;
static pthread_once_t ncclOnce = PTHREAD_ONCE_INIT;

/* never closed: it has threads of its own */
static void
nccl__load(void) {
  void *library;
  int   version;

  if (!(library = dlopen("libnccl.so.2", RTLD_NOW | RTLD_LOCAL)))
    return;

  nccl.getVersion        = (void *)dlsym(library, "ncclGetVersion");
  nccl.getUniqueId       = (void *)dlsym(library, "ncclGetUniqueId");
  nccl.getErrorString    = (void *)dlsym(library, "ncclGetErrorString");
  nccl.groupStart        = (void *)dlsym(library, "ncclGroupStart");
  nccl.groupEnd          = (void *)dlsym(library, "ncclGroupEnd");
  nccl.commInitRank      = (void *)dlsym(library, "ncclCommInitRank");
  nccl.commFinalize      = (void *)dlsym(library, "ncclCommFinalize");
  nccl.commDestroy       = (void *)dlsym(library, "ncclCommDestroy");
  nccl.commAbort         = (void *)dlsym(library, "ncclCommAbort");
  nccl.commGetAsyncError = (void *)dlsym(library, "ncclCommGetAsyncError");
  nccl.allReduce         = (void *)dlsym(library, "ncclAllReduce");
  nccl.reduceScatter     = (void *)dlsym(library, "ncclReduceScatter");
  nccl.allGather         = (void *)dlsym(library, "ncclAllGather");
  nccl.broadcast         = (void *)dlsym(library, "ncclBroadcast");

  ncclLoaded = nccl.getVersion && nccl.getUniqueId && nccl.getErrorString && nccl.groupStart && nccl.groupEnd
               && nccl.commInitRank && nccl.commDestroy && nccl.commAbort && nccl.commGetAsyncError && nccl.allReduce
               && nccl.reduceScatter && nccl.allGather && nccl.broadcast
               && nccl.getVersion(&version) == NCCL_SUCCESS && version >= NCCL_FIRST_VERSION;
}

static const NCCL*
nccl__library(void) {
  (void)pthread_once(&ncclOnce, nccl__load);

  return ncclLoaded ? &nccl : NULL;
}

#endif

static void
nccl__report(const NCCL *library, GPUDevice *device, NCCLResult result, GPUResult meaning, const char *what) {
  char        message[256];
  const char *detail;

  detail = library->getErrorString(result);
  snprintf(message, sizeof(message), "NCCL %s failed: %s (%d)", what, detail ? detail : "error", (int)result);
  deviceReportError(device,
                    GPU_DEVICE_ERROR_BACKEND,
                    GPU_DEVICE_LOST_REASON_UNKNOWN,
                    meaning,
                    message);
}

GPUResult
cuda_createWorldId(GPUDevice *device, GPUDeviceWorldIdEXT *outId) {
  const NCCL  *library;
  NCCLUniqueId id;
  NCCLResult   result;

  if (!(library = nccl__library()))
    return GPU_ERROR_UNSUPPORTED;

  if ((result = library->getUniqueId(&id)) != NCCL_SUCCESS) {
    nccl__report(library, device, result, GPU_ERROR_BACKEND_FAILURE, "id");
    return GPU_ERROR_BACKEND_FAILURE;
  }

  memcpy(outId, &id, sizeof(*outId));

  return GPU_OK;
}

/* gives up what is in flight, and the world with it. error: a rank's, told
 * once no lock is held (cuda_checkWorld) */
static void
cuda__loseWorld(const NCCL *library, GPUDeviceGroupCuda *group, uint32_t rank, NCCLResult error) {
  uint32_t i;

  for (i = 0u; i < group->deviceCount; i++) {
    if (group->comms[i] && cuda_push(group->driver, cuda_device(group->group->devices[i])->context) == GPU_OK) {
      (void)library->commAbort(group->comms[i]);
      cuda_pop(group->driver);
    }

    group->comms[i] = NULL;
  }

  group->worldLost  = true;
  group->worldRank  = rank;
  group->worldError = (int)error;
}

/* one thread for all ranks here: only grouped calls don't wait for each other */
GPUResult
cuda_joinWorld(GPUDeviceGroupCuda *group, const GPUDeviceWorldIdEXT *world) {
  const NCCL  *library;
  NCCLUniqueId id;
  NCCLResult   result;
  NCCLResult   ended;
  uint32_t     i;

  if (!(library = nccl__library()))
    return GPU_ERROR_UNSUPPORTED;

  if (world) {
    memcpy(&id, world, sizeof(id));
    result = NCCL_SUCCESS;
  } else {
    result = library->getUniqueId(&id);
  }

  if (result == NCCL_SUCCESS && !(group->comms = calloc(group->deviceCount, sizeof(group->comms[0]))))
    return GPU_ERROR_OUT_OF_MEMORY;

  if (result == NCCL_SUCCESS && (result = library->groupStart()) == NCCL_SUCCESS) {
    for (i = 0u; i < group->deviceCount && result == NCCL_SUCCESS; i++) {
      if (cuda_push(group->driver, cuda_device(group->group->devices[i])->context) != GPU_OK)
        break;

      result = library->commInitRank(&group->comms[i],
                                     (int)group->group->rankCount,
                                     id,
                                     (int)(group->group->firstRank + i));
      cuda_pop(group->driver);
    }

    ended  = library->groupEnd();
    result = result == NCCL_SUCCESS ? ended : result;

    if (result == NCCL_SUCCESS && i == group->deviceCount)
      return GPU_OK;
  }

  nccl__report(library, group->group->devices[0], result, GPU_ERROR_BACKEND_FAILURE, "world");

  if (group->comms)
    cuda__loseWorld(library, group, 0u, NCCL_SUCCESS);

  free(group->comms);
  group->comms     = NULL;
  group->worldLost = false;

  return GPU_ERROR_BACKEND_FAILURE;
}

void
cuda_leaveWorld(GPUDeviceGroupCuda *group) {
  const NCCL *library;
  uint32_t    i;

  if (!group->comms)
    return;

  library = nccl__library();

  /* every rank of a machine takes part in the end, so these go together as well */
  if (!group->worldLost && library->commFinalize && library->groupStart() == NCCL_SUCCESS) {
    for (i = 0u; i < group->deviceCount; i++) {
      (void)library->commFinalize(group->comms[i]);
    }

    (void)library->groupEnd();
  }

  for (i = 0u; i < group->deviceCount && !group->worldLost; i++) {
    (void)library->commDestroy(group->comms[i]);
  }

  free(group->comms);
  group->comms = NULL;
}

GPUResult
cuda_checkWorld(GPUDeviceGroupEXT *handle) {
  const NCCL         *library;
  GPUDeviceGroupCuda *group;
  NCCLResult          result;
  NCCLResult          error;
  uint32_t            rank;
  uint32_t            i;
  bool                lost;

  group   = cuda_group(handle);
  library = nccl__library();
  cuda_lock(&group->laneLock);

  for (i = 0u; group->comms && !group->worldLost && i < group->deviceCount; i++) {
    error  = NCCL_SUCCESS;
    result = library->commGetAsyncError(group->comms[i], &error);
    error  = result == NCCL_SUCCESS ? error : result;

    if (error != NCCL_SUCCESS && error != NCCL_IN_PROGRESS)
      cuda__loseWorld(library, group, i, error);
  }

  lost              = group->worldLost;
  rank              = group->worldRank;
  error             = (NCCLResult)group->worldError;
  group->worldError = (int)NCCL_SUCCESS;
  cuda_unlock(&group->laneLock);

  if (error != NCCL_SUCCESS)
    nccl__report(library, handle->devices[rank], error, GPU_ERROR_DEVICE_LOST, "world");

  return lost ? GPU_ERROR_DEVICE_LOST : GPU_OK;
}

GPUResult
cuda_worldBegin(GPUDeviceGroupCuda *group) {
  if (group->worldLost)
    return GPU_ERROR_DEVICE_LOST;

  return nccl__library()->groupStart() == NCCL_SUCCESS ? GPU_OK : GPU_ERROR_BACKEND_FAILURE;
}

static NCCLDataType
nccl__dataType(GPUTensorDataTypeEXT type) {
  switch (type) {
    case GPU_TENSOR_DATA_TYPE_F16_EXT:  return NCCL_FLOAT16;
    case GPU_TENSOR_DATA_TYPE_BF16_EXT: return NCCL_BFLOAT16;
    case GPU_TENSOR_DATA_TYPE_I32_EXT:  return NCCL_INT32;
    case GPU_TENSOR_DATA_TYPE_U32_EXT:  return NCCL_UINT32;
    default:                            return NCCL_FLOAT32;
  }
}

static NCCLReduceOp
nccl__reduceOp(GPUCollectiveReduceOpEXT op) {
  switch (op) {
    case GPU_COLLECTIVE_AVERAGE_EXT: return NCCL_AVERAGE;
    case GPU_COLLECTIVE_MIN_EXT:     return NCCL_MIN;
    case GPU_COLLECTIVE_MAX_EXT:     return NCCL_MAX;
    default:                         return NCCL_SUM;
  }
}

int
cuda_worldGive(GPUCollectiveEXT *collective,
               uint32_t          rank,
               CUdeviceptr       src,
               CUdeviceptr       dst,
               uint64_t          size,
               uint32_t          elementBytes,
               CUstream          stream) {
  const NCCL  *library;
  const void  *from;
  void        *to;
  GPUCudaComm  comm;
  NCCLDataType type;
  NCCLReduceOp op;
  NCCLResult   result;

  library = nccl__library();
  comm    = cuda_group(collective->group)->comms[rank];
  from    = (const void *)(uintptr_t)src;
  to      = (void *)(uintptr_t)dst;
  type    = nccl__dataType(collective->dataType);
  op      = nccl__reduceOp(collective->reduceOp);

  switch (collective->op) {
    case GPU_COLLECTIVE_ALL_REDUCE_EXT:
      result = library->allReduce(from, to, (size_t)(size / elementBytes), type, op, comm, stream);
      break;

    case GPU_COLLECTIVE_REDUCE_SCATTER_EXT:
      result = library->reduceScatter(from, to, (size_t)(size / elementBytes), type, op, comm, stream);
      break;

    case GPU_COLLECTIVE_ALL_GATHER_EXT:
      result = library->allGather(from, to, (size_t)size, NCCL_UINT8, comm, stream);
      break;

    default:
      result = library->broadcast(from, to, (size_t)size, NCCL_UINT8, (int)collective->root, comm, stream);
      break;
  }

  return (int)result;
}

GPUResult
cuda_worldEnd(GPUDeviceGroupCuda *group, uint32_t rank, int error) {
  const NCCL *library;
  NCCLResult  result;

  library = nccl__library();
  result  = library->groupEnd();

  if (error != (int)NCCL_SUCCESS)
    result = (NCCLResult)error;

  if (result == NCCL_SUCCESS)
    return GPU_OK;

  /* the other processes' ranks may wait for these ones now */
  cuda__loseWorld(library, group, rank, result);

  return GPU_ERROR_DEVICE_LOST;
}
