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

#include "../common.h"

#include <string.h>

void
cuda_forgetContents(GPUBufferCuda *buffer) {
  /* most have none: leave their line alone */
  if (cuda_contentsSize(buffer) == 0u)
    return;

#if defined(_WIN32) || defined(WIN32)
  InterlockedExchange((volatile LONG *)&buffer->contentsSize, 0);
#else
  __atomic_store_n(&buffer->contentsSize, 0u, __ATOMIC_RELAXED);
#endif
}

uint32_t
cuda_contentsSize(const GPUBufferCuda *buffer) {
#if defined(_WIN32) || defined(WIN32)
  return *(const volatile uint32_t *)&buffer->contentsSize;
#else
  return __atomic_load_n(&buffer->contentsSize, __ATOMIC_RELAXED);
#endif
}

bool
cuda_allocHost(GPUDeviceCuda *native, uint64_t size, void **outHost, CUdeviceptr *outAddress) {
  GPUCUDA *driver;
  void    *host;

  driver = native->driver;
  host   = NULL;

  if (!driver->memHostAlloc || !driver->memFreeHost || !driver->memHostGetDevicePointer
      || cuda_push(driver, native->context) != GPU_OK) {
    return false;
  }

  /* portable: the other devices of a group reach it too */
  if (driver->memHostAlloc(&host,
                           (size_t)size,
                           CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP) != CUDA_SUCCESS) {
    host = NULL;
  } else if (driver->memHostGetDevicePointer(outAddress, host, 0u) != CUDA_SUCCESS) {
    (void)driver->memFreeHost(host);
    host = NULL;
  }

  cuda_pop(driver);
  *outHost = host;

  return host != NULL;
}

static bool
cuda__working(const GPUDeviceCuda *native) {
  const GPURetireQueue *retire;
  uint32_t              i;

  for (i = 0u; i < native->queueCount; i++) {
    retire = &native->queues[i].queue._retire;

    if (gpuRetireLoad(&retire->given) > gpuRetireLoad(&retire->done))
      return true;
  }

  return false;
}

/* the stream that frees, or NULL: nothing needed it yet */
static CUstream
cuda__madeFreeStream(GPUDeviceCuda *native) {
#if defined(_WIN32) || defined(WIN32)
  return InterlockedCompareExchangePointer((void *volatile *)&native->freeStream, NULL, NULL);
#else
  return __atomic_load_n(&native->freeStream, __ATOMIC_ACQUIRE);
#endif
}

static CUstream
cuda__freeStream(GPUDeviceCuda *native) {
  CUstream stream;
  CUstream seen;

  seen = cuda__madeFreeStream(native);

  if (seen || native->driver->streamCreate(&stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
    return seen;

#if defined(_WIN32) || defined(WIN32)
  seen = InterlockedCompareExchangePointer((void *volatile *)&native->freeStream, stream, NULL);
#else
  (void)__atomic_compare_exchange_n(&native->freeStream, &seen, stream, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#endif

  if (!seen)
    return stream;

  /* another thread's was first */
  (void)native->driver->streamDestroy(stream);

  return seen;
}

/* cuMemFree can wait for all the work of the context, here often on a queue's
 * completion thread, whose next fences would be late. a stream's free waits
 * for what is before it on the stream: nothing, on one of its own */
void
cuda_freeMemory(GPUDeviceCuda *native, CUdeviceptr address) {
  CUstream stream;

  if (native->streamFrees && cuda__working(native) && (stream = cuda__freeStream(native))
      && native->driver->memFreeAsync(address, stream) == CUDA_SUCCESS) {
    return;
  }

  (void)native->driver->memFree(address);
}

void
cuda_reclaimMemory(GPUDeviceCuda *native) {
  CUstream stream;

  cuda_trimResourcePool(native, false);

  if ((stream = cuda__madeFreeStream(native)))
    (void)native->driver->streamSynchronize(stream);
}

/* host memory for what the host reads (HOST_READ), or for what only it can
 * write (COPY_SRC and nothing else): copies have no transfer of their own
 * between the two. false: neither, or there is none */
static bool
cuda__placeHost(GPUDeviceCuda *device, const GPUBufferCreateInfo *info, GPUBufferCuda *native) {
  if (info->usage == GPU_BUFFER_USAGE_COPY_SRC) {
    if (cuda_poolAllocate(device, CUDA_POOL_HOST, info->sizeBytes, native))
      return true;
  } else if ((info->usage & GPU_BUFFER_USAGE_HOST_READ) == 0u) {
    return false;
  }

  return cuda_allocHost(device, info->sizeBytes, &native->host, &native->address);
}

static GPUResult
cuda_createBuffer(GPUDevice                 *__restrict device,
                  const GPUBufferCreateInfo *__restrict info,
                  GPUBuffer                **__restrict outBuffer) {
  GPUDeviceCuda      *deviceNative;
  GPUBufferCuda      *native;
  GPUBuffer          *buffer;
  GPUBufferUsageFlags allowedUsage;
  CUresult            result;
  uint32_t            contentsSize;

  if (!device || !info || !outBuffer || info->sizeBytes > SIZE_MAX) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  allowedUsage = (GPUBufferUsageFlags)((uint32_t)GPU_BUFFER_USAGE_UNIFORM
                                       | (uint32_t)GPU_BUFFER_USAGE_STORAGE
                                       | (uint32_t)GPU_BUFFER_USAGE_COPY_SRC
                                       | (uint32_t)GPU_BUFFER_USAGE_COPY_DST
                                       | (uint32_t)GPU_BUFFER_USAGE_INDIRECT
                                       | (uint32_t)GPU_BUFFER_USAGE_DEVICE_ADDRESS_EXT
                                       | (uint32_t)GPU_BUFFER_USAGE_HOST_READ);

  if ((info->usage & ~allowedUsage) != 0u) {
    return GPU_ERROR_UNSUPPORTED;
  }

  *outBuffer   = NULL;
  deviceNative = cuda_device(device);

  if (!deviceNative) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  /* a tensor map is made from the numbers its kernel will read, so uniform data stays here too. so do the counts of
   * indirect dispatches that no kernel writes */
  contentsSize = 0u;

  if (info->sizeBytes <= CUDA_MAX_UNIFORM_COPY_BYTES
      && ((deviceNative->tensorMaps && (info->usage & GPU_BUFFER_USAGE_UNIFORM) != 0u)
          || (info->usage & (GPU_BUFFER_USAGE_INDIRECT | GPU_BUFFER_USAGE_STORAGE)) == GPU_BUFFER_USAGE_INDIRECT)
      && (info->usage & (GPU_BUFFER_USAGE_DEVICE_ADDRESS_EXT | GPU_BUFFER_USAGE_HOST_READ)) == 0u) {
    contentsSize = (uint32_t)info->sizeBytes;
  }

  buffer = calloc(1, sizeof(*buffer));
  native = calloc(1, sizeof(*native) + contentsSize);

  if (!buffer || !native) {
    free(native);
    free(buffer);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  native->driver       = deviceNative->driver;
  native->contentsSize = contentsSize;

  if (cuda__placeHost(deviceNative, info, native)
      || cuda_poolAllocate(deviceNative, CUDA_POOL_DEVICE, info->sizeBytes, native)) {
    buffer->_priv       = native;
    buffer->_gpuAddress = native->address;
    *outBuffer          = buffer;
    return GPU_OK;
  }

  if (cuda_push(native->driver, deviceNative->context) != GPU_OK) {
    free(native);
    free(buffer);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  result = native->driver->memAlloc(&native->address, (size_t)info->sizeBytes);

  if (result == CUDA_ERROR_OUT_OF_MEMORY) {
    cuda_reclaimMemory(deviceNative);
    result = native->driver->memAlloc(&native->address, (size_t)info->sizeBytes);
  }

  cuda_pop(native->driver);

  if (result != CUDA_SUCCESS) {
    cuda_report(device, result, "buffer allocation");
    free(native);
    free(buffer);
    return result == CUDA_ERROR_OUT_OF_MEMORY ? GPU_ERROR_OUT_OF_MEMORY : GPU_ERROR_BACKEND_FAILURE;
  }

  buffer->_priv       = native;
  buffer->_gpuAddress = native->address;
  *outBuffer          = buffer;

  return GPU_OK;
}

static void
cuda__freeBuffer(void *context, void *owner) {
  GPUDeviceCuda *device;
  GPUBufferCuda *native;

  device = context;
  native = owner;

  if (cuda_push(device->driver, device->context) == GPU_OK) {
    if (native->host) {
      (void)device->driver->memFreeHost(native->host);
    } else if (native->externalMemory) {
      /* what is mapped from it goes by cuMemFree and before it */
      (void)device->driver->memFree(native->address);
      (void)device->driver->destroyExternalMemory(native->externalMemory);
    } else {
      cuda_freeMemory(device, native->address);
    }

    cuda_pop(device->driver);
  }

  free(native);
}

static void
cuda_destroyBuffer(GPUBuffer *__restrict buffer) {
  GPUBufferCuda *native;
  GPUDeviceCuda *device;

  native = buffer ? buffer->_priv : NULL;
  device = buffer ? cuda_device(buffer->device) : NULL;

  if (!native || !device || native->group) {
    free(native);
  } else if (native->poolBlock) {
    cuda_poolRelease(device, native);
  } else {
    cuda_endWrites(device);
    gpuRetire(&device->retire, device->queueList, device->queueCount, &native->retired, native, cuda__freeBuffer);
  }

  free(buffer);
}

static GPUResult
cuda_writeBuffer(GPUQueue   *__restrict queue,
                 GPUBuffer  *__restrict buffer,
                 uint64_t               dstOffset,
                 const void *__restrict data,
                 uint64_t               sizeBytes) {
  GPUBufferCuda *native;
  GPUQueueCuda  *queueNative;
  CUresult       result;

  native      = buffer ? buffer->_priv : NULL;
  queueNative = cuda_queue(queue);

  if (!native || !queueNative || sizeBytes > SIZE_MAX
      || native->address > UINT64_MAX - dstOffset) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  cuda_queueLock(queueNative);

  if (cuda_push(queueNative->driver, queueNative->context) != GPU_OK) {
    cuda_queueUnlock(queueNative);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  result = cuda_uploadBuffer(queueNative, native->address + dstOffset, data, (size_t)sizeBytes);

  /* under the lock: a launch after it in the stream finds the copy like this, one before it was given already */
  if (result != CUDA_SUCCESS) {
    cuda_forgetContents(native);
  } else if (cuda_contentsSize(native) > 0u) {
    memcpy(native->contents + dstOffset, data, (size_t)sizeBytes);
  }

  cuda_pop(queueNative->driver);
  cuda_queueUnlock(queueNative);

  if (result != CUDA_SUCCESS) {
    cuda_report(queue->_device, result, "buffer upload");
    return GPU_ERROR_BACKEND_FAILURE;
  }

  return GPU_OK;
}

static GPUResult
cuda_readBuffer(GPUQueue  *__restrict queue,
                GPUBuffer *__restrict buffer,
                uint64_t              srcOffset,
                void      *__restrict outData,
                uint64_t              sizeBytes) {
  GPUBufferCuda *native;
  GPUQueueCuda  *queueNative;
  CUresult       result;

  native      = buffer ? buffer->_priv : NULL;
  queueNative = cuda_queue(queue);

  if (!native || !queueNative || sizeBytes > SIZE_MAX
      || native->address > UINT64_MAX - srcOffset) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  cuda_queueLock(queueNative);
  cuda_drainQueue(queueNative);

  if (cuda_push(queueNative->driver, queueNative->context) != GPU_OK) {
    cuda_queueUnlock(queueNative);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if ((result = cuda_heldFailure(queueNative)) == CUDA_SUCCESS)
    result = queueNative->driver->streamSynchronize(queueNative->stream);

  if (result == CUDA_SUCCESS && native->host) {
    memcpy(outData, (const uint8_t *)native->host + srcOffset, (size_t)sizeBytes);
  } else if (result == CUDA_SUCCESS) {
    result = queueNative->driver->memcpyDtoH(outData,
                                             native->address + srcOffset,
                                             (size_t)sizeBytes);
  }

  cuda_pop(queueNative->driver);
  cuda_queueUnlock(queueNative);

  if (result != CUDA_SUCCESS) {
    cuda_report(queue->_device, result, "buffer readback");
    return GPU_ERROR_BACKEND_FAILURE;
  }

  return GPU_OK;
}

static void*
cuda_bufferContents(GPUBuffer *__restrict buffer) {
  GPUBufferCuda *native;

  native = buffer ? buffer->_priv : NULL;

  return native ? native->host : NULL;
}

void
cuda_initBuffer(GPUBufferApi *api) {
  api->create   = cuda_createBuffer;
  api->destroy  = cuda_destroyBuffer;
  api->write    = cuda_writeBuffer;
  api->read     = cuda_readBuffer;
  api->contents = cuda_bufferContents;
}
