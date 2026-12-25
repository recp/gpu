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

/* HOST_READ: pinned host memory mapped into the device's address space, so
 * copies land where the host reads them with no transfer of its own */

static bool
cuda__allocHostRead(GPUDeviceCuda *device, uint64_t sizeBytes, GPUBufferCuda *native) {
  GPUCUDA *driver;
  void    *host;

  driver = native->driver;
  host   = NULL;

  if (!driver->memHostAlloc || !driver->memFreeHost || !driver->memHostGetDevicePointer
      || cuda_push(driver, device->context) != GPU_OK) {
    return false;
  }

  /* portable: the other devices of a group reach it too */
  if (driver->memHostAlloc(&host,
                           (size_t)sizeBytes,
                           CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP) == CUDA_SUCCESS
      && driver->memHostGetDevicePointer(&native->address, host, 0u) != CUDA_SUCCESS) {
    (void)driver->memFreeHost(host);
    host = NULL;
  }

  cuda_pop(driver);
  native->host = host;

  return host != NULL;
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

  /* a tensor map is made from the numbers its kernel will read, so uniform data stays here too */
  contentsSize = 0u;

  if (deviceNative->tensorMaps && info->sizeBytes <= CUDA_MAX_UNIFORM_COPY_BYTES
      && (info->usage & GPU_BUFFER_USAGE_UNIFORM) != 0u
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

  if ((info->usage & GPU_BUFFER_USAGE_HOST_READ) != 0u
      && cuda__allocHostRead(deviceNative, info->sizeBytes, native)) {
    buffer->_priv       = native;
    buffer->_gpuAddress = native->address;
    *outBuffer          = buffer;
    return GPU_OK;
  }

  if (cuda_poolAllocate(deviceNative, info->sizeBytes, native)) {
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
cuda_destroyBuffer(GPUBuffer *__restrict buffer) {
  GPUBufferCuda *native;
  GPUDeviceCuda *device;

  native = buffer ? buffer->_priv : NULL;
  device = buffer ? cuda_device(buffer->device) : NULL;

  if (native && native->group) {
    free(native);
    free(buffer);
    return;
  }

  if (native && device && native->poolBlock) {
    cuda_poolRelease(device, native);
    free(buffer);
    return;
  }

  if (native && device
      && cuda_push(native->driver, device->context) == GPU_OK) {
    if (native->host) {
      (void)native->driver->memFreeHost(native->host);
    } else {
      (void)native->driver->memFree(native->address);
    }

    if (native->externalMemory && native->driver->destroyExternalMemory) {
      (void)native->driver->destroyExternalMemory(native->externalMemory);
    }

    cuda_pop(native->driver);
  }

  free(native);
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

  result = queueNative->driver->streamSynchronize(queueNative->stream);

  if (result == CUDA_SUCCESS) {
    result = queueNative->driver->memcpyHtoD(native->address + dstOffset,
                                             data,
                                             (size_t)sizeBytes);
  }

  if (result == CUDA_SUCCESS && cuda_contentsSize(native) > 0u) {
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

  if (cuda_push(queueNative->driver, queueNative->context) != GPU_OK) {
    cuda_queueUnlock(queueNative);
    return GPU_ERROR_BACKEND_FAILURE;
  }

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
