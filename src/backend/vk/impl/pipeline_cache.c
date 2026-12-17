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
#include "../../cache_file.h"
#include "../../../api/pipeline_cache_internal.h"
#include "pipeline_cache.h"

#include <errno.h>
#include <stdint.h>
#if defined(_WIN32) || defined(WIN32)
# include <direct.h>
#else
# include <sys/stat.h>
#endif

#ifdef VK_KHR_pipeline_binary
enum {
  VK_PIPELINE_BINARY_CACHE_MAGIC   = 0x42505047u,
  VK_PIPELINE_BINARY_CACHE_VERSION = 1u,
  VK_PIPELINE_BINARY_CACHE_MAX     = 64u
};

typedef enum VKPipelineKind {
  VK_PIPELINE_KIND_GRAPHICS,
  VK_PIPELINE_KIND_COMPUTE,
#ifdef VK_KHR_ray_tracing_pipeline
  VK_PIPELINE_KIND_RAY
#endif
} VKPipelineKind;

typedef struct VKPipelineBinaryFileHeader {
  uint64_t totalDataSize;
  uint32_t magic;
  uint32_t version;
  uint32_t globalKeySize;
  uint32_t pipelineKeySize;
  uint32_t binaryCount;
  uint32_t reserved;
  uint8_t  globalKey[VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR];
  uint8_t  pipelineKey[VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR];
} VKPipelineBinaryFileHeader;

typedef struct VKPipelineBinaryRecord {
  uint64_t dataSize;
  uint32_t keySize;
  uint32_t reserved;
  uint8_t  key[VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR];
} VKPipelineBinaryRecord;

typedef struct VKPipelineBinarySet {
  void                    *storage;
  VkPipelineBinaryKeyKHR  *keys;
  VkPipelineBinaryDataKHR *data;
  VkPipelineBinaryKHR     *handles;
  uint32_t                 count;
} VKPipelineBinarySet;

_Static_assert(sizeof(VKPipelineBinaryFileHeader) == 96u,
               "pipeline binary header layout changed");
_Static_assert(sizeof(VKPipelineBinaryRecord) == 48u,
               "pipeline binary record layout changed");
#endif

#ifdef VK_KHR_pipeline_binary
typedef union VKPipelineCreateInfoUnion {
  VkGraphicsPipelineCreateInfo      graphics;
  VkComputePipelineCreateInfo       compute;
#ifdef VK_KHR_ray_tracing_pipeline
  VkRayTracingPipelineCreateInfoKHR ray;
#endif
} VKPipelineCreateInfoUnion;
#endif

typedef struct VKPipelineCache {
  char                  *path;
#ifdef VK_KHR_pipeline_binary
  char                  *binaryPath;
  GPUDeviceVk           *deviceVk;
  VkPipelineBinaryKeyKHR globalKey;
#endif
  VkDevice               device;
  VkPipelineCache        cache;
  GPUCacheFileStamp      stored; /* the file read or written last; under its lock */
#if defined(_WIN32) || defined(WIN32)
  CRITICAL_SECTION       lock;
  SRWLOCK                compileLock;
#else
  pthread_mutex_t        lock;
  pthread_rwlock_t       compileLock;
#endif
  bool                   used;
#ifdef VK_KHR_pipeline_binary
  bool                   internalBinary;
  bool                   diskBinary;
#endif
} VKPipelineCache;

#ifdef VK_KHR_pipeline_binary
static const char vk_hexDigits[] = "0123456789abcdef";
#endif

static VKPipelineCache*
vk__nativeCache(GPUPipelineCache *cache) {
  return cache ? cache->_priv : NULL;
}

/* compiles share the cache, which Vulkan synchronizes inside (it is not
 * made externally synchronized); merging into it (storing) excludes them */

static void
vk__compileShared(VKPipelineCache *native, bool begin) {
#if defined(_WIN32) || defined(WIN32)
  if (begin)
    AcquireSRWLockShared(&native->compileLock);
  else
    ReleaseSRWLockShared(&native->compileLock);
#else
  if (begin)
    pthread_rwlock_rdlock(&native->compileLock);
  else
    pthread_rwlock_unlock(&native->compileLock);
#endif
}

/* the native cache marked used, then held for a compile */

static VkPipelineCache
vk_beginCompile(GPUPipelineCache *cache) {
  VKPipelineCache *native;
  VkPipelineCache  nativeCache;

  if (!(native = vk__nativeCache(cache)))
    return VK_NULL_HANDLE;

  nativeCache = vk_lockCache(cache);
  vk_unlockCache(cache);
  vk__compileShared(native, true);

  return nativeCache;
}

static void
vk_endCompile(GPUPipelineCache *cache) {
  VKPipelineCache *native;

  if ((native = vk__nativeCache(cache)))
    vk__compileShared(native, false);
}

/* stamp: which file was read (NULL: not asked) */

static void*
vk__readCache(const char *path, size_t *outSize, GPUCacheFileStamp *stamp) {
  void *data;
  FILE *file;
  long  size;

  *outSize = 0u;

  if (stamp) {
    stamp->valid = false;
  }

  if (!(file = fopen(path, "rb"))) {
    return NULL;
  }

  if (fseek(file, 0, SEEK_END) != 0
      || (size = ftell(file)) <= 0
      || fseek(file, 0, SEEK_SET) != 0) {
    fclose(file);
    return NULL;
  }

  data = malloc((size_t)size);

  if (!data || fread(data, 1u, (size_t)size, file) != (size_t)size) {
    free(data);
    fclose(file);
    return NULL;
  }

  if (stamp) {
    (void)cacheFileStampOf(file, stamp);
  }

  fclose(file);
  *outSize = (size_t)size;

  return data;
}

static char*
vk__copyPath(const char *path) {
  char  *copy;
  size_t length;

  length = strlen(path) + 1u;
  copy   = malloc(length);

  if (copy) {
    memcpy(copy, path, length);
  }

  return copy;
}

#ifdef VK_KHR_pipeline_binary

static char*
vk__appendPath(const char *path, const char *suffix) {
  char  *result;
  size_t pathLength;
  size_t suffixLength;

  pathLength   = strlen(path);
  suffixLength = strlen(suffix);

  if (pathLength > SIZE_MAX - suffixLength - 1u) {
    return NULL;
  }

  if (!(result = malloc(pathLength + suffixLength + 1u))) {
    return NULL;
  }

  memcpy(result, path, pathLength);
  memcpy(result + pathLength, suffix, suffixLength + 1u);

  return result;
}

#endif

static void
vk__mergeData(VKPipelineCache *native, const void *data, size_t dataSize);

/* bytes this device's cache can start from: their header (version one:
 * its size, version, vendor, device and cache UUID, 32 bytes) names this
 * driver. others are dropped here, as the driver would drop them, rather
 * than handed to it against Vulkan's valid usage */

static bool
vk__bytesFit(const GPUDevice *device, const void *data, size_t size) {
  const GPUAdapterVk *adapter;
  const uint8_t      *bytes;
  uint32_t            word[4];

  adapter = device && device->adapter ? device->adapter->_priv : NULL;
  bytes   = data;

  if (!adapter || !bytes || size < 16u + VK_UUID_SIZE) {
    return false;
  }

  memcpy(word, bytes, sizeof(word));

  return word[0] >= 16u + VK_UUID_SIZE && word[0] <= size
         && word[1] == VK_PIPELINE_CACHE_HEADER_VERSION_ONE
         && word[2] == adapter->props.vendorID
         && word[3] == adapter->props.deviceID
         && memcmp(bytes + 16u, adapter->props.pipelineCacheUUID, VK_UUID_SIZE) == 0;
}

/* with a disk cache, the file's bytes first and the chain's merged in;
 * without, the cache made from the chain's (GPUPipelineCacheDataInfo) */

static GPUResult
vk_createCache(GPUDevice                        *device,
               const GPUPipelineCacheCreateInfo *info,
               GPUPipelineCache                 *cache) {
  VkPipelineCacheCreateInfo       createInfo = {0};
  const GPUPipelineCacheDataInfo *seed;
  VKPipelineCache                *native;
  GPUDeviceVk                    *deviceVk;
  const char                     *path;
  const void                     *seedData;
  void                           *initialData;
  size_t                          initialSize;
  size_t                          seedSize;
  VkResult                        result;
  bool                            fromFile;

  deviceVk = device ? device->_priv : NULL;

  if (!deviceVk || !deviceVk->device || !info || !cache) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  path = pipelineCachePath(info);
  seed = pipelineCacheDataInfo(info);

  if (!path && !seed) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  seedData = NULL;
  seedSize = 0u;

  if (seed && vk__bytesFit(device, seed->initialData, seed->initialDataSize)) {
    seedData = seed->initialData;
    seedSize = seed->initialDataSize;
  }

  if (!(native = calloc(1, sizeof(*native)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  if (path && !(native->path = vk__copyPath(path))) {
    free(native);
    return GPU_ERROR_OUT_OF_MEMORY;
  }
#if defined(_WIN32) || defined(WIN32)
  InitializeCriticalSection(&native->lock);
  InitializeSRWLock(&native->compileLock);
#else
  if (pthread_mutex_init(&native->lock, NULL) != 0) {
    free(native->path);
    free(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (pthread_rwlock_init(&native->compileLock, NULL) != 0) {
    pthread_mutex_destroy(&native->lock);
    free(native->path);
    free(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }
#endif

  initialData = native->path ? vk__readCache(native->path, &initialSize, &native->stored) : NULL;

  if (!initialData) {
    initialSize = 0u;
  }

  fromFile = initialData != NULL;

  createInfo.sType           = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  createInfo.initialDataSize = initialData ? initialSize : seedSize;
  createInfo.pInitialData    = initialData ? initialData : seedData;
  native->device             = deviceVk->device;
#ifdef VK_KHR_pipeline_binary
  native->deviceVk = deviceVk;

  /* avoid duplicating a driver-preferred on-disk cache. */

  native->internalBinary = deviceVk->pipelineBinary
                           && deviceVk->pipelineBinaryInternalCache
                           && deviceVk->pipelineBinaryPrefersInternalCache;
  native->diskBinary     = deviceVk->pipelineBinary
                           && !deviceVk->pipelineBinaryPrefersInternalCache
                           && native->path != NULL;

  if (native->diskBinary) {
    native->globalKey.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;

    if (deviceVk->getPipelineKey(deviceVk->device,
                                 NULL,
                                 &native->globalKey) != VK_SUCCESS
        || native->globalKey.keySize == 0u
        || native->globalKey.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR) {
      native->diskBinary = false;
    } else {
      if (!(native->binaryPath = vk__appendPath(native->path, ".vkpb"))) {
        native->diskBinary = false;
      }
    }
  }
#endif
  result = vkCreatePipelineCache(native->device,
                                 &createInfo,
                                 NULL,
                                 &native->cache);

  if (result != VK_SUCCESS && createInfo.pInitialData) {
    createInfo.initialDataSize = 0u;
    createInfo.pInitialData    = NULL;
    result                     = vkCreatePipelineCache(native->device,
                                                       &createInfo,
                                                       NULL,
                                                       &native->cache);
  }

  free(initialData);

  if (result != VK_SUCCESS) {
#if defined(_WIN32) || defined(WIN32)
    DeleteCriticalSection(&native->lock);
#else
    pthread_rwlock_destroy(&native->compileLock);
    pthread_mutex_destroy(&native->lock);
#endif
#ifdef VK_KHR_pipeline_binary
    free(native->binaryPath);
#endif
    free(native->path);
    free(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  cache->_priv = native;

  /* the file made it: the chain's bytes join them */
  if (fromFile && seedData) {
    vk__mergeData(native, seedData, seedSize);
  }

  return GPU_OK;
}

/* merging into the cache is exclusive of compiles using it (its dstCache is
 * externally synchronized); reading its data is not, the cache is
 * synchronized inside */

static void
vk__excludeCompiles(VKPipelineCache *native, bool begin) {
#if defined(_WIN32) || defined(WIN32)
  if (begin) {
    AcquireSRWLockExclusive(&native->compileLock);
    EnterCriticalSection(&native->lock);
  } else {
    LeaveCriticalSection(&native->lock);
    ReleaseSRWLockExclusive(&native->compileLock);
  }
#else
  if (begin) {
    pthread_rwlock_wrlock(&native->compileLock);
    pthread_mutex_lock(&native->lock);
  } else {
    pthread_mutex_unlock(&native->lock);
    pthread_rwlock_unlock(&native->compileLock);
  }
#endif
}

/* whether a pipeline used the cache since the last store, cleared or set */

static bool
vk__markUsed(VKPipelineCache *native, bool used) {
  bool was;

#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&native->lock);
#else
  pthread_mutex_lock(&native->lock);
#endif
  was          = native->used;
  native->used = used;
#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(&native->lock);
#else
  pthread_mutex_unlock(&native->lock);
#endif

  return was;
}

/* bytes of another cache merged in, exclusive of compiles (the merge's
 * dstCache is externally synchronized); bytes the driver can't use dropped */

static void
vk__mergeData(VKPipelineCache *native, const void *data, size_t dataSize) {
  VkPipelineCacheCreateInfo createInfo = {0};
  VkPipelineCache           other;

  createInfo.sType           = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  createInfo.initialDataSize = dataSize;
  createInfo.pInitialData    = data;
  other                      = VK_NULL_HANDLE;

  if (vkCreatePipelineCache(native->device, &createInfo, NULL, &other) == VK_SUCCESS && other) {
    vk__excludeCompiles(native, true);
    (void)vkMergePipelineCaches(native->device, native->cache, 1u, &other);
    vk__excludeCompiles(native, false);
    vkDestroyPipelineCache(native->device, other, NULL);
  }
}

/* under the file's lock: what another writer put there merged in, read and
 * parsed outside the cache's locks, only the merge inside. the file this
 * cache read or wrote last holds nothing it lacks, so it isn't merged again,
 * nor waits for compiles in flight */

static void
vk__mergeStoredCache(VKPipelineCache *native) {
  GPUCacheFileStamp now;
  void             *data;
  size_t            dataSize;

  if (cacheFileStampAt(native->path, &now) && cacheFileSame(&now, &native->stored)) {
    return;
  }

  if (!(data = vk__readCache(native->path, &dataSize, NULL))) {
    return;
  }

  vk__mergeData(native, data, dataSize);
  free(data);
}

/* compiles go on meanwhile: one after the mark is cleared marks it again,
 * for the next store. two stores of a path take turns on its lock file */

static bool
vk__storeCache(VKPipelineCache *native) {
  GPUCacheFileGuard guard;
  void             *data;
  char             *temporaryPath;
  FILE             *file;
  size_t            dataSize;
  VkResult          result;
  bool              written;

  if (!native || !native->path || !vk__markUsed(native, false)) {
    return false;
  }

  if (!cacheFileBegin(native->path, &guard)) {
    (void)vk__markUsed(native, true);
    return false;
  }

  vk__mergeStoredCache(native);
  dataSize = 0u;
  result   = vkGetPipelineCacheData(native->device,
                                    native->cache,
                                    &dataSize,
                                    NULL);

  if (result != VK_SUCCESS || dataSize == 0u) {
    cacheFileEnd(&guard);
    (void)vk__markUsed(native, true);
    return false;
  }

  if (!(data = malloc(dataSize))) {
    cacheFileEnd(&guard);
    (void)vk__markUsed(native, true);
    return false;
  }

  result = vkGetPipelineCacheData(native->device,
                                  native->cache,
                                  &dataSize,
                                  data);

  if (result != VK_SUCCESS) {
    free(data);
    cacheFileEnd(&guard);
    (void)vk__markUsed(native, true);
    return false;
  }

  if (!(temporaryPath = cacheFileTemporaryPath(native->path, native))) {
    cacheFileEnd(&guard);
    free(data);
    (void)vk__markUsed(native, true);
    return false;
  }

  file    = fopen(temporaryPath, "wb");
  written = file && fwrite(data, 1u, dataSize, file) == dataSize;

  if (file && fclose(file) != 0) {
    written = false;
  }

  if (written) {
    if (cacheFileReplace(temporaryPath, native->path)) {
      (void)cacheFileStampAt(native->path, &native->stored);
    } else {
      remove(temporaryPath);
      written = false;
    }
  } else {
    remove(temporaryPath);
  }

  free(temporaryPath);
  free(data);
  cacheFileEnd(&guard);

  if (!written)
    (void)vk__markUsed(native, true);

  return written;
}

/* the cache's bytes (GPUGetPipelineCacheData): Vulkan's, read beside
 * compiles (the cache is synchronized inside) */

static GPUResult
vk_cacheData(GPUPipelineCache *cache, void *data, size_t *size) {
  VKPipelineCache *native;
  VkResult         result;

  if (!(native = vk__nativeCache(cache))) {
    *size = 0u;
    return GPU_OK;
  }

  result = vkGetPipelineCacheData(native->device, native->cache, size, data);

  switch (result) {
    case VK_SUCCESS:                    return GPU_OK;
    case VK_INCOMPLETE:                 return GPU_ERROR_INSUFFICIENT_CAPACITY;
    case VK_ERROR_OUT_OF_HOST_MEMORY:
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return GPU_ERROR_OUT_OF_MEMORY;
    case VK_ERROR_DEVICE_LOST:          return GPU_ERROR_DEVICE_LOST;
    default:                            return GPU_ERROR_BACKEND_FAILURE;
  }
}

/* the merged cache written, and nothing more until a pipeline uses it */

static GPUResult
vk_flushCache(GPUPipelineCache *cache) {
  VKPipelineCache *native;

  if ((native = vk__nativeCache(cache))) {
    (void)vk__storeCache(native);
  }

  return GPU_OK;
}

static void
vk_destroyCache(GPUPipelineCache *cache) {
  VKPipelineCache *native;

  native = vk__nativeCache(cache);

  if (!native) {
    return;
  }

  vk__storeCache(native);
  vkDestroyPipelineCache(native->device, native->cache, NULL);
#if defined(_WIN32) || defined(WIN32)
  DeleteCriticalSection(&native->lock);
#else
  pthread_rwlock_destroy(&native->compileLock);
  pthread_mutex_destroy(&native->lock);
#endif
#ifdef VK_KHR_pipeline_binary
  free(native->binaryPath);
#endif
  free(native->path);
  free(native);
  cache->_priv = NULL;
}

#ifdef VK_KHR_pipeline_binary

static VkPipelineCreateFlags
vk__pipelineFlags(VKPipelineKind kind, const void *info) {
  switch (kind) {
    case VK_PIPELINE_KIND_GRAPHICS:
      return ((const VkGraphicsPipelineCreateInfo *)info)->flags;
    case VK_PIPELINE_KIND_COMPUTE:
      return ((const VkComputePipelineCreateInfo *)info)->flags;
#ifdef VK_KHR_ray_tracing_pipeline
    case VK_PIPELINE_KIND_RAY:
      return ((const VkRayTracingPipelineCreateInfoKHR *)info)->flags;
#endif
  }

  return 0u;
}

static const void*
vk__pipelineNext(VKPipelineKind kind, const void *info) {
  switch (kind) {
    case VK_PIPELINE_KIND_GRAPHICS:
      return ((const VkGraphicsPipelineCreateInfo *)info)->pNext;
    case VK_PIPELINE_KIND_COMPUTE:
      return ((const VkComputePipelineCreateInfo *)info)->pNext;
#ifdef VK_KHR_ray_tracing_pipeline
    case VK_PIPELINE_KIND_RAY:
      return ((const VkRayTracingPipelineCreateInfoKHR *)info)->pNext;
#endif
  }

  return NULL;
}

static VkResult
vk__createNativePipeline(GPUDeviceVk    *device,
                         VKPipelineKind  kind,
                         VkPipelineCache cache,
                         const void     *info,
                         const void     *next,
                         bool            replaceNext,
                         bool            useFlags2,
                         VkPipeline     *pipeline) {
  VKPipelineCreateInfoUnion local;
  const void               *createInfo;

  createInfo = info;

  if (replaceNext) {
    switch (kind) {
      case VK_PIPELINE_KIND_GRAPHICS:
        local.graphics       = *(const VkGraphicsPipelineCreateInfo *)info;
        local.graphics.pNext = next;

        if (useFlags2) {
          local.graphics.flags = 0u;
        }

        createInfo = &local.graphics;
        break;
      case VK_PIPELINE_KIND_COMPUTE:
        local.compute       = *(const VkComputePipelineCreateInfo *)info;
        local.compute.pNext = next;

        if (useFlags2) {
          local.compute.flags = 0u;
        }

        createInfo = &local.compute;
        break;
#ifdef VK_KHR_ray_tracing_pipeline
      case VK_PIPELINE_KIND_RAY:
        local.ray       = *(const VkRayTracingPipelineCreateInfoKHR *)info;
        local.ray.pNext = next;

        if (useFlags2) {
          local.ray.flags = 0u;
        }

        createInfo = &local.ray;
        break;
#endif
    }
  }

  switch (kind) {
    case VK_PIPELINE_KIND_GRAPHICS:
      return vkCreateGraphicsPipelines(device->device,
                                       cache,
                                       1u,
                                       (const VkGraphicsPipelineCreateInfo *)createInfo,
                                       NULL,
                                       pipeline);
    case VK_PIPELINE_KIND_COMPUTE:
      return vkCreateComputePipelines(device->device,
                                      cache,
                                      1u,
                                      (const VkComputePipelineCreateInfo *)createInfo,
                                      NULL,
                                      pipeline);
#ifdef VK_KHR_ray_tracing_pipeline
    case VK_PIPELINE_KIND_RAY:
      return device->createRayTracingPipelines(device->device,
                                               VK_NULL_HANDLE,
                                               cache,
                                               1u,
                                               (const VkRayTracingPipelineCreateInfoKHR *)createInfo,
                                               NULL,
                                               pipeline);
#endif
  }

  return VK_ERROR_INITIALIZATION_FAILED;
}

static void
vk__destroyBinarySet(GPUDeviceVk *device, VKPipelineBinarySet *set) {
  uint32_t i;

  if (!set) {
    return;
  }

  if (device && set->handles) {
    for (i = 0u; i < set->count; i++) {
      if (set->handles[i]) {
        device->destroyPipelineBinary(device->device,
                                      set->handles[i],
                                      NULL);
      }
    }
  }

  free(set->handles);
  free(set->data);
  free(set->keys);
  free(set->storage);
  memset(set, 0, sizeof(*set));
}

static bool
vk__keyValid(const VkPipelineBinaryKeyKHR *key) {
  return key && key->keySize > 0u
         && key->keySize <= VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR;
}

static bool
vk__ensureDirectory(const char *path) {
  int result;

#if defined(_WIN32) || defined(WIN32)
  result = _mkdir(path);
#else
  result = mkdir(path, 0700);
#endif

  return result == 0 || errno == EEXIST;
}

static char*
vk__binaryFilePath(const VKPipelineCache        *native,
                   const VkPipelineBinaryKeyKHR *key) {
  char  *path;
  size_t directoryLength;
  size_t nameLength;

  if (!native || !native->binaryPath || !vk__keyValid(key)) {
    return NULL;
  }

  directoryLength = strlen(native->binaryPath);
  nameLength      = (size_t)key->keySize * 2u;

  if (directoryLength > SIZE_MAX - nameLength - sizeof("/.bin")) {
    return NULL;
  }

  if (!(path = malloc(directoryLength + nameLength + sizeof("/.bin")))) {
    return NULL;
  }

  memcpy(path, native->binaryPath, directoryLength);
  path[directoryLength++] = '/';

  for (uint32_t i = 0u; i < key->keySize; i++) {
    path[directoryLength + i * 2u]      = vk_hexDigits[key->key[i] >> 4u];
    path[directoryLength + i * 2u + 1u] = vk_hexDigits[key->key[i] & 15u];
  }

  memcpy(path + directoryLength + nameLength, ".bin", sizeof(".bin"));

  return path;
}

static bool
vk__readStoredBinaries(const VKPipelineCache        *native,
                       const VkPipelineBinaryKeyKHR *pipelineKey,
                       VKPipelineBinarySet          *set) {
  VKPipelineBinaryFileHeader header;
  VKPipelineBinaryRecord     record;
  uint8_t                   *cursor;
  uint8_t                   *end;
  char                      *path;
  size_t                     fileSize;
  uint32_t                   i;

  memset(set, 0, sizeof(*set));

  if (!(path = vk__binaryFilePath(native, pipelineKey))) {
    return false;
  }

  set->storage = vk__readCache(path, &fileSize, NULL);
  free(path);

  if (!set->storage || fileSize < sizeof(header)) {
    vk__destroyBinarySet(NULL, set);
    return false;
  }

  memcpy(&header, set->storage, sizeof(header));

  if (header.magic != VK_PIPELINE_BINARY_CACHE_MAGIC
      || header.version != VK_PIPELINE_BINARY_CACHE_VERSION
      || header.globalKeySize != native->globalKey.keySize
      || header.pipelineKeySize != pipelineKey->keySize
      || header.binaryCount == 0u
      || header.binaryCount > VK_PIPELINE_BINARY_CACHE_MAX
      || header.totalDataSize > SIZE_MAX
      || memcmp(header.globalKey,
                native->globalKey.key,
                header.globalKeySize) != 0
      || memcmp(header.pipelineKey,
                pipelineKey->key,
                header.pipelineKeySize) != 0) {
    vk__destroyBinarySet(NULL, set);
    return false;
  }

  set->keys    = calloc(header.binaryCount, sizeof(*set->keys));
  set->data    = calloc(header.binaryCount, sizeof(*set->data));
  set->handles = calloc(header.binaryCount, sizeof(*set->handles));

  if (!set->keys || !set->data || !set->handles) {
    vk__destroyBinarySet(NULL, set);
    return false;
  }

  set->count = header.binaryCount;
  cursor     = (uint8_t *)set->storage + sizeof(header);
  end        = (uint8_t *)set->storage + fileSize;

  for (i = 0u; i < set->count; i++) {
    if ((size_t)(end - cursor) < sizeof(record)) {
      vk__destroyBinarySet(NULL, set);
      return false;
    }

    memcpy(&record, cursor, sizeof(record));
    cursor += sizeof(record);

    if (record.keySize == 0u
        || record.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR
        || record.dataSize == 0u || record.dataSize > SIZE_MAX
        || (uint64_t)(end - cursor) < record.dataSize) {
      vk__destroyBinarySet(NULL, set);
      return false;
    }

    set->keys[i].sType   = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;
    set->keys[i].keySize = record.keySize;
    memcpy(set->keys[i].key, record.key, record.keySize);
    set->data[i].dataSize = (size_t)record.dataSize;
    set->data[i].pData    = cursor;
    cursor += (size_t)record.dataSize;
  }

  if (cursor != end
      || (uint64_t)(fileSize - sizeof(header) - (size_t)set->count * sizeof(record)) != header.totalDataSize) {
    vk__destroyBinarySet(NULL, set);
    return false;
  }

  return true;
}

static bool
vk__writeStoredBinaries(const VKPipelineCache        *native,
                        const VkPipelineBinaryKeyKHR *pipelineKey,
                        const VKPipelineBinarySet    *set) {
  VKPipelineBinaryFileHeader header = {0};
  VKPipelineBinaryRecord     record = {0};
  char                      *path;
  char                      *temporaryPath;
  FILE                      *file;
  bool                       written;

  if (!native || !native->diskBinary || !vk__keyValid(pipelineKey)
      || !set || set->count == 0u
      || set->count > VK_PIPELINE_BINARY_CACHE_MAX
      || !vk__ensureDirectory(native->binaryPath)) {
    return false;
  }

  for (uint32_t i = 0u; i < set->count; i++) {
    if (!vk__keyValid(&set->keys[i]) || !set->data[i].pData
        || set->data[i].dataSize == 0u
        || header.totalDataSize > UINT64_MAX - set->data[i].dataSize) {
      return false;
    }

    header.totalDataSize += set->data[i].dataSize;
  }

  header.magic           = VK_PIPELINE_BINARY_CACHE_MAGIC;
  header.version         = VK_PIPELINE_BINARY_CACHE_VERSION;
  header.globalKeySize   = native->globalKey.keySize;
  header.pipelineKeySize = pipelineKey->keySize;
  header.binaryCount     = set->count;
  memcpy(header.globalKey,
         native->globalKey.key,
         native->globalKey.keySize);
  memcpy(header.pipelineKey, pipelineKey->key, pipelineKey->keySize);

  if (!(path = vk__binaryFilePath(native, pipelineKey))) {
    return false;
  }

  if (!(temporaryPath = cacheFileTemporaryPath(path, native))) {
    free(path);
    return false;
  }

  file    = fopen(temporaryPath, "wb");
  written = file && fwrite(&header, sizeof(header), 1u, file) == 1u;

  for (uint32_t i = 0u; written && i < set->count; i++) {
    memset(&record, 0, sizeof(record));
    record.dataSize = set->data[i].dataSize;
    record.keySize  = set->keys[i].keySize;
    memcpy(record.key, set->keys[i].key, set->keys[i].keySize);
    written = fwrite(&record, sizeof(record), 1u, file) == 1u
              && fwrite(set->data[i].pData,
                        1u,
                        set->data[i].dataSize,
                        file) == set->data[i].dataSize;
  }

  if (file && fclose(file) != 0) {
    written = false;
  }

  if (written) {
    written = cacheFileReplace(temporaryPath, path);
  }

  if (!written) {
    remove(temporaryPath);
  }

  free(temporaryPath);
  free(path);

  return written;
}

static bool
vk__getPipelineKey(GPUDeviceVk            *device,
                   const void             *info,
                   VkPipelineBinaryKeyKHR *key) {
  VkPipelineCreateInfoKHR createInfo = {0};

  memset(key, 0, sizeof(*key));
  createInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR;
  createInfo.pNext = (void *)info;
  key->sType       = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;

  return device->getPipelineKey(device->device, &createInfo, key) == VK_SUCCESS
         && vk__keyValid(key);
}

static bool
vk__createStoredBinaryHandles(GPUDeviceVk         *device,
                              VKPipelineBinarySet *set) {
  VkPipelineBinaryKeysAndDataKHR keysAndData = {0};
  VkPipelineBinaryCreateInfoKHR  createInfo  = {0};
  VkPipelineBinaryHandlesInfoKHR handlesInfo = {0};
  VkResult                       result;

  keysAndData.binaryCount         = set->count;
  keysAndData.pPipelineBinaryKeys = set->keys;
  keysAndData.pPipelineBinaryData = set->data;
  createInfo.sType                = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR;
  createInfo.pKeysAndDataInfo     = &keysAndData;
  handlesInfo.sType               = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR;
  handlesInfo.pipelineBinaryCount = set->count;
  handlesInfo.pPipelineBinaries   = set->handles;
  result                          = device->createPipelineBinaries(device->device,
                                                                   &createInfo,
                                                                   NULL,
                                                                   &handlesInfo);

  return result == VK_SUCCESS
         && handlesInfo.pipelineBinaryCount == set->count;
}

static bool
vk__createInternalBinaryHandles(GPUDeviceVk         *device,
                                const void          *info,
                                VKPipelineBinarySet *set) {
  VkPipelineCreateInfoKHR        pipelineInfo = {0};
  VkPipelineBinaryCreateInfoKHR  createInfo   = {0};
  VkPipelineBinaryHandlesInfoKHR handlesInfo  = {0};
  VkResult                       result;

  memset(set, 0, sizeof(*set));
  pipelineInfo.sType             = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR;
  pipelineInfo.pNext             = (void *)info;
  createInfo.sType               = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR;
  createInfo.pPipelineCreateInfo = &pipelineInfo;
  handlesInfo.sType              = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR;
  result                         = device->createPipelineBinaries(device->device,
                                                                  &createInfo,
                                                                  NULL,
                                                                  &handlesInfo);

  if (result != VK_SUCCESS || handlesInfo.pipelineBinaryCount == 0u
      || handlesInfo.pipelineBinaryCount > VK_PIPELINE_BINARY_CACHE_MAX) {
    return false;
  }

  set->count = handlesInfo.pipelineBinaryCount;

  if (!(set->handles = calloc(set->count, sizeof(*set->handles)))) {
    memset(set, 0, sizeof(*set));
    return false;
  }

  handlesInfo.pPipelineBinaries = set->handles;
  result                        = device->createPipelineBinaries(device->device,
                                                                 &createInfo,
                                                                 NULL,
                                                                 &handlesInfo);

  if (result != VK_SUCCESS || handlesInfo.pipelineBinaryCount != set->count) {
    vk__destroyBinarySet(device, set);
    return false;
  }

  return true;
}

static void
vk__releaseCapturedPipeline(GPUDeviceVk *device, VkPipeline pipeline) {
  VkReleaseCapturedPipelineDataInfoKHR info = {0};

  info.sType    = VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR;
  info.pipeline = pipeline;
  device->releaseCapturedPipelineData(device->device, &info, NULL);
}

static bool
vk__capturePipelineBinaries(GPUDeviceVk         *device,
                            VkPipeline           pipeline,
                            VKPipelineBinarySet *set) {
  VkPipelineBinaryCreateInfoKHR  createInfo  = {0};
  VkPipelineBinaryHandlesInfoKHR handlesInfo = {0};
  VkPipelineBinaryDataInfoKHR    dataInfo    = {0};
  uint8_t                       *cursor;
  size_t                         totalSize;
  VkResult                       result;
  bool                           complete;

  memset(set, 0, sizeof(*set));
  createInfo.sType    = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR;
  createInfo.pipeline = pipeline;
  handlesInfo.sType   = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR;
  result              = device->createPipelineBinaries(device->device,
                                                       &createInfo,
                                                       NULL,
                                                       &handlesInfo);

  if (result != VK_SUCCESS || handlesInfo.pipelineBinaryCount == 0u
      || handlesInfo.pipelineBinaryCount > VK_PIPELINE_BINARY_CACHE_MAX) {
    vk__releaseCapturedPipeline(device, pipeline);
    return false;
  }

  set->count   = handlesInfo.pipelineBinaryCount;
  set->handles = calloc(set->count, sizeof(*set->handles));
  set->keys    = calloc(set->count, sizeof(*set->keys));
  set->data    = calloc(set->count, sizeof(*set->data));

  if (!set->handles || !set->keys || !set->data) {
    vk__destroyBinarySet(device, set);
    vk__releaseCapturedPipeline(device, pipeline);
    return false;
  }

  handlesInfo.pPipelineBinaries = set->handles;
  result                        = device->createPipelineBinaries(device->device,
                                                                 &createInfo,
                                                                 NULL,
                                                                 &handlesInfo);
  complete                      = result == VK_SUCCESS
                                  && handlesInfo.pipelineBinaryCount == set->count;
  totalSize                     = 0u;

  for (uint32_t i = 0u; complete && i < set->count; i++) {
    dataInfo.sType          = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR;
    dataInfo.pipelineBinary = set->handles[i];
    set->keys[i].sType      = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;
    result                  = device->getPipelineBinaryData(device->device,
                                                            &dataInfo,
                                                            &set->keys[i],
                                                            &set->data[i].dataSize,
                                                            NULL);
    complete                = result == VK_SUCCESS && vk__keyValid(&set->keys[i])
                              && set->data[i].dataSize > 0u
                              && totalSize <= SIZE_MAX - set->data[i].dataSize;

    if (complete) {
      totalSize += set->data[i].dataSize;
    }
  }

  if (complete) {
    set->storage = malloc(totalSize);
    complete     = set->storage != NULL;
  }

  cursor = set->storage;

  for (uint32_t i = 0u; complete && i < set->count; i++) {
    size_t capacity;

    dataInfo.pipelineBinary = set->handles[i];
    capacity                = set->data[i].dataSize;
    set->data[i].pData      = cursor;
    result                  = device->getPipelineBinaryData(device->device,
                                                            &dataInfo,
                                                            &set->keys[i],
                                                            &capacity,
                                                            cursor);
    complete                = result == VK_SUCCESS && capacity > 0u
                              && capacity <= set->data[i].dataSize;

    if (complete) {
      set->data[i].dataSize = capacity;
      cursor += capacity;
    }
  }

  vk__releaseCapturedPipeline(device, pipeline);

  if (!complete) {
    vk__destroyBinarySet(device, set);
  }

  return complete;
}

static VkResult
vk__createPipelineFromBinaries(GPUDeviceVk               *device,
                               VKPipelineKind             kind,
                               const void                *info,
                               const VKPipelineBinarySet *set,
                               VkPipeline                *pipeline) {
  VkPipelineBinaryInfoKHR binaryInfo = {0};

  binaryInfo.sType             = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR;
  binaryInfo.pNext             = vk__pipelineNext(kind, info);
  binaryInfo.binaryCount       = set->count;
  binaryInfo.pPipelineBinaries = set->handles;

  return vk__createNativePipeline(device,
                                  kind,
                                  VK_NULL_HANDLE,
                                  info,
                                  &binaryInfo,
                                  true,
                                  false,
                                  pipeline);
}

static VkResult
vk__createCapturePipeline(GPUDeviceVk   *device,
                          VKPipelineKind kind,
                          const void    *info,
                          VkPipeline    *pipeline) {
  VkPipelineCreateFlags2CreateInfoKHR flags = {0};

  flags.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR;
  flags.pNext = vk__pipelineNext(kind, info);
  flags.flags = (VkPipelineCreateFlags2)vk__pipelineFlags(kind, info) |
                VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR;

  return vk__createNativePipeline(device,
                                  kind,
                                  VK_NULL_HANDLE,
                                  info,
                                  &flags,
                                  true,
                                  true,
                                  pipeline);
}

static void
vk__removeStoredBinaries(const VKPipelineCache        *native,
                         const VkPipelineBinaryKeyKHR *pipelineKey) {
  char *path;

  path = vk__binaryFilePath(native, pipelineKey);

  if (path) {
    remove(path);
    free(path);
  }
}

static VkResult
vk__createPipelineCached(GPUDeviceVk      *device,
                         GPUPipelineCache *cache,
                         VKPipelineKind    kind,
                         const void       *info,
                         VkPipeline       *pipeline) {
  VKPipelineBinarySet    binaries    = {0};
  VkPipelineBinaryKeyKHR pipelineKey = {0};
  GPUCacheFileGuard      binaryGuard = {0};
  VKPipelineCache       *native;
  VkPipelineCache        classicCache;
  char                  *binaryPath;
  VkResult               result;
  bool                   havePipelineKey;

  if (!device || !info || !pipeline) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  *pipeline = VK_NULL_HANDLE;
  native    = vk__nativeCache(cache);

  if (!native) {
    return vk__createNativePipeline(device,
                                    kind,
                                    VK_NULL_HANDLE,
                                    info,
                                    NULL,
                                    false,
                                    false,
                                    pipeline);
  }

  classicCache = vk_lockCache(cache);

  if (native->deviceVk != device) {
    vk_unlockCache(cache);
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  havePipelineKey = native->diskBinary
                    && vk__getPipelineKey(device,
                                          info,
                                          &pipelineKey);

  if (havePipelineKey && !vk__ensureDirectory(native->binaryPath)) {
    havePipelineKey = false;
  }

  binaryPath = havePipelineKey ? vk__binaryFilePath(native, &pipelineKey) : NULL;

  if (havePipelineKey
      && (!binaryPath || !cacheFileBegin(binaryPath, &binaryGuard))) {
    havePipelineKey = false;
  }

  free(binaryPath);

  if (havePipelineKey
      && vk__readStoredBinaries(native, &pipelineKey, &binaries)) {
    if (vk__createStoredBinaryHandles(device, &binaries)) {
      result = vk__createPipelineFromBinaries(device,
                                              kind,
                                              info,
                                              &binaries,
                                              pipeline);

      if (result == VK_SUCCESS) {
        vk__destroyBinarySet(device, &binaries);
        cacheFileEnd(&binaryGuard);
        vk_unlockCache(cache);
        return VK_SUCCESS;
      }

      if (*pipeline) {
        vkDestroyPipeline(device->device, *pipeline, NULL);
        *pipeline = VK_NULL_HANDLE;
      }
    }

    vk__destroyBinarySet(device, &binaries);
    vk__removeStoredBinaries(native, &pipelineKey);
  }

  if (native->internalBinary
      && vk__createInternalBinaryHandles(device, info, &binaries)) {
    result = vk__createPipelineFromBinaries(device,
                                            kind,
                                            info,
                                            &binaries,
                                            pipeline);
    vk__destroyBinarySet(device, &binaries);

    if (result == VK_SUCCESS) {
      vk_unlockCache(cache);
      return VK_SUCCESS;
    }

    if (*pipeline) {
      vkDestroyPipeline(device->device, *pipeline, NULL);
      *pipeline = VK_NULL_HANDLE;
    }
  }

  if (havePipelineKey) {
    result = vk__createCapturePipeline(device, kind, info, pipeline);

    if (result == VK_SUCCESS) {
      if (vk__capturePipelineBinaries(device, *pipeline, &binaries)) {
        vk__writeStoredBinaries(native, &pipelineKey, &binaries);
        vk__destroyBinarySet(device, &binaries);
      }

      cacheFileEnd(&binaryGuard);
      vk_unlockCache(cache);
      return VK_SUCCESS;
    }

    if (*pipeline) {
      vkDestroyPipeline(device->device, *pipeline, NULL);
      *pipeline = VK_NULL_HANDLE;
    }
  }

  cacheFileEnd(&binaryGuard);
  vk_unlockCache(cache);
  vk__compileShared(native, true);
  result = vk__createNativePipeline(device,
                                    kind,
                                    classicCache,
                                    info,
                                    NULL,
                                    false,
                                    false,
                                    pipeline);
  vk__compileShared(native, false);

  return result;
}

#endif

GPU_HIDE
VkPipelineCache
vk_lockCache(GPUPipelineCache *cache) {
  VKPipelineCache *native;

  native = vk__nativeCache(cache);

  if (!native) {
    return VK_NULL_HANDLE;
  }
#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&native->lock);
#else
  pthread_mutex_lock(&native->lock);
#endif
  native->used = true;

  return native->cache;
}

GPU_HIDE
void
vk_unlockCache(GPUPipelineCache *cache) {
  VKPipelineCache *native;

  native = vk__nativeCache(cache);

  if (!native) {
    return;
  }
#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(&native->lock);
#else
  pthread_mutex_unlock(&native->lock);
#endif
}

GPU_HIDE
const char*
vk_resultName(VkResult result) {
  switch (result) {
    case VK_SUCCESS:                        return "VK_SUCCESS";
    case VK_NOT_READY:                      return "VK_NOT_READY";
    case VK_TIMEOUT:                        return "VK_TIMEOUT";
    case VK_INCOMPLETE:                     return "VK_INCOMPLETE";
    case VK_ERROR_OUT_OF_HOST_MEMORY:       return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:     return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED:    return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST:              return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_FEATURE_NOT_PRESENT:      return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_FORMAT_NOT_SUPPORTED:     return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_UNKNOWN:                  return "VK_ERROR_UNKNOWN";
    case VK_ERROR_INVALID_SHADER_NV:        return "VK_ERROR_INVALID_SHADER_NV";
    case VK_PIPELINE_COMPILE_REQUIRED:      return "VK_PIPELINE_COMPILE_REQUIRED";
    default:                                return "VkResult";
  }
}

/* a failed creation leaves the call and its result for the api layer's
 * report (api/pipeline_report.c); the driver's own text, if any, is in the
 * system log */
static VkResult
vk__pipelineResult(const char *call, VkResult result) {
  if (result != VK_SUCCESS)
    pipelineDriverMessage("%s returned %s (%d)", call, vk_resultName(result), (int)result);

  return result;
}

GPU_HIDE
VkResult
vk_createGraphicsPipelineCached(GPUDeviceVk                        *device,
                                GPUPipelineCache                   *cache,
                                const VkGraphicsPipelineCreateInfo *info,
                                VkPipeline                         *pipeline) {
#ifdef VK_KHR_pipeline_binary
  return vk__pipelineResult("vkCreateGraphicsPipelines",
                            vk__createPipelineCached(device,
                                                     cache,
                                                     VK_PIPELINE_KIND_GRAPHICS,
                                                     info,
                                                     pipeline));
#else
  VkPipelineCache nativeCache;
  VkResult        result;

  nativeCache = vk_beginCompile(cache);
  result      = vkCreateGraphicsPipelines(device->device,
                                          nativeCache,
                                          1u,
                                          info,
                                          NULL,
                                          pipeline);
  vk_endCompile(cache);

  return vk__pipelineResult("vkCreateGraphicsPipelines", result);
#endif
}

GPU_HIDE
VkResult
vk_createComputePipelineCached(GPUDeviceVk                       *device,
                               GPUPipelineCache                  *cache,
                               const VkComputePipelineCreateInfo *info,
                               VkPipeline                        *pipeline) {
#ifdef VK_KHR_pipeline_binary
  return vk__pipelineResult("vkCreateComputePipelines",
                            vk__createPipelineCached(device,
                                                     cache,
                                                     VK_PIPELINE_KIND_COMPUTE,
                                                     info,
                                                     pipeline));
#else
  VkPipelineCache nativeCache;
  VkResult        result;

  nativeCache = vk_beginCompile(cache);
  result      = vkCreateComputePipelines(device->device,
                                         nativeCache,
                                         1u,
                                         info,
                                         NULL,
                                         pipeline);
  vk_endCompile(cache);

  return vk__pipelineResult("vkCreateComputePipelines", result);
#endif
}

#ifdef VK_KHR_ray_tracing_pipeline

GPU_HIDE
VkResult
vk_createRayPipelineCached(GPUDeviceVk                             *device,
                           GPUPipelineCache                        *cache,
                           const VkRayTracingPipelineCreateInfoKHR *info,
                           VkPipeline                              *pipeline) {
#ifdef VK_KHR_pipeline_binary
  return vk__pipelineResult("vkCreateRayTracingPipelinesKHR",
                            vk__createPipelineCached(device,
                                                     cache,
                                                     VK_PIPELINE_KIND_RAY,
                                                     info,
                                                     pipeline));
#else
  VkPipelineCache nativeCache;
  VkResult        result;

  nativeCache = vk_beginCompile(cache);
  result      = device->createRayTracingPipelines(device->device,
                                                  VK_NULL_HANDLE,
                                                  nativeCache,
                                                  1u,
                                                  info,
                                                  NULL,
                                                  pipeline);
  vk_endCompile(cache);

  return vk__pipelineResult("vkCreateRayTracingPipelinesKHR", result);
#endif
}

#endif

GPU_HIDE
void
vk_initPipelineCache(GPUPipelineCacheApi *api) {
  api->create  = vk_createCache;
  api->destroy = vk_destroyCache;
  api->flush   = vk_flushCache;
  api->data    = vk_cacheData;
}
