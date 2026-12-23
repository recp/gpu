/*
 * Copyright (C) 2020 Recep Aslantas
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

#include "../../common.h"
#include "../../backend/mt/binding_limits.h"
#include "../buffer_internal.h"
#include "../device_internal.h"
#include "../compile_pool_internal.h"
#include "../library_internal.h"
#include "../render/rce_internal.h"
#include "../ray_internal.h"
#include "../sampler_internal.h"
#include "../sampler_feedback_internal.h"
#include "../texture_internal.h"
#include "../uid_internal.h"
#include "../image_buffer_internal.h"
#include "../tile_internal.h"
#include "descriptor_internal.h"

#include <us/compiler.h>
#include <float.h>
#include <limits.h>

#if !defined(_WIN32) && !defined(WIN32)
#  include <pthread.h>
#endif

#define GPU_PUSH_CONSTANT_MAX_SIZE_BYTES 4096u

/* a storage texture the device emulates binds its buffer (image_buffer_internal.h) */

static inline bool
bindingViewResolve(GPUBindGroupBindingView *view) {
  return view->bindingType != GPU_BINDING_STORAGE_TEXTURE || view->kind != GPUBindKindTexture
         || imageBufferBindingView(view);
}

/* one 64-bit word into the hash: a multiply each (bindGroupHash finishes it) */
#define GPU_BIND_GROUP_HASH(HASH, VALUE) \
  (((HASH) ^ (uint64_t)(VALUE)) * 0x9e3779b97f4a7c15ull)

enum {
  GPU_BIND_GROUP_CACHE_CAPACITY       = 256u,
  GPU_BIND_GROUP_CACHE_MASK           = GPU_BIND_GROUP_CACHE_CAPACITY - 1u,
  GPU_BIND_GROUP_CANDIDATE_STACK_SIZE = 16u,
  GPU_BIND_GROUP_MATCH_STACK_WORDS    = 4u
};

enum {
  GPU_DX12_REGISTER_CBV,
  GPU_DX12_REGISTER_SRV,
  GPU_DX12_REGISTER_UAV,
  GPU_DX12_REGISTER_SAMPLER,
  GPU_DX12_REGISTER_CLASS_COUNT
};

/* the public handle, cache key, and binding list have one lifetime. */
typedef struct BindGroupStorage {
  GPUBindGroup            group;
  GPUBindGroupPriv        priv;
  GPUBindGroupBindingPriv bindings[];
} BindGroupStorage;

/* cache entries intern live groups without extending resource lifetimes. */
typedef struct BindGroupCacheEntry {
  GPUBindGroup *group;
} BindGroupCacheEntry;

/* a group's sampler states, one buffer for every bind group whose states hold the same words: made by the first,
   destroyed with the last (the backend keeps it while a command buffer reads it) */
typedef struct SamplerStates {
  GPUBuffer *buffer;
  uint32_t  *words;
  uint64_t   hash;
  uint32_t   count; /* words */
  uint32_t   refs;
} SamplerStates;

typedef struct BindGroupCache {
#if defined(_WIN32) || defined(WIN32)
  CRITICAL_SECTION lock;
#else
  pthread_mutex_t lock;
#endif
  BindGroupCacheEntry    entries[GPU_BIND_GROUP_CACHE_CAPACITY];
  SamplerStates         *states;
  uint32_t               stateCount;
  uint32_t               stateCapacity;
} BindGroupCache;

_Static_assert((GPU_BIND_GROUP_CACHE_CAPACITY &
                (GPU_BIND_GROUP_CACHE_CAPACITY - 1u)) == 0u,
               "bind group cache capacity must be a power of two");

typedef struct BindRenderContext {
  GPURenderPassEncoder *pass;
  GPURCEApi            *api;
} BindRenderContext;

static const uint32_t gpu_metalBindingLimits[] = {
  [GPUBindKindBuffer]                = MT_BIND_GROUP_BUFFER_COUNT,
  [GPUBindKindTexture]               = MT_ARGUMENT_TEXTURE_COUNT,
  [GPUBindKindSampler]               = MT_ARGUMENT_SAMPLER_COUNT,
  [GPUBindKindAccelerationStructure] = MT_BIND_GROUP_BUFFER_COUNT
};

static const GPUShaderStageFlags gpu_pipelineStages[] = {
  GPU_SHADER_STAGE_VERTEX_BIT,
  GPU_SHADER_STAGE_FRAGMENT_BIT,
  GPU_SHADER_STAGE_COMPUTE_BIT,
  GPU_SHADER_STAGE_TASK_BIT,
  GPU_SHADER_STAGE_MESH_BIT,
  GPU_SHADER_STAGE_RAY_GENERATION_BIT,
  GPU_SHADER_STAGE_MISS_BIT,
  GPU_SHADER_STAGE_CLOSEST_HIT_BIT,
  GPU_SHADER_STAGE_ANY_HIT_BIT,
  GPU_SHADER_STAGE_INTERSECTION_BIT,
  GPU_SHADER_STAGE_CALLABLE_BIT
};

static const GPUBindKind gpu_pipelineKinds[] = {
  GPUBindKindBuffer,
  GPUBindKindTexture,
  GPUBindKindSampler
};

static GPUBindKind
metalSlotKind(GPUBindKind kind);

static GPUBindKind
layoutEntryKind(const GPUBindGroupLayoutEntry *entry);

static GPUBindKind
metalEntryKind(const GPUBindGroupLayoutEntry *entry);

static GPUBindGroupLayoutPriv*
gpu_layoutPriv(const GPUBindGroupLayout *layout) {
  return layout ? layout->_priv : NULL;
}

static GPUBindGroupPriv*
gpu_groupPriv(GPUBindGroup *group) {
  return group ? group->_priv : NULL;
}

static void
layoutImmutableSamplersFree(GPUBindGroupLayoutPriv *priv) {
  uint32_t i;

  for (i = 0u; priv->immutableSamplers && i < priv->count; i++)
    GPUDestroySampler(priv->immutableSamplers[i]);

  free(priv->immutableSamplers);
  priv->immutableSamplers = NULL;
}

static void
layoutPrivFree(GPUBindGroupLayoutPriv *priv) {
  if (priv) {
    layoutImmutableSamplersFree(priv);
    free(priv->stateWords);
    free(priv->backendBindings);
    free(priv->entries);
    free(priv);
  }
}

/* whether the layout's entry 'index' is its group's sampler states, which bind groups fill themselves */

static inline bool
layoutIsStateEntry(const GPUBindGroupLayoutPriv *priv, uint32_t index) {
  return priv && priv->samplerStateCount && index + 1u == priv->count;
}

/* whether the layout's entry 'index' is a sampler (or array of them) whose states its group's sampler states hold */

static inline bool
layoutHasSamplerState(const GPUBindGroupLayoutPriv *priv, uint32_t index) {
  return priv && priv->samplerStateCount && index + 1u < priv->count
         && priv->entries[index].bindingType == GPU_BINDING_SAMPLER && priv->entries[index].sampler.integerSamples;
}

/* the device fetches integer textures by their samplers' states (USL_SAMPLER_STATE_ATOM, library.c) */

static inline bool
deviceFetchesIntegerSamples(const GPUApi *api) {
  return api && (api->backend == GPU_BACKEND_WEBGPU || api->backend == GPU_BACKEND_DX12);
}

/* a bind group's sampler states, named by its samplers: what they hold follows from theirs */
#define GPU_BIND_GROUP_STATES_UID UINT64_MAX


static BindGroupCache*
bindGroupCache(GPUDevice *device) {
  return device ? device->_bindGroupCache : NULL;
}

static void
bindGroupCacheLock(BindGroupCache    *cache) {
#if defined(_WIN32) || defined(WIN32)
  EnterCriticalSection(&cache->lock);
#else
  pthread_mutex_lock(&cache->lock);
#endif
}

static void
bindGroupCacheUnlock(BindGroupCache    *cache) {
#if defined(_WIN32) || defined(WIN32)
  LeaveCriticalSection(&cache->lock);
#else
  pthread_mutex_unlock(&cache->lock);
#endif
}

static uint64_t
samplerStatesHash(const uint32_t *words, uint32_t count) {
  uint64_t hash;
  uint32_t i;

  for (i = 0u, hash = 14695981039346656037ull; i < count; i++)
    hash = GPU_BIND_GROUP_HASH(hash, words[i]);

  return hash;
}

/* the sampler states holding these words: the device's one, else made and kept (SamplerStates) */

static GPUResult
samplerStatesAcquire(GPUDevice *device, const uint32_t *words, uint32_t count, GPUBuffer **outStates) {
  BindGroupCache *cache;
  SamplerStates  *entry, *grown;
  uint64_t        hash;
  uint32_t        capacity, i;
  GPUResult       result;

  *outStates = NULL;

  if (!(cache = bindGroupCache(device)))
    return gpu_createSamplerStates(device, words, (uint64_t)count * sizeof(*words), outStates);

  hash = samplerStatesHash(words, count);
  bindGroupCacheLock(cache);

  for (i = 0u; i < cache->stateCount; i++) {
    entry = &cache->states[i];

    if (entry->hash == hash && entry->count == count && memcmp(entry->words, words, count * sizeof(*words)) == 0) {
      entry->refs++;
      *outStates = entry->buffer;
      bindGroupCacheUnlock(cache);
      return GPU_OK;
    }
  }

  result = GPU_ERROR_OUT_OF_MEMORY;

  if (cache->stateCount == cache->stateCapacity) {
    capacity = cache->stateCapacity ? cache->stateCapacity * 2u : 8u;

    if ((grown = realloc(cache->states, capacity * sizeof(*grown)))) {
      cache->states        = grown;
      cache->stateCapacity = capacity;
    }
  }

  if (cache->stateCount < cache->stateCapacity
      && (entry = &cache->states[cache->stateCount], entry->words = malloc(count * sizeof(*words)))) {
    memcpy(entry->words, words, count * sizeof(*words));

    if ((result = gpu_createSamplerStates(device, words, (uint64_t)count * sizeof(*words), &entry->buffer))
        == GPU_OK) {
      entry->hash  = hash;
      entry->count = count;
      entry->refs  = 1u;
      *outStates   = entry->buffer;
      cache->stateCount++;
    } else {
      free(entry->words);
    }
  }

  bindGroupCacheUnlock(cache);

  return result;
}

/* a bind group's hold on its sampler states let go: the last one's destroys them */

static void
samplerStatesRelease(GPUDevice *device, GPUBuffer *states) {
  BindGroupCache *cache;
  GPUBuffer      *destroy;
  uint32_t        i;

  if (!states)
    return;

  if (!(cache = bindGroupCache(device))) {
    GPUDestroyBuffer(states);
    return;
  }

  destroy = NULL;
  bindGroupCacheLock(cache);

  for (i = 0u; i < cache->stateCount && cache->states[i].buffer != states; i++)
    ;

  if (i == cache->stateCount) {
    destroy = states;
  } else if (--cache->states[i].refs == 0u) {
    destroy = states;
    free(cache->states[i].words);
    cache->states[i] = cache->states[--cache->stateCount];
  }

  bindGroupCacheUnlock(cache);
  GPUDestroyBuffer(destroy);
}

/* a bind group's sampler states: each sampler marked integerSamples (each element of an array of them) its word,
   an immutable one's from its layout's description, the rest zero; the device's buffer holding them */

static GPUResult
bindGroupSamplerStates(GPUDevice                     *device,
                       const GPUBindGroupLayoutPriv  *layout,
                       const GPUBindGroupBindingPriv *bindings,
                       uint32_t                       count,
                       GPUBuffer                    **outStates) {
  const GPUBindGroupLayoutEntry *entry;
  const GPUSampler              *sampler;
  uint32_t                       stack[64];
  uint32_t                      *words;
  uint32_t                       wordCount, word, element, i;
  GPUResult                      result;

  wordCount = (uint32_t)(layout->entries[layout->count - 1u].buffer.minBindingSize / sizeof(*words));
  words     = wordCount <= GPU_ARRAY_LEN(stack) ? stack : calloc(wordCount, sizeof(*words));

  if (!words)
    return GPU_ERROR_OUT_OF_MEMORY;

  if (words == stack)
    memset(stack, 0, wordCount * sizeof(*words));

  for (i = 0u; i + 1u < layout->count; i++) {
    entry = &layout->entries[i];

    if (layoutHasSamplerState(layout, i) && entry->immutableSampler) {
      word = gpu_samplerState(&entry->immutableSamplerDesc, 0.0f, FLT_MAX);

      for (element = 0u; element < entry->arrayCount; element++)
        words[layout->stateWords[i] + element] = word;
    }
  }

  for (i = 0u; i < count; i++) {
    if (bindings[i].kind == GPUBindKindSampler && (sampler = bindings[i].sampler)
        && layoutHasSamplerState(layout, bindings[i].layoutEntryIndex)
        && bindings[i].arrayIndex < layout->entries[bindings[i].layoutEntryIndex].arrayCount)
      words[layout->stateWords[bindings[i].layoutEntryIndex] + bindings[i].arrayIndex] =
        gpu_samplerState(&sampler->desc, sampler->minLOD, sampler->maxLOD);
  }

  result = samplerStatesAcquire(device, words, wordCount, outStates);

  if (words != stack)
    free(words);

  return result;
}

/* the cache's key for an object: an id given at its first binding that never
 * repeats, so one made where a destroyed object lived can't meet a cached
 * group that bound the old one (addresses do repeat). Objects are calloc'd:
 * 0 means none yet. One atomic add per object, the rest is a load */
static uint64_t gpu_bindUidNext;

GPU_HIDE GPU_NOINLINE
uint64_t
gpuObjectUidNew(uint64_t *slot) {
  uint64_t uid;
#if defined(_MSC_VER) && !defined(__clang__)
  LONG64 old;

  uid = (uint64_t)InterlockedIncrement64((volatile LONG64 *)&gpu_bindUidNext);
  old = InterlockedCompareExchange64((volatile LONG64 *)slot, (LONG64)uid, 0);
  return old ? (uint64_t)old : uid;
#else
  uint64_t expected;

  uid      = __atomic_add_fetch(&gpu_bindUidNext, 1u, __ATOMIC_RELAXED);
  expected = 0u;
  if (!__atomic_compare_exchange_n(slot, &expected, uid, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
    uid = expected;
  return uid;
#endif
}

static uint64_t
bindGroupHash(const GPUBindGroupPriv *priv) {
  const GPUBindGroupBindingPriv *binding;
  uint64_t                       hash;
  uint32_t                       i;

  hash = 14695981039346656037ull;
  hash = GPU_BIND_GROUP_HASH(hash, priv->layoutUid);
  hash = GPU_BIND_GROUP_HASH(hash, priv->count);

  for (i = 0u; i < priv->count; i++) {
    binding = &priv->bindings[i];
    hash    = GPU_BIND_GROUP_HASH(hash, binding->binding | ((uint64_t)binding->arrayIndex << 32));
    hash    = GPU_BIND_GROUP_HASH(hash, binding->kind);
    hash    = GPU_BIND_GROUP_HASH(hash, binding->uid);

    if (binding->kind == GPUBindKindBuffer) {
      hash = GPU_BIND_GROUP_HASH(hash, binding->offset);
      hash = GPU_BIND_GROUP_HASH(hash, binding->size);
      hash = GPU_BIND_GROUP_HASH(hash, binding->texelFormat);
    }
  }

  hash ^= hash >> 33;
  hash *= 0xff51afd7ed558ccdull;
  hash ^= hash >> 33;
  return hash;
}

static bool
bindGroupPrivsEqual(const GPUBindGroupPriv *a,
                    const GPUBindGroupPriv *b) {
  const GPUBindGroupBindingPriv *aBinding;
  const GPUBindGroupBindingPriv *bBinding;
  uint32_t                       i;

  if (!a || !b || a->hash != b->hash
      || a->layoutUid != b->layoutUid || a->count != b->count) {
    return false;
  }

  for (i = 0u; i < a->count; i++) {
    aBinding = &a->bindings[i];
    bBinding = &b->bindings[i];

    /* ids, not addresses: an address repeats after a destroy */
    if (aBinding->binding != bBinding->binding
        || aBinding->arrayIndex != bBinding->arrayIndex
        || aBinding->kind != bBinding->kind
        || aBinding->uid != bBinding->uid || !aBinding->uid) {
      return false;
    }

    if (aBinding->kind == GPUBindKindBuffer
        && (aBinding->offset != bBinding->offset || aBinding->size != bBinding->size
            || aBinding->texelFormat != bBinding->texelFormat)) {
      return false;
    }
  }

  return true;
}

static GPUBindGroup*
bindGroupCacheFind(GPUDevice              *device,
                   const GPUBindGroupPriv *candidate) {
  BindGroupCache         *cache;
  BindGroupCacheEntry    *entry;
  GPUBindGroup           *result;

  cache  = bindGroupCache(device);
  result = NULL;

  if (!cache || !candidate) {
    return NULL;
  }

  entry = &cache->entries[candidate->hash & GPU_BIND_GROUP_CACHE_MASK];
  bindGroupCacheLock(cache);

  if (entry->group
      && bindGroupPrivsEqual(gpu_groupPriv(entry->group), candidate)) {
    result = entry->group;
    result->_refCount++;
    deviceCacheCounterAdd(&device->cacheStats.bindGroupHits, 1u);
  }

  bindGroupCacheUnlock(cache);

  return result;
}

static GPUBindGroup*
bindGroupCacheStore(GPUDevice *device, GPUBindGroup *candidate) {
  BindGroupCache         *cache;
  BindGroupCacheEntry    *entry;
  GPUBindGroupPriv       *priv;
  GPUBindGroup           *result;

  cache  = bindGroupCache(device);
  priv   = gpu_groupPriv(candidate);
  result = candidate;

  if (!cache || !priv) {
    return result;
  }

  entry = &cache->entries[priv->hash & GPU_BIND_GROUP_CACHE_MASK];
  bindGroupCacheLock(cache);

  if (entry->group
      && bindGroupPrivsEqual(gpu_groupPriv(entry->group), priv)) {
    result = entry->group;
    result->_refCount++;
    deviceCacheCounterAdd(&device->cacheStats.bindGroupHits, 1u);
  } else {
    if (entry->group) {
      deviceCacheCounterAdd(&device->cacheStats.bindGroupCollisions, 1u);
    }

    deviceCacheCounterAdd(&device->cacheStats.bindGroupMisses, 1u);
    entry->group = candidate;
  }

  bindGroupCacheUnlock(cache);

  return result;
}

static bool
releaseBindGroup(GPUBindGroup *group) {
  BindGroupCache         *cache;
  BindGroupCacheEntry    *entry;
  GPUBindGroupPriv       *priv;
  bool                    destroy;

  if (!group) {
    return false;
  }

  cache = bindGroupCache(group->_device);
  priv  = gpu_groupPriv(group);

  if (!cache || !priv) {
    if (group->_refCount == 0u) {
      return false;
    }
    return --group->_refCount == 0u;
  }

  entry = &cache->entries[priv->hash & GPU_BIND_GROUP_CACHE_MASK];
  bindGroupCacheLock(cache);
  destroy = false;

  if (group->_refCount > 0u) {
    group->_refCount--;
    destroy = group->_refCount == 0u;
  }

  if (destroy && entry->group == group) {
    entry->group = NULL;
  }

  bindGroupCacheUnlock(cache);

  return destroy;
}

static GPUPipelineLayoutPriv*
gpu_pipelineLayoutPriv(GPUPipelineLayout *layout) {
  return layout ? layout->_priv : NULL;
}

static uint32_t
metalEntrySlotCount(const GPUBindGroupLayoutEntry *entry) {
  if (!entry) {
    return 0u;
  }

  return layoutEntryKind(entry) == GPUBindKindBuffer
         && entry->arrayCount > 1u
           ? 1u
           : entry->arrayCount;
}

static GPU_INLINE int
gpu_pipelineLayoutAcceptsBindGroup(GPUPipelineLayout *pipelineLayout,
                                   uint32_t           groupIndex,
                                   GPUBindGroup      *group) {
  GPUPipelineLayoutPriv *pipelinePriv;
  GPUBindGroupPriv      *groupPriv;

  pipelinePriv = gpu_pipelineLayoutPriv(pipelineLayout);
  groupPriv    = gpu_groupPriv(group);

  if (!pipelinePriv || !groupPriv
      || groupIndex >= pipelinePriv->bindGroupLayoutCount) {
    return 0;
  }

  return pipelinePriv->bindGroupLayouts[groupIndex] == groupPriv->layout;
}

static int
u64Add(uint64_t a, uint64_t b, uint64_t *out) {
  if (!out || b > UINT64_MAX - a) {
    return 0;
  }

  *out = a + b;

  return 1;
}

static int
samplerDescIsValid(const GPUSamplerDesc *desc) {
  if (!desc) {
    return 0;
  }

  return (desc->minFilter == GPU_FILTER_NEAREST
          || desc->minFilter == GPU_FILTER_LINEAR)
         && (desc->magFilter == GPU_FILTER_NEAREST
          || desc->magFilter == GPU_FILTER_LINEAR)
         && (desc->mipFilter == GPU_MIP_FILTER_NEAREST
          || desc->mipFilter == GPU_MIP_FILTER_LINEAR)
         && (desc->addressU == GPU_ADDRESS_MODE_REPEAT
          || desc->addressU == GPU_ADDRESS_MODE_MIRRORED_REPEAT
          || desc->addressU == GPU_ADDRESS_MODE_CLAMP_TO_EDGE)
         && (desc->addressV == GPU_ADDRESS_MODE_REPEAT
          || desc->addressV == GPU_ADDRESS_MODE_MIRRORED_REPEAT
          || desc->addressV == GPU_ADDRESS_MODE_CLAMP_TO_EDGE)
         && (desc->addressW == GPU_ADDRESS_MODE_REPEAT
          || desc->addressW == GPU_ADDRESS_MODE_MIRRORED_REPEAT
          || desc->addressW == GPU_ADDRESS_MODE_CLAMP_TO_EDGE)
         && (uint32_t)desc->compare <= GPU_COMPARE_ALWAYS
         && desc->maxAnisotropy <= 16u
         && (desc->maxAnisotropy <= 1u
          || (desc->minFilter == GPU_FILTER_LINEAR
           && desc->magFilter == GPU_FILTER_LINEAR
           && desc->mipFilter == GPU_MIP_FILTER_LINEAR));
}

static int
visibilityIsValid(GPUShaderStageFlags visibility) {
  const GPUShaderStageFlags knownStages = GPU_SHADER_STAGE_VERTEX_BIT |
                                          GPU_SHADER_STAGE_FRAGMENT_BIT |
                                          GPU_SHADER_STAGE_COMPUTE_BIT |
                                          GPU_SHADER_STAGE_TASK_BIT |
                                          GPU_SHADER_STAGE_MESH_BIT |
                                          GPU_SHADER_STAGE_RAY_GENERATION_BIT |
                                          GPU_SHADER_STAGE_MISS_BIT |
                                          GPU_SHADER_STAGE_CLOSEST_HIT_BIT |
                                          GPU_SHADER_STAGE_ANY_HIT_BIT |
                                          GPU_SHADER_STAGE_INTERSECTION_BIT |
                                          GPU_SHADER_STAGE_CALLABLE_BIT;

  return visibility != 0u && (visibility & ~knownStages) == 0u;
}

/* the shader reads a texel view as its sample type: floats (unorm, snorm and float formats), or the
 * format's integer kind */
static bool
texelFormatMatchesSampleType(GPUFormat format, GPUTextureSampleType sampleType) {
  /* block and depth formats fail later: their texel size, and no backend reports texelBuffer for them */
  if (format == GPU_FORMAT_UNDEFINED)
    return false;

  switch (formatNumericType(format)) {
    case GPU_FORMAT_NUMERIC_UINT: return sampleType == GPU_TEXTURE_SAMPLE_TYPE_UINT;
    case GPU_FORMAT_NUMERIC_SINT: return sampleType == GPU_TEXTURE_SAMPLE_TYPE_SINT;
    default:
      return sampleType == GPU_TEXTURE_SAMPLE_TYPE_FLOAT || sampleType == GPU_TEXTURE_SAMPLE_TYPE_UNFILTERABLE_FLOAT;
  }
}

static int
kindFromBindingType(GPUBindingType type, GPUBindKind *outKind) {
  if (!outKind) {
    return 0;
  }

  switch (type) {
    case GPU_BINDING_UNIFORM_BUFFER:
    case GPU_BINDING_READ_ONLY_STORAGE_BUFFER:
    case GPU_BINDING_STORAGE_BUFFER:
    case GPU_BINDING_TEXEL_BUFFER:
      *outKind = GPUBindKindBuffer;
      return 1;
    case GPU_BINDING_SAMPLED_TEXTURE:
    case GPU_BINDING_STORAGE_TEXTURE:
      *outKind = GPUBindKindTexture;
      return 1;
    case GPU_BINDING_SAMPLER:
      *outKind = GPUBindKindSampler;
      return 1;
    case GPU_BINDING_SAMPLER_FEEDBACK_EXT:
      *outKind = GPUBindKindSamplerFeedback;
      return 1;
    case GPU_BINDING_ACCELERATION_STRUCTURE:
      *outKind = GPUBindKindAccelerationStructure;
      return 1;
    default:
      return 0;
  }
}

static GPUBindKind
layoutEntryKind(const GPUBindGroupLayoutEntry *entry) {
  GPUBindKind kind;

  if (!entry || !kindFromBindingType(entry->bindingType, &kind)) {
    return GPUBindKindCount;
  }

  return kind;
}

static int
normalizeLayoutEntry(const GPUBindGroupLayoutEntry *src,
                     GPUBindGroupLayoutEntry       *dst) {
  GPUBindKind kind;

  if (!src || !dst) {
    return 0;
  }

  if (!visibilityIsValid(src->visibility)
      || !kindFromBindingType(src->bindingType, &kind)) {
    return 0;
  }

  *dst = *src;

  if (src->arrayCount == 0) {
    dst->arrayCount = 1;
  }

  switch (src->bindingType) {
    case GPU_BINDING_UNIFORM_BUFFER:
      if (src->buffer.strideBytes != 0u || src->buffer.byteAddress || src->buffer.texelView != GPU_FORMAT_UNDEFINED) {
        return 0;
      }
      break;
    case GPU_BINDING_READ_ONLY_STORAGE_BUFFER:
    case GPU_BINDING_STORAGE_BUFFER:
      if ((src->buffer.strideBytes != 0u
           && src->buffer.minBindingSize != 0u
           && src->buffer.minBindingSize < src->buffer.strideBytes)
          || (uint32_t)src->buffer.texelView >= GPU_FORMAT_COUNT
          || (src->buffer.texelView != GPU_FORMAT_UNDEFINED
              && (src->bindingType != GPU_BINDING_READ_ONLY_STORAGE_BUFFER || src->hasDynamicOffset))) {
        return 0;
      }

      if (src->buffer.strideBytes == 0u)
        dst->buffer.byteAddress = true;
      break;
    case GPU_BINDING_SAMPLED_TEXTURE:
      if ((uint32_t)src->sampledTexture.viewType > GPU_TEXTURE_VIEW_3D
          || (uint32_t)src->sampledTexture.sampleType >
            GPU_TEXTURE_SAMPLE_TYPE_UINT) {
        return 0;
      }
      break;
    case GPU_BINDING_STORAGE_TEXTURE:
      if ((uint32_t)src->storageTexture.viewType > GPU_TEXTURE_VIEW_3D
          || (uint32_t)src->storageTexture.format >= GPU_FORMAT_COUNT
          || (uint32_t)src->storageTexture.access >
            GPU_STORAGE_TEXTURE_ACCESS_READ_WRITE) {
        return 0;
      }
      break;
    case GPU_BINDING_SAMPLER:
      if ((uint32_t)src->sampler.type > GPU_SAMPLER_BINDING_COMPARISON) {
        return 0;
      }
      break;
    case GPU_BINDING_TEXEL_BUFFER:
      /* one view a binding, no dynamic offsets; a named format agrees with the sample type */
      if (src->hasDynamicOffset || dst->arrayCount != 1u
          || (uint32_t)src->texelBuffer.format >= GPU_FORMAT_COUNT
          || (uint32_t)src->texelBuffer.sampleType > GPU_TEXTURE_SAMPLE_TYPE_UINT
          || (src->texelBuffer.format != GPU_FORMAT_UNDEFINED
              && !texelFormatMatchesSampleType(src->texelBuffer.format, src->texelBuffer.sampleType))) {
        return 0;
      }
      break;
    default:
      break;
  }

  return 1;
}

static int
layoutEntryDuplicateExists(const GPUBindGroupLayoutEntry *entries,
                           uint32_t                       count,
                           uint32_t                       binding) {
  uint32_t i;

  if (!entries) {
    return 0;
  }

  for (i = 0; i < count; i++) {
    GPUBindGroupLayoutEntry entry;

    if (normalizeLayoutEntry(&entries[i], &entry)
        && entry.binding == binding) {
      return 1;
    }
  }

  return 0;
}

static int
validateLayoutEntries(const GPUBindGroupLayoutEntry *entries,
                      uint32_t                       count,
                      bool                           bindless) {
  uint32_t    i;
  GPUBindKind kind;
  bool        hasResourceArray;

  if (!entries && count > 0) {
    return 0;
  }

  hasResourceArray = false;

  for (i = 0; i < count; i++) {
    GPUBindGroupLayoutEntry entry;

    if (!normalizeLayoutEntry(&entries[i], &entry)
        || !kindFromBindingType(entry.bindingType, &kind)
        || (entry.hasDynamicOffset && kind != GPUBindKindBuffer)
        || (entry.immutableSampler
         && (kind != GPUBindKindSampler
          || !samplerDescIsValid(&entry.immutableSamplerDesc)
          || ((entry.sampler.type == GPU_SAMPLER_BINDING_COMPARISON) !=
           entry.immutableSamplerDesc.compareEnable)))
        || (bindless && entry.hasDynamicOffset)
        || layoutEntryDuplicateExists(entries,
                                      i,
                                      entry.binding)) {
      return 0;
    }

    if (entry.arrayCount > 1u
        && !(entry.immutableSampler && kind == GPUBindKindSampler)) {
      hasResourceArray = true;
    }
  }

  return !bindless || hasResourceArray;
}

static GPUResult
validateFeatureLayout(GPUDevice                     *device,
                      const GPUBindGroupLayoutEntry *entries,
                      uint32_t                       count) {
  uint32_t i;

  for (i = 0u; i < count; i++) {
    if ((entries[i].visibility &
         (GPU_SHADER_STAGE_RAY_GENERATION_BIT |
          GPU_SHADER_STAGE_MISS_BIT |
          GPU_SHADER_STAGE_CLOSEST_HIT_BIT |
          GPU_SHADER_STAGE_ANY_HIT_BIT |
          GPU_SHADER_STAGE_INTERSECTION_BIT |
          GPU_SHADER_STAGE_CALLABLE_BIT)) != 0u
        && !GPUIsFeatureEnabled(device, GPU_FEATURE_RAY_TRACING_PIPELINE)) {
      return GPU_ERROR_UNSUPPORTED;
    }

    if (entries[i].bindingType == GPU_BINDING_SAMPLER_FEEDBACK_EXT
        && !GPUIsFeatureEnabled(device, GPU_FEATURE_SAMPLER_FEEDBACK)) {
      return GPU_ERROR_UNSUPPORTED;
    }

    if (entries[i].bindingType != GPU_BINDING_ACCELERATION_STRUCTURE) {
      continue;
    }

    if (!GPUIsFeatureEnabled(device, GPU_FEATURE_RAY_QUERY)) {
      return GPU_ERROR_UNSUPPORTED;
    }

    if ((entries[i].visibility &
         (GPU_SHADER_STAGE_TASK_BIT | GPU_SHADER_STAGE_MESH_BIT)) != 0u) {
      return GPU_ERROR_UNSUPPORTED;
    }
  }

  return GPU_OK;
}

static GPUResult
bindlessLayoutEnabled(GPUDevice                          *device,
                      const GPUBindGroupLayoutCreateInfo *info,
                      bool                               *outEnabled,
                      const GPUBindGroupLayout          **outSourceLayout) {
  const GPUBindGroupLayout *sourceLayout;
  const GPUChainedStruct   *chain;
  bool                      enabled;

  if (!device || !info || !outEnabled || !outSourceLayout) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  chain        = info->chain.pNext;
  sourceLayout = NULL;
  enabled      = false;

  while (chain) {
    const GPUBindlessLayoutEXT *bindlessInfo;

    if (chain->sType != GPU_STRUCTURE_TYPE_BINDLESS_LAYOUT_EXT
        || enabled
        || (chain->structSize != 0u
         && chain->structSize < sizeof(GPUBindlessLayoutEXT))) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    bindlessInfo = (const GPUBindlessLayoutEXT *)chain;
    sourceLayout = bindlessInfo->sourceLayout;
    enabled      = true;
    chain        = chain->pNext;
  }

  if (enabled && !GPUIsFeatureEnabled(device, GPU_FEATURE_BINDLESS)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (sourceLayout && sourceLayout->_device != device) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outEnabled      = enabled;
  *outSourceLayout = sourceLayout;

  return GPU_OK;
}

static int
bindGroupEntryHasResource(const GPUBindGroupLayoutEntry *layoutEntry,
                          const GPUBindGroupEntry       *entry) {
  GPUBindKind kind;

  if (!layoutEntry) {
    return 0;
  }

  kind = layoutEntryKind(layoutEntry);

  if (!entry) {
    return layoutEntry->immutableSampler
           && kind == GPUBindKindSampler;
  }

  switch (kind) {
    case GPUBindKindBuffer:
      return entry->buffer.buffer != NULL;
    case GPUBindKindTexture:
      return entry->textureView != NULL;
    case GPUBindKindSampler:
      return entry->sampler != NULL;
    case GPUBindKindSamplerFeedback:
      return entry->samplerFeedback != NULL;
    case GPUBindKindAccelerationStructure:
      return entry->accelerationStructure != NULL;
    default:
      return 0;
  }
}

static int
bindGroupEntryMatchesDevice(GPUDevice                     *device,
                            const GPUBindGroupLayoutEntry *layoutEntry,
                            const GPUBindGroupEntry       *entry) {
  GPUBindKind kind;

  if (!device || !layoutEntry || !entry) {
    return 0;
  }

  kind = layoutEntryKind(layoutEntry);

  switch (kind) {
    case GPUBindKindBuffer:
      return entry->buffer.buffer && entry->buffer.buffer->device == device;
    case GPUBindKindTexture:
      return entry->textureView && entry->textureView->_texture
             && entry->textureView->_texture->device == device;
    case GPUBindKindSampler:
      return entry->sampler && entry->sampler->device == device;
    case GPUBindKindSamplerFeedback:
      return entry->samplerFeedback
             && entry->samplerFeedback->device == device;
    case GPUBindKindAccelerationStructure:
      return entry->accelerationStructure
             && entry->accelerationStructure->device == device;
    default:
      return 0;
  }
}

static int
bindingBufferUsage(GPUBindingType bindingType, GPUBufferUsageFlags *outUsage) {
  if (!outUsage) {
    return 0;
  }

  switch (bindingType) {
    case GPU_BINDING_UNIFORM_BUFFER:
      *outUsage = GPU_BUFFER_USAGE_UNIFORM;
      return 1;
    case GPU_BINDING_READ_ONLY_STORAGE_BUFFER:
    case GPU_BINDING_STORAGE_BUFFER:
      *outUsage = GPU_BUFFER_USAGE_STORAGE;
      return 1;
    case GPU_BINDING_TEXEL_BUFFER:
      *outUsage = GPU_BUFFER_USAGE_TEXEL;
      return 1;
    default:
      return 0;
  }
}

static int
bindGroupBufferRangeValid(const GPUBindGroupLayoutEntry *layoutEntry,
                          const GPUBindGroupEntry       *entry) {
  GPUBufferUsageFlags usage;

  if (!layoutEntry || !entry
      || layoutEntryKind(layoutEntry) != GPUBindKindBuffer) {
    return 1;
  }

  if (!bindingBufferUsage(layoutEntry->bindingType, &usage)) {
    return 0;
  }

  /* a texel view: whole texels of a format the layout and the entry agree on (the device's limits and the
   * format's support are checked where the device is known, texelBufferEntryValid) */
  if (layoutEntry->bindingType == GPU_BINDING_TEXEL_BUFFER) {
    GPUFormatLayout texel;
    GPUFormat       format;

    format = entry->texelFormat != GPU_FORMAT_UNDEFINED ? entry->texelFormat : layoutEntry->texelBuffer.format;

    return bufferHasUsage(entry->buffer.buffer, usage)
           && bufferRangeValid(entry->buffer.buffer, entry->buffer.offset, entry->buffer.size)
           && format != GPU_FORMAT_UNDEFINED && (uint32_t)format < GPU_FORMAT_COUNT
           && (layoutEntry->texelBuffer.format == GPU_FORMAT_UNDEFINED || layoutEntry->texelBuffer.format == format)
           && texelFormatMatchesSampleType(format, layoutEntry->texelBuffer.sampleType)
           && gpuFormatLayout(format, &texel) && texel.blockWidth == 1u && texel.blockHeight == 1u
           && entry->buffer.size != 0u && entry->buffer.size % texel.bytesPerBlock == 0u
           && entry->buffer.offset % texel.bytesPerBlock == 0u;
  }

  if (!bufferHasUsage(entry->buffer.buffer, usage)
      || !bufferRangeValid(entry->buffer.buffer,
                           entry->buffer.offset,
                           entry->buffer.size)
      || entry->buffer.size < layoutEntry->buffer.minBindingSize) {
    return 0;
  }

  if (layoutEntry->buffer.strideBytes != 0u
      && (entry->buffer.offset % layoutEntry->buffer.strideBytes != 0u
       || entry->buffer.size % layoutEntry->buffer.strideBytes != 0u)) {
    return 0;
  }

  return 1;
}

static int
bindingTextureUsage(GPUBindingType bindingType, GPUTextureUsageFlags *outUsage) {
  if (!outUsage) {
    return 0;
  }

  switch (bindingType) {
    case GPU_BINDING_SAMPLED_TEXTURE:
      *outUsage = GPU_TEXTURE_USAGE_SAMPLED;
      return 1;
    case GPU_BINDING_STORAGE_TEXTURE:
      *outUsage = GPU_TEXTURE_USAGE_STORAGE;
      return 1;
    default:
      return 0;
  }
}

static int
bindGroupTextureViewValid(const GPUBindGroupLayoutEntry *layoutEntry,
                          const GPUBindGroupEntry       *entry) {
  GPUTexture          *texture;
  GPUTextureUsageFlags usage;

  if (!layoutEntry || !entry
      || layoutEntryKind(layoutEntry) != GPUBindKindTexture) {
    return 1;
  }

  if (!bindingTextureUsage(layoutEntry->bindingType, &usage)) {
    return 0;
  }

  texture = entry->textureView ? entry->textureView->_texture : NULL;

  if (!texture || ((texture->usage | texture->_imageBufferUsage) & usage) != usage) {
    return 0;
  }

  if (layoutEntry->bindingType == GPU_BINDING_SAMPLED_TEXTURE) {
    GPUTextureView *sampledView;

    GPUTextureSampleType sampleType;

    sampledView = entry->textureView;

    if (sampledView->viewType != layoutEntry->sampledTexture.viewType
        || (texture->sampleCount > 1u) !=
          layoutEntry->sampledTexture.multisampled) {
      return 0;
    }

    switch (sampledView->format) {
      case GPU_FORMAT_DEPTH16_UNORM:
      case GPU_FORMAT_DEPTH24_UNORM_STENCIL8:
      case GPU_FORMAT_DEPTH32_FLOAT:
      case GPU_FORMAT_DEPTH32_FLOAT_STENCIL8:
        sampleType = GPU_TEXTURE_SAMPLE_TYPE_DEPTH;
        break;
      case GPU_FORMAT_R8_SINT:
      case GPU_FORMAT_R16_SINT:
      case GPU_FORMAT_RG8_SINT:
      case GPU_FORMAT_R32_SINT:
      case GPU_FORMAT_RG16_SINT:
      case GPU_FORMAT_RGBA8_SINT:
      case GPU_FORMAT_RG32_SINT:
      case GPU_FORMAT_RGBA16_SINT:
      case GPU_FORMAT_RGBA32_SINT:
        sampleType = GPU_TEXTURE_SAMPLE_TYPE_SINT;
        break;
      case GPU_FORMAT_R8_UINT:
      case GPU_FORMAT_R16_UINT:
      case GPU_FORMAT_RG8_UINT:
      case GPU_FORMAT_R32_UINT:
      case GPU_FORMAT_RG16_UINT:
      case GPU_FORMAT_RGBA8_UINT:
      case GPU_FORMAT_RGB10A2_UINT:
      case GPU_FORMAT_RG32_UINT:
      case GPU_FORMAT_RGBA16_UINT:
      case GPU_FORMAT_RGBA32_UINT:
        sampleType = GPU_TEXTURE_SAMPLE_TYPE_UINT;
        break;
      default:
        sampleType = GPU_TEXTURE_SAMPLE_TYPE_FLOAT;
        break;
    }

    if (layoutEntry->sampledTexture.sampleType != sampleType
        && !(sampleType == GPU_TEXTURE_SAMPLE_TYPE_FLOAT
          && layoutEntry->sampledTexture.sampleType ==
            GPU_TEXTURE_SAMPLE_TYPE_UNFILTERABLE_FLOAT)) {
      return 0;
    }
  } else {
    GPUTextureView *storageView;

    storageView = entry->textureView;

    if (storageView->viewType != layoutEntry->storageTexture.viewType
        || (layoutEntry->storageTexture.format != GPU_FORMAT_UNDEFINED
         && storageView->format != layoutEntry->storageTexture.format)) {
      return 0;
    }
  }

  return 1;
}

static int
bindGroupEntryMatchesLayout(const GPUBindGroupLayoutEntry *layoutEntry,
                            const GPUBindGroupEntry       *entry) {
  GPUBindKind layoutKind;

  if (!layoutEntry || !entry
      || entry->binding != layoutEntry->binding
      || entry->arrayIndex >= layoutEntry->arrayCount
      || entry->bindingType != layoutEntry->bindingType) {
    return 0;
  }

  layoutKind = layoutEntryKind(layoutEntry);

  if (layoutEntry->immutableSampler
      && layoutKind == GPUBindKindSampler) {
    return 0;
  }

  if (layoutKind == GPUBindKindSampler && entry->sampler
      && ((layoutEntry->sampler.type == GPU_SAMPLER_BINDING_COMPARISON) !=
       entry->sampler->desc.compareEnable)) {
    return 0;
  }

  if (!bindGroupBufferRangeValid(layoutEntry, entry)) {
    return 0;
  }

  if (!bindGroupTextureViewValid(layoutEntry, entry)) {
    return 0;
  }

  return bindGroupEntryHasResource(layoutEntry, entry);
}

static const GPUBindGroupEntry*
findBindGroupEntry(const GPUBindGroupEntry       *entries,
                   uint32_t                       count,
                   const GPUBindGroupLayoutEntry *layoutEntry,
                   uint32_t                       arrayIndex) {
  uint32_t i;

  if (!entries || !layoutEntry) {
    return NULL;
  }

  for (i = 0; i < count; i++) {
    if (entries[i].arrayIndex == arrayIndex
        && bindGroupEntryMatchesLayout(layoutEntry, &entries[i])) {
      return &entries[i];
    }
  }

  return NULL;
}

/* an entry the group binds: all but immutable samplers, which are too where the backend sets them with the group
   (GPUDescriptorApi.immutableSamplersInGroups) */
static int
bindGroupLayoutEntryNeedsBinding(const GPUBindGroupLayoutPriv *layout, uint32_t index) {
  const GPUBindGroupLayoutEntry *entry;

  entry = &layout->entries[index];

  return !(entry->immutableSampler && layoutEntryKind(entry) == GPUBindKindSampler)
         || (layout->immutableSamplers && layout->immutableSamplers[index]);
}

static int
bindGroupRuntimeCount(const GPUBindGroupLayoutPriv *layout,
                      uint32_t                     *outCount) {
  uint32_t count;
  uint32_t i;

  if (!layout || !outCount) {
    return 0;
  }

  count = 0u;

  for (i = 0u; i < layout->count; i++) {
    if (!bindGroupLayoutEntryNeedsBinding(layout, i)) {
      continue;
    }

    if (layout->entries[i].arrayCount > UINT32_MAX - count) {
      return 0;
    }

    count += layout->entries[i].arrayCount;
  }

  *outCount = count;

  return 1;
}

/* the bindings a group takes from its layout, not its entries: the samplers the layout holds */
static uint32_t
bindGroupHeldCount(const GPUBindGroupLayoutPriv *layout) {
  uint32_t count, i;

  for (i = 0u, count = 0u; layout->immutableSamplers && i < layout->count; i++)
    count += layout->immutableSamplers[i] ? layout->entries[i].arrayCount : 0u;

  return count;
}

static int
bindGroupRuntimeBase(const GPUBindGroupLayoutPriv *layout,
                     uint32_t                      layoutEntryIndex,
                     uint32_t                     *outBase) {
  uint32_t base;
  uint32_t i;

  if (!layout || !outBase || layoutEntryIndex >= layout->count) {
    return 0;
  }

  base = 0u;

  for (i = 0u; i < layoutEntryIndex; i++) {
    if (!bindGroupLayoutEntryNeedsBinding(layout, i)) {
      continue;
    }

    if (layout->entries[i].arrayCount > UINT32_MAX - base) {
      return 0;
    }

    base += layout->entries[i].arrayCount;
  }

  *outBase = base;

  return 1;
}

static int
bindGroupDynamicBase(const GPUBindGroupLayoutPriv *layout,
                     uint32_t                      binding,
                     uint32_t                     *outBase) {
  const GPUBindGroupLayoutEntry *entry;
  uint32_t                       base;
  uint32_t                       i;

  if (!layout || !outBase) {
    return 0;
  }

  base = 0u;

  for (i = 0u; i < layout->count; i++) {
    entry = &layout->entries[i];

    if (!entry->hasDynamicOffset || entry->binding >= binding) {
      continue;
    }

    if (entry->arrayCount > UINT32_MAX - base) {
      return 0;
    }

    base += entry->arrayCount;
  }

  *outBase = base;

  return 1;
}

/* texel entries against the device: the format reads through texel views there, the offset meets its
 * alignment, and the view holds no more texels than it allows */
static GPUResult
validateTexelBufferEntries(GPUDevice                    *device,
                           const GPUBindGroupLayoutPriv *layoutPriv,
                           const GPUBindGroupEntry      *entries,
                           uint32_t                      count) {
  GPUDeviceCapabilities caps;
  GPUFormatCapabilities formatCaps;
  GPUFormatLayout       texel;
  GPUFormat             format;
  uint32_t              i;
  uint32_t              j;
  bool                  haveCaps;

  haveCaps = false;

  for (i = 0u; i < count; i++) {
    if (entries[i].bindingType != GPU_BINDING_TEXEL_BUFFER)
      continue;

    format = entries[i].texelFormat;

    for (j = 0u; format == GPU_FORMAT_UNDEFINED && layoutPriv && j < layoutPriv->count; j++)
      if (layoutPriv->entries[j].binding == entries[i].binding
          && layoutPriv->entries[j].bindingType == GPU_BINDING_TEXEL_BUFFER)
        format = layoutPriv->entries[j].texelBuffer.format;

    if (!haveCaps) {
      if (GPUGetDeviceCapabilities(device, &caps) != GPU_OK)
        return GPU_ERROR_BACKEND_FAILURE;
      haveCaps = true;
    }

    if (format == GPU_FORMAT_UNDEFINED || !gpuFormatLayout(format, &texel) || texel.bytesPerBlock == 0u)
      return GPU_ERROR_INVALID_ARGUMENT;

    if (GPUGetFormatCapabilities(device->adapter, format, &formatCaps) != GPU_OK || !formatCaps.texelBuffer
        || caps.limits.maxTexelBufferElements == 0u)
      return GPU_ERROR_UNSUPPORTED;

    if ((caps.limits.minTexelBufferOffsetAlignment
         && entries[i].buffer.offset % caps.limits.minTexelBufferOffsetAlignment != 0u)
        || entries[i].buffer.size / texel.bytesPerBlock > caps.limits.maxTexelBufferElements)
      return GPU_ERROR_INVALID_ARGUMENT;
  }

  return GPU_OK;
}

static GPUResult
validateBindGroupEntries(const GPUBindGroupLayoutPriv *layoutPriv,
                         const GPUBindGroupEntry      *entries,
                         uint32_t                      count,
                         bool                          allowPartial) {
  uint64_t  stackMatched[GPU_BIND_GROUP_MATCH_STACK_WORDS] = {0};
  uint64_t *matched;
  size_t    matchedWordCount;
  uint64_t  matchMask;
  size_t    matchWord;
  uint32_t  runtimeCount;
  uint32_t  i;
  uint32_t  matchIndex;
  uint32_t  matchBase;
  uint32_t  matchSlot;
  uint32_t  j;

  if (!layoutPriv || (!entries && count > 0)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  /* the entries given: all the group binds but the samplers its layout holds and its sampler states, the group's
     own */
  if (!bindGroupRuntimeCount(layoutPriv, &runtimeCount)
      || count > runtimeCount - bindGroupHeldCount(layoutPriv) - layoutPriv->samplerStateCount
      || (!allowPartial && count != runtimeCount - bindGroupHeldCount(layoutPriv) - layoutPriv->samplerStateCount)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  matched          = stackMatched;
  matchedWordCount = runtimeCount / 64u;

  if (runtimeCount % 64u != 0u) {
    matchedWordCount++;
  }

  if (matchedWordCount > GPU_ARRAY_LEN(stackMatched)) {
    if (!(matched = calloc(matchedWordCount, sizeof(*matched)))) {
      return GPU_ERROR_OUT_OF_MEMORY;
    }
  }

  for (i = 0; i < count; i++) {
    matchIndex = UINT32_MAX;

    for (j = 0; j < layoutPriv->count; j++) {
      if (layoutIsStateEntry(layoutPriv, j)
          || !bindGroupEntryMatchesLayout(&layoutPriv->entries[j],
                                          &entries[i])) {
        continue;
      }

      matchIndex = j;
      break;
    }

    if (matchIndex == UINT32_MAX
        || !bindGroupRuntimeBase(layoutPriv, matchIndex, &matchBase)
        || entries[i].arrayIndex > UINT32_MAX - matchBase) {
      goto invalid;
    }

    matchSlot = matchBase + entries[i].arrayIndex;
    matchWord = matchSlot / 64u;
    matchMask = 1ull << (matchSlot % 64u);

    if ((matched[matchWord] & matchMask) != 0u) {
      goto invalid;
    }

    matched[matchWord] |= matchMask;
  }

  if (matched != stackMatched) {
    free(matched);
  }
  return GPU_OK;

invalid:
  if (matched != stackMatched) {
    free(matched);
  }
  return GPU_ERROR_INVALID_ARGUMENT;
}

static GPUResult
compileWebGPULayoutBindings(const GPUBindGroupLayoutEntry *entries,
                            uint32_t                       count,
                            uint32_t                      *bindings) {
  uint32_t cursor;
  uint32_t selectedBinding;
  uint32_t selectedEntry;

  if (count > 0u && (!entries || !bindings)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  for (uint32_t i = 0u; i < count; i++) {
    bindings[i] = UINT32_MAX;
  }

  cursor = 0u;

  for (uint32_t assigned = 0u; assigned < count; assigned++) {
    selectedBinding = UINT32_MAX;
    selectedEntry   = UINT32_MAX;

    for (uint32_t entryIndex = 0u; entryIndex < count; entryIndex++) {
      if (bindings[entryIndex] == UINT32_MAX
          && (selectedEntry == UINT32_MAX
           || entries[entryIndex].binding < selectedBinding)) {
        selectedBinding = entries[entryIndex].binding;
        selectedEntry   = entryIndex;
      }
    }

    if (selectedEntry == UINT32_MAX
        || entries[selectedEntry].arrayCount > UINT32_MAX - cursor) {
      return GPU_ERROR_UNSUPPORTED;
    }

    bindings[selectedEntry] = cursor;
    cursor += entries[selectedEntry].arrayCount;
  }

  return GPU_OK;
}

static bool
layoutHasDescriptorArrays(const GPUBindGroupLayoutEntry *entries,
                          uint32_t                       count) {
  uint32_t i;

  if (count > 0u && !entries) {
    return false;
  }

  for (i = 0u; i < count; i++) {
    if (entries[i].arrayCount > 1u) {
      return true;
    }
  }

  return false;
}


/* where the backend has no immutable samplers of its own (GPUDescriptorApi.immutableSamplersInGroups): each such
   entry's sampler, made once with the layout and bound in every element of every group made from it */

static GPUResult
layoutImmutableSamplers(GPUDevice *device, GPUBindGroupLayoutPriv *priv) {
  GPUSamplerCreateInfo info;
  GPUResult            result;
  uint32_t             i;

  for (i = 0u; i < priv->count; i++) {
    if (!priv->entries[i].immutableSampler || layoutEntryKind(&priv->entries[i]) != GPUBindKindSampler)
      continue;

    if (!priv->immutableSamplers && !(priv->immutableSamplers = calloc(priv->count, sizeof(*priv->immutableSamplers))))
      return GPU_ERROR_OUT_OF_MEMORY;

    memset(&info, 0, sizeof(info));
    info.chain.sType      = GPU_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.chain.structSize = sizeof(info);
    info.desc             = priv->entries[i].immutableSamplerDesc;

    if ((result = GPUCreateSampler(device, &info, false, &priv->immutableSamplers[i])) != GPU_OK) {
      layoutImmutableSamplersFree(priv);
      return result;
    }
  }

  return GPU_OK;
}

/*
 * the first state word of each sampler marked integerSamples ('outFirsts',
 * UINT32_MAX for the other entries, may be NULL) and the words they reach:
 * USL's (usl_lower_integer_samples) from the layout alone, in order of
 * binding a sampler's at its binding, an array's elements' from there, one an
 * element, a binding inside those of an array before it past them; so a
 * group with no array of them has its samplers' at their bindings. false
 * past the words a uniform buffer holds (USL_SAMPLER_STATE_SLOTS)
 */

static bool
layoutStateWords(const GPUBindGroupLayoutEntry *entries, uint32_t count, uint32_t *outFirsts, uint32_t *outWords) {
  uint32_t i, j, next, end, elements, first;

  for (i = 0u; outFirsts && i < count; i++)
    outFirsts[i] = UINT32_MAX;

  /* the marked ones by increasing binding, each from its binding or the end of the one before */
  for (end = 0u, next = 0u, *outWords = 0u;; next = entries[j].binding + 1u) {
    for (i = 0u, j = UINT32_MAX; i < count; i++) {
      if (entries[i].bindingType == GPU_BINDING_SAMPLER && entries[i].sampler.integerSamples
          && entries[i].binding >= next && (j == UINT32_MAX || entries[i].binding < entries[j].binding))
        j = i;
    }

    if (j == UINT32_MAX)
      break;

    elements = entries[j].arrayCount ? entries[j].arrayCount : 1u;
    first    = entries[j].binding > end ? entries[j].binding : end;

    if (first >= USL_SAMPLER_STATE_SLOTS || elements > USL_SAMPLER_STATE_SLOTS - first)
      return false;

    if (outFirsts)
      outFirsts[j] = first;

    end       = first + elements;
    *outWords = end;
  }

  return true;
}

/*
 * the group's sampler states, where the device fetches integer textures by
 * their samplers' (USL_SAMPLER_STATE_ATOM): one uniform buffer at backend
 * binding USL_SAMPLER_STATE_BINDING_BASE, each state a word
 * (layoutStateWords), four to each 16 bytes, as many as reach the last;
 * its own binding past the rest. false where no sampler is marked
 * integerSamples or the device samples them itself
 */

static GPUResult
layoutSamplerStates(const GPUApi                  *api,
                    const GPUBindGroupLayoutEntry *entries,
                    uint32_t                       count,
                    GPUBindGroupLayoutEntry       *outEntry,
                    bool                          *outAdded) {
  uint32_t slots, last, i;

  *outAdded = false;
  memset(outEntry, 0, sizeof(*outEntry));

  for (i = 0u, last = 0u; i < count; i++) {
    last = entries[i].binding > last ? entries[i].binding : last;

    if (entries[i].bindingType == GPU_BINDING_SAMPLER && entries[i].sampler.integerSamples)
      outEntry->visibility |= entries[i].visibility;
  }

  if (!deviceFetchesIntegerSamples(api))
    return GPU_OK;

  if (!layoutStateWords(entries, count, NULL, &slots))
    return GPU_ERROR_INVALID_ARGUMENT;

  if (slots == 0u)
    return GPU_OK;

  if (last == UINT32_MAX)
    return GPU_ERROR_INVALID_ARGUMENT;

  outEntry->binding               = last + 1u;
  outEntry->bindingType           = GPU_BINDING_UNIFORM_BUFFER;
  outEntry->buffer.minBindingSize = (uint64_t)(slots + 3u) / 4u * 16u; /* four states a 16 bytes */
  outEntry->arrayCount            = 1u;
  *outAdded                       = true;

  return GPU_OK;
}

static GPUResult
gpu_createBindGroupLayout(GPUDevice                          *device,
                          const GPUBindGroupLayoutCreateInfo *info,
                          const uint32_t                     *backendBindings,
                          GPUBindGroupLayout                **outLayout) {
  GPUBindGroupLayout            *layout;
  GPUBindGroupLayoutPriv        *priv;
  const GPUBindGroupLayoutPriv  *sourcePriv;
  const GPUBindGroupLayout      *sourceLayout;
  const GPUBindGroupLayoutEntry *entries;
  GPUBindGroupLayoutEntry        states;
  GPUApi                        *api;
  GPUResult                      result;
  uint32_t                       count;
  uint32_t                       total;
  uint32_t                       i;
  bool                           hasBackendBindings;
  bool                           hasStates;
  bool                           bindless;

  if (!outLayout) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outLayout = NULL;

  if (!device || !info) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.structSize != 0 && info->chain.structSize < sizeof(*info)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  result = bindlessLayoutEnabled(device,
                                 info,
                                 &bindless,
                                 &sourceLayout);

  if (result != GPU_OK) {
    return result;
  }

  entries            = info->pEntries;
  count              = info->entryCount;
  hasBackendBindings = backendBindings != NULL;
  sourcePriv         = sourceLayout ? gpu_layoutPriv(sourceLayout) : NULL;

  /* a source's own entries; its sampler states made again from its samplers */
  if (sourceLayout) {
    if (!sourcePriv || backendBindings || count != 0u || entries) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    entries            = sourcePriv->entries;
    count              = sourcePriv->count - sourcePriv->samplerStateCount;
    backendBindings    = sourcePriv->backendBindings;
    hasBackendBindings = sourcePriv->hasBackendBindings;
  }

  if (!validateLayoutEntries(entries, count, bindless)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  result = validateFeatureLayout(device, entries, count);

  if (result != GPU_OK) {
    return result;
  }

  api = deviceApi(device);

  if ((result = layoutSamplerStates(api, entries, count, &states, &hasStates)) != GPU_OK) {
    return result;
  }

  total  = count + hasStates;
  layout = calloc(1, sizeof(*layout));
  priv   = calloc(1, sizeof(*priv));

  if (!layout || !priv) {
    free(layout);
    free(priv);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if ((size_t)total > SIZE_MAX / sizeof(*priv->entries)) {
    free(priv);
    free(layout);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (total > 0) {
    priv->entries         = calloc(total, sizeof(*priv->entries));
    priv->backendBindings = calloc(total, sizeof(*priv->backendBindings));

    if (!priv->entries || !priv->backendBindings) {
      layoutPrivFree(priv);
      free(layout);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    for (i = 0; i < total; i++) {
      if (!normalizeLayoutEntry(i < count ? &entries[i] : &states, &priv->entries[i])) {
        layoutPrivFree(priv);
        free(layout);
        return GPU_ERROR_INVALID_ARGUMENT;
      }

      priv->backendBindings[i] = i == count       ? USL_SAMPLER_STATE_BINDING_BASE
                                 : backendBindings ? backendBindings[i]
                                                   : priv->entries[i].binding;

      if (priv->backendBindings[i] == UINT32_MAX) {
        layoutPrivFree(priv);
        free(layout);
        return GPU_ERROR_INVALID_ARGUMENT;
      }
    }
  }

  if (!hasBackendBindings && api && api->backend == GPU_BACKEND_WEBGPU
      && layoutHasDescriptorArrays(priv->entries, count)) {
    result = compileWebGPULayoutBindings(priv->entries,
                                         count,
                                         priv->backendBindings);

    if (result != GPU_OK) {
      layoutPrivFree(priv);
      free(layout);
      return result;
    }

    hasBackendBindings = true;
  }

  /* the sampler states' binding no other entry's on WebGPU, where the rest keep theirs */
  for (i = 0u; hasStates && api->backend == GPU_BACKEND_WEBGPU && i < count; i++) {
    if (priv->backendBindings[i] <= USL_SAMPLER_STATE_BINDING_BASE
        && USL_SAMPLER_STATE_BINDING_BASE - priv->backendBindings[i] < priv->entries[i].arrayCount) {
      layoutPrivFree(priv);
      free(layout);
      return GPU_ERROR_INVALID_ARGUMENT;
    }
  }

  /* each marked sampler's words, from the entries as normalized */
  if (hasStates) {
    uint32_t words;

    result = (priv->stateWords = malloc((size_t)total * sizeof(*priv->stateWords))) == NULL ? GPU_ERROR_BACKEND_FAILURE
             : !layoutStateWords(priv->entries, count, priv->stateWords, &words)          ? GPU_ERROR_INVALID_ARGUMENT
                                                                                           : GPU_OK;

    if (result != GPU_OK) {
      layoutPrivFree(priv);
      free(layout);
      return result;
    }

    priv->stateWords[count] = UINT32_MAX;
  }

  priv->count              = total;
  priv->samplerStateCount  = hasStates;
  priv->hasBackendBindings = hasBackendBindings;
  priv->bindless           = bindless;
  layout->_device          = device;
  layout->_priv            = priv;

  if (api && api->descriptor.immutableSamplersInGroups
      && (result = layoutImmutableSamplers(device, priv)) != GPU_OK) {
    layoutPrivFree(priv);
    free(layout);
    return result;
  }

  if (api && api->descriptor.createBindGroupLayout) {
    result = api->descriptor.createBindGroupLayout(device, layout);

    if (result != GPU_OK) {
      if (layout->_native && api->descriptor.destroyBindGroupLayout) {
        api->descriptor.destroyBindGroupLayout(layout);
      }

      layoutPrivFree(priv);
      free(layout);
      return result;
    }
  }

  *outLayout = layout;

  return GPU_OK;
}

static int
layoutEntryUsesStage(GPUShaderStageFlags visibility,
                     GPUShaderStageFlags stage) {
  return (visibility & stage) != 0u;
}

static void
clearPipelineBindings(GPUPipelineLayoutPriv *priv) {
  uint32_t i;

  if (!priv || !priv->backendBindings) {
    return;
  }

  for (i = 0; i < priv->bindGroupLayoutCount; i++) {
    free(priv->backendBindings[i]);
  }

  free(priv->backendBindings);
  priv->backendBindings = NULL;
}

static int
pipelineSlotIsUsed(const GPUPipelineLayoutPriv *priv,
                   GPUBindKind                  kind,
                   uint32_t                     slot,
                   GPUShaderStageFlags          visibility) {
  GPUBindGroupLayoutPriv *layout;
  uint32_t                groupIndex;
  uint32_t                entryIndex;
  uint32_t                base;

  if (!priv || !priv->backendBindings) {
    return 0;
  }

  for (groupIndex = 0;
       groupIndex < priv->bindGroupLayoutCount;
       groupIndex++) {
    layout = gpu_layoutPriv(priv->bindGroupLayouts[groupIndex]);

    if (!layout || !priv->backendBindings[groupIndex]) {
      continue;
    }

    for (entryIndex = 0; entryIndex < layout->count; entryIndex++) {
      if (metalSlotKind(metalEntryKind(&layout->entries[entryIndex])) ==
            metalSlotKind(kind)
          && (layout->entries[entryIndex].visibility & visibility) != 0u
          && priv->backendBindings[groupIndex][entryIndex] <= slot) {
        base = priv->backendBindings[groupIndex][entryIndex];

        if (slot - base <
              metalEntrySlotCount(&layout->entries[entryIndex])) {
          return 1;
        }
      }
    }
  }

  return 0;
}

static int
pipelineRangeIsUsed(const GPUPipelineLayoutPriv *priv,
                    GPUBindKind                  kind,
                    uint32_t                     firstSlot,
                    uint32_t                     slotCount,
                    GPUShaderStageFlags          visibility) {
  uint32_t i;

  if (slotCount == 0u || firstSlot > UINT32_MAX - (slotCount - 1u)) {
    return 1;
  }

  for (i = 0u; i < slotCount; i++) {
    if (pipelineSlotIsUsed(priv,
                           kind,
                           firstSlot + i,
                           visibility)) {
      return 1;
    }
  }

  return 0;
}

static uint32_t
metalBindingLimit(GPUBindKind kind) {
  if (kind < GPUBindKindBuffer
      || kind > GPUBindKindAccelerationStructure) {
    return 0u;
  }

  return gpu_metalBindingLimits[kind];
}

static GPUBindKind
metalSlotKind(GPUBindKind kind) {
  return kind == GPUBindKindAccelerationStructure
           ? GPUBindKindBuffer
           : kind;
}

/* the Metal argument table an entry's slot is in: a texel buffer binds a buffer, read through a texture slot */
static GPUBindKind
metalEntryKind(const GPUBindGroupLayoutEntry *entry) {
  return entry && entry->bindingType == GPU_BINDING_TEXEL_BUFFER ? GPUBindKindTexture : layoutEntryKind(entry);
}

static int
pipelineBindingsAreUnique(const GPUPipelineLayoutPriv *priv) {
  GPUBindGroupLayoutPriv        *layoutA;
  const GPUBindGroupLayoutEntry *a;
  GPUBindGroupLayoutPriv        *layoutB;
  const GPUBindGroupLayoutEntry *b;
  uint32_t                       groupA;
  uint32_t                       entryA;
  uint32_t                       backendA;
  uint32_t                       groupB;
  uint32_t                       entryStartB;
  uint32_t                       entryB;
  uint32_t                       backendB;
  uint32_t                       endA;
  uint32_t                       endB;
  uint32_t                       countA;
  uint32_t                       countB;
  uint32_t                       stageIndex;

  if (!priv || priv->bindGroupLayoutCount == 0u) {
    return 1;
  }

  for (groupA = 0; groupA < priv->bindGroupLayoutCount; groupA++) {
    layoutA = gpu_layoutPriv(priv->bindGroupLayouts[groupA]);

    if (!layoutA || (layoutA->count > 0u && !priv->backendBindings[groupA])) {
      return 0;
    }

    for (entryA = 0; entryA < layoutA->count; entryA++) {
      a        = &layoutA->entries[entryA];
      backendA = priv->backendBindings[groupA][entryA];

      for (groupB = groupA; groupB < priv->bindGroupLayoutCount; groupB++) {
        layoutB     = gpu_layoutPriv(priv->bindGroupLayouts[groupB]);
        entryStartB = groupA == groupB ? entryA + 1u : 0u;

        if (!layoutB || (layoutB->count > 0u && !priv->backendBindings[groupB])) {
          return 0;
        }

        for (entryB = entryStartB; entryB < layoutB->count; entryB++) {
          b        = &layoutB->entries[entryB];
          backendB = priv->backendBindings[groupB][entryB];

          if (metalSlotKind(metalEntryKind(a)) !=
              metalSlotKind(metalEntryKind(b))) {
            continue;
          }

          countA = metalEntrySlotCount(a);
          countB = metalEntrySlotCount(b);

          if (backendA > UINT32_MAX - countA
              || backendB > UINT32_MAX - countB) {
            return 0;
          }

          endA = backendA + countA;
          endB = backendB + countB;

          if (backendA >= endB || backendB >= endA) {
            continue;
          }

          for (stageIndex = 0; stageIndex < GPU_ARRAY_LEN(gpu_pipelineStages); stageIndex++) {
            if (layoutEntryUsesStage(a->visibility, gpu_pipelineStages[stageIndex])
                && layoutEntryUsesStage(b->visibility, gpu_pipelineStages[stageIndex])) {
              return 0;
            }
          }
        }
      }
    }
  }

  return 1;
}

static GPUResult
compileDX12PipelineBindings(GPUPipelineLayoutPriv *priv) {
  GPUBindGroupLayoutPriv        *layout;
  const GPUBindGroupLayoutEntry *entry;
  uint32_t                       groupIndex;
  uint32_t                       registerClass;
  uint32_t                       cursor;
  uint32_t                       selectedEntry;
  uint32_t                       selectedBinding;
  uint32_t                       selectedCount;
  uint32_t                       entryIndex;
  uint32_t                       entryClass;

  for (groupIndex = 0u;
       groupIndex < priv->bindGroupLayoutCount;
       groupIndex++) {
    layout = gpu_layoutPriv(priv->bindGroupLayouts[groupIndex]);

    if (!layout || layout->hasBackendBindings) {
      continue;
    }

    for (registerClass = 0u;
         registerClass < GPU_DX12_REGISTER_CLASS_COUNT;
         registerClass++) {
      cursor = 0u;

      for (;;) {
        selectedEntry   = UINT32_MAX;
        selectedBinding = UINT32_MAX;

        for (entryIndex = 0u;
             entryIndex < layout->count;
             entryIndex++) {
          entry = &layout->entries[entryIndex];

          switch (entry->bindingType) {
            case GPU_BINDING_UNIFORM_BUFFER:
              entryClass = GPU_DX12_REGISTER_CBV;
              break;
            case GPU_BINDING_READ_ONLY_STORAGE_BUFFER:
            case GPU_BINDING_SAMPLED_TEXTURE:
            case GPU_BINDING_ACCELERATION_STRUCTURE:
            case GPU_BINDING_TEXEL_BUFFER:
              entryClass = GPU_DX12_REGISTER_SRV;
              break;
            case GPU_BINDING_STORAGE_BUFFER:
            case GPU_BINDING_SAMPLER_FEEDBACK_EXT:
              entryClass = GPU_DX12_REGISTER_UAV;
              break;
            case GPU_BINDING_STORAGE_TEXTURE:
              entryClass =
                entry->storageTexture.access ==
                  GPU_STORAGE_TEXTURE_ACCESS_READ_ONLY
                  ? GPU_DX12_REGISTER_SRV
                  : GPU_DX12_REGISTER_UAV;
              break;
            case GPU_BINDING_SAMPLER:
              entryClass = GPU_DX12_REGISTER_SAMPLER;
              break;
            default:
              return GPU_ERROR_UNSUPPORTED;
          }

          if (entryClass != registerClass
              || priv->backendBindings[groupIndex][entryIndex] != UINT32_MAX) {
            continue;
          }

          if (selectedEntry == UINT32_MAX
              || entry->binding < selectedBinding) {
            selectedEntry   = entryIndex;
            selectedBinding = entry->binding;
          }
        }

        if (selectedEntry == UINT32_MAX) {
          break;
        }

        selectedCount = layout->entries[selectedEntry].arrayCount;

        if (selectedCount == 0u || selectedCount > UINT32_MAX - cursor) {
          return GPU_ERROR_UNSUPPORTED;
        }

        priv->backendBindings[groupIndex][selectedEntry] = cursor;
        cursor += selectedCount;
      }
    }
  }

  return GPU_OK;
}

static GPUResult
compilePipelineBindings(GPUPipelineLayoutPriv *priv,
                        GPUBackend             backend) {
  GPUBindGroupLayoutPriv        *layout;
  const GPUBindGroupLayoutEntry *entry;
  GPUBindGroupLayoutPriv        *mappedLayout;
  GPUBindGroupLayoutPriv        *candidateLayout;
  const GPUBindGroupLayoutEntry *candidateEntry;
  uint32_t                       backendBinding;
  uint32_t                       selectedGroup;
  uint32_t                       selectedEntry;
  uint32_t                       selectedBinding;
  uint32_t                       selectedBackend;
  uint32_t                       selectedCount;
  GPUShaderStageFlags            selectedVisibility;

  if (!priv) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (priv->bindGroupLayoutCount == 0u) {
    return GPU_OK;
  }

  if (!(priv->backendBindings = calloc(priv->bindGroupLayoutCount,
                                       sizeof(*priv->backendBindings)))) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  for (uint32_t groupIndex = 0;
       groupIndex < priv->bindGroupLayoutCount;
       groupIndex++) {
    layout = gpu_layoutPriv(priv->bindGroupLayouts[groupIndex]);

    if (!layout) {
      clearPipelineBindings(priv);
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    if (layout->count == 0u) {
      continue;
    }

    if (!(priv->backendBindings[groupIndex] = malloc((size_t)layout->count * sizeof(*priv->backendBindings[groupIndex])))) {
      clearPipelineBindings(priv);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    for (uint32_t entryIndex = 0; entryIndex < layout->count; entryIndex++) {
      priv->backendBindings[groupIndex][entryIndex] = UINT32_MAX;
    }

    /* the group's sampler states: where the shaders read them, whatever the rest take */
    if (layout->samplerStateCount) {
      priv->backendBindings[groupIndex][layout->count - 1u] = USL_SAMPLER_STATE_BINDING_BASE;
    }

    if (layout->hasBackendBindings) {
      for (uint32_t mappedEntry = 0; mappedEntry < layout->count; mappedEntry++) {
        entry          = &layout->entries[mappedEntry];
        backendBinding = layout->backendBindings[mappedEntry];

        if (backendBinding == UINT32_MAX) {
          clearPipelineBindings(priv);
          return GPU_ERROR_INVALID_ARGUMENT;
        }

        if (backend == GPU_BACKEND_METAL
            && (metalEntrySlotCount(entry) >
               metalBindingLimit(metalEntryKind(entry))
             || backendBinding >
               metalBindingLimit(metalEntryKind(entry)) -
                 metalEntrySlotCount(entry))) {
          clearPipelineBindings(priv);
          return GPU_ERROR_UNSUPPORTED;
        }

        priv->backendBindings[groupIndex][mappedEntry] = backendBinding;
      }
    }
  }

  if (backend == GPU_BACKEND_DX12) {
    return compileDX12PipelineBindings(priv);
  }

  if (backend != GPU_BACKEND_METAL) {
    for (uint32_t mapGroup = 0;
         mapGroup < priv->bindGroupLayoutCount;
         mapGroup++) {
      mappedLayout = gpu_layoutPriv(priv->bindGroupLayouts[mapGroup]);

      for (uint32_t defaultEntry = 0; mappedLayout && defaultEntry < mappedLayout->count; defaultEntry++) {
        if (priv->backendBindings[mapGroup][defaultEntry] == UINT32_MAX) {
          priv->backendBindings[mapGroup][defaultEntry] =
            mappedLayout->entries[defaultEntry].binding;
        }
      }
    }
    return GPU_OK;
  }

  for (uint32_t kindIndex = 0; kindIndex < GPU_ARRAY_LEN(gpu_pipelineKinds); kindIndex++) {
    for (;;) {
      selectedGroup      = UINT32_MAX;
      selectedEntry      = UINT32_MAX;
      selectedBinding    = UINT32_MAX;
      selectedBackend    = 0u;
      selectedCount      = 0u;
      selectedVisibility = 0u;

      for (uint32_t candidateGroup = 0;
           candidateGroup < priv->bindGroupLayoutCount;
           candidateGroup++) {
        candidateLayout = gpu_layoutPriv(priv->bindGroupLayouts[candidateGroup]);

        for (uint32_t candidateIndex = 0; candidateLayout && candidateIndex < candidateLayout->count; candidateIndex++) {
          candidateEntry = &candidateLayout->entries[candidateIndex];

          if (metalSlotKind(metalEntryKind(candidateEntry)) !=
                gpu_pipelineKinds[kindIndex]
              || priv->backendBindings[candidateGroup][candidateIndex] != UINT32_MAX) {
            continue;
          }

          if (selectedGroup == UINT32_MAX
              || candidateGroup < selectedGroup
              || (candidateGroup == selectedGroup && candidateEntry->binding < selectedBinding)) {
            selectedGroup      = candidateGroup;
            selectedEntry      = candidateIndex;
            selectedBinding    = candidateEntry->binding;
            selectedVisibility = candidateEntry->visibility;
          }
        }
      }

      if (selectedGroup == UINT32_MAX) {
        break;
      }

      selectedCount = metalEntrySlotCount(&gpu_layoutPriv(priv->bindGroupLayouts[selectedGroup]) ->entries[selectedEntry]);

      while (pipelineRangeIsUsed(priv,
                                 gpu_pipelineKinds[kindIndex],
                                 selectedBackend,
                                 selectedCount,
                                 selectedVisibility)) {
        if (selectedBackend == UINT32_MAX - 1u) {
          clearPipelineBindings(priv);
          return GPU_ERROR_BACKEND_FAILURE;
        }

        selectedBackend++;
      }

      if (selectedBackend == UINT32_MAX) {
        clearPipelineBindings(priv);
        return GPU_ERROR_BACKEND_FAILURE;
      }

      {
        uint32_t limit;

        limit = metalBindingLimit(gpu_pipelineKinds[kindIndex]);

        if (selectedCount > limit || selectedBackend > limit - selectedCount) {
          clearPipelineBindings(priv);
          return GPU_ERROR_UNSUPPORTED;
        }
      }
      priv->backendBindings[selectedGroup][selectedEntry] = selectedBackend;
    }
  }

  if (!pipelineBindingsAreUnique(priv)) {
    clearPipelineBindings(priv);
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  return GPU_OK;
}

static int
libraryUsesWGSLStaticSamplers(const GPUShaderLibrary *library) {
  GPUApi *api;

  api = library ? deviceApi(library->_device) : NULL;

  return api && api->backend == GPU_BACKEND_WEBGPU;
}

static uint32_t
reflectionStaticSamplerCountForGroup(const GPUShaderLibrary *library,
                                     uint32_t                groupIndex) {
  const GPUShaderStaticSamplerInfo *samplers;
  uint32_t                          samplerCount;
  uint32_t                          count;
  uint32_t                          i;

  if (!libraryUsesWGSLStaticSamplers(library)) {
    return 0u;
  }

  samplers = getShaderLibraryStaticSamplers(library, &samplerCount);
  count    = 0u;

  for (i = 0u; samplers && i < samplerCount; i++) {
    if (samplers[i].wgslGroup == groupIndex
        && samplers[i].wgslBinding != UINT32_MAX) {
      count++;
    }
  }

  return count;
}

static uint32_t
gpu_reflectionLayoutCount(const GPUShaderReflection *reflection,
                          const GPUShaderLibrary    *library) {
  const GPUShaderStaticSamplerInfo *samplers;
  uint32_t                          samplerCount;
  uint32_t                          maxGroup;
  int                               hasGroup;
  uint32_t                          resourceIndex;
  uint32_t                          samplerIndex;

  if (!reflection
      || (reflection->resourceCount > 0u && !reflection->pResources)) {
    return 0u;
  }

  maxGroup = 0u;
  hasGroup = 0;

  for (resourceIndex = 0; resourceIndex < reflection->resourceCount; resourceIndex++) {
    if (!hasGroup || reflection->pResources[resourceIndex].groupIndex > maxGroup) {
      maxGroup = reflection->pResources[resourceIndex].groupIndex;
    }

    hasGroup = 1;
  }

  samplerCount = 0u;
  samplers = libraryUsesWGSLStaticSamplers(library)
               ? getShaderLibraryStaticSamplers(library, &samplerCount)
               : NULL;

  for (samplerIndex = 0u; samplers && samplerIndex < samplerCount; samplerIndex++) {
    if (samplers[samplerIndex].wgslGroup == UINT32_MAX
        || samplers[samplerIndex].wgslBinding == UINT32_MAX) {
      continue;
    }

    if (!hasGroup || samplers[samplerIndex].wgslGroup > maxGroup) {
      maxGroup = samplers[samplerIndex].wgslGroup;
    }

    hasGroup = 1;
  }

  return hasGroup ? maxGroup + 1u : 0u;
}

static uint32_t
reflectionResourceCountForGroup(const GPUShaderReflection *reflection,
                                uint32_t                   groupIndex) {
  uint32_t count;
  uint32_t i;

  if (!reflection || !reflection->pResources) {
    return 0u;
  }

  count = 0u;

  for (i = 0; i < reflection->resourceCount; i++) {
    if (reflection->pResources[i].groupIndex == groupIndex) {
      count++;
    }
  }

  return count;
}

static uint32_t
reflectionSyntheticBindingBase(const GPUShaderReflection *reflection,
                               uint32_t                   groupIndex) {
  const GPUShaderResourceReflection *resource;
  uint32_t                           base;
  uint32_t                           i;

  base = 0u;

  for (i = 0u; reflection && i < reflection->resourceCount; i++) {
    resource = &reflection->pResources[i];

    if (resource->groupIndex == groupIndex && resource->binding >= base) {
      if (resource->binding == UINT32_MAX)
        return UINT32_MAX;
      base = resource->binding + 1u;
    }
  }

  return base;
}

/* a sampler that filters: a linear filter or anisotropy */

static bool
samplerDescFilters(const GPUSamplerDesc *desc) {
  return desc->minFilter == GPU_FILTER_LINEAR || desc->magFilter == GPU_FILTER_LINEAR
         || desc->mipFilter == GPU_MIP_FILTER_LINEAR || desc->maxAnisotropy > 1u;
}

static GPUResult
createLayoutForReflectionGroup(GPUDevice                 *device,
                               const GPUShaderLibrary    *library,
                               const GPUShaderReflection *reflection,
                               uint32_t                   groupIndex,
                               GPUBindGroupLayout       **outLayout) {
  GPUBindGroupLayoutCreateInfo       info;
  GPUBindGroupLayoutEntry           *entries;
  const GPUShaderStaticSamplerInfo  *samplers;
  uint32_t                          *backendBindings;
  const GPUShaderResourceReflection *resource;
  uint32_t                           entryCount;
  uint32_t                           resourceCount;
  uint32_t                           samplerCount;
  uint32_t                           syntheticBinding;
  uint32_t                           cursor;
  GPUResult                          rc;
  uint32_t                           resourceIndex;
  uint32_t                           samplerIndex;

  if (!outLayout) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outLayout    = NULL;
  resourceCount = reflectionResourceCountForGroup(reflection, groupIndex);
  samplerCount  = 0u;
  samplers = libraryUsesWGSLStaticSamplers(library)
               ? getShaderLibraryStaticSamplers(library, &samplerCount)
               : NULL;
  entryCount = resourceCount +
               reflectionStaticSamplerCountForGroup(library, groupIndex);
  entries         = NULL;
  backendBindings = NULL;

  if (entryCount > 0u) {
    entries         = calloc(entryCount, sizeof(*entries));
    backendBindings = calloc(entryCount, sizeof(*backendBindings));

    if (!entries || !backendBindings) {
      free(entries);
      free(backendBindings);
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  cursor = 0u;

  for (resourceIndex = 0; reflection && resourceIndex < reflection->resourceCount; resourceIndex++) {
    resource = &reflection->pResources[resourceIndex];

    if (resource->groupIndex != groupIndex) {
      continue;
    }

    entries[cursor].binding     = resource->binding;
    entries[cursor].bindingType = resource->bindingType;

    switch (resource->bindingType) {
      case GPU_BINDING_UNIFORM_BUFFER:
      case GPU_BINDING_READ_ONLY_STORAGE_BUFFER:
      case GPU_BINDING_STORAGE_BUFFER:
        entries[cursor].buffer = resource->buffer;
        break;
      case GPU_BINDING_TEXEL_BUFFER:
        entries[cursor].texelBuffer = resource->texelBuffer;
        break;
      case GPU_BINDING_SAMPLED_TEXTURE:
        entries[cursor].sampledTexture = resource->sampledTexture;
        break;
      case GPU_BINDING_STORAGE_TEXTURE:
        entries[cursor].storageTexture = resource->storageTexture;
        break;
      case GPU_BINDING_SAMPLER:
        entries[cursor].sampler = resource->sampler;
        break;
      default:
        break;
    }

    entries[cursor].visibility       = resource->visibility;
    entries[cursor].arrayCount       = resource->arrayCount ? resource->arrayCount : 1u;
    entries[cursor].hasDynamicOffset = resource->hasDynamicOffset;
    backendBindings[cursor]          = resource->binding;
    getShaderResourceBackendBinding(library, resource, &backendBindings[cursor]);
    cursor++;
  }

  syntheticBinding = reflectionSyntheticBindingBase(reflection, groupIndex);

  for (samplerIndex = 0u; samplers && samplerIndex < samplerCount; samplerIndex++) {
    if (samplers[samplerIndex].wgslGroup != groupIndex
        || samplers[samplerIndex].wgslBinding == UINT32_MAX) {
      continue;
    }

    if (cursor >= entryCount || syntheticBinding == UINT32_MAX
        || !staticSamplerToSamplerDesc(&samplers[samplerIndex].desc, &entries[cursor].immutableSamplerDesc)) {
      free(entries);
      free(backendBindings);
      return GPU_ERROR_UNSUPPORTED;
    }

    entries[cursor].binding     = syntheticBinding++;
    entries[cursor].bindingType = GPU_BINDING_SAMPLER;
    /* a static sampler that filters nowhere binds as non-filtering: it may then
       sample depth, integer and unfilterable textures too */
    entries[cursor].sampler.type     = samplers[samplerIndex].desc.hasCompare
                                         ? GPU_SAMPLER_BINDING_COMPARISON
                                         : samplerDescFilters(&entries[cursor].immutableSamplerDesc)
                                             ? GPU_SAMPLER_BINDING_FILTERING
                                             : GPU_SAMPLER_BINDING_NON_FILTERING;
    entries[cursor].visibility       = samplers[samplerIndex].visibility;
    entries[cursor].arrayCount       = 1u;
    entries[cursor].immutableSampler = true;
    backendBindings[cursor]          = samplers[samplerIndex].wgslBinding;
    cursor++;
  }

  if (cursor != entryCount) {
    free(entries);
    free(backendBindings);
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  memset(&info, 0, sizeof(info));
  info.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.entryCount       = entryCount;
  info.pEntries         = entries;
  rc = gpu_createBindGroupLayout(device,
                                 &info,
                                 backendBindings,
                                 outLayout);
  free(entries);
  free(backendBindings);
  return rc;
}

static int
layoutResourceTypeMatches(const GPUBindGroupLayoutEntry     *entry,
                          const GPUShaderResourceReflection *resource) {
  if (!entry || !resource || entry->bindingType != resource->bindingType) {
    return 0;
  }

  switch (entry->bindingType) {
    case GPU_BINDING_UNIFORM_BUFFER:
    case GPU_BINDING_READ_ONLY_STORAGE_BUFFER:
    case GPU_BINDING_STORAGE_BUFFER:
      return entry->buffer.minBindingSize ==
               resource->buffer.minBindingSize
             && entry->buffer.strideBytes == resource->buffer.strideBytes
             && entry->buffer.byteAddress == resource->buffer.byteAddress
             /* a layout without the shader's view runs it with buffer reads (shaderLibraryForLayout) */
             && (entry->buffer.texelView == resource->buffer.texelView
                 || entry->buffer.texelView == GPU_FORMAT_UNDEFINED);
    case GPU_BINDING_SAMPLED_TEXTURE:
      return entry->sampledTexture.viewType ==
               resource->sampledTexture.viewType
             && entry->sampledTexture.sampleType ==
               resource->sampledTexture.sampleType
             && entry->sampledTexture.multisampled ==
               resource->sampledTexture.multisampled;
    case GPU_BINDING_STORAGE_TEXTURE:
      return entry->storageTexture.viewType ==
               resource->storageTexture.viewType
             && entry->storageTexture.format == resource->storageTexture.format
             && entry->storageTexture.access == resource->storageTexture.access;
    case GPU_BINDING_SAMPLER:
      return entry->sampler.type == resource->sampler.type;
    case GPU_BINDING_TEXEL_BUFFER:
      /* a layout may name the format a shader leaves open, not another one */
      return entry->texelBuffer.sampleType == resource->texelBuffer.sampleType
             && (resource->texelBuffer.format == GPU_FORMAT_UNDEFINED
                 || entry->texelBuffer.format == resource->texelBuffer.format);
    default:
      return 1;
  }
}

static int
layoutMatchesReflectionResource(const GPUBindGroupLayoutEntry     *entry,
                                const GPUShaderResourceReflection *resource) {
  uint32_t resourceArrayCount;

  if (!entry || !resource) {
    return 0;
  }

  resourceArrayCount = resource->arrayCount ? resource->arrayCount : 1u;

  return entry->binding == resource->binding
         && layoutResourceTypeMatches(entry, resource)
         && entry->visibility == resource->visibility
         && entry->arrayCount == resourceArrayCount
         && entry->hasDynamicOffset == resource->hasDynamicOffset;
}

static int
layoutContainsStageReflectionResource(const GPUBindGroupLayoutPriv      *priv,
                                      const GPUShaderResourceReflection *resource,
                                      GPUShaderStageFlags                stages,
                                      uint32_t                          *outEntryIndex) {
  const GPUBindGroupLayoutEntry *entry;
  uint32_t                       resourceArrayCount;
  GPUShaderStageFlags            requiredVisibility;
  uint32_t                       i;

  if (outEntryIndex) {
    *outEntryIndex = UINT32_MAX;
  }

  if (!priv || !resource) {
    return 0;
  }

  requiredVisibility = resource->visibility & stages;

  if (requiredVisibility == 0u) {
    return 1;
  }

  resourceArrayCount = resource->arrayCount ? resource->arrayCount : 1u;

  for (i = 0u; i < priv->count; i++) {
    entry = &priv->entries[i];

    if (entry->binding == resource->binding
        && !layoutIsStateEntry(priv, i)
        && layoutResourceTypeMatches(entry, resource)
        && (entry->visibility & requiredVisibility) == requiredVisibility
        && entry->arrayCount == resourceArrayCount
        && entry->hasDynamicOffset == resource->hasDynamicOffset) {
      if (outEntryIndex) {
        *outEntryIndex = i;
      }
      return 1;
    }
  }

  return 0;
}

static int
samplerDescsEqual(const GPUSamplerDesc *a, const GPUSamplerDesc *b) {
  return a && b
         && a->minFilter == b->minFilter
         && a->magFilter == b->magFilter
         && a->mipFilter == b->mipFilter
         && a->addressU == b->addressU
         && a->addressV == b->addressV
         && a->addressW == b->addressW
         && a->compare == b->compare
         && a->maxAnisotropy == b->maxAnisotropy
         && a->compareEnable == b->compareEnable;
}

static int
layoutMatchesReflectionGroup(GPUBindGroupLayout        *layout,
                             const GPUShaderLibrary    *library,
                             const GPUShaderReflection *reflection,
                             uint32_t                   groupIndex) {
  GPUBindGroupLayoutPriv            *priv;
  const GPUShaderStaticSamplerInfo  *samplers;
  const GPUShaderResourceReflection *resource;
  const GPUBindGroupLayoutEntry     *entry;
  uint64_t                           matchedMask;
  uint64_t                           resourceBit;
  uint64_t                           samplerBit;
  uint32_t                           expectedCount;
  uint32_t                           samplerCount;
  uint32_t                           syntheticBinding;
  int                                resourceFound;
  int                                samplerFound;

  priv = gpu_layoutPriv(layout);
  expectedCount = reflectionResourceCountForGroup(reflection, groupIndex) +
                  reflectionStaticSamplerCountForGroup(library,
                                                       groupIndex);

  /* the sampler states follow from the samplers, matched below */
  if (!priv || priv->count - priv->samplerStateCount != expectedCount
      || expectedCount > sizeof(matchedMask) * CHAR_BIT) {
    return 0;
  }

  if (expectedCount == 0u) {
    return 1;
  }

  matchedMask = 0u;

  for (uint32_t resourceIndex = 0u; resourceIndex < reflection->resourceCount; resourceIndex++) {
    resource = &reflection->pResources[resourceIndex];

    if (resource->groupIndex != groupIndex) {
      continue;
    }

    resourceFound = 0;

    for (uint32_t resourceEntry = 0u; resourceEntry < priv->count; resourceEntry++) {
      resourceBit = UINT64_C(1) << resourceEntry;

      /* a sampler whose state the shaders read: marked so */
      if ((matchedMask & resourceBit) == 0u && !layoutIsStateEntry(priv, resourceEntry)
          && layoutMatchesReflectionResource(&priv->entries[resourceEntry], resource)
          && (resource->bindingType != GPU_BINDING_SAMPLER || !resource->sampler.integerSamples
              || layoutHasSamplerState(priv, resourceEntry))) {
        matchedMask |= resourceBit;
        resourceFound = 1;
        break;
      }
    }

    if (!resourceFound) {
      return 0;
    }
  }

  samplerCount = 0u;
  samplers = libraryUsesWGSLStaticSamplers(library)
               ? getShaderLibraryStaticSamplers(library, &samplerCount)
               : NULL;
  syntheticBinding = reflectionSyntheticBindingBase(reflection, groupIndex);

  for (uint32_t samplerIndex = 0u; samplers && samplerIndex < samplerCount; samplerIndex++) {
    GPUSamplerDesc                     expectedDesc;

    if (samplers[samplerIndex].wgslGroup != groupIndex
        || samplers[samplerIndex].wgslBinding == UINT32_MAX) {
      continue;
    }

    if (syntheticBinding == UINT32_MAX
        || !staticSamplerToSamplerDesc(&samplers[samplerIndex].desc, &expectedDesc)) {
      return 0;
    }

    samplerFound = 0;

    for (uint32_t samplerEntry = 0u; samplerEntry < priv->count; samplerEntry++) {
      entry      = &priv->entries[samplerEntry];
      samplerBit = UINT64_C(1) << samplerEntry;

      if ((matchedMask & samplerBit) == 0u
          && entry->binding == syntheticBinding
          && entry->bindingType == GPU_BINDING_SAMPLER
          && entry->arrayCount == 1u && entry->immutableSampler
          && (entry->visibility & samplers[samplerIndex].visibility) ==
            samplers[samplerIndex].visibility
          && samplerDescsEqual(&entry->immutableSamplerDesc,
                               &expectedDesc)
          && priv->backendBindings
          && priv->backendBindings[samplerEntry] == samplers[samplerIndex].wgslBinding) {
        matchedMask |= samplerBit;
        samplerFound        = 1;
        break;
      }
    }

    if (!samplerFound) return 0;
    syntheticBinding++;
  }

  return 1;
}

static int
pipelineLayoutMatchesShaderResources(GPUPipelineLayout         *pipelineLayout,
                                     const GPUShaderLibrary    *library,
                                     const GPUShaderReflection *reflection,
                                     GPUShaderStageFlags        stages,
                                     const GPUShaderEntrySet   *entries, /* NULL: every entry */
                                     uint32_t                  *outRequiredGroupMask) {
  uint32_t                           samplerOrdinals[GPU_ENCODER_MAX_BIND_GROUPS] = {0};
  GPUPipelineLayoutPriv             *pipelinePriv;
  const GPUShaderReflection         *fullReflection;
  const GPUShaderStaticSamplerInfo  *samplers;
  const GPUShaderResourceReflection *countResource;
  const GPUShaderResourceReflection *resource;
  GPUBindGroupLayoutPriv            *resourceLayout;
  const GPUShaderStaticSamplerInfo  *sampler;
  GPUBindGroupLayoutPriv            *samplerLayout;
  const GPUBindGroupLayoutEntry     *entry;
  uint32_t                           requiredGroupMask;
  uint32_t                           requiredCount;
  uint32_t                           samplerCount;
  uint32_t                           logicalBinding;
  uint32_t                           groupIndex;
  int                                found;

  if (outRequiredGroupMask) {
    *outRequiredGroupMask = 0u;
  }

  pipelinePriv   = gpu_pipelineLayoutPriv(pipelineLayout);
  fullReflection = shaderReflectionView(library);

  if (!pipelinePriv) {
    return 0;
  }

  if (!reflection
      || (reflection->resourceCount > 0u && !reflection->pResources)) {
    return 0;
  }

  requiredGroupMask = 0u;
  requiredCount     = 0u;

  for (uint32_t resourceIndex = 0u; resourceIndex < reflection->resourceCount; resourceIndex++) {
    countResource = &reflection->pResources[resourceIndex];

    if ((countResource->visibility & stages) != 0u
        && countResource->groupIndex >= requiredCount) {
      requiredCount = countResource->groupIndex + 1u;
    }
  }

  if (pipelinePriv->bindGroupLayoutCount < requiredCount) {
    return 0;
  }

  for (uint32_t matchIndex = 0u; matchIndex < reflection->resourceCount; matchIndex++) {
    uint32_t backendBinding;
    uint32_t entryIndex;

    resource = &reflection->pResources[matchIndex];

    if ((resource->visibility & stages) == 0u) {
      continue;
    }

    if (resource->groupIndex >= pipelinePriv->bindGroupLayoutCount) {
      return 0;
    }

    resourceLayout = gpu_layoutPriv(pipelinePriv->bindGroupLayouts[resource->groupIndex]);

    if (!layoutContainsStageReflectionResource(resourceLayout,
                                               resource,
                                               stages,
                                               &entryIndex)) {
      return 0;
    }

    backendBinding = resource->binding;

    if (!getShaderResourceBackendBinding(library,
                                         resource,
                                         &backendBinding)
        || !pipelinePriv->backendBindings
        || !pipelinePriv->backendBindings[resource->groupIndex]
        || pipelinePriv->backendBindings[resource->groupIndex][entryIndex] !=
          backendBinding) {
      return 0;
    }

    /* a sampler whose state these entries read: marked so, its words where the shaders read them, its group's states
       bound where they read them */
    if (getShaderResourceSamplerState(library, resource, entries)) {
      uint32_t states = resourceLayout->count - 1u;
      uint32_t word;

      if (!layoutHasSamplerState(resourceLayout, entryIndex) || !getShaderResourceStateWord(library, resource, &word)
          || resourceLayout->stateWords[entryIndex] != word
          || (resourceLayout->entries[states].visibility & resource->visibility & stages)
               != (resource->visibility & stages)
          || pipelinePriv->backendBindings[resource->groupIndex][states] != USL_SAMPLER_STATE_BINDING_BASE)
        return 0;
    }

    requiredGroupMask |= 1u << resource->groupIndex;
  }

  samplerCount = 0u;
  samplers = libraryUsesWGSLStaticSamplers(library)
               ? getShaderLibraryStaticSamplers(library, &samplerCount)
               : NULL;

  for (uint32_t samplerIndex = 0u; samplers && samplerIndex < samplerCount; samplerIndex++) {
    GPUSamplerDesc expectedDesc;

    sampler = &samplers[samplerIndex];

    groupIndex = sampler->wgslGroup;

    if (groupIndex == UINT32_MAX || sampler->wgslBinding == UINT32_MAX) {
      continue;
    }

    if (groupIndex >= GPU_ENCODER_MAX_BIND_GROUPS) {
      return 0;
    }

    logicalBinding = reflectionSyntheticBindingBase(fullReflection,
                                                    groupIndex);

    if (logicalBinding == UINT32_MAX
        || samplerOrdinals[groupIndex] > UINT32_MAX - logicalBinding) {
      return 0;
    }

    logicalBinding += samplerOrdinals[groupIndex]++;

    if ((sampler->visibility & stages) == 0u
        || !shaderEntrySetMeets(library, &sampler->entries, entries)) {
      continue;
    }

    if (groupIndex >= pipelinePriv->bindGroupLayoutCount
        || !staticSamplerToSamplerDesc(&sampler->desc, &expectedDesc)) {
      return 0;
    }

    samplerLayout = gpu_layoutPriv(pipelinePriv->bindGroupLayouts[groupIndex]);
    found         = 0;

    for (uint32_t j = 0u; samplerLayout && j < samplerLayout->count; j++) {
      entry = &samplerLayout->entries[j];

      if (entry->binding == logicalBinding && entry->immutableSampler
          && entry->bindingType == GPU_BINDING_SAMPLER
          && entry->arrayCount == 1u
          && (entry->visibility & sampler->visibility) == sampler->visibility
          && samplerDescsEqual(&entry->immutableSamplerDesc,
                               &expectedDesc)
          && pipelinePriv->backendBindings
          && pipelinePriv->backendBindings[groupIndex]
          && pipelinePriv->backendBindings[groupIndex][j] ==
            sampler->wgslBinding) {
        found = 1;
        break;
      }
    }

    if (!found)
      return 0;
    if (groupIndex >= requiredCount)
      requiredCount = groupIndex + 1u;
  }

  if (outRequiredGroupMask) {
    *outRequiredGroupMask = requiredGroupMask;
  }

  return 1;
}

static GPUBindGroupBindingPriv*
bindingForEntry(GPUBindGroup            *group,
                const GPUBindGroupEntry *entry,
                GPUBindGroupLayoutPriv **outLayout,
                uint32_t                *outLayoutEntryIndex) {
  GPUBindGroupPriv       *priv;
  GPUBindGroupLayoutPriv *layout;
  uint32_t                i;
  uint32_t                index;

  priv   = gpu_groupPriv(group);
  layout = gpu_layoutPriv(priv ? priv->layout : NULL);

  if (!priv || !layout || !entry) {
    return NULL;
  }

  for (i = 0u; i < layout->count; i++) {
    uint32_t base;

    if (!bindGroupEntryMatchesLayout(&layout->entries[i], entry)
        || !bindGroupRuntimeBase(layout, i, &base)
        || entry->arrayIndex > UINT32_MAX - base) {
      continue;
    }

    index = base + entry->arrayIndex;

    if (index >= priv->count
        || priv->bindings[index].layoutEntryIndex != i) {
      return NULL;
    }

    if (outLayout) {
      *outLayout = layout;
    }

    if (outLayoutEntryIndex) {
      *outLayoutEntryIndex = i;
    }
    return &priv->bindings[index];
  }

  return NULL;
}

static void
clearBindGroupUpdateScratch(GPUBindGroup            *group,
                            uint32_t                 entryCount,
                            const GPUBindGroupEntry *entries) {
  GPUBindGroupPriv        *priv;
  GPUBindGroupBindingPriv *binding;
  size_t                   index;
  uint32_t                 i;

  priv = gpu_groupPriv(group);

  if (!priv || !priv->updateScratch || !entries) {
    return;
  }

  for (i = 0u; i < entryCount; i++) {
    binding = bindingForEntry(group, &entries[i], NULL, NULL);

    if (!binding) {
      continue;
    }

    index = (size_t)(binding - priv->bindings);
    priv->updateScratch[index >> 6u] &= ~(1ull << (index & 63u));
  }
}

static GPUResult
validateBindGroupUpdateEntries(GPUBindGroup            *group,
                               uint32_t                 entryCount,
                               const GPUBindGroupEntry *entries) {
  GPUBindGroupPriv        *priv;
  GPUBindGroupBindingPriv *binding;
  uint64_t                 bit;
  size_t                   index;
  uint32_t                 markedCount;
  uint32_t                 i;

  priv = gpu_groupPriv(group);

  if (!priv || entryCount > priv->count
      || (entryCount > 0u && (!entries || !priv->updateScratch))) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  markedCount = 0u;

  for (i = 0u; i < entryCount; i++) {
    GPUBindGroupLayoutPriv *layout;
    uint32_t                layoutEntryIndex;

    binding = bindingForEntry(group,
                              &entries[i],
                              &layout,
                              &layoutEntryIndex);

    /* a sampler's state is the bind group's own: it follows its sampler */
    if (!binding || !layout || layoutEntryIndex >= layout->count
        || layoutIsStateEntry(layout, layoutEntryIndex)
        || !bindGroupEntryMatchesDevice(group->_device,
                                        &layout->entries[layoutEntryIndex],
                                        &entries[i])) {
      goto invalid;
    }

    index = (size_t)(binding - priv->bindings);
    bit   = 1ull << (index & 63u);

    if ((priv->updateScratch[index >> 6u] & bit) != 0u) {
      goto invalid;
    }

    priv->updateScratch[index >> 6u] |= bit;
    markedCount++;
  }

  clearBindGroupUpdateScratch(group, markedCount, entries);
  return GPU_OK;

invalid:
  clearBindGroupUpdateScratch(group, markedCount, entries);
  return GPU_ERROR_INVALID_ARGUMENT;
}

static void
bindRenderBinding(void *ctx, const GPUBindGroupBindingView *binding) {
  BindRenderContext    *bindCtx;
  GPURCEApi            *api;
  uint32_t              index;

  if (!ctx || !binding) {
    return;
  }

  bindCtx = ctx;
  api     = bindCtx->api;
  index   = binding->binding + binding->arrayIndex;

  if ((binding->visibility & GPU_SHADER_STAGE_VERTEX_BIT) != 0) {
    if (binding->kind == GPUBindKindBuffer && binding->buffer
        && api->vertexBuffer) {
      api->vertexBuffer(bindCtx->pass,
                        binding->buffer,
                        binding->offset,
                        index);
    } else if (binding->kind == GPUBindKindTexture && binding->textureView
               && api->setVertexTexture) {
      api->setVertexTexture(bindCtx->pass, binding->textureView, index);
    } else if (binding->kind == GPUBindKindSampler && binding->sampler
               && api->setVertexSampler) {
      api->setVertexSampler(bindCtx->pass, binding->sampler, index);
    } else if (binding->kind == GPUBindKindAccelerationStructure
               && binding->accelerationStructure
               && api->setVertexAccelerationStructure) {
      api->setVertexAccelerationStructure(bindCtx->pass,
                                          binding->accelerationStructure,
                                          index);
    }
  }

  if ((binding->visibility & GPU_SHADER_STAGE_FRAGMENT_BIT) != 0) {
    if (binding->kind == GPUBindKindBuffer && binding->buffer
        && api->fragmentBuffer) {
      api->fragmentBuffer(bindCtx->pass,
                          binding->buffer,
                          binding->offset,
                          index);
    } else if (binding->kind == GPUBindKindTexture && binding->textureView
               && api->setFragmentTexture) {
      api->setFragmentTexture(bindCtx->pass, binding->textureView, index);
    } else if (binding->kind == GPUBindKindSampler && binding->sampler
               && api->setFragmentSampler) {
      api->setFragmentSampler(bindCtx->pass, binding->sampler, index);
    } else if (binding->kind == GPUBindKindAccelerationStructure
               && binding->accelerationStructure
               && api->setFragmentAccelerationStructure) {
      api->setFragmentAccelerationStructure(bindCtx->pass,
                                            binding->accelerationStructure,
                                            index);
    }
  }

  if ((binding->visibility & GPU_SHADER_STAGE_TASK_BIT) != 0) {
    if (binding->kind == GPUBindKindBuffer && binding->buffer
        && api->taskBuffer) {
      api->taskBuffer(bindCtx->pass, binding->buffer, binding->offset, index);
    } else if (binding->kind == GPUBindKindTexture && binding->textureView
               && api->setTaskTexture) {
      api->setTaskTexture(bindCtx->pass, binding->textureView, index);
    } else if (binding->kind == GPUBindKindSampler && binding->sampler
               && api->setTaskSampler) {
      api->setTaskSampler(bindCtx->pass, binding->sampler, index);
    }
  }

  if ((binding->visibility & GPU_SHADER_STAGE_MESH_BIT) != 0) {
    if (binding->kind == GPUBindKindBuffer && binding->buffer
        && api->meshBuffer) {
      api->meshBuffer(bindCtx->pass, binding->buffer, binding->offset, index);
    } else if (binding->kind == GPUBindKindTexture && binding->textureView
               && api->setMeshTexture) {
      api->setMeshTexture(bindCtx->pass, binding->textureView, index);
    } else if (binding->kind == GPUBindKindSampler && binding->sampler
               && api->setMeshSampler) {
      api->setMeshSampler(bindCtx->pass, binding->sampler, index);
    }
  }
}

static GPU_INLINE int
bindGroupEachStatic(GPUPipelineLayoutPriv  *pipeline,
                    uint32_t                groupIndex,
                    GPUBindGroupPriv       *priv,
                    GPUBindGroupLayoutPriv *layout,
                    GPUBindGroupBindingFn   fn,
                    void                   *ctx) {
  const GPUBindGroupLayoutEntry *layoutEntry;
  const GPUBindGroupBindingPriv *binding;
  uint32_t                       i;

  for (i = 0u; i < priv->count; i++) {
    GPUBindGroupBindingView view = {0};

    binding     = &priv->bindings[i];
    layoutEntry = &layout->entries[binding->layoutEntryIndex];

    switch (binding->kind) {
      case GPUBindKindBuffer:
        view.buffer = binding->buffer;
        view.offset      = binding->offset;
        view.size        = binding->size;
        view.texelFormat = binding->texelFormat;
        break;
      case GPUBindKindTexture:
        view.textureView = binding->textureView;
        break;
      case GPUBindKindSampler:
        view.sampler = binding->sampler;
        break;
      case GPUBindKindSamplerFeedback:
        view.samplerFeedback = binding->samplerFeedback;
        break;
      case GPUBindKindAccelerationStructure:
        view.accelerationStructure = binding->accelerationStructure;
        break;
      default:
        return 0;
    }

    view.bufferLayout = layoutEntry->buffer;
    view.visibility   = layoutEntry->visibility;
    view.bindingType  = layoutEntry->bindingType;

    view.storageTextureAccess =
      layoutEntry->bindingType == GPU_BINDING_STORAGE_TEXTURE
        ? layoutEntry->storageTexture.access
        : GPU_STORAGE_TEXTURE_ACCESS_WRITE_ONLY;

    view.binding          = pipeline->backendBindings[groupIndex]
                                                     [binding->layoutEntryIndex];
    view.arrayIndex       = binding->arrayIndex;
    view.arrayCount       = layoutEntry->arrayCount;
    view.layoutEntryIndex = binding->layoutEntryIndex;
    view.kindIndex        = binding->kindIndex;
    view.kind             = binding->kind;
    view.hasDynamicOffset = false;

    if (!bindingViewResolve(&view)) {
      return 0;
    }

    fn(ctx, &view);
  }

  return 1;
}

static GPU_INLINE void
commitRenderGroup(GPURenderPassEncoder *pass,
                  uint32_t              groupIndex,
                  GPUBindGroup         *group,
                  uint32_t              dynamicOffsetCount,
                  const uint32_t       *pDynamicOffsets) {
  if (pass->_boundGroups[groupIndex] != group) {
    pass->_boundGroupLayouts[groupIndex] = bindGroupGetLayout(group);
  }

  pass->_boundGroups[groupIndex] = group;
  storeBindGroupShadow(&pass->_boundDynamicOffsetCounts[groupIndex],
                       pass->_boundDynamicOffsets[groupIndex],
                       dynamicOffsetCount,
                       pDynamicOffsets);
  frameStatsRecordBindEmission(pass->_stats);
}

static GPU_NOINLINE void
bindRenderGroupSlow(GPURenderPassEncoder *pass,
                    uint32_t              groupIndex,
                    GPUBindGroup         *group,
                    uint32_t              dynamicOffsetCount,
                    const uint32_t       *pDynamicOffsets) {
  BindRenderContext    ctx;
  GPUBindRenderGroupFn bindRenderGroup;
  GPUApi              *api;
  bool                 bound;

#if GPU_BUILD_WITH_VALIDATION
  if (!gpu_pipelineLayoutAcceptsBindGroup(pass->_pipelineLayout,
                                          groupIndex,
                                          group)) {
    return;
  }
#endif

  frameStatsRecordBindRequest(pass->_stats);

  bindRenderGroup = pass->_bindRenderGroup;
  api             = NULL;

  if (!bindRenderGroup) {
    api = pass->_api;

    if (!api) {
      api = deviceApi(bindGroupGetDevice(group));
    }

    bindRenderGroup = api ? api->descriptor.bindRenderGroup : NULL;
  }

  if (!bindRenderGroup) {
    if (!api) {
      return;
    }

    ctx.pass = pass;
    ctx.api  = &api->rce;
    bound = forEachBindGroupBindingWithDynamicOffsets(pass->_pipelineLayout,
                                                      groupIndex,
                                                      group,
                                                      dynamicOffsetCount,
                                                      pDynamicOffsets,
                                                      bindRenderBinding,
                                                      &ctx);
  } else {
#if GPU_BUILD_WITH_VALIDATION
    if (!validateBindGroupDynamicOffsets(pass->_pipelineLayout,
                                         groupIndex,
                                         group,
                                         dynamicOffsetCount,
                                         pDynamicOffsets)) {
      return;
    }
#endif
    bound = bindRenderGroup(pass,
                            pass->_pipelineLayout,
                            groupIndex,
                            group,
                            dynamicOffsetCount,
                            pDynamicOffsets);
  }

  if (bound) {
    commitRenderGroup(pass,
                      groupIndex,
                      group,
                      dynamicOffsetCount,
                      pDynamicOffsets);
  }
}

static GPU_NOINLINE void
bindRenderGroupStatic(GPURenderPassEncoder *pass,
                      uint32_t              groupIndex,
                      GPUBindGroup         *group) {
#if !GPU_BUILD_WITH_VALIDATION
  GPUBindRenderGroupFn bindRenderGroup;
  bool                 bound;
#endif

  if (pass->_boundGroups[groupIndex] == group
      && pass->_boundDynamicOffsetCounts[groupIndex] == 0u) {
    frameStatsRecordBindRequest(pass->_stats);
    return;
  }

#if !GPU_BUILD_WITH_VALIDATION
  bindRenderGroup = pass->_bindRenderGroup;

  if (bindRenderGroup) {
    frameStatsRecordBindRequest(pass->_stats);
    bound = bindRenderGroup(pass,
                            pass->_pipelineLayout,
                            groupIndex,
                            group,
                            0u,
                            NULL);

    if (bound) {
      commitRenderGroup(pass, groupIndex, group, 0u, NULL);
    }
    return;
  }
#endif

  bindRenderGroupSlow(pass, groupIndex, group, 0u, NULL);
}

static GPU_NOINLINE void
bindRenderGroupDynamicOne(GPURenderPassEncoder *pass,
                          uint32_t              groupIndex,
                          GPUBindGroup         *group,
                          const uint32_t       *pDynamicOffset) {
#if !GPU_BUILD_WITH_VALIDATION
  GPUBindRenderGroupFn bindRenderGroup;
  bool                 bound;
#endif

  if (pass->_boundGroups[groupIndex] == group
      && pass->_boundDynamicOffsetCounts[groupIndex] == 1u
      && pass->_boundDynamicOffsets[groupIndex][0] == *pDynamicOffset) {
    frameStatsRecordBindRequest(pass->_stats);
    return;
  }

#if !GPU_BUILD_WITH_VALIDATION
  bindRenderGroup = pass->_bindRenderGroup;

  if (bindRenderGroup) {
    frameStatsRecordBindRequest(pass->_stats);
    bound = bindRenderGroup(pass,
                            pass->_pipelineLayout,
                            groupIndex,
                            group,
                            1u,
                            pDynamicOffset);

    if (bound) {
      if (pass->_boundGroups[groupIndex] != group) {
        pass->_boundGroupLayouts[groupIndex] = bindGroupGetLayout(group);
      }

      pass->_boundGroups[groupIndex]              = group;
      pass->_boundDynamicOffsetCounts[groupIndex] = 1u;
      pass->_boundDynamicOffsets[groupIndex][0]   = *pDynamicOffset;
      frameStatsRecordBindEmission(pass->_stats);
    }
    return;
  }
#endif

  bindRenderGroupSlow(pass, groupIndex, group, 1u, pDynamicOffset);
}

static GPU_NOINLINE void
bindRenderGroupDynamic(GPURenderPassEncoder *pass,
                       uint32_t              groupIndex,
                       GPUBindGroup         *group,
                       uint32_t              dynamicOffsetCount,
                       const uint32_t       *pDynamicOffsets) {
#if !GPU_BUILD_WITH_VALIDATION
  GPUBindRenderGroupFn bindRenderGroup;
  bool                 bound;
#endif

  if (bindGroupShadowMatches(pass->_boundGroups[groupIndex],
                             pass->_boundDynamicOffsetCounts[groupIndex],
                             pass->_boundDynamicOffsets[groupIndex],
                             group,
                             dynamicOffsetCount,
                             pDynamicOffsets)) {
    frameStatsRecordBindRequest(pass->_stats);
    return;
  }

#if !GPU_BUILD_WITH_VALIDATION
  bindRenderGroup = pass->_bindRenderGroup;

  if (bindRenderGroup
      && dynamicOffsetCount <= GPU_ENCODER_DYNAMIC_OFFSET_SHADOW_CAPACITY
      && pDynamicOffsets) {
    frameStatsRecordBindRequest(pass->_stats);
    bound = bindRenderGroup(pass,
                            pass->_pipelineLayout,
                            groupIndex,
                            group,
                            dynamicOffsetCount,
                            pDynamicOffsets);

    if (bound) {
      commitRenderGroup(pass,
                        groupIndex,
                        group,
                        dynamicOffsetCount,
                        pDynamicOffsets);
    }
    return;
  }
#endif

  bindRenderGroupSlow(pass,
                      groupIndex,
                      group,
                      dynamicOffsetCount,
                      pDynamicOffsets);
}

static GPU_INLINE int
bindGroupEachDynamic(GPUPipelineLayout    *pipelineLayout,
                     uint32_t              groupIndex,
                     GPUBindGroup         *group,
                     uint32_t              dynamicOffsetCount,
                     const uint32_t       *pDynamicOffsets,
                     GPUBindGroupBindingFn fn,
                     void                 *ctx) {
  GPUBindGroupPriv              *priv;
  GPUBindGroupLayoutPriv        *layout;
  GPUPipelineLayoutPriv         *pipeline;
  const GPUBindGroupLayoutEntry *layoutEntry;
  const GPUBindGroupBindingPriv *binding;
  uint32_t                       dynamicIndex;
  uint32_t                       i;
  uint32_t                       stride;

  if (!fn || !pipelineLayout || !group
      || (dynamicOffsetCount > 0u && !pDynamicOffsets)) {
    return 0;
  }

  priv     = gpu_groupPriv(group);
  layout   = gpu_layoutPriv(priv ? priv->layout : NULL);
  pipeline = gpu_pipelineLayoutPriv(pipelineLayout);

  if (!priv || !layout || !pipeline
      || groupIndex >= pipeline->bindGroupLayoutCount
      || pipeline->bindGroupLayouts[groupIndex] != priv->layout
      || (layout->count > 0u
       && (!pipeline->backendBindings || !pipeline->backendBindings[groupIndex]))
      || dynamicOffsetCount != priv->dynamicOffsetCount) {
    return 0;
  }

  if (dynamicOffsetCount == 0u) {
    return bindGroupEachStatic(pipeline,
                               groupIndex,
                               priv,
                               layout,
                               fn,
                               ctx);
  }

  dynamicIndex = 0u;

  for (i = 0u; i < priv->count; i++) {
    GPUBindGroupBindingView view;
    uint64_t                effectiveOffset;

    binding = &priv->bindings[i];

    if (binding->layoutEntryIndex >= layout->count) {
      return 0;
    }

    layoutEntry = &layout->entries[binding->layoutEntryIndex];
    effectiveOffset = binding->kind == GPUBindKindBuffer
                        ? binding->offset
                        : 0u;

    if (binding->dynamicOffsetIndex != UINT32_MAX) {
      stride = layoutEntry->buffer.strideBytes;

      if (binding->kind != GPUBindKindBuffer
          || binding->dynamicOffsetIndex >= dynamicOffsetCount
          || (stride != 0u
           && pDynamicOffsets[binding->dynamicOffsetIndex] % stride != 0u)
          || !u64Add(effectiveOffset,
                     pDynamicOffsets[binding->dynamicOffsetIndex],
                     &effectiveOffset)) {
        return 0;
      }

      dynamicIndex++;
    }

    if (binding->kind == GPUBindKindBuffer
        && ((!binding->buffer && !priv->bindless)
         || (binding->buffer
          && !bufferRangeValid(binding->buffer,
                               effectiveOffset,
                               binding->size)))) {
      return 0;
    }

    memset(&view, 0, sizeof(view));

    switch (binding->kind) {
      case GPUBindKindBuffer:
        view.buffer = binding->buffer;
        view.offset      = effectiveOffset;
        view.size        = binding->size;
        view.texelFormat = binding->texelFormat;
        break;
      case GPUBindKindTexture:
        view.textureView = binding->textureView;
        break;
      case GPUBindKindSampler:
        view.sampler = binding->sampler;
        break;
      case GPUBindKindSamplerFeedback:
        view.samplerFeedback = binding->samplerFeedback;
        break;
      case GPUBindKindAccelerationStructure:
        view.accelerationStructure = binding->accelerationStructure;
        break;
      default:
        return 0;
    }

    view.bufferLayout = layoutEntry->buffer;
    view.visibility   = layoutEntry->visibility;
    view.bindingType  = layoutEntry->bindingType;

    view.storageTextureAccess =
      layoutEntry->bindingType == GPU_BINDING_STORAGE_TEXTURE
        ? layoutEntry->storageTexture.access
        : GPU_STORAGE_TEXTURE_ACCESS_WRITE_ONLY;

    view.binding          = pipeline->backendBindings[groupIndex]
                                                     [binding->layoutEntryIndex];
    view.arrayIndex       = binding->arrayIndex;
    view.arrayCount       = layoutEntry->arrayCount;
    view.layoutEntryIndex = binding->layoutEntryIndex;
    view.kindIndex        = binding->kindIndex;
    view.kind             = binding->kind;
    view.hasDynamicOffset = layoutEntry->hasDynamicOffset;

    if (!bindingViewResolve(&view)) {
      return 0;
    }

    fn(ctx, &view);
  }

  return dynamicIndex == dynamicOffsetCount;
}

GPU_HIDE
GPUResult
initBindGroupCacheDevice(GPUDevice *device) {
  BindGroupCache    *cache;

  if (!device) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!(cache = calloc(1, sizeof(*cache)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }
#if defined(_WIN32) || defined(WIN32)
  InitializeCriticalSection(&cache->lock);
#else
  if (pthread_mutex_init(&cache->lock, NULL) != 0) {
    free(cache);
    return GPU_ERROR_BACKEND_FAILURE;
  }
#endif
  device->_bindGroupCache = cache;

  return GPU_OK;
}

GPU_HIDE
void
destroyBindGroupCacheDevice(GPUDevice *device) {
  BindGroupCache    *cache;

  if (!(cache = bindGroupCache(device))) {
    return;
  }

  /* states groups left undestroyed held: the device's still */
  for (uint32_t i = 0u; i < cache->stateCount; i++) {
    GPUDestroyBuffer(cache->states[i].buffer);
    free(cache->states[i].words);
  }

  free(cache->states);
#if defined(_WIN32) || defined(WIN32)
  DeleteCriticalSection(&cache->lock);
#else
  pthread_mutex_destroy(&cache->lock);
#endif
  free(cache);
  device->_bindGroupCache = NULL;
}

GPU_HIDE
void
getPipelineLayoutPushConstants(GPUPipelineLayout   *layout,
                               uint32_t            *outSizeBytes,
                               GPUShaderStageFlags *outStages) {
  GPUPipelineLayoutPriv *priv;

  priv = gpu_pipelineLayoutPriv(layout);

  if (outSizeBytes) {
    *outSizeBytes = priv ? priv->pushConstantSizeBytes : 0u;
  }

  if (outStages) {
    *outStages = priv ? priv->pushConstantStages : 0u;
  }
}

GPU_HIDE
GPUBindGroupLayout *const *
getPipelineLayoutGroups(GPUPipelineLayout *layout, uint32_t *outCount) {
  GPUPipelineLayoutPriv *priv;

  priv = gpu_pipelineLayoutPriv(layout);

  if (outCount) {
    *outCount = priv ? priv->bindGroupLayoutCount : 0u;
  }

  return priv ? priv->bindGroupLayouts : NULL;
}

/* metal: a read-write image whose texture slot was counted here is USL's
 * buffer at USL_IMAGE_BUFFER_METAL_SLOT minus that slot (reflected layouts
 * already carry it). */

static void
mapImageBufferSlots(GPUPipelineLayoutPriv *priv, const GPUDevice *device) {
  const GPUBindGroupLayoutEntry *entry;
  GPUBindGroupLayoutPriv        *layout;
  uint32_t                      *slot;
  uint32_t                       group;
  uint32_t                       i;

  for (group = 0u; group < priv->bindGroupLayoutCount; group++) {
    layout = gpu_layoutPriv(priv->bindGroupLayouts[group]);

    if (!layout || layout->hasBackendBindings || !priv->backendBindings[group])
      continue;

    for (i = 0u; i < layout->count; i++) {
      entry = &layout->entries[i];
      slot  = &priv->backendBindings[group][i];

      if (entry->bindingType == GPU_BINDING_STORAGE_TEXTURE
          && deviceEmulatesStorage(device, entry->storageTexture.format, entry->storageTexture.access)
          && *slot <= USL_IMAGE_BUFFER_METAL_SLOT)
        *slot = USL_IMAGE_BUFFER_METAL_SLOT - *slot;
    }
  }
}

GPU_HIDE
uint32_t
pipelineLayoutBackendSlotMask(GPUPipelineLayout  *layout,
                              GPUBindKind         kind,
                              GPUShaderStageFlags stages) {
  GPUPipelineLayoutPriv         *priv;
  GPUApi                        *api;
  GPUBindGroupLayoutPriv        *group;
  const GPUBindGroupLayoutEntry *entry;
  uint32_t                       mask;
  uint32_t                       groupIndex;
  uint32_t                       entryIndex;
  uint32_t                       binding;
  uint32_t                       slotCount;
  uint32_t                       arrayIndex;
  uint32_t                       slot;

  priv = gpu_pipelineLayoutPriv(layout);
  api  = layout ? deviceApi(layout->_device) : NULL;
  mask = 0u;

  if (!priv || !priv->backendBindings) {
    return 0u;
  }

  for (groupIndex = 0u;
       groupIndex < priv->bindGroupLayoutCount;
       groupIndex++) {
    group = gpu_layoutPriv(priv->bindGroupLayouts[groupIndex]);

    if (!group || !priv->backendBindings[groupIndex]) {
      continue;
    }

    for (entryIndex = 0u; entryIndex < group->count; entryIndex++) {
      entry   = &group->entries[entryIndex];
      binding = priv->backendBindings[groupIndex][entryIndex];

      if ((api && api->backend == GPU_BACKEND_METAL ? metalEntryKind(entry) : layoutEntryKind(entry)) == kind
          && (entry->visibility & stages) != 0u
          && binding != UINT32_MAX) {
        slotCount = api && api->backend == GPU_BACKEND_METAL
                      ? metalEntrySlotCount(entry)
                      : entry->arrayCount;

        for (arrayIndex = 0u;
             arrayIndex < slotCount
             && binding <= UINT32_MAX - arrayIndex;
             arrayIndex++) {
          slot = binding + arrayIndex;

          if (slot < 32u) {
            mask |= 1u << slot;
          }
        }
      }
    }
  }

  return mask;
}

GPU_HIDE
const uint32_t*
getBindGroupLayoutBackendBindings(GPUBindGroupLayout *layout,
                                  uint32_t           *outCount) {
  GPUBindGroupLayoutPriv *priv;

  priv = gpu_layoutPriv(layout);

  if (outCount) {
    *outCount = priv ? priv->count : 0u;
  }

  return priv ? priv->backendBindings : NULL;
}

GPU_HIDE
const GPUBindGroupLayoutEntry*
getBindGroupLayoutBackendEntries(const GPUBindGroupLayout *layout,
                                 uint32_t                 *outCount) {
  GPUBindGroupLayoutPriv *priv;

  priv = gpu_layoutPriv(layout);

  if (outCount) {
    *outCount = priv ? priv->count : 0u;
  }

  return priv ? priv->entries : NULL;
}

GPU_HIDE
const uint32_t*
getPipelineLayoutBackendBindings(GPUPipelineLayout *layout,
                                 uint32_t           groupIndex,
                                 uint32_t          *outCount) {
  GPUPipelineLayoutPriv  *priv;
  GPUBindGroupLayoutPriv *group;

  priv  = gpu_pipelineLayoutPriv(layout);
  group = priv && groupIndex < priv->bindGroupLayoutCount
            ? gpu_layoutPriv(priv->bindGroupLayouts[groupIndex])
            : NULL;

  if (outCount) {
    *outCount = group ? group->count : 0u;
  }

  if (!group || !priv->backendBindings
      || !priv->backendBindings[groupIndex]) {
    return NULL;
  }

  return priv->backendBindings[groupIndex];
}

GPU_HIDE
GPUBindGroupLayout*
bindGroupGetLayout(GPUBindGroup *group) {
  GPUBindGroupPriv *priv;

  priv = gpu_groupPriv(group);

  return priv ? priv->layout : NULL;
}

GPU_HIDE
GPUDevice*
bindGroupGetDevice(GPUBindGroup *group) {
  return group ? group->_device : NULL;
}

GPU_HIDE
bool
bindGroupLayoutIsBindless(GPUBindGroupLayout *layout) {
  GPUBindGroupLayoutPriv *priv;

  priv = gpu_layoutPriv(layout);

  return priv && priv->bindless;
}

GPU_HIDE
int
pipelineLayoutAcceptsBindGroup(GPUPipelineLayout *pipelineLayout,
                               uint32_t           groupIndex,
                               GPUBindGroup      *group) {
  return gpu_pipelineLayoutAcceptsBindGroup(pipelineLayout,
                                            groupIndex,
                                            group);
}

#if GPU_BUILD_WITH_VALIDATION
GPU_HIDE
int
pipelineLayoutMaskIsBound(GPUPipelineLayout         *pipelineLayout,
                          GPUBindGroupLayout *const *boundLayouts,
                          uint32_t                   boundLayoutCount,
                          uint32_t                   requiredGroupMask) {
  GPUPipelineLayoutPriv *priv;
  uint32_t               i;
  uint32_t               groupBit;

  priv = gpu_pipelineLayoutPriv(pipelineLayout);

  if (!priv) {
    return requiredGroupMask == 0u;
  }

  for (i = 0u; i < priv->bindGroupLayoutCount; i++) {
    groupBit = 1u << i;

    if ((requiredGroupMask & groupBit) == 0u) {
      continue;
    }

    if (!boundLayouts
        || i >= boundLayoutCount
        || boundLayouts[i] != priv->bindGroupLayouts[i]) {
      return 0;
    }
  }

  return (requiredGroupMask >> priv->bindGroupLayoutCount) == 0u;
}
#endif

/* the layout holds all these stages push and names each that does; entryPoint NULL: the whole library */
static bool
pipelineLayoutHoldsPushConstants(GPUPipelineLayout         *pipelineLayout,
                                 const GPUShaderReflection *reflection,
                                 GPUShaderStageFlags        stages,
                                 const char                *entryPoint) {
  GPUPipelineLayoutPriv *priv;

  stages &= reflection->pushConstantStages;

  if (reflection->pushConstantSizeBytes == 0u || stages == 0u)
    return true;

  if (!(priv = gpu_pipelineLayoutPriv(pipelineLayout)))
    return false;

  if (priv->pushConstantSizeBytes < reflection->pushConstantSizeBytes) {
    pipelineDriverMessage("'%s' reads %u bytes of push constants, its layout has %u",
                          entryPoint ? entryPoint : "the library",
                          reflection->pushConstantSizeBytes,
                          priv->pushConstantSizeBytes);
    return false;
  }

  if ((stages & ~priv->pushConstantStages) != 0u) {
    pipelineDriverMessage("'%s' reads push constants, its layout's pushConstantStages (0x%x) leave out 0x%x",
                          entryPoint ? entryPoint : "the library",
                          (unsigned)priv->pushConstantStages,
                          (unsigned)(stages & ~priv->pushConstantStages));
    return false;
  }

  return true;
}

GPU_HIDE
int
pipelineLayoutMatchesShaderEntries(GPUPipelineLayout      *pipelineLayout,
                                   const GPUShaderLibrary *library,
                                   const char      *const *entryPoints,
                                   uint32_t                entryPointCount,
                                   GPUShaderStageFlags     fallbackStages,
                                   uint32_t               *outRequiredGroupMask) {
  GPUPipelineLayoutPriv     *pipelinePriv;
  const GPUShaderReflection *reflection;
  GPUShaderEntrySet          entry;
  uint32_t                   combinedGroupMask;
  int                        ok;
  uint32_t                   i;
  uint32_t                   entryIndex;

  if (outRequiredGroupMask) {
    *outRequiredGroupMask = 0u;
  }

  if (!pipelineLayout || !library
      || (entryPointCount > 0u && !entryPoints)) {
    return 0;
  }

  combinedGroupMask = 0u;

  if (!library->_metadata) {
    /* raw backend shaders use the caller-provided layout as their contract. */
    pipelinePriv = gpu_pipelineLayoutPriv(pipelineLayout);

    if (!pipelinePriv
        || pipelinePriv->bindGroupLayoutCount >= 32u) {
      return 0;
    }

    for (i = 0u; i < entryPointCount; i++) {
      if (!entryPoints[i] || !entryPoints[i][0]) {
        return 0;
      }
    }

    combinedGroupMask = pipelinePriv->bindGroupLayoutCount > 0u
                          ? (1u << pipelinePriv->bindGroupLayoutCount) - 1u
                          : 0u;

    if (outRequiredGroupMask) {
      *outRequiredGroupMask = combinedGroupMask;
    }
    return 1;
  }

  if (shaderLibraryHasEntryResourceInfo(library)) {
    for (entryIndex = 0u; entryIndex < entryPointCount; entryIndex++) {
      GPUShaderReflection entryReflection;
      GPUShaderStageFlags entryStage;
      uint32_t            entryGroupMask;

      if (!entryPoints[entryIndex]) {
        return 0;
      }

      if (!shaderEntryView(library,
                           entryPoints[entryIndex],
                           &entryStage,
                           &entryReflection,
                           NULL)) {
        return 0;
      }

      if (!pipelineLayoutHoldsPushConstants(pipelineLayout, &entryReflection, entryStage, entryPoints[entryIndex]))
        return 0;

      /* the entry alone */
      if (!shaderEntrySetInit(library, &entry)) {
        return 0;
      }

      ok = shaderEntryPick(library, entryPoints[entryIndex], &entry)
           && pipelineLayoutMatchesShaderResources(pipelineLayout,
                                                   library,
                                                   &entryReflection,
                                                   entryStage,
                                                   &entry,
                                                   &entryGroupMask);
      shaderEntrySetFree(&entry);

      if (!ok) {
        return 0;
      }

      combinedGroupMask |= entryGroupMask;
    }

    if (outRequiredGroupMask) {
      *outRequiredGroupMask = combinedGroupMask;
    }
    return 1;
  }

  reflection = shaderReflectionView(library);

  if (!reflection) {
    return 0;
  }

  if (!pipelineLayoutHoldsPushConstants(pipelineLayout, reflection, fallbackStages, NULL))
    return 0;

  ok = pipelineLayoutMatchesShaderResources(pipelineLayout,
                                            library,
                                            reflection,
                                            fallbackStages,
                                            NULL,
                                            &combinedGroupMask);

  if (ok && outRequiredGroupMask) {
    *outRequiredGroupMask = combinedGroupMask;
  }

  return ok;
}

GPU_HIDE
int
forEachBindGroupBinding(GPUBindGroup         *group,
                        GPUBindGroupBindingFn fn,
                        void                 *ctx) {
  GPUBindGroupPriv              *priv;
  GPUBindGroupLayoutPriv        *layout;
  const GPUBindGroupLayoutEntry *layoutEntry;
  const GPUBindGroupBindingPriv *binding;
  uint32_t                       i;

  if (!group || !fn) {
    return 0;
  }

  priv   = gpu_groupPriv(group);
  layout = gpu_layoutPriv(priv ? priv->layout : NULL);

  if (!priv || !layout
      || (layout->count > 0u && !layout->backendBindings)) {
    return 0;
  }

  for (i = 0u; i < priv->count; i++) {
    GPUBindGroupBindingView view;

    if (priv->bindings[i].layoutEntryIndex >= layout->count) {
      return 0;
    }

    layoutEntry = &layout->entries[priv->bindings[i].layoutEntryIndex];
    binding     = &priv->bindings[i];

    memset(&view, 0, sizeof(view));

    switch (binding->kind) {
      case GPUBindKindBuffer:
        view.buffer = binding->buffer;
        view.offset      = binding->offset;
        view.size        = binding->size;
        view.texelFormat = binding->texelFormat;
        break;
      case GPUBindKindTexture:
        view.textureView = binding->textureView;
        break;
      case GPUBindKindSampler:
        view.sampler = binding->sampler;
        break;
      case GPUBindKindSamplerFeedback:
        view.samplerFeedback = binding->samplerFeedback;
        break;
      case GPUBindKindAccelerationStructure:
        view.accelerationStructure = binding->accelerationStructure;
        break;
      default:
        return 0;
    }

    view.bufferLayout = layoutEntry->buffer;
    view.visibility   = layoutEntry->visibility;
    view.bindingType  = layoutEntry->bindingType;

    view.storageTextureAccess =
      layoutEntry->bindingType == GPU_BINDING_STORAGE_TEXTURE
        ? layoutEntry->storageTexture.access
        : GPU_STORAGE_TEXTURE_ACCESS_WRITE_ONLY;

    view.binding          = layout->backendBindings[binding->layoutEntryIndex];
    view.arrayIndex       = binding->arrayIndex;
    view.arrayCount       = layoutEntry->arrayCount;
    view.layoutEntryIndex = binding->layoutEntryIndex;
    view.kindIndex        = binding->kindIndex;
    view.kind             = binding->kind;
    view.hasDynamicOffset = layoutEntry->hasDynamicOffset;

    if (!bindingViewResolve(&view)) {
      return 0;
    }

    fn(ctx, &view);
  }

  return 1;
}

GPU_HIDE
int
forEachBindGroupEntry(GPUBindGroup            *group,
                      uint32_t                 entryCount,
                      const GPUBindGroupEntry *entries,
                      GPUBindGroupBindingFn    fn,
                      void                    *ctx) {
  GPUBindGroupBindingPriv *binding;
  uint32_t                 i;

  if (!group || !fn || (entryCount > 0u && !entries)) {
    return 0;
  }

  for (i = 0u; i < entryCount; i++) {
    GPUBindGroupBindingView view;
    GPUBindGroupLayoutPriv *layout;
    uint32_t                layoutEntryIndex;

    binding = bindingForEntry(group,
                              &entries[i],
                              &layout,
                              &layoutEntryIndex);

    if (!binding || !layout || !layout->backendBindings
        || layoutEntryIndex >= layout->count) {
      return 0;
    }

    memset(&view, 0, sizeof(view));

    switch (binding->kind) {
      case GPUBindKindBuffer:
        view.buffer = entries[i].buffer.buffer;
        view.offset      = entries[i].buffer.offset;
        view.size        = entries[i].buffer.size;
        view.texelFormat = entries[i].texelFormat != GPU_FORMAT_UNDEFINED
                             ? entries[i].texelFormat
                             : layout->entries[layoutEntryIndex].texelBuffer.format;
        break;
      case GPUBindKindTexture:
        view.textureView = entries[i].textureView;
        break;
      case GPUBindKindSampler:
        view.sampler = entries[i].sampler;
        break;
      case GPUBindKindSamplerFeedback:
        view.samplerFeedback = entries[i].samplerFeedback;
        break;
      case GPUBindKindAccelerationStructure:
        view.accelerationStructure = entries[i].accelerationStructure;
        break;
      default:
        return 0;
    }

    view.bufferLayout = layout->entries[layoutEntryIndex].buffer;
    view.visibility   = layout->entries[layoutEntryIndex].visibility;
    view.bindingType  = layout->entries[layoutEntryIndex].bindingType;

    view.storageTextureAccess =
      view.bindingType == GPU_BINDING_STORAGE_TEXTURE
        ? layout->entries[layoutEntryIndex].storageTexture.access
        : GPU_STORAGE_TEXTURE_ACCESS_WRITE_ONLY;

    view.binding          = layout->backendBindings[layoutEntryIndex];
    view.arrayIndex       = binding->arrayIndex;
    view.arrayCount       = layout->entries[layoutEntryIndex].arrayCount;
    view.layoutEntryIndex = layoutEntryIndex;
    view.kindIndex        = binding->kindIndex;
    view.kind             = binding->kind;
    view.hasDynamicOffset = false;

    if (!bindingViewResolve(&view)) {
      return 0;
    }

    fn(ctx, &view);
  }

  return 1;
}

GPU_HIDE
int
validateBindGroupDynamicOffsets(GPUPipelineLayout *pipelineLayout,
                                uint32_t           groupIndex,
                                GPUBindGroup      *group,
                                uint32_t           dynamicOffsetCount,
                                const uint32_t    *dynamicOffsets) {
  GPUBindGroupPriv              *priv;
  GPUBindGroupLayoutPriv        *layout;
  GPUPipelineLayoutPriv         *pipeline;
  const GPUBindGroupBindingPriv *binding;
  uint32_t                       dynamicIndex;
  uint32_t                       i;
  uint32_t                       stride;

  if (!pipelineLayout || !group
      || (dynamicOffsetCount > 0u && !dynamicOffsets)) {
    return 0;
  }

  priv     = gpu_groupPriv(group);
  layout   = gpu_layoutPriv(priv ? priv->layout : NULL);
  pipeline = gpu_pipelineLayoutPriv(pipelineLayout);

  if (!priv || !layout || !pipeline
      || groupIndex >= pipeline->bindGroupLayoutCount
      || pipeline->bindGroupLayouts[groupIndex] != priv->layout
      || (layout->count > 0u
       && (!pipeline->backendBindings || !pipeline->backendBindings[groupIndex]))
      || dynamicOffsetCount != priv->dynamicOffsetCount) {
    return 0;
  }

  if (dynamicOffsetCount == 0u) {
    return 1;
  }

  dynamicIndex = 0u;

  for (i = 0u; i < priv->count; i++) {
    uint64_t effectiveOffset;

    binding = &priv->bindings[i];

    if (binding->layoutEntryIndex >= layout->count) {
      return 0;
    }

    if (binding->dynamicOffsetIndex == UINT32_MAX) {
      continue;
    }

    stride = layout->entries[binding->layoutEntryIndex].buffer.strideBytes;

    if (binding->kind != GPUBindKindBuffer
        || binding->dynamicOffsetIndex >= dynamicOffsetCount
        || (stride != 0u
         && dynamicOffsets[binding->dynamicOffsetIndex] % stride != 0u)
        || !u64Add(binding->offset,
                   dynamicOffsets[binding->dynamicOffsetIndex],
                   &effectiveOffset)
        || !bufferRangeValid(binding->buffer, effectiveOffset, binding->size)) {
      return 0;
    }

    dynamicIndex++;
  }

  return dynamicIndex == dynamicOffsetCount;
}

GPU_HIDE
int
forEachBindGroupBindingWithDynamicOffsets(GPUPipelineLayout    *pipelineLayout,
                                          uint32_t              groupIndex,
                                          GPUBindGroup         *group,
                                          uint32_t              dynamicOffsetCount,
                                          const uint32_t       *pDynamicOffsets,
                                          GPUBindGroupBindingFn fn,
                                          void                 *ctx) {
  return bindGroupEachDynamic(pipelineLayout,
                              groupIndex,
                              group,
                              dynamicOffsetCount,
                              pDynamicOffsets,
                              fn,
                              ctx);
}

GPU_EXPORT
GPUResult
GPUCreateBindGroupLayout(GPUDevice                          *device,
                         const GPUBindGroupLayoutCreateInfo *info,
                         GPUBindGroupLayout                **outLayout) {
  return gpu_createBindGroupLayout(device, info, NULL, outLayout);
}

GPU_EXPORT
const GPUBindGroupLayoutEntry*
GPUGetBindGroupLayoutEntries(const GPUBindGroupLayout *layout,
                             uint32_t                 *outCount) {
  GPUBindGroupLayoutPriv *priv;

  priv = gpu_layoutPriv(layout);

  /* the entries given: its sampler states, last, the layout's own */
  if (outCount) {
    *outCount = priv ? priv->count - priv->samplerStateCount : 0;
  }

  return priv ? priv->entries : NULL;
}

GPU_EXPORT
void
GPUDestroyBindGroupLayout(GPUBindGroupLayout *layout) {
  GPUApi *api;

  if (!layout) {
    return;
  }

  api = deviceApi(layout->_device);

  if (api && api->descriptor.destroyBindGroupLayout) {
    api->descriptor.destroyBindGroupLayout(layout);
  }

  layoutPrivFree(gpu_layoutPriv(layout));
  free(layout);
}

GPU_EXPORT
GPUResult
GPUCreatePipelineLayout(GPUDevice                         *device,
                        const GPUPipelineLayoutCreateInfo *info,
                        GPUPipelineLayout                **outLayout) {
  GPUDeviceCapabilities  capabilities;
  GPUPipelineLayout     *layout;
  GPUPipelineLayoutPriv *priv;
  GPUApi                *api;
  GPUResult              result;
  uint32_t               pushConstantSize;
  uint32_t               i;

  if (!outLayout) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outLayout = NULL;

  if (!device || !info) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.structSize != 0 && info->chain.structSize < sizeof(*info)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.pNext) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (info->bindGroupLayoutCount > 0 && !info->ppBindGroupLayouts) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->bindGroupLayoutCount > GPU_ENCODER_MAX_BIND_GROUPS) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->pushConstantSizeBytes > 0 && info->pushConstantStages == 0) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->pushConstantSizeBytes > GPU_PUSH_CONSTANT_MAX_SIZE_BYTES
      || GPUGetDeviceCapabilities(device, &capabilities) != GPU_OK) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  /* backends push whole words: a struct of one bool or half takes one */
  pushConstantSize = (info->pushConstantSizeBytes + 3u) & ~3u;

  if (pushConstantSize > capabilities.limits.maxPushConstantSizeBytes) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  layout = calloc(1, sizeof(*layout));
  priv   = calloc(1, sizeof(*priv));

  if (!layout || !priv) {
    free(layout);
    free(priv);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if ((size_t)info->bindGroupLayoutCount > SIZE_MAX / sizeof(*priv->bindGroupLayouts)) {
    free(priv);
    free(layout);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (info->bindGroupLayoutCount > 0) {
    if (!(priv->bindGroupLayouts = calloc(info->bindGroupLayoutCount,
                                          sizeof(*priv->bindGroupLayouts)))) {
      free(priv);
      free(layout);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    for (i = 0; i < info->bindGroupLayoutCount; i++) {
      if (!info->ppBindGroupLayouts[i]
          || info->ppBindGroupLayouts[i]->_device != device) {
        free(priv->bindGroupLayouts);
        free(priv);
        free(layout);
        return GPU_ERROR_INVALID_ARGUMENT;
      }

      priv->bindGroupLayouts[i] = info->ppBindGroupLayouts[i];
    }
  }

  priv->bindGroupLayoutCount = info->bindGroupLayoutCount;
  api                        = deviceApi(device);
  result = compilePipelineBindings(priv,
                                   api ? api->backend : GPU_BACKEND_DEFAULT);

  if (result == GPU_OK && device->imageBufferFormats && api && api->backend == GPU_BACKEND_METAL) {
    mapImageBufferSlots(priv, device);
  }

  if (result != GPU_OK) {
    free(priv->bindGroupLayouts);
    free(priv);
    free(layout);
    return result;
  }

  priv->pushConstantSizeBytes = pushConstantSize;
  priv->pushConstantStages    = info->pushConstantStages;
  layout->_device             = device;
  layout->_priv               = priv;

  if (api && api->descriptor.createPipelineLayout) {
    result = api->descriptor.createPipelineLayout(device, layout);

    if (result != GPU_OK) {
      GPUDestroyPipelineLayout(layout);
      return result;
    }
  }

  *outLayout = layout;

  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroyPipelineLayout(GPUPipelineLayout *layout) {
  GPUPipelineLayoutPriv *priv;
  GPUApi                *api;

  if (!layout) {
    return;
  }

  /* background compiles read it */
  compilePoolDrain(layout->_device);
  api = deviceApi(layout->_device);

  if (api && api->descriptor.destroyPipelineLayout) {
    api->descriptor.destroyPipelineLayout(layout);
  }

  priv = gpu_pipelineLayoutPriv(layout);

  if (priv) {
    clearPipelineBindings(priv);
    free(priv->bindGroupLayouts);
    free(priv);
  }

  free(layout);
}

GPU_EXPORT
GPUResult
GPUCreateBindGroupLayoutsFromReflection(GPUDevice              *device,
                                        const GPUShaderLibrary *library,
                                        uint32_t               *inoutLayoutCount,
                                        GPUBindGroupLayout    **outLayouts) {
  const GPUShaderReflection *reflection;
  uint32_t                   requiredCount;
  GPUResult                  rc;
  uint32_t                   i;
  uint32_t                   groupIndex;
  uint32_t                   j;

  if (!device || !library || library->_device != device
      || !inoutLayoutCount) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  reflection = shaderReflectionView(library);

  if (!reflection) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  requiredCount = gpu_reflectionLayoutCount(reflection, library);

  if (!outLayouts) {
    *inoutLayoutCount = requiredCount;
    return GPU_OK;
  }

  if (*inoutLayoutCount < requiredCount) {
    *inoutLayoutCount = requiredCount;
    return GPU_ERROR_INSUFFICIENT_CAPACITY;
  }

  for (i = 0; i < requiredCount; i++) {
    outLayouts[i] = NULL;
  }

  for (groupIndex = 0; groupIndex < requiredCount; groupIndex++) {
    rc = createLayoutForReflectionGroup(device,
                                        library,
                                        reflection,
                                        groupIndex,
                                        &outLayouts[groupIndex]);

    if (rc != GPU_OK) {
      for (j = 0; j < groupIndex; j++) {
        GPUDestroyBindGroupLayout(outLayouts[j]);
        outLayouts[j] = NULL;
      }
      return rc;
    }
  }

  *inoutLayoutCount = requiredCount;

  return GPU_OK;
}

GPU_EXPORT
GPUResult
GPUCreatePipelineLayoutFromReflection(GPUDevice                 *device,
                                      const GPUShaderLibrary    *library,
                                      uint32_t                   bindGroupLayoutCount,
                                      GPUBindGroupLayout *const *ppLayouts,
                                      GPUPipelineLayout        **outLayout) {
  GPUPipelineLayoutCreateInfo info;
  const GPUShaderReflection  *reflection;
  uint32_t                    requiredCount;
  uint32_t                    i;

  if (!outLayout) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outLayout = NULL;

  if (!device || !library || library->_device != device
      || (bindGroupLayoutCount > 0u && !ppLayouts)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  reflection = shaderReflectionView(library);

  if (!reflection) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  requiredCount = gpu_reflectionLayoutCount(reflection, library);

  if (bindGroupLayoutCount < requiredCount) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  for (i = 0u; i < requiredCount; i++) {
    if (!layoutMatchesReflectionGroup(ppLayouts[i],
                                      library,
                                      reflection,
                                      i)) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }
  }

  memset(&info, 0, sizeof(info));
  info.chain.sType           = GPU_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  info.chain.structSize      = sizeof(info);
  info.bindGroupLayoutCount  = bindGroupLayoutCount;
  info.ppBindGroupLayouts    = ppLayouts;
  info.pushConstantSizeBytes = reflection->pushConstantSizeBytes;
  info.pushConstantStages    = reflection->pushConstantStages;

  return GPUCreatePipelineLayout(device, &info, outLayout);
}

/* a library's shader layout is made once and shared: it comes from the
 * library's reflection alone, so every caller's would be equal, and one
 * object lets pipelines made for different users of a library meet in the
 * pipeline cache (two renderers asking for one pipeline compile it once).
 * The library holds one reference until it is destroyed */
typedef struct GPUShaderLayoutShared {
  GPUShaderLayout layout; /* first: what callers hold */
  uint32_t        refs;
} GPUShaderLayoutShared;

static void
shaderLayoutFree(GPUShaderLayoutShared *shared) {
  GPUShaderLayout *layout;
  uint32_t         i;

  layout = &shared->layout;

  if (layout->pipelineLayout) {
    GPUDestroyPipelineLayout(layout->pipelineLayout);
  }

  if (layout->bindGroupLayouts) {
    for (i = 0; i < layout->bindGroupLayoutCount; i++) {
      GPUDestroyBindGroupLayout(layout->bindGroupLayouts[i]);
    }
  }

  free(layout->bindGroupLayouts);
  free(shared);
}

static GPUShaderLayoutShared*
shaderLayoutOf(GPUShaderLibrary *library) {
#if defined(_MSC_VER) && !defined(__clang__)
  return InterlockedCompareExchangePointer(&library->_shaderLayout, NULL, NULL);
#else
  return __atomic_load_n(&library->_shaderLayout, __ATOMIC_ACQUIRE);
#endif
}

/* mine, or the one another thread made meanwhile */
static GPUShaderLayoutShared*
shaderLayoutInstall(GPUShaderLibrary *library, GPUShaderLayoutShared *mine) {
  void *other;

#if defined(_MSC_VER) && !defined(__clang__)
  other = InterlockedCompareExchangePointer(&library->_shaderLayout, mine, NULL);
#else
  other = NULL;
  if (__atomic_compare_exchange_n(&library->_shaderLayout, &other, mine, false,
                                  __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
    other = NULL;
#endif

  return other ? other : mine;
}

static void
shaderLayoutRetain(GPUShaderLayoutShared *shared) {
#if defined(_MSC_VER) && !defined(__clang__)
  InterlockedIncrement((volatile LONG *)&shared->refs);
#else
  __atomic_add_fetch(&shared->refs, 1u, __ATOMIC_RELAXED);
#endif
}

static bool
shaderLayoutRelease(GPUShaderLayoutShared *shared) {
#if defined(_MSC_VER) && !defined(__clang__)
  return InterlockedDecrement((volatile LONG *)&shared->refs) == 0;
#else
  return __atomic_sub_fetch(&shared->refs, 1u, __ATOMIC_ACQ_REL) == 0u;
#endif
}

GPU_EXPORT
GPUResult
GPUCreateShaderLayout(GPUDevice              *device,
                      const GPUShaderLibrary *library,
                      GPUShaderLayout       **outLayout) {
  GPUShaderLayoutShared *shared;
  GPUShaderLayoutShared *installed;
  GPUShaderLibrary      *owner;
  GPUShaderLayout       *layout;
  uint32_t               layoutCount;
  GPUResult              rc;

  if (!outLayout) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outLayout = NULL;

  if (!device || !library || library->_device != device) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  /* its layout slot is a cache, not the library's contents */
  owner = (GPUShaderLibrary *)(uintptr_t)library;

  if ((shared = shaderLayoutOf(owner))) {
    shaderLayoutRetain(shared);
    *outLayout = &shared->layout;
    return GPU_OK;
  }

  if (!(shared = calloc(1, sizeof(*shared)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  layout      = &shared->layout;
  layoutCount = 0u;
  rc          = GPUCreateBindGroupLayoutsFromReflection(device, library, &layoutCount, NULL);

  if (rc != GPU_OK) {
    free(shared);
    return rc;
  }

  if (layoutCount > 0u) {
    if ((size_t)layoutCount > SIZE_MAX / sizeof(*layout->bindGroupLayouts)) {
      free(shared);
      return GPU_ERROR_OUT_OF_MEMORY;
    }

    if (!(layout->bindGroupLayouts = calloc(layoutCount,
                                            sizeof(*layout->bindGroupLayouts)))) {
      free(shared);
      return GPU_ERROR_OUT_OF_MEMORY;
    }

    rc = GPUCreateBindGroupLayoutsFromReflection(device,
                                                 library,
                                                 &layoutCount,
                                                 layout->bindGroupLayouts);

    if (rc != GPU_OK) {
      shaderLayoutFree(shared);
      return rc;
    }
  }

  layout->bindGroupLayoutCount = layoutCount;
  rc = GPUCreatePipelineLayoutFromReflection(device,
                                             library,
                                             layout->bindGroupLayoutCount,
                                             layout->bindGroupLayouts,
                                             &layout->pipelineLayout);

  if (rc != GPU_OK) {
    shaderLayoutFree(shared);
    return rc;
  }

  /* the library's hold and the caller's */
  shared->refs = 2u;

  if ((installed = shaderLayoutInstall(owner, shared)) != shared) {
    shaderLayoutFree(shared);
    shaderLayoutRetain(installed);
    shared = installed;
  }

  *outLayout = &shared->layout;

  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroyShaderLayout(GPUShaderLayout *layout) {
  GPUShaderLayoutShared *shared;

  if (!layout) {
    return;
  }

  shared = (GPUShaderLayoutShared *)(void *)layout;

  if (shaderLayoutRelease(shared)) {
    shaderLayoutFree(shared);
  }
}

GPU_HIDE
void
shaderLibraryReleaseLayout(GPUShaderLibrary *library) {
  GPUShaderLayoutShared *shared;

  if ((shared = shaderLayoutOf(library))) {
    library->_shaderLayout = NULL;
    GPUDestroyShaderLayout(&shared->layout);
  }
}

/* texel reads: a binding the layout views as texels whose range a view can't hold (more texels than the device
 * takes, or an offset off the views' alignment) sends its group's dispatches to the plain module (api/compute.c).
 * The range as the backend views it: whole texels. GPU_TEXEL_READS_MAX_ELEMENTS lowers the limit (tests) */
static bool
bindGroupTexelPlain(const GPUDevice *device, const GPUBindGroupLayoutPriv *layout, const GPUBindGroupPriv *group) {
  const GPUBindGroupLayoutEntry *entry;
  const GPUBindGroupBindingPriv *binding;
  GPUFormatLayout                texel;
  const char                    *env;
  uint64_t                       limit;
  uint32_t                       i;

  if (!device || !device->uslTexelReads || !layout || !group || group->bindless)
    return false;

  limit = device->uslTexelMaxElements;

  if ((env = getenv("GPU_TEXEL_READS_MAX_ELEMENTS")) && env[0])
    limit = strtoull(env, NULL, 10);

  for (i = 0u; i < group->count; i++) {
    binding = &group->bindings[i];

    if (binding->kind != GPUBindKindBuffer || !binding->buffer || binding->layoutEntryIndex >= layout->count)
      continue;

    entry = &layout->entries[binding->layoutEntryIndex];

    if (entry->bindingType != GPU_BINDING_READ_ONLY_STORAGE_BUFFER || entry->buffer.texelView == GPU_FORMAT_UNDEFINED)
      continue;

    if (!gpuFormatLayout((GPUFormat)entry->buffer.texelView, &texel) || texel.bytesPerBlock == 0u
        || binding->size / texel.bytesPerBlock > limit
        || (device->uslTexelAlignment && binding->offset % device->uslTexelAlignment != 0u))
      return true;
  }

  return false;
}

GPU_HIDE
bool
bindGroupLayoutHasTexelViews(const GPUBindGroupLayout *layout) {
  const GPUBindGroupLayoutPriv *priv = layout ? layout->_priv : NULL;
  uint32_t                      i;

  for (i = 0u; priv && i < priv->count; i++) {
    if (priv->entries[i].bindingType == GPU_BINDING_READ_ONLY_STORAGE_BUFFER
        && priv->entries[i].buffer.texelView != GPU_FORMAT_UNDEFINED)
      return true;
  }

  return false;
}

GPU_HIDE
GPUBindGroupLayout *
bindGroupLayoutPlainCopy(GPUBindGroupLayout *layout) {
  const GPUBindGroupLayoutPriv *priv = layout ? layout->_priv : NULL;
  GPUBindGroupLayoutCreateInfo  info = {0};
  GPUBindGroupLayoutEntry      *entries;
  GPUBindGroupLayout           *copy = NULL;
  uint32_t                      i;

  if (!priv || priv->bindless || !(entries = calloc(priv->count ? priv->count : 1u, sizeof(*entries))))
    return NULL;

  /* its sampler states made again from its samplers */
  for (i = 0u; i + priv->samplerStateCount < priv->count; i++) {
    entries[i]                  = priv->entries[i];
    entries[i].buffer.texelView = entries[i].bindingType == GPU_BINDING_READ_ONLY_STORAGE_BUFFER
                                    ? (uint16_t)GPU_FORMAT_UNDEFINED
                                    : entries[i].buffer.texelView;
  }

  info.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_LAYOUT_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.pEntries         = entries;
  info.entryCount       = priv->count - priv->samplerStateCount;

  if (gpu_createBindGroupLayout(layout->_device, &info, priv->hasBackendBindings ? priv->backendBindings : NULL,
                                &copy) != GPU_OK)
    copy = NULL;

  free(entries);
  return copy;
}

GPU_HIDE
GPUBindGroup *
bindGroupPlainTwin(GPUBindGroup *group, GPUBindGroupLayout *plainLayout) {
  GPUBindGroupPriv             *priv = group ? group->_priv : NULL;
  const GPUBindGroupLayoutPriv *layout;
  GPUBindGroupCreateInfo        info = {0};
  GPUBindGroupEntry            *entries;
  GPUBindGroup                 *twin = NULL;
  GPUBindGroup                 *expected;
  uint32_t                      i, n;

  if (!priv || !plainLayout || !(layout = gpu_layoutPriv(priv->layout)))
    return NULL;

#if defined(_MSC_VER) && !defined(__clang__)
  if ((twin = InterlockedCompareExchangePointer((PVOID volatile *)&priv->plainTwin, NULL, NULL)))
    return twin;
#else
  if ((twin = __atomic_load_n(&priv->plainTwin, __ATOMIC_ACQUIRE)))
    return twin;
#endif

  if (!(entries = calloc(priv->count ? priv->count : 1u, sizeof(*entries))))
    return NULL;

  for (i = 0u, n = 0u; i < priv->count; i++) {
    const GPUBindGroupBindingPriv *binding = &priv->bindings[i];
    GPUBindGroupEntry             *entry   = &entries[n];

    /* the sampler states: the twin's own, from its samplers */
    if (binding->layoutEntryIndex >= layout->count || !binding->uid
        || layoutIsStateEntry(layout, binding->layoutEntryIndex))
      continue;

    entry->binding     = binding->binding;
    entry->arrayIndex  = binding->arrayIndex;
    entry->bindingType = layout->entries[binding->layoutEntryIndex].bindingType;

    switch (binding->kind) {
      case GPUBindKindBuffer:
        entry->buffer.buffer = binding->buffer;
        entry->buffer.offset = binding->offset;
        entry->buffer.size   = binding->size;
        entry->texelFormat   = binding->texelFormat;
        break;
      case GPUBindKindTexture:
        entry->textureView = binding->textureView;
        break;
      case GPUBindKindSampler:
        entry->sampler = binding->sampler;
        break;
      case GPUBindKindSamplerFeedback:
        entry->samplerFeedback = binding->samplerFeedback;
        break;
      case GPUBindKindAccelerationStructure:
        entry->accelerationStructure = binding->accelerationStructure;
        break;
      default:
        free(entries);
        return NULL;
    }

    n++;
  }

  info.chain.sType      = GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.layout           = plainLayout;
  info.pEntries         = entries;
  info.entryCount       = n;

  if (GPUCreateBindGroup(group->_device, &info, &twin) != GPU_OK)
    twin = NULL;

  free(entries);

  if (!twin)
    return NULL;

  expected = NULL;
#if defined(_MSC_VER) && !defined(__clang__)
  if ((expected = InterlockedCompareExchangePointer((PVOID volatile *)&priv->plainTwin, twin, NULL)) != NULL) {
#else
  if (!__atomic_compare_exchange_n(&priv->plainTwin, &expected, twin, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
#endif
    GPUDestroyBindGroup(twin);
    return expected;
  }

  return twin;
}

GPU_EXPORT
GPUResult
GPUCreateBindGroup(GPUDevice                    *device,
                   const GPUBindGroupCreateInfo *info,
                   GPUBindGroup                **outGroup) {
  GPUBindGroupBindingPriv        stackBindings[GPU_BIND_GROUP_CANDIDATE_STACK_SIZE];
  GPUBindGroupPriv               candidate = {0};
  uint32_t                       kindCounts[GPUBindKindCount] = {0};
  GPUBindGroup                  *cached;
  GPUBindGroup                  *group;
  GPUBindGroupPriv              *priv;
  GPUBindGroupBindingPriv       *candidateBindings;
  GPUBindGroupLayoutPriv        *layoutPriv;
  GPUBindGroupLayout            *layout;
  BindGroupStorage              *storage;
  const GPUBindGroupEntry       *entries;
  GPUApi                        *api;
  const GPUBindGroupLayoutEntry *layoutEntry;
  size_t                         storageSize;
  size_t                         scratchWordCount;
  GPUResult                      result;
  uint32_t                       count;
  uint32_t                       cursor;
  uint32_t                       runtimeCount;
  GPUResult                      validationResult;
  GPUShaderStageFlags            stages;
  bool                           heapCandidate;

  if (!outGroup) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outGroup = NULL;

  if (!device || !info) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_BIND_GROUP_CREATE_INFO) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.structSize != 0 && info->chain.structSize < sizeof(*info)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.pNext) {
    return GPU_ERROR_UNSUPPORTED;
  }

  layout  = info->layout;
  entries = info->pEntries;
  count   = info->entryCount;

  if (!layout || layout->_device != device || (!entries && count > 0)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  layoutPriv = gpu_layoutPriv(layout);

  if (!layoutPriv) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  validationResult = validateBindGroupEntries(layoutPriv,
                                              entries,
                                              count,
                                              layoutPriv->bindless);

  if (validationResult == GPU_OK)
    validationResult = validateTexelBufferEntries(device, layoutPriv, entries, count);

  if (validationResult != GPU_OK) {
    return validationResult;
  }

  if (!bindGroupRuntimeCount(layoutPriv, &runtimeCount)) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if ((size_t)runtimeCount >
      (SIZE_MAX - sizeof(*storage)) / sizeof(*candidateBindings)) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  heapCandidate = runtimeCount > GPU_BIND_GROUP_CANDIDATE_STACK_SIZE;

  if (heapCandidate) {
    if (!(candidateBindings = calloc(runtimeCount, sizeof(*candidateBindings)))) {
      return GPU_ERROR_OUT_OF_MEMORY;
    }
  } else {
    candidateBindings = stackBindings;
    memset(stackBindings, 0, (size_t)runtimeCount * sizeof(*stackBindings)); /* the used ones only */
  }

  cursor = 0u;

  for (uint32_t layoutIndex = 0u; layoutIndex < layoutPriv->count; layoutIndex++) {
    uint32_t dynamicBase;

    layoutEntry = &layoutPriv->entries[layoutIndex];

    if (!bindGroupLayoutEntryNeedsBinding(layoutPriv, layoutIndex)) {
      continue;
    }

    dynamicBase = UINT32_MAX;

    if (layoutEntry->hasDynamicOffset
        && !bindGroupDynamicBase(layoutPriv,
                                 layoutEntry->binding,
                                 &dynamicBase)) {
      if (heapCandidate) {
        free(candidateBindings);
      }
      return GPU_ERROR_BACKEND_FAILURE;
    }

    for (uint32_t arrayIndex = 0u;
         arrayIndex < layoutEntry->arrayCount;
         arrayIndex++) {
      const GPUBindGroupEntry *entry;
      GPUBindGroupBindingPriv *binding;
      GPUBindGroupEntry        state;

      /* the group's sampler states: made once the cache is asked */
      if (layoutIsStateEntry(layoutPriv, layoutIndex)) {
        memset(&state, 0, sizeof(state));
        state.bindingType = GPU_BINDING_UNIFORM_BUFFER;
        state.buffer.size = layoutEntry->buffer.minBindingSize;
        entry             = &state;
      } else {
        entry = layoutEntry->immutableSampler ? NULL
                                              : findBindGroupEntry(entries, count, layoutEntry, arrayIndex);
      }

      if (cursor >= runtimeCount) {
        if (heapCandidate) {
          free(candidateBindings);
        }
        return GPU_ERROR_INVALID_ARGUMENT;
      }

      binding                     = &candidateBindings[cursor++];
      binding->binding            = layoutEntry->binding;
      binding->arrayIndex         = arrayIndex;
      binding->layoutEntryIndex   = layoutIndex;
      binding->dynamicOffsetIndex = layoutEntry->hasDynamicOffset
                                      ? dynamicBase + arrayIndex
                                      : UINT32_MAX;
      binding->kind               = layoutEntryKind(layoutEntry);

      if (binding->kind >= GPUBindKindCount) {
        if (heapCandidate) {
          free(candidateBindings);
        }
        return GPU_ERROR_INVALID_ARGUMENT;
      }

      binding->kindIndex = kindCounts[binding->kind]++;

      /* the layout's own sampler, in each of its elements */
      if (layoutEntry->immutableSampler) {
        binding->sampler = layoutPriv->immutableSamplers[layoutIndex];
        binding->uid     = gpuObjectUid(&binding->sampler->_uid);
        continue;
      }

      if (!entry) {
        if (layoutPriv->bindless) {
          continue;
        }

        if (heapCandidate) {
          free(candidateBindings);
        }
        return GPU_ERROR_INVALID_ARGUMENT;
      }

      switch (binding->kind) {
        case GPUBindKindBuffer:
          binding->buffer = entry->buffer.buffer;
          binding->offset = entry->buffer.offset;
          binding->size   = entry->buffer.size;
          binding->texelFormat = layoutEntry->bindingType != GPU_BINDING_TEXEL_BUFFER ? GPU_FORMAT_UNDEFINED
                                 : entry->texelFormat != GPU_FORMAT_UNDEFINED ? entry->texelFormat
                                                                              : layoutEntry->texelBuffer.format;
          binding->uid    = binding->buffer ? gpuObjectUid(&binding->buffer->_uid) : 0u;
          break;
        case GPUBindKindTexture:
          binding->textureView = entry->textureView;
          binding->uid         = binding->textureView ? gpuObjectUid(&binding->textureView->_uid) : 0u;
          break;
        case GPUBindKindSampler:
          binding->sampler = entry->sampler;
          binding->uid     = binding->sampler ? gpuObjectUid(&binding->sampler->_uid) : 0u;
          break;
        case GPUBindKindSamplerFeedback:
          binding->samplerFeedback = entry->samplerFeedback;
          binding->uid             = binding->samplerFeedback ? gpuObjectUid(&binding->samplerFeedback->_uid) : 0u;
          break;
        case GPUBindKindAccelerationStructure:
          binding->accelerationStructure = entry->accelerationStructure;
          binding->uid                   = binding->accelerationStructure
                                             ? gpuObjectUid(&binding->accelerationStructure->_uid) : 0u;
          break;
        default:
          if (heapCandidate) {
            free(candidateBindings);
          }
          return GPU_ERROR_INVALID_ARGUMENT;
      }

      if (entry == &state)
        binding->uid = GPU_BIND_GROUP_STATES_UID;
    }
  }

  candidate.layout             = layout;
  candidate.layoutUid          = gpuObjectUid(&layout->_uid);
  candidate.bindings           = candidateBindings;
  candidate.count              = runtimeCount;
  candidate.dynamicOffsetCount = 0u;
  candidate.bindless           = layoutPriv->bindless;

  for (uint32_t bindingIndex = 0u; bindingIndex < candidate.count; bindingIndex++) {
    if (candidate.bindings[bindingIndex].dynamicOffsetIndex != UINT32_MAX) {
      candidate.dynamicOffsetCount++;
    }
  }

  candidate.hash = candidate.bindless ? 0u : bindGroupHash(&candidate);

  if (!candidate.bindless) {
    cached = bindGroupCacheFind(device, &candidate);

    if (cached) {
      if (heapCandidate) {
        free(candidateBindings);
      }

      *outGroup = cached;
      return GPU_OK;
    }
  }

  scratchWordCount = candidate.bindless
                       ? ((size_t)runtimeCount + 63u) / 64u
                       : 0u;
  storageSize = sizeof(*storage) +
                (size_t)runtimeCount * sizeof(*storage->bindings);

  if (scratchWordCount >
      (SIZE_MAX - storageSize) / sizeof(*priv->updateScratch)) {
    if (heapCandidate) {
      free(candidateBindings);
    }
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  storageSize += scratchWordCount * sizeof(*priv->updateScratch);

  if (!(storage = calloc(1, storageSize))) {
    if (heapCandidate) {
      free(candidateBindings);
    }
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  group = &storage->group;
  priv  = &storage->priv;
  *priv = candidate;

  if (runtimeCount > 0u) {
    priv->bindings = storage->bindings;
    memcpy(storage->bindings,
           candidateBindings,
           (size_t)runtimeCount * sizeof(*storage->bindings));
  } else {
    priv->bindings = NULL;
  }

  if (scratchWordCount > 0u) {
    priv->updateScratch = (uint64_t *)&storage->bindings[runtimeCount];
  }

  if (layoutPriv->samplerStateCount
      && (result = bindGroupSamplerStates(device, layoutPriv, priv->bindings, priv->count,
                                          &priv->samplerStates)) != GPU_OK) {
    if (heapCandidate) {
      free(candidateBindings);
    }
    free(storage);
    return result;
  }

  if (priv->samplerStates)
    priv->bindings[priv->count - 1u].buffer = priv->samplerStates;

  if (!priv->bindless && priv->count == 1u
      && priv->bindings[0].kind == GPUBindKindBuffer
      && priv->bindings[0].layoutEntryIndex < layoutPriv->count) {
    stages =
      layoutPriv->entries[priv->bindings[0].layoutEntryIndex].visibility;

    if (stages == GPU_SHADER_STAGE_VERTEX_BIT
        || stages == GPU_SHADER_STAGE_FRAGMENT_BIT) {
      priv->singleBuffer       = priv->bindings;
      priv->singleBufferStages = stages;
    }
  }

  if (heapCandidate) {
    free(candidateBindings);
  }

  group->_device   = device;
  group->_priv     = priv;
  group->_refCount = 1u;
  priv->texelPlain = bindGroupTexelPlain(device, layoutPriv, priv);

  if (device->imageBufferFormats)
    imageBufferGroupCreated(group);

  api = deviceApi(device);

  if (api && api->descriptor.createBindGroup) {
    result = api->descriptor.createBindGroup(device, group);

    if (result != GPU_OK) {
      GPUDestroyBindGroup(group);
      return result;
    }
  }

  if (!priv->bindless) {
    cached = bindGroupCacheStore(device, group);

    if (cached != group) {
      if (api && api->descriptor.destroyBindGroup) {
        api->descriptor.destroyBindGroup(group);
      }

      samplerStatesRelease(device, priv->samplerStates);
      free((BindGroupStorage *)group);
      group = cached;
    }
  }

  *outGroup = group;

  return GPU_OK;
}

GPU_EXPORT
GPUResult
GPUUpdateBindGroupEXT(GPUBindGroup            *group,
                      uint32_t                 entryCount,
                      const GPUBindGroupEntry *pEntries) {
  GPUBindGroupPriv        *priv;
  GPUBindGroupLayoutPriv  *layout;
  GPUApi                  *api;
  GPUBindGroupBindingPriv *binding;
  GPUResult                result;
  uint32_t                 i;

  priv   = gpu_groupPriv(group);
  layout = gpu_layoutPriv(priv ? priv->layout : NULL);

  if (!group || !priv || !layout || !priv->bindless
      || (entryCount > 0u && !pEntries)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!GPUIsFeatureEnabled(group->_device, GPU_FEATURE_BINDLESS)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  result = validateBindGroupUpdateEntries(group,
                                          entryCount,
                                          pEntries);

  if (result == GPU_OK)
    result = validateTexelBufferEntries(group->_device, layout, pEntries, entryCount);

  if (result != GPU_OK) {
    return result;
  }

  api = deviceApi(group->_device);

  if (api && api->descriptor.updateBindGroup
      && !api->descriptor.updateBindGroup(group, entryCount, pEntries)) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  for (i = 0u; i < entryCount; i++) {
    binding = bindingForEntry(group, &pEntries[i], NULL, NULL);

    if (!binding) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    switch (binding->kind) {
      case GPUBindKindBuffer:
        binding->buffer = pEntries[i].buffer.buffer;
        binding->offset = pEntries[i].buffer.offset;
        binding->size   = pEntries[i].buffer.size;
        if (pEntries[i].bindingType == GPU_BINDING_TEXEL_BUFFER && pEntries[i].texelFormat != GPU_FORMAT_UNDEFINED)
          binding->texelFormat = pEntries[i].texelFormat;
        break;
      case GPUBindKindTexture:
        binding->textureView = pEntries[i].textureView;
        break;
      case GPUBindKindSampler:
        binding->sampler = pEntries[i].sampler;
        break;
      case GPUBindKindSamplerFeedback:
        binding->samplerFeedback = pEntries[i].samplerFeedback;
        break;
      case GPUBindKindAccelerationStructure:
        binding->accelerationStructure = pEntries[i].accelerationStructure;
        break;
      default:
        return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  /* a marked sampler given again: the buffer of the group's new states, the old one let go (the backend keeps it
     while a command buffer reads it) */
  for (i = 0u; layout->samplerStateCount && i < entryCount; i++) {
    GPUBindGroupPriv *updated = group->_priv;
    GPUBindGroupEntry state;
    GPUBuffer        *states;
    uint32_t          samplerEntry;

    if (pEntries[i].bindingType != GPU_BINDING_SAMPLER
        || !bindingForEntry(group, &pEntries[i], NULL, &samplerEntry)
        || !layoutHasSamplerState(layout, samplerEntry)) {
      continue;
    }

    if ((result = bindGroupSamplerStates(group->_device, layout, updated->bindings, updated->count, &states))
        != GPU_OK) {
      return result;
    }

    /* the same words: the same buffer, bound already */
    if (states == updated->samplerStates) {
      samplerStatesRelease(group->_device, states);
      break;
    }

    memset(&state, 0, sizeof(state));
    state.binding       = layout->entries[layout->count - 1u].binding;
    state.bindingType   = GPU_BINDING_UNIFORM_BUFFER;
    state.buffer.buffer = states;
    state.buffer.size   = layout->entries[layout->count - 1u].buffer.minBindingSize;

    if (api && api->descriptor.updateBindGroup && !api->descriptor.updateBindGroup(group, 1u, &state)) {
      samplerStatesRelease(group->_device, states);
      return GPU_ERROR_BACKEND_FAILURE;
    }

    samplerStatesRelease(group->_device, updated->samplerStates);
    updated->samplerStates                         = states;
    updated->bindings[updated->count - 1u].buffer = states;
    break;
  }

  /* found again at its next bind */
  ((GPUBindGroupPriv *)group->_priv)->imageBufferGeneration = 0u;

  /* texel reads: the ranges again; a plain twin of the old bindings goes */
  {
    GPUBindGroupPriv *updated = group->_priv;

    updated->texelPlain = bindGroupTexelPlain(group->_device, layout, updated);

    if (updated->plainTwin) {
      GPUDestroyBindGroup(updated->plainTwin);
      updated->plainTwin = NULL;
    }
  }

  if (group->_device && group->_device->imageBufferFormats)
    imageBufferGroupCreated(group);

  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroyBindGroup(GPUBindGroup *group) {
  GPUApi *api;

  if (!group) {
    return;
  }

  if (!releaseBindGroup(group)) {
    return;
  }

  if (group->_priv && ((GPUBindGroupPriv *)group->_priv)->plainTwin) {
    GPUDestroyBindGroup(((GPUBindGroupPriv *)group->_priv)->plainTwin);
    ((GPUBindGroupPriv *)group->_priv)->plainTwin = NULL;
  }

  api = deviceApi(group->_device);

  if (api && api->descriptor.destroyBindGroup) {
    api->descriptor.destroyBindGroup(group);
  }

  if (group->_priv)
    samplerStatesRelease(group->_device, ((GPUBindGroupPriv *)group->_priv)->samplerStates);

  free((BindGroupStorage *)group);
}

GPU_EXPORT
void
GPUBindRenderGroup(GPURenderPassEncoder *pass,
                   uint32_t              groupIndex,
                   GPUBindGroup         *group,
                   uint32_t              dynamicOffsetCount,
                   const uint32_t       *pDynamicOffsets) {
  if (!pass || pass->_ended || !group
      || groupIndex >= GPU_ENCODER_MAX_BIND_GROUPS) {
    return;
  }

  if (!tilePassRender(pass))
    return;

  /* emulated read-write textures: the pass writes their buffers */

  if (pass->_device && pass->_device->_imageBufferGeneration)
    imageBufferRenderBind(group);

  if (dynamicOffsetCount == 0u) {
    bindRenderGroupStatic(pass, groupIndex, group);
  } else if (dynamicOffsetCount == 1u && pDynamicOffsets) {
    bindRenderGroupDynamicOne(pass,
                              groupIndex,
                              group,
                              pDynamicOffsets);
  } else {
    bindRenderGroupDynamic(pass,
                           groupIndex,
                           group,
                           dynamicOffsetCount,
                           pDynamicOffsets);
  }
}
