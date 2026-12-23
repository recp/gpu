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

/* memory a buffer imported, like a model's mapped weights, is in none of the
 * pool's heaps. once a few command buffers used it, it joins one residency set
 * every queue holds: command buffers then say nothing about it. what goes
 * unused for a while leaves the set, so two large ones taking turns needn't
 * both fit, and comes back once it's used as often again. */

#include "../common.h"

#if MT_HAS_METAL4

enum {
  MT_IMPORT_USES  = 5,  /* joining the set costs several submissions on M6 */
  MT_IMPORT_LEAVE = 64  /* command buffers */
};

@interface MTImported : NSObject {
@public
  MTImports    *imports;
  id<MTLBuffer> buffer;
  MTImported   *next;
  uint64_t      seen;   /* the last command buffer using it */
  uint32_t      uses;   /* near each other, while out of the set */
  bool          listed; /* in the set */
}
@end

struct MTImports {
  id<MTLResidencySet> set; /* made with the first one to join */
  MTImported         *first;
  uint64_t            swept;
  os_unfair_lock      lock;
  atomic_uint         refs; /* the device's and one an import */
};

static void
mt__unrefImports(MTImports *imports) {
  if (atomic_fetch_sub_explicit(&imports->refs, 1u, memory_order_acq_rel) != 1u)
    return;

  if (@available(macOS 26.0, iOS 26.0, *))
    [imports->set release];
  free(imports);
}

@implementation MTImported
- (void)dealloc {
  MTImported **link;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    if (imports) {
      os_unfair_lock_lock(&imports->lock);
      for (link = &imports->first; *link != self; link = &(*link)->next)
        ;
      *link = next;
      if (listed) {
        [imports->set removeAllocation:buffer];
        [imports->set commit];
      }
      os_unfair_lock_unlock(&imports->lock);
      mt__unrefImports(imports);
    }
  }

  [buffer release];
  [super dealloc];
}
@end

/* the set, on every queue, with the first import to join */
static bool
mt__openImports(GPUDeviceMT *deviceMT, MTImports *imports) API_AVAILABLE(macos(26.0), ios(26.0)) {
  MTLResidencySetDescriptor *desc;
  uint32_t                   i;

  if (imports->set)
    return true;

  desc                 = [MTLResidencySetDescriptor new];
  desc.initialCapacity = 4u;
  imports->set         = [deviceMT->device newResidencySetWithDescriptor:desc error:NULL];
  [desc release];
  if (!imports->set)
    return false;

  for (i = 0u; i < deviceMT->nCreatedQueues; i++)
    [(id<MTL4CommandQueue>)mt_commandQueue(deviceMT->createdQueues[i])->modern addResidencySet:imports->set];
  return true;
}

/* what no recent command buffer used goes out. a command buffer holds what it
 * uses until the GPU is done: one recorded long ago may still be submitted */
static void
mt__sweepImports(MTImports *imports, uint64_t command) API_AVAILABLE(macos(26.0), ios(26.0)) {
  MTImported *it;
  bool        left = false;

  imports->swept = command;
  for (it = imports->first; it; it = it->next) {
    if (it->listed && it->seen + MT_IMPORT_LEAVE < command && [it retainCount] == 1u) {
      [imports->set removeAllocation:it->buffer];
      it->listed = false;
      left       = true;
    }
  }
  if (left)
    [imports->set commit];
}

/* what the command buffer holds for the buffer until the GPU is done, retained;
 * nil: it's to add the buffer to its own set. one encoder lets it join,
 * concurrent ones never wait for that. 'command' counts command buffers */
GPU_HIDE
id
mt_useImported(GPUDeviceMT *deviceMT, GPUBuffer *buffer, uint64_t command) {
  enum { READY = MT_IMPORT_USES + 1u };
  MTImports  *imports = deviceMT->imports;
  MTImported *import;
  uint32_t    uses;

  uses = __atomic_load_n(&buffer->_residencyUses, __ATOMIC_ACQUIRE);
  if (uses != READY
      && (uses >= MT_IMPORT_USES || !imports
          || !__atomic_compare_exchange_n(&buffer->_residencyUses, &uses, uses + 1u, false,
                                          __ATOMIC_RELAXED, __ATOMIC_RELAXED)
          || uses + 1u != MT_IMPORT_USES))
    return nil;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    if (uses != READY && !(import = [MTImported new]))
      return nil;

    os_unfair_lock_lock(&imports->lock);
    if (uses == READY) {
      import = buffer->_residency;
    } else if (!mt__openImports(deviceMT, imports)) {
      os_unfair_lock_unlock(&imports->lock);
      [import release];
      return nil;
    } else {
      atomic_fetch_add_explicit(&imports->refs, 1u, memory_order_relaxed);
      import->imports = imports;
      import->buffer  = [(id<MTLBuffer>)buffer->_priv retain];
      import->next    = imports->first;
      import->seen    = command;
      import->uses    = MT_IMPORT_USES - 1u;
      imports->first  = import;
    }

    if (!import->listed) {
      import->uses = import->seen + MT_IMPORT_LEAVE < command ? 1u : import->uses + 1u;
      if (import->uses < MT_IMPORT_USES) {
        import->seen = command;
        os_unfair_lock_unlock(&imports->lock);
        return nil;
      }
      [imports->set addAllocation:import->buffer];
      [imports->set commit];
      import->listed = true;
    }
    /* recorded side by side, an older one may come later */
    if (import->seen < command)
      import->seen = command;
    [import retain];
    if (command > imports->swept + MT_IMPORT_LEAVE)
      mt__sweepImports(imports, command);
    os_unfair_lock_unlock(&imports->lock);

    if (uses != READY) {
      buffer->_residency = import;
      __atomic_store_n(&buffer->_residencyUses, READY, __ATOMIC_RELEASE);
    }
    return import;
  }

  return nil;
}

GPU_HIDE
void
mt_initImports(GPUDeviceMT *deviceMT) {
  MTImports *imports;

  if (deviceMT->commandMode != MTCommandMode4 || !(imports = calloc(1, sizeof(*imports))))
    return;

  imports->lock = OS_UNFAIR_LOCK_INIT;
  atomic_init(&imports->refs, 1u);
  deviceMT->imports = imports;
}

/* after the queues: buffers still alive keep what they need */
GPU_HIDE
void
mt_destroyImports(GPUDeviceMT *deviceMT) {
  if (!deviceMT->imports)
    return;

  mt__unrefImports(deviceMT->imports);
  deviceMT->imports = NULL;
}

#endif
