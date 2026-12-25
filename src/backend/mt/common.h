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

#ifndef metal_common_h
#define metal_common_h

#include "binding_limits.h"
#include "../common.h"
#include "../../api/adapter_internal.h"
#include "../../api/buffer_internal.h"
#include "../../api/cmdqueue_internal.h"
#include "../../api/device_internal.h"
#include "../../api/frame_internal.h"
#include "../../api/instance_internal.h"
#include "../../api/library_internal.h"
#include "../../api/memory_internal.h"
#include "../../api/query_internal.h"
#include "../../api/ray_internal.h"
#include "../../api/sampler_internal.h"
#include "../../api/surface_internal.h"
#include "../../api/swapchain_internal.h"
#include "../../api/texture_internal.h"
#include "../surface_apple.h"

#include <stdatomic.h>

#if defined(__APPLE__) && defined(__OBJC__)
#import <TargetConditionals.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/CAMetalLayer.h>
#import <dispatch/dispatch.h>
#import <os/lock.h>

#if !TARGET_OS_SIMULATOR \
    && defined(__MAC_26_0) && defined(__IPHONE_26_0)
#  define MT_HAS_METAL4 1
#else
#  define MT_HAS_METAL4 0
#endif

#if defined(__MAC_26_0) && defined(__IPHONE_26_0)
#  define MT_HAS_COMMAND_BARRIERS 1
#else
#  define MT_HAS_COMMAND_BARRIERS 0
#endif

/* discard stage tokens entirely when compiling against an older sdk. */
#if MT_HAS_COMMAND_BARRIERS
#  define MT_ENCODER_STAGES(stages) ((uint64_t)(stages))
#else
#  define MT_ENCODER_STAGES(stages) UINT64_C(0)
#endif

typedef CALayer GPUViewLayer;

#if TARGET_OS_IOS
#import <UIKit/UIKit.h>
typedef UIView GPUViewHandle;
#elif TARGET_OS_MAC
#import <AppKit/AppKit.h>
typedef NSView GPUViewHandle;
#else
#error "Unsupported platform"
#endif

@class GPUSwapchainObjc;

typedef enum MTCommandMode {
  MTCommandModeClassic = 0,
  MTCommandMode4
} MTCommandMode;

typedef struct MTTextureViewPoolPage MTTextureViewPoolPage;

typedef struct GPUAdapterMT {
  id<MTLDevice>           device;
  MTLReadWriteTextureTier storageTier;
  os_unfair_lock          subgroupLock;
  GPUSampleCountFlags     sampleCounts;
  uint32_t                subgroupMatrixProfiles;
  uint32_t                minSubgroupSize;
  uint32_t                maxSubgroupSize;
  bool                    float32Filterable;
  bool                    msaa32Supported;
  bool                    wideFloatMSAA;
  bool                    depth24Supported;
  bool                    depth32StencilFilterable;
  bool                    appleFamily1;
  bool                    appleFamily2;
  bool                    sparseTextures;
  bool                    tensorUnits;
  bool                    bcSupported;
  bool                    subgroupProbed;
  bool                    subgroupReductions;
  bool                    subgroupRelative;
  bool                    subgroupMatrixProbed;
  bool                    subgroups;
} GPUAdapterMT;

enum {
  MT_TRANSFER_SLOT_COUNT  = 8u, /* staging made when first used: past the first few only in a burst */
  MT_RESIDENCY_CACHE_SIZE = 64u  /* a command buffer's residency set's first capacity */
};

typedef struct GPUSwapchainMetal {
  CAMetalLayer  *layer;
  void          *objc;
  id             residencySet;   /* the layer's (Metal 4): on residencyQueue, the queue that presents */
  id             residencyQueue;
  GPUFrame       frame;
  GPUTexture     target;
  GPUTextureView targetView;
  bool           frameActive;
  bool           presentsWithTransaction;
  void          *shown;          /* appleWatchView's: its window isn't shown (macOS), its scene is in the background (iOS) */
} GPUSwapchainMetal;

typedef struct MTResourcePool MTResourcePool;
typedef struct MTImports      MTImports;

typedef struct GPUDeviceMT {
  id<MTLDevice>          device;
  id                     compiler;
  NSURL                 *shaderDirectory;
  id                     computeArchive;
  id                     textureViewPlaceholder;
  MTTextureViewPoolPage *textureViewPools;
  GPUQueue             **createdQueues;
  MTResourcePool        *resourcePool; /* NULL: every resource its own allocation */
  MTImports             *imports;      /* NULL: command buffers name imported memory */
  os_unfair_lock         textureViewPoolLock;
  uint32_t               nCreatedQueues;
  MTCommandMode          commandMode;
  _Atomic(uint64_t)      hangLimitNs; /* GPURuntimeConfig's, 0: off */
} GPUDeviceMT;

/* small buffers and textures placed in pooled heaps (impl/pool.m); nil: the
 * caller makes its own allocation */

GPU_HIDE void           mt_initResourcePool(GPUDeviceMT *deviceMT);
GPU_HIDE void           mt_trimResourcePool(GPUDeviceMT *deviceMT, bool keepNewest);
GPU_HIDE void           mt_trimDevice(GPUDevice *__restrict device, GPUTrimFlags flags);
GPU_HIDE void           mt_destroyResourcePool(GPUDeviceMT *deviceMT);
GPU_HIDE id<MTLBuffer>  mt_poolBuffer(GPUDeviceMT *deviceMT, NSUInteger length, bool *outHeld);
GPU_HIDE id<MTLTexture> mt_poolTexture(GPUDeviceMT *deviceMT, MTLTextureDescriptor *desc, GPUFormat format);
GPU_HIDE id             mt_poolResidencySet(GPUDeviceMT *deviceMT);
GPU_HIDE void           mt_askPool(GPUDeviceMT *deviceMT);
GPU_HIDE bool           mt_poolHolds(GPUDeviceMT *deviceMT, id heap);
GPU_HIDE void           mt_poolResident(GPUDeviceMT *deviceMT);

/* imported memory kept resident on every queue (impl/imported.m) */

#if MT_HAS_METAL4
GPU_HIDE void           mt_initImports(GPUDeviceMT *deviceMT);
GPU_HIDE void           mt_destroyImports(GPUDeviceMT *deviceMT);
GPU_HIDE id             mt_useImported(GPUDeviceMT *deviceMT, GPUBuffer *buffer, uint64_t command);

/* element types of tensors (impl/tensor.m), false for one this system does not have */

GPU_HIDE
bool
mt_tensorDataType(GPUTensorDataTypeEXT type, MTLTensorDataType *outNative) API_AVAILABLE(macos(26.0), ios(26.0));

GPU_HIDE
bool
mt_tensorElement(MTLTensorDataType native, GPUTensorDataTypeEXT *outType) API_AVAILABLE(macos(26.0), ios(26.0));
#endif

typedef struct MTShaderFunction {
  id<MTLFunction>           function;
  id<MTLLibrary>            library;
  NSString                 *name;
  MTLFunctionConstantValues *constants;
} MTShaderFunction;

typedef struct MTComputePipelineDesc {
  id<MTLFunction> function;
  id              function4;
  NSArray        *intersectionFunctions;
  NSArray        *intersectionFunctions4;
} MTComputePipelineDesc;

typedef struct MTRenderPipelineDesc {
  id       classic;
  id       vertexFunction;
  id       fragmentFunction;
  id       taskFunction;
  id       meshFunction;
  NSArray *vertexIntersectionFunctions;
  NSArray *fragmentIntersectionFunctions;
  NSArray *vertexIntersectionFunctions4;
  NSArray *fragmentIntersectionFunctions4;
} MTRenderPipelineDesc;

typedef struct GPUTextureMT {
  id<MTLTexture> texture;
  id<MTLTexture> stencilCopyView;
} GPUTextureMT;

typedef struct MTTextureViewSlot {
  MTTextureViewPoolPage *page;
  uint32_t               index;
} MTTextureViewSlot;

typedef struct GPUHeapMT {
  id<MTLHeap> heap;
} GPUHeapMT;

typedef struct GPUAccelerationStructureMT {
  id<MTLAccelerationStructure>        structure;
  id<MTLBuffer>                       instanceBuffer;
  NSMutableArray                     *classicGeometry;
  NSMutableArray                     *modernGeometry;
  NSMutableArray                     *children;
  MTLAccelerationStructureDescriptor *classicDescriptor;
  id                                  modernDescriptor;
  uint64_t                            instanceCapacity;
} GPUAccelerationStructureMT;

typedef struct MTIntersectionFunctionTable {
  id<MTLIntersectionFunctionTable> table;
  id<MTLBuffer>                    buffers[MT_BIND_GROUP_BUFFER_COUNT];
  uint32_t                         bufferMask;
  GPUShaderStageFlags              stage;
} MTIntersectionFunctionTable;

typedef struct MTArgumentState {
  id       table;
  uint64_t addresses[MT_ARGUMENT_BUFFER_COUNT]; /* what the slots in bufferMask hold */
  uint64_t textureMask[2];
  uint32_t bufferMask;
  uint32_t staleMask; /* slots an earlier compute pass set (mt_clearStaleAddresses) */
  uint32_t resourceMask;
  uint16_t samplerMask;
} MTArgumentState;

typedef struct MTUploadChunk {
  id<MTLBuffer>         buffer;
  struct MTUploadChunk *next;
  uint64_t              capacity;
  uint64_t              offset;
} MTUploadChunk;

typedef struct MTTransferSlot {
  id<MTLBuffer>             staging;
  id<MTLCommandBuffer>      command;
  id<MTLBlitCommandEncoder> blit;
  dispatch_semaphore_t      done;     /* signaled once per batch: by its handler or the queue's loss */
  uint64_t                  capacity;
  uint64_t                  used;
  uint64_t                  signal;   /* Metal 4: the transfer timeline value the batch signals */
  GPUResult                 result;   /* what the batch came to, once done is signaled */
  atomic_bool               inFlight; /* committed; cleared by whichever of the two comes first */
  bool                      pending;
  bool                      watched;  /* in flight under a hang limit */
} MTTransferSlot;

typedef struct MTRenderPassColorState {
  id                 texture;
  id                 resolveTexture;
  MTLLoadAction      loadAction;
  MTLStoreAction     storeAction;
  GPUClearColorValue clearColor;
  GPUFormat          format;
  bool               valid;
} MTRenderPassColorState;

typedef struct MTRenderPass {
  MTLRenderPassDescriptor *classic;
  id                       modern;
  id                       visibilityResultBuffer;
  id                       rasterizationRateMap;
  MTRenderPassColorState   colorAttachments[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS];
  uint32_t                 width;
  uint32_t                 height;
  uint32_t                 colorAttachmentCount;
  uint32_t                 tileWidth;
  uint32_t                 tileHeight;
  uint32_t                 imageblockSampleLength;
  uint32_t                 threadgroupMemoryLength;
  bool                     depthAttachmentActive;
  bool                     stencilAttachmentActive;
  bool                     hasResources;
} MTRenderPass;

typedef struct MTRenderEncoder {
  id<MTLRenderCommandEncoder> classic;
  id                          modern;
  MTArgumentState            *vertexArguments;
  MTArgumentState            *fragmentArguments;
  MTArgumentState            *tileArguments;
  MTArgumentState            *taskArguments;
  MTArgumentState            *meshArguments;
  id                          vertexIntersectionTables[MT_BIND_GROUP_BUFFER_COUNT];
  id                          fragmentIntersectionTables[MT_BIND_GROUP_BUFFER_COUNT];
  uint32_t                    width;
  uint32_t                    height;
  uint32_t                    vertexIntersectionTableMask;
  uint32_t                    fragmentIntersectionTableMask;
} MTRenderEncoder;

typedef struct MTRenderPipelineState {
  id<MTLRenderPipelineState> render;
  id<MTLDepthStencilState>   depthStencil;
  bool                       mesh;
  bool                       task;
} MTRenderPipelineState;

typedef struct MTComputeEncoder {
  id<MTLComputeCommandEncoder> classic;
  id                           modern;
  MTArgumentState             *arguments;
  id                           intersectionTables[MT_BIND_GROUP_BUFFER_COUNT];
  uint32_t                     intersectionTableMask;
} MTComputeEncoder;

typedef struct MTCopyEncoder {
  id<MTLBlitCommandEncoder> classic;
  id                        modern;
} MTCopyEncoder;

typedef struct MTRayQueryEncoder {
  id<MTLAccelerationStructureCommandEncoder> classic;
  id                                         modern;
  bool                                       hasBuild;
} MTRayQueryEncoder;

typedef struct MTCommandBuffer MTCommandBuffer;

typedef struct MTCommandQueue {
  id<MTLCommandQueue> classic;
  id<MTLCommandQueue> upload;
  id                  modern;
  id                  commitOptions;
  id                  poolResidency; /* the resource pool's set, on every commit here (addResidencySet) */
  dispatch_group_t    inFlightGroup;
  MTCommandBuffer    *commands;
  MTCommandBuffer    *freeCommands;
  MTTransferSlot      transferSlots[MT_TRANSFER_SLOT_COUNT];
  os_unfair_lock      poolLock;
  os_unfair_lock      submitLock;
  /* a slot's staging against GPUTrimDevice: whoever writes through the queue
   * takes it where a batch begins or ends, the trim only tries it */
  os_unfair_lock      transferLock;
  MTCommandMode       mode;
  uint32_t            activeTransferSlot;
  uint32_t            nextTransferSlot;
  uint32_t            transfersSinceLarge; /* transfer batches begun since one needed large staging */
  bool                transferOpen;
  bool                transferPending; /* Metal 4 commits since the last transfer event */
  bool                pendingSparseBarrier;
  bool                shaderValidation;

  /* barriers chain as in Vulkan: per MTLStage bit, the stages earlier barriers
   * made that stage wait on, added to a later barrier's source stages; and a
   * barrier a command buffer left pending at commit, for the next encoder */
  uint64_t            stageChains[64];
  uint64_t            carriedAfterStages;
  uint64_t            carriedBeforeStages;
  uint64_t            carriedVisibility;

  id<MTLSharedEvent>   transferEvent;
  uint64_t            transferValue;

  /* the system gave up on the queue (a GPU timeout, GPU access taken away):
   * what was in flight is abandoned, nothing submitted after runs */
  atomic_bool         lost;

  /* the hang limit's watch: work submitted under a limit counts in watched;
   * the oldest runs from progressNs (the queue's last completion, or the
   * submit that found nothing watched in flight). The timer is set only
   * while watched work is in flight, at most once a limit's time */
  dispatch_source_t    hangTimer;     /* made at the first watched submit */
  dispatch_semaphore_t hangTimerGone; /* its cancel handler ran */
  _Atomic(uint64_t)    progressNs;
  atomic_uint          watched;
  bool                 hangArmed;     /* under poolLock: the timer is set */
} MTCommandQueue;

/* a semaphore value a command buffer signals: released from the CPU when the
 * command buffer fails, so what waits for it on other queues goes on */
typedef struct MTSignal {
  id<MTLSharedEvent> event;
  uint64_t           value;
} MTSignal;

struct MTCommandBuffer {
  id<MTLCommandBuffer>                   classic;
  id                                     modern;
  id                                     allocator;
  id                                     completed; /* Metal 4: the handler every commit of it takes */
  id                                     residency;
  id                                     lastResidencyAllocation;
  id                                     previousResidencyAllocation;
  id<CAMetalDrawable>                    drawable;
  id<CAMetalDrawable>                    feedbackDrawable;
  GPUSwapchainMetal                     *presentSwapchain; /* drawable's: its layer's residency set */
  MTCommandQueue                        *owner;
  uint64_t                               serial; /* of this use of it, never 0 and never repeated */
  MTCommandBuffer                       *next;
  MTCommandBuffer                       *poolNext;
  MTUploadChunk                         *uploads;
  void                                 **residencySeen; /* allocations met: open-addressed, at most half full */
  MTArgumentState                        vertexArguments;
  MTArgumentState                        fragmentArguments;
  MTArgumentState                        tileArguments;
  MTArgumentState                        taskArguments;
  MTArgumentState                        meshArguments;
  MTArgumentState                        computeArguments;
  GPURenderPassDesc                      renderPass;
  MTRenderPass                           renderPassState;
  GPURenderPassEncoder                   renderEncoder;
  MTRenderEncoder                        renderState;
  GPUComputePassEncoder                  computeEncoder;
  MTComputeEncoder                       computeState;
  GPUTransferPassEncoder                 copyEncoder;
  MTCopyEncoder                          copyState;
  GPUAccelerationStructurePassEncoderEXT rayQueryEncoder;
  MTRayQueryEncoder                      rayQueryState;
  GPUCommandBuffer                       commandBuffer;
  uint64_t                               pendingAfterStages;
  uint64_t                               pendingBeforeStages;
  uint64_t                               pendingVisibility;
  uint64_t                               groupAfterStages;  /* Metal 4: barriers since the last pass */
  uint64_t                               groupBeforeStages;
  uint64_t                               groupVisibility;
  uint64_t                               waitedAfterStages; /* what the compute encoder's later work waits for already */
  uint64_t                               waitedBeforeStages;
  uint64_t                               waitedVisibility;
  id                                     openCompute; /* Metal 4: a compute pass's encoder kept open for the next */
  MTTextureViewSlot                     *heldViews;   /* view slots bound here: given back once the GPU is done */
  id                                    *heldObjects; /* sampler states bound here: released then too */
  uint32_t                               heldViewCount;
  uint32_t                               heldViewCapacity;
  uint32_t                               heldObjectCount;
  uint32_t                               heldObjectCapacity;
  uint32_t                               residencyAllocationCount;
  uint32_t                               residencySeenCapacity;
  uint32_t                               residencyEntries; /* in its own set: a pool heap is on the queue's */
  MTSignal                              *signals;     /* GPUQueueSubmitEx's, on the last of its buffers */
  MTCommandBuffer                       *abandonedNext;
  uint32_t                               signalCount;
  uint32_t                               signalCapacity;
  MTCommandMode                          mode;
  atomic_bool                            completionReady; /* in flight; cleared by its handler or the queue's loss */
  bool                                   abandoned;   /* with its queue: Metal may still hold it, never reused */
  bool                                   watched;     /* in flight under a hang limit */
  bool                                   refreshModern;
  bool                                   openOrdered; /* a barrier since made its later dispatches wait */
};

typedef struct MTQuerySet {
  id<MTLCounterSampleBuffer> classic;
  id<MTLBuffer>              visibility;
  id                         modern;
  MTCommandMode              mode;
} MTQuerySet;

GPU_HIDE
MTLPixelFormat
mt_format(GPUFormat format);

GPU_HIDE
GPUResult
mt_commandFailed(GPUQueue *__restrict queue, NSError *__restrict error);

GPU_HIDE
void
mt_vertexBuffer(GPURenderPassEncoder *rce,
                GPUBuffer            *buffer,
                uint64_t              offset,
                uint32_t              index);

GPU_HIDE
void
mt_fragmentBuffer(GPURenderPassEncoder *rce,
                  GPUBuffer            *buffer,
                  uint64_t              offset,
                  uint32_t              index);

GPU_HIDE
GPUResult
mt_wrapBuffer(GPUDevice                 *device,
              const GPUBufferCreateInfo *info,
              id<MTLBuffer>              nativeBuffer,
              GPUBuffer                **outBuffer);

GPU_HIDE
void
mt_destroyBuffer(GPUBuffer *buff);

GPU_HIDE
GPUResult
mt_createTextureDescriptor(GPUDevice                  *device,
                           const GPUTextureCreateInfo *info,
                           MTLStorageMode              storageMode,
                           MTLTextureDescriptor      **outDesc,
                           MTLPixelFormat             *outStencilCopyFormat);

GPU_HIDE
GPUResult
mt_wrapTexture(GPUDevice                  *device,
               const GPUTextureCreateInfo *info,
               id<MTLTexture>              nativeTexture,
               MTLPixelFormat              stencilCopyFormat,
               GPUTexture                **outTexture);

GPU_HIDE
GPUResult
mt_createTexture(GPUDevice                  *device,
                 const GPUTextureCreateInfo *info,
                 GPUTexture                **outTexture);

GPU_HIDE
void
mt_destroyTexture(GPUTexture *texture);

GPU_HIDE
GPUFormat
mt_formatFromNative(MTLPixelFormat format);

GPU_HIDE
id<MTLTexture>
mt_nativeTexture(GPUTexture *texture);

GPU_HIDE
id<MTLTexture>
mt_copyTexture(GPUTexture      *texture,
               GPUTextureAspect aspect);

GPU_HIDE
MTLBlitOption
mt_copyOption(GPUFormat        format,
              GPUTextureAspect aspect);

GPU_HIDE
bool
mt_prepareArgumentState(GPUCommandBuffer *cmdb,
                        MTArgumentState  *state,
                        bool              keepAddresses,
                        const char       *label);

GPU_HIDE
void
mt_useAllocation(GPUCommandBuffer *cmdb, id allocation);

#if MT_HAS_METAL4
/* once a command buffer: the buffer is resident for it and outlives it */
GPU_HIDE
void
mt_meetBuffer(GPUCommandBuffer *cmdb, MTCommandBuffer *native, GPUBuffer *buffer);
#endif

static inline void
mt_useTextureAllocation(GPUCommandBuffer *cmdb, GPUTexture *texture) {
  if (texture && !texture->_memoryless)
    mt_useAllocation(cmdb, mt_nativeTexture(texture));
}

GPU_HIDE
void
mt_setArgumentBuffer(GPUCommandBuffer *cmdb,
                     MTArgumentState  *state,
                     GPUBuffer        *buffer,
                     uint64_t          offset,
                     uint32_t          index);

GPU_HIDE
void
mt_setArgumentTexture(GPUCommandBuffer *cmdb,
                      MTArgumentState  *state,
                      GPUTextureView   *view,
                      uint32_t          index);

/* a texel buffer's texture (a texture-buffer view of the buffer's range) in an argument table */
GPU_HIDE
void
mt_setArgumentTexel(GPUCommandBuffer *cmdb,
                    MTArgumentState  *state,
                    id                texture,
                    GPUBuffer        *buffer,
                    uint32_t          index);

GPU_HIDE
void
mt_computeTexel(GPUComputePassEncoder *enc, id texture, GPUBuffer *buffer, uint32_t index);

/* the vertex, fragment, task and mesh stages in stages, or the tile stage alone */
GPU_HIDE
void
mt_rceSetTexel(GPURenderPassEncoder *rce, GPUShaderStageFlags stages, bool tile, id texture, GPUBuffer *buffer,
               uint32_t index);

/* the formats Metal reads through texture buffers */
GPU_HIDE
bool
mt_texelBufferFormat(GPUFormat format);

GPU_HIDE
void
mt_setArgumentSampler(GPUCommandBuffer *cmdb,
                      MTArgumentState  *state,
                      GPUSampler      *sampler,
                      uint32_t         index);

/* kept (retained) until the command buffer's work is done: what a Metal 4
 * encoder is given, which it doesn't retain itself */
GPU_HIDE
void
mt_holdObject(GPUCommandBuffer *cmdb, id object);

GPU_HIDE
void
mt_setArgumentAccelerationStructure(GPUCommandBuffer            *cmdb,
                                    MTArgumentState             *state,
                                    GPUAccelerationStructureEXT *structure,
                                    uint32_t                     index);

GPU_HIDE
void
mt_useComputeRayResources(id<MTLComputeCommandEncoder> encoder,
                          GPUAccelerationStructureMT  *structure);

GPU_HIDE
void
mt_useRenderRayResources(id<MTLRenderCommandEncoder> encoder,
                         GPUAccelerationStructureMT *structure,
                         MTLRenderStages             stages);

GPU_HIDE
bool
mt_reserveUpload(GPUCommandBuffer *cmdb,
                 uint64_t          sizeBytes,
                 uint64_t          alignment,
                 id<MTLBuffer>    *outBuffer,
                 uint64_t         *outOffset);

GPU_HIDE
bool
mt_uploadConstants(GPUCommandBuffer *cmdb,
                   const void       *data,
                   uint32_t          sizeBytes,
                   uint64_t         *outAddress);

GPU_HIDE
GPUResult
mt_beginTransfer(GPUQueue                  *queue,
                 uint64_t                   sizeBytes,
                 id<MTLBlitCommandEncoder> *outBlit,
                 id<MTLBuffer>             *outStaging,
                 uint64_t                  *outOffset);

GPU_HIDE
GPUResult
mt_flushTransfers(GPUQueue *queue, bool wait);

GPU_HIDE
GPUResult
mt_waitCommandQueueIdle(GPUQueue *queue);

GPU_HIDE
uint64_t
mt_stageMask(GPUPipelineStageMask stages);

GPU_HIDE
void
mt_applyPendingBarrier(GPUCommandBuffer *cmdb,
                       id                encoder,
                       uint64_t          encoderStages);

/* a barrier's source stages with what the queue's earlier barriers chained
 * onto them; records what its destination stages now wait on */

GPU_HIDE
uint64_t
mt_chainBarrierStages(MTCommandQueue *queue, uint64_t afterStages, uint64_t beforeStages);

/* at commit: a barrier still pending goes to the queue's next encoder */

GPU_HIDE
void
mt_carryPendingBarrier(GPUCommandBuffer *cmdb);

/* Metal 4, before another encoder starts and at commit: the compute encoder
 * kept open ended, and the barriers recorded since the last encoder as one
 * barrier on an encoder of their own */

GPU_HIDE
void
mt_flushPendingBarrier(GPUCommandBuffer *cmdb);

/* Metal 4: compute passes with a barrier between them that orders dispatches
 * share one encoder (an encoder costs the driver far more than a barrier);
 * passes with none keep encoders of their own, free to overlap as before */

GPU_HIDE
id
mt_reuseOpenEncoder(GPUCommandBuffer *cmdb, bool labelled);

GPU_HIDE
void
mt_closeOpenEncoder(MTCommandBuffer *native);

#if MT_HAS_METAL4
/* the barriers since the last pass, on a new encoder before its work: its
 * stages wait, as do later encoders, which don't wait for this one's work */
GPU_HIDE
void
mt_orderEncoder(MTCommandBuffer *native, id encoder, uint64_t stages);
#endif

GPU_HIDE
void
mt_destroyCommandBufferState(MTCommandBuffer *native);

GPU_HIDE
void
mt_recycleCommandBuffer(GPUCommandBuffer *cmdb);

GPU_HIDE
void
mt_trimCommandBuffers(GPUDeviceMT *deviceMT, MTCommandQueue *queue);

GPU_HIDE
void
mt_trimTransfers(GPUQueue *queue);

static inline MTCommandQueue*
mt_commandQueue(GPUQueue *queue) {
  return queue ? queue->_priv : NULL;
}

static inline MTCommandBuffer*
mt_commandBuffer(GPUCommandBuffer *cmdb) {
  return cmdb ? cmdb->_priv : NULL;
}

static inline id<MTLCommandBuffer>
mt_classicCommandBuffer(GPUCommandBuffer *cmdb) {
  MTCommandBuffer *native;

  native = mt_commandBuffer(cmdb);

  return native ? native->classic : nil;
}

static inline id
mt_modernCommandBuffer(GPUCommandBuffer *cmdb) {
  MTCommandBuffer *native;

  native = mt_commandBuffer(cmdb);

  return native ? native->modern : nil;
}

static inline bool
mt_commandBufferIsModern(GPUCommandBuffer *cmdb) {
  MTCommandBuffer *native;

  native = mt_commandBuffer(cmdb);

  return native && native->mode == MTCommandMode4;
}

#if MT_HAS_METAL4
/* the buffer names the last command buffer it met. two recorded at once may
 * take turns in it: the slow path then finds it was seen */
static inline void
mt_useBuffer(GPUCommandBuffer *cmdb, GPUBuffer *buffer) {
  MTCommandBuffer *native;

  native = mt_commandBuffer(cmdb);
  if (native && __atomic_load_n(&buffer->_metBy, __ATOMIC_RELAXED) != native->serial)
    mt_meetBuffer(cmdb, native, buffer);
}

/* a slot that holds the address already keeps it: the call costs the driver
 * more than the compare */
static inline void
mt_setAddress(MTArgumentState *state, uint64_t address, uint32_t index) {
  uint32_t slot;

  slot              = 1u << index;
  state->staleMask &= ~slot;
  if ((state->bufferMask & slot) && state->addresses[index] == address)
    return;

  if (@available(macOS 26.0, iOS 26.0, *))
    [(id<MTL4ArgumentTable>)state->table setAddress:address atIndex:index];
  state->addresses[index] = address;
  state->bufferMask      |= slot;
  state->resourceMask    &= ~slot;
}

/* a resource id took the slot over */
static inline void
mt_noteResource(MTArgumentState *state, uint32_t index) {
  uint32_t slot;

  slot                 = 1u << index;
  state->resourceMask |= slot;
  state->bufferMask   &= ~slot;
  state->staleMask    &= ~slot;
}
#endif

static GPU_INLINE void
mt_setArgumentBufferFast(GPUCommandBuffer *cmdb,
                         MTArgumentState  *state,
                         GPUBuffer        *buffer,
                         uint64_t          offset,
                         uint32_t          index) {
#if MT_HAS_METAL4
  if (@available(macOS 26.0, iOS 26.0, *)) {
    mt_setAddress(state, buffer->_gpuAddress + offset, index);
    mt_useBuffer(cmdb, buffer);
  }
#else
  GPU__UNUSED(cmdb);
  GPU__UNUSED(state);
  GPU__UNUSED(buffer);
  GPU__UNUSED(offset);
  GPU__UNUSED(index);
#endif
}

#endif
#endif /* metal_common_h */
