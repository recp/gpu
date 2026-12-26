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

#ifndef dx12_common_h
#define dx12_common_h

#include "../common.h"
#include "buffer_range.h"
#include "../../api/adapter_internal.h"
#include "../../api/buffer_internal.h"
#include "../../api/cmdqueue_internal.h"
#include "../../api/descr/descriptor_internal.h"
#include "../../api/device_internal.h"
#include "../../api/execution_graph_internal.h"
#include "../../api/frame_internal.h"
#include "../../api/instance_internal.h"
#include "../../api/library_internal.h"
#include "../../api/memory_internal.h"
#include "../../api/ray_internal.h"
#include "../../api/render/pipeline_internal.h"
#include "../../api/sampler_internal.h"
#include "../../api/sampler_feedback_internal.h"
#include "../../api/surface_internal.h"
#include "../../api/swapchain_internal.h"
#include "../../api/texture_internal.h"

#include <dxgi1_6.h>
#include <d3d12.h>

#if defined(__ID3D12GraphicsCommandList10_INTERFACE_DEFINED__) \
    && defined(__ID3D12StateObjectProperties1_INTERFACE_DEFINED__) \
    && defined(__ID3D12WorkGraphProperties_INTERFACE_DEFINED__)
#  define GPU_DX12_HAS_EXECUTION_GRAPHS 1
#else
#  define GPU_DX12_HAS_EXECUTION_GRAPHS 0
#endif

#if defined(__ID3D12Device8_INTERFACE_DEFINED__)
#  define GPU_DX12_HAS_SAMPLER_FEEDBACK 1
#else
#  define GPU_DX12_HAS_SAMPLER_FEEDBACK 0
#endif

#define GPU_DX12_PUSH_CONSTANT_REGISTER_SPACE_HLSL "space4"

enum {
  GPU_DX12_PUSH_CONSTANT_REGISTER_SPACE = GPU_ENCODER_MAX_BIND_GROUPS
};

_Static_assert(GPU_DX12_PUSH_CONSTANT_REGISTER_SPACE == 4u,
               "update the HLSL push-constant register space literal");

#define DXCHECK(D) \
  hr = D; \
  if (FAILED(hr)) { \
    goto err; \
  }

#if !GPU_BUILD_WITH_DEBUG_MARKERS
#  define dx12_beginDebugEvent(device, commandList, label) false
#  define dx12_endDebugEvent(device, commandList) ((void)0)
#  define dx12_setCommandListName(device, commandList, label) ((void)0)
#endif

typedef struct GPUAdapterDX12 {
  /* IDXGIAdapter1*dxgiAdapter; */
  IUnknown                        *dxgiAdapter;
  ID3D12Device                    *capabilityDevice;
  GPUSubgroupMatrixPropertiesEXT  *subgroupMatrixProperties;
  DXGI_ADAPTER_DESC1               desc1;
  SRWLOCK                          capabilityLock;
  SRWLOCK                          formatCapsLock;
  SRWLOCK                          subgroupMatrixLock;
  GPUShadingRateFlagsEXT           vrsRates;
  GPUShadingRateCombinerFlagsEXT   vrsCombiners;
  D3D12_VARIABLE_SHADING_RATE_TIER vrsTier;
  D3D12_TILED_RESOURCES_TIER       tiledResourcesTier;
  D3D_SHADER_MODEL                 shaderModel;
  LONG                             capabilityState;
  LONG                             subgroupMatrixState;
  uint32_t                         dxcTargetProfile;
  uint32_t                         samplerFeedbackTier;
  uint32_t                         minSubgroupSize;
  uint32_t                         maxSubgroupSize;
  uint32_t                         subgroupMatrixPropertyCount;
  uint32_t                         vrsTileSize;
  char                             name[256];
  bool                             isWarp;
  bool                             formatCapsReady;
  bool                             subgroups;
  bool                             shaderF16;
  bool                             atomic64;
  bool                             descriptorIndexing;
  bool                             bindless;
  bool                             meshShader;
  bool                             rayQuery;
  bool                             rayTracingPipeline;
  bool                             shaderReorder;
  bool                             executionGraph;
  GPUFormatCapabilities            formatCaps[GPU_FORMAT_COUNT];
} GPUAdapterDX12;

typedef struct GPUDescriptorHeapDX12 {
  ID3D12DescriptorHeap *heap;
  uint64_t             *used;
  uint32_t              descriptorSize;
  uint32_t              capacity;
  uint32_t              searchOffset;
} GPUDescriptorHeapDX12;

#if GPU_BUILD_WITH_DEBUG_MARKERS
typedef void (WINAPI *DX12PixBeginEventFn)(ID3D12GraphicsCommandList *commandList,
                                           UINT64                     color,
                                           PCSTR                      label);
typedef void (WINAPI *DX12PixEndEventFn)(ID3D12GraphicsCommandList *commandList);
#endif

typedef struct GPUClearContextDX12  GPUClearContextDX12;
typedef struct GPUClearPipelineDX12 GPUClearPipelineDX12;

/* a buffer's or texture's range of a pooled heap (impl/pool.c) */
typedef struct DX12PoolRange {
  struct GPUSubAllocator *pool; /* NULL: not pooled */
  struct GPUSubBlock     *block;
  uint64_t                offset;
  uint64_t                size;
} DX12PoolRange;

typedef struct GPUDeviceDX12 {
  struct GPUSubAllocator          *resourcePool; /* NULL: every resource committed */
  ID3D12Device                    *d3dDevice;
  ID3D12Device2                   *d3dDevice2;
  ID3D12Device5                   *d3dDevice5;
#if GPU_DX12_HAS_SAMPLER_FEEDBACK
  ID3D12Device8                   *d3dDevice8;
#endif
  ID3D12CommandSignature          *drawSignature;
  ID3D12CommandSignature          *drawIndexedSignature;
  ID3D12CommandSignature          *dispatchSignature;
  GPUQueue                       **createdQueues;
  HMODULE                          dxcModule;
#if GPU_BUILD_WITH_DEBUG_MARKERS
  HMODULE                          pixModule;
  DX12PixBeginEventFn              pixBeginEvent;
  DX12PixEndEventFn                pixEndEvent;
#endif
  GPUDescriptorHeapDX12            resourceDescriptors;
  GPUDescriptorHeapDX12            samplerDescriptors;
  GPUDescriptorHeapDX12            rtvDescriptors;
  GPUDescriptorHeapDX12            dsvDescriptors;
  SRWLOCK                          descriptorLock;
  D3D_ROOT_SIGNATURE_VERSION       rootSignatureVersion;
  D3D_SHADER_MODEL                 shaderModel;
  D3D12_RESOURCE_HEAP_TIER         resourceHeapTier;
  D3D12_TILED_RESOURCES_TIER       tiledResourcesTier;
  uint32_t                         samplerFeedbackTier;
  uint32_t                         dxcTargetProfile;
  uint32_t                         uslTargetProfile;
  D3D12_VARIABLE_SHADING_RATE_TIER vrsTier;
  uint32_t                         nCreatedQueues;
  uint32_t                         vrsTileSize;
  bool                             enhancedBarriers;
  bool                             rovs; /* rasterizer-ordered views: USL's raster_order */
  bool                             dxcAvailable;
  bool                             subgroups;
  bool                             shaderF16;
  bool                             shaderF16Enabled;
  bool                             atomic64;
  bool                             atomic64Enabled;
  bool                             descriptorIndexing;
  bool                             bindless;
  bool                             meshShader;
  bool                             rayQuery;
  bool                             rayTracingPipeline;
  bool                             executionGraph;
  bool                             subgroupMatrix;
  bool                             subgroupMatrixEnabled;
  bool                             queryResultsReliable;
  bool                             stencilPlaneCopies;
  bool                             manualBlitFiltering;
  bool                             samplerTableOffsetsReliable;
  bool                             rootCbvSpacesReliable;
  GPURetireList                    retire; /* destroyed objects work may still use (api/retire) */
} GPUDeviceDX12;

typedef struct GPUQueueDX12     GPUQueueDX12;
typedef struct GPUSwapchainDX12 GPUSwapchainDX12;

typedef struct DX12ShaderCacheEntry {
  struct DX12ShaderCacheEntry *next;
  char                        *entry;
  void                        *data;
  SIZE_T                       size;
  GPUShaderStageFlags          stage;
  uint32_t                     constantCount;
  GPUConstant                  constants[];
} DX12ShaderCacheEntry;

typedef struct GPUShaderLibraryDX12 {
  DX12ShaderCacheEntry *cache;
  char                 *source;
  SRWLOCK               cacheLock;
  uint64_t              sourceSize;
  uint32_t              cacheCount;
  bool                  binary;
} GPUShaderLibraryDX12;

typedef struct DX12ShaderCode {
  void  *data;
  SIZE_T size;
  bool   owned;
} DX12ShaderCode;

typedef struct GPURootBindingDX12 {
  uint32_t            groupIndex;
  uint32_t            binding;
  uint32_t            rootParameter;
  GPUShaderStageFlags visibility;
  GPUBindingType      bindingType;
} GPURootBindingDX12;

typedef struct GPUDescriptorTableDX12 {
  uint32_t            rootParameter;
  uint32_t            descriptorCount;
  uint32_t            descriptorOffset;
  uint32_t            rangeCount;
  uint32_t            rangeOffset;
  uint32_t            nullOffset;
  GPUShaderStageFlags visibility;
} GPUDescriptorTableDX12;

typedef struct GPUPipelineLayoutDX12 {
  ID3D12RootSignature   *rootSignature;
  GPURootBindingDX12    *bindings;
  uint64_t               rootSignatureKey[2];
  uint32_t               bindingCount;
  uint32_t               rangeCount;
  uint32_t               rootParameterCount;
  uint32_t               groupCount;
  uint32_t               pushConstantRootParameter;
  uint32_t               pushConstantDwordCount;
  uint32_t               samplerDescriptorCount;
  uint32_t               groupOffsets[GPU_ENCODER_MAX_BIND_GROUPS + 1u];
  GPUDescriptorTableDX12 resourceTables[GPU_ENCODER_MAX_BIND_GROUPS];
  GPUDescriptorTableDX12 samplerTables[GPU_ENCODER_MAX_BIND_GROUPS];
  bool                   samplerTableBaseOnly;
} GPUPipelineLayoutDX12;

typedef struct GPUBindGroupDX12 {
  GPUDeviceDX12 *device;
  uint32_t       resourceOffset;
  uint32_t       resourceCount;
  uint32_t       samplerOffset;
  uint32_t       samplerCount;
  uint32_t       entryCount;
  uint32_t       dynamicOffsetCount;
  uint32_t       descriptorOffsets[];
} GPUBindGroupDX12;

_Static_assert(_Alignof(DX12DynamicBufferRange) <= _Alignof(uint32_t),
               "dynamic ranges follow the descriptor-offset tail");

typedef struct GPUSamplerFeedbackMapDX12 {
  GPUDeviceDX12        *device;
  ID3D12Resource       *resource;
  D3D12_RESOURCE_STATES state;
  uint32_t              descriptorOffset;
} GPUSamplerFeedbackMapDX12;

typedef struct GPUBufferDX12 {
  ID3D12Resource           *resource;
  DX12PoolRange             poolRange;
  GPURetired                retired;
  void                     *mapped;
  D3D12_GPU_VIRTUAL_ADDRESS gpuAddress;
  uint64_t                  sizeBytes;
  D3D12_RESOURCE_STATES     state;
  bool                      defaultHeap;
  bool                      sparse;
} GPUBufferDX12;

typedef struct GPUHeapDX12 {
  ID3D12Heap      *heap;
  D3D12_HEAP_TYPE  type;
  D3D12_HEAP_FLAGS flags;
} GPUHeapDX12;

typedef struct GPUAccelerationStructureDX12 {
  GPUDeviceDX12                  *device;
  ID3D12Resource                 *resource;
  ID3D12Resource                 *instanceBuffer;
  D3D12_RAYTRACING_GEOMETRY_DESC *geometries;
  void                           *instanceMapped;
  D3D12_GPU_VIRTUAL_ADDRESS       address;
  D3D12_GPU_VIRTUAL_ADDRESS       instanceAddress;
  uint64_t                        instanceCapacity;
  uint32_t                        geometryCapacity;
} GPUAccelerationStructureDX12;

typedef struct GPUAccelerationStructureEncoderDX12 {
  ID3D12GraphicsCommandList  *commandList;
  ID3D12GraphicsCommandList5 *commandList5;
  bool                        debugEventActive;
} GPUAccelerationStructureEncoderDX12;

typedef struct GPURayTracingPipelineDX12 {
  ID3D12StateObject           *stateObject;
  ID3D12StateObjectProperties *properties;
  ID3D12RootSignature         *rootSignature;
  wchar_t                    **groupExports;
  uint32_t                     groupCount;
} GPURayTracingPipelineDX12;

typedef struct GPUShaderTableDX12 {
  ID3D12Resource                            *resource;
  D3D12_GPU_VIRTUAL_ADDRESS_RANGE            rayGeneration;
  D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE miss;
  D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE hit;
  D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE callable;
} GPUShaderTableDX12;

typedef struct GPURayTracingEncoderDX12 {
  GPUDeviceDX12              *device;
  ID3D12GraphicsCommandList  *commandList;
  ID3D12GraphicsCommandList5 *commandList5;
  ID3D12RootSignature        *rootSignature;
  ID3D12DescriptorHeap       *resourceHeap;
  ID3D12DescriptorHeap       *samplerHeap;
  uint32_t                    resourceOffsets[GPU_ENCODER_MAX_BIND_GROUPS];
  uint32_t                    resourceOffsetMask;
  bool                        debugEventActive;
} GPURayTracingEncoderDX12;

typedef struct GPUTextureDX12 {
  ID3D12Resource        *resource;
  DX12PoolRange          poolRange;
  GPURetired             retired;
  D3D12_RESOURCE_STATES *states;
  D3D12_PACKED_MIP_INFO  packedMipInfo;
  D3D12_TILE_SHAPE       tileShape;
  D3D12_RESOURCE_STATES  state;
  uint32_t               mipLevelCount;
  uint32_t               arrayLayerCount;
  uint32_t               subresourceCount;
  uint32_t               planeCount;
  bool                   stateUniform;
  bool                   sparse;
} GPUTextureDX12;

typedef struct GPURenderPipelineDX12 {
  ID3D12PipelineState     *pipelineState;
  ID3D12RootSignature     *rootSignature;
  D3D12_PRIMITIVE_TOPOLOGY topology;
  uint32_t                 vertexBufferCount;
  bool                     mesh;
  uint32_t                 vertexStrides[D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT];
} GPURenderPipelineDX12;

typedef struct GPUComputePipelineDX12 {
  ID3D12PipelineState *pipelineState;
  ID3D12RootSignature *rootSignature;
} GPUComputePipelineDX12;

typedef struct GPUTextureViewDX12 {
  ID3D12Resource                  *resource;
  GPUDeviceDX12                   *device;
  D3D12_RESOURCE_STATES           *state;
  GPUTextureDX12                  *texture;
  D3D12_CPU_DESCRIPTOR_HANDLE      rtv;
  D3D12_CPU_DESCRIPTOR_HANDLE      dsv;
  D3D12_SHADER_RESOURCE_VIEW_DESC  srv;
  D3D12_UNORDERED_ACCESS_VIEW_DESC uav;
  uint32_t                         width;
  uint32_t                         height;
  uint32_t                         baseMip;
  uint32_t                         mipCount;
  uint32_t                         baseLayer;
  uint32_t                         layerCount;
  uint32_t                         subresource;
  uint32_t                         rtvOffset;
  uint32_t                         dsvOffset;
  bool                             hasSrv;
  bool                             hasUav;
  bool                             hasRtv;
  bool                             hasDsv;
  bool                             swapchain;
} GPUTextureViewDX12;

typedef struct GPURenderPassDX12 {
  GPUTextureViewDX12 *depthStencilView;
  GPUTextureViewDX12 *shadingRateView;
  GPUTextureViewDX12 *colorViews[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS];
  GPUTextureViewDX12 *resolveViews[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS];
  DXGI_FORMAT         resolveFormats[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS];
  float               clearColors[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS][4];
  float               clearDepth;
  GPULoadOp           loadOps[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS];
  GPUStoreOp          storeOps[GPU_RENDER_ENCODER_MAX_COLOR_ATTACHMENTS];
  GPULoadOp           depthLoadOp;
  GPUStoreOp          depthStoreOp;
  GPULoadOp           stencilLoadOp;
  GPUStoreOp          stencilStoreOp;
  uint32_t            colorCount;
  uint32_t            width;
  uint32_t            height;
  uint32_t            clearStencil;
  bool                depthHasStencil;
} GPURenderPassDX12;

typedef struct GPURenderEncoderDX12 {
  GPUDeviceDX12              *device;
  ID3D12GraphicsCommandList  *commandList;
  ID3D12GraphicsCommandList5 *commandList5;
  ID3D12GraphicsCommandList6 *commandList6;
  ID3D12GraphicsCommandList7 *commandList7;
  ID3D12RootSignature        *rootSignature;
  ID3D12DescriptorHeap       *resourceHeap;
  ID3D12DescriptorHeap       *samplerHeap;
  GPURenderPassDX12          *renderPass;
  GPURenderPipelineDX12      *pipeline;
  GPUBuffer                  *indexBuffer;
  GPUBuffer                  *vertexBuffers[D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT];
  uint64_t                    indexOffset;
  uint64_t                    vertexOffsets[D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT];
  GPUIndexType                indexType;
  uint32_t                    vertexBufferMask;
  uint32_t                    resourceOffsets[GPU_ENCODER_MAX_BIND_GROUPS];
  uint32_t                    resourceOffsetMask;
  bool                        indexBound;
  bool                        debugEventActive;
} GPURenderEncoderDX12;

typedef struct GPUComputeEncoderDX12 {
  GPUDeviceDX12                *device;
  ID3D12GraphicsCommandList    *commandList;
#if GPU_DX12_HAS_EXECUTION_GRAPHS
  ID3D12GraphicsCommandList10  *commandList10;
#endif
  ID3D12RootSignature          *rootSignature;
  ID3D12DescriptorHeap         *resourceHeap;
  ID3D12DescriptorHeap         *samplerHeap;
  GPUExecutionGraphEXT         *executionGraph;
  GPUExecutionGraphInstanceEXT *executionGraphInstance;
  uint32_t                      resourceOffsets[GPU_ENCODER_MAX_BIND_GROUPS];
  uint32_t                      resourceOffsetMask;
  bool                          debugEventActive;
} GPUComputeEncoderDX12;

typedef struct GPUCopyScratchDX12 {
  ID3D12Resource            *resource;
  struct GPUCopyScratchDX12 *next;
  uint64_t                   capacity;
  uint64_t                   offset;
  D3D12_RESOURCE_STATES      state;
} GPUCopyScratchDX12;

typedef struct GPUDescriptorAllocationDX12 {
  uint32_t offset;
  uint32_t count;
} GPUDescriptorAllocationDX12;

enum {
  GPU_DX12_INLINE_DESCRIPTOR_ALLOCATION_COUNT = 16u,
  GPU_DX12_DESCRIPTOR_ALLOCATION_CHUNK_COUNT  = 64u
};

typedef struct GPUDescriptorAllocationChunkDX12 {
  struct GPUDescriptorAllocationChunkDX12 *next;
  uint32_t                                 count;
  GPUDescriptorAllocationDX12              allocations[GPU_DX12_DESCRIPTOR_ALLOCATION_CHUNK_COUNT];
} GPUDescriptorAllocationChunkDX12;

typedef struct GPUCommandSamplerHeapDX12 {
  struct GPUCommandSamplerHeapDX12 *next;
  ID3D12DescriptorHeap             *heap;
  uint32_t                          capacity;
} GPUCommandSamplerHeapDX12;

typedef struct GPUExecutionGraphInputChunkDX12 GPUExecutionGraphInputChunkDX12;

enum {
  GPU_DX12_GRAPH_INIT_TRACK_COUNT = 8u
};

typedef struct GPUCommandBufferDX12 {
  GPUQueueDX12                          *owner;
  ID3D12CommandAllocator                *allocator;
  ID3D12GraphicsCommandList             *commandList;
#if GPU_DX12_HAS_SAMPLER_FEEDBACK
  ID3D12GraphicsCommandList1            *commandList1;
#endif
  ID3D12GraphicsCommandList5            *commandList5;
  ID3D12GraphicsCommandList6            *commandList6;
  ID3D12GraphicsCommandList7            *commandList7;
#if GPU_DX12_HAS_EXECUTION_GRAPHS
  ID3D12GraphicsCommandList10           *commandList10;
#endif
  ID3D12QueryHeap                       *frameTimeQueries;
  ID3D12Resource                        *frameTimeReadback;
  UINT64                                *frameTimeMapped;
  GPUSwapchainDX12                      *presentSwapchain;
  GPUCopyScratchDX12                    *copyScratch;
  GPUDescriptorAllocationChunkDX12      *descriptorAllocationChunks;
  GPUCommandSamplerHeapDX12             *samplerHeaps;
  GPUExecutionGraphInputChunkDX12       *graphInputChunks;
  GPUExecutionGraphInstanceEXT          *graphInitializations[GPU_DX12_GRAPH_INIT_TRACK_COUNT];
  struct GPUCommandBufferDX12           *next;
  struct GPUCommandBufferDX12           *poolNext;
  struct GPUCommandBufferDX12           *pendingNext;
  UINT64                                 fenceValue;
  uint64_t                               serial; /* its submit's (api/retire) */
  GPUCommandBuffer                       commandBuffer;
  GPURenderPassDesc                      renderPassDesc;
  GPURenderPassDX12                      renderPass;
  GPURenderPassEncoder                   renderEncoder;
  GPURenderEncoderDX12                   renderState;
  GPUComputePassEncoder                  computeEncoder;
  GPUComputeEncoderDX12                  computeState;
  GPUTransferPassEncoder                 copyEncoder;
  GPUAccelerationStructurePassEncoderEXT rayQueryEncoder;
  GPUAccelerationStructureEncoderDX12    rayQueryState;
  GPURayTracingPassEncoderEXT            rayTracingEncoder;
  GPURayTracingEncoderDX12               rayTracingState;
  GPUDescriptorAllocationDX12            descriptorAllocations[GPU_DX12_INLINE_DESCRIPTOR_ALLOCATION_COUNT];
  uint32_t                               descriptorAllocationCount;
  uint32_t                               samplerHeapUseCount;
  uint32_t                               graphInitializationCount;
  bool                                   frameTimeActive;
  bool                                   copyDebugEventActive;
} GPUCommandBufferDX12;

enum {
  GPU_DX12_BUFFER_TRANSFER_CAPACITY  = 256u * 1024u,
  GPU_DX12_TEXTURE_TRANSFER_CAPACITY = 1024u * 1024u,
  GPU_DX12_COPY_SCRATCH_CAPACITY     = 1024u * 1024u,
  GPU_DX12_TRANSFER_SLOT_COUNT       = 8
};

typedef struct GPUTransferSlotDX12 {
  ID3D12CommandAllocator    *allocator;
  ID3D12GraphicsCommandList *commandList;
  ID3D12Resource            *uploadStaging;
  void                      *uploadMapped;
  UINT64                     fenceValue;
  uint64_t                   uploadCapacity;
  uint64_t                   uploadUsed;
  uint64_t                   serial;      /* its batch's, taken when the batch opens (api/retire) */
  uint64_t                   givenBefore; /* the queue's given serial before the batch opened */
  bool                       pending;
} GPUTransferSlotDX12;

struct GPUQueueDX12 {
  GPUQueue               *queue;
  ID3D12CommandQueue     *commandQueue;
  ID3D12Fence            *completionFence;
  ID3D12Fence            *transferFence;
  ID3D12Resource         *readbackStaging;
  GPUCommandBufferDX12   *commands;
  GPUCommandBufferDX12   *freeCommands;
  GPUCommandBufferDX12   *pendingHead;
  GPUCommandBufferDX12   *pendingTail;
  GPUTransferSlotDX12     transferSlots[GPU_DX12_TRANSFER_SLOT_COUNT];
  HANDLE                  completionEvent;
  HANDLE                  transferEvent;
  HANDLE                  worker;
  UINT64                  nextFenceValue;
  UINT64                  finishedFenceValue;
  UINT64                  transferFenceValue;
  UINT64                  timestampFrequency;
  uint64_t                readbackCapacity;
  uint32_t                transfersSinceLarge; /* transfer batches begun since one needed large staging */
  volatile LONG64         hangLimitNs; /* GPURuntimeConfig's, 0: off */
  volatile LONG           lost;        /* hung past the hang limit: what was in flight abandoned, nothing runs after */
  D3D12_COMMAND_LIST_TYPE type;
  uint32_t                inFlightCount;
  uint32_t                activeTransferSlot;
  uint32_t                nextTransferSlot;
  bool                    workerStarted;
  bool                    stopping;
  bool                    transferOpen;
  bool                    transferUpload;
  CRITICAL_SECTION        poolLock;
  CRITICAL_SECTION        submitLock;  /* the public queue lock (GPU_FEATURE_THREADED_UPLOADS), recursive */
  CRITICAL_SECTION        transferLock; /* the transfer slots' staging against GPUTrimDevice (dx12_trimTransfers) */
  CONDITION_VARIABLE      pendingCondition;
};

typedef struct GPUInstanceDX12 {
  ID3D12DeviceFactory *deviceFactory;
  ID3D12DeviceFactory *linearAlgebraFactory;
  IDXGIFactory4       *dxgiFactory;
  UINT                 dxgiFactoryFlags;
  bool                 allowTearing;
} GPUInstanceDX12;

typedef struct GPUSamplerDX12 {
  GPUDeviceDX12     *device;
  D3D12_SAMPLER_DESC desc;
  bool               isStaticSampler;
} GPUSamplerDX12;

typedef struct GPUFrameDX12 {
  GPUSwapchainDX12     *swapchain;
  ID3D12Resource       *renderTarget;
  UINT64                fenceValue;
  D3D12_RESOURCE_STATES state;
  GPUFrame              frame;
  GPUTexture            target;
  GPUTextureView        targetView;
  GPUTextureViewDX12    nativeView;
} GPUFrameDX12;

struct GPUSwapchainDX12 {
  GPUSwapchain         *gpuSwapchain;
  GPUQueueDX12         *queue;
  IDXGISwapChain3      *swapchain;
  ID3D12DescriptorHeap *rtvHeap;
  GPUFrameDX12         *frames;
  HANDLE                frameEvent;
  DXGI_FORMAT           format;
  UINT                  imageCount;
  UINT                  frameIndex;
  UINT                  rtvDescriptorSize;
  UINT                  syncInterval;
  UINT                  presentFlags;
  UINT                  swapchainFlags;
  bool                  frameActive;
  bool                  frameScheduled;
};

typedef struct GPU__DX12 {
  ID3D12Device  *d3dDevice;
  IDXGIFactory4 *dxgiFactory;
  IDXGIAdapter1 *adapter;
} GPU__DX12;

GPU_HIDE
uint64_t
dx12_memoryCompatibility(GPUDevice                 *device,
                         const D3D12_RESOURCE_DESC *desc);

GPU_HIDE
int
dx12_fillSourceSamplerDesc(const GPUStaticSamplerDesc *sourceDesc,
                           uint32_t                    shaderRegister,
                           D3D12_SHADER_VISIBILITY     visibility,
                           D3D12_STATIC_SAMPLER_DESC  *outDesc);

GPU_HIDE
int
dx12_fillStaticSamplerDesc(const GPUSamplerDesc      *desc,
                           uint32_t                   shaderRegister,
                           uint32_t                   registerSpace,
                           D3D12_SHADER_VISIBILITY    visibility,
                           D3D12_STATIC_SAMPLER_DESC *outDesc);

GPU_HIDE
GPUResult
dx12_createShaderRootSignature(GPUDevice              *device,
                               GPUPipelineLayout      *layout,
                               const GPUShaderLibrary  *library,
                               const GPUShaderEntrySet *entries,
                               ID3D12RootSignature    **outRootSignature,
                               uint64_t                 outKey[2]);

GPU_HIDE
void
dx12_setTextureState(GPUTextureDX12       *texture,
                     uint32_t              baseMip,
                     uint32_t              mipCount,
                     uint32_t              baseLayer,
                     uint32_t              layerCount,
                     D3D12_RESOURCE_STATES state);

GPU_HIDE
bool
dx12_transitionBuffer(ID3D12GraphicsCommandList *commandList,
                      GPUBufferDX12             *buffer,
                      D3D12_RESOURCE_STATES      state);

GPU_HIDE
bool
dx12_transitionTexture(ID3D12GraphicsCommandList *commandList,
                       GPUTextureDX12            *texture,
                       uint32_t                   baseMip,
                       uint32_t                   mipCount,
                       uint32_t                   baseLayer,
                       uint32_t                   layerCount,
                       D3D12_RESOURCE_STATES      state);

GPU_HIDE
bool
dx12_transitionTexturePlane(ID3D12GraphicsCommandList *commandList,
                            GPUTextureDX12            *texture,
                            uint32_t                   baseMip,
                            uint32_t                   mipCount,
                            uint32_t                   baseLayer,
                            uint32_t                   layerCount,
                            uint32_t                   plane,
                            D3D12_RESOURCE_STATES      state);

GPU_HIDE
bool
dx12_transitionSamplerFeedback(ID3D12GraphicsCommandList *commandList,
                               GPUSamplerFeedbackMapDX12 *map,
                               D3D12_RESOURCE_STATES      state);

GPU_HIDE
GPUResult
dx12_beginTransfer(GPUQueue                   *queue,
                   D3D12_HEAP_TYPE             heapType,
                   uint64_t                    stagingBytes,
                   uint64_t                    minimumCapacity,
                   ID3D12GraphicsCommandList **outCommandList,
                   ID3D12Resource            **outStaging,
                   void                      **outMapped,
                   uint64_t                   *outOffset);

GPU_HIDE
GPUResult
dx12_submitTransfer(GPUQueue *queue, bool wait);

GPU_HIDE
void
dx12_abortTransfer(GPUQueue *queue);

GPU_HIDE
void
dx12_trimTransfers(GPUQueue *queue);

GPU_HIDE
void
dx12_trimCommandBuffers(GPUQueue *queue);

GPU_HIDE
GPUResult
dx12_allocateDescriptors(GPUDeviceDX12             *device,
                         D3D12_DESCRIPTOR_HEAP_TYPE type,
                         uint32_t                   count,
                         uint32_t                  *outOffset);

GPU_HIDE
bool
dx12_hasLinearAlgebraCompiler(HMODULE module);

GPU_HIDE
void
dx12_freeDescriptors(GPUDeviceDX12             *device,
                     D3D12_DESCRIPTOR_HEAP_TYPE type,
                     uint32_t                   offset,
                     uint32_t                   count);

GPU_HIDE
GPUResult
dx12_allocateCommandDescriptors(GPUCommandBufferDX12 *command,
                                uint32_t              count,
                                uint32_t             *outOffset);

GPU_HIDE
void
dx12_resetCommandDescriptors(GPUCommandBufferDX12 *command);

GPU_HIDE
void
dx12_destroyCommandDescriptors(GPUCommandBufferDX12 *command);

GPU_HIDE
void
dx12_resetCommandSamplerHeaps(GPUCommandBufferDX12 *command);

GPU_HIDE
void
dx12_destroyCommandSamplerHeaps(GPUCommandBufferDX12 *command);

GPU_HIDE
D3D12_CPU_DESCRIPTOR_HANDLE
dx12_cpuDescriptor(const GPUDescriptorHeapDX12 *heap, uint32_t offset);

GPU_HIDE
D3D12_GPU_DESCRIPTOR_HANDLE
dx12_gpuDescriptor(const GPUDescriptorHeapDX12 *heap, uint32_t offset);

static inline bool
dx12_combinedStencilPlane(GPUFormat format, uint32_t plane) {
  return plane == 1u
         && (format == GPU_FORMAT_DEPTH24_UNORM_STENCIL8
             || format == GPU_FORMAT_DEPTH32_FLOAT_STENCIL8);
}

static inline bool
dx12_stencilPlaneCopiesSupported(const GPUDevice *device) {
  const GPUDeviceDX12 *native;

  native = device ? device->_priv : NULL;

  return native && native->stencilPlaneCopies;
}

#if GPU_BUILD_WITH_DEBUG_MARKERS
static inline bool
dx12_beginDebugEvent(GPUDevice                 *device,
                     ID3D12GraphicsCommandList *commandList,
                     const char                *label) {
  GPUDeviceDX12 *deviceDX12;

  deviceDX12 = device ? device->_priv : NULL;

  if (!deviceDebugMarkersEnabled(device) || !commandList
      || !label || label[0] == '\0' || !deviceDX12
      || !deviceDX12->pixBeginEvent) {
    return false;
  }

  deviceDX12->pixBeginEvent(commandList, 0u, label);

  return true;
}

static inline void
dx12_endDebugEvent(GPUDevice                 *device,
                   ID3D12GraphicsCommandList *commandList) {
  GPUDeviceDX12 *deviceDX12;

  deviceDX12 = device ? device->_priv : NULL;

  if (commandList && deviceDX12 && deviceDX12->pixEndEvent) {
    deviceDX12->pixEndEvent(commandList);
  }
}

static inline void
dx12_setCommandListName(GPUDevice                 *device,
                        ID3D12GraphicsCommandList *commandList,
                        const char                *label) {
  wchar_t name[256];

  if (!deviceDebugMarkersEnabled(device) || !commandList
      || !label || label[0] == '\0'
      || MultiByteToWideChar(CP_UTF8,
                             MB_ERR_INVALID_CHARS,
                             label,
                             -1,
                             name,
                             (int)GPU_ARRAY_LEN(name)) <= 0) {
    return;
  }

  (void)commandList->lpVtbl->SetName(commandList, name);
}
#endif

static inline void
dx12_setSwapchainStatus(GPUSwapchainDX12 *swapchain, HRESULT result) {
  GPUSwapchainStatus status;

  if (result == DXGI_STATUS_OCCLUDED) {
    status = GPU_SWAPCHAIN_STATUS_UNAVAILABLE;
  } else {
    status = SUCCEEDED(result) ? GPU_SWAPCHAIN_STATUS_READY
                              : GPU_SWAPCHAIN_STATUS_UNAVAILABLE;
  }

  swapchainSetStatus(swapchain ? swapchain->gpuSwapchain : NULL, status);
}

GPU_INLINE
void
dxThrowIfFailed(HRESULT hr) {
  if (FAILED(hr)) {
    /* print an error message and exit. */
    fprintf(stderr, "An error occurred: 0x%08lx\n", hr);
    exit(EXIT_FAILURE);
  }
}

#endif /* dx12_common_h */
