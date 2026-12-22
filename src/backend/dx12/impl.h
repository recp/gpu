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

#ifndef dx12_apis_h
#define dx12_apis_h

GPU_HIDE
bool
dx12_createAgilityFactory(ID3D12DeviceFactory **outFactory);

GPU_HIDE
bool
dx12_createExperimentalFactory(uint32_t              featureCount,
                               const IID            *features,
                               ID3D12DeviceFactory **outFactory);

GPU_HIDE
HRESULT
dx12_createNativeDevice(ID3D12DeviceFactory *factory,
                        IUnknown            *adapter,
                        REFIID               iid,
                        void               **outDevice);

GPU_HIDE
HRESULT
dx12_getConfigurationInterface(ID3D12DeviceFactory *factory,
                               REFCLSID             classId,
                               REFIID               interfaceId,
                               void               **outInterface);

GPU_HIDE
void
dx12_initDevice(GPUDeviceApi *apiDevice);

/* GPU_HIDE void dx12_initRenderPipeline(ApiRender* api); */
/* GPU_HIDE void dx12_initRCE(ApiRCE* api); */
/* GPU_HIDE void dx12_initCmdBuff(ApiCommandBuffer* api); */

GPU_HIDE
void
dx12_initCmdQue(GPUCommandQueueApi *api);

GPU_HIDE
GPUQueue*
dx12_createCommandQueue(GPUDevice       *device,
                        GPUQueueFlagBits bits);

GPU_HIDE
void
dx12_destroyCommandQueue(GPUQueue *queue);

GPU_HIDE
bool
dx12_waitCommandQueueIdle(GPUQueueDX12 *queue);

GPU_HIDE
bool
dx12_waitQueueFence(GPUQueueDX12 *queue,
                    UINT64        value,
                    HANDLE        event);

/* lost to the hang limit: what it abandoned may still run, maybe for good */
GPU_HIDE
bool
dx12_queueLostToHang(GPUQueue *queue);

/* a lost queue let go with its device: its thread stopped, its objects
 * left as they are */
GPU_HIDE
void
dx12_letQueueGo(GPUQueue *queue);

GPU_HIDE
GPUResult
dx12_waitDeviceIdle(GPUDevice *__restrict device);

GPU_HIDE
DXGI_FORMAT
dx12_format(GPUFormat format);

GPU_HIDE
void
dx12_getFormatCapabilities(const GPUAdapter      *__restrict adapter,
                           GPUFormat                         format,
                           GPUFormatCapabilities *__restrict outCaps);

GPU_HIDE
void
dx12_initCmdbuf(GPUCommandBufferApi *api);

GPU_HIDE
void
dx12_initQuery(GPUCommandBufferApi *api);

GPU_HIDE
void
dx12_initLibrary(GPULibraryApi *api);

GPU_HIDE
void
dx12_initPipelineCache(GPUPipelineCacheApi *api);

GPU_HIDE
void
dx12_initRenderPipeline(GPURenderApi *api);

GPU_HIDE
void
dx12_initCompute(GPUComputeApi *api);

GPU_HIDE
void
dx12_initRenderPass(GPURenderPassApi *api);

GPU_HIDE
void
dx12_encodeBarriers(GPUCommandBuffer      *cmdb,
                    const GPUBarrierBatch *barriers);

GPU_HIDE
void
dx12_blitTexture(GPUCommandBuffer         *cmdb,
                 const GPUTextureBlitInfo *info);

GPU_HIDE
void
dx12_resetCopyScratch(GPUCommandBufferDX12 *command);

GPU_HIDE
void
dx12_destroyCopyScratch(GPUCommandBufferDX12 *command);

GPU_HIDE
void
dx12_initRCE(GPURCEApi *api);

GPU_HIDE
void
dx12_initTile(GPUTileApi *api);

GPU_HIDE
void
dx12_initBuff(GPUBufferApi *api);

GPU_HIDE
void
dx12_initMemory(GPUMemoryApi *api);

GPU_HIDE
void
dx12_initTexture(GPUTextureApi *api);

GPU_HIDE
GPUResult
dx12_getBufferMemoryRequirements(GPUDevice                 *device,
                                 const GPUBufferCreateInfo *info,
                                 GPUMemoryRequirements     *outRequirements);

GPU_HIDE
GPUResult
dx12_bufferDesc(const GPUBufferCreateInfo *info,
                D3D12_RESOURCE_DESC       *outDesc);

GPU_HIDE
GPUResult
dx12_wrapBuffer(GPUDevice                 *device,
                const GPUBufferCreateInfo *info,
                ID3D12Resource            *resource,
                D3D12_RESOURCE_STATES      initialState,
                GPUBuffer                **outBuffer);

GPU_HIDE
GPUResult
dx12_getSparseBufferRequirements(GPUDevice                   *device,
                                 const GPUBufferCreateInfo   *info,
                                 GPUSparseBufferRequirements *outRequirements);

GPU_HIDE
GPUResult
dx12_createSparseBuffer(GPUDevice                 *device,
                        const GPUBufferCreateInfo *info,
                        GPUHeap                   *heap,
                        GPUBuffer                **outBuffer);

GPU_HIDE
GPUResult
dx12_createPlacedBuffer(GPUDevice                 *device,
                        const GPUBufferCreateInfo *info,
                        GPUHeap                   *heap,
                        uint64_t                   heapOffset,
                        GPUBuffer                **outBuffer);

GPU_HIDE
GPUResult
dx12_getTextureMemoryRequirements(GPUDevice                  *device,
                                  const GPUTextureCreateInfo *info,
                                  GPUMemoryRequirements      *outRequirements);

GPU_HIDE
GPUResult
dx12_textureDesc(GPUDevice                  *device,
                 const GPUTextureCreateInfo *info,
                 D3D12_RESOURCE_DESC        *outDesc,
                 D3D12_CLEAR_VALUE          *outClearValue,
                 D3D12_RESOURCE_STATES      *outInitialState,
                 uint32_t                   *outMipLevelCount,
                 uint32_t                   *outArrayLayerCount,
                 uint32_t                   *outPlaneCount,
                 uint32_t                   *outSubresourceCount);

GPU_HIDE
GPUResult
dx12_wrapTexture(GPUDevice                  *device,
                 const GPUTextureCreateInfo *info,
                 ID3D12Resource             *resource,
                 D3D12_RESOURCE_STATES       initialState,
                 uint32_t                    mipLevelCount,
                 uint32_t                    arrayLayerCount,
                 uint32_t                    planeCount,
                 uint32_t                    subresourceCount,
                 GPUTexture                **outTexture);

GPU_HIDE
GPUResult
dx12_createPlacedTexture(GPUDevice                  *device,
                         const GPUTextureCreateInfo *info,
                         GPUHeap                    *heap,
                         uint64_t                    heapOffset,
                         GPUTexture                **outTexture);

GPU_HIDE
GPUResult
dx12_getSparseTextureRequirements(GPUDevice                    *device,
                                  const GPUTextureCreateInfo   *info,
                                  GPUSparseTextureRequirements *outRequirements);

GPU_HIDE
GPUResult
dx12_createSparseTexture(GPUDevice                  *device,
                         const GPUTextureCreateInfo *info,
                         GPUHeap                    *heap,
                         GPUTexture                **outTexture);

GPU_HIDE
GPUResult
dx12_flushTransfers(GPUQueue *queue);

GPU_HIDE
void
dx12_initSampler(GPUSamplerApi *api);

GPU_HIDE
void
dx12_destroyDescriptorHeaps(GPUDeviceDX12 *device);

/* GPU_HIDE void dx12_initPass(ApiRenderPass* api); */
/* GPU_HIDE void dx12_initDepthStencil(ApiDepthStencil* api); */
/* GPU_HIDE void dx12_initVertex(ApiVertex* api); */
/* GPU_HIDE void dx12_initLibrary(ApiLibrary* api); */

GPU_HIDE
void
dx12_initSwapchain(GPUSwapchainApi *apiSwapchain);

GPU_HIDE
void
dx12_initFrame(GPUFrameApi *apiFrame);

GPU_HIDE
void
dx12_initDescriptor(GPUDescriptorApi *apiDescriptor);

GPU_HIDE
void
dx12_initInstance(GPUInstanceApi *apiInstance);

GPU_HIDE
void
dx12_initSurface(GPUSurfaceApi *apiDevice);

GPU_HIDE
void
dx12_initVRS(GPUVRSApi *api);

GPU_HIDE
void
dx12_initRayQuery(GPURayQueryApi *api);

GPU_HIDE
void
dx12_initRayTracing(GPURayTracingApi *api);

GPU_HIDE
void
dx12_initExecutionGraph(GPUExecutionGraphApi *api);

GPU_HIDE
void
dx12_initSamplerFeedback(GPUSamplerFeedbackApi *api);

GPU_HIDE
void
dx12_initMultiGPU(GPUMultiGPUApi *api);

GPU_HIDE
void
dx12_resetGraphInitializations(GPUCommandBufferDX12 *command);

GPU_HIDE
void
dx12_submitGraphInitializations(GPUCommandBufferDX12 *command);

GPU_HIDE
void
dx12_destroyGraphInputScratch(GPUCommandBufferDX12 *command);

GPU_HIDE
void
dx12_rebindRenderGroups(GPURenderPassEncoder *pass);

GPU_HIDE
void
dx12_rebindComputeGroups(GPUComputePassEncoder *pass);

GPU_HIDE
void
dx12_rebindRayGroups(GPURayTracingPassEncoderEXT *pass);

GPU_HIDE
bool
dx12_bindRayTracingGroup(GPURayTracingPassEncoderEXT *pass,
                         GPUPipelineLayout           *pipelineLayout,
                         uint32_t                     groupIndex,
                         GPUBindGroup                *group,
                         uint32_t                     dynamicOffsetCount,
                         const uint32_t              *dynamicOffsets);

GPU_HIDE
bool
dx12_compileShader(GPUDeviceDX12              *device,
                   GPUShaderLibrary           *library,
                   const char                 *entry,
                   GPUShaderStageFlags         stage,
                   const GPUPipelineConstants *constants,
                   DX12ShaderCode             *outCode);

GPU_HIDE
bool
dx12_compileRayLibrary(GPUDeviceDX12           *device,
                       GPUShaderLibrary        *library,
                       const GPUShaderEntrySet *entries,
                       DX12ShaderCode          *outCode);

GPU_HIDE
bool
dx12_compileExecutionGraphLibrary(GPUDeviceDX12           *device,
                                  GPUShaderLibrary        *library,
                                  const GPUShaderEntrySet *entries,
                                  DX12ShaderCode          *outCode);

GPU_HIDE
uint32_t
dx12_queryDXCTargetProfile(HMODULE module);

GPU_HIDE
void
dx12_freeShaderCode(DX12ShaderCode *code);

/* small resources placed in pooled heaps (impl/pool.c); false: the caller
 * makes a committed resource */

GPU_HIDE
void
dx12_initResourcePool(GPUDeviceDX12 *deviceDX12);

GPU_HIDE
void
dx12_destroyResourcePool(GPUDeviceDX12 *deviceDX12);

GPU_HIDE
void
dx12_trimResourcePool(GPUDeviceDX12 *deviceDX12, bool keepNewest);

GPU_HIDE
void
dx12_trimDevice(GPUDevice *__restrict device, GPUTrimFlags flags);

GPU_HIDE
bool
dx12_poolPlaceBuffer(GPUDeviceDX12             *deviceDX12,
                     D3D12_HEAP_TYPE            heapType,
                     const D3D12_RESOURCE_DESC *desc,
                     D3D12_RESOURCE_STATES      initialState,
                     ID3D12Resource           **outResource,
                     DX12PoolRange             *outRange);

GPU_HIDE
bool
dx12_poolPlaceTexture(GPUDeviceDX12             *deviceDX12,
                      const D3D12_RESOURCE_DESC *desc,
                      D3D12_RESOURCE_STATES      initialState,
                      ID3D12Resource           **outResource,
                      DX12PoolRange             *outRange);

GPU_HIDE
void
dx12_poolRelease(DX12PoolRange *range);

/* buffers and textures destroyed while queues may still use them go once the
 * work given before the destroy finishes (impl/retire.c, api/retire_internal.h) */

GPU_HIDE
void
dx12_retire(GPUDeviceDX12     *device,
            GPURetired        *node,
            void              *owner,
            GPURetireReleaseFn release);

/* the queue finished its work up to serial (and so all before it) */
GPU_HIDE
void
dx12_queueDone(GPUDeviceDX12 *device, GPUQueueDX12 *queue, uint64_t serial);

#endif /* dx12_apis_h */
