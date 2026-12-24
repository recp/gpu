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

#ifndef gpu_gpudef_h
#define gpu_gpudef_h
#ifdef __cplusplus
extern "C" {
#endif

#include <gpu/common.h>
#include <gpu/gpu.h>
#include "device.h"
#include "render-pipeline.h"
#include "rce.h"
#include "compute.h"
#include "buffer.h"
#include "memory.h"
#include "multigpu.h"
#include "device-group.h"
#include "texture.h"
#include "commandbuffer.h"
#include "commandqueue.h"
#include "pass.h"
#include "depthstencil.h"
#include "vertex.h"
#include "library.h"
#include "swapchain.h"
#include "frame.h"
#include "descriptor.h"
#include "sampler.h"
#include "instance.h"
#include "surface.h"
#include "pipeline-cache.h"
#include "vrs.h"
#include "ray.h"
#include "execution-graph.h"
#include "sampler-feedback.h"
#include "tensor.h"
#include "tile.h"
#include "ml.h"

typedef struct GPUApi {
  GPUBackend            backend;
  bool                  initialized;
  /* pipelines are made only on the thread that asks for them (the device
   * isn't thread-safe): no compile threads, the backend compiles in the
   * background itself where it can */
  bool                  callerThreadPipelines;
  /* every storage texture format it can bind binds read-write: no format's
   * read-write images need emulating (api/image_buffer.c) */
  bool                  storageAlwaysReadWrite;
  GPUDeviceApi          device;
  GPURenderApi          render;
  GPURCEApi             rce;
  GPUComputeApi         compute;
  GPUBufferApi          buf;
  GPUMemoryApi          memory;
  GPUMultiGPUApi        multigpu;
  GPUDeviceGroupApi     deviceGroup;
  GPUTextureApi         texture;
  GPUCommandBufferApi   cmdbuf;
  GPUCommandQueueApi    cmdque;
  GPURenderPassApi      renderPass;
  GPUDepthStencilApi    depthStencil;
  GPUVertexApi          vertex;
  GPULibraryApi         library;
  GPUSwapchainApi       swapchain;
  GPUFrameApi           frame;
  GPUDescriptorApi      descriptor;
  GPUSamplerApi         sampler;
  GPUInstanceApi        instance;
  GPUSurfaceApi         surface;
  GPUPipelineCacheApi   pipelineCache;
  GPUVRSApi             vrs;
  GPURayQueryApi        rayQuery;
  GPURayTracingApi      rayTracing;
  GPUExecutionGraphApi  executionGraph;
  GPUSamplerFeedbackApi samplerFeedback;
  GPUTensorApi          tensor;
  GPUTileApi            tile;
  GPUMLApi              ml;
  void                 *reserved;
} GPUApi;

#ifdef __cplusplus
}
#endif
#endif /* gpu_gpudef_h */
