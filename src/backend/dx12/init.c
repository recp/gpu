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

#include "common.h"
#include "impl.h"
#include "../once.h"

GPUApi dx12 = {
  .initialized            = false,
  .backend                = GPU_BACKEND_DX12,
  .storageAlwaysReadWrite = true,
  .reserved    = &(GPU__DX12){0}
};

static void
dx12__setup(void) {
  dx12_initDevice(&dx12.device);
  dx12_initRenderPipeline(&dx12.render);
  dx12_initCompute(&dx12.compute);
  dx12_initRCE(&dx12.rce);
  dx12_initTile(&dx12.tile);
  dx12_initCmdbuf(&dx12.cmdbuf);
  dx12_initQuery(&dx12.cmdbuf);
  dx12_initCmdQue(&dx12.cmdque);
  dx12_initBuff(&dx12.buf);
  dx12_initMemory(&dx12.memory);
  dx12_initTexture(&dx12.texture);
  dx12_initSampler(&dx12.sampler);

  /* dx12_initDepthStencil(&dx12.depthStencil); */
  /* dx12_initVertex(&dx12.vertex); */

  dx12_initLibrary(&dx12.library);
  dx12_initPipelineCache(&dx12.pipelineCache);
  dx12_initRenderPass(&dx12.renderPass);
  dx12_initSwapchain(&dx12.swapchain);
  dx12_initFrame(&dx12.frame);
  dx12_initDescriptor(&dx12.descriptor);
  dx12_initInstance(&dx12.instance);
  dx12_initSurface(&dx12.surface);
  dx12_initVRS(&dx12.vrs);
  dx12_initRayQuery(&dx12.rayQuery);
  dx12_initRayTracing(&dx12.rayTracing);
  dx12_initExecutionGraph(&dx12.executionGraph);
  dx12_initSamplerFeedback(&dx12.samplerFeedback);
  dx12_initMultiGPU(&dx12.multigpu);

  dx12.initialized = true;
}

GPU_HIDE
GPUApi*
backend_dx12(void) {
  static GPUBackendOnce once = GPU_BACKEND_ONCE_INIT;

  gpuBackendOnce(&once, dx12__setup);

  return &dx12;
}
