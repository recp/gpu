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

static bool
cuda__validComputeInterface(const GPUDevice                    *device,
                            const GPUComputePipelineCreateInfo *info,
                            GPUShaderPTXEntryView              *outPTX) {
  GPUShaderReflection                reflection;
  GPUShaderPTXEntryView              ptx;
  const GPUShaderResourceReflection *resource;
  const GPUShaderPTXParamInfo       *param;
  GPUShaderStageFlags                stage;
  uint32_t                           i;
  bool                               supported;

  memset(&ptx, 0, sizeof(ptx));

  if (!info || !info->library || !info->entryPoint || !info->entryPoint[0]
      || !shaderEntryView(info->library,
                          info->entryPoint,
                          &stage,
                          &reflection,
                          NULL)
      || !getShaderLibraryPTXEntry(info->library, info->entryPoint, &ptx)
      || stage != GPU_SHADER_STAGE_COMPUTE_BIT
      || ptx.paramCount > GPU_SHADER_PTX_MAX_PARAM_COUNT
      || ptx.paramDataSize > GPU_SHADER_PTX_MAX_PARAM_BYTES) {
    return false;
  }

  for (i = 0u; i < reflection.resourceCount; i++) {
    GPUCudaFormatInfo format;

    resource  = &reflection.pResources[i];
    supported = resource->bindingType == GPU_BINDING_UNIFORM_BUFFER
                || resource->bindingType == GPU_BINDING_STORAGE_BUFFER
                || resource->bindingType == GPU_BINDING_READ_ONLY_STORAGE_BUFFER
                || resource->bindingType == GPU_BINDING_SAMPLED_TEXTURE
                || resource->bindingType == GPU_BINDING_SAMPLER;

    if (resource->bindingType == GPU_BINDING_STORAGE_TEXTURE) {
      supported = cuda_textureStorageViewSupported(resource->storageTexture.viewType)
                  && cuda_formatInfo(resource->storageTexture.format, &format)
                  && (format.flags & GPU_CUDA_FORMAT_STORAGE_BIT) != 0u;
    }

    if (!supported || resource->arrayCount == 0u
        || (resource->visibility & GPU_SHADER_STAGE_COMPUTE_BIT) == 0u
        || (resource->arrayCount > 1u
            && !GPUIsFeatureEnabled(device, GPU_FEATURE_DESCRIPTOR_INDEXING))) {
      return false;
    }
  }

  for (i = 0u; i < ptx.paramCount; i++) {
    param = &ptx.params[i];

    if ((param->kind != GPUShaderPTXParamBuffer
         && param->kind != GPUShaderPTXParamSurface
         && param->kind != GPUShaderPTXParamTexture
         && param->kind != GPUShaderPTXParamSampledTexture
         && param->kind != GPUShaderPTXParamTextureMetadata
         && param->kind != GPUShaderPTXParamPushConstants)
        || (param->kind == GPUShaderPTXParamBuffer
            && param->bindingType != GPU_BINDING_UNIFORM_BUFFER
            && param->bindingType != GPU_BINDING_STORAGE_BUFFER
            && param->bindingType != GPU_BINDING_READ_ONLY_STORAGE_BUFFER)
        || (param->kind == GPUShaderPTXParamSurface
            && param->bindingType != GPU_BINDING_STORAGE_TEXTURE)
        || (param->kind == GPUShaderPTXParamTexture
            && param->bindingType != GPU_BINDING_SAMPLED_TEXTURE)
        || (param->kind == GPUShaderPTXParamSampledTexture
            && param->bindingType != GPU_BINDING_SAMPLED_TEXTURE)
        || (param->kind == GPUShaderPTXParamTextureMetadata
            && param->bindingType != GPU_BINDING_STORAGE_TEXTURE
            && param->bindingType != GPU_BINDING_SAMPLED_TEXTURE)
        || param->dataSize == 0u || ptx.paramDataSize < param->dataSize
        || param->dataOffset > ptx.paramDataSize - param->dataSize) {
      return false;
    }
  }

  if (outPTX) {
    *outPTX = ptx;
  }

  return true;
}

/* the cluster the entry was compiled for: a launch has to say it again */
static GPUResult
cuda__readCluster(const GPUDeviceCuda *device, GPUCudaKernel *kernel) {
  GPUCUDA *driver;
  int      required;
  int      size[3];

  driver   = device->driver;
  required = 0;
  size[0]  = size[1] = size[2] = 0;

  /* no clusters on the device: a module that needs them didn't load */
  if (!device->clusterLaunch)
    return GPU_OK;

  if (driver->functionGetAttribute(&size[0], CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, kernel->function)
        != CUDA_SUCCESS
      || driver->functionGetAttribute(&size[1], CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT, kernel->function)
           != CUDA_SUCCESS
      || driver->functionGetAttribute(&size[2], CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH, kernel->function)
           != CUDA_SUCCESS
      || driver->functionGetAttribute(&required, CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET, kernel->function)
           != CUDA_SUCCESS) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (size[0] <= 0) {
    return required ? GPU_ERROR_UNSUPPORTED : GPU_OK;
  }

  kernel->cluster[0] = (uint32_t)size[0];
  kernel->cluster[1] = size[1] > 0 ? (uint32_t)size[1] : 1u;
  kernel->cluster[2] = size[2] > 0 ? (uint32_t)size[2] : 1u;

  return GPU_OK;
}

/* a cluster runs on a part of the device, and that of a small share of one may have too few processors for it */
static bool
cuda__clusterFits(const GPUDeviceCuda *device, const GPUCudaKernel *kernel, const uint32_t block[3]) {
  CUlaunchAttribute attribute;
  CUlaunchConfig    config;
  CUresult          result;
  int               count;

  memset(&attribute, 0, sizeof(attribute));
  memset(&config, 0, sizeof(config));
  attribute.id                 = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
  attribute.value.clusterDim.x = kernel->cluster[0];
  attribute.value.clusterDim.y = kernel->cluster[1];
  attribute.value.clusterDim.z = kernel->cluster[2];
  config.gridDimX              = kernel->cluster[0];
  config.gridDimY              = kernel->cluster[1];
  config.gridDimZ              = kernel->cluster[2];
  config.blockDimX             = block[0];
  config.blockDimY             = block[1];
  config.blockDimZ             = block[2];
  config.attributes            = &attribute;
  config.attributeCount        = 1u;
  count                        = 0;

  if (cuda_push(device->driver, device->context) != GPU_OK)
    return false;

  result = device->driver->occupancyMaxActiveClusters(&count, kernel->function, &config);
  cuda_pop(device->driver);

  return result == CUDA_SUCCESS && count > 0;
}

/* a second kernel for the grids that divide into clusters, where the entry's
 * tiles have something for a cluster to share. only an entry with tensor maps
 * can, so no other is compiled again, and nothing is loaded for one that
 * can't. whatever fails here, the plain kernel runs every grid */
static void
cuda__addClusters(GPUDevice                          *device,
                  const GPUComputePipelineCreateInfo *info,
                  const uint32_t                      block[3],
                  GPUComputePipelineCuda             *pipeline) {
  GPUShaderSourceBlob  source;
  const GPUDeviceCuda *deviceNative;
  GPUCudaKernel       *kernel;

  if (device->uslCluster == 0u || !pipeline->tensorMaps
      || compileShaderLibraryClusters(info->library, info->entryPoint, pipelineConstants(info->chain.pNext), &source)
           != GPU_OK
      || !source.data) {
    return;
  }

  deviceNative   = cuda_device(device);
  kernel         = &pipeline->kernels[CUDA_KERNEL_CLUSTERS];
  kernel->module = cuda_createModule(device, source.data, source.size);
  freeShaderSourceBlob(&source);

  if (kernel->module && cuda_getModuleFunction(kernel->module, info->entryPoint, &kernel->function) == CUDA_SUCCESS
      && cuda__readCluster(deviceNative, kernel) == GPU_OK && kernel->cluster[0] > 0u
      && cuda__clusterFits(deviceNative, kernel, block)
      && cuda_readTensorMaps(pipeline, CUDA_KERNEL_CLUSTERS, info->entryPoint) == GPU_OK) {
    return;
  }

  if (getenv("GPU_USL_LOG"))
    fprintf(stderr, "GPU: %s runs without clusters of %u here\n", info->entryPoint, (unsigned)device->uslCluster);

  /* what the driver said of it is about no pipeline that failed */
  pipelineDriverMessage(NULL);
  cuda_releaseModule(kernel->module);
  memset(kernel, 0, sizeof(*kernel));
}

static void
cuda__freePipeline(GPUComputePipelineCuda *pipeline) {
  uint32_t i;

  for (i = 0u; i < CUDA_KERNEL_COUNT; i++) {
    cuda_releaseModule(pipeline->kernels[i].module);
  }

  free(pipeline->tensorMaps);
  free(pipeline);
}

static GPUResult
cuda_createComputePipeline(GPUDevice                          *device,
                           const GPUComputePipelineCreateInfo *info,
                           GPUComputePipeline                 *pipeline) {
  GPUShaderPTXEntryView             ptx;
  GPUShaderSourceBlob               source = {0};
  uint32_t                          block[3];
  GPUComputePipelineCuda           *native;
  GPUDeviceCuda                    *deviceNative;
  GPUShaderLibraryCuda             *library;
  GPUCudaModule                    *module;
  GPUCudaKernel                    *kernel;
  const GPUPipelineConstants        *constants;
  const GPUShaderStaticSamplerInfo *staticSamplers;
  GPUShaderPTXParamInfo            *param;
  uint32_t                          entryIndex;
  uint64_t                          threadCount;
  size_t                            nativeSize;
  size_t                            paramBytes;
  size_t                            samplerBytes;
  uint32_t                          entryStaticSamplerCount;
  uint32_t                          staticSamplerCount;
  uint32_t                          i;
  uint32_t                          j;
  uint32_t                          samplerIndex;
  uint32_t                          sourceIndex;
  CUresult                          result;
  GPUResult                         compiled;

  deviceNative = cuda_device(device);
  library      = info && info->library ? info->library->_priv : NULL;
  module       = library ? library->module : NULL;

  if (!deviceNative || !pipeline || !module
      || !cuda__validComputeInterface(device, info, &ptx)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!getShaderLibraryComputeWorkgroupSize(info->library,
                                            info->entryPoint,
                                            block)) {
    block[0] = block[1] = block[2] = 1u;
  }

  threadCount = (uint64_t)block[0] * block[1] * block[2];

  if (block[0] == 0u || block[1] == 0u || block[2] == 0u
      || block[0] > deviceNative->maxBlockDim[0]
      || block[1] > deviceNative->maxBlockDim[1]
      || block[2] > deviceNative->maxBlockDim[2]
      || threadCount > deviceNative->maxThreadsPerBlock) {
    return GPU_ERROR_UNSUPPORTED;
  }

  staticSamplers = getShaderLibraryStaticSamplers(info->library,
                                                  &staticSamplerCount);
  entryIndex     = shaderEntryIndex(info->library, info->entryPoint);

  if (staticSamplerCount > 0u && (!staticSamplers || entryIndex == UINT32_MAX)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  entryStaticSamplerCount = 0u;

  for (i = 0u; i < staticSamplerCount; i++) {
    entryStaticSamplerCount += shaderEntrySetHas(&staticSamplers[i].entries, entryIndex);
  }

  paramBytes   = (size_t)ptx.paramCount * sizeof(native->params[0]);
  samplerBytes = (size_t)entryStaticSamplerCount * sizeof(CUDA_TEXTURE_DESC);

  if ((ptx.paramCount > 0u && paramBytes / sizeof(native->params[0]) != ptx.paramCount)
      || (entryStaticSamplerCount > 0u
          && samplerBytes / sizeof(CUDA_TEXTURE_DESC) != entryStaticSamplerCount)
      || paramBytes > SIZE_MAX - sizeof(*native)
      || samplerBytes > SIZE_MAX - sizeof(*native) - paramBytes) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  nativeSize = sizeof(*native) + paramBytes + samplerBytes;

  if (!(native = calloc(1, nativeSize))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  native->pipeline = pipeline;

  constants = pipelineConstants(info->chain.pNext);

  if (constants && constants->constantCount != 0u) {
    compiled = compileShaderLibraryEntry(info->library, info->entryPoint, constants, &source);

    if (compiled != GPU_OK) {
      free(native);
      return compiled;
    }

    module = cuda_createModule(device, source.data, source.size);
    freeShaderSourceBlob(&source);

    if (!module) {
      free(native);
      return GPU_ERROR_BACKEND_FAILURE;
    }
  } else {
    cuda_retainModule(module);
  }

  kernel         = &native->kernels[CUDA_KERNEL_PLAIN];
  kernel->module = module;
  result         = cuda_getModuleFunction(module, info->entryPoint, &kernel->function);

  if (result != CUDA_SUCCESS) {
    cuda_report(device, result, "PTX entry lookup");
    cuda__freePipeline(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if ((compiled = cuda__readCluster(deviceNative, kernel)) != GPU_OK) {
    cuda__freePipeline(native);
    return compiled;
  }

  native->paramCount     = ptx.paramCount;
  native->paramDataSize  = ptx.paramDataSize;
  native->staticSamplers = (CUDA_TEXTURE_DESC *)((uint8_t *)native->params + paramBytes);

  if (ptx.paramCount > 0u) {
    memcpy(native->params,
           ptx.params,
           (size_t)ptx.paramCount * sizeof(native->params[0]));
  }

  for (i = 0u; i < staticSamplerCount; i++) {
    if (!shaderEntrySetHas(&staticSamplers[i].entries, entryIndex)) {
      continue;
    }

    if (!cuda_staticSamplerTextureDesc(&staticSamplers[i].desc,
                                       &native->staticSamplers[native->staticSamplerCount])) {
      cuda__freePipeline(native);
      return GPU_ERROR_UNSUPPORTED;
    }

    native->staticSamplerCount++;
  }

  for (i = 0u; i < ptx.paramCount; i++) {
    param = &native->params[i];

    if (param->kind != GPUShaderPTXParamSampledTexture
        || param->staticSamplerId == UINT32_MAX) {
      continue;
    }

    sourceIndex = param->staticSamplerId;

    if (sourceIndex >= staticSamplerCount
        || !shaderEntrySetHas(&staticSamplers[sourceIndex].entries, entryIndex)) {
      cuda__freePipeline(native);
      return GPU_ERROR_UNSUPPORTED;
    }

    samplerIndex = 0u;

    for (j = 0u; j < sourceIndex; j++) {
      samplerIndex += shaderEntrySetHas(&staticSamplers[j].entries, entryIndex);
    }

    if (samplerIndex >= native->staticSamplerCount) {
      cuda__freePipeline(native);
      return GPU_ERROR_UNSUPPORTED;
    }

    param->staticSamplerId = samplerIndex;
  }

  if ((compiled = cuda_readTensorMaps(native, CUDA_KERNEL_PLAIN, info->entryPoint)) != GPU_OK) {
    cuda__freePipeline(native);
    return compiled;
  }

  cuda__addClusters(device, info, block, native);

  native->base._priv            = native;
  native->base.workgroupSize[0] = block[0];
  native->base.workgroupSize[1] = block[1];
  native->base.workgroupSize[2] = block[2];
  pipeline->_priv               = native;
  pipeline->_state              = &native->base;

  return GPU_OK;
}

static void
cuda_destroyComputePipeline(GPUComputePipeline *pipeline) {
  if (pipeline && pipeline->_priv)
    cuda__freePipeline(pipeline->_priv);

  free(pipeline);
}

static GPUComputePassEncoder*
cuda_computeCommandEncoder(GPUCommandBuffer               *cmdb,
                           const GPUComputePassCreateInfo *info) {
  GPUCommandCuda *command;

  GPU__UNUSED(info);
  command = cuda_command(cmdb);

  if (!command || command->recordResult != GPU_OK) {
    return NULL;
  }

  computePassReset(&command->compute);
  command->compute._priv             = command;
  command->compute._workgroupSize[0] = 1u;
  command->compute._workgroupSize[1] = 1u;
  command->compute._workgroupSize[2] = 1u;
  command->pipeline                  = NULL;
  memset(command->boundParamMask, 0, sizeof(command->boundParamMask));

  return &command->compute;
}

/* the entry's last parameter, by value */
static void
cuda_setComputePushConstants(GPUComputePassEncoder *encoder, const void *data, uint32_t sizeBytes) {
  GPUCommandCuda               *command;
  const GPUComputePipelineCuda *pipeline;
  const GPUShaderPTXParamInfo  *param;
  uint32_t                      index;

  command  = encoder->_priv;
  pipeline = command ? command->pipeline : NULL;

  if (!pipeline || pipeline->paramCount == 0u)
    return;

  index = pipeline->paramCount - 1u;
  param = &pipeline->params[index];

  /* the layout's, for another entry */
  if (param->kind != GPUShaderPTXParamPushConstants)
    return;

  memcpy(command->boundParams + param->dataOffset, data, sizeBytes < param->dataSize ? sizeBytes : param->dataSize);
  command->boundParamMask[index / 64u] |= UINT64_C(1) << (index % 64u);
}

static void
cuda_setComputePipeline(GPUComputePassEncoder   *encoder,
                        GPUComputePipelineState *state) {
  GPUCommandCuda         *command;
  GPUComputePipelineCuda *native;
  uint32_t                index;

  command = encoder ? encoder->_priv : NULL;
  native  = state ? state->_priv : NULL;

  if (!command || !native || !native->kernels[CUDA_KERNEL_PLAIN].function) {
    if (command) {
      command->recordResult = GPU_ERROR_INVALID_ARGUMENT;
    }
    return;
  }

  if (command->pipeline != native) {
    memset(command->boundParamMask, 0, sizeof(command->boundParamMask));

    if (command->marked) {
      memset(command->peerParamMask, 0, sizeof(command->peerParamMask));
      memset(command->argsParamMask, 0, sizeof(command->argsParamMask));
      command->marked = false;
    }
  }

  command->pipeline          = native;
  encoder->_workgroupSize[0] = state->workgroupSize[0];
  encoder->_workgroupSize[1] = state->workgroupSize[1];
  encoder->_workgroupSize[2] = state->workgroupSize[2];

  /* push constants are zeros until they are set, as the pass has them */
  index = native->paramCount - 1u;

  if (native->paramCount > 0u && native->params[index].kind == GPUShaderPTXParamPushConstants) {
    memset(command->boundParams + native->params[index].dataOffset, 0, native->params[index].dataSize);
    command->boundParamMask[index / 64u] |= UINT64_C(1) << (index % 64u);
  }

  cuda_rebindComputeGroups(encoder);
}

static bool
cuda__paramsBound(const GPUCommandCuda *command) {
  const GPUComputePipelineCuda *pipeline;
  uint32_t                      i;

  pipeline = command ? command->pipeline : NULL;

  if (!pipeline) {
    return false;
  }

  for (i = 0u; i < pipeline->paramCount; i++) {
    if ((command->boundParamMask[i / 64u] & (UINT64_C(1) << (i % 64u))) == 0u) {
      return false;
    }
  }

  return true;
}

static uint8_t*
cuda__reserveParamData(GPUComputePassEncoder *encoder,
                       GPUCommandCuda        *command,
                       uint32_t               size) {
  uint8_t *data;
  uint32_t capacity;
  uint32_t oldCapacity;

  if (!encoder || !command || size == 0u
      || command->paramDataCount > UINT32_MAX - size) {
    return NULL;
  }

  if (command->paramDataCount + size <= command->paramDataCapacity) {
    data = command->paramData + command->paramDataCount;
    command->paramDataCount += size;
    return data;
  }

  capacity = command->paramDataCapacity ? command->paramDataCapacity : GPU_SHADER_PTX_MAX_PARAM_BYTES;

  while (capacity < command->paramDataCount + size) {
    if (capacity > UINT32_MAX / 2u) {
      return NULL;
    }

    capacity *= 2u;
  }

  oldCapacity = command->paramDataCapacity;

  if (!(data = realloc(command->paramData, capacity))) {
    return NULL;
  }

  command->paramData         = data;
  command->paramDataCapacity = capacity;
  data += command->paramDataCount;
  command->paramDataCount += size;
  deviceRecordHotPathAlloc(encoder->_device, capacity - oldCapacity);

  return data;
}

static bool
cuda__divides(const GPUCudaKernel *kernel, const uint32_t grid[3]) {
  return kernel->cluster[0] == 0u
         || (grid[0] % kernel->cluster[0] == 0u && grid[1] % kernel->cluster[1] == 0u
             && grid[2] % kernel->cluster[2] == 0u);
}

bool
cuda_chooseKernel(const GPUDeviceCuda          *device,
                  const GPUComputePipelineCuda *pipeline,
                  const uint32_t                grid[3],
                  uint32_t                     *outKernel) {
  const GPUCudaKernel *kernels;

  kernels    = pipeline->kernels;
  *outKernel = kernels[CUDA_KERNEL_CLUSTERS].function && cuda__divides(&kernels[CUDA_KERNEL_CLUSTERS], grid)
                 ? CUDA_KERNEL_CLUSTERS
                 : CUDA_KERNEL_PLAIN;

  return grid[0] <= device->maxGridDim[0] && grid[1] <= device->maxGridDim[1] && grid[2] <= device->maxGridDim[2]
         && cuda__divides(&kernels[*outKernel], grid);
}

/* what the dispatch may write through its marked parameters: other devices' memory, and grids */
static void
cuda__noteWrites(GPUCommandCuda *command, GPUDispatchCuda *dispatch, bool remoteDomain) {
  uint64_t peers;
  uint64_t args;
  uint32_t i;

  peers = 0u;
  args  = 0u;

  for (i = 0u; i < (command->pipeline->paramCount + 63u) / 64u; i++) {
    peers |= command->peerParamMask[i];
    args  |= command->argsParamMask[i];
  }

  dispatch->remote = remoteDomain && peers != 0u;

  if (args != 0u)
    command->argsWritten = command->dispatchCount;
}

GPUDispatchCuda*
cuda_newDispatch(GPUComputePassEncoder *encoder) {
  GPUCommandCuda  *command;
  GPUDeviceCuda   *device;
  GPUDispatchCuda *dispatch;
  GPUDispatchCuda *dispatches;
  uint8_t         *paramData;
  size_t           size;
  uint32_t         capacity;

  command = encoder->_priv;
  device  = cuda_device(encoder->_device);

  if (!command || !device || command->recordResult != GPU_OK)
    return NULL;

  if (!cuda__paramsBound(command) || encoder->_workgroupSize[0] == 0u || encoder->_workgroupSize[1] == 0u
      || encoder->_workgroupSize[2] == 0u) {
    command->recordResult = GPU_ERROR_INVALID_ARGUMENT;
    return NULL;
  }

  if (command->dispatchCount == command->dispatchCapacity) {
    if (command->dispatchCapacity > UINT32_MAX / 2u) {
      command->recordResult = GPU_ERROR_OUT_OF_MEMORY;
      return NULL;
    }

    capacity = command->dispatchCapacity * 2u;

    if ((size_t)capacity > SIZE_MAX / sizeof(*dispatches)) {
      command->recordResult = GPU_ERROR_OUT_OF_MEMORY;
      return NULL;
    }

    size = (size_t)capacity * sizeof(*dispatches);

    if (!(dispatches = realloc(command->dispatches, size))) {
      command->recordResult = GPU_ERROR_OUT_OF_MEMORY;
      return NULL;
    }

    command->dispatches       = dispatches;
    command->dispatchCapacity = capacity;
    deviceRecordHotPathAlloc(encoder->_device, size);
  }

  dispatch = &command->dispatches[command->dispatchCount];
  memset(dispatch, 0, sizeof(*dispatch));
  dispatch->paramDataSize = command->pipeline->paramDataSize;

  if (dispatch->paramDataSize <= sizeof(dispatch->inlineParams)) {
    paramData = dispatch->inlineParams;
  } else {
    dispatch->paramDataOffset = command->paramDataCount;

    if (!(paramData = cuda__reserveParamData(encoder,
                                             command,
                                             dispatch->paramDataSize))) {
      command->recordResult = GPU_ERROR_OUT_OF_MEMORY;
      return NULL;
    }
  }

  if (dispatch->paramDataSize > 0u) {
    memcpy(paramData, command->boundParams, dispatch->paramDataSize);
  }

  command->dispatchCount++;
  dispatch->pipeline = command->pipeline->pipeline;
  dispatch->block[0] = encoder->_workgroupSize[0];
  dispatch->block[1] = encoder->_workgroupSize[1];
  dispatch->block[2] = encoder->_workgroupSize[2];
  retainComputePipeline(dispatch->pipeline);

  if (command->marked)
    cuda__noteWrites(command, dispatch, device->remoteDomain);

  return dispatch;
}

static void
cuda_dispatch(GPUComputePassEncoder *encoder,
              uint32_t               x,
              uint32_t               y,
              uint32_t               z) {
  GPUCommandCuda  *command;
  GPUDeviceCuda   *device;
  GPUDispatchCuda *dispatch;
  uint32_t         grid[3];
  uint32_t         kernel;

  command = encoder ? encoder->_priv : NULL;
  device  = encoder ? cuda_device(encoder->_device) : NULL;
  grid[0] = x;
  grid[1] = y;
  grid[2] = z;

  if (!command || !command->pipeline || !device || !cuda_chooseKernel(device, command->pipeline, grid, &kernel)) {
    if (command) {
      command->recordResult = GPU_ERROR_INVALID_ARGUMENT;
    }
    return;
  }

  if (!(dispatch = cuda_newDispatch(encoder)))
    return;

  dispatch->kernel = kernel;
  memcpy(dispatch->grid, grid, sizeof(grid));
}

static void
cuda_endComputePass(GPUComputePassEncoder *encoder) {
  GPU__UNUSED(encoder);
}

void
cuda_initCompute(GPUComputeApi *api) {
  api->createPipeline          = cuda_createComputePipeline;
  api->destroyComputePipeline  = cuda_destroyComputePipeline;
  api->computeCommandEncoder   = cuda_computeCommandEncoder;
  api->setComputePipelineState = cuda_setComputePipeline;
  api->pushConstants           = cuda_setComputePushConstants;
  api->buffer                  = cuda_setComputeBuffer;
  api->texture                 = cuda_setComputeTexture;
  api->dispatch                = cuda_dispatch;
  api->dispatchIndirect        = cuda_dispatchIndirect;
  api->endEncoding             = cuda_endComputePass;
}
