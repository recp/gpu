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

#include "../common.h"
#include "../../../api/compute_internal.h"
#include "../../../api/descr/descriptor_internal.h"
#include "pipeline_cache.h"

static MTComputeEncoder*
mt_computeEncoder(GPUComputePassEncoder *enc) {
  return enc ? enc->_priv : NULL;
}

static id<MTLBuffer>
mt_nativeBuffer(GPUBuffer *buffer) {
  return buffer ? (id<MTLBuffer>)buffer->_priv : nil;
}

static GPUResult
mt_setComputeIntersectionFunctions(GPUComputePipeline       *pipeline,
                                   GPUShaderFunction *const *functions,
                                   uint32_t                  functionCount) {
  MTComputePipelineDesc         *desc;
  NSMutableArray                *nativeFunctions;
  NSMutableArray                *nativeFunctions4;
  MTShaderFunction              *function;
#if MT_HAS_METAL4
  MTL4LibraryFunctionDescriptor *function4;
#endif
  uint32_t                       i;

  if (!pipeline || !(desc = pipeline->_priv) || !functions
      || functionCount == 0u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  nativeFunctions  = [[NSMutableArray alloc] initWithCapacity:functionCount];
  nativeFunctions4 = nil;
#if MT_HAS_METAL4
  if (@available(macOS 26.0, iOS 26.0, *)) {
    nativeFunctions4 = [[NSMutableArray alloc] initWithCapacity:functionCount];
  }
#endif
  for (i = 0u; i < functionCount; i++) {
    function = functions[i] ? functions[i]->_priv : NULL;

    if (!function || !function->function) {
      [nativeFunctions4 release];
      [nativeFunctions release];
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    [nativeFunctions addObject:function->function];
#if MT_HAS_METAL4
    if (nativeFunctions4) {
      if (@available(macOS 26.0, iOS 26.0, *)) {
        function4         = [MTL4LibraryFunctionDescriptor new];
        function4.library = function->library;
        function4.name    = function->name;
        [nativeFunctions4 addObject:function4];
        [function4 release];
      }
    }
#endif
  }

  [desc->intersectionFunctions4 release];
  [desc->intersectionFunctions release];
  desc->intersectionFunctions  = [nativeFunctions copy];
  desc->intersectionFunctions4 = [nativeFunctions4 copy];
  [nativeFunctions4 release];
  [nativeFunctions release];

  return GPU_OK;
}

GPU_HIDE
GPUComputePipeline*
mt_newComputePipeline(void) {
  GPUComputePipeline    *pipeline;
  MTComputePipelineDesc *desc;

  pipeline = calloc(1, sizeof(*pipeline));
  desc     = calloc(1, sizeof(*desc));

  if (!pipeline || !desc) {
    free(desc);
    free(pipeline);
    return NULL;
  }

  pipeline->_priv = desc;

  return pipeline;
}

GPU_HIDE
void
mt_setComputeFunction(GPUComputePipeline *pipeline, GPUShaderFunction *func) {
  MTComputePipelineDesc            *desc;
  MTShaderFunction                 *function;
#if MT_HAS_METAL4
  MTL4LibraryFunctionDescriptor     *function4;
  MTL4SpecializedFunctionDescriptor *specialized;
#endif

  if (!pipeline || !pipeline->_priv || !func) {
    return;
  }

  desc     = pipeline->_priv;
  function = func->_priv;
  [desc->function release];
  desc->function = [function->function retain];
#if MT_HAS_METAL4
  if (@available(macOS 26.0, iOS 26.0, *)) {
    function4         = [MTL4LibraryFunctionDescriptor new];
    function4.library = function->library;
    function4.name    = function->name;
    [desc->function4 release];

    if (function->constants) {
      specialized                    = [MTL4SpecializedFunctionDescriptor new];
      specialized.functionDescriptor = function4;
      specialized.constantValues     = function->constants;
      [function4 release];
      desc->function4 = specialized;
    } else {
      desc->function4 = function4;
    }
  }
#endif
}

GPU_HIDE
GPUComputePipelineState*
mt_newComputeState(GPUDevice *device, GPUComputePipeline *pipeline) {
  MTLComputePipelineDescriptor  *pipelineDesc;
  id<MTLComputePipelineState>    mtState;
  GPUComputePipelineState       *state;
  MTComputePipelineDesc         *desc;
  GPUDeviceMT                   *deviceMT;
  NSError                       *error;
#if MT_HAS_METAL4
  MTL4ComputePipelineDescriptor *pipelineDesc4;
  MTL4StaticLinkingDescriptor   *linking;
#endif
  MTLLinkedFunctions            *linkedFunctions;
  bool                           usesArchive;

  if (!device || !pipeline || !pipeline->_priv) {
    return NULL;
  }

  deviceMT = device->_priv;
  desc     = pipeline->_priv;

  if (!deviceMT || !desc->function) {
    return NULL;
  }

  pipelineDesc = nil;
  usesArchive  = false;
  error        = nil;
  mtState      = nil;

  if (deviceMT->commandMode == MTCommandMode4) {
#if MT_HAS_METAL4
    if (@available(macOS 26.0, iOS 26.0, *)) {
      pipelineDesc4                           = [MTL4ComputePipelineDescriptor new];
      pipelineDesc4.computeFunctionDescriptor = desc->function4;

      if (desc->intersectionFunctions4.count > 0u) {
        linking                               = [MTL4StaticLinkingDescriptor new];
        linking.functionDescriptors           = desc->intersectionFunctions4;
        pipelineDesc4.staticLinkingDescriptor = linking;
        [linking release];
      }

      mtState = mt_compileComputePipeline4(pipeline->_cache,
                                           deviceMT,
                                           pipelineDesc4,
                                           &error);
      [pipelineDesc4 release];
    }
#endif
  } else {
    pipelineDesc                 = [MTLComputePipelineDescriptor new];
    pipelineDesc.computeFunction = desc->function;

    if (desc->intersectionFunctions.count > 0u) {
      linkedFunctions              = [MTLLinkedFunctions new];
      linkedFunctions.functions    = desc->intersectionFunctions;
      pipelineDesc.linkedFunctions = linkedFunctions;
      [linkedFunctions release];
    }

    usesArchive = mt_useComputeCache(pipeline->_cache, pipelineDesc);

    if (usesArchive) {
      mtState = [deviceMT->device newComputePipelineStateWithDescriptor:pipelineDesc
                                                                options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                             reflection:nil
                                                                  error:&error];
      mt_addComputeCache(pipeline->_cache, pipelineDesc, mtState == nil);

      if (!mtState) {
        error = nil;
      }
    }

    if (!mtState) {
      mtState = [deviceMT->device newComputePipelineStateWithDescriptor:pipelineDesc
                                                                options:MTLPipelineOptionNone
                                                             reflection:nil
                                                                  error:&error];
    }
  }

  [pipelineDesc release];

  if (!mtState) {
    pipelineDriverMessage("newComputePipelineState: %s",
                          error ? error.localizedDescription.UTF8String : "no error given");
    return NULL;
  }

  if (!(state = calloc(1, sizeof(*state)))) {
    [mtState release];
    return NULL;
  }

  state->_priv            = mtState;
  state->workgroupSize[0] = 1u;
  state->workgroupSize[1] = 1u;
  state->workgroupSize[2] = 1u;
  pipeline->_state        = state;

  return state;
}

GPU_HIDE
void
mt_destroyComputePipeline(GPUComputePipeline *pipeline) {
  MTComputePipelineDesc   *desc;
  GPUComputePipelineState *state;

  if (!pipeline) {
    return;
  }

  desc = pipeline->_priv;

  if (pipeline->_state) {
    state = pipeline->_state;

    if (state->_priv) {
      [(id<MTLComputePipelineState>)state->_priv release];
    }

    free(state);
  }

  [desc->intersectionFunctions4 release];
  [desc->intersectionFunctions release];
  [desc->function4 release];
  [desc->function release];
  free(desc);
  free(pipeline);
}

GPU_HIDE
GPUComputePassEncoder*
mt_computeCommandEncoder(GPUCommandBuffer               *cmdb,
                         const GPUComputePassCreateInfo *info) {
  MTCommandBuffer       *commandState;
  MTComputeEncoder      *nativeState;
  GPUComputePassEncoder *enc;
#if GPU_BUILD_WITH_DEBUG_MARKERS
  NSString              *nativeLabel;
#endif

  if (!cmdb) {
    return NULL;
  }

  commandState = mt_commandBuffer(cmdb);

  if (!commandState) {
    return NULL;
  }

  enc         = &commandState->computeEncoder;
  nativeState = &commandState->computeState;
  computePassReset(enc);
  memset(nativeState, 0, sizeof(*nativeState));

#if MT_HAS_METAL4
  if (commandState->mode == MTCommandMode4) {
    if (!mt_prepareArgumentState(cmdb,
                                 &commandState->computeArguments,
                                 true,
                                 deviceDebugLabel(commandBufferDevice(cmdb),
                                                  "gpu-metal4-compute-arguments"))) {
      return NULL;
    }

    if (@available(macOS 26.0, iOS 26.0, *)) {
      if (!(nativeState->modern = mt_reuseOpenEncoder(cmdb, info->label && info->label[0] != '\0'))) {
        /* C callers can submit indefinitely without draining an outer pool. */
        @autoreleasepool {
          nativeState->modern = [[commandState->modern computeCommandEncoder] retain];
        }
        [nativeState->modern setArgumentTable:commandState->computeArguments.table];
        mt_orderEncoder(commandState, nativeState->modern, MTLStageDispatch);
        commandState->waitedAfterStages  = 0u;
        commandState->waitedBeforeStages = 0u;
        commandState->waitedVisibility   = 0u;
      }

      mt_applyPendingBarrier(cmdb, nativeState->modern, MT_ENCODER_STAGES(MTLStageDispatch));

      nativeState->arguments = &commandState->computeArguments;
    }
  } else
#endif
  {
    /* concurrent, as on Metal 4: GPU-C orders work between passes (GPUEncodeBarriers), never inside one, and a
       serial encoder makes each dispatch wait for the one before it */
    @autoreleasepool {
      nativeState->classic = [[mt_classicCommandBuffer(cmdb)
                                computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] retain];
    }

    mt_applyPendingBarrier(cmdb, nativeState->classic, MT_ENCODER_STAGES(MTLStageDispatch));
  }

  if (!nativeState->classic && !nativeState->modern) {
    return NULL;
  }
#if GPU_BUILD_WITH_DEBUG_MARKERS
  if (info->label && info->label[0] != '\0') {
    nativeLabel = [NSString stringWithUTF8String:info->label];

    nativeState->classic.label = nativeLabel;
#if MT_HAS_METAL4
    if (@available(macOS 26.0, iOS 26.0, *)) {
      [(id<MTL4ComputeCommandEncoder>)nativeState->modern setLabel:nativeLabel];
    }
#endif
  }
#else
  GPU__UNUSED(info);
#endif

  enc->_priv             = nativeState;
  enc->_workgroupSize[0] = 1u;
  enc->_workgroupSize[1] = 1u;
  enc->_workgroupSize[2] = 1u;

  return enc;
}

GPU_HIDE
void
mt_setComputePipelineState(GPUComputePassEncoder   *enc,
                           GPUComputePipelineState *state) {
  MTComputeEncoder *native;

  if (!enc || !state || !state->_priv) {
    return;
  }

  native = mt_computeEncoder(enc);

  if (!native) {
    return;
  }
#if MT_HAS_METAL4
  if (native->modern) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      [native->modern setComputePipelineState:(id<MTLComputePipelineState>)state->_priv];
      mt_holdObject(enc->_cmdb, (id)state->_priv);
    }
  } else
#endif
  {
    [native->classic setComputePipelineState:(id<MTLComputePipelineState>)state->_priv];
  }

  enc->_workgroupSize[0] = state->workgroupSize[0] ? state->workgroupSize[0] : 1u;
  enc->_workgroupSize[1] = state->workgroupSize[1] ? state->workgroupSize[1] : 1u;
  enc->_workgroupSize[2] = state->workgroupSize[2] ? state->workgroupSize[2] : 1u;
}

GPU_HIDE
void
mt_computeBuffer(GPUComputePassEncoder *enc,
                 GPUBuffer             *buf,
                 uint64_t               off,
                 uint32_t               index) {
  MTComputeEncoder *native;
  id<MTLBuffer>     buffer;

  native = mt_computeEncoder(enc);

  if (!native) {
    return;
  }

  buffer = mt_nativeBuffer(buf);
#if MT_HAS_METAL4
  if (native->modern) {
    mt_setArgumentBuffer(enc->_cmdb, native->arguments, buf, off, index);
    return;
  }
#endif
  [native->classic setBuffer:buffer offset:(NSUInteger)off atIndex:index];
}

GPU_HIDE
void
mt_computeTexture(GPUComputePassEncoder *enc,
                  GPUTextureView        *view,
                  uint32_t               index) {
  MTComputeEncoder *native;
  id<MTLTexture>    texture;

  native = mt_computeEncoder(enc);

  if (!native) {
    return;
  }
#if MT_HAS_METAL4
  if (native->modern) {
    mt_setArgumentTexture(enc->_cmdb, native->arguments, view, index);
    return;
  }
#endif
  texture = view ? (id<MTLTexture>)view->_priv : nil;
  [native->classic setTexture:texture atIndex:index];
}

GPU_HIDE
void
mt_computeTexel(GPUComputePassEncoder *enc, id texture, GPUBuffer *buffer, uint32_t index) {
  MTComputeEncoder *native;

  if (!(native = mt_computeEncoder(enc)) || !texture)
    return;
#if MT_HAS_METAL4
  if (native->modern) {
    mt_setArgumentTexel(enc->_cmdb, native->arguments, texture, buffer, index);
    return;
  }
#endif
  GPU__UNUSED(buffer);
  mt_holdObject(enc->_cmdb, texture);
  [native->classic setTexture:(id<MTLTexture>)texture atIndex:index];
}

GPU_HIDE
void
mt_computeSampler(GPUComputePassEncoder *enc,
                  GPUSampler            *sampler,
                  uint32_t               index) {
  MTComputeEncoder   *native;
  id<MTLSamplerState> samplerState;

  native = mt_computeEncoder(enc);

  if (!native) {
    return;
  }
#if MT_HAS_METAL4
  if (native->modern) {
    mt_setArgumentSampler(enc->_cmdb, native->arguments, sampler, index);
    return;
  }
#endif
  samplerState = sampler ? (id<MTLSamplerState>)sampler->_priv : nil;
  [native->classic setSamplerState:samplerState atIndex:index];
}

GPU_HIDE
void
mt_computeAccelerationStructure(GPUComputePassEncoder       *enc,
                                GPUAccelerationStructureEXT *structure,
                                uint32_t                     index) {
  GPUAccelerationStructureMT *ray;
  MTComputeEncoder           *native;

  native = mt_computeEncoder(enc);
  ray    = structure ? structure->_priv : NULL;

  if (!native || !ray || !ray->structure) {
    return;
  }
#if MT_HAS_METAL4
  if (native->modern) {
    mt_setArgumentAccelerationStructure(enc->_cmdb,
                                        native->arguments,
                                        structure,
                                        index);
    return;
  }
#endif
  [native->classic setAccelerationStructure:ray->structure
                              atBufferIndex:index];
  mt_useComputeRayResources(native->classic, ray);
}

GPU_HIDE
void
mt_computePushConstants(GPUComputePassEncoder *enc,
                        const void            *data,
                        uint32_t               sizeBytes) {
  MTComputeEncoder *native;
#if MT_HAS_METAL4
  uint64_t          address;
#endif

  if (!data || sizeBytes == 0u) {
    return;
  }

  native = mt_computeEncoder(enc);

  if (!native) {
    return;
  }
#if MT_HAS_METAL4
  if (native->modern) {
    if (mt_uploadConstants(enc->_cmdb, data, sizeBytes, &address)) {
      mt_setAddress(native->arguments, address, MT_PUSH_CONSTANT_INDEX);
    }

    return;
  }
#endif
  [native->classic setBytes:data
                     length:(NSUInteger)sizeBytes
                    atIndex:MT_PUSH_CONSTANT_INDEX];
}

#if MT_HAS_METAL4
/* a slot the pipeline's layout names and this pass left empty reads as null,
 * not as what an earlier pass had there */
static inline void
mt_clearStaleAddresses(GPUComputePassEncoder *enc, MTArgumentState *state) {
  GPUPipelineLayoutPriv *layout;
  uint32_t               slots, index;

  if (!(slots = state->staleMask))
    return;

  if ((layout = enc->_pipelineLayout ? enc->_pipelineLayout->_priv : NULL))
    slots &= layout->bufferSlots;

  state->staleMask  &= ~slots;
  state->bufferMask &= ~slots;
  if (@available(macOS 26.0, iOS 26.0, *)) {
    for (; slots; slots &= slots - 1u) {
      index = (uint32_t)__builtin_ctz(slots);
      [(id<MTL4ArgumentTable>)state->table setAddress:0 atIndex:index];
    }
  }
}
#endif

GPU_HIDE
void
mt_dispatch(GPUComputePassEncoder *enc,
            uint32_t               x,
            uint32_t               y,
            uint32_t               z) {
  MTLSize           groups;
  MTLSize           threads;
  MTComputeEncoder *native;

  groups  = MTLSizeMake(x, y, z);
  threads = MTLSizeMake(enc->_workgroupSize[0] ? enc->_workgroupSize[0] : 1u,
                        enc->_workgroupSize[1] ? enc->_workgroupSize[1] : 1u,
                        enc->_workgroupSize[2] ? enc->_workgroupSize[2] : 1u);
  native  = mt_computeEncoder(enc);

  if (!native) {
    return;
  }
#if MT_HAS_METAL4
  if (native->modern) {
    mt_clearStaleAddresses(enc, native->arguments);
    if (@available(macOS 26.0, iOS 26.0, *)) {
      [native->modern dispatchThreadgroups:groups
                     threadsPerThreadgroup:threads];
    }

    return;
  }
#endif
  [native->classic dispatchThreadgroups:groups threadsPerThreadgroup:threads];
}

GPU_HIDE
void
mt_dispatchIndirect(GPUComputePassEncoder *enc,
                    GPUBuffer             *argsBuffer,
                    uint64_t               argsOffset) {
  MTLSize           threads;
  MTComputeEncoder *native;
  id<MTLBuffer>     args;

  native = mt_computeEncoder(enc);

  if (!native) {
    return;
  }

  args    = mt_nativeBuffer(argsBuffer);
  threads = MTLSizeMake(enc->_workgroupSize[0] ? enc->_workgroupSize[0] : 1u,
                        enc->_workgroupSize[1] ? enc->_workgroupSize[1] : 1u,
                        enc->_workgroupSize[2] ? enc->_workgroupSize[2] : 1u);
#if MT_HAS_METAL4
  if (native->modern) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      mt_useAllocation(enc->_cmdb, args);
      mt_clearStaleAddresses(enc, native->arguments);
      [native->modern dispatchThreadgroupsWithIndirectBuffer:args.gpuAddress + argsOffset
                                       threadsPerThreadgroup:threads];
    }

    return;
  }
#endif
  [native->classic dispatchThreadgroupsWithIndirectBuffer:args
                                     indirectBufferOffset:(NSUInteger)argsOffset
                                    threadsPerThreadgroup:threads];
}

GPU_HIDE
void
mt_computeBarriers(GPUComputePassEncoder *enc, const GPUBarrierBatch *barriers) {
  MTComputeEncoder *native;
#if MT_HAS_METAL4
  uint64_t          visibility;
#endif

  if (!(native = mt_computeEncoder(enc))) {
    return;
  }
#if MT_HAS_METAL4
  if (native->modern) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      visibility = MTL4VisibilityOptionDevice;

      if (barriers->aliasingBarrierCount) {
        visibility |= MTL4VisibilityOptionResourceAlias;
      }

      [(id<MTL4ComputeCommandEncoder>)native->modern barrierAfterEncoderStages:MTLStageDispatch
                                                           beforeEncoderStages:MTLStageDispatch
                                                             visibilityOptions:visibility];
    }

    return;
  }
#endif
  [native->classic memoryBarrierWithScope:barriers->textureBarrierCount || barriers->aliasingBarrierCount
                                            ? MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                                            : MTLBarrierScopeBuffers];
}

GPU_HIDE
void
mt_endComputeEncoding(GPUComputePassEncoder *enc) {
  MTComputeEncoder *native;

  if (!enc) {
    return;
  }

  native = mt_computeEncoder(enc);

  if (!native) {
    return;
  }
#if MT_HAS_METAL4
  if (native->modern) {
    MTCommandBuffer *command = mt_commandBuffer(enc->_cmdb);

    /* kept open for a compute pass after it; ended by whatever else comes */
    if (command && !command->openCompute) {
      command->openCompute = native->modern;
      command->openOrdered = false;
    } else {
      if (@available(macOS 26.0, iOS 26.0, *)) {
        [native->modern endEncoding];
      }
      [native->modern release];
    }
  } else
#endif
  {
    [native->classic endEncoding];
    [native->classic release];
  }

  native->classic = nil;
  native->modern  = nil;
}

GPU_HIDE
void
mt_initCompute(GPUComputeApi *api) {
  api->newComputePipeline       = mt_newComputePipeline;
  api->setFunction              = mt_setComputeFunction;
  api->setIntersectionFunctions = mt_setComputeIntersectionFunctions;
  api->newComputeState          = mt_newComputeState;
  api->destroyComputePipeline   = mt_destroyComputePipeline;
  api->computeCommandEncoder    = mt_computeCommandEncoder;
  api->setComputePipelineState  = mt_setComputePipelineState;
  api->buffer                   = mt_computeBuffer;
  api->texture                  = mt_computeTexture;
  api->sampler                  = mt_computeSampler;
  api->accelerationStructure    = mt_computeAccelerationStructure;
  api->pushConstants            = mt_computePushConstants;
  api->dispatch                 = mt_dispatch;
  api->dispatchIndirect         = mt_dispatchIndirect;
  api->encodeBarriers           = mt_computeBarriers;
  api->endEncoding              = mt_endComputeEncoding;
}
