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
#include "../impl.h"

#if GPU_DX12_HAS_EXECUTION_GRAPHS

typedef struct ExecutionGraphDX12 {
  ID3D12StateObject            *stateObject;
  ID3D12StateObjectProperties1 *stateProperties;
  ID3D12WorkGraphProperties    *graphProperties;
  ID3D12RootSignature          *rootSignature;
  GPUExecutionGraphEntryEXT    *entries;
  D3D12_PROGRAM_IDENTIFIER      programIdentifier;
  uint32_t                      graphIndex;
  uint32_t                      entryCount;
} ExecutionGraphDX12;

typedef struct ExecutionGraphInstanceDX12 {
  GPUCommandBufferDX12     *recordingCommandBuffer;
  ID3D12Resource           *backingMemory;
  D3D12_NODE_CPU_INPUT     *cpuInputs;
  D3D12_GPU_VIRTUAL_ADDRESS backingAddress;
  uint32_t                  inputCapacity;
  bool                      initialized;
} ExecutionGraphInstanceDX12;

struct GPUExecutionGraphInputChunkDX12 {
  ID3D12Resource                         *resource;
  struct GPUExecutionGraphInputChunkDX12 *next;
  uint8_t                                *mapped;
  D3D12_GPU_VIRTUAL_ADDRESS               address;
  uint64_t                                capacity;
  uint64_t                                offset;
};

enum {
  GPU_DX12_GRAPH_INPUT_CHUNK_CAPACITY = 4096u
};

static bool
dx12_graphWideName(const char *name, wchar_t outName[256]) {
  int count;

  if (!outName) {
    return false;
  }

  if (!name) {
    name = "main";
  }

  count = MultiByteToWideChar(CP_UTF8,
                              MB_ERR_INVALID_CHARS,
                              name,
                              -1,
                              outName,
                              256);

  return count > 0;
}

static void
dx12_destroyExecutionGraphState(ExecutionGraphDX12    *native) {
  if (!native) {
    return;
  }

  if (native->graphProperties) {
    native->graphProperties->lpVtbl->Release(native->graphProperties);
  }

  if (native->stateProperties) {
    native->stateProperties->lpVtbl->Release(native->stateProperties);
  }

  if (native->stateObject) {
    native->stateObject->lpVtbl->Release(native->stateObject);
  }

  if (native->rootSignature) {
    native->rootSignature->lpVtbl->Release(native->rootSignature);
  }

  free(native->entries);
  free(native);
}

/* the graph of the library's nodes, `entries` */
static GPUResult
dx12_createExecutionGraphOf(GPUDevice                            *device,
                            const GPUExecutionGraphCreateInfoEXT *info,
                            GPUExecutionGraphEXT                 *graph,
                            const GPUShaderEntrySet              *entries) {
  D3D12_STATE_SUBOBJECT                subobjects[3] = {0};
  D3D12_DXIL_LIBRARY_DESC              libraryDesc = {0};
  D3D12_SHADER_BYTECODE                bytecode = {0};
  D3D12_GLOBAL_ROOT_SIGNATURE          globalRoot = {0};
  D3D12_WORK_GRAPH_DESC                graphDesc = {0};
  D3D12_STATE_OBJECT_DESC              stateDesc = {0};
  D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS requirements = {0};
  DX12ShaderCode                       libraryCode = {0};
  wchar_t                              graphName[256];
  uint64_t                             rootKey[2];
  GPUDeviceDX12                       *deviceDX12;
  GPUShaderLibraryDX12                *library;
  ExecutionGraphDX12                  *native;
  HRESULT                              result;
  uint32_t                             alignment;

  deviceDX12 = device ? device->_priv : NULL;
  library    = info && info->library ? info->library->_priv : NULL;

  if (!deviceDX12 || !deviceDX12->executionGraph
      || !deviceDX12->d3dDevice5 || !library || !graph
      || !dx12_graphWideName(info->graphName, graphName)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!shaderEntrySetAny(info->library, entries)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!dx12_compileExecutionGraphLibrary(deviceDX12,
                                         info->library,
                                         entries,
                                         &libraryCode)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!(native = calloc(1, sizeof(*native)))) {
    dx12_freeShaderCode(&libraryCode);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  if (dx12_createShaderRootSignature(device,
                                     info->layout,
                                     info->library,
                                     entries,
                                     &native->rootSignature,
                                     rootKey) != GPU_OK) {
    dx12_destroyExecutionGraphState(native);
    dx12_freeShaderCode(&libraryCode);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  GPU__UNUSED(rootKey);

  bytecode.pShaderBytecode        = libraryCode.data;
  bytecode.BytecodeLength         = libraryCode.size;
  libraryDesc.DXILLibrary         = bytecode;
  globalRoot.pGlobalRootSignature = native->rootSignature;
  graphDesc.ProgramName           = graphName;
  graphDesc.Flags                 = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;

  subobjects[0].Type      = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
  subobjects[0].pDesc     = &libraryDesc;
  subobjects[1].Type      = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
  subobjects[1].pDesc     = &globalRoot;
  subobjects[2].Type      = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
  subobjects[2].pDesc     = &graphDesc;
  stateDesc.Type          = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
  stateDesc.NumSubobjects = (UINT)GPU_ARRAY_LEN(subobjects);
  stateDesc.pSubobjects   = subobjects;

  result = deviceDX12->d3dDevice5->lpVtbl->CreateStateObject(deviceDX12->d3dDevice5,
                                                             &stateDesc,
                                                             &IID_ID3D12StateObject,
                                                             (void **)&native->stateObject);
  dx12_freeShaderCode(&libraryCode);

  if (FAILED(result) || !native->stateObject
      || FAILED(native->stateObject->lpVtbl->QueryInterface(native->stateObject,
                                                            &IID_ID3D12StateObjectProperties1,
                                                            (void **)&native->stateProperties))
      || !native->stateProperties
      || FAILED(native->stateObject->lpVtbl->QueryInterface(native->stateObject,
                                                            &IID_ID3D12WorkGraphProperties,
                                                            (void **)&native->graphProperties))
      || !native->graphProperties
      || !native->stateProperties->lpVtbl->GetProgramIdentifier(native->stateProperties,
                                                                &native->programIdentifier,
                                                                graphName)) {
    dx12_destroyExecutionGraphState(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  native->graphIndex = native->graphProperties->lpVtbl->GetWorkGraphIndex(native->graphProperties,
                                                                          graphName);

  if (native->graphIndex == UINT_MAX) {
    dx12_destroyExecutionGraphState(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  native->entryCount = native->graphProperties->lpVtbl->GetNumEntrypoints(native->graphProperties,
                                                                          native->graphIndex);

  if (native->entryCount == 0u
      || native->entryCount > SIZE_MAX / sizeof(*native->entries)) {
    dx12_destroyExecutionGraphState(native);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (!(native->entries = calloc(native->entryCount, sizeof(*native->entries)))) {
    dx12_destroyExecutionGraphState(native);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  for (uint32_t j = 0u; j < native->entryCount; j++) {
    alignment = native->graphProperties->lpVtbl->GetEntrypointRecordAlignmentInBytes(native->graphProperties,
                                                                                     native->graphIndex,
                                                                                     j);
    native->entries[j].index = j;

    native->entries[j].recordSizeBytes = native->graphProperties->lpVtbl
      ->GetEntrypointRecordSizeInBytes(native->graphProperties,
                                      native->graphIndex,
                                      j);

    native->entries[j].recordAlignmentBytes = alignment ? alignment : 1u;
  }

  native->graphProperties->lpVtbl->GetWorkGraphMemoryRequirements(native->graphProperties,
                                                                  native->graphIndex,
                                                                  &requirements);

  graph->memoryRequirements.minSizeBytes         = requirements.MinSizeInBytes;
  graph->memoryRequirements.maxSizeBytes         = requirements.MaxSizeInBytes;
  graph->memoryRequirements.sizeGranularityBytes = requirements.SizeGranularityInBytes;
  graph->_priv                                   = native;

  return GPU_OK;
}

static GPUResult
dx12_createExecutionGraph(GPUDevice                            *device,
                          const GPUExecutionGraphCreateInfoEXT *info,
                          GPUExecutionGraphEXT                 *graph) {
  GPUShaderExecutionGraphEntryInfo entry;
  GPUShaderEntrySet                entries = {0};
  GPUResult                        result;
  uint32_t                         entryCount;

  /* every node, or none when one can't be read */
  if (info && info->library) {
    if (!shaderEntrySetInit(info->library, &entries)) {
      return GPU_ERROR_OUT_OF_MEMORY;
    }

    entryCount = getShaderLibraryExecutionGraphEntryCount(info->library);

    for (uint32_t i = 0u; i < entryCount; i++) {
      if (!getShaderLibraryExecutionGraphEntryAt(info->library, i, &entry)) {
        shaderEntrySetFree(&entries);
        break;
      }

      shaderEntryPick(info->library, entry.entryPoint, &entries);
    }
  }

  result = dx12_createExecutionGraphOf(device, info, graph, &entries);
  shaderEntrySetFree(&entries);

  return result;
}

static void
dx12_destroyExecutionGraph(GPUExecutionGraphEXT *graph) {
  if (!graph) {
    return;
  }

  dx12_destroyExecutionGraphState(graph->_priv);
  graph->_priv = NULL;
}

static GPUResult
dx12_createGraphBuffer(GPUDeviceDX12        *device,
                       uint64_t              sizeBytes,
                       D3D12_HEAP_TYPE       heapType,
                       D3D12_RESOURCE_FLAGS  flags,
                       D3D12_RESOURCE_STATES state,
                       ID3D12Resource      **outResource) {
  D3D12_HEAP_PROPERTIES heap = {0};
  D3D12_RESOURCE_DESC   desc = {0};
  HRESULT               result;

  if (!device || !device->d3dDevice || sizeBytes == 0u || !outResource) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outResource          = NULL;
  heap.Type             = heapType;
  heap.CreationNodeMask = 1u;
  heap.VisibleNodeMask  = 1u;
  desc.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width            = sizeBytes;
  desc.Height           = 1u;
  desc.DepthOrArraySize = 1u;
  desc.MipLevels        = 1u;
  desc.SampleDesc.Count = 1u;
  desc.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  desc.Flags            = flags;

  result = device->d3dDevice->lpVtbl->CreateCommittedResource(device->d3dDevice,
                                                              &heap,
                                                              D3D12_HEAP_FLAG_NONE,
                                                              &desc,
                                                              state,
                                                              NULL,
                                                              &IID_ID3D12Resource,
                                                              (void **)outResource);

  return SUCCEEDED(result) && *outResource ? GPU_OK : GPU_ERROR_BACKEND_FAILURE;
}

static bool
dx12_graphInputOffset(GPUExecutionGraphInputChunkDX12 *chunk,
                      uint64_t                         alignment,
                      uint64_t                         sizeBytes,
                      uint64_t                        *outOffset) {
  uint64_t address;
  uint64_t padding;
  uint64_t offset;

  if (!chunk || !outOffset || alignment == 0u
      || (alignment & (alignment - 1u)) != 0u
      || chunk->offset > UINT64_MAX - chunk->address) {
    return false;
  }

  address = chunk->address + chunk->offset;
  padding = (alignment - address % alignment) % alignment;

  if (chunk->offset > UINT64_MAX - padding) {
    return false;
  }

  offset = chunk->offset + padding;

  if (offset > chunk->capacity || sizeBytes > chunk->capacity - offset) {
    return false;
  }

  *outOffset = offset;

  return true;
}

static bool
dx12_reserveGraphInput(GPUComputePassEncoder     *pass,
                       uint64_t                   sizeBytes,
                       uint64_t                   alignment,
                       void                     **outMapped,
                       D3D12_GPU_VIRTUAL_ADDRESS *outAddress) {
  D3D12_RANGE                      noRead = {0};
  GPUCommandBufferDX12            *command;
  GPUDevice                       *device;
  GPUDeviceDX12                   *deviceDX12;
  GPUExecutionGraphInputChunkDX12 *chunk;
  uint64_t                         capacity;
  uint64_t                         offset;
  GPUResult                        result;

  command    = pass && pass->_cmdb ? pass->_cmdb->_priv : NULL;
  device     = pass ? pass->_device : NULL;
  deviceDX12 = device ? device->_priv : NULL;

  if (!command || !deviceDX12 || sizeBytes == 0u || alignment == 0u
      || (alignment & (alignment - 1u)) != 0u || !outMapped || !outAddress) {
    return false;
  }

  for (chunk = command->graphInputChunks; chunk; chunk = chunk->next) {
    if (dx12_graphInputOffset(chunk, alignment, sizeBytes, &offset)) {
      chunk->offset = offset + sizeBytes;
      *outMapped    = chunk->mapped + offset;
      *outAddress   = chunk->address + offset;

      return true;
    }
  }

  if (sizeBytes > UINT64_MAX - (alignment - 1u)) {
    return false;
  }

  capacity = sizeBytes + alignment - 1u;

  if (capacity < GPU_DX12_GRAPH_INPUT_CHUNK_CAPACITY) {
    capacity = GPU_DX12_GRAPH_INPUT_CHUNK_CAPACITY;
  }

  if (!(chunk = calloc(1, sizeof(*chunk)))) {
    return false;
  }

  result = dx12_createGraphBuffer(deviceDX12,
                                  capacity,
                                  D3D12_HEAP_TYPE_UPLOAD,
                                  D3D12_RESOURCE_FLAG_NONE,
                                  D3D12_RESOURCE_STATE_GENERIC_READ,
                                  &chunk->resource);

  if (result != GPU_OK
      || FAILED(chunk->resource->lpVtbl->Map(chunk->resource,
                                             0u,
                                             &noRead,
                                             (void **)&chunk->mapped))
      || !chunk->mapped) {
    if (chunk->resource) {
      chunk->resource->lpVtbl->Release(chunk->resource);
    }
    free(chunk);
    return false;
  }

  chunk->address  = chunk->resource->lpVtbl->GetGPUVirtualAddress(chunk->resource);
  chunk->capacity = capacity;

  if (!chunk->address
      || !dx12_graphInputOffset(chunk, alignment, sizeBytes, &offset)) {
    chunk->resource->lpVtbl->Unmap(chunk->resource, 0u, NULL);
    chunk->resource->lpVtbl->Release(chunk->resource);
    free(chunk);
    return false;
  }

  chunk->offset             = offset + sizeBytes;
  chunk->next               = command->graphInputChunks;
  command->graphInputChunks = chunk;
  deviceRecordHotPathAlloc(device, sizeof(*chunk) + capacity);

  *outMapped  = chunk->mapped + offset;
  *outAddress = chunk->address + offset;

  return true;
}

static void
dx12_destroyExecutionGraphInstanceState(ExecutionGraphInstanceDX12    *native) {
  if (!native) {
    return;
  }

  if (native->backingMemory) {
    native->backingMemory->lpVtbl->Release(native->backingMemory);
  }

  free(native->cpuInputs);
  free(native);
}

static GPUResult
dx12_createExecutionGraphInstance(GPUDevice                                    *device,
                                  const GPUExecutionGraphInstanceCreateInfoEXT *info,
                                  GPUExecutionGraphInstanceEXT                 *instance) {
  GPUDeviceDX12                 *deviceDX12;
  ExecutionGraphDX12            *graph;
  ExecutionGraphInstanceDX12    *native;
  GPUResult                      result;

  deviceDX12 = device ? device->_priv : NULL;
  graph      = info && info->graph ? info->graph->_priv : NULL;

  if (!deviceDX12 || !deviceDX12->executionGraph || !graph || !instance
      || graph->entryCount > SIZE_MAX / sizeof(*native->cpuInputs)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!(native = calloc(1, sizeof(*native)))) {
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  native->inputCapacity = graph->entryCount;

  if (!(native->cpuInputs = calloc(graph->entryCount, sizeof(*native->cpuInputs)))) {
    dx12_destroyExecutionGraphInstanceState(native);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  if (info->memorySizeBytes > 0u) {
    result = dx12_createGraphBuffer(deviceDX12,
                                    info->memorySizeBytes,
                                    D3D12_HEAP_TYPE_DEFAULT,
                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                    D3D12_RESOURCE_STATE_COMMON,
                                    &native->backingMemory);

    if (result != GPU_OK) {
      dx12_destroyExecutionGraphInstanceState(native);
      return result;
    }

    native->backingAddress = native->backingMemory->lpVtbl->GetGPUVirtualAddress(native->backingMemory);

    if (!native->backingAddress) {
      dx12_destroyExecutionGraphInstanceState(native);
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  instance->_priv = native;

  return GPU_OK;
}

static void
dx12_destroyExecutionGraphInstance(GPUExecutionGraphInstanceEXT *instance) {
  if (!instance) {
    return;
  }

  dx12_destroyExecutionGraphInstanceState(instance->_priv);
  instance->_priv = NULL;
}

static GPUResult
dx12_getExecutionGraphEntry(const GPUExecutionGraphEXT *graph,
                            const char                 *entryName,
                            GPUExecutionGraphEntryEXT  *outEntry) {
  GPUShaderExecutionGraphEntryInfo reflected;
  D3D12_NODE_ID                    node = {0};
  wchar_t                          name[256];
  ExecutionGraphDX12              *native;
  uint32_t                         index;

  native = graph ? graph->_priv : NULL;

  if (!native || !native->graphProperties || !outEntry
      || !getShaderLibraryExecutionGraphEntry(graph->library,
                                              entryName,
                                              &reflected)
      || !dx12_graphWideName(reflected.nodeName, name)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  node.Name       = name;
  node.ArrayIndex = reflected.nodeIndex;
  index           = native->graphProperties->lpVtbl->GetEntrypointIndex(native->graphProperties,
                                                                        native->graphIndex,
                                                                        node);

  if (index == UINT_MAX || index >= native->entryCount) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outEntry = native->entries[index];

  return GPU_OK;
}

static void
dx12_bindExecutionGraph(GPUComputePassEncoder *pass,
                        GPUExecutionGraphEXT  *graph) {
  GPUComputeEncoderDX12 *encoder;
  ExecutionGraphDX12    *native;
  bool                   rootChanged;

  encoder = pass ? pass->_priv : NULL;
  native  = graph ? graph->_priv : NULL;

  if (!encoder || !encoder->commandList || !encoder->commandList10
      || !native || !native->rootSignature) {
    return;
  }

  rootChanged = encoder->rootSignature != native->rootSignature;

  if (rootChanged) {
    encoder->commandList->lpVtbl->SetComputeRootSignature(encoder->commandList,
                                                          native->rootSignature);
  }

  encoder->rootSignature          = native->rootSignature;
  encoder->executionGraph         = graph;
  encoder->executionGraphInstance = NULL;

  if (rootChanged) {
    dx12_rebindComputeGroups(pass);
  }
}

static bool
dx12_executionGraphEntryMatches(const ExecutionGraphDX12        *graph,
                                const GPUExecutionGraphEntryEXT *entry) {
  const GPUExecutionGraphEntryEXT *expected;

  if (!graph || !entry || entry->index >= graph->entryCount) {
    return false;
  }

  expected = &graph->entries[entry->index];

  return expected->recordSizeBytes == entry->recordSizeBytes
         && expected->recordAlignmentBytes == entry->recordAlignmentBytes;
}

static bool
dx12_trackGraphInitialization(GPUComputePassEncoder         *pass,
                              GPUExecutionGraphInstanceEXT  *instance,
                              ExecutionGraphInstanceDX12    *native) {
  GPUCommandBufferDX12 *command;

  if (!pass || !instance || !native || native->initialized) {
    return false;
  }

  command = pass->_cmdb ? pass->_cmdb->_priv : NULL;

  if (!command) {
    return true;
  }

  if (native->recordingCommandBuffer == command) {
    return false;
  }

  if (command->graphInitializationCount >= GPU_DX12_GRAPH_INIT_TRACK_COUNT) {
    return true;
  }

  command->graphInitializations[command->graphInitializationCount++] = instance;
  native->recordingCommandBuffer                                     = command;

  return true;
}

static bool
dx12_setExecutionGraphInstance(GPUComputePassEncoder        *pass,
                               GPUExecutionGraphInstanceEXT *instance) {
  D3D12_SET_PROGRAM_DESC         setProgram = {0};
  GPUComputeEncoderDX12         *encoder;
  ExecutionGraphDX12            *graph;
  ExecutionGraphInstanceDX12    *native;

  encoder = pass ? pass->_priv : NULL;
  graph   = instance && instance->graph ? instance->graph->_priv : NULL;
  native  = instance ? instance->_priv : NULL;

  if (!encoder || !encoder->commandList10 || !graph || !native
      || encoder->executionGraph != instance->graph) {
    return false;
  }

  if (encoder->executionGraphInstance == instance) {
    return true;
  }

  setProgram.Type                                 = D3D12_PROGRAM_TYPE_WORK_GRAPH;
  setProgram.WorkGraph.ProgramIdentifier          = graph->programIdentifier;
  setProgram.WorkGraph.Flags                      = dx12_trackGraphInitialization(pass, instance, native)
                                                  ? D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE
                                                  : D3D12_SET_WORK_GRAPH_FLAG_NONE;
  setProgram.WorkGraph.BackingMemory.StartAddress = native->backingAddress;
  setProgram.WorkGraph.BackingMemory.SizeInBytes  = instance->memorySizeBytes;
  encoder->commandList10->lpVtbl->SetProgram(encoder->commandList10,
                                             &setProgram);
  encoder->executionGraphInstance = instance;

  return true;
}

static void
dx12_dispatchExecutionGraph(GPUComputePassEncoder           *pass,
                            GPUExecutionGraphInstanceEXT    *instance,
                            uint32_t                         inputCount,
                            const GPUExecutionGraphInputEXT *inputs) {
  D3D12_DISPATCH_GRAPH_DESC      desc = {0};
  GPUComputeEncoderDX12         *encoder;
  ExecutionGraphDX12            *graph;
  ExecutionGraphInstanceDX12    *native;
  uint32_t                       i;

  encoder = pass ? pass->_priv : NULL;
  graph   = instance && instance->graph ? instance->graph->_priv : NULL;
  native  = instance ? instance->_priv : NULL;

  if (!encoder || !graph || !native || !inputs || inputCount == 0u
      || inputCount > native->inputCapacity
      || !dx12_setExecutionGraphInstance(pass, instance)) {
    return;
  }

  for (i = 0u; i < inputCount; i++) {
    if (!dx12_executionGraphEntryMatches(graph, &inputs[i].entry)) {
      return;
    }

    native->cpuInputs[i].EntrypointIndex     = inputs[i].entry.index;
    native->cpuInputs[i].NumRecords          = inputs[i].recordCount;
    native->cpuInputs[i].pRecords            = inputs[i].pRecords;
    native->cpuInputs[i].RecordStrideInBytes =
      inputs[i].recordStrideBytes ? inputs[i].recordStrideBytes : inputs[i].entry.recordSizeBytes;
  }

  if (inputCount == 1u) {
    desc.Mode         = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    desc.NodeCPUInput = native->cpuInputs[0];
  } else {
    desc.Mode                                     = D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT;
    desc.MultiNodeCPUInput.NumNodeInputs          = inputCount;
    desc.MultiNodeCPUInput.pNodeInputs            = native->cpuInputs;
    desc.MultiNodeCPUInput.NodeInputStrideInBytes = sizeof(*native->cpuInputs);
  }

  encoder->commandList10->lpVtbl->DispatchGraph(encoder->commandList10,
                                                &desc);
}

static void
dx12_dispatchExecutionGraphBuffer(GPUComputePassEncoder                 *pass,
                                  GPUExecutionGraphInstanceEXT          *instance,
                                  uint32_t                               inputCount,
                                  const GPUExecutionGraphBufferInputEXT *inputs) {
  D3D12_DISPATCH_GRAPH_DESC      desc = {0};
  GPUComputeEncoderDX12         *encoder;
  ExecutionGraphDX12            *graph;
  ExecutionGraphInstanceDX12    *native;
  D3D12_MULTI_NODE_GPU_INPUT    *multiInput;
  D3D12_NODE_GPU_INPUT          *gpuInputs;
  GPUBufferDX12                 *buffer;
  GPUBufferDX12                 *inputBuffer;
  D3D12_GPU_VIRTUAL_ADDRESS      inputAddress;
  uint64_t                       entryOffset;
  uint64_t                       tableSize;
  uint32_t                       i;
  uint32_t                       j;

  encoder = pass ? pass->_priv : NULL;
  graph   = instance && instance->graph ? instance->graph->_priv : NULL;
  native  = instance ? instance->_priv : NULL;

  if (!encoder || !graph || !native || !inputs || inputCount == 0u
      || inputCount > native->inputCapacity) {
    return;
  }

  for (i = 0u; i < inputCount; i++) {
    buffer = inputs[i].records ? inputs[i].records->_priv : NULL;

    if (!buffer || !buffer->gpuAddress
        || !dx12_executionGraphEntryMatches(graph, &inputs[i].entry)) {
      return;
    }
  }

  entryOffset = (sizeof(*multiInput) + 15u) & ~UINT64_C(15);
  tableSize   = entryOffset + (uint64_t)inputCount * sizeof(*gpuInputs);

  if (!dx12_reserveGraphInput(pass,
                              tableSize,
                              16u,
                              (void **)&multiInput,
                              &inputAddress)
      || !dx12_setExecutionGraphInstance(pass, instance)) {
    return;
  }

  gpuInputs = (D3D12_NODE_GPU_INPUT *)((uint8_t *)multiInput + entryOffset);

  for (j = 0u; j < inputCount; j++) {
    inputBuffer                        = inputs[j].records->_priv;
    gpuInputs[j].EntrypointIndex       = inputs[j].entry.index;
    gpuInputs[j].NumRecords            = inputs[j].recordCount;
    gpuInputs[j].Records.StartAddress  = inputBuffer->gpuAddress + inputs[j].recordOffset;
    gpuInputs[j].Records.StrideInBytes =
      inputs[j].recordStrideBytes ? inputs[j].recordStrideBytes : inputs[j].entry.recordSizeBytes;
  }

  if (inputCount == 1u) {
    desc.Mode         = D3D12_DISPATCH_MODE_NODE_GPU_INPUT;
    desc.NodeGPUInput = inputAddress + entryOffset;
  } else {
    multiInput->NumNodeInputs            = inputCount;
    multiInput->NodeInputs.StartAddress  = inputAddress + entryOffset;
    multiInput->NodeInputs.StrideInBytes = sizeof(*gpuInputs);
    desc.Mode                            = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
    desc.MultiNodeGPUInput               = inputAddress;
  }

  encoder->commandList10->lpVtbl->DispatchGraph(encoder->commandList10,
                                                &desc);
}

#endif

GPU_HIDE
void
dx12_resetGraphInitializations(GPUCommandBufferDX12 *command) {
#if GPU_DX12_HAS_EXECUTION_GRAPHS
  GPUExecutionGraphInstanceEXT    *instance;
  ExecutionGraphInstanceDX12      *native;
  GPUExecutionGraphInputChunkDX12 *chunk;
  uint32_t                         i;

  if (!command) {
    return;
  }

  for (i = 0u; i < command->graphInitializationCount; i++) {
    instance = command->graphInitializations[i];
    native   = instance ? instance->_priv : NULL;

    if (native && native->recordingCommandBuffer == command) {
      native->recordingCommandBuffer = NULL;
    }

    command->graphInitializations[i] = NULL;
  }

  command->graphInitializationCount = 0u;

  for (chunk = command->graphInputChunks; chunk; chunk = chunk->next) {
    chunk->offset = 0u;
  }
#else
  GPU__UNUSED(command);
#endif
}

GPU_HIDE
void
dx12_destroyGraphInputScratch(GPUCommandBufferDX12 *command) {
#if GPU_DX12_HAS_EXECUTION_GRAPHS
  GPUExecutionGraphInputChunkDX12 *chunk;
  GPUExecutionGraphInputChunkDX12 *next;

  chunk = command ? command->graphInputChunks : NULL;

  while (chunk) {
    next = chunk->next;

    if (chunk->resource) {
      if (chunk->mapped) {
        chunk->resource->lpVtbl->Unmap(chunk->resource, 0u, NULL);
      }
      chunk->resource->lpVtbl->Release(chunk->resource);
    }
    free(chunk);
    chunk = next;
  }

  if (command) {
    command->graphInputChunks = NULL;
  }
#else
  GPU__UNUSED(command);
#endif
}

GPU_HIDE
void
dx12_submitGraphInitializations(GPUCommandBufferDX12 *command) {
#if GPU_DX12_HAS_EXECUTION_GRAPHS
  GPUExecutionGraphInstanceEXT  *instance;
  ExecutionGraphInstanceDX12    *native;
  uint32_t                       i;

  if (!command) {
    return;
  }

  for (i = 0u; i < command->graphInitializationCount; i++) {
    instance = command->graphInitializations[i];
    native   = instance ? instance->_priv : NULL;

    if (native && native->recordingCommandBuffer == command) {
      native->recordingCommandBuffer = NULL;
      native->initialized            = true;
    }

    command->graphInitializations[i] = NULL;
  }

  command->graphInitializationCount = 0u;
#else
  GPU__UNUSED(command);
#endif
}

GPU_HIDE
void
dx12_initExecutionGraph(GPUExecutionGraphApi *api) {
#if GPU_DX12_HAS_EXECUTION_GRAPHS
  api->create          = dx12_createExecutionGraph;
  api->destroy         = dx12_destroyExecutionGraph;
  api->createInstance  = dx12_createExecutionGraphInstance;
  api->destroyInstance = dx12_destroyExecutionGraphInstance;
  api->getEntry        = dx12_getExecutionGraphEntry;
  api->bind            = dx12_bindExecutionGraph;
  api->dispatch        = dx12_dispatchExecutionGraph;
  api->dispatchBuffer  = dx12_dispatchExecutionGraphBuffer;
#else
  GPU__UNUSED(api);
#endif
}
