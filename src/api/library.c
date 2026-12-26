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
#include "constants_internal.h"
#include "device_internal.h"
#include "compile_pool_internal.h"
#include "library_internal.h"
#include "usl_target.h"
#include "descr/descriptor_internal.h"

_Static_assert((uint32_t)GPUShaderPTXTextureMetadataMipLevelCountBit ==
                 (uint32_t)USL_RUNTIME_PTX_TEXTURE_METADATA_MIP_LEVEL_COUNT,
               "USL PTX mip metadata ABI drift");
_Static_assert((uint32_t)GPUShaderPTXTextureMetadataArrayLayerCountBit ==
                 (uint32_t)USL_RUNTIME_PTX_TEXTURE_METADATA_ARRAY_LAYER_COUNT,
               "USL PTX layer metadata ABI drift");
_Static_assert((uint32_t)GPUShaderPTXTextureMetadataSampleCountBit ==
                 (uint32_t)USL_RUNTIME_PTX_TEXTURE_METADATA_SAMPLE_COUNT,
               "USL PTX sample metadata ABI drift");

_Static_assert(GPUShaderEntryExecutionTileBit == USL_RUNTIME_ENTRY_EXECUTION_TILE,
               "USL tile execution ABI drift");

/* an entry's emulations as USL marks them, GPU_EMULATION_*'s bits */
_Static_assert(GPU_EMULATION_DESCRIPTOR_INDEXING_BIT == USL_RUNTIME_EMULATION_DESCRIPTOR_INDEXING
                 && GPU_EMULATION_COMPARE_LEVEL_BIT == USL_RUNTIME_EMULATION_COMPARE_LEVEL
                 && GPU_EMULATION_SUBGROUP_MATRIX_BIT == USL_RUNTIME_EMULATION_SUBGROUP_MATRIX
                 && GPU_EMULATION_IMAGEBLOCKS_BIT == USL_RUNTIME_EMULATION_IMAGEBLOCKS
                 && GPU_EMULATION_INTEGER_SAMPLES_BIT == USL_RUNTIME_EMULATION_INTEGER_SAMPLES
                 && SHADER_EMULATION_UNKNOWN == USL_RUNTIME_EMULATION_UNKNOWN,
               "USL emulation ABI drift");

typedef struct ShaderEntryInfo {
  char    *name;
  char    *nodeName;
  char    *payloadType;
  uint64_t nameHash;
  uint32_t stage;
  uint32_t runtimeStage;
  uint32_t executionFlags;
  uint32_t emulations; /* the target's, GPU_EMULATION_* bits and SHADER_EMULATION_UNKNOWN */
  uint32_t workgroupSize[3];
  uint32_t tileRows;
  uint32_t tileColumns;
  uint32_t meshTopology;
  uint32_t meshMaxVertices;
  uint32_t meshMaxPrimitives;
  uint32_t resourceStart;
  uint32_t resourceCount;
  uint32_t payloadSizeBytes;
  uint32_t rayPayloadSizeBytes;
  uint32_t hitAttributeSizeBytes;
  uint32_t callableDataSizeBytes;
  uint32_t pushConstantSizeBytes;
  uint32_t framebufferFetchMask;
  uint32_t nodeIndex;
  uint32_t nodeLaunch;
  uint32_t nameLength;
  uint32_t imageblockStride;  /* emulated tile shading: a record's bytes; 0: no imageblock buffer */
  uint32_t imageblockGroup;
  uint32_t imageblockBinding; /* the backend's */
  bool     nodeProgramEntry;
  bool     usesImageblock;
} ShaderEntryInfo;

typedef struct ShaderEntryInfoList {
  uint32_t           count;
  uint32_t           slotMask;  /* slots - 1; 0: few entries, looked through */
  uint32_t           nodeCount;
  uint32_t          *slots;     /* by name hash, an entry's index + 1; 0 empty (findShaderEntry) */
  uint32_t          *nodes;     /* the execution graph entries' indices, in order */
  ShaderEntryInfo    entries[];
} ShaderEntryInfoList;

/* past this many entries a library finds one by its name's hash in slots */
#define SHADER_ENTRY_SCAN_MAX 8u

typedef struct ShaderResourceBindingInfo {
  uint32_t       groupIndex;
  uint32_t       binding;
  GPUBindingType bindingType;
  uint32_t       backendBinding;
  GPUShaderEntrySet samplerStates; /* the entries that read a sampler's state (USL_RUNTIME_BUFFER_ACCESS_SAMPLER_STATE) */
  uint32_t       stateCount;    /* with them, its elements; 0 with none */
  uint32_t       stateWord;     /* and the first one's word in its group's states (assignShaderStateWords) */
} ShaderResourceBindingInfo;

typedef struct ShaderResourceBindingInfoList {
  uint32_t                     count;
  ShaderResourceBindingInfo    entries[];
} ShaderResourceBindingInfoList;

typedef struct ShaderUSLSource {
  void                 *artifact;
  USLTargetSpec         target;
  USLCompileOptions     options;
  size_t                artifactSize;
  uint32_t              moduleGroups; /* groups the module's resources and samplers take */
  uint32_t              tileGroup;    /* its compile's imageblocks' group; UINT32_MAX: no tile kernels */
  bool                  disableDiskCache;
  USLCapabilityAtomDesc atoms[];
} ShaderUSLSource;

static const GPUFormat gpu_storageFormats[USL_RUNTIME_TEXEL_FORMAT_COUNT] = {
  [USL_RUNTIME_TEXEL_FORMAT_UNKNOWN]        = GPU_FORMAT_UNDEFINED,
  [USL_RUNTIME_TEXEL_FORMAT_R8_UNORM]       = GPU_FORMAT_R8_UNORM,
  [USL_RUNTIME_TEXEL_FORMAT_R8_SNORM]       = GPU_FORMAT_R8_SNORM,
  [USL_RUNTIME_TEXEL_FORMAT_R8_UINT]        = GPU_FORMAT_R8_UINT,
  [USL_RUNTIME_TEXEL_FORMAT_R8_SINT]        = GPU_FORMAT_R8_SINT,
  [USL_RUNTIME_TEXEL_FORMAT_R16_UNORM]      = GPU_FORMAT_R16_UNORM,
  [USL_RUNTIME_TEXEL_FORMAT_R16_SNORM]      = GPU_FORMAT_R16_SNORM,
  [USL_RUNTIME_TEXEL_FORMAT_R16_UINT]       = GPU_FORMAT_R16_UINT,
  [USL_RUNTIME_TEXEL_FORMAT_R16_SINT]       = GPU_FORMAT_R16_SINT,
  [USL_RUNTIME_TEXEL_FORMAT_R16_FLOAT]      = GPU_FORMAT_R16_FLOAT,
  [USL_RUNTIME_TEXEL_FORMAT_R32_UINT]       = GPU_FORMAT_R32_UINT,
  [USL_RUNTIME_TEXEL_FORMAT_R32_SINT]       = GPU_FORMAT_R32_SINT,
  [USL_RUNTIME_TEXEL_FORMAT_R32_FLOAT]      = GPU_FORMAT_R32_FLOAT,
  [USL_RUNTIME_TEXEL_FORMAT_RG8_UNORM]      = GPU_FORMAT_RG8_UNORM,
  [USL_RUNTIME_TEXEL_FORMAT_RG8_SNORM]      = GPU_FORMAT_RG8_SNORM,
  [USL_RUNTIME_TEXEL_FORMAT_RG8_UINT]       = GPU_FORMAT_RG8_UINT,
  [USL_RUNTIME_TEXEL_FORMAT_RG8_SINT]       = GPU_FORMAT_RG8_SINT,
  [USL_RUNTIME_TEXEL_FORMAT_RG16_UNORM]     = GPU_FORMAT_RG16_UNORM,
  [USL_RUNTIME_TEXEL_FORMAT_RG16_SNORM]     = GPU_FORMAT_RG16_SNORM,
  [USL_RUNTIME_TEXEL_FORMAT_RG16_UINT]      = GPU_FORMAT_RG16_UINT,
  [USL_RUNTIME_TEXEL_FORMAT_RG16_SINT]      = GPU_FORMAT_RG16_SINT,
  [USL_RUNTIME_TEXEL_FORMAT_RG16_FLOAT]     = GPU_FORMAT_RG16_FLOAT,
  [USL_RUNTIME_TEXEL_FORMAT_RG32_UINT]      = GPU_FORMAT_RG32_UINT,
  [USL_RUNTIME_TEXEL_FORMAT_RG32_SINT]      = GPU_FORMAT_RG32_SINT,
  [USL_RUNTIME_TEXEL_FORMAT_RG32_FLOAT]     = GPU_FORMAT_RG32_FLOAT,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA8_UNORM]    = GPU_FORMAT_RGBA8_UNORM,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA8_SNORM]    = GPU_FORMAT_RGBA8_SNORM,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA8_UINT]     = GPU_FORMAT_RGBA8_UINT,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA8_SINT]     = GPU_FORMAT_RGBA8_SINT,
  [USL_RUNTIME_TEXEL_FORMAT_BGRA8_UNORM]    = GPU_FORMAT_BGRA8_UNORM,
  [USL_RUNTIME_TEXEL_FORMAT_RGB10A2_UNORM]  = GPU_FORMAT_RGB10A2_UNORM,
  [USL_RUNTIME_TEXEL_FORMAT_RGB10A2_UINT]   = GPU_FORMAT_RGB10A2_UINT,
  [USL_RUNTIME_TEXEL_FORMAT_RG11B10_UFLOAT] = GPU_FORMAT_RG11B10_UFLOAT,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA16_UNORM]   = GPU_FORMAT_RGBA16_UNORM,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA16_SNORM]   = GPU_FORMAT_RGBA16_SNORM,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA16_UINT]    = GPU_FORMAT_RGBA16_UINT,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA16_SINT]    = GPU_FORMAT_RGBA16_SINT,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA16_FLOAT]   = GPU_FORMAT_RGBA16_FLOAT,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA32_UINT]    = GPU_FORMAT_RGBA32_UINT,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA32_SINT]    = GPU_FORMAT_RGBA32_SINT,
  [USL_RUNTIME_TEXEL_FORMAT_RGBA32_FLOAT]   = GPU_FORMAT_RGBA32_FLOAT
};

static const char *const gpu_spirvPreserveAtoms[] = {
  "spirv_preserve_f16", "spirv_preserve_f32", "spirv_preserve_f64"
};

static const char *const gpu_spirvFmaAtoms[] = {
  "spirv_fma_f16", "spirv_fma_f32", "spirv_fma_f64"
};

/* the 64-bit types a device runs natively (GPU_USL_WIDE_*), as USL's
 * semantic features: on a target naming its device USL emulates the others
 * in 32-bit words */
static GPUResult
uslWide64Atoms(const GPUDevice *device, USLCapabilityAtomDesc *atoms, uint32_t *count) {
  if ((device->uslWide64 & GPU_USL_WIDE_INT64)
      && us_cap_atom_init(&atoms[(*count)++],
                          USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                          USL_SEMANTIC_FEATURE_ID_SHADER_INT64,
                          0u,
                          0u) != USLOk) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if ((device->uslWide64 & GPU_USL_WIDE_F64)
      && us_cap_atom_init(&atoms[(*count)++],
                          USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                          USL_SEMANTIC_FEATURE_ID_SHADER_F64,
                          0u,
                          0u) != USLOk) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  return GPU_OK;
}

/* the 8/16-bit integers a device computes with (GPU_USL_INT*); USL keeps
 * the others in 32-bit values */
static GPUResult
uslNarrowIntAtoms(const GPUDevice *device, USLCapabilityAtomDesc *atoms, uint32_t *count) {
  if ((device->uslNarrowInt & GPU_USL_INT8)
      && us_cap_atom_init(&atoms[(*count)++],
                          USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                          USL_SEMANTIC_FEATURE_ID_SHADER_INT8,
                          0u,
                          0u) != USLOk) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if ((device->uslNarrowInt & GPU_USL_INT16)
      && us_cap_atom_init(&atoms[(*count)++],
                          USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                          USL_SEMANTIC_FEATURE_ID_SHADER_INT16,
                          0u,
                          0u) != USLOk) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  return GPU_OK;
}

/* a USL float mode's name, for GPU_USL_LOG */
static const char*
uslFloatModeName(uint32_t flags) {
  return (flags & USL_COMPILE_OPTION_FLAG_STRICT_IEEE) ? "strict IEEE"
         : (flags & USL_COMPILE_OPTION_FLAG_RELAXED_FP) ? "relaxed"
                                                         : "the default";
}

static const char *const gpu_spirvDenormAtoms[] = {
  "spirv_denorm_f16", "spirv_denorm_f32", "spirv_denorm_f64"
};

static const char *const gpu_spirvRteAtoms[] = {
  "spirv_rte_f16", "spirv_rte_f32", "spirv_rte_f64"
};

/* room for every target atom createShaderLibraryFromUSLImpl can add: about
 * 45 on a Vulkan device with every feature, more than USL_RUNTIME_TARGET_MAX_ATOMS
 * accepted (32 until USL raised it) */
#define GPU_USL_TARGET_ATOMS 64u

/* in a PTX payload: the start of the names of the tables with an entry's tensor maps, and what an entry has whose
 * groups run in clusters */
#define USL_TENSOR_MAPS_PREFIX "tensor_maps_"
#define USL_CLUSTER_DIRECTIVE  ".reqnctapercluster"

/* by GPU_USL_NARROW_* bit */
static const char *const gpu_spirvNarrowAtoms[] = {
  "spv_uniform_and_storage_buffer16_bit_access", "spv_storage_push_constant16",
  "spv_storage_buffer8_bit_access", "spv_uniform_and_storage_buffer8_bit_access", "spv_storage_push_constant8"
};

/* by GPU_USL_SUBGROUP_* bit */
static const char *const gpu_spirvSubgroupAtoms[] = {
  "spv_subgroup_ballot", "spv_subgroup_shuffle"
};

static const uint32_t gpu_floatAtomicFeatures[] = {
  USL_SEMANTIC_FEATURE_ID_BUFFER_F32_ATOMIC_ADD,
  USL_SEMANTIC_FEATURE_ID_WORKGROUP_F32_ATOMIC_ADD
};

static int
shaderVisibilityFromUSLStage(uint32_t             stage,
                             GPUShaderStageFlags *outVisibility);

/* a tile kernel's compile for one tile, or a render pipeline's for its
 * samples (emulated imageblocks): its entries alone, from a library's kept
 * artifact, its imageblock atom replaced */
typedef struct ShaderTileCompile {
  const ShaderUSLSource *source;
  const char *const     *entries;
  uint32_t               entryCount;
  const char            *atom;
} ShaderTileCompile;

static GPUResult
createShaderLibraryFromUSLImpl(GPUDevice               *device,
                               const void              *bytecodeData,
                               uint64_t                 bytecodeSize,
                               bool                     disableDiskCache,
                               bool                     texelReads,
                               const ShaderTileCompile *tile,
                               GPUShaderLibrary       **outLibrary);

GPU_HIDE
bool
shaderLibraryTexelReads(const GPUShaderLibrary *library);

/* the device's texel reads, quietly: a module the atom can't make (an artifact packed without it, all a runtime-only
 * USL has, or one the driver refuses) compiles again without it, and only that outcome is reported */
static GPUResult
createShaderLibraryFromUSLTexel(GPUDevice         *device,
                                const void        *bytecodeData,
                                uint64_t           bytecodeSize,
                                bool               disableDiskCache,
                                GPUShaderLibrary **outLibrary) {
  GPUResult rc;
  bool      quiet;

  if (device && device->uslTexelReads) {
    quiet = pipelineReportsQuiet(true);
    rc    = createShaderLibraryFromUSLImpl(device, bytecodeData, bytecodeSize, disableDiskCache, true, NULL, outLibrary);
    pipelineReportsQuiet(quiet);

    if (rc == GPU_OK)
      return rc;

    if (getenv("GPU_USL_LOG"))
      fprintf(stderr, "GPU: USL texel reads: none for this artifact (%d), compiled without them\n", (int)rc);
  }

  return createShaderLibraryFromUSLImpl(device, bytecodeData, bytecodeSize, disableDiskCache, false, NULL, outLibrary);
}

static void
clearShaderUSLSource(GPUShaderLibrary *library) {
  if (!library) {
    return;
  }

  free(library->_uslSource);
  library->_uslSource = NULL;
}

static void
clearShaderMetadata(GPUShaderLibrary *library) {
  if (!library) {
    return;
  }

  free(library->_metadata);
  library->_metadata         = NULL;
  library->_entryInfo        = NULL;
  library->_entryResources   = NULL;
  library->_resourceBindings = NULL;
  library->_staticSamplers   = NULL;
  library->_ptxInfo          = NULL;
  library->_constants        = NULL;
  library->_constantCount    = 0u;
  library->_constantIdsDense = false;
  memset(&library->_reflection, 0, sizeof(library->_reflection));
}

static int
setShaderUSLSource(GPUShaderLibrary        *library,
                   const void              *artifact,
                   uint64_t                 artifactSize,
                   const USLTargetSpec     *target,
                   const USLCompileOptions *options,
                   uint32_t                 moduleGroups,
                   uint32_t                 tileGroup,
                   bool                     disableDiskCache) {
  ShaderUSLSource    *source;
  size_t              atomBytes;
  size_t              totalSize;

  if (!library || !artifact || artifactSize == 0u
      || artifactSize > (uint64_t)SIZE_MAX || !target || !options
      || target->extra_atom_count > USL_RUNTIME_TARGET_MAX_ATOMS
      || (target->extra_atom_count > 0u && !target->extra_atoms)) {
    return 0;
  }

  atomBytes = (size_t)target->extra_atom_count * sizeof(source->atoms[0]);

  if (atomBytes > SIZE_MAX - sizeof(*source)
      || (size_t)artifactSize > SIZE_MAX - sizeof(*source) - atomBytes) {
    return 0;
  }

  totalSize = sizeof(*source) + atomBytes + (size_t)artifactSize;

  if (!(source = malloc(totalSize))) {
    return 0;
  }

  source->artifact         = (uint8_t *)source->atoms + atomBytes;
  source->target           = *target;
  source->options          = *options;
  source->artifactSize     = (size_t)artifactSize;
  source->moduleGroups     = moduleGroups;
  source->tileGroup        = tileGroup;
  source->disableDiskCache = disableDiskCache;

  if (atomBytes > 0u) {
    memcpy(source->atoms, target->extra_atoms, atomBytes);
    source->target.extra_atoms = source->atoms;
  } else {
    source->target.extra_atoms = NULL;
  }

  memcpy(source->artifact, artifact, source->artifactSize);

  clearShaderUSLSource(library);

  library->_uslSource = source;

  return 1;
}

/* special: a target in place of the library's, or NULL */
static GPUResult
compileShaderLibraryEntries(const GPUShaderLibrary     *library,
                            const char *const          *entryPoints,
                            uint32_t                    entryPointCount,
                            const GPUPipelineConstants *constants,
                            const USLTargetSpec        *special,
                            GPUShaderSourceBlob        *outSource) {
  USCompileOutput           output = {0};
  USCompileInput            input  = {0};
  USLTargetSpec             target;
  const ShaderUSLSource    *source;
  const GPUConstant        *value;
  USConstant               *values;
  USResult                  result;
  uint32_t                  encoding;
  uint32_t                  i;
  GPUShaderStageFlags       stage;

  if (!library || !entryPoints || entryPointCount == 0u || !outSource) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  memset(outSource, 0, sizeof(*outSource));

  if (!(source = library->_uslSource)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  target = special ? *special : source->target;

  if (target.backend == USL_BACKEND_DXIL
      && target.profile > USL_TARGET_PROFILE_HLSL_SM_6_8) {
    for (i = 0u; i < entryPointCount; i++) {
      if (getShaderLibraryEntryStage(library, entryPoints[i], &stage)
          && (stage == GPU_SHADER_STAGE_TASK_BIT
              || stage == GPU_SHADER_STAGE_MESH_BIT)) {
        target.profile = USL_TARGET_PROFILE_HLSL_SM_6_8;
        break;
      }
    }
  }

  input.abi_version       = US_COMPILE_INPUT_VERSION;
  input.artifact          = source->artifact;
  input.artifact_size     = source->artifactSize;
  input.target            = &target;
  input.entry_point_names = entryPoints;
  input.entry_point_count = entryPointCount;
  input.options           = &source->options;

  values = NULL;

  if (constants && constants->constantCount != 0u) {
    if (!constants->pConstants || constants->constantCount > USL_RUNTIME_MAX_SPEC_CONSTANTS) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }

    if (!(values = calloc(constants->constantCount, sizeof(*values)))) {
      return GPU_ERROR_OUT_OF_MEMORY;
    }

    for (i = 0u; i < constants->constantCount; i++) {
      value        = &constants->pConstants[i];
      values[i].id = value->id;

      switch (value->type) {
        case GPU_CONSTANT_BOOL:
          values[i].type          = USL_RUNTIME_TYPE_BOOL;
          values[i].value.boolean = value->value.boolean;
          break;
        case GPU_CONSTANT_I32:
          values[i].type      = USL_RUNTIME_TYPE_I32;
          values[i].value.i32 = value->value.i32;
          break;
        case GPU_CONSTANT_U32:
          values[i].type      = USL_RUNTIME_TYPE_U32;
          values[i].value.u32 = value->value.u32;
          break;
        case GPU_CONSTANT_F32:
          values[i].type      = USL_RUNTIME_TYPE_F32;
          values[i].value.f32 = value->value.f32;
          break;
        case GPU_CONSTANT_I64:
          values[i].type      = USL_RUNTIME_TYPE_I64;
          values[i].value.i64 = value->value.i64;
          break;
        case GPU_CONSTANT_U64:
          values[i].type      = USL_RUNTIME_TYPE_U64;
          values[i].value.u64 = value->value.u64;
          break;
        case GPU_CONSTANT_F64:
          values[i].type      = USL_RUNTIME_TYPE_F64;
          values[i].value.f64 = value->value.f64;
          break;
        case GPU_CONSTANT_F16:
          values[i].type      = USL_RUNTIME_TYPE_F16;
          values[i].value.f16 = value->value.f16;
          break;
        case GPU_CONSTANT_I8:
          values[i].type     = USL_RUNTIME_TYPE_I8;
          values[i].value.i8 = value->value.i8;
          break;
        case GPU_CONSTANT_U8:
          values[i].type     = USL_RUNTIME_TYPE_U8;
          values[i].value.u8 = value->value.u8;
          break;
        case GPU_CONSTANT_I16:
          values[i].type      = USL_RUNTIME_TYPE_I16;
          values[i].value.i16 = value->value.i16;
          break;
        case GPU_CONSTANT_U16:
          values[i].type      = USL_RUNTIME_TYPE_U16;
          values[i].value.u16 = value->value.u16;
          break;
        default:
          free(values);
          return GPU_ERROR_UNSUPPORTED;
      }
    }

    input.constants      = values;
    input.constant_count = constants->constantCount;
  }

  if (source->disableDiskCache) {
    input.flags |= US_COMPILE_INPUT_FLAG_DISABLE_DISK_CACHE;
  }

  if (getenv("GPU_USL_LOG")) {
    fprintf(stderr,
            "GPU: USL entry compile begin (entry=%s, profile=%06x)\n",
            entryPointCount == 1u ? entryPoints[0] : "<multiple>",
            (unsigned)target.profile);
  }

  encoding = target.backend == USL_BACKEND_SPIRV
             || target.backend == USL_BACKEND_DXIL
               ? USL_RUNTIME_EMBEDDED_BLOB_ENCODING_BINARY
               : USL_RUNTIME_EMBEDDED_BLOB_ENCODING_TEXT;
  result   = us_compile(&input, &output);
  free(values);

  if (getenv("GPU_USL_LOG")) {
    fprintf(stderr,
            "GPU: USL entry compile end (entry=%s, result=%d, size=%zu)\n",
            entryPointCount == 1u ? entryPoints[0] : "<multiple>",
            (int)result,
            output.backend_size);
  }

  if (result != USLOk
      || output.backend != source->target.backend
      || output.encoding != encoding
      || !output.backend_data || output.backend_size == 0u) {
    us_free_compile_output(&output);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  outSource->data     = output.backend_data;
  outSource->size     = (uint64_t)output.backend_size;
  output.backend_data = NULL;
  us_free_compile_output(&output);

  return GPU_OK;
}

static void
clearShaderReflection(GPUShaderReflection *reflection) {
  if (!reflection) {
    return;
  }

  free((void *)reflection->pResources);
  memset(reflection, 0, sizeof(*reflection));
}

static int
uslRuntimeInfoIsUsable(const USRuntimeInfo *runtimeInfo) {
  return runtimeInfo
         && runtimeInfo->abi_version == USL_RUNTIME_INFO_VERSION;
}

static int
subgroupOperationsFromUSL(uint32_t                          uslOperations,
                          GPUBackendSubgroupOperationFlags *outOperations) {
  const uint32_t                   knownOperations = USL_RUNTIME_SUBGROUP_OPERATION_BASIC
                                                     | USL_RUNTIME_SUBGROUP_OPERATION_SHUFFLE
                                                     | USL_RUNTIME_SUBGROUP_OPERATION_SHUFFLE_RELATIVE
                                                     | USL_RUNTIME_SUBGROUP_OPERATION_ARITHMETIC
                                                     | USL_RUNTIME_SUBGROUP_OPERATION_BALLOT
                                                     | USL_RUNTIME_SUBGROUP_OPERATION_VOTE;
  GPUBackendSubgroupOperationFlags operations;

  if (!outOperations || (uslOperations & ~knownOperations) != 0u) {
    return 0;
  }

  operations = 0u;

  if ((uslOperations & USL_RUNTIME_SUBGROUP_OPERATION_BASIC) != 0u) {
    operations |= GPU_BACKEND_SUBGROUP_OPERATION_BASIC_BIT;
  }

  if ((uslOperations & USL_RUNTIME_SUBGROUP_OPERATION_SHUFFLE) != 0u) {
    operations |= GPU_BACKEND_SUBGROUP_OPERATION_SHUFFLE_BIT;
  }

  if ((uslOperations & USL_RUNTIME_SUBGROUP_OPERATION_SHUFFLE_RELATIVE) != 0u) {
    operations |= GPU_BACKEND_SUBGROUP_OPERATION_SHUFFLE_RELATIVE_BIT;
  }

  if ((uslOperations & USL_RUNTIME_SUBGROUP_OPERATION_ARITHMETIC) != 0u) {
    operations |= GPU_BACKEND_SUBGROUP_OPERATION_ARITHMETIC_BIT;
  }

  if ((uslOperations & USL_RUNTIME_SUBGROUP_OPERATION_BALLOT) != 0u) {
    operations |= GPU_BACKEND_SUBGROUP_OPERATION_BALLOT_BIT;
  }

  if ((uslOperations & USL_RUNTIME_SUBGROUP_OPERATION_VOTE) != 0u) {
    operations |= GPU_BACKEND_SUBGROUP_OPERATION_VOTE_BIT;
  }

  *outOperations = operations;

  return 1;
}

static int
subgroupMatrixComponentFromUSL(uint32_t                           elementKind,
                               GPUSubgroupMatrixComponentTypeEXT *outType) {
  if (!outType) {
    return 0;
  }

  switch (elementKind) {
    case USL_RUNTIME_ELEM_I8:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_I8_EXT;
      return 1;
    case USL_RUNTIME_ELEM_I16:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_I16_EXT;
      return 1;
    case USL_RUNTIME_ELEM_I32:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_I32_EXT;
      return 1;
    case USL_RUNTIME_ELEM_I64:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_I64_EXT;
      return 1;
    case USL_RUNTIME_ELEM_U8:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_U8_EXT;
      return 1;
    case USL_RUNTIME_ELEM_U16:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_U16_EXT;
      return 1;
    case USL_RUNTIME_ELEM_U32:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_U32_EXT;
      return 1;
    case USL_RUNTIME_ELEM_U64:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_U64_EXT;
      return 1;
    case USL_RUNTIME_ELEM_F16:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_F16_EXT;
      return 1;
    case USL_RUNTIME_ELEM_F32:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_F32_EXT;
      return 1;
    case USL_RUNTIME_ELEM_F64:
      *outType = GPU_SUBGROUP_MATRIX_COMPONENT_F64_EXT;
      return 1;
    default:
      return 0;
  }
}

/* the most 8x8 tiles USL cuts one matrix into */
#define GPU_SUBGROUP_MATRIX_TILES_MAX 16u

/* a rows x cols matrix the property's: its own shape, or for an 8x8x8 one
 * whole 8x8 tiles (USL cuts it into those, the device's or held in
 * registers) */
static int
subgroupMatrixShapeMatches(uint32_t rows,
                           uint32_t cols,
                           uint32_t propertyRows,
                           uint32_t propertyCols,
                           int      tiles) {
  if (rows == propertyRows && cols == propertyCols)
    return 1;

  return tiles && rows != 0u && cols != 0u && rows % 8u == 0u && cols % 8u == 0u
         && (rows / 8u) * (cols / 8u) <= GPU_SUBGROUP_MATRIX_TILES_MAX;
}

static int
subgroupMatrixPropertyMatches(const GPUSubgroupMatrixPropertiesEXT      *property,
                              const USLRuntimeSubgroupMatrixRequirement *requirement) {
  GPUSubgroupMatrixComponentTypeEXT type;
  GPUShaderStageFlags               stage;
  GPUSubgroupMatrixComponentTypeEXT aType;
  GPUSubgroupMatrixComponentTypeEXT bType;
  GPUSubgroupMatrixComponentTypeEXT cType;
  GPUSubgroupMatrixComponentTypeEXT resultType;
  int                               tiles;

  if (!property || !requirement || requirement->flags != 0u
      || requirement->scope != USL_RUNTIME_SUBGROUP_MATRIX_SCOPE_SUBGROUP
      || property->scope != GPU_SUBGROUP_MATRIX_SCOPE_SUBGROUP_EXT
      || property->saturatingAccumulation
      || !shaderVisibilityFromUSLStage(requirement->stage, &stage)
      || (property->stages & stage) == 0u) {
    return 0;
  }

  tiles = property->m == 8u && property->n == 8u && property->k == 8u;

  if (requirement->operation == USL_RUNTIME_SUBGROUP_MATRIX_OPERATION_MAD) {
    return subgroupMatrixComponentFromUSL(requirement->a_element_kind,
                                          &aType)
           && subgroupMatrixComponentFromUSL(requirement->b_element_kind,
                                             &bType)
           && subgroupMatrixComponentFromUSL(requirement->c_element_kind,
                                             &cType)
           && subgroupMatrixComponentFromUSL(requirement->result_element_kind,
                                             &resultType)
           && subgroupMatrixShapeMatches(requirement->m, requirement->k, property->m, property->k, tiles)
           && subgroupMatrixShapeMatches(requirement->k, requirement->n, property->k, property->n, tiles)
           && subgroupMatrixShapeMatches(requirement->m, requirement->n, property->m, property->n, tiles)
           && property->aType == aType && property->bType == bType
           && property->cType == cType && property->resultType == resultType;
  }

  if (requirement->operation != USL_RUNTIME_SUBGROUP_MATRIX_OPERATION_LOAD
      && requirement->operation != USL_RUNTIME_SUBGROUP_MATRIX_OPERATION_STORE
      && requirement->operation != USL_RUNTIME_SUBGROUP_MATRIX_OPERATION_FILL) {
    return 0;
  }

  if (!subgroupMatrixComponentFromUSL(requirement->element_kind, &type)) {
    return 0;
  }

  switch (requirement->use) {
    case USL_RUNTIME_SUBGROUP_MATRIX_USE_A:
      return subgroupMatrixShapeMatches(requirement->rows, requirement->cols, property->m, property->k, tiles)
             && type == property->aType;
    case USL_RUNTIME_SUBGROUP_MATRIX_USE_B:
      return subgroupMatrixShapeMatches(requirement->rows, requirement->cols, property->k, property->n, tiles)
             && type == property->bType;
    case USL_RUNTIME_SUBGROUP_MATRIX_USE_ACCUMULATOR:
      return subgroupMatrixShapeMatches(requirement->rows, requirement->cols, property->m, property->n, tiles)
             && type == (requirement->operation ==
                        USL_RUNTIME_SUBGROUP_MATRIX_OPERATION_STORE
                       ? property->resultType
                       : property->cType);
    default:
      return 0;
  }
}

/* subgroup matrices: the entries whose shapes and types the device has no
 * property for, or all that use them where the feature isn't enabled */
static int
subgroupMatrixEntriesUnsupported(const GPUDevice         *device,
                                 const USRuntimeInfo     *runtimeInfo,
                                 const GPUShaderEntrySet *refused,
                                 GPUShaderEntrySet       *outUnsupported) {
  const USLRuntimeSubgroupMatrixRequirement *requirement;
  GPUSubgroupMatrixPropertiesEXT            *properties;
  size_t                                     propertyBytes;
  uint32_t                                   propertyCount;
  uint32_t                                   i;
  uint32_t                                   j;
  bool                                       used;

  properties = NULL;
  used       = false;

  if (runtimeInfo->subgroup_matrix_requirement_count == 0u)
    return 1;

  if (!runtimeInfo->subgroup_matrix_requirements)
    return 0;

  for (i = 0u; i < runtimeInfo->subgroup_matrix_requirement_count; i++) {
    requirement = &runtimeInfo->subgroup_matrix_requirements[i];

    if (requirement->entry_index >= runtimeInfo->entry_point_count)
      return 0;

    used = used || (!shaderEntrySetHas(refused, requirement->entry_index)
                    && !shaderEntrySetHas(outUnsupported, requirement->entry_index));
  }

  if (!used)
    return 1;

  propertyCount = 0u;

  if (device->adapter && GPUIsFeatureEnabled(device, GPU_FEATURE_SUBGROUP_MATRIX)
      && GPUGetSubgroupMatrixPropertiesEXT(device->adapter, &propertyCount, NULL) == GPU_OK
      && propertyCount != 0u && SIZE_MAX / propertyCount >= sizeof(*properties)) {
    propertyBytes = (size_t)propertyCount * sizeof(*properties);

    if (!(properties = malloc(propertyBytes)))
      return 0;

    if (GPUGetSubgroupMatrixPropertiesEXT(device->adapter, &propertyCount, properties) != GPU_OK)
      propertyCount = 0u;
  } else {
    propertyCount = 0u;
  }

  for (i = 0u; i < runtimeInfo->subgroup_matrix_requirement_count; i++) {
    requirement = &runtimeInfo->subgroup_matrix_requirements[i];

    /* one already refused, or found unsupported, needs no more looks */
    if (shaderEntrySetHas(refused, requirement->entry_index)
        || shaderEntrySetHas(outUnsupported, requirement->entry_index))
      continue;

    for (j = 0u; j < propertyCount; j++) {
      if (subgroupMatrixPropertyMatches(&properties[j], requirement))
        break;
    }

    if (j == propertyCount)
      shaderEntrySetAdd(outUnsupported, requirement->entry_index);
  }

  free(properties);

  return 1;
}

/*
 * the entries a device can't run for a feature the USL target can't tell:
 * descriptor indexing it hasn't enabled, subgroup operations its stage lacks,
 * subgroup matrix shapes it has no property for, tile kernels without tile
 * shaders. they are refused as the target's are (uslRunnableEntries); the
 * library's other entries run. entries already refused aren't looked at; 0
 * for a reflection that can't be read. outUnsupported: an empty set as wide as
 * the entries'
 */
static int
shaderEntriesUnsupported(const GPUDevice         *device,
                         const USRuntimeInfo     *runtimeInfo,
                         const GPUShaderEntrySet *refused,
                         GPUShaderEntrySet       *outUnsupported) {
  const USLRuntimeCapabilityRequirement *requirement;
  const USLRuntimeCapabilityRequirement *previousRequirement;
  const USLRuntimeEntryPoint            *entry;
  GPUApi                                *api;
  GPUBackendSubgroupOperationFlags       operations;
  GPUShaderStageFlags                    stage;
  uint32_t                               flags;
  uint32_t                               i;
  uint32_t                               j;
  bool                                   descriptorIndexingEnabled;
  bool                                   tileShadersEnabled;
  bool                                   groupRequiresIndexing;
  bool                                   clauseRequiresIndexing;
  bool                                   unsupported;

  flags = USL_BYTECODE_RUNTIME_INFO_FLAG_CAPABILITY_REQUIREMENT_OVERFLOW
          | USL_BYTECODE_RUNTIME_INFO_FLAG_SUBGROUP_MATRIX_REQUIREMENT_OVERFLOW;

  if (!device || !(api = deviceApi(device)) || !uslRuntimeInfoIsUsable(runtimeInfo)
      || (runtimeInfo->flags & flags) != 0u
      || (runtimeInfo->capability_requirement_count && !runtimeInfo->capability_requirements)) {
    return 0;
  }

  for (i = 0u; i < runtimeInfo->capability_requirement_count; i++) {
    requirement = &runtimeInfo->capability_requirements[i];

    if ((requirement->flags & USL_RUNTIME_CAPABILITY_REQUIREMENT_FLAG_ATOM_OVERFLOW) != 0u
        || requirement->atom_count != requirement->atom_total_count
        || (requirement->atom_count && !requirement->atoms)) {
      return 0;
    }
  }

  descriptorIndexingEnabled = GPUIsFeatureEnabled(device, GPU_FEATURE_DESCRIPTOR_INDEXING);
  tileShadersEnabled        = GPUIsFeatureEnabled(device, GPU_FEATURE_TILE_SHADERS);

  for (i = 0u; i < runtimeInfo->entry_point_count; i++) {
    entry = &runtimeInfo->entry_points[i];

    if (shaderEntrySetHas(refused, i))
      continue;

    if (entry->capability_requirement_start > runtimeInfo->capability_requirement_count
        || entry->capability_requirement_count
             > runtimeInfo->capability_requirement_count - entry->capability_requirement_start)
      return 0;

    unsupported = (entry->execution_flags & GPUShaderEntryExecutionTileBit) && !tileShadersEnabled;

    /* reflected groups are conjunctive; their consecutive clauses are alternatives. */

    previousRequirement   = NULL;
    groupRequiresIndexing = false;

    for (j = 0u; !unsupported && !descriptorIndexingEnabled && j < entry->capability_requirement_count; j++) {
      requirement = &runtimeInfo->capability_requirements[entry->capability_requirement_start + j];

      if (!previousRequirement
          || requirement->function_index != previousRequirement->function_index
          || requirement->stage != previousRequirement->stage
          || requirement->group_index != previousRequirement->group_index) {
        unsupported           = groupRequiresIndexing;
        groupRequiresIndexing = true;
      }

      clauseRequiresIndexing = false;

      for (uint32_t k = 0u; k < requirement->atom_count; k++) {
        if (requirement->atoms[k].family == USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE
            && requirement->atoms[k].id == USL_SEMANTIC_FEATURE_ID_DESCRIPTOR_INDEXING) {
          clauseRequiresIndexing = true;
          break;
        }
      }

      groupRequiresIndexing = groupRequiresIndexing && clauseRequiresIndexing;
      previousRequirement   = requirement;
    }

    unsupported = unsupported || groupRequiresIndexing;

    /* in a stage without the device's own, subgroups are one lane wide: any entry runs */
    if (!unsupported && entry->subgroup_operation_flags != USL_RUNTIME_SUBGROUP_OPERATION_NONE
        && (!shaderVisibilityFromUSLStage(entry->stage, &stage) || (device->subgroupStages & stage))) {
      unsupported = !api->device.supportsSubgroupOperations
                    || !shaderVisibilityFromUSLStage(entry->stage, &stage)
                    || !subgroupOperationsFromUSL(entry->subgroup_operation_flags, &operations)
                    || !api->device.supportsSubgroupOperations(device->adapter, stage, operations);
    }

    if (unsupported)
      shaderEntrySetAdd(outUnsupported, i);
  }

  return subgroupMatrixEntriesUnsupported(device, runtimeInfo, refused, outUnsupported);
}

static int
shaderVisibilityFromUSLStage(uint32_t stage, GPUShaderStageFlags *outVisibility) {
  if (!outVisibility) {
    return 0;
  }

  switch (stage) {
    case USL_RUNTIME_STAGE_VERTEX:
      *outVisibility = GPU_SHADER_STAGE_VERTEX_BIT;
      return 1;
    case USL_RUNTIME_STAGE_FRAGMENT:
      *outVisibility = GPU_SHADER_STAGE_FRAGMENT_BIT;
      return 1;
    case USL_RUNTIME_STAGE_COMPUTE:
    case USL_RUNTIME_STAGE_NODE:
      *outVisibility = GPU_SHADER_STAGE_COMPUTE_BIT;
      return 1;
    case USL_RUNTIME_STAGE_TASK:
      *outVisibility = GPU_SHADER_STAGE_TASK_BIT;
      return 1;
    case USL_RUNTIME_STAGE_MESH:
      *outVisibility = GPU_SHADER_STAGE_MESH_BIT;
      return 1;
    case USL_RUNTIME_STAGE_RAY_GENERATION:
      *outVisibility = GPU_SHADER_STAGE_RAY_GENERATION_BIT;
      return 1;
    case USL_RUNTIME_STAGE_MISS:
      *outVisibility = GPU_SHADER_STAGE_MISS_BIT;
      return 1;
    case USL_RUNTIME_STAGE_CLOSEST_HIT:
      *outVisibility = GPU_SHADER_STAGE_CLOSEST_HIT_BIT;
      return 1;
    case USL_RUNTIME_STAGE_ANY_HIT:
      *outVisibility = GPU_SHADER_STAGE_ANY_HIT_BIT;
      return 1;
    case USL_RUNTIME_STAGE_INTERSECTION:
      *outVisibility = GPU_SHADER_STAGE_INTERSECTION_BIT;
      return 1;
    case USL_RUNTIME_STAGE_CALLABLE:
      *outVisibility = GPU_SHADER_STAGE_CALLABLE_BIT;
      return 1;
    default:
      return 0;
  }
}

static uint64_t
shaderNameHash(const char *name, size_t length) {
  uint64_t hash = UINT64_C(1469598103934665603);
  size_t   i;

  for (i = 0u; i < length; i++) {
    hash ^= (uint8_t)name[i];
    hash *= UINT64_C(1099511628211);
  }

  return hash;
}

/* an empty set of `words` words: in place for one */
static bool
entrySetInitWords(GPUShaderEntrySet *set, uint32_t words) {
  set->word  = 0u;
  set->words = words > 1u ? (uint64_t *)calloc(words, sizeof(uint64_t)) : NULL;

  return words <= 1u || set->words;
}

static bool
entrySetAnyWords(const GPUShaderEntrySet *set, uint32_t words) {
  uint32_t i;

  if (!set->words)
    return set->word != 0u;

  for (i = 0u; i < words; i++) {
    if (set->words[i])
      return true;
  }

  return false;
}

static uint32_t
entrySetWordsFor(uint32_t entryCount) {
  return entryCount > 64u ? (entryCount + 63u) / 64u : 1u;
}

/* entry names for a compile by name: a few in place, more on the heap */
typedef struct ShaderEntryNames {
  const char **items;
  uint32_t     count;
  uint32_t     capacity;
  const char  *local[16];
} ShaderEntryNames;

static bool
shaderEntryNamesReserve(ShaderEntryNames *names, uint32_t count) {
  const char **items;

  names->count = 0u;

  if (count <= names->capacity)
    return true;

  if (count <= GPU_ARRAY_LEN(names->local)) {
    names->items    = names->local;
    names->capacity = GPU_ARRAY_LEN(names->local);
    return true;
  }

  if (!(items = (const char **)malloc((size_t)count * sizeof(*items))))
    return false;

  if (names->items != names->local)
    free((void *)names->items);

  names->items    = items;
  names->capacity = count;

  return true;
}

static void
shaderEntryNamesFree(ShaderEntryNames *names) {
  if (names->items != names->local)
    free((void *)names->items);

  names->items    = NULL;
  names->count    = 0u;
  names->capacity = 0u;
}

static const ShaderEntryInfo*
findShaderEntryIn(const ShaderEntryInfoList *list, const char *entryPoint) {
  const ShaderEntryInfo        *entry;
  uint64_t                      hash;
  size_t                        length;
  uint32_t                      i;

  if (!list || !entryPoint) {
    return NULL;
  }

  length = strlen(entryPoint);

  if (length > UINT32_MAX) {
    return NULL;
  }

  hash = shaderNameHash(entryPoint, length);

  if (list->slotMask) {
    for (i = (uint32_t)hash & list->slotMask; list->slots[i]; i = (i + 1u) & list->slotMask) {
      entry = &list->entries[list->slots[i] - 1u];

      if (entry->nameHash == hash && entry->nameLength == (uint32_t)length
          && memcmp(entry->name, entryPoint, length) == 0)
        return entry;
    }

    return NULL;
  }

  for (i = 0u; i < list->count; i++) {
    entry = &list->entries[i];

    if (entry->nameHash == hash
        && entry->nameLength == (uint32_t)length
        && memcmp(entry->name, entryPoint, length) == 0) {
      return entry;
    }
  }

  return NULL;
}

static const ShaderEntryInfo*
findShaderEntry(const GPUShaderLibrary *library, const char *entryPoint) {
  return library ? findShaderEntryIn(library->_entryInfo, entryPoint) : NULL;
}

static int
executionGraphEntryInfo(const ShaderEntryInfo            *entry,
                        GPUShaderExecutionGraphEntryInfo *outEntry) {
  if (!entry || !outEntry || entry->runtimeStage != USL_RUNTIME_STAGE_NODE) {
    return 0;
  }

  outEntry->entryPoint      = entry->name;
  outEntry->nodeName        = entry->nodeName ? entry->nodeName : entry->name;
  outEntry->nodeIndex       = entry->nodeIndex;
  outEntry->recordSizeBytes = entry->payloadSizeBytes;
  outEntry->nodeLaunch      = entry->nodeLaunch;
  outEntry->programEntry    = entry->nodeProgramEntry;

  return 1;
}

/* a read-only array of fixed size is constants to HLSL, DXIL and SPIR-V: a cbuffer, a uniform block. metal and
 * wgsl read it from storage, as every target does an unsized array or an array of buffer views */
static bool
uslArrayIsUniform(GPUBackend backend, const USLRuntimeResource *resource) {
  return (backend == GPU_BACKEND_DX12 || backend == GPU_BACKEND_VULKAN)
         && resource->hlsl_register_class == (uint32_t)'b';
}

static int
bindingTypeFromUSLResource(GPUBackend                backend,
                           const USLRuntimeResource *resource,
                           GPUBindingType           *outType) {
  uint32_t typeKind;

  if (!resource || !outType) {
    return 0;
  }

  typeKind = resource->type.kind == USL_RUNTIME_TYPE_ARRAY
               ? resource->type.array_element_kind
               : resource->type.kind;

  switch (resource->kind) {
    case USL_RUNTIME_RESOURCE_BUFFER:
      if (resource->access != USL_RUNTIME_IMAGE_ACCESS_READ) {
        *outType = GPU_BINDING_STORAGE_BUFFER;
      } else if (resource->type.kind == USL_RUNTIME_TYPE_ARRAY && !uslArrayIsUniform(backend, resource)) {
        *outType = GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
      } else {
        *outType = GPU_BINDING_UNIFORM_BUFFER;
      }
      return 1;
    case USL_RUNTIME_RESOURCE_TEXTURE:
      *outType = resource->type.texture_dim == USL_RUNTIME_TEXTURE_DIM_BUFFER
                   ? GPU_BINDING_TEXEL_BUFFER
                   : GPU_BINDING_SAMPLED_TEXTURE;
      return 1;
    case USL_RUNTIME_RESOURCE_IMAGE:
      /* as declared: a read-only image a backend reads as a texture that
       * samples (no storage of its format, WebGPU's sampled reads) binds as
       * one there, its layout's storage texture standing for it */
      *outType = resource->access == USL_RUNTIME_IMAGE_ACCESS_READ && typeKind == USL_RUNTIME_TYPE_TEXTURE
                   ? GPU_BINDING_SAMPLED_TEXTURE
                   : GPU_BINDING_STORAGE_TEXTURE;
      return 1;
    case USL_RUNTIME_RESOURCE_SAMPLER:
      *outType = GPU_BINDING_SAMPLER;
      return 1;
    case USL_RUNTIME_RESOURCE_ACCELERATION_STRUCTURE:
      *outType = GPU_BINDING_ACCELERATION_STRUCTURE;
      return 1;
    case USL_RUNTIME_RESOURCE_SAMPLER_FEEDBACK:
      *outType = GPU_BINDING_SAMPLER_FEEDBACK_EXT;
      return 1;
    default:
      return 0;
  }
}

static GPUTextureSampleType
textureSampleTypeFromUSL(const USLRuntimeTypeDesc *type);

static const USLRuntimeResource *
findRuntimeResource(const USRuntimeInfo *runtimeInfo,
                    uint32_t             entryIndex,
                    uint32_t             paramIndex);

/* a WebGPU sampler that samples a depth, integer or unfilterable texture in any
   used entry binds as non-filtering (a filtering one can't pair with them); every
   entry sharing the binding agrees. pairs the reflection couldn't list leave it
   filtering */
static bool
webgpuSamplerUnfilterable(const USRuntimeInfo *runtimeInfo, const USLRuntimeResource *resource) {
  const USLRuntimeSampledTexturePair *pair;
  const USLRuntimeResource           *peer, *texture;
  GPUTextureSampleType                sampleType;
  uint32_t                            i, k;

  if (!runtimeInfo->sampled_texture_pairs
      || (runtimeInfo->flags & (USL_BYTECODE_RUNTIME_INFO_FLAG_SAMPLED_TEXTURE_PAIR_OVERFLOW
                                | USL_BYTECODE_RUNTIME_INFO_FLAG_SAMPLED_TEXTURE_PAIR_INVALID))) {
    return false;
  }

  for (i = 0u; i < runtimeInfo->resource_count; i++) {
    peer = &runtimeInfo->resources[i];

    if (!peer->used || peer->kind != USL_RUNTIME_RESOURCE_SAMPLER || peer->group != resource->group
        || peer->binding != resource->binding) {
      continue;
    }

    for (k = 0u; k < runtimeInfo->sampled_texture_pair_count; k++) {
      pair = &runtimeInfo->sampled_texture_pairs[k];

      if (pair->entry_index != peer->entry_index || pair->sampler_param_index != peer->param_index
          || (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_STATIC_SAMPLER)
          || !(texture = findRuntimeResource(runtimeInfo, pair->entry_index, pair->texture_param_index))) {
        continue;
      }

      sampleType = textureSampleTypeFromUSL(&texture->type);

      if (sampleType != GPU_TEXTURE_SAMPLE_TYPE_FLOAT)
        return true;
    }
  }

  return false;
}

static GPUBindingType
webgpuStorageAccess(const USRuntimeInfo *runtimeInfo, const USLRuntimeResource *resource) {
  const USLRuntimeResource *peer;
  uint32_t                 i;

  /* a shared WGSL buffer declaration uses read_write if any used entry writes. */
  for (i = 0u; i < runtimeInfo->resource_count; i++) {
    peer = &runtimeInfo->resources[i];

    if (peer->used && peer->kind == USL_RUNTIME_RESOURCE_BUFFER
        && peer->type.kind == USL_RUNTIME_TYPE_ARRAY
        && peer->access != USL_RUNTIME_IMAGE_ACCESS_READ
        && peer->group == resource->group && peer->binding == resource->binding)
      return GPU_BINDING_STORAGE_BUFFER;
  }

  return GPU_BINDING_READ_ONLY_STORAGE_BUFFER;
}

static int
textureViewTypeFromUSL(uint32_t source, GPUTextureViewType *outType) {
  if (!outType) {
    return 0;
  }

  switch (source) {
    case USL_RUNTIME_TEXTURE_DIM_1D:
      *outType = GPU_TEXTURE_VIEW_1D;
      return 1;
    case USL_RUNTIME_TEXTURE_DIM_1D_ARRAY:
      *outType = GPU_TEXTURE_VIEW_1D_ARRAY;
      return 1;
    case USL_RUNTIME_TEXTURE_DIM_2D:
    case USL_RUNTIME_TEXTURE_DIM_2D_MS:
      *outType = GPU_TEXTURE_VIEW_2D;
      return 1;
    case USL_RUNTIME_TEXTURE_DIM_2D_ARRAY:
    case USL_RUNTIME_TEXTURE_DIM_2D_MS_ARRAY:
      *outType = GPU_TEXTURE_VIEW_2D_ARRAY;
      return 1;
    case USL_RUNTIME_TEXTURE_DIM_CUBE:
      *outType = GPU_TEXTURE_VIEW_CUBE;
      return 1;
    case USL_RUNTIME_TEXTURE_DIM_CUBE_ARRAY:
      *outType = GPU_TEXTURE_VIEW_CUBE_ARRAY;
      return 1;
    case USL_RUNTIME_TEXTURE_DIM_3D:
      *outType = GPU_TEXTURE_VIEW_3D;
      return 1;
    default:
      return 0;
  }
}

static GPUTextureSampleType
textureSampleTypeFromUSL(const USLRuntimeTypeDesc *type) {
  if (type
      && (type->texture_content == USL_RUNTIME_TEXTURE_CONTENT_DEPTH
          || type->texture_content == USL_RUNTIME_TEXTURE_CONTENT_DEPTH_STENCIL)) {
    return GPU_TEXTURE_SAMPLE_TYPE_DEPTH;
  }

  switch (type ? type->elem_kind : USL_RUNTIME_ELEM_UNKNOWN) {
    case USL_RUNTIME_ELEM_I8:
    case USL_RUNTIME_ELEM_I16:
    case USL_RUNTIME_ELEM_I32:
    case USL_RUNTIME_ELEM_I64:
      return GPU_TEXTURE_SAMPLE_TYPE_SINT;
    case USL_RUNTIME_ELEM_BOOL:
    case USL_RUNTIME_ELEM_U8:
    case USL_RUNTIME_ELEM_U16:
    case USL_RUNTIME_ELEM_U32:
    case USL_RUNTIME_ELEM_U64:
      return GPU_TEXTURE_SAMPLE_TYPE_UINT;
    default:
      return type && type->is_multisampled
               ? GPU_TEXTURE_SAMPLE_TYPE_UNFILTERABLE_FLOAT
               : GPU_TEXTURE_SAMPLE_TYPE_FLOAT;
  }
}

static GPUStorageTextureAccess
storageTextureAccessFromUSL(uint32_t access) {
  switch (access) {
    case USL_RUNTIME_IMAGE_ACCESS_READ:
      return GPU_STORAGE_TEXTURE_ACCESS_READ_ONLY;
    case USL_RUNTIME_IMAGE_ACCESS_READ_WRITE:
      return GPU_STORAGE_TEXTURE_ACCESS_READ_WRITE;
    default:
      return GPU_STORAGE_TEXTURE_ACCESS_WRITE_ONLY;
  }
}

static GPUFormat
storageTextureFormatFromUSL(uint32_t format) {
  return format < GPU_ARRAY_LEN(gpu_storageFormats)
           ? gpu_storageFormats[format]
           : GPU_FORMAT_UNDEFINED;
}

static int
bindingLayoutFromUSLResource(const USLRuntimeResource    *resource,
                             GPUBindingType               bindingType,
                             GPUShaderResourceReflection *out) {
  if (!resource || !out) {
    return 0;
  }

  switch (bindingType) {
    case GPU_BINDING_UNIFORM_BUFFER:
    case GPU_BINDING_READ_ONLY_STORAGE_BUFFER:
    case GPU_BINDING_STORAGE_BUFFER:
      out->buffer.minBindingSize = resource->buffer_min_binding_size;
      out->buffer.strideBytes    = resource->buffer_stride_bytes;
      out->buffer.byteAddress    =
        (resource->buffer_access & USL_RUNTIME_BUFFER_ACCESS_BYTE_ADDRESS) != 0u
        || (bindingType != GPU_BINDING_UNIFORM_BUFFER && resource->buffer_stride_bytes == 0u);
      out->buffer.texelView      = bindingType == GPU_BINDING_READ_ONLY_STORAGE_BUFFER
                                       && (resource->buffer_access & USL_RUNTIME_BUFFER_ACCESS_TEXEL_READS)
                                     ? storageTextureFormatFromUSL(resource->type.texel_format)
                                     : GPU_FORMAT_UNDEFINED;
      return 1;
    case GPU_BINDING_SAMPLED_TEXTURE:
      if (!textureViewTypeFromUSL(resource->type.texture_dim,
                                  &out->sampledTexture.viewType)) {
        return 0;
      }

      out->sampledTexture.sampleType =
        textureSampleTypeFromUSL(&resource->type);
      out->sampledTexture.multisampled = resource->type.is_multisampled != 0u;
      return 1;
    case GPU_BINDING_TEXEL_BUFFER:
      out->texelBuffer.format     = resource->type.texel_format
                                      ? storageTextureFormatFromUSL(resource->type.texel_format)
                                      : GPU_FORMAT_UNDEFINED;
      out->texelBuffer.sampleType = textureSampleTypeFromUSL(&resource->type);
      return 1;
    case GPU_BINDING_STORAGE_TEXTURE:
      if (!textureViewTypeFromUSL(resource->type.texture_dim,
                                  &out->storageTexture.viewType)) {
        return 0;
      }

      out->storageTexture.format =
        storageTextureFormatFromUSL(resource->type.texel_format);

      if (out->storageTexture.format == GPU_FORMAT_UNDEFINED) {
        return 0;
      }

      out->storageTexture.access =
        storageTextureAccessFromUSL(resource->type.image_access);
      return 1;
    case GPU_BINDING_SAMPLER:
      out->sampler.type = resource->type.sampler_kind ==
                            USL_RUNTIME_SAMPLER_COMPARISON
                            ? GPU_SAMPLER_BINDING_COMPARISON
                            : GPU_SAMPLER_BINDING_FILTERING;
      return 1;
    default:
      return 1;
  }
}

static int
shaderResourceLayoutEqual(const GPUShaderResourceReflection *a,
                          const GPUShaderResourceReflection *b) {
  if (!a || !b || a->bindingType != b->bindingType) {
    return 0;
  }

  switch (a->bindingType) {
    case GPU_BINDING_UNIFORM_BUFFER:
    case GPU_BINDING_READ_ONLY_STORAGE_BUFFER:
    case GPU_BINDING_STORAGE_BUFFER:
      return a->buffer.minBindingSize == b->buffer.minBindingSize
             && a->buffer.strideBytes == b->buffer.strideBytes
             && a->buffer.byteAddress == b->buffer.byteAddress
             && a->buffer.texelView == b->buffer.texelView;
    case GPU_BINDING_SAMPLED_TEXTURE:
      return a->sampledTexture.viewType == b->sampledTexture.viewType
             && a->sampledTexture.sampleType == b->sampledTexture.sampleType
             && a->sampledTexture.multisampled == b->sampledTexture.multisampled;
    case GPU_BINDING_STORAGE_TEXTURE:
      return a->storageTexture.viewType == b->storageTexture.viewType
             && a->storageTexture.format == b->storageTexture.format
             && a->storageTexture.access == b->storageTexture.access;
    case GPU_BINDING_SAMPLER:
      return a->sampler.type == b->sampler.type;
    case GPU_BINDING_TEXEL_BUFFER:
      return a->texelBuffer.format == b->texelBuffer.format
             && a->texelBuffer.sampleType == b->texelBuffer.sampleType;
    default:
      return 1;
  }
}

static int
shaderPublicBindingFromUSLResource(const USLRuntimeResource *resource,
                                   uint32_t                 *outGroupIndex,
                                   uint32_t                 *outBinding) {
  if (!resource || !outGroupIndex || !outBinding || resource->binding < 0) {
    return 0;
  }

  *outGroupIndex = resource->group;
  *outBinding    = (uint32_t)resource->binding;

  return 1;
}

static int
shaderBackendBindingFromUSLResource(GPUBackend                backend,
                                    const USLRuntimeResource *resource,
                                    uint32_t                 *outBinding) {
  if (!resource || !outBinding || resource->binding < 0) {
    return 0;
  }

  switch (backend) {
    case GPU_BACKEND_METAL:
      *outBinding = resource->metal_index >= 0
                      ? (uint32_t)resource->metal_index
                      : (uint32_t)resource->binding;
      break;
    case GPU_BACKEND_VULKAN:
      *outBinding = resource->spirv_binding >= 0
                      ? (uint32_t)resource->spirv_binding
                      : (uint32_t)resource->binding;
      break;
    case GPU_BACKEND_DX12:
      *outBinding = resource->hlsl_index >= 0
                      ? (uint32_t)resource->hlsl_index
                      : (uint32_t)resource->binding;
      break;
    case GPU_BACKEND_WEBGPU:
      *outBinding = resource->wgsl_index >= 0
                      ? (uint32_t)resource->wgsl_index
                      : (uint32_t)resource->binding;
      break;
    case GPU_BACKEND_CUDA:
      /* PTX parameter indices are entry-local, not bind-group slots. */
      *outBinding = (uint32_t)resource->binding;
      break;
    default:
      *outBinding = (uint32_t)resource->binding;
      break;
  }

  return 1;
}

static int
staticSamplerDescEqual(const GPUStaticSamplerDesc *a,
                       const GPUStaticSamplerDesc *b) {
  return a && b
         && a->minFilter == b->minFilter
         && a->magFilter == b->magFilter
         && a->mipFilter == b->mipFilter
         && a->addressMode == b->addressMode
         && a->coordSpace == b->coordSpace
         && a->compareFunc == b->compareFunc
         && a->hasCompare == b->hasCompare
         && a->maxAnisotropy == b->maxAnisotropy;
}

static void
staticSamplerInfoFromUSL(const USLRuntimeStaticSampler *source,
                         GPUShaderStageFlags            visibility,
                         GPUShaderStaticSamplerInfo    *out) {
  memset(out, 0, sizeof(*out));
  out->desc.logicalIndex  = source->id;
  out->desc.minFilter     = source->min_filter;
  out->desc.magFilter     = source->mag_filter;
  out->desc.mipFilter     = source->mip_filter;
  out->desc.addressMode   = source->address_mode;
  out->desc.coordSpace    = source->coord_space;
  out->desc.compareFunc   = source->compare_func;
  out->desc.hasCompare    = source->has_compare;
  out->desc.maxAnisotropy = source->max_anisotropy;
  out->visibility         = visibility;
  out->hlslIndex          = source->hlsl_index >= 0
                              ? (uint32_t)source->hlsl_index
                              : UINT32_MAX;
  out->spirvGroup         = source->spirv_set;
  out->spirvBinding       = source->spirv_binding >= 0
                              ? (uint32_t)source->spirv_binding
                              : UINT32_MAX;
  out->wgslGroup          = source->wgsl_group >= 0
                              ? (uint32_t)source->wgsl_group
                              : UINT32_MAX;
  out->wgslBinding        = source->wgsl_binding >= 0
                              ? (uint32_t)source->wgsl_binding
                              : UINT32_MAX;
}

static int
staticSamplerInfoEqual(const GPUShaderStaticSamplerInfo *a,
                       const GPUShaderStaticSamplerInfo *b) {
  return a && b
         && a->hlslIndex == b->hlslIndex
         && a->spirvGroup == b->spirvGroup
         && a->spirvBinding == b->spirvBinding
         && a->wgslGroup == b->wgslGroup
         && a->wgslBinding == b->wgslBinding
         && staticSamplerDescEqual(&a->desc, &b->desc);
}

static int
resolvePTXStaticSamplers(const USRuntimeInfo                  *runtime,
                         const GPUShaderStaticSamplerInfoList *samplers,
                         GPUShaderPTXInfo                     *ptx) {
  GPUShaderStaticSamplerInfo     item;
  const USLRuntimeStaticSampler *source;
  GPUShaderPTXParamInfo         *param;
  uint32_t                       i;
  uint32_t                       samplerIndex;
  uint32_t                       sourceIndex;
  uint32_t                       matchIndex;

  if (!ptx) {
    return 1;
  }

  if (!runtime || !samplers) {
    return 0;
  }

  for (i = 0u; i < ptx->paramCount; i++) {
    param = &ptx->params[i];

    if (param->kind != GPUShaderPTXParamSampledTexture
        || param->staticSamplerId == UINT32_MAX) {
      continue;
    }

    source = NULL;

    for (sourceIndex = 0u; sourceIndex < runtime->static_sampler_count; sourceIndex++) {
      if (runtime->static_samplers[sourceIndex].id == param->staticSamplerId) {
        if (source) {
          return 0;
        }

        source = &runtime->static_samplers[sourceIndex];
      }
    }

    if (!source) {
      return 0;
    }

    staticSamplerInfoFromUSL(source, 0u, &item);

    samplerIndex = UINT32_MAX;

    for (matchIndex = 0u; matchIndex < samplers->count; matchIndex++) {
      if (staticSamplerInfoEqual(&samplers->items[matchIndex], &item)) {
        samplerIndex = matchIndex;
        break;
      }
    }

    if (samplerIndex == UINT32_MAX) {
      return 0;
    }

    param->staticSamplerId = samplerIndex;
  }

  return 1;
}

static int
reserveMetadata(size_t *totalSize,
                size_t  alignment,
                size_t  headerSize,
                size_t  itemCount,
                size_t  itemSize,
                size_t *outOffset) {
  size_t alignedSize;
  size_t blockSize;

  if (!totalSize || !outOffset || alignment == 0u || itemSize == 0u
      || (alignment & (alignment - 1u)) != 0u
      || itemCount > (SIZE_MAX - headerSize) / itemSize) {
    return 0;
  }

  blockSize = headerSize + itemCount * itemSize;

  if (blockSize == 0u) {
    *outOffset = SIZE_MAX;
    return 1;
  }

  if (*totalSize > SIZE_MAX - (alignment - 1u)) {
    return 0;
  }

  alignedSize = (*totalSize + alignment - 1u) & ~(alignment - 1u);

  if (alignedSize > SIZE_MAX - blockSize) {
    return 0;
  }

  *outOffset = alignedSize;
  *totalSize = alignedSize + blockSize;

  return 1;
}

static int
runtimeTextSize(const char text[USL_RUNTIME_NAME_TEXT_MAX],
                size_t    *outSize) {
  size_t i;

  if (!text || !outSize) {
    return 0;
  }

  for (i = 0u; i < USL_RUNTIME_NAME_TEXT_MAX; i++) {
    if (text[i] == '\0') {
      *outSize = i + 1u;
      return i > 0u;
    }
  }

  return 0;
}

static char*
storeMetadataText(char **cursor, const char *text, size_t size) {
  char *stored;

  stored = *cursor;
  memcpy(stored, text, size);
  *cursor += size;

  return stored;
}

static const USLRuntimeResource*
findRuntimeResource(const USRuntimeInfo *runtimeInfo,
                    uint32_t             entryIndex,
                    uint32_t             paramIndex) {
  const USLRuntimeResource *resource;
  uint32_t                  i;

  if (!runtimeInfo || !runtimeInfo->resources) {
    return NULL;
  }

  for (i = 0u; i < runtimeInfo->resource_count; i++) {
    resource = &runtimeInfo->resources[i];

    if (resource->entry_index == entryIndex
        && resource->param_index == paramIndex) {
      return resource;
    }
  }

  return NULL;
}

static int
ptxPairShape(const USRuntimeInfo                *runtimeInfo,
             const USLRuntimeSampledTexturePair *pair,
             const USLRuntimeResource          **outTexture,
             const USLRuntimeResource          **outSampler,
             uint32_t                           *outTextureCount,
             uint32_t                           *outSamplerCount) {
  const USLRuntimeResource *sampler;
  const USLRuntimeResource *texture;
  uint32_t                  samplerCount;
  uint32_t                  textureCount;
  bool                      samplerArray;
  bool                      textureArray;

  if (!runtimeInfo || !pair || !outTexture || !outSampler
      || !outTextureCount || !outSamplerCount
      || pair->entry_index >= runtimeInfo->entry_point_count) {
    return 0;
  }

  texture = findRuntimeResource(runtimeInfo,
                                pair->entry_index,
                                pair->texture_param_index);
  sampler = (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_STATIC_SAMPLER) != 0u
              ? NULL
              : findRuntimeResource(runtimeInfo,
                                    pair->entry_index,
                                    pair->sampler_param_index);

  if (!texture || texture->kind != USL_RUNTIME_RESOURCE_TEXTURE
      || texture->binding < 0 || texture->descriptor_count == 0u
      || (!sampler
          && (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_STATIC_SAMPLER) == 0u)
      || (sampler && (sampler->kind != USL_RUNTIME_RESOURCE_SAMPLER
                      || sampler->binding < 0
                      || sampler->descriptor_count == 0u))) {
    return 0;
  }

  textureCount = (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_DYNAMIC_TEXTURE_INDEX) != 0u
                   ? texture->descriptor_count
                   : 1u;

  if (!sampler
      && (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_DYNAMIC_SAMPLER_INDEX) != 0u) {
    return 0;
  }

  samplerCount = (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_DYNAMIC_SAMPLER_INDEX) != 0u
                   ? sampler->descriptor_count
                   : 1u;
  textureArray = (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_TEXTURE_ARRAY) != 0u;
  samplerArray = (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_SAMPLER_ARRAY) != 0u;

  if (textureCount == 0u || samplerCount == 0u
      || textureCount > UINT32_MAX / samplerCount
      || ((pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_DYNAMIC_TEXTURE_INDEX) == 0u
          && textureArray
          && pair->texture_array_index >= texture->descriptor_count)
      || (sampler
          && (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_DYNAMIC_SAMPLER_INDEX) == 0u
          && samplerArray
          && pair->sampler_array_index >= sampler->descriptor_count)) {
    return 0;
  }

  *outTexture      = texture;
  *outSampler      = sampler;
  *outTextureCount = textureCount;
  *outSamplerCount = samplerCount;

  return 1;
}

static int
ptxResourceUsesPair(const USRuntimeInfo      *runtimeInfo,
                    const USLRuntimeResource *resource) {
  const USLRuntimeSampledTexturePair *pair;

  if (!runtimeInfo || !resource || resource->ptx_index < 0
      || !runtimeInfo->sampled_texture_pairs) {
    return 0;
  }

  for (uint32_t i = 0u; i < runtimeInfo->sampled_texture_pair_count; i++) {
    pair = &runtimeInfo->sampled_texture_pairs[i];

    if (pair->entry_index == resource->entry_index
        && pair->texture_param_index == resource->param_index
        && pair->ptx_index == resource->ptx_index) {
      return 1;
    }
  }

  return 0;
}

static int
ptxEntryParamCount(const USRuntimeInfo *runtimeInfo,
                   uint32_t             entryIndex,
                   uint32_t            *outCount) {
  const USLRuntimeSampledTexturePair *pair;
  const USLRuntimeResource           *resource;
  uint32_t                            count;

  if (!runtimeInfo || !outCount
      || entryIndex >= runtimeInfo->entry_point_count) {
    return 0;
  }

  count = 0u;

  for (uint32_t pairIndex = 0u; pairIndex < runtimeInfo->sampled_texture_pair_count; pairIndex++) {
    const USLRuntimeResource *sampler;
    const USLRuntimeResource *texture;
    uint32_t                  samplerCount;
    uint32_t                  textureCount;
    uint32_t                  pairEnd;

    pair = &runtimeInfo->sampled_texture_pairs[pairIndex];

    if (pair->entry_index != entryIndex || pair->ptx_index < 0) {
      continue;
    }

    if (!ptxPairShape(runtimeInfo,
                      pair,
                      &texture,
                      &sampler,
                      &textureCount,
                      &samplerCount)
        || textureCount > UINT32_MAX / samplerCount
        || (uint32_t)pair->ptx_index >
          UINT32_MAX - textureCount * samplerCount) {
      return 0;
    }

    GPU__UNUSED(texture);
    GPU__UNUSED(sampler);
    pairEnd = (uint32_t)pair->ptx_index + textureCount * samplerCount;

    if (pairEnd > count) {
      count = pairEnd;
    }
  }

  for (uint32_t resourceIndex = 0u; resourceIndex < runtimeInfo->resource_count; resourceIndex++) {
    uint32_t resourceEnd;
    uint32_t span;

    resource = &runtimeInfo->resources[resourceIndex];

    if (!resource->used || resource->entry_index != entryIndex) {
      continue;
    }

    if (resource->ptx_index >= 0) {
      span = (resource->kind == USL_RUNTIME_RESOURCE_TEXTURE
              && !ptxResourceUsesPair(runtimeInfo, resource))
             || resource->kind == USL_RUNTIME_RESOURCE_BUFFER
             || resource->kind == USL_RUNTIME_RESOURCE_IMAGE
               ? resource->descriptor_count
               : 0u;

      if (span > 0u) {
        if ((uint32_t)resource->ptx_index > UINT32_MAX - span) {
          return 0;
        }

        resourceEnd = (uint32_t)resource->ptx_index + span;

        if (resourceEnd > count) {
          count = resourceEnd;
        }
      }
    }

    if (resource->ptx_texture_metadata_index >= 0) {
      span = resource->descriptor_count;

      if (span == 0u
          || (uint32_t)resource->ptx_texture_metadata_index >
            UINT32_MAX - span) {
        return 0;
      }

      resourceEnd = (uint32_t)resource->ptx_texture_metadata_index + span;

      if (resourceEnd > count) {
        count = resourceEnd;
      }
    }
  }

  if (runtimeInfo->entry_points[entryIndex].push_constant_size_bytes > 0u) {
    count++;
  }

  if (count > GPU_SHADER_PTX_MAX_PARAM_COUNT) {
    return 0;
  }

  *outCount = count;

  return 1;
}

static void
initPTXParam(GPUShaderPTXParamInfo *param) {
  memset(param, 0, sizeof(*param));
  param->groupIndex        = UINT32_MAX;
  param->binding           = UINT32_MAX;
  param->arrayIndex        = UINT32_MAX;
  param->samplerGroupIndex = UINT32_MAX;
  param->samplerBinding    = UINT32_MAX;
  param->samplerArrayIndex = UINT32_MAX;
  param->staticSamplerId   = UINT32_MAX;
}

static int
storePTXParam(GPUShaderPTXParamInfo       *params,
              uint32_t                     paramCount,
              uint32_t                     index,
              const GPUShaderPTXParamInfo *source) {
  if (!params || !source || index >= paramCount
      || params[index].kind != GPUShaderPTXParamInvalid
      || source->kind == GPUShaderPTXParamInvalid) {
    return 0;
  }

  params[index] = *source;

  return 1;
}

static int
fillShaderPTXEntry(const GPUShaderLibrary *library,
                   const USRuntimeInfo    *runtimeInfo,
                   uint32_t                entryIndex,
                   GPUShaderPTXEntryInfo  *entry,
                   GPUShaderPTXParamInfo  *params) {
  const USLRuntimeSampledTexturePair *pair;
  const USLRuntimeResource           *resource;
  uint32_t                            pushConstantSize;
  uint32_t                            dataOffset;
  uint32_t                            count;
  uint32_t                            size;

  if (!library || !runtimeInfo || !entry
      || (entry->paramCount > 0u && !params)) {
    return 0;
  }

  for (uint32_t paramIndex = 0u; paramIndex < entry->paramCount; paramIndex++) {
    initPTXParam(&params[paramIndex]);
  }

  for (uint32_t pairIndex = 0u; pairIndex < runtimeInfo->sampled_texture_pair_count; pairIndex++) {
    GPUShaderPTXParamInfo     pairParam;
    const USLRuntimeResource *sampler;
    const USLRuntimeResource *texture;
    uint32_t                  samplerCount;
    uint32_t                  textureCount;

    pair = &runtimeInfo->sampled_texture_pairs[pairIndex];

    if (pair->entry_index != entryIndex || pair->ptx_index < 0) {
      continue;
    }

    if (!ptxPairShape(runtimeInfo,
                      pair,
                      &texture,
                      &sampler,
                      &textureCount,
                      &samplerCount)) {
      return 0;
    }

    for (uint32_t pairParamIndex = 0u; pairParamIndex < textureCount * samplerCount; pairParamIndex++) {
      initPTXParam(&pairParam);
      pairParam.kind        = GPUShaderPTXParamSampledTexture;
      pairParam.bindingType = GPU_BINDING_SAMPLED_TEXTURE;
      pairParam.groupIndex  = texture->group;
      pairParam.binding     = (uint32_t)texture->binding;
      pairParam.arrayIndex  = (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_DYNAMIC_TEXTURE_INDEX)
                          ? pairParamIndex / samplerCount
                          : (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_TEXTURE_ARRAY)
                              ? pair->texture_array_index
                              : 0u;

      if (sampler) {
        pairParam.samplerGroupIndex = sampler->group;
        pairParam.samplerBinding    = (uint32_t)sampler->binding;
        pairParam.samplerArrayIndex =
          (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_DYNAMIC_SAMPLER_INDEX)
            ? pairParamIndex % samplerCount
            : (pair->flags & USL_RUNTIME_SAMPLED_TEXTURE_PAIR_SAMPLER_ARRAY)
                ? pair->sampler_array_index
                : 0u;
      } else {
        if (pair->static_sampler_id >= runtimeInfo->static_sampler_count) {
          return 0;
        }

        pairParam.staticSamplerId =
          runtimeInfo->static_samplers[pair->static_sampler_id].id;
      }

      if (!storePTXParam(params,
                         entry->paramCount,
                         (uint32_t)pair->ptx_index + pairParamIndex,
                         &pairParam)) {
        return 0;
      }
    }
  }

  for (uint32_t resourceIndex = 0u; resourceIndex < runtimeInfo->resource_count; resourceIndex++) {
    GPUShaderPTXParamInfo resourceParam;
    GPUBindingType        bindingType;

    resource = &runtimeInfo->resources[resourceIndex];

    if (!resource->used || resource->entry_index != entryIndex
        || resource->binding < 0
        || !bindingTypeFromUSLResource(GPU_BACKEND_CUDA, resource, &bindingType)) {
      continue;
    }

    count = 0u;
    initPTXParam(&resourceParam);
    resourceParam.bindingType = bindingType;
    resourceParam.groupIndex  = resource->group;
    resourceParam.binding     = (uint32_t)resource->binding;

    if (resource->ptx_index >= 0) {
      if (resource->kind == USL_RUNTIME_RESOURCE_BUFFER) {
        resourceParam.kind = GPUShaderPTXParamBuffer;
        count              = resource->descriptor_count;
      } else if (resource->kind == USL_RUNTIME_RESOURCE_IMAGE) {
        resourceParam.kind = GPUShaderPTXParamSurface;
        count              = resource->descriptor_count;
      } else if (resource->kind == USL_RUNTIME_RESOURCE_TEXTURE
                 && !ptxResourceUsesPair(runtimeInfo, resource)) {
        resourceParam.kind = GPUShaderPTXParamTexture;
        count              = resource->descriptor_count;
      }

      for (uint32_t resourceParamIndex = 0u; resourceParamIndex < count; resourceParamIndex++) {
        resourceParam.arrayIndex = resourceParamIndex;

        if (!storePTXParam(params,
                           entry->paramCount,
                           (uint32_t)resource->ptx_index + resourceParamIndex,
                           &resourceParam)) {
          return 0;
        }
      }
    }

    if (resource->ptx_texture_metadata_index >= 0) {
      initPTXParam(&resourceParam);
      resourceParam.kind          = GPUShaderPTXParamTextureMetadata;
      resourceParam.bindingType   = bindingType;
      resourceParam.groupIndex    = resource->group;
      resourceParam.binding       = (uint32_t)resource->binding;
      resourceParam.metadataFlags = resource->ptx_texture_metadata_flags;

      for (uint32_t metadataIndex = 0u; metadataIndex < resource->descriptor_count; metadataIndex++) {
        resourceParam.arrayIndex = metadataIndex;

        if (!storePTXParam(params,
                           entry->paramCount,
                           (uint32_t)resource->ptx_texture_metadata_index + metadataIndex,
                           &resourceParam)) {
          return 0;
        }
      }
    }
  }

  pushConstantSize = runtimeInfo->entry_points[entryIndex].push_constant_size_bytes;

  if (pushConstantSize > 0u) {
    GPUShaderPTXParamInfo pushParam;

    initPTXParam(&pushParam);
    pushParam.kind = GPUShaderPTXParamPushConstants;

    if (!storePTXParam(params, entry->paramCount, entry->paramCount - 1u, &pushParam)) {
      return 0;
    }
  }

  dataOffset = 0u;

  for (uint32_t offsetIndex = 0u; offsetIndex < entry->paramCount; offsetIndex++) {
    switch (params[offsetIndex].kind) {
      case GPUShaderPTXParamInvalid:
        return 0;

      case GPUShaderPTXParamTextureMetadata:
        size = 16u;
        break;

      case GPUShaderPTXParamPushConstants:
        size = (pushConstantSize + 3u) & ~3u; /* the module has whole words */
        break;

      default:
        size = 8u;
        break;
    }

    if (size > GPU_SHADER_PTX_MAX_PARAM_BYTES || dataOffset > GPU_SHADER_PTX_MAX_PARAM_BYTES - size) {
      return 0;
    }

    params[offsetIndex].dataOffset = dataOffset;
    params[offsetIndex].dataSize   = size;
    dataOffset                    += size;
  }

  entry->paramDataSize = dataOffset;

  return 1;
}

static bool
runtimeEntryUsesImageblock(const USRuntimeInfo        *runtime,
                           const USLRuntimeEntryPoint *entry) {
  const USLRuntimeCapabilityRequirement *requirement;
  uint32_t                              i;
  uint32_t                              j;

  for (i = 0u; i < runtime->capability_requirement_count; i++) {
    requirement = &runtime->capability_requirements[i];
    if (requirement->function_index != entry->function_index)
      continue;

    for (j = 0u; j < requirement->atom_count; j++) {
      if (requirement->atoms[j].family == USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE
          && requirement->atoms[j].id == USL_SEMANTIC_FEATURE_ID_IMAGEBLOCK)
        return true;
    }
  }

  return false;
}

/* emulated tile shading: a tile kernel's imageblock as a storage buffer, which
 * the runtime binds itself (api/tile.c): no resource of the library's own */
static inline bool
uslImageblockBuffer(const USLRuntimeResource *resource) {
  return resource->kind == USL_RUNTIME_RESOURCE_BUFFER
         && (resource->buffer_access & USL_RUNTIME_BUFFER_ACCESS_IMAGEBLOCK);
}

/*
 * each sampler's first word in its group's sampler states, as USL places
 * them (usl_lower_integer_samples) and layouts do (layoutStateWords): in
 * order of binding a sampler's at its binding, an array's elements' from
 * there, one an element, a binding inside those of an array before it past
 * them. false past the words a uniform buffer holds
 */

static bool
assignShaderStateWords(ShaderResourceBindingInfoList *list) {
  ShaderResourceBindingInfo *items;
  uint32_t                   i, j, k, group, next, end, first, count;
  bool                       seen;

  if (!list)
    return true;

  items = list->entries;

  for (i = 0u; i < list->count; i++) {
    if (items[i].bindingType != GPU_BINDING_SAMPLER || !items[i].stateCount)
      continue;

    /* each group once, from its first such sampler here */
    group = items[i].groupIndex;

    for (j = 0u, seen = false; j < i && !seen; j++)
      seen = items[j].bindingType == GPU_BINDING_SAMPLER && items[j].stateCount && items[j].groupIndex == group;

    if (seen)
      continue;

    for (end = 0u, next = 0u;; next = items[k].binding + 1u) {
      for (j = 0u, k = UINT32_MAX; j < list->count; j++) {
        if (items[j].bindingType == GPU_BINDING_SAMPLER && items[j].stateCount && items[j].groupIndex == group
            && items[j].binding >= next && (k == UINT32_MAX || items[j].binding < items[k].binding))
          k = j;
      }

      if (k == UINT32_MAX)
        break;

      first = items[k].binding > end ? items[k].binding : end;
      count = items[k].stateCount ? items[k].stateCount : 1u;

      if (first >= USL_SAMPLER_STATE_SLOTS || count > USL_SAMPLER_STATE_SLOTS - first)
        return false;

      items[k].stateWord = first;
      end                = first + count;
    }
  }

  return true;
}

/* a library has one layout a slot: says which two entries want their own */
static void
shaderLayoutsDiffer(const GPUShaderLibrary            *library,
                    const ShaderEntryInfoList         *entries,
                    const GPUShaderResourceReflection *entryResources,
                    const GPUShaderResourceReflection *first,
                    const USLRuntimeResource          *second) {
  const GPUShaderResourceReflection *resource;
  const char                        *owner;
  uint32_t                           i, j;

  owner = "";

  for (i = 0u; i < entries->count && !owner[0]; i++) {
    for (j = 0u; j < entries->entries[i].resourceCount; j++) {
      resource = &entryResources[entries->entries[i].resourceStart + j];

      if (resource->groupIndex == first->groupIndex && resource->binding == first->binding
          && resource->bindingType == first->bindingType) {
        owner = entries->entries[i].name;
        break;
      }
    }
  }

  pipelineDriverMessage("group %u binding %u has one layout in a library: '%s' of '%s' and '%s' of '%s' differ",
                        (unsigned)first->groupIndex,
                        (unsigned)first->binding,
                        first->name ? first->name : "",
                        owner,
                        second->param,
                        second->entry);
  pipelineFailed(library->_device, GPU_ERROR_BACKEND_FAILURE, "shader library", NULL, library, NULL, NULL, 0u);
}

static int
setShaderLibraryMetadata(GPUShaderLibrary   *library,
                         const USReflection *usReflection) {
  const USRuntimeInfo              *runtimeInfo;
  GPUShaderResourceReflection      *entryResources;
  ShaderResourceBindingInfoList    *resourceBindings;
  GPUShaderStaticSamplerInfoList   *staticSamplers;
  GPUShaderPTXParamInfo            *ptxParams;
  GPUShaderPTXEntryInfo            *ptxEntries;
  GPUShaderPTXInfo                 *ptxInfo;
  GPUShaderResourceReflection      *resources;
  ShaderEntryInfoList              *entryInfo;
  uint8_t                          *metadata;
  char                             *textCursor;
  size_t                            constantOffset;
  size_t                            entryInfoOffset;
  size_t                            entryResourceOffset;
  size_t                            resourceBindingOffset;
  size_t                            resourceOffset;
  size_t                            ptxEntryOffset;
  size_t                            ptxInfoOffset;
  size_t                            ptxParamOffset;
  size_t                            staticSamplerOffset;
  size_t                            entrySlotOffset;
  size_t                            entryNodeOffset;
  size_t                            entrySetOffset;
  size_t                            textOffset;
  size_t                            textSize;
  size_t                            totalSize;
  GPUBackend                        backend;
  uint64_t                         *setWords;
  uint32_t                          entryWords;
  uint32_t                          entrySlots;
  uint32_t                          nodeCount;
  uint32_t                          usedResourceCount;
  uint32_t                          entryResourceCount;
  uint32_t                          resourceCount;
  uint32_t                          ptxParamCount;
  uint32_t                          pushConstantSizeBytes;
  GPUShaderStageFlags               pushConstantStages;
  uint32_t                          flags;
  bool                              keepSize;

  if (!library || !usReflection
      || usReflection->abi_version != US_REFLECTION_VERSION) {
    return 0;
  }

  runtimeInfo = &usReflection->runtime;
  flags       = USL_BYTECODE_RUNTIME_INFO_FLAG_SPEC_CONSTANT_OVERFLOW
                | USL_BYTECODE_RUNTIME_INFO_FLAG_RESOURCE_OVERFLOW
                | USL_BYTECODE_RUNTIME_INFO_FLAG_STATIC_SAMPLER_OVERFLOW
                | USL_BYTECODE_RUNTIME_INFO_FLAG_SAMPLED_TEXTURE_PAIR_OVERFLOW
                | USL_BYTECODE_RUNTIME_INFO_FLAG_SAMPLED_TEXTURE_PAIR_INVALID;

  if (!uslRuntimeInfoIsUsable(runtimeInfo)
      || (runtimeInfo->flags & flags) != 0u
      || runtimeInfo->spec_constant_count > USL_RUNTIME_MAX_SPEC_CONSTANTS) {
    return 0;
  }

  backend       = library->_api ? library->_api->backend : GPU_BACKEND_DEFAULT;
  ptxParamCount = 0u;

  /* the sets of entries: one word to 64 entries; the refused ones as the library was made with */
  entryWords = runtimeInfo->entry_point_count > 64u ? (runtimeInfo->entry_point_count + 63u) / 64u : 1u;

  if (library->_entryWords && library->_entryWords != entryWords)
    return 0;

  for (entrySlots = runtimeInfo->entry_point_count > SHADER_ENTRY_SCAN_MAX ? 16u : 0u;
       entrySlots && entrySlots < 2u * runtimeInfo->entry_point_count; entrySlots *= 2u) {}

  nodeCount = 0u;

  if (backend == GPU_BACKEND_CUDA) {
    for (uint32_t ptxCountIndex = 0u; ptxCountIndex < runtimeInfo->entry_point_count; ptxCountIndex++) {
      uint32_t count;

      if (!ptxEntryParamCount(runtimeInfo, ptxCountIndex, &count)
          || ptxParamCount > UINT32_MAX - count) {
        return 0;
      }

      ptxParamCount += count;
    }
  }

  textSize          = 0u;
  usedResourceCount = 0u;

  for (uint32_t textEntryIndex = 0u; textEntryIndex < runtimeInfo->entry_point_count; textEntryIndex++) {
    const USLRuntimeEntryPoint *textEntry;
    size_t                      totalNodeNameSize;
    size_t                      totalPayloadTypeSize;
    size_t                      size;

    textEntry = &runtimeInfo->entry_points[textEntryIndex];

    /* emulated, a tile kernel is a compute kernel of its threads per tile */
    if ((textEntry->execution_flags & ~GPUShaderEntryExecutionTileBit)
        || ((textEntry->execution_flags & GPUShaderEntryExecutionTileBit)
            && (textEntry->stage != USL_RUNTIME_STAGE_COMPUTE
                || (backend == GPU_BACKEND_METAL
                    && (textEntry->workgroup_size[0] || textEntry->workgroup_size[1]
                        || textEntry->workgroup_size[2]))
                /* without tile shaders, refused (shaderEntriesUnsupported) */
                || (!GPUIsFeatureEnabled(library->_device, GPU_FEATURE_TILE_SHADERS)
                    && !shaderEntrySetHas(&library->_refused, textEntryIndex))))) {
      return 0;
    }

    nodeCount += textEntry->stage == USL_RUNTIME_STAGE_NODE;

    if (!runtimeTextSize(textEntry->name, &size)
        || textSize > SIZE_MAX - size) {
      return 0;
    }

    textSize += size;

    if (textEntry->stage == USL_RUNTIME_STAGE_NODE && textEntry->node_id[0] != '\0') {
      if (!runtimeTextSize(textEntry->node_id, &totalNodeNameSize)
          || textSize > SIZE_MAX - totalNodeNameSize) {
        return 0;
      }

      textSize += totalNodeNameSize;
    }

    if (textEntry->payload_size_bytes > 0u) {
      if (!runtimeTextSize(textEntry->payload_type, &totalPayloadTypeSize)
          || textSize > SIZE_MAX - totalPayloadTypeSize) {
        return 0;
      }

      textSize += totalPayloadTypeSize;
    }
  }

  for (uint32_t textResourceIndex = 0u; textResourceIndex < runtimeInfo->resource_count; textResourceIndex++) {
    const USLRuntimeResource *resource;
    size_t                    totalParamSize;

    resource = &runtimeInfo->resources[textResourceIndex];

    if (!resource->used || uslImageblockBuffer(resource)) {
      continue;
    }

    if (resource->entry_index >= runtimeInfo->entry_point_count
        || !runtimeTextSize(resource->param, &totalParamSize)
        || textSize > SIZE_MAX - totalParamSize) {
      return 0;
    }

    textSize += totalParamSize;
    usedResourceCount++;
  }

  totalSize = 0u;

  if (!reserveMetadata(&totalSize,
                       _Alignof(USLRuntimeSpecConstant),
                       0u,
                       runtimeInfo->spec_constant_count,
                       sizeof(USLRuntimeSpecConstant),
                       &constantOffset)
      || !reserveMetadata(&totalSize,
                          _Alignof(ShaderEntryInfoList),
                          sizeof(*entryInfo),
                          runtimeInfo->entry_point_count,
                          sizeof(entryInfo->entries[0]),
                          &entryInfoOffset)
      || !reserveMetadata(&totalSize,
                          _Alignof(GPUShaderResourceReflection),
                          0u,
                          usedResourceCount,
                          sizeof(entryResources[0]),
                          &entryResourceOffset)
      || !reserveMetadata(&totalSize,
                          _Alignof(ShaderResourceBindingInfoList),
                          sizeof(*resourceBindings),
                          usedResourceCount,
                          sizeof(resourceBindings->entries[0]),
                          &resourceBindingOffset)
      || !reserveMetadata(&totalSize,
                          _Alignof(GPUShaderResourceReflection),
                          0u,
                          usedResourceCount,
                          sizeof(resources[0]),
                          &resourceOffset)
      || !reserveMetadata(&totalSize,
                          _Alignof(GPUShaderStaticSamplerInfoList),
                          sizeof(*staticSamplers),
                          runtimeInfo->static_sampler_count,
                          sizeof(staticSamplers->items[0]),
                          &staticSamplerOffset)
      || !reserveMetadata(&totalSize, _Alignof(uint32_t), 0u, entrySlots, sizeof(uint32_t), &entrySlotOffset)
      || !reserveMetadata(&totalSize, _Alignof(uint32_t), 0u, nodeCount, sizeof(uint32_t), &entryNodeOffset)
      /* a library past 64 entries: the words of each binding's and static sampler's set */
      || (entryWords > 1u
          && (usedResourceCount > UINT32_MAX - runtimeInfo->static_sampler_count
              || UINT32_MAX / entryWords < usedResourceCount + runtimeInfo->static_sampler_count))
      || !reserveMetadata(&totalSize,
                          _Alignof(uint64_t),
                          0u,
                          entryWords > 1u ? (usedResourceCount + runtimeInfo->static_sampler_count) * entryWords : 0u,
                          sizeof(uint64_t),
                          &entrySetOffset)
      || !reserveMetadata(&totalSize,
                          _Alignof(GPUShaderPTXInfo),
                          0u,
                          backend == GPU_BACKEND_CUDA ? 1u : 0u,
                          sizeof(*ptxInfo),
                          &ptxInfoOffset)
      || !reserveMetadata(&totalSize,
                          _Alignof(GPUShaderPTXEntryInfo),
                          0u,
                          backend == GPU_BACKEND_CUDA ? runtimeInfo->entry_point_count : 0u,
                          sizeof(ptxEntries[0]),
                          &ptxEntryOffset)
      || !reserveMetadata(&totalSize,
                          _Alignof(GPUShaderPTXParamInfo),
                          0u,
                          ptxParamCount,
                          sizeof(ptxParams[0]),
                          &ptxParamOffset)
      || !reserveMetadata(&totalSize,
                          _Alignof(char),
                          0u,
                          textSize,
                          sizeof(char),
                          &textOffset)) {
    return 0;
  }

  if (!(metadata = calloc(1, totalSize ? totalSize : 1u))) {
    return 0;
  }

  entryInfo             = entryInfoOffset != SIZE_MAX
                ? (ShaderEntryInfoList *)(metadata + entryInfoOffset)
                : NULL;
  entryResources        = entryResourceOffset != SIZE_MAX
                     ? (GPUShaderResourceReflection *)(metadata +
                                                       entryResourceOffset)
                     : NULL;
  resourceBindings      = resourceBindingOffset != SIZE_MAX
                       ? (ShaderResourceBindingInfoList *)(metadata +
                                                           resourceBindingOffset)
                       : NULL;
  resources             = resourceOffset != SIZE_MAX
                ? (GPUShaderResourceReflection *)(metadata + resourceOffset)
                : NULL;
  staticSamplers        = staticSamplerOffset != SIZE_MAX
                     ? (GPUShaderStaticSamplerInfoList *)(metadata +
                                                       staticSamplerOffset)
                     : NULL;
  ptxInfo               = ptxInfoOffset != SIZE_MAX
              ? (GPUShaderPTXInfo *)(metadata + ptxInfoOffset)
              : NULL;
  ptxEntries            = ptxEntryOffset != SIZE_MAX
                 ? (GPUShaderPTXEntryInfo *)(metadata + ptxEntryOffset)
                 : NULL;
  ptxParams             = ptxParamOffset != SIZE_MAX
                ? (GPUShaderPTXParamInfo *)(metadata + ptxParamOffset)
                : NULL;
  textCursor            = textOffset != SIZE_MAX ? (char *)(metadata + textOffset) : NULL;
  setWords              = entrySetOffset != SIZE_MAX ? (uint64_t *)(void *)(metadata + entrySetOffset) : NULL;
  entryInfo->slots      = entrySlotOffset != SIZE_MAX ? (uint32_t *)(void *)(metadata + entrySlotOffset) : NULL;
  entryInfo->nodes      = entryNodeOffset != SIZE_MAX ? (uint32_t *)(void *)(metadata + entryNodeOffset) : NULL;
  entryInfo->slotMask   = entrySlots ? entrySlots - 1u : 0u;
  entryResourceCount    = 0u;
  resourceCount         = 0u;
  pushConstantSizeBytes = 0u;
  pushConstantStages    = 0u;

  if (ptxInfo) {
    uint32_t paramStart;

    ptxInfo->entries    = ptxEntries;
    ptxInfo->params     = ptxParams;
    ptxInfo->entryCount = runtimeInfo->entry_point_count;
    ptxInfo->paramCount = ptxParamCount;
    paramStart          = 0u;

    for (uint32_t ptxEntryIndex = 0u; ptxEntryIndex < ptxInfo->entryCount; ptxEntryIndex++) {
      GPUShaderPTXEntryInfo *ptxEntry;

      ptxEntry             = &ptxInfo->entries[ptxEntryIndex];
      ptxEntry->paramStart = paramStart;

      if (!ptxEntryParamCount(runtimeInfo, ptxEntryIndex, &ptxEntry->paramCount)
          || paramStart > ptxInfo->paramCount
          || ptxEntry->paramCount > ptxInfo->paramCount - paramStart
          || !fillShaderPTXEntry(library,
                                 runtimeInfo,
                                 ptxEntryIndex,
                                 ptxEntry,
                                 ptxEntry->paramCount > 0u ? ptxInfo->params + paramStart : NULL)) {
        free(metadata);
        return 0;
      }

      paramStart += ptxEntry->paramCount;
    }

    if (paramStart != ptxInfo->paramCount) {
      free(metadata);
      return 0;
    }
  }

  for (uint32_t entryIndex = 0u; entryIndex < runtimeInfo->entry_point_count; entryIndex++) {
    const USLRuntimeEntryPoint *sourceEntry;
    ShaderEntryInfo            *dst;
    size_t                      nameSize;
    GPUShaderStageFlags         stage;

    sourceEntry = &runtimeInfo->entry_points[entryIndex];

    if (!shaderVisibilityFromUSLStage(sourceEntry->stage, &stage)
        || !runtimeTextSize(sourceEntry->name, &nameSize)) {
      free(metadata);
      return 0;
    }

    dst                        = &entryInfo->entries[entryInfo->count++];
    dst->name                  = storeMetadataText(&textCursor,
                                                   sourceEntry->name,
                                                   nameSize);
    dst->nameHash              = shaderNameHash(sourceEntry->name, nameSize - 1u);
    dst->nameLength            = (uint32_t)(nameSize - 1u);
    dst->stage                 = stage;
    dst->runtimeStage          = sourceEntry->stage;
    dst->executionFlags        = sourceEntry->execution_flags;
    dst->emulations            = sourceEntry->emulations
                      & (GPU_EMULATION_DESCRIPTOR_INDEXING_BIT | GPU_EMULATION_COMPARE_LEVEL_BIT
                         | GPU_EMULATION_SUBGROUP_MATRIX_BIT | GPU_EMULATION_IMAGEBLOCKS_BIT
                         | GPU_EMULATION_INTEGER_SAMPLES_BIT | SHADER_EMULATION_UNKNOWN);
    dst->meshTopology          = sourceEntry->mesh_topology;
    dst->meshMaxVertices       = sourceEntry->mesh_max_vertices;
    dst->meshMaxPrimitives     = sourceEntry->mesh_max_primitives;
    dst->payloadSizeBytes      = sourceEntry->payload_size_bytes;
    dst->rayPayloadSizeBytes   = sourceEntry->ray_payload_size_bytes;
    dst->hitAttributeSizeBytes = sourceEntry->hit_attribute_size_bytes;
    dst->callableDataSizeBytes = sourceEntry->callable_data_size_bytes;
    dst->pushConstantSizeBytes = sourceEntry->push_constant_size_bytes;
    dst->framebufferFetchMask  = sourceEntry->framebuffer_fetch_mask;
    dst->nodeIndex             = sourceEntry->node_index;
    dst->nodeLaunch            = sourceEntry->node_launch;
    dst->nodeProgramEntry      = sourceEntry->node_is_program_entry != 0u;
    dst->usesImageblock        = GPUIsFeatureEnabled(library->_device, GPU_FEATURE_IMAGEBLOCKS)
                                && runtimeEntryUsesImageblock(runtimeInfo, sourceEntry);

    if (sourceEntry->push_constant_size_bytes > 0u) {
      if (sourceEntry->push_constant_size_bytes > pushConstantSizeBytes) {
        pushConstantSizeBytes = sourceEntry->push_constant_size_bytes;
      }

      pushConstantStages |= stage;
    }

    if (sourceEntry->stage == USL_RUNTIME_STAGE_NODE && sourceEntry->node_id[0] != '\0') {
      size_t nodeNameSize;

      if (!runtimeTextSize(sourceEntry->node_id, &nodeNameSize)) {
        free(metadata);
        return 0;
      }

      dst->nodeName = storeMetadataText(&textCursor,
                                        sourceEntry->node_id,
                                        nodeNameSize);
    }

    if (sourceEntry->payload_size_bytes > 0u) {
      size_t payloadTypeSize;

      if (!runtimeTextSize(sourceEntry->payload_type, &payloadTypeSize)) {
        free(metadata);
        return 0;
      }

      dst->payloadType = storeMetadataText(&textCursor,
                                           sourceEntry->payload_type,
                                           payloadTypeSize);
    }

    /* a kernel's that nobody picked stays 0, refused at its pipeline (computePipelineChecks) */
    keepSize              = dst->executionFlags || sourceEntry->stage == USL_RUNTIME_STAGE_COMPUTE;
    dst->workgroupSize[0] = (sourceEntry->workgroup_size[0] || keepSize) ? sourceEntry->workgroup_size[0] : 1u;
    dst->workgroupSize[1] = (sourceEntry->workgroup_size[1] || keepSize) ? sourceEntry->workgroup_size[1] : 1u;
    dst->workgroupSize[2] = (sourceEntry->workgroup_size[2] || keepSize) ? sourceEntry->workgroup_size[2] : 1u;
    dst->tileRows         = sourceEntry->tile_rows;
    dst->tileColumns      = sourceEntry->tile_columns;

    if (sourceEntry->stage == USL_RUNTIME_STAGE_NODE)
      entryInfo->nodes[entryInfo->nodeCount++] = entryIndex;

    /* the first entry of a name keeps it, as a look through them finds */
    if (entryInfo->slotMask) {
      uint32_t slot;

      for (slot = (uint32_t)dst->nameHash & entryInfo->slotMask; entryInfo->slots[slot];
           slot = (slot + 1u) & entryInfo->slotMask) {
        const ShaderEntryInfo *held = &entryInfo->entries[entryInfo->slots[slot] - 1u];

        if (held->nameHash == dst->nameHash && held->nameLength == dst->nameLength
            && memcmp(held->name, dst->name, dst->nameLength) == 0)
          break;
      }

      if (!entryInfo->slots[slot])
        entryInfo->slots[slot] = entryIndex + 1u;
    }
  }

  for (uint32_t usedResourceIndex = 0u; usedResourceIndex < runtimeInfo->resource_count; usedResourceIndex++) {
    const USLRuntimeResource *usedResource;
    ShaderEntryInfo          *blockEntry;

    usedResource = &runtimeInfo->resources[usedResourceIndex];

    if (!usedResource->used) {
      continue;
    }

    if (!uslImageblockBuffer(usedResource)) {
      entryInfo->entries[usedResource->entry_index].resourceCount++;
      continue;
    }

    blockEntry = &entryInfo->entries[usedResource->entry_index];

    /* a tile kernel's, or a fragment's in raster order */
    if (!((blockEntry->executionFlags & GPUShaderEntryExecutionTileBit)
          || (blockEntry->runtimeStage == USL_RUNTIME_STAGE_FRAGMENT
              && (usedResource->buffer_access & USL_RUNTIME_BUFFER_ACCESS_RASTER_ORDER)))
        || usedResource->buffer_stride_bytes == 0u
        || (usedResource->buffer_stride_bytes & 3u)
        || !shaderBackendBindingFromUSLResource(backend,
                                                usedResource,
                                                &blockEntry->imageblockBinding)) {
      free(metadata);
      return 0;
    }

    blockEntry->imageblockStride = usedResource->buffer_stride_bytes;
    blockEntry->imageblockGroup  = usedResource->group;
  }

  for (uint32_t entryResourceIndex = 0u; entryResourceIndex < entryInfo->count; entryResourceIndex++) {
    ShaderEntryInfo    *entry;
    uint32_t            capacity;

    entry    = &entryInfo->entries[entryResourceIndex];
    capacity = entry->resourceCount;

    entry->resourceStart = entryResourceCount;
    entry->resourceCount = 0u;
    entryResourceCount  += capacity;
  }

  if (entryResourceCount != usedResourceCount) {
    free(metadata);
    return 0;
  }

  for (uint32_t resourceIndex = 0u; resourceIndex < runtimeInfo->resource_count; resourceIndex++) {
    GPUShaderResourceReflection   resourceLayout;
    GPUShaderResourceReflection  *canonical;
    GPUShaderResourceReflection  *entryResource;
    const USLRuntimeResource     *sourceResource;
    ShaderEntryInfo              *shaderEntry;
    ShaderResourceBindingInfo    *bindingInfo;
    size_t                        paramSize;
    GPUShaderStageFlags           resourceVisibility;
    GPUBindingType                bindingType;
    uint32_t                      groupIndex;
    uint32_t                      binding;
    uint32_t                      backendBinding;
    uint32_t                      arrayCount;

    sourceResource = &runtimeInfo->resources[resourceIndex];

    if (!sourceResource->used || uslImageblockBuffer(sourceResource)) {
      continue;
    }

    shaderEntry = &entryInfo->entries[sourceResource->entry_index];
    arrayCount  = sourceResource->descriptor_count;
    memset(&resourceLayout, 0, sizeof(resourceLayout));

    if (arrayCount == 0u
        || !shaderVisibilityFromUSLStage(sourceResource->stage, &resourceVisibility)
        || resourceVisibility != shaderEntry->stage
        || !bindingTypeFromUSLResource(backend, sourceResource, &bindingType)
        || !shaderPublicBindingFromUSLResource(sourceResource,
                                               &groupIndex,
                                               &binding)
        || !shaderBackendBindingFromUSLResource(backend,
                                                sourceResource,
                                                &backendBinding)
        || !runtimeTextSize(sourceResource->param, &paramSize)) {
      free(metadata);
      return 0;
    }

    if (backend == GPU_BACKEND_WEBGPU && bindingType == GPU_BINDING_READ_ONLY_STORAGE_BUFFER)
      bindingType = webgpuStorageAccess(runtimeInfo, sourceResource);

    resourceLayout.bindingType = bindingType;

    if (!bindingLayoutFromUSLResource(sourceResource,
                                      bindingType,
                                      &resourceLayout)) {
      free(metadata);
      return 0;
    }

    if (backend == GPU_BACKEND_WEBGPU && bindingType == GPU_BINDING_SAMPLER
        && resourceLayout.sampler.type == GPU_SAMPLER_BINDING_FILTERING
        && webgpuSamplerUnfilterable(runtimeInfo, sourceResource)) {
      resourceLayout.sampler.type = GPU_SAMPLER_BINDING_NON_FILTERING;
    }

    /* its state read where integer textures are fetched by it: its layouts add the group's sampler states */
    if (bindingType == GPU_BINDING_SAMPLER && (sourceResource->buffer_access & USL_RUNTIME_BUFFER_ACCESS_SAMPLER_STATE))
      resourceLayout.sampler.integerSamples = true;

    bindingInfo = NULL;

    for (uint32_t bindingIndex = 0u; bindingIndex < resourceBindings->count; bindingIndex++) {
      ShaderResourceBindingInfo    *bindingItem;

      bindingItem = &resourceBindings->entries[bindingIndex];

      if (bindingItem->groupIndex == groupIndex
          && bindingItem->binding == binding
          && bindingItem->bindingType == bindingType) {
        bindingInfo = bindingItem;
        break;
      }
    }

    if (bindingInfo) {
      if (bindingInfo->backendBinding != backendBinding) {
        free(metadata);
        return 0;
      }
    } else {
      bindingInfo                 = &resourceBindings->entries[resourceBindings->count++];
      bindingInfo->groupIndex     = groupIndex;
      bindingInfo->binding        = binding;
      bindingInfo->bindingType    = bindingType;
      bindingInfo->backendBinding = backendBinding;

      if (setWords) {
        bindingInfo->samplerStates.words  = setWords;
        setWords                         += entryWords;
      }
    }

    if (bindingType == GPU_BINDING_SAMPLER && (sourceResource->buffer_access & USL_RUNTIME_BUFFER_ACCESS_SAMPLER_STATE)) {
      /* its states in its group's sampler states, an element's each */
      if (binding >= USL_SAMPLER_STATE_SLOTS || sourceResource->entry_index >= runtimeInfo->entry_point_count) {
        free(metadata);
        return 0;
      }

      shaderEntrySetAdd(&bindingInfo->samplerStates, sourceResource->entry_index);
      bindingInfo->stateCount     = arrayCount > bindingInfo->stateCount ? arrayCount : bindingInfo->stateCount;
    }

    canonical = NULL;

    for (uint32_t canonicalIndex = 0u; canonicalIndex < resourceCount; canonicalIndex++) {
      GPUShaderResourceReflection *canonicalItem;

      canonicalItem = &resources[canonicalIndex];

      if (canonicalItem->groupIndex == groupIndex
          && canonicalItem->binding == binding
          && canonicalItem->bindingType == bindingType) {
        canonical = canonicalItem;
        break;
      }
    }

    if (canonical) {
      if (canonical->arrayCount != arrayCount
          || !shaderResourceLayoutEqual(canonical, &resourceLayout)) {
        shaderLayoutsDiffer(library, entryInfo, entryResources, canonical, sourceResource);
        free(metadata);
        return 0;
      }

      canonical->visibility       |= resourceVisibility;
      canonical->hasDynamicOffset  = canonical->hasDynamicOffset
                                     || sourceResource->dynamic_offset != 0u;

      /* the layouts' union: a sampler's alone */
      if (bindingType == GPU_BINDING_SAMPLER)
        canonical->sampler.integerSamples |= resourceLayout.sampler.integerSamples;
    } else {
      canonical                   = &resources[resourceCount++];
      *canonical                  = resourceLayout;
      canonical->name             = storeMetadataText(&textCursor,
                                                      sourceResource->param,
                                                      paramSize);
      canonical->groupIndex       = groupIndex;
      canonical->binding          = binding;
      canonical->bindingType      = bindingType;
      canonical->visibility       = resourceVisibility;
      canonical->arrayCount       = arrayCount;
      canonical->hasDynamicOffset = sourceResource->dynamic_offset != 0u;
    }

    entryResource = NULL;

    for (uint32_t entryBindingIndex = 0u; entryBindingIndex < shaderEntry->resourceCount; entryBindingIndex++) {
      GPUShaderResourceReflection *entryItem;

      entryItem = &entryResources[shaderEntry->resourceStart + entryBindingIndex];

      if (entryItem->groupIndex == groupIndex
          && entryItem->binding == binding
          && entryItem->bindingType == bindingType) {
        entryResource = entryItem;
        break;
      }
    }

    if (entryResource) {
      if (entryResource->arrayCount != arrayCount) {
        free(metadata);
        return 0;
      }

      entryResource->visibility |= resourceVisibility;
      entryResource->hasDynamicOffset = entryResource->hasDynamicOffset
                                        || sourceResource->dynamic_offset != 0u;

      if (bindingType == GPU_BINDING_SAMPLER)
        entryResource->sampler.integerSamples |= resourceLayout.sampler.integerSamples;
    } else {
      entryResource                   = &entryResources[shaderEntry->resourceStart +
                                      shaderEntry->resourceCount++];
      *entryResource                  = *canonical;
      entryResource->visibility       = resourceVisibility;

      if (bindingType == GPU_BINDING_SAMPLER)
        entryResource->sampler.integerSamples = resourceLayout.sampler.integerSamples;
      entryResource->hasDynamicOffset = sourceResource->dynamic_offset != 0u;
    }
  }

  for (uint32_t samplerIndex = 0u; samplerIndex < runtimeInfo->static_sampler_count; samplerIndex++) {
    GPUShaderStaticSamplerInfo     samplerItem;
    const USLRuntimeStaticSampler *sourceSampler;
    const ShaderEntryInfo         *samplerEntry;
    GPUShaderStageFlags            samplerVisibility;
    uint32_t                       samplerEntryIndex;
    uint32_t                       duplicate;

    sourceSampler = &runtimeInfo->static_samplers[samplerIndex];

    if (!shaderVisibilityFromUSLStage(sourceSampler->stage, &samplerVisibility)) {
      free(metadata);
      return 0;
    }

    /* its entry: the first of its name, which the stage must be; a name another stage's entry keeps first is
       looked through for */
    samplerEntryIndex = UINT32_MAX;

    if ((samplerEntry = findShaderEntryIn(entryInfo, sourceSampler->entry)) && samplerEntry->stage == samplerVisibility)
      samplerEntryIndex = (uint32_t)(samplerEntry - entryInfo->entries);

    for (uint32_t i = 0u; samplerEntry && samplerEntryIndex == UINT32_MAX && i < entryInfo->count; i++) {
      if (entryInfo->entries[i].stage == samplerVisibility && strcmp(entryInfo->entries[i].name, sourceSampler->entry) == 0)
        samplerEntryIndex = i;
    }

    if (samplerEntryIndex == UINT32_MAX) {
      free(metadata);
      return 0;
    }

    staticSamplerInfoFromUSL(sourceSampler, samplerVisibility, &samplerItem);

    if (!staticSamplerDescIsValid(&samplerItem.desc)) {
      free(metadata);
      return 0;
    }

    duplicate = UINT32_MAX;

    for (uint32_t samplerMatchIndex = 0u; samplerMatchIndex < staticSamplers->count; samplerMatchIndex++) {
      if (staticSamplerInfoEqual(&staticSamplers->items[samplerMatchIndex], &samplerItem)) {
        duplicate = samplerMatchIndex;
        break;
      }
    }

    if (duplicate != UINT32_MAX) {
      shaderEntrySetAdd(&staticSamplers->items[duplicate].entries, samplerEntryIndex);
      staticSamplers->items[duplicate].visibility |= samplerVisibility;
      continue;
    }

    if (setWords) {
      samplerItem.entries.words  = setWords;
      setWords                  += entryWords;
    }

    shaderEntrySetAdd(&samplerItem.entries, samplerEntryIndex);
    staticSamplers->items[staticSamplers->count++] = samplerItem;
  }

  if (!resolvePTXStaticSamplers(runtimeInfo, staticSamplers, ptxInfo)) {
    free(metadata);
    return 0;
  }

  if (!assignShaderStateWords(resourceBindings)) {
    free(metadata);
    return 0;
  }

  clearShaderMetadata(library);

  if (constantOffset != SIZE_MAX) {
    library->_constants = (USLRuntimeSpecConstant *)(metadata + constantOffset);
  }

  library->_constantCount = runtimeInfo->spec_constant_count;

  if (library->_constantCount > 0u) {
    memcpy(library->_constants, runtimeInfo->spec_constants,
           (size_t)library->_constantCount * sizeof(*library->_constants));
    indexConstantMetadata(library);
  }

  library->_metadata         = metadata;
  library->_entryWords       = entryWords;
  library->_entryInfo        = entryInfo;
  library->_entryResources   = entryResources;
  library->_resourceBindings = resourceBindings;
  library->_staticSamplers   = staticSamplers;
  library->_ptxInfo          = ptxInfo;

  library->_reflection.resourceCount         = resourceCount;
  library->_reflection.pResources            = resources;
  library->_reflection.pushConstantSizeBytes = pushConstantSizeBytes;
  library->_reflection.pushConstantStages    = pushConstantStages;

  return 1;
}

static GPUResult
copyShaderReflection(const GPUShaderReflection *src,
                     GPUShaderReflection       *dst) {
  const GPUShaderResourceReflection *srcResources;
  GPUShaderResourceReflection       *dstResources;
  uint8_t                           *storage;
  char                              *text;
  const char                        *name;
  const char                        *copyName;
  size_t                             resourceBytes;
  size_t                             textBytes;
  size_t                             nameSize;
  size_t                             copySize;
  uint32_t                           countIndex;
  uint32_t                           copyIndex;

  if (!src || !dst) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  memset(dst, 0, sizeof(*dst));
  dst->pushConstantSizeBytes = src->pushConstantSizeBytes;
  dst->pushConstantStages    = src->pushConstantStages;

  if (src->resourceCount == 0u) {
    return GPU_OK;
  }

  if (!src->pResources
      || (size_t)src->resourceCount > SIZE_MAX / sizeof(*dstResources)) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  srcResources  = src->pResources;
  resourceBytes = (size_t)src->resourceCount * sizeof(*dstResources);
  textBytes     = 0u;

  for (countIndex = 0u; countIndex < src->resourceCount; countIndex++) {
    name     = srcResources[countIndex].name ? srcResources[countIndex].name : "";
    nameSize = strlen(name) + 1u;

    if (textBytes > SIZE_MAX - nameSize) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    textBytes += nameSize;
  }

  if (resourceBytes > SIZE_MAX - textBytes) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (!(storage = calloc(1, resourceBytes + textBytes))) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  dstResources = (GPUShaderResourceReflection *)storage;
  text         = (char *)(storage + resourceBytes);

  for (copyIndex = 0u; copyIndex < src->resourceCount; copyIndex++) {
    copyName = srcResources[copyIndex].name ? srcResources[copyIndex].name : "";
    copySize = strlen(copyName) + 1u;

    dstResources[copyIndex]      = srcResources[copyIndex];
    dstResources[copyIndex].name = text;
    memcpy(text, copyName, copySize);
    text += copySize;
  }

  dst->resourceCount = src->resourceCount;
  dst->pResources    = dstResources;

  return GPU_OK;
}

/* the backend refused a payload: there's no library to name, so the payload
 * (api/pipeline_report.c); hash: USL's, 0 for an app's own code */
static void
shaderLibraryRefused(GPUDevice *device, GPUApi *api, uint64_t size, uint64_t hash, bool binary) {
  GPUShaderLibrary payload = {0};

  payload._api           = api;
  payload._payloadSize   = size;
  payload._payloadHash   = hash;
  payload._payloadBinary = binary;
  pipelineFailed(device, GPU_ERROR_BACKEND_FAILURE, "shader library", NULL, &payload, NULL, NULL, 0u);
}

/* USL made nothing for this device: the target it was asked for, the
 * semantic features the artifact needs that the target lacks (device_fence
 * on WGSL), and the payloads it carries (all a runtime-only USL can use),
 * so a missing variant shows which. A supported target that got nothing is
 * reported to the app; an unsupported one is an answer, logged only with
 * GPU_USL_LOG. "USL compile failed" stays first: tests match it */
static void
uslLibraryFailed(GPUDevice           *device,
                 GPUApi              *api,
                 const void          *bytecode,
                 size_t               size,
                 const USLTargetSpec *target,
                 USResult             result,
                 GPUResult            rc) {
  USReflection     reflection = {0};
  GPUShaderLibrary payload    = {0};
  char             caps[512];
  char             packed[320];
  char             lacks[192];
  size_t           used;
  size_t           lacked;
  uint32_t         count;
  uint32_t         i;
  uint32_t         j;
  int              n;

  if (rc != GPU_ERROR_BACKEND_FAILURE && !getenv("GPU_USL_LOG"))
    return;

  if (us_target_caps(target, caps, sizeof(caps)) != USLOk)
    caps[0] = '\0';

  packed[0] = '\0';
  lacks[0]  = '\0';
  count     = 0u;
  used      = 0u;
  lacked    = 0u;

  if (us_reflect(bytecode, size, &reflection) == USLOk) {
    count = reflection.embedded_blobs.blob_count;

    for (i = 0u; i < count && reflection.embedded_blobs.blobs && used < sizeof(packed); i++) {
      const USLRuntimeEmbeddedBlob *blob = &reflection.embedded_blobs.blobs[i];

      n = snprintf(packed + used, sizeof(packed) - used, "%s backend %u %s %u bytes, base %016llx, features %llx",
                   i ? ";" : ":", (unsigned)blob->backend,
                   blob->encoding == USL_RUNTIME_EMBEDDED_BLOB_ENCODING_BINARY ? "binary" : "text",
                   (unsigned)blob->data_size, (unsigned long long)blob->target_base_hash,
                   (unsigned long long)blob->target_feature_mask);
      used = n < 0 ? sizeof(packed) : used + (size_t)n;
    }

    for (i = 0u; i < reflection.runtime.capability_requirement_count && reflection.runtime.capability_requirements
                 && lacked < sizeof(lacks); i++) {
      const USLRuntimeCapabilityRequirement *requirement = &reflection.runtime.capability_requirements[i];

      for (j = 0u; j < requirement->atom_count && lacked < sizeof(lacks); j++) {
        const USLCapabilityAtomDesc *atom = &requirement->atoms[j];

        if (atom->family != USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE
            || us_target_supports_feature(target, (USLSemanticFeatureId)atom->id)) {
          continue;
        }

        n = snprintf(lacks + lacked, sizeof(lacks) - lacked, "%s%s (%s)", lacked ? ", " : ", lacks ",
                     atom->text[0] ? atom->text : "a semantic feature", requirement->entry);
        lacked = n < 0 ? sizeof(lacks) : lacked + (size_t)n;
      }
    }

    us_free_reflection(&reflection);
  }

  if (rc != GPU_ERROR_BACKEND_FAILURE) {
    fprintf(stderr, "GPU: USL compile failed (result=%d, backend=%u, profile=%06x, caps=%s): unsupported%s; "
                    "%u packed payload%s%s\n",
            (int)result, (unsigned)target->backend, (unsigned)target->profile, caps, lacks,
            (unsigned)count, count == 1u ? "" : "s", packed);
    return;
  }

  pipelineDriverMessage("USL compile failed (result=%d, backend=%u, profile=%06x, caps=%s); %u packed payload%s%s",
                        (int)result, (unsigned)target->backend, (unsigned)target->profile, caps,
                        (unsigned)count, count == 1u ? "" : "s", packed);
  payload._api = api;
  pipelineFailed(device, rc, "shader library", NULL, &payload, NULL, NULL, 0u);
}

static GPUResult
createShaderLibraryFromBackendText(GPUDevice         *device,
                                   const void        *sourceData,
                                   uint64_t           sourceSize,
                                   uint32_t           defineCount,
                                   uint32_t           compileFlags,
                                   uint64_t           payloadHash,
                                   GPUShaderLibrary **outLibrary) {
  GPUApi *api;

  if (!(api = deviceApi(device))) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (!api->library.newLibraryWithSource || defineCount > 0u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (!sourceData || sourceSize == 0u
      || sourceSize > (uint64_t)SIZE_MAX) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  pipelineDriverMessage(NULL);
  *outLibrary = api->library.newLibraryWithSource(device,
                                                  sourceData,
                                                  sourceSize,
                                                  compileFlags);

  if (!*outLibrary) {
    shaderLibraryRefused(device, api, sourceSize, payloadHash, false);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  (*outLibrary)->_api         = api;
  (*outLibrary)->_device      = device;
  (*outLibrary)->_payloadSize = sourceSize;
  (*outLibrary)->_payloadHash = payloadHash;

  return GPU_OK;
}

static GPUResult
createShaderLibraryFromMSLText(GPUDevice                        *device,
                               const GPUShaderLibraryCreateInfo *info,
                               GPUShaderLibrary                **outLibrary) {
  GPUApi *api;

  api = deviceApi(device);

  if (!api || api->backend != GPU_BACKEND_METAL) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  return createShaderLibraryFromBackendText(device,
                                            info->sourceData,
                                            info->sourceSize,
                                            info->defineCount,
                                            GPU_SHADER_SOURCE_COMPILE_NONE,
                                            0u,
                                            outLibrary);
}

static GPUResult
createShaderLibraryFromWGSLText(GPUDevice                        *device,
                                const GPUShaderLibraryCreateInfo *info,
                                GPUShaderLibrary                **outLibrary) {
  GPUApi *api;

  api = deviceApi(device);

  if (!api || api->backend != GPU_BACKEND_WEBGPU) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  return createShaderLibraryFromBackendText(device,
                                            info->sourceData,
                                            info->sourceSize,
                                            info->defineCount,
                                            GPU_SHADER_SOURCE_COMPILE_NONE,
                                            0u,
                                            outLibrary);
}

static GPUResult
createShaderLibraryFromBackendBinary(GPUDevice         *device,
                                     const void        *sourceData,
                                     uint64_t           sourceSize,
                                     uint32_t           defineCount,
                                     uint64_t           payloadHash,
                                     GPUShaderLibrary **outLibrary) {
  GPUApi *api;

  if (!(api = deviceApi(device))) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (!api->library.newLibraryWithBinary || defineCount > 0u
      || !sourceData || sourceSize == 0u || sourceSize > (uint64_t)SIZE_MAX) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  pipelineDriverMessage(NULL);
  *outLibrary = api->library.newLibraryWithBinary(device,
                                                  sourceData,
                                                  sourceSize);

  if (!*outLibrary) {
    shaderLibraryRefused(device, api, sourceSize, payloadHash, true);
    return GPU_ERROR_BACKEND_FAILURE;
  }

  (*outLibrary)->_api           = api;
  (*outLibrary)->_device        = device;
  (*outLibrary)->_payloadSize   = sourceSize;
  (*outLibrary)->_payloadHash   = payloadHash;
  (*outLibrary)->_payloadBinary = true;

  return GPU_OK;
}

static GPUResult
createShaderLibraryFromBinary(GPUDevice                        *device,
                              const GPUShaderLibraryCreateInfo *info,
                              GPUShaderLibrary                **outLibrary) {
  GPUApi *api;

  api = deviceApi(device);

  if (!api || api->backend != GPU_BACKEND_VULKAN) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  return createShaderLibraryFromBackendBinary(device,
                                              info->sourceData,
                                              info->sourceSize,
                                              info->defineCount,
                                              0u,
                                              outLibrary);
}

/* every stage, vertex to callable */
#define GPU_SUBGROUP_ALL_STAGES ((GPU_SHADER_STAGE_CALLABLE_BIT << 1u) - 1u)

/* USL's stages (1 << USLRuntimeStage) of GPU-C's: a node is a compute entry */

static uint32_t
uslSubgroupLaneStages(GPUShaderStageFlags stages) {
  static const struct {
    GPUShaderStageFlags stage;
    uint32_t            usl;
  } map[] = {
    {GPU_SHADER_STAGE_VERTEX_BIT,         1u << USL_RUNTIME_STAGE_VERTEX},
    {GPU_SHADER_STAGE_FRAGMENT_BIT,       1u << USL_RUNTIME_STAGE_FRAGMENT},
    {GPU_SHADER_STAGE_COMPUTE_BIT,        1u << USL_RUNTIME_STAGE_COMPUTE | 1u << USL_RUNTIME_STAGE_NODE},
    {GPU_SHADER_STAGE_TASK_BIT,           1u << USL_RUNTIME_STAGE_TASK},
    {GPU_SHADER_STAGE_MESH_BIT,           1u << USL_RUNTIME_STAGE_MESH},
    {GPU_SHADER_STAGE_RAY_GENERATION_BIT, 1u << USL_RUNTIME_STAGE_RAY_GENERATION},
    {GPU_SHADER_STAGE_MISS_BIT,           1u << USL_RUNTIME_STAGE_MISS},
    {GPU_SHADER_STAGE_CLOSEST_HIT_BIT,    1u << USL_RUNTIME_STAGE_CLOSEST_HIT},
    {GPU_SHADER_STAGE_ANY_HIT_BIT,        1u << USL_RUNTIME_STAGE_ANY_HIT},
    {GPU_SHADER_STAGE_INTERSECTION_BIT,   1u << USL_RUNTIME_STAGE_INTERSECTION},
    {GPU_SHADER_STAGE_CALLABLE_BIT,       1u << USL_RUNTIME_STAGE_CALLABLE}
  };
  uint32_t usl;
  uint32_t i;

  for (i = 0u, usl = 0u; i < GPU_ARRAY_LEN(map); i++) {
    if (stages & map[i].stage)
      usl |= map[i].usl;
  }

  return usl;
}

/* the USL target a device's libraries compile for: the backend's own
 * (usl_target.h), then the device's profile and the atoms its features and
 * quirks name. outTarget points at targetAtoms (GPU_USL_TARGET_ATOMS), which
 * must outlive it. Compiles and shaderTargetSupportsFeature both take theirs
 * from here, so what a device is said to have and what it compiles agree */
static GPUResult
deviceUSLTarget(const GPUDevice       *device,
                bool                   texelReads,
                USLTargetSpec         *outTarget,
                USLCapabilityAtomDesc *targetAtoms) {
  USLTargetSpec target;
  GPUApi       *api;
  USResult      atomResult;
  uint32_t      targetAtomCount;
  uint32_t      floatModeIndex;
  uint32_t      floatAtomicIndex;
  uint32_t      lanes;

  if (!(api = deviceApi(device))) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (!uslDefaultTarget(api->backend, &target)) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  targetAtomCount = 0u;

  if (api->backend == GPU_BACKEND_CUDA) {
    if (device->uslTargetVersion != 0u
        && !uslCUDAPTXAtom(&targetAtoms[targetAtomCount++],
                           device->uslTargetVersion)) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (!uslCUDASMAtom(&targetAtoms[targetAtomCount++],
                       device->uslTargetArchitecture)) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (device->uslTensorMaps && us_cap_atom_text(&targetAtoms[targetAtomCount++], "tensor_maps") != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (GPUIsFeatureEnabled(device, GPU_FEATURE_SHADER_F16)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SHADER_F16,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (device->subgroupStages != 0u) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SUBGROUP,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device, GPU_FEATURE_SHADER_SUBGROUP_CLOCK)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SHADER_SUBGROUP_CLOCK,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device, GPU_FEATURE_SHADER_DEVICE_CLOCK)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SHADER_DEVICE_CLOCK,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device,
                            GPU_FEATURE_COMPUTE_DERIVATIVES_QUADS)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_COMPUTE_DERIVATIVES_QUADS,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device,
                            GPU_FEATURE_COMPUTE_DERIVATIVES_LINEAR)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_COMPUTE_DERIVATIVES_LINEAR,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }
  } else if (api->backend == GPU_BACKEND_VULKAN) {
    if (device->uslTargetProfile == 0u) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    target.profile = (USLTargetProfile)device->uslTargetProfile;

    for (floatModeIndex = 0u; floatModeIndex < GPU_ARRAY_LEN(gpu_spirvPreserveAtoms); ++floatModeIndex) {
      if ((device->uslFloatPreserve & (1u << floatModeIndex))
          && us_cap_atom_text(&targetAtoms[targetAtomCount++],
                              gpu_spirvPreserveAtoms[floatModeIndex]) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }

      if ((device->uslFma & (1u << floatModeIndex))
          && us_cap_atom_text(&targetAtoms[targetAtomCount++], gpu_spirvFmaAtoms[floatModeIndex]) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }

      if ((device->uslDenormPreserve & (1u << floatModeIndex))
          && us_cap_atom_text(&targetAtoms[targetAtomCount++], gpu_spirvDenormAtoms[floatModeIndex]) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }

      if ((device->uslRoundingRTE & (1u << floatModeIndex))
          && us_cap_atom_text(&targetAtoms[targetAtomCount++], gpu_spirvRteAtoms[floatModeIndex]) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (device->uslHalfRoundtrip
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], "spirv_f16_roundtrip") != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    /* Qualcomm's compiler: NoContraction on OpFConvert asserts it, and
     * (x*c)>>s with c = odd*2^k, s = k+1 comes out as x. its int-to-float
     * conversions run as fast as the bit steps USL would put in their place,
     * and large loops that load a buffer faster than their copies */
    if (device->uslQualcommCompiler
        && (us_cap_atom_text(&targetAtoms[targetAtomCount++], "spirv_bare_conversions") != USLOk
            || us_cap_atom_text(&targetAtoms[targetAtomCount++], "spirv_guard_mul_shift") != USLOk
            || us_cap_atom_text(&targetAtoms[targetAtomCount++], USL_NO_SMALL_INT_FLOATS_ATOM) != USLOk
            || us_cap_atom_text(&targetAtoms[targetAtomCount++], USL_ROLLED_LOAD_LOOPS_ATOM) != USLOk)) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (device->uslFloatControls2
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], "spirv_float_controls2") != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (device->uslStorageF16
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], "spv_storage_buffer16_bit_access") != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (device->uslIOF16
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], "spv_storage_input_output16") != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    /* without one, USL packs that class's narrow data in 32-bit words */
    for (floatModeIndex = 0u; floatModeIndex < GPU_ARRAY_LEN(gpu_spirvNarrowAtoms); ++floatModeIndex) {
      if ((device->uslNarrowStorage & (1u << floatModeIndex))
          && us_cap_atom_text(&targetAtoms[targetAtomCount++], gpu_spirvNarrowAtoms[floatModeIndex]) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    /* with both, packed stores that neighbouring lanes share a word of are
     * written by one lane */
    for (floatModeIndex = 0u; floatModeIndex < GPU_ARRAY_LEN(gpu_spirvSubgroupAtoms); ++floatModeIndex) {
      if ((device->uslSubgroupOps & (1u << floatModeIndex))
          && us_cap_atom_text(&targetAtoms[targetAtomCount++], gpu_spirvSubgroupAtoms[floatModeIndex]) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    /* dot4_i8_packed / dot4_u8_packed as OpSDot / OpUDot; USL spells them out in 32-bit steps without it */
    if (device->uslIntegerDot
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], "spv_integer_dot_product") != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    /* reorder_hit and invoke_hit through hit objects, matrix_vector_mad through cooperative vectors. without them USL
     * traces the ray where it is invoked, and loops */
    if (device->uslHitObjects
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], USL_SPV_REORDER_ATOM) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (device->uslMatrixVector
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], USL_SPV_VECTOR_ATOM) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (uslWide64Atoms(device, targetAtoms, &targetAtomCount) != GPU_OK) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (uslNarrowIntAtoms(device, targetAtoms, &targetAtomCount) != GPU_OK) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    /* a portability-subset device: native Int64, 64-bit division in 32-bit
     * words, the faster form there */
    if (device->uslPortabilitySubset
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], "vk_khr_portability_subset") != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (GPUIsFeatureEnabled(device, GPU_FEATURE_SHADER_F16)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SHADER_F16,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (device->subgroupStages != 0u) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SUBGROUP,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device, GPU_FEATURE_SHADER_SUBGROUP_CLOCK)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SHADER_SUBGROUP_CLOCK,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device, GPU_FEATURE_SHADER_DEVICE_CLOCK)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SHADER_DEVICE_CLOCK,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device,
                            GPU_FEATURE_COMPUTE_DERIVATIVES_QUADS)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_COMPUTE_DERIVATIVES_QUADS,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device,
                            GPU_FEATURE_COMPUTE_DERIVATIVES_LINEAR)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_COMPUTE_DERIVATIVES_LINEAR,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (device->uslUntypedPointers) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_UNTYPED_POINTERS,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }
  } else if (api->backend == GPU_BACKEND_DX12) {
    if (device->uslTargetProfile == 0u) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    target.profile = (USLTargetProfile)device->uslTargetProfile;
    /* SM 6.9 is the highest native profile with a passing Windows runtime
     * pipeline gate. higher device/DXC ceilings remain on the HLSL path. */
    if (target.backend == USL_BACKEND_DXIL
        && target.profile > USL_TARGET_PROFILE_HLSL_SM_6_9) {
      target.profile = USL_TARGET_PROFILE_HLSL_SM_6_9;
    }

    if (GPUIsFeatureEnabled(device, GPU_FEATURE_SHADER_F16)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SHADER_F16,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    /* the types the backend found native: 64-bit ones (D3D12_OPTIONS' double
     * ops, OPTIONS1's Int64ShaderOps with SM 6.0), int16_t and uint16_t
     * (OPTIONS4's Native16BitShaderOps with SM 6.2) */
    if (uslWide64Atoms(device, targetAtoms, &targetAtomCount) != GPU_OK
        || uslNarrowIntAtoms(device, targetAtoms, &targetAtomCount) != GPU_OK) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    /* wave ops for USL's own use (half stores paired across lanes), apart
     * from the subgroups an app enables for its own shaders */
    if (device->adapter && adapterOwnSubgroups(device->adapter)
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], "hlsl_wave_ops") != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (device->subgroupStages != 0u) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SUBGROUP,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device,
                            GPU_FEATURE_COMPUTE_DERIVATIVES_QUADS)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_COMPUTE_DERIVATIVES_QUADS,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    /* 6.7's advanced texture ops: compares at a level, one SampleCmpLevel; integer textures by runtime samplers */
    if (device->uslAdvancedTextureOps
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], USL_ADVANCED_TEXTURE_OPS_ATOM) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  } else if (api->backend == GPU_BACKEND_METAL) {
    if (GPUIsFeatureEnabled(device, GPU_FEATURE_TILE_SHADERS)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_TILE_SHADER,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device, GPU_FEATURE_IMAGEBLOCKS)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_IMAGEBLOCK,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device, GPU_FEATURE_FRAMEBUFFER_FETCH)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_FRAMEBUFFER_FETCH,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (device->uslCubeGradFixup
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], "metal_cube_grad_fixup") != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (device->uslTargetVersion >= 401u
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], "msl4_1") != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (device->uslTensorLoops
        && us_cap_atom_text(&targetAtoms[targetAtomCount++], "metal_tensor_loops") != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }

    if (device->subgroupStages != 0u) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SUBGROUP,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }

      if (api->device.supportsSubgroupOperations
          && api->device.supportsSubgroupOperations(device->adapter,
                                                    GPU_SHADER_STAGE_COMPUTE_BIT,
                                                    GPU_BACKEND_SUBGROUP_OPERATION_SHUFFLE_RELATIVE_NATIVE_BIT)
          && us_cap_atom_text(&targetAtoms[targetAtomCount++],
                              "metal_simd_shift_fill") != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (GPUIsFeatureEnabled(device, GPU_FEATURE_SHADER_F16)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SHADER_F16,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }
  } else if (api->backend == GPU_BACKEND_WEBGPU) {
    if (GPUIsFeatureEnabled(device, GPU_FEATURE_SHADER_F16)) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SHADER_F16,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (device->subgroupStages != 0u) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_SUBGROUP,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (device->uslStorageExtAccess) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_STORAGE_TEXTURE_EXTENDED_ACCESS,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }

    if (device->uslStorageExtFormats) {
      if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_STORAGE_TEXTURE_EXTENDED_FORMATS,
                           0u,
                           0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }
  }

  if (api->backend == GPU_BACKEND_METAL || api->backend == GPU_BACKEND_VULKAN) {
    for (floatAtomicIndex = 0u; floatAtomicIndex < GPU_ARRAY_LEN(gpu_floatAtomicFeatures); floatAtomicIndex++) {
      if ((device->uslFloatAtomicAdd & (1u << floatAtomicIndex))
          && us_cap_atom_init(&targetAtoms[targetAtomCount++],
                              USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                              gpu_floatAtomicFeatures[floatAtomicIndex],
                              0u,
                              0u) != USLOk) {
        return GPU_ERROR_BACKEND_FAILURE;
      }
    }
  }

  /* fragments ordered per pixel: a fragment's #raster_order buffers, and the
   * emulated imageblocks of fragments (api/tile.c); per sample where Vulkan
   * has the sample interlock too, for fragments that run per sample */

  if ((device->uslRasterOrder & GPU_USL_RASTER_ORDER_PIXEL)
      && (api->backend == GPU_BACKEND_METAL || api->backend == GPU_BACKEND_VULKAN
          || api->backend == GPU_BACKEND_DX12)
      && (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                           USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                           USL_SEMANTIC_FEATURE_ID_RASTER_ORDER,
                           0u,
                           0u) != USLOk
          || (api->backend == GPU_BACKEND_VULKAN && (device->uslRasterOrder & GPU_USL_RASTER_ORDER_SAMPLE)
              && us_cap_atom_text(&targetAtoms[targetAtomCount++],
                                  "spv_fragment_shader_sample_interlock") != USLOk))) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  /* read-only arrays through texel views where the device reads those faster */

  if (texelReads && us_cap_atom_text(&targetAtoms[targetAtomCount++], USL_TEXEL_READS_ATOM) != USLOk) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  /* integer textures by runtime samplers where the device samples none (WebGPU) or not every one (D3D12): fetched
     by the sampler's state, which bind groups bind themselves (descr/descriptor.c) */

  if ((api->backend == GPU_BACKEND_WEBGPU || api->backend == GPU_BACKEND_DX12)
      && us_cap_atom_text(&targetAtoms[targetAtomCount++], USL_SAMPLER_STATE_ATOM) != USLOk) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  /* read-write images of formats the device has no read-write texture for:
   * storage buffers; write-only ones too where it has no storage texture */

  if (device->imageBufferFormats & ~device->imageBufferWriteFormats) {
    char imageBuffers[USL_CAPABILITY_ATOM_TEXT_MAX];

    snprintf(imageBuffers,
             sizeof(imageBuffers),
             USL_IMAGE_BUFFER_ATOM_PREFIX "%llx",
             (unsigned long long)(device->imageBufferFormats & ~device->imageBufferWriteFormats));

    if (us_cap_atom_text(&targetAtoms[targetAtomCount++], imageBuffers) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  if (device->imageBufferWriteFormats) {
    char imageBuffers[USL_CAPABILITY_ATOM_TEXT_MAX];

    snprintf(imageBuffers,
             sizeof(imageBuffers),
             USL_IMAGE_BUFFER_WRITE_ATOM_PREFIX "%llx",
             (unsigned long long)device->imageBufferWriteFormats);

    if (us_cap_atom_text(&targetAtoms[targetAtomCount++], imageBuffers) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  /* subgroups one lane wide in the stages without the device's own */

  if (GPUIsFeatureEnabled(device, GPU_FEATURE_SUBGROUPS)
      && (lanes = uslSubgroupLaneStages(~device->subgroupStages)) != 0u) {
    char subgroupLanes[USL_CAPABILITY_ATOM_TEXT_MAX];

    snprintf(subgroupLanes, sizeof(subgroupLanes), USL_SUBGROUP_LANE_ATOM_PREFIX "%x", lanes);

    if (us_cap_atom_text(&targetAtoms[targetAtomCount++], subgroupLanes) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  if (GPUIsFeatureEnabled(device, GPU_FEATURE_DESCRIPTOR_INDEXING)) {
    atomResult = device->uslBoundedDescriptorIndexing
                   ? us_cap_atom_text(&targetAtoms[targetAtomCount++],
                                      "bounded_descriptor_indexing")
                   : us_cap_atom_init(&targetAtoms[targetAtomCount++],
                                      USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                                      USL_SEMANTIC_FEATURE_ID_DESCRIPTOR_INDEXING,
                                      0u,
                                      0u);

    if (atomResult != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  if (GPUIsFeatureEnabled(device, GPU_FEATURE_RAY_QUERY)) {
    if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                         USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                         USL_SEMANTIC_FEATURE_ID_RAY_QUERY,
                         0u,
                         0u) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  if (GPUIsFeatureEnabled(device, GPU_FEATURE_RAY_TRACING_PIPELINE)) {
    if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                         USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                         USL_SEMANTIC_FEATURE_ID_RAY_TRACING_PIPELINE,
                         0u,
                         0u) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  if (GPUIsFeatureEnabled(device,
                          GPU_FEATURE_INTERSECTION_FUNCTION_TABLE)) {
    if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                         USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                         USL_SEMANTIC_FEATURE_ID_INTERSECTION_FUNCTION_TABLE,
                         0u,
                         0u) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  /* subgroup matrices: the device's own, 8x8 held in registers where it
   * has none or lacks their forms, over the lanes its subgroups surely have */
  if (device->uslMatrix & GPU_USL_MATRIX_OWN) {
    if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                         USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                         USL_SEMANTIC_FEATURE_ID_SUBGROUP_MATRIX,
                         0u,
                         0u) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  /* its own forms where it lacks some, none: every one in registers */
  if (device->uslMatrix & GPU_USL_MATRIX_IN_REGISTERS) {
    char forms[USL_CAPABILITY_ATOM_TEXT_MAX];

    snprintf(forms, sizeof(forms), USL_SUBGROUP_MATRIX_FORMS_ATOM_PREFIX "%x", (unsigned)device->uslMatrixForms);

    if (us_cap_atom_text(&targetAtoms[targetAtomCount++],
                         device->uslMatrixForms ? forms : USL_SUBGROUP_MATRIX_EMULATED_ATOM) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  if (device->uslMatrixLanes) {
    char lanes[USL_CAPABILITY_ATOM_TEXT_MAX];

    snprintf(lanes,
             sizeof(lanes),
             "%s%u",
             (device->uslMatrix & GPU_USL_MATRIX_EXACT_LANES) ? USL_SUBGROUP_SIZE_ATOM_PREFIX
                                                              : USL_MIN_SUBGROUP_SIZE_ATOM_PREFIX,
             (unsigned)device->uslMatrixLanes);

    if (us_cap_atom_text(&targetAtoms[targetAtomCount++], lanes) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  if (GPUIsFeatureEnabled(device, GPU_FEATURE_ATOMIC64)) {
    if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                         USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                         USL_SEMANTIC_FEATURE_ID_ATOMIC64,
                         0u,
                         0u) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  if (GPUIsFeatureEnabled(device, GPU_FEATURE_EXECUTION_GRAPH)) {
    if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                         USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                         USL_SEMANTIC_FEATURE_ID_EXECUTION_GRAPH,
                         0u,
                         0u) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  if (GPUIsFeatureEnabled(device, GPU_FEATURE_SAMPLER_FEEDBACK)) {
    if (us_cap_atom_init(&targetAtoms[targetAtomCount++],
                         USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE,
                         USL_SEMANTIC_FEATURE_ID_SAMPLER_FEEDBACK,
                         0u,
                         0u) != USLOk) {
      return GPU_ERROR_BACKEND_FAILURE;
    }
  }

  /* more atoms than USL takes: an answer, not a crash (the array above
   * holds every one this function can add) */
  if (targetAtomCount > USL_RUNTIME_TARGET_MAX_ATOMS) {
    if (getenv("GPU_USL_LOG"))
      fprintf(stderr, "GPU: USL takes %u target atoms, this device names %u\n",
              (unsigned)USL_RUNTIME_TARGET_MAX_ATOMS, (unsigned)targetAtomCount);
    return GPU_ERROR_UNSUPPORTED;
  }

  if (targetAtomCount > 0u
      && us_target_extra_atoms(&target,
                               targetAtoms,
                               targetAtomCount) != USLOk) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  *outTarget = target;

  return GPU_OK;
}

/* emulated tile shading: the groups a module's resources and static samplers
 * take, and the lowest other one its tile kernels' and fragments' imageblocks
 * can have (UINT32_MAX: none, or no tile kernel or fragment with one) */
static GPUResult
uslTileGroups(GPUDevice  *device,
              GPUApi     *api,
              const void *bytecodeData,
              size_t      bytecodeSize,
              uint32_t   *outModuleGroups,
              uint32_t   *outTileGroup) {
  GPUDeviceCapabilities caps;
  USReflection          reflection = {0};
  const USRuntimeInfo  *runtime;
  uint32_t              groups, limit, i;
  bool                  tile;

  *outModuleGroups = 0u;
  *outTileGroup    = UINT32_MAX;

  if (us_reflect(bytecodeData, bytecodeSize, &reflection) != USLOk)
    return GPU_ERROR_BACKEND_FAILURE;

  runtime = &reflection.runtime;
  groups  = 0u;
  tile    = false;

  for (i = 0u; i < runtime->entry_point_count; i++)
    tile = tile || (runtime->entry_points[i].execution_flags & GPUShaderEntryExecutionTileBit)
           || (runtime->entry_points[i].stage == USL_RUNTIME_STAGE_FRAGMENT
               && runtimeEntryUsesImageblock(runtime, &runtime->entry_points[i]));

  for (i = 0u; i < runtime->resource_count; i++) {
    if (runtime->resources[i].group < 32u)
      groups |= 1u << runtime->resources[i].group;
  }

  for (i = 0u; i < runtime->static_sampler_count; i++) {
    if (runtime->static_samplers[i].spirv_set < 32u)
      groups |= 1u << runtime->static_samplers[i].spirv_set;
    if (runtime->static_samplers[i].wgsl_group >= 0 && runtime->static_samplers[i].wgsl_group < 32)
      groups |= 1u << runtime->static_samplers[i].wgsl_group;
  }

  us_free_reflection(&reflection);
  *outModuleGroups = groups;

  if (!tile || GPUGetDeviceCapabilities(device, &caps) != GPU_OK)
    return GPU_OK;

  limit = caps.limits.maxBindGroups < GPU_ENCODER_MAX_BIND_GROUPS
            ? caps.limits.maxBindGroups : GPU_ENCODER_MAX_BIND_GROUPS;

  for (i = 0u; i < limit; i++) {
    if (!(groups & (1u << i)) && i != api->tile.pushConstantGroup) {
      *outTileGroup = i;
      break;
    }
  }

  return GPU_OK;
}

/* whether a payload's text has the word; the text needn't end in a zero */
static bool
uslTextHas(const char *text, size_t size, const char *word) {
  const char *end;
  size_t      length;

  length = strlen(word);

  for (end = text + size; (size_t)(end - text) >= length; text++) {
    if (!(text = memchr(text, word[0], (size_t)(end - text) - length + 1u)))
      return false;

    if (memcmp(text, word, length) == 0)
      return true;
  }

  return false;
}

/* a target's atoms and the given one, which takes the place of an imageblock's */
static GPUResult
uslTargetWithAtom(USLTargetSpec         *target,
                  USLCapabilityAtomDesc  atoms[GPU_USL_TARGET_ATOMS],
                  const char            *atom) {
  const USLCapabilityAtomDesc *source;
  uint32_t                     count, i;

  source = target->extra_atoms;
  count  = 0u;

  for (i = 0u; i < target->extra_atom_count && count < GPU_USL_TARGET_ATOMS; i++) {
    if (source[i].family == USL_CAPABILITY_ATOM_FAMILY_CUSTOM
        && strncmp(source[i].text, USL_IMAGEBLOCK_ATOM_PREFIX, sizeof(USL_IMAGEBLOCK_ATOM_PREFIX) - 1u) == 0)
      continue;

    if (&atoms[count] != &source[i])
      atoms[count] = source[i];
    count++;
  }

  if (count >= GPU_USL_TARGET_ATOMS || count >= USL_RUNTIME_TARGET_MAX_ATOMS
      || us_cap_atom_text(&atoms[count++], atom) != USLOk
      || us_target_extra_atoms(target, atoms, count) != USLOk)
    return GPU_ERROR_UNSUPPORTED;

  return GPU_OK;
}

/* whether SPIR-V has a group operation on halves or vectors of them. the ones that give something else, votes and
 * ballots, take none from USL */

static bool
spirvSubgroupHalves(const void *data, size_t size) {
  enum {
    OP_TYPE_FLOAT  = 22u,
    OP_TYPE_VECTOR = 23u,
    OP_GROUP_FIRST = 333u, /* OpGroupNonUniformElect to OpGroupNonUniformQuadSwap */
    OP_GROUP_LAST  = 366u
  };

  const uint8_t *bytes;
  uint32_t       halves[4] = {0}; /* the types' ids, by lanes; no id is 0 */
  uint32_t       words[4];
  size_t         count, at, length, read;
  uint32_t       op;

  bytes = data;
  count = size / sizeof(uint32_t);

  for (at = 5u; at < count; at += length) {
    read = count - at < GPU_ARRAY_LEN(words) ? count - at : GPU_ARRAY_LEN(words);
    memset(words, 0, sizeof(words));
    memcpy(words, bytes + at * sizeof(uint32_t), read * sizeof(uint32_t));

    op     = words[0] & 0xffffu;
    length = words[0] >> 16;

    if (!length || length > count - at)
      return false;

    if (op == OP_TYPE_FLOAT && length == 3u && words[2] == 16u)
      halves[0] = words[1];
    else if (op == OP_TYPE_VECTOR && words[2] == halves[0] && words[3] >= 2u && words[3] <= 4u)
      halves[words[3] - 1u] = words[1];
    else if (op >= OP_GROUP_FIRST && op <= OP_GROUP_LAST
             && (words[1] == halves[0] || words[1] == halves[1] || words[1] == halves[2] || words[1] == halves[3]))
      return true;
  }

  return false;
}

/* takes shader_f16 from a target, which then holds halves in 32 bits. false: it had none */

static bool
uslTargetWithoutHalves(USLTargetSpec *target, USLCapabilityAtomDesc atoms[GPU_USL_TARGET_ATOMS]) {
  uint32_t count, i;

  for (i = 0u, count = 0u; i < target->extra_atom_count; i++) {
    if (target->extra_atoms[i].family != USL_CAPABILITY_ATOM_FAMILY_SEMANTIC_FEATURE
        || target->extra_atoms[i].id != USL_SEMANTIC_FEATURE_ID_SHADER_F16)
      atoms[count++] = target->extra_atoms[i];
  }

  return count != target->extra_atom_count && us_target_extra_atoms(target, atoms, count) == USLOk;
}

GPU_HIDE
bool
shaderTargetSupportsFeature(const GPUAdapter *adapter,
                            const GPUDevice  *device,
                            GPUFeature        feature) {
  USLCapabilityAtomDesc targetAtoms[GPU_USL_TARGET_ATOMS];
  USLTargetSpec         target;
  GPUApi               *api;
  char                  lanes[USL_CAPABILITY_ATOM_TEXT_MAX];

  /* subgroups: whether the backend's target can run every stage's one lane
   * wide (a device's own answer: GPUIsFeatureEnabled) */
  if (feature == GPU_FEATURE_SUBGROUPS) {
    snprintf(lanes, sizeof(lanes), USL_SUBGROUP_LANE_ATOM_PREFIX "%x", uslSubgroupLaneStages(GPU_SUBGROUP_ALL_STAGES));

    return !device && (api = adapterApi(adapter)) && uslDefaultTarget(api->backend, &target)
           && us_cap_atom_text(&targetAtoms[0], lanes) == USLOk
           && us_target_extra_atoms(&target, targetAtoms, 1u) == USLOk
           && us_target_supports_feature(&target, USL_SEMANTIC_FEATURE_ID_SUBGROUP);
  }

  if (feature != GPU_FEATURE_DEVICE_FENCE) {
    return false;
  }

  if (device) {
    if (deviceUSLTarget(device, false, &target, targetAtoms) != GPU_OK) {
      return false;
    }
  } else if (!(api = adapterApi(adapter)) || !uslDefaultTarget(api->backend, &target)) {
    return false;
  }

  return us_target_supports_feature(&target, USL_SEMANTIC_FEATURE_ID_DEVICE_FENCE);
}

/*
 * a module the target can't run whole: the entries it can, to compile by name,
 * and the others, a set in the module's entry order, refused
 * where a pipeline names them (shaderEntryRefused) while the rest run; a
 * fragment in raster order where the device can't order fragments, say.
 * UNSUPPORTED when it can run none; *outRefused empty when it can run each
 * one (the module refused for itself). *outRefused is made as wide as the
 * module's entries, *outEntryCount, which must be UINT32_MAX (none yet)
 */
static GPUResult
uslRunnableEntries(const void          *bytecode,
                   size_t               size,
                   const USLTargetSpec *target,
                   USReflection        *reflection,
                   bool                *reflected,
                   ShaderEntryNames    *outNames,
                   GPUShaderEntrySet   *outRefused,
                   uint32_t            *outEntryCount) {
  GPUShaderEntrySet runnable;
  GPUResult         rc;
  uint32_t          count;
  uint32_t          words;
  uint32_t          i;
  int               n;
  char              names[256];
  size_t            used;

  outNames->count = 0u;

  if (*outEntryCount != UINT32_MAX || (!*reflected && us_reflect(bytecode, size, reflection) != USLOk))
    return GPU_ERROR_BACKEND_FAILURE;

  *reflected = true;
  count      = reflection->runtime.entry_point_count;
  words      = entrySetWordsFor(count);

  if (!entrySetInitWords(outRefused, words))
    return GPU_ERROR_OUT_OF_MEMORY;

  *outEntryCount = count;

  if (!entrySetInitWords(&runnable, words))
    return GPU_ERROR_OUT_OF_MEMORY;

  rc = us_entries_support_target_words(bytecode, size, target, runnable.words ? runnable.words : &runnable.word, words)
           != USLOk ? GPU_ERROR_BACKEND_FAILURE
       : !shaderEntryNamesReserve(outNames, count) ? GPU_ERROR_OUT_OF_MEMORY
       : GPU_OK;

  for (i = 0u, used = 0u, names[0] = '\0'; rc == GPU_OK && i < count; i++) {
    if (shaderEntrySetHas(&runnable, i)) {
      outNames->items[outNames->count++] = reflection->runtime.entry_points[i].name;
      continue;
    }

    shaderEntrySetAdd(outRefused, i);

    if (used < sizeof(names)) {
      n    = snprintf(names + used, sizeof(names) - used, "%s%s", used ? ", " : "",
                      reflection->runtime.entry_points[i].name);
      used = n < 0 ? sizeof(names) : used + (size_t)n;
    }
  }

  shaderEntrySetFree(&runnable);

  if (rc != GPU_OK)
    return rc;

  if (!outNames->count)
    return GPU_ERROR_UNSUPPORTED;

  if (entrySetAnyWords(outRefused, words) && getenv("GPU_USL_LOG"))
    fprintf(stderr, "GPU: USL entries the target can't run, refused at their pipelines: %s\n", names);

  return GPU_OK;
}

static GPUResult
createShaderLibraryFromUSLImpl(GPUDevice               *device,
                               const void              *bytecodeData,
                               uint64_t                 bytecodeSize,
                               bool                     disableDiskCache,
                               bool                     texelReads,
                               const ShaderTileCompile *tile,
                               GPUShaderLibrary       **outLibrary) {
  USReflection                bootstrapReflection = {0};
  USCompileOutput             compileOutput       = {0};
  USLCompileOptions           compileOptions;
  USLTargetSpec               target;
  USLCapabilityAtomDesc       targetAtoms[GPU_USL_TARGET_ATOMS];
  USCompileInput              compileInput;
  GPUApi                     *api;
  const char                 *payloadBackend;
  const char                 *bootstrapEntry = NULL;
  const char                 *payloadEncoding;
  const char                 *payloadSource;
  const USLRuntimeEntryPoint *entry;
  USResult                    compileResult;
  GPUResult                   rc;
  uint32_t                    sourceCompileFlags;
  uint32_t                    namedFloatMode;
  uint32_t                    artifactFloatMode;
  uint32_t                    encoding;
  uint32_t                    bootstrapIndex;
  uint32_t                    moduleGroups;
  uint32_t                    tileGroup;
  char                        tileAtom[USL_CAPABILITY_ATOM_TEXT_MAX];
  ShaderEntryNames            runnable    = {0};
  GPUShaderEntrySet           refused     = {0};
  GPUShaderEntrySet           unsupported = {0};
  uint32_t                    entryCount;
  uint32_t                    entryWords;
  uint32_t                    entryIndex;
  bool                        refusedAny;
  bool                        first;
  bool                        reflected;
  bool                        targetSupported;

  if (!device || !bytecodeData || bytecodeSize == 0u
      || bytecodeSize > (uint64_t)SIZE_MAX || !outLibrary) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outLibrary = NULL;

  if (!(api = deviceApi(device))) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  moduleGroups    = 0u;
  tileGroup       = UINT32_MAX;
  entryCount      = UINT32_MAX; /* the refused set's, once made */
  entryWords      = 1u;
  refusedAny      = false;
  bootstrapIndex  = 0u;
  reflected       = false;
  targetSupported = true;

  if (tile) {
    /* a tile variant: the library's target and options, another tile */
    target         = tile->source->target;
    compileOptions = tile->source->options;

    if ((rc = uslTargetWithAtom(&target, targetAtoms, tile->atom)) != GPU_OK)
      return rc;

    goto compile;
  }

  if ((rc = deviceUSLTarget(device, texelReads, &target, targetAtoms)) != GPU_OK) {
    return rc;
  }

  /* emulated tile shading: tile kernels and fragments with an imageblock
   * compile with an imageblock atom, 16x16 tiles of one sample in the lowest
   * group the module leaves; other tiles and samples compile from the kept
   * artifact (api/tile.c). a module without them compiles as it would without
   * the feature */

  if (api->tile.emulated
      && (GPUIsFeatureEnabled(device, GPU_FEATURE_TILE_SHADERS) || GPUIsFeatureEnabled(device, GPU_FEATURE_IMAGEBLOCKS))) {
    if ((rc = uslTileGroups(device, api, bytecodeData, (size_t)bytecodeSize, &moduleGroups, &tileGroup)) != GPU_OK)
      return rc;

    if (tileGroup != UINT32_MAX) {
      snprintf(tileAtom, sizeof(tileAtom), USL_IMAGEBLOCK_ATOM_PREFIX "16x16s1g%u", (unsigned)tileGroup);

      if ((rc = uslTargetWithAtom(&target, targetAtoms, tileAtom)) != GPU_OK)
        return rc;
    }
  }

  /* dxil bootstraps one entry, the others compile by name later: a module it
   * can't run whole keeps the entries it can (uslRunnableEntries) */

  if (target.backend == USL_BACKEND_DXIL
      && !us_supports_target(bytecodeData,
                             (size_t)bytecodeSize,
                             &target)) {
    if ((rc = uslRunnableEntries(bytecodeData, (size_t)bytecodeSize, &target, &bootstrapReflection, &reflected,
                                 &runnable, &refused, &entryCount)) == GPU_OK
        && !(refusedAny = entrySetAnyWords(&refused, entryWords = entrySetWordsFor(entryCount))))
      rc = GPU_ERROR_UNSUPPORTED;

    if (rc != GPU_OK)
      goto cleanup;
  }

  if (us_compile_options_from_env(&compileOptions) != USLOk) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  /* the float mode: the environment's when it names one, else the one the
   * artifact was compiled and folded in, so USL's emission and the native
   * compiler's math below follow its folding. One named against the
   * artifact's is the caller's choice: kept (its folding stays), and said */
  namedFloatMode = compileOptions.flags & (USL_COMPILE_OPTION_FLAG_STRICT_IEEE
                                           | USL_COMPILE_OPTION_FLAG_RELAXED_FP);

  if (us_artifact_float_mode(bytecodeData, (size_t)bytecodeSize, &artifactFloatMode) == USLOk) {
    if (!namedFloatMode) {
      compileOptions.flags |= artifactFloatMode;
    } else if (namedFloatMode != artifactFloatMode && getenv("GPU_USL_LOG")) {
      fprintf(stderr, "GPU: USL artifact folded in %s float mode, compiled in %s as the environment names\n",
              uslFloatModeName(artifactFloatMode), uslFloatModeName(namedFloatMode));
    }
  }

compile:
  /* unrelaxed USL must not inherit a native compiler's implicit fast math. */

  sourceCompileFlags = GPU_SHADER_SOURCE_COMPILE_STRICT_IEEE;

  if ((compileOptions.flags & USL_COMPILE_OPTION_FLAG_RELAXED_FP) != 0u
      && (compileOptions.flags & (USL_COMPILE_OPTION_FLAG_STRICT_IEEE
                                  | USL_COMPILE_OPTION_FLAG_METAL_STRICT_IEEE)) == 0u) {
    sourceCompileFlags = GPU_SHADER_SOURCE_COMPILE_RELAXED_FP;
  }

  encoding   = target.backend == USL_BACKEND_SPIRV
               || target.backend == USL_BACKEND_DXIL
                 ? USL_RUNTIME_EMBEDDED_BLOB_ENCODING_BINARY
                 : USL_RUNTIME_EMBEDDED_BLOB_ENCODING_TEXT;

  memset(&compileInput, 0, sizeof(compileInput));
  compileInput.abi_version   = US_COMPILE_INPUT_VERSION;
  compileInput.artifact      = bytecodeData;
  compileInput.artifact_size = (size_t)bytecodeSize;
  compileInput.target        = &target;
  compileInput.options       = &compileOptions;

  /* dxil: the first entry, as its bootstrap; the others compile from the
   * source the library keeps */
entries:
  if (tile) {
    compileInput.entry_point_names = tile->entries;
    compileInput.entry_point_count = target.backend == USL_BACKEND_DXIL ? 1u : tile->entryCount;
  } else if (target.backend == USL_BACKEND_DXIL) {
    if (!reflected
        && us_reflect(bytecodeData,
                      (size_t)bytecodeSize,
                      &bootstrapReflection) != USLOk) {
      rc = GPU_ERROR_BACKEND_FAILURE;
      goto cleanup;
    }

    reflected      = true;
    bootstrapEntry = NULL;

    for (bootstrapIndex = 0u;
         bootstrapIndex < bootstrapReflection.runtime.entry_point_count;
         bootstrapIndex++) {
      entry = &bootstrapReflection.runtime.entry_points[bootstrapIndex];

      if (shaderEntrySetHas(&refused, bootstrapIndex))
        continue;

      if (entry->stage == USL_RUNTIME_STAGE_VERTEX
          || entry->stage == USL_RUNTIME_STAGE_FRAGMENT
          || entry->stage == USL_RUNTIME_STAGE_COMPUTE
          || (entry->stage >= USL_RUNTIME_STAGE_RAY_GENERATION
              && entry->stage <= USL_RUNTIME_STAGE_CALLABLE)
          || entry->stage == USL_RUNTIME_STAGE_NODE) {
        bootstrapEntry = entry->name;
        break;
      }
    }

    if (!bootstrapEntry) {
      rc = GPU_ERROR_UNSUPPORTED;
      goto cleanup;
    }

    compileInput.entry_point_names = &bootstrapEntry;
    compileInput.entry_point_count = 1u;
  }

  if (disableDiskCache) {
    compileInput.flags |= US_COMPILE_INPUT_FLAG_DISABLE_DISK_CACHE;
  }

  compileResult = us_compile(&compileInput, &compileOutput);

  /* a module the target can't run whole: the entries it can, by name; a
   * failure after that is the backend's */
  if (compileResult != USLOk && !tile && target.backend != USL_BACKEND_DXIL && !compileInput.entry_point_count
      && !(targetSupported = us_supports_target(bytecodeData, (size_t)bytecodeSize, &target))
      && uslRunnableEntries(bytecodeData, (size_t)bytecodeSize, &target, &bootstrapReflection, &reflected,
                            &runnable, &refused, &entryCount) == GPU_OK
      && (refusedAny = entrySetAnyWords(&refused, entryWords = entrySetWordsFor(entryCount)))) {
    us_free_compile_output(&compileOutput);
    memset(&compileOutput, 0, sizeof(compileOutput));
    compileInput.entry_point_names = runnable.items;
    compileInput.entry_point_count = runnable.count;
    compileResult                  = us_compile(&compileInput, &compileOutput);
    targetSupported                = true;
  }

  /* GPU_TEXEL_READS_FAIL=1 (tests): the texel attempt finds nothing, as a runtime-only USL does with an artifact
   * packed without the atom */
  if (texelReads && compileResult == USLOk && getenv("GPU_TEXEL_READS_FAIL")
      && getenv("GPU_TEXEL_READS_FAIL")[0] == '1') {
    us_free_compile_output(&compileOutput);
    memset(&compileOutput, 0, sizeof(compileOutput));
    compileResult = USLError;
  }

  if (compileResult != USLOk
      || compileOutput.backend != target.backend
      || compileOutput.encoding != encoding
      || !compileOutput.backend_data
      || compileOutput.backend_size == 0) {
    /* a texel attempt's failure needs no classifying: the plain compile follows */

    if (texelReads) {
      rc = GPU_ERROR_BACKEND_FAILURE;
      goto cleanup;
    }

    /* us_compile validates successful outputs; decode again only to classify
     * a failure (a tile variant's). dxil already passed its check above. */

    if (tile)
      targetSupported = us_supports_target(bytecodeData,
                                           (size_t)bytecodeSize,
                                           &target);
    rc = targetSupported
           ? GPU_ERROR_BACKEND_FAILURE
           : GPU_ERROR_UNSUPPORTED;
    uslLibraryFailed(device, api, bytecodeData, (size_t)bytecodeSize, &target, compileResult, rc);
    goto cleanup;
  }

  if (getenv("GPU_USL_LOG")) {
    payloadSource =
      (compileOutput.flags & US_COMPILE_OUTPUT_FLAG_EMBEDDED_BLOB) != 0u
        ? "embedded"
        : (compileOutput.flags & US_COMPILE_OUTPUT_FLAG_DISK_CACHE) != 0u
            ? "disk-cache"
            : "generated";

    switch ((uint32_t)target.backend) {
      case USL_BACKEND_METAL:
        payloadBackend = "Metal";
        break;
      case USL_BACKEND_SPIRV:
        payloadBackend = "SPIR-V";
        break;
      case USL_BACKEND_HLSL:
        payloadBackend = "HLSL";
        break;
      case USL_BACKEND_WGSL:
        payloadBackend = "WGSL";
        break;
      case USL_BACKEND_PTX:
        payloadBackend = "PTX";
        break;
      case USL_BACKEND_DXIL:
        payloadBackend = "DXIL";
        break;
      default:
        payloadBackend = "unknown";
        break;
    }

    payloadEncoding = compileOutput.encoding ==
                        USL_RUNTIME_EMBEDDED_BLOB_ENCODING_BINARY
                          ? "binary"
                          : "text";
    fprintf(stderr,
            "GPU: USL %s %s %s payload " "(profile=%06x, %zu bytes, %016llx)\n",
            payloadSource,
            payloadBackend,
            payloadEncoding,
            (unsigned)target.profile,
            compileOutput.backend_size,
            (unsigned long long)compileOutput.backend_hash);
  }

  /* named entries' compile (dxil's bootstrap, a tile variant, the entries a
   * target can run): their targets */
  if ((tile || (refusedAny && target.backend != USL_BACKEND_DXIL)
         ? compileOutput.reflection.entry_target_count != compileInput.entry_point_count
         : target.backend == USL_BACKEND_DXIL ? compileOutput.reflection.entry_target_count != 1u
                                              : !compileOutput.reflection.target_info_valid)) {
    rc = GPU_ERROR_BACKEND_FAILURE;
    goto cleanup;
  }

  /* entries the device can't run for a feature (shaderEntriesUnsupported):
   * refused as the target's are, and compiled again without them so none of
   * their code reaches the driver; dxil again only when its bootstrap is one.
   * a tile variant's entries passed at their pipeline */
  if (!tile) {
    /* the sets as wide as the module's entries, the compile's reflection holding all of them */
    if (entryCount == UINT32_MAX) {
      entryCount = compileOutput.reflection.runtime.entry_point_count;
      entryWords = entrySetWordsFor(entryCount);

      if (!entrySetInitWords(&refused, entryWords)) {
        rc = GPU_ERROR_OUT_OF_MEMORY;
        goto cleanup;
      }
    }

    if (entryCount != compileOutput.reflection.runtime.entry_point_count) {
      rc = GPU_ERROR_BACKEND_FAILURE;
      goto cleanup;
    }

    /* made once, emptied for each compile */
    if (!unsupported.words && !entrySetInitWords(&unsupported, entryWords)) {
      rc = GPU_ERROR_OUT_OF_MEMORY;
      goto cleanup;
    }

    if (unsupported.words)
      memset(unsupported.words, 0, (size_t)entryWords * sizeof(uint64_t));

    if (!shaderEntriesUnsupported(device, &compileOutput.reflection.runtime, &refused, &unsupported)) {
      rc = GPU_ERROR_UNSUPPORTED;
      goto cleanup;
    }

    if (entrySetAnyWords(&unsupported, entryWords)) {
      if (refused.words) {
        for (entryIndex = 0u; entryIndex < entryWords; entryIndex++)
          refused.words[entryIndex] |= unsupported.words[entryIndex];
      } else {
        refused.word |= unsupported.word;
      }

      refusedAny = true;

      if (!reflected
          && us_reflect(bytecodeData, (size_t)bytecodeSize, &bootstrapReflection) != USLOk) {
        rc = GPU_ERROR_BACKEND_FAILURE;
        goto cleanup;
      }

      reflected = true;

      if (getenv("GPU_USL_LOG")) {
        fputs("GPU: USL entries the device can't run, refused at their pipelines:", stderr);
        for (entryIndex = 0u, first = true; entryIndex < bootstrapReflection.runtime.entry_point_count; entryIndex++) {
          if (shaderEntrySetHas(&unsupported, entryIndex)) {
            fprintf(stderr, "%s %s", first ? "" : ",", bootstrapReflection.runtime.entry_points[entryIndex].name);
            first = false;
          }
        }
        fputc('\n', stderr);
      }

      if (target.backend != USL_BACKEND_DXIL || shaderEntrySetHas(&unsupported, bootstrapIndex)) {
        if (!shaderEntryNamesReserve(&runnable, bootstrapReflection.runtime.entry_point_count)) {
          rc = GPU_ERROR_OUT_OF_MEMORY;
          goto cleanup;
        }

        for (entryIndex = 0u; entryIndex < bootstrapReflection.runtime.entry_point_count; entryIndex++) {
          if (!shaderEntrySetHas(&refused, entryIndex))
            runnable.items[runnable.count++] = bootstrapReflection.runtime.entry_points[entryIndex].name;
        }

        if (!runnable.count) {
          rc = GPU_ERROR_UNSUPPORTED;
          goto cleanup;
        }

        us_free_compile_output(&compileOutput);
        memset(&compileOutput, 0, sizeof(compileOutput));
        compileInput.entry_point_names = runnable.items;
        compileInput.entry_point_count = runnable.count;
        targetSupported                = true;
        goto entries;
      }
    }
  }

  /* a device that computes with halves but has no group operation on them: a library that has one holds its halves
   * in 32 bits */
  if (target.backend == USL_BACKEND_SPIRV && device->uslNoSubgroupHalves
      && spirvSubgroupHalves(compileOutput.backend_data, compileOutput.backend_size)) {
    if (!uslTargetWithoutHalves(&target, targetAtoms)) {
      rc = GPU_ERROR_UNSUPPORTED;
      goto cleanup;
    }

    if (getenv("GPU_USL_LOG"))
      fputs("GPU: USL halves held in 32 bits, the device's group operations take none\n", stderr);

    us_free_compile_output(&compileOutput);
    memset(&compileOutput, 0, sizeof(compileOutput));
    goto entries;
  }

  if (target.backend == USL_BACKEND_SPIRV) {
    rc = deviceApi(device) && deviceApi(device)->backend == GPU_BACKEND_VULKAN
           ? createShaderLibraryFromBackendBinary(device,
                                                  compileOutput.backend_data,
                                                  compileOutput.backend_size,
                                                  0u,
                                                  compileOutput.backend_hash,
                                                  outLibrary)
           : GPU_ERROR_INVALID_ARGUMENT;
  } else if (target.backend == USL_BACKEND_DXIL) {
    rc = createShaderLibraryFromBackendBinary(device,
                                              compileOutput.backend_data,
                                              compileOutput.backend_size,
                                              0u,
                                              compileOutput.backend_hash,
                                              outLibrary);
  } else if (target.backend == USL_BACKEND_METAL
             || target.backend == USL_BACKEND_HLSL
             || target.backend == USL_BACKEND_WGSL
             || target.backend == USL_BACKEND_PTX) {
    rc = createShaderLibraryFromBackendText(device,
                                            compileOutput.backend_data,
                                            compileOutput.backend_size,
                                            0u,
                                            sourceCompileFlags,
                                            compileOutput.backend_hash,
                                            outLibrary);
  } else {
    rc = GPU_ERROR_UNSUPPORTED;
  }

  if (rc == GPU_OK && outLibrary && *outLibrary) {
    /* the library keeps the refused set (a tile variant's is empty) */
    (*outLibrary)->_refused    = refused;
    (*outLibrary)->_entryWords = entryCount != UINT32_MAX ? entryWords : 0u;
    refused.words              = NULL;

    if (!setShaderLibraryMetadata(*outLibrary,
                                  &compileOutput.reflection)) {
      GPUDestroyShaderLibrary(*outLibrary);
      *outLibrary = NULL;
      rc          = GPU_ERROR_BACKEND_FAILURE;
    } else if ((target.backend == USL_BACKEND_HLSL
                || target.backend == USL_BACKEND_DXIL
                /* constants: CUDA has none set in a pipeline, so a kernel is compiled again with them */
                || (target.backend == USL_BACKEND_PTX && (*outLibrary)->_constantCount > 0u)
                /* texel reads: kept for the plain variant a layout without views asks for */
                || (texelReads && shaderLibraryTexelReads(*outLibrary))
                /* tensor maps: for the same kernels in clusters */
                || (device->uslCluster > 0u
                    && uslTextHas(compileOutput.backend_data, compileOutput.backend_size, USL_TENSOR_MAPS_PREFIX))
                /* tile kernels: for their other tiles */
                || tileGroup != UINT32_MAX)
               && !setShaderUSLSource(*outLibrary,
                                      bytecodeData,
                                      bytecodeSize,
                                      &target,
                                      &compileOptions,
                                      moduleGroups,
                                      tileGroup,
                                      disableDiskCache)) {
      GPUDestroyShaderLibrary(*outLibrary);
      *outLibrary = NULL;
      rc          = GPU_ERROR_OUT_OF_MEMORY;
    }
  }

cleanup:
  shaderEntrySetFree(&refused);
  shaderEntrySetFree(&unsupported);
  shaderEntryNamesFree(&runnable);
  us_free_reflection(&bootstrapReflection);
  us_free_compile_output(&compileOutput);

  return rc;
}

GPU_HIDE
GPUResult
compileShaderLibraryEntry(const GPUShaderLibrary     *library,
                          const char                 *entryPoint,
                          const GPUPipelineConstants *constants,
                          GPUShaderSourceBlob        *outSource) {
  if (!entryPoint || entryPoint[0] == '\0') {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  return compileShaderLibraryEntries(library,
                                     &entryPoint,
                                     1u,
                                     constants,
                                     NULL,
                                     outSource);
}

GPU_HIDE
GPUResult
compileShaderLibraryClusters(const GPUShaderLibrary     *library,
                             const char                 *entryPoint,
                             const GPUPipelineConstants *constants,
                             GPUShaderSourceBlob        *outSource) {
  USLCapabilityAtomDesc  atoms[GPU_USL_TARGET_ATOMS];
  USLTargetSpec          target;
  const ShaderUSLSource *source;
  GPUResult              result;
  char                   atom[USL_CAPABILITY_ATOM_TEXT_MAX];

  if (!library || !entryPoint || !outSource)
    return GPU_ERROR_INVALID_ARGUMENT;

  memset(outSource, 0, sizeof(*outSource));

  if (!(source = library->_uslSource) || source->target.backend != USL_BACKEND_PTX || !library->_device->uslCluster)
    return GPU_ERROR_UNSUPPORTED;

  target = source->target;
  snprintf(atom, sizeof(atom), "cluster_%u", (unsigned)library->_device->uslCluster);

  if ((result = uslTargetWithAtom(&target, atoms, atom)) != GPU_OK
      || (result = compileShaderLibraryEntries(library, &entryPoint, 1u, constants, &target, outSource)) != GPU_OK)
    return result;

  /* tiles that all differ along x compile as they do without clusters */
  if (!uslTextHas(outSource->data, (size_t)outSource->size, USL_CLUSTER_DIRECTIVE))
    freeShaderSourceBlob(outSource);

  return GPU_OK;
}

GPU_HIDE
GPUResult
compileShaderLibraryEntrySet(const GPUShaderLibrary  *library,
                             const GPUShaderEntrySet *entries,
                             GPUShaderSourceBlob     *outSource) {
  const char                   *inlineNames[16];
  const char                  **names;
  const ShaderEntryInfoList    *list;
  GPUResult                     rc;
  uint32_t                      count;
  uint32_t                      i;

  if (!library || !entries || !outSource) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  list = library->_entryInfo;

  if (!list || list->count == 0u) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  for (i = count = 0u; i < list->count; i++)
    count += shaderEntrySetHas(entries, i);

  if (count == 0u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (count <= GPU_ARRAY_LEN(inlineNames))
    names = inlineNames;
  else if (!(names = (const char **)malloc((size_t)count * sizeof(*names))))
    return GPU_ERROR_OUT_OF_MEMORY;

  for (i = count = 0u; i < list->count; i++) {
    if (shaderEntrySetHas(entries, i))
      names[count++] = list->entries[i].name;
  }

  rc = compileShaderLibraryEntries(library, names, count, NULL, NULL, outSource);

  if (names != inlineNames)
    free((void *)names);

  return rc;
}

GPU_HIDE
void
freeShaderSourceBlob(GPUShaderSourceBlob *source) {
  if (!source) {
    return;
  }

  free(source->data);
  memset(source, 0, sizeof(*source));
}

GPU_HIDE
uint32_t
shaderEntryIndex(const GPUShaderLibrary *library, const char *entryPoint) {
  const ShaderEntryInfoList    *list;
  const ShaderEntryInfo        *entry;

  list  = library ? library->_entryInfo : NULL;
  entry = findShaderEntry(library, entryPoint);

  return list && entry ? (uint32_t)(entry - list->entries) : UINT32_MAX;
}

GPU_HIDE
bool
shaderEntrySetInit(const GPUShaderLibrary *library, GPUShaderEntrySet *set) {
  return entrySetInitWords(set, shaderEntryWords(library));
}

GPU_HIDE
void
shaderEntrySetFree(GPUShaderEntrySet *set) {
  if (!set)
    return;

  free(set->words);
  set->words = NULL;
  set->word  = 0u;
}

GPU_HIDE
bool
shaderEntryPick(const GPUShaderLibrary *library, const char *entryPoint, GPUShaderEntrySet *set) {
  uint32_t index;

  if (!set || (index = shaderEntryIndex(library, entryPoint)) == UINT32_MAX || (!set->words && index >= 64u))
    return false;

  shaderEntrySetAdd(set, index);

  return true;
}

GPU_HIDE
GPUResult
shaderEntrySetOf(const GPUShaderLibrary *library,
                 const char *const      *names,
                 uint32_t                count,
                 GPUShaderEntrySet      *outSet) {
  bool picked;
  uint32_t i;

  if (!shaderEntrySetInit(library, outSet))
    return GPU_ERROR_OUT_OF_MEMORY;

  for (i = 0u, picked = false; names && i < count; i++)
    picked |= shaderEntryPick(library, names[i], outSet);

  if (!picked) {
    shaderEntrySetFree(outSet);
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  return GPU_OK;
}

/* a set's word, none past a one-word set's */
static inline uint64_t
shaderEntrySetWord(const GPUShaderEntrySet *set, uint32_t word) {
  return set->words ? set->words[word] : word == 0u ? set->word : 0u;
}

GPU_HIDE
bool
shaderEntrySetAny(const GPUShaderLibrary *library, const GPUShaderEntrySet *set) {
  uint32_t words;
  uint32_t i;

  if (!set)
    return false;

  if (!set->words)
    return set->word != 0u;

  for (i = 0u, words = shaderEntryWords(library); i < words; i++) {
    if (set->words[i])
      return true;
  }

  return false;
}

GPU_HIDE
bool
shaderEntrySetMeets(const GPUShaderLibrary  *library,
                    const GPUShaderEntrySet *set,
                    const GPUShaderEntrySet *entries) {
  uint32_t words;
  uint32_t i;

  if (!set)
    return false;

  if (!entries)
    return shaderEntrySetAny(library, set);

  if (!set->words || !entries->words)
    return (shaderEntrySetWord(set, 0u) & shaderEntrySetWord(entries, 0u)) != 0u;

  for (i = 0u, words = shaderEntryWords(library); i < words; i++) {
    if (set->words[i] & entries->words[i])
      return true;
  }

  return false;
}

GPU_HIDE
uint32_t
shaderWGSLStaticGroups(const GPUShaderLibrary  *library,
                       const GPUShaderEntrySet *entries) {
  const GPUShaderStaticSamplerInfo *samplers;
  uint32_t                          samplerCount;
  uint32_t                          groupMask;

  samplers  = getShaderLibraryStaticSamplers(library, &samplerCount);
  groupMask = 0u;

  for (uint32_t i = 0u; samplers && i < samplerCount; i++) {
    if (!shaderEntrySetMeets(library, &samplers[i].entries, entries)) {
      continue;
    }

    if (samplers[i].wgslGroup == UINT32_MAX
        || samplers[i].wgslBinding == UINT32_MAX) {
      continue;
    }

    if (samplers[i].wgslGroup >= GPU_ENCODER_MAX_BIND_GROUPS) {
      return UINT32_MAX;
    }

    groupMask |= 1u << samplers[i].wgslGroup;
  }

  return groupMask;
}

GPU_HIDE
int
getShaderLibraryWorkgroupSize(const GPUShaderLibrary *library,
                              const char             *entryPoint,
                              GPUShaderStageFlags     stage,
                              uint32_t                outSize[3]) {
  const ShaderEntryInfo    *entry;

  if (outSize) {
    outSize[0] = 1u;
    outSize[1] = 1u;
    outSize[2] = 1u;
  }

  if (!outSize) {
    return 0;
  }

  entry = findShaderEntry(library, entryPoint);

  if (!entry || entry->stage != stage
      || (stage == GPU_SHADER_STAGE_COMPUTE_BIT
          && entry->runtimeStage != USL_RUNTIME_STAGE_COMPUTE)) {
    return 0;
  }

  outSize[0] = entry->workgroupSize[0];
  outSize[1] = entry->workgroupSize[1];
  outSize[2] = entry->workgroupSize[2];

  return 1;
}

GPU_HIDE
int
getShaderLibraryComputeWorkgroupSize(const GPUShaderLibrary *library,
                                     const char             *entryPoint,
                                     uint32_t                outSize[3]) {
  return getShaderLibraryWorkgroupSize(library,
                                       entryPoint,
                                       GPU_SHADER_STAGE_COMPUTE_BIT,
                                       outSize);
}

GPU_HIDE
void
getShaderLibraryComputeProperties(const GPUShaderLibrary       *library,
                                  const char                   *entryPoint,
                                  GPUComputePipelineProperties *outProperties) {
  const ShaderEntryInfo *entry;

  memset(outProperties, 0, sizeof(*outProperties));

  if (getShaderLibraryComputeWorkgroupSize(library, entryPoint, outProperties->workgroupSize)) {
    entry                      = findShaderEntry(library, entryPoint);
    outProperties->tileRows    = entry->tileRows;
    outProperties->tileColumns = entry->tileColumns;
  }
}

GPU_HIDE
int
getShaderLibraryPTXEntry(const GPUShaderLibrary *library,
                         const char             *entryPoint,
                         GPUShaderPTXEntryView  *outEntry) {
  const ShaderEntryInfoList    *entries;
  const ShaderEntryInfo        *entry;
  const GPUShaderPTXEntryInfo  *ptxEntry;
  ptrdiff_t                     entryIndex;

  if (outEntry) {
    memset(outEntry, 0, sizeof(*outEntry));
  }

  entries = library ? library->_entryInfo : NULL;
  entry   = findShaderEntry(library, entryPoint);

  if (!entries || !entry || !outEntry || !library->_ptxInfo
      || library->_ptxInfo->entryCount != entries->count) {
    return 0;
  }

  entryIndex = entry - entries->entries;

  if (entryIndex < 0 || (uint32_t)entryIndex >= entries->count) {
    return 0;
  }

  ptxEntry = &library->_ptxInfo->entries[entryIndex];

  if (ptxEntry->paramStart > library->_ptxInfo->paramCount
      || ptxEntry->paramCount >
        library->_ptxInfo->paramCount - ptxEntry->paramStart) {
    return 0;
  }

  outEntry->params        = ptxEntry->paramCount > 0u
                       ? library->_ptxInfo->params + ptxEntry->paramStart
                       : NULL;
  outEntry->paramCount    = ptxEntry->paramCount;
  outEntry->paramDataSize = ptxEntry->paramDataSize;

  return 1;
}

GPU_HIDE
int
getShaderLibraryMeshOutputInfo(const GPUShaderLibrary *library,
                               const char             *entryPoint,
                               uint32_t               *outTopology,
                               uint32_t               *outMaxVertices,
                               uint32_t               *outMaxPrimitives) {
  const ShaderEntryInfo    *entry;

  if (outTopology) {
    *outTopology = USL_RUNTIME_MESH_TOPOLOGY_UNKNOWN;
  }

  if (outMaxVertices) {
    *outMaxVertices = 0u;
  }

  if (outMaxPrimitives) {
    *outMaxPrimitives = 0u;
  }

  if (!outTopology || !outMaxVertices || !outMaxPrimitives) {
    return 0;
  }

  entry = findShaderEntry(library, entryPoint);

  if (!entry || entry->stage != GPU_SHADER_STAGE_MESH_BIT) {
    return 0;
  }

  *outTopology      = entry->meshTopology;
  *outMaxVertices   = entry->meshMaxVertices;
  *outMaxPrimitives = entry->meshMaxPrimitives;

  return 1;
}

GPU_HIDE
int
getShaderLibraryEntryStage(const GPUShaderLibrary *library,
                           const char             *entryPoint,
                           GPUShaderStageFlags    *outStage) {
  const ShaderEntryInfo    *entry;

  if (outStage) {
    *outStage = 0u;
  }

  if (!outStage) {
    return 0;
  }

  entry = findShaderEntry(library, entryPoint);

  if (!entry) {
    return 0;
  }

  *outStage = entry->stage;

  return 1;
}

GPU_HIDE
bool
shaderUsesImageblock(const GPUShaderLibrary *library, const char *entryPoint) {
  const ShaderEntryInfo *entry;

  entry = findShaderEntry(library, entryPoint);

  return entry && entry->usesImageblock;
}

GPU_HIDE
uint32_t
shaderFramebufferFetchMask(const GPUShaderLibrary *library,
                           const char             *entryPoint) {
  const ShaderEntryInfo *entry;

  entry = findShaderEntry(library, entryPoint);

  return entry ? entry->framebufferFetchMask : 0u;
}

GPU_HIDE
int
getShaderLibraryExecutionGraphEntry(const GPUShaderLibrary           *library,
                                    const char                       *entryPoint,
                                    GPUShaderExecutionGraphEntryInfo *outEntry) {
  if (outEntry) {
    memset(outEntry, 0, sizeof(*outEntry));
  }

  return outEntry && executionGraphEntryInfo(findShaderEntry(library, entryPoint),
                                             outEntry);
}

GPU_HIDE
uint32_t
getShaderLibraryExecutionGraphEntryCount(const GPUShaderLibrary *library) {
  const ShaderEntryInfoList    *list;

  list = library ? library->_entryInfo : NULL;

  return list ? list->nodeCount : 0u;
}

GPU_HIDE
int
getShaderLibraryExecutionGraphEntryAt(const GPUShaderLibrary           *library,
                                      uint32_t                          index,
                                      GPUShaderExecutionGraphEntryInfo *outEntry) {
  const ShaderEntryInfoList    *list;

  if (outEntry) {
    memset(outEntry, 0, sizeof(*outEntry));
  }

  list = library ? library->_entryInfo : NULL;

  if (!list || !outEntry || index >= list->nodeCount) {
    return 0;
  }

  return executionGraphEntryInfo(&list->entries[list->nodes[index]], outEntry);
}

GPU_HIDE
int
getShaderLibraryPayloadInfo(const GPUShaderLibrary *library,
                            const char             *entryPoint,
                            GPUShaderStageFlags     stage,
                            uint32_t               *outSizeBytes,
                            const char            **outType) {
  const ShaderEntryInfo    *entry;

  if (outSizeBytes) {
    *outSizeBytes = 0u;
  }

  if (outType) {
    *outType = NULL;
  }

  if (!outSizeBytes || !outType) {
    return 0;
  }

  entry = findShaderEntry(library, entryPoint);

  if (!entry || entry->stage != stage) {
    return 0;
  }

  *outSizeBytes = entry->payloadSizeBytes;
  *outType      = entry->payloadType;

  return 1;
}

GPU_HIDE
int
getShaderLibraryRayInterfaceInfo(const GPUShaderLibrary *library,
                                 const char             *entryPoint,
                                 GPUShaderStageFlags     stage,
                                 uint32_t               *outPayloadSizeBytes,
                                 uint32_t               *outHitAttributeSizeBytes,
                                 uint32_t               *outCallableDataSizeBytes) {
  const ShaderEntryInfo    *entry;

  if (outPayloadSizeBytes) {
    *outPayloadSizeBytes = 0u;
  }

  if (outHitAttributeSizeBytes) {
    *outHitAttributeSizeBytes = 0u;
  }

  if (outCallableDataSizeBytes) {
    *outCallableDataSizeBytes = 0u;
  }

  if (!outPayloadSizeBytes || !outHitAttributeSizeBytes
      || !outCallableDataSizeBytes) {
    return 0;
  }

  entry = findShaderEntry(library, entryPoint);

  if (!entry || entry->stage != stage) {
    return 0;
  }

  *outPayloadSizeBytes      = entry->rayPayloadSizeBytes;
  *outHitAttributeSizeBytes = entry->hitAttributeSizeBytes;
  *outCallableDataSizeBytes = entry->callableDataSizeBytes;

  return 1;
}

GPU_HIDE
int
shaderLibraryHasEntryResourceInfo(const GPUShaderLibrary *library) {
  return library && library->_entryInfo;
}

GPU_HIDE
const GPUShaderReflection*
shaderReflectionView(const GPUShaderLibrary *library) {
  return library ? &library->_reflection : NULL;
}

GPU_HIDE
bool
shaderEntryImageblock(const GPUShaderLibrary *library,
                      const char             *entryPoint,
                      uint32_t               *outStride,
                      uint32_t               *outGroup,
                      uint32_t               *outBinding) {
  const ShaderEntryInfo *entry;

  if (!(entry = findShaderEntry(library, entryPoint)) || !entry->imageblockStride)
    return false;

  *outStride  = entry->imageblockStride;
  *outGroup   = entry->imageblockGroup;
  *outBinding = entry->imageblockBinding;
  return true;
}

GPU_HIDE
bool
shaderLibraryTileGroups(const GPUShaderLibrary *library, uint32_t *outModuleGroups, uint32_t *outTileGroup) {
  const ShaderUSLSource *source;

  if (!library || !(source = library->_uslSource) || source->tileGroup == UINT32_MAX)
    return false;

  *outModuleGroups = source->moduleGroups;
  *outTileGroup    = source->tileGroup;
  return true;
}

GPU_HIDE
ShaderUSLSource*
shaderLibraryTileSource(const GPUShaderLibrary *library) {
  const ShaderUSLSource *source;
  ShaderUSLSource       *copy;
  size_t                 atomBytes;

  if (!library || !(source = library->_uslSource))
    return NULL;

  atomBytes = (size_t)source->target.extra_atom_count * sizeof(source->atoms[0]);

  if (!(copy = malloc(sizeof(*copy) + atomBytes + source->artifactSize)))
    return NULL;

  memcpy(copy, source, sizeof(*copy) + atomBytes + source->artifactSize);
  copy->artifact = (uint8_t *)copy->atoms + atomBytes;

  if (atomBytes)
    copy->target.extra_atoms = copy->atoms;

  return copy;
}

GPU_HIDE
GPUResult
shaderTileCompile(GPUDevice              *device,
                  const ShaderUSLSource  *source,
                  const char             *entryPoint,
                  const char             *atom,
                  GPUShaderLibrary      **outLibrary) {
  ShaderTileCompile tile;

  if (!device || !source || !entryPoint || !atom || !outLibrary)
    return GPU_ERROR_INVALID_ARGUMENT;

  tile.source     = source;
  tile.entries    = &entryPoint;
  tile.entryCount = 1u;
  tile.atom       = atom;
  return createShaderLibraryFromUSLImpl(device, source->artifact, source->artifactSize,
                                        source->disableDiskCache, false, &tile, outLibrary);
}

GPU_HIDE
GPUResult
shaderLibraryTileCompile(GPUShaderLibrary  *library,
                         const char *const *entries,
                         uint32_t           entryCount,
                         const char        *atom,
                         GPUShaderLibrary **outLibrary) {
  const ShaderUSLSource *source;
  ShaderTileCompile      tile;

  if (!library || !(source = library->_uslSource) || !entries || !entryCount || !atom || !outLibrary)
    return GPU_ERROR_INVALID_ARGUMENT;

  tile.source     = source;
  tile.entries    = entries;
  tile.entryCount = entryCount;
  tile.atom       = atom;
  return createShaderLibraryFromUSLImpl(library->_device, source->artifact, source->artifactSize,
                                        source->disableDiskCache, false, &tile, outLibrary);
}

GPU_HIDE
uint32_t
shaderEntriesEmulations(const GPUShaderLibrary *library, const char *const *entries, uint32_t count) {
  const ShaderEntryInfo *entry;
  uint32_t               emulations, i;

  for (i = 0u, emulations = 0u; library && library->_entryInfo && entries && i < count; i++) {
    if (entries[i] && (entry = findShaderEntry(library, entries[i])))
      emulations |= entry->emulations;
  }

  return emulations;
}

GPU_HIDE
int
shaderEntryView(const GPUShaderLibrary *library,
                const char             *entryPoint,
                GPUShaderStageFlags    *outStage,
                GPUShaderReflection    *outReflection,
                uint32_t               *outExecutionFlags) {
  const GPUShaderResourceReflection *resources;
  const ShaderEntryInfo             *entry;

  if (!library || !entryPoint || !outStage || !library->_entryInfo) {
    return 0;
  }

  if (outReflection)
    memset(outReflection, 0, sizeof(*outReflection));
  if (outExecutionFlags)
    *outExecutionFlags = 0u;
  *outStage = 0u;
  resources = library->_entryResources;
  entry     = findShaderEntry(library, entryPoint);

  if (!entry) {
    return 0;
  }

  *outStage = entry->stage;
  if (outExecutionFlags)
    *outExecutionFlags = entry->executionFlags;

  if (outReflection) {
    outReflection->resourceCount = entry->resourceCount;
    outReflection->pResources    = entry->resourceCount > 0u
                                    ? resources + entry->resourceStart : NULL;
    outReflection->pushConstantSizeBytes = entry->pushConstantSizeBytes;
    outReflection->pushConstantStages    = entry->pushConstantSizeBytes > 0u
                                            ? entry->stage : 0u;
  }

  return 1;
}

GPU_HIDE
int
getShaderResourceBackendBinding(const GPUShaderLibrary            *library,
                                const GPUShaderResourceReflection *resource,
                                uint32_t                          *outBinding) {
  const ShaderResourceBindingInfoList    *list;
  const ShaderResourceBindingInfo        *entry;
  uint32_t                                i;

  if (!library || !resource || !outBinding) {
    return 0;
  }

  list = library->_resourceBindings;

  if (!list) {
    return 0;
  }

  for (i = 0; i < list->count; i++) {
    entry = &list->entries[i];

    if (entry->groupIndex == resource->groupIndex
        && entry->binding == resource->binding
        && entry->bindingType == resource->bindingType) {
      *outBinding = entry->backendBinding;
      return 1;
    }
  }

  return 0;
}

GPU_HIDE
bool
getShaderResourceStateWord(const GPUShaderLibrary            *library,
                           const GPUShaderResourceReflection *resource,
                           uint32_t                          *outWord) {
  const ShaderResourceBindingInfoList *list;
  uint32_t                             i;

  if (!library || !resource || !outWord || !(list = library->_resourceBindings))
    return false;

  for (i = 0u; i < list->count; i++) {
    if (list->entries[i].groupIndex == resource->groupIndex && list->entries[i].binding == resource->binding
        && list->entries[i].bindingType == GPU_BINDING_SAMPLER && list->entries[i].stateCount) {
      *outWord = list->entries[i].stateWord;
      return true;
    }
  }

  return false;
}

GPU_HIDE
bool
getShaderResourceSamplerState(const GPUShaderLibrary            *library,
                              const GPUShaderResourceReflection *resource,
                              const GPUShaderEntrySet           *entries) {
  const ShaderResourceBindingInfoList *list;
  uint32_t                             i;

  if (!library || !resource || resource->bindingType != GPU_BINDING_SAMPLER || !(list = library->_resourceBindings))
    return false;

  for (i = 0u; i < list->count; i++) {
    if (list->entries[i].groupIndex == resource->groupIndex && list->entries[i].binding == resource->binding
        && list->entries[i].bindingType == GPU_BINDING_SAMPLER)
      return list->entries[i].stateCount && shaderEntrySetMeets(library, &list->entries[i].samplerStates, entries);
  }

  return false;
}

GPU_HIDE
const GPUShaderStaticSamplerInfo*
getShaderLibraryStaticSamplers(const GPUShaderLibrary *library,
                               uint32_t               *outCount) {
  if (outCount) {
    *outCount = library && library->_staticSamplers
                  ? library->_staticSamplers->count
                  : 0u;
  }

  return library && library->_staticSamplers
           ? library->_staticSamplers->items
           : NULL;
}

GPU_HIDE
int
staticSamplerDescIsValid(const GPUStaticSamplerDesc *desc) {
  if (!desc) {
    return 0;
  }

  if (desc->minFilter > USL_RUNTIME_FILTER_LINEAR
      || desc->magFilter > USL_RUNTIME_FILTER_LINEAR
      || desc->mipFilter > USL_RUNTIME_FILTER_LINEAR) {
    return 0;
  }

  if (desc->addressMode > USL_RUNTIME_ADDRESS_CLAMP_TO_BORDER
      || desc->coordSpace > USL_RUNTIME_COORD_PIXEL
      || desc->compareFunc > USL_RUNTIME_COMPARE_ALWAYS
      || desc->hasCompare > 1u
      || desc->maxAnisotropy > 255u) {
    return 0;
  }

  return 1;
}

GPU_HIDE
int
staticSamplerToSamplerDesc(const GPUStaticSamplerDesc *source,
                           GPUSamplerDesc             *outDesc) {
  GPUAddressMode addressMode;

  if (!source || !outDesc || !staticSamplerDescIsValid(source)
      || source->coordSpace != USL_RUNTIME_COORD_NORMALIZED
      || source->maxAnisotropy > 16u) {
    return 0;
  }

  switch (source->addressMode) {
    case USL_RUNTIME_ADDRESS_REPEAT:
      addressMode = GPU_ADDRESS_MODE_REPEAT;
      break;
    case USL_RUNTIME_ADDRESS_MIRRORED_REPEAT:
      addressMode = GPU_ADDRESS_MODE_MIRRORED_REPEAT;
      break;
    case USL_RUNTIME_ADDRESS_CLAMP_TO_EDGE:
      addressMode = GPU_ADDRESS_MODE_CLAMP_TO_EDGE;
      break;
    default:
      return 0;
  }

  memset(outDesc, 0, sizeof(*outDesc));
  outDesc->minFilter     = source->minFilter == USL_RUNTIME_FILTER_LINEAR
                         ? GPU_FILTER_LINEAR
                         : GPU_FILTER_NEAREST;
  outDesc->magFilter     = source->magFilter == USL_RUNTIME_FILTER_LINEAR
                         ? GPU_FILTER_LINEAR
                         : GPU_FILTER_NEAREST;
  outDesc->mipFilter     = source->mipFilter == USL_RUNTIME_FILTER_LINEAR
                         ? GPU_MIP_FILTER_LINEAR
                         : GPU_MIP_FILTER_NEAREST;
  outDesc->addressU      = addressMode;
  outDesc->addressV      = addressMode;
  outDesc->addressW      = addressMode;
  outDesc->compare       = (GPUCompareOp)source->compareFunc;
  outDesc->maxAnisotropy = (uint8_t)source->maxAnisotropy;
  outDesc->compareEnable = source->hasCompare != 0u;

  return 1;
}

GPU_HIDE
GPUShaderFunction*
shaderFunction(GPUShaderLibrary *lib, const char *name) {
  GPUApi *api;

  if (!lib || !name || !(api = lib->_api) || !api->library.newFunction)
    return NULL;

  return api->library.newFunction(lib, name);
}

GPU_HIDE
void
destroyShaderFunction(GPUShaderLibrary  *library,
                      GPUShaderFunction *function) {
  GPUApi *api;

  if (!library || !function || !(api = library->_api)
      || !api->library.destroyFunction) {
    return;
  }

  api->library.destroyFunction(function);
}

GPU_EXPORT
GPUResult
GPUCreateShaderLibrary(GPUDevice                        *device,
                       const GPUShaderLibraryCreateInfo *info,
                       GPUShaderLibrary                **outLibrary) {
  if (!outLibrary) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outLibrary = NULL;

  if (!device || !info || !info->sourceData || info->sourceSize == 0u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
      && info->chain.sType != GPU_STRUCTURE_TYPE_SHADER_LIBRARY_CREATE_INFO) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.structSize != 0u
      && info->chain.structSize < sizeof(*info)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  if (info->chain.pNext) {
    return GPU_ERROR_UNSUPPORTED;
  }

  switch (info->sourceKind) {
    case GPU_SHADER_SOURCE_MSL_TEXT:
      return createShaderLibraryFromMSLText(device, info, outLibrary);
    case GPU_SHADER_SOURCE_WGSL_TEXT:
      return createShaderLibraryFromWGSLText(device, info, outLibrary);
    case GPU_SHADER_SOURCE_USL_BYTECODE:
      return createShaderLibraryFromUSLTexel(device, info->sourceData, info->sourceSize, info->disableDiskCache,
                                             outLibrary);
    case GPU_SHADER_SOURCE_USL_TEXT:
      return GPU_ERROR_INVALID_ARGUMENT;
    case GPU_SHADER_SOURCE_SPIRV_BINARY:
      return createShaderLibraryFromBinary(device, info, outLibrary);
    default:
      return GPU_ERROR_INVALID_ARGUMENT;
  }
}

GPU_EXPORT
GPUResult
GPUCreateShaderLibraryFromUSL(GPUDevice         *device,
                              const void        *artifactData,
                              uint64_t           artifactSize,
                              GPUShaderLibrary **outLibrary) {
  if (!outLibrary) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outLibrary = NULL;

  if (!device || !artifactData || artifactSize == 0u) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  return createShaderLibraryFromUSLTexel(device, artifactData, artifactSize, false, outLibrary);
}

/* texel reads' read-only arrays in the reflection: their binding layouts name the views */
GPU_HIDE
bool
shaderLibraryTexelReads(const GPUShaderLibrary *library) {
  uint32_t i;

  for (i = 0u; library && i < library->_reflection.resourceCount; i++) {
    if (library->_reflection.pResources[i].bindingType == GPU_BINDING_READ_ONLY_STORAGE_BUFFER
        && library->_reflection.pResources[i].buffer.texelView != GPU_FORMAT_UNDEFINED)
      return true;
  }

  return false;
}

GPU_HIDE
bool
shaderLibraryBytecode(const GPUShaderLibrary *library, const void **outData, uint64_t *outSize, bool *outNoDiskCache) {
  const ShaderUSLSource *source = library ? library->_uslSource : NULL;

  if (!source)
    return false;

  *outData        = source->artifact;
  *outSize        = source->artifactSize;
  *outNoDiskCache = source->disableDiskCache;
  return true;
}

GPU_HIDE
GPUResult
shaderLibraryCreatePlain(GPUDevice        *device,
                         const void       *bytecode,
                         uint64_t          bytecodeSize,
                         bool              disableDiskCache,
                         GPUShaderLibrary **outLibrary) {
  return createShaderLibraryFromUSLImpl(device, bytecode, bytecodeSize, disableDiskCache, false, NULL, outLibrary);
}

GPU_HIDE
GPUShaderLibrary *
shaderLibraryForLayout(GPUShaderLibrary *library, GPUPipelineLayout *layout) {
  const GPUShaderResourceReflection *resource;
  const GPUPipelineLayoutPriv       *pipeline;
  const GPUBindGroupLayoutPriv      *group;
  const ShaderUSLSource             *source;
  GPUShaderLibrary                  *plain;
  GPUShaderLibrary                  *expected;
  uint32_t                           i, j;
  bool                               named;

  if (!library || !layout || !(pipeline = layout->_priv) || !shaderLibraryTexelReads(library))
    return library;

  named = true;

  for (i = 0u; named && i < library->_reflection.resourceCount; i++) {
    resource = &library->_reflection.pResources[i];

    if (resource->bindingType != GPU_BINDING_READ_ONLY_STORAGE_BUFFER || resource->buffer.texelView == GPU_FORMAT_UNDEFINED)
      continue;

    group = resource->groupIndex < pipeline->bindGroupLayoutCount && pipeline->bindGroupLayouts[resource->groupIndex]
              ? pipeline->bindGroupLayouts[resource->groupIndex]->_priv
              : NULL;

    /* a binding the layout doesn't hold is another entry's; one it holds must name the same view */
    for (j = 0u; group && j < group->count; j++) {
      if (group->entries[j].binding == resource->binding)
        named = group->entries[j].bindingType == GPU_BINDING_READ_ONLY_STORAGE_BUFFER
                && group->entries[j].buffer.texelView == resource->buffer.texelView;
    }
  }

  if (named)
    return library;

  /* a layout made without the views: the module with buffer reads, made once */
#if defined(_MSC_VER) && !defined(__clang__)
  if ((plain = InterlockedCompareExchangePointer((PVOID volatile *)&library->_plain, NULL, NULL)))
    return plain;
#else
  if ((plain = __atomic_load_n(&library->_plain, __ATOMIC_ACQUIRE)))
    return plain;
#endif

  if (!(source = library->_uslSource)
      || createShaderLibraryFromUSLImpl(library->_device, source->artifact, source->artifactSize,
                                        source->disableDiskCache, false, NULL, &plain) != GPU_OK
      || !plain)
    return library;

  expected = NULL;
#if defined(_MSC_VER) && !defined(__clang__)
  if ((expected = InterlockedCompareExchangePointer((PVOID volatile *)&library->_plain, plain, NULL)) != NULL) {
#else
  if (!__atomic_compare_exchange_n(&library->_plain, &expected, plain, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
#endif
    GPUDestroyShaderLibrary(plain);
    return expected;
  }

  return plain;
}

GPU_EXPORT
GPUResult
GPUGetShaderReflection(const GPUShaderLibrary *library,
                       GPUShaderReflection    *outReflection) {
  if (!library || !outReflection) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  return copyShaderReflection(&library->_reflection, outReflection);
}

GPU_EXPORT
void
GPUFreeShaderReflection(GPUShaderReflection *reflection) {
  clearShaderReflection(reflection);
}

GPU_EXPORT
void
GPUDestroyShaderLibrary(GPUShaderLibrary *library) {
  GPUApi *api;

  if (!library)
    return;

  /* background compiles read it */
  compilePoolDrain(library->_device);

  if (library->_plain) {
    GPUDestroyShaderLibrary(library->_plain);
    library->_plain = NULL;
  }

  shaderLibraryReleaseLayout(library);
  clearShaderUSLSource(library);
  clearShaderMetadata(library);
  shaderEntrySetFree(&library->_refused);

  if (!(api = library->_api)) {
    free(library);
    return;
  }

  if (api->library.destroyLibrary) {
    api->library.destroyLibrary(library);
  } else {
    free(library);
  }
}
