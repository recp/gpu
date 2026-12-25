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

#ifndef gpu_library_internal_h
#define gpu_library_internal_h

#include "../common.h"

typedef struct USLRuntimeSpecConstant USLRuntimeSpecConstant;

enum {
  GPUShaderEntryExecutionTileBit = 1u << 0
};

/* a set of a library's entries: entry i at bit i % 64 of word i / 64, as us_entries_support_target_words answers.
 * a library of at most 64 entries keeps a set in one word in place, with no allocation; a larger one in
 * shaderEntryWords' words, the library's for its own sets, the caller's for one it makes (shaderEntrySetInit) */
typedef struct GPUShaderEntrySet {
  uint64_t *words; /* NULL: the set is `word` */
  uint64_t  word;
} GPUShaderEntrySet;

/* entry below the library's count; a one-word set holds none past 64 */
static inline bool
shaderEntrySetHas(const GPUShaderEntrySet *set, uint32_t entry) {
  return set->words ? (set->words[entry / 64u] >> (entry % 64u)) & 1u : entry < 64u && ((set->word >> entry) & 1u);
}

static inline void
shaderEntrySetAdd(GPUShaderEntrySet *set, uint32_t entry) {
  if (set->words)
    set->words[entry / 64u] |= UINT64_C(1) << (entry % 64u);
  else if (entry < 64u)
    set->word |= UINT64_C(1) << entry;
}

typedef struct GPUStaticSamplerDesc {
  uint32_t logicalIndex;
  uint32_t minFilter;
  uint32_t magFilter;
  uint32_t mipFilter;
  uint32_t addressMode;
  uint32_t coordSpace;
  uint32_t compareFunc;
  uint32_t hasCompare;
  uint32_t maxAnisotropy;
} GPUStaticSamplerDesc;

typedef struct GPUShaderStaticSamplerInfo {
  GPUShaderEntrySet    entries; /* the entries that use it */
  GPUStaticSamplerDesc desc;
  GPUShaderStageFlags  visibility;
  uint32_t             hlslIndex;
  uint32_t             spirvGroup;
  uint32_t             spirvBinding;
  uint32_t             wgslGroup;
  uint32_t             wgslBinding;
} GPUShaderStaticSamplerInfo;

typedef struct GPUShaderStaticSamplerInfoList {
  uint32_t                   count;
  GPUShaderStaticSamplerInfo items[];
} GPUShaderStaticSamplerInfoList;

typedef struct GPUShaderExecutionGraphEntryInfo {
  const char *entryPoint;
  const char *nodeName;
  uint32_t    nodeIndex;
  uint32_t    recordSizeBytes;
  uint32_t    nodeLaunch;
  bool        programEntry;
} GPUShaderExecutionGraphEntryInfo;

typedef struct GPUShaderSourceBlob {
  void    *data;
  uint64_t size;
} GPUShaderSourceBlob;

enum {
  GPU_SHADER_PTX_MAX_PARAM_COUNT = 512u,
  GPU_SHADER_PTX_MAX_PARAM_BYTES = 4096u
};

typedef enum GPUShaderPTXParamKind {
  GPUShaderPTXParamInvalid         = 0,
  GPUShaderPTXParamBuffer          = 1,
  GPUShaderPTXParamSurface         = 2,
  GPUShaderPTXParamTexture         = 3,
  GPUShaderPTXParamSampledTexture  = 4,
  GPUShaderPTXParamTextureMetadata = 5,
  GPUShaderPTXParamPushConstants   = 6 /* by value, after every other */
} GPUShaderPTXParamKind;

typedef enum GPUShaderPTXTextureMetadataFlags {
  GPUShaderPTXTextureMetadataNone               = 0,
  GPUShaderPTXTextureMetadataMipLevelCountBit   = 1u << 0,
  GPUShaderPTXTextureMetadataArrayLayerCountBit = 1u << 1,
  GPUShaderPTXTextureMetadataSampleCountBit     = 1u << 2
} GPUShaderPTXTextureMetadataFlags;

typedef struct GPUShaderPTXParamInfo {
  GPUBindingType        bindingType;
  GPUShaderPTXParamKind kind;
  uint32_t              groupIndex;
  uint32_t              binding;
  uint32_t              arrayIndex;
  uint32_t              samplerGroupIndex;
  uint32_t              samplerBinding;
  uint32_t              samplerArrayIndex;
  uint32_t              staticSamplerId;
  uint32_t              dataOffset;
  uint32_t              dataSize;
  uint32_t              metadataFlags;
} GPUShaderPTXParamInfo;

typedef struct GPUShaderPTXEntryInfo {
  uint32_t paramStart;
  uint32_t paramCount;
  uint32_t paramDataSize;
} GPUShaderPTXEntryInfo;

typedef struct GPUShaderPTXInfo {
  GPUShaderPTXEntryInfo *entries;
  GPUShaderPTXParamInfo *params;
  uint32_t               entryCount;
  uint32_t               paramCount;
} GPUShaderPTXInfo;

typedef struct GPUShaderPTXEntryView {
  const GPUShaderPTXParamInfo *params;
  uint32_t                     paramCount;
  uint32_t                     paramDataSize;
} GPUShaderPTXEntryView;

struct GPUShaderLibrary {
  GPUApi                         *_api;
  GPUDevice                      *_device;
  void                           *_priv;
  void                           *_metadata;
  void                           *_uslSource;
  GPUShaderStaticSamplerInfoList *_staticSamplers;
  GPUShaderPTXInfo               *_ptxInfo;
  void                           *_entryInfo;
  void                           *_entryResources;
  void                           *_resourceBindings;
  USLRuntimeSpecConstant         *_constants;
  GPUShaderReflection             _reflection;
  uint64_t                        _payloadHash; /* USL's, as GPU_USL_LOG printed it; 0 unknown */
  uint64_t                        _payloadSize; /* the backend code it was made from */
  uint64_t                        _uid;         /* the pipeline cache's key (api/uid_internal.h) */
  GPUShaderEntrySet               _refused;     /* entries the target or device can't run (shaderEntryRefused) */
  void                           *_shaderLayout; /* GPUCreateShaderLayout's, shared (descr/descriptor.c) */
  struct GPUShaderLibrary        *_plain;        /* texel reads: the module with buffer reads, for a layout without views */
  uint32_t                        _entryWords;  /* a set's words (shaderEntryWords); 0: one */
  uint32_t                        _constantCount;
  bool                            _constantIdsDense;
  bool                            _payloadBinary;
};

struct GPUShaderFunction {
  void *_priv;
};

/* the library a pipeline with this layout runs: itself, or, when its texel reads' views aren't in the layout, the
 * same module compiled with buffer reads (made once, owned by the library) */
GPU_HIDE
GPUShaderLibrary *
shaderLibraryForLayout(GPUShaderLibrary *library, GPUPipelineLayout *layout);

/* texel reads: whether the library reads any array through views; its USL bytecode (kept for texel reads); a
 * library compiled from that bytecode without the atom (the plain module a range views can't hold runs on) */
GPU_HIDE
bool
shaderLibraryTexelReads(const GPUShaderLibrary *library);

/* whether a device's shader target has a feature only USL can answer
 * (GPU_FEATURE_DEVICE_FENCE): the target its libraries compile for, made by
 * the same function. With no device, the adapter's backend's own target,
 * the one each device's starts from. GPU_FEATURE_SUBGROUPS, with no device:
 * whether every stage's can be one lane wide */
GPU_HIDE
bool
shaderTargetSupportsFeature(const GPUAdapter *adapter,
                            const GPUDevice  *device,
                            GPUFeature        feature);

GPU_HIDE
bool
shaderLibraryBytecode(const GPUShaderLibrary *library, const void **outData, uint64_t *outSize, bool *outNoDiskCache);

GPU_HIDE
GPUResult
shaderLibraryCreatePlain(GPUDevice        *device,
                         const void       *bytecode,
                         uint64_t          bytecodeSize,
                         bool              disableDiskCache,
                         GPUShaderLibrary **outLibrary);

/* the library's hold on its shared shader layout let go (its destroy) */
GPU_HIDE
void
shaderLibraryReleaseLayout(GPUShaderLibrary *library);

GPU_HIDE
GPUShaderFunction*
shaderFunction(GPUShaderLibrary *library, const char *name);

GPU_HIDE
void
destroyShaderFunction(GPUShaderLibrary  *library,
                      GPUShaderFunction *function);

GPU_HIDE
int
getShaderLibraryWorkgroupSize(const GPUShaderLibrary *library,
                              const char             *entryPoint,
                              GPUShaderStageFlags     stage,
                              uint32_t                outSize[3]);

GPU_HIDE
int
getShaderLibraryComputeWorkgroupSize(const GPUShaderLibrary *library,
                                     const char             *entryPoint,
                                     uint32_t                outSize[3]);

/* a compute entry's, for the library's target. another's: a group of one thread, without a tile */
GPU_HIDE
void
getShaderLibraryComputeProperties(const GPUShaderLibrary       *library,
                                  const char                   *entryPoint,
                                  GPUComputePipelineProperties *outProperties);

GPU_HIDE
int
getShaderLibraryPTXEntry(const GPUShaderLibrary *library,
                         const char             *entryPoint,
                         GPUShaderPTXEntryView  *outEntry);

GPU_HIDE
int
getShaderLibraryMeshOutputInfo(const GPUShaderLibrary *library,
                               const char             *entryPoint,
                               uint32_t               *outTopology,
                               uint32_t               *outMaxVertices,
                               uint32_t               *outMaxPrimitives);

GPU_HIDE
int
getShaderLibraryEntryStage(const GPUShaderLibrary *library,
                           const char             *entryPoint,
                           GPUShaderStageFlags    *outStage);

GPU_HIDE
bool
shaderUsesImageblock(const GPUShaderLibrary *library, const char *entryPoint);

/* emulated tile shading (api/tile.c): an entry's imageblock buffer, which the
 * library's reflection leaves out: a record's bytes, its group and backend
 * binding. false: the entry has none */
GPU_HIDE
bool
shaderEntryImageblock(const GPUShaderLibrary *library,
                      const char             *entryPoint,
                      uint32_t               *outStride,
                      uint32_t               *outGroup,
                      uint32_t               *outBinding);

/* the groups the module's resources take, and the imageblocks' group of the
 * library's own compile (16x16 tiles, one sample). false: no tile kernels or
 * fragments with an imageblock */
GPU_HIDE
bool
shaderLibraryTileGroups(const GPUShaderLibrary *library, uint32_t *outModuleGroups, uint32_t *outTileGroup);

struct ShaderUSLSource;

/* the artifact, target and options a library compiled from, a copy of its
 * own (free()) for tile kernels' other tiles; NULL: none kept */
GPU_HIDE
struct ShaderUSLSource*
shaderLibraryTileSource(const GPUShaderLibrary *library);

/* a tile kernel's library for another tile: the entry alone, compiled from
 * the source with that tile's imageblock atom */
GPU_HIDE
GPUResult
shaderTileCompile(GPUDevice                     *device,
                  const struct ShaderUSLSource  *source,
                  const char                    *entryPoint,
                  const char                    *atom,
                  GPUShaderLibrary             **outLibrary);

/* a render pipeline's library for its samples and imageblock group: its
 * entries alone, compiled from the library's source with that atom */
GPU_HIDE
GPUResult
shaderLibraryTileCompile(GPUShaderLibrary  *library,
                         const char *const *entries,
                         uint32_t           entryCount,
                         const char        *atom,
                         GPUShaderLibrary **outLibrary);

GPU_HIDE
uint32_t
shaderFramebufferFetchMask(const GPUShaderLibrary *library,
                           const char             *entryPoint);

GPU_HIDE
int
getShaderLibraryExecutionGraphEntry(const GPUShaderLibrary           *library,
                                    const char                       *entryPoint,
                                    GPUShaderExecutionGraphEntryInfo *outEntry);

GPU_HIDE
uint32_t
getShaderLibraryExecutionGraphEntryCount(const GPUShaderLibrary *library);

GPU_HIDE
int
getShaderLibraryExecutionGraphEntryAt(const GPUShaderLibrary           *library,
                                      uint32_t                          index,
                                      GPUShaderExecutionGraphEntryInfo *outEntry);

GPU_HIDE
int
getShaderLibraryPayloadInfo(const GPUShaderLibrary *library,
                            const char             *entryPoint,
                            GPUShaderStageFlags     stage,
                            uint32_t               *outSizeBytes,
                            const char            **outType);

GPU_HIDE
int
getShaderLibraryRayInterfaceInfo(const GPUShaderLibrary *library,
                                 const char             *entryPoint,
                                 GPUShaderStageFlags     stage,
                                 uint32_t               *outPayloadSizeBytes,
                                 uint32_t               *outHitAttributeSizeBytes,
                                 uint32_t               *outCallableDataSizeBytes);

GPU_HIDE
int
shaderLibraryHasEntryResourceInfo(const GPUShaderLibrary *library);

GPU_HIDE
const GPUShaderReflection*
shaderReflectionView(const GPUShaderLibrary *library);

/* what the library's `entries` (NULLs skipped) emulate together, as USL marked each for the
   device's target: GPU_EMULATION_* bits and SHADER_EMULATION_UNKNOWN (deviceCountEmulations) */
GPU_HIDE
uint32_t
shaderEntriesEmulations(const GPUShaderLibrary *library, const char *const *entries, uint32_t count);

/* reflection and execution outputs may be omitted for a cold entry-role check. */
GPU_HIDE
int
shaderEntryView(const GPUShaderLibrary *library,
                const char             *entryPoint,
                GPUShaderStageFlags    *outStage,
                GPUShaderReflection    *outReflection,
                uint32_t               *outExecutionFlags);

GPU_HIDE
int
getShaderResourceBackendBinding(const GPUShaderLibrary            *library,
                                const GPUShaderResourceReflection *resource,
                                uint32_t                          *outBinding);

/* a sampler resource whose state one of the entries in 'entries' reads (NULL:
   any): the bind group binds its group's states at backend binding
   USL_SAMPLER_STATE_BINDING_BASE (descr/descriptor.c) */
GPU_HIDE
bool
getShaderResourceSamplerState(const GPUShaderLibrary            *library,
                              const GPUShaderResourceReflection *resource,
                              const GPUShaderEntrySet           *entries);

/* such a sampler's (its first element's) word in its group's states, where
   the shaders read it; false if it has none */
GPU_HIDE
bool
getShaderResourceStateWord(const GPUShaderLibrary            *library,
                           const GPUShaderResourceReflection *resource,
                           uint32_t                          *outWord);

GPU_HIDE
const GPUShaderStaticSamplerInfo*
getShaderLibraryStaticSamplers(const GPUShaderLibrary *library,
                               uint32_t               *outCount);

/* the words of the library's entry sets */
static inline uint32_t
shaderEntryWords(const GPUShaderLibrary *library) {
  return library && library->_entryWords ? library->_entryWords : 1u;
}

/* the named entry's place in the library's entries, found by its name's hash; UINT32_MAX for none */
GPU_HIDE
uint32_t
shaderEntryIndex(const GPUShaderLibrary *library, const char *entryPoint);

/* an empty set as wide as the library's (words of its own past 64 entries); false out of memory. free it with
 * shaderEntrySetFree */
GPU_HIDE
bool
shaderEntrySetInit(const GPUShaderLibrary *library, GPUShaderEntrySet *set);

GPU_HIDE
void
shaderEntrySetFree(GPUShaderEntrySet *set);

/* the named entry added to the set; false when the library has no such entry */
GPU_HIDE
bool
shaderEntryPick(const GPUShaderLibrary *library, const char *entryPoint, GPUShaderEntrySet *set);

/* whether the set holds an entry */
GPU_HIDE
bool
shaderEntrySetAny(const GPUShaderLibrary *library, const GPUShaderEntrySet *set);

/* the set of a pipeline's entries by name (shaderEntrySetInit's), NULL names and others the library hasn't
 * skipped; INVALID_ARGUMENT when none is the library's, the set freed */
GPU_HIDE
GPUResult
shaderEntrySetOf(const GPUShaderLibrary *library,
                 const char *const      *names,
                 uint32_t                count,
                 GPUShaderEntrySet      *outSet);

/* whether the sets share an entry; `entries` NULL is every entry: whether `set` holds one */
GPU_HIDE
bool
shaderEntrySetMeets(const GPUShaderLibrary  *library,
                    const GPUShaderEntrySet *set,
                    const GPUShaderEntrySet *entries);

/* an entry the library's target can't run (a fragment in raster order where the device can't order fragments):
 * the library holds the others, and a pipeline naming it is refused, GPU_ERROR_UNSUPPORTED */
static inline bool
shaderEntryRefused(const GPUShaderLibrary *library, const char *entryPoint) {
  uint32_t index;

  return library && entryPoint && shaderEntrySetAny(library, &library->_refused)
         && (index = shaderEntryIndex(library, entryPoint)) != UINT32_MAX && shaderEntrySetHas(&library->_refused, index);
}

GPU_HIDE
uint32_t
shaderWGSLStaticGroups(const GPUShaderLibrary  *library,
                       const GPUShaderEntrySet *entries);

GPU_HIDE
GPUResult
compileShaderLibraryEntry(const GPUShaderLibrary     *library,
                          const char                 *entryPoint,
                          const GPUPipelineConstants *constants,
                          GPUShaderSourceBlob        *outSource);

/* the entry for clusters of the device's uslCluster groups. GPU_OK with no data: it has nothing they could share */
GPU_HIDE
GPUResult
compileShaderLibraryClusters(const GPUShaderLibrary     *library,
                             const char                 *entryPoint,
                             const GPUPipelineConstants *constants,
                             GPUShaderSourceBlob        *outSource);

GPU_HIDE
GPUResult
compileShaderLibraryEntrySet(const GPUShaderLibrary  *library,
                             const GPUShaderEntrySet *entries,
                             GPUShaderSourceBlob     *outSource);

GPU_HIDE
void
freeShaderSourceBlob(GPUShaderSourceBlob *source);

GPU_HIDE
int
staticSamplerDescIsValid(const GPUStaticSamplerDesc *desc);

GPU_HIDE
int
staticSamplerToSamplerDesc(const GPUStaticSamplerDesc *source,
                           GPUSamplerDesc             *outDesc);

#endif /* gpu_library_internal_h */
