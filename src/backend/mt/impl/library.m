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
#include "../../../api/constants_internal.h"
#include <CommonCrypto/CommonDigest.h>

static const MTLCompareFunction mt_compareFunctions[] = {
  [GPU_COMPARE_NEVER]         = MTLCompareFunctionNever,
  [GPU_COMPARE_LESS]          = MTLCompareFunctionLess,
  [GPU_COMPARE_EQUAL]         = MTLCompareFunctionEqual,
  [GPU_COMPARE_LESS_EQUAL]     = MTLCompareFunctionLessEqual,
  [GPU_COMPARE_GREATER]       = MTLCompareFunctionGreater,
  [GPU_COMPARE_NOT_EQUAL]     = MTLCompareFunctionNotEqual,
  [GPU_COMPARE_GREATER_EQUAL] = MTLCompareFunctionGreaterEqual,
  [GPU_COMPARE_ALWAYS]        = MTLCompareFunctionAlways
};

static void
mt_setSafeMathFallback(MTLCompileOptions *options) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  options.fastMathEnabled = NO;
#pragma clang diagnostic pop
}

static void
mt_destroyFunction(GPUShaderFunction *function) {
  MTShaderFunction *native;

  if (!function) {
    return;
  }

  native = function->_priv;

  if (native) {
    [native->constants release];
    [native->name release];
    [native->library release];
    [native->function release];
    free(native);
  }

  free(function);
}

static MTLCompareFunction
mt_samplerCompareFunction(GPUCompareOp op) {
  return (uint32_t)op < GPU_ARRAY_LEN(mt_compareFunctions) ? mt_compareFunctions[op] : MTLCompareFunctionNever;
}

/* one metallib per USL module keeps entry names and reflection scoped.
 * key the exact MSL bytes with the language version and math policy. */
static id<MTLLibrary>
mt_packagedLibrary(GPUDeviceMT *device, const char *source, uint64_t size, uint32_t flags) {
  static const char digits[] = "0123456789abcdef";
  unsigned char     digest[CC_SHA256_DIGEST_LENGTH];
  char              key[2 * CC_SHA256_DIGEST_LENGTH + 1];
  const char       *mode;
  NSString         *name;
  NSURL            *url;
  size_t            i;

  if (size > UINT32_MAX)
    return nil;

  if (flags == GPU_SHADER_SOURCE_COMPILE_STRICT_IEEE)
    mode = "safe";
  else if (flags == GPU_SHADER_SOURCE_COMPILE_RELAXED_FP)
    mode = "relaxed";
  else
    return nil;

  CC_SHA256(source, (CC_LONG)size, digest);
  for (i = 0; i < sizeof(digest); i++) {
    key[2 * i]     = digits[digest[i] >> 4];
    key[2 * i + 1] = digits[digest[i] & 15];
  }
  key[2 * i] = 0;

  @autoreleasepool {
    name = [NSString stringWithFormat:@"%s-%s.metallib", key, mode];
    url  = [device->shaderDirectory URLByAppendingPathComponent:name];

    @try {
      return [device->device newLibraryWithURL:url error:NULL];
    } @catch (NSException *exception) {
      return nil;
    }
  }
}

GPU_HIDE
GPUShaderLibrary*
mt_newLibraryWithSource(GPUDevice  *device,
                        const char *source,
                        uint64_t    sourceSize,
                        uint32_t    compileFlags) {
  GPUDeviceMT           *deviceMT;
  GPUShaderLibrary      *library;
  id<MTLLibrary>         mtLibrary;
  NSError               *error;
  NSString              *nsSource;
  MTLCompileOptions     *options;
#if MT_HAS_METAL4
  MTL4LibraryDescriptor *descriptor;
#endif

  deviceMT = device->_priv;
  if (deviceMT && deviceMT->shaderDirectory && device->uslTargetVersion == 401u) {
    mtLibrary = mt_packagedLibrary(deviceMT, source, sourceSize, compileFlags);
    if (mtLibrary)
      goto ready;
  }

  error     = nil;
  nsSource  = [[NSString alloc] initWithBytes:source
                                       length:(NSUInteger)sourceSize
                                     encoding:NSUTF8StringEncoding];
  options   = [MTLCompileOptions new];
  mtLibrary = nil;

  if (!deviceMT || !nsSource || !options) {
    [options release];
    [nsSource release];
    return NULL;
  }

#if defined(__MAC_27_0) && defined(__IPHONE_27_0)
  if (@available(macOS 27.0, iOS 27.0, *)) {
    if (device->uslTargetVersion >= 401u) {
      options.languageVersion = MTLLanguageVersion4_1;
    }
  }
#endif

  if ((compileFlags & GPU_SHADER_SOURCE_COMPILE_STRICT_IEEE) != 0u) {
    if (@available(macOS 15.0, iOS 18.0, *)) {
      options.mathMode                   = MTLMathModeSafe;
      options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
      mt_setSafeMathFallback(options);
    }
  } else if ((compileFlags & GPU_SHADER_SOURCE_COMPILE_RELAXED_FP) != 0u) {
    if (@available(macOS 15.0, iOS 18.0, *)) {
      options.mathMode = MTLMathModeRelaxed;
    } else {
      mt_setSafeMathFallback(options);
    }
  }

#if MT_HAS_METAL4
  if (deviceMT->commandMode == MTCommandMode4) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
      descriptor         = [MTL4LibraryDescriptor new];
      descriptor.source  = nsSource;
      descriptor.options = options;
      mtLibrary          = [(id<MTL4Compiler>)deviceMT->compiler newLibraryWithDescriptor:descriptor
                                                                                    error:&error];
      [descriptor release];
    }
  } else
#endif
  {
    mtLibrary = [deviceMT->device newLibraryWithSource:nsSource
                                               options:options
                                                 error:&error];
  }

  [options release];
  [nsSource release];

  if (!mtLibrary) {
    pipelineDriverMessage("newLibraryWithSource: %s",
                          error ? error.localizedDescription.UTF8String : "no error given");
    return NULL;
  }

ready:
  if (!(library = calloc(1, sizeof(*library)))) {
    [mtLibrary release];
    return NULL;
  }

  library->_priv = mtLibrary;

  return library;
}

/* the type a function holds a constant in, MTLDataTypeNone without it */
static MTLDataType
mt_constantType(NSDictionary<NSString *, MTLFunctionConstant *> *used, uint32_t id) {
  MTLFunctionConstant *constant;

  for (constant in used.objectEnumerator) {
    if (constant.index == id)
      return constant.type;
  }

  return MTLDataTypeNone;
}

/* a value under the constant's id, in the type the function has it in: 8 and 16-bit ones may be 32-bit there, and
 * a 64-bit one its two words */
static void
mt_setConstant(MTLFunctionConstantValues                       *values,
               NSDictionary<NSString *, MTLFunctionConstant *> *used,
               const GPUConstant                               *constant) {
  MTLDataType type;
  uint32_t    words[2];
  int32_t     number;
  float       real;

  switch (constant->type) {
    case GPU_CONSTANT_BOOL:
      [values setConstantValue:&constant->value.boolean type:MTLDataTypeBool atIndex:constant->id];
      return;
    case GPU_CONSTANT_I32:
      [values setConstantValue:&constant->value.i32 type:MTLDataTypeInt atIndex:constant->id];
      return;
    case GPU_CONSTANT_U32:
      [values setConstantValue:&constant->value.u32 type:MTLDataTypeUInt atIndex:constant->id];
      return;
    case GPU_CONSTANT_F32:
      [values setConstantValue:&constant->value.f32 type:MTLDataTypeFloat atIndex:constant->id];
      return;
    case GPU_CONSTANT_I64:
    case GPU_CONSTANT_U64:
    case GPU_CONSTANT_F64:
      type = mt_constantType(used, constant->id);

      if (type == MTLDataTypeLong || type == MTLDataTypeULong) {
        [values setConstantValue:&constant->value type:type atIndex:constant->id];
      } else {
        memcpy(words, &constant->value, sizeof(words));
        [values setConstantValue:&words[0] type:MTLDataTypeUInt atIndex:constant->id];
        [values setConstantValue:&words[1] type:MTLDataTypeUInt atIndex:constant->id | USL_SPEC_CONSTANT_HIGH_WORD];
      }

      return;
    default: break;
  }

  type   = mt_constantType(used, constant->id);
  number = constantInteger(constant);

  switch (type) {
    case MTLDataTypeHalf:
    case MTLDataTypeChar:
    case MTLDataTypeUChar:
    case MTLDataTypeShort:
    case MTLDataTypeUShort:
      [values setConstantValue:&constant->value type:type atIndex:constant->id];
      break;
    case MTLDataTypeInt:
    case MTLDataTypeUInt:
      [values setConstantValue:&number type:type atIndex:constant->id];
      break;
    case MTLDataTypeFloat:
      real = constantHalf(constant);
      [values setConstantValue:&real type:type atIndex:constant->id];
      break;
    default: break; /* the function has no use for it */
  }
}

/* a constant's default as a host's value */
static void
mt_constantDefault(const USLRuntimeSpecConstant *source, GPUConstant *out) {
  _Float16 half;

  memset(out, 0, sizeof(*out));
  out->id = source->function_constant_id;

  switch (source->type.kind) {
    case USL_RUNTIME_TYPE_BOOL:
      out->type          = GPU_CONSTANT_BOOL;
      out->value.boolean = source->default_int != 0;
      break;
    case USL_RUNTIME_TYPE_I8:
      out->type     = GPU_CONSTANT_I8;
      out->value.i8 = (int8_t)source->default_int;
      break;
    case USL_RUNTIME_TYPE_I16:
      out->type      = GPU_CONSTANT_I16;
      out->value.i16 = (int16_t)source->default_int;
      break;
    case USL_RUNTIME_TYPE_I32:
      out->type      = GPU_CONSTANT_I32;
      out->value.i32 = (int32_t)source->default_int;
      break;
    case USL_RUNTIME_TYPE_I64:
      out->type      = GPU_CONSTANT_I64;
      out->value.i64 = source->default_int;
      break;
    case USL_RUNTIME_TYPE_U8:
      out->type     = GPU_CONSTANT_U8;
      out->value.u8 = (uint8_t)source->default_uint;
      break;
    case USL_RUNTIME_TYPE_U16:
      out->type      = GPU_CONSTANT_U16;
      out->value.u16 = (uint16_t)source->default_uint;
      break;
    case USL_RUNTIME_TYPE_U32:
      out->type      = GPU_CONSTANT_U32;
      out->value.u32 = (uint32_t)source->default_uint;
      break;
    case USL_RUNTIME_TYPE_U64:
      out->type      = GPU_CONSTANT_U64;
      out->value.u64 = source->default_uint;
      break;
    case USL_RUNTIME_TYPE_F16:
      half      = (_Float16)source->default_float;
      out->type = GPU_CONSTANT_F16;
      memcpy(&out->value.f16, &half, sizeof(half));
      break;
    case USL_RUNTIME_TYPE_F32:
      out->type      = GPU_CONSTANT_F32;
      out->value.f32 = (float)source->default_float;
      break;
    case USL_RUNTIME_TYPE_F64:
      out->type      = GPU_CONSTANT_F64;
      out->value.f64 = source->default_float;
      break;
    default: break;
  }
}

static GPUShaderFunction*
mt_newVariant(GPUShaderLibrary           *lib,
              const char                 *name,
              const GPUPipelineConstants *constants) {
  GPUShaderFunction           *func;
  MTShaderFunction            *native;
  NSDictionary<NSString *, MTLFunctionConstant *> *used;
  MTLFunctionConstantValues   *values;
  GPUConstant                  value;
  id<MTLFunction>              mtFunc;
  NSString                    *mtName;
  NSError                     *error;
  uint32_t                     i;

  mtName = [NSString stringWithUTF8String:name];
  values = nil;
  used   = nil;
  error  = nil;
  mtFunc = [(id<MTLLibrary>)lib->_priv newFunctionWithName:mtName];

  if (!mtFunc) {
    return NULL;
  }

  /* specialize only functions that reference function constants. */

  if (lib->_constantCount > 0u && (used = mtFunc.functionConstantsDictionary).count > 0u) {
    values = [MTLFunctionConstantValues new];

    for (i = 0u; i < lib->_constantCount; i++) {
      if (!lib->_constants[i].has_default) {
        continue;
      }

      mt_constantDefault(&lib->_constants[i], &value);

      if (value.type) {
        mt_setConstant(values, used, &value);
      }
    }
  }

  if (constants && values) {
    for (i = 0u; i < constants->constantCount; i++) {
      mt_setConstant(values, used, &constants->pConstants[i]);
    }
  }

  if (values) {
    [mtFunc release];
    mtFunc = [(id<MTLLibrary>)lib->_priv newFunctionWithName:mtName constantValues:values error:&error];
  }

  if (!mtFunc) {
    [values release];
    return NULL;
  }

  func   = calloc(1, sizeof(*func));
  native = calloc(1, sizeof(*native));

  if (!func || !native) {
    free(native);
    free(func);
    [values release];
    [mtFunc release];
    return NULL;
  }

  native->constants = values;
  native->function  = mtFunc;
  native->library   = [(id<MTLLibrary>)lib->_priv retain];
  native->name      = [mtName copy];

  if (!native->library || !native->name) {
    [native->constants release];
    [native->name release];
    [native->library release];
    [native->function release];
    free(native);
    free(func);
    return NULL;
  }

  func->_priv = native;

  return func;
}

GPU_HIDE
GPUShaderFunction*
mt_newFunction(GPUShaderLibrary *lib, const char *name) {
  return mt_newVariant(lib, name, NULL);
}

GPU_HIDE
MTLSamplerMinMagFilter
mt_samplerFilter(GPUFilter filter) {
  return filter == GPU_FILTER_NEAREST ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
}

GPU_HIDE
MTLSamplerMipFilter
mt_samplerMipFilter(GPUMipFilter filter) {
  return filter == GPU_MIP_FILTER_NEAREST ? MTLSamplerMipFilterNearest : MTLSamplerMipFilterLinear;
}

GPU_HIDE
MTLSamplerAddressMode
mt_samplerAddressMode(GPUAddressMode mode) {
  switch (mode) {
    case GPU_ADDRESS_MODE_REPEAT:
      return MTLSamplerAddressModeRepeat;
    case GPU_ADDRESS_MODE_MIRRORED_REPEAT:
      return MTLSamplerAddressModeMirrorRepeat;
    case GPU_ADDRESS_MODE_CLAMP_TO_EDGE:
    default:
      return MTLSamplerAddressModeClampToEdge;
  }
}

GPU_HIDE
GPUResult
mt_createSampler(GPUApi          *__restrict api,
                 GPUDevice       *__restrict device,
                 const GPUSamplerCreateInfo *info,
                 bool                        staticIfSupported,
                 GPUSampler                **outSampler) {
  GPUDeviceMT              *deviceMT;
  MTLSamplerDescriptor     *desc;
  const GPUSamplerLODClamp *lod;
  GPUSampler               *sampler;
  id<MTLSamplerState>       state;

  (void)api;
  (void)staticIfSupported;

  if (!device || !info || !outSampler) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  *outSampler = NULL;

  deviceMT             = device->_priv;
  desc                 = [MTLSamplerDescriptor new];
  desc.minFilter       = mt_samplerFilter(info->desc.minFilter);
  desc.magFilter       = mt_samplerFilter(info->desc.magFilter);
  desc.mipFilter       = mt_samplerMipFilter(info->desc.mipFilter);
  desc.sAddressMode    = mt_samplerAddressMode(info->desc.addressU);
  desc.tAddressMode    = mt_samplerAddressMode(info->desc.addressV);
  desc.rAddressMode    = mt_samplerAddressMode(info->desc.addressW);
  desc.maxAnisotropy   = info->desc.maxAnisotropy > 1u ? info->desc.maxAnisotropy : 1u;
  desc.compareFunction = info->desc.compareEnable
                         ? mt_samplerCompareFunction(info->desc.compare)
                         : MTLCompareFunctionNever;

  lod = samplerLODClamp(info);

  if (lod) {
    desc.lodMinClamp = lod->minLOD;
    desc.lodMaxClamp = lod->maxLOD;
  }

  state = [deviceMT->device newSamplerStateWithDescriptor:desc];
  [desc release];

  if (!state) {
    return GPU_ERROR_BACKEND_FAILURE;
  }

  if (!(sampler = calloc(1, sizeof(*sampler)))) {
    [state release];
    return GPU_ERROR_BACKEND_FAILURE;
  }

  sampler->_priv = state;

  if (@available(macOS 13.0, iOS 16.0, *)) {
    sampler->_gpuResourceID = state.gpuResourceID._impl;
  }

  *outSampler = sampler;

  return GPU_OK;
}

GPU_HIDE
void
mt_destroySampler(GPUSampler *__restrict sampler) {
  if (!sampler) {
    return;
  }

  if (sampler->_priv) {
    [(id<MTLSamplerState>)sampler->_priv release];
  }

  free(sampler);
}

GPU_HIDE
void
mt_destroyLibrary(GPUShaderLibrary *lib) {
  if (!lib) {
    return;
  }

  if (lib->_priv) {
    [(id)lib->_priv release];
  }

  free(lib);
}

GPU_HIDE
void
mt_initLibrary(GPULibraryApi *api) {
  api->newLibraryWithSource = mt_newLibraryWithSource;
  api->newFunction          = mt_newFunction;
  api->newVariant           = mt_newVariant;
  api->destroyFunction      = mt_destroyFunction;
  api->destroyLibrary       = mt_destroyLibrary;
}

GPU_HIDE
void
mt_initSampler(GPUSamplerApi *api) {
  api->createSampler  = mt_createSampler;
  api->destroySampler = mt_destroySampler;
}
