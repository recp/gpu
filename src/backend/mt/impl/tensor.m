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
#include "../../api/tensor.h"
#include "../../../api/tensor_internal.h"

#if MT_HAS_METAL4
static GPUResult
mt_tensorDescriptor(const GPUTensorDescEXT *desc,
                    MTLTensorDescriptor   **outDesc) API_AVAILABLE(macos(26.0), ios(26.0));

static GPUResult
mt_tensorRequirements(GPUDevice                      *device,
                      const GPUTensorDescEXT         *desc,
                      MTLTensorDescriptor            *nativeDesc,
                      uint64_t                        spanBytes,
                      GPUTensorBufferRequirementsEXT *outRequirements) API_AVAILABLE(macos(26.0), ios(26.0));

GPU_HIDE
bool
mt_tensorDataType(GPUTensorDataTypeEXT type, MTLTensorDataType *outNative) {
  switch (type) {
    case GPU_TENSOR_DATA_TYPE_F32_EXT:  *outNative = MTLTensorDataTypeFloat32;  return true;
    case GPU_TENSOR_DATA_TYPE_F16_EXT:  *outNative = MTLTensorDataTypeFloat16;  return true;
    case GPU_TENSOR_DATA_TYPE_BF16_EXT: *outNative = MTLTensorDataTypeBFloat16; return true;
    case GPU_TENSOR_DATA_TYPE_I8_EXT:   *outNative = MTLTensorDataTypeInt8;     return true;
    case GPU_TENSOR_DATA_TYPE_U8_EXT:   *outNative = MTLTensorDataTypeUInt8;    return true;
    case GPU_TENSOR_DATA_TYPE_I16_EXT:  *outNative = MTLTensorDataTypeInt16;    return true;
    case GPU_TENSOR_DATA_TYPE_U16_EXT:  *outNative = MTLTensorDataTypeUInt16;   return true;
    case GPU_TENSOR_DATA_TYPE_I32_EXT:  *outNative = MTLTensorDataTypeInt32;    return true;
    case GPU_TENSOR_DATA_TYPE_U32_EXT:  *outNative = MTLTensorDataTypeUInt32;   return true;
    case GPU_TENSOR_DATA_TYPE_I4_EXT:
    case GPU_TENSOR_DATA_TYPE_U4_EXT:
#if defined(__MAC_26_4) && defined(__IPHONE_26_4)
      if (@available(macOS 26.4, iOS 26.4, *)) {
        *outNative = type == GPU_TENSOR_DATA_TYPE_I4_EXT ? MTLTensorDataTypeInt4 : MTLTensorDataTypeUInt4;
        return true;
      }
#endif
      return false;
    case GPU_TENSOR_DATA_TYPE_I2_EXT:
    case GPU_TENSOR_DATA_TYPE_U2_EXT:
    case GPU_TENSOR_DATA_TYPE_F8E4M3_EXT:
    case GPU_TENSOR_DATA_TYPE_F8E5M2_EXT:
    case GPU_TENSOR_DATA_TYPE_F4E2M1_EXT:
#if defined(__MAC_27_0) && defined(__IPHONE_27_0)
      if (@available(macOS 27.0, iOS 27.0, *)) {
        switch (type) {
          case GPU_TENSOR_DATA_TYPE_I2_EXT:     *outNative = MTLTensorDataTypeInt2;             break;
          case GPU_TENSOR_DATA_TYPE_U2_EXT:     *outNative = MTLTensorDataTypeUInt2;            break;
          case GPU_TENSOR_DATA_TYPE_F8E4M3_EXT: *outNative = MTLTensorDataTypeMetalFloat8E4M3; break;
          case GPU_TENSOR_DATA_TYPE_F8E5M2_EXT: *outNative = MTLTensorDataTypeMetalFloat8E5M2; break;
          default:                              *outNative = MTLTensorDataTypeMetalFloat4E2M1; break;
        }
        return true;
      }
#endif
      return false;
    default:
      return false;
  }
}

GPU_HIDE
bool
mt_tensorElement(MTLTensorDataType native, GPUTensorDataTypeEXT *outType) {
  MTLTensorDataType known;
  uint32_t          type;

  for (type = GPU_TENSOR_DATA_TYPE_F32_EXT; type <= GPU_TENSOR_DATA_TYPE_F4E2M1_EXT; type++) {
    if (mt_tensorDataType((GPUTensorDataTypeEXT)type, &known) && known == native) {
      *outType = (GPUTensorDataTypeEXT)type;
      return true;
    }
  }

  return false;
}

static GPUResult
mt_tensorDescriptor(const GPUTensorDescEXT *desc, MTLTensorDescriptor **outDesc) {
  NSInteger            dimensions[GPU_TENSOR_MAX_RANK];
  NSInteger            strides[GPU_TENSOR_MAX_RANK];
  MTLTensorDescriptor *nativeDesc;
  MTLTensorExtents    *nativeDimensions;
  MTLTensorExtents    *nativeStrides;
  MTLTensorDataType    dataType;
  uint32_t             i;

  *outDesc = nil;

  if (!mt_tensorDataType(desc->dataType, &dataType)) {
    return GPU_ERROR_UNSUPPORTED;
  }

  for (i = 0u; i < desc->rank; i++) {
    dimensions[i] = (NSInteger)desc->pDimensions[i];
    strides[i]    = (NSInteger)desc->pStrides[i];
  }

  nativeDesc       = [MTLTensorDescriptor new];
  nativeDimensions = [[MTLTensorExtents alloc] initWithRank:desc->rank values:dimensions];
  nativeStrides    = [[MTLTensorExtents alloc] initWithRank:desc->rank values:strides];

  if (!nativeDesc || !nativeDimensions || !nativeStrides) {
    [nativeDesc release];
    [nativeDimensions release];
    [nativeStrides release];
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  nativeDesc.dimensions = nativeDimensions;
  nativeDesc.strides    = nativeStrides;
  nativeDesc.dataType   = dataType;
  nativeDesc.usage      = 0u;

  if ((desc->usage & GPU_TENSOR_USAGE_COMPUTE_EXT) != 0u) {
    nativeDesc.usage |= MTLTensorUsageCompute;
  }

  if ((desc->usage & GPU_TENSOR_USAGE_ML_EXT) != 0u) {
    nativeDesc.usage |= MTLTensorUsageMachineLearning;
  }

  [nativeDimensions release];
  [nativeStrides release];
  *outDesc = nativeDesc;

  return GPU_OK;
}

static GPUResult
mt_tensorRequirements(GPUDevice                      *device,
                      const GPUTensorDescEXT         *desc,
                      MTLTensorDescriptor            *nativeDesc,
                      uint64_t                        spanBytes,
                      GPUTensorBufferRequirementsEXT *outRequirements) {
  MTLSizeAndAlign sizeAndAlign;
  GPUDeviceMT    *deviceMT;
  uint32_t        i;

  deviceMT = device->_priv;

  if (!deviceMT || deviceMT->commandMode != MTCommandMode4) {
    return GPU_ERROR_UNSUPPORTED;
  }

  for (i = 0u; i < desc->rank; i++) {
    if (desc->pDimensions[i] > NSIntegerMax || desc->pStrides[i] > NSIntegerMax) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }
  }

  if (spanBytes > deviceMT->device.maxBufferLength) {
    return GPU_ERROR_UNSUPPORTED;
  }

  sizeAndAlign = [deviceMT->device tensorSizeAndAlignWithDescriptor:nativeDesc];

  if (sizeAndAlign.size < spanBytes || sizeAndAlign.size > deviceMT->device.maxBufferLength
      || sizeAndAlign.align == 0u || (sizeAndAlign.align & (sizeAndAlign.align - 1u)) != 0u) {
    return GPU_ERROR_UNSUPPORTED;
  }

  outRequirements->sizeBytes            = sizeAndAlign.size;
  outRequirements->offsetAlignmentBytes = sizeAndAlign.align;
  outRequirements->requiredBufferUsage  = GPU_BUFFER_USAGE_STORAGE;
  outRequirements->requiresZeroOffset   = (desc->usage & GPU_TENSOR_USAGE_ML_EXT) != 0u;

  return GPU_OK;
}
#endif

static GPUResult
mt_getTensorBufferRequirements(GPUDevice                      *device,
                               const GPUTensorDescEXT         *desc,
                               uint64_t                        spanBytes,
                               GPUTensorBufferRequirementsEXT *outRequirements) {
#if MT_HAS_METAL4
  MTLTensorDescriptor *nativeDesc;
  GPUResult            result;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    @autoreleasepool {
      if ((result = mt_tensorDescriptor(desc, &nativeDesc)) != GPU_OK) {
        return result;
      }

      result = mt_tensorRequirements(device, desc, nativeDesc, spanBytes, outRequirements);
      [nativeDesc release];

      return result;
    }
  }
#else
  GPU__UNUSED(device);
  GPU__UNUSED(desc);
  GPU__UNUSED(spanBytes);
  GPU__UNUSED(outRequirements);
#endif

  return GPU_ERROR_UNSUPPORTED;
}

static GPUResult
mt_createTensorView(GPUTensorEXT *tensor, uint64_t spanBytes) {
#if MT_HAS_METAL4
  GPUTensorBufferRequirementsEXT requirements = {0};
  MTLTensorDescriptor           *nativeDesc;
  id<MTLBuffer>                  buffer;
  id<MTLTensor>                  nativeTensor;
  NSError                       *error;
  GPUResult                      result;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    @autoreleasepool {
      buffer = tensor->buffer->_priv;

      if (!buffer) {
        return GPU_ERROR_BACKEND_FAILURE;
      }

      if ((result = mt_tensorDescriptor(&tensor->desc, &nativeDesc)) != GPU_OK) {
        return result;
      }

      nativeDesc.resourceOptions = buffer.resourceOptions;

      result = mt_tensorRequirements(tensor->device, &tensor->desc, nativeDesc, spanBytes, &requirements);

      if (result != GPU_OK) {
        [nativeDesc release];
        return result;
      }

      if (tensor->offsetBytes % requirements.offsetAlignmentBytes != 0u
          || !bufferRangeValid(tensor->buffer, tensor->offsetBytes, requirements.sizeBytes)) {
        [nativeDesc release];
        return GPU_ERROR_INVALID_ARGUMENT;
      }

      error = nil;

      nativeTensor = [buffer newTensorWithDescriptor:nativeDesc offset:(NSUInteger)tensor->offsetBytes error:&error];
      [nativeDesc release];

      if (!nativeTensor) {
        return error.code == MTLTensorErrorInvalidDescriptor ? GPU_ERROR_UNSUPPORTED : GPU_ERROR_BACKEND_FAILURE;
      }

#if GPU_BUILD_WITH_DEBUG_MARKERS
      if (deviceDebugMarkersEnabled(tensor->device) && tensor->label[0] != '\0') {
        nativeTensor.label = [NSString stringWithUTF8String:tensor->label];
      }
#endif
      tensor->_priv     = nativeTensor;
      tensor->sizeBytes = requirements.sizeBytes;

      return GPU_OK;
    }
  }
#else
  GPU__UNUSED(tensor);
  GPU__UNUSED(spanBytes);
#endif

  return GPU_ERROR_UNSUPPORTED;
}

static void
mt_destroyTensor(GPUTensorEXT *tensor) {
#if MT_HAS_METAL4
  if (@available(macOS 26.0, iOS 26.0, *)) {
    [(id<MTLTensor>)tensor->_priv release];
  }
#else
  GPU__UNUSED(tensor);
#endif
}

GPU_HIDE
void
mt_initTensor(GPUTensorApi *api) {
  api->getBufferRequirements = mt_getTensorBufferRequirements;
  api->createView            = mt_createTensorView;
  api->destroy               = mt_destroyTensor;
}
