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

#include "../../src/backend/mt/common.h"
#include "../../src/api/tensor_internal.h"

#if MT_HAS_METAL4
/* apart from the library's own table. */
static MTLTensorDataType
native_type(GPUTensorDataTypeEXT type) API_AVAILABLE(macos(26.0), ios(26.0));

static MTLTensorDataType
native_type(GPUTensorDataTypeEXT type) {
  switch (type) {
    case GPU_TENSOR_DATA_TYPE_F32_EXT:  return MTLTensorDataTypeFloat32;
    case GPU_TENSOR_DATA_TYPE_F16_EXT:  return MTLTensorDataTypeFloat16;
    case GPU_TENSOR_DATA_TYPE_BF16_EXT: return MTLTensorDataTypeBFloat16;
    case GPU_TENSOR_DATA_TYPE_I8_EXT:   return MTLTensorDataTypeInt8;
    case GPU_TENSOR_DATA_TYPE_U8_EXT:   return MTLTensorDataTypeUInt8;
    case GPU_TENSOR_DATA_TYPE_I16_EXT:  return MTLTensorDataTypeInt16;
    case GPU_TENSOR_DATA_TYPE_U16_EXT:  return MTLTensorDataTypeUInt16;
    case GPU_TENSOR_DATA_TYPE_I32_EXT:  return MTLTensorDataTypeInt32;
    case GPU_TENSOR_DATA_TYPE_U32_EXT:  return MTLTensorDataTypeUInt32;
    case GPU_TENSOR_DATA_TYPE_I4_EXT:   return (MTLTensorDataType)143;
    case GPU_TENSOR_DATA_TYPE_U4_EXT:   return (MTLTensorDataType)144;
    case GPU_TENSOR_DATA_TYPE_I2_EXT:   return (MTLTensorDataType)150;
    case GPU_TENSOR_DATA_TYPE_U2_EXT:   return (MTLTensorDataType)149;
    case GPU_TENSOR_DATA_TYPE_F8E4M3_EXT: return (MTLTensorDataType)142;
    case GPU_TENSOR_DATA_TYPE_F8E5M2_EXT: return (MTLTensorDataType)141;
    case GPU_TENSOR_DATA_TYPE_F4E2M1_EXT: return (MTLTensorDataType)148;
    default:                            return MTLTensorDataTypeNone;
  }
}
#endif

int
gpu_test_metal_tensor(const GPUTensorEXT *tensor, bool placed) {
#if MT_HAS_METAL4
  uint8_t                 readback[1024];
  NSInteger               origins[GPU_TENSOR_MAX_RANK] = {0};
  NSInteger               dimensions[GPU_TENSOR_MAX_RANK];
  NSInteger               strides[GPU_TENSOR_MAX_RANK];
  const GPUTensorDescEXT *desc;
  id<MTLTensor>           native;
  id<MTLBuffer>           buffer;
  MTLTensorExtents       *origin;
  MTLTensorExtents       *extents;
  MTLTensorExtents       *layout;
  const uint8_t          *bytes;
  uint64_t                rowBytes;
  uint64_t                rows;
  uint64_t                planes;
  uint64_t                source;
  uint32_t                bits;
  uint32_t                i;
  uint32_t                j;
  int                     ok;

  if (@available(macOS 26.0, iOS 26.0, *)) {
    @autoreleasepool {
      desc   = GPUGetTensorDescEXT(tensor);
      native = tensor->_priv;
      buffer = tensor->buffer->_priv;

      if (!native || native.buffer != buffer || native.bufferOffset != tensor->offsetBytes
          || native.storageMode != (placed ? MTLStorageModePrivate : MTLStorageModeShared)
          || native.dimensions.rank != desc->rank || native.strides.rank != desc->rank
          || ((native.usage & MTLTensorUsageCompute) != 0u) != ((desc->usage & GPU_TENSOR_USAGE_COMPUTE_EXT) != 0u)
          || ((native.usage & MTLTensorUsageMachineLearning) != 0u) != ((desc->usage & GPU_TENSOR_USAGE_ML_EXT) != 0u)
          || native.dataType != native_type(desc->dataType)
          || strcmp(tensor->label, "tensor view") != 0) {
        return 0;
      }

      for (i = 0u; i < desc->rank; i++) {
        if ((uint64_t)[native.dimensions extentAtDimensionIndex:i] != desc->pDimensions[i]
            || (uint64_t)[native.strides extentAtDimensionIndex:i] != desc->pStrides[i]) {
          return 0;
        }

        dimensions[i] = (NSInteger)desc->pDimensions[i];
        strides[i]    = i == 0u ? 1 : strides[i - 1u] * dimensions[i - 1u];
      }

      if (placed) {
        return tensor->buffer->_heapOffset != 0u && tensor->offsetBytes == 0u;
      }

      bits     = tensorDataTypeBits(desc->dataType);
      rowBytes = desc->pDimensions[0] * bits / 8u;
      rows     = desc->rank > 1u ? desc->pDimensions[1] : 1u;
      planes   = desc->rank > 2u ? desc->pDimensions[2] : 1u;

      origin  = [[MTLTensorExtents alloc] initWithRank:desc->rank values:origins];
      extents = [[MTLTensorExtents alloc] initWithRank:desc->rank values:dimensions];
      layout  = [[MTLTensorExtents alloc] initWithRank:desc->rank values:strides];
      ok      = origin && extents && layout && desc->rank <= 3u && rowBytes * rows * planes <= sizeof(readback);

      if (ok) {
        [native getBytes:readback strides:layout fromSliceOrigin:origin sliceDimensions:extents];
        bytes = buffer.contents;

        for (i = 0u; i < planes; i++) {
          for (j = 0u; j < rows; j++) {
            source  = desc->rank > 2u ? i * desc->pStrides[2] : 0u;
            source += desc->rank > 1u ? j * desc->pStrides[1] : 0u;
            source  = tensor->offsetBytes + source * bits / 8u;
            ok      = memcmp(readback + (i * rows + j) * rowBytes, bytes + source, (size_t)rowBytes) == 0 && ok;
          }
        }
      }

      [origin release];
      [extents release];
      [layout release];
      return ok;
    }
  }
#else
  GPU__UNUSED(tensor);
  GPU__UNUSED(placed);
#endif

  return 0;
}
