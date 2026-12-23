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

#ifndef gpu_tensor_internal_h
#define gpu_tensor_internal_h

#include "../common.h"

#define GPU_TENSOR_MAX_RANK    16u
#define GPU_TENSOR_PACKED_RUN  32u  /* packed elements come in runs of so many */
#define GPU_TENSOR_PACKED_BITS 1024u

struct GPUTensorEXT {
  void             *_priv;
  GPUDevice        *device;
  GPUBuffer        *buffer;
  char             *label;
  uint64_t          offsetBytes;
  uint64_t          sizeBytes;
  GPUTensorDescEXT  desc;
  uint64_t          layout[]; /* the dimensions, the strides, then the label */
};

/* the size of an element, zero for a type the library does not know. */
GPU_INLINE
uint32_t
tensorDataTypeBits(GPUTensorDataTypeEXT type) {
  switch (type) {
    case GPU_TENSOR_DATA_TYPE_F32_EXT:
    case GPU_TENSOR_DATA_TYPE_I32_EXT:
    case GPU_TENSOR_DATA_TYPE_U32_EXT:    return 32u;
    case GPU_TENSOR_DATA_TYPE_F16_EXT:
    case GPU_TENSOR_DATA_TYPE_BF16_EXT:
    case GPU_TENSOR_DATA_TYPE_I16_EXT:
    case GPU_TENSOR_DATA_TYPE_U16_EXT:    return 16u;
    case GPU_TENSOR_DATA_TYPE_I8_EXT:
    case GPU_TENSOR_DATA_TYPE_U8_EXT:
    case GPU_TENSOR_DATA_TYPE_F8E4M3_EXT:
    case GPU_TENSOR_DATA_TYPE_F8E5M2_EXT: return 8u;
    case GPU_TENSOR_DATA_TYPE_I4_EXT:
    case GPU_TENSOR_DATA_TYPE_U4_EXT:
    case GPU_TENSOR_DATA_TYPE_F4E2M1_EXT: return 4u;
    case GPU_TENSOR_DATA_TYPE_I2_EXT:
    case GPU_TENSOR_DATA_TYPE_U2_EXT:     return 2u;
    default:                              return 0u;
  }
}

/* elements under a byte, and the 8-bit floats, which keep the same layout. */
GPU_INLINE
bool
tensorDataTypePacked(GPUTensorDataTypeEXT type) {
  return type >= GPU_TENSOR_DATA_TYPE_I4_EXT && type <= GPU_TENSOR_DATA_TYPE_F4E2M1_EXT;
}

#endif /* gpu_tensor_internal_h */
