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

#ifndef number_h
#define number_h

/* a collective's elements on the host, of numbers small enough to be exact in
 * every type */

#include <gpu/gpu.h>

#include <string.h>

static inline uint32_t
typeSize(GPUTensorDataTypeEXT type) {
  return type == GPU_TENSOR_DATA_TYPE_F16_EXT || type == GPU_TENSOR_DATA_TYPE_BF16_EXT ? 2u : 4u;
}

/* neither subnormal nor too large */
static inline uint16_t
halfOf(float value) {
  uint32_t bits;
  uint32_t rounded;

  memcpy(&bits, &value, sizeof(bits));
  rounded = (bits & 0x7fffffffu) - (112u << 23u);
  rounded = (rounded + 0xfffu + (rounded >> 13u & 1u)) >> 13u;

  return (uint16_t)(bits >> 16u & 0x8000u) | (uint16_t)(value == 0.0f ? 0u : rounded);
}

static inline double
load(GPUTensorDataTypeEXT type, const void *data, uint64_t index) {
  uint32_t bits;
  uint16_t half;
  float    value;

  switch (type) {
    case GPU_TENSOR_DATA_TYPE_I32_EXT:
      return ((const int32_t *)data)[index];
    case GPU_TENSOR_DATA_TYPE_U32_EXT:
      return ((const uint32_t *)data)[index];
    case GPU_TENSOR_DATA_TYPE_F32_EXT:
      return ((const float *)data)[index];
    case GPU_TENSOR_DATA_TYPE_BF16_EXT:
      bits = (uint32_t)((const uint16_t *)data)[index] << 16u;
      break;
    default:
      half = ((const uint16_t *)data)[index];
      bits = (uint32_t)(half & 0x8000u) << 16u;
      bits = (half & 0x7fffu) == 0u ? bits : bits | (((half & 0x7fffu) << 13u) + (112u << 23u));
      break;
  }

  memcpy(&value, &bits, sizeof(value));

  return value;
}

static inline void
store(GPUTensorDataTypeEXT type, void *data, uint64_t index, double number) {
  uint32_t bits;
  float    value;

  value = (float)number;
  memcpy(&bits, &value, sizeof(bits));

  switch (type) {
    case GPU_TENSOR_DATA_TYPE_I32_EXT:
      ((int32_t *)data)[index] = (int32_t)number;
      break;
    case GPU_TENSOR_DATA_TYPE_U32_EXT:
      ((uint32_t *)data)[index] = (uint32_t)(uint64_t)number; /* a signed sum wraps */
      break;
    case GPU_TENSOR_DATA_TYPE_F32_EXT:
      ((float *)data)[index] = value;
      break;
    case GPU_TENSOR_DATA_TYPE_BF16_EXT:
      ((uint16_t *)data)[index] = (uint16_t)((bits + 0x7fffu + (bits >> 16u & 1u)) >> 16u);
      break;
    default:
      ((uint16_t *)data)[index] = halfOf(value);
      break;
  }
}

static inline double
join(GPUCollectiveReduceOpEXT op, double first, double second) {
  switch (op) {
    case GPU_COLLECTIVE_MIN_EXT: return first < second ? first : second;
    case GPU_COLLECTIVE_MAX_EXT: return first > second ? first : second;
    default:                     return first + second;
  }
}

#endif /* number_h */
