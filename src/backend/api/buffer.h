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

#ifndef gpu_gpudef_buff_h
#define gpu_gpudef_buff_h
#ifdef __cplusplus
extern "C" {
#endif

#include <gpu/common.h>
#include <gpu/gpu.h>

typedef struct GPUBufferApi {
  GPUResult
  (*create)(GPUDevice                 *__restrict device,
            const GPUBufferCreateInfo *__restrict info,
            GPUBuffer                **__restrict outBuffer);

  void (*destroy)(GPUBuffer *__restrict buff);

  GPUResult
  (*write)(GPUQueue   *__restrict queue,
           GPUBuffer  *__restrict buff,
           uint64_t               dstOffset,
           const void *__restrict data,
           uint64_t               sizeBytes);

  GPUResult
  (*read)(GPUQueue  *__restrict queue,
          GPUBuffer *__restrict buff,
          uint64_t              srcOffset,
          void      *__restrict outData,
          uint64_t              sizeBytes);

  void * (*contents)(GPUBuffer *__restrict buff);

  /* optional: a buffer made holding 'data' (info->sizeBytes of it), for a backend whose buffers have no contents */
  GPUResult
  (*createFilled)(GPUDevice                 *__restrict device,
                  const GPUBufferCreateInfo *__restrict info,
                  const void                *__restrict data,
                  GPUBuffer                **__restrict outBuffer);
} GPUBufferApi;

#ifdef __cplusplus
}
#endif
#endif /* gpu_gpudef_buff_h */
