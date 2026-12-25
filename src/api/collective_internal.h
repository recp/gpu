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

#ifndef gpu_collective_internal_h
#define gpu_collective_internal_h

#include "collective_plan.h"
#include "device_group_internal.h"

typedef struct GPUCollectiveRank {
  GPUCollectiveRankEXT info;
  GPUBuffer           *scratch;
  GPUCommandBuffer    *command; /* a submit's, for its completion */
} GPUCollectiveRank;

struct GPUCollectiveEXT {
  void                    *_priv;
  GPUDeviceGroupEXT       *group;
  GPUCollectivePlan        plan;
  GPUCollectiveOpEXT       op;
  GPUTensorDataTypeEXT     dataType;
  GPUCollectiveReduceOpEXT reduceOp;
  uint32_t                 root; /* of the world's ranks */
  bool                     reduces; /* or only moves: dataType and reduceOp don't matter */
  GPUCollectiveRank        ranks[]; /* the group's device count */
};

#endif /* gpu_collective_internal_h */
