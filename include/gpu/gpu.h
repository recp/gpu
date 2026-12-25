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

#ifndef gpu_h
#define gpu_h
#ifdef __cplusplus
extern "C" {
#endif

#include "common.h"
#include "geometric.h"

#include "format.h"
#include "device.h"
#include "pipeline.h"
#include "library.h"
#include "vertex.h"
#include "depthstencil.h"
#include "pass.h"
#include "cmdqueue.h"
#include "buffer.h"
#include "tensor.h"
#include "tile.h"
#include "ml.h"
#include "memory.h"
#include "multigpu.h"
#include "device-group.h"
#include "collective.h"
#include "cmd-enc.h"
#include "query.h"
#include "barrier.h"
#include "compute.h"
#include "execution-graph.h"
#include "sampler-feedback.h"
#include "subgroup.h"
#include "stage-io.h"
#include "texture.h"
#include "uploader.h"
#include "swapchain.h"
#include "frame.h"
#include "bindgroup.h"
#include "sampler.h"
#include "instance.h"
#include "surface.h"
#include "vrs.h"
#include "ray.h"

#ifdef __cplusplus
}
#endif
#endif /* gpu_h */
