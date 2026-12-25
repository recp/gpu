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

#ifndef group_test_h
#define group_test_h

/* a group of the fake driver's devices, each with its queues and pipelines */

#include <gpu/gpu.h>
#include "../../src/api/buffer_internal.h"
#include "../../src/api/device_internal.h"
#include "fake_cuda.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  GROUP_MAX_PIPELINES = 4
};

typedef struct GroupDevice {
  GPUDevice          *device;
  GPUQueue           *queues[2]; /* compute, copies */
  GPUShaderLibrary   *library;
  GPUShaderLayout    *layout;
  GPUComputePipeline *pipeline;
} GroupDevice;

typedef struct GroupTest {
  GroupDevice        devices[FAKE_MAX_DEVICES];
  GPUDevice         *handles[FAKE_MAX_DEVICES];
  GPUInstance       *instance;
  GPUDeviceGroupEXT *group;
  void              *artifact;
  uint64_t           artifactSize;
  uint32_t           deviceCount;
} GroupTest;

#define CHECK(condition)                                                      \
  do {                                                                        \
    if (!(condition)) {                                                       \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);         \
      return false;                                                           \
    }                                                                         \
  } while (0)

/* a pipeline of the device's library, with constants of its own */
GPUResult
groupTestPipeline(const GroupDevice   *device,
                  const char          *entry,
                  const GPUConstant   *constants,
                  uint32_t             count,
                  GPUComputePipeline **outPipeline);
/* every device of the topology, in one group. entry: a pipeline of each, or NULL */
bool
groupTestCreate(GroupTest *test, const FakeTopology *topology, const char *artifact, const char *entry);
/* ... whose devices have a feature that has to be asked for */
bool
groupTestCreateWith(GroupTest          *test,
                    const FakeTopology *topology,
                    const char         *artifact,
                    const char         *entry,
                    GPUFeature          feature);
/* false: something the test made is still there, or the driver saw a rule broken */
bool
groupTestDestroy(GroupTest *test);
GPUBuffer*
groupTestBuffer(GroupTest *test, uint32_t device, uint64_t size, GPUBufferUsageFlags usage);
/* waits too: the data is there for every queue of every device */
bool
groupTestWrite(GroupTest *test, uint32_t device, GPUBuffer *buffer, const void *data, uint64_t size);
bool
groupTestRead(GroupTest *test, uint32_t device, GPUBuffer *buffer, void *data, uint64_t size);
/* waits for the queues of every device */
bool
groupTestWait(GroupTest *test);
/* the time kernels and copies of the last run went on at once, on device's streams or (-1) all of them */
double
groupTestOverlap(int device);
/* from the first start to the last end */
double
groupTestSpan(void);

#endif /* group_test_h */
