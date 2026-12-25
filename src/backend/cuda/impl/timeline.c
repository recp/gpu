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

/* a timeline of events. a signal records an event of the signalling device;
 * a wait makes a stream wait for the first record that reached its value, on
 * any device, with no host in between. a stream waits only for what was
 * recorded before, so a value has to be submitted before it is waited for. */

#include "../group.h"

enum {
  CUDA_TIMELINE_NONE             = UINT32_MAX,
  CUDA_TIMELINE_INITIAL_CAPACITY = 16u
};

typedef struct GPUCudaTimelinePoint {
  CUevent  event;
  uint64_t value;
  uint32_t device; /* whose context the event is of */
  uint32_t next;
  bool     promised; /* its event isn't recorded yet and says nothing */
} GPUCudaTimelinePoint;

struct GPUCudaTimeline {
  GPUCUDA              *driver;
  GPUCudaTimelinePoint *points;
  uint64_t              submitted; /* the last value a submit signals */
  uint64_t              reached;   /* the last one seen done */
  GPUCudaLock           lock;
  uint32_t              pointCount;
  uint32_t              pointCapacity;
  uint32_t              head; /* the points in use, in the order of their values */
  uint32_t              tail;
  uint32_t              deviceCount;
  uint32_t              refCount;
  uint32_t              freePoints[]; /* each device's */
};

/* one for all timelines: the one waited for may be gone when who waits wakes up */
static struct {
  GPUCudaLock lock;
#if defined(_WIN32) || defined(WIN32)
  CONDITION_VARIABLE kept;
#else
  pthread_cond_t kept;
#endif
  uint64_t turn;
} cudaPromises = {
  .lock = CUDA_LOCK_INIT,
#if defined(_WIN32) || defined(WIN32)
  .kept = CONDITION_VARIABLE_INIT
#else
  .kept = PTHREAD_COND_INITIALIZER
#endif
};

GPUCudaTimeline*
cuda_createTimeline(GPUCUDA *driver, uint32_t count, uint64_t initialValue) {
  GPUCudaTimeline *timeline;
  uint32_t         i;

  if (!(timeline = calloc(1, sizeof(*timeline) + count * sizeof(timeline->freePoints[0]))))
    return NULL;

  if (!cuda_lockInit(&timeline->lock)) {
    free(timeline);
    return NULL;
  }

  timeline->driver      = driver;
  timeline->submitted   = initialValue;
  timeline->reached     = initialValue;
  timeline->head        = CUDA_TIMELINE_NONE;
  timeline->tail        = CUDA_TIMELINE_NONE;
  timeline->deviceCount = count;
  timeline->refCount    = count;

  for (i = 0u; i < count; i++) {
    timeline->freePoints[i] = CUDA_TIMELINE_NONE;
  }

  return timeline;
}

/* the points done go back to their devices */
static void
cuda__retirePoints(GPUCudaTimeline *timeline) {
  GPUCudaTimelinePoint *point;
  uint32_t              index;

  while ((index = timeline->head) != CUDA_TIMELINE_NONE) {
    point = &timeline->points[index];

    if (point->promised || (point->event && timeline->driver->eventQuery(point->event) != CUDA_SUCCESS))
      return;

    timeline->reached = point->value;
    timeline->head    = point->next;

    if (timeline->head == CUDA_TIMELINE_NONE)
      timeline->tail = CUDA_TIMELINE_NONE;

    if (point->event) {
      point->next                         = timeline->freePoints[point->device];
      timeline->freePoints[point->device] = index;
    }
  }
}

void
cuda_releaseTimeline(GPUCudaTimeline *timeline, GPUDeviceCuda *device, uint32_t index) {
  GPUCudaTimelinePoint *point;
  uint32_t              refCount;
  uint32_t              i;

  if (!timeline)
    return;

  cuda_lock(&timeline->lock);
  cuda__retirePoints(timeline);

  /* the device may go before the others' handles do: its events with it */
  for (i = 0u; i < timeline->pointCount; i++) {
    point = &timeline->points[i];

    if (point->event && point->device == index && cuda_push(timeline->driver, device->context) == GPU_OK) {
      (void)timeline->driver->eventDestroy(point->event);
      point->event = NULL;
      cuda_pop(timeline->driver);
    }
  }

  refCount = --timeline->refCount;
  cuda_unlock(&timeline->lock);

  if (refCount > 0u)
    return;

  cuda_lockDestroy(&timeline->lock);
  free(timeline->points);
  free(timeline);
}

bool
cuda_timelineSubmitted(GPUCudaTimeline *timeline, uint64_t value) {
  bool submitted;

  cuda_lock(&timeline->lock);
  submitted = value <= timeline->submitted;
  cuda_unlock(&timeline->lock);

  return submitted;
}

bool
cuda_timelineGiven(GPUCudaTimeline *timeline, uint64_t value) {
  uint32_t index;
  bool     given;

  cuda_lock(&timeline->lock);
  index = value > timeline->reached ? timeline->head : CUDA_TIMELINE_NONE;

  while (index != CUDA_TIMELINE_NONE && timeline->points[index].value < value) {
    index = timeline->points[index].next;
  }

  given = index == CUDA_TIMELINE_NONE || !timeline->points[index].promised;
  cuda_unlock(&timeline->lock);

  return given;
}

CUresult
cuda_waitTimeline(GPUCudaTimeline *timeline, CUstream stream, uint64_t value) {
  GPUCudaTimelinePoint *point;
  CUresult              result;
  uint32_t              index;

  if (timeline->deviceCount > 1u)
    cuda_orderLock();

  cuda_lock(&timeline->lock);
  result = value <= timeline->submitted ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;

  if (value > timeline->reached) {
    for (index = timeline->head; index != CUDA_TIMELINE_NONE; index = point->next) {
      point = &timeline->points[index];

      if (point->value >= value) {
        if (point->promised) {
          result = CUDA_ERROR_NOT_READY;
        } else if (point->event) {
          result = timeline->driver->streamWaitEvent(stream, point->event, 0u);
        }
        break;
      }
    }
  }

  cuda_unlock(&timeline->lock);

  if (timeline->deviceCount > 1u)
    cuda_orderUnlock();

  return result;
}

static uint32_t
cuda__takePoint(GPUCudaTimeline *timeline, uint32_t device) {
  GPUCudaTimelinePoint *points;
  uint32_t              capacity;
  uint32_t              index;

  if (timeline->freePoints[device] == CUDA_TIMELINE_NONE)
    cuda__retirePoints(timeline);

  if ((index = timeline->freePoints[device]) != CUDA_TIMELINE_NONE) {
    timeline->freePoints[device] = timeline->points[index].next;
    return index;
  }

  if (timeline->pointCount == timeline->pointCapacity) {
    capacity = timeline->pointCapacity ? timeline->pointCapacity * 2u : CUDA_TIMELINE_INITIAL_CAPACITY;

    if (!(points = realloc(timeline->points, capacity * sizeof(*points))))
      return CUDA_TIMELINE_NONE;

    timeline->points        = points;
    timeline->pointCapacity = capacity;
  }

  index = timeline->pointCount;
  memset(&timeline->points[index], 0, sizeof(timeline->points[index]));

  if (timeline->driver->eventCreate(&timeline->points[index].event, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
    return CUDA_TIMELINE_NONE;

  timeline->points[index].device = device;
  timeline->pointCount++;

  return index;
}

/* stream NULL: a promise */
static CUresult
cuda__addPoint(GPUCudaTimeline *timeline, uint32_t device, CUstream stream, uint64_t value) {
  GPUCudaTimelinePoint *point;
  CUresult              result;
  uint32_t              index;

  cuda_lock(&timeline->lock);

  if (value <= timeline->submitted) {
    cuda_unlock(&timeline->lock);
    return CUDA_ERROR_INVALID_VALUE;
  }

  if ((index = cuda__takePoint(timeline, device)) == CUDA_TIMELINE_NONE) {
    cuda_unlock(&timeline->lock);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }

  point  = &timeline->points[index];
  result = stream ? timeline->driver->eventRecord(point->event, stream) : CUDA_SUCCESS;

  if (result == CUDA_SUCCESS) {
    point->promised     = !stream;
    point->value        = value;
    point->next         = CUDA_TIMELINE_NONE;
    timeline->submitted = value;

    if (timeline->tail != CUDA_TIMELINE_NONE) {
      timeline->points[timeline->tail].next = index;
    } else {
      timeline->head = index;
    }

    timeline->tail = index;
  } else {
    point->next                  = timeline->freePoints[device];
    timeline->freePoints[device] = index;
  }

  cuda_unlock(&timeline->lock);

  return result;
}

CUresult
cuda_signalTimeline(GPUCudaTimeline *timeline, uint32_t device, CUstream stream, uint64_t value) {
  return cuda__addPoint(timeline, device, stream, value);
}

CUresult
cuda_promiseTimeline(GPUCudaTimeline *timeline, uint32_t device, uint64_t value) {
  return cuda__addPoint(timeline, device, NULL, value);
}

CUresult
cuda_keepPromise(GPUCudaTimeline *timeline, CUstream stream, uint64_t value) {
  GPUCudaTimelinePoint *point;
  CUresult              result;
  uint32_t              index;

  cuda_lock(&timeline->lock);
  result = CUDA_ERROR_INVALID_VALUE;

  for (index = timeline->head; index != CUDA_TIMELINE_NONE; index = point->next) {
    point = &timeline->points[index];

    if (point->promised && point->value == value) {
      result          = timeline->driver->eventRecord(point->event, stream);
      point->promised = false;
      break;
    }
  }

  cuda_unlock(&timeline->lock);

  cuda_lock(&cudaPromises.lock);
  cudaPromises.turn++;
#if defined(_WIN32) || defined(WIN32)
  WakeAllConditionVariable(&cudaPromises.kept);
#else
  pthread_cond_broadcast(&cudaPromises.kept);
#endif
  cuda_unlock(&cudaPromises.lock);

  return result;
}

uint64_t
cuda_promiseTurn(void) {
  uint64_t turn;

  cuda_lock(&cudaPromises.lock);
  turn = cudaPromises.turn;
  cuda_unlock(&cudaPromises.lock);

  return turn;
}

void
cuda_awaitPromise(uint64_t turn) {
  cuda_lock(&cudaPromises.lock);

  while (cudaPromises.turn == turn) {
#if defined(_WIN32) || defined(WIN32)
    SleepConditionVariableSRW(&cudaPromises.kept, &cudaPromises.lock, INFINITE, 0u);
#else
    pthread_cond_wait(&cudaPromises.kept, &cudaPromises.lock);
#endif
  }

  cuda_unlock(&cudaPromises.lock);
}
