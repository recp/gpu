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

#include "collective_plan.h"
#include "device_group_internal.h"

enum {
  PLAN_NONE            = UINT32_MAX,
  PLAN_KERNEL_LANE     = 0u,
  PLAN_COPY_LANE       = 1u,
  PLAN_BLOCK_ALIGN     = 256u,
  PLAN_SMALL_BLOCK     = 64u << 10, /* an all-reduce's blocks aren't cut finer */
  PLAN_SMALL_TOTAL     = 1u << 20,  /* few steps are worth more than the best links */
  PLAN_KERNEL_BLOCK    = 1u << 20,  /* up to here a kernel hands its block out itself */
  PLAN_EXCHANGE_BLOCK  = 4u << 20,  /* the most an exchange takes */
  PLAN_EXCHANGE_TOTAL  = 2u << 20,  /* ... of all ranks together, where it is the best: each sends to every other */
  PLAN_MIN_CHUNK       = 256u << 10,
  PLAN_MAX_CHUNK       = 1u << 30,
  PLAN_FABRIC_INFLIGHT = 4u << 20, /* what a link moves while a step is started */
  PLAN_BUS_INFLIGHT    = 512u << 10,
  PLAN_MAX_AFTER       = 2u
};

typedef struct Planner {
  const GPUCollectivePlanInfo *info;
  GPUCollectivePlan           *plan;
  uint64_t                    *starts;  /* each step's: a bit for every rank whose start it comes after */
  uint32_t                    *last;    /* each lane's last step, plus one */
  uint32_t                    *seen;    /* [lane * laneCount + other]: the other's last step it waited for, plus one */
  uint32_t                    *touched; /* [rank * laneCount + lane]: its last step on the rank's memory, plus one */
  uint32_t                     laneCount;
  uint32_t                     startCapacity;
  uint32_t                     stepCapacity;
  uint32_t                     refCapacity;
  uint32_t                     waitCapacity;
  bool                         failed;
} Planner;

/* a step to add */
typedef struct PlanStep {
  GPUCollectiveRef refs[GPU_COLLECTIVE_FAN * 2u];
  uint64_t         size;
  uint32_t         after[PLAN_MAX_AFTER]; /* steps, or PLAN_NONE */
  uint32_t         rank;
  uint32_t         lane;
  uint32_t         sourceCount;
  uint32_t         targetCount;
  bool             kernel;
  bool             last;
} PlanStep;

static inline GPUCollectiveRef
planRef(uint32_t rank, GPUCollectiveSpace space, uint64_t offset) {
  return (GPUCollectiveRef){.offset = offset, .rank = rank, .space = (uint32_t)space};
}

static inline uint64_t
planRound(uint64_t size, uint64_t step) {
  return (size + step - 1u) / step * step;
}

static bool
planReserve(void **items, uint32_t *capacity, uint32_t count, size_t itemSize) {
  void    *grown;
  uint32_t next;

  if (count <= *capacity)
    return true;

  next = *capacity ? *capacity : 64u;

  while (next < count) {
    if (next > UINT32_MAX / 2u)
      return false;
    next *= 2u;
  }

  if (!(grown = realloc(*items, next * itemSize)))
    return false;

  *items    = grown;
  *capacity = next;

  return true;
}

static void
planWait(Planner *planner, uint32_t mark) {
  GPUCollectivePlan *plan;

  plan = planner->plan;

  if (!planReserve((void **)&plan->waits, &planner->waitCapacity, plan->waitCount + 1u, sizeof(*plan->waits))) {
    planner->failed = true;
    return;
  }

  plan->waits[plan->waitCount++] = mark;
}

static uint32_t
planMark(GPUCollectivePlan *plan, uint32_t step) {
  if (plan->steps[step].mark == GPU_COLLECTIVE_NO_MARK)
    plan->steps[step].mark = plan->markCount++;

  return plan->steps[step].mark;
}

/* it waits for the steps it comes after, and for the start of every rank
 * whose memory it touches; not for what its lane, or a step it waits for,
 * has waited for already */
static uint32_t
planAdd(Planner *planner, const PlanStep *add) {
  GPUCollectivePlan *plan;
  GPUCollectiveStep *step;
  uint64_t           starts;
  uint32_t           refCount;
  uint32_t           index;
  uint32_t           after;
  uint32_t           lane;
  uint32_t           other;
  uint32_t           rank;
  uint32_t           i;

  plan     = planner->plan;
  index    = plan->stepCount;
  refCount = add->sourceCount + add->targetCount;
  lane     = add->rank * GPU_COLLECTIVE_LANES + add->lane;

  if (planner->failed
      || !planReserve((void **)&plan->steps, &planner->stepCapacity, index + 1u, sizeof(*plan->steps))
      || !planReserve((void **)&planner->starts, &planner->startCapacity, index + 1u, sizeof(*planner->starts))
      || !planReserve((void **)&plan->refs, &planner->refCapacity, plan->refCount + refCount, sizeof(*plan->refs))) {
    planner->failed = true;
    return PLAN_NONE;
  }

  starts            = planner->last[lane] ? planner->starts[planner->last[lane] - 1u] : 0u;
  step              = &plan->steps[index];
  step->size        = add->size;
  step->firstRef    = plan->refCount;
  step->firstWait   = plan->waitCount;
  step->mark        = GPU_COLLECTIVE_NO_MARK;
  step->lane        = lane;
  step->sourceCount = (uint8_t)add->sourceCount;
  step->targetCount = (uint8_t)add->targetCount;
  step->kernel      = add->kernel;
  step->last        = add->last;

  for (i = 0u; i < PLAN_MAX_AFTER; i++) {
    after = add->after[i];

    if (after == PLAN_NONE || (other = plan->steps[after].lane) == lane
        || planner->seen[lane * planner->laneCount + other] > after) {
      continue;
    }

    planner->seen[lane * planner->laneCount + other] = after + 1u;
    starts                                          |= planner->starts[after];
    planWait(planner, planMark(plan, after));
  }

  for (i = 0u; i < refCount; i++) {
    plan->refs[plan->refCount++] = add->refs[i];
    rank                         = add->refs[i].rank;

    if (!(starts >> rank & 1u)) {
      starts |= UINT64_C(1) << rank;
      planWait(planner, rank);
    }

    planner->touched[rank * planner->laneCount + lane] = index + 1u;
  }

  planner->starts[index] = starts;
  planner->last[lane]    = index + 1u;
  step->waitCount        = (uint16_t)(plan->waitCount - step->firstWait);
  plan->stepCount++;

  return index;
}

static uint32_t
planCopy(Planner         *planner,
         uint32_t         rank,
         uint32_t         lane,
         GPUCollectiveRef source,
         GPUCollectiveRef target,
         uint64_t         size,
         uint32_t         after,
         uint32_t         afterToo) {
  PlanStep step;

  step.refs[0]     = source;
  step.refs[1]     = target;
  step.size        = size;
  step.after[0]    = after;
  step.after[1]    = afterToo;
  step.rank        = rank;
  step.lane        = lane;
  step.sourceCount = 1u;
  step.targetCount = 1u;
  step.kernel      = false;
  step.last        = false;

  return planAdd(planner, &step);
}

static inline bool
planReaches(const Planner *planner, uint32_t from, uint32_t to) {
  return planner->info->costs[from * planner->info->rankCount + to] < GPU_COLLECTIVE_FAR;
}

/* each hop starts when a chunk of the last one is done, so small chunks start
 * the hops early and large ones cost fewer steps. the best size grows with
 * the square root of the data. */
static uint64_t
planChunk(const GPUCollectivePlanInfo *info, uint64_t size, uint32_t hops) {
  uint64_t chunk;
  uint64_t inflight;

  if (info->chunkBytes)
    return info->chunkBytes < PLAN_MAX_CHUNK ? planRound(info->chunkBytes, PLAN_BLOCK_ALIGN) : PLAN_MAX_CHUNK;

  inflight = info->fabric ? PLAN_FABRIC_INFLIGHT : PLAN_BUS_INFLIGHT;
  chunk    = PLAN_MIN_CHUNK;

  while (chunk < PLAN_MAX_CHUNK && chunk * chunk * 2u / inflight * hops < size) {
    chunk *= 2u;
  }

  return chunk;
}

/* what each rank reduces of an all-reduce */
static uint64_t
planBlock(const GPUCollectivePlanInfo *info) {
  uint64_t block;
  uint64_t least;

  block = (info->blockBytes + info->rankCount - 1u) / info->rankCount;
  least = info->chunkBytes && info->chunkBytes < PLAN_SMALL_BLOCK ? info->chunkBytes : PLAN_SMALL_BLOCK;

  return planRound(block > least ? block : least, PLAN_BLOCK_ALIGN);
}

/* the bytes at offset of a block that starts at base, up to chunk; 0: past its end */
static inline uint64_t
planSize(uint64_t base, uint64_t offset, uint64_t block, uint64_t total, uint64_t chunk) {
  uint64_t end;

  end = base + block < total ? base + block : total;

  return base + offset >= end ? 0u : end - base - offset < chunk ? end - base - offset : chunk;
}

/* a rank's own block into its dst */
static void
planKeep(Planner *planner, uint32_t rank, uint64_t offset) {
  if (planner->info->inPlace >> rank & 1u)
    return;

  (void)planCopy(planner,
                 rank,
                 PLAN_KERNEL_LANE,
                 planRef(rank, GPU_COLLECTIVE_SPACE_SRC, 0u),
                 planRef(rank, GPU_COLLECTIVE_SPACE_DST, offset),
                 planner->info->blockBytes,
                 PLAN_NONE,
                 PLAN_NONE);
}

static bool
planKernelSends(const Planner *planner, uint32_t rank) {
  uint32_t i;

  if (!planner->info->kernelCopy || planner->info->blockBytes > PLAN_KERNEL_BLOCK)
    return false;

  for (i = 0u; i < planner->info->rankCount; i++) {
    if (!planReaches(planner, rank, i))
      return false;
  }

  return true;
}

/* rank's block by a kernel to every rank's dst */
static void
planKernelSend(Planner *planner, uint32_t rank, uint64_t offset) {
  PlanStep step;
  uint32_t count;
  uint32_t i;

  count            = planner->info->rankCount;
  step.refs[0]     = planRef(rank, GPU_COLLECTIVE_SPACE_SRC, 0u);
  step.size        = planner->info->blockBytes;
  step.after[0]    = PLAN_NONE;
  step.after[1]    = PLAN_NONE;
  step.rank        = rank;
  step.lane        = PLAN_KERNEL_LANE;
  step.sourceCount = 1u;
  step.targetCount = 0u;
  step.kernel      = true;
  step.last        = false;

  for (i = planner->info->inPlace >> rank & 1u ? 1u : 0u; i < count; i++) {
    step.refs[1u + step.targetCount++] = planRef((rank + i) % count, GPU_COLLECTIVE_SPACE_DST, offset);

    if (step.targetCount == GPU_COLLECTIVE_FAN || i + 1u == count) {
      (void)planAdd(planner, &step);
      step.targetCount = 0u;
    }
  }
}

/* the block of each rank from first to last to every rank's dst, stride
 * apart. the ranks take turns, so none starts late, and a rank's own is last */
static void
planSend(Planner *planner, uint32_t first, uint32_t last, uint64_t stride) {
  uint32_t count;
  uint32_t rank;
  uint32_t i;

  count = planner->info->rankCount;

  for (rank = first; rank <= last && planKernelSends(planner, rank); rank++) {}

  if (rank > last) {
    for (rank = first; rank <= last; rank++) {
      planKernelSend(planner, rank, rank * stride);
    }

    return;
  }

  for (i = 1u; i < count; i++) {
    for (rank = first; rank <= last; rank++) {
      (void)planCopy(planner,
                     rank,
                     PLAN_COPY_LANE + (i - 1u) % (GPU_COLLECTIVE_LANES - 1u),
                     planRef(rank, GPU_COLLECTIVE_SPACE_SRC, 0u),
                     planRef((rank + i) % count, GPU_COLLECTIVE_SPACE_DST, rank * stride),
                     planner->info->blockBytes,
                     PLAN_NONE,
                     PLAN_NONE);
    }
  }

  for (rank = first; rank <= last; rank++) {
    planKeep(planner, rank, rank * stride);
  }
}

/* each rank reduces its own block, from every rank's memory at once, so all
 * links carry data. in an all-reduce it then goes to the others: a small one
 * from the kernel itself, a large one by copies, chunk by chunk */
static void
planDirectReduce(Planner *planner) {
  const GPUCollectivePlanInfo *info;
  PlanStep                     step;
  uint64_t                     block;
  uint64_t                     chunk;
  uint64_t                     offset;
  uint64_t                     base;
  uint64_t                     total;
  uint64_t                     target;
  uint64_t                     size;
  uint32_t                     reduced[GPU_DEVICE_GROUP_MAX_DEVICES];
  uint32_t                     done;
  uint32_t                     rank;
  uint32_t                     i;
  bool                         all;
  bool                         kernel;

  info   = planner->info;
  all    = info->op == GPU_COLLECTIVE_ALL_REDUCE_EXT;
  block  = all ? planBlock(info) : info->blockBytes;
  total  = all ? info->blockBytes : UINT64_MAX;
  kernel = all && info->rankCount <= GPU_COLLECTIVE_FAN && block <= PLAN_KERNEL_BLOCK
           && (!info->chunkBytes || block <= info->chunkBytes);
  chunk  = (all && !kernel) || info->chunkBytes ? planChunk(info, block, 1u) : PLAN_MAX_CHUNK;

  planner->plan->chunkBytes = chunk;
  step.kernel               = true;
  step.lane                 = PLAN_KERNEL_LANE;
  step.after[0]             = PLAN_NONE;
  step.after[1]             = PLAN_NONE;

  for (offset = 0u; offset < block; offset += chunk) {
    for (rank = 0u; rank < info->rankCount; rank++) {
      base          = rank * block;
      reduced[rank] = PLAN_NONE;

      if ((step.size = planSize(base, offset, block, total, chunk)) == 0u)
        continue;

      target    = all ? base + offset : offset;
      step.rank = rank;

      for (done = 0u; done < info->rankCount;) {
        step.sourceCount = 0u;

        if (done > 0u)
          step.refs[step.sourceCount++] = planRef(rank, GPU_COLLECTIVE_SPACE_DST, target);

        while (done < info->rankCount && step.sourceCount < GPU_COLLECTIVE_FAN) {
          step.refs[step.sourceCount++] = planRef((rank + done++) % info->rankCount,
                                                  GPU_COLLECTIVE_SPACE_SRC,
                                                  base + offset);
        }

        for (i = 0u; i < (kernel ? info->rankCount : 1u); i++) {
          step.refs[step.sourceCount + i] = planRef((rank + i) % info->rankCount, GPU_COLLECTIVE_SPACE_DST, target);
        }

        step.targetCount = i;
        step.last        = done == info->rankCount;
        reduced[rank]    = planAdd(planner, &step);
      }
    }

    /* once every rank has its reduction, so none starts late */
    for (rank = 0u; all && !kernel && rank < info->rankCount; rank++) {
      base = rank * block;
      size = planSize(base, offset, block, total, chunk);

      for (i = 1u; size > 0u && i < info->rankCount; i++) {
        (void)planCopy(planner,
                       rank,
                       PLAN_COPY_LANE + (i - 1u) % (GPU_COLLECTIVE_LANES - 1u),
                       planRef(rank, GPU_COLLECTIVE_SPACE_DST, base + offset),
                       planRef((rank + i) % info->rankCount, GPU_COLLECTIVE_SPACE_DST, base + offset),
                       size,
                       reduced[rank],
                       PLAN_NONE);
      }
    }
  }
}

static uint32_t
planCost(const GPUCollectivePlanInfo *info, uint32_t first, uint32_t second) {
  uint32_t there;
  uint32_t back;

  there = info->costs[first * info->rankCount + second];
  back  = info->costs[second * info->rankCount + first];

  return there > back ? there : back;
}

/* the places from first to last the other way around */
static void
planTurn(uint32_t *order, uint32_t first, uint32_t last) {
  uint32_t swap;

  for (; first < last; first++, last--) {
    swap         = order[first];
    order[first] = order[last];
    order[last]  = swap;
  }
}

/* a ring's worst pair, then the sum of all */
static uint64_t
planRingCost(const GPUCollectivePlanInfo *info, const uint32_t *order) {
  uint32_t worst;
  uint32_t sum;
  uint32_t pair;
  uint32_t i;

  worst = 0u;
  sum   = 0u;

  for (i = 0u; i < info->rankCount; i++) {
    pair  = planCost(info, order[i], order[(i + 1u) % info->rankCount]);
    worst = pair > worst ? pair : worst;
    sum  += pair;
  }

  return (uint64_t)worst << 32u | sum;
}

/* a ring over all ranks that starts at first: the nearest one next, then parts
 * of it turned around while that helps */
static void
planOrder(const GPUCollectivePlanInfo *info, uint32_t first, uint32_t *order) {
  uint64_t cost;
  uint64_t best;
  uint32_t count;
  uint32_t nearest;
  uint32_t i;
  uint32_t j;
  bool     better;

  count = info->rankCount;

  for (i = 0u; i < count; i++) {
    order[i] = i;
  }

  order[0]     = first;
  order[first] = 0u;

  for (i = 1u; i + 1u < count; i++) {
    nearest = i;

    for (j = i + 1u; j < count; j++) {
      if (planCost(info, order[i - 1u], order[j]) < planCost(info, order[i - 1u], order[nearest]))
        nearest = j;
    }

    j              = order[i];
    order[i]       = order[nearest];
    order[nearest] = j;
  }

  best = planRingCost(info, order);

  do {
    better = false;

    for (i = 1u; i + 1u < count; i++) {
      for (j = i + 1u; j < count; j++) {
        planTurn(order, i, j);

        if ((cost = planRingCost(info, order)) < best) {
          best   = cost;
          better = true;
        } else {
          planTurn(order, i, j);
        }
      }
    }
  } while (better);
}

/* every block goes around the ring, to all the ranks that don't have it.
 * reduced: an all-reduce's last reductions, [chunk * rankCount + place] */
static void
planRingPass(Planner *planner, const uint32_t *order, uint64_t block, uint64_t chunk, const uint32_t *reduced) {
  const GPUCollectivePlanInfo *info;
  uint32_t                    *sent;
  uint64_t                     base;
  uint64_t                     offset;
  uint64_t                     size;
  uint64_t                     total;
  uint32_t                     chunkCount;
  uint32_t                     count;
  uint32_t                     hop;
  uint32_t                     c;
  uint32_t                     place;
  uint32_t                     home;
  uint32_t                     after;

  info       = planner->info;
  count      = info->rankCount;
  chunkCount = (uint32_t)((block + chunk - 1u) / chunk);
  total      = reduced ? info->blockBytes : UINT64_MAX;

  if (!(sent = malloc((size_t)chunkCount * count * 2u * sizeof(*sent)))) {
    planner->failed = true;
    return;
  }

  for (hop = 0u; hop + 1u < count; hop++) {
    for (c = 0u; c < chunkCount; c++) {
      for (place = 0u; place < count; place++) {
        home   = (place + count - hop) % count;
        base   = (reduced ? home : order[home]) * block;
        offset = (uint64_t)c * chunk;
        size   = planSize(base, offset, block, total, chunk);
        after  = hop > 0u ? sent[((hop - 1u) % 2u * chunkCount + c) * count + (place + count - 1u) % count]
                          : reduced ? reduced[c * count + place] : PLAN_NONE;

        sent[(hop % 2u * chunkCount + c) * count + place] =
          size == 0u ? PLAN_NONE
                     : planCopy(planner,
                                order[place],
                                PLAN_COPY_LANE,
                                hop == 0u && !reduced
                                  ? planRef(order[place], GPU_COLLECTIVE_SPACE_SRC, offset)
                                  : planRef(order[place], GPU_COLLECTIVE_SPACE_DST, base + offset),
                                planRef(order[(place + 1u) % count], GPU_COLLECTIVE_SPACE_DST, base + offset),
                                size,
                                after,
                                PLAN_NONE);
      }
    }
  }

  free(sent);
}

/* a block starts at the place after its home and is reduced at each place on
 * the way back there. what is on the way lies in the dst of an all-reduce,
 * and in scratch otherwise; what a kernel can't reach is copied to scratch
 * first. a scratch slot is used again two hops later */
static void
planRingReduce(Planner *planner, const uint32_t *order) {
  const GPUCollectivePlanInfo *info;
  uint32_t                    *reduced; /* [(hop % 3 * chunkCount + chunk) * count + place] */
  uint32_t                    *moved;
  PlanStep                     step;
  GPUCollectiveRef             part;
  uint64_t                     block;
  uint64_t                     chunk;
  uint64_t                     base;
  uint64_t                     offset;
  uint64_t                     total;
  uint64_t                     parts; /* where the copied ones start in scratch */
  uint32_t                     chunkCount;
  uint32_t                     count;
  uint32_t                     hop;
  uint32_t                     c;
  uint32_t                     place;
  uint32_t                     home;
  uint32_t                     previous;
  uint32_t                     next;
  uint32_t                     now;
  uint32_t                     then;   /* a hop before */
  uint32_t                     before; /* two of them */
  bool                         all;
  bool                         apart;

  info       = planner->info;
  count      = info->rankCount;
  all        = info->op == GPU_COLLECTIVE_ALL_REDUCE_EXT;
  block      = all ? planBlock(info) : info->blockBytes;
  total      = all ? info->blockBytes : UINT64_MAX;
  chunk      = planChunk(info, block, 1u);
  chunkCount = (uint32_t)((block + chunk - 1u) / chunk);
  parts      = all ? 0u : 2u * planRound(block, PLAN_BLOCK_ALIGN);
  apart      = false;

  planner->plan->chunkBytes = chunk;

  if (!(reduced = malloc((size_t)chunkCount * count * 6u * sizeof(*reduced)))) {
    planner->failed = true;
    return;
  }

  memset(reduced, 0xff, (size_t)chunkCount * count * 6u * sizeof(*reduced));
  moved            = reduced + (size_t)chunkCount * count * 3u;
  step.kernel      = true;
  step.lane        = PLAN_KERNEL_LANE;
  step.sourceCount = 2u;
  step.targetCount = 1u;

  for (hop = 0u; hop + 1u < count; hop++) {
    for (c = 0u; c < chunkCount; c++) {
      now    = (hop % 3u * chunkCount + c) * count;
      then   = ((hop + 2u) % 3u * chunkCount + c) * count;
      before = ((hop + 1u) % 3u * chunkCount + c) * count;
      offset = (uint64_t)c * chunk;

      for (place = 0u; place < count; place++) {
        previous  = (place + count - 1u) % count;
        next      = (place + 1u) % count;
        home      = (place + 2u * count - 2u - hop) % count;
        base      = (all ? home : order[home]) * block;
        step.size = planSize(base, offset, block, total, chunk);
        step.rank = order[place];
        step.last = hop + 2u == count;

        /* past the data's end: its slot still belongs to the one two hops before */
        if (step.size == 0u) {
          reduced[now + place] = reduced[before + place];
          moved[now + place]   = PLAN_NONE;
          continue;
        }

        part = hop == 0u ? planRef(order[previous], GPU_COLLECTIVE_SPACE_SRC, base + offset)
               : all     ? planRef(order[previous], GPU_COLLECTIVE_SPACE_DST, base + offset)
                         : planRef(order[previous],
                                   GPU_COLLECTIVE_SPACE_SCRATCH,
                                   (hop - 1u) % 2u * (parts / 2u) + offset);

        step.after[0] = hop > 0u ? reduced[then + previous] : PLAN_NONE;
        step.after[1] = PLAN_NONE;

        if (!planReaches(planner, step.rank, order[previous])) {
          apart              = true;
          step.refs[0]       = planRef(step.rank,
                                       GPU_COLLECTIVE_SPACE_SCRATCH,
                                       parts + hop % 2u * planRound(block, PLAN_BLOCK_ALIGN) + offset);
          moved[now + place] = planCopy(planner,
                                        order[previous],
                                        PLAN_COPY_LANE,
                                        part,
                                        step.refs[0],
                                        step.size,
                                        step.after[0],
                                        hop > 1u ? reduced[before + place] : PLAN_NONE);
          step.after[0]      = moved[now + place];
          part               = step.refs[0];
        }

        step.refs[0] = part;
        step.refs[1] = planRef(step.rank, GPU_COLLECTIVE_SPACE_SRC, base + offset);
        step.refs[2] = all         ? planRef(step.rank, GPU_COLLECTIVE_SPACE_DST, base + offset)
                       : step.last ? planRef(step.rank, GPU_COLLECTIVE_SPACE_DST, offset)
                                   : planRef(step.rank,
                                             GPU_COLLECTIVE_SPACE_SCRATCH,
                                             hop % 2u * (parts / 2u) + offset);

        /* the slot's last reader */
        if (!all && !step.last && hop > 1u)
          step.after[1] = moved[then + next] != PLAN_NONE ? moved[then + next] : reduced[then + next];

        reduced[now + place] = planAdd(planner, &step);
      }
    }
  }

  if (!all && count > 2u)
    planner->plan->scratchBytes = parts;

  if (apart)
    planner->plan->scratchBytes = parts + (count > 2u ? 2u : 1u) * planRound(block, PLAN_BLOCK_ALIGN);

  if (all && count > 1u)
    planRingPass(planner, order, block, chunk, reduced + (size_t)(count - 2u) % 3u * chunkCount * count);

  free(reduced);
}

/* the root's block from one rank to the next, all of them at once a chunk apart */
static void
planChain(Planner *planner, const uint32_t *order) {
  const GPUCollectivePlanInfo *info;
  uint64_t                     chunk;
  uint64_t                     offset;
  uint64_t                     size;
  uint32_t                     hop;
  uint32_t                     sent;

  info  = planner->info;
  chunk = planChunk(info, info->blockBytes, info->rankCount > 2u ? info->rankCount - 2u : 1u);

  planner->plan->chunkBytes = chunk;

  for (offset = 0u; offset < info->blockBytes; offset += chunk) {
    size = info->blockBytes - offset < chunk ? info->blockBytes - offset : chunk;
    sent = PLAN_NONE;

    for (hop = 0u; hop + 1u < info->rankCount; hop++) {
      sent = planCopy(planner,
                      order[hop],
                      PLAN_COPY_LANE,
                      planRef(order[hop], hop == 0u ? GPU_COLLECTIVE_SPACE_SRC : GPU_COLLECTIVE_SPACE_DST, offset),
                      planRef(order[hop + 1u], GPU_COLLECTIVE_SPACE_DST, offset),
                      size,
                      sent,
                      PLAN_NONE);
    }
  }
}

/* one step for each rank, all of its part: a library takes them together */
static void
planLibrary(Planner *planner) {
  const GPUCollectivePlanInfo *info;
  PlanStep                     step;
  uint32_t                     rank;

  info             = planner->info;
  step.size        = info->blockBytes;
  step.after[0]    = PLAN_NONE;
  step.after[1]    = PLAN_NONE;
  step.lane        = PLAN_KERNEL_LANE;
  step.targetCount = 1u;
  step.kernel      = false;
  step.last        = true;

  for (rank = 0u; rank < info->rankCount; rank++) {
    step.rank        = rank;
    step.sourceCount = 0u;

    if (info->op != GPU_COLLECTIVE_BROADCAST_EXT || rank == info->root)
      step.refs[step.sourceCount++] = planRef(rank, GPU_COLLECTIVE_SPACE_SRC, 0u);

    step.refs[step.sourceCount] = planRef(rank, GPU_COLLECTIVE_SPACE_DST, 0u);
    (void)planAdd(planner, &step);
  }
}

/* one kernel for each rank, and nothing between them that waits: they do */
static void
planExchange(Planner *planner) {
  const GPUCollectivePlanInfo *info;
  GPUCollectivePlan           *plan;
  GPUCollectiveStep           *step;
  GPUCollectiveRef            *refs;
  uint64_t                     units;
  uint32_t                     refCount;
  uint32_t                     rank;
  uint32_t                     i;

  info               = planner->info;
  plan               = planner->plan;
  refCount           = info->rankCount + 2u;
  units              = planRound(info->blockBytes, GPU_COLLECTIVE_WORDS * 4u) / (GPU_COLLECTIVE_WORDS * 4u);
  plan->slotBytes    = planRound(units * GPU_COLLECTIVE_ALIGN, PLAN_BLOCK_ALIGN);
  plan->scratchBytes = plan->slotBytes * info->rankCount * GPU_COLLECTIVE_TURNS;
  plan->steps        = calloc(info->rankCount, sizeof(*plan->steps));
  plan->refs         = calloc((size_t)info->rankCount * refCount, sizeof(*plan->refs));

  if (!plan->steps || !plan->refs) {
    planner->failed = true;
    return;
  }

  plan->stepCount = info->rankCount;
  plan->refCount  = info->rankCount * refCount;

  for (rank = 0u; rank < info->rankCount; rank++) {
    step              = &plan->steps[rank];
    step->size        = info->blockBytes;
    step->firstRef    = rank * refCount;
    step->mark        = GPU_COLLECTIVE_NO_MARK;
    step->lane        = rank * GPU_COLLECTIVE_LANES + PLAN_KERNEL_LANE;
    step->sourceCount = 1u;
    step->targetCount = (uint8_t)(refCount - 1u);
    step->kernel      = true;
    step->last        = true;
    refs              = &plan->refs[step->firstRef];
    refs[0]           = planRef(rank, GPU_COLLECTIVE_SPACE_SRC, 0u);
    refs[1]           = planRef(rank, GPU_COLLECTIVE_SPACE_DST, 0u);

    for (i = 0u; i < info->rankCount; i++) {
      refs[2u + i] = planRef(i, GPU_COLLECTIVE_SPACE_SCRATCH, i == rank ? 0u : rank * plan->slotBytes);
    }
  }
}

/* links between all of them, as a store has to get there soon */
static bool
planExchanges(const GPUCollectivePlanInfo *info) {
  uint32_t i;

  if (!info->exchange || info->op != GPU_COLLECTIVE_ALL_REDUCE_EXT || info->rankCount > GPU_COLLECTIVE_FAN
      || info->blockBytes > PLAN_EXCHANGE_BLOCK || info->blockBytes % sizeof(uint32_t) != 0u) {
    return false;
  }

  for (i = 0u; i < info->rankCount * info->rankCount; i++) {
    if (info->costs[i] > GPU_COLLECTIVE_LINK)
      return false;
  }

  return true;
}

/* how long the busiest way takes for the blocks each algorithm sends over
 * it, two for a pair or 2 * (n - 1) from each rank to the next. links are the
 * pair's own; the bus is one for all of a device's pairs */
static bool
planPrefersRing(const GPUCollectivePlanInfo *info, const uint32_t *order) {
  uint64_t direct;
  uint64_t bus;
  uint64_t ring;
  uint32_t cost;
  uint32_t i;
  uint32_t j;

  direct = 0u;
  ring   = 0u;

  for (i = 0u; i < info->rankCount; i++) {
    bus = 0u;

    for (j = 0u; j < info->rankCount; j++) {
      cost = planCost(info, i, j);

      if (i == j)
        continue;

      if (cost > GPU_COLLECTIVE_LINK) {
        bus += cost;
      } else if (cost > direct) {
        direct = cost;
      }
    }

    direct = bus > direct ? bus : direct;
    cost   = planCost(info, order[i], order[(i + 1u) % info->rankCount]);
    ring   = cost > ring ? cost : ring;
  }

  return ring * (info->rankCount - 1u) < direct;
}

/* every pair alike: nothing is won by choosing between them, and few hops
 * are the best. ways that differ are weighed against a ring over the good
 * ones; but not for a little data. order: the best ring */
static GPUCollectiveAlgorithmEXT
planAlgorithm(const GPUCollectivePlanInfo *info, const uint32_t *order) {
  uint32_t worst;
  uint32_t best;
  uint32_t i;
  uint32_t j;

  if (info->algorithm == GPU_COLLECTIVE_LIBRARY_EXT)
    return info->algorithm;

  if (info->rankCount == 1u)
    return GPU_COLLECTIVE_DIRECT_EXT;

  if (info->algorithm != GPU_COLLECTIVE_AUTO_EXT)
    return info->algorithm;

  if (info->blockBytes * info->rankCount <= PLAN_EXCHANGE_TOTAL
      && (!info->chunkBytes || info->blockBytes <= info->chunkBytes) && planExchanges(info)) {
    return GPU_COLLECTIVE_EXCHANGE_EXT;
  }

  if (info->op == GPU_COLLECTIVE_BROADCAST_EXT)
    return info->blockBytes <= PLAN_SMALL_TOTAL || info->rankCount == 2u ? GPU_COLLECTIVE_DIRECT_EXT
                                                                         : GPU_COLLECTIVE_RING_EXT;

  worst = 0u;
  best  = UINT32_MAX;

  for (i = 0u; i < info->rankCount; i++) {
    for (j = 0u; j < info->rankCount; j++) {
      if (i == j)
        continue;

      worst = planCost(info, i, j) > worst ? planCost(info, i, j) : worst;
      best  = planCost(info, i, j) < best ? planCost(info, i, j) : best;
    }
  }

  if (worst >= GPU_COLLECTIVE_FAR)
    return GPU_COLLECTIVE_RING_EXT;

  return worst == best || info->blockBytes <= PLAN_SMALL_TOTAL || !planPrefersRing(info, order)
           ? GPU_COLLECTIVE_DIRECT_EXT
           : GPU_COLLECTIVE_RING_EXT;
}

/* a lane that ends on the rank's memory after it has waited for this step
 * makes waiting for the step itself needless */
static bool
planCovered(const Planner *planner, uint32_t rank, uint32_t lane, uint32_t step) {
  const uint32_t *touched;
  uint32_t        other;

  touched = &planner->touched[rank * planner->laneCount];

  for (other = 0u; other < planner->laneCount; other++) {
    if (other != lane && touched[other] > 0u && touched[other] == planner->last[other]
        && planner->seen[other * planner->laneCount + lane] >= step) {
      return true;
    }
  }

  return false;
}

static void
planEnds(Planner *planner) {
  GPUCollectivePlan *plan;
  uint32_t           rank;
  uint32_t           lane;
  uint32_t           step;

  plan = planner->plan;

  for (rank = 0u; rank < plan->rankCount; rank++) {
    plan->ends[rank].firstWait = plan->waitCount;

    for (lane = 0u; lane < planner->laneCount; lane++) {
      if ((step = planner->touched[rank * planner->laneCount + lane]) > 0u && !planCovered(planner, rank, lane, step))
        planWait(planner, planMark(plan, step - 1u));
    }

    plan->ends[rank].waitCount = plan->waitCount - plan->ends[rank].firstWait;
  }
}

GPU_HIDE
GPUResult
collectivePlan(const GPUCollectivePlanInfo *info, GPUCollectivePlan *plan) {
  Planner   planner;
  uint32_t *order;
  uint32_t  rank;
  uint32_t  i;

  memset(plan, 0, sizeof(*plan));
  memset(&planner, 0, sizeof(planner));

  planner.info      = info;
  planner.plan      = plan;
  planner.laneCount = info->rankCount * GPU_COLLECTIVE_LANES;
  plan->rankCount   = info->rankCount;
  plan->markCount   = info->rankCount;
  plan->chunkBytes  = info->blockBytes;

  if (!(order = malloc(info->rankCount * sizeof(*order))))
    return GPU_ERROR_OUT_OF_MEMORY;

  planOrder(info, info->op == GPU_COLLECTIVE_BROADCAST_EXT && info->root < info->rankCount ? info->root : 0u, order);
  plan->algorithm = planAlgorithm(info, order);

  if (plan->algorithm == GPU_COLLECTIVE_DIRECT_EXT
      && (info->op == GPU_COLLECTIVE_ALL_REDUCE_EXT || info->op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT)) {
    for (i = 0u; i < info->rankCount * info->rankCount; i++) {
      if (info->costs[i] >= GPU_COLLECTIVE_FAR) {
        free(order);
        return GPU_ERROR_UNSUPPORTED;
      }
    }
  }

  if (plan->algorithm == GPU_COLLECTIVE_EXCHANGE_EXT && !planExchanges(info)) {
    free(order);
    return GPU_ERROR_UNSUPPORTED;
  }

  plan->ends      = calloc(info->rankCount, sizeof(*plan->ends));
  planner.seen    = calloc((size_t)planner.laneCount * planner.laneCount, sizeof(*planner.seen));
  planner.touched = calloc((size_t)planner.laneCount * info->rankCount, sizeof(*planner.touched));
  planner.last    = calloc(planner.laneCount, sizeof(*planner.last));
  planner.failed  = !plan->ends || !planner.seen || !planner.touched || !planner.last;

  if (!planner.failed && plan->algorithm == GPU_COLLECTIVE_LIBRARY_EXT) {
    planLibrary(&planner);
    planEnds(&planner);
  } else if (!planner.failed && plan->algorithm == GPU_COLLECTIVE_EXCHANGE_EXT) {
    planExchange(&planner);
  } else if (!planner.failed) {
    switch (info->op) {
      case GPU_COLLECTIVE_ALL_REDUCE_EXT:
      case GPU_COLLECTIVE_REDUCE_SCATTER_EXT:
        if (plan->algorithm == GPU_COLLECTIVE_RING_EXT) {
          planRingReduce(&planner, order);
        } else if (info->rankCount == 1u) {
          planKeep(&planner, 0u, 0u);
        } else {
          planDirectReduce(&planner);
        }
        break;

      case GPU_COLLECTIVE_ALL_GATHER_EXT:
        if (plan->algorithm == GPU_COLLECTIVE_DIRECT_EXT) {
          planSend(&planner, 0u, info->rankCount - 1u, info->blockBytes);
          break;
        }

        plan->chunkBytes = planChunk(info, info->blockBytes, 1u);
        planRingPass(&planner, order, info->blockBytes, plan->chunkBytes, NULL);

        for (rank = 0u; rank < info->rankCount; rank++) {
          planKeep(&planner, rank, rank * info->blockBytes);
        }
        break;

      case GPU_COLLECTIVE_BROADCAST_EXT:
        if (plan->algorithm == GPU_COLLECTIVE_DIRECT_EXT) {
          planSend(&planner, info->root, info->root, 0u);
          break;
        }

        planChain(&planner, order);
        planKeep(&planner, info->root, 0u);
        break;
    }

    planEnds(&planner);
  }

  free(planner.starts);
  free(planner.last);
  free(planner.touched);
  free(planner.seen);
  free(order);

  if (planner.failed) {
    collectivePlanFree(plan);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  return GPU_OK;
}

GPU_HIDE
void
collectivePlanFree(GPUCollectivePlan *plan) {
  free(plan->ends);
  free(plan->waits);
  free(plan->refs);
  free(plan->steps);
  memset(plan, 0, sizeof(*plan));
}
