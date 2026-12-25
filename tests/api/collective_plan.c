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

/* the plans of collectives, run on host memory in an order picked at random
 * among the ones their waits allow. beside the values: any two steps on the
 * same bytes have an order, and a rank's end comes after all that touch it. */

#include "../../src/api/collective_plan.c"

#include <stdint.h>

enum {
  MAX_RANKS     = 64,
  ELEMENT_BYTES = 8, /* random words, so a rank counted twice or not at all shows */
  SCALE         = 77 /* odd: neither twice nor before the end is the same */
};

#define CHECK(condition)                                                      \
  do {                                                                        \
    if (!(condition)) {                                                       \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);         \
      return false;                                                           \
    }                                                                         \
  } while (0)

typedef struct Touch {
  uint64_t begin;
  uint64_t end;
  uint32_t step;
  bool     write;
} Touch;

typedef struct Memory {
  uint64_t *words;
  Touch    *touches;
  uint64_t  base[3]; /* of each space, in bytes */
  uint64_t  size;
  uint32_t  touchCount;
} Memory;

static uint64_t randomState = 0x9e3779b97f4a7c15u;

static uint64_t
randomNext(void) {
  uint64_t value;

  value  = (randomState += UINT64_C(0x9e3779b97f4a7c15));
  value  = (value ^ value >> 30u) * UINT64_C(0xbf58476d1ce4e5b9);
  value  = (value ^ value >> 27u) * UINT64_C(0x94d049bb133111eb);

  return value ^ value >> 31u;
}

/* what the rank gives at the element of the block */
static uint64_t
element(uint32_t rank, uint64_t index) {
  uint64_t value;

  value = ((uint64_t)rank << 40u) + index + 1u;
  value = (value ^ value >> 33u) * UINT64_C(0xff51afd7ed558ccd);
  value = (value ^ value >> 33u) * UINT64_C(0xc4ceb9fe1a85ec53);

  return value ^ value >> 33u;
}

static uint64_t
address(const Memory *memory, const GPUCollectiveRef *ref) {
  return memory[ref->rank].base[ref->space] + ref->offset;
}

static bool
createMemory(const GPUCollectivePlanInfo *info, const GPUCollectivePlan *plan, uint32_t rank, Memory *memory) {
  uint64_t srcSize;
  uint64_t dstSize;
  uint64_t i;

  srcSize = info->blockBytes * (info->op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? info->rankCount : 1u);
  dstSize = info->blockBytes * (info->op == GPU_COLLECTIVE_ALL_GATHER_EXT ? info->rankCount : 1u);

  memory->base[GPU_COLLECTIVE_SPACE_DST]     = srcSize;
  memory->base[GPU_COLLECTIVE_SPACE_SCRATCH] = srcSize + dstSize;
  memory->size                               = srcSize + dstSize + plan->scratchBytes;

  if (info->inPlace >> rank & 1u) {
    if (info->op == GPU_COLLECTIVE_ALL_GATHER_EXT) {
      memory->base[GPU_COLLECTIVE_SPACE_SRC] = srcSize + rank * info->blockBytes;
    } else if (info->op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT) {
      memory->base[GPU_COLLECTIVE_SPACE_DST] = rank * info->blockBytes;
    } else {
      memory->base[GPU_COLLECTIVE_SPACE_SRC] = srcSize;
    }
  }

  CHECK(memory->words = malloc(memory->size));
  CHECK(memory->touches = malloc((plan->refCount + 1u) * sizeof(*memory->touches)));
  memset(memory->words, 0xcd, memory->size);

  if (info->op == GPU_COLLECTIVE_BROADCAST_EXT && rank != info->root)
    return true;

  for (i = 0u; i < srcSize / ELEMENT_BYTES; i++) {
    memory->words[memory->base[GPU_COLLECTIVE_SPACE_SRC] / ELEMENT_BYTES + i] = element(rank, i);
  }

  return true;
}

/* by the clocks of the lanes: clocks[step * laneCount + lane] is the last
 * step of the lane it comes after, plus one. a rank's start is a lane too */
static bool
checkOrder(const GPUCollectivePlanInfo *info, const GPUCollectivePlan *plan, Memory *memory) {
  const GPUCollectiveStep *step;
  const GPUCollectiveRef  *ref;
  const Touch             *other;
  uint32_t                *clocks;
  uint32_t                *clock;
  uint32_t                *last;  /* lanes */
  uint32_t                *owner; /* marks */
  uint64_t                 begin;
  uint32_t                 laneCount;
  uint32_t                 mark;
  uint32_t                 i;
  uint32_t                 j;
  uint32_t                 k;
  bool                     covered;
  bool                     write;

  laneCount = plan->rankCount * (GPU_COLLECTIVE_LANES + 1u);
  clocks    = calloc((size_t)plan->stepCount * laneCount + 1u, sizeof(*clocks));
  last      = calloc(laneCount, sizeof(*last));
  owner     = calloc(plan->markCount, sizeof(*owner));
  CHECK(clocks && last && owner);

  for (i = 0u; i < plan->stepCount; i++) {
    step  = &plan->steps[i];
    clock = &clocks[(size_t)i * laneCount];

    if (last[step->lane])
      memcpy(clock, &clocks[(size_t)(last[step->lane] - 1u) * laneCount], laneCount * sizeof(*clock));

    for (j = 0u; j < step->waitCount; j++) {
      mark = plan->waits[step->firstWait + j];
      CHECK(mark < plan->markCount);

      if (mark < plan->rankCount) {
        clock[plan->rankCount * GPU_COLLECTIVE_LANES + mark] = 1u;
        continue;
      }

      /* given before: a mark not made yet would be no wait at all */
      CHECK(owner[mark] > 0u);

      for (k = 0u; k < laneCount; k++) {
        if (clocks[(size_t)(owner[mark] - 1u) * laneCount + k] > clock[k])
          clock[k] = clocks[(size_t)(owner[mark] - 1u) * laneCount + k];
      }
    }

    clock[step->lane] = i + 1u;
    last[step->lane]  = i + 1u;

    if (step->mark != GPU_COLLECTIVE_NO_MARK) {
      CHECK(step->mark >= plan->rankCount && step->mark < plan->markCount && owner[step->mark] == 0u);
      owner[step->mark] = i + 1u;
    }

    for (j = 0u; j < step->sourceCount + step->targetCount; j++) {
      ref   = &plan->refs[step->firstRef + j];
      begin = address(memory, ref);
      write = j >= step->sourceCount;
      CHECK(ref->rank < plan->rankCount && begin + step->size <= memory[ref->rank].size);
      CHECK(clock[plan->rankCount * GPU_COLLECTIVE_LANES + ref->rank] == 1u);

      for (k = 0u; k < memory[ref->rank].touchCount; k++) {
        other = &memory[ref->rank].touches[k];

        if (other->step != i && (write || other->write) && other->begin < begin + step->size && begin < other->end)
          CHECK(clock[plan->steps[other->step].lane] > other->step);
      }
    }

    for (j = 0u; j < step->sourceCount + step->targetCount; j++) {
      ref   = &plan->refs[step->firstRef + j];
      begin = address(memory, ref);
      memory[ref->rank].touches[memory[ref->rank].touchCount++] =
        (Touch){.begin = begin, .end = begin + step->size, .step = i, .write = j >= step->sourceCount};
    }
  }

  for (i = 0u; i < plan->rankCount; i++) {
    for (k = 0u; k < memory[i].touchCount; k++) {
      other   = &memory[i].touches[k];
      covered = false;

      for (j = 0u; j < plan->ends[i].waitCount && !covered; j++) {
        mark    = plan->waits[plan->ends[i].firstWait + j];
        covered = owner[mark] > 0u
                  && clocks[(size_t)(owner[mark] - 1u) * laneCount + plan->steps[other->step].lane] > other->step;
      }

      CHECK(covered);
    }
  }

  GPU__UNUSED(info);
  free(owner);
  free(last);
  free(clocks);

  return true;
}

static bool
checkSteps(const GPUCollectivePlanInfo *info, const GPUCollectivePlan *plan) {
  const GPUCollectiveStep *step;
  const GPUCollectiveRef  *refs;
  uint32_t                 rank;
  uint32_t                 i;
  uint32_t                 j;

  for (i = 0u; i < plan->stepCount; i++) {
    step = &plan->steps[i];
    refs = &plan->refs[step->firstRef];
    rank = step->lane / GPU_COLLECTIVE_LANES;
    CHECK(rank < info->rankCount && step->size > 0u);
    CHECK(step->sourceCount >= 1u && step->sourceCount <= GPU_COLLECTIVE_FAN);
    CHECK(step->targetCount >= 1u && step->targetCount <= GPU_COLLECTIVE_FAN);

    if (!step->kernel) {
      CHECK(step->sourceCount == 1u && step->targetCount == 1u);
      continue;
    }

    CHECK(step->lane % GPU_COLLECTIVE_LANES == 0u && step->size / 2u <= UINT32_MAX);

    for (j = 0u; j < (uint32_t)step->sourceCount + step->targetCount; j++) {
      CHECK(refs[j].offset % GPU_COLLECTIVE_ALIGN == 0u);
      CHECK(refs[j].rank == rank || info->costs[rank * info->rankCount + refs[j].rank] < GPU_COLLECTIVE_FAR);
    }
  }

  return true;
}

static void
runStep(const GPUCollectivePlan *plan, const GPUCollectiveStep *step, Memory *memory) {
  const GPUCollectiveRef *refs;
  uint64_t                sum;
  uint64_t                i;
  uint32_t                j;

  refs = &plan->refs[step->firstRef];

  for (i = 0u; i < step->size / ELEMENT_BYTES; i++) {
    sum = 0u;

    for (j = 0u; j < step->sourceCount; j++) {
      sum += memory[refs[j].rank].words[address(memory, &refs[j]) / ELEMENT_BYTES + i];
    }

    sum *= step->last ? SCALE : 1u;

    for (; j < (uint32_t)step->sourceCount + step->targetCount; j++) {
      memory[refs[j].rank].words[address(memory, &refs[j]) / ELEMENT_BYTES + i] = sum;
    }
  }
}

/* any lane whose next step has all its waits, until none is left */
static bool
runPlan(const GPUCollectivePlan *plan, Memory *memory) {
  uint32_t *lanes; /* each lane's steps, one list after the other */
  uint32_t *next;
  uint32_t *end;
  uint8_t  *marked;
  uint32_t  laneCount;
  uint32_t  done;
  uint32_t  lane;
  uint32_t  first;
  uint32_t  i;
  uint32_t  j;
  bool      ready;

  laneCount = plan->rankCount * GPU_COLLECTIVE_LANES;
  lanes     = malloc((plan->stepCount + 1u) * sizeof(*lanes));
  next      = calloc(laneCount + 1u, sizeof(*next));
  end       = calloc(laneCount, sizeof(*end));
  marked    = calloc(plan->markCount, 1u);
  CHECK(lanes && next && end && marked);
  memset(marked, 1, plan->rankCount);

  for (i = 0u; i < plan->stepCount; i++) {
    next[plan->steps[i].lane + 1u]++;
  }

  for (i = 0u; i < laneCount; i++) {
    next[i + 1u] += next[i];
    end[i]        = next[i];
  }

  for (i = 0u; i < plan->stepCount; i++) {
    lanes[end[plan->steps[i].lane]++] = i;
  }

  for (done = 0u; done < plan->stepCount; done++) {
    first = (uint32_t)(randomNext() % laneCount);
    ready = false;
    lane  = 0u;

    for (i = 0u; i < laneCount && !ready; i++) {
      lane  = (first + i) % laneCount;
      ready = next[lane] < end[lane];

      for (j = 0u; ready && j < plan->steps[lanes[next[lane]]].waitCount; j++) {
        ready = marked[plan->waits[plan->steps[lanes[next[lane]]].firstWait + j]];
      }
    }

    CHECK(ready);
    i = lanes[next[lane]++];
    runStep(plan, &plan->steps[i], memory);

    if (plan->steps[i].mark != GPU_COLLECTIVE_NO_MARK)
      marked[plan->steps[i].mark] = 1u;
  }

  free(marked);
  free(end);
  free(next);
  free(lanes);

  return true;
}

/* an exchange by hand, twice: all ranks send, then all take. every rank finds
 * each one's values where its kernel looks for them, slot after slot from the
 * start of its own scratch, and no two ranks nor turns share a line */
static bool
checkExchange(const GPUCollectivePlanInfo *info, const GPUCollectivePlan *plan, Memory *memory) {
  const GPUCollectiveStep *step;
  const GPUCollectiveRef  *refs;
  uint8_t                 *seen; /* a rank's scratch, by lines */
  uint64_t                 turn;
  uint64_t                 used;
  uint64_t                 begin;
  uint64_t                 value;
  uint64_t                 i;
  uint32_t                 rank;
  uint32_t                 other;
  uint32_t                 t;

  turn = plan->slotBytes * plan->rankCount;
  used = (info->blockBytes + 11u) / 12u * 16u;
  CHECK(plan->stepCount == info->rankCount && plan->waitCount == 0u && plan->scratchBytes == 2u * turn);
  CHECK(plan->slotBytes % 256u == 0u && used <= plan->slotBytes);
  CHECK(seen = calloc((size_t)info->rankCount, (size_t)(plan->scratchBytes / 256u)));

  for (t = 0u; t < 2u; t++) {
    for (rank = 0u; rank < info->rankCount; rank++) {
      step = &plan->steps[rank];
      refs = &plan->refs[step->firstRef];
      CHECK(step->lane == rank * GPU_COLLECTIVE_LANES && step->kernel && step->last && step->waitCount == 0u);
      CHECK(step->size == info->blockBytes && step->mark == GPU_COLLECTIVE_NO_MARK && step->sourceCount == 1u);
      CHECK(step->targetCount == info->rankCount + 1u && plan->ends[rank].waitCount == 0u);
      CHECK(refs[0].rank == rank && refs[0].space == GPU_COLLECTIVE_SPACE_SRC && refs[0].offset == 0u);
      CHECK(refs[1].rank == rank && refs[1].space == GPU_COLLECTIVE_SPACE_DST && refs[1].offset == 0u);

      for (other = 0u; other < info->rankCount; other++) {
        CHECK(refs[2u + other].rank == other && refs[2u + other].space == GPU_COLLECTIVE_SPACE_SCRATCH);
        begin = refs[2u + other].offset + t * turn;
        CHECK(begin + used <= plan->scratchBytes);

        if (other == rank) {
          CHECK(refs[2u + other].offset == 0u);
          continue;
        }

        for (i = begin / 256u; i < (begin + used + 255u) / 256u; i++) {
          CHECK(!seen[other * (plan->scratchBytes / 256u) + i]);
          seen[other * (plan->scratchBytes / 256u) + i] = 1u;
        }

        for (i = 0u; i < info->blockBytes / ELEMENT_BYTES; i++) {
          memory[other].words[(memory[other].base[GPU_COLLECTIVE_SPACE_SCRATCH] + begin) / ELEMENT_BYTES + i] =
            element(rank, i);
        }
      }
    }

    for (rank = 0u; rank < info->rankCount; rank++) {
      for (i = 0u; i < info->blockBytes / ELEMENT_BYTES; i++) {
        value = 0u;

        for (other = 0u; other < info->rankCount; other++) {
          begin  = memory[rank].base[GPU_COLLECTIVE_SPACE_SCRATCH] + t * turn + other * plan->slotBytes;
          value += other == rank ? element(rank, i) : memory[rank].words[begin / ELEMENT_BYTES + i];
        }

        memory[rank].words[memory[rank].base[GPU_COLLECTIVE_SPACE_DST] / ELEMENT_BYTES + i] = value * SCALE;
      }
    }
  }

  free(seen);

  return true;
}

static uint64_t
expected(const GPUCollectivePlanInfo *info, uint32_t rank, uint64_t index) {
  uint64_t sum;
  uint64_t count;
  uint32_t i;

  count = info->blockBytes / ELEMENT_BYTES;

  if (info->op == GPU_COLLECTIVE_ALL_GATHER_EXT)
    return element((uint32_t)(index / count), index % count);

  if (info->op == GPU_COLLECTIVE_BROADCAST_EXT)
    return element(info->root, index);

  sum = 0u;

  for (i = 0u; i < info->rankCount; i++) {
    sum += element(i, info->op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? rank * count + index : index);
  }

  /* a group of one has nothing to reduce */
  return info->rankCount > 1u ? sum * SCALE : sum;
}

/* whether AUTO exchanges, at the sizes and between the devices it is for */
static bool
checkChoice(void) {
  GPUCollectivePlanInfo info       = {0};
  GPUCollectivePlan     plan;
  uint32_t              costs[81];
  uint32_t              i;
  uint32_t              ranks;

  for (i = 0u; i < 81u; i++) {
    costs[i] = 5u;
  }

  info.costs    = costs;
  info.fabric   = true;
  info.exchange = true;

  for (ranks = 2u; ranks <= 9u; ranks++) {
    info.rankCount  = ranks;
    info.blockBytes = (2u << 20) / ranks & ~7u;
    CHECK(collectivePlan(&info, &plan) == GPU_OK);
    CHECK((plan.algorithm == GPU_COLLECTIVE_EXCHANGE_EXT) == (ranks <= 8u));
    collectivePlanFree(&plan);
    info.blockBytes += 8u;
    CHECK(collectivePlan(&info, &plan) == GPU_OK && plan.algorithm == GPU_COLLECTIVE_DIRECT_EXT);
    collectivePlanFree(&plan);
  }

  info.rankCount  = 4u;
  info.blockBytes = 4096u;
  info.chunkBytes = 2048u;
  CHECK(collectivePlan(&info, &plan) == GPU_OK && plan.algorithm == GPU_COLLECTIVE_DIRECT_EXT);
  collectivePlanFree(&plan);
  info.chunkBytes = 0u;
  costs[6]        = GPU_COLLECTIVE_LINK + 1u;
  CHECK(collectivePlan(&info, &plan) == GPU_OK && plan.algorithm == GPU_COLLECTIVE_DIRECT_EXT);
  collectivePlanFree(&plan);
  info.algorithm = GPU_COLLECTIVE_EXCHANGE_EXT;
  CHECK(collectivePlan(&info, &plan) == GPU_ERROR_UNSUPPORTED);
  costs[6]        = 5u;
  info.blockBytes = 4098u;
  CHECK(collectivePlan(&info, &plan) == GPU_ERROR_UNSUPPORTED);
  info.blockBytes = (4u << 20) + 4u;
  CHECK(collectivePlan(&info, &plan) == GPU_ERROR_UNSUPPORTED);
  info.blockBytes = 4u << 20;
  CHECK(collectivePlan(&info, &plan) == GPU_OK && plan.algorithm == GPU_COLLECTIVE_EXCHANGE_EXT);
  collectivePlanFree(&plan);
  info.exchange = false;
  CHECK(collectivePlan(&info, &plan) == GPU_ERROR_UNSUPPORTED);

  return true;
}

static bool
checkPlan(const GPUCollectivePlanInfo *info, GPUResult expectedResult, uint32_t *outSteps) {
  GPUCollectivePlan plan;
  Memory            memory[MAX_RANKS] = {0};
  uint64_t          count;
  uint64_t          i;
  uint32_t          rank;

  CHECK(collectivePlan(info, &plan) == expectedResult);

  if (expectedResult != GPU_OK)
    return true;

  *outSteps += plan.stepCount;
  count      = info->blockBytes / ELEMENT_BYTES * (info->op == GPU_COLLECTIVE_ALL_GATHER_EXT ? info->rankCount : 1u);

  for (rank = 0u; rank < info->rankCount; rank++) {
    CHECK(createMemory(info, &plan, rank, &memory[rank]));
  }

  if (plan.algorithm == GPU_COLLECTIVE_EXCHANGE_EXT) {
    CHECK(checkExchange(info, &plan, memory));
  } else {
    CHECK(checkSteps(info, &plan));
    CHECK(checkOrder(info, &plan, memory));
    CHECK(runPlan(&plan, memory));
  }

  for (rank = 0u; rank < info->rankCount; rank++) {
    for (i = 0u; i < count; i++) {
      CHECK(memory[rank].words[memory[rank].base[GPU_COLLECTIVE_SPACE_DST] / ELEMENT_BYTES + i]
            == expected(info, rank, i));
    }

    free(memory[rank].touches);
    free(memory[rank].words);
  }

  collectivePlanFree(&plan);

  return true;
}

int
main(void) {
  static const uint32_t rankCounts[] = {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 16u, 17u, 64u};
  static const uint32_t elements[]   = {1u, 2u, 31u, 130u, 1026u};
  GPUCollectivePlanInfo info         = {0};
  uint32_t             *costs;
  GPUResult             result;
  uint32_t              planCount;
  uint32_t              stepCount;
  uint32_t              n;
  uint32_t              e;
  uint32_t              i;
  uint32_t              round;
  uint32_t              kind;
  uint32_t              op;
  uint32_t              algorithm;
  uint32_t              exchangeCount;
  bool                  apart;
  bool                  linked;

  if (!checkChoice())
    return 1;

  exchangeCount = 0u;
  planCount     = 0u;
  stepCount     = 0u;

  if (!(costs = malloc(MAX_RANKS * MAX_RANKS * sizeof(*costs))))
    return 1;

  info.costs = costs;

  for (n = 0u; n < sizeof(rankCounts) / sizeof(rankCounts[0]); n++) {
    /* all alike, each its own, some out of reach, all of them, all but in each half */
    for (kind = 0u; kind < 5u; kind++) {
      info.rankCount = rankCounts[n];
      apart          = false;
      linked         = true;

      for (i = 0u; i < info.rankCount * info.rankCount; i++) {
        costs[i] = i % (info.rankCount + 1u) == 0u ? 0u : kind == 0u ? 5u : 1u + (uint32_t)(randomNext() % 200u);

        if (costs[i] > 0u
            && ((kind == 2u && randomNext() % 4u == 0u) || kind == 3u
                || (kind == 4u && (i / info.rankCount < info.rankCount / 2u)
                                    != (i % info.rankCount < info.rankCount / 2u)))) {
          costs[i] += GPU_COLLECTIVE_FAR;
          apart     = true;
        }

        linked = linked && costs[i] <= GPU_COLLECTIVE_LINK;
      }

      for (op = 0u; op < 4u; op++) {
        for (algorithm = 0u; algorithm < 5u; algorithm++) {
          if (algorithm == GPU_COLLECTIVE_LIBRARY_EXT)
            continue;

          for (e = 0u; e < sizeof(elements) / sizeof(elements[0]); e++) {
            for (round = 0u; round < 4u; round++) {
              /* many ranks have many steps: a few of their plans will do */
              if (rankCounts[n] > 16u && (e != 3u || round % 3u != 0u))
                continue;

              info.op         = (GPUCollectiveOpEXT)op;
              info.algorithm  = (GPUCollectiveAlgorithmEXT)algorithm;
              info.blockBytes = elements[e] * ELEMENT_BYTES * (op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? 2u : 1u);
              info.chunkBytes = round % 2u == 0u ? 0u : 256u << randomNext() % 4u;
              info.inPlace    = round < 2u ? 0u : randomNext();
              info.root       = (uint32_t)(randomNext() % info.rankCount);
              info.fabric     = randomNext() % 2u == 0u;
              info.kernelCopy = info.blockBytes % 16u == 0u && randomNext() % 2u == 0u;
              info.exchange   = randomNext() % 4u != 0u;
              result          = apart && algorithm == GPU_COLLECTIVE_DIRECT_EXT
                                && (op == GPU_COLLECTIVE_ALL_REDUCE_EXT || op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT)
                                  ? GPU_ERROR_UNSUPPORTED : GPU_OK;

              if (algorithm == GPU_COLLECTIVE_EXCHANGE_EXT && info.rankCount > 1u) {
                result = info.exchange && linked && op == GPU_COLLECTIVE_ALL_REDUCE_EXT && info.rankCount <= 8u
                           ? GPU_OK : GPU_ERROR_UNSUPPORTED;
                exchangeCount += result == GPU_OK ? 1u : 0u;
              }

              planCount++;

              if (!checkPlan(&info, result, &stepCount)) {
                fprintf(stderr,
                        "ranks %u, ways %u, op %u, algorithm %u, block %llu, chunk %llu, in place %llx, root %u\n",
                        info.rankCount,
                        kind,
                        op,
                        algorithm,
                        (unsigned long long)info.blockBytes,
                        (unsigned long long)info.chunkBytes,
                        (unsigned long long)info.inPlace,
                        info.root);
                return 1;
              }
            }
          }
        }
      }
    }
  }

  free(costs);
  printf("%u plans, %u of them exchanges, %u steps ok\n", planCount, exchangeCount, stepCount);

  return 0;
}
