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

/* the block suballocator: random sizes, alignments and keys placed and
 * freed in random order; no two live ranges meet, each is aligned and inside
 * its block, a block's free ranges are sorted and coalesced and with its
 * live ranges cover it exactly, and trimming keeps the newest block of a key;
 * classes of one memory stay apart and take over each other's empty blocks */

#include "../../../src/api/suballoc_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32) && !defined(WIN32)
#  include <pthread.h>
#  include <time.h>
#endif

#define LIVE_MAX 4096u

typedef struct Live {
  GPUSubAllocation a;
  uint32_t         key;
  uint64_t         alignment;
} Live;

static uint32_t blocksMade, blocksGone;
static uint64_t rng = 0x9e3779b97f4a7c15ull;

static uint64_t
next(void) {
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return rng;
}

static bool
createBlock(void *user, uint32_t key, uint64_t size, uint64_t *outHandle, void **outMapped) {
  (void)user;
  if (key == 7u)
    return false; /* a key whose memory can't be had */
#if !defined(_WIN32) && !defined(WIN32)
  if (key == 5u) { /* a slow driver: the warm-up is still making it when the page asks */
    struct timespec wait = {0, 30000000};
    nanosleep(&wait, NULL);
  }
#endif
  *outHandle = (uint64_t)++blocksMade;
  *outMapped = key == 1u ? malloc((size_t)size) : NULL;
  return true;
}

static void
destroyBlock(void *user, uint32_t key, uint64_t handle, void *mapped) {
  (void)user;
  (void)key;
  (void)handle;
  free(mapped);
  blocksGone++;
}

static int
check(GPUSubAllocator *alloc, Live *live, uint32_t count) {
  uint32_t b, i, j;
  uint64_t covered, inUse;

  for (b = 0u; b < alloc->blockCount; b++) {
    GPUSubBlock *block = alloc->blocks[b];
    covered            = 0u;

    for (i = 0u; i < block->freeCount; i++) {
      if (!block->free[i].size || block->free[i].offset + block->free[i].size > block->size)
        return fprintf(stderr, "suballoc: a free range out of its block\n"), 0;
      if (i && block->free[i - 1u].offset + block->free[i - 1u].size >= block->free[i].offset)
        return fprintf(stderr, "suballoc: free ranges unsorted or not coalesced\n"), 0;
      covered += block->free[i].size;
    }

    inUse = 0u;
    for (i = 0u; i < count; i++) {
      if (live[i].a.block == block)
        inUse += live[i].a.size;
    }

    /* alignment gaps stay free, so free and live cover the block */
    if (covered + inUse != block->size || block->used != inUse)
      return fprintf(stderr, "suballoc: block %u covered %llu of %llu\n", b,
                     (unsigned long long)(covered + inUse), (unsigned long long)block->size), 0;
  }

  for (i = 0u; i < count; i++) {
    if (live[i].a.offset % live[i].alignment || live[i].a.offset + live[i].a.size > live[i].a.block->size
        || live[i].a.block->key != live[i].key)
      return fprintf(stderr, "suballoc: a range misaligned or out of its block\n"), 0;

    for (j = i + 1u; j < count; j++) {
      if (live[i].a.block == live[j].a.block
          && live[i].a.offset < live[j].a.offset + live[j].a.size
          && live[j].a.offset < live[i].a.offset + live[i].a.size)
        return fprintf(stderr, "suballoc: two ranges meet\n"), 0;
    }
  }

  return 1;
}

/* a warm-up's first blocks: a queued key's block serves its allocations and
 * isn't made twice; a failing key reports it; until a key's block is made,
 * its allocations go to the caller at once, waiting for nothing */
#if !defined(_WIN32) && !defined(WIN32)
static void*
makeSlow(void *context) {
  return gpuSubMakeQueued(context) == 1 ? context : NULL;
}
#endif

static uint32_t
blocksOf(const GPUSubAllocator *alloc, uint32_t key) {
  uint32_t i, n;

  for (i = 0u, n = 0u; i < alloc->blockCount; i++)
    n += alloc->blocks[i]->key == key;
  return n;
}

static int
check_warm(const GPUSubAllocatorInfo *info) {
  static const uint32_t four = 4u, five = 5u, six = 6u, seven = 7u;
  GPUSubAllocator       alloc;
  GPUSubAllocation      a;
  uint32_t              made;

  if (!gpuSubInit(&alloc, info))
    return 0;

  made = blocksMade;
  gpuSubQueue(&alloc, &four, 1u);
  if (gpuSubMakeQueued(&alloc) != 1 || blocksMade != made + 1u)
    return fprintf(stderr, "suballoc: a queued block not made\n"), 0;
  gpuSubQueue(&alloc, &four, 1u);
  if (gpuSubMakeQueued(&alloc) != 0 || !gpuSubAllocate(&alloc, 4u, 4096u, 256u, &a)
      || blocksMade != made + 1u || blocksOf(&alloc, 4u) != 1u)
    return fprintf(stderr, "suballoc: a warm block made twice or not used\n"), 0;
  gpuSubFree(&alloc, &a);

  gpuSubQueue(&alloc, &seven, 1u);
  if (gpuSubMakeQueued(&alloc) != -1)
    return fprintf(stderr, "suballoc: a warm block that can't be had was\n"), 0;

  made = blocksMade;
  gpuSubQueue(&alloc, &six, 1u);
  if (gpuSubAllocate(&alloc, 6u, 4096u, 256u, &a) || blocksMade != made || gpuSubMakeQueued(&alloc) != 1
      || !gpuSubAllocate(&alloc, 6u, 4096u, 256u, &a) || blocksMade != made + 1u || blocksOf(&alloc, 6u) != 1u)
    return fprintf(stderr, "suballoc: a queued key's allocation placed or a block made twice\n"), 0;
  gpuSubFree(&alloc, &a);

#if !defined(_WIN32) && !defined(WIN32)
  {
    pthread_t       thread;
    struct timespec soon = {0, 5000000};
    void           *result;
    bool            placedEarly;

    struct timespec t0, t1;

    made = blocksMade;
    gpuSubQueue(&alloc, &five, 1u);
    if (pthread_create(&thread, NULL, makeSlow, &alloc) != 0)
      return 0;
    nanosleep(&soon, NULL);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    placedEarly = gpuSubAllocate(&alloc, 5u, 4096u, 256u, &a);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    pthread_join(thread, &result);
    if (placedEarly || (t1.tv_sec - t0.tv_sec) * 1000000000L + (t1.tv_nsec - t0.tv_nsec) > 10000000L)
      return fprintf(stderr, "suballoc: an allocation during a warm-up waited or was placed\n"), 0;
    if (!result || !gpuSubAllocate(&alloc, 5u, 4096u, 256u, &a) || blocksMade != made + 1u
        || blocksOf(&alloc, 5u) != 1u)
      return fprintf(stderr, "suballoc: %u blocks made for a key being warmed\n", blocksMade - made), 0;
    gpuSubFree(&alloc, &a);
  }
#endif

  gpuSubDestroy(&alloc);
  return 1;
}

/* over maxResourceSize: alone in a block of about its size, taken again by the next of its key that fits and not by
 * one much smaller, another key or a small one; empties passed over kept to the largest block's size; trims */
static int
check_large(const GPUSubAllocatorInfo *base) {
  GPUSubAllocatorInfo info = *base;
  GPUSubAllocator     alloc;
  GPUSubAllocation    a, b, c, small;
  uint64_t            mb = 1u << 20;
  uint32_t            made, gone, i, large;

  info.maxLargeSize = 64u * mb;
  if (!gpuSubInit(&alloc, &info))
    return 1;
  made = blocksMade;
  gone = blocksGone;

  if (gpuSubAllocate(&alloc, 0u, 65u * mb, 256u, &a) || a.block)
    return fprintf(stderr, "suballoc: over maxLargeSize placed\n"), 1;

  if (!gpuSubAllocate(&alloc, 0u, 3u * mb - 5u, 4096u, &a) || !a.block->large || a.offset || a.block->size != 3u * mb)
    return fprintf(stderr, "suballoc: a large one not alone in a block of its size\n"), 1;
  gpuSubFree(&alloc, &a);
  if (!gpuSubAllocate(&alloc, 0u, 5u * mb / 2u, 256u, &b) || b.block != a.block
      || !gpuSubAllocate(&alloc, 0u, 3u * mb, 256u, &c) || c.block == a.block)
    return fprintf(stderr, "suballoc: a kept large block not taken again, or taken twice\n"), 1;
  gpuSubFree(&alloc, &b);
  gpuSubFree(&alloc, &c);
  if (!gpuSubAllocate(&alloc, 1u, 3u * mb, 256u, &b) || b.block == a.block || b.block == c.block
      || !gpuSubAllocate(&alloc, 0u, 4096u, 256u, &small) || small.block->large
      || !gpuSubAllocate(&alloc, 0u, mb + 1u, 256u, &c) || c.block == a.block)
    return fprintf(stderr, "suballoc: a large block taken by another key, a small one, or one much smaller\n"), 1;
  gpuSubFree(&alloc, &b);
  gpuSubFree(&alloc, &c);
  gpuSubFree(&alloc, &small);

  /* key 0's empties, oldest first: 3, 3 and 2 MB, all kept past a 6 MB one (8 MB); past a 7 MB one, the 6 and 2 MB
   * ones only */
  if (!gpuSubAllocate(&alloc, 0u, 6u * mb, 256u, &a) || blocksGone != gone)
    return fprintf(stderr, "suballoc: an empty large block let go within the spare\n"), 1;
  gpuSubFree(&alloc, &a);
  if (!gpuSubAllocate(&alloc, 0u, 7u * mb, 256u, &a))
    return 1;
  large = 0u;
  for (i = 0u; i < alloc.blockCount; i++)
    large += alloc.blocks[i]->large && alloc.blocks[i]->key == 0u;
  if (large != 3u || blocksGone - gone != 2u)
    return fprintf(stderr, "suballoc: %u large blocks of key 0 (%u gone), not 3 (2)\n", large, blocksGone - gone), 1;
  gpuSubFree(&alloc, &a);

  /* key 2's only one, past the largest block: not kept by a trim either */
  if (!gpuSubAllocate(&alloc, 2u, 12u * mb, 256u, &a))
    return 1;
  gpuSubFree(&alloc, &a);

  gpuSubTrim(&alloc, true);
  large = 0u;
  for (i = 0u; i < alloc.blockCount; i++)
    large += alloc.blocks[i]->large;
  if (large != 2u)
    return fprintf(stderr, "suballoc: trimming kept %u large blocks, not one a key up to the largest\n", large), 1;
  gpuSubTrim(&alloc, false);
  if (alloc.blockCount)
    return fprintf(stderr, "suballoc: trimming all kept %u blocks\n", alloc.blockCount), 1;

  /* a full trim with large ones in use: each block goes once its range is freed, not kept for a next one that may
   * never come; one made after the trim is kept as before */
  if (!gpuSubAllocate(&alloc, 0u, 5u * mb, 256u, &a) || !gpuSubAllocate(&alloc, 1u, 6u * mb, 256u, &b))
    return 1;
  i = blocksGone;
  gpuSubTrim(&alloc, false);
  if (alloc.blockCount != 2u || blocksGone != i)
    return fprintf(stderr, "suballoc: a full trim let go of large blocks in use\n"), 1;
  gpuSubFree(&alloc, &a);
  if (alloc.blockCount != 1u || blocksGone != i + 1u)
    return fprintf(stderr, "suballoc: a large block in use at a full trim kept once freed\n"), 1;
  if (!gpuSubAllocate(&alloc, 0u, 5u * mb, 256u, &a) || alloc.blockCount != 2u)
    return 1;
  gpuSubFree(&alloc, &a);
  gpuSubFree(&alloc, &b);
  if (alloc.blockCount != 1u || blocksGone != i + 2u || alloc.blocks[0]->key != 0u)
    return fprintf(stderr, "suballoc: after a full trim %u blocks kept (%u gone), not the one made after it\n",
                   alloc.blockCount, blocksGone - i), 1;
  gpuSubTrim(&alloc, false);
  if (alloc.blockCount)
    return fprintf(stderr, "suballoc: trimming all kept %u blocks\n", alloc.blockCount), 1;

  gpuSubDestroy(&alloc);
  if (blocksMade - made != blocksGone - gone)
    return fprintf(stderr, "suballoc: large blocks made %u, gone %u\n", blocksMade - made, blocksGone - gone), 1;
  printf("suballoc: large ones kept and taken again (%u blocks)\n", blocksMade - made);
  return 0;
}

/* keys apart only in classMask's bits (an image's format): a burst of one class made among a few kept of another
 * leaves, once gone and trimmed, only the kept class's first block; an empty block of another class (a warm-up's
 * too) is taken over rather than one made, but not a much larger one, one in use or one of other memory; large ones
 * go by memory alone */
#define CLASS(c) ((uint32_t)(c) << 8)
static int
check_classes(const GPUSubAllocatorInfo *base) {
  GPUSubAllocatorInfo info = *base;
  GPUSubAllocator     alloc;
  GPUSubAllocation    burst[48], kept[16], a, b, c;
  uint64_t            mb = 1u << 20, keptBytes;
  uint32_t            made, i, k;

  info.classMask    = CLASS(0xff);
  info.maxLargeSize = 64u * mb;
  if (!gpuSubInit(&alloc, &info))
    return 1;

  for (i = 0u, k = 0u; i < 48u; i++) {
    if (!gpuSubAllocate(&alloc, 1u | CLASS(1), 256u << 10, 256u, &burst[i]))
      return 1;
    if (i % 3u == 0u && !gpuSubAllocate(&alloc, 1u | CLASS(2), 16u << 10, 256u, &kept[k++]))
      return 1;
  }
  for (i = 0u; i < 16u; i++) {
    for (k = 0u; k < 48u; k++) {
      if (kept[i].block == burst[k].block)
        return fprintf(stderr, "suballoc: classes share a block\n"), 1;
    }
  }
  for (i = 0u; i < 48u; i++)
    gpuSubFree(&alloc, &burst[i]);
  gpuSubTrim(&alloc, false);
  for (i = 0u, keptBytes = 0u; i < alloc.blockCount; i++)
    keptBytes += alloc.blocks[i]->size;
  if (alloc.blockCount != 1u || keptBytes != info.firstBlockSize || alloc.blocks[0]->key != (1u | CLASS(2)))
    return fprintf(stderr, "suballoc: after a burst and a full trim %u blocks of %llu bytes kept, not the first\n",
                   alloc.blockCount, (unsigned long long)keptBytes), 1;

  /* an empty block of class 1 taken over by class 3; not by class 4 while in use, nor by other memory */
  made = blocksMade;
  if (!gpuSubAllocate(&alloc, 1u | CLASS(1), 4096u, 256u, &a) || blocksMade != made + 1u)
    return 1;
  gpuSubFree(&alloc, &a);
  if (!gpuSubAllocate(&alloc, 1u | CLASS(3), 4096u, 256u, &b) || b.block != a.block || blocksMade != made + 1u
      || b.block->key != (1u | CLASS(3)))
    return fprintf(stderr, "suballoc: an empty block of another class not taken over\n"), 1;
  if (!gpuSubAllocate(&alloc, 1u | CLASS(4), 4096u, 256u, &c) || c.block == b.block)
    return fprintf(stderr, "suballoc: a block in use taken over\n"), 1;
  gpuSubFree(&alloc, &b);
  if (!gpuSubAllocate(&alloc, CLASS(5), 4096u, 256u, &a) || a.block == b.block || a.block->key != CLASS(5))
    return fprintf(stderr, "suballoc: a block of other memory taken over\n"), 1;
  gpuSubFree(&alloc, &a);
  gpuSubFree(&alloc, &c);

  /* class 6's 2 MB block (its second, after 1 MB), emptied: not taken by class 7's first (1 MB) */
  gpuSubTrim(&alloc, false);
  if (!gpuSubAllocate(&alloc, 1u | CLASS(6), 384u << 10, 256u, &a) || a.block->size != mb
      || !gpuSubAllocate(&alloc, 1u | CLASS(6), 384u << 10, 256u, &b) || b.block != a.block
      || !gpuSubAllocate(&alloc, 1u | CLASS(6), 384u << 10, 256u, &c) || c.block->size != 2u * mb)
    return fprintf(stderr, "suballoc: blocks of %llu and %llu bytes for 384 KB\n", (unsigned long long)a.block->size,
                   (unsigned long long)c.block->size), 1;
  gpuSubFree(&alloc, &a);
  gpuSubFree(&alloc, &b);
  gpuSubFree(&alloc, &c);
  if (!gpuSubAllocate(&alloc, 1u | CLASS(7), 4096u, 256u, &b) || b.block == c.block || b.block->size != mb)
    return fprintf(stderr, "suballoc: a much larger empty block taken over\n"), 1;
  gpuSubFree(&alloc, &b);

  /* large ones by memory alone */
  if (!gpuSubAllocate(&alloc, 1u | CLASS(1), 3u * mb, 256u, &a) || !a.block->large)
    return 1;
  gpuSubFree(&alloc, &a);
  if (!gpuSubAllocate(&alloc, 1u | CLASS(2), 3u * mb, 256u, &b) || b.block != a.block)
    return fprintf(stderr, "suballoc: a large block not taken by another class\n"), 1;
  gpuSubFree(&alloc, &b);
  gpuSubTrim(&alloc, false);

  /* a warm-up's block, queued for one class: another's allocation goes to the caller meanwhile, then takes it */
  {
    const uint32_t warm = 4u | CLASS(1);

    made = blocksMade;
    gpuSubQueue(&alloc, &warm, 1u);
    if (gpuSubAllocate(&alloc, 4u | CLASS(2), 4096u, 256u, &a) || gpuSubMakeQueued(&alloc) != 1
        || !gpuSubAllocate(&alloc, 4u | CLASS(2), 4096u, 256u, &a) || blocksMade != made + 1u
        || blocksOf(&alloc, 4u | CLASS(2)) != 1u)
      return fprintf(stderr, "suballoc: a warm-up's block made again for another class\n"), 1;
    gpuSubFree(&alloc, &a);
  }

  for (i = 0u; i < 16u; i++)
    gpuSubFree(&alloc, &kept[i]);
  gpuSubTrim(&alloc, false);
  if (alloc.blockCount)
    return fprintf(stderr, "suballoc: trimming all kept %u blocks\n", alloc.blockCount), 1;
  gpuSubDestroy(&alloc);
  printf("suballoc: classes apart, empty blocks taken over\n");
  return 0;
}

/* a medium one a key would make a block for, over half of it: alone in a block of about its size (not one doubled
 * to fit it), taken again by the next of its memory once it's gone, or an empty block of about its size taken over
 * instead; past GPU_SUB_MEDIUM_MAX alone in use, in its key's blocks. none of it without maxLargeSize */
static int
check_mediums(const GPUSubAllocatorInfo *base) {
  GPUSubAllocatorInfo info = *base;
  GPUSubAllocator     alloc;
  GPUSubAllocation    a, b, c, alive[20];
  uint64_t            mb = 1u << 20, medium = 5u * mb / 4u;
  uint32_t            made, i, alone;

  info.classMask        = CLASS(0xff);
  info.firstBlockSize   = 2u * mb;
  info.largestBlockSize = 64u * mb;
  info.maxResourceSize  = 4u * mb;
  info.maxLargeSize     = 64u * mb;
  if (!gpuSubInit(&alloc, &info))
    return 1;

  if (!gpuSubAllocate(&alloc, 1u | CLASS(1), medium, 256u, &a) || !a.block->large || a.offset
      || a.block->size != medium)
    return fprintf(stderr, "suballoc: a medium one in a block of %llu bytes, not alone in one of its size\n",
                   (unsigned long long)a.block->size), 1;
  if (!gpuSubAllocate(&alloc, 1u | CLASS(1), 4096u, 256u, &b) || b.block == a.block)
    return fprintf(stderr, "suballoc: a small one beside a medium one\n"), 1;
  gpuSubFree(&alloc, &a);
  if (!gpuSubAllocate(&alloc, 1u | CLASS(2), medium - 4096u, 256u, &c) || c.block != a.block)
    return fprintf(stderr, "suballoc: a medium one's block not taken again\n"), 1;
  gpuSubFree(&alloc, &c);
  gpuSubFree(&alloc, &b);

  /* class 1's 2 MB block, empty: taken by class 3's medium one of 1.5 MB, nothing made */
  made = blocksMade;
  if (!gpuSubAllocate(&alloc, 1u | CLASS(3), 3u * mb / 2u, 256u, &a) || a.block != b.block || a.block->large
      || blocksMade != made || a.block->key != (1u | CLASS(3)))
    return fprintf(stderr, "suballoc: an empty block of about a medium one's size not taken over\n"), 1;
  gpuSubFree(&alloc, &a);
  gpuSubTrim(&alloc, false);

  for (i = 0u, alone = 0u; i < 20u; i++) {
    if (!gpuSubAllocate(&alloc, 1u | CLASS(4), medium, 256u, &alive[i]))
      return 1;
    alone += alive[i].block->large;
  }
  if (alone != GPU_SUB_MEDIUM_MAX || !gpuSubAllocate(&alloc, 1u | CLASS(4), 8u * mb, 256u, &a) || !a.block->large)
    return fprintf(stderr, "suballoc: %u of 20 medium ones alone, not %u, or a large one not\n", alone,
                   GPU_SUB_MEDIUM_MAX), 1;
  gpuSubFree(&alloc, &a);
  for (i = 0u; i < 20u; i++)
    gpuSubFree(&alloc, &alive[i]);
  gpuSubTrim(&alloc, false);
  if (alloc.blockCount)
    return fprintf(stderr, "suballoc: trimming all kept %u blocks\n", alloc.blockCount), 1;
  gpuSubDestroy(&alloc);

  info.maxLargeSize = 0u;
  if (!gpuSubInit(&alloc, &info))
    return 1;
  if (!gpuSubAllocate(&alloc, 1u, medium, 256u, &a) || a.block->large || a.block->size != 4u * mb)
    return fprintf(stderr, "suballoc: a medium one alone without maxLargeSize\n"), 1;
  gpuSubFree(&alloc, &a);
  gpuSubDestroy(&alloc);

  printf("suballoc: medium ones alone, taken again, at most %u\n", GPU_SUB_MEDIUM_MAX);
  return 0;
}

int
main(void) {
  GPUSubAllocatorInfo info = {0};
  GPUSubAllocator     alloc;
  GPUSubAllocation    none;
  Live               *live;
  uint32_t            count, step, i, keys;
  uint64_t            size;

  info.createBlock      = createBlock;
  info.destroyBlock     = destroyBlock;
  info.firstBlockSize   = 1u << 20;
  info.largestBlockSize = 8u << 20;
  info.maxResourceSize  = 1u << 20;

  if (!(live = calloc(LIVE_MAX, sizeof(*live))) || !gpuSubInit(&alloc, &info))
    return 1;

  if (gpuSubAllocate(&alloc, 0u, info.maxResourceSize + 1u, 256u, &none) || none.block
      || gpuSubAllocate(&alloc, 7u, 4096u, 256u, &none) || none.block
      || gpuSubAllocate(&alloc, 0u, 4096u, 3u, &none)) {
    fprintf(stderr, "suballoc: an allocation that can't be placed was\n");
    return 1;
  }

  /* a largest resource over a quarter of the largest block: a quarter's the most placed */
  {
    GPUSubAllocatorInfo wide = info;
    GPUSubAllocator     quarter;
    GPUSubAllocation    a;

    wide.maxResourceSize = info.largestBlockSize / 2u;
    if (!gpuSubInit(&quarter, &wide)) return 1;
    if (gpuSubAllocate(&quarter, 0u, info.largestBlockSize / 4u + 1u, 256u, &a) || a.block
        || !gpuSubAllocate(&quarter, 0u, info.largestBlockSize / 4u, 256u, &a) || !a.block) {
      fprintf(stderr, "suballoc: over a quarter of the largest block placed, or a quarter not\n");
      return 1;
    }
    gpuSubFree(&quarter, &a);
    gpuSubDestroy(&quarter);
  }

  count = 0u;
  for (step = 0u; step < 200000u; step++) {
    if (count && (count == LIVE_MAX || next() % 100u < 48u)) {
      i = (uint32_t)(next() % count);
      gpuSubFree(&alloc, &live[i].a);
      live[i] = live[--count];
    } else {
      size  = next() % 4u == 0u ? 1u + next() % (1u << 20) : 1u + next() % 65536u;
      keys  = (uint32_t)(next() % 3u);
      live[count].key       = keys;
      live[count].alignment = 1ull << (next() % 17u);
      if (!gpuSubAllocate(&alloc, keys, size, live[count].alignment, &live[count].a)) {
        fprintf(stderr, "suballoc: %llu bytes not placed\n", (unsigned long long)size);
        return 1;
      }
      count++;
    }

    if (step % 997u == 0u && !check(&alloc, live, count))
      return 1;
    if (step % 50021u == 0u)
      gpuSubTrim(&alloc, true);
  }

  while (count)
    gpuSubFree(&alloc, &live[--count].a);

  if (!check(&alloc, live, 0u))
    return 1;

  for (i = 0u; i < alloc.blockCount; i++) {
    if (alloc.blocks[i]->used || alloc.blocks[i]->freeCount != 1u)
      return fprintf(stderr, "suballoc: an empty block not whole\n"), 1;
  }

  gpuSubTrim(&alloc, true);
  if (alloc.blockCount != 3u)
    return fprintf(stderr, "suballoc: trimming kept %u blocks, not one a key\n", alloc.blockCount), 1;

  /* GPU_TRIM_ALL: every empty block goes, and the next allocation makes one again */
  gpuSubTrim(&alloc, false);
  if (alloc.blockCount != 0u || blocksGone != blocksMade)
    return fprintf(stderr, "suballoc: trimming all kept %u blocks (%u made, %u gone)\n", alloc.blockCount, blocksMade,
                   blocksGone), 1;
  {
    GPUSubAllocation again;

    if (!gpuSubAllocate(&alloc, 2u, 4096u, 256u, &again) || alloc.blockCount != 1u)
      return fprintf(stderr, "suballoc: nothing placed after trimming all\n"), 1;
    gpuSubFree(&alloc, &again);
  }

  gpuSubDestroy(&alloc);
  if (!check_warm(&info) || check_large(&info) || check_classes(&info) || check_mediums(&info))
    return 1;
  if (blocksGone != blocksMade)
    return fprintf(stderr, "suballoc: %u blocks made, %u gone\n", blocksMade, blocksGone), 1;

  printf("suballoc: 200000 steps, %u blocks made, all ranges apart and coalesced\n", blocksMade);
  free(live);
  return 0;
}
