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

#include "buffer_internal.h"
#include "cmdqueue_internal.h"
#include "collective_internal.h"
#include "tensor_internal.h"

/* a bus moves about what one link does */
enum {
  COLLECTIVE_COST_BUS   = GPU_COLLECTIVE_LINK + 8u,
  COLLECTIVE_COST_HOP   = 4u, /* the bus' next distance */
  COLLECTIVE_RANK_LIMIT = 1024u
};

/* the ways between the devices, as costs */
static uint32_t*
collectiveCosts(const GPUDeviceGroupEXT *group, bool *outFabric) {
  GPUPeerPropertiesEXT properties;
  uint32_t            *costs;
  uint32_t             cost;
  uint32_t             i;
  uint32_t             j;

  *outFabric = true;

  if (!(costs = calloc((size_t)group->deviceCount * group->deviceCount, sizeof(*costs))))
    return NULL;

  for (i = 0u; i < group->deviceCount; i++) {
    for (j = 0u; j < group->deviceCount; j++) {
      if (i == j)
        continue;

      memset(&properties, 0, sizeof(properties));
      group->api->deviceGroup.getPeerProperties(group, i, j, &properties);

      switch (properties.link) {
        case GPU_PEER_LINK_SAME_EXT:
          cost = 0u;
          break;

        case GPU_PEER_LINK_FABRIC_EXT:
          cost = 1u + (GPU_COLLECTIVE_LINK - 1u) / (properties.linkCount > 0u ? properties.linkCount : 1u);
          break;

        case GPU_PEER_LINK_BUS_EXT:
          cost       = COLLECTIVE_COST_BUS + COLLECTIVE_COST_HOP * (uint32_t)properties.busDistance;
          *outFabric = false;
          break;

        default:
          cost       = COLLECTIVE_COST_BUS + (properties.performanceRank < COLLECTIVE_RANK_LIMIT
                                                ? properties.performanceRank : COLLECTIVE_RANK_LIMIT);
          *outFabric = false;
          break;
      }

      costs[i * group->deviceCount + j] = cost + (properties.directAccess ? 0u : GPU_COLLECTIVE_FAR);
    }
  }

  return costs;
}

static bool
collectiveRangeValid(const GPUDevice *device, const GPUBuffer *buffer, uint64_t offset, uint64_t size,
                     GPUBufferUsageFlags usage, uint64_t align) {
  return buffer && buffer->device == device && (buffer->usage & usage) == usage && offset % align == 0u
         && offset <= buffer->sizeBytes && size <= buffer->sizeBytes - offset;
}

/* the ranks' buffers and queues, and where a rank's own block needn't move */
static bool
collectiveRanksValid(const GPUDeviceGroupEXT         *group,
                     const GPUCollectiveCreateInfoEXT *info,
                     uint64_t                          block,
                     bool                              reduces,
                     uint64_t                         *outInPlace) {
  const GPUCollectiveRankEXT *rank;
  const GPUDevice            *device;
  GPUBufferUsageFlags         srcUsage;
  GPUBufferUsageFlags         dstUsage;
  uint64_t                    srcSize;
  uint64_t                    dstSize;
  uint64_t                    align;
  uint64_t                    srcBlock; /* the rank's own, in each */
  uint64_t                    dstBlock;
  uint64_t                    place;
  uint32_t                    i;

  *outInPlace = 0u;
  srcUsage    = reduces ? GPU_BUFFER_USAGE_STORAGE : GPU_BUFFER_USAGE_COPY_SRC;
  dstUsage    = reduces ? GPU_BUFFER_USAGE_STORAGE : GPU_BUFFER_USAGE_COPY_DST;
  align       = reduces ? GPU_COLLECTIVE_ALIGN : 1u;
  srcSize     = info->op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? block * group->rankCount : block;
  dstSize     = info->op == GPU_COLLECTIVE_ALL_GATHER_EXT ? block * group->rankCount : block;

  for (i = 0u; i < group->deviceCount; i++) {
    rank   = &info->pRanks[i];
    device = group->devices[i];

    if (!rank->queue || rank->queue->_device != device
        || !collectiveRangeValid(device, rank->dst, rank->dstOffset, dstSize, dstUsage, align)) {
      return false;
    }

    if (info->op == GPU_COLLECTIVE_BROADCAST_EXT && group->firstRank + i != info->root)
      continue;

    if (!collectiveRangeValid(device, rank->src, rank->srcOffset, srcSize, srcUsage, align))
      return false;

    if (rank->src != rank->dst || rank->srcOffset >= rank->dstOffset + dstSize
        || rank->dstOffset >= rank->srcOffset + srcSize) {
      continue;
    }

    place    = (group->firstRank + i) * block;
    srcBlock = rank->srcOffset + (info->op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT ? place : 0u);
    dstBlock = rank->dstOffset + (info->op == GPU_COLLECTIVE_ALL_GATHER_EXT ? place : 0u);

    if (srcBlock != dstBlock)
      return false;

    *outInPlace |= UINT64_C(1) << i;
  }

  return true;
}

/* a kernel copies words, from and to where it can load four at once */
static bool
collectiveKernelCopies(const GPUDeviceGroupEXT *group, const GPUCollectiveCreateInfoEXT *info, uint64_t block) {
  const GPUCollectiveRankEXT *rank;
  uint32_t                    i;

  if (block % (info->op == GPU_COLLECTIVE_ALL_GATHER_EXT ? GPU_COLLECTIVE_ALIGN : sizeof(uint32_t)) != 0u)
    return false;

  for (i = 0u; i < group->deviceCount; i++) {
    rank = &info->pRanks[i];

    if (rank->dstOffset % GPU_COLLECTIVE_ALIGN != 0u || (rank->dst->usage & GPU_BUFFER_USAGE_STORAGE) == 0u
        || (rank->src && (rank->srcOffset % GPU_COLLECTIVE_ALIGN != 0u
                          || (rank->src->usage & GPU_BUFFER_USAGE_STORAGE) == 0u))) {
      return false;
    }
  }

  return true;
}

static bool
collectiveReduces(const GPUCollectiveCreateInfoEXT *info) {
  return info->op == GPU_COLLECTIVE_ALL_REDUCE_EXT || info->op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT;
}

static bool
collectiveTypeReduces(GPUTensorDataTypeEXT type, GPUCollectiveReduceOpEXT op) {
  switch (type) {
    case GPU_TENSOR_DATA_TYPE_F32_EXT:
      return true;

    case GPU_TENSOR_DATA_TYPE_F16_EXT:
    case GPU_TENSOR_DATA_TYPE_BF16_EXT:
      return op == GPU_COLLECTIVE_SUM_EXT || op == GPU_COLLECTIVE_AVERAGE_EXT;

    case GPU_TENSOR_DATA_TYPE_I32_EXT:
    case GPU_TENSOR_DATA_TYPE_U32_EXT:
      return op != GPU_COLLECTIVE_AVERAGE_EXT;

    default:
      return false;
  }
}

static GPUResult
collectiveScratch(GPUCollectiveEXT *collective) {
  GPUBufferCreateInfo info = {0};
  GPUResult           result;
  uint32_t            i;

  if (collective->plan.scratchBytes == 0u)
    return GPU_OK;

  info.chain.sType      = GPU_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.chain.structSize = sizeof(info);
  info.label            = "gpu collective";
  info.sizeBytes        = collective->plan.scratchBytes;
  info.usage            = GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST;
  result                = GPU_OK;

  for (i = 0u; i < collective->group->deviceCount && result == GPU_OK; i++) {
    result = GPUCreateBuffer(collective->group->devices[i], &info, &collective->ranks[i].scratch);
  }

  return result;
}

GPU_EXPORT
GPUResult
GPUCreateCollectiveEXT(GPUDeviceGroupEXT                *group,
                       const GPUCollectiveCreateInfoEXT *info,
                       GPUCollectiveEXT                **outCollective) {
  GPUCollectivePlanInfo planInfo;
  GPUCollectiveEXT     *collective;
  uint32_t             *costs;
  uint64_t              block;
  GPUResult             result;
  uint32_t              bits;
  uint32_t              i;
  bool                  reduces;
  bool                  remote;

  if (!outCollective)
    return GPU_ERROR_INVALID_ARGUMENT;

  *outCollective = NULL;

  if (!group || !info || !info->pRanks || info->elementCount == 0u
      || (info->chain.sType != GPU_STRUCTURE_TYPE_NONE
          && info->chain.sType != GPU_STRUCTURE_TYPE_COLLECTIVE_CREATE_INFO_EXT)
      || (info->chain.structSize != 0u && info->chain.structSize < sizeof(*info))
      || (uint32_t)info->op > GPU_COLLECTIVE_BROADCAST_EXT || (uint32_t)info->reduceOp > GPU_COLLECTIVE_MAX_EXT
      || (uint32_t)info->algorithm > GPU_COLLECTIVE_EXCHANGE_EXT || (bits = tensorDataTypeBits(info->dataType)) == 0u
      || info->elementCount > UINT64_MAX / 8u / bits / group->rankCount
      || info->elementCount * bits % 8u != 0u
      || (info->op == GPU_COLLECTIVE_BROADCAST_EXT && info->root >= group->rankCount)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  reduces = collectiveReduces(info);
  block   = info->elementCount * bits / 8u;
  remote  = deviceGroupRemote(group);

  if ((remote && info->algorithm != GPU_COLLECTIVE_AUTO_EXT && info->algorithm != GPU_COLLECTIVE_LIBRARY_EXT)
      || info->chain.pNext || !group->api->deviceGroup.createCollective
      || (reduces && !collectiveTypeReduces(info->dataType, info->reduceOp))) {
    return GPU_ERROR_UNSUPPORTED;
  }

  if (!collectiveRanksValid(group, info, block, reduces, &planInfo.inPlace)
      || (info->op == GPU_COLLECTIVE_REDUCE_SCATTER_EXT && block % GPU_COLLECTIVE_ALIGN != 0u)) {
    return GPU_ERROR_INVALID_ARGUMENT;
  }

  costs      = collectiveCosts(group, &planInfo.fabric);
  collective = calloc(1, sizeof(*collective) + group->deviceCount * sizeof(collective->ranks[0]));

  if (!costs || !collective) {
    free(collective);
    free(costs);
    return GPU_ERROR_OUT_OF_MEMORY;
  }

  collective->group    = group;
  collective->reduces  = reduces;
  collective->op       = info->op;
  collective->dataType = info->dataType;
  collective->reduceOp = info->reduceOp;
  collective->root     = info->root;

  for (i = 0u; i < group->deviceCount; i++) {
    collective->ranks[i].info = info->pRanks[i];

    if (info->op == GPU_COLLECTIVE_BROADCAST_EXT && group->firstRank + i != info->root)
      collective->ranks[i].info.src = NULL;
  }

  planInfo.costs      = costs;
  planInfo.blockBytes = block;
  planInfo.chunkBytes = info->chunkSizeBytes;
  planInfo.rankCount  = group->deviceCount;
  planInfo.root       = info->root - group->firstRank; /* not one of these: any number that isn't theirs */
  planInfo.op         = info->op;
  planInfo.algorithm  = remote ? GPU_COLLECTIVE_LIBRARY_EXT : info->algorithm;
  planInfo.kernelCopy = !reduces && collectiveKernelCopies(group, info, block);
  planInfo.exchange   = group->exchange;

  result = collectivePlan(&planInfo, &collective->plan);
  free(costs);

  if (result == GPU_OK)
    result = collectiveScratch(collective);

  if (result == GPU_OK)
    result = group->api->deviceGroup.createCollective(collective);

  if (result != GPU_OK) {
    GPUDestroyCollectiveEXT(collective);
    return result;
  }

  *outCollective = collective;

  return GPU_OK;
}

GPU_EXPORT
void
GPUDestroyCollectiveEXT(GPUCollectiveEXT *collective) {
  uint32_t i;

  if (!collective)
    return;

  if (collective->_priv)
    collective->group->api->deviceGroup.destroyCollective(collective);

  for (i = 0u; i < collective->group->deviceCount; i++) {
    GPUDestroyBuffer(collective->ranks[i].scratch);
  }

  collectivePlanFree(&collective->plan);
  free(collective);
}

static void
collectiveDiscard(GPUCollectiveEXT *collective) {
  GPUCollectiveRank *rank;
  uint32_t           i;

  for (i = 0u; i < collective->group->deviceCount; i++) {
    rank = &collective->ranks[i];

    if (rank->command && rank->command->_submitted)
      commandQueueUnprepare(1u, &rank->command);

    if (rank->command)
      (void)collective->group->api->cmdque.discard(rank->command);

    rank->command = NULL;
  }
}

GPU_EXPORT
GPUResult
GPUSubmitCollectiveEXT(GPUCollectiveEXT *collective, const GPUCollectiveRankSubmitEXT *pRanks) {
  GPUCollectiveRank *rank;
  GPUResult          result;
  uint32_t           i;

  if (!collective)
    return GPU_ERROR_INVALID_ARGUMENT;

  for (i = 0u; pRanks && i < collective->group->deviceCount; i++) {
    if (!commandQueueSemaphoresValid(collective->ranks[i].info.queue,
                                     pRanks[i].pWaits,
                                     pRanks[i].waitCount,
                                     pRanks[i].pSignals,
                                     pRanks[i].signalCount)) {
      return GPU_ERROR_INVALID_ARGUMENT;
    }
  }

  result = GPU_OK;

  for (i = 0u; i < collective->group->deviceCount && result == GPU_OK; i++) {
    rank   = &collective->ranks[i];
    result = GPUAcquireCommandBuffer(rank->info.queue, "gpu collective", &rank->command);

    if (result == GPU_OK)
      result = commandQueuePrepare(rank->info.queue, 1u, &rank->command, pRanks ? pRanks[i].fence : NULL);
  }

  if (result != GPU_OK) {
    collectiveDiscard(collective);
    return result;
  }

  return collective->group->api->deviceGroup.submitCollective(collective, pRanks);
}
