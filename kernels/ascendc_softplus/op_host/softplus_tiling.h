#pragma once

#include <cstdint>

namespace optiling {

// Clean-room AscendC Softplus tiling descriptor for Ascend 310B / Atlas 200I DK A2.
// Models:
//   - 32-byte UB/GM alignment requirement (align_elems = 32 / sizeof(T))
//   - On-chip UB capacity budget split across double-buffered queues
//   - Multi-core split with explicit tail-block handling
struct SoftplusTilingData {
    uint32_t totalLength;      // Total element count
    uint32_t dtypeBytes;       // 2 (FP16) or 4 (FP32)
    uint32_t usedCoreNum;      // Active AI Core count
    uint32_t blockLength;      // Elements assigned to each former core (32B-aligned)
    uint32_t lastCoreLength;   // Elements assigned to last core (handles tail)
    uint32_t tileLength;       // Elements processed per CopyIn/Compute/CopyOut iteration (32B-aligned)
    uint32_t bufferNum;        // 1 (single buffer) or 2 (double buffer ping-pong)
    uint32_t ubBudgetBytes;    // Reserved UB bytes used to derive tileLength
};

}  // namespace optiling
