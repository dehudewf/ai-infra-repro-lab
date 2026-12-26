// Clean-room AscendC Softplus Host-side registration & tiling skeleton (CANN standard pattern).
// NOTE: Intended for Atlas 200I DK A2 (Ascend 310B). Board-side compilation requires CANN toolkit
// (ascend-toolkit). Host tiling math is mirrored and unit-tested in tests/test_softplus_tiling_and_ref.py.

#include "softplus_tiling.h"

#include <algorithm>
#include <cstdint>

#ifdef ASCENDC_HOST_BUILD
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#endif

namespace optiling {

static inline uint32_t AlignDown(uint32_t x, uint32_t align) {
    return (x / align) * align;
}

static inline uint32_t AlignUp(uint32_t x, uint32_t align) {
    return ((x + align - 1) / align) * align;
}

SoftplusTilingData ComputeSoftplusTiling(uint32_t total_elems, uint32_t dtype_bytes,
                                         uint32_t core_num, uint32_t ub_size_bytes,
                                         uint32_t buffer_num) {
    SoftplusTilingData t{};
    if (total_elems == 0 || (dtype_bytes != 2 && dtype_bytes != 4) || core_num == 0) {
        return t;
    }
    const uint32_t align_bytes = 32;
    const uint32_t align_elems = align_bytes / dtype_bytes;
    buffer_num = (buffer_num == 2) ? 2 : 1;

    const uint64_t usable_ub = (static_cast<uint64_t>(ub_size_bytes) * 4u) / 5u;
    const uint64_t slot_count = (2u * buffer_num) + 1u;
    if (usable_ub < slot_count * align_bytes) {
        return t;
    }

    t.totalLength = total_elems;
    t.dtypeBytes = dtype_bytes;
    t.bufferNum = buffer_num;
    t.ubBudgetBytes = static_cast<uint32_t>(usable_ub);

    const uint64_t raw_tile_elems = usable_ub / (slot_count * dtype_bytes);
    const uint32_t tile_elems = std::max(
        align_elems, AlignDown(static_cast<uint32_t>(raw_tile_elems), align_elems));

    const uint64_t total_aligned_blocks =
        (static_cast<uint64_t>(total_elems) + align_elems - 1u) / align_elems;
    const uint64_t active_cores = std::max<uint64_t>(1u, std::min<uint64_t>(core_num, total_aligned_blocks));
    const uint64_t blocks_per_core = (total_aligned_blocks + active_cores - 1u) / active_cores;
    const uint32_t block_elems = static_cast<uint32_t>(blocks_per_core * align_elems);

    t.usedCoreNum = static_cast<uint32_t>((static_cast<uint64_t>(total_elems) + block_elems - 1u) / block_elems);
    t.blockLength = block_elems;
    const uint64_t assigned_former =
        (t.usedCoreNum > 1) ? static_cast<uint64_t>(t.usedCoreNum - 1) * block_elems : 0u;
    t.lastCoreLength = (total_elems > assigned_former)
                           ? static_cast<uint32_t>(total_elems - assigned_former)
                           : 0u;
    t.tileLength = std::min(tile_elems, AlignUp(block_elems, align_elems));
    return t;
}

}  // namespace optiling

#ifdef ASCENDC_HOST_BUILD
namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ub_size = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    if (ub_size == 0 || ub_size > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    uint32_t core_num = ascendcPlatform.GetCoreNumAiv();
    const int64_t raw_len = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    if (raw_len <= 0 || raw_len > static_cast<int64_t>(UINT32_MAX)) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t total_len = static_cast<uint32_t>(raw_len);
    auto dtype = context->GetInputDesc(0)->GetDataType();
    uint32_t dtype_bytes = (dtype == ge::DT_FLOAT) ? 4u : 2u;

#ifndef SOFTPLUS_BUFFER_NUM
#define SOFTPLUS_BUFFER_NUM 2u
#endif
    const uint32_t buf_num = (SOFTPLUS_BUFFER_NUM == 1u) ? 1u : 2u;
    SoftplusTilingData data = ComputeSoftplusTiling(total_len, dtype_bytes, core_num,
                                                    static_cast<uint32_t>(ub_size), buf_num);
    if (data.usedCoreNum == 0 || data.tileLength == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(data.usedCoreNum);
    auto* raw = context->GetRawTilingData();
    *reinterpret_cast<SoftplusTilingData*>(raw->GetData()) = data;
    raw->SetDataSize(sizeof(SoftplusTilingData));
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* context) {
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class SoftplusCustom : public OpDef {
public:
    explicit SoftplusCustom(const char* name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310b");
#ifndef SOFTPLUS_ONLY_310B
        this->AICore().AddConfig("ascend910b");
#endif
    }
};
OP_ADD(SoftplusCustom);
}  // namespace ops
#endif
