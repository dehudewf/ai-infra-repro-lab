// Clean-room AscendC Softplus Kernel (3-stage CopyIn / Compute / CopyOut + Double Buffer).
// Formula (numerically stable):
//   softplus(x) = ln(1 + exp(x))              for x <= threshold
//               = x                           for x >  threshold  (prevents exp overflow in FP16/FP32)
// Template BUFFER_NUM=1 (single buffer) vs BUFFER_NUM=2 (double buffer ping-pong).

#ifdef ASCENDC_DEVICE_BUILD
#include "kernel_operator.h"
#include "../op_host/softplus_tiling.h"

using namespace AscendC;

template <typename T, int BUFFER_NUM = 2>
class KernelSoftplus {
public:
    __aicore__ inline KernelSoftplus() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                const optiling::SoftplusTilingData& tiling) {
        const uint32_t coreIdx = GetBlockIdx();
        const uint32_t coreOffset = coreIdx * tiling.blockLength;
        const bool isLast = (coreIdx + 1 == tiling.usedCoreNum);

        this->coreLength = isLast ? tiling.lastCoreLength : tiling.blockLength;
        this->tileLength = tiling.tileLength;
        this->loopCount = (this->coreLength + this->tileLength - 1) / this->tileLength;
        this->alignElems = 32u / sizeof(T);

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + coreOffset, this->coreLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + coreOffset, this->coreLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(T));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(T));
        pipe.InitBuffer(tmpBuf, this->tileLength * sizeof(T));
    }

    __aicore__ inline void Process() {
        for (uint32_t i = 0; i < this->loopCount; ++i) {
            const uint32_t offset = i * this->tileLength;
            const uint32_t valid = ((offset + this->tileLength) <= this->coreLength)
                                       ? this->tileLength
                                       : (this->coreLength - offset);
            const uint32_t alignedLen =
                ((valid + this->alignElems - 1) / this->alignElems) * this->alignElems;
            CopyIn(offset, valid, alignedLen);
            Compute(alignedLen);
            CopyOut(offset, valid);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t validLen, uint32_t alignedLen) {
        LocalTensor<T> xLocal = inQueueX.template AllocTensor<T>();
        if (validLen == alignedLen) {
            DataCopy(xLocal, xGm[offset], alignedLen);
        } else {
            const uint8_t padRight = static_cast<uint8_t>(alignedLen - validLen);
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLen * sizeof(T)), 0, 0, 0};
            // Zero-fill unaligned tail lanes so dirty UB garbage (e.g. NaN/Inf) never enters Exp.
            DataCopyPadExtParams<T> padParams{true, 0, padRight, static_cast<T>(0)};
            DataCopyPad(xLocal, xGm[offset], copyParams, padParams);
        }
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t len) {
        LocalTensor<T> xLocal = inQueueX.template DeQue<T>();
        LocalTensor<T> yLocal = outQueueY.template AllocTensor<T>();
        LocalTensor<T> tLocal = tmpBuf.template Get<T>();

        const T one = static_cast<T>(1.0f);
#ifdef SOFTPLUS_NAIVE_EXP
        // Negative control: unclamped Exp overflows FP16 near x ~= 11.09 -> Inf/NaN.
        Exp(tLocal, xLocal, len);
        Adds(tLocal, tLocal, one, len);
        Ln(yLocal, tLocal, len);
#else
        // Numerically stable branch using threshold:
        //   FP16 exp overflows near ~11.09, FP32 exp overflows near ~88.7.
        //   For x > thresh: softplus(x) ~= x; for x <= thresh: log(1 + exp(x)).
        const T thresh = static_cast<T>(sizeof(T) == 2 ? 10.0f : 20.0f);
        Mins(tLocal, xLocal, thresh, len);   // clamp upper range to prevent exp overflow
        Exp(tLocal, tLocal, len);
        Adds(tLocal, tLocal, one, len);
        Ln(tLocal, tLocal, len);

        // Select max(x, tLocal) cleanly restores x when x > thresh (since softplus(x) >= x).
        Max(yLocal, xLocal, tLocal, len);
#endif

        outQueueY.template EnQue<T>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t validLen) {
        LocalTensor<T> yLocal = outQueueY.template DeQue<T>();
        // Tail block handling: round DataCopy to 32B boundary when aligned; on Ascend 310B,
        // unaligned tail writes must use DataCopyPad (CANN >= 7.0) or masked atomic fallback.
        const uint32_t alignedLen =
            ((validLen + this->alignElems - 1) / this->alignElems) * this->alignElems;
        if (validLen == alignedLen) {
            DataCopy(yGm[offset], yLocal, alignedLen);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLen * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm[offset], yLocal, copyParams);
        }
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> tmpBuf;
    GlobalTensor<T> xGm, yGm;
    uint32_t coreLength = 0;
    uint32_t tileLength = 0;
    uint32_t loopCount = 0;
    uint32_t alignElems = 16;
};

extern "C" __global__ __aicore__ void softplus_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                                      GM_ADDR tiling) {
    (void)workspace;
    // Read POD SoftplusTilingData (8 x uint32_t = 32B) written by host GetRawTilingData().
    const __gm__ uint32_t* raw_t = reinterpret_cast<const __gm__ uint32_t*>(tiling);
    optiling::SoftplusTilingData tilingData{};
    tilingData.totalLength = raw_t[0];
    tilingData.dtypeBytes = raw_t[1];
    tilingData.usedCoreNum = raw_t[2];
    tilingData.blockLength = raw_t[3];
    tilingData.lastCoreLength = raw_t[4];
    tilingData.tileLength = raw_t[5];
    tilingData.bufferNum = raw_t[6];
    tilingData.ubBudgetBytes = raw_t[7];
    if (tilingData.dtypeBytes == 4) {
        if (tilingData.bufferNum == 2) {
            KernelSoftplus<float, 2> op;
            op.Init(x, y, tilingData);
            op.Process();
        } else {
            KernelSoftplus<float, 1> op;
            op.Init(x, y, tilingData);
            op.Process();
        }
    } else {
        if (tilingData.bufferNum == 2) {
            KernelSoftplus<half, 2> op;
            op.Init(x, y, tilingData);
            op.Process();
        } else {
            KernelSoftplus<half, 1> op;
            op.Init(x, y, tilingData);
            op.Process();
        }
    }
}
#endif
