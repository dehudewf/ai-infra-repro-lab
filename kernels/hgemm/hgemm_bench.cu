// Clean-room FP16 HGEMM ladder (row-major C[M,N] = A[M,K] * B[K,N], FP32 accumulation).
// Versions:
//   v0_naive          : 1 thread per output element (skipped on huge shapes)
//   v1_smem_tile      : 32x32 shared-memory tiling (+1 padding)
//   v2_reg_block_2d   : BM=64, BN=64, BK=16, 4x4 register blocking per thread (256 threads)
//   v3_double_buf_vec : 2-stage ping-pong SMEM double buffering + uint2 vectorized loads
//   v4_wmma_tc        : Warp-tiled WMMA 16x16x16 Tensor Core (FP16->FP32 acc) + double buffering
//   v5_cublas_tc      : cublasGemmEx (CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)

#include "../common/cuda_utils.cuh"

#include <cublas_v2.h>
#if !defined(ENGINE_WAVE64)
#include <mma.h>
#endif

#include <cstring>
#include <random>

#if !defined(ENGINE_WAVE64)
using namespace nvcuda;
#endif

#define CUBLAS_CHECK(expr)                                                                \
    do {                                                                                  \
        cublasStatus_t _st = (expr);                                                      \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                               \
            std::fprintf(stderr, "[cuBLAS ERROR] %s:%d: status=%d (%s)\n", __FILE__,      \
                         __LINE__, static_cast<int>(_st), #expr);                         \
            std::exit(EXIT_FAILURE);                                                      \
        }                                                                                 \
    } while (0)

namespace {

// V0: Naive 1 thread per output element
__global__ void hgemm_v0_naive(const __half* __restrict__ A, const __half* __restrict__ B,
                               __half* __restrict__ C, int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += __half2float(A[static_cast<size_t>(row) * K + k]) *
               __half2float(B[static_cast<size_t>(k) * N + col]);
    }
    C[static_cast<size_t>(row) * N + col] = __float2half_rn(acc);
}

// V1: 32x32 SMEM tile with +1 inner padding
__global__ void hgemm_v1_smem(const __half* __restrict__ A, const __half* __restrict__ B,
                              __half* __restrict__ C, int M, int N, int K) {
    __shared__ __half As[32][33];
    __shared__ __half Bs[32][33];
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * 32 + tx;
    int row = blockIdx.y * 32 + ty;
    float acc = 0.0f;
    for (int t = 0; t < K; t += 32) {
        As[ty][tx] = (row < M && (t + tx) < K) ? A[row * K + t + tx] : __float2half(0.0f);
        Bs[ty][tx] = ((t + ty) < K && col < N) ? B[(t + ty) * N + col] : __float2half(0.0f);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            acc += __half2float(As[ty][k]) * __half2float(Bs[k][tx]);
        }
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = __float2half_rn(acc);
}

// Negative-control V2 (+0 padding): exposes SMEM bank conflicts vs v2_reg_block_2d (+8 padding).
__global__ void hgemm_v2_nopad(const __half* __restrict__ A, const __half* __restrict__ B,
                               __half* __restrict__ C, int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ __half As[BM][BK];
    __shared__ __half Bs[BK][BN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int bx = blockIdx.x * BN, by = blockIdx.y * BM;

    float acc[4][4] = {{0.0f}};
    const int a_row = tid / 4;
    const int a_col = (tid % 4) * 4;
    const int b_row = tid / 16;
    const int b_col = (tid % 16) * 4;

    for (int t = 0; t < K; t += BK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            As[a_row][a_col + i] = A[(by + a_row) * K + t + a_col + i];
            Bs[b_row][b_col + i] = B[(t + b_row) * N + bx + b_col + i];
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ra[4], rb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ra[i] = __half2float(As[ty * 4 + i][k]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) rb[j] = __half2float(Bs[k][tx * 4 + j]);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += ra[i] * rb[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            C[(by + ty * 4 + i) * N + bx + tx * 4 + j] = __float2half_rn(acc[i][j]);
}

// Negative-control V2 (+1 padding): avoids scalar bank conflicts but breaks 16B alignment.
__global__ void hgemm_v2_pad1(const __half* __restrict__ A, const __half* __restrict__ B,
                              __half* __restrict__ C, int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ __half As[BM][BK + 1];
    __shared__ __half Bs[BK][BN + 1];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int bx = blockIdx.x * BN, by = blockIdx.y * BM;

    float acc[4][4] = {{0.0f}};
    const int a_row = tid / 4;
    const int a_col = (tid % 4) * 4;
    const int b_row = tid / 16;
    const int b_col = (tid % 16) * 4;

    for (int t = 0; t < K; t += BK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            As[a_row][a_col + i] = A[(by + a_row) * K + t + a_col + i];
            Bs[b_row][b_col + i] = B[(t + b_row) * N + bx + b_col + i];
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ra[4], rb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ra[i] = __half2float(As[ty * 4 + i][k]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) rb[j] = __half2float(Bs[k][tx * 4 + j]);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += ra[i] * rb[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            C[(by + ty * 4 + i) * N + bx + tx * 4 + j] = __float2half_rn(acc[i][j]);
}

// V2: 2D Blocktile + 4x4 register blocking (requires M%64==0, N%64==0, K%16==0)
__global__ void hgemm_v2_reg_block_2d(const __half* __restrict__ A, const __half* __restrict__ B,
                                      __half* __restrict__ C, int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ __half As[BM][BK + 8];
    __shared__ __half Bs[BK][BN + 8];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..255
    const int tx = threadIdx.x, ty = threadIdx.y;            // 0..15
    const int bx = blockIdx.x * BN, by = blockIdx.y * BM;

    float acc[4][4] = {{0.0f}};
    const int a_row = tid / 4;
    const int a_col = (tid % 4) * 4;
    const int b_row = tid / 16;
    const int b_col = (tid % 16) * 4;

    for (int t = 0; t < K; t += BK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            As[a_row][a_col + i] = A[(by + a_row) * K + t + a_col + i];
            Bs[b_row][b_col + i] = B[(t + b_row) * N + bx + b_col + i];
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ra[4], rb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ra[i] = __half2float(As[ty * 4 + i][k]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) rb[j] = __half2float(Bs[k][tx * 4 + j]);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += ra[i] * rb[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            C[(by + ty * 4 + i) * N + bx + tx * 4 + j] = __float2half_rn(acc[i][j]);
}

// V3: Ping-pong Double-Buffered SMEM + uint2 (4x half = 8B) vectorized global loads
__global__ void hgemm_v3_double_buf_vec(const __half* __restrict__ A, const __half* __restrict__ B,
                                        __half* __restrict__ C, int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    alignas(16) __shared__ __half As[2][BM][BK + 8];
    alignas(16) __shared__ __half Bs[2][BK][BN + 8];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..255
    const int tx = threadIdx.x, ty = threadIdx.y;            // 0..15
    const int bx = blockIdx.x * BN, by = blockIdx.y * BM;

    const int a_row = tid / 4, a_col = (tid % 4) * 4;
    const int b_row = tid / 16, b_col = (tid % 16) * 4;
    const int num_tiles = K / BK;

    float acc[4][4] = {{0.0f}};

    // Prologue: load tile 0 into stage 0
    {
        uint2 va = *reinterpret_cast<const uint2*>(&A[(by + a_row) * K + a_col]);
        uint2 vb = *reinterpret_cast<const uint2*>(&B[b_row * N + bx + b_col]);
        *reinterpret_cast<uint2*>(&As[0][a_row][a_col]) = va;
        *reinterpret_cast<uint2*>(&Bs[0][b_row][b_col]) = vb;
    }
    __syncthreads();

    for (int tile = 1; tile <= num_tiles; ++tile) {
        const int cur = (tile - 1) & 1;
        const int nxt = tile & 1;
        uint2 pre_a{}, pre_b{};
        if (tile < num_tiles) {
            const int kt = tile * BK;
            pre_a = *reinterpret_cast<const uint2*>(&A[(by + a_row) * K + kt + a_col]);
            pre_b = *reinterpret_cast<const uint2*>(&B[(kt + b_row) * N + bx + b_col]);
        }
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ra[4], rb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ra[i] = __half2float(As[cur][ty * 4 + i][k]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) rb[j] = __half2float(Bs[cur][k][tx * 4 + j]);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += ra[i] * rb[j];
        }
        if (tile < num_tiles) {
            *reinterpret_cast<uint2*>(&As[nxt][a_row][a_col]) = pre_a;
            *reinterpret_cast<uint2*>(&Bs[nxt][b_row][b_col]) = pre_b;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            C[(by + ty * 4 + i) * N + bx + tx * 4 + j] = __float2half_rn(acc[i][j]);
}

// V3b: Ping-pong Double-Buffered SMEM + uint4 (8x half = 16B) vectorized global loads
__global__ void hgemm_v3_uint4(const __half* __restrict__ A, const __half* __restrict__ B,
                               __half* __restrict__ C, int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    alignas(16) __shared__ __half As[2][BM][BK + 8];
    alignas(16) __shared__ __half Bs[2][BK][BN + 8];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..255
    const int tx = threadIdx.x, ty = threadIdx.y;            // 0..15
    const int bx = blockIdx.x * BN, by = blockIdx.y * BM;

    // 1024 halves per tile = 128 uint4 loads (threads 0..127 load 1 uint4 each for A and B)
    const bool loader = (tid < 128);
    const int a_row = tid >> 1, a_col = (tid & 1) << 3;
    const int b_row = tid >> 3, b_col = (tid & 7) << 3;
    const int num_tiles = K / BK;

    float acc[4][4] = {{0.0f}};

    if (loader) {
        uint4 va = *reinterpret_cast<const uint4*>(&A[(by + a_row) * K + a_col]);
        uint4 vb = *reinterpret_cast<const uint4*>(&B[b_row * N + bx + b_col]);
        *reinterpret_cast<uint4*>(&As[0][a_row][a_col]) = va;
        *reinterpret_cast<uint4*>(&Bs[0][b_row][b_col]) = vb;
    }
    __syncthreads();

    for (int tile = 1; tile <= num_tiles; ++tile) {
        const int cur = (tile - 1) & 1;
        const int nxt = tile & 1;
        uint4 pre_a{}, pre_b{};
        if (loader && tile < num_tiles) {
            const int kt = tile * BK;
            pre_a = *reinterpret_cast<const uint4*>(&A[(by + a_row) * K + kt + a_col]);
            pre_b = *reinterpret_cast<const uint4*>(&B[(kt + b_row) * N + bx + b_col]);
        }
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ra[4], rb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ra[i] = __half2float(As[cur][ty * 4 + i][k]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) rb[j] = __half2float(Bs[cur][k][tx * 4 + j]);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += ra[i] * rb[j];
        }
        if (loader && tile < num_tiles) {
            *reinterpret_cast<uint4*>(&As[nxt][a_row][a_col]) = pre_a;
            *reinterpret_cast<uint4*>(&Bs[nxt][b_row][b_col]) = pre_b;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            C[(by + ty * 4 + i) * N + bx + tx * 4 + j] = __float2half_rn(acc[i][j]);
}

// V4: Warp-tiled Tensor Core WMMA (16x16x16 FP16->FP32 acc), 4 warps/block, double buffered
__global__ void hgemm_v4_wmma_tc(const __half* __restrict__ A, const __half* __restrict__ B,
                                 __half* __restrict__ C, int M, int N, int K) {
#if !defined(ENGINE_WAVE64) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    constexpr int BM = 64, BN = 64, BK = 16;
    constexpr int LDA_S = BK + 8;  // 24 (multiple of 8 halves for WMMA)
    constexpr int LDB_S = BN + 8;  // 72 (multiple of 8 halves for WMMA)

    alignas(16) __shared__ __half As[2][BM][LDA_S];
    alignas(16) __shared__ __half Bs[2][BK][LDB_S];
    __shared__ alignas(16) float Cs[4][256];

    const int tid = threadIdx.x;        // 0..127 (4 warps)
    const int warp_id = tid >> 5;       // 0..3
    const int lane_id = tid & 31;
    const int warp_m = warp_id >> 1;    // 0 or 1 (32 rows per warp)
    const int warp_n = warp_id & 1;     // 0 or 1 (32 cols per warp)

    const int bx = blockIdx.x * BN;
    const int by = blockIdx.y * BM;
    const int num_tiles = K / BK;

    const int a_row = tid >> 1;           // 0..63
    const int a_col = (tid & 1) << 3;     // 0 or 8 (8 halves = 16B)
    const int b_row = tid >> 3;           // 0..15
    const int b_col = (tid & 7) << 3;     // 0,8..56 (8 halves = 16B)

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::fill_fragment(c_frag[i][j], 0.0f);

    // Prologue: load tile 0 into stage 0
    {
        uint4 va = *reinterpret_cast<const uint4*>(&A[(by + a_row) * K + a_col]);
        uint4 vb = *reinterpret_cast<const uint4*>(&B[b_row * N + bx + b_col]);
        *reinterpret_cast<uint4*>(&As[0][a_row][a_col]) = va;
        *reinterpret_cast<uint4*>(&Bs[0][b_row][b_col]) = vb;
    }
    __syncthreads();

    for (int tile = 1; tile <= num_tiles; ++tile) {
        const int cur = (tile - 1) & 1;
        const int nxt = tile & 1;
        uint4 pre_a{}, pre_b{};
        if (tile < num_tiles) {
            const int kt = tile * BK;
            pre_a = *reinterpret_cast<const uint4*>(&A[(by + a_row) * K + kt + a_col]);
            pre_b = *reinterpret_cast<const uint4*>(&B[(kt + b_row) * N + bx + b_col]);
        }

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            wmma::load_matrix_sync(a_frag[i], &As[cur][warp_m * 32 + i * 16][0], LDA_S);
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::load_matrix_sync(b_frag[j], &Bs[cur][0][warp_n * 32 + j * 16], LDB_S);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);

        if (tile < num_tiles) {
            *reinterpret_cast<uint4*>(&As[nxt][a_row][a_col]) = pre_a;
            *reinterpret_cast<uint4*>(&Bs[nxt][b_row][b_col]) = pre_b;
        }
        __syncthreads();
    }

    // Store FP32 accumulators via per-warp SMEM staging -> FP16 global output
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(Cs[warp_id], c_frag[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int g_row0 = by + warp_m * 32 + i * 16;
            const int g_col0 = bx + warp_n * 32 + j * 16;
            #pragma unroll
            for (int e = lane_id; e < 256; e += 32) {
                int r = e >> 4, c = e & 15;
                C[(g_row0 + r) * N + g_col0 + c] = __float2half_rn(Cs[warp_id][e]);
            }
            __syncwarp();
        }
    }
#endif
}

void cpu_ref_small(const std::vector<__half>& A, const std::vector<__half>& B,
                   std::vector<float>& C, int M, int N, int K) {
    C.assign(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            float a = __half2float(A[m * K + k]);
            for (int n = 0; n < N; ++n) {
                C[m * N + n] += a * __half2float(B[k * N + n]);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int M = 4096, N = 4096, K = 4096, warmup = 10, repeats = 50;
    bool flush_l2 = false, include_neg = false;
    std::string only_ver, summary_csv, ext_csv;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--m") && i + 1 < argc) M = parse_pos_int(argv[++i], 1, 65536, "--m");
        else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) N = parse_pos_int(argv[++i], 1, 65536, "--n");
        else if (!std::strcmp(argv[i], "--k") && i + 1 < argc) K = parse_pos_int(argv[++i], 1, 65536, "--k");
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = parse_pos_int(argv[++i], 0, 10000, "--warmup");
        else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = parse_pos_int(argv[++i], 1, 100000, "--repeats");
        else if (!std::strcmp(argv[i], "--only-ver") && i + 1 < argc) only_ver = argv[++i];
        else if (!std::strcmp(argv[i], "--include-neg")) include_neg = true;
        else if (!std::strcmp(argv[i], "--flush-l2")) {
            if (i + 1 < argc && argv[i + 1][0] != '-') flush_l2 = (parse_pos_int(argv[++i], 0, 1, "--flush-l2") != 0);
            else flush_l2 = true;
        }
        else if (!std::strcmp(argv[i], "--summary-csv") && i + 1 < argc) summary_csv = argv[++i];
        else if (!std::strcmp(argv[i], "--ext-csv") && i + 1 < argc) ext_csv = argv[++i];
    }

    const size_t szA = static_cast<size_t>(M) * K;
    const size_t szB = static_cast<size_t>(K) * N;
    const size_t szC = static_cast<size_t>(M) * N;
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    const std::string shape_str = std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<__half> hA(szA), hB(szB), hC(szC), hRef(szC);
    for (size_t i = 0; i < szA; ++i) hA[i] = __float2half_rn(dist(rng));
    for (size_t i = 0; i < szB; ++i) hB[i] = __float2half_rn(dist(rng));

    __half *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, szA * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dB, szB * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dC, szC * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), szA * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), szB * sizeof(__half), cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;

    // Row-major C = A * B => column-major C^T = B^T * A^T (swap A/B and M/N)
    auto launch_cublas = [&] {
        CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                  N, M, K, &alpha,
                                  dB, CUDA_R_16F, N,
                                  dA, CUDA_R_16F, K,
                                  &beta, dC, CUDA_R_16F, N,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };

    // Compute reference via cuBLAS (and cross-check cuBLAS vs CPU on small shape!)
    CUDA_CHECK(cudaMemset(dC, 0, szC * sizeof(__half)));
    launch_cublas();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hRef.data(), dC, szC * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> ref_f32(szC);
    for (size_t i = 0; i < szC; ++i) ref_f32[i] = __half2float(hRef[i]);

    if (static_cast<double>(M) * N * K <= 256.0 * 256.0 * 256.0) {
        std::vector<float> cpu_c;
        cpu_ref_small(hA, hB, cpu_c, M, N, K);
        ErrMetrics ce = compute_err(cpu_c, ref_f32);
        std::printf("[VERIFY] cuBLAS vs CPU FP32 ref (%s): max_abs=%.3e max_rel=%.3e\n",
                    shape_str.c_str(), ce.max_abs, ce.max_rel);
    }

    const float cublas_ms = time_kernel_ms_ex(launch_cublas, warmup, repeats, flush_l2);
    const double cublas_tflops = (flops / 1e12) / (cublas_ms / 1e3);

    auto run_one = [&](const std::string& name, auto launch, int rep_override = 0) {
        if (!should_run_ver(only_ver, name)) return;
        int rep = (rep_override > 0) ? rep_override : repeats;
        int wup = std::min(warmup, std::max(2, rep / 4));
        CUDA_CHECK(cudaMemset(dC, 0, szC * sizeof(__half)));
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, szC * sizeof(__half), cudaMemcpyDeviceToHost));
        std::vector<float> got_f32(szC);
        for (size_t i = 0; i < szC; ++i) got_f32[i] = __half2float(hC[i]);
        ErrMetrics err = compute_err(ref_f32, got_f32);
        assert_finite_metrics(err, "hgemm_" + name);
        const std::string nvtx_tag = std::string("hgemm_") + name + (flush_l2 ? "_cold" : "_hot");
        float ms = 0.0f;
        {
            ScopedNvtxRange r(nvtx_tag.c_str());
            ms = time_kernel_ms_ex(launch, wup, rep, flush_l2);
        }
        const double tflops = (flops / 1e12) / (ms / 1e3);
        const double pct_cublas = 100.0 * tflops / cublas_tflops;

        std::printf("[HGEMM fp16%s] %-18s %-16s %8.4f ms  %7.2f TFLOPS  %5.1f%% cuBLAS  max_abs=%.2e\n",
                    flush_l2 ? " COLD" : "", name.c_str(), shape_str.c_str(), ms, tflops, pct_cublas, err.max_abs);
        char bbuf[64], cbuf[64], nbuf[160];
        std::snprintf(bbuf, sizeof(bbuf), "%.2fTFLOPS(cuBLAS)", cublas_tflops);
        std::snprintf(cbuf, sizeof(cbuf), "%.2fTFLOPS(%.1f%%)", tflops, pct_cublas);
        std::snprintf(nbuf, sizeof(nbuf), "pct_cublas=%.1f%%;max_abs=%.2e;acc=fp32;l2=%s",
                      pct_cublas, err.max_abs, flush_l2 ? "cold" : "hot");
        log_benchmark_row(summary_csv, ext_csv, "hgemm", "hgemm_" + name, "fp16", shape_str,
                          bbuf, cbuf, nbuf, ms, 0.0, tflops, err.max_abs, err.max_rel, tflops / cublas_tflops);
    };

    const double work = static_cast<double>(M) * N * K;
    if (work <= 2048.0 * 2048.0 * 2048.0) {
        dim3 b0(16, 16), g0((N + 15) / 16, (M + 15) / 16);
        run_one("v0_naive", [&] { hgemm_v0_naive<<<g0, b0>>>(dA, dB, dC, M, N, K); }, 5);
    } else {
        std::printf("[HGEMM fp16] %-18s %-16s SKIPPED (work>2048^3)\n", "v0_naive", shape_str.c_str());
    }

    dim3 b1(32, 32), g1((N + 31) / 32, (M + 31) / 32);
    run_one("v1_smem_tile", [&] { hgemm_v1_smem<<<g1, b1>>>(dA, dB, dC, M, N, K); },
            work > 4096.0 * 4096.0 * 4096.0 ? 5 : 20);

    if (M % 64 == 0 && N % 64 == 0 && K % 16 == 0) {
        dim3 b2(16, 16), g2(N / 64, M / 64);
        if (include_neg || (should_run_ver(only_ver, "v2_nopad") && !only_ver.empty())) {
            run_one("v2_nopad", [&] { hgemm_v2_nopad<<<g2, b2>>>(dA, dB, dC, M, N, K); },
                    work > 4096.0 * 4096.0 * 4096.0 ? 10 : 30);
        }
        if (include_neg || (should_run_ver(only_ver, "v2_pad1") && !only_ver.empty())) {
            run_one("v2_pad1", [&] { hgemm_v2_pad1<<<g2, b2>>>(dA, dB, dC, M, N, K); },
                    work > 4096.0 * 4096.0 * 4096.0 ? 10 : 30);
        }
        run_one("v2_reg_block_2d", [&] { hgemm_v2_reg_block_2d<<<g2, b2>>>(dA, dB, dC, M, N, K); },
                work > 4096.0 * 4096.0 * 4096.0 ? 10 : 30);
        run_one("v3_double_buf_vec", [&] { hgemm_v3_double_buf_vec<<<g2, b2>>>(dA, dB, dC, M, N, K); },
                work > 4096.0 * 4096.0 * 4096.0 ? 10 : 30);
        if (include_neg || (should_run_ver(only_ver, "v3_uint4") && !only_ver.empty())) {
            run_one("v3_uint4", [&] { hgemm_v3_uint4<<<g2, b2>>>(dA, dB, dC, M, N, K); },
                    work > 4096.0 * 4096.0 * 4096.0 ? 10 : 30);
        }
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        if (prop.major >= 7 && prop.warpSize == 32) {
            dim3 b4(128), g4(N / 64, M / 64);
            run_one("v4_wmma_tc", [&] { hgemm_v4_wmma_tc<<<g4, b4>>>(dA, dB, dC, M, N, K); });
        } else {
            std::printf("[HGEMM fp16] v4_wmma_tc skipped (requires SM >= 7.0 && warpSize == 32; got %d.%d warp=%d)\n",
                        prop.major, prop.minor, prop.warpSize);
        }
    } else {
        std::printf("[HGEMM fp16] v2/v3/v4 skipped (requires M%%64==0, N%%64==0, K%%16==0)\n");
    }
    run_one("v5_cublas_tc", launch_cublas);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return 0;
}
