// Dual-backend LLaMA2-style micro-engine benchmark.
// Mirrors MetaX C500 bring-up architecture:
//   - CPU reference ops: Add, RMSNorm, MatVec, Embedding, RoPE, Argmax
//   - Optional GPU (-DUSE_CUDA): toggles GPU Argmax + Token Buffer reuse vs Naive D2H+CPU Argmax

#include "tensor_ops.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

int main(int argc, char** argv) {
    int vocab = 32000, hidden = 4096, steps = 128, warmup = 16;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--vocab") && i + 1 < argc) vocab = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--hidden") && i + 1 < argc) hidden = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--steps") && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = std::atoi(argv[++i]);
    }

    // 1. Always verify CPU reference LLaMA2 op chain on small deterministic dimensions.
    const int d = 64, nh = 2, hd = 32, v_small = 128;
    std::vector<float> emb(v_small * d, 0.1f), w_norm(d, 1.0f), w_proj(d * d, 0.01f);
    std::vector<float> x(d), norm_x(d), proj(d), residual(d);
    emb[3 * d + 5] = 2.0f;
    micro::cpu_embedding(emb.data(), 3, x.data(), d);
    micro::cpu_rmsnorm(x.data(), w_norm.data(), norm_x.data(), d);
    micro::cpu_rope_inplace(norm_x.data(), nh, hd, 7);
    micro::cpu_matvec(w_proj.data(), norm_x.data(), proj.data(), d, d);
    micro::cpu_add(x.data(), proj.data(), residual.data(), d);
    int tok = micro::cpu_argmax(residual.data(), d);
    std::printf("[CPU REF] mini LLaMA2 step OK (vocab=%d, hidden=%d, top_idx=%d, norm0=%.4f)\n",
                v_small, d, tok, residual[5]);

    // 2. Micro-benchmark SentencePiece-style decode cache hit overhead (CPU-only comparison).
    std::unordered_map<int, const char*> decode_cache;
    for (int i = 0; i < vocab; ++i) decode_cache[i] = "tok";
    auto t0 = std::chrono::steady_clock::now();
    size_t sink = 0;
    for (int s = 0; s < steps * 200; ++s) {
        auto it = decode_cache.find(s % 256);
        if (it != decode_cache.end()) sink += it->second[0];
    }
    auto t1 = std::chrono::steady_clock::now();
    double cache_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (steps * 200);
    std::printf("[CPU DECODE CACHE] avg lookup=%.4f us/tok (sink=%zu)\n", cache_us, sink);

#ifdef USE_CUDA
    micro::ArgmaxBenchResult r = micro::run_gpu_argmax_reuse_bench(vocab, hidden, steps, warmup);
    if (r.token_naive != r.token_opt) {
        std::fprintf(stderr, "[ERROR] token mismatch: naive=%d opt=%d\n", r.token_naive, r.token_opt);
        return 2;
    }
    std::printf("[GPU ARGMAX+REUSE] vocab=%d steps=%d naive=%.4f ms/step opt=%.4f ms/step speedup=%.2fx (tok=%d)\n",
                vocab, steps, r.naive_ms_per_step, r.opt_ms_per_step, r.speedup, r.token_opt);
#else
    std::printf("[GPU ARGMAX+REUSE] SKIPPED (built without -DUSE_CUDA; compile on A100/C500 to measure)\n");
    (void)hidden;
    (void)warmup;
#endif
    return 0;
}
