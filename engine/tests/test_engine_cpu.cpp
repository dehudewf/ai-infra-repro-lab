#include "transformer_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

int main() {
    // 1. MHA & GQA end-to-end Decoder verification
    for (int kv_heads : {4, 2}) {
        engine::TransformerConfig cfg;
        cfg.num_q_heads = 4;
        cfg.num_kv_heads = kv_heads;
        cfg.head_dim = 32;
        cfg.hidden_dim = 128;
        cfg.intermediate_size = 352;
        cfg.num_layers = 2;
        cfg.vocab_size = 256;
        cfg.max_seq_len = 32;
        cfg.kv_block_size = 16;

        auto weights = engine::init_deterministic_weights(cfg, 42);
        engine::LlamaEngine eng(cfg, weights, engine::make_cpu_backend());
        std::vector<int> toks; std::vector<float> logits; engine::StepMetrics m;
        auto st = eng.generate({1, 5, 9, 13}, 6, {}, toks, logits, m);
        assert(st.ok());
        assert(toks.size() == 6);
        assert(m.kv_utilization > 0.0 && m.kv_utilization <= 1.0);
        for (float v : logits) assert(std::isfinite(v));

        // 2. Boundary: invalid token_id must return INVALID_ARGUMENT
        auto bad_tok = eng.forward_step(cfg.vocab_size + 10, 0, logits, {});
        assert(!bad_tok.ok() && bad_tok.code == engine::ErrorCode::INVALID_ARGUMENT);

        // 3. Boundary: exceeding max_seq_len must return OOM_DEVICE
        auto oom = eng.forward_step(1, cfg.max_seq_len, logits, {});
        assert(!oom.ok() && oom.code == engine::ErrorCode::OOM_DEVICE);

        // 4. Boundary: KV cache reset returns utilization to 0
        eng.reset();
        assert(eng.kv_cache().utilization() == 0.0);
    }

    // 5. Boundary: NaN logits caught by argmax
    auto cpu = engine::make_cpu_backend();
    std::vector<float> bad = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
    int out_tok = -1;
    auto nan_st = cpu->argmax(engine::TensorView::make_1d(bad.data(), 3), out_tok, false, false);
    assert(!nan_st.ok() && nan_st.code == engine::ErrorCode::NUMERICAL_NAN);

    // 6. Boundary: RoPE at pos=0 must be identity
    std::vector<float> q = {1.0f, 2.0f, 3.0f, 4.0f};
    auto rq = q;
    auto vq = engine::TensorView::make_1d(rq.data(), 4);
    assert(cpu->rope_inplace(vq, 1, 4, 0, 10000.0f).ok());
    for (size_t i = 0; i < 4; ++i) assert(std::fabs(rq[i] - q[i]) < 1e-6f);

    std::printf("[PASS] engine CPU tests: MHA/GQA decode, KV bounds, NaN guard, RoPE pos=0 OK\n");
    return 0;
}
