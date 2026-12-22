#pragma once

#include "backend.hpp"
#include "kv_cache.hpp"
#include "model_config.hpp"
#include "status.hpp"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine {

struct LayerWeights {
    std::vector<float> attn_norm;  // [hidden]
    std::vector<float> wq;         // [hidden, hidden]
    std::vector<float> wk;         // [kv_dim, hidden]
    std::vector<float> wv;         // [kv_dim, hidden]
    std::vector<float> wo;         // [hidden, hidden]
    std::vector<float> ffn_norm;   // [hidden]
    std::vector<float> w_gate;     // [inter, hidden]
    std::vector<float> w_up;       // [inter, hidden]
    std::vector<float> w_down;     // [hidden, inter]
};

struct ModelWeights {
    std::vector<float> token_emb;  // [vocab, hidden]
    std::vector<LayerWeights> layers;
    std::vector<float> final_norm; // [hidden]
    std::vector<float> lm_head;    // [vocab, hidden]
};

ModelWeights init_deterministic_weights(const TransformerConfig& cfg, uint32_t seed = 2026);

class LlamaEngine {
public:
    LlamaEngine(TransformerConfig cfg, ModelWeights weights, std::unique_ptr<IBackend> backend);

    Status forward_step(int token_id, int pos, std::vector<float>& logits_out,
                        const AblationFlags& flags);
    Status generate(const std::vector<int>& prompt_ids, int gen_steps,
                    const AblationFlags& flags, std::vector<int>& out_tokens,
                    std::vector<float>& last_logits, StepMetrics& metrics);
    void reset();
    const char* backend_name() const noexcept { return backend_->name(); }
    const KVCachePool& kv_cache() const noexcept { return kv_; }
    const Status& init_status() const noexcept { return init_status_; }

private:
    TransformerConfig cfg_;
    ModelWeights weights_;
    std::unique_ptr<IBackend> backend_;
    KVCachePool kv_;
    Status init_status_ = Status::Ok();
    std::unordered_map<int, std::string> decode_cache_;

    // Reusable scratch buffers (zero per-step heap allocation).
    std::vector<float> x_, x_norm_, q_, k_, v_, attn_out_, proj_out_, res_, gate_, up_, ffn_mid_, ffn_out_;
};

std::unique_ptr<IBackend> make_cpu_backend();
#if defined(ENGINE_USE_CUDA) || defined(ENGINE_USE_MACA)
std::unique_ptr<IBackend> make_gpu_backend();
struct ArgmaxAblationStats {
    double naive_ms_per_step = 0.0;
    double opt_ms_per_step = 0.0;
    double speedup = 1.0;
    int token_naive = -1;
    int token_opt = -1;
};
Status run_gpu_argmax_ablation(int vocab_size, int steps, int warmup, ArgmaxAblationStats& stats);
#endif

}  // namespace engine
