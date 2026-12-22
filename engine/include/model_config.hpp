#pragma once

#include <cstdint>

namespace engine {

struct TransformerConfig {
    int vocab_size = 512;
    int hidden_dim = 128;
    int intermediate_size = 352;
    int num_layers = 2;
    int num_q_heads = 4;
    int num_kv_heads = 4;   // set < num_q_heads for GQA (e.g. Qwen3-8B: 32/8)
    int head_dim = 32;      // must satisfy num_q_heads * head_dim == hidden_dim (for clean bring-up)
    int max_seq_len = 64;
    int kv_block_size = 16; // paged block metadata granularity
    float rms_eps = 1e-6f;
    float rope_theta = 10000.0f;

    int kv_dim() const noexcept { return num_kv_heads * head_dim; }
    bool valid() const noexcept {
        return vocab_size > 0 && hidden_dim > 0 && intermediate_size > 0 &&
               num_layers > 0 && num_q_heads > 0 && num_kv_heads > 0 &&
               (num_q_heads % num_kv_heads == 0) && head_dim > 0 &&
               (head_dim % 2 == 0) && (num_q_heads * head_dim == hidden_dim) &&
               max_seq_len > 0 && kv_block_size > 0;
    }
};

struct AblationFlags {
    bool gpu_argmax = true;
    bool reuse_token_buf = true;
    bool decode_cache = true;
};

struct StepMetrics {
    int layers_executed = 0;
    int tokens_generated = 0;
    double prefill_ms = 0.0;
    double decode_ms_total = 0.0;
    double decode_ms_per_tok = 0.0;
    double kv_utilization = 0.0;
};

}  // namespace engine
