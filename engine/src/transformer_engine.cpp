#include "transformer_engine.hpp"

#include <chrono>
#include <cmath>
#include <random>

namespace engine {

ModelWeights init_deterministic_weights(const TransformerConfig& cfg, uint32_t seed) {
    std::mt19937 rng(seed);
    const float s_hid = 1.0f / std::sqrt(static_cast<float>(cfg.hidden_dim));
    const float s_ffn = 1.0f / std::sqrt(static_cast<float>(cfg.intermediate_size));
    std::uniform_real_distribution<float> d_hid(-s_hid, s_hid);
    std::uniform_real_distribution<float> d_ffn(-s_ffn, s_ffn);

    auto fill = [&](size_t n, auto& dist) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
        return v;
    };

    ModelWeights w;
    w.token_emb = fill(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_dim, d_hid);
    w.final_norm.assign(cfg.hidden_dim, 1.0f);
    w.lm_head = fill(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_dim, d_hid);
    w.layers.resize(cfg.num_layers);
    const int kvd = cfg.kv_dim();
    for (int l = 0; l < cfg.num_layers; ++l) {
        LayerWeights& lw = w.layers[l];
        lw.attn_norm.assign(cfg.hidden_dim, 1.0f);
        lw.wq = fill(static_cast<size_t>(cfg.hidden_dim) * cfg.hidden_dim, d_hid);
        lw.wk = fill(static_cast<size_t>(kvd) * cfg.hidden_dim, d_hid);
        lw.wv = fill(static_cast<size_t>(kvd) * cfg.hidden_dim, d_hid);
        lw.wo = fill(static_cast<size_t>(cfg.hidden_dim) * cfg.hidden_dim, d_hid);
        lw.ffn_norm.assign(cfg.hidden_dim, 1.0f);
        lw.w_gate = fill(static_cast<size_t>(cfg.intermediate_size) * cfg.hidden_dim, d_hid);
        lw.w_up = fill(static_cast<size_t>(cfg.intermediate_size) * cfg.hidden_dim, d_hid);
        lw.w_down = fill(static_cast<size_t>(cfg.hidden_dim) * cfg.intermediate_size, d_ffn);
    }
    return w;
}

LlamaEngine::LlamaEngine(TransformerConfig cfg, ModelWeights weights,
                         std::unique_ptr<IBackend> backend)
    : cfg_(cfg), weights_(std::move(weights)), backend_(std::move(backend)) {
    const int h = cfg_.hidden_dim;
    const int kvd = cfg_.kv_dim();
    const int inter = cfg_.intermediate_size;
    x_.resize(h);
    x_norm_.resize(h);
    q_.resize(h);
    k_.resize(kvd);
    v_.resize(kvd);
    attn_out_.resize(h);
    proj_out_.resize(h);
    res_.resize(h);
    gate_.resize(inter);
    up_.resize(inter);
    ffn_mid_.resize(inter);
    ffn_out_.resize(h);
    init_status_ = kv_.init(cfg_.num_layers, cfg_.max_seq_len, kvd, cfg_.kv_block_size);
    if (init_status_.ok()) {
        for (int i = 0; i < cfg_.vocab_size; ++i) decode_cache_[i] = "tok_" + std::to_string(i);
    }
}

void LlamaEngine::reset() { kv_.reset_seq(); }

Status LlamaEngine::forward_step(int token_id, int pos, std::vector<float>& logits_out,
                                 const AblationFlags& /*flags*/) {
    ENGINE_TRY(init_status_);
    if (!cfg_.valid()) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT, "Invalid TransformerConfig");
    }
    if (token_id < 0 || token_id >= cfg_.vocab_size) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT, "token_id out of vocab range");
    }
    ENGINE_TRY(kv_.ensure_capacity_for_pos(pos));

    const int h = cfg_.hidden_dim;
    const int kvd = cfg_.kv_dim();
    const int inter = cfg_.intermediate_size;
    auto t_emb = TensorView::make_2d(weights_.token_emb.data(), cfg_.vocab_size, h);
    auto t_x = TensorView::make_1d(x_.data(), h);
    ENGINE_TRY(backend_->embedding(t_emb, token_id, t_x));

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const LayerWeights& lw = weights_.layers[l];
        auto t_xn = TensorView::make_1d(x_norm_.data(), h);
        auto t_an = TensorView::make_1d(const_cast<float*>(lw.attn_norm.data()), h);
        ENGINE_TRY(backend_->rmsnorm(t_x, t_an, cfg_.rms_eps, t_xn));

        auto t_q = TensorView::make_1d(q_.data(), h);
        auto t_k = TensorView::make_1d(k_.data(), kvd);
        auto t_v = TensorView::make_1d(v_.data(), kvd);
        ENGINE_TRY(backend_->matvec(TensorView::make_2d(const_cast<float*>(lw.wq.data()), h, h), t_xn, t_q));
        ENGINE_TRY(backend_->matvec(TensorView::make_2d(const_cast<float*>(lw.wk.data()), kvd, h), t_xn, t_k));
        ENGINE_TRY(backend_->matvec(TensorView::make_2d(const_cast<float*>(lw.wv.data()), kvd, h), t_xn, t_v));

        ENGINE_TRY(backend_->rope_inplace(t_q, cfg_.num_q_heads, cfg_.head_dim, pos, cfg_.rope_theta));
        ENGINE_TRY(backend_->rope_inplace(t_k, cfg_.num_kv_heads, cfg_.head_dim, pos, cfg_.rope_theta));

        // Write current K/V slice into KV cache pool for this layer & position.
        std::copy(k_.begin(), k_.end(), kv_.k_ptr(l, pos));
        std::copy(v_.begin(), v_.end(), kv_.v_ptr(l, pos));

        auto t_ao = TensorView::make_1d(attn_out_.data(), h);
        ENGINE_TRY(backend_->attention_decode(t_q, kv_.k_ptr(l, 0), kv_.v_ptr(l, 0),
                                              pos + 1, cfg_.num_q_heads, cfg_.num_kv_heads,
                                              cfg_.head_dim, t_ao));

        auto t_po = TensorView::make_1d(proj_out_.data(), h);
        ENGINE_TRY(backend_->matvec(TensorView::make_2d(const_cast<float*>(lw.wo.data()), h, h), t_ao, t_po));
        auto t_res = TensorView::make_1d(res_.data(), h);
        ENGINE_TRY(backend_->add(t_x, t_po, t_res));
        std::swap(x_, res_);
        t_x = TensorView::make_1d(x_.data(), h);

        auto t_fn = TensorView::make_1d(const_cast<float*>(lw.ffn_norm.data()), h);
        ENGINE_TRY(backend_->rmsnorm(t_x, t_fn, cfg_.rms_eps, t_xn));
        auto t_g = TensorView::make_1d(gate_.data(), inter);
        auto t_u = TensorView::make_1d(up_.data(), inter);
        auto t_m = TensorView::make_1d(ffn_mid_.data(), inter);
        auto t_fo = TensorView::make_1d(ffn_out_.data(), h);
        ENGINE_TRY(backend_->matvec(TensorView::make_2d(const_cast<float*>(lw.w_gate.data()), inter, h), t_xn, t_g));
        ENGINE_TRY(backend_->matvec(TensorView::make_2d(const_cast<float*>(lw.w_up.data()), inter, h), t_xn, t_u));
        ENGINE_TRY(backend_->swiglu(t_g, t_u, t_m));
        ENGINE_TRY(backend_->matvec(TensorView::make_2d(const_cast<float*>(lw.w_down.data()), h, inter), t_m, t_fo));

        t_res = TensorView::make_1d(res_.data(), h);
        ENGINE_TRY(backend_->add(t_x, t_fo, t_res));
        std::swap(x_, res_);
        t_x = TensorView::make_1d(x_.data(), h);
    }

    auto t_xn = TensorView::make_1d(x_norm_.data(), h);
    ENGINE_TRY(backend_->rmsnorm(t_x, TensorView::make_1d(weights_.final_norm.data(), h), cfg_.rms_eps, t_xn));
    logits_out.resize(cfg_.vocab_size);
    auto t_lg = TensorView::make_1d(logits_out.data(), cfg_.vocab_size);
    ENGINE_TRY(backend_->matvec(TensorView::make_2d(weights_.lm_head.data(), cfg_.vocab_size, h), t_xn, t_lg));
    return backend_->sync();
}

Status LlamaEngine::generate(const std::vector<int>& prompt_ids, int gen_steps,
                             const AblationFlags& flags, std::vector<int>& out_tokens,
                             std::vector<float>& last_logits, StepMetrics& metrics) {
    if (prompt_ids.empty() || gen_steps < 0) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT, "Empty prompt or negative gen_steps");
    }
    reset();
    out_tokens.clear();
    int pos = 0;

    auto t_p0 = std::chrono::steady_clock::now();
    for (int tid : prompt_ids) {
        ENGINE_TRY(forward_step(tid, pos++, last_logits, flags));
    }
    auto t_p1 = std::chrono::steady_clock::now();
    metrics.prefill_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();

    auto t_d0 = std::chrono::steady_clock::now();
    for (int s = 0; s < gen_steps; ++s) {
        int next_tok = 0;
        ENGINE_TRY(backend_->argmax(TensorView::make_1d(last_logits.data(), cfg_.vocab_size),
                                    next_tok, flags.gpu_argmax, flags.reuse_token_buf));
        if (flags.decode_cache) {
            auto it = decode_cache_.find(next_tok);
            (void)it;
        }
        out_tokens.push_back(next_tok);
        if (s + 1 < gen_steps) {
            ENGINE_TRY(forward_step(next_tok, pos++, last_logits, flags));
        }
    }
    auto t_d1 = std::chrono::steady_clock::now();
    metrics.decode_ms_total = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
    metrics.decode_ms_per_tok = gen_steps > 0 ? metrics.decode_ms_total / gen_steps : 0.0;
    metrics.layers_executed = cfg_.num_layers;
    metrics.tokens_generated = static_cast<int>(out_tokens.size());
    metrics.kv_utilization = kv_.utilization();
    return Status::Ok();
}

}  // namespace engine
