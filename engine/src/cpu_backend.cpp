#include "backend.hpp"

#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace engine {

class CpuBackend final : public IBackend {
public:
    const char* name() const noexcept override { return "cpu_fp32_golden"; }

    Status add(const TensorView& a, const TensorView& b, TensorView& out) override {
        const size_t n = a.numel();
        if (n == 0 || b.numel() != n || out.numel() != n) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "add shape mismatch");
        }
        const float* pa = a.f32();
        const float* pb = b.f32();
        float* po = out.f32();
        for (size_t i = 0; i < n; ++i) po[i] = pa[i] + pb[i];
        return Status::Ok();
    }

    Status rmsnorm(const TensorView& x, const TensorView& w, float eps, TensorView& out) override {
        const size_t n = x.numel();
        if (n == 0 || w.numel() != n || out.numel() != n) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "rmsnorm shape mismatch");
        }
        const float* px = x.f32();
        const float* pw = w.f32();
        float* po = out.f32();
        double sq = 0.0;
        for (size_t i = 0; i < n; ++i) sq += double(px[i]) * double(px[i]);
        const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + eps));
        for (size_t i = 0; i < n; ++i) po[i] = px[i] * inv * pw[i];
        return Status::Ok();
    }

    Status rope_inplace(TensorView& qk, int num_heads, int head_dim, int pos, float theta) override {
        if (num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 ||
            qk.numel() != static_cast<size_t>(num_heads * head_dim) || pos < 0) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "rope_inplace invalid args");
        }
        const int half = head_dim / 2;
        float* p = qk.f32();
        for (int h = 0; h < num_heads; ++h) {
            float* head = p + static_cast<size_t>(h) * head_dim;
            for (int d = 0; d < half; ++d) {
                float freq = std::pow(theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
                float ang = static_cast<float>(pos) * freq;
                float c = std::cos(ang), s = std::sin(ang);
                float x1 = head[d], x2 = head[d + half];
                head[d] = x1 * c - x2 * s;
                head[d + half] = x2 * c + x1 * s;
            }
        }
        return Status::Ok();
    }

    Status matvec(const TensorView& w, const TensorView& x, TensorView& out) override {
        if (w.ndim != 2 || x.numel() != static_cast<size_t>(w.shape[1]) ||
            out.numel() != static_cast<size_t>(w.shape[0])) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "matvec shape mismatch");
        }
        const int64_t rows = w.shape[0], cols = w.shape[1];
        const float* pw = w.f32();
        const float* px = x.f32();
        float* po = out.f32();
        for (int64_t r = 0; r < rows; ++r) {
            const float* wr = pw + r * cols;
            double acc = 0.0;
            for (int64_t c = 0; c < cols; ++c) acc += double(wr[c]) * double(px[c]);
            po[r] = static_cast<float>(acc);
        }
        return Status::Ok();
    }

    Status embedding(const TensorView& table, int token_id, TensorView& out) override {
        if (table.ndim != 2 || token_id < 0 || token_id >= table.shape[0] ||
            out.numel() != static_cast<size_t>(table.shape[1])) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "embedding token_id/shape out of range");
        }
        const int64_t hidden = table.shape[1];
        const float* row = table.f32() + static_cast<size_t>(token_id) * hidden;
        float* po = out.f32();
        for (int64_t i = 0; i < hidden; ++i) po[i] = row[i];
        return Status::Ok();
    }

    Status swiglu(const TensorView& gate, const TensorView& up, TensorView& out) override {
        const size_t n = gate.numel();
        if (n == 0 || up.numel() != n || out.numel() != n) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "swiglu shape mismatch");
        }
        const float* pg = gate.f32();
        const float* pu = up.f32();
        float* po = out.f32();
        for (size_t i = 0; i < n; ++i) {
            float g = pg[i];
            float silu = g / (1.0f + std::exp(-g));
            po[i] = silu * pu[i];
        }
        return Status::Ok();
    }

    Status attention_decode(const TensorView& q, const float* k_layer_base,
                            const float* v_layer_base, int seq_len, int num_q_heads,
                            int num_kv_heads, int head_dim, TensorView& out) override {
        if (seq_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
            (num_q_heads % num_kv_heads) != 0 || head_dim <= 0) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "attention_decode invalid dims");
        }
        const int kv_dim = num_kv_heads * head_dim;
        const int group = num_q_heads / num_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const float* pq = q.f32();
        float* po = out.f32();
        std::vector<float> scores(static_cast<size_t>(seq_len));

        for (int h = 0; h < num_q_heads; ++h) {
            const int kvh = h / group;
            const float* qh = pq + static_cast<size_t>(h) * head_dim;
            float max_s = -std::numeric_limits<float>::infinity();
            for (int t = 0; t < seq_len; ++t) {
                const float* kt = k_layer_base + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
                scores[t] = dot * scale;
                if (scores[t] > max_s) max_s = scores[t];
            }
            double sum_e = 0.0;
            for (int t = 0; t < seq_len; ++t) {
                float e = std::exp(scores[t] - max_s);
                scores[t] = e;
                sum_e += e;
            }
            float inv_sum = static_cast<float>(1.0 / sum_e);
            float* oh = po + static_cast<size_t>(h) * head_dim;
            for (int d = 0; d < head_dim; ++d) oh[d] = 0.0f;
            for (int t = 0; t < seq_len; ++t) {
                float w = scores[t] * inv_sum;
                const float* vt = v_layer_base + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) oh[d] += w * vt[d];
            }
        }
        return Status::Ok();
    }

    Status argmax(const TensorView& logits, int& out_token, bool /*use_gpu*/,
                  bool /*reuse_buf*/) override {
        const size_t n = logits.numel();
        if (n == 0) return Status::Error(ErrorCode::INVALID_ARGUMENT, "argmax empty logits");
        const float* p = logits.f32();
        int best_i = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(p[i])) {
                return Status::Error(ErrorCode::NUMERICAL_NAN, "NaN/Inf in logits");
            }
            if (p[i] > best_v) {
                best_v = p[i];
                best_i = static_cast<int>(i);
            }
        }
        out_token = best_i;
        return Status::Ok();
    }

    Status sync() override { return Status::Ok(); }
};

std::unique_ptr<IBackend> make_cpu_backend() {
    return std::make_unique<CpuBackend>();
}

}  // namespace engine
