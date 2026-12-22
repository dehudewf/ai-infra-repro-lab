#include "tensor_ops.hpp"

#include <cmath>
#include <limits>

namespace micro {

void cpu_add(const float* a, const float* b, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}

void cpu_rmsnorm(const float* x, const float* w, float* out, int hidden, float eps) {
    double sq = 0.0;
    for (int i = 0; i < hidden; ++i) sq += double(x[i]) * double(x[i]);
    const float inv = static_cast<float>(1.0 / std::sqrt(sq / hidden + eps));
    for (int i = 0; i < hidden; ++i) out[i] = x[i] * inv * w[i];
}

void cpu_matvec(const float* w, const float* x, float* out, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* wr = w + static_cast<size_t>(r) * cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += wr[c] * x[c];
        out[r] = acc;
    }
}

void cpu_embedding(const float* table, int token_id, float* out, int hidden) {
    const float* row = table + static_cast<size_t>(token_id) * hidden;
    for (int i = 0; i < hidden; ++i) out[i] = row[i];
}

void cpu_rope_inplace(float* qk, int num_heads, int head_dim, int pos) {
    const int half = head_dim / 2;
    for (int h = 0; h < num_heads; ++h) {
        float* head = qk + static_cast<size_t>(h) * head_dim;
        for (int d = 0; d < half; ++d) {
            float freq = std::pow(10000.0f, -2.0f * d / static_cast<float>(head_dim));
            float ang = static_cast<float>(pos) * freq;
            float c = std::cos(ang), s = std::sin(ang);
            float x1 = head[d], x2 = head[d + half];
            head[d] = x1 * c - x2 * s;
            head[d + half] = x2 * c + x1 * s;
        }
    }
}

int cpu_argmax(const float* logits, int vocab_size) {
    int best_idx = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }
    return best_idx;
}

}  // namespace micro
