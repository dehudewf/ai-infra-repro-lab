#pragma once

#include "status.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace engine {

// Lightweight KV Cache pool modeling Paged-block allocation metadata alongside contiguous
// per-layer [max_seq_len, kv_dim] storage so both CPU Golden and GPU backends stay easy to audit.
struct KVCachePool {
    int num_layers = 0;
    int max_seq_len = 0;
    int kv_dim = 0;
    int block_size = 16;
    int max_blocks = 0;

    std::vector<int> free_blocks;
    std::vector<int> allocated_blocks;

    // Backing host buffers (used directly by CPU backend; GPU backend mirrors via device buffers).
    std::vector<float> k_data;
    std::vector<float> v_data;

    Status init(int layers, int max_seq, int kv_d, int blk_sz = 16) {
        if (layers <= 0 || max_seq <= 0 || kv_d <= 0 || blk_sz <= 0) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "Invalid KV cache dimensions");
        }
        num_layers = layers;
        max_seq_len = max_seq;
        kv_dim = kv_d;
        block_size = blk_sz;
        max_blocks = (max_seq + blk_sz - 1) / blk_sz;
        free_blocks.clear();
        allocated_blocks.clear();
        for (int b = max_blocks - 1; b >= 0; --b) free_blocks.push_back(b);

        const size_t total = static_cast<size_t>(layers) * max_seq * kv_d;
        k_data.assign(total, 0.0f);
        v_data.assign(total, 0.0f);
        return Status::Ok();
    }

    Status ensure_capacity_for_pos(int pos) {
        if (pos < 0 || pos >= max_seq_len) {
            return Status::Error(ErrorCode::OOM_DEVICE, "KV Cache position exceeds max_seq_len");
        }
        const int needed_blocks = (pos / block_size) + 1;
        while (static_cast<int>(allocated_blocks.size()) < needed_blocks) {
            if (free_blocks.empty()) {
                return Status::Error(ErrorCode::OOM_DEVICE, "KV Cache block pool exhausted");
            }
            allocated_blocks.push_back(free_blocks.back());
            free_blocks.pop_back();
        }
        return Status::Ok();
    }

    void reset_seq() {
        for (int b : allocated_blocks) free_blocks.push_back(b);
        allocated_blocks.clear();
    }

    double utilization() const noexcept {
        return max_blocks > 0 ? static_cast<double>(allocated_blocks.size()) / max_blocks : 0.0;
    }

    float* k_ptr(int layer, int pos) noexcept {
        return k_data.data() + (static_cast<size_t>(layer) * max_seq_len + pos) * kv_dim;
    }
    const float* k_ptr(int layer, int pos) const noexcept {
        return k_data.data() + (static_cast<size_t>(layer) * max_seq_len + pos) * kv_dim;
    }
    float* v_ptr(int layer, int pos) noexcept {
        return v_data.data() + (static_cast<size_t>(layer) * max_seq_len + pos) * kv_dim;
    }
    const float* v_ptr(int layer, int pos) const noexcept {
        return v_data.data() + (static_cast<size_t>(layer) * max_seq_len + pos) * kv_dim;
    }
};

}  // namespace engine
