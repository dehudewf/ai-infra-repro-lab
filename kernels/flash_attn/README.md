# `kernels/flash_attn/` · Causal FlashAttention-2 Forward (Online Softmax)

Compares:
- `v0_naive_2pass`: 2-pass causal softmax attention from global memory.
- `v1_tiled_online`: Shared-memory KV tiling (`Bc=32`) + single-pass **Online Softmax** (`m_i`, `l_i`, rescaled `o_acc`), avoiding HBM materialization of `O(N²)` attention matrices.

Handles arbitrary `seq_len` (including `seq_len=1` and prime non-tile lengths like `137`). Run on A100/4090 via `scripts/01_run_cuda_bench.sh`.
