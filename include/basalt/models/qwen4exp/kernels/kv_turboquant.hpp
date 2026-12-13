// include/basalt/models/qwen4exp/kernels/kv_turboquant.hpp - TurboQuant KV storage (`--kv turboquant`).
//
// The rotated key (H: the orthonormal 256-point Hadamard every format here already shares) is unit-normalized
// and its coordinates quantized with the Lloyd-Max codebook of the sphere-coordinate marginal Beta(d) - a
// fixed codebook, so no per-block scale is stored (the PolarQuant design: rotate first, then the standard
// quantizer with most of the bits). The residual keeps a 1-bit QJL correction: sign(S r) against a fixed
// per-layer Gaussian projection S, which makes the attention score an UNBIASED estimate of the true score at
// one extra bit per coordinate (TurboQuant, Zandieh & Mirrokni 2026). The value side is asymmetric group
// quantization (group 32), rotated like K8V5's V. The code widths are selectable (`--tq-k-bits`, `--tq-v-bits`;
// 1, 2, 3, 4 or 8 bits, defaults 2 and 4); the byte figures below are at the defaults.
//
// Bytes per cell (head_dim 256, 2 KV heads): 2 x (100 + 160) = 520, against 2,048 fp16, 1,056 INT8, 928 k8v5.
// The query is rotated too, so <Hq, Hk> = <q, k>; the attention output is rotated back with H, exactly as
// kv_q4.hpp's fwht256 path does.
//
// Storage and dequantization only: `kv_append_turboquant_step` writes the rows, the gather reconstructs the
// QJL-corrected keys and group-dequantizes the values, and decode attention (mode 8) then runs the existing
// FP32 path on them. Like K8V5, mode 0 only: no KV streaming and no ring.
#pragma once

#include "basalt/kernels/kv_turboquant.cuh"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>

namespace basalt::kernels {

inline uint64_t kv_tq_key_bytes_per_head(int64_t head_dim, int k_bits = TQ_K_BITS) {
    return tq_key_bytes((uint64_t) head_dim, k_bits);
}
inline uint64_t kv_tq_value_bytes_per_head(int64_t head_dim, int v_bits = TQ_V_BITS) {
    return tq_value_bytes((uint64_t) head_dim, v_bits);
}
/// Bytes per cell and KV head at the given widths: 260 for head_dim 256 at the defaults (100 K row + 160 V).
inline uint64_t kv_tq_bytes_per_head(int64_t head_dim, int k_bits = TQ_K_BITS, int v_bits = TQ_V_BITS) {
    return kv_tq_key_bytes_per_head(head_dim, k_bits) + kv_tq_value_bytes_per_head(head_dim, v_bits);
}

/// The Lloyd-Max codebook at `bits` bits: sorted centroids and the interior decision boundaries between them
/// (the outermost cells extend to -1 and +1; the code of u is the index of the first boundary above u, else
/// 2^bits - 1). The arrays are sized for the widest selectable width (kTqMaxCentroids); only the first
/// 2^bits centroids / 2^bits - 1 boundaries are meaningful at the solved width `bits`.
struct TqCodebook {
    double centroids[kTqMaxCentroids] = {};
    double boundaries[kTqMaxCentroids - 1] = {};
    double mse_per_coord = 0.0;  ///< the converged Lloyd-Max cost, for tests and the docs
    int bits = TQ_K_BITS;        ///< the solved width: 2^bits centroids, 2^bits - 1 boundaries
};

/// Solves the `bits`-bit Lloyd-Max codebook for `head_dim` by numerical integration of the sphere-coordinate
/// marginal - the same method as the reference implementation; deterministic, and the test pins it against
/// the reference's converged values. `bits` must be in {1, 2, 3, 4, 8}; the default is the 2-bit codebook.
void tq_lloyd_max_codebook(int64_t head_dim, TqCodebook& out, int bits = TQ_K_BITS);

/// Fills `S` (d x d, row-major) with i.i.d. N(0, 1) values from `seed` (mt19937 + Box-Muller); deterministic
/// per seed, so the same layer on every run sees the same projection.
void tq_qjl_matrix(float* S, int64_t d, uint32_t seed);

/// The process's shared TurboQuant constants for (`head_dim`, `k_bits`): the fixed codebook and ONE QJL
/// projection matrix, solved and generated once and shared by every state at that width (the matrix is
/// device-resident; states copy the rest by value and set v_bits). Thread-safe; never freed (process
/// lifetime, like the identity page table). Called from state init and the prompt carve, never from a
/// captured graph.
const TqLayerConsts& tq_shared_consts(int64_t head_dim, int k_bits = TQ_K_BITS);

/// Append the (already rotated) cell at step[kStepPos]. Graph-capturable: the position and the page come from
/// device memory, as for every other capturable QSA kernel. Mode 0 only: this format has no host copy.
void kv_append_turboquant_step(uint8_t* k_tq, uint8_t* v_tq, const int32_t* page_table, const int32_t* step,
                               const float* kcur, const float* vcur, const QsaShapes& s,
                               const TqLayerConsts& consts, void* stream);

/// The prompt path: T consecutive (already rotated) cells from pos0; K and V are [T, n_head_kv, head_dim].
void kv_append_turboquant(uint8_t* k_tq, uint8_t* v_tq, const int32_t* page_table, int64_t pos0, int64_t T,
                          const float* K, const float* V, const QsaShapes& s, const TqLayerConsts& consts,
                          void* stream);

/// Gather the cells named by `ids` (step[kStepCount] of them) into FP16 scratch
/// [id][kv_head][head_dim]. The output is still rotated: the key is the QJL-corrected reconstruction
/// norm * centroid + qjl_scale * res_norm * (S^T sign), the value the group dequantization. A cell whose
/// block is not resident reads as zeros, as for every other gather.
void kv_gather_turboquant_step(const uint8_t* k_tq, const uint8_t* v_tq, const int32_t* page_table,
                               const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                               const TqLayerConsts& consts, uint16_t* k_scratch, uint16_t* v_scratch,
                               void* stream);

/// The per-query-head QJL sketch S q' for decode attention: q is [n_q, n_head, head_dim] (already rotated),
/// sketches [n_q, n_head, head_dim]. Launched before the chunk kernel when the pools are TurboQuant.
void tq_qjl_sketch(const float* q, const TqLayerConsts& consts, int64_t n_q, int64_t n_head, int64_t head_dim,
                   float* sketches, void* stream);

}  // namespace basalt::kernels