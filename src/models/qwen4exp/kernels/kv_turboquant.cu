// src/models/qwen4exp/kernels/kv_turboquant.cu - see include/basalt/models/qwen4exp/kernels/kv_turboquant.hpp.
//
// Host half: the Lloyd-Max codebook solver (numerical integration of the sphere-coordinate marginal, the
// reference implementation's method) and the deterministic QJL projection generator. The device half (append,
// gather, sketch) follows below.
#include "basalt/models/qwen4exp/kernels/kv_turboquant.hpp"

#include "basalt/log.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <vector>

namespace basalt::kernels {
namespace {

/// Log of the normalization constant of the sphere-coordinate marginal at d.
double beta_log_norm(int64_t d) {
    return std::lgamma(d / 2.0) - 0.5 * std::log(M_PI) - std::lgamma((d - 1) / 2.0);
}

/// The sphere-coordinate marginal at d: f(x) proportional to (1 - x^2)^((d - 3) / 2) on [-1, 1], normalized.
/// This is the law one coordinate of a uniformly random unit vector has, which is why the fixed codebook needs
/// no per-block scale: after the rotation the marginals are this, for every key.
double beta_pdf(double x, int64_t d) {
    const double xc = std::min(std::max(x, -1.0 + 1e-15), 1.0 - 1e-15);
    return std::exp(beta_log_norm(d) + ((double) (d - 3) / 2.0) * std::log1p(-xc * xc));
}

/// Composite Simpson on [a, b], panels doubled until the estimate settles within rel_tol of the previous one.
/// The integrands are smooth on (-1, 1) and vanish to all orders at the endpoints, so doubling converges fast
/// and the final panel count self-validates the previous one.
double simpson(const std::function<double(double)>& f, double a, double b, double rel_tol) {
    double prev = 0.0;
    bool have_prev = false;
    for (int n = 128;; n *= 2) {
        const double h = (b - a) / n;
        double sum = f(a) + f(b);
        for (int i = 1; i < n; i += 2) sum += 4.0 * f(a + (double) i * h);
        for (int i = 2; i < n; i += 2) sum += 2.0 * f(a + (double) i * h);
        const double integral = sum * (h / 3.0);
        if (have_prev && std::fabs(integral - prev) <= rel_tol * std::max(1.0, std::fabs(integral))) {
            return integral;
        }
        prev = integral;
        have_prev = true;
        if (n >= (1 << 20)) return integral;
    }
}

/// E[X | lo < X < hi] under the marginal; falls back to the interval midpoint when the cell holds no mass
/// (den < 1e-30), as the reference does.
double conditional_mean(double lo, double hi, int64_t d) {
    const double num = simpson([&](double x) { return x * beta_pdf(x, d); }, lo, hi, 1e-14);
    const double den = simpson([&](double x) { return beta_pdf(x, d); }, lo, hi, 1e-14);
    if (den < 1e-30) return (lo + hi) / 2.0;
    return num / den;
}

/// The MSE one cell contributes: integral of (x - c)^2 f(x) over the cell.
double cell_mse(double lo, double hi, double c, int64_t d) {
    return simpson([&](double x) { const double t = x - c; return t * t * beta_pdf(x, d); }, lo, hi, 1e-14);
}

/// The reference's quantile initialization: a 10,000-point grid over [-1, 1], the cumulative CDF
/// (cumsum * dx, normalized), each cluster's centroid at its quantile midpoint via lower_bound.
std::vector<double> quantile_init(int64_t d, int n_clusters) {
    constexpr int kGrid = 10000;
    const double start = -1.0 + 1e-10, stop = 1.0 - 1e-10;
    const double dx = (stop - start) / (double) (kGrid - 1);
    std::vector<double> cdf((size_t) kGrid);
    double acc = 0.0;
    for (int i = 0; i < kGrid; ++i) {
        acc += beta_pdf(start + (double) i * dx, d);
        cdf[(size_t) i] = acc * dx;
    }
    const double total = cdf[(size_t) (kGrid - 1)];
    for (double& v : cdf) v /= total;
    std::vector<double> centroids((size_t) n_clusters);
    for (int i = 0; i < n_clusters; ++i) {
        const double q_mid = ((double) i + 0.5) / (double) n_clusters;
        auto it = std::lower_bound(cdf.begin(), cdf.end(), q_mid);
        const int idx = (int) (it - cdf.begin());
        centroids[(size_t) i] = start + (double) (idx > kGrid - 1 ? kGrid - 1 : idx) * dx;
    }
    return centroids;
}

}  // namespace

void tq_lloyd_max_codebook(int64_t head_dim, TqCodebook& out) {
    if (head_dim < 3) {
        basalt::log::error("basalt", "kv_turboquant: codebook needs head_dim >= 3, got %lld",
                           (long long) head_dim);
        std::exit(1);
    }
    constexpr int kClusters = 1 << TQ_K_BITS;  // 4 at 2 bits
    std::vector<double> centroids = quantile_init(head_dim, kClusters);
    std::vector<double> boundaries((size_t) kClusters + 1);
    double prev_cost = std::numeric_limits<double>::infinity();
    for (int iter = 0; iter < 200; ++iter) {
        boundaries[0] = -1.0;
        boundaries[(size_t) kClusters] = 1.0;
        for (int i = 1; i < kClusters; ++i) {
            boundaries[(size_t) i] = 0.5 * (centroids[(size_t) (i - 1)] + centroids[(size_t) i]);
        }
        std::vector<double> next((size_t) kClusters);
        double cost = 0.0;
        for (int i = 0; i < kClusters; ++i) {
            next[(size_t) i] = conditional_mean(boundaries[(size_t) i], boundaries[(size_t) (i + 1)], head_dim);
            cost += cell_mse(boundaries[(size_t) i], boundaries[(size_t) (i + 1)], next[(size_t) i], head_dim);
        }
        centroids = next;
        out.mse_per_coord = cost;
        if (std::fabs(prev_cost - cost) < 1e-12) break;
        prev_cost = cost;
    }
    boundaries[0] = -1.0;
    boundaries[(size_t) kClusters] = 1.0;
    for (int i = 1; i < kClusters; ++i) {
        boundaries[(size_t) i] = 0.5 * (centroids[(size_t) (i - 1)] + centroids[(size_t) i]);
    }
    for (int i = 0; i < kClusters; ++i) out.centroids[i] = centroids[(size_t) i];
    for (int i = 0; i < kClusters - 1; ++i) out.boundaries[i] = boundaries[(size_t) (i + 1)];
}

void tq_qjl_matrix(float* S, int64_t d, uint32_t seed) {
    if (d <= 0) {
        basalt::log::error("basalt", "kv_turboquant: QJL projection needs d > 0, got %lld", (long long) d);
        std::exit(1);
    }
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const int64_t total = d * d;
    for (int64_t i = 0; i < total;) {
        double u1 = u01(rng);
        while (u1 <= 0.0) u1 = u01(rng);  // Box-Muller needs u1 in (0, 1]
        const double u2 = u01(rng);
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = 2.0 * M_PI * u2;
        S[i++] = (float) (r * std::cos(theta));
        if (i < total) S[i++] = (float) (r * std::sin(theta));
    }
}

namespace {

constexpr int kTqMaxHeadDim = 512;  ///< the staged shared arrays are sized for this

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_turboquant: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim % TQ_BLOCK != 0 || s.head_dim > kTqMaxHeadDim || s.n_head_kv <= 0 || s.page_size <= 0) {
        basalt::log::error("basalt", "kv_turboquant: %s: head_dim %lld must be a positive multiple of %d at most "
                                     "%d",
                           what, (long long) s.head_dim, TQ_BLOCK, kTqMaxHeadDim);
        std::exit(1);
    }
}

/// The warp-wide sum through xor shuffles; every lane ends with the total.
__device__ __forceinline__ float tq_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

/// This warp computes the rows `warp, warp + warps, ...` of S*v (S row-major d x d): lane l accumulates the
/// columns l, l+32, ..., the warp reduction combines them, lane 0 stores each row's value to `out`.
__device__ void tq_s_matvec_warp(const float* __restrict__ S, const float* __restrict__ v, float* __restrict__ out,
                                 int d, int warp, int warps, int lane) {
    for (int row = warp; row < d; row += warps) {
        const float* srow = S + (long long) row * d;
        float acc = 0.0f;
        for (int j = lane; j < d; j += 32) acc = fmaf(__ldg(srow + j), v[j], acc);
        acc = tq_warp_sum(acc);
        if (lane == 0) out[row] = acc;
    }
}

/// The K stage: one block quantizes one (token, head) rotated key row - norm, 2-bit codes, residual, the QJL
/// signs of S*r, and the packed row (codes, signs, the two fp16 norms).
__device__ void tq_quant_key_stage(const float* __restrict__ krow, uint8_t* __restrict__ row_out,
                                   const TqLayerConsts& consts, int head_dim) {
    __shared__ float red[8];
    __shared__ float bcast[2];
    __shared__ int codes_sh[kTqMaxHeadDim];
    __shared__ float r_sh[kTqMaxHeadDim];
    __shared__ float sv_sh[kTqMaxHeadDim];
    const int tid = threadIdx.x, nthreads = blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = nthreads >> 5;

    float local = 0.0f;
    for (int j = tid; j < head_dim; j += nthreads) local = fmaf(krow[j], krow[j], local);
    local = tq_warp_sum(local);
    if (lane == 0) red[warp] = local;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < nwarps; ++w) s += red[w];
        bcast[0] = sqrtf(s);
    }
    __syncthreads();
    const float norm = bcast[0];

    for (int j = tid; j < head_dim; j += nthreads) {
        const float x = krow[j];
        const int code = tq_code_of(x / norm, consts.boundaries);
        codes_sh[j] = code;
        // Explicit IEEE ops (no contraction): the host reference reproduces these bit for bit.
        const float kh = __fmul_rn(norm, consts.centroids[code]);
        r_sh[j] = __fsub_rn(x, kh);
    }
    __syncthreads();

    float local2 = 0.0f;
    for (int j = tid; j < head_dim; j += nthreads) local2 = fmaf(r_sh[j], r_sh[j], local2);
    local2 = tq_warp_sum(local2);
    if (lane == 0) red[warp] = local2;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < nwarps; ++w) s += red[w];
        bcast[1] = sqrtf(s);
    }
    __syncthreads();
    const float res_norm = bcast[1];

    tq_s_matvec_warp(consts.S, r_sh, sv_sh, head_dim, warp, nwarps, lane);
    __syncthreads();

    for (int b = tid; b < head_dim / 4; b += nthreads) {
        row_out[b] = (uint8_t) ((codes_sh[4 * b] & 3) | ((codes_sh[4 * b + 1] & 3) << 2) |
                                ((codes_sh[4 * b + 2] & 3) << 4) | ((codes_sh[4 * b + 3] & 3) << 6));
    }
    for (int b = tid; b < head_dim / 8; b += nthreads) {
        uint32_t byte = 0;
        for (int i = 0; i < 8; ++i) byte |= (uint32_t) (sv_sh[8 * b + i] >= 0.0f ? 1 : 0) << i;
        row_out[head_dim / 4 + b] = (uint8_t) byte;
    }
    if (tid == 0) {
        uint16_t* norms = reinterpret_cast<uint16_t*>(row_out + (uint64_t) (head_dim / 4 + head_dim / 8));
        norms[0] = f16_from_f32(norm);
        norms[1] = f16_from_f32(res_norm);
    }
}

/// The V stage: one warp per 32-value group, as kv_k8v5.cuh's Q5_1 lane but with 15 levels and 2 codes per
/// byte. The group's d and m go down as one fp32-width store from lane 0.
__device__ void tq_quant_value_stage(const float* __restrict__ vrow, uint8_t* __restrict__ row_out, int head_dim) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    for (int g = warp; g * TQ_BLOCK < head_dim; g += nwarps) {
        uint16_t d, m;
        const uint8_t byte = tq_v4_lane(vrow[g * TQ_BLOCK + lane], d, m);
        uint8_t* grp = row_out + (uint64_t) g * sizeof(tq_v_group);
        if (lane == 0) reinterpret_cast<uint32_t*>(grp)[0] = (uint32_t) d | ((uint32_t) m << 16);
        if ((lane & 1) == 0) grp[4 + lane / 2] = byte;
    }
}

// The decode step form: one token at step[kStepPos]; grid (kv_heads, 1, 2), z = 0 the K row, 1 the V row.
__global__ void kv_append_turboquant_step_kernel(uint8_t* __restrict__ k_tq, uint8_t* __restrict__ v_tq,
                                                 const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                                 const float* __restrict__ kcur, const float* __restrict__ vcur,
                                                 TqLayerConsts consts, int kv_heads, int head_dim, int page_size) {
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x;
    const long long blk = pos / page_size;
    const int page = table[blk];
    if (page < 0) return;
    const long long row = ((long long) page * kv_heads + h) * page_size + (pos % page_size);
    if (blockIdx.z == 0) {
        tq_quant_key_stage(kcur + (long long) h * head_dim,
                           k_tq + (uint64_t) row * tq_key_bytes((uint64_t) head_dim), consts, head_dim);
    } else {
        tq_quant_value_stage(vcur + (long long) h * head_dim,
                             v_tq + (uint64_t) row * tq_value_bytes((uint64_t) head_dim), head_dim);
    }
}

// The prompt form: grid (T, kv_heads, 2), pos = pos0 + blockIdx.x, K/V are [T, kv_heads, head_dim].
__global__ void kv_append_turboquant_batch_kernel(uint8_t* __restrict__ k_tq, uint8_t* __restrict__ v_tq,
                                                  const int32_t* __restrict__ table, int64_t pos0,
                                                  const float* __restrict__ K, const float* __restrict__ V,
                                                  TqLayerConsts consts, int kv_heads, int head_dim, int page_size) {
    const long long pos = pos0 + blockIdx.x;
    const int h = blockIdx.y;
    const long long blk = pos / page_size;
    const int page = table[blk];
    if (page < 0) return;
    const long long row = ((long long) page * kv_heads + h) * page_size + (pos % page_size);
    const long long src = ((long long) blockIdx.x * kv_heads + h) * head_dim;
    if (blockIdx.z == 0) {
        tq_quant_key_stage(K + src, k_tq + (uint64_t) row * tq_key_bytes((uint64_t) head_dim), consts, head_dim);
    } else {
        tq_quant_value_stage(V + src, v_tq + (uint64_t) row * tq_value_bytes((uint64_t) head_dim), head_dim);
    }
}

// One block per (id, head): the V groups dequantize by warp, and the K row folds into the corrected key
// norm*centroid + qjl_scale*res_norm*(S^T sign), reading S's columns coalesced across the lanes. The output
// stays rotated, as every gather's does.
__global__ void kv_gather_turboquant_kernel(const uint8_t* __restrict__ k_tq, const uint8_t* __restrict__ v_tq,
                                            const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                            const int32_t* __restrict__ step, TqLayerConsts consts, int kv_heads,
                                            int head_dim, int page_size, uint16_t* __restrict__ k_scratch,
                                            uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const long long bid = blockIdx.x;
    if (bid >= n_ids * kv_heads) return;
    const long long id = bid / kv_heads;
    const int h = (int) (bid % kv_heads);
    const int tid = threadIdx.x;
    uint16_t* kd = k_scratch + (bid * (long long) head_dim);
    uint16_t* vd = v_scratch + (bid * (long long) head_dim);
    const int cell = ids[id];
    const int page = table[cell / page_size];
    if (page < 0) {
        for (int j = tid; j < head_dim; j += blockDim.x) {
            kd[j] = 0;
            vd[j] = 0;
        }
        return;
    }
    const long long row = ((long long) page * kv_heads + h) * page_size + (cell % page_size);
    const uint8_t* krow = k_tq + (uint64_t) row * tq_key_bytes((uint64_t) head_dim);
    const uint8_t* vrow = v_tq + (uint64_t) row * tq_value_bytes((uint64_t) head_dim);

    __shared__ float sign_sh[kTqMaxHeadDim];
    __shared__ float norm_sh[2];
    if (tid == 0) {
        const uint16_t* norms = reinterpret_cast<const uint16_t*>(krow + (uint64_t) (head_dim / 4 + head_dim / 8));
        norm_sh[0] = f32_from_f16(norms[0]);
        norm_sh[1] = f32_from_f16(norms[1]);
    }
    for (int j = tid; j < head_dim; j += blockDim.x) sign_sh[j] = tq_sign_at(krow + head_dim / 4, j);
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    for (int g = warp; g * TQ_BLOCK < head_dim; g += nwarps) {
        const tq_v_group grp =
            *reinterpret_cast<const tq_v_group*>(vrow + (uint64_t) g * sizeof(tq_v_group));
        vd[g * TQ_BLOCK + lane] = f16_from_f32(tq_v4_value(grp, lane));
    }

    const float norm = norm_sh[0], res_norm = norm_sh[1];
    const float qjl = consts.qjl_scale * res_norm;
    for (int d0 = tid; d0 < head_dim; d0 += blockDim.x) {
        float corr = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
            corr = fmaf(__ldg(consts.S + (long long) j * head_dim + d0), sign_sh[j], corr);
        }
        // Explicit IEEE ops (no contraction): the host reference reproduces this bit for bit.
        const int code = tq_code_at(krow, d0);
        const float mse_part = __fmul_rn(norm, consts.centroids[code]);
        kd[d0] = f16_from_f32(__fadd_rn(mse_part, __fmul_rn(qjl, corr)));
    }
}

// One block per (query, head): the QJL sketch S*q' that decode attention's mode-8 scores read per key.
__global__ void tq_qjl_sketch_kernel(const float* __restrict__ q, TqLayerConsts consts, int head_dim,
                                     float* __restrict__ sketches) {
    __shared__ float q_sh[kTqMaxHeadDim];
    const long long bid = blockIdx.x;
    const int tid = threadIdx.x;
    const float* qrow = q + bid * head_dim;
    for (int j = tid; j < head_dim; j += blockDim.x) q_sh[j] = qrow[j];
    __syncthreads();
    tq_s_matvec_warp(consts.S, q_sh, sketches + bid * head_dim, head_dim, tid >> 5, blockDim.x >> 5, tid & 31);
}

}  // namespace

void kv_append_turboquant_step(uint8_t* k_tq, uint8_t* v_tq, const int32_t* page_table, const int32_t* step,
                               const float* kcur, const float* vcur, const QsaShapes& s,
                               const TqLayerConsts& consts, void* stream) {
    validate(s, "kv_append_turboquant");
    const dim3 grid((unsigned) s.n_head_kv, 1, 2);
    kv_append_turboquant_step_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        k_tq, v_tq, page_table, step, kcur, vcur, consts, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_turboquant launch");
}

void kv_append_turboquant(uint8_t* k_tq, uint8_t* v_tq, const int32_t* page_table, int64_t pos0, int64_t T,
                          const float* K, const float* V, const QsaShapes& s, const TqLayerConsts& consts,
                          void* stream) {
    if (T <= 0) return;
    validate(s, "kv_append_turboquant");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, 2);
    kv_append_turboquant_batch_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        k_tq, v_tq, page_table, pos0, K, V, consts, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_turboquant batch launch");
}

void kv_gather_turboquant_step(const uint8_t* k_tq, const uint8_t* v_tq, const int32_t* page_table,
                               const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                               const TqLayerConsts& consts, uint16_t* k_scratch, uint16_t* v_scratch,
                               void* stream) {
    validate(s, "kv_gather_turboquant");
    if (max_ids <= 0) return;
    const unsigned blocks = (unsigned) (max_ids * s.n_head_kv);
    kv_gather_turboquant_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        k_tq, v_tq, page_table, ids, step, consts, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch);
    check("kv_gather_turboquant launch");
}

void tq_qjl_sketch(const float* q, const TqLayerConsts& consts, int64_t n_q, int64_t n_head, int64_t head_dim,
                   float* sketches, void* stream) {
    if (n_q <= 0 || n_head <= 0) return;
    if (head_dim % TQ_BLOCK != 0 || head_dim > kTqMaxHeadDim) {
        basalt::log::error("basalt", "kv_turboquant: tq_qjl_sketch: head_dim %lld must be a positive multiple of "
                                     "%d at most %d",
                           (long long) head_dim, TQ_BLOCK, kTqMaxHeadDim);
        std::exit(1);
    }
    const unsigned blocks = (unsigned) (n_q * n_head);
    tq_qjl_sketch_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(q, consts, (int) head_dim, sketches);
    check("tq_qjl_sketch launch");
}

}  // namespace basalt::kernels