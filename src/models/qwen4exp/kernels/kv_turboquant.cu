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
#include <map>
#include <mutex>
#include <random>
#include <utility>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr double kPi = 3.14159265358979323846;

/// Log of the normalization constant of the sphere-coordinate marginal at d.
double beta_log_norm(int64_t d) {
    return std::lgamma(d / 2.0) - 0.5 * std::log(kPi) - std::lgamma((d - 1) / 2.0);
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

void tq_lloyd_max_codebook(int64_t head_dim, TqCodebook& out, int bits) {
    if (head_dim < 3) {
        basalt::log::error("basalt", "kv_turboquant: codebook needs head_dim >= 3, got %lld",
                           (long long) head_dim);
        std::exit(1);
    }
    if (bits != 1 && bits != 2 && bits != 3 && bits != 4 && bits != 8) {
        basalt::log::error("basalt", "kv_turboquant: codebook width must be 1, 2, 3, 4 or 8, got %d", bits);
        std::exit(1);
    }
    out.bits = bits;
    const int kClusters = 1 << bits;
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
        const double theta = 2.0 * kPi * u2;
        S[i++] = (float) (r * std::cos(theta));
        if (i < total) S[i++] = (float) (r * std::sin(theta));
    }
}

namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_turboquant: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim <= 0 || s.head_dim % TQ_BLOCK != 0 || s.head_dim > kTqMaxHeadDim || s.n_head_kv <= 0 || s.page_size <= 0) {
        basalt::log::error("basalt", "kv_turboquant: %s: head_dim %lld must be a positive multiple of %d at most "
                                     "%d",
                           what, (long long) s.head_dim, TQ_BLOCK, kTqMaxHeadDim);
        std::exit(1);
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
                           k_tq + (uint64_t) row * tq_key_bytes((uint64_t) head_dim, consts.k_bits), consts,
                           head_dim);
    } else {
        tq_quant_value_stage(vcur + (long long) h * head_dim,
                             v_tq + (uint64_t) row * tq_value_bytes((uint64_t) head_dim, consts.v_bits), head_dim,
                             consts.v_bits);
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
        tq_quant_key_stage(K + src, k_tq + (uint64_t) row * tq_key_bytes((uint64_t) head_dim, consts.k_bits),
                           consts, head_dim);
    } else {
        tq_quant_value_stage(V + src, v_tq + (uint64_t) row * tq_value_bytes((uint64_t) head_dim, consts.v_bits),
                             head_dim, consts.v_bits);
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
    const int code_bytes = head_dim * consts.k_bits / 8;
    const uint8_t* krow = k_tq + (uint64_t) row * tq_key_bytes((uint64_t) head_dim, consts.k_bits);
    const uint8_t* vrow = v_tq + (uint64_t) row * tq_value_bytes((uint64_t) head_dim, consts.v_bits);

    __shared__ float sign_sh[kTqMaxHeadDim];
    __shared__ float norm_sh[2];
    if (tid == 0) {
        const uint16_t* norms =
            reinterpret_cast<const uint16_t*>(krow + (uint64_t) (code_bytes + head_dim / 8));
        norm_sh[0] = f32_from_f16(norms[0]);
        norm_sh[1] = f32_from_f16(norms[1]);
    }
    for (int j = tid; j < head_dim; j += blockDim.x) sign_sh[j] = tq_sign_at(krow + code_bytes, j);
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    for (int g = warp; g * TQ_BLOCK < head_dim; g += nwarps) {
        const uint8_t* grp = vrow + (uint64_t) g * tq_v_group_bytes(consts.v_bits);
        vd[g * TQ_BLOCK + lane] = f16_from_f32(tq_v_value_at(grp, lane, consts.v_bits));
    }

    const float norm = norm_sh[0], res_norm = norm_sh[1];
    const float qjl = consts.qjl_scale * res_norm;
    for (int d0 = tid; d0 < head_dim; d0 += blockDim.x) {
        float corr = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
            corr = fmaf(__ldg(consts.S + (long long) j * head_dim + d0), sign_sh[j], corr);
        }
        // Explicit IEEE ops (no contraction): the host reference reproduces this bit for bit.
        const int code = tq_code_at_bits(krow, d0, consts.k_bits);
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

const TqLayerConsts& tq_shared_consts(int64_t head_dim, int k_bits) {
    static std::mutex mu;
    static std::map<std::pair<int64_t, int>, TqLayerConsts> consts;
    const std::lock_guard<std::mutex> lock(mu);
    const std::pair<int64_t, int> key(head_dim, k_bits);
    const auto it = consts.find(key);
    if (it != consts.end()) return it->second;
    if (head_dim <= 0 || head_dim % TQ_BLOCK != 0 || head_dim > kTqMaxHeadDim) {
        basalt::log::error("basalt", "kv_turboquant: shared consts need head_dim a positive multiple of %d at most %d, "
                                     "got %lld",
                           TQ_BLOCK, kTqMaxHeadDim, (long long) head_dim);
        std::exit(1);
    }
    if (k_bits != 1 && k_bits != 2 && k_bits != 3 && k_bits != 4 && k_bits != 8) {
        basalt::log::error("basalt", "kv_turboquant: shared consts width must be 1, 2, 3, 4 or 8, got %d", k_bits);
        std::exit(1);
    }
    // The seed is the TurboQuant paper's publication date: the projection is part of the codec, so every
    // layer and every run must see the same matrix.
    constexpr uint32_t kTqQjlSeed = 20260324u;
    TqCodebook cb;
    tq_lloyd_max_codebook(head_dim, cb, k_bits);
    TqLayerConsts c;
    const int n_centroids = 1 << k_bits;
    for (int i = 0; i < n_centroids; ++i) c.centroids[i] = (float) cb.centroids[i];
    for (int i = 0; i < n_centroids - 1; ++i) c.boundaries[i] = (float) cb.boundaries[i];
    c.qjl_scale = tq_qjl_scale(head_dim);
    c.k_bits = k_bits;
    std::vector<float> S_host((size_t) head_dim * head_dim);
    tq_qjl_matrix(S_host.data(), head_dim, kTqQjlSeed);
    float* S_dev = nullptr;
    if (cudaMalloc((void**) &S_dev, S_host.size() * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::error("basalt", "kv_turboquant: no device memory for the %lld x %lld QJL matrix",
                           (long long) head_dim, (long long) head_dim);
        std::exit(1);
    }
    cudaMemcpy(S_dev, S_host.data(), S_host.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    check("tq_shared_consts upload");
    c.S = S_dev;
    return consts.emplace(key, c).first->second;
}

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
    if (head_dim <= 0 || head_dim % TQ_BLOCK != 0 || head_dim > kTqMaxHeadDim) {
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