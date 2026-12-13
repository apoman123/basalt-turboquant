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

}  // namespace basalt::kernels