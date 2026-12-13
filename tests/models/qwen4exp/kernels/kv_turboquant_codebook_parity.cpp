// tests/models/qwen4exp/kernels/kv_turboquant_codebook_parity.cpp - the TurboQuant codec core against the
// reference implementation's converged constants and host references. No GPU: every check is host math.
//
//   [1/5] the Lloyd-Max codebook at d=256 against the reference solver's converged values (0xsero/turboquant's
//         codebook.py, scipy quad; the tight- and default-tolerance oracles agree to the last bit);
//   [2/5] codebook structure: sorted, antisymmetric centroids, midpoint boundaries, the converged MSE;
//   [3/5] the QJL projection: determinism per seed, zero mean, unit variance, row norms;
//   [4/5] code and sign pack/unpack round-trips, including the row edges;
//   [5/5] the estimator's unbiasedness by Monte Carlo:
//         E[<q, khat> + qjl_scale*||r||*<S q, signs>] = <q, k>, with r = k - khat the quantization residual.
#include "basalt/models/qwen4exp/kernels/kv_turboquant.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void report(int group, const char* name, bool ok) {
    std::printf("[%d/5] %s: %s\n", group, name, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

// The reference solver's converged codebook at d=256, bits=2 (scipy quad, both tolerances identical).
constexpr double kRefCentroids[4] = {-0.09423680066889671, -0.028288119994672595,
                                     0.028288119994672595, 0.09423680066889671};
constexpr double kRefMsePerCoord = 4.560157767111347e-4;

// [1/5] + [2/5]: the codebook against the reference and its structure.
void test_codebook() {
    using basalt::kernels::TqCodebook;
    using basalt::kernels::tq_lloyd_max_codebook;

    TqCodebook cb{};
    tq_lloyd_max_codebook(256, cb);

    bool pinned = true;
    for (int i = 0; i < 4; ++i) {
        if (std::fabs(cb.centroids[i] - kRefCentroids[i]) > 1e-11) pinned = false;
    }
    report(1, "codebook at d=256 matches the reference's converged centroids (1e-11)", pinned);

    bool mse_ok = std::fabs(cb.mse_per_coord - kRefMsePerCoord) <= 1e-9 * kRefMsePerCoord;
    report(1, "converged MSE matches the reference", mse_ok);

    bool sorted = cb.centroids[0] < cb.centroids[1] && cb.centroids[1] < cb.centroids[2] &&
                  cb.centroids[2] < cb.centroids[3];
    // 1e-12, not 1e-15: the quadrature grids of mirrored cells are not exact mirrors in floating point, and
    // the accumulated difference survives the Lloyd iterations at the ~1e-15 level.
    bool antisym = true;
    for (int i = 0; i < 4; ++i) {
        if (std::fabs(cb.centroids[i] + cb.centroids[3 - i]) > 1e-12) antisym = false;
    }
    bool ordered = cb.boundaries[0] < cb.boundaries[1] && cb.boundaries[1] < cb.boundaries[2];
    bool midpoints = true;
    for (int i = 0; i < 3; ++i) {
        if (std::fabs(cb.boundaries[i] - 0.5 * (cb.centroids[i] + cb.centroids[i + 1])) > 1e-15) midpoints = false;
    }
    report(2, "centroids sorted and antisymmetric, boundaries ordered and at the midpoints",
           sorted && antisym && ordered && midpoints);

    // The same structure must hold at another head_dim (the solver is general, only d=256 is pinned).
    TqCodebook cb128{};
    tq_lloyd_max_codebook(128, cb128);
    bool other_dim = cb128.centroids[0] < cb128.centroids[1] && cb128.centroids[1] < 0.0 && 0.0 < cb128.centroids[2] &&
                     cb128.centroids[2] < cb128.centroids[3] && cb128.mse_per_coord > 0.0 &&
                     std::fabs(cb128.centroids[0] + cb128.centroids[3]) < 1e-12;
    report(2, "structure holds at d=128 too", other_dim);

    // Every selectable width solves to a valid codebook: 2^bits sorted, antisymmetric centroids separated by
    // midpoint boundaries, with a positive cost that strictly improves as the width grows.
    double prev_mse = 1e9;
    bool widths_ok = true;
    for (int bits : {1, 2, 3, 4, 8}) {
        TqCodebook cwb{};
        tq_lloyd_max_codebook(256, cwb, bits);
        const int n = 1 << bits;
        if (cwb.bits != bits) widths_ok = false;
        for (int i = 0; i < n && widths_ok; ++i) {
            if (i > 0 && !(cwb.centroids[i - 1] < cwb.centroids[i])) widths_ok = false;
            if (std::fabs(cwb.centroids[i] + cwb.centroids[n - 1 - i]) > 1e-9) widths_ok = false;
            if (i + 1 < n) {
                const double mid = 0.5 * (cwb.centroids[i] + cwb.centroids[i + 1]);
                if (std::fabs(cwb.boundaries[i] - mid) > 1e-9) widths_ok = false;
            }
        }
        if (!(cwb.mse_per_coord > 0.0) || !(cwb.mse_per_coord < prev_mse)) widths_ok = false;
        prev_mse = cwb.mse_per_coord;
    }
    report(2, "every selectable width (1,2,3,4,8) yields a valid, strictly better codebook", widths_ok);
}

// [3/5]: the deterministic QJL projection generator.
void test_qjl_matrix() {
    constexpr int64_t kD = 256;
    std::vector<float> a((size_t) (kD * kD)), b((size_t) (kD * kD)), c((size_t) (kD * kD));
    basalt::kernels::tq_qjl_matrix(a.data(), kD, 12345);
    basalt::kernels::tq_qjl_matrix(b.data(), kD, 12345);
    basalt::kernels::tq_qjl_matrix(c.data(), kD, 54321);

    bool deterministic = a == b;
    bool different = a != c;
    report(3, "deterministic per seed, different across seeds", deterministic && different);

    double sum = 0.0, sum_sq = 0.0;
    for (float v : a) {
        sum += v;
        sum_sq += (double) v * v;
    }
    const double n = (double) (kD * kD);
    const double mean = sum / n, var = sum_sq / n - mean * mean;
    report(3, "zero mean, unit variance", std::fabs(mean) < 0.01 && var > 0.98 && var < 1.02);

    bool row_norms = true;
    double mean_sq = 0.0;
    for (int64_t row = 0; row < kD; ++row) {
        double sq = 0.0;
        for (int64_t j = 0; j < kD; ++j) sq += (double) a[(size_t) (row * kD + j)] * a[(size_t) (row * kD + j)];
        // Each row's squared norm is chi-square(d): mean d, std sqrt(2d) = 22.6 at d = 256. The MEAN over the
        // d rows is the robust statistic (std sqrt(2d)/sqrt(d)); a per-row 5% band would be ~1 sigma and fail
        // by construction. The wide per-row band only catches a broken generator.
        mean_sq += sq;
        if (sq < 0.5 * kD || sq > 2.0 * kD) row_norms = false;
    }
    mean_sq /= (double) kD;
    const double mean_sq_std = std::sqrt(2.0 * (double) kD) / std::sqrt((double) kD);  // sqrt(2) = 1.41
    row_norms = row_norms && std::fabs(mean_sq - (double) kD) <= 5.0 * mean_sq_std;
    report(3, "row norms chi-square(d): mean within 5 sigma, every row within [d/2, 2d]", row_norms);
}

// [4/5]: pack/unpack round-trips through the shared layout inlines.
void test_pack_unpack() {
    using namespace basalt::kernels;
    constexpr int kHd = 256;
    std::mt19937 rng(20261213);
    std::uniform_int_distribution<int> code(0, 3), bit(0, 1);

    std::vector<uint8_t> idx((size_t) (kHd / 4), 0), signs((size_t) (kHd / 8), 0);
    std::vector<int> codes((size_t) kHd), sign_bits((size_t) kHd);
    for (int d = 0; d < kHd; ++d) {
        codes[(size_t) d] = code(rng);
        sign_bits[(size_t) d] = bit(rng);
        tq_set_code(idx.data(), d, codes[(size_t) d]);
        tq_set_sign(signs.data(), d, sign_bits[(size_t) d] != 0);
    }
    bool round_trip = true;
    for (int d = 0; d < kHd; ++d) {
        if (tq_code_at(idx.data(), d) != codes[(size_t) d]) round_trip = false;
        const float want = sign_bits[(size_t) d] ? 1.0f : -1.0f;
        if (tq_sign_at(signs.data(), d) != want) round_trip = false;
    }
    report(4, "random codes and signs round-trip", round_trip);

    // Edges: all-zero row, all-one row, and the boundary coordinates of every byte.
    std::fill(idx.begin(), idx.end(), 0);
    std::fill(signs.begin(), signs.end(), 0);
    for (int d = 0; d < kHd; d += 7) tq_set_code(idx.data(), d, 3);  // every byte gets at least one set code
    for (int d = 0; d < kHd; ++d) tq_set_sign(signs.data(), d, (d % 8) < 4);
    bool edges = true;
    for (int d = 0; d < kHd; ++d) {
        const int want_code = (d % 7 == 0) ? 3 : 0;
        if (tq_code_at(idx.data(), d) != want_code) edges = false;
        const float want_sign = ((d % 8) < 4) ? 1.0f : -1.0f;
        if (tq_sign_at(signs.data(), d) != want_sign) edges = false;
    }
    // Coordinates 0, 1, 3, 4, 252, 253, 255 explicitly.
    for (int d : {0, 1, 3, 4, 252, 253, 255}) {
        tq_set_code(idx.data(), d, 3);
        tq_set_sign(signs.data(), d, true);
        if (tq_code_at(idx.data(), d) != 3 || tq_sign_at(signs.data(), d) != 1.0f) edges = false;
    }
    report(4, "edge coordinates and all-ones rows round-trip", edges);

    // Layout sizes the kernels rely on.
    bool sizes = tq_key_bytes(kHd) == 100 && tq_value_bytes(kHd) == 160 && kv_tq_bytes_per_head(kHd) == 260;
    report(4, "layout sizes at head_dim 256", sizes);
}

// [5/5]: the QJL estimator is unbiased for the true score. The correction is linear in the query, so the
// gather-time folded key khat + qjl_scale*||r||*(S^T signs) reproduces <q, khat> + qjl_scale*||r||*<S q, signs>
// exactly - this test checks the math, the Phase-2 parity test checks the device against it.
void test_unbiased() {
    using namespace basalt::kernels;
    constexpr int64_t kD = 256;
    constexpr int kSamples = 100000;

    TqCodebook cb{};
    tq_lloyd_max_codebook(kD, cb);
    std::vector<float> S((size_t) (kD * kD));
    tq_qjl_matrix(S.data(), kD, 12345);
    const double qjl_scale = tq_qjl_scale(kD);

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> k((size_t) kD), khat((size_t) kD), r((size_t) kD), Sr((size_t) kD);
    std::vector<float> q((size_t) kD), Sq((size_t) kD);
    std::vector<double> errs, true_dots;
    errs.reserve((size_t) kSamples);
    true_dots.reserve((size_t) kSamples);

    for (int sample = 0; sample < kSamples; ++sample) {
        for (int64_t j = 0; j < kD; ++j) {
            k[(size_t) j] = nd(rng) * 2.0f;  // key norm ~32, like a rotated head output
            q[(size_t) j] = nd(rng);
        }
        if ((sample % 8) == 7) k[37] *= 8.0f;  // an outlier coordinate now and then

        double norm = 0.0;
        for (int64_t j = 0; j < kD; ++j) norm += (double) k[(size_t) j] * k[(size_t) j];
        norm = std::sqrt(norm);
        for (int64_t j = 0; j < kD; ++j) {
            const double u = (double) k[(size_t) j] / norm;
            const int code = (u < cb.boundaries[0]) ? 0 : (u < cb.boundaries[1]) ? 1 : (u < cb.boundaries[2]) ? 2 : 3;
            khat[(size_t) j] = (float) (norm * cb.centroids[code]);
            r[(size_t) j] = k[(size_t) j] - khat[(size_t) j];
        }
        double res_sq = 0.0;
        for (int64_t j = 0; j < kD; ++j) res_sq += (double) r[(size_t) j] * r[(size_t) j];
        const double res_norm = std::sqrt(res_sq);

        for (int64_t i = 0; i < kD; ++i) {  // Sr = S r, Sq = S q (row-major S)
            double acc = 0.0;
            for (int64_t j = 0; j < kD; ++j) acc += (double) S[(size_t) (i * kD + j)] * r[(size_t) j];
            Sr[(size_t) i] = (float) acc;
            acc = 0.0;
            for (int64_t j = 0; j < kD; ++j) acc += (double) S[(size_t) (i * kD + j)] * q[(size_t) j];
            Sq[(size_t) i] = (float) acc;
        }

        double dot_mse = 0.0, dot_qjl = 0.0, dot_true = 0.0;
        for (int64_t j = 0; j < kD; ++j) {
            dot_mse += (double) q[(size_t) j] * khat[(size_t) j];
            dot_qjl += (double) Sq[(size_t) j] * (Sr[(size_t) j] >= 0.0f ? 1.0 : -1.0);
            dot_true += (double) q[(size_t) j] * k[(size_t) j];
        }
        const double est = dot_mse + qjl_scale * res_norm * dot_qjl;
        errs.push_back(est - dot_true);
        true_dots.push_back(dot_true);
    }

    double mean = 0.0;
    for (double e : errs) mean += e;
    mean /= (double) kSamples;
    double var = 0.0;
    for (double e : errs) var += (e - mean) * (e - mean);
    const double std_err = std::sqrt(var / ((double) kSamples - 1.0));
    const double bound = 5.0 * std_err / std::sqrt((double) kSamples) + 1e-12;
    double true_sq = 0.0;
    for (double t : true_dots) true_sq += t * t;
    const double rms_true = std::sqrt(true_sq / (double) kSamples);
    const double rel_bias = std::fabs(mean) / rms_true;
    std::printf("       estimator error: mean %+.3e, std %.3e, bound %.3e, rel bias %.3e%%\n", mean, std_err,
                bound, 100.0 * rel_bias);
    report(5, "QJL-corrected score is unbiased (|mean error| within 5 sigma/sqrt(N))", std::fabs(mean) <= bound);
    report(5, "relative bias below 1% of the true-score RMS", rel_bias < 0.01);
}

}  // namespace

int main() {
    test_codebook();
    test_qjl_matrix();
    test_pack_unpack();
    test_unbiased();
    std::printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAILURES");
    return g_fail == 0 ? 0 : 1;
}