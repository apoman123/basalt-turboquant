// tests/models/qwen4exp/kernels/qsa_tq_attn_parity.cpp - TurboQuant attention (KV_MODE 8) against host references.
//
// The decode kernel's mode 8 is the engine's TurboQuant attention path (decode, and prefill through the
// fallback the prompt kernels decline): scores from the 2-bit Lloyd-Max codes, the QJL signs against the S*q'
// sketch and the row's stored fp16 norms; values from the 4-bit groups. This checks:
//   [1/5] the step form against a host reference over the SAME pool bytes (the QJL score formula), on the edge
//         cells and on a random-cell selection, and bounded against the true fp32 attention (fidelity, reported);
//   [2/5] the batched form with per-query widths (the verify window's call shape);
//   [3/5] the prompt fallback's shape: a causal-prefix batch over a 64-token prompt;
//   [4/5] page_size 1/4/512 and a permuted page table: output bitwise identical to the base fixture;
//   [5/5] mode 8 against mode 0 (fp16 pools) on the same KV: the relative error, reported.
// The edge cells (zeros, a constant, subnormals, a large value, an asymmetric range) stay in every pool - their
// read/write path is proven bitwise by kv_turboquant_parity - but the fidelity comparisons select random cells
// only: an adversarial row like the large-value cell has a residual as long as the key itself, so the QJL score
// noise swamps the O(1) signal and even correct kernels disagree on softmax ties under fp32 ordering.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_turboquant.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

// kv_k8v5_parity.cpp's exact host Hadamard (the same one fwht256_inplace_cuda implements).
void fwht256_host_reference(float* x) {
    constexpr int n = 256;
    for (int s = 1; s < n; s *= 2)
        for (int i = 0; i < n; i += 2 * s)
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + s];
                x[i + j] = u + v;
                x[i + j + s] = u - v;
            }
    const float scale = 1.0f / 16.0f;
    for (int i = 0; i < n; ++i) x[i] *= scale;
}
}  // namespace

int main() {
    std::printf("=== Running qsa_tq_attn_parity test ===\n");
    k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, QH = (int) s.n_head, PER = QH / H, P = (int) s.page_size;
    const int cells = 2048, pages = cells / P;
    const int edge = 5;                        // cells [0, edge) are the hand-built edge rows
    const int n_rand = cells - edge;           // the random-cell selection every fidelity comparison uses
    const size_t k_row = k::tq_key_bytes((uint64_t) D), v_row = k::tq_value_bytes((uint64_t) D);
    std::mt19937 rng(31);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // ---- the fixture: rotated K/V rows, edge cells, the QJL projection and the codebook
    std::vector<float> K((size_t) cells * H * D), V((size_t) cells * H * D);
    for (auto& x : K) x = nd(rng) * 0.5f;
    for (auto& x : V) x = nd(rng) * 0.5f;
    for (int h = 0; h < H; ++h) {
        for (int d = 0; d < D; ++d) {
            const size_t i0 = ((size_t) 0 * H + h) * D + d, i1 = ((size_t) 1 * H + h) * D + d;
            const size_t i2 = ((size_t) 2 * H + h) * D + d, i3 = ((size_t) 3 * H + h) * D + d;
            const size_t i4 = ((size_t) 4 * H + h) * D + d;
            K[i0] = 0.0f; V[i0] = 0.0f;
            K[i1] = 0.5f; V[i1] = -0.25f;
            K[i2] = (d & 1) ? 1e-8f : -1e-8f; V[i2] = (d % 3 == 0) ? 1e-8f : -2e-8f;
            K[i3] = (d & 1) ? 2e3f : -1.5e3f; V[i3] = (d % 5 == 0) ? 1.8e3f : -2e3f;
            K[i4] = (float) (d - 128) * 0.75f; V[i4] = (float) d * 2.0f - 300.0f;
        }
    }
    std::vector<float> Krot(K), Vrot(V);
    for (int c = 0; c < cells * H; ++c) {
        fwht256_host_reference(Krot.data() + (size_t) c * D);
        fwht256_host_reference(Vrot.data() + (size_t) c * D);
    }
    std::vector<float> hS((size_t) D * D);
    k::tq_qjl_matrix(hS.data(), D, 777u);
    k::TqCodebook cb;
    k::tq_lloyd_max_codebook(D, cb);
    float centroids[4];
    for (int i = 0; i < 4; ++i) centroids[i] = (float) cb.centroids[i];
    k::TqLayerConsts consts;
    consts.S = nullptr;  // filled once the device copy exists
    for (int i = 0; i < 4; ++i) consts.centroids[i] = centroids[i];
    for (int i = 0; i < 3; ++i) consts.boundaries[i] = (float) cb.boundaries[i];
    consts.qjl_scale = k::tq_qjl_scale(D);

    float* d_S = dalloc<float>(hS.size());
    ck(cudaMemcpy(d_S, hS.data(), hS.size() * 4, cudaMemcpyHostToDevice), "S");
    consts.S = d_S;
    float* d_Krot = dalloc<float>(Krot.size());
    float* d_Vrot = dalloc<float>(Vrot.size());
    ck(cudaMemcpy(d_Krot, Krot.data(), Krot.size() * 4, cudaMemcpyHostToDevice), "Krot");
    ck(cudaMemcpy(d_Vrot, Vrot.data(), Vrot.size() * 4, cudaMemcpyHostToDevice), "Vrot");

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = i;
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * 4, cudaMemcpyHostToDevice), "table");

    uint8_t* d_ktq = dalloc<uint8_t>((size_t) cells * H * k_row);
    uint8_t* d_vtq = dalloc<uint8_t>((size_t) cells * H * v_row);
    k::kv_append_turboquant(d_ktq, d_vtq, d_table, 0, cells, d_Krot, d_Vrot, s, consts, nullptr);
    ck(cudaDeviceSynchronize(), "append sync");

    // ---- decode the pools the device wrote: the reference reads the SAME bytes the kernel reads
    std::vector<uint8_t> hk((size_t) cells * H * k_row), hv((size_t) cells * H * v_row);
    ck(cudaMemcpy(hk.data(), d_ktq, hk.size(), cudaMemcpyDeviceToHost), "k pool");
    ck(cudaMemcpy(hv.data(), d_vtq, hv.size(), cudaMemcpyDeviceToHost), "v pool");
    std::vector<int8_t> Kcode((size_t) cells * H * D), Ksign((size_t) cells * H * D);
    std::vector<float> Knorm((size_t) cells * H), Rnorm((size_t) cells * H), Vdq((size_t) cells * H * D);
    for (int c = 0; c < cells; ++c)
        for (int h = 0; h < H; ++h) {
            const long long row = ((long long) table[c / P] * H + h) * P + c % P;
            const auto* kr = reinterpret_cast<const k::tq_key_row*>(hk.data() + (size_t) row * k_row);
            const auto* vg = reinterpret_cast<const k::tq_v_group*>(hv.data() + (size_t) row * v_row);
            for (int d = 0; d < D; ++d) {
                Kcode[((size_t) c * H + h) * D + d] = (int8_t) k::tq_code_at(kr->idx, d);
                Ksign[((size_t) c * H + h) * D + d] = (int8_t) (k::tq_sign_at(kr->signs, d) > 0.0f ? 1 : -1);
            }
            Knorm[(size_t) c * H + h] = k::f32_from_f16(kr->norm);
            Rnorm[(size_t) c * H + h] = k::f32_from_f16(kr->res_norm);
            for (int g = 0; g < D / k::TQ_BLOCK; ++g) {
                const float df = k::f32_from_f16(vg[g].d), mf = k::f32_from_f16(vg[g].m);
                for (int e = 0; e < k::TQ_BLOCK; ++e) {
                    const int code = (vg[g].codes[e / 2] >> (4 * (e % 2))) & 15;
                    Vdq[((size_t) c * H + h) * D + g * k::TQ_BLOCK + e] = df * (float) code + mf;
                }
            }
        }
    std::vector<float> Vdq_un(Vdq);
    for (int c = 0; c < cells * H; ++c) fwht256_host_reference(Vdq_un.data() + (size_t) c * D);

    // ---- the reference attention: the kernel's QJL score formula over the decoded pool, then softmax.
    // cmap maps selection position -> cell (nullptr: identity); out is [QH][D].
    const float scale = 1.0f / std::sqrt((float) D);
    auto ref_tq = [&](const float* qr, int n, const int32_t* cmap, std::vector<float>& out) {
        out.assign((size_t) QH * D, 0.0f);
        std::vector<float> sketch((size_t) QH * D), sc(n);
        for (int h = 0; h < QH; ++h)
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < D; ++j) acc += hS[(size_t) d * D + j] * qr[(size_t) h * D + j];
                sketch[(size_t) h * D + d] = acc;
            }
        for (int h = 0; h < QH; ++h) {
            const int kvh = h / PER;
            float m = -1e30f;
            for (int c = 0; c < n; ++c) {
                const int cell = cmap ? cmap[c] : c;
                float dm = 0.0f, ds = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dm += centroids[Kcode[((size_t) cell * H + kvh) * D + d]] * qr[(size_t) h * D + d];
                    ds += (float) Ksign[((size_t) cell * H + kvh) * D + d] * sketch[(size_t) h * D + d];
                }
                sc[c] = scale * (Knorm[(size_t) cell * H + kvh] * dm +
                                 consts.qjl_scale * Rnorm[(size_t) cell * H + kvh] * ds);
                m = std::max(m, sc[c]);
            }
            float l = 0.0f;
            for (int c = 0; c < n; ++c) { sc[c] = std::exp(sc[c] - m); l += sc[c]; }
            for (int c = 0; c < n; ++c) {
                const int cell = cmap ? cmap[c] : c;
                for (int d = 0; d < D; ++d)
                    out[(size_t) h * D + d] += sc[c] / l * Vdq_un[((size_t) cell * H + kvh) * D + d];
            }
        }
    };
    // the true fp32 attention of the unquantized rows (scores are rotation-invariant, so the original-domain
    // pairing q/K/V gives the same weights; the output lives in the original domain)
    auto ref_true = [&](const float* qa, int n, const int32_t* cmap, std::vector<float>& out) {
        out.assign((size_t) QH * D, 0.0f);
        std::vector<float> sc(n);
        for (int h = 0; h < QH; ++h) {
            const int kvh = h / PER;
            float m = -1e30f;
            for (int c = 0; c < n; ++c) {
                const int cell = cmap ? cmap[c] : c;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qa[(size_t) h * D + d] * K[((size_t) cell * H + kvh) * D + d];
                sc[c] = dot * scale;
                m = std::max(m, sc[c]);
            }
            float l = 0.0f;
            for (int c = 0; c < n; ++c) { sc[c] = std::exp(sc[c] - m); l += sc[c]; }
            for (int c = 0; c < n; ++c) {
                const int cell = cmap ? cmap[c] : c;
                for (int d = 0; d < D; ++d)
                    out[(size_t) h * D + d] += sc[c] / l * V[((size_t) cell * H + kvh) * D + d];
            }
        }
    };

    // ---- the query, the selections and the shared device buffers
    std::vector<float> q((size_t) QH * D);
    for (auto& x : q) x = nd(rng);
    std::vector<float> qrot(q);
    for (int h = 0; h < QH; ++h) fwht256_host_reference(qrot.data() + (size_t) h * D);
    float* d_q = dalloc<float>(qrot.size());
    ck(cudaMemcpy(d_q, qrot.data(), qrot.size() * 4, cudaMemcpyHostToDevice), "q");
    k::QsaAttnPools pools;
    pools.k_tq = d_ktq; pools.v_tq = d_vtq; pools.tq_S = d_S;
    for (int i = 0; i < 4; ++i) pools.tq_centroids[i] = consts.centroids[i];
    pools.page_table = d_table;
    // the all-cells selection and the random-cells selection (cells [edge, cells))
    std::vector<int32_t> ids_all(cells), ids_rand(n_rand), cmap_rand(n_rand);
    for (int i = 0; i < cells; ++i) ids_all[i] = i;
    for (int i = 0; i < n_rand; ++i) { ids_rand[i] = edge + i; cmap_rand[i] = edge + i; }
    int32_t* d_ids_all = dalloc<int32_t>(cells);
    ck(cudaMemcpy(d_ids_all, ids_all.data(), cells * 4, cudaMemcpyHostToDevice), "ids_all");
    int32_t* d_ids_rand = dalloc<int32_t>(n_rand);
    ck(cudaMemcpy(d_ids_rand, ids_rand.data(), n_rand * 4, cudaMemcpyHostToDevice), "ids_rand");
    int32_t step_all[k::kStepCount], step_rand[k::kStepCount];
    k::qsa_step_fill(step_all, cells - 1, s);
    step_all[k::kStepWidth] = cells;
    k::qsa_step_fill(step_rand, n_rand - 1, s);
    step_rand[k::kStepWidth] = n_rand;
    int32_t *d_step_all = dalloc<int32_t>(k::kStepCount), *d_step_rand = dalloc<int32_t>(k::kStepCount);
    ck(cudaMemcpy(d_step_all, step_all, sizeof step_all, cudaMemcpyHostToDevice), "step_all");
    ck(cudaMemcpy(d_step_rand, step_rand, sizeof step_rand, cudaMemcpyHostToDevice), "step_rand");
    float* d_scr = dalloc<float>(k::qsa_decode_attn_scratch_floats(cells, s) + 16);
    float* d_attn = dalloc<float>((size_t) QH * D);

    // [1/5] the step form: edge-inclusive gate, then the random-cell gate and the fidelity report
    k::qsa_decode_attn_step(d_q, pools, d_ids_all, d_step_all, cells, s, d_scr, d_attn, nullptr);
    k::fwht256_inplace_cuda(d_attn, QH, nullptr);
    ck(cudaDeviceSynchronize(), "attn sync");
    std::vector<float> h_attn((size_t) QH * D), ref_deq;
    ck(cudaMemcpy(h_attn.data(), d_attn, h_attn.size() * 4, cudaMemcpyDeviceToHost), "attn");
    ref_tq(qrot.data(), cells, nullptr, ref_deq);
    double max_all = 0.0;
    for (size_t i = 0; i < h_attn.size(); ++i) max_all = std::max(max_all, (double) std::fabs(h_attn[i] - ref_deq[i]));
    const bool aok = max_all < 5e-3;
    std::printf("[1/5] step attention (mode 8, all cells): %s (vs pool-bytes ref %.2e)\n", aok ? "PASS" : "FAIL",
                max_all);
    if (!aok) g_fail = 1;
    k::qsa_decode_attn_step(d_q, pools, d_ids_rand, d_step_rand, n_rand, s, d_scr, d_attn, nullptr);
    k::fwht256_inplace_cuda(d_attn, QH, nullptr);
    ck(cudaDeviceSynchronize(), "attn rand sync");
    std::vector<float> h_attn_r((size_t) QH * D), golden;
    ck(cudaMemcpy(h_attn_r.data(), d_attn, h_attn_r.size() * 4, cudaMemcpyDeviceToHost), "attn r");
    golden = h_attn_r;
    std::vector<float> ref_tru, ref_deq_r;
    ref_true(q.data(), n_rand, cmap_rand.data(), ref_tru);
    ref_tq(qrot.data(), n_rand, cmap_rand.data(), ref_deq_r);
    double max_deq = 0.0, max_true = 0.0, ref_scale = 1.0;
    for (size_t i = 0; i < h_attn_r.size(); ++i) {
        max_deq = std::max(max_deq, (double) std::fabs(h_attn_r[i] - ref_deq_r[i]));
        max_true = std::max(max_true, (double) std::fabs(h_attn_r[i] - ref_tru[i]));
        ref_scale = std::max(ref_scale, (double) std::fabs(ref_tru[i]));
    }
    const bool rok = max_deq < 5e-3;
    std::printf("[1/5] step attention (mode 8, random cells): %s (vs pool-bytes ref %.2e; vs true fp32 %.2e, "
                "relative %.2e)\n",
                rok ? "PASS" : "FAIL", max_deq, max_true, max_true / ref_scale);
    if (!rok) g_fail = 1;
    if (max_true / ref_scale > 0.25) g_fail = 1;   // the fidelity sanity bound

    // [2/5] the batched form with per-query widths (the verify window's exact call, record_qsa.cpp)
    {
        const int nq = 3;
        std::vector<float> qb((size_t) nq * QH * D);   // the batch form reads one q row per query
        for (int i = 0; i < nq; ++i) std::memcpy(&qb[(size_t) i * QH * D], qrot.data(), (size_t) QH * D * 4);
        float* d_qb = dalloc<float>(qb.size());
        ck(cudaMemcpy(d_qb, qb.data(), qb.size() * 4, cudaMemcpyHostToDevice), "qb");
        std::vector<int32_t> ids2((size_t) nq * cells);
        for (int i = 0; i < nq; ++i)
            for (int c = 0; c < cells; ++c) ids2[(size_t) i * cells + c] = c;
        int32_t* d_ids2 = dalloc<int32_t>(ids2.size());
        ck(cudaMemcpy(d_ids2, ids2.data(), ids2.size() * 4, cudaMemcpyHostToDevice), "ids2");
        int32_t* d_steps2 = dalloc<int32_t>((size_t) nq * k::kStepCount);
        for (int i = 0; i < nq; ++i) {
            int32_t st[k::kStepCount];
            k::qsa_step_fill(st, cells - 1 - i, s);
            st[k::kStepWidth] = cells - i;
            ck(cudaMemcpy(d_steps2 + i * k::kStepCount, st, sizeof st, cudaMemcpyHostToDevice), "steps2");
        }
        float* d_scr2 = dalloc<float>(k::qsa_decode_attn_scratch_floats(cells, s) * nq + 64);
        float* d_at2 = dalloc<float>((size_t) nq * QH * D);
        k::qsa_decode_attn_batch(d_qb, pools, d_ids2, d_steps2, cells, s, d_scr2, d_at2, nq, nullptr);
        k::fwht256_inplace_cuda(d_at2, (int64_t) nq * QH, nullptr);
        ck(cudaDeviceSynchronize(), "attn2 sync");
        std::vector<float> h_at2((size_t) nq * QH * D);
        ck(cudaMemcpy(h_at2.data(), d_at2, h_at2.size() * 4, cudaMemcpyDeviceToHost), "at2");
        double max_b = 0.0;
        std::vector<float> ref;
        for (int i = 0; i < nq; ++i) {
            const int w = cells - i;
            ref_tq(qrot.data(), w, nullptr, ref);
            for (int h = 0; h < QH; ++h)
                for (int d = 0; d < D; ++d)
                    max_b = std::max(max_b, (double) std::fabs(h_at2[((size_t) i * QH + h) * D + d] - ref[(size_t) h * D + d]));
        }
        const bool bok = max_b < 5e-3;
        std::printf("[2/5] batched attention (mode 8, per-query widths): %s (vs pool-bytes ref %.2e)\n",
                    bok ? "PASS" : "FAIL", max_b);
        if (!bok) g_fail = 1;
    }

    // [3/5] the prompt fallback's shape: 64 queries, each attending to its causal prefix of random cells
    // (the prefix covers cells [edge, edge+t+1); edge cells stay out - see the file header)
    {
        const int T = 64;
        std::vector<float> qp((size_t) T * QH * D);
        for (auto& x : qp) x = nd(rng);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < QH; ++h) fwht256_host_reference(qp.data() + ((size_t) t * QH + h) * D);
        float* d_qp = dalloc<float>(qp.size());
        ck(cudaMemcpy(d_qp, qp.data(), qp.size() * 4, cudaMemcpyHostToDevice), "qp");
        std::vector<int32_t> ids3((size_t) T * T);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < T; ++i) ids3[(size_t) t * T + i] = i <= t ? edge + i : 0;
        int32_t* d_ids3 = dalloc<int32_t>(ids3.size());
        ck(cudaMemcpy(d_ids3, ids3.data(), ids3.size() * 4, cudaMemcpyHostToDevice), "ids3");
        int32_t* d_steps3 = dalloc<int32_t>((size_t) T * k::kStepCount);
        for (int t = 0; t < T; ++t) {
            int32_t st[k::kStepCount];
            k::qsa_step_fill(st, t, s);
            st[k::kStepWidth] = t + 1;
            ck(cudaMemcpy(d_steps3 + t * k::kStepCount, st, sizeof st, cudaMemcpyHostToDevice), "steps3");
        }
        float* d_scr3 = dalloc<float>(k::qsa_decode_attn_scratch_floats(T, s) * T + 64);
        float* d_at3 = dalloc<float>((size_t) T * QH * D);
        k::qsa_decode_attn_batch(d_qp, pools, d_ids3, d_steps3, T, s, d_scr3, d_at3, T, nullptr);
        k::fwht256_inplace_cuda(d_at3, (int64_t) T * QH, nullptr);
        ck(cudaDeviceSynchronize(), "attn3 sync");
        std::vector<float> h_at3((size_t) T * QH * D);
        ck(cudaMemcpy(h_at3.data(), d_at3, h_at3.size() * 4, cudaMemcpyDeviceToHost), "at3");
        double max_c = 0.0;
        std::vector<float> ref;
        for (int t = 0; t < T; ++t) {
            ref_tq(qp.data() + (size_t) t * QH * D, t + 1, cmap_rand.data(), ref);
            for (int h = 0; h < QH; ++h)
                for (int d = 0; d < D; ++d)
                    max_c = std::max(max_c, (double) std::fabs(h_at3[((size_t) t * QH + h) * D + d] - ref[(size_t) h * D + d]));
        }
        const bool cok = max_c < 5e-3;
        std::printf("[3/5] prompt-fallback batch (causal prefixes, mode 8): %s (vs pool-bytes ref %.2e)\n",
                    cok ? "PASS" : "FAIL", max_c);
        if (!cok) g_fail = 1;
    }

    // [4/5] page geometry invariance: the same selection at page_size 1, 512 and a permuted table at 4
    {
        struct Variant { int ps; bool perm; const char* name; };
        const Variant vars[] = {{1, false, "page_size 1"}, {512, false, "page_size 512"}, {P, true, "permuted table"}};
        for (const Variant& v : vars) {
            const int pv = cells / v.ps;
            std::vector<int32_t> tv(pv);
            for (int i = 0; i < pv; ++i) tv[i] = v.perm ? (i * 7 + 5) % pv : i;
            int32_t* d_tv = dalloc<int32_t>(pv);
            ck(cudaMemcpy(d_tv, tv.data(), pv * 4, cudaMemcpyHostToDevice), "tv");
            ck(cudaMemset(d_ktq, 0, (size_t) cells * H * k_row), "reset k");
            ck(cudaMemset(d_vtq, 0, (size_t) cells * H * v_row), "reset v");
            k::QsaShapes sv = s;
            sv.page_size = v.ps;
            k::kv_append_turboquant(d_ktq, d_vtq, d_tv, 0, cells, d_Krot, d_Vrot, sv, consts, nullptr);
            k::QsaAttnPools pv_pools = pools;
            pv_pools.page_table = d_tv;
            float* d_at4 = dalloc<float>((size_t) QH * D);
            k::qsa_decode_attn_step(d_q, pv_pools, d_ids_rand, d_step_rand, n_rand, sv, d_scr, d_at4, nullptr);
            // the kernel's output lives in the rotated domain; un-rotate exactly as [1/5] did, then the bytes
            // must match the base fixture bit for bit (same cells, same order, same values)
            k::fwht256_inplace_cuda(d_at4, QH, nullptr);
            ck(cudaDeviceSynchronize(), "attn4 sync");
            std::vector<float> h_at4((size_t) QH * D);
            ck(cudaMemcpy(h_at4.data(), d_at4, h_at4.size() * 4, cudaMemcpyDeviceToHost), "at4");
            const bool same = h_at4 == golden;
            std::printf("[4/5] %s: %s (bitwise vs the base fixture)\n", v.name, same ? "PASS" : "FAIL");
            if (!same) g_fail = 1;
            cudaFree(d_at4);
            cudaFree(d_tv);
        }
        // restore the base fixture (identity table, page_size P) for the groups that follow
        ck(cudaMemset(d_ktq, 0, (size_t) cells * H * k_row), "restore k");
        ck(cudaMemset(d_vtq, 0, (size_t) cells * H * v_row), "restore v");
        k::kv_append_turboquant(d_ktq, d_vtq, d_table, 0, cells, d_Krot, d_Vrot, s, consts, nullptr);
        ck(cudaDeviceSynchronize(), "restore sync");
    }

    // [5/5] mode 8 against mode 0 (fp16 pools over the same rotated rows), random cells: the quantization's
    // effect on realistic data. The number itself is the fidelity evidence; the bound only catches garbage.
    {
        uint16_t* d_k16 = dalloc<uint16_t>((size_t) cells * H * D);
        uint16_t* d_v16 = dalloc<uint16_t>((size_t) cells * H * D);
        float *d_kcur = dalloc<float>((size_t) H * D), *d_vcur = dalloc<float>((size_t) H * D);
        for (int c = 0; c < cells; ++c) {
            ck(cudaMemcpy(d_kcur, &Krot[(size_t) c * H * D], (size_t) H * D * 4, cudaMemcpyHostToDevice), "kcur");
            ck(cudaMemcpy(d_vcur, &Vrot[(size_t) c * H * D], (size_t) H * D * 4, cudaMemcpyHostToDevice), "vcur");
            k::kv_append(d_k16, d_v16, d_table, c, d_kcur, d_vcur, s, nullptr);
        }
        ck(cudaDeviceSynchronize(), "fp16 append sync");
        k::QsaAttnPools p0;
        p0.k_pool = d_k16;
        p0.v_pool = d_v16;
        p0.page_table = d_table;
        float* d_at5 = dalloc<float>((size_t) QH * D);
        k::qsa_decode_attn_step(d_q, p0, d_ids_rand, d_step_rand, n_rand, s, d_scr, d_at5, nullptr);
        k::fwht256_inplace_cuda(d_at5, QH, nullptr);
        ck(cudaDeviceSynchronize(), "attn5 sync");
        std::vector<float> h_at5((size_t) QH * D);
        ck(cudaMemcpy(h_at5.data(), d_at5, h_at5.size() * 4, cudaMemcpyDeviceToHost), "at5");
        double max_d = 0.0, m0 = 1.0;
        for (size_t i = 0; i < h_at5.size(); ++i) {
            max_d = std::max(max_d, (double) std::fabs(h_attn_r[i] - h_at5[i]));   // [1/5]'s mode-8 run, same selection
            m0 = std::max(m0, (double) std::fabs(h_at5[i]));
        }
        const bool eok = max_d / m0 < 0.25;
        std::printf("[5/5] mode 8 vs mode 0 on the same KV (random cells): max abs %.2e, relative %.2e %s\n", max_d,
                    max_d / m0, eok ? "(within sanity bound)" : "(OUT OF BOUND)");
        if (!eok) g_fail = 1;
    }

    std::printf(g_fail ? "qsa_tq_attn_parity: FAIL\n" : "qsa_tq_attn_parity: PASS\n");
    return g_fail;
}