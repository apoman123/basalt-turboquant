// tests/models/qwen4exp/kernels/kv_turboquant_parity.cpp - TurboQuant KV append and gather against host
// references (GPU, no model). Every comparison is BIT-EXACT: the host mirrors reproduce the kernels' reduction
// orders (one value per lane, the xor-shuffle tree, the serial warp-partial sum, the serial fma columns) and
// the kernels' explicit IEEE ops (__fmul_rn/__fsub_rn/__fadd_rn), so codes, signs, norms, the folded keys and
// the dequantized values must agree to the last bit.
// The run is parameterized by the K/V code widths (--tq-k-bits/--tq-v-bits select 1, 2, 3, 4 or 8): by
// default every selectable width runs at least once in both K and V (--all runs every combination, --k N --v M
// one). Groups:
//   1. the step append (K row + V row) vs the host packers, over cells covering zeros, a constant, subnormals,
//      a large value and an asymmetric range;
//   2. the prompt batch packer vs the same references;
//   3. the gather (folded key + dequantized value) and the QJL sketch vs the host references, bitwise;
//   4. unbiasedness through the device fold: E[<q, khat_folded>] = <q, k> over 32 projections x 64 keys;
//   5. position/window independence and page-size invariance (1, 4 and 512 with permuted tables);
//   6. timing: us/call and achieved GB/s for append step/batch and gather at cap 2048;
//   7. growth across appends: two batch appends at different positions (a 128-cell pool over 32 pages),
//      then ONE gather spanning both - the storage half of the decode cycle (attention is read-only over
//      the pools, proven by qsa_tq_attn_parity).
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_turboquant.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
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
// The widths the run in flight packs and gathers at: report() labels every group with them.
int g_k_bits = k::TQ_K_BITS, g_v_bits = k::TQ_V_BITS;
void report(int group, const char* name, bool ok, const char* fmt, double a, double b) {
    std::printf("[k=%d v=%d] [%d/7] %s: %s", g_k_bits, g_v_bits, group, name, ok ? "PASS" : "FAIL");
    if (fmt != nullptr) std::printf(fmt, a, b);
    std::printf("\n");
    if (!ok) g_fail = 1;
}

// kv_q4_parity.cpp's exact CPU reference.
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

// The device's xor-shuffle reduction tree, lane by lane (a temp copy keeps every lane reading the previous
// step's values, as __shfl_xor_sync does).
void warp_tree32(float v[32]) {
    for (int o = 16; o > 0; o >>= 1) {
        float t[32];
        for (int l = 0; l < 32; ++l) t[l] = v[l];
        for (int l = 0; l < 32; ++l) v[l] = t[l] + t[l ^ o];
    }
}

// The kernel's squared-norm reduction in its exact order: head_dim 256 over 256 threads means one value per
// lane, the warp tree, then the serial sum of the eight warp partials by thread 0.
float device_order_sum_sq(const float* x, int n) {
    float red[8];
    for (int w = 0; w < 8; ++w) {
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = std::fma(x[w * 32 + l], x[w * 32 + l], 0.0f);
        warp_tree32(v);
        red[w] = v[0];
    }
    float s = 0.0f;
    for (int w = 0; w < 8; ++w) s += red[w];
    (void) n;
    return s;
}

// One row of S*v in the kernel's order: lane l accumulates the columns l, l+32, ... with fma, the tree
// combines, lane 0 stores. Every row of the matvec, so the signs and the sketch both mirror it.
void device_order_matvec(const float* S, const float* v, float* out, int d) {
    for (int row = 0; row < d; ++row) {
        float acc[32];
        for (int l = 0; l < 32; ++l) {
            acc[l] = 0.0f;
            for (int j = l; j < d; j += 32) acc[l] = std::fma(S[(size_t) row * d + j], v[j], acc[l]);
        }
        warp_tree32(acc);
        out[row] = acc[0];
    }
}

// The K packer of tq_quant_key_stage, bit for bit, at any selectable width. The code lookup is the 2-bit
// comparison chain at k=2 and the binary search over the codebook's boundaries otherwise (tq_code_of); the
// codes pack through tq_set_code_bits (the kernel's per-width switch writes the same bits), the signs through
// tq_set_sign, and the two fp16 norms follow the codes and signs at the width-dependent offsets.
void quantize_tq_key_host(const float* x, const float* S, const float* centroids, const float* boundaries,
                          int k_bits, int d, std::vector<uint8_t>& row) {
    const float norm = std::sqrt(device_order_sum_sq(x, d));
    std::vector<int> codes((size_t) d);
    std::vector<float> r((size_t) d);
    const int n_boundaries = (1 << k_bits) - 1;
    for (int j = 0; j < d; ++j) {
        const float u = x[j] / norm;
        int code;
        if (k_bits == 2) {
            code = (u < boundaries[0]) ? 0 : (u < boundaries[1]) ? 1 : (u < boundaries[2]) ? 2 : 3;
        } else {
            int lo = 0, hi = n_boundaries;   // tq_code_of's binary search, bit for bit
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (u < boundaries[mid]) hi = mid;
                else lo = mid + 1;
            }
            code = lo;
        }
        codes[(size_t) j] = code;
        const float kh = norm * centroids[code];
        r[(size_t) j] = x[j] - kh;
    }
    const float res_norm = std::sqrt(device_order_sum_sq(r.data(), d));
    std::vector<float> sv((size_t) d);
    device_order_matvec(S, r.data(), sv.data(), d);

    const size_t code_bytes = (size_t) d * (size_t) k_bits / 8;
    row.assign(code_bytes + d / 8 + 4, 0);
    for (int j = 0; j < d; ++j) k::tq_set_code_bits(row.data(), j, codes[(size_t) j], k_bits);
    for (int j = 0; j < d; ++j) k::tq_set_sign(row.data() + code_bytes, j, sv[(size_t) j] >= 0.0f);
    const uint16_t nb = k::f16_from_f32(norm), rb = k::f16_from_f32(res_norm);
    std::memcpy(row.data() + code_bytes + d / 8, &nb, 2);
    std::memcpy(row.data() + code_bytes + d / 8 + 2, &rb, 2);
}

// The V packer of tq_quant_value_stage, bit for bit, at any selectable width: quantizing against the STORED
// fp16 d and m, ties to even. levels = 2^v_bits; d = fp16((max - min) / (levels - 1)), m = fp16(min); the
// group is 4 + 4*v_bits bytes and its codes pack through tq_set_code_bits (v=4's paired-nibble byte, v=8's
// one byte per value and the {1,2,3} bit arrays are all that layout).
void quantize_tq_value_host(const float* x, int v_bits, int d, std::vector<uint8_t>& row) {
    const int levels = 1 << v_bits;
    const size_t gbytes = k::tq_v_group_bytes(v_bits);
    row.assign((size_t) (d / 32) * gbytes, 0);
    for (int g = 0; g < d / 32; ++g) {
        float mn = x[g * 32], mx = x[g * 32];
        for (int i = 1; i < 32; ++i) {
            mn = std::min(mn, x[g * 32 + i]);
            mx = std::max(mx, x[g * 32 + i]);
        }
        const uint16_t db = k::f16_from_f32((mx - mn) / (float) (levels - 1)), mb = k::f16_from_f32(mn);
        const float df = k::f32_from_f16(db), mf = k::f32_from_f16(mb);
        uint8_t* grp = row.data() + (size_t) g * gbytes;
        std::memcpy(grp, &db, 2);
        std::memcpy(grp + 2, &mb, 2);
        for (int i = 0; i < 32; ++i) {
            int q = 0;
            if (df > 0.0f) {
                q = (int) std::nearbyint((x[g * 32 + i] - mf) / df);
                q = std::max(0, std::min(levels - 1, q));
            }
            k::tq_set_code_bits(grp + 4, i, q, v_bits);
        }
    }
}
}  // namespace

// One width run: the seven groups over a fresh fixture, pool and codebook at (k_bits, v_bits). False when any
// group failed.
bool run_parity(int k_bits, int v_bits) {
    const int before = g_fail;
    g_k_bits = k_bits;
    g_v_bits = v_bits;
    std::printf("--- K %d-bit codes, V %d-bit values ---\n", k_bits, v_bits);
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 4;
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size;
    const int QH = (int) s.n_head;
    const int pages = 16, cells = pages * P;
    const int64_t k_row = (int64_t) k::kv_tq_key_bytes_per_head(D, k_bits);
    const int64_t v_row = (int64_t) k::kv_tq_value_bytes_per_head(D, v_bits);
    const size_t code_bytes = (size_t) D * (size_t) k_bits / 8;   // one K row's code region
    const size_t v_gbytes = k::tq_v_group_bytes(v_bits);          // one V group

    // ---- fixtures and the per-layer constants
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 7 + 5) % pages;
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * 4, cudaMemcpyHostToDevice), "table");

    std::vector<float> K((size_t) cells * H * D), V((size_t) cells * H * D);
    for (auto& x : K) x = nd(rng) * 0.5f;
    for (auto& x : V) x = nd(rng) * 0.5f;
    // the edge rows, on every head: zeros, a constant, subnormals, a large value, an asymmetric range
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

    k::TqCodebook cb{};
    k::tq_lloyd_max_codebook(D, cb, k_bits);
    std::vector<float> centroids((size_t) 1 << k_bits), boundaries((size_t) (1 << k_bits) - 1);
    for (size_t i = 0; i < centroids.size(); ++i) centroids[i] = (float) cb.centroids[i];
    for (size_t i = 0; i < boundaries.size(); ++i) boundaries[i] = (float) cb.boundaries[i];
    const float qjl_scale = k::tq_qjl_scale(D);
    std::vector<float> S_host((size_t) D * D);
    k::tq_qjl_matrix(S_host.data(), D, 12345);
    float* d_S = dalloc<float>(S_host.size());
    ck(cudaMemcpy(d_S, S_host.data(), S_host.size() * 4, cudaMemcpyHostToDevice), "S");
    k::TqLayerConsts consts;
    consts.S = d_S;
    std::memcpy(consts.centroids, centroids.data(), centroids.size() * sizeof(float));
    std::memcpy(consts.boundaries, boundaries.data(), boundaries.size() * sizeof(float));
    consts.qjl_scale = qjl_scale;
    consts.k_bits = k_bits;
    consts.v_bits = v_bits;

    // ---- host references: pack every (cell, head) row
    std::vector<std::vector<uint8_t>> rk((size_t) cells * H), rv((size_t) cells * H);
    for (int c = 0; c < cells; ++c)
        for (int h = 0; h < H; ++h) {
            quantize_tq_key_host(&Krot[((size_t) c * H + h) * D], S_host.data(), centroids.data(),
                                 boundaries.data(), k_bits, D, rk[(size_t) c * H + h]);
            quantize_tq_value_host(&Vrot[((size_t) c * H + h) * D], v_bits, D, rv[(size_t) c * H + h]);
        }

    uint8_t* d_k = dalloc<uint8_t>((size_t) cells * H * k_row);
    uint8_t* d_v = dalloc<uint8_t>((size_t) cells * H * v_row);
    float *d_kcur = dalloc<float>((size_t) H * D), *d_vcur = dalloc<float>((size_t) H * D);
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);

    // ---- [1/7] the step append, cell by cell
    int append_bad = 0;
    for (int c = 0; c < cells; ++c) {
        ck(cudaMemcpy(d_kcur, &Krot[(size_t) c * H * D], (size_t) H * D * 4, cudaMemcpyHostToDevice), "kcur");
        ck(cudaMemcpy(d_vcur, &Vrot[(size_t) c * H * D], (size_t) H * D * 4, cudaMemcpyHostToDevice), "vcur");
        int32_t step[k::kStepCount];
        k::qsa_step_fill(step, c, s);
        ck(cudaMemcpy(d_step, step, sizeof step, cudaMemcpyHostToDevice), "step");
        k::kv_append_turboquant_step(d_k, d_v, d_table, d_step, d_kcur, d_vcur, s, consts, nullptr);
    }
    ck(cudaDeviceSynchronize(), "append sync");
    {
        std::vector<uint8_t> hk((size_t) cells * H * k_row), hv((size_t) cells * H * v_row);
        ck(cudaMemcpy(hk.data(), d_k, hk.size(), cudaMemcpyDeviceToHost), "k");
        ck(cudaMemcpy(hv.data(), d_v, hv.size(), cudaMemcpyDeviceToHost), "v");
        for (int c = 0; c < cells; ++c)
            for (int h = 0; h < H; ++h) {
                const long long row = ((long long) table[c / P] * H + h) * P + c % P;
                const uint8_t* kg = hk.data() + (size_t) row * k_row;
                const uint8_t* vg = hv.data() + (size_t) row * v_row;
                if (std::memcmp(kg, rk[(size_t) c * H + h].data(), (size_t) k_row) != 0) ++append_bad;
                if (std::memcmp(vg, rv[(size_t) c * H + h].data(), (size_t) v_row) != 0) ++append_bad;
            }
    }
    report(1, "step append (rotated K/V), bitwise vs the host packers", append_bad == 0, " (%.0f bad rows)",
           (double) append_bad, 0.0);

    // ---- [2/7] the prompt batch packer over the same 64 cells at pos 0 (identity table)
    const int T = 64;
    uint8_t* d_kb = dalloc<uint8_t>((size_t) cells * H * k_row);
    uint8_t* d_vb = dalloc<uint8_t>((size_t) cells * H * v_row);
    int32_t* d_ident = dalloc<int32_t>((size_t) cells / P);
    {
        std::vector<int32_t> ident((size_t) cells / P);
        for (int i = 0; i < cells / P; ++i) ident[(size_t) i] = i;
        ck(cudaMemcpy(d_ident, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice), "ident");
    }
    float* d_K = dalloc<float>((size_t) T * H * D);
    float* d_V = dalloc<float>((size_t) T * H * D);
    ck(cudaMemcpy(d_K, Krot.data(), (size_t) T * H * D * 4, cudaMemcpyHostToDevice), "K prompt");
    ck(cudaMemcpy(d_V, Vrot.data(), (size_t) T * H * D * 4, cudaMemcpyHostToDevice), "V prompt");
    k::kv_append_turboquant(d_kb, d_vb, d_ident, 0, T, d_K, d_V, s, consts, nullptr);
    ck(cudaDeviceSynchronize(), "prompt sync");
    int prompt_bad = 0;
    {
        std::vector<uint8_t> bk((size_t) cells * H * k_row), bv((size_t) cells * H * v_row);
        ck(cudaMemcpy(bk.data(), d_kb, bk.size(), cudaMemcpyDeviceToHost), "batch k");
        ck(cudaMemcpy(bv.data(), d_vb, bv.size(), cudaMemcpyDeviceToHost), "batch v");
        for (int c = 0; c < T; ++c)
            for (int h = 0; h < H; ++h) {
                const long long row = ((long long) (c / P) * H + h) * P + c % P;
                if (std::memcmp(bk.data() + (size_t) row * k_row, rk[(size_t) c * H + h].data(), (size_t) k_row) != 0)
                    ++prompt_bad;
                if (std::memcmp(bv.data() + (size_t) row * v_row, rv[(size_t) c * H + h].data(), (size_t) v_row) != 0)
                    ++prompt_bad;
            }
    }
    report(2, "prompt batch packer, bitwise vs the same references", prompt_bad == 0, " (%.0f bad rows)",
           (double) prompt_bad, 0.0);

    // ---- [3/7] the gather (folded key + dequantized value) and the QJL sketch, bitwise
    std::vector<int32_t> ids(cells);
    for (int i = 0; i < cells; ++i) ids[i] = i;
    int32_t* d_ids = dalloc<int32_t>(cells);
    ck(cudaMemcpy(d_ids, ids.data(), cells * 4, cudaMemcpyHostToDevice), "ids");
    int32_t step[k::kStepCount];
    k::qsa_step_fill(step, cells - 1, s);
    step[k::kStepWidth] = cells;
    ck(cudaMemcpy(d_step, step, sizeof step, cudaMemcpyHostToDevice), "step2");
    uint16_t *d_ksc = dalloc<uint16_t>((size_t) cells * H * D), *d_vsc = dalloc<uint16_t>((size_t) cells * H * D);
    k::kv_gather_turboquant_step(d_k, d_v, d_table, d_ids, d_step, cells, s, consts, d_ksc, d_vsc, nullptr);
    ck(cudaDeviceSynchronize(), "gather sync");
    int gather_bad = 0;
    {
        std::vector<uint16_t> h_ksc((size_t) cells * H * D), h_vsc((size_t) cells * H * D);
        ck(cudaMemcpy(h_ksc.data(), d_ksc, h_ksc.size() * 2, cudaMemcpyDeviceToHost), "ksc");
        ck(cudaMemcpy(h_vsc.data(), d_vsc, h_vsc.size() * 2, cudaMemcpyDeviceToHost), "vsc");
        for (int c = 0; c < cells; ++c)
            for (int h = 0; h < H; ++h) {
                const auto& kr = rk[(size_t) c * H + h];
                const auto& vr = rv[(size_t) c * H + h];
                const uint16_t* knorm = reinterpret_cast<const uint16_t*>(kr.data() + code_bytes + D / 8);
                const float norm = k::f32_from_f16(knorm[0]), res_norm = k::f32_from_f16(knorm[1]);
                const float qjl = qjl_scale * res_norm;
                std::vector<float> signs((size_t) D);
                for (int d = 0; d < D; ++d) signs[(size_t) d] = k::tq_sign_at(kr.data() + code_bytes, d);
                for (int d = 0; d < D; ++d) {
                    float corr = 0.0f;
                    for (int j = 0; j < D; ++j) corr = std::fma(S_host[(size_t) j * D + d], signs[(size_t) j], corr);
                    const int code = k::tq_code_at_bits(kr.data(), d, k_bits);
                    const float mse_part = norm * centroids[(size_t) code];
                    const float want = k::f16_from_f32(mse_part + qjl * corr);
                    const uint16_t got_k = h_ksc[((size_t) c * H + h) * D + d];
                    if (got_k != want) ++gather_bad;
                    const int g = d / 32, e = d % 32;
                    const uint8_t* grp = vr.data() + (size_t) g * v_gbytes;
                    uint16_t db, mb;
                    std::memcpy(&db, grp, 2);
                    std::memcpy(&mb, grp + 2, 2);
                    const int qcode = k::tq_code_at_bits(grp + 4, e, v_bits);
                    const float vval = k::f32_from_f16(db) * (float) qcode + k::f32_from_f16(mb);
                    const uint16_t want_v = k::f16_from_f32(vval);
                    if (h_vsc[((size_t) c * H + h) * D + d] != want_v) ++gather_bad;
                }
            }
    }
    // the sketch: S*q' per query head, bitwise vs the host matvec
    std::vector<float> q((size_t) QH * D);
    for (auto& x : q) x = nd(rng);
    std::vector<float> qrot(q);
    for (int h = 0; h < QH; ++h) fwht256_host_reference(qrot.data() + (size_t) h * D);
    float* d_q = dalloc<float>(qrot.size());
    ck(cudaMemcpy(d_q, qrot.data(), qrot.size() * 4, cudaMemcpyHostToDevice), "q");
    float* d_sketch = dalloc<float>(qrot.size());
    k::tq_qjl_sketch(d_q, consts, 1, QH, D, d_sketch, nullptr);
    ck(cudaDeviceSynchronize(), "sketch sync");
    int sketch_bad = 0;
    {
        std::vector<float> h_sk(qrot.size());
        ck(cudaMemcpy(h_sk.data(), d_sketch, h_sk.size() * 4, cudaMemcpyDeviceToHost), "sketch");
        std::vector<float> ref((size_t) D);
        for (int h = 0; h < QH; ++h) {
            device_order_matvec(S_host.data(), qrot.data() + (size_t) h * D, ref.data(), D);
            for (int d = 0; d < D; ++d) {
                const float got = h_sk[(size_t) h * D + d];
                if (std::memcmp(&got, &ref[(size_t) d], 4) != 0) ++sketch_bad;
            }
        }
    }
    report(3, "gather (fold) + sketch, bitwise vs the host references", gather_bad == 0 && sketch_bad == 0,
           " (%.0f gather, %.0f sketch bad)", (double) gather_bad, (double) sketch_bad);

    // ---- [4/7] unbiasedness through the device fold: 32 projections x 64 random keys
    {
        const int nS = 32, nKeys = 64;
        std::vector<double> errs;
        errs.reserve((size_t) nS * nKeys);
        std::vector<double> true_dots;
        true_dots.reserve((size_t) nS * nKeys);
        for (int si = 0; si < nS; ++si) {
            std::vector<float> S_i((size_t) D * D);
            k::tq_qjl_matrix(S_i.data(), D, (uint32_t) (1000 + si));
            float* d_Si = dalloc<float>(S_i.size());
            ck(cudaMemcpy(d_Si, S_i.data(), S_i.size() * 4, cudaMemcpyHostToDevice), "S_i");
            k::TqLayerConsts ci;
            ci.S = d_Si;
            std::memcpy(ci.centroids, centroids.data(), centroids.size() * sizeof(float));
            std::memcpy(ci.boundaries, boundaries.data(), boundaries.size() * sizeof(float));
            ci.qjl_scale = qjl_scale;
            ci.k_bits = k_bits;
            ci.v_bits = v_bits;
            std::vector<float> keys((size_t) nKeys * H * D), qk((size_t) nKeys * D);
            for (auto& x : keys) x = nd(rng) * 2.0f;
            for (auto& x : qk) x = nd(rng);
            float* d_keys = dalloc<float>(keys.size());
            float* d_qk = dalloc<float>(qk.size());
            ck(cudaMemcpy(d_keys, keys.data(), keys.size() * 4, cudaMemcpyHostToDevice), "keys");
            ck(cudaMemcpy(d_qk, qk.data(), qk.size() * 4, cudaMemcpyHostToDevice), "qk");
            uint8_t* d_ki = dalloc<uint8_t>((size_t) nKeys * H * k_row);
            uint8_t* d_vi = dalloc<uint8_t>((size_t) nKeys * H * v_row);
            k::kv_append_turboquant(d_ki, d_vi, d_ident, 0, nKeys, d_keys, d_keys, s, ci, nullptr);
            int32_t st[k::kStepCount];
            k::qsa_step_fill(st, nKeys - 1, s);
            st[k::kStepWidth] = nKeys;
            int32_t* d_st = dalloc<int32_t>(k::kStepCount);
            ck(cudaMemcpy(d_st, st, sizeof st, cudaMemcpyHostToDevice), "st");
            uint16_t *d_ksc2 = dalloc<uint16_t>((size_t) nKeys * H * D),
                    *d_vsc2 = dalloc<uint16_t>((size_t) nKeys * H * D);
            k::kv_gather_turboquant_step(d_ki, d_vi, d_ident, d_ids, d_st, nKeys, s, ci, d_ksc2, d_vsc2, nullptr);
            ck(cudaDeviceSynchronize(), "unbiased sync");
            std::vector<uint16_t> h_ksc2((size_t) nKeys * H * D);
            ck(cudaMemcpy(h_ksc2.data(), d_ksc2, h_ksc2.size() * 2, cudaMemcpyDeviceToHost), "ksc2");
            for (int key = 0; key < nKeys; ++key)
                for (int h = 0; h < H; ++h) {
                    double est = 0.0, tru = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const float qv = qk[(size_t) key * D + d];
                        est += (double) qv * k::f32_from_f16(h_ksc2[((size_t) key * H + h) * D + d]);
                        tru += (double) qv * keys[((size_t) key * H + h) * D + d];
                    }
                    errs.push_back(est - tru);
                    true_dots.push_back(tru);
                }
            cudaFree(d_ki); cudaFree(d_vi); cudaFree(d_ksc2); cudaFree(d_vsc2); cudaFree(d_keys); cudaFree(d_qk);
            cudaFree(d_Si); cudaFree(d_st);
        }
        double mean = 0.0;
        for (double e : errs) mean += e;
        mean /= (double) errs.size();
        double var = 0.0;
        for (double e : errs) var += (e - mean) * (e - mean);
        const double std_err = std::sqrt(var / ((double) errs.size() - 1.0));
        const double bound = 5.0 * std_err / std::sqrt((double) errs.size()) + 1e-12;
        double true_sq = 0.0;
        for (double t : true_dots) true_sq += t * t;
        const double rel_bias = std::fabs(mean) / std::sqrt(true_sq / (double) true_dots.size());
        std::printf("       device-fold estimator: mean %+.3e, bound %.3e, rel bias %.3e%%\n", mean, bound,
                    100.0 * rel_bias);
        report(4, "unbiasedness through the device fold", std::fabs(mean) <= bound && rel_bias < 0.01, nullptr, 0.0,
               0.0);
    }

    // ---- [5/7] position/window independence and page-size invariance
    {
        // the same key at two positions must store the same bytes
        std::vector<float> X((size_t) H * D);
        for (auto& x : X) x = nd(rng);
        std::vector<float> Xrot(X);
        for (int h = 0; h < H; ++h) fwht256_host_reference(Xrot.data() + (size_t) h * D);
        std::vector<uint8_t> row_a((size_t) k_row), row_b((size_t) k_row);
        for (int pos : {3, 40}) {
            ck(cudaMemcpy(d_kcur, Xrot.data(), Xrot.size() * 4, cudaMemcpyHostToDevice), "X");
            ck(cudaMemcpy(d_vcur, Xrot.data(), Xrot.size() * 4, cudaMemcpyHostToDevice), "X v");
            int32_t st[k::kStepCount];
            k::qsa_step_fill(st, pos, s);
            ck(cudaMemcpy(d_step, st, sizeof st, cudaMemcpyHostToDevice), "st");
            ck(cudaMemset(d_k, 0, (size_t) cells * H * k_row), "clear k");
            k::kv_append_turboquant_step(d_k, d_v, d_table, d_step, d_kcur, d_vcur, s, consts, nullptr);
            ck(cudaDeviceSynchronize(), "pos sync");
            const long long row = ((long long) table[pos / P] * H) * P + pos % P;
            std::vector<uint8_t> got((size_t) k_row);
            ck(cudaMemcpy(got.data(), d_k + (size_t) row * k_row, (size_t) k_row, cudaMemcpyDeviceToHost), "row");
            (pos == 3 ? row_a : row_b) = got;
        }
        const bool pos_ok = row_a == row_b;

        // the same key gathered alone vs inside a wider window: identical values
        std::vector<int32_t> ids_w(cells);
        for (int i = 0; i < cells; ++i) ids_w[i] = (i == 0) ? 3 : (i % P);
        int32_t* d_ids_w = dalloc<int32_t>(cells);
        ck(cudaMemcpy(d_ids_w, ids_w.data(), cells * 4, cudaMemcpyHostToDevice), "ids_w");
        int32_t st1[k::kStepCount], stw[k::kStepCount];
        k::qsa_step_fill(st1, 3, s);
        st1[k::kStepWidth] = 1;
        k::qsa_step_fill(stw, 3, s);
        stw[k::kStepWidth] = cells;
        int32_t* d_st1 = dalloc<int32_t>(k::kStepCount);
        int32_t* d_stw = dalloc<int32_t>(k::kStepCount);
        ck(cudaMemcpy(d_st1, st1, sizeof st1, cudaMemcpyHostToDevice), "st1");
        ck(cudaMemcpy(d_stw, stw, sizeof stw, cudaMemcpyHostToDevice), "stw");
        uint16_t *d_ka = dalloc<uint16_t>((size_t) H * D), *d_va = dalloc<uint16_t>((size_t) H * D);
        uint16_t *d_kb2 = dalloc<uint16_t>((size_t) cells * H * D), *d_vb2 = dalloc<uint16_t>((size_t) cells * H * D);
        std::vector<int32_t> id_one = {3};
        int32_t* d_id_one = dalloc<int32_t>(1);
        ck(cudaMemcpy(d_id_one, id_one.data(), 4, cudaMemcpyHostToDevice), "id_one");
        k::kv_gather_turboquant_step(d_k, d_v, d_table, d_id_one, d_st1, 1, s, consts, d_ka, d_va, nullptr);
        k::kv_gather_turboquant_step(d_k, d_v, d_table, d_ids_w, d_stw, cells, s, consts, d_kb2, d_vb2, nullptr);
        ck(cudaDeviceSynchronize(), "window sync");
        std::vector<uint16_t> ha((size_t) H * D), hb((size_t) cells * H * D);
        ck(cudaMemcpy(ha.data(), d_ka, ha.size() * 2, cudaMemcpyDeviceToHost), "ha");
        ck(cudaMemcpy(hb.data(), d_kb2, hb.size() * 2, cudaMemcpyDeviceToHost), "hb");
        bool window_ok = true;
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d)
                if (ha[(size_t) h * D + d] != hb[(size_t) h * D + d]) window_ok = false;

        // page-size invariance: the same 1024 fixture cells under page_size 1, 4 and 512 (permuted tables;
        // 512 gives two blocks, so the permutation is real)
        auto gather_at = [&](int page_size, const std::vector<float>& fixture) {
            const int fc = (int) fixture.size() / (H * D);
            const int blocks = (fc + page_size - 1) / page_size;
            k::QsaShapes sc = s;
            sc.page_size = page_size;
            std::vector<int32_t> tb((size_t) blocks);
            for (int i = 0; i < blocks; ++i) tb[(size_t) i] = (i * 7 + 5) % blocks;
            int32_t* d_tb = dalloc<int32_t>(blocks);
            ck(cudaMemcpy(d_tb, tb.data(), blocks * 4, cudaMemcpyHostToDevice), "tb");
            const int total = blocks * page_size;
            std::vector<float> KV((size_t) total * H * D, 0.0f);
            for (int c = 0; c < fc; ++c)
                std::memcpy(&KV[(size_t) c * H * D], &fixture[(size_t) c * H * D], (size_t) H * D * 4);
            float* d_kk = dalloc<float>(KV.size());
            float* d_vv = dalloc<float>(KV.size());
            ck(cudaMemcpy(d_kk, KV.data(), KV.size() * 4, cudaMemcpyHostToDevice), "kk");
            ck(cudaMemcpy(d_vv, KV.data(), KV.size() * 4, cudaMemcpyHostToDevice), "vv");
            uint8_t* d_kk2 = dalloc<uint8_t>((size_t) total * H * k_row);
            uint8_t* d_vv2 = dalloc<uint8_t>((size_t) total * H * v_row);
            k::kv_append_turboquant(d_kk2, d_vv2, d_tb, 0, total, d_kk, d_vv, sc, consts, nullptr);
            std::vector<int32_t> idsv((size_t) fc);
            for (int i = 0; i < fc; ++i) idsv[(size_t) i] = i;
            int32_t* d_idsv = dalloc<int32_t>(fc);
            ck(cudaMemcpy(d_idsv, idsv.data(), idsv.size() * 4, cudaMemcpyHostToDevice), "idsv");
            int32_t stv[k::kStepCount];
            k::qsa_step_fill(stv, fc - 1, s);
            stv[k::kStepWidth] = fc;
            int32_t* d_stv = dalloc<int32_t>(k::kStepCount);
            ck(cudaMemcpy(d_stv, stv, sizeof stv, cudaMemcpyHostToDevice), "stv");
            uint16_t *d_ko = dalloc<uint16_t>((size_t) fc * H * D), *d_vo = dalloc<uint16_t>((size_t) fc * H * D);
            k::kv_gather_turboquant_step(d_kk2, d_vv2, d_tb, d_idsv, d_stv, fc, sc, consts, d_ko, d_vo, nullptr);
            ck(cudaDeviceSynchronize(), "page sync");
            std::vector<uint16_t> ko((size_t) fc * H * D), vo((size_t) fc * H * D);
            ck(cudaMemcpy(ko.data(), d_ko, ko.size() * 2, cudaMemcpyDeviceToHost), "ko");
            ck(cudaMemcpy(vo.data(), d_vo, vo.size() * 2, cudaMemcpyDeviceToHost), "vo");
            cudaFree(d_tb); cudaFree(d_kk); cudaFree(d_vv); cudaFree(d_kk2); cudaFree(d_vv2); cudaFree(d_idsv);
            cudaFree(d_stv); cudaFree(d_ko); cudaFree(d_vo);
            return std::pair<std::vector<uint16_t>, std::vector<uint16_t>>{std::move(ko), std::move(vo)};
        };
        std::vector<float> fixture((size_t) 1024 * H * D);
        for (auto& x : fixture) x = nd(rng);
        auto g1 = gather_at(1, fixture);
        auto g4 = gather_at(4, fixture);
        auto g512 = gather_at(512, fixture);
        bool page_ok = g1.first == g4.first && g4.first == g512.first && g1.second == g4.second &&
                       g4.second == g512.second;
        report(5, "position/window independence + page-size invariance (1/4/512)", pos_ok && window_ok && page_ok,
               nullptr, 0.0, 0.0);
    }

    // ---- [6/7] timing: us/call and achieved GB/s at cap 2048 (informational)
    {
        const int cap = 2048;
        const int t_pages = cap / P;
        std::vector<int32_t> ttable((size_t) t_pages);
        for (int i = 0; i < t_pages; ++i) ttable[(size_t) i] = (i * 7 + 5) % t_pages;
        int32_t* d_ttable = dalloc<int32_t>(t_pages);
        ck(cudaMemcpy(d_ttable, ttable.data(), ttable.size() * 4, cudaMemcpyHostToDevice), "ttable");
        uint8_t *d_kt = dalloc<uint8_t>((size_t) cap * H * k_row), *d_vt = dalloc<uint8_t>((size_t) cap * H * v_row);
        std::vector<int32_t> steps((size_t) cap * k::kStepCount);
        for (int c = 0; c < cap; ++c) k::qsa_step_fill(&steps[(size_t) c * k::kStepCount], c, s);
        int32_t* d_steps = dalloc<int32_t>(steps.size());
        ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "steps");
        std::vector<float> tK((size_t) cap * H * D), tV((size_t) cap * H * D);
        for (auto& x : tK) x = nd(rng) * 0.5f;
        for (auto& x : tV) x = nd(rng) * 0.5f;
        float* d_tK = dalloc<float>(tK.size());
        float* d_tV = dalloc<float>(tV.size());
        ck(cudaMemcpy(d_tK, tK.data(), tK.size() * 4, cudaMemcpyHostToDevice), "tK");
        ck(cudaMemcpy(d_tV, tV.data(), tV.size() * 4, cudaMemcpyHostToDevice), "tV");
        std::vector<int32_t> tids((size_t) cap);
        for (int i = 0; i < cap; ++i) tids[(size_t) i] = i;
        int32_t* d_tids = dalloc<int32_t>(cap);
        ck(cudaMemcpy(d_tids, tids.data(), cap * 4, cudaMemcpyHostToDevice), "tids");
        int32_t stg[k::kStepCount];
        k::qsa_step_fill(stg, cap - 1, s);
        stg[k::kStepWidth] = cap;
        int32_t* d_stg = dalloc<int32_t>(k::kStepCount);
        ck(cudaMemcpy(d_stg, stg, sizeof stg, cudaMemcpyHostToDevice), "stg");
        uint16_t *d_tksc = dalloc<uint16_t>((size_t) cap * H * D), *d_tvsc = dalloc<uint16_t>((size_t) cap * H * D);

        cudaEvent_t t0, t1;
        ck(cudaEventCreate(&t0), "event");
        ck(cudaEventCreate(&t1), "event");
        auto timeit = [&](const char* name, int calls, double bytes_per_call, auto op) {
            for (int i = 0; i < 3; ++i) op();
            ck(cudaDeviceSynchronize(), "warmup");
            ck(cudaEventRecord(t0, nullptr), "ev");
            for (int i = 0; i < calls; ++i) op();
            ck(cudaEventRecord(t1, nullptr), "ev");
            ck(cudaEventSynchronize(t1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
            const double us = 1000.0 * (double) ms / calls;
            const double gbs = (double) calls * bytes_per_call / ((double) ms * 1e-3) / 1e9;
            std::printf("       %-14s %8.1f us/call  %7.1f GB/s\n", name, us, gbs);
        };
        const double step_bytes = 2.0 * H * D * 4 + 2.0 * H * (double) (k_row + v_row);
        int step_i = 0;
        timeit("append step", 1000, step_bytes, [&] {
            k::kv_append_turboquant_step(d_kt, d_vt, d_ttable,
                                         d_steps + (size_t) (step_i++ % cap) * k::kStepCount, d_kcur, d_vcur, s,
                                         consts, nullptr);
        });
        const double batch_bytes = (double) cap * H * D * 4 * 2 + (double) cap * H * (k_row + v_row);
        timeit("append batch", 5, batch_bytes, [&] {
            k::kv_append_turboquant(d_kt, d_vt, d_ttable, 0, cap, d_tK, d_tV, s, consts, nullptr);
        });
        const double gather_bytes = (double) cap * H * (k_row + v_row) + (double) cap * H * D * 2 * 2;
        timeit("gather", 5, gather_bytes, [&] {
            k::kv_gather_turboquant_step(d_kt, d_vt, d_ttable, d_tids, d_stg, cap, s, consts, d_tksc, d_tvsc,
                                         nullptr);
        });
        std::printf("       (gather also streams the 256 KiB S matrix per block from L2)\n");
        ck(cudaEventDestroy(t0), "ev");
        ck(cudaEventDestroy(t1), "ev");
    }

    // ---- [7/7] growth across appends: two batch appends at different positions, then one gather that
    // spans both. The pool is 128 cells over a 32-page identity table (page_size 4): cells 0..63 come from
    // the fixture at pos0 0, cells 64..127 from fresh random rows at pos0 64. The pool bytes and the gathered
    // fold must both match the host references bitwise.
    {
        const int cap = 128, gpages = cap / P;
        std::vector<int32_t> gtab(gpages);
        for (int i = 0; i < gpages; ++i) gtab[i] = i;
        int32_t* d_gtab = dalloc<int32_t>(gpages);
        ck(cudaMemcpy(d_gtab, gtab.data(), gpages * 4, cudaMemcpyHostToDevice), "gtab");
        uint8_t *d_gk = dalloc<uint8_t>((size_t) cap * H * k_row), *d_gv = dalloc<uint8_t>((size_t) cap * H * v_row);
        // batch 1: the fixture's first 64 cells (already rotated, references rk/rv); batch 2: 64 fresh rows
        k::kv_append_turboquant(d_gk, d_gv, d_gtab, 0, 64, d_K, d_V, s, consts, nullptr);
        std::vector<float> K2((size_t) 64 * H * D), V2((size_t) 64 * H * D);
        for (auto& x : K2) x = nd(rng) * 0.5f;
        for (auto& x : V2) x = nd(rng) * 0.5f;
        std::vector<float> K2rot(K2), V2rot(V2);
        for (int c = 0; c < 64 * H; ++c) {
            fwht256_host_reference(K2rot.data() + (size_t) c * D);
            fwht256_host_reference(V2rot.data() + (size_t) c * D);
        }
        float *d_K2 = dalloc<float>(K2rot.size()), *d_V2 = dalloc<float>(V2rot.size());
        ck(cudaMemcpy(d_K2, K2rot.data(), K2rot.size() * 4, cudaMemcpyHostToDevice), "K2");
        ck(cudaMemcpy(d_V2, V2rot.data(), V2rot.size() * 4, cudaMemcpyHostToDevice), "V2");
        k::kv_append_turboquant(d_gk, d_gv, d_gtab, 64, 64, d_K2, d_V2, s, consts, nullptr);
        ck(cudaDeviceSynchronize(), "growth sync");
        // the host references for all 128 cells
        std::vector<std::vector<uint8_t>> rk2((size_t) cap * H), rv2((size_t) cap * H);
        for (int c = 0; c < cap; ++c)
            for (int h = 0; h < H; ++h) {
                const std::vector<float>& src = c < 64 ? Krot : K2rot;
                const std::vector<float>& srcv = c < 64 ? Vrot : V2rot;
                const size_t b = c < 64 ? (size_t) c : (size_t) (c - 64);
                quantize_tq_key_host(&src[(b * H + h) * D], S_host.data(), centroids.data(), boundaries.data(),
                                     k_bits, D, rk2[(size_t) c * H + h]);
                quantize_tq_value_host(&srcv[(b * H + h) * D], v_bits, D, rv2[(size_t) c * H + h]);
            }
        // the pool bytes, then one gather spanning both appends
        int grow_bad = 0;
        {
            std::vector<uint8_t> hk((size_t) cap * H * k_row), hv((size_t) cap * H * v_row);
            ck(cudaMemcpy(hk.data(), d_gk, hk.size(), cudaMemcpyDeviceToHost), "grow k");
            ck(cudaMemcpy(hv.data(), d_gv, hv.size(), cudaMemcpyDeviceToHost), "grow v");
            for (int c = 0; c < cap; ++c)
                for (int h = 0; h < H; ++h) {
                    const long long row = ((long long) (c / P) * H + h) * P + c % P;
                    if (std::memcmp(hk.data() + (size_t) row * k_row, rk2[(size_t) c * H + h].data(),
                                    (size_t) k_row) != 0)
                        ++grow_bad;
                    if (std::memcmp(hv.data() + (size_t) row * v_row, rv2[(size_t) c * H + h].data(),
                                    (size_t) v_row) != 0)
                        ++grow_bad;
                }
        }
        std::vector<int32_t> gids(cap);
        for (int i = 0; i < cap; ++i) gids[i] = i;
        int32_t* d_gids = dalloc<int32_t>(cap);
        ck(cudaMemcpy(d_gids, gids.data(), cap * 4, cudaMemcpyHostToDevice), "gids");
        int32_t gst[k::kStepCount];
        k::qsa_step_fill(gst, cap - 1, s);
        gst[k::kStepWidth] = cap;
        int32_t* d_gst = dalloc<int32_t>(k::kStepCount);
        ck(cudaMemcpy(d_gst, gst, sizeof gst, cudaMemcpyHostToDevice), "gst");
        uint16_t *d_gksc = dalloc<uint16_t>((size_t) cap * H * D), *d_gvsc = dalloc<uint16_t>((size_t) cap * H * D);
        k::kv_gather_turboquant_step(d_gk, d_gv, d_gtab, d_gids, d_gst, cap, s, consts, d_gksc, d_gvsc, nullptr);
        ck(cudaDeviceSynchronize(), "growth gather sync");
        {
            std::vector<uint16_t> h_ksc((size_t) cap * H * D), h_vsc((size_t) cap * H * D);
            ck(cudaMemcpy(h_ksc.data(), d_gksc, h_ksc.size() * 2, cudaMemcpyDeviceToHost), "gksc");
            ck(cudaMemcpy(h_vsc.data(), d_gvsc, h_vsc.size() * 2, cudaMemcpyDeviceToHost), "gvsc");
            for (int c = 0; c < cap; ++c)
                for (int h = 0; h < H; ++h) {
                    const auto& kr = rk2[(size_t) c * H + h];
                    const auto& vr = rv2[(size_t) c * H + h];
                    const uint16_t* knorm = reinterpret_cast<const uint16_t*>(kr.data() + code_bytes + D / 8);
                    const float norm = k::f32_from_f16(knorm[0]), res_norm = k::f32_from_f16(knorm[1]);
                    const float qjl = qjl_scale * res_norm;
                    std::vector<float> signs((size_t) D);
                    for (int d = 0; d < D; ++d) signs[(size_t) d] = k::tq_sign_at(kr.data() + code_bytes, d);
                    for (int d = 0; d < D; ++d) {
                        float corr = 0.0f;
                        for (int j = 0; j < D; ++j)
                            corr = std::fma(S_host[(size_t) j * D + d], signs[(size_t) j], corr);
                        const int code = k::tq_code_at_bits(kr.data(), d, k_bits);
                        const float want = k::f16_from_f32(norm * centroids[(size_t) code] + qjl * corr);
                        if (h_ksc[((size_t) c * H + h) * D + d] != want) ++grow_bad;
                        const int g = d / 32, e = d % 32;
                        const uint8_t* grp = vr.data() + (size_t) g * v_gbytes;
                        uint16_t db, mb;
                        std::memcpy(&db, grp, 2);
                        std::memcpy(&mb, grp + 2, 2);
                        const int qcode = k::tq_code_at_bits(grp + 4, e, v_bits);
                        const float vval = k::f32_from_f16(db) * (float) qcode + k::f32_from_f16(mb);
                        if (h_vsc[((size_t) c * H + h) * D + d] != k::f16_from_f32(vval)) ++grow_bad;
                    }
                }
        }
        report(7, "growth across appends: 2 batch appends + 1 gather over 128 cells", grow_bad == 0,
               " (%.0f bad)", (double) grow_bad, 0.0);
        cudaFree(d_gtab); cudaFree(d_gk); cudaFree(d_gv); cudaFree(d_K2); cudaFree(d_V2);
        cudaFree(d_gids); cudaFree(d_gst); cudaFree(d_gksc); cudaFree(d_gvsc);
    }

    return g_fail == before;
}

int main(int argc, char** argv) {
    std::printf("=== Running kv_turboquant_parity test ===\n");
    // The widths to run: the default set covers every selectable width in both K and V; --all runs every
    // combination; --k N --v M runs the one combination (unset sides keep their defaults).
    int k_only = 0, v_only = 0;
    bool all = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--all")) all = true;
        else if (!std::strcmp(argv[i], "--k") && i + 1 < argc) k_only = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--v") && i + 1 < argc) v_only = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: kv_turboquant_parity [--all] [--k 1|2|3|4|8] [--v 1|2|3|4|8]\n");
            return 2;
        }
    }
    const auto valid = [](int b) { return b == 1 || b == 2 || b == 3 || b == 4 || b == 8; };
    if ((k_only && !valid(k_only)) || (v_only && !valid(v_only))) {
        std::fprintf(stderr, "widths must be 1, 2, 3, 4 or 8\n");
        return 2;
    }
    std::vector<std::pair<int, int>> combos;
    if (k_only || v_only)
        combos.push_back({k_only ? k_only : k::TQ_K_BITS, v_only ? v_only : k::TQ_V_BITS});
    else if (all) {
        for (int kb : {1, 2, 3, 4, 8})
            for (int vb : {1, 2, 3, 4, 8}) combos.push_back({kb, vb});
    } else
        combos = {{2, 4}, {1, 1}, {3, 8}, {8, 3}, {4, 2}};
    int runs_bad = 0;
    for (const auto& [kb, vb] : combos)
        if (!run_parity(kb, vb)) ++runs_bad;
    if (runs_bad)
        std::printf("kv_turboquant_parity: FAIL (%d of %zu width runs failed)\n", runs_bad, combos.size());
    else
        std::printf("kv_turboquant_parity: PASS (%zu width runs)\n", combos.size());
    return runs_bad != 0;
}