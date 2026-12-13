// include/basalt/kernels/kv_turboquant.cuh - the TurboQuant block layout and its pack/unpack rules, shared by the
// model caches and their tests.
//
// K (one row per cell x head, `head_dim` values): the unit-normalized rotated key's coordinates are quantized
// with a Lloyd-Max codebook for the sphere-coordinate marginal (the PolarQuant design: rotate first, then the
// standard quantizer with most of the bits - no per-block scale is stored), and the residual keeps a 1-bit QJL
// correction (one sign bit per coordinate against a fixed projection, which makes the attention score an
// unbiased estimate of the true score). The codebook width is selectable (--tq-k-bits, default 2): the codes
// are a bit array, k bits per coordinate, LSB first within each byte (k=2: 4 per byte; k=3: 8 codes per
// 3-byte group; k=4: 2 per byte, low nibble first), then the sign bits (8 per byte, bit j is coordinate j),
// the fp16 norm and the fp16 residual norm. head_dim 256, k=2: 64 + 32 + 2 + 2 = 100 B.
// V (one group per 32 rotated values): asymmetric quantization, selectable width (--tq-v-bits, default 4):
// fp16 d and m plus the codes - 4 bits: 16 bytes of codes (2 per byte, low nibble first); 8 bits: 32 bytes
// (one code per value, 255 levels). head_dim 256: 8 groups, 160 B (v=4) or 288 B (v=8).
// A cell of both KV heads at head_dim 256: 520 B at the defaults (k=2, v=4), against 2,048 fp16, 1,056
// INT8, 928 K8V5 and 816 K8V4; every supported combination stays under INT8.
#pragma once

#include "basalt/kernels/f16_bits.hpp"

#include <cstdint>

namespace basalt::kernels {

inline constexpr int TQ_BLOCK = 32;  ///< values per V group
inline constexpr int TQ_K_BITS = 2;  ///< the default K width (--tq-k-bits selects it; plus the 1 QJL bit)
inline constexpr int TQ_V_BITS = 4;  ///< the default V width (--tq-v-bits selects it)
inline constexpr int kTqMaxKBits = 8;                 ///< the widest selectable K width
inline constexpr int kTqMaxCentroids = 1 << kTqMaxKBits;  ///< the consts arrays are sized for it (256)
inline constexpr float kTqQjlScaleNum = 1.2533141373155003f;  ///< sqrt(pi / 2), the QJL estimator's numerator

#if defined(__CUDACC__)
#define TQ_HD __host__ __device__
#else
#define TQ_HD
#endif

#pragma pack(push, 1)
/// One K row at head_dim 256 - the overlay the generic byte offsets below agree with.
struct tq_key_row {
    uint8_t idx[64];    ///< 2-bit Lloyd-Max codes, 4 per byte, LSB first
    uint8_t signs[32];  ///< QJL signs, 8 per byte, bit j is coordinate j
    uint16_t norm;      ///< fp16 ||k'||: the rotated key's L2 norm
    uint16_t res_norm;  ///< fp16 ||k' - khat'||: the residual's L2 norm
};
/// One V group: asymmetric 4-bit quantization of 32 rotated values, as kv_k8v5.cuh's Q5_1 block but with 15
/// levels packed two per byte (no fifth-bit plane: 4 bits need none).
struct tq_v_group {
    uint16_t d;        ///< fp16 (max - min) / 15
    uint16_t m;        ///< fp16 min
    uint8_t codes[16]; ///< 4-bit codes, 2 per byte, low nibble first
};
#pragma pack(pop)

static_assert(sizeof(tq_key_row) == 100, "tq_key_row must be 100 bytes at head_dim 256");
static_assert(sizeof(tq_v_group) == 20, "tq_v_group must be 20 bytes");

/// Bytes of one K row's code region at `values` coordinates and `k_bits` bits each (values % 32 == 0).
TQ_HD constexpr uint64_t tq_code_bytes(uint64_t values, int k_bits) { return values * (uint64_t) k_bits / 8; }
/// Bytes of one K row (codes + signs + the two norms) at `values` coordinates, `k_bits` per coordinate.
TQ_HD constexpr uint64_t tq_key_bytes(uint64_t values, int k_bits) {
    return tq_code_bytes(values, k_bits) + values / 8 + 4;
}
/// Bytes of one K row at the default width.
TQ_HD constexpr uint64_t tq_key_bytes(uint64_t values) { return tq_key_bytes(values, TQ_K_BITS); }
/// Bytes of one V group at `v_bits` per value: the fp16 d/m header (4 B) plus the packed codes (4*v_bits B).
TQ_HD constexpr uint64_t tq_v_group_bytes(int v_bits) { return 4 + 4 * (uint64_t) v_bits; }
/// Bytes of one head's V (groups of TQ_BLOCK values) at `v_bits` per value.
TQ_HD constexpr uint64_t tq_value_bytes(uint64_t values, int v_bits) {
    return values / TQ_BLOCK * tq_v_group_bytes(v_bits);
}
/// Bytes of one head's V at the default width.
TQ_HD constexpr uint64_t tq_value_bytes(uint64_t values) { return tq_value_bytes(values, TQ_V_BITS); }
static_assert(tq_key_bytes(256) == sizeof(tq_key_row), "key bytes must match tq_key_row");
static_assert(tq_value_bytes(256) == 8 * sizeof(tq_v_group), "value bytes must match 8 V groups");
static_assert(tq_v_group_bytes(1) == 8 && tq_v_group_bytes(2) == 12 && tq_v_group_bytes(3) == 16 &&
                  tq_v_group_bytes(4) == sizeof(tq_v_group) && tq_v_group_bytes(8) == 36,
              "V group bytes per width");

/// The 2-bit code of coordinate `d`: codes pack 4 per byte, LSB first.
TQ_HD constexpr int tq_code_at(const uint8_t* idx, int d) { return (idx[d / 4] >> (2 * (d % 4))) & 3; }
/// Writes coordinate `d`'s code, keeping its byte's other codes (read-modify-write; one code per writer).
TQ_HD inline void tq_set_code(uint8_t* idx, int d, int code) {
    const uint8_t shift = (uint8_t) (2 * (d % 4));
    idx[d / 4] = (uint8_t) ((idx[d / 4] & (uint8_t) ~(3u << shift)) | ((uint8_t) (code & 3) << shift));
}
/// The `k_bits`-bit code of coordinate `d`: the code region is a bit array, k bits per coordinate, LSB
/// first within each byte. k=1: bit j is coordinate j; k=2: tq_code_at's layout; k=3: 8 codes per 3-byte
/// group; k=4: 2 per byte, low nibble first; k=8: one byte per coordinate. Used for both the K codes and
/// the V group codes (each V group's code region starts at its byte 4).
TQ_HD constexpr int tq_code_at_bits(const uint8_t* idx, int d, int k_bits) {
    if (k_bits == 1) return (idx[d / 8] >> (d % 8)) & 1;
    if (k_bits == 2) return (idx[d / 4] >> (2 * (d % 4))) & 3;
    if (k_bits == 3) {
        const uint32_t word = (uint32_t) idx[3 * (d / 8)] | ((uint32_t) idx[3 * (d / 8) + 1] << 8) |
                              ((uint32_t) idx[3 * (d / 8) + 2] << 16);
        return (int) ((word >> (3 * (d % 8))) & 7u);
    }
    if (k_bits == 8) return idx[d];
    return (idx[d / 2] >> (4 * (d % 2))) & 15;  // k_bits == 4: 2 codes per byte, low nibble first
}
/// Writes coordinate `d`'s `k_bits`-bit code, keeping its neighbours (read-modify-write; one code per
/// writer). Mirrors tq_code_at_bits; the k=2 case is tq_set_code.
TQ_HD inline void tq_set_code_bits(uint8_t* idx, int d, int code, int k_bits) {
    if (k_bits == 1) {
        const uint8_t bit = (uint8_t) (1u << (d % 8));
        idx[d / 8] = (uint8_t) ((idx[d / 8] & (uint8_t) ~bit) | ((uint8_t) (code & 1) << (d % 8)));
    } else if (k_bits == 2) {
        tq_set_code(idx, d, code);
    } else if (k_bits == 3) {
        const int g = d / 8, off = 3 * (d % 8);
        uint32_t word = (uint32_t) idx[3 * g] | ((uint32_t) idx[3 * g + 1] << 8) |
                        ((uint32_t) idx[3 * g + 2] << 16);
        word = (word & ~(7u << off)) | ((uint32_t) (code & 7) << off);
        idx[3 * g] = (uint8_t) (word & 0xff);
        idx[3 * g + 1] = (uint8_t) ((word >> 8) & 0xff);
        idx[3 * g + 2] = (uint8_t) ((word >> 16) & 0xff);
    } else if (k_bits == 8) {
        idx[d] = (uint8_t) code;
    } else {
        const uint8_t shift = (uint8_t) (4 * (d % 2));
        idx[d / 2] = (uint8_t) ((idx[d / 2] & (uint8_t) ~(15u << shift)) | ((uint8_t) (code & 15) << shift));
    }
}
/// The QJL sign (+1 or -1) of coordinate `d`: signs pack 8 per byte, bit j is coordinate j.
TQ_HD constexpr float tq_sign_at(const uint8_t* signs, int d) {
    return ((signs[d / 8] >> (d % 8)) & 1u) ? 1.0f : -1.0f;
}
/// Writes coordinate `d`'s sign bit, keeping its byte's other bits (read-modify-write; one bit per writer).
TQ_HD inline void tq_set_sign(uint8_t* signs, int d, bool positive) {
    const uint8_t bit = (uint8_t) (1u << (d % 8));
    signs[d / 8] = (uint8_t) ((signs[d / 8] & (uint8_t) ~bit) | (positive ? bit : 0));
}

/// The per-layer TurboQuant constants. `S` is device-resident (head_dim x head_dim, row-major); the rest are
/// passed by value - all constant across tokens, so a captured graph bakes nothing per-token. The codebook
/// arrays are sized for the widest selectable width (kTqMaxKBits = 8 -> 256 centroids); only the first
/// 2^k_bits entries are read at the layer's width `k_bits`.
struct TqLayerConsts {
    const float* S = nullptr;            ///< [head_dim * head_dim] QJL projection, i.i.d. N(0, 1)
    float centroids[kTqMaxCentroids] = {};       ///< 2^k_bits Lloyd-Max centroids, ascending
    float boundaries[kTqMaxCentroids - 1] = {};  ///< 2^k_bits - 1 ascending code boundaries
    float qjl_scale = 0.0f;              ///< sqrt(pi / 2) / head_dim: the QJL estimator's scale
    int k_bits = TQ_K_BITS;              ///< the K codebook's width: 2^k_bits centroids
    int v_bits = TQ_V_BITS;              ///< the V width: 2^v_bits levels per group
};

/// The QJL estimator's scale for `head_dim`: sqrt(pi / 2) / head_dim.
TQ_HD inline float tq_qjl_scale(int64_t head_dim) { return kTqQjlScaleNum / (float) head_dim; }

#if defined(__CUDACC__)

/// The largest head_dim the staged shared arrays are sized for.
inline constexpr int kTqMaxHeadDim = 512;

/// The warp-wide sum through xor shuffles; every lane ends with the total. The explicit add keeps the
/// reduction's bits identical in a file compiled with fast math as in one compiled without.
__device__ __forceinline__ float tq_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/// The warp computes the rows `warp, warp + warps, ...` of S*v (S row-major d x d): lane l accumulates the
/// columns l, l+32, ..., the warp reduction combines them, lane 0 stores each row's value to `out`. Shared by
/// the append kernels' residual sketches and decode attention's per-query QJL sketch.
__device__ __forceinline__ void tq_s_matvec_warp(const float* __restrict__ S, const float* __restrict__ v,
                                                 float* __restrict__ out, int d, int warp, int warps, int lane) {
    for (int row = warp; row < d; row += warps) {
        const float* srow = S + (long long) row * d;
        float acc = 0.0f;
        for (int j = lane; j < d; j += 32) acc = fmaf(__ldg(srow + j), v[j], acc);
        acc = tq_warp_sum(acc);
        if (lane == 0) out[row] = acc;
    }
}

/// The Lloyd-Max code of one coordinate: the index of the first boundary above `u`, else the top code.
/// The 2-bit default: the comparison chain, unrolled (bit-identical to the historical path).
__device__ __forceinline__ int tq_code_of(float u, const float* boundaries) {
    return (u < boundaries[0]) ? 0 : (u < boundaries[1]) ? 1 : (u < boundaries[2]) ? 2 : 3;
}
/// The code at an arbitrary width: binary search over `n_boundaries` ascending boundaries (the first
/// boundary above `u`, else n_boundaries). Same result as the chain at k=2, O(log n) at k=8.
__device__ __forceinline__ int tq_code_of(float u, const float* boundaries, int n_boundaries) {
    int lo = 0, hi = n_boundaries;  // first index with u < boundaries[idx], or n_boundaries
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (u < boundaries[mid]) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}
/// The centroid a code reconstructs to.
__device__ __forceinline__ float tq_centroid_of(int code, const float* centroids) { return centroids[code]; }

/// One 32-value V group in one warp (lane = element): m = fp16(min), d = fp16((max - min) / 15),
/// q = rn((x - m) / d) in [0, 15], quantizing against the STORED fp16 d and m as kv_k8v5.cuh does. The even
/// lane 2j returns the byte of codes j: its own code in the low nibble, lane 2j+1's in the high. Lane 0 stores
/// d and m. The explicit sub and div keep the packed bits identical under fast math.
__device__ __forceinline__ uint8_t tq_v4_lane(float x, uint16_t& d, uint16_t& m) {
    float mn = x, mx = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    const uint16_t db = f16_from_f32(__fdiv_rn(__fsub_rn(mx, mn), 15.0f));
    const uint16_t mb = f16_from_f32(mn);
    const float df = f32_from_f16(db), mf = f32_from_f16(mb);
    int q = 0;
    if (df > 0.0f) {
        q = __float2int_rn(__fdiv_rn(__fsub_rn(x, mf), df));
        q = q < 0 ? 0 : (q > 15 ? 15 : q);
    }
    const int qn = __shfl_down_sync(0xffffffffu, q, 1);
    d = db;
    m = mb;
    return (uint8_t) ((q & 15) | ((qn & 15) << 4));
}
/// Element e (0..31) of a V group. The explicit IEEE ops (no contraction) let a host reference dequantize
/// bit for bit, as kv_k8v5's gather comparison does.
__device__ __forceinline__ float tq_v4_value(const tq_v_group& g, int e) {
    const int code = (g.codes[e / 2] >> (4 * (e % 2))) & 15;
    return __fadd_rn(__fmul_rn(f32_from_f16(g.d), (float) code), f32_from_f16(g.m));
}
/// One lane's code at an arbitrary V width (v_bits != 4): the warp reduces to (min, max), d = fp16((max -
/// min) / (levels - 1)), m = fp16(min), q = clamp(rn((x - m) / d), 0, levels - 1), quantizing against the
/// STORED fp16 d and m. Returns q; d and m are warp-uniform (lane 0 stores them). levels = 2^v_bits. The
/// explicit sub and div keep the packed bits identical under fast math.
__device__ __forceinline__ int tq_v_q_lane(float x, int levels, uint16_t& d, uint16_t& m) {
    float mn = x, mx = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    const uint16_t db = f16_from_f32(__fdiv_rn(__fsub_rn(mx, mn), (float) (levels - 1)));
    const uint16_t mb = f16_from_f32(mn);
    const float df = f32_from_f16(db), mf = f32_from_f16(mb);
    int q = 0;
    if (df > 0.0f) {
        q = __float2int_rn(__fdiv_rn(__fsub_rn(x, mf), df));
        q = q < 0 ? 0 : (q > levels - 1 ? levels - 1 : q);
    }
    d = db;
    m = mb;
    return q;
}
/// Element e (0..31) of a V group at an arbitrary width: the group's code region starts at its byte 4 and
/// packs v_bits per value (tq_code_at_bits' layout); d and m are the fp16 pair at bytes 0-3. The explicit
/// IEEE ops let a host reference dequantize bit for bit.
__device__ __forceinline__ float tq_v_value_at(const uint8_t* grp, int e, int v_bits) {
    const int code = tq_code_at_bits(grp + 4, e, v_bits);
    const uint16_t db = (uint16_t) ((uint16_t) grp[0] | ((uint16_t) grp[1] << 8));
    const uint16_t mb = (uint16_t) ((uint16_t) grp[2] | ((uint16_t) grp[3] << 8));
    return __fadd_rn(__fmul_rn(f32_from_f16(db), (float) code), f32_from_f16(mb));
}

/// The K stage: one block quantizes one (token, head) rotated key row - norm, 2-bit codes, residual, the QJL
/// signs of S*r, and the packed row (codes, signs, the two fp16 norms). `krow` may be shared or global; every
/// thread of the block must participate (the internal barriers are block-wide, and blockDim 256 keeps the
/// reduction's 8 warp partials in range). The explicit div, sqrt and the fmul/fsub keep the packed bits
/// identical in a fast-math file as in a strict one.
__device__ __forceinline__ void tq_quant_key_stage(const float* __restrict__ krow, uint8_t* __restrict__ row_out,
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
        for (int w = 0; w < nwarps; ++w) s = __fadd_rn(s, red[w]);
        bcast[0] = __fsqrt_rn(s);
    }
    __syncthreads();
    const float norm = bcast[0];

    for (int j = tid; j < head_dim; j += nthreads) {
        const float x = krow[j];
        const int code = (consts.k_bits == 2)
                             ? tq_code_of(__fdiv_rn(x, norm), consts.boundaries)
                             : tq_code_of(__fdiv_rn(x, norm), consts.boundaries, (1 << consts.k_bits) - 1);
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
        for (int w = 0; w < nwarps; ++w) s = __fadd_rn(s, red[w]);
        bcast[1] = __fsqrt_rn(s);
    }
    __syncthreads();
    const float res_norm = bcast[1];

    tq_s_matvec_warp(consts.S, r_sh, sv_sh, head_dim, warp, nwarps, lane);
    __syncthreads();

    const int code_bytes = head_dim * consts.k_bits / 8;
    switch (consts.k_bits) {
        case 1:  // bit plane: bit j of byte b is coordinate 8b + j
            for (int b = tid; b < head_dim / 8; b += nthreads) {
                uint8_t byte = 0;
                for (int i = 0; i < 8; ++i) byte |= (uint8_t) ((codes_sh[8 * b + i] & 1) << i);
                row_out[b] = byte;
            }
            break;
        case 2:  // 4 codes per byte, LSB first
            for (int b = tid; b < head_dim / 4; b += nthreads) {
                row_out[b] = (uint8_t) ((codes_sh[4 * b] & 3) | ((codes_sh[4 * b + 1] & 3) << 2) |
                                        ((codes_sh[4 * b + 2] & 3) << 4) | ((codes_sh[4 * b + 3] & 3) << 6));
            }
            break;
        case 3:  // 8 codes per 3-byte group, code i at bit 3i of the group's 24-bit word
            for (int g = tid; g < head_dim / 8; g += nthreads) {
                uint32_t word = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) word |= (uint32_t) (codes_sh[8 * g + i] & 7) << (3 * i);
                uint8_t* p3 = row_out + 3 * g;
                p3[0] = (uint8_t) (word & 0xff);
                p3[1] = (uint8_t) ((word >> 8) & 0xff);
                p3[2] = (uint8_t) ((word >> 16) & 0xff);
            }
            break;
        case 8:  // one byte per coordinate
            for (int d = tid; d < head_dim; d += nthreads) row_out[d] = (uint8_t) codes_sh[d];
            break;
        default:  // 4: 2 codes per byte, low nibble first
            for (int b = tid; b < head_dim / 2; b += nthreads) {
                row_out[b] = (uint8_t) ((codes_sh[2 * b] & 15) | ((codes_sh[2 * b + 1] & 15) << 4));
            }
            break;
    }
    for (int b = tid; b < head_dim / 8; b += nthreads) {
        uint32_t byte = 0;
        for (int i = 0; i < 8; ++i) byte |= (uint32_t) (sv_sh[8 * b + i] >= 0.0f ? 1 : 0) << i;
        row_out[code_bytes + b] = (uint8_t) byte;
    }
    if (tid == 0) {
        uint16_t* norms = reinterpret_cast<uint16_t*>(row_out + (uint64_t) (code_bytes + head_dim / 8));
        norms[0] = f16_from_f32(norm);
        norms[1] = f16_from_f32(res_norm);
    }
}

/// The V stage: one warp per 32-value group. v_bits=4 keeps the historical path (tq_v4_lane, 2 codes per
/// byte) bit-identical; v_bits=8 writes one code byte per lane; v_bits in {1,2,3} warp-computes each lane's
/// code, stages it in shared memory, and packs the group's 4 + 4*v_bits bytes. The group's d and m go down
/// as one fp32-width store from lane 0.
__device__ __forceinline__ void tq_quant_value_stage(const float* __restrict__ vrow, uint8_t* __restrict__ row_out,
                                                     int head_dim, int v_bits = TQ_V_BITS) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    if (v_bits == 4) {
        for (int g = warp; g * TQ_BLOCK < head_dim; g += nwarps) {
            uint16_t d, m;
            const uint8_t byte = tq_v4_lane(vrow[g * TQ_BLOCK + lane], d, m);
            uint8_t* grp = row_out + (uint64_t) g * sizeof(tq_v_group);
            if (lane == 0) reinterpret_cast<uint32_t*>(grp)[0] = (uint32_t) d | ((uint32_t) m << 16);
            if ((lane & 1) == 0) grp[4 + lane / 2] = byte;
        }
        return;
    }
    if (v_bits == 8) {
        for (int g = warp; g * TQ_BLOCK < head_dim; g += nwarps) {
            uint16_t d, m;
            const int q = tq_v_q_lane(vrow[g * TQ_BLOCK + lane], 256, d, m);
            uint8_t* grp = row_out + (uint64_t) g * tq_v_group_bytes(8);
            if (lane == 0) reinterpret_cast<uint32_t*>(grp)[0] = (uint32_t) d | ((uint32_t) m << 16);
            grp[4 + lane] = (uint8_t) q;
        }
        return;
    }
    // v_bits in {1, 2, 3}: stage the warp's 32 codes, then lane 0 packs the group's 4 * v_bits code bytes.
    __shared__ int q_sh[8 * TQ_BLOCK];
    for (int g = warp; g * TQ_BLOCK < head_dim; g += nwarps) {
        uint16_t d, m;
        q_sh[warp * TQ_BLOCK + lane] = tq_v_q_lane(vrow[g * TQ_BLOCK + lane], 1 << v_bits, d, m);
        __syncwarp();
        if (lane == 0) {
            uint8_t* grp = row_out + (uint64_t) g * tq_v_group_bytes(v_bits);
            reinterpret_cast<uint32_t*>(grp)[0] = (uint32_t) d | ((uint32_t) m << 16);
            uint8_t* codes = grp + 4;
            for (int b = 0; b < 4 * v_bits; ++b) codes[b] = 0;
            for (int e = 0; e < TQ_BLOCK; ++e) tq_set_code_bits(codes, e, q_sh[warp * TQ_BLOCK + e], v_bits);
        }
        __syncwarp();
    }
}
#endif  // __CUDACC__

#undef TQ_HD

}  // namespace basalt::kernels