// include/basalt/kernels/kv_turboquant.cuh - the TurboQuant block layout and its pack/unpack rules, shared by the
// model caches and their tests.
//
// K (one row per cell x head, `head_dim` values): the unit-normalized rotated key's coordinates are quantized
// with a fixed 2-bit Lloyd-Max codebook for the sphere-coordinate marginal (the PolarQuant design: rotate first,
// then the standard quantizer with most of the bits - no per-block scale is stored), and the residual keeps a
// 1-bit QJL correction (one sign bit per coordinate against a fixed projection, which makes the attention score
// an unbiased estimate of the true score). Row: 2-bit codes (4 per byte, LSB first), sign bits (8 per byte, bit
// j is coordinate j), fp16 norm, fp16 residual norm. head_dim 256: 64 + 32 + 2 + 2 = 100 B.
// V (one group per 32 rotated values): asymmetric 4-bit quantization: fp16 d and m, 16 bytes of codes (2 per
// byte, low nibble first). head_dim 256: 8 groups x 20 B = 160 B.
// A cell of both KV heads: 520 B, against 2,048 fp16, 1,056 INT8, 928 K8V5 and 816 K8V4.
#pragma once

#include "basalt/kernels/f16_bits.hpp"

#include <cstdint>

namespace basalt::kernels {

inline constexpr int TQ_BLOCK = 32;  ///< values per V group
inline constexpr int TQ_K_BITS = 2;  ///< MSE bits per K coordinate (plus the 1 QJL bit)
inline constexpr int TQ_V_BITS = 4;  ///< codes per V value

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

/// Bytes of one K row (codes + signs + the two norms) at `values` coordinates.
TQ_HD constexpr uint64_t tq_key_bytes(uint64_t values) { return values / 4 + values / 8 + 4; }
/// Bytes of one head's V (groups of TQ_BLOCK values, 20 B each).
TQ_HD constexpr uint64_t tq_value_bytes(uint64_t values) { return values / TQ_BLOCK * sizeof(tq_v_group); }
static_assert(tq_key_bytes(256) == sizeof(tq_key_row), "key bytes must match tq_key_row");
static_assert(tq_value_bytes(256) == 8 * sizeof(tq_v_group), "value bytes must match 8 V groups");

/// The 2-bit code of coordinate `d`: codes pack 4 per byte, LSB first.
TQ_HD constexpr int tq_code_at(const uint8_t* idx, int d) { return (idx[d / 4] >> (2 * (d % 4))) & 3; }
/// Writes coordinate `d`'s code, keeping its byte's other codes (read-modify-write; one code per writer).
TQ_HD inline void tq_set_code(uint8_t* idx, int d, int code) {
    const uint8_t shift = (uint8_t) (2 * (d % 4));
    idx[d / 4] = (uint8_t) ((idx[d / 4] & (uint8_t) ~(3u << shift)) | ((uint8_t) (code & 3) << shift));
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

#if defined(__CUDACC__)

/// The Lloyd-Max code of one coordinate: the index of the first boundary above `u`, else the top code.
__device__ __forceinline__ int tq_code_of(float u, const float* boundaries) {
    return (u < boundaries[0]) ? 0 : (u < boundaries[1]) ? 1 : (u < boundaries[2]) ? 2 : 3;
}
/// The centroid a code reconstructs to.
__device__ __forceinline__ float tq_centroid_of(int code, const float* centroids) { return centroids[code]; }

/// One 32-value V group in one warp (lane = element): m = fp16(min), d = fp16((max - min) / 15),
/// q = rn((x - m) / d) in [0, 15], quantizing against the STORED fp16 d and m as kv_k8v5.cuh does. The even
/// lane 2j returns the byte of codes j: its own code in the low nibble, lane 2j+1's in the high. Lane 0 stores
/// d and m; even lanes store their byte.
__device__ __forceinline__ uint8_t tq_v4_lane(float x, uint16_t& d, uint16_t& m) {
    float mn = x, mx = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    const uint16_t db = f16_from_f32((mx - mn) / 15.0f);
    const uint16_t mb = f16_from_f32(mn);
    const float df = f32_from_f16(db), mf = f32_from_f16(mb);
    int q = 0;
    if (df > 0.0f) {
        q = __float2int_rn((x - mf) / df);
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
#endif  // __CUDACC__

#undef TQ_HD

}  // namespace basalt::kernels