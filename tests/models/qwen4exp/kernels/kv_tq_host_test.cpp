// tests/models/qwen4exp/kernels/kv_tq_host_test.cpp - the TurboQuant host-side contracts: every guard that
// refuses bad input ends in std::exit(1) before a kernel launch, so each refusal check starts a child and
// asserts the child died on the refusal path. The mode-8 pools binding and the CLI validators are plain
// host functions. No GPU: nothing here allocates device memory or launches a kernel.
//
//   [1/6] codec geometry refusals: the Lloyd-Max codebook (head_dim < 3), the QJL projection (d <= 0),
//         the shared consts and the QJL sketch (head_dim not a positive multiple of TQ_BLOCK at most
//         kTqMaxHeadDim);
//   [2/6] the append geometry refusal: kv_append_turboquant_step validates the shapes before launching;
//   [3/6] the attention refusals: the step and batch forms refuse incomplete mode-8 pools (K without V/S),
//         the segmented form refuses unsupported geometry;
//   [4/6] the prompt-fallback refusal: qsa_prompt_attn_batch returns false for TurboQuant pools - there is
//         no tensor-core kernel for them and the caller falls back to decode mode 8, which carries the
//         QJL estimator;
//   [5/6] the mode-8 pools binding: qsa_attn_pools binds the TurboQuant K/V rows, the QJL projection and
//         the codebook centroids from a TurboQuant state;
//   [6/6] the CLI validators: --kv accepts turboquant and refuses unknown values; turboquant refuses
//         --kv-resident streaming (it is resident-only, mode 0).
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/kernels/kv_turboquant.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "models/qwen4exp/decode/verify/segment_slot.hpp"

#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>

namespace {

int g_fail = 0;
int g_child_case = -1;
int g_case = 0;

/// Reports a contract result and accumulates failures.
void report(int group, const char* name, bool ok) {
    std::printf("[%d/6] %s: %s\n", group, name, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

/// Runs one refusal in a fresh child and requires its explicit failure exit.
void expect_exit1(int group, const char* name, const std::function<void()>& fn) {
    const int index = g_case++;
    if (g_child_case >= 0) {
        if (index == g_child_case) {
            fn();
            std::exit(0);  // A returning guard did not refuse the input.
        }
        return;
    }
    std::fflush(nullptr);
    const int status = basalt::platform::spawn_and_wait(
        {basalt::platform::module_path(), "--refusal", std::to_string(index)});
    report(group, name, status == 1);
}

// Non-null dummy pointers: the refusals fire before any buffer is touched, and the geometry guards pass on
// them, so exactly the refusal under test fires.
template <typename T>
/// Returns an opaque non-null pointer for guards that never dereference it.
T* dummy() {
    return reinterpret_cast<T*>(0x1);
}

/// Checks invalid codec dimensions before any allocation or launch.
void test_codec_refusals() {
    expect_exit1(1, "the codebook refuses head_dim < 3", [] {
        basalt::kernels::TqCodebook cb{};
        basalt::kernels::tq_lloyd_max_codebook(2, cb);
    });
    expect_exit1(1, "the QJL projection refuses d <= 0", [] { basalt::kernels::tq_qjl_matrix(nullptr, 0, 20260324u); });
    for (const int64_t dim : {0, -32, 100, 544}) {
        expect_exit1(1, "shared consts refuse nonpositive, misaligned or excessive dimensions", [dim] {
            basalt::kernels::tq_shared_consts(dim);
        });
        expect_exit1(1, "QJL sketch refuses nonpositive, misaligned or excessive dimensions", [dim] {
            basalt::kernels::tq_qjl_sketch(nullptr, basalt::kernels::TqLayerConsts{}, 1, 1, dim, nullptr, nullptr);
        });
        expect_exit1(2, "append refuses nonpositive, misaligned or excessive dimensions", [dim] {
            auto s = basalt::kernels::qsa_real_shapes();
            s.head_dim = dim;
            basalt::kernels::kv_append_turboquant_step(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, s,
                                                       basalt::kernels::TqLayerConsts{}, nullptr);
        });
    }
    expect_exit1(1, "the QJL sketch refuses head_dim 100", [] {
        basalt::kernels::tq_qjl_sketch(nullptr, basalt::kernels::TqLayerConsts{}, 1, 1, 100, nullptr, nullptr);
    });
}

/// Checks the append geometry guard before a kernel launch.
void test_append_refusal() {
    expect_exit1(2, "the step append refuses head_dim 100", [] {
        auto s = basalt::kernels::qsa_real_shapes();
        s.head_dim = 100;
        basalt::kernels::kv_append_turboquant_step(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, s,
                                                   basalt::kernels::TqLayerConsts{}, nullptr);
    });
}

/// Checks incomplete attention pools and invalid segmented geometry.
void test_attention_refusals() {
    expect_exit1(3, "the step attention refuses incomplete TurboQuant pools", [] {
        basalt::kernels::QsaAttnPools pools;
        pools.k_tq = dummy<uint8_t>();   // K without V/S: mode 8 with an incomplete pool set
        pools.page_table = dummy<int32_t>();
        basalt::kernels::qsa_decode_attn_step(dummy<float>(), pools, dummy<int32_t>(),
                                              dummy<int32_t>(), 4, basalt::kernels::qsa_real_shapes(),
                                              dummy<float>(), dummy<float>(), nullptr);
    });
    expect_exit1(3, "the batched attention refuses incomplete TurboQuant pools", [] {
        basalt::kernels::QsaAttnPools pools;
        pools.k_tq = dummy<uint8_t>();
        pools.page_table = dummy<int32_t>();
        basalt::kernels::qsa_decode_attn_batch(dummy<float>(), pools, dummy<int32_t>(),
                                               dummy<int32_t>(), 4, basalt::kernels::qsa_real_shapes(),
                                               dummy<float>(), dummy<float>(), 1, nullptr);
    });
    expect_exit1(3, "the segmented attention refuses unsupported geometry", [] {
        basalt::kernels::QsaSegTable t{};   // no rows: cap 0 and n_rows < n_q both refuse
        basalt::kernels::qsa_decode_attn_seg_tq(dummy<float>(), t, dummy<int32_t>(),
                                                dummy<int32_t>(), 0, basalt::kernels::qsa_real_shapes(),
                                                dummy<float>(), dummy<float>(), 1, nullptr);
    });
}

/// Checks that every compiled shape accepts an empty segmented attention call without launching.
void test_empty_segmented_dispatch() {
    using basalt::models::qwen4exp::active_shape;
    using basalt::models::qwen4exp::active_shape_index_ref;
    using basalt::models::qwen4exp::kShapeCount;
    const int saved = active_shape_index_ref();
    for (int index = 0; index < kShapeCount; ++index) {
        active_shape_index_ref() = index;
        auto shape = basalt::kernels::qsa_real_shapes();
        shape.n_head = active_shape().heads;
        shape.idx_dim = active_shape().idx_dim;
        basalt::kernels::qsa_decode_attn_seg_tq(nullptr, basalt::kernels::QsaSegTable{}, nullptr, nullptr,
                                               0, shape, nullptr, nullptr, 0, nullptr);
    }
    active_shape_index_ref() = saved;
    report(3, "empty segmented attention returns for every compiled geometry", active_shape_index_ref() == saved);
}

/// Checks that TurboQuant selects the QJL-capable prompt fallback.
void test_prompt_refusal() {
    basalt::kernels::QsaAttnPools pools;
    pools.k_tq = dummy<uint8_t>();
    pools.page_table = dummy<int32_t>();
    const bool ok = !basalt::kernels::qsa_prompt_attn_batch(
        dummy<float>(), pools, dummy<int32_t>(), dummy<int32_t>(), 4,
        basalt::kernels::qsa_real_shapes(), dummy<float>(), 1, nullptr);
    report(4, "the prompt batch refuses TurboQuant pools (falls back to decode mode 8)", ok);
    report(4, "the gated prompt refuses TurboQuant pools",
           !basalt::kernels::qsa_prompt_attn_gated(dummy<float>(), pools, dummy<int32_t>(), dummy<int32_t>(),
                                                  4, basalt::kernels::qsa_real_shapes(), dummy<float>(),
                                                  dummy<uint16_t>(), 1, nullptr));
    auto union_shape = basalt::kernels::qsa_real_shapes();
    union_shape.n_head = 8 * union_shape.n_head_kv;
    report(4, "the block-union prompt refuses TurboQuant pools",
           !basalt::kernels::qsa_prompt_attn_union(
               dummy<float>(), pools, dummy<int32_t>(), dummy<int32_t>(), 4, union_shape, dummy<float>(),
               nullptr, nullptr, 1, dummy<float>(), basalt::kernels::qsa_prompt_union_scratch_bytes(1), nullptr));
}

/// Checks that all codec constants and pools bind to mode eight.
void test_pools_binding() {
    basalt::core::QsaState st{};
    st.kv_tq = true;
    st.k_tq = reinterpret_cast<uint8_t*>(0xA1);
    st.v_tq = reinterpret_cast<uint8_t*>(0xB2);
    st.tq.S = reinterpret_cast<const float*>(0xC3);
    st.tq.centroids[0] = 1.0f;
    st.tq.centroids[1] = 2.0f;
    st.tq.centroids[2] = 3.0f;
    st.tq.centroids[3] = 4.0f;
    st.tq.k_bits = 8;   // non-default widths must reach the pools unchanged
    st.tq.v_bits = 3;
    st.page_table = reinterpret_cast<int32_t*>(0xD4);
    const basalt::kernels::QsaAttnPools pools = basalt::core::qsa_attn_pools(st);
    bool ok = pools.k_tq == st.k_tq && pools.v_tq == st.v_tq && pools.tq_S == st.tq.S &&
              pools.page_table == st.page_table;
    for (int i = 0; i < 4 && ok; ++i) ok = pools.tq_centroids[i] == st.tq.centroids[i];
    report(5, "qsa_attn_pools binds the mode-8 pools, the projection and the centroids", ok);
    report(5, "qsa_attn_pools carries the selected K/V widths", pools.k_bits == 8 && pools.v_bits == 3);
    const auto slot = basalt::core::verify_detail::qsa_segment_slot(st, dummy<float>());
    const auto segmented = slot.pools();
    bool slot_ok = slot.k_tq == st.k_tq && slot.v_tq == st.v_tq && slot.tq.S == st.tq.S &&
                   slot.tail_snap == dummy<float>() && segmented.page_table == st.page_table &&
                   segmented.k_tq == pools.k_tq && segmented.v_tq == pools.v_tq && segmented.tq_S == pools.tq_S;
    for (int i = 0; i < 4; ++i) slot_ok = slot_ok && segmented.tq_centroids[i] == st.tq.centroids[i];
    report(5, "production segment-slot binding preserves TurboQuant pools and constants", slot_ok);
}

/// Checks opt-in selection and the streaming incompatibility.
void test_cli_validators() {
    using basalt::models::qwen4exp::Options;
    using basalt::models::qwen4exp::cli::prepare_input_options;
    using basalt::models::qwen4exp::cli::validate_kv_streaming;

    Options bogus{};
    bogus.tokens = {42};
    bogus.kv = "bogus";
    report(6, "prepare_input_options refuses an unknown --kv value", prepare_input_options(bogus) == 2);

    Options tq{};
    tq.tokens = {42};
    tq.kv = "turboquant";
    report(6, "prepare_input_options accepts turboquant", !prepare_input_options(tq).has_value());

    Options streamed{};
    streamed.kv = "turboquant";
    streamed.kv_resident = 1024;
    report(6, "turboquant refuses --kv-resident streaming", validate_kv_streaming(streamed) == 2);

    Options resident{};
    resident.kv = "turboquant";
    resident.kv_resident = 0;
    report(6, "turboquant accepts resident-only mode", !validate_kv_streaming(resident).has_value());

    // K/V width selection: 1, 2, 3, 4, 8 are valid; anything else is refused.
    Options widths{};
    widths.kv = "turboquant";
    widths.tq_k_bits = 8;
    widths.tq_v_bits = 1;
    report(6, "turboquant accepts --tq-k-bits 8 and --tq-v-bits 1",
           !validate_kv_streaming(widths).has_value());
    Options bad_k{};
    bad_k.kv = "turboquant";
    bad_k.tq_k_bits = 5;
    report(6, "turboquant refuses --tq-k-bits 5", validate_kv_streaming(bad_k) == 2);
    Options bad_v{};
    bad_v.kv = "turboquant";
    bad_v.tq_v_bits = 0;
    report(6, "turboquant refuses --tq-v-bits 0", validate_kv_streaming(bad_v) == 2);
}

}  // namespace

/// Runs the host contracts or a single pre-launch refusal child.
int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--refusal") == 0) g_child_case = std::atoi(argv[2]);
    test_codec_refusals();
    test_append_refusal();
    test_attention_refusals();
    if (g_child_case >= 0) return 2;
    test_empty_segmented_dispatch();
    test_prompt_refusal();
    test_pools_binding();
    test_cli_validators();
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}