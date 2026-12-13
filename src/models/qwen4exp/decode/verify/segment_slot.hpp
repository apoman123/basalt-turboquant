// Binds a session's QSA state to the segmented kernels without device-side allocation.
#pragma once

#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

namespace basalt::core::verify_detail {

/// Binds every KV format and indexer pointer used by a segmented verification slot.
inline basalt::kernels::QsaSegSlot qsa_segment_slot(const QsaState& st, float* tail_snap) {
    basalt::kernels::QsaSegSlot slot;
    slot.k_pool = st.k_pool; slot.v_pool = st.v_pool;
    slot.k_q = st.k_q; slot.v_q = st.v_q;
    slot.k_scale = st.k_scale; slot.v_scale = st.v_scale;
    slot.k_q80 = st.k_q80; slot.v_q51 = st.v_q51;
    slot.k_tq = st.k_tq; slot.v_tq = st.v_tq; slot.tq = st.tq;
    slot.page_table = st.page_table; slot.host = st.host;
    slot.k_q4 = st.k_q4; slot.v_q4 = st.v_q4; slot.kv_fp4 = st.kv_fp4;
    if (st.kv_mode == 1) slot.map = st.map;
    slot.tail = st.idx_tail; slot.dead = st.idx_dead; slot.pooled = st.idx_pooled;
    slot.tail_snap = tail_snap;
    slot.block_pos = st.idx_block_pos;
    slot.max_cells = (int32_t) st.max_cells;
    slot.pooled_stride = (int32_t) st.idx_pooled_stride;
    return slot;
}

}  // namespace basalt::core::verify_detail
