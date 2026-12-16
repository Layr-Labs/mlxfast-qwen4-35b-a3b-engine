// Copyright © 2026 Eigen Labs.

import MLX

// MARK: - Hierarchical top-2

// Checked kernels use distinct names because they emit an additional flag array.
/// Shared exact ordering for the two-stage candidate-only top-2 reduction:
/// value descending, token id ascending on exact ties, and NaNs last.
private let cbv2TopTwoHeader = """
    struct darkbloom_qwen35_mtp_top2_state {
        float first_value;
        float second_value;
        uint first_id;
        uint second_id;
        uint count;
        uint bad;
    };

    inline darkbloom_qwen35_mtp_top2_state darkbloom_qwen35_mtp_top2_empty() {
        darkbloom_qwen35_mtp_top2_state state;
        state.first_value = 0.0f;
        state.second_value = 0.0f;
        state.first_id = 0;
        state.second_id = 0;
        state.count = 0;
        state.bad = 0;
        return state;
    }

    inline bool darkbloom_qwen35_mtp_top2_better(
        float candidate_value,
        uint candidate_id,
        float current_value,
        uint current_id
    ) {
        bool candidate_nan = isnan(candidate_value);
        bool current_nan = isnan(current_value);
        if (candidate_nan != current_nan) {
            return !candidate_nan;
        }
        if (candidate_value > current_value) {
            return true;
        }
        if (candidate_value < current_value) {
            return false;
        }
        return candidate_id < current_id;
    }

    inline void darkbloom_qwen35_mtp_top2_insert(
        thread darkbloom_qwen35_mtp_top2_state &state,
        float value,
        uint id
    ) {
        if (state.count > 0 && state.first_id == id) {
            return;
        }
        if (state.count > 1 && state.second_id == id) {
            return;
        }
        if (state.count == 0
            || darkbloom_qwen35_mtp_top2_better(
                value, id, state.first_value, state.first_id)) {
            if (state.count > 0) {
                state.second_value = state.first_value;
                state.second_id = state.first_id;
            }
            state.first_value = value;
            state.first_id = id;
            state.count = min(state.count + 1, 2u);
            return;
        }
        if (state.count == 1
            || darkbloom_qwen35_mtp_top2_better(
                value, id, state.second_value, state.second_id)) {
            state.second_value = value;
            state.second_id = id;
            state.count = 2;
        }
    }

    // Disjoint candidate lists. Only lane zero consumes the full reduction.
    inline void cbv2_reduce_pair(thread darkbloom_qwen35_mtp_top2_state &s) {
        for (ushort d = 16; d > 0; d >>= 1) {
            uint n = simd_shuffle_down(s.count, d);
            float v0 = simd_shuffle_down(s.first_value, d);
            float v1 = simd_shuffle_down(s.second_value, d);
            uint i0 = simd_shuffle_down(s.first_id, d);
            uint i1 = simd_shuffle_down(s.second_id, d);
            uint other_bad = simd_shuffle_down(s.bad, d);
            s.bad |= other_bad;
            if (n > 0) darkbloom_qwen35_mtp_top2_insert(s, v0, i0);
            if (n > 1) darkbloom_qwen35_mtp_top2_insert(s, v1, i1);
        }
    }
"""

/// Stage one: 32 threadgroups per row reduce disjoint vocabulary stripes.
private let cbv2TopTwoPartialKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen35_mtp_top2_checked_partial",
    inputNames: ["logits"],
    outputNames: ["partial_ids", "partial_values", "partial_bad"],
    source: """
        uint lane = thread_position_in_threadgroup.x;
        uint group_index = threadgroup_position_in_grid.x;
        uint row = group_index / 32;
        uint group = group_index % 32;
        uint vocab = uint(logits_shape[2]);
        darkbloom_qwen35_mtp_top2_state local = darkbloom_qwen35_mtp_top2_empty();

        for (uint index = group * 256 + lane;
             index < vocab;
             index += 32 * 256) {
            ulong offset = ulong(row) * ulong(logits_strides[1])
                + ulong(index) * ulong(logits_strides[2]);
            float value = float(logits[offset]);
            local.bad |= metal::isfinite(value) ? 0u : 1u;
            darkbloom_qwen35_mtp_top2_insert(local, value, index);
        }

        threadgroup darkbloom_qwen35_mtp_top2_state scratch[8];
        uint sub = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        cbv2_reduce_pair(local);
        if (sub == 0) scratch[sg] = local;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        local = darkbloom_qwen35_mtp_top2_empty();
        if (sub < 8) local = scratch[sub];
        cbv2_reduce_pair(local);

        if (sub == 0) {
            partial_bad[row * 32 + group] = local.bad;
            uint base = (row * 32 + group) * 2;
            uint sentinel_id = vocab + group * 2;
            float sentinel_value = as_type<float>(0x7fc00000u);
            partial_ids[base] = local.count > 0
                ? int(local.first_id) : int(sentinel_id);
            partial_ids[base + 1] = local.count > 1
                ? int(local.second_id) : int(sentinel_id + 1);
            partial_values[base] = local.count > 0
                ? local.first_value : sentinel_value;
            partial_values[base + 1] = local.count > 1
                ? local.second_value : sentinel_value;
        }
    """,
    header: cbv2TopTwoHeader,
    ensureRowContiguous: false
)

/// Stage two: one 32-lane threadgroup per row merges the partial pairs.
private let cbv2TopTwoFinalizeKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen35_mtp_top2_checked_finalize",
    inputNames: ["partial_ids", "partial_values", "partial_bad"],
    outputNames: ["top_ids", "top_values", "row_bad"],
    source: """
        uint lane = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        uint base = (row * 32 + lane) * 2;
        darkbloom_qwen35_mtp_top2_state local = darkbloom_qwen35_mtp_top2_empty();
        darkbloom_qwen35_mtp_top2_insert(
            local, partial_values[base], uint(partial_ids[base]));
        darkbloom_qwen35_mtp_top2_insert(
            local, partial_values[base + 1], uint(partial_ids[base + 1]));

        local.bad = partial_bad[row * 32 + lane];
        cbv2_reduce_pair(local);
        if (lane == 0) {
            row_bad[row] = int(local.bad);
            uint output_base = row * 2;
            top_ids[output_base] = int(local.first_id);
            top_ids[output_base + 1] = int(local.second_id);
            top_values[output_base] = local.first_value;
            top_values[output_base + 1] = local.second_value;
        }
    """,
    header: cbv2TopTwoHeader,
    ensureRowContiguous: false
)

/// Exact top-2 token ids and logit values for every row of `[1, rows, vocab]`.
///
/// Returns lazy device arrays shaped `[rows, 2]`: ids are `int32`, values are
/// `float32`. No evaluation or host read occurs here. Results are ordered by
/// value descending, then token id ascending on exact ties, with NaNs last.
package func cbv2TopTwoRows(_ logits: MLXArray) -> (ids: MLXArray, values: MLXArray) {
    let pair = cbv2CheckedTopTwoRows(logits)
    return (pair.ids, pair.values)
}

public protocol CBv2CheckedPairProviding {
    func cbv2CheckedPair(_ logits: MLXArray) -> (ids: MLXArray, values: MLXArray, flags: MLXArray)
}

package func cbv2CheckedTopTwoRows(_ logits: MLXArray)
    -> (ids: MLXArray, values: MLXArray, flags: MLXArray)
{
    precondition(logits.ndim == 3 && logits.dim(0) == 1)
    let rows = logits.dim(1)
    let vocabularySize = logits.dim(2)
    precondition(rows > 0 && vocabularySize >= 2)

    let partials = cbv2TopTwoPartialKernel(
        [logits],
        grid: (rows * 32 * 256, 1, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [[rows, 32, 2], [rows, 32, 2], [rows, 32]],
        outputDTypes: [.int32, .float32, .uint32]
    )
    let outputs = cbv2TopTwoFinalizeKernel(
        partials,
        grid: (rows * 32, 1, 1),
        threadGroup: (32, 1, 1),
        outputShapes: [[rows, 2], [rows, 2], [rows]],
        outputDTypes: [.int32, .float32, .int32]
    )
    return (outputs[0], outputs[1], outputs[2])
}
