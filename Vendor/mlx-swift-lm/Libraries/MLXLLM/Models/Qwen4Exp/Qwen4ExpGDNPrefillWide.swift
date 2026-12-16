// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Qwen4 GDN prompt-window recurrence with R value rows per 8-lane row group.

import Foundation
import MLX
import MLXLMCommon
import os

/// The prompt-window gated delta recurrence of `gated_delta_step_packed`
/// (eight lanes own a value row, sixteen contiguous Dk values a lane, four
/// Kahan chains a lane combined in `simd_sum`'s butterfly order), with each
/// row group carrying `R` value rows instead of one. Every row keeps the
/// packed kernel's per-row source: the same lanes, the same Kahan chains, the
/// same chain tree and the same xor 1, 2, 4 shuffles, so its `y` and its state
/// are the packed kernel's bits. What changes is shared work: a lane loads
/// and widens the position's 16 k and 16 q values, `g` and `beta` once for
/// its `R` rows (the packed kernel does that once per row), and the next
/// position's inputs are fetched into registers while the current position
/// computes. The recurrence is ALU bound at prompt widths, and the widening
/// and loads are about a fifth of a row's instructions.
///
/// Used by `Qwen4ExpGDNPrefill` for unmasked one-request prompt windows of
/// at least 64 positions (where the shipped path runs the packed or blocked
/// kernel). The first window of each geometry runs a self-check: a 64-position
/// window with a non-zero state through this kernel and through the shipped
/// `gatedDeltaUpdate`, compared bit for bit (y and state); on a mismatch the
/// shipped path runs from then on.
/// Kill: DARKBLOOM_QWEN4_GDN_PREFILL_WIDE=0. Rows per group:
/// DARKBLOOM_QWEN4_GDN_PREFILL_WIDE_ROWS=1|2|4 (default 2; 1 is the packed
/// kernel's layout).
enum Qwen4ExpGDNPrefillWide {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_PREFILL_WIDE"
    static let rowsEnvFlag = "DARKBLOOM_QWEN4_GDN_PREFILL_WIDE_ROWS"
    static let minT = 64
    static let keyHeadDim = 128
    static let lanesPerRow = 8
    static let groupsPerSimdgroup = 4
    static let simdgroupsPerThreadgroup = 4

    static let enabledByEnvironment: Bool = {
        // OFF by default: 0.2169 against 0.2144 ms per prompt token with and without it on an M5 Max.
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "0")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    static let rowsByEnvironment: Int = {
        guard let raw = Qwen4ExpEnvironment.snapshot[rowsEnvFlag].flatMap({
            Int($0.trimmingCharacters(in: .whitespacesAndNewlines))
        }), [1, 2, 4].contains(raw)
        else { return 2 }
        return raw
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var rowsOverride: Int?
    static var rows: Int { rowsOverride ?? rowsByEnvironment }

    static func matchesGeometry(T: Int, keyHeadDim: Int, valueHeadDim: Int, rows: Int) -> Bool {
        let rowsPerThreadgroup = rows * groupsPerSimdgroup * simdgroupsPerThreadgroup
        return T >= minT && keyHeadDim == Self.keyHeadDim && valueHeadDim > 0
            && valueHeadDim % rowsPerThreadgroup == 0
    }

    struct Geometry: Hashable, Sendable {
        let dtype: DType
        let keyHeads: Int
        let valueHeads: Int
        let valueHeadDim: Int
        let rows: Int
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var decided: [Geometry: Bool] = [:]
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4GDNPrefillWide")

    /// `(y, state)` for an unmasked one-request prompt window with fp32 gates
    /// and state, or nil (switch, geometry, the shipped path would not take a
    /// prompt kernel, or this geometry's self-check failed).
    static func update(
        q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray
    ) -> (MLXArray, MLXArray)? {
        let R = rows
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            q.ndim == 4, k.ndim == 4, v.ndim == 4, q.dim(0) == 1,
            q.dtype == k.dtype, q.dtype == v.dtype,
            g.dtype == .float32, beta.dtype == .float32, state.dtype == .float32,
            g.ndim == 3, beta.ndim == 3,
            matchesGeometry(T: q.dim(1), keyHeadDim: q.dim(3), valueHeadDim: v.dim(3), rows: R),
            // Where the shipped path takes a prompt kernel (`gatedDeltaUpdate`).
            Qwen4ExpGDNBlockedSeq.shouldDispatch(
                T: q.dim(1), keyHeadDim: q.dim(3), valueHeadDim: v.dim(3), hasMask: false),
            !Qwen4ExpGDNPipelined.isEnabled(),
            selected(
                .init(
                    dtype: q.dtype, keyHeads: q.dim(2), valueHeads: v.dim(2),
                    valueHeadDim: v.dim(3), rows: R))
        else { return nil }
        return launch(q: q, k: k, v: v, g: g, beta: beta, state: state, rows: R)
    }

    /// The kernel alone (no switch, no self-check). Tests and the self-check.
    static func launch(
        q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray,
        rows R: Int
    ) -> (MLXArray, MLXArray) {
        let (B, T, Hk, Dk) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
        let (Hv, Dv) = (v.dim(2), v.dim(3))
        let outputs = kernel(
            [
                contiguous(q), contiguous(k), contiguous(v), contiguous(g), contiguous(beta),
                contiguous(state), MLXArray(Int32(T)),
            ],
            template: [
                ("InT", q.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("R", R),
            ],
            grid: (32, Dv / (R * groupsPerSimdgroup), B * Hv),
            threadGroup: (32, simdgroupsPerThreadgroup, 1),
            outputShapes: [[B, T, Hv, Dv], state.shape],
            outputDTypes: [q.dtype, .float32])
        return (outputs[0], outputs[1])
    }

    /// Whether `geometry` takes this kernel. The first call per geometry
    /// runs the self-check and logs its outcome.
    static func selected(_ geometry: Geometry) -> Bool {
        if let known = lock.withLock({ decided[geometry] }) { return known }
        let start = DispatchTime.now().uptimeNanoseconds
        let ok = selfCheck(geometry)
        let milliseconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        lock.withLock { decided[geometry] = ok }
        logger.notice(
            "qwen4_gdn_prefill_wide dtype=\(String(describing: geometry.dtype), privacy: .public) hk=\(geometry.keyHeads, privacy: .public) hv=\(geometry.valueHeads, privacy: .public) dv=\(geometry.valueHeadDim, privacy: .public) rows=\(geometry.rows, privacy: .public) \(ok ? "wide" : "fallback: shipped kernel (self-check mismatch)", privacy: .public) check_ms=\(String(format: "%.1f", milliseconds), privacy: .public)"
        )
        return ok
    }

    /// This kernel against the shipped `gatedDeltaUpdate` prompt path on a
    /// fixed 64-position window with a non-zero state: y and the state, bit
    /// for bit. Two windows chained, so a state this kernel wrote is read
    /// back too.
    static func selfCheck(_ geometry: Geometry) -> Bool {
        let (T, Dk) = (minT, keyHeadDim)
        let (Hk, Hv, Dv, dtype) = (
            geometry.keyHeads, geometry.valueHeads, geometry.valueHeadDim, geometry.dtype
        )
        let keys = MLXRandom.split(key: MLXRandom.key(0x4744_4e57), into: 6)
        let q = (MLXRandom.normal([1, T, Hk, Dk], key: keys[0]) * 0.1).asType(dtype)
        let k = (MLXRandom.normal([1, T, Hk, Dk], key: keys[1]) * 0.1).asType(dtype)
        let v = MLXRandom.normal([1, T, Hv, Dv], key: keys[2]).asType(dtype)
        let g = MLXRandom.uniform(low: 0.5, high: 1.0, [1, T, Hv], key: keys[3])
        let beta = MLXRandom.uniform(low: 0.0, high: 1.0, [1, T, Hv], key: keys[4])
        let state = MLXRandom.normal([1, Hv, Dv, Dk], key: keys[5]) * 0.1
        func shipped(_ s: MLXArray) -> (MLXArray, MLXArray) {
            gatedDeltaUpdate(
                q: q, k: k, v: v, a: g, b: beta, aLog: g, dtBias: g, state: s, mask: nil,
                useBlockedSeq: true, precomputedGates: (g, beta))
        }
        let (y1, s1) = shipped(state)
        let (wy1, ws1) = launch(q: q, k: k, v: v, g: g, beta: beta, state: state, rows: geometry.rows)
        let (y2, s2) = shipped(s1)
        let (wy2, ws2) = launch(q: q, k: k, v: v, g: g, beta: beta, state: ws1, rows: geometry.rows)
        eval(y1, s1, wy1, ws1, y2, s2, wy2, ws2)
        return bitsEqual(y1, wy1) && bitsEqual(s1, ws1) && bitsEqual(y2, wy2)
            && bitsEqual(s2, ws2)
    }

    /// The load-time check at prompt length: 512- and 130-position windows (a
    /// full prompt and one off the tile grid) with the gates of real layers
    /// (`gates`: each GDN layer's `aLog` and `dtBias` as loaded), two chained
    /// windows each, against the shipped `gatedDeltaUpdate`, y and state bit for
    /// bit. One mismatch turns the wide kernel off for the geometry.
    static func extendedSelfCheck(
        _ geometry: Geometry, gates: [(aLog: MLXArray, dtBias: MLXArray)]
    ) -> Bool {
        guard !gates.isEmpty else { return true }
        let (Dk, Hk, Hv, Dv, dtype) = (
            keyHeadDim, geometry.keyHeads, geometry.valueHeads, geometry.valueHeadDim,
            geometry.dtype
        )
        var ok = true
        for (layer, gate) in gates.enumerated() {
            for (index, T) in [512, 130].enumerated() {
                let keys = MLXRandom.split(
                    key: MLXRandom.key(UInt64(0x5744_0000 + layer * 16 + index)), into: 7)
                let q = (MLXRandom.normal([1, T, Hk, Dk], key: keys[0]) * 0.1).asType(dtype)
                let k = (MLXRandom.normal([1, T, Hk, Dk], key: keys[1]) * 0.1).asType(dtype)
                let v = MLXRandom.normal([1, T, Hv, Dv], key: keys[2]).asType(dtype)
                let a = MLXRandom.normal([1, T, Hv], key: keys[3]).asType(dtype)
                let b = MLXRandom.normal([1, T, Hv], key: keys[4]).asType(dtype)
                let (g, beta) = Qwen4ExpFusions.gdnGates(
                    a: a, b: b, aLog: gate.aLog, dtBias: gate.dtBias)
                let state = MLXRandom.normal([1, Hv, Dv, Dk], key: keys[5]) * 0.1
                func shipped(_ s: MLXArray) -> (MLXArray, MLXArray) {
                    gatedDeltaUpdate(
                        q: q, k: k, v: v, a: a, b: b, aLog: gate.aLog, dtBias: gate.dtBias,
                        state: s, mask: nil, useBlockedSeq: true, precomputedGates: (g, beta))
                }
                let (y1, s1) = shipped(state)
                let (wy1, ws1) = launch(
                    q: q, k: k, v: v, g: g, beta: beta, state: state, rows: geometry.rows)
                let (y2, s2) = shipped(s1)
                let (wy2, ws2) = launch(
                    q: q, k: k, v: v, g: g, beta: beta, state: ws1, rows: geometry.rows)
                eval(y1, s1, wy1, ws1, y2, s2, wy2, ws2)
                if !(bitsEqual(y1, wy1) && bitsEqual(s1, ws1) && bitsEqual(y2, wy2)
                    && bitsEqual(s2, ws2))
                {
                    ok = false
                }
            }
        }
        if !ok { lock.withLock { decided[geometry] = false } }
        logger.notice(
            "qwen4_gdn_prefill_wide extended check layers=\(gates.count, privacy: .public) \(ok ? "ok" : "MISMATCH: shipped kernel", privacy: .public)"
        )
        return ok
    }

    static func bitsEqual(_ x: MLXArray, _ y: MLXArray) -> Bool {
        guard x.shape == y.shape, x.dtype == y.dtype else { return false }
        let bits: DType = x.dtype.size == 2 ? .uint16 : .uint32
        return all(x.view(dtype: bits) .== y.view(dtype: bits)).item(Bool.self)
    }

    static let kernel = MLXFast.metalKernel(
        name: "darkbloom_qwen4_gdn_prefill_wide",
        inputNames: ["q", "k", "v", "g", "beta", "state_in", "T"],
        outputNames: ["y", "state_out"],
        source: source)

    /// The kernel body. Per row it is `gated_delta_step_packed`'s source with
    /// `k_[i]`, `q_[i]`, `v_[dv]`, `g_[hv]` and `beta_[hv]` read from
    /// registers holding the same values.
    static let source = """
        constexpr int n_per_t = Dk / 32;
        constexpr int lanes_per_row = 8;
        constexpr int chains_per_lane = 32 / lanes_per_row;
        constexpr int groups = 32 / lanes_per_row;
        constexpr int values_per_lane = n_per_t * chains_per_lane;
        static_assert(chains_per_lane == 4, "the chain tree below is written for 4 chains");

        auto n = thread_position_in_grid.z;
        auto hv_idx = n % Hv;
        auto b_idx = n / Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane_in_row = thread_index_in_simdgroup % lanes_per_row;
        auto group = thread_index_in_simdgroup / lanes_per_row;
        // Rows dv0 ..< dv0 + R of this row group.
        auto dv0 = (thread_position_in_grid.y * groups + group) * R;
        auto dk_base = lane_in_row * values_per_lane;

        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk + dk_base;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk + dk_base;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv + dv0;
        auto y_ = y + b_idx * T * Hv * Dv + hv_idx * Dv + dv0;
        auto g_ = g + b_idx * T * Hv + hv_idx;
        auto beta_ = beta + b_idx * T * Hv + hv_idx;

        auto i_state = state_in + (n * Dv + dv0) * Dk + dk_base;
        auto o_state = state_out + (n * Dv + dv0) * Dk + dk_base;

        float state[R][values_per_lane];
        for (int r = 0; r < R; ++r) {
          for (int i = 0; i < values_per_lane; ++i) {
            state[r][i] = static_cast<float>(i_state[r * Dk + i]);
          }
        }

        // Position t's inputs in registers; position t + 1's are fetched
        // while t computes.
        InT k_cur[values_per_lane];
        InT q_cur[values_per_lane];
        InT v_cur[R];
        float g_cur = g_[0];
        float b_cur = beta_[0];
        for (int i = 0; i < values_per_lane; ++i) { k_cur[i] = k_[i]; q_cur[i] = q_[i]; }
        for (int r = 0; r < R; ++r) { v_cur[r] = v_[r]; }

        for (int t = 0; t < T; ++t) {
          const int tn = (t + 1 < T) ? t + 1 : t;
          InT k_nxt[values_per_lane];
          InT q_nxt[values_per_lane];
          InT v_nxt[R];
          const float g_nxt = g_[tn * Hv];
          const float b_nxt = beta_[tn * Hv];
          for (int i = 0; i < values_per_lane; ++i) {
            k_nxt[i] = k_[tn * Hk * Dk + i];
            q_nxt[i] = q_[tn * Hk * Dk + i];
          }
          for (int r = 0; r < R; ++r) { v_nxt[r] = v_[tn * Hv * Dv + r]; }

          float kf[values_per_lane];
          float qf[values_per_lane];
          for (int i = 0; i < values_per_lane; ++i) {
            kf[i] = static_cast<float>(k_cur[i]);
            qf[i] = static_cast<float>(q_cur[i]);
          }

          float kv_mem[R];
          for (int r = 0; r < R; ++r) {
            // Preserve Kahan summation and the chain tree order under
            // Metal's default fast math.
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
            float kv_chain[chains_per_lane];
            for (int c = 0; c < chains_per_lane; ++c) {
              float chain_sum = 0.0f;
              float kv_compensation = 0.0f;
              for (int i = c * n_per_t; i < (c + 1) * n_per_t; ++i) {
                state[r][i] = state[r][i] * g_cur;
                auto product = state[r][i] * kf[i];
                auto corrected = product - kv_compensation;
                auto next_sum = chain_sum + corrected;
                kv_compensation = (next_sum - chain_sum) - corrected;
                chain_sum = next_sum;
              }
              kv_chain[c] = chain_sum;
            }
            kv_mem[r] = (kv_chain[0] + kv_chain[1]) + (kv_chain[2] + kv_chain[3]);
          }
          for (int r = 0; r < R; ++r) {
            kv_mem[r] += simd_shuffle_xor(kv_mem[r], 1);
            kv_mem[r] += simd_shuffle_xor(kv_mem[r], 2);
            kv_mem[r] += simd_shuffle_xor(kv_mem[r], 4);
          }

          float out[R];
          for (int r = 0; r < R; ++r) {
            auto delta = (static_cast<float>(v_cur[r]) - kv_mem[r]) * b_cur;
            float out_chain[chains_per_lane];
            for (int c = 0; c < chains_per_lane; ++c) {
              float chain_out = 0.0f;
              for (int i = c * n_per_t; i < (c + 1) * n_per_t; ++i) {
                state[r][i] = state[r][i] + kf[i] * delta;
                chain_out += state[r][i] * qf[i];
              }
              out_chain[c] = chain_out;
            }
            {
              #pragma clang fp reassociate(off)
              out[r] = (out_chain[0] + out_chain[1]) + (out_chain[2] + out_chain[3]);
            }
          }
          for (int r = 0; r < R; ++r) {
            out[r] += simd_shuffle_xor(out[r], 1);
            out[r] += simd_shuffle_xor(out[r], 2);
            out[r] += simd_shuffle_xor(out[r], 4);
          }
          if (lane_in_row == 0) {
            for (int r = 0; r < R; ++r) {
              y_[t * Hv * Dv + r] = static_cast<InT>(out[r]);
            }
          }

          for (int i = 0; i < values_per_lane; ++i) { k_cur[i] = k_nxt[i]; q_cur[i] = q_nxt[i]; }
          for (int r = 0; r < R; ++r) { v_cur[r] = v_nxt[r]; }
          g_cur = g_nxt;
          b_cur = b_nxt;
        }
        for (int r = 0; r < R; ++r) {
          for (int i = 0; i < values_per_lane; ++i) {
            o_state[r * Dk + i] = state[r][i];
          }
        }
        """
}
