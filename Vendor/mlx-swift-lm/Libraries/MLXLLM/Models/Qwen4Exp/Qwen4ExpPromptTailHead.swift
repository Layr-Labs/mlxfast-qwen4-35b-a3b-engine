// Copyright © 2026 Eigen Labs Inc.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Long teacher-forced forwards expose only the last position's full
/// logits. Keep 64 rows for the fallback so the wide affine head stays
/// on MLX's matrix kernel. Calling QuantizedLinear directly on one row
/// would pick QMV and change rounding. The checked one-row NAX launch
/// keeps the matrix kernel's 16-wide K steps and final BF16 store.
///
/// Narrowing returns [B, 1, vocab]. Short calls, certified token requests,
/// the engine's own prefill and MTP capture keep their existing routes.
/// DARKBLOOM_QWEN4_PROMPT_TAIL_HEAD=0 keeps the full head.
/// DARKBLOOM_QWEN4_PROMPT_TAIL_1ROW=0 keeps the 64-row projection.
final class Qwen4ExpPromptTailHead: @unchecked Sendable {
    static let environmentKey = "DARKBLOOM_QWEN4_PROMPT_TAIL_HEAD"

    static let rows = 64

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static func logits(
        _ hidden: MLXArray, head: (MLXArray) -> MLXArray, enabled: Bool = enabledInProcess
    ) -> MLXArray {
        guard enabled, hidden.ndim == 3, hidden.dim(1) > rows,
            CBv2CertifiedTokenRequest.current == nil
        else { return head(hidden) }
        let length = hidden.dim(1)
        let tail = hidden[0..., (length - rows)..., 0...]
        let logits = head(tail)
        return logits[0..., (rows - 1)..., 0...]
    }

    // One-row NAX head after benbuschmann (52a4e08f). Keep the launch on
    // this model, and pin the three descriptors without copying their data.
    private struct Plan {
        let sources: [MLXArray]
        let identities: [UInt]
        let stream: StreamOrDevice
        let k: Int
        let n: Int
        let launch: MLXFast.MLXFastKernel.Launch

        func run(_ hidden: MLXArray, linear: Linear?) -> MLXArray? {
            guard hidden.ndim == 3, hidden.dim(0) == 1, hidden.dim(1) > rows,
                hidden.dim(2) == k, hidden.dtype == .bfloat16,
                CBv2CertifiedTokenRequest.current == nil, stream == .default,
                identity(hidden) != nil, let live = parameters(linear),
                live.compactMap(identity) == identities
            else { return nil }
            let last = hidden[0..., (hidden.dim(1) - 1)..., 0...]
            let result = launch([last] + sources)
            guard result.count == 1, result[0].shape == [1, 1, n], result[0].dtype == .bfloat16
            else { return nil }
            return result[0]
        }
    }

    private let lock = NSLock()
    private var checked: Plan?
    private var generation: UInt = 0

    private static func identity(_ array: MLXArray) -> UInt? {
        var id: UInt = 0
        var canCache = false
        guard _mlx_array_constant_cache_identity(&id, &canCache, array.ctx) == 0, canCache
        else { return nil }
        return id
    }

    private static func parameters(_ linear: Linear?) -> [MLXArray]? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.mode == .affine, q.bits == 6, q.groupSize == 64,
            q.bias == nil, q.globalScale == nil, let biases = q.biases
        else { return nil }
        return [q.weight, q.scales, biases]
    }

    func lastRow(_ hidden: MLXArray, linear: Linear?) -> MLXArray? {
        guard let plan = lock.withLock({ checked }) else { return nil }
        return try? withError { plan.run(hidden, linear: linear) }
    }

    func prepare(_ linear: Linear?, head: (MLXArray) -> MLXArray) {
        let current = lock.withLock {
            generation &+= 1
            checked = nil
            return generation
        }
        guard Self.enabledInProcess, Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpInlineMTPAssistant.enabledUnlessOff("DARKBLOOM_QWEN4_PROMPT_TAIL_1ROW"),
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_HEAD"] != "0",
            Qwen4ExpStageRepeat.spec == nil, CBv2CertifiedTokenRequest.current == nil,
            Device.defaultDevice().deviceType == .gpu, Qwen4ExpHCPrefillNax.available,
            let arrays = Self.parameters(linear),
            arrays[0].dtype == .uint32, arrays[1].ndim == 2,
            arrays[1].dtype == .bfloat16, arrays[2].dtype == .bfloat16,
            arrays[1].shape == arrays[2].shape
        else { return }
        let n = arrays[1].dim(0)
        let k = arrays[1].dim(1) * 64
        // At M=64, more than 128 column tiles rule out both split-K
        // routes in MLX quantized.cpp. Bound signed offsets in both kernels.
        guard n / 64 > 128, n % 128 == 0, k > 0, k <= Int(Int32.max) / n,
            arrays[0].shape == [n, k / 64 * 12]
        else { return }

        let selected: Plan? = try? withError { fault -> Plan? in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            let sources = arrays.map { a -> MLXArray in
                var copy = mlx_array_new()
                mlx_array_set(&copy, a.ctx)
                return MLXArray(copy)
            }
            try fault.check()
            let ids = sources.compactMap(Self.identity)
            guard ids.count == 3 else { return nil }
            try checkedEval(sources)
            for a in sources {
                var contiguous = false
                guard _mlx_array_is_row_contiguous(&contiguous, a.ctx) == 0, contiguous
                else { return nil }
            }
            let launch = Self.kernel.prepare(
                template: [("T", DType.bfloat16), ("K", k)],
                grid: (128, 1, n / 128), threadGroup: (128, 1, 1),
                outputShapes: [[1, 1, n]], outputDTypes: [.bfloat16])
            try fault.check()
            let plan = Plan(
                sources: sources, identities: ids, stream: .default, k: k, n: n, launch: launch)
            func matches(_ x: MLXArray) throws -> Bool {
                let want = Self.logits(x, head: head)
                try fault.check()
                guard let got = plan.run(x, linear: linear), got.shape == want.shape,
                    got.dtype == want.dtype
                else { return false }
                try fault.check()
                let same = arrayEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
                try fault.check()
                try checkedEval(same)
                return same.item(Bool.self)
            }
            var inputs = [MLXArray]()
            let lengths = [Self.rows + 1, 2 * Self.rows, 8 * Self.rows]
            for (i, scale) in [Float(0.5), 4, 0.01].enumerated() {
                let x =
                    (MLXRandom.normal(
                        [1, lengths[i], k], key: MLXRandom.key(UInt64(0x5054_4800 + i))) * scale)
                    .asType(.bfloat16)
                try fault.check()
                guard try matches(x) else { return nil }
                inputs.append(x)
            }
            // Tie, both infinities and quiet/signaling NaNs. Keep these out
            // of timing, and preserve the BF16 payload through construction.
            let prefix = inputs[0][0..., 0 ..< Self.rows, 0...]
            let probes: [(Int, UInt16)] = [
                (0, 0), (0, 0x7f80), (k - 1, 0xff80), (0, 0x7fc5), (k - 1, 0x7f81),
            ]
            for (index, bits) in probes {
                var row = [UInt16](repeating: 0, count: k)
                row[index] = bits
                let last = MLXArray(row).view(dtype: .bfloat16).reshaped(1, 1, k)
                let x = concatenated([prefix, last], axis: 1)
                try fault.check()
                guard try matches(x) else { return nil }
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "prompt one-row 6-bit transpose K=\(k) N=\(n)", outputs: 1
            ) { alternative, i in
                let x = inputs[i]
                let y = alternative ? plan.run(x, linear: linear) : Self.logits(x, head: head)
                try fault.check()
                guard let y, y.shape == [1, 1, n], y.dtype == .bfloat16 else { return [] }
                return [y]
            }
            return faster ? plan : nil
        }
        // An older comparison must not undo a later reset.
        lock.withLock {
            if current == generation { checked = selected }
        }
    }

    // Apple MLX quantized_nax.h and steel/gemm/nax.h (MIT, 2023–25).
    // Adapt the cba9deab SIMD register transpose to 24-bit quartets.
    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_prompt_tail_transpose_6bit",
        inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: source,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)

    private static let source = #"""
        using Frag = typename BaseNAXFrag::template dtype_frag_t<T>;
        const uint lane = thread_index_in_simdgroup;
        const short2 sc = BaseNAXFrag::get_coord();
        const int col = int(threadgroup_position_in_grid.z) * 128
                      + int(simdgroup_index_in_threadgroup) * 32;
        // Four lanes per sc.y, distinguished by lane bits 3 and 0.
        // Each owns one complete row of 12 words per affine group.
        const int row = col + sc.y + 2 * sc.x;
        const bool high = (lane & 8u) != 0;
        const bool odd = (lane & 1u) != 0;
        NAXTile<float, 1, 2> D;
        D.clear();
        STEEL_PRAGMA_NO_UNROLL
        for (int g = 0; g < K / 64; ++g) {
          const int group = row * (K / 64) + g;
          const float scale = float(scales[group]);
          const float bias = float(biases[group]);
          float4 sv, bv;
          STEEL_PRAGMA_UNROLL
          for (short r = 0; r < 4; ++r) {
            const ushort src = ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8));
            sv[r] = simd_shuffle(scale, src);
            bv[r] = simd_shuffle(bias, src);
          }
          STEEL_PRAGMA_UNROLL
          for (short s = 0; s < 4; ++s) {
            const device uint* p = w + group * 12 + s * 3;
            const uint a = p[0], b = p[1], c = p[2];
            // Transpose the four 24-bit packs of each row. Only bits
            // 0..23 enter the affine operation, including in the last pack.
            const uint4 v = uint4(a, (a >> 24) | (b << 8), (b >> 16) | (c << 16), c >> 8);
            const uint2 send = high ? v.xy : v.zw;
            const uint2 recv = uint2(simd_shuffle_xor(send.x, ushort(8)),
                             simd_shuffle_xor(send.y, ushort(8)));
            const uint2 lo = high ? recv : v.xy;
            const uint2 hi = high ? v.zw : recv;
            const uint u = simd_shuffle_xor(odd ? lo.x : lo.y, ushort(1));
            const uint t = simd_shuffle_xor(odd ? hi.x : hi.y, ushort(1));
            const uint4 packs = odd ? uint4(u, lo.y, t, hi.y) : uint4(lo.x, u, hi.x, t);
            Frag A, B[2];
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              // Pad one real row to the 16-row hardware fragment. Scalar
              // accesses also accept BF16 views at a non-vector offset.
              A[j] = A[4 + j] = x[g * 64 + s * 16 + sc.x + j];
              STEEL_PRAGMA_UNROLL
              for (short r = 0; r < 4; ++r) {
                const uint q = (packs[r] >> (6 * j)) & 63u;
                B[r / 2][(r & 1) * 4 + j] = static_cast<T>(float(q) * sv[r] + bv[r]);
              }
            }
            BaseNAXFrag::mma(D.frag_at(0, 0), D.frag_at(0, 1), A,
                metal::bool_constant<false>{}, B[0], B[1], metal::bool_constant<true>{});
          }
        }
        // Keep row 15 of the last 16-row fragment, as in the 64-row QMM.
        if (sc.y == 7) {
          STEEL_PRAGMA_UNROLL
          for (short b = 0; b < 2; ++b) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              y[col + b * 16 + sc.x + j] = static_cast<T>(D.frag_at(0, b)[4 + j]);
            }
          }
        }
        """#
}
