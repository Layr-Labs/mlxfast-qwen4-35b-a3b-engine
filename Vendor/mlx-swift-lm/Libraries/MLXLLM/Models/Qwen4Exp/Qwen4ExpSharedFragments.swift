// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Shared expert gate/up (8-bit, group 128, 2048 -> 2 x 512) for the wide
// verify windows on 8x8 SIMD-group matrices, in the form of the wide Q8
// fragments (`Qwen4ExpWideWindow.MatrixBank`).
//
// The incumbent (`gf_shared_four` and its variants) puts eight contiguous
// input channels on one lane, forms their eight products in order from zero,
// adds `sc * q + sum8 * bi` to that lane's accumulator, steps 256 channels,
// and ends with the butterfly over lane strides 1, 2, 4, 8, 16. Here one
// matrix instruction forms the eight ordered products of one original lane for
// eight tokens and eight output rows, starting from zero
// (`MatrixBank.verifiedOrder()` checks that order on the device). Scale, bias
// and the lane's own eight-value input sum stay in the K loop. A SIMD group
// owns four consecutive original lanes; the first two butterfly stages run in
// registers and the last three over threadgroup memory, in lane order. The
// SwiGLU epilogue and the gate logit are the incumbent's expressions.
//
// The packed bank is the gate and up rows interleaved per eight rows, with
// each group-128 coefficient written for both of its 64-channel halves (the
// same values). Bit-checked against the stock wide front at load with the
// grouped front around it, raced, and used only where it wins. The table is
// found by the layer's Swift array objects, which also works inside the
// compiled wide trace (the MLX constant-cache identity declines there); a
// layer without a table runs the incumbent launches, prep included.
//
// Kill switch: `DARKBLOOM_QWEN4_EXPERT_FRAGMENTS=0`.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSharedFragments {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_EXPERT_FRAGMENTS")

    private static let lock = NSLock()
    nonisolated(unsafe) private static var orderChecked: Bool?
    nonisolated(unsafe) private static var resident: Bank?

    /// The device adds the eight products of a matrix instruction in order.
    static func available() -> Bool {
        guard enabled, Device.defaultDevice().deviceType == .gpu else { return false }
        if let known = lock.withLock({ orderChecked }) { return known }
        let ok = Qwen4ExpWideWindow.MatrixBank.verifiedOrder()
        lock.withLock { orderChecked = ok }
        FileHandle.standardError.write(Data("[qwen4-shared-fragments] product order \(ok ? "verified" : "DIFFERENT, off")\n".utf8))
        return ok
    }

    /// Packed tables found by the Swift objects of a layer's six gate/up
    /// arrays, which the layer keeps for its lifetime. Unlike the MLX
    /// constant-cache identity this resolves inside a compiled trace too, so
    /// the trace, the load check and the race run the same launches. Each
    /// entry holds its six inputs, so their object identities are not reused.
    struct Bank {
        struct Entry {
            let inputs: [MLXArray]
            let table: [MLXArray]
        }
        let stream: StreamOrDevice
        let entries: [ObjectIdentifier: Entry]

        /// The table of `w_g, s_g, b_g, w_u, s_u, b_u`, or nil.
        func table(_ a: ArraySlice<MLXArray>) -> [MLXArray]? {
            guard stream == .default, a.count == 6, let first = a.first,
                let entry = entries[ObjectIdentifier(first)],
                zip(entry.inputs, a).allSatisfy({ $0 === $1 })
            else { return nil }
            return entry.table
        }

        /// `banks`: per layer at least `w_g, s_g, b_g, w_u, s_u, b_u` first.
        static func pack(_ banks: [[MLXArray]], reusing prior: Bank? = nil) throws -> Bank? {
            let perLayer = 1024 * 2048 + 1024 * 32 * 4
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
            guard !banks.isEmpty, banks.count <= 64, Device.defaultDevice().deviceType == .gpu,
                Memory.activeMemory + (banks.count + 4) * perLayer <= cap / 10 * 8
            else { return nil }
            let pack = Qwen4ExpWideWindow.MatrixBank.weightPack.prepare(
                template: [("K", 2048)], grid: (1024 * 2048 / 32, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1024 * 2048 / 4], [1024 * 2048 / 64]], outputDTypes: [.uint32, .uint32])
            var entries = prior?.entries ?? [:]
            for bank in banks {
                guard bank.count >= 6 else { return nil }
                let w_g = bank[0], s_g = bank[1], b_g = bank[2]
                let w_u = bank[3], s_u = bank[4], b_u = bank[5]
                guard w_g.shape == [512, 512], w_u.shape == [512, 512],
                    w_g.dtype == .uint32, w_u.dtype == .uint32,
                    s_g.shape == [512, 16], b_g.shape == [512, 16],
                    s_u.shape == [512, 16], b_u.shape == [512, 16],
                    [s_g, b_g, s_u, b_u].allSatisfy({ $0.dtype == .bfloat16 })
                else { return nil }
                if let known = entries[ObjectIdentifier(w_g)] {
                    // Same gate weight object with other companions: refuse.
                    guard zip(known.inputs, bank[0 ..< 6]).allSatisfy({ $0 === $1 }) else { return nil }
                    continue
                }
                let w = interleave(w_g, w_u, columns: 512)
                let s = interleave(repeated(s_g, count: 2, axis: 1), repeated(s_u, count: 2, axis: 1), columns: 32)
                let b = interleave(repeated(b_g, count: 2, axis: 1), repeated(b_u, count: 2, axis: 1), columns: 32)
                let result = pack([w, s, b])
                guard result.count == 2 else { return nil }
                try checkedEval(result)
                entries[ObjectIdentifier(w_g)] = Entry(inputs: Array(bank[0 ..< 6]), table: result)
            }
            return Bank(stream: .default, entries: entries)
        }

        /// Gate rows `8m ..< 8m + 8` then up rows `8m ..< 8m + 8`, for each m.
        private static func interleave(_ g: MLXArray, _ u: MLXArray, columns: Int) -> MLXArray {
            let a = g.reshaped(64, 1, 8, columns)
            let b = u.reshaped(64, 1, 8, columns)
            let both = concatenated([a, b], axis: 1)
            return both.reshaped(1024, columns).contiguous()
        }
    }

    /// The bank for every layer, packed once and shared by all widths.
    static func residentBank(_ banks: [[MLXArray]], seed: Bank?) throws -> Bank? {
        if let r = lock.withLock({ resident }), banks.allSatisfy({ r.table($0[0 ..< 6]) != nil }) { return r }
        guard let packed = try Bank.pack(banks, reusing: seed) else { return nil }
        lock.withLock { resident = packed }
        return packed
    }

    struct Plan {
        let launch: Launch
        let bank: Bank
        let rows: Int
        let label: String

        /// The layer's packed table for the stock front inputs `a` (`x, w_g,
        /// s_g, b_g, w_u, s_u, b_u, ...`), resolved the same way eagerly and
        /// inside a trace; nil: serve the incumbent launches.
        func bind(_ a: [MLXArray]) -> [MLXArray]? {
            guard a.count >= 7 else { return nil }
            let table = bank.table(a[1 ..< 7])
            Qwen4ExpSharedFragments.note(bound: table != nil, rows: rows, probe: a[0])
            return table
        }

        /// `a`: `x, sums8, w_g, s_g, b_g, w_u, s_u, b_u, w_l, s_l, b_l`; `table`
        /// from `bind`. Returns `[y, yl]`, empty on a shape mismatch.
        func apply(_ a: [MLXArray], table: [MLXArray]) -> [MLXArray] {
            guard a.count == 11, table.count == 2, a[0].shape == [1, rows, 2048], a[0].dtype == .bfloat16,
                a[1].size == rows * 256, a[1].dtype == .float32
            else { return [] }
            let y = launch([a[0], a[1], table[0], table[1], a[8], a[9], a[10]])
            return y.count == 2 ? y : []
        }
    }

    // MARK: - Trace binding log

    /// `DARKBLOOM_QWEN4_SHARED_FRAGMENTS_TRACE_LOG=1`: log every bind, traced
    /// (the trace body runs once per compiled shape) or eager, with counts.
    static let traceLog = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SHARED_FRAGMENTS_TRACE_LOG"] == "1"

    struct BindCounts: Equatable {
        var tracedHits = 0, tracedMisses = 0, eagerHits = 0, eagerMisses = 0
    }
    nonisolated(unsafe) private static var counts = BindCounts()

    static func bindCounts() -> BindCounts { lock.withLock { counts } }

    fileprivate static func note(bound: Bool, rows: Int, probe: MLXArray) {
        guard traceLog else { return }
        // The constant cache declines inside a trace: that is the probe.
        var id: UInt = 0, eager = false
        let traced = _mlx_array_constant_cache_identity(&id, &eager, probe.ctx) == 0 && !eager
        let c = lock.withLock { () -> BindCounts in
            switch (traced, bound) {
            case (true, true): counts.tracedHits += 1
            case (true, false): counts.tracedMisses += 1
            case (false, true): counts.eagerHits += 1
            case (false, false): counts.eagerMisses += 1
            }
            return counts
        }
        let text = "[qwen4-shared-fragments] \(traced ? "traced" : "eager") bind rows \(rows): \(bound ? "hit" : "MISS")"
            + " (traced hits \(c.tracedHits) misses \(c.tracedMisses), eager hits \(c.eagerHits) misses \(c.eagerMisses))\n"
        FileHandle.standardError.write(Data(text.utf8))
    }

    static let source = """
        // One threadgroup: P tiles of eight tokens and G groups of eight gate
        // rows with the same eight up rows. SIMD group `sid` owns original
        // lanes 4 sid ... 4 sid + 3 of every 256-channel step.
        static_assert(W % (8 * P) == 0 && P * G <= 4 && 64 % G == 0, "layout");
        constexpr uint K = 2048u;
        constexpr int Q = 2 * G;
        constexpr int Out = P * Q;
        constexpr uint XT = uint(W) / (8u * uint(P));
        constexpr uint TILES = XT * (64u / uint(G));
        const uint lane = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint id = threadgroup_position_in_grid.z;
        if (id >= TILES) {
          // The incumbent gate logit, one SIMD group per token.
          const uint t = (id - TILES) * 8u + sid;
          if (t < uint(W)) {
            float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            qwen4_qmv_rows<T, 8, 64, PPT2, 2048, 1>(
                x + size_t(t) * 2048u, w_l, s_l, b_l, 0, lane, logit);
            const float r = simd_sum(logit[0]);
            if (lane == 0) { yl[t] = T(r); }
          }
          return;
        }
        const uint xi = (id % XT) * uint(P);
        const uint wi = (id / XT) * uint(Q);
        const uint i = ((lane / 4) & 4) + ((lane / 2) % 4);
        const uint j = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
        using Mat = simdgroup_matrix<float, 8, 8>;
        float2 acc[Out][4] = {};
        #pragma clang loop unroll(disable)
        for (uint k = 0; k < K / 64; k += 4u) {
          uint ax[P][4];
          float4 sm[P];
          uint2 bb[Q];
          float4 coeff[Q];
          _Pragma("clang loop unroll(full)")
          for (int u = 0; u < P; ++u) {
            const uint token = (xi + uint(u)) * 8u + i;
            const size_t at = size_t(token) * K + k * 64u + sid * 32u;
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 4; ++r) ax[u][r] = *(const device uint*)(x + at + uint(r) * 8u + j);
            // The incumbent's eight-value input sums (`sums8`), one per original lane.
            sm[u] = *(const device float4*)(sums8 + (at >> 3u));
          }
          _Pragma("clang loop unroll(full)")
          for (int v = 0; v < Q; ++v) {
            const uint b = ((wi + uint(v)) * (K / 64) + k) * 2u + sid;
            bb[v] = *(const device uint2*)(w + (b * 32u + lane) * 2u);
            coeff[v] = float4(as_type<bfloat4>(*(const device uint2*)(params + (b / 2u) * 8u + j)));
          }
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            Mat A[P], B[Q];
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < P; ++u) {
              const float2 xv = float2(as_type<bfloat2>(ax[u][r]));
              A[u].thread_elements()[0] = xv.x;
              A[u].thread_elements()[1] = xv.y;
            }
            _Pragma("clang loop unroll(full)")
            for (int v = 0; v < Q; ++v) {
              const uint bits = (bb[v][r / 2] >> ((r % 2) * 8)) & 0x00ff00ffu;
              const float2 wv = float2(as_type<half2>(bits | 0x64006400u) - half(1024));
              B[v].thread_elements()[0] = wv.x;
              B[v].thread_elements()[1] = wv.y;
            }
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < P; ++u) {
              _Pragma("clang loop unroll(full)")
              for (int v = 0; v < Q; ++v) {
                Mat D;
                simdgroup_multiply_accumulate(D, A[u], B[v], make_filled_simdgroup_matrix<float, 8, 8>(0.0f));
                const float2 part = float2(D.thread_elements()[0], D.thread_elements()[1]);
                acc[u * Q + v][r] += coeff[v].xz * part + sm[u][r] * coeff[v].yw;
              }
            }
          }
        }
        // Butterfly strides 1 and 2 in registers, then 4, 8 and 16 in lane order.
        threadgroup float2 parts[8 * Out * 32];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < Out; ++r) {
          const float2 lo = acc[r][0] + acc[r][1];
          const float2 hi = acc[r][2] + acc[r][3];
          parts[(sid * Out + r) * 32 + lane] = lo + hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid < uint(P * G)) {
          const uint u = sid / uint(G), q = sid % uint(G);
          float2 gu[2];
          _Pragma("clang loop unroll(full)")
          for (int v = 0; v < 2; ++v) {
            float2 a[8];
            const uint o = u * uint(Q) + 2u * q + uint(v);
            _Pragma("clang loop unroll(full)")
            for (int g = 0; g < 8; g++) a[g] = parts[(uint(g) * uint(Out) + o) * 32u + lane];
            const float2 lo = (a[0] + a[1]) + (a[2] + a[3]);
            const float2 hi = (a[4] + a[5]) + (a[6] + a[7]);
            gu[v] = lo + hi;
          }
          const uint row = (xi + u) * 8u + i;
          const uint col = (wi / 2u + q) * 8u + j;
          _Pragma("clang loop unroll(full)")
          for (int e = 0; e < 2; ++e) {
            const T g = T(gu[0][e]);
            const T sv = Qwen4SharedSigmoid()(g);
            const T gv = g * sv;
            y[size_t(row) * 512u + col + uint(e)] = gv * T(gu[1][e]);
          }
        }
        """

    private static let kernel: MLXFast.MLXFastKernel? = {
        guard let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_shared_frag_front",
            inputNames: ["x", "sums8", "w", "params", "w_l", "s_l", "b_l"],
            outputNames: ["y", "yl"], source: source,
            header: "#include <metal_simdgroup_matrix>\n" + base,
            ensureRowContiguous: true)
    }()

    /// Shapes raced at load: token tiles `p` and row groups `g` per threadgroup.
    static let shapes: [(p: Int, g: Int)] = [(1, 1), (2, 1), (1, 2)]

    static func plan(rows: Int, p: Int, g: Int, bank: Bank) -> Plan? {
        guard enabled, let kernel, p >= 1, g >= 1, p * g <= 4, 64 % g == 0,
            rows > 0, rows % (8 * p) == 0, rows <= 128
        else { return nil }
        let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        let tiles = (rows / (8 * p)) * (64 / g)
        let logitGroups = (rows + 7) / 8
        let launch = kernel.prepare(
            template: [("T", DType.bfloat16), ("W", rows), ("P", p), ("G", g), ("PPT2", logitPacks)],
            grid: (32, 8, tiles + logitGroups), threadGroup: (32, 8, 1),
            outputShapes: [[1, rows, 512], [1, rows, 1]], outputDTypes: [.bfloat16, .bfloat16])
        return Plan(launch: launch, bank: bank, rows: rows, label: "p\(p)g\(g)")
    }
}
