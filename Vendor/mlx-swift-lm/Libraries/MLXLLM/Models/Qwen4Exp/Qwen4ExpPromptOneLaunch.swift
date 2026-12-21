// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Two small products of a 512-token prompt chunk that MLX cuts along K and
/// computes in two launches each: the parts into an fp32 buffer, a barrier, then
/// their sum. Here the SIMD groups of one threadgroup compute the parts of its
/// tiles, hand them over in threadgroup memory and add them in the same launch.
///
/// - `router`: the routed block's gate, 2048 -> 256 BF16, 2 parts
/// - `gate`: the shared expert's gate, 2048 -> 1 (8-bit g64), 32 parts
///
/// Alone on an M5 Max (MLX's two launches against one, warm and behind other
/// reads): router 19.0 to 12.6 and 25.2 to 14.5 us, gate 12.0 to 4.6 and 15.2 to
/// 9.1 us. k and v (four parts) gained nothing this way and keep MLX's launches.
///
/// Same bits: per output the products run over the same ascending K steps from
/// zero (the matrix units' relaxed 16 x 32 x 16 accumulate for the router, the
/// 8 x 8 matrix chain for the one-column gate), and the parts are added in fp32
/// from zero in ascending order and rounded once. Every bank is compared
/// at load with the module's own product on 512 rows; a kind with one differing
/// value, a failed launch or a lost race keeps MLX's launches.
/// `DARKBLOOM_QWEN4_PROMPT_ONE_LAUNCH`: a comma list of kinds (default all), 0: off.
enum Qwen4ExpPromptOneLaunch {
    private enum Kind: String, CaseIterable { case router, gate }

    private static let kinds: Set<String> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PROMPT_ONE_LAUNCH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if raw.isEmpty || ["1", "true", "on", "yes"].contains(raw) {
            return Set(Kind.allCases.map(\.rawValue))
        }
        return Set(raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) })
    }()

    /// The only window served: MLX's number of parts depends on the row count.
    private static let rows = 512
    private static let inputs = 2048

    /// The bank object stays with its entry, so its identity stays its own.
    private struct Entry {
        let kind: Kind
        let bank: Linear
        let arrays: [MLXArray]
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var table = [ObjectIdentifier: Entry]()
    nonisolated(unsafe) private static var stream: StreamOrDevice?

    /// `linear` of one 512-row prompt window, or nil: the caller's own product.
    static func apply(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        guard x.ndim == 3, x.dim(1) == rows, x.dim(0) == 1, x.dim(2) == inputs,
            x.dtype == .bfloat16,
            let entry = lock.withLock({
                stream == StreamOrDevice.default ? table[ObjectIdentifier(linear)] : nil
            })
        else { return nil }
        return launch(entry, x)
    }

    private static func launch(_ entry: Entry, _ x: MLXArray) -> MLXArray {
        let flat = x.reshaped([rows, inputs])
        let y: MLXArray
        switch entry.kind {
        case .router: y = product(flat, weight: entry.arrays[0], parts: 2, tileRows: 2, tileColumns: 2)
        case .gate: y = oneColumn(flat, entry.arrays)
        }
        return y.reshaped([1, rows, -1])
    }

    /// `flat` `[M, K]` times a BF16 bank `[N, K]`, K in `parts`; `[M, N]`. M is a multiple of 16 `tileRows`.
    static func product(
        _ flat: MLXArray, weight: MLXArray, parts: Int, tileRows tm: Int, tileColumns tn: Int
    ) -> MLXArray {
        let (m, k, n) = (flat.dim(0), flat.dim(1), weight.dim(0))
        let threads = 32 * parts * tm * tn
        return tiles(
            [flat, weight],
            template: [
                ("T", DType.bfloat16), ("K", k), ("N", n), ("PARTS", parts), ("TM", tm), ("TN", tn),
            ],
            grid: (threads * (n / (32 * tn)), m / (16 * tm), 1), threadGroup: (threads, 1, 1),
            outputShapes: [[m, n]], outputDTypes: [.bfloat16])[0]
    }

    /// `flat` `[M, 2048]` times the one-row 8-bit bank, 32 parts; `[M, 1]`. M is a multiple of 8.
    static func oneColumn(_ flat: MLXArray, _ bank: [MLXArray]) -> MLXArray {
        let (m, groups) = (flat.dim(0), 8)
        let arrays: [MLXArray] = [flat] + bank
        return column(
            arrays, template: [("T", DType.bfloat16), ("SG", groups)],
            grid: (m / 8 * 32 * groups, 1, 1), threadGroup: (32 * groups, 1, 1),
            outputShapes: [[m, 1]], outputDTypes: [.bfloat16])[0]
    }

    // MARK: Load

    private static func quantized(_ linear: Linear, outputs: Int) -> [MLXArray]? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.globalScale == nil, q.mode == .affine, q.bits == 8, q.groupSize == 64,
            let biases = q.biases, q.weight.dtype == .uint32,
            q.weight.shape == [outputs, inputs / 4], q.scales.dtype == .bfloat16,
            q.scales.shape == [outputs, inputs / 64], biases.dtype == .bfloat16,
            biases.shape == q.scales.shape
        else { return nil }
        return [q.weight, q.scales, biases]
    }

    private static func entry(_ kind: Kind, _ linear: Linear) -> Entry? {
        switch kind {
        case .router:
            guard ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Linear.self),
                linear.bias == nil, linear.weight.dtype == .bfloat16,
                linear.weight.shape == [256, inputs]
            else { return nil }
            return Entry(kind: kind, bank: linear, arrays: [linear.weight])
        case .gate:
            return quantized(linear, outputs: 1).map { Entry(kind: kind, bank: linear, arrays: $0) }
        }
    }

    /// Today's product of a kind: what `apply` replaces at its call site.
    private static func reference(_ entry: Entry, _ x: MLXArray) -> MLXArray {
        entry.kind == .router ? entry.bank(x) : Qwen4ExpAffineQMM.apply(entry.bank, x)
    }

    static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        lock.withLock {
            table = [:]
            stream = nil
        }
        guard !kinds.isDisjoint(with: Kind.allCases.map(\.rawValue)), !layers.isEmpty,
            Qwen4ExpHCPrefillNax.available, Device.defaultDevice().deviceType == .gpu
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let probes = [Float(0.5), 2, 24].enumerated().map { i, scale in
            Qwen4ExpHCPrefillNax.residentProbe(
                [1, rows, inputs], seed: UInt64(9700 + i), scale: scale)
        }
        guard (try? checkedEval(probes)) != nil else { return }
        var next = [ObjectIdentifier: Entry]()
        var notes = [String]()
        for kind in Kind.allCases where kinds.contains(kind.rawValue) {
            let banks: [Linear]
            switch kind {
            case .router: banks = layers.map(\.mlp.gate)
            case .gate: banks = layers.map(\.mlp.sharedExpertGate)
            }
            let served = (try? withError { fault -> [Entry] in
                let entries = banks.compactMap { entry(kind, $0) }
                try fault.check()
                guard entries.count == banks.count, entries.count >= 3 else { return [] }
                for (i, e) in entries.enumerated() {
                    // Every bank on two windows, the first ones on all three.
                    let xs = i < 3 ? probes : [probes[0], probes[1 + i % 2]]
                    try fault.check()
                    guard
                        try Qwen4ExpGDNPrefill.sameBits(
                            xs.map { launch(e, $0) }, xs.map { reference(e, $0) })
                    else {
                        notes.append("\(kind.rawValue) DIFFERENT at bank \(i)")
                        return []
                    }
                }
                try fault.check()
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "prompt \(kind.rawValue) in one launch", outputs: 1
                ) { alternative, i in
                    let e = entries[i * (entries.count / 3)]
                    return [alternative ? launch(e, probes[0]) : reference(e, probes[0])]
                }
                try fault.check()
                return faster ? entries : []
            }) ?? []
            for e in served { next[ObjectIdentifier(e.bank)] = e }
            notes.append("\(kind.rawValue) \(served.count) of \(banks.count)")
        }
        let active = StreamOrDevice.default
        lock.withLock {
            table = next
            stream = active
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(("[qwen4-prompt-one-launch] bit-identical and served: "
                + notes.joined(separator: ", ") + String(format: "; %.0f ms\n", ms)).utf8))
    }

    // MARK: Kernels

    /// TM x TN tiles of 16 rows by 32 columns a threadgroup, PARTS SIMD groups a
    /// tile, one for each K / PARTS columns of the weights.
    private static let tiles = MLXFast.metalKernel(
        name: "qwen4_prompt_one_launch", inputNames: ["x", "w"], outputNames: ["y"],
        source: """
            using Frag = typename BaseNAXFrag::template dtype_frag_t<T>;
            constexpr uint Q = uint(K / PARTS), H = uint(16 * TM), W = uint(32 * TN);
            const uint sg = simdgroup_index_in_threadgroup;
            const uint t = sg / uint(PARTS), part = sg % uint(PARTS);
            const uint dm = (t / uint(TN)) * 16u, dn = (t % uint(TN)) * 32u;
            const uint m0 = threadgroup_position_in_grid.y * H + dm;
            const uint n0 = threadgroup_position_in_grid.x * W + dn;
            const short2 co = BaseNAXFrag::get_coord();
            const uint cx = uint(co.x), cy = uint(co.y);
            NAXTile<float, 1, 2> tile;
            tile.clear();
            const uint from = part * Q;
            #pragma clang loop unroll_count(4)
            for (uint off = from; off < from + Q; off += 16u) {
              Frag a, b[2];
              _Pragma("clang loop unroll(full)") for (uint v = 0; v < 2u; ++v) {
                const vec<T, 4> av = *(const device vec<T, 4>*)(x + (m0 + cy + v * 8u) * uint(K) + off + cx);
                for (uint c = 0; c < 4u; ++c) a[4u * v + c] = av[c];
                _Pragma("clang loop unroll(full)") for (uint l = 0; l < 2u; ++l) {
                  const vec<T, 4> bv = *(const device vec<T, 4>*)(w + (n0 + l * 16u + cy + v * 8u) * uint(K) + off + cx);
                  for (uint c = 0; c < 4u; ++c) b[l][4u * v + c] = bv[c];
                }
              }
              BaseNAXFrag::mma(tile.frag_at(0, 0), tile.frag_at(0, 1), a, metal::bool_constant<false>{},
                  b[0], b[1], metal::bool_constant<true>{});
            }
            // Parts 1 ... PARTS - 1 of the whole threadgroup, H rows of W columns each.
            threadgroup float park[(PARTS - 1) * 16 * TM * 32 * TN];
            if (part > 0u) {
              _Pragma("clang loop unroll(full)") for (uint l = 0; l < 2u; ++l)
              _Pragma("clang loop unroll(full)") for (uint v = 0; v < 2u; ++v) {
                const uint at = ((part - 1u) * H + dm + cy + v * 8u) * W + dn + l * 16u + cx;
                thread const auto& f = tile.frag_at(0, l);
                *(threadgroup float4*)(park + at) = float4(f[4u * v], f[4u * v + 1u], f[4u * v + 2u], f[4u * v + 3u]);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (part == 0u) {
              _Pragma("clang loop unroll(full)") for (uint l = 0; l < 2u; ++l)
              _Pragma("clang loop unroll(full)") for (uint v = 0; v < 2u; ++v) {
                const uint r = cy + v * 8u, c = l * 16u + cx;
                thread const auto& f = tile.frag_at(0, l);
                float4 sum = 0.0f + float4(f[4u * v], f[4u * v + 1u], f[4u * v + 2u], f[4u * v + 3u]);
                _Pragma("clang loop unroll(full)") for (uint q = 0; q < uint(PARTS - 1); ++q)
                  sum += *(const threadgroup float4*)(park + (q * H + dm + r) * W + dn + c);
                *(device vec<T, 4>*)(y + (m0 + r) * uint(N) + n0 + c) = vec<T, 4>(sum);
              }
            }
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)

    /// One output column: 8 rows a threadgroup, whose SG SIMD groups share the 32
    /// parts of 64 weights (`CBv2Qwen4HCInjectDirect`'s chain with one live column).
    private static let column = MLXFast.metalKernel(
        name: "qwen4_prompt_one_launch_column", inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
            constexpr int K = 2048, P = 32, EACH = P / SG;
            const uint sg = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup;
            const short lane = short(l), qid = lane / 4;
            const short fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
            threadgroup float park[P * 8];
            const uint row0 = threadgroup_position_in_grid.x * 8u;
            const device T* xr = x + size_t(row0 + uint(fm)) * size_t(K) + size_t(fn);
            const device uchar* wb = (const device uchar*)w;
            for (int e = 0; e < EACH; e++) {
              const int part = int(sg) * EACH + e, k0 = part * 64;
              const float s = float(scales[part]), b = float(biases[part]);
              float2 C = float2(0.0f);
              _Pragma("clang loop unroll(full)")
              for (int kk = 0; kk < 64; kk += 8) {
                const int k = k0 + kk;
                const float2 A = float2(float(xr[k]), float(xr[k + 1]));
                float2 B = float2(0.0f);
                if (fn == 0) B[0] = float(static_cast<T>(s * float(wb[k + int(fm)]) + b));
                mat_t Am, Bm, Cm, Dm;
                reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
                reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
                reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
                simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
                C = reinterpret_cast<thread float2&>(Dm.thread_elements());
              }
              if (fn == 0) park[part * 8 + int(fm)] = C[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && l < 8u) {
              float total = 0.0f;
              for (int p = 0; p < P; p++) total += park[p * 8 + int(l)];
              y[row0 + l] = static_cast<T>(total);
            }
            """,
        header: "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
        ensureRowContiguous: true)
}
