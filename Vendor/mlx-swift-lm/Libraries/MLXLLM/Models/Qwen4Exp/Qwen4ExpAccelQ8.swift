// Copyright © 2026 Eigen Labs.
//
// Wide 8-bit projections on the GPU's matrix units, with the fragment kernel's bf16 output.
//
// Built on e01579ff (4-factor allowance + CHAIN FMA redo) with:
// - Runtime cooperative-tensor layout probe (`geometry`/`fits`) selecting 4-column (`uint4` 16B packed
//   scale/bias loads) or 2-column vector loads per device (`8ae9192d`).
// - 16-byte packed `(4 scales, 4 biases)` coefficient table halving inner-loop load instructions with identical storage.
// - Single-writer, barrier-free `redo` with `SPAN=4` linear row-major column-outer dispatch (`a1bc0abb`)
//   combined with e01579ff's `CHAIN` FMA path (`if (every != 0xffffffffu)`).
// - Clean row padding (`LIVE_ROWS - 1`) in `rows` and raced `P=112` (`16x32`) vs `P=128` (`64x32`) at `W=104`.
// - Fused HC `WideUp` (`256x8192`, `K=256`, `LIM=16`) bank and linear-dispatch `CHAIN` FMA redo for `W >= 32`,
//   cold-raced strictly across all 80 mixers (`cutoff: 0.96`).
//
// Kill switches:
//   `DARKBLOOM_QWEN4_WIDE_Q8_ACCEL=0|three`
//   `DARKBLOOM_QWEN4_WIDE_Q8_ACCEL_HC_UP=0`
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelQ8 {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    private static let mode = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_ACCEL"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let enabled = !["0", "false", "off", "no"].contains(mode)
    static let three = mode == "three"
    static let hcUpEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_Q8_ACCEL_HC_UP")

    /// One projection's immutable tables, made once at load.
    struct Table {
        let scales, biases: MLXArray
        let codes: MLXArray  // [N, K] int8: the codes less 128
        let pairs: MLXArray  // [N / 32][K / 64][8 groups of (4 scales, 4 biases)] bf16 (16B packed)
        let caps: MLXArray   // [N][K / block norms of s q + b, K / 64 norms of s (q - 128), K / 64 |b|, K / 64 |b + 128 s|] bf16
    }

    /// Columns that share one norm in the allowance: 4, 8 or 64.
    private static let block = 64
    /// Factors a row or a column brings to the allowance: 4 per 64-column group (`128` for K=2048, `16` for K=256).
    private static func factors(_ k: Int) -> Int { k / block + 3 * (k / 64) }

    /// nil when a coefficient is outside the range the allowance was derived for.
    static func makeTable(weight: MLXArray, scales: MLXArray, biases: MLXArray, k: Int, n: Int) throws -> Table? {
        guard k >= 256, k % 256 == 0, n % 32 == 0, weight.shape == [n, k / 4], weight.dtype == .uint32,
            scales.shape == [n, k / 64], biases.shape == scales.shape,
            scales.dtype == .bfloat16, biases.dtype == .bfloat16
        else { return nil }
        func within(_ a: MLXArray) -> MLXArray {
            let size: MLXArray = abs(a.asType(.float32))
            return all((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256))))
        }
        let lim = factors(k)
        let inside = within(scales) .&& within(biases)
        let out = columns(
            [weight, scales, biases], template: [("K", k), ("N", n), ("LIM", lim)],
            grid: (k / 64, n, 1), threadGroup: (k / 64, 1, 1),
            outputShapes: [[n, k], [n / 32, k / 64, 64], [n, lim]],
            outputDTypes: [.int8, .bfloat16, .bfloat16])
        guard out.count == 3 else { return nil }
        try checkedEval(out + [inside])
        guard inside.item(Bool.self) else { return nil }
        return Table(scales: scales, biases: biases, codes: out[0], pairs: out[1], caps: out[2])
    }

    struct Plan {
        let w: Int, k: Int, n: Int
        let columns: Int
        let label: String
        let rows, product, redo: Launch

        func callAsFunction(_ x: MLXArray, _ t: Table) -> MLXArray? {
            guard x.dtype == .bfloat16, x.shape == [1, w, k] else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            return redo([x, t.codes, t.scales, t.biases, p[1], p[0]]).first
        }
    }

    // MARK: Serving

    /// The GDN input projection and the attention query (exact e01579ff shapes & widths).
    static let shapes = [[2048, 12_352], [2048, 8192]]
    static let widths = [32, 64, 96, 104, 128]

    private struct Site {
        let linear: QuantizedLinear  // held, so that its identity stays its own
        let key: Qwen4ExpWideWindow.MatrixBank.Key
        let table: Table
        let stream: StreamOrDevice
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var sites = [ObjectIdentifier: Site]()
    nonisolated(unsafe) private static var plans = [[Int]: Plan]()
    nonisolated(unsafe) private static var geomCache = [[Int]: (Int, Int)?]()

    static func reset() {
        lock.withLock {
            sites.removeAll()
            plans.removeAll()
            geomCache.removeAll()
        }
    }
    static func plans(_ w: Int, k: Int, n: Int) -> Bool { lock.withLock { plans[[w, k, n]] != nil } }

    /// The projection of a wide window, or nil: the caller's present kernel serves.
    static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> MLXArray? {
        guard enabled, let (site, plan) = lock.withLock({ () -> (Site, Plan)? in
            guard let site = sites[ObjectIdentifier(q)], let plan = plans[[x.dim(1), k, n]] else { return nil }
            return (site, plan)
        }), site.stream == .default else { return nil }
        if let id = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, biases), id != site.key { return nil }
        guard let y = plan(x, site.table) else { return nil }
        Qwen4ExpServedLog.note(.q8, three ? "matrix units, three integers" : "matrix units", (k, n, x.dim(1)))
        return y
    }

    /// Observe cooperative-tensor element ownership on the active device before
    /// selecting 4-column vs 2-column vector loads and exact per-thread capacity.
    static func geometry(_ mt: Int, _ nt: Int, _ sg: Int, _ k: Int) -> (Int, Int)? {
        let cacheKey = [mt, nt, sg, k, three ? 1 : 0]
        if let cached = lock.withLock({ geomCache[cacheKey] }) { return cached }
        let limit = max(mt, 16) * nt / (32 * sg)
        let count = 32 * sg
        let lim = factors(k)
        let result: (Int, Int)? = try? withError { fault -> (Int, Int)? in
            let fn = three ? layoutThree : layoutMixed
            let args = [
                MLXArray.zeros([mt, k], dtype: .int8),
                MLXArray.zeros([2 * mt, k], dtype: three ? .int8 : .bfloat16),
                MLXArray.zeros([mt, lim], dtype: .bfloat16),
                MLXArray.zeros([nt, k], dtype: .int8),
                MLXArray.zeros([nt, lim], dtype: .bfloat16),
            ]
            let out = fn(
                args,
                template: [("K", k), ("W", mt), ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", limit), ("LIM", lim)],
                grid: (count, 1, 1), threadGroup: (count, 1, 1),
                outputShapes: [[count, limit + 1]], outputDTypes: [.uint32])
            try fault.check()
            guard out.count == 1 else { return nil }
            try checkedEval(out)
            try fault.check()
            let data = out[0].asArray(UInt32.self)
            guard data.count == count * (limit + 1) else { return nil }
            let capacity = Int(data[0])
            guard capacity > 0, capacity <= limit else { return nil }
            for cols in [4, 2] where capacity % cols == 0 {
                if fits(data, count, limit + 1, capacity, mt * nt, cols) { return (capacity, cols) }
            }
            return nil
        }
        lock.withLock { geomCache[cacheKey] = result }
        return result
    }

    /// Accept only an exact partition of the tile where every live vector is
    /// aligned, fully active, and contiguous on a single row.
    static func fits(
        _ data: [UInt32], _ count: Int, _ strideSize: Int,
        _ capacity: Int, _ size: Int, _ cols: Int
    ) -> Bool {
        guard cols == 2 || cols == 4, capacity > 0, capacity % cols == 0,
            capacity < strideSize, count > 0, size > 0, size % cols == 0,
            data.count == strideSize * count
        else { return false }
        var seen = [Bool](repeating: false, count: size / cols)
        for thread in 0 ..< count {
            let j = thread * strideSize
            guard data[j] == UInt32(capacity) else { return false }
            for i in stride(from: j + 1, to: j + 1 + capacity, by: cols) {
                let first = data[i]
                if first == .max {
                    for u in 1 ..< cols where data[i + u] != .max { return false }
                    continue
                }
                let base = Int(first)
                guard base < size, base % cols == 0, !seen[base / cols] else { return false }
                for u in 1 ..< cols where data[i + u] != first + UInt32(u) { return false }
                seen[base / cols] = true
            }
        }
        return seen.allSatisfy { $0 }
    }

    /// Tile rows, tile columns and SIMD groups of one product (e01579ff defaults).
    static func tile(_ w: Int) -> (Int, Int, Int) {
        switch w {
        case 24: (24, 16, 1)
        case 32: (32, 16, 1)
        case 64, 96: (32, 32, 1)
        default: (64, 32, 2)
        }
    }

    static func rowsLaunched(_ w: Int) -> Int { w == 104 ? 128 : w }

    /// Tile specs per served width: exact e01579ff tiles, plus P=112 (16x32) raced
    /// strictly against P=128 (64x32) at W=104 (cutoff 0.97).
    static func tileSpecs(w: Int) -> [(p: Int, mt: Int, nt: Int, sg: Int, label: String)] {
        switch w {
        case 32: return [(32, 32, 16, 1, "32x16")]
        case 64: return [(64, 32, 32, 1, "32x32")]
        case 96: return [(96, 32, 32, 1, "32x32")]
        case 104: return [(128, 64, 32, 2, "p128_64x32"), (112, 16, 32, 1, "p112_16x32")]
        case 128: return [(128, 64, 32, 2, "64x32")]
        default:
            let p = rowsLaunched(w), (mt, nt, sg) = tile(p)
            return [(p, mt, nt, sg, "\(mt)x\(nt)")]
        }
    }

    static func makePlan(w: Int, k: Int, n: Int) -> Plan? {
        guard let spec = tileSpecs(w: w).first else { return nil }
        return makePlan(w: w, k: k, n: n, p: spec.p, mt: spec.mt, nt: spec.nt, sg: spec.sg, label: spec.label)
    }

    static func makePlan(
        w: Int, k: Int, n: Int, p: Int, mt: Int, nt: Int, sg: Int, label: String
    ) -> Plan? {
        let span = n >= 2048 ? 4 : 2
        let rsg = k >= 2048 ? 8 : 1
        let lim = factors(k)
        guard p >= w, p % mt == 0, n % nt == 0, n % 32 == 0, k >= 256, k % 256 == 0 else { return nil }
        guard let (capacity, cols) = geometry(mt, nt, sg, k) else { return nil }
        let prodKernel: MLXFast.MLXFastKernel = three
            ? (cols == 4 ? productThree4 : productThree2)
            : (cols == 4 ? productMixed4 : productMixed2)
        let chunks = (n + 32 * span - 1) / (32 * span)
        return Plan(
            w: w, k: k, n: n, columns: cols, label: "\(label)_c\(cols)_s\(span)",
            rows: (three ? rowsThree : rowsMixed).prepare(
                template: [("W", p), ("K", k), ("LIVE_ROWS", w), ("RSG", rsg), ("LIM", lim)],
                grid: (p * 32 * rsg, 1, 1), threadGroup: (32 * rsg, 1, 1),
                outputShapes: [[p, k], three ? [2, p, k] : [p, k], [p, k / 64, 2], [p, lim]],
                outputDTypes: [.int8, three ? .int8 : .bfloat16, .float32, .bfloat16]),
            product: prodKernel.prepare(
                template: [("K", k), ("N", n), ("W", p), ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", capacity), ("LIM", lim)],
                grid: (32 * sg * (p / mt), n / nt, 1), threadGroup: (32 * sg, 1, 1),
                outputShapes: [[1, p, n], [p, n / cols]], outputDTypes: [.bfloat16, .uint8]),
            redo: redoKernel.prepare(
                template: [("K", k), ("N", n), ("W", w), ("SPAN", span), ("COLS", cols)],
                grid: (32 * w * chunks, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16]))
    }

    /// Builds the tables, compares every layer at every width with the kernel that serves it now, bit for bit, and keeps
    /// a width where it is also faster. Any failure leaves the shape or the width to that kernel.
    static func prepare(
        _ all: [(QuantizedLinear, MLXArray)], k: Int, n: Int, widths served: [Int],
        incumbent: (Int) -> (([MLXArray]) -> [MLXArray])?
    ) {
        guard enabled, shapes.contains([k, n]), !all.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        func say(_ text: String) {
            FileHandle.standardError.write(Data("[qwen4-accel-q8] \(k)x\(n) layers=\(all.count) \(text)\n".utf8))
        }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (all.count + 4) * n * (k + k / 4) <= cap / 10 * 8 else { return say("no room") }
        let made: [ObjectIdentifier: Site]? = try? withError { fault -> [ObjectIdentifier: Site]? in
            var made = [ObjectIdentifier: Site]()
            for (q, b) in all {
                guard let key = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, b),
                    let table = try makeTable(weight: q.weight, scales: q.scales, biases: b, k: k, n: n) else { return nil }
                try fault.check()
                made[ObjectIdentifier(q)] = Site(linear: q, key: key, table: table, stream: .default)
            }
            return made
        }
        guard let made, made.count == all.count else { return say("no table: a layer is outside the checked range") }
        var kept = [[Int]: Plan]()
        for w in widths where served.contains(w) {
            guard let now = incumbent(w) else {
                say("W=\(w) -> not tried: no present kernel")
                continue
            }
            let xs = probes(w: w, k: k)
            let evalOK = (try? withError { f -> Bool in try checkedEval(xs); try f.check(); return true }) ?? false
            guard evalOK else { say("W=\(w) -> probe eval failed"); continue }
            func want(_ i: Int, _ x: MLXArray) -> [MLXArray] { now([x, all[i].0.weight, all[i].0.scales, all[i].1]) }

            var bestPlan: Plan? = nil
            var notes = [String]()
            for spec in tileSpecs(w: w) {
                guard let plan = makePlan(
                    w: w, k: k, n: n, p: spec.p, mt: spec.mt, nt: spec.nt, sg: spec.sg, label: spec.label)
                else {
                    notes.append("\(spec.label):no-layout")
                    continue
                }
                func got(_ plan: Plan, _ i: Int, _ x: MLXArray) -> [MLXArray] {
                    made[ObjectIdentifier(all[i].0)].flatMap { plan(x, $0.table) }.map { [$0] } ?? []
                }
                var differs = ""
                let prior = bestPlan
                let raceLabel = prior == nil
                    ? "wide Q8 accel\(w) \(k)x\(n)"
                    : "wide Q8 accel\(w) \(k)x\(n) \(spec.label)"
                let cutoff = prior == nil ? 0.985 : 0.97
                let wins = (try? withError { fault -> Bool in
                    for i in all.indices {
                        for (j, x) in xs.enumerated() {
                            guard let a = got(plan, i, x).first, let b = want(i, x).first else {
                                differs = "no output"; return false
                            }
                            let same = arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                            try checkedEval(same)
                            try fault.check()
                            guard same.item(Bool.self) else { differs = "layer \(i) input \(j) differs"; return false }
                        }
                    }
                    return try Qwen4ExpKernelChoice.preferAlternative(
                        raceLabel, outputs: 4, timeGraphConstruction: false, trials: 12, cutoff: cutoff
                    ) { alt, t in
                        (0 ..< 4).flatMap { j -> [MLXArray] in
                            let i = (4 * t + j) % all.count
                            if alt { return got(plan, i, xs[j % 2]) }
                            if let prior { return got(prior, i, xs[j % 2]) }
                            return want(i, xs[j % 2])
                        }
                    }
                }) ?? false
                if wins { bestPlan = plan }
                notes.append("\(plan.label):" + (wins ? "won" : (differs.isEmpty ? "slower" : differs)))
            }
            if let bestPlan { kept[[w, k, n]] = bestPlan }
            say("W=\(w) \(three ? "three integers" : "mixed") [\(notes.joined(separator: ", "))] -> \(bestPlan.map { "serves (\($0.label))" } ?? "present kernel stays")")
        }
        guard !kept.isEmpty else { return }
        lock.withLock { sites.merge(made) { $1 }; plans.merge(kept) { $1 } }
    }

    /// Plain values, values with a few large columns, sizes spread over 2^24, and an offset with empty groups.
    private static func probes(w: Int, k: Int) -> [MLXArray] {
        func normal(_ i: Int) -> MLXArray { MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5751_AC00 + w * 8 + i))) }
        func pick(_ i: Int, _ shape: [Int]) -> MLXArray { MLXRandom.uniform(0.0 ..< 1.0, shape, key: MLXRandom.key(UInt64(0x5751_AD00 + w * 8 + i))) }
        let plain: MLXArray = normal(0) * Float(0.25)
        let peaks: MLXArray = which(pick(1, [1, 1, k]) .< Float(0.004), Float(64), Float(1))
        let spread: MLXArray = exp(pick(2, [1, w, k]) * Float(16.6) - Float(11))
        let filled: MLXArray = repeated(which(pick(3, [1, w, k / 64]) .< Float(0.2), Float(0), Float(1)), count: 64, axis: 2)
        return [plain, normal(1) * peaks, normal(2) * spread, (normal(3) + Float(1.5)) * filled].map { contiguous($0.asType(.bfloat16)) }
    }

    // MARK: Kernels

    private static func header(_ three: Bool) -> String {
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n"
            + "using namespace mpp::tensor_ops;\n#define THREE \(three ? 1 : 0)\n#define REST 252.0f\n#define BLK \(block)\n"
    }
    private static func layoutKernel(_ three: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: three ? "qwen4_accel_q8_coords_3" : "qwen4_accel_q8_coords_2",
            inputNames: ["top", "rest", "lim", "w", "cl"], outputNames: ["result"],
            source: layoutSource, header: header(three), ensureRowContiguous: true)
    }
    private static func rowsKernel(_ three: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_rows_\(three ? 3 : 2)", inputNames: ["x"], outputNames: ["top", "rest", "grp", "lim"],
            source: rowsSource, header: header(three), ensureRowContiguous: true)
    }
    private static func productKernel(_ three: Bool, _ cols: Int) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_product_\(three ? 3 : 2)_\(cols)",
            inputNames: ["top", "rest", "grp", "lim", "w", "co", "cl"],
            outputNames: ["y", "mask"], source: productSource,
            header: header(three) + "#define PROJ_WIDTH \(cols)\n", ensureRowContiguous: true)
    }
    private static let layoutThree = layoutKernel(true), layoutMixed = layoutKernel(false)
    private static let rowsThree = rowsKernel(true), rowsMixed = rowsKernel(false)
    private static let productThree4 = productKernel(true, 4), productThree2 = productKernel(true, 2)
    private static let productMixed4 = productKernel(false, 4), productMixed2 = productKernel(false, 2)
    private static let redoKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_redo", inputNames: ["x", "w", "sc", "bi", "mask", "y1"], outputNames: ["y"],
        source: redoSource, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static let layoutSource = """
        const uint m0 = threadgroup_position_in_grid.x * uint(MT), n0 = threadgroup_position_in_grid.y * uint(NT);
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> H(const_cast<device int8_t*>(top) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
        #if THREE
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> L(const_cast<device int8_t*>((const device int8_t*)rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> R(const_cast<device int8_t*>((const device int8_t*)rest) + (m0 + uint(W)) * uint(K), dextents<int32_t, 2>(K, MT));
        #else
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
        #endif
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(w) + n0 * uint(K), dextents<int32_t, 2>(K, NT));
        constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<SG>> op;
        auto h0 = H.template slice<64, MT>(0, 0); auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
        auto ih = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
        #if THREE
        auto il = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
        #else
        auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
        #endif
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * uint(LIM), dextents<int32_t, 2>(LIM, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl) + n0 * uint(LIM), dextents<int32_t, 2>(LIM, NT));
        constexpr auto small = matmul2d_descriptor(MT, NT, LIM, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroups<SG>> bop;
        auto ps = P.template slice<LIM, MT>(0, 0); auto zs = Z.template slice<LIM, NT>(0, 0);
        auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
        const uint tid = simdgroup_index_in_threadgroup * 32u + thread_index_in_simdgroup;
        const uint j = tid * (1u + CAP);
        const uint len = ih.get_capacity();
        const bool sizeOK = len <= CAP && il.get_capacity() == len && ib.get_capacity() == len;
        result[j] = sizeOK ? len : 0u;
        for (ushort z = 0; z < CAP; ++z) {
          uint v = 0xffffffffu;
          if (sizeOK && z < len) {
            const bool valid = ih.is_valid_element(z);
            if (valid != il.is_valid_element(z) || valid != ib.is_valid_element(z)) {
              v = 0xfffffffeu;
            } else if (valid) {
              const auto a = ih.get_multidimensional_index(z);
              const auto b = il.get_multidimensional_index(z);
              const auto d = ib.get_multidimensional_index(z);
              const bool same = a[0] == b[0] && a[1] == b[1] && a[0] == d[0] && a[1] == d[1];
              v = same && uint(a[0]) < NT && uint(a[1]) < MT ? uint(a[1]) * NT + uint(a[0]) : 0xfffffffeu;
            }
          }
          result[j + 1u + z] = v;
        }
        """

    /// Load only. 16-byte packed (4 scales, 4 biases) pairs and e01579ff 4-factor allowance caps.
    private static let columns = MLXFast.metalKernel(
        name: "qwen4_accel_q8_columns", inputNames: ["w", "sc", "bi"], outputNames: ["codes", "pairs", "caps"],
        source: """
            const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y;
            const uint at = ((n >> 5u) * uint(K / 64) + g) * 64u + ((n & 28u) << 1u) + (n & 3u);
            const bfloat s0 = sc[n * uint(K / 64) + g], b0 = bi[n * uint(K / 64) + g];
            pairs[at] = s0; pairs[at + 4u] = b0;
            const float s = float(s0), b = float(b0), shifted = fma(s, 128.0f, b), square = float(BLK) * shifted * shifted;
            device bfloat* c = caps + n * uint(LIM);
            int whole = 0;
            for (uint h = 0; h < uint(64 / BLK); ++h) {
                int s1 = 0, s2 = 0;
                for (uint i = 0; i < uint(BLK / 4); ++i) {
                    const uint word = n * uint(K / 4) + g * 16u + h * uint(BLK / 4) + i, v = w[word] ^ 0x80808080u;
                    ((device uint*)codes)[word] = v;
                    const int4 q = int4(as_type<char4>(v));
                    s1 += q.x + q.y + q.z + q.w; s2 += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
                }
                whole += s2;
                const float own = s * s * float(s2);
                const float both = own + 2.0f * s * shifted * float(s1) + square;
                const float norm = sqrt(max(both, 0.0f) + 0x1p-20f * (own + square)) * (1.0f + 0x1p-20f);
                c[g * uint(64 / BLK) + h] = as_type<bfloat>(ushort((as_type<uint>(norm) + 0xffffu) >> 16));
            }
            const float rest = sqrt(s * s * float(whole)) * (1.0f + 0x1p-20f), level = metal::abs(shifted) * (1.0f + 0x1p-20f);
            c[uint(K / BLK) + g] = as_type<bfloat>(ushort((as_type<uint>(rest) + 0xffffu) >> 16));
            c[uint(K / BLK + K / 64) + g] = bfloat(metal::abs(b));
            c[uint(K / BLK + K / 32) + g] = as_type<bfloat>(ushort((as_type<uint>(level) + 0xffffu) >> 16));
            """,
        header: "using namespace metal;\n#define BLK \(block)\n", ensureRowContiguous: true)

    /// x as bytes, each group's sum and unit, and e01579ff 4-factor row allowance.
    /// Padded rows (`m >= LIVE_ROWS`) repeat row `LIVE_ROWS - 1` cleanly.
    private static let rowsSource = """
        const uint m = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
        for (uint kk = 0; kk < uint(K / (256 * RSG)); ++kk) {
          const uint col = (kk * uint(RSG) + sid) * 256u + lane * 8u;
          const uint4 raw = *(const device uint4*)(x + min(m, uint(LIVE_ROWS - 1)) * uint(K) + col);
          const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
          const float4 aa = abs(a), ab = abs(b);
          float gm = max(max(max(aa.x, aa.y), max(aa.z, aa.w)), max(max(ab.x, ab.y), max(ab.z, ab.w)));
          gm = max(gm, simd_shuffle_xor(gm, 1)); gm = max(gm, simd_shuffle_xor(gm, 2)); gm = max(gm, simd_shuffle_xor(gm, 4));
          const int ex = int(as_type<uint>(gm) >> 23) - 127;
          const bool usable = gm == 0.0f || (ex > -40 && ex < 60), some = usable && gm != 0.0f;
          const float up = some ? as_type<float>(uint(6 - ex + 127) << 23) : 0.0f, unit = some ? as_type<float>(uint(ex - 6 + 127) << 23) : 0.0f;
        #if THREE
          const float4 fa = rint(a * (up * 0x1p15f)), fb = rint(b * (up * 0x1p15f));
          const float fine = unit * 0x1p-15f;
          int4 ia = int4(fa), ib = int4(fb);
          const int4 ra = ((ia + 128) & 255) - 128, rb = ((ib + 128) & 255) - 128; ia = (ia - ra) >> 8; ib = (ib - rb) >> 8;
          const int4 qa = ((ia + 128) & 255) - 128, qb = ((ib + 128) & 255) - 128; ia = (ia - qa) >> 8; ib = (ib - qb) >> 8;
          *(device char4*)(top + m * uint(K) + col) = char4(ia); *(device char4*)(top + m * uint(K) + col + 4u) = char4(ib);
          *(device char4*)((device int8_t*)rest + m * uint(K) + col) = char4(qa); *(device char4*)((device int8_t*)rest + m * uint(K) + col + 4u) = char4(qb);
          *(device char4*)((device int8_t*)rest + (m + uint(W)) * uint(K) + col) = char4(ra); *(device char4*)((device int8_t*)rest + (m + uint(W)) * uint(K) + col + 4u) = char4(rb);
          const float4 la = a - fa * fine, lb = b - fb * fine;
        #else
          const float4 fa = min(rint(a * up), 127.0f), fb = min(rint(b * up), 127.0f);
          *(device char4*)(top + m * uint(K) + col) = char4(int4(fa)); *(device char4*)(top + m * uint(K) + col + 4u) = char4(int4(fb));
          const float4 la = a - fa * unit, lb = b - fb * unit;
          ((device bfloat4*)(rest + m * uint(K) + col))[0] = bfloat4(la); ((device bfloat4*)(rest + m * uint(K) + col))[1] = bfloat4(lb);
        #endif
        #define LSB(v) (isinf(v) ? INFINITY : as_type<float>((as_type<uint>(v) >> 23) << 23))
        #define UP16(v) as_type<bfloat>(ushort((as_type<uint>(v) + 0xffffu) >> 16))
        #define RED8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
        #define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));
          const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          constexpr int B = BLK < 8 ? BLK : 8, Parts = 8 / B;
          float sq[Parts] = {}, pre[Parts] = {};
          float s = 0.0f, mass = 0.0f, low = INFINITY, walkP = 0.0f, walkT = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) {
            sq[j / B] = fma(v[j], v[j], sq[j / B]); s = j == 0 ? v[0] : s + v[j]; mass += abs(v[j]); low = v[j] == 0.0f ? low : min(low, abs(v[j]));
            const float cap = LSB(low) * 131072.0f; const bool deep = low > 0x1p-100f;
            if (j != 0 && !(mass * 256.0f < cap && deep)) {
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h <= j / B; ++h) pre[h] += sqrt(sq[h]) + 0x1p-60f;
              walkP += abs(s);
            }
            if (j != 0 && !(mass * 1.01f < cap && deep)) walkT += abs(s);
          }
          const uint step = kk * uint(RSG) + sid, steps = uint(K / 256);
          const float count = float(steps - max(step, 1u) + 4u), grow = 1.0f + 0x1p-10f;
          float along = abs(s), total = s;
          const float4 ea = abs(la), eb = abs(lb);
          float rmass = (ea.x + ea.y + ea.z + ea.w) + (eb.x + eb.y + eb.z + eb.w), rsq = dot(la, la) + dot(lb, lb);
          RED8(total) RED8(along) RED8(walkP) RED8(walkT) RED8(mass) RED8(rmass) RED8(rsq) LOW8(low)
          const bool sumExact = mass == 0.0f || (mass * 1.01f < LSB(low) * 131072.0f && low > 0x1p-100f);
        #if BLK == 64
          float ao = fma(sqrt(sq[0]) + 0x1p-60f, count, pre[0]); ao *= ao; RED8(ao)
          if ((lane & 7u) == 0u) lim[m * uint(LIM) + (col >> 6u)] = UP16(usable ? sqrt(ao) * grow : 0.0f);
        #else
          _Pragma("clang loop unroll(full)")
          for (int h = 0; h < Parts; ++h) lim[m * uint(LIM) + (col + uint(h * B)) / uint(B)] = UP16(usable ? fma(sqrt(sq[h]) + 0x1p-60f, count, pre[h]) * grow : 0.0f);
        #endif
        #if THREE
          float gsq = dot(a, a) + dot(b, b); RED8(gsq)
          const float left = 0x1p24f * (rmass == 0.0f ? 0.0f : sqrt(rsq) + 0x1p-58f) + 0x1p-10f * (sqrt(gsq) + 0x1p-60f), scaled = unit * 0x1p-7f;
        #else
          const float left = rmass == 0.0f ? 0.0f : REST * (sqrt(rsq) + 0x1p-58f), scaled = unit;
        #endif
          if ((lane & 7u) == 0u) {
            const uint g = col >> 6u, at = m * uint(LIM) + uint(K / BLK) + g;
            ((device float2*)grp)[m * uint(K / 64) + g] = float2(usable ? total : NAN, scaled);
            lim[at] = UP16(usable ? left * grow : 0.0f);
            lim[at + uint(K / 64)] = UP16(usable ? (2.0f * along + walkP + walkT) * grow : 0.0f);
            lim[at + uint(K / 32)] = UP16(usable ? ((THREE ? 4.0f : 3.0f) * abs(total) + (sumExact ? 0.0f : abs(total) + 2.0f * along + walkT)) * grow : 0.0f);
          }
        }
        """

    /// The accelerator product, the allowance, and one bit per output that has to be recomputed.
    private static let productSource = """
        #if PROJ_WIDTH == 4
        using BVec = bfloat4; using FVec = float4; using IVec = int4; using MaskVec = bool4;
        #define PROJ_ITEMS(v) v[4*c], v[4*c+1], v[4*c+2], v[4*c+3]
        #else
        using BVec = bfloat2; using FVec = float2; using IVec = int2; using MaskVec = bool2;
        #define PROJ_ITEMS(v) v[2*c], v[2*c+1]
        #endif
        const uint m0 = threadgroup_position_in_grid.x * uint(MT), n0 = threadgroup_position_in_grid.y * uint(NT);
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> H(const_cast<device int8_t*>(top) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
        #if THREE
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> L(const_cast<device int8_t*>((const device int8_t*)rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> R(const_cast<device int8_t*>((const device int8_t*)rest) + (m0 + uint(W)) * uint(K), dextents<int32_t, 2>(K, MT));
        #else
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
        #endif
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(w) + n0 * uint(K), dextents<int32_t, 2>(K, NT));
        constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<SG>> op;
        auto h0 = H.template slice<64, MT>(0, 0); auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
        auto ih = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
        #if THREE
        auto il = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
        auto ir = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
        #else
        auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
        #endif
        constexpr uint C = uint(CAP);
        FVec tot[C / PROJ_WIDTH]; ushort mi[C / PROJ_WIDTH], ni[C / PROJ_WIDTH]; bool on[C / PROJ_WIDTH];
        FVec run[C / PROJ_WIDTH];
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / PROJ_WIDTH; ++c) {
          const bool valid = ih.is_valid_element(uint16_t(PROJ_WIDTH * c));
          tot[c] = 0; on[c] = valid; ni[c] = 0; mi[c] = 0;
          if (valid) {
            const auto at = ih.get_multidimensional_index(uint16_t(PROJ_WIDTH * c));
            ni[c] = ushort(at[0]); mi[c] = ushort(at[1]);
          }
          run[c] = 0;
        }
        _Pragma("clang loop unroll(disable)")
        for (int g = 0; g < K / 64; ++g) {
          auto hs = H.template slice<64, MT>(g * 64, 0); auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
          op.run(hs, ys, ih);
          op.run(ls, ys, il);
        #if THREE
          auto rs = R.template slice<64, MT>(g * 64, 0);
          op.run(rs, ys, ir);
        #endif
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / PROJ_WIDTH; ++c) {
            if (!on[c]) continue;
            const uint n = n0 + ni[c];
        #if PROJ_WIDTH == 4
            const uint at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + ((n & 28u) << 1u);
            const uint4 sb = *(const device uint4*)(co + at);
            const FVec sv = FVec(as_type<BVec>(sb.xy)), bv = FVec(as_type<BVec>(sb.zw));
        #else
            const uint at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + ((n & 28u) << 1u) + (n & 3u);
            const FVec sv = FVec(*(const device BVec*)(co + at)), bv = FVec(*(const device BVec*)(co + at + 4u));
        #endif
            const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
            const FVec bp = fma(sv, 128.0f, bv);
        #if THREE
            const IVec hl = (IVec(PROJ_ITEMS(ih)) << 8) + IVec(PROJ_ITEMS(il));
            const FVec dg = fma(FVec(hl), gx.y, FVec(IVec(PROJ_ITEMS(ir))) * (gx.y * 0x1p-8f));
        #else
            const FVec dg = fma(FVec(IVec(PROJ_ITEMS(ih))), gx.y, FVec(PROJ_ITEMS(il)));
        #endif
            const FVec t = fma(dg, sv, gx.x * bp);
            tot[c] += t;
            run[c] += fma(abs(t), THREE ? 6.0f : 5.0f, abs(tot[c]));
          }
        }
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * uint(LIM), dextents<int32_t, 2>(LIM, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl) + n0 * uint(LIM), dextents<int32_t, 2>(LIM, NT));
        constexpr auto small = matmul2d_descriptor(MT, NT, LIM, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroups<SG>> bop;
        auto ps = P.template slice<LIM, MT>(0, 0); auto zs = Z.template slice<LIM, NT>(0, 0);
        auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
        bop.run(ps, zs, ib);
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / PROJ_WIDTH; ++c) {
          if (!on[c]) continue;
          const uint m = m0 + mi[c], n = n0 + ni[c];
          const FVec d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + FVec(PROJ_ITEMS(ib)));
          const BVec a = BVec(tot[c] - d), b = BVec(tot[c] + d);
          *(device BVec*)(y + m * uint(N) + n) = a;
          const MaskVec same = a == b && isfinite(d) && isfinite(a) && abs(tot[c]) > 0x1p-60f;
          uint bits = (same.x ? 0u : 1u) | (same.y ? 0u : 2u);
        #if PROJ_WIDTH == 4
          bits |= (same.z ? 0u : 4u) | (same.w ? 0u : 8u);
        #endif
          mask[m * uint(N / PROJ_WIDTH) + n / uint(PROJ_WIDTH)] = uchar(bits);
        }
        """

    /// Single-writer, barrier-free redo with linear row-major column-outer dispatch (`SPAN=4`)
    /// and e01579ff's `CHAIN` FMA path when any output in the chunk was certified.
    private static let redoSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint ordinal = thread_position_in_grid.x / 32u;
        const uint m = ordinal % uint(W), first = (ordinal / uint(W)) * uint(32 * SPAN);
        uint open[SPAN]; uint any_open = 0u, every = 0xffffffffu;
        _Pragma("clang loop unroll(full)")
        for (uint p = 0; p < uint(SPAN); ++p) {
          const uint nb = first + p * 32u;
          const uint own = lane < uint(32 / COLS) && nb < uint(N)
              ? uint(mask[m * uint(N / COLS) + nb / uint(COLS) + lane]) << (lane * uint(COLS)) : 0u;
          open[p] = simd_or(own); any_open |= open[p];
          if (nb < uint(N)) {
            every &= open[p];
            if ((open[p] & (1u << lane)) == 0u) {
              y[m * uint(N) + nb + lane] = y1[m * uint(N) + nb + lane];
            }
          }
        }
        if (any_open == 0u) return;
        const device bfloat* xr = x + m * uint(K) + lane * 8u;

        uint4 xw[K / 256]; float sm[K / 256];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < uint(K / 256); ++i) {
          xw[i] = *(const device uint4*)(xr + i * 256u);
          const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw));
          float s = 0; s += xa.x; s += xa.y; s += xa.z; s += xa.w; s += xc.x; s += xc.y; s += xc.z; s += xc.w; sm[i] = s;
        }
        uint p = 0u, bits = open[0];
        #define RECOMPUTE(OCTET) \\
        while (true) { \\
          while (bits == 0u) { if (++p >= uint(SPAN)) return; bits = open[p]; } \\
          const uint n = first + p * 32u + ctz(bits); bits &= bits - 1u; \\
          const device int8_t* wr = w + n * uint(K) + lane * 8u; \\
          const uint c0 = n * uint(K / 64) + (lane >> 3u); \\
          float sum = 0.0f; \\
          _Pragma("clang loop unroll(full)") \\
          for (uint i = 0; i < uint(K / 256); ++i) { \\
            const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw)); \\
            const uint2 ww = *(const device uint2*)(wr + i * 256u) ^ 0x80808080u; \\
            const float4 wa = float4(as_type<uchar4>(ww.x)), wc = float4(as_type<uchar4>(ww.y)); \\
            float q; OCTET \\
            sum += fma(float(sc[c0 + i * 4u]), q, sm[i] * float(bi[c0 + i * 4u])); \\
          } \\
          sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4); \\
          sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16); \\
          if (lane == 0u) y[m * uint(N) + n] = bfloat(sum); \\
        }
        #define APART const float4 pa = xa * wa, pc = xc * wc; q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
        #define CHAIN q = xa.x * wa.x; q = fma(xa.y, wa.y, q); q = fma(xa.z, wa.z, q); q = fma(xa.w, wa.w, q); \\
          q = fma(xc.x, wc.x, q); q = fma(xc.y, wc.y, q); q = fma(xc.z, wc.z, q); q = fma(xc.w, wc.w, q);
        if (every != 0xffffffffu) { RECOMPUTE(CHAIN) }
        RECOMPUTE(APART)
        """

    // MARK: - Fused HC WideUp (`256x8192`, 81 mixers, W >= 32 only)

    struct WideUpBank {
        typealias Key = Qwen4ExpWideWindow.MatrixBank.Key
        let stream: StreamOrDevice
        let entries: [Key: Table]
        let snapshots: [MLXArray]

        static func pack(_ mixers: [Qwen4ExpGatedResidual]) -> WideUpBank? {
            guard enabled, hcUpEnabled, !mixers.isEmpty, Device.defaultDevice().deviceType == .gpu else { return nil }
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
            guard Memory.activeMemory + (mixers.count + 4) * 8192 * 320 <= cap / 10 * 8 else { return nil }
            return try? withError { fault -> WideUpBank? in
                var entries = [Key: Table](), snapshots = [MLXArray]()
                for m in mixers {
                    guard let q = m.inputMixWeightUp as? QuantizedLinear,
                        q.bits == 8, q.groupSize == 64, q.mode == .affine, q.bias == nil,
                        let b = q.biases, q.weight.shape == [8192, 64], q.weight.dtype == .uint32,
                        q.scales.shape == [8192, 4], q.scales.dtype == .bfloat16,
                        b.shape == [8192, 4], b.dtype == .bfloat16,
                        let id = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, b)
                    else { return nil }
                    if entries[id] != nil { continue }
                    // Interleave the 4 HC streams per channel: row 4*c + s = stream s of channel c.
                    let wI = q.weight.reshaped(4, 2048, 64).transposed(1, 0, 2).reshaped(8192, 64).contiguous()
                    let sI = q.scales.reshaped(4, 2048, 4).transposed(1, 0, 2).reshaped(8192, 4).contiguous()
                    let bI = b.reshaped(4, 2048, 4).transposed(1, 0, 2).reshaped(8192, 4).contiguous()
                    guard let t = try makeTable(weight: wI, scales: sI, biases: bI, k: 256, n: 8192) else { return nil }
                    try fault.check()
                    entries[id] = t
                    snapshots.append(contentsOf: [q.weight, q.scales, b])
                }
                return WideUpBank(stream: .default, entries: entries, snapshots: snapshots)
            }
        }

        func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Table? {
            guard stream == .default, let id = Qwen4ExpWideWindow.MatrixBank.keyInTrace(w, s, b) else { return nil }
            return entries[id]
        }

        func plans(width w: Int) -> [WideUpPlan] {
            guard w >= 32, w <= 128, w % 8 == 0 else { return [] }
            let specs: [(p: Int, mt: Int, nt: Int, sg: Int, label: String)]
            switch w {
            case 128: specs = [(128, 64, 32, 2, "64x32")]
            case 104: specs = [(128, 64, 32, 2, "p128_64x32"), (112, 16, 32, 1, "p112_16x32")]
            case 96: specs = [(96, 32, 32, 1, "32x32")]
            case 64: specs = [(64, 32, 32, 1, "32x32")]
            case 32: specs = [(32, 32, 16, 1, "32x16")]
            default: return []
            }
            let lim = factors(256)
            return specs.compactMap { s in
                guard s.p >= w, s.p % s.mt == 0, 8192 % s.nt == 0,
                    let (capacity, cols) = geometry(s.mt, s.nt, s.sg, 256)
                else { return nil }
                let prodKernel: MLXFast.MLXFastKernel = three
                    ? (cols == 4 ? productThree4 : productThree2)
                    : (cols == 4 ? productMixed4 : productMixed2)
                let rowsLaunch = (three ? rowsThree : rowsMixed).prepare(
                    template: [("W", s.p), ("K", 256), ("LIVE_ROWS", w), ("RSG", 1), ("LIM", lim)],
                    grid: (s.p * 32, 1, 1), threadGroup: (32, 1, 1),
                    outputShapes: [[s.p, 256], three ? [2, s.p, 256] : [s.p, 256], [s.p, 4, 2], [s.p, lim]],
                    outputDTypes: [.int8, three ? .int8 : .bfloat16, .float32, .bfloat16])
                let prodLaunch = prodKernel.prepare(
                    template: [
                        ("K", 256), ("N", 8192), ("W", s.p), ("MT", s.mt), ("NT", s.nt), ("SG", s.sg),
                        ("CAP", capacity), ("LIM", lim),
                    ],
                    grid: (32 * s.sg * (s.p / s.mt), 8192 / s.nt, 1), threadGroup: (32 * s.sg, 1, 1),
                    outputShapes: [[1, s.p, 8192], [s.p, 8192 / cols]], outputDTypes: [.bfloat16, .uint8])
                let redoLaunch = redoWideUpKernel.prepare(
                    template: [("T", DType.bfloat16), ("K", 256), ("N", 8192), ("W", w), ("COLS", cols)],
                    grid: (32 * w * 64, 1, 1), threadGroup: (32, 1, 1),
                    outputShapes: [[1, w, 2048], [1, w, 4]], outputDTypes: [.bfloat16, .bfloat16])
                return WideUpPlan(
                    bank: self, width: w, label: "accel_\(s.label)_c\(cols)",
                    rows: rowsLaunch, product: prodLaunch, redo: redoLaunch)
            }
        }
    }

    struct WideUpPlan {
        let bank: WideUpBank
        let width: Int
        let label: String
        let rows, product, redo: Launch

        /// Matches `Qwen4ExpHCFused.WideUp.callAsFunction`:
        /// `a = [combined [1,W,260], w, s, b, normed [1,W,8192], act [1,W,256], (optional sums)]`
        func callAsFunction(_ a: [MLXArray]) -> [MLXArray]? {
            guard bank.stream == .default, a.count >= 6,
                a[0].shape == [1, width, 260], a[0].dtype == .bfloat16,
                a[4].shape == [1, width, 8192], a[4].dtype == .bfloat16,
                a[5].shape == [1, width, 256], a[5].dtype == .bfloat16,
                let t = bank.lookup(a[1], a[2], a[3])
            else { return nil }
            let r = rows([a[5]])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            let y = redo([a[5], t.codes, t.scales, t.biases, p[1], p[0], a[0], a[4]])
            return y.count == 2 ? y : nil
        }

        func agrees(
            _ mixers: [Qwen4ExpGatedResidual], inputs: [MLXArray],
            using scalar: MLXFast.MLXFastKernel.Launch
        ) -> Bool {
            guard !inputs.isEmpty else { return false }
            let pass = try? withError { fault -> Bool in
                let probes = inputs.map { x -> [MLXArray] in
                    let a = contiguous(x[0..., 0..., 0 ..< 256])
                    let sums = MLX.sum(a.asType(.float32).reshaped(width, 32, 8), axis: 2)
                    return [contiguous(x[0..., 0..., 0 ..< 260]), x, a, sums]
                }
                for (i, m) in mixers.enumerated() {
                    guard let q = m.inputMixWeightUp as? QuantizedLinear, let b = q.biases
                    else { return false }
                    let p = probes[i % probes.count]
                    let a = [p[0], q.weight, q.scales, b, p[1], p[2], p[3]]
                    guard let next = self(a), next.count == 2 else { return false }
                    let old = scalar(a)
                    guard old.count == 2 else { return false }
                    let equal = old.indices.map { j in
                        arrayEqual(old[j].view(dtype: .uint16), next[j].view(dtype: .uint16))
                    }
                    try checkedEval(equal)
                    try fault.check()
                    if !equal.allSatisfy({ $0.item(Bool.self) }) { return false }
                }
                return true
            }
            return pass == true
        }
    }

    private static let redoWideUpKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_redo_hc_up",
        inputNames: ["x", "w", "sc", "bi", "mask", "y1", "combined", "normed"],
        outputNames: ["mixed", "injection"],
        source: redoWideUpSource,
        header: """
            using namespace metal;
            template <typename T>
            inline T hcu_sigmoid(T x) {
              auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
              return (x < 0) ? y : 1 - y;
            }
            """,
        ensureRowContiguous: true)

    /// Fused HC WideUp (`K = 256`, `N = 8192`, interleaved 4 streams per channel):
    /// linear row-major column-outer dispatch + CHAIN FMA redo.
    private static let redoWideUpSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint ordinal = thread_position_in_grid.x / 32u;
        const uint m = ordinal % uint(W), blk = ordinal / uint(W);
        const uint first_c = blk * 32u, first = first_c * 4u;
        if (blk == 0u && lane < 4u) {
          const T v = combined[m * 260u + 256u + lane];
          injection[m * 4u + lane] = T(2.0f) * hcu_sigmoid(v / T(4.0f));
        }
        threadgroup T vals[128];
        uint open[4]; uint any_open = 0u, every = 0xffffffffu;
        _Pragma("clang loop unroll(full)")
        for (uint p = 0u; p < 4u; ++p) {
          const uint nb = first + p * 32u;
          const uint own = lane < uint(32 / COLS)
              ? uint(mask[m * uint(N / COLS) + nb / uint(COLS) + lane]) << (lane * uint(COLS)) : 0u;
          open[p] = simd_or(own); any_open |= open[p]; every &= open[p];
          if ((open[p] & (1u << lane)) == 0u) {
            vals[p * 32u + lane] = y1[m * uint(N) + nb + lane];
          }
        }
        if (any_open != 0u) {
          const device T* xr = x + m * 256u + lane * 8u;
          const uint4 xw = *(const device uint4*)xr;
          const float4 xa = float4(as_type<bfloat4>(xw.xy)), xc = float4(as_type<bfloat4>(xw.zw));
          float sm = 0.0f;
          sm += xa.x; sm += xa.y; sm += xa.z; sm += xa.w; sm += xc.x; sm += xc.y; sm += xc.z; sm += xc.w;
          uint p = 0u, bits = open[0];
          #define RECOMPUTE_HC(OCTET) \\
          while (true) { \\
            while (bits == 0u) { if (++p >= 4u) break; bits = open[p]; } \\
            if (p >= 4u) break; \\
            const uint off = p * 32u + ctz(bits); bits &= bits - 1u; \\
            const uint n = first + off; \\
            const uint2 ww = *(const device uint2*)(w + n * 256u + lane * 8u) ^ 0x80808080u; \\
            const float4 wa = float4(as_type<uchar4>(ww.x)), wc = float4(as_type<uchar4>(ww.y)); \\
            float q; OCTET \\
            const uint c0 = n * 4u + (lane >> 3u); \\
            float sum = fma(float(sc[c0]), q, sm * float(bi[c0])); \\
            sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4); \\
            sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16); \\
            if (lane == 0u) vals[off] = T(sum); \\
          }
          #define APART_HC const float4 pa = xa * wa, pc = xc * wc; q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
          #define CHAIN_HC q = xa.x * wa.x; q = fma(xa.y, wa.y, q); q = fma(xa.z, wa.z, q); q = fma(xa.w, wa.w, q); \\
            q = fma(xc.x, wc.x, q); q = fma(xc.y, wc.y, q); q = fma(xc.z, wc.z, q); q = fma(xc.w, wc.w, q);
          if (every != 0xffffffffu) { RECOMPUTE_HC(CHAIN_HC) }
          else { RECOMPUTE_HC(APART_HC) }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = first_c + lane;
        const uint at = m * 8192u + c;
        const T a0 = hcu_sigmoid(vals[lane * 4u + 0u]) * normed[at + 0u] + T(0);
        const T a1 = hcu_sigmoid(vals[lane * 4u + 1u]) * normed[at + 2048u] + T(0);
        const T a2 = hcu_sigmoid(vals[lane * 4u + 2u]) * normed[at + 4096u] + T(0);
        const T a3 = hcu_sigmoid(vals[lane * 4u + 3u]) * normed[at + 6144u] + T(0);
        mixed[m * 2048u + c] = (a3 + (a2 + (a1 + a0))) * T(0.25f);
        """
}
