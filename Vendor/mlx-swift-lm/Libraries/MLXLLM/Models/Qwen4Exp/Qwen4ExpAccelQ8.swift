// Copyright © 2026 Eigen Labs.
//
// Wide 8-bit projections on the GPU's matrix units, with the fragment kernel's bf16 output.
//
// The matrix units add in their own order, so their sums can differ from the fragment kernel's in the last bits of
// FP32. The product therefore carries an allowance d for that distance (row and column norms, plus the partial
// sums it really formed), derived for the worst case of every rounding step. Where bf16(sum - d) == bf16(sum + d)
// every value within d rounds to the same bf16 number; everywhere else, about 4 % of the outputs, `redo` recomputes
// the value in the fragment kernel's own order.
//
// Per row and 64-column group, x is written as signed bytes times a power of two; the codes are used less 128:
//   sum x (s q + b) = s sum x (q - 128) + (b + 128 s) sum x.
// The top byte of x goes through an int8 x int8 -> int32 product, which is exact. The rest is a bf16 value and goes
// through a bf16 x int8 -> FP32 product; d assumes that this one adds with FP32 precision or better, in any order, and
// carries four times what that can lose (REST).
// `DARKBLOOM_QWEN4_WIDE_Q8_ACCEL=0` turns it off; `=three` takes the rest through two more integer products instead,
// so that no FP32 sum of the matrix units enters the result.
//
// Buffers, W tokens, K inputs, N outputs (row-contiguous):
//   rows:    x bf16 [1, W, K]
//            -> top int8 [W, K]; rest bf16 [W, K] (three: int8 [2, W, K]); grp f32 [W, K / 64, 2] = sum, unit;
//               lim bf16 [W, factors] = the row half of the allowance, one factor for each of `caps`
//   product: top, rest, grp, lim, codes, pairs, caps -> y1 bf16 [1, W, N], mask uint8 [W, N / columns], 4 bits an entry
//   redo:    x, codes, scales, biases, mask, y1 -> y bf16 [1, W, N]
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

    /// One projection's immutable tables, made once at load.
    struct Table {
        let scales, biases: MLXArray
        let codes: MLXArray  // [N, K] int8: the codes less 128
        let pairs: MLXArray  // [N / 32][K / 64][eight groups of four scales then four biases for K=2048] bf16
        let caps: MLXArray  // [N][K / block norms of s q + b, K / 64 norms of s (q - 128), K / 64 |b|, K / 64 |b + 128 s|] bf16, rounded up
    }

    /// Columns that share one norm in the allowance: 4, 8 or 64. Fewer give a smaller allowance and a longer product for it.
    private static let block = 64
    /// Factors a row or a column brings to the allowance: its norms, then three for each 64-column group.
    private static func factors(_ k: Int) -> Int { k / block + 3 * (k / 64) }

    /// nil when a coefficient is outside the range the allowance was derived for.
    static func makeTable(weight: MLXArray, scales: MLXArray, biases: MLXArray, k: Int, n: Int) throws -> Table? {
        guard k % 2048 == 0, n % 32 == 0, weight.shape == [n, k / 4], weight.dtype == .uint32,
            scales.shape == [n, k / 64], biases.shape == scales.shape,
            scales.dtype == .bfloat16, biases.dtype == .bfloat16
        else { return nil }
        // At most 256, and not so small that a square vanishes in `columns`.
        func within(_ a: MLXArray) -> MLXArray {
            let size: MLXArray = abs(a.asType(.float32))
            return all((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256))))
        }
        let inside = within(scales) .&& within(biases)
        let out = columns(
            [weight, scales, biases], template: [("K", k), ("N", n), ("LIM", factors(k))], grid: (k / 64, n, 1),
            threadGroup: (k / 64, 1, 1), outputShapes: [[n, k], [n / 32, k / 64, 64], [n, factors(k)]], outputDTypes: [.int8, .bfloat16, .bfloat16])
        guard out.count == 3 else { return nil }
        try checkedEval(out + [inside])
        guard inside.item(Bool.self) else { return nil }
        return Table(scales: scales, biases: biases, codes: out[0], pairs: out[1], caps: out[2])
    }

    struct Plan {
        let w: Int, k: Int, n: Int, columns: Int
        let rows, product, redo: Launch
        /// The product again, with the places of its results compared (CHECK).
        let checked: Launch

        func callAsFunction(_ x: MLXArray, _ t: Table) -> MLXArray? {
            guard x.dtype == .bfloat16, x.shape == [1, w, k] else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            return redo([x, t.codes, t.scales, t.biases, p[1], p[0]]).first
        }

        /// Load only: whether every lane holds its results where the product reads them. If so, the checked form marks the same outputs.
        func placesAgree(_ x: MLXArray, _ t: Table) throws -> Bool {
            let r = rows([x])
            guard r.count == 4 else { return false }
            let a = product(r + [t.codes, t.pairs, t.caps]), b = checked(r + [t.codes, t.pairs, t.caps])
            guard a.count == 2, b.count == 2 else { return false }
            let plain: MLXArray = a[1][0 ..< w], marked: MLXArray = b[1][0 ..< w]  // the rows in use
            let some: MLXArray = (marked .!= ((1 << columns) - 1)).any()
            let same: MLXArray = arrayEqual(plain, marked) .&& some
            try checkedEval(same)
            return same.item(Bool.self)
        }
    }

    // MARK: Serving

    /// The GDN input projection and the attention query.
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

    static func reset() { lock.withLock { sites.removeAll(); plans.removeAll() } }
    static func plans(_ w: Int, k: Int, n: Int) -> Bool { lock.withLock { plans[[w, k, n]] != nil } }

    /// The projection of a wide window, or nil: the caller's present kernel serves.
    static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> MLXArray? {
        guard enabled, let (site, plan) = lock.withLock({ () -> (Site, Plan)? in
            guard let site = sites[ObjectIdentifier(q)], let plan = plans[[x.dim(1), k, n]] else { return nil }
            return (site, plan)
        }), site.stream == .default else { return nil }
        // The parameters have no identity inside a compiled trace; the layer has one everywhere. There the layer alone
        // is trusted, which holds as long as nothing replaces its weights after load; nothing here does.
        if let id = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, biases), id != site.key { return nil }
        guard let y = plan(x, site.table) else { return nil }
        Qwen4ExpServedLog.note(.q8, three ? "matrix units, three integers" : "matrix units", (k, n, x.dim(1)))
        return y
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
        guard Memory.activeMemory + (all.count + 4) * n * (k + k / 2) <= cap / 10 * 8 else { return say("no room") }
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
            guard let plan = makePlan(w: w, k: k, n: n), let now = incumbent(w) else {
                say("W=\(w) -> not tried: no tile or no present kernel")
                continue
            }
            let xs = probes(w: w, k: k)
            guard let first = made[ObjectIdentifier(all[0].0)], (try? withError { _ in try plan.placesAgree(xs[0], first.table) }) == true else {
                say("W=\(w) -> not tried: the products do not place their results alike")
                continue
            }
            func got(_ i: Int, _ x: MLXArray) -> [MLXArray] {
                made[ObjectIdentifier(all[i].0)].flatMap { plan(x, $0.table) }.map { [$0] } ?? []
            }
            func want(_ i: Int, _ x: MLXArray) -> [MLXArray] { now([x, all[i].0.weight, all[i].0.scales, all[i].1]) }
            var differs = ""
            let wins = (try? withError { fault -> Bool in
                try checkedEval(xs)
                for i in all.indices {
                    for (j, x) in xs.enumerated() {
                        guard let a = got(i, x).first, let b = want(i, x).first else { differs = ", no output"; return false }
                        let same = arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                        try checkedEval(same)
                        try fault.check()
                        guard same.item(Bool.self) else { differs = ", layer \(i) input \(j) differs"; return false }
                    }
                }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "wide Q8 accel\(w) \(k)x\(n)", outputs: 4, timeGraphConstruction: false, trials: 12, cutoff: 0.985
                ) { alt, t in
                    (0 ..< 4).flatMap { j -> [MLXArray] in
                        let i = (4 * t + j) % all.count
                        return alt ? got(i, xs[j % 2]) : want(i, xs[j % 2])
                    }
                }
            }) ?? false
            if wins { kept[[w, k, n]] = plan }
            say("W=\(w) \(three ? "three integers" : "mixed") -> \(wins ? "serves" : "present kernel stays\(differs)")")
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

    /// Tile rows, tile columns and SIMD groups of one product.
    static func tile(_ w: Int) -> (Int, Int, Int) {
        switch w {
        case 24: (24, 16, 1)
        case 32: (32, 16, 1)
        case 64, 96: (32, 32, 1)
        default: (64, 32, 2)
        }
    }

    /// Rows of the product. 104 rows have no tile of a good size; 24 unused rows more cost less than small tiles do.
    /// Repeat the final input for padding. Only the live rows reach the correction pass.
    static func rowsLaunched(_ w: Int) -> Int { w == 104 ? 128 : w }

    // Observe ownership on the active stream before making vector loads.
    // Adjacent tensor elements need not be four adjacent output columns.
    private static func geometry(_ mt: Int, _ nt: Int, _ sg: Int, _ k: Int) -> (Int, Int)? {
        let limit = max(mt, 16) * nt / (32 * sg)
        let count = 32 * sg
        return try? withError { fault -> (Int, Int)? in
            let fn = MLXFast.metalKernel(
                name: three ? "qwen4_q8_coords_three" : "qwen4_q8_coords",
                inputNames: ["top", "rest", "lim", "w", "cl"], outputNames: ["result"],
                source: layoutSource, header: header(three), ensureRowContiguous: true)
            let args = [MLXArray.zeros([mt, k], dtype: .int8),
                        MLXArray.zeros([2 * mt, k], dtype: three ? .int8 : .bfloat16),
                        MLXArray.zeros([mt, factors(k)], dtype: .bfloat16),
                        MLXArray.zeros([nt, k], dtype: .int8),
                        MLXArray.zeros([nt, factors(k)], dtype: .bfloat16)]
            let out = fn(args,
                template: [("K", k), ("W", mt), ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", limit), ("LIM", factors(k))],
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
            for columns in [4, 2] where capacity % columns == 0 {
                if fits(data, count, limit + 1, capacity, mt * nt, columns) { return (capacity, columns) }
            }
            return nil
        }
    }

    // Only accept a partition of the entire tile. Every valid vector
    // must be aligned, fully live and contiguous on a single row.
    static func fits(_ data: [UInt32], _ count: Int, _ strideSize: Int,
                     _ capacity: Int, _ size: Int, _ columns: Int) -> Bool {
        guard columns == 2 || columns == 4, capacity > 0, capacity % columns == 0,
            capacity < strideSize, count > 0, size > 0, size % columns == 0,
            data.count == strideSize * count else { return false }
        var seen = [Bool](repeating: false, count: size / columns)
        for thread in 0 ..< count {
            let j = thread * strideSize
            guard data[j] == UInt32(capacity) else { return false }
            for i in stride(from: j + 1, to: j + 1 + capacity, by: columns) {
                let first = data[i]
                if first == .max {
                    for k in 1 ..< columns where data[i + k] != .max { return false }
                    continue
                }
                let base = Int(first)
                guard base < size, base % columns == 0, !seen[base / columns] else { return false }
                for k in 1 ..< columns where data[i + k] != first + UInt32(k) { return false }
                seen[base / columns] = true
            }
        }
        return seen.allSatisfy { $0 }
    }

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
        auto ir = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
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

    static func makePlan(w: Int, k: Int, n: Int) -> Plan? {
        let p = rowsLaunched(w), (mt, nt, sg) = tile(p), span = w <= 32 ? 2 : 4
        guard p >= w, p % mt == 0, n % nt == 0, n % 32 == 0, k % 2048 == 0 else { return nil }
        guard let (capacity, columns) = geometry(mt, nt, sg, k) else { return nil }
        let kernel = productKernel(three, columns)
        func product(_ check: Int) -> Launch {
            kernel.prepare(
                template: [("K", k), ("N", n), ("W", p), ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", capacity), ("LIM", factors(k)), ("CHECK", check)],
                grid: (32 * sg * (p / mt), n / nt, 1), threadGroup: (32 * sg, 1, 1),
                outputShapes: [[1, p, n], [p, n / columns]], outputDTypes: [.bfloat16, .uint8])
        }
        return Plan(
            w: w, k: k, n: n, columns: columns,
            rows: (three ? rowsThree : rowsMixed).prepare(
                template: [("W", p), ("K", k), ("LIM", factors(k)), ("LIVE_ROWS", w)], grid: (p * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[p, k], three ? [2, p, k] : [p, k], [p, k / 64, 2], [p, factors(k)]],
                outputDTypes: [.int8, three ? .int8 : .bfloat16, .float32, .bfloat16]),
            product: product(0),
            redo: redoKernel.prepare(
                template: [("K", k), ("N", n), ("SPAN", span), ("W",w), ("COLS",columns)],
                grid: (32 * w * ((n + 32 * span - 1) / (32 * span)), 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, w, n]], outputDTypes: [.bfloat16]),
            checked: product(1))
    }

    private static func header(_ three: Bool) -> String {
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n"
            + "using namespace mpp::tensor_ops;\n#define THREE \(three ? 1 : 0)\n#define REST 252.0f\n#define BLK \(block)\n"
    }
    private static func rowsKernel(_ three: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_rows_\(three ? 3 : 2)", inputNames: ["x"], outputNames: ["top", "rest", "grp", "lim"],
            source: rowsSource, header: header(three), ensureRowContiguous: true)
    }
    private static func productKernel(_ three: Bool, _ columns: Int) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_q8_product_\(three ? 3 : 2)_\(columns)", inputNames: ["top", "rest", "grp", "lim", "w", "co", "cl"],
            outputNames: ["y", "mask"], source: productSource, header: header(three) + "#define PROJ_WIDTH \(columns)\n", ensureRowContiguous: true)
    }
    private static let rowsThree = rowsKernel(true), rowsMixed = rowsKernel(false)
    private static let redoKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_redo", inputNames: ["x", "w", "sc", "bi", "mask", "y1"], outputNames: ["y"],
        source: redoSource, header: "using namespace metal;\n", ensureRowContiguous: true)

    /// Load only. The integer sums are exact; a norm adds 2^-20 of the terms it was formed from before it is rounded up.
    private static let columns = MLXFast.metalKernel(
        name: "qwen4_accel_q8_columns", inputNames: ["w", "sc", "bi"], outputNames: ["codes", "pairs", "caps"],
        source: """
            const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, at = ((n >> 5u) * uint(K / 64) + g) * 64u + (n & 31u);
            const bfloat s0 = sc[n * uint(K / 64) + g], b0 = bi[n * uint(K / 64) + g];
            // The two vectors for four channels share a 16-byte block.
            // Keep the longer input's original two 32-channel vectors.
            const uint pos = at + (K == 2048 ? (n & 28u) : 0u);
            pairs[pos] = s0; pairs[pos + (K == 2048 ? 4u : 32u)] = b0;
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
            c[uint(K / BLK + K / 64) + g] = bfloat(metal::abs(b));   // exact
            c[uint(K / BLK + K / 32) + g] = as_type<bfloat>(ushort((as_type<uint>(level) + 0xffffu) >> 16));
            """,
        header: "using namespace metal;\n#define BLK \(block)\n", ensureRowContiguous: true)

    /// x as bytes, each group's sum and unit, and the row half of the allowance.
    private static let rowsSource = """
        const uint m = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
        for (uint kk = 0; kk < uint(K / 2048); ++kk) {
          const uint col = (kk * 8u + sid) * 256u + lane * 8u;
          const uint4 raw = *(const device uint4*)(x + min(m, uint(LIVE_ROWS - 1)) * uint(K) + col);
          const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
          const float4 aa = abs(a), ab = abs(b);
          float gm = max(max(max(aa.x, aa.y), max(aa.z, aa.w)), max(max(ab.x, ab.y), max(ab.z, ab.w)));
          gm = max(gm, simd_shuffle_xor(gm, 1)); gm = max(gm, simd_shuffle_xor(gm, 2)); gm = max(gm, simd_shuffle_xor(gm, 4));
          const int ex = int(as_type<uint>(gm) >> 23) - 127;
          const bool usable = gm == 0.0f || (ex > -40 && ex < 60), some = usable && gm != 0.0f;
          const float up = some ? as_type<float>(uint(6 - ex + 127) << 23) : 0.0f, unit = some ? as_type<float>(uint(ex - 6 + 127) << 23) : 0.0f;
        #if THREE
          // A 24-bit whole number as three signed bytes, unit = the top one's. Half the scale of the mixed form, so the top byte stays below 65.
          // Only values below 2^-14 of the group's largest lose anything here; what they lose is la, lb.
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
          const float4 la = a - fa * unit, lb = b - fb * unit;   // exact, and a bf16 value: a multiple of x's last bit, at most 2^7 of them
          ((device bfloat4*)(rest + m * uint(K) + col))[0] = bfloat4(la); ((device bfloat4*)(rest + m * uint(K) + col))[1] = bfloat4(lb);
        #endif
          // Row factors of the allowance, in units of 2^-24. All partial sums of the octet's products are exact as long as they fit 24 bits
          // above the lowest bit in use; only the prefixes that do not are counted: pre (against the norm of w), walkP and walkT (against |b|).
        #define LSB(v) (isinf(v) ? INFINITY : as_type<float>((as_type<uint>(v) >> 23) << 23))
        #define UP16(v) as_type<bfloat>(ushort((as_type<uint>(v) + 0xffffu) >> 16))
        #define RED8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
        #define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));
          const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          constexpr int B = BLK < 8 ? BLK : 8, Parts = 8 / B;   // the octet's part of the blocks that share one norm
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
          // Two roundings of scale * p + bias * t (it need not be fused), the additions into the lane's sum, and the first two levels of the closing tree.
          const uint step = kk * 8u + sid, steps = uint(K / 256);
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
          // The part left out multiplies s (q - 128) only. 2^-10: the int32 to float conversion's share of the lowest byte.
          float gsq = dot(a, a) + dot(b, b); RED8(gsq)
          const float left = 0x1p24f * (rmass == 0.0f ? 0.0f : sqrt(rsq) + 0x1p-58f) + 0x1p-10f * (sqrt(gsq) + 0x1p-60f), scaled = unit * 0x1p-7f;
        #else
          // REST: the allowance for the FP32 product of the rest, in units of 2^-24 * sum |r q'|. 63 is what 64 FP32 additions can lose in any
          // order; four times that is carried in every group, also where the sums fit 24 bits and would come out exact.
          const float left = rmass == 0.0f ? 0.0f : REST * (sqrt(rsq) + 0x1p-58f), scaled = unit;
        #endif
          if ((lane & 7u) == 0u) {
            const uint g = col >> 6u, at = m * uint(LIM) + uint(K / BLK) + g;
            ((device float2*)grp)[m * uint(K / 64) + g] = float2(usable ? total : NAN, scaled);   // an unusable group sends its row to the redo stage
            lim[at] = UP16(usable ? left * grow : 0.0f);                                                        // against |s (q - 128)|
            lim[at + uint(K / 64)] = UP16(usable ? (2.0f * along + walkP + walkT) * grow : 0.0f);                      // against |b|
            lim[at + uint(K / 32)] = UP16(usable ? ((THREE ? 4.0f : 3.0f) * abs(total) + (sumExact ? 0.0f : abs(total) + 2.0f * along + walkT)) * grow : 0.0f);   // against |b + 128 s|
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
        // Check the mapping again on the actual running product. A discrepancy
        // forces the check-only mask to reopen all outputs of that vector.
        #define PLACED(T, i, m, n) (uint(i) < uint(T.get_capacity()) && T.is_valid_element(uint16_t(i)) && uint(T.get_multidimensional_index(uint16_t(i))[0]) == uint(n) && uint(T.get_multidimensional_index(uint16_t(i))[1]) == uint(m))
        FVec tot[C / PROJ_WIDTH]; ushort mi[C / PROJ_WIDTH], ni[C / PROJ_WIDTH]; bool on[C / PROJ_WIDTH];
        FVec run[C / PROJ_WIDTH];
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / PROJ_WIDTH; ++c) { const auto at = ih.get_multidimensional_index(uint16_t(PROJ_WIDTH * c)); tot[c] = 0; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]); on[c] = ih.is_valid_element(uint16_t(PROJ_WIDTH * c));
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
            const uint n = n0 + ni[c], at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + (n & 31u);
            const uint pos = at + (K == 2048 ? (n & 28u) : 0u);
            const FVec sv = FVec(*(const device BVec*)(co + pos));
            const FVec bv = FVec(*(const device BVec*)(co + pos + (K == 2048 ? 4u : 32u)));
            const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
            // sum x (s q + b) = s sum x (q - 128) + (b + 128 s) sum x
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
        // sum over the groups of weight * norm + flat * |b|: non-negative terms, two bf16 factors rounded up; the final factor carries 2^-6.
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
          if (CHECK != 0) {
            bool fit = (ni[c] % PROJ_WIDTH) == 0 && uint(ih.get_capacity()) == C && uint(il.get_capacity()) == C && uint(ib.get_capacity()) == C;
            _Pragma("clang loop unroll(full)")
            for (uint16_t j = 0; j < PROJ_WIDTH; ++j) {
              const uint16_t i = PROJ_WIDTH * c + j;
              fit = fit && PLACED(ih, i, mi[c], ni[c]+j) && PLACED(il, i, mi[c], ni[c]+j) && PLACED(ib, i, mi[c], ni[c]+j);
        #if THREE
              fit = fit && PLACED(ir, i, mi[c], ni[c]+j);
        #endif
            }
            // Use an unused high bit so that even an entirely open vector
            // can never appear to agree when its layout check failed.
            if (!fit) bits |= 128u;
          }
          mask[m * uint(N / PROJ_WIDTH) + n / uint(PROJ_WIDTH)] = uchar(bits);
        }
        """

    /// The marked outputs again, in the fragment kernel's order: 32 lanes of eight columns, then pairs of lanes.
    private static let redoSource = """
        // Reuse the activation across adjacent mask words. Each output has
        // one writer, either its lane for a clear bit or the correction.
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
            if ((open[p] & (1u << lane)) == 0u) y[m * uint(N) + nb + lane] = y1[m * uint(N) + nb + lane];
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
        // A bf16 times a byte is exact, so fusing it into the addition changes nothing, unless the product alone would overflow. A row
        // with a value of 2^60 or more has a group that is not usable, and then all its outputs are open: one that is not rules that out.
        if (every != 0xffffffffu) { RECOMPUTE(CHAIN) }
        // Products first, as the engine's kernel: a product that overflows must overflow here too.
        RECOMPUTE(APART)
        """
}
