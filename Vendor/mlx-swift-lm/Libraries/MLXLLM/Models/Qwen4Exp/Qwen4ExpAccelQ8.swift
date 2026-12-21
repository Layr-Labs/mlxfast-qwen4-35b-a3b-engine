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
//               lim bf16 [W, K / 32] = K / 64 weights, K / 64 flats
//   product: top, rest, grp, lim, codes, pairs, caps -> y1 bf16 [1, W, N], mask uint8 [W, N / columns], 2 or 4 bits an entry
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
        let pairs: MLXArray  // [N / 32][K / 64][32 scales, 32 biases] bf16
        let caps: MLXArray  // [N][K / 64 norms, K / 64 largest of |b| and |b + 128 s|] bf16, rounded up
    }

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
            [weight, scales, biases], template: [("K", k), ("N", n)], grid: (k / 64, n, 1), threadGroup: (k / 64, 1, 1),
            outputShapes: [[n, k], [n / 32, k / 64, 64], [n, k / 32]], outputDTypes: [.int8, .bfloat16, .bfloat16])
        guard out.count == 3 else { return nil }
        try checkedEval(out + [inside])
        guard inside.item(Bool.self) else { return nil }
        return Table(scales: scales, biases: biases, codes: out[0], pairs: out[1], caps: out[2])
    }

    struct Plan {
        let w: Int, k: Int, n: Int
        let columns: Int
        let rows, product, redo: Launch

        func attention(_ x: MLXArray, _ t: Table) -> [MLXArray]? {
            guard k == 2048, n == 9344, x.dtype == .bfloat16, x.shape == [1, w, k] else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            let result = redo([x, t.codes, t.scales, t.biases, p[1], p[0]])
            return result.count == 4 ? result : nil
        }

        func callAsFunction(_ x: MLXArray, _ t: Table) -> MLXArray? {
            guard n != 9344, x.dtype == .bfloat16, x.shape == [1, w, k] else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            return redo([x, t.codes, t.scales, t.biases, p[1], p[0]]).first
        }
    }

    // MARK: Serving

    /// The GDN input projection.
    static let shapes = [[2048, 12_352]]
    static let widths = [32, 64, 96, 104, 128]

    private struct Site {
        let linear: QuantizedLinear  // held, so that its identity stays its own
        let weight: MLXArray  // scales and biases are already pinned in table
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
        guard enabled, (k == 2048 && (n == 12_352 || n == 8192)) || (k == 4096 && n == 2048),
            let (site, plan) = lock.withLock({ () -> (Site, Plan)? in
            guard let site = sites[ObjectIdentifier(q)], let plan = plans[[x.dim(1), k, n]] else { return nil }
            return (site, plan)
        }), site.stream == .default else { return nil }
        // All three original tensors are retained. A dynamic trace input or a
        // replacement on the same layer must miss even during graph capture.
        guard let id = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, biases, retained: true),
            id == site.key else { return nil }
        guard let y = plan(x, site.table) else { return nil }
        Qwen4ExpLaunchLog.eager("q8", x.dim(1)) { three ? "matrix units, three integers" : "matrix units" }
        return y
    }

    /// Builds the tables, compares every layer at every width with the kernel that serves it now, bit for bit, and keeps
    /// a width where it is also faster. Any failure leaves the shape or the width to that kernel.
    static func prepare(
        _ all: [(QuantizedLinear, MLXArray)], k: Int, n: Int, widths served: [Int],
        attention: ((Int, MLXArray, MLXArray?) -> [MLXArray])? = nil,
        incumbent: (Int) -> (([MLXArray]) -> [MLXArray])?
    ) {
        let joint = attention != nil
        guard enabled, joint ? (k == 2048 && n == 8192) : (shapes.contains([k, n]) || (k == 4096 && n == 2048)),
            !all.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
        let count = joint ? 4 : 1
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
                made[ObjectIdentifier(q)] = Site(linear: q, weight: q.weight, key: key, table: table, stream: .default)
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
            func got(_ i: Int, _ x: MLXArray) -> [MLXArray] {
                guard let site = made[ObjectIdentifier(all[i].0)], let query = plan(x, site.table) else { return [] }
                return attention?(i, x, query) ?? [query]
            }
            func want(_ i: Int, _ x: MLXArray) -> [MLXArray] {
                attention?(i, x, nil) ?? now([x, all[i].0.weight, all[i].0.scales, all[i].1])
            }
            var differs = ""
            let wins = (try? withError { fault -> Bool in
                try checkedEval(xs)
                for i in all.indices {
                    for (j, x) in xs.enumerated() {
                        let a = got(i, x), b = want(i, x)
                        guard a.count == count, b.count == count else { differs = ", missing output"; return false }
                        let same = zip(a, b).map { arrayEqual($0.view(dtype: .uint16), $1.view(dtype: .uint16)) }
                        try checkedEval(same)
                        try fault.check()
                        guard same.allSatisfy({ $0.item(Bool.self) }) else { differs = ", layer \(i) input \(j) differs"; return false }
                    }
                }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "wide Q8 accel\(w) \(k)x\(n)", outputs: 4 * count, timeGraphConstruction: true, trials: 16, cutoff: 0.985, rotateCases: true
                ) { alt, t in
                    (0 ..< 4).flatMap { j -> [MLXArray] in
                        let i = (4 * t + j) % all.count
                        let x = xs[(j + t) % 2]
                        return alt ? got(i, x) : want(i, x)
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
    static func probes(w: Int, k: Int) -> [MLXArray] {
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
        case 32: (32, 16, 1)
        case 64, 96: (32, 32, 1)
        case 128: (64, 32, 2)
        default: (8, 64, 1)
        }
    }

    /// Rows of the product. 104 rows have no tile of a good size; 24 unused rows more cost less than small tiles do.
    /// Fill extra packed rows from the last live row. No padding
    /// reads indeterminate storage, and only live rows reach the output.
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
                        MLXArray.zeros([mt, k / 32], dtype: .bfloat16),
                        MLXArray.zeros([nt, k], dtype: .int8),
                        MLXArray.zeros([nt, k / 32], dtype: .bfloat16)]
            let out = fn(args,
                template: [("K", k), ("W", mt), ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", limit)],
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
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * uint(K / 32), dextents<int32_t, 2>(K / 32, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl) + n0 * uint(K / 32), dextents<int32_t, 2>(K / 32, NT));
        constexpr auto small = matmul2d_descriptor(MT, NT, K / 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroups<SG>> bop;
        auto ps = P.template slice<K / 32, MT>(0, 0); auto zs = Z.template slice<K / 32, NT>(0, 0);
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
        return Plan(
            w: w, k: k, n: n, columns: columns,
            rows: (three ? rowsThree : rowsMixed).prepare(
                template: [("W", p), ("K", k), ("LIVE_ROWS", w)], grid: (p * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[p, k], three ? [2, p, k] : [p, k], [p, k / 64, 2], [p, k / 32]],
                outputDTypes: [.int8, three ? .int8 : .bfloat16, .float32, .bfloat16]),
            product: productKernel(three, columns).prepare(
                template: [("K", k), ("N", n), ("W", p), ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", capacity)],
                grid: (32 * sg * (p / mt), n / nt, 1), threadGroup: (32 * sg, 1, 1),
                outputShapes: [[1, p, n], [p, n / columns]], outputDTypes: [.bfloat16, .uint8]),
            redo: (n == 9344 ? jointRedo : redoKernel).prepare(
                template: [("K", k), ("N", n), ("W", w), ("SPAN", span), ("COLS", columns)],
                grid: (32 * w * ((n + 32 * span - 1) / (32 * span)), 1, 1), threadGroup: (32, 1, 1),
                outputShapes: n == 9344 ? [[1,w,8192], [1,w,512], [1,w,512], [1,w,128]] : [[1,w,n]],
                outputDTypes: Array(repeating: DType.bfloat16, count: n == 9344 ? 4 : 1)))
    }

    private static func header(_ three: Bool) -> String {
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n"
            + "using namespace mpp::tensor_ops;\n#define THREE \(three ? 1 : 0)\n#define REST 252.0f\n"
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
    private static let jointRedo = MLXFast.metalKernel(
        name: "qwen4_accel_q8_attention", inputNames: ["x", "w", "sc", "bi", "mask", "y1"],
        outputNames: ["query", "keys", "values", "indexKeys"], source: redoSource,
        header: "using namespace metal;\n#define Q8_JOINT 1\n", ensureRowContiguous: true)
    private static let redoKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_redo", inputNames: ["x", "w", "sc", "bi", "mask", "y1"], outputNames: ["y"],
        source: redoSource, header: "using namespace metal;\n", ensureRowContiguous: true)

    /// Load only. The integer sums are exact; the norm adds 2^-20 of the terms it was formed from before it is rounded up.
    private static let columns = MLXFast.metalKernel(
        name: "qwen4_accel_q8_columns", inputNames: ["w", "sc", "bi"], outputNames: ["codes", "pairs", "caps"],
        source: """
            const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y;
            int s1 = 0, s2 = 0;
            for (uint i = 0; i < 16u; ++i) {
                const uint v = w[n * uint(K / 4) + g * 16u + i] ^ 0x80808080u;
                ((device uint*)codes)[n * uint(K / 4) + g * 16u + i] = v;
                const int4 q = int4(as_type<char4>(v));
                s1 += q.x + q.y + q.z + q.w; s2 += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            }
            const bfloat s0 = sc[n * uint(K / 64) + g], b0 = bi[n * uint(K / 64) + g];
            const float s = float(s0), b = float(b0), shifted = fma(s, 128.0f, b);
            const float own = s * s * float(s2), flat = 64.0f * shifted * shifted;
            const float whole = own + 2.0f * s * shifted * float(s1) + flat;
            const float norm = sqrt(max(own, whole) + 0x1p-20f * (own + flat)) * (1.0f + 0x1p-20f);
            const float level = max(metal::abs(b), metal::abs(shifted) * (1.0f + 0x1p-20f));
            const uint at = ((n >> 5u) * uint(K / 64) + g) * 64u + (n & 31u);
            pairs[at] = s0; pairs[at + 32u] = b0;
            caps[n * uint(K / 32) + g] = as_type<bfloat>(ushort((as_type<uint>(norm) + 0xffffu) >> 16));
            caps[n * uint(K / 32) + uint(K / 64) + g] = as_type<bfloat>(ushort((as_type<uint>(level) + 0xffffu) >> 16));
            """,
        header: "using namespace metal;\n", ensureRowContiguous: true)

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
          // Bound factors, in units of 2^-24. All partial sums of the octet's products are exact
          // as long as they fit 24 bits above the lowest bit in use; only the prefixes that do not are counted.
        #define LSB(v) (isinf(v) ? INFINITY : as_type<float>((as_type<uint>(v) >> 23) << 23))
          const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          float sq = v[0] * v[0], s = v[0], mass = abs(v[0]), low = v[0] == 0.0f ? INFINITY : abs(v[0]), pre = 0.0f, walk = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int j = 1; j < 8; ++j) {
            sq = fma(v[j], v[j], sq); s += v[j]; mass += abs(v[j]); low = v[j] == 0.0f ? low : min(low, abs(v[j]));
            const float cap = LSB(low) * 131072.0f; const bool deep = low > 0x1p-100f;
            if (!(mass * 256.0f < cap && deep)) { pre += sqrt(sq); walk += abs(s); }
            if (!(mass * 1.01f < cap && deep)) walk += abs(s);
          }
          const uint step = kk * 8u + sid, steps = uint(K / 256);
          float ao = fma(sqrt(sq), float(steps - max(step, 1u) + 4u), pre); ao *= ao;
          const float4 ea = abs(la), eb = abs(lb);
          float rmass = (ea.x + ea.y + ea.z + ea.w) + (eb.x + eb.y + eb.z + eb.w), rsq = dot(la, la) + dot(lb, lb);
          float along = abs(s), total = s;
        #define RED8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
        #define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));
          RED8(ao) RED8(total) RED8(along) RED8(walk) RED8(mass) RED8(rmass) RED8(rsq) LOW8(low)
          const bool sumExact = mass == 0.0f || (mass * 1.01f < LSB(low) * 131072.0f && low > 0x1p-100f);
        #if THREE
          // The part left out multiplies s (q - 128) only. 2^-10: the int32 to float conversion's share of the lowest byte.
          float gsq = sq; RED8(gsq)
          const float left = 0x1p24f * (rmass == 0.0f ? 0.0f : sqrt(rsq) + 0x1p-58f) + 0x1p-10f * sqrt(gsq), scaled = unit * 0x1p-7f;
        #else
          // REST: the allowance for the FP32 product of the rest, in units of 2^-24 * sum |r q'|. 63 is what 64 FP32 additions can lose in any
          // order; four times that is carried in every group, also where the sums fit 24 bits and would come out exact.
          const float left = rmass == 0.0f ? 0.0f : REST * (sqrt(rsq) + 0x1p-58f), scaled = unit;
        #endif
          const float grow = 1.0f + 0x1p-10f;
          const float weight = usable ? (sqrt(ao) + left) * grow : INFINITY;
          const float flat = usable ? ((THREE ? 4.0f : 3.0f) * abs(total) + 2.0f * along + walk + (sumExact ? 0.0f : abs(total) + 2.0f * along + walk)) * grow : INFINITY;
          const bool head = (lane & 7u) == 0u;
          if (head) {
            ((device float2*)grp)[m * uint(K / 64) + (col >> 6u)] = float2(usable ? total : NAN, scaled);   // an unusable group sends its row to the redo stage
        #define UP16(v) as_type<bfloat>(ushort((as_type<uint>(v) + 0xffffu) >> 16))
            lim[m * uint(K / 32) + (col >> 6u)] = UP16(usable ? weight : 0.0f); lim[m * uint(K / 32) + uint(K / 64) + (col >> 6u)] = UP16(usable ? flat : 0.0f);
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
            const FVec sv = FVec(*(const device BVec*)(co + at)), bv = FVec(*(const device BVec*)(co + at + 32u));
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
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * uint(K / 32), dextents<int32_t, 2>(K / 32, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl) + n0 * uint(K / 32), dextents<int32_t, 2>(K / 32, NT));
        constexpr auto small = matmul2d_descriptor(MT, NT, K / 32, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroups<SG>> bop;
        auto ps = P.template slice<K / 32, MT>(0, 0); auto zs = Z.template slice<K / 32, NT>(0, 0);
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

    /// The marked outputs again, in the fragment kernel's order: 32 lanes of eight columns, then pairs of lanes.
    private static let redoSource = """
        // One SIMD group visits up to four mask words of the same live row.
        // Keep nearby rows on the same output columns and reuse x across words.
        const uint lane = thread_index_in_simdgroup;
        const uint ordinal = thread_position_in_grid.x / 32u;
        const uint m = ordinal % uint(W), first = (ordinal / uint(W)) * uint(32 * SPAN);
        #if defined(Q8_JOINT)
        // All boundaries are multiples of 128, so the entire group of
        // 32*SPAN columns belongs to the same contiguous output.
        device bfloat *y = first < 8192u ? query : (first < 8704u ? keys : (first < 9216u ? values : indexKeys));
        const uint start = first < 8192u ? 0u : (first < 8704u ? 8192u : (first < 9216u ? 8704u : 9216u));
        const uint row = m * (first < 8192u ? 8192u : (first < 9216u ? 512u : 128u));
        #else
        const uint start = 0u, row = m * uint(N);
        #endif
        uint open[SPAN]; uint any_open = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint p = 0; p < uint(SPAN); ++p) {
          const uint nb = first + p * 32u;
          const uint own = lane < uint(32 / COLS) && nb < uint(N)
              ? uint(mask[m * uint(N / COLS) + nb / uint(COLS) + lane]) << (lane * uint(COLS)) : 0u;
          open[p] = simd_or(own); any_open |= open[p];
          // The mask is uniform across this SIMD group. A set bit has
          // exactly one writer in the correction loop. Copy only clear bits.
          if (nb < uint(N) && (open[p] & (1u << lane)) == 0u) {
            y[row + (nb - start) + lane] = y1[m * uint(N) + nb + lane];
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
        while (true) {
          while (bits == 0u) { if (++p >= uint(SPAN)) return; bits = open[p]; }
          const uint n = first + p * 32u + ctz(bits); bits &= bits - 1u;
          const device int8_t* wr = w + n * uint(K) + lane * 8u;
          const uint c0 = n * uint(K / 64) + (lane >> 3u);
          float sum = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < uint(K / 256); ++i) {
            const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw));
            const uint2 ww = *(const device uint2*)(wr + i * 256u) ^ 0x80808080u;   // back to the unsigned codes
            // Products first, as the engine's kernel: a product that overflows must overflow here too.
            const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
            float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
            sum += fma(float(sc[c0 + i * 4u]), q, sm[i] * float(bi[c0 + i * 4u]));   // the engine kernel's contraction
          }
          sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
          sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
          if (lane == 0u) y[row + (n - start)] = bfloat(sum);
        }
        """
}
