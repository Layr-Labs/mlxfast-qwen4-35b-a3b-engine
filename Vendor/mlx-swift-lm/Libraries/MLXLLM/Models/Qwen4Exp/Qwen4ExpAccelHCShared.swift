// Copyright © 2026 Eigen Labs.
//
// Wide 8-bit Hyper-Connection (down 8192x256, up 256x8192) and Shared Expert
// (gate+up 2048x1024 g128, down 512x2048 g128) projections on Metal 4 matrix
// units (`matmul2d`), preserving 0-ULP bit-exactness with the incumbent kernels.
//
// Each projection uses the interval-bounded matrix-unit decomposition:
//   sum x (s q + b) = s sum x (q - 128) + (b + 128 s) sum x
// where the top signed byte of x executes via exact int8 x int8 -> int32
// `matmul2d`, the bf16 remainder executes via bf16 x int8 -> fp32 `matmul2d`,
// and a worst-case rounding allowance `d` is computed by a second `matmul2d`.
// Outputs where bf16(sum - d) == bf16(sum + d) are mathematically guaranteed
// identical to the incumbent kernel's reduction order; only the small masked
// minority is recomputed in canonical order inside the fused epilogue kernel.
//
// Kill switches:
//   DARKBLOOM_QWEN4_ACCEL_HC=0        (disables both HC down and HC up)
//   DARKBLOOM_QWEN4_ACCEL_HC_DOWN=0   (disables HC down)
//   DARKBLOOM_QWEN4_ACCEL_HC_UP=0     (disables HC up)
//   DARKBLOOM_QWEN4_ACCEL_SHARED=0    (disables both shared gate+up and down)

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelHCShared {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    private static func flagOn(_ key: String) -> Bool {
        let raw = (Qwen4ExpEnvironment.snapshot[key] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw)
    }

    static let hcEnabled = flagOn("DARKBLOOM_QWEN4_ACCEL_HC")
    static let hcDownEnabled = hcEnabled && flagOn("DARKBLOOM_QWEN4_ACCEL_HC_DOWN")
    static let hcUpEnabled = hcEnabled && flagOn("DARKBLOOM_QWEN4_ACCEL_HC_UP")
    static let sharedEnabled = flagOn("DARKBLOOM_QWEN4_ACCEL_SHARED")

    static let widths = [24, 32, 64, 96, 104, 128]

    /// Padded row count for matrix-unit tiles. 24 -> 32 and 104 -> 128 match
    /// native M5 tile multiples; padded rows are never read by epilogue/redo.
    static func rowsLaunched(_ w: Int) -> Int {
        switch w {
        case 24: 32
        case 104: 128
        default: w
        }
    }

    // MARK: - Immutable Weight Tables

    struct Table {
        let scales, biases: MLXArray
        let codes: MLXArray  // [N, K] int8: recentered codes (q - 128)
        let pairs: MLXArray  // [N / 32, K / 64, 64] bf16: 32 scales, 32 biases
        let caps: MLXArray   // [N, LIM_K] bf16: norms and levels, rounded up
    }

    static func limK(for k: Int) -> Int {
        max(16, k / 32)
    }

    static func bopK(for k: Int) -> Int {
        let lk = limK(for: k)
        return lk >= 64 ? 64 : 16
    }

    static func makeTable(
        weight: MLXArray, scales: MLXArray, biases: MLXArray,
        k: Int, n: Int, groupSize g: Int = 64, interleave4: Bool = false
    ) throws -> Table? {
        guard k % 256 == 0, n % 32 == 0, g == 64 || g == 128,
            weight.shape == [n, k / 4], weight.dtype == .uint32,
            scales.shape == [n, k / g], biases.shape == scales.shape,
            scales.dtype == .bfloat16, biases.dtype == .bfloat16
        else { return nil }
        func within(_ a: MLXArray) -> MLXArray {
            let size: MLXArray = abs(a.asType(.float32))
            return all((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256))))
        }
        let inside = within(scales) .&& within(biases)
        let lk = limK(for: k)
        let out = columnsKernel(interleave4: interleave4)(
            [weight, scales, biases],
            template: [("K", k), ("N", n), ("G", g), ("LIM_K", lk)],
            grid: (k / 64, n, 1), threadGroup: (k / 64, 1, 1),
            outputShapes: [[n, k], [n / 32, k / 64, 64], [n, lk]],
            outputDTypes: [.int8, .bfloat16, .bfloat16])
        guard out.count == 3 else { return nil }
        try checkedEval(out + [inside])
        guard inside.item(Bool.self) else { return nil }
        return Table(scales: scales, biases: biases, codes: out[0], pairs: out[1], caps: out[2])
    }

    // MARK: - Cooperative Tensor Layout Probe (GW=4 on M5 Max, GW=2 on SIMD fallback)

    private struct LayoutKey: Hashable {
        let mt, nt, sg, bopK: Int
    }
    private struct LayoutInfo {
        let cap: Int
        let gw: Int
    }
    private static let layoutLock = NSLock()
    nonisolated(unsafe) private static var layoutCache = [LayoutKey: LayoutInfo?]()

    private static func probeLayout(mt: Int, nt: Int, sg: Int, bopK: Int) -> LayoutInfo? {
        let key = LayoutKey(mt: mt, nt: nt, sg: sg, bopK: bopK)
        if let cached = layoutLock.withLock({ layoutCache[key] }) { return cached }
        let maxCap = 64
        let threads = 32 * sg
        let result: LayoutInfo? = try? withError { fault -> LayoutInfo? in
            let dummy = MLXArray.zeros([max(mt, nt) * max(64, bopK)], dtype: .float32)
            let probe = layoutProbeKernel.prepare(
                template: [("MT", mt), ("NT", nt), ("SG", sg), ("BOP_K", bopK), ("MAX_CAP", maxCap)],
                grid: (threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[3], [threads, maxCap]], outputDTypes: [.int32, .int32])
            let out = probe([dummy])
            guard out.count == 2 else { return nil }
            try checkedEval(out)
            try fault.check()
            let caps = out[0].asArray(Int32.self)
            guard caps.count == 3, caps[0] == caps[1], caps[1] == caps[2] else { return nil }
            let cap = Int(caps[0])
            guard cap > 0, cap <= maxCap else { return nil }
            let coords = out[1].asArray(Int32.self)
            guard coords.count == threads * maxCap else { return nil }
            var seen = [Int](repeating: 0, count: mt * nt)
            for tid in 0 ..< threads {
                let base = tid * maxCap
                for e in 0 ..< cap {
                    let v = Int(coords[base + e])
                    if v == -2 { return nil }
                    if v >= 0 {
                        guard v < mt * nt else { return nil }
                        seen[v] += 1
                    }
                }
            }
            guard seen.allSatisfy({ $0 == 1 }) else { return nil }
            func fits(gw: Int) -> Bool {
                guard cap % gw == 0 else { return false }
                for tid in 0 ..< threads {
                    let base = tid * maxCap
                    for g in 0 ..< (cap / gw) {
                        let v0 = Int(coords[base + g * gw])
                        if v0 < 0 {
                            for j in 1 ..< gw { if coords[base + g * gw + j] >= 0 { return false } }
                        } else {
                            let row = v0 / nt, col = v0 % nt
                            guard col % gw == 0, col + gw <= nt else { return false }
                            for j in 1 ..< gw {
                                let vj = Int(coords[base + g * gw + j])
                                if vj != v0 + j || vj / nt != row { return false }
                            }
                        }
                    }
                }
                return true
            }
            if fits(gw: 4) { return LayoutInfo(cap: cap, gw: 4) }
            if fits(gw: 2) { return LayoutInfo(cap: cap, gw: 2) }
            return nil
        }
        layoutLock.withLock { layoutCache[key] = result }
        return result
    }

    private static func probes(w: Int, k: Int, seed: UInt64) -> [MLXArray] {
        func normal(_ i: Int) -> MLXArray {
            MLXRandom.normal([1, w, k], key: MLXRandom.key(seed + UInt64(w * 16 + i)))
        }
        func pick(_ i: Int, _ shape: [Int]) -> MLXArray {
            MLXRandom.uniform(0.0 ..< 1.0, shape, key: MLXRandom.key(seed + 0x1000 + UInt64(w * 16 + i)))
        }
        let plain: MLXArray = normal(0) * Float(0.25)
        let peaks: MLXArray = which(pick(1, [1, 1, k]) .< Float(0.004), Float(64), Float(1))
        let spread: MLXArray = exp(pick(2, [1, w, k]) * Float(16.6) - Float(11))
        let filled: MLXArray = repeated(
            which(pick(3, [1, w, k / 64]) .< Float(0.2), Float(0), Float(1)),
            count: 64, axis: 2)
        return [plain, normal(1) * peaks, normal(2) * spread, (normal(3) + Float(1.5)) * filled]
            .map { contiguous($0.asType(.bfloat16)) }
    }

    // MARK: - Candidate Tiles per Family (Coreglass metal-xray m5_max_40c guided)

    private static func tilesHCDown(p: Int) -> [(mt: Int, nt: Int, sg: Int)] {
        // N = 256: smaller tiles avoid under-filling 40-core M5 Max (32x16s1 = 64 TGs vs 64x32s2 = 16 TGs)
        switch p {
        case 32: [(16, 16, 1), (32, 16, 1), (16, 32, 1)]
        case 64: [(16, 16, 1), (32, 16, 1), (16, 32, 1), (32, 32, 1)]
        case 96: [(32, 16, 1), (16, 32, 1), (32, 32, 1)]
        default: [(32, 16, 1), (16, 32, 1), (32, 32, 1), (64, 32, 2)]
        }
    }

    private static func tilesHCUp(p: Int) -> [(mt: Int, nt: Int, sg: Int)] {
        // K = 256, N = 8192: wider NT=64 tiles halve activation bandwidth (64x64s4 = 256 TGs at W=128)
        switch p {
        case 32: [(32, 64, 2), (32, 32, 1), (32, 16, 1)]
        case 64: [(64, 64, 4), (32, 64, 2), (64, 32, 2), (32, 32, 1)]
        case 96: [(32, 64, 2), (32, 32, 1)]
        default: [(64, 64, 4), (64, 32, 2), (32, 64, 2)]
        }
    }

    private static func tilesShared(p: Int, n: Int) -> [(mt: Int, nt: Int, sg: Int)] {
        switch p {
        case 32: [(32, 32, 1), (32, 64, 2), (32, 16, 1)]
        case 64: n >= 2048 ? [(64, 64, 4), (64, 32, 2), (32, 32, 1)] : [(64, 32, 2), (32, 32, 1), (64, 64, 4)]
        case 96: [(32, 32, 1), (32, 64, 2)]
        default: n >= 2048 ? [(64, 64, 4), (64, 32, 2), (32, 64, 2)] : [(64, 32, 2), (64, 64, 4), (32, 32, 1)]
        }
    }

    // MARK: - Plan Builders

    private static func makeRowsLaunch(w: Int, p: Int, k: Int) -> Launch {
        let sgs = min(k / 256, 8)
        let lk = limK(for: k)
        return rowsKernel.prepare(
            template: [("W", p), ("K", k), ("SGS", sgs), ("LIM_K", lk)],
            grid: (w * 32 * sgs, 1, 1), threadGroup: (32 * sgs, 1, 1),
            outputShapes: [[p, k], [p, k], [p, k / 64, 2], [p, lk]],
            outputDTypes: [.int8, .bfloat16, .float32, .bfloat16])
    }

    // MARK: - 1. HC Down (8192 x 256, G=64, fused act + act_sums + block_inject)

    struct HCDownPlan {
        let w: Int, mt: Int, nt: Int, sg: Int, gw: Int
        let rows, product, redo: Launch
        var tag: String { "\(mt)x\(nt)s\(sg)g\(gw)" }

        func run(_ x: MLXArray, _ t: Table, _ injectW: MLXArray, _ injectS: MLXArray, _ injectB: MLXArray) -> [MLXArray]? {
            guard x.dtype == .bfloat16, x.shape == [1, w, 8192] else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            let out = redo([x, t.codes, t.scales, t.biases, p[1], p[0], injectW, injectS, injectB])
            return out.count == 3 ? out : nil
        }
    }

    struct HCDownBank {
        let stream: StreamOrDevice
        let entries: [ObjectIdentifier: (key: Qwen4ExpWideWindow.MatrixBank.Key, table: Table)]
        let width: Int
        let plan: HCDownPlan

        func apply(_ a: [MLXArray], down: QuantizedLinear) -> [MLXArray]? {
            guard stream == .default, a.count >= 7,
                let entry = entries[ObjectIdentifier(down)]
            else { return nil }
            if let id = Qwen4ExpWideWindow.MatrixBank.key(a[1], a[2], a[3]), id != entry.key { return nil }
            guard let y = plan.run(a[0], entry.table, a[4], a[5], a[6]) else { return nil }
            Qwen4ExpServedLog.note(.hcDown, "matrix units \(plan.tag)", (8192, 256, width))
            return y
        }
    }

    static func makeHCDownPlan(w: Int, mt: Int, nt: Int, sg: Int) -> HCDownPlan? {
        let p = rowsLaunched(w), k = 8192, n = 256, bk = bopK(for: k), lk = limK(for: k)
        guard p >= w, p % mt == 0, n % nt == 0,
            let layout = probeLayout(mt: mt, nt: nt, sg: sg, bopK: bk)
        else { return nil }
        let gw = layout.gw
        let rows = makeRowsLaunch(w: w, p: p, k: k)
        let product = productKernel(gw: gw, fusedHCUp: false).prepare(
            template: [
                ("K", k), ("N", n), ("W", p), ("W_REAL", w),
                ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", layout.cap),
                ("LIM_K", lk), ("BOP_K", bk),
            ],
            grid: (32 * sg * (p / mt), n / nt, 1), threadGroup: (32 * sg, 1, 1),
            outputShapes: [[1, p, n], [p, n / gw]], outputDTypes: [.bfloat16, .uint8])
        let redo = redoHCDownKernel(gw: gw).prepare(
            template: [("W", w), ("K", k), ("N", n)],
            grid: (32, w * 8 + w / 4, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, w, 260], [1, w, 256], [w, 32]],
            outputDTypes: [.bfloat16, .bfloat16, .float32])
        return HCDownPlan(w: w, mt: mt, nt: nt, sg: sg, gw: gw, rows: rows, product: product, redo: redo)
    }

    // MARK: - 2. HC Up (256 x 8192, G=64, stream-interleaved, fused 4-stream mix + injection)

    struct HCUpPlan {
        let w: Int, mt: Int, nt: Int, sg: Int, gw: Int, fused: Bool
        let rows, product, redo: Launch
        var tag: String { "\(mt)x\(nt)s\(sg)g\(gw)" + (fused ? "f" : "") }

        func run(_ combined: MLXArray, _ normed: MLXArray, _ act: MLXArray, _ t: Table) -> [MLXArray]? {
            guard act.dtype == .bfloat16, act.shape == [1, w, 256],
                normed.dtype == .bfloat16, normed.shape == [1, w, 8192],
                combined.dtype == .bfloat16, combined.shape == [1, w, 260]
            else { return nil }
            let r = rows([act])
            guard r.count == 4 else { return nil }
            let pInputs = fused ? (r + [t.codes, t.pairs, t.caps, normed]) : (r + [t.codes, t.pairs, t.caps])
            let p = product(pInputs)
            guard p.count == 2 else { return nil }
            let out = redo([act, t.codes, t.scales, t.biases, p[1], p[0], normed, combined])
            return out.count == 2 ? out : nil
        }
    }

    struct HCUpBank {
        let stream: StreamOrDevice
        let entries: [ObjectIdentifier: (key: Qwen4ExpWideWindow.MatrixBank.Key, table: Table)]
        let width: Int
        let plan: HCUpPlan

        func apply(_ a: [MLXArray], up: QuantizedLinear) -> [MLXArray]? {
            guard stream == .default, a.count >= 6,
                let entry = entries[ObjectIdentifier(up)]
            else { return nil }
            if let id = Qwen4ExpWideWindow.MatrixBank.key(a[1], a[2], a[3]), id != entry.key { return nil }
            guard let y = plan.run(a[0], a[4], a[5], entry.table) else { return nil }
            Qwen4ExpServedLog.note(.hcUp, "matrix units \(plan.tag)", (256, 8192, width))
            return y
        }
    }

    static func makeHCUpPlan(w: Int, mt: Int, nt: Int, sg: Int) -> HCUpPlan? {
        let p = rowsLaunched(w), k = 256, n = 8192, bk = bopK(for: k), lk = limK(for: k)
        guard p >= w, p % mt == 0, n % nt == 0,
            let layout = probeLayout(mt: mt, nt: nt, sg: sg, bopK: bk)
        else { return nil }
        let gw = layout.gw
        let fused = gw == 4
        let rows = makeRowsLaunch(w: w, p: p, k: k)
        let product = productKernel(gw: gw, fusedHCUp: fused).prepare(
            template: [
                ("K", k), ("N", n), ("W", p), ("W_REAL", w),
                ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", layout.cap),
                ("LIM_K", lk), ("BOP_K", bk),
            ],
            grid: (32 * sg * (p / mt), n / nt, 1), threadGroup: (32 * sg, 1, 1),
            outputShapes: fused ? [[1, w, 2048], [w, 2048]] : [[1, p, n], [p, n / gw]],
            outputDTypes: [.bfloat16, .uint8])
        let redo = redoHCUpKernel(gw: gw, fused: fused).prepare(
            template: [("W", w), ("K", k), ("N", n)],
            grid: (32, w * 64 + 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, w, 2048], [1, w, 4]], outputDTypes: [.bfloat16, .bfloat16])
        return HCUpPlan(w: w, mt: mt, nt: nt, sg: sg, gw: gw, fused: fused, rows: rows, product: product, redo: redo)
    }

    // MARK: - 3. Shared Expert Gate+Up (2048 x 1024, G=128, fused SwiGLU + shared_expert_gate)

    struct SharedGUPlan {
        let w: Int, mt: Int, nt: Int, sg: Int, gw: Int
        let rows, product, redo: Launch
        var tag: String { "\(mt)x\(nt)s\(sg)g\(gw)" }

        func run(_ x: MLXArray, _ t: Table, _ wl: MLXArray, _ sl: MLXArray, _ bl: MLXArray) -> [MLXArray]? {
            guard x.dtype == .bfloat16, x.shape == [1, w, 2048] else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            let out = redo([x, t.codes, t.scales, t.biases, p[1], p[0], wl, sl, bl])
            return out.count == 2 ? out : nil
        }
    }

    struct SharedGUBank {
        let stream: StreamOrDevice
        let entries: [Qwen4ExpWideWindow.MatrixBank.Key: Table]
        let rows: Int
        let plan: SharedGUPlan
        var bound: Table?

        func lookup(_ a: [MLXArray]) -> Table? {
            guard stream == .default, a.count >= 6,
                let g = Qwen4ExpWideWindow.MatrixBank.key(a[0], a[1], a[2])
            else { return nil }
            return entries[g]
        }

        func apply(_ x: MLXArray, _ a: [MLXArray]) -> [MLXArray]? {
            guard stream == .default, x.dtype == .bfloat16, a.count >= 10,
                let table = bound ?? lookup(Array(a[1 ... 6]))
            else { return nil }
            return plan.run(x, table, a[7], a[8], a[9])
        }
    }

    static func makeSharedGUPlan(w: Int, mt: Int, nt: Int, sg: Int) -> SharedGUPlan? {
        let p = rowsLaunched(w), k = 2048, n = 1024, bk = bopK(for: k), lk = limK(for: k)
        guard p >= w, p % mt == 0, n % nt == 0,
            let layout = probeLayout(mt: mt, nt: nt, sg: sg, bopK: bk)
        else { return nil }
        let gw = layout.gw
        let rows = makeRowsLaunch(w: w, p: p, k: k)
        let product = productKernel(gw: gw, fusedHCUp: false).prepare(
            template: [
                ("K", k), ("N", n), ("W", p), ("W_REAL", w),
                ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", layout.cap),
                ("LIM_K", lk), ("BOP_K", bk),
            ],
            grid: (32 * sg * (p / mt), n / nt, 1), threadGroup: (32 * sg, 1, 1),
            outputShapes: [[1, p, n], [p, n / gw]], outputDTypes: [.bfloat16, .uint8])
        let ppt2 = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        let redo = redoSharedGUKernel(gw: gw).prepare(
            template: [("W", w), ("K", k), ("N", n), ("PPT2", ppt2)],
            grid: (32, w * 16 + w, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, w, 512], [1, w, 1]], outputDTypes: [.bfloat16, .bfloat16])
        return SharedGUPlan(w: w, mt: mt, nt: nt, sg: sg, gw: gw, rows: rows, product: product, redo: redo)
    }

    // MARK: - 4. Shared Expert Down (512 x 2048, G=128, fused ordered top-8 mix)

    struct SharedDownPlan {
        let w: Int, mt: Int, nt: Int, sg: Int, gw: Int
        let rows, product, redo: Launch
        var tag: String { "\(mt)x\(nt)s\(sg)g\(gw)" }

        func run(_ x: MLXArray, _ t: Table, _ routed: MLXArray, _ gate: MLXArray) -> MLXArray? {
            guard x.dtype == .bfloat16, x.size == w * 512,
                routed.dtype == .bfloat16, routed.size == w * 8 * 2048,
                gate.dtype == .bfloat16, gate.size == w
            else { return nil }
            let x3 = x.reshaped(1, w, 512)
            let r = rows([x3])
            guard r.count == 4 else { return nil }
            let p = product(r + [t.codes, t.pairs, t.caps])
            guard p.count == 2 else { return nil }
            return redo([x3, t.codes, t.scales, t.biases, p[1], p[0], routed, gate]).first
        }
    }

    struct SharedDownBank {
        let stream: StreamOrDevice
        let entries: [Qwen4ExpWideWindow.MatrixBank.Key: Table]
        let rows: Int
        let plan: SharedDownPlan
        var bound: Table?

        func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Table? {
            guard stream == .default, let id = Qwen4ExpWideWindow.MatrixBank.key(w, s, b) else { return nil }
            return entries[id]
        }

        func apply(_ a: [MLXArray], _ routed: MLXArray, _ gate: MLXArray) -> MLXArray? {
            guard stream == .default, a.count >= 4,
                let table = bound ?? lookup(a[1], a[2], a[3])
            else { return nil }
            return plan.run(a[0], table, routed, gate)
        }
    }

    static func makeSharedDownPlan(w: Int, mt: Int, nt: Int, sg: Int) -> SharedDownPlan? {
        let p = rowsLaunched(w), k = 512, n = 2048, bk = bopK(for: k), lk = limK(for: k)
        guard p >= w, p % mt == 0, n % nt == 0,
            let layout = probeLayout(mt: mt, nt: nt, sg: sg, bopK: bk)
        else { return nil }
        let gw = layout.gw
        let rows = makeRowsLaunch(w: w, p: p, k: k)
        let product = productKernel(gw: gw, fusedHCUp: false).prepare(
            template: [
                ("K", k), ("N", n), ("W", p), ("W_REAL", w),
                ("MT", mt), ("NT", nt), ("SG", sg), ("CAP", layout.cap),
                ("LIM_K", lk), ("BOP_K", bk),
            ],
            grid: (32 * sg * (p / mt), n / nt, 1), threadGroup: (32 * sg, 1, 1),
            outputShapes: [[1, p, n], [p, n / gw]], outputDTypes: [.bfloat16, .uint8])
        let redo = redoSharedDownKernel(gw: gw).prepare(
            template: [("W", w), ("K", k), ("N", n)],
            grid: (32, w * 64, 1), threadGroup: (32, 1, 1),
            outputShapes: [[w, 2048]], outputDTypes: [.bfloat16])
        return SharedDownPlan(w: w, mt: mt, nt: nt, sg: sg, gw: gw, rows: rows, product: product, redo: redo)
    }

    // MARK: - Load-time Table Caches & Racing

    private static func say(_ tag: String, _ text: String) {
        FileHandle.standardError.write(Data("[qwen4-accel-\(tag)] \(text)\n".utf8))
    }

    static func prepareHCDownTables(_ mixers: [Qwen4ExpGatedResidual]) -> [ObjectIdentifier: (key: Qwen4ExpWideWindow.MatrixBank.Key, table: Table)]? {
        guard hcDownEnabled, !mixers.isEmpty, Device.defaultDevice().deviceType == .gpu,
            probeLayout(mt: 32, nt: 16, sg: 1, bopK: 64) != nil else { return nil }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        let need = (mixers.count + 4) * 256 * (8192 + 1024)
        guard Memory.activeMemory + need <= cap / 10 * 8 else { say("hc-down", "no room"); return nil }
        let made: [ObjectIdentifier: (key: Qwen4ExpWideWindow.MatrixBank.Key, table: Table)]? = try? withError { fault in
            var dict = [ObjectIdentifier: (key: Qwen4ExpWideWindow.MatrixBank.Key, table: Table)]()
            for m in mixers {
                guard let q = m.inputMixWeightDown as? QuantizedLinear, let b = q.biases,
                    let key = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, b),
                    let table = try makeTable(weight: q.weight, scales: q.scales, biases: b, k: 8192, n: 256, groupSize: 64)
                else { return nil }
                try fault.check()
                dict[ObjectIdentifier(q)] = (key, table)
            }
            return dict
        }
        return made?.count == mixers.count ? made : nil
    }

    static func prepareHCUpTables(_ mixers: [Qwen4ExpGatedResidual]) -> [ObjectIdentifier: (key: Qwen4ExpWideWindow.MatrixBank.Key, table: Table)]? {
        guard hcUpEnabled, !mixers.isEmpty, Device.defaultDevice().deviceType == .gpu,
            probeLayout(mt: 32, nt: 32, sg: 1, bopK: 16) != nil else { return nil }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        let need = (mixers.count + 4) * 8192 * (256 + 64)
        guard Memory.activeMemory + need <= cap / 10 * 8 else { say("hc-up", "no room"); return nil }
        let made: [ObjectIdentifier: (key: Qwen4ExpWideWindow.MatrixBank.Key, table: Table)]? = try? withError { fault in
            var dict = [ObjectIdentifier: (key: Qwen4ExpWideWindow.MatrixBank.Key, table: Table)]()
            for m in mixers {
                guard let q = m.inputMixWeightUp as? QuantizedLinear, let b = q.biases,
                    let key = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, b),
                    let table = try makeTable(weight: q.weight, scales: q.scales, biases: b, k: 256, n: 8192, groupSize: 64, interleave4: true)
                else { return nil }
                try fault.check()
                dict[ObjectIdentifier(q)] = (key, table)
            }
            return dict
        }
        return made?.count == mixers.count ? made : nil
    }

    static func raceHCDown(
        width w: Int,
        mixers: [Qwen4ExpGatedResidual],
        cold: [Qwen4ExpGatedResidual],
        tables: [ObjectIdentifier: (key: Qwen4ExpWideWindow.MatrixBank.Key, table: Table)],
        incumbent: (Qwen4ExpGatedResidual, MLXArray, MLXArray) -> [MLXArray]?
    ) -> HCDownBank? {
        guard hcDownEnabled, widths.contains(w) else { return nil }
        let p = rowsLaunched(w)
        let plans = tilesHCDown(p: p).compactMap { makeHCDownPlan(w: w, mt: $0.mt, nt: $0.nt, sg: $0.sg) }
        guard !plans.isEmpty else { return nil }
        let xs = probes(w: w, k: 8192, seed: 0x5752_1000)
        let normSums = xs.map { MLX.sum($0.asType(.float32).reshaped(w, 1024, 8), axis: 2) }
        guard let sampleInj = mixers.compactMap({ $0.blockInjectWeight as? QuantizedLinear }).first else { return nil }
        func injOf(_ m: Qwen4ExpGatedResidual) -> (MLXArray, MLXArray, MLXArray)? {
            let inj = (m.blockInjectWeight as? QuantizedLinear) ?? sampleInj
            guard let b = inj.biases else { return nil }
            return (inj.weight, inj.scales, b)
        }
        var verified = [HCDownPlan]()
        for plan in plans {
            let ok: Bool = (try? withError { fault -> Bool in
                try checkedEval(xs + normSums)
                for m in mixers {
                    guard let q = m.inputMixWeightDown as? QuantizedLinear,
                        let entry = tables[ObjectIdentifier(q)],
                        let (iw, isc, ib) = injOf(m)
                    else { return false }
                    for (j, x) in xs.enumerated() {
                        guard let got = plan.run(x, entry.table, iw, isc, ib),
                            let want = incumbent(m, x, normSums[j]),
                            got.count == 3, want.count == 3
                        else { return false }
                        let eq = [
                            arrayEqual(got[0].view(dtype: .uint16), want[0].view(dtype: .uint16)),
                            arrayEqual(got[1].view(dtype: .uint16), want[1].view(dtype: .uint16)),
                            arrayEqual(got[2].view(dtype: .uint32), want[2].view(dtype: .uint32)),
                        ]
                        try checkedEval(eq)
                        try fault.check()
                        if !eq.allSatisfy({ $0.item(Bool.self) }) { return false }
                    }
                }
                return true
            }) ?? false
            if ok { verified.append(plan) }
        }
        guard !verified.isEmpty else { say("hc-down", "W=\(w) mismatch"); return nil }
        var best: HCDownPlan? = nil
        for plan in verified {
            let prior = best
            let wins = (try? withError { _ -> Bool in
                try Qwen4ExpKernelChoice.preferAlternative(
                    "wide hc down accel\(w) \(plan.tag)", outputs: 12,
                    timeGraphConstruction: false, trials: 12, cutoff: 0.97
                ) { alt, t in
                    (0 ..< 4).flatMap { j -> [MLXArray] in
                        let m = cold[(4 * t + j) % cold.count]
                        let x = xs[j & 1], ns = normSums[j & 1]
                        guard let q = m.inputMixWeightDown as? QuantizedLinear,
                            let entry = tables[ObjectIdentifier(q)],
                            let (iw, isc, ib) = injOf(m)
                        else { return [] }
                        if alt { return plan.run(x, entry.table, iw, isc, ib) ?? [] }
                        if let prior { return prior.run(x, entry.table, iw, isc, ib) ?? [] }
                        return incumbent(m, x, ns) ?? []
                    }
                }
            }) ?? false
            if wins { best = plan }
        }
        say("hc-down", "W=\(w) -> \(best.map { "serves \($0.tag)" } ?? "incumbent stays")")
        return best.map { HCDownBank(stream: .default, entries: tables, width: w, plan: $0) }
    }

    static func raceHCUp(
        width w: Int,
        mixers: [Qwen4ExpGatedResidual],
        cold: [Qwen4ExpGatedResidual],
        tables: [ObjectIdentifier: (key: Qwen4ExpWideWindow.MatrixBank.Key, table: Table)],
        incumbent: (Qwen4ExpGatedResidual, MLXArray, MLXArray, MLXArray, MLXArray) -> [MLXArray]?
    ) -> HCUpBank? {
        guard hcUpEnabled, widths.contains(w) else { return nil }
        let p = rowsLaunched(w)
        let plans = tilesHCUp(p: p).compactMap { makeHCUpPlan(w: w, mt: $0.mt, nt: $0.nt, sg: $0.sg) }
        guard !plans.isEmpty else { return nil }
        let acts = probes(w: w, k: 256, seed: 0x5752_2000)
        let normeds = probes(w: w, k: 8192, seed: 0x5752_3000)
        let combineds = acts.enumerated().map { i, a in
            contiguous(concatenated([a, (MLXRandom.normal([1, w, 4], key: MLXRandom.key(UInt64(0x5752_4000 + w * 8 + i))) * Float(0.5)).asType(.bfloat16)], axis: 2))
        }
        let actSums = acts.map { MLX.sum($0.asType(.float32).reshaped(w, 32, 8), axis: 2) }
        var verified = [HCUpPlan]()
        for plan in plans {
            let ok: Bool = (try? withError { fault -> Bool in
                try checkedEval(acts + normeds + combineds + actSums)
                for m in mixers {
                    guard let q = m.inputMixWeightUp as? QuantizedLinear,
                        let entry = tables[ObjectIdentifier(q)]
                    else { return false }
                    for j in acts.indices {
                        guard let got = plan.run(combineds[j], normeds[j], acts[j], entry.table),
                            let want = incumbent(m, combineds[j], normeds[j], acts[j], actSums[j]),
                            got.count == 2, want.count == 2
                        else { return false }
                        let eq = [
                            arrayEqual(got[0].view(dtype: .uint16), want[0].view(dtype: .uint16)),
                            arrayEqual(got[1].view(dtype: .uint16), want[1].view(dtype: .uint16)),
                        ]
                        try checkedEval(eq)
                        try fault.check()
                        if !eq.allSatisfy({ $0.item(Bool.self) }) { return false }
                    }
                }
                return true
            }) ?? false
            if ok { verified.append(plan) }
        }
        guard !verified.isEmpty else { say("hc-up", "W=\(w) mismatch"); return nil }
        var best: HCUpPlan? = nil
        for plan in verified {
            let prior = best
            let wins = (try? withError { _ -> Bool in
                try Qwen4ExpKernelChoice.preferAlternative(
                    "wide hc up accel\(w) \(plan.tag)", outputs: 8,
                    timeGraphConstruction: false, trials: 12, cutoff: 0.97
                ) { alt, t in
                    (0 ..< 4).flatMap { j -> [MLXArray] in
                        let m = cold[(4 * t + j) % cold.count]
                        let k = j & 1
                        guard let q = m.inputMixWeightUp as? QuantizedLinear,
                            let entry = tables[ObjectIdentifier(q)]
                        else { return [] }
                        if alt { return plan.run(combineds[k], normeds[k], acts[k], entry.table) ?? [] }
                        if let prior { return prior.run(combineds[k], normeds[k], acts[k], entry.table) ?? [] }
                        return incumbent(m, combineds[k], normeds[k], acts[k], actSums[k]) ?? []
                    }
                }
            }) ?? false
            if wins { best = plan }
        }
        say("hc-up", "W=\(w) -> \(best.map { "serves \($0.tag)" } ?? "incumbent stays")")
        return best.map { HCUpBank(stream: .default, entries: tables, width: w, plan: $0) }
    }

    static func prepareSharedGUTables(_ blocks: [Qwen35SparseMoeBlock]) -> [Qwen4ExpWideWindow.MatrixBank.Key: Table]? {
        guard sharedEnabled, !blocks.isEmpty, Device.defaultDevice().deviceType == .gpu,
            probeLayout(mt: 32, nt: 32, sg: 1, bopK: 64) != nil else { return nil }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        let need = (blocks.count + 4) * 1024 * (2048 + 256)
        guard Memory.activeMemory + need <= cap / 10 * 8 else { say("shared-gu", "no room"); return nil }
        let made: [Qwen4ExpWideWindow.MatrixBank.Key: Table]? = try? withError { fault in
            var dict = [Qwen4ExpWideWindow.MatrixBank.Key: Table]()
            for b in blocks {
                guard let g = b.sharedExpert.gateProj as? QuantizedLinear, let gb = g.biases,
                    let u = b.sharedExpert.upProj as? QuantizedLinear, let ub = u.biases,
                    g.bits == 8, u.bits == 8, g.groupSize == 128, u.groupSize == 128,
                    g.mode == .affine, u.mode == .affine,
                    let key = Qwen4ExpWideWindow.MatrixBank.key(g.weight, g.scales, gb)
                else { return nil }
                let wCat = contiguous(concatenated([g.weight, u.weight], axis: 0))
                let sCat = contiguous(concatenated([g.scales, u.scales], axis: 0))
                let bCat = contiguous(concatenated([gb, ub], axis: 0))
                guard let table = try makeTable(weight: wCat, scales: sCat, biases: bCat, k: 2048, n: 1024, groupSize: 128)
                else { return nil }
                try fault.check()
                dict[key] = table
            }
            return dict
        }
        return made?.count == blocks.count ? made : nil
    }

    static func prepareSharedDownTables(_ blocks: [Qwen35SparseMoeBlock]) -> [Qwen4ExpWideWindow.MatrixBank.Key: Table]? {
        guard sharedEnabled, !blocks.isEmpty, Device.defaultDevice().deviceType == .gpu,
            probeLayout(mt: 32, nt: 32, sg: 1, bopK: 16) != nil else { return nil }
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        let need = (blocks.count + 4) * 2048 * (512 + 64)
        guard Memory.activeMemory + need <= cap / 10 * 8 else { say("shared-down", "no room"); return nil }
        let made: [Qwen4ExpWideWindow.MatrixBank.Key: Table]? = try? withError { fault in
            var dict = [Qwen4ExpWideWindow.MatrixBank.Key: Table]()
            for b in blocks {
                guard let d = b.sharedExpert.downProj as? QuantizedLinear, let db = d.biases,
                    d.bits == 8, d.groupSize == 128, d.mode == .affine,
                    let key = Qwen4ExpWideWindow.MatrixBank.key(d.weight, d.scales, db),
                    let table = try makeTable(weight: d.weight, scales: d.scales, biases: db, k: 512, n: 2048, groupSize: 128)
                else { return nil }
                try fault.check()
                dict[key] = table
            }
            return dict
        }
        return made?.count == blocks.count ? made : nil
    }

    static func raceSharedGU(
        rows w: Int,
        blocks: [Qwen35SparseMoeBlock],
        tables: [Qwen4ExpWideWindow.MatrixBank.Key: Table],
        incumbent: (Qwen35SparseMoeBlock, MLXArray) -> [MLXArray]?
    ) -> SharedGUBank? {
        guard sharedEnabled, widths.contains(w) else { return nil }
        let p = rowsLaunched(w)
        let plans = tilesShared(p: p, n: 1024).compactMap { makeSharedGUPlan(w: w, mt: $0.mt, nt: $0.nt, sg: $0.sg) }
        guard !plans.isEmpty else { return nil }
        let xs = probes(w: w, k: 2048, seed: 0x5752_5000)
        func runBlock(_ plan: SharedGUPlan, _ b: Qwen35SparseMoeBlock, _ x: MLXArray) -> [MLXArray]? {
            guard let g = b.sharedExpert.gateProj as? QuantizedLinear, let gb = g.biases,
                let gl = b.sharedExpertGate as? QuantizedLinear, let glb = gl.biases,
                let key = Qwen4ExpWideWindow.MatrixBank.key(g.weight, g.scales, gb),
                let table = tables[key]
            else { return nil }
            return plan.run(x, table, gl.weight, gl.scales, glb)
        }
        var verified = [SharedGUPlan]()
        for plan in plans {
            let ok: Bool = (try? withError { fault -> Bool in
                try checkedEval(xs)
                for b in blocks {
                    for x in xs {
                        guard let got = runBlock(plan, b, x), let want = incumbent(b, x),
                            got.count == 2, want.count == 2
                        else { return false }
                        let eq = [
                            arrayEqual(got[0].view(dtype: .uint16), want[0].view(dtype: .uint16)),
                            arrayEqual(got[1].view(dtype: .uint16), want[1].view(dtype: .uint16)),
                        ]
                        try checkedEval(eq)
                        try fault.check()
                        if !eq.allSatisfy({ $0.item(Bool.self) }) { return false }
                    }
                }
                return true
            }) ?? false
            if ok { verified.append(plan) }
        }
        guard !verified.isEmpty else { say("shared-gu", "W=\(w) mismatch"); return nil }
        let cold = blocks.count >= 16 ? (0 ..< 16).map { blocks[$0 * (blocks.count - 1) / 15] } : blocks
        var best: SharedGUPlan? = nil
        for plan in verified {
            let prior = best
            let wins = (try? withError { _ -> Bool in
                try Qwen4ExpKernelChoice.preferAlternative(
                    "wide shared gu accel\(w) \(plan.tag)", outputs: 8,
                    timeGraphConstruction: false, trials: 16, cutoff: 0.97
                ) { alt, t in
                    (0 ..< 4).flatMap { j -> [MLXArray] in
                        let b = cold[(4 * t + j) % cold.count], x = xs[j & 1]
                        if alt { return runBlock(plan, b, x) ?? [] }
                        if let prior { return runBlock(prior, b, x) ?? [] }
                        return incumbent(b, x) ?? []
                    }
                }
            }) ?? false
            if wins { best = plan }
        }
        say("shared-gu", "W=\(w) -> \(best.map { "serves \($0.tag)" } ?? "incumbent stays")")
        return best.map { SharedGUBank(stream: .default, entries: tables, rows: w, plan: $0, bound: nil) }
    }

    static func raceSharedDown(
        rows w: Int,
        blocks: [Qwen35SparseMoeBlock],
        tables: [Qwen4ExpWideWindow.MatrixBank.Key: Table],
        incumbent: (Qwen35SparseMoeBlock, MLXArray, MLXArray, MLXArray) -> MLXArray?
    ) -> SharedDownBank? {
        guard sharedEnabled, widths.contains(w) else { return nil }
        let p = rowsLaunched(w)
        let plans = tilesShared(p: p, n: 2048).compactMap { makeSharedDownPlan(w: w, mt: $0.mt, nt: $0.nt, sg: $0.sg) }
        guard !plans.isEmpty else { return nil }
        let xs = probes(w: w, k: 512, seed: 0x5752_6000).map { $0.reshaped(w, 512) }
        let yps = (0 ..< xs.count).map { i in
            (MLXRandom.normal([w, 8, 2048], key: MLXRandom.key(UInt64(0x5752_7000 + w * 8 + i))) * Float(0.25)).asType(.bfloat16)
        }
        let gates = (0 ..< xs.count).map { i in
            (MLXRandom.normal([1, w, 1], key: MLXRandom.key(UInt64(0x5752_8000 + w * 8 + i))) * Float(0.5)).asType(.bfloat16)
        }
        func runBlock(_ plan: SharedDownPlan, _ b: Qwen35SparseMoeBlock, _ x: MLXArray, _ yp: MLXArray, _ gate: MLXArray) -> MLXArray? {
            guard let d = b.sharedExpert.downProj as? QuantizedLinear, let db = d.biases,
                let key = Qwen4ExpWideWindow.MatrixBank.key(d.weight, d.scales, db),
                let table = tables[key]
            else { return nil }
            return plan.run(x, table, yp, gate)
        }
        var verified = [SharedDownPlan]()
        for plan in plans {
            let ok: Bool = (try? withError { fault -> Bool in
                try checkedEval(xs + yps + gates)
                for b in blocks {
                    for j in xs.indices {
                        guard let got = runBlock(plan, b, xs[j], yps[j], gates[j]),
                            let want = incumbent(b, xs[j], yps[j], gates[j])
                        else { return false }
                        let eq = arrayEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
                        try checkedEval(eq)
                        try fault.check()
                        if !eq.item(Bool.self) { return false }
                    }
                }
                return true
            }) ?? false
            if ok { verified.append(plan) }
        }
        guard !verified.isEmpty else { say("shared-down", "W=\(w) mismatch"); return nil }
        let cold = blocks.count >= 16 ? (0 ..< 16).map { blocks[$0 * (blocks.count - 1) / 15] } : blocks
        var best: SharedDownPlan? = nil
        for plan in verified {
            let prior = best
            let wins = (try? withError { _ -> Bool in
                try Qwen4ExpKernelChoice.preferAlternative(
                    "wide shared down accel\(w) \(plan.tag)", outputs: 4,
                    timeGraphConstruction: false, trials: 16, cutoff: 0.97
                ) { alt, t in
                    (0 ..< 4).compactMap { j -> MLXArray? in
                        let b = cold[(4 * t + j) % cold.count], k = j & 1
                        if alt { return runBlock(plan, b, xs[k], yps[k], gates[k]) }
                        if let prior { return runBlock(prior, b, xs[k], yps[k], gates[k]) }
                        return incumbent(b, xs[k], yps[k], gates[k])
                    }
                }
            }) ?? false
            if wins { best = plan }
        }
        say("shared-down", "W=\(w) -> \(best.map { "serves \($0.tag)" } ?? "incumbent stays")")
        return best.map { SharedDownBank(stream: .default, entries: tables, rows: w, plan: $0, bound: nil) }
    }

    // MARK: - Metal Kernels

    private static let tensorHeader = """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;
        #define REST 252.0f
        template <typename U>
        inline U accel_sigmoid(U x) {
          auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
          return (x < 0) ? y : 1 - y;
        }
        template <typename U>
        inline U accel_hc_activate(U value) {
          U scaled = value / U(4.0f);
          U gate = accel_sigmoid(scaled);
          return scaled * gate;
        }
        """

    private static let layoutProbeKernel = MLXFast.metalKernel(
        name: "qwen4_accel_hc_probe", inputNames: ["dummy"], outputNames: ["caps", "coords"],
        source: """
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> H(const_cast<device int8_t*>((const device int8_t*)dummy), dextents<int32_t, 2>(64, MT));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>((const device bfloat*)dummy), dextents<int32_t, 2>(64, MT));
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>((const device int8_t*)dummy), dextents<int32_t, 2>(64, NT));
            constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc, execution_simdgroups<SG>> op;
            auto h0 = H.template slice<64, MT>(0, 0); auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
            auto ih = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
            auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>((const device bfloat*)dummy), dextents<int32_t, 2>(BOP_K, MT));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>((const device bfloat*)dummy), dextents<int32_t, 2>(BOP_K, NT));
            constexpr auto small = matmul2d_descriptor(MT, NT, BOP_K, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<small, execution_simdgroups<SG>> bop;
            auto ps = P.template slice<BOP_K, MT>(0, 0); auto zs = Z.template slice<BOP_K, NT>(0, 0);
            auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
            const uint tid = thread_position_in_threadgroup.x;
            const int ch = int(ih.get_capacity()), cl = int(il.get_capacity()), cb = int(ib.get_capacity());
            if (tid == 0u) { caps[0] = ch; caps[1] = cl; caps[2] = cb; }
            const int lim = min(ch, int(MAX_CAP));
            for (int e = 0; e < int(MAX_CAP); ++e) {
              int val = -1;
              if (e < lim) {
                const bool vh = ih.is_valid_element(uint16_t(e));
                const bool vl = il.is_valid_element(uint16_t(e));
                const bool vb = ib.is_valid_element(uint16_t(e));
                if (vh != vl || vh != vb) {
                  val = -2;
                } else if (vh) {
                  const auto ah = ih.get_multidimensional_index(uint16_t(e));
                  const auto al = il.get_multidimensional_index(uint16_t(e));
                  const auto ab = ib.get_multidimensional_index(uint16_t(e));
                  if (ah[0] != al[0] || ah[1] != al[1] || ah[0] != ab[0] || ah[1] != ab[1]) {
                    val = -2;
                  } else {
                    val = int(ah[1]) * int(NT) + int(ah[0]);
                  }
                }
              }
              coords[tid * uint(MAX_CAP) + uint(e)] = val;
            }
            """,
        header: tensorHeader, ensureRowContiguous: true)

    private static func columnsKernel(interleave4: Bool) -> MLXFast.MLXFastKernel {
        interleave4 ? columnsInterleave4 : columnsPlain
    }

    private static func makeColumnsKernel(interleave4: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: interleave4 ? "qwen4_accel_hc_cols_i4" : "qwen4_accel_hc_cols",
            inputNames: ["w", "sc", "bi"], outputNames: ["codes", "pairs", "caps"],
            source: """
                const uint g = thread_position_in_threadgroup.x, n = threadgroup_position_in_grid.y;
                const uint orig_n = \(interleave4 ? "((n & 3u) * 2048u + (n >> 2u))" : "n");
                const device uint* src = w + orig_n * uint(K / 4) + g * 16u;
                device char4* dst = (device char4*)(codes + n * uint(K) + g * 64u);
                int s1 = 0, s2 = 0;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0; i < 16u; ++i) {
                  const uchar4 u = as_type<uchar4>(src[i]);
                  const int4 c = int4(u) - 128;
                  dst[i] = char4(c);
                  s1 += (c.x + c.y) + (c.z + c.w);
                  s2 += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
                }
                const uint cg = orig_n * uint(K / G) + (g / uint(G / 64));
                const bfloat s0 = sc[cg], b0 = bi[cg];
                const float s = float(s0), b = float(b0), shifted = fma(s, 128.0f, b);
                const float own = s * s * float(s2), flat = 64.0f * shifted * shifted;
                const float whole = own + 2.0f * s * shifted * float(s1) + flat;
                const float norm = sqrt(max(own, whole) + 0x1p-20f * (own + flat)) * (1.0f + 0x1p-20f);
                const float level = max(metal::abs(b), metal::abs(shifted) * (1.0f + 0x1p-20f));
                const uint at = ((n >> 5u) * uint(K / 64) + g) * 64u + (n & 31u);
                pairs[at] = s0; pairs[at + 32u] = b0;
                caps[n * uint(LIM_K) + g] = as_type<bfloat>(ushort((as_type<uint>(norm) + 0xffffu) >> 16));
                caps[n * uint(LIM_K) + uint(K / 64) + g] = as_type<bfloat>(ushort((as_type<uint>(level) + 0xffffu) >> 16));
                if (g == 0u) {
                  for (uint z = uint(K / 32); z < uint(LIM_K); ++z) {
                    caps[n * uint(LIM_K) + z] = bfloat(0.0f);
                  }
                }
                """,
            header: "using namespace metal;\n", ensureRowContiguous: true)
    }

    private static let columnsPlain = makeColumnsKernel(interleave4: false)
    private static let columnsInterleave4 = makeColumnsKernel(interleave4: true)

    private static let rowsKernel = MLXFast.metalKernel(
        name: "qwen4_accel_hc_rows", inputNames: ["x"], outputNames: ["top", "rest", "grp", "lim"],
        source: """
            const uint m = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
            constexpr uint ITERS = uint(K) / (uint(SGS) * 256u);
            for (uint kk = 0; kk < ITERS; ++kk) {
              const uint col = (kk * uint(SGS) + sid) * 256u + lane * 8u;
              const uint4 raw = *(const device uint4*)(x + m * uint(K) + col);
              const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
              const float4 aa = abs(a), ab = abs(b);
              float gm = max(max(max(aa.x, aa.y), max(aa.z, aa.w)), max(max(ab.x, ab.y), max(ab.z, ab.w)));
              gm = max(gm, simd_shuffle_xor(gm, 1)); gm = max(gm, simd_shuffle_xor(gm, 2)); gm = max(gm, simd_shuffle_xor(gm, 4));
              const int ex = int(as_type<uint>(gm) >> 23) - 127;
              const bool usable = gm == 0.0f || (ex > -40 && ex < 60), some = usable && gm != 0.0f;
              const float up = some ? as_type<float>(uint(6 - ex + 127) << 23) : 0.0f;
              const float unit = some ? as_type<float>(uint(ex - 6 + 127) << 23) : 0.0f;
              const float4 fa = min(rint(a * up), 127.0f), fb = min(rint(b * up), 127.0f);
              *(device char4*)(top + m * uint(K) + col) = char4(int4(fa));
              *(device char4*)(top + m * uint(K) + col + 4u) = char4(int4(fb));
              const float4 la = a - fa * unit, lb = b - fb * unit;
              ((device bfloat4*)(rest + m * uint(K) + col))[0] = bfloat4(la);
              ((device bfloat4*)(rest + m * uint(K) + col))[1] = bfloat4(lb);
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
              const uint step = kk * uint(SGS) + sid, steps = uint(K / 256);
              const uint extra = steps <= 2u ? 5u : 4u;
              float ao = fma(sqrt(sq), float(steps - max(step, 1u) + extra), pre); ao *= ao;
              const float4 ea = abs(la), eb = abs(lb);
              float rmass = (ea.x + ea.y + ea.z + ea.w) + (eb.x + eb.y + eb.z + eb.w), rsq = dot(la, la) + dot(lb, lb);
              float along = abs(s), total = s;
            #define RED8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
            #define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));
              RED8(ao) RED8(total) RED8(along) RED8(walk) RED8(mass) RED8(rmass) RED8(rsq) LOW8(low)
              const bool sumExact = mass == 0.0f || (mass * 1.01f < LSB(low) * 131072.0f && low > 0x1p-100f);
              const float left = rmass == 0.0f ? 0.0f : REST * (sqrt(rsq) + 0x1p-58f);
              const float grow = 1.0f + 0x1p-10f;
              const float weight = usable ? (sqrt(ao) + left) * grow : INFINITY;
              const float flat = usable ? (3.0f * abs(total) + 2.0f * along + walk + (sumExact ? 0.0f : abs(total) + 2.0f * along + walk)) * grow : INFINITY;
              if ((lane & 7u) == 0u) {
                ((device float2*)grp)[m * uint(K / 64) + (col >> 6u)] = float2(usable ? total : NAN, unit);
            #define UP16(v) as_type<bfloat>(ushort((as_type<uint>(v) + 0xffffu) >> 16))
                lim[m * uint(LIM_K) + (col >> 6u)] = UP16(usable ? weight : 0.0f);
                lim[m * uint(LIM_K) + uint(K / 64) + (col >> 6u)] = UP16(usable ? flat : 0.0f);
              }
            }
            if (sid == 0u && lane == 0u) {
              for (uint z = uint(K / 32); z < uint(LIM_K); ++z) {
                lim[m * uint(LIM_K) + z] = bfloat(0.0f);
              }
            }
            """,
        header: tensorHeader, ensureRowContiguous: true)

    private static func makeProductKernel(gw: Int, fusedHCUp: Bool) -> MLXFast.MLXFastKernel {
        let inputs = fusedHCUp
            ? ["top", "rest", "grp", "lim", "w", "co", "cl", "normed"]
            : ["top", "rest", "grp", "lim", "w", "co", "cl"]
        let fvec = gw == 4 ? "float4" : "float2"
        let bvec = gw == 4 ? "bfloat4" : "bfloat2"
        let b4 = gw == 4 ? "bool4" : "bool2"
        let ihLoad = gw == 4
            ? "int4(ih[4 * c], ih[4 * c + 1], ih[4 * c + 2], ih[4 * c + 3])"
            : "int2(ih[2 * c], ih[2 * c + 1])"
        let ilLoad = gw == 4
            ? "float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3])"
            : "float2(il[2 * c], il[2 * c + 1])"
        let ibLoad = gw == 4
            ? "float4(ib[4 * c], ib[4 * c + 1], ib[4 * c + 2], ib[4 * c + 3])"
            : "float2(ib[2 * c], ib[2 * c + 1])"
        let epilogue: String
        if fusedHCUp {
            epilogue = """
                if (m < uint(W_REAL)) {
                  const uint col = n >> 2u;
                  const bool all_same = same.x && same.y && same.z && same.w;
                  if (all_same) {
                    const bfloat s0 = accel_sigmoid(a.x) * normed[m * 8192u + col] + bfloat(0.0f);
                    const bfloat s1 = accel_sigmoid(a.y) * normed[m * 8192u + col + 2048u] + bfloat(0.0f);
                    const bfloat s2 = accel_sigmoid(a.z) * normed[m * 8192u + col + 4096u] + bfloat(0.0f);
                    const bfloat s3 = accel_sigmoid(a.w) * normed[m * 8192u + col + 6144u] + bfloat(0.0f);
                    y[m * 2048u + col] = (s3 + (s2 + (s1 + s0))) * bfloat(0.25f);
                  }
                  mask[m * 2048u + col] = all_same ? uchar(0u) : uchar(1u);
                }
                """
        } else {
            let maskExpr = gw == 4
                ? "uchar((same.x ? 0u : 1u) | (same.y ? 0u : 2u) | (same.z ? 0u : 4u) | (same.w ? 0u : 8u))"
                : "uchar((same.x ? 0u : 1u) | (same.y ? 0u : 2u))"
            let shift = gw == 4 ? "2u" : "1u"
            epilogue = """
                if (m < uint(W_REAL)) {
                  *(device \(bvec)*)(y + m * uint(N) + n) = a;
                  mask[m * uint(N / \(gw)) + (n >> \(shift))] = \(maskExpr);
                }
                """
        }
        return MLXFast.metalKernel(
            name: "qwen4_accel_hc_prod_g\(gw)" + (fusedHCUp ? "_fup" : ""),
            inputNames: inputs, outputNames: ["y", "mask"],
            source: """
                const uint m0 = threadgroup_position_in_grid.x * uint(MT), n0 = threadgroup_position_in_grid.y * uint(NT);
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> H(const_cast<device int8_t*>(top) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(w) + n0 * uint(K), dextents<int32_t, 2>(K, NT));
                constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<desc, execution_simdgroups<SG>> op;
                auto h0 = H.template slice<64, MT>(0, 0); auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
                auto ih = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
                auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
                constexpr uint C = uint(CAP), G = C / \(gw)u;
                \(fvec) tot[G]; ushort mi[G], ni[G]; bool on[G];
                \(fvec) run[G];
                _Pragma("clang loop unroll(full)")
                for (uint16_t c = 0; c < G; ++c) {
                  const auto at = ih.get_multidimensional_index(uint16_t(\(gw) * c));
                  tot[c] = 0; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]); on[c] = ih.is_valid_element(uint16_t(\(gw) * c));
                  run[c] = 0;
                }
                _Pragma("clang loop unroll(disable)")
                for (int g = 0; g < K / 64; ++g) {
                  auto hs = H.template slice<64, MT>(g * 64, 0); auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
                  op.run(hs, ys, ih);
                  op.run(ls, ys, il);
                  _Pragma("clang loop unroll(full)")
                  for (uint16_t c = 0; c < G; ++c) {
                    if (!on[c]) continue;
                    const uint m = m0 + mi[c], n = n0 + ni[c];
                    const float2 gx = ((const device float2*)grp)[m * uint(K / 64) + uint(g)];
                    const uint p = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + (n & 31u);
                    const \(fvec) sv = \(fvec)(*(const device \(bvec)*)(co + p));
                    const \(fvec) bv = \(fvec)(*(const device \(bvec)*)(co + p + 32u));
                    const \(fvec) bp = fma(sv, 128.0f, bv);
                    const \(fvec) dg = fma(\(fvec)(\(ihLoad)), gx.y, \(ilLoad));
                    const \(fvec) t = fma(dg, sv, gx.x * bp);
                    tot[c] += t;
                    run[c] += fma(abs(t), 5.0f, abs(tot[c]));
                  }
                }
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * uint(LIM_K), dextents<int32_t, 2>(LIM_K, MT));
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl) + n0 * uint(LIM_K), dextents<int32_t, 2>(LIM_K, NT));
                constexpr uint BOP_STEPS = uint(LIM_K) / uint(BOP_K);
                constexpr auto small = matmul2d_descriptor(MT, NT, BOP_K, false, true, false,
                  BOP_STEPS > 1u ? matmul2d_descriptor::mode::multiply_accumulate : matmul2d_descriptor::mode::multiply);
                matmul2d<small, execution_simdgroups<SG>> bop;
                auto ps0 = P.template slice<BOP_K, MT>(0, 0); auto zs0 = Z.template slice<BOP_K, NT>(0, 0);
                auto ib = bop.template get_destination_cooperative_tensor<decltype(ps0), decltype(zs0), float>();
                if constexpr (BOP_STEPS > 1u) {
                  _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < C; ++i) ib[i] = 0.0f;
                  _Pragma("clang loop unroll(disable)")
                  for (uint bs = 0; bs < BOP_STEPS; ++bs) {
                    auto ps = P.template slice<BOP_K, MT>(int(bs * uint(BOP_K)), 0);
                    auto zs = Z.template slice<BOP_K, NT>(int(bs * uint(BOP_K)), 0);
                    bop.run(ps, zs, ib);
                  }
                } else {
                  bop.run(ps0, zs0, ib);
                }
                _Pragma("clang loop unroll(full)")
                for (uint16_t c = 0; c < G; ++c) {
                  if (!on[c]) continue;
                  const uint m = m0 + mi[c], n = n0 + ni[c];
                  const \(fvec) d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + \(ibLoad));
                  const \(bvec) a = \(bvec)(tot[c] - d), b = \(bvec)(tot[c] + d);
                  const \(b4) same = a == b && isfinite(d) && isfinite(a) && abs(tot[c]) > 0x1p-60f;
                  \(epilogue)
                }
                """,
            header: tensorHeader, ensureRowContiguous: true)
    }

    private static let productG4 = makeProductKernel(gw: 4, fusedHCUp: false)
    private static let productG2 = makeProductKernel(gw: 2, fusedHCUp: false)
    private static let productG4FusedHCUp = makeProductKernel(gw: 4, fusedHCUp: true)

    private static func productKernel(gw: Int, fusedHCUp: Bool) -> MLXFast.MLXFastKernel {
        if fusedHCUp { return productG4FusedHCUp }
        return gw == 4 ? productG4 : productG2
    }

    private static func maskOwnExpr(gw: Int, offsetExpr: String) -> String {
        if gw == 4 {
            return "lane < 8u ? (uint(mask[\(offsetExpr) + lane]) << (lane * 4u)) : 0u"
        } else {
            return "lane < 16u ? (uint(mask[\(offsetExpr) + lane]) << (lane * 2u)) : 0u"
        }
    }

    private static func makeRedoHCDownKernel(gw: Int) -> MLXFast.MLXFastKernel {
        let maskOff = "m * uint(N / \(gw)) + (first >> \(gw == 4 ? 2 : 1)u)"
        let own = maskOwnExpr(gw: gw, offsetExpr: maskOff)
        return MLXFast.metalKernel(
            name: "qwen4_accel_hc_down_redo_g\(gw)",
            inputNames: ["x", "w", "sc", "bi", "mask", "y1", "inject_w", "inject_s", "inject_b"],
            outputNames: ["combined", "act", "act_sums"],
            source: """
                const uint lane = thread_index_in_simdgroup;
                const uint gid = threadgroup_position_in_grid.y;
                if (gid >= uint(W) * 8u) {
                  const uint t0 = (gid - uint(W) * 8u) * 4u;
                  float acc[4][4] = {};
                  #pragma clang loop unroll(disable)
                  for (uint k = 0u; k < 8192u; k += 128u) {
                    const uint col = k + lane * 4u, grp = col >> 6u, wi = col >> 2u;
                    float4 a[4]; float sm[4];
                    _Pragma("clang loop unroll(full)") for (int t = 0; t < 4; ++t) {
                      const device packed_ushort4* p = (const device packed_ushort4*)(x + (t0 + uint(t)) * 8192u + col);
                      a[t] = float4(as_type<bfloat4>(ushort4(p[0])));
                      sm[t] = ((a[t].x + a[t].y) + a[t].z) + a[t].w;
                    }
                    _Pragma("clang loop unroll(full)") for (int r = 0; r < 4; ++r) {
                      const uint pw1 = inject_w[uint(r) * 2048u + wi];
                      const half2 ev = as_type<half2>((pw1 & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                      const half2 od = as_type<half2>(((pw1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                      const float4 c = float4(float(ev.x), float(od.x), float(ev.y), float(od.y));
                      const float s = float(inject_s[uint(r) * 128u + grp]), b = float(inject_b[uint(r) * 128u + grp]);
                      _Pragma("clang loop unroll(full)") for (int t = 0; t < 4; ++t) {
                        float q = 0.0f;
                        q += a[t].x * c.x; q += a[t].y * c.y; q += a[t].z * c.z; q += a[t].w * c.w;
                        acc[t][r] += s * q + sm[t] * b;
                      }
                    }
                  }
                  float flat[16];
                  _Pragma("clang loop unroll(full)") for (int t = 0; t < 4; ++t)
                    _Pragma("clang loop unroll(full)") for (int r = 0; r < 4; ++r) flat[t * 4 + r] = acc[t][r];
                  float h8[8];
                  { const bool u = (lane & 1u) != 0u;
                    _Pragma("clang loop unroll(full)") for (int i = 0; i < 8; ++i)
                      h8[i] = select(flat[2*i], flat[2*i+1], u) + simd_shuffle_xor(select(flat[2*i+1], flat[2*i], u), ushort(1)); }
                  float h4[4];
                  { const bool u = (lane & 2u) != 0u;
                    _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i)
                      h4[i] = select(h8[2*i], h8[2*i+1], u) + simd_shuffle_xor(select(h8[2*i+1], h8[2*i], u), ushort(2)); }
                  float h2[2];
                  { const bool u = (lane & 4u) != 0u;
                    _Pragma("clang loop unroll(full)") for (int i = 0; i < 2; ++i)
                      h2[i] = select(h4[2*i], h4[2*i+1], u) + simd_shuffle_xor(select(h4[2*i+1], h4[2*i], u), ushort(4)); }
                  float hv;
                  { const bool u = (lane & 8u) != 0u;
                    hv = select(h2[0], h2[1], u) + simd_shuffle_xor(select(h2[1], h2[0], u), ushort(8)); }
                  hv = hv + simd_shuffle_xor(hv, ushort(16));
                  if (lane < 16u) {
                    const uint tok = t0 + (lane >> 2u), row = lane & 3u;
                    combined[tok * 260u + 256u + row] = bfloat(hv);
                  }
                  return;
                }
                const uint m = gid >> 3u, first = (gid & 7u) * 32u, col = first + lane;
                uint bits = simd_or(\(own));
                bfloat val = y1[m * uint(N) + col];
                if (bits != 0u) {
                  const device bfloat* xr = x + m * uint(K) + lane * 8u;
                  while (bits != 0u) {
                    const uint b0 = ctz(bits); bits &= bits - 1u;
                    uint cnt = 1u, b1 = b0, b2 = b0, b3 = b0;
                    if (bits != 0u) { b1 = ctz(bits); bits &= bits - 1u; cnt = 2u; }
                    if (bits != 0u) { b2 = ctz(bits); bits &= bits - 1u; cnt = 3u; }
                    if (bits != 0u) { b3 = ctz(bits); bits &= bits - 1u; cnt = 4u; }
                    const uint n0 = first + b0, n1 = first + b1, n2 = first + b2, n3 = first + b3;
                    const device int8_t* w0 = w + n0 * uint(K) + lane * 8u;
                    const device int8_t* w1 = w + n1 * uint(K) + lane * 8u;
                    const device int8_t* w2 = w + n2 * uint(K) + lane * 8u;
                    const device int8_t* w3 = w + n3 * uint(K) + lane * 8u;
                    const uint c0 = n0 * uint(K / 64) + (lane >> 3u);
                    const uint c1 = n1 * uint(K / 64) + (lane >> 3u);
                    const uint c2 = n2 * uint(K / 64) + (lane >> 3u);
                    const uint c3 = n3 * uint(K / 64) + (lane >> 3u);
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    #pragma clang loop unroll(disable)
                    for (uint i = 0; i < uint(K / 256); ++i) {
                      const uint4 xw = *(const device uint4*)(xr + i * 256u);
                      const float4 xa = float4(as_type<bfloat4>(xw.xy)), xc = float4(as_type<bfloat4>(xw.zw));
                      float sm = 0.0f;
                      sm += xa.x; sm += xa.y; sm += xa.z; sm += xa.w; sm += xc.x; sm += xc.y; sm += xc.z; sm += xc.w;
                      const uint ci = i * 4u;
                      {
                        const uint2 ww = *(const device uint2*)(w0 + i * 256u) ^ 0x80808080u;
                        const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
                        float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
                        s0 += fma(float(sc[c0 + ci]), q, sm * float(bi[c0 + ci]));
                      }
                      if (cnt > 1u) {
                        const uint2 ww = *(const device uint2*)(w1 + i * 256u) ^ 0x80808080u;
                        const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
                        float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
                        s1 += fma(float(sc[c1 + ci]), q, sm * float(bi[c1 + ci]));
                      }
                      if (cnt > 2u) {
                        const uint2 ww = *(const device uint2*)(w2 + i * 256u) ^ 0x80808080u;
                        const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
                        float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
                        s2 += fma(float(sc[c2 + ci]), q, sm * float(bi[c2 + ci]));
                      }
                      if (cnt > 3u) {
                        const uint2 ww = *(const device uint2*)(w3 + i * 256u) ^ 0x80808080u;
                        const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
                        float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
                        s3 += fma(float(sc[c3 + ci]), q, sm * float(bi[c3 + ci]));
                      }
                    }
                    s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 4); s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 16);
                    if (lane == b0) val = bfloat(s0);
                    if (cnt > 1u) { s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 4); s1 += simd_shuffle_xor(s1, 8); s1 += simd_shuffle_xor(s1, 16); if (lane == b1) val = bfloat(s1); }
                    if (cnt > 2u) { s2 += simd_shuffle_xor(s2, 1); s2 += simd_shuffle_xor(s2, 2); s2 += simd_shuffle_xor(s2, 4); s2 += simd_shuffle_xor(s2, 8); s2 += simd_shuffle_xor(s2, 16); if (lane == b2) val = bfloat(s2); }
                    if (cnt > 3u) { s3 += simd_shuffle_xor(s3, 1); s3 += simd_shuffle_xor(s3, 2); s3 += simd_shuffle_xor(s3, 4); s3 += simd_shuffle_xor(s3, 8); s3 += simd_shuffle_xor(s3, 16); if (lane == b3) val = bfloat(s3); }
                  }
                }
                combined[m * 260u + col] = val;
                const bfloat a = accel_hc_activate(val);
                act[m * 256u + col] = a;
                float part = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 8u; ++j)
                  part += simd_shuffle(float(a), ushort((lane & 24u) + j));
                if ((lane & 7u) == 0u) act_sums[m * 32u + (col >> 3u)] = part;
                """,
            header: tensorHeader, ensureRowContiguous: true)
    }

    private static let redoHCDownG4 = makeRedoHCDownKernel(gw: 4)
    private static let redoHCDownG2 = makeRedoHCDownKernel(gw: 2)
    private static func redoHCDownKernel(gw: Int) -> MLXFast.MLXFastKernel { gw == 4 ? redoHCDownG4 : redoHCDownG2 }

    private static func makeRedoHCUpKernel(gw: Int, fused: Bool) -> MLXFast.MLXFastKernel {
        let body: String
        if fused {
            body = """
                const uint m = gid >> 6u, first = (gid & 63u) * 32u, col = first + lane;
                const uchar dirty = mask[m * 2048u + col];
                bfloat out_val = y1[m * 2048u + col];
                uint bits = simd_or(dirty != 0u ? (1u << lane) : 0u);
                if (bits == 0u) {
                  mixed[m * 2048u + col] = out_val;
                  return;
                }
                const uint4 xw = *(const device uint4*)(x + m * 256u + lane * 8u);
                const float4 xa = float4(as_type<bfloat4>(xw.xy)), xc = float4(as_type<bfloat4>(xw.zw));
                float sm = 0.0f;
                sm += xa.x; sm += xa.y; sm += xa.z; sm += xa.w; sm += xc.x; sm += xc.y; sm += xc.z; sm += xc.w;
                while (bits != 0u) {
                  const uint bit = ctz(bits); bits &= bits - 1u;
                  const uint c = first + bit;
                  bfloat svals[4];
                  _Pragma("clang loop unroll(full)")
                  for (uint s = 0u; s < 4u; ++s) {
                    const uint n = c * 4u + s;
                    const uint orig_n = s * 2048u + c;
                    const uint2 ww = *(const device uint2*)(w + n * 256u + lane * 8u) ^ 0x80808080u;
                    const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
                    float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
                    const uint ci = orig_n * 4u + (lane >> 3u);
                    float sum = fma(float(sc[ci]), q, sm * float(bi[ci]));
                    sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
                    sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
                    svals[s] = bfloat(sum);
                  }
                  if (lane == bit) {
                    const bfloat t0 = accel_sigmoid(svals[0]) * normed[m * 8192u + c] + bfloat(0.0f);
                    const bfloat t1 = accel_sigmoid(svals[1]) * normed[m * 8192u + c + 2048u] + bfloat(0.0f);
                    const bfloat t2 = accel_sigmoid(svals[2]) * normed[m * 8192u + c + 4096u] + bfloat(0.0f);
                    const bfloat t3 = accel_sigmoid(svals[3]) * normed[m * 8192u + c + 6144u] + bfloat(0.0f);
                    out_val = (t3 + (t2 + (t1 + t0))) * bfloat(0.25f);
                  }
                }
                mixed[m * 2048u + col] = out_val;
                """
        } else {
            body = """
                const uint m = gid >> 6u, first = (gid & 63u) * 32u, col = first + lane;
                const uint base4 = m * 8192u + col * 4u;
                bfloat svals[4] = { y1[base4], y1[base4 + 1u], y1[base4 + 2u], y1[base4 + 3u] };
                const uint m0 = uint(mask[m * 4096u + col * 2u]);
                const uint m1 = uint(mask[m * 4096u + col * 2u + 1u]);
                const uint my_dirty = (m0 & 3u) | ((m1 & 3u) << 2u);
                uint bits = simd_or(my_dirty != 0u ? (1u << lane) : 0u);
                if (bits != 0u) {
                  const uint4 xw = *(const device uint4*)(x + m * 256u + lane * 8u);
                  const float4 xa = float4(as_type<bfloat4>(xw.xy)), xc = float4(as_type<bfloat4>(xw.zw));
                  float sm = 0.0f;
                  sm += xa.x; sm += xa.y; sm += xa.z; sm += xa.w; sm += xc.x; sm += xc.y; sm += xc.z; sm += xc.w;
                  while (bits != 0u) {
                    const uint bit = ctz(bits); bits &= bits - 1u;
                    const uint c = first + bit;
                    const uint dmask = simd_shuffle(my_dirty, ushort(bit));
                    _Pragma("clang loop unroll(full)")
                    for (uint s = 0u; s < 4u; ++s) {
                      if ((dmask & (1u << s)) == 0u) continue;
                      const uint n = c * 4u + s;
                      const uint orig_n = s * 2048u + c;
                      const uint2 ww = *(const device uint2*)(w + n * 256u + lane * 8u) ^ 0x80808080u;
                      const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
                      float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
                      const uint ci = orig_n * 4u + (lane >> 3u);
                      float sum = fma(float(sc[ci]), q, sm * float(bi[ci]));
                      sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
                      sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
                      if (lane == bit) svals[s] = bfloat(sum);
                    }
                  }
                }
                const bfloat t0 = accel_sigmoid(svals[0]) * normed[m * 8192u + col] + bfloat(0.0f);
                const bfloat t1 = accel_sigmoid(svals[1]) * normed[m * 8192u + col + 2048u] + bfloat(0.0f);
                const bfloat t2 = accel_sigmoid(svals[2]) * normed[m * 8192u + col + 4096u] + bfloat(0.0f);
                const bfloat t3 = accel_sigmoid(svals[3]) * normed[m * 8192u + col + 6144u] + bfloat(0.0f);
                mixed[m * 2048u + col] = (t3 + (t2 + (t1 + t0))) * bfloat(0.25f);
                """
        }
        return MLXFast.metalKernel(
            name: "qwen4_accel_hc_up_redo_g\(gw)" + (fused ? "_f" : ""),
            inputNames: ["x", "w", "sc", "bi", "mask", "y1", "normed", "combined"],
            outputNames: ["mixed", "injection"],
            source: """
                const uint lane = thread_index_in_simdgroup;
                const uint gid = threadgroup_position_in_grid.y;
                if (gid == uint(W) * 64u) {
                  for (uint l = lane; l < uint(W) * 4u; l += 32u) {
                    const bfloat v = combined[(l >> 2u) * 260u + 256u + (l & 3u)];
                    injection[l] = bfloat(2.0f) * accel_sigmoid(v / bfloat(4.0f));
                  }
                  return;
                }
                \(body)
                """,
            header: tensorHeader, ensureRowContiguous: true)
    }

    private static let redoHCUpG4Fused = makeRedoHCUpKernel(gw: 4, fused: true)
    private static let redoHCUpG2 = makeRedoHCUpKernel(gw: 2, fused: false)
    private static func redoHCUpKernel(gw: Int, fused: Bool) -> MLXFast.MLXFastKernel {
        fused ? redoHCUpG4Fused : redoHCUpG2
    }

    private static func makeRedoSharedGUKernel(gw: Int) -> MLXFast.MLXFastKernel {
        let shift = gw == 4 ? 2 : 1
        let ownG = maskOwnExpr(gw: gw, offsetExpr: "m * uint(N / \(gw)) + (first >> \(shift)u)")
        let ownU = maskOwnExpr(gw: gw, offsetExpr: "m * uint(N / \(gw)) + ((first + 512u) >> \(shift)u)")
        let qmvBase = Qwen4ExpExpertFront.wideGroupedHeader() ?? ""
        return MLXFast.metalKernel(
            name: "qwen4_accel_shared_gu_redo_g\(gw)",
            inputNames: ["x", "w", "sc", "bi", "mask", "y1", "w_l", "s_l", "b_l"],
            outputNames: ["y", "yl"],
            source: """
                const uint lane = thread_index_in_simdgroup;
                const uint gid = threadgroup_position_in_grid.y;
                if (gid >= uint(W) * 16u) {
                  const uint tok = gid - uint(W) * 16u;
                  float logit[4] = {};
                  qwen4_qmv_rows<bfloat, 8, 64, PPT2, 2048, 1>(
                      x + tok * 2048u, w_l, s_l, b_l, 0, lane, logit);
                  const float r = simd_sum(logit[0]);
                  if (lane == 0u) yl[tok] = bfloat(r);
                  return;
                }
                const uint m = gid >> 4u, first = (gid & 15u) * 32u, col = first + lane;
                uint open_g = simd_or(\(ownG));
                uint open_u = simd_or(\(ownU));
                bfloat gv = y1[m * 1024u + col];
                bfloat uv = y1[m * 1024u + 512u + col];
                if ((open_g | open_u) != 0u) {
                  const device bfloat* xr = x + m * 2048u + lane * 8u;
                  uint4 xw[8]; float sm[8];
                  _Pragma("clang loop unroll(full)")
                  for (uint i = 0; i < 8u; ++i) {
                    xw[i] = *(const device uint4*)(xr + i * 256u);
                    const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw));
                    float s = 0.0f;
                    s += xa.x; s += xa.y; s += xa.z; s += xa.w; s += xc.x; s += xc.y; s += xc.z; s += xc.w;
                    sm[i] = s;
                  }
                  while (open_g != 0u) {
                    const uint bit = ctz(open_g); open_g &= open_g - 1u;
                    const uint n = first + bit;
                    const device int8_t* wr = w + n * 2048u + lane * 8u;
                    const uint c0 = n * 16u + (lane >> 4u);
                    float sum = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (uint i = 0; i < 8u; ++i) {
                      const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw));
                      const uint2 ww = *(const device uint2*)(wr + i * 256u) ^ 0x80808080u;
                      const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
                      float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
                      sum += fma(float(sc[c0 + i * 2u]), q, sm[i] * float(bi[c0 + i * 2u]));
                    }
                    sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
                    sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
                    if (lane == bit) gv = bfloat(sum);
                  }
                  while (open_u != 0u) {
                    const uint bit = ctz(open_u); open_u &= open_u - 1u;
                    const uint n = 512u + first + bit;
                    const device int8_t* wr = w + n * 2048u + lane * 8u;
                    const uint c0 = n * 16u + (lane >> 4u);
                    float sum = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (uint i = 0; i < 8u; ++i) {
                      const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw));
                      const uint2 ww = *(const device uint2*)(wr + i * 256u) ^ 0x80808080u;
                      const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
                      float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
                      sum += fma(float(sc[c0 + i * 2u]), q, sm[i] * float(bi[c0 + i * 2u]));
                    }
                    sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
                    sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
                    if (lane == bit) uv = bfloat(sum);
                  }
                }
                const bfloat sv = Qwen4SharedSigmoid()(gv);
                y[m * 512u + col] = (gv * sv) * uv;
                """,
            header: qmvBase, ensureRowContiguous: true)
    }

    private static let redoSharedGUG4 = makeRedoSharedGUKernel(gw: 4)
    private static let redoSharedGUG2 = makeRedoSharedGUKernel(gw: 2)
    private static func redoSharedGUKernel(gw: Int) -> MLXFast.MLXFastKernel { gw == 4 ? redoSharedGUG4 : redoSharedGUG2 }

    private static func makeRedoSharedDownKernel(gw: Int) -> MLXFast.MLXFastKernel {
        let shift = gw == 4 ? 2 : 1
        let own = maskOwnExpr(gw: gw, offsetExpr: "m * uint(N / \(gw)) + (first >> \(shift)u)")
        return MLXFast.metalKernel(
            name: "qwen4_accel_shared_down_redo_g\(gw)",
            inputNames: ["x", "w", "sc", "bi", "mask", "y1", "yp", "gate"],
            outputNames: ["y"],
            source: """
                const uint lane = thread_index_in_simdgroup;
                const uint gid = threadgroup_position_in_grid.y;
                const uint m = gid >> 6u, first = (gid & 63u) * 32u, col = first + lane;
                uint bits = simd_or(\(own));
                bfloat val = y1[m * 2048u + col];
                if (bits != 0u) {
                  const device bfloat* xr = x + m * 512u + lane * 8u;
                  uint4 xw[2]; float sm[2];
                  _Pragma("clang loop unroll(full)")
                  for (uint i = 0; i < 2u; ++i) {
                    xw[i] = *(const device uint4*)(xr + i * 256u);
                    const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw));
                    float s = 0.0f;
                    s += xa.x; s += xa.y; s += xa.z; s += xa.w; s += xc.x; s += xc.y; s += xc.z; s += xc.w;
                    sm[i] = s;
                  }
                  while (bits != 0u) {
                    const uint bit = ctz(bits); bits &= bits - 1u;
                    const uint n = first + bit;
                    const device int8_t* wr = w + n * 512u + lane * 8u;
                    const uint c0 = n * 4u + (lane >> 4u);
                    float sum = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (uint i = 0; i < 2u; ++i) {
                      const float4 xa = float4(as_type<bfloat4>(xw[i].xy)), xc = float4(as_type<bfloat4>(xw[i].zw));
                      const uint2 ww = *(const device uint2*)(wr + i * 256u) ^ 0x80808080u;
                      const float4 pa = xa * float4(as_type<uchar4>(ww.x)), pc = xc * float4(as_type<uchar4>(ww.y));
                      float q = pa.x; q += pa.y; q += pa.z; q += pa.w; q += pc.x; q += pc.y; q += pc.z; q += pc.w;
                      sum += fma(float(sc[c0 + i * 2u]), q, sm[i] * float(bi[c0 + i * 2u]));
                    }
                    sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
                    sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
                    if (lane == bit) val = bfloat(sum);
                  }
                }
                const bfloat scale = accel_sigmoid(gate[m]);
                const bfloat weighted = scale * val;
                bfloat mixed = bfloat(0.0f);
                _Pragma("clang loop unroll(full)")
                for (uint slot = 0u; slot < 8u; ++slot) {
                  const bfloat rv = yp[(m * 8u + slot) * 2048u + col];
                  mixed = bfloat(float(mixed) + float(rv));
                }
                y[m * 2048u + col] = mixed + weighted;
                """,
            header: tensorHeader, ensureRowContiguous: true)
    }

    private static let redoSharedDownG4 = makeRedoSharedDownKernel(gw: 4)
    private static let redoSharedDownG2 = makeRedoSharedDownKernel(gw: 2)
    private static func redoSharedDownKernel(gw: Int) -> MLXFast.MLXFastKernel { gw == 4 ? redoSharedDownG4 : redoSharedDownG2 }
}
