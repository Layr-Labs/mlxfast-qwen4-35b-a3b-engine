// Copyright © 2026 Eigen Labs.
//
// Generalized Interval-Certified Apple10 NAX (`AccelQ8` v2) for Wide Q8 Decode.
//
// Covers all 7 high-ROI wide Q8 projections (gdn_in, gdn_out, fused QSA Q+K+V+I / standalone qsa_q,
// qsa_o, hc_up, hc_down, shared_gate_up) across W in {32, 64, 96, 104, 128} with 0-ULP bit-exact
// BF16 equivalence to the reference wide Q8 kernels.
//
// Modes (ZERO y1 buffer, ZERO global mask, ZERO y1->y copy, ZERO Pass-3 redo launch):
//   - Mode 1 (Fused 2-pass): rows + fusedProduct (in-TG atomic bitmask + hot-SLC TPG=4 redo +
//     fused PLAIN / ALL_QSA / HC_UP / SHARED_GATE_UP epilogues).
//   - Mode 2 (Split-K 3-pass): rows + splitKProduct (SK=2/4/8) + splitKReduceFusedRedo (balanced
//     tree reduction + in-TG bitmask + hot-SLC TPG=4 redo + fused PLAIN / HC_DOWN epilogues).
//
// Kill switches:
//   DARKBLOOM_QWEN4_WIDE_Q8_ACCEL=0|off|force
//   DARKBLOOM_QWEN4_WIDE_QSA_ACCEL=0|off
//   DARKBLOOM_QWEN4_ACCEL_Q8_SHAPES=gdn_in,gdn_out,qsa,qsa_q,qsa_o,hc_up,hc_down,shared_gate_up

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelQ8 {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias BankKey = Qwen4ExpWideWindow.MatrixBank.Key

    private static let mode = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_Q8_ACCEL"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let forced = mode == "force"
    static let enabled = !["0", "false", "off", "no"].contains(mode)
        && (Qwen4ExpHCPrefillNax.available || forced)
    static let qsaEnabled = enabled && !["0", "false", "off", "no"].contains(
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_QSA_ACCEL"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased())

    enum ShapeTag: String, CaseIterable, Hashable {
        case gdnIn = "gdn_in", gdnOut = "gdn_out", qsaAll = "qsa", qsaQ = "qsa_q"
        case qsaO = "qsa_o", hcUp = "hc_up", hcDown = "hc_down", sharedGateUp = "shared_gate_up"
    }

    private static let enabledShapes: Set<ShapeTag> = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_ACCEL_Q8_SHAPES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty
        else { return Set(ShapeTag.allCases) }
        return Set(raw.split(separator: ",").compactMap {
            ShapeTag(rawValue: $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
        })
    }()

    static func shapeEnabled(_ tag: ShapeTag) -> Bool {
        enabled && enabledShapes.contains(tag) && (tag != .qsaAll || qsaEnabled)
    }

    static let shapes = [[2048, 12_352], [4096, 2048], [2048, 8192]]
    static let widths = [32, 64, 96, 104, 128]

    /// Immutable per-projection packed tables, created once at load.
    struct Table {
        let codes: MLXArray   // [N, K] int8: q - 128
        let wm: MLXArray      // [K/64, N, 2] float32: (s, b + 128*s), panel-major
        let werr: MLXArray    // [N, K/16] bfloat16: 4 upward-rounded error channels per 64-col panel
        let scales: MLXArray  // [N, K/G] bfloat16 in packed row order
        let biases: MLXArray  // [N, K/G] bfloat16 in packed row order
        let k: Int, n: Int, group: Int
        func arrays() -> [MLXArray] { [codes, wm, werr, scales, biases] }
    }

    enum KernelPlan {
        case fused(rows: Launch, product: Launch, label: String)
        case splitK(rows: Launch, prod: Launch, reduce: Launch, label: String)
        var label: String {
            switch self {
            case .fused(_, _, let l): return l
            case .splitK(_, _, _, let l): return l
            }
        }
    }

    struct Plan {
        let w: Int, k: Int, n: Int, mode: Int  // 0=PLAIN, 1=ALL_QSA, 2=HC_UP, 3=SHARED_GATE_UP, 4=HC_DOWN
        let kernel: KernelPlan

        private func runFused(_ x: MLXArray, weights: [MLXArray], tail: [MLXArray], outCount: Int) -> [MLXArray]? {
            guard x.dtype == .bfloat16, x.shape == [1, w, k],
                case .fused(let rows, let product, _) = kernel else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let y = product([x] + r + weights + tail)
            return y.count == outCount ? y : nil
        }

        private func runSplitK(_ x: MLXArray, _ t: Table, tail: [MLXArray], outCount: Int) -> [MLXArray]? {
            guard x.dtype == .bfloat16, x.shape == [1, w, k],
                case .splitK(let rows, let prod, let reduce, _) = kernel else { return nil }
            let r = rows([x])
            guard r.count == 4 else { return nil }
            let p = prod(r + [t.codes, t.wm, t.werr])
            guard p.count == 2 else { return nil }
            let y = reduce([x, t.codes, t.scales, t.biases, p[0], p[1]] + tail)
            return y.count == outCount ? y : nil
        }

        func applyPlain(_ x: MLXArray, _ t: Table) -> MLXArray? {
            switch kernel {
            case .fused: return runFused(x, weights: t.arrays(), tail: [], outCount: 1)?.first
            case .splitK: return runSplitK(x, t, tail: [], outCount: 1)?.first
            }
        }
        func applyQSA(_ x: MLXArray, _ t: Table) -> [MLXArray]? {
            mode == 1 ? runFused(x, weights: t.arrays(), tail: [], outCount: 4) : nil
        }
        func applyHCUp(_ act: MLXArray, combined: MLXArray, normed: MLXArray, _ t: Table) -> [MLXArray]? {
            guard mode == 2, combined.dtype == .bfloat16, normed.dtype == .bfloat16,
                combined.shape == [1, w, 260], normed.shape == [1, w, 8192] else { return nil }
            return runFused(act, weights: t.arrays(), tail: [combined, normed], outCount: 2)
        }
        func applyHCDown(
            _ normed: MLXArray, injW: MLXArray, injS: MLXArray, injB: MLXArray, _ t: Table
        ) -> [MLXArray]? {
            guard mode == 4, injW.dtype == .uint32, injS.dtype == .bfloat16, injB.dtype == .bfloat16,
                injW.shape == [4, 2048], injS.shape == [4, 128], injB.shape == [4, 128] else { return nil }
            return runSplitK(normed, t, tail: [injW, injS, injB], outCount: 3)
        }
        func applySharedGateUp(
            _ x: MLXArray, weights: [MLXArray], wL: MLXArray, sL: MLXArray, bL: MLXArray
        ) -> [MLXArray]? {
            guard mode == 3, weights.count == 5 else { return nil }
            return runFused(x, weights: weights, tail: [wL, sL, bL], outCount: 2)
        }
    }

    /// Pre-bindable table + plan wrapper for `Qwen4ExpWideGroupFront.SharedPair` (`MLX.compile()` safe).
    struct SharedPlan {
        struct PairKey: Hashable { let g: BankKey, u: BankKey }
        let stream: StreamOrDevice
        let plan: Plan
        let entries: [PairKey: [MLXArray]]
        let snapshots: [MLXArray]
        var bound: [MLXArray]?

        private static func traceKey(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray, inTrace: Bool) -> BankKey? {
            if let k = Qwen4ExpWideWindow.MatrixBank.key(w, s, b) { return k }
            guard inTrace else { return nil }
            var wi: UInt = 0, si: UInt = 0, bi: UInt = 0, ok = false
            guard _mlx_array_constant_cache_identity(&wi, &ok, w.ctx) == 0,
                _mlx_array_constant_cache_identity(&si, &ok, s.ctx) == 0,
                _mlx_array_constant_cache_identity(&bi, &ok, b.ctx) == 0
            else { return nil }
            return BankKey(w: wi, s: si, b: bi)
        }

        func lookup(_ a: [MLXArray], inTrace: Bool = false) -> [MLXArray]? {
            guard stream == .default, a.count == 6,
                let gk = Self.traceKey(a[0], a[1], a[2], inTrace: inTrace),
                let uk = Self.traceKey(a[3], a[4], a[5], inTrace: inTrace)
            else { return nil }
            return entries[PairKey(g: gk, u: uk)]
        }

        func apply(_ x: MLXArray, _ a: [MLXArray]) -> [MLXArray]? {
            guard stream == .default, a.count >= 10,
                let weights = bound ?? lookup(Array(a[1 ... 6]), inTrace: true) else { return nil }
            let y = plan.applySharedGateUp(x, weights: weights, wL: a[7], sL: a[8], bL: a[9])
            if y != nil {
                Qwen4ExpServedLog.note(.q8, "accel-q8 shared \(plan.kernel.label)", (2048, 1024, plan.w))
            }
            return y
        }
    }

    // MARK: - Memory Headroom & Hardware Probe

    private static let headroomReserveBytes = 16 * 1024 * 1024 * 1024

    static func hasMemoryHeadroom(extraBytes: Int) -> Bool {
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        let limit = cap >= 32 * 1024 * 1024 * 1024
            ? min(cap - headroomReserveBytes, cap * 88 / 100)
            : cap * 80 / 100
        return Memory.activeMemory + extraBytes <= limit
    }

    private static func tableBytes(layers: Int, k: Int, n: Int, group: Int, extraSB: Bool) -> Int {
        (layers + 4) * (n * k + (k / 64) * n * 8 + n * (k / 16) * 2 + (extraSB ? n * (k / group) * 4 : 0))
    }

    private struct LayoutKey: Hashable { let mt, nt, sg, kerr: Int }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var hardwareChecked: Bool?
    nonisolated(unsafe) private static var layoutBridge = [LayoutKey: Bool]()

    /// Load-time < 0.1 ms GPU verification of `bfloat x int8 -> float` precision (must stay <= 64u).
    static func hardwareReady() -> Bool {
        if let cached = lock.withLock({ hardwareChecked }) { return cached }
        guard enabled, Device.defaultDevice().deviceType == .gpu else {
            lock.withLock { hardwareChecked = false }; return false
        }
        let ok = (try? withError { fault -> Bool in
            let out = probePrecKernel.prepare(
                template: [], grid: (32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32])([])
            guard let flag = out.first else { return false }
            try checkedEval(flag); try fault.check()
            return flag.item(UInt32.self) == 0
        }) ?? false
        lock.withLock { hardwareChecked = ok }
        if !ok { log("hardware precision probe failed -> disabled") }
        return ok
    }

    private static func needsBridge(mt: Int, nt: Int, sg: Int, kerr: Int) -> Bool? {
        let key = LayoutKey(mt: mt, nt: nt, sg: sg, kerr: kerr)
        if let cached = lock.withLock({ layoutBridge[key] }) { return cached }
        guard kerr >= 16, kerr % 16 == 0, mt % 8 == 0, nt % 8 == 0, (mt % 16 == 0 || nt % 16 == 0)
        else { return nil }
        let res: Bool? = try? withError { fault -> Bool? in
            let out = probeLayoutKernel.prepare(
                template: [("MT", mt), ("NT", nt), ("SG", sg), ("KERR", kerr)],
                grid: (32 * sg, 1, 1), threadGroup: (32 * sg, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32])([])
            guard let flag = out.first else { return nil }
            try checkedEval(flag); try fault.check()
            return flag.item(UInt32.self) != 0
        }
        if let res { lock.withLock { layoutBridge[key] = res } }
        return res
    }

    private static func log(_ text: String) {
        FileHandle.standardError.write(Data("[qwen4-accel-q8] \(text)\n".utf8))
    }

    // MARK: - Weight Packing & Tile Plan Builders

    static func makeTable(
        weight: MLXArray, scales: MLXArray, biases: MLXArray,
        k: Int, n: Int, group: Int = 64, interleave: Int = 1
    ) throws -> Table? {
        guard k % 256 == 0, n % 32 == 0, group == 64 || group == 128, [1, 2, 4].contains(interleave),
            weight.shape == [n, k / 4], weight.dtype == .uint32,
            scales.shape == [n, k / group], biases.shape == scales.shape,
            scales.dtype == .bfloat16, biases.dtype == .bfloat16 else { return nil }
        func within(_ a: MLXArray) -> MLXArray {
            let f = a.asType(.float32)
            return all(isFinite(f) .&& (abs(f) .<= Float(0x1p50)))
        }
        let inside = within(scales) .&& within(biases)
        let p = k / 64
        let out = weightPackKernel.prepare(
            template: [("K", k), ("N", n), ("G", group), ("INTLV", interleave)],
            grid: (32 * p, n, 1), threadGroup: (32, 1, 1),
            outputShapes: [[n, k], [p, n, 2], [n, k / 16]],
            outputDTypes: [.int8, .float32, .bfloat16])([weight, scales, biases])
        guard out.count == 3 else { return nil }
        let ps: MLXArray, pb: MLXArray
        if interleave == 1 {
            ps = scales; pb = biases
        } else {
            let gs = k / group
            ps = contiguous(scales.reshaped(interleave, n / interleave, gs).transposed(1, 0, 2).reshaped(n, gs))
            pb = contiguous(biases.reshaped(interleave, n / interleave, gs).transposed(1, 0, 2).reshaped(n, gs))
        }
        try checkedEval(interleave == 1 ? (out + [inside]) : (out + [ps, pb, inside]))
        guard inside.item(Bool.self) else { return nil }
        return Table(codes: out[0], wm: out[1], werr: out[2], scales: ps, biases: pb, k: k, n: n, group: group)
    }

    private struct TileSpec {
        let mpad, mt, nt, sg, sk: Int
        var tag: String {
            sk > 1 ? "sk\(sk)_m\(mpad)_\(mt)x\(nt)_sg\(sg)" : "fused_m\(mpad)_\(mt)x\(nt)_sg\(sg)"
        }
    }

    private static func candidateSpecs(mode: Int, w: Int, k: Int, n: Int) -> [TileSpec] {
        let table: [Int: [(Int, Int, Int, Int, Int)]]
        if (mode == 0 || mode == 1) && k == 4096 && n == 2048 {
            table = [
                128: [(128, 64, 32, 4, 1), (128, 32, 32, 2, 1), (128, 64, 32, 4, 2), (128, 64, 32, 4, 4), (128, 32, 32, 2, 2)],
                104: [(104, 104, 32, 4, 1), (128, 64, 32, 4, 1), (104, 104, 32, 4, 2), (128, 64, 32, 4, 2), (128, 64, 32, 4, 4)],
                96: [(96, 48, 32, 4, 1), (96, 48, 32, 4, 2), (96, 32, 32, 2, 2)],
                64: [(64, 32, 32, 2, 1), (64, 32, 32, 2, 2), (64, 64, 32, 4, 4)],
                32: [(32, 32, 32, 2, 2), (32, 32, 32, 2, 4)],
            ]
        } else if mode == 0 || mode == 1 {
            table = [
                128: [(128, 64, 32, 2, 1), (128, 64, 64, 4, 1), (128, 128, 64, 8, 1)],
                104: [(104, 104, 64, 8, 1), (128, 64, 32, 2, 1), (128, 64, 64, 4, 1)],
                96: [(96, 96, 64, 8, 1), (96, 48, 64, 4, 1), (96, 32, 64, 2, 1)],
                64: [(64, 64, 64, 4, 1), (64, 64, 32, 2, 1)],
                32: [(32, 32, 32, 1, 1), (32, 32, 64, 2, 1)],
            ]
        } else if mode == 2 {
            table = [
                128: [(128, 64, 64, 4, 1), (128, 128, 64, 8, 1)],
                104: [(104, 104, 64, 8, 1), (128, 64, 64, 4, 1)],
                96: [(96, 96, 64, 8, 1), (96, 48, 64, 4, 1)],
                64: [(64, 64, 64, 4, 1)], 32: [(32, 32, 64, 2, 1)],
            ]
        } else if mode == 3 {
            table = [
                128: [(128, 64, 32, 4, 1), (128, 32, 32, 2, 1)],
                104: [(104, 104, 32, 4, 1), (128, 64, 32, 4, 1), (128, 32, 32, 2, 1)],
                96: [(96, 48, 32, 4, 1), (96, 32, 32, 2, 1)],
                64: [(64, 32, 32, 2, 1), (64, 64, 32, 4, 1)], 32: [(32, 32, 32, 2, 1)],
            ]
        } else if mode == 4 {
            table = [
                128: [(128, 32, 32, 2, 8), (128, 64, 32, 4, 8), (128, 32, 32, 2, 4), (128, 64, 32, 4, 4)],
                104: [(128, 32, 32, 2, 8), (104, 104, 32, 4, 8), (128, 32, 32, 2, 4)],
                96: [(96, 32, 32, 2, 8), (96, 48, 32, 4, 8), (96, 32, 32, 2, 4)],
                64: [(64, 32, 32, 2, 8), (64, 32, 32, 2, 4)], 32: [(32, 32, 32, 2, 8)],
            ]
        } else { return [] }
        return (table[w] ?? []).map { TileSpec(mpad: $0.0, mt: $0.1, nt: $0.2, sg: $0.3, sk: $0.4) }
    }

    private static func buildPlan(
        spec: TileSpec, w: Int, k: Int, n: Int, group: Int, mode: Int
    ) -> Plan? {
        guard spec.mpad >= w, spec.mpad % spec.mt == 0, n % spec.nt == 0, k % 256 == 0, w % 4 == 0,
            [1, 2, 4, 8].contains(spec.sk) else { return nil }
        let p = k / 64, kerr = spec.sk > 1 ? (4 * p) / spec.sk : 4 * p
        guard (spec.sk == 1 || (p % spec.sk == 0 && kerr % 16 == 0)),
            let bridge = needsBridge(mt: spec.mt, nt: spec.nt, sg: spec.sg, kerr: kerr),
            !(bridge && spec.mt * spec.nt > 4096) else { return nil }
        let sgR = k >= 2048 ? 8 : k / 256
        let rows = rowsKernel.prepare(
            template: [("K", k), ("W", w), ("MPAD", spec.mpad), ("SG_R", sgR)],
            grid: (spec.mpad * 32 * sgR, 1, 1), threadGroup: (32 * sgR, 1, 1),
            outputShapes: [[spec.mpad, k], [spec.mpad, k], [spec.mpad, p, 2], [spec.mpad, k / 16]],
            outputDTypes: [.int8, .bfloat16, .float32, .bfloat16])
        let baseTpl: [(String, Int)] = [
            ("K", k), ("N", n), ("G", group), ("W", w), ("MPAD", spec.mpad),
            ("MT", spec.mt), ("NT", spec.nt), ("SG", spec.sg),
            ("SK", spec.sk), ("BRIDGE", bridge ? 1 : 0),
        ]
        if spec.sk == 1 {
            let ppt2 = mode == 3 ? Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8) : 2
            let (outShapes, outDTypes): ([[Int]], [DType]) = {
                switch mode {
                case 1: return ([[1, w, 8192], [1, w, 512], [1, w, 512], [1, w, 128]], [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
                case 2: return ([[1, w, 2048], [1, w, 4]], [.bfloat16, .bfloat16])
                case 3: return ([[1, w, 512], [1, w, 1]], [.bfloat16, .bfloat16])
                default: return ([[1, w, n]], [.bfloat16])
                }
            }()
            let product = fusedKernel(mode).prepare(
                template: baseTpl + [("PPT2", ppt2)],
                grid: (32 * spec.sg * (spec.mpad / spec.mt), n / spec.nt + (mode == 3 ? 1 : 0), 1),
                threadGroup: (32 * spec.sg, 1, 1), outputShapes: outShapes, outputDTypes: outDTypes)
            return Plan(w: w, k: k, n: n, mode: mode, kernel: .fused(rows: rows, product: product, label: spec.tag))
        }
        let prod = splitKProdKernel.prepare(
            template: baseTpl + [("PPT2", 2)],
            grid: (32 * spec.sg * (spec.mpad / spec.mt), n / spec.nt, spec.sk),
            threadGroup: (32 * spec.sg, 1, 1),
            outputShapes: [[spec.sk, spec.mpad, n], [spec.sk, spec.mpad, n]], outputDTypes: [.float32, .float32])
        let bnR = mode == 4 ? 8 : 32
        let (outShapes, outDTypes): ([[Int]], [DType]) = mode == 4
            ? ([[1, w, 260], [1, w, 256], [w, 32]], [.bfloat16, .bfloat16, .float32])
            : ([[1, w, n]], [.bfloat16])
        let reduce = splitKReduceKernel(mode).prepare(
            template: [("K", k), ("N", n), ("G", group), ("W", w), ("MPAD", spec.mpad), ("SK", spec.sk), ("BN_R", bnR)],
            grid: (128 * ((w + 31) / 32), n / bnR + (mode == 4 ? 1 : 0), 1),
            threadGroup: (128, 1, 1), outputShapes: outShapes, outputDTypes: outDTypes)
        return Plan(w: w, k: k, n: n, mode: mode, kernel: .splitK(rows: rows, prod: prod, reduce: reduce, label: spec.tag))
    }

    // MARK: - Serving Registries (Compiled-Trace Safe via ObjectIdentifier)

    private struct Site {
        let owner: AnyObject
        let key: BankKey
        let table: Table
        let stream: StreamOrDevice
    }

    private struct Registry<Key: Hashable> {
        var sites = [ObjectIdentifier: Site]()
        var plans = [Key: Plan]()
        mutating func reset() { sites.removeAll(); plans.removeAll() }
        mutating func install(_ s: [ObjectIdentifier: Site], _ p: [Key: Plan]) {
            sites.merge(s) { $1 }; plans.merge(p) { $1 }
        }
    }

    nonisolated(unsafe) private static var plainReg = Registry<[Int]>()
    nonisolated(unsafe) private static var qsaReg = Registry<Int>()
    nonisolated(unsafe) private static var hcUpReg = Registry<Int>()
    nonisolated(unsafe) private static var hcDownReg = Registry<Int>()
    nonisolated(unsafe) private static var sharedCache: (
        owner: ObjectIdentifier, entries: [SharedPlan.PairKey: [MLXArray]], snapshots: [MLXArray]
    )?

    static func resetPlain() { lock.withLock { plainReg.reset(); sharedCache = nil } }
    static func resetQSA() { lock.withLock { qsaReg.reset() } }
    static func resetHC() { lock.withLock { hcUpReg.reset(); hcDownReg.reset() } }
    static func reset() { resetPlain(); resetQSA(); resetHC() }

    static func prunePlain(k: Int, n: Int, widths won: Set<Int>) {
        guard !won.isEmpty else { return }
        let dropped = lock.withLock { () -> Bool in
            for w in won { plainReg.plans.removeValue(forKey: [w, k, n]) }
            let anyLeft = plainReg.plans.keys.contains { $0.count == 3 && $0[1] == k && $0[2] == n }
            if !anyLeft {
                let before = plainReg.sites.count
                plainReg.sites = plainReg.sites.filter { !($0.value.table.k == k && $0.value.table.n == n) }
                return plainReg.sites.count < before
            }
            return false
        }
        if dropped { Memory.clearCache() }
    }

    static func plans(_ w: Int, k: Int, n: Int) -> Bool { lock.withLock { plainReg.plans[[w, k, n]] != nil } }
    static func plansQSA(_ w: Int) -> Bool { lock.withLock { qsaReg.plans[w] != nil } }
    static func plansHCUp(_ w: Int) -> Bool { lock.withLock { hcUpReg.plans[w] != nil } }
    static func plansHCDown(_ w: Int) -> Bool { lock.withLock { hcDownReg.plans[w] != nil } }

    private static func linearKey(_ l: Linear?) -> BankKey? {
        guard let q = l as? QuantizedLinear, let b = q.biases else { return nil }
        return Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, b)
    }

    private static func resolve<K: Hashable>(
        _ owner: AnyObject, _ planKey: K, _ liveKey: BankKey?, _ reg: () -> Registry<K>
    ) -> (Site, Plan)? {
        guard let (s, p) = lock.withLock({ () -> (Site, Plan)? in
            let r = reg()
            guard let s = r.sites[ObjectIdentifier(owner)], let p = r.plans[planKey] else { return nil }
            return (s, p)
        }), s.stream == .default else { return nil }
        if let liveKey, liveKey != s.key { return nil }
        return (s, p)
    }

    static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> MLXArray? {
        guard enabled, x.ndim == 3 else { return nil }
        let lk = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, biases)
        guard let (s, p) = resolve(q, [x.dim(1), k, n], lk, { plainReg }),
            let y = p.applyPlain(x, s.table) else { return nil }
        Qwen4ExpServedLog.note(.q8, "accel-q8 \(p.kernel.label)", (k, n, x.dim(1)))
        return y
    }

    static func serveQSA(_ a: Qwen4ExpAttention, _ x: MLXArray) -> (query: MLXArray, keys: [MLXArray])? {
        guard qsaEnabled, x.ndim == 3, let (s, p) = resolve(a, x.dim(1), linearKey(a.qProj), { qsaReg }),
            let y = p.applyQSA(x, s.table) else { return nil }
        Qwen4ExpServedLog.note(.q8, "accel-q8 qsa \(p.kernel.label)", (2048, 9344, x.dim(1)))
        return (y[0], [y[1], y[2], y[3]])
    }

    static func serveHCUp(
        _ mixer: Qwen4ExpGatedResidual, combined: MLXArray, normed: MLXArray, act: MLXArray
    ) -> [MLXArray]? {
        guard enabled, act.ndim == 3,
            let (s, p) = resolve(mixer, act.dim(1), linearKey(mixer.inputMixWeightUp), { hcUpReg }),
            let y = p.applyHCUp(act, combined: combined, normed: normed, s.table) else { return nil }
        Qwen4ExpServedLog.note(.hcUp, "accel-q8 \(p.kernel.label)", (256, 8192, act.dim(1)))
        return y
    }

    static func serveHCDown(
        _ mixer: Qwen4ExpGatedResidual, normed: MLXArray, injW: MLXArray, injS: MLXArray, injB: MLXArray
    ) -> [MLXArray]? {
        guard enabled, normed.ndim == 3,
            let (s, p) = resolve(mixer, normed.dim(1), linearKey(mixer.inputMixWeightDown), { hcDownReg }),
            let y = p.applyHCDown(normed, injW: injW, injS: injS, injB: injB, s.table) else { return nil }
        Qwen4ExpServedLog.note(.hcDown, "accel-q8 \(p.kernel.label)", (8192, 256, normed.dim(1)))
        return y
    }

    // MARK: - Adversarial Probes & Load-Time Preparation (All 7 Shapes)

    static func probes(w: Int, k: Int) -> [MLXArray] {
        func normal(_ i: Int) -> MLXArray {
            MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5751_AC00 + w * 16 + i)))
        }
        func pick(_ i: Int, _ shape: [Int]) -> MLXArray {
            MLXRandom.uniform(0.0 ..< 1.0, shape, key: MLXRandom.key(UInt64(0x5751_AD00 + w * 16 + i)))
        }
        let peaks: MLXArray = which(pick(1, [1, 1, k]) .< Float(0.004), Float(64), Float(1))
        let spread: MLXArray = exp(pick(2, [1, w, k]) * Float(16.6) - Float(11))
        let filled: MLXArray = repeated(
            which(pick(3, [1, w, k / 64]) .< Float(0.2), Float(0), Float(1)), count: 64, axis: 2)
        return [normal(0) * Float(0.25), normal(1) * peaks, normal(2) * spread,
                (normal(3) + Float(1.5)) * filled, normal(4) * Float(1e-36)]
            .map { contiguous($0.asType(.bfloat16)) }
    }

    /// Exact sequential 8-element FP32 sum matching `wideNormLaunch` / `qwen4_wide_q8_sum8`.
    static func seqSum8(_ x: MLXArray) -> MLXArray {
        let w = x.dim(1), k = x.dim(2)
        return seqSum8Kernel(
            [x], template: [], grid: (w * (k / 8), 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[w, k / 8]], outputDTypes: [.float32])[0]
    }

    private static let seqSum8Kernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_seq_sum8", inputNames: ["x"], outputNames: ["sums"],
        source: """
const uint j = thread_position_in_grid.x;
const uint4 p = *(const device uint4*)(x + 8u * j);
const float4 a = float4(as_type<bfloat4>(p.xy)), b = float4(as_type<bfloat4>(p.zw));
float s = 0.0f; s += a.x; s += a.y; s += a.z; s += a.w; s += b.x; s += b.y; s += b.z; s += b.w;
sums[j] = s;
""", header: "using namespace metal;\n", ensureRowContiguous: true)

    private static func bitsMatchBatch(_ pairs: [([MLXArray], [MLXArray])], dtypes: [DType]) throws -> Bool {
        var eqs = [MLXArray]()
        eqs.reserveCapacity(pairs.count * dtypes.count)
        for (a, b) in pairs {
            guard a.count == dtypes.count, b.count == dtypes.count else { return false }
            for j in dtypes.indices {
                eqs.append(arrayEqual(a[j].view(dtype: dtypes[j]), b[j].view(dtype: dtypes[j])))
            }
        }
        try checkedEval(eqs)
        return eqs.allSatisfy { $0.item(Bool.self) }
    }

    private static func packSites<Item>(
        _ name: String, items: [Item], k: Int, n: Int, group: Int, extraSB: Bool,
        build: (Item) throws -> (AnyObject, BankKey, Table)?
    ) -> ([ObjectIdentifier: Site], [Table])? {
        guard hasMemoryHeadroom(extraBytes: tableBytes(layers: items.count, k: k, n: n, group: group, extraSB: extraSB))
        else { log("\(name) no room"); return nil }
        let built: ([ObjectIdentifier: Site], [Table])? = try? withError { fault in
            var map = [ObjectIdentifier: Site](), list = [Table]()
            for item in items {
                guard let (owner, key, table) = try build(item) else { return nil }
                try fault.check()
                map[ObjectIdentifier(owner)] = Site(owner: owner, key: key, table: table, stream: .default)
                list.append(table)
            }
            return (map, list)
        }
        guard let built, built.1.count == items.count else { log("\(name) no table"); return nil }
        return built
    }

    private static func selectPlan(
        _ name: String, w: Int, k: Int, n: Int, group: Int, mode: Int,
        outputs: Int, timeGraph: Bool, trials: Int,
        verify: (Plan) throws -> Bool, run: (Plan?, Int) -> [MLXArray]
    ) -> Plan? {
        let cands = candidateSpecs(mode: mode, w: w, k: k, n: n).compactMap {
            buildPlan(spec: $0, w: w, k: k, n: n, group: group, mode: mode)
        }
        var winner: Plan?
        for cand in cands {
            let beats = (try? withError { fault -> Bool in
                guard try verify(cand) else { return false }
                try fault.check()
                if forced && winner == nil { return true }
                let prior = winner
                let won = try Qwen4ExpKernelChoice.preferAlternative(
                    "accel-q8 \(name) W=\(w) \(cand.kernel.label)", outputs: outputs,
                    timeGraphConstruction: timeGraph, trials: trials, cutoff: prior == nil ? 0.985 : 0.99
                ) { alt, t in run(alt ? cand : prior, t) }
                try fault.check()
                return won
            }) ?? false
            if beats { winner = cand }
        }
        log("\(name) W=\(w) -> \(winner.map { "serves (\($0.kernel.label))" } ?? "incumbent stays")")
        return winner
    }

    private static func shapeTag(k: Int, n: Int) -> ShapeTag? {
        switch (k, n) {
        case (2048, 12_352): return .gdnIn
        case (4096, 2048): return shapeEnabled(.gdnOut) ? .gdnOut : (shapeEnabled(.qsaO) ? .qsaO : nil)
        case (2048, 8192): return .qsaQ
        default: return nil
        }
    }

    private static func coldIndices(_ count: Int) -> [Int] {
        count >= 24 ? (0 ..< 24).map { $0 * (count - 1) / 23 } : Array(0 ..< count)
    }

    @discardableResult
    static func prepare(
        _ all: [(QuantizedLinear, MLXArray)], k: Int, n: Int, widths served: [Int],
        incumbent: (Int) -> (([MLXArray]) -> [MLXArray])?,
        incumbentWithSums: ((Int) -> (([MLXArray], MLXArray) -> [MLXArray])?)? = nil
    ) -> Set<Int> {
        guard let tag = shapeTag(k: k, n: n), shapeEnabled(tag), !all.isEmpty, hardwareReady(),
            let (made, tables) = packSites("\(k)x\(n)", items: all, k: k, n: n, group: 64, extraSB: false, build: {
                guard let key = Qwen4ExpWideWindow.MatrixBank.key($0.0.weight, $0.0.scales, $0.1),
                    let t = try makeTable(weight: $0.0.weight, scales: $0.0.scales, biases: $0.1, k: k, n: n)
                else { return nil }
                return ($0.0, key, t)
            })
        else { return [] }
        var kept = [[Int]: Plan](), won = Set<Int>()
        for w in widths where served.contains(w) {
            guard let now = incumbent(w) else { continue }
            let nowSums = (k == 4096 && n == 2048) ? incumbentWithSums?(w) : nil
            let xs = probes(w: w, k: k)
            let xSums = nowSums != nil ? xs.map { seqSum8($0) } : []
            guard (try? checkedEval(xs + xSums)) != nil else { continue }
            func runInc(_ i: Int, _ xIdx: Int) -> [MLXArray] {
                let args = [xs[xIdx], all[i].0.weight, all[i].0.scales, all[i].1]
                if let nowSums {
                    let y = nowSums(args, xSums[xIdx])
                    if y.count == 1 { return y }
                }
                return now(args)
            }
            let win = selectPlan(
                "\(k)x\(n)", w: w, k: k, n: n, group: 64, mode: 0, outputs: 4, timeGraph: false, trials: 12,
                verify: { c in
                    try all.indices.allSatisfy { i in
                        var batch = [([MLXArray], [MLXArray])]()
                        for j in xs.indices {
                            guard let a = c.applyPlain(xs[j], tables[i]) else { return false }
                            batch.append(([a], runInc(i, j)))
                        }
                        return try bitsMatchBatch(batch, dtypes: [.uint16])
                    }
                },
                run: { p, t in
                    (0 ..< 4).flatMap { j -> [MLXArray] in
                        let i = (4 * t + j) % all.count, xIdx = j & 1
                        return p?.applyPlain(xs[xIdx], tables[i]).map { [$0] } ?? runInc(i, xIdx)
                    }
                })
            if let win { kept[[w, k, n]] = win; won.insert(w) }
        }
        guard !kept.isEmpty else { return [] }
        lock.withLock { plainReg.install(made, kept) }
        return won
    }

    @discardableResult
    static func prepareQSA(
        _ all: [Qwen4ExpAttention], widths served: [Int],
        incumbent: (Int, Qwen4ExpAttention, MLXArray) -> [MLXArray]?
    ) -> Set<Int> {
        guard shapeEnabled(.qsaAll), !all.isEmpty, hardwareReady(),
            let (made, tables) = packSites("QSA", items: all, k: 2048, n: 9344, group: 64, extraSB: true, build: { a in
                guard let q = a.qProj as? QuantizedLinear, let qb = q.biases,
                    let kL = a.kProj as? QuantizedLinear, let kb = kL.biases,
                    let v = a.vProj as? QuantizedLinear, let vb = v.biases,
                    let ix = a.indexer.denseKeyOnlyLinear() as? QuantizedLinear, let ib = ix.biases,
                    q.mode == .affine, q.bias == nil, q.bits == 8, q.groupSize == 64, q.weight.shape == [8192, 512],
                    kL.mode == .affine, kL.bias == nil, kL.bits == 8, kL.groupSize == 64, kL.weight.shape == [512, 512],
                    v.mode == .affine, v.bias == nil, v.bits == 8, v.groupSize == 64, v.weight.shape == [512, 512],
                    ix.mode == .affine, ix.bias == nil, ix.bits == 8, ix.groupSize == 64, ix.weight.shape == [128, 512],
                    let qid = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, qb),
                    let t = try makeTable(
                        weight: contiguous(concatenated([q.weight, kL.weight, v.weight, ix.weight], axis: 0)),
                        scales: contiguous(concatenated([q.scales, kL.scales, v.scales, ix.scales], axis: 0)),
                        biases: contiguous(concatenated([qb, kb, vb, ib], axis: 0)), k: 2048, n: 9344)
                else { return nil }
                return (a, qid, t)
            })
        else { return [] }
        let perT = all.count >= 6 ? 2 : 1
        var kept = [Int: Plan](), won = Set<Int>()
        for w in widths where served.contains(w) {
            let xs = probes(w: w, k: 2048)
            guard (try? checkedEval(xs)) != nil else { continue }
            let win = selectPlan(
                "QSA 2048x9344", w: w, k: 2048, n: 9344, group: 64, mode: 1,
                outputs: 4 * perT, timeGraph: true, trials: 14,
                verify: { c in
                    try all.indices.allSatisfy { i in
                        var batch = [([MLXArray], [MLXArray])]()
                        for x in xs {
                            guard let g = c.applyQSA(x, tables[i]), let wt = incumbent(w, all[i], x) else { return false }
                            batch.append((g, wt))
                        }
                        return try bitsMatchBatch(batch, dtypes: [.uint16, .uint16, .uint16, .uint16])
                    }
                },
                run: { p, t in
                    (0 ..< perT).flatMap { j -> [MLXArray] in
                        let i = (perT * t + j) % all.count, x = xs[(t + j) & 1]
                        return p?.applyQSA(x, tables[i]) ?? incumbent(w, all[i], x) ?? []
                    }
                })
            if let win { kept[w] = win; won.insert(w) }
        }
        guard !kept.isEmpty else { return [] }
        lock.withLock { qsaReg.install(made, kept) }
        return won
    }

    @discardableResult
    static func prepareHCUp(
        _ mixers: [Qwen4ExpGatedResidual], widths served: [Int],
        incumbent: (Int, Qwen4ExpGatedResidual, MLXArray, MLXArray, MLXArray) -> [MLXArray]?
    ) -> Set<Int> {
        guard shapeEnabled(.hcUp), !mixers.isEmpty, hardwareReady(),
            let (made, tables) = packSites("hc_up", items: mixers, k: 256, n: 8192, group: 64, extraSB: true, build: { m in
                guard let q = m.inputMixWeightUp as? QuantizedLinear, let b = q.biases,
                    let key = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, b),
                    let t = try makeTable(weight: q.weight, scales: q.scales, biases: b, k: 256, n: 8192, interleave: 4)
                else { return nil }
                return (m, key, t)
            })
        else { return [] }
        // Sweep >= 48 distinct mixers per 3-slot race (>= 125 MB AccelQ8 + 101 MB incumbent >> 48+ MB M5 Max SLC).
        let perT = max(1, min(mixers.count, 48) / 3)
        var kept = [Int: Plan](), won = Set<Int>()
        for w in widths where served.contains(w) {
            let acts = probes(w: w, k: 256)
            func rnd(_ dim: Int, _ base: UInt64) -> [MLXArray] {
                (0 ..< 2).map {
                    contiguous((MLXRandom.normal([1, w, dim], key: MLXRandom.key(base + UInt64(w * 8 + $0))) * 0.25).asType(.bfloat16))
                }
            }
            let norms = rnd(8192, 0x5760), combs = rnd(260, 0x5770)
            guard (try? checkedEval(acts + norms + combs)) != nil else { continue }
            let win = selectPlan(
                "hc_up 256x8192", w: w, k: 256, n: 8192, group: 64, mode: 2,
                outputs: 2 * perT, timeGraph: false, trials: 10,
                verify: { c in
                    try mixers.indices.allSatisfy { i in
                        var batch = [([MLXArray], [MLXArray])]()
                        for (j, a) in acts.enumerated() {
                            guard let g = c.applyHCUp(a, combined: combs[j & 1], normed: norms[j & 1], tables[i]),
                                let wt = incumbent(w, mixers[i], combs[j & 1], norms[j & 1], a) else { return false }
                            batch.append((g, wt))
                        }
                        return try bitsMatchBatch(batch, dtypes: [.uint16, .uint16])
                    }
                },
                run: { p, t in
                    (0 ..< perT).flatMap { j -> [MLXArray] in
                        let idx = (perT * t + j) % mixers.count
                        return p?.applyHCUp(acts[j & 1], combined: combs[j & 1], normed: norms[j & 1], tables[idx])
                            ?? incumbent(w, mixers[idx], combs[j & 1], norms[j & 1], acts[j & 1]) ?? []
                    }
                })
            if let win { kept[w] = win; won.insert(w) }
        }
        guard !kept.isEmpty else { return [] }
        lock.withLock { hcUpReg.install(made, kept) }
        return won
    }

    @discardableResult
    static func prepareHCDown(
        _ mixers: [Qwen4ExpGatedResidual], widths served: [Int],
        incumbent: (Int, Qwen4ExpGatedResidual, MLXArray, QuantizedLinear, MLXArray) -> [MLXArray]?
    ) -> Set<Int> {
        guard shapeEnabled(.hcDown), !mixers.isEmpty, hardwareReady(),
            let sInj = mixers.compactMap({ $0.blockInjectWeight as? QuantizedLinear }).first, let sInjB = sInj.biases,
            let (made, tables) = packSites("hc_down", items: mixers, k: 8192, n: 256, group: 64, extraSB: false, build: { m in
                guard let q = m.inputMixWeightDown as? QuantizedLinear, let b = q.biases,
                    let key = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, b),
                    let t = try makeTable(weight: q.weight, scales: q.scales, biases: b, k: 8192, n: 256)
                else { return nil }
                return (m, key, t)
            })
        else { return [] }
        let perT = max(1, min(mixers.count, 48) / 3)
        var kept = [Int: Plan](), won = Set<Int>()
        for w in widths where served.contains(w) {
            let xs = probes(w: w, k: 8192)
            guard (try? checkedEval(xs)) != nil else { continue }
            guard let probeInc = incumbent(w, mixers[0], xs[0], sInj, sInjB),
                probeInc.count == 2 || probeInc.count == 3 else { continue }
            let incCount = probeInc.count
            let dtypes: [DType] = incCount == 3 ? [.uint16, .uint16, .uint32] : [.uint16, .uint16]
            let win = selectPlan(
                "hc_down 8192x256", w: w, k: 8192, n: 256, group: 64, mode: 4,
                outputs: incCount * perT, timeGraph: false, trials: 10,
                verify: { c in
                    try mixers.indices.allSatisfy { i in
                        let inj = mixers[i].blockInjectWeight as? QuantizedLinear ?? sInj, ib = inj.biases ?? sInjB
                        var batch = [([MLXArray], [MLXArray])]()
                        for x in xs {
                            guard let g = c.applyHCDown(x, injW: inj.weight, injS: inj.scales, injB: ib, tables[i]),
                                let wt = incumbent(w, mixers[i], x, inj, ib) else { return false }
                            batch.append((Array(g.prefix(incCount)), wt))
                        }
                        return try bitsMatchBatch(batch, dtypes: dtypes)
                    }
                },
                run: { p, t in
                    (0 ..< perT).flatMap { j -> [MLXArray] in
                        let idx = (perT * t + j) % mixers.count, x = xs[j & 1]
                        let inj = mixers[idx].blockInjectWeight as? QuantizedLinear ?? sInj, ib = inj.biases ?? sInjB
                        if let g = p?.applyHCDown(x, injW: inj.weight, injS: inj.scales, injB: ib, tables[idx]) {
                            return Array(g.prefix(incCount))
                        }
                        return incumbent(w, mixers[idx], x, inj, ib) ?? []
                    }
                })
            if let win { kept[w] = win; won.insert(w) }
        }
        guard !kept.isEmpty else { return [] }
        lock.withLock { hcDownReg.install(made, kept) }
        return won
    }

    static func makeSharedPlans(_ blocks: [Qwen35SparseMoeBlock], rows w: Int) -> [SharedPlan] {
        guard shapeEnabled(.sharedGateUp), widths.contains(w), !blocks.isEmpty, hardwareReady() else { return [] }
        let ownerID = ObjectIdentifier(blocks[0])
        let cached: ([SharedPlan.PairKey: [MLXArray]], [MLXArray])? = lock.withLock {
            sharedCache?.owner == ownerID ? sharedCache.map { ($0.entries, $0.snapshots) } : nil
        }
        let packed: ([SharedPlan.PairKey: [MLXArray]], [MLXArray])?
        if let cached {
            packed = cached
        } else {
            guard hasMemoryHeadroom(extraBytes: tableBytes(layers: blocks.count, k: 2048, n: 1024, group: 128, extraSB: true))
            else { return [] }
            packed = try? withError { fault in
                var map = [SharedPlan.PairKey: [MLXArray]]()
                var snaps = [MLXArray]()
                for block in blocks {
                    guard let g = block.sharedExpert.gateProj as? QuantizedLinear, let gb = g.biases,
                        let u = block.sharedExpert.upProj as? QuantizedLinear, let ub = u.biases,
                        g.mode == .affine, g.bias == nil, g.bits == 8, g.groupSize == 128, g.weight.shape == [512, 512],
                        u.mode == .affine, u.bias == nil, u.bits == 8, u.groupSize == 128, u.weight.shape == [512, 512],
                        let gk = Qwen4ExpWideWindow.MatrixBank.key(g.weight, g.scales, gb),
                        let uk = Qwen4ExpWideWindow.MatrixBank.key(u.weight, u.scales, ub)
                    else { return nil }
                    let pk = SharedPlan.PairKey(g: gk, u: uk)
                    if map[pk] != nil { continue }
                    snaps.append(contentsOf: [g.weight, g.scales, gb, u.weight, u.scales, ub])
                    let wC = contiguous(concatenated([g.weight, u.weight], axis: 0))
                    let sC = contiguous(concatenated([g.scales, u.scales], axis: 0))
                    let bC = contiguous(concatenated([gb, ub], axis: 0))
                    guard let t = try makeTable(weight: wC, scales: sC, biases: bC, k: 2048, n: 1024, group: 128, interleave: 2)
                    else { return nil }
                    try fault.check()
                    map[pk] = t.arrays()
                }
                return (map, snaps)
            }
            if let packed, !packed.0.isEmpty {
                lock.withLock { sharedCache = (ownerID, packed.0, packed.1) }
            }
        }
        guard let (entries, snaps) = packed, !entries.isEmpty else { return [] }
        return candidateSpecs(mode: 3, w: w, k: 2048, n: 1024).compactMap { spec in
            buildPlan(spec: spec, w: w, k: 2048, n: 1024, group: 128, mode: 3).map {
                SharedPlan(stream: .default, plan: $0, entries: entries, snapshots: snaps, bound: nil)
            }
        }
    }

    // MARK: - Metal 4.0 Kernels

    private static let mppHeader = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using E2 = dextents<int32_t, 2>;
template <typename T> using DT = tensor<device T, E2, tensor_inline>;
template <typename T> using TT = tensor<threadgroup T, E2, tensor_inline>;
inline bfloat round_up_bf16_pos(float v) {
  if (isnan(v) || isinf(v)) return bfloat(INFINITY);
  if (v <= 0.0f) return bfloat(0.0f);
  return as_type<bfloat>(ushort(min((as_type<uint>(v) + 0xffffu) >> 16, 0x7f80u)));
}
inline bool accel_certify(float sum, float d_raw, thread bfloat& out) {
  const float d = d_raw * (1.0f + 0x1p-6f) + metal::abs(sum) * 0x1p-22f + 0x1p-100f;
  const float lo_f = sum - d, hi_f = sum + d;
  const bfloat lo_bf = bfloat(lo_f), hi_bf = bfloat(hi_f);
  const ushort lo_u = as_type<ushort>(lo_bf), hi_u = as_type<ushort>(hi_bf);
  out = lo_bf;
  return isfinite(lo_f) && isfinite(hi_f) && ((lo_u & 0x7f80u) != 0x7f80u) && (lo_u == hi_u);
}
inline bfloat accel_sigmoid(bfloat x) {
  const bfloat ex = bfloat(metal::precise::exp(float(bfloat(metal::abs(float(x))))));
  const bfloat y = bfloat(1) / (bfloat(1) + ex);
  return (x < bfloat(0)) ? y : (bfloat(1) - y);
}
inline bfloat accel_hca_activate(bfloat v) {
  const bfloat sc = v / bfloat(4.0f);
  return sc * accel_sigmoid(sc);
}
"""

    private static let probePrecKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_probe_prec", inputNames: [], outputNames: ["bad"],
        source: """
const uint lane = thread_index_in_simdgroup;
threadgroup bfloat tr[16 * 64], tb[16 * 64]; threadgroup int8_t tw[16 * 64];
for (uint i = lane; i < 1024u; i += 32u) {
  const uint c = i & 63u, r = i >> 6u;
  const float rv = (c == 0u) ? 64.0f : (c == 1u) ? -64.0f : ((c & 1u) ? 0x1p-4f : -0x1p-4f) * float(1u + ((r + c) & 7u));
  tr[i] = bfloat(rv); tb[i] = bfloat(0x1p-3f * float(1u + ((r * 5u + c * 3u) & 7u)));
  tw[i] = int8_t(int((r * 13u + c * 29u) & 255u) - 128);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
TT<bfloat> TR(tr, E2(64, 16)), TB(tb, E2(64, 16)); TT<int8_t> TW(tw, E2(64, 16));
constexpr auto d = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<d, execution_simdgroups<1>> op;
auto rs = TR.template slice<64, 16>(0, 0); auto bs = TB.template slice<64, 16>(0, 0); auto ws = TW.template slice<64, 16>(0, 0);
auto acc = op.template get_destination_cooperative_tensor<decltype(rs), decltype(ws), float>();
auto accb = op.template get_destination_cooperative_tensor<decltype(bs), decltype(bs), float>();
op.run(rs, ws, acc);
op.run(bs, bs, accb);
uint fail = 0u;
for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
  if (!acc.is_valid_element(i)) continue;
  const auto at = acc.get_multidimensional_index(i);
  float ref = 0.0f, abssum = 0.0f;
  for (uint c = 0u; c < 64u; ++c) {
    const float p = float(tr[uint(at[1]) * 64u + c]) * float(tw[uint(at[0]) * 64u + c]);
    ref += p; abssum += metal::abs(p);
  }
  if (!(metal::abs(acc[i] - ref) <= 64.0f * 0x1p-24f * abssum + 0x1p-100f)) fail = 1u;
}
for (uint16_t i = 0; i < accb.get_capacity(); ++i) {
  if (!accb.is_valid_element(i)) continue;
  const auto at = accb.get_multidimensional_index(i);
  float ref = 0.0f;
  for (uint c = 0u; c < 64u; ++c) ref += float(tb[uint(at[1]) * 64u + c]) * float(tb[uint(at[0]) * 64u + c]);
  if (!(metal::abs(accb[i] - ref) <= 0x1p-10f * ref + 0x1p-100f)) fail = 1u;
}
fail = simd_or(fail);
if (lane == 0u) bad[0] = fail;
""", header: mppHeader, ensureRowContiguous: true)

    private static let probeLayoutKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_probe_layout", inputNames: [], outputNames: ["diff"],
        source: """
threadgroup int8_t a8[64]; threadgroup bfloat ab[64];
TT<int8_t> H(a8, E2(64, MT)), Y(a8, E2(64, NT));
TT<bfloat> L(ab, E2(64, MT)), P(ab, E2(KERR, MT)), Z(ab, E2(KERR, NT));
constexpr auto d1 = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto d2 = matmul2d_descriptor(MT, NT, KERR, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<d1, execution_simdgroups<SG>> op; matmul2d<d2, execution_simdgroups<SG>> bop;
auto h0 = H.template slice<64, MT>(0, 0); auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
auto p0 = P.template slice<KERR, MT>(0, 0); auto z0 = Z.template slice<KERR, NT>(0, 0);
auto ih = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
auto ib = bop.template get_destination_cooperative_tensor<decltype(p0), decltype(z0), float>();
uint bad = (ih.get_capacity() != il.get_capacity() || ib.get_capacity() != il.get_capacity()) ? 1u : 0u;
for (uint16_t i = 0; bad == 0u && i < il.get_capacity(); ++i) {
  const bool vl = il.is_valid_element(i);
  if (ih.is_valid_element(i) != vl || ib.is_valid_element(i) != vl) { bad = 1u; break; }
  if (vl) {
    const auto al = il.get_multidimensional_index(i), ah = ih.get_multidimensional_index(i), abx = ib.get_multidimensional_index(i);
    if (ah[0] != al[0] || ah[1] != al[1] || abx[0] != al[0] || abx[1] != al[1]) { bad = 1u; break; }
  }
}
threadgroup atomic_uint tg_bad;
if (thread_index_in_threadgroup == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (bad != 0u) atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (thread_index_in_threadgroup == 0u) diff[0] = atomic_load_explicit(&tg_bad, memory_order_relaxed);
""", header: mppHeader, ensureRowContiguous: true)

    private static let weightPackKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_weight_pack", inputNames: ["w_in", "s_in", "b_in"],
        outputNames: ["wq_out", "wm_out", "werr_out"],
        source: """
constexpr uint P = uint(K / 64), LK = uint(K / 256);
constexpr float U32 = 0x1p-24f, c_R = 252.0f * U32 * (1.0f + U32);
const uint g = threadgroup_position_in_grid.x, n = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
const uint src_n = (INTLV == 1) ? n : (INTLV == 2) ? ((n & 1u) * uint(N / 2) + (n >> 1u)) : ((n & 3u) * uint(N / 4) + (n >> 2u));
const uint src_g = (g * 64u) / uint(G);
const float sg = float(s_in[src_n * uint(K / G) + src_g]), bg = float(b_in[src_n * uint(K / G) + src_g]);
const float s128 = 128.0f * sg, bt = bg + s128, bv = bt - bg;
const float bt_err = metal::abs((bg - (bt - bv)) + (s128 - bv));
const float d_ref_g = float(min(LK - 1u, LK - (g >> 2u)) + 6u);
const float g_ref = (d_ref_g * U32) / (1.0f - d_ref_g * U32), inv_ref = 1.0f / (1.0f - g_ref);
const float g_sx = (6.0f * U32) / (1.0f - 6.0f * U32), abs_sg = metal::abs(sg), abs_bg = metal::abs(bg);
const float scale_n = abs_sg * 255.0f + abs_bg, inv_sn = (scale_n >= 0x1p-100f) ? (1.0f / scale_n) : 0.0f;
const float sg_n = sg * inv_sn, bg_n = bg * inv_sn, abs_sg_n = abs_sg * inv_sn;
const float bt_term_n = g_sx * metal::abs(bt * inv_sn) + (1.0f + 2.0f * g_sx) * (bt_err * inv_sn);
float sum_c0_sq = 0.0f, sum_qt_sq = 0.0f;
if (lane < 16u) {
  const uint raw = w_in[src_n * uint(K / 4) + g * 16u + lane];
  ((device uint*)wq_out)[n * uint(K / 4) + g * 16u + lane] = raw ^ 0x80808080u;
  const uchar4 q4 = as_type<uchar4>(raw);
  _Pragma("clang loop unroll(full)")
  for (int j = 0; j < 4; ++j) {
    const float qt = float(int(q4[j]) - 128);
    const float c0 = g_ref * metal::abs(sg_n * float(q4[j]) + bg_n) + (U32 * inv_ref) * abs_sg_n * metal::abs(qt) + bt_term_n;
    sum_c0_sq += c0 * c0; sum_qt_sq += qt * qt;
  }
}
sum_c0_sq = simd_sum(sum_c0_sq); sum_qt_sq = simd_sum(sum_qt_sq);
if (lane == 0u) {
  ((device float2*)wm_out)[g * uint(N) + n] = float2(sg, bt);
  device bfloat* wp = werr_out + n * (4u * P) + g * 4u;
  const bool ok = isfinite(sg) && isfinite(bg) && isfinite(bt)
      && isfinite(sum_c0_sq) && isfinite(sum_qt_sq)
      && abs_sg < 0x1p55f && abs_bg < 0x1p55f
      && (abs_sg == 0.0f || abs_sg >= 0x1p-100f) && (abs_bg == 0.0f || abs_bg >= 0x1p-100f);
  wp[0] = ok ? round_up_bf16_pos(scale_n * metal::sqrt(metal::max(sum_c0_sq, 0.0f)) * (1.0f + 0x1p-14f)) : bfloat(INFINITY);
  wp[1] = ok ? round_up_bf16_pos((c_R * metal::sqrt(metal::max(sum_qt_sq, 0.0f))) * abs_sg * (1.0f + 0x1p-14f)) : bfloat(INFINITY);
  wp[2] = ok ? round_up_bf16_pos(abs_sg * inv_ref * (1.0f + 0x1p-16f)) : bfloat(INFINITY);
  wp[3] = ok ? round_up_bf16_pos(abs_bg * inv_ref * (1.0f + 0x1p-16f)) : bfloat(INFINITY);
}
""", header: mppHeader, ensureRowContiguous: true)

    private static let rowsKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_rows", inputNames: ["x"], outputNames: ["top", "rest", "xmeta", "xerr"],
        source: """
constexpr uint P = uint(K / 64), LK = uint(K / 256);
constexpr float U32 = 0x1p-24f;
const uint m = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
if (m >= uint(W)) {
  for (uint step = sid; step < LK; step += uint(SG_R)) {
    const uint col = step * 256u + lane * 8u, g = col >> 6u;
    *(device uint2*)(top + m * uint(K) + col) = uint2(0u);
    *(device uint4*)(rest + m * uint(K) + col) = uint4(0u);
    if ((lane & 7u) == 0u) {
      ((device float2*)xmeta)[m * P + g] = float2(0.0f, 0.0f);
      *(device uint2*)(xerr + m * (4u * P) + g * 4u) = uint2(0u);
    }
  }
  return;
}
for (uint step = sid; step < LK; step += uint(SG_R)) {
  const uint col = step * 256u + lane * 8u, g = col >> 6u;
  const uint4 raw = *(const device uint4*)(x + m * uint(K) + col);
  const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
  const float4 aa = metal::abs(a), ab = metal::abs(b);
  uint bad_u = (any(!isfinite(a)) || any(!isfinite(b))
      || any((aa > 0.0f) & (aa < 0x1p-120f)) || any((ab > 0.0f) & (ab < 0x1p-120f))) ? 1u : 0u;
  bad_u |= simd_shuffle_xor(bad_u, 1); bad_u |= simd_shuffle_xor(bad_u, 2); bad_u |= simd_shuffle_xor(bad_u, 4);
  float gm = max(max(max(aa.x, aa.y), max(aa.z, aa.w)), max(max(ab.x, ab.y), max(ab.z, ab.w)));
  gm = max(gm, simd_shuffle_xor(gm, 1)); gm = max(gm, simd_shuffle_xor(gm, 2)); gm = max(gm, simd_shuffle_xor(gm, 4));
  const int ex = int(as_type<uint>(gm) >> 23) - 127;
  const bool usable = (bad_u == 0u) && (gm == 0.0f || (ex >= -50 && ex <= 50)), some = usable && (gm > 0.0f);
  const float inv_s = some ? as_type<float>(uint(6 - ex + 127) << 23) : 0.0f;
  const float sigma = some ? as_type<float>(uint(ex - 6 + 127) << 23) : 0.0f;
  const float4 qa = metal::clamp(metal::rint(a * inv_s), -127.0f, 127.0f);
  const float4 qb = metal::clamp(metal::rint(b * inv_s), -127.0f, 127.0f);
  *(device char4*)(top + m * uint(K) + col) = char4(int4(qa));
  *(device char4*)(top + m * uint(K) + col + 4u) = char4(int4(qb));
  const float4 ra = some ? (a - qa * sigma) : float4(0.0f), rb = some ? (b - qb * sigma) : float4(0.0f);
  ((device bfloat4*)(rest + m * uint(K) + col))[0] = bfloat4(ra);
  ((device bfloat4*)(rest + m * uint(K) + col))[1] = bfloat4(rb);
  const float4 axs = a * inv_s, bxs = b * inv_s, ras = ra * inv_s, rbs = rb * inv_s;
  float x_s2 = dot(axs, axs) + dot(bxs, bxs), r_s2 = dot(ras, ras) + dot(rbs, rbs);
  float r_max = max(max(max(metal::abs(ra.x), metal::abs(ra.y)), max(metal::abs(ra.z), metal::abs(ra.w))),
                    max(max(metal::abs(rb.x), metal::abs(rb.y)), max(metal::abs(rb.z), metal::abs(rb.w))));
  float s_tree = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
  const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float s = v[0], e_sm = (v[0] != 0.0f && metal::abs(v[0]) < 0x1p-120f) ? 0x1p-120f : 0.0f;
  float mass = metal::abs(v[0]), low = (v[0] == 0.0f) ? INFINITY : metal::abs(v[0]), rq = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (int j = 1; j < 8; ++j) {
    const float vj = v[j], av = metal::abs(vj), sn = s + vj, bv = sn - s;
    e_sm += metal::abs((s - (sn - bv)) + (vj - bv)) + ((av > 0.0f && av < 0x1p-120f) ? 0x1p-120f : 0.0f);
    s = sn; mass += av;
    if (av > 0.0f) low = min(low, av);
    const float lp2 = isinf(low) ? INFINITY : as_type<float>(as_type<uint>(low) & 0x7f800000u);
    if (!((rq == 0.0f) && (mass == 0.0f || (low > 0x1p-110f && mass * 256.5f < lp2 * 131072.0f)))) {
      const float z = mass * 255.0f * (1.0f + 0x1p-18f) + rq;
      rq += max(as_type<float>(as_type<uint>(z) & 0x7f800000u) * 0x1p-24f, 0x1p-148f);
    }
  }
  float abs_sm = metal::abs(s);
#define RED8(u) u += simd_shuffle_xor(u, 1); u += simd_shuffle_xor(u, 2); u += simd_shuffle_xor(u, 4);
  RED8(x_s2) RED8(r_s2) RED8(s_tree) RED8(rq) RED8(e_sm) RED8(abs_sm)
  r_max = max(r_max, simd_shuffle_xor(r_max, 1));
  r_max = max(r_max, simd_shuffle_xor(r_max, 2));
  r_max = max(r_max, simd_shuffle_xor(r_max, 4));
#undef RED8
  if ((lane & 7u) == 0u) {
    ((device float2*)xmeta)[m * P + g] = float2(sigma, usable ? s_tree : NAN);
    device bfloat* xp = xerr + m * (4u * P) + g * 4u;
    const float rl2 = (r_s2 > 0x1p-100f) ? (sigma * metal::sqrt(r_s2) * (1.0f + 0x1p-16f)) : (8.0f * r_max * (1.0f + 0x1p-16f));
    xp[0] = usable ? (some ? round_up_bf16_pos(sigma * metal::sqrt(x_s2) * (1.0f + 0x1p-16f)) : bfloat(0.0f)) : bfloat(INFINITY);
    xp[1] = usable ? (some ? round_up_bf16_pos(rl2) : bfloat(0.0f)) : bfloat(INFINITY);
    xp[2] = usable ? round_up_bf16_pos((rq * (1.0f + U32) + 128.0f * U32 * (abs_sm + e_sm)) * (1.0f + 0x1p-14f)) : bfloat(INFINITY);
    xp[3] = usable ? round_up_bf16_pos((e_sm * (1.0f + U32) + U32 * abs_sm) * (1.0f + 0x1p-14f)) : bfloat(INFINITY);
  }
}
""", header: mppHeader, ensureRowContiguous: true)

    private static let redoHelper = """
template <int K, int G>
inline void accel_q8_ref_batch4(
    const device bfloat* x, const device int8_t* w, const device bfloat* sc, const device bfloat* bi,
    uint n, uint m0, const thread uint* toks, uint cnt, uint lane, thread float* out_vals) {
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const device uint* wrow = ((const device uint*)w) + n * uint(K / 4);
  const device bfloat* srow = sc + n * uint(K / G), *brow = bi + n * uint(K / G);
  #pragma clang loop unroll(disable)
  for (uint k = 0u; k < uint(K); k += 256u) {
    const uint col = k + lane * 8u, grp = col / uint(G);
    const uint2 pw = *(const device uint2*)(wrow + (col >> 2u)) ^ uint2(0x80808080u);
    const float4 wlo = float4(as_type<uchar4>(pw.x)), whi = float4(as_type<uchar4>(pw.y));
    const float s_val = float(srow[grp]), b_val = float(brow[grp]);
    for (uint t = 0u; t < cnt; ++t) {
      const uint4 pk = *(const device uint4*)(x + (m0 + toks[t]) * uint(K) + col);
      const float4 xa = float4(as_type<bfloat4>(pk.xy)), xb = float4(as_type<bfloat4>(pk.zw));
      float sm = 0.0f; sm += xa.x; sm += xa.y; sm += xa.z; sm += xa.w; sm += xb.x; sm += xb.y; sm += xb.z; sm += xb.w;
      const float4 pa = xa * wlo, pb = xb * whi;
      float q = 0.0f; q += pa.x; q += pa.y; q += pa.z; q += pa.w; q += pb.x; q += pb.y; q += pb.z; q += pb.w;
      acc[t] += s_val * q + sm * b_val;
    }
  }
  for (uint t = 0u; t < cnt; ++t) {
    float v = acc[t];
    v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 8); v += simd_shuffle_xor(v, 16);
    out_vals[t] = v;
  }
}
"""

    private static let naxProductSource = """
const uint tid = thread_index_in_threadgroup;
#if !ACCEL_SPLITK
const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
#endif
const uint3 tgid = threadgroup_position_in_grid;
#if !ACCEL_SPLITK && ACCEL_MODE == 2
if (tgid.x == 0u && tgid.y == 0u) {
  for (uint a = tid; a < uint(W) * 4u; a += uint(32 * SG))
    injection[a] = bfloat(2.0f) * accel_sigmoid(combined[(a >> 2u) * 260u + 256u + (a & 3u)] / bfloat(4.0f));
}
#elif !ACCEL_SPLITK && ACCEL_MODE == 3
if (tgid.y == uint(N / NT)) {
  constexpr int VPT = 4 * PPT2, BLOCK = VPT * 32, SCALE_STEP = 64 / VPT;
  for (uint tok = tgid.x * uint(SG) + sid; tok < uint(W); tok += uint(MPAD / MT) * uint(SG)) {
    const device uint8_t* ws = (const device uint8_t*)w_l + int(lane) * VPT;
    const device bfloat* scl = s_l + int(lane) / SCALE_STEP, *bsl = b_l + int(lane) / SCALE_STEP;
    const device bfloat* xp = x + tok * 2048u + int(lane) * VPT;
    float acc_l = 0.0f;
    for (int kk = 0; kk + BLOCK <= 2048; kk += BLOCK) {
      float xv[VPT], sm_l = 0.0f, q_l = 0.0f;
      _Pragma("clang loop unroll(full)") for (int i = 0; i < VPT; ++i) { const float v = float(xp[i]); sm_l += v; xv[i] = v; }
      _Pragma("clang loop unroll(full)") for (int i = 0; i < VPT; ++i) q_l += xv[i] * float(ws[i]);
      acc_l += float(scl[0]) * q_l + sm_l * float(bsl[0]);
      ws += BLOCK; scl += BLOCK / 64; bsl += BLOCK / 64; xp += BLOCK;
    }
    const float r = simd_sum(acc_l);
    if (lane == 0u) yl[tok] = bfloat(r);
  }
  return;
}
#endif
constexpr uint P = uint(K / 64), P_S = P / uint(SK);
const uint m0 = tgid.x * uint(MT), n0 = tgid.y * uint(NT), sk = ACCEL_SPLITK ? tgid.z : 0u, g0 = sk * P_S;
DT<int8_t> H(const_cast<device int8_t*>(top) + m0 * uint(K), E2(K, MT)), Y(const_cast<device int8_t*>(w) + n0 * uint(K), E2(K, NT));
DT<bfloat> L(const_cast<device bfloat*>(rest) + m0 * uint(K), E2(K, MT));
constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<SG>> op;
auto h0 = H.template slice<64, MT>(0, 0); auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
auto ih = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
auto acc_sum = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
auto acc_mu = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
_Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < acc_sum.get_capacity(); ++i) { acc_sum[i] = 0.0f; acc_mu[i] = 0.0f; }
threadgroup float2 tg_xm[MT], tg_wm[NT];
#if !ACCEL_SPLITK && (ACCEL_MODE == 2 || ACCEL_MODE == 3)
constexpr uint SCRATCH_U32 = (BRIDGE != 0) ? uint(MT * NT) : uint((MT * NT + 1) / 2);
#else
constexpr uint SCRATCH_U32 = (BRIDGE != 0) ? uint(MT * NT) : 1u;
#endif
threadgroup uint tg_scratch[SCRATCH_U32];
const device float2* xm_dev = (const device float2*)xmeta, *wm_dev = (const device float2*)wm;
_Pragma("clang loop unroll(disable)")
for (uint gi = 0u; gi < P_S; ++gi) {
  const uint g = g0 + gi;
  for (uint i = tid; i < uint(MT); i += uint(32 * SG)) tg_xm[i] = xm_dev[(m0 + i) * P + g];
  for (uint i = tid; i < uint(NT); i += uint(32 * SG)) tg_wm[i] = wm_dev[g * uint(N) + n0 + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto hs = H.template slice<64, MT>(int(g * 64u), 0);
  auto ls = L.template slice<64, MT>(int(g * 64u), 0);
  auto ys = Y.template slice<64, NT>(int(g * 64u), 0);
  op.run(hs, ys, ih); op.run(ls, ys, il);
  if constexpr (BRIDGE != 0) {
    TT<int32_t> TI((threadgroup int32_t*)tg_scratch, E2(NT, MT)); ih.store(TI);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)")
  for (uint16_t i = 0; i < il.get_capacity(); ++i) {
    if (!il.is_valid_element(i)) continue;
    const auto at = il.get_multidimensional_index(i);
    const uint nl = uint(at[0]), ml = uint(at[1]);
    const float2 xm = tg_xm[ml], wv = tg_wm[nl];
    const int32_t qi = (BRIDGE != 0) ? ((threadgroup int32_t*)tg_scratch)[ml * uint(NT) + nl] : ih[i];
    const float p_g = wv.x * fma(float(qi), xm.x, il[i]), q_g = wv.y * xm.y, t_g = p_g + q_g, s_new = acc_sum[i] + t_g;
    acc_sum[i] = s_new;
    acc_mu[i] += fma(2.0f, metal::abs(p_g), metal::abs(q_g)) + metal::abs(t_g) + metal::abs(s_new);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
DT<bfloat> XE(const_cast<device bfloat*>(xerr) + m0 * (4u * P), E2(4 * P, MT));
DT<bfloat> WE(const_cast<device bfloat*>(werr) + n0 * (4u * P), E2(4 * P, NT));
constexpr auto edesc = matmul2d_descriptor(MT, NT, 4 * P_S, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<edesc, execution_simdgroups<SG>> bop;
auto ps = XE.template slice<4 * P_S, MT>(int(4u * g0), 0);
auto zs = WE.template slice<4 * P_S, NT>(int(4u * g0), 0);
auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
bop.run(ps, zs, ib);
#if ACCEL_SPLITK
if constexpr (BRIDGE != 0) {
  TT<float> TF((threadgroup float*)tg_scratch, E2(NT, MT)); ib.store(TF);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint base = sk * uint(MPAD) * uint(N);
_Pragma("clang loop unroll(full)")
for (uint16_t i = 0; i < il.get_capacity(); ++i) {
  if (!il.is_valid_element(i)) continue;
  const auto at = il.get_multidimensional_index(i);
  const uint nl = uint(at[0]), ml = uint(at[1]), m = m0 + ml;
  if (m >= uint(W)) continue;
  const float dv = (BRIDGE != 0) ? ((threadgroup float*)tg_scratch)[ml * uint(NT) + nl] : ib[i];
  const uint dst = base + m * uint(N) + n0 + nl;
  psum[dst] = acc_sum[i]; perr[dst] = dv + acc_mu[i] * 0x1p-24f;
}
#else
constexpr uint WORDS_M = uint((MT + 31) / 32);
threadgroup atomic_uint tg_fail[NT][WORDS_M];
for (uint z = tid; z < uint(NT) * WORDS_M; z += uint(32 * SG))
  atomic_store_explicit(&tg_fail[z / WORDS_M][z % WORDS_M], 0u, memory_order_relaxed);
if constexpr (BRIDGE != 0) { TT<float> TF((threadgroup float*)tg_scratch, E2(NT, MT)); ib.store(TF); }
threadgroup_barrier(mem_flags::mem_threadgroup);
_Pragma("clang loop unroll(full)")
for (uint16_t i = 0; i < il.get_capacity(); ++i) {
  if (!il.is_valid_element(i)) continue;
  const auto at = il.get_multidimensional_index(i);
  const float dv = (BRIDGE != 0) ? ((threadgroup float*)tg_scratch)[uint(at[1]) * uint(NT) + uint(at[0])] : ib[i];
  acc_mu[i] = dv + acc_mu[i] * 0x1p-24f;
}
if constexpr (BRIDGE != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#if ACCEL_MODE == 2 || ACCEL_MODE == 3
threadgroup bfloat* tg_val = (threadgroup bfloat*)tg_scratch;
#endif
auto store_out = [&](uint ml, uint nl, bfloat val) {
  #if ACCEL_MODE == 0
  y[(m0 + ml) * uint(N) + (n0 + nl)] = val;
  #elif ACCEL_MODE == 1
  const uint mm = m0 + ml, nn = n0 + nl;
  if (n0 < 8192u) queries[mm * 8192u + nn] = val;
  else if (n0 < 8704u) keys[mm * 512u + (nn - 8192u)] = val;
  else if (n0 < 9216u) values[mm * 512u + (nn - 8704u)] = val;
  else index_keys[mm * 128u + (nn - 9216u)] = val;
  #else
  tg_val[ml * uint(NT) + nl] = val;
  #endif
};
_Pragma("clang loop unroll(full)")
for (uint16_t i = 0; i < il.get_capacity(); ++i) {
  if (!il.is_valid_element(i)) continue;
  const auto at = il.get_multidimensional_index(i);
  const uint nl = uint(at[0]), ml = uint(at[1]);
  if (m0 + ml >= uint(W)) continue;
  bfloat lo_bf;
  if (accel_certify(acc_sum[i], acc_mu[i], lo_bf)) store_out(ml, nl, lo_bf);
  else atomic_fetch_or_explicit(&tg_fail[nl][ml >> 5u], 1u << (ml & 31u), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint nl = sid; nl < uint(NT); nl += uint(SG)) {
  uint fm[WORDS_M], any_f = 0u;
  _Pragma("clang loop unroll(full)")
  for (uint wi = 0u; wi < WORDS_M; ++wi) { fm[wi] = atomic_load_explicit(&tg_fail[nl][wi], memory_order_relaxed); any_f |= fm[wi]; }
  if (any_f == 0u) continue;
  uint wi = 0u;
  while (true) {
    uint toks[4], cnt = 0u;
    while (cnt < 4u && wi < WORDS_M) {
      if (fm[wi] == 0u) { ++wi; continue; }
      const uint bit = ctz(fm[wi]); fm[wi] &= fm[wi] - 1u; toks[cnt++] = wi * 32u + bit;
    }
    if (cnt == 0u) break;
    float vals[4];
    accel_q8_ref_batch4<K, G>(x, w, sc, bi, n0 + nl, m0, toks, cnt, lane, vals);
    if (lane == 0u) for (uint t = 0u; t < cnt; ++t) store_out(toks[t], nl, bfloat(vals[t]));
  }
}
#if ACCEL_MODE == 2
threadgroup_barrier(mem_flags::mem_threadgroup);
constexpr uint COLS = uint(NT / 4);
for (uint idx = tid; idx < uint(MT) * COLS; idx += uint(32 * SG)) {
  const uint ml = idx / COLS, cl = idx % COLS, m = m0 + ml;
  if (m >= uint(W)) continue;
  const uint col = (n0 >> 2u) + cl, base = m * 8192u + col, tv = ml * uint(NT) + cl * 4u;
  const bfloat a0 = accel_sigmoid(tg_val[tv]) * normed[base] + bfloat(0);
  const bfloat a1 = accel_sigmoid(tg_val[tv + 1u]) * normed[base + 2048u] + bfloat(0);
  const bfloat a2 = accel_sigmoid(tg_val[tv + 2u]) * normed[base + 4096u] + bfloat(0);
  const bfloat a3 = accel_sigmoid(tg_val[tv + 3u]) * normed[base + 6144u] + bfloat(0);
  mixed[m * 2048u + col] = (a3 + (a2 + (a1 + a0))) * bfloat(0.25f);
}
#elif ACCEL_MODE == 3
threadgroup_barrier(mem_flags::mem_threadgroup);
constexpr uint COLS = uint(NT / 2);
for (uint idx = tid; idx < uint(MT) * COLS; idx += uint(32 * SG)) {
  const uint ml = idx / COLS, cl = idx % COLS, m = m0 + ml;
  if (m >= uint(W)) continue;
  const uint tv = ml * uint(NT) + cl * 2u;
  const bfloat gv = tg_val[tv], uv = tg_val[tv + 1u];
  y[m * 512u + (n0 >> 1u) + cl] = (gv * accel_sigmoid(gv)) * uv;
}
#endif
#endif
"""

    private static func makeFusedKernel(_ mode: Int) -> MLXFast.MLXFastKernel {
        let baseIn = ["x", "top", "rest", "xmeta", "xerr", "w", "wm", "werr", "sc", "bi"]
        let (tag, ins, outs): (String, [String], [String]) = {
            switch mode {
            case 1: return ("qsa", baseIn, ["queries", "keys", "values", "index_keys"])
            case 2: return ("hcup", baseIn + ["combined", "normed"], ["mixed", "injection"])
            case 3: return ("shared", baseIn + ["w_l", "s_l", "b_l"], ["y", "yl"])
            default: return ("plain", baseIn, ["y"])
            }
        }()
        return MLXFast.metalKernel(
            name: "qwen4_accel_q8_fused_\(tag)", inputNames: ins, outputNames: outs, source: naxProductSource,
            header: mppHeader + "\n#define ACCEL_SPLITK 0\n#define ACCEL_MODE \(mode)\n" + redoHelper,
            ensureRowContiguous: true)
    }

    private static let fusedPlainKernel = makeFusedKernel(0), fusedQSAKernel = makeFusedKernel(1)
    private static let fusedHCUpKernel = makeFusedKernel(2), fusedSharedKernel = makeFusedKernel(3)
    private static func fusedKernel(_ mode: Int) -> MLXFast.MLXFastKernel {
        [fusedPlainKernel, fusedQSAKernel, fusedHCUpKernel, fusedSharedKernel][mode]
    }

    private static let splitKProdKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_splitk_prod",
        inputNames: ["top", "rest", "xmeta", "xerr", "w", "wm", "werr"], outputNames: ["psum", "perr"],
        source: naxProductSource, header: mppHeader + "\n#define ACCEL_SPLITK 1\n#define ACCEL_MODE 0\n",
        ensureRowContiguous: true)

    private static let splitKReduceSource = """
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
const uint m0 = threadgroup_position_in_grid.x * 32u, gy = threadgroup_position_in_grid.y;
#if REDUCE_MODE == 4
if (gy == uint(N / BN_R)) {
  for (uint hp = 0u; hp < 2u; ++hp) {
    const uint t0 = m0 + (hp * 4u + sid) * 4u;
    if (t0 >= uint(W)) continue;
    float acc[4][4] = {};
    #pragma clang loop unroll(disable)
    for (uint k = 0u; k < 8192u; k += 128u) {
      const uint col = k + lane * 4u, grp = col >> 6u, wi = col >> 2u;
      float4 a[4]; float sm[4];
      _Pragma("clang loop unroll(full)") for (int t = 0; t < 4; ++t) {
        a[t] = float4(as_type<bfloat4>(*(const device uint2*)(x + (t0 + uint(t)) * 8192u + col)));
        float s = 0.0f; s += a[t].x; s += a[t].y; s += a[t].z; s += a[t].w; sm[t] = s;
      }
      _Pragma("clang loop unroll(full)") for (int r = 0; r < 4; ++r) {
        const float4 c = float4(as_type<uchar4>(inj_w[uint(r) * 2048u + wi]));
        const float sc_i = float(inj_s[uint(r) * 128u + grp]), bi_i = float(inj_b[uint(r) * 128u + grp]);
        _Pragma("clang loop unroll(full)") for (int t = 0; t < 4; ++t) {
          const float4 p4 = a[t] * c; float q = 0.0f; q += p4.x; q += p4.y; q += p4.z; q += p4.w;
          acc[t][r] += sc_i * q + sm[t] * bi_i;
        }
      }
    }
    _Pragma("clang loop unroll(full)") for (int t = 0; t < 4; ++t)
      _Pragma("clang loop unroll(full)") for (int r = 0; r < 4; ++r) {
        float v = acc[t][r];
        v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 8); v += simd_shuffle_xor(v, 16);
        if (lane == 0u) combined[(t0 + uint(t)) * 260u + 256u + uint(r)] = bfloat(v);
      }
  }
  return;
}
#endif
const uint n0 = gy * uint(BN_R);
constexpr uint STRIDE_SK = uint(MPAD) * uint(N);
threadgroup atomic_uint tg_fail[BN_R];
#if REDUCE_MODE == 4
threadgroup bfloat tg_val[32 * BN_R];
#endif
if (tid < uint(BN_R)) atomic_store_explicit(&tg_fail[tid], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
auto put_val = [&](uint ml, uint nl, bfloat v) {
  #if REDUCE_MODE == 4
  tg_val[ml * uint(BN_R) + nl] = v;
  #else
  y[(m0 + ml) * uint(N) + n0 + nl] = v;
  #endif
};
for (uint idx = tid; idx < 32u * uint(BN_R); idx += 128u) {
  const uint ml = idx / uint(BN_R), nl = idx % uint(BN_R), m = m0 + ml;
  if (m >= uint(W)) continue;
  const uint off = m * uint(N) + n0 + nl;
  float s[SK], e_tot = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (int k = 0; k < SK; ++k) { s[k] = psum[uint(k) * STRIDE_SK + off]; e_tot += perr[uint(k) * STRIDE_SK + off]; }
  float sum = 0.0f, red_mu = 0.0f;
  static_assert(SK == 2 || SK == 4 || SK == 8, "unsupported SK");
  if constexpr (SK == 2) { sum = s[0] + s[1]; red_mu = metal::abs(sum); }
  else if constexpr (SK == 4) {
    const float a0 = s[0] + s[1], a1 = s[2] + s[3];
    sum = a0 + a1; red_mu = metal::abs(a0) + metal::abs(a1) + metal::abs(sum);
  } else {
    const float a0 = s[0] + s[1], a1 = s[2] + s[3], a2 = s[4] + s[5], a3 = s[6] + s[7], b0 = a0 + a1, b1 = a2 + a3;
    sum = b0 + b1;
    red_mu = metal::abs(a0) + metal::abs(a1) + metal::abs(a2) + metal::abs(a3) + metal::abs(b0) + metal::abs(b1) + metal::abs(sum);
  }
  bfloat lo_bf;
  if (accel_certify(sum, e_tot + red_mu * 0x1p-24f, lo_bf)) put_val(ml, nl, lo_bf);
  else atomic_fetch_or_explicit(&tg_fail[nl], 1u << ml, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint nl = sid; nl < uint(BN_R); nl += 4u) {
  uint bits = atomic_load_explicit(&tg_fail[nl], memory_order_relaxed);
  if (bits == 0u) continue;
  while (bits != 0u) {
    uint toks[4], cnt = 0u;
    while (cnt < 4u && bits != 0u) { const uint bit = ctz(bits); bits &= bits - 1u; toks[cnt++] = bit; }
    float vals[4];
    accel_q8_ref_batch4<K, G>(x, w, sc, bi, n0 + nl, m0, toks, cnt, lane, vals);
    if (lane == 0u) for (uint t = 0u; t < cnt; ++t) put_val(toks[t], nl, bfloat(vals[t]));
  }
}
#if REDUCE_MODE == 4
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint it = 0u; it < 2u; ++it) {
  const uint ml = (it * 4u + sid) * 4u + (lane >> 3u), nl = lane & 7u, m = m0 + ml;
  const bool active = m < uint(W);
  bfloat av = bfloat(0.0f);
  if (active) {
    const bfloat v = tg_val[ml * 8u + nl];
    combined[m * 260u + n0 + nl] = v;
    av = accel_hca_activate(v);
    act[m * 256u + n0 + nl] = av;
  }
  const float av_f = float(av);
  float part = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) part += simd_shuffle(av_f, ushort((lane & 24u) + j));
  if (active && nl == 0u) act_sums[m * 32u + (n0 >> 3u)] = part;
}
#endif
"""

    private static let splitKReducePlainKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_splitk_reduce_plain", inputNames: ["x", "w", "sc", "bi", "psum", "perr"],
        outputNames: ["y"], source: splitKReduceSource,
        header: mppHeader + "\n#define REDUCE_MODE 0\n" + redoHelper, ensureRowContiguous: true)

    private static let splitKReduceHCDownKernel = MLXFast.metalKernel(
        name: "qwen4_accel_q8_splitk_reduce_hcdown",
        inputNames: ["x", "w", "sc", "bi", "psum", "perr", "inj_w", "inj_s", "inj_b"],
        outputNames: ["combined", "act", "act_sums"], source: splitKReduceSource,
        header: mppHeader + "\n#define REDUCE_MODE 4\n" + redoHelper, ensureRowContiguous: true)

    private static func splitKReduceKernel(_ mode: Int) -> MLXFast.MLXFastKernel {
        mode == 4 ? splitKReduceHCDownKernel : splitKReducePlainKernel
    }
}
