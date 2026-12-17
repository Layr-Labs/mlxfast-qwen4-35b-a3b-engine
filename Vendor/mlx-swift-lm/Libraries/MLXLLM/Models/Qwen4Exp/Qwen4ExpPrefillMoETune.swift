// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright © 2026 Eigen Labs.
//
// Load-time choice of the prompt MoE gather kernel's variant (plain, SIMD
// register weights, K walk unrolled, activation tile staged, or both), after
// `Qwen4ExpGDNPrefillSeq.prepare`: bit-checked against plain on the first MoE
// layer's real banks with synthetic activations, random/skewed/boundary routes,
// then timed warm in alternating order; a challenger replaces the incumbent
// (plain -> reg -> ku -> sa -> saku) only if its median beats the incumbent by
// at least 2%. Gate/up and down are chosen separately for 4,096 and 1,024 rows.
// Kill: DARKBLOOM_QWEN4_PFMOE_AUTOTUNE=0 (keeps reg/base default).

import Foundation
import MLX
import MLXLMCommon

extension Qwen4ExpPrefillMoENax {
    struct TuneKey: Hashable {
        let gateUp: Bool
        let swiGLU: Bool
        let rows: Int
    }

    struct TunedVariant: Equatable {
        let unrolled: Bool
        let staged: Bool
        let registers: Bool
    }

    static let autotuneEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_AUTOTUNE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static var tunedCount: Int { tunedLock.withLock { tunedTable.count } }
    static func clearTuned() { tunedLock.withLock { tunedTable.removeAll() } }

    private static let minimumGain = 0.02

    /// Runs the tuner on `block`'s banks and fills the table.
    static func tune(block: Qwen35SparseMoeBlock) {
        tunedLock.withLock { tunedTable.removeAll() }
        guard autotuneEnabled, gemmEnabled, wideEnabled,
            let active = Qwen4ExpNAXGateUp.activeOptions, active.down, active.swiGLU,
            let banks = Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP)
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let base = Self.schedule(tokens: 512)
        let plain = TunedVariant(unrolled: false, staged: false, registers: false)
        var challengers = [TunedVariant]()
        if registerWeights && base.tileRows == 64 && base.depthK == 128 {
            challengers.append(TunedVariant(unrolled: false, staged: false, registers: true))
        }
        if kUnroll(depthK: base.depthK) {
            challengers.append(TunedVariant(unrolled: true, staged: false, registers: false))
        }
        if stage(tileRows: base.tileRows, depthK: base.depthK) {
            challengers.append(TunedVariant(unrolled: false, staged: true, registers: false))
        }
        if kUnroll(depthK: base.depthK), stage(tileRows: base.tileRows, depthK: base.depthK) {
            challengers.append(TunedVariant(unrolled: true, staged: true, registers: false))
        }
        guard !challengers.isEmpty else { return }

        func name(_ v: TunedVariant) -> String {
            if v.registers { return "reg" }
            if !v.unrolled && !v.staged { return "plain" }
            return (v.staged ? "sa" : "") + (v.unrolled ? "ku" : "")
        }
        func sched(_ v: TunedVariant) -> Schedule {
            Schedule(
                tileRows: base.tileRows, depthK: base.depthK,
                unrolled: v.unrolled, staged: v.staged, registers: v.registers)
        }

        var state: UInt64 = 0x51_7C_C1_B7_27_22_0A_95
        func next() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return state >> 33
        }
        func bf16(_ shape: [Int]) -> MLXArray {
            let n = shape.reduce(1, *)
            let values: [Float] = (0 ..< n).map { _ in Float(Int(next() % 2001) - 1000) / 500 }
            return MLXArray(values).reshaped(shape).asType(.bfloat16)
        }
        func route(_ tokens: Int, skewed: Bool) -> MLXArray {
            var ids = [UInt32]()
            ids.reserveCapacity(tokens * 8)
            for t in 0 ..< tokens {
                var chosen = [UInt32]()
                while chosen.count < 8 {
                    let e = skewed ? UInt32((t + chosen.count) % 8) : UInt32(next() % 256)
                    if !chosen.contains(e) { chosen.append(e) }
                }
                ids += chosen
            }
            return MLXArray(ids)
        }
        // Boundary expert run lengths: 1, 15, 16, 17, 31, 32, 33, 63, 64, 65 across 128 tokens (1024 slots),
        // keeping all 8 experts strictly distinct per token as Qwen4ExpPrefillMoE.sort requires.
        func boundaryRoute() -> MLXArray {
            var rows = [[UInt32]](repeating: [], count: 128)
            var nextExpert: UInt32 = 0
            func addRun(_ len: Int, from startToken: Int) {
                let e = nextExpert
                nextExpert += 1
                for t in startToken ..< (startToken + len) { rows[t].append(e) }
            }
            for len in [1, 15, 16, 17, 31, 32, 33] { addRun(len, from: 0) }
            for len in [63, 64, 65] { addRun(len, from: 33) }
            var filler: UInt32 = 32
            for t in 0 ..< 128 {
                while rows[t].count < 8 {
                    if !rows[t].contains(filler) { rows[t].append(filler) }
                    filler = filler >= 255 ? 32 : filler + 1
                }
            }
            return MLXArray(rows.flatMap { $0 })
        }
        struct Case {
            let tokens: Int
            let sorted: Qwen4ExpPrefillMoE.Sorted
            let xGateUp: MLXArray
            let xDown: MLXArray
        }
        func makeCase(_ tokens: Int, flat: MLXArray) -> Case? {
            let sorted = Qwen4ExpPrefillMoE.sort(
                flat: flat, tileRows: base.tileRows,
                reference: {
                    let order = argSort(flat)
                    return (flat[order], argSort(order), order.floorDivide(8).asType(.uint32))
                })
            guard let sorted else { return nil }
            return Case(
                tokens: tokens, sorted: sorted, xGateUp: bf16([tokens, 2048]),
                xDown: bf16([tokens * 8, 512]))
        }
        func runVariant(_ c: Case, gateUp: Bool, _ v: TunedVariant) -> MLXArray? {
            let bank = gateUp ? banks.gateUp : banks.down
            let x = gateUp ? c.xGateUp : c.xDown
            let rowMap: MLXArray? = gateUp ? c.sorted.rowMap : nil
            let sch = sched(v)
            guard
                supports(
                    x: x, sorted: c.sorted, rowMap: rowMap, weight: bank.weight,
                    scales: bank.scales, biases: bank.biases, swiGLU: gateUp, schedule: sch)
            else { return nil }
            return Self.launch(
                x: x, sorted: c.sorted, rowMap: rowMap, weight: bank.weight, scales: bank.scales,
                biases: bank.biases, swiGLU: gateUp, schedule: sch)
        }
        func bits(_ a: MLXArray, _ b: MLXArray) -> Bool {
            a.shape == b.shape && a.dtype == .bfloat16 && b.dtype == .bfloat16
                && arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16)).item(Bool.self)
        }
        func timePair(_ c: Case, gateUp: Bool, _ a: TunedVariant, _ b: TunedVariant) -> (Double, Double)? {
            let rounds = 6
            let chain = 3
            var timesA = [Double](), timesB = [Double]()
            let ok: Bool? = try? withError { error -> Bool in
                for round in 0 ..< rounds {
                    let bFirst = round % 2 == 1
                    for useB in [bFirst, !bFirst] {
                        let v = useB ? b : a
                        let t0 = DispatchTime.now().uptimeNanoseconds
                        var outputs = [MLXArray]()
                        outputs.reserveCapacity(chain)
                        for _ in 0 ..< chain {
                            guard let y = runVariant(c, gateUp: gateUp, v) else { return false }
                            outputs.append(y)
                        }
                        try error.check()
                        CBv2DeferredHostFill.resolveBeforeEvaluation()
                        try checkedEval(outputs)
                        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6 / Double(chain)
                        if round > 0 {
                            if useB { timesB.append(ms) } else { timesA.append(ms) }
                        }
                    }
                }
                return timesA.count == rounds - 1 && timesB.count == rounds - 1
            }
            guard ok == true else { return nil }
            return (timesA.sorted()[timesA.count / 2], timesB.sorted()[timesB.count / 2])
        }

        guard let c512 = makeCase(512, flat: route(512, skewed: false)),
            let skew = makeCase(512, flat: route(512, skewed: true)),
            let c128 = makeCase(128, flat: route(128, skewed: false)),
            let bnd = makeCase(128, flat: boundaryRoute())
        else { return }
        let checkCases = [c512, skew, c128, bnd]
        var chosen = [TuneKey: TunedVariant]()
        var lines = [String]()

        for gateUp in [true, false] {
            var refs = [MLXArray]()
            let refsOK: Bool? = try? withError { error -> Bool in
                for c in checkCases {
                    guard let want = runVariant(c, gateUp: gateUp, plain) else { return false }
                    try error.check()
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    try checkedEval(want)
                    refs.append(want)
                }
                return true
            }
            guard refsOK == true, refs.count == checkCases.count else {
                lines.append("\(gateUp ? "gateup" : "down") plain baseline failed")
                continue
            }

            var passing = [TunedVariant]()
            var dropped = [TunedVariant]()
            for v in challengers {
                let matched: Bool? = try? withError { error -> Bool in
                    for (c, want) in zip(checkCases, refs) {
                        guard let y = runVariant(c, gateUp: gateUp, v) else { return false }
                        try error.check()
                        CBv2DeferredHostFill.resolveBeforeEvaluation()
                        try checkedEval(y)
                        guard bits(y, want) else { return false }
                    }
                    return true
                }
                if matched == true { passing.append(v) } else { dropped.append(v) }
            }

            for c in [c512, c128] {
                var incumbent = plain
                var summary = [String]()
                for challenger in passing {
                    guard let (baseMs, candMs) = timePair(c, gateUp: gateUp, incumbent, challenger)
                    else { continue }
                    if summary.isEmpty {
                        summary.append("\(name(incumbent))=\(String(format: "%.3f", baseMs))ms")
                    }
                    summary.append("\(name(challenger))=\(String(format: "%.3f", candMs))ms")
                    if candMs <= baseMs * (1 - minimumGain) {
                        incumbent = challenger
                    }
                }
                chosen[TuneKey(gateUp: gateUp, swiGLU: gateUp, rows: c.tokens * 8)] = incumbent
                lines.append(
                    "\(gateUp ? "gateup" : "down")@\(c.tokens * 8)r "
                        + summary.joined(separator: " ") + " -> \(name(incumbent))")
            }
            if !dropped.isEmpty {
                lines.append(
                    "\(gateUp ? "gateup" : "down") bit-check dropped "
                        + dropped.map(name).joined(separator: ","))
            }
        }
        if !chosen.isEmpty {
            tunedLock.withLock { tunedTable = chosen }
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(
                ("[qwen4-pfmoe] load-time variant tournament (>= 2% over incumbent): "
                    + (lines.isEmpty ? "skipped, baseline" : lines.joined(separator: "; "))
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }
}
