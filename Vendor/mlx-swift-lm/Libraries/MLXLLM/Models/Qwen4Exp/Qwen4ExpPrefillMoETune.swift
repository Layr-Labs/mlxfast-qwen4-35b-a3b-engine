// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright © 2026 Eigen Labs.
//
// Load-time choice of the prompt MoE gather kernel's variant (plain, K walk
// unrolled, activation tile staged, both), after the pattern of
// `Qwen4ExpGDNPrefillSeq.prepare`: bit-checked against the plain kernel on
// the first MoE layer's real banks with synthetic activations and routes,
// then timed warm in alternating order; a variant is used only if its median
// beats plain's by at least 2%. Gate/up and down are chosen separately for
// the two routed sizes the timed prompt uses: the 512-token window (4,096
// sorted rows) and the last-layer tail (128 tokens, 1,024 rows; it keeps
// the schedule of the full 512 width). Any other window runs plain. The
// choice depends on the device and the banks only, never on a request.
// Kill: DARKBLOOM_QWEN4_PFMOE_AUTOTUNE=0 (plain everywhere); the K-unroll
// and stage-A switches still remove their variant from the candidates.
// MLXFast's kernel object does not expose maxTotalThreadsPerThreadgroup: a
// pipeline that cannot launch raises an error here and the candidate is out.

import Foundation
import MLX
import MLXLMCommon

extension Qwen4ExpPrefillMoENax {
    struct TuneKey: Hashable {
        let gateUp: Bool
        let rows: Int
    }

    static let autotuneEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_AUTOTUNE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    static let tunedLock = NSLock()
    nonisolated(unsafe) static var tunedTable: [TuneKey: (unrolled: Bool, staged: Bool)] =
        [:]

    static var tunedCount: Int { tunedLock.withLock { tunedTable.count } }
    static func clearTuned() { tunedLock.withLock { tunedTable.removeAll() } }

    private static let windows = [512, 128]
    private static let minimumGain = 0.02

    /// Runs the tuner on `block`'s banks and fills the table; returns false
    /// only when a launch raised after the table was filled (the caller clears).
    static func tune(block: Qwen35SparseMoeBlock) {
        guard autotuneEnabled, gemmEnabled, wideEnabled,
            let banks = Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP)
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let base = Self.schedule(tokens: 512)
        var variants: [(unrolled: Bool, staged: Bool)] = [(false, false)]
        if kUnroll(depthK: base.depthK) { variants.append((true, false)) }
        if stage(tileRows: base.tileRows, depthK: base.depthK) { variants.append((false, true)) }
        if variants.count == 3 { variants.append((true, true)) }
        guard variants.count > 1 else { return }
        func name(_ v: (unrolled: Bool, staged: Bool)) -> String {
            v.unrolled || v.staged ? (v.staged ? "sa" : "") + (v.unrolled ? "ku" : "") : "plain"
        }
        func sched(_ v: (unrolled: Bool, staged: Bool)) -> Schedule {
            Schedule(
                tileRows: base.tileRows, depthK: base.depthK, unrolled: v.unrolled,
                staged: v.staged)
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
        /// Eight distinct ids a token; `skewed`: every token on experts 0...7
        /// (full tiles), otherwise uniform.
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
        struct Case {
            let tokens: Int
            let sorted: Qwen4ExpPrefillMoE.Sorted
            let xGateUp: MLXArray
            let xDown: MLXArray
        }
        func makeCase(_ tokens: Int, skewed: Bool) -> Case? {
            let flat = route(tokens, skewed: skewed)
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
        func launch(_ c: Case, gateUp: Bool, _ v: (unrolled: Bool, staged: Bool)) -> MLXArray? {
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

        let outcome: [String]? = try? withError { _ -> [String] in
            guard let c512 = makeCase(512, skewed: false), let skew = makeCase(512, skewed: true),
                let c128 = makeCase(128, skewed: false)
            else { return [] }
            var lines = [String]()
            var chosen = [TuneKey: (unrolled: Bool, staged: Bool)]()
            for gateUp in [true, false] {
                // Bit check against plain, per kind, on every case.
                var passing = variants
                for c in [c512, skew, c128] {
                    guard let want = launch(c, gateUp: gateUp, variants[0]) else { return [] }
                    eval(want)
                    passing = passing.filter { v in
                        if !v.unrolled && !v.staged { return true }
                        guard let y = launch(c, gateUp: gateUp, v) else { return false }
                        eval(y)
                        return bits(y, want)
                    }
                }
                // Timing: warm, alternating order, median of five rounds.
                for c in [c512, c128] {
                    let rounds = 6
                    let chain = 3
                    var times = [[Double]](repeating: [], count: passing.count)
                    for round in 0 ..< rounds {
                        let order =
                            round % 2 == 0
                            ? Array(passing.indices) : Array(passing.indices.reversed())
                        for i in order {
                            Stream().synchronize()
                            let t0 = DispatchTime.now().uptimeNanoseconds
                            var outputs = [MLXArray]()
                            for _ in 0 ..< chain {
                                if let y = launch(c, gateUp: gateUp, passing[i]) {
                                    outputs.append(y)
                                }
                            }
                            eval(outputs)
                            Stream().synchronize()
                            let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                                / Double(chain)
                            // Round 0 compiles the pipelines.
                            if round > 0 { times[i].append(ms) }
                        }
                    }
                    let medians = times.map { $0.sorted()[$0.count / 2] }
                    var best = 0
                    for i in medians.indices where medians[i] < medians[best] { best = i }
                    let pick = medians[best] <= medians[0] * (1 - minimumGain) ? best : 0
                    chosen[TuneKey(gateUp: gateUp, rows: c.tokens * 8)] = passing[pick]
                    lines.append(
                        "\(gateUp ? "gateup" : "down")@\(c.tokens * 8)r "
                            + passing.indices.map {
                                "\(name(passing[$0]))=\(String(format: "%.3f", medians[$0]))ms"
                            }.joined(separator: " ")
                            + " -> \(name(passing[pick]))")
                }
                if passing.count < variants.count {
                    lines.append(
                        "\(gateUp ? "gateup" : "down") bit-check dropped "
                            + variants.filter { v in !passing.contains { $0 == v } }
                            .map(name).joined(separator: ","))
                }
            }
            tunedLock.withLock { tunedTable = chosen }
            return lines
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(
                ("[qwen4-pfmoe] load-time variant tuning (median of 5, >= 2% over plain): "
                    + (outcome.map { $0.isEmpty ? "skipped, plain" : $0.joined(separator: "; ") }
                        ?? "ERROR, plain")
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }
}
