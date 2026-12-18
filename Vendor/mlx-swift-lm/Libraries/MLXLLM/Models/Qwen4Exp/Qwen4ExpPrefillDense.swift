// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Launch order of the dense 8-bit prompt projections, in bands of two columns
/// by default; `DARKBLOOM_QWEN4_PREFILL_DENSE_BAND=0` turns it off.
///
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_BAND=n` (1 to 1024): the threadgroups walk
///   all row tiles of n neighbouring 64-row weight blocks before the next n.
///   MLX walks every weight block of one row tile first, so the whole bank (9 to
///   27 MB) is gone through once per row tile. 0: today's path. 1024 is MLX's
///   order from this file's kernel (no bank has that many blocks), a control.
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS`: which banks, a comma list of
///   `gdn_in`, `gdn_out`, `qsa_q`, `qsa_o` (default: the two
///   wide ones, `gdn_in,qsa_q`).
///
/// The kernel is MLX's own text (`Qwen4ExpGDNHalfOut.staged`) with MLX's tile
/// sizes. Only the order of the threadgroups changes; each computes and writes
/// what it did. At load every bank is compared bit for bit with today's path,
/// over the whole 512-row window and over its two halves; a bank that differs,
/// or whose launch fails, keeps today's path. Nothing is timed at load.
enum Qwen4ExpPrefillDense {
    static let band: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BAND"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap { Int($0) }.flatMap { (0 ... 1024).contains($0) ? $0 : nil } ?? 2
    }()
    /// False with `BAND=0`: the only cost of the hooks then.
    static let active = band > 0

    enum Kind: Int, CaseIterable {
        case gdnIn, gdnOut, qsaQ, qsaO, sharedDown

        var name: String { ["gdn_in", "gdn_out", "qsa_q", "qsa_o", "sh_dn"][rawValue] }
        var k: Int { [2048, 4096, 2048, 4096, 512][rawValue] }
        var n: Int { [12352, 2048, 8192, 2048, 2048][rawValue] }
        var gs: Int { [64, 64, 64, 64, 128][rawValue] }
    }
    private static let kinds: Set<String> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"] ?? "gdn_in,qsa_q"
        let names = raw.lowercased().split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        return names.isEmpty ? Set(Kind.allCases.map(\.name)) : Set(names)
    }()

    enum Variant: Int { case stock18k = 0, bcf16k = 1, bcf8k = 2 }
    private enum Mode16K { case off, race, force16k, force8k }
    private static let mode16k: Mode16K = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_16K"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" || raw == "16k" { return .force16k }
        if raw == "8k" { return .force8k }
        return ["0", "false", "off", "no"].contains(raw ?? "") ? .off : .race
    }()

    private static let kviMode: String = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_KVI_FOLD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return "off" }
        return raw.isEmpty ? "race" : raw
    }()
    private static let sharedGateMode: String = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SHARED_GATE_N1"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return "off" }
        if raw == "force" || raw == "1" || raw == "true" { return "force" }
        return "race"
    }()

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table:
        [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear, variant: Variant)] = [:]
    nonisolated(unsafe) private static var sharedGateTable: [ObjectIdentifier: QuantizedLinear] = [:]
    nonisolated(unsafe) private static var qsaKVITable:
        [ObjectIdentifier: (k: QuantizedLinear, v: QuantizedLinear, idx: QuantizedLinear, tm: Int)] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> (kind: Kind, bank: QuantizedLinear, variant: Variant)? {
        lock.withLock { table[ObjectIdentifier(bank)] }
    }

    private static func supportsQ8(_ linear: Linear, n: Int, k: Int, gs: Int) -> QuantizedLinear? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8, q.groupSize == gs,
            let biases = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
            biases.dtype == .bfloat16, q.globalScale == nil, q.weight.ndim == 2,
            q.weight.dim(0) == n, q.weight.dim(1) * 4 == k
        else { return nil }
        return q
    }

    // MARK: Hooks (called only when `active`)

    /// First statement of `Qwen4ExpAffineQMM.apply`. The DeltaNet
    /// out-projection of a part is MLX's split-K product there (other bits), so
    /// only its whole window is served here and the parts in `applyGDNOut`.
    static func apply(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        if capturing {
            captured.append(linear)
            return nil
        }
        guard x.dtype == .bfloat16, x.ndim == 2 || (x.ndim == 3 && x.dim(0) == 1) else { return nil }
        let rows = x.dim(-2)
        guard rows >= 64 else { return nil }
        if rows <= 512, x.dim(-1) == 2048,
            let sg = lock.withLock({ sharedGateTable[ObjectIdentifier(linear)] })
        {
            return runSharedGateN1(sg, x.reshaped([rows, 2048]))
                .reshaped(Array(x.shape.dropLast()) + [1])
        }
        guard let e = entry(for: linear), x.dim(-1) == e.kind.k else { return nil }
        guard rows == 512 || (e.kind == .gdnIn && parts.contains(rows)) else { return nil }
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]), variant: e.variant)
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// Fused prefill QSA `[kProj (512), vProj (512), indexKey (128)]` exact `P=4` launch (6 launches -> 1).
    static func applyQSAKVI(
        _ x: MLXArray, kProj: Linear, vProj: Linear, indexKey: Linear
    ) -> (k: MLXArray, v: MLXArray, idx: MLXArray)? {
        guard active, x.dtype == .bfloat16, x.ndim == 3, x.dim(0) == 1, x.dim(2) == 2048 else {
            return nil
        }
        let rows = x.dim(1)
        guard (65 ... 512).contains(rows),
            let e = lock.withLock({ qsaKVITable[ObjectIdentifier(kProj)] }),
            e.v === vProj, e.idx === indexKey
        else { return nil }
        let o = runQSAKVI(x.reshaped([rows, 2048]), k: e.k, v: e.v, idx: e.idx, tm: e.tm)
        return (o[0].reshaped([1, rows, 512]), o[1].reshaped([1, rows, 512]), o[2].reshaped([1, rows, 128]))
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x, variant: e.variant)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, variant: Variant = .stock18k
    ) -> MLXArray {
        let rows = x.dim(0)
        if variant == .stock18k {
            return kernel(
                [x, bank.weight, bank.scales, bank.biases!],
                template: [("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band)],
                grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
                threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
                outputDTypes: [x.dtype])[0]
        }
        let kObj = variant == .bcf16k ? bcf16kKernel : bcf8kKernel
        return kObj(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band), ("GS", kind.gs),
            ],
            grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
            threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    private static func runSharedGateN1(_ bank: QuantizedLinear, _ x: MLXArray) -> MLXArray {
        let rows = x.dim(0)
        return sharedGateN1Kernel(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [("T", x.dtype), ("K", 2048)],
            grid: (((rows + 7) / 8) * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[rows, 1]], outputDTypes: [x.dtype])[0]
    }

    private static func runQSAKVI(
        _ x: MLXArray, k: QuantizedLinear, v: QuantizedLinear, idx: QuantizedLinear, tm: Int
    ) -> [MLXArray] {
        let rows = x.dim(0)
        let kObj = tm == 1 ? qsaKVITM1Kernel : qsaKVITM2Kernel
        let tr = 16 * tm
        return kObj(
            [x, k.weight, k.scales, k.biases!, v.weight, v.scales, v.biases!, idx.weight, idx.scales, idx.biases!],
            template: [("T", x.dtype)],
            grid: ((512 + 512 + 128) / 32 * 128, (rows + tr - 1) / tr, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, 512], [rows, 512], [rows, 128]],
            outputDTypes: [x.dtype, x.dtype, x.dtype])
    }

    private static func variantName(_ v: Variant) -> String {
        v == .bcf16k ? "16k" : (v == .bcf8k ? "8k" : "18k")
    }

    // MARK: Load

    static func prepare(
        gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention], moe: [Qwen35SparseMoeBlock] = []
    ) {
        guard active else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var byKind: [Kind: [(Linear, QuantizedLinear)]] = [:]
        var counts: [Kind: Int] = [:]
        func addJob(_ kind: Kind, _ linear: Linear) {
            counts[kind, default: 0] += 1
            guard let q = supportsQ8(linear, n: kind.n, k: kind.k, gs: kind.gs) else { return }
            byKind[kind, default: []].append((linear, q))
        }
        for layer in gdn {
            capturing = true; captured = []
            _ = layer.projectInputs(MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
            capturing = false
            if captured.count == 1 { addJob(.gdnIn, captured[0]) }
            addJob(.gdnOut, layer.outProj)
        }
        captured = []
        for attn in attention { addJob(.qsaQ, attn.qProj); addJob(.qsaO, attn.oProj) }
        for blk in moe { addJob(.sharedDown, blk.sharedExpert.downProj) }

        var next = [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear, variant: Variant)]()
        var notes = [String]()
        for kind in Kind.allCases {
            let items = byKind[kind] ?? []
            let total = counts[kind] ?? 0
            let defaultOn = kind != .sharedDown && kinds.contains(kind.name)
            guard !items.isEmpty, defaultOn || mode16k != .off else {
                notes.append("\(kind.name) 0 of \(total)"); continue
            }
            var chosen: Variant? = defaultOn ? .stock18k : nil
            var raceNote = ""
            if mode16k != .off {
                let cands: [Variant]
                if mode16k == .force16k { cands = [.bcf16k] }
                else if mode16k == .force8k { cands = [.bcf8k] }
                else { cands = [.bcf16k, .bcf8k] }
                var okCands = [Variant]()
                for cand in cands {
                    let firstOK = verify(kind, items[0].0, items[0].1, variant: cand)
                    let lastOK = items.count == 1 || verify(kind, items[items.count - 1].0, items[items.count - 1].1, variant: cand)
                    if firstOK && lastOK { okCands.append(cand) }
                }
                if mode16k == .force16k || mode16k == .force8k {
                    if let first = okCands.first { chosen = first; raceNote = "[\(variantName(first))=forced]" }
                } else if !okCands.isEmpty {
                    let maxCold = (kind == .gdnOut || kind == .sharedDown) ? 16 : 10
                    let step = max(1, items.count / maxCold)
                    var cold = [(Linear, QuantizedLinear)]()
                    var idx = 0
                    while idx < items.count && cold.count < maxCold { cold.append(items[idx]); idx += step }
                    let probeRows = kind == .gdnOut ? 256 : 512
                    let px = (MLXRandom.normal([probeRows, kind.k], key: MLXRandom.key(UInt64(8350 + kind.rawValue))) * Float(1.0)).asType(.bfloat16)
                    let px3 = px.reshaped([1, probeRows, kind.k])
                    let _ = try? checkedEval(px, px3)
                    var rparts = [String]()
                    for cand in okCands {
                        let baseVar = chosen
                        let res = try? withError { err -> (won: Bool, ratio: Double) in
                            let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 10, warmup: 2, cutoff: 0.985) { alt in
                                var outs = [MLXArray](); outs.reserveCapacity(cold.count * (kind == .gdnOut ? 2 : 1))
                                for (lin, q) in cold {
                                    if alt {
                                        outs.append(run(kind, q, px, variant: cand))
                                        if kind == .gdnOut { outs.append(run(kind, q, px, variant: cand)) }
                                    } else if let bv = baseVar {
                                        outs.append(run(kind, q, px, variant: bv))
                                        if kind == .gdnOut { outs.append(run(kind, q, px, variant: bv)) }
                                    } else if kind == .gdnOut {
                                        outs.append(Qwen4ExpGDNHalfOut.launch(px, q))
                                        outs.append(Qwen4ExpGDNHalfOut.launch(px, q))
                                    } else {
                                        outs.append(Qwen4ExpAffineQMM.apply(lin, px3).reshaped([probeRows, kind.n]))
                                    }
                                }
                                try err.check(); return outs
                            }
                            try err.check(); return r
                        }
                        if let res {
                            rparts.append(String(format: "%@=%.4f", variantName(cand), res.ratio))
                            if res.won { chosen = cand }
                        }
                    }
                    if !rparts.isEmpty { raceNote = "[\(rparts.joined(separator: ","))]" }
                }
            }
            guard let activeVar = chosen else {
                notes.append("\(kind.name) 0 of \(total)\(raceNote)"); continue
            }
            var okCount = 0, badCount = 0
            for (lin, q) in items {
                if verify(kind, lin, q, variant: activeVar) {
                    next[ObjectIdentifier(lin)] = (kind, q, activeVar); okCount += 1
                } else { badCount += 1 }
            }
            let badStr = badCount > 0 ? " (\(badCount) DIFFERENT)" : ""
            notes.append("\(kind.name)(\(variantName(activeVar))) \(okCount) of \(total)\(raceNote)\(badStr)")
        }
        lock.withLock { table = next }
        let kviNote = prepareQSAKVI(attention)
        if !kviNote.isEmpty { notes.append(kviNote) }
        let sgNote = prepareSharedGateN1(moe)
        if !sgNote.isEmpty { notes.append(sgNote) }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        var logLine = "[qwen4-prefill-dense] band \(band): "
        logLine += notes.joined(separator: ", ")
        logLine += String(format: "; %.0f ms\n", ms)
        FileHandle.standardError.write(Data(logLine.utf8))
    }

    private static func prepareQSAKVI(_ attention: [Qwen4ExpAttention]) -> String {
        guard kviMode != "off", !attention.isEmpty else { return "" }
        var jobs = [(kLin: Linear, vLin: Linear, iLin: Linear, k: QuantizedLinear, v: QuantizedLinear, idx: QuantizedLinear)]()
        for a in attention {
            guard let dk = a.indexer.denseKeyOnlyLinear(),
                let qk = supportsQ8(a.kProj, n: 512, k: 2048, gs: 64),
                let qv = supportsQ8(a.vProj, n: 512, k: 2048, gs: 64),
                let qi = supportsQ8(dk, n: 128, k: 2048, gs: 64)
            else { continue }
            jobs.append((a.kProj, a.vProj, dk, qk, qv, qi))
        }
        guard !jobs.isEmpty else { return "" }
        func verifyJob(_ j: (kLin: Linear, vLin: Linear, iLin: Linear, k: QuantizedLinear, v: QuantizedLinear, idx: QuantizedLinear), tm: Int) -> Bool {
            (try? withError { err -> Bool in
                var want = [MLXArray](), got = [MLXArray]()
                for (seed, rows) in [(0, 512), (1, 320)] {
                    let flat = (MLXRandom.normal([rows, 2048], key: MLXRandom.key(UInt64(8410 + seed)))
                        * Float(seed == 0 ? 1 : 8)).asType(.bfloat16)
                    let x3 = flat.reshaped([1, rows, 2048])
                    want.append(Qwen4ExpAffineQMM.apply(j.kLin, x3).reshaped([rows, 512]))
                    want.append(Qwen4ExpAffineQMM.apply(j.vLin, x3).reshaped([rows, 512]))
                    want.append(Qwen4ExpAffineQMM.apply(j.iLin, x3).reshaped([rows, 128]))
                    got.append(contentsOf: runQSAKVI(flat, k: j.k, v: j.v, idx: j.idx, tm: tm))
                }
                try err.check()
                return try Qwen4ExpGDNPrefill.sameBits(got, want)
            }) ?? false
        }
        let tms: [Int]
        if kviMode == "tm1" || kviMode == "force" { tms = [1] }
        else if kviMode == "tm2" { tms = [2] }
        else { tms = [1, 2] }
        var okTMs = [Int]()
        for tm in tms {
            let fOK = verifyJob(jobs[0], tm: tm)
            let lOK = jobs.count == 1 || verifyJob(jobs[jobs.count - 1], tm: tm)
            if fOK && lOK { okTMs.append(tm) }
        }
        guard !okTMs.isEmpty else { lock.withLock { qsaKVITable = [:] }; return "qsa_kvi 0 of \(jobs.count)" }
        var chosenTM: Int? = nil
        var rparts = [String]()
        if kviMode == "tm1" || kviMode == "tm2" || kviMode == "force" {
            chosenTM = okTMs[0]; rparts.append("tm\(okTMs[0])=forced")
        } else {
            let px = (MLXRandom.normal([512, 2048], key: MLXRandom.key(8420)) * Float(1.0)).asType(.bfloat16)
            let px3 = px.reshaped([1, 512, 2048])
            let _ = try? checkedEval(px, px3)
            for tm in okTMs {
                let prevTM = chosenTM
                let res = try? withError { err -> (won: Bool, ratio: Double) in
                    let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 12, warmup: 2, cutoff: 0.985) { alt in
                        var outs = [MLXArray](); outs.reserveCapacity(jobs.count * 3)
                        for j in jobs {
                            if alt {
                                outs.append(contentsOf: runQSAKVI(px, k: j.k, v: j.v, idx: j.idx, tm: tm))
                            } else if let p = prevTM {
                                outs.append(contentsOf: runQSAKVI(px, k: j.k, v: j.v, idx: j.idx, tm: p))
                            } else {
                                outs.append(Qwen4ExpAffineQMM.apply(j.kLin, px3).reshaped([512, 512]))
                                outs.append(Qwen4ExpAffineQMM.apply(j.vLin, px3).reshaped([512, 512]))
                                outs.append(Qwen4ExpAffineQMM.apply(j.iLin, px3).reshaped([512, 128]))
                            }
                        }
                        try err.check(); return outs
                    }
                    try err.check(); return r
                }
                if let res {
                    rparts.append(String(format: "tm%d=%.4f", tm, res.ratio))
                    if res.won { chosenTM = tm }
                }
            }
        }
        guard let winTM = chosenTM else {
            lock.withLock { qsaKVITable = [:] }
            return "qsa_kvi 0 of \(jobs.count)[\(rparts.joined(separator: ","))]"
        }
        var nextKVI = [ObjectIdentifier: (k: QuantizedLinear, v: QuantizedLinear, idx: QuantizedLinear, tm: Int)]()
        var okCount = 0
        for j in jobs where verifyJob(j, tm: winTM) {
            nextKVI[ObjectIdentifier(j.kLin)] = (j.k, j.v, j.idx, winTM); okCount += 1
        }
        lock.withLock { qsaKVITable = nextKVI }
        return "qsa_kvi(tm\(winTM)) \(okCount) of \(jobs.count)[\(rparts.joined(separator: ","))]"
    }

    private static func prepareSharedGateN1(_ moe: [Qwen35SparseMoeBlock]) -> String {
        guard sharedGateMode != "off", !moe.isEmpty else { return "" }
        var jobs = [(lin: Linear, q: QuantizedLinear)]()
        for blk in moe {
            if let q = supportsQ8(blk.sharedExpertGate, n: 1, k: 2048, gs: 64) {
                jobs.append((blk.sharedExpertGate, q))
            }
        }
        guard !jobs.isEmpty else { return "" }
        func verifySG(_ j: (lin: Linear, q: QuantizedLinear)) -> Bool {
            (try? withError { err -> Bool in
                var want = [MLXArray](), got = [MLXArray]()
                for (seed, rows) in [(0, 512), (1, 256)] {
                    let flat = (MLXRandom.normal([rows, 2048], key: MLXRandom.key(UInt64(8450 + seed)))
                        * Float(seed == 0 ? 1 : 12)).asType(.bfloat16)
                    want.append(Qwen4ExpAffineQMM.apply(j.lin, flat.reshaped([1, rows, 2048])).reshaped([rows, 1]))
                    got.append(runSharedGateN1(j.q, flat))
                }
                try err.check()
                return try Qwen4ExpGDNPrefill.sameBits(got, want)
            }) ?? false
        }
        guard verifySG(jobs[0]), (jobs.count == 1 || verifySG(jobs[jobs.count - 1])) else {
            lock.withLock { sharedGateTable = [:] }; return "sh_gate 0 of \(jobs.count)"
        }
        var won = false
        var note = ""
        if sharedGateMode == "force" {
            won = true; note = "[forced]"
        } else {
            let maxCold = 16
            let step = max(1, jobs.count / maxCold)
            var cold = [(lin: Linear, q: QuantizedLinear)]()
            var idx = 0
            while idx < jobs.count && cold.count < maxCold { cold.append(jobs[idx]); idx += step }
            let px = (MLXRandom.normal([512, 2048], key: MLXRandom.key(8460)) * Float(1.0)).asType(.bfloat16)
            let px3 = px.reshaped([1, 512, 2048])
            let _ = try? checkedEval(px, px3)
            let res = try? withError { err -> (won: Bool, ratio: Double) in
                let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 12, warmup: 2, cutoff: 0.985) { alt in
                    var outs = [MLXArray](); outs.reserveCapacity(cold.count)
                    for j in cold {
                        if alt { outs.append(runSharedGateN1(j.q, px)) }
                        else { outs.append(Qwen4ExpAffineQMM.apply(j.lin, px3).reshaped([512, 1])) }
                    }
                    try err.check(); return outs
                }
                try err.check(); return r
            }
            if let res {
                won = res.won
                note = String(format: "[%.4f]", res.ratio)
            }
        }
        guard won else { lock.withLock { sharedGateTable = [:] }; return "sh_gate 0 of \(jobs.count)\(note)" }
        var nextSG = [ObjectIdentifier: QuantizedLinear]()
        var okCount = 0
        for j in jobs where verifySG(j) { nextSG[ObjectIdentifier(j.lin)] = j.q; okCount += 1 }
        lock.withLock { sharedGateTable = nextSG }
        return "sh_gate(n1) \(okCount) of \(jobs.count)\(note)"
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(
        _ kind: Kind, _ linear: Linear, _ q: QuantizedLinear, variant: Variant = .stock18k
    ) -> Bool {
        (try? withError { error -> Bool in
            var want = [MLXArray]()
            var got = [MLXArray]()
            let h = 256
            for seed in 0 ..< 2 {
                let flat = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8300 + seed)))
                    * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                let stock = Qwen4ExpAffineQMM.apply(linear, flat.reshaped([1, 512, kind.k]))
                    .reshaped([512, kind.n])
                want += [stock, stock]
                got += [
                    run(kind, q, flat, variant: variant),
                    concatenated(
                        [run(kind, q, flat[..<h], variant: variant), run(kind, q, flat[h...], variant: variant)],
                        axis: 0),
                ]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    private static func naxHeader(_ body: String) -> String {
        var s = MiMoV26NAXMetalSources.mlxHeader
        s += "\nusing namespace metal;\nusing namespace mlx::steel;\n"
        s += body
        s += "\n"
        return s
    }

    /// 94-GPR 0-spill 16,384 B (`2 TGs/core`) double-buffered `r4_xor` BCF 8-bit dense NAX kernel.
    private static let bcf16kKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_bcf16k",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[2 * 64 * 64];
            qwen4_pd_bcf_impl<T, K, N, BAND, GS, true>(
                w, scales, biases, x, y, Ws, int(x_shape[0]),
                threadgroup_position_in_grid, threadgroups_per_grid,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: naxHeader(bcfHeader),
        ensureRowContiguous: true)

    /// 96-GPR 0-spill 8,192 B (`4 TGs/core`) single-buffered `r4_xor` BCF 8-bit dense NAX kernel.
    private static let bcf8kKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_bcf8k",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[64 * 64];
            qwen4_pd_bcf_impl<T, K, N, BAND, GS, false>(
                w, scales, biases, x, y, Ws, int(x_shape[0]),
                threadgroup_position_in_grid, threadgroups_per_grid,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: naxHeader(bcfHeader),
        ensureRowContiguous: true)

    /// 76-GPR 0-spill 6,144 B (`4 TGs/core`) fused QSA `[kProj, vProj, indexKey]` exact `P=4` NAX kernel.
    private static let qsaKVITM1Kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_kvi_splitk4_tm1",
        inputNames: ["x", "wk", "sk", "bk", "wv", "sv", "bv", "wi", "si", "bi"],
        outputNames: ["yk", "yv", "yi"],
        source: """
            threadgroup float park[3 * 32 * 16];
            qwen4_qsa_kvi_splitk4_impl<T, 2048, 512, 512, 128, 1, 4>(
                x, wk, sk, bk, wv, sv, bv, wi, si, bi, yk, yv, yi, park, int(x_shape[0]),
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: naxHeader(qsaKVIHeader),
        ensureRowContiguous: true)

    /// 101-GPR 0-spill 12,288 B (`2 TGs/core`) fused QSA `[kProj, vProj, indexKey]` exact `P=4` NAX kernel (TM=2).
    private static let qsaKVITM2Kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_kvi_splitk4_tm2",
        inputNames: ["x", "wk", "sk", "bk", "wv", "sv", "bv", "wi", "si", "bi"],
        outputNames: ["yk", "yv", "yi"],
        source: """
            threadgroup float park[3 * 32 * 32];
            qwen4_qsa_kvi_splitk4_impl<T, 2048, 512, 512, 128, 2, 4>(
                x, wk, sk, bk, wv, sv, bv, wi, si, bi, yk, yv, yi, park, int(x_shape[0]),
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: naxHeader(qsaKVIHeader),
        ensureRowContiguous: true)

    /// 37-GPR 0-spill 1,280 B TGP 1-launch exact `split_k=32` 8x8x8 MMA kernel for `shared_expert_gate` (`N=1`).
    private static let sharedGateN1Kernel = MLXFast.metalKernel(
        name: "qwen4_shared_gate_n1",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            constexpr int P = K / 64;
            const int M = x_shape[0], row0 = int(threadgroup_position_in_grid.x) * 8;
            const uint lane = thread_index_in_simdgroup;
            threadgroup T Xs[8 * 32];
            threadgroup T Ws[8 * 32];
            threadgroup float Cs[64];
            for (uint i = lane; i < 8 * 32; i += 32) Ws[i] = T(0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float row_tot = 0.0f;
            const uint lr = lane >> 2, lc0 = (lane & 3u) * 8u;
            const int rr = min(row0 + int(lr), M - 1);
            const device T* xr = x + size_t(rr) * K + lc0;
            #pragma clang loop unroll(disable)
            for (int p = 0; p < P; ++p) {
              const float sf = float(scales[p]), bf = float(biases[p]);
              simdgroup_matrix<float, 8, 8> acc_p(0.0f);
              for (int half_k = 0; half_k < 2; ++half_k) {
                const int k_base = p * 64 + half_k * 32;
                const uint wbyte = (w[(k_base >> 2) + (lane >> 2)] >> ((lane & 3u) * 8u)) & 0xffu;
                Ws[lane] = T(sf * float(wbyte) + bf);
                *(threadgroup vec<T, 4>*)(Xs + lr * 32 + lc0) = *(const device vec<T, 4>*)(xr + k_base);
                *(threadgroup vec<T, 4>*)(Xs + lr * 32 + lc0 + 4) = *(const device vec<T, 4>*)(xr + k_base + 4);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (int kk = 0; kk < 4; ++kk) {
                  simdgroup_matrix<T, 8, 8> A, B;
                  simdgroup_load(A, Xs + kk * 8, 32);
                  simdgroup_load(B, Ws + kk * 8, 32, ulong2(0, 0), true);
                  simdgroup_multiply_accumulate(acc_p, A, B, acc_p);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
              }
              simdgroup_store(acc_p, Cs, 8);
              simdgroup_barrier(mem_flags::mem_threadgroup);
              if (lane < 8u) {
                #pragma clang fp reassociate(off)
                row_tot += Cs[lane * 8u];
              }
            }
            if (lane < 8u && row0 + int(lane) < M) y[row0 + int(lane)] = T(row_tot);
            """,
        header: "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
        ensureRowContiguous: true)

    private static let qsaKVIHeader = #"""
template <typename T, int K, int NK, int NV, int NI, int TM, int P>
METAL_FUNC void qwen4_qsa_kvi_splitk4_impl(
    const device T* x,
    const device uint32_t* wk, const device T* sk, const device T* bk,
    const device uint32_t* wv, const device T* sv, const device T* bv,
    const device uint32_t* wi, const device T* si, const device T* bi,
    device T* yk, device T* yv, device T* yi, threadgroup float* park, const int M,
    uint3 tg, uint sgid, uint lane) {
  typedef typename BaseNAXFrag::template dtype_frag_t<T> frag_t;
  constexpr int KP = K / P, E = TM * 2 * 8, KW = K / 4, KG = K / 64;
  const int gcol = int(tg.x) * 32, row = int(tg.y) * 16 * TM, part = int(sgid);
  const int rows = min(16 * TM, M - row);
  const short2 sc = BaseNAXFrag::get_coord();
  const int k0 = part * KP;
  const device uint32_t* wbase; const device T* sbase, *bbase; int lcol;
  if (gcol < NK) { wbase = wk; sbase = sk; bbase = bk; lcol = gcol; }
  else if (gcol < NK + NV) { wbase = wv; sbase = sv; bbase = bv; lcol = gcol - NK; }
  else { wbase = wi; sbase = si; bbase = bi; lcol = gcol - NK - NV; }
  uint xoff[TM][2];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < TM; i++)
    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++)
      xoff[i][h] = uint(row + min(int(i * 16 + sc.y + h * 8), rows - 1)) * uint(K) + uint(k0 + sc.x);
  const size_t wr0 = size_t(lcol + sc.y);
  const device uint32_t* wp0 = wbase + wr0 * size_t(KW) + (k0 + sc.x) / 4;
  const device T* sp0 = sbase + wr0 * size_t(KG) + k0 / 64;
  const device T* bp0 = bbase + wr0 * size_t(KG) + k0 / 64;
  NAXTile<float, TM, 2> D; D.clear();
  STEEL_PRAGMA_NO_UNROLL for (int g = 0; g < KP / 64; g++) {
    uint sb[2][2];
    STEEL_PRAGMA_UNROLL for (short n = 0; n < 2; n++)
      STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
        const size_t ro = size_t(n * 16 + h * 8) * size_t(KG) + size_t(g);
        sb[n][h] = as_type<uint>(ushort2(as_type<ushort>(sp0[ro]), as_type<ushort>(bp0[ro])));
      }
    STEEL_PRAGMA_NO_UNROLL for (short kk = 0; kk < 4; kk++) {
      frag_t B[2];
      STEEL_PRAGMA_UNROLL for (short n = 0; n < 2; n++)
        STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
          const ushort2 u = as_type<ushort2>(sb[n][h]);
          const float sf = float(as_type<T>(u.x)), bf = float(as_type<T>(u.y));
          const uint q = wp0[size_t(n * 16 + h * 8) * size_t(KW) + size_t(g * 16 + kk * 4)];
          STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++)
            B[n][h * 4 + c] = T(sf * float((q >> (8 * c)) & 0xffu) + bf);
        }
      STEEL_PRAGMA_UNROLL for (short i = 0; i < TM; i++) {
        frag_t A;
        STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
          const vec<T, 4> a0 = *(const device vec<T, 4>*)(x + size_t(xoff[i][h]) + size_t(g * 64 + kk * 16));
          STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) A[h * 4 + c] = a0[c];
        }
        BaseNAXFrag::mma(D.frag_at(i, 0), D.frag_at(i, 1), A,
            metal::bool_constant<false>{}, B[0], B[1], metal::bool_constant<true>{});
      }
    }
  }
  if (part > 0) {
    STEEL_PRAGMA_UNROLL for (short e = 0; e < E; e++)
      park[(part - 1) * 32 * E + int(lane) * E + e] = D.val_frags[e / 8][e % 8];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (part == 0) {
    STEEL_PRAGMA_UNROLL for (short e = 0; e < E; e++) {
      float total = 0.0f + D.val_frags[e / 8][e % 8];
      STEEL_PRAGMA_UNROLL for (short p = 1; p < P; p++) total += park[(p - 1) * 32 * E + int(lane) * E + e];
      D.val_frags[e / 8][e % 8] = total;
    }
    device T* ybase; int lN, lc;
    if (gcol < NK) { ybase = yk; lN = NK; lc = gcol; }
    else if (gcol < NK + NV) { ybase = yv; lN = NV; lc = gcol - NK; }
    else { ybase = yi; lN = NI; lc = gcol - NK - NV; }
    device T* yb = ybase + size_t(row) * size_t(lN) + lc;
    if (rows == 16 * TM) D.store(yb, lN); else D.store_safe(yb, lN, short2(32, short(rows)));
  }
}
"""#

    private static let bcfHeader = #"""
template <typename T, int K, int N, int BAND, int GS, bool DB>
METAL_FUNC void qwen4_pd_bcf_impl(
    const device uint32_t* w, const device T* scales, const device T* biases,
    const device T* x, device T* y, threadgroup T* Ws, const int M,
    uint3 tid, uint3 grid_dims, uint sgid, uint lane) {
  constexpr int BM = 64, BN = 64, BK = 64, SM = 16, K_it = K / BK;
  using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;
  const uint gx = grid_dims.x, gy = grid_dims.y, idx = tid.y * gx + tid.x;
  const uint first = idx / (uint(BAND) * gy) * uint(BAND), width = min(uint(BAND), gx - first), jj = idx - first * gy;
  tid.x = first + jj % width; tid.y = jj / width;
  const uint t_idx = sgid * 32u + lane, bi = t_idx >> 1, bj = (t_idx & 1u) * 32u, xoff_s = (bi & 3u) << 4;
  const int y_row = int(tid.y) * BM, y_col = int(tid.x) * BN;
  const size_t wrow = size_t(y_col + int(bi));
  const device uint32_t* wsrc = w + wrow * size_t(K / 4) + (bj >> 2);
  const device T* sc_src = scales + wrow * size_t(K / GS), *bi_src = biases + wrow * size_t(K / GS);
  auto fetch_w = [&](int kb, thread uint4& r0, thread uint4& r1, thread float& sf, thread float& bf) {
    const device packed_uint4* p4 = (const device packed_uint4*)(wsrc + kb * 16);
    const int g = kb / (GS / 64);
    r0 = uint4(p4[0]); r1 = uint4(p4[1]); sf = float(sc_src[g]); bf = float(bi_src[g]);
  };
  auto store_w = [&](threadgroup T* dst_base, uint4 r0, uint4 r1, float sf, float bf) {
    threadgroup T* row_p = dst_base + bi * 64u;
    uint words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) {
      const uint col = bj + uint(c) * 8u, w0 = words[c * 2], w1 = words[c * 2 + 1];
      vec<T, 8> v;
      v[0] = T(sf * float(w0 & 0xffu) + bf); v[1] = T(sf * float((w0 >> 8) & 0xffu) + bf);
      v[2] = T(sf * float((w0 >> 16) & 0xffu) + bf); v[3] = T(sf * float((w0 >> 24) & 0xffu) + bf);
      v[4] = T(sf * float(w1 & 0xffu) + bf); v[5] = T(sf * float((w1 >> 8) & 0xffu) + bf);
      v[6] = T(sf * float((w1 >> 16) & 0xffu) + bf); v[7] = T(sf * float((w1 >> 24) & 0xffu) + bf);
      *(threadgroup vec<T, 8>*)(row_p + (col ^ xoff_s)) = v;
    }
  };
  const int tile_rows = min(BM, M - y_row), sm = SM * int(sgid), rows = min(SM, tile_rows - sm);
  const short2 sc = BaseNAXFrag::get_coord();
  const device T* x0 = x + int64_t(y_row + min(sm + int(sc.y), tile_rows - 1)) * int64_t(K) + sc.x;
  const device T* x1 = x + int64_t(y_row + min(sm + int(sc.y) + 8, tile_rows - 1)) * int64_t(K) + sc.x;
  const uint xoff_l = (uint(sc.y) & 3u) << 4;
  NAXTile<float, 1, 4> D; D.clear();
  uint4 r0, r1; float sf, bf;
  fetch_w(0, r0, r1, sf, bf); store_w(Ws, r0, r1, sf, bf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    const bool more = kb + 1 < K_it;
    if (more) fetch_w(kb + 1, r0, r1, sf, bf);
    if (rows > 0) {
      const threadgroup T* ws = Ws + (DB ? (kb & 1) * 4096 : 0) + int(sc.y) * 64;
      STEEL_PRAGMA_NO_UNROLL for (short s = 0; s < 4; s++) {
        const uint kcol = (uint(s) * 16u + uint(sc.x)) ^ xoff_l;
        const vec<T, 4> a0 = *(const device vec<T, 4>*)(x0 + kb * 64 + s * 16);
        const vec<T, 4> a1 = *(const device vec<T, 4>*)(x1 + kb * 64 + s * 16);
        frag_t a;
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { a[c] = a0[c]; a[4 + c] = a1[c]; }
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 2; j++) {
          const threadgroup T* p0 = ws + j * 32 * 64 + kcol;
          const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p0);
          const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(p0 + 8 * 64);
          const vec<T, 4> v0 = *(const threadgroup vec<T, 4>*)(p0 + 16 * 64);
          const vec<T, 4> v1 = *(const threadgroup vec<T, 4>*)(p0 + 24 * 64);
          frag_t b0, b1;
          STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { b0[c] = u0[c]; b0[4 + c] = u1[c]; b1[c] = v0[c]; b1[4 + c] = v1[c]; }
          BaseNAXFrag::mma(D.frag_at(0, j * 2), D.frag_at(0, j * 2 + 1), a,
              metal::bool_constant<false>{}, b0, b1, metal::bool_constant<true>{});
        }
      }
    }
    if (more) {
      if constexpr (!DB) threadgroup_barrier(mem_flags::mem_threadgroup);
      store_w(Ws + (DB ? ((kb + 1) & 1) * 4096 : 0), r0, r1, sf, bf);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (rows <= 0) return;
  device T* yb = y + int64_t(y_row + sm) * int64_t(N) + y_col;
  if (rows == SM) D.store(yb, N); else D.store_safe(yb, N, short2(BN, rows));
}
"""#

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];
            uint3 tid = threadgroup_position_in_grid;
            // Cell i of the grid, counted along x: bands of `width` columns,
            // row-major inside a band. The last band may be narrower.
            const uint gx = threadgroups_per_grid.x;
            const uint gy = threadgroups_per_grid.y;
            const uint i = tid.y * gx + tid.x;
            const uint first = i / (uint(BAND) * gy) * uint(BAND);
            const uint width = min(uint(BAND), gx - first);
            const uint j = i - first * gy;
            tid.x = first + j % width;
            tid.y = j / width;
            qmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + Qwen4ExpGDNHalfOut.staged + "\n",
        ensureRowContiguous: true)
}

extension Qwen4ExpTextModel {
    /// `Qwen4ExpPrefillDense`'s load-time comparison; nothing with it off.
    func preparePrefillDenseBanks() {
        guard Qwen4ExpPrefillDense.active else { return }
        var moeBlocks = [Qwen35SparseMoeBlock]()
        for layer in model.layers { moeBlocks.append(layer.mlp) }
        Qwen4ExpPrefillDense.prepare(
            gdn: model.layers.compactMap(\.linearAttn),
            attention: model.layers.compactMap(\.selfAttn),
            moe: moeBlocks)
    }
}
