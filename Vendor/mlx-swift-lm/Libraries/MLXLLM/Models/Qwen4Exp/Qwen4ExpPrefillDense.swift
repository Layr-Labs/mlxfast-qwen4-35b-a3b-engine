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
        case gdnIn, gdnOut, qsaQ, qsaO

        var name: String { ["gdn_in", "gdn_out", "qsa_q", "qsa_o"][rawValue] }
        var k: Int { [2048, 4096, 2048, 4096][rawValue] }
        var n: Int { [12352, 2048, 8192, 2048][rawValue] }
    }
    private static let explicitBanks = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"] != nil
    private static let kinds: Set<String> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"] ?? "gdn_in,qsa_q"
        let names = raw.lowercased().split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        return names.isEmpty ? Set(Kind.allCases.map(\.name)) : Set(names)
    }()

    /// Kill/override: `DARKBLOOM_QWEN4_SHARED_GATE_N1=0|race|force` (default `race`, `cutoff=0.985`).
    private static let sharedGateMode: String = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SHARED_GATE_N1"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return "off" }
        if raw == "force" || raw == "1" || raw == "true" { return "force" }
        return "race"
    }()

    /// Kill/override: `DARKBLOOM_QWEN4_PREFILL_DENSE_V2=0|race|force` (16 KiB + `streamA`, cutoff=0.985).
    private static let v2Mode = Qwen4ExpGDNHalfOut.triMode("DARKBLOOM_QWEN4_PREFILL_DENSE_V2")
    private static let sharedDownMode = Qwen4ExpGDNHalfOut.triMode("DARKBLOOM_QWEN4_PREFILL_SHARED_DOWN")
    private static let qkviMode = Qwen4ExpGDNHalfOut.triMode("DARKBLOOM_QWEN4_QSA_PREFILL_QKVI")
    nonisolated(unsafe) private static var v2Kinds: Set<Kind> = []
    nonisolated(unsafe) private static var sharedDownTable: [ObjectIdentifier: QuantizedLinear] = [:]
    nonisolated(unsafe) private static var qkviTable: [ObjectIdentifier: (q: QuantizedLinear, k: QuantizedLinear, v: QuantizedLinear, i: QuantizedLinear)] = [:]

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table: [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)] = [:]
    nonisolated(unsafe) private static var sharedGateTable: [ObjectIdentifier: (bank: QuantizedLinear, useNax: Bool)] = [:]
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> (kind: Kind, bank: QuantizedLinear)? {
        lock.withLock { table[ObjectIdentifier(bank)] }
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
            return runSharedGateN1(sg.bank, x.reshaped([rows, 2048]), useNax: sg.useNax)
                .reshaped(Array(x.shape.dropLast()) + [1])
        }
        if (257 ... 512).contains(rows), x.dim(-1) == 512,
            let sd = lock.withLock({ sharedDownTable[ObjectIdentifier(linear)] })
        {
            return runSharedDown(sd, x.reshaped([rows, 512]))
                .reshaped(Array(x.shape.dropLast()) + [2048])
        }
        guard let e = entry(for: linear), x.dim(-1) == e.kind.k else { return nil }
        guard rows == 512 || (e.kind == .gdnIn && parts.contains(rows)) else { return nil }
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]))
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`.
    private static func run(_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, v2: Bool? = nil) -> MLXArray {
        let rows = x.dim(0)
        let useV2 = v2 ?? lock.withLock { v2Kinds.contains(kind) }
        let kObj = useV2 ? kernelV2 : kernel
        return kObj(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
            ],
            grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
            threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    private static func runSharedDown(_ bank: QuantizedLinear, _ x: MLXArray) -> MLXArray {
        let rows = x.dim(0)
        return kernelG128(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [("T", x.dtype), ("K", 512), ("N", 2048)],
            grid: (4096, (rows + 63) / 64, 1), threadGroup: (128, 1, 1),
            outputShapes: [[rows, 2048]], outputDTypes: [x.dtype])[0]
    }
    private static func runQSAQKVI(
        _ x: MLXArray, q: QuantizedLinear, k: QuantizedLinear, v: QuantizedLinear, i: QuantizedLinear
    ) -> [MLXArray] {
        let rows = x.dim(0)
        return qkviKernel(
            [x, q.weight, q.scales, q.biases!, k.weight, k.scales, k.biases!,
             v.weight, v.scales, v.biases!, i.weight, i.scales, i.biases!],
            template: [("T", x.dtype), ("K", 2048), ("BAND", band)],
            grid: (164 * 128, (rows + 63) / 64, 1), threadGroup: (128, 1, 1),
            outputShapes: [[rows, 8192], [rows, 512], [rows, 512], [rows, 128]],
            outputDTypes: [x.dtype, x.dtype, x.dtype, x.dtype])
    }
    /// Fused `[q, k, v, idxKey]` prefill projection (`<=96 GPR, 16 KiB`, 0-ULP, cold-raced).
    static func applyQSAQKVI(_ x: MLXArray, q: Linear) -> [MLXArray]? {
        guard active, x.dtype == .bfloat16, x.ndim == 3, x.dim(0) == 1,
            x.dim(2) == 2048, [256, 512].contains(x.dim(1)),
            let b = lock.withLock({ qkviTable[ObjectIdentifier(q)] })
        else { return nil }
        let rows = x.dim(1)
        let o = runQSAQKVI(x.reshaped([rows, 2048]), q: b.q, k: b.k, v: b.v, i: b.i)
        guard o.count == 4 else { return nil }
        return [o[0].reshaped([1, rows, 8192]), o[1].reshaped([1, rows, 512]),
                o[2].reshaped([1, rows, 512]), o[3].reshaped([1, rows, 128])]
    }

    private static func runSharedGateN1(_ bank: QuantizedLinear, _ x: MLXArray, useNax: Bool) -> MLXArray {
        let rows = x.dim(0)
        if useNax {
            return sharedGateN1NaxKernel(
                [x, bank.weight, bank.scales, bank.biases!],
                template: [("T", x.dtype), ("K", 2048)],
                grid: (32, (rows + 15) / 16, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, 1]], outputDTypes: [x.dtype])[0]
        }
        return sharedGateN1Kernel(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [("T", x.dtype), ("K", 2048)],
            grid: (((rows + 7) / 8) * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[rows, 1]], outputDTypes: [x.dtype])[0]
    }

    // MARK: Load

    static func prepare(
        gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention], moe: [Qwen35SparseMoeBlock] = []
    ) {
        guard active else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        // The fused in-projection is private to its layer: a call of
        // `projectInputs` passes it through `apply`. Nothing is evaluated.
        var jobs = [(Kind, Linear)]()
        for layer in gdn {
            capturing = true
            captured = []
            _ = layer.projectInputs(
                MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
            capturing = false
            if captured.count == 1 { jobs.append((.gdnIn, captured[0])) }
        }
        captured = []
        jobs += gdn.map { (.gdnOut, $0.outProj) }
        jobs += attention.map { (.qsaQ, $0.qProj) }
        jobs += attention.map { (.qsaO, $0.oProj) }

        var next = [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)]()
        var byKind = [Kind: [(Linear, QuantizedLinear)]]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        let raceQsaOV2 = !explicitBanks && v2Mode != "off"
        for (kind, linear) in jobs where kinds.contains(kind.name) || (raceQsaOV2 && kind == .qsaO) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { continue }
            if kinds.contains(kind.name) {
                if verify(kind, linear, q, v2: false) {
                    next[ObjectIdentifier(linear)] = (kind, q)
                    byKind[kind, default: []].append((linear, q))
                    same[kind, default: 0] += 1
                } else {
                    different[kind, default: 0] += 1
                }
            } else {
                byKind[kind, default: []].append((linear, q))
            }
        }
        var wonV2 = Set<Kind>()
        var v2Notes = [Kind: String]()
        if v2Mode != "off" {
            for kind in Kind.allCases {
                guard let banks = byKind[kind], !banks.isEmpty else { continue }
                let vsStock = (kind == .qsaO && !kinds.contains(kind.name))
                let exactFirst = verify(kind, banks[0].0, banks[0].1, v2: true)
                    && (banks.count == 1 || verify(kind, banks[banks.count - 1].0, banks[banks.count - 1].1, v2: true))
                guard exactFirst else { v2Notes[kind] = "v2=DIFFERENT"; continue }
                if v2Mode == "force" {
                    wonV2.insert(kind); v2Notes[kind] = "v2=forced"
                    if vsStock { for (lin, q) in banks { next[ObjectIdentifier(lin)] = (kind, q) }; same[kind] = banks.count }
                    continue
                }
                let maxCold = 12
                let step = max(1, banks.count / maxCold)
                var cold = [(Linear, QuantizedLinear)]()
                var idx = 0
                while idx < banks.count && cold.count < maxCold {
                    cold.append(banks[idx])
                    idx += step
                }
                let px = MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8340 + kind.rawValue))).asType(.bfloat16)
                let px3 = px.reshaped([1, 512, kind.k])
                let _ = try? checkedEval(px, px3)
                let res = try? withError { err -> (won: Bool, ratio: Double) in
                    let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 12, warmup: 2, cutoff: 0.985) { alt in
                        var outs = [MLXArray](); outs.reserveCapacity(cold.count)
                        for (lin, cq) in cold {
                            if alt { outs.append(run(kind, cq, px, v2: true)) }
                            else if vsStock { outs.append(Qwen4ExpAffineQMM.apply(lin, px3).reshaped([512, kind.n])) }
                            else { outs.append(run(kind, cq, px, v2: false)) }
                        }
                        try err.check(); return outs
                    }
                    try err.check(); return r
                }
                if let res {
                    if res.won {
                        wonV2.insert(kind)
                        if vsStock { for (lin, q) in banks { next[ObjectIdentifier(lin)] = (kind, q) }; same[kind] = banks.count }
                    }
                    v2Notes[kind] = String(format: "v2=%@(%d cold, %.4f)", res.won ? "on" : "off", cold.count, res.ratio)
                }
            }
        }
        lock.withLock {
            table = next
            v2Kinds = wonV2
        }
        let sgNote = prepareSharedGateN1(moe)
        let sdNote = prepareSharedDown(moe)
        let qkviNote = prepareQSAQKVI(attention)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        var list = [String]()
        for kind in Kind.allCases {
            let bad = different[kind] ?? 0
            let total = jobs.filter { $0.0 == kind }.count
            var entry = "\(kind.name) \(same[kind] ?? 0) of \(total)"
            if bad > 0 { entry += " (\(bad) DIFFERENT, stock)" }
            if let n = v2Notes[kind] { entry += " [\(n)]" }
            list.append(entry)
        }
        if !sgNote.isEmpty { list.append(sgNote) }
        if !sdNote.isEmpty { list.append(sdNote) }
        if !qkviNote.isEmpty { list.append(qkviNote) }
        var msg = "[qwen4-prefill-dense] band \(band): bit-identical and served: "
        msg += list.joined(separator: ", ")
        msg += String(format: "; %.0f ms\n", ms)
        FileHandle.standardError.write(Data(msg.utf8))
    }

    /// 0-ULP bit-check + 16-layer cold race (`cutoff=0.985`) for `shared_expert_gate` (`N=1, K=2048`).
    private static func prepareSharedGateN1(_ moe: [Qwen35SparseMoeBlock]) -> String {
        lock.withLock { sharedGateTable = [:] }
        guard sharedGateMode != "off", !moe.isEmpty else { return "" }
        var jobs = [(lin: Linear, q: QuantizedLinear)]()
        for blk in moe {
            guard let q = blk.sharedExpertGate as? QuantizedLinear,
                ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
                q.bits == 8, q.groupSize == 64, q.mode == .affine, q.bias == nil, q.biases != nil,
                q.weight.dim(0) == 1, q.weight.dim(1) * 4 == 2048
            else { continue }
            jobs.append((blk.sharedExpertGate, q))
        }
        guard !jobs.isEmpty else { return "" }
        func verifySG(_ job: (lin: Linear, q: QuantizedLinear), useNax: Bool) -> Bool {
            (try? withError { err -> Bool in
                var want = [MLXArray]()
                var got = [MLXArray]()
                for (si, m) in [(0, 512), (1, 256), (2, 128)] {
                    let scale: Float = si == 1 ? 24.0 : 1.0
                    let flat = (MLXRandom.normal([m, 2048], key: MLXRandom.key(UInt64(8450 + si))) * scale)
                        .asType(.bfloat16)
                    let stock = Qwen4ExpAffineQMM.apply(job.lin, flat.reshaped([1, m, 2048])).reshaped([m, 1])
                    want.append(stock)
                    got.append(runSharedGateN1(job.q, flat, useNax: useNax))
                }
                try err.check()
                return try Qwen4ExpGDNPrefill.sameBits(got, want)
            }) ?? false
        }
        var chosenNax: Bool?
        for tryNax in [true, false] {
            if verifySG(jobs[0], useNax: tryNax)
                && (jobs.count == 1 || verifySG(jobs[jobs.count - 1], useNax: tryNax))
            {
                chosenNax = tryNax
                break
            }
        }
        guard let useNax = chosenNax else {
            return "sh_gate 0 of \(jobs.count)"
        }
        var won = false
        var note = ""
        if sharedGateMode == "force" {
            won = true
            note = "[forced]"
        } else {
            let maxCold = 16
            let step = max(1, jobs.count / maxCold)
            var cold = [(lin: Linear, q: QuantizedLinear)]()
            var idx = 0
            while idx < jobs.count && cold.count < maxCold {
                cold.append(jobs[idx])
                idx += step
            }
            let px = (MLXRandom.normal([512, 2048], key: MLXRandom.key(8460)) * Float(1.0)).asType(.bfloat16)
            let px3 = px.reshaped([1, 512, 2048])
            let _ = try? checkedEval(px, px3)
            let res = try? withError { err -> (won: Bool, ratio: Double) in
                let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 12, warmup: 2, cutoff: 0.985) { alt in
                    var outs = [MLXArray]()
                    outs.reserveCapacity(cold.count)
                    for j in cold {
                        if alt {
                            outs.append(runSharedGateN1(j.q, px, useNax: useNax))
                        } else {
                            outs.append(Qwen4ExpAffineQMM.apply(j.lin, px3).reshaped([512, 1]))
                        }
                    }
                    try err.check()
                    return outs
                }
                try err.check()
                return r
            }
            if let res {
                won = res.won
                note = String(format: "[%.4f]", res.ratio)
            }
        }
        let tag = useNax ? "nax" : "steel"
        guard won else { return "sh_gate(\(tag)) 0 of \(jobs.count)\(note)" }
        var nextSG = [ObjectIdentifier: (bank: QuantizedLinear, useNax: Bool)]()
        var okCount = 0
        for j in jobs where verifySG(j, useNax: useNax) {
            nextSG[ObjectIdentifier(j.lin)] = (j.q, useNax)
            okCount += 1
        }
        lock.withLock { sharedGateTable = nextSG }
        return "sh_gate(\(tag)) \(okCount) of \(jobs.count)\(note)"
    }

    private static func supportsQ8(_ linear: Linear, n: Int, k: Int, g: Int) -> QuantizedLinear? {
        guard let q = linear as? QuantizedLinear, ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8, q.groupSize == g, q.globalScale == nil,
            let b = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16, b.dtype == .bfloat16,
            q.weight.shape == [n, k / 4], q.scales.shape == [n, k / g], b.shape == [n, k / g]
        else { return nil }
        return q
    }
    private static func coldPick(_ mode: String, _ count: Int, _ body: (Bool) throws -> [MLXArray]) -> (won: Bool, note: String) {
        if mode == "force" { return (true, "[forced]") }
        guard let r = (try? withError { e -> (won: Bool, ratio: Double) in
            let x = try Qwen4ExpHCPrefillNax.coldRace(pairs: 12, warmup: 2, cutoff: 0.985) { alt in
                let o = try body(alt); try e.check(); return o
            }
            try e.check(); return x
        }) else { return (false, "") }
        return (r.won, String(format: "[%d cold, %.4f]", count, r.ratio))
    }
    private static func prepareSharedDown(_ moe: [Qwen35SparseMoeBlock]) -> String {
        lock.withLock { sharedDownTable = [:] }
        guard sharedDownMode != "off", !moe.isEmpty else { return "" }
        let jobs = moe.compactMap { b -> (Linear, QuantizedLinear)? in
            supportsQ8(b.sharedExpert.downProj, n: 2048, k: 512, g: 128).map { (b.sharedExpert.downProj, $0) }
        }
        guard !jobs.isEmpty else { return "" }
        func ok(_ j: (Linear, QuantizedLinear)) -> Bool {
            (try? withError { e -> Bool in
                var w = [MLXArray](), g = [MLXArray]()
                for (si, m) in [(0, 512), (1, 320)] {
                    let x = (MLXRandom.normal([m, 512], key: MLXRandom.key(UInt64(8600 + si))) * Float(si == 0 ? 1 : 24)).asType(.bfloat16)
                    w.append(Qwen4ExpAffineQMM.apply(j.0, x.reshaped([1, m, 512])).reshaped([m, 2048])); g.append(runSharedDown(j.1, x))
                }
                try e.check(); return try Qwen4ExpGDNPrefill.sameBits(g, w)
            }) ?? false
        }
        guard ok(jobs[0]) && (jobs.count == 1 || ok(jobs[jobs.count - 1])) else { return "sh_down 0/\(jobs.count) [DIFF]" }
        let step = max(1, jobs.count / 24), cold = stride(from: 0, to: jobs.count, by: step).prefix(24).map { jobs[$0] }
        let px = MLXRandom.normal([512, 512], key: MLXRandom.key(8620)).asType(.bfloat16), px3 = px.reshaped([1, 512, 512])
        _ = try? checkedEval(px, px3)
        let pick = coldPick(sharedDownMode, cold.count) { alt in
            cold.map { alt ? runSharedDown($0.1, px) : Qwen4ExpAffineQMM.apply($0.0, px3).reshaped([512, 2048]) }
        }
        guard pick.won else { return "sh_down 0/\(jobs.count) \(pick.note)" }
        var tbl = [ObjectIdentifier: QuantizedLinear]()
        for j in jobs where ok(j) { tbl[ObjectIdentifier(j.0)] = j.1 }
        lock.withLock { sharedDownTable = tbl }
        return "sh_down \(tbl.count)/\(jobs.count) \(pick.note)"
    }
    private static func prepareQSAQKVI(_ attention: [Qwen4ExpAttention]) -> String {
        lock.withLock { qkviTable = [:] }
        guard qkviMode != "off", !attention.isEmpty else { return "" }
        typealias J = (ql: Linear, kl: Linear, vl: Linear, il: Linear, q: QuantizedLinear, k: QuantizedLinear, v: QuantizedLinear, i: QuantizedLinear)
        let jobs = attention.compactMap { a -> J? in
            guard let il = a.indexer.denseKeyOnlyLinear(), let q = supportsQ8(a.qProj, n: 8192, k: 2048, g: 64),
                let k = supportsQ8(a.kProj, n: 512, k: 2048, g: 64), let v = supportsQ8(a.vProj, n: 512, k: 2048, g: 64),
                let i = supportsQ8(il, n: 128, k: 2048, g: 64) else { return nil }
            return (a.qProj, a.kProj, a.vProj, il, q, k, v, i)
        }
        guard !jobs.isEmpty else { return "" }
        func base(_ j: J, _ x3: MLXArray, _ m: Int) -> [MLXArray] {
            [(apply(j.ql, x3) ?? Qwen4ExpAffineQMM.apply(j.ql, x3)).reshaped([m, 8192]),
             Qwen4ExpAffineQMM.apply(j.kl, x3).reshaped([m, 512]), Qwen4ExpAffineQMM.apply(j.vl, x3).reshaped([m, 512]),
             Qwen4ExpAffineQMM.apply(j.il, x3).reshaped([m, 128])]
        }
        func ok(_ j: J) -> Bool {
            (try? withError { e -> Bool in
                var w = [MLXArray](), g = [MLXArray]()
                for (si, m) in [(0, 512), (1, 256)] {
                    let x = (MLXRandom.normal([m, 2048], key: MLXRandom.key(UInt64(8650 + si))) * Float(si == 0 ? 1 : 24)).asType(.bfloat16)
                    w += base(j, x.reshaped([1, m, 2048]), m); g += runQSAQKVI(x, q: j.q, k: j.k, v: j.v, i: j.i)
                }
                try e.check(); return try Qwen4ExpGDNPrefill.sameBits(g, w)
            }) ?? false
        }
        guard ok(jobs[0]) && (jobs.count == 1 || ok(jobs[jobs.count - 1])) else { return "qsa_qkvi 0/\(jobs.count) [DIFF]" }
        let px = MLXRandom.normal([512, 2048], key: MLXRandom.key(8670)).asType(.bfloat16), px3 = px.reshaped([1, 512, 2048])
        _ = try? checkedEval(px, px3)
        let pick = coldPick(qkviMode, jobs.count) { alt in
            jobs.flatMap { alt ? runQSAQKVI(px, q: $0.q, k: $0.k, v: $0.v, i: $0.i) : base($0, px3, 512) }
        }
        guard pick.won else { return "qsa_qkvi 0/\(jobs.count) \(pick.note)" }
        var tbl = [ObjectIdentifier: (q: QuantizedLinear, k: QuantizedLinear, v: QuantizedLinear, i: QuantizedLinear)]()
        for j in jobs where ok(j) { tbl[ObjectIdentifier(j.ql)] = (j.q, j.k, j.v, j.i) }
        lock.withLock { qkviTable = tbl }
        return "qsa_qkvi \(tbl.count)/\(jobs.count) \(pick.note)"
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(_ kind: Kind, _ linear: Linear, _ q: QuantizedLinear, v2: Bool) -> Bool {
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
                    run(kind, q, flat, v2: v2),
                    concatenated([run(kind, q, flat[..<h], v2: v2), run(kind, q, flat[h...], v2: v2)], axis: 0),
                ]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    private static let bandIndexSource = """
        uint3 tid = threadgroup_position_in_grid;
        const uint gx = threadgroups_per_grid.x;
        const uint gy = threadgroups_per_grid.y;
        const uint i = tid.y * gx + tid.x;
        const uint first = i / (uint(BAND) * gy) * uint(BAND);
        const uint width = min(uint(BAND), gx - first);
        const uint j = i - first * gy;
        tid.x = first + j % width;
        tid.y = j / width;
        """
    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: "threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];\n" + bandIndexSource
            + "\nqmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16>(w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K, tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + Qwen4ExpGDNHalfOut.staged + "\n",
        ensureRowContiguous: true)
    private static let kernelV2 = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_v2",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: "threadgroup T Ws[2 * 64 * 64];\n" + bandIndexSource
            + "\nqmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16, true>(w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K, tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + Qwen4ExpGDNHalfOut.staged + "\n",
        ensureRowContiguous: true)
    private static let denseHdr = MiMoV26NAXMetalSources.mlxHeader
        + "\nusing namespace metal;\nusing namespace mlx::steel;\n" + Qwen4ExpGDNHalfOut.staged + "\n"
    private static let kernelG128 = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_g128_v2",
        inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: "threadgroup T Ws[2 * 64 * 64];\nqmm_t_nax_staged_impl<T, 128, 8, T, 64, 64, 64, 16, true>(w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
        header: denseHdr, ensureRowContiguous: true)
    private static let qkviKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qkvi_sk4",
        inputNames: ["x", "wq", "sq", "bq", "wk", "sk", "bk", "wv", "sv", "bv", "wi", "si", "bi"],
        outputNames: ["yq", "yk", "yv", "yi"],
        source: "threadgroup T Ws[2 * 64 * 64];\n" + bandIndexSource + "\n" + """
const uint sg = simdgroup_index_in_threadgroup, ln = thread_index_in_simdgroup;
if (tid.x < 128u) {
  qmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16, true>(wq, sq, bq, x, yq, Ws, K, 8192, int(x_shape[0]), K, tid, sg, ln);
} else {
  const uint tx = tid.x; const device uint32_t* wp; const device T* sp; const device T* bp; device T* yp; int N;
  if (tx < 144u) { wp = wk; sp = sk; bp = bk; yp = yk; N = 512; tid.x = tx - 128u; }
  else if (tx < 160u) { wp = wv; sp = sv; bp = bv; yp = yv; N = 512; tid.x = tx - 144u; }
  else { wp = wi; sp = si; bp = bi; yp = yi; N = 128; tid.x = tx - 160u; }
  constexpr int BKP = 72, TS = 32 * BKP;
  const int M = int(x_shape[0]), y_row = int(tid.y) * 64, y_col = int(tid.x) * 32;
  const int tix = int(sg) * 32 + int(ln), bi = tix >> 2, bj = tix & 3;
  const int tr = min(64, M - y_row), sm = 16 * int(sg), rows = min(16, tr - sm);
  const short2 sc = BaseNAXFrag::get_coord();
  const device T* x0 = x + int64_t(y_row + min(sm + int(sc.y), tr - 1)) * K + sc.x;
  const device T* x1 = x + int64_t(y_row + min(sm + int(sc.y) + 8, tr - 1)) * K + sc.x;
  const device uint32_t* ws0 = wp + int64_t(y_col + bi) * (K / 4) + bj * 4;
  const device T* ss0 = sp + int64_t(y_col + bi) * (K / 64), *bs0 = bp + int64_t(y_col + bi) * (K / 64);
  using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;
  NAXTile<float, 1, 2> Dt; Dt.clear();
  _Pragma("clang loop unroll(disable)")
  for (int pz = 0; pz < 4; pz++) {
    NAXTile<float, 1, 2> Dp; Dp.clear();
    _Pragma("clang loop unroll(disable)")
    for (int it = 0; it < 8; it++) {
      const int k = pz * 512 + it * 64, g = k >> 6;
      const uint4 rw = *(const device uint4*)(ws0 + (k >> 2));
      const float sv = float(ss0[g]), bv = float(bs0[g]);
      threadgroup T* d = Ws + (it & 1) * TS + bi * BKP + bj * 16;
      _Pragma("clang loop unroll(full)") for (short h = 0; h < 2; h++) { vec<T, 8> v;
        _Pragma("clang loop unroll(full)") for (short c = 0; c < 8; c++) v[c] = T(sv * float((rw[2*h+(c>>2)] >> (8*(c&3))) & 0xffu) + bv);
        *(threadgroup vec<T, 8>*)(d + h * 8) = v; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (rows > 0) {
        const threadgroup T* wt = Ws + (it & 1) * TS + int(sc.y) * BKP + int(sc.x);
        _Pragma("clang loop unroll_count(2)") for (short s = 0; s < 4; s++) {
          const vec<T, 4> a0 = *(const device vec<T, 4>*)(x0 + k + s * 16), a1 = *(const device vec<T, 4>*)(x1 + k + s * 16);
          frag_t a, b0, b1; const threadgroup T* p0 = wt + s * 16, *p1 = p0 + 16 * BKP;
          _Pragma("clang loop unroll(full)") for (short h = 0; h < 2; h++) {
            const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p0 + h*8*BKP), u1 = *(const threadgroup vec<T, 4>*)(p1 + h*8*BKP);
            _Pragma("clang loop unroll(full)") for (short c = 0; c < 4; c++) { b0[h*4+c] = u0[c]; b1[h*4+c] = u1[c]; } }
          _Pragma("clang loop unroll(full)") for (short c = 0; c < 4; c++) { a[c] = a0[c]; a[4+c] = a1[c]; }
          BaseNAXFrag::mma(Dp.frag_at(0,0), Dp.frag_at(0,1), a, metal::bool_constant<false>{}, b0, b1, metal::bool_constant<true>{}); } }
      threadgroup_barrier(mem_flags::mem_threadgroup); }
    _Pragma("clang loop unroll(full)") for (short j = 0; j < 2; j++)
      _Pragma("clang loop unroll(full)") for (short c = 0; c < 8; c++) Dt.frag_at(0,j)[c] += Dp.frag_at(0,j)[c]; }
  if (rows <= 0) return; yp += int64_t(y_row + sm) * N + y_col;
  if (rows == 16) Dt.store(yp, N); else Dt.store_safe(yp, N, short2(32, rows)); }
""",
        header: denseHdr, ensureRowContiguous: true)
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
    /// 0-TGP 0-barrier 0-spill 32-TG NAX `16x32x16` kernel for `shared_expert_gate` (`N=1`) matching `qmm_t_nax_tgp_impl` 0-ULP on M5 Max.
    private static let sharedGateN1NaxKernel = MLXFast.metalKernel(
        name: "qwen4_shared_gate_n1_nax",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            constexpr int P = K / 64;
            const int M = x_shape[0], row0 = int(threadgroup_position_in_grid.y) * 16;
            const short sgp_sm = short(min(16, M - row0));
            if (sgp_sm <= 0) return;
            const short2 sc = BaseNAXFrag::get_coord();
            const bool is_row0 = (sc.y == 0);
            const device uint8_t* wb = (const device uint8_t*)w;
            const device T* xr = x + size_t(row0) * K;
            NAXTile<float, 1, 2> Dtile;
            Dtile.clear();
            const BaseNAXFrag::dtype_frag_t<T> bz(T(0));
            #pragma clang loop unroll(disable)
            for (int p = 0; p < P; ++p) {
              const float sf = float(scales[p]), bf = float(biases[p]);
              #pragma clang loop unroll(full)
              for (int kk1 = 0; kk1 < 64; kk1 += 32) {
                NAXTile<T, 1, 2> Atile;
                if (sgp_sm == 16) {
                  Atile.load(xr + p * 64 + kk1, K);
                } else {
                  Atile.load_safe(xr + p * 64 + kk1, K, short2(32, sgp_sm));
                }
                BaseNAXFrag::dtype_frag_t<T> b0(T(0)), b1(T(0));
                if (is_row0) {
                  const device uint8_t* w0 = wb + p * 64 + kk1 + sc.x;
                  const device uint8_t* w1 = w0 + 16;
                  #pragma clang loop unroll(full)
                  for (int j = 0; j < 4; ++j) {
                    b0[j] = T(sf * float(w0[j]) + bf);
                    b1[j] = T(sf * float(w1[j]) + bf);
                  }
                }
                BaseNAXFrag::mma(
                    Dtile.frag_at(0, 0), Dtile.frag_at(0, 1),
                    Atile.frag_at(0, 0), metal::bool_constant<false>{},
                    b0, bz, metal::bool_constant<true>{});
                BaseNAXFrag::mma(
                    Dtile.frag_at(0, 0), Dtile.frag_at(0, 1),
                    Atile.frag_at(0, 1), metal::bool_constant<false>{},
                    b1, bz, metal::bool_constant<true>{});
              }
            }
            Dtile.store_safe(y + row0, 1, short2(1, sgp_sm));
            """,
        header: MiMoV26NAXMetalSources.mlxHeader
            + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)
}

extension Qwen4ExpTextModel {
    /// `Qwen4ExpPrefillDense`'s load-time comparison; nothing with it off.
    func preparePrefillDenseBanks() {
        guard Qwen4ExpPrefillDense.active else { return }
        var moeBlocks = [Qwen35SparseMoeBlock]()
        moeBlocks.reserveCapacity(model.layers.count)
        for layer in model.layers { moeBlocks.append(layer.mlp) }
        Qwen4ExpPrefillDense.prepare(
            gdn: model.layers.compactMap(\.linearAttn),
            attention: model.layers.compactMap(\.selfAttn),
            moe: moeBlocks)
    }
}
