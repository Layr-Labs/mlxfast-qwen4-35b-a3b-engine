// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Layer 0 reads only `tile(embed(token))` (the PLE input enters at layer 1),
// so its attention mixer's injection and its DeltaNet input projection are
// functions of the token id. At load they are built once for every id with the
// live launches of a 4-row verify window, and each window shape that serving
// uses (1–4 rows, the paired lead's two 4-row windows, the wide window) is
// compared bit for bit against its own live launches. Verify windows of a
// shape that matched gather their rows; every other call runs as before.
// Kill: DARKBLOOM_QWEN4_LAYER0_TABLE=0 (`force` skips the fit guard). Full
// check of every id and shape: DARKBLOOM_QWEN4_LAYER0_TABLE_CHECK=all.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpLayerZeroTable: @unchecked Sendable {
    private static let mode = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LAYER0_TABLE"]?
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
    static let enabled = !["0", "false", "no", "off"].contains(mode)
    /// `force`: skip the fit guard (small test models under a tight cap).
    static let forced = mode == "force"
    static let checkAll = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LAYER0_TABLE_CHECK"] == "all"

    private static let lock = NSLock()
    nonisolated(unsafe) private static var installed: Qwen4ExpLayerZeroTable?
    static var current: Qwen4ExpLayerZeroTable? { lock.withLock { installed } }
    nonisolated(unsafe) private static var prompt: Qwen4ExpLayerZeroTable?

    /// Recent `embedAndTile` outputs and their ids (identity, not values).
    private final class Noted {
        weak var hidden: MLXArray?
        let ids: MLXArray
        init(_ hidden: MLXArray, _ ids: MLXArray) {
            self.hidden = hidden
            self.ids = ids
        }
    }
    nonisolated(unsafe) private static var noted: [Noted] = []
    nonisolated(unsafe) private static var next = 0
    nonisolated(unsafe) private static var servedWindows = 0

    weak var layer: Qwen4ExpDecoderLayer?
    let projection: MLXArray
    let injection: MLXArray
    let widths: Set<Int>
    let pairs: Bool
    let canSkipMixer: Bool
    let hiddenSize: Int
    let convDim: Int
    let valueDim: Int
    let numVHeads: Int
    let headVDim: Int

    private init(
        layer: Qwen4ExpDecoderLayer, gdn: Qwen35GatedDeltaNet, projection: MLXArray,
        injection: MLXArray, widths: Set<Int>, pairs: Bool, canSkipMixer: Bool, hiddenSize: Int
    ) {
        self.layer = layer
        self.projection = projection
        self.injection = injection
        self.widths = widths
        self.pairs = pairs
        self.canSkipMixer = canSkipMixer
        self.hiddenSize = hiddenSize
        self.convDim = gdn.convDim
        self.valueDim = gdn.valueDim
        self.numVHeads = gdn.numVHeads
        self.headVDim = gdn.headVDim
    }

    static var served: Int { lock.withLock { servedWindows } }

    // MARK: - Serving

    /// Called by `embedAndTile` with its own output.
    static func note(_ hidden: MLXArray, ids: MLXArray) {
        guard let table = current, ids.ndim == 2, ids.dim(0) == 1,
            table.widths.contains(ids.dim(1)) || (table.pairs && ids.dim(1) == 4)
                || (ids.dim(1) == 512 && lock.withLock { prompt != nil })
        else { return }
        lock.withLock {
            let entry = Noted(hidden, ids)
            if noted.count < 16 { noted.append(entry) } else { noted[next] = entry }
            next = (next + 1) % 16
        }
    }

    private static func ids(of hidden: MLXArray) -> MLXArray? {
        lock.withLock { noted.first(where: { $0.hidden === hidden })?.ids }
    }

    private func rows(_ ids: MLXArray) -> (projection: Qwen35GatedDeltaNet.PairedProjection, inject: MLXArray) {
        let n = ids.dim(1)
        let flat = ids.reshaped(-1)
        let g = projection.take(flat, axis: 0).reshaped(1, n, -1)
        let z0 = convDim
        let b0 = z0 + valueDim
        let a0 = b0 + numVHeads
        return (
            (
                g[0..., 0..., 0 ..< z0],
                g[0..., 0..., z0 ..< b0].reshaped(1, n, numVHeads, headVDim),
                g[0..., 0..., b0 ..< a0],
                g[0..., 0..., a0 ..< (a0 + numVHeads)]
            ),
            injection.take(flat, axis: 0).reshaped(1, n, -1)
        )
    }

    /// Layer 0 of one verify window: when `qwen4DeferredVerify` consumes
    /// `projection` directly (so `mixed` values are unread), skip constructing
    /// `attnHyperConnection(x)` completely (`hyper` is `keep(x)` unchanged).
    static func prepared(_ layer: Qwen4ExpDecoderLayer, _ input: Qwen4ExpDecoderLayer.Residual)
        -> Qwen4ExpDecoderLayer.PreparedInput?
    {
        guard let table = current, table.layer === layer, case .hidden(let x) = input,
            x.ndim == 3, x.dim(0) == 1, table.widths.contains(x.dim(1)),
            let ids = ids(of: x), ids.dim(1) == x.dim(1)
        else { return nil }
        let kept = Qwen4ExpActivation.keep(x)
        let mixed: MLXArray
        let hyper: MLXArray
        if table.canSkipMixer, Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpGDNDeferred.active(positions: x.dim(1))
        {
            hyper = kept
            mixed = kept[0..., 0..., 0 ..< table.hiddenSize]
        } else {
            (mixed, hyper, _) = layer.attnHyperConnection(kept)
        }
        let rows = table.rows(ids)
        lock.withLock { servedWindows += 1 }
        return .init(mixer: (hyper, mixed, rows.inject), projection: rows.projection)
    }

    /// `pairedHiddenInput` for layer 0 of the pair lead.
    static func pairedPrepared(
        _ layer: Qwen4ExpDecoderLayer, _ current: Qwen4ExpDecoderLayer.Residual,
        _ next: Qwen4ExpDecoderLayer.Residual
    ) -> (Qwen4ExpDecoderLayer.PreparedInput, Qwen4ExpDecoderLayer.PreparedInput)? {
        guard let table = Self.current, table.pairs, table.layer === layer,
            case .hidden(let x) = current, case .hidden(let y) = next,
            x.ndim == 3, x.dim(0) == 1, x.dim(1) == 4, y.shape == x.shape,
            let a = ids(of: x), let b = ids(of: y), a.dim(1) == 4, b.dim(1) == 4
        else { return nil }
        let first = Qwen4ExpActivation.keep(x)
        let second = Qwen4ExpActivation.keep(y)
        let mixedA: MLXArray
        let hyperA: MLXArray
        let mixedB: MLXArray
        let hyperB: MLXArray
        if table.canSkipMixer, Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpGDNDeferred.active(positions: 4)
        {
            hyperA = first
            mixedA = first[0..., 0..., 0 ..< table.hiddenSize]
            hyperB = second
            mixedB = second[0..., 0..., 0 ..< table.hiddenSize]
        } else {
            (mixedA, hyperA, _) = layer.attnHyperConnection(first)
            (mixedB, hyperB, _) = layer.attnHyperConnection(second)
        }
        let both = table.rows(concatenated([a, b], axis: 1))
        func slice(_ r: Range<Int>) -> Qwen35GatedDeltaNet.PairedProjection {
            let p = both.projection
            return (p.qkv[0..., r, 0...], p.z[0..., r, 0..., 0...], p.b[0..., r, 0...], p.a[0..., r, 0...])
        }
        lock.withLock { servedWindows += 2 }
        return (
            .init(
                mixer: (hyperA, mixedA, both.inject[0..., 0 ..< 4, 0...]), projection: slice(0 ..< 4),
                both: both.projection),
            .init(mixer: (hyperB, mixedB, both.inject[0..., 4 ..< 8, 0...]), projection: slice(4 ..< 8))
        )
    }

    /// Prompt arithmetic can differ from the four-row lookup. Only use
    /// a bank made with the full 512-token mixer and projection. As in
    /// the verify path the mixed tensor is used for its shape alone.
    static func preparedPrompt(
        _ layer: Qwen4ExpDecoderLayer, _ input: Qwen4ExpDecoderLayer.Residual
    ) -> Qwen4ExpDecoderLayer.PreparedInput? {
        guard case .hidden(let x) = input, x.ndim == 3, x.dim(0) == 1, x.dim(1) == 512,
            let table = lock.withLock({ prompt }), table.layer === layer,
            let ids = ids(of: x), ids.shape == [1, 512], let gdn = layer.linearAttn,
            x.dtype == .bfloat16, x.dim(2) == table.hiddenSize * layer.attnHyperConnection.hcCount,
            Qwen4ExpGDNPrefill.applies(gdn, x)
        else { return nil }
        let r = table.rows(ids)
        return .init(
            mixer: (x, x[0..., 0..., 0 ..< table.hiddenSize], r.inject), projection: r.projection)
    }

    private static func makePrompt(
        _ model: Qwen4ExpTextModelInner, layer: Qwen4ExpDecoderLayer,
        gdn: Qwen35GatedDeltaNet, vocabulary: Int, n: Int, hc: Int
    ) -> Qwen4ExpLayerZeroTable? {
        let bytes = vocabulary * (n + hc) * 2
        guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LAYER0_PROMPT"),
            Qwen4ExpGDNPrefill.isEnabled, n == 12352, hc == 4,
            vocabulary >= 512, vocabulary.isMultiple(of: 512),
            fits(bytes, strict: true)
        else { return nil }
        return try? withError { error -> Qwen4ExpLayerZeroTable? in
            let p = MLXArray.zeros([vocabulary, n], dtype: .bfloat16)
            let i = MLXArray.zeros([vocabulary, hc], dtype: .bfloat16)
            eval(p, i)
            try error.check()
            for start in stride(from: 0, to: vocabulary, by: 512) {
                let ids = MLXArray((start ..< start + 512).map(Int32.init)).reshaped(1, 512)
                let (projected, injection) = live(model, layer, gdn, ids)
                guard projected.dtype == .bfloat16, injection.dtype == .bfloat16,
                    projected.shape == [1, 512, n], injection.shape == [1, 512, hc]
                else { return nil }
                p[start ..< start + 512] = projected[0]
                i[start ..< start + 512] = injection[0]
                eval(p, i)
                try error.check()
            }
            let result = Qwen4ExpLayerZeroTable(
                layer: layer, gdn: gdn, projection: p, injection: i,
                widths: [512], pairs: false, canSkipMixer: true, hiddenSize: gdn.hiddenSize)
            // Reorder rows, include boundary ids and duplicates, then compare
            // both state arrays and the output on a cold and a warm window.
            var rng = SplitMix(seed: 0x5035_3132)
            var state: CBv2RecurrentLayerState?
            for j in 0 ..< 6 {
                let ids = MLXArray((0 ..< 512).map { k -> Int32 in
                    if k == 0 { return 0 }
                    if k == 1 || k == 511 { return Int32(vocabulary - 1) }
                    return Int32(rng.next() % UInt64(vocabulary))
                }).reshaped(1, 512)
                let x = model.embedAndTile(ids)
                let (mixed, _, inject) = layer.attnHyperConnection(Qwen4ExpActivation.keep(x))
                let r = result.rows(ids)
                let full = gdn.projectInputs(mixed, B: 1, S: 512)
                let a = gdn.projectInputs(mixed[0..., ..<256, 0...], B: 1, S: 256)
                let b = gdn.projectInputs(mixed[0..., 256..., 0...], B: 1, S: 256)
                let halves = concatenated([fused(a), fused(b)], axis: 1)
                let gathered = fused(r.projection)
                guard try Qwen4ExpGDNPrefill.sameBits(
                    [inject, fused(full), halves], [r.inject, gathered, gathered])
                else { return nil }
                if j < 2 {
                    let passed = try Qwen4ExpGDNVecState.$scope.withValue(layer.vecGDNState) {
                        guard let base = Qwen4ExpGDNPrefill.recurrent(gdn, mixed, states: [state]),
                            let use = Qwen4ExpGDNPrefill.recurrent(
                                gdn, x[0..., 0..., 0 ..< gdn.hiddenSize], states: [state],
                                projected: r.projection),
                            let c = base.states.first?.conv, let s = base.states.first?.ssm,
                            let d = use.states.first?.conv, let t = use.states.first?.ssm
                        else { return false }
                        state = base.states.first
                        return try Qwen4ExpGDNPrefill.sameBits([base.output, c, s], [use.output, d, t])
                    }
                    if !passed { return nil }
                }
                try error.check()
            }
            return result
        }
    }

    // MARK: - Load

    /// The fit test for a table of `bytes` with the 16 GiB reserve. When it fails only because
    /// of the optional resident HC up copies, those are released first (their mixers take the
    /// 8-bit up path again with the same bits): the layer-zero tables outrank them.
    private static func fits(_ bytes: Int, strict: Bool) -> Bool {
        let cap = min(Int(ProcessInfo.processInfo.physicalMemory), Memory.memoryLimit)
        func room() -> Bool {
            let need = Memory.activeMemory + bytes + (16 << 30)
            return strict ? need < cap : need <= cap
        }
        if room() { return true }
        let held = Qwen4ExpHCPrefillNax.residentUpBytes
        guard held > 0, Memory.activeMemory - held + bytes + (16 << 30) < cap else { return false }
        Qwen4ExpHCPrefillNax.releaseResidentUp()
        log("released \(held >> 20) MiB of resident HC up copies to fit \(bytes >> 20) MiB")
        return room()
    }

    private static func log(_ line: String) {
        FileHandle.standardError.write(Data("[qwen4-layer0-table] \(line)\n".utf8))
    }

    /// The live layer-0 launches of one window: (fused projection rows, injection).
    private static func live(
        _ model: Qwen4ExpTextModelInner, _ layer: Qwen4ExpDecoderLayer, _ gdn: Qwen35GatedDeltaNet,
        _ ids: MLXArray
    ) -> (MLXArray, MLXArray) {
        let hidden = model.embedAndTile(ids)
        let (mixed, _, inject) = layer.attnHyperConnection(Qwen4ExpActivation.keep(hidden))
        let p = gdn.projectInputs(mixed, B: 1, S: ids.dim(1))
        return (fused(p), inject)
    }

    private static func fused(_ p: Qwen35GatedDeltaNet.PairedProjection) -> MLXArray {
        let n = p.qkv.dim(1)
        return concatenated([p.qkv, p.z.reshaped(1, n, -1), p.b, p.a], axis: -1)
    }

    private static func same(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        a.shape == b.shape && a.dtype == b.dtype
            ? all(a.view(dtype: .uint16) .== b.view(dtype: .uint16)) : MLXArray(false)
    }

    /// Builds, checks and installs the table. `scope` runs a body under the
    /// window scopes serving sets for those token ids.
    static func prepare(
        _ model: Qwen4ExpTextModelInner, vocabulary: Int,
        scope: (MLXArray, () -> Void) -> Void
    ) {
        lock.withLock {
            installed = nil
            prompt = nil
            noted.removeAll()
            next = 0
        }
        guard enabled, let layer = model.layers.first, layer.isLinear, !layer.hasPLE,
            layer.ple == nil, let gdn = layer.linearAttn, gdn.hasFusedInputProjection,
            vocabulary >= 4, Device.defaultDevice().deviceType == .gpu
        else { return }
        let started = DispatchTime.now().uptimeNanoseconds
        let hc = layer.attnHyperConnection.hcCount
        let n = gdn.convDim + gdn.valueDim + 2 * gdn.numVHeads
        let bytes = vocabulary * (n + hc) * 2
        let ram = Int(ProcessInfo.processInfo.physicalMemory)
        guard forced || fits(bytes, strict: false) else {
            log(
                "skipped: \(bytes >> 20) MiB does not fit (active \(Memory.activeMemory >> 20) MiB, "
                    + "limit \(Memory.memoryLimit >> 20) MiB, RAM \(ram >> 20) MiB)")
            return
        }
        let previousCacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 0
        Memory.clearCache()
        defer {
            Memory.clearCache()
            Memory.cacheLimit = previousCacheLimit
        }
        // A failed allocation or evaluation turns the table off; it never ends the process.
        do {
            try withError { fault in
                // Build: 4-row windows; a tail of 1–3 ids takes the last full window.
                let peakBefore = Memory.peakMemory
                let projection = MLXArray.zeros([vocabulary, n], dtype: .bfloat16)
                let injection = MLXArray.zeros([vocabulary, hc], dtype: .bfloat16)
                eval(projection, injection)
                try fault.check()
                func build(_ starts: [Int]) throws {
                    var rowsP: [MLXArray] = []
                    var rowsI: [MLXArray] = []
                    for first in starts {
                        let ids = MLXArray((first ..< first + 4).map { Int32($0) }).reshaped(1, 4)
                        try fault.check()
                        scope(ids) {
                            let (p, i) = live(model, layer, gdn, ids)
                            rowsP.append(p[0])
                            rowsI.append(i[0])
                        }
                    }
                    let lo = starts[0]
                    let hi = starts[starts.count - 1] + 4
                    projection[lo ..< hi] = concatenated(rowsP, axis: 0)
                    injection[lo ..< hi] = concatenated(rowsI, axis: 0)
                    eval(projection, injection)
                    try fault.check()
                }
                let aligned = vocabulary - vocabulary % 4
                for start in stride(from: 0, to: aligned, by: 1024) {
                    try build(Array(stride(from: start, to: min(start + 1024, aligned), by: 4)))
                }
                if aligned < vocabulary { try build([vocabulary - 4]) }
                let buildPeak = Memory.peakMemory - peakBefore
                let buildMs = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e6
                let skipMixer: Bool = {
                    guard gdn.qkNormalization == .qwen4L2, Qwen4ExpGDNStackedVerify.isEnabled(),
                        Qwen4ExpGDNFusedStep.isVerifyEnabled, Qwen4ExpFusions.isEnabled,
                        case .sigmoid = gdn.norm.gateActivation, gdn.conv1d.bias == nil,
                        !(gdn.inProjQKV is HadamardQuantizedLinear)
                    else { return false }
                    return true
                }()
                let hiddenDim = layer.attnHyperConnection.hiddenSize
                let table = Qwen4ExpLayerZeroTable(
                    layer: layer, gdn: gdn, projection: projection, injection: injection,
                    widths: [], pairs: false, canSkipMixer: skipMixer, hiddenSize: hiddenDim)

                // Check each window shape serving uses against its own live launches.
                var generator = SplitMix(seed: 0x4C30_5442)
                func sample(_ count: Int, _ width: Int) -> [[Int32]] {
                    if checkAll {
                        return stride(from: 0, to: vocabulary, by: width).map { s in
                            let s0 = min(s, vocabulary - width)
                            return (s0 ..< s0 + width).map { Int32($0) }
                        }
                    }
                    var out: [[Int32]] = [
                        (0 ..< width).map { Int32($0) },
                        (vocabulary - width ..< vocabulary).map { Int32($0) },
                    ]
                    for _ in 0 ..< count {
                        out.append((0 ..< width).map { _ in Int32(generator.next() % UInt64(vocabulary)) })
                    }
                    return out
                }
                func checkWindows(_ width: Int, _ count: Int) throws -> (Int, Int) {
                    var checked = 0
                    var failed = 0
                    var pending: [MLXArray] = []
                    func flush() throws {
                        guard !pending.isEmpty else { return }
                        eval(pending)
                        try fault.check()
                        for ok in pending {
                            checked += 1
                            if !ok.item(Bool.self) { failed += 1 }
                        }
                        pending.removeAll()
                    }
                    for window in sample(count, width) {
                        let ids = MLXArray(window).reshaped(1, width)
                        try fault.check()
                        scope(ids) {
                            let (p, i) = live(model, layer, gdn, ids)
                            let t = table.rows(ids)
                            pending.append(logicalAnd(same(p, fused(t.projection)), same(i, t.inject)))
                        }
                        if pending.count >= 64 { try flush() }
                    }
                    try flush()
                    return (checked, failed)
                }
                var widths = Set<Int>()
                var report: [String] = []
                let wide = CBv2CopiedWide.widths
                for width in [1, 2, 3, 4] + wide {
                    let (checked, failed) = try checkWindows(width, width > 8 ? 16 : 64)
                    report.append("w\(width) \(checked - failed)/\(checked)")
                    if checked > 0, failed == 0 { widths.insert(width) }
                }
                // The pair lead's layer 0: both windows' mixers and one input projection.
                var pairChecked = 0
                var pairFailed = 0
                if widths.contains(4) {
                    var pending: [MLXArray] = []
                    let windows = sample(checkAll ? 0 : 32, 4)
                    for k in stride(from: 0, to: windows.count - 1, by: 2) {
                        let a = MLXArray(windows[k]).reshaped(1, 4)
                        let b = MLXArray(windows[k + 1]).reshaped(1, 4)
                        try fault.check()
                        var ok: MLXArray?
                        scope(a) {
                            guard
                                let live = layer.pairedHiddenInput(
                                    .hidden(model.embedAndTile(a)), .hidden(model.embedAndTile(b)),
                                    pleHidden: nil),
                                let pa = live.0.projection, let pb = live.1.projection,
                                let both = live.0.both
                            else { return }
                            let t = table.rows(concatenated([a, b], axis: 1))
                            ok = [
                                same(fused(both), fused(t.projection)),
                                same(fused(pa), fused(table.rows(a).projection)),
                                same(fused(pb), fused(table.rows(b).projection)),
                                same(live.0.mixer.2, t.inject[0..., 0 ..< 4, 0...]),
                                same(live.1.mixer.2, t.inject[0..., 4 ..< 8, 0...]),
                            ].reduce(MLXArray(true)) { logicalAnd($0, $1) }
                        }
                        guard let ok else {
                            pairChecked += 1
                            pairFailed += 1
                            break
                        }
                        pending.append(ok)
                        if pending.count >= 64 {
                            eval(pending)
                            try fault.check()
                            for v in pending where !v.item(Bool.self) { pairFailed += 1 }
                            pairChecked += pending.count
                            pending.removeAll()
                        }
                    }
                    if !pending.isEmpty {
                        eval(pending)
                        try fault.check()
                        for v in pending where !v.item(Bool.self) { pairFailed += 1 }
                        pairChecked += pending.count
                    }
                }
                let pairs = pairChecked > 0 && pairFailed == 0
                report.append("pair \(pairChecked - pairFailed)/\(pairChecked)")
                let ms = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e6
                guard !widths.isEmpty else {
                    log("load-time self-check failed (\(report.joined(separator: ", "))): off")
                    return
                }
                try fault.check()
                let final = Qwen4ExpLayerZeroTable(
                    layer: layer, gdn: gdn, projection: projection, injection: injection,
                    widths: widths, pairs: pairs, canSkipMixer: skipMixer, hiddenSize: hiddenDim)
                let rows = makePrompt(
                    model, layer: layer, gdn: gdn, vocabulary: vocabulary, n: n, hc: hc)
                lock.withLock {
                    installed = final
                    prompt = rows
                }
                if rows != nil { log("prompt 512 verified, \(bytes >> 20) MiB") }
                log(
                    String(
                        format: "%d ids, %d MiB (build peak +%d MiB), built in %.0f ms, ready in %.0f ms; load-time self-check: %@; serving widths %@%@",
                        vocabulary, bytes >> 20, buildPeak >> 20, buildMs, ms, report.joined(separator: ", "),
                        widths.sorted().map(String.init).joined(separator: ","), pairs ? " + pair" : ""))
            }
        } catch {
            log("build failed (\(error)): off")
        }
    }

    private struct SplitMix {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }
}
