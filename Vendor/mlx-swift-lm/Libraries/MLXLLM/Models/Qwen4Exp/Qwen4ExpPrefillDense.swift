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
    private static let kinds: Set<String> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"] ?? "gdn_in,qsa_q"
        let names = raw.lowercased().split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        return names.isEmpty ? Set(Kind.allCases.map(\.name)) : Set(names)
    }()

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table: [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)] = [:]
    /// Capture state for the load-time bank discovery: only the thread that
    /// called `prepare` sees `capturing`; every other thread (concurrent
    /// inference) takes the ordinary hook path.
    private static let captureLock = NSLock()
    nonisolated(unsafe) private static var captureOwner: pthread_t?
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> (kind: Kind, bank: QuantizedLinear)? {
        lock.withLock { table[ObjectIdentifier(bank)] }
    }

    private static func isCapturing() -> Bool {
        captureLock.withLock {
            guard let owner = captureOwner else { return false }
            return pthread_equal(owner, pthread_self()) != 0
        }
    }

    // MARK: Hooks (called only when `active`)

    /// First statement of `Qwen4ExpAffineQMM.apply`. The DeltaNet
    /// out-projection of a part is MLX's split-K product there (other bits), so
    /// only its whole window is served here and the parts in `applyGDNOut`.
    static func apply(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        if isCapturing() {
            captureLock.withLock { captured.append(linear) }
            return nil
        }
        guard x.dtype == .bfloat16, x.ndim == 2 || (x.ndim == 3 && x.dim(0) == 1),
            x.dim(-2) >= 64, let e = entry(for: linear), x.dim(-1) == e.kind.k
        else { return nil }
        let rows = x.dim(-2)
        guard rows == 512 || (e.kind == .gdnIn && parts.contains(rows)) else { return nil }
        guard let y = run(e.kind, e.bank, x.reshaped([rows, e.kind.k])) else { return nil }
        return y.reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, parts.contains(x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`; nil if the launch returned no output
    /// (the caller then keeps today's path instead of indexing an empty array).
    private static func run(_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray) -> MLXArray? {
        let rows = x.dim(0)
        return (try? withError { error -> MLXArray? in
            let out = kernel(
                [x, bank.weight, bank.scales, bank.biases!],
                template: [
                    ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
                ],
                grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
                threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
                outputDTypes: [x.dtype])
            try error.check()
            return out.count == 1 ? out[0] : nil
        }) ?? nil
    }

    // MARK: Load

    static func prepare(gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention]) {
        guard active else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        // The fused in-projection is private to its layer: a call of
        // `projectInputs` passes it through `apply`. Nothing is evaluated.
        var jobs = [(Kind, Linear)]()
        for layer in gdn {
            captureLock.withLock {
                captureOwner = pthread_self()
                captured = []
            }
            _ = layer.projectInputs(
                MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
            let got = captureLock.withLock { () -> [Linear] in
                captureOwner = nil
                let g = captured
                captured = []
                return g
            }
            if got.count == 1 { jobs.append((.gdnIn, got[0])) }
        }
        jobs += gdn.map { (.gdnOut, $0.outProj) }
        jobs += attention.map { (.qsaQ, $0.qProj) }
        jobs += attention.map { (.qsaO, $0.oProj) }

        var next = [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        for (kind, linear) in jobs where kinds.contains(kind.name) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { continue }
            if verify(kind, linear, q) {
                next[ObjectIdentifier(linear)] = (kind, q)
                same[kind, default: 0] += 1
            } else {
                different[kind, default: 0] += 1
            }
        }
        lock.withLock { table = next }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let list = Kind.allCases.map { kind -> String in
            let bad = different[kind] ?? 0
            return "\(kind.name) \(same[kind] ?? 0) of \(jobs.filter { $0.0 == kind }.count)"
                + (bad > 0 ? " (\(bad) DIFFERENT, stock)" : "")
        }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-prefill-dense] band \(band): "
                    + "bit-identical and served: " + list.joined(separator: ", ")
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(_ kind: Kind, _ linear: Linear, _ q: QuantizedLinear) -> Bool {
        (try? withError { error -> Bool in
            var want = [MLXArray]()
            var got = [MLXArray]()
            let h = 256
            for seed in 0 ..< 2 {
                let flat = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8300 + seed)))
                    * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                let xb = flat.reshaped([1, 512, kind.k])
                // Today's path without the hook: the same call `Qwen4ExpAffineQMM.apply`
                // makes when `apply` returns nil. Never route the reference through the
                // candidate (a second preparation would otherwise compare it with itself).
                let stockRaw: MLXArray = Qwen4ExpAffineQMM.tryMatmul(xb, linear)
                    ?? Qwen4ExpActivation.keep(linear(xb))
                let stock = stockRaw.reshaped([512, kind.n])
                guard let r0 = run(kind, q, flat),
                    let ra = run(kind, q, flat[..<h]), let rb = run(kind, q, flat[h...])
                else { return false }
                want += [stock, stock]
                got += [r0, concatenated([ra, rb], axis: 0)]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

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
        Qwen4ExpPrefillDense.prepare(
            gdn: model.layers.compactMap(\.linearAttn),
            attention: model.layers.compactMap(\.selfAttn))
    }
}
