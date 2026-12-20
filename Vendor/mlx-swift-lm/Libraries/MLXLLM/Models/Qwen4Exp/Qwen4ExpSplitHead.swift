// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Greedy tokens of two adjacent four-row verify windows from a head that is
/// screened in a rotated basis.
///
/// The rotation is the eigenbasis of the last sparse block's expert outputs,
/// taken from its `down_proj` weights, so most of a hidden state's norm falls
/// in the first columns. Those 1,024 columns are stored as fp4, the other
/// 1,024 in two bits: 197 MB a scan instead of 259 MB.
///
/// 1. `scan`: one matmul per format and an upper limit for every row.
/// 2. `list`: the rows whose limit reaches the exact score of a seed.
/// 3. `refine`: two more bits for a listed row, and its exact six-bit score if
///    its limit still reaches the seed.
///
/// The limits hold for any input and any stored rotation that passes the load
/// check of its singular values. A row's bound adds, per 256 columns, the norm
/// of what the codes leave out times the norm of the input there, and the
/// measured norm of what the stored rotation itself leaves out. The basis only
/// decides how many rows are listed. A non-finite input, or one whose squares
/// underflow, lists every row.
/// `DARKBLOOM_QWEN4_PLANE_HEAD_SPLIT=0` turns it off. `=race` also times it at
/// load against the paired head, on probes whose noise has no preferred
/// direction, so that race undercounts what the rotation removes on text.
struct Qwen4ExpSplitHead {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    private let limit: Int
    private let rotation: MLXArray
    private let mean: MLXArray
    private let bank: [MLXArray]  // w4, w2, r2, sc, bounds, rs
    private let rotate: Launch
    private let terms: Launch
    private var scan: Launch
    private var seeds: Launch
    private var scanBlocks: Int
    private let scan64: Launch
    private let seeds64: Launch
    private let blocks64: Int
    private let list: Launch
    private let refine: Launch
    private let merge: Launch

    /// Single-window (`W=1..4`) route reusing the resident rotated PCA bank (`0` extra weight RAM).
    struct SingleRoute {
        let rows: Int
        let rotate: Launch
        let terms: Launch
        let scan: Launch
        let seeds: Launch
        let list: Launch
        let refine: Launch
        let merge: Launch
        let rotation: MLXArray
        let mean: MLXArray
        let bank: [MLXArray]

        /// `[tokens, flags, state]`, matching `Qwen4ExpPlaneHead.Route.run`.
        func run(_ xIn: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray) -> [MLXArray] {
            guard sources.count == 3, let y = rotate([xIn, rotation]).first,
                case let x = terms([xIn, y, mean]), x.count == 3,
                case let scanned = scan([x[1], x[2], bank[0], bank[1], bank[3], bank[4]]),
                scanned.count == 2,
                let bar = seeds([x[0], scanned[1], seedTokens] + sources).first,
                let listOut = list([scanned[0], bar]).first,
                let state = refine(
                    [x[0], x[1], x[2], scanned[0], bar, listOut, bank[2], bank[5]] + sources).first
            else { return [] }
            let out = merge([state])
            return out.count == 2 ? out + [state] : []
        }
    }

    func makeSingleRoute(rows: Int) -> SingleRoute? {
        guard (1 ... 4).contains(rows) else { return nil }
        let k4 = Self.fp4Columns, k2 = 2048 - Self.fp4Columns
        let blocks32 = (limit + 31) / 32
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("LIMIT", limit), ("N_ROWS", Self.n),
            ("K4", k4), ("K2", k2), ("ROWS", rows),
        ]
        return SingleRoute(
            rows: rows,
            rotate: Self.rotateSingleKernel.prepare(
                template: [("T", DType.bfloat16), ("ROWS", rows)],
                grid: (2048 * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.float32]),
            terms: Self.termsSingleKernel.prepare(
                template: shape, grid: (256, 8, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 8, 288], [8, 2048], [8, 24]],
                outputDTypes: [.float32, .float16, .float32]),
            scan: scan,
            seeds: Self.seedKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit),
                    ("PART_COUNT", scanBlocks),
                ],
                grid: (1024, 1, rows), threadGroup: (1024, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32]),
            list: Self.listSingleKernel.prepare(
                template: [("LIMIT", limit), ("ROWS", rows)],
                grid: (blocks32 * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[Self.n + 1]], outputDTypes: [.uint32], initValue: 0),
            refine: Self.refineSingleKernel.prepare(
                template: shape + [("WORKERS", Self.workers)],
                grid: (Self.workers * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
            merge: Qwen4ExpPlaneHead.mergeKernel.prepare(
                template: [("TC", rows)], grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]),
            rotation: rotation, mean: mean, bank: bank)
    }

    private func runWithScan(
        _ a: MLXArray, _ b: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray,
        useScan64: Bool
    ) -> [MLXArray] {
        guard sources.count == 3, let y = rotate([a, b, rotation]).first,
            case let x = terms([a, b, y, mean]), x.count == 3,
            case let scanned = (useScan64 ? scan64 : scan)([x[1], x[2], bank[0], bank[1], bank[3], bank[4]]),
            scanned.count == 2,
            let bar = (useScan64 ? seeds64 : seeds)([x[0], scanned[1], seedTokens] + sources).first,
            let rows = list([scanned[0], bar]).first,
            let state = refine(
                [x[0], x[1], x[2], scanned[0], bar, rows, bank[2], bank[5]] + sources).first
        else { return [] }
        let out = merge([state])
        return out.count == 4 ? out + [state] : []
    }

    /// `[tokensA, flagsA, tokensB, flagsB, state]`, or empty on error.
    /// `seedTokens`: `[8]` int32, ignored where below 0 or not below the limit.
    func run(
        _ a: MLXArray, _ b: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray
    ) -> [MLXArray] {
        runWithScan(a, b, sources, seedTokens: seedTokens, useScan64: false)
    }

    // MARK: - Load

    private static let mode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_SPLIT"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let enabled = !["0", "false", "off", "no"].contains(mode)
    private static let scan64Mode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SPLIT_HEAD_N64"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    private static let scan64Enabled = !["0", "false", "off", "no"].contains(scan64Mode)
    static let singleEnabled: Bool = {
        let r = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SPLIT_HEAD_SINGLE"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(r)
    }()

    private static let n = Qwen4ExpPlaneHead.n
    private static let fp4Columns = 1_024
    private static let workers = 2_048
    private static let chunk = 15_520

    /// `[2048, 2048]` float16, strongest direction first. Read from weights only:
    /// `D (sum_e E_e E_e^T) D`, `E_e` the experts' output projections and `D`
    /// the RMS gain of the final hyper-connection norm.
    static func basis(experts: MLXArray, scales: MLXArray, biases: MLXArray, norm: MLXArray) -> MLXArray? {
        guard experts.shape == [256, 2048, 64], scales.shape == [256, 2048, 8],
            biases.shape == scales.shape, norm.size == 8192
        else { return nil }
        return try? withError { error in
            var gram = MLXArray.zeros([2048, 2048], dtype: .float32)
            for first in stride(from: 0, to: 256, by: 32) {
                let part = first ..< first + 32
                let e = dequantized(
                    experts[part], scales: scales[part], biases: biases[part], groupSize: 64, bits: 4
                ).asType(.float32).transposed(1, 0, 2).reshaped([2048, -1])
                gram = gram + matmul(e, e.transposed())
                eval(gram)
            }
            let gain = 1 + norm.asType(.float32).reshaped([4, 2048])
            let d = sqrt((gain * gain).mean(axis: 0))
            gram = gram * d.expandedDimensions(axis: 0) * d.expandedDimensions(axis: 1)
            gram = gram / gram.max()
            let vectors = eigh(gram, stream: .cpu).1
            let order = MLXArray((0 ..< 2048).map { Int32(2047 - $0) })
            let rotation = contiguous(take(vectors, order, axis: 1).transposed().asType(.float16))
            let finite = all(isFinite(rotation))
            eval(rotation, finite)
            try error.check()
            return finite.item(Bool.self) ? rotation : nil
        }
    }

    /// The packed head, or nil unless its tokens and flags equal the full head's
    /// on every probe (and, with `=race`, it beats `current` at load).
    static func prepare(
        sources: [MLXArray], basis: MLXArray, limit: Int, probes: [MLXArray],
        full: @escaping (MLXArray) -> MLXArray,
        current: @escaping (MLXArray, MLXArray) -> [MLXArray]
    ) -> Qwen4ExpSplitHead? {
        guard enabled, sources.count == 3, Qwen4ExpPlaneHead.seedV3WideSource != nil else {
            return nil
        }
        let start = DispatchTime.now().uptimeNanoseconds
        var verdict = "unavailable"
        let built: Qwen4ExpSplitHead? = try? withError { error -> Qwen4ExpSplitHead? in
            guard var head = Self(sources: sources, rotation: basis, limit: limit) else { return nil }
            try error.check()
            let none = MLXArray([Int32](repeating: -1, count: 8))
            var pairs = [(MLXArray, MLXArray)]()
            var refList = [(tokens: MLXArray, nonFinite: MLXArray)]()
            for (i, x) in probes.enumerated() {
                let a = contiguous(x[0..., 0 ..< 4, 0...])
                let b = contiguous(x[0..., 4 ..< 8, 0...])
                guard let want = CBv2ParallelArgMax.pick(
                    full(x).reshaped([8, n]), validVocab: limit)
                else { return nil }
                refList.append(want)
                let other = MLXArray((0 ..< 8).map { Int32($0 == 7 ? n - 1 : (i * 131 + $0 * 997) % limit) })
                var checks = [MLXArray]()
                for hint in i % 8 == 0 ? [none, want.tokens.asType(.int32), other] : [none] {
                    let got = head.run(a, b, sources, seedTokens: hint)
                    guard got.count == 5 else { return nil }
                    let tokens = concatenated([got[0], got[2]]), flags = concatenated([got[1], got[3]])
                    checks += [
                        all(flags .== want.nonFinite),
                        all((tokens .== want.tokens) .|| (want.nonFinite .!= 0)),
                    ]
                }
                eval(checks)
                try error.check()
                guard checks.allSatisfy({ $0.item(Bool.self) }) else {
                    verdict = "probe MISMATCH"
                    return nil
                }
                if pairs.count < 3 { pairs.append((a, b)) }
            }
            var n64Tag = "n32"
            if scan64Enabled {
                var n64Ok = true
                for (i, x) in probes.enumerated() where n64Ok {
                    let a = contiguous(x[0..., 0 ..< 4, 0...])
                    let b = contiguous(x[0..., 4 ..< 8, 0...])
                    let want = refList[i]
                    let got = head.runWithScan(a, b, sources, seedTokens: none, useScan64: true)
                    guard got.count == 5 else { n64Ok = false; break }
                    let tokens = concatenated([got[0], got[2]]), flags = concatenated([got[1], got[3]])
                    let checks = [
                        all(flags .== want.nonFinite),
                        all((tokens .== want.tokens) .|| (want.nonFinite .!= 0)),
                    ]
                    eval(checks)
                    try error.check()
                    if !checks.allSatisfy({ $0.item(Bool.self) }) { n64Ok = false }
                }
                if n64Ok {
                    let use64 = try scan64Mode == "force" || Qwen4ExpKernelChoice.preferAlternative(
                        "plane head split n64 vs n32", outputs: 4, trials: 16, cutoff: 0.985
                    ) { alt, i in
                        let (a, b) = pairs[i % 3]
                        return Array(head.runWithScan(a, b, sources, seedTokens: none, useScan64: alt).prefix(4))
                    }
                    try error.check()
                    if use64 {
                        head.scan = head.scan64
                        head.seeds = head.seeds64
                        head.scanBlocks = head.blocks64
                        n64Tag = "n64"
                    }
                }
            }
            let faster = try mode != "race" || Qwen4ExpKernelChoice.preferAlternative(
                "plane head split vs pair8", outputs: 4
            ) { alternative, i in
                let (a, b) = pairs[i % 3]
                return Array(
                    (alternative ? head.run(a, b, sources, seedTokens: none) : current(a, b)).prefix(4))
            }
            try error.check()
            verdict = "\(probes.count)/\(probes.count) probes ok (\(n64Tag)), selected=\(faster ? "yes" : "no")"
            return faster ? head : nil
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data("[qwen4-plane-head-split] \(verdict), \(String(format: "%.0f", ms)) ms\n".utf8))
        return built
    }

    private init?(sources: [MLXArray], rotation: MLXArray, limit: Int) {
        let k4 = Self.fp4Columns, k2 = 2048 - Self.fp4Columns
        let rot = rotation.asType(.float32)
        // A row's fixed allowance is scaled by the rotated input's block norms, so the
        // stored rotation must not shrink any input by more than the allowance's 2^-5.
        // `|R R^T - I|` in the row-sum norm bounds how far its singular values are from 1.
        let defect = abs(matmul(rot, rot.transposed()) - MLXArray.eye(2048, dtype: .float32))
            .sum(axis: 1).max()
        eval(defect)
        guard defect.item(Float.self) <= 0x1p-5 else { return nil }
        func rows(_ first: Int) -> MLXArray {
            let part = first ..< min(first + Self.chunk, Self.n)
            // In float32: the kernel computes in the type of its scales, and bf16
            // rows would differ from the exact score's by more than the bounds allow.
            return dequantized(
                sources[0][part], scales: sources[1][part].asType(.float32),
                biases: sources[2][part].asType(.float32), groupSize: 64, bits: 6)
        }
        let starts = Array(stride(from: 0, to: Self.n, by: Self.chunk))
        var total = MLXArray.zeros([2048], dtype: .float32)
        for first in starts {
            let part = rows(first)
            total = total + part[0 ..< min(part.dim(0), max(limit - first, 0))].sum(axis: 0)
            eval(total)
        }
        let mean = total / Float(limit)
        let meanNorm = sqrt((mean * mean).sum())
        var parts = [[MLXArray]]()
        for first in starts {
            let w = rows(first) - mean
            let turned = matmul(w, rot.transposed())
            let lost = w - matmul(turned, rot)
            let part = first ..< first + w.dim(0)
            let reach = 63 * abs(sources[1][part].asType(.float32)) + abs(sources[2][part].asType(.float32))
            // What every bound of a row adds: the part of the row the stored rotation
            // misses, the rounding of the rotated input and of the exact score, the mean's dot.
            let extra =
                (sqrt((lost * lost).sum(axis: 1)) + sqrt(64 * (reach * reach).sum(axis: 1)) * 0x1p-12
                    + meanNorm * 0x1p-16) * (1 + 0x1p-5)
            let packed = Self.packKernel(
                [turned, extra], template: [("K4", k4), ("K2", k2)],
                grid: (32, 8, w.dim(0)), threadGroup: (32, 8, 1),
                outputShapes: [
                    [w.dim(0), k4 / 2], [w.dim(0), k2 / 4], [w.dim(0), k2 / 4], [w.dim(0), 2],
                    [w.dim(0), 8], [w.dim(0), k2 / 128],
                ],
                outputDTypes: [.uint8, .uint8, .uint8, .float16, .float16, .float16])
            guard packed.count == 6 else { return nil }
            eval(packed)
            parts.append(packed)
        }
        self.limit = limit
        self.bank = (0 ..< 6).map { i in contiguous(concatenated(parts.map { $0[i] })) }
        self.rotation = rotation
        self.mean = contiguous(mean)
        eval(bank + [self.mean])

        let blocks = (limit + 31) / 32
        let b64 = (limit + 63) / 64
        self.scanBlocks = blocks
        self.blocks64 = b64
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("LIMIT", limit), ("N_ROWS", Self.n), ("K4", k4), ("K2", k2),
        ]
        rotate = Self.rotateKernel.prepare(
            template: [("T", DType.bfloat16)], grid: (2048 * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[8, 2048]], outputDTypes: [.float32])
        terms = Self.termsKernel.prepare(
            template: shape, grid: (256, 8, 1), threadGroup: (256, 1, 1),
            outputShapes: [[8, 8, 288], [8, 2048], [8, 24]], outputDTypes: [.float32, .float16, .float32])
        scan = Self.scanKernel.prepare(
            template: shape, grid: (64, 1, blocks), threadGroup: (64, 1, 1),
            outputShapes: [[Self.n, 8], [blocks, 8]], outputDTypes: [.uint16, .uint32])
        seeds = Self.seedKernel.prepare(
            template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("PART_COUNT", blocks)],
            grid: (1024, 1, 8), threadGroup: (1024, 1, 1), outputShapes: [[8]], outputDTypes: [.uint32])
        scan64 = Self.scan64Kernel.prepare(
            template: shape, grid: (128, 1, b64), threadGroup: (128, 1, 1),
            outputShapes: [[Self.n, 8], [b64, 8]], outputDTypes: [.uint16, .uint32])
        seeds64 = Self.seedKernel.prepare(
            template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("PART_COUNT", b64)],
            grid: (1024, 1, 8), threadGroup: (1024, 1, 1), outputShapes: [[8]], outputDTypes: [.uint32])
        list = Self.listKernel.prepare(
            template: [("LIMIT", limit)], grid: (blocks * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[Self.n + 1]], outputDTypes: [.uint32], initValue: 0)
        refine = Self.refineKernel.prepare(
            template: shape + [("WORKERS", Self.workers)],
            grid: (Self.workers * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[41]], outputDTypes: [.uint32], initValue: 0)
        merge = Qwen4ExpPlaneHead.mergePair8Kernel.prepare(
            grid: (8, 1, 1), threadGroup: (8, 1, 1),
            outputShapes: [[4], [4], [4], [4]], outputDTypes: [.int32, .int32, .int32, .int32])
    }

    // MARK: - Kernels

    private static let rotateKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_rotate", inputNames: ["a", "b", "rot"], outputNames: ["y"],
        source: rotateSource, header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true)
    private static let termsKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_terms", inputNames: ["a", "b", "y", "mean"],
        outputNames: ["terms", "scan_x", "meta"],
        source: termsSource, header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true)
    private static let scanKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_scan", inputNames: ["scan_x", "meta", "w4", "w2", "sc", "bounds"],
        outputNames: ["limits", "part_best"],
        source: scanSource, header: Qwen4ExpPlaneHead.headerPair8NAX, ensureRowContiguous: true)
    private static let scan64Kernel = MLXFast.metalKernel(
        name: "qwen4_split_head_scan64", inputNames: ["scan_x", "meta", "w4", "w2", "sc", "bounds"],
        outputNames: ["limits", "part_best"],
        source: scan64Source, header: Qwen4ExpPlaneHead.headerPair8NAX, ensureRowContiguous: true)
    private static let rotateSingleKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_rotate_single", inputNames: ["x", "rot"], outputNames: ["y"],
        source: rotateSingleSource, header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true)
    private static let termsSingleKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_terms_single", inputNames: ["x", "y", "mean"],
        outputNames: ["terms", "scan_x", "meta"],
        source: termsSingleSource, header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true)
    private static let listSingleKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_list_single", inputNames: ["limits", "seeds"], outputNames: ["list"],
        source: listSingleSource, ensureRowContiguous: true, atomicOutputs: true)
    private static let refineSingleKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_refine_single",
        inputNames: [
            "terms", "scan_x", "meta", "limits", "seeds", "list", "r2", "rs", "w", "scales", "biases",
        ],
        outputNames: ["state"],
        source: refineSingleSource, header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true,
        atomicOutputs: true)
    private static let seedKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_seed",
        inputNames: ["terms", "part_best", "seed_tokens", "w", "scales", "biases"], outputNames: ["seeds"],
        source: Qwen4ExpPlaneHead.seedV3WideSource ?? "", header: Qwen4ExpPlaneHead.headerV3,
        ensureRowContiguous: true)
    private static let listKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_list", inputNames: ["limits", "seeds"], outputNames: ["list"],
        source: listSource, ensureRowContiguous: true, atomicOutputs: true)
    private static let refineKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_refine",
        inputNames: [
            "terms", "scan_x", "meta", "limits", "seeds", "list", "r2", "rs", "w", "scales", "biases",
        ],
        outputNames: ["state"],
        source: refineSource, header: Qwen4ExpPlaneHead.headerV3, ensureRowContiguous: true,
        atomicOutputs: true)
    private static let packKernel = MLXFast.metalKernel(
        name: "qwen4_split_head_pack", inputNames: ["wr", "extra"],
        outputNames: ["w4", "w2", "r2", "sc", "bounds", "rs"],
        source: packSource, header: Qwen4ExpPlaneHead.headerV3 + "\n" + packHelpers, ensureRowContiguous: true)

    /// One row of the rotation times the eight inputs.
    private static let rotateSource = """
        const uint row = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup;
        float sums[8] = {};
        for (uint k = 0; k < 8; ++k) {
          const uint at = k * 256u + lane * 8u;
          const device half4* q = (const device half4*)(rot + row * 2048u + at);
          const float4 q0 = float4(q[0]), q1 = float4(q[1]);
          for (uint t = 0; t < 8; ++t) {
            const device T* v = (t < 4u ? a : b) + (t & 3u) * 2048u + at;
            sums[t] += dot(q0, float4(v[0], v[1], v[2], v[3])) + dot(q1, float4(v[4], v[5], v[6], v[7]));
          }
        }
        for (uint t = 0; t < 8; ++t) {
          const float v = simd_sum(sums[t]);
          if (lane == 0u) y[t * 2048u + row] = v;
        }
        """

    /// The exact score's terms, the rotated input over its norm, and per input
    /// 8 block norms, the norm, the mean's dot and 1.5 times the two-bit columns' sum.
    private static let termsSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup, block = simdgroup_index_in_threadgroup;
        threadgroup float parts[8], extra[8], tops[8], inverse[1];
        const uint at = (t * 8u + block) * 256u + lane * 8u;
        const device T* v = (t < 4u ? a : b) + ((t & 3u) * 8u + block) * 256u + lane * 8u;
        device float* p = terms + (t * 8u + block) * 288u;
        device float* mt = meta + t * 24u;
        const float4 va = float4(v[0], v[1], v[2], v[3]), vb = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2u * lane] = va;
        ((device float4*)p)[2u * lane + 1u] = vb;
        p[256u + lane] = plane_lane_sum(v);
        const device float4* m = (const device float4*)(mean + block * 256u + lane * 8u);
        const float part = simd_sum(dot(va, va) + dot(vb, vb));
        const float mid = simd_sum(dot(va, m[0]) + dot(vb, m[1]));
        const float4 big = metal::max(metal::abs(va), metal::abs(vb));
        const float top = simd_max(metal::max(metal::max(big.x, big.y), metal::max(big.z, big.w)));
        if (lane == 0u) { parts[block] = part; extra[block] = mid; tops[block] = top; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float total = 0.0f, dotted = 0.0f, peak = 0.0f;
          for (uint k = 0; k < 8; ++k) {
            total += parts[k];
            dotted += extra[k];
            peak = metal::max(peak, tops[k]);
          }
          const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
          // A non-zero input whose squares underflow has no usable norm: every row is scored.
          const bool ok = isfinite(norm) && norm < 1.0e15f && (total >= 0x1p-80f || peak == 0.0f);
          const float safe = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
          inverse[0] = ok && total > 0.0f ? 1.0f / safe : 0.0f;
          mt[8] = safe;
          mt[9] = ok ? dotted * inverse[0] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device float4* r = (const device float4*)(y + at);
        const float4 ra = r[0] * inverse[0], rb = r[1] * inverse[0];
        const half4 ha = half4(ra), hb = half4(rb);
        ((device half4*)(scan_x + at))[0] = ha;
        ((device half4*)(scan_x + at))[1] = hb;
        const float size = simd_sum(dot(ra, ra) + dot(rb, rb));
        const float sum = simd_sum(dot(float4(ha), 1.0f) + dot(float4(hb), 1.0f));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
          const bool ok = inverse[0] > 0.0f || parts[block] == 0.0f;
          // The 2^-10 also covers the scan input's halves that round as subnormals.
          mt[block] = ok ? metal::sqrt(metal::max(size, 0.0f)) * (1.0f + 0x1p-10f) + 0x1p-10f : 1.0f;
          extra[block] = block >= uint(K4 / 256) ? sum : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float total = 0.0f;
          for (uint k = 0; k < 8; ++k) total += extra[k];
          mt[16] = 1.5f * total;
        }
        """

    private static let scanSource = """
        const uint tg = threadgroup_position_in_grid.z, tid = thread_position_in_threadgroup.x;
        const uint row0 = tg * 32u;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> X(
            const_cast<device half*>(scan_x), dextents<int32_t, 2>(2048, 8));
        typedef extents<int32_t, K4, dynamic_extent> Upper;
        typedef extents<int32_t, K2, dynamic_extent> Lower;
        tensor<device metal_fp4_e2m1_format, Upper, tensor_inline> W4(
            const_cast<device uchar*>(w4), Upper(N_ROWS));
        tensor<device uint2b_format, Lower, tensor_inline> W2(
            const_cast<device uchar*>(w2), Lower(N_ROWS));
        constexpr auto upper = matmul2d_descriptor(
            8, 32, K4, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto lower = matmul2d_descriptor(
            8, 32, K2, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<upper, execution_simdgroups<2>> op4;
        matmul2d<lower, execution_simdgroups<2>> op2;
        auto r4 = W4.slice(0, int(row0));
        auto acc4 = op4.template get_destination_cooperative_tensor<decltype(X), decltype(r4), float>();
        op4.run(X, r4, acc4);
        auto x2 = X.slice(K4, 0);
        auto r2 = W2.slice(0, int(row0));
        auto acc2 = op2.template get_destination_cooperative_tensor<decltype(x2), decltype(r2), float>();
        op2.run(x2, r2, acc2);
        threadgroup ushort keys[8][32], guesses[8][32];
        for (uint z = tid; z < 256u; z += 64u) {
          keys[z / 32u][z % 32u] = 0u;
          guesses[z / 32u][z % 32u] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc4.get_capacity(); ++i) {
          if (!acc4.is_valid_element(i)) continue;
          const auto at = acc4.get_multidimensional_index(i);
          const uint n = uint(at[0]), m = uint(at[1]), row = row0 + n;
          if (m >= 8u || row >= uint(LIMIT)) continue;
          const device float* mt = meta + m * 24u;
          const device float4* mt4 = (const device float4*)mt;
          const device half4* bd = (const device half4*)(bounds + row * 8u);
          const float norm = mt[8];
          // The two products meet by element index. Where the accumulators do not
          // lay that element out alike, the row keeps its place in the list.
          bool paired = uint(i) < uint(acc2.get_capacity()) && acc2.is_valid_element(i);
          if (paired) {
            const auto at2 = acc2.get_multidimensional_index(i);
            paired = at2[0] == at[0] && at2[1] == at[1];
          }
          const float low = paired ? float(acc2[i]) : 0.0f;
          const float v = acc4[i] * float(sc[row * 2u])
              + (low - mt[16]) * float(sc[row * 2u + 1u]) + mt[9];
          const float err = 0x1p-19f + dot(float4(bd[0]), mt4[0]) + dot(float4(bd[1]), mt4[1]);
          const bool ok = paired && isfinite(norm) && isfinite(v) && isfinite(err);
          keys[m][n] = ok ? ushort(plane_key(bfloat((v + err) * norm))) : ushort(0xffffu);
          guesses[m][n] = ok ? ushort(plane_key(bfloat(v * norm))) : ushort(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint z = tid; z < 256u; z += 64u) {
          limits[(row0 + z % 32u) * 8u + z / 32u] = keys[z / 32u][z % 32u];
        }
        if (tid < 8u) {
          uint best = 0u;
          for (uint n = 0; n < 32u; ++n) {
            best = metal::max(best, (uint(guesses[tid][n]) << 16) | (65535u - ((row0 + n) >> 2u)));
          }
          part_best[tg * 8u + tid] = best;
        }
        """

    /// `list[0]` rows follow: the row in 18 bits, then one bit per input.
    private static let listSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.x * 32u + lane;
        uint open = 0u;
        if (row < uint(LIMIT)) {
          for (uint t = 0; t < 8u; ++t) if (uint(limits[row * 8u + t]) >= seeds[t]) open |= 1u << t;
        }
        const uint hit = open != 0u ? 1u : 0u, count = simd_sum(hit);
        if (count == 0u) return;
        uint at = 0u;
        if (lane == 0u) at = atomic_fetch_add_explicit(&list[0], count, memory_order_relaxed);
        at = simd_broadcast_first(at) + simd_prefix_exclusive_sum(hit);
        if (hit != 0u) atomic_store_explicit(&list[1u + at], row | (open << 18u), memory_order_relaxed);
        """

    private static let refineSource = """
        const uint lane = thread_index_in_simdgroup, total = list[0];
        constexpr int B4 = K4 / 256, B2 = K2 / 256;
        uint scored = 0u;
        for (uint i = threadgroup_position_in_grid.x; i < total; i += uint(WORKERS)) {
          const uint item = list[1u + i], row = item & 0x3ffffu, open = item >> 18u;
          const device ushort* codes = (const device ushort*)(r2 + row * uint(K2 / 4));
          const device half2* fine = (const device half2*)rs + row * uint(B2);
          float4 q[B2][2];
          for (int b = 0; b < B2; ++b) {
            const uint4 c = uint4(uint(codes[b * 32 + int(lane)]));
            const float s = float(fine[b].x);
            q[b][0] = (float4((c >> uint4(0, 2, 4, 6)) & 3u) - 1.5f) * s;
            q[b][1] = (float4((c >> uint4(8, 10, 12, 14)) & 3u) - 1.5f) * s;
          }
          for (uint t = 0; t < 8u; ++t) {
            if ((open & (1u << t)) == 0u) continue;
            const device float* mt = meta + t * 24u;
            if (isfinite(mt[8])) {
              float more = 0.0f, less = 0.0f;
              for (int b = 0; b < B2; ++b) {
                const device half4* x =
                    (const device half4*)(scan_x + t * 2048u + uint(K4 + b * 256) + lane * 8u);
                more += dot(q[b][0], float4(x[0])) + dot(q[b][1], float4(x[1]));
                less += float(fine[b].y) * mt[B4 + b];
              }
              more = simd_sum(more);
              // The stored limit was rounded to bf16, so it gets one unit back.
              const uint key = uint(limits[row * 8u + t]);
              const float was = float(as_type<bfloat>(ushort(key >= 0x8000u ? key ^ 0x8000u : ~key)));
              const float now = was + metal::abs(was) * 0x1p-8f
                  + (more - less * (1.0f - 0x1p-10f) + 0x1p-18f) * mt[8];
              if (isfinite(now) && plane_key(T(now)) < seeds[t]) continue;
            }
            ++scored;
            const T value = T(plane_exact_row_raw<T>(w, scales, biases, terms, row, t, lane));
            if (lane != 0u) continue;
            if (!plane_finite(value)) {
              atomic_store_explicit(&state[32u + t], 1u, memory_order_relaxed);
              continue;
            }
            const uint key = plane_key(value);
            if (key < seeds[t]) continue;
            atomic_fetch_max_explicit(&state[t * 4u + (row >> 16u)],
                (key << 16) | (65535u - (row & 65535u)), memory_order_relaxed);
          }
        }
        // Counted in fours, the unit of the paired head's rescued tiles that the busy gate reads.
        if (lane == 0u && scored != 0u) {
          atomic_fetch_add_explicit(&state[40], (scored + 3u) / 4u, memory_order_relaxed);
        }
        """

    /// 8x64 Metal 4.1 NAX scan (`execution_simdgroups<4>`, 2x activation reuse, 2x fewer TGs).
    private static let scan64Source = """
        const uint tg = threadgroup_position_in_grid.z, tid = thread_position_in_threadgroup.x;
        const uint row0 = tg * 64u;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> X(
            const_cast<device half*>(scan_x), dextents<int32_t, 2>(2048, 8));
        typedef extents<int32_t, K4, dynamic_extent> Upper;
        typedef extents<int32_t, K2, dynamic_extent> Lower;
        tensor<device metal_fp4_e2m1_format, Upper, tensor_inline> W4(
            const_cast<device uchar*>(w4), Upper(N_ROWS));
        tensor<device uint2b_format, Lower, tensor_inline> W2(
            const_cast<device uchar*>(w2), Lower(N_ROWS));
        constexpr auto upper = matmul2d_descriptor(
            8, 64, K4, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto lower = matmul2d_descriptor(
            8, 64, K2, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<upper, execution_simdgroups<4>> op4;
        matmul2d<lower, execution_simdgroups<4>> op2;
        auto r4 = W4.slice(0, int(row0));
        auto acc4 = op4.template get_destination_cooperative_tensor<decltype(X), decltype(r4), float>();
        op4.run(X, r4, acc4);
        auto x2 = X.slice(K4, 0);
        auto r2 = W2.slice(0, int(row0));
        auto acc2 = op2.template get_destination_cooperative_tensor<decltype(x2), decltype(r2), float>();
        op2.run(x2, r2, acc2);
        threadgroup ushort keys[8][64], guesses[8][64];
        for (uint z = tid; z < 512u; z += 128u) {
          keys[z / 64u][z % 64u] = 0u;
          guesses[z / 64u][z % 64u] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc4.get_capacity(); ++i) {
          if (!acc4.is_valid_element(i)) continue;
          const auto at = acc4.get_multidimensional_index(i);
          const uint n = uint(at[0]), m = uint(at[1]), row = row0 + n;
          if (m >= 8u || row >= uint(LIMIT)) continue;
          const device float* mt = meta + m * 24u;
          const device float4* mt4 = (const device float4*)mt;
          const device half4* bd = (const device half4*)(bounds + row * 8u);
          const float norm = mt[8];
          bool paired = uint(i) < uint(acc2.get_capacity()) && acc2.is_valid_element(i);
          if (paired) {
            const auto at2 = acc2.get_multidimensional_index(i);
            paired = at2[0] == at[0] && at2[1] == at[1];
          }
          const float low = paired ? float(acc2[i]) : 0.0f;
          const float v = acc4[i] * float(sc[row * 2u])
              + (low - mt[16]) * float(sc[row * 2u + 1u]) + mt[9];
          const float err = 0x1p-19f + dot(float4(bd[0]), mt4[0]) + dot(float4(bd[1]), mt4[1]);
          const bool ok = paired && isfinite(norm) && isfinite(v) && isfinite(err);
          keys[m][n] = ok ? ushort(plane_key(bfloat((v + err) * norm))) : ushort(0xffffu);
          guesses[m][n] = ok ? ushort(plane_key(bfloat(v * norm))) : ushort(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint z = tid; z < 512u; z += 128u) {
          limits[(row0 + z % 64u) * 8u + z / 64u] = keys[z / 64u][z % 64u];
        }
        if (tid < 8u) {
          uint best = 0u;
          for (uint n = 0; n < 64u; ++n) {
            best = metal::max(best, (uint(guesses[tid][n]) << 16) | (65535u - ((row0 + n) >> 2u)));
          }
          part_best[tg * 8u + tid] = best;
        }
        """

    private static let rotateSingleSource = """
        const uint row = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup;
        float sums[ROWS] = {};
        for (uint k = 0; k < 8; ++k) {
          const uint at = k * 256u + lane * 8u;
          const device half4* q = (const device half4*)(rot + row * 2048u + at);
          const float4 q0 = float4(q[0]), q1 = float4(q[1]);
          for (uint t = 0; t < uint(ROWS); ++t) {
            const device T* v = x + t * 2048u + at;
            sums[t] += dot(q0, float4(v[0], v[1], v[2], v[3])) + dot(q1, float4(v[4], v[5], v[6], v[7]));
          }
        }
        for (uint t = 0; t < uint(ROWS); ++t) {
          const float v = simd_sum(sums[t]);
          if (lane == 0u) y[t * 2048u + row] = v;
        }
        """

    private static let termsSingleSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup, block = simdgroup_index_in_threadgroup;
        const uint at = (t * 8u + block) * 256u + lane * 8u;
        device float* mt = meta + t * 24u;
        if (t >= uint(ROWS)) {
          ((device half4*)(scan_x + at))[0] = half4(0.0h);
          ((device half4*)(scan_x + at))[1] = half4(0.0h);
          if (block == 0u && lane < 24u) mt[lane] = 0.0f;
          return;
        }
        threadgroup float parts[8], extra[8], tops[8], inverse[1];
        const device T* v = x + (t * 8u + block) * 256u + lane * 8u;
        device float* p = terms + (t * 8u + block) * 288u;
        const float4 va = float4(v[0], v[1], v[2], v[3]), vb = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2u * lane] = va;
        ((device float4*)p)[2u * lane + 1u] = vb;
        p[256u + lane] = plane_lane_sum(v);
        const device float4* m = (const device float4*)(mean + block * 256u + lane * 8u);
        const float part = simd_sum(dot(va, va) + dot(vb, vb));
        const float mid = simd_sum(dot(va, m[0]) + dot(vb, m[1]));
        const float4 big = metal::max(metal::abs(va), metal::abs(vb));
        const float top = simd_max(metal::max(metal::max(big.x, big.y), metal::max(big.z, big.w)));
        if (lane == 0u) { parts[block] = part; extra[block] = mid; tops[block] = top; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float total = 0.0f, dotted = 0.0f, peak = 0.0f;
          for (uint k = 0; k < 8; ++k) {
            total += parts[k];
            dotted += extra[k];
            peak = metal::max(peak, tops[k]);
          }
          const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
          const bool ok = isfinite(norm) && norm < 1.0e15f && (total >= 0x1p-80f || peak == 0.0f);
          const float safe = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
          inverse[0] = ok && total > 0.0f ? 1.0f / safe : 0.0f;
          mt[8] = safe;
          mt[9] = ok ? dotted * inverse[0] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device float4* r = (const device float4*)(y + at);
        const float4 ra = r[0] * inverse[0], rb = r[1] * inverse[0];
        const half4 ha = half4(ra), hb = half4(rb);
        ((device half4*)(scan_x + at))[0] = ha;
        ((device half4*)(scan_x + at))[1] = hb;
        const float size = simd_sum(dot(ra, ra) + dot(rb, rb));
        const float sum = simd_sum(dot(float4(ha), 1.0f) + dot(float4(hb), 1.0f));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
          const bool ok = inverse[0] > 0.0f || parts[block] == 0.0f;
          mt[block] = ok ? metal::sqrt(metal::max(size, 0.0f)) * (1.0f + 0x1p-10f) + 0x1p-10f : 1.0f;
          extra[block] = block >= uint(K4 / 256) ? sum : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float total = 0.0f;
          for (uint k = 0; k < 8; ++k) total += extra[k];
          mt[16] = 1.5f * total;
        }
        """

    private static let listSingleSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.x * 32u + lane;
        uint open = 0u;
        if (row < uint(LIMIT)) {
          for (uint t = 0; t < uint(ROWS); ++t) if (uint(limits[row * 8u + t]) >= seeds[t]) open |= 1u << t;
        }
        const uint hit = open != 0u ? 1u : 0u, count = simd_sum(hit);
        if (count == 0u) return;
        uint at = 0u;
        if (lane == 0u) at = atomic_fetch_add_explicit(&list[0], count, memory_order_relaxed);
        at = simd_broadcast_first(at) + simd_prefix_exclusive_sum(hit);
        if (hit != 0u) atomic_store_explicit(&list[1u + at], row | (open << 18u), memory_order_relaxed);
        """

    private static let refineSingleSource = """
        const uint lane = thread_index_in_simdgroup, total = list[0];
        constexpr int B4 = K4 / 256, B2 = K2 / 256;
        uint scored = 0u;
        for (uint i = threadgroup_position_in_grid.x; i < total; i += uint(WORKERS)) {
          const uint item = list[1u + i], row = item & 0x3ffffu, open = item >> 18u;
          const device ushort* codes = (const device ushort*)(r2 + row * uint(K2 / 4));
          const device half2* fine = (const device half2*)rs + row * uint(B2);
          float4 q[B2][2];
          for (int b = 0; b < B2; ++b) {
            const uint4 c = uint4(uint(codes[b * 32 + int(lane)]));
            const float s = float(fine[b].x);
            q[b][0] = (float4((c >> uint4(0, 2, 4, 6)) & 3u) - 1.5f) * s;
            q[b][1] = (float4((c >> uint4(8, 10, 12, 14)) & 3u) - 1.5f) * s;
          }
          for (uint t = 0; t < uint(ROWS); ++t) {
            if ((open & (1u << t)) == 0u) continue;
            const device float* mt = meta + t * 24u;
            if (isfinite(mt[8])) {
              float more = 0.0f, less = 0.0f;
              for (int b = 0; b < B2; ++b) {
                const device half4* x =
                    (const device half4*)(scan_x + t * 2048u + uint(K4 + b * 256) + lane * 8u);
                more += dot(q[b][0], float4(x[0])) + dot(q[b][1], float4(x[1]));
                less += float(fine[b].y) * mt[B4 + b];
              }
              more = simd_sum(more);
              const uint key = uint(limits[row * 8u + t]);
              const float was = float(as_type<bfloat>(ushort(key >= 0x8000u ? key ^ 0x8000u : ~key)));
              const float now = was + metal::abs(was) * 0x1p-8f
                  + (more - less * (1.0f - 0x1p-10f) + 0x1p-18f) * mt[8];
              if (isfinite(now) && plane_key(T(now)) < seeds[t]) continue;
            }
            ++scored;
            const T value = T(plane_exact_row_raw<T>(w, scales, biases, terms, row, t, lane));
            if (lane != 0u) continue;
            if (!plane_finite(value)) {
              atomic_store_explicit(&state[uint(ROWS) * 4u + t], 1u, memory_order_relaxed);
              continue;
            }
            const uint key = plane_key(value);
            if (key < seeds[t]) continue;
            atomic_fetch_max_explicit(&state[t * 4u + (row >> 16u)],
                (key << 16) | (65535u - (row & 65535u)), memory_order_relaxed);
          }
        }
        if (lane == 0u && scored != 0u) {
          atomic_fetch_add_explicit(&state[uint(ROWS) * 5u], (scored + 3u) / 4u, memory_order_relaxed);
        }
        """

    private static let packHelpers = """
        inline uint split_code4(float v, thread float& q) {
          constexpr float level[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
          const float a = metal::abs(v);
          const uint c = uint(a >= 0.25f) + uint(a >= 0.75f) + uint(a >= 1.25f) + uint(a >= 1.75f)
              + uint(a >= 2.5f) + uint(a >= 3.5f) + uint(a >= 5.0f);
          q = v < 0.0f ? -level[c] : level[c];
          return c | (v < 0.0f ? 8u : 0u);
        }
        inline uint split_code2(float v, thread float& q) {
          const float c = metal::clamp(metal::floor(v + 2.0f), 0.0f, 3.0f);
          q = c - 1.5f;
          return uint(c);
        }
        // Two-bit scale of one 256-column block: the Gaussian optimum, then three least-squares steps.
        inline float split_fit2(const thread float* w) {
          float s = 0.0f;
          for (int i = 0; i < 8; ++i) s += w[i] * w[i];
          float a = 0.9957f * metal::sqrt(simd_sum(s) / 256.0f) + 1.0e-7f;
          for (int p = 0; p < 3; ++p) {
            float wc = 0.0f, cc = 0.0f;
            for (int i = 0; i < 8; ++i) {
              float q;
              split_code2(w[i] / a, q);
              wc += w[i] * q;
              cc += q * q;
            }
            wc = simd_sum(wc);
            cc = simd_sum(cc);
            if (wc > 0.0f) a = wc / cc;
          }
          return float(half(a));
        }
        // The largest half not above a non-negative v; 0 for a negative one.
        inline half split_half_down(float v) {
          if (!(v > 0.0f)) return half(0.0h);
          half h = half(v);
          if (float(h) > v) h = as_type<half>(ushort(as_type<ushort>(h) - 1u));
          return h;
        }
        """

    /// Codes, one scale per format, the limits' bounds, and the second two bits
    /// with their scale and how much they lower each bound.
    private static let packSource = """
        const uint lane = thread_index_in_simdgroup, band = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.z;
        constexpr uint B4 = uint(K4 / 256);
        const bool four = band < B4;
        const uint part = four ? 0u : 1u;
        threadgroup float tg_a[8], tg_b[8], fit[2], gain[2], top4[1];
        const device float* src = wr + row * 2048u + band * 256u + lane * 8u;
        float w[8], e[8], top = 0.0f, sq = 0.0f;
        for (int i = 0; i < 8; ++i) {
          w[i] = src[i];
          top = metal::max(top, metal::abs(w[i]));
          sq += w[i] * w[i];
        }
        top = simd_max(top);
        sq = simd_sum(sq);
        if (lane == 0u) tg_a[band] = four ? top : sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && band == 0u) {
          float most = 0.0f, sum = 0.0f;
          for (uint b = 0; b < 8u; ++b) {
            if (b < B4) most = metal::max(most, tg_a[b]); else sum += tg_a[b];
          }
          top4[0] = most;
          fit[0] = most / 6.0f + 1.0e-7f;
          fit[1] = 0.9957f * metal::sqrt(sum / float(K2)) + 1.0e-7f;
          gain[0] = -1.0f;
          gain[1] = -1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // fp4: nine starting scales with two least-squares steps each. Two bits: steps only.
        float a = fit[part];
        for (int p = 0; p < 18; ++p) {
          if (four && (p & 1) == 0) a = top4[0] * (0.30f + 0.04f * float(p)) / 6.0f + 1.0e-7f;
          float wc = 0.0f, cc = 0.0f;
          for (int i = 0; i < 8; ++i) {
            float q;
            if (four) split_code4(w[i] / a, q); else split_code2(w[i] / a, q);
            wc += w[i] * q;
            cc += q * q;
          }
          wc = simd_sum(wc);
          cc = simd_sum(cc);
          if (lane == 0u) { tg_a[band] = wc; tg_b[band] = cc; }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          wc = 0.0f;
          cc = 0.0f;
          for (uint b = four ? 0u : B4; b < (four ? B4 : 8u); ++b) { wc += tg_a[b]; cc += tg_b[b]; }
          if (cc > 0.0f && wc > 0.0f) a = wc / cc;
          if (lane == 0u && (band == 0u || band == B4) && wc * a > gain[part]) {
            gain[part] = wc * a;
            fit[part] = a;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        a = float(half(fit[part]));
        uint code = 0u;
        float raw = 0.0f, rest = 0.0f;
        for (int i = 0; i < 8; ++i) {
          float q;
          const uint c = four ? split_code4(w[i] / a, q) : split_code2(w[i] / a, q);
          code |= c << (four ? 4 * i : 2 * i);
          e[i] = w[i] - q * a;
          rest += e[i] * e[i];
          const float size = four ? q : float(c) + 1.5f;
          raw += size * size;
        }
        // 2^-10 of the codes' norm covers the half-precision input and the matmul.
        const float slack = 0x1p-10f * a * metal::sqrt(simd_sum(raw));
        const half first = plane_half_up(
            (metal::sqrt(simd_sum(rest)) + slack + extra[row]) * (1.0f + 0x1p-9f));
        if (lane == 0u) {
          bounds[row * 8u + band] = first;
          if (band == 0u || band == B4) sc[row * 2u + part] = half(a);
        }
        if (four) {
          ((device uint*)(w4 + row * uint(K4 / 2) + band * 128u))[lane] = code;
          return;
        }
        const uint b = band - B4;
        ((device ushort*)(w2 + row * uint(K2 / 4) + b * 64u))[lane] = ushort(code);
        const float a2 = split_fit2(e);
        uint more = 0u;
        raw = 0.0f;
        rest = 0.0f;
        for (int i = 0; i < 8; ++i) {
          float q;
          more |= split_code2(e[i] / a2, q) << (2 * i);
          const float d = e[i] - q * a2;
          rest += d * d;
          raw += q * q;
        }
        ((device ushort*)(r2 + row * uint(K2 / 4) + b * 64u))[lane] = ushort(more);
        const float second = (metal::sqrt(simd_sum(rest)) + slack
            + 0x1p-10f * a2 * metal::sqrt(simd_sum(raw)) + extra[row]) * (1.0f + 0x1p-9f);
        if (lane == 0u) {
          const uint at = (row * uint(K2 / 256) + b) * 2u;
          rs[at] = half(a2);
          rs[at + 1u] = split_half_down(float(first) - second);
        }
        """
}
