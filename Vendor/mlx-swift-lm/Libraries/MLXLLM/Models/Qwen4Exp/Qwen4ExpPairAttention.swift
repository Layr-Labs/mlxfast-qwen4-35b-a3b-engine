// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The attention's four input projections for the two windows of a copied pair,
/// with each window read where it is. `Qwen4ExpVerifyFold8` takes one array of
/// eight rows, so both windows were first copied into one buffer, with a barrier
/// behind the copy, in every attention layer of every pair. The shape is today's
/// (eight tokens by two output rows a SIMD group, two groups a threadgroup), and
/// every output keeps its products, its order of additions and its roundings.
///
/// Compared bit for bit at load with the launch it replaces, on real banks. A
/// difference or an error keeps the old launch. Nothing is timed.
/// `DARKBLOOM_QWEN4_PAIR_QSA_SHAPE=0` turns it off; `TxRxS` sets another shape.
enum Qwen4ExpPairAttention {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    // MARK: Switches

    private static func text(_ key: String) -> String? {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_" + key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw == nil || raw == "" || raw == "0" ? nil : raw
    }
    private static func numbers(_ key: String, count: Int) -> [Int]? {
        guard let raw = text(key) else { return nil }
        let parts = raw.split(separator: "x").compactMap { Int($0) }
        guard parts.count == count else {
            report(key, "not a shape: \(raw)")
            return nil
        }
        return parts
    }
    struct Shape: Sendable, Hashable {
        let tokens: Int
        let rows: Int
        let groups: Int

        init?(_ n: [Int]?) {
            guard let n, n.count == 3 else { return nil }
            let whole = n[0] == 8 && (2 ... 4).contains(n[1]) && [1, 2, 4].contains(n[2])
            let halves = n[0] == 4 && [2, 3, 4].contains(n[1]) && [2, 4].contains(n[2])
            guard whole || halves else { return nil }
            (tokens, rows, groups) = (n[0], n[1], n[2])
        }
        /// Output rows of one threadgroup.
        var span: Int { rows * (tokens == 8 ? groups : groups / 2) }
        var name: String { "\(tokens)x\(rows)x\(groups)" }
    }

    private static let explicitShapeOverride =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_QSA_SHAPE"] != nil
    static let attentionShape: Shape? = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_QSA_SHAPE"]
        return raw == nil ? Shape([8, 2, 2]) : Shape(numbers("QSA_SHAPE", count: 3))
    }()
    /// Precompute each token's 8-element lane sums once per paired QSA layer
    /// (eliminating 37,376 redundant K=2048 sum reductions per layer).
    /// Kill: `DARKBLOOM_QWEN4_PAIR_QSA_SUMS=0`.
    static let sumsEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_QSA_SUMS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    /// Low-GPR rolled / TGP-accumulated / R=4 paired QSA projection tuning,
    /// 0-ULP bit-checked and load-raced (`cutoff: 0.985`).
    /// Kill: `DARKBLOOM_QWEN4_PAIR_QSA_OPT=0`
    /// Force: `=roll_sum|roll_inline|tgp_8x3x2|tgp_8x3x2_sum|tgp_8x4x2|tgp_8x4x2_sum`.
    static let optMode: String = {
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_QSA_OPT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
    }()
    static let optEnabled: Bool = !["0", "false", "no", "off"].contains(optMode)
    static func report(_ what: String, _ result: String) {
        FileHandle.standardError.write(Data("[qwen4-pair-attention] \(what): \(result)\n".utf8))
    }

    /// Every output of `got` has the bits of `want`.
    static func same(_ got: [MLXArray], _ want: [MLXArray]) throws -> Bool {
        guard !want.isEmpty, got.count == want.count else { return false }
        var checks = [MLXArray]()
        for (a, b) in zip(got, want) {
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            let bits: DType = a.dtype.size == 2 ? .uint16 : .uint32
            checks.append(all(a.view(dtype: bits) .== b.view(dtype: bits)))
        }
        try checkedEval(checks)
        return checks.allSatisfy { $0.item(Bool.self) }
    }

    /// Runs `body` in its own error scope; false for an error.
    static func passes(_ body: () throws -> Bool) -> Bool {
        (try? withError { fault -> Bool in
            let ok = try body()
            try fault.check()
            return ok
        }) ?? false
    }

    /// Two windows `[1, 4, k]` and the same rows in one array, three scales.
    private static func probes(_ k: Int, seed: Int) -> [(a: MLXArray, b: MLXArray, both: MLXArray)] {
        [Float(0.5), 4, 0.01].enumerated().map { i, factor in
            func window(_ w: Int) -> MLXArray {
                let key: MLXArray = MLXRandom.key(UInt64(0x3858_0000 + seed * 16 + i * 2 + w))
                let noise: MLXArray = MLXRandom.normal([1, 4, k], key: key)
                return (noise * factor).asType(.bfloat16)
            }
            let a = window(0)
            let b = window(1)
            return (a, b, concatenated([a, b], axis: 1))
        }
    }

    /// One SIMD group: TC tokens (0 to 3 from `xa`, 4 to 7 from `xb`) by R output
    /// rows from `start`. The last strip slides back into the bank and masks the
    /// rows it repeats. `SHUF`: a lane loads one factor pair a row and the owner
    /// hands it round; else every lane loads its own.
    private static let header = Qwen4ExpLaneSums.header + """
        using namespace metal;
        template <typename T, int K, int TC, int R, bool SHUF, bool HAS_SUMS, bool TGP_ACC>
        inline void er_project_tok(
            const device T* xa, const device T* xb, const device float* sums,
            const thread uint2 (&pw)[R], const thread uint (&sb_p)[SHUF ? R : 1],
            const thread T (&s_raw)[SHUF ? 1 : R], const thread T (&b_raw)[SHUF ? 1 : R],
            thread float (&result)[TGP_ACC ? 1 : TC][TGP_ACC ? 1 : R],
            threadgroup float* acc_sg, uint col, uint token0, uint lane, int t) {
          const device packed_ushort4* a = (const device packed_ushort4*)(
              (t < 4 ? xa : xb) + (t & 3) * K + col);
          const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
          const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
          float sum;
          if constexpr (HAS_SUMS) {
            sum = sums[(token0 + uint(t)) * (uint(K) / 8u) + (col >> 3u)];
          } else {
            sum = 0.0f;
            for (int j = 0; j < 4; ++j) sum += u[j];
            for (int j = 0; j < 4; ++j) sum += v[j];
          }
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < R; ++r) {
            const uchar4 lo = as_type<uchar4>(pw[r].x), hi = as_type<uchar4>(pw[r].y);
            float sr, br;
            if constexpr (SHUF) {
              const ushort2 sb = as_type<ushort2>(sb_p[r]);
              sr = float(as_type<T>(sb.x)); br = float(as_type<T>(sb.y));
            } else {
              sr = float(s_raw[r]); br = float(b_raw[r]);
            }
            float dot8 = 0.0f;
            for (int j = 0; j < 4; ++j) dot8 += u[j] * float(lo[j]);
            for (int j = 0; j < 4; ++j) dot8 += v[j] * float(hi[j]);
            const float term = sr * dot8 + sum * br;
            if constexpr (TGP_ACC) acc_sg[uint(t * R + r) * 32u + lane] += term;
            else result[t][r] += term;
          }
        }
        template <typename T, int K, int TC, int R, bool SHUF, bool HAS_SUMS = false, bool ROLL_T = false, bool TGP_ACC = false>
        inline void er_project(
            const device T* xa, const device T* xb, const device float* sums,
            const device uint* w, const device T* scales, const device T* biases, device T* y,
            threadgroup float* acc_sg, uint n_size, uint start, uint token0, uint lane) {
          static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                        "packed loads need only scalar alignment");
          static_assert(K % 2048 == 0, "whole factor strips");
          constexpr int NV = TC * R;
          static_assert(NV <= 32, "lane sums: at most 32 values");
          if (start >= n_size) return;
          const uint base = min(start, n_size - uint(R));
          float result[TGP_ACC ? 1 : TC][TGP_ACC ? 1 : R] = {};
          if constexpr (TGP_ACC) {
            for (int i = 0; i < NV; ++i) acc_sg[uint(i) * 32u + lane] = 0.0f;
          }
          for (uint strip = 0; strip < uint(K); strip += 2048) {
            uint factors[R] = {};
            if constexpr (SHUF) {
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                const uint gi = (base + r) * (K / 64) + strip / 64 + lane;
                factors[r] = as_type<uint>(ushort2(
                    as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
              }
            }
            for (uint step = 0; step < 8; ++step) {
              const uint col = strip + step * 256 + lane * 8;
              const ushort owner = ushort(step * 4 + lane / 8);
              uint2 pw[R];
              uint sb_p[SHUF ? R : 1];
              T s_raw[SHUF ? 1 : R], b_raw[SHUF ? 1 : R];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                pw[r] = uint2(*(const device packed_uint2*)(w + (base + r) * (K / 4) + col / 4));
                if constexpr (SHUF) {
                  sb_p[r] = simd_shuffle(factors[r], owner);
                } else {
                  const uint gi = (base + r) * (K / 64) + col / 64;
                  s_raw[r] = scales[gi];
                  b_raw[r] = biases[gi];
                }
              }
              if constexpr (ROLL_T) {
                #pragma clang loop unroll(disable)
                for (int t = 0; t < TC; ++t)
                  er_project_tok<T, K, TC, R, SHUF, HAS_SUMS, TGP_ACC>(
                      xa, xb, sums, pw, sb_p, s_raw, b_raw, result, acc_sg, col, token0, lane, t);
              } else {
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TC; ++t)
                  er_project_tok<T, K, TC, R, SHUF, HAS_SUMS, TGP_ACC>(
                      xa, xb, sums, pw, sb_p, s_raw, b_raw, result, acc_sg, col, token0, lane, t);
              }
            }
          }
          constexpr int NA0 = NV < 16 ? NV : 16;
          constexpr int NP = NA0 <= 8 ? 8 : 16;
          float flat[NP];
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < NP; ++i) {
            if constexpr (TGP_ACC) flat[i] = i < NA0 ? acc_sg[uint(i) * 32u + lane] : 0.0f;
            else flat[i] = i < NA0 ? result[i / R][i % R] : 0.0f;
          }
          const float value = qwen4_lane_sum<NP>(flat, lane);
          if (lane < uint(NA0)) {
            const uint r = lane % uint(R);
            if (base + r >= start) y[(token0 + lane / uint(R)) * n_size + base + r] = T(value);
          }
          if constexpr (NV > 16) {
            constexpr int NR = NV - 16;
            constexpr int NQ = NR <= 8 ? 8 : 16;
            float rest[NQ];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < NQ; ++i) {
              if constexpr (TGP_ACC) rest[i] = i < NR ? acc_sg[uint(16 + i) * 32u + lane] : 0.0f;
              else rest[i] = i < NR ? result[(16 + i) / R][(16 + i) % R] : 0.0f;
            }
            const float tail = qwen4_lane_sum<NQ>(rest, lane);
            if (lane < uint(NR)) {
              const uint r = (16u + lane) % uint(R);
              if (base + r >= start) y[(token0 + (16u + lane) / uint(R)) * n_size + base + r] = T(tail);
            }
          }
        }
        """ + "\n"

    // MARK: The attention's input projections

    private static let attentionSizes = [8192, 512, 512, 128]
    private static let lock = NSLock()
    nonisolated(unsafe) private static var attentionPlan: (sums: Launch?, main: Launch)?

    private static func inputs(_ banks: [Qwen4ExpTileProjection]) -> [MLXArray] {
        banks.flatMap { [$0.weight, $0.scales, $0.biases] }
    }

    private static func run(
        _ plan: (sums: Launch?, main: Launch), _ a: MLXArray, _ b: MLXArray,
        _ bankInputs: [MLXArray]
    ) -> [MLXArray]? {
        let out: [MLXArray]
        if let sums = plan.sums {
            let s = sums([a, b])
            guard s.count == 1 else { return nil }
            out = plan.main([a, b, s[0]] + bankInputs)
        } else {
            out = plan.main([a, b] + bankInputs)
        }
        return out.count == 4 ? out : nil
    }

    /// The four projections of two windows `[1, 4, 2048]`, or nil: today's launch.
    static func attention(_ pair: (MLXArray, MLXArray), _ banks: [Qwen4ExpTileProjection])
        -> [MLXArray]?
    {
        guard attentionShape != nil, pair.0.shape == [1, 4, 2048], pair.1.shape == pair.0.shape,
            pair.0.dtype == .bfloat16, pair.1.dtype == .bfloat16,
            let plan = lock.withLock({ attentionPlan }), valid(banks)
        else { return nil }
        return run(plan, pair.0, pair.1, inputs(banks))
    }

    private static func valid(_ banks: [Qwen4ExpTileProjection]) -> Bool {
        banks.map { $0.weight.dim(0) } == attentionSizes
            && banks.allSatisfy {
                $0.bits == 8 && $0.groupSize == 64 && $0.weight.dtype == .uint32
                    && $0.weight.ndim == 2 && $0.weight.dim(1) == 512
                    && $0.scales.dtype == .bfloat16 && $0.biases.dtype == .bfloat16
                    && $0.scales.shape == [$0.weight.dim(0), 32]
                    && $0.biases.shape == $0.scales.shape
            }
    }

    /// `today`: today's eight-row launch for a joined `[1, 8, 2048]` input.
    static func prepareAttention(
        _ banks: [Qwen4ExpTileProjection], today: (MLXArray) -> [MLXArray]?
    ) {
        guard let shape = attentionShape, valid(banks), lock.withLock({ attentionPlan == nil })
        else { return }
        let bankInputs = inputs(banks)
        let probeSet = probes(2048, seed: 3)
        let sharedSums: Launch? = sumsEnabled
            ? laneSumsKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (2048, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[2048]], outputDTypes: [.float32])
            : nil

        func checkPlan(_ plan: (sums: Launch?, main: Launch)) -> Bool {
            passes {
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                for p in probeSet {
                    guard let want = today(p.both),
                        let got = run(plan, p.a, p.b, bankInputs),
                        try same(got, want)
                    else { return false }
                }
                return true
            }
        }

        func buildPlan(_ s: Shape, roll: Bool, tgpAcc: Bool, useSums: Bool) -> (sums: Launch?, main: Launch)? {
            if useSums && sharedSums == nil { return nil }
            let tiles = attentionSizes.map { ($0 + s.span - 1) / s.span }
            let template: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("TC", s.tokens), ("ROWS", s.rows), ("SGS", s.groups),
                ("ROLL_T", roll), ("TGP_ACC", tgpAcc),
                ("T1", tiles[0]), ("T2", tiles[0] + tiles[1]), ("T3", tiles[0] + tiles[1] + tiles[2]),
            ]
            let kern = useSums ? attentionSummedKernel : attentionKernel
            let main = kern.prepare(
                template: template,
                grid: (32, s.groups, tiles.reduce(0, +)), threadGroup: (32, s.groups, 1),
                outputShapes: attentionSizes.map { [1, 8, $0] },
                outputDTypes: Array(repeating: DType.bfloat16, count: 4))
            let plan = (sums: useSums ? sharedSums : nil, main: main)
            return checkPlan(plan) ? plan : nil
        }

        func qualify(_ s: Shape) -> (plan: (sums: Launch?, main: Launch), summed: Bool)? {
            if let p = buildPlan(s, roll: false, tgpAcc: false, useSums: true) { return (p, true) }
            if let p = buildPlan(s, roll: false, tgpAcc: false, useSums: false) { return (p, false) }
            return nil
        }

        // Build 10 cold QSA banks (~191 MB weights >> 48 MB M5 Max SLC) so
        // weight-bound W=8 timing races measure true cold-DRAM streaming speed.
        let coldBanks: [[MLXArray]] = (try? withError { fault -> [[MLXArray]] in
            guard !explicitShapeOverride else { return [bankInputs] }
            var list: [[MLXArray]] = [bankInputs]; list.reserveCapacity(10)
            var extraW = [MLXArray](); extraW.reserveCapacity(36)
            for k in 1 ..< 10 {
                var b = bankInputs
                for wIdx in [0, 3, 6, 9] {
                    let cloned = bankInputs[wIdx] + UInt32(k); b[wIdx] = cloned; extraW.append(cloned)
                }
                list.append(b)
            }
            try checkedEval(extraW + [probeSet[0].a, probeSet[0].b])
            try fault.check()
            return list
        }) ?? [bankInputs]

        func raceCold(
            _ label: String, base: (sums: Launch?, main: Launch), cand: (sums: Launch?, main: Launch),
            cutoff: Double
        ) -> Bool {
            (try? withError { fault -> Bool in
                let p = probeSet[0]
                func sample(_ alt: Bool) throws -> Double? {
                    var res = [MLXArray](); res.reserveCapacity(coldBanks.count * 4)
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    for bank in coldBanks {
                        guard let out = run(alt ? cand : base, p.a, p.b, bank) else { return nil }
                        res.append(contentsOf: out)
                    }
                    try checkedEval(res)
                    let dt = DispatchTime.now().uptimeNanoseconds - t0
                    return dt == 0 ? nil : Double(dt)
                }
                guard try sample(false) != nil, try sample(true) != nil else { return false }
                var ratios = [Double](); ratios.reserveCapacity(16)
                for t in 0 ..< 16 {
                    let af = t % 2 == 1
                    guard let a = try sample(af), let b = try sample(!af) else { return false }
                    ratios.append(af ? a / b : b / a)
                }
                try fault.check()
                let ratio = ratios.sorted()[8], won = ratio < cutoff
                report(label, "cold\(coldBanks.count) upper median \(String(format: "%.4f", ratio)) \(won ? "selected" : "kept")")
                return won
            }) ?? false
        }

        guard let base = qualify(shape) else {
            report("attention inputs \(shape.name), two inputs", "DIFFERENT or failed, today's shape")
            return
        }
        var chosenTag = "\(shape.name)\(base.summed ? " + pair sums" : "")"
        var chosenPlan = base.plan
        if !explicitShapeOverride, let wideShape = Shape([8, 3, 2]), let wide = qualify(wideShape) {
            if raceCold("8x3x2 vs 8x2x2", base: chosenPlan, cand: wide.plan, cutoff: 0.99) {
                chosenTag = "\(wideShape.name)\(wide.summed ? " + pair sums" : "")"
                chosenPlan = wide.plan
            }
        }
        if !explicitShapeOverride && optEnabled {
            let specs: [(tag: String, rows: Int, tgp: Bool, sums: Bool)] = [
                ("roll_sum", 3, false, true), ("roll_inline", 3, false, false),
                ("tgp_8x3x2", 3, true, false), ("tgp_8x3x2_sum", 3, true, true),
                ("tgp_8x4x2", 4, true, false), ("tgp_8x4x2_sum", 4, true, true),
            ]
            let forced = specs.first { $0.tag == optMode }
            let list = forced.map { [$0] } ?? specs
            for sp in list {
                guard let s = Shape([8, sp.rows, 2]),
                    let cand = buildPlan(s, roll: true, tgpAcc: sp.tgp, useSums: sp.sums)
                else { continue }
                if forced != nil || raceCold("\(sp.tag) vs \(chosenTag)", base: chosenPlan, cand: cand, cutoff: 0.985) {
                    chosenTag = sp.tag; chosenPlan = cand
                }
            }
        }
        lock.withLock { attentionPlan = chosenPlan }
        report("attention inputs \(chosenTag), two inputs", "bit-exact, used")
    }

    private static let laneSumsKernel = MLXFast.metalKernel(
        name: "qwen4_pair_attention_lane_sums",
        inputNames: ["x", "x2"],
        outputNames: ["sums"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i >= 2048u) return;
            const uint t = i >> 8u, c = i & 255u;
            const device packed_ushort4* a = (const device packed_ushort4*)(
                (t < 4u ? x : x2) + (t & 3u) * 2048u + c * 8u);
            const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
            const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
            float sum = 0.0f;
            for (int j = 0; j < 4; ++j) sum += u[j];
            for (int j = 0; j < 4; ++j) sum += v[j];
            sums[i] = sum;
            """,
        ensureRowContiguous: true)

    private static let selectBank = """
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, z = threadgroup_position_in_grid.z;
const device uint* w; const device T* scales; const device T* biases; device T* y; uint n_size, z_local;
if (z < uint(T1)) { w = w0; scales = scales0; biases = biases0; y = y0; n_size = 8192u; z_local = z; }
else if (z < uint(T2)) { w = w1; scales = scales1; biases = biases1; y = y1; n_size = 512u; z_local = z - uint(T1); }
else if (z < uint(T3)) { w = w2; scales = scales2; biases = biases2; y = y2; n_size = 512u; z_local = z - uint(T2); }
else { w = w3; scales = scales3; biases = biases3; y = y3; n_size = 128u; z_local = z - uint(T3); }
"""

    private static func attentionSource(hasSums: Bool) -> String {
        let sumArg = hasSums ? "sums" : "nullptr", flag = hasSums ? "true" : "false"
        return "threadgroup float acc[TGP_ACC ? SGS * TC * ROWS * 32 : 1];\n" + selectBank + """
const uint per = TC == 8 ? SGS : SGS / 2, own = TC == 8 ? sg : sg / 2;
const bool second = TC == 4 && sg % 2 == 1;
er_project<T, 2048, TC, ROWS, true, \(flag), ROLL_T, TGP_ACC>(second ? x2 : x, x2, \(sumArg),
    w, scales, biases, y, acc + (TGP_ACC ? sg * uint(TC * ROWS * 32) : 0u),
    n_size, (z_local * per + own) * uint(ROWS), second ? 4u : 0u, lane);
"""
    }

    private static let bankInputNames: [String] =
        ["w0", "scales0", "biases0", "w1", "scales1", "biases1",
         "w2", "scales2", "biases2", "w3", "scales3", "biases3"]

    private static let attentionKernel = MLXFast.metalKernel(
        name: "qwen4_pair_attention_inputs",
        inputNames: ["x", "x2"] + bankInputNames,
        outputNames: ["y0", "y1", "y2", "y3"],
        source: attentionSource(hasSums: false),
        header: header, ensureRowContiguous: true)

    private static let attentionSummedKernel = MLXFast.metalKernel(
        name: "qwen4_pair_attention_inputs_summed",
        inputNames: ["x", "x2", "sums"] + bankInputNames,
        outputNames: ["y0", "y1", "y2", "y3"],
        source: attentionSource(hasSums: true),
        header: header, ensureRowContiguous: true)
}
