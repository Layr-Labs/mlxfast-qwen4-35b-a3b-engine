// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Exact 8-bit group-64 verify projections. The half conversion follows 77e17e24.
// Inspired by akki-rock05's dcdb138e, pair scale and bias in registers here
// so the original banks and their views remain the only source of weights.
// MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpVerifyTile8: @unchecked Sendable {
    private static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_TILE8"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let shuffleEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_TILE8_SHUFFLE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let stagingEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_TILE8_STAGING"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return shuffleEnabled && !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    // Only the representative banks already visited by prepareTileSelfChecks.
    // The GDN input bank is private to Qwen35GatedDeltaNet. Do not rebuild it.
    final class Probes: @unchecked Sendable {
        private let lock = NSLock()
        private var banks = [QuantizedLinear]()

        func add(_ linear: QuantizedLinear) {
            lock.withLock { banks.append(linear) }
        }

        func matching(k: Int, n: Int) -> [QuantizedLinear] {
            lock.withLock { banks }.filter { packed($0, k: k, n: n) != nil }
        }
    }

    @TaskLocal static var probes: Probes?
    @TaskLocal static var window: Window?

    // At most six prepared launches per model. Never retain weights or probes.
    private let lock = NSLock()
    private var generation: UInt = 0
    private var plan: (stream: StreamOrDevice, windows: [Int: Window])?

    // The caller has already checked exact QuantizedLinear type, affine, no bias.
    static func packed(_ q: QuantizedLinear, k: Int, n: Int)
        -> (MLXArray, MLXArray, MLXArray)?
    {
        guard q.bits == 8, q.groupSize == 64, q.globalScale == nil,
            let biases = q.biases, biases.dtype == .bfloat16,
            biases.ndim == 2, biases.shape2 == (n, k / 64)
        else { return nil }
        let weight = q.weight
        let scales = q.scales
        guard weight.dtype == .uint32, weight.ndim == 2, weight.shape2 == (n, k / 4),
            scales.dtype == .bfloat16, scales.ndim == 2, scales.shape2 == (n, k / 64)
        else { return nil }
        return (weight, scales, biases)
    }

    private static func checked(_ y: MLXArray?, rows: Int, n: Int) -> MLXArray? {
        guard let y, y.ndim == 3, y.shape3 == (1, rows, n), y.dtype == .bfloat16
        else { return nil }
        return y
    }

    struct Window: Sendable {
        let rows: Int
        var launches = [Int: MLXFast.MLXFastKernel.Launch]()
        var gdn: Qwen4ExpGDNVerifyTrace?

        func apply(
            _ q: QuantizedLinear, _ x: MLXArray,
            environment: [String: String] = Qwen4ExpEnvironment.snapshot
        ) -> MLXArray? {
            guard x.ndim == 3, x.dtype == .bfloat16 else { return nil }
            let (batch, width, k) = x.shape3
            let n = k == 2048 ? 12_352 : 2048
            guard batch == 1, width == rows, let launch = launches[k],
                Qwen4ExpAffineQMV.isEnabled(environment: environment),
                let (weight, scales, biases) = packed(q, k: k, n: n)
            else { return nil }
            let outputs = launch([x, weight, scales, biases])
            return outputs.count == 1 ? checked(outputs[0], rows: rows, n: n) : nil
        }
    }

    func withWindow<R>(_ tokens: MLXArray, _ body: () -> R) -> R {
        guard tokens.ndim == 2, tokens.dim(0) == 1, (2 ... 4).contains(tokens.dim(1)),
            let plan = lock.withLock({ plan }), let window = plan.windows[tokens.dim(1)],
            plan.stream == .default
        else { return Self.$window.withValue(nil, operation: body) }
        return Self.$window.withValue(window, operation: body)
    }

    func prepare(_ config: Qwen4ExpTextConfiguration, _ original: () -> Void) {
        // A later prepare, even one that disables the route, supersedes this one.
        let (current, retired) = lock.withLock {
            let previous = plan
            plan = nil
            generation &+= 1
            return (generation, previous)
        }
        // Releasing a compiled function acquires MLX's evaluation lock.
        // Keep the old plan alive until after dropping the model lock.
        withExtendedLifetime(retired) {}
        guard Self.enabled, Qwen4ExpTileQMV.applies(modelType: config.modelType),
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpAffineQMV.isEnabled(),
            Device.defaultDevice().deviceType == .gpu,
            config.hiddenSize == 2048, config.linearNumKeyHeads == 16,
            config.linearNumValueHeads == 32, config.linearKeyHeadDim == 128,
            config.linearValueHeadDim == 128, config.attentionHeads == 16,
            config.kvHeads == 2, config.headDim == 256
        else { return Self.$probes.withValue(nil, operation: original) }
        let stream = StreamOrDevice.default
        let probes = Probes()
        Self.$probes.withValue(probes, operation: original)
        guard stream == .default, lock.withLock({ current == generation }) else { return }
        var windows = [Int: Window]()
        for (k, n) in [(2048, 12_352), (4096, 2048)] {
            guard let bank = Qwen4ExpTileR4.Bank.of(bits: 8, inputDim: k, outputDim: n),
                !Qwen4ExpTileR4.enabledBanks.contains(bank)
            else { continue }
            let banks = probes.matching(k: k, n: n)
            guard !banks.isEmpty else { continue }
            for rows in 2 ... 4 {
                guard rows < Qwen4ExpAffineQMM.tokenFloor(bits: 8),
                    let geometry = Qwen4ExpTileQMV.geometry(
                        rows: rows, inputDim: k, outputDim: n, bits: 8),
                    geometry.rowsPerSimdgroup == 2, geometry.rowsPerThreadgroup == rows,
                    let launch = Self.choose(banks, k: k, n: n, rows: rows)
                else { continue }
                windows[rows, default: Window(rows: rows)].launches[k] = launch
            }
        }
        lock.withLock {
            if current == generation { plan = (stream, windows) }
        }
    }

    // Publish the graph with the exact projection choices it was traced
    // under. A new prepare, even a failed one, retires both together.
    func prepareGDN(_ layers: [Qwen4ExpDecoderLayer]) {
        let (version, current) = lock.withLock { (generation, plan) }
        guard var current, current.stream == .default else { return }
        Qwen4ExpGDNVerifyTrace.prepare(layers, windows: &current.windows)
        guard current.stream == .default else { return }
        lock.withLock {
            if version == generation { plan = current }
        }
    }

    // Compare every bit with both the one-row and current multi-row routes.
    // Time the prepared launch with its input checks, graph creation and
    // evaluation on the same banks, alternating GDN and QSA for the output.
    private static func choose(_ banks: [QuantizedLinear], k: Int, n: Int, rows: Int)
        -> MLXFast.MLXFastKernel.Launch?
    {
        try? withError { error -> MLXFast.MLXFastKernel.Launch? in
            let launch = kernel.prepare(
                template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", rows)],
                grid: (32, 2, n / 4), threadGroup: (32, 2, 1),
                outputShapes: [[1, rows, n]], outputDTypes: [.bfloat16])
            try error.check()
            let trial = Window(rows: rows, launches: [k: launch])
            var shuffle = shuffleEnabled ? makeShuffle(k: k, n: n, rows: rows) : nil
            func stock(_ q: QuantizedLinear, _ x: MLXArray, tile: Bool) -> MLXArray? {
                guard let biases = q.biases else { return nil }
                let y = Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: q.weight, scales: q.scales, biases: biases,
                    bits: 8, groupSize: 64, tile: tile)
                return checked(y, rows: tile ? rows : 1, n: n)
            }

            var inputs = [MLXArray]()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for (i, factor) in [Float(0.5), 4, 0.01].enumerated() {
                let x = (MLXRandom.normal(
                    [1, rows, k], key: MLXRandom.key(UInt64(0x5638_0000 + rows * 16 + i)))
                    * factor).asType(.bfloat16)
                try error.check()
                for q in banks {
                    guard let result = trial.apply(q, x), let reference = stock(q, x, tile: true)
                    else { return nil }
                    try error.check()
                    var singles = [MLXArray]()
                    for t in 0 ..< rows {
                        guard let y = stock(q, x[0..., t ..< t + 1, 0...], tile: false)
                        else { return nil }
                        try error.check()
                        singles.append(y)
                    }
                    let bits = result.view(dtype: .uint16)
                    let tileBits = reference.view(dtype: .uint16)
                    let rowBits = concatenated(singles, axis: 1).view(dtype: .uint16)
                    let sameTile = all(bits .== tileBits)
                    let sameRows = all(bits .== rowBits)
                    try error.check()
                    try checkedEval([sameTile, sameRows])
                    guard sameTile.item(Bool.self), sameRows.item(Bool.self) else { return nil }
                    if let candidate = shuffle {
                        // Keep any failure local to this contender and width.
                        let passed = try? withError { probe -> Bool in
                            guard let y = candidate.apply(q, x) else { return false }
                            try probe.check()
                            let got = y.view(dtype: .uint16)
                            let matches = [bits, tileBits, rowBits].map { all(got .== $0) }
                            try probe.check()
                            try checkedEval(matches)
                            return matches.allSatisfy { $0.item(Bool.self) }
                        }
                        if passed != true { shuffle = nil }
                    }
                }
                inputs.append(x)
            }
            let label = "8-bit verify K=\(k) N=\(n) rows=\(rows)"
            func wins(_ candidate: Window, over baseline: Window?, _ name: String, _ probe: ErrorBox)
                throws -> Bool
            {
                try Qwen4ExpKernelChoice.preferAlternative(name, outputs: 1) { alternative, i in
                    let q = banks[i % banks.count]
                    let y: MLXArray?
                    if alternative {
                        y = candidate.apply(q, inputs[i])
                    } else if let baseline {
                        y = baseline.apply(q, inputs[i])
                    } else {
                        y = stock(q, inputs[i], tile: true)
                    }
                    try probe.check()
                    guard let y else { throw MLXError.caught("Invalid 8-bit verification probe") }
                    return [y]
                }
            }
            let faster = try wins(trial, over: nil, label, error)
            try error.check()
            var incumbent = faster ? trial : nil
            var opponent = faster ? "W8" : "stock"
            if let shuffle {
                // A narrow loss to stock does not remove W8 as an opponent.
                let won = try? withError { probe -> Bool in
                    for vsW8 in [faster, !faster] {
                        let name = label + (vsW8 ? " shuffle vs W8" : " shuffle vs stock")
                        guard try wins(shuffle, over: vsW8 ? trial : nil, name, probe)
                        else { return false }
                    }
                    return true
                }
                if won == true {
                    incumbent = shuffle
                    opponent = "shuffle"
                }
            }

            // Resolve the original races first. The winner already matched
            // stock and all singleton rows on every input and bank above.
            guard stagingEnabled else { return incumbent?.launches[k] }
            let staged = try? withError { probe -> MLXFast.MLXFastKernel.Launch? in
                let groups = k == 2048 ? 8 : 4
                let launch = stagingKernel.prepare(
                    template: [
                        ("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", rows),
                        ("GROUPS", groups),
                    ],
                    grid: (32, groups, n / (2 * groups)), threadGroup: (32, groups, 1),
                    outputShapes: [[1, rows, n]], outputDTypes: [.bfloat16])
                try probe.check()
                let candidate = Window(rows: rows, launches: [k: launch])
                for x in inputs {
                    for q in banks {
                        let reference: MLXArray?
                        if let incumbent {
                            reference = incumbent.apply(q, x)
                        } else {
                            reference = stock(q, x, tile: true)
                        }
                        guard let reference, let y = candidate.apply(q, x) else { return nil }
                        try probe.check()
                        let same = all(y.view(dtype: .uint16) .== reference.view(dtype: .uint16))
                        try probe.check()
                        try checkedEval([same])
                        guard same.item(Bool.self) else { return nil }
                    }
                }
                let name = label + " staged vs " + opponent
                return try wins(candidate, over: incumbent, name, probe) ? launch : nil
            }
            return staged ?? incumbent?.launches[k]
        }
    }

    private static let stagingKernel = MLXFast.metalKernel(
        name: "qwen4_verify_q8_staged",
        inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: stagingSource, ensureRowContiguous: true)

    // Each SIMD group stages one 256-column block for all tokens. Share
    // raw BF16 bits and the ordered sum, keeping two output rows per group.
    // The wide input takes a single barrier. Halve the scratch footprint
    // for the smaller output grid and fence each reuse of the same storage.
    private static let stagingSource = """
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "packed loads need only scalar alignment");
        static_assert((GROUPS == 4 || GROUPS == 8) && K_SIZE % 2048 == 0 &&
                      N_SIZE % (2 * GROUPS) == 0 && TC >= 2 && TC <= 4, "whole tiles only");
        constexpr int SLOTS = TC * GROUPS * 32;
        threadgroup ushort4 samples[2 * SLOTS];
        threadgroup float sums[SLOTS];
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint row = (threadgroup_position_in_grid.z * GROUPS + sg) * 2;
        float result[TC][2] = {};
        for (uint strip = 0; strip < K_SIZE; strip += 2048) {
          uint factors[2];
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 2; ++r) {
            const uint gi = (row + r) * (K_SIZE / 64) + strip / 64 + lane;
            factors[r] = as_type<uint>(ushort2(as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
          }
          for (uint part = 0; part < 8; part += GROUPS) {
            const uint first = strip + part * 256;
            uint2 packed[2];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; ++r) {
              const uint wi = (row + r) * (K_SIZE / 4) + first / 4 + lane * 2;
              packed[r] = uint2(*(const device packed_uint2*)(w + wi));
            }
            if (first != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              const uint slot = (t * GROUPS + sg) * 32 + lane;
              const device packed_ushort4* a = (const device packed_ushort4*)(
                  x + t * K_SIZE + first + sg * 256 + lane * 8);
              const ushort4 lo = ushort4(a[0]), hi = ushort4(a[1]);
              samples[slot] = lo;
              samples[slot + SLOTS] = hi;
              const float4 u = float4(as_type<vec<T, 4>>(lo));
              const float4 v = float4(as_type<vec<T, 4>>(hi));
              float sum = 0.0f;
              for (int j = 0; j < 4; ++j) sum += u[j];
              for (int j = 0; j < 4; ++j) sum += v[j];
              sums[slot] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint step = 0; step < GROUPS; ++step) {
              const ushort owner = ushort((part + step) * 4 + lane / 8);
              half4 lo[2], hi[2];
              float s[2], b[2];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 2; ++r) {
                const uint2 p = packed[r];
                if (step + 1 < GROUPS) {
                  const uint wi = (row + r) * (K_SIZE / 4) + first / 4 + (step + 1) * 64 + lane * 2;
                  packed[r] = uint2(*(const device packed_uint2*)(w + wi));
                }
                lo[r] = half4(as_type<uchar4>(p.x));
                hi[r] = half4(as_type<uchar4>(p.y));
                const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
                s[r] = float(as_type<T>(sb.x));
                b[r] = float(as_type<T>(sb.y));
              }
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                const uint slot = (t * GROUPS + step) * 32 + lane;
                const float4 u = float4(as_type<vec<T, 4>>(samples[slot]));
                const float4 v = float4(as_type<vec<T, 4>>(samples[slot + SLOTS]));
                const float sum = sums[slot];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < 2; ++r) {
                  float dot8 = 0.0f;
                  for (int j = 0; j < 4; ++j) dot8 += u[j] * float(lo[r][j]);
                  for (int j = 0; j < 4; ++j) dot8 += v[j] * float(hi[r][j]);
                  const float term = s[r] * dot8 + sum * b[r];
                  result[t][r] += term;
                }
              }
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 2; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0) y[t * N_SIZE + row + r] = T(value);
          }
        }
        """

    private static func makeShuffle(k: Int, n: Int, rows: Int) -> Window? {
        try? withError { probe in
            // Reuse activations across three rows of the wide GDN bank.
            // Keep the smaller output bank at its original SIMD group count.
            let outputs = k == 2048 ? 3 : 2
            let span = 2 * outputs
            let launch = shuffleKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", rows),
                    ("ROWS", outputs),
                ],
                grid: (32, 2, (n + span - 1) / span), threadGroup: (32, 2, 1),
                outputShapes: [[1, rows, n]], outputDTypes: [.bfloat16])
            try probe.check()
            return Window(rows: rows, launches: [k: launch])
        }
    }

    private static let shuffleKernel = MLXFast.metalKernel(
        name: "qwen4_verify_q8_shuffle",
        inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: shuffleSource, ensureRowContiguous: true)

    // A 2048-column strip has 32 groups. Each lane loads one exact BF16
    // pair per row. In each step, eight lanes need the same 32-bit word.
    // Slide the last strip of rows back into bounds and mask duplicate stores.
    private static let shuffleSource = """
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "packed loads need only scalar alignment");
        static_assert(K_SIZE % 2048 == 0 && N_SIZE >= ROWS, "whole factor strips");
        const uint lane = thread_index_in_simdgroup;
        const uint start = (threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup) * ROWS;
        const uint base = min(start, uint(N_SIZE - ROWS));
        float result[TC][ROWS] = {};
        for (uint strip = 0; strip < K_SIZE; strip += 2048) {
          uint factors[ROWS];
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < ROWS; ++r) {
            const uint gi = (base + r) * (K_SIZE / 64) + strip / 64 + lane;
            factors[r] = as_type<uint>(ushort2(as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
          }
          for (uint step = 0; step < 8; ++step) {
            const uint col = strip + step * 256 + lane * 8;
            const ushort owner = ushort(step * 4 + lane / 8);
            half4 bytes[ROWS][2];
            float s[ROWS], b[ROWS];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < ROWS; ++r) {
              const uint wi = (base + r) * (K_SIZE / 4) + col / 4;
              const uint2 p = uint2(*(const device packed_uint2*)(w + wi));
              bytes[r][0] = half4(as_type<uchar4>(p.x));
              bytes[r][1] = half4(as_type<uchar4>(p.y));
              const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
              s[r] = float(as_type<T>(sb.x));
              b[r] = float(as_type<T>(sb.y));
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              const device packed_ushort4* a = (const device packed_ushort4*)(x + t * K_SIZE + col);
              float sum = 0.0f;
              float dots[ROWS] = {};
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < 2; ++h) {
                const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[h])));
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) {
                  sum += v[j];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < ROWS; ++r) dots[r] += v[j] * float(bytes[r][h][j]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < ROWS; ++r) {
                const float term = s[r] * dots[r] + sum * b[r];
                result[t][r] += term;
              }
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < ROWS; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0 && base + r >= start) y[t * N_SIZE + base + r] = T(value);
          }
        }
        """

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_verify_q8_packed_load",
        inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
        source: source, ensureRowContiguous: true)

    // Keep the two weight fragments live and consume one token at a time.
    // Packed vectors allow views at any native element offset. An unsigned
    // byte fits exactly in half. All multiply-adds and reductions stay float.
    private static let source = """
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "packed loads need only scalar alignment");
        static_assert(K_SIZE % 256 == 0 && N_SIZE % 4 == 0, "whole tiles only");
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.z * 4 + simdgroup_index_in_threadgroup * 2;
        float result[TC][2] = {};
        for (uint k = 0; k < K_SIZE; k += 256) {
          const uint col = k + lane * 8;
          half4 lo[2], hi[2];
          float s[2], b[2];
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 2; ++r) {
            const uint wi = (row + r) * (K_SIZE / 4) + col / 4;
            const uint gi = (row + r) * (K_SIZE / 64) + col / 64;
            const uint2 p = uint2(*(const device packed_uint2*)(w + wi));
            lo[r] = half4(as_type<uchar4>(p.x));
            hi[r] = half4(as_type<uchar4>(p.y));
            s[r] = float(scales[gi]);
            b[r] = float(biases[gi]);
          }
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            const device packed_ushort4* a = (const device packed_ushort4*)(x + t * K_SIZE + col);
            const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
            const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
            float sum = 0.0f;
            for (int j = 0; j < 4; ++j) sum += u[j];
            for (int j = 0; j < 4; ++j) sum += v[j];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; ++r) {
              float dot8 = 0.0f;
              for (int j = 0; j < 4; ++j) dot8 += u[j] * float(lo[r][j]);
              for (int j = 0; j < 4; ++j) dot8 += v[j] * float(hi[r][j]);
              const float term = s[r] * dot8 + sum * b[r];
              result[t][r] += term;
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 2; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0) y[t * N_SIZE + row + r] = T(value);
          }
        }
        """
}
