// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Pack the original 6-bit target head bytes at model load. Reuse the four-row
// verification tile from 9c0b7393 and its MLX arithmetic (Apple Inc., MIT).
// Apply benbuschmann's cb073720 activation preparation to cba9deab's packed bank.
// Neon Strike 1: add cooperative 8-simdgroup TG-staged tiles (<= 9 KB TG memory,
// 0 bank conflicts, 1-row weight unpack for low register pressure, width 1..4).
// DARKBLOOM_QWEN4_PACKED_HEAD=0 keeps the original layout.
// DARKBLOOM_QWEN4_PACKED_HEAD_PREP=0 keeps the original two-way choice.
// DARKBLOOM_QWEN4_PACKED_HEAD_STAGED=0 disables the TG-staged routes.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpPackedHead: @unchecked Sendable {
    private static let n = 248_320
    private static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PACKED_HEAD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let prepEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PACKED_HEAD_PREP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let stagedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PACKED_HEAD_STAGED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct Route {
        let tile: MLXFast.MLXFastKernel.Launch
        let prep: MLXFast.MLXFastKernel.Launch?

        func run(_ x: MLXArray, _ payload: MLXArray) -> [MLXArray] {
            guard let prep else { return tile([x, payload]) }
            guard let terms = prep([x]).first else { return [] }
            return tile([terms, payload])
        }
    }

    private struct Bank {
        // Independent handles pin the original descriptors across parameter updates.
        let sources: [MLXArray]
        let identities: [UInt]
        let stream: StreamOrDevice
        let payload: MLXArray
        let launches: [Int: Route]
    }

    private let lock = NSLock()
    private var checked: Bank?

    private static func identities(_ arrays: [MLXArray]) -> [UInt]? {
        var ids: [UInt] = []
        for array in arrays {
            var id: UInt = 0
            var canCache = false
            guard _mlx_array_constant_cache_identity(&id, &canCache, array.ctx) == 0,
                canCache
            else { return nil }
            ids.append(id)
        }
        return ids
    }

    func apply(_ head: QuantizedLinear, x: MLXArray, biases: MLXArray) -> MLXArray? {
        guard x.ndim == 3, x.dim(0) == 1, x.dim(2) == 2048, x.dtype == .bfloat16,
            head.bits == 6, head.groupSize == 64, head.globalScale == nil,
            let bank = lock.withLock({ checked }), let launch = bank.launches[x.dim(1)],
            bank.stream == .default,
            Self.identities([head.weight, head.scales, biases]) == bank.identities
        else { return nil }
        return launch.run(x, bank.payload).first
    }

    /// Packed 6-bit payload ready for read-only SLC warming on verify windows
    /// (`rows` in `2...4`), or nil when packed head is inactive for this head.
    func warmablePayload(for linear: Linear?, rows: Int) -> MLXArray? {
        guard rows >= 2,
            let head = linear as? QuantizedLinear,
            head.bits == 6, head.groupSize == 64, head.globalScale == nil,
            let biases = head.biases,
            let bank = lock.withLock({ checked }),
            bank.launches[rows] != nil,
            bank.stream == .default,
            Self.identities([head.weight, head.scales, biases]) == bank.identities
        else { return nil }
        return bank.payload
    }

    /// Compare every unmasked logit with the promoted target projection.
    /// Only publish successful widths, and never evaluate while holding the lock.
    func prepare(_ linear: Linear) {
        lock.withLock { checked = nil }
        guard Self.enabled, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpTileQMV.enabledInProcess,
            !Qwen4ExpTileR4.enabledBanks.contains(.head),
            let head = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: head)) == ObjectIdentifier(QuantizedLinear.self),
            head.mode == .affine, head.bits == 6, head.groupSize == 64,
            head.bias == nil, head.globalScale == nil, let biases = head.biases,
            head.weight.dtype == .uint32, head.weight.shape == [Self.n, 384],
            head.scales.dtype == .bfloat16, head.scales.shape == [Self.n, 32],
            biases.dtype == .bfloat16, biases.shape == head.scales.shape
        else { return }

        let sources = [head.weight, head.scales, biases].map { array -> MLXArray in
            var copy = mlx_array_new()
            mlx_array_set(&copy, array.ctx)
            return MLXArray(copy)
        }
        guard let ids = Self.identities(sources) else { return }
        let stream = StreamOrDevice.default
        let bank: Bank? = try? withError { error -> Bank? in
            guard let payload = Self.pack(
                sources, grid: (32, 8, Self.n / 4), threadGroup: (32, 8, 1),
                outputShapes: [[Self.n / 4, 1664]], outputDTypes: [.uint32]
            ).first else { return nil }
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(payload)
            func stock(_ x: MLXArray, tile: Bool = true) -> MLXArray? {
                Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: sources[0], scales: sources[1], biases: sources[2],
                    bits: 6, groupSize: 64, multiToken: tile,
                    multiTokenRows: Qwen4ExpMultirowHead.rowsPerSimdgroup, tile: tile)
            }
            var launches: [Int: Route] = [:]
            var stagedLabels: [String] = []
            let rowRange = Self.stagedEnabled ? (1 ... 4) : (2 ... 4)
            for rows in rowRange {
                let useTile = rows > 1
                var inputs = [MLXArray]()
                var direct: Route?
                var faster = false
                if rows >= 2 {
                    let tile = Self.tile.prepare(
                        template: [("T", DType.bfloat16), ("TC", rows), ("N_SIZE", Self.n)],
                        grid: (32, 2, Self.n / 8), threadGroup: (32, 2, 1),
                        outputShapes: [[1, rows, Self.n]], outputDTypes: [.bfloat16])
                    try error.check()
                    direct = Route(tile: tile, prep: nil)
                }
                for (i, scale) in [Float(0.5), 4, 0.01].enumerated() {
                    let x = (MLXRandom.normal(
                        [1, rows, 2048], key: MLXRandom.key(UInt64(0x4844_3600 + 16 * rows + i)))
                        * scale).asType(.bfloat16)
                    guard let reference = stock(x, tile: useTile) else { break }
                    if let direct {
                        guard let result = direct.run(x, payload).first,
                            result.shape == reference.shape, result.dtype == reference.dtype
                        else { break }
                        try error.check()
                        let same = all(result.view(dtype: .uint16) .== reference.view(dtype: .uint16))
                        try error.check()
                        try checkedEval(same)
                        guard same.item(Bool.self) else { break }
                    }
                    inputs.append(x)
                }
                guard inputs.count == 3 else { continue }
                func wins(_ candidate: Route, over baseline: Route?, _ label: String) throws -> Bool {
                    try Qwen4ExpKernelChoice.preferAlternative(label, outputs: 1) { alternative, i in
                        let x = inputs[i]
                        if alternative { return candidate.run(x, payload) }
                        if let baseline { return baseline.run(x, payload) }
                        guard let ref = stock(x, tile: useTile) else { return [] }
                        return [ref]
                    }
                }
                func verifies(_ candidate: Route) throws -> Bool {
                    for x in inputs {
                        guard let y = candidate.run(x, payload).first,
                            let reference = stock(x, tile: useTile)
                        else { return false }
                        try error.check()
                        guard y.shape == [1, rows, Self.n], y.dtype == .bfloat16,
                            reference.shape == y.shape, reference.dtype == y.dtype
                        else { return false }
                        let bits = y.view(dtype: .uint16)
                        let same = all(bits .== reference.view(dtype: .uint16))
                        if rows == 1 {
                            try error.check()
                            try checkedEval(same)
                            guard same.item(Bool.self) else { return false }
                            continue
                        }
                        var singles = [MLXArray]()
                        for t in 0 ..< rows {
                            guard let single = stock(x[0..., t ..< t + 1, 0...], tile: false)
                            else { return false }
                            try error.check()
                            guard single.shape == [1, 1, Self.n], single.dtype == y.dtype
                            else { return false }
                            singles.append(single)
                        }
                        let serial = all(bits .== concatenated(singles, axis: 1).view(dtype: .uint16))
                        try error.check()
                        try checkedEval([same, serial])
                        guard same.item(Bool.self), serial.item(Bool.self) else { return false }
                    }
                    return true
                }
                let label = "6-bit head rows=\(rows)"
                if let direct {
                    faster = try wins(direct, over: nil, label)
                    try error.check()
                    if faster { launches[rows] = direct }
                }
                if rows >= 2, Self.prepEnabled, let direct {
                    // Isolate failures of the optional route from the existing choice.
                    let selected = try? withError { probe -> Route? in
                        let prep = Self.prep.prepare(
                            grid: (32, 8, rows), threadGroup: (32, 1, 1),
                            outputShapes: [[rows, 8, 288]], outputDTypes: [.float32])
                        try probe.check()
                        let candidate = Route(tile: direct.tile, prep: prep)
                        guard try verifies(candidate) else { return nil }
                        // First beat the incumbent, then the other exact route too
                        // in case the original race retained stock on a near tie.
                        for packed in [faster, !faster] {
                            let opponent = packed ? "packed" : "stock"
                            let won = try wins(
                                candidate, over: packed ? direct : nil, "\(label) prep vs \(opponent)")
                            try probe.check()
                            guard won else { return nil }
                        }
                        return candidate
                    }
                    if let selected { launches[rows] = selected }
                }

                guard Self.stagedEnabled else { continue }
                let chunks = rows == 1 ? [8, 4] : (rows == 2 ? [4, 1] : [2, 1])
                var stagedPick: (route: Route, desc: String)?
                for chunk in chunks {
                    let tileStaged = Self.stagedTile.prepare(
                        template: [
                            ("T", DType.bfloat16), ("TC", rows),
                            ("CHUNK", chunk), ("N_SIZE", Self.n),
                        ],
                        grid: (32, 8, Self.n / 32), threadGroup: (32, 8, 1),
                        outputShapes: [[1, rows, Self.n]], outputDTypes: [.bfloat16])
                    try error.check()
                    var candidates: [(route: Route, desc: String)] = [
                        (Route(tile: tileStaged, prep: nil), "c\(chunk)-direct")
                    ]
                    if Self.prepEnabled, rows >= 2 {
                        let prepStaged = Self.prepStaged.prepare(
                            template: [("TC", rows)],
                            grid: (32, 8, rows), threadGroup: (32, 1, 1),
                            outputShapes: [[8, rows, 288]], outputDTypes: [.float32])
                        try error.check()
                        candidates.append((Route(tile: tileStaged, prep: prepStaged), "c\(chunk)-prep"))
                    }
                    for item in candidates {
                        let ok = (try? verifies(item.route)) ?? false
                        guard ok else { continue }
                        let incumbent = launches[rows]
                        let incumbentName = incumbent == nil
                            ? "stock"
                            : (stagedPick != nil ? stagedPick!.desc : "incumbent")
                        let wonIncumbent = (try? wins(
                            item.route, over: incumbent,
                            "\(label) staged-\(item.desc) vs \(incumbentName)")) ?? false
                        guard wonIncumbent else { continue }
                        if incumbent != nil {
                            let wonStock = (try? wins(
                                item.route, over: nil, "\(label) staged-\(item.desc) vs stock")) ?? false
                            guard wonStock else { continue }
                        }
                        launches[rows] = item.route
                        stagedPick = item
                    }
                }
                if let stagedPick {
                    stagedLabels.append("\(rows):\(stagedPick.desc)")
                }
            }
            guard !launches.isEmpty else { return nil }
            if !stagedLabels.isEmpty {
                FileHandle.standardError.write(
                    Data("[qwen4-packed-head] staged active \(stagedLabels)\n".utf8))
            }
            return Bank(
                sources: sources, identities: ids, stream: stream,
                payload: payload, launches: launches)
        }
        lock.withLock { checked = bank }
        let widths = bank?.launches.keys.sorted() ?? []
        let prepared = widths.filter { bank?.launches[$0]?.prep != nil }
        FileHandle.standardError.write(
            Data("[qwen4-packed-head] selected widths \(widths), prepared inputs \(prepared)\n".utf8))
    }

    private static let pack = MLXFast.metalKernel(
        name: "qwen4_pack_head_6bit",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packSource, ensureRowContiguous: true)

    private static let prep = MLXFast.metalKernel(
        name: "qwen4_packed_head_prep",
        inputNames: ["x"], outputNames: ["terms"],
        source: prepSource, header: dotHeader, ensureRowContiguous: true)

    private static let prepStaged = MLXFast.metalKernel(
        name: "qwen4_packed_head_prep_staged",
        inputNames: ["x"], outputNames: ["terms"],
        source: prepStagedSource, header: dotHeader, ensureRowContiguous: true)

    private static func makeTileKernel(name: String, source: String) -> MLXFast.MLXFastKernel {
        // The `TC x 4` closing sums by `Qwen4ExpLaneSums`: lane i < 4 TC
        // receives sum i and stores it (lane 0 stored all of them). The same
        // bits; every width is compared with the stock route at load.
        let summed = Qwen4ExpLaneSums.on("head")
            ? Qwen4ExpLaneSums.replacingMatches(
                source,
                #"_Pragma\("clang loop unroll\(full\)"\)\s*for \(int t = 0; t < TC; \+\+t\) \{\s*"#
                    + #"_Pragma\("clang loop unroll\(full\)"\)\s*for \(int r = 0; r < 4; \+\+r\) \{\s*"#
                    + #"const float value = simd_sum\(result\[t\]\[r\]\);\s*"#
                    + #"if \(lane == 0\) y\[t \* N_SIZE \+ tile \* 4 \+ r\] = T\(value\);\s*\}\s*\}"#,
                """
                {
                  constexpr int NV = TC * 4;
                  constexpr int NP = NV <= 4 ? 4 : (NV <= 8 ? 8 : 16);
                  static_assert(NV <= 16, "lane sums: at most 16 values");
                  float flat[NP];
                  _Pragma("clang loop unroll(full)")
                  for (int i = 0; i < NP; ++i) flat[i] = i < NV ? result[i / 4][i % 4] : 0.0f;
                  const float value = qwen4_lane_sum<NP>(flat, lane);
                  if (lane < uint(NV)) y[(lane / 4u) * N_SIZE + tile * 4 + lane % 4u] = T(value);
                }
                """, count: 1) : nil
        if Qwen4ExpLaneSums.on("head") {
            Qwen4ExpLaneSums.report(name, applied: summed != nil)
        }
        return MLXFast.metalKernel(
            name: name,
            inputNames: ["x", "bank"], outputNames: ["y"],
            source: summed ?? source,
            header: summed == nil ? dotHeader : dotHeader + Qwen4ExpLaneSums.header,
            ensureRowContiguous: true)
    }

    private static let tile: MLXFast.MLXFastKernel =
        makeTileKernel(name: "qwen4_packed_head_r4", source: tileSource)

    private static let stagedTile: MLXFast.MLXFastKernel =
        makeTileKernel(name: "qwen4_packed_head_staged_r4", source: tileStagedSource)

    // Each four-row tile has eight 768-byte payloads, then 512 bytes of factors.
    // One lane's uint4 and ushort4 contain bytes 0...3 and 4...5 for all four rows.
    // Putting the factors last keeps every payload at a 256-byte offset.
    private static let packSource = """
        const uint lane = thread_position_in_grid.x;
        const uint block = thread_position_in_grid.y;
        const uint tile = thread_position_in_grid.z;
        device uint* base = bank + tile * 1664;
        device uint* p = base + block * 192;
        const device ushort* src = (const device ushort*)w
            + tile * 4 * 768 + block * 96 + lane * 3;
        uint4 first;
        ushort4 last;
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768;
          first[r] = as_type<uint>(ushort2(v[0], v[1]));
          last[r] = v[2];
        }
        ((device uint4*)p)[lane] = first;
        ((device ushort4*)(p + 128))[lane] = last;
        if (lane < 16) {
          const uint index = (tile * 4 + lane % 4) * 32 + block * 4 + lane / 4;
          base[1536 + block * 16 + lane] = as_type<uint>(ushort2(
              as_type<ushort>(scales[index]), as_type<ushort>(biases[index])));
        }
        """

    // One 256-column block has 32 pairs of float4 and 32 contiguous lane sums.
    private static let prepSource = """
        const uint lane = thread_position_in_grid.x;
        const uint block = thread_position_in_grid.z * 8 + thread_position_in_grid.y;
        device float* p = terms + block * 288;
        float xt[8];
        p[256 + lane] = load_head_input(x, block, lane, xt);
        device float4* v = (device float4*)p + 2 * lane;
        v[0] = float4(xt[0], xt[1], xt[2], xt[3]);
        v[1] = float4(xt[4], xt[5], xt[6], xt[7]);
        """

    // SOA [8, TC, 9, 32] prep for coalesced TG staging in tileStagedSource.
    private static let prepStagedSource = """
        const uint lane = thread_position_in_grid.x;
        const uint k = thread_position_in_grid.y;
        const uint t = thread_position_in_grid.z;
        device float* p = terms + (k * uint(TC) + t) * 288;
        float xt[8];
        p[256 + lane] = load_head_input(x, t * 8 + k, lane, xt);
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 8; ++i) {
          p[i * 32 + lane] = xt[i];
        }
        """

    // Qwen4ExpAffineQMV and TileR4 specialized to two 6-bit packs.
    // MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.
    private static let dotHeader = """
        using namespace metal;

        template <typename T>
        inline float load_head_input(const device T* src, uint block, uint lane, thread float* xt) {
            const device T* x = src + block * 256 + lane * 8;
            float sum = 0.0f;
            for (int i = 0; i < 8; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
            return sum;
        }

        // MLX specializes the same tile launch on the input dtype. Only the
        // temporary FP32 buffer uses this overload. Factors and output stay T.
        inline float load_head_input(const device float* src, uint block, uint lane, thread float* xt) {
            const device float* p = src + block * 288;
            const device float4* v = (const device float4*)p + 2 * lane;
            const float4 a = v[0], b = v[1];
            xt[0] = a.x; xt[1] = a.y; xt[2] = a.z; xt[3] = a.w;
            xt[4] = b.x; xt[5] = b.y; xt[6] = b.z; xt[7] = b.w;
            return p[256 + lane];
        }

        template <typename T>
        inline void stage_head_input(const device T* src, uint k, uint t, uint tc, uint lane,
                                     threadgroup float* dst) {
            (void)tc;
            const device T* xp = src + (t * 8 + k) * 256 + lane * 8;
            float sum = 0.0f;
            for (int i = 0; i < 8; i += 4) {
                sum += xp[i] + xp[i + 1] + xp[i + 2] + xp[i + 3];
                dst[i * 32 + lane] = xp[i];
                dst[(i + 1) * 32 + lane] = xp[i + 1] / 64.0f;
                dst[(i + 2) * 32 + lane] = xp[i + 2] / 16.0f;
                dst[(i + 3) * 32 + lane] = xp[i + 3] / 4.0f;
            }
            dst[256 + lane] = sum;
        }

        inline void stage_head_input(const device float* src, uint k, uint t, uint tc, uint lane,
                                     threadgroup float* dst) {
            const device float* p = src + (k * tc + t) * 288;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 9; ++i) {
                dst[i * 32 + lane] = p[i * 32 + lane];
            }
        }

        inline float head_dot(const thread float* wf, const thread float* xt,
                              float scale, float bias, float sum) {
            float accum = 0.0f;
            for (int i = 0; i < 2; ++i) {
                const thread float* x4 = xt + 4 * i;
                const thread float* w6 = wf + 6 * i;
                accum += w6[0] * x4[0];
                accum += w6[1] * x4[1];
                accum += w6[2] * (x4[1] * 256.0f);
                accum += w6[3] * x4[2];
                accum += w6[4] * (x4[2] * 256.0f);
                accum += w6[5] * x4[3];
            }
            return scale * accum + sum * bias;
        }
        """

    private static let tileSource = """
        const uint tile = threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint* base = bank + tile * 1664;
        float result[TC][4] = {};
        for (int k = 0; k < 8; ++k) {
          const device uint* p = base + k * 192;
          const uint4 first = ((const device uint4*)p)[lane];
          const ushort4 last = ((const device ushort4*)(p + 128))[lane];
          const uint4 factors = ((const device uint4*)(base + 1536))[k * 4 + lane / 8];
          float xv[TC][8];
          float sums[TC];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            sums[t] = load_head_input(x, t * 8 + k, lane, xv[t]);
          }
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            // The twelve original fragments in qmv_unpack<8, 6> order.
            const uchar4 a = as_type<uchar4>(first[r]);
            const uchar2 b = as_type<uchar2>(last[r]);
            float wf[12];
            wf[0] = a.x & 0x3f;
            wf[1] = a.x & 0xc0;
            wf[2] = a.y & 0x0f;
            wf[3] = a.y & 0xf0;
            wf[4] = a.z & 0x03;
            wf[5] = a.z & 0xfc;
            wf[6] = a.w & 0x3f;
            wf[7] = a.w & 0xc0;
            wf[8] = b.x & 0x0f;
            wf[9] = b.x & 0xf0;
            wf[10] = b.y & 0x03;
            wf[11] = b.y & 0xfc;
            const ushort2 pair = as_type<ushort2>(factors[r]);
            const float s = float(as_type<T>(pair.x));
            const float bias = float(as_type<T>(pair.y));
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              result[t][r] += head_dot(wf, xv[t], s, bias, sums[t]);
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0) y[t * N_SIZE + tile * 4 + r] = T(value);
          }
        }
        """

    private static let tileStagedSource = """
        const uint simd = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tile = threadgroup_position_in_grid.z * 8 + simd;
        const device uint* base = bank + tile * 1664;
        threadgroup float tg_x[CHUNK * TC][9][32];
        float result[TC][4] = {};
        for (int kb = 0; kb < 8; kb += CHUNK) {
          if (kb > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          for (uint s = simd; s < uint(CHUNK * TC); s += 8) {
            const uint c = s / uint(TC);
            const uint t = s % uint(TC);
            stage_head_input(x, uint(kb) + c, t, uint(TC), lane, &tg_x[s][0][0]);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (int c = 0; c < CHUNK; ++c) {
            const int k = kb + c;
            const device uint* p = base + k * 192;
            const uint4 first = ((const device uint4*)p)[lane];
            const ushort4 last = ((const device ushort4*)(p + 128))[lane];
            const uint4 factors = ((const device uint4*)(base + 1536))[k * 4 + lane / 8];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 4; ++r) {
              const uchar4 a = as_type<uchar4>(first[r]);
              const uchar2 b = as_type<uchar2>(last[r]);
              float wf[12];
              wf[0] = a.x & 0x3f;
              wf[1] = a.x & 0xc0;
              wf[2] = a.y & 0x0f;
              wf[3] = a.y & 0xf0;
              wf[4] = a.z & 0x03;
              wf[5] = a.z & 0xfc;
              wf[6] = a.w & 0x3f;
              wf[7] = a.w & 0xc0;
              wf[8] = b.x & 0x0f;
              wf[9] = b.x & 0xf0;
              wf[10] = b.y & 0x03;
              wf[11] = b.y & 0xfc;
              const ushort2 pair = as_type<ushort2>(factors[r]);
              const float s = float(as_type<T>(pair.x));
              const float bias = float(as_type<T>(pair.y));
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                const uint slice = uint(c * TC + t);
                const float x1 = tg_x[slice][1][lane];
                const float x2 = tg_x[slice][2][lane];
                const float x5 = tg_x[slice][5][lane];
                const float x6 = tg_x[slice][6][lane];
                float accum = 0.0f;
                accum += wf[0] * tg_x[slice][0][lane];
                accum += wf[1] * x1;
                accum += wf[2] * (x1 * 256.0f);
                accum += wf[3] * x2;
                accum += wf[4] * (x2 * 256.0f);
                accum += wf[5] * tg_x[slice][3][lane];
                accum += wf[6] * tg_x[slice][4][lane];
                accum += wf[7] * x5;
                accum += wf[8] * (x5 * 256.0f);
                accum += wf[9] * x6;
                accum += wf[10] * (x6 * 256.0f);
                accum += wf[11] * tg_x[slice][7][lane];
                result[t][r] += s * accum + tg_x[slice][8][lane] * bias;
              }
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0) y[t * N_SIZE + tile * 4 + r] = T(value);
          }
        }
        """
}
