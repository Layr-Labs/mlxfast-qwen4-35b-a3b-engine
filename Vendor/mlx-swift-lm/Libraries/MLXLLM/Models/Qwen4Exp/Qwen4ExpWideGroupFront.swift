// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Grouped MoE front (gate_up) for the wide verify windows (16..32 rows). The
// stock wide front (`Qwen4ExpExpertFront.wideWindowsLaunch`) runs one
// threadgroup per (token, expert, tile): every routed slot re-reads and
// re-decodes its expert's 4-bit gate/up rows, and the shared expert is read per
// token. Here the 8 * rows slots are bucketed by expert with the same packet
// route as `Qwen4ExpWideGroupTail`; each packet of at most four slots of one
// expert loads and decodes the expert's gate/up weight words once and applies
// them to every slot of the packet. The shared expert and router tiles are the
// stock wide front's own launches (`Qwen4ExpExpertFront.wideSharedLaunch`), and
// the router uses a fixed eight-rank merge for each complete row.
//
// Every per-lane expression, the dot product order and the lane-sum butterfly
// are the stock ones, so the output is bit-identical; it is bit-checked against
// the stock wide front at load and falls back on any difference. The grouped
// front is raced against the stock front on real banks and selected only when
// it wins.
//
// Kill switch: `DARKBLOOM_QWEN4_WIDE_GROUPED_FRONT=0`.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpWideGroupFront {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_GROUPED_FRONT")

    /// `DARKBLOOM_QWEN4_WIDE_SHARED_FOUR=0`: the stock shared tiles, which read
    /// the shared expert's weights once per token.
    static let sharedFourEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_SHARED_FOUR")
    /// `DARKBLOOM_QWEN4_WIDE_SHARED_LATE=1`: run those tiles beside the packets
    /// instead of beside the router.
    static let sharedLate =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_SHARED_LATE"] == "1"

    /// `DARKBLOOM_QWEN4_WIDE_SHARED_SUM8=0`: disable piggybacked `sums8` + multi-SG shared front.
    static let sharedSum8Enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_SHARED_SUM8")

    // Both shared front projections use 128-channel affine blocks. Repeat each
    // BF16 parameter for its two adjacent half-blocks and keep the original
    // eight-column dot products, including the 256-column stride on K.
    struct SharedBank {
        typealias Matrix = Qwen4ExpWideWindow.MatrixBank
        struct Pair: Hashable {
            let gate: Matrix.Key
            let up: Matrix.Key
        }

        private let stream: StreamOrDevice
        private let snapshots: [MLXArray]
        private let fronts: [Pair: [MLXArray]]
        private let expanded: [Pair: [MLXArray]]

        // The packed table alternates K positions in the two bytes of each
        // halfword. Expand only the unsigned codes. All codes are exactly
        // representable in BF16. Keep both affine terms after the dot.
        static let expandGate = MLXFast.metalKernel(
            name: "qwen4_shared_gate_codes", inputNames: ["w"], outputNames: ["z"],
            source: """
                const uint i = thread_position_in_grid.x;
                const uchar4 codes = as_type<uchar4>(w[i]);
                const uint lo = as_type<uint>(bfloat2(codes.xz));
                const uint hi = as_type<uint>(bfloat2(codes.yw));
                *(device uint2*)(z + 2u*i) = uint2(lo, hi);
                """, header: "using namespace metal;\n", ensureRowContiguous: true)

        private static func expand(_ source: [Pair: [MLXArray]], cap: Int) -> [Pair: [MLXArray]] {
            let count = 1024 * 2048
            guard !source.isEmpty, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SHARED_GATE_TILES"),
                Memory.activeMemory + (source.count + 4) * count * 2 <= cap / 10 * 8
            else { return [:] }
            return (try? withError { error -> [Pair: [MLXArray]] in
                let launch = expandGate.prepare(
                    template: [], grid: (count / 4, 1, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[count / 2]], outputDTypes: [.uint32])
                var result = [Pair: [MLXArray]]()
                for (key, pair) in source {
                    guard pair.count == 2, pair[0].dtype == .uint32, pair[0].size == count / 4,
                        let codes = launch([pair[0]]).first else { return [:] }
                    try checkedEval(codes)
                    result[key] = [codes, pair[1]]
                }
                try error.check()
                return result
            }) ?? [:]
        }

        static func prepare(_ blocks: [Qwen35SparseMoeBlock]) -> SharedBank? {
            guard (3 ... 64).contains(blocks.count), Device.defaultDevice().deviceType == .gpu,
                Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SHARED_FRAGMENTS"),
                Matrix.verifiedOrder() else { return nil }
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
            guard Memory.activeMemory + (blocks.count + 4) * 2 * 1024 * 1088 <= cap / 10 * 8
            else { return nil }
            return try? withError { error -> SharedBank? in
                let stream = StreamOrDevice.default
                var snapshots = [MLXArray]()
                var fronts = [Pair: [MLXArray]]()
                func packer(_ k: Int, _ n: Int) -> Launch {
                    Matrix.weightPack.prepare(
                        template: [("K", k)], grid: (n * k / 32, 1, 1), threadGroup: (128, 1, 1),
                        outputShapes: [[n * k / 4], [n * k / 64]], outputDTypes: [.uint32, .uint32])
                }
                let packBoth = packer(2048, 1024)
                func inspect(_ layer: Linear, k: Int, n: Int) -> (Matrix.Key, [MLXArray])? {
                    guard let q = Qwen4ExpMoEDecodeFolds.qmvPacking(layer, rows: 4),
                        q.bits == 8, q.groupSize == 128,
                        q.weight.shape == [n, k / 4], q.weight.dtype == .uint32,
                        q.scales.shape == [n, k / 128], q.scales.dtype == .bfloat16,
                        q.biases.shape == q.scales.shape, q.biases.dtype == .bfloat16,
                        let key = Matrix.key(q.weight, q.scales, q.biases)
                    else { return nil }
                    let original = [q.weight, q.scales, q.biases]
                    // Retaining the current MLX descriptors prevents an input
                    // from being recycled while a plan still uses its identity.
                    for input in original {
                        var item = mlx_array_new()
                        guard mlx_array_set(&item, input.ctx) == 0 else {
                            mlx_array_free(item)
                            return nil
                        }
                        snapshots.append(MLXArray(item))
                    }
                    return (key, original)
                }
                func duplicate(_ a: MLXArray) -> MLXArray {
                    stacked([a, a], axis: 2).reshaped(a.dim(0), a.dim(1) * 2)
                }
                for block in blocks {
                    let shared = block.sharedExpert
                    guard let (gk, g) = inspect(shared.gateProj, k: 2048, n: 512),
                        let (uk, u) = inspect(shared.upProj, k: 2048, n: 512)
                    else { return nil }
                    // Neighboring output columns of the matrix instruction
                    // belong to gate and up respectively, for one hidden unit.
                    let pair = Pair(gate: gk, up: uk)
                    if fronts[pair] == nil {
                        func join(_ i: Int) -> MLXArray {
                            stacked([g[i], u[i]], axis: 1).reshaped(1024, g[i].dim(1))
                        }
                        let both = packBoth([join(0), duplicate(join(1)), duplicate(join(2))])
                        guard both.count == 2 else { return nil }
                        try checkedEval(both)
                        fronts[pair] = both
                    }
                }
                try error.check()
                return SharedBank(stream: stream, snapshots: snapshots, fronts: fronts,
                    expanded: expand(fronts, cap: cap))
            }
        }

        struct Front {
            let bank: SharedBank
            let launch: Launch
            let useExpanded: Bool
            var bound: [MLXArray]? = nil

            func lookup(_ a: [MLXArray]) -> [MLXArray]? {
                guard bank.stream == .default, a.count == 6,
                    let gate = Matrix.key(a[0], a[1], a[2]), let up = Matrix.key(a[3], a[4], a[5])
                else { return nil }
                let key = Pair(gate: gate, up: up)
                return useExpanded ? bank.expanded[key] : bank.fronts[key]
            }

            func apply(_ x: MLXArray, sums: MLXArray, inputs a: [MLXArray]) -> [MLXArray]? {
                guard bank.stream == .default, a.count == 14,
                    let pair = bound ?? lookup(Array(a[1 ..< 7]))
                else { return nil }
                let out = launch([x, sums, pair[0], pair[1], a[7], a[8], a[9]])
                return out.count == 2 ? out : nil
            }
        }

        func front(_ rows: Int, useExpanded: Bool = false) -> Front? {
            if useExpanded && (expanded.isEmpty || rows < 96) { return nil }
            guard rows >= 24, rows <= 128, rows % 8 == 0,
                let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
            let p = rows % 16 == 0 ? 2 : (rows == 24 ? 3 : 1), q = 4 / p
            let header = "#include <metal_simdgroup_matrix>\n" + base + "\n"
                + Qwen4ExpLaneSums.header + "\n#define SHARED_FRONT_FRAGMENTS 1\n"
            let kernel = MLXFast.metalKernel(
                name: useExpanded ? "qwen4_paired_shared_gate" : "qwen4_shared_front_fragments",
                inputNames: ["x", "sums", "w", "params", "w_l", "s_l", "b_l"],
                outputNames: ["y", "yl"], source: useExpanded ? Matrix.sharedGateSource : Matrix.dotSource,
                header: header + (useExpanded ? "#define SHARED_GATE_EXPANDED 1\n" : ""),
                ensureRowContiguous: true)
            let ppt = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
            let jobs = rows / 8 + (useExpanded ? (rows / 8) * 32 : (rows / (p * 8)) * (1024 / (q * 8)))
            var args: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("PPT2", ppt), ("W", rows), ("K", 2048), ("N", 1024),
            ]
            if !useExpanded { args += [("P", p), ("Q", q)] }
            let launch = kernel.prepare(
                template: args,
                grid: (32, 8 * jobs, 1), threadGroup: (32, 8, 1),
                outputShapes: [[1, rows, 512], [1, rows, 1]], outputDTypes: [.bfloat16, .bfloat16])
            return Front(bank: self, launch: launch, useExpanded: useExpanded)
        }

    }

    struct Launches {
        let router: Launch
        let route: Launch
        let shared: Launch
        /// `[y, yl]` with four tokens per weight read; nil: `shared`.
        var sharedFour: Launch?
        /// `[y, yl]` consuming `prep`'s 8-column `sums8` with multi-SG row striping.
        var sharedFourSum8: Launch?
        var sharedMatrix: SharedBank.Front? = nil
        var prep: Launch
        let proj: Launch
        let rows: Int
        let packetBand: Int
        var paired: (projection: Launch, bank: Coefficients)?
        var lift: Launch? = nil
    }

    /// The four scale/bias pairs consumed at one position of a packet tile,
    /// in gate0, gate1, up0, up1 order. The original nibbles stay in place.
    /// Cache only constant descriptors and keep independent context snapshots.
    struct Coefficients {
        struct Key: Hashable {
            let scale: UInt
            let bias: UInt
        }
        private let stream: StreamOrDevice
        private let snapshots: [MLXArray]
        private let entries: [Key: MLXArray]

        private static func key(_ scale: MLXArray, _ bias: MLXArray) -> Key? {
            var s: UInt = 0, b: UInt = 0, ok = false
            guard _mlx_array_constant_cache_identity(&s, &ok, scale.ctx) == 0, ok,
                _mlx_array_constant_cache_identity(&b, &ok, bias.ctx) == 0, ok
            else { return nil }
            return Key(scale: s, bias: b)
        }

        func lookup(_ scale: MLXArray, _ bias: MLXArray) -> MLXArray? {
            guard stream == .default, let id = Self.key(scale, bias) else { return nil }
            return entries[id]
        }

        /// `lookup` that also answers inside a compiled trace, where `key`
        /// always declines (the C call reports "not cacheable" while tracing).
        /// Read-only, so that report does not matter here: `snapshots` retains
        /// every packed source, hence an equal id is that same constant.
        func lookupInTrace(_ scale: MLXArray, _ bias: MLXArray) -> MLXArray? {
            if let table = lookup(scale, bias) { return table }
            guard Qwen4ExpWideGroupFront.tableInTrace, stream == .default else { return nil }
            var s: UInt = 0, b: UInt = 0, ok = false
            guard _mlx_array_constant_cache_identity(&s, &ok, scale.ctx) == 0,
                _mlx_array_constant_cache_identity(&b, &ok, bias.ctx) == 0
            else { return nil }
            return entries[Key(scale: s, bias: b)]
        }

        /// One 128-byte strip covers all affine parameters for an 8x256
        /// Q8 weight tile. Reuse it across verify widths on the same stream.
        static func packQ8(
            _ all: [(QuantizedLinear, MLXArray)], k: Int, n: Int
        ) throws -> Coefficients? {
            guard k == 2048, n == 12_352 || n == 8192, !all.isEmpty, all.count <= 64,
                Device.defaultDevice().deviceType == .gpu else { return nil }
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
            guard Memory.activeMemory + (all.count + 4) * n * (k / 64) * 4 <= cap / 10 * 8 else { return nil }
            let stream = StreamOrDevice.default
            var entries = [Key: MLXArray]()
            var snapshots = [MLXArray]()
            for (q, bias) in all {
                let scale = q.scales
                guard q.bits == 8, q.groupSize == 64, q.mode == .affine,
                    scale.shape == [n, k / 64], bias.shape == scale.shape,
                    scale.dtype == .bfloat16, bias.dtype == .bfloat16,
                    let id = key(scale, bias) else { return nil }
                if entries[id] != nil { continue }
                for source in [scale, bias] {
                    var context = mlx_array_new()
                    guard mlx_array_set(&context, source.ctx) == 0 else {
                        mlx_array_free(context)
                        return nil
                    }
                    snapshots.append(MLXArray(context))
                }
                let table = stacked([scale, bias], axis: -1)
                    .view(dtype: .uint32).reshaped(n / 8, 8, k / 256, 4)
                    .transposed(0, 2, 1, 3).contiguous()
                try checkedEval(table)
                entries[id] = table
            }
            return Coefficients(stream: stream, snapshots: snapshots, entries: entries)
        }

        static func pack(_ banks: [[MLXArray]], reusing sample: Coefficients? = nil) throws -> Coefficients? {
            // 32 MiB per layer, shared by all widths. Reserve room for temporaries.
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
            guard !banks.isEmpty, banks.count <= 64, Device.defaultDevice().deviceType == .gpu,
                Memory.activeMemory + (banks.count + 8) * (32 << 20) <= cap / 10 * 8
            else { return nil }
            let stream = StreamOrDevice.default
            var entries: [Key: MLXArray] = [:]
            var snapshots = [MLXArray]()
            for bank in banks {
                guard bank.count == 12 else { return nil }
                let scale = bank[10], bias = bank[11]
                guard scale.shape == [256, 1024, 32], bias.shape == scale.shape,
                    scale.dtype == .bfloat16, bias.dtype == .bfloat16,
                    let id = key(scale, bias) else { return nil }
                if entries[id] != nil { continue }
                for source in [scale, bias] {
                    var context = mlx_array_new()
                    guard mlx_array_set(&context, source.ctx) == 0 else {
                        mlx_array_free(context)
                        return nil
                    }
                    snapshots.append(MLXArray(context))
                }
                if let packed = sample?.lookup(scale, bias) {
                    entries[id] = packed
                    continue
                }
                // [expert, gate/up, row pair, row in pair, K strip, group, scale/bias]
                let packed = stacked([scale, bias], axis: -1)
                    .reshaped([256, 2, 256, 2, 4, 8, 2])
                    .transposed(0, 2, 4, 5, 1, 3, 6).contiguous()
                try checkedEval(packed)
                entries[id] = packed
            }
            return Coefficients(stream: stream, snapshots: snapshots, entries: entries)
        }
    }

    /// The selected coefficient table also serves the compiled decode trace.
    /// `0`: a trace misses the table and runs the native kernel.
    static let tableInTrace =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_GF_TABLE_TRACE"] != "0"

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Launches]()
    nonisolated(unsafe) private static var projectionReports = Set<String>()

    /// Once per width and outcome: which projection a launch really built,
    /// as opposed to what was installed at load.
    private static func reportProjection(_ rows: Int, _ text: String) {
        if lock.withLock({ projectionReports.insert("\(rows) \(text)").inserted }) {
            report(rows, "projection launched: \(text)")
        }
    }

    /// The grouped launches serving `rows` rows, if selected at load.
    static func served(rows: Int) -> Launches? { lock.withLock { selected[rows] } }

    static func drop(rows: Int) -> Bool { lock.withLock { selected.removeValue(forKey: rows) != nil } }

    private static let routerKernel: MLXFast.MLXFastKernel? = {
        guard let route = Qwen4ExpExpertFront.wideScalarRouteSource(),
            let header = Qwen4ExpExpertFront.wideLanesHeader()
        else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_wide_group_front_router",
            inputNames: ["logits"], outputNames: ["ids_out", "scores_out"],
            source: """
                const uint b_idx = threadgroup_position_in_grid.y;
                const uint sg = 0;
                const uint lane = thread_index_in_simdgroup;
                const int t = 0;
                const int k = 0;
                \(route)
                """,
            header: header, ensureRowContiguous: true)
    }()

    // The ordinary input already divides successive values by 1,16,256,4096.
    // Lift each by 2^24, with an additional factor of 256 on the last two.
    // Half subnormals encode the low and high nibble as n*2^-24 and n*2^-20.
    // Products are unchanged. Preserve both zero signs and use the original
    // arithmetic for packets containing a subnormal or an exponent overflow.
    static let liftKernel = MLXFast.metalKernel(
        name: "qwen4_gf_lift_columns", inputNames: ["original"], outputNames: ["lifted", "outside"],
        source: """
            const uint id = thread_position_in_grid.x, row = thread_position_in_grid.y;
            const uint slot = row*512u + id;
            const ushort4 a = ((const device ushort4*)original)[slot];
            const ushort4 mag = a & ushort4(0x7fffu);
            const ushort4 shift = ushort4(24,24,32,32) << 7;
            const bool unsuitable = any((mag != ushort4(0)) & ((mag < ushort4(128u)) | (mag >= (ushort4(0x7f80u)-shift))));
            const ushort4 raised = select(a,ushort4(a+shift),mag != ushort4(0));
            ((device ushort4*)lifted)[slot] = raised;
            const bool bad = simd_any(unsuitable);
            threadgroup uint scratch[16];
            if (thread_index_in_simdgroup==0) scratch[simdgroup_index_in_threadgroup]=uint(bad);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simdgroup_index_in_threadgroup==0) {
                const bool anyBad=simd_any(scratch[thread_index_in_simdgroup & 15u] != 0u);
                if (thread_index_in_simdgroup==0) outside[row]=uint(anyBad);
            }
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static let prepKernel = MLXFast.metalKernel(
        name: "qwen4_wide_group_front_prep", inputNames: ["x"], outputNames: ["xs", "sums"],
        source: """
            const size_t at = size_t(thread_position_in_grid.y) * 2048u
                + thread_position_in_grid.x * 16u;
            float sum = 0.0f;
            for (uint h = 0; h < 4u; ++h) {
              const float4 v = float4(as_type<vec<T, 4>>(
                  ushort4(*(const device packed_ushort4*)(x + at + h * 4u))));
              sum += v[0] + v[1] + v[2] + v[3];
              *(device packed_ushort4*)(xs + at + h * 4u) = packed_ushort4(as_type<ushort4>(
                  vec<T, 4>(float4(v[0], v[1] / 16.0f, v[2] / 256.0f, v[3] / 4096.0f))));
            }
            sums[thread_position_in_grid.y * 128u + thread_position_in_grid.x] = sum;
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static let prepSum8Kernel = MLXFast.metalKernel(
        name: "qwen4_wide_group_front_prep_sum8", inputNames: ["x"], outputNames: ["xs", "sums", "sums8"],
        source: """
            const size_t at = size_t(thread_position_in_grid.y) * 2048u
                + thread_position_in_grid.x * 16u;
            float sum = 0.0f, s8_0 = 0.0f, s8_1 = 0.0f;
            for (uint h = 0; h < 4u; ++h) {
              const float4 v = float4(as_type<vec<T, 4>>(
                  ushort4(*(const device packed_ushort4*)(x + at + h * 4u))));
              sum += v[0] + v[1] + v[2] + v[3];
              if (h < 2u) {
                s8_0 += v[0]; s8_0 += v[1]; s8_0 += v[2]; s8_0 += v[3];
              } else {
                s8_1 += v[0]; s8_1 += v[1]; s8_1 += v[2]; s8_1 += v[3];
              }
              *(device packed_ushort4*)(xs + at + h * 4u) = packed_ushort4(as_type<ushort4>(
                  vec<T, 4>(float4(v[0], v[1] / 16.0f, v[2] / 256.0f, v[3] / 4096.0f))));
            }
            sums[thread_position_in_grid.y * 128u + thread_position_in_grid.x] = sum;
            const size_t s8i = size_t(thread_position_in_grid.y) * 256u
                + size_t(thread_position_in_grid.x) * 2u;
            sums8[s8i] = s8_0;
            sums8[s8i + 1u] = s8_1;
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    static func launches(
        rows: Int, shared: Launch, packetBand: Int = 0, coefficients: Coefficients? = nil,
        vectorPairs: Bool = false, lift: Bool = false
    ) -> Launches? {
        guard enabled, rows % 4 == 0, (16 ... 128).contains(rows),
            let routerKernel, let base = Qwen4ExpExpertFront.wideGroupedHeader()
        else { return nil }
        let header = base + "\n" + Qwen4ExpLaneSums.header + "\n" + packetHeader
        let tall = rows > 32
        // Assign adjacent gate/up row pairs to independent SIMD groups.
        // Keep the job loop for long windows: there are no empty tail packets
        // unless the route produces fewer packets than the stride.
        let compact = rows <= 32 && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_COMPACT")
        let tiled = (tall || compact) && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_TILED")
        let grouped = packetBand != 0
        if grouped {
            guard tiled, rows >= 24, packetBand == 8 || (tall && packetBand == 16) else { return nil }
        }
        let sg = grouped ? packetBand : (tiled ? (rows > 64 ? 32 : 16) : 1)
        let baseJobs = compact ? 3 * rows : (tiled ? min(rows > 96 ? 128 : 112, 2 * rows) : 2 * rows)
        let stride = grouped ? (tall ? (sg == 8 ? 256 : 128) : 96) : baseJobs
        // Four adjacent tiles cover many unrelated rows before a neighboring
        // packet of the same expert is visited. Keep the stripe narrow and
        // interleave more packets while those same rows are still resident.
        let band = grouped ? (tall ? (sg == 8 ? 128 : 64) : 32) : (sg == 32 && stride == 128 ? 32 : 1)
        let runLength = grouped ? (tall ? 1 : 2) : 4
        guard stride % band == 0, (256 / sg) % runLength == 0 else { return nil }
        let projText: String
        if tall || compact {
            guard let text = Qwen4ExpWideGroupTail.tallSource(
                projSource, count: "tiles", z: "z", shortSlots: compact) else { return nil }
            projText = text
        } else {
            projText = projSource
        }
        let route = Qwen4ExpWideGroupTail.routeLaunch(rows: rows, name: "qwen4_wide_group_front_route")
        let proj = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_packets" + (compact ? "_compact" : tiled ? "_tiled" : tall ? "_tall" : ""),
            inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "jobs", "slots", "job_count"],
            outputNames: ["yr"], source: projText, header: header, ensureRowContiguous: true)
        var plan = Launches(
            router: routerKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (32, rows, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, 8], [rows, 8]], outputDTypes: [.uint32, .bfloat16]),
            route: route,
            shared: shared,
            sharedFour: sharedFourLaunch(rows: rows, header: header),
            sharedFourSum8: nil,
            prep: prepKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (128, rows, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, rows, 2048], [rows, 128]],
                outputDTypes: [.bfloat16, .float32]),
            proj: proj.prepare(
                template: [("T", DType.bfloat16), ("SG", sg), ("JG", stride),
                           ("BAND", band), ("TILE_RUN", runLength)],
                grid: (32, sg, (256 / sg) * (tall || compact ? stride : 256)), threadGroup: (32, sg, 1),
                outputShapes: [[8 * rows, 512]], outputDTypes: [.bfloat16]),
            rows: rows, packetBand: packetBand)
        guard !lift || vectorPairs, !vectorPairs || (rows >= 96 && tiled && coefficients != nil) else { return nil }
        if let coefficients {
            let scalar = """
                const uint g = row * 32u + (lane >> 2) + (k >> 6);
                      const float sc = float(s_r[g]), bi = float(b_r[g]);
                """
            let pair = """
                const uint tile_id = (base >> 10) * 256u + (out_row >> 1);
                const uint word = (tile_id * 4u + (k >> 9)) * 32u + (lane & ~3u) + a;
                const uint bits = *(const device uint*)(s_r + 2u * word);
                const float2 coeff = float2(as_type<vec<T, 2>>(bits));
                const float sc = coeff.x, bi = coeff.y;
                """
            guard header.components(separatedBy: scalar).count == 2 else { return nil }
            let packedHeader: String
            if vectorPairs {
                // Each K strip has eight groups, each with four interleaved
                // BF16 (scale,bias) pairs. Read the four pairs together
                // before the weight loop and reuse the vector at the end.
                let marker = "uint2 pw[4];"
                guard header.components(separatedBy: marker).count == 2 else { return nil }
                let early = """
                    const uint tile_id = (base >> 10) * 256u + (out_row >> 1);
                    const uint vec_id = tile_id * 32u + (k >> 9) * 8u + (lane >> 2);
                    const uint4 params = *(const device uint4*)(s_r + 8u * vec_id);
                    uint2 pw[4];
                    """
                let late = """
                    const float2 coeff = float2(as_type<vec<T, 2>>(params[a]));
                    const float sc = coeff.x, bi = coeff.y;
                    """
                packedHeader = header.replacingOccurrences(of: marker, with: early)
                    .replacingOccurrences(of: scalar, with: late)
            } else {
                packedHeader = header.replacingOccurrences(of: scalar, with: pair)
            }
            if lift {
                plan.lift = liftKernel.prepare(
                    template: [], grid: (512, rows, 1), threadGroup: (512, 1, 1),
                    outputShapes: [[1, rows, 2048], [rows]], outputDTypes: [.bfloat16, .uint32])
            }
            let grouped = MLXFast.metalKernel(
                name: "qwen4_wide_group_front_pair_coeff_" + (lift ? "lifted" : vectorPairs ? "vector" : (compact ? "compact" : "tiled")),
                inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "jobs", "slots", "job_count"]
                    + (lift ? ["lifted", "outside"] : []),
                outputNames: ["yr"], source: projText,
                header: (lift ? "#define GF_LIFT 1\n" : "") + packedHeader,
                ensureRowContiguous: true)
            // With the vector load keep sixteen groups on a narrow stripe
            // and admit nine bands of 32 packets before the next job pass.
            let groups = vectorPairs ? 16 : sg
            let jobs = vectorPairs ? 288 : stride
            plan.paired = (grouped.prepare(
                template: [("T", DType.bfloat16), ("SG", groups), ("JG", jobs),
                           ("BAND", vectorPairs ? 32 : band), ("TILE_RUN", vectorPairs ? 1 : runLength)],
                grid: (32, groups, (256 / groups) * (tall || compact ? jobs : 256)),
                threadGroup: (32, groups, 1),
                outputShapes: [[8 * rows, 512]], outputDTypes: [.bfloat16]), coefficients)
        }
        return plan
    }

    /// The stock front's inputs: `x, w_g, s_g, b_g, w_u, s_u, b_u, w_l, s_l,
    /// b_l, w_r, s_r, b_r, logits`. Returns `[y, yl, yr, ids, scores]`.
    static func run(_ l: Launches, _ a: [MLXArray]) -> [MLXArray]? {
        runWithPackets(l, a)?.outputs
    }

    /// `run` plus its expert packets, which the grouped tail of the same width
    /// accepts: both cut them from the same ids with the same source.
    static func runWithPackets(
        _ l: Launches, _ a: [MLXArray]
    ) -> (outputs: [MLXArray], packets: [MLXArray])? {
        guard a.count == 14 else { return nil }
        let x = a[0], w_r = a[10], s_r = a[11], b_r = a[12], logits = a[13]
        guard x.shape == [1, l.rows, 2048], x.dtype == .bfloat16,
            logits.size == l.rows * 256, logits.dtype == .bfloat16
        else { return nil }
        let rs = l.router([logits])
        guard rs.count == 2 else { return nil }
        let ids = rs[0], scores = rs[1]
        let fourSum8 = l.sharedFourSum8
        let four = l.sharedFour
        var shared = [MLXArray]()
        let scaled: [MLXArray]
        let packets: [MLXArray]
        if let fourSum8 {
            scaled = l.prep([x])
            guard scaled.count == 3 else { return nil }
            if !sharedLate {
                shared = l.sharedMatrix?.apply(x, sums: scaled[2], inputs: a)
                    ?? fourSum8([x, scaled[2]] + a[1 ..< 10])
                guard shared.count == 2 else { return nil }
            }
            packets = l.route([ids])
            guard packets.count == 3 else { return nil }
            if shared.isEmpty {
                let late = depends(input: x, dependencies: [packets[0], scaled[0]])
                shared = l.sharedMatrix?.apply(late, sums: scaled[2], inputs: a)
                    ?? fourSum8([late, scaled[2]] + a[1 ..< 10])
                guard shared.count == 2 else { return nil }
            }
        } else {
            if four == nil || !sharedLate {
                shared = four.map { $0(Array(a[0 ..< 10])) } ?? l.shared(a)
                guard shared.count == (four == nil ? 5 : 2) else { return nil }
            }
            packets = l.route([ids])
            guard packets.count == 3 else { return nil }
            scaled = l.prep([x])
            guard scaled.count == 2 else { return nil }
            if shared.isEmpty, let four {
                let late = depends(input: x, dependencies: [packets[0], scaled[0]])
                shared = four([late] + a[1 ..< 10])
                guard shared.count == 2 else { return nil }
            }
        }
        let p: [MLXArray]
        if let paired = l.paired, let table = paired.bank.lookupInTrace(s_r, b_r) {
            if paired.bank.lookup(s_r, b_r) == nil {
                reportProjection(l.rows, "record coefficient table serving inside a trace")
            }
            let args = [scaled[0], scaled[1], w_r, table, b_r, packets[0], packets[1], packets[2]]
            if let lift = l.lift {
                p = paired.projection(args + lift([scaled[0]]))
            } else {
                p = paired.projection(args)
            }
        } else {
            if l.paired != nil {
                reportProjection(l.rows, "coefficient table missed, native record kernel serving")
            }
            p = l.proj([scaled[0], scaled[1], w_r, s_r, b_r, packets[0], packets[1], packets[2]])
        }
        guard p.count == 1 else { return nil }
        return ([shared[0], shared[1], p[0], ids, scores], packets)
    }

    // MARK: - Load-time selection

    /// Bit-check each shape against the stock wide front `stock` on three
    /// layers' real banks (every output, edge routes included), then race the
    /// exact shapes on cold banks. Selects the fastest, if it beats the stock.
    static func prepare(
        _ blocks: [Qwen35SparseMoeBlock], rows: Int, resident: inout Coefficients?,
        matrices: SharedBank? = nil,
        stock: ([MLXArray]) -> [MLXArray]
    ) {
        _ = drop(rows: rows)
        guard enabled, blocks.count >= 3 else { return }
        let picks = [blocks[0], blocks[blocks.count / 2], blocks[blocks.count - 1]]
        let banks = picks.compactMap { bankInputs($0) }
        guard banks.count == 3 else {
            report(rows, "off: banks unavailable"); return
        }
        guard let shared = Qwen4ExpExpertFront.wideSharedLaunch(rows: rows) else {
            report(rows, "off: shared launch unavailable"); return
        }
        guard var l = launches(rows: rows, shared: shared) else {
            report(rows, "off: launches unavailable"); return
        }
        if l.sharedFour != nil {
            let same = (try? withError { _ in try matches(l, stock, banks, rows: rows) }) ?? false
            report(rows, "shared expert, four tokens per read: \(same ? "bit-exact" : "MISMATCH, off")")
            if !same { l.sharedFour = nil }
        }
        do {
            guard try withError({ _ in try matches(l, stock, banks, rows: rows) }) else {
                report(rows, "MISMATCH"); return
            }
        } catch {
            report(rows, "error: \(String(describing: error).prefix(300))"); return
        }
        let cases = (0 ..< 3).map { i in
            frontInputs(banks[i], rows: rows, route: .copy, seed: 0x4746_0000 + i)
        }
        if rows >= 24, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_PACKET_BAND") {
            for size in (rows > 32 ? [8, 16] : [8]) {
                guard var candidate = launches(rows: rows, shared: shared, packetBand: size) else { continue }
                candidate.sharedFour = l.sharedFour
                let prior = l
                let faster = (try? withError { _ -> Bool in
                    guard try matches(candidate, stock, banks, rows: rows) else { return false }
                    return try Qwen4ExpKernelChoice.preferAlternative(
                        "wide front packet band sg\(size) rows \(rows)", outputs: 5,
                        timeGraphConstruction: false, trials: 14, cutoff: 0.985
                    ) { alt, i in
                        run(alt ? candidate : prior, cases[i]) ?? []
                    }
                }) ?? false
                if faster { l = candidate }
            }
        }
        if let current = l.sharedFour, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_STREAM"),
            let stream = streamedShared(rows: rows)
        {
            var candidate = l
            candidate.sharedFour = stream
            let faster = (try? withError { _ -> Bool in
                guard try matches(candidate, stock, banks, rows: rows) else { return false }
                let inputs = cases.map { Array($0[0 ..< 10]) }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "wide shared stream \(rows)", outputs: 2,
                    timeGraphConstruction: false, trials: 24, cutoff: 0.985
                ) { alt, i in (alt ? stream : current)(inputs[i]) }
            }) ?? false
            if faster { l = candidate }
        }
        if sharedSum8Enabled, l.sharedFour != nil {
            for sg in [4, 8] {
                guard let candidate = sum8Variant(l, sg: sg) else { continue }
                let prior = l
                let faster = (try? withError { _ -> Bool in
                    guard try matches(candidate, stock, banks, rows: rows) else { return false }
                    return try Qwen4ExpKernelChoice.preferAlternative(
                        "wide front shared sum8 sg\(sg) rows \(rows)", outputs: 5,
                        timeGraphConstruction: false, trials: 12, cutoff: 0.985
                    ) { alt, i in
                        run(alt ? candidate : prior, cases[i]) ?? []
                    }
                }) ?? false
                if faster { l = candidate }
            }
        }
        if sharedSum8Enabled, l.sharedFour != nil, let matrix = matrices?.front(rows),
            var candidate = sum8Variant(l, sg: 8)
        {
            candidate.sharedMatrix = matrix
            let prior = l
            let faster = (try? withError { _ -> Bool in
                guard try matches(candidate, stock, banks, rows: rows) else { return false }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "shared gate and up fragments \(rows)", outputs: 5,
                    timeGraphConstruction: false, trials: 24, cutoff: 0.993
                ) { alt, i in
                    run(alt ? candidate : prior, cases[i]) ?? []
                }
            }) ?? false
            if faster { l = candidate }
        }
        // Validate the entire front first. The routed results are unchanged.
        // Time only the two shared outputs, including their preparation.
        if sharedSum8Enabled, l.sharedFour != nil, let matrix = matrices?.front(rows, useExpanded: true),
            var candidate = sum8Variant(l, sg: 8)
        {
            candidate.sharedMatrix = matrix
            let prior = l
            let faster = (try? withError { _ -> Bool in
                guard try matches(candidate, stock, banks, rows: rows) else { return false }
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "shared gate paired tiles \(rows)", outputs: 2,
                    timeGraphConstruction: false, trials: 32, cutoff: 0.985
                ) { alt, i in
                    guard let all = run(alt ? candidate : prior, cases[i]), all.count == 5 else { return [] }
                    return Array(all.prefix(2))
                }
            }) ?? false
            if faster { l = candidate }
        }
        let wins = (try? withError { _ in
            try Qwen4ExpKernelChoice.preferAlternative(
                rows <= 32 && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_COMPACT")
                    ? "compact grouped vs stock front \(rows)" : "wide grouped vs stock front \(rows)", outputs: 5,
                timeGraphConstruction: false, trials: 10, cutoff: 0.97
            ) { alt, i in
                let y: [MLXArray]? = alt ? run(l, cases[i]) : stock(cases[i])
                return y ?? []
            }
        }) ?? false
        if wins, rows >= 96,
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_PAIRED_AFFINE")
        {
            var scratch: Coefficients?
            let allowVector = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_VECTOR_PAIRS")
            for vector in allowVector ? [false, true] : [false] {
                do {
                    let incumbent = l
                    let promoted: (Launch, Coefficients)? = try withError { _ in
                        guard let sample = try resident ?? scratch ?? Coefficients.pack(banks),
                            banks.allSatisfy({ sample.lookup($0[10], $0[11]) != nil }),
                            let pair = launches(
                                rows: rows, shared: shared, packetBand: incumbent.packetBand,
                                coefficients: sample, vectorPairs: vector)?.paired
                        else { return nil }
                        scratch = sample
                        var trial = incumbent
                        trial.paired = pair
                        guard try matches(trial, stock, banks, rows: rows),
                            try Qwen4ExpKernelChoice.preferAlternative(
                                vector ? "vector gate/up pairs vs incumbent \(rows)"
                                    : "four gate/up coefficient pairs vs incumbent \(rows)", outputs: 5,
                                timeGraphConstruction: false, trials: 14, cutoff: 0.985,
                                run: { alt, i in run(alt ? trial : incumbent, cases[i]) ?? [] })
                        else { return nil }
                        if let resident { return (pair.projection, resident) }
                        let all = blocks.compactMap { bankInputs($0) }
                        guard all.count == blocks.count else { return nil }
                        guard let table = try Coefficients.pack(all, reusing: sample) else { return nil }
                        return (pair.projection, table)
                    }
                    if let (projection, table) = promoted {
                        resident = table
                        l.paired = (projection, table)
                        report(rows, vector ? "vector affine coefficients selected" : "interleaved affine coefficients selected")
                    }
                } catch {
                    report(rows, "coefficient pack unavailable: \(String(describing: error).prefix(200))")
                }
            }
        }
        if wins, rows >= 96, let table = resident,
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_LIFT"),
            let option = launches(rows: rows, shared: shared, packetBand: l.packetBand,
                coefficients: table, vectorPairs: true, lift: true),
            let pair = option.paired, let lift = option.lift
        {
            var trial = l
            trial.paired = pair
            trial.lift = lift
            let previous = l
            let faster = (try? withError { fault -> Bool in
                guard try matches(trial, stock, banks, rows: rows) else { return false }
                try fault.check()
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "lifted routed gate and up \(rows)", outputs: 5,
                    timeGraphConstruction: false, trials: 24, cutoff: 0.985
                ) { alt, i in
                    run(alt ? trial : previous, cases[i]) ?? []
                }
            }) ?? false
            if faster { l = trial }
        }
        if wins { lock.withLock { selected[rows] = l } }
        report(rows, "bit-exact \(wins ? "selected" : "slower")")
    }

    private static func report(_ rows: Int, _ text: String) {
        FileHandle.standardError.write(Data("[qwen4-wide-grouped-front] \(rows) rows: \(text)\n".utf8))
    }

    /// The stock front's weight inputs `w_g, s_g, b_g, w_u, s_u, b_u, w_l, s_l,
    /// b_l, w_r, s_r, b_r`.
    private static func bankInputs(_ block: Qwen35SparseMoeBlock) -> [MLXArray]? {
        guard let gate = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.gateProj, rows: 4),
            let up = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.upProj, rows: 4),
            let gateLogit = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpertGate, rows: 4),
            let banks = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([4, 8], dtype: .uint32)),
            banks.gateUp.bits == 4, banks.gateUp.groupSize == 64,
            banks.gateUp.weight.shape == [256, 1024, 256],
            banks.gateUp.scales.shape == [256, 1024, 32],
            banks.gateUp.biases.shape == [256, 1024, 32]
        else { return nil }
        let routed = banks.gateUp
        return [
            gate.weight, gate.scales, gate.biases,
            up.weight, up.scales, up.biases,
            gateLogit.weight, gateLogit.scales, gateLogit.biases,
            routed.weight, routed.scales, routed.biases,
        ]
    }

    enum Route { case copy, random, same, singles, mixed }

    /// Expert ids per row: `copy` keeps about five of the previous row's eight,
    /// `same` gives every row one set, `singles` gives every slot its own
    /// expert, `mixed` gives expert loads 1...4 and more.
    private static func routeIDs(_ route: Route, rows: Int, seed: Int) -> [UInt32] {
        var state = UInt64(truncatingIfNeeded: seed) &* 0x9E37_79B9_7F4A_7C15 | 1
        func next(_ n: Int) -> Int {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17
            return Int(state % UInt64(n))
        }
        func sample(_ pool: [Int], _ k: Int) -> [Int] {
            var p = pool
            for i in 0 ..< k { p.swapAt(i, i + next(p.count - i)) }
            return Array(p[0 ..< k])
        }
        var out = [Int]()
        switch route {
        case .random:
            for _ in 0 ..< rows { out += sample(Array(0 ..< 256), 8) }
        case .same:
            let set = sample(Array(0 ..< 256), 8)
            for _ in 0 ..< rows { out += sample(set, 8) }
        case .singles:
            // Distinct experts in each block of 32 rows.
            for _ in 0 ..< (rows + 31) / 32 { out += sample(Array(0 ..< 256), 256) }
            out = Array(out[0 ..< 8 * rows])
        case .mixed:
            let pool = sample(Array(0 ..< 256), 24)
            for t in 0 ..< rows { out += sample(Array(pool[(t % 3) ..< (t % 3) + 8 + t % 13]), 8) }
        case .copy:
            var cur = sample(Array(0 ..< 256), 8)
            for _ in 0 ..< rows {
                out += cur
                let keep = sample(cur, 5)
                cur = keep + sample((0 ..< 256).filter { !keep.contains($0) }, 3)
            }
        }
        return out.map { UInt32($0) }
    }

    /// Stock-order front inputs over one layer's banks: `[x] + banks + [logits]`.
    private static func frontInputs(
        _ banks: [MLXArray], rows: Int, route: Route, seed: Int, scale: Float = 1
    ) -> [MLXArray] {
        let k = MLXRandom.split(key: MLXRandom.key(UInt64(seed)), into: 2)
        let x = (MLXRandom.normal([1, rows, 2048], key: k[0]) * scale).asType(.bfloat16)
        let ids = routeIDs(route, rows: rows, seed: seed)
        var values = [Float](repeating: 0, count: rows * 256)
        for i in 0 ..< rows * 8 {
            let row = i / 8
            let e = Int(ids[i])
            values[row * 256 + e] = Float(2.0 + Double((i * 7 + seed) % 5) * 0.1)
        }
        let logits = MLXArray(values, [rows, 256]).asType(.bfloat16)
        return [x] + banks + [logits]
    }

    private static func matches(
        _ l: Launches, _ stock: ([MLXArray]) -> [MLXArray], _ banks: [[MLXArray]], rows: Int
    ) throws -> Bool {
        let routes: [Route] = [.copy, .random, .same, .singles, .mixed]
        for (i, b) in banks.enumerated() {
            for (j, route) in routes.enumerated() {
                for (m, scale) in [Float(1), 4, 0.05, 1e-36].enumerated() {
                    let a = frontInputs(
                        b, rows: rows, route: route,
                        seed: 0x4746_4300 + 64 * i + 8 * j + m, scale: scale)
                    let want = stock(a)
                    guard let got = run(l, a),
                        try Qwen4ExpExpertFront.matches(want, got)
                    else { return false }
                }
            }
        }
        return true
    }

    // MARK: - Shared expert, four tokens per weight read

    // One SIMD group decodes four gate rows and four up rows once and applies
    // them to four tokens. Its 32 sums end one per lane. Products, their order
    // and the butterfly are the stock tile's. The last tile is the gate logit.
    private static let sharedFourHeader = """

        template <typename T>
        __attribute__((always_inline)) inline void gf_shared_four(
            const device T* x, const device uint* w_g, const device T* s_g, const device T* b_g,
            const device uint* w_u, const device T* s_u, const device T* b_u,
            device T* y, uint tile, uint t0, uint lane) {
          const uint r0 = 4u * tile;
          float acc[32] = {};
          #pragma clang loop unroll(disable)
          for (uint k = 0u; k < 2048u; k += 256u) {
            const uint col = k + 8u * lane;
            float4 u[4], v[4];
            float sm[4];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < 4; ++t) {
              const uint4 pk = *(const device uint4*)(x + size_t(t0 + uint(t)) * 2048u + col);
              u[t] = float4(as_type<vec<T, 4>>(pk.xy));
              v[t] = float4(as_type<vec<T, 4>>(pk.zw));
              float s = 0.0f;
              _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) s += u[t][j];
              _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) s += v[t][j];
              sm[t] = s;
            }
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 8; ++r) {
              const bool up = r >= 4;
              const uint row = r0 + uint(r & 3), g = row * 16u + (col >> 7u);
              const uint2 pw = uint2(*(const device packed_uint2*)(
                  (up ? w_u : w_g) + row * 512u + (col >> 2u)));
              const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
              const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
              const float4 lof(float(ev.x), float(od.x), float(ev.y), float(od.y));
              const float4 hif(float(ev.z), float(od.z), float(ev.w), float(od.w));
              const float sc = float((up ? s_u : s_g)[g]), bi = float((up ? b_u : b_g)[g]);
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < 4; ++t) {
                float q = 0.0f;
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) q += u[t][j] * lof[j];
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) q += v[t][j] * hif[j];
                acc[8 * t + r] += sc * q + sm[t] * bi;
              }
            }
          }
          const float own = Qwen4LaneHalve<32, 1>::run(acc, lane);
          const float other = simd_shuffle_xor(own, ushort(4));
          if ((lane & 4u) == 0u) {
            const T g = T(own);
            const T sv = Qwen4SharedSigmoid()(g);
            const T gv = g * sv;
            y[size_t(t0 + (lane >> 3u)) * 512u + r0 + (lane & 3u)] = gv * T(other);
          }
        }
        """

    static func standaloneSharedFourLaunch(rows: Int) -> Launch? {
        guard sharedFourEnabled, let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
        return sharedFourLaunch(rows: rows, header: base + "\n" + Qwen4ExpLaneSums.header)
    }

    // A SIMD group still scores four tokens against four gate/up pairs.
    // Stripe four consecutive row tiles across the token groups. Each of
    // the final jobs scores just one of the gate logits.
    static func streamedShared(rows: Int) -> Launch? {
        guard sharedFourEnabled, rows > 0, rows % 8 == 0,
            let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
        let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        let kernel = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_shared_stream",
            inputNames: ["x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l"],
            outputNames: ["y", "yl"],
            source: """
                const uint lane = thread_index_in_simdgroup;
                const uint job = threadgroup_position_in_grid.z * 8u + simdgroup_index_in_threadgroup;
                constexpr uint gateJobs = 32u * uint(W);
                if (job < gateJobs) {
                  const uint tile = (job / uint(W)) * 4u + job % 4u;
                  const uint t0 = (job % uint(W)) & ~3u;
                  gf_shared_four<T>(x, w_g, s_g, b_g, w_u, s_u, b_u, y, tile, t0, lane);
                } else {
                  const uint t = job - gateJobs;
                  float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                  qwen4_qmv_rows<T, 8, 64, PPT2, 2048, 1>(
                      x + size_t(t) * 2048u, w_l, s_l, b_l, 0, lane, logit);
                  const float r = simd_sum(logit[0]);
                  if (lane == 0) { yl[t] = T(r); }
                }
                """,
            header: base + "\n" + Qwen4ExpLaneSums.header + sharedFourHeader,
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("PPT2", packs), ("W", rows)],
            grid: (256, 1, 33 * rows / 8), threadGroup: (256, 1, 1),
            outputShapes: [[1, rows, 512], [1, rows, 1]], outputDTypes: [.bfloat16, .bfloat16])
    }

    private static func sharedFourLaunch(rows: Int, header: String) -> Launch? {
        guard sharedFourEnabled, rows % 4 == 0 else { return nil }
        let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        let kernel = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_shared4",
            inputNames: ["x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l"],
            outputNames: ["y", "yl"],
            source: """
                const uint tile = threadgroup_position_in_grid.z;
                const uint t0 = threadgroup_position_in_grid.y * 4u;
                const uint lane = thread_index_in_simdgroup;
                if (tile < 128u) {
                  gf_shared_four<T>(x, w_g, s_g, b_g, w_u, s_u, b_u, y, tile, t0, lane);
                } else {
                  for (uint t = t0; t < t0 + 4u; ++t) {
                    float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    qwen4_qmv_rows<T, 8, 64, PPT2, 2048, 1>(
                        x + size_t(t) * 2048u, w_l, s_l, b_l, 0, lane, logit);
                    const float r = simd_sum(logit[0]);
                    if (lane == 0) { yl[t] = T(r); }
                  }
                }
                """,
            header: header + sharedFourHeader, ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("PPT2", logitPacks)],
            grid: (32, rows / 4, 129), threadGroup: (32, 1, 1),
            outputShapes: [[1, rows, 512], [1, rows, 1]], outputDTypes: [.bfloat16, .bfloat16])
    }

    static func sum8Variant(_ plan: Launches, sg: Int) -> Launches? {
        let rows = plan.rows
        guard sg == 4 || sg == 8, let base = Qwen4ExpExpertFront.wideGroupedHeader(),
            let sh8 = sharedFourSum8Launch(
                rows: rows, sg: sg, header: base + "\n" + Qwen4ExpLaneSums.header)
        else { return nil }
        var candidate = plan
        candidate.prep = prepSum8Kernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (128, rows, 1), threadGroup: (128, 1, 1),
            outputShapes: [[1, rows, 2048], [rows, 128], [rows, 256]],
            outputDTypes: [.bfloat16, .float32, .float32])
        candidate.sharedFourSum8 = sh8
        return candidate
    }

    private static let sharedFourSum8Header = """

        template <typename T>
        __attribute__((always_inline)) inline void gf_shared_four_sum8(
            const device T* x, const device float* sums8,
            const device uint* w_g, const device T* s_g, const device T* b_g,
            const device uint* w_u, const device T* s_u, const device T* b_u,
            device T* y, uint tile, uint t0, uint lane) {
          const uint r0 = 4u * tile;
          float acc[32] = {};
          #pragma clang loop unroll(disable)
          for (uint k = 0u; k < 2048u; k += 256u) {
            const uint col = k + 8u * lane;
            float4 u[4], v[4];
            float sm[4];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < 4; ++t) {
              const size_t off = size_t(t0 + uint(t)) * 2048u + col;
              const uint4 pk = *(const device uint4*)(x + off);
              u[t] = float4(as_type<vec<T, 4>>(pk.xy));
              v[t] = float4(as_type<vec<T, 4>>(pk.zw));
              sm[t] = sums8[off >> 3u];
            }
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 8; ++r) {
              const bool up = r >= 4;
              const uint row = r0 + uint(r & 3), g = row * 16u + (col >> 7u);
              const uint2 pw = uint2(*(const device packed_uint2*)(
                  (up ? w_u : w_g) + row * 512u + (col >> 2u)));
              const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
              const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
              const float4 lof(float(ev.x), float(od.x), float(ev.y), float(od.y));
              const float4 hif(float(ev.z), float(od.z), float(ev.w), float(od.w));
              const float sc = float((up ? s_u : s_g)[g]), bi = float((up ? b_u : b_g)[g]);
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < 4; ++t) {
                float q = 0.0f;
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) q += u[t][j] * lof[j];
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) q += v[t][j] * hif[j];
                acc[8 * t + r] += sc * q + sm[t] * bi;
              }
            }
          }
          const float own = Qwen4LaneHalve<32, 1>::run(acc, lane);
          const float other = simd_shuffle_xor(own, ushort(4));
          if ((lane & 4u) == 0u) {
            const T g = T(own);
            const T sv = Qwen4SharedSigmoid()(g);
            const T gv = g * sv;
            y[size_t(t0 + (lane >> 3u)) * 512u + r0 + (lane & 3u)] = gv * T(other);
          }
        }
        """

    private static func sharedFourSum8Launch(rows: Int, sg: Int, header: String) -> Launch? {
        guard sharedFourEnabled, sharedSum8Enabled, rows % 4 == 0, 128 % sg == 0 else { return nil }
        let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        let blocks = 128 / sg
        let kernel = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_shared4_sum8_sg\(sg)",
            inputNames: ["x", "sums8", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l"],
            outputNames: ["y", "yl"],
            source: """
                const uint z = threadgroup_position_in_grid.z;
                const uint sg_idx = simdgroup_index_in_threadgroup;
                const uint t0 = threadgroup_position_in_grid.y * 4u;
                const uint lane = thread_index_in_simdgroup;
                if (z < \(blocks)u) {
                  gf_shared_four_sum8<T>(x, sums8, w_g, s_g, b_g, w_u, s_u, b_u, y,
                      z * \(sg)u + sg_idx, t0, lane);
                } else if (sg_idx == 0u) {
                  for (uint t = t0; t < t0 + 4u; ++t) {
                    float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    qwen4_qmv_rows<T, 8, 64, PPT2, 2048, 1>(
                        x + size_t(t) * 2048u, w_l, s_l, b_l, 0, lane, logit);
                    const float r = simd_sum(logit[0]);
                    if (lane == 0) { yl[t] = T(r); }
                  }
                }
                """,
            header: header + sharedFourSum8Header, ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("PPT2", logitPacks)],
            grid: (32, (rows / 4) * sg, blocks + 1), threadGroup: (32, sg, 1),
            outputShapes: [[1, rows, 512], [1, rows, 1]], outputDTypes: [.bfloat16, .bfloat16])
    }

    // MARK: - Kernel

    // Each SIMD group owns one packet of at most four slots
    // of one expert, two gate rows and the matching two up rows. Packets of one,
    // two and up to four slots run their own code: a short packet pays for its
    // own slots only, and no slot is tested inside the loops. The weight words
    // are read once per packet and decoded four columns at a time, so a SIMD
    // group keeps four activations per slot live instead of sixteen; wider
    // passes spill on the M5 and lose to the stock front. `xs` holds the
    // activations divided by the nibble scales 1, 16, 256 and 4096 (exact in
    // bfloat16: only the exponent changes) and `sums` the 16-column sums of the
    // stock loader. Products and sums are `pair_qdot4`'s, in its order.
    static let packetHeader = """
        template <typename T, int C, bool LIFT = false>
        __attribute__((always_inline)) inline void gf_packet(
            const device T* xs, const device float* sums, const device uint32_t* w_r,
            const device T* s_r, const device T* b_r, const thread uint* sl, uint cnt,
            uint base, uint out_row, uint lane, device T* yr) {
          constexpr uint N = 512u, K = 2048u;
          // A three-slot packet uses twelve dot products. Only the final
          // butterfly is padded, keeping its lane order and first 12 owners.
          constexpr int PAD = C == 3 ? 16 : 4 * C;
          float acc[PAD] = {};
          #pragma clang loop unroll(disable)
          for (uint k = 0u; k < K; k += 512u) {
            float q[4 * C] = {}, sum[C];
            uint2 pw[4];
            _Pragma("clang loop unroll(full)")
            for (uint a = 0; a < 4u; ++a) {
              const uint row = base + (a & 1u) + (a >> 1) * N;
              pw[a] = uint2(*(const device packed_uint2*)(
                  w_r + uint(row) * 256u + (k >> 3) + lane * 2u));
            }
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(C); ++j)
              sum[j] = sums[(sl[j] >> 3u) * 128u + (k >> 4) + lane];
            _Pragma("clang loop unroll(full)")
            for (uint widx = 0u; widx < 2u; ++widx) {
              float4 xv0[C], xv1[C];
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < uint(C); ++j) {
                const uint bx = uint(sl[j] >> 3u) * K + k + lane * 16u + widx * 8u;
                xv0[j] = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(xs + bx))));
                xv1[j] = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(xs + bx + 4u))));
              }
              _Pragma("clang loop unroll(full)")
              for (uint a = 0; a < 4u; ++a) {
                const uint w = pw[a][widx];
                float4 wd0, wd1;
                if constexpr (LIFT) {
                  const half2 da = as_type<half2>(w & 0x000f000fu);
                  const half2 db = as_type<half2>(w & 0x00f000f0u);
                  const half2 dc = as_type<half2>((w >> 8u) & 0x000f000fu);
                  const half2 dd = as_type<half2>((w >> 8u) & 0x00f000f0u);
                  wd0 = float4(float(da.x), float(db.x), float(dc.x), float(dd.x));
                  wd1 = float4(float(da.y), float(db.y), float(dc.y), float(dd.y));
                } else {
                  const half2 da = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                  const half2 db = as_type<half2>((w & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
                  const half2 dc = half2(as_type<ushort2>(w & 0x0f000f00u));
                  const half2 dd = half2(as_type<ushort2>(w & 0xf000f000u));
                  wd0 = float4(float(da.x), float(db.x), float(dc.x), float(dd.x));
                  wd1 = float4(float(da.y), float(db.y), float(dc.y), float(dd.y));
                }
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < uint(C); ++j) {
                  q[4u * j + a] += (xv0[j].x * wd0.x + xv0[j].y * wd0.y + xv0[j].z * wd0.z + xv0[j].w * wd0.w);
                  q[4u * j + a] += (xv1[j].x * wd1.x + xv1[j].y * wd1.y + xv1[j].z * wd1.z + xv1[j].w * wd1.w);
                }
              }
            }
            _Pragma("clang loop unroll(full)")
            for (uint a = 0; a < 4u; ++a) {
              const uint row = base + (a & 1u) + (a >> 1) * N;
              const uint g = row * 32u + (lane >> 2) + (k >> 6);
              const float sc = float(s_r[g]), bi = float(b_r[g]);
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < uint(C); ++j)
                acc[4u * j + a] += sc * q[4u * j + a] + sum[j] * bi;
            }
          }
          // Lane 4j + a ends with the sum of output a (gate, gate, up, up) of slot j.
          const float s = qwen4_lane_sum<PAD>(acc, lane);
          const T a = T(s);
          const T b = T(simd_shuffle_down(s, ushort(2)));
          const uint j = lane >> 2, o = lane & 3u;
          if (j < cnt && o < 2u) {
            const T sv = Qwen4SharedSigmoid()(a);
            const T v = a * sv;
            yr[uint(sl[j]) * N + out_row + o] = v * b;
          }
        }

        """

    static let projSource = """
        const uint lane = thread_index_in_simdgroup;
        // Inside each complete band, cycle through packets for each
        // TILE_RUN row tiles. Each (packet, tile) is still visited once.
        constexpr uint B = uint(BAND);
        constexpr uint TILES = 256u / uint(SG), F = uint(TILE_RUN);
        const uint tid = threadgroup_position_in_grid.z;
        const uint p = (tid / (B * TILES)) * B + (tid / F) % B;
        const uint v = ((tid / (B * F)) % (TILES / F)) * F + tid % F;
        const uint z = p * 256u + v * uint(SG) + simdgroup_index_in_threadgroup;
        const uint tiles = 256u;
        const uint job = z / tiles, tile = z % tiles;
        if (job >= job_count[0]) return;
        const uint info = jobs[job], cnt = info & 255u, packed_slots = slots[job];
        const uint out_row = tile * 2u, base = (info >> 8) * 1024u + out_row;
        uint sl[4];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4u; ++j) sl[j] = (packed_slots >> (8u * j)) & 255u;
        #if defined(GF_LIFT)
        uint bad = 0u;
        for (uint j=0; j<cnt; ++j) bad |= outside[sl[j] >> 3u];
        if (__builtin_expect(bad != 0u, 0)) {
          _Pragma("clang loop unroll(disable)")
          for (uint j=0u; j<cnt; ++j)
            gf_packet<T, 1>(xs, sums, w_r, s_r, b_r, sl+j, 1u, base, out_row, lane, yr);
        } else if (cnt == 4u) {
          gf_packet<T, 4, true>(lifted, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
        } else if (cnt == 3u) {
          gf_packet<T, 3, true>(lifted, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
        } else if (cnt == 2u) {
          gf_packet<T, 2, true>(lifted, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
        } else {
          gf_packet<T, 1, true>(lifted, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
        }
        #else
        if (cnt == 4u) {
          gf_packet<T, 4>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
        } else if (cnt == 3u) {
          gf_packet<T, 3>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
        } else if (cnt == 2u) {
          gf_packet<T, 2>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
        } else {
          gf_packet<T, 1>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
        }
        #endif
        """
}
