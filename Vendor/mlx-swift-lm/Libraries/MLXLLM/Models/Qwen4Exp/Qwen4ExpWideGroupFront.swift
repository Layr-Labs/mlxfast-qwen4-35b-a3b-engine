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

    /// Where the shared expert's two launches go in a front with tiles. MLX sets its barriers from the order of the launches, and the
    /// graph alone puts the product beside the tail's short first launch, where it runs nearly by itself.
    /// router: packed beside the router's product, multiplied beside the router; tiles: packed beside the route, multiplied as the
    /// last of the tiles and the packets; first: packed beside the rows of the tiles, multiplied before the tiles and the packets;
    /// finish: packed as for tiles, multiplied beside the recompute that ends the front; graph: no order given.
    enum SharedPlace: String { case router, first, tiles, finish, graph }
    /// `DARKBLOOM_QWEN4_WIDE_SHARED_PLACE=router|first|tiles|finish|graph`, for every width. Unset: `first` at the widths of
    /// `sharedFirstRows`, tiles at the others. Before `first` was there, a decode of 128 rows / 24 + 104 rows took
    /// 69.3 / 86.6 ms on an M5 Max with graph, 68.9 / 85.7 with router, 68.8 / 85.9 with finish, 68.6 / 85.3 with tiles.
    private static let sharedPlaceSet = SharedPlace(
        rawValue: (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_SHARED_PLACE"] ?? "").lowercased())
    /// The product is nearly all arithmetic. As the last launch it runs by itself once the packets have stopped reading; as the first
    /// it takes about 20 us less a layer at 104 and at 128 rows. `DARKBLOOM_QWEN4_FRONT_SHARED_FIRST=0`: the last, as before.
    private static let sharedFirstRows: Set<Int> = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRONT_SHARED_FIRST") ? [104, 128] : []
    static func sharedPlace(rows: Int) -> SharedPlace { sharedPlaceSet ?? (sharedFirstRows.contains(rows) ? .first : .tiles) }
	/// `DARKBLOOM_QWEN4_WIDE_SHARED_PLACE_ALL=0` disables early placement in fronts without tiles.
	static let sharedPlaceAll = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_SHARED_PLACE_ALL"] != "0"

    /// `DARKBLOOM_QWEN4_WIDE_SHARED_SUM8=0`: disable piggybacked `sums8` + multi-SG shared front.
    static let sharedSum8Enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_SHARED_SUM8")
    /// Four packed rows at 104 rows: the vector pass below uses 192 jobs per strip in bands of
    /// 64 instead of E's 128 / 128 (other widths and forms keep E). Opt-in
    /// (`DARKBLOOM_QWEN4_GF_ROWTILES_W104=1`): both widths serve E (SG32 / J128 / B128 / run 1)
    /// unless this is set.
    static let rowTilesW104Schedule = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GF_ROWTILES_W104"]?
        .trimmingCharacters(in: .whitespacesAndNewlines) == "1"
    /// Fractional gate/up codes on the packed rows. Off by default: with the vector pass the
    /// plain packed rows are faster. `DARKBLOOM_QWEN4_GF_ROWTILES_FRACTION=1` races it again.
    static let rowTilesFraction = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GF_ROWTILES_FRACTION"]?
        .trimmingCharacters(in: .whitespacesAndNewlines) == "1"

    struct SharedPair {
        let bank: Qwen4ExpWideWindow.MatrixBank
        let prep: Launch, dot: Launch
        /// The tables of the launch that serves, for one layer.
        var bound: [MLXArray]?
        /// Its form on the matrix units, in place of `prep` and `dot`.
        var settled: Qwen4ExpSettledShared.Plan?

        func lookup(_ a: [MLXArray]) -> [MLXArray]? {
            if let settled { return settled.tables.lookup(a) }
            guard bank.stream == .default, a.count == 6,
                let g = Qwen4ExpWideWindow.MatrixBank.key(a[0], a[1], a[2]),
                let u = Qwen4ExpWideWindow.MatrixBank.key(a[3], a[4], a[5]),
                let gate = bank.entries[g], let up = bank.entries[u]
            else { return nil }
            return gate + up
        }

        func apply(_ x: MLXArray, _ a: [MLXArray]) -> [MLXArray]? { apply(packed(x), x, a) }

        /// What the product reads of `x`; empty: `x` has another shape.
        func packed(_ x: MLXArray) -> [MLXArray] { settled?.prep(x) ?? prep([x]) }

        /// `packed`: what `packed` made of `x`.
        func apply(_ packed: [MLXArray], _ x: MLXArray, _ a: [MLXArray]) -> [MLXArray]? {
            guard bank.stream == .default, x.dtype == .bfloat16, let weights = bound ?? lookup(Array(a[1 ... 6])) else { return nil }
            if settled != nil { return start(packed, x, a).flatMap { finish($0, packed, x, a) }.map { Array($0.prefix(2)) } }
            guard weights.count == 4 else { return nil }
            var args = packed
            guard args.count == 2 else { return nil }
            args.append(contentsOf: weights)
            args.append(x)
            args.append(contentsOf: a[7 ..< 10])
            let y = dot(args)
            return y.count == 2 ? y : nil
        }

        /// The settled form in its two launches. The first: the product, for `finish`.
        func start(_ packed: [MLXArray], _ x: MLXArray, _ a: [MLXArray]) -> [MLXArray]? {
            guard let settled, x.dtype == .bfloat16, let weights = bound ?? lookup(Array(a[1 ... 6])) else { return nil }
            return settled.start(packed, x, weights, logit: Array(a[7 ..< 10]))
        }

        /// The second: its open outputs and the activation. Returns what `apply` does, then what `closeRows` adds.
        func finish(_ started: [MLXArray], _ packed: [MLXArray], _ x: MLXArray, _ a: [MLXArray]) -> [MLXArray]? {
            guard let settled, let weights = bound ?? lookup(Array(a[1 ... 6])) else { return nil }
            return settled.finish(started, packed, x, weights)
        }
    }

    static func makeSharedPair(_ bank: Qwen4ExpWideWindow.MatrixBank, rows: Int) -> SharedPair? {
        guard rows % 8 == 0, (24 ... 128).contains(rows), bank.k == 2048, bank.n == 512,
            let base = Qwen4ExpExpertFront.wideGroupedHeader(),
            let packed = bank.plan(rows, p: 1, q: 2) else { return nil }
        let groups = rows == 104 ? 4 : 8
        let p = rows % 16 == 0 ? 2 : 1
        let q = rows == 24 ? 4 : 2
        let header = "#include <metal_simdgroup_matrix>\n#define Q8_GATE_UP 1\n"
            + (groups == 4 ? "#define Q8_FOUR_GROUPS 1\n" : "") + base
        let kernel = MLXFast.metalKernel(
            name: "qwen4_shared_pair_fragments_\(groups)",
            inputNames: ["x", "sums", "wg", "pg", "wu", "pu", "raw", "w_l", "s_l", "b_l"],
            outputNames: ["y", "yl"], source: Qwen4ExpWideWindow.MatrixBank.dotSource,
            header: header, ensureRowContiguous: true)
        let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        let tiles = rows / groups + (rows / (8 * p)) * (1024 / (8 * q))
        let dot = kernel.prepare(
            template: [("T", DType.bfloat16), ("PPT2", packs), ("K", 2048), ("N", 1024),
                ("W", rows), ("P", p), ("Q", q)],
            grid: (32, groups, tiles), threadGroup: (32, groups, 1),
            outputShapes: [[1, rows, 512], [1, rows, 1]], outputDTypes: [.bfloat16, .bfloat16])
        return SharedPair(bank: bank, prep: packed.prep, dot: dot)
    }

    struct Launches {
        var matrix: SharedPair?
        let router: Launch
        let route: Launch
        let shared: Launch
        /// `[y, yl]` with four tokens per weight read; nil: `shared`.
        var sharedFour: Launch?
        /// `[y, yl]` consuming `prep`'s 8-column `sums8` with multi-SG row striping.
        var sharedFourSum8: Launch?
        var prep: Launch
        let proj: Launch
        let rows: Int
        let packetBand: Int
        var paired: (projection: Launch, bank: Coefficients)?
        /// The SG32 / JG128 visiting order override, carried into the coefficient-table launch.
        var bandRun: (band: Int, run: Int)? = nil
        var boundCoefficients: MLXArray?
        var packedRows: (projection: Launch, bank: RowTiles)?
        var boundRows: MLXArray?
        var rangeCheck: Launch?
        /// Tiles of the busy experts on the matrix units, beside the packets.
        var accel: Qwen4ExpAccelFront.Plan?
        /// The tail's own cut into tiles, when it is not the front's.
        var tailRoute: Launch?
        /// All routed experts in one launch, in place of tiles, packets and repair.
        var replay: Qwen4ExpReplayFront.Plan?
    }

    // A lane consumes two Q4 words in each of two gate rows and their
    // corresponding up rows. Place all eight words next to one another.
    // The 32-bit words are copied intact, including the nibble order.
    struct RowTiles {
        private let stream: StreamOrDevice
        private let snapshots: [MLXArray]
        private let entries: [UInt: MLXArray]
        let canShift: Bool

        private static func key(_ w: MLXArray) -> UInt? {
            var id: UInt = 0, ok = false
            guard _mlx_array_constant_cache_identity(&id, &ok, w.ctx) == 0, ok else { return nil }
            return id
        }

        func lookup(_ w: MLXArray) -> MLXArray? {
            guard stream == .default, let id = Self.key(w) else { return nil }
            return entries[id]
        }

        private static let copy = MLXFast.metalKernel(
            name: "qwen4_gf_four_rows", inputNames: ["src"], outputNames: ["dst"],
            source: """
                const uint idx=thread_position_in_grid.x;
                const uint lane=idx&31u, r=idx>>5, a=r&3u, k=(r>>2)&3u, tile=r>>4;
                const uint row=(tile>>8)*1024u+(tile&255u)*2u+(a&1u)+(a>>1)*512u;
                const uint2 words=*(const device uint2*)(src+row*256u+k*64u+lane*2u);
                const uint unit=(tile*4u+k)*32u+lane;
                *(device uint2*)(dst+unit*8u+a*2u)=words;
                """, header: "", ensureRowContiguous: true)

        static func pack(_ banks: [[MLXArray]], reusing sample: RowTiles? = nil) throws -> RowTiles? {
            // Keep room for the layer-zero table, its existing 16 GiB reserve,
            // and further model preparation. Shares the storage across widths.
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
            let reserve = min(25 << 30, cap / 3)
            guard !banks.isEmpty, banks.count <= 64, Device.defaultDevice().deviceType == .gpu,
                Memory.activeMemory + banks.count * (256 << 20) + reserve < cap
            else { return nil }
            let launch = copy.prepare(
                template: [], grid: (256 * 1024 * 128, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[256, 1024, 256]], outputDTypes: [.uint32])
            var entries = [UInt: MLXArray](), snapshots = [MLXArray]()
            var canShift = true
            for bank in banks {
                guard bank.count == 12 else { return nil }
                let w = bank[9]
                guard w.dtype == .uint32, w.shape == [256, 1024, 256], let id = key(w)
                else { return nil }
                if canShift {
                    let bounded = all(MLX.abs(bank[10]) .< Float(0x1p100))
                    try checkedEval(bounded)
                    canShift = bounded.item(Bool.self)
                }
                if entries[id] != nil { continue }
                var context = mlx_array_new()
                guard mlx_array_set(&context, w.ctx) == 0 else {
                    mlx_array_free(context)
                    return nil
                }
                snapshots.append(MLXArray(context))
                if let prior = sample?.lookup(w) {
                    entries[id] = prior
                } else {
                    guard Memory.activeMemory + (256 << 20) + reserve < cap else { return nil }
                    let result = launch([w])
                    guard result.count == 1, result[0].shape == w.shape else { return nil }
                    try checkedEval(result[0])
                    entries[id] = result[0]
                }
            }
            return RowTiles(stream: .default, snapshots: snapshots, entries: entries, canShift: canShift)
        }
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

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Launches]()

    /// The grouped launches serving `rows` rows, if selected at load.
    static func served(rows: Int) -> Launches? { lock.withLock { selected[rows] } }

    static func drop(rows: Int) -> Bool { lock.withLock { selected.removeValue(forKey: rows) != nil } }

    /// Beside `accel`: a cut of its own for the tail, or nil for the front's.
    static func setTailRoute(_ route: Launch?, rows: Int) {
        lock.withLock { if selected[rows]?.accel != nil { selected[rows]?.tailRoute = route } }
    }

    /// Back to the packets alone. True if that changed anything.
    static func dropAccel(rows: Int) -> Bool {
        lock.withLock {
            guard selected[rows]?.accel != nil else { return false }
            selected[rows]?.accel = nil
            selected[rows]?.tailRoute = nil
            selected[rows]?.replay = nil
            return true
        }
    }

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

    // Interpret each unsigned nibble as a half subnormal, i.e. n * 2^-24,
    // then put the missing power of two in the FP32 affine scale. For inputs
    // with exponent -93...108 all nonzero partial dots are at least 2^-100
    // before the shift, and 16 products with n <= 15 cannot overflow. Zero
    // inputs need no special handling. This flag stays on the GPU.
    private static let rangeKernel = MLXFast.metalKernel(
        name: "qwen4_gf_fraction_range", inputNames: ["x"], outputNames: ["flag"],
        source: """
            const uint id = thread_position_in_grid.x;
            ushort4 hi = ushort4(0);
            for (uint i = id; i < uint(W) * 512u; i += 1024u) {
              const ushort4 mag = ((const device ushort4*)x)[i] & ushort4(0x7fffu);
              const ushort4 delta = ushort4(mag - ushort4(34u << 7));
              hi = max(hi, select(delta, ushort4(0), mag == ushort4(0)));
            }
            const bool bad = simd_any(any(hi >= ushort4(202u << 7)));
            threadgroup uint stat[32];
            if ((id & 31u) == 0u) stat[id >> 5u] = uint(bad);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (id < 32u) {
              const bool anyBad = simd_any(stat[id] != 0u);
              if (id == 0u) flag[0] = uchar(anyBad);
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
        vectorPairs: Bool = false, tiledRows: Bool = false, fraction: Bool = false,
        bandRun: (band: Int, run: Int)? = nil, vectorShape: (sg: Int, jobs: Int, band: Int)? = nil, words: Int = 0
    ) -> Launches? {
        guard enabled, rows % 4 == 0, (16 ... 128).contains(rows),
            let routerKernel, let base = Qwen4ExpExpertFront.wideGroupedHeader()
        else { return nil }
        // `words`, from 133958f7 (akki). Bit 0: eight activations of a slot in one aligned read; at 104 rows a lane keeps both of its reads
        // in registers. Bit 1: at 128 rows two neighbouring packets, often of the same expert, share a threadgroup.
        guard words == 0 || (vectorPairs && !tiledRows && !fraction && (rows == 104 || rows == 128)) else { return nil }
        let header = (words & 1 != 0 ? "#define GF_WORDS 1\n" + (rows == 104 ? "#define GF_BOTH_WORDS 1\n" : "") : "")
            + base + "\n" + Qwen4ExpLaneSums.header + "\n" + packetHeader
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
        // `bandRun`: another order for the SG32 / JG128 tiled launch. Each
        // (packet, tile) is still visited once by one SIMD group: same bits.
        if bandRun != nil {
            guard !grouped, sg == 32, stride == 128 else { return nil }
        }
        let band = bandRun?.band ?? (grouped ? (tall ? (sg == 8 ? 128 : 64) : 32) : (sg == 32 && stride == 128 ? 32 : 1))
        let runLength = bandRun?.run ?? (grouped ? (tall ? 1 : 2) : 4)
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
        plan.bandRun = bandRun
        guard !fraction || tiledRows, (!tiledRows || vectorPairs),
            !vectorPairs || ((rows == 24 || rows >= 96) && tiled && coefficients != nil),
            vectorShape.map({ vectorPairs && rows >= 96 && $0.jobs % $0.band == 0
                && $0.sg > 0 && 256 % $0.sg == 0 }) ?? true
        else { return nil }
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
                    const uint4 meta = *(const device uint4*)(s_r + 8u * vec_id);
                    #if defined(GF_TURN)
                    const uint4 params = (lane & 2u) ? meta.zwxy : meta;
                    #else
                    const uint4 params = meta;
                    #endif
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
            var packedText = projText
            if words & 2 != 0 {
                let place = "p * 256u + v * uint(SG) + simdgroup_index_in_threadgroup"
                guard rows == 128, let shape = vectorShape, shape.sg == 32, shape.jobs == 128,
                    packedText.components(separatedBy: place).count == 2 else { return nil }
                packedText = packedText.replacingOccurrences(
                    of: place,
                    with: "((p & ~1u) + simdgroup_index_in_threadgroup / 16u) * 256u + v * 32u + (p & 1u) * 16u + simdgroup_index_in_threadgroup % 16u")
            }
            let grouped = MLXFast.metalKernel(
                name: "qwen4_wide_group_front_pair_coeff_" + (words == 0 ? "" : "words\(words)_\(rows)_") + (fraction ? "fraction_" : "") + (tiledRows ? "four_rows" : (vectorPairs ? "vector" : (compact ? "compact" : "tiled"))),
                inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "jobs", "slots", "job_count"]
                    + (fraction ? ["raw", "outside"] : []),
                outputNames: ["yr"], source: packedText,
                header: (fraction ? "#define GF_FRAC 1\n" : "")
					+ (tiledRows ? "#define GF_FOUR_ROWS 1\n" : "")
					+ (words == 3 && rows == 128 && vectorPairs && !tiledRows ? "#define GF_TURN 1\n" : "") + packedHeader,
                ensureRowContiguous: true)
            // The compact 24-row loop uses a single band of 64 packets.
            // Later passes advance by 64 until the route list is exhausted.
            // Long windows keep nine bands of 32 packets.
            let groups = vectorPairs ? (vectorShape?.sg ?? 16) : sg
            let jobs = vectorPairs ? (vectorShape?.jobs ?? (rows == 24 ? 64 : 288)) : stride
            let packetWidth = vectorPairs ? (vectorShape?.band ?? (rows == 24 ? 64 : 32)) : band
            plan.paired = (grouped.prepare(
                template: [("T", DType.bfloat16), ("SG", groups), ("JG", jobs),
                           ("BAND", packetWidth), ("TILE_RUN", vectorPairs ? 1 : runLength)],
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
    /// accepts: both cut them from the same ids with the same source. `routed`:
    /// the cut into tiles for the tail, when the front made one.
    static func runWithPackets(
        _ l: Launches, _ a: [MLXArray]
    ) -> (outputs: [MLXArray], packets: [MLXArray], routed: Qwen4ExpAccelFront.Routed?)? {
        guard a.count == 14 else { return nil }
        let x = a[0], w_r = a[10], s_r = a[11], b_r = a[12], logits = a[13]
        guard x.shape == [1, l.rows, 2048], x.dtype == .bfloat16,
            logits.size == l.rows * 256, logits.dtype == .bfloat16
        else { return nil }
        if l.replay != nil, let out = runReplay(l, a) { return out }
        /// `x`, read only once `ready` is there. `depends` runs on the stream of the operation that made its input. The input of a
        /// compiled trace was made by none, so it would go to the C++ thread's own default stream, and every layer would wait for
        /// one stream after the other (0.45 ms). A reshape puts it on this stream.
        func after(_ ready: [MLXArray]) -> MLXArray {
            depends(input: x.reshaped([l.rows, 2048]).reshaped([1, l.rows, 2048]), dependencies: ready)
        }
        // With the matrix units the slots are cut twice: all into packets for the tail, and here those without a tile.
        let table = l.accel?.table(w_r, s_r, b_r)
        let place = l.matrix != nil && !sharedLate && (table != nil || sharedPlaceAll) ? sharedPlace(rows: l.rows) : .graph
        // The shared expert's activations, ready for its product.
        var ready = [MLXArray](), scoresInput = logits
        if place == .router, let matrix = l.matrix {
            ready = matrix.packed(after([logits]))
            guard !ready.isEmpty else { return nil }
            scoresInput = depends(input: logits, dependencies: [ready[0]])
        }
        let rs = l.router([scoresInput])
        guard rs.count == 2 else { return nil }
        let ids = rs[0], scores = rs[1]
        var routed: Qwen4ExpAccelFront.Routed?, tailRouted: Qwen4ExpAccelFront.Routed?
        func cut(_ ids: MLXArray) -> [MLXArray] {
            guard let accel = l.accel, table != nil else { return l.route([ids]) }
            routed = accel.routed(ids)
            if let route = l.tailRoute {
                // Beside the front's: what comes next waits for both, so the second one adds no barrier of its own.
                guard let own = routed, let other = Qwen4ExpAccelFront.routed(route, ids) else { return [] }
                routed?.all[0] = depends(input: own.all[0], dependencies: [other.place])
                routed?.place = depends(input: own.place, dependencies: [other.place])
                tailRouted = other
            }
            return routed?.all ?? []
        }
        let fourSum8 = l.sharedFourSum8
        let four = l.sharedFour
        var shared = [MLXArray]()
        let scaled: [MLXArray]
        let packets: [MLXArray]
        if let matrix = l.matrix {
            if place == .router {
                // router, prep, the product; then the route.
                scaled = l.prep([after([ids])])
                guard scaled.count == 2,
                    let output = matrix.apply(depends(inputs: ready, dependencies: [scaled[0]]), x, a)
                else { return nil }
                shared = output
                packets = cut(depends(input: ids, dependencies: [output[0]]))
                guard packets.count == 3 else { return nil }
            } else {
                if place == .graph, !sharedLate {
                    guard let output = matrix.apply(x, a) else { return nil }
                    shared = output
                }
                packets = cut(ids)
                guard packets.count == 3 else { return nil }
                scaled = l.prep([x])
                guard scaled.count == 2 else { return nil }
                if place == .tiles || place == .finish {
                    ready = matrix.packed(after([packets[0]]))
                    guard !ready.isEmpty else { return nil }
                }
            }
            if shared.isEmpty, place == .graph, routed == nil {
                let late = after([packets[0], scaled[0]])
                guard let output = matrix.apply(late, a) else { return nil }
                shared = output
            }
        } else if let fourSum8 {
            scaled = l.prep([x])
            guard scaled.count == 3 else { return nil }
            if !sharedLate {
                shared = fourSum8([x, scaled[2]] + a[1 ..< 10])
                guard shared.count == 2 else { return nil }
            }
            packets = cut(ids)
            guard packets.count == 3 else { return nil }
            if shared.isEmpty, routed == nil {
                let late = after([packets[0], scaled[0]])
                shared = fourSum8([late, scaled[2]] + a[1 ..< 10])
                guard shared.count == 2 else { return nil }
            }
        } else {
            if four == nil || !sharedLate {
                shared = four.map { $0(Array(a[0 ..< 10])) } ?? l.shared(a)
                guard shared.count == (four == nil ? 5 : 2) else { return nil }
            }
            packets = cut(ids)
            guard packets.count == 3 else { return nil }
            scaled = l.prep([x])
            guard scaled.count == 2 else { return nil }
            if shared.isEmpty, routed == nil, let four {
                let late = after([packets[0], scaled[0]])
                shared = four([late] + a[1 ..< 10])
                guard shared.count == 2 else { return nil }
            }
        }
        // Issue the range test with the initial row work. The packets still
        // depend on its answer when they need the unrounded input.
        let outside: [MLXArray]
        if let check = l.rangeCheck {
            let r = check([x])
            guard r.count == 1 else { return nil }
            outside = r
        } else {
            outside = []
        }
        let p: [MLXArray]
        var own = packets
        var tiles = [MLXArray]()
        var begun: (values: [MLXArray], read: [MLXArray])?, sharedRows = [MLXArray]()
        if let accel = l.accel, let table, let routed {
            // The product reads what `prep` writes beside the rows, so the barrier before the tiles is before the product too.
            func product(_ rows: MLXArray) -> MLXArray? {
                guard let matrix = l.matrix else { return nil }
                let read = matrix.packed(after([rows]))
                if matrix.settled != nil {
                    guard let started = matrix.start(read, x, a) else { return nil }
                    begun = (started, read)
                    return started[0]
                }
                guard let output = matrix.apply(read, x, a) else { return nil }
                shared = output
                return output[0]
            }
            guard let t = accel.tiles(
				x, after: [scaled[0]] + ready.prefix(1) + outside, w: w_r, routed, table, exact: [scaled[0], scaled[1], s_r, b_r],
				first: place == .first ? product : nil)
            else { return nil }
            (tiles, own) = (t.done, t.left)
        } else if !ready.isEmpty, place != .router {
            own[0] = depends(input: own[0], dependencies: [ready[0]])
        }
        if let paired = l.paired, let table = l.boundCoefficients ?? paired.bank.lookup(s_r, b_r) {
            if let rows = l.packedRows, let w = l.boundRows ?? rows.bank.lookup(w_r) {
                var inputs = [scaled[0], scaled[1], w, table, b_r, own[0], own[1], own[2]]
                if let out = outside.first {
                    inputs += [x, out]
                }
                p = rows.projection(inputs)
            } else {
                p = paired.projection([scaled[0], scaled[1], w_r, table, b_r, own[0], own[1], own[2]])
            }
        } else {
            p = l.proj([scaled[0], scaled[1], w_r, s_r, b_r, own[0], own[1], own[2]])
        }
        guard p.count == 1 else { return nil }
        var yr = p[0]
        if let begun, let matrix = l.matrix {
            // The shared product's open outputs, beside the launch that forms the tiles' open values again: behind the packets, before that one.
            guard let output = matrix.finish(depends(inputs: begun.values, dependencies: [yr]), begun.read, x, a), output.count >= 2 else { return nil }
            shared = Array(output.prefix(2))
            sharedRows = Array(output.dropFirst(2))
            yr = depends(input: yr, dependencies: [output[0]])
        }
        if shared.isEmpty, place != .finish {
            // Beside the tiles and the packets, as the last of them: `yr` lets `finish` start only after it.
            let late = after([yr])
            if let matrix = l.matrix, place == .tiles {
                shared = matrix.apply(depends(inputs: ready, dependencies: [yr]), x, a) ?? []
            } else if let matrix = l.matrix {
                shared = matrix.apply(late, a) ?? []
            } else if let fourSum8 {
                shared = fourSum8([late, scaled[2]] + a[1 ..< 10])
            } else if let four {
                shared = four([late] + a[1 ..< 10])
            }
            guard shared.count == 2 else { return nil }
            yr = depends(input: yr, dependencies: [shared[0]])
        }
        var tail = tailRouted ?? routed
        tail?.sharedRows = sharedRows
        if let accel = l.accel, let routed, let launch = accel.closing?.joined, let place = tail?.place {
            // The tail's rows pass with it.
            let out = launch([routed.place, yr] + tiles + [place])
            guard out.count == 4 else { return nil }
            yr = out[0]
            tail?.prepared = Array(out[1...])
        } else if let accel = l.accel, let routed {
            guard let joined = accel.join(tiles, packed: yr, scaled: Array(scaled[0 ..< 2]), bank: [w_r, s_r, b_r], routed)
            else { return nil }
            yr = joined
        }
        if shared.isEmpty, let matrix = l.matrix {
            shared = matrix.apply(depends(inputs: ready, dependencies: [yr]), x, a) ?? []
            guard shared.count == 2 else { return nil }
            yr = depends(input: yr, dependencies: [shared[0]])
        }
        return ([shared[0], shared[1], yr, ids, scores], tailRouted?.all ?? packets, tail)
    }

    /// `DARKBLOOM_QWEN4_REPLAY_SHARED_LAST=1`: the shared expert's product runs behind the routed experts' launch.
    private static let replaySharedLast = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_SHARED_LAST"] == "1"

    /// Route once for the tail. Replay has a separate fragment list, with its own assignment of slots.
    /// Call directly in load checks so the incumbent cannot mask a failed launch.
    private static func runReplay(
        _ l: Launches, _ a: [MLXArray], synthetic: Qwen4ExpReplayFront.Bank? = nil
    ) -> (outputs: [MLXArray], packets: [MLXArray], routed: Qwen4ExpAccelFront.Routed?)? {
        guard let replay = l.replay, let bank = synthetic ?? replay.bank(a[10], a[11], a[12]),
            let matrix = l.matrix, matrix.settled?.closeRows != nil, l.accel != nil, !sharedLate,
            sharedPlace(rows: l.rows) == .first
        else { return nil }
        let x = a[0]
        func after(_ ready: [MLXArray]) -> MLXArray {  // as in `runWithPackets`
            depends(input: x.reshaped([l.rows, 2048]).reshaped([1, l.rows, 2048]), dependencies: ready)
        }
        let rs = l.router([a[13]])
        guard rs.count == 2, var tail = Qwen4ExpAccelFront.routed(l.tailRoute ?? replay.tail, rs[0]) else { return nil }
        let route = replay.route([rs[0]]), scaled = replay.prep([x])
        guard route.count == 3, scaled.count == 3 else { return nil }
        // One barrier each: route, the tail's cut, prep and the packing of the shared expert's activations side by side; then its product and `tiles`.
        // MLX places a launch by its longest way to the output, so without the dependency `prep` would come beside the product, and `tiles` behind both.
        let cut = (depends(input: route[0], dependencies: [tail.place]), route[1], route[2])
        let packed = matrix.packed(after([cut.0, scaled[0]]))
        // Its product behind the routed experts' launch, its rows still beside the route (`5679e77a`, item 87).
        if replaySharedLast {
            let behind = depends(input: cut.0, dependencies: [packed[0]])
            let inputs: [MLXArray] = [scaled[0], scaled[1], scaled[2], bank.panel, bank.coef, behind, cut.1, cut.2]
            guard let z = replay.tiles(inputs).first,
                let started = matrix.start(depends(inputs: packed, dependencies: [z]), x, a),
                let shared = matrix.finish(started, packed, x, a), shared.count == 7
            else { return nil }
            tail.sharedRows = Array(shared.dropFirst(2))
            Qwen4ExpServedLog.note(.front, "replay, one launch", (2048, 1024, l.rows))
            return ([shared[0], shared[1], z, rs[0], rs[1]], tail.all, tail)
        }
        guard let started = matrix.start(packed, x, a) else { return nil }
        let frags = depends(input: cut.0, dependencies: [started[0]])
        let inputs: [MLXArray] = [scaled[0], scaled[1], scaled[2], bank.panel, bank.coef, frags, cut.1, cut.2]
        guard let z = replay.tiles(inputs).first else { return nil }
        let late = depends(inputs: started, dependencies: [z])
        guard let shared = matrix.finish(late, packed, x, a), shared.count == 7 else { return nil }
        // SlotSum orders the view of Z after sharedRows[0]. Leave prepared empty so
        // AccelTail packs Z using this cut's place beside the shared close.
        tail.sharedRows = Array(shared.dropFirst(2))
        Qwen4ExpServedLog.note(.front, "replay, one launch", (2048, 1024, l.rows))
        return ([shared[0], shared[1], z, rs[0], rs[1]], tail.all, tail)
    }

    // MARK: - Load-time selection

    /// Bit-check each shape against the stock wide front `stock` on three
    /// layers' real banks (every output, edge routes included), then race the
    /// exact shapes on cold banks. Selects the fastest, if it beats the stock.
    static func prepare(
        _ blocks: [Qwen35SparseMoeBlock], rows: Int, resident: inout Coefficients?,
        rowTiles: inout RowTiles?, accelTables: inout Qwen4ExpAccelFront.Tables?,
        sharedTables: inout Qwen4ExpSettledShared.Tables?, sharedBank: Qwen4ExpWideWindow.MatrixBank? = nil,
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
        // The SG32 / JG128 tiled front in bands of 128 packets, one tile per run (was band 32,
        // run 4). `DARKBLOOM_QWEN4_WIDE_FRONT_BAND128`: unset HELD (a GPU-confirmed saving of a few
        // percent of a host-timed front call sits inside the cutoff, so the incumbent becomes the
        // challenger and must be faster to stay); `race` a plain race; `force` after the bit
        // check; `0` off. A failed timing sample keeps the incumbent.
        let band128 = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_FRONT_BAND128"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if !["0", "off", "false", "no"].contains(band128 ?? ""),
            var candidate = launches(rows: rows, shared: shared, bandRun: (band: 128, run: 1))
        {
            candidate.sharedFour = l.sharedFour
            let prior = l
            let take = (try? withError { _ -> Bool in
                guard try matches(candidate, stock, banks, rows: rows) else { return false }
                if band128 == "force" { return true }
                let held = band128 != "race"
                var failed = false
                let challengerWins = try Qwen4ExpKernelChoice.preferAlternative(
                    held ? "held: wide front band128 run1 rows \(rows)" : "wide front band128 run1 rows \(rows)",
                    outputs: 5, timeGraphConstruction: false, trials: 14, cutoff: 0.985
                ) { alt, i in
                    let y = run((held ? !alt : alt) ? candidate : prior, cases[i]) ?? []
                    if y.isEmpty { failed = true }
                    return y
                }
                if failed { return false }
                return held ? !challengerWins : challengerWins
            }) ?? false
            if take { l = candidate }
            report(rows, "front band 128 / run 1 \(take ? "selected" : "kept incumbent")")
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
        let routedPrep = l.prep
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
        if let sharedBank, let matrix = makeSharedPair(sharedBank, rows: rows) {
            let prior = l
            var trial = prior
            trial.prep = routedPrep
            trial.matrix = matrix
            trial.sharedFourSum8 = nil
            let faster = (try? withError { fault -> Bool in
                guard try matches(trial, stock, banks, rows: rows) else { return false }
                // The traced block reuses its graph and may change its routed
                // projection below. Time only the two results computed here.
                // The check above still covers the whole front on each bank.
                let isolated = (rows == 24 || rows == 104 || rows == 128)
                    && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_TIME_SHARED")
                let count = isolated ? 2 : 5
                let won = try Qwen4ExpKernelChoice.preferAlternative(
                    "wide grouped gate/up fragments \(rows)", outputs: count,
                    timeGraphConstruction: !isolated, trials: isolated ? 26 : 16,
                    cutoff: isolated ? 0.97 : 0.993
                ) { alt, i in
                    guard let output = run(alt ? trial : prior, cases[i]) else { return [] }
                    return Array(output.prefix(count))
                }
                try fault.check()
                return won
            }) ?? false
            if faster { l = trial }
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
        let opening = rows == 24 && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_COMPACT")
        if wins, opening || rows >= 96,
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
                                coefficients: sample, vectorPairs: vector, bandRun: incumbent.bandRun)?.paired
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
        if wins, (opening || rows == 104 || rows == 128), let pair = l.paired,
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_FOUR_ROWS")
        {
            let incumbent = l
            let result = try? withError { fault -> (Launch, RowTiles)? in
                guard let sample = try rowTiles ?? RowTiles.pack(banks),
                    banks.allSatisfy({ sample.lookup($0[9]) != nil }),
                    let alt = launches(rows: rows, shared: shared, packetBand: incumbent.packetBand,
                        coefficients: pair.bank, vectorPairs: true, tiledRows: true)?.paired
                else { return nil }
                var candidate = incumbent
                candidate.packedRows = (alt.projection, sample)
                guard try matches(candidate, stock, banks, rows: rows),
                    try Qwen4ExpKernelChoice.preferAlternative(
                        "packed gate/up rows \(rows)", outputs: 5, timeGraphConstruction: false,
                        trials: 26, cutoff: 0.995,
                        run: { use, j in run(use ? candidate : incumbent, cases[j]) ?? [] })
                else { return nil }
                try fault.check()
                if let rowTiles { return (alt.projection, rowTiles) }
                let all = blocks.compactMap { bankInputs($0) }
                guard all.count == blocks.count,
                    let packed = try RowTiles.pack(all, reusing: sample)
                else { return nil }
                try fault.check()
                return (alt.projection, packed)
            }
            if let (projection, packed) = result {
                rowTiles = packed
                l.packedRows = (projection, packed)
                report(rows, "four packed rows selected")
            }
        }
        // A layout alone can miss its cutoff even when the combination
        // wins. Compare the full projection with whichever path is active.
        if wins, (rows == 24 || rows == 104 || rows == 128), let pair = l.paired, rowTilesFraction,
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_FOUR_ROWS"),
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_FRACTION"),
            let alt = launches(rows: rows, shared: shared, packetBand: l.packetBand,
                coefficients: pair.bank, vectorPairs: true, tiledRows: true, fraction: true)?.paired
        {
            let prior = l
            let check = rangeKernel.prepare(
                template: [("W", rows)], grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint8])
            let result = try? withError { fault -> RowTiles? in
                guard let sample = try rowTiles ?? RowTiles.pack(banks), sample.canShift,
                    banks.allSatisfy({ sample.lookup($0[9]) != nil })
                else { return nil }
                var candidate = prior
                candidate.packedRows = (alt.projection, sample)
                candidate.rangeCheck = check
                guard try matches(candidate, stock, banks, rows: rows),
                    try Qwen4ExpKernelChoice.preferAlternative(
                        "routed gate/up fractional codes \(rows)", outputs: 5,
                        timeGraphConstruction: false, trials: 28, cutoff: 0.993,
                        run: { use, j in run(use ? candidate : prior, cases[j]) ?? [] })
                else { return nil }
                try fault.check()
                if let rowTiles { return rowTiles }
                let all = blocks.compactMap { bankInputs($0) }
                guard all.count == blocks.count,
                    let packed = try RowTiles.pack(all, reusing: sample), packed.canShift
                else { return nil }
                try fault.check()
                return packed
            }
            if let result {
                rowTiles = result
                l.packedRows = (alt.projection, result)
                l.rangeCheck = check
                report(rows, "fractional gate/up codes selected")
            }
        }
        // Geometry E for whichever vector form was selected: SG32 / JG128 / band 128 / run 1
        // instead of SG16 / JG288 / band 32. Only the threadgroup -> (job, tile) map changes: each
        // (packet, tile) is still visited once by one SIMD group with the same per-output order,
        // on the same coefficient table or RowTiles. `DARKBLOOM_QWEN4_GF_VECTOR_E`: `0` off,
        // `force` after the bit check, `race` a plain challenger, unset held (the incumbent must
        // be faster to stay; a failed timing sample keeps the incumbent).
        let vectorE = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GF_VECTOR_E"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if wins, rows >= 96, !["0", "off", "false", "no"].contains(vectorE), let pair = l.paired,
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_VECTOR_PAIRS")
        {
            let incumbent = l
            let rowsForm = incumbent.packedRows != nil
            let fractionForm = rowsForm && incumbent.rangeCheck != nil
            var trial = incumbent
            // Same (packet, tile) visits and per-output order; only the job band schedule moves.
            let shape = rowsForm && rows == 104 && rowTilesW104Schedule
                ? (sg: 32, jobs: 192, band: 64) : (sg: 32, jobs: 128, band: 128)
            if let e = launches(
                rows: rows, shared: shared, packetBand: incumbent.packetBand, coefficients: pair.bank,
                vectorPairs: true, tiledRows: rowsForm, fraction: fractionForm,
                vectorShape: shape)?.paired
            {
                if let packed = incumbent.packedRows { trial.packedRows = (e.projection, packed.bank) }
                else { trial.paired = e }
                let held = vectorE != "race" && vectorE != "force"
                let form = fractionForm ? "fractional codes" : (rowsForm ? "four packed rows" : "vector pairs")
                let take = (try? withError { _ -> Bool in
                    guard try matches(trial, stock, banks, rows: rows) else { return false }
                    if vectorE == "force" { return true }
                    var failed = false
                    let challengerWins = try Qwen4ExpKernelChoice.preferAlternative(
                        held ? "held: vector E \(form) vs incumbent \(rows)"
                            : "vector E \(form) vs incumbent \(rows)", outputs: 5,
                        timeGraphConstruction: false, trials: 14, cutoff: 0.985,
                        run: { alt, i in
                            let y = run((held ? !alt : alt) ? trial : incumbent, cases[i]) ?? []
                            if y.count != 5 { failed = true }
                            return y
                        })
                    if failed { return false }
                    return held ? !challengerWins : challengerWins
                }) ?? false
                if take { l = trial }
                report(rows, "vector E \(form) \(take ? "selected" : "kept incumbent")\(held ? " (held)" : "")")
                if take, !rowsForm { readByWords(&l, blocks, rows: rows, shared: shared, bank: pair.bank, shape: shape) }
            }
        }
        if wins { accelerate(&l, blocks, rows: rows, banks: banks, tables: &accelTables, stock: stock) }
        if wins { settle(&l, blocks, rows: rows, tables: &sharedTables) }
        if wins { lock.withLock { selected[rows] = l } }
        report(rows, "bit-exact \(wins ? "selected" : "slower")")
    }

    /// `words` of `launches` for the packets' launch: it serves once every layer gives the bits of the launch before it, with all slots in
    /// packets. `DARKBLOOM_QWEN4_GF_WORDS`: the bits of `words` (default 3, at 104 rows 1); 0: none.
    private static let wordsMode = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GF_WORDS"].flatMap { Int($0) } ?? 3
    private static func readByWords(
        _ l: inout Launches, _ blocks: [Qwen35SparseMoeBlock], rows: Int, shared: Launch, bank: Coefficients, shape: (sg: Int, jobs: Int, band: Int)
    ) {
        let words = rows == 128 ? wordsMode & 3 : (rows == 104 ? wordsMode & 1 : 0), all = blocks.compactMap { bankInputs($0) }
        guard words != 0, all.count == blocks.count, l.accel == nil,
            let next = launches(
                rows: rows, shared: shared, packetBand: l.packetBand, coefficients: bank, vectorPairs: true, vectorShape: shape, words: words)?.paired
        else { return }
        let now = l
        l.paired = next
        let trial = l
        let same = (try? withError { fault -> Bool in
            for (i, own) in all.enumerated() {
                for (j, route) in [Route.uneven, .mixed, .random, .same].enumerated() {
                    let a = frontInputs(own, rows: rows, route: route, seed: 0x4746_7000 + 8 * i + j, scale: j == 3 ? 4 : 0.25)
                    guard let old = run(now, a), let new = run(trial, a), try Qwen4ExpExpertFront.matches(old, new) else { return false }
                }
                try fault.check()
            }
            return true
        }) ?? false
        if !same { l = now }
        report(rows, "packets, words \(words): " + (same ? "bit-exact on \(all.count) layers, serves" : "differs, not used"))
    }

    /// The matrix units for the busy experts. Every layer is compared with the front chosen so far, all outputs, bit for
    /// bit; then the two are raced on routes as uneven as a real window's. Anything else leaves the present front.
    private static func accelerate(
        _ l: inout Launches, _ blocks: [Qwen35SparseMoeBlock], rows: Int, banks: [[MLXArray]],
        tables: inout Qwen4ExpAccelFront.Tables?, stock: ([MLXArray]) -> [MLXArray]
    ) {
        guard Qwen4ExpAccelFront.enabled, Qwen4ExpAccelFront.widths.contains(rows) else { return }
        let all = blocks.compactMap { bankInputs($0) }, prior = l
        guard all.count == blocks.count else { return report(rows, "matrix units: banks unavailable") }
        var note = "error"
        let made = try? withError { fault -> Launches? in
            if tables == nil { tables = try Qwen4ExpAccelFront.Tables.make(all) }
            try fault.check()
			// Use the lower break-even point only for the full window with
			// independent routing. Retain the common cut for shared routes.
			let initial = Qwen4ExpAccelFront.frontCut
			let canLower = rows == 128 && initial.least == 14 && initial.split == 16
				&& initial != Qwen4ExpAccelFront.tailCut
				&& Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_FRONT_TILE_LEAST"] == nil
			let cut = canLower ? Qwen4ExpAccelFront.Cut(least: 12, split: 16) : initial
			guard let tables, let plan = Qwen4ExpAccelFront.makePlan(rows: rows, tables: tables, cut: cut) else {
                note = "no table"; return nil
            }
            var candidate = prior
            candidate.accel = plan
            guard try matches(candidate, stock, banks, rows: rows) else { note = "differs"; return nil }
            // A few large columns, as real activations have.
            let tall: MLXArray = which(
                MLXRandom.uniform(0.0 ..< 1.0, [1, 1, 2048], key: MLXRandom.key(0x4746_6000)) .< Float(0.004), Float(64), Float(1))
            let kinds: [(Route, Float)] = [(.uneven, 0.25), (.uneven, 1), (.same, 4), (.mixed, 0.05)]
            for (i, bank) in all.enumerated() {
                for (j, (route, scale)) in kinds.enumerated() {
                    var a = frontInputs(bank, rows: rows, route: route, seed: 0x4746_6100 + 8 * i + j, scale: scale)
                    if j == 1 { a[0] = contiguous((a[0].asType(.float32) * tall).asType(.bfloat16)) }
                    guard let want = run(prior, a), let got = run(candidate, a), try Qwen4ExpExpertFront.matches(want, got)
                    else { note = "layer \(i) input \(j) differs"; return nil }
                }
                try fault.check()
            }
            let cases = (0 ..< 8).map { i in
                frontInputs(all[(2 * i + 1) * all.count / 16], rows: rows, route: .uneven, seed: 0x4746_6800 + i, scale: 0.25)
            }
            // One after another, as in a round: a run takes a zero from the output of the run before it.
            let zero = MLXArray(Float(0)).asType(.bfloat16)
            var last: MLXArray?, calls = 0
            let won = try Qwen4ExpKernelChoice.preferAlternative(
                "routed experts on the matrix units \(rows)", outputs: 5, timeGraphConstruction: false, trials: 16, cutoff: 0.985
            ) { alt, i in
                var a = cases[(calls / 6 * 3 + i) % cases.count]
                calls += 1
                if i > 0, let last {
                    a[0] = a[0] + last
                    a[13] = a[13] + last
                }
                guard let out = run(alt ? candidate : prior, a) else { return [] }
                last = out[2][0, 0] * zero
                return out
            }
            try fault.check()
            guard won else {
                note = "cut \(cut.least)/\(cut.split), bit-exact on \(all.count) layers, slower"
                return nil
            }
            var best = candidate
            var bestCut = cut
            if Qwen4ExpAccelFront.leastRaceEnabled {
                for altLeast in [10, 8] where altLeast != cut.least {
                    let altCut = Qwen4ExpAccelFront.Cut(least: altLeast, split: cut.split)
                    guard let altPlan = Qwen4ExpAccelFront.makePlan(rows: rows, tables: tables, cut: altCut) else { continue }
                    var trial = prior
                    trial.accel = altPlan
                    guard (try? matches(trial, stock, banks, rows: rows)) == true else { continue }
                    var altOK = true
                    for (i, bank) in all.enumerated() where altOK {
                        for (j, (route, scale)) in kinds.enumerated() where altOK {
                            var a = frontInputs(bank, rows: rows, route: route, seed: 0x4746_6100 + 8 * i + j, scale: scale)
                            if j == 1 { a[0] = contiguous((a[0].asType(.float32) * tall).asType(.bfloat16)) }
                            guard let want = run(prior, a), let got = run(trial, a),
                                (try? Qwen4ExpExpertFront.matches(want, got)) == true
                            else { altOK = false; break }
                        }
                    }
                    guard altOK else { continue }
                    let incumbent = best
                    var last2: MLXArray?, calls2 = 0
                    let altWon = (try? Qwen4ExpKernelChoice.preferAlternative(
                        "routed experts cut \(altCut.least)/\(altCut.split) vs \(bestCut.least)/\(bestCut.split) \(rows)", outputs: 5,
                        timeGraphConstruction: false, trials: 16, cutoff: 0.99
                    ) { alt, i in
                        var a = cases[(calls2 / 6 * 3 + i) % cases.count]
                        calls2 += 1
                        if i > 0, let last2 {
                            a[0] = a[0] + last2
                            a[13] = a[13] + last2
                        }
                        guard let out = run(alt ? trial : incumbent, a) else { return [] }
                        last2 = out[2][0, 0] * zero
                        return out
                    }) ?? false
                    try fault.check()
                    if altWon {
                        best = trial
                        bestCut = altCut
                    }
                }
            }
            var tags = ["cut \(bestCut.least)/\(bestCut.split)"]
            // Race unified tile32+tile16 at NT=64, then 32, + 4-SG finishKernel against separate tile32/tile16 NT=32
            for nt in [64, 32] {
                guard let uniPlan = Qwen4ExpAccelFront.makePlan(rows: rows, tables: tables, cut: bestCut, unified64: true, columns: nt)
                else { continue }
                var trial = best
                trial.accel = uniPlan
                var uniOK = (try? matches(trial, stock, banks, rows: rows)) == true
                for (i, bank) in all.enumerated() where uniOK {
                    for (j, (route, scale)) in kinds.enumerated() where uniOK {
                        var a = frontInputs(bank, rows: rows, route: route, seed: 0x4746_6500 + 8 * i + j, scale: scale)
                        if j == 1 { a[0] = contiguous((a[0].asType(.float32) * tall).asType(.bfloat16)) }
                        guard let want = run(prior, a), let got = run(trial, a),
                            (try? Qwen4ExpExpertFront.matches(want, got)) == true
                        else { uniOK = false; break }
                    }
                }
                if uniOK {
                    let incumbent = best
                    var lastU: MLXArray?, callsU = 0
                    let uniWon = (try? Qwen4ExpKernelChoice.preferAlternative(
                        "routed front unified nt\(nt) \(rows)", outputs: 5,
                        timeGraphConstruction: false, trials: 16, cutoff: nt == 64 ? 1.0 : 0.99  // 64: the faster form in 16 races of 16, by 0.1 to 2.2 %
                    ) { alt, i in
                        var a = cases[(callsU / 6 * 3 + i) % cases.count]
                        callsU += 1
                        if i > 0, let lastU {
                            a[0] = a[0] + lastU
                            a[13] = a[13] + lastU
                        }
                        guard let out = run(alt ? trial : incumbent, a) else { return [] }
                        lastU = out[2][0, 0] * zero
                        return out
                    }) ?? false
                    try fault.check()
                    if uniWon {
                        best = trial
                        tags = [tags[0], "unified_nt\(nt)"]
                    }
                }
            }
            note = "\(tags.joined(separator: "+")), bit-exact on \(all.count) layers, selected"
            return best
        }
        if let made { l = made }
        report(rows, "matrix units: \(note)")
    }

    /// The shared expert's product on the matrix units. Every layer is compared with the launch chosen so far, both outputs, bit for bit, on all
    /// kinds of `Qwen4ExpSettledQ8.probes`; then each form is raced in the whole front, as in `accelerate`, against the best so far.
    private static func settle(
        _ l: inout Launches, _ blocks: [Qwen35SparseMoeBlock], rows: Int, tables: inout Qwen4ExpSettledShared.Tables?
    ) {
        typealias Settled = Qwen4ExpSettledShared
        guard Settled.enabled, Settled.widths.contains(rows), let present = l.matrix else { return }
        let all = blocks.compactMap { bankInputs($0) }
        guard all.count == blocks.count else { return }
        var note = "error"
        let made = try? withError { fault -> Launches? in
            if tables == nil { tables = try Settled.Tables.make(all.map { Array($0[0 ..< 6]) }, present.bank) }
            try fault.check()
            guard let tables else { note = "no table"; return nil }
            let kinds = Qwen4ExpSettledQ8.probes(w: rows, Settled.shape), zero = MLXArray(Float(0)).asType(.bfloat16)
            try checkedEval(kinds.map(\.x))
            let cases = (0 ..< 8).map { i in
                frontInputs(all[(2 * i + 1) * all.count / 16], rows: rows, route: .uneven, seed: 0x4746_6A00 + i, scale: 0.25)
            }
            var best = l, serving = "slower"
            for tall in Settled.tileRows[rows] ?? [] {
                guard let plan = Settled.makePlan(rows, tables, rows: tall) else { note = "no launch"; return nil }
                var trial = best
                trial.matrix?.settled = plan
                guard let next = trial.matrix else { return nil }
                for (i, bank) in all.enumerated() {
                    var equal = [MLXArray]()
                    for kind in kinds {
                        let a = [kind.x] + bank
                        guard let want = present.apply(kind.x, a), let got = next.apply(kind.x, a) else { note = "no output"; return nil }
                        equal += zip(want, got).map(Qwen4ExpSettledQ8.alike)
                    }
                    try checkedEval(equal)
                    if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) {
                        note = "layer \(i) differs on \(kinds[j / 2].name), \(plan.form)"
                        return nil
                    }
                }
                try fault.check()
                let incumbent = best
                var last: MLXArray?, calls = 0
                let won = try Qwen4ExpKernelChoice.preferAlternative(
                    "settled shared gate/up \(plan.form) \(rows)", outputs: 5, timeGraphConstruction: false, trials: 16, cutoff: 0.99
                ) { alt, i in
                    var a = cases[(calls / 6 * 3 + i) % cases.count]
                    calls += 1
                    if i > 0, let last {
                        a[0] = a[0] + last
                        a[13] = a[13] + last
                    }
                    guard let out = run(alt ? trial : incumbent, a) else { return [] }
                    last = out[2][0, 0] * zero
                    return out
                }
                try fault.check()
                if won { (best, serving) = (trial, "in \(plan.form), selected") }
            }
            note = "bit-exact on \(all.count) layers, \(serving)"
            return best
        }
        if let made { l = made }
        report(rows, "shared expert on the matrix units: \(note)")
    }

    /// The routed experts' tiles close their own open values, after the rest of the front is chosen: it serves once every layer gives the bits of
    /// the front before it, the four kinds of input `accelerate` compares.
    static func closeOnTiles(_ blocks: [Qwen35SparseMoeBlock], rows: Int) {
        guard let prior = served(rows: rows), let plan = prior.accel, let closing = Qwen4ExpAccelFront.closing(plan) else { return }
        let all = blocks.compactMap { bankInputs($0) }
        guard all.count == blocks.count else { return report(rows, "tiles that close: banks unavailable") }
        var next = prior
        next.accel = closing
        let trial = next
        let tall: MLXArray = which(
            MLXRandom.uniform(0.0 ..< 1.0, [1, 1, 2048], key: MLXRandom.key(0x4746_8000)) .< Float(0.004), Float(64), Float(1))
        let kinds: [(Route, Float)] = [(.uneven, 0.25), (.uneven, 1), (.same, 4), (.mixed, 0.05)]
        var note = "a launch failed"
        let same = (try? withError { fault -> Bool in
            for (i, own) in all.enumerated() {
                for (j, (route, scale)) in kinds.enumerated() {
                    var a = frontInputs(own, rows: rows, route: route, seed: 0x4746_8100 + 8 * i + j, scale: scale)
                    if j == 1 { a[0] = contiguous((a[0].asType(.float32) * tall).asType(.bfloat16)) }
                    guard let want = run(prior, a), let got = run(trial, a) else { return false }
                    guard try Qwen4ExpExpertFront.matches(want, got) else { note = "layer \(i) input \(j) differs"; return false }
                }
                try fault.check()
            }
            return true
        }) ?? false
        if same { lock.withLock { selected[rows] = trial } }
        report(rows, "tiles that close: " + (same ? "bit-exact on \(all.count) layers, serves" : "\(note), not used"))
    }

    /// The launches behind the products take in the tail's rows passes: the one behind the closing tiles that of the routed experts (from `f209fc24`,
    /// Meganpark980320), the one behind the shared expert's gate and up that of its down projection. The products of the tail then follow the front
    /// directly. They serve once every layer gives the front's values as before, and for the tail what its own passes make of them, bit for bit.
    static func joinTailRows(_ blocks: [Qwen35SparseMoeBlock], rows: Int) {
        guard let prior = served(rows: rows), prior.accel?.closing != nil, let served = Qwen4ExpWideGroupTail.served(rows: rows), let tail = served.accel,
            let launch = Qwen4ExpAccelTail.joinedRows(rows: rows, count: tail.count) else { return }
        let all = blocks.compactMap { bankInputs($0) }
        guard all.count == blocks.count else { return report(rows, "the tail's rows with the front: banks unavailable") }
        var routedOnly = prior
        routedOnly.accel?.closing?.joined = launch
        var forms = [(name: "routed", trial: routedOnly, whole: Qwen4ExpSlotSum.Plan?.none)]
        if let whole = served.slotSum, prior.matrix?.settled != nil, let close = Qwen4ExpSettledShared.closeWithRows(rows) {
            var both = routedOnly
            both.matrix?.settled?.closeRows = close
            forms.insert((name: "routed and shared", trial: both, whole: whole), at: 0)
        }
        let kinds: [(Route, Float)] = [(.uneven, 0.25), (.uneven, 1), (.same, 4), (.mixed, 0.05)], tiled = (rows + 15) / 16 * 16
        for (name, trial, whole) in forms {
            var note = "a launch failed"
            let same = (try? withError { fault -> Bool in
                for (i, own) in all.enumerated() {
                    var equal = [MLXArray]()
                    func compare(_ p: MLXArray, _ q: MLXArray, _ type: DType) { equal.append((p.view(dtype: type) .== q.view(dtype: type)).all()) }
                    for (j, (route, scale)) in kinds.enumerated() {
                        let a = frontInputs(own, rows: rows, route: route, seed: 0x4746_9100 + 8 * i + j, scale: scale)
                        guard let want = runWithPackets(prior, a), let got = runWithPackets(trial, a), let cut = got.routed, cut.prepared.count == 3,
                            cut.sharedRows.count == (whole == nil ? 0 : 5)
                        else { return false }
                        guard try Qwen4ExpExpertFront.matches(want.outputs, got.outputs) else { note = "layer \(i) input \(j) differs"; return false }
                        // The places of two launches differ, so the tail's own pass is compared on these.
                        let old = tail.prep([got.outputs[2], cut.place]), new = cut.prepared
                        guard old.count == 3 else { return false }
                        let on: MLXArray = cut.place .>= MLXArray(UInt32(1) << 31)
                        let at: MLXArray = which(on, bitwiseAnd(cut.place, MLXArray(UInt32(0xffff))), MLXArray(UInt32(0)))
                        let slots = 8 * rows + 32
                        for (p, q) in [(old[0].view(dtype: .uint16), new[0].view(dtype: .uint16)),
                            (old[1].view(dtype: .uint32).reshaped([slots, 32]), new[1].view(dtype: .uint32).reshaped([slots, 32]))]
                        {
                            let alike: MLXArray = (take(p, at, axis: 0) .== take(q, at, axis: 0)).all(axis: 1)
                            equal.append((alike .|| .!on).all())
                        }
                        equal.append((old[2] .== new[2]).all())
                        equal.append(on.any() .|| MLXArray(j == 3))
                        if let whole {
                            let old = whole.prep([got.outputs[0].reshaped([1, rows, 512])]), new = cut.sharedRows
                            guard old.count == 5 else { return false }
                            compare(old[0], new[0], .uint16)
                            compare(old[1], new[1], .uint32)
                            // The factors of the rows that fill up the last tile are written by neither.
                            compare(old[2].reshaped([tiled, -1])[0 ..< rows], new[2].reshaped([tiled, -1])[0 ..< rows], .uint16)
                            compare(old[3], new[3], .uint32)
                            compare(old[4], new[4], .uint8)
                        }
                    }
                    try checkedEval(equal)
                    try fault.check()
                    if let k = equal.firstIndex(where: { !$0.item(Bool.self) }) { note = "layer \(i): test \(k) of the tail's rows"; return false }
                }
                return true
            }) ?? false
            if same { lock.withLock { selected[rows] = trial } }
            report(rows, "the tail's rows (\(name)) with the front's last launches: " + (same ? "bit-exact on \(all.count) layers, serves" : "\(note), not used"))
            if same { return }
        }
    }

    private static func replayLogits(_ ids: [UInt32], rows: Int) -> MLXArray {
        var values = [Float](repeating: 0, count: rows * 256)
        for (i, e) in ids.enumerated() { values[i / 8 * 256 + Int(e)] = 2 + 0.1 * Float(i % 8) }
        return MLXArray(values, [rows, 256]).asType(.bfloat16)
    }

    /// Compare the unfilled serving launches through SlotSum, with lookup and with the
    /// bindings a trace will capture. Each side consumes its own cut (atomic tickets).
    private static func replayBlockFault(
        _ block: Qwen35SparseMoeBlock, layer: Int, bank: [MLXArray], prior: Launches, trial: Launches,
        accel: Qwen4ExpAccelTail.Plan, whole: Qwen4ExpSlotSum.Plan
    ) throws -> String? {
        let rows = trial.rows, slots = rows * 8, padded = (rows + 15) / 16 * 16
        guard trial.replay?.bound == nil,
            let trace = Qwen4ExpPairExperts.plansForTrace(block, rows: rows, candidate: trial),
            let bound = trace.front, bound.replay?.bound != nil, bound.matrix?.bound != nil,
            let boundSum = trace.tail?.slotSum, boundSum.bound != nil,
            let shared = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.downProj, rows: 4),
            let down = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([4, 8], dtype: .uint32))?.down,
            let sb = Qwen4ExpExpertTail.downSB(for: down)
        else { return "missing trace binding or down bank" }

        func tailInputs(_ f: [MLXArray]) -> [MLXArray] {
            [f[0], shared.weight, shared.scales, shared.biases, f[2], f[3], down.weight, sb, f[4], f[1]]
        }
        // Only the factors of padding rows are undefined (rows 104..<112).
        func bits(_ r: [MLXArray]) -> [MLXArray] {
            let factors = r[2].reshaped([padded, -1])[0 ..< rows]
            return [r[0], r[1].view(dtype: .uint32), factors, r[3].view(dtype: .uint32), r[4]]
        }

        // At 104, repeating eight experts leaves eight slots per expert in packets.
        // Cycle through 26 experts instead, giving each a full tile of 32.
        let packets = routeIDs(.singles, rows: rows, seed: 0x4746_7700 + layer)
        let tiled: [UInt32] = (0 ..< slots).map { UInt32(($0 % (slots / 32) + layer) % 256) }
        // The first 512 slots fill tiles of 16 when the cut allows it. The remaining
        // experts each get at most three slots, below every supported tile threshold.
        let busy = Qwen4ExpAccelFront.tailCut.least <= 16 ? 32 : 16
        let mixed: [UInt32] = (0 ..< slots).map { i in
            let expert = i < 512 ? i % busy : 32 + i % 224
            return UInt32((expert + layer) % 256)
        }
        let cases: [(String, [UInt32], Int)] = [("packets", packets, 0), ("mixed", mixed, 512), ("tiles", tiled, slots)]
        for (j, (kind, ids, count)) in cases.enumerated() {
            let key = MLXRandom.key(UInt64(0x4746_7800 + 4 * layer + j))
            let x = MLXRandom.normal([1, rows, 2048], key: key).asType(.bfloat16)
            let a: [MLXArray] = [x] + bank + [replayLogits(ids, rows: rows)]
            guard let old = runWithPackets(prior, a), let cut = old.routed,
                cut.prepared.count == 3, cut.sharedRows.count == 5,
                let want = whole(tailInputs(old.outputs), accel, cut)
            else { return "\(kind) incumbent block unavailable" }
            for (name, front, sum) in [("lookup", trial, whole), ("bound", bound, boundSum)] {
                guard let new = runReplay(front, a), let route = new.routed,
                    route.prepared.isEmpty, route.sharedRows.count == 5,
                    let got = sum(tailInputs(new.outputs), accel, route)
                else { return "\(kind) \(name) replay or SlotSum unavailable" }
                let standalone = whole.prep([new.outputs[0].reshaped([1, rows, 512])])
                guard standalone.count == 5 else { return "shared prep unavailable" }
                let on: MLXArray = route.place .>= MLXArray(UInt32(1) << 31)
                let actual = on.asType(.int32).sum()
                var expected: [MLXArray] = old.outputs + [want, MLXArray(Int32(count))]
                var observed: [MLXArray] = new.outputs + [got, actual]
                expected += bits(standalone)
                observed += bits(route.sharedRows)
                guard try Qwen4ExpExpertFront.matches(expected, observed) else { return "\(kind) \(name) block or rows differ" }
            }
        }
        return nil
    }

    /// Keep the incumbent intact until the panel, machine, front and whole-block checks pass.
    /// The caller reports the final decision after checking eager and compiled traces.
    static func serveReplay(
        _ blocks: [Qwen35SparseMoeBlock], rows: Int, panels: [Qwen4ExpPrefillMoEAhead.Panel?],
        stock: (_ layer: Int, _ x: MLXArray, _ logits: MLXArray) -> [MLXArray]?
    ) -> String {
        guard Qwen4ExpReplayFront.enabled, Qwen4ExpReplayFront.widths.contains(rows) else { return "off, disabled or unsupported width" }
        guard !sharedLate, sharedPlace(rows: rows) == .first else { return "off, requires first shared placement" }
        guard let prior = served(rows: rows), let tables = prior.accel?.tables,
            prior.accel?.closing?.joined != nil, prior.matrix?.settled?.closeRows != nil
        else { return "off, both front joins required" }
        guard let tail = Qwen4ExpWideGroupTail.served(rows: rows), tail.form == 1, tail.sharedProj != nil,
            let accel = tail.accel, let whole = tail.slotSum
        else { return "off, requires accelerated form-1 tail and SlotSum" }
        guard blocks.count == 40, panels.count == blocks.count, panels.allSatisfy({ $0 != nil })
        else { return "off, missing prompt panels" }
        let start = Date(), all = blocks.compactMap { bankInputs($0) }
        guard all.count == blocks.count else { return "off, missing front banks" }
        var packets = prior
        packets.accel = nil
        packets.tailRoute = nil
        var note = "a launch failed"
        let made = try? withError { fault -> Launches? in
            guard let banks = try Qwen4ExpReplayFront.Banks.make(all, panels: panels, tables: tables),
                let plan = Qwen4ExpReplayFront.makePlan(rows: rows, banks: banks),
                let filled = Qwen4ExpReplayFront.makePlan(rows: rows, banks: banks, filled: true)
            else { note = "a panel has another layout or differs"; return nil }
            try fault.check()
            func input(_ x: [UInt16]) -> MLXArray { MLXArray(x, [1, rows, 2048]).view(dtype: .bfloat16) }
            func logits(_ ids: [UInt32]) -> MLXArray { replayLogits(ids, rows: rows) }
            var serve = prior, probe = prior
            serve.replay = plan
            probe.replay = filled
            let candidate = serve, checking = probe
            func replayed(_ a: [MLXArray], bank: Qwen4ExpReplayFront.Bank? = nil) -> [MLXArray]? {
                runReplay(checking, a, synthetic: bank)?.outputs
            }
            let built = Qwen4ExpReplayFront.Built()
            let beside: [MLXArray] = Array(all[0][0 ..< 9]) + built.bank
            var plainly = packets
            plainly.paired = nil
            plainly.packedRows = nil
            plainly.rangeCheck = nil
            func synthetic(_ x: MLXArray, _ ids: [UInt32]) -> [MLXArray] {
                [x] + beside + [logits(ids)]
            }
            if let wrong = try Qwen4ExpReplayFront.machineFault(
                rows: rows, plan: filled, built: built,
                packets: { run(plainly, synthetic($0, $1)) },
                whole: { replayed(synthetic($0, $1), bank: built.replay) })
            { note = wrong; return nil }
            try fault.check()
            let tall: MLXArray = which(
                MLXRandom.uniform(0.0 ..< 1.0, [1, 1, 2048], key: MLXRandom.key(0x4746_6000)) .< Float(0.004), Float(64), Float(1))
            let routes: [Route] = [.uneven, .mixed, .same, .copy, .random, .singles], scales: [Float] = [0.25, 1, 4, 0.05, 1e-36, 0]  // 0: large columns
            for (i, bank) in all.enumerated() {
                let scale = scales[(i + i / 6) % 6]
                var b = frontInputs(bank, rows: rows, route: routes[i % 6], seed: 0x4746_7400 + i, scale: scale == 0 ? 1 : scale)
                if scale == 0 { b[0] = contiguous((b[0].asType(.float32) * tall).asType(.bfloat16)) }
                let telling = Qwen4ExpReplayFront.tellingInputs(rows: rows, layer: i)
                let a: [MLXArray] = [input(telling.x)] + bank + [logits(telling.ids)]
                guard let now = run(prior, a), let order = run(packets, a),
                    let usual = stock(i, a[0], a[13]), let got = replayed(a),
                    let nowB = run(prior, b), let usualB = stock(i, b[0], b[13]), let gotB = replayed(b)
                else { note = "layer \(i) front unavailable"; return nil }
                var expected: [MLXArray] = now + order + usual
                var observed: [MLXArray] = got + got + got
                expected += nowB + usualB
                observed += gotB + gotB
                guard try Qwen4ExpExpertFront.matches(expected, observed)
                else { note = "layer \(i) front differs"; return nil }
                if let wrong = try replayBlockFault(
                    blocks[i], layer: i, bank: bank, prior: prior, trial: candidate, accel: accel, whole: whole)
                { note = "layer \(i) \(wrong)"; return nil }
                try fault.check()
            }
            let checked = "bit-exact on \(all.count) layers in \(String(format: "%.1f", Date().timeIntervalSince(start))) s"
            let cases = (0 ..< 8).map { i in
                frontInputs(all[(2 * i + 1) * all.count / 16], rows: rows, route: .uneven, seed: 0x4746_7600 + i, scale: 0.25)
            }
            let zero = MLXArray(Float(0)).asType(.bfloat16)
            var last: MLXArray?, calls = 0
            let won = try Qwen4ExpKernelChoice.preferAlternative(
                "routed front replay \(rows)", outputs: 5, timeGraphConstruction: false, trials: 24, cutoff: 0.985
            ) { alt, i in
                var a = cases[(calls / 6 * 3 + i) % cases.count]
                calls += 1
                if i > 0, let last {
                    a[0] = a[0] + last
                    a[13] = a[13] + last
                }
                let front = alt ? runReplay(candidate, a)?.outputs : run(prior, a)
                guard let out = front else { return [] }
                last = out[2][0, 0] * zero
                return out
            }
            try fault.check()
            note = won ? checked : "chooser kept incumbent, \(checked)"
            return won ? candidate : nil
        }
        guard var made else { return "off, \(note)" }
        // All layers were compared above. The traces of these keep the front beside the replay.
        let skipped = Qwen4ExpReplayFront.skips.filter(blocks.indices.contains).sorted()
        made.replay?.without = Set(skipped.map { ObjectIdentifier(blocks[$0]) })
        lock.withLock { selected[rows] = made }
        return "serves all layers but \(skipped), \(note)"
    }

    static func dropReplay(rows: Int) -> Bool {
        lock.withLock {
            guard selected[rows]?.replay != nil else { return false }
            selected[rows]?.replay = nil
            return true
        }
    }

    /// Back to the tail's own rows passes. True if that changed anything.
    static func dropJoinedRows(rows: Int) -> Bool {
        lock.withLock {
            guard selected[rows]?.accel?.closing?.joined != nil else { return false }
            selected[rows]?.accel?.closing?.joined = nil
            selected[rows]?.matrix?.settled?.closeRows = nil
            selected[rows]?.replay = nil
            return true
        }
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

    enum Route { case copy, random, same, singles, mixed, uneven }

    /// Expert ids per row: `copy` keeps about five of the previous row's eight,
    /// `same` gives every row one set, `singles` gives every slot its own
    /// expert, `mixed` gives expert loads 1...4 and more, `uneven` loads as in real
    /// windows: some 120 experts, the first with two thirds of the rows.
    static func routeIDs(_ route: Route, rows: Int, seed: Int) -> [UInt32] {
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
        case .uneven:
            let order = sample(Array(0 ..< 256), 256)
            for _ in 0 ..< rows {
                let keys = (0 ..< 256).map { i -> (Double, Int) in
                    let u = (Double(next(1 << 30)) + 0.5) / Double(1 << 30)
                    return (-0.48 * Double(i).squareRoot() - log(-log(u)), order[i])
                }
                out += keys.sorted { $0.0 > $1.0 }.prefix(8).map(\.1)
            }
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

    /// `DARKBLOOM_QWEN4_SHARED_FOUR_BESIDE_FRONT=0`: the standalone tiles run beside the route, and the routed front waits for them.
    static let besideFront = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SHARED_FOUR_BESIDE_FRONT")

    /// The shared expert's tiles for a front of routed experts only. They take the route's ids as a last input and do not read them:
    /// MLX then sets its barrier before these tiles, and they run beside the routed front.
    static func standaloneSharedFourLaunch(rows: Int) -> Launch? {
        guard sharedFourEnabled, let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
        return sharedFourLaunch(rows: rows, header: base + "\n" + Qwen4ExpLaneSums.header, after: besideFront)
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

    private static func sharedFourLaunch(rows: Int, header: String, after: Bool = false) -> Launch? {
        guard sharedFourEnabled, rows % 4 == 0 else { return nil }
        let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        let kernel = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_shared4" + (after ? "_after" : ""),
            inputNames: ["x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l"] + (after ? ["ids"] : []),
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
        template <typename T, int C, bool FRACTION = false>
        __attribute__((always_inline)) inline void gf_packet(
            const device T* xs, const device float* sums, const device uint32_t* w_r,
            const device T* s_r, const device T* b_r, const thread uint* sl, uint cnt,
            uint base, uint out_row, uint lane, device T* yr) {
          constexpr uint N = 512u, K = 2048u;
          // A three-slot packet uses twelve dot products. Only the final
          // butterfly is padded, keeping its lane order and first 12 owners.
          constexpr int PAD = C == 3 ? 16 : 4 * C;
        // Put the owner of bit 1 first in each lane before the reduction.
        // Four full slots can also be exchanged across bits 2 and 3. Keep
        // the order within a dot product and every XOR butterfly step.
        #if defined(GF_TURN)
        const uint side = lane & 2u, exchange = C == 4 ? ((lane >> 2) & 3u) : 0u;
        #else
        constexpr uint side = 0u, exchange = 0u;
        #endif
          float acc[PAD] = {};
          #pragma clang loop unroll(disable)
          for (uint k = 0u; k < K; k += 512u) {
            float q[4 * C] = {}, sum[C];
            uint2 pw[4];
            #if defined(GF_FOUR_ROWS)
            const uint unit = (tile_id * 4u + (k >> 9)) * 32u + lane;
            const uint4 gates = *(const device uint4*)(w_r + unit * 8u);
            const uint4 ups = *(const device uint4*)(w_r + unit * 8u + 4u);
            pw[0] = gates.xy; pw[1] = gates.zw; pw[2] = ups.xy; pw[3] = ups.zw;
            #else
            _Pragma("clang loop unroll(full)")
            for (uint a = 0; a < 4u; ++a) {
        const uint row = base + (a & 1u) + ((a ^ side) >> 1) * N;
              #if defined(GF_WORDS)
              pw[a] = *(const device uint2*)(w_r + uint(row) * 256u + (k >> 3) + lane * 2u);
              #else
              pw[a] = uint2(*(const device packed_uint2*)(
                  w_r + uint(row) * 256u + (k >> 3) + lane * 2u));
              #endif
            }
            #endif
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(C); ++j)
        sum[j] = sums[(sl[j ^ exchange] >> 3u) * 128u + (k >> 4) + lane];
            #if defined(GF_BOTH_WORDS)
            float4 xa[2][C], xb[2][C];
            _Pragma("clang loop unroll(full)")
            for (uint widx = 0u; widx < 2u; ++widx) {
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < uint(C); ++j) {
        const uint4 eight = *(const device uint4*)(xs + uint(sl[j ^ exchange] >> 3u) * K + k + lane * 16u + widx * 8u);
                xa[widx][j] = float4(as_type<vec<T, 4>>(eight.xy));
                xb[widx][j] = float4(as_type<vec<T, 4>>(eight.zw));
              }
            }
            _Pragma("clang loop unroll(full)")
            for (uint a = 0; a < 4u; ++a) {
              _Pragma("clang loop unroll(full)")
              for (uint widx = 0u; widx < 2u; ++widx) {
                thread const float4* xv0 = xa[widx];
                thread const float4* xv1 = xb[widx];
            #else
            _Pragma("clang loop unroll(full)")
            for (uint widx = 0u; widx < 2u; ++widx) {
              float4 xv0[C], xv1[C];
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < uint(C); ++j) {
        const uint bx = uint(sl[j ^ exchange] >> 3u) * K + k + lane * 16u + widx * 8u;
                #if defined(GF_WORDS)
                const uint4 eight = *(const device uint4*)(xs + bx);
                xv0[j] = float4(as_type<vec<T, 4>>(eight.xy));
                xv1[j] = float4(as_type<vec<T, 4>>(eight.zw));
                #else
                xv0[j] = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(xs + bx))));
                xv1[j] = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(xs + bx + 4u))));
                #endif
              }
              _Pragma("clang loop unroll(full)")
              for (uint a = 0; a < 4u; ++a) {
            #endif
                const uint w = pw[a][widx];
                float4 wd0, wd1;
                if constexpr (FRACTION) {
                  const ushort2 pair = as_type<ushort2>(w);
                  const ushort4 sh = ushort4(0, 4, 8, 12);
                  wd0 = float4(as_type<half4>((ushort4(pair.x) >> sh) & ushort4(15)));
                  wd1 = float4(as_type<half4>((ushort4(pair.y) >> sh) & ushort4(15)));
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
        const uint row = base + (a & 1u) + ((a ^ side) >> 1) * N;
              const uint g = row * 32u + (lane >> 2) + (k >> 6);
              const float sc = float(s_r[g]), bi = float(b_r[g]);
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < uint(C); ++j)
                acc[4u * j + a] += (FRACTION ? sc * 0x1p24f : sc) * q[4u * j + a] + sum[j] * bi;
            }
          }
          // Lane 4j + a ends with the sum of output a (gate, gate, up, up) of slot j.
        const float s = qwen4_lane_sum<PAD>(acc, lane ^ side ^ (exchange << 2));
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
        #if defined(GF_FRAC)
        // The uncommon path keeps the original x scaling. Process one
        // token at a time so the fallback needs only four accumulators.
        if (__builtin_expect(outside[0] != 0u, 0)) {
          _Pragma("clang loop unroll(disable)")
          for (uint j = 0u; j < cnt; ++j)
            gf_packet<T, 1>(xs, sums, w_r, s_r, b_r, sl + j, 1u, base, out_row, lane, yr);
        } else {
          if (cnt == 4u) {
            gf_packet<T, 4, true>(raw, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
          } else if (cnt == 3u) {
            gf_packet<T, 3, true>(raw, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
          } else if (cnt == 2u) {
            gf_packet<T, 2, true>(raw, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
          } else {
            gf_packet<T, 1, true>(raw, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
          }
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
