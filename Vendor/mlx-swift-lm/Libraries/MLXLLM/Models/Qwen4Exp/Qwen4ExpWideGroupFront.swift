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
// the router is the stock `scalarLaneRoute`.
//
// Every per-lane expression, the dot product order and the lane-sum butterfly
// are the stock ones, so the output is bit-identical; it is bit-checked against
// the stock wide front at load and falls back on any difference. The grouped
// front is raced against the stock front on real banks and selected only when
// it wins.
//
// Kill switch: `DARKBLOOM_QWEN4_WIDE_GROUPED_FRONT=0`.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpWideGroupFront {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_GROUPED_FRONT")
    static let groupedShared = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_GROUPED_SHARED")
    static let frontSBEnabled: Bool = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_FRONT_SB"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(r ?? "")
    }()

    struct Launches {
        let router: Launch
        let route: Launch
        let shared: Launch
        let sharedGrouped: Bool
        let packedSB: Bool
        let prep: Launch
        let proj: Launch
        let rows: Int
    }

    private final class FrontSBBank: @unchecked Sendable {
        let weight: MLXArray
        let sb: MLXArray
        init(weight: MLXArray, sb: MLXArray) { self.weight = weight; self.sb = sb }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Launches]()
    nonisolated(unsafe) private static var frontSBBanks = [ObjectIdentifier: FrontSBBank]()

    private static let packFrontSBKernel = MLXFast.metalKernel(
        name: "qwen4_pack_front_sb", inputNames: ["s", "b"], outputNames: ["sb"],
        source: """
            const uint i = thread_position_in_grid.x;
            const ushort4 sv = ushort4(*(const device packed_ushort4*)((const device ushort*)s + i * 4u));
            const ushort4 bv = ushort4(*(const device packed_ushort4*)((const device ushort*)b + i * 4u));
            const uint4 out = uint4(sv) | (uint4(bv) << 16u);
            *(device packed_uint4*)(sb + i * 4u) = packed_uint4(out);
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static func frontSB(forWeight w: MLXArray) -> MLXArray? {
        let hit = lock.withLock { frontSBBanks[ObjectIdentifier(w)] }
        guard let hit, hit.weight === w else { return nil }
        return hit.sb
    }

    private static func packFrontSB(_ blocks: [Qwen35SparseMoeBlock]) -> Bool {
        guard frontSBEnabled, Device.defaultDevice().deviceType == .gpu else { return false }
        let dummy = MLXArray.zeros([1, 8], dtype: .uint32)
        var pending = [(w: MLXArray, sb: MLXArray)]()
        func flush() {
            guard !pending.isEmpty else { return }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(pending.map(\.sb))
            lock.withLock {
                for p in pending { frontSBBanks[ObjectIdentifier(p.w)] = FrontSBBank(weight: p.w, sb: p.sb) }
            }
            pending.removeAll(keepingCapacity: true)
        }
        for blk in blocks {
            guard let b = blk.switchMLP.qwen4DecodeBanks(dummy)?.gateUp,
                b.bits == 4, b.groupSize == 64, b.weight.dtype == .uint32,
                b.scales.dtype == .bfloat16, b.biases.dtype == .bfloat16,
                b.scales.shape == [256, 1024, 32], b.biases.shape == [256, 1024, 32]
            else { return false }
            if frontSB(forWeight: b.weight) != nil { continue }
            guard let sb = packFrontSBKernel(
                [b.scales, b.biases], grid: (256 * 1024 * 32 / 4, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[256, 1024, 32]], outputDTypes: [.uint32]).first
            else { return false }
            pending.append((b.weight, sb))
            if pending.count >= 8 { flush() }
        }
        flush()
        return true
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

    static func launches(rows: Int, shared: Launch, useGroupedShared: Bool = false, usePackedSB: Bool = false) -> Launches? {
        guard enabled, rows % 4 == 0, (16 ... 128).contains(rows),
            let routerKernel, let base = Qwen4ExpExpertFront.wideGroupedHeader()
        else { return nil }
        let header = base + "\n" + Qwen4ExpLaneSums.header + "\n#define GF_SB \(usePackedSB ? 1 : 0)\n" + packetHeader
        let tall = rows > 32
        let baseProjSource = usePackedSB
            ? projSource.replacingOccurrences(of: "s_r, b_r,", with: "sb_r,")
            : projSource
        let projText: String
        if tall {
            guard let text = Qwen4ExpWideGroupTail.tallSource(
                baseProjSource, count: "tiles", z: "z") else { return nil }
            projText = text
        } else {
            projText = baseProjSource
        }
        let route = Qwen4ExpWideGroupTail.routeLaunch(rows: rows, name: "qwen4_wide_group_front_route")
        let proj = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_packets" + (usePackedSB ? "_sb" : "") + (tall ? "_tall" : ""),
            inputNames: ["xs", "sums", "w_r"] + (usePackedSB ? ["sb_r"] : ["s_r", "b_r"]) + ["jobs", "slots", "job_count"],
            outputNames: ["yr"], source: projText, header: header, ensureRowContiguous: true)
        let sharedG = useGroupedShared && rows >= 24 && rows % 4 == 0 && rows <= 128
        let sharedLaunch: Launch
        if sharedG {
            let sk = MLXFast.metalKernel(
                name: "qwen4_wide_group_front_shared_g",
                inputNames: ["x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l"],
                outputNames: ["y", "yl"], source: sharedGroupSource, header: header,
                ensureRowContiguous: true)
            sharedLaunch = sk.prepare(
                template: [("T", DType.bfloat16), ("W", rows)],
                grid: (32, 8, 129), threadGroup: (32, 8, 1),
                outputShapes: [[1, rows, 512], [1, rows, 1]],
                outputDTypes: [.bfloat16, .bfloat16])
        } else {
            sharedLaunch = shared
        }
        return Launches(
            router: routerKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (32, rows, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, 8], [rows, 8]], outputDTypes: [.uint32, .bfloat16]),
            route: route,
            shared: sharedLaunch,
            sharedGrouped: sharedG,
            packedSB: usePackedSB,
            prep: prepKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (128, rows, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, rows, 2048], [rows, 128]], outputDTypes: [.bfloat16, .float32]),
            proj: proj.prepare(
                template: [("T", DType.bfloat16)] + (tall ? [("JG", 2 * rows)] : []),
                grid: (32, 1, 256 * (tall ? 2 * rows : 256)), threadGroup: (32, 1, 1),
                outputShapes: [[8 * rows, 512]], outputDTypes: [.bfloat16]),
            rows: rows)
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
        let shared = l.sharedGrouped ? l.shared(Array(a[0 ..< 10])) : l.shared(a)
        guard shared.count >= 2 else { return nil }
        let packets = l.route([ids])
        guard packets.count == 3 else { return nil }
        let scaled = l.prep([x])
        guard scaled.count == 2 else { return nil }
        let p: [MLXArray]
        if l.packedSB {
            guard let sb = frontSB(forWeight: w_r) else { return nil }
            p = l.proj([scaled[0], scaled[1], w_r, sb, packets[0], packets[1], packets[2]])
        } else {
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
        _ blocks: [Qwen35SparseMoeBlock], rows: Int, stock: ([MLXArray]) -> [MLXArray]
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
        let sbOK = frontSBEnabled && packFrontSB(blocks)
        var chosen: Launches? = nil
        var tag = ""
        for (gs, sb) in [(groupedShared, sbOK), (false, sbOK), (false, false)] {
            if chosen != nil { break }
            if (gs && !groupedShared) || (sb && !sbOK) { continue }
            guard let cand = launches(rows: rows, shared: shared, useGroupedShared: gs, usePackedSB: sb) else { continue }
            let ok = (try? withError { _ in try matches(cand, stock, banks, rows: rows) }) ?? false
            if ok { chosen = cand; tag = "(sharedG=\(gs),sb=\(sb))" }
            else { report(rows, "MISMATCH (sharedG=\(gs),sb=\(sb))") }
        }
        guard let l = chosen else {
            report(rows, "MISMATCH"); return
        }
        let cases = (0 ..< 3).map { i in
            frontInputs(banks[i], rows: rows, route: .copy, seed: 0x4746_0000 + i)
        }
        let wins = (try? withError { _ in
            try Qwen4ExpKernelChoice.preferAlternative(
                "wide grouped vs stock front \(rows)", outputs: 5,
                timeGraphConstruction: false, trials: 10, cutoff: 0.97
            ) { alt, i in
                let y: [MLXArray]? = alt ? run(l, cases[i]) : stock(cases[i])
                return y ?? []
            }
        }) ?? false
        if wins { lock.withLock { selected[rows] = l } }
        report(rows, "\(tag) bit-exact \(wins ? "selected" : "slower")")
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

    // MARK: - Kernel

    // Each threadgroup (one SIMD group) owns one packet of at most four slots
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
        template <typename T, int C>
        __attribute__((always_inline)) inline void gf_packet(
            const device T* xs, const device float* sums, const device uint32_t* w_r,
        #if GF_SB
            const device uint32_t* sb_r,
        #else
            const device T* s_r, const device T* b_r,
        #endif
            const thread uint* sl, uint cnt,
            uint base, uint out_row, uint lane, device T* yr) {
          constexpr uint N = 512u, K = 2048u;
          float acc[4 * C] = {};
          #pragma clang loop unroll(disable)
          for (uint k = 0u; k < K; k += 512u) {
            float q[4 * C] = {}, sum[C];
            uint2 pw[4];
            _Pragma("clang loop unroll(full)")
            for (uint a = 0; a < 4u; ++a) {
              const uint row = base + (a & 1u) + (a >> 1) * N;
              pw[a] = uint2(*(const device packed_uint2*)(
                  w_r + size_t(row) * 256u + (k >> 3) + lane * 2u));
            }
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(C); ++j)
              sum[j] = sums[(sl[j] >> 3u) * 128u + (k >> 4) + lane];
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 4u; ++h) {
              float4 xv[C];
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < uint(C); ++j)
                xv[j] = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(
                    xs + size_t(sl[j] >> 3u) * K + k + lane * 16u + h * 4u))));
              _Pragma("clang loop unroll(full)")
              for (uint a = 0; a < 4u; ++a) {
                const uint ws = (h & 1u) ? pw[a][h >> 1] >> 16 : pw[a][h >> 1] & 0xffffu;
                const float4 wd = float4(
                    float(half(ushort(ws & 0xfu))), float(half(ushort(ws & 0xf0u))),
                    float(half(ushort(ws & 0xf00u))), float(half(ushort(ws & 0xf000u))));
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < uint(C); ++j)
                  q[4u * j + a] += (xv[j].x * wd.x + xv[j].y * wd.y
                                    + xv[j].z * wd.z + xv[j].w * wd.w);
              }
            }
            _Pragma("clang loop unroll(full)")
            for (uint a = 0; a < 4u; ++a) {
              const uint row = base + (a & 1u) + (a >> 1) * N;
              const uint g = row * 32u + (lane >> 2) + (k >> 6);
        #if GF_SB
              const ushort2 pr = as_type<ushort2>(sb_r[g]);
              const float sc = float(as_type<T>(pr.x)), bi = float(as_type<T>(pr.y));
        #else
              const float sc = float(s_r[g]), bi = float(b_r[g]);
        #endif
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < uint(C); ++j)
                acc[4u * j + a] += sc * q[4u * j + a] + sum[j] * bi;
            }
          }
          // Lane 4j + a ends with the sum of output a (gate, gate, up, up) of slot j.
          const float s = qwen4_lane_sum<4 * C>(acc, lane);
          const T a = T(s);
          const T b = T(simd_shuffle_down(s, ushort(2)));
          const uint j = lane >> 2, o = lane & 3u;
          if (j < cnt && o < 2u) {
            const T sv = Qwen4SharedSigmoid()(a);
            const T v = a * sv;
            yr[size_t(sl[j]) * N + out_row + o] = v * b;
          }
        }

        """

    static let sharedGroupSource = """
        const uint n_tile = threadgroup_position_in_grid.z;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        if (n_tile < 128u) {
          const int out_row = int(n_tile) * 4;
          const device uint8_t* g8 = (const device uint8_t*)w_g + out_row * 2048 + int(lane) * 8;
          const device uint8_t* u8 = (const device uint8_t*)w_u + out_row * 2048 + int(lane) * 8;
          const int gi = out_row * 16 + int(lane) / 16;
          for (uint base_t = 0u; base_t < uint(W); base_t += 32u) {
            const uint t0 = base_t + sg * 4u;
            if (t0 >= uint(W)) continue;
            float gate[4][4] = {};
            float up[4][4] = {};
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 2048; k += 256) {
              uint2 gw[4], uw[4];
              T gs_r[4], gb_r[4], us_r[4], ub_r[4];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < 4; ++r) {
                const int o = r * 2048 + k, q = gi + r * 16 + k / 128;
                gw[r] = uint2(*(const device packed_uint2*)(g8 + o));
                uw[r] = uint2(*(const device packed_uint2*)(u8 + o));
                gs_r[r] = s_g[q]; gb_r[r] = b_g[q];
                us_r[r] = s_u[q]; ub_r[r] = b_u[q];
              }
              _Pragma("clang loop unroll(full)")
              for (uint j = 0; j < 4u; ++j) {
                float xv[8];
                const float sum = pair_load_vector8<T>(x + (t0 + j) * 2048u + lane * 8u + uint(k), xv);
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < 4; ++r) {
                  gate[j][r] += pair_qdot8(gw[r], xv, float(gs_r[r]), float(gb_r[r]), sum);
                  up[j][r] += pair_qdot8(uw[r], xv, float(us_r[r]), float(ub_r[r]), sum);
                }
              }
            }
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4u; ++j) {
              float v8[8] = {
                  gate[j][0], gate[j][1], gate[j][2], gate[j][3],
                  up[j][0], up[j][1], up[j][2], up[j][3]};
              const float s8 = qwen4_lane_sum<8>(v8, lane);
              const T g = T(s8);
              const T u = T(simd_shuffle_down(s8, ushort(4)));
              if (lane < 4u) {
                const T sv = Qwen4SharedSigmoid()(g);
                y[(t0 + j) * 512u + uint(out_row) + lane] = (g * sv) * u;
              }
            }
          }
        } else {
          for (uint base_t = 0u; base_t < uint(W); base_t += 32u) {
            const uint t0 = base_t + sg * 4u;
            if (t0 >= uint(W)) continue;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4u; ++j) {
              float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              qwen4_qmv_rows<T, 8, 64, 1, 2048, 1>(x + (t0 + j) * 2048u, w_l, s_l, b_l, 0, lane, logit);
              const float r = simd_sum(logit[0]);
              if (lane == 0u) yl[t0 + j] = T(r);
            }
          }
        }
        """

    static let projSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint z = threadgroup_position_in_grid.z;
        const uint tiles = 256u;
        const uint job = z / tiles, tile = z % tiles;
        if (job >= job_count[0]) return;
        const uint info = jobs[job], cnt = info & 255u, packed_slots = slots[job];
        const uint out_row = tile * 2u, base = (info >> 8) * 1024u + out_row;
        uint sl[4];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4u; ++j) sl[j] = (packed_slots >> (8u * j)) & 255u;
        if (cnt > 2u) {
          gf_packet<T, 4>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
        } else if (cnt == 2u) {
          gf_packet<T, 2>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
        } else {
          gf_packet<T, 1>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
        }
        """
}
