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

    /// `DARKBLOOM_QWEN4_WIDE_SHARED_FOUR=0`: the stock shared tiles, which read
    /// the shared expert's weights once per token.
    static let sharedFourEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_SHARED_FOUR")
    /// `DARKBLOOM_QWEN4_WIDE_SHARED_LATE=1`: run those tiles beside the packets
    /// instead of beside the router.
    static let sharedLate =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_SHARED_LATE"] == "1"

    struct Launches {
        let router: Launch
        let route: Launch
        let shared: Launch
        /// `[y, yl]` with four tokens per weight read; nil: `shared`.
        var sharedFour: Launch?
        let prep: Launch
        let proj: Launch
        let rows: Int
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Launches]()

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

    private static let prepSource = """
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
            """
    private static let prepKernel = MLXFast.metalKernel(
        name: "qwen4_wide_group_front_prep", inputNames: ["x"], outputNames: ["xs", "sums"],
        source: prepSource, header: "using namespace metal;\n", ensureRowContiguous: true)

    static func launches(rows: Int, shared: Launch) -> Launches? {
        guard enabled, rows % 4 == 0, (16 ... 128).contains(rows),
            let routerKernel, let base = Qwen4ExpExpertFront.wideGroupedHeader()
        else { return nil }
        let header = base + "\n" + Qwen4ExpLaneSums.header + "\n" + packetHeader
        let tall = rows > 32
        // Assign adjacent gate/up row pairs to independent SIMD groups.
        // Keep the job loop for long windows: there are no empty tail packets
        // unless the route produces fewer packets than the stride.
        let tiled = tall && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_TILED")
        let sg = tiled ? 16 : 1
        let stride = tiled ? min(112, 2 * rows) : 2 * rows
        let projText: String
        if tall {
            guard let text = Qwen4ExpWideGroupTail.tallSource(
                projSource, count: "tiles", z: "z") else { return nil }
            projText = text
        } else {
            projText = projSource
        }
        let route = Qwen4ExpWideGroupTail.routeLaunch(rows: rows, name: "qwen4_wide_group_front_route")
        let proj = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_packets" + (tiled ? "_tiled" : tall ? "_tall" : ""),
            inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "jobs", "slots", "job_count"],
            outputNames: ["yr"], source: projText, header: header, ensureRowContiguous: true)
        return Launches(
            router: routerKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (32, rows, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, 8], [rows, 8]], outputDTypes: [.uint32, .bfloat16]),
            route: route,
            shared: shared,
            sharedFour: sharedFourLaunch(rows: rows, header: header),
            prep: prepKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (128, rows, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, rows, 2048], [rows, 128]], outputDTypes: [.bfloat16, .float32]),
            proj: proj.prepare(
                template: [("T", DType.bfloat16), ("SG", sg)] + (tall ? [("JG", stride)] : []),
                grid: (32, sg, (256 / sg) * (tall ? stride : 256)), threadGroup: (32, sg, 1),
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
        let four = l.sharedFour
        var shared = [MLXArray]()
        if four == nil || !sharedLate {
            shared = four.map { $0(Array(a[0 ..< 10])) } ?? l.shared(a)
            guard shared.count == (four == nil ? 5 : 2) else { return nil }
        }
        let packets = l.route([ids])
        guard packets.count == 3 else { return nil }
        let scaled = l.prep([x])
        guard scaled.count == 2 else { return nil }
        if shared.isEmpty, let four {
            let late = depends(input: x, dependencies: [packets[0], scaled[0]])
            shared = four([late] + a[1 ..< 10])
            guard shared.count == 2 else { return nil }
        }
        let p = l.proj([scaled[0], scaled[1], w_r, s_r, b_r, packets[0], packets[1], packets[2]])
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

    // MARK: - Coalesced reads of the prepared activations

    private static let stripedEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_STRIPED")

    private static let tiledEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_STRIPED_TILES")

    private static let interleaveEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_INTERLEAVE")

    private enum Layout: String, CaseIterable {
        case loop, direct, broadcast, tiled, tiledDirect, packetQuad, stripedQuad

        var interleaved: Bool { self == .packetQuad || self == .stripedQuad }
        var tiledGroups: Bool { self == .tiled || self == .tiledDirect || interleaved }
    }

    // Within each 512-column step transpose [32 lanes, 4 groups, 4 values]
    // to [4 groups, 32 lanes, 4 values]. One float4 conversion now reads
    // consecutive 8-byte vectors across the SIMD group. No extra dispatch.
    private static func striped(_ original: Launches, layout: Layout) -> Launches? {
        let rows = original.rows
        guard rows > 32, let base = Qwen4ExpExpertFront.wideGroupedHeader(),
            let prepText = Qwen4ExpWideWindows.edited(prepSource, [
                ("xs + at + h * 4u",
                 "xs + (at / 512u) * 512u + h * 128u + (thread_position_in_grid.x & 31u) * 4u")
            ]),
            var packet = Qwen4ExpWideWindows.edited(packetHeader, [
                ("K + k + lane * 16u + widx * 8u", "K + k + widx * 256u + lane * 4u"),
                ("xs + bx + 4u", "xs + bx + 128u")
            ])
        else { return nil }

        // A row has exactly 32 scale/bias pairs. Optionally keep one in
        // each lane for all four steps, broadcasting the same BF16 bits.
        if layout == .broadcast {
            guard let edited = Qwen4ExpWideWindows.edited(packet, [
                ("float acc[4 * C] = {};", """
                uint sb_words[4];
                _Pragma("clang loop unroll(full)")
                for (uint a = 0; a < 4u; ++a) {
                  const uint r = base + (a & 1u) + (a >> 1) * N;
                  const uint i = r * 32u + lane;
                  sb_words[a] = as_type<uint>(ushort2(as_type<ushort>(s_r[i]), as_type<ushort>(b_r[i])));
                }
                float acc[4 * C] = {};
                """),
                ("const float sc = float(s_r[g]), bi = float(b_r[g]);", """
                const ushort2 sb = as_type<ushort2>(simd_shuffle(sb_words[a], ushort(g & 31u)));
                const float sc = float(as_type<T>(sb.x)), bi = float(as_type<T>(sb.y));
                """)
            ]) else { return nil }
            packet = edited
        }
        let projText: String
        // Group 16 successive projection tiles of the same packet, as in
        // akki-rock05 f2335a8e, combined with the coalesced layout and direct grid.
        let groups = layout.tiledGroups ? 16 : 1
        let strideJobs = layout.tiledGroups ? min(112, 2 * rows) : 2 * rows
        let direct = layout == .direct || layout == .broadcast || layout == .tiledDirect
        if direct {
            // One SIMD group per (packet, tile), including a guard for
            // empty grid slots above the device-produced packet count.
            let tile = layout.tiledGroups
                ? "(threadgroup_position_in_grid.y * 16u + uint(simdgroup_index_in_threadgroup))"
                : "threadgroup_position_in_grid.y"
            guard let text = Qwen4ExpWideWindows.edited(projSource, [
                ("const uint z = threadgroup_position_in_grid.z * uint(SG) + simdgroup_index_in_threadgroup;",
                 "const uint z = threadgroup_position_in_grid.z * 256u + " + tile + ";"),
                (", packed_slots = slots[job];",
                 "; const uint2 packed_slots = uint2(slots[2u * job], slots[2u * job + 1u]);"),
                ("(packed_slots >> (8u * j)) & 255u",
                 "(packed_slots[j >> 1] >> (16u * (j & 1u))) & 65535u")
            ]) else { return nil }
            projText = text
        } else {
            guard let text = Qwen4ExpWideGroupTail.tallSource(
                projSource, count: "tiles", z: "z") else { return nil }
            projText = text
        }
        let prep = MLXFast.metalKernel(
            name: "qwen4_wide_front_striped_prep", inputNames: ["x"], outputNames: ["xs", "sums"],
            source: prepText, header: "using namespace metal;\n", ensureRowContiguous: true)
        let scheduled: String
        if layout.interleaved {
            // The route emits an expert's packets consecutively. Place
            // four packets x four tiles together so repeated experts
            // can share the same weight tile within one threadgroup.
            guard strideJobs % 4 == 0,
                let interleaved = Qwen4ExpWideWindows.edited(projText, [
                    ("const uint tile = z % tiles;", "const uint tile = (z >> 2) % tiles;"),
                    ("for (uint job = z / tiles;",
                     "for (uint job = (z / (4u * tiles)) * 4u + (z & 3u);")
                ])
            else { return nil }
            scheduled = interleaved
        } else {
            scheduled = projText
        }
        // Race the same job order on both the stock and striped inputs.
        if layout == .packetQuad { packet = packetHeader }
        let proj = MLXFast.metalKernel(
            name: "qwen4_wide_front_striped_" + layout.rawValue,
            inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "jobs", "slots", "job_count"],
            outputNames: ["yr"], source: scheduled,
            header: base + "\n" + Qwen4ExpLaneSums.header + "\n" + packet, ensureRowContiguous: true)
        let maxJobs = (8 * rows + 3 * 256) / 4
        return Launches(
            router: original.router, route: original.route, shared: original.shared,
            sharedFour: original.sharedFour,
            prep: layout == .packetQuad ? original.prep : prep.prepare(
                template: [("T", DType.bfloat16)],
                grid: (128, rows, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, rows, 2048], [rows, 128]], outputDTypes: [.bfloat16, .float32]),
            proj: proj.prepare(
                template: [("T", DType.bfloat16)] + (direct ? [] : [("SG", groups), ("JG", strideJobs)]),
                grid: direct ? (32, 256, maxJobs) : (32, groups, (256 / groups) * strideJobs),
                threadGroup: (32, groups, 1),
                outputShapes: [[8 * rows, 512]], outputDTypes: [.bfloat16]),
            rows: rows)
    }

    /// Called after the grouped front and its compiled traces have qualified.
    /// A failed integration check rebuilds those traces with the original front.
    static func prepareLayout(
        _ blocks: [Qwen35SparseMoeBlock], rows: Int, validate: () -> Bool
    ) {
        guard rows > 32, stripedEnabled, blocks.count >= 3,
            let original = served(rows: rows)
        else { return }
        let banks = [blocks[0], blocks[blocks.count / 2], blocks[blocks.count - 1]].compactMap { bankInputs($0) }
        guard banks.count == 3 else { return }
        let cases = (0 ..< 3).map { i in
            frontInputs(banks[i], rows: rows, route: .copy, seed: 0x4746_0000 + i)
        }
        var best = original
        // Time just prep + projection. Feed the same packet lists to
        // both variants and keep shared-expert scheduling out of the race.
        guard let packets = try? withError({ _ -> [[MLXArray]] in
            var lists = [[MLXArray]]()
            for a in cases {
                let rs = original.router([a[13]])
                guard rs.count == 2 else { return [] }
                let p = original.route([rs[0]])
                guard p.count == 3 else { return [] }
                try checkedEval([a[0]] + p)
                lists.append(p)
            }
            return lists
        }), packets.count == 3 else { return }

        for layout in Layout.allCases where !layout.tiledGroups || tiledEnabled {
            if layout.interleaved && !interleaveEnabled { continue }
            let winner = try? withError { error -> Launches? in
                guard let candidate = striped(original, layout: layout),
                    try matches(candidate, { run(original, $0) ?? [] }, banks, rows: rows)
                else { return nil }
                try error.check()
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "wide striped front \(rows) \(layout.rawValue)", outputs: 1,
                    timeGraphConstruction: false, trials: 10, cutoff: 0.98
                ) { alt, i in
                    let l = alt ? candidate : best
                    let a = cases[i], scaled = l.prep([a[0]])
                    guard scaled.count == 2 else { return [] }
                    return l.proj(scaled + [a[10], a[11], a[12]] + packets[i])
                }
                return faster ? candidate : nil
            }
            if let winner {
                best = winner
                report(rows, "striped \(layout.rawValue) bit-exact, selected")
            }
        }
        guard best.proj !== original.proj else { return }
        lock.withLock { selected[rows] = best }
        if !validate() {
            lock.withLock { selected[rows] = original }
            _ = validate()
            report(rows, "striped trace failed, restored original")
        }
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
        template <typename T, int C>
        __attribute__((always_inline)) inline void gf_packet(
            const device T* xs, const device float* sums, const device uint32_t* w_r,
            const device T* s_r, const device T* b_r, const thread uint* sl, uint cnt,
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
                const half2 da = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 db = as_type<half2>((w & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
                const half2 dc = half2(as_type<ushort2>(w & 0x0f000f00u));
                const half2 dd = half2(as_type<ushort2>(w & 0xf000f000u));
                const float4 wd0(float(da.x), float(db.x), float(dc.x), float(dd.x));
                const float4 wd1(float(da.y), float(db.y), float(dc.y), float(dd.y));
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
          const float s = qwen4_lane_sum<4 * C>(acc, lane);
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
        const uint z = threadgroup_position_in_grid.z * uint(SG) + simdgroup_index_in_threadgroup;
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
