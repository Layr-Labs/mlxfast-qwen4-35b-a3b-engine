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

    struct Launches {
        let router: Launch
        let route: Launch
        let shared: Launch
        let proj: Launch
        let rows: Int
        let r: Int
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

    static func launches(rows: Int, r: Int, shared: Launch) -> Launches? {
        let wideRows = rows == 64 || rows == 96
        guard enabled, rows % 4 == 0, (16 ... 32).contains(rows) || wideRows,
            r == 1 || r == 2 || r == 4,
            let routerKernel, let header = Qwen4ExpExpertFront.wideGroupedHeader()
        else { return nil }
        let maxPackets = wideRows ? Qwen4ExpWideGroupTail.maxPackets(rows: rows) : 256
        let slotDef = "#define WIDE_SLOT16 \(wideRows ? 1 : 0)\n"
        let route = MLXFast.metalKernel(
            name: wideRows ? "qwen4_wide_group_front_route_s16" : "qwen4_wide_group_front_route",
            inputNames: ["idx"], outputNames: ["jobs", "slots", "job_count"],
            source: wideRows ? Qwen4ExpWideGroupTail.routeWideSource : Qwen4ExpWideGroupTail.routeSource,
            header: "using namespace metal;\n", ensureRowContiguous: true)
        let proj = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_proj_r\(r)\(wideRows ? "_s16" : "")",
            inputNames: ["x", "w_r", "s_r", "b_r", "jobs", "slots", "job_count"],
            outputNames: ["yr"], source: r == 1 ? projR1Source : projSource,
            header: slotDef + (r == 1 ? header + "\n" + Qwen4ExpLaneSums.header : header),
            ensureRowContiguous: true)
        let tiles = 512 / r
        return Launches(
            router: routerKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (32, rows, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, 8], [rows, 8]], outputDTypes: [.uint32, .bfloat16]),
            route: route.prepare(
                template: [("W", rows)], grid: (32, 8, 1), threadGroup: (32, 8, 1),
                outputShapes: [[maxPackets], [wideRows ? 2 * maxPackets : 256], [1]],
                outputDTypes: [.uint32, .uint32, .uint32]),
            shared: shared,
            proj: proj.prepare(
                template: [("T", DType.bfloat16), ("K", 2048), ("N", 512), ("R", r)],
                grid: (32, 1, tiles * maxPackets), threadGroup: (32, 1, 1),
                outputShapes: [[8 * rows, 512]], outputDTypes: [.bfloat16]),
            rows: rows, r: r)
    }

    /// The stock front's inputs: `x, w_g, s_g, b_g, w_u, s_u, b_u, w_l, s_l,
    /// b_l, w_r, s_r, b_r, logits`. Returns `[y, yl, yr, ids, scores]`.
    static func run(_ l: Launches, _ a: [MLXArray]) -> [MLXArray]? {
        runReturningPackets(l, a)?.outputs
    }

    static func runReturningPackets(_ l: Launches, _ a: [MLXArray]) -> (outputs: [MLXArray], packets: [MLXArray])? {
        guard a.count == 14 else { return nil }
        let x = a[0], w_r = a[10], s_r = a[11], b_r = a[12], logits = a[13]
        guard x.shape == [1, l.rows, 2048], x.dtype == .bfloat16,
            logits.size == l.rows * 256, logits.dtype == .bfloat16
        else { return nil }
        let rs = l.router([logits])
        guard rs.count == 2 else { return nil }
        let ids = rs[0], scores = rs[1]
        let shared = l.shared(a)
        guard shared.count == 5 else { return nil }
        let packets = l.route([ids])
        guard packets.count == 3 else { return nil }
        let p = l.proj([x, w_r, s_r, b_r, packets[0], packets[1], packets[2]])
        guard p.count == 1 else { return nil }
        return ([shared[0], shared[1], p[0], ids, scores], packets)
    }

    // MARK: - Load-time selection

    /// Bit-check each shape against the stock wide front `stock` on three
    /// layers' real banks (every output, edge routes included), then race the
    /// first exact shape against it on cold banks. Selects at most one.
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
        var notes = [String]()
        for r in [1, 2, 4] {
            let label = "r\(r)"
            guard let l = launches(rows: rows, r: r, shared: shared) else {
                notes.append("\(label) unavailable"); continue
            }
            let exact = (try? withError { _ in try matches(l, stock, banks, rows: rows) }) ?? false
            guard exact else { notes.append("\(label) MISMATCH"); continue }
            let cases = (0 ..< 3).map { i in
                frontInputs(banks[i], rows: rows, route: .copy, seed: 0x4746_0000 + i)
            }
            let wins = (try? withError { _ in
                try Qwen4ExpKernelChoice.preferAlternative(
                    "wide grouped vs stock front \(rows) \(label)", outputs: 5,
                    timeGraphConstruction: false, trials: 10, cutoff: 0.97
                ) { alt, i in
                    let y: [MLXArray]? = alt ? run(l, cases[i]) : stock(cases[i])
                    return y ?? []
                }
            }) ?? false
            notes.append("\(label) bit-exact \(wins ? "selected" : "slower")")
            if wins { lock.withLock { selected[rows] = l }; break }
        }
        report(rows, notes.joined(separator: ", "))
    }

    static func prepareExtended(_ blocks: [Qwen35SparseMoeBlock], rows: Int) -> Bool {
        _ = drop(rows: rows)
        guard enabled, rows == 64 || rows == 96, blocks.count >= 3,
            let ref32 = served(rows: 32)
                ?? Qwen4ExpExpertFront.wideSharedLaunch(rows: 32).flatMap({ launches(rows: 32, r: 1, shared: $0) }),
            let shared = Qwen4ExpExpertFront.wideSharedLaunch(rows: rows)
        else { return false }
        let picks = [blocks[0], blocks[blocks.count / 2], blocks[blocks.count - 1]]
        let banks = picks.compactMap { bankInputs($0) }
        guard banks.count == 3 else { return false }
        let coldCount = min(12, blocks.count)
        let coldBanks = (0 ..< coldCount).compactMap { bankInputs(blocks[($0 * (blocks.count - 1)) / max(1, coldCount - 1)]) }
        let slices = rows / 32
        var exactCands = [(r: Int, launch: Launches)]()
        var seen = Set<Int>()
        for r in [ref32.r, 1, 2, 4] where seen.insert(r).inserted {
            guard let l = launches(rows: rows, r: r, shared: shared) else { continue }
            let ok = (try? withError { _ in
                for (i, b) in banks.enumerated() {
                    for (j, route) in [Route.copy, .random, .same, .mixed].enumerated() {
                        let scale: Float = [1, 4, 0.05][(i + j) % 3]
                        let a = frontInputs(b, rows: rows, route: route, seed: 0x4746_9000 + 64 * i + 8 * j + rows, scale: scale)
                        guard let got = run(l, a) else { return false }
                        var w0 = [MLXArray](), w1 = [MLXArray](), w2 = [MLXArray](), w3 = [MLXArray](), w4 = [MLXArray]()
                        for s in 0 ..< slices {
                            let r0 = s * 32, r1 = r0 + 32
                            let xs = contiguous(a[0][0..., r0 ..< r1, 0...])
                            let ls = contiguous(a[13][r0 ..< r1, 0...])
                            guard let part = run(ref32, [xs] + Array(a[1 ..< 13]) + [ls]) else { return false }
                            w0.append(part[0]); w1.append(part[1]); w2.append(part[2]); w3.append(part[3]); w4.append(part[4])
                        }
                        let want = [
                            concatenated(w0, axis: 1), concatenated(w1, axis: 1),
                            concatenated(w2, axis: 0), concatenated(w3, axis: 0), concatenated(w4, axis: 0),
                        ]
                        guard try Qwen4ExpExpertFront.matches(want, got) else { return false }
                    }
                    // Worst-case maxPackets stress (255 experts x 1 + 1 expert x remainder, slot 8*rows-1).
                    let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(0x4746_9F00 + i + rows))) * 0.5).asType(.bfloat16)
                    let ids = MLXArray(routeIDs(.singles, rows: rows, seed: 0x4746_9F80 + i + rows)).reshaped(rows, 8)
                    let pk = l.route([ids])
                    guard pk.count == 3, let got = l.proj([x, b[9], b[10], b[11], pk[0], pk[1], pk[2]]).first else { return false }
                    var wantParts = [MLXArray]()
                    for s in 0 ..< slices {
                        let r0 = s * 32, r1 = r0 + 32
                        let xs = contiguous(x[0..., r0 ..< r1, 0...])
                        let idsSlice = contiguous(ids[r0 ..< r1, 0...])
                        let rp = ref32.route([idsSlice])
                        guard rp.count == 3, let wp = ref32.proj([xs, b[9], b[10], b[11], rp[0], rp[1], rp[2]]).first else { return false }
                        wantParts.append(wp)
                    }
                    guard try Qwen4ExpExpertFront.matches([concatenated(wantParts, axis: 0)], [got]) else { return false }
                }
                return true
            }) ?? false
            if ok { exactCands.append((r, l)) }
        }
        guard var best = exactCands.first else {
            report(rows, "off: MISMATCH")
            return false
        }
        var notes = ["r\(best.r) exact"]
        if exactCands.count > 1 && coldBanks.count >= 3 {
            let cases = coldBanks.enumerated().map { i, b in
                frontInputs(b, rows: rows, route: .copy, seed: 0x4746_A000 + rows * 16 + i)
            }
            for cand in exactCands.dropFirst() {
                let won = (try? withError { _ in
                    try Qwen4ExpKernelChoice.preferAlternative(
                        "wide grouped front \(rows) r\(cand.r) vs r\(best.r)", outputs: 5,
                        timeGraphConstruction: false, trials: 12, cutoff: 0.985
                    ) { alt, i in
                        run(alt ? cand.launch : best.launch, cases[i % cases.count]) ?? []
                    }
                }) ?? false
                notes.append("r\(cand.r) \(won ? "won" : "lost")")
                if won { best = cand }
            }
        }
        lock.withLock { selected[rows] = best.launch }
        report(rows, "\(notes.joined(separator: ", ")) -> r\(best.r) (maxPackets=\(Qwen4ExpWideGroupTail.maxPackets(rows: rows)))")
        return true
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
            if 8 * rows <= 256 {
                out = sample(Array(0 ..< 256), 8 * rows)
            } else {
                let perm = sample(Array(0 ..< 256), 256)
                out = perm + Array(repeating: perm[255], count: 8 * rows - 256)
                for i in 0 ..< out.count { out.swapAt(i, i + next(out.count - i)) }
            }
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
                for (m, scale) in [Float(1), 4, 0.05].enumerated() {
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
    // of one expert and R output rows. Keeps activations in exact bfloat (`T`)
    // and streams gate/up rows one at a time for 0 B stack spill on g17s,
    // matching `pair_load_vector4` + `pair_qdot4` bit-for-bit.
    // R=1 hold-W/stream-X variant (58 GPR, 0 B spill, 0 allocas, qwen4_lane_sum<8>).
    static let projR1Source = """
        const uint lane = thread_index_in_simdgroup;
        const uint z = threadgroup_position_in_grid.z;
        const uint job = z / uint(N), row = z % uint(N);
        if (job >= job_count[0]) return;
        const uint info = jobs[job], cnt = info & 255u;
        #if WIDE_SLOT16
        const uint2 ps = uint2(slots[2u * job], slots[2u * job + 1u]);
        #else
        const uint packed_slots = slots[job];
        #endif
        const uint expert = info >> 8;
        const uint base = expert * (2u * uint(N));
        const device uint32_t* we = w_r + size_t(base) * 256u;
        const device T* se = s_r + size_t(base) * 32u;
        const device T* be = b_r + size_t(base) * 32u;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint k = 0u; k < uint(K); k += 512u) {
          const uint q = row * 32u + lane / 4u + k / 64u;
          const uint qu = (uint(N) + row) * 32u + lane / 4u + k / 64u;
          const uint2 gw = uint2(*((const device packed_uint2*)(
              (const device uint8_t*)we + size_t(row) * 1024u + size_t(lane) * 8u + k / 2u)));
          const uint2 uw = uint2(*((const device packed_uint2*)(
              (const device uint8_t*)we + size_t(uint(N) + row) * 1024u + size_t(lane) * 8u + k / 2u)));
          const float gs = float(se[q]), gb = float(be[q]), us = float(se[qu]), ub = float(be[qu]);
          #pragma clang loop unroll(disable)
          for (uint j = 0u; j < cnt; ++j) {
        #if WIDE_SLOT16
            const uint tok = (((j < 2u ? ps.x : ps.y) >> (16u * (j & 1u))) & 0xffffu) >> 3u;
        #else
            const uint tok = ((packed_slots >> (8u * j)) & 255u) >> 3u;
        #endif
            const device packed_ushort4* xa =
                (const device packed_ushort4*)(x + size_t(tok) * uint(K) + size_t(lane) * 16u + k);
            vec<T, 4> xv[4];
            float sum = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int q4 = 0; q4 < 4; ++q4) {
              const vec<T, 4> vx = as_type<vec<T, 4>>(ushort4(xa[q4]));
              xv[q4] = vx;
              sum += float(vx[0]) + float(vx[1]) + float(vx[2]) + float(vx[3]);
            }
            float ag = 0.0f, au = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 2; ++h) {
              const vec<T, 4> v0 = xv[2 * h], v1 = xv[2 * h + 1];
              const uint wg = gw[h], wu = uw[h];
              const half2 ga = as_type<half2>((wg & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half2 gb2 = as_type<half2>((wg & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
              const half2 gc = as_type<half2>(((wg >> 4) & 0x00F000F0u) | 0x74007400u) - half(16384);
              const half2 gd = half2(as_type<ushort2>(wg & 0xf000f000u));
              const half2 ua = as_type<half2>((wu & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
              const half2 ub2 = as_type<half2>((wu & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
              const half2 uc = as_type<half2>(((wu >> 4) & 0x00F000F0u) | 0x74007400u) - half(16384);
              const half2 ud = half2(as_type<ushort2>(wu & 0xf000f000u));
              ag += (float(v0[0]) * float(ga.x) + (float(v0[1]) * 0x1p-4f) * float(gb2.x)
                  + (float(v0[2]) * 0x1p-8f) * float(gc.x) + (float(v0[3]) * 0x1p-12f) * float(gd.x));
              ag += (float(v1[0]) * float(ga.y) + (float(v1[1]) * 0x1p-4f) * float(gb2.y)
                  + (float(v1[2]) * 0x1p-8f) * float(gc.y) + (float(v1[3]) * 0x1p-12f) * float(gd.y));
              au += (float(v0[0]) * float(ua.x) + (float(v0[1]) * 0x1p-4f) * float(ub2.x)
                  + (float(v0[2]) * 0x1p-8f) * float(uc.x) + (float(v0[3]) * 0x1p-12f) * float(ud.x));
              au += (float(v1[0]) * float(ua.y) + (float(v1[1]) * 0x1p-4f) * float(ub2.y)
                  + (float(v1[2]) * 0x1p-8f) * float(uc.y) + (float(v1[3]) * 0x1p-12f) * float(ud.y));
            }
            const float dg = gs * ag + sum * gb;
            const float du = us * au + sum * ub;
            if (j == 0u) { g0 += dg; u0 += du; }
            else if (j == 1u) { g1 += dg; u1 += du; }
            else if (j == 2u) { g2 += dg; u2 += du; }
            else { g3 += dg; u3 += du; }
          }
        }
        float flat[8] = {g0, g1, g2, g3, u0, u1, u2, u3};
        const float gs_sum = qwen4_lane_sum<8>(flat, lane);
        const float us_sum = simd_shuffle_down(gs_sum, ushort(4));
        if (lane < cnt) {
        #if WIDE_SLOT16
          const uint slot = ((lane < 2u ? ps.x : ps.y) >> (16u * (lane & 1u))) & 0xffffu;
        #else
          const uint slot = (packed_slots >> (8u * lane)) & 255u;
        #endif
          const T a = T(gs_sum), b = T(us_sum);
          yr[size_t(slot) * uint(N) + row] = (a * Qwen4SharedSigmoid()(a)) * b;
        }
        """

    static let projSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint z = threadgroup_position_in_grid.z;
        const uint tiles = uint(N) / uint(R);
        const uint job = z / tiles, tile = z % tiles;
        if (job >= job_count[0]) return;
        const uint info = jobs[job], cnt = info & 255u;
        #if WIDE_SLOT16
        const uint2 ps = uint2(slots[2u * job], slots[2u * job + 1u]);
        #else
        const uint packed_slots = slots[job];
        #endif
        const uint expert = info >> 8;
        const uint out_row = tile * uint(R);
        const uint base = expert * (2u * uint(N));
        const device uint32_t* we = w_r + size_t(base) * 256u;
        const device T* se = s_r + size_t(base) * 32u;
        const device T* be = b_r + size_t(base) * 32u;
        uint sl[4];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4u; ++j) {
        #if WIDE_SLOT16
          sl[j] = ((j < 2u ? ps.x : ps.y) >> (16u * (j & 1u))) & 0xffffu;
        #else
          sl[j] = (packed_slots >> (8u * j)) & 255u;
        #endif
        }
        float gate[4][R], up[4][R];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4u; ++j) {
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < uint(R); ++r) { gate[j][r] = 0.0f; up[j][r] = 0.0f; }
        }
        #pragma clang loop unroll(disable)
        for (uint k = 0u; k < uint(K); k += 512u) {
          vec<T, 4> xv[4][4];
          float sum[4];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4u; ++j) {
            if (j < cnt) {
              const uint tok = sl[j] >> 3u;
              const device packed_ushort4* xa =
                  (const device packed_ushort4*)(x + size_t(tok) * uint(K) + size_t(lane) * 16u + k);
              float s = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int q4 = 0; q4 < 4; ++q4) {
                const vec<T, 4> vx = as_type<vec<T, 4>>(ushort4(xa[q4]));
                xv[j][q4] = vx;
                s += float(vx[0]) + float(vx[1]) + float(vx[2]) + float(vx[3]);
              }
              sum[j] = s;
            }
          }
          _Pragma("clang loop unroll(full)")
          for (uint r = 0; r < uint(R); ++r) {
            const uint row = out_row + r;
            const uint q = row * 32u + lane / 4u + k / 64u;
            const uint qu = (uint(N) + row) * 32u + lane / 4u + k / 64u;
            const uint2 gw = uint2(*((const device packed_uint2*)(
                (const device uint8_t*)we + size_t(row) * 1024u + size_t(lane) * 8u + k / 2u)));
            const float gs = float(se[q]), gb = float(be[q]);
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4u; ++j) {
              if (j < cnt) {
                float accum = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < 2; ++h) {
                  const uint w = gw[h];
                  const half2 a = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                  const half2 b = as_type<half2>((w & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
                  const half2 c = as_type<half2>(((w >> 4) & 0x00F000F0u) | 0x74007400u) - half(16384);
                  const half2 d = half2(as_type<ushort2>(w & 0xf000f000u));
                  const vec<T, 4> v0 = xv[j][2 * h], v1 = xv[j][2 * h + 1];
                  accum += (float(v0[0]) * float(a.x) + (float(v0[1]) * 0x1p-4f) * float(b.x)
                      + (float(v0[2]) * 0x1p-8f) * float(c.x) + (float(v0[3]) * 0x1p-12f) * float(d.x));
                  accum += (float(v1[0]) * float(a.y) + (float(v1[1]) * 0x1p-4f) * float(b.y)
                      + (float(v1[2]) * 0x1p-8f) * float(c.y) + (float(v1[3]) * 0x1p-12f) * float(d.y));
                }
                gate[j][r] += gs * accum + sum[j] * gb;
              }
            }
            const uint2 uw = uint2(*((const device packed_uint2*)(
                (const device uint8_t*)we + size_t(uint(N) + row) * 1024u + size_t(lane) * 8u + k / 2u)));
            const float us = float(se[qu]), ub = float(be[qu]);
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4u; ++j) {
              if (j < cnt) {
                float accum = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < 2; ++h) {
                  const uint w = uw[h];
                  const half2 a = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                  const half2 b = as_type<half2>((w & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
                  const half2 c = as_type<half2>(((w >> 4) & 0x00F000F0u) | 0x74007400u) - half(16384);
                  const half2 d = half2(as_type<ushort2>(w & 0xf000f000u));
                  const vec<T, 4> v0 = xv[j][2 * h], v1 = xv[j][2 * h + 1];
                  accum += (float(v0[0]) * float(a.x) + (float(v0[1]) * 0x1p-4f) * float(b.x)
                      + (float(v0[2]) * 0x1p-8f) * float(c.x) + (float(v0[3]) * 0x1p-12f) * float(d.x));
                  accum += (float(v1[0]) * float(a.y) + (float(v1[1]) * 0x1p-4f) * float(b.y)
                      + (float(v1[2]) * 0x1p-8f) * float(c.y) + (float(v1[3]) * 0x1p-12f) * float(d.y));
                }
                up[j][r] += us * accum + sum[j] * ub;
              }
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4u; ++j) {
          if (j < cnt) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < uint(R); ++r) {
              const T a = T(simd_sum(gate[j][r]));
              const T b = T(simd_sum(up[j][r]));
              if (lane == r) {
                const T sv = Qwen4SharedSigmoid()(a);
                const T v = a * sv;
                yr[size_t(sl[j]) * uint(N) + out_row + r] = v * b;
              }
            }
          }
        }
        """
}
