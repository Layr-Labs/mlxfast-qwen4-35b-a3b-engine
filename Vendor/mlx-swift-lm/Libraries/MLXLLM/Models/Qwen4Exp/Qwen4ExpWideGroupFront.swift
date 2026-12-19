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
        guard enabled, rows % 4 == 0, (16 ... 32).contains(rows), r == 2 || r == 4,
            let routerKernel, let header = Qwen4ExpExpertFront.wideGroupedHeader()
        else { return nil }
        let route = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_route", inputNames: ["idx"],
            outputNames: ["jobs", "slots", "job_count"], source: Qwen4ExpWideGroupTail.routeSource,
            header: "using namespace metal;\n", ensureRowContiguous: true)
        let proj = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_proj_r\(r)",
            inputNames: ["x", "w_r", "s_r", "b_r", "jobs", "slots", "job_count"],
            outputNames: ["yr"], source: projSource, header: header, ensureRowContiguous: true)
        let tiles = 512 / r
        return Launches(
            router: routerKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (32, rows, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, 8], [rows, 8]], outputDTypes: [.uint32, .bfloat16]),
            route: route.prepare(
                template: [("W", rows)], grid: (32, 8, 1), threadGroup: (32, 8, 1),
                outputShapes: [[256], [256], [1]], outputDTypes: [.uint32, .uint32, .uint32]),
            shared: shared,
            proj: proj.prepare(
                template: [("T", DType.bfloat16), ("K", 2048), ("N", 512), ("R", r)],
                grid: (32, 1, tiles * 256), threadGroup: (32, 1, 1),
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
        for r in [2, 4] {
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
            out = sample(Array(0 ..< 256), 8 * rows)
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
    static let projSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint z = threadgroup_position_in_grid.z;
        const uint tiles = uint(N) / uint(R);
        const uint job = z / tiles, tile = z % tiles;
        if (job >= job_count[0]) return;
        const uint info = jobs[job], cnt = info & 255u, packed_slots = slots[job];
        const uint expert = info >> 8;
        const uint out_row = tile * uint(R);
        const uint base = expert * (2u * uint(N));
        const device uint32_t* we = w_r + size_t(base) * 256u;
        const device T* se = s_r + size_t(base) * 32u;
        const device T* be = b_r + size_t(base) * 32u;
        uint sl[4];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4u; ++j) sl[j] = (packed_slots >> (8u * j)) & 255u;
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
