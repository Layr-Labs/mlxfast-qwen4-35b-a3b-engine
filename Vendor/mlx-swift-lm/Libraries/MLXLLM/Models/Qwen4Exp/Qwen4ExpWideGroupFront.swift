// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Grouped MoE front for the wide verify windows (16..32 rows). The stock wide
// front (`Qwen4ExpExpertFront.wideWindowsLaunch`) runs per-(token, slot) routed
// threadgroups and per-token shared threadgroups: every routed slot re-reads
// and re-decodes its expert's 4-bit gate_proj + up_proj banks (2x larger than
// down_proj), and every token re-reads the 8-bit shared gate/up banks and runs
// the router softmax. Here:
//  1. `route`: one 256-thread threadgroup runs the exact stock `scalarLaneRoute`
//     softmax + top-8 selection for all `rows` tokens (4 tokens per SIMD group
//     at W=32) and counting-sorts the `8 * rows` slots by expert into packets
//     of at most four slots, emitting the exact `(jobs, slots, job_count)` layout
//     shared with `Qwen4ExpWideGroupTail` (eliminating the tail's route pass).
//  2. `proj`: zero-alloca (`0 B` private alloca, `0 B` TG SRAM) unified kernel:
//     - `z == 0`: shared gateLogit over all `rows` tokens (1 TG, 8-B x loads).
//     - `1 <= z <= SHJ * TILES`: shared gate+up in packets of 4 tokens (4x
//       weight reuse, 16-B x loads, 8-B weight loads).
//     - `z > SHJ * TILES`: routed gate+up per packet (`<= 4` slots) and row tile
//       with early exit on `job >= job_count[0]`, reading each 4-bit gate+up
//       weight word once per packet (dense or SB20i scales), 16-B x loads,
//       exact 4-nibble magic decode, and 0-alloca `qwen4_lane_sum8_reg`.
// Every per-lane expression, butterfly order, and cast matches the stock wide
// front bit-for-bit; verified at load on real banks across edge routes and
// contraction probes, cold-raced against stock, and automatically dropped on
// any mismatch or fault. Kill switch: `DARKBLOOM_QWEN4_WIDE_GROUPED_FRONT=0`.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpWideGroupFront {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_GROUPED_FRONT")

    /// The two launches over `rows` rows. `form`: 0 dense routed scales and
    /// biases, 2 `SB20i` packets.
    struct Launches {
        let route: Launch
        let proj: Launch
        let form: Int
        let rows: Int
    }

    /// Tile shapes raced at load: SIMD groups per threadgroup `s`, rows per
    /// SIMD group `nr` (`TILES = 512 / (s * nr)` -> 32 and 64 tiles).
    static let shapes: [(s: Int, nr: Int)] = [(2, 2), (2, 4), (4, 4)]

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Launches]()

    static func served(rows: Int) -> Launches? { lock.withLock { selected[rows] } }

    static func drop(rows: Int) -> Bool { lock.withLock { selected.removeValue(forKey: rows) != nil } }

    static func launches(rows: Int, form: Int, s: Int, nr: Int) -> Launches? {
        guard enabled, rows % 8 == 0, (16 ... 32).contains(rows),
            form == 0 || form == 2, (1 ... 4).contains(s), nr >= 1, 512 % (s * nr) == 0,
            Qwen4ExpExpertFront.lanesEnabled, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PAIR_SCALAR_ROUTE"),
            Qwen4ExpLaneSums.on("front"), Qwen4ExpMagicDecode.enabled
        else { return nil }
        let header =
            Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n"
            + Qwen4ExpLaneSums.header + "\n"
            + (form == 2 ? Qwen4ExpSB20Interleaved.decodeHeader + "\n" : "")
            + "#define GF_FORM \(form)\n"
            + frontHeader
        let routedNames = form == 2 ? ["pk_r", "mt_r"] : ["s_r", "b_r"]
        let suffix = form == 2 ? "_sb20i" : ""
        let route = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_route", inputNames: ["logits"],
            outputNames: ["ids_out", "scores_out", "jobs", "slots", "job_count"],
            source: routeSource, header: "using namespace metal;\n", ensureRowContiguous: true)
        let proj = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_proj" + suffix,
            inputNames: [
                "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l", "w_r",
            ] + routedNames + ["jobs", "slots", "job_count"],
            outputNames: ["y", "yl", "yr"],
            source: projSource, header: header, ensureRowContiguous: true)
        let tiles = 512 / (s * nr), sharedJobs = rows / 4
        return Launches(
            route: route.prepare(
                template: [("T", DType.bfloat16), ("W", rows)],
                grid: (32, 8, 1), threadGroup: (32, 8, 1),
                outputShapes: [[rows, 8], [rows, 8], [256], [256], [1]],
                outputDTypes: [.uint32, .bfloat16, .uint32, .uint32, .uint32]),
            proj: proj.prepare(
                template: [("T", DType.bfloat16), ("W", rows), ("S", s), ("NR", nr)],
                grid: (32, s, 1 + tiles * (sharedJobs + 8 * rows)),
                threadGroup: (32, s, 1),
                outputShapes: [[1, rows, 512], [1, rows, 1], [8 * rows, 512]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16]),
            form: form, rows: rows)
    }

    /// Runs grouped route + front from stock-order front inputs (with routed
    /// scale form replaced by `pk_r, mt_r` when `l.form == 2`):
    /// `x, w_g, s_g, b_g, w_u, s_u, b_u, w_l, s_l, b_l, w_r, <s_r, b_r | pk_r, mt_r>, logits`.
    /// Returns the stock 5-tuple `[y, yl, yr, ids_out, scores_out]` plus the
    /// reusable packet metadata `[jobs, slots, job_count]` for `Qwen4ExpWideGroupTail`.
    static func run(_ l: Launches, _ a: [MLXArray]) -> (front: [MLXArray], routed: [MLXArray])? {
        guard a.count == 14 else { return nil }
        let r = l.route([a[13]])
        guard r.count == 5 else { return nil }
        let p = l.proj(Array(a[0 ..< 13]) + [r[2], r[3], r[4]])
        guard p.count == 3 else { return nil }
        return (front: [p[0], p[1], p[2], r[0], r[1]], routed: [r[2], r[3], r[4]])
    }

    // MARK: - Load-time selection

    /// Bit-check candidate shapes (and SB20i vs dense) against stock `wideWindowsLaunch`
    /// on three layers' real banks across real router logits, edge routes, ties, and
    /// contraction inputs; then cold-race against stock (and between shapes), selecting
    /// the fastest bit-exact winner below cutoff.
    static func prepare(
        _ blocks: [Qwen35SparseMoeBlock], rows: Int, preferSB20: Bool, stock: Launch,
        stockRoute: Launch? = nil
    ) -> Bool {
        _ = drop(rows: rows)
        guard enabled, blocks.count >= 3 else { return false }
        let picks = [blocks[0], blocks[blocks.count / 2], blocks[blocks.count - 1]]
        let denseBanks = picks.compactMap { bankInputs($0, form: 0) }
        guard denseBanks.count == 3 else {
            report(rows, "off: banks unavailable"); return false
        }
        let sb20Available: Bool = {
            guard Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled else { return false }
            if !preferSB20 {
                guard Qwen4ExpSB20Interleaved.packGateUp(picks) else { return false }
            }
            return picks.compactMap { bankInputs($0, form: 2) }.count == 3
        }()
        let sb20Banks = sb20Available ? picks.compactMap { bankInputs($0, form: 2) } : []
        let forms: [Int] = sb20Banks.count == 3 ? [2, 0] : [0]

        var notes = [String]()
        var exactCands = [(label: String, launches: Launches, banks: [[MLXArray]])]()
        for form in forms {
            let fTag = form == 2 ? "sb20i" : "dense"
            let cBanks = form == 2 ? sb20Banks : denseBanks
            for shape in shapes {
                let label = "\(fTag)_s\(shape.s)n\(shape.nr)"
                guard let l = launches(rows: rows, form: form, s: shape.s, nr: shape.nr) else {
                    notes.append("\(label)=unavail"); continue
                }
                let exact =
                    (try? withError { _ in
                        try matches(l, stock, stockRoute: stockRoute, picks, denseBanks: denseBanks, candBanks: cBanks, rows: rows)
                    }) ?? false
                if exact {
                    exactCands.append((label, l, cBanks))
                    notes.append("\(label)=exact")
                } else {
                    notes.append("\(label)=MISMATCH")
                }
            }
            // If SB20i has bit-exact shapes, keep dense only as fallback if SB20i loses race.
        }
        guard !exactCands.isEmpty else {
            report(rows, notes.joined(separator: ", "))
            return false
        }

        // Build cold race inputs on 3 spread layers with realistic copy-window overlap.
        let raceStockCases = (0 ..< 3).map { i in
            frontInputs(denseBanks[i], rows: rows, route: .copy, seed: 0x4746_0000 + i)
        }
        let raceSB20Cases = sb20Banks.count == 3 ? (0 ..< 3).map { i in
            frontInputs(sb20Banks[i], rows: rows, route: .copy, seed: 0x4746_0000 + i)
        } : []

        var winner: (label: String, launches: Launches)?
        var winnerCases: [[MLXArray]]?
        for cand in exactCands {
            let candCases = cand.launches.form == 2 ? raceSB20Cases : raceStockCases
            guard candCases.count == 3 else { continue }
            let cutoff: Double = winner == nil ? 0.97 : 0.985
            let vsName = winner?.label ?? "stock"
            let wins = (try? withError { _ in
                try Qwen4ExpKernelChoice.preferAlternative(
                    "wide grouped front \(rows) \(cand.label) vs \(vsName)", outputs: 3,
                    timeGraphConstruction: false, trials: 10, cutoff: cutoff
                ) { alt, i in
                    if alt {
                        guard let out = run(cand.launches, candCases[i]) else { return [] }
                        return [out.front[0], out.front[1], out.front[2]]
                    } else if let cur = winner, let wCases = winnerCases {
                        guard let out = run(cur.launches, wCases[i]) else { return [] }
                        return [out.front[0], out.front[1], out.front[2]]
                    } else {
                        let sIn = raceStockCases[i]
                        if let sr = stockRoute {
                            let pk = sr([sIn[13]])
                            guard pk.count == 2 else { return [] }
                            let out = stock(Array(sIn[0 ..< 13]) + [pk[0]])
                            return out.count >= 3 ? [out[0], out[1], out[2]] : []
                        }
                        let out = stock(sIn)
                        return out.count >= 3 ? [out[0], out[1], out[2]] : []
                    }
                }
            }) ?? false
            notes.append("\(cand.label)_vs_\(vsName)=\(wins ? "win" : "kept")")
            if wins {
                winner = (cand.label, cand.launches)
                winnerCases = candCases
            }
        }
        if let winner {
            lock.withLock { selected[rows] = winner.launches }
            notes.append("selected=\(winner.label)")
        } else {
            notes.append("selected=stock")
        }
        report(rows, notes.joined(separator: ", "))
        return winner?.launches.form == 2
    }

    private static func report(_ rows: Int, _ text: String) {
        FileHandle.standardError.write(Data("[qwen4-wide-grouped-front] \(rows) rows: \(text)\n".utf8))
    }

    private static func bankInputs(_ block: Qwen35SparseMoeBlock, form: Int) -> [MLXArray]? {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        guard block.numExperts == 256, block.topK == 8, block.normTopkProb,
            let gate = Folds.qmvPacking(block.sharedExpert.gateProj, rows: 4),
            let up = Folds.qmvPacking(block.sharedExpert.upProj, rows: 4),
            let gateLogit = Folds.qmvPacking(block.sharedExpertGate, rows: 4),
            let routed = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([4, 8], dtype: .uint32))?.gateUp,
            gate.weight.shape == [512, 512], up.weight.shape == [512, 512],
            gateLogit.weight.shape == [1, 512], routed.weight.shape == [256, 1024, 256],
            gate.bits == 8, up.bits == 8, gateLogit.bits == 8, routed.bits == 4,
            gate.groupSize == 128, up.groupSize == 128, gateLogit.groupSize == 64, routed.groupSize == 64
        else { return nil }
        let head = [
            gate.weight, gate.scales, gate.biases,
            up.weight, up.scales, up.biases,
            gateLogit.weight, gateLogit.scales, gateLogit.biases,
            routed.weight,
        ]
        if form == 2 {
            return Qwen4ExpSB20Interleaved.bank(
                forWeight: routed.weight, scales: routed.scales, biases: routed.biases
            ).map { head + [$0.pkts, $0.meta] }
        }
        return head + [routed.scales, routed.biases]
    }

    private enum Route { case copy, random, same, singles, mixed, ties }

    /// Synthesizes `[rows, 256]` bfloat16 router logits that induce the requested
    /// expert-overlap topology (and exact tie-breaking for `.ties`).
    private static func routeLogits(_ route: Route, rows: Int, seed: Int) -> MLXArray {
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
        var buf = [Float](repeating: -4.0, count: rows * 256)
        if route == .ties {
            // Multiple exact ties across lanes and ranks to verify identical tie-break.
            for r in 0 ..< rows {
                for c in 0 ..< 256 { buf[r * 256 + c] = Float((c + r) % 5) * 0.5 }
            }
            return MLXArray(buf, [rows, 256]).asType(.bfloat16)
        }
        var cur = sample(Array(0 ..< 256), 8)
        let sameSet = sample(Array(0 ..< 256), 8)
        let singlesAll = sample(Array(0 ..< 256), min(256, 8 * rows))
        let mixedPool = sample(Array(0 ..< 256), 24)
        for r in 0 ..< rows {
            let chosen: [Int]
            switch route {
            case .random:
                chosen = sample(Array(0 ..< 256), 8)
            case .same:
                chosen = sameSet
            case .singles:
                chosen = Array(singlesAll[(r * 8) ..< (r * 8 + 8)])
            case .mixed:
                chosen = sample(Array(mixedPool[(r % 3) ..< (r % 3) + 8 + r % 13]), 8)
            case .copy:
                chosen = cur
                let keep = sample(cur, 5)
                cur = keep + sample((0 ..< 256).filter { !keep.contains($0) }, 3)
            case .ties:
                chosen = sameSet
            }
            for (rank, eid) in chosen.enumerated() {
                buf[r * 256 + eid] = 8.0 - Float(rank) * 0.35 + Float(r & 7) * 0.02
            }
        }
        return MLXArray(buf, [rows, 256]).asType(.bfloat16)
    }

    private static func frontInputs(
        _ banks: [MLXArray], rows: Int, route: Route, seed: Int, scale: Float = 1
    ) -> [MLXArray] {
        let k = MLXRandom.split(key: MLXRandom.key(UInt64(seed)), into: 2)
        var x = (MLXRandom.normal([1, rows, 2048], key: k[0]) * scale).asType(.bfloat16)
        if seed % 2 == 0 {
            let u = MLXRandom.uniform(low: Float(0), high: Float(1), [1, rows, 2048], key: k[1])
            x = which(u .< Float(0.25), MLXArray(Float(-0.0)).asType(.bfloat16), x)
        }
        let logits = routeLogits(route, rows: rows, seed: seed)
        return [x] + banks + [logits]
    }

    private static func matches(
        _ l: Launches, _ stock: Launch, stockRoute: Launch?, _ blocks: [Qwen35SparseMoeBlock],
        denseBanks: [[MLXArray]], candBanks: [[MLXArray]], rows: Int
    ) throws -> Bool {
        func runStock(_ a: [MLXArray]) -> [MLXArray] {
            if let sr = stockRoute {
                let pk = sr([a[13]])
                guard pk.count == 2 else { return [] }
                return stock(Array(a[0 ..< 13]) + [pk[0]]) + pk
            }
            return stock(a)
        }
        // 1. Real router logits at 3 input scales on 3 layers.
        for (i, blk) in blocks.enumerated() {
            for (j, scale) in [Float(1), 4, 0.05].enumerated() {
                let x = (MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(0x4746_2000 + 8 * i + j))) * scale)
                    .asType(.bfloat16)
                guard let logits = Qwen4ExpRouterGEMV.applyWide(blk.gate, x) else { return false }
                let want = runStock([x] + denseBanks[i] + [logits])
                guard want.count == 5,
                    let got = run(l, [x] + candBanks[i] + [logits]),
                    try Qwen4ExpExpertFront.matches(want, got.front)
                else { return false }
            }
        }
        // 2. Synthetic edge routes (copy, random, same, singles, mixed, ties) on 3 layers.
        let routes: [Route] = [.copy, .random, .same, .singles, .mixed, .ties]
        for (i, _) in blocks.enumerated() {
            for (j, route) in routes.enumerated() {
                let seed = 0x4746_4300 + 64 * i + 8 * j
                let sIn = frontInputs(denseBanks[i], rows: rows, route: route, seed: seed, scale: j % 2 == 0 ? 1 : 4)
                let cIn = [sIn[0]] + candBanks[i] + [sIn[13]]
                let want = runStock(sIn)
                guard want.count == 5,
                    let got = run(l, cIn),
                    try Qwen4ExpExpertFront.matches(want, got.front)
                else { return false }
            }
        }
        return true
    }

    // MARK: - Kernels

    static let frontHeader = """
        // Exact 4-nibble magic decode of 16-bit half-word into half4(n0, 16*n1, 256*n2, 4096*n3).
        // Every value is exact in IEEE half (max 15 * 4096 = 61440 <= 65504, 4 sig bits).
        inline half4 wgf_dec4_h(uint w16) {
          const half2 ab = as_type<half2>(((w16 & 0x000Fu) | ((w16 & 0x00F0u) << 16u)) | 0x64006400u) - half2(1024.0h);
          const half2 cd = as_type<half2>((((w16 >> 4u) & 0x00F0u) | (((w16 >> 8u) & 0x00F0u) << 16u)) | 0x64006400u) - half2(1024.0h);
          return half4(ab.x, ab.y, cd.x * 16.0h, cd.y * 256.0h);
        }

        template <typename T>
        inline float2 wgf_step_routed_u2(
            const device T* xp, uint2 gw, uint2 uw,
            float gs, float gb, float us, float ub) {
          const uint4 p0 = *(const device uint4*)(xp);
          const uint4 p1 = *(const device uint4*)(xp + 8u);
          float sum = 0.0f, ag = 0.0f, au = 0.0f;
          #define WGF_Q(U2, WG16, WU16) { \\
            const float4 vx = float4(as_type<vec<T, 4>>(U2)); \\
            sum += vx[0] + vx[1] + vx[2] + vx[3]; \\
            const float x0 = vx[0], x1 = vx[1] / 16.0f, x2v = vx[2] / 256.0f, x3v = vx[3] / 4096.0f; \\
            const half4 wg = wgf_dec4_h(WG16), wu = wgf_dec4_h(WU16); \\
            ag += (x0 * float(wg.x) + x1 * float(wg.y) + x2v * float(wg.z) + x3v * float(wg.w)); \\
            au += (x0 * float(wu.x) + x1 * float(wu.y) + x2v * float(wu.z) + x3v * float(wu.w)); \\
          }
          WGF_Q(p0.xy, gw.x, uw.x)
          WGF_Q(p0.zw, gw.x >> 16u, uw.x >> 16u)
          WGF_Q(p1.xy, gw.y, uw.y)
          WGF_Q(p1.zw, gw.y >> 16u, uw.y >> 16u)
          #undef WGF_Q
          return float2(gs * ag + sum * gb, us * au + sum * ub);
        }
        """

    // One threadgroup of 256 threads (8 SIMD groups): exact stock softmax+top8
    // for all W rows (W/8 rows per SG), followed by counting-sort by expert
    // into packets of <= 4 slots (identical format to Qwen4ExpWideGroupTail).
    static let routeSource = """
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        threadgroup atomic_uint counts[256];
        threadgroup uint tg_exp[256], tg_pos[256], ebase[257], sorted[257], sbase[8], jbase[8];
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint R_PER_SG = uint(W) / 8u;
        for (uint p = 0u; p < R_PER_SG; ++p) {
          const uint b_idx = sg * R_PER_SG + p;
          float v0[4], v1[4];
          const device T* in = logits + size_t(b_idx) * 256u;
          for (int i = 0; i < 4; ++i) {
            v0[i] = float(in[int(lane) * 4 + i]);
            v1[i] = float(in[(32 + int(lane)) * 4 + i]);
          }
          float m0 = -metal::numeric_limits<float>::max();
          float m1 = -metal::numeric_limits<float>::max();
          for (int i = 0; i < 4; ++i) {
            m0 = (m0 < v0[i]) ? v0[i] : m0;
            m1 = (m1 < v1[i]) ? v1[i] : m1;
          }
          m0 = simd_max(m0); m1 = simd_max(m1);
          const float maxval = simd_max(
              lane == 0u ? m0 : (lane == 1u ? m1 : -metal::numeric_limits<float>::infinity()));
          float n0 = 0.0f, n1 = 0.0f;
          for (int i = 0; i < 4; ++i) {
            float e0 = metal::fast::exp(v0[i] - maxval); v0[i] = e0; n0 += e0;
            float e1 = metal::fast::exp(v1[i] - maxval); v1[i] = e1; n1 += e1;
          }
          n0 = simd_sum(n0); n1 = simd_sum(n1);
          const float normalizer = 1.0f / simd_sum(lane == 0u ? n0 : (lane == 1u ? n1 : 0.0f));
          uint keys[8];
          for (int i = 0; i < 4; ++i) {
            const float p0 = float(bfloat(v0[i] * normalizer));
            const float p1 = float(bfloat(v1[i] * normalizer));
            keys[i] = (as_type<uint>(p0) | uint(int(lane) * 4 + i)) + 1u;
            keys[4 + i] = (as_type<uint>(p1) | uint((32 + int(lane)) * 4 + i)) + 1u;
          }
          uint own = 0u;
          for (int rank = 0; rank < 8; ++rank) {
            uint best = 0u;
            for (int j = 0; j < 8; ++j) best = max(best, keys[j]);
            const uint winner = simd_max(best);
            for (int j = 0; j < 8; ++j) { if (keys[j] == winner) keys[j] = 0u; }
            if (int(lane) == 7 - rank) own = winner - 1u;
          }
          const float prob = as_type<float>(own & 0xFFFF0000u);
          bfloat denominator = bfloat(0.0f);
          for (int output = 0; output < 8; ++output) {
            denominator = bfloat(float(denominator) + simd_shuffle(prob, ushort(output)));
          }
          if (lane < 8u) {
            const uint eid = own & 0xFFFFu;
            const uint slot = b_idx * 8u + lane;
            ids_out[slot] = eid;
            scores_out[slot] = bfloat(prob / float(denominator));
            const uint e = eid & 255u;
            tg_exp[slot] = e;
            tg_pos[slot] = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
        const uint pk = (c + 3u) >> 2;
        const uint soff = simd_prefix_exclusive_sum(c), joff = simd_prefix_exclusive_sum(pk);
        if (lane == 31u) { sbase[sg] = soff + c; jbase[sg] = joff + pk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
          const uint a = lane < 8u ? sbase[lane] : 0u, b = lane < 8u ? jbase[lane] : 0u;
          const uint sa = simd_prefix_exclusive_sum(a), sb = simd_prefix_exclusive_sum(b);
          if (lane < 8u) { sbase[lane] = sa; jbase[lane] = sb; }
          if (lane == 8u) job_count[0] = sb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint s0 = sbase[sg] + soff;
        ebase[tid] = s0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(W) * 8u) sorted[ebase[tg_exp[tid]] + tg_pos[tid]] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dst = jbase[sg] + joff;
        for (uint p = 0u; p < pk; ++p) {
          const uint n = min(4u, c - 4u * p);
          uint packed = 0u;
          for (uint j = 0u; j < n; ++j) packed |= sorted[s0 + 4u * p + j] << (8u * j);
          jobs[dst] = (tid << 8) | n;
          slots[dst] = packed;
          ++dst;
        }
        """

    // Zero-alloca (`0 B` private alloca, `0 B` TG SRAM) unified front kernel.
    static let projSource = """
        constexpr uint TILES = 512u / uint(S * NR);
        constexpr uint SHJ = uint(W) / 4u;
        const uint z = threadgroup_position_in_grid.z;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        if (z == 0u) {
          for (uint blk = sg * 8u; blk < uint(W); blk += uint(S) * 8u) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 2048; k += 128) {
              const uint word = w_l[(k >> 2) + int(lane)];
              const int q = (k >> 6) + int(lane >> 4);
              const float sc = float(s_l[q]), bs = float(b_l[q]);
              const half4 w4 = half4(as_type<uchar4>(word));
              #pragma clang loop unroll(disable)
              for (uint t = 0u; t < 8u; ++t) {
                const uint2 pk = *(const device uint2*)(x + size_t(blk + t) * 2048u + size_t(k) + size_t(lane) * 4u);
                const float4 vx = float4(as_type<vec<T, 4>>(pk));
                float sum = 0.0f; sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
                float accum = 0.0f;
                accum += vx[0] * float(w4[0]); accum += vx[1] * float(w4[1]);
                accum += vx[2] * float(w4[2]); accum += vx[3] * float(w4[3]);
                const float d = sc * accum + sum * bs;
                if (t == 0u) a0 += d; else if (t == 1u) a1 += d; else if (t == 2u) a2 += d; else if (t == 3u) a3 += d;
                else if (t == 4u) a4 += d; else if (t == 5u) a5 += d; else if (t == 6u) a6 += d; else a7 += d;
              }
            }
            const float val = qwen4_lane_sum8_reg(a0, a1, a2, a3, a4, a5, a6, a7, lane);
            if (lane < 8u) yl[blk + lane] = T(val);
          }
          return;
        }
        const uint z1 = z - 1u;
        if (z1 < SHJ * TILES) {
          const uint job = z1 / TILES, tile = z1 % TILES;
          const uint t0 = job * 4u;
          const uint row0 = (tile * uint(S) + sg) * uint(NR);
          #pragma clang loop unroll(disable)
          for (uint ir = 0u; ir < uint(NR); ++ir) {
            const uint out_row = row0 + ir;
            const device uint2* g8 = (const device uint2*)((const device uint8_t*)w_g + size_t(out_row) * 2048u + size_t(lane) * 8u);
            const device uint2* u8 = (const device uint2*)((const device uint8_t*)w_u + size_t(out_row) * 2048u + size_t(lane) * 8u);
            const int gi = int(out_row) * 16 + int(lane >> 4);
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 2048; k += 256) {
              const int q = gi + (k >> 7);
              const uint2 gw = g8[k >> 3], uw = u8[k >> 3];
              const half4 glo = half4(as_type<uchar4>(gw.x)), ghi = half4(as_type<uchar4>(gw.y));
              const half4 ulo = half4(as_type<uchar4>(uw.x)), uhi = half4(as_type<uchar4>(uw.y));
              const float gs = float(s_g[q]), gb = float(b_g[q]), us = float(s_u[q]), ub = float(b_u[q]);
              #pragma clang loop unroll(disable)
              for (uint t = 0u; t < 4u; ++t) {
                const uint4 pk = *(const device uint4*)(x + size_t(t0 + t) * 2048u + size_t(k) + size_t(lane) * 8u);
                float sum = 0.0f, ag = 0.0f, au = 0.0f;
                {
                  const float4 vx = float4(as_type<vec<T, 4>>(pk.xy));
                  sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
                  ag += vx[0] * float(glo[0]); au += vx[0] * float(ulo[0]);
                  ag += vx[1] * float(glo[1]); au += vx[1] * float(ulo[1]);
                  ag += vx[2] * float(glo[2]); au += vx[2] * float(ulo[2]);
                  ag += vx[3] * float(glo[3]); au += vx[3] * float(ulo[3]);
                }
                {
                  const float4 vx = float4(as_type<vec<T, 4>>(pk.zw));
                  sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
                  ag += vx[0] * float(ghi[0]); au += vx[0] * float(uhi[0]);
                  ag += vx[1] * float(ghi[1]); au += vx[1] * float(uhi[1]);
                  ag += vx[2] * float(ghi[2]); au += vx[2] * float(uhi[2]);
                  ag += vx[3] * float(ghi[3]); au += vx[3] * float(uhi[3]);
                }
                const float dg = gs * ag + sum * gb, du = us * au + sum * ub;
                if (t == 0u) { g0 += dg; u0 += du; } else if (t == 1u) { g1 += dg; u1 += du; }
                else if (t == 2u) { g2 += dg; u2 += du; } else { g3 += dg; u3 += du; }
              }
            }
            const float s = qwen4_lane_sum8_reg(g0, g1, g2, g3, u0, u1, u2, u3, lane);
            const float uv_f = simd_shuffle_down(s, ushort(4));
            if (lane < 4u) {
              const T gv = T(s), uv = T(uv_f);
              y[size_t(t0 + lane) * 512u + out_row] = (gv * DedupSharedSigmoid()(gv)) * uv;
            }
          }
          return;
        }
        const uint zr = z1 - SHJ * TILES;
        const uint job = zr / TILES, tile = zr % TILES;
        if (job >= job_count[0]) return;
        const uint info = jobs[job], cnt = info & 255u, packed_slots = slots[job];
        const uint ebase = (info >> 8u) * 1024u;
        const uint row0 = (tile * uint(S) + sg) * uint(NR);
        #if GF_FORM == 2
        const uint lut = mt_r[lane];
        #endif
        #pragma clang loop unroll(disable)
        for (uint ir = 0u; ir < uint(NR); ++ir) {
          const uint out_row = row0 + ir;
          const uint row_idx = ebase + out_row;
          float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
          float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
          #pragma clang loop unroll(disable)
          for (int k = 0; k < 2048; k += 512) {
            const device uint2* g8 = (const device uint2*)((const device uint8_t*)w_r + size_t(row_idx) * 1024u + size_t(lane) * 8u + size_t(k >> 1));
            const uint2 gw = g8[0], uw = g8[65536u];
            #if GF_FORM == 2
            const uint pkt_g = row_idx * 4u + uint(k >> 9);
            const ushort2 ug = sb20i_load_u2(pk_r, mt_r, pkt_g, lane >> 2, lut);
            const ushort2 uu = sb20i_load_u2(pk_r, mt_r, pkt_g + 2048u, lane >> 2, lut);
            const float gs = float(as_type<T>(ug.x)), gb = float(as_type<T>(ug.y));
            const float us = float(as_type<T>(uu.x)), ub = float(as_type<T>(uu.y));
            #else
            const size_t q = size_t(row_idx) * 32u + size_t(lane >> 2) + size_t(k >> 6);
            const float gs = float(s_r[q]), gb = float(b_r[q]);
            const float us = float(s_r[q + 512u * 32u]), ub = float(b_r[q + 512u * 32u]);
            #endif
            const size_t xl = size_t(k) + size_t(lane) * 16u;
            #pragma clang loop unroll(disable)
            for (uint i = 0u; i < cnt; ++i) {
              const uint tok = ((packed_slots >> (8u * i)) & 255u) >> 3u;
              const float2 du = wgf_step_routed_u2<T>(x + size_t(tok) * 2048u + xl, gw, uw, gs, gb, us, ub);
              if (i == 0u) { g0 += du.x; u0 += du.y; } else if (i == 1u) { g1 += du.x; u1 += du.y; }
              else if (i == 2u) { g2 += du.x; u2 += du.y; } else { g3 += du.x; u3 += du.y; }
            }
          }
          const float s8 = qwen4_lane_sum8_reg(g0, g1, g2, g3, u0, u1, u2, u3, lane);
          const float u8v = simd_shuffle_down(s8, ushort(4));
          if (lane < cnt) {
            const uint sl = (packed_slots >> (8u * lane)) & 255u;
            const T gv = T(s8), uv = T(u8v);
            yr[size_t(sl) * 512u + out_row] = (gv * DedupSharedSigmoid()(gv)) * uv;
          }
        }
        """
}
