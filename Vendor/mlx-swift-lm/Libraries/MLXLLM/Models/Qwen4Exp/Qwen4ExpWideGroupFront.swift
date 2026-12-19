// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Grouped MoE front v2 for the wide verify windows (16..32 rows), mirroring
// `Qwen4ExpWideGroupTail`:
//  1. `route`: exact top-8 softmax over `[W, 256]` logits, then counting-sort
//     bucketing by expert into packets of at most 4 `(token, slot)` entries
//     (`jobs`, `slots`, `job_count`), reused directly by `WideGroupTail`.
//  2. `proj`: cooperative `4,608 B` threadgroup staging (`tg_x` + `tg_sum`) so
//     all `S` SIMD groups share one load of each packet's `1..4` activations;
//     reuses `Qwen4ExpWideGroupTail.groupHeader` (`gt_decode4`/`gt_decode8`)
//     to decode each weight word ONCE across all `1..4` slots; compact
//     `R_GRID=2048` grid-stride loop over `job_count[0] * TILES` (zero empty
//     TGs). Supports dense (`form=0`) and SB20i (`form=2`).
// Every arithmetic op, butterfly and cast matches `wideWindowsLaunch` bit for
// bit; bit-checked across 5 route distributions and cold-raced at load.
// Kill/force: `DARKBLOOM_QWEN4_WIDE_GROUPED_FRONT=0|force`.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpWideGroupFront {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let mode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_GROUPED_FRONT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r == "force" { return "force" }
        return ["0", "false", "off", "no"].contains(r) ? "off" : "race"
    }()

    /// `form`: 0 dense routed scales/biases, 2 SB20i interleaved packets.
    struct Launches {
        let route: Launch
        let proj: Launch
        let form: Int
        let rows: Int
    }

    /// `(s, nr)` per form: all strictly `<= 60 GPR`, `0 B` spill, `4,608 B` TGP on g17s.
    static func shapes(for form: Int) -> [(s: Int, nr: Int)] {
        form == 2 ? [(4, 1)] : [(4, 1), (8, 1)]
    }

    private static let routedGrid = 2048
    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Launches]()

    static func served(rows: Int) -> Launches? { lock.withLock { selected[rows] } }
    static func usesSB20i(rows: Int) -> Bool { lock.withLock { selected[rows]?.form == 2 } }
    static func drop(rows: Int) -> Bool { lock.withLock { selected.removeValue(forKey: rows) != nil } }

    static func launches(rows: Int, form: Int, s: Int, nr: Int) -> Launches? {
        guard mode != "off", rows % 4 == 0, (16 ... 32).contains(rows), form == 0 || form == 2,
            (4 ... 8).contains(s), nr == 1, 512 % (s * nr) == 0,
            form != 2 || Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled
        else { return nil }
        let routed = form == 2 ? ["pk_r", "mt_r"] : ["s_r", "b_r"]
        let hdr = "using namespace metal;\n#define GF_FORM \(form)\n#define GF_RGRID \(routedGrid)u\n"
            + Qwen4ExpWideGroupTail.groupHeader + "\n" + helpers
            + (form == 2 ? "\n" + Qwen4ExpSB20Interleaved.decodeHeader : "")
        let route = MLXFast.metalKernel(
            name: "qwen4_wide_group_front_route", inputNames: ["logits"],
            outputNames: ["ids_out", "scores_out", "jobs", "slots", "job_count"],
            source: routeSource, header: "using namespace metal;\n", ensureRowContiguous: true)
        let proj = MLXFast.metalKernel(
            name: form == 2 ? "qwen4_wide_group_front_proj_v2_sb20i" : "qwen4_wide_group_front_proj_v2",
            inputNames: ["x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l", "w_r"]
                + routed + ["jobs", "slots", "job_count"],
            outputNames: ["y", "yl", "yr"], source: projSource, header: hdr,
            ensureRowContiguous: true)
        let tiles = 512 / (s * nr), sharedJobs = rows / 4
        return Launches(
            route: route.prepare(
                template: [("T", DType.bfloat16), ("W", rows)],
                grid: (32, 8, 1), threadGroup: (32, 8, 1),
                outputShapes: [[rows, 8], [rows, 8], [256], [256], [1]],
                outputDTypes: [.uint32, .bfloat16, .uint32, .uint32, .uint32]),
            proj: proj.prepare(
                template: [("T", DType.bfloat16), ("W", rows), ("S", s), ("NR", nr)],
                grid: (32, s, tiles * sharedJobs + 1 + routedGrid), threadGroup: (32, s, 1),
                outputShapes: [[1, rows, 512], [1, rows, 1], [8 * rows, 512]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16]),
            form: form, rows: rows)
    }

    /// Runs `route` + `proj`, returning the stock 5 front outputs plus the
    /// packet table `(jobs, slots, jobCount)` for reuse by `WideGroupTail`.
    static func run(_ l: Launches, _ a: [MLXArray], sb20: (pkts: MLXArray, meta: MLXArray)? = nil)
        -> (front: [MLXArray], jobs: MLXArray, slots: MLXArray, jobCount: MLXArray)?
    {
        guard a.count == 14 else { return nil }
        let r = l.route([a[13]])
        guard r.count == 5 else { return nil }
        var pi = Array(a[0 ..< 11])
        if l.form == 2 {
            guard let sb20 else { return nil }
            pi += [sb20.pkts, sb20.meta]
        } else {
            pi += [a[11], a[12]]
        }
        pi += [r[2], r[3], r[4]]
        let p = l.proj(pi)
        guard p.count == 3 else { return nil }
        return ([p[0], p[1], p[2], r[0], r[1]], r[2], r[3], r[4])
    }

    // MARK: - Load-time selection

    static func prepare(
        _ blocks: [Qwen35SparseMoeBlock], rows: Int, stock: Launch, allowSB20: Bool
    ) {
        _ = drop(rows: rows)
        guard mode != "off", blocks.count >= 3 else { return }
        // Pack SB20i gateUp BEFORE snapshotting frontInputs so b.1 is populated even
        // when narrow front-sb20i did not pre-pack gateUp.
        let forms = allowSB20 && Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled
            && Qwen4ExpSB20Interleaved.packGateUp(blocks, ignoreEnv: true) ? [0, 2] : [0]
        let nCold = min(8, blocks.count)
        let coldIdx = (0 ..< nCold).map { $0 * (blocks.count - 1) / max(1, nCold - 1) }
        let coldBlocks = coldIdx.map { blocks[$0] }
        let checkBlocks = [blocks[0], blocks[blocks.count / 2], blocks[blocks.count - 1]]
        let checkBanks = checkBlocks.compactMap { frontInputs($0) }
        let coldBanks = coldBlocks.compactMap { frontInputs($0) }
        guard checkBanks.count == 3, coldBanks.count >= 3 else {
            report(rows, "off: banks unavailable"); return
        }
        var best: Launches? = nil
        var notes = [String]()
        for form in forms {
            for shape in shapes(for: form) {
                let label = "f\(form)_s\(shape.s)n\(shape.nr)"
                guard let l = launches(rows: rows, form: form, s: shape.s, nr: shape.nr) else {
                    notes.append("\(label) unavail"); continue
                }
                var why = ""
                let exact = (try? withError { _ in try matches(l, stock, checkBanks, rows: rows, why: &why) }) ?? false
                guard exact else { notes.append("\(label) MISMATCH(\(why.isEmpty ? "err" : why))"); continue }
                if best == nil {
                    best = l; notes.append("\(label) exact")
                } else if let cur = best,
                    raceWon(coldBanks, rows: rows, base: cur, alt: l, label: "wide grouped front \(label) vs f\(cur.form)")
                {
                    best = l; notes.append("\(label) exact-win")
                } else {
                    notes.append("\(label) exact-slower")
                }
            }
        }
        guard let cand = best else { report(rows, notes.joined(separator: ", ")); return }
        if mode == "force" {
            lock.withLock { selected[rows] = cand }
            notes.append("FORCE(f\(cand.form))")
        } else {
            let wins = raceVsStock(coldBanks, rows: rows, stock: stock, alt: cand)
            if wins { lock.withLock { selected[rows] = cand } }
            notes.append(wins ? "SELECTED(f\(cand.form))" : "kept-stock")
        }
        report(rows, notes.joined(separator: ", "))
    }

    private static func report(_ rows: Int, _ text: String) {
        FileHandle.standardError.write(Data("[qwen4-wide-grouped-front] \(rows) rows: \(text)\n".utf8))
    }

    private static func frontInputs(_ block: Qwen35SparseMoeBlock) -> ([MLXArray], (MLXArray, MLXArray)?)? {
        guard let g = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.gateProj, rows: 4),
            let u = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.upProj, rows: 4),
            let gl = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpertGate, rows: 4),
            let r = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([4, 8], dtype: .uint32))?.gateUp,
            r.weight.shape == [256, 1024, 256]
        else { return nil }
        let arr = [g.weight, g.scales, g.biases, u.weight, u.scales, u.biases,
                   gl.weight, gl.scales, gl.biases, r.weight, r.scales, r.biases]
        let sb = Qwen4ExpSB20Interleaved.bank(forWeight: r.weight, scales: r.scales, biases: r.biases)
            .map { ($0.pkts, $0.meta) }
        return (arr, sb)
    }

    private static func makeCase(
        _ bank: ([MLXArray], (MLXArray, MLXArray)?), rows: Int, route: Qwen4ExpWideGroupTail.Route,
        seed: Int, scale: Float = 1
    ) -> ([MLXArray], (MLXArray, MLXArray)?) {
        let k = MLXRandom.split(key: MLXRandom.key(UInt64(seed)), into: 2)
        let x = (MLXRandom.normal([1, rows, 2048], key: k[0]) * scale).asType(.bfloat16)
        var lgt = [Float](repeating: 0, count: rows * 256)
        var state = UInt64(truncatingIfNeeded: seed) &* 0x9E37_79B9_7F4A_7C15 | 1
        func next(_ n: Int) -> Int {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17
            return Int(state % UInt64(n))
        }
        func sample(_ pool: [Int], _ cnt: Int) -> [Int] {
            var p = pool
            for i in 0 ..< cnt { p.swapAt(i, i + next(p.count - i)) }
            return Array(p[0 ..< cnt])
        }
        if route == .random {
            let l = (MLXRandom.normal([rows, 256], key: k[1]) * 1.5).asType(.bfloat16)
            return ([x] + bank.0 + [l], bank.1)
        }
        let basePool = sample(Array(0 ..< 256), 24)
        var cur = sample(Array(0 ..< 256), 8)
        for t in 0 ..< rows {
            let chosen: [Int]
            switch route {
            case .copy:
                chosen = cur
                let keep = sample(cur, 5)
                cur = keep + sample((0 ..< 256).filter { !keep.contains($0) }, 3)
            case .same:
                chosen = cur
            case .singles:
                chosen = Array(((t * 8) ..< (t * 8 + 8)).map { $0 & 255 })
            default:
                chosen = sample(Array(basePool[(t % 3) ..< (t % 3) + 8 + t % 13]), 8)
            }
            for e in chosen { lgt[t * 256 + e] = 4.0 + Float(next(100)) * 0.01 }
        }
        let l = (MLXRandom.normal([rows, 256], key: k[1]) * 0.3 + MLXArray(lgt).reshaped(rows, 256)).asType(.bfloat16)
        return ([x] + bank.0 + [l], bank.1)
    }

    private static func matches(
        _ l: Launches, _ stock: Launch, _ banks: [([MLXArray], (MLXArray, MLXArray)?)], rows: Int,
        why: inout String
    ) throws -> Bool {
        let routes: [Qwen4ExpWideGroupTail.Route] = [.copy, .random, .same, .singles, .mixed]
        for (i, b) in banks.enumerated() {
            if l.form == 2 && b.1 == nil { why = "no-sb20-b\(i)"; return false }
            for (j, rt) in routes.enumerated() {
                for (m, sc) in [Float(1), 4, 0.05].enumerated() {
                    let (a, sb) = makeCase(b, rows: rows, route: rt, seed: 0x4746_4300 + 64 * i + 8 * j + m, scale: sc)
                    let want = stock(a)
                    guard want.count == 5, let got = run(l, a, sb20: sb) else {
                        why = "run-nil-b\(i)-r\(j)-s\(m)"; return false
                    }
                    if !(try Qwen4ExpExpertFront.matches(want, got.front)) {
                        var parts = [String]()
                        for o in 0 ..< 5 {
                            let x = want[o].dtype == .bfloat16 ? want[o].view(dtype: .uint16) : want[o]
                            let y = got.front[o].dtype == .bfloat16 ? got.front[o].view(dtype: .uint16) : got.front[o]
                            let c = notEqual(x, y).asType(.int32).sum()
                            eval(c)
                            if c.item(Int.self) != 0 { parts.append("o\(o)=\(c.item(Int.self))") }
                        }
                        why = "b\(i)-r\(j)-s\(m):" + parts.joined(separator: "+")
                        return false
                    }
                }
            }
        }
        return true
    }

    private static func raceWon(
        _ banks: [([MLXArray], (MLXArray, MLXArray)?)], rows: Int, base: Launches, alt: Launches, label: String
    ) -> Bool {
        let cases = banks.enumerated().map { makeCase($0.1, rows: rows, route: .copy, seed: 0x4746_1000 + $0.0) }
        for c in cases { eval(c.0[0], c.0[13]) }
        let n = cases.count, per = min(4, n)
        return (try? withError { _ in
            try Qwen4ExpKernelChoice.preferAlternative(
                label, outputs: per * 5, timeGraphConstruction: false, trials: 10, cutoff: 0.98
            ) { useAlt, i in
                var out = [MLXArray]()
                for s in 0 ..< per {
                    let c = cases[(i * per + s) % n]
                    guard let r = run(useAlt ? alt : base, c.0, sb20: c.1) else { return [] }
                    out += r.front
                }
                return out
            }
        }) ?? false
    }

    private static func raceVsStock(
        _ banks: [([MLXArray], (MLXArray, MLXArray)?)], rows: Int, stock: Launch, alt: Launches
    ) -> Bool {
        let cases = banks.enumerated().map { makeCase($0.1, rows: rows, route: .copy, seed: 0x4746_2000 + $0.0) }
        for c in cases { eval(c.0[0], c.0[13]) }
        let n = cases.count, per = min(4, n)
        return (try? withError { _ in
            try Qwen4ExpKernelChoice.preferAlternative(
                "wide grouped vs stock front \(rows)", outputs: per * 5, timeGraphConstruction: false,
                trials: 12, cutoff: 0.97
            ) { useAlt, i in
                var out = [MLXArray]()
                for s in 0 ..< per {
                    let c = cases[(i * per + s) % n]
                    let r = useAlt ? (run(alt, c.0, sb20: c.1)?.front ?? []) : stock(c.0)
                    guard r.count == 5 else { return [] }
                    out += r
                }
                return out
            }
        }) ?? false
    }

    // MARK: - Kernels

    private static let routeSource = """
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        threadgroup uint tg_ids[W * 8];
        threadgroup atomic_uint counts[256];
        threadgroup uint ebase[256], sorted[W * 8], sbase[8], jbase[8];
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b_idx = sg; b_idx < uint(W); b_idx += 8u) {
          \(Qwen4ExpExpertFront.dedupRouteSoftmax(inExpr: "logits + size_t(b_idx) * 256u"))
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool live = tid < uint(W) * 8u;
        uint expert = 0u, pos = 0u;
        if (live) {
          expert = tg_ids[tid] & 255u;
          pos = atomic_fetch_add_explicit(&counts[expert], 1u, memory_order_relaxed);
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
        if (live) sorted[ebase[expert] + pos] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dst = jbase[sg] + joff;
        for (uint p = 0; p < pk; ++p) {
          const uint n = min(4u, c - 4u * p);
          uint packed = 0u;
          for (uint j = 0; j < n; ++j) packed |= sorted[s0 + 4u * p + j] << (8u * j);
          jobs[dst] = (tid << 8) | n;
          slots[dst] = packed;
          ++dst;
        }
        """

    private static let helpers = """
        struct Qwen4GFSharedSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        inline float gf_sum4(float v0, float v1, float v2, float v3, uint lane) {
          const bool b0 = (lane & 1u) != 0u, b1 = (lane & 2u) != 0u;
          float a0 = (b0 ? v1 : v0) + simd_shuffle_xor(b0 ? v0 : v1, ushort(1));
          float a1 = (b0 ? v3 : v2) + simd_shuffle_xor(b0 ? v2 : v3, ushort(1));
          float x = (b1 ? a1 : a0) + simd_shuffle_xor(b1 ? a0 : a1, ushort(2));
          x += simd_shuffle_xor(x, ushort(4));
          x += simd_shuffle_xor(x, ushort(8));
          x += simd_shuffle_xor(x, ushort(16));
          return x;
        }
        inline float gf_sum8(float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7, uint lane) {
          const bool b0 = (lane & 1u) != 0u, b1 = (lane & 2u) != 0u, b2 = (lane & 4u) != 0u;
          float a0 = (b0 ? v1 : v0) + simd_shuffle_xor(b0 ? v0 : v1, ushort(1));
          float a1 = (b0 ? v3 : v2) + simd_shuffle_xor(b0 ? v2 : v3, ushort(1));
          float a2 = (b0 ? v5 : v4) + simd_shuffle_xor(b0 ? v4 : v5, ushort(1));
          float a3 = (b0 ? v7 : v6) + simd_shuffle_xor(b0 ? v6 : v7, ushort(1));
          float c0 = (b1 ? a1 : a0) + simd_shuffle_xor(b1 ? a0 : a1, ushort(2));
          float c1 = (b1 ? a3 : a2) + simd_shuffle_xor(b1 ? a2 : a3, ushort(2));
          float x = (b2 ? c1 : c0) + simd_shuffle_xor(b2 ? c0 : c1, ushort(4));
          x += simd_shuffle_xor(x, ushort(8));
          x += simd_shuffle_xor(x, ushort(16));
          return x;
        }
        template <typename T>
        inline float gf_dot4_tgx(
            const thread float* wd, const threadgroup ushort4 (*tx)[32],
            float sc, float bi, float sum, uint lane) {
          float accum = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 4; ++i) {
            const float4 vx = float4(as_type<vec<T, 4>>(tx[i][lane]));
            accum += (vx[0] * wd[4 * i]
                      + (vx[1] / 16.0f) * wd[4 * i + 1]
                      + (vx[2] / 256.0f) * wd[4 * i + 2]
                      + (vx[3] / 4096.0f) * wd[4 * i + 3]);
          }
          return sc * accum + sum * bi;
        }
        template <typename T>
        inline float gf_dot8_tgx(
            const thread float* wd, const threadgroup ushort4 (*tx)[32],
            float sc, float bi, float sum, uint lane) {
          float accum = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 2; ++j) {
            const float4 vx = float4(as_type<vec<T, 4>>(tx[j][lane]));
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) accum += vx[i] * wd[4 * j + i];
          }
          return sc * accum + sum * bi;
        }
        """

    private static let projSource = """
        constexpr uint TILES = 512u / uint(S * NR);
        constexpr uint SHJ = uint(W) / 4u;
        const uint z = threadgroup_position_in_grid.z;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        threadgroup ushort4 tg_x[4][4][32];
        threadgroup float tg_sum[4][32];
        if (z < SHJ * TILES) {
          const uint job = z / TILES, tile = z % TILES, bt = job * 4u;
          const uint row0 = (tile * uint(S) + sg) * uint(NR);
          float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
          for (int k = 0; k < 2048; k += 256) {
            if (sg < 4u) {
              const device packed_ushort4* xp = (const device packed_ushort4*)(
                  x + size_t(bt + sg) * 2048u + size_t(k) + size_t(lane) * 8u);
              float sm = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 2; ++j) {
                const ushort4 u4 = ushort4(xp[j]);
                tg_x[sg][j][lane] = u4;
                const float4 vx = float4(as_type<vec<T, 4>>(u4));
                sm += vx[0]; sm += vx[1]; sm += vx[2]; sm += vx[3];
              }
              tg_sum[sg][lane] = sm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint q = row0 * 16u + (lane >> 4) + uint(k >> 7);
            const device uint8_t* g8 = (const device uint8_t*)w_g
                + size_t(row0) * 2048u + size_t(lane) * 8u + size_t(k);
            const device uint8_t* u8 = (const device uint8_t*)w_u
                + size_t(row0) * 2048u + size_t(lane) * 8u + size_t(k);
            float wd[8];
            gt_decode8(uint2(*(const device packed_uint2*)g8), wd);
            const float gs = float(s_g[q]), gb = float(b_g[q]);
            g0 += gf_dot8_tgx<T>(wd, tg_x[0], gs, gb, tg_sum[0][lane], lane);
            g1 += gf_dot8_tgx<T>(wd, tg_x[1], gs, gb, tg_sum[1][lane], lane);
            g2 += gf_dot8_tgx<T>(wd, tg_x[2], gs, gb, tg_sum[2][lane], lane);
            g3 += gf_dot8_tgx<T>(wd, tg_x[3], gs, gb, tg_sum[3][lane], lane);
            gt_decode8(uint2(*(const device packed_uint2*)u8), wd);
            const float us = float(s_u[q]), ub = float(b_u[q]);
            u0 += gf_dot8_tgx<T>(wd, tg_x[0], us, ub, tg_sum[0][lane], lane);
            u1 += gf_dot8_tgx<T>(wd, tg_x[1], us, ub, tg_sum[1][lane], lane);
            u2 += gf_dot8_tgx<T>(wd, tg_x[2], us, ub, tg_sum[2][lane], lane);
            u3 += gf_dot8_tgx<T>(wd, tg_x[3], us, ub, tg_sum[3][lane], lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          const float s = gf_sum8(g0, g1, g2, g3, u0, u1, u2, u3, lane);
          const float uvf = simd_shuffle_down(s, ushort(4));
          if (lane < 4u) {
            const T gv = T(s), uv = T(uvf);
            const T sv = Qwen4GFSharedSigmoid()(gv);
            const T v = gv * sv;
            y[size_t(bt + lane) * 512u + row0] = v * uv;
          }
          return;
        }
        if (z == SHJ * TILES) {
          if (sg != 0u) return;
          #pragma clang loop unroll(disable)
          for (uint bt = 0u; bt < uint(W); bt += 4u) {
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 2048; k += 128) {
              const uchar4 w4 = as_type<uchar4>(w_l[(k >> 2) + int(lane)]);
              const int q = (k >> 6) + int(lane >> 4);
              const float sc = float(s_l[q]), bs = float(b_l[q]);
              _Pragma("clang loop unroll(full)")
              for (uint t = 0u; t < 4u; ++t) {
                const float4 vx = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(x + size_t(bt + t) * 2048u + size_t(k) + size_t(lane) * 4u))));
                const float sm = ((vx[0] + vx[1]) + vx[2]) + vx[3];
                const float ac = (((vx[0] * float(half(w4[0]))) + vx[1] * float(half(w4[1]))) + vx[2] * float(half(w4[2]))) + vx[3] * float(half(w4[3]));
                const float dv = sc * ac + sm * bs;
                if (t == 0u) a0 += dv; else if (t == 1u) a1 += dv; else if (t == 2u) a2 += dv; else a3 += dv;
              }
            }
            const float val = gf_sum4(a0, a1, a2, a3, lane);
            if (lane < 4u) yl[bt + lane] = T(val);
          }
          return;
        }
        const uint total = job_count[0] * TILES;
        #if GF_FORM == 2
        const uint lut = mt_r[lane];
        #endif
        for (uint zr = z - SHJ * TILES - 1u; zr < total; zr += GF_RGRID) {
          const uint job = zr / TILES, tile = zr % TILES;
          const uint info = jobs[job], cnt = info & 255u, eid = info >> 8, pslots = slots[job];
          const uint row0 = tile * uint(S) + sg;
          const uint row_idx = eid * 1024u + row0;
          float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
          for (int k = 0; k < 2048; k += 512) {
            if (sg < cnt) {
              const uint tok = ((pslots >> (sg * 8u)) & 255u) >> 3;
              const device packed_ushort4* xp = (const device packed_ushort4*)(
                  x + size_t(tok) * 2048u + size_t(k) + size_t(lane) * 16u);
              float sm = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                const ushort4 u4 = ushort4(xp[j]);
                tg_x[sg][j][lane] = u4;
                const float4 vx = float4(as_type<vec<T, 4>>(u4));
                sm += vx[0] + vx[1] + vx[2] + vx[3];
              }
              tg_sum[sg][lane] = sm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const device uint8_t* g8 = (const device uint8_t*)w_r
                + size_t(row_idx) * 1024u + size_t(lane) * 8u + size_t(k >> 1);
            #if GF_FORM == 2
            const uint pg = row_idx * 4u + uint(k >> 9), gl = lane >> 2;
            {
              float wd[16];
              gt_decode4(uint2(*(const device packed_uint2*)g8), wd);
              const ushort2 ug = sb20i_load_u2(pk_r, mt_r, pg, gl, lut);
              const float gs = float(as_type<T>(ug.x)), gb = float(as_type<T>(ug.y));
              if (cnt > 0u) g0 += gf_dot4_tgx<T>(wd, tg_x[0], gs, gb, tg_sum[0][lane], lane);
              if (cnt > 1u) g1 += gf_dot4_tgx<T>(wd, tg_x[1], gs, gb, tg_sum[1][lane], lane);
              if (cnt > 2u) g2 += gf_dot4_tgx<T>(wd, tg_x[2], gs, gb, tg_sum[2][lane], lane);
              if (cnt > 3u) g3 += gf_dot4_tgx<T>(wd, tg_x[3], gs, gb, tg_sum[3][lane], lane);
            }
            {
              float wd[16];
              gt_decode4(uint2(*(const device packed_uint2*)(g8 + 512u * 1024u)), wd);
              const ushort2 uu = sb20i_load_u2(pk_r, mt_r, pg + 2048u, gl, lut);
              const float us = float(as_type<T>(uu.x)), ub = float(as_type<T>(uu.y));
              if (cnt > 0u) u0 += gf_dot4_tgx<T>(wd, tg_x[0], us, ub, tg_sum[0][lane], lane);
              if (cnt > 1u) u1 += gf_dot4_tgx<T>(wd, tg_x[1], us, ub, tg_sum[1][lane], lane);
              if (cnt > 2u) u2 += gf_dot4_tgx<T>(wd, tg_x[2], us, ub, tg_sum[2][lane], lane);
              if (cnt > 3u) u3 += gf_dot4_tgx<T>(wd, tg_x[3], us, ub, tg_sum[3][lane], lane);
            }
            #else
            const size_t q = size_t(row_idx) * 32u + size_t(lane >> 2) + size_t(k >> 6);
            const float gs = float(s_r[q]), gb = float(b_r[q]);
            const float us = float(s_r[q + 512u * 32u]), ub = float(b_r[q + 512u * 32u]);
            float wd[16];
            gt_decode4(uint2(*(const device packed_uint2*)g8), wd);
            if (cnt > 0u) g0 += gf_dot4_tgx<T>(wd, tg_x[0], gs, gb, tg_sum[0][lane], lane);
            if (cnt > 1u) g1 += gf_dot4_tgx<T>(wd, tg_x[1], gs, gb, tg_sum[1][lane], lane);
            if (cnt > 2u) g2 += gf_dot4_tgx<T>(wd, tg_x[2], gs, gb, tg_sum[2][lane], lane);
            if (cnt > 3u) g3 += gf_dot4_tgx<T>(wd, tg_x[3], gs, gb, tg_sum[3][lane], lane);
            gt_decode4(uint2(*(const device packed_uint2*)(g8 + 512u * 1024u)), wd);
            if (cnt > 0u) u0 += gf_dot4_tgx<T>(wd, tg_x[0], us, ub, tg_sum[0][lane], lane);
            if (cnt > 1u) u1 += gf_dot4_tgx<T>(wd, tg_x[1], us, ub, tg_sum[1][lane], lane);
            if (cnt > 2u) u2 += gf_dot4_tgx<T>(wd, tg_x[2], us, ub, tg_sum[2][lane], lane);
            if (cnt > 3u) u3 += gf_dot4_tgx<T>(wd, tg_x[3], us, ub, tg_sum[3][lane], lane);
            #endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          const float s8 = gf_sum8(g0, g1, g2, g3, u0, u1, u2, u3, lane);
          const float u8v = simd_shuffle_down(s8, ushort(4));
          if (lane < cnt) {
            const uint sl = (pslots >> (lane * 8u)) & 255u;
            const T gv = T(s8), uv = T(u8v);
            const T sv = Qwen4GFSharedSigmoid()(gv);
            const T v = gv * sv;
            yr[size_t(sl) * 512u + row0] = v * uv;
          }
        }
        """
}
