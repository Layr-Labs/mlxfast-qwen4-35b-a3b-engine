// Copyright © 2026 Eigen Labs.
//
// The routed experts' front (gate and up) for 104 and 128 rows, with the busy experts on the GPU's matrix units.
//
// A few experts take most of a wide window's slots: about 120 of the 256 are used, and some 28 tiles of up to 32 slots
// of one expert hold nearly two thirds of the slots. The present packets of four slots read each weight word again for
// every four rows; there the front is limited by its arithmetic, not by memory. Here one launch cuts every expert's
// slots into tiles of 32 and 16 rows for the matrix units and leaves the rest to the present packets. The three
// launches share no output and run side by side; `finish` puts their results into the front's one output.
//
// The activations for each group of 64 are rounded onto a common binary grid. On
// this grid every partial sum against the original 4-bit codes fits in FP32.
// The error interval includes the discarded tails. If only one operand
// of the final product can take two adjacent BF16 values, the finish pass
// tests both and keeps a common finite result. Otherwise any unresolved
// operand is recomputed in the original order.
//
// `DARKBLOOM_QWEN4_WIDE_FRONT_ACCEL=0` turns it off.
//
// S = 8 W slots, slot = 8 token + rank. p = a slot's place when all are ordered by expert; the order within one expert
// is free, as in the present route, and all outputs of one launch agree on it.
//   route:   ids u32 [W, 8]
//            -> jobs, slots, job_count: the packets of all slots, as `Qwen4ExpWideGroupTail.routeLaunch` makes them, for the tail
//               jobs2, slots2, count2: the same for the slots without a tile, including the 1...4 left after a 16-row tile
//               tiles32 u32 [W / 2, 2], tiles16 u32 [W, 2]: expert | first of its packets in `jobs` << 8, first p | rows << 16; tile_count u32 [2]
//               place u32 [S]: p | expert << 16 | a tile of 16 << 30 | a tile << 31
//   rows: x bf16 [1, W, 2048], place -> rounded bf16 [S + 32, 2048], grp f32 [S + 32, 32, 2], lim bf16 [S + 32, 96], by p
//   tiles: rounded, grp, lim, w_r, coef, caps, tiles, tile_count -> y1 bf16 [S, 1024], mask u8 [S, 1024 / columns]
//   finish:  xs, sums, w_r, s_r, b_r, place, yr (packets), y16, m16, y32, m32 -> y bf16 [S, 512]
import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelFront {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_ACCEL")
    static let widths = [104, 128]

    /// How an expert's slots beyond its full tiles of 32 are cut: fewer than `least` go to packets, up to `split` make a tile of
    /// 16 rows and packets for what exceeds it, more make a tile of 32.
    struct Cut: Equatable {
        let least, split: Int
        /// `least` 8 ... 17: `route` holds at most W tiles of 16 rows, and leaves out at most 16 slots of an expert. `split` 16 ... 31:
        /// a tile of 32 has at least 17 slots, so there are at most W / 2.
        var valid: Bool { (8 ... 17).contains(least) && (16 ... 31).contains(split) }

        /// `DARKBLOOM_QWEN4_WIDE_<side>_TILE_LEAST` and `_TILE_SPLIT`. A value that is no number or out of range: the default.
        static func named(_ side: String, _ own: Cut) -> Cut {
            let env = ProcessInfo.processInfo.environment
            let asked = Cut(
                least: env["DARKBLOOM_QWEN4_WIDE_\(side)_TILE_LEAST"].flatMap { Int($0) } ?? own.least,
                split: env["DARKBLOOM_QWEN4_WIDE_\(side)_TILE_SPLIT"].flatMap { Int($0) } ?? own.split)
            return asked.valid ? asked : own
        }
    }
    /// Off: on recorded routes the front loses 5 us a layer with 10 and 15 to 17 with 8, and the tail, which shared its route, gains 2.5 at most.
    /// `DARKBLOOM_QWEN4_WIDE_FRONT_LEAST_RACE=1`: one cut of 12 for both, raced at load against 10 and 8, as before.
    static let leastRaceEnabled = ["1", "on", "true", "yes"].contains(
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_FRONT_LEAST_RACE"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    /// A tile of 16 rows costs the front as much as one of 32, the tail half as much: each has its own cut and route launch, side by side. From the
    /// route to the tail 4 to 5 us a layer less than with one cut of 12 (recorded routes, 104 and 128 rows).
    static let frontCut = Cut.named("FRONT", Cut(least: leastRaceEnabled ? 12 : 14, split: 16))
    static let tailCut = Cut.named("TAIL", Cut(least: leastRaceEnabled ? 12 : 10, split: 16))
    static let unified64Enabled = enabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_UNIFIED_NT64")
    /// The joined launch with 32 columns on two SIMD groups (`fe3935ed`, akki-rock05), raced after the one with 64.
    static let unified32Enabled = unified64Enabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_UNIFIED_NT32")

    /// The codes are never negative, so every partial sum of x c lies between -15 times the negative and 15 times the positive
    /// part of |x|: the common grid follows the larger of the two instead of their sum, is often one bit finer, and fewer values
    /// have to be computed again. Front and tail. `DARKBLOOM_QWEN4_WIDE_ACCEL_SIDES=0`: the sum.
    static let sides = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_ACCEL_SIDES")

    // MARK: Tables

    /// One layer's immutable tables, made once at load.
    struct Table {
        let coef: MLXArray  // [256][N / 32][K / 64][32 scales, 32 biases], 16 bits each
        let caps: MLXArray  // [256][N][96] bf16, rounded up
    }

    struct Tables {
        let columnsPerLane: Int
        let columnsPerLane64: Int?
        private let stream: StreamOrDevice
        private let snapshots: [MLXArray]  // held, so that an identity stays its own
        private let entries: [Qwen4ExpWideWindow.MatrixBank.Key: Table]

        func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Table? {
            guard stream == .default, let id = Qwen4ExpWideWindow.MatrixBank.key(w, s, b) else { return nil }
            return entries[id]
        }

        /// nil when a layer's coefficients are outside the range the allowance was derived for, or without room.
        static func make(_ banks: [[MLXArray]]) throws -> Tables? {
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)), each = 256 * 1024 * (64 + 96) * 2
            guard !banks.isEmpty, banks.count <= 64, Device.defaultDevice().deviceType == .gpu,
                Memory.activeMemory + (banks.count + 2) * each + min(25 << 30, cap / 3) < cap,
                let columnsPerLane = try vectorWidth(nt: 32)
            else { return nil }
            let columnsPerLane64 = unified64Enabled ? (try? vectorWidth(nt: 64, groups: 4)) : nil
            var entries = [Qwen4ExpWideWindow.MatrixBank.Key: Table](), snapshots = [MLXArray]()
            for bank in banks {
                guard bank.count == 12 else { return nil }
                let (w, s, b) = (bank[9], bank[10], bank[11])
                guard w.dtype == .uint32, w.shape == [256, 1024, 256], s.shape == [256, 1024, 32], b.shape == s.shape,
                    s.dtype == .bfloat16, b.dtype == .bfloat16, let id = Qwen4ExpWideWindow.MatrixBank.key(w, s, b)
                else { return nil }
                if entries[id] != nil { continue }
                func within(_ a: MLXArray) -> MLXArray {
                    let size: MLXArray = abs(a.asType(.float32))
                    return all((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256))))
                }
                let inside = within(s) .&& within(b), out = columns([w, s, b])
                guard out.count == 2 else { return nil }
                try checkedEval(out + [inside])
                guard inside.item(Bool.self) else { return nil }
                for source in [w, s, b] {
                    var context = mlx_array_new()
                    guard mlx_array_set(&context, source.ctx) == 0 else { mlx_array_free(context); return nil }
                    snapshots.append(MLXArray(context))
                }
                entries[id] = Table(coef: out[0], caps: out[1])
            }
            return Tables(columnsPerLane: columnsPerLane, columnsPerLane64: columnsPerLane64, stream: .default, snapshots: snapshots, entries: entries)
        }
    }

    // MARK: One width

    struct Routed {
        var all: [MLXArray]  // the tail's packets: jobs, slots, job_count
        let left: [MLXArray]  // the packets of the slots without a tile
        let tiles32, tiles16, count: MLXArray
        var place: MLXArray
        /// What the tail's rows pass makes, where the front's last launch has made it already.
        var prepared = [MLXArray]()
    }

    struct Plan {
        let rows: Int
        let unified: Bool
        let route, prep, tile32, tile16, finish: Launch
        let tables: Tables
        /// Resolved before a trace, where arrays have no identity.
        var bound: Table?
        /// Tiles that form their open values again themselves.
        var closing: Closing?
        /// How many joined tiles of 64 columns the launch has room for.
        var joined64: Int?

        func table(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Table? { bound ?? tables.lookup(w, s, b) }

        func routed(_ ids: MLXArray) -> Routed? { Qwen4ExpAccelFront.routed(route, ids) }

        /// The tiles' results, and the packets without a tile, to be launched after them.
        /// `first`: makes a launch to go before the tiles, given an output of the rows' launch to wait for.
        /// `exact`: the activations and their sums as the packets read them, and the bank's scales and biases, for tiles that close.
        func tiles(
            _ x: MLXArray, after ready: [MLXArray], w: MLXArray, _ r: Routed, _ t: Table, exact: [MLXArray], first: ((MLXArray) -> MLXArray?)? = nil
        ) -> (done: [MLXArray], left: [MLXArray])? {
            let v = (closing?.prep ?? prep)([x, depends(input: r.place, dependencies: ready)])
            guard v.count == (closing == nil ? 3 : 4) else { return nil }
            var tiles32 = r.tiles32
            if let first {
                guard let before = first(v[0]) else { return nil }
                tiles32 = depends(input: tiles32, dependencies: [before])
            }
            if let closing {
                guard exact.count == 4, let done = closing.tile(v[0 ..< 3] + [w, t.coef, t.caps, tiles32, r.tiles16, r.count] + exact + [v[3]]).first
                else { return nil }
                return ([done], [depends(input: r.left[0], dependencies: [done])] + r.left[1...])
            }
            if unified {
                let both = tile32(v + [w, t.coef, t.caps, tiles32, r.tiles16, r.count])
                guard both.count == 2 else { return nil }
                return (both, [depends(input: r.left[0], dependencies: [both[0]])] + r.left[1...])
            }
            let large = tile32(v + [w, t.coef, t.caps, tiles32, r.count])
            guard large.count == 2 else { return nil }
            let small = tile16(v + [w, t.coef, t.caps, depends(input: r.tiles16, dependencies: [large[0]]), r.count])
            guard small.count == 2 else { return nil }
            return (small + large, [depends(input: r.left[0], dependencies: [small[0]])] + r.left[1...])
        }

        /// `packed`: the present packets' output over `tiles(...).left`.
        func join(_ done: [MLXArray], packed: MLXArray, scaled: [MLXArray], bank: [MLXArray], _ r: Routed) -> MLXArray? {
            Qwen4ExpServedLog.note(
                .front, closing != nil ? "matrix units, joined launch that closes, then packets"
                    : (unified ? "matrix units, joined launch, then packets" : "matrix units, then packets"), (2048, 1024, rows))
            if let closing { return closing.finish([r.place, packed] + done).first }
            return finish(scaled + bank + [r.place, packed] + done).first
        }
    }

    static func routed(_ route: Launch, _ ids: MLXArray) -> Routed? {
        let r = route([ids])
        guard r.count == 10 else { return nil }
        return Routed(all: Array(r[0 ..< 3]), left: Array(r[3 ..< 6]), tiles32: r[6], tiles16: r[7], count: r[8], place: r[9])
    }

    /// Everything one projection needs, from one launch: an expert's slots come in the order of the atomic tickets, so the lists
    /// of two launches must not be mixed.
    static func routeLaunch(rows w: Int, _ cut: Cut) -> Launch {
        let s = 8 * w, jobs = (s + 768) / 4
        return routeKernel.prepare(
            template: [("W", w), ("R", cut.least), ("CUT", cut.split)], grid: (32, 8, 1), threadGroup: (32, 8, 1),
            outputShapes: [[jobs], [2 * jobs], [1], [jobs], [2 * jobs], [1], [w / 2, 2], [w, 2], [2], [s]],
            outputDTypes: Array(repeating: .uint32, count: 10))
    }

    static func makePlan(rows w: Int, tables: Tables, cut: Cut = frontCut, unified64: Bool = false, columns nt: Int = 64) -> Plan? {
        guard enabled, widths.contains(w), cut.valid else { return nil }
        let s = 8 * w
        let prepLaunch = rowsKernel.prepare(
            grid: (128 * w, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[s + 32, 2048], [s + 32, 32, 2], [s + 32, 96]],
            outputDTypes: [.bfloat16, .float32, .bfloat16])
        if unified64 {
            guard nt == 64 || (nt == 32 && unified32Enabled),
                let vec64 = nt == 64 ? tables.columnsPerLane64 : Optional(tables.columnsPerLane) else { return nil }
            let threads = 2 * nt  // a SIMD group for sixteen columns
            // The two lists consume disjoint slots. A full tile takes 32,
            // a partial large tile more than split, and a small tile at
            // least cut.least slots. One grid can use their joint bound.
            let tileLimit = s / min(cut.least, cut.split + 1)
            let uni = unifiedTileKernel.prepare(
                template: [("K", 2048), ("NT", nt), ("SG", nt / 16), ("VEC", vec64)],
                grid: (threads * tileLimit, 1024 / nt, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[s, 1024], [s, 1024 / vec64]], outputDTypes: [.bfloat16, .uint8])
            let fin = unifiedFinishKernel.prepare(
                template: [("VEC", vec64)], grid: (128, s, 4), threadGroup: (128, 1, 1),
                outputShapes: [[s, 512]], outputDTypes: [.bfloat16])
            return Plan(rows: w, unified: true, route: routeLaunch(rows: w, cut), prep: prepLaunch, tile32: uni, tile16: uni, finish: fin, tables: tables,
                joined64: nt == 64 ? tileLimit : nil)
        }
        func tile(_ m: Int) -> Launch {
            tileKernel.prepare(
                template: [("K", 2048), ("MT", m), ("NT", tileColumns), ("SG", 2), ("VEC", tables.columnsPerLane)],
                grid: (64 * (m == 32 ? w / 2 : w), 1024 / tileColumns, 1), threadGroup: (64, 1, 1),
                outputShapes: [[s, 1024], [s, 1024 / tables.columnsPerLane]], outputDTypes: [.bfloat16, .uint8])
        }
        return Plan(
            rows: w, unified: false,
            route: routeLaunch(rows: w, cut),
            prep: prepLaunch,
            tile32: tile(32), tile16: tile(16),
            finish: finishKernel.prepare(
                template: [("VEC", tables.columnsPerLane)], grid: (32, 16, s), threadGroup: (32, 1, 1),
                outputShapes: [[s, 512]], outputDTypes: [.bfloat16]),
            tables: tables)
    }

    // MARK: Kernels

    /// One threadgroup of 256 threads, one for each expert. A slot's place in its expert is an atomic ticket.
    static let routeSource = """
        constexpr uint SLOTS = uint(W) * 8u, PASSES = (SLOTS + 255u) / 256u, ROOM = SLOTS + 3u * 256u;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = sg * 32u + lane;
        threadgroup atomic_uint counts[256];
        threadgroup uint4 base[256], totals[8];           // packets, slots, packets without a tile, tiles of 32 | of 16 << 16
        threadgroup ushort4 full[ROOM / 4u], left[ROOM / 4u];
        for (uint k = tid; k < ROOM / 4u; k += 256u) { full[k] = ushort4(0); left[k] = ushort4(0); }
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint expert[PASSES], pos[PASSES];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0; q < PASSES; ++q) {
          const uint at = tid + 256u * q;
          expert[q] = 0u; pos[q] = 0u;
          if (at < SLOTS) {
            expert[q] = ids[at] & 255u;
            pos[q] = atomic_fetch_add_explicit(&counts[expert[q]], 1u, memory_order_relaxed);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // After full tiles, a nearly empty second half wastes work in both projections.
        // Keep 16 rows on the tile and handle up to CUT - 16 suffix slots in the packet launch.
        // Every tile preceding a packet contains a multiple of four slots, so the packet lists agree.
        const uint count = atomic_load_explicit(&counts[tid], memory_order_relaxed), whole = count / 32u, over = count & 31u;
        constexpr uint SPLIT = uint(CUT);
        const uint wide = whole + (over > SPLIT ? 1u : 0u), slim = over <= SPLIT && over >= uint(R) ? 1u : 0u;
        const uint kept = over < uint(R) ? over : (over <= SPLIT && over > 16u ? over - 16u : 0u);
        const uint4 here = uint4((count + 3u) / 4u, count, (kept + 3u) / 4u, wide | (slim << 16u));
        const uint4 offset = simd_prefix_exclusive_sum(here);
        if (lane == 31u) totals[sg] = offset + here;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 before = simd_prefix_exclusive_sum(lane < 8u ? totals[lane] : uint4(0u));
        const uint4 first = simd_broadcast(before, ushort(sg)) + offset;
        if (tid == 8u) {
          job_count[0] = before.x; count2[0] = before.z;
          tile_count[0] = before.w & 65535u; tile_count[1] = before.w >> 16u;
        }
        base[tid] = first;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint q = 0; q < PASSES; ++q) {
          const uint at = tid + 256u * q;
          if (at < SLOTS) {
            const uint e = expert[q], held = atomic_load_explicit(&counts[e], memory_order_relaxed), last = held & 31u;
            const uint tiled = held - (last < uint(R) ? last : (last <= SPLIT && last > 16u ? last - 16u : 0u));
            const uint4 b = base[e];
            ((threadgroup ushort*)full)[4u * b.x + pos[q]] = ushort(at);
            uint to = (b.y + pos[q]) | (e << 16u);
            if (pos[q] >= tiled) ((threadgroup ushort*)left)[4u * b.z + pos[q] - tiled] = ushort(at);
            else to |= last <= SPLIT && pos[q] >= held - last ? 3u << 30u : 1u << 31u;
            place[at] = to;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < here.x; ++q) {
          jobs[first.x + q] = (tid << 8u) | min(4u, count - 4u * q);
          ((device uint2*)slots)[first.x + q] = as_type<uint2>(full[first.x + q]);
        }
        for (uint q = 0; q < here.z; ++q) {
          jobs2[first.z + q] = (tid << 8u) | min(4u, kept - 4u * q);
          ((device uint2*)slots2)[first.z + q] = as_type<uint2>(left[first.z + q]);
        }
        for (uint q = 0; q < wide; ++q)
          ((device uint2*)tiles32)[(first.w & 65535u) + q] = uint2(tid | ((first.x + 8u * q) << 8u), (first.y + 32u * q) | (min(32u, count - 32u * q) << 16u));
        if (slim != 0u) ((device uint2*)tiles16)[first.w >> 16u] = uint2(tid | ((first.x + 8u * whole) << 8u), (first.y + 32u * whole) | (min(16u, over) << 16u));
        """
    private static let routeKernel = MLXFast.metalKernel(
        name: "qwen4_accel_front_route", inputNames: ["ids"],
        outputNames: ["jobs", "slots", "job_count", "jobs2", "slots2", "count2", "tiles32", "tiles16", "tile_count", "place"],
        source: routeSource, header: "using namespace metal;\n", ensureRowContiguous: true)

    // Verify the reduction on whole numbers with low-order bits spread across
    // the group. Inspect both matrix layouts before forming vector loads.
    private static func vectorWidth(nt: Int, groups: Int = 2) throws -> Int? {
        let probe = MLXFast.metalKernel(
            name: "qwen4_accel_front_layout_n\(nt)", inputNames: ["x", "w", "px", "pw"],
            outputNames: ["places"], source: """
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> X(const_cast<device bfloat*>(x), dextents<int32_t, 2>(2048, MT));
                tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint*>(w), dextents<int32_t, 2>(2048, NT));
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(px), dextents<int32_t, 2>(96, MT));
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(pw), dextents<int32_t, 2>(96, NT));
                constexpr auto a = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
                constexpr auto b = matmul2d_descriptor(MT, NT, 96, false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<a, execution_simdgroups<SG>> op;
                matmul2d<b, execution_simdgroups<SG>> cap;
                auto u = X.template slice<64, MT>(0, 0); auto v = Y.template slice<64, NT>(0, 0);
                auto p = P.template slice<96, MT>(0, 0); auto q = Z.template slice<96, NT>(0, 0);
                auto y = op.template get_destination_cooperative_tensor<decltype(u), decltype(v), float>();
                auto z = cap.template get_destination_cooperative_tensor<decltype(p), decltype(q), float>();
                op.run(u, v, y); cap.run(p, q, z);
                constexpr uint C = uint(MT * NT) / uint(32 * SG);
                for (uint16_t i = 0; i < C; ++i) {
                  uint index = 0xffffffffu;
                  if (uint(y.get_capacity()) == C && uint(z.get_capacity()) == C && y.is_valid_element(i) && z.is_valid_element(i)) {
                    const auto dest = y.get_multidimensional_index(i), other = z.get_multidimensional_index(i);
                    const uint n = uint(dest[0]), m = uint(dest[1]);
                    if (n < uint(NT) && m < uint(MT) && uint(other[0]) == n && uint(other[1]) == m) {
                      int dot = 0;
                      for (uint j = 0; j < 64u; ++j) {
                        const uint word = w[n * 256u + (j >> 3u)];
                        dot += int(float(x[m * 2048u + j])) * int((word >> (4u * (j & 7u))) & 15u);
                      }
                      if (float(y[i]) == float(dot) && float(z[i]) == 96.0f) index = m * uint(NT) + n;
                    }
                  }
                  places[thread_position_in_grid.x * C + i] = index;
                }
                """, header: header, ensureRowContiguous: true)
        var x = [Float](repeating: 0, count: 32 * 2048)
        var words = [UInt32](repeating: 0, count: nt * 256)
        for i in 0 ..< nt {
            for j in 0 ..< 64 {
                if i < 32 {
                    let sign: Float = (j + i) % 3 == 0 ? -1 : 1
                    x[i * 2048 + j] = sign * (i == j ? 1_040_384 : Float(1 + (j * 7 + i * 19) % 31))
                }
                let code = i == 0 ? 15 : ((i * 13 + j * 7) & 15)
                words[i * 256 + j / 8] |= UInt32(code) << (4 * (j % 8))
            }
        }
        let onesX = MLXArray.ones([32, 96], dtype: .bfloat16)
        let onesW = MLXArray.ones([nt, 96], dtype: .bfloat16)
        let inputs = [MLXArray(x, [32, 2048]).asType(.bfloat16), MLXArray(words, [nt, 256]), onesX, onesW]
        var width = 4
        for m in [16, 32] {
            let a = probe(inputs, template: [("MT", m), ("NT", nt), ("SG", groups)], grid: (32 * groups, 1, 1), threadGroup: (32 * groups, 1, 1),
                          outputShapes: [[m * nt]], outputDTypes: [.uint32])
            guard a.count == 1 else { return nil }
            try checkedEval(a)
            let map = a[0].asArray(UInt32.self)
            guard map.count == m * nt, Set(map).count == map.count, map.allSatisfy({ $0 < UInt32(m * nt) }) else { return nil }
            func linear(_ count: Int) -> Bool {
                for j in map.indices {
                    let first = map[j - j % count]
                    if first % UInt32(count) != 0 || map[j] != first + UInt32(j % count) { return false }
                }
                return true
            }
            guard linear(2) else { return nil }
            if !linear(4) { width = 2 }
        }
        return width
    }

    static let tileColumns = 32

    /// Shared by the four kernels below.
    static let header = """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;
        // The present kernel's gate: exp in FP32, each result rounded to bf16.
        inline bfloat accel_front_sigmoid(bfloat x) {
          const bfloat e = bfloat(metal::precise::exp(metal::abs(float(x)))); const bfloat y = bfloat(1) / (bfloat(1) + e);
          return (x < bfloat(0)) ? y : bfloat(1) - y;
        }
        // The size of v's leading bit, and v rounded up to bf16 (v >= 0).
        #define LSB(v) (isinf(v) ? INFINITY : as_type<float>((as_type<uint>(v) >> 23) << 23))
        #define UP16(v) as_type<bfloat>(ushort((as_type<uint>(v) + 0xffffu) >> 16))

        """

    static let columnsSource = """
        // Load only: per output row and 64-column group, scale and bias (coef), and what the allowance needs (caps):
        // the norm of s c + b, 8 |s|, the larger of |b| and |b + 8 s|. c = 0 .. 15, the codes as stored.
        const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, e = thread_position_in_grid.z, row = e * 1024u + n;
        uint s1 = 0u, s2 = 0u;
        for (uint i = 0; i < 8u; ++i) {
          const uint v = w_r[row * 256u + g * 8u + i];
          const uint4 a = (uint4(v) >> uint4(0, 4, 8, 12)) & 15u, b = (uint4(v) >> uint4(16, 20, 24, 28)) & 15u;
          s1 += a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
          const uint4 q = a * a + b * b; s2 += q.x + q.y + q.z + q.w;
        }
        const bfloat s0 = s_r[row * 32u + g], b0 = b_r[row * 32u + g];
        const float s = float(s0), b = float(b0), shifted = fma(s, 8.0f, b);
        const float own = s * s * float(s2), cross = 2.0f * s * b * float(s1), flat = 64.0f * b * b;
        const float whole = max(own + cross + flat, 0.0f) + 0x1p-20f * (own + abs(cross) + flat);
        const uint at = ((e * 32u + (n >> 5u)) * 32u + g) * 64u + (n & 31u);
        coef[at] = as_type<ushort>(s0); coef[at + 32u] = as_type<ushort>(b0);
        const float grow = 1.0f + 0x1p-20f;
        const float norm = sqrt(whole) * grow, codes = 8.0f * abs(s), level = max(abs(b), abs(shifted) * grow);
        caps[row * 96u + g] = UP16(norm); caps[row * 96u + 32u + g] = UP16(codes); caps[row * 96u + 64u + g] = UP16(level);
        """
    private static func columns(_ a: [MLXArray]) -> [MLXArray] {
        MLXFast.metalKernel(
            name: "qwen4_accel_front_columns", inputNames: ["w_r", "s_r", "b_r"], outputNames: ["coef", "caps"],
            source: columnsSource, header: header, ensureRowContiguous: true
        )(a, grid: (32, 1024, 256), threadGroup: (32, 1, 1), outputShapes: [[256 * 32 * 32 * 64], [256 * 1024 * 96]],
            outputDTypes: [.uint16, .bfloat16])
    }

    static let rowsSource = """
        // One token per threadgroup, 16 columns per lane: a lane holds what one lane of the present kernel adds in one of its four steps.
        // Written once per routed slot of this token that sits on a tile, at the slot's place in expert order.
        const uint m = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup, step = simdgroup_index_in_threadgroup;
        const uint col = step * 512u + lane * 16u, g = step * 8u + (lane >> 2u);
        float4 v[4], r[4];
        float gm = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 4u; ++h) {
          v[h] = float4(((const device bfloat4*)(x + m * 2048u + col))[h]);
          const float4 a = abs(v[h]); gm = max(gm, max(max(a.x, a.y), max(a.z, a.w)));
        }
        gm = max(gm, simd_shuffle_xor(gm, 1)); gm = max(gm, simd_shuffle_xor(gm, 2));
        const int ex = int(as_type<uint>(gm) >> 23) - 127;
        const bool usable = gm == 0.0f || (ex > -40 && ex < 60), some = usable && gm != 0.0f;
        // The present kernel's own rounding, in units of 2^-24. Sums of x c, c <= 15, are exact as long as they fit 24 bits above the lowest
        // bit in use. It adds four products, then the fours: only the sums that may not fit are counted, by norm (pre) and by sum of x (walk).
        #define FITS(mass, low) ((mass) == 0.0f || ((mass) * 16.5f < LSB(low) * 131072.0f && (low) > 0x1p-100f))
        float up = 0.0f, down = 0.0f, pre = 0.0f, walk = 0.0f, part = 0.0f, sq = 0.0f, s = 0.0f, mass = 0.0f, low = INFINITY;
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 4u; ++h) {
          const float4 a = v[h], q = abs(a), l4 = select(q, float4(INFINITY), q == 0.0f);
          const float s2 = a.x + a.y, s3 = s2 + a.z, s4 = s3 + a.w;
          const float n2 = a.x * a.x + a.y * a.y, n3 = n2 + a.z * a.z, n4 = n3 + a.w * a.w;
          const float bm = q.x + q.y + q.z + q.w, bl = min(min(l4.x, l4.y), min(l4.z, l4.w));
          if (!FITS(bm, bl)) { pre += sqrt(n2) + sqrt(n3) + sqrt(n4); walk += abs(s2) + abs(s3) + abs(s4); }
          part += abs(s2) + abs(s3) + abs(s4);
          const float4 p = max(a, 0.0f), n = max(-a, 0.0f);
          up += (p.x + p.y) + (p.z + p.w); down += (n.x + n.y) + (n.z + n.w);
          sq += n4; mass += bm; low = min(low, bl); s += s4;   // s: the present kernel's 16-column sum, in its order
          if (h > 0u) part += abs(s);
          if (h > 0u && !FITS(mass, low)) { pre += sqrt(sq); walk += abs(s); }
        }
        // Per term of a lane: its product with the scale and the addition of the bias part (2), the steps it is carried through, one level of the
        // closing tree. The other four levels add sums of whole groups and are counted by the product, from the sums it finds.
        float ao = fma(sqrt(sq), float(4u - max(step, 1u) + 3u), pre); ao *= ao;
        float along = abs(s), total = s;
        #define RED4(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2);
        #define LOW4(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2));
        RED4(up) RED4(down) RED4(ao) RED4(total) RED4(along) RED4(walk) RED4(part) RED4(mass) LOW4(low)
        // Choose a binary grid with at most 2^20 units of absolute mass, or with SIDES of positive and of negative mass each: c >= 0, so
        // every partial sum of x c lies in [-15 down, 15 up]. Both together stay below 2^21, so sum(rounded * (c - 8)) <= 2^24 is exact too.
          // Check the rounded mass itself, with room for 64 half-unit errors.
          // 15 * (2^20 + 64) < 2^24, so even the unsigned code dot and
          // every partial sum are exact in FP32, in any reduction order.
          // Scaling a BF16 number by a power of two keeps its significand.
          // If rounding it to an integer changes it, its magnitude was below
          // 128 and the result also fits in BF16.
        const int e = int(as_type<uint>(SIDES ? max(up, down) * (1.0f + 0x1p-13f) : mass) >> 23) - 127;
        const bool active = some && e > -60 && e < 80;
        const float unit = active ? as_type<float>(uint(e - 19 + 127) << 23) : 1.0f;
        const float mult = active ? as_type<float>(uint(19 - e + 127) << 23) : 0.0f;
        float center = 0.0f, rmass = 0.0f, units = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 4u; ++h) {
          const float4 val = active ? rint(v[h] * mult) : float4(0.0f);
          const float4 q = abs(val);
          units += (q.x + q.y) + (q.z + q.w);
          r[h] = val * unit;
          const float4 tail = abs(v[h] - r[h]);
          center += (r[h].x + r[h].y) + (r[h].z + r[h].w);
          rmass += (tail.x + tail.y) + (tail.z + tail.w);
        }
        RED4(center) RED4(rmass) RED4(units)
        const bool exact = mass == 0.0f || (mass * 1.01f < LSB(low) * 131072.0f && low > 0x1p-100f);   // then every sum of x above is exact
        const float grow = 1.0f + 0x1p-10f;
        const float weight = usable ? sqrt(ao) * grow : INFINITY;
        // The centered residual costs at most 8 |s| times the sum of
        // absolute discarded tails. Store its factor in units of 2^-24.
        // The flat term retains the reference summation and bias allowance.
        const float left = (rmass + 0x1p-74f) * 0x1p24f * grow;
        const float flat = usable ? (3.0f * abs(total) + 2.0f * along + walk + 2.0f * rmass + 0x1p-10f * mass + (exact ? 0.0f : 2.0f * part + 6.0f * along + 36.0f * rmass)) * grow : INFINITY;
        const bool safe = usable && (!some || active) && units <= (SIDES ? 2097152.0f : 1048640.0f);
        const float2 row = float2(safe ? total : NAN, -8.0f * center);
        for (uint k = 0; k < 8u; ++k) {
          const uint pl = place[m * 8u + k];
          if ((pl >> 31) == 0u) continue;
          const uint q = pl & 0xffffu;
          _Pragma("clang loop unroll(full)")
          for (uint h = 0; h < 4u; ++h) {
            ((device bfloat4*)(rounded + q * 2048u + col))[h] = bfloat4(r[h]);
          }
          if ((lane & 3u) == 0u) {
            ((device float2*)grp)[q * 32u + g] = row;
            lim[q * 96u + g] = UP16(usable ? weight : 0.0f); lim[q * 96u + 32u + g] = UP16(usable ? left : 0.0f); lim[q * 96u + 64u + g] = UP16(usable ? flat : 0.0f);
          }
        }
        """
    /// `rowsSource` with x as it is and the allowance counted as in the tail (`Qwen4ExpAccelTail.countedSource`): what the lanes' sums of 16 products and
    /// the matrix units' of 64 can lose, of |s|; the norm of x, times that of s c + b, for each rounding a lane's part of a step goes through: its
    /// product with s and the addition of the bias part (one fused step in form 2), the steps it is carried through, one level of the closing tree; and of
    /// |b| the lanes' sums (not in form 2), those and the group's where the product with b (8 bits) can round, and what adding them up loses. All in 2^-24.
    static let countedRowsSource = """
        const uint m = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup, step = simdgroup_index_in_threadgroup;
        const uint col = step * 512u + lane * 16u, g = step * 8u + (lane >> 2u);
        bfloat4 v[4]; ushort4 key[4];
        float gm = 0.0f, plus = 0.0f, minus = 0.0f, sq = 0.0f, s = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 4u; ++h) {
          v[h] = ((const device bfloat4*)(x + m * 2048u + col))[h];
          const float4 a = float4(v[h]), q = abs(a), p = max(a, 0.0f), n = max(-a, 0.0f);
          gm = max(gm, max(max(q.x, q.y), max(q.z, q.w)));
          plus += (p.x + p.y) + (p.z + p.w); minus += (n.x + n.y) + (n.z + n.w);
          sq += dot(a, a); s += ((a.x + a.y) + a.z) + a.w;   // s: the present kernel's 16-column sum, in its order
          const ushort4 bits = as_type<ushort4>(v[h]) & ushort4(0x7fff);
          key[h] = select((bits >> ushort4(7)) + ctz(bits | ushort4(0x80)), ushort4(0x7000), bits == ushort4(0));
        }
        gm = quad_max(gm);
        const bool usable = gm == 0.0f || (gm > 0x1p-40f && gm < 0x1p60f);
        const float grow = 1.0f + 0x1p-10f;
        const uint el = as_type<uint>(max(plus, minus) * (15.0f * grow)) >> 23u, eg = as_type<uint>(max(quad_sum(plus), quad_sum(minus)) * (15.0f * grow)) >> 23u;
        ushort4 cl = ushort4(0), cg = ushort4(0);
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 4u; ++h) {
          cl += select(ushort4(0), ushort4(1), key[h] + ushort4(16) < ushort4(el)) + select(ushort4(0), ushort4(1), key[h] + ushort4(17) < ushort4(el));
          cg += select(ushort4(0), ushort4(1), key[h] + ushort4(16) < ushort4(eg)) + select(ushort4(0), ushort4(1), key[h] + ushort4(17) < ushort4(eg));
        }
        const uint nl = uint(cl.x + cl.y + cl.z + cl.w), ng = uint(cg.x + cg.y + cg.z + cg.w);
        const float lose = (quad_sum(nl == 0u ? 0.0f : float(nl) * as_type<float>(el << 23u)) + quad_sum(ng == 0u ? 0.0f : float(ng) * as_type<float>(eg << 23u)) + 0x1p-46f) * 0.125f * grow;
        const float weight = sqrt(quad_sum(sq)) * float((COUNTED == 2 ? 6u : 7u) - max(step, 1u)) * grow;
        const float o1 = quad_shuffle_xor(s, 1), s1 = s + o1, t1 = s1 - s, lost1 = abs((s - (s1 - t1)) + (o1 - t1));
        const float o2 = quad_shuffle_xor(s1, 2), total = s1 + o2, t2 = total - s1, lost2 = abs((s1 - (total - t2)) + (o2 - t2));
        const float flat = (quad_sum((COUNTED == 2 ? 0.0f : abs(s)) + ((as_type<uint>(s) & 255u) != 0u ? abs(s) : 0.0f)) + ((as_type<uint>(total) & 255u) != 0u ? abs(total) : 0.0f)
          + (quad_sum(lost1) + lost2) * 0x1p24f + 0x1p-10f * quad_sum(plus + minus)) * grow;
        const float2 row = float2(usable ? total : NAN, 0.0f);
        for (uint k = 0; k < 8u; ++k) {
          const uint pl = place[m * 8u + k];
          if ((pl >> 31) == 0u) continue;
          const uint q = pl & 0xffffu;
          _Pragma("clang loop unroll(full)")
          for (uint h = 0; h < 4u; ++h) ((device bfloat4*)(rounded + q * 2048u + col))[h] = v[h];
          if ((lane & 3u) == 0u) {
            ((device float2*)grp)[q * 32u + g] = row;
            lim[q * 96u + g] = UP16(usable ? weight : 0.0f); lim[q * 96u + 32u + g] = UP16(usable ? lose : 0.0f); lim[q * 96u + 64u + g] = UP16(usable ? flat : 0.0f);
          }
        }
        """
    private static let rowsKernel = MLXFast.metalKernel(
        name: "qwen4_accel_front_rows", inputNames: ["x", "place"], outputNames: ["rounded", "grp", "lim"],
        source: rowsSource, header: header + "\n#define SIDES \(sides)\n", ensureRowContiguous: true)

    static let tileSource = """
        const uint tile = threadgroup_position_in_grid.x, n0 = threadgroup_position_in_grid.y * uint(NT);
        if (tile >= tile_count[MT == 32 ? 0 : 1]) return;
        const uint e = tiles[2u * tile] & 255u, q0 = tiles[2u * tile + 1u] & 0xffffu, own = tiles[2u * tile + 1u] >> 16;
        \(tileMath)
        """

    // Both tile geometries have the same group order, error bound and mask format.
    private static let tileMath = tileText(
        reopen: "if (uint(to[1]) < own) mask[(q0 + uint(to[1])) * uint(1024 / VEC) + (n0 + uint(to[0])) / uint(VEC)] = uchar((1u << VEC) - 1u);",
        settle: """
            uint bits = 0;
            _Pragma("clang loop unroll(full)")
            for (uint16_t j = 0; j < VEC; ++j) {
              // Low nibble means unresolved. High nibble means just two
              // adjacent possibilities for this input. Negative BF16 numbers
              // are ordered by decreasing bit pattern within the sign.
              const ushort u = as_type<ushort>(a[j]), v = as_type<ushort>(b[j]);
              const bool next = uint(v) == (u >= 32768u ? uint(u) - 1u : uint(u) + 1u)
                  && isfinite(d[j]) && isfinite(a[j]) && isfinite(b[j]) && abs(tot[c][j]) > 0x1p-60f;
              bits |= same[j] ? 0u : ((next ? 17u : 1u) << j);
            }
            mask[q * uint(1024 / VEC) + n / uint(VEC)] = uchar(bits);
          """)

    /// `reopen`: a value (row to[1], column to[0]) whose place in the product is not the expected one. `settle`: what follows a word's bounds.
    /// `counted`: the row factors are `countedRowsSource`'s.
    private static func tileText(reopen: String, settle: String, counted: Bool = false) -> String { """
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rounded) + q0 * uint(K), dextents<int32_t, 2>(K, MT));
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint*>(w_r + (e * 1024u + n0) * 256u), dextents<int32_t, 2>(K, NT));
        constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<SG>> op;
        auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
        auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
        constexpr uint C = uint(MT * NT) / uint(32 * SG);
        #define HOLDS(T, i) (uint(i) < uint(T.get_capacity()) && T.is_valid_element(uint16_t(i)))
        #define PLACED(T, i, m, n) (HOLDS(T, i) && uint(T.get_multidimensional_index(uint16_t(i))[0]) == uint(n) && uint(T.get_multidimensional_index(uint16_t(i))[1]) == uint(m))
        #define REOPEN(i) { const auto to = il.get_multidimensional_index(uint16_t(i)); \(reopen) }
        using Real = vec<float, VEC>;
        using Word = vec<bfloat, VEC>;
        using Flags = vec<bool, VEC>;
        Real tot[C / VEC], run[C / VEC]; ushort mi[C / VEC], ni[C / VEC]; bool fits[C / VEC];
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / VEC; ++c) {
          const auto at = il.get_multidimensional_index(uint16_t(VEC * c)); tot[c] = 0; run[c] = 0; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]);
          bool ok = (ni[c] & uint(VEC - 1)) == 0u;
          _Pragma("clang loop unroll(full)")
          for (uint16_t j = 0; j < VEC; ++j) ok = ok && PLACED(il, VEC * c + j, mi[c], ni[c] + j);
          fits[c] = ok;
        }
        _Pragma("clang loop unroll(disable)")
        for (int g = 0; g < K / 64; ++g) {
          auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
          op.run(ls, ys, il);
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / VEC; ++c) {
            const uint n = n0 + ni[c], at = ((e * 32u + (n >> 5u)) * 32u + uint(g)) * 64u + (n & 31u);
            const Real sv = Real(*(const device Word*)(coef + at)), bv = Real(*(const device Word*)(coef + at + 32u));
            const float2 gx = ((const device float2*)grp)[(q0 + mi[c]) * 32u + uint(g)];
            // s sum(rounded * (c - 8)) + (b + 8 s) sum(x). Counted: s sum(x c) + b sum(x).
            Real dot;
            _Pragma("clang loop unroll(full)")
            for (uint16_t j = 0; j < VEC; ++j) dot[j] = il[VEC * c + j];
            \(counted ? """
              // |t|: its own rounding and three levels of the closing tree, over sums of whole groups; the last level is |tot|, added below.
              const Real t = fma(dot, sv, gx.x * bv);
              tot[c] += t;
              run[c] += fma(abs(t), 4.0f, abs(tot[c]));
              """ : """
              const Real dg = dot + gx.y;
              const Real t = fma(dg, sv, gx.x * fma(sv, 8.0f, bv));
              tot[c] += t;
              run[c] += fma(abs(t), 6.0f, abs(tot[c]));
              """)
          }
        }
        // The rest of the allowance: sum over the groups of row factor * column factor, all non-negative and rounded up; the 2^-6 covers its own rounding.
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + q0 * 96u, dextents<int32_t, 2>(96, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(caps) + (e * 1024u + n0) * 96u, dextents<int32_t, 2>(96, NT));
        constexpr auto small = matmul2d_descriptor(MT, NT, 96, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroups<SG>> bop;
        auto ps = P.template slice<96, MT>(0, 0); auto zs = Z.template slice<96, NT>(0, 0);
        auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
        bop.run(ps, zs, ib);
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / VEC; ++c) {
          bool ok = fits[c];
          _Pragma("clang loop unroll(full)")
          for (uint16_t j = 0; j < VEC; ++j) ok = ok && PLACED(ib, VEC * c + j, mi[c], ni[c] + j);
          if (!ok) {
            for (uint16_t j = 0; j < VEC; ++j) if (HOLDS(il, VEC * c + j)) REOPEN(VEC * c + j)
            continue;
          }
          if (uint(mi[c]) >= own) continue;
          const uint q = q0 + mi[c], n = n0 + ni[c];
          Real allowance;
          _Pragma("clang loop unroll(full)")
          for (uint16_t j = 0; j < VEC; ++j) allowance[j] = ib[VEC * c + j];
          const Real d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + allowance);
          const Word a = Word(tot[c] - d), b = Word(tot[c] + d);
          *(device Word*)(y1 + q * 1024u + n) = a;
          const Flags same = a == b && isfinite(d) && isfinite(a) && abs(tot[c]) > 0x1p-60f;
          \(settle)
        }
        for (uint i = C; i < uint(il.get_capacity()); ++i) if (HOLDS(il, i)) REOPEN(i)
        """ }
    private static let tileKernel = MLXFast.metalKernel(
        name: "qwen4_accel_front_tile", inputNames: ["rounded", "grp", "lim", "w_r", "coef", "caps", "tiles", "tile_count"],
        outputNames: ["y1", "mask"], source: tileSource, header: header, ensureRowContiguous: true)

    static let finishSource = """
        // One routed slot, 32 of its 512 outputs. A packet's slot is copied. A tile's slot has its marked gate and up values computed again in the
        // present kernel's order (four products, the fours, the steps, 32 lanes), then the gate applied.
        const uint slot = thread_position_in_grid.z, block = thread_position_in_grid.y, lane = thread_index_in_simdgroup;
        const uint pl = place[slot], out = slot * 512u + block * 32u + lane;
        if ((pl >> 31) == 0u) { y[out] = yr[out]; return; }
        const uint q = pl & 0xffffu, first = ((pl >> 16) & 255u) * 1024u + block * 32u;
        const bool small = ((pl >> 30) & 1u) != 0u;
        const device bfloat* y1 = small ? y16 : y32;
        const device uint8_t* mk = small ? m16 : m32;
        \(finishMath)
        """

    private static let finishMath = """
        const uint at = q * 1024u + block * 32u + lane;
        bfloat val[2] = {y1[at], y1[at + 512u]};
        // One uncertain operand and two representable outcomes. Evaluate
        // both using the actual rounded sigmoid and multiplies below. This
        // needs no monotonicity assumption on SiLU. Neither a wider interval
        // nor two unresolved factors can take this shortcut.
        const uint code0 = uint(mk[at / uint(VEC)]) >> (lane % uint(VEC));
        const uint code1 = uint(mk[(at + 512u) / uint(VEC)]) >> (lane % uint(VEC));
        const uint change = ((code0 & 1u) | ((code1 & 1u) << 1));
        const uint bit = 1u << lane;
        bool skip = false;
        if ((change == 1u && (code0 & 16u) != 0u) || (change == 2u && (code1 & 16u) != 0u)) {
          ushort g = as_type<ushort>(val[0]), u = as_type<ushort>(val[1]);
          const bfloat g1 = as_type<bfloat>(ushort(g >= 32768u ? g - 1u : g + 1u));
          const bfloat u1 = as_type<bfloat>(ushort(u >= 32768u ? u - 1u : u + 1u));
          const bfloat base = val[0] * accel_front_sigmoid(val[0]);
          const bfloat next = change == 1u ? g1 * accel_front_sigmoid(g1) : base;
          const bfloat lo = base * val[1];
          const bfloat hi = next * (change == 2u ? u1 : val[1]);
          skip = isfinite(lo) && as_type<ushort>(lo) == as_type<ushort>(hi);
        }
        const uint open[2] = {
          simd_or((change & 1u) != 0u && !skip ? bit : 0u),
          simd_or((change & 2u) != 0u && !skip ? bit : 0u)
        };
        if ((open[0] | open[1]) != 0u) {
          const uint token = slot >> 3u;
          bfloat4 xv[16]; float sum[4];
          _Pragma("clang loop unroll(full)")
          for (uint k = 0; k < 4u; ++k) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 4u; ++h) xv[k * 4u + h] = ((const device bfloat4*)(xs + token * 2048u + k * 512u + lane * 16u))[h];
            sum[k] = sums[token * 128u + k * 32u + lane];
          }
          for (uint h = 0; h < 2u; ++h) {
            uint bits = open[h];
            while (bits != 0u) {
              const uint i = ctz(bits); bits &= bits - 1u;
              const uint n = first + h * 512u + i;
              float acc = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (uint k = 0; k < 4u; ++k) {
                const uint2 pw = *(const device uint2*)(w_r + n * 256u + k * 64u + lane * 2u);
                float fours = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < 2u; ++j) {
                  // Each nibble shifted by 0, 4, 8 or 12 has four
                  // significant bits, and 15 << 12 fits in finite half.
                  const ushort2 pair=as_type<ushort2>(pw[j]);
                  const ushort4 lo=ushort4(pair.x)&ushort4(15,240,3840,61440), hi=ushort4(pair.y)&ushort4(15,240,3840,61440);
                  const float4 c0 = float4(half4(lo)), c1 = float4(half4(hi)), x0 = float4(xv[k * 4u + j * 2u]), x1 = float4(xv[k * 4u + j * 2u + 1u]);
                  fours += (x0.x * c0.x + x0.y * c0.y + x0.z * c0.z + x0.w * c0.w);
                  fours += (x1.x * c1.x + x1.y * c1.y + x1.z * c1.z + x1.w * c1.w);
                }
                const float sc = float(s_r[n * 32u + k * 8u + (lane >> 2u)]), bi = float(b_r[n * 32u + k * 8u + (lane >> 2u)]);
                acc += sc * fours + sum[k] * bi;
              }
              acc += simd_shuffle_xor(acc, 1); acc += simd_shuffle_xor(acc, 2); acc += simd_shuffle_xor(acc, 4);
              acc += simd_shuffle_xor(acc, 8); acc += simd_shuffle_xor(acc, 16);
              if (lane == i) val[h] = bfloat(acc);
            }
          }
        }
        const bfloat a = val[0], b = val[1];
        const bfloat sv = accel_front_sigmoid(a);
        const bfloat v = a * sv;
        y[out] = v * b;
        """
    private static let finishKernel = MLXFast.metalKernel(
        name: "qwen4_accel_front_finish",
        inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "place", "yr", "y16", "m16", "y32", "m32"], outputNames: ["y"],
        source: finishSource, header: header, ensureRowContiguous: true)

    private static let unifiedTileHeader = header + "\n" + """
        template<int VEC, int MT, int NT, int K, int SG>
        inline void front_tile_body(
            const device bfloat* rounded, const device float2* grp, const device bfloat* lim,
            const device uint* w_r, const device ushort* coef, const device bfloat* caps,
            device bfloat* y1, device uint8_t* mask,
            uint e, uint q0, uint own, uint n0) {
          \(tileMath)
        #undef REOPEN
        #undef PLACED
        #undef HOLDS
        }
        """

    private static let unifiedTileKernel = MLXFast.metalKernel(
        name: "qwen4_accel_front_tile_unified_nt64",
        inputNames: ["rounded", "grp", "lim", "w_r", "coef", "caps", "tiles32", "tiles16", "tile_count"],
        outputNames: ["y1", "mask"],
        source: """
            const uint n32 = tile_count[0], n16 = tile_count[1], tile = threadgroup_position_in_grid.x, n0 = threadgroup_position_in_grid.y * uint(NT);
            if (tile >= n32 + n16) return;
            if (tile < n32) {
              const uint e = tiles32[2u * tile] & 255u, q0 = tiles32[2u * tile + 1u] & 0xffffu, own = tiles32[2u * tile + 1u] >> 16;
              front_tile_body<VEC, 32, NT, K, SG>(rounded, (const device float2*)grp, lim, w_r, coef, caps, y1, mask, e, q0, own, n0);
            } else {
              const uint t = tile - n32;
              const uint e = tiles16[2u * t] & 255u, q0 = tiles16[2u * t + 1u] & 0xffffu, own = tiles16[2u * t + 1u] >> 16;
              front_tile_body<VEC, 16, NT, K, SG>(rounded, (const device float2*)grp, lim, w_r, coef, caps, y1, mask, e, q0, own, n0);
            }
            """,
        header: unifiedTileHeader, ensureRowContiguous: true)

    private static let unifiedFinishKernel = MLXFast.metalKernel(
        name: "qwen4_accel_front_finish_unified",
        inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "place", "yr", "y1", "mk"], outputNames: ["y"],
        source: """
            const uint slot = threadgroup_position_in_grid.y;
            const uint block = threadgroup_position_in_grid.z * 4u + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint pl = place[slot], out = slot * 512u + block * 32u + lane;
            if ((pl >> 31) == 0u) { y[out] = yr[out]; return; }
            const uint q = pl & 0xffffu, first = ((pl >> 16) & 255u) * 1024u + block * 32u;
            \(finishMath)
            """,
        header: header, ensureRowContiguous: true)

    // MARK: Tiles that close

    /// A tile's threadgroup notes the values its bounds leave open in 128 bits of its own memory and forms them again in the present kernel's
    /// order before it ends, so that the last launch only applies the gate. It was the last launch that formed them: one SIMD group for 32
    /// outputs of a slot, which waits for its longest list.
    struct Closing {
        let prep, tile, finish: Launch
        /// `finish` and the tail's rows pass in one (`Qwen4ExpAccelTail.joinedRows`): a launch and a barrier less.
        var joined: Launch?
    }

    /// `DARKBLOOM_QWEN4_FRONT_TILE_CLOSES`: the widths whose tiles of 64 columns close their own values ("104,128", the default; "0": none).
    static let closingWidths = Set((Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_FRONT_TILE_CLOSES"] ?? "104,128").split(separator: ",")
        .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }).intersection(widths)

    /// What the closing tiles' allowance counts, as `Qwen4ExpAccelTail.count`: 0 the grid; 1 and 2 `countedRowsSource`, which rests on what
    /// `Qwen4ExpAccelTail.Counted` and `checkNearest` measure at load. `DARKBLOOM_QWEN4_FRONT_COUNTED`: the highest one to try, 2.
    static let count = Qwen4ExpAccelTail.highest("DARKBLOOM_QWEN4_FRONT_COUNTED") {
        Qwen4ExpAccelTail.Counted.held && Qwen4ExpAccelQ8.checkNearest(32, 64, 64, 4, nibbles: true) && countedRowsHold(1) && countedRowsHold(2)
    }

    /// Load only. The row factors on made inputs: none below what all 64 values of its group ask for, and what the sums can lose as the tail's rows pass,
    /// which `Counted` tests against the sums themselves, counts it.
    private static func countedRowsHold(_ count: Int) -> Bool {
        let m = 16, x = Qwen4ExpAccelTail.Counted.hardRows(4 * m)
        return (try? withError { fault -> Bool in
            let out = closingKernels[count].0(
                [x.reshaped([m, 2048]), MLXArray((0 ..< UInt32(8 * m)).map { $0 % 8 == 0 ? $0 / 8 | 1 << 31 : 0 })], grid: (128 * m, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[m, 2048], [m, 32, 2], [m, 96], [m]], outputDTypes: [.bfloat16, .float32, .bfloat16, .uint32])
            let tail = Qwen4ExpAccelTail.Counted.rows(x, 4 * m, count)
            guard out.count == 4, tail.count == 3 else { return false }
            let floats = [x.asType(.float32), out[1], out[2].asType(.float32), tail[1]]
            try checkedEval(floats)
            try fault.check()
            let v = floats.map { $0.asArray(Float.self) }
            for g in 0 ..< 32 * m {
                let a = v[0][g * 64 ..< g * 64 + 64].map(Double.init), total = v[1][g * 2], at = g / 32 * 96 + g % 32
                func no(_ test: String, _ have: Float, _ want: Double) -> Bool { Qwen4ExpAccelTail.Counted.no("the front's \(test) \(count)", g, have, want) }
                guard total.isNaN == v[3][g * 4 + 1].isNaN else { return no("range", total, 0) }
                if total.isNaN { continue }
                let norm = a.reduce(0, { $0 + $1 * $1 }).squareRoot() * Double(8 - count - max(g % 32 / 8, 1)), sum = a.reduce(0, +), size = a.reduce(0, { $0 + abs($1) })
                var bias = 0.0
                for lane in 0 ..< 4 {
                    var s: Float = 0
                    for c in stride(from: g * 64 + lane * 16, to: g * 64 + lane * 16 + 16, by: 4) { s += ((v[0][c] + v[0][c + 1]) + v[0][c + 2]) + v[0][c + 3] }
                    let size = Double(abs(s))
                    bias += (count == 1 ? size : 0) + (s.bitPattern & 255 != 0 ? size : 0)
                }
                guard Double(v[2][at]) >= norm - 0x1p-100 else { return no("norm", v[2][at], norm) }
                guard v[2][at + 32] * 16 >= v[3][g * 4] * 0.996 else { return no("sums' loss", v[2][at + 32] * 16, Double(v[3][g * 4])) }
                guard Double(v[2][at + 64]) >= bias - 0x1p-100 else { return no("bias", v[2][at + 64], bias) }
                guard abs(Double(total) - sum) <= 0x1p-18 * size + 0x1p-100 else { return no("sum", total, sum) }
            }
            return true
        }) ?? false
    }

    /// `plan` with tiles that close; nil unless it serves joined tiles of 64 columns.
    static func closing(_ plan: Plan, count: Int) -> Plan? {
        let (rowsWithTokensKernel, closingTileKernel) = closingKernels[count]
        guard closingWidths.contains(plan.rows), plan.unified, let tiles = plan.joined64, let vec = plan.tables.columnsPerLane64
        else { return nil }
        let w = plan.rows, s = 8 * w
        var next = plan
        next.closing = Closing(
            prep: rowsWithTokensKernel.prepare(
                grid: (128 * w, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[s + 32, 2048], [s + 32, 32, 2], [s + 32, 96], [s + 32]],
                outputDTypes: [.bfloat16, .float32, .bfloat16, .uint32]),
            tile: closingTileKernel.prepare(
                template: [("K", 2048), ("NT", 64), ("SG", 4), ("VEC", vec)],
                grid: (128 * tiles, 1024 / 64, 1), threadGroup: (128, 1, 1), outputShapes: [[s, 1024]], outputDTypes: [.bfloat16]),
            finish: closedFinishKernel.prepare(
                grid: (128, s, 4), threadGroup: (128, 1, 1), outputShapes: [[s, 512]], outputDTypes: [.bfloat16]))
        return next
    }

    private static let closingKernels = (0 ... 2).map { count in (MLXFast.metalKernel(
        name: "qwen4_accel_front_rows_tokens" + Qwen4ExpAccelTail.names[count], inputNames: ["x", "place"], outputNames: ["rounded", "grp", "lim", "token"],
        source: (count > 0 ? countedRowsSource : rowsSource) + "\n" + """
            // The token of each of its slots on a tile.
            if (step == 0u && lane < 8u) { const uint pl = place[m * 8u + lane]; if ((pl >> 31) != 0u) token[pl & 0xffffu] = m; }
            """,
        header: header + "\n#define SIDES \(sides)\n#define COUNTED \(count)\n", ensureRowContiguous: true), closingTile(count)) }

    private static func closingTileHeader(_ count: Int) -> String { header + "\n#define COUNTED \(count)\n" + """
        // open: two words for each row, a bit a column; behind them the count of the rows taken.
        template<int VEC, int MT, int NT, int K, int SG>
        inline void front_tile_bounds(
            const device bfloat* rounded, const device float2* grp, const device bfloat* lim,
            const device uint* w_r, const device ushort* coef, const device bfloat* caps, device bfloat* y1,
            uint e, uint q0, uint own, uint n0, threadgroup atomic_uint* open) {
          \(tileText(
            reopen: "if (uint(to[1]) < own) atomic_fetch_or_explicit(&open[2u * uint(to[1]) + (uint(to[0]) >> 5u)], ((1u << VEC) - 1u) << (uint(to[0]) & 31u & ~uint(VEC - 1)), memory_order_relaxed);",
            settle: """
                uint bits = 0;
                _Pragma("clang loop unroll(full)")
                for (uint16_t j = 0; j < VEC; ++j) bits |= same[j] ? 0u : (1u << j);
                if (bits != 0u) atomic_fetch_or_explicit(&open[2u * uint(mi[c]) + (uint(ni[c]) >> 5u)], bits << (uint(ni[c]) & 31u), memory_order_relaxed);
              """, counted: count > 0))
        #undef REOPEN
        #undef PLACED
        #undef HOLDS
        }
        // The open values in the present kernel's order: four products, the fours, the steps, 32 lanes. A SIMD group takes a row at a time.
        inline void front_tile_close(
            const device bfloat* xs, const device float* sums, const device uint* w_r, const device bfloat* s_r, const device bfloat* b_r,
            const device uint* token, device bfloat* y1, uint e, uint q0, uint own, uint n0, threadgroup atomic_uint* open, uint lane) {
          while (true) {
            const uint m = simd_broadcast(lane == 0u ? atomic_fetch_add_explicit(&open[64], 1u, memory_order_relaxed) : 0u, 0);
            if (m >= own) break;
            const uint2 marked = uint2(atomic_load_explicit(&open[2u * m], memory_order_relaxed), atomic_load_explicit(&open[2u * m + 1u], memory_order_relaxed));
            if ((marked.x | marked.y) == 0u) continue;
            const uint t = token[q0 + m];
            bfloat4 xv[16]; float sum[4];
            _Pragma("clang loop unroll(full)")
            for (uint k = 0; k < 4u; ++k) {
              _Pragma("clang loop unroll(full)")
              for (uint h = 0; h < 4u; ++h) xv[k * 4u + h] = ((const device bfloat4*)(xs + t * 2048u + k * 512u + lane * 16u))[h];
              sum[k] = sums[t * 128u + k * 32u + lane];
            }
            for (uint h = 0; h < 2u; ++h) {
              uint bits = marked[h];
              while (bits != 0u) {
                const uint n = n0 + h * 32u + ctz(bits), row = e * 1024u + n; bits &= bits - 1u;
                float acc = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (uint k = 0; k < 4u; ++k) {
                  const uint2 pw = *(const device uint2*)(w_r + row * 256u + k * 64u + lane * 2u);
                  float fours = 0.0f;
                  _Pragma("clang loop unroll(full)")
                  for (uint j = 0; j < 2u; ++j) {
                    const ushort2 pair = as_type<ushort2>(pw[j]);
                    const ushort4 lo = ushort4(pair.x) & ushort4(15, 240, 3840, 61440), hi = ushort4(pair.y) & ushort4(15, 240, 3840, 61440);
                    const float4 c0 = float4(half4(lo)), c1 = float4(half4(hi)), x0 = float4(xv[k * 4u + j * 2u]), x1 = float4(xv[k * 4u + j * 2u + 1u]);
                    fours += (x0.x * c0.x + x0.y * c0.y + x0.z * c0.z + x0.w * c0.w);
                    fours += (x1.x * c1.x + x1.y * c1.y + x1.z * c1.z + x1.w * c1.w);
                  }
                  const float sc = float(s_r[row * 32u + k * 8u + (lane >> 2u)]), bi = float(b_r[row * 32u + k * 8u + (lane >> 2u)]);
        #if COUNTED == 2
                  acc += fma(sc, fours, sum[k] * bi);
        #else
                  acc += sc * fours + sum[k] * bi;
        #endif
                }
                acc += simd_shuffle_xor(acc, 1); acc += simd_shuffle_xor(acc, 2); acc += simd_shuffle_xor(acc, 4);
                acc += simd_shuffle_xor(acc, 8); acc += simd_shuffle_xor(acc, 16);
                if (lane == 0u) y1[(q0 + m) * 1024u + n] = bfloat(acc);
              }
            }
          }
        }
        """ }

    private static func closingTile(_ count: Int) -> MLXFast.MLXFastKernel { MLXFast.metalKernel(
        name: "qwen4_accel_front_tile_closing" + Qwen4ExpAccelTail.names[count],
        inputNames: ["rounded", "grp", "lim", "w_r", "coef", "caps", "tiles32", "tiles16", "tile_count", "xs", "sums", "s_r", "b_r", "token"],
        outputNames: ["y1"],
        source: """
            const uint n32 = tile_count[0], n16 = tile_count[1], tile = threadgroup_position_in_grid.x, n0 = threadgroup_position_in_grid.y * uint(NT);
            if (tile >= n32 + n16) return;
            const uint sid = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            threadgroup atomic_uint open[65];
            if (sid < 2u) atomic_store_explicit(&open[sid * 32u + lane], 0u, memory_order_relaxed);
            else if (sid == 2u && lane == 0u) atomic_store_explicit(&open[64], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool large = tile < n32;
            const uint2 job = large ? uint2(tiles32[2u * tile], tiles32[2u * tile + 1u]) : uint2(tiles16[2u * (tile - n32)], tiles16[2u * (tile - n32) + 1u]);
            const uint e = job.x & 255u, q0 = job.y & 0xffffu, own = job.y >> 16;
            if (large) front_tile_bounds<VEC, 32, NT, K, SG>(rounded, (const device float2*)grp, lim, w_r, coef, caps, y1, e, q0, own, n0, open);
            else front_tile_bounds<VEC, 16, NT, K, SG>(rounded, (const device float2*)grp, lim, w_r, coef, caps, y1, e, q0, own, n0, open);
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);   // y1: an open value is written again, by another thread
            front_tile_close(xs, sums, w_r, s_r, b_r, token, y1, e, q0, own, n0, open, lane);
            """,
        header: closingTileHeader(count), ensureRowContiguous: true) }

    private static let closedFinishKernel = MLXFast.metalKernel(
        name: "qwen4_accel_front_finish_closed", inputNames: ["place", "yr", "y1"], outputNames: ["y"],
        source: """
            const uint slot = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
            const uint col = (threadgroup_position_in_grid.z * 4u + simdgroup_index_in_threadgroup) * 32u + lane;
            const uint pl = place[slot], out = slot * 512u + col;
            if ((pl >> 31) == 0u) { y[out] = yr[out]; return; }
            const uint at = (pl & 0xffffu) * 1024u + col;
            const bfloat a = y1[at], b = y1[at + 512u];
            const bfloat sv = accel_front_sigmoid(a);
            const bfloat v = a * sv;
            y[out] = v * b;
            """,
        header: header, ensureRowContiguous: true)
}
