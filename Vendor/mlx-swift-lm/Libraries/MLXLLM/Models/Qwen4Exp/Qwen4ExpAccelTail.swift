// Copyright © 2026 Eigen Labs.
//
// The routed experts' down projection for 104 and 128 rows, with the busy experts on the GPU's matrix units. It takes the
// slots as `Qwen4ExpAccelFront` cut them and gives the same bf16 values as the present packets. One launch does it all:
// the packets and the tiles, optionally interleaved. A sum of the matrix units carries an allowance for
// their order of addition; where that could change the bf16 value, the same launch adds it again in the packets' order.
//
// The slot sum rounds to bf16 at every step, so most of those values change nothing in it (91 % on real inputs). `Later` leaves them to the
// sum, which takes both ends of each and forms again only what its own bits depend on. `DARKBLOOM_QWEN4_WIDE_TAIL_LATER=0`: never.
//
// `DARKBLOOM_QWEN4_WIDE_TAIL_ACCEL=0` turns it off.
//
//   rows:  xr bf16 [S, 512], place -> rounded bf16 [S + 32, 512], grp f32 [S + 32, 8, 4], by place
//   main:  rounded, grp, w_r, sb_r, code, scores, xr, slots, jobs2, slots2, count2, tiles32, tiles16, tile_count
//          -> yp bf16 [S, 2048], by slot, times the slot's score
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelTail {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_ACCEL")
    static let tilesFirst = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_TILES_FIRST")
    /// From `fe3935ed` (akki-rock05): the rows pass tests a packet slot's exponents once, instead of each of the packets' 32 strips by itself.
    /// `DARKBLOOM_QWEN4_WIDE_TAIL_SLOT_TEST=0`: the strips do.
    private static let slotTest = "#define SLOT_TEST \(Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_SLOT_TEST") ? 1 : 0)\n"

    /// The rounding of the activations is held against centered codes (at most 8 instead of 15): 8 times its signed sum goes into the
    /// result. Fewer values have to be computed again. `DARKBLOOM_QWEN4_WIDE_TAIL_CENTER=0`: the codes as stored.
    static let center = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_CENTER")

    /// `DARKBLOOM_QWEN4_ACCEL_TAIL_OPT=0` (iwantaname21, cc4a68d3): the matrix-unit tail on two SIMD groups a threadgroup, packets
    /// then tiles. Otherwise four SIMD groups a threadgroup, strips of packet and tile work interleaved.
    private static let interleave = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_ACCEL_TAIL_OPT"] != "0"

    // MARK: Tables

    /// One word for each output row and 64 columns of every layer's bank: the sum of the codes and two norms.
    struct Tables {
        private struct Entry { let w, sb, code: MLXArray }
        let columnsPerLane: Int
        private let stream: StreamOrDevice
        private let entries: [ObjectIdentifier: Entry]

        func lookup(_ w: MLXArray, _ sb: MLXArray) -> MLXArray? {
            guard stream == .default, let e = entries[ObjectIdentifier(w)], e.w === w, e.sb === sb else { return nil }
            return e.code
        }

        /// `banks`: each layer's `w_r, sb_r`. nil when a layer is outside the range the allowance was derived for, or without room.
        static func make(_ banks: [[MLXArray]]) throws -> Tables? {
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)), each = 256 * 2048 * 8 * 4
            guard !banks.isEmpty, banks.count <= 64, Device.defaultDevice().deviceType == .gpu,
                Memory.activeMemory + (banks.count + 2) * each + min(25 << 30, cap / 3) < cap,
                let columnsPerLane = try vectorWidth()
            else { return nil }
            var entries = [ObjectIdentifier: Entry]()
            for bank in banks {
                guard bank.count == 2, bank[0].dtype == .uint32, bank[0].shape == [256, 2048, 64],
                    bank[1].dtype == .uint32, bank[1].shape == [256, 2048, 8], entries[ObjectIdentifier(bank[0])] == nil,
                    let code = table(bank).first
                else { return nil }
                let inside = all(code .!= MLXArray(UInt32.max))
                try checkedEval([code, inside])
                guard inside.item(Bool.self) else { return nil }
                entries[ObjectIdentifier(bank[0])] = Entry(w: bank[0], sb: bank[1], code: code)
            }
            return Tables(columnsPerLane: columnsPerLane, stream: .default, entries: entries)
        }
    }

    // The partial sums on this grid must preserve even the low bits of the
    // integer dot. Check the tail descriptor independently from the front.
    private static func vectorWidth() throws -> Int? {
        let probe = MLXFast.metalKernel(
            name: interleave ? "qwen4_accel_tail_layout_4" : "qwen4_accel_tail_layout", inputNames: ["x", "w"], outputNames: ["places"],
            source: """
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> X(const_cast<device bfloat*>(x), dextents<int32_t, 2>(512, 16));
                tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint*>(w), dextents<int32_t, 2>(512, 64));
                constexpr auto a = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<a, execution_simdgroups<TAIL_PROBE_SG>> op;
                auto u = X.template slice<64, 16>(0, 0); auto v = Y.template slice<64, 64>(0, 0);
                auto y = op.template get_destination_cooperative_tensor<decltype(u), decltype(v), float>();
                op.run(u, v, y);
                for (uint16_t i = 0; i < 32 / TAIL_PROBE_SG; ++i) {
                  uint index = 0xffffffffu;
                  if (uint(y.get_capacity()) == 32u / TAIL_PROBE_SG && y.is_valid_element(i)) {
                    const auto dest = y.get_multidimensional_index(i);
                    const uint n = uint(dest[0]), m = uint(dest[1]);
                    if (n < 64u && m < 16u) {
                      int dot = 0;
                      for (uint j = 0; j < 64u; ++j) {
                        const uint word = w[n * 64u + (j >> 3u)];
                        dot += int(float(x[m * 512u + j])) * int((word >> (4u * (j & 7u))) & 15u);
                      }
                      if (float(y[i]) == float(dot)) index = m * 64u + n;
                    }
                  }
                  places[thread_position_in_grid.x * (32u / TAIL_PROBE_SG) + i] = index;
                }
                """, header: Qwen4ExpAccelFront.header + "#define TAIL_PROBE_SG \(interleave ? 4 : 2)\n", ensureRowContiguous: true)
        var x = [Float](repeating: 0, count: 16 * 512)
        var w = [UInt32](repeating: 0, count: 64 * 64)
        for i in 0 ..< 64 {
            for j in 0 ..< 64 {
                if i < 16 {
                    let sign: Float = (i + j) % 3 == 0 ? -1 : 1
                    x[i * 512 + j] = sign * (j == i * 4 ? 1_040_384 : Float(1 + (7 * j + 19 * i) % 31))
                }
                let code = i == 0 ? 15 : ((i * 13 + j * 7) & 15)
                w[i * 64 + j / 8] |= UInt32(code) << (4 * (j % 8))
            }
        }
        let inputs = [MLXArray(x, [16, 512]).asType(.bfloat16), MLXArray(w, [64, 64])]
        let out = probe(inputs, grid: (interleave ? 128 : 64, 1, 1), threadGroup: (interleave ? 128 : 64, 1, 1),
                        outputShapes: [[1024]], outputDTypes: [.uint32])
        guard out.count == 1 else { return nil }
        try checkedEval(out)
        let map = out[0].asArray(UInt32.self)
        guard map.count == 1024, Set(map).count == 1024, map.allSatisfy({ $0 < 1024 }) else { return nil }
        func linear(_ count: Int) -> Bool {
            for j in map.indices {
                let first = map[j - j % count]
                if first % UInt32(count) != 0 || map[j] != first + UInt32(j % count) { return false }
            }
            return true
        }
        guard linear(2) else { return nil }
        return linear(4) ? 4 : 2
    }

    // MARK: One width

    struct Plan {
        let rows: Int
        let prep, main: Launch
        let tables: Tables
        /// Set where the open values are left to the slot sum.
        var later: Later?
        var tilesFirst = false

        /// `later`'s products: the values by slot, and two bits for each: how many bf16 steps further from zero its other end lies.
        func marked(_ xr: MLXArray, _ w: MLXArray, _ sb: MLXArray, scores: MLXArray, _ r: Qwen4ExpAccelFront.Routed) -> [MLXArray]? {
            guard let later, let code = tables.lookup(w, sb) else { return nil }
            let v = prep([xr, r.place])
            guard v.count == 3 else { return nil }
            Qwen4ExpServedLog.note(.tail, "matrix units and packets, open values in the slot sum", (512, 2048, rows))
            let out = later.main(v + [w, sb, code, scores, xr, r.all[1]] + r.left + [r.tiles32, r.tiles16, r.count])
            return out.count == 2 ? out : nil
        }

        func callAsFunction(_ xr: MLXArray, _ w: MLXArray, _ sb: MLXArray, scores: MLXArray, _ r: Qwen4ExpAccelFront.Routed) -> MLXArray? {
            guard let code = tables.lookup(w, sb) else { return nil }
            let v = prep([xr, r.place])
            guard v.count == 3 else { return nil }
            Qwen4ExpServedLog.note(.tail, "matrix units and packets", (512, 2048, rows))
            return main(v + [w, sb, code, scores, xr, r.all[1]] + r.left + [r.tiles32, r.tiles16, r.count]).first
        }
    }

    /// The tail's launch without most of its recomputes, and the slot sum that makes up for them.
    struct Later {
        let main: Launch
        /// The sum where nothing is known of its reader; nil: it lost its race.
        var sum: Launch?
        /// The sum for a residual that alone reads it, with the shared expert as two ends; nil: not checked.
        var closing: Launch?
        static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_LATER")
    }

    /// `plan` with its open values left to the slot sum. Nil where a lane has fewer than four neighbouring outputs, which share a byte of marks.
    static func leaving(_ plan: Plan) -> Plan? {
        guard Later.enabled, plan.tables.columnsPerLane == 4, plan.rows % 4 == 0, let laterKernel, let sumKernel else { return nil }
        let w = plan.rows, s = 8 * w, threads = interleave ? 128 : 64
        var out = plan
        out.later = Later(
            main: laterKernel.prepare(
                template: [("VEC", 4), ("TILES_FIRST", plan.tilesFirst ? 1 : 0)],
                grid: (threads * 4 * (s + 768), 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[s, 2048], [s, 512]], outputDTypes: [.bfloat16, .uint8]),
            sum: sumKernel.prepare(
                template: [], grid: (512, w, 1), threadGroup: (32, 4, 1), outputShapes: [[w, 2048]], outputDTypes: [.bfloat16]))
        return out
    }

    static func makePlan(rows w: Int, tables: Tables, tilesFirst: Bool = false) -> Plan? {
        guard enabled, Qwen4ExpAccelFront.widths.contains(w), let mainKernel else { return nil }
        let s = 8 * w
        let threads = interleave ? 128 : 64
        return Plan(
            rows: w,
            prep: rowsKernel.prepare(
                grid: (32 * s, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[s + 32, 512], [s + 32, 8, 4], [s]], outputDTypes: [.bfloat16, .float32, .uint32]),
            // One threadgroup for each piece of work: at most (S + 3 * 256) / 4 packets of 16 pieces, and a tile has no more
            // than the packets of its rows would.
            main: mainKernel.prepare(
                template: [("VEC", tables.columnsPerLane), ("TILES_FIRST", tilesFirst ? 1 : 0)],
                grid: (threads * 4 * (s + 768), 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[s, 2048]], outputDTypes: [.bfloat16]),
            tables: tables, tilesFirst: tilesFirst)
    }

    // MARK: Kernels

    /// The packets' own header first: the redo and the packets use its functions.
    private static let header: String? = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: false).map {
        $0 + "\n" + slotTest + "#define GT_FORM 1\n" + Qwen4ExpWideGroupTail.groupHeader + "\n#define GT_ROTATE 1\n"
            + Qwen4ExpWideGroupTail.splitPacketHeader + "\n" + (interleave ? "#define QWEN4_TAIL_INTERLEAVE 1\n" : "") + own + "\n"
    }
    static let own = """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;
        #define TAIL_UP16(v) ushort((as_type<uint>(v) + 0xffffu) >> 16)   // v >= 0 rounded up to bf16
        // 16 rows of one expert against 64 of its outputs, on the matrix units:
        // Use a single product after rounding each group onto a common power-of-two grid.
        // Every partial integer dot is below 2^24. Include the full residual in the uncertainty.
        // The matrix units add in their own order. `run` collects how far this and the packets' result can lie apart; where that could change the
        // bf16 value, the value is computed again below as the packets compute it. Rows past `own` belong to the next expert: read, never written.
        template<int VEC>
        inline void tail_tile(
            const device bfloat* rounded, const device float4* grp, const device uint* w_r, const device uint* sb_r, const device uint* code,
            const device bfloat* scores, const device bfloat* xr, const device ushort* slot, device bfloat* yp, uint e, uint p0, uint own, uint n0,
            uint lane, uint sid, threadgroup ushort* open, threadgroup atomic_uint* tally
        #if TAIL_LATER
            , device uint8_t* marks
        #endif
            ) {
        #ifdef QWEN4_TAIL_INTERLEAVE
          constexpr int MT = 16, NT = 64; constexpr uint C = 8u;
        #else
          constexpr int MT = 16, NT = 64; constexpr uint C = 16u;
        #endif
          const uint row0 = e * 2048u + n0;
          tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rounded) + p0 * 512u, dextents<int32_t, 2>(512, MT));
          tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint*>(w_r + row0 * 64u), dextents<int32_t, 2>(512, NT));
          constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        #ifdef QWEN4_TAIL_INTERLEAVE
          matmul2d<desc, execution_simdgroups<4>> op;
        #else
          matmul2d<desc, execution_simdgroups<2>> op;
        #endif
          auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
          auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
          // Require contiguous aligned columns within each vector.
        using Real = vec<float, VEC>;
        using Word = vec<bfloat, VEC>;
        using Bits = vec<uint, VEC>;
        using Flags = vec<bool, VEC>;
        Real tot[C / VEC], run[C / VEC]; ushort mi[C / VEC], ni[C / VEC];
          bool placed = uint(il.get_capacity()) == C;
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / VEC; ++c) {
            const auto at = il.get_multidimensional_index(uint16_t(VEC * c));
            tot[c] = 0.0f; run[c] = 0.0f; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]);
            placed = placed && (ni[c] & uint(VEC - 1)) == 0u;
            _Pragma("clang loop unroll(full)")
            for (uint16_t j = 0; j < VEC; ++j) {
              const uint16_t i = VEC * c + j;
              placed = placed && il.is_valid_element(i);
              const auto a = il.get_multidimensional_index(i);
              placed = placed && uint(a[0]) == uint(ni[c]) + j && uint(a[1]) == uint(mi[c]);
            }
          }
          _Pragma("clang loop unroll(disable)")
          for (int g = 0; g < 8; ++g) {
            auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
              op.run(ls, ys, il);
            _Pragma("clang loop unroll(full)")
            for (uint16_t c = 0; c < C / VEC; ++c) {
              const uint r = (row0 + ni[c]) * 8u + uint(g);
              Bits pr, info;
            _Pragma("clang loop unroll(full)")
            for (uint16_t j = 0; j < VEC; ++j) { pr[j] = sb_r[r + j * 8u]; info[j] = code[r + j * 8u]; }
            const Real sv = as_type<Real>(pr << 16u), bv = as_type<Real>(pr & 0xffff0000u);
              const uint4 gx = ((const device uint4*)grp)[(p0 + mi[c]) * 8u + uint(g)];
              Real pv;
            _Pragma("clang loop unroll(full)")
            for (uint16_t j = 0; j < VEC; ++j) {
              pv[j] = il[VEC * c + j];
            }
            // The one rounding of `whole` is counted below, with the first |s|.
            const Real whole = pv + 8.0f * as_type<float>(gx.w & 0xffff0000u);
            const Real t = fma(whole, sv, as_type<float>(gx.y) * bv);
              tot[c] += t;
              run[c] += abs(sv) * (4.0f * abs(whole) + as_type<float>(gx.x) + as_type<float>(gx.z << 16u) * Real((info >> 10u) & 255u) + as_type<float>(gx.z & 0xffff0000u) * Real((info >> 18u) & 255u))
                + 2.0f * (abs(bv) * as_type<float>(gx.w << 16u) + 16.0f * abs(t));
            }
          }
          if (sid == 0u && lane == 0u) atomic_store_explicit(tally, 0u, memory_order_relaxed);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (!placed) atomic_fetch_or_explicit(tally, 1u << 31, memory_order_relaxed);
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / VEC; ++c) {
            const uint r = mi[c], n = ni[c];
            if (!placed || r >= own) continue;
            const Real d = ((1.0f + 0x1p-6f) * 0x1p-25f) * run[c];       // the norms in the table are in halves
            const Word a = Word(tot[c] - d), b = Word(tot[c] + d);
            // The routed down result is rounded once, multiplied by a fixed
            // score and rounded again. Finite rounded multiplication is
            // monotone for a fixed score (reversed for a negative score).
            // Both ends must agree down to the sign bit of a zero.
            const float score = float(scores[slot[r]]);
            const Word values = Word(Real(a) * score);
            const Word upper = Word(Real(b) * score);
            using Raw = vec<ushort, VEC>;
        #if TAIL_LATER
            // Two ends of one sign lie as their bits do. The one nearer zero is kept, the other is told by the steps between them.
            const Raw va = as_type<Raw>(values), vb = as_type<Raw>(upper), near = min(va, vb), steps = max(va, vb) - near;
            const Flags sound = isfinite(d) && isfinite(a) && isfinite(b) && isfinite(values) && isfinite(upper) && abs(tot[c]) > 0x1p-60f;
            const Flags late = sound && steps != Raw(0) && steps < Raw(4) && (near & Raw(0x7fff)) != Raw(0);
            const Flags same = (sound && steps == Raw(0)) || late;
            uint mark = 0u;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < uint(VEC); ++i) mark |= late[i] ? uint(steps[i]) << (2u * i) : 0u;
            marks[uint(slot[r]) * 512u + (n0 + n) / 4u] = uint8_t(mark);
            device bfloat* dest = yp + uint(slot[r]) * 2048u + n0 + n;
            *(device Word*)dest = as_type<Word>(near);
        #else
            const Flags same = (as_type<Raw>(values) == as_type<Raw>(upper))
                && isfinite(d) && isfinite(a) && isfinite(b) && isfinite(values)
                && abs(tot[c]) > 0x1p-60f;
            device bfloat* dest = yp + uint(slot[r]) * 2048u + n0 + n;
            *(device Word*)dest = values;
        #endif
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < uint(VEC); ++i)
              if (!same[i]) open[atomic_fetch_add_explicit(tally, 1u, memory_order_relaxed) & 1023u] = ushort(r * uint(NT) + n + i);
          }
          threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);   // yp: an open value is written again below, by another thread
          // Four open values at a time, in the packets' order: fours, the fours of a lane, scale and bias, 32 lanes.
          const uint seen = atomic_load_explicit(tally, memory_order_relaxed);
          const bool every = (seen >> 31) != 0u;
          const uint total = every ? own * uint(NT) : seen;
        #if TAIL_LATER
          if (every && sid == 0u && lane < 4u)
            for (uint r = 0; r < own; ++r) *(device uint*)(marks + uint(slot[r]) * 512u + n0 / 4u + 4u * lane) = 0u;
        #endif
          _Pragma("clang loop unroll(disable)")
        #ifdef QWEN4_TAIL_INTERLEAVE
          for (uint k = sid * 4u; k < total; k += 16u) {
        #else
          for (uint k = sid * 4u; k < total; k += 8u) {
        #endif
            float acc[4]; uint to[4]; float score[4];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4u; ++i) {
              const uint at = min(k + i, total - 1u), id = every ? at : uint(open[at]), sl = slot[id / uint(NT)], n = n0 + id % uint(NT);
              to[i] = sl * 2048u + n; score[i] = float(scores[sl]);
              const device bfloat4* src = (const device bfloat4*)(xr + sl * 512u + lane * 16u);
              const uint2 pw = uint2(*(const device packed_uint2*)(w_r + (e * 2048u + n) * 64u + lane * 2u));
              const ushort2 pr = as_type<ushort2>(sb_r[(e * 2048u + n) * 8u + (lane >> 2)]);
              const float sc = float(as_type<bfloat>(pr.x)), bi = float(as_type<bfloat>(pr.y));
              float xsum = 0.0f, q = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (uint h = 0u; h < 2u; ++h) {
                const uint v = pw[h];
                const half2 da = as_type<half2>((v & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), db = as_type<half2>(((v >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 dc = as_type<half2>(((v >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), dd = as_type<half2>(((v >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const bfloat4 b0 = src[2u * h], b1 = src[2u * h + 1u];
                const bfloat s0 = ((b0[0] + b0[1]) + b0[2]) + b0[3], s1 = ((b1[0] + b1[1]) + b1[2]) + b1[3];
                xsum += float(s0); xsum += float(s1);
                q += (float(b0[0]) * float(da.x) + float(b0[1]) * float(db.x) + float(b0[2]) * float(dc.x) + float(b0[3]) * float(dd.x));
                q += (float(b1[0]) * float(da.y) + float(b1[1]) * float(db.y) + float(b1[2]) * float(dc.y) + float(b1[3]) * float(dd.y));
              }
              acc[i] = sc * q + xsum * bi;
            }
            const bfloat value = bfloat(qwen4_lane_sum<4>(acc, lane));
            if (lane < 4u && k + lane < total) yp[to[lane]] = bfloat(float(value) * score[lane]);
          }
        }
        """

    static let tableSource = """
        // Load only: per output row and 64-column group one word: the sum of the codes (10 bits), then two norms in halves, rounded up, 8 bits each:
        // of the codes c, and of c + bias / scale. All ones where the allowance was not derived: the caller then keeps the present tail.
        const uint g = thread_position_in_grid.x, row = thread_position_in_grid.z * 2048u + thread_position_in_grid.y;
        uint s1 = 0u, s2 = 0u;
        for (uint i = 0; i < 8u; ++i) {
          const uint v = w_r[row * 64u + g * 8u + i];
          const uint4 a = (uint4(v) >> uint4(0, 4, 8, 12)) & 15u, b = (uint4(v) >> uint4(16, 20, 24, 28)) & 15u;
          s1 += a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
          const uint4 q = a * a + b * b; s2 += q.x + q.y + q.z + q.w;
        }
        const ushort2 pair = as_type<ushort2>(sb_r[row * 8u + g]);
        const float s = float(as_type<bfloat>(pair.x)), b = float(as_type<bfloat>(pair.y));
        const bool inside = (s == 0.0f && b == 0.0f) || (abs(s) >= 0x1p-40f && abs(s) <= 256.0f && (b == 0.0f || (abs(b) >= 0x1p-40f && abs(b) <= 256.0f)));
        const float z = s == 0.0f ? 0.0f : b / s, own = float(s2), cross = 2.0f * z * float(s1), flat = 64.0f * z * z;
        const float both = max(own + cross + flat, 0.0f) + 0x1p-18f * (own + abs(cross) + flat);
        const float n1 = ceil(sqrt(own) * (2.0f + 0x1p-10f)), n2 = ceil(sqrt(both) * (2.0f + 0x1p-10f));
        code[row * 8u + g] = inside && n1 < 256.0f && n2 < 256.0f ? (s1 | (uint(n1) << 10u) | (uint(n2) << 18u)) : 0xffffffffu;
        """
    private static func table(_ bank: [MLXArray]) -> [MLXArray] {
        MLXFast.metalKernel(
            name: "qwen4_accel_tail_table", inputNames: ["w_r", "sb_r"], outputNames: ["code"],
            source: tableSource, header: "using namespace metal;\n", ensureRowContiguous: true
        )(bank, grid: (8, 2048, 256), threadGroup: (8, 32, 1), outputShapes: [[256, 2048, 8]], outputDTypes: [.uint32])
    }

    static let rowsSource = """
        // One slot per SIMD group, 16 columns a lane (one lane of the packets), four lanes to a 64-column group. Slots on a tile are written at their place.
        const uint slot = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint pl = place[slot];
        #if SLOT_TEST
        // The packets' test over all 512 entries of a slot; this SIMD group has the whole slot.
        if ((pl >> 31) == 0u) {
          const device ushort4* p = (const device ushort4*)(xr + slot * 512u + lane * 16u);
          ushort4 largest = ushort4(0);
          _Pragma("clang loop unroll(full)")
          for (uint k = 0; k < 4u; ++k) largest = max(largest, ushort4((p[k] & ushort4(0x7fff)) - ushort4(34u << 7)));
          const bool bad = simd_any(any(largest >= ushort4(202u << 7)));
          if (lane == 0u) unsafeSlot[slot] = bad ? 1u : 0u;
          return;
        }
        #endif
        if (lane == 0u) unsafeSlot[slot] = 0u;
        if ((pl >> 31) == 0u) return;
        const uint q = pl & 0xffffu;
        const device bfloat4* src = (const device bfloat4*)(xr + slot * 512u + lane * 16u);
        float4 x[4]; float sum = 0.0f, l1 = 0.0f, sq = 0.0f, big = 0.0f, low = INFINITY, wq = 0.0f, plus = 0.0f, minus = 0.0f;
        const float4 inner(3.0f, 3.0f, 2.0f, 1.0f);
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
          const bfloat4 v = src[j];
          const bfloat s4 = ((v[0] + v[1]) + v[2]) + v[3];
          sum += float(s4);                                   // the packets' own sum of 16, in its order and types
          x[j] = float4(v);
          const float4 a = abs(x[j]), wt = a * (inner + inner[j]), nz = select(a, float4(INFINITY), a == 0.0f);
          const float4 p = max(x[j], 0.0f), n = max(-x[j], 0.0f);
          plus += (p.x + p.y) + (p.z + p.w); minus += (n.x + n.y) + (n.z + n.w);
          l1 += (a.x + a.y) + (a.z + a.w); sq += dot(a, a); wq += dot(wt, wt);
          big = max(big, max(max(a.x, a.y), max(a.z, a.w)));
          low = min(low, min(min(nz.x, nz.y), min(nz.z, nz.w)));
        }
        // A lane's sum of 16 products x c, c <= 15, is exact while it fits 24 bits above the lowest bit in use. Otherwise every product
        // is counted once for each addition it goes through.
        const bool exact = l1 == 0.0f || (low > 0x1p-100f && l1 * 15.5f < as_type<float>((as_type<uint>(low) & 0x7f800000u) + (17u << 23)));
        const float m = quad_max(big);
        const bool usable = m == 0.0f || (m > 0x1p-40f && m < 0x1p60f);
        // For a group whose L1 norm has exponent e, binary step 2^(e-19)
        // leaves fewer than 2^20 units before rounding. Check the actual
        // rounded mass too. At most 15 * 1048640 units in any partial dot.
        const float total = quad_sum(l1);
        // SIDES: at most 2^20 units of positive and of negative mass each, see the front's rows.
        const int e = int(as_type<uint>(SIDES ? max(quad_sum(plus), quad_sum(minus)) * (1.0f + 0x1p-13f) : total) >> 23) - 127;
        const bool active = usable && m > 0.0f && e > -60 && e < 80;
        const float unit = active ? as_type<float>(uint(e - 19 + 127) << 23) : 1.0f;
        const float inv = active ? as_type<float>(uint(19 - e + 127) << 23) : 0.0f;
        float rq = 0.0f, units = 0.0f, rest = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
          const float4 t = active ? rint(x[j] * inv) : float4(0.0f);
          const float4 r = t * unit, left = abs(x[j] - r), u = abs(t);
          rq += (left.x + left.y) + (left.z + left.w);
          const float4 lost = x[j] * inv - t;
          rest += (lost.x + lost.y) + (lost.z + lost.w);
          units += (u.x + u.y) + (u.z + u.w);
          ((device bfloat4*)(rounded + q * 512u + lane * 16u))[j] = bfloat4(r);
        }
        const float mass = quad_sum(units);
        const bool ok = usable && (m == 0.0f || active) && mass <= (SIDES ? 2097152.0f : 1048640.0f);
        const float up = 1.0f + 0x1p-9f;
        // CENTER: sum((x - rounded) c) = 8 sum(x - rounded) + sum((x - rounded) (c - 8)). The first part goes into the result, as a bf16
        // number whose own error joins the second, which costs at most 8 times the absolute scale times the sum of discarded magnitudes.
        const float whole = CENTER && active ? quad_sum(rest) * unit : 0.0f, kept = float(bfloat(whole));
        const float slack = CENTER ? abs(whole - kept) + (active ? 0x1p-16f * unit : 0.0f) : 0.0f;
        // Otherwise uncentered codes, so the absolute residual costs at most 15
        // times the absolute scale times the sum of discarded magnitudes.
        // run is in units of 2^-25. The old packet allowances stay intact.
        const float err = (quad_sum(rq) + slack + 0x1p-74f) * (CENTER ? 8.0f : 15.0f) * 0x1p25f * up;
        const float nx = sqrt(quad_sum(sq)) * up, nw = sqrt(quad_sum(exact ? 0.0f : wq)) * up;
        float x4 = sum; x4 += quad_shuffle_xor(x4, 1); x4 += quad_shuffle_xor(x4, 2);   // two additions deep, whichever lane reads it
        const float lx = quad_sum(abs(sum)), all = total;
        if ((lane & 3u) == 0u) {
          // absolute residual allowance; sum of x; the allowance's factors of the norm of c and of the norm of c + b / s; its factor of |b| (low half) and `kept` (high half). NaN: every value is computed again.
          const float a0 = nw, a1 = 3.0f * nx;
          ((device uint4*)grp)[q * 8u + (lane >> 2u)] = uint4(as_type<uint>(err), as_type<uint>(ok ? x4 : NAN),
            usable ? uint(TAIL_UP16(a0)) | (uint(TAIL_UP16(a1)) << 16u) : 0u,
            uint(TAIL_UP16(usable ? (4.0f * lx + 2.0f * abs(x4) + 0x1.4p-5f * all) * up : 0.0f)) | (uint(as_type<ushort>(bfloat(kept))) << 16u));
        }
        """
    private static let rowsKernel = MLXFast.metalKernel(
        name: "qwen4_accel_tail_rows", inputNames: ["xr", "place"], outputNames: ["rounded", "grp", "unsafeSlot"],
        source: rowsSource, header: "using namespace metal;\n" + slotTest + rowsHeader + "\n", ensureRowContiguous: true)
    private static let rowsHeader = """
        #define TAIL_UP16(v) ushort((as_type<uint>(v) + 0xffffu) >> 16)
        """ + "\n#define SIDES \(Qwen4ExpAccelFront.sides)\n#define CENTER \(center)\n"

    static let mainSource = """
        #ifdef QWEN4_TAIL_INTERLEAVE
        // Alternate complete strips of packet and matrix work. The remaining packet items
        // follow the last complete pair, then the remaining matrix items.
        #else
        // The routed down projection: the packets of the experts with few slots, then the tiles of the busy ones, in one list of work items.
        // A packet has 16 items of 128 outputs (64 for each SIMD group), a tile of 16 rows 32 items of 64 outputs; a tile of 32 rows is two of 16.
        #endif
        const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
        #ifdef QWEN4_TAIL_INTERLEAVE
        const uint P = count2[0] * 8u, wide = 2u * tile_count[0], totalTiles = wide + tile_count[1], items = totalTiles * 32u;
        const uint idx = threadgroup_position_in_grid.x;
        if (idx >= P + items) return;
        // idx is in dispatch order. at indexes the original packet-then-tile list.
        const uint blocks = min(P / 32u, items / 32u);
        const uint i = idx / 64u, j = idx % 64u;
        uint at;
        if (TILES_FIRST != 0) {
          // Tile blocks first, then packet blocks, alternating; remaining tiles, then remaining packets.
          if (i < blocks) {
            at = j < 32u ? P + i * 32u + j : i * 32u + (j - 32u);
          } else {
            const uint rest = idx - 64u * blocks, remTiles = items - 32u * blocks;
            at = rest < remTiles ? P + 32u * blocks + rest : 32u * blocks + (rest - remTiles);
          }
        } else {
          at = i < blocks ? (j < 32u ? i * 32u + j : P + i * 32u + j - 32u)
            : (idx < P + blocks * 32u ? idx - blocks * 32u : idx);
        }
        const bool is_pkt = at < P;
        const uint tat = at - P;
        #else
        const uint P = count2[0] * 16u, wide = 2u * tile_count[0], TILES = (wide + tile_count[1]) * 32u, ALL = P + TILES;
        // One threadgroup an item. 4 (8 W + 768) threadgroups cover every route: 256 experts of up to R - 1 <= 15 slots beside the tiles make at most
        // (8 W + 3 * 256) / 4 packets, and a tile has no more items than the packets of its rows.
        const uint raw_at = threadgroup_position_in_grid.x;
        if (raw_at >= ALL) return;
        const bool is_pkt = (TILES_FIRST != 0) ? (raw_at >= TILES) : (raw_at < P);
        const uint at = (TILES_FIRST != 0) ? (raw_at >= TILES ? raw_at - TILES : raw_at) : raw_at;
        const uint tat = (TILES_FIRST != 0) ? raw_at : (raw_at - P);
        #endif
        if (is_pkt) {
          // one strip of outputs over up to 64 packets, then the next strip
        #ifdef QWEN4_TAIL_INTERLEAVE
          const uint band = at / 512u, in = at % 512u, size = min(64u, count2[0] - 64u * band), job = 64u * band + in % size, part = in / size;
          const uint info = jobs2[job], cnt = info & 255u, ebase = (info >> 8) * 2048u, nb = (part * 4u + sid) * 64u;
        #else
          const uint band = at / 1024u, in = at % 1024u, size = min(64u, count2[0] - 64u * band), job = 64u * band + in % size, part = in / size;
          const uint info = jobs2[job], cnt = info & 255u, ebase = (info >> 8) * 2048u, nb = (part * 2u + sid) * 64u;
        #endif
          const uint2 ps(slots2[2u * job], slots2[2u * job + 1u]);
          const uint sl[4] = {ps.x & 65535u, ps.x >> 16u, ps.y & 65535u, ps.y >> 16u};
          // Codes as FP16 fractions (code * 2^-24, the scale takes 2^24) where the exponents of all activations of the SIMD group allow it, see `splitRoutedSource`.
          bool odd = false;
          #if SLOT_TEST
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4u; ++j) if (j < cnt) odd = odd || unsafeSlot[sl[j]] != 0u;
          #else
          ushort4 largest = ushort4(0);
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4u; ++j) {
            if (j < cnt) {
              const device ushort4* p = (const device ushort4*)(xr + sl[j] * 512u + lane * 16u);
              _Pragma("clang loop unroll(full)")
              for (uint k = 0; k < 4u; ++k) largest = max(largest, ushort4((p[k] & ushort4(0x7fff)) - ushort4(34u << 7)));
            }
          }
          odd = simd_any(any(largest >= ushort4(202u << 7)));
          #endif
          #if TAIL_LATER
          // A packet's values are exact: no marks on its 64 outputs.
          if (lane < 4u) for (uint j = 0; j < cnt; ++j) *(device uint*)(marks + sl[j] * 512u + nb / 4u + 4u * lane) = 0u;
          #endif
          if (!odd) {
        #ifdef QWEN4_TAIL_INTERLEAVE
            if (cnt == 4u) gt_routed_packet<bfloat, 4, 2, 32, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else if (cnt == 3u) gt_routed_packet<bfloat, 3, 2, 32, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else if (cnt == 2u) gt_routed_packet<bfloat, 2, 2, 32, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else gt_routed_packet<bfloat, 1, 2, 32, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
        #else
            if (cnt == 4u) gt_routed_packet<bfloat, 4, 4, 16, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else if (cnt == 3u) gt_routed_packet<bfloat, 3, 4, 16, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else if (cnt == 2u) gt_routed_packet<bfloat, 2, 4, 16, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else gt_routed_packet<bfloat, 1, 4, 16, true>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
        #endif
          } else {
        #ifdef QWEN4_TAIL_INTERLEAVE
            if (cnt == 4u) gt_routed_packet<bfloat, 4, 2, 32, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else if (cnt == 3u) gt_routed_packet<bfloat, 3, 2, 32, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else if (cnt == 2u) gt_routed_packet<bfloat, 2, 2, 32, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else gt_routed_packet<bfloat, 1, 2, 32, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
        #else
            if (cnt == 4u) gt_routed_packet<bfloat, 4, 4, 16, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else if (cnt == 3u) gt_routed_packet<bfloat, 3, 4, 16, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else if (cnt == 2u) gt_routed_packet<bfloat, 2, 4, 16, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
            else gt_routed_packet<bfloat, 1, 4, 16, false>(xr, w_r, sb_r, scores, sl, cnt, ebase, nb, lane, yp);
        #endif
          }
          return;
        }
        const uint tile = tat >> 5u, part = tat & 31u, skip = tile < wide ? 16u * (tile & 1u) : 0u;
        threadgroup ushort open[1024]; threadgroup atomic_uint tally;
        const device uint2* list = (const device uint2*)(tile < wide ? tiles32 : tiles16);
        const uint2 d = list[tile < wide ? tile >> 1u : tile - wide];           // expert | its first packet << 8, first place | rows << 16
        tail_tile<VEC>(rounded, (const device float4*)grp, w_r, sb_r, code, scores, xr, (const device ushort*)slots + 4u * (d.x >> 8u) + skip, yp,
          d.x & 255u, (d.y & 0xffffu) + skip, min(16u, (d.y >> 16u) - skip), part * 64u, lane, sid, open, &tally
        #if TAIL_LATER
          , marks
        #endif
          );
        """
    private static let mainNames = [
        "rounded", "grp", "unsafeSlot", "w_r", "sb_r", "code", "scores", "xr", "slots", "jobs2", "slots2", "count2", "tiles32", "tiles16", "tile_count",
    ]
    private static let mainKernel = header.map {
        MLXFast.metalKernel(
            name: interleave ? "qwen4_accel_tail_interleave" : "qwen4_accel_tail_main", inputNames: mainNames,
            outputNames: ["yp"], source: mainSource, header: $0, ensureRowContiguous: true)
    }
    private static let laterKernel = header.map {
        MLXFast.metalKernel(
            name: interleave ? "qwen4_accel_tail_later_interleave" : "qwen4_accel_tail_later", inputNames: mainNames,
            outputNames: ["yp", "marks"], source: mainSource, header: "#define TAIL_LATER 1\n" + $0, ensureRowContiguous: true)
    }

    /// The slot sum of `MatrixFinish.sum` over values with marks, 4 rows and 128 outputs a threadgroup. Every step, the last addition too, is
    /// monotone in each value: where the sums of the lower and of the upper ends have the same bits, the exact values give them as well. For
    /// the other outputs the open values are formed in the packets' order, four a SIMD group, and the slots are summed again.
    static let sumSource = """
        const uint row = thread_position_in_grid.y, col = thread_position_in_grid.x * 4u, lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup, tid = sid * 32u + lane;
        constexpr uint ROOM = 1024u;   // at most 4096 are open; recorded inputs leave about 7
        threadgroup ushort open[ROOM]; threadgroup bfloat fixed[ROOM]; threadgroup atomic_uint tally;
        if (tid == 0u) atomic_store_explicit(&tally, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
          const bfloat4 weighted = bfloat4(DedupSharedSigmoid()(gate[row])) * *(const device bfloat4*)(shared + row * 2048u + col);
          bfloat4 low = bfloat4(bfloat(0.0f)), high = low; uint4 marked = uint4(0u);
          _Pragma("clang loop unroll(full)")
          for (uint slot = 0; slot < 8u; ++slot) {
            const uint at = row * 8u + slot;
            const ushort4 near = *(const device ushort4*)(yp + at * 2048u + col), steps = (ushort4(marks[at * 512u + col / 4u]) >> ushort4(0, 2, 4, 6)) & 3;
            const float4 a = float4(as_type<bfloat4>(near)), b = float4(as_type<bfloat4>(ushort4(near + steps)));
            const bool4 up = b > a, none = steps == ushort4(0);
            low = bfloat4(float4(low) + select(b, a, up || none));
            high = bfloat4(float4(high) + select(a, b, up));
            marked |= select(uint4(1u << slot), uint4(0u), none);
          }
          low = low + weighted; high = high + weighted;
          *(device bfloat4*)(y + row * 2048u + col) = low;
          const ushort4 bits = as_type<ushort4>(low), size = bits & 0x7fff;
          const bool4 settled = marked == uint4(0u) || (bits == as_type<ushort4>(high) && size != ushort4(0) && size < ushort4(0x7f80));
          if (!all(settled))
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4u; ++i)
              if (!settled[i]) {
                // The open values of an output lie together in the list.
                uint left = marked[i], to = atomic_fetch_add_explicit(&tally, popcount(left), memory_order_relaxed);
                for (; left != 0u; left &= left - 1u, ++to) if (to < ROOM) open[to] = ushort((row & 3u) << 14 | (col + i) << 3 | ctz(left));
              }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const uint total = atomic_load_explicit(&tally, memory_order_relaxed), first = threadgroup_position_in_grid.y * 4u;
        if (total <= ROOM) {
          _Pragma("clang loop unroll(disable)")
          for (uint k = sid * 4u; k < total; k += simdgroups_per_threadgroup * 4u) {
            float acc[4]; float score[4];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4u; ++i) {
              const uint id = open[min(k + i, total - 1u)], slot = (first + (id >> 14)) * 8u + (id & 7u);
              score[i] = float(scores[slot]);
              acc[i] = tail_again(xr, w_r, sb_r, slot, uint(ids[slot]) * 2048u + ((id >> 3) & 2047u), lane);
            }
            const bfloat value = bfloat(qwen4_lane_sum<4>(acc, lane));
            if (lane < 4u && k + lane < total) fixed[k + lane] = bfloat(float(value) * score[lane]);
          }
          if (total != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
          _Pragma("clang loop unroll(disable)")
          for (uint k = tid; k < total; k += simdgroups_per_threadgroup * 32u) {
            const uint id = open[k] >> 3;
            if (k != 0u && uint(open[k - 1u] >> 3) == id) continue;
            const uint r = first + (id >> 11), n = id & 2047u; uint next = k;
            bfloat mixed = bfloat(0.0f);
            _Pragma("clang loop unroll(full)")
            for (uint slot = 0; slot < 8u; ++slot) {
              const bool here = next < total && uint(open[next]) == (id << 3 | slot);
              mixed = bfloat(float(mixed) + float(here ? fixed[next] : yp[(r * 8u + slot) * 2048u + n]));
              next += here ? 1u : 0u;
            }
            const bfloat weighted = DedupSharedSigmoid()(gate[r]) * shared[r * 2048u + n];
            y[r * 2048u + n] = mixed + weighted;
          }
          return;
        }
        // More than the list holds: every output with an open value by itself.
        _Pragma("clang loop unroll(disable)")
        for (uint k = sid; k < 512u; k += simdgroups_per_threadgroup) {
          const uint r = first + (k >> 7), n = threadgroup_position_in_grid.x * 128u + (k & 127u);
          bfloat v[8]; uint left = 0u;
          _Pragma("clang loop unroll(full)")
          for (uint slot = 0; slot < 8u; ++slot) {
            const uint at = r * 8u + slot;
            v[slot] = yp[at * 2048u + n];
            left |= ((uint(marks[at * 512u + n / 4u]) >> (2u * (n & 3u))) & 3u) != 0u ? 1u << slot : 0u;
          }
          if (left == 0u) continue;
          while (left != 0u) {
            uint which[4]; float acc[4];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4u; ++i) {
              which[i] = left != 0u ? ctz(left) : which[i == 0u ? 0u : i - 1u];
              left &= left - (left != 0u ? 1u : 0u);
              acc[i] = tail_again(xr, w_r, sb_r, r * 8u + which[i], uint(ids[r * 8u + which[i]]) * 2048u + n, lane);
            }
            const float value = float(bfloat(qwen4_lane_sum<4>(acc, lane)));
            _Pragma("clang loop unroll(full)")
            for (ushort i = 0; i < 4u; ++i) {
              const float one = simd_broadcast(value, i);
              v[which[i]] = bfloat(one * float(scores[r * 8u + which[i]]));
            }
          }
          if (lane == 0u) {
            bfloat mixed = bfloat(0.0f);
            _Pragma("clang loop unroll(full)")
            for (uint slot = 0; slot < 8u; ++slot) mixed = bfloat(float(mixed) + float(v[slot]));
            const bfloat weighted = DedupSharedSigmoid()(gate[r]) * shared[r * 2048u + n];
            y[r * 2048u + n] = mixed + weighted;
          }
        }
        """
    /// `sumSource` for a sum that only a residual reads (`Qwen4ExpWideGroupTail.MatrixFinish.closingSum`), with the shared expert's product as two
    /// ends as well. Both ends of all nine values go up to the residual; where they arrive at the same bits in all four streams, nothing is formed again.
    static let closingSource = """
        const uint row = thread_position_in_grid.y, col = thread_position_in_grid.x * 4u, lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup, tid = sid * 32u + lane;
        constexpr uint ROOM = 1024u;
        threadgroup ushort open[ROOM]; threadgroup bfloat fixed[ROOM];                          // routed values, those of an output together
        threadgroup ushort ask[512]; threadgroup bfloat again[512];                             // values of the shared expert
        threadgroup uint outs[512]; threadgroup ushort start[512];                              // outputs: slots, place in `ask`, row and column; place in `open`
        threadgroup atomic_uint tally[3];
        if (tid < 3u) atomic_store_explicit(&tally[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
          const bfloat scale = DedupSharedSigmoid()(gate[row]);
          const uint4 lanes = uint4(1u, 2u, 4u, 8u);
          const uint4 wide = uint4(opened[row * 64u + (col >> 5u)] >> (col & 31u)) & lanes;
          const bfloat4 part = *(const device bfloat4*)(lower + row * 2048u + col);
          const bfloat4 top = select(part, *(const device bfloat4*)(upper + row * 2048u + col), wide != uint4(0u));
          const bfloat4 weighted = bfloat4(scale) * part, above = bfloat4(scale) * top;
          bfloat4 low = bfloat4(bfloat(0.0f)), high = low; uint4 marked = uint4(0u);
          _Pragma("clang loop unroll(full)")
          for (uint slot = 0; slot < 8u; ++slot) {
            const uint at = row * 8u + slot;
            const ushort4 near = *(const device ushort4*)(yp + at * 2048u + col), steps = (ushort4(marks[at * 512u + col / 4u]) >> ushort4(0, 2, 4, 6)) & 3;
            const float4 a = float4(as_type<bfloat4>(near)), b = float4(as_type<bfloat4>(ushort4(near + steps)));
            const bool4 up = b > a, none = steps == ushort4(0);
            low = bfloat4(float4(low) + select(b, a, up || none));
            high = bfloat4(float4(high) + select(a, b, up));
            marked |= select(uint4(1u << slot), uint4(0u), none);
          }
          low = low + weighted; high = high + above;
          *(device bfloat4*)(y + row * 2048u + col) = low;
          const bool4 exact = (marked | wide) == uint4(0u);
          if (!all(exact)) {
            const bool4 settled = exact || absorbed(low, high, hyper + row * 8192u + col, inject + row * 4u);
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4u; ++i)
              if (!settled[i]) {
                const uint id = (row & 3u) << 11 | (col + i);
                uint left = marked[i], to = left != 0u ? atomic_fetch_add_explicit(&tally[0], popcount(left), memory_order_relaxed) : 0u, place = 512u;
                if (wide[i] != 0u) { place = atomic_fetch_add_explicit(&tally[1], 1u, memory_order_relaxed); ask[place] = ushort(id); }
                const uint k = atomic_fetch_add_explicit(&tally[2], 1u, memory_order_relaxed);
                outs[k] = left << 23 | place << 13 | id; start[k] = ushort(to);
                for (; left != 0u; left &= left - 1u, ++to) if (to < ROOM) open[to] = ushort(id << 3 | ctz(left));
              }
          }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const uint total = atomic_load_explicit(&tally[0], memory_order_relaxed), asked = atomic_load_explicit(&tally[1], memory_order_relaxed);
        const uint outputs = atomic_load_explicit(&tally[2], memory_order_relaxed), first = threadgroup_position_in_grid.y * 4u;
        if (outputs == 0u) return;
        _Pragma("clang loop unroll(disable)")
        for (uint k = sid * 4u; k < asked; k += simdgroups_per_threadgroup * 4u) {
          float acc[4];
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < 4u; ++i) {
            const uint id = ask[min(k + i, asked - 1u)];
            acc[i] = shared_again<G>(x, (const device uchar*)w, sc, bi, first + (id >> 11), id & 2047u, lane);
          }
          const bfloat value = bfloat(qwen4_lane_sum<4>(acc, lane));
          if (lane < 4u && k + lane < asked) again[k + lane] = value;
        }
        if (total <= ROOM) {
          _Pragma("clang loop unroll(disable)")
          for (uint k = sid * 4u; k < total; k += simdgroups_per_threadgroup * 4u) {
            float acc[4]; float score[4];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4u; ++i) {
              const uint id = open[min(k + i, total - 1u)], slot = (first + (id >> 14)) * 8u + (id & 7u);
              score[i] = float(scores[slot]);
              acc[i] = tail_again(xr, w_r, sb_r, slot, uint(ids[slot]) * 2048u + ((id >> 3) & 2047u), lane);
            }
            const bfloat value = bfloat(qwen4_lane_sum<4>(acc, lane));
            if (lane < 4u && k + lane < total) fixed[k + lane] = bfloat(float(value) * score[lane]);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          _Pragma("clang loop unroll(disable)")
          for (uint k = tid; k < outputs; k += simdgroups_per_threadgroup * 32u) {
            const uint o = outs[k], r = first + ((o >> 11) & 3u), n = o & 2047u, place = (o >> 13) & 1023u; uint next = start[k];
            bfloat mixed = bfloat(0.0f);
            _Pragma("clang loop unroll(full)")
            for (uint slot = 0; slot < 8u; ++slot) {
              const bool here = ((o >> (23u + slot)) & 1u) != 0u;
              mixed = bfloat(float(mixed) + float(here ? fixed[next] : yp[(r * 8u + slot) * 2048u + n]));
              next += here ? 1u : 0u;
            }
            const bfloat weighted = DedupSharedSigmoid()(gate[r]) * (place < 512u ? again[place] : lower[r * 2048u + n]);
            y[r * 2048u + n] = mixed + weighted;
          }
          return;
        }
        // More than the list holds: every output by itself.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(disable)")
        for (uint k = sid; k < outputs; k += simdgroups_per_threadgroup) {
          const uint o = outs[k], r = first + ((o >> 11) & 3u), n = o & 2047u, place = (o >> 13) & 1023u;
          bfloat v[8]; uint left = o >> 23;
          _Pragma("clang loop unroll(full)")
          for (uint slot = 0; slot < 8u; ++slot) v[slot] = yp[(r * 8u + slot) * 2048u + n];
          while (left != 0u) {
            uint which[4]; float acc[4];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4u; ++i) {
              which[i] = left != 0u ? ctz(left) : which[i == 0u ? 0u : i - 1u];
              left &= left - (left != 0u ? 1u : 0u);
              acc[i] = tail_again(xr, w_r, sb_r, r * 8u + which[i], uint(ids[r * 8u + which[i]]) * 2048u + n, lane);
            }
            const float value = float(bfloat(qwen4_lane_sum<4>(acc, lane)));
            _Pragma("clang loop unroll(full)")
            for (ushort i = 0; i < 4u; ++i) v[which[i]] = bfloat(simd_broadcast(value, i) * float(scores[r * 8u + which[i]]));
          }
          if (lane == 0u) {
            bfloat mixed = bfloat(0.0f);
            _Pragma("clang loop unroll(full)")
            for (uint slot = 0; slot < 8u; ++slot) mixed = bfloat(float(mixed) + float(v[slot]));
            const bfloat weighted = DedupSharedSigmoid()(gate[r]) * (place < 512u ? again[place] : lower[r * 2048u + n]);
            y[r * 2048u + n] = mixed + weighted;
          }
        }
        """
    /// A lane's part of one value of the shared expert's down projection, as `closingSum` forms it. G scales for the 512 columns.
    private static let sharedAgainSource = """
        template <uint G>
        inline float shared_again(const device bfloat* x, const device uchar* codes, const device bfloat* sc, const device bfloat* bi, uint row, uint n, uint lane) {
          float2 r = 0.0f, xsum = 0.0f;
          const uint2 o = uint2(lane, lane + 32u) * 8u;
          _Pragma("clang loop unroll(full)")
          for (uint h = 0; h < 2u; ++h) {
            const float4 a = float4(*(const device bfloat4*)(x + row * 512u + o.x + 4u * h)), b = float4(*(const device bfloat4*)(x + row * 512u + o.y + 4u * h));
            const float4 c = float4(*(const device uchar4*)(codes + n * 512u + o.x + 4u * h)), d = float4(*(const device uchar4*)(codes + n * 512u + o.y + 4u * h));
            _Pragma("clang loop unroll(full)")
            for (uint q = 0; q < 4u; ++q) { const float2 v = float2(a[q], b[q]); r = fma(v, float2(c[q], d[q]), r); xsum += v; }
          }
          const uint g = n * G + lane * G / 64u, far = G / 2u;
          const float2 shift = xsum * float2(float(bi[g]), float(bi[g + far])), term = fma(float2(float(sc[g]), float(sc[g + far])), r, shift);
          return term.x + term.y;
        }

        """
    /// A lane's part of one down value, as the packets and `tail_tile` form it.
    private static let againSource = """
        inline float tail_again(const device bfloat* xr, const device uint* w_r, const device uint* sb_r, uint slot, uint row, uint lane) {
          const device bfloat4* src = (const device bfloat4*)(xr + slot * 512u + lane * 16u);
          const uint2 pw = uint2(*(const device packed_uint2*)(w_r + row * 64u + lane * 2u));
          const ushort2 pr = as_type<ushort2>(sb_r[row * 8u + (lane >> 2)]);
          float xsum = 0.0f, q = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (uint h = 0u; h < 2u; ++h) {
            const uint v = pw[h];
            const half2 da = as_type<half2>((v & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), db = as_type<half2>(((v >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
            const half2 dc = as_type<half2>(((v >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), dd = as_type<half2>(((v >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
            const bfloat4 b0 = src[2u * h], b1 = src[2u * h + 1u];
            const bfloat s0 = ((b0[0] + b0[1]) + b0[2]) + b0[3], s1 = ((b1[0] + b1[1]) + b1[2]) + b1[3];
            xsum += float(s0); xsum += float(s1);
            q += (float(b0[0]) * float(da.x) + float(b0[1]) * float(db.x) + float(b0[2]) * float(dc.x) + float(b0[3]) * float(dd.x));
            q += (float(b1[0]) * float(da.y) + float(b1[1]) * float(db.y) + float(b1[2]) * float(dc.y) + float(b1[3]) * float(dd.y));
          }
          return float(as_type<bfloat>(pr.x)) * q + xsum * float(as_type<bfloat>(pr.y));
        }

        """
    private static let sumKernel = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: false).map {
        MLXFast.metalKernel(
            name: "qwen4_accel_tail_settled_sum", inputNames: ["yp", "marks", "gate", "shared", "ids", "xr", "w_r", "sb_r", "scores"],
            outputNames: ["y"], source: sumSource, header: $0 + "\n" + againSource, ensureRowContiguous: true)
    }
    private static let closingKernel = Qwen4ExpExpertTail.wideGroupedHeader(sb20i: false).map {
        MLXFast.metalKernel(
            name: "qwen4_accel_tail_closing_sum",
            inputNames: ["yp", "marks", "gate", "lower", "opened", "upper", "hyper", "inject", "x", "w", "sc", "bi", "ids", "xr", "w_r", "sb_r", "scores"],
            outputNames: ["y"], source: closingSource, header: $0 + "\n" + againSource + sharedAgainSource + Qwen4ExpSettledQ8.absorbedSource,
            ensureRowContiguous: true)
    }
    static func closingSum(rows w: Int, groups: Int) -> Launch? {
        closingKernel?.prepare(
            template: [("G", groups)], grid: (512, w, 1), threadGroup: (32, 4, 1), outputShapes: [[w, 2048]], outputDTypes: [.bfloat16])
    }
}
