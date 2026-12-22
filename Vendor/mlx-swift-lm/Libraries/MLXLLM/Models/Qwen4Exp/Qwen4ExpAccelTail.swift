// Copyright © 2026 Eigen Labs.
//
// The routed experts' down projection for 104 and 128 rows, with the busy experts on the GPU's matrix units. It takes the
// slots as `Qwen4ExpAccelFront` cut them and gives the same bf16 values as the present packets. One launch does it all:
// the packets and the tiles, optionally interleaved. A sum of the matrix units carries an allowance for
// their order of addition; where that could change the bf16 value, the same launch adds it again in the packets' order.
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
    static let mt32Enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_MT32")
    /// From `fe3935ed` (akki-rock05): the rows pass tests a packet slot's exponents once, instead of each of the packets' 32 strips by itself.
    /// `DARKBLOOM_QWEN4_WIDE_TAIL_SLOT_TEST=0`: the strips do.
    private static let slotTest = "#define SLOT_TEST \(Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_SLOT_TEST") ? 1 : 0)\n"

    /// The rounding of the activations is held against centered codes (at most 8 instead of 15): 8 times its signed sum goes into the
    /// result. Fewer values have to be computed again. `DARKBLOOM_QWEN4_WIDE_TAIL_CENTER=0`: the codes as stored.
    static let center = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_TAIL_CENTER")

    /// What the allowance counts (`COUNTED` in the kernels). 0: the activations rounded to a grid. 1: the tiles take them as they are, and each rounding
    /// that can happen is counted (`countedSource`); on real inputs 1.3 % of the values are formed again instead of 3.0 %. It rests on what `Counted.holds`
    /// measures at load. 2: one rounding less, 0.9 %, where the packets form s q + b x in one fused step. The language allows that and does not promise
    /// it, so `Qwen4ExpWideGroupTail.stepIsFused` asks the packets at load. `DARKBLOOM_QWEN4_TAIL_COUNTED`: the highest one to try, 2.
    static let count = !interleave ? 0 : highest("DARKBLOOM_QWEN4_TAIL_COUNTED") { Counted.held }
    static func highest(_ name: String, _ holds: () -> Bool) -> Int {
        let most = Int(Qwen4ExpEnvironment.snapshot[name] ?? "") ?? 2
        return most > 0 && holds() ? min(most, 2) : 0
    }
    static let names = ["", "_counted", "_fused"]
    private static let forms = (0 ... 2).map { Form($0) }
    private struct Form: @unchecked Sendable {
        let rows: MLXFast.MLXFastKernel
        let main, retry, main32, retry32, joined: MLXFast.MLXFastKernel?
        init(_ count: Int) {
            (rows, joined) = (makeRows(count), makeJoined(count))
            (main, retry) = (makeMain(count, lists: false), makeMain(count, lists: true))
            (main32, retry32) = (makeMain32(count, lists: false), makeMain32(count, lists: true))
        }
    }

    /// `DARKBLOOM_QWEN4_ACCEL_TAIL_OPT=0` (iwantaname21, cc4a68d3): the matrix-unit tail on two SIMD groups a threadgroup, packets
    /// then tiles. Otherwise four SIMD groups a threadgroup, strips of packet and tile work interleaved.
    private static let interleave = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_ACCEL_TAIL_OPT"] != "0"

    // MARK: Tables

    /// One word for each output row and 64 columns of every layer's bank: the sum of the codes and two norms.
    struct Tables {
        private struct Entry { let w, sb, code: MLXArray }
        let columnsPerLane: Int
        let columnsPerLane32: Int?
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
            let columnsPerLane32 = (interleave && mt32Enabled) ? (try? vectorWidth32()) : nil
            return Tables(columnsPerLane: columnsPerLane, columnsPerLane32: columnsPerLane32, stream: .default, entries: entries)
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

    private static func vectorWidth32() throws -> Int? {
        let probe = MLXFast.metalKernel(
            name: "qwen4_accel_tail_layout_mt32_4", inputNames: ["x", "w"], outputNames: ["places"],
            source: """
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> X(const_cast<device bfloat*>(x), dextents<int32_t, 2>(512, 32));
                tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint*>(w), dextents<int32_t, 2>(512, 64));
                constexpr auto a = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<a, execution_simdgroups<4>> op;
                auto u = X.template slice<64, 32>(0, 0); auto v = Y.template slice<64, 64>(0, 0);
                auto y = op.template get_destination_cooperative_tensor<decltype(u), decltype(v), float>();
                op.run(u, v, y);
                for (uint16_t i = 0; i < 16; ++i) {
                  uint index = 0xffffffffu;
                  if (uint(y.get_capacity()) == 16u && y.is_valid_element(i)) {
                    const auto dest = y.get_multidimensional_index(i);
                    const uint n = uint(dest[0]), m = uint(dest[1]);
                    if (n < 64u && m < 32u) {
                      int dot = 0;
                      for (uint j = 0; j < 64u; ++j) {
                        const uint word = w[n * 64u + (j >> 3u)];
                        dot += int(float(x[m * 512u + j])) * int((word >> (4u * (j & 7u))) & 15u);
                      }
                      if (float(y[i]) == float(dot)) index = m * 64u + n;
                    }
                  }
                  places[thread_position_in_grid.x * 16u + i] = index;
                }
                """, header: Qwen4ExpAccelFront.header, ensureRowContiguous: true)
        var x = [Float](repeating: 0, count: 32 * 512)
        var w = [UInt32](repeating: 0, count: 64 * 64)
        for i in 0 ..< 64 {
            for j in 0 ..< 64 {
                if i < 32 {
                    let sign: Float = (i + j) % 3 == 0 ? -1 : 1
                    x[i * 512 + j] = sign * (j == (i % 16) * 4 ? 1_040_384 : Float(1 + (7 * j + 19 * i) % 31))
                }
                let code = i == 0 ? 15 : ((i * 13 + j * 7) & 15)
                w[i * 64 + j / 8] |= UInt32(code) << (4 * (j % 8))
            }
        }
        let inputs = [MLXArray(x, [32, 512]).asType(.bfloat16), MLXArray(w, [64, 64])]
        let out = probe(inputs, grid: (128, 1, 1), threadGroup: (128, 1, 1),
                        outputShapes: [[2048]], outputDTypes: [.uint32])
        guard out.count == 1 else { return nil }
        try checkedEval(out)
        let map = out[0].asArray(UInt32.self)
        guard map.count == 2048, Set(map).count == 2048, map.allSatisfy({ $0 < 2048 }) else { return nil }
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
        let rows, count: Int
        let prep, main: Launch
        let tables: Tables

        /// `beside`: what else to launch with the rows pass, behind the given output of it.
        func callAsFunction(
            _ xr: MLXArray, _ w: MLXArray, _ sb: MLXArray, scores: MLXArray, _ r: Qwen4ExpAccelFront.Routed, beside: ((MLXArray) -> MLXArray?)? = nil
        ) -> MLXArray? {
            guard let code = tables.lookup(w, sb) else { return nil }
            var v = r.prepared.isEmpty ? prep([xr, r.place]) : r.prepared
            guard v.count == 3 else { return nil }
            if let beside {
                guard let other = beside(v[0]) else { return nil }
                v[0] = depends(input: v[0], dependencies: [other])
            }
            Qwen4ExpServedLog.note(.tail, "matrix units and packets", (512, 2048, rows))
            return main(v + [w, sb, code, scores, xr, r.all[1]] + r.left + [r.tiles32, r.tiles16, r.count]).first
        }
    }

    static func makePlan(rows w: Int, tables: Tables, tilesFirst: Bool = false, count: Int, mt32: Bool = false) -> Plan? {
        guard enabled, Qwen4ExpAccelFront.widths.contains(w), case let form = forms[count] else { return nil }
        let s = 8 * w
        if mt32 {
            guard interleave, mt32Enabled, let vec32 = tables.columnsPerLane32,
                count == 0 || Counted.held32,
                let mk32 = w == 104 && retryLists ? form.retry32 : form.main32
            else { return nil }
            return Plan(
                rows: w, count: count,
                prep: form.rows.prepare(
                    grid: (32 * s, 1, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[s + 32, 512], [s + 32, 8, 4], [s]], outputDTypes: [.bfloat16, .float32, .uint32]),
                main: mk32.prepare(
                    template: [("VEC", tables.columnsPerLane), ("VEC32", vec32), ("TILES_FIRST", tilesFirst ? 1 : 0)],
                    grid: (128 * 4 * (s + 768), 1, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[s, 2048]], outputDTypes: [.bfloat16]),
                tables: tables)
        }
        guard let mainKernel = w == 104 && interleave && retryLists ? form.retry : form.main else { return nil }
        let threads = interleave ? 128 : 64
        return Plan(
            rows: w, count: count,
            prep: form.rows.prepare(
                grid: (32 * s, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[s + 32, 512], [s + 32, 8, 4], [s]], outputDTypes: [.bfloat16, .float32, .uint32]),
            main: mainKernel.prepare(
                template: [("VEC", tables.columnsPerLane), ("TILES_FIRST", tilesFirst ? 1 : 0)],
                grid: (threads * 4 * (s + 768), 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[s, 2048]], outputDTypes: [.bfloat16]),
            tables: tables)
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
            uint lane, uint sid, threadgroup ushort* open, threadgroup atomic_uint* tally) {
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
            #if COUNTED
            // In units of 2^-25, two for a rounding to nearest. |t|: its own, the packets' sum of the group and of two groups. |tot|: this addition; at the
            // fourth and the eighth group also the packets' sums of four groups (the second four: |tot| now and then) and of eight.
            const Real t = fma(pv, sv, as_type<float>(gx.y) * bv);
              tot[c] += t;
              run[c] += abs(sv) * (as_type<float>(gx.x) + as_type<float>(gx.z) * Real((info >> 18u) & 255u)) + abs(bv) * as_type<float>(gx.w)
                + 6.0f * abs(t) + ((g & 3) == 3 ? 6.0f : 2.0f) * abs(tot[c]);
            #else
            // The one rounding of `whole` is counted below, with the first |s|.
            const Real whole = pv + 8.0f * as_type<float>(gx.w & 0xffff0000u);
            const Real t = fma(whole, sv, as_type<float>(gx.y) * bv);
              tot[c] += t;
              run[c] += abs(sv) * (4.0f * abs(whole) + as_type<float>(gx.x) + as_type<float>(gx.z << 16u) * Real((info >> 10u) & 255u) + as_type<float>(gx.z & 0xffff0000u) * Real((info >> 18u) & 255u))
                + 2.0f * (abs(bv) * as_type<float>(gx.w << 16u) + 16.0f * abs(t));
            #endif
            }
          }
          if (sid == 0u && lane == 0u) atomic_store_explicit(tally, 0u, memory_order_relaxed);
          #ifdef TAIL_RETRY_LISTS
          uint waiting = 0u;
          #endif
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
            const Flags same = (as_type<Raw>(values) == as_type<Raw>(upper))
                && isfinite(d) && isfinite(a) && isfinite(b) && isfinite(values)
                && abs(tot[c]) > 0x1p-60f;
            device bfloat* dest = yp + uint(slot[r]) * 2048u + n0 + n;
            *(device Word*)dest = values;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < uint(VEC); ++i)
              #ifdef TAIL_RETRY_LISTS
              if (!same[i]) waiting |= 1u << (c * uint(VEC) + i);
              #else
              if (!same[i]) open[atomic_fetch_add_explicit(tally, 1u, memory_order_relaxed) & 1023u] = ushort(r * uint(NT) + n + i);
              #endif
          }
          #ifdef TAIL_RETRY_LISTS
          // One addition a lane for all its open values, which then lie next to each other. A tile has 1,024 values, so none lands past the
          // list. The high bit of the count still asks for all of them.
          if (waiting) {
            uint at = atomic_fetch_add_explicit(tally, popcount(waiting), memory_order_relaxed) & 1023u;
            for (; waiting != 0u; waiting &= waiting - 1u) {
              const uint j = ctz(waiting), c = j / uint(VEC);
              open[at++] = ushort(mi[c] * uint(NT) + ni[c] + j % uint(VEC));
            }
          }
          #endif
          threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);   // yp: an open value is written again below, by another thread
          // Four open values at a time, in the packets' order: fours, the fours of a lane, scale and bias, 32 lanes.
          const uint seen = atomic_load_explicit(tally, memory_order_relaxed);
          const bool every = (seen >> 31) != 0u;
          const uint total = every ? own * uint(NT) : seen;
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
              #ifdef TAIL_RETRY_LISTS
              const uint2 pw = *(const device uint2*)(w_r + (e * 2048u + n) * 64u + lane * 2u);
              #else
              const uint2 pw = uint2(*(const device packed_uint2*)(w_r + (e * 2048u + n) * 64u + lane * 2u));
              #endif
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
        #if COUNTED == 2
              acc[i] = fma(sc, q, xsum * bi);
        #else
              acc[i] = sc * q + xsum * bi;
        #endif
            }
            const bfloat value = bfloat(qwen4_lane_sum<4>(acc, lane));
            if (lane < 4u && k + lane < total) yp[to[lane]] = bfloat(float(value) * score[lane]);
          }
        }
        #ifdef QWEN4_TAIL_INTERLEAVE
        // 32 rows of one expert against 64 of its outputs on 4 SIMD groups (halves w_r/sb_r/code reads vs 2x MT=16).
        template<int VEC>
        inline void tail_tile32(
            const device bfloat* rounded, const device float4* grp, const device uint* w_r, const device uint* sb_r, const device uint* code,
            const device bfloat* scores, const device bfloat* xr, const device ushort* slot, device bfloat* yp, uint e, uint p0, uint own, uint n0,
            uint lane, uint sid, threadgroup ushort* open, threadgroup atomic_uint* tally) {
          constexpr int MT = 32, NT = 64; constexpr uint C = 16u;
          const uint row0 = e * 2048u + n0;
          tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rounded) + p0 * 512u, dextents<int32_t, 2>(512, MT));
          tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint*>(w_r + row0 * 64u), dextents<int32_t, 2>(512, NT));
          constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
          matmul2d<desc, execution_simdgroups<4>> op;
          auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
          auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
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
              for (uint16_t j = 0; j < VEC; ++j) pv[j] = il[VEC * c + j];
              #if COUNTED
              const Real t = fma(pv, sv, as_type<float>(gx.y) * bv);
              tot[c] += t;
              run[c] += abs(sv) * (as_type<float>(gx.x) + as_type<float>(gx.z) * Real((info >> 18u) & 255u)) + abs(bv) * as_type<float>(gx.w)
                + 6.0f * abs(t) + ((g & 3) == 3 ? 6.0f : 2.0f) * abs(tot[c]);
              #else
              const Real whole = pv + 8.0f * as_type<float>(gx.w & 0xffff0000u);
              const Real t = fma(whole, sv, as_type<float>(gx.y) * bv);
              tot[c] += t;
              run[c] += abs(sv) * (4.0f * abs(whole) + as_type<float>(gx.x) + as_type<float>(gx.z << 16u) * Real((info >> 10u) & 255u) + as_type<float>(gx.z & 0xffff0000u) * Real((info >> 18u) & 255u))
                + 2.0f * (abs(bv) * as_type<float>(gx.w << 16u) + 16.0f * abs(t));
              #endif
            }
          }
          if (sid == 0u && lane == 0u) atomic_store_explicit(tally, 0u, memory_order_relaxed);
          #ifdef TAIL_RETRY_LISTS
          uint waiting = 0u;
          #endif
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (!placed) atomic_fetch_or_explicit(tally, 1u << 31, memory_order_relaxed);
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / VEC; ++c) {
            const uint r = mi[c], n = ni[c];
            if (!placed || r >= own) continue;
            const Real d = ((1.0f + 0x1p-6f) * 0x1p-25f) * run[c];
            const Word a = Word(tot[c] - d), b = Word(tot[c] + d);
            const float score = float(scores[slot[r]]);
            const Word values = Word(Real(a) * score);
            const Word upper = Word(Real(b) * score);
            using Raw = vec<ushort, VEC>;
            const Flags same = (as_type<Raw>(values) == as_type<Raw>(upper))
                && isfinite(d) && isfinite(a) && isfinite(b) && isfinite(values)
                && abs(tot[c]) > 0x1p-60f;
            device bfloat* dest = yp + uint(slot[r]) * 2048u + n0 + n;
            *(device Word*)dest = values;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < uint(VEC); ++i)
              #ifdef TAIL_RETRY_LISTS
              if (!same[i]) waiting |= 1u << (c * uint(VEC) + i);
              #else
              if (!same[i]) open[atomic_fetch_add_explicit(tally, 1u, memory_order_relaxed) & 2047u] = ushort(r * uint(NT) + n + i);
              #endif
          }
          #ifdef TAIL_RETRY_LISTS
          if (waiting) {
            uint at = atomic_fetch_add_explicit(tally, popcount(waiting), memory_order_relaxed) & 2047u;
            for (; waiting != 0u; waiting &= waiting - 1u) {
              const uint j = ctz(waiting), c = j / uint(VEC);
              open[at++] = ushort(mi[c] * uint(NT) + ni[c] + j % uint(VEC));
            }
          }
          #endif
          threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
          const uint seen = atomic_load_explicit(tally, memory_order_relaxed);
          const bool every = (seen >> 31) != 0u;
          const uint total = every ? own * uint(NT) : seen;
          _Pragma("clang loop unroll(disable)")
          for (uint k = sid * 4u; k < total; k += 16u) {
            float acc[4]; uint to[4]; float score[4];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4u; ++i) {
              const uint at = min(k + i, total - 1u), id = every ? at : uint(open[at]), sl = slot[id / uint(NT)], n = n0 + id % uint(NT);
              to[i] = sl * 2048u + n; score[i] = float(scores[sl]);
              const device bfloat4* src = (const device bfloat4*)(xr + sl * 512u + lane * 16u);
              #ifdef TAIL_RETRY_LISTS
              const uint2 pw = *(const device uint2*)(w_r + (e * 2048u + n) * 64u + lane * 2u);
              #else
              const uint2 pw = uint2(*(const device packed_uint2*)(w_r + (e * 2048u + n) * 64u + lane * 2u));
              #endif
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
        #if COUNTED == 2
              acc[i] = fma(sc, q, xsum * bi);
        #else
              acc[i] = sc * q + xsum * bi;
        #endif
            }
            const bfloat value = bfloat(qwen4_lane_sum<4>(acc, lane));
            if (lane < 4u && k + lane < total) yp[to[lane]] = bfloat(float(value) * score[lane]);
          }
        }
        #endif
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
        #if COUNTED

        """ + countedSource + """

        #else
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
        #endif
        """
    /// Behind `rowsSource`'s first lines: x as it is, and by group of 64 columns the factors of the allowance: of |s|, the sum of x, of |s| times the norm
    /// of c + b / s, of |b|.
    /// A sum of products x c in any order: an addition that rounds at spacing v uses up a value that is no multiple of v, for its result is one, and
    /// additions at other spacings make no new ones. So at most as many round at v as there are products off v's grid, and each loses v / 2 at most. The
    /// largest v is that of 15 times the larger side; all smaller ones together lose no more than the next one would alone, twice.
    private static let countedSource = """
        float sum = 0.0f, l1 = 0.0f, sq = 0.0f, big = 0.0f, plus = 0.0f, minus = 0.0f; ushort4 key[4];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
          const bfloat4 v = src[j];
          ((device bfloat4*)(rounded + q * 512u + lane * 16u))[j] = v;
          const bfloat s4 = ((v[0] + v[1]) + v[2]) + v[3];
          sum += float(s4);                                   // the packets' own sum of 16, in its order and types
          const float4 x = float4(v), a = abs(x), p = max(x, 0.0f), n = max(-x, 0.0f);
          plus += (p.x + p.y) + (p.z + p.w); minus += (n.x + n.y) + (n.z + n.w);
          l1 += (a.x + a.y) + (a.z + a.w); sq += dot(a, a);
          big = max(big, max(max(a.x, a.y), max(a.z, a.w)));
          const ushort4 bits = as_type<ushort4>(v) & ushort4(0x7fff);   // x, and so x c, is a multiple of 2^(key - 134)
          key[j] = select((bits >> ushort4(7)) + ctz(bits | ushort4(0x80)), ushort4(0x7000), bits == ushort4(0));
        }
        const float m = quad_max(big), up = 1.0f + 0x1p-9f;
        const bool usable = m == 0.0f || (m > 0x1p-40f && m < 0x1p60f);
        // Once for a lane's 16 products as the packets add them, once for the 64 of the matrix units. 2^(el - 150), 2^(eg - 150): the largest spacings.
        const uint el = as_type<uint>(max(plus, minus) * (15.0f * (1.0f + 0x1p-10f))) >> 23u;
        const uint eg = as_type<uint>(max(quad_sum(plus), quad_sum(minus)) * (15.0f * (1.0f + 0x1p-10f))) >> 23u;
        ushort4 cl = ushort4(0), cg = ushort4(0);
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
          cl += select(ushort4(0), ushort4(1), key[j] + ushort4(16) < ushort4(el)) + select(ushort4(0), ushort4(1), key[j] + ushort4(17) < ushort4(el));
          cg += select(ushort4(0), ushort4(1), key[j] + ushort4(16) < ushort4(eg)) + select(ushort4(0), ushort4(1), key[j] + ushort4(17) < ushort4(eg));
        }
        const uint nl = uint(cl.x + cl.y + cl.z + cl.w), ng = uint(cg.x + cg.y + cg.z + cg.w);
        const float err = (2.0f * (quad_sum(nl == 0u ? 0.0f : float(nl) * as_type<float>(el << 23u))
          + quad_sum(ng == 0u ? 0.0f : float(ng) * as_type<float>(eg << 23u))) + 0x1p-46f) * up;
        // The sum of x, two additions deep, whichever lane reads it, and what each of them loses.
        const float o1 = quad_shuffle_xor(sum, 1), s1 = sum + o1, t1 = s1 - sum, lost1 = abs((sum - (s1 - t1)) + (o1 - t1));
        const float o2 = quad_shuffle_xor(s1, 2), x4 = s1 + o2, t2 = x4 - s1, lost2 = abs((s1 - (x4 - t2)) + (o2 - t2));
        // Of |b|: a lane's sum once (not where the step is fused), once more where its product with b (8 bits) can round, three times what its own bf16 additions lost; the same for
        // the group's product; what the two additions above lost.
        const float off = abs(sum - (plus - minus)) + 0x1p-18f * l1;
        const float beta = quad_sum((COUNTED == 2 ? 0.0f : abs(sum)) + ((as_type<uint>(sum) & 255u) != 0u ? abs(sum) : 0.0f) + 3.0f * off)
          + ((as_type<uint>(x4) & 255u) != 0u ? abs(x4) : 0.0f) + (quad_sum(lost1) + lost2) * 0x1p24f;
        const float norm = (COUNTED == 2 ? 2.0f : 3.0f) * sqrt(quad_sum(sq)) * up;    // here, with all four lanes: behind the `if` a quad has only one
        // NaN: every value is computed again.
        if ((lane & 3u) == 0u) ((device float4*)grp)[q * 8u + (lane >> 2u)] = float4(err, usable ? x4 : NAN, norm, 2.0f * beta * up);
        """
    private static func makeRows(_ count: Int) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "qwen4_accel_tail_rows" + names[count], inputNames: ["xr", "place"], outputNames: ["rounded", "grp", "unsafeSlot"],
            source: rowsSource, header: "using namespace metal;\n" + slotTest + rowsHeader(count) + "\n", ensureRowContiguous: true)
    }
    /// The front's last launch where its tiles close (`Qwen4ExpAccelFront.Closing.finish`) with the rows pass behind it: a SIMD group has a slot's
    /// 512 values from the packets or the tiles, writes them, and goes on with them. Outputs: `finish`'s, then the rows pass's three.
    /// `DARKBLOOM_QWEN4_FRONT_JOINS_TAIL_ROWS=0`: two launches.
    static func joinedRows(rows w: Int, count: Int) -> Launch? {
        guard Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_FRONT_JOINS_TAIL_ROWS"] != "0", let joinedKernel = forms[count].joined else { return nil }
        let s = 8 * w
        return joinedKernel.prepare(
            grid: (32 * s, 1, 1), threadGroup: (128, 1, 1), outputShapes: [[s, 512], [s + 32, 512], [s + 32, 8, 4], [s]],
            outputDTypes: [.bfloat16, .bfloat16, .float32, .uint32])
    }
    private static func makeJoined(_ count: Int) -> MLXFast.MLXFastKernel? {
        var text = rowsSource
        for (from, to) in [
            ("const uint pl = place[slot];\n", """
                const uint pl = place[slot], fp = front_place[slot];
                bfloat4 held[4];
                if ((fp >> 31) == 0u) {
                  _Pragma("clang loop unroll(full)")
                  for (uint k = 0; k < 4u; ++k) held[k] = ((const device bfloat4*)(packed + slot * 512u + lane * 16u))[k];
                } else {
                  const device bfloat4* gate = (const device bfloat4*)(tiled + (fp & 0xffffu) * 1024u + lane * 16u);
                  _Pragma("clang loop unroll(full)")
                  for (uint k = 0; k < 4u; ++k) {
                    const bfloat4 a = gate[k], b = gate[k + 128u];
                    _Pragma("clang loop unroll(full)")
                    for (uint c = 0; c < 4u; ++c) {
                      const bfloat sv = accel_front_sigmoid(a[c]);
                      const bfloat v = a[c] * sv;
                      held[k][c] = v * b[c];
                    }
                  }
                }
                _Pragma("clang loop unroll(full)")
                for (uint k = 0; k < 4u; ++k) ((device bfloat4*)(y + slot * 512u + lane * 16u))[k] = held[k];

                """),
            ("const device ushort4* p = (const device ushort4*)(xr + slot * 512u + lane * 16u);",
             "ushort4 p[4]; _Pragma(\"clang loop unroll(full)\") for (uint k = 0; k < 4u; ++k) p[k] = as_type<ushort4>(held[k]);"),
            ("const device bfloat4* src = (const device bfloat4*)(xr + slot * 512u + lane * 16u);", "const thread bfloat4* src = held;"),
        ] {
            guard text.components(separatedBy: from).count == 2 else { return nil }
            text = text.replacingOccurrences(of: from, with: to)
        }
        return MLXFast.metalKernel(
            name: "qwen4_accel_front_finish_tail_rows" + names[count], inputNames: ["front_place", "packed", "tiled", "place"],
            outputNames: ["y", "rounded", "grp", "unsafeSlot"], source: text,
            header: Qwen4ExpAccelFront.header + "\n" + slotTest + rowsHeader(count) + "\n", ensureRowContiguous: true)
    }
    private static func rowsHeader(_ count: Int) -> String {
        """
        #define TAIL_UP16(v) ushort((as_type<uint>(v) + 0xffffu) >> 16)
        """ + "\n#define SIDES \(Qwen4ExpAccelFront.sides)\n#define CENTER \(center)\n#define COUNTED \(count)\n"
    }

    /// Load only. What the counted allowance takes from the hardware: that the matrix units form the products exactly and round every addition to nearest
    /// (`Qwen4ExpAccelQ8.checkNearest`, for this shape), and that the shader's additions, products and fused ones do. Then the count itself, on inputs made to round (`hardRows`).
    enum Counted {
        /// Activations for S slots, by group of 64 columns: exponents 30 apart in a lane; pairs that cancel; one large value and many beside half a
        /// spacing of its products; zeros of both signs and denormals; all alike and full; one sign; ordinary. Every eighth slot is at an end of the range, for
        /// its values would hide the others.
        static func hardRows(_ slots: Int) -> MLXArray {
            var seed: UInt32 = 1_221, bits = [UInt16](repeating: 0, count: slots * 512)
            func next(_ n: Int) -> Int { seed = seed &* 1_664_525 &+ 1_013_904_223; return Int(seed >> 8) % n }
            func value(_ e: Int, _ mantissa: Int) -> UInt16 { UInt16(next(2) << 15 | (127 + e) << 7 | mantissa) }
            for group in 0 ..< slots * 8 {
                let slot = group / 8, wild = slot % 8 == 3, large = next(64), kind = wild ? 4 : [0, 1, 2, 3, 5, 6, 7][(slot * 5 + group) % 7], sign = UInt16(next(2) << 15)
                for c in 0 ..< 64 {
                    let v: UInt16
                    switch kind {
                    case 0: v = value(-next(30), next(128))
                    case 1: v = c % 2 == 1 && next(16) != 0 ? bits[group * 64 + c - 1] ^ 0x8000 : value(next(3), next(128))
                    case 2: v = c == large ? value(0, 127 - next(2)) : value(-17 - next(6), [0, 0, 1, 127, 64][next(5)])
                    case 3: v = c == large && group % 3 != 0 ? value(-next(40), next(128)) : UInt16(next(2) << 15 | (next(2) == 0 ? 0 : next(128)))
                    case 4: v = c == large ? value(slot % 16 == 3 ? 59 : -39, next(128)) : value((slot % 16 == 3 ? 58 : -39) - next(40), next(128))
                    case 5: v = sign | UInt16(127 << 7 | 127)
                    case 6: v = sign | (value(-next(12), next(128)) & 0x7fff)
                    default: v = value(-next(4), next(128))
                    }
                    bits[group * 64 + c] = v
                }
            }
            return MLXArray(bits, [slots, 512]).view(dtype: .bfloat16)
        }

        /// The counted rows pass over S slots, each at its own place.
        static func rows(_ x: MLXArray, _ slots: Int, _ count: Int) -> [MLXArray] {
            makeRows(count)(
                [x, MLXArray((0 ..< UInt32(slots)).map { $0 | 1 << 31 })], grid: (32 * slots, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[slots, 512], [slots, 8, 4], [slots]], outputDTypes: [.bfloat16, .float32, .uint32])
        }
        /// One line in the load's log for a refusal: the grid serves then.
        static func no(_ test: String, _ at: Int, _ have: Float, _ want: Double) -> Bool {
            FileHandle.standardError.write(Data("[qwen4-counted] refused by \(test) at \(at): \(have), wanted \(want)\n".utf8))
            return false
        }
        static let held = holds()
        static let held32 = held && Qwen4ExpAccelQ8.checkNearest(32, 64, 64, 4, nibbles: true)
        private static func holds() -> Bool {
            guard Qwen4ExpAccelQ8.checkNearest(16, 64, 64, 4, nibbles: true) else { return no("rounding to nearest", 0, 0, 0) }
            let slots = 64
            let sums = MLXFast.metalKernel(
                name: "qwen4_accel_tail_counted_check", inputNames: ["x", "w"], outputNames: ["units", "lanes", "products", "fused"], source: """
                const uint tile = threadgroup_position_in_grid.x >> 3u, g = threadgroup_position_in_grid.x & 7u;
                const uint sid = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> X(const_cast<device bfloat*>(x) + tile * 8192u, dextents<int32_t, 2>(512, 16));
                tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint*>(w + tile * 4096u), dextents<int32_t, 2>(512, 64));
                constexpr auto d = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<d, execution_simdgroups<4>> op;
                auto a = X.template slice<64, 16>(int(g) * 64, 0); auto b = Y.template slice<64, 64>(int(g) * 64, 0);
                auto y = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
                op.run(a, b, y);
                for (uint16_t j = 0; j < y.get_capacity(); ++j) if (y.is_valid_element(j)) {
                  const auto at = y.get_multidimensional_index(j);
                  const uint z = ((tile * 16u + uint(at[1])) * 8u + g) * 64u + uint(at[0]);
                  const float p = y[j], o = as_type<float>(0x3f800000u + z * 40503u % 8388608u), r = float(as_type<bfloat>(ushort(0x3d00u + z % 509u)));
                  units[z] = p; products[z] = o * p; fused[z] = fma(p, r, o * r);
                }
                for (uint m = 0; m < 16u; ++m) for (uint n = sid * 8u + (lane >> 2u); n < 64u; n += 32u) {
                  const uint c = g * 64u + (lane & 3u) * 16u; float q = 0.0f;
                  for (uint i = 0; i < 16u; i += 4u) {
                    const bfloat4 v = *(const device bfloat4*)(x + (tile * 16u + m) * 512u + c + i);
                    const uint4 k = (uint4(w[(tile * 64u + n) * 64u + (c + i) / 8u]) >> (uint4(0, 4, 8, 12) + 4u * (i & 4u))) & 15u;
                    q += float(v[0]) * float(k[0]) + float(v[1]) * float(k[1]) + float(v[2]) * float(k[2]) + float(v[3]) * float(k[3]);
                  }
                  lanes[(((tile * 16u + m) * 8u + g) * 64u + n) * 4u + (lane & 3u)] = q;
                }
                """, header: Qwen4ExpAccelFront.header, ensureRowContiguous: true)
            return (try? withError { fault -> Bool in
                var seed: UInt32 = 77, code = [UInt32](repeating: 0, count: slots * 4 * 64)
                for i in code.indices {
                    seed = seed &* 1_664_525 &+ 1_013_904_223
                    let high = seed >> 16
                    seed = seed &* 1_664_525 &+ 1_013_904_223
                    code[i] = [UInt32.max, 0x1111_1111, high << 16 | seed >> 16][min(i / 64 % 16, 2)]
                }
                let x = hardRows(slots), w = MLXArray(code, [slots * 4, 64])
                let rows = Self.rows(x, slots, 1), less = Self.rows(x, slots, 2)
                let out = sums([x, w], grid: (128 * 8 * slots / 16, 1, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[slots * 512], [slots * 2048], [slots * 512], [slots * 512]], outputDTypes: [.float32, .float32, .float32, .float32])
                guard rows.count == 3, less.count == 3, out.count == 4 else { return false }
                let values = x.asType(.float32)
                try checkedEval(rows + less + out + [values])
                try fault.check()
                let v = values.asArray(Float.self), grp = rows[1].asArray(Float.self), units = out[0].asArray(Float.self), lanes = out[1].asArray(Float.self)
                let products = out[2].asArray(Float.self), fused = out[3].asArray(Float.self)
                var told = 0
                func near(_ x: Float) -> Float { Float(bitPattern: (x.bitPattern + 0x7fff + (x.bitPattern >> 16 & 1)) & 0xffff_0000) }  // to bf16, ties to even
                // The factors of the norm and of |b| against all 64 values of a group: a lane left out would show. 2^-100: the shader's denormals are 0,
                // and the allowance has 2^-46 for them (`err`).
                for (count, grp) in [(1, grp), (2, less[1].asArray(Float.self))] {
                    for group in 0 ..< slots * 8 where !grp[group * 4 + 1].isNaN {
                        let x = v[group * 64 ..< group * 64 + 64].map(Double.init), norm = Double(4 - count) * x.reduce(0, { $0 + $1 * $1 }).squareRoot()
                        var bias = 0.0
                        for lane in 0 ..< 4 {
                            var sum: Float = 0
                            for c in stride(from: group * 64 + lane * 16, to: group * 64 + lane * 16 + 16, by: 4) { sum += near(near(near(v[c] + v[c + 1]) + v[c + 2]) + v[c + 3]) }
                            let exact: Double = x[lane * 16 ..< lane * 16 + 16].reduce(0, +), size = Double(abs(sum))
                            bias += 3 * abs(Double(sum) - exact) + (count == 1 ? size : 0) + (sum.bitPattern & 255 != 0 ? size : 0)
                        }
                        guard Double(grp[group * 4 + 2]) >= norm - 0x1p-100 else { return no("norm \(count)", group, grp[group * 4 + 2], norm) }
                        guard Double(grp[group * 4 + 3]) >= 2 * bias - 0x1p-100 else { return no("bias \(count)", group, grp[group * 4 + 3], 2 * bias) }
                    }
                }
                for group in 0 ..< slots * 8 { for n in 0 ..< 64 {
                    let row = (group / 128 * 64 + n) * 64 + group % 8 * 8, at = group * 64 + n
                    let o = Float(bitPattern: 0x3f80_0000 + UInt32(at) * 40503 % 8_388_608), r = Float(bitPattern: UInt32(0x3d00 + at % 509) << 16)
                    guard abs(units[at]) < 0x1p-100 || products[at] == o * units[at] else { return no("product", group, products[at], Double(o * units[at])) }
                    let step = (o * r).addingProduct(units[at], r)
                    guard abs(units[at]) < 0x1p-100 || fused[at] == step else { return no("fused product", group, fused[at], Double(step)) }
                    var truth = 0.0, lost = 0.0, largest: Float = 0
                    for l in 0 ..< 4 {
                        var exact = 0.0, q: Float = 0
                        for i in 0 ..< 4 {
                            var four: Float = 0
                            for j in 0 ..< 4 {
                                let c = l * 16 + i * 4 + j, k = Float(code[row + c / 8] >> UInt32(4 * (c % 8)) & 15), p = v[group * 64 + c] * k
                                four += p
                                exact += Double(p)
                                largest = max(largest, abs(v[group * 64 + c]))
                            }
                            q += four
                        }
                        // The shader's additions; denormals may go.
                        guard abs(Double(lanes[at * 4 + l]) - Double(q)) <= 0x1p-110 else { return no("a lane's sum", group, lanes[at * 4 + l], Double(q)) }
                        lost += abs(Double(lanes[at * 4 + l]) - exact)
                        truth += exact
                    }
                    if grp[group * 4 + 1].isNaN {  // outside the range: every value is formed again
                        guard largest > 0, largest <= 0x1p-40 else { return no("range", group, largest, 0x1p-40) }
                        continue
                    }
                    lost += abs(Double(units[at]) - truth)
                    guard lost <= Double(grp[group * 4]) * 0x1p-25 else { return no("sums' loss", group, grp[group * 4], lost * 0x1p25) }
                    if lost > 0 { told += 1 }
                } }
                return told > slots * 8 * 64 / 8 || no("sums that round", 0, Float(told), Double(slots * 8 * 64 / 8))
            }) ?? no("the launches", 0, 0, 0)
        }
    }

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
          d.x & 255u, (d.y & 0xffffu) + skip, min(16u, (d.y >> 16u) - skip), part * 64u, lane, sid, open, &tally);
        """
    /// From `32cabb39` (akki-rock05), at 104 rows: a lane lists all its open values with one addition to the shared count instead of one for each.
    /// The same values are formed again in the same way. `DARKBLOOM_QWEN4_TAIL_RETRY_LISTS=0`: one addition a value.
    private static let retryLists = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_TAIL_RETRY_LISTS")
    private static let mainSource32: String = {
        var s = mainSource
        s = s.replacingOccurrences(of: "wide = 2u * tile_count[0]", with: "wide = tile_count[0]")
        let oldTail = """
        const uint tile = tat >> 5u, part = tat & 31u, skip = tile < wide ? 16u * (tile & 1u) : 0u;
        threadgroup ushort open[1024]; threadgroup atomic_uint tally;
        const device uint2* list = (const device uint2*)(tile < wide ? tiles32 : tiles16);
        const uint2 d = list[tile < wide ? tile >> 1u : tile - wide];           // expert | its first packet << 8, first place | rows << 16
        tail_tile<VEC>(rounded, (const device float4*)grp, w_r, sb_r, code, scores, xr, (const device ushort*)slots + 4u * (d.x >> 8u) + skip, yp,
          d.x & 255u, (d.y & 0xffffu) + skip, min(16u, (d.y >> 16u) - skip), part * 64u, lane, sid, open, &tally);
        """
        let newTail = """
        const uint tile = tat >> 5u, part = tat & 31u;
        threadgroup ushort open[2048]; threadgroup atomic_uint tally;
        if (tile < wide) {
          const uint2 d = ((const device uint2*)tiles32)[tile];
          tail_tile32<VEC32>(rounded, (const device float4*)grp, w_r, sb_r, code, scores, xr, (const device ushort*)slots + 4u * (d.x >> 8u), yp,
            d.x & 255u, d.y & 0xffffu, min(32u, d.y >> 16u), part * 64u, lane, sid, open, &tally);
        } else {
          const uint2 d = ((const device uint2*)tiles16)[tile - wide];
          tail_tile<VEC>(rounded, (const device float4*)grp, w_r, sb_r, code, scores, xr, (const device ushort*)slots + 4u * (d.x >> 8u), yp,
            d.x & 255u, d.y & 0xffffu, min(16u, d.y >> 16u), part * 64u, lane, sid, open, &tally);
        }
        """
        precondition(s.contains(oldTail), "mainSource32 anchor mismatch")
        return s.replacingOccurrences(of: oldTail, with: newTail)
    }()
    private static func makeMain(_ count: Int, lists: Bool) -> MLXFast.MLXFastKernel? {
        header.map {
            MLXFast.metalKernel(
                name: (lists ? "qwen4_accel_tail_retry_lists" : interleave ? "qwen4_accel_tail_interleave" : "qwen4_accel_tail_main") + names[count],
                inputNames: [
                    "rounded", "grp", "unsafeSlot", "w_r", "sb_r", "code", "scores", "xr", "slots", "jobs2", "slots2", "count2",
                    "tiles32", "tiles16", "tile_count",
                ],
                outputNames: ["yp"], source: mainSource,
                header: (lists ? "#define TAIL_RETRY_LISTS 1\n" : "") + "#define COUNTED \(count)\n" + $0, ensureRowContiguous: true)
        }
    }
    private static func makeMain32(_ count: Int, lists: Bool) -> MLXFast.MLXFastKernel? {
        guard interleave else { return nil }
        return header.map {
            MLXFast.metalKernel(
                name: (lists ? "qwen4_accel_tail_retry_lists_mt32" : "qwen4_accel_tail_interleave_mt32") + names[count],
                inputNames: [
                    "rounded", "grp", "unsafeSlot", "w_r", "sb_r", "code", "scores", "xr", "slots", "jobs2", "slots2", "count2",
                    "tiles32", "tiles16", "tile_count",
                ],
                outputNames: ["yp"], source: mainSource32,
                header: (lists ? "#define TAIL_RETRY_LISTS 1\n" : "") + "#define COUNTED \(count)\n" + $0, ensureRowContiguous: true)
        }
    }
}
