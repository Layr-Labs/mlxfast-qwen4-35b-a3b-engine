// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0
//
// Prefill MoE persistent-accumulator look-ahead (`up=3ec`, `down=1ec`) for
// `Qwen4ExpPrefillMoERegFast`: keeps NAX cooperative-tensor accumulators
// (`c0`, `c1`) resident across the K loop, prefetches 4-bit weight tiles
// `kAhead` 64-deep steps early via coalesced `packed_uint4` loads (`if (i < K_it)`
// prologue guard), prefetches activations early before weight unpack (`e`),
// and specializes compile-time `constexpr N, K` (`c`).
// Preserves `REG_FAST`'s exact `matmul2d_descriptor(16, 32, 16, false, true, true,
// multiply_accumulate)` MMA chain and K order -> 0-ULP bit-exact, 0 B spill, 0 B TGP.
// Load-time 0-ULP checked against `REG_FAST` across all 3 routes and raced
// (`trials: 24`, both `skewed` and `random`) against the active incumbent before serving.
// Kill: `DARKBLOOM_QWEN4_PFMOE_AHEAD=0` (or `.._AHEAD_UP=0`, `.._AHEAD_DOWN=0`).

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPrefillMoEAhead {
    struct Spec: Sendable {
        let ahead: Int
        let early: Bool
        var name: String { "\(ahead)\(early ? "e" : "")c" }
    }

    static let master = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_AHEAD")

    private static func parse(_ key: String, _ fallback: String) -> Spec? {
        guard master else { return nil }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_" + key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        var s = (raw == nil || raw!.isEmpty) ? fallback : raw!
        if ["0", "false", "off", "no"].contains(s) { return nil }
        if s.hasSuffix("c") { s.removeLast() }
        let early = s.hasSuffix("e")
        if early { s.removeLast() }
        guard let kAhead = Int(s), (1 ... 3).contains(kAhead) else {
            log("\(key): unsupported spec '\(raw ?? fallback)'")
            return nil
        }
        return Spec(ahead: kAhead, early: early)
    }

    private static let up = parse("PFMOE_AHEAD_UP", "3ec")
    private static let down = parse("PFMOE_AHEAD_DOWN", "1ec")

    private static let lock = NSLock()
    nonisolated(unsafe) private static var served: (up: Bool, down: Bool) = (false, false)
    nonisolated(unsafe) private static var trial: (up: Bool, down: Bool) = (false, false)

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-pfmoe-ahead] \(message)\n".utf8))
    }

    static func disable() {
        lock.withLock {
            served = (false, false)
            trial = (false, false)
        }
    }

    static func begin() {
        lock.withLock {
            served = (false, false)
            trial = (up != nil, down != nil)
        }
    }

    /// 0-ULP bit comparison against `want` (`REG_FAST` / register kernel) on one route & bank.
    static func compare(
        _ want: MLXArray, x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        bank: Qwen4ExpSparseMoePrefill.Bank, gateUp: Bool
    ) {
        guard let spec = gateUp ? up : down, lock.withLock({ gateUp ? trial.up : trial.down })
        else { return }
        let same = (try? withError { fault -> Bool in
            let got = run(
                spec, x: x, sorted: sorted, rowMap: rowMap, weight: bank.weight,
                scales: bank.scales, biases: bank.biases, gateUp: gateUp)
            try fault.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(want, got)
            return want.shape == got.shape && Qwen4ExpPrefillMoE.sameBits(want, got)
        }) ?? false
        if !same {
            lock.withLock { if gateUp { trial.up = false } else { trial.down = false } }
        }
    }

    struct RaceProbe {
        let routeName: String
        let gateUp: Bool
        let x: MLXArray
        let sorted: Qwen4ExpPrefillMoE.Sorted
        let rowMap: MLXArray?
        let bank: Qwen4ExpSparseMoePrefill.Bank
    }

    /// Race each bit-verified ahead kernel (`trials: 24, cutoff: 0.99`) against the active
    /// dense incumbent on EVERY provided route (`random` AND `skewed`); requires winning all.
    static func finish(_ ok: Bool, probes: [RaceProbe]) {
        guard ok, master else {
            lock.withLock { served = (false, false) }
            return
        }
        var winUp = false
        var winDown = false
        for gateUp in [true, false] {
            guard let spec = gateUp ? up : down,
                lock.withLock({ gateUp ? trial.up : trial.down })
            else { continue }
            var stageProbes = [RaceProbe]()
            for p in probes where p.gateUp == gateUp { stageProbes.append(p) }
            guard !stageProbes.isEmpty else { continue }
            var allWon = true
            for probe in stageProbes {
                let cutoff = probe.routeName == "skewed" ? 0.99 : 0.995
                let label = "pfmoe-ahead \(gateUp ? "up" : "down") \(spec.name) \(probe.routeName)"
                let won: Bool = (try? withError { fault -> Bool in
                    let faster = try Qwen4ExpKernelChoice.preferAlternative(
                        label, outputs: 1, trials: 24, cutoff: cutoff
                    ) { alternate, _ in
                        let y: MLXArray
                        if alternate {
                            y = run(
                                spec, x: probe.x, sorted: probe.sorted, rowMap: probe.rowMap,
                                weight: probe.bank.weight, scales: probe.bank.scales,
                                biases: probe.bank.biases, gateUp: gateUp)
                        } else if let formY = Qwen4ExpPromptExpertForms.launch(
                            x: probe.x, sorted: probe.sorted, rowMap: probe.rowMap,
                            weight: probe.bank.weight, scales: probe.bank.scales,
                            biases: probe.bank.biases, gateUp: gateUp)
                        {
                            y = formY
                        } else {
                            y = Qwen4ExpPrefillMoERegFast.launch(
                                x: probe.x, sorted: probe.sorted, rowMap: probe.rowMap,
                                weight: probe.bank.weight, scales: probe.bank.scales,
                                biases: probe.bank.biases, swiGLU: gateUp, tileMajor: false)
                        }
                        try fault.check()
                        return [y]
                    }
                    try fault.check()
                    return faster
                }) ?? false
                if !won {
                    allWon = false
                    break
                }
            }
            if gateUp { winUp = allWon } else { winDown = allWon }
            log("\(gateUp ? "up" : "down") \(spec.name): bit-exact, \(allWon ? "won all routes (used)" : "kept incumbent")")
        }
        for (name, spec, passed) in [
            ("up", up, lock.withLock { trial.up }),
            ("down", down, lock.withLock { trial.down }),
        ] where spec != nil && !passed {
            log("\(name) \(spec!.name): DIFFERENT or failed, off")
        }
        lock.withLock { served = (winUp, winDown) }
    }

    static func launch(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool
    ) -> MLXArray? {
        guard let spec = gateUp ? up : down, lock.withLock({ gateUp ? served.up : served.down })
        else { return nil }
        return run(
            spec, x: x, sorted: sorted, rowMap: rowMap, weight: weight, scales: scales,
            biases: biases, gateUp: gateUp)
    }

    private static func run(
        _ spec: Spec, x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool
    ) -> MLXArray {
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        let gx = 8
        let groups = (sorted.maxTiles + gx - 1) / gx * (n / 64)
        return kernel(
            [x.reshaped([-1, k]), weight, scales, biases, sorted.tiles, sorted.tileCount, rowMap ?? sorted.ids],
            template: [
                ("T", x.dtype), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
                ("N_C", n), ("K_C", k), ("AHEAD", spec.ahead), ("EARLY", spec.early), ("GX", gx),
            ],
            grid: (gx * 32, groups * 2, 1), threadGroup: (32, 2, 1),
            outputShapes: [[sorted.ids.size, 1, gateUp ? n / 2 : n]], outputDTypes: [x.dtype])[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_ahead_nax",
        inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
        outputNames: ["y"],
        source: source,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
        ensureRowContiguous: true)

    private static let source = """
qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, AHEAD, EARLY, GX>(
  x, w, scales, biases, tiles, tile_count, row_map, y,
  threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

    private static let header = #"""
using namespace metal;
using namespace mlx::steel;
namespace qwen4_ahead {
STEEL_CONST int kBN = 64, kBK = 64, kGS = 64;
STEEL_CONST short kSM = 32, kSN = 32, kTM = 2;

METAL_FUNC ushort4 transpose_packs(uint2 raw, uint lane) {
  const bool high = (lane & 8u) != 0, odd = (lane & 1u) != 0;
  const uint other = simd_shuffle_xor(high ? raw.x : raw.y, ushort(8));
  const ushort2 lo = as_type<ushort2>(high ? other : raw.x);
  const ushort2 hi = as_type<ushort2>(high ? raw.y : other);
  const ushort2 send = odd ? ushort2(lo.x, hi.x) : ushort2(lo.y, hi.y);
  const ushort2 recv = as_type<ushort2>(simd_shuffle_xor(as_type<uint>(send), ushort(1)));
  return odd ? ushort4(recv.x, lo.y, recv.y, hi.y) : ushort4(lo.x, recv.x, hi.x, recv.y);
}
struct Qwen4NAXSigmoid {
  template <typename T> T operator()(T x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
struct Qwen4NAXMultiply { template <typename T> T operator()(T x, T y) thread { return x * y; } };

template <typename T> struct WeightSlot { uint4 r0, r1; T s, b; };

template <typename T, bool EPI, int N_C, int K_C>
struct AheadLoader {
  const device uint32_t* src;
  const device T* scales;
  const device T* biases;
  METAL_FUNC AheadLoader(
      const device uint32_t* w, const device T* sc, const device T* bi,
      const uint expert, const int col_block, const uint lid) thread {
    const short row = short(lid);
    const int r = EPI
        ? ((row / 16) & 1) * (N_C / 2) + col_block * (kBN / 2) + ((row / 16) >> 1) * 16 + (row & 15)
        : col_block * kBN + row;
    const size_t wr = size_t(expert) * size_t(N_C) + size_t(r);
    src = w + wr * size_t(K_C / 8);
    scales = sc + wr * size_t(K_C / kGS);
    biases = bi + wr * size_t(K_C / kGS);
  }
  METAL_FUNC void fetch(thread WeightSlot<T>& dst, const int kb) const thread {
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r0 = uint4(p[0]); dst.r1 = uint4(p[1]);
    dst.s = scales[kb]; dst.b = biases[kb];
  }
  METAL_FUNC void fetch_lo(thread WeightSlot<T>& dst, const int kb) const thread {
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r0 = uint4(p[0]); dst.s = scales[kb]; dst.b = biases[kb];
  }
  METAL_FUNC void fetch_hi(thread WeightSlot<T>& dst, const int kb) const thread {
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r1 = uint4(p[1]);
  }
};

template <typename T, bool EARLY, short kF, typename Op, typename CTA, typename CTB, typename CTC>
METAL_FUNC void ahead_sub(
    thread Op& op, thread CTA& ct_a, thread CTB& ct_b, thread CTC& c0, thread CTC& c1,
    const device T* x, const thread uint (*x_off)[2], const uint4 w4,
    const float4 scale, const float4 bias, const int k_base, const short sub, const uint lane) {
  const int k = k_base + int(sub) * 16;
  vec<T, 4> a00, a01, a10, a11;
  if constexpr (EARLY) {
    a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k);
    a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
    if constexpr (kF > 1) {
      a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k);
      a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
    }
  }
  const ushort4 packs = transpose_packs(sub == 0 ? uint2(w4.x, w4.y) : uint2(w4.z, w4.w), lane);
  STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
    STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
      const uint qv = (uint(packs[r]) >> (4 * j)) & 0xfu;
      ct_b[(r / 2) * 8 + (r & 1) * 4 + j] = static_cast<T>(scale[r] * float(qv) + bias[r]);
    }
  }
  if constexpr (!EARLY) {
    a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k);
    a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
  }
  STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
  op.run(ct_a, ct_b, c0);
  if constexpr (kF > 1) {
    if constexpr (!EARLY) {
      a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k);
      a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
    }
    STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
    op.run(ct_a, ct_b, c1);
  }
}

template <typename T, bool EPI, int N_C, int K_C, int AHEAD, bool EARLY, short kF>
METAL_FUNC void ahead_loop(
    const device T* x, const thread uint (*x_off)[2],
    const thread AheadLoader<T, EPI, N_C, K_C>& loader,
    device T* y, const int row_start, const int rows, const int col_block,
    const uint sgid, const uint lane) {
  constexpr int K_it = K_C / kBK;
  constexpr bool kUnrollSub = (AHEAD == 1 || kF == 1);
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) {
    c0[e] = 0.0f;
    if constexpr (kF > 1) c1[e] = 0.0f;
  }

  WeightSlot<T> q[AHEAD];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < AHEAD; i++) {
    if (i < K_it) loader.fetch(q[i], i);
  }

  STEEL_PRAGMA_NO_UNROLL
  for (int kb = 0; kb < K_it; kb++) {
    const float cur_s = float(q[0].s), cur_b = float(q[0].b);
    float4 scale, bias;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
      const ushort src = ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8));
      scale[r] = simd_shuffle(cur_s, src);
      bias[r] = simd_shuffle(cur_b, src);
    }
    if constexpr (kUnrollSub) {
      STEEL_PRAGMA_NO_UNROLL
      for (short hp = 0; hp < 2; hp++) {
        const uint4 w4 = (hp == 0) ? q[0].r0 : q[0].r1;
        ahead_sub<T, EARLY, kF>(op, ct_a, ct_b, c0, c1, x, x_off, w4, scale, bias, kb * kBK + int(hp) * 32, 0, lane);
        ahead_sub<T, EARLY, kF>(op, ct_a, ct_b, c0, c1, x, x_off, w4, scale, bias, kb * kBK + int(hp) * 32, 1, lane);
        if (kb + AHEAD < K_it) {
          if (hp == 0) loader.fetch_lo(q[0], kb + AHEAD);
          else loader.fetch_hi(q[0], kb + AHEAD);
        }
      }
    } else {
      const uint4 w0 = q[0].r0;
      STEEL_PRAGMA_NO_UNROLL for (short sub = 0; sub < 2; sub++) {
        ahead_sub<T, EARLY, kF>(op, ct_a, ct_b, c0, c1, x, x_off, w0, scale, bias, kb * kBK, sub, lane);
      }
      if (kb + AHEAD < K_it) loader.fetch_lo(q[0], kb + AHEAD);
      const uint4 w1 = q[0].r1;
      STEEL_PRAGMA_NO_UNROLL for (short sub = 0; sub < 2; sub++) {
        ahead_sub<T, EARLY, kF>(op, ct_a, ct_b, c0, c1, x, x_off, w1, scale, bias, kb * kBK + 32, sub, lane);
      }
      if (kb + AHEAD < K_it) loader.fetch_hi(q[0], kb + AHEAD);
    }
    if constexpr (AHEAD > 1) {
      WeightSlot<T> tmp = q[0];
      STEEL_PRAGMA_UNROLL for (short s = 0; s < AHEAD - 1; s++) q[s] = q[s + 1];
      q[AHEAD - 1] = tmp;
    }
  }

  if constexpr (EPI) {
    constexpr int NO = N_C / 2;
    NAXTile<T, kF, 1> act;
    STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
      const T g = static_cast<T>(c0[e]), u = static_cast<T>(c0[8 + e]);
      act.frag_at(0, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
    }
    if constexpr (kF > 1) {
      STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
        const T g = static_cast<T>(c1[e]), u = static_cast<T>(c1[8 + e]);
        act.frag_at(1, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
      }
    }
    device T* yb = y + size_t(row_start) * size_t(NO) + col_block * (kBN / 2) + 16 * sgid;
    if (rows >= kF * 16) act.store(yb, NO); else act.store_safe(yb, NO, short2(16, short(rows)));
  } else {
    NAXTile<float, kF, 2> D;
    STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
      D.frag_at(0, 0)[e] = c0[e]; D.frag_at(0, 1)[e] = c0[8 + e];
      if constexpr (kF > 1) { D.frag_at(1, 0)[e] = c1[e]; D.frag_at(1, 1)[e] = c1[8 + e]; }
    }
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * kBN + kSN * sgid;
    if (rows >= kF * 16) D.store(yb, N_C); else D.store_safe(yb, N_C, short2(kSN, short(rows)));
  }
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int AHEAD, bool EARLY, int GX>
METAL_FUNC void run_tile(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const device uint32_t* tile_count,
    const device uint32_t* row_map, device T* y, uint3 tg, uint sgid, uint lane) {
  constexpr int col_blocks = N_C / kBN;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tile_count[0])) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int row_start = int(desc.x), rows = min(int(kSM), int(desc.z));
  if (rows <= 0) return;
  const short m_frags = short((rows + 15) / 16);
  const short2 sc = BaseNAXFrag::get_coord();
  AheadLoader<T, EPI, N_C, K_C> loader(w, scales, biases, desc.y, col_block, sgid * 32 + uint(sc.y + 2 * sc.x));
  uint x_off[kTM][2];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
      uint off = 0;
      if (i < m_frags) {
        const int sr = row_start + min(int(i * 16 + sc.y + h * 8), rows - 1);
        off = (ROW_MAP ? row_map[sr] : uint(sr)) * uint(K_C) + uint(sc.x);
      }
      x_off[i][h] = off;
    }
  }
  if (m_frags <= 1) {
    ahead_loop<T, EPI, N_C, K_C, AHEAD, EARLY, 1>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane);
  } else {
    ahead_loop<T, EPI, N_C, K_C, AHEAD, EARLY, 2>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane);
  }
}
}
"""#
}
