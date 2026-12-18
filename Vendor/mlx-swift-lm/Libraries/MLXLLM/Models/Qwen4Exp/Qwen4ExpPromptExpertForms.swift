// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Other forms of the prompt's routed expert launches (`Qwen4ExpPrefillMoERegFast`,
/// 32-row tiles). On by default as `1s`, `2s` and `SHARED_LAST=1`; `0` turns each off:
///
/// - `DARKBLOOM_QWEN4_PFMOE_SPLIT_N=0`: reverts the default forms from `1s`/`2s`
///   (zero-dead-SG split-N, coalesced uint4 weight loads, 0 B spill on applegpu_g17s)
///   to `1w`/`2w`.
/// - `DARKBLOOM_QWEN4_PFMOE_FORM_UP`, `.._FORM_DOWN`: `1`, `2` or `4`, with optional
///   `s` (split-N zero-dead-SG, coalesced uint4, 0 B spill) or `w` (legacy wide).
///   The number is how many neighbouring blocks of 64 weight rows a threadgroup takes
///   one after the other (chain): the tile is set up once, and the next block's first
///   weights load during the last step of this one. `s` keeps both SIMD groups active
///   on tiles with `rows <= 16` (`sg0` handles cols 0..31, `sg1` handles cols 32..63 ->
///   `H=1`, halving live registers and eliminating stack spills).
/// - `DARKBLOOM_QWEN4_SHARED_LAST=1`: the shared expert's launches are encoded
///   behind the routed ones of the same stage, not before them. Order only.
///
/// Every output element keeps its chain: the same 16-row fragments, the same
/// 16-deep steps in ascending order, the same roundings. At load each form is
/// compared bit for bit with the record's register kernel on the routes and banks
/// `Qwen4ExpPrefillMoERegFast.prepare` uses. A difference or an error keeps today's
/// kernel. Nothing is timed.
enum Qwen4ExpPromptExpertForms {
    struct Form: Sendable {
        let chain: Int
        let wide: Bool
        let split: Bool
        var name: String { "\(chain)\(split ? "s" : (wide ? "w" : ""))" }
    }

    private static let splitNEnabled = value("PFMOE_SPLIT_N", "1") != nil

    private static func value(_ key: String, _ standard: String) -> String? {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_" + key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let raw, !raw.isEmpty else { return standard }
        return raw == "0" ? nil : raw
    }
    private static func form(_ key: String, _ standard: String) -> Form? {
        guard var raw = value(key, standard) else { return nil }
        let split = raw.hasSuffix("s")
        let wide = !split && raw.hasSuffix("w")
        if split || wide { raw.removeLast() }
        guard let chain = Int(raw), [1, 2, 4].contains(chain) else {
            log("\(key): not a form")
            return nil
        }
        return Form(chain: chain, wide: wide, split: split)
    }
    private static let up = form("PFMOE_FORM_UP", splitNEnabled ? "1s" : "1w")
    private static let down = form("PFMOE_FORM_DOWN", splitNEnabled ? "2s" : "2w")
    static let sharedLast = value("SHARED_LAST", "1") == "1"

    private static let lock = NSLock()
    nonisolated(unsafe) private static var served: (up: Bool, down: Bool) = (false, false)
    nonisolated(unsafe) private static var trial: (up: Bool, down: Bool) = (false, false)

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-prompt-expert-forms] \(message)\n".utf8))
    }

    // MARK: Load

    static func begin() {
        lock.withLock {
            served = (false, false)
            trial = (up != nil, down != nil)
        }
    }

    /// One route and bank: the form against `want`, the register kernel's output.
    static func compare(
        _ want: MLXArray, x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        bank: Qwen4ExpSparseMoePrefill.Bank, gateUp: Bool
    ) {
        guard let form = gateUp ? up : down, lock.withLock({ gateUp ? trial.up : trial.down })
        else { return }
        let same =
            (try? withError { fault -> Bool in
                let got = run(
                    form, x: x, sorted: sorted, rowMap: rowMap, weight: bank.weight,
                    scales: bank.scales, biases: bank.biases, gateUp: gateUp)
                try fault.check()
                try checkedEval(want, got)
                return want.shape == got.shape && Qwen4ExpPrefillMoE.sameBits(want, got)
            }) ?? false
        if !same { lock.withLock { if gateUp { trial.up = false } else { trial.down = false } } }
    }

    static func finish(_ ok: Bool) {
        lock.withLock { served = ok ? trial : (false, false) }
        for (name, form, on) in [("up", up, served.up), ("down", down, served.down)] {
            guard let form else { continue }
            log("\(name) \(form.name): \(on ? "bit-exact, used" : "DIFFERENT or failed, today's kernel")")
        }
    }

    // MARK: Launch

    /// The checked form's launch, or nil: today's.
    static func launch(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool
    ) -> MLXArray? {
        guard let form = gateUp ? up : down, lock.withLock({ gateUp ? served.up : served.down })
        else { return nil }
        return run(
            form, x: x, sorted: sorted, rowMap: rowMap, weight: weight, scales: scales,
            biases: biases, gateUp: gateUp)
    }

    private static func run(
        _ form: Form, x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool
    ) -> MLXArray {
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        let gx = 8
        let groups = (sorted.maxTiles + gx - 1) / gx * (n / 64 / form.chain)
        let inputs = [
            x.reshaped([-1, k]), weight, scales, biases, sorted.tiles, sorted.tileCount,
            rowMap ?? sorted.ids,
        ]
        if form.split {
            return splitKernel(
                inputs,
                template: [
                    ("T", x.dtype), ("N", n), ("K", k), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
                    ("CHAIN", form.chain), ("GX", gx),
                ],
                grid: (gx * 32, groups * 2, 1), threadGroup: (32, 2, 1),
                outputShapes: [[sorted.ids.size, 1, gateUp ? n / 2 : n]], outputDTypes: [x.dtype])[0]
        }
        return kernel(
            inputs,
            template: [
                ("T", x.dtype), ("N", n), ("K", k), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
                ("EARLY", !gateUp), ("CHAIN", form.chain), ("WIDE", form.wide), ("GX", gx),
            ],
            grid: (gx * 32, groups * 2, 1), threadGroup: (32, 2, 1),
            outputShapes: [[sorted.ids.size, 1, gateUp ? n / 2 : n]], outputDTypes: [x.dtype])[0]
    }

    private static let splitKernel = MLXFast.metalKernel(
        name: "qwen4_prompt_expert_forms_split",
        inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
        outputNames: ["y"], source: splitSource,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n"
            + Qwen4ExpPrefillMoENax.tileHeader(
                "qwen4_forms", bm: 32, bn: 64, bk: 64, wm: 1, registers: true)
            + splitHeader,
        ensureRowContiguous: true)

    private static let splitSource = """
constexpr int BLOCKS = N / 64 / CHAIN;
const uint3 tg = threadgroup_position_in_grid;
const int tile = int(tg.y / uint(BLOCKS)) * GX + int(tg.x);
if (tile >= int(tile_count[0])) return;
qwen4_forms::expert_tile_split<T, N, K, ROW_MAP, EPI, CHAIN>(
  x, w, scales, biases, tiles, row_map, y, tile, int(tg.y % uint(BLOCKS)) * CHAIN,
  simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

    private static let splitHeader = #"""
namespace qwen4_forms {
template <typename T, int N, int K, bool EPI>
struct ChainLoaderSplit {
  const device uint32_t* src;
  const device T* scales;
  const device T* biases;
  uint4 raw0, raw1;
  float s, b;
  METAL_FUNC ChainLoaderSplit(
      const device uint32_t* w, const device T* sc, const device T* bi,
      const uint expert, const int block, const uint row) thread {
    const int r = EPI
        ? int((row / 16) & 1) * (N / 2) + block * 32 + int(row / 32) * 16 + int(row & 15)
        : block * 64 + int(row);
    const size_t wr = size_t(expert) * size_t(N) + size_t(r);
    src = w + wr * size_t(K / 8);
    scales = sc + wr * size_t(K / 64);
    biases = bi + wr * size_t(K / 64);
  }
  METAL_FUNC void fetch(const int step) thread {
    constexpr int rows = EPI ? 32 : 64;
    const int c = step / (K / 64), kb = step % (K / 64);
    const device uint4* p = (const device uint4*)(src + c * rows * (K / 8) + kb * 8);
    raw0 = p[0]; raw1 = p[1];
    s = float(scales[c * rows * (K / 64) + kb]);
    b = float(biases[c * rows * (K / 64) + kb]);
  }
};
template <typename T>
METAL_FUNC void unpack_slice(
    thread typename BaseNAXFrag::template dtype_frag_t<T>& b0,
    thread typename BaseNAXFrag::template dtype_frag_t<T>& b1,
    const uint2 pair, const float4 sc, const float4 bi, const uint lane) {
  const ushort4 packs = transpose_packs(pair, lane);
  STEEL_PRAGMA_UNROLL for (short r = 0; r < 2; r++) {
    STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
      b0[r * 4 + j] = static_cast<T>(sc[r] * float((uint(packs[r]) >> (4 * j)) & 0xfu) + bi[r]);
      b1[r * 4 + j] = static_cast<T>(sc[2 + r] * float((uint(packs[2 + r]) >> (4 * j)) & 0xfu) + bi[2 + r]);
    }
  }
}
template <typename T, int N, int K, bool EPI, int CHAIN, int F>
METAL_FUNC void expert_blocks_split(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, device T* y, const thread uint (*x_off)[2],
    const uint expert, const int row_start, const int rows, const int block,
    const uint half0, const short2 sc, const uint lane) {
  using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;
  constexpr int STEPS = K / 64;
  ChainLoaderSplit<T, N, K, EPI> load0(w, scales, biases, expert, block, half0 * 32 + uint(sc.y + 2 * sc.x));
  load0.fetch(0);
  STEEL_PRAGMA_NO_UNROLL for (int c = 0; c < CHAIN; c++) {
    NAXTile<float, F, 2> D;
    D.clear();
    STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < STEPS; kb++) {
      const int step = c * STEPS + kb;
      const uint4 cur0 = load0.raw0, cur1 = load0.raw1;
      const float cur_s = load0.s, cur_b = load0.b;
      if (step + 1 < CHAIN * STEPS) load0.fetch(step + 1);
      float4 scale, bias;
      STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
        const ushort src = ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8));
        scale[r] = simd_shuffle(cur_s, src);
        bias[r] = simd_shuffle(cur_b, src);
      }
      const uint2 pairs[4] = {uint2(cur0.x, cur0.y), uint2(cur0.z, cur0.w),
                              uint2(cur1.x, cur1.y), uint2(cur1.z, cur1.w)};
      STEEL_PRAGMA_NO_UNROLL for (short kk = 0; kk < 4; kk++) {
        frag_t b0, b1;
        unpack_slice<T>(b0, b1, pairs[kk], scale, bias, lane);
        const int k = kb * 64 + int(kk) * 16;
        STEEL_PRAGMA_UNROLL for (short i = 0; i < F; i++) {
          const vec<T, 4> a0 = *(const device vec<T, 4>*)(x + x_off[i][0] + k);
          const vec<T, 4> a1 = *(const device vec<T, 4>*)(x + x_off[i][1] + k);
          frag_t a;
          STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) { a[j] = a0[j]; a[4 + j] = a1[j]; }
          BaseNAXFrag::mma(D.frag_at(i, 0), D.frag_at(i, 1), a, metal::bool_constant<false>{},
                           b0, b1, metal::bool_constant<true>{});
        }
      }
    }
    if constexpr (EPI) {
      NAXTile<T, F, 1> act;
      STEEL_PRAGMA_UNROLL for (short i = 0; i < F; i++) {
        STEEL_PRAGMA_UNROLL for (short e = 0; e < BaseNAXFrag::kElemsPerFrag; e++) {
          const T g = static_cast<T>(D.frag_at(i, 0)[e]), u = static_cast<T>(D.frag_at(i, 1)[e]);
          act.frag_at(i, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
        }
      }
      device T* yb = y + size_t(row_start) * size_t(N / 2) + (block + c) * 32 + 16 * int(half0);
      if (rows >= F * 16) act.store(yb, N / 2); else act.store_safe(yb, N / 2, short2(16, short(rows)));
    } else {
      device T* yb = y + size_t(row_start) * size_t(N) + (block + c) * 64 + 32 * int(half0);
      if (rows >= F * 16) D.store(yb, N); else D.store_safe(yb, N, short2(32, short(rows)));
    }
  }
}
template <typename T, int N, int K, bool ROW_MAP, bool EPI, int CHAIN>
METAL_FUNC void expert_tile_split(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const device uint32_t* row_map,
    device T* y, const int tile, const int block, const uint sgid, const uint lane) {
  static_assert(N / 64 % CHAIN == 0, "whole chains");
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int row_start = int(desc.x), rows = int(desc.z);
  if (rows <= 0) return;
  const bool one = rows <= 16;
  const short2 sc = BaseNAXFrag::get_coord();
  uint x_off[2][2];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) {
    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
      x_off[i][h] = 0;
      if (i == 0 || !one) {
        const int sr = row_start + min(int(i * 16 + sc.y + h * 8), rows - 1);
        x_off[i][h] = (ROW_MAP ? row_map[sr] : uint(sr)) * uint(K) + uint(sc.x);
      }
    }
  }
  if (!one) {
    expert_blocks_split<T, N, K, EPI, CHAIN, 2>(x, w, scales, biases, y, x_off, desc.y, row_start, rows, block, sgid, sc, lane);
  } else {
    expert_blocks_split<T, N, K, EPI, CHAIN, 1>(x, w, scales, biases, y, x_off, desc.y, row_start, rows, block, sgid, sc, lane);
  }
}
}
"""#

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_prompt_expert_forms",
        inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
        outputNames: ["y"], source: source,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n"
            + Qwen4ExpPrefillMoENax.tileHeader(
                "qwen4_forms", bm: 32, bn: 64, bk: 64, wm: 1, registers: true)
            + header,
        ensureRowContiguous: true)

    private static let source = """
        constexpr int BLOCKS = N / 64 / CHAIN;
        const uint3 tg = threadgroup_position_in_grid;
        const int tile = int(tg.y / uint(BLOCKS)) * GX + int(tg.x);
        if (tile >= int(tile_count[0])) {
          return;
        }
        qwen4_forms::expert_tile<T, N, K, ROW_MAP, EPI, EARLY, CHAIN, WIDE>(
            x, w, scales, biases, tiles, row_map, y, tile, int(tg.y % uint(BLOCKS)) * CHAIN,
            simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """

    // Behind `Qwen4ExpPrefillMoENax.tileHeader` (its tile constants, the packed
    // word transpose and the pinned functors). The steps are those of
    // `gather_tile` with the next step's weights loaded one step ahead.
    private static let header = #"""

        namespace qwen4_forms {

        // A lane's row of a half block (32 weight rows) of the first block: its
        // packed words, scale and bias, `step` counted on through the chain.
        template <typename T, int N, int K, bool EPI>
        struct ChainLoader {
          const device uint32_t* src;
          const device T* scales;
          const device T* biases;
          uint32_t raw[8];
          float s;
          float b;

          METAL_FUNC ChainLoader(
              const device uint32_t* w, const device T* scales_, const device T* biases_,
              const uint expert, const int block, const uint row) thread {
            const int r = EPI
                ? int((row / 16) & 1) * (N / 2) + block * 32 + int(row / 32) * 16 + int(row & 15)
                : block * 64 + int(row);
            const size_t wr = size_t(expert) * size_t(N) + size_t(r);
            src = w + wr * size_t(K / 8);
            scales = scales_ + wr * size_t(K / 64);
            biases = biases_ + wr * size_t(K / 64);
          }

          METAL_FUNC void fetch(const int step) thread {
            constexpr int rows = EPI ? 32 : 64;
            const int c = step / (K / 64);
            const int kb = step % (K / 64);
            const device uint32_t* p = src + c * rows * (K / 8) + kb * 8;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 8; i++) raw[i] = p[i];
            s = float(scales[c * rows * (K / 64) + kb]);
            b = float(biases[c * rows * (K / 64) + kb]);
          }
        };

        template <typename T>
        METAL_FUNC void unpack_tile(
            thread NAXTile<T, 2, 2>& B, const thread uint32_t* cur, const float4 scale,
            const float4 bias, const short kk1, const uint lane) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < 2; kk++) {
            const short p = kk1 / 8 + kk * 2;
            const ushort4 packs = transpose_packs(uint2(cur[p], cur[p + 1]), lane);
            STEEL_PRAGMA_UNROLL
            for (short r = 0; r < 4; r++) {
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < 4; j++) {
                const uint q = (uint(packs[r]) >> (4 * j)) & 0xfu;
                B.frag_at(r / 2, kk)[(r & 1) * 4 + j] =
                    static_cast<T>(scale[r] * float(q) + bias[r]);
              }
            }
          }
        }

        template <typename T>
        METAL_FUNC void load_x(
            thread NAXTile<T, 1, 2>& A, const device T* x, const thread uint* off, const int k) {
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const device T* xp = x + off[h] + k;
            const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
            const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              A.frag_at(0, 0)[h * 4 + c] = a0[c];
              A.frag_at(0, 1)[h * 4 + c] = a1[c];
            }
          }
        }

        // F fragments of 16 activation rows by H half blocks of 32 weight rows. The
        // activations of a step are loaded once for all H halves.
        template <typename T, int N, int K, bool EPI, bool EARLY, int CHAIN, int F, int H>
        METAL_FUNC void expert_blocks(
            const device T* x, const device uint32_t* w, const device T* scales,
            const device T* biases, device T* y, const thread uint (*x_off)[2],
            const uint expert, const int row_start, const int rows, const int block,
            const uint half0, const short2 sc, const uint lane) {
          constexpr int STEPS = K / 64;
          const uint row = half0 * 32 + uint(sc.y + 2 * sc.x);
          ChainLoader<T, N, K, EPI> load0(w, scales, biases, expert, block, row);
          ChainLoader<T, N, K, EPI> load1(w, scales, biases, expert, block, row + (H > 1 ? 32 : 0));
          load0.fetch(0);
          if (H > 1) load1.fetch(0);
          STEEL_PRAGMA_NO_UNROLL
          for (int c = 0; c < CHAIN; c++) {
            NAXTile<float, F, 2> D[H];
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < H; h++) D[h].clear();
            STEEL_PRAGMA_NO_UNROLL
            for (int kb = 0; kb < STEPS; kb++) {
              const int step = c * STEPS + kb;
              uint32_t cur[H][8];
              float cur_s[H], cur_b[H];
              STEEL_PRAGMA_UNROLL
              for (short i = 0; i < 8; i++) {
                cur[0][i] = load0.raw[i];
                if (H > 1) cur[H - 1][i] = load1.raw[i];
              }
              cur_s[0] = load0.s;
              cur_b[0] = load0.b;
              if (H > 1) {
                cur_s[H - 1] = load1.s;
                cur_b[H - 1] = load1.b;
              }
              if (step + 1 < CHAIN * STEPS) {
                load0.fetch(step + 1);
                if (H > 1) load1.fetch(step + 1);
              }
              NAXTile<T, 1, 2> A[2][F];
              if (EARLY) {
                STEEL_PRAGMA_UNROLL
                for (short q = 0; q < 2; q++) {
                  STEEL_PRAGMA_UNROLL
                  for (short i = 0; i < F; i++) load_x(A[q][i], x, x_off[i], kb * 64 + q * 32);
                }
              }
              float4 scale[H], bias[H];
              STEEL_PRAGMA_UNROLL
              for (short h = 0; h < H; h++) {
                STEEL_PRAGMA_UNROLL
                for (short r = 0; r < 4; r++) {
                  const ushort src = ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8));
                  scale[h][r] = simd_shuffle(cur_s[h], src);
                  bias[h][r] = simd_shuffle(cur_b[h], src);
                }
              }
              STEEL_PRAGMA_UNROLL
              for (short q = 0; q < 2; q++) {
                if (!EARLY) {
                  STEEL_PRAGMA_UNROLL
                  for (short i = 0; i < F; i++) load_x(A[q][i], x, x_off[i], kb * 64 + q * 32);
                }
                STEEL_PRAGMA_UNROLL
                for (short h = 0; h < H; h++) {
                  NAXTile<T, 2, 2> B;
                  unpack_tile(B, cur[h], scale[h], bias[h], q * 32, lane);
                  STEEL_PRAGMA_UNROLL
                  for (short i = 0; i < F; i++) {
                    STEEL_PRAGMA_UNROLL
                    for (short kk = 0; kk < 2; kk++) {
                      BaseNAXFrag::mma(
                          D[h].frag_at(i, 0), D[h].frag_at(i, 1), A[q][i].frag_at(0, kk),
                          metal::bool_constant<false>{}, B.frag_at(0, kk), B.frag_at(1, kk),
                          metal::bool_constant<true>{});
                    }
                  }
                }
              }
            }
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < H; h++) {
              if constexpr (EPI) {
                NAXTile<T, F, 1> act;
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < F; i++) {
                  STEEL_PRAGMA_UNROLL
                  for (short e = 0; e < BaseNAXFrag::kElemsPerFrag; e++) {
                    const T g = static_cast<T>(D[h].frag_at(i, 0)[e]);
                    const T u = static_cast<T>(D[h].frag_at(i, 1)[e]);
                    act.frag_at(i, 0)[e] =
                        Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
                  }
                }
                device T* yb = y + size_t(row_start) * size_t(N / 2) + (block + c) * 32
                    + 16 * (int(half0) + h);
                if (rows >= F * 16) {
                  act.store(yb, N / 2);
                } else {
                  act.store_safe(yb, N / 2, short2(16, short(rows)));
                }
              } else {
                device T* yb = y + size_t(row_start) * size_t(N) + (block + c) * 64
                    + 32 * (int(half0) + h);
                if (rows >= F * 16) {
                  D[h].store(yb, N);
                } else {
                  D[h].store_safe(yb, N, short2(32, short(rows)));
                }
              }
            }
          }
        }

        template <typename T, int N, int K, bool ROW_MAP, bool EPI, bool EARLY, int CHAIN, bool WIDE>
        METAL_FUNC void expert_tile(
            const device T* x, const device uint32_t* w, const device T* scales,
            const device T* biases, const device uint32_t* tiles, const device uint32_t* row_map,
            device T* y, const int tile, const int block, const uint sgid, const uint lane) {
          static_assert(N / 64 % CHAIN == 0, "whole chains");
          const uint4 desc = *((const device uint4*)tiles + tile);
          const int row_start = int(desc.x);
          const int rows = int(desc.z);
          const bool one = rows <= 16;
          if (rows <= 0 || (WIDE && one && sgid != 0)) {
            return;
          }
          const short2 sc = BaseNAXFrag::get_coord();
          uint x_off[2][2];
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 2; i++) {
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < 2; h++) {
              x_off[i][h] = 0;
              if (i == 0 || !one) {
                const int sorted_row = row_start + min(int(i * 16 + sc.y + h * 8), rows - 1);
                const uint xr = ROW_MAP ? row_map[sorted_row] : uint(sorted_row);
                x_off[i][h] = xr * uint(K) + uint(sc.x);
              }
            }
          }
          if (!one) {
            expert_blocks<T, N, K, EPI, EARLY, CHAIN, 2, 1>(
                x, w, scales, biases, y, x_off, desc.y, row_start, rows, block, sgid, sc, lane);
          } else if (WIDE) {
            expert_blocks<T, N, K, EPI, EARLY, CHAIN, 1, 2>(
                x, w, scales, biases, y, x_off, desc.y, row_start, rows, block, 0u, sc, lane);
          } else {
            expert_blocks<T, N, K, EPI, EARLY, CHAIN, 1, 1>(
                x, w, scales, biases, y, x_off, desc.y, row_start, rows, block, sgid, sc, lane);
          }
        }

        } // namespace qwen4_forms
        """#
}
