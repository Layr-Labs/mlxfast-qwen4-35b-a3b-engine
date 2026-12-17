// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright © 2026 Eigen Labs.
//
// Qwen4 A3B MoE prefill expert GEMMs on the tensor units, Qwen4-owned (ON
// by default where the GPU has them; kill: `DARKBLOOM_QWEN4_PFMOE=0` or
// `DARKBLOOM_QWEN4_PFMOE_GEMM=0`). The Metal text below is the shared
// Qwen4ExpNAXGateUpMetalSources (MLXLMCommon; the oMLX m5_gather_qmm_nax
// adaptation, Apple MIT and oMLX notices there and in MiMoV26NAXMetalSources)
// adapted here with shared descriptors and an optional SIMD-local weight
// loader. The descriptors and staged BK128 loop come from akki-rock05's
// 9c0b7393. That loop remains the register kernel's bitwise reference.
//
// What changes against Qwen4ExpNAXGateUp.launch:
// - the tile descriptors come from the route's counting sort
//   (Qwen4ExpPrefillMoE.sort), written once a layer and shared by gate/up and
//   down, instead of one scan launch per GEMM;
// - short windows (at most 24 rows per expert on average) use one SIMD group
//   per 32 weight rows, across all 64 assignment rows. Each lane loads one
//   g64 group. Integer shuffles put each nibble in the same NAX fragment as
//   the staged path, without threadgroup memory or barriers. Disable with
//   DARKBLOOM_QWEN4_PFMOE_REGISTERS=0 to use the 128-deep staged loop, or
//   DARKBLOOM_QWEN4_PFMOE_WIDE=0 to use the standard 64-deep schedule.
//
// Exact by construction: every output element is the same chain of 16x32x16
// tensor ops over the same activation fragment and the same dequantized
// weight values in the same K order (k = kb * kBK + kk1 + 16 kk walks 0, 16,
// 32, ... for any kBK), fp32 accumulators rounded once at the store, and the
// SwiGLU epilogue rounds gate and up to the activation dtype where the plain
// store would (the [rows, 512] activation is stored at bf16, then read by
// down at the same precision). Model preparation checks the register kernel against
// the staged schedule, which has its own check against shared NAX and the
// stock graph. A mismatch keeps the checked fallback for that kind.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPrefillMoENax {
    static let gemmByEnvironment =
        Qwen4ExpPrefillMoE.master && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_GEMM")
    static let wideByEnvironment =
        Qwen4ExpPrefillMoE.master && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_WIDE")
    static let registerWeights =
        Qwen4ExpPrefillMoE.master && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_REGISTERS")
    static let kUnrollMode: String = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_KUNROLL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return "off" }
        return raw == "64" ? "64" : "all"
    }()
    static func kUnroll(depthK: Int) -> Bool {
        kUnrollMode == "all" || (kUnrollMode == "64" && depthK == 64)
    }
    static let stageMode: String = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_STAGE_A"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return "off" }
        return raw == "64" ? "64" : "all"
    }()
    nonisolated(unsafe) static var stageFailed = false
    static func stagedBytes(tileRows: Int, depthK: Int) -> Int {
        64 * (depthK + 8) * 2 + tileRows * (64 + 8) * 2
    }
    static func stage(tileRows: Int, depthK: Int) -> Bool {
        !stageFailed && stageMode != "off" && (stageMode == "all" || depthK == 64)
            && stagedBytes(tileRows: tileRows, depthK: depthK) < 32 * 1024
    }

    /// Tests only (nil: the environment's choice).
    @TaskLocal static var gemmOverride: Bool?
    @TaskLocal static var wideOverride: Bool?
    /// Set by the load-time run (`prepareQwen4PromptMoEChecks`) when a launch
    /// raised: the GEMMs stay off and the record's sort and kernels run.
    nonisolated(unsafe) static var loadFailed = false
    static var gemmEnabled: Bool { !loadFailed && (gemmOverride ?? gemmByEnvironment) }
    static var wideEnabled: Bool { wideOverride ?? wideByEnvironment }

    /// Windows up to this many tokens average at most 24 rows an expert
    /// (8 T / 256): one partly filled tile per expert, a weight-streaming loop.
    static let smallWindowTokens = 768

    struct Schedule: Equatable, CustomStringConvertible {
        let tileRows: Int
        let depthK: Int
        var unrolled = false
        var staged = false
        var registers = false
        var description: String {
            "bm\(tileRows) bk\(depthK) seg gx\(gridX)"
                + (registers ? " reg" : (unrolled ? " ku" : "") + (staged ? " sa" : ""))
        }
        var rolled: Schedule {
            Schedule(
                tileRows: tileRows, depthK: depthK, unrolled: false, staged: staged,
                registers: registers)
        }
        var unstaged: Schedule {
            Schedule(
                tileRows: tileRows, depthK: depthK, unrolled: unrolled, staged: false,
                registers: registers)
        }
        var gridX: Int { 32 }
    }

    static let standard = Schedule(tileRows: 64, depthK: 64)
    // A diagnostic build may try 32-row tiles for small windows instead
    // (`-Xswiftc -DQWEN4_PFMOE_DIAG_BM32`): same bits, but experts past 32
    // rows then take two tiles and dequantize their weights twice.
    #if QWEN4_PFMOE_DIAG_BM32
    static let small = Schedule(tileRows: 32, depthK: 64)
    #else
    static let small = Schedule(tileRows: 64, depthK: 128)
    #endif

    static func schedule(tokens: Int) -> Schedule {
        wideEnabled && tokens <= smallWindowTokens ? small : standard
    }

    static let tunedLock = NSLock()
    nonisolated(unsafe) static var tunedTable: [TuneKey: TunedVariant] = [:]
    nonisolated(unsafe) static let tunedParams1024_2048 = MLXArray([Int32(1024), Int32(2048)])
    nonisolated(unsafe) static let tunedParams2048_512 = MLXArray([Int32(2048), Int32(512)])

    static func tuned(_ base: Schedule, gateUp: Bool, swiGLU: Bool, rows: Int) -> Schedule {
        guard let v = tunedLock.withLock({
            tunedTable[TuneKey(gateUp: gateUp, swiGLU: swiGLU, rows: rows)]
        }) else {
            if !autotuneEnabled, registerWeights, base.tileRows == 64, base.depthK == 128 {
                return Schedule(
                    tileRows: base.tileRows, depthK: base.depthK, unrolled: false, staged: false,
                    registers: true)
            }
            return base
        }
        if v.registers, registerWeights, base.tileRows == 64, base.depthK == 128 {
            return Schedule(
                tileRows: base.tileRows, depthK: base.depthK, unrolled: false, staged: false,
                registers: true)
        }
        return Schedule(
            tileRows: base.tileRows, depthK: base.depthK,
            unrolled: v.unrolled && kUnroll(depthK: base.depthK),
            staged: v.staged && stage(tileRows: base.tileRows, depthK: base.depthK),
            registers: false)
    }

    /// The tile rows the route sort cuts for a window of `tokens` tokens.
    static func tileRows(tokens: Int) -> Int { schedule(tokens: tokens).tileRows }

    /// Whether `launch` takes these operands with `sorted`'s descriptors.
    static func supports(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, swiGLU: Bool, schedule: Schedule
    ) -> Bool {
        guard gemmEnabled, sorted.tileRows == schedule.tileRows,
            Qwen4ExpNAXGateUp.supports(
                x: x, ids: sorted.ids, rowMap: rowMap, weight: weight, scales: scales,
                biases: biases)
        else { return false }
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        if schedule.registers {
            guard registerWeights, schedule.tileRows == 64, schedule.depthK == 128,
                weight.dim(0) == 256, x.dtype == .bfloat16, x.size <= Int(UInt32.max),
                (swiGLU && rowMap != nil && n == 1024 && k == 2048)
                    || (!swiGLU && rowMap == nil && n == 2048 && k == 512)
            else { return false }
        }
        return k % schedule.depthK == 0 && (!swiGLU || n % 128 == 0)
    }

    /// `y[i] = x[row(i)] @ dequant(W[ids[i]]).T` as `[R, 1, N]` (with `swiGLU`,
    /// silu(gate) * up as `[R, 1, N / 2]`), the shared NAX kernel's contract.
    static func launch(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, swiGLU: Bool, schedule: Schedule
    ) -> MLXArray {
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        let rows = sorted.ids.size
        let colBlocks = n / 64
        let gx = schedule.gridX
        let useRegisters = schedule.registers
        let wm = useRegisters ? 1 : schedule.tileRows / 32
        let project = useRegisters ? registerKernel : kernel(schedule)
        let params: MLXArray
        switch (n, k) {
        case (1024, 2048): params = tunedParams1024_2048
        case (2048, 512): params = tunedParams2048_512
        default: params = MLXArray([Int32(n), Int32(k)])
        }
        return project(
            [
                x.reshaped([-1, k]), weight, scales, biases, sorted.tiles, sorted.tileCount,
                params, rowMap ?? sorted.ids,
            ],
            template: [
                ("T", x.dtype), ("DB", false), ("ROW_MAP", rowMap != nil), ("EPI", swiGLU),
                ("GX", gx), ("STAGE_A", !useRegisters && schedule.staged),
            ],
            grid: (gx * 32, ((sorted.maxTiles + gx - 1) / gx) * colBlocks * 2, wm),
            threadGroup: (32, 2, wm),
            outputShapes: [[rows, 1, swiGLU ? n / 2 : n]], outputDTypes: [x.dtype])[0]
    }

    private static func kernel(_ schedule: Schedule) -> MLXFast.MLXFastKernel {
        switch (schedule.tileRows, schedule.depthK, schedule.unrolled) {
        case (64, 128, false): return kernelBM64BK128
        case (64, 128, true): return kernelBM64BK128U
        case (32, 64, false): return kernelBM32BK64
        case (32, 64, true): return kernelBM32BK64U
        case (_, _, true): return kernelBM64BK64U
        default: return kernelBM64BK64
        }
    }

    private static let kernelBM64BK64 = makeKernel(bm: 64, bk: 64)
    private static let kernelBM64BK128 = makeKernel(bm: 64, bk: 128)
    private static let kernelBM32BK64 = makeKernel(bm: 32, bk: 64)
    private static let kernelBM64BK64U = makeKernel(bm: 64, bk: 64, unrolled: true)
    private static let kernelBM64BK128U = makeKernel(bm: 64, bk: 128, unrolled: true)
    private static let kernelBM32BK64U = makeKernel(bm: 32, bk: 64, unrolled: true)
    private static let registerKernel = makeKernel(bm: 64, bk: 64, registers: true)

    private static func makeKernel(
        bm: Int, bk: Int, unrolled: Bool = false, registers: Bool = false
    ) -> MLXFast.MLXFastKernel {
        let warpsM = registers ? 1 : bm / 32
        precondition(bk / warpsM <= 64)
        let mode =
            "#define QWEN4_PFMOE_REGISTERS \(registers ? 1 : 0)\n"
            + (unrolled
                ? "#define QWEN4_PFMOE_KK_PRAGMA STEEL_PRAGMA_UNROLL\n"
                : "#define QWEN4_PFMOE_KK_PRAGMA STEEL_PRAGMA_NO_UNROLL\n")
        let header = Self.header
            .replacingOccurrences(
                of: "STEEL_CONST int kBM = 64;", with: "STEEL_CONST int kBM = \(bm);"
            )
            .replacingOccurrences(
                of: "STEEL_CONST int kWM = 2;", with: "STEEL_CONST int kWM = \(warpsM);"
            )
            .replacingOccurrences(
                of: "STEEL_CONST int kBK = 64;", with: "STEEL_CONST int kBK = \(bk);")
        return MLXFast.metalKernel(
            name: "qwen4_pfmoe_nax_affine4_bm\(bm)_bk\(bk)"
                + (registers ? "_reg" : (unrolled ? "_ku" : "")),
            inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "params", "row_map"],
            outputNames: ["y"], source: Self.source,
            header: MiMoV26NAXMetalSources.mlxHeader + "\n" + mode + header + "\n",
            ensureRowContiguous: true)
    }

    // MARK: Metal (adapted from Qwen4ExpNAXGateUpMetalSources)

    private static let header = #"""
        using namespace metal;
        using namespace mlx::steel;

        namespace qwen4_gqmm {

        STEEL_CONST int kBM = 64;
        STEEL_CONST int kBN = 64;
        STEEL_CONST int kBK = 64;
        STEEL_CONST int kWM = 2;
        STEEL_CONST int kWN = 2;
        STEEL_CONST int kThreads = kWM * kWN * 32;
        STEEL_CONST short kSK = 32;
        STEEL_CONST short kSM = kBM / kWM;
        STEEL_CONST short kSN = kBN / kWN;
        STEEL_CONST short kTM = kSM / 16;
        STEEL_CONST short kTN = kSN / 16;
        // Affine 4-bit, group 64: every loader thread dequantizes kVPT
        // consecutive values of one weight row per K step (one group).
        STEEL_CONST int kGS = 64;
        STEEL_CONST int kAK = 64;
        STEEL_CONST int kBKA = kAK + 8;
        STEEL_CONST int kVPT = kBN * kBK / kThreads;
        STEEL_CONST int kTPR = kBK / kVPT;
        STEEL_CONST int kWords = kVPT / 8;
        static_assert(kGS % kVPT == 0, "one group per loader thread and K step");
        static_assert(kWords * 8 == kVPT, "whole packed words per loader thread");
        static_assert(kTN == 2, "paired 16x32x16 tensor ops");

        #if QWEN4_PFMOE_REGISTERS
        static_assert(kWM == 1 && kBK == kGS && kTPR == 1, "one group per lane");
        // The four lanes sharing sc.y differ in bits 3 and 0. Lane j holds
        // row sc.y + 8*j. Transpose their 4 x 4 packed halfwords so lane j
        // gets nibble columns 4*j .. 4*j+3 from each of the four rows.
        METAL_FUNC ushort4 transpose_packs(uint2 raw, uint lane) {
          const bool high = (lane & 8u) != 0;
          const bool odd = (lane & 1u) != 0;
          const uint other = simd_shuffle_xor(high ? raw.x : raw.y, ushort(8));
          const ushort2 lo = as_type<ushort2>(high ? other : raw.x);
          const ushort2 hi = as_type<ushort2>(high ? raw.y : other);
          const ushort2 send = odd ? ushort2(lo.x, hi.x) : ushort2(lo.y, hi.y);
          const ushort2 recv = as_type<ushort2>(simd_shuffle_xor(as_type<uint>(send), ushort(1)));
          return odd ? ushort4(recv.x, lo.y, recv.y, hi.y) : ushort4(lo.x, recv.x, hi.x, recv.y);
        }
        #endif

        // The pinned MLX functors of the compiled silu(gate) * up (our MLX fork
        // 72dffa2d, unary_ops.h Sigmoid and binary_ops.h Multiply), renamed.
        struct Qwen4NAXSigmoid {
          template <typename T>
          T operator()(T x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };
        struct Qwen4NAXMultiply {
          template <typename T>
          T operator()(T x, T y) thread {
            return x * y;
          }
        };

        // Weight-tile loader. Thread lid owns tile row lid / kTPR and the kVPT
        // values from column (lid % kTPR) * kVPT of each 64-deep K step. Plain
        // tiles hold weight rows col_block * 64 + r. SwiGLU tiles (a fused
        // [gate; up] bank of N = 2 n rows) hold 16-row blocks alternating the
        // gate and up rows of the same 16 outputs: block b of 4 is row
        // (b & 1) * n + col_block * 32 + (b >> 1) * 16 + r % 16.
        template <typename T, bool EPI>
        struct AffineTileLoader {
          const device uint32_t* src;
          const device T* scales;
          const device T* biases;
          const short row;
          const short col;
          uint32_t raw[kWords];
          float s;
          float b;

          METAL_FUNC AffineTileLoader(
              const device uint32_t* w,
              const device T* scales_,
              const device T* biases_,
              const uint expert,
              const int N,
              const int K,
              const int col_block,
              const uint lid) thread
              : row(short(lid / kTPR)), col(short((lid % kTPR) * kVPT)) {
            int r;
            if constexpr (EPI) {
              const int blk = row / 16;
              r = (blk & 1) * (N / 2) + col_block * (kBN / 2) + (blk >> 1) * 16 +
                  (row & 15);
            } else {
              r = col_block * kBN + row;
            }
            const size_t wr = size_t(expert) * size_t(N) + size_t(r);
            src = w + wr * size_t(K / 8) + col / 8;
            scales = scales_ + wr * size_t(K / kGS);
            biases = biases_ + wr * size_t(K / kGS);
          }

          METAL_FUNC void fetch(const int kb) thread {
            const device uint32_t* p = src + kb * (kBK / 8);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kWords; i++) {
              raw[i] = p[i];
            }
            const int g = (kb * kBK + col) / kGS;
            s = float(scales[g]);
            b = float(biases[g]);
          }

          METAL_FUNC void store(threadgroup T* Ws) const thread {
            constexpr int BKP = kBK + 16 / sizeof(T);
            threadgroup T* dst = Ws + row * BKP + col;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kWords; i++) {
              vec<T, 8> v;
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < 8; j++) {
                v[j] = static_cast<T>(s * float((raw[i] >> (4 * j)) & 0xfu) + b);
              }
              *(threadgroup vec<T, 8>*)(dst + i * 8) = v;
            }
          }
        };

        // One single-expert tile of up to kBM sorted rows x 64 weight rows.
        // DB: double-buffered weight tiles (one barrier per K step) instead of
        // MLX's single buffer between two barriers. ROW_MAP: activation row i of
        // the tile is token row row_map[i] of x instead of row i of a replicated
        // copy. EPI: the fused [gate; up] bank with silu(gate) * up applied after
        // the two projections are rounded where the plain store rounds them.
        // Activation fragments are read straight from device memory; rows past
        // the tile are clamped to its last row and never stored; 16-row fragments
        // without rows are skipped.
        template <typename T, bool DB, bool ROW_MAP, bool EPI, bool STAGE_A>
        METAL_FUNC void gather_tile(
            const device T* x,
            const device uint32_t* w,
            const device T* scales,
            const device T* biases,
            const device uint32_t* tiles,
            const device uint32_t* row_map,
            device T* y,
            const int N,
            const int K,
            const int tile,
            const int col_block,
            threadgroup T* Ws,
            threadgroup T* As,
            const uint sgid,
            const uint lane) {
          constexpr int BKP = kBK + 16 / sizeof(T);
          constexpr int kTile = kBN * BKP;
          const uint4 desc = *((const device uint4*)tiles + tile);
          const int row_start = int(desc.x);
          const uint expert = desc.y;
          const int tile_rows = int(desc.z);
          const int K_it = K / kBK;

          const int m0 = kSM * int(sgid / kWN);
          const int rows = min(int(kSM), tile_rows - m0);
          const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
          const short2 sc = BaseNAXFrag::get_coord();
          #if QWEN4_PFMOE_REGISTERS
          const uint lid = sgid * 32 + uint(sc.y + 2 * sc.x);
          using XOffset = uint;
          #else
          const uint lid = sgid * 32 + lane;
          using XOffset = size_t;
          #endif
          AffineTileLoader<T, EPI> loader(w, scales, biases, expert, N, K, col_block, lid);
          XOffset x_off[kTM][2];
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < kTM; i++) {
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < 2; h++) {
              size_t off = 0;
              if (QWEN4_PFMOE_REGISTERS ? i < m_frags : rows > 0) {
                const int r = min(int(i * 16 + sc.y + h * 8), rows - 1);
                if (STAGE_A) {
                  off = size_t(m0 + r) * size_t(kBKA) + size_t(sc.x);
                } else {
                  const int sorted_row = row_start + m0 + r;
                  const size_t xr =
                      ROW_MAP ? size_t(row_map[sorted_row]) : size_t(sorted_row);
                  off = xr * size_t(K) + size_t(sc.x);
                }
              }
              x_off[i][h] = XOffset(off);
            }
          }
          NAXTile<float, kTM, kTN> D;
          D.clear();

          auto k_step = [&](const threadgroup T* wb, const int kb, const short kk_lo,
                            const short kk_hi) {
            #if QWEN4_PFMOE_REGISTERS
            loader.fetch(kb);
            float4 scale, bias;
            STEEL_PRAGMA_UNROLL
            for (short r = 0; r < 4; r++) {
              const ushort src = ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8));
              scale[r] = simd_shuffle(loader.s, src);
              bias[r] = simd_shuffle(loader.b, src);
            }
            STEEL_PRAGMA_UNROLL
            #else
            QWEN4_PFMOE_KK_PRAGMA
            #endif
            for (short kk1 = kk_lo; kk1 < kk_hi; kk1 += kSK) {
              NAXTile<T, kTN, 2> Btile;
              #if QWEN4_PFMOE_REGISTERS
              STEEL_PRAGMA_UNROLL
              for (short kk = 0; kk < 2; kk++) {
                const short p = kk1 / 8 + kk * 2;
                const ushort4 packs = transpose_packs(uint2(loader.raw[p], loader.raw[p + 1]), lane);
                STEEL_PRAGMA_UNROLL
                for (short r = 0; r < 4; r++) {
                  STEEL_PRAGMA_UNROLL
                  for (short j = 0; j < 4; j++) {
                    const uint q = (uint(packs[r]) >> (4 * j)) & 0xfu;
                    Btile.frag_at(r / 2, kk)[(r & 1) * 4 + j] =
                        static_cast<T>(scale[r] * float(q) + bias[r]);
                  }
                }
              }
              #else
              Btile.template load<T, BKP, 1>(wb + kk1);
              #endif
              const int k = kb * kBK + kk1;
              STEEL_PRAGMA_UNROLL
              for (short i = 0; i < kTM; i++) {
                if (i < m_frags) {
                  NAXTile<T, 1, 2> Atile;
                  STEEL_PRAGMA_UNROLL
                  for (short h = 0; h < 2; h++) {
                    vec<T, 4> a0;
                    vec<T, 4> a1;
                    #if !QWEN4_PFMOE_REGISTERS
                    if (STAGE_A) {
                      const threadgroup T* ap = As + x_off[i][h] + (kk1 % kAK);
                      a0 = *(const threadgroup vec<T, 4>*)(ap);
                      a1 = *(const threadgroup vec<T, 4>*)(ap + 16);
                    } else
                    #endif
                    {
                      const device T* xp = x + x_off[i][h] + k;
                      a0 = *(const device vec<T, 4>*)(xp);
                      a1 = *(const device vec<T, 4>*)(xp + 16);
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short c = 0; c < 4; c++) {
                      Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
                      Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
                    }
                  }
                  STEEL_PRAGMA_UNROLL
                  for (short kk = 0; kk < 2; kk++) {
                    BaseNAXFrag::mma(
                        D.frag_at(i, 0),
                        D.frag_at(i, 1),
                        Atile.frag_at(0, kk),
                        metal::bool_constant<false>{},
                        Btile.frag_at(0, kk),
                        Btile.frag_at(1, kk),
                        metal::bool_constant<true>{});
                  }
                }
              }
            }
          };

          #if QWEN4_PFMOE_REGISTERS
          for (int kb = 0; kb < K_it; kb++) {
            k_step(Ws, kb, 0, kBK);
          }
          #else
          const threadgroup T* wsg = Ws + (sgid % kWN) * kSN * BKP;
          if constexpr (DB) {
            loader.fetch(0);
            loader.store(Ws);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kb = 0; kb < K_it; kb++) {
              const bool more = kb + 1 < K_it;
              if (more) {
                loader.fetch(kb + 1);
              }
              k_step(wsg + (kb & 1) * kTile, kb, 0, kBK);
              if (more) {
                loader.store(Ws + ((kb + 1) & 1) * kTile);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
          } else if constexpr (STAGE_A) {
            constexpr int kChunks = kAK / 8;
            for (int kb = 0; kb < K_it; kb++) {
              for (short s = 0; s < kBK / kAK; s++) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (s == 0) {
                  loader.fetch(kb);
                  loader.store(Ws);
                }
                const int kbase = kb * kBK + s * kAK;
                for (int c = int(lid); c < tile_rows * kChunks; c += kThreads) {
                  const int r = c / kChunks;
                  const int col = (c % kChunks) * 8;
                  const int sorted_row = row_start + r;
                  const size_t xr =
                      ROW_MAP ? size_t(row_map[sorted_row]) : size_t(sorted_row);
                  *(threadgroup vec<T, 8>*)(As + r * kBKA + col) =
                      *(const device vec<T, 8>*)(x + xr * size_t(K) + size_t(kbase + col));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                k_step(wsg, kb, short(s * kAK), short((s + 1) * kAK));
              }
            }
          } else {
            for (int kb = 0; kb < K_it; kb++) {
              threadgroup_barrier(mem_flags::mem_threadgroup);
              loader.fetch(kb);
              loader.store(Ws);
              threadgroup_barrier(mem_flags::mem_threadgroup);
              k_step(wsg, kb, 0, kBK);
            }
          }
          #endif

          if (rows <= 0) {
            return;
          }
          if constexpr (EPI) {
            const int NO = N / 2;
            NAXTile<T, kTM, 1> act;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < kTM; i++) {
              #if QWEN4_PFMOE_REGISTERS
              if (i >= m_frags) {
                act.frag_at(i, 0) = vec<T, 8>(0);
                continue;
              }
              #endif
              STEEL_PRAGMA_UNROLL
              for (short e = 0; e < BaseNAXFrag::kElemsPerFrag; e++) {
                const T g = static_cast<T>(D.frag_at(i, 0)[e]);
                const T u = static_cast<T>(D.frag_at(i, 1)[e]);
                act.frag_at(i, 0)[e] =
                    Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
              }
            }
            device T* yb = y + size_t(row_start + m0) * size_t(NO) + col_block * (kBN / 2) +
                16 * (sgid % kWN);
            if (rows >= kSM) {
              act.store(yb, NO);
            } else {
              act.store_safe(yb, NO, short2(16, short(rows)));
            }
          } else {
            device T* yb = y + size_t(row_start + m0) * size_t(N) + col_block * kBN +
                kSN * (sgid % kWN);
            if (rows >= kSM) {
              D.store(yb, N);
            } else {
              D.store_safe(yb, N, short2(kSN, short(rows)));
            }
          }
        }

        } // namespace qwen4_gqmm
        """#

    private static let source = #"""
            #if QWEN4_PFMOE_REGISTERS
            threadgroup T* Ws = nullptr;
            threadgroup T* As = nullptr;
            #else
            constexpr int BKP = qwen4_gqmm::kBK + 16 / sizeof(T);
            threadgroup T Ws[(DB ? 2 : 1) * qwen4_gqmm::kBN * BKP];
            threadgroup T As[STAGE_A ? qwen4_gqmm::kBM * qwen4_gqmm::kBKA : 1];
            #endif
            const int N = params[0];
            const int K = params[1];
            const int col_blocks = N / qwen4_gqmm::kBN;
            const uint3 tg = threadgroup_position_in_grid;
            int tile;
            int col_block;
            if (GX > 0) {
                tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
                col_block = int(tg.y % uint(col_blocks));
            } else {
                tile = int(tg.y);
                col_block = int(tg.x);
            }
            if (tile >= int(tile_count[0])) {
                return;
            }
            qwen4_gqmm::gather_tile<T, DB, ROW_MAP, EPI, STAGE_A>(
                x, w, scales, biases, tiles, row_map, y, N, K, tile, col_block, Ws, As,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """#
}
