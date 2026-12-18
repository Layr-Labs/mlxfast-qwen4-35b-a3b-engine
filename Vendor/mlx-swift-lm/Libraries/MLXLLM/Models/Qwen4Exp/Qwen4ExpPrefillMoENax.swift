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
// 9c0b7393. That loop remains the bitwise reference for both the SIMD
// register path from cba9deab and the shape-dependent layout below.
//
// What changes against Qwen4ExpNAXGateUp.launch:
// - the tile descriptors come from the route's counting sort
//   (Qwen4ExpPrefillMoE.sort), written once a layer and shared by gate/up and
//   down, instead of one scan launch per GEMM;
// - short windows (at most 24 rows per expert on average) can use one SIMD group
//   per 32 weight rows, across all 64 assignment rows. Each lane loads one
//   g64 group. Integer shuffles put each nibble in the same NAX fragment as
//   the staged path, without threadgroup memory or barriers. Disable with
//   DARKBLOOM_QWEN4_PFMOE_REGISTERS=0 to use the 128-deep staged loop, or
//   DARKBLOOM_QWEN4_PFMOE_WIDE=0 to use the standard 64-deep schedule.
// - a second checked layout gives each SIMD group just one 16-row fragment.
//   Four SIMD groups divide 128 weight rows according to the actual descriptor
//   length when windows average up to 16 assignments per expert. Disable
//   with DARKBLOOM_QWEN4_PFMOE_STRIPES=0 to keep the previous choices.
//
// Exact by construction: every output element is the same chain of 16x32x16
// tensor ops over the same activation fragment and the same dequantized
// weight values in the same K order (k = kb * kBK + kk1 + 16 kk walks 0, 16,
// 32, ... for any kBK), fp32 accumulators rounded once at the store, and the
// SwiGLU epilogue rounds gate and up to the activation dtype where the plain
// store would (the [rows, 512] activation is stored at bf16, then read by
// down at the same precision). Model preparation checks both layouts against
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
    private static let registerWeights =
        Qwen4ExpPrefillMoE.master && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_REGISTERS")
    private static let stripes = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_STRIPES")
    private enum Opt16KMode { case off, race, force }
    private static let opt16KMode: Opt16KMode = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_NAX_16K"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" { return .force }
        if ["0", "false", "off", "no"].contains(raw ?? "") { return .off }
        return .race
    }()
    private enum Layout: String {
        case staged, registers, stripes, staged16K = "staged16k",
            registersV2 = "registersV2", stripes16K = "stripes16k"
    }
    private struct Choice {
        let base: Layout
        let striped: Bool
        let baseServe: Layout
        let stripeServe: Layout
    }
    @TaskLocal static var preparing = false
    private struct Projection: Hashable {
        let gated: Bool
        let sparse: Bool
    }
    private static let choiceLock = NSLock()
    nonisolated(unsafe) private static var chosen: [Projection: Choice] = [:]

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
        var description: String { "bm\(tileRows) bk\(depthK) seg gx\(gridX)" }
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
        func run(_ layout: Layout, _ boundary: (MLXArray, MLXArray)? = nil) -> [MLXArray] {
            let isReg = layout == .registers || layout == .registersV2
            let isStripe = layout == .stripes || layout == .stripes16K
            let wm = isReg ? 1 : schedule.tileRows / 32
            let blocks = isStripe ? colBlocks / 2 : colBlocks
            let project: MLXFast.MLXFastKernel
            switch layout {
            case .staged: project = kernel(schedule)
            case .staged16K: project = kernelBM64BK128V2
            case .registers: project = registerKernel
            case .registersV2: project = registerKernelV2
            case .stripes: project = stripeKernel
            case .stripes16K: project = stripeKernel16K
            }
            return project(
                [
                    x.reshaped([-1, k]), weight, scales, biases,
                    boundary?.0 ?? sorted.tiles, boundary?.1 ?? sorted.tileCount,
                    MLXArray([Int32(n), Int32(k)]), rowMap ?? sorted.ids,
                ],
                template: [
                    ("T", x.dtype), ("DB", false), ("ROW_MAP", rowMap != nil), ("EPI", swiGLU),
                    ("GX", gx),
                ],
                grid: (gx * 32, ((sorted.maxTiles + gx - 1) / gx) * blocks * 2, wm),
                threadGroup: (32, 2, wm),
                outputShapes: [[rows, 1, swiGLU ? n / 2 : n]], outputDTypes: [x.dtype])
        }

        // Check the two A3B banks against the staged schedule, including a
        // separate check for sparse windows such as the final layer's tail.
        guard registerWeights, schedule.tileRows == 64, schedule.depthK == 128,
            weight.dim(0) == 256, x.dtype == .bfloat16, x.size <= Int(UInt32.max),
            (swiGLU && rowMap != nil && n == 1024 && k == 2048)
                || (!swiGLU && rowMap == nil && n == 2048 && k == 512)
        else { return run(.staged)[0] }
        let key = Projection(gated: swiGLU, sparse: rows <= 8 * weight.dim(0))
        // Above one 16-row fragment per expert on average, the shared B
        // reads can outweigh the small-tile savings. Keep the prior winner.
        let tryStripes = stripes && rows <= 16 * weight.dim(0)
        if let selected = choiceLock.withLock({ chosen[key] }) {
            if tryStripes && selected.striped {
                let output = run(selected.stripeServe)
                if output.count == 1 { return output[0] }
            }
            return run(selected.baseServe)[0]
        }
        let original = run(.staged)[0]
        guard preparing else { return original }

        // Synthetic preparation only. A failed trial preserves the current choice.
        func beats(
            _ candidate: Layout, _ incumbent: Layout, trials: Int? = nil, cutoff: Double = 0.98,
            force: Bool = false
        ) -> Bool {
            (try? withError { error -> Bool in
                let probe = run(candidate)
                try error.check()
                guard probe.count == 1 else { return false }
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                try checkedEval(original, probe[0])
                guard Qwen4ExpPrefillMoE.sameBits(original, probe[0]) else { return false }
                if candidate == .stripes || candidate == .stripes16K {
                    // A real router may leave one or more stripe widths untested.
                    let boundary = boundaryTiles(rows: rows)
                    let a = run(.staged, boundary)
                    let b = run(candidate, boundary)
                    try error.check()
                    guard a.count == 1, b.count == 1 else { return false }
                    try checkedEval(a[0], b[0])
                    guard Qwen4ExpPrefillMoE.sameBits(a[0], b[0]) else { return false }
                }
                if force { return true }
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "\(candidate.rawValue) expert n\(n) k\(k) rows=\(rows) vs \(incumbent.rawValue)",
                    outputs: 1, trials: trials, cutoff: cutoff
                ) { alternate, _ in
                    let result = run(alternate ? candidate : incumbent)
                    try error.check()
                    return result
                }
                try error.check()
                return faster
            }) ?? false
        }
        let base: Layout = beats(.registers, .staged) ? .registers : .staged
        let striped = tryStripes && beats(.stripes, base)
        var baseServe = base
        var stripeServe: Layout = .stripes
        if opt16KMode != .off {
            let force = opt16KMode == .force
            if base == .registers {
                if beats(.registersV2, .registers, trials: 16, cutoff: 0.99, force: force) {
                    baseServe = .registersV2
                }
            } else {
                if beats(.staged16K, .staged, trials: 16, cutoff: 0.99, force: force) {
                    baseServe = .staged16K
                }
            }
            if tryStripes && striped {
                if beats(.stripes16K, .stripes, trials: 16, cutoff: 0.99, force: force) {
                    stripeServe = .stripes16K
                }
            }
        }
        choiceLock.withLock {
            chosen[key] = Choice(
                base: base, striped: striped, baseServe: baseServe, stripeServe: stripeServe)
        }
        return original
    }

    // Exercise every stripe transition with the same activation rows. Construct
    // descriptors directly so no fabricated duplicate top-k IDs enter the sort.
    private static func boundaryTiles(rows: Int) -> (MLXArray, MLXArray) {
        let edges = [1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64]
        var tiles = [UInt32]()
        var offset = 0
        while offset < rows {
            let i = tiles.count / 4
            let length = min(i < edges.count ? edges[i] : 64, rows - offset)
            let expert = offset + length == rows ? 255 : i
            tiles += [UInt32(offset), UInt32(expert), UInt32(length), 0]
            offset += length
        }
        return (MLXArray(tiles), MLXArray([UInt32(tiles.count / 4)]))
    }

    private static func kernel(_ schedule: Schedule) -> MLXFast.MLXFastKernel {
        switch (schedule.tileRows, schedule.depthK) {
        case (64, 128): return kernelBM64BK128
        case (32, 64): return kernelBM32BK64
        default: return kernelBM64BK64
        }
    }

    private static let kernelBM64BK64 = makeKernel(tileRows: 64, depthK: 64)
    private static let kernelBM64BK128 = makeKernel(tileRows: 64, depthK: 128)
    private static let kernelBM32BK64 = makeKernel(tileRows: 32, depthK: 64)
    private static let registerKernel = makeKernel(tileRows: 64, depthK: 64, registers: true)
    private static let kernelBM64BK128V2 = build(
        name: "qwen4_pfmoe_nax_affine4_bm64_bk128_bcf16k",
        source: sourceV2,
        header: tileHeaderV2("qwen4_gqmm", bm: 64, bn: 64, bk: 128, wm: 2, registers: false))
    private static let registerKernelV2 = build(
        name: "qwen4_pfmoe_nax_affine4_bm64_bk64_reg_v2",
        source: sourceV2,
        header: tileHeaderV2("qwen4_gqmm", bm: 64, bn: 64, bk: 64, wm: 1, registers: true))

    private static func makeKernel(tileRows: Int, depthK: Int, registers: Bool = false)
        -> MLXFast.MLXFastKernel
    {
        let wm = registers ? 1 : tileRows / 32
        precondition(depthK / wm <= 64)
        let header = tileHeader(
            "qwen4_gqmm", bm: tileRows, bn: 64, bk: depthK, wm: wm, registers: registers)
        return build(
            name: "qwen4_pfmoe_nax_affine4_bm\(tileRows)_bk\(depthK)" + (registers ? "_reg" : ""),
            source: Self.source, header: header)
    }

    // A group always covers 128 weight rows. One SIMD group per 16 x 32
    // accumulator. Trade N width for K depth as more SIMD groups share B.
    // Each fetch covers 128 lanes x 64 values. Each weight is read and
    // dequantized once per descriptor, even for experts with 33 to 64 rows.
    private static let stripeKernel = build(
        name: "qwen4_pfmoe_nax_affine4_stripes",
        source: stripeSource,
        header: tileHeader("qwen4_one", bm: 16, bn: 128, bk: 64, wm: 1, registers: true)
            + "#undef QWEN4_PFMOE_REGISTERS\n"
            + tileHeader("qwen4_two", bm: 32, bn: 64, bk: 128, wm: 2, registers: false)
            + "#undef QWEN4_PFMOE_REGISTERS\n"
            + tileHeader("qwen4_four", bm: 64, bn: 32, bk: 256, wm: 4, registers: false))

    /// 16,384 B TGP (`2 TGs/core`), 0 B spill, `r4_xor` BCF + `2x packed_uint4`
    /// + 16-slice streaming variant of `stripeKernel`.
    private static let stripeKernel16K = build(
        name: "qwen4_pfmoe_nax_affine4_stripes_bcf16k",
        source: stripeSource16K,
        header: tileHeaderV2("qwen4_one", bm: 16, bn: 128, bk: 64, wm: 1, registers: true)
            + "#undef QWEN4_PFMOE_REGISTERS\n"
            + tileHeaderV2("qwen4_two", bm: 32, bn: 64, bk: 128, wm: 2, registers: false)
            + "#undef QWEN4_PFMOE_REGISTERS\n"
            + tileHeaderV2("qwen4_four", bm: 64, bn: 32, bk: 256, wm: 4, registers: false))

    static func build(name: String, source: String, header: String) -> MLXFast.MLXFastKernel
    {
        MLXFast.metalKernel(
            name: name,
            inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "params", "row_map"],
            outputNames: ["y"], source: source,
            header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n",
            ensureRowContiguous: true)
    }

    // MARK: Metal (adapted from Qwen4ExpNAXGateUpMetalSources)

    static func tileHeader(
        _ scope: String, bm: Int, bn: Int, bk: Int, wm: Int, registers: Bool
    ) -> String {
        """
        #define QWEN4_PFMOE_REGISTERS \(registers ? 1 : 0)
        using namespace metal;
        using namespace mlx::steel;

        namespace \(scope) {
        STEEL_CONST int kBM = \(bm);
        STEEL_CONST int kBN = \(bn);
        STEEL_CONST int kBK = \(bk);
        STEEL_CONST int kWM = \(wm);
        STEEL_CONST int kWN = \(bn / 32);

        """ + header + "\n"
    }

    // The loader comments describe the 64-column base case. The same
    // gate/up pairing repeats every 32 columns for kBN of 32 or 128.
    private static let header = #"""
        STEEL_CONST int kThreads = kWM * kWN * 32;
        STEEL_CONST short kSK = 32;
        STEEL_CONST short kSM = kBM / kWM;
        STEEL_CONST short kSN = kBN / kWN;
        STEEL_CONST short kTM = kSM / 16;
        STEEL_CONST short kTN = kSN / 16;
        // Affine 4-bit, group 64: every loader thread dequantizes kVPT
        // consecutive values of one weight row per K step (one group).
        STEEL_CONST int kGS = 64;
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
        template <typename T, bool DB, bool ROW_MAP, bool EPI>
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
                const int sorted_row = row_start + m0 + r;
                const size_t xr =
                    ROW_MAP ? size_t(row_map[sorted_row]) : size_t(sorted_row);
                off = xr * size_t(K) + size_t(sc.x);
              }
              x_off[i][h] = XOffset(off);
            }
          }
          NAXTile<float, kTM, kTN> D;
          D.clear();

          auto k_step = [&](const threadgroup T* wb, const int kb) {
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
            STEEL_PRAGMA_NO_UNROLL
            #endif
            for (short kk1 = 0; kk1 < kBK; kk1 += kSK) {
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
                    const device T* xp = x + x_off[i][h] + k;
                    const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
                    const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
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
            k_step(Ws, kb);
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
              k_step(wsg + (kb & 1) * kTile, kb);
              if (more) {
                loader.store(Ws + ((kb + 1) & 1) * kTile);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
          } else {
            for (int kb = 0; kb < K_it; kb++) {
              threadgroup_barrier(mem_flags::mem_threadgroup);
              loader.fetch(kb);
              loader.store(Ws);
              threadgroup_barrier(mem_flags::mem_threadgroup);
              k_step(wsg, kb);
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

        } // namespace
        """#

    static let source = #"""
            #if QWEN4_PFMOE_REGISTERS
            threadgroup T* Ws = nullptr;
            #else
            constexpr int BKP = qwen4_gqmm::kBK + 16 / sizeof(T);
            threadgroup T Ws[(DB ? 2 : 1) * qwen4_gqmm::kBN * BKP];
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
            qwen4_gqmm::gather_tile<T, DB, ROW_MAP, EPI>(
                x, w, scales, biases, tiles, row_map, y, N, K, tile, col_block, Ws,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """#

    private static func tileHeaderV2(
        _ scope: String, bm: Int, bn: Int, bk: Int, wm: Int, registers: Bool
    ) -> String {
        """
        #define QWEN4_PFMOE_REGISTERS \(registers ? 1 : 0)
        using namespace metal;
        using namespace mlx::steel;
        namespace \(scope) {
        STEEL_CONST int kBM = \(bm);
        STEEL_CONST int kBN = \(bn);
        STEEL_CONST int kBK = \(bk);
        STEEL_CONST int kWM = \(wm);
        STEEL_CONST int kWN = \(bn / 32);

        """ + headerV2 + "\n"
    }

    // Derived from `header` (keeping `tileHeader` byte-identical for REG_FAST /
    // PromptExpertForms): coalesced 2x packed_uint4 fetch, r4_xor BCF 16 KiB
    // staging, and 16-slice streaming (0 B spill, <= 16,384 B TGP on g17s).
    private static let headerV2: String = {
        var h = header
        let edits: [(String, String)] = [
            (
                """
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < kWords; i++) {
                      raw[i] = p[i];
                    }
                """,
                """
                    if constexpr (kWords == 8) {
                      const packed_uint4 v0 = *(const device packed_uint4*)p;
                      const packed_uint4 v1 = *(const device packed_uint4*)(p + 4);
                      raw[0] = v0.x; raw[1] = v0.y; raw[2] = v0.z; raw[3] = v0.w;
                      raw[4] = v1.x; raw[5] = v1.y; raw[6] = v1.z; raw[7] = v1.w;
                    } else {
                      STEEL_PRAGMA_UNROLL
                      for (short i = 0; i < kWords; i++) raw[i] = p[i];
                    }
                """
            ),
            (
                """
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
                """,
                """
                  METAL_FUNC void store(threadgroup T* Ws) const thread {
                    constexpr int kPS = kBN * 16;
                    const int rb = (int(row) >> 2) * 64 + (int(row) & 3) * 8;
                    const int o0 = ((int(row) >> 2) & 1) * 32, o1 = o0 ^ 32, p0 = int(col) >> 4;
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < kWords; i++) {
                      vec<T, 8> v;
                      STEEL_PRAGMA_UNROLL
                      for (short j = 0; j < 8; j++) v[j] = static_cast<T>(s * float((raw[i] >> (4 * j)) & 0xfu) + b);
                      *(threadgroup vec<T, 8>*)(Ws + (p0 + (int(i) >> 1)) * kPS + rb + ((i & 1) ? o1 : o0)) = v;
                    }
                  }
                """
            ),
            (
                """
                  constexpr int BKP = kBK + 16 / sizeof(T);
                  constexpr int kTile = kBN * BKP;
                """,
                """
                  constexpr int kPS = kBN * 16;
                  constexpr int kTile = kBN * kBK;
                """
            ),
            (
                """
                    for (short kk1 = 0; kk1 < kBK; kk1 += kSK) {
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
                            const device T* xp = x + x_off[i][h] + k;
                            const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
                            const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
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
                """,
                """
                    for (short p = 0; p < kBK / 16; p++) {
                      NAXTile<T, kTN, 1> Btile;
                      #if QWEN4_PFMOE_REGISTERS
                      const ushort4 packs = transpose_packs(uint2(loader.raw[2 * p], loader.raw[2 * p + 1]), lane);
                      STEEL_PRAGMA_UNROLL
                      for (short r = 0; r < 4; r++) {
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < 4; j++) {
                          Btile.frag_at(r / 2, 0)[(r & 1) * 4 + j] =
                              static_cast<T>(scale[r] * float((uint(packs[r]) >> (4 * j)) & 0xfu) + bias[r]);
                        }
                      }
                      #else
                      const threadgroup T* pb = wb + int(p) * kPS;
                      STEEL_PRAGMA_UNROLL
                      for (short ni = 0; ni < 2; ni++) {
                        const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(pb + ni * 256);
                        const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(pb + ni * 256 + 128);
                        STEEL_PRAGMA_UNROLL
                        for (short c = 0; c < 4; c++) { Btile.frag_at(ni, 0)[c] = u0[c]; Btile.frag_at(ni, 0)[4 + c] = u1[c]; }
                      }
                      #endif
                      const int k = kb * kBK + int(p) * 16;
                      STEEL_PRAGMA_UNROLL
                      for (short i = 0; i < kTM; i++) {
                        if (i < m_frags) {
                          NAXTile<T, 1, 1> Atile;
                          STEEL_PRAGMA_UNROLL
                          for (short h = 0; h < 2; h++) {
                            const vec<T, 4> a0 = *(const device vec<T, 4>*)(x + x_off[i][h] + k);
                            STEEL_PRAGMA_UNROLL
                            for (short c = 0; c < 4; c++) Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
                          }
                          BaseNAXFrag::mma(
                              D.frag_at(i, 0), D.frag_at(i, 1), Atile.frag_at(0, 0),
                              metal::bool_constant<false>{}, Btile.frag_at(0, 0), Btile.frag_at(1, 0),
                              metal::bool_constant<true>{});
                        }
                      }
                    }
                """
            ),
            (
                "  const threadgroup T* wsg = Ws + (sgid % kWN) * kSN * BKP;",
                "  const int lo = (int(sc.y) >> 2) * 64 + (((int(sc.x) >> 3) ^ (int(sc.y) >> 2)) & 1) * 32 + (int(sc.y) & 3) * 8 + (int(sc.x) & 7);\n"
                    + "  const threadgroup T* wsg = Ws + int(sgid % kWN) * int(kSN) * 16 + lo;"
            ),
        ]
        for (target, replacement) in edits {
            precondition(h.contains(target), "headerV2 splice mismatch")
            h = h.replacingOccurrences(of: target, with: replacement)
        }
        return h
    }()

    private static let sourceV2: String = {
        let old = "    constexpr int BKP = qwen4_gqmm::kBK + 16 / sizeof(T);\n    threadgroup T Ws[(DB ? 2 : 1) * qwen4_gqmm::kBN * BKP];"
        let rep = "    threadgroup T Ws[(DB ? 2 : 1) * qwen4_gqmm::kBN * qwen4_gqmm::kBK];"
        precondition(source.contains(old), "sourceV2 splice mismatch")
        return source.replacingOccurrences(of: old, with: rep)
    }()

    private static let stripeSource = #"""
            // Four SIMD groups. All lanes select the same path and participate
            // in every staged fetch, even when the last 16 rows are empty.
            threadgroup T Ws[64 * (128 + 8)];
            const int N = params[0];
            const int K = params[1];
            const int blocks = N / 128;
            const uint3 tg = threadgroup_position_in_grid;
            const int tile = int(tg.y / uint(blocks)) * GX + int(tg.x);
            if (tile >= int(tile_count[0])) {
                return;
            }
            const int block = int(tg.y % uint(blocks));
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint rows = tiles[tile * 4 + 2];
            if (rows <= 16) {
                qwen4_one::gather_tile<T, false, ROW_MAP, EPI>(
                    x, w, scales, biases, tiles, row_map, y, N, K, tile, block, Ws, sg, lane);
            } else if (rows <= 32) {
                STEEL_PRAGMA_NO_UNROLL
                for (int j = 0; j < 2; j++) {
                    qwen4_two::gather_tile<T, false, ROW_MAP, EPI>(
                        x, w, scales, biases, tiles, row_map, y, N, K, tile,
                        block * 2 + j, Ws, sg, lane);
                }
            } else {
                STEEL_PRAGMA_NO_UNROLL
                for (int j = 0; j < 4; j++) {
                    qwen4_four::gather_tile<T, false, ROW_MAP, EPI>(
                        x, w, scales, biases, tiles, row_map, y, N, K, tile,
                        block * 4 + j, Ws, sg, lane);
                }
            }
        """#

    private static let stripeSource16K: String = {
        let old = "threadgroup T Ws[64 * (128 + 8)];"
        let rep = "threadgroup T Ws[64 * 128];"
        precondition(stripeSource.contains(old), "stripeSource16K splice mismatch")
        return stripeSource.replacingOccurrences(of: old, with: rep)
    }()
}

// For Qwen4ExpPrefillMoERegFast: the record's load-time layout choice, and its
// register kernel as the bit reference.
extension Qwen4ExpPrefillMoENax {
    /// Whether the load-time choice serves windows of `rows` sorted rows with
    /// the register kernel, without stripes, for both projections.
    static func registersServe(rows: Int, experts: Int = 256) -> Bool {
        let sparse = rows <= 8 * experts
        let tryStripes = stripes && rows <= 16 * experts
        return choiceLock.withLock {
            [true, false].allSatisfy { gated in
                guard let c = chosen[Projection(gated: gated, sparse: sparse)] else { return false }
                return c.base == .registers && !(tryStripes && c.striped)
            }
        }
    }

    /// The record's register kernel on `sorted`'s 64-row tiles.
    static func launchRegisters(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, swiGLU: Bool
    ) -> MLXArray {
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        let gx = 32
        return registerKernel(
            [
                x.reshaped([-1, k]), weight, scales, biases, sorted.tiles, sorted.tileCount,
                MLXArray([Int32(n), Int32(k)]), rowMap ?? sorted.ids,
            ],
            template: [
                ("T", x.dtype), ("DB", false), ("ROW_MAP", rowMap != nil), ("EPI", swiGLU),
                ("GX", gx),
            ],
            grid: (gx * 32, ((sorted.maxTiles + gx - 1) / gx) * (n / 64) * 2, 1),
            threadGroup: (32, 2, 1),
            outputShapes: [[sorted.ids.size, 1, swiGLU ? n / 2 : n]], outputDTypes: [x.dtype])[0]
    }
}
