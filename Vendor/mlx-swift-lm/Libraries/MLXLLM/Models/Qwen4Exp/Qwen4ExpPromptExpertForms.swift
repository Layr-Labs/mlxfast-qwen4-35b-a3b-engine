// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Other forms of the prompt's routed expert launches (`Qwen4ExpPrefillMoERegFast`,
/// 32-row tiles). On by default as `1w`, `2w` and `SHARED_LAST=1`; `0` turns each off:
///
/// - `DARKBLOOM_QWEN4_PFMOE_FORM_UP`, `.._FORM_DOWN`: `1`, `2` or `4`, with or
///   without a `w`. The number is how many neighbouring blocks of 64 weight rows a
///   threadgroup takes one after the other (chain): the tile is set up once, and
///   the next block's first weights load during the last step of this one. `w`
///   (wide): in a tile of up to 16 rows one SIMD group takes all 64 weight rows of
///   a block and reads the tile's activations once, where two groups took 32 each
///   and both read them. `1` is today's shape in this file's text (a control).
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
        var name: String { "\(chain)\(wide ? "w" : "")" }
    }

    private static func value(_ key: String, _ standard: String) -> String? {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_" + key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let raw, !raw.isEmpty else { return standard }
        return raw == "0" ? nil : raw
    }
    private static func form(_ key: String, _ standard: String) -> Form? {
        guard var raw = value(key, standard) else { return nil }
        let wide = raw.hasSuffix("w")
        if wide { raw.removeLast() }
        guard let chain = Int(raw), [1, 2, 4].contains(chain) else {
            log("\(key): not a form")
            return nil
        }
        return Form(chain: chain, wide: wide)
    }
    private static let up = form("PFMOE_FORM_UP", "1w")
    private static let down = form("PFMOE_FORM_DOWN", "2w")
    static let sharedLast = value("SHARED_LAST", "1") == "1"

    /// Zero-spill `packed_uint4` split-prefetch V2 forms (`0 B` spill vs incumbent
    /// `144 B / 160 B`, dual-route raced on both `skewed` and `random`).
    /// `DARKBLOOM_QWEN4_PFMOE_FORM_V2=0` keeps incumbent; `=force` / `=force_uq` skips race.
    private static let v2Mode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_FORM_V2"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    private static let v2Enabled = !["0", "false", "off", "no"].contains(v2Mode)

    private enum Impl: String, Sendable {
        case v1
        case v2Usub = "v2-usub"
        case v2Uq = "v2-uq"
    }

    private struct StageTrial {
        var v1 = false
        var v2Usub = false
        var v2Uq = false
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var served: (up: Impl?, down: Impl?) = (nil, nil)
    nonisolated(unsafe) private static var trial: (up: StageTrial, down: StageTrial) = (
        StageTrial(), StageTrial()
    )

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-prompt-expert-forms] \(message)\n".utf8))
    }

    // MARK: Load

    static func disable() {
        lock.withLock {
            served = (nil, nil)
            trial = (StageTrial(), StageTrial())
        }
    }

    static func begin() {
        lock.withLock {
            served = (nil, nil)
            let upOn = up != nil
            let downOn = down != nil
            trial = (
                StageTrial(v1: upOn, v2Usub: upOn && v2Enabled, v2Uq: upOn && v2Enabled),
                StageTrial(v1: downOn, v2Usub: downOn && v2Enabled, v2Uq: downOn && v2Enabled)
            )
        }
    }

    private static func checkBits(
        _ want: MLXArray, _ form: Form, impl: Impl, x: MLXArray,
        sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        bank: Qwen4ExpSparseMoePrefill.Bank, gateUp: Bool
    ) -> Bool {
        (try? withError { fault -> Bool in
            let got = run(
                form, impl: impl, x: x, sorted: sorted, rowMap: rowMap, weight: bank.weight,
                scales: bank.scales, biases: bank.biases, gateUp: gateUp)
            try fault.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(want, got)
            return want.shape == got.shape && Qwen4ExpPrefillMoE.sameBits(want, got)
        }) ?? false
    }

    /// One route and bank: incumbent + zero-spill V2 forms against `want`.
    static func compare(
        _ want: MLXArray, x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        bank: Qwen4ExpSparseMoePrefill.Bank, gateUp: Bool
    ) {
        guard let form = gateUp ? up : down else { return }
        let cur = lock.withLock { gateUp ? trial.up : trial.down }
        var next = cur
        if cur.v1 {
            if !checkBits(want, form, impl: .v1, x: x, sorted: sorted, rowMap: rowMap, bank: bank, gateUp: gateUp) {
                next.v1 = false
            }
        }
        if cur.v2Usub {
            if !checkBits(want, form, impl: .v2Usub, x: x, sorted: sorted, rowMap: rowMap, bank: bank, gateUp: gateUp) {
                next.v2Usub = false
            }
        }
        if cur.v2Uq {
            if !checkBits(want, form, impl: .v2Uq, x: x, sorted: sorted, rowMap: rowMap, bank: bank, gateUp: gateUp) {
                next.v2Uq = false
            }
        }
        lock.withLock { if gateUp { trial.up = next } else { trial.down = next } }
    }

    private static func raceDualRoute(
        _ form: Form, candidate: Impl, incumbent: Impl?,
        skewed: Qwen4ExpPrefillMoEAhead.RaceProbe, random: Qwen4ExpPrefillMoEAhead.RaceProbe,
        gateUp: Bool
    ) -> Bool {
        let stage = gateUp ? "up" : "down"
        let baseName = incumbent?.rawValue ?? "stock"
        let pairs: [(String, Qwen4ExpPrefillMoEAhead.RaceProbe, Double)] = [
            ("skewed", skewed, 0.99),
            ("random", random, 0.995),
        ]
        for (rname, probe, cutoff) in pairs {
            let label = "pfmoe-forms \(stage) \(form.name) \(candidate.rawValue) vs \(baseName) \(rname)"
            let won: Bool = (try? withError { fault -> Bool in
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    label, outputs: 1, trials: 16, cutoff: cutoff
                ) { alternate, _ in
                    let y: MLXArray
                    if alternate {
                        y = run(
                            form, impl: candidate, x: probe.x, sorted: probe.sorted,
                            rowMap: probe.rowMap, weight: probe.bank.weight,
                            scales: probe.bank.scales, biases: probe.bank.biases, gateUp: gateUp)
                    } else if let inc = incumbent {
                        y = run(
                            form, impl: inc, x: probe.x, sorted: probe.sorted,
                            rowMap: probe.rowMap, weight: probe.bank.weight,
                            scales: probe.bank.scales, biases: probe.bank.biases, gateUp: gateUp)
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
            if !won { return false }
        }
        return true
    }

    static func finish(_ ok: Bool, probes: [Qwen4ExpPrefillMoEAhead.RaceProbe] = []) {
        guard ok else {
            lock.withLock { served = (nil, nil) }
            for (name, form) in [("up", up), ("down", down)] {
                guard let form else { continue }
                log("\(name) \(form.name): DIFFERENT or failed, today's kernel")
            }
            return
        }
        let snap = lock.withLock { trial }
        func pick(gateUp: Bool, form: Form?, st: StageTrial) -> Impl? {
            guard let form else { return nil }
            if v2Mode == "force" || v2Mode == "force_usub" {
                if st.v2Usub { return .v2Usub }
            } else if v2Mode == "force_uq" {
                if st.v2Uq { return .v2Uq }
            }
            var skewedProbe: Qwen4ExpPrefillMoEAhead.RaceProbe?
            var randomProbe: Qwen4ExpPrefillMoEAhead.RaceProbe?
            for p in probes where p.gateUp == gateUp {
                if p.routeName == "skewed" { skewedProbe = p }
                if p.routeName == "random" { randomProbe = p }
            }
            guard let skewed = skewedProbe, let random = randomProbe else { return nil }
            // Start from stock `Qwen4ExpPrefillMoERegFast` (`nil`) so no form
            // (especially 144 B-spill `v1`) can shadow stock without beating it
            // on BOTH `skewed` and `random` routes.
            var best: Impl? = nil
            var candidates: [(Impl, Bool)] = []
            if v2Enabled {
                candidates.append((.v2Usub, st.v2Usub))
                candidates.append((.v2Uq, st.v2Uq))
            }
            candidates.append((.v1, st.v1))
            for (cand, exact) in candidates where exact {
                if raceDualRoute(
                    form, candidate: cand, incumbent: best,
                    skewed: skewed, random: random, gateUp: gateUp)
                {
                    best = cand
                }
            }
            return best
        }
        let chosenUp = pick(gateUp: true, form: up, st: snap.up)
        let chosenDown = pick(gateUp: false, form: down, st: snap.down)
        lock.withLock { served = (chosenUp, chosenDown) }
        for (name, form, chosen) in [("up", up, chosenUp), ("down", down, chosenDown)] {
            guard let form else { continue }
            if let chosen {
                log("\(name) \(form.name): bit-exact, used (\(chosen.rawValue))")
            } else {
                log("\(name) \(form.name): DIFFERENT or failed, today's kernel")
            }
        }
    }

    // MARK: Launch

    /// The checked form's launch, or nil: today's.
    static func launch(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool
    ) -> MLXArray? {
        guard let form = gateUp ? up : down,
            let impl = lock.withLock({ gateUp ? served.up : served.down })
        else { return nil }
        return run(
            form, impl: impl, x: x, sorted: sorted, rowMap: rowMap, weight: weight, scales: scales,
            biases: biases, gateUp: gateUp)
    }

    private static func run(
        _ form: Form, impl: Impl = .v1, x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted,
        rowMap: MLXArray?, weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool
    ) -> MLXArray {
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        let gx = 8
        let groups = (sorted.maxTiles + gx - 1) / gx * (n / 64 / form.chain)
        let baseTemplate: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("N", n), ("K", k), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
            ("EARLY", !gateUp), ("CHAIN", form.chain), ("WIDE", form.wide), ("GX", gx),
        ]
        let activeKernel: MLXFast.MLXFastKernel
        let template: [(String, any KernelTemplateArg)]
        switch impl {
        case .v1:
            activeKernel = kernel
            template = baseTemplate
        case .v2Usub:
            activeKernel = kernelV2
            template = baseTemplate + [("UNROLL_SUB", true)]
        case .v2Uq:
            activeKernel = kernelV2
            template = baseTemplate + [("UNROLL_SUB", false)]
        }
        return activeKernel(
            [
                x.reshaped([-1, k]), weight, scales, biases, sorted.tiles, sorted.tileCount,
                rowMap ?? sorted.ids,
            ],
            template: template,
            grid: (gx * 32, groups * 2, 1), threadGroup: (32, 2, 1),
            outputShapes: [[sorted.ids.size, 1, gateUp ? n / 2 : n]], outputDTypes: [x.dtype])[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_prompt_expert_forms",
        inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
        outputNames: ["y"], source: source,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n"
            + Qwen4ExpPrefillMoENax.tileHeader(
                "qwen4_forms", bm: 32, bn: 64, bk: 64, wm: 1, registers: true)
            + header + "\n",
        ensureRowContiguous: true)

    private static let kernelV2 = MLXFast.metalKernel(
        name: "qwen4_prompt_expert_forms_v2",
        inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
        outputNames: ["y"], source: sourceV2,
        header: MiMoV26NAXMetalSources.mlxHeader + "\n"
            + Qwen4ExpPrefillMoENax.tileHeader(
                "qwen4_forms", bm: 32, bn: 64, bk: 64, wm: 1, registers: true)
            + headerV2 + "\n",
        ensureRowContiguous: true)

    private static let sourceV2 = """
        constexpr int BLOCKS = N / 64 / CHAIN;
        const uint3 tg = threadgroup_position_in_grid;
        const int tile = int(tg.y / uint(BLOCKS)) * GX + int(tg.x);
        if (tile >= int(tile_count[0])) {
          return;
        }
        qwen4_forms_v2::expert_tile<T, N, K, ROW_MAP, EPI, EARLY, CHAIN, WIDE, UNROLL_SUB>(
            x, w, scales, biases, tiles, row_map, y, tile, int(tg.y % uint(BLOCKS)) * CHAIN,
            simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """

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

    // Zero-spill V2: single pointer set (`DualChainLoader`), 2x128b `packed_uint4`
    // loads, split half-step prefetch, 16-deep slice streaming (110-120 GPR, 0B spill).
    private static let headerV2 = #"""
namespace qwen4_forms_v2 {
template <typename T, int N, int K, bool EPI, int H>
struct DualChainLoader {
  STEEL_CONST int kBlockRows = EPI ? 32 : 64;
  STEEL_CONST int kHalfRows = EPI ? 16 : 32;
  const device uint32_t* src;
  const device T* scales;
  const device T* biases;
  uint4 r0[H], r1[H];
  T s[H], b[H];
  METAL_FUNC DualChainLoader(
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
  METAL_FUNC void fetch_all(const int step) thread {
    const int c = step / (K / 64), kb = step % (K / 64);
    const int woff = c * kBlockRows * (K / 8) + kb * 8, soff = c * kBlockRows * (K / 64) + kb;
    STEEL_PRAGMA_UNROLL for (short h = 0; h < H; h++) {
      const device packed_uint4* p = (const device packed_uint4*)(src + woff + h * kHalfRows * (K / 8));
      r0[h] = uint4(p[0]); r1[h] = uint4(p[1]);
      s[h] = scales[soff + h * kHalfRows * (K / 64)];
      b[h] = biases[soff + h * kHalfRows * (K / 64)];
    }
  }
  METAL_FUNC void fetch_lo(const int step) thread {
    const int c = step / (K / 64), kb = step % (K / 64);
    const int woff = c * kBlockRows * (K / 8) + kb * 8, soff = c * kBlockRows * (K / 64) + kb;
    STEEL_PRAGMA_UNROLL for (short h = 0; h < H; h++) {
      const device packed_uint4* p = (const device packed_uint4*)(src + woff + h * kHalfRows * (K / 8));
      r0[h] = uint4(p[0]);
      s[h] = scales[soff + h * kHalfRows * (K / 64)];
      b[h] = biases[soff + h * kHalfRows * (K / 64)];
    }
  }
  METAL_FUNC void fetch_hi(const int step) thread {
    const int c = step / (K / 64), kb = step % (K / 64);
    const int woff = c * kBlockRows * (K / 8) + kb * 8;
    STEEL_PRAGMA_UNROLL for (short h = 0; h < H; h++) {
      const device packed_uint4* p = (const device packed_uint4*)(src + woff + h * kHalfRows * (K / 8));
      r1[h] = uint4(p[1]);
    }
  }
};
template <typename T>
METAL_FUNC void unpack_16(
    thread NAXTile<T, 2, 1>& B, const uint2 raw2, const float4 scale, const float4 bias,
    const uint lane) {
  const ushort4 packs = qwen4_forms::transpose_packs(raw2, lane);
  STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
    STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
      const uint q = (uint(packs[r]) >> (4 * j)) & 0xfu;
      B.frag_at(r / 2, 0)[(r & 1) * 4 + j] = static_cast<T>(scale[r] * float(q) + bias[r]);
    }
  }
}
template <typename T>
METAL_FUNC void load_x_16(
    thread NAXTile<T, 1, 1>& A, const device T* x, const thread uint* off, const int k) {
  STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
    const vec<T, 4> a0 = *(const device vec<T, 4>*)(x + off[h] + k);
    STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) A.frag_at(0, 0)[h * 4 + c] = a0[c];
  }
}
template <typename T, int N, int K, bool EPI, bool EARLY, int F, int H>
METAL_FUNC void step_sub(
    thread NAXTile<float, F, 2> (&D)[H], const thread DualChainLoader<T, N, K, EPI, H>& ld,
    const thread float4 (&scale)[H], const thread float4 (&bias)[H], const device T* x,
    const thread uint (*x_off)[2], const int kb, const short q, const short sub, const uint lane) {
  const int k = kb * 64 + q * 32 + sub * 16;
  NAXTile<T, 1, 1> A[F];
  if constexpr (EARLY) {
    STEEL_PRAGMA_UNROLL for (short i = 0; i < F; i++) load_x_16(A[i], x, x_off[i], k);
  }
  STEEL_PRAGMA_UNROLL for (short h = 0; h < H; h++) {
    const uint4 w4 = (q == 0) ? ld.r0[h] : ld.r1[h];
    const uint2 raw2 = (sub == 0) ? uint2(w4.x, w4.y) : uint2(w4.z, w4.w);
    NAXTile<T, 2, 1> B;
    unpack_16(B, raw2, scale[h], bias[h], lane);
    if constexpr (!EARLY) {
      if (h == 0) { STEEL_PRAGMA_UNROLL for (short i = 0; i < F; i++) load_x_16(A[i], x, x_off[i], k); }
    }
    STEEL_PRAGMA_UNROLL for (short i = 0; i < F; i++) {
      BaseNAXFrag::mma(
          D[h].frag_at(i, 0), D[h].frag_at(i, 1), A[i].frag_at(0, 0),
          metal::bool_constant<false>{}, B.frag_at(0, 0), B.frag_at(1, 0),
          metal::bool_constant<true>{});
    }
  }
}
template <typename T, int N, int K, bool EPI, bool EARLY, int CHAIN, int F, int H, bool UNROLL_SUB>
METAL_FUNC void expert_blocks(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, device T* y, const thread uint (*x_off)[2],
    const uint expert, const int row_start, const int rows, const int block,
    const uint half0, const short2 sc, const uint lane) {
  constexpr int STEPS = K / 64;
  const uint row = half0 * 32 + uint(sc.y + 2 * sc.x);
  DualChainLoader<T, N, K, EPI, H> ld(w, scales, biases, expert, block, row);
  ld.fetch_all(0);
  STEEL_PRAGMA_NO_UNROLL for (int c = 0; c < CHAIN; c++) {
    NAXTile<float, F, 2> D[H];
    STEEL_PRAGMA_UNROLL for (short h = 0; h < H; h++) D[h].clear();
    STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < STEPS; kb++) {
      const int step = c * STEPS + kb;
      float4 scale[H], bias[H];
      STEEL_PRAGMA_UNROLL for (short h = 0; h < H; h++) {
        const float sv = float(ld.s[h]), bv = float(ld.b[h]);
        STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
          const ushort src = ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8));
          scale[h][r] = simd_shuffle(sv, src);
          bias[h][r] = simd_shuffle(bv, src);
        }
      }
      if constexpr (UNROLL_SUB && H == 1) {
        STEEL_PRAGMA_NO_UNROLL for (short q = 0; q < 2; q++) {
          STEEL_PRAGMA_UNROLL for (short sub = 0; sub < 2; sub++) {
            step_sub<T, N, K, EPI, EARLY, F, H>(D, ld, scale, bias, x, x_off, kb, q, sub, lane);
          }
          if (step + 1 < CHAIN * STEPS) {
            if (q == 0) ld.fetch_lo(step + 1); else ld.fetch_hi(step + 1);
          }
        }
      } else {
        STEEL_PRAGMA_NO_UNROLL for (short sub = 0; sub < 2; sub++) {
          step_sub<T, N, K, EPI, EARLY, F, H>(D, ld, scale, bias, x, x_off, kb, 0, sub, lane);
        }
        if (step + 1 < CHAIN * STEPS) ld.fetch_lo(step + 1);
        STEEL_PRAGMA_NO_UNROLL for (short sub = 0; sub < 2; sub++) {
          step_sub<T, N, K, EPI, EARLY, F, H>(D, ld, scale, bias, x, x_off, kb, 1, sub, lane);
        }
        if (step + 1 < CHAIN * STEPS) ld.fetch_hi(step + 1);
      }
    }
    STEEL_PRAGMA_UNROLL for (short h = 0; h < H; h++) {
      if constexpr (EPI) {
        NAXTile<T, F, 1> act;
        STEEL_PRAGMA_UNROLL for (short i = 0; i < F; i++) {
          STEEL_PRAGMA_UNROLL for (short e = 0; e < BaseNAXFrag::kElemsPerFrag; e++) {
            const T g = static_cast<T>(D[h].frag_at(i, 0)[e]);
            const T u = static_cast<T>(D[h].frag_at(i, 1)[e]);
            act.frag_at(i, 0)[e] = qwen4_forms::Qwen4NAXMultiply()(
                qwen4_forms::Qwen4NAXMultiply()(g, qwen4_forms::Qwen4NAXSigmoid()(g)), u);
          }
        }
        device T* yb = y + size_t(row_start) * size_t(N / 2) + (block + c) * 32 + 16 * (int(half0) + h);
        if (rows >= F * 16) act.store(yb, N / 2); else act.store_safe(yb, N / 2, short2(16, short(rows)));
      } else {
        device T* yb = y + size_t(row_start) * size_t(N) + (block + c) * 64 + 32 * (int(half0) + h);
        if (rows >= F * 16) D[h].store(yb, N); else D[h].store_safe(yb, N, short2(32, short(rows)));
      }
    }
  }
}
template <typename T, int N, int K, bool ROW_MAP, bool EPI, bool EARLY, int CHAIN, bool WIDE, bool UNROLL_SUB>
METAL_FUNC void expert_tile(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const device uint32_t* row_map,
    device T* y, const int tile, const int block, const uint sgid, const uint lane) {
  static_assert(N / 64 % CHAIN == 0, "whole chains");
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int row_start = int(desc.x), rows = int(desc.z);
  const bool one = rows <= 16;
  if (rows <= 0 || (WIDE && one && sgid != 0)) return;
  const short2 sc = BaseNAXFrag::get_coord();
  uint x_off[2][2];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) {
    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
      x_off[i][h] = 0;
      if (i == 0 || !one) {
        const int sorted_row = row_start + min(int(i * 16 + sc.y + h * 8), rows - 1);
        const uint xr = ROW_MAP ? row_map[sorted_row] : uint(sorted_row);
        x_off[i][h] = xr * uint(K) + uint(sc.x);
      }
    }
  }
  if (!one) {
    expert_blocks<T, N, K, EPI, EARLY, CHAIN, 2, 1, UNROLL_SUB>(
        x, w, scales, biases, y, x_off, desc.y, row_start, rows, block, sgid, sc, lane);
  } else if constexpr (WIDE) {
    expert_blocks<T, N, K, EPI, EARLY, CHAIN, 1, 2, UNROLL_SUB>(
        x, w, scales, biases, y, x_off, desc.y, row_start, rows, block, 0u, sc, lane);
  } else {
    expert_blocks<T, N, K, EPI, EARLY, CHAIN, 1, 1, UNROLL_SUB>(
        x, w, scales, biases, y, x_off, desc.y, row_start, rows, block, sgid, sc, lane);
  }
}
} // namespace qwen4_forms_v2
"""#
}
