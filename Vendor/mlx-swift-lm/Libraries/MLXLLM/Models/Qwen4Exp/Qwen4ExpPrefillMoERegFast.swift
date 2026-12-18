// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// REG_FAST: the prompt expert GEMMs of windows the record serves with its
/// register kernel (`Qwen4ExpPrefillMoENax`, 4,096-row windows by the pins)
/// run that kernel's text with two changes: 32-row tiles (two accumulator
/// fragments a SIMD group instead of four, so more SIMD groups stay resident;
/// the route sort cuts experts past 32 rows into more tiles) and the next K
/// step's weight words, scale and bias loaded while this step computes. Each
/// output element keeps the same MMA chain over the same fragments in the same
/// K order, so the bits are the register kernel's. M5 Max bench, 512 tokens:
/// gate/up 795 -> 740 us, down 408 -> 387 us.
/// Load check: bit comparison against the record's register kernel on the
/// first MoE layer's banks (random, skewed and run-length boundary routes,
/// tiles split at 32 rows), then the usual first-use checks against the stock
/// graph (kinds `pfmoe-regfast ...`). Switch: `DARKBLOOM_QWEN4_PFMOE_REG_FAST`
/// (default on) -> `enabled`, read per window; preparation runs whatever it says.
enum Qwen4ExpPrefillMoERegFast {
    static let envFlag = "DARKBLOOM_QWEN4_PFMOE_REG_FAST"
    /// Read per window; a lab process may flip it after load.
    nonisolated(unsafe) static var enabled = Qwen4ExpPrefillMoE.flag(envFlag)
    /// Preparation only (nil: `enabled`).
    @TaskLocal static var prepareOverride: Bool?
    nonisolated(unsafe) private static var verified = false
    /// The routed banks' scales and biases from the packed copy
    /// (`DARKBLOOM_QWEN4_PACKED_SCALES_PROMPT=1`, off by default): taken only when
    /// the load-time check below matched the register kernel bit for bit.
    nonisolated(unsafe) private static var packedVerified = false
    /// Tile-major launch order (the kernel's GX = 0 mapping): neighbouring
    /// threadgroups take neighbouring column blocks of one tile instead of the
    /// same column block of 32 tiles. Same threadgroups, same bits. M5 Max
    /// bench, gate/up at 512 tokens: 735 -> 710 us (random route), 728 -> 721
    /// (skewed). Read per window; checked at load whatever it says.
    /// `DARKBLOOM_QWEN4_PFMOE_REG_FAST_TILE_MAJOR`.
    nonisolated(unsafe) static var tileMajor = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_PFMOE_REG_FAST_TILE_MAJOR")
    nonisolated(unsafe) private static var tileMajorVerified = false
    static let tileRows = 32
    /// `DARKBLOOM_QWEN4_PFMOE_SPLIT_ROWS` (default on), read at first use.
    private static let splitRows = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_SPLIT_ROWS")

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-pfmoe-reg-fast] \(message)\n".utf8))
    }

    private enum SplitEarlyMode { case off, race, force }
    private static func parseMode(_ key: String) -> SplitEarlyMode {
        let r = Qwen4ExpEnvironment.snapshot[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if r == "force" { return .force }
        return ["0", "false", "off", "no"].contains(r ?? "") ? .off : .race
    }
    private static let splitEarlyMode = parseMode("DARKBLOOM_QWEN4_PFMOE_SPLIT_EARLY")
    private static let sb20Mode = parseMode("DARKBLOOM_QWEN4_PFMOE_SB20")
    nonisolated(unsafe) private static var splitEarlyServed: (up: Bool, down: Bool) = (false, false)
    nonisolated(unsafe) private static var sb20Served: (up: Bool, down: Bool) = (false, false)
    static var sb20Active: (up: Bool, down: Bool) { sb20Served }
    static func clearSB20(up: Bool, down: Bool) { if up { sb20Served.up = false }; if down { sb20Served.down = false } }

    static func disable(_ reason: String) {
        verified = false; packedVerified = false; splitEarlyServed = (false, false); coalescedServed = (false, false); sb20Served = (false, false)
        Qwen4ExpPrefillMoEAhead.disable(); log("off: \(reason)")
    }

    /// Whether a window of `tokens` tokens takes the fast kernel.
    static func applies(tokens: Int) -> Bool {
        guard prepareOverride ?? enabled, verified, Qwen4ExpPrefillMoENax.gemmEnabled else {
            return false
        }
        let schedule = Qwen4ExpPrefillMoENax.schedule(tokens: tokens)
        return schedule.tileRows == 64 && schedule.depthK == 128
            && Qwen4ExpPrefillMoENax.registersServe(rows: tokens * 8)
    }

    /// Dense BF16 register path. Fetch the gate/up activations as early as
    /// down's, shuffle the two factors together, and walk more expert tiles
    /// per output block. Keep the original grid for packed weights and tile-major launches.
    private static let wideEarly = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_WIDE_EARLY")

    /// The original launches walk eight tiles per column block, ahead of the tile-major
    /// order; off, the tile-major order serves (or 32 tiles without it).
    /// `DARKBLOOM_QWEN4_PFMOE_GRID8` (default on), read at first use.
    private static let gridX = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_GRID8") ? 8 : 32
    /// `DARKBLOOM_QWEN4_PFMOE_EARLY_X` (default on), read at first use.
    private static let earlyX = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_EARLY_X")
    /// Coalesced 128-bit `uint4` weight loads in `AffineTileLoader::fetch`.
    /// Kill: `DARKBLOOM_QWEN4_PFMOE_REGFAST_VEC=0`.
    private static let vecLoad = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_REGFAST_VEC")
    /// Coalesced weight batches through an 8 KiB threadgroup stage (see `makeKernel`), for the
    /// `wideEarly` register kernel: bit-checked at load on every probe route, then cold-raced
    /// head-to-head against the served kernel before the look-ahead race.
    /// `DARKBLOOM_QWEN4_PFMOE_COALESCED=0|race|force` (default race; force skips the race only).
    private static let coalescedMode = parseMode("DARKBLOOM_QWEN4_PFMOE_COALESCED")
    nonisolated(unsafe) private static var coalescedServed: (up: Bool, down: Bool) = (false, false)

    private static let kernel = makeKernel(earlyX: false)
    private static let packedKernel =
        Qwen4ExpPackedScales.promptEnabled ? makeKernel(earlyX: false, packed: true) : nil
    private static let packedDownKernel =
        Qwen4ExpPackedScales.promptEnabled && splitRows && earlyX
        ? makeKernel(earlyX: true, packed: true) : nil
    /// Both halves of a step's activations are
    /// loaded before its weights are unpacked. nil: use `kernel`.
    private static let earlyKernel = splitRows && earlyX ? makeKernel(earlyX: true) : nil
    /// Zero-spill `splitEarly` kernel (`96 GPR`, `0 B` spill, `0 B` TGP) and its 20B interleaved
    /// `sb20` twin (`94 GPR`, `0 B` spill, `-37.5%` factor DRAM), both launched at `GX = 64`.
    private static let splitEarlyKernel = splitRows && earlyX ? makeSplitEarlyKernel(sb20: false) : nil
    private static let splitEarlySB20Kernel =
        splitRows && earlyX && sb20Mode != .off ? makeSplitEarlyKernel(sb20: true) : nil
    private static let coalescedKernel =
        splitRows && earlyX && wideEarly && coalescedMode != .off
        ? makeKernel(earlyX: true, coalesced: true) : nil

    private static func makeSplitEarlyKernel(sb20: Bool) -> MLXFast.MLXFastKernel? {
        var h = Qwen4ExpPrefillMoENax.tileHeader("qwen4_gqmm", bm: 32, bn: 64, bk: 64, wm: 1, registers: true)
        if sb20 {
            let ns = "namespace qwen4_gqmm {"
            guard h.components(separatedBy: ns).count == 2 else { return nil }
            h = h.replacingOccurrences(of: ns, with: Qwen4ExpSB20Interleaved.decodeHeader + ns)
        }
        let oldF = "    const device uint32_t* p = src + kb * (kBK / 8);\n    STEEL_PRAGMA_UNROLL\n    for (short i = 0; i < kWords; i++) {\n      raw[i] = p[i];\n    }\n    const int g = (kb * kBK + col) / kGS;\n    s = float(scales[g]);\n    b = float(biases[g]);"
        let vecF = "    const device packed_uint4* p4 = (const device packed_uint4*)(src + kb * (kBK / 8));\n    r0 = uint4(p4[0]); r1 = uint4(p4[1]);"
        let sbA = "\n    const int g = (kb * kBK + col) / kGS;\n    sb = as_type<uint>(ushort2(as_type<ushort>(scales[g]), as_type<ushort>(biases[g])));"
        let eds: [(String, String)] = sb20 ? [
            ("  const device T* scales;\n  const device T* biases;\n  const short row;\n  const short col;\n  uint32_t raw[kWords];\n  float s;\n  float b;", "  const device uint32_t* pkts;\n  const short row;\n  const short col;\n  uint4 r0, r1;"),
            ("      const device T* scales_,\n      const device T* biases_,", "      const device uint32_t* pkts_,\n      const device uint32_t* meta_,"),
            ("    scales = scales_ + wr * size_t(K / kGS);\n    biases = biases_ + wr * size_t(K / kGS);", "    (void)meta_; pkts = pkts_ + wr * size_t((K / kGS) / 8) * 5u;"),
            (oldF, vecF),
            ("    const device T* scales,\n    const device T* biases,", "    const device uint32_t* scales,\n    const device uint32_t* biases,"),
        ] : [("  uint32_t raw[kWords];\n  float s;\n  float b;", "  uint4 r0, r1;\n  uint sb;"), (oldF, vecF + sbA)]
        for (o, n) in eds { guard h.components(separatedBy: o).count == 2 else { return nil }; h = h.replacingOccurrences(of: o, with: n) }
        guard let s0 = h.range(of: "  METAL_FUNC void store(threadgroup T* Ws) const thread {"),
            let s1 = h.range(of: "};\n", range: s0.upperBound ..< h.endIndex) else { return nil }
        var fm = "  METAL_FUNC void fetch_lo(const int kb) thread {\n    const device packed_uint4* p4 = (const device packed_uint4*)(src + kb * (kBK / 8));\n    r0 = uint4(p4[0]);"
        if !sb20 { fm += sbA }
        fm += "\n  }\n  METAL_FUNC void fetch_hi(const int kb) thread {\n    const device packed_uint4* p4 = (const device packed_uint4*)(src + kb * (kBK / 8));\n    r1 = uint4(p4[1]);\n  }\n"
        h.replaceSubrange(s0.lowerBound ..< s1.lowerBound, with: fm)
        guard let k0 = h.range(of: "  auto k_step = [&](const threadgroup T* wb, const int kb) {"),
            let k1 = h.range(of: "  #if QWEN4_PFMOE_REGISTERS\n  for (int kb = 0; kb < K_it; kb++) {"), k0.lowerBound < k1.lowerBound else { return nil }
        h.replaceSubrange(k0.lowerBound ..< k1.lowerBound, with: (sb20 ? sb20KStepHead : bf16KStepHead) + splitEarlyKStepTail)
        let oldL = "  for (int kb = 0; kb < K_it; kb++) {\n    k_step(Ws, kb);\n  }"
        guard h.components(separatedBy: oldL).count == 2 else { return nil }
        h = h.replacingOccurrences(of: oldL, with: "  loader.fetch(0);\n  if (m_frags <= 1) {\n    STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) k_step(Ws, kb, metal::integral_constant<short, 1>{});\n  } else {\n    STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) k_step(Ws, kb, metal::integral_constant<short, kTM>{});\n  }")
        return Qwen4ExpPrefillMoENax.build(
            name: sb20 ? "qwen4_pfmoe_nax_affine4_bm32_bk64_reg_split_early_sb20" : "qwen4_pfmoe_nax_affine4_bm32_bk64_reg_split_early",
            source: Qwen4ExpPrefillMoENax.source, header: h)
    }

    private static let bf16KStepHead = """
  auto k_step = [&](const threadgroup T* wb, const int kb, auto frags) {
    constexpr short kF = decltype(frags)::value;
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) sh_sb[r] = simd_shuffle(loader.sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));

"""

    private static let sb20KStepHead = """
  const uint sb20_lut = biases[lane];
  auto k_step = [&](const threadgroup T* wb, const int kb, auto frags) {
    constexpr short kF = decltype(frags)::value;
    const device uint32_t* pp = loader.pkts + size_t(kb >> 3) * 5u;
    const uint g8 = uint(kb & 7), pw = pp[g8 >> 1], nw = pp[4];
    const uint2 sbv = sb20i_bits((g8 & 1u) ? (pw >> 16u) : (pw & 0xFFFFu), (nw >> (4u * g8)) & 15u, sb20_lut, biases);
    const uint cur_sb = sbv.x | (sbv.y << 16u);
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) sh_sb[r] = simd_shuffle(cur_sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));

"""

    private static let splitEarlyKStepTail = #"""
    STEEL_PRAGMA_NO_UNROLL
    for (short s4 = 0; s4 < 4; s4++) {
      const int k = kb * kBK + int(s4) * 16;
      NAXTile<T, 1, 1> Acur[kF];
      STEEL_PRAGMA_UNROLL for (short i = 0; i < kF; i++) {
        STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
          const vec<T, 4> a0 = *(const device vec<T, 4>*)(x + x_off[i][h] + k);
          STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) Acur[i].frag_at(0, 0)[h * 4 + c] = a0[c];
        }
      }
      const uint2 w2 = (s4 == 0) ? uint2(loader.r0.x, loader.r0.y)
          : (s4 == 1) ? uint2(loader.r0.z, loader.r0.w)
          : (s4 == 2) ? uint2(loader.r1.x, loader.r1.y) : uint2(loader.r1.z, loader.r1.w);
      if (s4 == 1 && kb + 1 < K_it) loader.fetch_lo(kb + 1);
      else if (s4 == 3 && kb + 1 < K_it) loader.fetch_hi(kb + 1);
      NAXTile<T, kTN, 1> Btile;
      const ushort4 packs = transpose_packs(w2, lane);
      STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
        const ushort2 u = as_type<ushort2>(sh_sb[r]);
        const float sr = float(as_type<T>(u.x)), br = float(as_type<T>(u.y));
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
          const uint q = (uint(packs[r]) >> (4 * j)) & 0xfu;
          Btile.frag_at(r / 2, 0)[(r & 1) * 4 + j] = static_cast<T>(sr * float(q) + br);
        }
      }
      STEEL_PRAGMA_UNROLL for (short i = 0; i < kF; i++) {
        BaseNAXFrag::mma(
            D.frag_at(i, 0), D.frag_at(i, 1), Acur[i].frag_at(0, 0),
            metal::bool_constant<false>{}, Btile.frag_at(0, 0), Btile.frag_at(1, 0),
            metal::bool_constant<true>{});
      }
    }
  };

"""#

    // The record's register kernel text with kBM 32 and the weight prefetch.
    private static func makeKernel(
        earlyX: Bool, packed: Bool = false, coalesced: Bool = false
    ) -> MLXFast.MLXFastKernel? {
        var header = Qwen4ExpPrefillMoENax.tileHeader(
            "qwen4_gqmm", bm: 32, bn: 64, bk: 64, wm: 1, registers: true)
        var edits = [
            (
                "    loader.fetch(kb);\n    float4 scale, bias;",
                """
                    // Step kb's weights were loaded during step kb - 1.
                    uint32_t cur[kWords];
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < kWords; i++) cur[i] = loader.raw[i];
                    const float cur_s = loader.s, cur_b = loader.b;
                    if (kb + 1 < K_it) loader.fetch(kb + 1);
                    float4 scale, bias;
                """
            ),
            (
                "scale[r] = simd_shuffle(loader.s, src);",
                "scale[r] = simd_shuffle(cur_s, src);"
            ),
            ("bias[r] = simd_shuffle(loader.b, src);", "bias[r] = simd_shuffle(cur_b, src);"),
            (
                "transpose_packs(uint2(loader.raw[p], loader.raw[p + 1]), lane);",
                "transpose_packs(uint2(cur[p], cur[p + 1]), lane);"
            ),
            (
                "  for (int kb = 0; kb < K_it; kb++) {\n    k_step(Ws, kb);",
                "  loader.fetch(0);\n  for (int kb = 0; kb < K_it; kb++) {\n    k_step(Ws, kb);"
            ),
        ]
        if earlyX && !packed && wideEarly {
            // The dense path is BF16. One 32-bit lane exchange carries both
            // factors. Keep the prefetched word in a local before fetching
            // the next step. The MMA inputs and their ordering stay the same.
            edits += [
                ("float s;\n  float b;", "float s;\n  float b;\n  uint factor_bits;"),
                (
                    "s = float(scales[g]);\n    b = float(biases[g]);",
                    """
                        const vec<T, 2> factors(scales[g], biases[g]);
                        factor_bits = as_type<uint>(factors);
                        s = float(factors.x);
                        b = float(factors.y);
                    """
                ),
                (
                    "const float cur_s = loader.s, cur_b = loader.b;",
                    "const uint cur_factors = loader.factor_bits;"
                ),
                (
                    "scale[r] = simd_shuffle(cur_s, src);\n      bias[r] = simd_shuffle(cur_b, src);",
                    """
                          const auto factors = as_type<vec<T, 2>>(simd_shuffle(cur_factors, src));
                          scale[r] = float(factors.x);
                          bias[r] = float(factors.y);
                    """
                ),
            ]
        }
        for (old, new) in edits {
            guard header.components(separatedBy: old).count == 2 else {
                log("kernel text changed, pattern not found once: off")
                return nil
            }
            header = header.replacingOccurrences(of: old, with: new)
        }
        if vecLoad {
            let scalarFetch = """
                    const device uint32_t* p = src + kb * (kBK / 8);
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < kWords; i++) {
                      raw[i] = p[i];
                    }
                """
            let vecFetch = """
                    if constexpr (kWords == 8) {
                      const device uint4* p4 = (const device uint4*)(src + kb * (kBK / 8));
                      const uint4 r0 = p4[0];
                      const uint4 r1 = p4[1];
                      raw[0] = r0.x; raw[1] = r0.y; raw[2] = r0.z; raw[3] = r0.w;
                      raw[4] = r1.x; raw[5] = r1.y; raw[6] = r1.z; raw[7] = r1.w;
                    } else {
                      const device uint32_t* p = src + kb * (kBK / 8);
                      STEEL_PRAGMA_UNROLL
                      for (short i = 0; i < kWords; i++) {
                        raw[i] = p[i];
                      }
                    }
                """
            if header.components(separatedBy: scalarFetch).count == 2 {
                header = header.replacingOccurrences(of: scalarFetch, with: vecFetch)
            } else {
                log("vecLoad: fetch pattern not found once: kept scalar")
            }
        }
        // Optional coalesced weight batches (`coalescedKernel`):
        // every four K steps a SIMD group reads its 32 weight rows as 128 contiguous bytes
        // per row (four lanes a row) into an 8 KiB threadgroup stage, and each lane's
        // fetch then takes its own row's 32 bytes for the step from the stage. The words
        // reaching the unpack, the transposition and the MMA chain are the same words, so
        // the output is the same; the load-time and first-use checks compare it as before.
        // Needs the vector fetch above; a text mismatch builds no coalesced kernel (nil).
        var stagedSource: String? = nil
        if coalesced && !packed {
            let coalescedEdits = [
                (
                    """
                        if constexpr (kWords == 8) {
                          const device uint4* p4 = (const device uint4*)(src + kb * (kBK / 8));
                          const uint4 r0 = p4[0];
                          const uint4 r1 = p4[1];
                    """,
                    """
                        if constexpr (kWords == 8) {
                          if ((kb & 3) == 0) {
                            // Coalesced batch: this SIMD group's 32 rows x 4 steps; lanes 4r..4r+3 read row r's 4 steps.
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            const short base = short(row & ~31);
                            STEEL_PRAGMA_UNROLL
                            for (short j = 0; j < 4; j++) {
                              const short rl = short(j * 8 + (ln >> 2));
                              const short piece = short(ln & 3);
                              const device uint4* q4 = (const device uint4*)(rowsrc(short(base + rl)) + (kb + piece) * (kBK / 8));
                              stg[(rl * 4 + piece) * 2] = q4[0];
                              stg[(rl * 4 + piece) * 2 + 1] = q4[1];
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                          }
                          const short me = short(row & 31);
                          const uint4 r0 = stg[(me * 4 + (kb & 3)) * 2];
                          const uint4 r1 = stg[(me * 4 + (kb & 3)) * 2 + 1];
                    """
                ),
                (
                    """
                      uint32_t raw[kWords];
                    """,
                    """
                      uint32_t raw[kWords];
                      threadgroup uint4* stg;
                      ushort ln;
                      const device uint32_t* wb0;
                      int nN;
                      int kK;
                      int cbk;
                      uint ex;
                      METAL_FUNC const device uint32_t* rowsrc(const short rr) const thread {
                        int r2;
                        if constexpr (EPI) {
                          const int blk = rr / 16;
                          r2 = (blk & 1) * (nN / 2) + cbk * (kBN / 2) + (blk >> 1) * 16 + (rr & 15);
                        } else {
                          r2 = cbk * kBN + rr;
                        }
                        return wb0 + (size_t(ex) * size_t(nN) + size_t(r2)) * size_t(kK / 8);
                      }
                    """
                ),
                (
                    """
                        const size_t wr = size_t(expert) * size_t(N) + size_t(r);
                    """,
                    """
                        wb0 = w; nN = N; kK = K; cbk = col_block; ex = expert;
                        const size_t wr = size_t(expert) * size_t(N) + size_t(r);
                    """
                ),
                (
                    """
                      AffineTileLoader<T, EPI> loader(w, scales, biases, expert, N, K, col_block, lid);
                    """,
                    """
                      AffineTileLoader<T, EPI> loader(w, scales, biases, expert, N, K, col_block, lid);
                      loader.stg = ((threadgroup uint4*)Ws) + sgid * 256;
                      loader.ln = ushort(lane);
                    """
                ),
            ]
            let sourceOld = "threadgroup T* Ws = nullptr;"
            let sourceNew = "threadgroup uint4 qstage[512];\nthreadgroup T* Ws = (threadgroup T*)qstage;"
            if coalescedEdits.allSatisfy({ header.components(separatedBy: $0.0).count == 2 }),
                Qwen4ExpPrefillMoENax.source.components(separatedBy: sourceOld).count == 2
            {
                for (old, new) in coalescedEdits {
                    header = header.replacingOccurrences(of: old, with: new)
                }
                stagedSource = Qwen4ExpPrefillMoENax.source.replacingOccurrences(
                    of: sourceOld, with: sourceNew)
            } else {
                log("coalesced: kernel text changed, pattern not found once: off")
                return nil
            }
        }
        // Optional third change: a tile's 16-row fragment count picks one of
        // two K loops up front instead of being tested inside every step. The
        // same MMA chain runs; a text mismatch keeps the kernel above.
        if splitRows {
            let split = [
                (
                    "auto k_step = [&](const threadgroup T* wb, const int kb) {",
                    """
                    auto k_step = [&](const threadgroup T* wb, const int kb, auto frags) {
                        constexpr short kF = decltype(frags)::value;
                    """
                ),
                (
                    "for (short i = 0; i < kTM; i++) {\n        if (i < m_frags) {",
                    "for (short i = 0; i < kF; i++) {\n        if (kF > 1 || i < m_frags) {"
                ),
                (
                    "  for (int kb = 0; kb < K_it; kb++) {\n    k_step(Ws, kb);",
                    """
                      if (m_frags <= 1) {
                        for (int kb = 0; kb < K_it; kb++) {
                          k_step(Ws, kb, metal::integral_constant<short, 1>{});
                        }
                      } else for (int kb = 0; kb < K_it; kb++) {
                        k_step(Ws, kb, metal::integral_constant<short, kTM>{});
                    """
                ),
            ]
            if split.allSatisfy({ header.components(separatedBy: $0.0).count == 2 }) {
                for (old, new) in split {
                    header = header.replacingOccurrences(of: old, with: new)
                }
            } else {
                log("split: kernel text changed, pattern not found once: off")
                if earlyX { return nil }
            }
            if earlyX {
                let a = "          NAXTile<T, 1, 2> Atile;"
                let b = "          STEEL_PRAGMA_UNROLL\n          for (short kk = 0; kk < 2; kk++) {\n            BaseNAXFrag::mma("
                let c = "    float4 scale, bias;\n"
                guard [a, b, c].allSatisfy({ header.components(separatedBy: $0).count == 2 }),
                    let from = header.range(of: a), let to = header.range(of: b),
                    from.lowerBound < to.lowerBound
                else {
                    log("early activations: kernel text changed: off")
                    return nil
                }
                header.replaceSubrange(
                    from.lowerBound ..< to.lowerBound,
                    with: "          thread NAXTile<T, 1, 2>& Atile = Aall[kk1 / kSK][i];\n")
                header = header.replacingOccurrences(of: c, with: earlyLoads + c)
            }
        }
        // Optional fourth change (`DARKBLOOM_QWEN4_MAGIC_PROMPT_EXPERT`, off): the
        // nibble `q` (below 16) reaches the multiply as the exact float
        // `as_type<float>(0x4B000000u | q) - 2^23` instead of an integer-to-float
        // conversion. The same float, so the same product, fused add and rounding
        // to bf16; the load check below compares with the record's kernel as before.
        if Qwen4ExpMagicDecodeExt.promptExpert {
            let old = "scale[r] * float(q) + bias[r]"
            if header.components(separatedBy: old).count == 2 {
                header =
                    Qwen4ExpMagicDecodeExt.function
                    + header.replacingOccurrences(
                        of: old, with: "scale[r] * qwen4_magic_u(q) + bias[r]")
            } else {
                log("magic nibble: kernel text changed, pattern not found once: kept")
            }
        }
        if packed {
            // The same text with the loader's scale and bias rebuilt from the
            // packed copy: `scales` is the u16 array, `biases` the nibble words.
            var source = Qwen4ExpPrefillMoENax.source
            let headerEdits = [
                ("const device T* scales;", "const device uint16_t* scales;"),
                (
                    "const device T* biases;",
                    "const device uint32_t* biases;\n  const device uint32_t* tbl;\n  int esLo;\n  int dLo;"
                ),
                ("const device T* scales_,", "const device uint16_t* scales_,"),
                (
                    "const device T* biases_,",
                    "const device uint32_t* biases_,\n      const device uint32_t* tbl_,\n      const device int32_t* qprm,"
                ),
                (
                    "biases = biases_ + wr * size_t(K / kGS);",
                    "biases = biases_ + (wr * size_t(K / kGS)) / 8;\n    tbl = tbl_;\n    esLo = qprm[0];\n    dLo = qprm[1];"
                ),
                (
                    "s = float(scales[g]);",
                    "const float2 sb = qwen4_sb20(uint(scales[g]), (biases[g >> 3] >> (4u * uint(g & 7))) & 15u, esLo, dLo, tbl);\n    s = sb.x;"
                ),
                ("b = float(biases[g]);", "b = sb.y;"),
                ("const device T* scales,", "const device uint16_t* scales,"),
                (
                    "const device T* biases,",
                    "const device uint32_t* biases,\n    const device uint32_t* tbl,\n    const device int32_t* qprm,"
                ),
                (
                    "AffineTileLoader<T, EPI> loader(w, scales, biases, expert, N, K, col_block, lid);",
                    "AffineTileLoader<T, EPI> loader(w, scales, biases, tbl, qprm, expert, N, K, col_block, lid);"
                ),
            ]
            let sourceEdit = (
                "x, w, scales, biases, tiles, row_map, y, N, K, tile, col_block, Ws,",
                "x, w, scales, biases, tbl, qprm, tiles, row_map, y, N, K, tile, col_block, Ws,"
            )
            for (old, new) in headerEdits {
                guard header.components(separatedBy: old).count == 2 else {
                    log("packed scales: kernel text changed, pattern not found once: off")
                    return nil
                }
                header = header.replacingOccurrences(of: old, with: new)
            }
            guard source.components(separatedBy: sourceEdit.0).count == 2 else {
                log("packed scales: kernel body changed: off")
                return nil
            }
            source = source.replacingOccurrences(of: sourceEdit.0, with: sourceEdit.1)
            return MLXFast.metalKernel(
                name: "qwen4_pfmoe_nax_affine4_bm32_bk64_reg_pf_sb20" + (earlyX ? "_ex" : ""),
                inputNames: [
                    "x", "w", "scales", "biases", "tiles", "tile_count", "params", "row_map",
                    "tbl", "qprm",
                ],
                outputNames: ["y"], source: source,
                header: MiMoV26NAXMetalSources.mlxHeader + "\n" + Qwen4ExpPackedScales.header
                    + "\n" + header + "\n",
                ensureRowContiguous: true)
        }
        return Qwen4ExpPrefillMoENax.build(
            name: "qwen4_pfmoe_nax_affine4_bm32_bk64_reg_pf"
                + (earlyX ? (wideEarly ? "_ex_pair" : "_ex") : "") + (stagedSource != nil ? "_co" : ""),
            source: stagedSource ?? Qwen4ExpPrefillMoENax.source, header: header)
    }

    private static let earlyLoads = """
            NAXTile<T, 1, 2> Aall[kBK / kSK][kF];
            STEEL_PRAGMA_UNROLL
            for (short q = 0; q < kBK / kSK; q++) {
              STEEL_PRAGMA_UNROLL
              for (short i = 0; i < kF; i++) {
                STEEL_PRAGMA_UNROLL
                for (short h = 0; h < 2; h++) {
                  const device T* xp = x + x_off[i][h] + kb * kBK + q * kSK;
                  const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
                  const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
                  STEEL_PRAGMA_UNROLL
                  for (short c = 0; c < 4; c++) {
                    Aall[q][i].frag_at(0, 0)[h * 4 + c] = a0[c];
                    Aall[q][i].frag_at(0, 1)[h * 4 + c] = a1[c];
                  }
                }
              }
            }

        """

    static func supports(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, swiGLU: Bool
    ) -> Bool {
        guard kernel != nil, sorted.tileRows == tileRows, weight.ndim == 3,
            weight.dim(0) == 256, x.dtype == .bfloat16, x.size <= Int(UInt32.max),
            Qwen4ExpNAXGateUp.supports(
                x: x, ids: sorted.ids, rowMap: rowMap, weight: weight, scales: scales,
                biases: biases)
        else { return false }
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        return (swiGLU && rowMap != nil && n == 1024 && k == 2048)
            || (!swiGLU && rowMap == nil && n == 2048 && k == 512)
    }

    static func launch(
        x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, swiGLU: Bool,
        tileMajor major: Bool? = nil, packed: Bool? = nil, splitEarly: Bool? = nil,
        coalesced: Bool? = nil, sb20: Bool? = nil
    ) -> MLXArray {
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        let byTile = major ?? (tileMajor && tileMajorVerified && gridX == 32)
        let usePacked = packed ?? (packedVerified && Qwen4ExpPackedScales.promptEnabled)
        let wide = wideEarly && !usePacked && earlyKernel != nil && x.dtype == .bfloat16
        if usePacked,
            let copy = Qwen4ExpPackedScales.bank(for: weight),
            let found = swiGLU ? packedKernel : packedDownKernel ?? packedKernel
        {
            let gx = byTile ? 0 : gridX
            let grid =
                byTile
                ? (n / 64 * 32, sorted.maxTiles * 2, 1)
                : (gx * 32, ((sorted.maxTiles + gx - 1) / gx) * (n / 64) * 2, 1)
            return found(
                [
                    x.reshaped([-1, k]), weight, copy.p, copy.nibbles, sorted.tiles,
                    sorted.tileCount, MLXArray([Int32(n), Int32(k)]), rowMap ?? sorted.ids,
                    copy.table, copy.params,
                ],
                template: [
                    ("T", x.dtype), ("DB", false), ("ROW_MAP", rowMap != nil), ("EPI", swiGLU),
                    ("GX", gx),
                ],
                grid: grid, threadGroup: (32, 2, 1),
                outputShapes: [[sorted.ids.size, 1, swiGLU ? n / 2 : n]],
                outputDTypes: [x.dtype])[0]
        }
        // Persistent-accumulator look-ahead (`Qwen4ExpPrefillMoEAhead`, cold-raced head-to-head).
        if major == nil, packed == nil, splitEarly == nil, coalesced == nil, sb20 == nil,
            let y = Qwen4ExpPrefillMoEAhead.launch(
                x: x, sorted: sorted, rowMap: rowMap, weight: weight, scales: scales,
                biases: biases, gateUp: swiGLU)
        {
            return y
        }
        // An opt-in form (`Qwen4ExpPromptExpertForms`) of the dense path only: where the packed
        // scales above apply, they win. The load-time runs name an order (`major`) and skip it.
        if major == nil, packed == nil, splitEarly == nil, coalesced == nil, sb20 == nil,
            let y = Qwen4ExpPromptExpertForms.launch(
                x: x, sorted: sorted, rowMap: rowMap, weight: weight, scales: scales,
                biases: biases, gateUp: swiGLU)
        {
            return y
        }
        let wantSB20 =
            (sb20 ?? (!byTile && coalesced != true && splitEarly != true
                && (swiGLU ? sb20Served.up : sb20Served.down)))
            && x.dtype == .bfloat16
        let sbHit = wantSB20 && splitEarlySB20Kernel != nil
            ? Qwen4ExpSB20Interleaved.bank(forWeight: weight, scales: scales, biases: biases) : nil
        let useSplit =
            sbHit == nil && (splitEarly ?? (!byTile && (swiGLU ? splitEarlyServed.up : splitEarlyServed.down)))
            && splitEarlyKernel != nil && x.dtype == .bfloat16
        let useEarly = wide || (!swiGLU && !wideEarly)
        let useCoalesced =
            sbHit == nil && (coalesced ?? (!byTile && (swiGLU ? coalescedServed.up : coalescedServed.down)))
            && coalescedKernel != nil && wide && !byTile && k % (4 * 64) == 0
        let gx = byTile ? 0 : ((sbHit != nil || useSplit || wide) && gridX == 8 ? 64 : gridX)
        let grid = gx == 0
            ? (n / 64 * 32, sorted.maxTiles * 2, 1)
            : (gx * 32, ((sorted.maxTiles + gx - 1) / gx) * (n / 64) * 2, 1)
        let project = sbHit != nil ? splitEarlySB20Kernel!
            : (useCoalesced ? coalescedKernel! : (useSplit ? splitEarlyKernel! : (useEarly ? earlyKernel ?? kernel! : kernel!)))
        return project(
            [
                x.reshaped([-1, k]), weight, sbHit?.pkts ?? scales, sbHit?.meta ?? biases,
                sorted.tiles, sorted.tileCount, MLXArray([Int32(n), Int32(k)]), rowMap ?? sorted.ids,
            ],
            template: [("T", x.dtype), ("DB", false), ("ROW_MAP", rowMap != nil), ("EPI", swiGLU), ("GX", gx)],
            grid: grid, threadGroup: (32, 2, 1),
            outputShapes: [[sorted.ids.size, 1, swiGLU ? n / 2 : n]], outputDTypes: [x.dtype])[0]
    }

    /// One expert projection of a window on 32-row tiles, checked on first use
    /// against `fallback`.
    static func project(
        _ kind: String, _ input: MLXArray, owned: Qwen4ExpPrefillMoE.Sorted?,
        rowMap: MLXArray?, bank: Qwen4ExpSparseMoePrefill.Bank, swiGLU: Bool, experts: Int,
        fallback: () -> MLXArray
    ) -> MLXArray {
        guard let owned,
            supports(
                x: input, sorted: owned, rowMap: rowMap, weight: bank.weight,
                scales: bank.scales, biases: bank.biases, swiGLU: swiGLU)
        else { return fallback() }
        return Qwen4ExpNAXGateUp.checked(
            "pfmoe-regfast \(kind) bm32", rows: owned.ids.size, experts: experts,
            kernel: {
                launch(
                    x: input, sorted: owned, rowMap: rowMap, weight: bank.weight,
                    scales: bank.scales, biases: bank.biases, swiGLU: swiGLU)
            },
            stock: fallback)
    }

    /// The load-time bit check against the record's register kernel; true when
    /// the fast kernel may serve. Pass spread real layers (`blocks`, e.g. 8 layers
    /// = `1.07-2.14 GB >> 48 MB` SLC) so every DRAM-bound race is truly cold.
    static func prepare(block: Qwen35SparseMoeBlock) -> Bool {
        prepare(blocks: [block])
    }

    static func prepare(blocks: [Qwen35SparseMoeBlock]) -> Bool {
        verified = false
        splitEarlyServed = (false, false)
        coalescedServed = (false, false)
        sb20Served = (false, false)
        guard kernel != nil, Qwen4ExpPrefillMoENax.gemmEnabled, let block = blocks.first,
            let banks = Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP)
        else {
            log("off: kernel, owned GEMMs or 4-bit banks unavailable")
            return false
        }
        let start = DispatchTime.now().uptimeNanoseconds
        var state: UInt64 = 0x2F6B_1D3A_94C7_5E01
        func next() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return state >> 33
        }
        func bf16(_ shape: [Int]) -> MLXArray {
            let n = shape.reduce(1, *)
            let values: [Float] = (0 ..< n).map { _ in Float(Int(next() % 2001) - 1000) / 500 }
            return MLXArray(values).reshaped(shape).asType(.bfloat16)
        }
        // Eight distinct experts a token; `hot` of them from experts 0 ..< 8.
        func route(_ tokens: Int, hot: Bool) -> [UInt32] {
            var ids = [UInt32]()
            for _ in 0 ..< tokens {
                var chosen = [UInt32]()
                let hotCount = hot ? Int(next() % 5) : 0
                while chosen.count < 8 {
                    let e =
                        chosen.count < hotCount
                        ? UInt32(next() % 8) : UInt32(8 + next() % 248)
                    if !chosen.contains(e) { chosen.append(e) }
                }
                ids += chosen
            }
            return ids
        }
        // Expert run lengths 1, 15, 16, 17, 31, 32, 33, 63, 64, 65 over 128 tokens.
        func boundaryRoute() -> [UInt32] {
            var rows = [[UInt32]](repeating: [], count: 128)
            var nextExpert: UInt32 = 0
            for (len, from) in [
                (1, 0), (15, 0), (16, 0), (17, 0), (31, 0), (32, 0), (33, 0), (63, 33), (64, 33),
                (65, 33),
            ] {
                for t in from ..< from + len { rows[t].append(nextExpert) }
                nextExpert += 1
            }
            var filler: UInt32 = 32
            for t in 0 ..< 128 {
                while rows[t].count < 8 {
                    if !rows[t].contains(filler) { rows[t].append(filler) }
                    filler = filler >= 255 ? 32 : filler + 1
                }
            }
            return rows.flatMap { $0 }
        }
        let routes: [(String, Int, [UInt32])] = [
            ("random", 512, route(512, hot: false)), ("skewed", 512, route(512, hot: true)),
            ("boundary", 128, boundaryRoute()),
        ]
        var lines = [String]()
        var tileMajorOK = true
        var splitEarlyOK: (up: Bool, down: Bool) = (
            splitEarlyMode != .off && splitEarlyKernel != nil,
            splitEarlyMode != .off && splitEarlyKernel != nil
        )
        var coalescedOK: (up: Bool, down: Bool) = (coalescedKernel != nil, coalescedKernel != nil)
        var sb20OK: (up: Bool, down: Bool) = (splitEarlySB20Kernel != nil, splitEarlySB20Kernel != nil)
        if sb20OK.up || sb20OK.down {
            if sb20OK.up {
                sb20OK.up = Qwen4ExpSB20Interleaved.packBank(
                    weight: banks.gateUp.weight, scales: banks.gateUp.scales, biases: banks.gateUp.biases)
            }
            if sb20OK.down {
                sb20OK.down = Qwen4ExpSB20Interleaved.packBank(
                    weight: banks.down.weight, scales: banks.down.scales, biases: banks.down.biases)
            }
        }
        var packedOK = Qwen4ExpPackedScales.promptEnabled && packedKernel != nil
        Qwen4ExpPromptExpertForms.begin()
        Qwen4ExpPrefillMoEAhead.begin()
        var fullRoutes = [(sorted: Qwen4ExpPrefillMoE.Sorted, xUp: MLXArray, xDown: MLXArray)]()
        var aheadProbes = [Qwen4ExpPrefillMoEAhead.RaceProbe]()
        let ok: Bool =
            (try? withError { error -> Bool in
                for (name, tokens, ids) in routes {
                    let flat = MLXArray(ids)
                    func reference() -> (ids: MLXArray, inverse: MLXArray, rowMap: MLXArray) {
                        let order = argSort(flat)
                        return (flat[order], argSort(order), order.floorDivide(8).asType(.uint32))
                    }
                    guard
                        let s64 = Qwen4ExpPrefillMoE.sort(
                            flat: flat, tileRows: 64, reference: reference),
                        let s32 = Qwen4ExpPrefillMoE.sort(
                            flat: flat, tileRows: tileRows, reference: reference)
                    else {
                        lines.append("\(name): route sort unavailable")
                        return false
                    }
                    let xGateUp = bf16([tokens, 2048])
                    let xDown = bf16([tokens * 8, 512])
                    if name == "random" || name == "skewed" {
                        fullRoutes.append((s32, xGateUp, xDown))
                    }
                    for gateUp in [true, false] {
                        let bank = gateUp ? banks.gateUp : banks.down
                        let x = gateUp ? xGateUp : xDown
                        guard
                            supports(
                                x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil,
                                weight: bank.weight, scales: bank.scales, biases: bank.biases,
                                swiGLU: gateUp)
                        else {
                            lines.append("\(name) \(gateUp ? "gateup" : "down"): unsupported")
                            return false
                        }
                        let want = Qwen4ExpPrefillMoENax.launchRegisters(
                            x: x, sorted: s64, rowMap: gateUp ? s64.rowMap : nil,
                            weight: bank.weight, scales: bank.scales, biases: bank.biases,
                            swiGLU: gateUp)
                        let got = launch(
                            x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil,
                            weight: bank.weight, scales: bank.scales, biases: bank.biases,
                            swiGLU: gateUp, tileMajor: false, splitEarly: false, coalesced: false, sb20: false)
                        let byTile = launch(
                            x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil,
                            weight: bank.weight, scales: bank.scales, biases: bank.biases,
                            swiGLU: gateUp, tileMajor: true, splitEarly: false, coalesced: false, sb20: false)
                        let seGot: MLXArray? = (gateUp ? splitEarlyOK.up : splitEarlyOK.down)
                            ? launch(
                                x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil,
                                weight: bank.weight, scales: bank.scales, biases: bank.biases,
                                swiGLU: gateUp, tileMajor: false, splitEarly: true, coalesced: false, sb20: false)
                            : nil
                        let coGot: MLXArray? = (gateUp ? coalescedOK.up : coalescedOK.down)
                            ? launch(
                                x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil,
                                weight: bank.weight, scales: bank.scales, biases: bank.biases,
                                swiGLU: gateUp, tileMajor: false, packed: false, splitEarly: false,
                                coalesced: true, sb20: false)
                            : nil
                        let sbGot: MLXArray? = (gateUp ? sb20OK.up : sb20OK.down)
                            ? launch(
                                x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil,
                                weight: bank.weight, scales: bank.scales, biases: bank.biases,
                                swiGLU: gateUp, tileMajor: false, packed: false, splitEarly: false,
                                coalesced: false, sb20: true)
                            : nil
                        // The packed form, when its switch is on: same bits as `want`.
                        var packedGot: MLXArray?
                        if Qwen4ExpPackedScales.promptEnabled {
                            if packedOK, Qwen4ExpPackedScales.bank(for: bank.weight) != nil {
                                packedGot = launch(
                                    x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil,
                                    weight: bank.weight, scales: bank.scales,
                                    biases: bank.biases, swiGLU: gateUp, tileMajor: false,
                                    packed: true)
                            } else {
                                packedOK = false
                            }
                        }
                        try error.check()
                        CBv2DeferredHostFill.resolveBeforeEvaluation()
                        try checkedEval(want, got, byTile, s64.ids, s32.ids)
                        if let packedGot {
                            try checkedEval(packedGot)
                            if !Qwen4ExpPrefillMoE.sameBits(want, packedGot) {
                                packedOK = false
                                lines.append("\(name) \(gateUp ? "gateup" : "down") packed scales: DIFFERENT")
                            }
                        }
                        if let seGot {
                            try checkedEval(seGot)
                            if !Qwen4ExpPrefillMoE.sameBits(want, seGot) {
                                if gateUp { splitEarlyOK.up = false } else { splitEarlyOK.down = false }
                                lines.append("\(name) \(gateUp ? "gateup" : "down") splitEarly: DIFFERENT")
                            }
                        }
                        if let coGot {
                            try checkedEval(coGot)
                            if !Qwen4ExpPrefillMoE.sameBits(want, coGot) {
                                if gateUp { coalescedOK.up = false } else { coalescedOK.down = false }
                                lines.append("\(name) \(gateUp ? "gateup" : "down") coalesced: DIFFERENT")
                            }
                        }
                        if let sbGot {
                            try checkedEval(sbGot)
                            if !Qwen4ExpPrefillMoE.sameBits(want, sbGot) {
                                if gateUp { sb20OK.up = false } else { sb20OK.down = false }
                                lines.append("\(name) \(gateUp ? "gateup" : "down") sb20: DIFFERENT")
                            }
                        }
                        let same =
                            Qwen4ExpPrefillMoE.sameBits(s64.ids, s32.ids)
                            && Qwen4ExpPrefillMoE.sameBits(want, got)
                        if !Qwen4ExpPrefillMoE.sameBits(want, byTile) {
                            tileMajorOK = false
                            lines.append("\(name) \(gateUp ? "gateup" : "down") tile-major: DIFFERENT")
                        }
                        lines.append(
                            "\(name) \(gateUp ? "gateup" : "down") \(got.shape): "
                                + (same ? "same" : "DIFFERENT"))
                        if !same { return false }
                        Qwen4ExpPromptExpertForms.compare(
                            want, x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil, bank: bank,
                            gateUp: gateUp)
                        Qwen4ExpPrefillMoEAhead.compare(
                            want, x: x, sorted: s32, rowMap: gateUp ? s32.rowMap : nil, bank: bank,
                            gateUp: gateUp)
                    }
                }
                return true
            }) ?? false
        if ok, !fullRoutes.isEmpty {
            let nU = sb20OK.up || Qwen4ExpPrefillMoEAhead.passingSB20.up
            let nD = sb20OK.down || Qwen4ExpPrefillMoEAhead.passingSB20.down
            if blocks.count >= 2 {
                for (bi, blk) in blocks.enumerated() {
                    guard let bk = Qwen4ExpSparseMoePrefill.expertBanks(blk.switchMLP) else { continue }
                    if bi > 0 {
                        if nU { _ = Qwen4ExpSB20Interleaved.packBank(weight: bk.gateUp.weight, scales: bk.gateUp.scales, biases: bk.gateUp.biases) }
                        if nD { _ = Qwen4ExpSB20Interleaved.packBank(weight: bk.down.weight, scales: bk.down.scales, biases: bk.down.biases) }
                    }
                    let rt = fullRoutes[bi % fullRoutes.count]
                    aheadProbes.append(.init(gateUp: true, x: rt.xUp, sorted: rt.sorted, rowMap: rt.sorted.rowMap, bank: bk.gateUp))
                    aheadProbes.append(.init(gateUp: false, x: rt.xDown, sorted: rt.sorted, rowMap: nil, bank: bk.down))
                }
            } else {
                for rt in fullRoutes {
                    aheadProbes.append(.init(gateUp: true, x: rt.xUp, sorted: rt.sorted, rowMap: rt.sorted.rowMap, bank: banks.gateUp))
                    aheadProbes.append(.init(gateUp: false, x: rt.xDown, sorted: rt.sorted, rowMap: nil, bank: banks.down))
                }
            }
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        verified = ok
        Qwen4ExpPromptExpertForms.finish(ok)
        func runStage(
            _ mode: SplitEarlyMode, _ passed: (up: Bool, down: Bool),
            _ setWin: (Bool) -> Void, _ evalOne: (Qwen4ExpPrefillMoEAhead.RaceProbe, Bool, Bool) -> MLXArray
        ) -> [String] {
            var notes = [String]()
            guard ok, mode != .off else { return notes }
            for gateUp in [true, false] {
                let tag = gateUp ? "up" : "down"
                guard gateUp ? passed.up : passed.down else { notes.append("\(tag)=bad"); continue }
                if mode == .force { setWin(gateUp); notes.append("\(tag)=forced"); continue }
                var ps = [Qwen4ExpPrefillMoEAhead.RaceProbe]()
                for p in aheadProbes where p.gateUp == gateUp { ps.append(p) }
                guard !ps.isEmpty else { continue }
                let res = try? withError { fault -> (won: Bool, ratio: Double) in
                    let r = try Qwen4ExpPrefillMoEAhead.coldRace(pairs: ps.count >= 6 ? 8 : 12, cutoff: 0.985) { alt in
                        var outs = [MLXArray](); outs.reserveCapacity(ps.count)
                        for p in ps { outs.append(evalOne(p, gateUp, alt)) }
                        try fault.check(); return outs
                    }
                    try fault.check(); return r
                }
                if let res {
                    if res.won { setWin(gateUp) }
                    notes.append(String(format: "%@=%.4f(%@)", tag, res.ratio, res.won ? "win" : "kept"))
                }
            }
            return notes
        }
        let seNotes = runStage(splitEarlyMode, splitEarlyOK, { if $0 { splitEarlyServed.up = true } else { splitEarlyServed.down = true } }) { p, g, alt in
            launch(x: p.x, sorted: p.sorted, rowMap: p.rowMap, weight: p.bank.weight, scales: p.bank.scales, biases: p.bank.biases, swiGLU: g, tileMajor: false, packed: false, splitEarly: alt, coalesced: false, sb20: false)
        }
        var coNotes = [String]()
        if coalescedKernel != nil {
            coNotes = runStage(coalescedMode, coalescedOK, { if $0 { coalescedServed.up = true } else { coalescedServed.down = true } }) { p, g, alt in
                launch(x: p.x, sorted: p.sorted, rowMap: p.rowMap, weight: p.bank.weight, scales: p.bank.scales, biases: p.bank.biases, swiGLU: g, tileMajor: false, packed: alt ? false : nil, coalesced: alt, sb20: false)
            }
        }
        let sbNotes = runStage(sb20Mode, sb20OK, { if $0 { sb20Served.up = true } else { sb20Served.down = true } }) { p, g, alt in
            launch(x: p.x, sorted: p.sorted, rowMap: p.rowMap, weight: p.bank.weight, scales: p.bank.scales, biases: p.bank.biases, swiGLU: g, tileMajor: false, packed: alt ? false : nil, sb20: alt)
        }
        if splitEarlyMode != .force && coalescedMode != .force && sb20Mode != .force {
            Qwen4ExpPrefillMoEAhead.finish(ok, probes: aheadProbes)
        }
        packedVerified = ok && packedOK && Qwen4ExpPackedScales.promptEnabled
        tileMajorVerified = ok && tileMajorOK
        var summary = "load-time check against the register kernel: \(ok ? "ok" : "failed, off"); "
        summary += "tile-major \(tileMajorVerified ? "same" : "off") (switch \(tileMajor ? "on" : "off")); "
        if !seNotes.isEmpty { summary += "splitEarly[\(seNotes.joined(separator: ", "))]; " }
        if !coNotes.isEmpty { summary += "coalesced[\(coNotes.joined(separator: ", "))]; " }
        if !sbNotes.isEmpty { summary += "sb20[\(sbNotes.joined(separator: ", "))]; " }
        if Qwen4ExpPackedScales.promptEnabled { summary += "packed scales \(packedVerified ? "same" : "off"); " }
        summary += lines.joined(separator: "; ")
        summary += String(format: "; %.0f ms; switch \(enabled ? "on" : "off")", ms)
        log(summary)
        return ok
    }
}
