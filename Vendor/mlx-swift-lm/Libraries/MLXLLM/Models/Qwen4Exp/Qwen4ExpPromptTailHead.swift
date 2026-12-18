// Copyright © 2026 Eigen Labs Inc.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The output head of a long teacher-forced forward (the stepper's timed
/// prompt: all prompt tokens in one `cbv2Forward`, of which only the last
/// position's logits are read) over the last `rows` positions only, plus a
/// load-time 1-row NAX specialization (`qwen4_prompt_tail_head_nax_6bit`)
/// computing ONLY the kept last row in `qmm_t_nax`'s exact `BaseNAXFrag::mma`
/// accumulation order when bit-exact (`0-ULP`) and `< 0.98` faster than the
/// 64-row path.
///
/// Kill: `DARKBLOOM_QWEN4_PROMPT_TAIL_HEAD=0` (full head),
///       `DARKBLOOM_QWEN4_PROMPT_TAIL_1ROW=0` (64-row tail),
///       `DARKBLOOM_QWEN4_PROMPT_TAIL_1ROW_COALESCED=0` (legacy 1-row scalar).
enum Qwen4ExpPromptTailHead {
    static let environmentKey = "DARKBLOOM_QWEN4_PROMPT_TAIL_HEAD"

    static let rows = 64

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static let oneRowEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PROMPT_TAIL_1ROW"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static let coalescedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PROMPT_TAIL_1ROW_COALESCED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private struct Bank {
        let sources: [MLXArray]
        let identities: [UInt]
        let stream: StreamOrDevice
        let launch: MLXFast.MLXFastKernel.Launch
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var bank: Bank?

    private static func identities(_ arrays: [MLXArray]) -> [UInt]? {
        var ids: [UInt] = []
        for array in arrays {
            var id: UInt = 0
            var canCache = false
            guard _mlx_array_constant_cache_identity(&id, &canCache, array.ctx) == 0, canCache
            else { return nil }
            ids.append(id)
        }
        return ids
    }

    static func logits(
        _ hidden: MLXArray, linear: QuantizedLinear? = nil, head: (MLXArray) -> MLXArray,
        enabled: Bool = enabledInProcess
    ) -> MLXArray {
        guard enabled, hidden.ndim == 3, hidden.dim(1) > rows,
            CBv2CertifiedTokenRequest.current == nil
        else { return head(hidden) }
        let length = hidden.dim(1)
        if let linear, oneRowEnabled, hidden.dim(0) == 1, hidden.dtype == .bfloat16,
            let biases = linear.biases, let active = lock.withLock({ bank }),
            active.stream == .default,
            identities([linear.weight, linear.scales, biases]) == active.identities,
            let out = active.launch([
                hidden[0..., (length - 1)..., 0...], linear.weight, linear.scales, biases,
            ]).first
        {
            return out
        }
        let tail = hidden[0..., (length - rows)..., 0...]
        let logits = head(tail)
        return logits[0..., (rows - 1)..., 0...]
    }

    static func prepare(_ linear: Linear?) {
        lock.withLock { bank = nil }
        guard enabledInProcess, oneRowEnabled, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpHCPrefillNax.available,
            let head = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: head)) == ObjectIdentifier(QuantizedLinear.self),
            head.mode == .affine, head.bits == 6, head.groupSize == 64,
            head.bias == nil, head.globalScale == nil, let biases = head.biases,
            head.weight.dtype == .uint32, head.weight.ndim == 2,
            head.scales.dtype == .bfloat16, biases.dtype == .bfloat16,
            head.scales.shape == biases.shape
        else { return }
        let n = head.weight.dim(0)
        let k = (head.weight.dim(1) * 16) / 3
        guard n >= 128, n % 128 == 0, k >= 64, k % 64 == 0,
            head.weight.dim(1) == (k * 3) / 16,
            head.scales.shape == [n, k / 64]
        else { return }

        let sources = [head.weight, head.scales, biases].map { array -> MLXArray in
            var copy = mlx_array_new()
            mlx_array_set(&copy, array.ctx)
            return MLXArray(copy)
        }
        guard let ids = identities(sources) else { return }
        let stream = StreamOrDevice.default

        var selectedLabel = "kept 64-row"
        let candidates: [(String, MLXFast.MLXFastKernel)] =
            coalescedEnabled
            ? [("coalesced", coalescedOneRowKernel), ("legacy", oneRowKernel)]
            : [("legacy", oneRowKernel)]
        var selected: Bank?
        for (variant, kernel) in candidates {
            let attempt: Bank? = try? withError { error -> Bank? in
                let launch = kernel.prepare(
                    template: [("T", DType.bfloat16), ("K", k), ("N", n)],
                    grid: (32, 4, n / 128), threadGroup: (32, 4, 1),
                    outputShapes: [[1, 1, n]], outputDTypes: [.bfloat16])
                try error.check()
                var tails = [MLXArray]()
                for (i, scale) in [Float(0.5), 4, 0.01].enumerated() {
                    let tail = (MLXRandom.normal(
                        [1, rows, k], key: MLXRandom.key(UInt64(0x5054_4800 + i))) * scale)
                        .asType(.bfloat16)
                    let last = tail[0..., (rows - 1)..., 0...]
                    let want = head(tail)[0..., (rows - 1)..., 0...]
                    guard let got = launch([last, sources[0], sources[1], sources[2]]).first,
                        got.shape == want.shape, got.dtype == want.dtype
                    else { return nil }
                    try error.check()
                    let same = arrayEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
                    try error.check()
                    try checkedEval(same)
                    guard same.item(Bool.self) else { return nil }
                    tails.append(tail)
                }
                guard tails.count == 3 else { return nil }
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "prompt tail 1-row head (\(variant))", outputs: 1
                ) { useOneRow, i in
                    let tail = tails[i]
                    if useOneRow {
                        return launch([
                            tail[0..., (rows - 1)..., 0...], sources[0], sources[1], sources[2],
                        ])
                    }
                    return [head(tail)[0..., (rows - 1)..., 0...]]
                }
                try error.check()
                guard faster else { return nil }
                return Bank(sources: sources, identities: ids, stream: stream, launch: launch)
            }
            if let attempt {
                selected = attempt
                selectedLabel = "selected (\(variant))"
                break
            }
        }
        lock.withLock { bank = selected }
        let msg = "[qwen4-prompt-tail-1row] load-time self-check: \(selectedLabel)\n"
        FileHandle.standardError.write(Data(msg.utf8))
    }

    private static let transposeHeader = #"""
METAL_FUNC uint4 qwen4_transpose_p24(uint4 p, uint lane) {
  const bool high = (lane & 8u) != 0, odd = (lane & 1u) != 0;
  const uint a0 = simd_shuffle_xor(high ? p.x : p.z, ushort(8));
  const uint a1 = simd_shuffle_xor(high ? p.y : p.w, ushort(8));
  const uint2 lo = high ? uint2(a0, a1) : uint2(p.x, p.y);
  const uint2 hi = high ? uint2(p.z, p.w) : uint2(a0, a1);
  const uint b0 = simd_shuffle_xor(odd ? lo.x : lo.y, ushort(1));
  const uint b1 = simd_shuffle_xor(odd ? hi.x : hi.y, ushort(1));
  return odd ? uint4(b0, lo.y, b1, hi.y) : uint4(lo.x, b0, hi.x, b1);
}
"""#

    private static let coalescedOneRowKernel = MLXFast.metalKernel(
        name: "qwen4_prompt_tail_head_nax_6bit_coalesced",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: #"""
typedef typename BaseNAXFrag::template dtype_frag_t<T> frag_t;
const int col = (int(threadgroup_position_in_grid.z) * 4 + int(simdgroup_index_in_threadgroup)) * 32;
if (col >= N) return;
const uint lane = thread_index_in_simdgroup;
const short2 sc = BaseNAXFrag::get_coord();
constexpr int k_words = (K * 3) / 16, k_groups = K / 64;
const int wr = col + int(sc.y) + 2 * int(sc.x);
const device uint4* wp = (const device uint4*)(w + size_t(wr) * size_t(k_words));
const device T* sp = scales + size_t(wr) * size_t(k_groups);
const device T* bp = biases + size_t(wr) * size_t(k_groups);
NAXTile<float, 1, 2> D;
D.clear();
uint4 n0 = wp[0], n1 = wp[1], n2 = wp[2];
float ns = float(sp[0]), nb = float(bp[0]);
STEEL_PRAGMA_NO_UNROLL for (int g = 0; g < k_groups; g++) {
  const uint4 c0 = n0, c1 = n1, c2 = n2;
  const float cs = ns, cb = nb;
  if (g + 1 < k_groups) {
    const device uint4* np = wp + (g + 1) * 3;
    n0 = np[0]; n1 = np[1]; n2 = np[2];
    ns = float(sp[g + 1]); nb = float(bp[g + 1]);
  }
  float4 scv, biv;
  STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
    const ushort src = ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8));
    scv[r] = simd_shuffle(cs, src); biv[r] = simd_shuffle(cb, src);
  }
  const uint3 words[4] = {uint3(c0.x, c0.y, c0.z), uint3(c0.w, c1.x, c1.y),
                          uint3(c1.z, c1.w, c2.x), uint3(c2.y, c2.z, c2.w)};
  STEEL_PRAGMA_NO_UNROLL for (short s_kk = 0; s_kk < 4; s_kk++) {
    const vec<T, 4> ax = *(const device vec<T, 4>*)(x + g * 64 + int(s_kk) * 16 + sc.x);
    frag_t A;
    STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { A[c] = ax[c]; A[4 + c] = ax[c]; }
    const uint w0 = words[s_kk].x, w1 = words[s_kk].y, w2 = words[s_kk].z;
    const uint4 p24 = qwen4_transpose_p24(
        uint4(w0, (w0 >> 24) | (w1 << 8), (w1 >> 16) | (w2 << 16), w2 >> 8), lane);
    frag_t B0, B1;
    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
      const uint q0 = p24[h], q1 = p24[2 + h];
      const float s0 = scv[h], b0 = biv[h], s1 = scv[2 + h], b1 = biv[2 + h];
      STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
        B0[h * 4 + j] = static_cast<T>(s0 * float((q0 >> (6 * j)) & 0x3fu) + b0);
        B1[h * 4 + j] = static_cast<T>(s1 * float((q1 >> (6 * j)) & 0x3fu) + b1);
      }
    }
    BaseNAXFrag::mma(D.frag_at(0, 0), D.frag_at(0, 1), A, metal::bool_constant<false>{},
                     B0, B1, metal::bool_constant<true>{});
  }
}
D.store_safe(y + col, N, short2(32, 1));
"""#,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + transposeHeader,
        ensureRowContiguous: true)

    private static let oneRowKernel = MLXFast.metalKernel(
        name: "qwen4_prompt_tail_head_nax_6bit",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: #"""
            typedef typename BaseNAXFrag::template dtype_frag_t<T> frag_t;
            const int col =
                (int(threadgroup_position_in_grid.z) * 4 + int(simdgroup_index_in_threadgroup)) * 32;
            if (col >= N) { return; }
            const short2 sc = BaseNAXFrag::get_coord();
            const int k_words = (K * 3) / 16;
            const int k_groups = K / 64;
            const device uint* wp[2][2];
            STEEL_PRAGMA_UNROLL
            for (short b = 0; b < 2; b++) {
              STEEL_PRAGMA_UNROLL
              for (short h = 0; h < 2; h++) {
                const int wr = col + int(b) * 16 + int(sc.y) + int(h) * 8;
                wp[b][h] = w + size_t(wr) * size_t(k_words);
              }
            }
            NAXTile<float, 1, 2> D;
            D.clear();
            for (int g = 0; g < k_groups; g++) {
              float sv[2][2];
              float bv[2][2];
              STEEL_PRAGMA_UNROLL
              for (short b = 0; b < 2; b++) {
                STEEL_PRAGMA_UNROLL
                for (short h = 0; h < 2; h++) {
                  const int wr = col + int(b) * 16 + int(sc.y) + int(h) * 8;
                  const size_t go = size_t(wr) * size_t(k_groups) + size_t(g);
                  sv[b][h] = float(scales[go]);
                  bv[b][h] = float(biases[go]);
                }
              }
              STEEL_PRAGMA_UNROLL
              for (short s_kk = 0; s_kk < 4; s_kk++) {
                const vec<T, 4> ax = *(const device vec<T, 4>*)(x + g * 64 + int(s_kk) * 16 + sc.x);
                frag_t A;
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; c++) {
                  A[c] = ax[c];
                  A[4 + c] = ax[c];
                }
                const uint q4_idx = uint(s_kk) * 4u + uint(int(sc.x) >> 2);
                const uint bit_off = (uint(g) * 48u + q4_idx * 3u) * 8u;
                const uint widx = bit_off >> 5;
                const uint bshift = bit_off & 31u;
                frag_t B[2];
                STEEL_PRAGMA_UNROLL
                for (short b = 0; b < 2; b++) {
                  STEEL_PRAGMA_UNROLL
                  for (short h = 0; h < 2; h++) {
                    const device uint* p = wp[b][h];
                    const uint p24 = bshift <= 8u
                        ? (p[widx] >> bshift)
                        : ((p[widx] >> bshift) | (p[widx + 1u] << (32u - bshift)));
                    const float scf = sv[b][h];
                    const float bif = bv[b][h];
                    B[b][h * 4 + 0] = static_cast<T>(scf * float(p24 & 0x3fu) + bif);
                    B[b][h * 4 + 1] = static_cast<T>(scf * float((p24 >> 6) & 0x3fu) + bif);
                    B[b][h * 4 + 2] = static_cast<T>(scf * float((p24 >> 12) & 0x3fu) + bif);
                    B[b][h * 4 + 3] = static_cast<T>(scf * float((p24 >> 18) & 0x3fu) + bif);
                  }
                }
                BaseNAXFrag::mma(
                    D.frag_at(0, 0), D.frag_at(0, 1), A, metal::bool_constant<false>{},
                    B[0], B[1], metal::bool_constant<true>{});
              }
            }
            D.store_safe(y + col, N, short2(32, 1));
            """#,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n",
        ensureRowContiguous: true)
}
