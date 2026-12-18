// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The DeltaNet out-projection (8-bit g64 affine, bf16) for one half of a split
/// prompt window (`Qwen4ExpGDNPrefill.splitRows`, full form). MLX sends 256 rows
/// of this shape to its split-K kernel, whose bits differ from the 512-row
/// window's. This is MLX's own staged kernel for the 512-row window
/// (quantized_nax.h `qmm_t_nax_staged_impl`, Apple, MIT; BM 64, BK 64, BN 64,
/// 16 rows a SIMD group), launched on the half's rows: every output element is
/// the same chain as in the whole window. Checked at load against MLX's
/// 512-row result (`preCheck`).
enum Qwen4ExpGDNHalfOut {
    nonisolated(unsafe) static var verified = false
    /// 16 KiB bank-conflict-free + `2x packed_uint4` staged kernel (strictly load-raced
    /// against 18 KiB incumbent at `trials: 16, cutoff: 0.99`).
    /// `DARKBLOOM_QWEN4_GDN_HALF_OUT_16K=0` keeps 18 KiB; `=force` skips race.
    private static let fast16KMode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_HALF_OUT_16K"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    private static let fast16KEnabled = !["0", "false", "off", "no"].contains(fast16KMode)
    nonisolated(unsafe) private static var use16K = false

    static func supports(_ linear: Linear) -> QuantizedLinear? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8, q.groupSize == 64,
            let biases = q.biases, q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
            biases.dtype == .bfloat16, q.globalScale == nil, q.weight.ndim == 2,
            q.weight.dim(0) % 64 == 0, (q.weight.dim(1) * 4) % 64 == 0
        else { return nil }
        return q
    }

    /// `x` `[M, K]` bf16 -> `[M, N]`.
    static func launch(_ x: MLXArray, _ q: QuantizedLinear) -> MLXArray {
        // Launch order (`Qwen4ExpPrefillDense`).
        if Qwen4ExpPrefillDense.active, let y = Qwen4ExpPrefillDense.applyGDNOut(x, q) { return y }
        return launchDirect(x, q, fast16K: use16K)
    }

    static func launchDirect(_ x: MLXArray, _ q: QuantizedLinear, fast16K: Bool) -> MLXArray {
        let n = q.weight.dim(0)
        let k = q.weight.dim(1) * 4
        let m = x.dim(0)
        let active = fast16K ? kernel16K : kernel
        return active(
            [x, q.weight, q.scales, q.biases!],
            template: [("T", x.dtype), ("K", k), ("N", n)],
            grid: (n / 64 * 128, (m + 63) / 64, 1), threadGroup: (128, 1, 1),
            outputShapes: [[m, n]], outputDTypes: [x.dtype])[0]
    }

    /// Both halves of a 512-row window against MLX's whole-window result, plus
    /// strict load-time race of 16 KiB `packed_uint4` vs 18 KiB incumbent on `T=256`.
    static func preCheck(_ linear: Linear?) {
        verified = false
        use16K = false
        guard let linear, let q = supports(linear) else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let k = q.weight.dim(1) * 4
        var picked16K = false
        let ok = (try? withError { error -> Bool in
            var exact16K = fast16KEnabled
            for seed in 0 ..< 2 {
                let x = (MLXRandom.normal([1, 512, k], key: MLXRandom.key(UInt64(6300 + seed)))
                    * Float(seed + 1)).asType(.bfloat16)
                let want = Qwen4ExpAffineQMM.apply(linear, x).reshaped([512, -1])
                let flat = x.reshaped([512, k])
                let got = concatenated(
                    [launchDirect(flat[..<256], q, fast16K: false),
                     launchDirect(flat[256...], q, fast16K: false)], axis: 0)
                try error.check()
                try checkedEval(want, got)
                guard Qwen4ExpPrefillMoE.sameBits(want, got) else { return false }
                if exact16K {
                    let got16 = concatenated(
                        [launchDirect(flat[..<256], q, fast16K: true),
                         launchDirect(flat[256...], q, fast16K: true)], axis: 0)
                    try error.check()
                    try checkedEval(got16)
                    if !Qwen4ExpPrefillMoE.sameBits(want, got16) { exact16K = false }
                }
            }
            if exact16K {
                if fast16KMode == "force" {
                    picked16K = true
                } else {
                    var probes = [MLXArray]()
                    for i in 0 ..< 3 {
                        let p = (MLXRandom.normal([256, k], key: MLXRandom.key(UInt64(6320 + i)))
                            * Float(i == 1 ? 8 : 1)).asType(.bfloat16)
                        probes.append(p)
                    }
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    try checkedEval(probes)
                    let faster = try Qwen4ExpKernelChoice.preferAlternative(
                        "gdn-half-out T=256 16k vs 18k", outputs: 1, trials: 16, cutoff: 0.99
                    ) { fast, i in
                        let y = launchDirect(probes[i], q, fast16K: fast)
                        try error.check()
                        return [y]
                    }
                    try error.check()
                    picked16K = faster
                }
            }
            return true
        }) ?? false
        verified = ok
        use16K = ok && picked16K
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let mode = ok ? (use16K ? "same (16k)" : "same (18k)") : "DIFFERENT, off"
        FileHandle.standardError.write(
            Data(String(format: "[qwen4-gdn-half-out] load-time check against MLX's 512-row out-projection: %@, %.0f ms\n", mode, ms).utf8))
    }

    private static let kernel16K = MLXFast.metalKernel(
        name: "qwen4_gdn_half_out_staged_16k",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[2 * 64 * 64];
            qwen4_staged16k::qmm_t_nax_staged16k_impl<T, K, N, 0>(
                w, scales, biases, x, y, Ws, int(x_shape[0]),
                threadgroup_position_in_grid, threadgroups_per_grid.x, threadgroups_per_grid.y,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + staged16K + "\n",
        ensureRowContiguous: true)

    /// Bank-conflict-free 16,384 B (`2 TGs/core`) double-buffered 8-bit g64 NAX
    /// staged GEMM with coalesced `2x packed_uint4` weight loads, zero dynamic
    /// XOR inside the K loop, and `BAND` column-band grid remap (`BAND=0` linear).
    /// Offline `applegpu_g17s`: `GPR=108, Spill=0B, TGP=16384B`.
    static let staged16K = #"""
namespace qwen4_staged16k {
template <typename T> struct Loader8Vec {
  const device uint32_t* src;
  const device T* scales;
  const device T* biases;
  const int p0, off0, off1;
  uint4 w0, w1;
  T scale, bias;
  METAL_FUNC Loader8Vec(
      const device uint32_t* w_, const device T* sc_, const device T* bi_,
      const int K, const uint sg, const uint lane) thread
      : src(w_ + size_t((sg * 32 + lane) / 2) * size_t(K / 4) + size_t((sg * 32 + lane) & 1) * 8),
        scales(sc_ + size_t((sg * 32 + lane) / 2) * size_t(K / 64)),
        biases(bi_ + size_t((sg * 32 + lane) / 2) * size_t(K / 64)),
        p0(int((sg * 32 + lane) & 1) * 2048 + (int((sg * 32 + lane) / 2) / 4) * 64 + (int((sg * 32 + lane) / 2) & 3) * 8),
        off0(int((sg * 32 + lane) & 1) * 32), off1(int(((sg * 32 + lane) & 1) ^ 1) * 32) {}
  METAL_FUNC void fetch(const int k) thread {
    const device packed_uint4* p = (const device packed_uint4*)(src + (k >> 2));
    w0 = uint4(p[0]); w1 = uint4(p[1]);
    const int g = k >> 6; scale = scales[g]; bias = biases[g];
  }
  METAL_FUNC void store(threadgroup T* dst) const thread {
    const float sf = float(scale), bf = float(bias);
    const uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    threadgroup T* base = dst + p0;
    const int offs[4] = {off0, off1, 1024 + off0, 1024 + off1};
    STEEL_PRAGMA_UNROLL for (short i = 0; i < 4; i++) {
      vec<T, 8> v;
      STEEL_PRAGMA_UNROLL for (short j = 0; j < 8; j++) {
        v[j] = static_cast<T>(sf * float((words[2 * i + (j >> 2)] >> (8 * (j & 3))) & 0xffu) + bf);
      }
      *(threadgroup vec<T, 8>*)(base + offs[i]) = v;
    }
  }
};
template <typename T, int K, int N, int BAND>
METAL_FUNC void qmm_t_nax_staged16k_impl(
    const device uint32_t* w, const device T* scales, const device T* biases,
    const device T* x, device T* y, threadgroup T* Ws, const int M,
    uint3 tid, const uint gx, const uint gy, const uint sg, const uint lane) {
  if constexpr (BAND > 0) {
    const uint idx = tid.y * gx + tid.x;
    const uint first = idx / (uint(BAND) * gy) * uint(BAND);
    const uint width = min(uint(BAND), gx - first), j = idx - first * gy;
    tid.x = first + j % width; tid.y = j / width;
  }
  constexpr int tile_size = 64 * 64;
  using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;
  const int y_row = int(tid.y) * 64, y_col = int(tid.x) * 64;
  Loader8Vec<T> loader(
      w + size_t(y_col) * size_t(K / 4), scales + size_t(y_col) * size_t(K / 64),
      biases + size_t(y_col) * size_t(K / 64), K, sg, lane);
  const int tile_rows = min(64, M - y_row), sm = 16 * int(sg), rows = min(16, tile_rows - sm);
  const short2 sc = BaseNAXFrag::get_coord();
  const int r0 = min(sm + int(sc.y), tile_rows - 1), r1 = min(sm + int(sc.y) + 8, tile_rows - 1);
  const device T* x0 = x + size_t(y_row + r0) * size_t(K) + sc.x;
  const device T* x1 = x + size_t(y_row + r1) * size_t(K) + sc.x;
  NAXTile<float, 1, 4> Dtile; Dtile.clear();
  vec<T, 4> a_cur[4][2], a_next[4][2];
  const int lane_off0 = int(lane) * 4, lane_off1 = lane_off0 ^ 32;
  loader.fetch(0); loader.store(Ws);
  if (rows > 0) {
    STEEL_PRAGMA_UNROLL for (short s = 0; s < 4; s++) {
      a_cur[s][0] = *(const device vec<T, 4>*)(x0 + s * 16);
      a_cur[s][1] = *(const device vec<T, 4>*)(x1 + s * 16);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int k = 0, it = 0; k < K; k += 64, it++) {
    const bool more = k + 64 < K;
    if (more) loader.fetch(k + 64);
    if (rows > 0) {
      if (more) {
        const int kn = k + 64;
        STEEL_PRAGMA_UNROLL for (short s = 0; s < 4; s++) {
          a_next[s][0] = *(const device vec<T, 4>*)(x0 + kn + s * 16);
          a_next[s][1] = *(const device vec<T, 4>*)(x1 + kn + s * 16);
        }
      }
      const threadgroup T* ws = Ws + (it & 1) * tile_size;
      STEEL_PRAGMA_UNROLL for (short s = 0; s < 4; s++) {
        frag_t a;
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { a[c] = a_cur[s][0][c]; a[4 + c] = a_cur[s][1][c]; }
        const threadgroup T* panel = ws + s * 1024 + (s < 2 ? lane_off0 : lane_off1);
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j += 2) {
          const threadgroup T* p0 = panel + j * 256, *p1 = p0 + 256;
          frag_t b0, b1;
          STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
            const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p0 + h * 128);
            const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(p1 + h * 128);
            STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { b0[h * 4 + c] = u0[c]; b1[h * 4 + c] = u1[c]; }
          }
          BaseNAXFrag::mma(
              Dtile.frag_at(0, j), Dtile.frag_at(0, j + 1), a,
              metal::bool_constant<false>{}, b0, b1, metal::bool_constant<true>{});
        }
      }
      if (more) {
        STEEL_PRAGMA_UNROLL for (short s = 0; s < 4; s++) { a_cur[s][0] = a_next[s][0]; a_cur[s][1] = a_next[s][1]; }
      }
    }
    if (more) { loader.store(Ws + ((it + 1) & 1) * tile_size); threadgroup_barrier(mem_flags::mem_threadgroup); }
  }
  if (rows <= 0) return;
  y += size_t(y_row + sm) * size_t(N) + size_t(y_col);
  if (rows == 16) Dtile.store(y, N); else Dtile.store_safe(y, N, short2(64, rows));
}
} // namespace qwen4_staged16k
"""#

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_gdn_half_out_staged",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];
            qmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
                thread_index_in_simdgroup);
            """,
        header: MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
            + staged + "\n",
        ensureRowContiguous: true)

    // MLX quantized_nax.h (Apple, MIT): pack helpers, dequantize, the staged
    // loader and qmm_t_nax_staged_impl, unchanged except that K, N and M are
    // passed by value.
    static let staged = #"""
        using namespace metal;

        #define MLX_MTL_CONST static constant constexpr const

        MLX_MTL_CONST int SIMD_SIZE = 32;
        MLX_MTL_CONST int QUAD_SIZE = 4;

        template <int bits, int wsize = 8>
        inline constexpr short get_affine_pack_factor() {
          return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
        }

        template <int bits, int wsize = 8>
        inline constexpr short get_bytes_per_pack() {
          constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
          return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
        }

        template <
            typename U,
            int N,
            int bits,
            typename BytePtr = const device uint8_t*,
            typename OutPtr = threadgroup U*>
        inline void dequantize(BytePtr w, U scale, U bias, OutPtr w_local) {
          static_assert(
              bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
                  bits == 6 || bits == 8,
              "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

          const float s = float(scale);
          const float b = float(bias);

          if (bits == 1) {
            float sc[8] = {
                s,
                s / 2.0f,
                s / 4.0f,
                s / 8.0f,
                s / 16.0f,
                s / 32.0f,
                s / 64.0f,
                s / 128.0f};
            for (int i = 0; i < (N / 8); i++) {
              w_local[8 * i] = static_cast<U>(sc[0] * (w[i] & 0x01) + b);
              w_local[8 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0x02) + b);
              w_local[8 * i + 2] = static_cast<U>(sc[2] * (w[i] & 0x04) + b);
              w_local[8 * i + 3] = static_cast<U>(sc[3] * (w[i] & 0x08) + b);
              w_local[8 * i + 4] = static_cast<U>(sc[4] * (w[i] & 0x10) + b);
              w_local[8 * i + 5] = static_cast<U>(sc[5] * (w[i] & 0x20) + b);
              w_local[8 * i + 6] = static_cast<U>(sc[6] * (w[i] & 0x40) + b);
              w_local[8 * i + 7] = static_cast<U>(sc[7] * (w[i] & 0x80) + b);
            }
          }

          else if (bits == 2) {
            float sc[4] = {s, s / 4.0f, s / 16.0f, s / 64.0f};
            for (int i = 0; i < (N / 4); i++) {
              w_local[4 * i] = static_cast<U>(sc[0] * (w[i] & 0x03) + b);
              w_local[4 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0x0c) + b);
              w_local[4 * i + 2] = static_cast<U>(sc[2] * (w[i] & 0x30) + b);
              w_local[4 * i + 3] = static_cast<U>(sc[3] * (w[i] & 0xc0) + b);
            }
          }

          else if (bits == 3) {
            for (int i = 0; i < (N / 8); i++) {
              w_local += 8 * i;
              w += 3 * i;

              w_local[0] = static_cast<U>((w[0] & 0x7) * s + b);
              w_local[1] = static_cast<U>(((w[0] & 0x38) >> 3) * s + b);
              w_local[2] =
                  static_cast<U>((((w[0] & 0xc0) >> 6) + ((w[1] & 0x1) << 2)) * s + b);
              w_local[3] = static_cast<U>(((w[1] & 0xe) >> 1) * s + b);
              w_local[4] = static_cast<U>(((w[1] & 0x70) >> 4) * s + b);
              w_local[5] =
                  static_cast<U>((((w[1] & 0x80) >> 7) + ((w[2] & 0x3) << 1)) * s + b);
              w_local[6] = static_cast<U>(((w[2] & 0x1c) >> 2) * s + b);
              w_local[7] = static_cast<U>(((w[2] & 0xe0) >> 5) * s + b);
            }
          }

          else if (bits == 4) {
            float sc[2] = {s, s / 16.0f};
            for (int i = 0; i < (N / 2); i++) {
              w_local[2 * i] = static_cast<U>(sc[0] * (w[i] & 0x0f) + b);
              w_local[2 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0xf0) + b);
            }
          }

          else if (bits == 5) {
            for (int i = 0; i < (N / 8); i++) {
              w_local += 8 * i;
              w += 5 * i;

              w_local[0] = static_cast<U>((w[0] & 0x1f) * s + b);
              w_local[1] =
                  static_cast<U>((((w[0] & 0xe0) >> 5) + ((w[1] & 0x3) << 3)) * s + b);
              w_local[2] = static_cast<U>(((w[1] & 0x7c) >> 2) * s + b);
              w_local[3] =
                  static_cast<U>((((w[1] & 0x80) >> 7) + ((w[2] & 0xf) << 1)) * s + b);
              w_local[4] =
                  static_cast<U>((((w[2] & 0xf0) >> 4) + ((w[3] & 0x1) << 4)) * s + b);
              w_local[5] = static_cast<U>(((w[3] & 0x3e) >> 1) * s + b);
              w_local[6] =
                  static_cast<U>((((w[3] & 0xc0) >> 6) + ((w[4] & 0x7) << 2)) * s + b);
              w_local[7] = static_cast<U>(((w[4] & 0xf8) >> 3) * s + b);
            }
          }

          else if (bits == 6) {
            for (int i = 0; i < (N / 4); i++) {
              w_local += 4 * i;
              w += 3 * i;
              w_local[0] = static_cast<U>((w[0] & 0x3f) * s + b);
              w_local[1] =
                  static_cast<U>((((w[0] >> 6) & 0x03) + ((w[1] & 0x0f) << 2)) * s + b);
              w_local[2] =
                  static_cast<U>((((w[1] >> 4) & 0x0f) + ((w[2] & 0x03) << 4)) * s + b);
              w_local[3] = static_cast<U>(((w[2] >> 2) & 0x3f) * s + b);
            }
          }

          else if (bits == 8) {
            for (int i = 0; i < N; i++) {
              w_local[i] = static_cast<U>(s * w[i] + b);
            }
          }
        }

        template <
            typename T,
            short BROWS,
            short BCOLS,
            short dst_ld,
            short tgp_size,
            short group_size,
            short bits>
        struct QuantizedBlockLoaderStaged {
          MLX_MTL_CONST short pack_factor = get_affine_pack_factor<bits, 8>();
          MLX_MTL_CONST short bytes_per_pack = get_bytes_per_pack<bits>();
          MLX_MTL_CONST short BCOLS_PACKED = BCOLS / pack_factor;
          MLX_MTL_CONST short n_reads = (BCOLS_PACKED * BROWS) / tgp_size;
          MLX_MTL_CONST short n_words = n_reads * bytes_per_pack / 4;

          static_assert(
              BCOLS_PACKED * BROWS >= tgp_size &&
                  n_words * 4 == n_reads * bytes_per_pack,
              "Every thread loads whole words");
          static_assert(
              n_reads * pack_factor <= group_size && n_reads * pack_factor <= BCOLS,
              "A thread's values must lie in one row and quantization group");

          const short thread_idx;
          const short bi;
          const short bj;
          const device uint8_t* src;
          const device T* scales;
          const device T* biases;
          uint32_t raw[n_words];
          T scale;
          T bias;

          QuantizedBlockLoaderStaged(
              const device uint8_t* src_,
              const device T* scales_,
              const device T* biases_,
              const int src_ld,
              ushort simd_group_id,
              ushort simd_lane_id) thread
              : thread_idx(simd_group_id * 32 + simd_lane_id),
                bi(n_reads* thread_idx / BCOLS_PACKED),
                bj((n_reads * thread_idx) % BCOLS_PACKED),
                src(src_ + bi * src_ld * bytes_per_pack / pack_factor +
                    bj * bytes_per_pack),
                scales(scales_ + bi * src_ld / group_size),
                biases(biases_ + bi * src_ld / group_size) {}

          // k: first column of the step
          void fetch(const int k) thread {
            auto p = (const device uint32_t*)(src + k * bytes_per_pack / pack_factor);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < n_words; i++) {
              raw[i] = p[i];
            }
            const int g = (k + bj * pack_factor) / group_size;
            scale = scales[g];
            bias = biases[g];
          }

          // Dequantize into registers, then write 8 values per store
          void store(threadgroup T* dst) const thread {
            constexpr short n_vals = n_reads * pack_factor;
            static_assert(n_vals % 8 == 0, "8-value stores");
            T v[n_vals];
            // Unpack with shifts (constant indices keep it in registers)
            uint8_t b[n_words * 4];
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < n_words * 4; i++) {
              b[i] = uint8_t(raw[i / 4] >> (8 * (i % 4)));
            }
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < n_reads; i++) {
              dequantize<T, pack_factor, bits>(
                  b + i * bytes_per_pack, scale, bias, v + i * pack_factor);
            }
            dst += bi * dst_ld + bj * pack_factor;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < n_vals; i += 8) {
              *(threadgroup vec<T, 8>*)(dst + i) = *(thread vec<T, 8>*)(v + i);
            }
          }
        };

        // Each simdgroup computes SM rows and prefetches the next activation tile.
        // Weights use two threadgroup buffers with one barrier between K steps.
        template <
            typename T,
            int group_size,
            int bits,
            typename U = T,
            int BM = 64,
            int BK = 64,
            int BN = 64,
            int SM = 16>
        METAL_FUNC void qmm_t_nax_staged_impl(
            const device uint32_t* w,
            const device T* scales,
            const device T* biases,
            const device T* x,
            device U* y,
            threadgroup T* Ws,
            const int K,
            const int N,
            const int M,
            const int k_end,
            uint3 tid [[threadgroup_position_in_grid]],
            uint simd_gid [[simdgroup_index_in_threadgroup]],
            uint simd_lid [[thread_index_in_simdgroup]]) {
          static_assert(BK == 64 && BN == 64, "64-column tiles");
          static_assert(SM > 0 && SM % 16 == 0 && BM % SM == 0, "Whole row fragments");
          static_assert(
              sizeof(T) == 2, "Two tiles fit threadgroup memory for 16-bit T");

          constexpr int pack_factor = get_affine_pack_factor<bits, 8>();
          constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
          constexpr int BK_padded = (BK + 16 / sizeof(T));
          constexpr int tile_size = BN * BK_padded;

          using loader_w_t = QuantizedBlockLoaderStaged<
              T,
              BN,
              BK,
              BK_padded,
              (BM / SM) * SIMD_SIZE,
              group_size,
              bits>;
          using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;

          const int K_w = K * bytes_per_pack / pack_factor;
          const int K_g = K / group_size;
          const int y_row = tid.y * BM;
          const int y_col = tid.x * BN;

          loader_w_t loader_w(
              (const device uint8_t*)w + y_col * K_w,
              scales + y_col * K_g,
              biases + y_col * K_g,
              K,
              simd_gid,
              simd_lid);

          // This simdgroup's rows and the two rows each thread holds in a fragment
          const int tile_rows = min(BM, M - y_row);
          constexpr int TM = SM / 16;
          const int sm = SM * int(simd_gid);
          const int rows = min(SM, tile_rows - sm);
          const short2 sc = BaseNAXFrag::get_coord();
          const device T* x0[TM];
          const device T* x1[TM];
          STEEL_PRAGMA_UNROLL
          for (short m = 0; m < TM; m++) {
            const int r0 = min(sm + m * 16 + int(sc.y), tile_rows - 1);
            const int r1 = min(sm + m * 16 + int(sc.y) + 8, tile_rows - 1);
            x0[m] = x + (y_row + r0) * static_cast<int64_t>(K) + sc.x;
            x1[m] = x + (y_row + r1) * static_cast<int64_t>(K) + sc.x;
          }

          NAXTile<float, TM, BN / 16> Dtile;
          Dtile.clear();
          vec<T, 4> a_cur[BK / 16][TM][2];
          vec<T, 4> a_next[BK / 16][TM][2];

          loader_w.fetch(0);
          loader_w.store(Ws);
          if (rows > 0) {
            STEEL_PRAGMA_UNROLL
            for (short s = 0; s < BK / 16; s++) {
              STEEL_PRAGMA_UNROLL
              for (short m = 0; m < TM; m++) {
                a_cur[s][m][0] = *(const device vec<T, 4>*)(x0[m] + s * 16);
                a_cur[s][m][1] = *(const device vec<T, 4>*)(x1[m] + s * 16);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          for (int k = 0, it = 0; k < k_end; k += BK, it++) {
            const bool more = k + BK < k_end;
            if (more) {
              loader_w.fetch(k + BK);
            }
            if (rows > 0) {
              const int kn = more ? k + BK : k;
              STEEL_PRAGMA_UNROLL
              for (short s = 0; s < BK / 16; s++) {
                STEEL_PRAGMA_UNROLL
                for (short m = 0; m < TM; m++) {
                  a_next[s][m][0] = *(const device vec<T, 4>*)(x0[m] + kn + s * 16);
                  a_next[s][m][1] = *(const device vec<T, 4>*)(x1[m] + kn + s * 16);
                }
              }
              const threadgroup T* ws =
                  Ws + (it & 1) * tile_size + sc.y * BK_padded + sc.x;
              STEEL_PRAGMA_UNROLL
              for (short s = 0; s < BK / 16; s++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < BN / 16; j += 2) {
                  const threadgroup T* p0 = ws + (j * 16) * BK_padded + s * 16;
                  const threadgroup T* p1 = p0 + 16 * BK_padded;
                  frag_t b0;
                  frag_t b1;
                  STEEL_PRAGMA_UNROLL
                  for (short h = 0; h < 2; h++) {
                    const vec<T, 4> u0 =
                        *(const threadgroup vec<T, 4>*)(p0 + h * 8 * BK_padded);
                    const vec<T, 4> u1 =
                        *(const threadgroup vec<T, 4>*)(p1 + h * 8 * BK_padded);
                    STEEL_PRAGMA_UNROLL
                    for (short c = 0; c < 4; c++) {
                      b0[h * 4 + c] = u0[c];
                      b1[h * 4 + c] = u1[c];
                    }
                  }
                  STEEL_PRAGMA_UNROLL
                  for (short m = 0; m < TM; m++) {
                    frag_t a;
                    STEEL_PRAGMA_UNROLL
                    for (short c = 0; c < 4; c++) {
                      a[c] = a_cur[s][m][0][c];
                      a[4 + c] = a_cur[s][m][1][c];
                    }
                    BaseNAXFrag::mma(
                        Dtile.frag_at(m, j),
                        Dtile.frag_at(m, j + 1),
                        a,
                        metal::bool_constant<false>{},
                        b0,
                        b1,
                        metal::bool_constant<true>{});
                  }
                }
              }
              STEEL_PRAGMA_UNROLL
              for (short s = 0; s < BK / 16; s++) {
                STEEL_PRAGMA_UNROLL
                for (short m = 0; m < TM; m++) {
                  a_cur[s][m][0] = a_next[s][m][0];
                  a_cur[s][m][1] = a_next[s][m][1];
                }
              }
            }
            if (more) {
              loader_w.store(Ws + ((it + 1) & 1) * tile_size);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }

          if (rows <= 0) {
            return;
          }
          y += (y_row + sm) * static_cast<int64_t>(N) + y_col;
          if (rows == SM) {
            Dtile.store(y, N);
          } else {
            Dtile.store_safe(y, N, short2(BN, rows));
          }
        }
        """#
}
