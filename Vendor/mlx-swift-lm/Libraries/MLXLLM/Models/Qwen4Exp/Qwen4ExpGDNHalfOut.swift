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
    enum RaceMode { case off, race, force }

    static func parseRaceMode(_ key: String) -> RaceMode {
        let r = Qwen4ExpEnvironment.snapshot[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if r == "force" { return .force }
        return ["0", "false", "off", "no"].contains(r ?? "") ? .off : .race
    }

    static func spreadSample<T>(_ items: [T], cap: Int) -> [T] {
        var out = [T]()
        let step = max(1, items.count / max(1, cap))
        var i = 0
        while i < items.count && out.count < cap { out.append(items[i]); i += step }
        return out
    }

    /// Alternating cold-layer race (weights >> M5 Max SLC), selects when upper median `< cutoff`.
    static func coldRace(
        pairs: Int = 12, cutoff: Double = 0.985, run: (Bool) throws -> [MLXArray]
    ) throws -> (won: Bool, ratio: Double) {
        for alt in [false, true] {
            let o = try run(alt)
            guard !o.isEmpty else { return (false, 1.0) }
            try checkedEval(o)
        }
        var rs = [Double]()
        rs.reserveCapacity(pairs)
        for t in 0 ..< pairs {
            let af = t % 2 == 1
            func smp(_ alt: Bool) throws -> Double? {
                let o = try run(alt)
                guard !o.isEmpty else { return nil }
                let t0 = DispatchTime.now().uptimeNanoseconds
                try checkedEval(o)
                let dt = DispatchTime.now().uptimeNanoseconds - t0
                return dt == 0 ? nil : Double(dt)
            }
            guard let a = try smp(af), let b = try smp(!af) else { return (false, 1.0) }
            rs.append(af ? a / b : b / a)
        }
        let r = rs.sorted()[pairs / 2]
        return (r < cutoff, r)
    }

    static let mode16K = parseRaceMode("DARKBLOOM_QWEN4_GDN_HALF_OUT_16K")
    nonisolated(unsafe) static var verified = false
    nonisolated(unsafe) static var use16K = false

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
        return launchDirect(x, q, use16K: use16K)
    }

    static func launchDirect(_ x: MLXArray, _ q: QuantizedLinear, use16K: Bool) -> MLXArray {
        let n = q.weight.dim(0)
        let k = q.weight.dim(1) * 4
        let m = x.dim(0)
        return (use16K ? kernel16K : kernel)(
            [x, q.weight, q.scales, q.biases!],
            template: [("T", x.dtype), ("K", k), ("N", n)],
            grid: (n / 64 * 128, (m + 63) / 64, 1), threadGroup: (128, 1, 1),
            outputShapes: [[m, n]], outputDTypes: [x.dtype])[0]
    }

    /// Both halves of a 512-row window against MLX's whole-window result, plus
    /// cold-layer race of the 16,384 B `r4_xor` BCF kernel vs 18,432 B staged.
    static func preCheck(_ linear: Linear?, coldBanks: [Linear] = []) {
        verified = false
        use16K = false
        guard let linear, let q = supports(linear) else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let k = q.weight.dim(1) * 4
        var pick16K = false
        var note16K = "off"
        let ok = (try? withError { error -> Bool in
            var flats = [MLXArray]()
            var wants = [MLXArray]()
            for seed in 0 ..< 2 {
                let x = (MLXRandom.normal([1, 512, k], key: MLXRandom.key(UInt64(6300 + seed)))
                    * Float(seed + 1)).asType(.bfloat16)
                let want = Qwen4ExpAffineQMM.apply(linear, x).reshaped([512, -1])
                let flat = x.reshaped([512, k])
                let got = concatenated(
                    [launchDirect(flat[..<256], q, use16K: false),
                     launchDirect(flat[256...], q, use16K: false)], axis: 0)
                try error.check()
                try checkedEval(want, got)
                guard Qwen4ExpPrefillMoE.sameBits(want, got) else { return false }
                flats.append(flat)
                wants.append(want)
            }
            if mode16K != .off {
                (pick16K, note16K) = try check16K(
                    q, k: k, flats: flats, wants: wants, coldBanks: coldBanks, error: error)
            }
            return true
        }) ?? false
        verified = ok
        use16K = ok && pick16K
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(String(
                format: "[qwen4-gdn-half-out] load-time check against MLX's 512-row out-projection: %@ (16k=%@), %.0f ms\n",
                ok ? "same" : "DIFFERENT, off", note16K, ms).utf8))
    }

    private static func check16K(
        _ q: QuantizedLinear, k: Int, flats: [MLXArray], wants: [MLXArray],
        coldBanks: [Linear], error: ErrorBox
    ) throws -> (Bool, String) {
        for i in 0 ..< flats.count {
            let g = concatenated([launchDirect(flats[i][..<256], q, use16K: true), launchDirect(flats[i][256...], q, use16K: true)], axis: 0)
            try error.check(); try checkedEval(g)
            if !Qwen4ExpPrefillMoE.sameBits(wants[i], g) { return (false, "mismatch") }
        }
        if mode16K == .force { return (true, "forced") }
        var ms = [QuantizedLinear]()
        for lin in coldBanks { if let b = supports(lin), b.weight.shape == q.weight.shape { ms.append(b) } }
        let qs = spreadSample(ms, cap: 16)
        guard qs.count >= 8 else { return (false, "no-cold") }
        let xh = MLXRandom.normal([256, k], key: MLXRandom.key(6310)).asType(.bfloat16)
        try checkedEval(xh)
        let r = try coldRace(pairs: 12, cutoff: 0.985) { alt in
            var o = [MLXArray](); o.reserveCapacity(qs.count)
            for b in qs { o.append(launchDirect(xh, b, use16K: alt)) }
            return o
        }
        return (r.won, String(format: "%@ %.4f (%dc)", r.won ? "bcf16k" : "kept18k", r.ratio, qs.count))
    }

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

    /// 16,384 B TGP (`2 TGs/core`), 85 GPR, 0 B spill, `r4_xor` BCF + `2x packed_uint4`.
    private static let kernel16K = MLXFast.metalKernel(
        name: "qwen4_gdn_half_out_bcf16k",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
threadgroup T Ws[8192];
qwen4_dense_bcf16k<T, K, N>(x, w, scales, biases, y, Ws, int(x_shape[0]),
  threadgroup_position_in_grid, simdgroup_index_in_threadgroup, ushort(thread_index_in_simdgroup));
""",
        header: Qwen4ExpHCPrefillNax.header + bcf16KHeader,
        ensureRowContiguous: true)

    static let bcf16KHeader = #"""
#define Q4U _Pragma("clang loop unroll(full)")
struct Q4DenseStage8BCF {
  uint32_t wv[8]; float s, b;
  inline void fetch(const device uint32_t* p, float sc, float bs) thread {
    const uint4 a = uint4(((const device packed_uint4*)p)[0]), c = uint4(((const device packed_uint4*)p)[1]);
    wv[0]=a.x; wv[1]=a.y; wv[2]=a.z; wv[3]=a.w; wv[4]=c.x; wv[5]=c.y; wv[6]=c.z; wv[7]=c.w; s=sc; b=bs;
  }
  template <typename T> inline void store(threadgroup T* d, int o0, int o1) thread const {
    Q4U for (int i = 0; i < 8; i++) {
      vec<T, 4> v; Q4U for (int j = 0; j < 4; j++) v[j] = T(s * float((wv[i] >> (8 * j)) & 0xffu) + b);
      *(threadgroup vec<T, 4>*)(d + (i >> 2) * 1024 + ((i & 2) ? o1 : o0) + (i & 1) * 4) = v;
    }
  }
};
inline int q4_bcf_lo(short2 c) { return ((c.y >> 2) & 1) * 64 + (c.y & 3) * 8 + (((c.y >> 2) ^ (c.x >> 3)) & 1) * 32 + (c.x & 4); }
template <typename T> inline vec<T, 8> q4_ld_b(const threadgroup T* p) {
  const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)p, u1 = *(const threadgroup vec<T, 4>*)(p + 128);
  return vec<T, 8>(u0[0], u0[1], u0[2], u0[3], u1[0], u1[1], u1[2], u1[3]);
}
template <typename T, int K, int N>
inline void qwen4_dense_bcf16k(
  const device T* x, const device uint32_t* w, const device T* sc, const device T* bs,
  device T* y, threadgroup T* Ws, int M, uint3 tid, uint sg, ushort lane) {
  const int yr = int(tid.y) * 64, yc = int(tid.x) * 64, tix = int(sg) * 32 + int(lane), bi = tix >> 1, bj = tix & 1;
  const device uint32_t* ls = w + size_t(yc + bi) * (K / 4) + bj * 8;
  const device T* lsc = sc + size_t(yc + bi) * (K / 64), *lbs = bs + size_t(yc + bi) * (K / 64);
  const int o0 = ((bi >> 2) & 1) * 32, o1 = o0 ^ 32;
  threadgroup T* ld = Ws + bj * 2048 + (bi >> 2) * 64 + (bi & 3) * 8;
  Q4DenseStage8BCF st;
  const int tr = min(64, M - yr), sm = 16 * int(sg), rows = min(16, tr - sm);
  const short2 c = hcn_frag_coord(lane);
  const int lo = q4_bcf_lo(c), r0 = min(sm + int(c.y), tr - 1), r1 = min(sm + int(c.y) + 8, tr - 1);
  const device T* x0 = x + size_t(yr + r0) * K + c.x, *x1 = x + size_t(yr + r1) * K + c.x;
  hcn_acc D[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
  st.fetch(ls, float(lsc[0]), float(lbs[0])); st.store(ld, o0, o1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int k = 0, it = 0; k < K; k += 64, it++) {
    const bool more = k + 64 < K;
    if (more) st.fetch(ls + (it + 1) * 16, float(lsc[it + 1]), float(lbs[it + 1]));
    if (rows > 0) {
      const threadgroup T* ws = Ws + (it & 1) * 4096 + lo;
      _Pragma("clang loop unroll(disable)")
      for (short s = 0; s < 4; s++) {
        const threadgroup T* ps = ws + s * 1024;
        const vec<T, 4> u0 = *(const device vec<T, 4>*)(x0 + k + s * 16), u1 = *(const device vec<T, 4>*)(x1 + k + s * 16);
        vec<T, 8> a(u0[0], u0[1], u0[2], u0[3], u1[0], u1[1], u1[2], u1[3]);
        hcn_mma<T>(D[0], D[1], a, q4_ld_b<T>(ps), q4_ld_b<T>(ps + 256));
        hcn_mma<T>(D[2], D[3], a, q4_ld_b<T>(ps + 512), q4_ld_b<T>(ps + 768));
      }
    }
    if (more) { st.store(ld + ((it + 1) & 1) * 4096, o0, o1); threadgroup_barrier(mem_flags::mem_threadgroup); }
  }
  if (rows <= 0) return;
  device T* yp = y + size_t(yr + sm) * N + yc;
  if (rows == 16) {
    Q4U for (short j = 0; j < 4; j++) Q4U for (short h = 0; h < 2; h++) {
      vec<T, 4> o; Q4U for (short i = 0; i < 4; i++) o[i] = T(D[j][h * 4 + i]);
      *(device vec<T, 4>*)(yp + size_t(c.y + h * 8) * N + j * 16 + c.x) = o;
    }
  } else {
    for (short j = 0; j < 4; j++) for (short i = 0; i < 8; i++) {
      const int r = c.y + (i / 4) * 8, col = j * 16 + c.x + (i % 4);
      if (r < rows) yp[size_t(r) * N + col] = T(D[j][i]);
    }
  }
}
#undef Q4U

"""#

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
