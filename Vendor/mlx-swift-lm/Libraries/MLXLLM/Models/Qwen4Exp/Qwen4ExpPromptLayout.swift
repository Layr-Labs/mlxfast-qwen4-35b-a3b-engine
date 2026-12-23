// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Fixed prompt launches. The existing launch remains in use until preparation
/// compares every output and the surrounding operation on this stream.
///
/// The sums and their order are those of the launch before. Each threadgroup declares
/// 16 KB of memory that no result reads (`occupancy`), so that a core holds fewer of
/// them at a time: 28 SIMD groups, not as many as fit.
///
/// A launch serves as built where its `standard` says so. `DARKBLOOM_QWEN4_PROMPT_LAYOUT_<name>=1` asks for it, `=0` keeps the launch before,
/// `DARKBLOOM_QWEN4_PROMPT_LAYOUT` says the same for all of them, and its `=0` goes before everything.
enum Qwen4ExpPromptLayout {
	typealias Launch = MLXFast.MLXFastKernel.Launch

	final class Plan: @unchecked Sendable {
		let name: String
		let minimum: Int
		let requested: Bool
		fileprivate let launch: Launch?
		private let lock = NSLock()
		private var stream: StreamOrDevice?

		fileprivate init(_ name: String, _ minimum: Int, standard: Bool, _ build: (() -> Launch)? = nil) {
			self.name = name
			self.minimum = minimum
			let env = Qwen4ExpEnvironment.snapshot
			/// On or off as the switch says, nil without one.
			func asked(_ key: String) -> Bool? {
				let raw = env[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
				return raw.isEmpty ? nil : !["0", "false", "off", "no"].contains(raw)
			}
			let key = "DARKBLOOM_QWEN4_PROMPT_LAYOUT"
			requested = asked(key) != false && (asked(key + "_" + name) ?? asked(key) ?? standard)
			launch = requested ? build?() : nil
		}

		func publish(_ value: Bool) {
			lock.withLock { stream = value ? StreamOrDevice.default : nil }
		}

		var serves: Bool {
			guard requested else { return false }
			if let check = comparison {
				check.counts[name, default: 0] += 1
				return true
			}
			return lock.withLock { stream == StreamOrDevice.default }
		}
	}

	// Scoped to synchronous load-time calls. The published plans hold no probe arrays.
	final class Comparison: @unchecked Sendable {
		var counts = [String: Int]()
		var values = [MLXArray]()
		var references = [MLXArray]()
		var invalid = false
		init() {}
	}
	@TaskLocal private static var comparison: Comparison?
	/// Inside the load check of these launches, which counts the ones of whole mixers.
	static var inCheck: Bool { comparison != nil }
	static func checking(_ test: Comparison, _ body: () -> [MLXArray]) -> [MLXArray] {
		$comparison.withValue(test, operation: body)
	}

	static func apply(
		_ plan: Plan?, _ inputs: @autoclosure () -> [MLXArray], _ original: () -> [MLXArray]
	) -> [MLXArray] {
		guard let plan, plan.serves, let launch = plan.launch else { return original() }
		let result = launch(inputs())
		if let check = comparison {
			let reference = original()
			guard !reference.isEmpty, result.count == reference.count,
				zip(result, reference).allSatisfy({ $0.shape == $1.shape && $0.dtype == $1.dtype })
			else { check.invalid = true; return reference }
			check.values += result
			check.references += reference
		}
		return result
	}
	static let query = Plan("QUERY", 10, standard: true) {
		k_holdquery.prepare(
			template: [("T", DType.bfloat16), ("K", 2048), ("N", 8192), ("SM", 32), ("SN", 32), ("SG", 4), ("BAND", 0), ("PAD", 4096)],
			grid: (32768, 4, 1), threadGroup: (128, 1, 1), outputShapes: [[512, 8192]], outputDTypes: [.bfloat16])
	}

	static let attentionUp = Plan("ATTENTION_UP", 40, standard: true) {
		k_holdmix.prepare(
			template: [("T", DType.bfloat16), ("R", 256), ("H", 2048), ("INJECT", true), ("XS", 2), ("YS", 2), ("BAND", 4), ("PAD", 4096)],
			grid: (16384, 8, 1), threadGroup: (128, 1, 1), outputShapes: [[1, 512, 2048], [1, 512, 4]], outputDTypes: [.bfloat16, .bfloat16])
	}

	static let mlpUp = Plan("MLP_UP", 40, standard: true) {
		k_holdmix.prepare(
			template: [("T", DType.bfloat16), ("R", 256), ("H", 2048), ("INJECT", true), ("XS", 2), ("YS", 2), ("BAND", 4), ("PAD", 4096)],
			grid: (16384, 8, 1), threadGroup: (128, 1, 1), outputShapes: [[1, 512, 2048], [1, 512, 4]], outputDTypes: [.bfloat16, .bfloat16])
	}

	/// `mlpUp` with each half's normed streams in an array of its own, for `Qwen4ExpHCFused.mixerInHalves`, which has a load check itself.
	nonisolated(unsafe) static let mlpUpHalves: Launch? = {
		let start: String = "const device T* xa = act + size_t(m) * size_t(R);"
		guard mlpUp.requested, source2.components(separatedBy: start).count == 2 else { return nil }
		let pick: String = "const bool later = m >= 256;\nconst device T* xn = later ? xn_b - 256 * 4 * H : xn_a;\n"
		return MLXFast.metalKernel(
			name: "pt_holdmix_halves", inputNames: ["act", "w", "xn_a", "xn_b", "raw"], outputNames: ["mixed", "inj"],
			source: source2.replacingOccurrences(of: start, with: pick + start), header: source3, ensureRowContiguous: true, mathMode: .safe
		).prepare(
			template: [("T", DType.bfloat16), ("R", 256), ("H", 2048), ("INJECT", true), ("XS", 2), ("YS", 2), ("BAND", 4), ("PAD", 4096)],
			grid: (16384, 8, 1), threadGroup: (128, 1, 1), outputShapes: [[1, 512, 2048], [1, 512, 4]], outputDTypes: [.bfloat16, .bfloat16])
	}()

	private static let k_holdquery = MLXFast.metalKernel(
		name: "pt_holdquery", inputNames: ["x", "w"], outputNames: ["y"],
		source: source0, header: Qwen4ExpPrefillDense.heldHeader, ensureRowContiguous: true, mathMode: .safe)

	private static let k_holdmix = MLXFast.metalKernel(
		name: "pt_holdmix", inputNames: ["act", "w", "xn", "raw"], outputNames: ["mixed", "inj"],
		source: source2, header: source3, ensureRowContiguous: true, mathMode: .safe)

	private static let source0 = #"""
threadgroup volatile uint occupancy[PAD];
if (thread_index_in_threadgroup == 0u) {
  const uint slot = threadgroup_position_in_grid.x % uint(PAD);
  occupancy[slot] = threadgroup_position_in_grid.y;
  (void)occupancy[slot];
}
using Frag=typename BaseNAXFrag::template dtype_frag_t<T>;
constexpr int BM=SM*SG;
uint gx=threadgroup_position_in_grid.x, gy=threadgroup_position_in_grid.y;
if constexpr (BAND > 0) {
  const uint nx=threadgroups_per_grid.x, ny=threadgroups_per_grid.y;
  const uint idx=gy*nx+gx;
  const uint first=idx/(uint(BAND)*ny)*uint(BAND);
  const uint width=min(uint(BAND), nx-first);
  const uint rem=idx-first*ny;
  gx=first+rem%width;
  gy=rem/width;
}
const uint m0 = gy * BM + simdgroup_index_in_threadgroup * SM;
const uint n0 = gx * SN;
const short2 co = BaseNAXFrag::get_coord();
NAXTile<float, SM / 16, SN / 16> tile;
tile.clear();
#pragma clang loop unroll_count(4)
for (uint off=0; off<uint(K); off+=16u) {
  Frag a[SM/16];
  _Pragma("clang loop unroll(full)") for(int i=0;i<SM/16;i++) {
    _Pragma("clang loop unroll(full)") for(int v=0;v<2;v++){
      const uint base=(m0 + i*16u+uint(co.y)+v*8u)*K+off+uint(co.x);
      const vec<T,4> av=*(const device vec<T,4>*)(x+base);
      for(int t=0;t<4;t++)a[i][4*v+t]=av[t];
    }
  }
  _Pragma("clang loop unroll(full)") for(int j=0;j<SN/16;j+=2) {
    Frag b[2];
    const uint lane = thread_index_in_simdgroup;
    _Pragma("clang loop unroll(full)") for (int l=0; l<2; ++l) {
      const uint base=(n0+(j+l)*16u)*K+off*16u+lane*8u;
      const vec<T,8> bv=*(const device vec<T,8>*)(w+base);
      for (int t=0; t<8; ++t) b[l][t]=bv[t];
    }
    _Pragma("clang loop unroll(full)") for(int i=0;i<SM/16;i++)
      BaseNAXFrag::mma(tile.frag_at(i,j),tile.frag_at(i,j+1),a[i], metal::bool_constant<false>{},b[0],b[1],metal::bool_constant<true>{});
  }
}
tile.store(y+m0*N+n0,N);
"""#

	private static let source2 = #"""
threadgroup volatile uint occupancy[PAD];
if (thread_index_in_threadgroup == 0u) {
  const uint slot = threadgroup_position_in_grid.x % uint(PAD);
  occupancy[slot] = threadgroup_position_in_grid.y;
  (void)occupancy[slot];
}
static_assert(R == 256 && H == 2048 && sizeof(T) == 2 && INJECT, "BF16 resident HC up+tail");
const uint t = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const short2 fc = hcn_frag_coord(ushort(thread_index_in_simdgroup));
// Walk two adjacent column tiles across all 16-row blocks.
const int linear = int(threadgroup_position_in_grid.x) + int(threadgroup_position_in_grid.y) * (H / 16);
const int span = BAND*(32/YS);
const int tg_x = (linear / span * BAND + linear % BAND) * XS + int(sg) % XS;
const int h = tg_x * 16;
const int m = ((linear % span / BAND)*YS + int(sg)/XS)*16;
const device T* xa = act + size_t(m) * size_t(R);
const device vec<T,8>* wb = (const device vec<T,8>*)(w + size_t(tg_x)*size_t(64 * R)) + thread_index_in_simdgroup;
hcn_acc C[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
#pragma clang loop unroll_count(4)
for (int k = 0; k < R; k += 16) {
  const vec<T, 8> av = hcn_load_a<T, true>(xa + k, R, fc, 16);
  const device vec<T,8>* tile = wb + k * 8;
  const vec<T,8> b0 = tile[0], b1 = tile[32], b2 = tile[64], b3 = tile[96];
  hcn_mma<T>(C[0], C[1], av, b0, b1);
  hcn_mma<T>(C[2], C[3], av, b2, b3);
}
_Pragma("clang loop unroll(full)")
for (short r = 0; r < 2; r++) {
  const int outRow = m + int(fc.y) + int(r) * 8;
  const device T* xr = xn + size_t(outRow) * size_t(4 * H) + h + int(fc.x);
  vec<T, 4> total;
  _Pragma("clang loop unroll(full)")
  for (short s = 0; s < 4; s++) {
    const vec<T, 4> xq = *(const device vec<T, 4>*)(xr + s * H);
    _Pragma("clang loop unroll(full)")
    for (short c = 0; c < 4; c++) {
      T lifted = (hcn_sigmoid(static_cast<T>(C[s][r * 4 + c])) * xq[c]) + T(0);
      total[c] = s == 0 ? lifted : lifted + total[c];
    }
  }
  vec<T, 4> out;
  _Pragma("clang loop unroll(full)")
  for (short c = 0; c < 4; c++) out[c] = total[c] * T(0.25f);
  *(device vec<T, 4>*)(mixed + size_t(outRow) * size_t(H) + h + int(fc.x)) = out;
}
if (tg_x == 0) {
  for (int i = int(thread_index_in_simdgroup); i < 16 * 4; i += 32) {
    const size_t idx = size_t(m) * 4u + uint(i);
    inj[idx] = T(2.0f) * hcn_sigmoid(raw[idx] / T(4.0f));
  }
}
"""#

	private static let source3 = #"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

// MLX quantized_nax.h packing in 8-bit words.
template <int bits>
[[clang::always_inline]] inline constexpr short hcn_pack_factor() {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 8 / bits);
}

template <int bits>
[[clang::always_inline]] inline constexpr short hcn_bytes_per_pack() {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  return power_of_2_bits ? 1 : (bits == 5 ? 5 : 3);
}

// A 64 x 64 weight tile per 64-deep K step (one quantization group):
// thread t dequantizes NR packs of tile row t / 2.
template <int bits>
struct HcnLoader {
  static constant constexpr short PF = hcn_pack_factor<bits>();
  static constant constexpr short BPP = hcn_bytes_per_pack<bits>();
  static constant constexpr short BCP = 64 / PF;
  static constant constexpr short NR = BCP * 64 / 128;
  static_assert(NR * BPP % 4 == 0, "whole 32-bit words per loader thread");
};

[[clang::always_inline]] inline uint hcn_byte(thread const uint32_t* wv, int k) {
  return (wv[k >> 2] >> ((k & 3) * 8)) & 0xffu;
}

// MLX's dequantize() expression on the same integers.
template <typename T, int bits>
[[clang::always_inline]] inline void hcn_load_w(
    const device uint8_t* src, T scale, T bias, threadgroup T* dst) {
  using L = HcnLoader<bits>;
  constexpr int NW = L::NR * L::BPP / 4;
  const float s = float(scale);
  const float b = float(bias);
  uint32_t wv[NW];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < NW; i++) {
    wv[i] = ((const device uint32_t*)src)[i];
  }
  if (bits == 4) {
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < NW; i++) {
      const uint w = wv[i];
      const half2 n0 = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n1 = as_type<half2>(((w >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n2 = as_type<half2>(((w >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n3 = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      vec<T, 8> v;
      v[0] = static_cast<T>(s * float(n0.x) + b); v[1] = static_cast<T>(s * float(n1.x) + b);
      v[2] = static_cast<T>(s * float(n2.x) + b); v[3] = static_cast<T>(s * float(n3.x) + b);
      v[4] = static_cast<T>(s * float(n0.y) + b); v[5] = static_cast<T>(s * float(n1.y) + b);
      v[6] = static_cast<T>(s * float(n2.y) + b); v[7] = static_cast<T>(s * float(n3.y) + b);
      *(threadgroup vec<T, 8>*)(dst + 8 * i) = v;
    }
  } else if (bits == 8) {
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < NW; i++) {
      const uint w = wv[i];
      const half2 ev = as_type<half2>((w & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
      const half2 od = as_type<half2>(((w >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
      vec<T, 4> v;
      v[0] = static_cast<T>(s * float(ev.x) + b); v[1] = static_cast<T>(s * float(od.x) + b);
      v[2] = static_cast<T>(s * float(ev.y) + b); v[3] = static_cast<T>(s * float(od.y) + b);
      *(threadgroup vec<T, 4>*)(dst + 4 * i) = v;
    }
  } else if (bits == 5) {
    _Pragma("clang loop unroll(full)")
    for (int p = 0; p < L::NR; p++) {
      const uint w0 = hcn_byte(wv, 5 * p);
      const uint w1 = hcn_byte(wv, 5 * p + 1);
      const uint w2 = hcn_byte(wv, 5 * p + 2);
      const uint w3 = hcn_byte(wv, 5 * p + 3);
      const uint w4 = hcn_byte(wv, 5 * p + 4);
      vec<T, 8> v;
      v[0] = static_cast<T>(float(w0 & 0x1f) * s + b);
      v[1] = static_cast<T>(float(((w0 & 0xe0) >> 5) + ((w1 & 0x3) << 3)) * s + b);
      v[2] = static_cast<T>(float((w1 & 0x7c) >> 2) * s + b);
      v[3] = static_cast<T>(float(((w1 & 0x80) >> 7) + ((w2 & 0xf) << 1)) * s + b);
      v[4] = static_cast<T>(float(((w2 & 0xf0) >> 4) + ((w3 & 0x1) << 4)) * s + b);
      v[5] = static_cast<T>(float((w3 & 0x3e) >> 1) * s + b);
      v[6] = static_cast<T>(float(((w3 & 0xc0) >> 6) + ((w4 & 0x7) << 2)) * s + b);
      v[7] = static_cast<T>(float((w4 & 0xf8) >> 3) * s + b);
      *(threadgroup vec<T, 8>*)(dst + 8 * p) = v;
    }
  } else if (bits == 6) {
    _Pragma("clang loop unroll(full)")
    for (int p = 0; p < L::NR; p++) {
      const uint w0 = hcn_byte(wv, 3 * p);
      const uint w1 = hcn_byte(wv, 3 * p + 1);
      const uint w2 = hcn_byte(wv, 3 * p + 2);
      vec<T, 4> v;
      v[0] = static_cast<T>(float(w0 & 0x3f) * s + b);
      v[1] = static_cast<T>(float(((w0 >> 6) & 0x03) + ((w1 & 0x0f) << 2)) * s + b);
      v[2] = static_cast<T>(float(((w1 >> 4) & 0x0f) + ((w2 & 0x03) << 4)) * s + b);
      v[3] = static_cast<T>(float((w2 >> 2) & 0x3f) * s + b);
      *(threadgroup vec<T, 4>*)(dst + 4 * p) = v;
    }
  }
}

// MLX steel/gemm/nax.h: 16x16 fragment coordinates and the 16x32x16
// multiply-accumulate (BaseNAXFrag::mma).
[[clang::always_inline]] inline short2 hcn_frag_coord(ushort lane) {
  const short qid = short(lane >> 2);
  const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
  const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
  return short2(fn, fm);
}

typedef vec<float, 8> hcn_acc;

template <typename T>
[[clang::always_inline]] inline void hcn_mma(
    thread hcn_acc& c0,
    thread hcn_acc& c1,
    thread const vec<T, 8>& a,
    thread const vec<T, 8>& b0,
    thread const vec<T, 8>& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      float>();
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_a[i] = a[i];
  }
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_b[i] = b0[i];
    ct_b[8 + i] = b1[i];
  }
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_c[i] = c0[i];
    ct_c[8 + i] = c1[i];
  }
  gemm_op.run(ct_a, ct_b, ct_c);
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    c0[i] = ct_c[i];
    c1[i] = ct_c[8 + i];
  }
}

// An activation fragment (rows fm, fm + 8; columns fn .. fn + 3);
// unless FULL, rows at or past `rows` read as zero.
template <typename T, bool FULL>
[[clang::always_inline]] inline vec<T, 8> hcn_load_a(const device T* src, int ld, short2 fc, int rows) {
  vec<T, 8> v;
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < 2; r++) {
    const int row = fc.y + r * 8;
    vec<T, 4> q = vec<T, 4>(0);
    if (FULL || row < rows) {
      q = *(const device vec<T, 4>*)(src + row * ld + fc.x);
    }
    v[4 * r] = q[0];
    v[4 * r + 1] = q[1];
    v[4 * r + 2] = q[2];
    v[4 * r + 3] = q[3];
  }
  return v;
}

template <typename T, int LD>
[[clang::always_inline]] inline vec<T, 8> hcn_load_b(const threadgroup T* src, short2 fc) {
  vec<T, 8> v;
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < 2; r++) {
    const vec<T, 4> q =
        *(const threadgroup vec<T, 4>*)(src + (fc.y + r * 8) * LD + fc.x);
    v[4 * r] = q[0];
    v[4 * r + 1] = q[1];
    v[4 * r + 2] = q[2];
    v[4 * r + 3] = q[3];
  }
  return v;
}

// One 32x32 simdgroup tile: per 64-deep K step the weight tile is
// dequantized between two barriers, then the four 16-deep slices run
// in ascending K order.
template <typename T, int bits, int BKP, bool FULL>
[[clang::always_inline]] inline void hcn_gemm(
    thread hcn_acc (&C)[2][2],
    const device T* xa,
    int K,
    const threadgroup T* wt,
    const device uint8_t* wsrc,
    const device T* ssrc,
    const device T* bsrc,
    threadgroup T* wdst,
    short2 fc,
    int rows) {
  using L = HcnLoader<bits>;
  for (int k = 0; k < K; k += 64) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hcn_load_w<T, bits>(wsrc + k * L::BPP / L::PF, ssrc[k / 64], bsrc[k / 64], wdst);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(disable)")
    for (short kk1 = 0; kk1 < 64; kk1 += 32) {
      vec<T, 8> A[2][2];
      vec<T, 8> B[2][2];
      _Pragma("clang loop unroll(full)")
      for (short i = 0; i < 2; i++) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; j++) {
          A[i][j] = hcn_load_a<T, FULL>(
              xa + (i * 16) * K + k + kk1 + j * 16, K, fc, rows - i * 16);
        }
      }
      _Pragma("clang loop unroll(full)")
      for (short i = 0; i < 2; i++) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; j++) {
          B[i][j] = hcn_load_b<T, BKP>(wt + (i * 16) * BKP + kk1 + j * 16, fc);
        }
      }
      _Pragma("clang loop unroll(full)")
      for (short mm = 0; mm < 2; mm++) {
        _Pragma("clang loop unroll(full)")
        for (short kk = 0; kk < 2; kk++) {
          hcn_mma<T>(C[mm][0], C[mm][1], A[mm][kk], B[0][kk], B[1][kk]);
        }
      }
    }
  }
}

// MLX's Sigmoid functor on T.
template <typename T>
[[clang::always_inline]] inline T hcn_sigmoid(T x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

"""#
}

enum Qwen4ExpPromptLayoutCheck {
	typealias Layout = Qwen4ExpPromptLayout
	private static let plans: [Layout.Plan] = [
		Layout.query,
		Layout.attentionUp,
		Layout.mlpUp,
	]

	static func reset() {
		for plan in plans { plan.publish(false) }
	}

	static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
		guard layers.count == 40, Device.defaultDevice().deviceType == .gpu,
			plans.contains(where: { $0.requested }) else { return }
		let test = Layout.Comparison()
		let exact = (try? withError { error -> Bool in
			for (i, layer) in layers.enumerated() {
				try compare(layer, seed: 72100 + UInt64(i * 20), test: test)
				try error.check()
			}
			return !test.invalid
		}) == true
		for plan in plans where plan.requested {
			let count = test.counts[plan.name, default: 0]
			let use = exact && count >= plan.minimum
			plan.publish(use)
			let status = use ? "bit-exact, serving" : "original kept"
			let text = "[qwen4-prompt-layout] \(plan.name) \(status) (\(count) checked)\n"
			FileHandle.standardError.write(Data(text.utf8))
		}
	}

	private enum Failure: Error { case mismatch }

	private static func compare(_ layer: Qwen4ExpDecoderLayer, seed: UInt64, test: Layout.Comparison) throws {
		func block(_ body: () -> [MLXArray]) throws {
			let original = body()
			let result = Layout.checking(test, body)
			defer {
				test.values.removeAll(keepingCapacity: true)
				test.references.removeAll(keepingCapacity: true)
			}
			guard !test.invalid, !original.isEmpty,
				try Qwen4ExpGDNPrefill.sameBits(result + test.values, original + test.references)
			else { throw Failure.mismatch }
		}
		func noise(_ shape: [Int], _ offset: UInt64) -> MLXArray {
			MLXRandom.normal(shape, key: MLXRandom.key(seed + offset)).asType(.bfloat16)
		}
		let x = noise([1, 512, 2048], 0)
		let branch = noise(x.shape, 1)
		let h = noise([1, 512, 8192], 2)
		let i1 = noise([1, 512, 4], 3)
		let i2 = noise(i1.shape, 4)
		try block {
			guard let a = layer.attnHyperConnection.prefillNormOnly(branch: branch, hyper: h, injection: i1)
			else { return [] }
			return [a.mixed, a.injection]
		}
		if let a = layer.selfAttn {
			let y = noise([1,512,4096], 9)
			try block {
				var out = [MLXArray]()
				for bank in [a.qProj, a.kProj, a.vProj, a.oProj] {
					if let z = Qwen4ExpPrefillDense.apply(bank, bank === a.oProj ? y : x) { out.append(z) }
				}
				return out.isEmpty ? [x] : out
			}
		}
		let halves = Qwen4ExpGDNPrefill.OutputHalves(
			first: x[0..., ..<256, 0...], second: x[0..., 256..., 0...])
		try block {
			guard let m = layer.mlpHyperConnection.injectTwoThenProject(
				firstBranch: branch, firstInjection: i1, secondBranch: x, secondInjection: i2,
				hyper: h, outputHalves: layer.linearAttn == nil ? nil : halves) else { return [] }
			return [m.0, m.1, m.2]
		}
	}
}
