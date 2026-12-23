// Copyright © 2026 Eigen Labs.
//
// The norm and the rotation of a wide window's query and keys (`qwen4_qsa_qk_norm_rope_lanes`), written where the scores read them.
//
// The scores of a wide window read the query in words of two heads, times 1/16, and the window's keys right behind it. `cbv2_sdpa_fragment_pack` made that
// from the rotated arrays and nothing else read the rotated query: a launch of 1 MB read and 1 MB written behind a barrier of its own. Here the launch that
// turns the rows writes those words itself, two heads a SIMD group, so that a word has both its halves from one of them, and the keys a second time for the
// pages. Each value's arithmetic and each sum's order are those of the two launches.
//
// The query as an array of its own stays in the graph, unevaluated, for a plan that does not read the words.
// `DARKBLOOM_QWEN4_QSA_QK_PACKED=0`: two launches. Load log: `[qwen4-qsa-qk-packed]`.
// By iwantaname21, as their submission 9fea0fb0 carries it.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPackedRope {
	typealias Launch = MLXFast.MLXFastKernel.Launch
	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_QSA_QK_PACKED")
	/// By width: those that passed the check at load.
	nonisolated(unsafe) private static var served = [Int: Launch]()

	private static let kernel = MLXFast.metalKernel(
		name: "qwen4_qsa_qk_norm_rope_packed", inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base", "scale"], outputNames: ["packed", "yk"], source: """
constexpr uint KG = QG < 2 ? QG : 2, QS = uint(W) * uint(16 / QG);
const uint lane = thread_index_in_simdgroup, el = lane & 3u, group = threadgroup_position_in_grid.x;
const bool query = group < QS;
const uint heads = query ? uint(QG) : KG, at = query ? group : group - QS, l = at % uint(W), h0 = at / uint(W) * heads;
const int64_t hs = query ? xq_strides[2] : xk_strides[2], step = query ? xq_strides[3] : xk_strides[3];
const device T* xb = query ? xq + l * xq_strides[1] + h0 * hs : xk + l * xk_strides[1] + h0 * hs;
const device T* wr = query ? wq : wk;
const int64_t ws = query ? wq_strides[0] : wk_strides[0];
vec<T, 4> w0, w1;
for (int i = 0; i < 4; ++i) { w0[i] = wr[(int(lane) * 4 + i) * ws]; w1[i] = wr[(128 + int(lane) * 4 + i) * ws]; }
const float th = (1.0f * float(int(l) + int(offs[0]))) * metal::precise::exp2(-(float(int(lane)) / 32.0f) * log_base[0]);
const float cs = metal::fast::cos(th), sn = metal::fast::sin(th), ev = eps[0];
const bool whole = step == 1 && (reinterpret_cast<ulong>(xb) & 7ul) == 0ul && (hs & 3) == 0;
vec<T, 4> made[QG][2];     // the normed row, four values a lane in each half
T turned[QG][2];           // its first 64 values behind the rotation
_Pragma("clang loop unroll(full)")
for (uint s = 0u; s < uint(QG); ++s) {
  if (s >= heads) break;
  const device T* xr = xb + int64_t(s) * hs;
  vec<T, 4> x0, x1;
  if (whole) { x0 = *(const device vec<T, 4>*)(xr + int(lane) * 4); x1 = *(const device vec<T, 4>*)(xr + 128 + int(lane) * 4); }
  else { for (int i = 0; i < 4; ++i) { x0[i] = xr[(int(lane) * 4 + i) * step]; x1[i] = xr[(128 + int(lane) * 4 + i) * step]; } }
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float tot = 0.0f;
    for (int i = 0; i < 4; ++i) { const float v = float(x0[i]); tot = (v * v) + tot; }
    for (int i = 0; i < 4; ++i) { const float v = float(x1[i]); tot = (v * v) + tot; }
    tot = simd_sum(0.0f + tot);
    const float inv = metal::precise::rsqrt(tot * (1.0f / 256.0f) + ev);
    for (int i = 0; i < 4; ++i) {
      made[s][0][i] = T((float(x0[i]) * inv) * (1.0f + float(w0[i])));
      made[s][1][i] = T((float(x1[i]) * inv) * (1.0f + float(w1[i])));
    }
  }
  const uint2 pk = as_type<uint2>(made[s][0]);
  const float r1 = float(as_type<vec<T, 4>>(simd_shuffle(pk, ushort(lane >> 2)))[el]);
  const float r2 = float(as_type<vec<T, 4>>(simd_shuffle(pk, ushort(8u + (lane >> 2))))[el]);
  const float rx1 = r1*cs - r2*sn, rx2 = r1*sn + r2*cs;
  turned[s][0] = T(rx1); turned[s][1] = T(rx2);
}
if (query) {
  // The words of the scores: two neighbouring heads of one component, scaled as `cbv2_sdpa_fragment_pack` does it.
  _Pragma("clang loop unroll(full)")
  for (uint p = 0u; p < uint(QG) / 2u; ++p) {
    const uint a = 2u * p, h = (h0 & 7u) + a;
    device uint* const to = packed + (((h0 >> 3u) * uint(W) + l) * 32u) * 32u + ((h & 4u) << 1u) + ((h >> 1u) & 1u);
    #define WORD(d_, x_, y_) { const uint d = d_; to[(d >> 3u) * 32u + ((d & 4u) << 2u) + ((d & 3u) << 1u)] = as_type<uint>(vec<T, 2>(T(float(x_) * scale[0]), T(float(y_) * scale[0]))); }
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) WORD(128u + lane * 4u + i, made[a][1][i], made[a + 1u][1][i])
    if (lane >= 16u) { _Pragma("clang loop unroll(full)") for (uint i = 0u; i < 4u; ++i) WORD(lane * 4u + i, made[a][0][i], made[a + 1u][0][i]) }
    WORD(lane, turned[a][0], turned[a + 1u][0])
    WORD(lane + 32u, turned[a][1], turned[a + 1u][1])
  }
} else {
  // The keys twice: for the pages, and behind the query for the scores.
  _Pragma("clang loop unroll(full)")
  for (uint s = 0u; s < KG; ++s) {
    const uint row = ((h0 + s) * uint(W) + l) * 256u;
    for (int both = 0; both < 2; ++both) {
      device T* const to = (both == 0 ? yk : (device T*)(packed + 2048u * uint(W))) + row;
      *(device vec<T, 4>*)(to + 128 + int(lane) * 4) = made[s][1];
      if (lane >= 16u) *(device vec<T, 4>*)(to + int(lane) * 4) = made[s][0];
      to[lane] = turned[s][0]; to[lane + 32u] = turned[s][1];
    }
  }
}
""", header: "using namespace metal;\n", ensureRowContiguous: false)
	private static func launch(_ w: Int, heads: Int) -> Launch {
		kernel.prepare(
			template: [("T", DType.bfloat16), ("W", w), ("QG", heads)], grid: (32 * w * (16 / heads + 1), 1, 1), threadGroup: (32, 1, 1),
			outputShapes: [[w * 2304], [1, 2, w, 256]], outputDTypes: [.uint32, .bfloat16])
	}
	private static func fits(_ a: Qwen4ExpAttention, _ q: MLXArray, _ k: MLXArray) -> Bool {
		a.attentionHeads == 16 && a.kvHeads == 2 && a.headDim == 256 && a.ropeDims == 64 && q.dtype == .bfloat16 && k.dtype == .bfloat16
			&& q.shape == [1, q.dim(1), 16, 256] && k.shape == [1, q.dim(1), 2, 256] && a.qNorm.weight.dtype == .bfloat16 && a.kNorm.weight.dtype == .bfloat16
	}
	private static func inputs(_ a: Qwen4ExpAttention, _ q: MLXArray, _ k: MLXArray, _ offsets: MLXArray) -> [MLXArray] {
		[q, k, a.qNorm.weight, a.kNorm.weight, Qwen4ExpRMSNormKernel.cachedScalar(a.qNorm.eps), offsets,
			Qwen4ExpRMSNormKernel.cachedScalar(log2(a.ropeBase)), Qwen4ExpRMSNormKernel.cachedScalar(Float(1.0 / 16.0))]
	}

	/// `q` [1, W, 16, 256] and `k` [1, W, 2, 256] as projected: the words for the scores and the keys as `Qwen4ExpQSAQKKernel` returns them, or nil.
	static func make(_ a: Qwen4ExpAttention, _ q: MLXArray, _ k: MLXArray, offsets: MLXArray) -> (packed: MLXArray, keys: MLXArray)? {
		guard offsets.shape == [1], offsets.dtype == .int32, let launch = served[q.dim(1)], fits(a, q, k), CBv2PackedQuery.serves(rows: q.dim(1)) else { return nil }
		let y = launch(inputs(a, q, k, offsets))
		return y.count == 2 ? (y[0], y[1]) : nil
	}

	/// Load only, behind the choice of the attention's plans: the words and the keys against the two launches', on every layer's norms.
	static func prepare(_ all: [Qwen4ExpAttention]) {
		served = [:]
		guard enabled, !all.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
		for w in [104, 128] where CBv2CopiedWide.widths.contains(w) && CBv2PackedQuery.serves(rows: w) {
			let heads = 2
			let made = launch(w, heads: heads)
			var wrong = "a launch failed"
			try? withError { fault in
				for (i, a) in all.enumerated() {
					func noise(_ last: Int, _ k: Int) -> MLXArray { MLXRandom.normal([1, w, last], key: MLXRandom.key(UInt64(0x5051_0000 + 64 * w + 4 * i + k))) }
					// The query as at 24 rows, each head ahead of its gate, and by itself; sizes from subnormal products to near the end of the range.
					let size: MLXArray = exp(noise(1, 2) * Float(i % 3 == 0 ? 12 : 1)), wide = i % 2 == 0
					let both: MLXArray = (noise(wide ? 8192 : 4096, 0) * size).asType(.bfloat16), k: MLXArray = (noise(512, 1) * size).asType(.bfloat16).reshaped(1, w, 2, 256)
					try checkedEval([both, k])
					let q: MLXArray = wide ? both.reshaped(1, w, 16, 512)[0..., 0..., 0..., 0 ..< 256] : both.reshaped(1, w, 16, 256), offsets = MLXArray([Int32([0, 511, 131_000][i % 3])])
					guard fits(a, q, k), let two = Qwen4ExpQSAQKKernel.apply(
						q: q, k: k, qWeight: a.qNorm.weight, kWeight: a.kNorm.weight, eps: a.qNorm.eps, offsets: offsets, rotaryDim: a.ropeDims, base: a.ropeBase),
						let packed = CBv2PackedQuery.pack(two.queries, two.keys, scale: Qwen4ExpRMSNormKernel.cachedScalar(Float(1.0 / 16.0)))
					else { wrong = "layer \(i): another shape"; return }
					let one = made(inputs(a, q, k, offsets))
					guard one.count == 2 else { return }
					let same: [MLXArray] = [arrayEqual(one[0], packed), arrayEqual(one[1].view(dtype: .uint16), two.keys.view(dtype: .uint16))]
					try checkedEval(same)
					try fault.check()
					guard same.allSatisfy({ $0.item(Bool.self) }) else { wrong = "layer \(i) differs"; return }
				}
				wrong = ""
			}
			if wrong == "" { served[w] = made }
			FileHandle.standardError.write(Data("[qwen4-qsa-qk-packed] W=\(w): \(wrong == "" ? "bit-exact on \(all.count) layers, serves" : "not used, " + wrong)\n".utf8))
		}
	}
}
