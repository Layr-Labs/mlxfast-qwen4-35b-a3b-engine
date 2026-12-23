// Copyright © 2026 Eigen Labs.
//
// Fused PLE post-projection mixer (`normKey` + `normQuery` + dot + gate +
// `normConv`) in ONE launch for both decode/verify windows and prefill chunks.
//
// Each `(token, stream)` slice is an independent `hiddenSize`-wide row (`2048`
// for A3B, `TG = 512`, `NS = 16` SIMD groups, `N_READS = 4` consecutive values
// per thread):
//   1. `normKey(rawKeys)` and `normQuery(hidden)` run in registers with
//      `Qwen4ExpRMSNormKernel.simdGroupsKernel`'s exact FP32 sum-of-squares and
//      two-stage `simd_sum`, sharing a single threadgroup barrier;
//   2. `prod = kn * qn` in BF16, reduced with MLX's `row_reduce` BF16 sum order
//      (`N_READS = 4` per thread, BF16 `simd_sum`, threadgroup partials, BF16
//      `simd_sum` + `+0` fold);
//   3. `gate = sigmoid(sign(g) * sqrt(max(|g|, floor)))`, `g = dot / divisor`,
//      using MLX's exact `Divide`, `Abs`, `Maximum`, `Sqrt`, `Sign`, `Sigmoid`,
//      and `Multiply` functors in BF16;
//   4. `gated = gate * values` written to `out_gated` while accumulating
//      `normConv(gated)`'s FP32 sum of squares in registers, writing
//      `out_normed` after one barrier.
//
// Eliminates 5 kernel launches per PLE call and all intermediate `keys`,
// `queries`, `keys * queries`, `dot` DRAM reads/writes (~400 MB saved on a 4K
// prompt). Enabled only after `preCheck` matches the reference graph bit for
// bit at load time across `< 32` and `>= 32` row counts.
// Kill switch: `DARKBLOOM_QWEN4_PLE_FUSED_MIX=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPLEMixKernel {
	static let envFlag = "DARKBLOOM_QWEN4_PLE_FUSED_MIX"

	static let enabledByEnvironment: Bool = {
		let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		return !["0", "false", "off", "no"].contains(raw ?? "")
	}()

	private struct GeometryKey: Hashable {
		let hiddenSize: Int
		let hcCount: Int
		let weightDType: DType
		let epsBits: UInt32
	}

	private struct LaunchKey: Hashable {
		let hiddenSize: Int
		let hcCount: Int
		let weightDType: DType
		let batch: Int
		let tokens: Int
	}

	private struct Constants {
		let eps: MLXArray
		let divisor: MLXArray
		let floor: MLXArray
	}

	private static let lock = NSLock()
	nonisolated(unsafe) private static var verdicts: [GeometryKey: Bool] = [:]
	nonisolated(unsafe) private static var constantsCache: [GeometryKey: Constants] = [:]
	nonisolated(unsafe) private static var launchCache:
		[LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

	private static func constants(for key: GeometryKey, eps: Float) -> Constants {
		lock.withLock {
			if let cached = constantsCache[key] { return cached }
			let epsArr = MLXArray([eps])
			let divArr = MLXArray([Float32(sqrt(Float(key.hiddenSize)))]).asType(.bfloat16)
			let flrArr = MLXArray([Float(1e-6)]).asType(.bfloat16)
			eval(epsArr, divArr, flrArr)
			let made = Constants(eps: epsArr, divisor: divArr, floor: flrArr)
			constantsCache[key] = made
			return made
		}
	}

	static func covers(
		hidden: MLXArray, rawKeys: MLXArray, values: MLXArray,
		normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
		hcCount: Int, hiddenSize: Int
	) -> Bool {
		let width = hcCount * hiddenSize
		guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
			hcCount == 4, hiddenSize == 2_048,
			hidden.ndim == 3, rawKeys.shape == hidden.shape,
			hidden.dim(2) == width,
			values.ndim == 3, values.dim(0) == hidden.dim(0),
			values.dim(1) == hidden.dim(1), values.dim(2) == hiddenSize,
			hidden.dtype == .bfloat16, rawKeys.dtype == .bfloat16, values.dtype == .bfloat16,
			normKey.groupSize == hiddenSize, normQuery.groupSize == hiddenSize,
			normConv.groupSize == hiddenSize,
			normKey.weight.shape == [width], normQuery.weight.shape == [width],
			normConv.weight.shape == [width],
			normKey.weight.dtype == normQuery.weight.dtype,
			normKey.weight.dtype == normConv.weight.dtype,
			[.bfloat16, .float32].contains(normKey.weight.dtype),
			normKey.eps == normQuery.eps, normKey.eps == normConv.eps
		else { return false }
		let totalRows = hidden.dim(0) * hidden.dim(1) * hcCount
		return totalRows >= 1 && totalRows <= 65_535
	}

	static func apply(
		hidden: MLXArray, rawKeys: MLXArray, values: MLXArray,
		normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
		hcCount: Int, hiddenSize: Int
	) -> (gated: MLXArray, normed: MLXArray)? {
		guard covers(
			hidden: hidden, rawKeys: rawKeys, values: values,
			normKey: normKey, normQuery: normQuery, normConv: normConv,
			hcCount: hcCount, hiddenSize: hiddenSize),
			Qwen4ExpDecodeProfile.dumpDirectory == nil
		else { return nil }
		let gKey = GeometryKey(
			hiddenSize: hiddenSize, hcCount: hcCount, weightDType: normKey.weight.dtype,
			epsBits: normKey.eps.bitPattern)
		guard lock.withLock({ verdicts[gKey] == true }) else { return nil }
		return launchUnchecked(
			hidden: hidden, rawKeys: rawKeys, values: values,
			normKey: normKey, normQuery: normQuery, normConv: normConv,
			hcCount: hcCount, hiddenSize: hiddenSize, gKey: gKey)
	}

	private static func launchUnchecked(
		hidden: MLXArray, rawKeys: MLXArray, values: MLXArray,
		normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
		hcCount: Int, hiddenSize: Int, gKey: GeometryKey
	) -> (gated: MLXArray, normed: MLXArray) {
		let batch = hidden.dim(0)
		let tokens = hidden.dim(1)
		let width = hcCount * hiddenSize
		let totalRows = batch * tokens * hcCount
		let consts = constants(for: gKey, eps: normKey.eps)
		let lKey = LaunchKey(
			hiddenSize: hiddenSize, hcCount: hcCount, weightDType: normKey.weight.dtype,
			batch: batch, tokens: tokens)
		let launch: MLXFast.MLXFastKernel.Launch
		if let cached = lock.withLock({ launchCache[lKey] }) {
			launch = cached
		} else {
			let built = kernel.prepare(
				template: [
					("T", DType.bfloat16),
					("WT", normKey.weight.dtype),
					("D", hiddenSize),
					("HC", hcCount),
					("TG", 512),
				],
				grid: (512, 1, totalRows),
				threadGroup: (512, 1, 1),
				outputShapes: [[batch, tokens, width], [batch, tokens, width]],
				outputDTypes: [.bfloat16, .bfloat16])
			lock.withLock {
				if launchCache.count < 128 {
					launchCache[lKey] = built
				}
			}
			launch = built
		}
		let outputs = launch([
			hidden, rawKeys, values,
			normKey.weight, normQuery.weight, normConv.weight,
			consts.eps, consts.divisor, consts.floor,
		])
		return (outputs[0], outputs[1])
	}

	@discardableResult
	static func preCheck(
		normKey: Qwen4ExpRMSNorm, normQuery: Qwen4ExpRMSNorm, normConv: Qwen4ExpRMSNorm,
		hcCount: Int, hiddenSize: Int
	) -> Bool {
		let width = hcCount * hiddenSize
		let probeZero = MLXArray.zeros([1, 1, width], dtype: .bfloat16)
		let probeValZero = MLXArray.zeros([1, 1, hiddenSize], dtype: .bfloat16)
		guard covers(
			hidden: probeZero, rawKeys: probeZero, values: probeValZero,
			normKey: normKey, normQuery: normQuery, normConv: normConv,
			hcCount: hcCount, hiddenSize: hiddenSize)
		else { return false }
		let gKey = GeometryKey(
			hiddenSize: hiddenSize, hcCount: hcCount, weightDType: normKey.weight.dtype,
			epsBits: normKey.eps.bitPattern)
		if let cached = lock.withLock({ verdicts[gKey] }) { return cached }
		var ok = true
		// Test decode/verify widths (< 32 rows) and prefill width (>= 32 rows, 33*4 = 132 rows).
		let widthsAndScales: [(Int, Float)] = [(1, 0.7), (2, 0.001), (4, 12.0), (33, 1.5)]
		for (idx, (w, scale)) in widthsAndScales.enumerated() where ok {
			let h = (MLXRandom.normal(
				[1, w, width], key: MLXRandom.key(UInt64(0x504C_4530 + idx * 3))) * scale)
				.asType(.bfloat16)
			let rk = (MLXRandom.normal(
				[1, w, width], key: MLXRandom.key(UInt64(0x504C_4531 + idx * 3))) * scale)
				.asType(.bfloat16)
			let val = (MLXRandom.normal(
				[1, w, hiddenSize], key: MLXRandom.key(UInt64(0x504C_4532 + idx * 3))) * scale)
				.asType(.bfloat16)
			let keys = normKey(rk).reshaped(1, w, hcCount, hiddenSize)
			let queries = normQuery(h).reshaped(1, w, hcCount, hiddenSize)
			var gate = (keys * queries).sum(axis: -1, keepDims: true)
			gate = gate / sqrt(Float(hiddenSize))
			let floor = MLXArray(Float(1e-6)).asType(gate.dtype)
			gate = MLX.sign(gate) * sqrt(MLX.maximum(MLX.abs(gate), floor))
			let refGated = (sigmoid(gate) * val.expandedDimensions(axis: -2)).reshaped(1, w, width)
			let refNormed = normConv(refGated)
			let cand = launchUnchecked(
				hidden: h, rawKeys: rk, values: val,
				normKey: normKey, normQuery: normQuery, normConv: normConv,
				hcCount: hcCount, hiddenSize: hiddenSize, gKey: gKey)
			eval(refGated, refNormed, cand.gated, cand.normed)
			let sameGated = all(refGated.view(dtype: .uint16) .== cand.gated.view(dtype: .uint16))
				.item(Bool.self)
			let sameNormed = all(
				refNormed.view(dtype: .uint16) .== cand.normed.view(dtype: .uint16)
			).item(Bool.self)
			if !sameGated || !sameNormed {
				ok = false
			}
		}
		lock.withLock { verdicts[gKey] = ok }
		FileHandle.standardError.write(
			Data(
				"[qwen4-ple-mix] load-time self-check: \(ok ? "ok" : "mismatched (off)")\n".utf8))
		return ok
	}

	private static let header = """
struct Qwen4PLEMixSigmoid {
  template <typename U>
  U operator()(U x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
struct Qwen4PLEMixSign {
  template <typename U>
  U operator()(U x) thread {
    return static_cast<U>((x > U(0)) - (x < U(0)));
  }
};
struct Qwen4PLEMixMax {
  template <typename U>
  U operator()(U x, U y) thread {
    if (metal::isnan(x)) { return x; }
    return x > y ? x : y;
  }
};
"""

	private static let mixSource = """
constexpr int N_READS = 4;
constexpr int NS = TG / 32;
constexpr int BLOCKS = D / (TG * N_READS);
constexpr int PER_THREAD = BLOCKS * N_READS;
threadgroup float part_k[NS];
threadgroup float part_q[NS];
threadgroup T part_dot[NS];
const uint lane = thread_index_in_simdgroup;
const uint v = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.z;
const uint bt = row / uint(HC);
const uint hc = row % uint(HC);
const int t = int(v) * 32 + int(lane);

const device T* h_row = h + size_t(row) * D;
const device T* rk_row = rk + size_t(row) * D;
const device T* val_row = val + size_t(bt) * D;
const size_t w_off = size_t(hc) * D;

float q_vals[PER_THREAD];
float k_vals[PER_THREAD];
float tot_q = 0.0f;
float tot_k = 0.0f;
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  for (int blk = 0; blk < BLOCKS; ++blk) {
    for (int i = 0; i < N_READS; ++i) {
      const int idx = blk * TG * N_READS + t * N_READS + i;
      const float qv = static_cast<float>(h_row[idx]);
      const float kv = static_cast<float>(rk_row[idx]);
      q_vals[blk * N_READS + i] = qv;
      k_vals[blk * N_READS + i] = kv;
      tot_q = (qv * qv) + tot_q;
      tot_k = (kv * kv) + tot_k;
    }
  }
  tot_q = 0.0f + tot_q;
  tot_k = 0.0f + tot_k;
}
const float pq = simd_sum(tot_q);
const float pk = simd_sum(tot_k);
if (lane == 0) {
  part_q[v] = pq;
  part_k[v] = pk;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float sum_q = simd_sum(int(lane) < NS ? part_q[lane] : 0.0f);
const float sum_k = simd_sum(int(lane) < NS ? part_k[lane] : 0.0f);
float inv_q;
float inv_k;
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  inv_q = metal::precise::rsqrt(sum_q * (1.0f / float(D)) + eps[0]);
  inv_k = metal::precise::rsqrt(sum_k * (1.0f / float(D)) + eps[0]);
}

T dot_tot = static_cast<T>(0);
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  for (int blk = 0; blk < BLOCKS; ++blk) {
    for (int i = 0; i < N_READS; ++i) {
      const int idx = blk * TG * N_READS + t * N_READS + i;
      const float sq = 1.0f + static_cast<float>(wq[w_off + idx]);
      const float sk = 1.0f + static_cast<float>(wk[w_off + idx]);
      const T qn = static_cast<T>((q_vals[blk * N_READS + i] * inv_q) * sq);
      const T kn = static_cast<T>((k_vals[blk * N_READS + i] * inv_k) * sk);
      const T prod = kn * qn;
      dot_tot = prod + dot_tot;
    }
  }
  dot_tot = static_cast<T>(0) + dot_tot;
}
const T pdot = static_cast<T>(simd_sum(static_cast<float>(dot_tot)));
if (lane == 0) {
  part_dot[v] = pdot;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const T dot = static_cast<T>(
    simd_sum(static_cast<float>(int(lane) < NS ? part_dot[lane] : static_cast<T>(0))));
T s_gate;
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  T g = dot / div_c[0];
  const T ag = metal::abs(g);
  const T mg = Qwen4PLEMixMax()(ag, flr_c[0]);
  const T sqg = static_cast<T>(metal::precise::sqrt(static_cast<float>(mg)));
  const T sg = Qwen4PLEMixSign()(g);
  g = sg * sqg;
  s_gate = Qwen4PLEMixSigmoid()(g);
}

device T* dst_gated = out_gated + size_t(row) * D;
device T* dst_normed = out_normed + size_t(row) * D;
float g_vals[PER_THREAD];
float tot_c = 0.0f;
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  for (int blk = 0; blk < BLOCKS; ++blk) {
    for (int i = 0; i < N_READS; ++i) {
      const int idx = blk * TG * N_READS + t * N_READS + i;
      const T gv = s_gate * val_row[idx];
      dst_gated[idx] = gv;
      const float gf = static_cast<float>(gv);
      g_vals[blk * N_READS + i] = gf;
      tot_c = (gf * gf) + tot_c;
    }
  }
  tot_c = 0.0f + tot_c;
}
const float pc = simd_sum(tot_c);
if (lane == 0) {
  part_k[v] = pc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float sum_c = simd_sum(int(lane) < NS ? part_k[lane] : 0.0f);
float inv_c;
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  inv_c = metal::precise::rsqrt(sum_c * (1.0f / float(D)) + eps[0]);
}
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  for (int blk = 0; blk < BLOCKS; ++blk) {
    for (int i = 0; i < N_READS; ++i) {
      const int idx = blk * TG * N_READS + t * N_READS + i;
      const float sc = 1.0f + static_cast<float>(wc[w_off + idx]);
      dst_normed[idx] = static_cast<T>((g_vals[blk * N_READS + i] * inv_c) * sc);
    }
  }
}
"""

	private static let kernel = MLXFast.metalKernel(
		name: "qwen4_ple_mix_fused",
		inputNames: ["h", "rk", "val", "wk", "wq", "wc", "eps", "div_c", "flr_c"],
		outputNames: ["out_gated", "out_normed"],
		source: mixSource,
		header: header,
		ensureRowContiguous: true)
}

extension Qwen4ExpPLEMixKernel {
	/// The gate and the reciprocal RMS are common to every channel of a stream.
	/// Keep the mix's reductions and both bfloat roundings in the pending residual.
	private static let gateHeader = header.replacingOccurrences(of: "  U operator()", with: "  [[clang::always_inline]] U operator()")
	private static let gateSource: String? = {
		guard let end = mixSource.range(of: "\n{\n  #pragma clang fp reassociate(off)", options: .backwards),
			mixSource[end.upperBound...].contains("dst_normed[idx]"),
			let start = Qwen4ExpWideWindows.edited(String(mixSource[..<end.lowerBound]), [
				("const float qv = static_cast<float>(h_row[idx]);", """
const T weighted = branch[bt * uint(D) + uint(idx)] * inject[row];
      const float qv = static_cast<float>(T(h_row[idx] + weighted));
"""),
				("""
device T* dst_gated = out_gated + size_t(row) * D;
device T* dst_normed = out_normed + size_t(row) * D;
float g_vals[PER_THREAD];
""", ""),
				("      dst_gated[idx] = gv;\n", ""),
				("      g_vals[blk * N_READS + i] = gf;\n", ""),
			]) else { return nil }
		return start + "\nif (t == 0) { gate[row] = s_gate; scale[row] = inv_c; }"
	}()

	/// Four columns of each stream. A tap reads the old state or forms the
	/// exact bfloat input that the mix used to store. Tap three is always
	/// the current row. The last nine such rows also form the new state.
	private static let tapsSource = """
const uint c = thread_position_in_grid.x * 4u, t = thread_position_in_grid.y, width = uint(t_in[0]);
bfloat4 values[4];
for (uint k = 0; k < 4u; ++k) {
  const uint r = t + 3u * k;
  values[k] = r < 9u ? bfloat4(0.0bf) : *(const device bfloat4*)(val + (r - 9u) * 2048u + c);
}
for (uint s = 0; s < 4u; ++s) {
  const uint col = s * 2048u + c;
  const float4 sc = 1.0f + float4(*(const device bfloat4*)(wc + col));
  const device bfloat4* w = (const device bfloat4*)(weight + col * 4u);
  const float4 w0 = float4(w[0]), w1 = float4(w[1]), w2 = float4(w[2]), w3 = float4(w[3]);
  float4 acc = 0.0f;
  bfloat4 gated, normed;
  for (uint k = 0; k < 4u; ++k) {
    const uint r = t + 3u * k;
    if (r < 9u) normed = *(const device bfloat4*)(state + r * 8192u + col);
    else {
      const uint q = (r - 9u) * 4u + s;
      gated = gate[q] * values[k];
      normed = bfloat4((float4(gated) * scale[q]) * sc);
    }
    acc = metal::fma(float4(normed), float4(w0[k], w1[k], w2[k], w3[k]), acc);
  }
  if (t + 9u >= width) *(device bfloat4*)(new_conv + (t + 9u - width) * 8192u + col) = normed;
  bfloat4 sv;
  for (uint i = 0; i < 4u; ++i) {
    const bfloat cv = bfloat(acc[i]);
    const bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::precise::exp(metal::abs(cv)));
    sv[i] = cv * ((cv < bfloat(0.0f)) ? y : (bfloat(1.0f) - y));
  }
  const bfloat4 ple = gated + sv;
  const bfloat4 weighted = *(const device bfloat4*)(branch + t * 2048u + c) * inject[t * 4u + s];
  const bfloat4 h = *(const device bfloat4*)(hidden + t * 8192u + col) + weighted;
  *(device bfloat4*)(out + t * 8192u + col) = h + ple;
}
"""

	/// A partial acceptance takes nine rows starting at keep in [state, normed].
	private static let keptSource = """
const uint c = thread_position_in_grid.x * 4u, y = thread_position_in_grid.y;
const uint r = uint(keep_in[0]) + y;
for (uint s = 0; s < 4u; ++s) {
  const uint col = s * 2048u + c;
  bfloat4 normed;
  if (r < 9u) normed = *(const device bfloat4*)(state + r * 8192u + col);
  else {
    const uint q = (r - 9u) * 4u + s;
    const float4 sc = 1.0f + float4(*(const device bfloat4*)(wc + col));
    const bfloat4 gated = gate[q] * *(const device bfloat4*)(val + (r - 9u) * 2048u + c);
    normed = bfloat4((float4(gated) * scale[q]) * sc);
  }
  *(device bfloat4*)(next + y * 8192u + col) = normed;
}
"""

	typealias Pending = (hyper: MLXArray, branch: MLXArray, injection: MLXArray)

	/// The arrays a shorter prefix still reads. No output or rejected suffix
	/// is read to reconstruct the state.
	struct Strip {
		let inputs: [MLXArray]
		let launch: MLXFast.MLXFastKernel.Launch
		func kept(_ count: Int) -> MLXArray { launch(inputs + [MLXArray([Int32(count)])])[0] }
	}

	struct Factors {
		let width: Int
		let stream: StreamOrDevice
		let gates, taps, kept: MLXFast.MLXFastKernel.Launch
		let constants, weights: [MLXArray]

		func run(_ layer: Qwen4ExpPLELayer, _ p: Pending, _ keys: MLXArray, _ val: MLXArray, _ state: MLXArray)
			-> (output: MLXArray, newConv: MLXArray, strip: Strip)?
		{
			guard stream == .default, p.hyper.shape == [1, width, 8192], p.branch.shape == [1, width, 2048],
				p.injection.shape == [1, width, 4], keys.shape == p.hyper.shape, val.shape == p.branch.shape,
				state.shape == [1, 9, 8192], p.hyper.dtype == .bfloat16, p.branch.dtype == .bfloat16, p.injection.dtype == .bfloat16,
				keys.dtype == .bfloat16, val.dtype == .bfloat16, state.dtype == .bfloat16,
				layer.normKey.weight === weights[0], layer.normQuery.weight === weights[1], layer.normConv.weight === weights[2],
				layer.conv1d.weight === weights[3]
			else { return nil }
			let factors = gates([p.hyper, keys, val, weights[0], weights[1], constants[0], constants[1], constants[2], p.branch, p.injection])
			guard factors.count == 2 else { return nil }
			let result = taps([state, val, weights[3], factors[0], factors[1], weights[2], p.hyper, constants[3], p.branch, p.injection])
			guard result.count == 2 else { return nil }
			let strip = Strip(inputs: [state, val, factors[0], factors[1], weights[2]], launch: kept)
			return (result[0], result[1], strip)
		}

		/// Check both complete arrays that the convolution no longer reads
		/// from memory, the output and state, and prefixes on either side of
		/// the transition from a partly old to an entirely new state.
		func matches(_ layer: Qwen4ExpPLELayer) throws -> Bool {
			for (i, size) in [Float(0.8), 0.004, 7].enumerated() {
				func sample(_ rows: Int, _ cols: Int, _ k: Int) -> MLXArray {
					let key = MLXRandom.key(UInt64(0x5046_0000 + width * 64 + i * 8 + k))
					return contiguous((MLXRandom.normal([1, rows, cols], key: key) * size).asType(.bfloat16))
				}
				let p: Pending = (sample(width, 8192, 0), sample(width, 2048, 1), sample(width, 4, 2))
				let keys = sample(width, 8192, 3), val = sample(width, 2048, 4), state = sample(9, 8192, 5)
				let hidden = Qwen4ExpGatedResidual.hyperInjectionGraph(branch: p.branch, hyper: p.hyper, injection: p.injection)
				try checkedEval([hidden, keys, val, state])
				if width != 512 {
					let ahead = Qwen4ExpLateResidual.formed(p.hyper, p.branch, p.injection)
					guard try Qwen4ExpWideWindows.bitEqual([hidden], [ahead]) else { return false }
				}
				guard let old = Qwen4ExpPLEMixKernel.apply(
					hidden: hidden, rawKeys: keys, values: val, normKey: layer.normKey, normQuery: layer.normQuery,
					normConv: layer.normConv, hcCount: layer.hcCount, hiddenSize: layer.hiddenSize),
					let ref = Qwen4ExpPLEConvKernel.applyForward(
						hidden: hidden, gated: old.gated, normed: old.normed, convState: state, conv1d: layer.conv1d,
						shortConvStateLen: layer.shortConvStateLen, convDilation: layer.convDilation, addResidual: true),
					let got = run(layer, p, keys, val, state)
				else { return false }
				let gate = got.strip.inputs[2].reshaped([1, width, 4, 1])
				let scale = got.strip.inputs[3].reshaped([1, width, 4, 1])
				let gated = gate * val.expandedDimensions(axis: 2)
				let gain = Float(1) + weights[2].asType(.float32).reshaped([1, 1, 4, 2048])
				let normed = ((gated.asType(.float32) * scale) * gain).asType(.bfloat16)
				let expected = [ref.output, ref.newConv, old.gated, old.normed]
				let actual = [got.output, got.newConv, gated.reshaped(hidden.shape), normed.reshaped(hidden.shape)]
				guard try Qwen4ExpWideWindows.bitEqual(expected, actual) else { return false }
				if width != 512 {
					let rows = concatenated([state, old.normed], axis: 1)
					let ends = [0, 1, 8, 9, 10, width / 2, width - 1, width]
					let wanted = ends.map { n in rows[0..., n ..< (n + 9), 0...] }
					guard try Qwen4ExpWideWindows.bitEqual(wanted, ends.map { got.strip.kept($0) }) else { return false }
				}
			}
			return true
		}
	}

	/// DARKBLOOM_QWEN4_PLE_FACTORS takes a list of widths, or 1 for all
	/// checked widths. Each layer retains only the widths it passed.
	static func prepareFactors(_ layer: Qwen4ExpPLELayer) -> [Int: Factors] {
		let setting = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLE_FACTORS"] ?? "512,128,104"
		let requested = Set(setting.split(separator: ",").compactMap { Int($0) })
		guard !requested.isEmpty, !requested.contains(0), enabledByEnvironment, Qwen4ExpPLEConvKernel.enabledByEnvironment,
			Device.defaultDevice().deviceType == .gpu, Qwen4ExpDecodeProfile.dumpDirectory == nil,
			!Qwen4ExpDecodeProfile.evaluatingHooksArmed, Qwen4ExpStageRepeat.spec == nil,
			layer.hcCount == 4, layer.hiddenSize == 2048, layer.normKey.weight.dtype == .bfloat16, let gateSource
		else { return [:] }
		let first = MLXFast.metalKernel(
			name: "qwen4_ple_factors", inputNames: ["h", "rk", "val", "wk", "wq", "eps", "div_c", "flr_c", "branch", "inject"],
			outputNames: ["gate", "scale"], source: gateSource, header: gateHeader, ensureRowContiguous: true)
		let last = MLXFast.metalKernel(
			name: "qwen4_ple_taps", inputNames: ["state", "val", "weight", "gate", "scale", "wc", "hidden", "t_in", "branch", "inject"],
			outputNames: ["out", "new_conv"], source: tapsSource, header: "using namespace metal;\n", ensureRowContiguous: true)
		let kept = MLXFast.metalKernel(
			name: "qwen4_ple_kept", inputNames: ["state", "val", "gate", "scale", "wc", "keep_in"],
			outputNames: ["next"], source: keptSource, header: "using namespace metal;\n", ensureRowContiguous: true
		).prepare(template: [], grid: (512, 9, 1), threadGroup: (64, 1, 1), outputShapes: [[1, 9, 8192]], outputDTypes: [.bfloat16])
		let geometry = GeometryKey(hiddenSize: 2048, hcCount: 4, weightDType: .bfloat16, epsBits: layer.normKey.eps.bitPattern)
		let c = constants(for: geometry, eps: layer.normKey.eps)
		var plans = [Int: Factors]()
		for w in [512, 128, 104] where setting == "1" || requested.contains(w) {
			let plan = Factors(
				width: w, stream: .default,
				gates: first.prepare(
					template: [("T", DType.bfloat16), ("WT", DType.bfloat16), ("D", 2048), ("HC", 4), ("TG", 512)],
					grid: (512, 1, w * 4), threadGroup: (512, 1, 1), outputShapes: [[w, 4], [w, 4]], outputDTypes: [.bfloat16, .float32]),
				taps: last.prepare(
					template: [], grid: (512, w, 1), threadGroup: (64, 1, 1),
					outputShapes: [[1, w, 8192], [1, 9, 8192]], outputDTypes: [.bfloat16, .bfloat16]),
				kept: kept, constants: [c.eps, c.divisor, c.floor, MLXArray([Int32(w)])],
				weights: [layer.normKey.weight, layer.normQuery.weight, layer.normConv.weight, layer.conv1d.weight])
			let ok = try? withError { fault -> Bool in
				let same = try plan.matches(layer)
				try fault.check()
				return same
			}
			if ok == true { plans[w] = plan }
			FileHandle.standardError.write(Data("[qwen4-ple-factors] layer \(layer.modelLayerIndex) width \(w): \(ok == true ? "bit-exact, serves" : "off")\n".utf8))
		}
		return plans
	}
}
