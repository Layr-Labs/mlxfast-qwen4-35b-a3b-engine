import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The drafter's mixers and its attention's output at one row, with the inputs of every output shared out to the SIMD groups of a threadgroup.
/// The served launches add an output's terms on one SIMD group a chain (eight blocks one behind the other for the output projection), and the
/// mixers read the hyper row inside the product. Here the norm is a launch of its own, sixteen (or four) SIMD groups each take their part of the
/// inputs, and the terms are added in the order of the one chain they replace: the same bits, compared at load on every mixer.
/// On M2, a recorded draft step: -13 us (three mixers) and -4 us (output) of 225. `DARKBLOOM_QWEN4_MTP_PARTS=0`: the served launches.
enum Qwen4ExpDrafterProducts {
	private static let lock = NSLock()
	nonisolated(unsafe) private static var mixerServes = false
	nonisolated(unsafe) private static var outputServes = false
	@TaskLocal private static var trying = false

	private static func launch(
		_ name: String, _ inputs: [String], _ outputs: [String], _ text: String, _ template: [(String, any KernelTemplateArg)],
		grid: (Int, Int, Int), group: Int, shapes: [[Int]]
	) -> MLXFast.MLXFastKernel.Launch {
		let kernel = MLXFast.metalKernel(name: name, inputNames: inputs, outputNames: outputs, source: text, header: header, ensureRowContiguous: true)
		let types: [DType] = shapes.map { _ in DType.bfloat16 }
		return kernel.prepare(template: template, grid: grid, threadGroup: (group, 1, 1), outputShapes: shapes, outputDTypes: types)
	}
	private static func normLaunch(_ residual: Bool) -> MLXFast.MLXFastKernel.Launch {
		let inputs: [String] = ["hyper", "branch", "inject", "weight", "eps", "inv"], template: [(String, any KernelTemplateArg)] = [("T", DType.bfloat16), ("RESIDUAL", residual)]
		return launch(
			"qwen4_mtp_parts_norm", inputs, ["hidden", "normed"], normText, template,
			grid: (512, 4, 1), group: 512, shapes: [residual ? [1, 1, 8192] : [1], [1, 1, 8192]])
	}
	private static let normPlain: MLXFast.MLXFastKernel.Launch = normLaunch(false)
	private static let normPending: MLXFast.MLXFastKernel.Launch = normLaunch(true)
	private static let down: MLXFast.MLXFastKernel.Launch = launch(
		"qwen4_mtp_parts_down", ["normed", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"], ["combined"], downText, [("T", DType.bfloat16)],
		grid: (512, 66, 1), group: 512, shapes: [[1, 1, 260]])
	private static let out: MLXFast.MLXFastKernel.Launch = launch(
		"qwen4_mtp_parts_out", ["x", "w", "scales", "biases"], ["y"], outText, [("T", DType.bfloat16)],
		grid: (128, 512, 1), group: 128, shapes: [[1, 1, 2048]])

	/// (hidden, normed, combined) of one row from the inputs of the folded launch (`Qwen4ExpHCFused.normHybrid`): hyper, branch, inject, the norm's
	/// weight, eps, 1 / hidden, then weight, scales and biases of the 6-bit down and the 8-bit inject bank. nil: that launch serves.
	static func mixer(_ inputs: [MLXArray], residual: Bool) -> (hidden: MLXArray, normed: MLXArray, combined: MLXArray)? {
		guard trying || lock.withLock({ mixerServes }), inputs.count == 12, inputs[0].shape == [1, 1, 8192],
			inputs[3].dtype == .bfloat16, inputs[6].shape == [256, 1536], inputs[9].shape == [4, 2048]
		else { return nil }
		for i in [0, 1, 2, 7, 8, 10, 11] where inputs[i].dtype != .bfloat16 { return nil }
		if residual, inputs[1].size != 2048 || inputs[2].size != 4 { return nil }
		let norm: MLXFast.MLXFastKernel.Launch = residual ? normPending : normPlain
		let first: [MLXArray] = norm(Array(inputs[0 ..< 6]))
		guard first.count == 2 else { return nil }
		let second: [MLXArray] = down([first[1]] + Array(inputs[6 ..< 12]))
		guard second.count == 1 else { return nil }
		if trying { made += 1 }
		return (residual ? first[0] : inputs[0], first[1], second[0])
	}

	/// The attention's output projection (4 bits, 4096 to 2048) of one row, or nil: the generic product serves.
	static func output(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
		guard trying || lock.withLock({ outputServes }), x.shape == [1, 1, 4096], x.dtype == .bfloat16,
			let q = linear as? QuantizedLinear, q.bits == 4, q.groupSize == 64, q.mode == .affine, q.bias == nil,
			q.weight.shape == [2048, 512], q.scales.dtype == .bfloat16, let biases = q.biases, biases.dtype == .bfloat16
		else { return nil }
		return out([x, q.weight, q.scales, biases]).first
	}

	/// Load only: both against the launches they replace, on every mixer with and without a pending branch, before they serve.
	static func preCheck(_ mixers: [Qwen4ExpGatedResidual], _ project: Linear?) {
		guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PARTS"), Device.defaultDevice().deviceType == .gpu else { return }
		func noise(_ n: Int, _ seed: UInt64, _ scale: Float) -> MLXArray {
			(MLXRandom.normal([1, 1, n], key: MLXRandom.key(0x4D50_0000 + seed)) * scale).asType(.bfloat16)
		}
		func equal(_ a: [MLXArray], _ b: [MLXArray]) throws -> Bool { try Qwen4ExpWideWindows.bitEqual(a, b) }
		let scales: [Float] = [0.03, 0.7, 2.5]
		let compared: Int = (try? withError { error -> Int in
			var n = 0
			CBv2DeferredHostFill.resolveBeforeEvaluation()
			for (m, mixer) in mixers.enumerated() {
				guard let injection = mixer.blockInjectWeight ?? Qwen4ExpFinalHCFused.verifiedInject(for: mixer) else { return 0 }
				let norm: Qwen4ExpRMSNorm = mixer.hcNorm
				let eps: MLXArray = MLXArray([norm.eps]), inverse: MLXArray = MLXArray([Float(1.0 / 2048.0)])
				for (i, scale) in scales.enumerated() {
					let seed: UInt64 = UInt64(m * 64 + i * 8)
					let hyper: MLXArray = noise(8192, seed, scale), branch: MLXArray = noise(2048, seed + 1, scale)
					let inject: MLXArray = (sigmoid(noise(4, seed + 2, 1)) * 2).asType(.bfloat16)
					guard let plan = Qwen4ExpHCFused.plan(
						hyper: hyper, norm: norm, down: mixer.inputMixWeightDown, injection: injection, up: mixer.inputMixWeightUp,
						hcCount: mixer.hcCount, hiddenSize: mixer.hiddenSize, wideSplit: mixer.wideSplit, actOnce: mixer.hcActOnce, fold: mixer.hcFold,
						foldRPT8: mixer.hcFoldRPT8) else { return 0 }
					for residual in [false, true] {
						func run() -> [MLXArray] {
							guard let y = Qwen4ExpHCFused.normHybrid(
								plan, hyper: hyper, branch: residual ? branch : hyper, inject: residual ? inject : hyper, residual: residual, norm: norm,
								eps: eps, inverse: inverse, down: mixer.inputMixWeightDown, injection: injection, tokenGrouped: nil) else { return [] }
							return [y.hidden, y.normed, y.combined]
						}
						let served: [MLXArray] = run()
						let before: Int = made
						let own: [MLXArray] = $trying.withValue(true) { run() }
						try error.check()
						guard made == before + 1, try equal(served, own) else { return 0 }
						n += 1
					}
				}
			}
			return n
		}) ?? 0
		let projected: Bool = (try? withError { error -> Bool in
			guard let project else { return false }
			for (i, scale) in scales.enumerated() {
				let x: MLXArray = noise(4096, UInt64(4096 + i), scale)
				let served: MLXArray = Qwen4ExpAffineQMM.apply(project, x)
				guard let own = $trying.withValue(true, operation: { output(project, x) }) else { return false }
				try error.check()
				guard try equal([served], [own]) else { return false }
			}
			return true
		}) ?? false
		lock.withLock {
			mixerServes = compared > 0
			outputServes = projected
		}
		let first: String = compared > 0 ? "bit-exact on \(compared) inputs, used" : "off", second: String = projected ? "bit-exact, used" : "off"
		Qwen4ExpWideWindows.report("drafter in parts", "mixers " + first + ", output " + second)
	}
	/// Load only: how many mixers `mixer` has made.
	nonisolated(unsafe) private static var made = 0

	private static let header: String = """
using namespace metal;
// A code in the low bits of a half is its value x 2^-24, exact and without a conversion; the input carries the 2^24.
#define QMTP_CODE(v) float(as_type<half>(ushort(v)))
template <typename T, int BITS, int N> inline float qmtp_input(const device T* p, thread float* x) {
  float sum = 0.0f;
  T v[N];
  for (int i = 0; i < N; ++i) v[i] = p[i];
  if (BITS == 8) {
    for (int i = 0; i < N; ++i) { sum += v[i]; x[i] = float(v[i]) * 0x1p24f; }
    return sum;
  }
  for (int i = 0; i < N; i += 4) {
    sum += v[i] + v[i + 1] + v[i + 2] + v[i + 3];
    x[i] = float(v[i]) * 0x1p24f;
    x[i + 1] = float(v[i + 1]) * (BITS == 6 ? 0x1p18f : 0x1p20f);
    x[i + 2] = float(v[i + 2]) * (BITS == 6 ? 0x1p20f : 0x1p24f);
    x[i + 3] = float(v[i + 3]) * (BITS == 6 ? 0x1p22f : 0x1p20f);
  }
  return sum;
}
template <int BITS, int N> inline float qmtp_dot(const device uint8_t* w, const thread float* x) {
  float a = 0.0f;
  if (BITS == 8) {
    for (int i = 0; i < N; ++i) a += x[i] * QMTP_CODE(w[i]);
    return a;
  }
  for (int i = 0; i < N / 4; ++i) {
    const thread float* v = x + 4 * i;
    if (BITS == 6) {
      const device uint8_t* c = w + 3 * i;
      a += QMTP_CODE(c[0] & 0x3f) * v[0];
      a += QMTP_CODE(c[0] & 0xc0) * v[1];
      a += QMTP_CODE(c[1] & 0x0f) * (v[1] * 256.0f);
      a += QMTP_CODE(c[1] & 0xf0) * v[2];
      a += QMTP_CODE(c[2] & 0x03) * (v[2] * 256.0f);
      a += QMTP_CODE(c[2] & 0xfc) * v[3];
    } else {
      const device uint8_t* c = w + 2 * i;
      a += (v[0] * QMTP_CODE(c[0] & 0x0f) + v[1] * QMTP_CODE(c[0] & 0xf0) + v[2] * QMTP_CODE(c[1] & 0x0f) + v[3] * QMTP_CODE(c[1] & 0xf0));
    }
  }
  return a;
}
// ROWS outputs of a product: each SIMD group takes PARTS-th of the K inputs, leaves every lane's term of every block, and the terms are added in
// the order of the one chain they replace.
template <typename T, int BITS, int N, int K, int ROWS, int PARTS>
inline void qmtp_rows(
    const device T* x, const device uint* w, const device T* s, const device T* b, device T* y, int row0, threadgroup float* part, uint sg, uint lane) {
  constexpr int SPAN = N * 32, BLOCKS = K / SPAN, OWN = BLOCKS / PARTS, BYTES = K * BITS / 8, GROUPS = K / 64;
  static_assert(OWN * PARTS == BLOCKS && BLOCKS * SPAN == K && ROWS <= PARTS, "the drafter's products");
  const device uint8_t* const w0 = (const device uint8_t*)w + row0 * BYTES + int(lane) * N * BITS / 8;
  const device T* const s0 = s + row0 * GROUPS + int(lane) * N / 64;
  const device T* const b0 = b + row0 * GROUPS + int(lane) * N / 64;
  for (int q = 0; q < OWN; ++q) {
    const int block = int(sg) * OWN + q;
    float v[N];
    const float sum = qmtp_input<T, BITS, N>(x + block * SPAN + int(lane) * N, v);
    for (int r = 0; r < ROWS; ++r) {
      const int g = r * GROUPS + block * (SPAN / 64);
      const float a = qmtp_dot<BITS, N>(w0 + r * BYTES + block * (SPAN * BITS / 8), v);
      part[(r * BLOCKS + block) * 32 + int(lane)] = float(s0[g]) * a + sum * float(b0[g]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= uint(ROWS)) return;
  float a = 0.0f;
  for (int block = 0; block < BLOCKS; ++block) a += part[(int(sg) * BLOCKS + block) * 32 + int(lane)];
  a = simd_sum(a);
  if (lane == 0u) y[row0 + int(sg)] = T(a);
}

"""
	private static let normText: String = """
// Stream s of the hyper row, with the pending branch added where RESIDUAL: sixteen SIMD groups, each one term of the sum of squares.
const uint s = threadgroup_position_in_grid.y, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
threadgroup float part[16];
const int k = int(sg) * 128 + int(lane) * 4, p = int(s) * 2048 + k;
T h[4];
float total = 0.0f;
for (int i = 0; i < 4; ++i) {
  h[i] = hyper[p + i];
  if (RESIDUAL) {
    const T weighted = branch[k + i] * T(inject[s]);
    h[i] = h[i] + weighted;
  }
  const float y = static_cast<float>(h[i]), square = y * y;
  total = square + total;
}
const float own = simd_sum(total);
if (lane == 0u) part[sg] = own;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float value = lane < 16u ? part[lane] : 0.0f, sum = simd_sum(value), mean = sum * inv[0], shifted = mean + eps[0];
const float r = metal::precise::rsqrt(shifted);
for (int i = 0; i < 4; ++i) {
  const float scaled = static_cast<float>(h[i]) * r, factor = 1.0f + static_cast<float>(weight[p + i]);
  if (RESIDUAL) hidden[p + i] = h[i];
  normed[p + i] = static_cast<T>(scaled * factor);
}

"""
	private static let downText: String = """
const int tile = int(threadgroup_position_in_grid.y);
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
threadgroup float part[4096];
if (tile < 64) qmtp_rows<T, 6, 8, 8192, 4, 16>(normed, down_w, down_s, down_b, combined, tile * 4, part, sg, lane);
else qmtp_rows<T, 8, 4, 8192, 2, 16>(normed, inject_w, inject_s, inject_b, combined + 256, (tile - 64) * 2, part, sg, lane);

"""
	private static let outText: String = """
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
threadgroup float part[1024];
qmtp_rows<T, 4, 16, 4096, 4, 4>(x, w, scales, biases, y, int(threadgroup_position_in_grid.y) * 4, part, sg, lane);

"""
}
