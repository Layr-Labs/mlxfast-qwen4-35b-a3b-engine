// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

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
				guard check.only == nil || check.only == name else { return false }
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
		var only: String?  // one plan by itself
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
		if !upReads {
			return k_holdmix.prepare(
			template: [("T", DType.bfloat16), ("R", 256), ("H", 2048), ("INJECT", true), ("XS", 2), ("YS", 2), ("BAND", 4), ("PAD", 4096)],
			grid: (16384, 8, 1), threadGroup: (128, 1, 1), outputShapes: [[1, 512, 2048], [1, 512, 4]], outputDTypes: [.bfloat16, .bfloat16])
	}
		return k_up24h32.prepare(
			template: [("T", DType.bfloat16), ("R", 256), ("H", 2048), ("INJECT", true)],
			grid: (32768, 4, 1), threadGroup: (256, 1, 1), outputShapes: [[1, 512, 2048], [1, 512, 4]], outputDTypes: [.bfloat16, .bfloat16])
	}

	static let mlpUp = Plan("MLP_UP", 40, standard: true) {
		if !upReads {
			return k_holdmix.prepare(
			template: [("T", DType.bfloat16), ("R", 256), ("H", 2048), ("INJECT", true), ("XS", 2), ("YS", 2), ("BAND", 4), ("PAD", 4096)],
			grid: (16384, 8, 1), threadGroup: (128, 1, 1), outputShapes: [[1, 512, 2048], [1, 512, 4]], outputDTypes: [.bfloat16, .bfloat16])
	}
		return k_up24h32.prepare(
			template: [("T", DType.bfloat16), ("R", 256), ("H", 2048), ("INJECT", true)],
			grid: (32768, 4, 1), threadGroup: (256, 1, 1), outputShapes: [[1, 512, 2048], [1, 512, 4]], outputDTypes: [.bfloat16, .bfloat16])
	}

	/// `mlpUp` with the normed streams of each 256 rows in an array of its own (`Qwen4ExpHCFused.mixerInHalves`): only the address of a tile's
	/// streams differs. nil where `mlpUp` does not serve.
	static func mlpUpHalves(_ act: MLXArray, up: Linear, normed: (MLXArray, MLXArray), raw: MLXArray) -> (MLXArray, MLXArray)? {
		guard mlpUp.serves, let q = up as? QuantizedLinear, let w = Qwen4ExpHCPrefillNax.residentUpWeight(for: q), let halves else { return nil }
		let r: [MLXArray] = halves([act.reshaped([512, 256]), w, normed.0, normed.1, raw.reshaped([512, 4])])
		return r.count == 2 ? (r[0], r[1]) : nil
	}
	nonisolated(unsafe) private static let halves: Launch? = {
		let old = "const device T* xr = xn + size_t(outRow)"
		if upReads {
			guard text_up24h32.components(separatedBy: old).count == 2 else { return nil }
			return MLXFast.metalKernel(
				name: "pt_up24h32_halves", inputNames: ["act", "w", "xn_a", "xn_b", "raw"], outputNames: ["mixed", "inj"],
				source: text_up24h32.replacingOccurrences(of: old, with: "const device T* xr = (m0 >= 256 ? xn_b - size_t(256) * size_t(4 * H) : xn_a) + size_t(outRow)"),
				header: Qwen4ExpHCPrefillNax.header, ensureRowContiguous: true, mathMode: .safe
			).prepare(
				template: [("T", DType.bfloat16), ("R", 256), ("H", 2048), ("INJECT", true)],
				grid: (32768, 4, 1), threadGroup: (256, 1, 1), outputShapes: [[1, 512, 2048], [1, 512, 4]], outputDTypes: [.bfloat16, .bfloat16])
		}
		guard source2.components(separatedBy: old).count == 2 else { return nil }
		return MLXFast.metalKernel(
			name: "pt_holdmix_halves", inputNames: ["act", "w", "xn_a", "xn_b", "raw"], outputNames: ["mixed", "inj"],
			source: source2.replacingOccurrences(of: old, with: "const device T* xr = (m >= 256 ? xn_b - size_t(256) * size_t(4 * H) : xn_a) + size_t(outRow)"),
			header: source3, ensureRowContiguous: true, mathMode: .safe
		).prepare(
			template: [("T", DType.bfloat16), ("R", 256), ("H", 2048), ("INJECT", true), ("XS", 2), ("YS", 2), ("BAND", 4), ("PAD", 4096)],
			grid: (16384, 8, 1), threadGroup: (128, 1, 1), outputShapes: [[1, 512, 2048], [1, 512, 4]], outputDTypes: [.bfloat16, .bfloat16])
	}()

	/// Reads of 32 columns first, 28 standing.
	static let sharedUp = Plan("SHARED_UP", 40, standard: true) {
		k_su32h28.prepare(
			template: [("T", DType.bfloat16), ("TM", 2), ("P", 4), ("N", 512), ("K", 2048), ("GS", 128)],
			grid: (4096, 16, 1), threadGroup: (128, 1, 1), outputShapes: [[512, 512]], outputDTypes: [.bfloat16])
	}

	/// 256 tiles of 32 columns, injection without branches.
	static let mlpDown = Plan("MLP_DOWN", 40, standard: downInjection) {
		k_dnq.prepare(
			template: [("T", DType.bfloat16), ("P", 4), ("IP", 32), ("S", 4), ("KI", 8192), ("SB", false)],
			grid: (40960, 1, 1), threadGroup: (128, 1, 1), outputShapes: [[4, 512, 256], [512, 4]], outputDTypes: [.float32, .bfloat16])
	}

	/// `mlpDown` with the normed streams of each 256 rows in an array of its own (`Qwen4ExpHCFused.mixerInHalves`): only the address of a tile's
	/// streams differs. nil where `mlpDown` does not serve.
	static func mlpDownHalves(_ inputs: [MLXArray]) -> [MLXArray]? {
		guard mlpDown.serves, let downHalves else { return nil }
		return downHalves(inputs)
	}
	/// For the load log of the mixers in halves: which text each of their launches here runs.
	static var halfTexts: String {
		let down: String = mlpDown.serves && downHalves != nil ? "32 columns, branchless injection" : "stock text"
		let up: String = !mlpUp.serves || halves == nil ? "none" : (upReads ? "squares of 2 x 4" : "held text before")
		return "down: " + down + ", up: " + up
	}
	nonisolated(unsafe) private static let downHalves: Launch? = {
		let pick: (String) -> String = { "\nconst device T* x = \($0) >= 256 ? x_b - size_t(256) * size_t(8192) : x_a;" }
		let tile = "const int y_row = ((tg / (N / NC)) % mt) * 64;", row = "const int row0 = (tg - tiles) * 8;"
		var text: String = text_dnq
		for (old, new) in [("int(x_shape[0])", "512"), ("int(x_shape[1])", "8192"), (tile, tile + pick("y_row")), (row, row + pick("row0"))] {
			guard text.components(separatedBy: old).count == 2 else { return nil }
			text = text.replacingOccurrences(of: old, with: new)
		}
		return MLXFast.metalKernel(
			name: "pt_dnq_halves", inputNames: ["x_a", "x_b", "w", "scales", "biases", "iw", "iscales", "ibiases"], outputNames: ["part", "raw"],
			source: text, header: Qwen4ExpHCPrefillNax.header + Qwen4ExpHCPrefillDown.loaderHeader + loader16, ensureRowContiguous: true, mathMode: .safe
		).prepare(
			template: [("T", DType.bfloat16), ("P", 4), ("IP", 32), ("S", 4), ("KI", 8192), ("SB", false)],
			grid: (40960, 1, 1), threadGroup: (128, 1, 1), outputShapes: [[4, 512, 256], [512, 4]], outputDTypes: [.float32, .bfloat16])
	}()

	/// The mixers' down with its injection rows read together, in both mixers. `DARKBLOOM_QWEN4_PROMPT_DOWN_INJECTION=0`: the launch before.
	private static let downInjection = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PROMPT_DOWN_INJECTION")

	/// 256 tiles of 32 columns, injection without branches.
	static let attentionDown = Plan("ATTENTION_DOWN", 40, standard: downInjection) {
		k_dnq.prepare(
			template: [("T", DType.bfloat16), ("P", 4), ("IP", 32), ("S", 4), ("KI", 8192), ("SB", false)],
			grid: (40960, 1, 1), threadGroup: (128, 1, 1), outputShapes: [[4, 512, 256], [512, 4]], outputDTypes: [.float32, .bfloat16])
	}

	/// The mixers' up with its operands read in blocks before the products, in both mixers. `DARKBLOOM_QWEN4_PROMPT_UP_READS=0`: the held launch before.
	private static let upReads = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PROMPT_UP_READS")

	private static let k_holdquery = MLXFast.metalKernel(
		name: "pt_holdquery", inputNames: ["x", "w"], outputNames: ["y"],
		source: source0, header: Qwen4ExpPrefillDense.heldHeader, ensureRowContiguous: true, mathMode: .safe)

	private static let k_holdmix = MLXFast.metalKernel(
		name: "pt_holdmix", inputNames: ["act", "w", "xn", "raw"], outputNames: ["mixed", "inj"],
		source: source2, header: source3, ensureRowContiguous: true, mathMode: .safe)

	private static let k_su32h28 = MLXFast.metalKernel(
		name: "pt_su32h28", inputNames: ["x", "gw", "gs", "gb", "uw", "us", "ub"], outputNames: ["y"],
		source: text_su32h28, header: CBv2Qwen4SharedGateUp.fullHeader, ensureRowContiguous: true, mathMode: .safe)

	private static let text_su32h28 = #"""
typedef typename BaseNAXFrag::template dtype_frag_t<T> frag_t;
const int M = int(x_shape[0]);
const int col = int(threadgroup_position_in_grid.x) * 16;
const int row = int(threadgroup_position_in_grid.y) * 16 * TM;
const int part = int(simdgroup_index_in_threadgroup);
const int rows = min(16 * TM, M - row);
const short m_frags = short((rows + 15) / 16);
const short2 sc = BaseNAXFrag::get_coord();
constexpr int KP = K / P;
const int k0 = part * KP;

const device T* xp[TM][2];
STEEL_PRAGMA_UNROLL
for (short i = 0; i < TM; i++) {
  STEEL_PRAGMA_UNROLL
  for (short h = 0; h < 2; h++) {
    const int r = min(int(i * 16 + sc.y + h * 8), rows - 1);
    xp[i][h] = x + size_t(row + r) * size_t(K) + k0 + sc.x;
  }
}
static_assert(TM == 2 && GS % 64 == 0, "whole tiles of 32 rows");
const uint lane_ = thread_index_in_simdgroup;
const device uchar* wp[2][2];
const device T* sp[2][2];
const device T* bp[2][2];
STEEL_PRAGMA_UNROLL for (short n = 0; n < 2; n++) STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
  const size_t wr = size_t(col + sc.y + h * 8);
  wp[n][h] = (n == 0 ? (const device uchar*)gw : (const device uchar*)uw) + wr * size_t(K) + k0;
  sp[n][h] = (n == 0 ? gs : us) + wr * size_t(K / GS) + k0 / GS;
  bp[n][h] = (n == 0 ? gb : ub) + wr * size_t(K / GS) + k0 / GS;
}
NAXTile<float, TM, 2> D;
D.clear();
struct Block { uint q[2][2][2]; ushort4 x[2][2][2]; ushort s[2][2], b[2][2]; };
#define READ(to, at) { const int k_ = (at); STEEL_PRAGMA_UNROLL for (short n = 0; n < 2; n++) STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) { \
    to.s[n][h] = as_type<ushort>(sp[n][h][k_ / GS]); to.b[n][h] = as_type<ushort>(bp[n][h][k_ / GS]); \
    STEEL_PRAGMA_UNROLL for (short j = 0; j < 2; j++) to.q[n][h][j] = *(const device uint*)(wp[n][h] + k_ + sc.x + j * 16); } \
  STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) STEEL_PRAGMA_UNROLL for (short j = 0; j < 2; j++) \
    to.x[i][h][j] = ushort4(*(const device packed_ushort4*)(xp[i][h] + k_ + j * 16)); }
Block cur;

STEEL_PRAGMA_NO_UNROLL
for (int k = 0; k < KP; k += 32) {
  READ(cur, k)
  float s[2][2], b[2][2];
  STEEL_PRAGMA_UNROLL for (short n = 0; n < 2; n++) STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) { s[n][h] = float(as_type<T>(cur.s[n][h])); b[n][h] = float(as_type<T>(cur.b[n][h])); }
  STEEL_PRAGMA_UNROLL for (short j = 0; j < 2; j++) {
    frag_t B[2];
    STEEL_PRAGMA_UNROLL for (short n = 0; n < 2; n++) STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
      const uint qw = cur.q[n][h][j];
      const half2 ev = as_type<half2>((qw & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
      const half2 od = as_type<half2>(((qw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
      const float sn = s[n][h], bn = b[n][h];
      B[n][h * 4 + 0] = static_cast<T>(sn * float(ev.x) + bn);
      B[n][h * 4 + 1] = static_cast<T>(sn * float(od.x) + bn);
      B[n][h * 4 + 2] = static_cast<T>(sn * float(ev.y) + bn);
      B[n][h * 4 + 3] = static_cast<T>(sn * float(od.y) + bn);
    }
    STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) {
      frag_t A;
      STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) { const vec<T, 4> av = as_type<vec<T, 4>>(cur.x[i][h][j]); STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) A[h * 4 + c] = av[c]; }
      BaseNAXFrag::mma(D.frag_at(i, 0), D.frag_at(i, 1), A, metal::bool_constant<false>{}, B[0], B[1], metal::bool_constant<true>{});
    }
  }

}

// Partition sums: lane-owned elements, so each partition parks its
// registers and SIMD group 0 adds them in ascending order.
constexpr int E = TM * 2 * 8;
threadgroup float park[4][32 * E];
static_assert(P == 4 && 32 * E == 1024, "park");
const uint lane = thread_index_in_simdgroup;
if (P > 1) {
  if (part > 0) {
    STEEL_PRAGMA_UNROLL
    for (short e = 0; e < E; e++) {
      park[part - 1][int(lane) * E + e] = D.val_frags[e / 8][e % 8];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (part == 0) {
  NAXTile<T, TM, 1> Y;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < TM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short e = 0; e < 8; e++) {
      T value[2];
      STEEL_PRAGMA_UNROLL
      for (short n = 0; n < 2; n++) {
        const int at = (i * 2 + n) * 8 + e;
        float total = D.val_frags[i * 2 + n][e];
        if (P > 1) {
          total = 0.0f + total;
          STEEL_PRAGMA_UNROLL
          for (short p = 1; p < P; p++) {
            total += park[p - 1][int(lane) * E + at];
          }
        }
        value[n] = static_cast<T>(total);
      }
      const T act = value[0] * HCDownSigmoid()(value[0]);
      Y.frag_at(i, 0)[e] = act * value[1];
    }
  }
  device T* yb = y + size_t(row) * size_t(N) + col;
  Y.store_safe(yb, N, short2(16, short(rows)));
}
"""#

	private static let k_dnq = MLXFast.metalKernel(
		name: "pt_dnq", inputNames: ["x", "w", "scales", "biases", "iw", "iscales", "ibiases"], outputNames: ["part", "raw"],
		source: text_dnq, header: Qwen4ExpHCPrefillNax.header + Qwen4ExpHCPrefillDown.loaderHeader + loader16, ensureRowContiguous: true, mathMode: .safe)

	private static let text_dnq = #"""
constexpr int BKP = 64 + 8;
constexpr int NC = 32;
constexpr int TS = NC * BKP;
threadgroup T Ws[(SB ? 1 : 2) * TS];
const int M = int(x_shape[0]);
const int K = int(x_shape[1]);
const int N = int(scales_shape[0]);
const int mt = (M + 63) / 64;
const int tiles = (N / NC) * mt * P;
const int job = int(threadgroup_position_in_grid.x);
const int tg = job;
const uint sg = simdgroup_index_in_threadgroup;
if (tg < tiles) {
    const int KP = K / P;
    const int pz = tg / ((N / NC) * mt);
    const int y_row = ((tg / (N / NC)) % mt) * 64;
    const int y_col = (tg % (N / NC)) * NC;
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int k0 = pz * KP;
    const int tix = int(sg) * 32 + int(lane);
    const int bi = tix / 4;
    const int bj = (tix % 4) * 16;
    const device uint8_t* lsrc = (const device uint8_t*)w + size_t(y_col + bi) * K + k0 + bj;
    const device T* lsc = scales + size_t(y_col + bi) * (K / 64) + k0 / 64;
    const device T* lbs = biases + size_t(y_col + bi) * (K / 64) + k0 / 64;
    HcdLoad16<T> ld;
    threadgroup T* ldst = Ws + bi * BKP + bj;
    const int tile_rows = min(64, M - y_row);
    const int sm = 16 * int(sg);
    const int rows = min(16, tile_rows - sm);
    const short2 sc = hcn_frag_coord(lane);
    const int r0 = min(sm + int(sc.y), tile_rows - 1);
    const int r1 = min(sm + int(sc.y) + 8, tile_rows - 1);
    const device T* x0 = x + size_t(y_row + r0) * K + k0 + sc.x;
    const device T* x1 = x + size_t(y_row + r1) * K + k0 + sc.x;
    hcn_acc D[2] = {hcn_acc(0), hcn_acc(0)};
    vec<T, 4> a_cur[4][2];
    vec<T, 4> a_next[4][2];
    ld.fetch(lsrc, lsc, lbs, 0);
    ld.store(ldst);
    if (rows > 0) {
        for (short s = 0; s < 4; s++) {
            a_cur[s][0] = *(const device vec<T, 4>*)(x0 + s * 16);
            a_cur[s][1] = *(const device vec<T, 4>*)(x1 + s * 16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0, it = 0; k < KP; k += 64, it++) {
        const bool more = k + 64 < KP;
        if (more) ld.fetch(lsrc, lsc, lbs, k + 64);
        if (rows > 0) {
            const int kn = more ? k + 64 : k;
            _Pragma("clang loop unroll(full)")
            for (short s = 0; s < 4; s++) {
                a_next[s][0] = *(const device vec<T, 4>*)(x0 + kn + s * 16);
                a_next[s][1] = *(const device vec<T, 4>*)(x1 + kn + s * 16);
            }
            const threadgroup T* ws = Ws + (SB ? 0 : (it & 1) * TS) + sc.y * BKP + sc.x;
            _Pragma("clang loop unroll(full)")
            for (short s = 0; s < 4; s++) {
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 2; j += 2) {
                    const threadgroup T* p0 = ws + (j * 16) * BKP + s * 16;
                    const threadgroup T* p1 = p0 + 16 * BKP;
                    vec<T, 8> b0, b1, a;
                    _Pragma("clang loop unroll(full)")
                    for (short h = 0; h < 2; h++) {
                        const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p0 + h * 8 * BKP);
                        const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(p1 + h * 8 * BKP);
                        for (short c = 0; c < 4; c++) {
                            b0[h * 4 + c] = u0[c];
                            b1[h * 4 + c] = u1[c];
                        }
                    }
                    for (short c = 0; c < 4; c++) {
                        a[c] = a_cur[s][0][c];
                        a[4 + c] = a_cur[s][1][c];
                    }
                    hcn_mma<T>(D[j], D[j + 1], a, b0, b1);
                }
            }
            for (short s = 0; s < 4; s++) {
                a_cur[s][0] = a_next[s][0];
                a_cur[s][1] = a_next[s][1];
            }
        }
        if (SB) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (more) ld.store(ldst);
        } else if (more) {
            ld.store(ldst + ((it + 1) & 1) * TS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (rows > 0) {
        device float* yp = part + size_t(pz) * M * N + size_t(y_row + sm) * N + y_col;
        for (short j = 0; j < 2; j++) {
            for (short i = 0; i < 8; i++) {
                const int r = sc.y + (i / 4) * 8;
                const int c = j * 16 + sc.x + (i % 4);
                if (r < rows) yp[r * N + c] = D[j][i];
            }
        }
    }
} else {
    typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
    const int row0 = (tg - tiles) * 8;
    const short lane = short(thread_index_in_simdgroup), qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
    constexpr int KP = KI / IP, EACH = IP / S, NB = KP / 8;
    threadgroup float (*park)[32] = (threadgroup float (*)[32])(Ws);
    // Columns 4 to 7 of a product are not used: their lanes repeat 0 to 3 instead of branching.
    const int c0 = fn & 3, c1 = c0 + 1;
    const device T* xr = x + size_t(row0 + fm) * size_t(KI) + fn;
    const device uint8_t* wa = (const device uint8_t*)iw + c0 * KI + fm;
    struct Part { uint x[NB]; uchar2 w[NB]; ushort s[2][KP / 64], b[2][KP / 64]; };
    #define READ(to, at) { const int k_ = (at); _Pragma("clang loop unroll(full)") for (int i = 0; i < NB; i++) { to.x[i] = *(const device uint*)(xr + k_ + 8 * i); to.w[i] = uchar2(wa[k_ + 8 * i], wa[KI + k_ + 8 * i]); } \
        _Pragma("clang loop unroll(full)") for (int g = 0; g < KP / 64; g++) { to.s[0][g] = as_type<ushort>(iscales[c0 * (KI / 64) + k_ / 64 + g]); to.s[1][g] = as_type<ushort>(iscales[c1 * (KI / 64) + k_ / 64 + g]); \
            to.b[0][g] = as_type<ushort>(ibiases[c0 * (KI / 64) + k_ / 64 + g]); to.b[1][g] = as_type<ushort>(ibiases[c1 * (KI / 64) + k_ / 64 + g]); } }
    const int first = int(sg) * EACH * KP;
    Part cur;

    for (int e = 0; e < EACH; e++) {
        READ(cur, first + e * KP)
        float2 C = float2(0.0f);
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < NB; i++) {
            const int g = i / 8;
            const float2 A = float2(float(as_type<T>(ushort(cur.x[i] & 0xffffu))), float(as_type<T>(ushort(cur.x[i] >> 16))));
            const float2 B = float2(float(static_cast<T>(float(as_type<T>(cur.s[0][g])) * float(cur.w[i][0]) + float(as_type<T>(cur.b[0][g])))),
                                    float(static_cast<T>(float(as_type<T>(cur.s[1][g])) * float(cur.w[i][1]) + float(as_type<T>(cur.b[1][g])))));
            mat_t Am, Bm, Cm, Dm;
            reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
            reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
            reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
            simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
            C = reinterpret_cast<thread float2&>(Dm.thread_elements());
        }
        if (fn < 4) {
            park[int(sg) * EACH + e][fm * 4 + fn] = C[0];
            park[int(sg) * EACH + e][fm * 4 + fn + 1] = C[1];
        }

    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float total = 0;
        for (int p = 0; p < IP; p++) total += park[p][lane];
        raw[(row0 + lane / 4) * 4 + lane % 4] = static_cast<T>(total);
    }
}

"""#

	private static let loader16 = #"""
template <typename T>
struct HcdLoad16 {
  uint32_t raw[4];
  T scale;
  T bias;
  void fetch(const device uint8_t* src, const device T* sc, const device T* bs, int k) thread {
    *(thread uint4*)raw = *(const device uint4*)(src + k);
    const int g = k / 64;
    scale = sc[g];
    bias = bs[g];
  }
  void store(threadgroup T* dst) const thread {
    const float s = float(scale), bb = float(bias);
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 4; i++) {
      const float4 q = float4(as_type<uchar4>(raw[i]));
      vec<T, 4> v;
      _Pragma("clang loop unroll(full)")
      for (short c = 0; c < 4; c++) v[c] = static_cast<T>(s * q[c] + bb);
      *(threadgroup vec<T, 4>*)(dst + 4 * i) = v;
    }
  }
};
"""#

	private static let k_up24h32 = MLXFast.metalKernel(
		name: "pt_up24h32", inputNames: ["act", "w", "xn", "raw"], outputNames: ["mixed", "inj"],
		source: text_up24h32, header: Qwen4ExpHCPrefillNax.header, ensureRowContiguous: true, mathMode: .safe)

	private static let text_up24h32 = #"""
threadgroup volatile uint occupancy[7168];
if (thread_index_in_threadgroup == 0u) {
  const uint slot = threadgroup_position_in_grid.x % 7168u;
  occupancy[slot] = threadgroup_position_in_grid.y;
  (void)occupancy[slot];
}
static_assert(R == 256 && H == 2048 && sizeof(T) == 2 && INJECT, "BF16 resident HC up+tail");
const uint sg = simdgroup_index_in_threadgroup;
const short2 fc = hcn_frag_coord(ushort(thread_index_in_simdgroup));
// Walk two adjacent column tiles across all 16-row blocks.
const int linear = int(threadgroup_position_in_grid.x) + int(threadgroup_position_in_grid.y) * (H / 16);
const int span = 4*(8);
const int tg_x = (linear / span * 4 + linear % 4) * 2 + int(sg) % 2;
const int h = tg_x * 16;
const int m0 = ((linear % span / 4)*4 + int(sg)/2)*16;
const device vec<T,8>* wb = (const device vec<T,8>*)(w + size_t(tg_x)*size_t(64 * R)) + thread_index_in_simdgroup;
hcn_acc C[1][4]; _Pragma("clang loop unroll(full)") for (short z = 0; z < 1; z++) _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; j++) C[z][j] = hcn_acc(0);
#pragma clang loop unroll_count(4)
for (int k = 0; k < R; k += 16) {
  const vec<T, 8> av0 = hcn_load_a<T, true>(act + size_t(m0 + 0) * size_t(R) + k, R, fc, 16);
  const device vec<T,8>* tile = wb + k * 8;
  const vec<T,8> b0 = tile[0], b1 = tile[32], b2 = tile[64], b3 = tile[96];
  hcn_mma<T>(C[0][0], C[0][1], av0, b0, b1);
  hcn_mma<T>(C[0][2], C[0][3], av0, b2, b3);
}
_Pragma("clang loop unroll(full)")
for (short z = 0; z < 1; z++) {
_Pragma("clang loop unroll(full)")
for (short r = 0; r < 2; r++) {
  const int outRow = m0 + z * 16 + int(fc.y) + int(r) * 8;
  const device T* xr = xn + size_t(outRow) * size_t(4 * H) + h + int(fc.x);
  vec<T, 4> total;
  _Pragma("clang loop unroll(full)")
  for (short s = 0; s < 4; s++) {
    const vec<T, 4> xq = *(const device vec<T, 4>*)(xr + s * H);
    _Pragma("clang loop unroll(full)")
    for (short c = 0; c < 4; c++) {
      T lifted = (hcn_sigmoid(static_cast<T>(C[z][s][r * 4 + c])) * xq[c]) + T(0);
      total[c] = s == 0 ? lifted : lifted + total[c];
    }
  }
  vec<T, 4> out;
  _Pragma("clang loop unroll(full)")
  for (short c = 0; c < 4; c++) out[c] = total[c] * T(0.25f);
  *(device vec<T, 4>*)(mixed + size_t(outRow) * size_t(H) + h + int(fc.x)) = out;
}
}
if (tg_x == 0) {
  for (int i = int(thread_index_in_simdgroup); i < 16 * 4; i += 32) {
    const size_t idx = size_t(m0) * 4u + uint(i);
    inj[idx] = T(2.0f) * hcn_sigmoid(raw[idx] / T(4.0f));
  }
}
"""#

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
		Layout.attentionDown,
		Layout.attentionUp,
		Layout.mlpDown,
		Layout.mlpUp,
		Layout.sharedUp,
	]

	static func reset() {
		for plan in plans { plan.publish(false) }
	}

	static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
		guard layers.count == 40, Device.defaultDevice().deviceType == .gpu,
			plans.contains(where: { $0.requested }) else { return }
		/// Every layer with all plans or with one: how often each was launched. nil where a launch failed or a bit differs.
		func counts(only: String? = nil) -> [String: Int]? {
		let test = Layout.Comparison()
			test.only = only
		let exact = (try? withError { error -> Bool in
			for (i, layer) in layers.enumerated() {
				try compare(layer, seed: 72100 + UInt64(i * 20), test: test)
				try error.check()
			}
			return !test.invalid
		}) == true
			return exact ? test.counts : nil
		}
		// All at once. If that fails, each by itself: a launch that cannot be made here does not take the others with it.
		let all = counts()
		for plan in plans where plan.requested {
			let count = (all ?? counts(only: plan.name))?[plan.name] ?? 0
			let use = count >= plan.minimum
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
		try block {
			guard let y = Qwen4ExpSparseMoePrefill.apply(layer.mlp, x, panels: layer.promptPanels)
			else { return [] }
			return [y]
		}
	}
}
