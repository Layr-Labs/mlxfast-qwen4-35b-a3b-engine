// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0
//
// Prefill MoE persistent-accumulator look-ahead (`up=3ec`, `down=1ec`) for
// `Qwen4ExpPrefillMoERegFast`: keeps NAX cooperative-tensor accumulators
// (`c0`, `c1`) resident across the K loop, prefetches 4-bit weight tiles
// `kAhead` 64-deep steps early via coalesced `packed_uint4` loads (`if (i < K_it)`
// prologue guard), prefetches activations early before weight unpack (`e`),
// and specializes compile-time `constexpr N, K` (`c`).
// Preserves `REG_FAST`'s exact `matmul2d_descriptor(16, 32, 16, false, true, true,
// multiply_accumulate)` MMA chain and K order -> 0-ULP bit-exact, 0 B spill, 0 B TGP.
// Load-time 0-ULP checked against `REG_FAST` across all 3 routes and raced
// (`trials: 24, cutoff: 0.99`) against the active incumbent before serving.
// Kill: `DARKBLOOM_QWEN4_PFMOE_AHEAD=0` (or `.._AHEAD_UP=0`, `.._AHEAD_DOWN=0`).

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPrefillMoEAhead {
	enum Mode: Int, Sendable { case base64 = 0, bn128Reg, bn128Deep, bn128TgpX, bn256TgpX }

	struct Spec: Sendable {
		let ahead: Int, early: Bool, mode: Mode, gx: Int
		var name: String {
			let sfx = gx == 64 ? "-gx64" : ""
			switch mode {
			case .base64: return "\(ahead)\(early ? "e" : "")c\(sfx)"
			case .bn128Reg: return "bn128-reg\(sfx)"
			case .bn128Deep: return "bn128-\(ahead)ec\(sfx)"
			case .bn128TgpX: return "bn128-tgpx\(sfx)"
			case .bn256TgpX: return "bn256-tgpx\(sfx)"
			}
		}
	}

	static let master = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_AHEAD")
	private static let v2Override: String? = {
		let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_AHEAD_V2"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		return (r == nil || r!.isEmpty) ? nil : r
	}()

	private static func parse(_ key: String, _ fallback: String) -> Spec? {
		guard master else { return nil }
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_" + key]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		var s = (raw == nil || raw!.isEmpty) ? fallback : raw!
		if ["0", "false", "off", "no"].contains(s) { return nil }
		if s.hasSuffix("c") { s.removeLast() }
		let early = s.hasSuffix("e")
		if early { s.removeLast() }
		guard let kAhead = Int(s), (1 ... 3).contains(kAhead) else {
			log("\(key): unsupported spec '\(raw ?? fallback)'")
			return nil
		}
		return Spec(ahead: kAhead, early: early, mode: .base64, gx: 64)
	}

	private static let upBase = parse("PFMOE_AHEAD_UP", "3ec")
	private static let downBase = parse("PFMOE_AHEAD_DOWN", "1ec")

	private static func candidates(gateUp: Bool) -> [Spec] {
		guard let base = gateUp ? upBase : downBase else { return [] }
		if let ov = v2Override {
			if ["0", "false", "off", "no"].contains(ov) { return [base] }
			if ov == "bn128_reg" { return [Spec(ahead: 1, early: true, mode: .bn128Reg, gx: 64)] }
			if ov == "bn128_deep" {
				return [Spec(ahead: gateUp ? 3 : 2, early: true, mode: .bn128Deep, gx: 64)]
			}
			if ov == "bn128_tgpx" || ov == "force" {
				return [Spec(ahead: 1, early: true, mode: .bn128TgpX, gx: 64)]
			}
			if ov == "bn256_tgpx" {
				return [Spec(ahead: 1, early: true, mode: .bn256TgpX, gx: 64)]
			}
		}
		return [
			base,
			Spec(ahead: 1, early: true, mode: .bn128Reg, gx: 64),
			Spec(ahead: gateUp ? 3 : 2, early: true, mode: .bn128Deep, gx: 64),
			Spec(ahead: 1, early: true, mode: .bn128TgpX, gx: 64),
			Spec(ahead: 1, early: true, mode: .bn128Reg, gx: 8),
			Spec(ahead: 1, early: true, mode: .bn128TgpX, gx: 8),
			Spec(ahead: 1, early: true, mode: .bn256TgpX, gx: 64),
			Spec(ahead: 1, early: true, mode: .bn256TgpX, gx: 8),
		]
	}

	private static let lock = NSLock()
	nonisolated(unsafe) private static var served: (up: Spec?, down: Spec?) = (nil, nil)
	nonisolated(unsafe) private static var passing: (up: [Bool], down: [Bool]) = ([], [])

	private static func log(_ message: String) {
		FileHandle.standardError.write(Data("[qwen4-pfmoe-ahead] \(message)\n".utf8))
	}

	static func disable() {
		lock.withLock { served = (nil, nil) }
	}

	static func begin() {
		let uc = candidates(gateUp: true).count
		let dc = candidates(gateUp: false).count
		lock.withLock {
			served = (nil, nil)
			passing = ([Bool](repeating: true, count: uc), [Bool](repeating: true, count: dc))
		}
	}

	/// 0-ULP bit comparison against `want` (`REG_FAST` / register kernel) on one route & bank.
	static func compare(
		_ want: MLXArray, x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
		bank: Qwen4ExpSparseMoePrefill.Bank, gateUp: Bool
	) {
		let specs = candidates(gateUp: gateUp)
		guard !specs.isEmpty else { return }
		for (idx, spec) in specs.enumerated() {
			let active = lock.withLock { gateUp ? passing.up[idx] : passing.down[idx] }
			guard active else { continue }
			let same = (try? withError { fault -> Bool in
				let got = run(
					spec, x: x, sorted: sorted, rowMap: rowMap, weight: bank.weight,
					scales: bank.scales, biases: bank.biases, gateUp: gateUp)
				try fault.check()
				CBv2DeferredHostFill.resolveBeforeEvaluation()
				try checkedEval(want, got)
				return want.shape == got.shape && Qwen4ExpPrefillMoE.sameBits(want, got)
			}) ?? false
			if !same {
				lock.withLock {
					if gateUp { passing.up[idx] = false } else { passing.down[idx] = false }
				}
			}
		}
	}

	struct RaceProbe {
		let gateUp: Bool
		let x: MLXArray
		let sorted: Qwen4ExpPrefillMoE.Sorted
		let rowMap: MLXArray?
		let bank: Qwen4ExpSparseMoePrefill.Bank
		var promptLike = false
	}

	static func coldRace(
		pairs: Int = 12, cutoff: Double = 0.985, run: (Bool) throws -> [MLXArray]
	) throws -> (won: Bool, ratio: Double) {
		for alt in [false, true] {
			let o = try run(alt); guard !o.isEmpty else { return (false, 1.0) }; try checkedEval(o)
		}
		var rs = [Double](); rs.reserveCapacity(pairs)
		for t in 0 ..< pairs {
			let af = t % 2 == 1
			func smp(_ alt: Bool) throws -> Double? {
				let o = try run(alt); guard !o.isEmpty else { return nil }
				let t0 = DispatchTime.now().uptimeNanoseconds; try checkedEval(o)
				let dt = DispatchTime.now().uptimeNanoseconds - t0; return dt == 0 ? nil : Double(dt)
			}
			guard let a = try smp(af), let b = try smp(!af) else { return (false, 1.0) }
			rs.append(af ? a / b : b / a)
		}
		let r = rs.sorted()[pairs / 2]; return (r < cutoff, r)
	}

	private static func evalIncumbent(_ p: RaceProbe) -> MLXArray {
		if let y = Qwen4ExpPromptExpertForms.launch(
			x: p.x, sorted: p.sorted, rowMap: p.rowMap,
			weight: p.bank.weight, scales: p.bank.scales, biases: p.bank.biases, gateUp: p.gateUp)
		{ return y }
		return Qwen4ExpPrefillMoERegFast.launch(
			x: p.x, sorted: p.sorted, rowMap: p.rowMap,
			weight: p.bank.weight, scales: p.bank.scales, biases: p.bank.biases,
			swiGLU: p.gateUp, tileMajor: false)
	}

	/// Cold-race every 0-ULP-verified candidate across random + skewed full-512 routes
	/// (`570 MB` up / `286 MB` down >> M5 Max SLC, `pairs: 12, cutoff: 0.985`).
	static func finish(_ ok: Bool, probes: [RaceProbe]) {
		guard ok else { lock.withLock { served = (nil, nil) }; return }
		let forcedV2 = v2Override != nil && !["0", "false", "off", "no"].contains(v2Override!)
		var chosenUp: Spec?, chosenDown: Spec?
		for gateUp in [true, false] {
			var ps = [RaceProbe]()
			for p in probes where p.gateUp == gateUp { ps.append(p) }
			let specs = candidates(gateUp: gateUp)
			let flags = lock.withLock { gateUp ? passing.up : passing.down }
			guard !ps.isEmpty, !specs.isEmpty else { continue }
			var best: Spec?, bestName = "incumbent", notes = [String]()
			for (idx, spec) in specs.enumerated() {
				guard idx < flags.count && flags[idx] else { notes.append("\(spec.name)=bad"); continue }
				if forcedV2 { best = spec; bestName = spec.name; notes.append("\(spec.name)=forced"); break }
				let res = try? withError { fault -> (won: Bool, ratio: Double) in
					let r = try coldRace(pairs: 12, cutoff: 0.985) { alt in
						var outs = [MLXArray](); outs.reserveCapacity(ps.count)
						for p in ps {
							if let sp = alt ? spec : best {
								outs.append(run(
									sp, x: p.x, sorted: p.sorted, rowMap: p.rowMap,
									weight: p.bank.weight, scales: p.bank.scales,
									biases: p.bank.biases, gateUp: gateUp))
							} else { outs.append(evalIncumbent(p)) }
						}
						try fault.check(); return outs
					}
					try fault.check(); return r
				}
				if let res {
					notes.append(String(format: "%@=%.4f", spec.name, res.ratio))
					if res.won { best = spec; bestName = spec.name }
				}
			}
			if gateUp { chosenUp = best } else { chosenDown = best }
			log("\(gateUp ? "up" : "down") (\(ps.count) cold): winner=\(bestName) [\(notes.joined(separator: ", "))]")
		}
		lock.withLock { served = (chosenUp, chosenDown) }
	}

	static func launch(
		x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
		weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool
	) -> MLXArray? {
		guard let spec = lock.withLock({ gateUp ? served.up : served.down }) else { return nil }
		return run(
			spec, x: x, sorted: sorted, rowMap: rowMap, weight: weight, scales: scales,
			biases: biases, gateUp: gateUp)
	}

	private static func run(
		_ spec: Spec, x: MLXArray, sorted: Qwen4ExpPrefillMoE.Sorted, rowMap: MLXArray?,
		weight: MLXArray, scales: MLXArray, biases: MLXArray, gateUp: Bool
	) -> MLXArray {
		let n = weight.dim(1)
		let k = weight.dim(2) * 8
		let gx = spec.gx
		let inputs = [
			x.reshaped([-1, k]), weight, scales, biases, sorted.tiles, sorted.tileCount,
			rowMap ?? sorted.ids,
		]
		let outShape = [[sorted.ids.size, 1, gateUp ? n / 2 : n]]
		if spec.mode == .base64 {
			let groups = (sorted.maxTiles + gx - 1) / gx * (n / 64)
			return kernel(
				inputs,
				template: [
					("T", x.dtype), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
					("N_C", n), ("K_C", k), ("AHEAD", spec.ahead), ("EARLY", spec.early), ("GX", gx),
				],
				grid: (gx * 32, groups * 2, 1), threadGroup: (32, 2, 1),
				outputShapes: outShape, outputDTypes: [x.dtype])[0]
		}
		if spec.mode == .bn256TgpX {
			let groups = (sorted.maxTiles + gx - 1) / gx * (n / 256)
			return tgpX256Kernel(
				inputs,
				template: [
					("T", x.dtype), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
					("N_C", n), ("K_C", k), ("GX", gx),
				],
				grid: (gx * 32, groups * 8, 1), threadGroup: (32, 8, 1),
				outputShapes: outShape, outputDTypes: [x.dtype])[0]
		}
		let groups = (sorted.maxTiles + gx - 1) / gx * (n / 128)
		let kObj = spec.mode == .bn128TgpX ? tgpXKernel : (spec.mode == .bn128Reg ? bn128RegKernel : bn128DeepKernel)
		var tmpl: [(String, any KernelTemplateArg)] = [
			("T", x.dtype), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
			("N_C", n), ("K_C", k), ("GX", gx),
		]
		if spec.mode == .bn128Deep { tmpl.append(("AHEAD", spec.ahead)) }
		return kObj(
			inputs, template: tmpl,
			grid: (gx * 32, groups * 4, 1), threadGroup: (32, 4, 1),
			outputShapes: outShape, outputDTypes: [x.dtype])[0]
	}

	private static let kernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_ahead_nax",
		inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
		outputNames: ["y"],
		source: source,
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
		ensureRowContiguous: true, mathMode: .safe)

	private static let bn128RegKernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_ahead_bn128_reg",
		inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
		outputNames: ["y"],
		source: "const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn128_reg<T, ROW_MAP, EPI, N_C, K_C, GX>(x, w, scales, biases, tiles, tc, row_map, y, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header,
		ensureRowContiguous: true, mathMode: .safe)

	private static let bn128DeepKernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_ahead_bn128_deep",
		inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
		outputNames: ["y"],
		source: "const uint32_t tc = tile_count[0]; qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 128, AHEAD, true, GX>(x, w, scales, biases, tiles, tc, row_map, y, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
		ensureRowContiguous: true, mathMode: .safe)

	private static let tgpXKernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_ahead_bn128_tgpx",
		inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
		outputNames: ["y"],
		source: "threadgroup T Xs[2 * 32 * 72]; const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn128_tgpx<T, ROW_MAP, EPI, N_C, K_C, GX>(x, w, scales, biases, tiles, tc, row_map, y, Xs, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header,
		ensureRowContiguous: true, mathMode: .safe)

	private static let tgpX256Kernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_ahead_bn256_tgpx",
		inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "row_map"],
		outputNames: ["y"],
		source: "threadgroup T Xs[2 * 32 * 72]; const uint32_t tc = tile_count[0]; qwen4_ahead::run_bn256_tgpx<T, ROW_MAP, EPI, N_C, K_C, GX>(x, w, scales, biases, tiles, tc, row_map, y, Xs, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header + bn256Header,
		ensureRowContiguous: true, mathMode: .safe)

	private static let source = """
const uint32_t tc = tile_count[0];
qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, EARLY, GX>(
  x, w, scales, biases, tiles, tc, row_map, y,
  threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

	private static let header = #"""
using namespace metal;
using namespace mlx::steel;
namespace qwen4_ahead {
STEEL_CONST int kBK = 64, kGS = 64;
STEEL_CONST short kSM = 32, kSN = 32, kTM = 2;

METAL_FUNC ushort4 transpose_packs(uint2 raw, uint lane) {
  const bool high = (lane & 8u) != 0, odd = (lane & 1u) != 0;
  const uint other = simd_shuffle_xor(high ? raw.x : raw.y, ushort(8));
  const ushort2 lo = as_type<ushort2>(high ? other : raw.x);
  const ushort2 hi = as_type<ushort2>(high ? raw.y : other);
  const ushort2 send = odd ? ushort2(lo.x, hi.x) : ushort2(lo.y, hi.y);
  const ushort2 recv = as_type<ushort2>(simd_shuffle_xor(as_type<uint>(send), ushort(1)));
  return odd ? ushort4(recv.x, lo.y, recv.y, hi.y) : ushort4(lo.x, recv.x, hi.x, recv.y);
}
struct Qwen4NAXSigmoid {
  template <typename T> T operator()(T x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
struct Qwen4NAXMultiply { template <typename T> T operator()(T x, T y) thread { return x * y; } };

template <typename T> struct WeightSlot { uint4 r0, r1; uint sb; };

template <bool HAS_ESC>
METAL_FUNC uint2 panel_sb20i_bits(uint p, uint nb, uint lut, const device uint* m) {
  const uint lh = simd_shuffle(lut, ushort(((p >> 15u) << 4u) | (nb & 15u)));
  if constexpr (HAS_ESC) {
    if (nb == 15u) { const uint r = m[32u + p]; return uint2(r >> 16u, r & 0xFFFFu); }
  }
  const uint sg = (p >> 14u) & 1u;
  return uint2((sg << 15u) | (lh & 0xFFFFu) | (p & 0x7Fu), ((sg ^ 1u) << 15u) | (lh >> 16u) | ((p >> 7u) & 0x7Fu));
}
METAL_FUNC uint decode_sb20_lane(uint sb_raw, uint lane, uint lut, const device uint* m) {
  const uint pkt = (lane >> 3) * 5u;
  const uint pw = simd_shuffle(sb_raw, ushort(pkt + ((lane & 7u) >> 1)));
  const uint nw = simd_shuffle(sb_raw, ushort(pkt + 4u));
  const uint2 v = panel_sb20i_bits<true>(
      (lane & 1u) ? (pw >> 16u) : (pw & 0xFFFFu), (nw >> (4u * (lane & 7u))) & 15u, lut, m);
  return v.x | (v.y << 16u);
}

template <typename T, bool EPI, int N_C, int K_C, int BN, bool PANEL = false, bool SB20 = false>
struct AheadLoader {
  const device uint32_t* src;
  uint threadLane;
  const device T* scales;
  const device T* biases;
  METAL_FUNC AheadLoader(
      const device uint32_t* w, const device T* sc, const device T* bi,
      const uint expert, const int col_block, const uint lid, const uint lane = 0) thread {
    if constexpr (PANEL) {
      const uint group = (expert * N_C + col_block * BN + (lid & ~31u)) / 32u;
      threadLane = lane;
      src = w + group * (K_C / kGS) * (SB20 ? 276u : 288u);
      return;
    }
    const int row = int(lid);
    const int r = EPI
        ? ((row / 16) & 1) * (N_C / 2) + col_block * (BN / 2) + ((row / 16) >> 1) * 16 + (row & 15)
        : col_block * BN + row;
    const size_t wr = size_t(expert) * size_t(N_C) + size_t(r);
    src = w + wr * size_t(K_C / 8);
    scales = sc + wr * size_t(K_C / kGS);
    biases = bi + wr * size_t(K_C / kGS);
  }
  METAL_FUNC void fetch(thread WeightSlot<T>& dst, const int kb) const thread {
    if constexpr (PANEL) {
      const device uint* panel = src + kb * (SB20 ? 276 : 288);
      dst.sb = SB20 ? ((threadLane < 20u) ? panel[threadLane] : 0u) : panel[threadLane];
      dst.r0 = uint4(*(const device uint4*)(panel + (SB20 ? 20 : 32) + 4 * threadLane));
      dst.r1 = uint4(*(const device uint4*)(panel + (SB20 ? 148 : 160) + 4 * threadLane));
      return;
    }
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r0 = uint4(p[0]); dst.r1 = uint4(p[1]);
    dst.sb = as_type<uint>(ushort2(as_type<ushort>(scales[kb]), as_type<ushort>(biases[kb])));
  }
  METAL_FUNC void fetch_lo(thread WeightSlot<T>& dst, const int kb) const thread {
    if constexpr (PANEL) {
      const device uint* panel = src + kb * (SB20 ? 276 : 288);
      dst.sb = SB20 ? ((threadLane < 20u) ? panel[threadLane] : 0u) : panel[threadLane];
      dst.r0 = uint4(*(const device uint4*)(panel + (SB20 ? 20 : 32) + 4 * threadLane));
      return;
    }
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r0 = uint4(p[0]);
    dst.sb = as_type<uint>(ushort2(as_type<ushort>(scales[kb]), as_type<ushort>(biases[kb])));
  }
  METAL_FUNC void fetch_hi(thread WeightSlot<T>& dst, const int kb) const thread {
    if constexpr (PANEL) {
      const device uint* panel = src + kb * (SB20 ? 276 : 288);
      dst.r1 = uint4(*(const device uint4*)(panel + (SB20 ? 148 : 160) + 4 * threadLane));
      return;
    }
    const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
    dst.r1 = uint4(p[1]);
  }
};

template <typename T, bool EPI, int N_C, int K_C, int BN, int AHEAD, bool EARLY, short kF, bool BYTES = false, bool PANEL = false, bool SB20 = false, bool FRACTION = false, bool kOne = false>
METAL_FUNC void ahead_loop(
    const device T* x, const thread uint (*x_off)[2],
    const thread AheadLoader<T, EPI, N_C, K_C, BN, PANEL, SB20>& loader,
    device T* y, const int row_start, const int rows, const int col_block,
    const uint sgid, const uint lane, const device uint* meta = nullptr, const uint one_off = 0) {
  const uint lut = SB20 ? meta[lane] : 0u;
  constexpr int K_it = K_C / kBK;
  constexpr bool kSplitFetch = (AHEAD > 1);
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c2 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c3 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) {
    c0[e] = 0.0f;
    if constexpr (kF > 1) c1[e] = 0.0f;
    if constexpr (kF > 2) c2[e] = 0.0f;
    if constexpr (kF > 3) c3[e] = 0.0f;
  }

  float acc = 0.0f;
  const bool high = lane & 8u, odd = lane & 1u;

  WeightSlot<T> q[AHEAD];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < AHEAD; i++) {
    if (i < K_it) loader.fetch(q[i], i);
  }

  STEEL_PRAGMA_NO_UNROLL
  for (int kb = 0; kb < K_it; kb++) {
    const uint4 cur0 = q[0].r0, cur1 = q[0].r1;
    const uint cur_sb = SB20 ? decode_sb20_lane(q[0].sb, lane, lut, meta) : q[0].sb;
    STEEL_PRAGMA_UNROLL for (short s = 0; s < AHEAD - 1; s++) q[s] = q[s + 1];
    if constexpr (!kSplitFetch) {
      if (kb + AHEAD < K_it) loader.fetch(q[AHEAD - 1], kb + AHEAD);
    }
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
      sh_sb[r] = simd_shuffle(cur_sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
    }
    auto run_sub = [&](uint4 w4, int k_base, short sub) {
      const int k = k_base + int(sub) * 16;
      vec<T, 4> a00, a01, a10, a11;
      if constexpr (EARLY && kF > 0) {
        a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k);
        a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
        if constexpr (kF > 1) {
          a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k);
          a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
        }
      }
      const uint2 words = sub == 0 ? uint2(w4.x, w4.y) : uint2(w4.z, w4.w);
      const ushort4 packs = PANEL ? as_type<ushort4>(words) : transpose_packs(words, lane);
      if constexpr (BYTES) {
        STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
          const ushort2 u = as_type<ushort2>(sh_sb[r]);
          const float sr = float(as_type<T>(u.x)), br = float(as_type<T>(u.y));
          const uint code = (w4[r] >> (4 * sub)) & 0x0f0f0f0fu;
          const half2 ev = as_type<half2>((code & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          const half2 od = as_type<half2>(((code >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          const int bo = (r / 2) * 8 + (r & 1) * 4;
          ct_b[bo + 0] = static_cast<T>(sr * float(ev.x) + br);
          ct_b[bo + 1] = static_cast<T>(sr * float(od.x) + br);
          ct_b[bo + 2] = static_cast<T>(sr * float(ev.y) + br);
          ct_b[bo + 3] = static_cast<T>(sr * float(od.y) + br);
        }
      } else {
        const uint2 pk = as_type<uint2>(packs);
        STEEL_PRAGMA_UNROLL for (short p = 0; p < 2; p++) {
          const ushort2 u0 = as_type<ushort2>(sh_sb[2 * p]), u1 = as_type<ushort2>(sh_sb[2 * p + 1]);
          // Each nibble can also be read as a half fraction * 2^24.
          // Scale the two row coefficients once; keep the FP32 affine
          // operation and the conversion to T in the same order.
          constexpr float shift = FRACTION ? 0x1p24f : 1.0f;
          const float s0 = float(as_type<T>(u0.x)) * shift, b0 = float(as_type<T>(u0.y));
          const float s1 = float(as_type<T>(u1.x)) * shift, b1 = float(as_type<T>(u1.y));
          const uint wp = pk[p];
          constexpr uint bits = FRACTION ? 0u : 0x64006400u;
          constexpr half base = FRACTION ? 0.0h : 1024.0h;
          const half2 n0 = as_type<half2>((wp & 0x000F000Fu) | bits) - half2(base);
#ifdef QWEN4_CODES_IN_PLACE
          constexpr bool in_place = FRACTION && EPI;
#else
          constexpr bool in_place = false;
#endif
          half2 n1, n2, n3;
          float o0 = s0, o1 = s1;
          if constexpr (in_place) {
            // The second and fourth code stay where they lie: 16 c as a half fraction is at most 240 * 2^-24, exact, and with a sixteenth
            // of the scale the product has the same value before its one rounding.
            const uint hi = wp >> 8u;
            n1 = as_type<half2>(wp & 0x00F000F0u);
            n2 = as_type<half2>(hi & 0x000F000Fu);
            n3 = as_type<half2>(hi & 0x00F000F0u);
            o0 = s0 * 0x1p-4f;
            o1 = s1 * 0x1p-4f;
          } else {
            n1 = as_type<half2>(((wp >> 4u) & 0x000F000Fu) | bits) - half2(base);
            n2 = as_type<half2>(((wp >> 8u) & 0x000F000Fu) | bits) - half2(base);
            n3 = as_type<half2>(((wp >> 12u) & 0x000F000Fu) | bits) - half2(base);
          }
          ct_b[p * 8 + 0] = static_cast<T>(s0 * float(n0.x) + b0);
          ct_b[p * 8 + 1] = static_cast<T>(o0 * float(n1.x) + b0);
          ct_b[p * 8 + 2] = static_cast<T>(s0 * float(n2.x) + b0);
          ct_b[p * 8 + 3] = static_cast<T>(o0 * float(n3.x) + b0);
          ct_b[p * 8 + 4] = static_cast<T>(s1 * float(n0.y) + b1);
          ct_b[p * 8 + 5] = static_cast<T>(o1 * float(n1.y) + b1);
          ct_b[p * 8 + 6] = static_cast<T>(s1 * float(n2.y) + b1);
          ct_b[p * 8 + 7] = static_cast<T>(o1 * float(n3.y) + b1);
        }
      }
      if constexpr (kF > 0) {
        if constexpr (!EARLY) {
          a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k);
          a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
        }
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
        op.run(ct_a, ct_b, c0);
      }
      // One row without the matrix unit but with its sums: for g = 0 ..< 4,
      // acc += (p[2g] + p[2g+1]) + (p[2g+8] + p[2g+9]), each rounded to FP32.
      if constexpr (kOne) {
        const float4 xv = float4(*(const device vec<T, 4>*)(x + one_off + k));
        float4 s0, s1;
        STEEL_PRAGMA_UNROLL for (short i = 0; i < 4; i++) {
          s0[i] = fma(xv[1], float(ct_b[4 * i + 1]), xv[0] * float(ct_b[4 * i]));
          s1[i] = fma(xv[3], float(ct_b[4 * i + 3]), xv[2] * float(ct_b[4 * i + 2]));
        }
        const float4 lo = float4(s0.xy, s1.xy), hi = float4(s0.zw, s1.zw);
        const float4 t = select(lo, hi, high) + simd_shuffle_xor(select(hi, lo, high), 8);
        const float2 mine = select(t.xz, t.yw, odd), other = simd_shuffle_xor(select(t.yw, t.xz, odd), 1);
        const float2 first = select(mine, other, odd), second = select(other, mine, odd);
        acc = (((acc + first.x) + first.y) + second.x) + second.y;
      }
      if constexpr (kF > 1) {
        if constexpr (!EARLY) {
          a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k);
          a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
        }
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
        op.run(ct_a, ct_b, c1);
      }
      // Rows 33 to 64 of the same expert reuse the weights in ct_b.
      if constexpr (kF > 2) {
        a00 = *(const device vec<T, 4>*)(x + x_off[2][0] + k);
        a01 = *(const device vec<T, 4>*)(x + x_off[2][1] + k);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
        op.run(ct_a, ct_b, c2);
      }
      if constexpr (kF > 3) {
        a10 = *(const device vec<T, 4>*)(x + x_off[3][0] + k);
        a11 = *(const device vec<T, 4>*)(x + x_off[3][1] + k);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
        op.run(ct_a, ct_b, c3);
      }
    };
    auto run_half = [&](uint4 w4, int k_base) {
      run_sub(w4, k_base, 0);
      run_sub(w4, k_base, 1);
    };
    run_half(cur0, kb * kBK);
    if constexpr (kSplitFetch) {
      if (kb + AHEAD < K_it) loader.fetch_lo(q[AHEAD - 1], kb + AHEAD);
    }
    run_half(cur1, kb * kBK + 32);
    if constexpr (kSplitFetch) {
      if (kb + AHEAD < K_it) loader.fetch_hi(q[AHEAD - 1], kb + AHEAD);
    }
  }

  if constexpr (kOne) {
    const uint col = (odd ? 8u : 0u) + ((lane >> 1u) & 3u) + ((lane >> 2u) & 4u);
    const size_t at = size_t(row_start + kF * 16);
    if constexpr (EPI) {
      const T g = static_cast<T>(acc), u = static_cast<T>(simd_shuffle_xor(acc, 8));
      if (!high) y[at * size_t(N_C / 2) + col_block * (BN / 2) + 16 * sgid + col] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
    } else {
      y[at * size_t(N_C) + col_block * BN + kSN * sgid + col + (high ? 16u : 0u)] = static_cast<T>(acc);
    }
    if constexpr (kF == 0) return;
  }
  constexpr short kT = kF > 0 ? kF : 1;
  if constexpr (EPI) {
    constexpr int NO = N_C / 2;
    NAXTile<T, kT, 1> act;
    STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
      const T g = static_cast<T>(c0[e]), u = static_cast<T>(c0[8 + e]);
      act.frag_at(0, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
    }
    if constexpr (kF > 1) {
      STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
        const T g = static_cast<T>(c1[e]), u = static_cast<T>(c1[8 + e]);
        act.frag_at(1, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
      }
    }
    if constexpr (kF > 2) {
      STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
        const T g = static_cast<T>(c2[e]), u = static_cast<T>(c2[8 + e]);
        act.frag_at(2, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
      }
    }
    if constexpr (kF > 3) {
      STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
        const T g = static_cast<T>(c3[e]), u = static_cast<T>(c3[8 + e]);
        act.frag_at(3, 0)[e] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
      }
    }
    device T* yb = y + size_t(row_start) * size_t(NO) + col_block * (BN / 2) + 16 * sgid;
    if (rows >= kF * 16) act.store(yb, NO); else act.store_safe(yb, NO, short2(16, short(rows)));
  } else {
    NAXTile<float, kT, 2> D;
    STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
      D.frag_at(0, 0)[e] = c0[e]; D.frag_at(0, 1)[e] = c0[8 + e];
      if constexpr (kF > 1) { D.frag_at(1, 0)[e] = c1[e]; D.frag_at(1, 1)[e] = c1[8 + e]; }
      if constexpr (kF > 2) { D.frag_at(2, 0)[e] = c2[e]; D.frag_at(2, 1)[e] = c2[8 + e]; }
      if constexpr (kF > 3) { D.frag_at(3, 0)[e] = c3[e]; D.frag_at(3, 1)[e] = c3[8 + e]; }
    }
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * BN + kSN * sgid;
    if (rows >= kF * 16) D.store(yb, N_C); else D.store_safe(yb, N_C, short2(kSN, short(rows)));
  }
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int BN, int AHEAD, bool EARLY, int GX, bool PANEL = false, bool BYTES = false, bool SB20 = false, bool MERGE = false, bool FRACTION = false, bool ONE = false>
METAL_FUNC void run_tile(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, uint3 tg, uint sgid, uint lane,
    const device uint* meta = nullptr) {
  constexpr int col_blocks = N_C / BN;
  // Round-robin the four quarters of a long panel strip. The expert
  // descriptor, offsets within it, and the K order are unchanged.
  constexpr bool interleave = PANEL && GX >= 64 && GX % 4 == 0;
  const uint it = interleave ? (tg.x & 3u) * uint(GX / 4) + (tg.x >> 2u) : tg.x;
  int tile = int(tg.y / uint(col_blocks)) * GX + int(it);
  int col_block = int(tg.y % uint(col_blocks));
#ifdef QWEN4_PANEL_STRIP
  // Reorder only complete groups of 32 descriptors. Keep the original order at either extreme of reuse.
  if constexpr (PANEL && GX >= 64 && GX % 32 == 0 && !MERGE && BN == 64) {
    // Sample the sorted descriptors for adjacent packets of one expert.
    // Every full SIMD group sees the same ballot, including surplus tiles.
    const uint index = (lane * tc) >> 5;
    const uint repeat = index + 1u < tc && tiles[4u * index + 1u] == tiles[4u * index + 5u];
    const uint matches = simd_sum(repeat);
    if (matches > 8u && matches < 24u) {
      const uint linear = tg.y * GX + tg.x;
      const uint slot = linear & 31u;
      const uint local = EPI ? slot : ((slot & 3u) * 8u + (slot >> 2u));
      tile = int(linear / (32u * col_blocks) * 32u + local);
      col_block = int((linear >> 5u) % col_blocks);
    }
  }
#endif
  if (tile >= int(tc)) return;
  constexpr short kRF = MERGE ? 4 : kTM;
  const device uint4* descs = (const device uint4*)tiles;
  const uint4 desc = descs[tile];
  const int row_start = int(desc.x);
  int rows = min(int(kSM), int(desc.z));
  if (rows <= 0) return;
  if constexpr (MERGE) {
    // An expert's tiles are consecutive and only the last can be short. Its
    // even tiles take the next one's rows too; its odd tiles are then done.
    int before = 0;
    while (before < tile && descs[tile - 1 - before].y == desc.y) before++;
    if (before & 1) return;
    if (tile + 1 < int(tc) && descs[tile + 1].y == desc.y) {
      rows += min(int(kSM), int(descs[tile + 1].z));
    }
  }
  const short m_frags = short((rows + 15) / 16);
  const short2 sc = BaseNAXFrag::get_coord();
  AheadLoader<T, EPI, N_C, K_C, BN, PANEL, SB20> loader(w, scales, biases, desc.y, col_block, sgid * 32 + uint(sc.y + 2 * sc.x), lane);
  uint x_off[kRF][2];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < kRF; i++) {
    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
      uint off = 0;
      if (i < m_frags) {
        const int sr = row_start + min(int(i * 16 + sc.y + h * 8), rows - 1);
        off = (ROW_MAP ? row_map[sr] : uint(sr)) * uint(K_C) + uint(sc.x);
      }
      x_off[i][h] = off;
    }
  }
  if constexpr (MERGE) {
    if (m_frags == 3) {
      ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 3, BYTES, PANEL, SB20, FRACTION>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane, meta);
      return;
    }
    if (m_frags == 4) {
      ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 4, BYTES, PANEL, SB20, FRACTION>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane, meta);
      return;
    }
  }
  if constexpr (ONE && !MERGE) {
    // Only for rows whose values are 0 or 2^-50 ... 2^50 in size. With the weights 0 or 2^-48 ... 2^44 (checked at load) every product is a
    // multiple of 2^-112, and so is every sum: nothing is subnormal, which the unit keeps and the cores flush, and nothing overflows.
    const int sr = row_start + rows - 1;
    const uint base = (ROW_MAP ? row_map[sr] : uint(sr)) * uint(K_C), one_off = base + uint(sc.x);
    bool plain = (rows & 15) == 1;
    if (plain) {
      ushort4 out = 0;
      for (uint i = lane * 4; i < uint(K_C); i += 128) {
        const ushort4 v = as_type<ushort4>(*(const device vec<T, 4>*)(x + base + i)) & 0x7fff;
        out |= select(ushort4(0), ushort4(1), ushort4(v - 0x2680) > ushort4(0x3200) && v != 0);
      }
      plain = simd_all(all(out == 0));
    }
    if (plain) {
      if (rows == 1) ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 0, BYTES, PANEL, SB20, FRACTION, true>(x, x_off, loader, y, row_start, 1, col_block, sgid, lane, meta, one_off);
      else ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 1, BYTES, PANEL, SB20, FRACTION, true>(x, x_off, loader, y, row_start, 16, col_block, sgid, lane, meta, one_off);
      return;
    }
  }
  if (m_frags <= 1) {
    ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 1, BYTES, PANEL, SB20, FRACTION>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane, meta);
  } else {
    ahead_loop<T, EPI, N_C, K_C, BN, AHEAD, EARLY, 2, BYTES, PANEL, SB20, FRACTION>(x, x_off, loader, y, row_start, rows, col_block, sgid, lane, meta);
  }
}
}

"""#

	private static let bn128Header = #"""
namespace qwen4_ahead {
template <typename T, typename CT>
METAL_FUNC void st_epi16(thread const CT& cf, device T* yb, int NO, short2 sc, int roff, int rows) {
  STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
    const int rr = roff + int(sc.y) + int(h) * 8;
    if (rr < rows) {
      vec<T, 4> o;
      STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
        const T g = T(cf[h * 4 + j]), u = T(cf[8 + h * 4 + j]);
        o[j] = Qwen4NAXMultiply()(Qwen4NAXMultiply()(g, Qwen4NAXSigmoid()(g)), u);
      }
      *(device vec<T, 4>*)(yb + size_t(rr) * size_t(NO) + sc.x) = o;
    }
  }
}
template <typename T, typename CT>
METAL_FUNC void st_lin16(thread const CT& cf, device T* yb, int NC, short2 sc, int roff, int rows) {
  STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
    const int rr = roff + int(sc.y) + int(h) * 8;
    if (rr < rows) {
      vec<T, 4> o0, o1;
      STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) { o0[j] = T(cf[h * 4 + j]); o1[j] = T(cf[8 + h * 4 + j]); }
      *(device vec<T, 4>*)(yb + size_t(rr) * size_t(NC) + sc.x) = o0;
      *(device vec<T, 4>*)(yb + size_t(rr) * size_t(NC) + 16 + sc.x) = o1;
    }
  }
}
template <typename T, bool EPI, int N_C, int K_C, short kF>
METAL_FUNC void bn128_reg_loop(
    const device T* x, const thread uint (*x_off)[2],
    const device uint32_t* wsrc, const device T* sc_src, const device T* bi_src,
    device T* y, int row_start, int rows, int col_block, uint sgid, uint lane, short2 sc) {
  constexpr int K_it = K_C / kBK;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) { c0[e] = 0.0f; if constexpr (kF > 1) c1[e] = 0.0f; }
  const device packed_uint4* wp0 = (const device packed_uint4*)wsrc;
  uint4 r0 = uint4(wp0[0]), r1 = uint4(wp0[1]);
  uint sb = as_type<uint>(vec<T, 2>(sc_src[0], bi_src[0]));
  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) sh_sb[r] = simd_shuffle(sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
    STEEL_PRAGMA_NO_UNROLL for (short s4 = 0; s4 < 4; s4++) {
      const int k = kb * kBK + int(s4) * 16;
      const vec<T, 4> a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k), a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
      const uint2 w2 = (s4 == 0) ? uint2(r0.x, r0.y) : (s4 == 1) ? uint2(r0.z, r0.w) : (s4 == 2) ? uint2(r1.x, r1.y) : uint2(r1.z, r1.w);
      if (s4 == 1 && kb + 1 < K_it) {
        const device packed_uint4* p = (const device packed_uint4*)(wsrc + (kb + 1) * 8);
        r0 = uint4(p[0]); sb = as_type<uint>(vec<T, 2>(sc_src[kb + 1], bi_src[kb + 1]));
      } else if (s4 == 3 && kb + 1 < K_it) { r1 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[1]); }
      const ushort4 packs = transpose_packs(w2, lane);
      const uint2 pk = as_type<uint2>(packs);
      STEEL_PRAGMA_UNROLL for (short p = 0; p < 2; p++) {
        const vec<T, 2> v0 = as_type<vec<T, 2>>(sh_sb[2 * p]), v1 = as_type<vec<T, 2>>(sh_sb[2 * p + 1]);
        const float s0 = float(v0[0]), b0 = float(v0[1]), s1 = float(v1[0]), b1 = float(v1[1]);
        const uint wp = pk[p];
        const half2 n0 = as_type<half2>((wp & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n1 = as_type<half2>(((wp >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n2 = as_type<half2>(((wp >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n3 = as_type<half2>(((wp >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        ct_b[p * 8 + 0] = T(s0 * float(n0.x) + b0); ct_b[p * 8 + 1] = T(s0 * float(n1.x) + b0);
        ct_b[p * 8 + 2] = T(s0 * float(n2.x) + b0); ct_b[p * 8 + 3] = T(s0 * float(n3.x) + b0);
        ct_b[p * 8 + 4] = T(s1 * float(n0.y) + b1); ct_b[p * 8 + 5] = T(s1 * float(n1.y) + b1);
        ct_b[p * 8 + 6] = T(s1 * float(n2.y) + b1); ct_b[p * 8 + 7] = T(s1 * float(n3.y) + b1);
      }
      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
      if constexpr (kF > 1) {
        const vec<T, 4> a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k), a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
        op.run(ct_a, ct_b, c0);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
        op.run(ct_a, ct_b, c1);
      } else { op.run(ct_a, ct_b, c0); }
    }
  }
  if constexpr (EPI) {
    device T* yb = y + size_t(row_start) * size_t(N_C / 2) + col_block * 64 + 16 * sgid;
    st_epi16(c0, yb, N_C / 2, sc, 0, rows); if constexpr (kF > 1) st_epi16(c1, yb, N_C / 2, sc, 16, rows);
  } else {
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * 128 + kSN * sgid;
    st_lin16(c0, yb, N_C, sc, 0, rows); if constexpr (kF > 1) st_lin16(c1, yb, N_C, sc, 16, rows);
  }
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int GX>
METAL_FUNC void run_bn128_reg(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, uint3 tg, uint sgid, uint lane) {
  constexpr int col_blocks = N_C / 128;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int row_start = int(desc.x), rows = min(int(kSM), int(desc.z));
  if (rows <= 0) return;
  const short m_frags = short((rows + 15) / 16);
  const short2 sc = BaseNAXFrag::get_coord();
  const int row = int(sgid * 32 + uint(sc.y + 2 * sc.x));
  const int r = EPI ? ((row / 16) & 1) * (N_C / 2) + col_block * 64 + ((row / 16) >> 1) * 16 + (row & 15) : col_block * 128 + row;
  const size_t wr = size_t(desc.y) * size_t(N_C) + size_t(r);
  uint x_off[kTM][2];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < kTM; i++) STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
    uint off = 0;
    if (i < m_frags) { const int sr = row_start + min(int(i * 16 + sc.y + h * 8), rows - 1); off = (ROW_MAP ? row_map[sr] : uint(sr)) * uint(K_C) + uint(sc.x); }
    x_off[i][h] = off;
  }
  const device uint32_t* wsrc = w + wr * size_t(K_C / 8);
  const device T* sc_src = scales + wr * size_t(K_C / kGS), *bi_src = biases + wr * size_t(K_C / kGS);
  if (m_frags <= 1) bn128_reg_loop<T, EPI, N_C, K_C, 1>(x, x_off, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, sc);
  else bn128_reg_loop<T, EPI, N_C, K_C, 2>(x, x_off, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, sc);
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int GX>
METAL_FUNC void run_bn128_tgpx(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, threadgroup T* Xs, uint3 tg, uint sgid, uint lane) {
  constexpr int col_blocks = N_C / 128, K_it = K_C / kBK, kLDX = 72, kS = 32 * kLDX;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int row_start = int(desc.x), rows = min(int(kSM), int(desc.z));
  if (rows <= 0) return;
  const uint tid = sgid * 32u + lane;
  const int ld_r = int(tid >> 2), ld_c = int(tid & 3u) * 16;
  const bool two_frags = rows > 16, ld_act = two_frags || ld_r < 16;
  const int sr = row_start + min(ld_r, rows - 1);
  const device T* x_ld = x + size_t(ROW_MAP ? row_map[sr] : uint(sr)) * size_t(K_C) + ld_c;
  if (ld_act) {
    const device uint4* xp = (const device uint4*)x_ld;
    threadgroup uint4* xd = (threadgroup uint4*)(Xs + ld_r * kLDX + ld_c);
    xd[0] = xp[0]; xd[1] = xp[1];
  }
  const short2 sc = BaseNAXFrag::get_coord();
  const int row = int(sgid * 32 + uint(sc.y + 2 * sc.x));
  const int r = EPI ? ((row / 16) & 1) * (N_C / 2) + col_block * 64 + ((row / 16) >> 1) * 16 + (row & 15) : col_block * 128 + row;
  const size_t wr = size_t(desc.y) * size_t(N_C) + size_t(r);
  const device uint32_t* wsrc = w + wr * size_t(K_C / 8);
  const device T* sc_src = scales + wr * size_t(K_C / kGS), *bi_src = biases + wr * size_t(K_C / kGS);
  const device packed_uint4* wp0 = (const device packed_uint4*)wsrc;
  uint4 r0 = uint4(wp0[0]), r1 = uint4(wp0[1]);
  uint sb = as_type<uint>(vec<T, 2>(sc_src[0], bi_src[0]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr auto desc_m = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc_m, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) { c0[e] = 0.0f; c1[e] = 0.0f; }
  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) sh_sb[rr] = simd_shuffle(sb, ushort((lane & ~9u) | uint((rr & 1) + (rr >> 1) * 8)));
    const threadgroup T* xs_cur = Xs + (kb & 1) * kS;
    if (kb + 1 < K_it && ld_act) {
      const device uint4* xp = (const device uint4*)(x_ld + (kb + 1) * kBK);
      threadgroup uint4* xd = (threadgroup uint4*)(Xs + ((kb + 1) & 1) * kS + ld_r * kLDX + ld_c);
      xd[0] = xp[0]; xd[1] = xp[1];
    }
    STEEL_PRAGMA_NO_UNROLL for (short s4 = 0; s4 < 4; s4++) {
      const int kc = int(s4) * 16 + int(sc.x);
      const vec<T, 4> a00 = *(const threadgroup vec<T, 4>*)(xs_cur + int(sc.y) * kLDX + kc);
      const vec<T, 4> a01 = *(const threadgroup vec<T, 4>*)(xs_cur + (int(sc.y) + 8) * kLDX + kc);
      const uint2 w2 = (s4 == 0) ? uint2(r0.x, r0.y) : (s4 == 1) ? uint2(r0.z, r0.w) : (s4 == 2) ? uint2(r1.x, r1.y) : uint2(r1.z, r1.w);
      if (s4 == 1 && kb + 1 < K_it) {
        const device packed_uint4* p = (const device packed_uint4*)(wsrc + (kb + 1) * 8);
        r0 = uint4(p[0]); sb = as_type<uint>(vec<T, 2>(sc_src[kb + 1], bi_src[kb + 1]));
      } else if (s4 == 3 && kb + 1 < K_it) { r1 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[1]); }
      const ushort4 packs = transpose_packs(w2, lane);
      const uint2 pk = as_type<uint2>(packs);
      STEEL_PRAGMA_UNROLL for (short p = 0; p < 2; p++) {
        const vec<T, 2> v0 = as_type<vec<T, 2>>(sh_sb[2 * p]), v1 = as_type<vec<T, 2>>(sh_sb[2 * p + 1]);
        const float s0 = float(v0[0]), b0 = float(v0[1]), s1 = float(v1[0]), b1 = float(v1[1]);
        const uint wp = pk[p];
        const half2 n0 = as_type<half2>((wp & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n1 = as_type<half2>(((wp >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n2 = as_type<half2>(((wp >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 n3 = as_type<half2>(((wp >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        ct_b[p * 8 + 0] = T(s0 * float(n0.x) + b0); ct_b[p * 8 + 1] = T(s0 * float(n1.x) + b0);
        ct_b[p * 8 + 2] = T(s0 * float(n2.x) + b0); ct_b[p * 8 + 3] = T(s0 * float(n3.x) + b0);
        ct_b[p * 8 + 4] = T(s1 * float(n0.y) + b1); ct_b[p * 8 + 5] = T(s1 * float(n1.y) + b1);
        ct_b[p * 8 + 6] = T(s1 * float(n2.y) + b1); ct_b[p * 8 + 7] = T(s1 * float(n3.y) + b1);
      }
      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
      op.run(ct_a, ct_b, c0);
      if (two_frags) {
        const vec<T, 4> a10 = *(const threadgroup vec<T, 4>*)(xs_cur + (16 + int(sc.y)) * kLDX + kc);
        const vec<T, 4> a11 = *(const threadgroup vec<T, 4>*)(xs_cur + (24 + int(sc.y)) * kLDX + kc);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
        op.run(ct_a, ct_b, c1);
      }
    }
    if (kb + 1 < K_it) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (EPI) {
    device T* yb = y + size_t(row_start) * size_t(N_C / 2) + col_block * 64 + 16 * sgid;
    st_epi16(c0, yb, N_C / 2, sc, 0, rows); if (two_frags) st_epi16(c1, yb, N_C / 2, sc, 16, rows);
  } else {
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * 128 + kSN * sgid;
    st_lin16(c0, yb, N_C, sc, 0, rows); if (two_frags) st_lin16(c1, yb, N_C, sc, 16, rows);
  }
}
}

"""#

	/// `BN=256` (`8` SGs/TG, 1 coalesced `uint4` x-load/thread, `9,216 B` TGP, `2 TGs/core`)
	/// with compile-time `kF=1` vs `kF=2` specialization (`104 GPR, 0 B spill` on `g17s`).
	private static let bn256Header = #"""
namespace qwen4_ahead {
template <typename T, bool EPI, int N_C, int K_C, short kF, bool PANEL = false, bool BYTES = false, bool SB20 = false>
METAL_FUNC void bn256_tgpx_loop(
    const device T* x_ld, bool ld_act, threadgroup T* Xs,
    const device uint32_t* wsrc, const device T* sc_src, const device T* bi_src,
    device T* y, int row_start, int rows, int col_block, uint sgid, uint lane, uint tid, short2 sc,
    const device uint* meta = nullptr) {
  constexpr int K_it = K_C / kBK, kLDX = 72, kS = 32 * kLDX;
  const int ld_r = int(tid >> 3), ld_c = int(tid & 7u) * 8;
  const uint lut = SB20 ? meta[lane] : 0u;
  uint4 r0, r1;
  uint sb;
  if constexpr (PANEL) {
    sb = SB20 ? ((lane < 20u) ? wsrc[lane] : 0u) : wsrc[lane];
    r0 = uint4(*(const device uint4*)(wsrc + (SB20 ? 20 : 32) + 4 * lane));
    r1 = uint4(*(const device uint4*)(wsrc + (SB20 ? 148 : 160) + 4 * lane));
  } else {
    const device packed_uint4* wp0 = (const device packed_uint4*)wsrc;
    r0 = uint4(wp0[0]); r1 = uint4(wp0[1]);
    sb = as_type<uint>(vec<T, 2>(sc_src[0], bi_src[0]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr auto desc_m = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc_m, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
  auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) { c0[e] = 0.0f; if constexpr (kF > 1) c1[e] = 0.0f; }
  STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
    const uint cur_sb = SB20 ? decode_sb20_lane(sb, lane, lut, meta) : sb;
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) sh_sb[rr] = simd_shuffle(cur_sb, ushort((lane & ~9u) | uint((rr & 1) + (rr >> 1) * 8)));
    const threadgroup T* xs_cur = Xs + (kb & 1) * kS;
    if (kb + 1 < K_it && ld_act) {
      *(threadgroup uint4*)(Xs + ((kb + 1) & 1) * kS + ld_r * kLDX + ld_c) = *(const device uint4*)(x_ld + (kb + 1) * kBK);
    }
    STEEL_PRAGMA_NO_UNROLL for (short s4 = 0; s4 < 4; s4++) {
      const int kc = int(s4) * 16 + int(sc.x);
      const vec<T, 4> a00 = *(const threadgroup vec<T, 4>*)(xs_cur + int(sc.y) * kLDX + kc);
      const vec<T, 4> a01 = *(const threadgroup vec<T, 4>*)(xs_cur + (int(sc.y) + 8) * kLDX + kc);
      const uint4 w4 = (s4 < 2) ? r0 : r1;
      const uint2 w2 = (s4 & 1) ? uint2(w4.z, w4.w) : uint2(w4.x, w4.y);
      if (s4 == 1 && kb + 1 < K_it) {
        if constexpr (PANEL) {
          const device uint* p = wsrc + (kb + 1) * (SB20 ? 276 : 288);
          sb = SB20 ? ((lane < 20u) ? p[lane] : 0u) : p[lane];
          r0 = uint4(*(const device uint4*)(p + (SB20 ? 20 : 32) + 4 * lane));
        } else {
          const device packed_uint4* p = (const device packed_uint4*)(wsrc + (kb + 1) * 8);
          r0 = uint4(p[0]); sb = as_type<uint>(vec<T, 2>(sc_src[kb + 1], bi_src[kb + 1]));
        }
      } else if (s4 == 3 && kb + 1 < K_it) {
        if constexpr (PANEL) r1 = uint4(*(const device uint4*)(wsrc + (kb + 1) * (SB20 ? 276 : 288) + (SB20 ? 148 : 160) + 4 * lane));
        else r1 = uint4(((const device packed_uint4*)(wsrc + (kb + 1) * 8))[1]);
      }
      const ushort4 packs = PANEL ? as_type<ushort4>(w2) : transpose_packs(w2, lane);
      if constexpr (BYTES) {
        STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) {
          const vec<T, 2> v = as_type<vec<T, 2>>(sh_sb[rr]); const float srf = float(v[0]), brf = float(v[1]);
          const uint code = (w4[rr] >> (4 * (s4 & 1))) & 0x0f0f0f0fu;
          const half2 ev = as_type<half2>((code & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          const half2 od = as_type<half2>(((code >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
          const int bo = (rr / 2) * 8 + (rr & 1) * 4;
          ct_b[bo + 0] = T(srf * float(ev.x) + brf); ct_b[bo + 1] = T(srf * float(od.x) + brf);
          ct_b[bo + 2] = T(srf * float(ev.y) + brf); ct_b[bo + 3] = T(srf * float(od.y) + brf);
        }
      } else {
        const uint2 pk = as_type<uint2>(packs);
        STEEL_PRAGMA_UNROLL for (short p = 0; p < 2; p++) {
          const vec<T, 2> v0 = as_type<vec<T, 2>>(sh_sb[2 * p]), v1 = as_type<vec<T, 2>>(sh_sb[2 * p + 1]);
          const float s0 = float(v0[0]), b0 = float(v0[1]), s1 = float(v1[0]), b1 = float(v1[1]);
          const uint wp = pk[p];
          const half2 n0 = as_type<half2>((wp & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          const half2 n1 = as_type<half2>(((wp >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          const half2 n2 = as_type<half2>(((wp >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          const half2 n3 = as_type<half2>(((wp >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          ct_b[p * 8 + 0] = T(s0 * float(n0.x) + b0); ct_b[p * 8 + 1] = T(s0 * float(n1.x) + b0);
          ct_b[p * 8 + 2] = T(s0 * float(n2.x) + b0); ct_b[p * 8 + 3] = T(s0 * float(n3.x) + b0);
          ct_b[p * 8 + 4] = T(s1 * float(n0.y) + b1); ct_b[p * 8 + 5] = T(s1 * float(n1.y) + b1);
          ct_b[p * 8 + 6] = T(s1 * float(n2.y) + b1); ct_b[p * 8 + 7] = T(s1 * float(n3.y) + b1);
        }
      }
      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a00[c]; ct_a[4 + c] = a01[c]; }
      op.run(ct_a, ct_b, c0);
      if constexpr (kF > 1) {
        const vec<T, 4> a10 = *(const threadgroup vec<T, 4>*)(xs_cur + (16 + int(sc.y)) * kLDX + kc);
        const vec<T, 4> a11 = *(const threadgroup vec<T, 4>*)(xs_cur + (24 + int(sc.y)) * kLDX + kc);
        STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a10[c]; ct_a[4 + c] = a11[c]; }
        op.run(ct_a, ct_b, c1);
      }
    }
    if (kb + 1 < K_it) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (EPI) {
    device T* yb = y + size_t(row_start) * size_t(N_C / 2) + col_block * 128 + 16 * sgid;
    st_epi16(c0, yb, N_C / 2, sc, 0, rows); if constexpr (kF > 1) st_epi16(c1, yb, N_C / 2, sc, 16, rows);
  } else {
    device T* yb = y + size_t(row_start) * size_t(N_C) + col_block * 256 + kSN * sgid;
    st_lin16(c0, yb, N_C, sc, 0, rows); if constexpr (kF > 1) st_lin16(c1, yb, N_C, sc, 16, rows);
  }
}

template <typename T, bool ROW_MAP, bool EPI, int N_C, int K_C, int GX, bool PANEL = false, bool BYTES = false, bool SB20 = false>
METAL_FUNC void run_bn256_tgpx(
    const device T* x, const device uint32_t* w, const device T* scales,
    const device T* biases, const device uint32_t* tiles, const uint32_t tc,
    const device uint32_t* row_map, device T* y, threadgroup T* Xs, uint3 tg, uint sgid, uint lane,
    const device uint* meta = nullptr) {
  constexpr int col_blocks = N_C / 256, kLDX = 72;
  const int tile = int(tg.y / uint(col_blocks)) * GX + int(tg.x);
  if (tile >= int(tc)) return;
  const int col_block = int(tg.y % uint(col_blocks));
  const uint4 desc = *((const device uint4*)tiles + tile);
  const int row_start = int(desc.x), rows = min(int(kSM), int(desc.z));
  if (rows <= 0) return;
  const uint tid = sgid * 32u + lane;
  const int ld_r = int(tid >> 3), ld_c = int(tid & 7u) * 8;
  const bool two_frags = rows > 16, ld_act = two_frags || ld_r < 16;
  const int sr = row_start + min(ld_r, rows - 1);
  const device T* x_ld = x + size_t(ROW_MAP ? row_map[sr] : uint(sr)) * size_t(K_C) + ld_c;
  if (ld_act) *(threadgroup uint4*)(Xs + ld_r * kLDX + ld_c) = *(const device uint4*)x_ld;
  const short2 sc = BaseNAXFrag::get_coord();
  const device uint32_t* wsrc;
  const device T* sc_src = nullptr, *bi_src = nullptr;
  if constexpr (PANEL) {
    const uint group = (desc.y * uint(N_C) + uint(col_block * 256) + sgid * 32u) / 32u;
    wsrc = w + size_t(group) * size_t(K_C / kGS) * (SB20 ? 276u : 288u);
  } else {
    const int row = int(sgid * 32 + uint(sc.y + 2 * sc.x));
    const int r = EPI ? ((row / 16) & 1) * (N_C / 2) + col_block * 128 + ((row / 16) >> 1) * 16 + (row & 15) : col_block * 256 + row;
    const size_t wr = size_t(desc.y) * size_t(N_C) + size_t(r);
    wsrc = w + wr * size_t(K_C / 8);
    sc_src = scales + wr * size_t(K_C / kGS);
    bi_src = biases + wr * size_t(K_C / kGS);
  }
  if (two_frags) bn256_tgpx_loop<T, EPI, N_C, K_C, 2, PANEL, BYTES, SB20>(x_ld, ld_act, Xs, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, tid, sc, meta);
  else bn256_tgpx_loop<T, EPI, N_C, K_C, 1, PANEL, BYTES, SB20>(x_ld, ld_act, Xs, wsrc, sc_src, bi_src, y, row_start, rows, col_block, sgid, lane, tid, sc, meta);
}
}

"""#
}

// Lossless 1,152 B coalesced prompt panels (32 rows x 64 K per SG, pre-transposed).
// Shared by BN=64 (`b3674e6f`) and BN=256 (`tgpx`, 4x fewer x reads).
// Kill/override: `DARKBLOOM_QWEN4_PFMOE_PANELS=0|race|force|bn256`.
extension Qwen4ExpPrefillMoEAhead {
	private static let packKernel = MLXFast.metalKernel(
		name: "qwen4_pack_prompt_panels",
		inputNames: ["w", "scales", "biases"], outputNames: ["panels"],
		source: """
const uint lane = thread_index_in_simdgroup;
const uint g = threadgroup_position_in_grid.y;
const uint e = threadgroup_position_in_grid.z;
const uint stripe = g / (K_C / 64);
const short2 sc = mlx::steel::BaseNAXFrag::get_coord();
qwen4_ahead::AheadLoader<T, EPI, N_C, K_C, 64> loader(
    w, scales, biases, e, stripe / 2, (stripe & 1) * 32 + uint(sc.y + 2 * sc.x), lane);
qwen4_ahead::WeightSlot<T> slot;
loader.fetch(slot, g % (K_C / 64));
device uint* dst = panels + (e * (N_C / 32) * (K_C / 64) + g) * 288u;
dst[lane] = slot.sb;
_Pragma("clang loop unroll(full)")
for (int h = 0; h < 2; ++h) {
    const uint4 v = h == 0 ? slot.r0 : slot.r1;
    const ushort4 lo = qwen4_ahead::transpose_packs(v.xy, lane);
    const ushort4 hi = qwen4_ahead::transpose_packs(v.zw, lane);
    uint4 out = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
    if constexpr (BYTES) {
        out = uint4(0);
        for (uint j = 0; j < 4; ++j) {
            out |= (((uint4(lo) >> (4u * j)) & 15u)
                 | (((uint4(hi) >> (4u * j)) & 15u) << 4u)) << (8u * j);
        }
    }
    *(device packed_uint4*)(dst + 32 + h * 128 + lane * 4) = packed_uint4(out);
}
""",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
		ensureRowContiguous: true, mathMode: .safe)

	private static let checkKernel = MLXFast.metalKernel(
		name: "qwen4_check_prompt_panels",
		inputNames: ["w", "scales", "biases", "panels"], outputNames: ["bad"],
		source: """
const uint l = thread_index_in_simdgroup;
const uint g = threadgroup_position_in_grid.y;
const uint e = threadgroup_position_in_grid.z;
const uint stripe = g / (K_C / 64);
const uint kb = g % (K_C / 64);
const uint index = e * (N_C / 32) * (K_C / 64) + g;
const device uint* p = panels + index * 288u;
const uint col = (l & 1u) + ((l >> 2) & 2u);
const uint base = e * N_C + stripe * (EPI ? 16u : 32u)
                  + ((l >> 1) & 3u) + ((l >> 2) & 4u);
bool mismatch = false;
for (uint r = 0; r < 4; ++r) {
    const uint row = base + (r & 1u) * 8u + (r >> 1) * (EPI ? N_C / 2 : 16);
    const uint group = row * (K_C / 64) + kb;
    const uint owner = (l & ~9u) + (r & 1u) + (r >> 1) * 8u;
    if (col == 0) {
        const uint sb = uint(as_type<ushort>(scales[group]))
                      | (uint(as_type<ushort>(biases[group])) << 16);
        mismatch |= p[owner] != sb;
    }
    for (uint i = 0; i < 4; ++i) {
        const uint word = w[group * 8u + 2u * i + col / 2u];
        const uint start = 32u + (i / 2u) * 128u + 4u * l;
        const ushort want = ushort(word >> (16u * (col & 1u)));
        if (BYTES) {
            const uint got = p[start + r] >> (4u * (i & 1u));
            for (uint j = 0; j < 4; ++j) {
                mismatch |= ((got >> (8u * j)) & 15u) != ((uint(want) >> (4u * j)) & 15u);
            }
        } else {
            const uint got = p[start + 2u * (i & 1u) + r / 2u];
            mismatch |= want != ushort(got >> (16u * (r & 1u)));
        }
    }
}
const uint any_bad = uint(simd_any(mismatch));
if (l == 0u) bad[index] = any_bad;
""", ensureRowContiguous: true)

	private static let sb20FindHeader = """
inline bool panel_sb20i_find(uint sv, uint cv, const threadgroup uint* tl, thread uint& p, thread uint& nb) {
  if (((sv ^ cv) & 0x8000u) == 0u) return false;
  const uint t = ((cv & 0x7F80u) << 16u) | (sv & 0x7F80u);
  for (uint s = 0u; s < 31u; ++s) if ((s & 15u) != 15u && tl[s] == t) {
    p = ((s >> 4u) << 15u) | (((sv >> 15u) & 1u) << 14u) | ((cv & 0x7Fu) << 7u) | (sv & 0x7Fu); nb = s & 15u; return true;
  }
  return false;
}
"""

	private static let flagSB20Kernel = MLXFast.metalKernel(
		name: "qwen4_flag_prompt_panels_sb20",
		inputNames: ["w", "scales", "biases", "lut"], outputNames: ["cnt"],
		source: """
threadgroup uint tl[32];
const uint lane = thread_index_in_simdgroup, g = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z;
tl[lane] = lut[lane]; simdgroup_barrier(mem_flags::mem_threadgroup);
const uint stripe = g / (K_C / 64);
const short2 sc = mlx::steel::BaseNAXFrag::get_coord();
qwen4_ahead::AheadLoader<T, EPI, N_C, K_C, 64> loader(
    w, scales, biases, e, stripe / 2, (stripe & 1) * 32 + uint(sc.y + 2 * sc.x), lane);
const uint kb = g % (K_C / 64);
const uint sv = uint(as_type<ushort>(loader.scales[kb])), cv = uint(as_type<ushort>(loader.biases[kb]));
uint p = 0u, nb = 0u;
const uint miss = panel_sb20i_find(sv, cv, tl, p, nb) ? 0u : 1u;
const uint sum = simd_sum(miss);
if (lane == 0u) cnt[e * (N_C / 32) * (K_C / 64) + g] = int(sum);
""",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n" + sb20FindHeader,
		ensureRowContiguous: true, mathMode: .safe)

	private static let packSB20Kernel = MLXFast.metalKernel(
		name: "qwen4_pack_prompt_panels_sb20",
		inputNames: ["w", "scales", "biases", "lut", "eb"], outputNames: ["panels", "meta"],
		source: """
threadgroup uint tl[32], tp[32], tnb[32];
const uint lane = thread_index_in_simdgroup, g = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z;
tl[lane] = lut[lane]; simdgroup_barrier(mem_flags::mem_threadgroup);
if (e == 0u && g == 0u) meta[lane] = tl[lane];
const uint stripe = g / (K_C / 64), index = e * (N_C / 32) * (K_C / 64) + g;
const short2 sc = mlx::steel::BaseNAXFrag::get_coord();
qwen4_ahead::AheadLoader<T, EPI, N_C, K_C, 64> loader(
    w, scales, biases, e, stripe / 2, (stripe & 1) * 32 + uint(sc.y + 2 * sc.x), lane);
qwen4_ahead::WeightSlot<T> slot;
loader.fetch(slot, g % (K_C / 64));
const uint sv = slot.sb & 0xFFFFu, cv = slot.sb >> 16u;
uint p = 0u, nb = 0u;
const bool ok = panel_sb20i_find(sv, cv, tl, p, nb);
const uint miss = ok ? 0u : 1u, ep = eb[index] + simd_prefix_exclusive_sum(miss);
if (!ok) { meta[32u + ep] = (sv << 16u) | cv; p = ep; nb = 15u; }
tp[lane] = p; tnb[lane] = nb;
simdgroup_barrier(mem_flags::mem_threadgroup);
device uint* dst = panels + index * 276u;
if (lane < 20u) {
    const uint pkt = lane / 5u, off = lane % 5u;
    if (off < 4u) {
        dst[lane] = (tp[pkt * 8u + off * 2u] & 0xFFFFu) | (tp[pkt * 8u + off * 2u + 1u] << 16u);
    } else {
        uint nw = 0u;
        for (uint j = 0u; j < 8u; ++j) nw |= (tnb[pkt * 8u + j] & 15u) << (4u * j);
        dst[lane] = nw;
    }
}
_Pragma("clang loop unroll(full)")
for (int h = 0; h < 2; ++h) {
    const uint4 v = h == 0 ? slot.r0 : slot.r1;
    const ushort4 lo = qwen4_ahead::transpose_packs(v.xy, lane);
    const ushort4 hi = qwen4_ahead::transpose_packs(v.zw, lane);
    uint4 out = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
    if constexpr (BYTES) {
        out = uint4(0);
        for (uint j = 0; j < 4; ++j) {
            out |= (((uint4(lo) >> (4u * j)) & 15u)
                 | (((uint4(hi) >> (4u * j)) & 15u) << 4u)) << (8u * j);
        }
    }
    *(device uint4*)(dst + 20 + h * 128 + lane * 4) = out;
}
""",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n" + sb20FindHeader,
		ensureRowContiguous: true, mathMode: .safe)

	private static let checkSB20Kernel = MLXFast.metalKernel(
		name: "qwen4_check_prompt_panels_sb20",
		inputNames: ["w", "scales", "biases", "panels", "meta"], outputNames: ["bad"],
		source: """
const uint l = thread_index_in_simdgroup, g = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z;
const uint stripe = g / (K_C / 64), kb = g % (K_C / 64), index = e * (N_C / 32) * (K_C / 64) + g;
const device uint* p = panels + index * 276u;
const uint lut = meta[l];
const uint sb_dec = qwen4_ahead::decode_sb20_lane((l < 20u) ? p[l] : 0u, l, lut, meta);
const uint col = (l & 1u) + ((l >> 2) & 2u);
const uint base = e * N_C + stripe * (EPI ? 16u : 32u) + ((l >> 1) & 3u) + ((l >> 2) & 4u);
bool mismatch = false;
for (uint r = 0; r < 4; ++r) {
    const uint row = base + (r & 1u) * 8u + (r >> 1) * (EPI ? N_C / 2 : 16);
    const uint group = row * (K_C / 64) + kb;
    const uint owner = (l & ~9u) + (r & 1u) + (r >> 1) * 8u;
    const uint got_sb = simd_shuffle(sb_dec, ushort(owner));
    if (col == 0) {
        const uint sb = uint(as_type<ushort>(scales[group])) | (uint(as_type<ushort>(biases[group])) << 16);
        mismatch |= got_sb != sb;
    }
    for (uint i = 0; i < 4; ++i) {
        const uint word = w[group * 8u + 2u * i + col / 2u];
        const uint start = 20u + (i / 2u) * 128u + 4u * l;
        const ushort want = ushort(word >> (16u * (col & 1u)));
        if (BYTES) {
            const uint got = p[start + r] >> (4u * (i & 1u));
            for (uint j = 0; j < 4; ++j) mismatch |= ((got >> (8u * j)) & 15u) != ((uint(want) >> (4u * j)) & 15u);
        } else {
            const uint got = p[start + 2u * (i & 1u) + r / 2u];
            mismatch |= want != ushort(got >> (16u * (r & 1u)));
        }
    }
}
const uint any_bad = uint(simd_any(mismatch));
if (l == 0u) bad[index] = any_bad;
""",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
		ensureRowContiguous: true, mathMode: .safe)

	/// `TILES_FIRST`: one line of threadgroups, every tile's first 64 columns, then every tile's next 64. The kernels then see strips of one tile.
	/// `DARKBLOOM_QWEN4_PFMOE_TILE_STRIPS=0`: every tile before the next 64 columns.
	private static let tileStrips = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_TILE_STRIPS")
	private static let panelOrder = """
constexpr bool TILE_STRIPS = \(tileStrips);
uint3 tg = threadgroup_position_in_grid;
if (TILES_FIRST) {
  const uint count = tile_count[0], blocks = uint(N_C) / 64u;
  if (tg.y >= count * blocks) return;
  // Interleave a pair of adjacent output blocks for each tile.
  // The mapping only changes scheduling. Every tile and 64-column
  // block still has one owner with the same grid and K traversal.
  if (TILE_PAIRS && (blocks & 1u) == 0u) {
    const uint pair = tg.y >> 1u;
    const uint band = pair / count;
    const uint tile = pair - band * count;
    tg = uint3(0u, tile * blocks + (band << 1u) + (tg.y & 1u), 0u);
  } else {
    // Strips from `32cabb39` (akki-rock05); TILE_STRIPS 0: the whole list is one strip.
    // Group 288 gate/up tiles or 256 down tiles. Reverse alternate strips
    // of the down projection, including the last partial strip.
    const uint span = TILE_STRIPS ? (EPI ? 288u : 256u) : max(count, 1u);
    const uint base = tg.y / (span * blocks) * span;
    const uint h = min(span, count - base), rem = tg.y - base * blocks;
    const uint col = rem / h, off = rem - col * h;
    const uint tile = base + ((TILE_STRIPS && !EPI && (col & 1u)) ? h - 1u - off : off);
    tg = uint3(0u, tile * blocks + col, 0u);
  }
}
"""

	private static let panelSB20Kernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_panels_sb20_nax",
		inputNames: ["x", "panels", "meta", "tiles", "tile_count", "row_map"], outputNames: ["y"],
		source: """
\(panelOrder)
qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES, true, false, FRACTION>(
    x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
    tg, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, meta);
""",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
		ensureRowContiguous: true, mathMode: .safe)

	/// `panelMergedKernel` with `SB20` lossless 20-bit scale/bias compression (-4.17% = -755 MB DRAM across 40L) + `FRACTION` + `TILES_FIRST`.
	private static let panelMergedSB20Kernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_panels_merged_sb20_nax",
		inputNames: ["x", "panels", "meta", "tiles", "tile_count", "row_map"], outputNames: ["y"],
		source: """
\(panelOrder)
qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES, true, true, FRACTION>(
    x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
    tg, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, meta);
""",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
		ensureRowContiguous: true, mathMode: .safe)

	private static let panel256SB20Kernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_panels_bn256_sb20_nax",
		inputNames: ["x", "panels", "meta", "tiles", "tile_count", "row_map"], outputNames: ["y"],
		source: """
threadgroup T Xs[2 * 32 * 72];
qwen4_ahead::run_bn256_tgpx<T, ROW_MAP, EPI, N_C, K_C, GX, true, BYTES, true>(
    x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y, Xs,
    threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, meta);
""",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header + bn256Header,
		ensureRowContiguous: true, mathMode: .safe)

	private static let stripHeader =
		Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PANEL_STRIP")
		? "#define QWEN4_PANEL_STRIP 1\n" : ""

	/// Gate/up's fraction form reads the second and fourth code of a 16-bit word where they lie, with a sixteenth of the scale: two shifts fewer for
	/// eight weights, same products and order. The sixteenth is exact for every BF16 scale: with the 2^24 in it, it stays above 2^-114.
	/// From `9205c16e-1ec7-4b6f-a90b-f0d4d4ef6936` (Meganpark980320). Every layer is compared with the whole-number form while the model loads.
	/// `DARKBLOOM_QWEN4_PFMOE_CODES_IN_PLACE=0`: every code shifted down.
	private static let codesInPlace = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_CODES_IN_PLACE")
	private static let codesHeader: String = codesInPlace ? "#define QWEN4_CODES_IN_PLACE 1\n" : ""

	private static let panelKernel = plainPanel(own: false)
	private static let keptPanelKernel = plainPanel(own: true)
	/// `own`: the products go into an array the launch is given.
	private static func plainPanel(own: Bool) -> MLXFast.MLXFastKernel {
		let given: [String] = own ? ["y"] : []
		let inputs: [String] = ["x", "panels", "tiles", "tile_count", "row_map"] + given
		let results: [String] = own ? ["mark"] : ["y"]
		let name: String = own ? "qwen4_pfmoe_panels_nax_kept" : "qwen4_pfmoe_panels_nax"
		let source: String = """
\(panelOrder)
qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES, false, false, FRACTION, ONE_ROW>(
    x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
    tg, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""
		let hdr: String = MiMoV26NAXMetalSources.mlxHeader + "\n" + stripHeader + codesHeader + header
		return MLXFast.metalKernel(
			name: name, inputNames: inputs, outputNames: results,
			source: source, header: hdr,
			ensureRowContiguous: true, mutableInputs: given, mathMode: .safe)
	}

	// Scale and bias in 20 bits (`Qwen4ExpPanelPairs`): a SIMD group unpacks the pairs of its 32 outputs once, in front of its loop, and never reads the
	// panel's own 32-bit pairs. Same weights, same products, same order. nil when the text above has moved: the launch is then not offered.
	private static let pairsHeader: String? = {
		let changes: [(from: String, to: String, times: Int)] = [
		(#"""
template <typename T, bool EPI, int N_C, int K_C, int BN, bool PANEL = false, bool SB20 = false>
struct AheadLoader {

"""#,
#"""

METAL_FUNC bool pairs_fit(const device uint* keys, uint e) { return ((keys[32u + (e >> 5u)] >> (e & 31u)) & 1u) == 0u; }
// eight pairs: four low words, one high word -> scale | bias << 16
METAL_FUNC void pairs_of(uint4 low, uint high, const device uint* keys, thread uint4* mine) {
  STEEL_PRAGMA_UNROLL for (uint g = 0; g < 2; ++g) {
    const uint4 f = uint4(as_type<ushort4>(g == 0u ? low.xy : low.zw)), t = (uint4(high >> (16u * g)) >> uint4(0u, 4u, 8u, 12u)) & 15u;
    const uint4 key = (f >> 14u) | ((t & 7u) << 2u), sign = (t >> 3u) << 15u;
    uint4 k; STEEL_PRAGMA_UNROLL for (uint j = 0; j < 4; ++j) k[j] = keys[key[j]];
    mine[g] = (k | (f & 127u) | ((f & 0x3f80u) << 9u)) ^ (sign | (sign << 16u));
  }
}
// share[8 kb + m]: the pairs of the outputs m, m + 8, m + 16, m + 24 of this stripe in block kb
template <bool EPI, int N_C, int K_C>
METAL_FUNC void pairs_fill(const device uint* pairs, const device uint* keys, const device uint* w, uint e, uint stripe, uint lane, threadgroup uint4* share) {
  threadgroup uint* out = (threadgroup uint*)share;
  constexpr uint KB = uint(K_C / 64);
  if (pairs_fit(keys, e)) {
    STEEL_PRAGMA_UNROLL for (uint sid = 0; sid < KB / 8u; ++sid) {
      const uint unit = (e * uint(N_C / 32) + stripe) * (KB / 8u) + sid;
      uint4 mine[2]; pairs_of(((const device uint4*)pairs)[unit * 40u + lane], pairs[unit * 160u + 128u + lane], keys, mine);
      if constexpr (EPI) {
        const uint kb = ((lane >> 2u) & 3u) * 8u + 2u * sid + (lane >> 4u), n = (lane & 3u) * 4u, at = (kb * 8u + (n & 7u)) * 4u + (n >> 3u);
        STEEL_PRAGMA_UNROLL for (uint j = 0; j < 4; ++j) { out[at + 4u * j] = mine[0][j]; out[at + 4u * j + 2u] = mine[1][j]; }
      } else {
        const uint at = ((lane >> 2u) * 8u) * 4u + (lane & 3u);
        STEEL_PRAGMA_UNROLL for (uint j = 0; j < 4; ++j) { out[at + 4u * j] = mine[0][j]; out[at + 4u * j + 16u] = mine[1][j]; }
      }
    }
  } else {
    const device uint* panel = w + (e * uint(N_C / 32) + stripe) * KB * 288u + lane;
    const uint at = (((lane >> 1u) & 3u) | ((lane >> 2u) & 4u)) * 4u + (lane & 1u) + ((lane >> 3u) & 1u) * 2u;
    for (uint kb = 0; kb < KB; ++kb) out[kb * 32u + at] = panel[kb * 288u];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}
template <typename T, bool EPI, int N_C, int K_C, int BN, bool PANEL = false, bool SB20 = false>
struct AheadLoader {
  const threadgroup uint4* share;

"""#, 1),
		(#"""
    const device uint* meta = nullptr) {
  constexpr int col_blocks
"""#,
#"""
    const device uint* meta, const device uint* pairs, const device uint* keys, threadgroup uint4* store) {
  constexpr int col_blocks
"""#, 1),
		(#"""
  AheadLoader<T, EPI, N_C, K_C, BN, PANEL, SB20> loader(w, scales, biases, desc.y, col_block, sgid * 32 + uint(sc.y + 2 * sc.x), lane);

"""#,
#"""
  AheadLoader<T, EPI, N_C, K_C, BN, PANEL, SB20> loader(w, scales, biases, desc.y, col_block, sgid * 32 + uint(sc.y + 2 * sc.x), lane);
  threadgroup uint4* share = store + sgid * uint(K_C / 8);
  loader.share = share;
  pairs_fill<EPI, N_C, K_C>(pairs, keys, w, desc.y, uint(col_block) * 2u + sgid, lane, share);

"""#, 1),
		(#"""
dst.sb = SB20 ? ((threadLane < 20u) ? panel[threadLane] : 0u) : panel[threadLane];
"""#,
#"""
dst.sb = 0u;
"""#, 2),
		(#"""
    uint4 sh_sb;
    STEEL_PRAGMA_UNROLL for (short r = 0; r < 4; r++) {
      sh_sb[r] = simd_shuffle(cur_sb, ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8)));
    }

"""#,
#"""
    const uint4 sh_sb = loader.share[uint(kb) * 8u + (((lane >> 1u) & 3u) | ((lane >> 2u) & 4u))];

"""#, 1),
		]
		var text = header
		for change in changes {
			guard text.components(separatedBy: change.from).count == change.times + 1 else { return nil }
			text = text.replacingOccurrences(of: change.from, with: change.to)
		}
		return text
	}()
	private static let pairsKernel: MLXFast.MLXFastKernel? = pairsHeader.map {
		MLXFast.metalKernel(
			name: "qwen4_pfmoe_panels_pairs_nax",
			inputNames: ["x", "panels", "tiles", "tile_count", "row_map", "pairs", "keys"], outputNames: ["y"],
			source: """
threadgroup uint4 store[K_C / 4];
\(panelOrder)
qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES, false, false, FRACTION, ONE_ROW>(
    x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
    tg, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, nullptr, pairs, keys, store);
""",
			header: MiMoV26NAXMetalSources.mlxHeader + "\n" + stripHeader + codesHeader + $0,
			ensureRowContiguous: true, mathMode: .safe)
	}

	/// Read one or two 16-column fragments at a time. At each even step the next two fragments
	/// become current, then their successors are read. The last unused reads stay in the row.
	private static func pairsAheadHeader(_ base: String, two: Bool) -> String? {
		let changes: [(from: String, to: String)] = [
		(#"""
      if constexpr (EARLY && kF > 0) {
        a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k);
        a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
        if constexpr (kF > 1) {
          a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k);
          a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
        }
      }

"""#,
two ? #"""
      if constexpr (EARLY && kF > 0) {
        const int step = (k >> 4) & 1;
        if (step == 0) {
          STEEL_PRAGMA_UNROLL for (short j = 0; j < 2; ++j) {
            STEEL_PRAGMA_UNROLL for (short v = 0; v < (kF > 1 ? 4 : 2); ++v) now[j][v] = xn[j][v];
          }
          STEEL_PRAGMA_UNROLL for (short j = 0; j < 2; ++j) {
            const int kn = min(k + 16 * (2 + j), K_C - 16);
            xn[j][0] = *(const device vec<T, 4>*)(x + x_off[0][0] + kn);
            xn[j][1] = *(const device vec<T, 4>*)(x + x_off[0][1] + kn);
            if constexpr (kF > 1) {
              xn[j][2] = *(const device vec<T, 4>*)(x + x_off[1][0] + kn);
              xn[j][3] = *(const device vec<T, 4>*)(x + x_off[1][1] + kn);
            }
          }
        }
        a00 = now[step][0]; a01 = now[step][1];
        if constexpr (kF > 1) { a10 = now[step][2]; a11 = now[step][3]; }
      }

"""# : #"""
      if constexpr (EARLY && kF > 0) {
        a00 = xn[0]; a01 = xn[1];
        if constexpr (kF > 1) { a10 = xn[2]; a11 = xn[3]; }
        const int kn = min(k + 16, K_C - 16);
        xn[0] = *(const device vec<T, 4>*)(x + x_off[0][0] + kn); xn[1] = *(const device vec<T, 4>*)(x + x_off[0][1] + kn);
        if constexpr (kF > 1) { xn[2] = *(const device vec<T, 4>*)(x + x_off[1][0] + kn); xn[3] = *(const device vec<T, 4>*)(x + x_off[1][1] + kn); }
      }

"""#),
		(#"""
  STEEL_PRAGMA_NO_UNROLL
  for (int kb = 0; kb < K_it; kb++) {

"""#,
two ? #"""
  vec<T, 4> now[2][4], xn[2][4];
  if constexpr (kF > 0) {
    STEEL_PRAGMA_UNROLL for (short j = 0; j < 2; ++j) {
      xn[j][0] = *(const device vec<T, 4>*)(x + x_off[0][0] + 16 * j);
      xn[j][1] = *(const device vec<T, 4>*)(x + x_off[0][1] + 16 * j);
      if constexpr (kF > 1) {
        xn[j][2] = *(const device vec<T, 4>*)(x + x_off[1][0] + 16 * j);
        xn[j][3] = *(const device vec<T, 4>*)(x + x_off[1][1] + 16 * j);
      }
    }
  }
  STEEL_PRAGMA_NO_UNROLL
  for (int kb = 0; kb < K_it; kb++) {

"""# : #"""
  vec<T, 4> xn[4];
  if constexpr (kF > 0) { xn[0] = *(const device vec<T, 4>*)(x + x_off[0][0] + 0); xn[1] = *(const device vec<T, 4>*)(x + x_off[0][1] + 0); }
  if constexpr (kF > 1) { xn[2] = *(const device vec<T, 4>*)(x + x_off[1][0] + 0); xn[3] = *(const device vec<T, 4>*)(x + x_off[1][1] + 0); }
  STEEL_PRAGMA_NO_UNROLL
  for (int kb = 0; kb < K_it; kb++) {

"""#),
		]
		var text = base
		for change in changes {
			guard text.components(separatedBy: change.from).count == 2 else { return nil }
			text = text.replacingOccurrences(of: change.from, with: change.to)
		}
		// Every function in the kernel itself, as timed: a real call could leave a read ahead without its wait.
		return text.replacingOccurrences(of: "METAL_FUNC ", with: "[[clang::always_inline]] inline ")
			.replacingOccurrences(of: "template <typename T> T operator()", with: "template <typename T> [[clang::always_inline]] T operator()")
	}
	// From 0bb7ee1c (Meganpark980320).
	// The down projection with the pairs in 20 bits and its rows held two steps of 16 columns ahead: a step takes its rows and reads those of the
	// second step after it into their place. Same reads, same products, same order.
	private static let pairsHeldHeader: String? = pairsHeader.flatMap { base in
		let changes: [(from: String, to: String)] = [
		(#"""
      if constexpr (EARLY && kF > 0) {
        a00 = *(const device vec<T, 4>*)(x + x_off[0][0] + k);
        a01 = *(const device vec<T, 4>*)(x + x_off[0][1] + k);
        if constexpr (kF > 1) {
          a10 = *(const device vec<T, 4>*)(x + x_off[1][0] + k);
          a11 = *(const device vec<T, 4>*)(x + x_off[1][1] + k);
        }
      }

"""#,
#"""
      static_assert(EARLY && kF <= 2, "rows held ahead");
      if constexpr (kF > 0) { a00 = held[sub][0]; a01 = held[sub][1]; }
      if constexpr (kF > 1) { a10 = held[sub][2]; a11 = held[sub][3]; }
      {
        const int kn = min(k + 32, K_C - 16);
        STEEL_PRAGMA_UNROLL for (short i = 0; i < 2 * kF; i++) held[sub][i] = *(const device vec<T, 4>*)(x + x_off[i / 2][i & 1] + kn);
      }

"""#),
		(#"""
  WeightSlot<T> q[AHEAD];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < AHEAD; i++) {
    if (i < K_it) loader.fetch(q[i], i);
  }

  STEEL_PRAGMA_NO_UNROLL

"""#,
#"""
  vec<T, 4> held[2][4];
  STEEL_PRAGMA_UNROLL for (short s = 0; s < 2; s++) {
    STEEL_PRAGMA_UNROLL for (short i = 0; i < 2 * kF; i++) held[s][i] = *(const device vec<T, 4>*)(x + x_off[i / 2][i & 1] + 16 * s);
  }
  WeightSlot<T> q[AHEAD];
  STEEL_PRAGMA_UNROLL for (short i = 0; i < AHEAD; i++) {
    if (i < K_it) loader.fetch(q[i], i);
  }

  STEEL_PRAGMA_NO_UNROLL

"""#),
		]
		var text = base
		for change in changes {
			guard text.components(separatedBy: change.from).count == 2 else { return nil }
			text = text.replacingOccurrences(of: change.from, with: change.to)
		}
		return text
	}
	private static let pairsHeldKernel: MLXFast.MLXFastKernel? = makePairsHeld(own: false)
	private static let pairsHeldKeptKernel: MLXFast.MLXFastKernel? = makePairsHeld(own: true)
	private static func makePairsHeld(own: Bool) -> MLXFast.MLXFastKernel? {
		guard let text = pairsHeldHeader else { return nil }
		let given: [String] = own ? ["y"] : []
		let inputs: [String] = ["x", "panels", "tiles", "tile_count", "row_map", "pairs", "keys"] + given
		let results: [String] = own ? ["mark"] : ["y"]
		let name: String = own ? "qwen4_pfmoe_panels_pairs_held_nax_kept" : "qwen4_pfmoe_panels_pairs_held_nax"
		let source: String = """
threadgroup uint4 store[K_C / 4];
\(panelOrder)
qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES, false, false, FRACTION, ONE_ROW>(
    x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
    tg, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, nullptr, pairs, keys, store);
"""
		let hdr: String = MiMoV26NAXMetalSources.mlxHeader + "\n" + stripHeader + codesHeader + text
		return MLXFast.metalKernel(
			name: name, inputNames: inputs, outputNames: results,
			source: source, header: hdr,
			ensureRowContiguous: true, mutableInputs: given, mathMode: .safe)
	}

	private static let pairsAheadKernel = aheadRows(two: false, own: false)
	private static let pairs32Kernel = aheadRows(two: true, own: false)
	private static let pairsAheadKeptKernel = aheadRows(two: false, own: true)
	private static let pairs32KeptKernel = aheadRows(two: true, own: true)

	private static func aheadRows(two: Bool, own: Bool = false) -> MLXFast.MLXFastKernel? {
		guard let pairsHeader, let text = pairsAheadHeader(pairsHeader, two: two) else { return nil }
		let given: [String] = own ? ["y"] : []
		let inputs: [String] = ["x", "panels", "tiles", "tile_count", "row_map", "pairs", "keys"] + given
		let results: [String] = own ? ["mark"] : ["y"]
		let name: String = (two ? "qwen4_pfmoe_panels_pairs_rows32_nax" : "qwen4_pfmoe_panels_pairs_ahead_nax") + (own ? "_kept" : "")
		let source: String = """
threadgroup uint4 store[2 * 32 * 8];
\(panelOrder)
qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES, false, false, FRACTION, ONE_ROW>(
    x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
    tg, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, nullptr, pairs, keys, store);
"""
		let hdr: String = MiMoV26NAXMetalSources.mlxHeader + "\n" + stripHeader + codesHeader + text
		return MLXFast.metalKernel(
			name: name, inputNames: inputs, outputNames: results,
			source: source, header: hdr,
			ensureRowContiguous: true, mutableInputs: given, mathMode: .safe)
	}

	// Unroll two 64-column blocks together and issue a load in
	// both halves. Clamp the last (unused) prefetch within its panel.
	private static let pairedKHeader = header.replacingOccurrences(
		of: "STEEL_PRAGMA_NO_UNROLL\n  for (int kb =",
		with: "_Pragma(\"clang loop unroll_count(2)\")\n  for (int kb ="
	).replacingOccurrences(
		of: "if (kb + AHEAD < K_it) loader.fetch(q[AHEAD - 1], kb + AHEAD);",
		with: "loader.fetch(q[AHEAD - 1], min(kb + AHEAD, K_it - 1));")
	private static let pairedKEnabled = Qwen4ExpPrefillMoE.flag(
		"DARKBLOOM_QWEN4_PFMOE_PAIRED_K")

	private static let pairedKKernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_panels_paired_k",
		inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
		source: """
\(panelOrder)
qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES, false, false, FRACTION>(
    x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
    tg, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
""",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + pairedKHeader,
		ensureRowContiguous: true, mathMode: .safe)

	/// `panelKernel` with an expert's tiles taken two at a time: up to 64 rows
	/// for one walk over its weights. Same products, same K order, same bits.
	private static let panelMergedKernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_panels_merged_nax",
		inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
		source: """
\(panelOrder)
qwen4_ahead::run_tile<T, ROW_MAP, EPI, N_C, K_C, 64, AHEAD, true, GX, true, BYTES, false, true, FRACTION>(
    x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y,
    tg, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
""",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header,
		ensureRowContiguous: true, mathMode: .safe)

	private static let panel256Kernel = MLXFast.metalKernel(
		name: "qwen4_pfmoe_panels_bn256_nax",
		inputNames: ["x", "panels", "tiles", "tile_count", "row_map"], outputNames: ["y"],
		source: """
threadgroup T Xs[2 * 32 * 72];
qwen4_ahead::run_bn256_tgpx<T, ROW_MAP, EPI, N_C, K_C, GX, true, BYTES>(
    x, panels, nullptr, nullptr, tiles, tile_count[0], row_map, y, Xs,
    threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
""",
		header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + bn128Header + bn256Header,
		ensureRowContiguous: true, mathMode: .safe)

	typealias Bank = Qwen4ExpSparseMoePrefill.Bank

	struct Panel {
		let bank: Bank
		let data: MLXArray
		let meta: MLXArray?
		let gateUp: Bool
		let ahead: Int
		let bytePairs: Bool
		let bn256: Bool
		let gx: Int
		var pairedK = false
		var merged = false
		var fractional = false
		var tilesFirst = false  // one line instead of strips of `gx` tiles
		var tilePairs = false
		var oneRow = false  // an expert's last row, when it is alone in its 16-row step, on the normal cores
		var pairs: Qwen4ExpPanelPairs.Made?  // scale and bias in 20 bits, read once a SIMD group
		var rowsHeld = false
		var aheadColumns = 0  // with `pairs`, 16 or 32 columns read ahead

		var sb20: Bool { meta != nil }
		var label: String {
			let s = sb20 ? "-s20" : (pairedK ? "-k2" : "")
			let rows = rowsHeld ? "-xh" : aheadColumns == 32 ? "-xa32" : aheadColumns == 16 ? "-xa" : ""
			return bn256
				? "bn256-gx\(gx)-b\(bytePairs ? 1 : 0)\(s)"
				: "bn64-gx\(gx)-a\(ahead)-b\(bytePairs ? 1 : 0)\(s)\(merged ? "-m64" : "")\(fractional ? "-frac" : "")\(tilePairs ? "-tf2" : (tilesFirst ? "-tf" : ""))\(oneRow ? "-one" : "")\(pairs != nil ? "-p20" : "")\(rows)"
		}

		func project(_ x: MLXArray, _ sorted: Qwen4ExpPrefillMoE.Sorted, _ rowMap: MLXArray?)
			-> MLXArray
		{
			let n = bank.weight.dim(1), k = bank.weight.dim(2) * 8
			let outShape = [[sorted.ids.size, 1, gateUp ? n / 2 : n]]
			let inputs = meta.map {
				[x.reshaped([-1, k]), data, $0, sorted.tiles, sorted.tileCount, rowMap ?? sorted.ids]
			} ?? [x.reshaped([-1, k]), data, sorted.tiles, sorted.tileCount, rowMap ?? sorted.ids]
			if bn256 {
				let groups = (sorted.maxTiles + gx - 1) / gx * (n / 256)
				return (sb20 ? panel256SB20Kernel : panel256Kernel)(
					inputs,
					template: [
						("T", DType.bfloat16), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
						("N_C", n), ("K_C", k), ("GX", gx), ("BYTES", bytePairs),
					],
					grid: (gx * 32, groups * 8, 1), threadGroup: (32, 8, 1),
					outputShapes: outShape, outputDTypes: [.bfloat16])[0]
			}
			let gx = tilesFirst ? 1 : self.gx
			let selected = rowsHeld ? pairsHeldKernel : (aheadColumns == 32 ? pairs32Kernel : aheadColumns == 16 ? pairsAheadKernel : pairsKernel)
			let selectedKept = rowsHeld ? pairsHeldKeptKernel : (aheadColumns == 32 ? pairs32KeptKernel : aheadColumns == 16 ? pairsAheadKeptKernel : nil)
			let small = pairs != nil && !sb20 && !merged && !pairedK ? selected : nil
			let smallKept = pairs != nil && !sb20 && !merged && !pairedK ? selectedKept : nil
			let groups = (sorted.maxTiles + gx - 1) / gx * (n / 64)
			let template: [(String, any KernelTemplateArg)] = [
				("T", DType.bfloat16), ("ROW_MAP", rowMap != nil), ("EPI", gateUp),
				("N_C", n), ("K_C", k), ("AHEAD", ahead), ("GX", gx), ("BYTES", bytePairs),
				("FRACTION", fractional), ("TILES_FIRST", tilesFirst), ("TILE_PAIRS", tilePairs), ("ONE_ROW", oneRow),
			]
			// A prompt's first layer writes into arrays of ours, if a set is open (`Qwen4ExpKeptPrompt`).
			let keptTarget: MLXFast.MLXFastKernel? = small != nil ? smallKept : (!sb20 && !merged && !pairedK ? keptPanelKernel : nil)
			if let keptTarget, let own = Qwen4ExpKeptPrompt.take(gateUp ? .gateUp : .down, outShape[0]) {
				let given: [MLXArray] = inputs + (small == nil ? [] : pairs.map { [$0.pairs, $0.keys] } ?? []) + [own]
				let mark: [MLXArray] = keptTarget(
					given, template: template, grid: (gx * 32, groups * 2, 1), threadGroup: (32, 2, 1),
					outputShapes: [[1]], outputDTypes: [.uint32])
				return Qwen4ExpKept.written([own], mark[0])[0]
			}
			let kernel = small ?? (sb20 ? (merged ? panelMergedSB20Kernel : panelSB20Kernel) : (merged ? panelMergedKernel : (pairedK ? pairedKKernel : panelKernel)))
			return kernel(
				inputs + (small == nil ? [] : pairs.map { [$0.pairs, $0.keys] } ?? []),
				template: template,
				grid: (gx * 32, groups * 2, 1), threadGroup: (32, 2, 1),
				outputShapes: outShape, outputDTypes: [.bfloat16])[0]
		}

		func matches(_ other: Bank) -> Bool {
			bank.weight === other.weight && bank.scales === other.scales && bank.biases === other.biases
		}
	}

	final class Panels {
		var up: Panel?
		var down: Panel?
	}

	// The panel layout is unchanged. Walk a larger cohort of expert
	// tiles before stepping to the next set of 64 output columns.
	private static func panelWidth(gateUp: Bool) -> Int {
		let key = gateUp ? "DARKBLOOM_QWEN4_PANEL_GRID_UP" : "DARKBLOOM_QWEN4_PANEL_GRID_DOWN"
		if let raw = Qwen4ExpEnvironment.snapshot[key], let value = Int(raw),
			(1 ... 384).contains(value)
		{ return value }
		return 384
	}

	private static let panelsMode: String = {
		let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_PANELS"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "force"
		if ["0", "false", "off", "no"].contains(r) { return "off" }
		return ["bn256", "force", "sb20", "race"].contains(r) ? r : "force"
	}()

	private static let panelUpGX: Int = {
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_PANEL_UP_GX"]?
			.trimmingCharacters(in: .whitespacesAndNewlines)
		guard let raw, let v = Int(raw), [8, 16, 32].contains(v) else { return 8 }
		return v
	}()

	private static let panelTournament = Qwen4ExpPrefillMoE.flag(
		"DARKBLOOM_QWEN4_PFMOE_PANEL_TOURNAMENT")
	/// The routed down projection serves `bn64-gx384-a1-b0` without a race once its
	/// bit check passes. The merged and two-ahead forms won that race by chance in
	/// about one load of five, and every prompt pass was then slower.
	/// `DARKBLOOM_QWEN4_PFMOE_PANEL_PIN_DOWN=0` races them again.
	private static let pinDownPanel = Qwen4ExpPrefillMoE.flag(
		"DARKBLOOM_QWEN4_PFMOE_PANEL_PIN_DOWN")
	/// The pinned down panel reads its codes as FP16 fractions, as gate/up does: no OR and no subtraction for a weight. Same products and order.
	/// 0.104 ms a prompt (standard error 0.011). `DARKBLOOM_QWEN4_PFMOE_DOWN_FRACTION=0`: as before.
	private static let downFraction = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_DOWN_FRACTION")
	/// Gate/up serves `bn64-gx384-a1-b0-frac`, tiles first, without a race once its bit check
	/// passes. Two races chose between it and the plain nibbles, and plain won in 17 of 131
	/// loads. In eight of nine pairs of loads the prompt pass was then 0.3 to 0.6 ms longer.
	/// `DARKBLOOM_QWEN4_PFMOE_PANEL_PIN_UP=0` races them again.
	private static let pinUpPanel = Qwen4ExpPrefillMoE.flag(
		"DARKBLOOM_QWEN4_PFMOE_PANEL_PIN_UP")
	/// The gate/up launch's strip width, reach and nibble form race on the route shaped
	/// like a prompt's. On the even and the skewed route one tile a strip wins, on a
	/// prompt's the long strip does. `DARKBLOOM_QWEN4_PFMOE_PANEL_PROMPT_RACE=0` races
	/// them on those two again.
	private static let racePanelOnPrompt = Qwen4ExpPrefillMoE.flag(
		"DARKBLOOM_QWEN4_PFMOE_PANEL_PROMPT_RACE")
	/// The panel launch that serves, once more with its threadgroups in one line, tiles first, when that wins on the route shaped like a prompt's.
	/// `DARKBLOOM_QWEN4_PFMOE_TILES_FIRST=0`: the strips stay.
	private static let tilesFirstEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_TILES_FIRST")
	/// The same line with two neighbouring output blocks of each tile in turn: for the down projection, once its bits match. Its race at load
	/// was a draw (0.98 to 1.02), but alternating prompt by prompt inside one load the whole prompt pass is 0.055 ms shorter with it (57 pairs,
	/// standard error 0.008), and 0.052 ms longer with it in gate/up. `DARKBLOOM_QWEN4_PFMOE_TILE_PAIRS=0`: no; `race`: as the race says, both.
	private static let tilePairsMode =
		(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_TILE_PAIRS"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
	private static let tilePairsEnabled = !["0", "false", "off", "no"].contains(tilePairsMode)
	// As in 89f2fb2b, keep the unit-stride gate/up grid once verified.
	// The second (two-column) traversal must still win on its own.
	private static let holdRow = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_TILES_FIRST_EVEN")
	/// Two 32-row tiles of one expert in one launch when that wins its load race.
	private static let mergeTiles = Qwen4ExpPrefillMoE.flag(
		"DARKBLOOM_QWEN4_PFMOE_PANEL_MERGE")
	/// Cold-race `SB20` (-755 MB across 40L) with `MERGE` (`m64`) and `FRACTION` inside `panelTournament`.
	/// Off unless `DARKBLOOM_QWEN4_PFMOE_PANEL_SB20=1`: this race runs on the even and the skewed
	/// route, where SB20 wins gate/up in some loads, and the winner then gains nothing from
	/// `TILES_FIRST`. On M5 Max the loads that served it had the slower prompt pass.
	private static let tournamentSB20 =
		Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_PANEL_SB20"] == "1"

	private static func buildSB20Lut(_ scales: MLXArray, _ biases: MLXArray) throws -> MLXArray {
		let st = max(1, scales.size / 65536)
		let sS = scales.view(dtype: .uint16).reshaped(-1)[.stride(by: st)]
		let sC = biases.view(dtype: .uint16).reshaped(-1)[.stride(by: st)]
		try checkedEval([sS, sC])
		let ss = sS.asArray(UInt16.self), cs = sC.asArray(UInt16.self)
		var h = [UInt32: Int](), lh = [UInt32](repeating: 0xFFFF_FFFF, count: 32)
		for i in 0 ..< ss.count {
			let sv = UInt32(ss[i]), cv = UInt32(cs[i])
			if ((sv ^ cv) & 0x8000) != 0 { h[((cv & 0x7F80) << 16) | (sv & 0x7F80), default: 0] += 1 }
		}
		for sl in 0 ..< 31 where (sl & 15) != 15 && !h.isEmpty {
			var bk: UInt32 = 0, bv = -1
			for (k, v) in h where v > bv || (v == bv && k < bk) { bk = k; bv = v }
			lh[sl] = bk; h.removeValue(forKey: bk)
		}
		return MLXArray(lh)
	}

	private static func packSB20(_ bank: Bank, gateUp: Bool, bytePairs: Bool) throws -> (MLXArray, MLXArray)? {
		let n = gateUp ? 1024 : 2048, k = gateUp ? 2048 : 512
		guard bank.bits == 4, bank.groupSize == 64, bank.weight.dtype == .uint32,
			bank.weight.shape == [256, n, k / 8], bank.scales.dtype == .bfloat16,
			bank.biases.dtype == .bfloat16, bank.scales.shape == [256, n, k / 64],
			bank.biases.shape == bank.scales.shape
		else { return nil }
		let groups = n / 32 * (k / 64), src = [bank.weight, bank.scales, bank.biases]
		let lut = try buildSB20Lut(bank.scales, bank.biases)
		let template: [(String, any KernelTemplateArg)] = [
			("T", DType.bfloat16), ("EPI", gateUp), ("N_C", n), ("K_C", k),
		]
		guard let cnt = flagSB20Kernel(
			src + [lut], template: template, grid: (32, groups, 256), threadGroup: (32, 1, 1),
			outputShapes: [[256, groups]], outputDTypes: [.int32]).first
		else { return nil }
		let tot = cnt.sum(), eb = cumsum(cnt.reshaped([-1]), axis: 0, inclusive: false).asType(.uint32)
		try checkedEval([tot, eb])
		let nE = tot.item(Int.self)
		guard nE >= 0, nE <= 65536 else { return nil }
		let packed = packSB20Kernel(
			src + [lut, eb], template: template + [("BYTES", bytePairs)],
			grid: (32, groups, 256), threadGroup: (32, 1, 1),
			outputShapes: [[256, groups, 276], [32 + max(1, nE)]], outputDTypes: [.uint32, .uint32])
		guard packed.count == 2 else { return nil }
		let check = checkSB20Kernel(
			src + packed, template: template + [("BYTES", bytePairs)],
			grid: (32, groups, 256), threadGroup: (32, 1, 1),
			outputShapes: [[256, groups]], outputDTypes: [.uint32])
		guard check.count == 1 else { return nil }
		let errors = check[0].sum()
		try checkedEval(packed + [errors])
		return errors.item(UInt32.self) == 0 ? (packed[0], packed[1]) : nil
	}

	private static func pack(_ bank: Bank, gateUp: Bool, bytePairs: Bool) throws -> MLXArray? {
		let n = gateUp ? 1024 : 2048, k = gateUp ? 2048 : 512
		guard bank.bits == 4, bank.groupSize == 64, bank.weight.dtype == .uint32,
			bank.weight.shape == [256, n, k / 8], bank.scales.dtype == .bfloat16,
			bank.biases.dtype == .bfloat16, bank.scales.shape == [256, n, k / 64],
			bank.biases.shape == bank.scales.shape
		else { return nil }
		let groups = n / 32 * (k / 64)
		let template: [(String, any KernelTemplateArg)] = [
			("EPI", gateUp), ("N_C", n), ("K_C", k), ("BYTES", bytePairs),
		]
		let src = [bank.weight, bank.scales, bank.biases]
		let packed = packKernel(
			src, template: template + [("T", DType.bfloat16)],
			grid: (32, groups, 256), threadGroup: (32, 1, 1),
			outputShapes: [[256, groups, 288]], outputDTypes: [.uint32])
		guard packed.count == 1 else { return nil }
		let check = checkKernel(
			src + packed, template: template,
			grid: (32, groups, 256), threadGroup: (32, 1, 1),
			outputShapes: [[256, groups]], outputDTypes: [.uint32])
		guard check.count == 1 else { return nil }
		let errors = check[0].sum()
		try checkedEval(errors)
		return errors.item(UInt32.self) == 0 ? packed[0] : nil
	}

	private static func supportsFractions(_ bank: Bank) throws -> Bool {
		let safe = all(MLX.abs(bank.scales) .< Float(0x1p100))
		try checkedEval(safe)
		return safe.item(Bool.self)
	}

	private static func choosePanel(_ probes: [RaceProbe], gateUp: Bool) throws -> Panel? {
		guard probes.count == 4, let bank = probes.first?.bank else { return nil }
		func original(_ p: RaceProbe) -> MLXArray { evalIncumbent(p) }
		let reference = probes.map(original)
		try checkedEval(reference)
		let timed = probes.filter { $0.sorted.ids.size == 512 * 8 && !$0.promptLike }
		let promptLike = probes.filter(\.promptLike)
		guard timed.count == 2, promptLike.count == 1 else { return nil }
		// After every other choice, so it runs against whatever strip and form won.
		func ordered(_ winner: Panel) throws -> Panel {
			guard tilesFirstEnabled, !winner.bn256 else { return winner }
			func compete(_ current: Panel, _ trial: Panel) throws -> Panel {
				for (p, want) in zip(probes, reference) {
					let got = trial.project(p.x, p.sorted, p.rowMap)
					try checkedEval(got)
					guard Qwen4ExpPrefillMoE.sameBits(want, got) else {
						log("panels \(trial.label) gateUp=\(gateUp) mismatch")
						return current
					}
				}
				if gateUp && !trial.tilePairs && holdRow {
					log("panels \(trial.label) gateUp=true bit-exact, tiles first")
					return trial
				}
				if !gateUp && holdRow && tilePairsMode != "race" {
					log("panels \(trial.label) gateUp=false bit-exact, " + (trial.tilePairs ? "pairs of tiles" : "tiles first"))
					return trial
				}
				let r = try coldRace(pairs: 24, cutoff: 0.99) { useAlt in
					promptLike.map { (useAlt ? trial : current).project($0.x, $0.sorted, $0.rowMap) }
				}
				log(String(format: "panels %@ vs %@ gateUp=%@ ratio=%.4f", trial.label, current.label, "\(gateUp)", r.ratio))
				return r.won ? trial : current
			}
			var row = winner
			row.tilesFirst = true
			let current = try compete(winner, row)
			guard tilePairsEnabled, !gateUp || !holdRow || tilePairsMode == "race" else { return current }
			var paired = row
			paired.tilePairs = true
			return (try? withError { try compete(current, paired) }) ?? current
		}
		let formats: [Bool] = panelsMode == "sb20" ? [true] : (panelsMode == "race" ? [false, true] : [false])
		var best: Panel?
		for sb20 in formats {
			for bytePairs in [false, true] {
				let packedPair: (MLXArray, MLXArray?)?
				if sb20 {
					packedPair = try packSB20(bank, gateUp: gateUp, bytePairs: bytePairs).map { ($0.0, $0.1) }
				} else {
					packedPair = try pack(bank, gateUp: gateUp, bytePairs: bytePairs).map { ($0, nil) }
				}
				guard let (data, meta) = packedPair else { continue }
				var cands = [Panel]()
				if panelsMode == "bn256" || panelsMode == "sb20" {
					cands.append(Panel(bank: bank, data: data, meta: meta, gateUp: gateUp, ahead: 1, bytePairs: bytePairs, bn256: true, gx: 32))
				} else {
					for ahead in [1, 2, 3] {
						cands.append(Panel(bank: bank, data: data, meta: meta, gateUp: gateUp, ahead: ahead, bytePairs: bytePairs, bn256: false, gx: panelWidth(gateUp: gateUp)))
					}
					for gx in [8, 32] {
						cands.append(Panel(bank: bank, data: data, meta: meta, gateUp: gateUp, ahead: 1, bytePairs: bytePairs, bn256: true, gx: gx))
					}
				}
				for candidate in cands {
					var exact = true
					for (p, want) in zip(probes, reference) {
						let got = candidate.project(p.x, p.sorted, p.rowMap)
						try checkedEval(got)
						if !Qwen4ExpPrefillMoE.sameBits(want, got) { exact = false; break }
					}
					guard exact else {
						log("panels \(candidate.label) gateUp=\(gateUp) mismatch")
						continue
					}
					if panelsMode == "force" || panelsMode == "bn256" || panelsMode == "sb20" {
						if panelsMode == "force", panelTournament, !candidate.bn256 {
							// Bit-exact on every probe just above. If it was not, a later
							// candidate is here and the races below decide as before.
							func checkExact(_ p: Panel) throws -> Bool {
								for (pr, want) in zip(probes, reference) {
									let got = p.project(pr.x, pr.sorted, pr.rowMap)
									try checkedEval(got)
									if !Qwen4ExpPrefillMoE.sameBits(want, got) { return false }
								}
								return true
							}
							// Lossless 20-bit panel compression (-755 MB across 40L): race
							// SB20 forms of the winner (and of the pinned down panel).
							func sb20Race(_ start: Panel) throws -> Panel {
								guard tournamentSB20,
									let (sbData, sbMeta) = try packSB20(
										bank, gateUp: gateUp, bytePairs: start.bytePairs)
								else { return start }
								var w = start
								let canFrac = !w.bytePairs && ((try? supportsFractions(bank)) == true)
								var sbCands: [Panel] = []
								if mergeTiles {
									for a in [1, 2] {
										var p = Panel(
											bank: bank, data: sbData, meta: sbMeta, gateUp: gateUp,
											ahead: a, bytePairs: w.bytePairs, bn256: false,
											gx: w.gx, merged: true)
										p.fractional = canFrac && w.fractional
										sbCands.append(p)
									}
								}
								var pUnmerged = Panel(
									bank: bank, data: sbData, meta: sbMeta, gateUp: gateUp,
									ahead: w.ahead, bytePairs: w.bytePairs, bn256: false,
									gx: w.gx, merged: false)
								pUnmerged.fractional = canFrac && w.fractional
								sbCands.append(pUnmerged)
								sbCands.append(Panel(
									bank: bank, data: sbData, meta: sbMeta, gateUp: gateUp,
									ahead: 1, bytePairs: w.bytePairs, bn256: true, gx: 32))
								for alt in sbCands {
									guard try checkExact(alt) else {
										log("panels \(alt.label) gateUp=\(gateUp) mismatch")
										continue
									}
									let raceProbes = (alt.merged != w.merged)
										? promptLike
										: (w.merged ? (timed + promptLike) : timed)
									let r = try coldRace(pairs: 16, cutoff: 0.99) { useAlt in
										let p = useAlt ? alt : w
										return raceProbes.map { p.project($0.x, $0.sorted, $0.rowMap) }
									}
									log(String(
										format: "panels %@ vs %@ gateUp=%@ ratio=%.4f",
										alt.label, w.label, "\(gateUp)", r.ratio))
									if r.won { w = alt }
								}
								return w
							}
							// Changing the weight format changes which grid wins. Compare
							// the finalists after choosing their grids. Otherwise the plain
							// panel can lose before its contiguous grid has ever run.
							func finalist(_ selected: Panel) throws -> Panel {
								let winner = try ordered(selected)
								guard tilesFirstEnabled, !candidate.bytePairs, !candidate.bn256,
									!candidate.sb20, winner.sb20 || winner.fractional || !winner.tilesFirst
								else { return winner }
								var plain = candidate
								plain.tilesFirst = true
								guard try checkExact(plain) else { return winner }
								let match = try coldRace(pairs: 16, cutoff: 1.0) { alternate in
									let p = alternate ? plain : winner
									return promptLike.map { p.project($0.x, $0.sorted, $0.rowMap) }
								}
								log(String(format: "final panels %@ vs %@ gateUp=%@ ratio=%.4f",
										   plain.label, winner.label, "\(gateUp)", match.ratio))
								return match.won ? plain : winner
							}
							if pinDownPanel, downFraction, !gateUp, !tournamentSB20, candidate.label == "bn64-gx384-a1-b0",
								try supportsFractions(bank)
							{
								var pinned = candidate
								pinned.fractional = true
								if try checkExact(pinned) {
									log("panels \(pinned.label) gateUp=false bit-exact, pinned")
									return try ordered(pinned)
								}
								log("panels \(pinned.label) gateUp=false mismatch")
							}
							if pinDownPanel, !gateUp, candidate.label == "bn64-gx384-a1-b0" {
								let pinned = try sb20Race(candidate)
								log("panels \(pinned.label) gateUp=false bit-exact, pinned")
								return try finalist(pinned)
							}
							if pinUpPanel, gateUp, !tournamentSB20, candidate.label == "bn64-gx384-a1-b0",
								try supportsFractions(bank)
							{
								var pinned = candidate
								pinned.fractional = true
								if try checkExact(pinned) {
									log("panels \(pinned.label) gateUp=true bit-exact, pinned")
									return try ordered(pinned)
								}
								log("panels \(pinned.label) gateUp=true mismatch")
							}
							var winner = candidate
							let onPrompt = gateUp && racePanelOnPrompt
							let raced = onPrompt ? promptLike : timed
							let racePairs = onPrompt ? 24 : 12
							for gx in [1, 2, 4, 8, 16] where gx != winner.gx {
								let alt = Panel(
									bank: bank, data: data, meta: meta, gateUp: gateUp,
									ahead: winner.ahead, bytePairs: bytePairs, bn256: false, gx: gx)
								if try checkExact(alt) {
									let r = try coldRace(pairs: racePairs, cutoff: 0.99) { useAlt in
										let p = useAlt ? alt : winner
										return raced.map { p.project($0.x, $0.sorted, $0.rowMap) }
									}
									log(String(
										format: "panels %@ gx=%d vs gx=%d gateUp=%@ ratio=%.4f",
										alt.label, alt.gx, winner.gx, "\(gateUp)", r.ratio))
									if r.won { winner = alt }
								}
							}
							for ahead in [2] where ahead != winner.ahead {
								let alt = Panel(
									bank: bank, data: data, meta: meta, gateUp: gateUp,
									ahead: ahead, bytePairs: bytePairs, bn256: false, gx: winner.gx)
								if try checkExact(alt) {
									let r = try coldRace(pairs: racePairs, cutoff: 0.99) { useAlt in
										let p = useAlt ? alt : winner
										return raced.map { p.project($0.x, $0.sorted, $0.rowMap) }
									}
									log(String(
										format: "panels %@ gx=%d vs %@ gateUp=%@ ratio=%.4f",
										alt.label, alt.gx, winner.label, "\(gateUp)", r.ratio))
									if r.won { winner = alt }
								}
							}
							if !winner.bytePairs,
								let bpData = try pack(bank, gateUp: gateUp, bytePairs: true)
							{
								let alt = Panel(
									bank: bank, data: bpData, meta: nil, gateUp: gateUp,
									ahead: winner.ahead, bytePairs: true, bn256: false,
									gx: winner.gx)
								if try checkExact(alt) {
									let r = try coldRace(pairs: racePairs, cutoff: 0.99) { useAlt in
										let p = useAlt ? alt : winner
										return raced.map { p.project($0.x, $0.sorted, $0.rowMap) }
									}
									log(String(
										format: "panels %@ gx=%d vs %@ gateUp=%@ ratio=%.4f",
										alt.label, alt.gx, winner.label, "\(gateUp)", r.ratio))
									if r.won { winner = alt }
								}
							}
							if pairedKEnabled && !winner.sb20 && !winner.bytePairs {
								let alt = Panel(
									bank: bank, data: winner.data, meta: nil, gateUp: gateUp,
									ahead: 1, bytePairs: false, bn256: false, gx: winner.gx, pairedK: true)
								if try checkExact(alt) {
									let r = try coldRace(pairs: 18, cutoff: 0.99) { useAlt in
										let p = useAlt ? alt : winner
										return timed.map { p.project($0.x, $0.sorted, $0.rowMap) }
									}
									log(String(
										format: "panels %@ vs %@ gateUp=%@ ratio=%.4f",
										alt.label, winner.label, "\(gateUp)", r.ratio))
									if r.won { winner = alt }
								}
							}
							// A merged tile holds four accumulators. Fewer weight
							// slots read ahead leave registers for them.
							for ahead in (mergeTiles && !winner.sb20 ? [1, 2, 3] : []) {
								let alt = Panel(
									bank: bank, data: winner.data, meta: nil, gateUp: gateUp,
									ahead: ahead, bytePairs: winner.bytePairs, bn256: false,
									gx: winner.gx, merged: true)
								guard try checkExact(alt) else {
									log("panels \(alt.label) gateUp=\(gateUp) mismatch")
									continue
								}
								// Raced on the route shaped like a prompt's: the
								// others hold few experts past 32 rows.
								let r = try coldRace(pairs: 16, cutoff: 0.99) { useAlt in
									let p = useAlt ? alt : winner
									return promptLike.map { p.project($0.x, $0.sorted, $0.rowMap) }
								}
								log(String(
									format: "panels %@ vs %@ gateUp=%@ ratio=%.4f",
									alt.label, winner.label, "\(gateUp)", r.ratio))
								if r.won { winner = alt }
							}
							if !winner.bytePairs, !winner.sb20, try supportsFractions(bank) {
								var trial = winner
								trial.fractional = true
								if try checkExact(trial) {
									let set = timed + promptLike
									let r = try coldRace(pairs: 20, cutoff: 0.995) { useAlt in
										let p = useAlt ? trial : winner
										return set.map { p.project($0.x, $0.sorted, $0.rowMap) }
									}
									log(String(format: "panels %@ gateUp=%@ ratio=%.4f",
											   trial.label, "\(gateUp)", r.ratio))
									if r.won { winner = trial }
								}
							}
							winner = try sb20Race(winner)
							winner = try finalist(winner)
							log("panels \(winner.label) gx=\(winner.gx) gateUp=\(gateUp) forced")
							return winner
						}
						if panelsMode == "force", gateUp, !candidate.bn256, candidate.gx != panelUpGX {
							let alt = Panel(
								bank: bank, data: data, meta: meta, gateUp: gateUp,
								ahead: candidate.ahead, bytePairs: bytePairs, bn256: false, gx: panelUpGX)
							var altExact = true
							for (p, want) in zip(probes, reference) {
								let got = alt.project(p.x, p.sorted, p.rowMap)
								try checkedEval(got)
								if !Qwen4ExpPrefillMoE.sameBits(want, got) { altExact = false; break }
							}
							if altExact {
								let r = try coldRace(cutoff: 0.99) { useAlt in
									timed.map { p in (useAlt ? alt : candidate).project(p.x, p.sorted, p.rowMap) }
								}
								log(String(format: "panels %@ gx=%d vs gx=%d ratio=%.4f", alt.label, alt.gx, candidate.gx, r.ratio))
								if r.won { return alt }
							}
						}
						log("panels \(candidate.label) gateUp=\(gateUp) forced")
						return candidate
					}
					let result = try coldRace(cutoff: best == nil ? 0.97 : 0.985) { alt in
						timed.map { p in (alt ? candidate : best)?.project(p.x, p.sorted, p.rowMap) ?? original(p) }
					}
					log(String(format: "panels %@ gateUp=%@ vs %@ ratio=%.4f", candidate.label, "\(gateUp)", best?.label ?? "incumbent", result.ratio))
					if result.won { best = candidate }
				}
			}
		}
		return best
	}

	static func preparePanels(_ layers: [Qwen4ExpDecoderLayer], probes: [RaceProbe]) {
		for layer in layers { layer.promptPanels.up = nil; layer.promptPanels.down = nil }
		guard master, panelsMode != "off",
			Qwen4ExpPrefillMoERegFast.enabled, !Qwen4ExpPackedScales.promptEnabled,
			!layers.isEmpty, Device.defaultDevice().deviceType == .gpu
		else { return }
		let bytes = layers.count * 256 * 3 * 2048 * 512 / 64 * 36
		let ram = Int(ProcessInfo.processInfo.physicalMemory)
		guard bytes <= ram / 5,
			Memory.activeMemory + bytes + (16 << 30) <= min(ram, Memory.memoryLimit)
		else { return }
		for gateUp in [true, false] {
			guard let winner = try? withError({
				try choosePanel(probes.filter { $0.gateUp == gateUp }, gateUp: gateUp)
			}) else { continue }
			var installed = 0
			for layer in layers {
				guard let banks = Qwen4ExpSparseMoePrefill.expertBanks(layer.mlp.switchMLP) else { continue }
				let bank = gateUp ? banks.gateUp : banks.down
				var panel: Panel
				if winner.matches(bank) {
					panel = winner
				} else if winner.sb20,
					let (data, meta) = try? withError({ try packSB20(bank, gateUp: gateUp, bytePairs: winner.bytePairs) })
				{
					panel = Panel(bank: bank, data: data, meta: meta, gateUp: gateUp, ahead: winner.ahead, bytePairs: winner.bytePairs, bn256: winner.bn256, gx: winner.gx, merged: winner.merged)
					if winner.fractional {
						panel.fractional = (try? withError { try supportsFractions(bank) }) == true
					}
				} else {
					guard let data = try? withError({ try pack(bank, gateUp: gateUp, bytePairs: winner.bytePairs) }) else { break }
					panel = Panel(bank: bank, data: data, meta: nil, gateUp: gateUp, ahead: winner.ahead, bytePairs: winner.bytePairs, bn256: winner.bn256, gx: winner.gx, pairedK: winner.pairedK, merged: winner.merged)
					if winner.fractional {
						panel.fractional = (try? withError { try supportsFractions(bank) }) == true
					}
				}
				panel.tilesFirst = winner.tilesFirst
				panel.tilePairs = winner.tilePairs
				if gateUp { layer.promptPanels.up = panel } else { layer.promptPanels.down = panel }
				installed += 1
			}
			log("panels \(winner.label) gateUp=\(gateUp) installed=\(installed)")
			if codesInPlace, gateUp, winner.fractional, !winner.merged, !winner.pairedK, !winner.sb20, !winner.bn256 {
				// Every layer against the whole-number form, which shifts every code down. One bit anywhere and no layer uses a gate/up panel.
				var compared = 0
				let same = (try? withError { fault -> Bool in
					for layer in layers {
						guard let panel = layer.promptPanels.up, panel.fractional else { continue }
						var plain = panel
						plain.fractional = false
						for p in probes where p.gateUp {
							let want = plain.project(p.x, p.sorted, p.rowMap), got = panel.project(p.x, p.sorted, p.rowMap)
							try checkedEval(want, got)
							try fault.check()
							guard Qwen4ExpPrefillMoE.sameBits(want, got) else { return false }
						}
						compared += 1
					}
					return true
				}) == true
				if !same { for layer in layers { layer.promptPanels.up = nil } }
				log("gate/up reads its codes where they lie: " + (same ? "same bits in \(compared) layers, serves" : "a layer differs or failed, off"))
			}
		}
		serveOneRow(layers, probes, gateUp: true)
		if oneRowDown { serveOneRow(layers, probes, gateUp: false) }
		if pairs20 { servePairs(layers, probes, gateUp: true) }
		if pairsAhead {
			if !upRows32 || !servePairsAhead(layers, probes, columns: 32) {
				_ = servePairsAhead(layers, probes, columns: 16)
			}
		}
		if pairs20Down {
			servePairs(layers, probes, gateUp: false)
			if downRows32 { _ = servePairsAhead(layers, probes, columns: 32, gateUp: false) }
			if pairsHeld { servePairsHeld(layers, probes) }
		}
	}

	/// Gate/up: an expert's last row, when it is alone in its 16-row step (29 of 359 steps a layer on real prompts), on the normal cores, which wait for the
	/// matrix unit there. Its sums are the unit's own, term by term. That order was measured, Apple documents none, so every layer's bank is compared with
	/// the launch that serves: every expert with 1 row and with 17, on plain rows, on rows with exponents 2^-20 to 2^20 and on rows with values so small
	/// that the launch must leave them to the matrix unit. One bit anywhere and no layer uses it. `DARKBLOOM_QWEN4_PFMOE_ONE_ROW=0`: no; `force`: without the race.
	private static let oneRowMode =
		(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_ONE_ROW"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

	/// The same in the down projection, under the same check of every layer's bank but without the race: with the codes as fractions the whole prompt is
	/// 0.151 ms shorter (standard error 0.011), with the fractions alone 0.104. `DARKBLOOM_QWEN4_PFMOE_ONE_ROW_DOWN=0`: no.
	private static let oneRowDown = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_ONE_ROW_DOWN")

	/// Gate/up reads its scales and biases in 20 bits, once a SIMD group, from the memory the replay front reads them from (839 MB for 40 layers, not twice).
	/// `DARKBLOOM_QWEN4_PFMOE_PAIRS_20=0`: from the panel, 32 bits, in every step.
	private static let pairs20 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_PAIRS_20")
	/// The same for the down projection, 420 MB for 40 layers. `DARKBLOOM_QWEN4_PFMOE_PAIRS_20_DOWN=0`: no.
	private static let pairs20Down = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_PAIRS_20_DOWN")

	/// The panels that serve against the same launch with the pairs in 20 bits: every layer, every expert with 1, 17 and 45 rows, plain rows, rows with
	/// exponents 2^-20 to 2^20 and rows with numbers so small that they stay on the matrix unit. One bit anywhere and no layer uses it.
	private static func servePairs(_ layers: [Qwen4ExpDecoderLayer], _ probes: [RaceProbe], gateUp: Bool) {
		let shape: [Int] = gateUp ? [512, 2048] : [4096, 512], columns: Int = shape[1]
		let panels: [Panel] = layers.compactMap { gateUp ? $0.promptPanels.up : $0.promptPanels.down }
		guard pairsKernel != nil, panels.count == layers.count, let first = panels.first, first.tilesFirst, first.fractional, first.ahead == 1,
			panels.allSatisfy({ $0.label == first.label && !$0.sb20 && !$0.merged && !$0.pairedK && !$0.bn256 && !$0.bytePairs }),
			let prompt = probes.first(where: { $0.gateUp == gateUp && $0.promptLike }), prompt.x.shape == shape, prompt.sorted.tileRows == 32
		else { return }
		let start = DispatchTime.now().uptimeNanoseconds
		func say(_ text: String) {
			log("pairs in 20 bits, \(first.label) gateUp=\(gateUp): \(text), \((DispatchTime.now().uptimeNanoseconds - start) / 1_000_000) ms")
		}
		let bytes = layers.count * Qwen4ExpPanelPairs.bytes(gateUp: gateUp)
		guard Memory.activeMemory + bytes + (16 << 30) <= min(Int(ProcessInfo.processInfo.physicalMemory), Memory.memoryLimit) else {
			say("no room, off")
			return
		}
		do {
			let made = try withError { fault -> [Qwen4ExpPanelPairs.Made]? in
				let spread = (prompt.x.asType(.float32) * MLXArray((0 ..< columns).map { Float(sign: .plus, exponent: $0 * 37 % 41 - 20, significand: 1) })).asType(.bfloat16)
				let tiny = (spread.asType(.float32) * MLXArray((0 ..< columns).map { $0 % 7 == 3 ? Float(0x1p-110) : 1 })).asType(.bfloat16)
				try checkedEval([spread, tiny])
				var made = [Qwen4ExpPanelPairs.Made]()
				for (n, panel) in panels.enumerated() {
					guard let pairs = try Qwen4ExpPanelPairs.make(panel.bank.scales, panel.bank.biases, gateUp: gateUp) else {
						say("layer \(n) does not fit or a launch failed, off")
						return nil
					}
					made.append(pairs)
				}
				for turn in 0 ..< 4 {
					guard let sorted = quarters(turn) else { return nil }
					let rowMap: MLXArray? = gateUp ? sorted.rowMap : nil
					for x in [prompt.x, spread, tiny] {
						for (n, panel) in panels.enumerated() {
							var trial = panel
							trial.pairs = made[n]
							let want = panel.project(x, sorted, rowMap), got = trial.project(x, sorted, rowMap)
							try checkedEval(want, got)
							try fault.check()
							guard Qwen4ExpPrefillMoE.sameBits(want, got) else {
								say("layer \(n) differs, off")
								return nil
							}
						}
					}
				}
				return made
			}
			guard let made else { return }
			for (layer, pairs) in zip(layers, made) {
				if gateUp { layer.promptPanels.up?.pairs = pairs } else { layer.promptPanels.down?.pairs = pairs }
			}
			say("same bits in \(made.count) layers on 12 routes, \(made.reduce(0) { $0 + $1.full }) experts keep the 32 bits, \(bytes >> 20) MB, serves")
		} catch { say("failed, off") }
	}

	/// With 20-bit pairs, read the next 32 columns of gate/up together. With the switch off, read 16.
	private static let upRows32 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_UP_ROWS32")
	/// Down uses the same two-fragment reads on sorted rows. With the switch off it reads each fragment at use.
	private static let downRows32 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_DOWN_ROWS32")
	private static let pairsAhead = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PFMOE_PAIRS_20_AHEAD")

	/// Against the launch with the pairs alone, on the routes and rows of `servePairs`. One bit anywhere and every layer keeps that one.
	private static func servePairsAhead(_ layers: [Qwen4ExpDecoderLayer], _ probes: [RaceProbe], columns: Int, gateUp: Bool = true) -> Bool {
		let shape = gateUp ? [512, 2048] : [4096, 512]
		let panels: [Panel] = layers.compactMap { gateUp ? $0.promptPanels.up : $0.promptPanels.down }
		let name = gateUp ? "gate/up" : "down"
		let title = name + (columns == 32 ? "'s rows 32 columns ahead" : "'s rows one step ahead")
		guard !panels.isEmpty, panels.count == layers.count, panels.allSatisfy({ $0.pairs != nil }),
			let prompt = probes.first(where: { $0.gateUp == gateUp && $0.promptLike }), prompt.x.shape == shape, prompt.sorted.tileRows == 32
		else { return false }
		if columns == 32 {
			// Only these two panel layouts use the longer look-ahead. Tiles first sets GX to 1.
			// The serving call checks the input type and requires a row map exactly for gate/up.
			let n = gateUp ? 1024 : 2048
			guard tileStrips, !stripHeader.isEmpty, codesInPlace,
				prompt.x.dtype == .bfloat16, (prompt.rowMap != nil) == gateUp,
				panels.allSatisfy({ p in
					p.gateUp == gateUp && p.bank.weight.dim(1) == n && p.bank.weight.dim(2) * 8 == shape[1]
						&& p.ahead == 1 && !p.bytePairs && p.fractional && p.tilesFirst && p.tilePairs == (!gateUp)
						&& p.oneRow && !p.bn256 && !p.sb20 && !p.pairedK && !p.merged
				}), pairs32Kernel != nil
			else {
				log(title + (gateUp ? " off, checking one step ahead" : " off, keeping the pairs alone"))
				return false
			}
		} else if pairsAheadKernel == nil { return false }
		let same = (try? withError { fault -> Bool in
			let powers = MLXArray((0 ..< shape[1]).map { Float(sign: .plus, exponent: $0 * 37 % 41 - 20, significand: 1) })
			let small = MLXArray((0 ..< shape[1]).map { $0 % 7 == 3 ? Float(0x1p-110) : 1 })
			let spread: MLXArray = (prompt.x.asType(.float32) * powers).asType(.bfloat16)
			let tiny: MLXArray = (spread.asType(.float32) * small).asType(.bfloat16)
			try checkedEval([spread, tiny])
			for turn in 0 ..< 4 {
				guard let sorted = quarters(turn) else { return false }
				let rowMap = gateUp ? sorted.rowMap : nil
				for x in [prompt.x, spread, tiny] {
					for panel in panels {
						var trial = panel
						trial.aheadColumns = columns
						let want = panel.project(x, sorted, rowMap), got = trial.project(x, sorted, rowMap)
						try checkedEval(want, got)
						try fault.check()
						guard Qwen4ExpPrefillMoE.sameBits(want, got) else { return false }
					}
				}
			}
			return true
		}) ?? false
		if same {
			for layer in layers {
				if gateUp { layer.promptPanels.up?.aheadColumns = columns }
				else { layer.promptPanels.down?.aheadColumns = columns }
			}
		}
		log(title + ": " + (same ? "same bits in \(panels.count) layers on 12 routes, serves" : "a layer differs or a launch failed, off"))
		return same
	}

	/// The down projection's rows held two steps ahead, on top of the pairs in 20 bits: 3.4 of 203 us a launch on 40 cores, 39 launches a prompt.
	/// `DARKBLOOM_QWEN4_PFMOE_DOWN_HELD=0`: disable.
	private static let pairsHeld = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_DOWN_HELD"] != "0"

	/// Against the serving launch, including 32 columns ahead when active.
	private static func servePairsHeld(_ layers: [Qwen4ExpDecoderLayer], _ probes: [RaceProbe]) {
		let panels: [Panel] = layers.compactMap { $0.promptPanels.down }
		guard pairsHeldKernel != nil, !panels.isEmpty, panels.count == layers.count, panels.allSatisfy({ $0.pairs != nil }),
			let prompt = probes.first(where: { !$0.gateUp && $0.promptLike }), prompt.x.shape == [4096, 512]
		else { return }
		let same = (try? withError { fault -> Bool in
			let powers = MLXArray((0 ..< 512).map { Float(sign: .plus, exponent: $0 * 37 % 41 - 20, significand: 1) })
			let small = MLXArray((0 ..< 512).map { $0 % 7 == 3 ? Float(0x1p-110) : 1 })
			let spread: MLXArray = (prompt.x.asType(.float32) * powers).asType(.bfloat16)
			let tiny: MLXArray = (spread.asType(.float32) * small).asType(.bfloat16)
			try checkedEval([spread, tiny])
			for turn in 0 ..< 4 {
				guard let sorted = quarters(turn) else { return false }
				for x in [prompt.x, spread, tiny] {
					for panel in panels {
						var trial = panel
						trial.rowsHeld = true
						let want = panel.project(x, sorted, nil), got = trial.project(x, sorted, nil)
						try checkedEval(want, got)
						try fault.check()
						guard Qwen4ExpPrefillMoE.sameBits(want, got) else { return false }
					}
				}
			}
			return true
		}) ?? false
		if same { for layer in layers { layer.promptPanels.down?.rowsHeld = true } }
		log("down's rows held two steps ahead: " + (same ? "same bits in \(panels.count) layers on 12 routes, serves" : "a layer differs or a launch failed, off"))
	}

	/// Quarters of the experts with 1, 1, 17 and 45 rows; over four turns every quarter takes every part.
	private static func quarters(_ turn: Int) -> Qwen4ExpPrefillMoE.Sorted? {
		var flat = [UInt32](repeating: 0, count: 4096), i = 0
		for e in 0 ..< 256 {
			for _ in 0 ..< [1, 1, 17, 45][(e / 64 + turn) % 4] {
				flat[i % 512 * 8 + i / 512] = UInt32(e)
				i += 1
			}
		}
		let ids = MLXArray(flat), order = argSort(ids)
		return Qwen4ExpPrefillMoE.sort(
			flat: ids, tileRows: 32, reference: { (ids[order], argSort(order), order.floorDivide(8).asType(.uint32)) })
	}

	private static func serveOneRow(_ layers: [Qwen4ExpDecoderLayer], _ probes: [RaceProbe], gateUp: Bool) {
		let shape: [Int] = gateUp ? [512, 2048] : [4096, 512]
		let columns: Int = shape[1]
		guard !["0", "false", "off", "no"].contains(oneRowMode),
			let prompt = probes.first(where: { $0.gateUp == gateUp && $0.promptLike }), prompt.x.shape == shape, prompt.sorted.tileRows == 32
		else { return }
		let start = DispatchTime.now().uptimeNanoseconds
		let panels: [Panel] = layers.compactMap { gateUp ? $0.promptPanels.up : $0.promptPanels.down }
		guard let first = panels.first, panels.allSatisfy({ $0.label == first.label && !$0.sb20 && !$0.merged && !$0.pairedK && !$0.bn256 }) else { return }
		func alone(_ panel: Panel) -> Panel {
			var p = panel
			p.oneRow = true
			return p
		}
		func say(_ text: String) {
			log("one row alone on the normal cores, \(first.label): \(text), \((DispatchTime.now().uptimeNanoseconds - start) / 1_000_000) ms")
		}
		do {
			let serves = try withError { fault -> Bool in
				let spread = (prompt.x.asType(.float32) * MLXArray((0 ..< columns).map { Float(sign: .plus, exponent: $0 * 37 % 41 - 20, significand: 1) })).asType(.bfloat16)
				let tiny = (spread.asType(.float32) * MLXArray((0 ..< columns).map { $0 % 7 == 3 ? Float(0x1p-110) : 1 })).asType(.bfloat16)
				// Scales and biases 0 or 2^-40 ... 2^40, by their bits: a weight, scale * code + bias, is then 0 or 2^-48 ... 2^44.
				let sizes = panels.flatMap { [$0.bank.scales, $0.bank.biases] }.map { part -> MLXArray in
					let bits = part.view(dtype: .uint16).asType(.int32) & 0x7fff
					return all((bits .== 0) .|| ((bits .>= 0x2b80) .&& (bits .<= 0x5380)))
				}
				try checkedEval([spread, tiny] + sizes)
				guard sizes.allSatisfy({ $0.item(Bool.self) }) else {
					say("scales out of range, off")
					return false
				}
				for turn in 0 ..< 4 {
					guard let sorted = quarters(turn) else { return false }
					let rowMap: MLXArray? = gateUp ? sorted.rowMap : nil
					for x in [prompt.x, spread, tiny] {
						for (n, panel) in panels.enumerated() {
							let want = panel.project(x, sorted, rowMap), got = alone(panel).project(x, sorted, rowMap)
							try checkedEval(want, got)
							try fault.check()
							guard Qwen4ExpPrefillMoE.sameBits(want, got) else {
								say("layer \(n) differs, off")
								return false
							}
						}
					}
				}
				guard gateUp else {
					say("down, same bits in \(panels.count) layers on 12 routes, serves")
					return true
				}
				let r = try coldRace(pairs: 40, cutoff: 0.998) { alternate in
					[(alternate ? alone(first) : first).project(prompt.x, prompt.sorted, prompt.rowMap)]
				}
				try fault.check()
				let on = r.won || oneRowMode == "force"
				say(String(format: "same bits in %d layers on 12 routes, ratio %.4f, ", panels.count, r.ratio) + (on ? "serves" : "stays out"))
				return on
			}
			guard serves else { return }
			for layer in layers {
				if gateUp { layer.promptPanels.up?.oneRow = true } else { layer.promptPanels.down?.oneRow = true }
			}
		} catch { say("failed, off") }
	}
}
