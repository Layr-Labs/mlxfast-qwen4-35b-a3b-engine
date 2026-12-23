// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// The scale and bias of 64 codes in 20 bits for the prompt's expert panels, as the replay front keeps gate/up's (`Qwen4ExpReplayFront.Small`): 7 of the
/// scale, 7 of the bias, the scale's sign (the bias has the other one) and 5 for both exponents, one of the layer's 32 commonest pairs. A SIMD group unpacks
/// the pairs of its 32 outputs once, in front of its loop, into threadgroup memory, and never reads the panel's own 32-bit pairs: 4 % fewer bytes a tile.
/// An expert with a pair that does not fit is read from the panel. Every pair is compared with the bank here.
enum Qwen4ExpPanelPairs {
	struct Made {
		let pairs: MLXArray
		let keys: MLXArray
		let full: Int  // experts that keep the panel's own pairs
		let small: Qwen4ExpReplayFront.Small?  // gate/up: the replay front reads the same memory
	}

	static func bytes(gateUp: Bool) -> Int { gateUp ? 256 * Qwen4ExpReplayFront.Small.bytesPerExpert : 256 * 64 * 160 * 4 }

	/// gate/up: `Small`'s layout. down: u32 [experts][64 stripes of 32 outputs][32 lanes x 4 low words, 32 high words], a lane has 8 outputs of
	/// one of the 8 groups of 64 columns.
	static func make(_ s: MLXArray, _ b: MLXArray, gateUp: Bool) throws -> Made? {
		if gateUp { return try Qwen4ExpReplayFront.Small.make(s, b).map { Made(pairs: $0.pairs, keys: $0.keys, full: $0.full.count, small: $0) } }
		guard s.ndim == 3, s.dtype == .bfloat16, b.dtype == .bfloat16, s.shape == [256, 2048, 8], b.shape == s.shape else { return nil }
		let exponent = MLXArray(UInt16(255)), shift = MLXArray(UInt16(7))
		let es: MLXArray = (s.view(dtype: .uint16) >> shift) & exponent
		let eb: MLXArray = (b.view(dtype: .uint16) >> shift) & exponent
		let both: MLXArray = (es.asType(.int32) * 256 + eb.asType(.int32)).flattened()
		let counts = MLXArray.zeros([65_536], dtype: .int32).at[both].add(MLXArray(Int32(1)))
		try checkedEval(counts)
		let number = counts.asArray(Int32.self), present = number.indices.filter { number[$0] > 0 }
		let common = present.sorted { number[$0] == number[$1] ? $0 < $1 : number[$0] > number[$1] }.prefix(32)
		var keys = [UInt32](repeating: 0x8000_0000, count: 32) + [UInt32](repeating: 0, count: 8)
		for (i, pair) in common.enumerated() { keys[i] |= UInt32(pair >> 8) << 7 | UInt32(pair & 255) << 23 }
		func launch(_ kernel: MLXFast.MLXFastKernel, _ inputs: [MLXArray], _ shapes: [[Int]]) -> [MLXArray] {
			kernel(
				inputs, grid: (32, 64, 256), threadGroup: (32, 1, 1), outputShapes: shapes,
				outputDTypes: [DType](repeating: .uint32, count: shapes.count), initValue: 0xFFFF)
		}
		let packed = launch(pack, [s, b, MLXArray(keys)], [[256 * 64 * 160], [256, 64]])
		guard packed.count == 2 else { return nil }
		let outside = packed[1].max(axis: 1)
		try checkedEval([packed[0], outside])
		let full = outside.asArray(UInt32.self).enumerated().filter { $0.element != 0 }.map { $0.offset }
		for e in full { keys[32 + e / 32] |= UInt32(1) << UInt32(e % 32) }
		let final = MLXArray(keys)
		guard let wrong = launch(unpack, [s, b, packed[0], final], [[256, 64]]).first?.max() else { return nil }
		try checkedEval([wrong, final])
		return wrong.item(UInt32.self) == 0 ? Made(pairs: packed[0], keys: final, full: full.count, small: nil) : nil
	}

	private static let place = """
		const uint q = thread_index_in_simdgroup, stripe = threadgroup_position_in_grid.y, e = threadgroup_position_in_grid.z;
		const uint first = ((e * 2048u + stripe * 32u + (q & 3u) * 8u) * 8u) + (q >> 2u), base = (e * 64u + stripe) * 160u;

		"""
	private static let pack = MLXFast.metalKernel(
		name: "qwen4_panel_pairs_pack", inputNames: ["s_r", "b_r", "keys"], outputNames: ["pairs", "outside"],
		source: place + """
			uint4 low = 0u; uint high = 0u; bool out = false;
			for (uint j = 0; j < 8u; ++j) {
			  const uint sv = as_type<ushort>(s_r[first + 8u * j]), bv = as_type<ushort>(b_r[first + 8u * j]);
			  const uint want = (sv & 0x7f80u) | ((bv & 0x7f80u) << 16u) | 0x80000000u;
			  uint key = 32u;
			  for (uint i = 0; i < 32u; ++i) if (keys[i] == want) key = min(key, i);
			  out = out || key == 32u || ((sv ^ bv) & 0x8000u) == 0u; key &= 31u;
			  low[j >> 1u] |= ((sv & 127u) | ((bv & 127u) << 7u) | ((key & 3u) << 14u)) << (16u * (j & 1u));
			  high |= ((key >> 2u) | ((sv >> 15u) << 3u)) << (4u * j);
			}
			((device uint4*)(pairs + base))[q] = low; pairs[base + 128u + q] = high;
			const uint any_out = uint(simd_any(out));
			if (q == 0u) outside[e * 64u + stripe] = any_out;
			""", ensureRowContiguous: true)
	private static let unpack = MLXFast.metalKernel(
		name: "qwen4_panel_pairs_unpack", inputNames: ["s_r", "b_r", "pairs", "keys"], outputNames: ["wrong"],
		source: place + """
			bool bad = false;
			if (((keys[32u + (e >> 5u)] >> (e & 31u)) & 1u) == 0u) {
			  const uint4 low = ((const device uint4*)(pairs + base))[q]; const uint high = pairs[base + 128u + q];
			  for (uint j = 0; j < 8u; ++j) {
			    const uint f = (low[j >> 1u] >> (16u * (j & 1u))) & 65535u, t = (high >> (4u * j)) & 15u, sign = (t >> 3u) << 15u;
			    const uint got = (keys[(f >> 14u) | ((t & 7u) << 2u)] | (f & 127u) | ((f & 0x3f80u) << 9u)) ^ (sign | (sign << 16u));
			    bad = bad || got != (uint(as_type<ushort>(s_r[first + 8u * j])) | (uint(as_type<ushort>(b_r[first + 8u * j])) << 16u));
			  }
			}
			const uint any_bad = uint(simd_any(bad));
			if (q == 0u) wrong[e * 64u + stripe] = any_bad;
			""", ensureRowContiguous: true)
}
