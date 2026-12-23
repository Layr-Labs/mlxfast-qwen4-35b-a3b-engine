import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpSharedReads {
	/// One 32-bit word per lane covers 32 scales followed by 32 biases. A fragment
	/// names its four consecutive columns, so no particular lane ordering is needed.
	/// Shuffle the bits before the original BF16 conversion and shifted-bias FMA.
	static let header: String = """
inline ushort4 shared_four(uint word, ushort column) {
  const ushort src = column >> 1;
  return as_type<ushort4>(uint2(simd_shuffle(word, src), simd_shuffle(word, ushort(src + 1))));
}
inline uint shared_sum(const device float* sums, uint id) {
  return id < 16u ? as_type<uint>(sums[id]) : 0u;
}

"""

	/// As for the replay front, time fresh graphs only after the bit checks. Alternate
	/// both orders on the same inputs and reject an inconclusive or incomplete race.
	static func wins(_ label: String, build: (Bool, Int) -> [MLXArray]?) throws -> Bool {
		func sample(_ next: Bool, _ index: Int) throws -> Double? {
			guard let values: [MLXArray] = build(next, index), !values.isEmpty else { return nil }
			let start: UInt64 = DispatchTime.now().uptimeNanoseconds
			try checkedEval(values)
			let elapsed: UInt64 = DispatchTime.now().uptimeNanoseconds - start
			return elapsed > 0 ? Double(elapsed) / 1e3 : nil
		}
		let count: Int = 96
		var gains: [Double] = []
		for t in -4 ..< count {
			let first: Bool = t % 2 == 0
			let index: Int = (t + 4) / 2
			guard let a: Double = try sample(first, index), let b: Double = try sample(!first, index) else { return false }
			if t >= 0 { gains.append(first ? b - a : a - b) }
		}
		let n: Double = Double(count)
		let mean: Double = gains.reduce(0, +) / n
		let squares: Double = gains.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
		let error: Double = (squares / (n - 1) / n).squareRoot()
		let faster: Int = gains.filter { $0 > 0 }.count
		let text: String = String(format: "%.2f us saved per chain, SE %.2f, %d/%d faster", mean, error, faster, count)
		FileHandle.standardError.write(Data("[qwen4-shared-reads] \(label) \(text)\n".utf8))
		return mean > 2 * error && 3 * faster >= 2 * count
	}
}
