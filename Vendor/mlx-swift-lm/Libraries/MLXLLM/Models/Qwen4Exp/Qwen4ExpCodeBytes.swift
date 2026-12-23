// Copyright © 2026 Eigen Labs.
import Foundation
import MLX

/// The codes of a product as bytes for the matrix units, which convert them, in place of FP16 numbers that each lane makes of them: the same reads, the
/// same products of the same numbers. Every such text is compared at load on all layers, behind a planted fault, and lies beside the launch that
/// serves. One switch a width chooses between the two when a launch is made or a trace is built: a rehearsal of whole rounds sets it. Off until then.
enum Qwen4ExpCodeBytes {
	/// `experts`: the routed tail, the shared expert's gate and up and its down.
	enum Part { case outside, experts }
	/// `DARKBLOOM_QWEN4_CODE_BYTES=0`: no such text is made.
	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_CODE_BYTES")
	nonisolated(unsafe) static var serves: [Int: Set<Part>] = [:]
	/// The forms that passed and lie in what serves, by width.
	nonisolated(unsafe) static var held: [Int: [Part: [String]]] = [:]

	static func on(_ w: Int, _ part: Part) -> Bool { serves[w]?.contains(part) == true }
	static func put(_ w: Int, _ parts: Set<Part>) { serves[w] = parts }
	static func reset() { (serves, held) = ([:], [:]) }
	static func hold(_ name: String, _ w: Int, _ part: Part) {
		if held[w]?[part]?.contains(name) != true { held[w, default: [:]][part, default: []].append(name) }
	}
	/// Its plan gave way to one without.
	static func release(_ name: String, _ w: Int, _ part: Part) { held[w]?[part]?.removeAll { $0 == name } }
	/// `served`, a text with fixed reads, with its codes as INT8: a stored byte is that number already, the code less 128. 2: a planted fault, the first
	/// two of a word change places. nil: another text.
	static func text(_ served: String?, _ kind: Int = 1) -> String? {
		served.flatMap(operands).flatMap { Qwen4ExpWideWindows.edited($0, [(
			"const half2 e_ = as_type<half2>((v_ & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h), o_ = as_type<half2>(((v_ >> 8u) & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h);",
			"const char4 u_ = as_type<char4>(v_); const char2 e_ = u_.\(kind == 1 ? "xz, o_ = u_.yw" : "yz, o_ = u_.xw");"
		)]) }
	}
	/// Both operands of the one product declared for INT8 codes.
	private static func operands(_ text: String) -> String? {
		let parts: [String] = text.components(separatedBy: "<bfloat, half, float>")
		return parts.count == 3 ? parts.joined(separator: "<bfloat, int8_t, float>") : nil
	}
	/// Whether every lane of a layout probe finds its elements where the text reads them. `bytes`: with INT8 operands.
	static func placed(_ name: String, _ factors: Int?, bytes: Bool, _ text: String) -> Bool {
		(try? withError { fault -> Bool in
			guard let own = bytes ? operands(text) : text else { return false }
			let probe = MLXFast.metalKernel(
				name: name + (bytes ? "_bytes" : ""), inputNames: ["marker"], outputNames: ["checked"], source: own,
				header: Qwen4ExpSettledQ8.matrixHeader, ensureRowContiguous: true)
			let markers = (1 ... 32).map { UInt32($0) }
			let made = probe(
				[MLXArray(markers)], template: factors.map { [("F", $0)] } ?? [], grid: (32, 1, 1), threadGroup: (32, 1, 1),
				outputShapes: [[32]], outputDTypes: [.uint32])
			guard made.count == 1 else { return false }
			try checkedEval(made)
			try fault.check()
			return made[0].asArray(UInt32.self) == markers
		}) ?? false
	}
	static func say(_ w: Int, _ name: String, _ text: String) {
		FileHandle.standardError.write(Data("[qwen4-code-bytes] W=\(w), \(name): \(text)\n".utf8))
	}
}
