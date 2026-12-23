// Copyright © 2026 Eigen Labs.
//
// Launches of 104 and 128 rows in more and smaller threadgroups. Load log: `[qwen4-spread]`.
//
// The GPU deals the threadgroups of a launch to its cores in blocks of neighbouring ones, and the busiest core sets the time. With one threadgroup a
// row that core has as many of them at 104 or 128 rows as it would have at 160. Every form here has the operations, their order and the bits of the
// launch it stands for, and serves once the comparison at load held.
import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpSpread {
	typealias Launch = MLXFast.MLXFastKernel.Launch
	static let widths = [104, 128]

	/// One form, for the widths in `at`. `DARKBLOOM_QWEN4_<name>=0` turns it off, `=1` asks for it at both widths. With `standard` false it is off
	/// unless `=1` asks for it, at the widths in `at`. Written while the model loads, only read from then on.
	final class Form: @unchecked Sendable {
		let name: String, wanted: Bool
		let widths: Set<Int>
		fileprivate var held = Set<Int>(), failed = Set<Int>(), serving = Set<Int>()
		init(_ name: String, at own: [Int] = Qwen4ExpSpread.widths, standard: Bool = true) {
			let asked: Bool = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_" + name] == "1", all: Bool = standard && asked
			(self.name, wanted) = (name, standard ? Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_" + name) : asked)
			widths = Set(wanted ? (all ? Qwen4ExpSpread.widths : own) : [])
		}
		func serves(_ w: Int) -> Bool { serving.contains(w) }

		/// Load only: from here on the present launch.
		func drop(_ w: Int) { serving.remove(w) }

		/// Load only: `body` with this form in its place.
		func forced<R>(_ body: () throws -> R) rethrows -> R {
			let old = serving
			serving = widths
			defer { serving = old }
			return try body()
		}
		/// Load only: `body` with each of `forms` as it will serve (`finish`).
		static func settled<R>(_ forms: [Form], at w: Int, _ body: () throws -> R) rethrows -> R {
			let old: [Set<Int>] = forms.map(\.serving)
			for form in forms { form.serving = form.held.contains(w) && !form.failed.contains(w) ? [w] : [] }
			defer { for (form, was) in zip(forms, old) { form.serving = was } }
			return try body()
		}
		/// Load only: what a check found. What failed once stays off.
		func note(_ w: Int, _ fault: String?, _ over: String) {
			if fault == nil { held.insert(w) } else { failed.insert(w) }
			if !checked.contains(where: { $0 === self }) { checked.append(self) }
			FileHandle.standardError.write(Data("[qwen4-spread] W=\(w) \(name): \(fault.map { "not used, " + $0 } ?? "bit-exact on \(over), serves")\n".utf8))
		}
	}
	nonisolated(unsafe) private static var checked = [Form]()

	/// Before the checks of a model: its forms start anew.
	static func install() {
		for form in checked { (form.held, form.failed, form.serving) = ([], [], []) }
		checked = []
	}
	/// After every check and every choice between kernels: what passed serves from here on.
	static func finish() { for form in checked { form.serving = form.held.subtracting(form.failed) } }

	/// One launch as it stands and, where it was made, in another form with the same outputs.
	struct Twin {
		let now: Launch, other: Launch?, form: Form, width: Int
		/// One more form of the same launch, which goes before `other` once its own check held.
		var first: (launch: Launch, form: Form)?
		var forms: [Form] { (other == nil ? [] : [form]) + (first.map { [$0.form] } ?? []) }
		init(_ now: Launch, _ form: Form, width: Int, other: @autoclosure () -> Launch?) {
			(self.now, self.form, self.width) = (now, form, width)
			self.other = form.widths.contains(width) ? other() : nil
		}
		func callAsFunction(_ inputs: [MLXArray]) -> [MLXArray] {
			if let first, first.form.serves(width) { return first.launch(inputs) }
			guard let other, form.serves(width) else { return now(inputs) }
			return other(inputs)
		}
	}
}
